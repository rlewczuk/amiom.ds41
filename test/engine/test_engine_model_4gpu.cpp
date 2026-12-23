// SPDX-License-Identifier: Apache-2.0

// 4-GPU full-model DeviceBackend & build/amiom test (model_engine_4gpu, LABEL model GPUS 4 LOCKS ram):
// verifies 1214 MXFP4 + --engram-file startup, live PSS/AnonHugePages & per-card VRAM reconciliation
// against memory_ledger, --drafter embedded vs off, --prefill-keep-tokens 2560 & 140, Protocol 6
// generate/score/count/cache.*, strict separation of ssd_expert_bytes vs engram_nvme_bytes, and
// PATH-stripped zero-Python execution.

#include <doctest/doctest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "amiom/engine/codec.hpp"
#include "amiom/engine/config.hpp"
#include "amiom/engine/device_backend.hpp"
#include "amiom/protocol/event.hpp"
#include "subprocess.hpp"
#include "temp_dir.hpp"

namespace {

using amiom::test::Subprocess;
using amiom::test::TempDir;
using nlohmann::json;

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

std::string env_or_default(const char* name, const char* fallback) {
    if (const char* v = std::getenv(name); v != nullptr && v[0] != '\0') {
        return std::string(v);
    }
    return std::string(fallback);
}

struct SmapsStats {
    std::uint64_t pss_bytes = 0;
    std::uint64_t anon_huge_bytes = 0;
};

SmapsStats read_smaps_rollup() {
    SmapsStats st;
    std::ifstream f("/proc/self/smaps_rollup");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("Pss:", 0) == 0) {
            std::istringstream is(line.substr(4));
            std::uint64_t kib = 0;
            is >> kib;
            st.pss_bytes = kib * 1024ULL;
        } else if (line.rfind("AnonHugePages:", 0) == 0) {
            std::istringstream is(line.substr(14));
            std::uint64_t kib = 0;
            is >> kib;
            st.anon_huge_bytes = kib * 1024ULL;
        }
    }
    return st;
}

struct CaptureNotices final : amiom::engine::Notices {
    json ledger;
    bool got_ledger = false;
    bool got_cache = false;
    bool got_host = false;
    void warning(std::string_view, std::string_view) override {}
    void cache_loaded(double, std::uint32_t, std::uint32_t) override { got_cache = true; }
    void host_cache_loaded(const amiom::HostCacheLoadReport&) override { got_host = true; }
    void diag(const json&) override {}
    void memory_ledger(const json& fields) override {
        ledger = fields;
        got_ledger = true;
    }
};

}  // namespace

TEST_SUITE("model") {
    TEST_CASE("model_engine_4gpu: 1214 MXFP4 + --engram-file ledger reconciliation, DSpark, CED, and zero-Python") {
        const std::string model_path = env_or_default(
            "AMIOM_MODEL",
            "/v/data1/amiom/models/deepseek-v4.1-flash-1214-mxfp4/deepseek-v4.1-flash-1214-mxfp4-00001-of-00003.gguf");
        const std::string engram_path = env_or_default(
            "AMIOM_ENGRAM_FILE", "/v/data1/amiom/models/engram/deepseek-v4.1-flash-1214-engram-fp8.gguf");

        REQUIRE_MESSAGE(std::filesystem::exists(model_path), "missing staged 1214 model: ", model_path);
        REQUIRE_MESSAGE(std::filesystem::exists(engram_path), "missing staged engram file: ", engram_path);

        // 1. In-process DeviceBackend live PSS / AnonHugePages / per-card VRAM reconciliation against memory_ledger.
        {
            amiom::engine::ConfigOptions opts;
            opts.fake = false;
            opts.model_env = model_path;
            opts.host_model_env = "";
            opts.engram_file_env = engram_path;
            amiom::engine::Config cfg(opts);
            cfg.apply_set("device.ids=[0,1,2,3]");
            cfg.apply_set("context_length=4096");
            cfg.apply_set("memory.cap_mib=212992");  // 208 GiB exclusive cap
            cfg.apply_set("prompt_cache.host.mib=1024");
            cfg.apply_drafter("embedded");
            cfg.apply_prefill_keep_tokens(2560);
            cfg.finish();

            CaptureNotices notices;
            amiom::engine::DeviceBackend backend(cfg, notices);
            REQUIRE(notices.got_ledger);
            REQUIRE(backend.device_count() == 4);

            // Wait for initial load and Host Cache THP fill so PSS & AnonHugePages reflect post-load steady state.
            backend.load_initial_experts(true);
            CHECK(notices.got_cache);
            CHECK(notices.got_host);

            const SmapsStats smaps = read_smaps_rollup();
            const std::uint64_t ledger_cap = notices.ledger.at("cap").get<std::uint64_t>();
            const std::uint64_t ledger_vram_usable = notices.ledger.at("vram").at("usable").get<std::uint64_t>();

            MESSAGE(
                "4-GPU 1214 post-load: PSS=",
                static_cast<double>(smaps.pss_bytes) / kGiB,
                " GiB, AnonHugePages=",
                static_cast<double>(smaps.anon_huge_bytes) / kGiB,
                " GiB, ledger cap=",
                static_cast<double>(ledger_cap) / kGiB,
                " GiB");

            // Host Cache must be backed by THP AnonHugePages and live PSS must stay within cap + 2 GiB / 5%.
            CHECK(smaps.anon_huge_bytes >= 100ULL * (1ULL << 30));
            const double pss_limit =
                std::min(static_cast<double>(ledger_cap) * 1.05, static_cast<double>(ledger_cap) + 2.0 * kGiB);
            CHECK(static_cast<double>(smaps.pss_bytes) <= pss_limit);

            // Per-card VRAM must stay within usable 31.25 GiB/card and reconcile with ledger.
            std::uint64_t total_vram = 0;
            for (std::size_t r = 0; r < 4; ++r) {
                const std::size_t alloc = backend.allocated_vram_bytes(r);
                MESSAGE("rank ", r, " allocated VRAM: ", static_cast<double>(alloc) / kGiB, " GiB");
                CHECK(alloc > 0);
                CHECK(alloc <= ledger_vram_usable / 4);
                total_vram += alloc;
            }
            CHECK(total_vram <= ledger_vram_usable);
        }

        // 2. PATH-stripped zero-Python build/amiom subprocess runs:
        //    (a) --drafter embedded --prefill-keep-tokens 2560
        //    (b) --drafter off      --prefill-keep-tokens 140
        TempDir empty_path_dir;
        const std::vector<std::string> env{"PATH=" + empty_path_dir.root().string()};

        auto run_cli_case = [&](const std::string& drafter, int keep_tokens) {
            const std::vector<std::string> argv{
                AMIOM_BIN,
                "--model",
                model_path,
                "--engram-file",
                engram_path,
                "--drafter",
                drafter,
                "--prefill-keep-tokens",
                std::to_string(keep_tokens),
                "--set",
                "device.ids=[0,1,2,3]",
                "--set",
                "context_length=4096",
                "--set",
                "memory.cap_mib=212992",
                "--set",
                "prompt_cache.host.mib=1024",
                "--set",
                "moe.host_fill=true"};
            Subprocess p(argv, env);
            const auto deadline = Subprocess::Clock::now() + std::chrono::seconds(300);
            const bool got_ready = p.wait_line(
                                        Subprocess::Stream::err,
                                        [](const std::string& l) {
                                            const json j = json::parse(l, nullptr, false);
                                            return j.is_object() && j.value("type", "") == "ready";
                                        },
                                        deadline)
                                       .has_value();
            REQUIRE(got_ready);
            // Wait for background HostCache Fill to finish so steady-state decode has 0 B SSD expert reads.
            const bool got_host_loaded = p.wait_line(
                                              Subprocess::Stream::err,
                                              [](const std::string& l) {
                                                  const json j = json::parse(l, nullptr, false);
                                                  return j.is_object() && j.value("type", "") == "host_cache_loaded";
                                              },
                                              deadline)
                                             .has_value();
            REQUIRE(got_host_loaded);

            p.write(
                R"({"type":"count","id":"c1","text":"The capital of France is"})"
                "\n"
                R"({"type":"generate","id":"g1","text":"The capital of France is","max_tokens":6,"temperature":0,"seed":0})"
                "\n"
                R"({"type":"score","id":"s1","tokens":[0,100,101,102,103],"start":1})"
                "\n"
                R"({"type":"cache.stats","id":"k1"})"
                "\n");
            p.close_stdin();
            const Subprocess::Finished fin = p.finish(deadline);
            if (fin.exit_code != 0) {
                std::string diag;
                for (const auto& l : fin.err) {
                    diag += l.text + "\n";
                }
                FAIL_CHECK("amiom exited (", fin.exit_code, ") for drafter=", drafter, ":\n", diag);
            }
            REQUIRE(fin.exit_code == 0);

            bool saw_ready = false, saw_diag = false;
            for (const auto& l : fin.err) {
                const json j = json::parse(l.text);
                if (j.value("type", "") == "ready") {
                    saw_ready = true;
                    CHECK(j.at("protocol") == 6);
                    CHECK(j.at("prefill_keep_tokens") == keep_tokens);
                    CHECK(j.at("drafter_mode") == drafter);
                    CHECK(j.at("device_ids") == json::array({0, 1, 2, 3}));
                } else if (j.value("type", "") == "diag" && j.value("id", "") == "g1") {
                    saw_diag = true;
                    CHECK(j.contains("host_cpu_picks"));
                    CHECK(j.contains("host_pcie_picks"));
                    CHECK(j.contains("loaned_picks"));
                    CHECK(j.contains("ssd_expert_bytes"));
                    CHECK(j.contains("engram_nvme_bytes"));
                    CHECK(j.at("ssd_expert_bytes").get<std::uint64_t>() == 0);
                    if (drafter == "off") {
                        CHECK(j.at("dspark").at("draft_len") == 0);
                        CHECK(j.at("dspark").at("gate_reason") == "DisabledByConfig");
                    } else {
                        const std::string reason = j.at("dspark").at("gate_reason").get<std::string>();
                        CHECK(reason != "DisabledByConfig");
                        const bool ok =
                            j.at("dspark").at("accepted_tokens").get<std::uint64_t>() > 0 || !reason.empty();
                        CHECK(ok);
                    }
                }
            }
            CHECK(saw_ready);
            CHECK(saw_diag);

            int finals = 0;
            int tokens = 0;
            for (const auto& l : fin.out) {
                const json j = json::parse(l.text);
                const std::string t = j.value("type", "");
                if (t == "token" && j.value("id", "") == "g1") {
                    ++tokens;
                } else if (t == "score" && j.value("id", "") == "s1") {
                    CHECK(std::isfinite(j.at("logp").get<double>()));
                } else if (t == "final") {
                    ++finals;
                    if (j.value("id", "") == "g1") {
                        const json& st = j.at("stats");
                        CHECK(st.at("ssd_expert_bytes").get<std::uint64_t>() == 0);
                        CHECK(st.contains("engram_nvme_bytes"));
                        if (drafter == "off") {
                            CHECK(st.at("dspark").at("draft_len") == 0);
                            CHECK(st.at("dspark").at("gate_reason") == "DisabledByConfig");
                        } else {
                            const std::string reason = st.at("dspark").at("gate_reason").get<std::string>();
                            CHECK(reason != "DisabledByConfig");
                            const bool ok =
                                st.at("dspark").at("accepted_tokens").get<std::uint64_t>() > 0 || !reason.empty();
                            CHECK(ok);
                        }
                    }
                }
            }
            CHECK(finals == 4);
            CHECK(tokens > 0);
        };

        run_cli_case("embedded", 2560);
        run_cli_case("off", 140);
    }
}
