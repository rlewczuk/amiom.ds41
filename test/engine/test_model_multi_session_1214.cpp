// SPDX-License-Identifier: Apache-2.0

// Pure-C++20/HIP opt-in 4-GPU multi-session capacity & zero-stall soak test
// (model_multi_session_1214, LABEL model GPUS 4 LOCKS ram NEEDS AMIOM_MODEL):
//   1. 4x1M (sessions=4, context_length=1048576): 512 steady-state post-Fill decode steps,
//      Memory Ledger reconciliation, THP collapse_chunks_failed==0 & AnonHugePages>=95%,
//      zero VRAM growth, ssd_expert_bytes==0, offline_picks==0, engram_nvme_bytes>0, stall_ms<=500.
//   2. 8x500K (sessions=8, context_length=524288): interleaved 2K chunked prefill + decode.
//   3. 16x250K (sessions=16, context_length=262144): 18 concurrent requests (cap-16 queueing/draining).

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "subprocess.hpp"
#include "temp_dir.hpp"

namespace {

using amiom::test::Subprocess;
using amiom::test::TempDir;
using nlohmann::json;

std::string env_or_default(const char* name, const std::string& fallback) {
    if (const char* v = std::getenv(name); v != nullptr && v[0] != '\0') {
        return std::string(v);
    }
    return fallback;
}

std::string resolve_engram_path(const std::string& model_path) {
    if (const char* v = std::getenv("AMIOM_ENGRAM_FILE"); v != nullptr && v[0] != '\0') {
        return std::string(v);
    }
    const std::filesystem::path sibling = std::filesystem::path(model_path).parent_path().parent_path() / "engram" /
                                          "deepseek-v4.1-flash-1214-engram-fp8.gguf";
    if (std::filesystem::exists(sibling)) {
        return sibling.string();
    }
    const std::string data_dir = env_or_default("AMIOM_DATA_DIR", "/v/data1/amiom");
    return data_dir + "/models/engram/deepseek-v4.1-flash-1214-engram-fp8.gguf";
}

std::vector<std::int32_t> synthetic_tokens(std::size_t n, int seed_offset) {
    std::vector<std::int32_t> out(std::max<std::size_t>(2, n));
    out[0] = 0;
    for (std::size_t i = 1; i < out.size(); ++i) {
        out[i] = 65 + static_cast<std::int32_t>((i + static_cast<std::size_t>(seed_offset)) % 26);
    }
    return out;
}

struct EnvelopeResult {
    json memory_ledger;
    json ready;
    json host_cache_loaded;
    std::vector<json> finals;
};

EnvelopeResult run_envelope(
    const std::string& model_path,
    const std::string& engram_path,
    int sessions,
    int requests,
    std::int64_t context_length,
    std::size_t prompt_len,
    int decode_tokens,
    int timeout_s = 1200) {
    TempDir empty_path_dir;
    const std::vector<std::string> env{"PATH=" + empty_path_dir.root().string()};

    std::vector<std::string> argv{
        AMIOM_BIN,
        "--model",
        model_path,
        "--engram-file",
        engram_path,
        "--set",
        "device.ids=[0,1,2,3]",
        "--set",
        "sessions=" + std::to_string(sessions),
        "--set",
        "context_length=" + std::to_string(context_length),
        "--set",
        "prefill.chunk_tokens=2048",
        "--set",
        "moe.host_fill=true"};

    Subprocess p(argv, env);
    const auto deadline = Subprocess::Clock::now() + std::chrono::seconds(timeout_s);
    const bool got_ready = p.wait_line(
                                Subprocess::Stream::err,
                                [](const std::string& l) {
                                    const json j = json::parse(l, nullptr, false);
                                    return j.is_object() && j.value("type", "") == "ready";
                                },
                                deadline)
                               .has_value();
    REQUIRE_MESSAGE(got_ready, "timed out waiting for ready event");

    const bool got_host = p.wait_line(
                               Subprocess::Stream::err,
                               [](const std::string& l) {
                                   const json j = json::parse(l, nullptr, false);
                                   return j.is_object() && j.value("type", "") == "host_cache_loaded";
                               },
                               deadline)
                              .has_value();
    REQUIRE_MESSAGE(got_host, "timed out waiting for host_cache_loaded event");

    std::string batch;
    for (int i = 0; i < requests; ++i) {
        const json req = {
            {"type", "generate"},
            {"id", "ms_" + std::to_string(i)},
            {"tokens", synthetic_tokens(prompt_len, i)},
            {"max_tokens", decode_tokens},
            {"temperature", 0.0},
        };
        batch += req.dump() + "\n";
    }
    p.write(batch);
    p.close_stdin();

    const Subprocess::Finished fin = p.finish(deadline);
    if (fin.exit_code != 0) {
        std::string diag;
        for (const auto& l : fin.err) {
            diag += l.text + "\n";
        }
        FAIL_CHECK("amiom exited (", fin.exit_code, "):\n", diag);
    }
    REQUIRE(fin.exit_code == 0);

    EnvelopeResult res;
    for (const auto& l : fin.err) {
        const json j = json::parse(l.text, nullptr, false);
        if (!j.is_object()) {
            continue;
        }
        const std::string t = j.value("type", "");
        if (t == "memory_ledger") {
            res.memory_ledger = j;
        } else if (t == "ready") {
            res.ready = j;
        } else if (t == "host_cache_loaded") {
            res.host_cache_loaded = j;
        }
    }
    for (const auto& l : fin.out) {
        const json j = json::parse(l.text, nullptr, false);
        if (j.is_object() && j.value("type", "") == "final") {
            res.finals.push_back(j);
        }
    }
    return res;
}

void verify_envelope(const EnvelopeResult& r, int expected_requests, bool require_engram) {
    REQUIRE(r.memory_ledger.is_object());
    CHECK(r.memory_ledger.at("cap_source").get<std::string>() == "mem_available");
    CHECK(r.memory_ledger.at("vram").at("cards").get<int>() == 4);
    bool saw_drafter = false;
    for (const json& ve : r.memory_ledger.at("vram").at("entries")) {
        if (ve.value("name", "") == "drafter") {
            saw_drafter = true;
            CHECK(ve.at("bytes").get<std::uint64_t>() == 0);
        }
    }
    CHECK(saw_drafter);
    CHECK(r.memory_ledger.at("anonymous").get<std::uint64_t>() <= 247ULL * (1ULL << 30));

    REQUIRE(r.ready.is_object());
    REQUIRE(r.ready.contains("vram_allocated_bytes"));
    const std::uint64_t ready_vram = r.ready.at("vram_allocated_bytes").get<std::uint64_t>();
    CHECK(ready_vram > 0);

    REQUIRE(r.host_cache_loaded.is_object());
    REQUIRE(r.host_cache_loaded.contains("collapse_chunks_failed"));
    CHECK(r.host_cache_loaded.at("collapse_chunks_failed").get<std::int64_t>() == 0);
    const std::uint64_t mapped = r.host_cache_loaded.at("thp_mapped_bytes").get<std::uint64_t>();
    const std::uint64_t huge = r.host_cache_loaded.at("anon_huge_bytes").get<std::uint64_t>();
    REQUIRE(mapped > 0);
    CHECK(static_cast<double>(huge) / static_cast<double>(mapped) >= 0.95);

    REQUIRE(static_cast<int>(r.finals.size()) == expected_requests);
    std::uint64_t ssd_expert = 0;
    std::uint64_t offline = 0;
    std::uint64_t engram = 0;
    double max_stall = 0.0;
    for (const json& f : r.finals) {
        CHECK(f.value("finish_reason", "") != "error");
        const json& st = f.at("stats");
        ssd_expert += st.at("ssd_expert_bytes").get<std::uint64_t>();
        offline += st.at("offline_picks").get<std::uint64_t>();
        engram += st.at("engram_nvme_bytes").get<std::uint64_t>();
        max_stall = std::max(max_stall, st.at("stall_ms").get<double>());
        CHECK(st.at("vram_allocated_bytes").get<std::uint64_t>() == ready_vram);
    }
    CHECK(ssd_expert == 0);
    CHECK(offline == 0);
    if (require_engram) {
        CHECK(engram > 0);
    }
    CHECK(max_stall <= 500.0);
}

}  // namespace

TEST_SUITE("model") {
    TEST_CASE("model_multi_session_1214: 4x1M, 8x500K, and 16x250K cap-16 queueing & zero-stall soak") {
        const std::string data_dir = env_or_default("AMIOM_DATA_DIR", "/v/data1/amiom");
        const std::string model_1214 = env_or_default(
            "AMIOM_MODEL",
            data_dir + "/models/deepseek-v4.1-flash-1214-mxfp4/deepseek-v4.1-flash-1214-mxfp4-00001-of-00003.gguf");
        const std::string engram_path = resolve_engram_path(model_1214);
        REQUIRE_MESSAGE(std::filesystem::exists(model_1214), "missing 1214 model: ", model_1214);
        REQUIRE_MESSAGE(std::filesystem::exists(engram_path), "missing shared engram: ", engram_path);

        // 1. 4x1M: 4 sessions x 128 decode tokens = 512 steady-state post-Fill decode steps.
        verify_envelope(run_envelope(model_1214, engram_path, 4, 4, 1048576, 4096, 128), 4, true);

        // 2. 8x500K: 8 sessions x 16 decode tokens.
        verify_envelope(run_envelope(model_1214, engram_path, 8, 8, 524288, 2048, 16), 8, true);

        // 3. 16x250K: 18 concurrent requests submitted at cap-16 (queueing & draining cleanly).
        verify_envelope(run_envelope(model_1214, engram_path, 16, 18, 262144, 2048, 8), 18, true);
    }
}
