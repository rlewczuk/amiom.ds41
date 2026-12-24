// SPDX-License-Identifier: Apache-2.0

// Pure-C++20/HIP opt-in 4-GPU full-model acceptance suite (model_quality_acceptance,
// LABEL model GPUS 4 LOCKS ram NEEDS AMIOM_MODEL AMIOM_DATA_DIR):
//   1. Native 1214 MXFP4 + shared --engram-file load & Memory Ledger reconciliation,
//      plus UD-IQ3_XXS + shared --engram-file dual-model smoke when staged under AMIOM_DATA_DIR.
//   2. CED exactness (> 2,560-token prompt: prefill.keep_tokens=2560 + prefill.layer_skip=true
//      vs full 40-layer prefill.layer_skip=false control; mean KL <= 1e-4, 100% greedy agreement).
//   3. DSpark greedy & seeded stochastic (temperature/top_p/top_k/min_p) bit-identical parity
//      (--drafter embedded vs --drafter off) + active GBNF Output Constraint non-blocking check.

#include <doctest/doctest.h>

#include <algorithm>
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

struct CliRunResult {
    json memory_ledger;
    json ready;
    std::vector<json> stdout_events;
    std::vector<json> stderr_events;
};

CliRunResult run_amiom_session(
    const std::string& model_path,
    const std::string& engram_path,
    const std::string& drafter,
    int keep_tokens,
    const std::vector<std::string>& extra_sets,
    const std::string& stdin_jsonl,
    int timeout_s = 600) {
    TempDir empty_path_dir;
    const std::vector<std::string> env{"PATH=" + empty_path_dir.root().string()};

    std::vector<std::string> argv{
        AMIOM_BIN,
        "--model",
        model_path,
        "--drafter",
        drafter,
        "--prefill-keep-tokens",
        std::to_string(keep_tokens),
        "--set",
        "device.ids=[0,1,2,3]",
        "--set",
        "context_length=8192",
        "--set",
        "prompt_cache.host.mib=1024",
        "--set",
        "moe.host_fill=true"};
    if (!engram_path.empty()) {
        argv.push_back("--engram-file");
        argv.push_back(engram_path);
    }
    for (const std::string& kv : extra_sets) {
        argv.push_back("--set");
        argv.push_back(kv);
    }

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
    REQUIRE_MESSAGE(got_ready, "timed out waiting for ready event from ", model_path);

    const bool got_host = p.wait_line(
                               Subprocess::Stream::err,
                               [](const std::string& l) {
                                   const json j = json::parse(l, nullptr, false);
                                   return j.is_object() && j.value("type", "") == "host_cache_loaded";
                               },
                               deadline)
                              .has_value();
    REQUIRE_MESSAGE(got_host, "timed out waiting for host_cache_loaded event from ", model_path);

    p.write(stdin_jsonl);
    p.close_stdin();
    const Subprocess::Finished fin = p.finish(deadline);
    if (fin.exit_code != 0) {
        std::string diag;
        for (const auto& l : fin.err) {
            diag += l.text + "\n";
        }
        FAIL_CHECK("amiom exited (", fin.exit_code, ") for model=", model_path, ":\n", diag);
    }
    REQUIRE(fin.exit_code == 0);

    CliRunResult out;
    for (const auto& l : fin.err) {
        const json j = json::parse(l.text, nullptr, false);
        if (!j.is_object()) {
            continue;
        }
        const std::string t = j.value("type", "");
        if (t == "memory_ledger") {
            out.memory_ledger = j;
        } else if (t == "ready") {
            out.ready = j;
        }
        out.stderr_events.push_back(j);
    }
    for (const auto& l : fin.out) {
        const json j = json::parse(l.text, nullptr, false);
        if (j.is_object()) {
            out.stdout_events.push_back(j);
        }
    }
    return out;
}

std::vector<std::int32_t> extract_tokens(const std::vector<json>& events, const std::string& req_id) {
    std::vector<std::int32_t> toks;
    for (const json& j : events) {
        if (j.value("type", "") == "token" && j.value("id", "") == req_id) {
            toks.push_back(j.at("token").get<std::int32_t>());
        }
    }
    return toks;
}

const json* find_final(const std::vector<json>& events, const std::string& req_id) {
    for (const json& j : events) {
        if (j.value("type", "") == "final" && j.value("id", "") == req_id) {
            return &j;
        }
    }
    return nullptr;
}

double score_kl_between(
    const std::vector<json>& ref_events, const std::vector<json>& test_events, const std::string& req_id) {
    struct Row {
        int pos = 0;
        std::vector<std::pair<int, double>> top;
    };
    auto collect = [&](const std::vector<json>& evs) {
        std::vector<Row> rows;
        for (const json& j : evs) {
            if (j.value("type", "") == "score" && j.value("id", "") == req_id) {
                Row r;
                r.pos = j.at("pos").get<int>();
                for (const auto& pair : j.at("top")) {
                    r.top.emplace_back(pair.at(0).get<int>(), pair.at(1).get<double>());
                }
                rows.push_back(std::move(r));
            }
        }
        return rows;
    };

    const auto ref_rows = collect(ref_events);
    const auto test_rows = collect(test_events);
    REQUIRE(ref_rows.size() == test_rows.size());
    REQUIRE(!ref_rows.empty());

    double kl_sum = 0.0;
    for (std::size_t i = 0; i < ref_rows.size(); ++i) {
        REQUIRE(ref_rows[i].pos == test_rows[i].pos);
        double kl = 0.0;
        for (const auto& [tid, lp_ref] : ref_rows[i].top) {
            double lp_test = -30.0;
            for (const auto& [ttid, tlp] : test_rows[i].top) {
                if (ttid == tid) {
                    lp_test = tlp;
                    break;
                }
            }
            const double p = std::exp(lp_ref);
            kl += p * (lp_ref - lp_test);
        }
        kl_sum += std::max(0.0, kl);
    }
    return kl_sum / static_cast<double>(ref_rows.size());
}

}  // namespace

TEST_SUITE("model") {
    TEST_CASE("model_quality_acceptance: dual-model shared engram, CED exactness, and DSpark parity") {
        const std::string data_dir = env_or_default("AMIOM_DATA_DIR", "/v/data1/amiom");
        const std::string model_1214 = env_or_default(
            "AMIOM_MODEL",
            data_dir + "/models/deepseek-v4.1-flash-1214-mxfp4/deepseek-v4.1-flash-1214-mxfp4-00001-of-00003.gguf");
        const std::string engram_path =
            env_or_default("AMIOM_ENGRAM_FILE", data_dir + "/models/engram/deepseek-v4.1-flash-1214-engram-fp8.gguf");
        const std::string model_udiq3 =
            data_dir + "/models/unsloth-ud-iq3-xxs/DeepSeek-V4.1-Flash-1214-UD-IQ3_XXS-00001-of-00007.gguf";

        REQUIRE_MESSAGE(std::filesystem::exists(model_1214), "missing 1214 model: ", model_1214);
        REQUIRE_MESSAGE(std::filesystem::exists(engram_path), "missing shared engram: ", engram_path);

        // 1. CED exactness (> 2,560-token prompt) + DSpark parity & active GBNF Output Constraint on 1214 MXFP4.
        std::vector<std::int32_t> ced_ids;
        const std::string coding_256k = data_dir + "/teacher-1214/coding-256k.ids.json";
        if (std::filesystem::exists(coding_256k)) {
            std::ifstream fin(coding_256k);
            const json j = json::parse(fin);
            const auto& seg_ids = j.at("segments").at(0).at("ids");
            const std::size_t take = std::min<std::size_t>(3104, seg_ids.size());
            ced_ids.reserve(take);
            for (std::size_t i = 0; i < take; ++i) {
                ced_ids.push_back(seg_ids.at(i).get<std::int32_t>());
            }
        }
        if (ced_ids.size() < 3104) {
            ced_ids.resize(3104);
            ced_ids[0] = 0;
            for (std::size_t i = 1; i < ced_ids.size(); ++i) {
                ced_ids[i] = static_cast<std::int32_t>(100 + (i % 500));
            }
        }
        const std::size_t prefix_len = 3072;
        json ced_prefix_req = {
            {"type", "generate"},
            {"id", "ced_g"},
            {"tokens", std::vector<std::int32_t>(ced_ids.begin(), ced_ids.begin() + prefix_len)},
            {"max_tokens", 8},
            {"temperature", 0.0},
            {"cache", {{"history_end", prefix_len}}},
        };
        json ced_score_req = {
            {"type", "score"},
            {"id", "ced_s"},
            {"tokens", ced_ids},
            {"start", prefix_len},
        };
        const std::string ced_jsonl = ced_prefix_req.dump() + "\n" + ced_score_req.dump() + "\n";

        const CliRunResult ced_full = run_amiom_session(
            model_1214, engram_path, "off", 2560, {"prefill.layer_skip=false", "reproducible=true"}, ced_jsonl);
        REQUIRE(ced_full.memory_ledger.is_object());
        CHECK(ced_full.memory_ledger.at("vram").at("cards").get<int>() == 4);

        const CliRunResult ced_exact = run_amiom_session(
            model_1214, engram_path, "off", 2560, {"prefill.layer_skip=true", "reproducible=true"}, ced_jsonl);
        const auto greedy_full = extract_tokens(ced_full.stdout_events, "ced_g");
        const auto greedy_exact = extract_tokens(ced_exact.stdout_events, "ced_g");
        REQUIRE(greedy_full.size() == 8);
        CHECK(greedy_exact == greedy_full);

        const double ced_kl = score_kl_between(ced_full.stdout_events, ced_exact.stdout_events, "ced_s");
        MESSAGE("CED exact (2560) vs full 40-layer mean KL = ", ced_kl);
        CHECK(ced_kl <= 1e-4);

        // 2. DSpark greedy & seeded stochastic parity (temperature/top_p/top_k/min_p) + GBNF constraint check.
        const std::string dspark_jsonl =
            R"({"type":"generate","id":"g_greedy","text":"Explain continuous batching briefly.","max_tokens":12,"temperature":0,"seed":0})"
            "\n"
            R"({"type":"generate","id":"g_stoch","text":"Explain continuous batching briefly.","max_tokens":12,"temperature":0.7,"top_p":0.95,"top_k":40,"seed":42})"
            "\n"
            R"({"type":"generate","id":"g_gram","text":"Return JSON.","max_tokens":16,"temperature":0,"grammar":"root ::= \"{\" \"\\\"ok\\\"\" \":\" (\"true\" | \"false\") \"}\"\n"})"
            "\n";

        const std::vector<std::string> dspark_parity_sets = {
            "sessions=1", "deterministic_exec=true", "graph.min_decode_bucket=8", "sampling.min_p=0.05"};
        const CliRunResult ds_on =
            run_amiom_session(model_1214, engram_path, "embedded", 2560, dspark_parity_sets, dspark_jsonl);
        std::vector<std::string> dspark_off_sets = dspark_parity_sets;
        if (ds_on.memory_ledger.is_object() && ds_on.memory_ledger.contains("vram") &&
            ds_on.memory_ledger.at("vram").contains("card_expert_cache")) {
            const std::uint64_t cache_bytes =
                ds_on.memory_ledger.at("vram").at("card_expert_cache").get<std::uint64_t>();
            dspark_off_sets.push_back("cache.budget_mib=" + std::to_string(cache_bytes / (1024ULL * 1024ULL)));
        }
        const CliRunResult ds_off =
            run_amiom_session(model_1214, engram_path, "off", 2560, dspark_off_sets, dspark_jsonl);

        const auto g_on = extract_tokens(ds_on.stdout_events, "g_greedy");
        const auto g_off = extract_tokens(ds_off.stdout_events, "g_greedy");
        const auto s_on = extract_tokens(ds_on.stdout_events, "g_stoch");
        const auto s_off = extract_tokens(ds_off.stdout_events, "g_stoch");
        REQUIRE(!g_on.empty());
        REQUIRE(!s_on.empty());
        CHECK(g_on == g_off);
        CHECK(s_on == s_off);

        const json* gram_final = find_final(ds_on.stdout_events, "g_gram");
        REQUIRE(gram_final != nullptr);
        CHECK(gram_final->value("finish_reason", "") != "error");
        CHECK(gram_final->at("completion_tokens").get<int>() > 0);
        CHECK(gram_final->at("stats").at("dspark").at("accepted_tokens").get<std::uint64_t>() > 0);

        // 3. Dual-model shared --engram-file smoke with UD-IQ3_XXS when staged under AMIOM_DATA_DIR.
        if (std::filesystem::exists(model_udiq3)) {
            const std::string smoke_jsonl =
                R"({"type":"generate","id":"u1","text":"The capital of France is","max_tokens":6,"temperature":0,"seed":0})"
                "\n";
            const CliRunResult udiq3_res = run_amiom_session(model_udiq3, engram_path, "off", 2560, {}, smoke_jsonl);
            REQUIRE(udiq3_res.memory_ledger.is_object());
            CHECK(udiq3_res.memory_ledger.at("vram").at("cards").get<int>() == 4);
            CHECK(extract_tokens(udiq3_res.stdout_events, "u1").size() == 6);
        }
    }
}
