// SPDX-License-Identifier: Apache-2.0

// Pure-C++20/HIP opt-in 4-GPU Prompt Cache, async SSD Tier spillover, coalescing, and
// Restore Point + Engram re-seeding parity soak test
// (long_prompt_cache_soak_1214, LABEL long GPUS 4 LOCKS ram NEEDS AMIOM_MODEL).

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>
#include <utility>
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

std::vector<std::int32_t> build_tokens(std::size_t n, int salt) {
    std::vector<std::int32_t> out(std::max<std::size_t>(4, n));
    out[0] = 0;
    for (std::size_t i = 1; i < out.size(); ++i) {
        out[i] = 65 + static_cast<std::int32_t>((i * 7 + static_cast<std::size_t>(salt)) % 26);
    }
    return out;
}

struct SessionResult {
    std::vector<json> out;
    std::vector<json> err;
};

SessionResult run_session(
    const std::string& model_path,
    const std::string& engram_path,
    const std::vector<std::string>& extra_sets,
    const std::string& stdin_jsonl,
    int timeout_s = 1200,
    const std::string& wait_final_id = "",
    const std::string& post_jsonl = "") {
    TempDir empty_path_dir;
    const std::vector<std::string> env{"PATH=" + empty_path_dir.root().string()};

    std::vector<std::string> argv{
        AMIOM_BIN,
        "--model",
        model_path,
        "--engram-file",
        engram_path,
        "--drafter",
        "off",
        "--set",
        "device.ids=[0,1,2,3]",
        "--set",
        "context_length=8192",
        "--set",
        "memory.cap_mib=218000",
        "--set",
        "moe.host_fill=true"};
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

    p.write(stdin_jsonl);
    if (!wait_final_id.empty() && !post_jsonl.empty()) {
        const bool got_final =
            p.wait_line(
                 Subprocess::Stream::out,
                 [&](const std::string& l) {
                     const json j = json::parse(l, nullptr, false);
                     return j.is_object() && j.value("type", "") == "final" && j.value("id", "") == wait_final_id;
                 },
                 deadline)
                .has_value();
        REQUIRE_MESSAGE(got_final, "timed out waiting for final of ", wait_final_id);
        p.write(post_jsonl);
    }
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

    SessionResult res;
    for (const auto& l : fin.out) {
        const json j = json::parse(l.text, nullptr, false);
        if (j.is_object()) {
            res.out.push_back(j);
        }
    }
    for (const auto& l : fin.err) {
        const json j = json::parse(l.text, nullptr, false);
        if (j.is_object()) {
            res.err.push_back(j);
        }
    }
    return res;
}

std::vector<std::int32_t> tokens_of(const std::vector<json>& events, const std::string& id) {
    std::vector<std::int32_t> toks;
    for (const json& j : events) {
        if (j.value("type", "") == "token" && j.value("id", "") == id) {
            toks.push_back(j.at("token").get<std::int32_t>());
        }
    }
    return toks;
}

const json& final_of(const std::vector<json>& events, const std::string& id) {
    for (const json& j : events) {
        if (j.value("type", "") == "final" && j.value("id", "") == id) {
            return j;
        }
    }
    FAIL("missing final event for id=", id);
    return events.front();
}

std::pair<double, double> compare_scores(
    const std::vector<json>& ref_events,
    const std::string& ref_id,
    const std::vector<json>& test_events,
    const std::string& test_id) {
    struct Row {
        int pos = 0;
        std::vector<std::pair<int, double>> top;
    };
    auto collect = [](const std::vector<json>& evs, const std::string& id) {
        std::vector<Row> rows;
        for (const json& j : evs) {
            if (j.value("type", "") == "score" && j.value("id", "") == id) {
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

    const auto ref_rows = collect(ref_events, ref_id);
    const auto test_rows = collect(test_events, test_id);
    REQUIRE(ref_rows.size() == test_rows.size());
    REQUIRE(!ref_rows.empty());

    double max_diff = 0.0;
    double kl_sum = 0.0;
    for (std::size_t i = 0; i < ref_rows.size(); ++i) {
        REQUIRE(ref_rows[i].pos == test_rows[i].pos);
        std::unordered_map<int, double> tmap;
        tmap.reserve(test_rows[i].top.size());
        for (const auto& [ttid, tlp] : test_rows[i].top) {
            tmap[ttid] = tlp;
        }
        double kl = 0.0;
        for (const auto& [tid, lp_ref] : ref_rows[i].top) {
            const auto it = tmap.find(tid);
            const double lp_test = (it != tmap.end()) ? it->second : -30.0;
            if (it != tmap.end()) {
                max_diff = std::max(max_diff, std::abs(lp_ref - lp_test));
            }
            kl += std::exp(lp_ref) * (lp_ref - lp_test);
        }
        kl_sum += std::max(0.0, kl);
    }
    return {max_diff, kl_sum / static_cast<double>(ref_rows.size())};
}

}  // namespace

TEST_SUITE("long") {
    TEST_CASE("long_prompt_cache_soak_1214: SSD spill, restart, even/odd parity, and 4-way coalescing") {
        const std::string data_dir = env_or_default("AMIOM_DATA_DIR", "/v/data1/amiom");
        const std::string model_1214 = env_or_default(
            "AMIOM_MODEL",
            data_dir + "/models/deepseek-v4.1-flash-1214-mxfp4/deepseek-v4.1-flash-1214-mxfp4-00001-of-00003.gguf");
        const std::string engram_path = resolve_engram_path(model_1214);
        REQUIRE_MESSAGE(std::filesystem::exists(model_1214), "missing 1214 model: ", model_1214);
        REQUIRE_MESSAGE(std::filesystem::exists(engram_path), "missing shared engram: ", engram_path);

        TempDir ssd_tmp;
        const std::filesystem::path ssd_dir = ssd_tmp.root() / "ssd_soak";
        std::filesystem::create_directories(ssd_dir);
        const std::string ssd_dirs_set =
            "prompt_cache.ssd.dirs=" + json::array({{{"path", ssd_dir.string()}, {"max_gib", 16}}}).dump();

        // Even (2048) and odd (2049) prompts for Reproducible Mode parity across host and post-restart SSD tiers.
        auto even_prefix = build_tokens(2048, 17);
        auto even_seed_prompt = even_prefix;
        even_seed_prompt.push_back(120);
        even_seed_prompt.push_back(121);
        auto even_gen_prompt = even_prefix;
        even_gen_prompt.push_back(97);
        even_gen_prompt.push_back(98);
        auto even_score_seq = even_prefix;
        for (int t = 97; t < 105; ++t) {
            even_score_seq.push_back(t);
        }

        auto odd_prefix = build_tokens(2049, 31);
        auto odd_seed_prompt = odd_prefix;
        odd_seed_prompt.push_back(120);
        odd_seed_prompt.push_back(121);
        auto odd_gen_prompt = odd_prefix;
        odd_gen_prompt.push_back(97);
        odd_gen_prompt.push_back(98);
        auto odd_score_seq = odd_prefix;
        for (int t = 97; t < 105; ++t) {
            odd_score_seq.push_back(t);
        }

        // 1. Cold Reproducible Mode reference (Prompt Cache off): both greedy decode and score windows.
        std::string cold_jsonl;
        cold_jsonl +=
            json{{"type", "generate"}, {"id", "even_g"}, {"tokens", even_gen_prompt}, {"max_tokens", 64}}.dump() + "\n";
        cold_jsonl +=
            json{{"type", "score"}, {"id", "even_s"}, {"tokens", even_score_seq}, {"start", 2048}}.dump() + "\n";
        cold_jsonl +=
            json{{"type", "generate"}, {"id", "odd_g"}, {"tokens", odd_gen_prompt}, {"max_tokens", 64}}.dump() + "\n";
        cold_jsonl +=
            json{{"type", "score"}, {"id", "odd_s"}, {"tokens", odd_score_seq}, {"start", 2049}}.dump() + "\n";
        const SessionResult cold =
            run_session(model_1214, engram_path, {"reproducible=true", "prompt_cache.host.mib=0"}, cold_jsonl);

        // 2. Populate >=2x prefixes with tight Host Tier (16 MiB) to force host eviction + async SSD spillover,
        // verify bounded staging (<= 8 MiB), and check device-tier and host-tier restore parity vs cold full prefill.
        const std::vector<std::string> cache_sets = {
            "reproducible=true",
            "prompt_cache.reproducible=true",
            "prompt_cache.host.mib=16",
            "prompt_cache.min_tokens=512",
            ssd_dirs_set};
        std::string warm_jsonl;
        warm_jsonl +=
            json{
                {"type", "generate"},
                {"id", "seed_even"},
                {"tokens", even_seed_prompt},
                {"max_tokens", 2},
                {"cache", {{"entry", "soak-even"}, {"history_end", 2048}}}}
                .dump() +
            "\n";
        warm_jsonl +=
            json{
                {"type", "generate"},
                {"id", "even_g_dev"},
                {"tokens", even_gen_prompt},
                {"max_tokens", 64},
                {"cache", {{"entry", "soak-even"}}}}
                .dump() +
            "\n";
        warm_jsonl +=
            json{{"type", "score"}, {"id", "even_s_dev"}, {"tokens", even_score_seq}, {"start", 2048}}.dump() + "\n";
        warm_jsonl +=
            json{{"type", "generate"}, {"id", "disp_even"}, {"tokens", build_tokens(64, 91)}, {"max_tokens", 1}}
                .dump() +
            "\n";
        warm_jsonl +=
            json{{"type", "score"}, {"id", "even_s_host"}, {"tokens", even_score_seq}, {"start", 2048}}.dump() + "\n";
        warm_jsonl +=
            json{
                {"type", "generate"},
                {"id", "even_g_host"},
                {"tokens", even_gen_prompt},
                {"max_tokens", 64},
                {"cache", {{"entry", "soak-even"}}}}
                .dump() +
            "\n";
        warm_jsonl +=
            json{
                {"type", "generate"},
                {"id", "seed_odd"},
                {"tokens", odd_seed_prompt},
                {"max_tokens", 2},
                {"cache", {{"entry", "soak-odd"}, {"history_end", 2049}}}}
                .dump() +
            "\n";
        warm_jsonl +=
            json{
                {"type", "generate"},
                {"id", "odd_g_dev"},
                {"tokens", odd_gen_prompt},
                {"max_tokens", 64},
                {"cache", {{"entry", "soak-odd"}}}}
                .dump() +
            "\n";
        warm_jsonl +=
            json{{"type", "score"}, {"id", "odd_s_dev"}, {"tokens", odd_score_seq}, {"start", 2049}}.dump() + "\n";
        warm_jsonl +=
            json{{"type", "generate"}, {"id", "disp_odd"}, {"tokens", build_tokens(64, 92)}, {"max_tokens", 1}}.dump() +
            "\n";
        warm_jsonl +=
            json{{"type", "score"}, {"id", "odd_s_host"}, {"tokens", odd_score_seq}, {"start", 2049}}.dump() + "\n";
        warm_jsonl +=
            json{
                {"type", "generate"},
                {"id", "odd_g_host"},
                {"tokens", odd_gen_prompt},
                {"max_tokens", 64},
                {"cache", {{"entry", "soak-odd"}}}}
                .dump() +
            "\n";
        // Additional distinct prefixes to saturate the 16 MiB Host Tier and force eviction-driven async SSD spill.
        for (int k = 0; k < 7; ++k) {
            auto p = build_tokens(2048, 100 + k * 13);
            p.push_back(97);
            warm_jsonl +=
                json{
                    {"type", "generate"},
                    {"id", "spill_" + std::to_string(k)},
                    {"tokens", p},
                    {"max_tokens", 2},
                    {"cache", {{"entry", "spill-" + std::to_string(k)}, {"history_end", 2048}}}}
                    .dump() +
                "\n";
        }
        const std::string stats1_jsonl = json{{"type", "cache.stats"}, {"id", "stats1"}}.dump() + "\n";
        const SessionResult warm =
            run_session(model_1214, engram_path, cache_sets, warm_jsonl, 1200, "spill_6", stats1_jsonl);
        const json& stats1 = final_of(warm.out, "stats1").at("result");
        CHECK(stats1.at("counters").at("evictions").get<std::uint64_t>() > 0);
        CHECK(stats1.at("tiers").at("ssd").at("peak_staging_bytes").get<std::uint64_t>() <= 8ULL * 1024ULL * 1024ULL);

        // Device-tier and Host-tier parity vs cold full prefill.
        CHECK(final_of(warm.out, "even_g_dev").at("cached_tokens").get<std::int64_t>() == 2048);
        CHECK(final_of(warm.out, "even_s_dev").at("cached_tokens").get<std::int64_t>() == 2048);
        CHECK(final_of(warm.out, "even_g_host").at("cached_tokens").get<std::int64_t>() == 2048);
        CHECK(final_of(warm.out, "even_s_host").at("cached_tokens").get<std::int64_t>() == 2048);
        CHECK(final_of(warm.out, "odd_g_dev").at("cached_tokens").get<std::int64_t>() == 2049);
        CHECK(final_of(warm.out, "odd_s_dev").at("cached_tokens").get<std::int64_t>() == 2049);
        CHECK(final_of(warm.out, "odd_g_host").at("cached_tokens").get<std::int64_t>() == 2049);
        CHECK(final_of(warm.out, "odd_s_host").at("cached_tokens").get<std::int64_t>() == 2049);

        CHECK(tokens_of(warm.out, "even_g_dev") == tokens_of(cold.out, "even_g"));
        CHECK(tokens_of(warm.out, "even_g_host") == tokens_of(cold.out, "even_g"));
        CHECK(tokens_of(warm.out, "odd_g_dev") == tokens_of(cold.out, "odd_g"));
        CHECK(tokens_of(warm.out, "odd_g_host") == tokens_of(cold.out, "odd_g"));

        const auto [de_d, de_kl] = compare_scores(cold.out, "even_s", warm.out, "even_s_dev");
        const auto [he_d, he_kl] = compare_scores(cold.out, "even_s", warm.out, "even_s_host");
        const auto [do_d, do_kl] = compare_scores(cold.out, "odd_s", warm.out, "odd_s_dev");
        const auto [ho_d, ho_kl] = compare_scores(cold.out, "odd_s", warm.out, "odd_s_host");
        MESSAGE(
            "Device parity vs cold: even max|d|=",
            de_d,
            " kl=",
            de_kl,
            " | odd max|d|=",
            do_d,
            " kl=",
            do_kl,
            " | Host parity vs cold: even max|d|=",
            he_d,
            " kl=",
            he_kl,
            " | odd max|d|=",
            ho_d,
            " kl=",
            ho_kl);
        CHECK(de_d <= 1e-3);
        CHECK(de_kl <= 1e-3);
        CHECK(he_d <= 1e-3);
        CHECK(he_kl <= 1e-3);
        CHECK(do_d <= 1e-3);
        CHECK(do_kl <= 1e-3);
        CHECK(ho_d <= 1e-3);
        CHECK(ho_kl <= 1e-3);

        // 3. Restart engine against populated SSD Tier: verify discovery, cached_tokens == plen, and even/odd parity.
        std::string ssd_jsonl;
        ssd_jsonl += json{{"type", "cache.stats"}, {"id", "stats2"}}.dump() + "\n";
        ssd_jsonl +=
            json{{"type", "score"}, {"id", "even_s"}, {"tokens", even_score_seq}, {"start", 2048}}.dump() + "\n";
        ssd_jsonl +=
            json{
                {"type", "generate"},
                {"id", "even_g"},
                {"tokens", even_gen_prompt},
                {"max_tokens", 64},
                {"cache", {{"entry", "soak-even"}}}}
                .dump() +
            "\n";
        ssd_jsonl += json{{"type", "score"}, {"id", "odd_s"}, {"tokens", odd_score_seq}, {"start", 2049}}.dump() + "\n";
        ssd_jsonl +=
            json{
                {"type", "generate"},
                {"id", "odd_g"},
                {"tokens", odd_gen_prompt},
                {"max_tokens", 64},
                {"cache", {{"entry", "soak-odd"}}}}
                .dump() +
            "\n";
        const SessionResult post_restart = run_session(model_1214, engram_path, cache_sets, ssd_jsonl);

        const json& stats2 = final_of(post_restart.out, "stats2").at("result");
        CHECK(stats2.at("tiers").at("ssd").at("used_bytes").get<std::uint64_t>() > 0);
        CHECK(stats2.at("tiers").at("ssd").at("peak_staging_bytes").get<std::uint64_t>() <= 8ULL * 1024ULL * 1024ULL);
        CHECK(final_of(post_restart.out, "even_s").at("cached_tokens").get<std::int64_t>() == 2048);
        CHECK(final_of(post_restart.out, "even_g").at("cached_tokens").get<std::int64_t>() == 2048);
        CHECK(final_of(post_restart.out, "odd_s").at("cached_tokens").get<std::int64_t>() == 2049);
        CHECK(final_of(post_restart.out, "odd_g").at("cached_tokens").get<std::int64_t>() == 2049);

        CHECK(tokens_of(post_restart.out, "even_g") == tokens_of(cold.out, "even_g"));
        CHECK(tokens_of(post_restart.out, "odd_g") == tokens_of(cold.out, "odd_g"));
        const auto [even_diff, even_kl] = compare_scores(cold.out, "even_s", post_restart.out, "even_s");
        const auto [odd_diff, odd_kl] = compare_scores(cold.out, "odd_s", post_restart.out, "odd_s");
        MESSAGE(
            "SSD post-restart parity vs cold: even max|d|=",
            even_diff,
            " kl=",
            even_kl,
            " | odd max|d|=",
            odd_diff,
            " kl=",
            odd_kl);
        CHECK(even_diff <= 1e-3);
        CHECK(even_kl <= 1e-3);
        CHECK(odd_diff <= 1e-3);
        CHECK(odd_kl <= 1e-3);

        // 4. Smart Restore Points (head, pre-answer surviving <think> stripping, learned fork below[] DAG).
        const auto sys_toks = build_tokens(512, 41);
        std::vector<std::int32_t> user_toks(512);
        for (std::size_t i = 0; i < user_toks.size(); ++i) {
            user_toks[i] = 65 + static_cast<std::int32_t>((i * 11 + 43) % 26);
        }
        std::vector<std::int32_t> think_toks(256);
        std::vector<std::int32_t> ans_toks(256);
        for (std::size_t i = 0; i < 256; ++i) {
            think_toks[i] = 65 + static_cast<std::int32_t>((i * 13 + 47) % 26);
            ans_toks[i] = 65 + static_cast<std::int32_t>((i * 17 + 53) % 26);
        }
        std::vector<std::int32_t> smart_prompt = sys_toks;
        smart_prompt.insert(smart_prompt.end(), user_toks.begin(), user_toks.end());
        smart_prompt.insert(smart_prompt.end(), think_toks.begin(), think_toks.end());
        smart_prompt.insert(smart_prompt.end(), ans_toks.begin(), ans_toks.end());

        std::vector<std::int32_t> head_reuse = sys_toks;
        for (std::size_t i = 0; i < 256; ++i) {
            head_reuse.push_back(65 + static_cast<std::int32_t>((i * 19 + 59) % 26));
        }
        std::vector<std::int32_t> pre_ans_reuse = sys_toks;
        pre_ans_reuse.insert(pre_ans_reuse.end(), user_toks.begin(), user_toks.end());
        for (std::size_t i = 0; i < 256; ++i) {
            pre_ans_reuse.push_back(65 + static_cast<std::int32_t>((i * 23 + 61) % 26));
        }

        const auto fork_shared = build_tokens(1024, 67);
        auto make_fork = [&](int branch) {
            std::vector<std::int32_t> v = fork_shared;
            for (std::size_t i = 0; i < 256; ++i) {
                v.push_back(65 + static_cast<std::int32_t>((i * 3 + branch) % 26));
            }
            return v;
        };

        std::string smart_jsonl;
        smart_jsonl +=
            json{
                {"type", "generate"},
                {"id", "smart_seed"},
                {"tokens", smart_prompt},
                {"max_tokens", 2},
                {"temperature", 0.0},
                {"cache",
                 {{"entry", "smart-chat"},
                  {"segments",
                   json::array(
                       {{{"end", 512}, {"kind", "system"}},
                        {{"end", 1024}, {"kind", "user"}},
                        {{"end", 1280}, {"kind", "reasoning"}},
                        {{"end", 1536}, {"kind", "generated"}}})}}}}
                .dump() +
            "\n";
        smart_jsonl +=
            json{{"type", "generate"}, {"id", "smart_disp1"}, {"tokens", build_tokens(64, 191)}, {"max_tokens", 1}}
                .dump() +
            "\n";
        smart_jsonl +=
            json{{"type", "generate"}, {"id", "smart_head"}, {"tokens", head_reuse}, {"max_tokens", 2}}.dump() + "\n";
        smart_jsonl +=
            json{{"type", "generate"}, {"id", "smart_disp2"}, {"tokens", build_tokens(64, 192)}, {"max_tokens", 1}}
                .dump() +
            "\n";
        smart_jsonl +=
            json{{"type", "generate"}, {"id", "smart_pre_answer"}, {"tokens", pre_ans_reuse}, {"max_tokens", 2}}
                .dump() +
            "\n";
        smart_jsonl +=
            json{{"type", "generate"}, {"id", "smart_disp3"}, {"tokens", build_tokens(64, 193)}, {"max_tokens", 1}}
                .dump() +
            "\n";
        smart_jsonl +=
            json{
                {"type", "generate"},
                {"id", "smart_fork_a"},
                {"tokens", make_fork(1)},
                {"max_tokens", 2},
                {"cache", {{"entry", "smart-fork-a"}}}}
                .dump() +
            "\n";
        smart_jsonl +=
            json{
                {"type", "generate"},
                {"id", "smart_fork_b"},
                {"tokens", make_fork(2)},
                {"max_tokens", 2},
                {"cache", {{"entry", "smart-fork-b"}}}}
                .dump() +
            "\n";
        smart_jsonl +=
            json{{"type", "generate"}, {"id", "smart_disp4"}, {"tokens", build_tokens(64, 194)}, {"max_tokens", 1}}
                .dump() +
            "\n";
        smart_jsonl +=
            json{
                {"type", "generate"},
                {"id", "smart_fork_c"},
                {"tokens", make_fork(3)},
                {"max_tokens", 2},
                {"cache", {{"entry", "smart-fork-c"}}}}
                .dump() +
            "\n";
        const std::string smart_stats_jsonl = json{{"type", "cache.stats"}, {"id", "smart_stats"}}.dump() + "\n";
        const SessionResult smart = run_session(
            model_1214,
            engram_path,
            {"prompt_cache.host.mib=64", "prompt_cache.min_tokens=512"},
            smart_jsonl,
            1200,
            "smart_fork_c",
            smart_stats_jsonl);
        CHECK(final_of(smart.out, "smart_head").at("cached_tokens").get<std::int64_t>() >= 512);
        CHECK(final_of(smart.out, "smart_pre_answer").at("cached_tokens").get<std::int64_t>() >= 1024);
        CHECK(final_of(smart.out, "smart_fork_c").at("cached_tokens").get<std::int64_t>() >= 1024);
        const json& sstats = final_of(smart.out, "smart_stats").at("result");
        CHECK(sstats.at("tiers").at("host").at("points").get<std::uint64_t>() > 0);

        // 5. 4-way leader-follower prefill coalescing (4 concurrent requests sharing 1024 prefix tokens).
        const auto shared = build_tokens(1024, 77);
        std::string coal_jsonl;
        for (int i = 0; i < 4; ++i) {
            auto p = shared;
            for (int j = 0; j < 16; ++j) {
                p.push_back(65 + ((i * 7 + j) % 26));
            }
            coal_jsonl +=
                json{
                    {"type", "generate"},
                    {"id", "coal_" + std::to_string(i)},
                    {"tokens", p},
                    {"max_tokens", 4},
                    {"temperature", 0.0}}
                    .dump() +
                "\n";
        }
        const SessionResult coal = run_session(
            model_1214,
            engram_path,
            {"sessions=4", "prompt_cache.host.mib=64", "prompt_cache.min_tokens=512"},
            coal_jsonl);
        int coalesced = 0;
        for (int i = 0; i < 4; ++i) {
            const json& f = final_of(coal.out, "coal_" + std::to_string(i));
            CHECK(f.value("finish_reason", "") != "error");
            if (f.at("cached_tokens").get<std::int64_t>() >= 512) {
                ++coalesced;
            }
        }
        CHECK(coalesced >= 3);
    }
}
