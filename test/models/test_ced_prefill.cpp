// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/ced_prefill.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/model/kv_reach.hpp"
#include "amiom/model/layer_table.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/model/step_state.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/placement/hysteresis_policy.hpp"
#include "models/deepseek/cold_expert_baseline.hpp"

namespace {

using amiom::model::ced_exact_tail_rows;
using amiom::model::ced_kv_reach_lag;
using amiom::model::CedChunk;
using amiom::model::CedChunkPlan;
using amiom::model::CedConfig;
using amiom::model::KvReach;
using amiom::model::LayerTable;
using amiom::model::ModelArgs;
using amiom::model::plan_ced_prefill;
using amiom::model::skip_layout;
using amiom::model::SkipLayout;

inline constexpr std::string_view kDs41ConfigJson = R"json(
{
    "vocab_size": 129280,
    "dim": 5120,
    "moe_inter_dim": 2304,
    "n_layers": 40,
    "n_mtp_layers": 3,
    "dspark_block_size": 5,
    "dspark_noise_token_id": 128799,
    "dspark_target_layer_ids": [37, 38, 39],
    "dspark_markov_rank": 256,
    "dspark_n_routed_experts": 128,
    "dspark_n_activated_experts": 3,
    "n_heads": 64,
    "n_routed_experts": 384,
    "n_shared_experts": 1,
    "n_activated_experts": 6,
    "score_func": "sqrtsoftplus",
    "route_scale": 1.5,
    "swiglu_limit": 10.0,
    "q_lora_rank": 1280,
    "head_dim": 512,
    "rope_head_dim": 64,
    "norm_eps": 1e-20,
    "o_groups": 8,
    "o_lora_rank": 1024,
    "window_size": 128,
    "kv_source_layers": [2, 8, 14, 20],
    "index_source_layers": [2, 8, 14, 20, 24, 28, 32, 36],
    "original_seq_len": 65536,
    "rope_theta": 10000,
    "rope_factor": 16,
    "beta_fast": 32,
    "beta_slow": 1,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 512,
    "candidate_source_layer": 20,
    "candidate_topk_blocks": 2048,
    "candidate_block_size": 8,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-06,
    "engram_layer_ids": [1, 14],
    "engram_vocab_size": 16000000,
    "engram_num_embeddings": [384006168, 384016682],
    "engram_max_ngram_size": 4,
    "engram_pad_id": 2,
    "engram_compressed_vocab_size": 99092,
    "compress_rope_theta": 160000,
    "compress_ratios": [0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]
}
)json";

ModelArgs make_ds41_args() { return ModelArgs::parse(kDs41ConfigJson); }

void verify_plan_invariants(const CedChunkPlan& plan, std::int64_t prompt_len, std::uint32_t chunk_tokens) {
    CHECK(plan.prompt_len == prompt_len);
    REQUIRE(!plan.chunks.empty());

    std::int64_t cursor = 0;
    std::int64_t skipped = 0;
    for (std::size_t i = 0u; i < plan.chunks.size(); ++i) {
        const CedChunk& c = plan.chunks[i];
        CHECK(c.row_begin == cursor);
        CHECK(c.row_count > 0u);
        CHECK(c.row_count <= chunk_tokens);
        CHECK(c.run_head == (i + 1u == plan.chunks.size()));
        if (c.skip_upper_layers) {
            skipped += c.row_count;
            CHECK(c.tap_row_count == 0u);
            CHECK(!c.run_head);
        }
        cursor += c.row_count;
    }
    CHECK(cursor == prompt_len);
    CHECK(plan.skipped_rows == skipped);
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("ced_exact_tail_rows and ced_kv_reach_lag compute 2541 and 2413 on 40-layer DS4.1") {
        const ModelArgs args = make_ds41_args();
        const SkipLayout layout = skip_layout(args);
        CHECK(layout.source == 20);

        CHECK(ced_exact_tail_rows(args, layout) == 2541);

        const CedConfig enabled{};
        CHECK(ced_kv_reach_lag(args, layout, enabled) == 2413);

        CedConfig disabled{};
        disabled.enable_ced = false;
        CHECK(ced_kv_reach_lag(args, layout, disabled) == 0);

        // Invalid ModelArgs / SkipLayout rejected
        ModelArgs bad_layers = args;
        bad_layers.n_layers = 0;
        CHECK_THROWS_AS((void)ced_exact_tail_rows(bad_layers, layout), std::invalid_argument);

        ModelArgs bad_window = args;
        bad_window.window_size = 1;
        CHECK_THROWS_AS((void)ced_exact_tail_rows(bad_window, layout), std::invalid_argument);

        CHECK_THROWS_AS((void)ced_exact_tail_rows(args, SkipLayout{.source = -1, .tail = 0}), std::invalid_argument);
        CHECK_THROWS_AS((void)ced_exact_tail_rows(args, SkipLayout{.source = 40, .tail = 0}), std::invalid_argument);
    }

    TEST_CASE("plan_ced_prefill produces zero skips for T <= 2560 and when enable_ced is false") {
        const ModelArgs args = make_ds41_args();
        const SkipLayout layout = skip_layout(args);
        const CedConfig default_cfg{};

        for (const std::int64_t T : {1, 128, 2541, 2560}) {
            const CedChunkPlan plan = plan_ced_prefill(T, 2048, {}, default_cfg, args, layout);
            verify_plan_invariants(plan, T, 2048);
            CHECK(plan.exact_tail_rows == 2541);
            CHECK(plan.kv_reach_lag == 2413);
            CHECK(plan.skipped_rows == 0);
            for (const CedChunk& c : plan.chunks) {
                CHECK(!c.skip_upper_layers);
            }
        }

        CedConfig disabled_cfg{};
        disabled_cfg.enable_ced = false;
        const CedChunkPlan disabled_plan = plan_ced_prefill(10000, 2048, {}, disabled_cfg, args, layout);
        verify_plan_invariants(disabled_plan, 10000, 2048);
        CHECK(disabled_plan.exact_tail_rows == 2541);
        CHECK(disabled_plan.kv_reach_lag == 0);
        CHECK(disabled_plan.skipped_rows == 0);
        REQUIRE(disabled_plan.chunks.size() == 5u);
        for (const CedChunk& c : disabled_plan.chunks) {
            CHECK(!c.skip_upper_layers);
        }
    }

    TEST_CASE("plan_ced_prefill splits T = 3800 and T = 65536 cleanly at exact skip/full boundaries") {
        const ModelArgs args = make_ds41_args();
        const SkipLayout layout = skip_layout(args);
        const CedConfig cfg{};

        // T = 3800, chunk_tokens = 2048 -> skip [0, 1240), full [1240, 3288) + [3288, 3800)
        const CedChunkPlan p3800 = plan_ced_prefill(3800, 2048, {}, cfg, args, layout);
        verify_plan_invariants(p3800, 3800, 2048);
        CHECK(p3800.skipped_rows == 1240);
        REQUIRE(p3800.chunks.size() == 3u);
        CHECK(p3800.chunks[0].row_begin == 0);
        CHECK(p3800.chunks[0].row_count == 1240u);
        CHECK(p3800.chunks[0].skip_upper_layers);
        CHECK(p3800.chunks[1].row_begin == 1240);
        CHECK(p3800.chunks[1].row_count == 2048u);
        CHECK(!p3800.chunks[1].skip_upper_layers);
        CHECK(p3800.chunks[2].row_begin == 3288);
        CHECK(p3800.chunks[2].row_count == 512u);
        CHECK(!p3800.chunks[2].skip_upper_layers);
        CHECK(p3800.chunks[2].run_head);

        // T = 3800, chunk_tokens = 500 -> skip [0, 500), [500, 1000), [1000, 1240); full [1240, 3800) in 500-row chunks
        const CedChunkPlan p3800_500 = plan_ced_prefill(3800, 500, {}, cfg, args, layout);
        verify_plan_invariants(p3800_500, 3800, 500);
        CHECK(p3800_500.skipped_rows == 1240);
        REQUIRE(p3800_500.chunks.size() == 9u);
        CHECK(p3800_500.chunks[2].row_begin == 1000);
        CHECK(p3800_500.chunks[2].row_count == 240u);
        CHECK(p3800_500.chunks[2].skip_upper_layers);
        CHECK(p3800_500.chunks[3].row_begin == 1240);
        CHECK(p3800_500.chunks[3].row_count == 500u);
        CHECK(!p3800_500.chunks[3].skip_upper_layers);

        // T = 65536, chunk_tokens = 2048 -> skip [0, 62976) (30 * 2048 + 1536), full [62976, 65536) (2048 + 512)
        const CedChunkPlan p64k = plan_ced_prefill(65536, 2048, {}, cfg, args, layout);
        verify_plan_invariants(p64k, 65536, 2048);
        CHECK(p64k.skipped_rows == 62976);
        REQUIRE(p64k.chunks.size() == 33u);
        for (std::size_t i = 0u; i < 30u; ++i) {
            CHECK(p64k.chunks[i].row_begin == static_cast<std::int64_t>(i) * 2048);
            CHECK(p64k.chunks[i].row_count == 2048u);
            CHECK(p64k.chunks[i].skip_upper_layers);
        }
        CHECK(p64k.chunks[30].row_begin == 61440);
        CHECK(p64k.chunks[30].row_count == 1536u);
        CHECK(p64k.chunks[30].skip_upper_layers);
        CHECK(p64k.chunks[31].row_begin == 62976);
        CHECK(p64k.chunks[31].row_count == 2048u);
        CHECK(!p64k.chunks[31].skip_upper_layers);
        CHECK(p64k.chunks[32].row_begin == 65024);
        CHECK(p64k.chunks[32].row_count == 512u);
        CHECK(!p64k.chunks[32].skip_upper_layers);
        CHECK(p64k.chunks[32].run_head);
    }

    TEST_CASE("plan_ced_prefill protects full_from_positions Restore Points and aligns chunk boundaries") {
        const ModelArgs args = make_ds41_args();
        const SkipLayout layout = skip_layout(args);
        const CedConfig cfg{};

        // Mid-prompt Restore Point R = 4000 on T = 10000:
        // [0, 1440) skip -> [1440, 4000) full (2048 + 512) -> [4000, 7440) skip (2048 + 1392) -> [7440, 10000) full
        const std::array<std::int64_t, 1> rp_mid{4000};
        const CedChunkPlan plan = plan_ced_prefill(10000, 2048, rp_mid, cfg, args, layout);
        verify_plan_invariants(plan, 10000, 2048);
        CHECK(plan.skipped_rows == 1440 + 3440);
        REQUIRE(plan.chunks.size() == 7u);

        CHECK(plan.chunks[0].row_begin == 0);
        CHECK(plan.chunks[0].row_count == 1440u);
        CHECK(plan.chunks[0].skip_upper_layers);

        CHECK(plan.chunks[1].row_begin == 1440);
        CHECK(plan.chunks[1].row_count == 2048u);
        CHECK(!plan.chunks[1].skip_upper_layers);

        CHECK(plan.chunks[2].row_begin == 3488);
        CHECK(plan.chunks[2].row_count == 512u);
        CHECK(!plan.chunks[2].skip_upper_layers);
        CHECK(plan.chunks[2].row_begin + plan.chunks[2].row_count == 4000);

        CHECK(plan.chunks[3].row_begin == 4000);
        CHECK(plan.chunks[3].row_count == 2048u);
        CHECK(plan.chunks[3].skip_upper_layers);

        CHECK(plan.chunks[4].row_begin == 6048);
        CHECK(plan.chunks[4].row_count == 1392u);
        CHECK(plan.chunks[4].skip_upper_layers);

        CHECK(plan.chunks[5].row_begin == 7440);
        CHECK(plan.chunks[5].row_count == 2048u);
        CHECK(!plan.chunks[5].skip_upper_layers);

        CHECK(plan.chunks[6].row_begin == 9488);
        CHECK(plan.chunks[6].row_count == 512u);
        CHECK(!plan.chunks[6].skip_upper_layers);
        CHECK(plan.chunks[6].run_head);

        // Overlapping, unsorted, duplicate full_from_positions merge cleanly and still split at every R
        const std::array<std::int64_t, 3> rp_overlap{4000, 3000, 4000};
        const CedChunkPlan overlap_plan = plan_ced_prefill(6000, 2048, rp_overlap, cfg, args, layout);
        verify_plan_invariants(overlap_plan, 6000, 2048);
        // Protected: [440, 3000), [1440, 4000), [3440, 6000) -> merged full [440, 6000), skip [0, 440)
        CHECK(overlap_plan.skipped_rows == 440);
        auto ends_at = [&](std::int64_t R) {
            return std::any_of(overlap_plan.chunks.begin(), overlap_plan.chunks.end(), [&](const CedChunk& c) {
                return !c.skip_upper_layers && (c.row_begin + c.row_count == R);
            });
        };
        CHECK(ends_at(3000));
        CHECK(ends_at(4000));
        CHECK(ends_at(6000));

        // Early R <= prefill_keep_tokens clamps protection start to 0
        const std::array<std::int64_t, 1> rp_early{1000};
        const CedChunkPlan early_plan = plan_ced_prefill(10000, 2048, rp_early, cfg, args, layout);
        verify_plan_invariants(early_plan, 10000, 2048);
        CHECK(early_plan.chunks[0].row_begin == 0);
        CHECK(early_plan.chunks[0].row_count == 1000u);
        CHECK(!early_plan.chunks[0].skip_upper_layers);
        CHECK(early_plan.chunks[1].row_begin == 1000);
        CHECK(early_plan.chunks[1].skip_upper_layers);
        CHECK(early_plan.skipped_rows == 6440);

        // Out-of-range full_from_positions rejected
        const std::array<std::int64_t, 1> bad_zero{0};
        const std::array<std::int64_t, 1> bad_neg{-10};
        const std::array<std::int64_t, 1> bad_over{10001};
        CHECK_THROWS_AS((void)plan_ced_prefill(10000, 2048, bad_zero, cfg, args, layout), std::invalid_argument);
        CHECK_THROWS_AS((void)plan_ced_prefill(10000, 2048, bad_neg, cfg, args, layout), std::invalid_argument);
        CHECK_THROWS_AS((void)plan_ced_prefill(10000, 2048, bad_over, cfg, args, layout), std::invalid_argument);
    }

    TEST_CASE("plan_ced_prefill supports opt-in 140 mode and rejects invalid config or arguments") {
        const ModelArgs args = make_ds41_args();
        const SkipLayout layout = skip_layout(args);

        CedConfig fast140{};
        fast140.prefill_keep_tokens = 140;
        const CedChunkPlan p140 = plan_ced_prefill(3800, 2048, {}, fast140, args, layout);
        verify_plan_invariants(p140, 3800, 2048);
        CHECK(p140.skipped_rows == 3660);
        REQUIRE(p140.chunks.size() == 3u);
        CHECK(p140.chunks[0].row_begin == 0);
        CHECK(p140.chunks[0].row_count == 2048u);
        CHECK(p140.chunks[0].skip_upper_layers);
        CHECK(p140.chunks[1].row_begin == 2048);
        CHECK(p140.chunks[1].row_count == 1612u);
        CHECK(p140.chunks[1].skip_upper_layers);
        CHECK(p140.chunks[2].row_begin == 3660);
        CHECK(p140.chunks[2].row_count == 140u);
        CHECK(!p140.chunks[2].skip_upper_layers);
        CHECK(p140.chunks[2].tap_start_row == 12u);
        CHECK(p140.chunks[2].tap_row_count == 128u);
        CHECK(p140.chunks[2].tap_dst_row == 0u);
        CHECK(p140.chunks[2].run_head);

        // Minimum allowed keep = 128 succeeds
        CedConfig fast128{};
        fast128.prefill_keep_tokens = 128;
        const CedChunkPlan p128 = plan_ced_prefill(3800, 2048, {}, fast128, args, layout);
        verify_plan_invariants(p128, 3800, 2048);
        CHECK(p128.skipped_rows == 3672);
        CHECK(p128.chunks.back().row_count == 128u);
        CHECK(p128.chunks.back().tap_start_row == 0u);
        CHECK(p128.chunks.back().tap_row_count == 128u);
        CHECK(p128.chunks.back().tap_dst_row == 0u);

        // keep < 128 rejected
        CedConfig bad_keep{};
        bad_keep.prefill_keep_tokens = 127;
        CHECK_THROWS_AS((void)plan_ced_prefill(3800, 2048, {}, bad_keep, args, layout), std::invalid_argument);
        bad_keep.prefill_keep_tokens = 0;
        CHECK_THROWS_AS((void)plan_ced_prefill(3800, 2048, {}, bad_keep, args, layout), std::invalid_argument);

        // prompt_len <= 0, chunk_tokens == 0, sweep_tokens == 0 rejected
        const CedConfig ok_cfg{};
        CHECK_THROWS_AS((void)plan_ced_prefill(0, 2048, {}, ok_cfg, args, layout), std::invalid_argument);
        CHECK_THROWS_AS((void)plan_ced_prefill(-1, 2048, {}, ok_cfg, args, layout), std::invalid_argument);
        CHECK_THROWS_AS((void)plan_ced_prefill(100, 0, {}, ok_cfg, args, layout), std::invalid_argument);

        CedConfig bad_sweep{};
        bad_sweep.sweep_tokens = 0;
        CHECK_THROWS_AS((void)plan_ced_prefill(100, 64, {}, bad_sweep, args, layout), std::invalid_argument);

        // dspark_tap_rows > prefill_keep_tokens when enable_ced is true rejected
        CedConfig bad_tap{};
        bad_tap.prefill_keep_tokens = 140;
        bad_tap.dspark_tap_rows = 141;
        CHECK_THROWS_AS((void)plan_ced_prefill(3800, 2048, {}, bad_tap, args, layout), std::invalid_argument);
    }

    TEST_CASE("plan_ced_prefill slices 128-row PSK-DS taps across straddling chunks with zero extra upper layers") {
        const ModelArgs args = make_ds41_args();
        const SkipLayout layout = skip_layout(args);
        const CedConfig cfg{};

        // T = 2650, keep = 2560, chunk_tokens = 500 -> skip [0, 90); full [90, 590), [590, 1090),
        // [1090, 1590), [1590, 2090), [2090, 2590), [2590, 2650).
        // Tap window [2522, 2650) straddles chunks 5 and 6.
        const CedChunkPlan plan = plan_ced_prefill(2650, 500, {}, cfg, args, layout);
        verify_plan_invariants(plan, 2650, 500);
        REQUIRE(plan.chunks.size() == 7u);

        for (std::size_t i = 0u; i < 5u; ++i) {
            CHECK(plan.chunks[i].tap_start_row == 0u);
            CHECK(plan.chunks[i].tap_row_count == 0u);
            CHECK(plan.chunks[i].tap_dst_row == 0u);
        }

        CHECK(plan.chunks[5].row_begin == 2090);
        CHECK(plan.chunks[5].row_count == 500u);
        CHECK(plan.chunks[5].tap_start_row == 432u);  // 2522 - 2090
        CHECK(plan.chunks[5].tap_row_count == 68u);   // 2590 - 2522
        CHECK(plan.chunks[5].tap_dst_row == 0u);

        CHECK(plan.chunks[6].row_begin == 2590);
        CHECK(plan.chunks[6].row_count == 60u);
        CHECK(plan.chunks[6].tap_start_row == 0u);
        CHECK(plan.chunks[6].tap_row_count == 60u);
        CHECK(plan.chunks[6].tap_dst_row == 68u);

        // Short prompt T = 50 < 128 split across 2 chunks (32 + 18) captures all 50 rows
        const CedChunkPlan short_plan = plan_ced_prefill(50, 32, {}, cfg, args, layout);
        verify_plan_invariants(short_plan, 50, 32);
        REQUIRE(short_plan.chunks.size() == 2u);
        CHECK(short_plan.chunks[0].tap_start_row == 0u);
        CHECK(short_plan.chunks[0].tap_row_count == 32u);
        CHECK(short_plan.chunks[0].tap_dst_row == 0u);
        CHECK(short_plan.chunks[1].tap_start_row == 0u);
        CHECK(short_plan.chunks[1].tap_row_count == 18u);
        CHECK(short_plan.chunks[1].tap_dst_row == 32u);

        // Opt-in 128-row tail with chunk_tokens = 50 runs zero extra upper layers outside last 128 rows
        CedConfig min_tail{};
        min_tail.prefill_keep_tokens = 128;
        const CedChunkPlan exact_128 = plan_ced_prefill(1000, 50, {}, min_tail, args, layout);
        verify_plan_invariants(exact_128, 1000, 50);
        CHECK(exact_128.skipped_rows == 872);
        std::uint32_t tap_total = 0u;
        std::int64_t full_total = 0;
        for (const CedChunk& c : exact_128.chunks) {
            if (!c.skip_upper_layers) {
                full_total += c.row_count;
                CHECK(c.tap_row_count == c.row_count);
                CHECK(c.tap_start_row == 0u);
                CHECK(c.tap_dst_row == tap_total);
                tap_total += c.tap_row_count;
            }
        }
        CHECK(full_total == 128);
        CHECK(tap_total == 128u);

        // dspark_tap_rows = 0 disables taps on all chunks
        CedConfig no_taps{};
        no_taps.dspark_tap_rows = 0;
        const CedChunkPlan no_tap_plan = plan_ced_prefill(3800, 2048, {}, no_taps, args, layout);
        for (const CedChunk& c : no_tap_plan.chunks) {
            CHECK(c.tap_row_count == 0u);
        }
    }

    TEST_CASE("KvReach with ced_kv_reach_lag rejects skipped Restore Points and accepts protected R and T") {
        const ModelArgs args = make_ds41_args();
        const SkipLayout layout = skip_layout(args);
        const CedConfig cfg{};
        const std::int64_t lag = ced_kv_reach_lag(args, layout, cfg);
        REQUIRE(lag == 2413);

        const std::array<std::int64_t, 1> full_from{4000};
        const CedChunkPlan plan = plan_ced_prefill(10000, 2048, full_from, cfg, args, layout);
        const LayerTable table_1s = LayerTable::build(args, 16384, 2048, 1);
        const LayerTable table_4s = LayerTable::build(args, 16384, 2048, 4);

        const std::array<std::pair<std::int32_t, std::int64_t>, 2> configs{
            {{1, table_1s.ring_slots()}, {4, table_4s.ring_slots()}}};
        for (const auto& [sessions, ring_slots] : configs) {
            KvReach reach(sessions, ring_slots, lag);
            bool checked_protected_r = false;

            for (const CedChunk& chunk : plan.chunks) {
                reach.fed(0, static_cast<std::int64_t>(chunk.row_count), chunk.skip_upper_layers);
                const std::int64_t pos = reach.position(0);

                if (chunk.skip_upper_layers) {
                    // Every Restore Point inside or at the end of a skipped chunk must be rejected
                    CHECK_THROWS_AS((void)reach.source(0, pos), std::invalid_argument);
                    if (pos >= 2) {
                        CHECK_THROWS_AS((void)reach.source(0, pos - 2), std::invalid_argument);
                    }
                } else if (pos == 4000) {
                    // Protected Restore Point R = 4000 is readable; earlier skipped/warmup positions are rejected
                    CHECK_NOTHROW((void)reach.source(0, 4000));
                    CHECK_THROWS_AS((void)reach.source(0, 1440), std::invalid_argument);
                    CHECK_THROWS_AS((void)reach.source(0, 3800), std::invalid_argument);
                    checked_protected_r = true;
                }
            }

            CHECK(checked_protected_r);
            CHECK(reach.position(0) == 10000);
            // Final prompt end R = 10000 is readable; skipped interval [4000, 7440) is rejected
            CHECK_NOTHROW((void)reach.source(0, 10000));
            CHECK_THROWS_AS((void)reach.source(0, 6000), std::invalid_argument);
            CHECK_THROWS_AS((void)reach.source(0, 7440), std::invalid_argument);
        }
    }
}

namespace {

ModelArgs make_synthetic_40l_args() {
    ModelArgs args;
    args.vocab_size = 256;
    args.dim = 512;
    args.n_layers = 40;
    args.head_dim = 512;
    args.index_head_dim = 128;
    args.window_size = 128;
    args.compress_ratios.assign(40, 1);
    args.compress_ratios[0] = 0;
    args.compress_ratios[1] = 0;
    for (int l = 2; l < 20; ++l) {
        args.compress_ratios[static_cast<std::size_t>(l)] = 2;
    }
    args.kv_source_layers = {2, 8, 14, 20};
    args.index_source_layers = {2, 8, 14, 20, 24, 28, 32, 36};
    args.candidate_source_layer = 20;
    args.n_activated_experts = 2;
    args.route_scale = 1.5;
    args.n_routed_experts = 4;
    args.moe_inter_dim = 256;
    args.swiglu_limit = 10.0;
    args.engram_layer_ids = {};
    args.norm_eps = 1e-20;
    args.hc_eps = 1e-6;
    args.hc_mult = 4;
    args.hc_sinkhorn_iters = 20;
    args.n_heads = 8;
    args.q_lora_rank = 128;
    args.rope_head_dim = 64;
    args.o_groups = 2;
    args.o_lora_rank = 128;
    args.original_seq_len = 65536;
    args.rope_theta = 10000.0;
    args.compress_rope_theta = 160000.0;
    args.rope_factor = 16.0;
    args.beta_fast = 32.0;
    args.beta_slow = 1.0;
    return args;
}

std::vector<std::byte> make_finite_mxfp4_payload(std::size_t rows, std::size_t cols, std::size_t experts, int seed) {
    const std::size_t blocks_per_row = cols / 32u;
    const std::size_t total_blocks = experts * rows * blocks_per_row;
    std::vector<std::byte> buf(total_blocks * 17u);
    for (std::size_t b = 0u; b < total_blocks; ++b) {
        std::byte* p = buf.data() + b * 17u;
        p[0] = static_cast<std::byte>(122u + ((b + static_cast<std::size_t>(seed)) % 3u));
        for (std::size_t i = 0u; i < 16u; ++i) {
            const std::uint8_t lo =
                static_cast<std::uint8_t>((b * 7u + i * 3u + static_cast<std::size_t>(seed)) & 0x0Fu);
            const std::uint8_t hi =
                static_cast<std::uint8_t>((b * 11u + i * 5u + static_cast<std::size_t>(seed) + 1u) & 0x0Fu);
            p[1u + i] = static_cast<std::byte>((hi << 4u) | lo);
        }
    }
    return buf;
}

amiom::Tensor make_det_bf16_tensor(amiom::Shape shape, float scale, int seed, amiom::Device& dev) {
    const std::size_t n = shape.numel();
    std::vector<std::uint16_t> host(n);
    for (std::size_t i = 0u; i < n; ++i) {
        const std::uint32_t h = static_cast<std::uint32_t>(
            (i * 2654435761ULL) ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(seed)) * 2246822519ULL));
        const float v = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * scale;
        host[i] = amiom::BFloat16::from_float_rne(v).bits;
    }
    return amiom::Tensor::from_vector<std::uint16_t>(host, std::move(shape), amiom::DataType::BF16, dev);
}

amiom::Tensor make_det_f32_tensor(amiom::Shape shape, float val, amiom::Device& dev) {
    std::vector<float> host(shape.numel(), val);
    return amiom::Tensor::from_vector<float>(host, std::move(shape), amiom::DataType::F32, dev);
}

amiom::model::DenseMatrixWeight make_bf16_dense(amiom::Shape shape, float scale, int seed, amiom::Device& dev) {
    amiom::model::DenseMatrixWeight w;
    w.kind = amiom::model::DenseMatrixWeight::Kind::Bf16;
    w.raw = make_det_bf16_tensor(std::move(shape), scale, seed, dev);
    return w;
}

amiom::model::BackboneWeights make_synthetic_40l_weights(amiom::Device& dev) {
    const ModelArgs args = make_synthetic_40l_args();
    const auto D = static_cast<std::size_t>(args.dim);
    const auto I = static_cast<std::size_t>(args.moe_inter_dim);
    const auto H = static_cast<std::size_t>(args.n_heads);
    const auto HD = static_cast<std::size_t>(args.head_dim);
    const auto Q = static_cast<std::size_t>(args.q_lora_rank);
    const auto OG = static_cast<std::size_t>(args.o_groups);
    const auto OL = static_cast<std::size_t>(args.o_lora_rank);
    const auto E = static_cast<std::size_t>(args.n_routed_experts);
    constexpr std::size_t kIdxH = 32;
    const auto ID = static_cast<std::size_t>(args.index_head_dim);

    amiom::model::BackboneWeights bw;
    bw.args = args;
    bw.world_size = 1;

    std::vector<std::byte> emb_raw(static_cast<std::size_t>(args.vocab_size) * D * sizeof(std::uint16_t));
    auto* emb_u16 = reinterpret_cast<std::uint16_t*>(emb_raw.data());
    for (std::size_t t = 0u; t < static_cast<std::size_t>(args.vocab_size); ++t) {
        for (std::size_t d = 0u; d < D; ++d) {
            const float v = std::sin(static_cast<float>(t * 17u + d) * 0.05f) * 0.25f;
            emb_u16[t * D + d] = amiom::BFloat16::from_float_rne(v).bits;
        }
    }
    bw.embed = amiom::model::TokenEmbedding::from_raw(amiom::gguf::Type::BF16, args.vocab_size, D, std::move(emb_raw));

    const amiom::Tensor norm_d = make_det_f32_tensor(amiom::Shape{D}, 1.0f, dev);
    const amiom::Tensor norm_q = make_det_f32_tensor(amiom::Shape{Q}, 1.0f, dev);
    const amiom::Tensor norm_hd = make_det_f32_tensor(amiom::Shape{HD}, 1.0f, dev);
    const amiom::Tensor norm_idx = make_det_f32_tensor(amiom::Shape{ID}, 1.0f, dev);
    const amiom::Tensor sink_h = make_det_f32_tensor(amiom::Shape{H}, 0.0f, dev);
    const amiom::Tensor hc_fn = make_det_f32_tensor(amiom::Shape{24u, 4u * D}, 0.002f, dev);
    const amiom::Tensor hc_base = make_det_f32_tensor(amiom::Shape{24u}, 0.0f, dev);
    const amiom::Tensor hc_scale = make_det_f32_tensor(amiom::Shape{3u}, 0.1f, dev);

    const amiom::Tensor wq_a = make_det_bf16_tensor(amiom::Shape{Q, D}, 0.02f, 10, dev);
    const amiom::model::DenseMatrixWeight wq_b = make_bf16_dense(amiom::Shape{H * HD, Q}, 0.02f, 11, dev);
    const amiom::Tensor wkv = make_det_bf16_tensor(amiom::Shape{HD, D}, 0.02f, 12, dev);
    const amiom::Tensor wo_a = make_det_bf16_tensor(amiom::Shape{OG, OL, (H * HD) / OG}, 0.02f, 13, dev);
    const amiom::model::DenseMatrixWeight wo_b = make_bf16_dense(amiom::Shape{D, OG * OL}, 0.02f, 14, dev);
    const amiom::Tensor comp_wkv = make_det_bf16_tensor(amiom::Shape{HD, D}, 0.02f, 15, dev);
    const amiom::Tensor comp_wgate = make_det_bf16_tensor(amiom::Shape{HD, D}, 0.02f, 16, dev);
    const amiom::Tensor idx_wk = make_det_bf16_tensor(amiom::Shape{ID, HD}, 0.02f, 17, dev);
    const amiom::Tensor idx_wq_b = make_det_bf16_tensor(amiom::Shape{kIdxH * ID, Q}, 0.02f, 18, dev);
    const amiom::Tensor idx_wproj = make_det_bf16_tensor(amiom::Shape{kIdxH, D}, 0.02f, 19, dev);
    const amiom::Tensor gate_w = make_det_bf16_tensor(amiom::Shape{E, D}, 0.05f, 20, dev);
    const amiom::Tensor gate_b = make_det_f32_tensor(amiom::Shape{E}, 0.0f, dev);
    const amiom::model::DenseMatrixWeight sh_w1 = make_bf16_dense(amiom::Shape{I, D}, 0.02f, 21, dev);
    const amiom::model::DenseMatrixWeight sh_w3 = make_bf16_dense(amiom::Shape{I, D}, 0.02f, 22, dev);
    const amiom::model::DenseMatrixWeight sh_w2 = make_bf16_dense(amiom::Shape{D, I}, 0.02f, 23, dev);

    const auto exp_w1_bytes = make_finite_mxfp4_payload(I, D, E, 31);
    const auto exp_w3_bytes = make_finite_mxfp4_payload(I, D, E, 32);
    const auto exp_w2_bytes = make_finite_mxfp4_payload(D, I, E, 33);
    const amiom::Tensor exp_w1 =
        amiom::Tensor::from_vector<std::byte>(exp_w1_bytes, amiom::Shape{E, I, D}, amiom::DataType::MXFP4, dev);
    const amiom::Tensor exp_w3 =
        amiom::Tensor::from_vector<std::byte>(exp_w3_bytes, amiom::Shape{E, I, D}, amiom::DataType::MXFP4, dev);
    const amiom::Tensor exp_w2 =
        amiom::Tensor::from_vector<std::byte>(exp_w2_bytes, amiom::Shape{E, D, I}, amiom::DataType::MXFP4, dev);

    amiom::model::RankWeights rw;
    rw.rank = 0;
    rw.device = &dev;
    rw.vocab_offset = 0;
    rw.vocab_local = args.vocab_size;
    rw.index_n_heads = static_cast<int>(kIdxH);
    rw.output_norm = norm_d;
    rw.output_weight = make_bf16_dense(amiom::Shape{static_cast<std::size_t>(args.vocab_size), D}, 0.05f, 99, dev);
    rw.layers.resize(static_cast<std::size_t>(args.n_layers));

    auto is_in = [](const std::vector<int>& vec, int l) { return std::find(vec.begin(), vec.end(), l) != vec.end(); };

    for (int l = 0; l < args.n_layers; ++l) {
        auto& lw = rw.layers[static_cast<std::size_t>(l)];
        lw.attn_norm = norm_d;
        lw.attn_q_a_norm = norm_q;
        lw.attn_kv_a_norm = norm_hd;
        lw.ffn_norm = norm_d;
        lw.attn_sink = sink_h;
        lw.attn_wq_a = wq_a;
        lw.attn_wq_b = wq_b;
        lw.attn_wkv = wkv;
        lw.attn_wo_a = wo_a;
        lw.attn_wo_b = wo_b;
        if (is_in(args.kv_source_layers, l)) {
            lw.comp_norm = norm_hd;
            lw.comp_wkv = comp_wkv;
            if (args.compress_ratios[static_cast<std::size_t>(l)] > 1) {
                lw.comp_wgate = comp_wgate;
            }
            lw.idx_wk = idx_wk;
            lw.idx_k_norm = norm_idx;
        }
        if (is_in(args.index_source_layers, l)) {
            lw.idx_wq_b = idx_wq_b;
            lw.idx_weights_proj = idx_wproj;
        }
        lw.hc_attn_fn = hc_fn;
        lw.hc_attn_base = hc_base;
        lw.hc_attn_scale = hc_scale;
        lw.hc_ffn_fn = hc_fn;
        lw.hc_ffn_base = hc_base;
        lw.hc_ffn_scale = hc_scale;
        lw.has_engram = false;
        lw.ffn_gate_weight = gate_w;
        lw.ffn_gate_bias = gate_b;
        lw.shared_w1 = sh_w1;
        lw.shared_w3 = sh_w3;
        lw.shared_w2 = sh_w2;
    }
    bw.ranks.push_back(std::move(rw));

    bw.expert_slots.num_layers = args.n_layers;
    bw.expert_slots.num_experts = args.n_routed_experts;
    bw.expert_slots.world_size = 1;
    bw.expert_slots.layer_formats.assign(
        static_cast<std::size_t>(args.n_layers),
        amiom::model::LayerExpertFormat{
            .matrix_dtypes = {amiom::DataType::MXFP4, amiom::DataType::MXFP4, amiom::DataType::MXFP4},
            .matrix_slice_bytes = {exp_w1_bytes.size() / E, exp_w3_bytes.size() / E, exp_w2_bytes.size() / E},
        });
    bw.expert_slots.map.resize(
        static_cast<std::size_t>(args.n_layers) * static_cast<std::size_t>(args.n_routed_experts));
    bw.expert_slots.pools.resize(1);
    bw.expert_slots.pools[0].resize(static_cast<std::size_t>(args.n_layers));
    for (int l = 0; l < args.n_layers; ++l) {
        auto& pool = bw.expert_slots.pools[0][static_cast<std::size_t>(l)];
        pool.w1 = exp_w1;
        pool.w3 = exp_w3;
        pool.w2 = exp_w2;
        pool.expert_ids = {0, 1, 2, 3};
        for (int e = 0; e < args.n_routed_experts; ++e) {
            bw.expert_slots.map
                [static_cast<std::size_t>(l) * static_cast<std::size_t>(args.n_routed_experts) +
                 static_cast<std::size_t>(e)] = amiom::model::ExpertSlot{.rank = 0, .slot = e};
        }
    }
    return bw;
}

struct RecordedColdDispatch {
    int active_rows = 0;
    int bucket_rows = 0;
    amiom::placement::Phase phase = amiom::placement::Phase::decode;
    std::int32_t prompt_tokens = 0;

    [[nodiscard]] std::uint64_t step_pos() const noexcept {
        return phase == amiom::placement::Phase::prefill && prompt_tokens > active_rows
                   ? static_cast<std::uint64_t>(prompt_tokens - active_rows)
                   : 0u;
    }
};

class RecordingColdHook final : public amiom::model::ColdExpertHook {
public:
    explicit RecordingColdHook(amiom::model::ColdExpertHook& inner) : inner_(inner) {}

    void dispatch(const amiom::model::ColdExpertDispatchArgs& args) override {
        if (args.layer == 0) {
            records.push_back(
                RecordedColdDispatch{
                    .active_rows = args.active_rows,
                    .bucket_rows = args.bucket_rows,
                    .phase = args.phase,
                    .prompt_tokens = args.prompt_tokens,
                });
        }
        inner_.dispatch(args);
    }

    [[nodiscard]] bool writes_per_rank_cold() const noexcept override { return inner_.writes_per_rank_cold(); }

    std::vector<RecordedColdDispatch> records;

private:
    amiom::model::ColdExpertHook& inner_;
};

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("custom_exec run_ced_prefill delegates planned chunks, updates KvReach/CedStats, and validates guards") {
        amiom::Device dev(0);
        const amiom::model::BackboneWeights bw = make_synthetic_40l_weights(dev);
        const auto D = static_cast<std::size_t>(bw.args.dim);
        const auto V = static_cast<std::size_t>(bw.args.vocab_size);
        const SkipLayout layout = skip_layout(bw.args);

        amiom::model::KvCache kv(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 4096,
                .chunk_tokens = 512,
                .mode = amiom::model::KvMode::CompactFp4Fp8,
            });
        amiom::model::Backbone backbone(bw, 4096);
        amiom::model::BackboneStepBuffers bufs = amiom::model::BackboneStepBuffers::allocate(
            bw,
            kv,
            amiom::model::BackboneStepConfig{
                .max_rows = 512,
                .max_logit_rows = 4,
                .indexer_tile_rows = 16,
            });
        amiom::model::BaselineColdExpertHook cold_hook(
            nullptr,
            bw.expert_slots,
            bw.args,
            &dev,
            amiom::model::BaselineColdExpertConfig{.staging_slots = 2, .max_rows = 512});

        const CedConfig cfg{};
        const std::int64_t lag = ced_kv_reach_lag(bw.args, layout, cfg);
        KvReach kv_reach(1, kv.layer_table().ring_slots(), lag);

        // Prompt T = 2650, chunk_tokens = 500 -> skip [0, 90), 6 full chunks [90, 2650) with taps straddling 2522.
        std::vector<std::int32_t> tokens(2650);
        for (std::size_t i = 0u; i < tokens.size(); ++i) {
            tokens[i] = static_cast<std::int32_t>((i * 7u + 3u) % static_cast<std::size_t>(bw.args.vocab_size));
        }
        amiom::Tensor taps_out = amiom::zeros(amiom::Shape{128u, 3u * D}, amiom::DataType::BF16, dev);
        amiom::Tensor logits_out = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);

        std::vector<CedChunk> seen_chunks;
        std::vector<amiom::model::TapCaptureConfig> seen_taps;
        const amiom::model::ChunkExecutorFn exec = [&](const CedChunk& chunk,
                                                       const amiom::model::TapCaptureConfig& tap_cfg) {
            seen_chunks.push_back(chunk);
            seen_taps.push_back(tap_cfg);
        };

        amiom::model::CedStats stats{};
        amiom::model::run_ced_prefill(
            backbone,
            bufs,
            kv,
            nullptr,
            cold_hook,
            &kv_reach,
            0,
            amiom::model::PrefillInputs{
                .step_id_base = 10,
                .token_ids = tokens,
                .start_pos = 0,
                .chunk_tokens = 500,
            },
            amiom::model::HeadOutputs{
                .logit_start_row = amiom::model::kLogitStartFromTail,
                .logit_row_count = 1u,
                .logits_rank0 = &logits_out,
                .compute_argmax = true,
            },
            cfg,
            &taps_out,
            &stats,
            &exec);

        const CedChunkPlan expected = plan_ced_prefill(2650, 500, {}, cfg, bw.args, layout);
        REQUIRE(seen_chunks.size() == expected.chunks.size());
        for (std::size_t i = 0u; i < expected.chunks.size(); ++i) {
            CHECK(seen_chunks[i].row_begin == expected.chunks[i].row_begin);
            CHECK(seen_chunks[i].row_count == expected.chunks[i].row_count);
            CHECK(seen_chunks[i].skip_upper_layers == expected.chunks[i].skip_upper_layers);
            CHECK(seen_chunks[i].run_head == expected.chunks[i].run_head);
            if (expected.chunks[i].tap_row_count > 0u) {
                CHECK(seen_taps[i].l37_39_taps == &taps_out);
                CHECK(seen_taps[i].tap_start_row == expected.chunks[i].tap_start_row);
                CHECK(seen_taps[i].tap_row_count == expected.chunks[i].tap_row_count);
                CHECK(seen_taps[i].tap_dst_row == expected.chunks[i].tap_dst_row);
            } else {
                CHECK(seen_taps[i].l37_39_taps == nullptr);
                CHECK(seen_taps[i].tap_row_count == 0u);
            }
        }

        CHECK(stats.total_rows == 2650);
        CHECK(stats.skipped_rows == 90);
        CHECK(stats.full_rows == 2560);
        CHECK(stats.tap_rows_captured == 128u);
        CHECK(stats.chunks_skipped == 1u);
        CHECK(stats.chunks_full == 6u);
        CHECK(stats.skip_phase_ms >= 0.0);
        CHECK(stats.tail_phase_ms >= 0.0);

        CHECK(kv.session_position(0) == 2650);
        CHECK(kv_reach.position(0) == 2650);
        CHECK_THROWS_AS((void)kv_reach.source(0, 90), std::invalid_argument);
        CHECK_NOTHROW((void)kv_reach.source(0, 2650));

        // Up-front validation guards must throw without executing any chunks or advancing KV state
        kv.reset_session(0);
        kv_reach.reset(0);
        int unexpected_calls = 0;
        const amiom::model::ChunkExecutorFn fail_if_called =
            [&](const CedChunk&, const amiom::model::TapCaptureConfig&) { ++unexpected_calls; };
        const amiom::model::PrefillInputs base_in{
            .step_id_base = 1,
            .token_ids = std::span<const std::int32_t>{tokens.data(), 200u},
            .start_pos = 0,
            .chunk_tokens = 128,
        };
        const amiom::model::HeadOutputs ok_head{
            .logit_start_row = amiom::model::kLogitStartFromTail,
            .logit_row_count = 1u,
            .logits_rank0 = &logits_out,
        };

        struct GuardArgs {
            amiom::model::BackboneStepBuffers* step_bufs = nullptr;
            amiom::model::KvCache* kv_cache = nullptr;
            KvReach* reach = nullptr;
            int session_id = 0;
            amiom::model::PrefillInputs inputs{};
            amiom::model::HeadOutputs head{};
            amiom::Tensor* taps = nullptr;
            const amiom::model::ChunkExecutorFn* exec = nullptr;
        };
        const GuardArgs default_guard{
            .step_bufs = &bufs,
            .kv_cache = &kv,
            .reach = &kv_reach,
            .session_id = 0,
            .inputs = base_in,
            .head = ok_head,
            .taps = nullptr,
            .exec = &fail_if_called,
        };
        auto expect_invalid = [&](auto&& mutate) {
            GuardArgs g = default_guard;
            mutate(g);
            CHECK_THROWS_AS(
                amiom::model::run_ced_prefill(
                    backbone,
                    *g.step_bufs,
                    *g.kv_cache,
                    nullptr,
                    cold_hook,
                    g.reach,
                    g.session_id,
                    g.inputs,
                    g.head,
                    cfg,
                    g.taps,
                    nullptr,
                    g.exec),
                std::invalid_argument);
        };

        // 1. Empty token_ids
        expect_invalid([](GuardArgs& g) { g.inputs.token_ids = {}; });

        // 2. Negative start_pos, context_length overflow, and INT64_MAX start_pos (overflow-safe formatting)
        expect_invalid([](GuardArgs& g) { g.inputs.start_pos = -1; });
        expect_invalid([](GuardArgs& g) { g.inputs.start_pos = 3900; });  // 3900 + 200 > 4096
        expect_invalid([](GuardArgs& g) { g.inputs.start_pos = std::numeric_limits<std::int64_t>::max(); });

        // 3. Invalid session_id
        expect_invalid([](GuardArgs& g) { g.session_id = -1; });
        expect_invalid([](GuardArgs& g) { g.session_id = 1; });

        // 4. chunk_tokens exceeding bufs.max_rows() (512)
        expect_invalid([&](GuardArgs& g) {
            g.inputs.token_ids = tokens;
            g.inputs.chunk_tokens = 600;
        });

        // 5. Empty custom_chunk_exec std::function
        const amiom::model::ChunkExecutorFn empty_fn{};
        expect_invalid([&](GuardArgs& g) { g.exec = &empty_fn; });

        // 6. Wrong dspark_taps_out shape and dtype
        amiom::Tensor bad_taps_shape = amiom::zeros(amiom::Shape{64u, 3u * D}, amiom::DataType::BF16, dev);
        expect_invalid([&](GuardArgs& g) { g.taps = &bad_taps_shape; });

        amiom::Tensor bad_taps_dtype = amiom::zeros(amiom::Shape{128u, 3u * D}, amiom::DataType::F32, dev);
        expect_invalid([&](GuardArgs& g) { g.taps = &bad_taps_dtype; });

        // 7. Prompt-relative HeadOutputs outside final chunk (final chunk for T=200, chunk=128 is [128, 200))
        expect_invalid([&](GuardArgs& g) {
            g.head = amiom::model::HeadOutputs{
                .logit_start_row = 100u,
                .logit_row_count = 1u,
                .logits_rank0 = &logits_out,
            };
        });
        expect_invalid([&](GuardArgs& g) {
            g.head = amiom::model::HeadOutputs{
                .logit_start_row = 200u,
                .logit_row_count = 1u,
                .logits_rank0 = &logits_out,
            };
        });
        expect_invalid([](GuardArgs& g) {
            g.head = amiom::model::HeadOutputs{
                .logit_start_row = amiom::model::kLogitStartFromTail,
                .logit_row_count = 5u,  // > max_logit_rows (4)
            };
        });

        // 8. BackboneStepBuffers::layer_table() vs KvCache::layer_table() mismatch (ring_slots / context / sessions)
        amiom::model::KvCache kv_small_ring(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 4096,
                .chunk_tokens = 256,  // ring_slots = 384 != bufs's 640
                .mode = amiom::model::KvMode::CompactFp4Fp8,
            });
        expect_invalid([&](GuardArgs& g) { g.kv_cache = &kv_small_ring; });

        amiom::model::KvCache kv_short_ctx(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 2048,  // != bufs's 4096
                .chunk_tokens = 512,
                .mode = amiom::model::KvMode::CompactFp4Fp8,
            });
        expect_invalid([&](GuardArgs& g) { g.kv_cache = &kv_short_ctx; });

        amiom::model::KvCache kv_2s(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 2,  // != bufs's 1
                .context_length = 4096,
                .chunk_tokens = 512,
                .mode = amiom::model::KvMode::CompactFp4Fp8,
            });
        expect_invalid([&](GuardArgs& g) { g.kv_cache = &kv_2s; });

        // 9. SWA ring capacity: chunk.row_count + window_size - 1 > ring_slots (chunk 0 is 90 rows <= 257,
        //    chunk 1 is 500 rows > 257; must reject up front before chunk 0 runs or advances kv/kv_reach)
        amiom::model::BackboneStepBuffers bufs_small_ring = amiom::model::BackboneStepBuffers::allocate(
            bw,
            kv_small_ring,
            amiom::model::BackboneStepConfig{
                .max_rows = 512,
                .max_logit_rows = 4,
                .indexer_tile_rows = 16,
            });
        KvReach kv_reach_small(1, kv_small_ring.layer_table().ring_slots(), lag);
        expect_invalid([&](GuardArgs& g) {
            g.step_bufs = &bufs_small_ring;
            g.kv_cache = &kv_small_ring;
            g.reach = &kv_reach_small;
            g.inputs.token_ids = tokens;  // T = 2650 -> chunk 0 = 90, chunk 1 = 500
            g.inputs.chunk_tokens = 500;
        });
        expect_invalid([&](GuardArgs& g) {
            g.step_bufs = &bufs_small_ring;
            g.kv_cache = &kv_small_ring;
            g.reach = &kv_reach_small;
            g.inputs.token_ids = tokens;
            g.inputs.chunk_tokens = 258;  // 258 + 127 = 385 > 384
        });
        CHECK(kv_small_ring.session_position(0) == 0);
        CHECK(kv_reach_small.position(0) == 0);
        // Exact boundary: 257 + 127 == 384 == ring_slots succeeds
        const amiom::model::ChunkExecutorFn noop_exec = [](const CedChunk&, const amiom::model::TapCaptureConfig&) {};
        CHECK_NOTHROW(
            amiom::model::run_ced_prefill(
                backbone,
                bufs_small_ring,
                kv_small_ring,
                nullptr,
                cold_hook,
                &kv_reach_small,
                0,
                amiom::model::PrefillInputs{
                    .step_id_base = 2,
                    .token_ids = std::span<const std::int32_t>{tokens.data(), 257u},
                    .start_pos = 0,
                    .chunk_tokens = 257,
                },
                ok_head,
                cfg,
                nullptr,
                nullptr,
                &noop_exec));
        CHECK(kv_small_ring.session_position(0) == 257);
        CHECK(kv_reach_small.position(0) == 257);

        // 10. External KvReach session bounds: kv_2s has 2 sessions while kv_reach has 1 -> session_id = 1 must
        //     throw up front without running chunk 0 or advancing kv_2s
        amiom::model::BackboneStepBuffers bufs_2s = amiom::model::BackboneStepBuffers::allocate(
            bw,
            kv_2s,
            amiom::model::BackboneStepConfig{
                .max_rows = 512,
                .max_logit_rows = 4,
                .indexer_tile_rows = 16,
            });
        expect_invalid([&](GuardArgs& g) {
            g.step_bufs = &bufs_2s;
            g.kv_cache = &kv_2s;
            g.reach = &kv_reach;  // only 1 session
            g.session_id = 1;
        });
        CHECK(kv_2s.session_position(1) == 0);

        CHECK(unexpected_calls == 0);
        CHECK(kv.session_position(0) == 0);
        CHECK(kv_reach.position(0) == 0);
    }

    // Disk writes: 8-64 MiB transient amd_comgr Tensile .co unpack on first M > 8 hipBLASLt BF16/F32 dispatch.
    TEST_CASE(
        "psk_l20_exact_parity 40-layer default 2560-row CED matches full prefill logits and 128-row L37-39 taps") {
        amiom::Device dev(0);
        const amiom::model::BackboneWeights bw = make_synthetic_40l_weights(dev);
        const auto D = static_cast<std::size_t>(bw.args.dim);
        const auto V = static_cast<std::size_t>(bw.args.vocab_size);
        const SkipLayout layout = skip_layout(bw.args);

        // T = 3060 with chunk_tokens = 500: skips [0, 500), runs [500, 3060) full (matching full prefill's
        // chunk sizes so hipBLASLt tile selection is identical), and straddles T - 128 = 2932 across two chunks.
        constexpr std::int64_t kPromptLen = 3060;
        constexpr std::uint32_t kChunkTokens = 500;
        REQUIRE(kPromptLen > ced_exact_tail_rows(bw.args, layout));

        amiom::model::KvCache kv(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 4096,
                .chunk_tokens = static_cast<int>(kChunkTokens),
                .mode = amiom::model::KvMode::CompactFp4Fp8,
            });
        amiom::model::Backbone backbone(bw, 4096);
        amiom::model::BackboneStepBuffers bufs = amiom::model::BackboneStepBuffers::allocate(
            bw,
            kv,
            amiom::model::BackboneStepConfig{
                .max_rows = kChunkTokens,
                .max_logit_rows = 4,
                .indexer_tile_rows = 16,
            });
        amiom::model::BaselineColdExpertHook cold_hook(
            nullptr,
            bw.expert_slots,
            bw.args,
            &dev,
            amiom::model::BaselineColdExpertConfig{.staging_slots = 2, .max_rows = kChunkTokens});

        std::vector<std::int32_t> tokens(static_cast<std::size_t>(kPromptLen));
        for (std::size_t i = 0u; i < tokens.size(); ++i) {
            tokens[i] = static_cast<std::int32_t>((i * 13u + 5u) % static_cast<std::size_t>(bw.args.vocab_size));
        }

        // 1. Full unskipped prefill reference (enable_ced = false)
        CedConfig full_cfg{};
        full_cfg.enable_ced = false;
        amiom::Tensor full_logits_dev = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
        amiom::Tensor full_taps_dev = amiom::zeros(amiom::Shape{128u, 3u * D}, amiom::DataType::BF16, dev);
        std::vector<std::int32_t> full_argmax;
        amiom::model::CedStats full_stats{};

        amiom::model::run_ced_prefill(
            backbone,
            bufs,
            kv,
            nullptr,
            cold_hook,
            nullptr,
            0,
            amiom::model::PrefillInputs{
                .step_id_base = 1,
                .token_ids = tokens,
                .start_pos = 0,
                .chunk_tokens = kChunkTokens,
            },
            amiom::model::HeadOutputs{
                .logit_start_row = amiom::model::kLogitStartFromTail,
                .logit_row_count = 1u,
                .argmax_ids_host = &full_argmax,
                .logits_rank0 = &full_logits_dev,
                .compute_argmax = true,
            },
            full_cfg,
            &full_taps_dev,
            &full_stats);

        CHECK(full_stats.total_rows == kPromptLen);
        CHECK(full_stats.skipped_rows == 0);
        CHECK(full_stats.full_rows == kPromptLen);
        CHECK(full_stats.tap_rows_captured == 128u);
        REQUIRE(full_argmax.size() == 1u);

        const std::vector<std::uint16_t> full_logits = full_logits_dev.to_vector<std::uint16_t>();
        const std::vector<std::uint16_t> full_taps = full_taps_dev.to_vector<std::uint16_t>();

        // 2. Default 2560-row PSK-L20 CED prefill on the reset KvCache (exercises stale SWA slots in skipped prefix)
        kv.reset_session(0);
        const CedConfig ced_cfg{};
        KvReach kv_reach(1, kv.layer_table().ring_slots(), ced_kv_reach_lag(bw.args, layout, ced_cfg));
        amiom::Tensor ced_logits_dev = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
        amiom::Tensor ced_taps_dev = amiom::zeros(amiom::Shape{128u, 3u * D}, amiom::DataType::BF16, dev);
        std::vector<std::int32_t> ced_argmax;
        amiom::model::CedStats ced_stats{};

        amiom::model::run_ced_prefill(
            backbone,
            bufs,
            kv,
            nullptr,
            cold_hook,
            &kv_reach,
            0,
            amiom::model::PrefillInputs{
                .step_id_base = 100,
                .token_ids = tokens,
                .start_pos = 0,
                .chunk_tokens = kChunkTokens,
            },
            amiom::model::HeadOutputs{
                .logit_start_row = amiom::model::kLogitStartFromTail,
                .logit_row_count = 1u,
                .argmax_ids_host = &ced_argmax,
                .logits_rank0 = &ced_logits_dev,
                .compute_argmax = true,
            },
            ced_cfg,
            &ced_taps_dev,
            &ced_stats);

        CHECK(ced_stats.total_rows == kPromptLen);
        CHECK(ced_stats.skipped_rows == 500);
        CHECK(ced_stats.full_rows == 2560);
        CHECK(ced_stats.chunks_skipped == 1u);
        CHECK(ced_stats.chunks_full == 6u);
        CHECK(ced_stats.tap_rows_captured == 128u);
        CHECK(ced_stats.skip_phase_ms > 0.0);
        CHECK(ced_stats.tail_phase_ms > 0.0);
        REQUIRE(ced_argmax.size() == 1u);
        CHECK(ced_argmax == full_argmax);

        CHECK(kv_reach.position(0) == kPromptLen);
        CHECK_THROWS_AS((void)kv_reach.source(0, 500), std::invalid_argument);
        CHECK_NOTHROW((void)kv_reach.source(0, kPromptLen));

        const std::vector<std::uint16_t> ced_logits = ced_logits_dev.to_vector<std::uint16_t>();
        const std::vector<std::uint16_t> ced_taps = ced_taps_dev.to_vector<std::uint16_t>();
        REQUIRE(ced_logits.size() == full_logits.size());
        REQUIRE(ced_taps.size() == full_taps.size());

        float max_logit_diff = 0.0f;
        float max_logit_abs = 0.0f;
        for (std::size_t i = 0u; i < full_logits.size(); ++i) {
            const float f = amiom::BFloat16{full_logits[i]}.to_float();
            const float c = amiom::BFloat16{ced_logits[i]}.to_float();
            REQUIRE(std::isfinite(f));
            REQUIRE(std::isfinite(c));
            max_logit_diff = std::max(max_logit_diff, std::fabs(c - f));
            max_logit_abs = std::max(max_logit_abs, std::fabs(f));
        }
        CHECK(max_logit_abs > 1e-4f);
        CHECK(max_logit_diff <= 1e-3f);

        float max_tap_diff = 0.0f;
        std::array<float, 3> band_max_abs{0.0f, 0.0f, 0.0f};
        for (std::size_t r = 0u; r < 128u; ++r) {
            for (std::size_t li = 0u; li < 3u; ++li) {
                for (std::size_t d = 0u; d < D; ++d) {
                    const std::size_t idx = r * (3u * D) + li * D + d;
                    const float f = amiom::BFloat16{full_taps[idx]}.to_float();
                    const float c = amiom::BFloat16{ced_taps[idx]}.to_float();
                    REQUIRE(std::isfinite(f));
                    REQUIRE(std::isfinite(c));
                    max_tap_diff = std::max(max_tap_diff, std::fabs(c - f));
                    band_max_abs[li] = std::max(band_max_abs[li], std::fabs(c));
                }
            }
        }
        for (std::size_t li = 0u; li < 3u; ++li) {
            CHECK(band_max_abs[li] > 1e-4f);
        }
        CHECK(max_tap_diff <= 1e-3f);
    }

    // Disk writes: 8-64 MiB transient amd_comgr Tensile .co unpack on first M > 8 hipBLASLt BF16/F32 dispatch.
    TEST_CASE("opt_in_140_mode 40-layer prefill_keep_tokens=140 skips prefix with finite logits and 128-row taps") {
        amiom::Device dev(0);
        const amiom::model::BackboneWeights bw = make_synthetic_40l_weights(dev);
        const auto D = static_cast<std::size_t>(bw.args.dim);
        const auto V = static_cast<std::size_t>(bw.args.vocab_size);

        constexpr std::int64_t kPromptLen = 2650;
        constexpr std::uint32_t kChunkTokens = 500;

        amiom::model::KvCache kv(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 4096,
                .chunk_tokens = static_cast<int>(kChunkTokens),
                .mode = amiom::model::KvMode::CompactFp4Fp8,
            });
        amiom::model::Backbone backbone(bw, 4096);
        amiom::model::BackboneStepBuffers bufs = amiom::model::BackboneStepBuffers::allocate(
            bw,
            kv,
            amiom::model::BackboneStepConfig{
                .max_rows = kChunkTokens,
                .max_logit_rows = 4,
                .indexer_tile_rows = 16,
            });
        amiom::model::BaselineColdExpertHook cold_hook(
            nullptr,
            bw.expert_slots,
            bw.args,
            &dev,
            amiom::model::BaselineColdExpertConfig{.staging_slots = 2, .max_rows = kChunkTokens});

        std::vector<std::int32_t> tokens(static_cast<std::size_t>(kPromptLen));
        for (std::size_t i = 0u; i < tokens.size(); ++i) {
            tokens[i] = static_cast<std::int32_t>((i * 19u + 7u) % static_cast<std::size_t>(bw.args.vocab_size));
        }

        CedConfig fast140{};
        fast140.prefill_keep_tokens = 140;

        amiom::Tensor logits_dev = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
        amiom::Tensor taps_dev = amiom::zeros(amiom::Shape{128u, 3u * D}, amiom::DataType::BF16, dev);
        std::vector<std::int32_t> argmax_ids;
        amiom::model::CedStats stats{};

        amiom::model::run_ced_prefill(
            backbone,
            bufs,
            kv,
            nullptr,
            cold_hook,
            nullptr,
            0,
            amiom::model::PrefillInputs{
                .step_id_base = 200,
                .token_ids = tokens,
                .start_pos = 0,
                .chunk_tokens = kChunkTokens,
            },
            amiom::model::HeadOutputs{
                .logit_start_row = amiom::model::kLogitStartFromTail,
                .logit_row_count = 1u,
                .argmax_ids_host = &argmax_ids,
                .logits_rank0 = &logits_dev,
                .compute_argmax = true,
            },
            fast140,
            &taps_dev,
            &stats);

        CHECK(stats.total_rows == kPromptLen);
        CHECK(stats.skipped_rows == 2510);
        CHECK(stats.full_rows == 140);
        CHECK(stats.chunks_skipped == 6u);
        CHECK(stats.chunks_full == 1u);
        CHECK(stats.tap_rows_captured == 128u);
        CHECK(stats.skip_phase_ms > 0.0);
        CHECK(stats.tail_phase_ms > 0.0);
        REQUIRE(argmax_ids.size() == 1u);
        if (argmax_ids.empty()) {
            return;
        }
        CHECK(argmax_ids[0] >= 0);
        CHECK(argmax_ids[0] < bw.args.vocab_size);

        const std::vector<std::uint16_t> logits = logits_dev.to_vector<std::uint16_t>();
        float max_logit_abs = 0.0f;
        for (std::uint16_t bits : logits) {
            const float v = amiom::BFloat16{bits}.to_float();
            REQUIRE(std::isfinite(v));
            max_logit_abs = std::max(max_logit_abs, std::fabs(v));
        }
        CHECK(max_logit_abs > 1e-4f);

        const std::vector<std::uint16_t> taps = taps_dev.to_vector<std::uint16_t>();
        std::array<float, 3> band_max_abs{0.0f, 0.0f, 0.0f};
        for (std::size_t r = 0u; r < 128u; ++r) {
            for (std::size_t li = 0u; li < 3u; ++li) {
                for (std::size_t d = 0u; d < D; ++d) {
                    const float v = amiom::BFloat16{taps[r * (3u * D) + li * D + d]}.to_float();
                    REQUIRE(std::isfinite(v));
                    band_max_abs[li] = std::max(band_max_abs[li], std::fabs(v));
                }
            }
        }
        for (std::size_t li = 0u; li < 3u; ++li) {
            CHECK(band_max_abs[li] > 1e-4f);
        }
    }

    // Disk writes: 8-64 MiB transient amd_comgr Tensile .co unpack on first M > 8 hipBLASLt BF16/F32 dispatch.
    TEST_CASE("run_ced_prefill default Backbone path passes per-chunk prompt extent to the cold hook") {
        amiom::Device dev(0);
        const amiom::model::BackboneWeights bw = make_synthetic_40l_weights(dev);
        amiom::model::KvCache kv(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 256,
                .chunk_tokens = 64,
                .mode = amiom::model::KvMode::CompactFp4Fp8,
            });
        amiom::model::Backbone backbone(bw, 256);
        amiom::model::BackboneStepBuffers bufs = amiom::model::BackboneStepBuffers::allocate(
            bw, kv, amiom::model::BackboneStepConfig{.max_rows = 64, .max_logit_rows = 1, .indexer_tile_rows = 4});
        amiom::model::BaselineColdExpertHook baseline(
            nullptr,
            bw.expert_slots,
            bw.args,
            &dev,
            amiom::model::BaselineColdExpertConfig{.staging_slots = 2, .max_rows = 64});
        RecordingColdHook hook(baseline);

        std::vector<std::int32_t> tokens(72u);
        for (std::size_t i = 0u; i < tokens.size(); ++i) {
            tokens[i] = static_cast<std::int32_t>((i * 11u + 3u) % static_cast<std::size_t>(bw.args.vocab_size));
        }
        amiom::model::run_ced_prefill(
            backbone,
            bufs,
            kv,
            nullptr,
            hook,
            nullptr,
            0,
            amiom::model::PrefillInputs{
                .step_id_base = 1,
                .token_ids = tokens,
                .start_pos = 0,
                .chunk_tokens = 64,
            },
            amiom::model::HeadOutputs{.logit_row_count = 0u, .compute_argmax = false},
            amiom::model::CedConfig{.enable_ced = false});
        dev.compute_stream().synchronize();

        REQUIRE(hook.records.size() == 2u);
        CHECK(hook.records[0].active_rows == 64);
        CHECK(hook.records[0].bucket_rows == 64);
        CHECK(hook.records[0].prompt_tokens == 64);
        CHECK(hook.records[0].phase == amiom::placement::Phase::prefill);
        CHECK(hook.records[0].step_pos() == 0u);
        CHECK(hook.records[1].active_rows == 8);
        CHECK(hook.records[1].bucket_rows == 8);
        CHECK(hook.records[1].prompt_tokens == 72);
        CHECK(hook.records[1].phase == amiom::placement::Phase::prefill);
        CHECK(hook.records[1].step_pos() == 64u);

        const amiom::placement::HysteresisPolicy default_policy;
        for (const auto& rec : hook.records) {
            CHECK(default_policy.isolates_prefill(
                rec.phase, rec.step_pos(), static_cast<std::uint32_t>(rec.active_rows)));
        }
    }
}
