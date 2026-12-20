// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include "amiom/engine/multi_session_scheduler.hpp"

using amiom::engine::compute_kv_envelope;
using amiom::engine::kActiveKvBudgetBytes;
using amiom::engine::kMaxActiveSessions;
using amiom::engine::kTotalKv3xBudgetBytes;
using amiom::engine::KvEnvelope;
using amiom::engine::MultiSessionScheduler;
using amiom::engine::MultiSessionSchedulerConfig;
using amiom::engine::PartKind;
using amiom::engine::ScheduledDecodeRow;
using amiom::engine::ScheduledStep;
using amiom::engine::select_graph_bucket;
using amiom::engine::SessionKvBounds;

TEST_SUITE("host") {
    TEST_CASE("KvEnvelope validates 4x1M, 8x500K, 16x250K budgets and rejects oversized envelopes") {
        // 4 x 1M: 4*(1,000,000*890 + 2,906,112 + 3,932,160) = 3,587,353,088 B active; 3x = 10,762,059,264 B
        const KvEnvelope c4 = compute_kv_envelope(4, 1'000'000);
        CHECK(c4.max_sessions == 4);
        CHECK(c4.max_context_per_session == 1'000'000);
        CHECK(c4.active_kv_bytes == 3'587'353'088ULL);
        CHECK(c4.total_kv_3x_bytes == 10'762'059'264ULL);
        CHECK(c4.active_kv_bytes <= kActiveKvBudgetBytes);
        CHECK(c4.total_kv_3x_bytes <= kTotalKv3xBudgetBytes);
        CHECK(c4.fits_budget());

        const KvEnvelope c4_bin = compute_kv_envelope(4, 1'048'576);
        CHECK(c4_bin.fits_budget());

        // 8 x 500K: 8*(500,000*890 + 6,838,272) = 3,614,706,176 B active; 3x = 10,844,118,528 B
        const KvEnvelope c8 = compute_kv_envelope(8, 500'000);
        CHECK(c8.active_kv_bytes == 3'614'706'176ULL);
        CHECK(c8.total_kv_3x_bytes == 10'844'118'528ULL);
        CHECK(c8.fits_budget());
        CHECK(c8.active_kv_bytes <= kActiveKvBudgetBytes);
        CHECK(c8.total_kv_3x_bytes <= kTotalKv3xBudgetBytes);

        // 16 x 250K: 16*(250,000*890 + 6,838,272) = 3,669,412,352 B active; 3x = 11,008,237,056 B
        const KvEnvelope c16 = compute_kv_envelope(16, 250'000);
        CHECK(c16.active_kv_bytes == 3'669'412'352ULL);
        CHECK(c16.total_kv_3x_bytes == 11'008'237'056ULL);
        CHECK(c16.fits_budget());
        CHECK(c16.active_kv_bytes <= kActiveKvBudgetBytes);
        CHECK(c16.total_kv_3x_bytes <= kTotalKv3xBudgetBytes);

        // Oversized context fits hard cap <= 16 but exceeds the 3.55 GiB / 10.65 GiB KV budget.
        const KvEnvelope oversized = compute_kv_envelope(16, 1'000'000);
        CHECK_FALSE(oversized.fits_budget());

        // Out-of-range session cap fails fits_budget().
        CHECK_FALSE(compute_kv_envelope(0, 250'000).fits_budget());
        CHECK_FALSE(compute_kv_envelope(17, 250'000).fits_budget());
        CHECK_FALSE(compute_kv_envelope(4, 0).fits_budget());
    }

    TEST_CASE("MultiSessionScheduler enforces hard cap 16, admission limits, and disjoint KV bounds") {
        // Hard cap 1..16 enforced at construction.
        MultiSessionSchedulerConfig bad_zero;
        bad_zero.max_sessions = 0;
        CHECK_THROWS_AS((void)MultiSessionScheduler(bad_zero), std::invalid_argument);

        MultiSessionSchedulerConfig bad_17;
        bad_17.max_sessions = 17;
        CHECK_THROWS_AS((void)MultiSessionScheduler(bad_17), std::invalid_argument);

        // Oversized context (16x1M) is constructible so callers can inspect envelope().fits_budget() == false.
        MultiSessionSchedulerConfig over_cfg;
        over_cfg.max_sessions = 16;
        over_cfg.max_context_per_session = 1'000'000;
        const MultiSessionScheduler over_sched(over_cfg);
        CHECK_FALSE(over_sched.envelope().fits_budget());

        // Standard 16 x 250K envelope.
        MultiSessionSchedulerConfig cfg;
        cfg.max_sessions = kMaxActiveSessions;
        cfg.max_context_per_session = 250'000;
        MultiSessionScheduler sched(cfg);
        CHECK(sched.envelope().fits_budget());
        CHECK(sched.active_session_count() == 0);
        CHECK(sched.active_decoder_count() == 0);

        // Prompt exceeding max_context_per_session returns std::nullopt without consuming a slot.
        CHECK_FALSE(sched.admit(999, 250'001).has_value());
        CHECK(sched.active_session_count() == 0);

        // Admit 16 concurrent sessions: lowest free IDs 0..15.
        // 250,000 rounded up to 64-row KV stride alignment is 3907 * 64 = 250,048.
        constexpr std::int64_t expected_stride = 250'048;
        CHECK(sched.kv_stride() == expected_stride);

        for (std::int32_t s = 0; s < 16; ++s) {
            const std::optional<std::int32_t> id = sched.admit(static_cast<std::uint64_t>(100 + s), 4096, 128);
            REQUIRE(id.has_value());
            CHECK(*id == s);
            const SessionKvBounds b = sched.session_bounds(s);
            CHECK(b.session == s);
            CHECK(b.kv_start == static_cast<std::int64_t>(s) * expected_stride);
            CHECK(b.kv_len == 128);
            CHECK(b.max_context == 250'000);
        }
        CHECK(sched.active_session_count() == 16);

        // 17th concurrent session is rejected with std::nullopt.
        CHECK_FALSE(sched.admit(200, 1024).has_value());
        CHECK(sched.active_session_count() == 16);

        // Releasing session 5 frees slot 5 for the next admission.
        sched.release(5);
        CHECK(sched.active_session_count() == 15);
        CHECK_THROWS_AS((void)sched.session_bounds(5), std::invalid_argument);
        const std::optional<std::int32_t> reused = sched.admit(201, 512, 512);
        REQUIRE(reused.has_value());
        CHECK(*reused == 5);
        CHECK(sched.active_session_count() == 16);
        CHECK(sched.active_decoder_count() == 1);  // restored_pos == prompt_tokens -> immediately decode-ready
    }

    TEST_CASE("MultiSessionScheduler interleaves 2K-4K chunked prefill round-robin with active decoders") {
        MultiSessionSchedulerConfig cfg;
        cfg.max_sessions = 8;
        cfg.max_context_per_session = 65536;
        MultiSessionScheduler sched(cfg);

        // Two long prompts (>= 16K) and two active decoders (restored at prompt end).
        const auto p0 = sched.admit(1, 16384, 0);
        const auto p1 = sched.admit(2, 16384, 0);
        const auto d0 = sched.admit(3, 512, 512);
        const auto d1 = sched.admit(4, 512, 512);
        REQUIRE(p0.has_value());
        REQUIRE(p1.has_value());
        REQUIRE(d0.has_value());
        REQUIRE(d1.has_value());
        CHECK(sched.active_decoder_count() == 2);

        std::vector<std::int32_t> chunk_order;
        int consecutive_chunks = 0;
        int max_consecutive_chunks = 0;
        int decode_steps = 0;

        // Run 12 steps while both decoders are active: decode-first, alternating decode and 2048-token chunks.
        for (int iter = 0; iter < 12; ++iter) {
            const ScheduledStep step = sched.next_step();
            REQUIRE(step.live_rows > 0);
            CHECK(step.active_decoders == 2);
            if (step.is_chunk) {
                ++consecutive_chunks;
                max_consecutive_chunks = std::max(max_consecutive_chunks, consecutive_chunks);
                CHECK(step.chunk_rows == 2048);
                CHECK(step.bucket_rows == 2048);
                CHECK(step.live_rows == 2048);
                chunk_order.push_back(step.chunk_session);
            } else {
                consecutive_chunks = 0;
                ++decode_steps;
                REQUIRE(step.decode_rows.size() == 2u);
                CHECK(step.live_rows == 2);
                CHECK(step.bucket_rows == 2);
            }
            sched.complete_step(step);
        }
        CHECK(decode_steps == 6);
        CHECK(max_consecutive_chunks <= 1);
        CHECK(chunk_order == std::vector<std::int32_t>{*p0, *p1, *p0, *p1, *p0, *p1});

        // Pause both decoders via set_waiting(): now no decoder is ready -> chunks expand to 4096 tokens.
        sched.set_waiting(*d0, true);
        sched.set_waiting(*d1, true);
        CHECK(sched.active_decoder_count() == 0);

        const ScheduledStep big0 = sched.next_step();
        REQUIRE(big0.is_chunk);
        CHECK(big0.active_decoders == 0);
        CHECK(big0.chunk_session == *p0);
        CHECK(big0.chunk_first == 6144);
        CHECK(big0.chunk_rows == 4096);
        CHECK(big0.bucket_rows == 4096);
        sched.complete_step(big0);

        // Pause p1 as well: p0 gets consecutive 4096 chunks while p1 is waiting.
        sched.set_waiting(*p1, true);
        const ScheduledStep big1 = sched.next_step();
        REQUIRE(big1.is_chunk);
        CHECK(big1.chunk_session == *p0);
        CHECK(big1.chunk_first == 10240);
        CHECK(big1.chunk_rows == 4096);
        CHECK(big1.bucket_rows == 4096);
        sched.complete_step(big1);

        // Resume d0 and p1: decode runs immediately and next chunk drops back to 2048.
        sched.set_waiting(*d0, false);
        sched.set_waiting(*p1, false);
        CHECK(sched.active_decoder_count() == 1);

        const ScheduledStep dec_resume = sched.next_step();
        REQUIRE_FALSE(dec_resume.is_chunk);
        REQUIRE(dec_resume.decode_rows.size() == 1u);
        CHECK(dec_resume.decode_rows[0].session == *d0);
        CHECK(dec_resume.bucket_rows == 1);
        sched.complete_step(dec_resume);

        const ScheduledStep next_chunk = sched.next_step();
        REQUIRE(next_chunk.is_chunk);
        CHECK(next_chunk.chunk_session == *p1);
        CHECK(next_chunk.chunk_rows == 2048);
        CHECK(next_chunk.bucket_rows == 2048);
        sched.complete_step(next_chunk);
    }

    TEST_CASE("MultiSessionScheduler honors set_cut_boundary and reproducible_mode chunk sizing") {
        MultiSessionSchedulerConfig cfg;
        cfg.max_sessions = 4;
        cfg.max_context_per_session = 32768;
        cfg.reproducible_mode = true;
        MultiSessionScheduler sched(cfg);

        // With reproducible_mode = true, even with 0 decoders ready, chunk size stays at prefill_chunk_tokens (2048).
        const auto s0 = sched.admit(10, 6000, 0, 5000);
        REQUIRE(s0.has_value());

        std::vector<std::int64_t> chunks;
        while (true) {
            const ScheduledStep st = sched.next_step();
            if (!st.is_chunk) {
                break;
            }
            CHECK(st.chunk_session == *s0);
            CHECK(st.chunk_rows <= 2048);
            CHECK(st.bucket_rows == 2048);
            chunks.push_back(st.chunk_rows);
            sched.complete_step(st);
        }
        // [0,2048), [2048,4096), [4096,5000) (cut_boundary=5000), [5000,6000)
        CHECK(chunks == std::vector<std::int64_t>{2048, 2048, 904, 1000});
        CHECK(sched.session_bounds(*s0).kv_len == 6000);

        // Dynamic set_cut_boundary mid-prefill without reproducible_mode (4096-token idle chunks).
        MultiSessionSchedulerConfig dyn_cfg;
        dyn_cfg.max_sessions = 2;
        dyn_cfg.max_context_per_session = 32768;
        MultiSessionScheduler dyn(dyn_cfg);
        const auto s1 = dyn.admit(11, 10000, 0);
        REQUIRE(s1.has_value());
        dyn.set_cut_boundary(*s1, 3000);

        const ScheduledStep c0 = dyn.next_step();
        REQUIRE(c0.is_chunk);
        CHECK(c0.chunk_first == 0);
        CHECK(c0.chunk_rows == 3000);
        CHECK(c0.bucket_rows == 4096);
        dyn.complete_step(c0);

        // After reaching cut_boundary, subsequent chunks resume full 4096 size.
        const ScheduledStep c1 = dyn.next_step();
        REQUIRE(c1.is_chunk);
        CHECK(c1.chunk_first == 3000);
        CHECK(c1.chunk_rows == 4096);
        CHECK(c1.bucket_rows == 4096);
        dyn.complete_step(c1);
    }

    TEST_CASE(
        "MultiSessionScheduler maps every decode live_rows in [1, 48] and prefill chunks to exact Graph buckets") {
        const std::array<std::int32_t, 8> decode_buckets{1, 2, 4, 8, 16, 24, 32, 48};
        const std::array<std::int32_t, 2> prefill_buckets{2048, 4096};

        auto expected_decode_bucket = [](std::int32_t r) -> std::int32_t {
            if (r <= 1) {
                return 1;
            }
            if (r <= 2) {
                return 2;
            }
            if (r <= 4) {
                return 4;
            }
            if (r <= 8) {
                return 8;
            }
            if (r <= 16) {
                return 16;
            }
            if (r <= 24) {
                return 24;
            }
            if (r <= 32) {
                return 32;
            }
            return 48;
        };

        for (std::int32_t r = 1; r <= 48; ++r) {
            CHECK(select_graph_bucket(decode_buckets, r) == expected_decode_bucket(r));
        }
        CHECK_THROWS_AS((void)select_graph_bucket(decode_buckets, 0), std::invalid_argument);
        CHECK_THROWS_AS((void)select_graph_bucket(decode_buckets, 49), std::invalid_argument);

        CHECK(select_graph_bucket(prefill_buckets, 1) == 2048);
        CHECK(select_graph_bucket(prefill_buckets, 2048) == 2048);
        CHECK(select_graph_bucket(prefill_buckets, 2049) == 4096);
        CHECK(select_graph_bucket(prefill_buckets, 4096) == 4096);
        CHECK_THROWS_AS((void)select_graph_bucket(prefill_buckets, 4097), std::invalid_argument);

        // Verify every live_rows in [1, 48] through MultiSessionScheduler::next_step() using ragged rows.
        for (std::int32_t target_rows = 1; target_rows <= 48; ++target_rows) {
            MultiSessionSchedulerConfig cfg;
            cfg.max_sessions = 16;
            cfg.max_context_per_session = 1024;
            MultiSessionScheduler sched(cfg);

            const std::int32_t sessions_needed = (target_rows + 5) / 6;  // each session can carry 1..6 rows
            std::vector<std::int32_t> per_session_draft(static_cast<std::size_t>(sessions_needed), 0);
            std::int32_t rem = target_rows - sessions_needed;
            for (std::int32_t i = 0; i < sessions_needed; ++i) {
                const std::int32_t add = std::min<std::int32_t>(rem, 5);
                per_session_draft[static_cast<std::size_t>(i)] = add;
                rem -= add;
                REQUIRE(sched.admit(static_cast<std::uint64_t>(i), 16, 16).has_value());
            }
            sched.set_ragged_draft_hook([&](std::int32_t s, std::int32_t active_dec) -> std::int32_t {
                CHECK(active_dec == sessions_needed);
                return per_session_draft[static_cast<std::size_t>(s)];
            });

            const ScheduledStep step = sched.next_step();
            REQUIRE_FALSE(step.is_chunk);
            CHECK(step.live_rows == target_rows);
            CHECK(step.bucket_rows == expected_decode_bucket(target_rows));
            CHECK(step.active_decoders == sessions_needed);
        }
    }

    TEST_CASE("MultiSessionScheduler DSPARK-MTP hooks pack ragged Verify Windows <= 48 with zero starvation") {
        MultiSessionSchedulerConfig cfg;
        cfg.max_sessions = 16;
        cfg.max_context_per_session = 4096;
        MultiSessionScheduler sched(cfg);

        for (std::int32_t s = 0; s < 16; ++s) {
            REQUIRE(sched.admit(static_cast<std::uint64_t>(s), 100, 100).has_value());
        }
        CHECK(sched.active_decoder_count() == 16);

        // Every session requests draft_len = 5 -> 6 rows each -> 16 * 6 = 96 > 48:
        // exactly 8 sessions fit per step (48 rows), and the other 8 defer to the next step with zero starvation.
        sched.set_ragged_draft_hook([](std::int32_t /*s*/, std::int32_t active_dec) -> std::int32_t {
            CHECK(active_dec == 16);
            return 5;
        });

        std::vector<int> run_counts(16, 0);
        for (int step_idx = 0; step_idx < 10; ++step_idx) {
            const ScheduledStep step = sched.next_step();
            REQUIRE_FALSE(step.is_chunk);
            CHECK(step.active_decoders == 16);
            CHECK(step.live_rows == 48);
            CHECK(step.bucket_rows == 48);
            REQUIRE(step.decode_rows.size() == 8u);

            // Partial acceptance: lane i accepts 1 + (i % 6) rows in [1, 6].
            std::vector<std::int32_t> accepted;
            accepted.reserve(step.decode_rows.size());
            for (std::size_t i = 0; i < step.decode_rows.size(); ++i) {
                const ScheduledDecodeRow& r = step.decode_rows[i];
                CHECK(r.kind == PartKind::decode);
                CHECK(r.rows == 6);
                ++run_counts[static_cast<std::size_t>(r.session)];
                accepted.push_back(1 + static_cast<std::int32_t>(i % 6));
            }
            sched.complete_step(step, accepted);
        }

        // Across 10 steps, every one of the 16 sessions must have run exactly 5 times (zero starvation).
        for (std::int32_t s = 0; s < 16; ++s) {
            CHECK(run_counts[static_cast<std::size_t>(s)] == 5);
            const std::int64_t expected_acc = 1 + (s % 8) % 6;
            CHECK(sched.session_bounds(s).kv_len == 100 + 5 * expected_acc);
        }

        // Invalid DraftLengthFn return values (> 5 or < 0) are rejected.
        sched.set_ragged_draft_hook([](std::int32_t, std::int32_t) -> std::int32_t { return 6; });
        CHECK_THROWS_AS((void)sched.next_step(), std::invalid_argument);
        sched.set_ragged_draft_hook([](std::int32_t, std::int32_t) -> std::int32_t { return -1; });
        CHECK_THROWS_AS((void)sched.next_step(), std::invalid_argument);

        // Invalid accepted_rows (out of range or wrong size) are rejected cleanly without mutating state.
        sched.set_ragged_draft_hook([](std::int32_t, std::int32_t) -> std::int32_t { return 2; });
        const ScheduledStep valid_step = sched.next_step();
        const std::int64_t before_kv = sched.session_bounds(valid_step.decode_rows[0].session).kv_len;
        std::vector<std::int32_t> bad_zero(valid_step.decode_rows.size(), 1);
        bad_zero[0] = 0;
        CHECK_THROWS_AS(sched.complete_step(valid_step, bad_zero), std::invalid_argument);
        std::vector<std::int32_t> bad_high(valid_step.decode_rows.size(), 1);
        bad_high[0] = 4;  // > rows (3)
        CHECK_THROWS_AS(sched.complete_step(valid_step, bad_high), std::invalid_argument);
        CHECK_THROWS_AS(sched.complete_step(valid_step, std::array<std::int32_t, 1>{1}), std::invalid_argument);
        CHECK(sched.session_bounds(valid_step.decode_rows[0].session).kv_len == before_kv);
    }

    TEST_CASE("MultiSessionScheduler clamps Verify Window at max_context_per_session and stops finished decoders") {
        MultiSessionSchedulerConfig cfg;
        cfg.max_sessions = 2;
        cfg.max_context_per_session = 100;
        MultiSessionScheduler sched(cfg);

        const auto s0 = sched.admit(1, 98, 98);
        REQUIRE(s0.has_value());
        sched.set_ragged_draft_hook([](std::int32_t, std::int32_t) -> std::int32_t { return 5; });

        // Only 2 tokens remain before max_context=100, so rows clamps from 6 to 2.
        const ScheduledStep st = sched.next_step();
        REQUIRE_FALSE(st.is_chunk);
        REQUIRE(st.decode_rows.size() == 1u);
        CHECK(st.decode_rows[0].rows == 2);
        CHECK(st.live_rows == 2);
        CHECK(st.bucket_rows == 2);
        sched.complete_step(st);

        CHECK(sched.session_bounds(*s0).kv_len == 100);
        CHECK(sched.active_decoder_count() == 0);
        const ScheduledStep empty = sched.next_step();
        CHECK(empty.live_rows == 0);
        CHECK(empty.bucket_rows == 0);
    }

    TEST_CASE("MultiSessionScheduler complete_step rejects negative live_rows, duplicates, and overflow") {
        MultiSessionSchedulerConfig cfg;
        cfg.max_sessions = 4;
        cfg.max_context_per_session = 100;
        MultiSessionScheduler sched(cfg);

        const auto s0 = sched.admit(1, 98, 98);
        const auto s1 = sched.admit(2, 64, 10);
        REQUIRE(s0.has_value());
        REQUIRE(s1.has_value());

        // Negative live_rows must be rejected even when decode_rows is populated.
        ScheduledStep neg_step = sched.next_step();
        REQUIRE_FALSE(neg_step.is_chunk);
        neg_step.live_rows = -1;
        CHECK_THROWS_AS(sched.complete_step(neg_step), std::invalid_argument);
        CHECK(sched.session_bounds(*s0).kv_len == 98);

        // Empty step with non-empty decode_rows must be rejected.
        ScheduledStep empty_with_rows;
        empty_with_rows.live_rows = 0;
        empty_with_rows.decode_rows.push_back(
            ScheduledDecodeRow{
                .session = *s0, .kind = PartKind::decode, .rows = 1, .bounds = sched.session_bounds(*s0)});
        CHECK_THROWS_AS(sched.complete_step(empty_with_rows), std::invalid_argument);

        // Duplicate session in decode_rows must be rejected without mutating kv_len.
        ScheduledStep dup_step;
        dup_step.is_chunk = false;
        dup_step.live_rows = 4;
        dup_step.bucket_rows = 4;
        const SessionKvBounds b0 = sched.session_bounds(*s0);
        dup_step.decode_rows.push_back(
            ScheduledDecodeRow{.session = *s0, .kind = PartKind::decode, .rows = 2, .bounds = b0});
        dup_step.decode_rows.push_back(
            ScheduledDecodeRow{.session = *s0, .kind = PartKind::decode, .rows = 2, .bounds = b0});
        CHECK_THROWS_AS(sched.complete_step(dup_step), std::invalid_argument);
        CHECK(sched.session_bounds(*s0).kv_len == 98);

        // Tampered chunk_rows near INT64_MAX must fail cleanly without signed-overflow UB.
        ScheduledStep overflow_chunk;
        overflow_chunk.is_chunk = true;
        overflow_chunk.chunk_session = *s1;
        overflow_chunk.chunk_first = 10;
        overflow_chunk.chunk_rows = std::numeric_limits<std::int64_t>::max();
        overflow_chunk.live_rows = 1;
        overflow_chunk.bucket_rows = 2048;
        overflow_chunk.chunk_bounds = sched.session_bounds(*s1);
        CHECK_THROWS_AS(sched.complete_step(overflow_chunk), std::invalid_argument);
        CHECK(sched.session_bounds(*s1).kv_len == 10);
    }
}

#ifdef AMIOM_WITH_DEVICE_RUNNER

#include <cmath>
#include <cstring>

#include "amiom/bf16.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/engine/multi_session_runner.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/graph_runner.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/model/weights.hpp"

namespace {

using amiom::engine::ExecuteStepOptions;
using amiom::engine::MultiSessionRunner;
using amiom::engine::PackedStepBounds;
using amiom::engine::StepExecutionResult;
using amiom::model::Backbone;
using amiom::model::BackboneWeights;
using amiom::model::BaselineColdExpertConfig;
using amiom::model::BaselineColdExpertHook;
using amiom::model::GraphBucketConfig;
using amiom::model::GraphRunner;
using amiom::model::KvCache;
using amiom::model::KvCacheConfig;
using amiom::model::KvMode;
using amiom::model::ModelArgs;

ModelArgs make_synthetic_6l_args() {
    ModelArgs args;
    args.vocab_size = 256;
    args.dim = 512;
    args.n_layers = 6;
    args.head_dim = 512;
    args.index_head_dim = 128;
    args.window_size = 128;
    // L0: ratio-0 SWA; L1-2: ratio-2 compressor+indexer; L3-5: ratio-1 candidates(L3)+indexer(L3,L4)
    args.compress_ratios = {0, 2, 2, 1, 1, 1};
    args.kv_source_layers = {1, 3};
    args.index_source_layers = {1, 3, 4};
    args.candidate_source_layer = 3;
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
        const std::uint32_t h =
            static_cast<std::uint32_t>((i * 2654435761u) ^ (static_cast<std::uint32_t>(seed) * 2246822519u));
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

BackboneWeights make_synthetic_6l_weights(amiom::Device& dev) {
    const ModelArgs args = make_synthetic_6l_args();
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

    BackboneWeights bw;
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
    bw.expert_slots.map.resize(static_cast<std::size_t>(args.n_layers * args.n_routed_experts));
    bw.expert_slots.pools.resize(1);
    bw.expert_slots.pools[0].resize(static_cast<std::size_t>(args.n_layers));
    for (int l = 0; l < args.n_layers; ++l) {
        auto& pool = bw.expert_slots.pools[0][static_cast<std::size_t>(l)];
        pool.w1 = exp_w1;
        pool.w3 = exp_w3;
        pool.w2 = exp_w2;
        pool.expert_ids = {0, 1, 2, 3};
        for (int e = 0; e < args.n_routed_experts; ++e) {
            bw.expert_slots.map[static_cast<std::size_t>(l * args.n_routed_experts + e)] =
                amiom::model::ExpertSlot{.rank = 0, .slot = e};
        }
    }
    return bw;
}

std::vector<std::uint16_t> extract_row_logits_bf16(const amiom::Tensor& logits_rank0, std::int32_t row, int vocab) {
    const std::vector<std::uint16_t> all = logits_rank0.to_vector<std::uint16_t>();
    const auto v = static_cast<std::size_t>(vocab);
    const auto off = static_cast<std::size_t>(row) * v;
    REQUIRE(off + v <= all.size());
    return std::vector<std::uint16_t>(
        all.begin() + static_cast<std::ptrdiff_t>(off), all.begin() + static_cast<std::ptrdiff_t>(off + v));
}

float max_bf16_abs_diff(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b) {
    REQUIRE(a.size() == b.size());
    float max_diff = 0.0f;
    for (std::size_t i = 0u; i < a.size(); ++i) {
        const float va = amiom::BFloat16{a[i]}.to_float();
        const float vb = amiom::BFloat16{b[i]}.to_float();
        REQUIRE(std::isfinite(va));
        REQUIRE(std::isfinite(vb));
        max_diff = std::max(max_diff, std::fabs(va - vb));
    }
    return max_diff;
}

}  // namespace

TEST_SUITE("device") {
    // Note: first HIP device init in a process triggers ~61 MiB one-time ROCm COMGR fatbin extraction in $TMPDIR
    // (0 B written by the test itself; within the 8-64 MiB per-case band).
    TEST_CASE("MultiSessionRunner achieves zero per-step device allocation across >= 16 interleaved steps") {
        amiom::Device dev(0);
        const BackboneWeights bw = make_synthetic_6l_weights(dev);
        Backbone backbone(bw, /*max_rope_positions=*/512);
        BaselineColdExpertHook cold_hook(
            nullptr, bw.expert_slots, bw.args, &dev, BaselineColdExpertConfig{.staging_slots = 1, .max_rows = 128});

        KvCache kv(
            bw.args,
            {&dev},
            KvCacheConfig{
                .world_size = 1,
                .max_sessions = 4,
                .context_length = 256,
                .chunk_tokens = 128,
                .mode = KvMode::CompactFp4Fp8,
            });
        GraphRunner graph_runner(
            backbone,
            kv,
            GraphBucketConfig{
                .decode_buckets = {1, 2, 4, 8},
                .prefill_buckets = {64, 128},
                .enable_graphs = true,
                .poison_pad_rows = true,
                .max_decode_logit_rows = 8,
                .max_prefill_logit_rows = 1,
            });

        MultiSessionSchedulerConfig sched_cfg;
        sched_cfg.max_sessions = 4;
        sched_cfg.max_context_per_session = 256;
        sched_cfg.prefill_chunk_tokens = 64;
        sched_cfg.max_prefill_chunk_tokens = 128;
        sched_cfg.decode_buckets = {1, 2, 4, 8};
        sched_cfg.prefill_buckets = {64, 128};
        MultiSessionScheduler sched(sched_cfg);
        MultiSessionRunner runner(sched, graph_runner, kv);

        std::vector<std::vector<std::int32_t>> prompts(4);
        for (int s = 0; s < 4; ++s) {
            prompts[static_cast<std::size_t>(s)].resize(128);
            for (int i = 0; i < 128; ++i) {
                prompts[static_cast<std::size_t>(s)][static_cast<std::size_t>(i)] = (s * 41 + i * 7 + 3) % 256;
            }
        }
        std::vector<std::int32_t> next_decode_tok(4, 11);

        const auto s0 = sched.admit(1, 64, 0);
        const auto s1 = sched.admit(2, 128, 0);
        REQUIRE(s0.has_value());
        REQUIRE(s1.has_value());

        auto run_one = [&]() {
            const ScheduledStep step = sched.next_step();
            REQUIRE(step.live_rows > 0);
            std::vector<std::int32_t> toks;
            if (step.is_chunk) {
                const auto& p = prompts[static_cast<std::size_t>(step.chunk_session)];
                toks.assign(
                    p.begin() + static_cast<std::ptrdiff_t>(step.chunk_first),
                    p.begin() + static_cast<std::ptrdiff_t>(step.chunk_first + step.chunk_rows));
            } else {
                toks.reserve(static_cast<std::size_t>(step.live_rows));
                for (const ScheduledDecodeRow& r : step.decode_rows) {
                    toks.push_back(next_decode_tok[static_cast<std::size_t>(r.session)]);
                }
            }
            const StepExecutionResult res = runner.execute_step(step, toks, cold_hook);
            if (!step.is_chunk) {
                REQUIRE(res.argmax_ids.size() == static_cast<std::size_t>(step.live_rows));
                for (std::size_t i = 0; i < step.decode_rows.size(); ++i) {
                    next_decode_tok[static_cast<std::size_t>(step.decode_rows[i].session)] = res.argmax_ids[i];
                }
            } else if (!res.argmax_ids.empty()) {
                next_decode_tok[static_cast<std::size_t>(step.chunk_session)] = res.argmax_ids[0];
            }
            return step;
        };

        // Warmup: prefill s0 & s1 and capture decode graph.
        for (int w = 0; w < 6; ++w) {
            (void)run_one();
        }
        // Admit s2 mid-stream to exercise interleaved 64-token chunked prefill + decode post-warmup.
        const auto s2 = sched.admit(3, 128, 0);
        REQUIRE(s2.has_value());

        const std::size_t alloc_after_warmup = dev.allocated_bytes();
        int chunk_steps_seen = 0;
        int decode_steps_seen = 0;
        for (int iter = 0; iter < 18; ++iter) {
            const ScheduledStep st = run_one();
            CHECK(dev.allocated_bytes() == alloc_after_warmup);
            if (st.is_chunk) {
                ++chunk_steps_seen;
            } else {
                ++decode_steps_seen;
            }
        }
        CHECK(chunk_steps_seen >= 2);
        CHECK(decode_steps_seen >= 14);
        CHECK(graph_runner.stats().decode_graph_replays > 0u);
        for (const std::int32_t s : {*s0, *s1, *s2}) {
            CHECK(kv.session_position(s) == sched.session_bounds(s).kv_len);
        }
    }

    TEST_CASE("MultiSessionRunner isolates concurrent sessions from adversarial peer with exact bucket parity") {
        amiom::Device dev(0);
        const BackboneWeights bw = make_synthetic_6l_weights(dev);
        Backbone backbone(bw, /*max_rope_positions=*/512);
        BaselineColdExpertHook cold_hook(
            nullptr, bw.expert_slots, bw.args, &dev, BaselineColdExpertConfig{.staging_slots = 1, .max_rows = 128});

        // Deterministic prompt & decode stream for target session A.
        std::vector<std::int32_t> prompt_a(70);
        for (int i = 0; i < 70; ++i) {
            prompt_a[static_cast<std::size_t>(i)] = (i * 13 + 5) % 256;
        }
        const std::array<std::int32_t, 6> decode_a{17, 42, 99, 131, 203, 7};

        std::vector<std::int32_t> prompt_b(64);
        std::vector<std::int32_t> prompt_adv(128);
        for (int i = 0; i < 64; ++i) {
            prompt_b[static_cast<std::size_t>(i)] = (i * 29 + 11) % 256;
        }
        for (int i = 0; i < 128; ++i) {
            prompt_adv[static_cast<std::size_t>(i)] = (i % 2 == 0) ? 255 : 0;
        }
        const std::array<std::int32_t, 6> decode_b{3, 22, 41, 60, 79, 98};
        const std::array<std::int32_t, 6> decode_adv{255, 0, 255, 0, 255, 0};

        auto run_isolated = [&](const std::vector<std::int32_t>& prompt,
                                const std::array<std::int32_t, 6>& dec_toks,
                                const std::vector<std::int32_t>& decode_buckets) {
            KvCache kv(
                bw.args,
                {&dev},
                KvCacheConfig{
                    .world_size = 1,
                    .max_sessions = 1,
                    .context_length = 256,
                    .chunk_tokens = 128,
                    .mode = KvMode::CompactFp4Fp8,
                });
            GraphRunner gr(
                backbone,
                kv,
                GraphBucketConfig{
                    .decode_buckets = decode_buckets,
                    .prefill_buckets = {64, 128},
                    .enable_graphs = true,
                    .poison_pad_rows = true,
                    .max_decode_logit_rows = static_cast<std::size_t>(decode_buckets.back()),
                    .max_prefill_logit_rows = 1,
                });
            MultiSessionSchedulerConfig sc;
            sc.max_sessions = 1;
            sc.max_context_per_session = 256;
            sc.prefill_chunk_tokens = 64;
            sc.max_prefill_chunk_tokens = 64;
            sc.decode_buckets = decode_buckets;
            sc.prefill_buckets = {64, 128};
            sc.reproducible_mode = true;
            MultiSessionScheduler sched(sc);
            MultiSessionRunner runner(sched, gr, kv);

            REQUIRE(sched.admit(1, static_cast<std::int64_t>(prompt.size()), 0).has_value());
            while (true) {
                const ScheduledStep st = sched.next_step();
                if (!st.is_chunk) {
                    break;
                }
                const auto toks = std::span<const std::int32_t>(
                    prompt.data() + st.chunk_first, static_cast<std::size_t>(st.chunk_rows));
                (void)runner.execute_step(st, toks, cold_hook);
            }

            std::vector<std::vector<std::uint16_t>> out;
            for (const std::int32_t tok : dec_toks) {
                const ScheduledStep st = sched.next_step();
                REQUIRE_FALSE(st.is_chunk);
                const std::array<std::int32_t, 1> t{tok};
                const StepExecutionResult res = runner.execute_step(st, t, cold_hook);
                out.push_back(extract_row_logits_bf16(res.logits_rank0, 0, bw.args.vocab_size));
            }
            return out;
        };

        // Identical bucket padding (bucket_rows = 4) and distinct bucket sizes (bucket_rows = 2 and 8).
        const auto ref_a_b4 = run_isolated(prompt_a, decode_a, {4});
        const auto ref_a_b2 = run_isolated(prompt_a, decode_a, {2, 4});
        const auto ref_a_b8 = run_isolated(prompt_a, decode_a, {8});
        const auto ref_b_b4 = run_isolated(prompt_b, decode_b, {4});
        const auto ref_b_b2 = run_isolated(prompt_b, decode_b, {2, 4});
        const auto ref_c_b4 = run_isolated(prompt_adv, decode_adv, {4});

        // Concurrent 3-session run in bucket_rows = 4 alongside a normal peer (B) and an adversarial peer (C).
        KvCache kv_multi(
            bw.args,
            {&dev},
            KvCacheConfig{
                .world_size = 1,
                .max_sessions = 4,
                .context_length = 256,
                .chunk_tokens = 128,
                .mode = KvMode::CompactFp4Fp8,
            });
        GraphRunner gr_multi(
            backbone,
            kv_multi,
            GraphBucketConfig{
                .decode_buckets = {1, 2, 4},
                .prefill_buckets = {64, 128},
                .enable_graphs = true,
                .poison_pad_rows = true,
                .max_decode_logit_rows = 4,
                .max_prefill_logit_rows = 1,
            });
        MultiSessionSchedulerConfig sc_multi;
        sc_multi.max_sessions = 4;
        sc_multi.max_context_per_session = 256;
        sc_multi.prefill_chunk_tokens = 64;
        sc_multi.max_prefill_chunk_tokens = 64;
        sc_multi.decode_buckets = {1, 2, 4};
        sc_multi.prefill_buckets = {64, 128};
        sc_multi.reproducible_mode = true;
        MultiSessionScheduler sched_multi(sc_multi);
        MultiSessionRunner runner_multi(sched_multi, gr_multi, kv_multi);

        const auto sa = sched_multi.admit(1, 70, 0);
        const auto sb = sched_multi.admit(2, 64, 0);
        const auto sc_adv = sched_multi.admit(3, 128, 0);
        REQUIRE(sa.has_value());
        REQUIRE(sb.has_value());
        REQUIRE(sc_adv.has_value());

        // Hold A and B decode until all 3 sessions finish prefill so all 3 decode together in bucket_rows = 4,
        // while prefill chunks of A, B, and adversarial C interleave freely across the same KvCache pools.
        std::vector<std::vector<std::int32_t>> all_prompts = {prompt_a, prompt_b, prompt_adv};
        for (int c = 0; c < 5; ++c) {
            const ScheduledStep st = sched_multi.next_step();
            if (!st.is_chunk) {
                for (const ScheduledDecodeRow& r : st.decode_rows) {
                    sched_multi.set_waiting(r.session, true);
                }
                --c;
                continue;
            }
            const auto& p = all_prompts[static_cast<std::size_t>(st.chunk_session)];
            const auto toks =
                std::span<const std::int32_t>(p.data() + st.chunk_first, static_cast<std::size_t>(st.chunk_rows));
            (void)runner_multi.execute_step(st, toks, cold_hook);
        }
        sched_multi.set_waiting(*sa, false);
        sched_multi.set_waiting(*sb, false);
        sched_multi.set_waiting(*sc_adv, false);
        REQUIRE(sched_multi.active_decoder_count() == 3);

        for (std::size_t step_i = 0; step_i < decode_a.size(); ++step_i) {
            const ScheduledStep st = sched_multi.next_step();
            REQUIRE_FALSE(st.is_chunk);
            REQUIRE(st.live_rows == 3);
            REQUIRE(st.bucket_rows == 4);
            std::vector<std::int32_t> toks;
            std::int32_t row_a = -1;
            std::int32_t row_b = -1;
            std::int32_t row_c = -1;
            for (std::size_t idx = 0; idx < st.decode_rows.size(); ++idx) {
                const std::int32_t sid = st.decode_rows[idx].session;
                if (sid == *sa) {
                    toks.push_back(decode_a[step_i]);
                    row_a = static_cast<std::int32_t>(idx);
                } else if (sid == *sb) {
                    toks.push_back(decode_b[step_i]);
                    row_b = static_cast<std::int32_t>(idx);
                } else {
                    toks.push_back(decode_adv[step_i]);
                    row_c = static_cast<std::int32_t>(idx);
                }
            }
            REQUIRE(row_a >= 0);
            REQUIRE(row_b >= 0);
            REQUIRE(row_c >= 0);
            const StepExecutionResult res = runner_multi.execute_step(st, toks, cold_hook);
            const PackedStepBounds& packed = runner_multi.last_packed_bounds();
            REQUIRE(packed.session_ids.size() == 4u);
            CHECK(packed.session_ids[3] == -1);
            CHECK(packed.positions[3] == -1);
            CHECK(packed.row_ids[3] == -1);
            CHECK(packed.kv_start[3] == 0);
            CHECK(packed.kv_len[3] == 0);
            const auto got_a = extract_row_logits_bf16(res.logits_rank0, row_a, bw.args.vocab_size);
            const auto got_b = extract_row_logits_bf16(res.logits_rank0, row_b, bw.args.vocab_size);
            const auto got_c = extract_row_logits_bf16(res.logits_rank0, row_c, bw.args.vocab_size);
            CHECK(max_bf16_abs_diff(got_a, ref_a_b4[step_i]) == 0.0f);
            CHECK(max_bf16_abs_diff(got_a, ref_a_b2[step_i]) <= 1e-4f);
            CHECK(max_bf16_abs_diff(got_a, ref_a_b8[step_i]) <= 1e-4f);
            CHECK(max_bf16_abs_diff(got_b, ref_b_b4[step_i]) == 0.0f);
            CHECK(max_bf16_abs_diff(got_b, ref_b_b2[step_i]) <= 1e-4f);
            CHECK(max_bf16_abs_diff(got_c, ref_c_b4[step_i]) == 0.0f);
        }
    }

    TEST_CASE("MultiSessionRunner rejects Released PrefillScratchLease and out-of-bounds steps pre-dispatch") {
        amiom::Device dev(0);
        const BackboneWeights bw = make_synthetic_6l_weights(dev);
        Backbone backbone(bw, /*max_rope_positions=*/256);
        BaselineColdExpertHook cold_hook(
            nullptr, bw.expert_slots, bw.args, &dev, BaselineColdExpertConfig{.staging_slots = 1, .max_rows = 64});

        KvCache kv(
            bw.args,
            {&dev},
            KvCacheConfig{
                .world_size = 1,
                .max_sessions = 4,
                .context_length = 128,
                .chunk_tokens = 64,
                .mode = KvMode::CompactFp4Fp8,
            });
        GraphRunner gr(
            backbone,
            kv,
            GraphBucketConfig{
                .decode_buckets = {1, 2, 4},
                .prefill_buckets = {64},
                .enable_graphs = true,
                .poison_pad_rows = true,
                .max_decode_logit_rows = 4,
                .max_prefill_logit_rows = 1,
            });
        MultiSessionSchedulerConfig sc;
        sc.max_sessions = 4;
        sc.max_context_per_session = 96;  // strictly < KvCache context_length (128)
        sc.prefill_chunk_tokens = 64;
        sc.max_prefill_chunk_tokens = 64;
        sc.decode_buckets = {2, 4};  // 1-row decode pads slot 1 with -1 sentinels
        sc.prefill_buckets = {64};
        MultiSessionScheduler sched(sc);
        MultiSessionRunner runner(sched, gr, kv);

        const auto s0 = sched.admit(1, 32, 0);
        REQUIRE(s0.has_value());
        const ScheduledStep chunk_step = sched.next_step();
        REQUIRE(chunk_step.is_chunk);
        const std::vector<std::int32_t> chunk_toks(32, 5);

        // Tampered chunk bucket_rows > GraphRunner max prefill bucket is rejected pre-dispatch.
        ScheduledStep bad_chunk_bucket = chunk_step;
        bad_chunk_bucket.bucket_rows = 128;
        CHECK_THROWS_AS((void)runner.execute_step(bad_chunk_bucket, chunk_toks, cold_hook), std::invalid_argument);
        CHECK(runner.executed_steps() == 0u);
        CHECK(runner.last_packed_bounds().session_ids.empty());

        // Partial chunk accepted_rows must be rejected pre-dispatch to prevent KvCache/scheduler desync.
        const std::array<std::int32_t, 1> partial_chunk_acc{16};
        ExecuteStepOptions partial_chunk_opts;
        partial_chunk_opts.accepted_rows = partial_chunk_acc;
        CHECK_THROWS_AS(
            (void)runner.execute_step(chunk_step, chunk_toks, cold_hook, partial_chunk_opts), std::invalid_argument);
        CHECK(runner.executed_steps() == 0u);
        CHECK(kv.session_position(*s0) == 0);
        CHECK(sched.session_bounds(*s0).kv_len == 0);
        CHECK(runner.last_packed_bounds().session_ids.empty());

        // Released PrefillScratchLease must reject prefill before GPU dispatch.
        gr.prefill_scratch_lease().release_prefill_scratch();
        CHECK_THROWS_AS((void)runner.execute_step(chunk_step, chunk_toks, cold_hook), std::logic_error);
        CHECK(runner.executed_steps() == 0u);
        CHECK(gr.stats().prefill_chunks == 0u);

        // Reacquire restores prefill cleanly; test deferred commit rejecting partial chunk accepted_rows.
        gr.prefill_scratch_lease().reacquire_prefill_scratch();
        ExecuteStepOptions deferred_chunk_opts;
        deferred_chunk_opts.complete_scheduler = false;
        const StepExecutionResult ok = runner.execute_step(chunk_step, chunk_toks, cold_hook, deferred_chunk_opts);
        CHECK(ok.is_chunk);
        CHECK(runner.executed_steps() == 1u);
        CHECK(kv.session_position(*s0) == 32);

        // Verify chunk pad sentinels in [32, 64).
        const PackedStepBounds& chunk_packed = runner.last_packed_bounds();
        REQUIRE(chunk_packed.session_ids.size() == 64u);
        for (std::size_t i = 32u; i < 64u; ++i) {
            CHECK(chunk_packed.session_ids[i] == -1);
            CHECK(chunk_packed.positions[i] == -1);
            CHECK(chunk_packed.row_ids[i] == -1);
            CHECK(chunk_packed.kv_start[i] == 0);
            CHECK(chunk_packed.kv_len[i] == 0);
        }

        // commit_step() must also reject partial chunk accepted_rows and accept exact {chunk_rows}.
        CHECK_THROWS_AS(runner.commit_step(chunk_step, partial_chunk_acc), std::invalid_argument);
        CHECK(sched.session_bounds(*s0).kv_len == 0);
        const std::array<std::int32_t, 1> full_chunk_acc{32};
        runner.commit_step(chunk_step, full_chunk_acc);
        CHECK(sched.session_bounds(*s0).kv_len == 32);

        // Stale already-completed chunk step must throw pre-dispatch without advancing KvCache or executed_steps.
        CHECK_THROWS_AS((void)runner.execute_step(chunk_step, chunk_toks, cold_hook), std::invalid_argument);
        CHECK(runner.executed_steps() == 1u);
        CHECK(kv.session_position(*s0) == 32);

        // Tampered out-of-bounds decode steps are rejected pre-dispatch without mutating runner or KvCache state.
        ScheduledStep bad_bounds = sched.next_step();
        REQUIRE_FALSE(bad_bounds.is_chunk);
        bad_bounds.decode_rows[0].bounds.kv_start += 64;  // wrong session base offset
        const std::array<std::int32_t, 1> one_tok{9};
        CHECK_THROWS_AS((void)runner.execute_step(bad_bounds, one_tok, cold_hook), std::invalid_argument);
        CHECK(runner.executed_steps() == 1u);
        CHECK(kv.session_position(*s0) == 32);

        // max_context between scheduler max_context_per_session (96) and KvCache context_length (128) is rejected.
        ScheduledStep bad_max_ctx = sched.next_step();
        bad_max_ctx.decode_rows[0].bounds.max_context = 112;
        CHECK_THROWS_AS((void)runner.execute_step(bad_max_ctx, one_tok, cold_hook), std::invalid_argument);
        CHECK(runner.executed_steps() == 1u);
        CHECK(kv.session_position(*s0) == 32);

        ScheduledStep bad_overflow = sched.next_step();
        bad_overflow.decode_rows[0].bounds.kv_len = 96;  // position 96 >= max_context 96
        CHECK_THROWS_AS((void)runner.execute_step(bad_overflow, one_tok, cold_hook), std::invalid_argument);
        CHECK(runner.executed_steps() == 1u);
        CHECK(kv.session_position(*s0) == 32);

        // Invalid accepted_rows must throw before mutating last_packed_bounds().
        const ScheduledStep good_dec = sched.next_step();
        const std::array<std::int32_t, 1> bad_acc{0};
        ExecuteStepOptions bad_acc_opts;
        bad_acc_opts.accepted_rows = bad_acc;
        CHECK_THROWS_AS((void)runner.execute_step(good_dec, one_tok, cold_hook, bad_acc_opts), std::invalid_argument);
        CHECK(runner.executed_steps() == 1u);
        CHECK(runner.last_packed_bounds().is_chunk);

        // Valid decode step (live_rows = 1, bucket_rows = 2) packs exact -1 pad sentinels and runs cleanly.
        const StepExecutionResult dec_res = runner.execute_step(good_dec, one_tok, cold_hook);
        CHECK(dec_res.live_rows == 1);
        CHECK(dec_res.bucket_rows == 2);
        CHECK(runner.executed_steps() == 2u);
        CHECK(kv.session_position(*s0) == 33);
        const PackedStepBounds& packed = runner.last_packed_bounds();
        REQUIRE(packed.session_ids.size() == 2u);
        CHECK(packed.session_ids[0] == 0);
        CHECK(packed.positions[0] == 32);
        CHECK(packed.row_ids[0] == 32);
        CHECK(packed.kv_start[0] == 0);
        CHECK(packed.kv_len[0] == 33);
        CHECK(packed.session_ids[1] == -1);
        CHECK(packed.positions[1] == -1);
        CHECK(packed.row_ids[1] == -1);
        CHECK(packed.kv_start[1] == 0);
        CHECK(packed.kv_len[1] == 0);

        // Stale already-completed decode step must throw pre-dispatch with executed_steps() and KvCache unchanged.
        CHECK_THROWS_AS((void)runner.execute_step(good_dec, one_tok, cold_hook), std::invalid_argument);
        CHECK(runner.executed_steps() == 2u);
        CHECK(kv.session_position(*s0) == 33);

        // Malformed empty step with non-empty decode_rows in commit_step() must throw without touching KvCache.
        ScheduledStep bad_empty_commit = sched.next_step();
        bad_empty_commit.live_rows = 0;
        CHECK_THROWS_AS(runner.commit_step(bad_empty_commit), std::invalid_argument);
        CHECK(kv.session_position(*s0) == 33);

        // Step for a released session must throw pre-dispatch with executed_steps() and KvCache unchanged.
        const ScheduledStep released_step = sched.next_step();
        sched.release(*s0);
        CHECK_THROWS_AS((void)runner.execute_step(released_step, one_tok, cold_hook), std::invalid_argument);
        CHECK(runner.executed_steps() == 2u);
        CHECK(kv.session_position(*s0) == 33);
    }

    TEST_CASE("MultiSessionRunner executes 48-row (>32) 16-session ragged decode batch with partial commit") {
        amiom::Device dev(0);
        const BackboneWeights bw = make_synthetic_6l_weights(dev);
        Backbone backbone(bw, /*max_rope_positions=*/256);
        BaselineColdExpertHook cold_hook(
            nullptr, bw.expert_slots, bw.args, &dev, BaselineColdExpertConfig{.staging_slots = 1, .max_rows = 64});

        KvCache kv(
            bw.args,
            {&dev},
            KvCacheConfig{
                .world_size = 1,
                .max_sessions = 16,
                .context_length = 128,
                .chunk_tokens = 64,
                .mode = KvMode::CompactFp4Fp8,
            });
        GraphRunner gr(
            backbone,
            kv,
            GraphBucketConfig{
                .decode_buckets = {1, 2, 4, 8, 16, 24, 32, 48},
                .prefill_buckets = {64},
                .enable_graphs = true,
                .poison_pad_rows = true,
                .max_decode_logit_rows = 48,
                .max_prefill_logit_rows = 1,
            });
        MultiSessionSchedulerConfig sc;
        sc.max_sessions = 16;
        sc.max_context_per_session = 128;
        sc.prefill_chunk_tokens = 64;
        sc.max_prefill_chunk_tokens = 64;
        sc.decode_buckets = {1, 2, 4, 8, 16, 24, 32, 48};
        sc.prefill_buckets = {64};
        MultiSessionScheduler sched(sc);
        MultiSessionRunner runner(sched, gr, kv);

        // Admit 16 sessions and prefill 4 tokens each so every session has valid KV before 48-row decode.
        for (std::int32_t s = 0; s < 16; ++s) {
            const auto sid = sched.admit(static_cast<std::uint64_t>(s), 4, 0);
            REQUIRE(sid.has_value());
            REQUIRE(*sid == s);
        }
        for (int c = 0; c < 16; ++c) {
            const ScheduledStep st = sched.next_step();
            REQUIRE(st.is_chunk);
            const std::array<std::int32_t, 4> ptoks{
                (st.chunk_session * 5 + 1) % 256,
                (st.chunk_session * 5 + 2) % 256,
                (st.chunk_session * 5 + 3) % 256,
                (st.chunk_session * 5 + 4) % 256,
            };
            (void)runner.execute_step(st, ptoks, cold_hook);
            sched.set_waiting(st.chunk_session, true);
        }
        for (std::int32_t s = 0; s < 16; ++s) {
            sched.set_waiting(s, false);
        }
        REQUIRE(sched.active_decoder_count() == 16);

        // Ragged hook: draft_len = 2 -> 3 rows/session x 16 sessions = 48 rows (> 32).
        sched.set_ragged_draft_hook([](std::int32_t, std::int32_t) -> std::int32_t { return 2; });

        std::vector<std::int32_t> batch_toks(48);
        for (int i = 0; i < 48; ++i) {
            batch_toks[static_cast<std::size_t>(i)] = (i * 11 + 7) % 256;
        }

        // First 48-row batch (warmup capture) with deferred partial acceptance commit.
        const ScheduledStep st1 = sched.next_step();
        REQUIRE_FALSE(st1.is_chunk);
        CHECK(st1.live_rows == 48);
        CHECK(st1.bucket_rows == 48);
        REQUIRE(st1.decode_rows.size() == 16u);

        ExecuteStepOptions deferred_opts;
        deferred_opts.complete_scheduler = false;
        const StepExecutionResult res1 = runner.execute_step(st1, batch_toks, cold_hook, deferred_opts);
        CHECK(res1.logits_rank0.shape() == amiom::Shape{48u, static_cast<std::size_t>(bw.args.vocab_size)});
        CHECK(res1.session_slices.size() == 16u);
        const std::vector<std::uint16_t> logits_host = res1.logits_rank0.to_vector<std::uint16_t>();
        for (const std::uint16_t bits : logits_host) {
            CHECK(std::isfinite(amiom::BFloat16{bits}.to_float()));
        }

        std::vector<std::int32_t> partial_acc(16);
        for (std::size_t i = 0; i < 16u; ++i) {
            partial_acc[i] = 1 + static_cast<std::int32_t>(i % 3);  // 1, 2, or 3 accepted rows
        }
        runner.commit_step(st1, partial_acc);
        for (std::size_t i = 0; i < 16u; ++i) {
            const std::int32_t sid = st1.decode_rows[i].session;
            CHECK(sched.session_bounds(sid).kv_len == 4 + partial_acc[i]);
            CHECK(kv.session_position(sid) == 4 + partial_acc[i]);
        }

        // Second 48-row batch replays with 0 B device allocation growth.
        const std::size_t alloc_before = dev.allocated_bytes();
        const ScheduledStep st2 = sched.next_step();
        REQUIRE(st2.live_rows == 48);
        REQUIRE(st2.bucket_rows == 48);
        const StepExecutionResult res2 = runner.execute_step(st2, batch_toks, cold_hook);
        CHECK(res2.live_rows == 48);
        CHECK(dev.allocated_bytes() == alloc_before);
        CHECK(gr.stats().decode_graph_replays > 0u);
    }
}

#endif  // AMIOM_WITH_DEVICE_RUNNER
