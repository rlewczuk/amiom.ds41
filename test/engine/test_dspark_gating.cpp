// SPDX-License-Identifier: Apache-2.0

// Pure-host Dinkelbach ragged Draft Length / concurrency break-even gate tests, plus the 1-GPU DsparkEngineRunner
// integration suite.

#include <doctest/doctest.h>
#include <cstdlib>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "amiom/engine/dspark_gating.hpp"
#include "amiom/engine/multi_session_scheduler.hpp"

namespace {

using amiom::engine::DsparkAdaptiveGate;
using amiom::engine::DsparkBatchPlan;
using amiom::engine::DsparkDraftSignal;
using amiom::engine::DsparkGateDecision;
using amiom::engine::DsparkGatingConfig;
using amiom::engine::DsparkMode;
using amiom::engine::DsparkStepTelemetry;
using amiom::engine::GateReason;
using amiom::engine::kDsparkMaxDraftLen;
using amiom::engine::MultiSessionScheduler;
using amiom::engine::MultiSessionSchedulerConfig;
using amiom::engine::parse_drafter_option;

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

DsparkDraftSignal make_signal(
    std::int32_t session,
    std::int32_t max_available_drafts,
    bool ring_primed,
    bool greedy,
    std::array<float, kDsparkMaxDraftLen> conf,
    std::array<float, kDsparkMaxDraftLen> margin,
    bool grammar_trimmed = false) {
    DsparkDraftSignal s;
    s.session = session;
    s.max_available_drafts = max_available_drafts;
    s.ring_primed = ring_primed;
    s.greedy = greedy;
    s.grammar_trimmed = grammar_trimmed;
    s.conf_logits = conf;
    s.top2_margins = margin;
    return s;
}

DsparkDraftSignal uniform_signal(
    std::int32_t session,
    float conf,
    float margin,
    bool greedy = true,
    std::int32_t max_available = kDsparkMaxDraftLen) {
    std::array<float, kDsparkMaxDraftLen> c{};
    std::array<float, kDsparkMaxDraftLen> m{};
    c.fill(conf);
    m.fill(margin);
    return make_signal(session, max_available, true, greedy, c, m);
}

double survival_at(
    const DsparkGatingConfig& cfg, const DsparkDraftSignal& sig, double accept_scale, std::int32_t depth) {
    double s = 1.0;
    for (std::int32_t j = 0; j < depth; ++j) {
        const double logit = static_cast<double>(cfg.dinkelbach_conf_weight) *
                                 static_cast<double>(sig.conf_logits[static_cast<std::size_t>(j)]) +
                             static_cast<double>(cfg.dinkelbach_margin_weight) *
                                 static_cast<double>(sig.top2_margins[static_cast<std::size_t>(j)]) +
                             static_cast<double>(cfg.dinkelbach_bias);
        s *= accept_scale * sigmoid(logit);
    }
    return s;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("host_dspark_gating: option defaults and parse_drafter_option mappings") {
        const DsparkGatingConfig d;
        CHECK(d.mode == DsparkMode::Embedded);
        CHECK(d.drafter_path.empty());
        CHECK(d.draft_max_lanes == 6);
        CHECK(d.dinkelbach_conf_weight == 0.75f);
        CHECK(d.dinkelbach_margin_weight == 0.55f);
        CHECK(d.dinkelbach_bias == -0.93f);
        CHECK(d.modeled_base_ms == 12.0f);
        CHECK(d.modeled_row_ms == 1.2f);
        CHECK(d.sampled_accept_scale == 0.93f);
        CHECK(d.lambda_ewma_alpha == 0.15f);
        CHECK_FALSE(d.fixed_draft_len.has_value());
        CHECK(d.decode_buckets == std::vector<std::int32_t>{1, 2, 4, 8, 16, 24, 32, 48});

        DsparkGatingConfig base;
        base.mode = DsparkMode::Standalone;
        base.drafter_path = "old.gguf";
        base.draft_max_lanes = 3;
        base.fixed_draft_len = 2;

        const DsparkGatingConfig off = parse_drafter_option("off", base);
        CHECK(off.mode == DsparkMode::Off);
        CHECK(off.drafter_path.empty());
        CHECK(off.draft_max_lanes == 3);
        CHECK(off.fixed_draft_len == 2);

        const DsparkGatingConfig embedded = parse_drafter_option("embedded", base);
        CHECK(embedded.mode == DsparkMode::Embedded);
        CHECK(embedded.drafter_path.empty());

        const DsparkGatingConfig standalone = parse_drafter_option("/models/dflash.gguf", base);
        CHECK(standalone.mode == DsparkMode::Standalone);
        CHECK(standalone.drafter_path == "/models/dflash.gguf");
        CHECK(standalone.draft_max_lanes == 3);

        CHECK_THROWS_AS((void)parse_drafter_option(""), std::invalid_argument);
        CHECK_THROWS_AS((void)parse_drafter_option("", base), std::invalid_argument);
    }

    TEST_CASE("host_dspark_gating: constructor validates modeled times, weights, alpha, lanes, fixed depth, buckets") {
        auto rejects = [](DsparkGatingConfig cfg) {
            CHECK_THROWS_AS(DsparkAdaptiveGate(std::move(cfg)), std::invalid_argument);
        };
        {
            DsparkGatingConfig c;
            c.modeled_base_ms = 0.0f;
            rejects(c);
        }
        {
            DsparkGatingConfig c;
            c.modeled_row_ms = -1.0f;
            rejects(c);
        }
        {
            DsparkGatingConfig c;
            c.modeled_base_ms = std::numeric_limits<float>::quiet_NaN();
            rejects(c);
        }
        {
            DsparkGatingConfig c;
            c.lambda_ewma_alpha = 1.01f;
            rejects(c);
        }
        {
            DsparkGatingConfig c;
            c.lambda_ewma_alpha = -0.01f;
            rejects(c);
        }
        {
            DsparkGatingConfig c;
            c.draft_max_lanes = 0;
            rejects(c);
        }
        {
            DsparkGatingConfig c;
            c.fixed_draft_len = -1;
            rejects(c);
        }
        {
            DsparkGatingConfig c;
            c.fixed_draft_len = 6;
            rejects(c);
        }
        {
            DsparkGatingConfig c;
            c.decode_buckets = {};
            rejects(c);
        }
        {
            DsparkGatingConfig c;
            c.decode_buckets = {1, 2, 2, 4};
            rejects(c);
        }
        {
            DsparkGatingConfig c;
            c.decode_buckets = {0, 2, 4};
            rejects(c);
        }
        {
            DsparkGatingConfig c;
            c.dinkelbach_conf_weight = std::numeric_limits<float>::infinity();
            rejects(c);
        }
        {
            DsparkGatingConfig c;
            c.sampled_accept_scale = std::numeric_limits<float>::quiet_NaN();
            rejects(c);
        }
        {
            DsparkGatingConfig c;
            c.fixed_draft_len = 0;
            DsparkAdaptiveGate gate(c);
            CHECK(gate.config().fixed_draft_len == 0);
        }
    }

    TEST_CASE("host_dspark_gating: Dinkelbach pruning across confidence, margin, greedy and stochastic scale") {
        DsparkGatingConfig cfg;
        cfg.modeled_base_ms = 10.0f;
        cfg.modeled_row_ms = 1.0f;
        cfg.decode_buckets = {1, 48};
        DsparkAdaptiveGate gate(cfg);
        const double lambda = 1.0 / 11.0;
        const double threshold = lambda * static_cast<double>(cfg.modeled_row_ms);
        CHECK(gate.lambda_star() == lambda);

        const DsparkDraftSignal high = uniform_signal(1, 5.0f, 5.0f);
        const DsparkDraftSignal medium = uniform_signal(2, 0.0f, 0.0f);
        const DsparkDraftSignal low = uniform_signal(3, -5.0f, -5.0f);
        const DsparkBatchPlan plan = gate.plan_batch(
            std::span<const DsparkDraftSignal>{std::array<DsparkDraftSignal, 3>{high, medium, low}.data(), 3u}, 3);
        REQUIRE(plan.decisions.size() == 3u);
        CHECK_FALSE(plan.block_skip_all);

        auto expected_depth = [&](const DsparkDraftSignal& sig) {
            std::int32_t depth = 0;
            for (std::int32_t d = 1; d <= sig.max_available_drafts; ++d) {
                if (survival_at(cfg, sig, 1.0, d) > threshold) {
                    depth = d;
                }
            }
            return depth;
        };
        CHECK(plan.decisions[0].draft_len == expected_depth(high));
        CHECK(plan.decisions[0].draft_len == 5);
        CHECK(plan.decisions[0].reason == GateReason::Enabled);
        CHECK(plan.decisions[1].draft_len == expected_depth(medium));
        CHECK(plan.decisions[1].draft_len == 1);
        CHECK(plan.decisions[1].reason == GateReason::LowConfidence);
        CHECK(plan.decisions[2].draft_len == expected_depth(low));
        CHECK(plan.decisions[2].draft_len == 0);
        CHECK(plan.decisions[2].reason == GateReason::LowConfidence);

        // Margin contributes independently to the logit, and high-vs-low conf/margin pairs rank monotonically.
        std::array<float, kDsparkMaxDraftLen> zero_conf{};
        std::array<float, kDsparkMaxDraftLen> zero_margin{};
        zero_conf.fill(0.0f);
        zero_margin.fill(0.0f);
        std::array<float, kDsparkMaxDraftLen> margin_only{};
        margin_only.fill(5.0f);
        const DsparkDraftSignal by_margin = make_signal(1, 5, true, true, zero_conf, margin_only);
        const DsparkDraftSignal by_margin_peer = make_signal(2, 5, true, true, zero_conf, margin_only);
        const DsparkDraftSignal by_conf = make_signal(1, 5, true, true, margin_only, zero_margin);
        const DsparkDraftSignal by_conf_peer = make_signal(2, 5, true, true, margin_only, zero_margin);
        const DsparkBatchPlan m_plan = gate.plan_batch(std::array<DsparkDraftSignal, 2>{by_margin, by_margin_peer}, 2);
        const DsparkBatchPlan c_plan = gate.plan_batch(std::array<DsparkDraftSignal, 2>{by_conf, by_conf_peer}, 2);
        CHECK(m_plan.decisions[0].draft_len == expected_depth(by_margin));
        CHECK(c_plan.decisions[0].draft_len == expected_depth(by_conf));

        // Greedy accept_scale = 1.0 vs stochastic sampled_accept_scale = 0.93 prune at different depths.
        DsparkGatingConfig scale_cfg;
        scale_cfg.modeled_base_ms = 0.05f;
        scale_cfg.modeled_row_ms = 1.0f;
        scale_cfg.decode_buckets = {1, 48};
        scale_cfg.dinkelbach_conf_weight = 0.75f;
        scale_cfg.dinkelbach_margin_weight = 0.55f;
        scale_cfg.dinkelbach_bias = -0.93f;
        DsparkAdaptiveGate scale_gate(scale_cfg);
        const DsparkDraftSignal greedy_sig = uniform_signal(0, 4.0f, 4.0f, true);
        const DsparkDraftSignal greedy_peer = uniform_signal(1, 4.0f, 4.0f, true);
        const DsparkDraftSignal stoch_sig = uniform_signal(0, 4.0f, 4.0f, false);
        const DsparkDraftSignal stoch_peer = uniform_signal(1, 4.0f, 4.0f, false);
        const std::array<DsparkDraftSignal, 2> greedy_signals{greedy_sig, greedy_peer};
        const std::array<DsparkDraftSignal, 2> stoch_signals{stoch_sig, stoch_peer};
        const DsparkBatchPlan greedy_plan = scale_gate.plan_batch(greedy_signals, 2);
        const DsparkBatchPlan stoch_plan = scale_gate.plan_batch(stoch_signals, 2);
        const double scale_threshold = scale_gate.lambda_star() * static_cast<double>(scale_cfg.modeled_row_ms);
        auto expected_scaled = [&](const DsparkDraftSignal& sig, double accept_scale) {
            std::int32_t depth = 0;
            for (std::int32_t d = 1; d <= sig.max_available_drafts; ++d) {
                if (survival_at(scale_cfg, sig, accept_scale, d) > scale_threshold) {
                    depth = d;
                }
            }
            return depth;
        };
        CHECK(greedy_plan.decisions[0].draft_len == expected_scaled(greedy_sig, 1.0));
        CHECK(greedy_plan.decisions[1].draft_len == expected_scaled(greedy_peer, 1.0));
        CHECK(stoch_plan.decisions[0].draft_len == expected_scaled(stoch_sig, 0.93));
        CHECK(stoch_plan.decisions[1].draft_len == expected_scaled(stoch_peer, 0.93));
        CHECK(greedy_plan.decisions[0].draft_len == 3);
        CHECK(greedy_plan.decisions[1].draft_len == 3);
        CHECK(stoch_plan.decisions[0].draft_len == 0);
        CHECK(stoch_plan.decisions[1].draft_len == 0);
        CHECK(greedy_plan.decisions[0].draft_len > stoch_plan.decisions[0].draft_len);

        // Depth depends only on confidences/margins and session ids, not on any token value.
        const DsparkDraftSignal same_a = uniform_signal(4, 4.0f, 4.0f, true);
        const DsparkDraftSignal same_b = uniform_signal(9, 4.0f, 4.0f, true);
        const std::array<DsparkDraftSignal, 2> same_signals{same_a, same_b};
        const DsparkBatchPlan same_plan = scale_gate.plan_batch(same_signals, 2);
        CHECK(same_plan.decisions[0].draft_len == 3);
        CHECK(same_plan.decisions[0].draft_len == same_plan.decisions[1].draft_len);
    }

    TEST_CASE("host_dspark_gating: deterministic modeled-time lambda EWMA, floor and C1 pre-burst restore") {
        DsparkGatingConfig cfg;
        cfg.modeled_base_ms = 10.0f;
        cfg.modeled_row_ms = 1.0f;
        cfg.lambda_ewma_alpha = 0.5f;
        cfg.decode_buckets = {1, 2, 4, 8};
        DsparkAdaptiveGate a(cfg);
        DsparkAdaptiveGate b(cfg);
        const double floor = 1.0 / 11.0;
        CHECK(a.lambda_star() == floor);
        CHECK(b.lambda_star() == floor);

        const DsparkDraftSignal high = uniform_signal(0, 5.0f, 5.0f, true);
        std::vector<std::int32_t> accepted_seq{2, 1, 3, 1, 2};
        for (const std::int32_t acc : accepted_seq) {
            const DsparkBatchPlan pa = a.plan_batch(std::span<const DsparkDraftSignal>{&high, 1u}, 1);
            const DsparkBatchPlan pb = b.plan_batch(std::span<const DsparkDraftSignal>{&high, 1u}, 1);
            CHECK(pa.total_live_rows == pb.total_live_rows);
            const std::array<std::int32_t, 1> acc_arr{acc};
            const double before = a.lambda_star();
            const double rate = static_cast<double>(acc) /
                                (static_cast<double>(cfg.modeled_base_ms) +
                                 static_cast<double>(pa.total_live_rows) * static_cast<double>(cfg.modeled_row_ms));
            const double expected = std::max(floor, (1.0 - 0.5) * before + 0.5 * rate);
            a.observe_step(pa, acc_arr, 1);
            b.observe_step(pb, acc_arr, 1);
            CHECK(a.lambda_star() == expected);
            CHECK(a.lambda_star() == b.lambda_star());
            CHECK(a.batch_telemetry().lambda_star == b.batch_telemetry().lambda_star);
        }

        // Alpha 1.0: rate below the plain-decode floor clamps to the floor; rate above it snaps to the rate.
        DsparkGatingConfig snap_cfg;
        snap_cfg.modeled_base_ms = 10.0f;
        snap_cfg.modeled_row_ms = 1.0f;
        snap_cfg.lambda_ewma_alpha = 1.0f;
        snap_cfg.decode_buckets = {1, 2, 4, 8};
        DsparkAdaptiveGate snap(snap_cfg);
        std::array<float, kDsparkMaxDraftLen> zero_conf{};
        std::array<float, kDsparkMaxDraftLen> zero_margin{};
        zero_conf.fill(0.0f);
        zero_margin.fill(0.0f);
        const DsparkDraftSignal one_draft = make_signal(0, kDsparkMaxDraftLen, true, true, zero_conf, zero_margin);
        const DsparkBatchPlan p_low = snap.plan_batch(std::span<const DsparkDraftSignal>{&one_draft, 1u}, 1);
        REQUIRE(p_low.total_live_rows == 2);
        CHECK(p_low.decisions[0].draft_len == 1);
        const std::array<std::int32_t, 1> one{1};
        snap.observe_step(p_low, one, 1);
        CHECK(snap.lambda_star() == 1.0 / 11.0);
        const DsparkBatchPlan p_hi = snap.plan_batch(std::span<const DsparkDraftSignal>{&one_draft, 1u}, 1);
        REQUIRE(p_hi.total_live_rows == 2);
        const std::array<std::int32_t, 1> two{2};
        snap.observe_step(p_hi, two, 1);
        CHECK(snap.lambda_star() == 2.0 / 12.0);

        // C1 pre-burst save/restore: 1 -> >1 saves; >1 -> >1 keeps; >1 -> 1 restores the saved scalar.
        DsparkGatingConfig c1_cfg;
        c1_cfg.modeled_base_ms = 10.0f;
        c1_cfg.modeled_row_ms = 1.0f;
        c1_cfg.lambda_ewma_alpha = 1.0f;
        c1_cfg.decode_buckets = {1, 2, 4, 8, 16, 24, 32, 48};
        DsparkAdaptiveGate c1(c1_cfg);
        const DsparkDraftSignal high2 = uniform_signal(0, 5.0f, 5.0f, true);
        const DsparkBatchPlan c1_plan = c1.plan_batch(std::span<const DsparkDraftSignal>{&high2, 1u}, 1);
        const std::array<std::int32_t, 1> c1_acc{2};
        c1.observe_step(c1_plan, c1_acc, 1);
        const double c1_lambda = c1.lambda_star();
        REQUIRE(c1_lambda == 2.0 / (10.0 + static_cast<double>(c1_plan.total_live_rows)));

        const std::array<DsparkDraftSignal, 4> four_lanes{
            uniform_signal(0, 5.0f, 5.0f, true),
            uniform_signal(1, 5.0f, 5.0f, true),
            uniform_signal(2, 5.0f, 5.0f, true),
            uniform_signal(3, 5.0f, 5.0f, true),
        };
        const DsparkBatchPlan burst_plan = c1.plan_batch(four_lanes, 4);
        CHECK(c1.lambda_star() == c1_lambda);
        const std::array<std::int32_t, 4> burst_acc{1, 1, 1, 1};
        c1.observe_step(burst_plan, burst_acc, 4);
        const double burst_lambda = c1.lambda_star();
        REQUIRE(burst_lambda != c1_lambda);

        const DsparkBatchPlan burst_plan2 = c1.plan_batch(four_lanes, 4);
        CHECK(c1.lambda_star() == burst_lambda);
        const std::array<std::int32_t, 4> burst_acc2{1, 1, 1, 1};
        c1.observe_step(burst_plan2, burst_acc2, 4);
        CHECK(c1.lambda_star() == burst_lambda);

        const DsparkBatchPlan restore_plan = c1.plan_batch(std::span<const DsparkDraftSignal>{&high2, 1u}, 1);
        CHECK(c1.lambda_star() == c1_lambda);
        const std::array<std::int32_t, 1> restore_acc{3};
        const double rate_restored =
            static_cast<double>(restore_acc[0]) /
            (static_cast<double>(c1_cfg.modeled_base_ms) +
             static_cast<double>(restore_plan.total_live_rows) * static_cast<double>(c1_cfg.modeled_row_ms));
        c1.observe_step(restore_plan, restore_acc, 1);
        CHECK(c1.lambda_star() == std::max(1.0 / 11.0, rate_restored));
    }

    TEST_CASE("host_dspark_gating: heterogeneous batch merge and adjacent-bucket snapping") {
        DsparkGatingConfig cfg;
        cfg.modeled_base_ms = 10.0f;
        cfg.modeled_row_ms = 1.0f;
        cfg.dinkelbach_conf_weight = 1.0f;
        cfg.dinkelbach_margin_weight = 0.0f;
        cfg.dinkelbach_bias = 0.0f;
        cfg.decode_buckets = {1, 2, 4, 8, 16, 24, 32, 48};
        DsparkAdaptiveGate gate(cfg);

        // Lane 0: all high. Lane 1: high first draft then low logits followed by high ones, so S_2..S_5 are small
        // (~0.12) and are the last four entries of the merge order. Snapping from 12 rows (bucket 16) to 8 rows
        // (bucket 8) drops them and raises the modeled throughput rate.
        std::array<float, kDsparkMaxDraftLen> lane1_conf{};
        lane1_conf.fill(5.0f);
        lane1_conf[1] = -2.0f;
        std::array<float, kDsparkMaxDraftLen> zero_margin{};
        zero_margin.fill(0.0f);
        const std::array<DsparkDraftSignal, 2> mixed{
            make_signal(0, 5, true, true, {{5.0f, 5.0f, 5.0f, 5.0f, 5.0f}}, zero_margin),
            make_signal(1, 5, true, true, lane1_conf, zero_margin),
        };
        const DsparkBatchPlan snapped = gate.plan_batch(mixed, 2);
        REQUIRE(snapped.decisions.size() == 2u);
        CHECK(snapped.decisions[0].draft_len == 5);
        CHECK(snapped.decisions[0].reason == GateReason::Enabled);
        CHECK(snapped.decisions[1].draft_len == 1);
        CHECK(snapped.decisions[1].reason == GateReason::BucketCap);
        CHECK(snapped.total_live_rows == 8);
        CHECK(snapped.target_bucket_rows == 8);

        // Independent rate comparison: bucket 8 (7.92 expected committed over 18 ms) beats bucket 16 (8.39 / 26 ms).
        const double s_lane0 = survival_at(cfg, mixed[0], 1.0, 5);
        const double s_lane1_first = survival_at(cfg, mixed[1], 1.0, 1);
        const double s_lane1_rest = survival_at(cfg, mixed[1], 1.0, 5) - survival_at(cfg, mixed[1], 1.0, 1);
        const double e_hi = 2.0 + s_lane0 + s_lane1_first + s_lane1_rest;
        const double e_lo = 2.0 + s_lane0 + s_lane1_first;
        const double rate_hi = e_hi / (10.0 + 16.0);
        const double rate_lo = e_lo / (10.0 + 8.0);
        REQUIRE(rate_lo > rate_hi);

        // All-high lanes: dropping 4 high-S rows loses too much expected commit, so bucket 16 stays.
        const std::array<DsparkDraftSignal, 2> all_high{
            uniform_signal(0, 5.0f, 0.0f, true),
            uniform_signal(1, 5.0f, 0.0f, true),
        };
        const DsparkBatchPlan kept = gate.plan_batch(all_high, 2);
        CHECK(kept.decisions[0].draft_len == 5);
        CHECK(kept.decisions[1].draft_len == 5);
        CHECK(kept.decisions[0].reason == GateReason::Enabled);
        CHECK(kept.decisions[1].reason == GateReason::Enabled);
        CHECK(kept.total_live_rows == 12);
        CHECK(kept.target_bucket_rows == 16);

        // Bucket cap: max(decode_buckets) = 4 limits the batch to 4 live rows across 2 lanes.
        DsparkGatingConfig cap_cfg = cfg;
        cap_cfg.decode_buckets = {1, 2, 4};
        DsparkAdaptiveGate cap_gate(cap_cfg);
        const DsparkBatchPlan capped = cap_gate.plan_batch(all_high, 2);
        CHECK(capped.total_live_rows == 4);
        CHECK(capped.target_bucket_rows == 4);
        CHECK(capped.decisions[0].draft_len == 1);
        CHECK(capped.decisions[1].draft_len == 1);
        CHECK(capped.decisions[0].reason == GateReason::BucketCap);
        CHECK(capped.decisions[1].reason == GateReason::BucketCap);
    }

    TEST_CASE("host_dspark_gating: fixed_draft_len ablation override and fixed zero") {
        DsparkGatingConfig cfg;
        cfg.modeled_base_ms = 10.0f;
        cfg.modeled_row_ms = 1.0f;
        cfg.decode_buckets = {1, 2, 4, 8};
        cfg.fixed_draft_len = 2;
        DsparkAdaptiveGate gate(cfg);
        const DsparkDraftSignal high = uniform_signal(0, 5.0f, 5.0f, true);
        const DsparkBatchPlan fixed_plan = gate.plan_batch(std::span<const DsparkDraftSignal>{&high, 1u}, 1);
        REQUIRE(fixed_plan.decisions.size() == 1u);
        CHECK(fixed_plan.decisions[0].draft_len == 2);
        CHECK(fixed_plan.decisions[0].reason == GateReason::Enabled);
        CHECK(fixed_plan.total_live_rows == 3);
        CHECK(fixed_plan.target_bucket_rows == 4);

        // Fixed ablation bypasses the Dinkelbach bucket snap: a low-confidence signal keeps the fixed depth even
        // though trimming to bucket 2 would raise the modeled rate for a Dinkelbach-priced lane.
        const DsparkDraftSignal low = uniform_signal(0, -5.0f, -5.0f, true);
        const DsparkBatchPlan low_plan = gate.plan_batch(std::span<const DsparkDraftSignal>{&low, 1u}, 1);
        REQUIRE(low_plan.decisions.size() == 1u);
        CHECK(low_plan.decisions[0].draft_len == 2);
        CHECK(low_plan.decisions[0].reason == GateReason::Enabled);
        CHECK(low_plan.total_live_rows == 3);
        CHECK(low_plan.target_bucket_rows == 4);

        DsparkGatingConfig free_cfg = cfg;
        free_cfg.fixed_draft_len.reset();
        DsparkAdaptiveGate free_gate(free_cfg);
        const DsparkBatchPlan free_plan = free_gate.plan_batch(std::span<const DsparkDraftSignal>{&high, 1u}, 1);
        CHECK(free_plan.decisions[0].draft_len == 5);

        DsparkGatingConfig zero_cfg = cfg;
        zero_cfg.fixed_draft_len = 0;
        DsparkAdaptiveGate zero_gate(zero_cfg);
        const DsparkBatchPlan zero_plan = zero_gate.plan_batch(std::span<const DsparkDraftSignal>{&high, 1u}, 1);
        REQUIRE(zero_plan.decisions.size() == 1u);
        CHECK(zero_plan.decisions[0].draft_len == 0);
        CHECK(zero_plan.decisions[0].reason == GateReason::LowConfidence);
        CHECK(zero_plan.total_live_rows == 1);
        CHECK(zero_plan.target_bucket_rows == 1);

        // Fixed override still caps at each lane's max_available_drafts.
        const DsparkDraftSignal three_available = uniform_signal(0, 5.0f, 5.0f, true, 3);
        DsparkGatingConfig cap_cfg = cfg;
        cap_cfg.fixed_draft_len = 5;
        DsparkAdaptiveGate cap_gate(cap_cfg);
        const DsparkBatchPlan cap_plan =
            cap_gate.plan_batch(std::span<const DsparkDraftSignal>{&three_available, 1u}, 1);
        CHECK(cap_plan.decisions[0].draft_len == 3);
    }

    TEST_CASE("host_dspark_gating: config/concurrency gates, per-lane reasons and telemetry") {
        DsparkGatingConfig off_cfg;
        off_cfg.mode = DsparkMode::Off;
        DsparkAdaptiveGate off_gate(off_cfg);
        const DsparkDraftSignal high = uniform_signal(0, 5.0f, 5.0f, true);
        const DsparkBatchPlan off_plan = off_gate.plan_batch(std::span<const DsparkDraftSignal>{&high, 1u}, 1);
        REQUIRE(off_plan.decisions.size() == 1u);
        CHECK(off_plan.block_skip_all);
        CHECK(off_plan.decisions[0].draft_len == 0);
        CHECK(off_plan.decisions[0].reason == GateReason::DisabledByConfig);
        CHECK(off_plan.decisions[0].block_skip);
        CHECK(off_plan.decisions[0].invalidate_ring);
        CHECK(off_plan.total_live_rows == 1);
        CHECK(off_plan.target_bucket_rows == 1);
        const std::array<std::int32_t, 1> one{1};
        off_gate.observe_step(off_plan, one, 1);
        CHECK(off_gate.batch_telemetry().session == -1);
        CHECK(off_gate.batch_telemetry().gate_reason == GateReason::DisabledByConfig);
        CHECK(off_gate.batch_telemetry().block_skipped);

        DsparkGatingConfig conc_cfg;
        conc_cfg.draft_max_lanes = 2;
        DsparkAdaptiveGate conc_gate(conc_cfg);
        const std::array<DsparkDraftSignal, 3> three{
            uniform_signal(0, 5.0f, 5.0f, true),
            uniform_signal(1, 5.0f, 5.0f, true),
            uniform_signal(2, 5.0f, 5.0f, true),
        };
        const DsparkBatchPlan allowed = conc_gate.plan_batch(std::span<const DsparkDraftSignal>{three.data(), 2u}, 2);
        CHECK_FALSE(allowed.block_skip_all);
        CHECK(allowed.decisions[0].draft_len > 0);
        const DsparkBatchPlan gated = conc_gate.plan_batch(three, 3);
        CHECK(gated.block_skip_all);
        for (const DsparkGateDecision& d : gated.decisions) {
            CHECK(d.draft_len == 0);
            CHECK(d.reason == GateReason::ConcurrencyAboveBreakEven);
            CHECK(d.block_skip);
            CHECK(d.invalidate_ring);
        }
        CHECK(gated.total_live_rows == 3);
        const std::array<std::int32_t, 3> gated_acc{1, 1, 1};
        conc_gate.observe_step(gated, gated_acc, 3);
        const std::span<const DsparkStepTelemetry> gated_tel = conc_gate.last_step_telemetry();
        REQUIRE(gated_tel.size() == 3u);
        for (const DsparkStepTelemetry& t : gated_tel) {
            CHECK(t.draft_len == 0);
            CHECK(t.accepted_drafts == 0);
            CHECK(t.accepted_tokens == 1);
            CHECK(t.gate_reason == GateReason::ConcurrencyAboveBreakEven);
            CHECK(t.block_skipped);
        }
        CHECK(conc_gate.batch_telemetry().session == -1);
        CHECK(conc_gate.batch_telemetry().gate_reason == GateReason::ConcurrencyAboveBreakEven);
        CHECK(conc_gate.batch_telemetry().block_skipped);
        CHECK(conc_gate.batch_telemetry().active_decoders == 3);
        CHECK(conc_gate.batch_telemetry().accepted_tokens == 3);

        // Per-lane non-skipping reasons.
        const DsparkDraftSignal unprimed =
            make_signal(0, 5, false, true, {{5.0f, 5.0f, 5.0f, 5.0f, 5.0f}}, {{5.0f, 5.0f, 5.0f, 5.0f, 5.0f}});
        const DsparkDraftSignal grammar_empty =
            make_signal(1, 0, true, true, {{5.0f, 5.0f, 5.0f, 5.0f, 5.0f}}, {{5.0f, 5.0f, 5.0f, 5.0f, 5.0f}}, true);
        const DsparkDraftSignal zero_avail =
            make_signal(2, 0, true, true, {{5.0f, 5.0f, 5.0f, 5.0f, 5.0f}}, {{5.0f, 5.0f, 5.0f, 5.0f, 5.0f}}, false);
        const DsparkDraftSignal low = uniform_signal(3, -5.0f, -5.0f, true);
        DsparkAdaptiveGate mix_gate(DsparkGatingConfig{});
        const std::array<DsparkDraftSignal, 4> mix{unprimed, grammar_empty, zero_avail, low};
        const DsparkBatchPlan mix_plan = mix_gate.plan_batch(mix, 4);
        REQUIRE(mix_plan.decisions.size() == 4u);
        CHECK(mix_plan.decisions[0].reason == GateReason::RingUnprimed);
        CHECK(mix_plan.decisions[1].reason == GateReason::GrammarTrimmed);
        CHECK(mix_plan.decisions[2].reason == GateReason::LowConfidence);
        CHECK(mix_plan.decisions[3].reason == GateReason::LowConfidence);
        for (const DsparkGateDecision& d : mix_plan.decisions) {
            CHECK(d.draft_len == 0);
            CHECK_FALSE(d.block_skip);
            CHECK_FALSE(d.invalidate_ring);
        }

        // Telemetry per-lane and batch summary, including first non-enabled batch reason.
        DsparkGatingConfig t_cfg;
        t_cfg.decode_buckets = {1, 2, 4, 8, 16, 24, 32, 48};
        DsparkAdaptiveGate t_gate(t_cfg);
        const std::array<DsparkDraftSignal, 2> t_signals{
            uniform_signal(2, 5.0f, 5.0f, true),
            uniform_signal(5, -5.0f, -5.0f, true),
        };
        const DsparkBatchPlan t_plan = t_gate.plan_batch(t_signals, 2);
        const std::array<std::int32_t, 2> t_acc{3, 1};
        t_gate.observe_step(t_plan, t_acc, 2);
        const std::span<const DsparkStepTelemetry> per = t_gate.last_step_telemetry();
        REQUIRE(per.size() == 2u);
        CHECK(per[0].session == 2);
        CHECK(per[0].draft_len == t_plan.decisions[0].draft_len);
        CHECK(per[0].accepted_drafts == 2);
        CHECK(per[0].accepted_tokens == 3);
        CHECK(per[0].active_decoders == 2);
        CHECK(per[0].gate_reason == t_plan.decisions[0].reason);
        CHECK(per[0].block_skipped == t_plan.decisions[0].block_skip);
        CHECK(per[0].lambda_star == t_gate.lambda_star());
        CHECK(per[1].session == 5);
        CHECK(per[1].accepted_drafts == 0);
        CHECK(per[1].gate_reason == GateReason::LowConfidence);

        const DsparkStepTelemetry batch = t_gate.batch_telemetry();
        CHECK(batch.session == -1);
        CHECK(batch.draft_len == t_plan.decisions[0].draft_len + t_plan.decisions[1].draft_len);
        CHECK(batch.accepted_drafts == 2);
        CHECK(batch.accepted_tokens == 4);
        CHECK(batch.active_decoders == 2);
        CHECK(batch.gate_reason == GateReason::LowConfidence);
        CHECK_FALSE(batch.block_skipped);
        CHECK(batch.lambda_star == t_gate.lambda_star());

        CHECK_THROWS_AS(t_gate.observe_step(t_plan, std::array<std::int32_t, 1>{1}, 2), std::invalid_argument);
        const std::array<DsparkDraftSignal, 2> dup{
            uniform_signal(3, 1.0f, 1.0f, true),
            uniform_signal(3, 1.0f, 1.0f, true),
        };
        CHECK_THROWS_AS((void)t_gate.plan_batch(dup, 2), std::invalid_argument);
        t_gate.reset_session(2);
    }

    TEST_CASE("host_dspark_gating: scheduler hook packs ragged Verify Windows and complete_step accepts partial rows") {
        MultiSessionSchedulerConfig scfg;
        scfg.max_sessions = 4;
        scfg.max_context_per_session = 4096;
        MultiSessionScheduler sched(scfg);
        REQUIRE(sched.admit(1, 100, 100).has_value());
        REQUIRE(sched.admit(2, 100, 100).has_value());
        CHECK(sched.active_decoder_count() == 2);

        DsparkGatingConfig gcfg;
        gcfg.fixed_draft_len = 2;
        gcfg.decode_buckets = {1, 2, 4, 8};
        DsparkAdaptiveGate gate(gcfg);
        const std::array<DsparkDraftSignal, 2> signals{
            uniform_signal(0, 5.0f, 5.0f, true),
            uniform_signal(1, 5.0f, 5.0f, true),
        };
        const DsparkBatchPlan plan = gate.plan_batch(signals, sched.active_decoder_count());
        CHECK(plan.decisions[0].draft_len == 2);
        CHECK(plan.decisions[1].draft_len == 2);
        sched.set_ragged_draft_hook(gate.make_scheduler_hook());

        const amiom::engine::ScheduledStep step = sched.next_step();
        REQUIRE_FALSE(step.is_chunk);
        REQUIRE(step.decode_rows.size() == 2u);
        CHECK(step.decode_rows[0].session == 0);
        CHECK(step.decode_rows[0].rows == 3);
        CHECK(step.decode_rows[1].session == 1);
        CHECK(step.decode_rows[1].rows == 3);
        CHECK(step.live_rows == 6);
        CHECK(step.bucket_rows == 8);

        const std::array<std::int32_t, 2> accepted{2, 1};
        sched.complete_step(step, accepted);
        CHECK(sched.session_bounds(0).kv_len == 102);
        CHECK(sched.session_bounds(1).kv_len == 101);

        // Unknown sessions in the last plan default to draft_len = 0 in the hook lookup.
        const DsparkBatchPlan only0 = gate.plan_batch(std::span<const DsparkDraftSignal>{&signals[0], 1u}, 2);
        CHECK(only0.decisions.size() == 1u);
        const amiom::engine::ScheduledStep next = sched.next_step();
        REQUIRE_FALSE(next.is_chunk);
        REQUIRE(next.decode_rows.size() == 2u);
        std::int32_t rows_by_session[2]{0, 0};
        for (const auto& row : next.decode_rows) {
            rows_by_session[row.session] = row.rows;
        }
        CHECK(rows_by_session[0] == 3);
        CHECK(rows_by_session[1] == 1);

        CHECK(sched.is_ready_decoder(0));
        CHECK(sched.is_ready_decoder(1));
        CHECK_FALSE(sched.is_ready_decoder(9));
        CHECK_FALSE(sched.next_step_is_chunk());

        // A prefilling Session alternates with ready decoders: chunk next after the window turn above.
        const auto pref_opt = sched.admit(3, 16, 0);
        REQUIRE(pref_opt.has_value());
        if (!(pref_opt)) {
            std::abort();
        }
        const std::int32_t pref = *pref_opt;
        CHECK_FALSE(sched.is_ready_decoder(pref));
        CHECK(sched.next_step_is_chunk());
        sched.set_waiting(pref, true);
        CHECK_FALSE(sched.next_step_is_chunk());
        sched.set_waiting(pref, false);
        CHECK(sched.next_step_is_chunk());
        const amiom::engine::ScheduledStep chunk_step = sched.next_step();
        REQUIRE(chunk_step.is_chunk);
        CHECK(chunk_step.chunk_session == pref);
        CHECK(chunk_step.chunk_rows == 16);
    }
}

#ifdef AMIOM_WITH_DEVICE_RUNNER

#include <nlohmann/json.hpp>

#include "amiom/bf16.hpp"
#include "amiom/chat/format.hpp"
#include "amiom/chat/output_constraint.hpp"
#include "amiom/device.hpp"
#include "amiom/engine/device_prompt_cache.hpp"
#include "amiom/engine/dspark_runner.hpp"
#include "amiom/engine/prefill_coalescer.hpp"
#include "amiom/engram/streamer.hpp"
#include "amiom/grammar/grammar.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/graph_runner.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/model/kv_io.hpp"
#include "amiom/prompt_cache/compact_codec.hpp"
#include "amiom/prompt_cache/retention.hpp"
#include "amiom/prompt_cache/store.hpp"
#include "support/synthetic_40l_fixture.hpp"
#include "support/synthetic_dspark_device.hpp"
#include "support/synthetic_dspark_fixture.hpp"

namespace {

using amiom::dense::Sampling;
using amiom::engine::DevicePromptCache;
using amiom::engine::DevicePromptCacheConfig;
using amiom::engine::DsparkEngineRunner;
using amiom::engine::DsparkRunnerStepResult;
using amiom::engine::DsparkSessionConfig;
using amiom::engine::DsparkSessionStepOutput;
using amiom::engine::MultiSessionRunner;
using amiom::engine::PrefillCoalescer;
using amiom::grammar::Grammar;
using amiom::grammar::Matcher;
using amiom::grammar::Token;
using amiom::grammar::Vocabulary;
using amiom::model::Backbone;
using amiom::model::BackboneStepBuffers;
using amiom::model::BackboneStepConfig;
using amiom::model::BackboneWeights;
using amiom::model::BaselineColdExpertConfig;
using amiom::model::BaselineColdExpertHook;
using amiom::model::DsparkConfig;
using amiom::model::DsparkDraftConfig;
using amiom::model::DsparkDrafter;
using amiom::model::DsparkKvMode;
using amiom::model::DsparkRingConfig;
using amiom::model::DsparkRingPool;
using amiom::model::DsparkRingScratch;
using amiom::model::DsparkWeights;
using amiom::model::GraphBucketConfig;
using amiom::model::GraphRunner;
using amiom::model::KvCache;
using amiom::model::KvCacheConfig;
using amiom::model::KvIo;
using amiom::model::KvMode;
using amiom::test::models::make_det_bf16_tensor;
using amiom::test::models::make_dspark_bf16_dense;
using amiom::test::models::make_dspark_bf16_tensor;
using amiom::test::models::make_dspark_const_f32;
using amiom::test::models::make_dspark_f32_tensor;
using amiom::test::models::make_dspark_mxfp4_tensor;
using amiom::test::models::make_synthetic_40l_args;
using amiom::test::models::make_synthetic_40l_tp_weights;
using amiom::test::models::make_synthetic_dspark_backbone_args;
using amiom::test::models::make_synthetic_dspark_embed;
using amiom::test::models::make_taps;

namespace pc = amiom::prompt_cache;

constexpr int kDeviceMaxSessions = 4;
constexpr int64_t kContext = 256;
constexpr uint32_t kPrefillChunk = 128;

DsparkConfig make_device_dspark_config(int vocab_size = 64) {
    DsparkConfig cfg;
    cfg.num_stages = 3;
    cfg.block_size = 5;
    cfg.noise_token_id = 1;
    cfg.markov_rank = 64;
    cfg.expert_count = 4;
    cfg.expert_used_count = 3;
    cfg.dim = 512;
    cfg.n_heads = 8;
    cfg.head_dim = 512;
    cfg.q_lora_rank = 128;
    cfg.o_groups = 2;
    cfg.o_lora_rank = 128;
    cfg.rope_head_dim = 64;
    cfg.moe_inter_dim = 256;
    cfg.window_size = 128;
    cfg.vocab_size = vocab_size;
    cfg.route_scale = 1.5f;
    cfg.rms_norm_eps = 1e-20f;
    cfg.target_layer_ids = {37, 38, 39};
    return cfg;
}

DsparkWeights make_device_dspark_weights(amiom::Device& dev, int vocab_size = 64) {
    const DsparkConfig cfg = make_device_dspark_config(vocab_size);
    const auto D = static_cast<std::size_t>(cfg.dim);
    const auto Q = static_cast<std::size_t>(cfg.q_lora_rank);
    const auto HD = static_cast<std::size_t>(cfg.head_dim);
    const auto H = static_cast<std::size_t>(cfg.n_heads);
    const auto OG = static_cast<std::size_t>(cfg.o_groups);
    const auto OL = static_cast<std::size_t>(cfg.o_lora_rank);
    const auto inter = static_cast<std::size_t>(cfg.moe_inter_dim);
    const auto E = static_cast<std::size_t>(cfg.expert_count);
    const auto V = static_cast<std::size_t>(cfg.vocab_size);
    const auto MR = static_cast<std::size_t>(cfg.markov_rank);
    const auto group_in = (H * HD) / OG;

    DsparkWeights dw;
    dw.config = cfg;
    dw.world_size = 1;
    dw.ranks.resize(1u);
    auto& rw = dw.ranks[0];
    rw.main_proj = make_dspark_bf16_tensor(amiom::Shape{D, 3u * D}, 0.02f, 1u, dev);
    rw.main_norm = make_dspark_const_f32(amiom::Shape{D}, 1.0f, dev);
    rw.output_norm = make_dspark_const_f32(amiom::Shape{D}, 1.0f, dev);
    rw.conf_proj = make_dspark_f32_tensor(amiom::Shape{1u, D + MR}, 0.05f, 2u, dev);
    rw.markov_w1 = make_dspark_bf16_tensor(amiom::Shape{V, MR}, 0.05f, 3u, dev);
    rw.markov_w2_shard = make_dspark_bf16_dense(amiom::Shape{V, MR}, 0.05f, 4u, dev);
    for (std::size_t s = 0u; s < rw.stages.size(); ++s) {
        auto& sw = rw.stages[s];
        const auto base = static_cast<std::uint32_t>(100u + s * 20u);
        sw.attn_norm = make_dspark_const_f32(amiom::Shape{D}, 1.0f, dev);
        sw.q_norm = make_dspark_const_f32(amiom::Shape{Q}, 1.0f, dev);
        sw.kv_norm = make_dspark_const_f32(amiom::Shape{HD}, 1.0f, dev);
        sw.attn_sink = make_dspark_f32_tensor(amiom::Shape{H}, 0.2f, base + 1u, dev);
        sw.ffn_norm = make_dspark_const_f32(amiom::Shape{D}, 1.0f, dev);
        sw.hc_attn_fn = make_dspark_f32_tensor(amiom::Shape{24u, 4u * D}, 0.01f, base + 2u, dev);
        sw.hc_attn_base = make_dspark_f32_tensor(amiom::Shape{24u}, 0.01f, base + 3u, dev);
        sw.hc_attn_scale = make_dspark_f32_tensor(amiom::Shape{3u}, 0.1f, base + 4u, dev);
        sw.hc_ffn_fn = make_dspark_f32_tensor(amiom::Shape{24u, 4u * D}, 0.01f, base + 5u, dev);
        sw.hc_ffn_base = make_dspark_f32_tensor(amiom::Shape{24u}, 0.01f, base + 6u, dev);
        sw.hc_ffn_scale = make_dspark_f32_tensor(amiom::Shape{3u}, 0.1f, base + 7u, dev);
        sw.ffn_gate_weight = make_dspark_f32_tensor(amiom::Shape{E, D}, 0.1f, base + 8u, dev);
        sw.ffn_gate_bias = make_dspark_f32_tensor(amiom::Shape{E}, 0.05f, base + 9u, dev);
        sw.wq_a = make_dspark_bf16_dense(amiom::Shape{Q, D}, 0.04f, base + 10u, dev);
        sw.wq_b = make_dspark_bf16_dense(amiom::Shape{H * HD, Q}, 0.04f, base + 11u, dev);
        sw.wkv = make_dspark_bf16_dense(amiom::Shape{HD, D}, 0.04f, base + 12u, dev);
        sw.wo_a = make_dspark_bf16_dense(amiom::Shape{OG, OL, group_in}, 0.04f, base + 13u, dev);
        sw.wo_b = make_dspark_bf16_dense(amiom::Shape{D, OG * OL}, 0.04f, base + 14u, dev);
        sw.shared_w1 = make_dspark_bf16_dense(amiom::Shape{inter, D}, 0.04f, base + 15u, dev);
        sw.shared_w3 = make_dspark_bf16_dense(amiom::Shape{inter, D}, 0.04f, base + 16u, dev);
        sw.shared_w2 = make_dspark_bf16_dense(amiom::Shape{D, inter}, 0.04f, base + 17u, dev);
    }
    dw.experts.num_stages = cfg.num_stages;
    dw.experts.num_experts = cfg.expert_count;
    dw.experts.world_size = 1;
    dw.experts.stage_formats.resize(3u);
    dw.experts.pools.resize(1u);
    dw.experts.pools[0].resize(3u);
    const std::size_t w1_slice = inter * (D / 32u) * 17u;
    const std::size_t w2_slice = D * (inter / 32u) * 17u;
    for (std::size_t s = 0u; s < 3u; ++s) {
        dw.experts.stage_formats[s] = amiom::model::LayerExpertFormat{
            .matrix_dtypes = {amiom::DataType::MXFP4, amiom::DataType::MXFP4, amiom::DataType::MXFP4},
            .matrix_slice_bytes = {w1_slice, w1_slice, w2_slice},
        };
        auto& pool = dw.experts.pools[0][s];
        pool.expert_ids = {0, 1, 2, 3};
        pool.w1 = make_dspark_mxfp4_tensor(amiom::Shape{E, inter, D}, 20u + static_cast<std::uint32_t>(s), dev);
        pool.w3 = make_dspark_mxfp4_tensor(amiom::Shape{E, inter, D}, 30u + static_cast<std::uint32_t>(s), dev);
        pool.w2 = make_dspark_mxfp4_tensor(amiom::Shape{E, D, inter}, 40u + static_cast<std::uint32_t>(s), dev);
    }
    return dw;
}

MultiSessionSchedulerConfig make_device_scheduler_config(const std::vector<std::int32_t>& decode_buckets) {
    MultiSessionSchedulerConfig cfg;
    cfg.max_sessions = kDeviceMaxSessions;
    cfg.max_context_per_session = kContext;
    cfg.prefill_chunk_tokens = kPrefillChunk;
    cfg.max_prefill_chunk_tokens = kPrefillChunk;
    cfg.decode_buckets = decode_buckets;
    cfg.prefill_buckets = {64, 128};
    return cfg;
}

DsparkGatingConfig device_gating_config() {
    DsparkGatingConfig cfg;
    // Make survival deterministic near 1 regardless of the synthetic drafter's raw confidence output.
    cfg.dinkelbach_conf_weight = 0.0f;
    cfg.dinkelbach_margin_weight = 0.0f;
    cfg.dinkelbach_bias = 10.0f;
    return cfg;
}

struct DeviceRig {
    amiom::Device& dev;
    std::vector<std::int32_t> decode_buckets;
    amiom::models::deepseek::ModelArgs args;
    BackboneWeights bw;
    DsparkConfig dcfg;
    DsparkWeights dspark;
    Backbone backbone;
    BaselineColdExpertHook cold;
    KvCache kv;
    GraphRunner graph;
    MultiSessionScheduler sched;
    MultiSessionRunner runner;
    DsparkRingScratch scratch;
    DsparkRingPool rings;
    DsparkDrafter drafter;
    BackboneStepBuffers drafter_bufs;

    explicit DeviceRig(amiom::Device& device, std::vector<std::int32_t> buckets = {1, 2, 4, 8, 16, 24, 32, 48}) :
        dev(device),
        decode_buckets(std::move(buckets)),
        args([] {
            auto a = make_synthetic_40l_args();
            a.vocab_size = 64;
            return a;
        }()),
        bw([&] {
            amiom::Device* const one[] = {&dev};
            return make_synthetic_40l_tp_weights(std::span<amiom::Device* const>{one, 1u}, args);
        }()),
        dcfg(make_device_dspark_config()),
        dspark(make_device_dspark_weights(dev)),
        backbone(bw, 512),
        cold(nullptr, bw.expert_slots, args, &dev, BaselineColdExpertConfig{.staging_slots = 1, .max_rows = 128}),
        kv(args,
           {&dev},
           KvCacheConfig{
               .world_size = 1,
               .max_sessions = kDeviceMaxSessions,
               .context_length = kContext,
               .chunk_tokens = static_cast<int>(kPrefillChunk),
               .mode = KvMode::CompactFp4Fp8,
           }),
        graph(
            backbone,
            kv,
            GraphBucketConfig{
                .decode_buckets = decode_buckets,
                .prefill_buckets = {64, 128},
                .enable_graphs = true,
                .poison_pad_rows = true,
                .max_decode_logit_rows = static_cast<std::size_t>(decode_buckets.back()),
                .max_prefill_logit_rows = 1,
            }),
        sched(make_device_scheduler_config(decode_buckets)),
        runner(sched, graph, kv),
        scratch(DsparkRingScratch::allocate({&dev}, 128u, dcfg, DsparkKvMode::Bf16Debug)),
        rings(
            dcfg,
            {&dev},
            DsparkRingConfig{
                .world_size = 1,
                .max_sessions = kDeviceMaxSessions,
                .window_size = dcfg.window_size,
                .block_size = dcfg.block_size,
                .mode = DsparkKvMode::Bf16Debug,
            }),
        drafter(
            dspark, bw.embed, backbone, {&dev}, DsparkDraftConfig{.batch_buckets = {1, 2, 4}, .enable_graphs = false}),
        drafter_bufs(
            BackboneStepBuffers::allocate(
                bw,
                kv.layer_table(),
                BackboneStepConfig{20u, 20u, 16u, 65536u, 4ULL << 20, amiom::ops::P2pTransport::Auto})) {}
};

std::vector<std::int32_t> make_prompt(std::size_t n, std::int32_t seed) {
    std::vector<std::int32_t> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = static_cast<std::int32_t>((i * 11 + static_cast<std::size_t>(seed) * 7 + 3) % 64u);
    }
    return out;
}

amiom::Tensor make_tail_taps(amiom::Device& dev, std::size_t dim, const std::vector<std::int32_t>& prompt) {
    const std::size_t n = std::min<std::size_t>(128u, prompt.size());
    const std::vector<std::int32_t> tail(prompt.end() - static_cast<std::ptrdiff_t>(n), prompt.end());
    return make_taps(dev, dim, static_cast<std::int64_t>(prompt.size() - n), std::span<const std::int32_t>{tail});
}

void prime_ring(
    DsparkEngineRunner& runner, DeviceRig& rig, std::int32_t session, const std::vector<std::int32_t>& prompt) {
    const amiom::Tensor taps = make_tail_taps(rig.dev, static_cast<std::size_t>(rig.dcfg.dim), prompt);
    runner.on_prompt_prefill_complete(session, std::span<const std::int32_t>{prompt}, taps);
}

void run_until_prompt_done(DeviceRig& rig, DsparkEngineRunner& runner, std::int32_t session, std::int64_t prompt_len) {
    while (rig.sched.session_bounds(session).kv_len < prompt_len) {
        (void)runner.run_next_step();
    }
}

std::int32_t admit_attach_prefill(
    DeviceRig& rig, DsparkEngineRunner& runner, std::uint64_t request_id, const DsparkSessionConfig& scfg, bool prime) {
    const auto s_opt = rig.sched.admit(request_id, static_cast<std::int64_t>(scfg.prompt_tokens.size()), 0);
    REQUIRE(s_opt.has_value());
    if (!(s_opt)) {
        std::abort();
    }
    const std::int32_t s = *s_opt;
    runner.attach_session(s, scfg);
    run_until_prompt_done(rig, runner, s, static_cast<std::int64_t>(scfg.prompt_tokens.size()));
    if (prime) {
        prime_ring(runner, rig, s, scfg.prompt_tokens);
    }
    return s;
}

std::vector<std::int32_t> run_single_session(
    DeviceRig& rig,
    const DsparkGatingConfig& gating,
    const DsparkSessionConfig& scfg,
    bool prime_after_prefill,
    bool* saw_draft_window = nullptr) {
    DsparkEngineRunner runner(
        gating,
        rig.sched,
        rig.runner,
        rig.cold,
        rig.dspark,
        rig.rings,
        rig.scratch,
        rig.drafter,
        rig.drafter_bufs,
        rig.dev);
    const auto s_opt = rig.sched.admit(1, static_cast<std::int64_t>(scfg.prompt_tokens.size()), 0);
    REQUIRE(s_opt.has_value());
    if (!(s_opt)) {
        std::abort();
    }
    const std::int32_t s = *s_opt;
    runner.attach_session(s, scfg);
    std::vector<std::int32_t> emitted;
    bool primed = false;
    bool stop_seen = false;
    while (static_cast<std::int32_t>(emitted.size()) < scfg.max_new_tokens && !stop_seen) {
        const DsparkRunnerStepResult res = runner.run_next_step();
        if (!res.step.is_chunk && saw_draft_window != nullptr) {
            for (const auto& row : res.step.decode_rows) {
                if (row.rows > 1) {
                    *saw_draft_window = true;
                }
            }
        }
        for (const DsparkSessionStepOutput& out : res.sessions) {
            emitted.insert(emitted.end(), out.emitted_tokens.begin(), out.emitted_tokens.end());
            stop_seen = stop_seen || out.stop_hit;
        }
        if (!primed && res.step.is_chunk && res.step.chunk_session == s &&
            res.step.chunk_first + res.step.chunk_rows == static_cast<std::int64_t>(scfg.prompt_tokens.size())) {
            if (prime_after_prefill) {
                prime_ring(runner, rig, s, scfg.prompt_tokens);
            }
            primed = true;
        }
    }
    runner.release_session(s);
    return emitted;
}

std::int32_t row_count_for(const DsparkRunnerStepResult& res, std::int32_t session) {
    for (const auto& row : res.step.decode_rows) {
        if (row.session == session) {
            return row.rows;
        }
    }
    return -1;
}

const DsparkSessionStepOutput* output_for(const DsparkRunnerStepResult& res, std::int32_t session) {
    for (const DsparkSessionStepOutput& out : res.sessions) {
        if (out.session == session) {
            return &out;
        }
    }
    return nullptr;
}

std::string dsml_text() {
    return std::string(
        "\xEF\xBD\x9C"
        "DSML"
        "\xEF\xBD\x9C");
}

std::vector<Token> make_dsml_tokens() {
    std::vector<Token> tokens;
    tokens.push_back({"<EOS>", true});
    tokens.push_back({dsml_text(), true});
    for (const char* fused :
         {" calls",
          ">\n",
          "</",
          " invoke name=\"",
          " parameter name=\"",
          "\" string=\"",
          "true",
          "\n\n",
          " parameter>\n",
          " invoke>\n",
          "ok"}) {
        tokens.push_back({fused, false});
    }
    const std::string singles = "Hi.<>\"fx@";
    for (const char c : singles) {
        tokens.push_back({std::string(1, c), false});
    }
    for (int c = 0x21; c <= 0x7E && tokens.size() < 64; ++c) {
        const char ch = static_cast<char>(c);
        if (singles.find(ch) != std::string::npos) {
            continue;
        }
        tokens.push_back({std::string(1, ch), false});
    }
    if (tokens.size() != 64) {
        throw std::logic_error("DSML vocabulary is not 64 tokens");
    }
    return tokens;
}

pc::Key device_gating_ns() {
    return pc::namespace_key({.files = {{"adaptive-gating", "01"}}, .host_form = "host", .block_tokens = 512});
}

void check_same_tokens(const std::vector<std::int32_t>& on, const std::vector<std::int32_t>& off, const char* label) {
    INFO("label=", label, " on size=", on.size(), " off size=", off.size());
    REQUIRE(on.size() == off.size());
    for (std::size_t i = 0; i < on.size(); ++i) {
        INFO("label=", label, " i=", i, " on=", on[i], " off=", off[i]);
        CHECK(on[i] == off[i]);
    }
}

struct EngramDeviceRig {
    amiom::Device& dev;
    std::vector<std::int32_t> decode_buckets;
    amiom::test::models::Synthetic40lEngram engram_fx;
    amiom::engram::EngramStreamer streamer;
    DsparkConfig dcfg;
    DsparkWeights dspark;
    Backbone backbone;
    BaselineColdExpertHook cold;
    KvCache kv;
    GraphRunner graph;
    MultiSessionScheduler sched;
    MultiSessionRunner runner;
    DsparkRingScratch scratch;
    DsparkRingPool rings;
    DsparkDrafter drafter;
    BackboneStepBuffers drafter_bufs;

    explicit EngramDeviceRig(amiom::Device& device, std::vector<std::int32_t> buckets = {4, 8}) :
        dev(device),
        decode_buckets(std::move(buckets)),
        engram_fx(amiom::test::models::make_synthetic_40l_engram(dev)),
        streamer(
            *engram_fx.gguf,
            *engram_fx.policy,
            {&dev},
            amiom::engram::EngramStreamConfig{
                .row_cache_bytes = 1ULL << 20,
                .use_o_direct = false,
                .max_rows = 256,
            }),
        dcfg(make_device_dspark_config(engram_fx.weights.args.vocab_size)),
        dspark(make_device_dspark_weights(dev, engram_fx.weights.args.vocab_size)),
        backbone(engram_fx.weights, 512),
        cold(
            nullptr,
            engram_fx.weights.expert_slots,
            engram_fx.weights.args,
            &dev,
            BaselineColdExpertConfig{.staging_slots = 1, .max_rows = 128}),
        kv(engram_fx.weights.args,
           {&dev},
           KvCacheConfig{
               .world_size = 1,
               .max_sessions = kDeviceMaxSessions,
               .context_length = kContext,
               .chunk_tokens = static_cast<int>(kPrefillChunk),
               .mode = KvMode::CompactFp4Fp8,
           }),
        graph(
            backbone,
            kv,
            GraphBucketConfig{
                .decode_buckets = decode_buckets,
                .prefill_buckets = {64, 128},
                .enable_graphs = true,
                .poison_pad_rows = true,
                .max_decode_logit_rows = static_cast<std::size_t>(decode_buckets.back()),
                .max_prefill_logit_rows = 1,
            }),
        sched(make_device_scheduler_config(decode_buckets)),
        runner(sched, graph, kv),
        scratch(DsparkRingScratch::allocate({&dev}, 128u, dcfg, DsparkKvMode::Bf16Debug)),
        rings(
            dcfg,
            {&dev},
            DsparkRingConfig{
                .world_size = 1,
                .max_sessions = kDeviceMaxSessions,
                .window_size = dcfg.window_size,
                .block_size = dcfg.block_size,
                .mode = DsparkKvMode::Bf16Debug,
            }),
        drafter(
            dspark,
            engram_fx.weights.embed,
            backbone,
            {&dev},
            DsparkDraftConfig{.batch_buckets = {1, 2, 4}, .enable_graphs = false}),
        drafter_bufs(
            BackboneStepBuffers::allocate(
                engram_fx.weights,
                kv.layer_table(),
                BackboneStepConfig{20u, 20u, 16u, 65536u, 4ULL << 20, amiom::ops::P2pTransport::Auto})) {}
};

amiom::engram::SessionHasherState expected_engram_state_from_history(std::span<const std::int32_t> fed_tokens) {
    amiom::engram::SessionHasherState st{};
    st.next_pos = static_cast<std::int64_t>(fed_tokens.size());
    const std::size_t keep =
        std::min<std::size_t>(fed_tokens.size(), static_cast<std::size_t>(amiom::engram::kHistory));
    st.tail_len = static_cast<std::uint8_t>(keep);
    for (std::size_t i = 0; i < keep; ++i) {
        st.tail[i] = fed_tokens[fed_tokens.size() - keep + i];
    }
    return st;
}

void check_same_engram_state(
    const amiom::engram::SessionHasherState& actual,
    const amiom::engram::SessionHasherState& expected,
    std::string_view label) {
    INFO("label=", label);
    CHECK(actual.next_pos == expected.next_pos);
    CHECK(actual.tail_len == expected.tail_len);
    const std::size_t n = std::min<std::size_t>(actual.tail_len, expected.tail_len);
    for (std::size_t i = 0; i < n; ++i) {
        INFO("label=", label, " tail[", i, "]");
        CHECK(actual.tail[i] == expected.tail[i]);
    }
}

}  // namespace

TEST_SUITE("device") {
    // First HIP init extracts ~61 MiB of ROCm COMGR fatbins into $TMPDIR (test-writes charges it to the first case);
    // the cases themselves write no test files.
    TEST_CASE("device_dspark_gating: ragged Verify Windows, mixed depths and zero per-step device allocation") {
        using namespace amiom::test::models;
        amiom::Device dev(0);
        configure_synthetic_hipblaslt_library_path();
        DeviceRig rig(dev);
        DsparkGatingConfig gating = device_gating_config();
        gating.fixed_draft_len = 2;
        DsparkEngineRunner runner(
            gating,
            rig.sched,
            rig.runner,
            rig.cold,
            rig.dspark,
            rig.rings,
            rig.scratch,
            rig.drafter,
            rig.drafter_bufs,
            rig.dev);

        DsparkSessionConfig cfg0;
        cfg0.prompt_tokens = make_prompt(16, 1);
        cfg0.sampling = Sampling{.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 1, .min_p = 0.0f};
        cfg0.max_new_tokens = 128;
        DsparkSessionConfig cfg1;
        cfg1.prompt_tokens = make_prompt(16, 2);
        cfg1.sampling = cfg0.sampling;
        cfg1.max_new_tokens = 128;

        const std::int32_t s0 = admit_attach_prefill(rig, runner, 1, cfg0, true);
        const std::int32_t s1 = admit_attach_prefill(rig, runner, 2, cfg1, false);
        REQUIRE(rig.sched.active_decoder_count() == 2);

        // Session 1's ring is unprimed: the first decode step packs a 3-row and a 1-row Verify Window.
        const std::int64_t s0_before = rig.sched.session_bounds(s0).kv_len;
        const std::int64_t s1_before = rig.sched.session_bounds(s1).kv_len;
        DsparkRunnerStepResult mixed = runner.run_next_step();
        REQUIRE_FALSE(mixed.step.is_chunk);
        REQUIRE(mixed.step.decode_rows.size() == 2u);
        CHECK(row_count_for(mixed, s0) == 3);
        CHECK(row_count_for(mixed, s1) == 1);
        const DsparkSessionStepOutput* out0 = output_for(mixed, s0);
        const DsparkSessionStepOutput* out1 = output_for(mixed, s1);
        REQUIRE(out0 != nullptr);
        REQUIRE(out1 != nullptr);
        CHECK(out0->draft_len == 2);
        CHECK(out0->telemetry.gate_reason == GateReason::Enabled);
        CHECK_FALSE(out0->block_skipped);
        CHECK(out1->draft_len == 0);
        CHECK(out1->telemetry.gate_reason == GateReason::RingUnprimed);
        CHECK_FALSE(out1->block_skipped);
        CHECK(out0->accepted_tokens >= 1);
        CHECK(out1->accepted_tokens >= 1);
        CHECK(rig.sched.session_bounds(s0).kv_len == s0_before + out0->accepted_tokens);
        CHECK(rig.sched.session_bounds(s1).kv_len == s1_before + out1->accepted_tokens);
        CHECK(rig.rings.cursor(s0).committed_pos == rig.sched.session_bounds(s0).kv_len);
        CHECK(rig.rings.cursor(s1).committed_pos == rig.sched.session_bounds(s1).kv_len);

        // After the plain decode refilled session 1's ring, both lanes draft 2 rows.
        for (int warm = 0; warm < 4; ++warm) {
            const DsparkRunnerStepResult res = runner.run_next_step();
            REQUIRE_FALSE(res.step.is_chunk);
            REQUIRE(res.step.decode_rows.size() == 2u);
            CHECK(row_count_for(res, s0) == 3);
            CHECK(row_count_for(res, s1) == 3);
            for (const DsparkSessionStepOutput& out : res.sessions) {
                CHECK(out.telemetry.gate_reason == GateReason::Enabled);
            }
        }
        const std::size_t alloc_after_warmup = dev.allocated_bytes();
        for (int iter = 0; iter < 3; ++iter) {
            const std::int64_t kv0 = rig.sched.session_bounds(s0).kv_len;
            const std::int64_t kv1 = rig.sched.session_bounds(s1).kv_len;
            const DsparkRunnerStepResult res = runner.run_next_step();
            CHECK(dev.allocated_bytes() == alloc_after_warmup);
            REQUIRE_FALSE(res.step.is_chunk);
            REQUIRE(res.step.decode_rows.size() == 2u);
            CHECK(row_count_for(res, s0) == 3);
            CHECK(row_count_for(res, s1) == 3);
            const DsparkSessionStepOutput* o0 = output_for(res, s0);
            const DsparkSessionStepOutput* o1 = output_for(res, s1);
            REQUIRE(o0 != nullptr);
            REQUIRE(o1 != nullptr);
            CHECK(rig.sched.session_bounds(s0).kv_len == kv0 + o0->accepted_tokens);
            CHECK(rig.sched.session_bounds(s1).kv_len == kv1 + o1->accepted_tokens);
            CHECK(rig.rings.cursor(s0).committed_pos == rig.sched.session_bounds(s0).kv_len);
            CHECK(rig.rings.cursor(s1).committed_pos == rig.sched.session_bounds(s1).kv_len);
        }
        CHECK(rig.graph.stats().decode_graph_replays > 0u);
    }

    TEST_CASE("device_dspark_gating: concurrency break-even block_skip invalidates and refills rings") {
        using namespace amiom::test::models;
        amiom::Device dev(0);
        configure_synthetic_hipblaslt_library_path();
        DeviceRig rig(dev);
        DsparkGatingConfig gating = device_gating_config();
        gating.draft_max_lanes = 2;
        gating.fixed_draft_len = 2;
        DsparkEngineRunner runner(
            gating,
            rig.sched,
            rig.runner,
            rig.cold,
            rig.dspark,
            rig.rings,
            rig.scratch,
            rig.drafter,
            rig.drafter_bufs,
            rig.dev);

        DsparkSessionConfig base;
        base.sampling = Sampling{.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 1, .min_p = 0.0f};
        base.max_new_tokens = 128;
        std::vector<DsparkSessionConfig> cfgs(4);
        for (int i = 0; i < 4; ++i) {
            cfgs[static_cast<std::size_t>(i)] = base;
            cfgs[static_cast<std::size_t>(i)].prompt_tokens = make_prompt(16, 10 + i);
        }

        const std::int32_t s0 = admit_attach_prefill(rig, runner, 1, cfgs[0], true);
        const std::int32_t s1 = admit_attach_prefill(rig, runner, 2, cfgs[1], true);
        REQUIRE(rig.sched.active_decoder_count() == 2);

        // <= draft_max_lanes: drafting and ring updates are enabled.
        const std::uint64_t inv_before_enabled = runner.drafter_invocations();
        const DsparkRunnerStepResult enabled = runner.run_next_step();
        REQUIRE_FALSE(enabled.step.is_chunk);
        REQUIRE(enabled.step.decode_rows.size() == 2u);
        CHECK(row_count_for(enabled, s0) == 3);
        CHECK(row_count_for(enabled, s1) == 3);
        CHECK(runner.drafter_invocations() == inv_before_enabled + 1u);
        for (const DsparkSessionStepOutput& out : enabled.sessions) {
            CHECK(out.draft_len == 2);
            CHECK(out.telemetry.gate_reason == GateReason::Enabled);
            CHECK_FALSE(out.block_skipped);
        }
        CHECK(rig.rings.cursor(s0).valid_len > 0);
        CHECK(rig.rings.cursor(s1).valid_len > 0);

        const std::int32_t s2 = admit_attach_prefill(rig, runner, 3, cfgs[2], true);
        const std::int32_t s3 = admit_attach_prefill(rig, runner, 4, cfgs[3], true);
        REQUIRE(rig.sched.active_decoder_count() == 4);

        // > draft_max_lanes: every lane is block-skipped, no drafter call, every ring invalidated.
        const std::uint64_t inv_while_gated = runner.drafter_invocations();
        for (int rep = 0; rep < 2; ++rep) {
            const DsparkRunnerStepResult gated = runner.run_next_step();
            REQUIRE_FALSE(gated.step.is_chunk);
            REQUIRE(gated.step.decode_rows.size() == 4u);
            for (const auto& row : gated.step.decode_rows) {
                CHECK(row.rows == 1);
            }
            for (const DsparkSessionStepOutput& out : gated.sessions) {
                CHECK(out.draft_len == 0);
                CHECK(out.block_skipped);
                CHECK(out.telemetry.gate_reason == GateReason::ConcurrencyAboveBreakEven);
                CHECK(out.accepted_tokens >= 1);
            }
            CHECK(gated.batch_telemetry.gate_reason == GateReason::ConcurrencyAboveBreakEven);
            CHECK(gated.batch_telemetry.block_skipped);
            CHECK(runner.drafter_invocations() == inv_while_gated);
            for (const std::int32_t s : {s0, s1, s2, s3}) {
                CHECK(rig.rings.cursor(s).valid_len == 0);
            }
        }

        // Back to <= draft_max_lanes: RingUnprimed plain decode refills the rings, then drafting resumes.
        runner.release_session(s2);
        runner.release_session(s3);
        REQUIRE(rig.sched.active_decoder_count() == 2);
        const std::uint64_t inv_resume = runner.drafter_invocations();
        const DsparkRunnerStepResult refill = runner.run_next_step();
        REQUIRE_FALSE(refill.step.is_chunk);
        REQUIRE(refill.step.decode_rows.size() == 2u);
        CHECK(row_count_for(refill, s0) == 1);
        CHECK(row_count_for(refill, s1) == 1);
        CHECK(runner.drafter_invocations() == inv_resume);
        for (const DsparkSessionStepOutput& out : refill.sessions) {
            CHECK(out.draft_len == 0);
            CHECK_FALSE(out.block_skipped);
            CHECK(out.telemetry.gate_reason == GateReason::RingUnprimed);
        }
        CHECK(refill.batch_telemetry.gate_reason == GateReason::RingUnprimed);
        CHECK(rig.rings.cursor(s0).valid_len > 0);
        CHECK(rig.rings.cursor(s1).valid_len > 0);

        const std::int32_t v0 = rig.rings.cursor(s0).valid_len;
        const std::int32_t v1 = rig.rings.cursor(s1).valid_len;
        const DsparkRunnerStepResult resumed = runner.run_next_step();
        REQUIRE_FALSE(resumed.step.is_chunk);
        REQUIRE(resumed.step.decode_rows.size() == 2u);
        CHECK(row_count_for(resumed, s0) == 3);
        CHECK(row_count_for(resumed, s1) == 3);
        CHECK(runner.drafter_invocations() == inv_resume + 1u);
        for (const DsparkSessionStepOutput& out : resumed.sessions) {
            CHECK(out.draft_len == 2);
            CHECK(out.telemetry.gate_reason == GateReason::Enabled);
            CHECK_FALSE(out.block_skipped);
        }
        CHECK(rig.rings.cursor(s0).valid_len > v0);
        CHECK(rig.rings.cursor(s1).valid_len > v1);
        CHECK(rig.rings.cursor(s0).committed_pos == rig.sched.session_bounds(s0).kv_len);
        CHECK(rig.rings.cursor(s1).committed_pos == rig.sched.session_bounds(s1).kv_len);
    }

    TEST_CASE(
        "device_dspark_gating: scheduler integration skips waiting lanes, prefill turns, and clears hook on destroy") {
        using namespace amiom::test::models;
        amiom::Device dev(0);
        configure_synthetic_hipblaslt_library_path();
        DeviceRig rig(dev);
        DsparkGatingConfig gating = device_gating_config();
        gating.fixed_draft_len = 2;
        const Sampling greedy{.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 1, .min_p = 0.0f};
        DsparkSessionConfig base;
        base.sampling = greedy;
        base.max_new_tokens = 64;

        {
            DsparkEngineRunner runner(
                gating,
                rig.sched,
                rig.runner,
                rig.cold,
                rig.dspark,
                rig.rings,
                rig.scratch,
                rig.drafter,
                rig.drafter_bufs,
                rig.dev);

            DsparkSessionConfig cfg0 = base;
            cfg0.prompt_tokens = make_prompt(16, 31);
            const std::int32_t s0 = admit_attach_prefill(rig, runner, 1, cfg0, true);

            // Attach a new prefilling Session beside the primed decode-ready Session.
            DsparkSessionConfig cfg1 = base;
            cfg1.prompt_tokens = make_prompt(16, 32);
            const auto s1_opt = rig.sched.admit(2, 16, 0);
            REQUIRE(s1_opt.has_value());
            if (!(s1_opt)) {
                std::abort();
            }
            const std::int32_t s1 = *s1_opt;
            runner.attach_session(s1, cfg1);

            // Last chooser turn was s0's prefill chunk: the next step is a window decode for s0.
            const std::uint64_t inv_before_window = runner.drafter_invocations();
            const DsparkRunnerStepResult window = runner.run_next_step();
            REQUIRE_FALSE(window.step.is_chunk);
            REQUIRE(window.step.decode_rows.size() == 1u);
            CHECK(window.step.decode_rows[0].session == s0);
            CHECK(window.step.decode_rows[0].rows == 3);
            CHECK(runner.drafter_invocations() == inv_before_window + 1u);

            // The next turn is s1's chunk: no drafter call and no decode output for s0.
            const std::int64_t s0_before_chunk = rig.sched.session_bounds(s0).kv_len;
            const std::uint64_t inv_before_chunk = runner.drafter_invocations();
            const DsparkRunnerStepResult chunk = runner.run_next_step();
            REQUIRE(chunk.step.is_chunk);
            CHECK(chunk.step.chunk_session == s1);
            CHECK(chunk.step.chunk_rows == 16);
            CHECK(runner.drafter_invocations() == inv_before_chunk);
            REQUIRE(chunk.sessions.size() == 1u);
            CHECK(chunk.sessions[0].session == s1);
            CHECK(rig.sched.session_bounds(s0).kv_len == s0_before_chunk);
            prime_ring(runner, rig, s1, cfg1.prompt_tokens);
            REQUIRE(rig.sched.active_decoder_count() == 2);

            // A waiting decode-ready Session is excluded from drafts, decisions, and telemetry.
            rig.sched.set_waiting(s1, true);
            const std::int64_t s1_before_wait = rig.sched.session_bounds(s1).kv_len;
            const std::uint64_t inv_before_wait = runner.drafter_invocations();
            const DsparkRunnerStepResult active = runner.run_next_step();
            REQUIRE_FALSE(active.step.is_chunk);
            REQUIRE(active.step.decode_rows.size() == 1u);
            CHECK(active.step.decode_rows[0].session == s0);
            REQUIRE(active.sessions.size() == 1u);
            CHECK(active.sessions[0].session == s0);
            CHECK(output_for(active, s1) == nullptr);
            CHECK(rig.sched.session_bounds(s1).kv_len == s1_before_wait);
            CHECK(runner.drafter_invocations() == inv_before_wait + 1u);
            const std::span<const amiom::engine::DsparkStepTelemetry> waited_tel = runner.gate().last_step_telemetry();
            REQUIRE(waited_tel.size() == 1u);
            CHECK(waited_tel[0].session == s0);
            CHECK(active.batch_telemetry.active_decoders == 1);

            rig.sched.set_waiting(s1, false);
            const DsparkRunnerStepResult both = runner.run_next_step();
            REQUIRE_FALSE(both.step.is_chunk);
            REQUIRE(both.step.decode_rows.size() == 2u);
            CHECK(both.sessions.size() == 2u);
        }

        // Scheduler outlives the runner: the hook is cleared while the gate still exists, so next_step is safe.
        const amiom::engine::ScheduledStep after_destroy = rig.sched.next_step();
        REQUIRE_FALSE(after_destroy.is_chunk);
        REQUIRE(after_destroy.decode_rows.size() == 2u);
        for (const amiom::engine::ScheduledDecodeRow& row : after_destroy.decode_rows) {
            CHECK(row.rows == 1);
        }
        CHECK(after_destroy.live_rows == 2);
    }

    TEST_CASE(
        "device_dspark_gating: exact token parity vs Off across greedy, stochastic, DSML and Prompt Cache restore") {
        using namespace amiom::test::models;
        amiom::Device dev(0);
        configure_synthetic_hipblaslt_library_path();
        // Pin both DSpark-on and Off to the same Graph decode bucket: BF16 Graph bucket tiling differs at ~1e-4
        // between bucket sizes, while exact verify parity is defined per row at identical target logits.
        DeviceRig rig(dev, {4});
        DsparkGatingConfig on_gating = device_gating_config();
        on_gating.fixed_draft_len = 2;
        DsparkGatingConfig off_gating = on_gating;
        off_gating.mode = DsparkMode::Off;

        const Sampling greedy{.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 1, .min_p = 0.0f};
        const Sampling stochastic{
            .temperature = 1.1f,
            .top_p = 0.9f,
            .top_k = 20,
            .seed = 987654321ULL,
            .min_p = 0.05f,
        };

        // Greedy and seeded stochastic parity.
        for (const Sampling& sampling : {greedy, stochastic}) {
            DsparkSessionConfig sc;
            sc.prompt_tokens = make_prompt(16, 3);
            sc.sampling = sampling;
            sc.max_new_tokens = 6;
            bool saw_draft_window = false;
            const std::vector<std::int32_t> on = run_single_session(rig, on_gating, sc, true, &saw_draft_window);
            const std::vector<std::int32_t> off = run_single_session(rig, off_gating, sc, false);
            CHECK(on.size() == 6u);
            check_same_tokens(on, off, sampling.temperature == 0.0f ? "greedy" : "stochastic");
            CHECK(saw_draft_window);
        }

        // Odd prompt >64 tokens in one prefill chunk: the trailing even carry feeds the first odd decode row.
        {
            DsparkSessionConfig sc;
            sc.prompt_tokens = make_prompt(127, 9);
            sc.sampling = greedy;
            sc.max_new_tokens = 4;
            const std::vector<std::int32_t> on = run_single_session(rig, on_gating, sc, true);
            const std::vector<std::int32_t> off = run_single_session(rig, off_gating, sc, false);
            CHECK(on.size() == 4u);
            check_same_tokens(on, off, "odd_prompt_127");
        }

        // Active DSML/GBNF Output Constraint session parity.
        {
            const std::vector<Token> tokens = make_dsml_tokens();
            const Vocabulary vocab(tokens, {0});
            amiom::chat::OutputConstraint constraint;
            constraint.calls = amiom::chat::OutputConstraint::Calls::optional;
            constraint.tools.push_back(
                amiom::chat::ConstraintTool{
                    "f",
                    amiom::chat::ordered_json::parse(R"({"type":"object","properties":{"x":{"type":"string"}}})")});
            const Grammar grammar = amiom::grammar::compile(amiom::chat::output_grammar(constraint), vocab);
            DsparkSessionConfig sc;
            sc.prompt_tokens = make_prompt(8, 5);
            sc.sampling = greedy;
            sc.max_new_tokens = 8;
            sc.vocabulary = vocab;
            sc.grammar = grammar;
            const std::vector<std::int32_t> on = run_single_session(rig, on_gating, sc, true);
            const std::vector<std::int32_t> off = run_single_session(rig, off_gating, sc, false);
            CHECK_FALSE(on.empty());
            check_same_tokens(on, off, "dsml");
        }

        // Prompt Cache tap capture and restore, primed through on_prompt_cache_restored.
        {
            pc::Store store(
                device_gating_ns(),
                pc::Config{.host_bytes = 32ull << 20, .block_tokens = 512, .sweeper = false},
                std::make_unique<pc::GdsfRetentionPolicy>(pc::GdsfConfig{.base = {.min_tokens = 0}}));
            PrefillCoalescer coal;
            KvIo io(rig.kv, {&dev});
            DevicePromptCacheConfig cache_cfg;
            cache_cfg.smart.strict_exactness = false;
            DevicePromptCache dpc(store, io, coal, cache_cfg);

            DsparkEngineRunner runner(
                on_gating,
                rig.sched,
                rig.runner,
                rig.cold,
                rig.dspark,
                rig.rings,
                rig.scratch,
                rig.drafter,
                rig.drafter_bufs,
                rig.dev,
                &dpc);
            const std::vector<std::int32_t> prompt = make_prompt(128, 7);
            std::vector<std::int32_t> prompt2 = prompt;
            prompt2.push_back(17);

            DsparkSessionConfig sc0;
            sc0.prompt_tokens = prompt;
            sc0.sampling = greedy;
            sc0.max_new_tokens = 8;
            const auto s0_opt = rig.sched.admit(1, static_cast<std::int64_t>(prompt.size()), 0);
            REQUIRE(s0_opt.has_value());
            if (!(s0_opt)) {
                std::abort();
            }
            const std::int32_t s0 = *s0_opt;
            runner.attach_session(s0, sc0);
            CHECK(dpc.lookup_and_restore(s0, prompt).restored_tokens == 0);
            run_until_prompt_done(rig, runner, s0, static_cast<std::int64_t>(prompt.size()));
            prime_ring(runner, rig, s0, prompt);
            const amiom::engine::CaptureOutcome cap = dpc.capture_and_commit(s0, prompt);
            REQUIRE(cap.committed);
            REQUIRE_FALSE(cap.points.empty());
            CHECK(cap.points.back() == 128);
            runner.release_session(s0);

            rig.runner.reset_session(1);
            const auto s1_opt = rig.sched.admit(2, static_cast<std::int64_t>(prompt2.size()), 128);
            REQUIRE(s1_opt.has_value());
            if (!(s1_opt)) {
                std::abort();
            }
            const std::int32_t s1 = *s1_opt;
            DsparkSessionConfig sc1;
            sc1.prompt_tokens = prompt2;
            sc1.sampling = greedy;
            sc1.max_new_tokens = 6;
            runner.attach_session(s1, sc1);
            const amiom::engine::RestoreOutcome restored = dpc.lookup_and_restore(s1, prompt2);
            REQUIRE(restored.restored_tokens == 128);
            const amiom::Tensor* slot = dpc.dspark_taps(s1);
            REQUIRE(slot != nullptr);
            runner.on_prompt_cache_restored(s1, restored.restored_tokens, *slot);
            CHECK(rig.rings.cursor(s1).committed_pos == 128);
            CHECK(rig.rings.cursor(s1).valid_len == 128);

            std::vector<std::int32_t> restored_tokens;
            bool stop_seen = false;
            bool checked_after_prefill = false;
            while (static_cast<std::int32_t>(restored_tokens.size()) < sc1.max_new_tokens && !stop_seen) {
                const DsparkRunnerStepResult res = runner.run_next_step();
                if (!checked_after_prefill && res.step.is_chunk) {
                    CHECK(rig.sched.session_bounds(s1).kv_len == 129);
                    CHECK(rig.rings.cursor(s1).committed_pos == 129);
                    CHECK(rig.rings.cursor(s1).valid_len == 128);
                    checked_after_prefill = true;
                }
                for (const DsparkSessionStepOutput& out : res.sessions) {
                    restored_tokens.insert(restored_tokens.end(), out.emitted_tokens.begin(), out.emitted_tokens.end());
                    stop_seen = stop_seen || out.stop_hit;
                }
            }
            CHECK(checked_after_prefill);
            runner.release_session(s1);

            DsparkSessionConfig fresh_sc = sc1;
            const std::vector<std::int32_t> fresh_off = run_single_session(rig, off_gating, fresh_sc, false);
            CHECK(restored_tokens.size() == 6u);
            check_same_tokens(restored_tokens, fresh_off, "prompt_cache");
        }
    }

    TEST_CASE("device_dspark_gating: engram SessionHasherState rollback preserves parity across draft rejections") {
        using namespace amiom::test::models;
        amiom::Device dev(0);
        configure_synthetic_hipblaslt_library_path();
        EngramDeviceRig rig(dev, {4, 8});
        const Sampling greedy{.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 1, .min_p = 0.0f};

        DsparkGatingConfig on_gating = device_gating_config();
        on_gating.decode_buckets = rig.decode_buckets;
        on_gating.fixed_draft_len = 2;
        DsparkGatingConfig off_gating = on_gating;
        off_gating.mode = DsparkMode::Off;

        auto run_single_engram = [&](const DsparkGatingConfig& gating,
                                     const DsparkSessionConfig& scfg,
                                     bool prime_after_prefill,
                                     bool check_zero_alloc,
                                     amiom::engram::SessionHasherState& final_state,
                                     bool* saw_rejection) {
            DsparkEngineRunner runner(
                gating,
                rig.sched,
                rig.runner,
                rig.cold,
                rig.dspark,
                rig.rings,
                rig.scratch,
                rig.drafter,
                rig.drafter_bufs,
                rig.dev,
                nullptr,
                &rig.streamer);
            const auto s_opt = rig.sched.admit(1, static_cast<std::int64_t>(scfg.prompt_tokens.size()), 0);
            REQUIRE(s_opt.has_value());
            if (!(s_opt)) {
                std::abort();
            }
            const std::int32_t s = *s_opt;
            rig.streamer.reset_session(s);
            runner.attach_session(s, scfg);

            std::vector<std::int32_t> emitted;
            bool primed = false;
            bool stop_seen = false;
            int decode_steps = 0;
            std::size_t alloc_after_warmup = 0;
            while (static_cast<std::int32_t>(emitted.size()) < scfg.max_new_tokens && !stop_seen) {
                const DsparkRunnerStepResult res = runner.run_next_step();
                if (!res.step.is_chunk) {
                    ++decode_steps;
                    if (check_zero_alloc) {
                        if (decode_steps == 2) {
                            alloc_after_warmup = dev.allocated_bytes();
                        } else if (decode_steps > 2) {
                            CHECK(dev.allocated_bytes() == alloc_after_warmup);
                        }
                    }
                }
                for (const DsparkSessionStepOutput& out : res.sessions) {
                    if (!res.step.is_chunk && saw_rejection != nullptr && out.draft_len > 0 &&
                        out.accepted_drafts < out.draft_len) {
                        *saw_rejection = true;
                    }
                    emitted.insert(emitted.end(), out.emitted_tokens.begin(), out.emitted_tokens.end());
                    stop_seen = stop_seen || out.stop_hit;
                }
                if (!primed && res.step.is_chunk && res.step.chunk_session == s &&
                    res.step.chunk_first + res.step.chunk_rows ==
                        static_cast<std::int64_t>(scfg.prompt_tokens.size())) {
                    if (prime_after_prefill) {
                        const amiom::Tensor taps =
                            make_tail_taps(rig.dev, static_cast<std::size_t>(rig.dcfg.dim), scfg.prompt_tokens);
                        runner.on_prompt_prefill_complete(s, std::span<const std::int32_t>{scfg.prompt_tokens}, taps);
                    }
                    primed = true;
                }
            }
            if (check_zero_alloc) {
                CHECK(decode_steps > 2);
            }
            final_state = rig.streamer.save_session_state(s);
            runner.release_session(s);
            return emitted;
        };

        // 1. Single-session Embedded vs Off parity, exact SessionHasherState, and zero steady-state allocation growth.
        {
            DsparkSessionConfig sc;
            sc.prompt_tokens = make_prompt(16, 3);
            sc.sampling = greedy;
            sc.max_new_tokens = 12;

            amiom::engram::SessionHasherState on_state{};
            amiom::engram::SessionHasherState off_state{};
            bool saw_rejection = false;
            const std::vector<std::int32_t> on_tokens =
                run_single_engram(on_gating, sc, true, true, on_state, &saw_rejection);
            const std::vector<std::int32_t> off_tokens =
                run_single_engram(off_gating, sc, false, false, off_state, nullptr);

            CHECK(saw_rejection);
            CHECK(on_tokens.size() == 12u);
            check_same_tokens(on_tokens, off_tokens, "engram_single_session");
            check_same_engram_state(on_state, off_state, "engram_single_session");

            std::vector<std::int32_t> fed = sc.prompt_tokens;
            fed.insert(fed.end(), on_tokens.begin(), on_tokens.end() - 1);
            check_same_engram_state(on_state, expected_engram_state_from_history(fed), "engram_single_session_history");
        }

        // 2. Two-lane concurrent decode: verify per-lane token_offset slicing and zero cross-lane contamination.
        {
            DsparkEngineRunner runner(
                on_gating,
                rig.sched,
                rig.runner,
                rig.cold,
                rig.dspark,
                rig.rings,
                rig.scratch,
                rig.drafter,
                rig.drafter_bufs,
                rig.dev,
                nullptr,
                &rig.streamer);

            DsparkSessionConfig sc0;
            sc0.prompt_tokens = make_prompt(16, 11);
            sc0.sampling = greedy;
            sc0.max_new_tokens = 64;

            DsparkSessionConfig sc1;
            sc1.prompt_tokens = make_prompt(16, 17);
            sc1.sampling = greedy;
            sc1.max_new_tokens = 64;

            auto admit_prefill_engram = [&](std::uint64_t req_id,
                                            const DsparkSessionConfig& scfg,
                                            std::vector<std::int32_t>& emitted_out) {
                const auto s_opt = rig.sched.admit(req_id, static_cast<std::int64_t>(scfg.prompt_tokens.size()), 0);
                REQUIRE(s_opt.has_value());
                if (!(s_opt)) {
                    std::abort();
                }
                const std::int32_t s = *s_opt;
                rig.streamer.reset_session(s);
                runner.attach_session(s, scfg);
                while (rig.sched.session_bounds(s).kv_len < static_cast<std::int64_t>(scfg.prompt_tokens.size())) {
                    const DsparkRunnerStepResult res = runner.run_next_step();
                    for (const DsparkSessionStepOutput& out : res.sessions) {
                        if (out.session == s) {
                            emitted_out.insert(emitted_out.end(), out.emitted_tokens.begin(), out.emitted_tokens.end());
                        }
                    }
                }
                const amiom::Tensor taps =
                    make_tail_taps(rig.dev, static_cast<std::size_t>(rig.dcfg.dim), scfg.prompt_tokens);
                runner.on_prompt_prefill_complete(s, std::span<const std::int32_t>{scfg.prompt_tokens}, taps);
                return s;
            };

            std::vector<std::int32_t> emitted0;
            std::vector<std::int32_t> emitted1;
            const std::int32_t s0 = admit_prefill_engram(10, sc0, emitted0);
            rig.sched.set_waiting(s0, true);
            const std::int32_t s1 = admit_prefill_engram(11, sc1, emitted1);
            rig.sched.set_waiting(s0, false);
            REQUIRE(rig.sched.active_decoder_count() == 2);
            REQUIRE(emitted0.size() == 1u);
            REQUIRE(emitted1.size() == 1u);

            bool saw_two_lane_rejection = false;
            for (int step_idx = 0; step_idx < 6; ++step_idx) {
                const DsparkRunnerStepResult res = runner.run_next_step();
                REQUIRE_FALSE(res.step.is_chunk);
                REQUIRE(res.step.decode_rows.size() == 2u);
                for (const DsparkSessionStepOutput& out : res.sessions) {
                    if (out.draft_len > 0 && out.accepted_drafts < out.draft_len) {
                        saw_two_lane_rejection = true;
                    }
                    if (out.session == s0) {
                        emitted0.insert(emitted0.end(), out.emitted_tokens.begin(), out.emitted_tokens.end());
                    } else if (out.session == s1) {
                        emitted1.insert(emitted1.end(), out.emitted_tokens.begin(), out.emitted_tokens.end());
                    }
                }

                std::vector<std::int32_t> fed0 = sc0.prompt_tokens;
                fed0.insert(fed0.end(), emitted0.begin(), emitted0.end() - 1);
                std::vector<std::int32_t> fed1 = sc1.prompt_tokens;
                fed1.insert(fed1.end(), emitted1.begin(), emitted1.end() - 1);
                check_same_engram_state(
                    rig.streamer.save_session_state(s0),
                    expected_engram_state_from_history(fed0),
                    "engram_two_lane_s0");
                check_same_engram_state(
                    rig.streamer.save_session_state(s1),
                    expected_engram_state_from_history(fed1),
                    "engram_two_lane_s1");
            }
            CHECK(saw_two_lane_rejection);
            runner.release_session(s0);
            runner.release_session(s1);
        }
    }
}

#endif
