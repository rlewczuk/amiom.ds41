// SPDX-License-Identifier: Apache-2.0

#include "amiom/engine/dspark_gating.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace amiom::engine {

namespace {

constexpr const char* kPrefix = "DsparkAdaptiveGate: ";

double sigmoid(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }

void validate_config(const DsparkGatingConfig& cfg) {
    if (!std::isfinite(cfg.modeled_base_ms) || cfg.modeled_base_ms <= 0.0f) {
        throw std::invalid_argument(std::string(kPrefix) + "modeled_base_ms must be finite and > 0");
    }
    if (!std::isfinite(cfg.modeled_row_ms) || cfg.modeled_row_ms <= 0.0f) {
        throw std::invalid_argument(std::string(kPrefix) + "modeled_row_ms must be finite and > 0");
    }
    if (!std::isfinite(cfg.dinkelbach_conf_weight) || !std::isfinite(cfg.dinkelbach_margin_weight) ||
        !std::isfinite(cfg.dinkelbach_bias) || !std::isfinite(cfg.sampled_accept_scale)) {
        throw std::invalid_argument(std::string(kPrefix) + "Dinkelbach weights must be finite");
    }
    if (!std::isfinite(cfg.lambda_ewma_alpha) || cfg.lambda_ewma_alpha < 0.0f || cfg.lambda_ewma_alpha > 1.0f) {
        throw std::invalid_argument(std::string(kPrefix) + "lambda_ewma_alpha must be in [0, 1]");
    }
    if (cfg.draft_max_lanes < 1) {
        throw std::invalid_argument(std::string(kPrefix) + "draft_max_lanes must be >= 1");
    }
    if (cfg.fixed_draft_len && (*cfg.fixed_draft_len < 0 || *cfg.fixed_draft_len > kDsparkMaxDraftLen)) {
        throw std::invalid_argument(std::string(kPrefix) + "fixed_draft_len must be in [0, 5]");
    }
    if (cfg.decode_buckets.empty()) {
        throw std::invalid_argument(std::string(kPrefix) + "decode_buckets must be non-empty");
    }
    std::int32_t prev = 0;
    for (std::size_t i = 0; i < cfg.decode_buckets.size(); ++i) {
        const std::int32_t b = cfg.decode_buckets[i];
        if (b <= 0) {
            throw std::invalid_argument(
                std::string(kPrefix) + "decode_buckets[" + std::to_string(i) + "] must be positive");
        }
        if (i > 0 && b <= prev) {
            throw std::invalid_argument(std::string(kPrefix) + "decode_buckets must be strictly ascending");
        }
        prev = b;
    }
}

std::int32_t bucket_at_or_above(std::span<const std::int32_t> buckets, std::int32_t rows) {
    const auto it = std::lower_bound(buckets.begin(), buckets.end(), rows);
    if (it == buckets.end()) {
        throw std::invalid_argument(
            std::string(kPrefix) + "live rows (" + std::to_string(rows) + ") exceed max decode bucket (" +
            std::to_string(buckets.back()) + ")");
    }
    return *it;
}

struct Candidate {
    double survival = 0.0;
    std::int32_t session = -1;
    std::int32_t depth = 0;
    std::size_t signal = 0;
};

double expected_committed_for(
    std::span<const std::vector<double>> survival_by_signal, const std::vector<std::int32_t>& draft_len) {
    double total = 0.0;
    for (std::size_t i = 0; i < draft_len.size(); ++i) {
        total += 1.0;
        for (std::int32_t d = 1; d <= draft_len[i]; ++d) {
            total += survival_by_signal[i][static_cast<std::size_t>(d - 1)];
        }
    }
    return total;
}

}  // namespace

DsparkGatingConfig parse_drafter_option(std::string_view arg, DsparkGatingConfig base) {
    if (arg.empty()) {
        throw std::invalid_argument("parse_drafter_option: argument must be \"off\", \"embedded\", or a file path");
    }
    if (arg == "off") {
        base.mode = DsparkMode::Off;
        base.drafter_path.clear();
    } else if (arg == "embedded") {
        base.mode = DsparkMode::Embedded;
        base.drafter_path.clear();
    } else {
        base.mode = DsparkMode::Standalone;
        base.drafter_path = std::string(arg);
    }
    return base;
}

DsparkAdaptiveGate::DsparkAdaptiveGate(DsparkGatingConfig cfg) : cfg_(std::move(cfg)) {
    validate_config(cfg_);
    floor_ = 1.0 / (static_cast<double>(cfg_.modeled_base_ms) + static_cast<double>(cfg_.modeled_row_ms));
    lambda_ = floor_;
    batch_telemetry_.session = -1;
    batch_telemetry_.lambda_star = lambda_;
    last_plan_.lambda_star = lambda_;
}

DsparkBatchPlan DsparkAdaptiveGate::plan_batch(
    std::span<const DsparkDraftSignal> signals, std::int32_t active_decoders) {
    if (active_decoders < 0) {
        throw std::invalid_argument(std::string(kPrefix) + "active_decoders must be >= 0");
    }
    for (std::size_t i = 0; i < signals.size(); ++i) {
        const DsparkDraftSignal& sig = signals[i];
        if (sig.max_available_drafts < 0 || sig.max_available_drafts > kDsparkMaxDraftLen) {
            throw std::invalid_argument(std::string(kPrefix) + "max_available_drafts must be in [0, 5]");
        }
        for (std::size_t j = i + 1; j < signals.size(); ++j) {
            if (signals[j].session == sig.session) {
                throw std::invalid_argument(
                    std::string(kPrefix) + "duplicate signal session " + std::to_string(sig.session));
            }
        }
    }

    // C1 pre-burst save/restore around multi-session bursts.
    if (active_decoders > 1) {
        if (last_active_decoders_ == 1) {
            pre_burst_lambda_ = lambda_;
        }
        last_active_decoders_ = active_decoders;
    } else if (active_decoders == 1) {
        if (last_active_decoders_ > 1 && pre_burst_lambda_) {
            lambda_ = *pre_burst_lambda_;
            pre_burst_lambda_.reset();
        }
        last_active_decoders_ = 1;
    }

    DsparkBatchPlan plan;
    plan.lambda_star = lambda_;
    plan.decisions.reserve(signals.size());
    if (signals.empty()) {
        last_plan_ = plan;
        return plan;
    }

    const auto max_bucket = static_cast<std::int32_t>(cfg_.decode_buckets.back());
    const auto lane_count = static_cast<std::int32_t>(signals.size());
    GateReason block_reason = GateReason::Enabled;
    if (cfg_.mode == DsparkMode::Off) {
        block_reason = GateReason::DisabledByConfig;
    } else if (active_decoders > cfg_.draft_max_lanes) {
        block_reason = GateReason::ConcurrencyAboveBreakEven;
    }
    if (block_reason != GateReason::Enabled) {
        if (lane_count > max_bucket) {
            throw std::invalid_argument(
                std::string(kPrefix) + "signal count (" + std::to_string(lane_count) + ") exceeds max decode bucket (" +
                std::to_string(max_bucket) + ")");
        }
        for (const DsparkDraftSignal& sig : signals) {
            plan.decisions.push_back(
                DsparkGateDecision{
                    .session = sig.session,
                    .draft_len = 0,
                    .reason = block_reason,
                    .block_skip = true,
                    .invalidate_ring = true,
                });
        }
        plan.total_live_rows = lane_count;
        plan.target_bucket_rows = bucket_at_or_above(cfg_.decode_buckets, lane_count);
        plan.block_skip_all = true;
        last_plan_ = plan;
        return plan;
    }

    const std::size_t n = signals.size();
    std::vector<std::vector<double>> survival_by_signal(n);
    std::vector<GateReason> reasons(n, GateReason::Enabled);
    std::vector<std::int32_t> draft_len(n, 0);
    std::vector<bool> eligible(n, false);

    std::int32_t live_rows = lane_count;
    for (std::size_t i = 0; i < n; ++i) {
        const DsparkDraftSignal& sig = signals[i];
        if (!sig.ring_primed) {
            reasons[i] = GateReason::RingUnprimed;
            continue;
        }
        if (sig.max_available_drafts <= 0) {
            reasons[i] = sig.grammar_trimmed ? GateReason::GrammarTrimmed : GateReason::LowConfidence;
            continue;
        }
        eligible[i] = true;
        const double accept_scale = sig.greedy ? 1.0 : static_cast<double>(cfg_.sampled_accept_scale);
        std::vector<double> survive;
        survive.reserve(static_cast<std::size_t>(sig.max_available_drafts));
        double prefix = 1.0;
        for (std::int32_t j = 0; j < sig.max_available_drafts; ++j) {
            const auto uj = static_cast<std::size_t>(j);
            const double logit =
                static_cast<double>(cfg_.dinkelbach_conf_weight) * static_cast<double>(sig.conf_logits[uj]) +
                static_cast<double>(cfg_.dinkelbach_margin_weight) * static_cast<double>(sig.top2_margins[uj]) +
                static_cast<double>(cfg_.dinkelbach_bias);
            prefix *= accept_scale * sigmoid(logit);
            survive.push_back(prefix);
        }
        survival_by_signal[i] = std::move(survive);
    }

    if (lane_count > max_bucket) {
        throw std::invalid_argument(
            std::string(kPrefix) + "signal count (" + std::to_string(lane_count) + ") exceeds max decode bucket (" +
            std::to_string(max_bucket) + ")");
    }

    std::vector<std::pair<std::size_t, std::int32_t>> merge_order;
    if (cfg_.fixed_draft_len) {
        const std::int32_t fixed = *cfg_.fixed_draft_len;
        std::vector<std::size_t> lane_order(n);
        for (std::size_t i = 0; i < n; ++i) {
            lane_order[i] = i;
        }
        std::sort(lane_order.begin(), lane_order.end(), [&](std::size_t a, std::size_t b) {
            return signals[a].session < signals[b].session;
        });
        for (const std::size_t idx : lane_order) {
            if (!eligible[idx]) {
                continue;
            }
            if (fixed == 0) {
                reasons[idx] = GateReason::LowConfidence;
                continue;
            }
            const std::int32_t want = std::min<std::int32_t>(fixed, signals[idx].max_available_drafts);
            const std::int32_t room = max_bucket - live_rows;
            const std::int32_t take = std::max<std::int32_t>(0, std::min<std::int32_t>(want, room));
            draft_len[idx] = take;
            live_rows += take;
            for (std::int32_t d = 1; d <= take; ++d) {
                merge_order.emplace_back(idx, d);
            }
            reasons[idx] = take < want ? GateReason::BucketCap : GateReason::Enabled;
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (eligible[i] && fixed > 0 && draft_len[i] == 0 && reasons[i] == GateReason::Enabled) {
                reasons[i] = GateReason::BucketCap;
            }
        }
    } else {
        std::vector<Candidate> candidates;
        for (std::size_t i = 0; i < n; ++i) {
            if (!eligible[i]) {
                continue;
            }
            for (std::int32_t d = 1; d <= signals[i].max_available_drafts; ++d) {
                candidates.push_back(
                    Candidate{
                        .survival = survival_by_signal[i][static_cast<std::size_t>(d - 1)],
                        .session = signals[i].session,
                        .depth = d,
                        .signal = i,
                    });
            }
        }
        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            if (a.survival != b.survival) {
                return a.survival > b.survival;
            }
            if (a.session != b.session) {
                return a.session < b.session;
            }
            return a.depth < b.depth;
        });

        const double threshold = lambda_ * static_cast<double>(cfg_.modeled_row_ms);
        std::vector<bool> cap_blocked(n, false);
        for (const Candidate& cand : candidates) {
            const std::size_t idx = cand.signal;
            if (draft_len[idx] >= cand.depth) {
                continue;
            }
            if (draft_len[idx] != cand.depth - 1) {
                continue;
            }
            if (!(cand.survival > threshold)) {
                continue;
            }
            if (live_rows >= max_bucket) {
                cap_blocked[idx] = true;
                continue;
            }
            draft_len[idx] = cand.depth;
            ++live_rows;
            merge_order.emplace_back(idx, cand.depth);
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (!eligible[i]) {
                continue;
            }
            if (cap_blocked[i]) {
                reasons[i] = GateReason::BucketCap;
            } else if (draft_len[i] < signals[i].max_available_drafts) {
                reasons[i] = GateReason::LowConfidence;
            } else {
                reasons[i] = GateReason::Enabled;
            }
        }
    }

    // Adjacent-bucket snap: compare the modeled throughput of the bucket at or above live_rows with the largest
    // bucket below it, trimming accepted draft rows from the end of the merge order when the lower bucket wins.
    // fixed_draft_len ablations bypass the snap and take the bucket at or above live_rows directly.
    const std::int32_t b_hi = bucket_at_or_above(cfg_.decode_buckets, live_rows);
    const auto it_hi = std::lower_bound(cfg_.decode_buckets.begin(), cfg_.decode_buckets.end(), live_rows);
    std::optional<std::int32_t> b_lo;
    if (!cfg_.fixed_draft_len && it_hi != cfg_.decode_buckets.begin()) {
        const std::int32_t candidate = *(it_hi - 1);
        if (candidate >= lane_count) {
            b_lo = candidate;
        }
    }

    std::int32_t target_bucket = b_hi;
    if (b_lo) {
        std::vector<std::int32_t> trimmed_len = draft_len;
        std::vector<std::pair<std::size_t, std::int32_t>> trimmed_order = merge_order;
        std::int32_t trimmed_rows = live_rows;
        double committed_hi = expected_committed_for(survival_by_signal, draft_len);
        double committed_lo = committed_hi;
        while (trimmed_rows > *b_lo && !trimmed_order.empty()) {
            const auto [idx, depth] = trimmed_order.back();
            trimmed_order.pop_back();
            if (trimmed_len[idx] == depth) {
                --trimmed_len[idx];
                --trimmed_rows;
                committed_lo -= survival_by_signal[idx][static_cast<std::size_t>(depth - 1)];
            }
        }
        if (trimmed_rows == *b_lo) {
            const double rate_hi =
                committed_hi / (static_cast<double>(cfg_.modeled_base_ms) +
                                static_cast<double>(b_hi) * static_cast<double>(cfg_.modeled_row_ms));
            const double rate_lo =
                committed_lo / (static_cast<double>(cfg_.modeled_base_ms) +
                                static_cast<double>(*b_lo) * static_cast<double>(cfg_.modeled_row_ms));
            if (rate_lo >= rate_hi) {
                for (std::size_t i = 0; i < n; ++i) {
                    if (trimmed_len[i] < draft_len[i]) {
                        reasons[i] = GateReason::BucketCap;
                    }
                }
                draft_len = std::move(trimmed_len);
                live_rows = trimmed_rows;
                target_bucket = *b_lo;
            }
        }
    }

    for (std::size_t i = 0; i < n; ++i) {
        plan.decisions.push_back(
            DsparkGateDecision{
                .session = signals[i].session,
                .draft_len = draft_len[i],
                .reason = reasons[i],
                .block_skip = false,
                .invalidate_ring = false,
            });
    }
    plan.total_live_rows = live_rows;
    plan.target_bucket_rows = target_bucket;
    plan.block_skip_all = false;
    plan.lambda_star = lambda_;
    last_plan_ = plan;
    return plan;
}

DraftLengthFn DsparkAdaptiveGate::make_scheduler_hook() {
    return [this](std::int32_t session, std::int32_t /*active_decoders*/) -> std::int32_t {
        for (const DsparkGateDecision& decision : last_plan_.decisions) {
            if (decision.session == session) {
                return decision.draft_len;
            }
        }
        return 0;
    };
}

void DsparkAdaptiveGate::observe_step(
    const DsparkBatchPlan& plan, std::span<const std::int32_t> accepted_tokens_per_lane, std::int32_t active_decoders) {
    if (accepted_tokens_per_lane.size() != plan.decisions.size()) {
        throw std::invalid_argument(
            std::string(kPrefix) + "observe_step accepted_tokens_per_lane size (" +
            std::to_string(accepted_tokens_per_lane.size()) + ") != decisions size (" +
            std::to_string(plan.decisions.size()) + ")");
    }
    double accepted_sum = 0.0;
    for (const std::int32_t accepted : accepted_tokens_per_lane) {
        if (accepted < 0) {
            throw std::invalid_argument(std::string(kPrefix) + "observe_step accepted tokens must be >= 0");
        }
        accepted_sum += static_cast<double>(accepted);
    }
    const double denom = static_cast<double>(cfg_.modeled_base_ms) +
                         static_cast<double>(plan.total_live_rows) * static_cast<double>(cfg_.modeled_row_ms);
    const double rate = denom > 0.0 ? accepted_sum / denom : 0.0;
    const double updated = (1.0 - static_cast<double>(cfg_.lambda_ewma_alpha)) * lambda_ +
                           static_cast<double>(cfg_.lambda_ewma_alpha) * rate;
    lambda_ = std::max(floor_, updated);

    last_step_telemetry_.clear();
    last_step_telemetry_.reserve(plan.decisions.size());
    GateReason first_non_enabled = GateReason::Enabled;
    bool have_non_enabled = false;
    DsparkStepTelemetry batch;
    batch.session = -1;
    batch.active_decoders = active_decoders;
    batch.block_skipped = plan.block_skip_all;
    for (std::size_t i = 0; i < plan.decisions.size(); ++i) {
        const DsparkGateDecision& decision = plan.decisions[i];
        const std::int32_t accepted = accepted_tokens_per_lane[i];
        DsparkStepTelemetry lane;
        lane.session = decision.session;
        lane.draft_len = decision.draft_len;
        lane.accepted_drafts = std::max<std::int32_t>(0, accepted - 1);
        lane.accepted_tokens = accepted;
        lane.active_decoders = active_decoders;
        lane.gate_reason = decision.reason;
        lane.block_skipped = decision.block_skip;
        lane.lambda_star = lambda_;
        last_step_telemetry_.push_back(lane);

        batch.draft_len += lane.draft_len;
        batch.accepted_drafts += lane.accepted_drafts;
        batch.accepted_tokens += lane.accepted_tokens;
        if (!have_non_enabled && decision.reason != GateReason::Enabled) {
            first_non_enabled = decision.reason;
            have_non_enabled = true;
        }
    }
    if (plan.block_skip_all) {
        batch.gate_reason =
            last_step_telemetry_.empty() ? GateReason::Enabled : last_step_telemetry_.front().gate_reason;
    } else {
        batch.gate_reason = have_non_enabled ? first_non_enabled : GateReason::Enabled;
    }
    batch.lambda_star = lambda_;
    batch_telemetry_ = batch;
}

void DsparkAdaptiveGate::reset_session(std::int32_t session) {
    // The gate holds only the global lambda*; per-Session state lives in DsparkEngineRunner.
    (void)session;
}

}  // namespace amiom::engine
