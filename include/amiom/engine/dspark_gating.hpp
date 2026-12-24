// SPDX-License-Identifier: Apache-2.0

// Pure-host Dinkelbach ragged Draft Length policy and concurrency break-even gate for DSpark MTP.
// Deterministic modeled-time math only: no wall clocks, draft-token values, maps or unordered containers.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "amiom/engine/multi_session_scheduler.hpp"

namespace amiom::engine {

inline constexpr std::int32_t kDsparkMaxDraftLen = 5;

enum class DsparkMode : std::uint8_t { Embedded, Standalone, Off };

enum class GateReason : std::uint8_t {
    Enabled,
    DisabledByConfig,
    ConcurrencyAboveBreakEven,
    RingUnprimed,
    LowConfidence,
    GrammarTrimmed,
    BucketCap,
};

struct DsparkGatingConfig {
    DsparkMode mode = DsparkMode::Embedded;
    std::string drafter_path{};              // non-empty iff mode == Standalone
    std::int32_t draft_max_lanes = 6;        // concurrency break-even gate
    float dinkelbach_conf_weight = 0.75f;    // a
    float dinkelbach_margin_weight = 0.55f;  // b
    float dinkelbach_bias = -0.93f;          // c
    float modeled_base_ms = 12.0f;           // deterministic TP4 step base time
    float modeled_row_ms = 1.2f;             // deterministic per-extra-row time
    float sampled_accept_scale = 0.93f;      // argmax-draft scale for stochastic Request
    float lambda_ewma_alpha = 0.15f;
    std::optional<std::int32_t> fixed_draft_len = std::nullopt;  // EXP-DSPARK fixed-k toggle (0..5)
    std::vector<std::int32_t> decode_buckets = {1, 2, 4, 8, 16, 24, 32, 48};
};

[[nodiscard]] DsparkGatingConfig parse_drafter_option(std::string_view arg, DsparkGatingConfig base = {});

struct DsparkDraftSignal {
    std::int32_t session = -1;
    std::int32_t max_available_drafts = 0;  // 0..5 post non-blocking grammar trim
    bool ring_primed = false;
    bool greedy = true;
    bool grammar_trimmed = false;
    std::array<float, kDsparkMaxDraftLen> conf_logits{};
    std::array<float, kDsparkMaxDraftLen> top2_margins{};
};

struct DsparkGateDecision {
    std::int32_t session = -1;
    std::int32_t draft_len = 0;  // 0..5
    GateReason reason = GateReason::Enabled;
    bool block_skip = false;       // skip context pass + invalidate_on_skip
    bool invalidate_ring = false;  // invalidate_on_skip
};

struct DsparkStepTelemetry {
    std::int32_t session = -1;  // -1 for batch summary
    std::int32_t draft_len = 0;
    std::int32_t accepted_drafts = 0;
    std::int32_t accepted_tokens = 0;
    std::int32_t active_decoders = 0;
    GateReason gate_reason = GateReason::Enabled;
    bool block_skipped = false;
    double lambda_star = 0.0;
};

struct DsparkBatchPlan {
    std::vector<DsparkGateDecision> decisions{};
    std::int32_t total_live_rows = 0;
    std::int32_t target_bucket_rows = 0;
    bool block_skip_all = false;
    double lambda_star = 0.0;
};

class DsparkAdaptiveGate {
public:
    explicit DsparkAdaptiveGate(DsparkGatingConfig cfg);

    [[nodiscard]] const DsparkGatingConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] double lambda_star() const noexcept { return lambda_; }

    [[nodiscard]] DsparkBatchPlan plan_batch(std::span<const DsparkDraftSignal> signals, std::int32_t active_decoders);
    [[nodiscard]] DraftLengthFn make_scheduler_hook();
    void observe_step(
        const DsparkBatchPlan& plan,
        std::span<const std::int32_t> accepted_tokens_per_lane,
        std::int32_t active_decoders);
    void reset_session(std::int32_t session);
    [[nodiscard]] std::span<const DsparkStepTelemetry> last_step_telemetry() const noexcept {
        return last_step_telemetry_;
    }
    // cppcheck-suppress returnByReference
    [[nodiscard]] DsparkStepTelemetry batch_telemetry() const noexcept { return batch_telemetry_; }

private:
    DsparkGatingConfig cfg_;
    double floor_ = 0.0;
    double lambda_ = 0.0;
    std::int32_t last_active_decoders_ = 0;
    std::optional<double> pre_burst_lambda_;
    DsparkBatchPlan last_plan_;
    std::vector<DsparkStepTelemetry> last_step_telemetry_;
    DsparkStepTelemetry batch_telemetry_;
};

}  // namespace amiom::engine
