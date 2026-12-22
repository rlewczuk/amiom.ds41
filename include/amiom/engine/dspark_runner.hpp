// SPDX-License-Identifier: Apache-2.0

// Device-aware DSpark MTP per-step orchestrator: gates ragged Verify Windows, drafts, verifies exactly, and updates
// the DSpark context ring. Lives in amiom_engine_device so amiom_engine stays strictly HIP-free.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "amiom/dense/sampling_types.hpp"
#include "amiom/device.hpp"
#include "amiom/engine/device_prompt_cache.hpp"
#include "amiom/engine/dspark_gating.hpp"
#include "amiom/engine/multi_session_runner.hpp"
#include "amiom/engine/multi_session_scheduler.hpp"
#include "amiom/engram/streamer.hpp"
#include "amiom/grammar/grammar.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/dspark_drafter.hpp"
#include "amiom/model/dspark_ring.hpp"
#include "amiom/model/dspark_weights.hpp"
#include "amiom/model/step_state.hpp"
#include "amiom/tensor.hpp"

namespace amiom::engine {

struct DsparkSessionConfig {
    std::vector<std::int32_t> prompt_tokens{};
    dense::Sampling sampling{};
    std::vector<std::int32_t> stop_tokens{};
    std::int32_t max_new_tokens = 0;
    std::optional<grammar::Vocabulary> vocabulary = std::nullopt;
    std::optional<grammar::Grammar> grammar = std::nullopt;  // paired with vocabulary
};

struct DsparkSessionStepOutput {
    std::int32_t session = -1;
    std::int32_t draft_len = 0;
    std::int32_t accepted_drafts = 0;
    std::int32_t accepted_tokens = 0;
    std::vector<std::int32_t> emitted_tokens{};
    bool stop_hit = false;
    bool block_skipped = false;
    DsparkStepTelemetry telemetry{};
};

struct DsparkRunnerStepResult {
    ScheduledStep step{};
    std::vector<DsparkSessionStepOutput> sessions{};
    DsparkStepTelemetry batch_telemetry{};
};

class DsparkEngineRunner {
public:
    // Requires ring_scratch to hold max(decode_buckets) rows and min(128, prompt_len) rows for priming, rings to
    // cover scheduler max_sessions, and drafter batch_buckets.back() >= scheduler max_sessions. The scheduler,
    // runner, rings, ring_scratch, drafter, backbone_bufs and cold_hook must outlive this object; the destructor
    // clears the scheduler's ragged Draft Length hook before the gate is destroyed.
    DsparkEngineRunner(
        DsparkGatingConfig cfg,
        MultiSessionScheduler& scheduler,
        MultiSessionRunner& runner,
        model::ColdExpertHook& cold_hook,
        const model::DsparkWeights& weights,
        model::DsparkRingPool& rings,
        model::DsparkRingScratch& ring_scratch,
        model::DsparkDrafter& drafter,
        model::BackboneStepBuffers& backbone_bufs,
        Device& rank0_device,
        DevicePromptCache* prompt_cache = nullptr,
        engram::EngramStreamer* engram = nullptr);
    ~DsparkEngineRunner();

    DsparkEngineRunner(const DsparkEngineRunner&) = delete;
    DsparkEngineRunner& operator=(const DsparkEngineRunner&) = delete;
    DsparkEngineRunner(DsparkEngineRunner&&) noexcept;
    DsparkEngineRunner& operator=(DsparkEngineRunner&&) noexcept;

    void attach_session(std::int32_t session, DsparkSessionConfig cfg);
    void release_session(std::int32_t session);
    void on_prompt_prefill_complete(
        std::int32_t session, std::span<const std::int32_t> prompt_tokens, const Tensor& l37_39_taps_dev);
    void on_prompt_cache_restored(std::int32_t session, std::int64_t restored_pos, const Tensor& dspark_taps_dev);

    [[nodiscard]] DsparkRunnerStepResult run_next_step();

    [[nodiscard]] const DsparkAdaptiveGate& gate() const noexcept;
    [[nodiscard]] std::uint64_t drafter_invocations() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace amiom::engine
