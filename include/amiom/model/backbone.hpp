// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <memory>
#include <span>

#include "amiom/engram/streamer.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/model/step_state.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/tensor.hpp"

namespace amiom::model {

namespace detail {
struct BackboneImpl;
struct BackboneAccess;
}  // namespace detail

// 40-layer DeepSeek-V4.1-Flash TP4/WS1 forward execution stack.
// Composes upstream amiom::ops primitives with BackboneWeights, KvCache, and EngramStreamer.
class Backbone {
public:
    explicit Backbone(const BackboneWeights& weights, std::size_t max_rope_positions = 8192);
    ~Backbone();

    Backbone(const Backbone&) = delete;
    Backbone& operator=(const Backbone&) = delete;
    Backbone(Backbone&&) noexcept;
    Backbone& operator=(Backbone&&) noexcept;

    [[nodiscard]] const BackboneWeights& weights() const noexcept;
    [[nodiscard]] const ModelArgs& args() const noexcept;
    [[nodiscard]] int world_size() const noexcept;
    [[nodiscard]] std::size_t max_rope_positions() const noexcept;

    // Piecewise segment entry points (for CED-PREFILL, GRAPH-RUNNER, and forward_step).
    // Nullable EngramStreamer* overloads support models with empty engram_layer_ids.
    void run_embed_and_engram_start(
        BackboneStepBuffers& bufs,
        engram::EngramStreamer* engram,
        const StepInputs& inputs,
        const DebugTapHook* debug = nullptr) const;
    void run_embed_and_engram_start(
        BackboneStepBuffers& bufs,
        engram::EngramStreamer& engram,
        const StepInputs& inputs,
        const DebugTapHook* debug = nullptr) const;

    void run_layer_segment_a(
        int layer,
        BackboneStepBuffers& bufs,
        KvCache& kv_cache,
        engram::EngramStreamer* engram,
        const TapCaptureConfig& taps = {},
        bool kv_only_for_ced = false,
        const DebugTapHook* debug = nullptr) const;
    void run_layer_segment_a(
        int layer,
        BackboneStepBuffers& bufs,
        KvCache& kv_cache,
        engram::EngramStreamer& engram,
        const TapCaptureConfig& taps = {},
        bool kv_only_for_ced = false,
        const DebugTapHook* debug = nullptr) const;

    void run_layer_routing_and_cold(
        int layer, BackboneStepBuffers& bufs, ColdExpertHook& hook, const DebugTapHook* debug = nullptr) const;

    void run_layer_segment_b(int layer, BackboneStepBuffers& bufs, const DebugTapHook* debug = nullptr) const;

    void run_head_segment(BackboneStepBuffers& bufs, const HeadOutputs& out, const DebugTapHook* debug = nullptr) const;

    void forward_step(
        BackboneStepBuffers& bufs,
        KvCache& kv_cache,
        engram::EngramStreamer* engram,
        ColdExpertHook& hook,
        const StepInputs& inputs,
        const HeadOutputs& out,
        const TapCaptureConfig& taps = {},
        const DebugTapHook* debug = nullptr) const;
    void forward_step(
        BackboneStepBuffers& bufs,
        KvCache& kv_cache,
        engram::EngramStreamer& engram,
        ColdExpertHook& hook,
        const StepInputs& inputs,
        const HeadOutputs& out,
        const TapCaptureConfig& taps = {},
        const DebugTapHook* debug = nullptr) const;

    // Shared vocab-sharded (32,320/rank at TP4) LM head exposed to DSPARK-MTP.
    void lm_head_forward(
        std::span<const Tensor> normed_hidden_per_rank, const HeadOutputs& out, BackboneStepBuffers& bufs) const;

private:
    friend struct detail::BackboneAccess;
    std::unique_ptr<detail::BackboneImpl> impl_;
};

}  // namespace amiom::model
