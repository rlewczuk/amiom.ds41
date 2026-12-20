// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "amiom/buffer.hpp"
#include "amiom/device.hpp"
#include "amiom/engram/streamer.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/ced_prefill.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/model/kv_reach.hpp"
#include "amiom/model/layer_table.hpp"
#include "amiom/model/step_state.hpp"
#include "amiom/ops/p2p_ar.hpp"
#include "amiom/tensor.hpp"

namespace amiom::model {

struct GraphBucketConfig {
    std::vector<std::int32_t> decode_buckets = {1, 2, 4, 8, 16, 24, 32, 48};
    std::vector<std::int32_t> prefill_buckets = {64, 128, 256, 512, 1024, 2048, 4096};
    bool enable_graphs = true;
    bool poison_pad_rows = false;
    std::size_t max_decode_logit_rows = 0;    // 0 -> max(decode_buckets)
    std::size_t max_prefill_logit_rows = 64;  // clamped to >= 1
    std::size_t indexer_tile_rows = 16;
    std::size_t decode_ar_max_bytes = 65536;
    std::size_t prefill_ar_max_bytes = 4ULL << 20;
    ops::P2pTransport p2p_transport = ops::P2pTransport::Auto;
};

enum class PrefillScratchState : std::uint8_t {
    Owned,
    Released,
};

struct PrefillTailSpan {
    int rank = 0;
    Device* device = nullptr;
    std::size_t size_bytes = 0;
};

// Deterministic lifecycle hook exposing GraphRunner's releasable per-rank prefill-scratch
// VRAM tail to PLACEMENT-AND-STREAMING/VRAM-LOAN while preserving captured decode Graphs.
class PrefillScratchLease {
public:
    PrefillScratchLease() = default;
    PrefillScratchLease(
        std::vector<PrefillTailSpan> tail_spans,
        std::vector<std::size_t> decode_bytes_per_rank,
        std::function<void()> on_release = {},
        std::function<void()> on_reacquire = {});

    PrefillScratchLease(const PrefillScratchLease&) = delete;
    PrefillScratchLease& operator=(const PrefillScratchLease&) = delete;
    PrefillScratchLease(PrefillScratchLease&&) noexcept = default;
    PrefillScratchLease& operator=(PrefillScratchLease&&) noexcept = default;

    [[nodiscard]] PrefillScratchState state() const noexcept { return state_; }
    [[nodiscard]] bool is_owned() const noexcept { return state_ == PrefillScratchState::Owned; }
    [[nodiscard]] bool is_released() const noexcept { return state_ == PrefillScratchState::Released; }
    [[nodiscard]] int world_size() const noexcept { return static_cast<int>(tail_spans_.size()); }

    [[nodiscard]] std::span<const PrefillTailSpan> tail_spans() const noexcept { return tail_spans_; }
    [[nodiscard]] const PrefillTailSpan& tail_span(int rank) const;
    [[nodiscard]] std::size_t tail_bytes(int rank) const;
    [[nodiscard]] std::size_t total_tail_bytes() const noexcept;
    [[nodiscard]] std::size_t allocated_tail_bytes(int rank) const;
    [[nodiscard]] std::size_t total_allocated_tail_bytes() const noexcept;
    [[nodiscard]] std::size_t decode_bytes(int rank) const;
    [[nodiscard]] std::size_t total_decode_bytes() const noexcept;
    [[nodiscard]] std::size_t total_allocated_bytes() const noexcept;

    // Synchronizes pending prefill work, releases prefill-bucket Graphs only, and frees
    // the prefill-scratch backing buffers while leaving all decode Graphs valid.
    void release_prefill_scratch();

    // Re-allocates prefill-scratch backing buffers and marks prefill-bucket Graphs for clean
    // recapture before any long prefill Chunk Step.
    void reacquire_prefill_scratch();

    // Allocates a contiguous DeviceBuffer matching the released per-rank tail span so
    // VRAM-LOAN can carve 256 B-aligned LoanedSlotPool Tensor::view()s. Valid only while Released.
    [[nodiscard]] std::shared_ptr<DeviceBuffer> allocate_loan_buffer(int rank) const;

private:
    friend class GraphRunner;

    void update_tail_bytes(int rank, std::size_t size_bytes);

    PrefillScratchState state_ = PrefillScratchState::Owned;
    std::vector<PrefillTailSpan> tail_spans_;
    std::vector<std::size_t> decode_bytes_;
    std::function<void()> on_release_;
    std::function<void()> on_reacquire_;
};

struct GraphRunnerStats {
    std::uint64_t decode_steps = 0;
    std::uint64_t prefill_chunks = 0;
    std::uint64_t decode_graph_captures = 0;
    std::uint64_t decode_graph_replays = 0;
    std::uint64_t prefill_graph_captures = 0;
    std::uint64_t prefill_graph_replays = 0;
    std::uint64_t eager_segment_runs = 0;
    std::uint64_t prefill_scratch_releases = 0;
    std::uint64_t prefill_scratch_reacquires = 0;
};

// Bucketed, zero-allocation piecewise amiom::Graph capture & replay runner for DeepSeek-V4.1-Flash.
class GraphRunner {
public:
    GraphRunner(Backbone& backbone, const LayerTable& layer_table, const GraphBucketConfig& cfg = {});
    GraphRunner(Backbone& backbone, const KvCache& kv_cache, const GraphBucketConfig& cfg = {});
    ~GraphRunner();

    GraphRunner(const GraphRunner&) = delete;
    GraphRunner& operator=(const GraphRunner&) = delete;
    GraphRunner(GraphRunner&&) noexcept;
    GraphRunner& operator=(GraphRunner&&) noexcept;

    void run_step(
        KvCache& kv_cache,
        engram::EngramStreamer* engram,
        ColdExpertHook& cold_hook,
        const StepInputs& inputs,
        const HeadOutputs& head_out,
        const TapCaptureConfig& taps = {},
        const DebugTapHook* debug = nullptr);
    void run_step(
        KvCache& kv_cache,
        engram::EngramStreamer& engram,
        ColdExpertHook& cold_hook,
        const StepInputs& inputs,
        const HeadOutputs& head_out,
        const TapCaptureConfig& taps = {},
        const DebugTapHook* debug = nullptr);

    void run_prefill(
        KvCache& kv_cache,
        engram::EngramStreamer* engram,
        ColdExpertHook& cold_hook,
        KvReach* kv_reach,
        int session_id,
        const PrefillInputs& inputs,
        const HeadOutputs& head_out,
        const CedConfig& ced_cfg = {},
        Tensor* dspark_taps_out = nullptr,
        CedStats* stats_out = nullptr);
    void run_prefill(
        KvCache& kv_cache,
        engram::EngramStreamer& engram,
        ColdExpertHook& cold_hook,
        KvReach* kv_reach,
        int session_id,
        const PrefillInputs& inputs,
        const HeadOutputs& head_out,
        const CedConfig& ced_cfg = {},
        Tensor* dspark_taps_out = nullptr,
        CedStats* stats_out = nullptr);

    [[nodiscard]] PrefillScratchLease& prefill_scratch_lease() noexcept;
    [[nodiscard]] const PrefillScratchLease& prefill_scratch_lease() const noexcept;
    [[nodiscard]] const GraphBucketConfig& config() const noexcept;
    [[nodiscard]] const GraphRunnerStats& stats() const noexcept;
    [[nodiscard]] std::size_t decode_graph_count() const noexcept;
    [[nodiscard]] std::size_t prefill_graph_count() const noexcept;
    [[nodiscard]] std::size_t decode_vram_bytes(int rank) const;
    [[nodiscard]] std::size_t prefill_vram_bytes(int rank) const;
    [[nodiscard]] const BackboneStepBuffers& decode_buffers() const noexcept;
    [[nodiscard]] const BackboneStepBuffers* prefill_buffers() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace amiom::model
