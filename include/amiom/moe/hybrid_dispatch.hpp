// SPDX-License-Identifier: Apache-2.0

// Hybrid Zen-2 AVX2 / 4-GPU async PCIe Cold Expert dispatcher (HYBRID-DISPATCH):
// pure pick classification and ascending deterministic reduce, placement telemetry,
// double-buffered 100% GPU prefill H2D, and the HybridColdExpertHook driving HostCache,
// ExpertCache (permanent + loaned), pacing gate, and placement::Policy.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "amiom/cache/expert_cache.hpp"
#include "amiom/cache/loaned_slot_pool.hpp"
#include "amiom/device.hpp"
#include "amiom/host/host_form.hpp"
#include "amiom/hostcache/host_cache.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/moe/cost_model.hpp"
#include "amiom/moe/moe_shape.hpp"
#include "amiom/placement/policy.hpp"

namespace amiom::moe {

// RAII active-fetch gate scope: holds PromotionPacingGate while an active decode PCIe H2D copy is in flight and
// releases it immediately on destruction. Background 512 KiB Promotion chunks pause at the next chunk boundary.
class ActiveFetchGateScope {
public:
    explicit ActiveFetchGateScope(cache::PromotionPacingGate& gate) noexcept : gate_(&gate) {
        gate_->begin_active_fetch();
    }
    ~ActiveFetchGateScope() {
        if (gate_ != nullptr) {
            gate_->end_active_fetch();
        }
    }
    ActiveFetchGateScope(const ActiveFetchGateScope&) = delete;
    ActiveFetchGateScope& operator=(const ActiveFetchGateScope&) = delete;

private:
    cache::PromotionPacingGate* gate_ = nullptr;
};

struct PlacementTelemetry {
    std::uint64_t hot_picks = 0;
    std::uint64_t loaned_picks = 0;
    std::uint64_t host_cpu_picks = 0;
    std::uint64_t host_pcie_picks = 0;
    std::uint64_t offline_picks = 0;
    std::uint64_t ssd_expert_bytes = 0;
    std::uint64_t h2d_fetch_bytes = 0;
    std::uint64_t h2d_promo_bytes = 0;
    std::uint64_t d2h_demote_bytes = 0;
    std::uint64_t stream_slots = 0;
    std::uint64_t stream_experts = 0;
    std::uint64_t stream_read_bytes = 0;
    std::uint64_t stream_madvise_cold_calls = 0;
    std::uint64_t stream_madvise_cold_bytes = 0;
    double stall_ms = 0.0;
};

struct ColdPickEntry {
    std::int32_t row = 0;
    std::int32_t expert = 0;
    float weight = 0.0f;
    bool operator==(const ColdPickEntry&) const = default;
};

struct PickClassification {
    std::vector<std::vector<std::int32_t>> local_hot_ids;  // [world_size][bucket_rows * top_k]
    std::vector<std::int32_t> unique_cold;                 // sorted ascending unique Cold Experts
    std::vector<std::int32_t> cold_rows;                   // routed rows per unique_cold
    std::vector<ColdPickEntry> cold_entries;               // live cold pick entries in pick order
    std::size_t hot_picks = 0;                             // live entries mapped to a local Hot Expert
};

// Pure classification of host router picks: maps permanent Hot Experts into per-rank slot IDs
// (-1 elsewhere) and collects the unique Cold Experts with their routed row counts.
[[nodiscard]] PickClassification classify_picks(
    const model::ExpertSlotTable& slots,
    int layer,
    int active_rows,
    int bucket_rows,
    int top_k,
    std::span<const std::int32_t> picks_host,
    std::span<const float> weights_host);

struct F32Contribution {
    std::int32_t expert = 0;
    std::span<const float> values;
};

// Deterministic F32 reduction: sorts contributions by ascending expert ID and accumulates
// each element in that order, so worker completion order cannot change the result.
void reduce_f32_ascending(std::span<const F32Contribution> contributions, std::span<float> out);

struct PrefillH2dStats {
    std::uint64_t experts = 0;
    std::uint64_t h2d_bytes = 0;
    std::uint64_t dma_event_records = 0;
    std::uint64_t compute_event_records = 0;
    // Measured max stages in flight per rank: a stage is in flight from its DMA enqueue until its
    // compute fence is synchronized, so serialized stages report 1 regardless of stage capacity.
    std::uint32_t max_concurrent_stages = 0;
};

// Optional host-observed stage trace for DoubleBufferedPrefillH2d::execute (fed when
// PrefillH2dArgs::trace is non-null). Events are appended in host issue/synchronization order.
struct PrefillStageEvent {
    enum class Kind : std::uint8_t {
        dma_enqueued,         // stage DMA copies and dma_done fence enqueued on transfer_stream
        compute_enqueued,     // stage MoE compute and compute_done fence enqueued on compute_stream
        compute_synchronized  // host synchronized the stage's compute_done fence before reuse/return
    };
    Kind kind = Kind::dma_enqueued;
    int rank = 0;
    int stage = 0;
    std::int32_t expert = 0;
};

struct PrefillExpertRecord {
    std::int32_t expert = 0;
    const std::byte* data = nullptr;  // Host Cache slot base (gate, up, down contiguous)
};

struct PrefillH2dArgs {
    int layer = 0;
    int active_rows = 0;
    int bucket_rows = 0;
    int top_k = 0;
    std::span<const std::int32_t> picks_host;
    std::span<const float> weights_host;
    std::span<const PrefillExpertRecord> experts;
    std::span<const Tensor> ffn_x_per_rank;
    const Tensor* ffn_x_device = nullptr;
    std::span<Tensor> cold_out_per_rank;
    Stream* compute_stream_rank0 = nullptr;
    std::vector<PrefillStageEvent>* trace = nullptr;  // optional host-observed stage issue/sync trace
    bool reset_accum = true;                          // zero the per-rank F32 accumulators before this batch
    bool finalize = true;  // cast the F32 accumulators into cold_out_per_rank after this batch
};

// 100% GPU prefill executor: streams every Cold Expert from Host Cache slot memory through two
// preallocated device staging buffers per rank with separate DMA/compute Event fences, overlaps
// H2D with compute, accumulates F32 per rank, and casts directly into cold_out_per_rank[r]
// (never a host activation round-trip).
class DoubleBufferedPrefillH2d {
public:
    DoubleBufferedPrefillH2d(
        std::span<Device* const> devices,
        const model::ExpertSlotTable& slots,
        const moe::MoeShape& shape,
        int max_rows,
        int stages_per_rank = 2);
    ~DoubleBufferedPrefillH2d();

    DoubleBufferedPrefillH2d(const DoubleBufferedPrefillH2d&) = delete;
    DoubleBufferedPrefillH2d& operator=(const DoubleBufferedPrefillH2d&) = delete;

    void execute(const PrefillH2dArgs& args);
    [[nodiscard]] const PrefillH2dStats& stats() const noexcept;
    void reset_stats() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct HybridDispatchConfig {
    int max_rows = 2048;
    int decode_max_rows = 0;                 // 0 -> max_rows; sizes RankDecode, HostKernel, and decode staging
    int decode_staging_slots = 2;            // GPU staging slots per rank in [1, 8]
    int prefill_stages_per_rank = 2;         // double-buffered prefill stages per rank in [2, 8]
    int spin_us = 2000;                      // HostKernel ThreadPool spin before blocking
    int worker_threads = 0;                  // 0 -> CostModelSeeds::worker_threads
    int decode_reserve_cpus = 2;             // passed to ccx_spread_cpus() when worker_cpus is empty
    std::vector<int> worker_cpus{};          // optional explicit CPU order (must be within affinity)
    double h2d_saturation_queue_us = 500.0;  // queue predictor threshold for IQ3 CPU overflow
    bool deterministic_reduce = false;       // force ascending-expert-ID F32 Cold Expert reduction (Reproducible Mode)
    CostModelSeeds seeds{};
    // Diagnostic control over actual Host misses only. Receives layer and expert ID.
    std::function<bool(int, int)> decode_cpu_override{};
    // Invoked synchronously on the Step Thread on genuine forward progress (landed cold reads,
    // wait_fill progress, and prefill layer completions). Never called from a background thread.
    std::function<void()> step_progress{};
};

// Online hybrid Cold Expert dispatcher integrated with FORWARD-STACK / GRAPH-RUNNER:
//   - maps permanent Hot picks into local_hot_ids_host_out;
//   - executes VRAM-LOAN loaned-slot hits on their owning Device with zero H2D;
//   - resolves remaining Cold Experts through Host Cache (joining background Fill / demand reads);
//   - splits RAM-resident Cold Experts with LayerPlan/MinimaxSplitter and overlaps one HostKernel
//     CPU job with per-rank async PCIe H2D -> moe_mxfp4/moe_ggml on compute streams;
//   - uses DoubleBufferedPrefillH2d for Phase::prefill regardless of DispatchMode;
//   - holds ExpertCache::pacing_gate() around active decode PCIe H2D copies;
//   - drives placement::Policy observe/tick and cache commit/apply lifecycle in end_step().
class HybridColdExpertHook final : public model::ColdExpertHook {
public:
    HybridColdExpertHook(
        std::span<Device* const> devices,
        const host::HostForm* host_form,
        hostcache::HostCache* host_cache,
        cache::ExpertCache* expert_cache,
        placement::Policy* policy,
        const moe::MoeShape& shape,
        const HybridDispatchConfig& config = {});
    ~HybridColdExpertHook() override;

    HybridColdExpertHook(const HybridColdExpertHook&) = delete;
    HybridColdExpertHook& operator=(const HybridColdExpertHook&) = delete;

    void dispatch(const model::ColdExpertDispatchArgs& args) override;
    [[nodiscard]] bool writes_per_rank_cold() const noexcept override { return true; }

    // Ends the current step (also invoked lazily before the next step's layer 0): commits
    // ExpertCache/HostCache, runs placement::Policy tick, applies decisions, updates heat/access
    // and compute-step fencing.
    void end_step();

    void set_mode(DispatchMode mode) noexcept;
    [[nodiscard]] DispatchMode mode() const noexcept;
    [[nodiscard]] bool deterministic_reduce() const noexcept;

    [[nodiscard]] const PlacementTelemetry& telemetry() const noexcept;
    void reset_telemetry() noexcept;

    [[nodiscard]] const PrefillH2dStats& prefill_stats() const noexcept;
    void reset_prefill_stats() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace amiom::moe
