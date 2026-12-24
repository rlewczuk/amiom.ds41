// SPDX-License-Identifier: Apache-2.0

// Online cost model for hybrid Cold Expert dispatch: outlier-robust service-time EMA,
// a separate queue-wait predictor, BENCH-TOPO contention seeds, an in-ring per-layer
// schedule with a saturated Zipf prior, and a deterministic minimax CPU/PCIe-GPU splitter.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace amiom::moe {

enum class DispatchMode : std::uint8_t { hybrid, all_cpu, all_pcie };
enum class ExpertQuantClass : std::uint8_t { mxfp4, iq3_xxs };

// Outlier-robust 0.9/0.1 EMA for positive service times (microseconds):
//   - non-finite or non-positive samples are ignored without changing state;
//   - the first valid sample seeds the estimate immediately;
//   - samples inside the [value / 4, value * 4] dead band update the EMA;
//   - out-of-band samples are held and collected, and re-anchor the estimate to their
//     median on the 9th consecutive high or the 3rd consecutive low outlier.
class CostFilter {
public:
    static constexpr double kDeadBandRatio = 4.0;
    static constexpr std::uint8_t kMaxPending = 16;

    explicit CostFilter(std::uint8_t shift_up = 9, std::uint8_t shift_down = 3) noexcept;

    void reset(double initial = 0.0) noexcept;
    double observe(double us) noexcept;

    [[nodiscard]] double value() const noexcept { return value_; }
    [[nodiscard]] std::uint8_t pending_count() const noexcept { return pending_count_; }
    [[nodiscard]] std::uint8_t shift_up() const noexcept { return shift_up_; }
    [[nodiscard]] std::uint8_t shift_down() const noexcept { return shift_down_; }

private:
    double value_ = 0.0;
    std::array<double, kMaxPending> pending_{};
    std::uint8_t shift_up_ = 9;
    std::uint8_t shift_down_ = 3;
    std::uint8_t pending_count_ = 0;
    std::int8_t pending_sign_ = 0;
};

// Queue wait is tracked with its own filter so bursts never pollute service-time estimates.
class QueuePredictor {
public:
    QueuePredictor() = default;

    void reset(double initial = 0.0) noexcept { filter_.reset(initial); }
    double observe(double queue_us) noexcept { return filter_.observe(queue_us); }
    [[nodiscard]] double value() const noexcept { return filter_.value(); }
    [[nodiscard]] const CostFilter& filter() const noexcept { return filter_; }

private:
    CostFilter filter_{9, 3};
};

// BENCH-TOPO gpu4/gpu3 seeds. The GPU lane is the slower of the pipelined per-expert
// compute estimate and the shared 4-GPU PCIe H2D transfer time at h2d_4gpu_gbps * h2d_contention.
struct CostModelSeeds {
    double h2d_4gpu_gbps = 61.7;      // gpu4 factory value; gpu3 is 70.2 GB/s
    float cpu_contention_m1 = 1.13f;  // DDR4 contention while 4-GPU H2D is active (m = 1)
    float cpu_contention_m4 = 1.04f;  // DDR4 contention while 4-GPU H2D is active (m = 4)
    float h2d_contention = 0.88f;     // H2D bandwidth ratio while the CPU AVX2 workers run
    int worker_threads = 10;          // CCX-spread pool workers (8..10, driver cores reserved)

    double cpu_mxfp4_m1_us = 362.0;   // per-expert Zen-2 AVX2 service at m = 1 (uncontended)
    double cpu_mxfp4_row_us = 129.0;  // additional service per extra routed row
    double gpu_mxfp4_us_per_expert = 305.0;
    double cpu_iq3_m1_us = 1122.0;
    double cpu_iq3_row_us = 63.0;
    double gpu_iq3_us_per_expert = 220.0;
    double mxfp4_expert_bytes = 18'800'640.0;
    double iq3_expert_bytes = 13'550'000.0;

    [[nodiscard]] static CostModelSeeds gpu4();
    [[nodiscard]] static CostModelSeeds gpu3();
};

struct SplitPlan {
    std::vector<std::uint8_t> on_gpu;    // per input expert: 1 = PCIe GPU, 0 = CPU
    std::vector<std::int32_t> gpu_rank;  // GPU target rank, -1 for CPU experts
    double t_cpu_us = 0.0;
    double t_gpu_us = 0.0;
    std::size_t cpu_experts = 0;
    std::size_t gpu_experts = 0;
};

// Deterministic minimax partition of a layer's RAM-resident Cold Experts:
//   - sort experts descending by routed rows m_e (ties by expert ID);
//   - GPU-first: forced GPU for m_e >= 8 and for 5..7; CPU eligible only for m_e <= 4;
//   - MXFP4: evaluate every split of the eligible suffix, minimizing max(T_cpu, T_gpu),
//     ties preferring fewer CPU experts;
//   - IQ3_XXS (and other slow-CPU UD quants): GPU-first, CPU eligible only when the
//     4-GPU PCIe H2D lane is saturated;
//   - all_cpu / all_pcie override the split completely.
class MinimaxSplitter {
public:
    explicit MinimaxSplitter(const CostModelSeeds& seeds = {});

    [[nodiscard]] const CostModelSeeds& seeds() const noexcept { return seeds_; }

    [[nodiscard]] SplitPlan split(
        std::span<const int> rows,
        std::span<const std::int32_t> expert_ids,
        ExpertQuantClass cls,
        DispatchMode mode = DispatchMode::hybrid,
        bool h2d_saturated = false,
        int world_size = 4,
        double cpu_base_override_us = 0.0,
        double gpu_base_override_us = 0.0) const;

    [[nodiscard]] static double cpu_expert_us(int rows, ExpertQuantClass cls, const CostModelSeeds& seeds);
    [[nodiscard]] static double gpu_compute_us(ExpertQuantClass cls, const CostModelSeeds& seeds);
    [[nodiscard]] static double gpu_transfer_us(ExpertQuantClass cls, const CostModelSeeds& seeds);

private:
    CostModelSeeds seeds_;
};

// In-ring per-layer schedule: a bounded table of per-layer slots keeping the latest observed
// per-expert row counts and unqueued CPU/GPU/H2D service estimates separate from CPU and H2D
// queue wait. Unseen layers or experts use a deterministic saturated Zipf prior (w_r proportional
// to 1/(r+1), clipped to the layer's expected routed rows/picks). plan() is pure and reads only
// the stored state.
class LayerPlan {
public:
    LayerPlan(int layers, int experts, const CostModelSeeds& seeds = {});

    [[nodiscard]] int layers() const noexcept { return layers_; }
    [[nodiscard]] int experts() const noexcept { return experts_; }
    [[nodiscard]] const CostModelSeeds& seeds() const noexcept { return seeds_; }

    void observe(
        int layer,
        std::span<const int> rows,
        double cpu_service_us = 0.0,
        double gpu_service_us = 0.0,
        double h2d_service_us = 0.0,
        double h2d_queue_us = 0.0,
        double cpu_queue_us = 0.0);
    void observe(
        int layer,
        std::span<const std::int32_t> experts,
        std::span<const int> rows,
        double cpu_service_us = 0.0,
        double gpu_service_us = 0.0,
        double h2d_service_us = 0.0,
        double h2d_queue_us = 0.0,
        double cpu_queue_us = 0.0);

    [[nodiscard]] SplitPlan plan(
        int layer,
        std::span<const int32_t> experts,
        std::span<const int> rows,
        ExpertQuantClass cls,
        DispatchMode mode = DispatchMode::hybrid,
        bool h2d_saturated = false,
        int active_rows = 0,
        int picks_per_token = 0,
        int world_size = 4) const;

    [[nodiscard]] bool observed(int layer) const;
    [[nodiscard]] const CostFilter& cpu_service_filter(int layer) const;
    [[nodiscard]] const CostFilter& gpu_service_filter(int layer) const;
    [[nodiscard]] const CostFilter& h2d_service_filter(int layer) const;
    // H2D queue wait; Its saturation drives IQ3_XXS CPU overflow.
    [[nodiscard]] const QueuePredictor& queue_predictor(int layer) const;
    // HostKernel dispatch queue wait (tracked separately from CPU service and H2D queue wait).
    [[nodiscard]] const QueuePredictor& cpu_queue_predictor(int layer) const;

    // Deterministic saturated Zipf prior rows for `count` candidates.
    [[nodiscard]] static std::vector<int> zipf_prior_rows(int count, int active_rows, int picks_per_token);

private:
    struct LayerState {
        std::vector<int> rows;
        bool observed = false;
        CostFilter cpu;
        CostFilter gpu;
        CostFilter h2d;
        QueuePredictor queue;  // H2D queue wait
        QueuePredictor cpu_queue;
    };

    void check_layer(int layer) const;

    int layers_ = 0;
    int experts_ = 0;
    CostModelSeeds seeds_;
    std::vector<LayerState> ring_;  // one bounded ring slot per layer, layer-major
};

}  // namespace amiom::moe
