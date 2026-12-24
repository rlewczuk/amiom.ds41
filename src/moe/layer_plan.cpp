// SPDX-License-Identifier: Apache-2.0

#include "amiom/moe/cost_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace amiom::moe {

namespace {

void validate_seeds(const CostModelSeeds& s) {
    auto bad = [](const char* what) { throw std::invalid_argument(std::string("CostModelSeeds: ") + what); };
    if (!std::isfinite(s.h2d_4gpu_gbps) || !(s.h2d_4gpu_gbps > 0.0)) {
        bad("h2d_4gpu_gbps must be finite and positive");
    }
    if (!std::isfinite(s.cpu_contention_m1) || !(s.cpu_contention_m1 > 0.0f) || !std::isfinite(s.cpu_contention_m4) ||
        !(s.cpu_contention_m4 > 0.0f)) {
        bad("cpu_contention_m1/m4 must be finite and positive");
    }
    if (!std::isfinite(s.h2d_contention) || !(s.h2d_contention > 0.0f)) {
        bad("h2d_contention must be finite and positive");
    }
    if (s.worker_threads < 8 || s.worker_threads > 10) {
        bad("worker_threads must be in [8, 10]");
    }
    auto positive = [&](double v, const char* name) {
        if (!std::isfinite(v) || !(v > 0.0)) {
            throw std::invalid_argument(std::string("CostModelSeeds: ") + name + " must be finite and positive");
        }
    };
    positive(s.cpu_mxfp4_m1_us, "cpu_mxfp4_m1_us");
    positive(s.cpu_mxfp4_row_us, "cpu_mxfp4_row_us");
    positive(s.gpu_mxfp4_us_per_expert, "gpu_mxfp4_us_per_expert");
    positive(s.cpu_iq3_m1_us, "cpu_iq3_m1_us");
    positive(s.cpu_iq3_row_us, "cpu_iq3_row_us");
    positive(s.gpu_iq3_us_per_expert, "gpu_iq3_us_per_expert");
    positive(s.mxfp4_expert_bytes, "mxfp4_expert_bytes");
    positive(s.iq3_expert_bytes, "iq3_expert_bytes");
}

double cpu_base_us(ExpertQuantClass cls, const CostModelSeeds& s) {
    return cls == ExpertQuantClass::mxfp4 ? s.cpu_mxfp4_m1_us : s.cpu_iq3_m1_us;
}

double cpu_row_us(ExpertQuantClass cls, const CostModelSeeds& s) {
    return cls == ExpertQuantClass::mxfp4 ? s.cpu_mxfp4_row_us : s.cpu_iq3_row_us;
}

double cpu_contention(int rows, const CostModelSeeds& s) {
    const double clamped = std::clamp(static_cast<double>(std::max(rows, 1)), 1.0, 4.0);
    const double t = (clamped - 1.0) / 3.0;
    return static_cast<double>(s.cpu_contention_m1) +
           t * (static_cast<double>(s.cpu_contention_m4) - static_cast<double>(s.cpu_contention_m1));
}

double cpu_expert_us_impl(int rows, ExpertQuantClass cls, const CostModelSeeds& s, double base_override_us) {
    const double seed_base = cpu_base_us(cls, s);
    const double base = base_override_us > 0.0 ? base_override_us : seed_base;
    const double row = cpu_row_us(cls, s) * (base / seed_base);
    const double extra = static_cast<double>(std::max(rows, 1) - 1);
    return (base + row * extra) * cpu_contention(rows, s);
}

double gpu_compute_us_impl(ExpertQuantClass cls, const CostModelSeeds& s, double base_override_us) {
    if (base_override_us > 0.0) {
        return base_override_us;
    }
    return cls == ExpertQuantClass::mxfp4 ? s.gpu_mxfp4_us_per_expert : s.gpu_iq3_us_per_expert;
}

double gpu_transfer_us_impl(ExpertQuantClass cls, const CostModelSeeds& s) {
    const double bytes = cls == ExpertQuantClass::mxfp4 ? s.mxfp4_expert_bytes : s.iq3_expert_bytes;
    const double bytes_per_us = s.h2d_4gpu_gbps * static_cast<double>(s.h2d_contention) * 1000.0;
    return bytes / bytes_per_us;
}

}  // namespace

double MinimaxSplitter::cpu_expert_us(int rows, ExpertQuantClass cls, const CostModelSeeds& seeds) {
    return cpu_expert_us_impl(rows, cls, seeds, 0.0);
}

double MinimaxSplitter::gpu_compute_us(ExpertQuantClass cls, const CostModelSeeds& seeds) {
    return gpu_compute_us_impl(cls, seeds, 0.0);
}

double MinimaxSplitter::gpu_transfer_us(ExpertQuantClass cls, const CostModelSeeds& seeds) {
    return gpu_transfer_us_impl(cls, seeds);
}

MinimaxSplitter::MinimaxSplitter(const CostModelSeeds& seeds) : seeds_(seeds) { validate_seeds(seeds_); }

SplitPlan MinimaxSplitter::split(
    std::span<const int> rows,
    std::span<const std::int32_t> expert_ids,
    ExpertQuantClass cls,
    DispatchMode mode,
    bool h2d_saturated,
    int world_size,
    double cpu_base_override_us,
    double gpu_base_override_us) const {
    if (rows.empty()) {
        return SplitPlan{};
    }
    if (world_size <= 0 || world_size > 4) {
        throw std::invalid_argument("MinimaxSplitter: world_size must be in [1, 4]");
    }
    if (!expert_ids.empty() && expert_ids.size() != rows.size()) {
        throw std::invalid_argument("MinimaxSplitter: expert_ids size must match rows");
    }
    if (!std::isfinite(cpu_base_override_us) || cpu_base_override_us < 0.0 || !std::isfinite(gpu_base_override_us) ||
        gpu_base_override_us < 0.0) {
        throw std::invalid_argument("MinimaxSplitter: service overrides must be finite and non-negative");
    }

    const std::size_t n = rows.size();
    SplitPlan out;
    out.on_gpu.assign(n, 0);
    out.gpu_rank.assign(n, -1);

    const auto assign_all = [&](bool gpu) {
        out.t_cpu_us = 0.0;
        out.t_gpu_us = 0.0;
        out.cpu_experts = gpu ? 0u : n;
        out.gpu_experts = gpu ? n : 0u;
        for (std::size_t i = 0; i < n; ++i) {
            out.on_gpu[i] = gpu ? 1u : 0u;
            if (gpu) {
                out.gpu_rank[i] = static_cast<std::int32_t>(i % static_cast<std::size_t>(world_size));
                out.t_gpu_us += gpu_compute_us_impl(cls, seeds_, gpu_base_override_us);
            } else {
                out.t_cpu_us += cpu_expert_us_impl(rows[i], cls, seeds_, cpu_base_override_us);
            }
        }
        if (gpu) {
            const double transfer = gpu_transfer_us_impl(cls, seeds_);
            out.t_gpu_us = std::max(out.t_gpu_us, transfer * static_cast<double>(n));
        }
        return out;
    };
    if (mode == DispatchMode::all_cpu) {
        return assign_all(false);
    }
    if (mode == DispatchMode::all_pcie) {
        return assign_all(true);
    }

    // Deterministic GPU-first order: descending routed rows, ties by expert ID (or input index).
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        if (rows[a] != rows[b]) {
            return rows[a] > rows[b];
        }
        if (!expert_ids.empty() && expert_ids[a] != expert_ids[b]) {
            return expert_ids[a] < expert_ids[b];
        }
        return a < b;
    });

    // Forced GPU experts stay in the GPU prefix; CPU-eligible experts are the suffix of `order`,
    // kept in the same order so a split takes the cheapest (smallest routed rows) experts on CPU.
    std::vector<std::size_t> eligible;
    eligible.reserve(n);
    for (const std::size_t idx : order) {
        const int m = rows[idx];
        const bool cpu_rows = m <= 4;
        const bool cpu_class = (cls == ExpertQuantClass::mxfp4) || h2d_saturated;
        if (cpu_rows && cpu_class) {
            eligible.push_back(idx);
        }
    }

    const double gpu_compute = gpu_compute_us_impl(cls, seeds_, gpu_base_override_us);
    const double gpu_transfer = gpu_transfer_us_impl(cls, seeds_);

    // Evaluating every split over the eligible suffix is linear in the expert count:
    // grow the CPU set from the cheapest eligible expert upward.
    double best_max = 0.0;
    std::size_t best_k = 0;
    double running_cpu = 0.0;
    for (std::size_t k = 0; k <= eligible.size(); ++k) {
        if (k > 0) {
            const std::size_t idx = eligible[eligible.size() - k];
            running_cpu += cpu_expert_us_impl(rows[idx], cls, seeds_, cpu_base_override_us);
        }
        const std::size_t gpu_count = n - k;
        const double t_gpu =
            std::max(gpu_compute * static_cast<double>(gpu_count), gpu_transfer * static_cast<double>(gpu_count));
        const double t_max = std::max(running_cpu, t_gpu);
        if (k == 0 || t_max < best_max - 1e-9) {
            best_max = t_max;
            best_k = k;
        }
    }

    out.on_gpu.assign(n, 1u);
    for (std::size_t j = 0; j < best_k; ++j) {
        out.on_gpu[eligible[eligible.size() - 1u - j]] = 0u;
    }
    out.cpu_experts = best_k;
    out.gpu_experts = n - best_k;
    out.t_cpu_us = 0.0;
    out.t_gpu_us = 0.0;
    std::size_t next_rank = 0u;
    for (const std::size_t idx : order) {
        if (out.on_gpu[idx] != 0u) {
            out.gpu_rank[idx] = static_cast<std::int32_t>(next_rank % static_cast<std::size_t>(world_size));
            ++next_rank;
            out.t_gpu_us += gpu_compute;
        } else {
            out.t_cpu_us += cpu_expert_us_impl(rows[idx], cls, seeds_, cpu_base_override_us);
        }
    }
    out.t_gpu_us = std::max(out.t_gpu_us, gpu_transfer * static_cast<double>(out.gpu_experts));
    return out;
}

LayerPlan::LayerPlan(int layers, int experts, const CostModelSeeds& seeds) :
    layers_(layers), experts_(experts), seeds_(seeds) {
    validate_seeds(seeds_);
    if (layers_ < 1 || experts_ < 1) {
        throw std::invalid_argument("LayerPlan: layers and experts must be positive");
    }
    ring_.resize(static_cast<std::size_t>(layers_));
    for (LayerState& state : ring_) {
        state.rows.assign(static_cast<std::size_t>(experts_), 0);
        state.cpu.reset();
        state.gpu.reset();
        state.h2d.reset();
        state.queue.reset();
        state.cpu_queue.reset();
    }
}

void LayerPlan::check_layer(int layer) const {
    if (layer < 0 || layer >= layers_) {
        throw std::out_of_range(
            "LayerPlan: layer " + std::to_string(layer) + " outside [0, " + std::to_string(layers_) + ")");
    }
}

std::vector<int> LayerPlan::zipf_prior_rows(int count, int active_rows, int picks_per_token) {
    std::vector<int> out(static_cast<std::size_t>(std::max(count, 0)), 1);
    if (count <= 0) {
        return out;
    }
    const int max_each = std::max(active_rows, 1);
    int expected = count;
    if (active_rows > 0 && picks_per_token > 0) {
        const long long picks = static_cast<long long>(active_rows) * static_cast<long long>(picks_per_token);
        expected = static_cast<int>(std::min<long long>(picks, static_cast<long long>(count) * max_each));
    }
    expected = std::max(expected, count);
    double total_weight = 0.0;
    for (int r = 0; r < count; ++r) {
        total_weight += 1.0 / static_cast<double>(r + 1);
    }
    std::vector<int>& rows = out;
    long long assigned = 0;
    for (int r = 0; r < count; ++r) {
        const double w = 1.0 / static_cast<double>(r + 1);
        int m = static_cast<int>(std::llround(static_cast<double>(expected) * w / total_weight));
        m = std::clamp(m, 1, max_each);
        rows[static_cast<std::size_t>(r)] = m;
        assigned += m;
    }
    // Clip the total to the layer's expected routed rows/picks, keeping at least one row per expert.
    for (int r = count - 1; assigned > expected && r >= 0; --r) {
        int& m = rows[static_cast<std::size_t>(r)];
        while (assigned > expected && m > 1) {
            --m;
            --assigned;
        }
    }
    return out;
}

void LayerPlan::observe(
    int layer,
    std::span<const int> rows,
    double cpu_service_us,
    double gpu_service_us,
    double h2d_service_us,
    double h2d_queue_us,
    double cpu_queue_us) {
    check_layer(layer);
    if (rows.size() != static_cast<std::size_t>(experts_)) {
        throw std::invalid_argument("LayerPlan::observe: rows size must equal experts");
    }
    LayerState& state = ring_[static_cast<std::size_t>(layer)];
    state.rows.assign(rows.begin(), rows.end());
    state.observed = true;
    (void)state.cpu.observe(cpu_service_us);
    (void)state.gpu.observe(gpu_service_us);
    (void)state.h2d.observe(h2d_service_us);
    (void)state.queue.observe(h2d_queue_us);
    (void)state.cpu_queue.observe(cpu_queue_us);
}

void LayerPlan::observe(
    int layer,
    std::span<const std::int32_t> experts,
    std::span<const int> rows,
    double cpu_service_us,
    double gpu_service_us,
    double h2d_service_us,
    double h2d_queue_us,
    double cpu_queue_us) {
    check_layer(layer);
    if (experts.size() != rows.size()) {
        throw std::invalid_argument("LayerPlan::observe: experts and rows must have equal size");
    }
    LayerState& state = ring_[static_cast<std::size_t>(layer)];
    std::fill(state.rows.begin(), state.rows.end(), 0);
    for (std::size_t i = 0; i < experts.size(); ++i) {
        if (experts[i] < 0 || experts[i] >= experts_) {
            throw std::out_of_range("LayerPlan::observe: expert out of range");
        }
        state.rows[static_cast<std::size_t>(experts[i])] = rows[i];
    }
    state.observed = true;
    (void)state.cpu.observe(cpu_service_us);
    (void)state.gpu.observe(gpu_service_us);
    (void)state.h2d.observe(h2d_service_us);
    (void)state.queue.observe(h2d_queue_us);
    (void)state.cpu_queue.observe(cpu_queue_us);
}

bool LayerPlan::observed(int layer) const {
    check_layer(layer);
    return ring_[static_cast<std::size_t>(layer)].observed;
}

const CostFilter& LayerPlan::cpu_service_filter(int layer) const {
    check_layer(layer);
    return ring_[static_cast<std::size_t>(layer)].cpu;
}

const CostFilter& LayerPlan::gpu_service_filter(int layer) const {
    check_layer(layer);
    return ring_[static_cast<std::size_t>(layer)].gpu;
}

const CostFilter& LayerPlan::h2d_service_filter(int layer) const {
    check_layer(layer);
    return ring_[static_cast<std::size_t>(layer)].h2d;
}

const QueuePredictor& LayerPlan::queue_predictor(int layer) const {
    check_layer(layer);
    return ring_[static_cast<std::size_t>(layer)].queue;
}

const QueuePredictor& LayerPlan::cpu_queue_predictor(int layer) const {
    check_layer(layer);
    return ring_[static_cast<std::size_t>(layer)].cpu_queue;
}

SplitPlan LayerPlan::plan(
    int layer,
    std::span<const int32_t> experts,
    std::span<const int> rows,
    ExpertQuantClass cls,
    DispatchMode mode,
    bool h2d_saturated,
    int active_rows,
    int picks_per_token,
    int world_size) const {
    check_layer(layer);
    if (!rows.empty() && rows.size() != experts.size()) {
        throw std::invalid_argument("LayerPlan::plan: rows size must match experts (or be empty)");
    }
    for (const std::int32_t e : experts) {
        if (e < 0 || e >= experts_) {
            throw std::out_of_range("LayerPlan::plan: expert out of range");
        }
    }
    const LayerState& state = ring_[static_cast<std::size_t>(layer)];

    std::vector<int> resolved(experts.size(), 0);
    if (!rows.empty()) {
        resolved.assign(rows.begin(), rows.end());
    } else {
        std::vector<int> prior;
        bool need_prior = false;
        for (std::size_t i = 0; i < experts.size(); ++i) {
            const int e = experts[i];
            if (state.observed && state.rows[static_cast<std::size_t>(e)] > 0) {
                resolved[i] = state.rows[static_cast<std::size_t>(e)];
            } else {
                need_prior = true;
                break;
            }
        }
        if (need_prior) {
            prior = zipf_prior_rows(static_cast<int>(experts.size()), active_rows, picks_per_token);
            for (std::size_t i = 0; i < experts.size(); ++i) {
                const int e = experts[i];
                if (state.observed && state.rows[static_cast<std::size_t>(e)] > 0) {
                    resolved[i] = state.rows[static_cast<std::size_t>(e)];
                } else {
                    resolved[i] = prior[i];
                }
            }
        }
    }

    const double cpu_override = state.cpu.value() > 0.0 ? state.cpu.value() : 0.0;
    const double gpu_override = state.gpu.value() > 0.0 ? state.gpu.value() : 0.0;
    const MinimaxSplitter splitter(seeds_);
    return splitter.split(resolved, experts, cls, mode, h2d_saturated, world_size, cpu_override, gpu_override);
}

}  // namespace amiom::moe
