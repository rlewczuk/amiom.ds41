// SPDX-License-Identifier: Apache-2.0

#include "cache/vram_loan.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "amiom/buffer.hpp"
#include "amiom/cache/expert_cache.hpp"
#include "amiom/dtype.hpp"
#include "cache/loaned_slot_pool.hpp"
#include "amiom/model/graph_runner.hpp"
#include "amiom/placement/policy.hpp"

namespace amiom::cache {

namespace detail {

namespace {

void validate_config(const VramLoanConfig& cfg) {
    if (!(cfg.hysteresis >= 1.0f) || !std::isfinite(cfg.hysteresis)) {
        throw std::invalid_argument("VramLoanManager: hysteresis must be finite and >= 1.0");
    }
    if (!(cfg.min_gain >= 0.0f) || !std::isfinite(cfg.min_gain)) {
        throw std::invalid_argument("VramLoanManager: min_gain must be finite and >= 0.0");
    }
}

[[nodiscard]] Shape per_expert_shape(const Tensor& tensor, int rank, int layer, const char* matrix_name) {
    if (tensor.shape().rank() != 3u) {
        throw std::invalid_argument(
            "VramLoanManager: missing pool geometry at rank " + std::to_string(rank) + " layer " +
            std::to_string(layer) + " matrix " + matrix_name);
    }
    const auto dims = tensor.shape().dims();
    std::vector<std::size_t> inner(dims.begin() + 1, dims.end());
    if (inner[0] == 0u || inner[1] == 0u) {
        throw std::invalid_argument(
            "VramLoanManager: missing pool geometry at rank " + std::to_string(rank) + " layer " +
            std::to_string(layer) + " matrix " + matrix_name);
    }
    return Shape(std::move(inner));
}

[[nodiscard]] std::vector<LoanRankSpec> build_rank_specs(
    const model::ExpertSlotTable& table, const model::PrefillScratchLease& lease, const LoanedSlotPool& pool) {
    if (table.world_size != pool.world_size() || table.num_layers != pool.num_layers() ||
        table.num_experts != pool.num_experts()) {
        throw std::invalid_argument("VramLoanManager: slot table geometry does not match LoanedSlotPool");
    }
    if (table.num_layers <= 0 || table.num_experts <= 0) {
        throw std::invalid_argument("VramLoanManager: missing pool geometry (empty layers or experts)");
    }
    if (table.layer_formats.size() != static_cast<std::size_t>(table.num_layers)) {
        throw std::invalid_argument("VramLoanManager: missing layer formats");
    }
    if (table.pools.size() != static_cast<std::size_t>(table.world_size)) {
        throw std::invalid_argument("VramLoanManager: missing pool geometry");
    }

    std::vector<LoanRankSpec> specs(static_cast<std::size_t>(table.world_size));
    for (int r = 0; r < table.world_size; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        if (table.pools[ru].size() != static_cast<std::size_t>(table.num_layers)) {
            throw std::invalid_argument("VramLoanManager: missing pool geometry at rank " + std::to_string(r));
        }
        LoanRankSpec& spec = specs[ru];
        spec.tail_bytes = lease.tail_bytes(r);
        spec.formats.reserve(static_cast<std::size_t>(table.num_layers));
        spec.shapes.reserve(static_cast<std::size_t>(table.num_layers));
        for (int l = 0; l < table.num_layers; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            const model::ExpertSlotTable::RankLayerPool& rank_pool = table.pools[ru][lu];
            spec.formats.push_back(table.layer_formats[lu]);
            spec.shapes.push_back(
                {per_expert_shape(rank_pool.w1, r, l, "w1"),
                 per_expert_shape(rank_pool.w3, r, l, "w3"),
                 per_expert_shape(rank_pool.w2, r, l, "w2")});
        }
    }
    return specs;
}

}  // namespace

LoanLifecycle::LoanLifecycle(const VramLoanConfig& cfg) : config_(cfg) { validate_config(config_); }

bool LoanLifecycle::activate(std::size_t slots, std::size_t tail_bytes) {
    if (active_) {
        return false;
    }
    active_ = true;
    ++stats_.acquire_count;
    stats_.active_loaned_slots = slots;
    stats_.peak_loaned_slots = std::max(stats_.peak_loaned_slots, slots);
    stats_.peak_loaned_bytes = std::max(stats_.peak_loaned_bytes, tail_bytes);
    return true;
}

bool LoanLifecycle::deactivate(double elapsed_ms) {
    if (!active_) {
        return false;
    }
    active_ = false;
    ++stats_.yield_count;
    stats_.last_yield_ms = elapsed_ms;
    stats_.max_yield_ms = std::max(stats_.max_yield_ms, elapsed_ms);
    stats_.active_loaned_slots = 0u;
    return true;
}

LoanPlan plan_loan(std::span<const LoanRankSpec> ranks, std::size_t min_loan_bytes_per_rank) {
    LoanPlan out;
    out.slots_per_rank.assign(ranks.size(), 0);
    if (ranks.empty()) {
        return out;
    }
    const std::size_t layers = ranks.front().formats.size();
    if (layers == 0u) {
        throw std::invalid_argument("plan_loan: each rank needs at least one layer");
    }
    for (std::size_t r = 0; r < ranks.size(); ++r) {
        const LoanRankSpec& spec = ranks[r];
        if (spec.formats.size() != layers || spec.shapes.size() != layers) {
            throw std::invalid_argument("plan_loan: rank " + std::to_string(r) + " layer format/shape mismatch");
        }
        if (spec.tail_bytes < min_loan_bytes_per_rank) {
            return out;
        }
    }

    auto fits = [&](const LoanRankSpec& spec, std::int32_t slots, std::size_t& used_bytes) -> bool {
        std::size_t total = 0u;
        for (std::size_t l = 0u; l < layers; ++l) {
            const std::size_t bytes =
                compute_loaned_layout(slots, spec.formats[l], spec.shapes[l], LoanedSlotPool::kMatrixAlignment)
                    .total_bytes;
            if (bytes > spec.tail_bytes || total > spec.tail_bytes - bytes) {
                return false;
            }
            total += bytes;
        }
        used_bytes = total;
        return true;
    };

    std::vector<std::int32_t> per_rank(ranks.size(), 0);
    std::vector<std::size_t> per_rank_bytes(ranks.size(), 0u);
    for (std::size_t r = 0u; r < ranks.size(); ++r) {
        const LoanRankSpec& spec = ranks[r];
        std::size_t used = 0u;
        if (!fits(spec, 1, used)) {
            return out;  // all-zero plan when any rank cannot fit one expert
        }
        std::int32_t lo = 1;
        std::int32_t hi = 2;
        bool hi_fits = fits(spec, hi, used);
        while (hi_fits && hi < std::numeric_limits<std::int32_t>::max()) {
            lo = hi;
            hi = (hi > std::numeric_limits<std::int32_t>::max() / 2) ? std::numeric_limits<std::int32_t>::max()
                                                                     : static_cast<std::int32_t>(hi * 2);
            hi_fits = fits(spec, hi, used);
        }
        if (hi_fits) {
            lo = hi;
            (void)fits(spec, lo, used);
        } else {
            std::int32_t left = lo + 1;
            std::int32_t right = hi - 1;
            while (left <= right) {
                const std::int32_t mid = left + (right - left) / 2;
                if (fits(spec, mid, used)) {
                    lo = mid;
                    left = mid + 1;
                } else {
                    right = mid - 1;
                }
            }
            (void)fits(spec, lo, used);
        }
        per_rank[r] = lo;
        per_rank_bytes[r] = used;
    }

    out.slots_per_rank = per_rank;
    out.layer_offsets.resize(ranks.size());
    for (std::size_t r = 0u; r < ranks.size(); ++r) {
        out.layer_offsets[r].resize(layers);
        std::size_t offset = 0u;
        for (std::size_t l = 0u; l < layers; ++l) {
            out.layer_offsets[r][l] = offset;
            offset += compute_loaned_layout(
                          per_rank[r], ranks[r].formats[l], ranks[r].shapes[l], LoanedSlotPool::kMatrixAlignment)
                          .total_bytes;
        }
        out.total_bytes += per_rank_bytes[r];
        out.total_slots += static_cast<std::size_t>(per_rank[r]) * layers;
    }
    return out;
}

}  // namespace detail

struct VramLoanManager::Impl {
    explicit Impl(VramLoanConfig c) : cfg(c), life(c) {}

    VramLoanConfig cfg;
    detail::LoanLifecycle life;
    std::vector<std::shared_ptr<DeviceBuffer>> buffers;
};

VramLoanManager::VramLoanManager(VramLoanConfig cfg) : impl_(std::make_unique<Impl>(cfg)) {}

VramLoanManager::~VramLoanManager() = default;

bool VramLoanManager::acquire_for_decode(
    model::PrefillScratchLease& lease, ExpertCache& expert_cache, placement::Policy& policy) {
    Impl& m = *impl_;
    if (m.life.is_active()) {
        return true;
    }
    if (!m.cfg.enabled) {
        return false;
    }

    LoanedSlotPool& pool = expert_cache.loaned_pool();
    const model::ExpertSlotTable& table = expert_cache.slot_table();
    const int world = pool.world_size();
    if (lease.world_size() != world || table.world_size != world) {
        throw std::invalid_argument(
            "VramLoanManager: lease/slot-table rank count mismatch (lease " + std::to_string(lease.world_size()) +
            ", cache " + std::to_string(world) + ", table " + std::to_string(table.world_size) + ")");
    }
    if (lease.is_released()) {
        throw std::logic_error("VramLoanManager: acquire_for_decode called with a Released PrefillScratchLease");
    }
    for (int r = 0; r < world; ++r) {
        if (lease.tail_bytes(r) < m.cfg.min_loan_bytes_per_rank) {
            return false;
        }
    }
    for (int r = 0; r < world; ++r) {
        if (lease.tail_span(r).device == nullptr) {
            throw std::invalid_argument(
                "VramLoanManager: tail span for rank " + std::to_string(r) + " has a null Device");
        }
    }
    // A yield whose drain could not complete leaves the inactive manager with the loaned pool still attached
    // (so pending loaned workers keep valid views): drain/retire that residual pool before attaching a fresh loan.
    bool residual_pool = false;
    for (int r = 0; r < world && !residual_pool; ++r) {
        for (int l = 0; l < table.num_layers; ++l) {
            if (pool.slot_count(r, l) > 0) {
                residual_pool = true;
                break;
            }
        }
    }
    if (residual_pool) {
        (void)expert_cache.drain_loaned_promotions();
        expert_cache.detach_loaned_pool();
        m.buffers.clear();
    }

    const std::vector<detail::LoanRankSpec> specs = detail::build_rank_specs(table, lease, pool);
    const detail::LoanPlan plan = detail::plan_loan(specs, m.cfg.min_loan_bytes_per_rank);
    if (plan.empty()) {
        return false;
    }

    lease.release_prefill_scratch();
    std::vector<std::shared_ptr<DeviceBuffer>> buffers;
    buffers.reserve(static_cast<std::size_t>(world));
    try {
        for (int r = 0; r < world; ++r) {
            auto buffer = lease.allocate_loan_buffer(r);
            if (!buffer) {
                throw std::invalid_argument(
                    "VramLoanManager: allocate_loan_buffer returned null for rank " + std::to_string(r));
            }
            buffers.push_back(std::move(buffer));
        }
        for (int r = 0; r < world; ++r) {
            const auto ru = static_cast<std::size_t>(r);
            for (int l = 0; l < table.num_layers; ++l) {
                const auto lu = static_cast<std::size_t>(l);
                pool.attach(
                    r,
                    l,
                    buffers[ru],
                    plan.layer_offsets[ru][lu],
                    plan.slots_per_rank[ru],
                    specs[ru].formats[lu],
                    specs[ru].shapes[lu]);
            }
        }
        std::vector<std::vector<std::int32_t>> capacity(
            static_cast<std::size_t>(world), std::vector<std::int32_t>(static_cast<std::size_t>(table.num_layers), 0));
        for (int r = 0; r < world; ++r) {
            std::fill(
                capacity[static_cast<std::size_t>(r)].begin(),
                capacity[static_cast<std::size_t>(r)].end(),
                plan.slots_per_rank[static_cast<std::size_t>(r)]);
        }
        policy.set_loaned_capacity(capacity, m.cfg.hysteresis, m.cfg.min_gain);
    } catch (...) {
        try {
            pool.detach_all();
        } catch (...) {  // NOLINT(bugprone-empty-catch) -- rollback cleanup while propagating original exception
        }
        buffers.clear();
        try {
            lease.reacquire_prefill_scratch();
        } catch (...) {  // NOLINT(bugprone-empty-catch) -- rollback cleanup while propagating original exception
        }
        throw;
    }

    m.buffers = std::move(buffers);
    std::size_t tail_sum = 0u;
    for (int r = 0; r < world; ++r) {
        tail_sum += lease.tail_bytes(r);
    }
    (void)m.life.activate(plan.total_slots, tail_sum);
    return true;
}

void VramLoanManager::yield_before_prefill(
    model::PrefillScratchLease& lease, ExpertCache& expert_cache, placement::Policy& policy) {
    Impl& m = *impl_;
    if (!m.life.is_active()) {
        return;
    }
    bool drain_completed = false;
    bool policy_cleared = false;
    bool pool_detached = false;
    bool buffers_released = false;
    bool reacquire_attempted = false;
    try {
        (void)m.life.yield(
            [&] {
                (void)expert_cache.drain_loaned_promotions();
                drain_completed = true;
            },
            [&] {
                for (const model::PrefillTailSpan& span : lease.tail_spans()) {
                    span.device->compute_stream().synchronize();
                    span.device->transfer_stream().synchronize();
                }
            },
            [&] {
                policy.set_loaned_capacity(
                    std::span<const std::vector<std::int32_t>>{}, m.cfg.hysteresis, m.cfg.min_gain);
                policy_cleared = true;
            },
            [&] {
                expert_cache.detach_loaned_pool();
                pool_detached = true;
            },
            [&] {
                m.buffers.clear();
                buffers_released = true;
            },
            [&] {
                reacquire_attempted = true;
                lease.reacquire_prefill_scratch();
            });
    } catch (...) {
        // Leave an inactive manager consistent if a callback throws: retry any unfinished drain so pending
        // loaned Promotions cannot keep writing into the pool, and only detach/free the pool once drained.
        if (!drain_completed) {
            try {
                (void)expert_cache.drain_loaned_promotions();
                drain_completed = true;
            } catch (...) {  // NOLINT(bugprone-empty-catch) -- rollback cleanup while propagating original exception
            }
        }
        if (!policy_cleared) {
            try {
                policy.set_loaned_capacity(
                    std::span<const std::vector<std::int32_t>>{}, m.cfg.hysteresis, m.cfg.min_gain);
            } catch (...) {  // NOLINT(bugprone-empty-catch) -- rollback cleanup while propagating original exception
            }
        }
        if (drain_completed) {
            if (!pool_detached) {
                try {
                    expert_cache.detach_loaned_pool();
                } catch (...) {  // NOLINT(bugprone-empty-catch) -- rollback cleanup
                }
            }
            if (!buffers_released) {
                m.buffers.clear();
            }
        }
        if (!reacquire_attempted) {
            // Restore the lease after a pre-reacquire callback throw so the caller can retry; if reacquire itself
            // threw, keep the lease Released and propagate the original exception.
            try {
                lease.reacquire_prefill_scratch();
            } catch (...) {  // NOLINT(bugprone-empty-catch) -- rollback cleanup while propagating original exception
            }
        }
        throw;
    }
}

bool VramLoanManager::is_active() const noexcept { return impl_->life.is_active(); }

std::size_t VramLoanManager::loaned_slots_total() const noexcept { return impl_->life.stats().active_loaned_slots; }

const VramLoanStats& VramLoanManager::stats() const noexcept { return impl_->life.stats(); }

}  // namespace amiom::cache
