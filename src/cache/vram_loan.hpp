// SPDX-License-Identifier: Apache-2.0

// Pure host-testable carving math and yield lifecycle for VRAM-LOAN.

#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "amiom/cache/loaned_slot_pool.hpp"
#include "amiom/cache/vram_loan.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/shape.hpp"

namespace amiom::cache::detail {

struct LoanRankSpec {
    std::size_t tail_bytes = 0;
    std::vector<model::LayerExpertFormat> formats;
    std::vector<std::array<Shape, 3>> shapes;
};

struct LoanPlan {
    std::vector<std::int32_t> slots_per_rank;
    std::vector<std::vector<std::size_t>> layer_offsets;
    std::size_t total_slots = 0;
    std::size_t total_bytes = 0;

    [[nodiscard]] bool empty() const noexcept { return total_slots == 0u; }
};

// Chooses the largest uniform E_r >= 1 per rank whose sequential 256 B-aligned per-layer layouts fit tail_r,
// returning an all-zero plan when any rank is below min_loan_bytes_per_rank or cannot fit one expert.
[[nodiscard]] LoanPlan plan_loan(std::span<const LoanRankSpec> ranks, std::size_t min_loan_bytes_per_rank);

// Active-state idempotency, statistics/timers, and the exact yield callback order.
class LoanLifecycle {
public:
    explicit LoanLifecycle(const VramLoanConfig& cfg = {});

    [[nodiscard]] const VramLoanConfig& config() const noexcept { return config_; }
    [[nodiscard]] bool is_active() const noexcept { return active_; }

    // Returns false without changing statistics when already active.
    bool activate(std::size_t slots, std::size_t tail_bytes);
    // Returns false without changing statistics when inactive.
    bool deactivate(double elapsed_ms);

    template <class Drain, class Sync, class ClearPolicy, class Detach, class ReleaseBuffers, class Reacquire>
    bool yield(
        Drain&& drain,
        Sync&& sync,
        ClearPolicy&& clear_policy,
        Detach&& detach,
        ReleaseBuffers&& release_buffers,
        Reacquire&& reacquire) {
        if (!active_) {
            return false;
        }
        const auto start = std::chrono::steady_clock::now();
        auto elapsed_ms = [&] {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        };
        try {
            drain();
            sync();
            clear_policy();
            detach();
            release_buffers();
            reacquire();
        } catch (...) {
            // An exception during any callback must still deactivate: the loaned resources may already be
            // detached/freed while the lease waits for reacquire. The manager cleans up and restores the lease
            // before rethrowing unless the reacquire callback itself threw.
            (void)deactivate(elapsed_ms());
            throw;
        }
        (void)deactivate(elapsed_ms());
        return true;
    }

    [[nodiscard]] const VramLoanStats& stats() const noexcept { return stats_; }

private:
    VramLoanConfig config_{};
    VramLoanStats stats_{};
    bool active_ = false;
};

}  // namespace amiom::cache::detail
