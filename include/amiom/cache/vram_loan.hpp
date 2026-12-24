// SPDX-License-Identifier: Apache-2.0

// Dynamic vram_loan (VRAM-LOAN): loans GraphRunner's idle per-rank prefill-scratch VRAM tail as extra
// decode Expert Cache slots under softer eviction thresholds and yields it deterministically before prefill.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace amiom {
class DeviceBuffer;
namespace model {
class PrefillScratchLease;
}
namespace placement {
class Policy;
}
}  // namespace amiom

namespace amiom::cache {

class ExpertCache;

struct VramLoanConfig {
    bool enabled = true;
    float hysteresis = 1.35f;
    float min_gain = 1.5f;
    std::size_t min_loan_bytes_per_rank = std::size_t{64} * 1024 * 1024;
};

struct VramLoanStats {
    std::uint64_t acquire_count = 0;
    std::uint64_t yield_count = 0;
    double last_yield_ms = 0.0;
    double max_yield_ms = 0.0;
    std::size_t active_loaned_slots = 0;
    std::size_t peak_loaned_slots = 0;
    std::size_t peak_loaned_bytes = 0;
};

class VramLoanManager {
public:
    explicit VramLoanManager(VramLoanConfig cfg = {});
    ~VramLoanManager();

    VramLoanManager(const VramLoanManager&) = delete;
    VramLoanManager& operator=(const VramLoanManager&) = delete;

    bool acquire_for_decode(model::PrefillScratchLease& lease, ExpertCache& expert_cache, placement::Policy& policy);
    // Step-barrier yield: drains loaned Promotions (writes must be unpaused, see ExpertCache::drain_loaned_promotions),
    // syncs streams, clears loaned capacity, detaches the pool, frees loaned buffers, then reacquires prefill scratch.
    // A throwing callback still leaves the manager inactive; cleanup retries any unfinished drain before detaching or
    // freeing the pool, clears loaned capacity, and restores the lease unless reacquire itself threw (then it stays
    // Released). The caller can retry from the inactive manager once the error condition clears.
    void yield_before_prefill(model::PrefillScratchLease& lease, ExpertCache& expert_cache, placement::Policy& policy);

    [[nodiscard]] bool is_active() const noexcept;
    [[nodiscard]] std::size_t loaned_slots_total() const noexcept;
    [[nodiscard]] const VramLoanStats& stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace amiom::cache
