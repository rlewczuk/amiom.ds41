// SPDX-License-Identifier: Apache-2.0

// Internal helpers for ThpPinnedPool exposed to host unit tests.

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <istream>
#include <utility>

namespace amiom::hostcache::detail {

inline constexpr std::size_t kPageSize = 4096;
inline constexpr std::size_t kHugePageSize = 2ULL << 20;

struct CollapseResult {
    std::uint32_t chunks_ok = 0;
    std::uint32_t chunks_failed = 0;
    bool operator==(const CollapseResult&) const = default;
};

struct CollapseRetryPolicy {
    int max_transient_retries = 6;
    std::chrono::milliseconds initial_backoff{50};
    std::chrono::milliseconds max_backoff{1000};
};

// Returns true for transient MADV_COLLAPSE errors (EAGAIN, EBUSY, ENOMEM) where a short backoff
// lets kswapd/kcompactd reclaim clean page cache and compact 2 MiB huge pages.
[[nodiscard]] bool is_transient_collapse_errno(int err) noexcept;

// Collapses [base, base + total_bytes) in chunk_bytes chunks using `collapse_fn(addr, len)`
// (which returns 0 on success or a positive errno on failure) and `sleep_fn(delay)` between
// transient retries. EINTR retries immediately without sleeping or consuming max_transient_retries.
[[nodiscard]] CollapseResult collapse_region(
    std::byte* base,
    std::size_t total_bytes,
    std::size_t chunk_bytes,
    const std::function<int(void*, std::size_t)>& collapse_fn,
    const std::function<void(std::chrono::milliseconds)>& sleep_fn,
    CollapseRetryPolicy policy = {});

// Throws std::runtime_error if full THP coverage was not achieved before hipHostRegister.
void validate_full_thp(std::size_t mapped_bytes, std::size_t anon_huge_bytes, std::uint32_t collapse_chunks_failed);

// Rounds [offset, offset + len) inward to whole 2 MiB THP pages without crossing outside the range.
// Returns {0, 0} if no full 2 MiB page fits strictly within [offset, offset + len).
[[nodiscard]] std::pair<std::size_t, std::size_t> align_inward_2m(std::size_t offset, std::size_t len) noexcept;

// Parses a Linux smaps stream and sums AnonHugePages overlapping [range_start, range_end),
// capped per VMA by the overlap size and in total by (range_end - range_start).
[[nodiscard]] std::size_t parse_smaps_anon_huge(
    std::istream& smaps, std::uintptr_t range_start, std::uintptr_t range_end);

}  // namespace amiom::hostcache::detail
