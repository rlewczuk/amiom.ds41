// SPDX-License-Identifier: Apache-2.0

// Internal helpers for ThpPinnedPool exposed to host unit tests.

#pragma once

#include <cstddef>
#include <cstdint>
#include <istream>
#include <utility>

namespace amiom::hostcache::detail {

inline constexpr std::size_t kPageSize = 4096;
inline constexpr std::size_t kHugePageSize = 2ULL << 20;

// Rounds [offset, offset + len) inward to whole 2 MiB THP pages without crossing outside the range.
// Returns {0, 0} if no full 2 MiB page fits strictly within [offset, offset + len).
[[nodiscard]] std::pair<std::size_t, std::size_t> align_inward_2m(std::size_t offset, std::size_t len) noexcept;

// Parses a Linux smaps stream and sums AnonHugePages overlapping [range_start, range_end),
// capped per VMA by the overlap size and in total by (range_end - range_start).
[[nodiscard]] std::size_t parse_smaps_anon_huge(
    std::istream& smaps, std::uintptr_t range_start, std::uintptr_t range_end);

}  // namespace amiom::hostcache::detail
