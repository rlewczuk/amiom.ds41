// SPDX-License-Identifier: Apache-2.0

// Internal header for RowCache (public declaration lives in include/amiom/engram/streamer.hpp).

#pragma once

#include <cstddef>

#include "amiom/engram/streamer.hpp"

namespace amiom::engram::detail {

struct RowCacheLayout {
    std::size_t num_sets = 0;
    std::size_t capacity_entries = 0;
    std::size_t cms_width = 0;
    std::size_t cms_reset_interval = 64;
    std::size_t bytes_used = 0;
};

[[nodiscard]] RowCacheLayout compute_row_cache_layout(std::size_t budget_bytes, std::size_t max_row_bytes);

}  // namespace amiom::engram::detail
