// SPDX-License-Identifier: Apache-2.0

// Internal layout helpers for LoanedSlotPool.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "amiom/model/weights.hpp"
#include "amiom/shape.hpp"

namespace amiom::cache::detail {

struct LoanedLayout {
    std::array<std::size_t, 3> slice_bytes{0, 0, 0};
    std::array<std::size_t, 3> matrix_offsets{0, 0, 0};
    std::array<Shape, 3> pool_shapes{};
    std::size_t total_bytes = 0;
};

[[nodiscard]] LoanedLayout compute_loaned_layout(
    std::int32_t num_slots,
    const model::LayerExpertFormat& fmt,
    const std::array<Shape, 3>& per_expert_shapes,
    std::size_t alignment);

}  // namespace amiom::cache::detail
