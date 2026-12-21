// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>

#include "amiom/device.hpp"
#include "amiom/model/dspark_ring.hpp"

namespace amiom::model::detail {

void validate_dspark_ring_config(
    const DsparkConfig& dspark_cfg, std::span<Device* const> devices, const DsparkRingConfig& ring_cfg);

[[nodiscard]] DsparkSessionCursor advance_cursor(
    const DsparkSessionCursor& old_cursor, std::int64_t start_pos, std::int32_t row_count, int window_size);

[[nodiscard]] DsparkSessionCursor rollback_cursor(const DsparkSessionCursor& cursor, std::int64_t new_committed_pos);

[[nodiscard]] DsparkSessionCursor invalidate_cursor(const DsparkSessionCursor& cursor);

}  // namespace amiom::model::detail
