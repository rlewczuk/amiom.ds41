// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

inline constexpr std::int32_t kSkipRow = -1;

[[nodiscard]] Tensor row_write(
    const Tensor& src,
    const Tensor& row_ids,
    std::size_t dst_rows,
    std::int64_t row_offset = 0,
    Stream* stream = nullptr);

void row_write(
    const Tensor& src, const Tensor& row_ids, Tensor& dst, std::int64_t row_offset = 0, Stream* stream = nullptr);

}  // namespace amiom::ops
