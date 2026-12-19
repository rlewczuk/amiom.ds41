// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

#include "amiom/dtype.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

// 4-stream F32 mean: streams [R, 4, D] (F32) -> out [R, D] (BF16 or F32)
[[nodiscard]] Tensor stream_mean(const Tensor& streams, DataType out_dtype = DataType::BF16, Stream* stream = nullptr);
void stream_mean(const Tensor& streams, Tensor& out, Stream* stream = nullptr);

// Strided/offset slice write into [R, out_cols] (e.g. DSpark L37-39 tap buffer [R, 3*5120]):
// writes row r into out[r, out_col_offset .. out_col_offset + D - 1]
void stream_mean(const Tensor& streams, Tensor& out, std::size_t out_col_offset, Stream* stream = nullptr);

// Embed-to-4-stream exact replicate: embed [R, D] (BF16 or F32) -> streams [R, 4, D] (F32)
[[nodiscard]] Tensor stream_expand(const Tensor& embed, Stream* stream = nullptr);
void stream_expand(const Tensor& embed, Tensor& out, Stream* stream = nullptr);

}  // namespace amiom::ops
