// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

inline constexpr std::int32_t kCompressorSkip = -1;

[[nodiscard]] Tensor compressor_pool(
    const Tensor& kv,
    const Tensor& score,
    Tensor& state,
    const Tensor& partner_batch_row,
    const Tensor& partner_state_slot,
    const Tensor& write_state_slot,
    DataType out_dtype = DataType::BF16,
    Stream* stream = nullptr);

void compressor_pool(
    const Tensor& kv,
    const Tensor& score,
    Tensor& state,
    const Tensor& partner_batch_row,
    const Tensor& partner_state_slot,
    const Tensor& write_state_slot,
    Tensor& out,
    Stream* stream = nullptr);

}  // namespace amiom::ops
