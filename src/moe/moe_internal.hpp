// SPDX-License-Identifier: Apache-2.0

// Internal helpers shared by the hybrid Cold Expert dispatcher and the double-buffered prefill executor.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#include "amiom/moe/moe_shape.hpp"
#include "amiom/ops/moe_ggml_quants.hpp"
#include "amiom/ops/moe_mxfp4.hpp"
#include "amiom/ops/stream_mean.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "amiom/model/weights.hpp"

namespace amiom::moe::detail {

inline constexpr std::size_t kCastTileRows = 64u;

[[nodiscard]] inline bool all_mxfp4(const model::LayerExpertFormat& fmt) {
    return fmt.matrix_dtypes[0] == DataType::MXFP4 && fmt.matrix_dtypes[1] == DataType::MXFP4 &&
           fmt.matrix_dtypes[2] == DataType::MXFP4;
}

[[nodiscard]] inline std::array<Shape, 3> expert_shapes(const MoeShape& shape) {
    return {
        Shape{static_cast<std::size_t>(shape.inter), static_cast<std::size_t>(shape.dim)},
        Shape{static_cast<std::size_t>(shape.inter), static_cast<std::size_t>(shape.dim)},
        Shape{static_cast<std::size_t>(shape.dim), static_cast<std::size_t>(shape.inter)}};
}

inline void validate_expert_format(std::string_view who, const model::LayerExpertFormat& fmt, const MoeShape& shape) {
    const auto shapes = expert_shapes(shape);
    for (std::size_t m = 0; m < 3u; ++m) {
        const std::size_t expected = byte_size(fmt.matrix_dtypes[m], shapes[m]);
        if (fmt.matrix_slice_bytes[m] == 0u || fmt.matrix_slice_bytes[m] != expected) {
            throw std::invalid_argument(
                std::string(who) + ": layer format matrix " + std::to_string(m) + " slice bytes (" +
                std::to_string(fmt.matrix_slice_bytes[m]) + ") do not match dtype/shape byte size (" +
                std::to_string(expected) + ")");
        }
    }
}

// Casts an F32 accumulation [rows, dim] directly into the BF16 output [rows, dim] in tiles through the
// stream_mean expansion kernel (the shared F32 -> BF16 RNE cast path).
inline void cast_f32_to_bf16(
    const Tensor& accum_view,
    Tensor& cast_expand,
    Tensor& out,
    std::size_t rows,
    std::size_t dim,
    std::size_t cast_rows,
    Stream& comp) {
    for (std::size_t row = 0u; row < rows; row += cast_rows) {
        const std::size_t cnt = std::min(cast_rows, rows - row);
        Tensor src_tile = accum_view.view(row * dim * sizeof(float), Shape{cnt, dim}, DataType::F32);
        Tensor exp_tile = cast_expand.view(0u, Shape{cnt, 4u, dim}, DataType::F32);
        Tensor dst_tile = out.view(row * dim * sizeof(std::uint16_t), Shape{cnt, dim}, DataType::BF16);
        ops::stream_expand(src_tile, exp_tile, &comp);
        ops::stream_mean(exp_tile, dst_tile, &comp);
    }
}

// Launches the per-format routed-expert MoE op (MXFP4 or registered GGML quant) on `stream`.
inline void launch_moe(
    const MoeShape& shape,
    const model::LayerExpertFormat& fmt,
    const Tensor& x,
    const Tensor& w1,
    const Tensor& w3,
    const Tensor& w2,
    const Tensor& picks,
    const Tensor& weights,
    Tensor& tmp,
    Tensor& scratch,
    std::size_t num_experts,
    Stream& stream) {
    if (all_mxfp4(fmt)) {
        ops::moe_mxfp4(
            x,
            w1,
            w3,
            w2,
            picks,
            weights,
            tmp,
            scratch,
            ops::MoeMxfp4Params{
                .swiglu_limit = shape.swiglu_limit,
                .num_experts = num_experts,
                .active_tokens = nullptr,
            },
            &stream);
    } else {
        ops::moe_ggml(
            x,
            w1,
            w3,
            w2,
            picks,
            weights,
            tmp,
            scratch,
            ops::MoeGgmlParams{
                .swiglu_limit = shape.swiglu_limit,
                .num_experts = num_experts,
                .active_tokens = nullptr,
            },
            &stream);
    }
}

}  // namespace amiom::moe::detail
