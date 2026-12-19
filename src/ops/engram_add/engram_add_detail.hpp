// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/engram_add.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::uint32_t kEngramAddBlockSize = 256u;
inline constexpr std::uint32_t kMaxEngramAddGridDim = 65535u;

enum class EngramMaskKind : std::uint8_t {
    None = 0,
    I32 = 1,
    U8 = 2,
    Bool = 3,
};

struct EngramAddTensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
    const Shape* shape = nullptr;
    DataType dtype = DataType::F32;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

struct EngramAddDims {
    std::size_t rows = 0;
    std::size_t streams = 0;
    std::size_t dim = 0;
    EngramMaskKind mask_kind = EngramMaskKind::None;

    [[nodiscard]] bool operator==(const EngramAddDims&) const = default;
};

struct EngramAddLaunchConfig {
    std::uint32_t grid_x = 0;
    std::uint32_t grid_y = 0;
    std::uint32_t block_x = 0;
    bool vectorized = false;

    [[nodiscard]] bool operator==(const EngramAddLaunchConfig&) const = default;
};

[[nodiscard]] EngramAddDims validate_engram_add_inputs(
    const EngramAddTensorMeta& streams,
    const EngramAddTensorMeta& kv,
    const EngramAddTensorMeta& q_weight,
    const EngramAddTensorMeta& k_weight,
    const EngramAddTensorMeta* out,
    const EngramAddTensorMeta* image_mask,
    EngramAddParams params,
    const void* stream_device);

[[nodiscard]] EngramAddLaunchConfig compute_engram_add_launch_config(
    std::size_t rows, std::size_t streams, std::size_t dim, bool aligned = true) noexcept;

void launch_engram_add_kernel(
    const float* streams,
    const void* kv,
    DataType kv_dtype,
    const void* q_weight,
    DataType q_weight_dtype,
    const void* k_weight,
    DataType k_weight_dtype,
    float* out,
    const void* image_mask,
    EngramMaskKind mask_kind,
    std::size_t rows,
    std::size_t stream_count,
    std::size_t dim,
    EngramAddParams params,
    EngramAddLaunchConfig config,
    hipStream_t stream);

}  // namespace amiom::ops::detail
