// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::uint32_t kMatmulBlockDimX = 16u;
inline constexpr std::uint32_t kMatmulBlockDimY = 16u;
inline constexpr std::uint32_t kMaxMatmulGridDim = 65535u;

struct MatmulLaunchConfig {
    std::uint32_t grid_x = 0;
    std::uint32_t grid_y = 0;
    std::uint32_t block_x = 0;
    std::uint32_t block_y = 0;

    [[nodiscard]] bool operator==(const MatmulLaunchConfig&) const = default;
};

struct MatmulTensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
    const Shape* shape = nullptr;
    DataType dtype = DataType::F32;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

[[nodiscard]] MatmulLaunchConfig compute_matmul_launch_config(
    std::size_t m, std::size_t n, std::uint32_t block_x = kMatmulBlockDimX, std::uint32_t block_y = kMatmulBlockDimY);

void validate_matmul_inputs(
    const MatmulTensorMeta& a, const MatmulTensorMeta& b, const MatmulTensorMeta* out, const void* stream_device);

void launch_matmul_kernel(
    const void* a,
    const void* b,
    void* out,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    DataType dtype,
    MatmulLaunchConfig config,
    hipStream_t stream);

}  // namespace amiom::ops::detail
