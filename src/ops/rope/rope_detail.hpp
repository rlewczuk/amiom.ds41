// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/rope.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::uint32_t kRopeWaveSize = 32u;
inline constexpr std::uint32_t kRopeMaxHeadsPerBlock = 4u;
inline constexpr std::uint32_t kMaxRopeGridDim = 65535u;

struct RopeTensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
    const Shape* shape = nullptr;
    DataType dtype = DataType::F32;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

struct RopeDims {
    std::size_t rows = 0;
    std::size_t heads = 0;
    std::size_t head_dim = 0;
    std::size_t rope_dim = 0;
    std::size_t max_pos = 0;
    bool in_place = false;

    [[nodiscard]] bool operator==(const RopeDims&) const = default;
};

struct RopeLaunchConfig {
    std::uint32_t grid_x = 0;
    std::uint32_t grid_y = 0;
    std::uint32_t block_x = 0;
    std::uint32_t heads_per_block = 0;
    bool decode_nt = false;

    [[nodiscard]] bool operator==(const RopeLaunchConfig&) const = default;
};

void validate_rope_config(const RopeTableConfig& cfg);

[[nodiscard]] RopeDims validate_rope_inputs(
    const RopeTensorMeta& x,
    const RopeTensorMeta& cos_sin,
    const RopeTensorMeta& positions,
    const RopeTensorMeta* out,
    const void* stream_device);

[[nodiscard]] RopeLaunchConfig compute_rope_launch_config(std::size_t rows, std::size_t heads);

void launch_rope_kernel(
    const void* x,
    const float* cos_sin,
    const std::int32_t* positions,
    void* out,
    DataType dtype,
    const RopeDims& dims,
    bool inverse,
    const RopeLaunchConfig& config,
    hipStream_t stream);

}  // namespace amiom::ops::detail
