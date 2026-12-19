// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::uint32_t kCompressorVecBlockSize = 128u;
inline constexpr std::uint32_t kCompressorScalarBlockSize = 256u;
inline constexpr std::uint32_t kMaxCompressorGridDim = 65535u;

struct CompressorPoolTensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
    const Shape* shape = nullptr;
    DataType dtype = DataType::F32;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

struct CompressorPoolDims {
    std::size_t rows = 0;
    std::size_t dim = 0;
    std::size_t state_slots = 0;

    [[nodiscard]] bool operator==(const CompressorPoolDims&) const = default;
};

struct CompressorPoolLaunchConfig {
    std::uint32_t grid_x = 0;
    std::uint32_t grid_y = 0;
    std::uint32_t block_x = 0;
    bool vectorized = false;

    [[nodiscard]] bool operator==(const CompressorPoolLaunchConfig&) const = default;
};

[[nodiscard]] CompressorPoolDims validate_compressor_pool_inputs(
    const CompressorPoolTensorMeta& kv,
    const CompressorPoolTensorMeta& score,
    const CompressorPoolTensorMeta& state,
    const CompressorPoolTensorMeta& partner_batch_row,
    const CompressorPoolTensorMeta& partner_state_slot,
    const CompressorPoolTensorMeta& write_state_slot,
    const CompressorPoolTensorMeta* out,
    DataType out_dtype,
    const void* stream_device);

[[nodiscard]] CompressorPoolLaunchConfig compute_compressor_pool_launch_config(
    std::size_t rows, std::size_t dim, bool vectorized = true);

void launch_compressor_pool_kernel(
    const float* kv,
    const float* score,
    const float* state,
    const std::int32_t* partner_batch_row,
    const std::int32_t* partner_state_slot,
    void* out,
    DataType out_dtype,
    std::size_t rows,
    std::size_t dim,
    std::size_t state_slots,
    CompressorPoolLaunchConfig config,
    hipStream_t stream);

void launch_compressor_state_update_kernel(
    const float* kv,
    const float* score,
    const std::int32_t* write_state_slot,
    float* state,
    std::size_t rows,
    std::size_t dim,
    std::size_t state_slots,
    CompressorPoolLaunchConfig config,
    hipStream_t stream);

}  // namespace amiom::ops::detail
