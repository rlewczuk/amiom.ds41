// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/stream_mean.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::size_t kStreamCount = 4u;
inline constexpr std::uint32_t kStreamWaveSize = 32u;
inline constexpr std::uint32_t kStreamMaxBlockThreads = 256u;
inline constexpr std::uint32_t kMaxStreamGridX = 65535u;
inline constexpr std::uint32_t kMaxStreamGridY = 65535u;

enum class StreamMeanPath : std::uint8_t {
    Vec,
    Scalar,
};

[[nodiscard]] constexpr std::size_t stream_mean_unit_elems(StreamMeanPath path, DataType narrow_dtype) noexcept {
    if (path == StreamMeanPath::Scalar) {
        return 1u;
    }
    if (narrow_dtype == DataType::BF16) {
        return 8u;
    }
    if (narrow_dtype == DataType::F32) {
        return 4u;
    }
    return 1u;
}

struct StreamMeanLaunchConfig {
    std::uint32_t grid_x = 0;
    std::uint32_t grid_y = 0;
    std::uint32_t block_x = 0;

    [[nodiscard]] bool operator==(const StreamMeanLaunchConfig&) const = default;
};

struct StreamMeanTensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
    std::uintptr_t data_addr = 0;
    const Shape* shape = nullptr;
    DataType dtype = DataType::F32;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

struct StreamMeanPlan {
    Shape out_shape;
    DataType out_dtype = DataType::BF16;
    std::size_t rows = 0;
    std::size_t dim = 0;
    std::size_t out_cols = 0;
    std::size_t out_col_offset = 0;
    StreamMeanPath path = StreamMeanPath::Scalar;
    std::size_t units_per_row = 0;
    StreamMeanLaunchConfig launch{};
    bool use_nontemporal = false;
    bool is_noop = false;
};

struct StreamExpandPlan {
    Shape out_shape;
    DataType embed_dtype = DataType::BF16;
    std::size_t rows = 0;
    std::size_t dim = 0;
    StreamMeanPath path = StreamMeanPath::Scalar;
    std::size_t units_per_row = 0;
    StreamMeanLaunchConfig launch{};
    bool use_nontemporal = false;
    bool is_noop = false;
};

[[nodiscard]] StreamMeanPath select_stream_mean_path(
    DataType out_dtype,
    std::size_t dim,
    std::size_t out_cols,
    std::size_t out_col_offset,
    std::uintptr_t streams_addr,
    std::uintptr_t out_addr) noexcept;

[[nodiscard]] StreamMeanPath select_stream_expand_path(
    DataType embed_dtype, std::size_t dim, std::uintptr_t embed_addr, std::uintptr_t out_addr) noexcept;

[[nodiscard]] StreamMeanLaunchConfig compute_stream_launch_config(std::size_t rows, std::size_t units_per_row) noexcept;

[[nodiscard]] StreamMeanPlan validate_stream_mean_inputs(
    const StreamMeanTensorMeta& streams,
    const StreamMeanTensorMeta* out,
    DataType alloc_out_dtype,
    std::size_t out_col_offset,
    bool allow_strided_out,
    const void* stream_device);

[[nodiscard]] StreamExpandPlan validate_stream_expand_inputs(
    const StreamMeanTensorMeta& embed, const StreamMeanTensorMeta* out, const void* stream_device);

void launch_stream_mean_kernel(
    const float* streams,
    void* out,
    DataType out_dtype,
    std::size_t rows,
    std::size_t dim,
    std::size_t out_cols,
    std::size_t out_col_offset,
    StreamMeanPath path,
    bool use_nontemporal,
    StreamMeanLaunchConfig config,
    hipStream_t stream);

void launch_stream_expand_kernel(
    const void* embed,
    float* out,
    DataType embed_dtype,
    std::size_t rows,
    std::size_t dim,
    StreamMeanPath path,
    bool use_nontemporal,
    StreamMeanLaunchConfig config,
    hipStream_t stream);

}  // namespace amiom::ops::detail
