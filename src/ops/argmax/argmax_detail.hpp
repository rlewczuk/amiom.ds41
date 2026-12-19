// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::uint32_t kArgmaxBlockSize = 512u;
inline constexpr std::uint32_t kMaxArgmaxGridX = 65535u;

struct ArgmaxTensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
    const Shape* shape = nullptr;
    DataType dtype = DataType::F32;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

struct ArgmaxDims {
    std::size_t rows = 0;
    std::size_t vocab_size = 0;

    [[nodiscard]] bool operator==(const ArgmaxDims&) const = default;
};

struct ArgmaxLaunchConfig {
    std::uint32_t grid_x = 0;
    std::uint32_t block_x = 0;
    bool use_nontemporal = false;

    [[nodiscard]] bool operator==(const ArgmaxLaunchConfig&) const = default;
};

[[nodiscard]] ArgmaxDims validate_argmax_inputs(
    const ArgmaxTensorMeta& logits, const ArgmaxTensorMeta* out, const void* stream_device);

[[nodiscard]] ArgmaxLaunchConfig compute_argmax_launch_config(std::size_t rows);

void launch_argmax_kernel(
    const void* logits,
    std::int32_t* out,
    std::size_t rows,
    std::size_t vocab_size,
    DataType dtype,
    ArgmaxLaunchConfig config,
    hipStream_t stream);

}  // namespace amiom::ops::detail
