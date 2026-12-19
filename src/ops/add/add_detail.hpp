// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::uint32_t kAddBlockSize = 256u;
inline constexpr std::uint32_t kMaxAddGridX = 65535u;

struct AddLaunchConfig {
    std::uint32_t grid_x = 0;
    std::uint32_t block_x = 0;

    [[nodiscard]] bool operator==(const AddLaunchConfig&) const = default;
};

struct AddTensorMeta {
    bool has_buffer = false;
    const Shape* shape = nullptr;
    DataType dtype = DataType::F32;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

[[nodiscard]] AddLaunchConfig compute_add_launch_config(std::size_t numel, std::uint32_t block_size = kAddBlockSize);

void validate_add_inputs(
    const AddTensorMeta& a, const AddTensorMeta& b, const AddTensorMeta* out, const void* stream_device);

void launch_add_kernel(
    const void* a,
    const void* b,
    void* out,
    std::size_t numel,
    DataType dtype,
    AddLaunchConfig config,
    hipStream_t stream);

}  // namespace amiom::ops::detail
