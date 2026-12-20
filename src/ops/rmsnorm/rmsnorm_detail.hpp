// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::uint32_t kRmsNormGeneralBlockSize = 256u;
inline constexpr std::uint32_t kMaxRmsNormGridX = 65535u;
inline constexpr std::size_t kRmsNormFastAlignBytes = 16u;

enum class RmsNormKernelKind : std::uint8_t {
    None = 0,
    Fast128,
    Fast512,
    Fast1280,
    Fast5120,
    General,
};

struct RmsNormTensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
    const Shape* shape = nullptr;
    DataType dtype = DataType::F32;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

struct RmsNormDims {
    std::size_t rows = 0;
    std::size_t width = 0;

    [[nodiscard]] bool operator==(const RmsNormDims&) const = default;
};

struct RmsNormLaunchConfig {
    std::uint32_t grid_x = 0;
    std::uint32_t block_x = 0;
    RmsNormKernelKind kind = RmsNormKernelKind::None;
    bool use_nontemporal_x = false;

    [[nodiscard]] bool operator==(const RmsNormLaunchConfig&) const = default;
};

[[nodiscard]] RmsNormDims validate_rmsnorm_inputs(
    const RmsNormTensorMeta& x,
    const RmsNormTensorMeta& weight,
    const RmsNormTensorMeta* out,
    DataType out_dtype,
    float eps,
    const void* stream_device);

[[nodiscard]] RmsNormLaunchConfig compute_rmsnorm_launch_config(
    std::size_t rows, std::size_t width, bool aligned_16b = true);

void launch_rmsnorm_kernel(
    const void* x,
    DataType x_dtype,
    const void* weight,
    DataType weight_dtype,
    void* out,
    DataType out_dtype,
    std::size_t rows,
    std::size_t width,
    float eps,
    RmsNormLaunchConfig config,
    hipStream_t stream);

}  // namespace amiom::ops::detail
