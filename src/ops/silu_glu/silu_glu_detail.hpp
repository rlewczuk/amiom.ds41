// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::uint32_t kSiluGluBlockSize = 128u;
inline constexpr std::uint32_t kMaxSiluGluGridDim = 65535u;

struct SiluGluTensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
    const Shape* shape = nullptr;
    DataType dtype = DataType::F32;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

struct SiluGluDims {
    std::size_t rows = 0;
    std::size_t inter_dim = 0;

    [[nodiscard]] bool operator==(const SiluGluDims&) const = default;
};

struct SiluGluLaunchConfig {
    std::uint32_t grid_x = 0;
    std::uint32_t grid_y = 0;
    std::uint32_t block_x = 0;
    bool use_vec8 = false;
    bool use_nontemporal = false;

    [[nodiscard]] bool operator==(const SiluGluLaunchConfig&) const = default;
};

[[nodiscard]] SiluGluDims validate_silu_glu_inputs(
    const SiluGluTensorMeta& gate,
    const SiluGluTensorMeta& up,
    const SiluGluTensorMeta* out,
    float limit,
    const SiluGluTensorMeta* row_weights,
    const void* stream_device);

[[nodiscard]] SiluGluDims validate_silu_glu_concat_inputs(
    const SiluGluTensorMeta& gate_up,
    const SiluGluTensorMeta* out,
    float limit,
    const SiluGluTensorMeta* row_weights,
    const void* stream_device);

[[nodiscard]] SiluGluLaunchConfig compute_silu_glu_launch_config(
    std::size_t rows, std::size_t inter_dim, bool aligned16 = true);

void launch_silu_glu_kernel(
    const void* gate,
    const void* up,
    void* out,
    DataType in_dtype,
    DataType out_dtype,
    const void* row_weights,
    DataType row_weights_dtype,
    std::size_t rows,
    std::size_t inter_dim,
    float limit,
    bool is_concat,
    SiluGluLaunchConfig config,
    hipStream_t stream);

}  // namespace amiom::ops::detail
