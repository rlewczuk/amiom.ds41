// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/linear.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::size_t kLinearSkinnyMThreshold = 16u;
inline constexpr std::size_t kLinearFp8BlockSize = 32u;
inline constexpr std::size_t kLinearHipBlasLtWorkspaceBytes = std::size_t{32} * 1024u * 1024u;

inline constexpr std::uint32_t kLinearWaveSize = 32u;
inline constexpr std::uint32_t kLinearGemvNtWavesPerBlock = 4u;
inline constexpr std::uint32_t kLinearGemvNnBlockThreads = 256u;
inline constexpr std::uint32_t kLinearFp8WmmaBm = 128u;
inline constexpr std::uint32_t kLinearFp8WmmaBn = 128u;
inline constexpr std::uint32_t kLinearFp8WmmaBk = 64u;
inline constexpr std::uint32_t kLinearFp8WmmaThreads = 256u;
inline constexpr std::uint32_t kLinearFp8WmmaBand = 4u;

enum class LinearBackendKind : std::uint8_t {
    Empty,
    ZeroOut,
    SkinnyGemv,
    HipBlasLt,
    Fp8Wmma,
};

struct LinearLaunchConfig {
    std::uint32_t grid_x = 0;
    std::uint32_t grid_y = 0;
    std::uint32_t grid_z = 0;
    std::uint32_t block_x = 0;

    [[nodiscard]] bool operator==(const LinearLaunchConfig&) const = default;
};

struct LinearTensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
    const Shape* shape = nullptr;
    DataType dtype = DataType::F32;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

[[nodiscard]] LinearBackendKind select_dense_backend(
    std::size_t m, std::size_t n, std::size_t k, std::size_t batch = 1u) noexcept;

[[nodiscard]] LinearBackendKind select_fp8_backend(std::size_t m, std::size_t n, std::size_t k) noexcept;

[[nodiscard]] LinearLaunchConfig compute_skinny_nt_launch_config(std::size_t m, std::size_t n, std::size_t batch = 1u);

[[nodiscard]] LinearLaunchConfig compute_skinny_nn_launch_config(std::size_t m, std::size_t n);

[[nodiscard]] LinearLaunchConfig compute_fp8_wmma_launch_config(std::size_t m, std::size_t n);

void validate_linear_inputs(
    const LinearTensorMeta& a,
    const LinearTensorMeta& w,
    const LinearTensorMeta* out,
    const LinearTensorMeta* workspace,
    const void* stream_device);

void validate_linear_fp8_inputs(
    const LinearTensorMeta& a,
    const LinearTensorMeta& a_scale,
    const LinearTensorMeta& w,
    const LinearTensorMeta& w_scale,
    const LinearTensorMeta* out,
    DataType out_dtype,
    const void* stream_device);

void validate_grouped_linear_inputs(
    const LinearTensorMeta& a,
    const LinearTensorMeta& w,
    const LinearTensorMeta* out,
    GroupedLayout layout,
    const LinearTensorMeta* workspace,
    const void* stream_device);

void execute_dense_gemm(
    Device& device,
    const void* a,
    const void* b,
    void* out,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    std::size_t batch,
    std::size_t lda,
    std::size_t stride_a,
    std::size_t ldb,
    std::size_t stride_b,
    std::size_t ldc,
    std::size_t stride_c,
    bool trans_b,
    DataType dtype,
    void* workspace,
    std::size_t workspace_bytes,
    hipStream_t stream);

void launch_skinny_dense_nt_kernel(
    const void* a,
    const void* w,
    void* out,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    std::size_t batch,
    std::size_t lda,
    std::size_t stride_a,
    std::size_t ldw,
    std::size_t stride_w,
    std::size_t ldc,
    std::size_t stride_c,
    DataType dtype,
    hipStream_t stream);

void launch_skinny_dense_nn_kernel(
    const void* a,
    const void* b,
    void* out,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    DataType dtype,
    hipStream_t stream);

void launch_fp8_skinny_kernel(
    const void* a,
    const void* a_scale,
    const void* w,
    const void* w_scale,
    void* out,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    DataType out_dtype,
    hipStream_t stream);

void launch_fp8_wmma_kernel(
    const void* a,
    const void* a_scale,
    const void* w,
    const void* w_scale,
    void* out,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    DataType out_dtype,
    hipStream_t stream);

}  // namespace amiom::ops::detail
