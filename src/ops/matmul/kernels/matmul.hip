// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "ops/matmul/matmul_detail.hpp"

namespace amiom::ops::detail {

namespace {

__global__ void matmul_f32_kernel(
    const float* a, const float* b, float* out, std::size_t m, std::size_t n, std::size_t k) {
    const std::size_t row_start = static_cast<std::size_t>(blockIdx.y) * static_cast<std::size_t>(blockDim.y) +
                                  static_cast<std::size_t>(threadIdx.y);
    const std::size_t col_start = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
                                  static_cast<std::size_t>(threadIdx.x);
    const std::size_t row_stride = static_cast<std::size_t>(gridDim.y) * static_cast<std::size_t>(blockDim.y);
    const std::size_t col_stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);

    for (std::size_t row = row_start; row < m; row += row_stride) {
        for (std::size_t col = col_start; col < n; col += col_stride) {
            float acc = 0.0f;
            for (std::size_t p = 0; p < k; ++p) {
                acc += a[row * k + p] * b[p * n + col];
            }
            out[row * n + col] = acc;
        }
    }
}

__global__ void matmul_bf16_kernel(
    const __hip_bfloat16* a,
    const __hip_bfloat16* b,
    __hip_bfloat16* out,
    std::size_t m,
    std::size_t n,
    std::size_t k) {
    const std::size_t row_start = static_cast<std::size_t>(blockIdx.y) * static_cast<std::size_t>(blockDim.y) +
                                  static_cast<std::size_t>(threadIdx.y);
    const std::size_t col_start = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
                                  static_cast<std::size_t>(threadIdx.x);
    const std::size_t row_stride = static_cast<std::size_t>(gridDim.y) * static_cast<std::size_t>(blockDim.y);
    const std::size_t col_stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);

    for (std::size_t row = row_start; row < m; row += row_stride) {
        for (std::size_t col = col_start; col < n; col += col_stride) {
            float acc = 0.0f;
            for (std::size_t p = 0; p < k; ++p) {
                acc += __bfloat162float(a[row * k + p]) * __bfloat162float(b[p * n + col]);
            }
            out[row * n + col] = __float2bfloat16(acc);
        }
    }
}

__global__ void matmul_f16_kernel(
    const __half* a, const __half* b, __half* out, std::size_t m, std::size_t n, std::size_t k) {
    const std::size_t row_start = static_cast<std::size_t>(blockIdx.y) * static_cast<std::size_t>(blockDim.y) +
                                  static_cast<std::size_t>(threadIdx.y);
    const std::size_t col_start = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
                                  static_cast<std::size_t>(threadIdx.x);
    const std::size_t row_stride = static_cast<std::size_t>(gridDim.y) * static_cast<std::size_t>(blockDim.y);
    const std::size_t col_stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);

    for (std::size_t row = row_start; row < m; row += row_stride) {
        for (std::size_t col = col_start; col < n; col += col_stride) {
            float acc = 0.0f;
            for (std::size_t p = 0; p < k; ++p) {
                acc += __half2float(a[row * k + p]) * __half2float(b[p * n + col]);
            }
            out[row * n + col] = __float2half(acc);
        }
    }
}

}  // namespace

void launch_matmul_kernel(
    const void* a,
    const void* b,
    void* out,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    DataType dtype,
    MatmulLaunchConfig config,
    hipStream_t stream) {
    if (m == 0u || n == 0u || config.grid_x == 0u || config.grid_y == 0u || config.block_x == 0u ||
        config.block_y == 0u) {
        return;
    }

    const dim3 grid(config.grid_x, config.grid_y);
    const dim3 block(config.block_x, config.block_y);

    switch (dtype) {
        case DataType::F32:
            matmul_f32_kernel<<<grid, block, 0, stream>>>(
                static_cast<const float*>(a), static_cast<const float*>(b), static_cast<float*>(out), m, n, k);
            break;
        case DataType::BF16:
            matmul_bf16_kernel<<<grid, block, 0, stream>>>(
                static_cast<const __hip_bfloat16*>(a),
                static_cast<const __hip_bfloat16*>(b),
                static_cast<__hip_bfloat16*>(out),
                m,
                n,
                k);
            break;
        case DataType::F16:
            matmul_f16_kernel<<<grid, block, 0, stream>>>(
                static_cast<const __half*>(a), static_cast<const __half*>(b), static_cast<__half*>(out), m, n, k);
            break;
        default: throw std::invalid_argument("amiom::ops::matmul: unsupported dtype " + std::string(dtype_name(dtype)));
    }

    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace amiom::ops::detail
