// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "ops/add/add_detail.hpp"

namespace amiom::ops::detail {

namespace {

__global__ void add_f32_kernel(const float* a, const float* b, float* out, std::size_t numel) {
    const std::size_t stride = static_cast<std::size_t>(blockDim.x) * static_cast<std::size_t>(gridDim.x);
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
                           static_cast<std::size_t>(threadIdx.x);
         idx < numel;
         idx += stride) {
        out[idx] = a[idx] + b[idx];
    }
}

__global__ void add_bf16_kernel(
    const __hip_bfloat16* a, const __hip_bfloat16* b, __hip_bfloat16* out, std::size_t numel) {
    const std::size_t stride = static_cast<std::size_t>(blockDim.x) * static_cast<std::size_t>(gridDim.x);
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
                           static_cast<std::size_t>(threadIdx.x);
         idx < numel;
         idx += stride) {
        out[idx] = __float2bfloat16(__bfloat162float(a[idx]) + __bfloat162float(b[idx]));
    }
}

__global__ void add_f16_kernel(const __half* a, const __half* b, __half* out, std::size_t numel) {
    const std::size_t stride = static_cast<std::size_t>(blockDim.x) * static_cast<std::size_t>(gridDim.x);
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
                           static_cast<std::size_t>(threadIdx.x);
         idx < numel;
         idx += stride) {
        out[idx] = __float2half(__half2float(a[idx]) + __half2float(b[idx]));
    }
}

}  // namespace

void launch_add_kernel(
    const void* a,
    const void* b,
    void* out,
    std::size_t numel,
    DataType dtype,
    AddLaunchConfig config,
    hipStream_t stream) {
    if (numel == 0u || config.grid_x == 0u || config.block_x == 0u) {
        return;
    }

    const dim3 grid(config.grid_x);
    const dim3 block(config.block_x);

    switch (dtype) {
        case DataType::F32:
            add_f32_kernel<<<grid, block, 0, stream>>>(
                static_cast<const float*>(a), static_cast<const float*>(b), static_cast<float*>(out), numel);
            break;
        case DataType::BF16:
            add_bf16_kernel<<<grid, block, 0, stream>>>(
                static_cast<const __hip_bfloat16*>(a),
                static_cast<const __hip_bfloat16*>(b),
                static_cast<__hip_bfloat16*>(out),
                numel);
            break;
        case DataType::F16:
            add_f16_kernel<<<grid, block, 0, stream>>>(
                static_cast<const __half*>(a), static_cast<const __half*>(b), static_cast<__half*>(out), numel);
            break;
        default: throw std::invalid_argument("amiom::ops::add: unsupported dtype " + std::string(dtype_name(dtype)));
    }

    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace amiom::ops::detail
