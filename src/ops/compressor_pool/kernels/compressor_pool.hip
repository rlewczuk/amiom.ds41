// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "ops/compressor_pool/compressor_pool_detail.hpp"

namespace amiom::ops::detail {

namespace {

// Local gfx1201 (RDNA4) helpers (zero sibling op dependencies).
#define R4D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

using u32x2 = unsigned int __attribute__((ext_vector_type(2)));
using u32x4 = unsigned int __attribute__((ext_vector_type(4)));

#ifdef __HIP_DEVICE_COMPILE__
#define CP_GLOBAL __attribute__((address_space(1)))
#define CP_CONST __attribute__((address_space(4)))
#else
#define CP_GLOBAL
#define CP_CONST
#endif

template <class T>
__device__ __forceinline__ T* readfirstlane_ptr(T* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    const auto u = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p));
    const auto lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u)));
    const auto hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u >> 32u)));
    return reinterpret_cast<T*>(static_cast<std::uintptr_t>((static_cast<std::uint64_t>(hi) << 32u) | lo));
#else
    return p;
#endif
}

template <class T>
const __device__ __forceinline__ CP_CONST T* uniform_const(const T* p) {
    return (const CP_CONST T*)readfirstlane_ptr(p);
}

template <class T>
const __device__ __forceinline__ CP_GLOBAL T* uniform_global(const T* p) {
    return (const CP_GLOBAL T*)readfirstlane_ptr(p);
}

template <class T>
__device__ __forceinline__ CP_GLOBAL T* uniform_global_mut(T* p) {
    return (CP_GLOBAL T*)readfirstlane_ptr(p);
}

__device__ __forceinline__ std::uint32_t bf16_hi_rne(float f) {
    const std::uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return u | 0x00400000u;
    }
    return u + 0x7FFFu + ((u >> 16u) & 1u);
}

__device__ __forceinline__ std::uint32_t bf16_pack_hi(std::uint32_t lo, std::uint32_t hi) {
    return __builtin_amdgcn_perm(hi, lo, 0x07060302u);
}

__device__ __forceinline__ float softmax_pool_elem(float kv0, float s0, float kv1, float s1) {
    const float cs0 = fmaxf(s0, -FLT_MAX);
    const float m = fmaxf(cs0, s1);
    const float e0 = expf(cs0 - m);
    const float e1 = expf(s1 - m);
    const float denom = e0 + e1;
    return __fdiv_rn(e0, denom) * kv0 + __fdiv_rn(e1, denom) * kv1;
}

template <bool OutIsBf16>
__global__ __launch_bounds__(kCompressorVecBlockSize) R4D_WAVES(4) void compressor_pool_vec4_kernel(
    const float* __restrict__ kv,
    const float* __restrict__ score,
    const float* __restrict__ state,
    const std::int32_t* __restrict__ partner_batch_row,
    const std::int32_t* __restrict__ partner_state_slot,
    void* __restrict__ out,
    std::size_t rows,
    std::size_t dim,
    std::size_t state_slots) {
    const std::size_t dim4 = dim >> 2u;
    const std::size_t col_stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const std::size_t col_start =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + threadIdx.x;

    const auto* pbr_c = uniform_const(partner_batch_row);
    const auto* pss_c = uniform_const(partner_state_slot);

    for (std::size_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const std::int32_t p = pbr_c[r];
        const std::int32_t s = pss_c[r];

        const float* kv0_base = nullptr;
        const float* s0_base = nullptr;
        if (p >= 0 && static_cast<std::size_t>(p) < rows) {
            const std::size_t pu = static_cast<std::size_t>(p);
            kv0_base = kv + pu * dim;
            s0_base = score + pu * dim;
        } else if (s >= 0 && static_cast<std::size_t>(s) < state_slots) {
            const std::size_t su = static_cast<std::size_t>(s);
            kv0_base = state + su * (2u * dim);
            s0_base = kv0_base + dim;
        } else {
            continue;
        }

        const auto* kv0_4 = uniform_global(reinterpret_cast<const u32x4*>(kv0_base));
        const auto* s0_4 = uniform_global(reinterpret_cast<const u32x4*>(s0_base));
        const auto* kv1_4 = uniform_global(reinterpret_cast<const u32x4*>(kv + r * dim));
        const auto* s1_4 = uniform_global(reinterpret_cast<const u32x4*>(score + r * dim));

        for (std::size_t d4 = col_start; d4 < dim4; d4 += col_stride) {
            const u32x4 kv0_raw = kv0_4[d4];
            const u32x4 s0_raw = s0_4[d4];
            const u32x4 kv1_raw = kv1_4[d4];
            const u32x4 s1_raw = s1_4[d4];

            float pv[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                pv[c] = softmax_pool_elem(
                    __uint_as_float(kv0_raw[c]),
                    __uint_as_float(s0_raw[c]),
                    __uint_as_float(kv1_raw[c]),
                    __uint_as_float(s1_raw[c]));
            }

            if constexpr (OutIsBf16) {
                u32x2 packed;
                packed[0] = bf16_pack_hi(bf16_hi_rne(pv[0]), bf16_hi_rne(pv[1]));
                packed[1] = bf16_pack_hi(bf16_hi_rne(pv[2]), bf16_hi_rne(pv[3]));
                auto* out_2 =
                    uniform_global_mut(reinterpret_cast<u32x2*>(reinterpret_cast<std::uint16_t*>(out) + r * dim));
                out_2[d4] = packed;
            } else {
                u32x4 raw;
                raw[0] = __float_as_uint(pv[0]);
                raw[1] = __float_as_uint(pv[1]);
                raw[2] = __float_as_uint(pv[2]);
                raw[3] = __float_as_uint(pv[3]);
                auto* out_4 = uniform_global_mut(reinterpret_cast<u32x4*>(reinterpret_cast<float*>(out) + r * dim));
                out_4[d4] = raw;
            }
        }
    }
}

template <bool OutIsBf16>
__global__ __launch_bounds__(kCompressorScalarBlockSize) R4D_WAVES(4) void compressor_pool_scalar_kernel(
    const float* __restrict__ kv,
    const float* __restrict__ score,
    const float* __restrict__ state,
    const std::int32_t* __restrict__ partner_batch_row,
    const std::int32_t* __restrict__ partner_state_slot,
    void* __restrict__ out,
    std::size_t rows,
    std::size_t dim,
    std::size_t state_slots) {
    const std::size_t col_stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const std::size_t col_start =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + threadIdx.x;

    const auto* pbr_c = uniform_const(partner_batch_row);
    const auto* pss_c = uniform_const(partner_state_slot);

    for (std::size_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const std::int32_t p = pbr_c[r];
        const std::int32_t s = pss_c[r];

        const float* kv0_base = nullptr;
        const float* s0_base = nullptr;
        if (p >= 0 && static_cast<std::size_t>(p) < rows) {
            const std::size_t pu = static_cast<std::size_t>(p);
            kv0_base = kv + pu * dim;
            s0_base = score + pu * dim;
        } else if (s >= 0 && static_cast<std::size_t>(s) < state_slots) {
            const std::size_t su = static_cast<std::size_t>(s);
            kv0_base = state + su * (2u * dim);
            s0_base = kv0_base + dim;
        } else {
            continue;
        }

        const auto* kv0_g = uniform_global(kv0_base);
        const auto* s0_g = uniform_global(s0_base);
        const auto* kv1_g = uniform_global(kv + r * dim);
        const auto* s1_g = uniform_global(score + r * dim);

        if constexpr (OutIsBf16) {
            auto* out_g = uniform_global_mut(reinterpret_cast<std::uint16_t*>(out) + r * dim);
            for (std::size_t c = col_start; c < dim; c += col_stride) {
                const float pooled = softmax_pool_elem(kv0_g[c], s0_g[c], kv1_g[c], s1_g[c]);
                out_g[c] = static_cast<std::uint16_t>(bf16_hi_rne(pooled) >> 16u);
            }
        } else {
            auto* out_g = uniform_global_mut(reinterpret_cast<float*>(out) + r * dim);
            for (std::size_t c = col_start; c < dim; c += col_stride) {
                out_g[c] = softmax_pool_elem(kv0_g[c], s0_g[c], kv1_g[c], s1_g[c]);
            }
        }
    }
}

__global__ __launch_bounds__(kCompressorVecBlockSize) R4D_WAVES(4) void compressor_state_update_vec4_kernel(
    const float* __restrict__ kv,
    const float* __restrict__ score,
    const std::int32_t* __restrict__ write_state_slot,
    float* __restrict__ state,
    std::size_t rows,
    std::size_t dim,
    std::size_t state_slots) {
    const std::size_t dim4 = dim >> 2u;
    const std::size_t col_stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const std::size_t col_start =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + threadIdx.x;

    const auto* wss_c = uniform_const(write_state_slot);

    for (std::size_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const std::int32_t slot = wss_c[r];
        if (slot < 0 || static_cast<std::size_t>(slot) >= state_slots) {
            continue;
        }
        const std::size_t su = static_cast<std::size_t>(slot);
        float* dst_kv_base = state + su * (2u * dim);
        float* dst_s_base = dst_kv_base + dim;

        const auto* src_kv4 = uniform_global(reinterpret_cast<const u32x4*>(kv + r * dim));
        const auto* src_s4 = uniform_global(reinterpret_cast<const u32x4*>(score + r * dim));
        auto* dst_kv4 = uniform_global_mut(reinterpret_cast<u32x4*>(dst_kv_base));
        auto* dst_s4 = uniform_global_mut(reinterpret_cast<u32x4*>(dst_s_base));

        for (std::size_t d4 = col_start; d4 < dim4; d4 += col_stride) {
            dst_kv4[d4] = src_kv4[d4];
            dst_s4[d4] = src_s4[d4];
        }
    }
}

__global__ __launch_bounds__(kCompressorScalarBlockSize) R4D_WAVES(4) void compressor_state_update_scalar_kernel(
    const float* __restrict__ kv,
    const float* __restrict__ score,
    const std::int32_t* __restrict__ write_state_slot,
    float* __restrict__ state,
    std::size_t rows,
    std::size_t dim,
    std::size_t state_slots) {
    const std::size_t col_stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const std::size_t col_start =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + threadIdx.x;

    const auto* wss_c = uniform_const(write_state_slot);

    for (std::size_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const std::int32_t slot = wss_c[r];
        if (slot < 0 || static_cast<std::size_t>(slot) >= state_slots) {
            continue;
        }
        const std::size_t su = static_cast<std::size_t>(slot);
        float* dst_kv_base = state + su * (2u * dim);
        float* dst_s_base = dst_kv_base + dim;

        const auto* src_kv = uniform_global(reinterpret_cast<const std::uint32_t*>(kv + r * dim));
        const auto* src_s = uniform_global(reinterpret_cast<const std::uint32_t*>(score + r * dim));
        auto* dst_kv = uniform_global_mut(reinterpret_cast<std::uint32_t*>(dst_kv_base));
        auto* dst_s = uniform_global_mut(reinterpret_cast<std::uint32_t*>(dst_s_base));

        for (std::size_t c = col_start; c < dim; c += col_stride) {
            dst_kv[c] = src_kv[c];
            dst_s[c] = src_s[c];
        }
    }
}

}  // namespace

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
    hipStream_t stream) {
    if (rows == 0u || dim == 0u || config.grid_x == 0u || config.grid_y == 0u || config.block_x == 0u) {
        return;
    }

    const dim3 grid(config.grid_x, config.grid_y);
    const dim3 block(config.block_x);
    if (out_dtype == DataType::BF16) {
        if (config.vectorized) {
            compressor_pool_vec4_kernel<true><<<grid, block, 0, stream>>>(
                kv, score, state, partner_batch_row, partner_state_slot, out, rows, dim, state_slots);
        } else {
            compressor_pool_scalar_kernel<true><<<grid, block, 0, stream>>>(
                kv, score, state, partner_batch_row, partner_state_slot, out, rows, dim, state_slots);
        }
    } else if (out_dtype == DataType::F32) {
        if (config.vectorized) {
            compressor_pool_vec4_kernel<false><<<grid, block, 0, stream>>>(
                kv, score, state, partner_batch_row, partner_state_slot, out, rows, dim, state_slots);
        } else {
            compressor_pool_scalar_kernel<false><<<grid, block, 0, stream>>>(
                kv, score, state, partner_batch_row, partner_state_slot, out, rows, dim, state_slots);
        }
    } else {
        throw std::invalid_argument(
            "amiom::ops::compressor_pool: unsupported out_dtype " + std::string(dtype_name(out_dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_compressor_state_update_kernel(
    const float* kv,
    const float* score,
    const std::int32_t* write_state_slot,
    float* state,
    std::size_t rows,
    std::size_t dim,
    std::size_t state_slots,
    CompressorPoolLaunchConfig config,
    hipStream_t stream) {
    if (rows == 0u || dim == 0u || config.grid_x == 0u || config.grid_y == 0u || config.block_x == 0u) {
        return;
    }

    const dim3 grid(config.grid_x, config.grid_y);
    const dim3 block(config.block_x);
    if (config.vectorized) {
        compressor_state_update_vec4_kernel<<<grid, block, 0, stream>>>(
            kv, score, write_state_slot, state, rows, dim, state_slots);
    } else {
        compressor_state_update_scalar_kernel<<<grid, block, 0, stream>>>(
            kv, score, write_state_slot, state, rows, dim, state_slots);
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace amiom::ops::detail
