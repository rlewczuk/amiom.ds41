// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "ops/engram_add/engram_add_detail.hpp"

namespace amiom::ops::detail {

namespace {

// Local gfx1201 helpers (zero sibling op dependencies).
#define R4D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

using u32x2 = unsigned int __attribute__((ext_vector_type(2)));
using u32x4 = unsigned int __attribute__((ext_vector_type(4)));

#ifdef __HIP_DEVICE_COMPILE__
#define ENGRAM_GLOBAL __attribute__((address_space(1)))
#define ENGRAM_CONST __attribute__((address_space(4)))
#else
#define ENGRAM_GLOBAL
#define ENGRAM_CONST
#endif

template <class T>
__device__ __forceinline__ const ENGRAM_GLOBAL T* as_global(const T* p) {
    return (const ENGRAM_GLOBAL T*)p;
}

template <class T>
__device__ __forceinline__ ENGRAM_GLOBAL T* as_global_mut(T* p) {
    return (ENGRAM_GLOBAL T*)p;
}

template <class T>
const __device__ __forceinline__ ENGRAM_CONST T* uniform_const(const T* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    const auto u = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p));
    const auto lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u)));
    const auto hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u >> 32u)));
    const auto* up =
        reinterpret_cast<const T*>(static_cast<std::uintptr_t>((static_cast<std::uint64_t>(hi) << 32u) | lo));
    return (const ENGRAM_CONST T*)up;
#else
    return (const ENGRAM_CONST T*)p;
#endif
}

__device__ __forceinline__ float bf16_lo(std::uint32_t w) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(__builtin_amdgcn_perm(w, 0u, 0x05040000u));
#else
    return __uint_as_float(w << 16u);
#endif
}

__device__ __forceinline__ float bf16_hi(std::uint32_t w) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(__builtin_amdgcn_perm(w, 0u, 0x07060000u));
#else
    return __uint_as_float(w & 0xffff0000u);
#endif
}

__device__ __forceinline__ std::uint32_t ldg_u16(const std::uint16_t* p) { return *as_global(p); }

template <int CTRL>
__device__ __forceinline__ float dpp_xor_add(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return v + __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), CTRL, 0xf, 0xf, true));
#else
    return v;
#endif
}

__device__ __forceinline__ float wave_sum(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    v += __int_as_float(
        __builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xFEDCBA98u, false, false));
    v = dpp_xor_add<0x168>(v);
    v = dpp_xor_add<0x164>(v);
    v = dpp_xor_add<0x162>(v);
    v = dpp_xor_add<0x161>(v);
#endif
    return v;
}

__device__ __forceinline__ void lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ u32x4 load_u32x4(const float* row, std::size_t d4) {
    return as_global(reinterpret_cast<const u32x4*>(row))[d4];
}

__device__ __forceinline__ void store_u32x4(float* row, std::size_t d4, u32x4 raw) {
    as_global_mut(reinterpret_cast<u32x4*>(row))[d4] = raw;
}

template <bool IsBf16>
__device__ __forceinline__ void load4(const void* base, std::size_t elem_offset, std::size_t d4, float (&dst)[4]) {
    if constexpr (IsBf16) {
        const auto* row = reinterpret_cast<const std::uint16_t*>(base) + elem_offset;
        const u32x2 w = as_global(reinterpret_cast<const u32x2*>(row))[d4];
        dst[0] = bf16_lo(w[0]);
        dst[1] = bf16_hi(w[0]);
        dst[2] = bf16_lo(w[1]);
        dst[3] = bf16_hi(w[1]);
    } else {
        const auto* row = reinterpret_cast<const float*>(base) + elem_offset;
        const u32x4 raw = as_global(reinterpret_cast<const u32x4*>(row))[d4];
        dst[0] = __uint_as_float(raw[0]);
        dst[1] = __uint_as_float(raw[1]);
        dst[2] = __uint_as_float(raw[2]);
        dst[3] = __uint_as_float(raw[3]);
    }
}

template <bool IsBf16>
__device__ __forceinline__ float load1(const void* base, std::size_t elem_offset, std::size_t d) {
    if constexpr (IsBf16) {
        const auto* row = reinterpret_cast<const std::uint16_t*>(base) + elem_offset;
        return bf16_lo(ldg_u16(row + d));
    } else {
        const auto* row = reinterpret_cast<const float*>(base) + elem_offset;
        return as_global(row)[d];
    }
}

__device__ __forceinline__ bool is_row_masked(
    const void* __restrict__ image_mask, EngramMaskKind mask_kind, std::size_t r) {
    if (mask_kind == EngramMaskKind::None) {
        return false;
    }
    if (mask_kind == EngramMaskKind::I32) {
        const auto* m = uniform_const(reinterpret_cast<const std::int32_t*>(image_mask) + r);
        return (*m) != 0;
    }
    const auto* m = uniform_const(reinterpret_cast<const std::uint8_t*>(image_mask) + r);
    return (*m) != 0u;
}

template <bool KvBf16, bool QwBf16, bool KwBf16, bool Vec4>
__global__ __launch_bounds__(kEngramAddBlockSize) R4D_WAVES(4) void engram_add_kernel(
    const float* streams,
    const void* __restrict__ kv,
    const void* __restrict__ q_weight,
    const void* __restrict__ k_weight,
    float* out,
    const void* __restrict__ image_mask,
    EngramMaskKind mask_kind,
    std::size_t rows,
    std::size_t stream_count,
    std::size_t dim,
    float eps,
    float gate_eps) {
    __shared__ float red[3][8];
    __shared__ float gate_s;

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wave = tid >> 5u;

    const std::size_t kv_row_stride = (stream_count + 1u) * dim;
    const std::size_t dim4 = dim >> 2u;
    const float dim_f = static_cast<float>(dim);
    const float inv_dim = 1.0f / dim_f;
    const float inv_sqrt_dim = rsqrtf(dim_f);

    for (std::size_t s = blockIdx.x; s < stream_count; s += gridDim.x) {
        const std::size_t w_off = s * dim;
        for (std::size_t r = blockIdx.y; r < rows; r += gridDim.y) {
            const std::size_t rs_off = (r * stream_count + s) * dim;
            const float* h_row = streams + rs_off;
            float* o_row = out + rs_off;

            if (is_row_masked(image_mask, mask_kind, r)) {
                if (o_row == h_row) {
                    continue;
                }
                if constexpr (Vec4) {
                    for (std::size_t d4 = tid; d4 < dim4; d4 += kEngramAddBlockSize) {
                        store_u32x4(o_row, d4, load_u32x4(h_row, d4));
                    }
                } else {
                    const auto* h_bits = as_global(reinterpret_cast<const std::uint32_t*>(h_row));
                    auto* o_bits = as_global_mut(reinterpret_cast<std::uint32_t*>(o_row));
                    for (std::size_t d = tid; d < dim; d += kEngramAddBlockSize) {
                        o_bits[d] = h_bits[d];
                    }
                }
                continue;
            }

            const std::size_t k_off = r * kv_row_stride + s * dim;
            const std::size_t v_off = r * kv_row_stride + stream_count * dim;

            float sum_h2 = 0.0f;
            float sum_k2 = 0.0f;
            float sum_dot = 0.0f;

            if constexpr (Vec4) {
                for (std::size_t d4 = tid; d4 < dim4; d4 += kEngramAddBlockSize) {
                    const u32x4 h_raw = load_u32x4(h_row, d4);
                    float kv4[4];
                    float qw4[4];
                    float kw4[4];
                    load4<KvBf16>(kv, k_off, d4, kv4);
                    load4<QwBf16>(q_weight, w_off, d4, qw4);
                    load4<KwBf16>(k_weight, w_off, d4, kw4);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float hv = __uint_as_float(h_raw[c]);
                        const float kval = kv4[c];
                        sum_h2 = fmaf(hv, hv, sum_h2);
                        sum_k2 = fmaf(kval, kval, sum_k2);
                        sum_dot = fmaf(hv * kval, qw4[c] * kw4[c], sum_dot);
                    }
                }
            } else {
                const auto* h_g = as_global(h_row);
                for (std::size_t d = tid; d < dim; d += kEngramAddBlockSize) {
                    const float hv = h_g[d];
                    const float kval = load1<KvBf16>(kv, k_off, d);
                    const float qw = load1<QwBf16>(q_weight, w_off, d);
                    const float kw = load1<KwBf16>(k_weight, w_off, d);
                    sum_h2 = fmaf(hv, hv, sum_h2);
                    sum_k2 = fmaf(kval, kval, sum_k2);
                    sum_dot = fmaf(hv * kval, qw * kw, sum_dot);
                }
            }

            sum_h2 = wave_sum(sum_h2);
            sum_k2 = wave_sum(sum_k2);
            sum_dot = wave_sum(sum_dot);
            if (lane == 0u) {
                red[0][wave] = sum_h2;
                red[1][wave] = sum_k2;
                red[2][wave] = sum_dot;
            }
            lds_barrier();

            if (tid == 0u) {
                float total_h2 = 0.0f;
                float total_k2 = 0.0f;
                float total_dot = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    total_h2 += red[0][w];
                    total_k2 += red[1][w];
                    total_dot += red[2][w];
                }
                const float rstd = rsqrtf(total_h2 * inv_dim + eps) * rsqrtf(total_k2 * inv_dim + eps);
                const float dot = total_dot * rstd * inv_sqrt_dim;
                const float t = copysignf(sqrtf(fmaxf(fabsf(dot), gate_eps)), dot);
                gate_s = 1.0f / (1.0f + expf(-t));
            }
            lds_barrier();

            const float gate = gate_s;
            if constexpr (Vec4) {
                for (std::size_t d4 = tid; d4 < dim4; d4 += kEngramAddBlockSize) {
                    const u32x4 h_raw = load_u32x4(h_row, d4);
                    float v4[4];
                    load4<KvBf16>(kv, v_off, d4, v4);
                    u32x4 o_raw;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        o_raw[c] = __float_as_uint(fmaf(gate, v4[c], __uint_as_float(h_raw[c])));
                    }
                    store_u32x4(o_row, d4, o_raw);
                }
            } else {
                const auto* h_g = as_global(h_row);
                auto* o_g = as_global_mut(o_row);
                for (std::size_t d = tid; d < dim; d += kEngramAddBlockSize) {
                    const float val = load1<KvBf16>(kv, v_off, d);
                    o_g[d] = fmaf(gate, val, h_g[d]);
                }
            }
        }
    }
}

template <bool KvBf16, bool QwBf16, bool KwBf16, bool Vec4>
void dispatch_engram_add_typed(
    const float* streams,
    const void* kv,
    const void* q_weight,
    const void* k_weight,
    float* out,
    const void* image_mask,
    EngramMaskKind mask_kind,
    std::size_t rows,
    std::size_t stream_count,
    std::size_t dim,
    EngramAddParams params,
    EngramAddLaunchConfig config,
    hipStream_t stream) {
    engram_add_kernel<KvBf16, QwBf16, KwBf16, Vec4>
        <<<dim3(config.grid_x, config.grid_y), dim3(config.block_x), 0, stream>>>(
            streams,
            kv,
            q_weight,
            k_weight,
            out,
            image_mask,
            mask_kind,
            rows,
            stream_count,
            dim,
            params.eps,
            params.gate_eps);
    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace

void launch_engram_add_kernel(
    const float* streams,
    const void* kv,
    DataType kv_dtype,
    const void* q_weight,
    DataType q_weight_dtype,
    const void* k_weight,
    DataType k_weight_dtype,
    float* out,
    const void* image_mask,
    EngramMaskKind mask_kind,
    std::size_t rows,
    std::size_t stream_count,
    std::size_t dim,
    EngramAddParams params,
    EngramAddLaunchConfig config,
    hipStream_t stream) {
    if (config.grid_x == 0u || config.grid_y == 0u || config.block_x == 0u) {
        return;
    }

    const unsigned kv_bf16 = (kv_dtype == DataType::BF16) ? 8u : 0u;
    const unsigned qw_bf16 = (q_weight_dtype == DataType::BF16) ? 4u : 0u;
    const unsigned kw_bf16 = (k_weight_dtype == DataType::BF16) ? 2u : 0u;
    const unsigned vec4 = config.vectorized ? 1u : 0u;
    const unsigned key = kv_bf16 | qw_bf16 | kw_bf16 | vec4;

    switch (key) {
        case 0u:
            dispatch_engram_add_typed<false, false, false, false>(
                streams,
                kv,
                q_weight,
                k_weight,
                out,
                image_mask,
                mask_kind,
                rows,
                stream_count,
                dim,
                params,
                config,
                stream);
            return;
        case 1u:
            dispatch_engram_add_typed<false, false, false, true>(
                streams,
                kv,
                q_weight,
                k_weight,
                out,
                image_mask,
                mask_kind,
                rows,
                stream_count,
                dim,
                params,
                config,
                stream);
            return;
        case 2u:
            dispatch_engram_add_typed<false, false, true, false>(
                streams,
                kv,
                q_weight,
                k_weight,
                out,
                image_mask,
                mask_kind,
                rows,
                stream_count,
                dim,
                params,
                config,
                stream);
            return;
        case 3u:
            dispatch_engram_add_typed<false, false, true, true>(
                streams,
                kv,
                q_weight,
                k_weight,
                out,
                image_mask,
                mask_kind,
                rows,
                stream_count,
                dim,
                params,
                config,
                stream);
            return;
        case 4u:
            dispatch_engram_add_typed<false, true, false, false>(
                streams,
                kv,
                q_weight,
                k_weight,
                out,
                image_mask,
                mask_kind,
                rows,
                stream_count,
                dim,
                params,
                config,
                stream);
            return;
        case 5u:
            dispatch_engram_add_typed<false, true, false, true>(
                streams,
                kv,
                q_weight,
                k_weight,
                out,
                image_mask,
                mask_kind,
                rows,
                stream_count,
                dim,
                params,
                config,
                stream);
            return;
        case 6u:
            dispatch_engram_add_typed<false, true, true, false>(
                streams,
                kv,
                q_weight,
                k_weight,
                out,
                image_mask,
                mask_kind,
                rows,
                stream_count,
                dim,
                params,
                config,
                stream);
            return;
        case 7u:
            dispatch_engram_add_typed<false, true, true, true>(
                streams,
                kv,
                q_weight,
                k_weight,
                out,
                image_mask,
                mask_kind,
                rows,
                stream_count,
                dim,
                params,
                config,
                stream);
            return;
        case 8u:
            dispatch_engram_add_typed<true, false, false, false>(
                streams,
                kv,
                q_weight,
                k_weight,
                out,
                image_mask,
                mask_kind,
                rows,
                stream_count,
                dim,
                params,
                config,
                stream);
            return;
        case 9u:
            dispatch_engram_add_typed<true, false, false, true>(
                streams,
                kv,
                q_weight,
                k_weight,
                out,
                image_mask,
                mask_kind,
                rows,
                stream_count,
                dim,
                params,
                config,
                stream);
            return;
        case 10u:
            dispatch_engram_add_typed<true, false, true, false>(
                streams,
                kv,
                q_weight,
                k_weight,
                out,
                image_mask,
                mask_kind,
                rows,
                stream_count,
                dim,
                params,
                config,
                stream);
            return;
        case 11u:
            dispatch_engram_add_typed<true, false, true, true>(
                streams,
                kv,
                q_weight,
                k_weight,
                out,
                image_mask,
                mask_kind,
                rows,
                stream_count,
                dim,
                params,
                config,
                stream);
            return;
        case 12u:
            dispatch_engram_add_typed<true, true, false, false>(
                streams,
                kv,
                q_weight,
                k_weight,
                out,
                image_mask,
                mask_kind,
                rows,
                stream_count,
                dim,
                params,
                config,
                stream);
            return;
        case 13u:
            dispatch_engram_add_typed<true, true, false, true>(
                streams,
                kv,
                q_weight,
                k_weight,
                out,
                image_mask,
                mask_kind,
                rows,
                stream_count,
                dim,
                params,
                config,
                stream);
            return;
        case 14u:
            dispatch_engram_add_typed<true, true, true, false>(
                streams,
                kv,
                q_weight,
                k_weight,
                out,
                image_mask,
                mask_kind,
                rows,
                stream_count,
                dim,
                params,
                config,
                stream);
            return;
        case 15u:
            dispatch_engram_add_typed<true, true, true, true>(
                streams,
                kv,
                q_weight,
                k_weight,
                out,
                image_mask,
                mask_kind,
                rows,
                stream_count,
                dim,
                params,
                config,
                stream);
            return;
        default: throw std::invalid_argument("amiom::ops::engram_add: invalid kernel dispatch key");
    }
}

}  // namespace amiom::ops::detail
