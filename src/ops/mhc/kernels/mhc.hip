// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "ops/mhc/mhc_detail.hpp"

namespace amiom::ops::detail {

namespace {

// Local gfx1201 helpers (zero sibling op dependencies).
#define R4D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

using u32x2 = unsigned int __attribute__((ext_vector_type(2)));
using u32x4 = unsigned int __attribute__((ext_vector_type(4)));

#ifdef __HIP_DEVICE_COMPILE__
#define MHC_GLOBAL __attribute__((address_space(1)))
#define MHC_CONST __attribute__((address_space(4)))
#else
#define MHC_GLOBAL
#define MHC_CONST
#endif

template <class T>
__device__ __forceinline__ const MHC_GLOBAL T* as_global(const T* p) {
    return (const MHC_GLOBAL T*)p;
}

template <class T>
__device__ __forceinline__ MHC_GLOBAL T* as_global_mut(T* p) {
    return (MHC_GLOBAL T*)p;
}

template <class T>
const __device__ __forceinline__ MHC_CONST T* uniform_const(const T* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    const auto u = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p));
    const auto lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u)));
    const auto hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u >> 32u)));
    const auto* up =
        reinterpret_cast<const T*>(static_cast<std::uintptr_t>((static_cast<std::uint64_t>(hi) << 32u) | lo));
    return (const MHC_CONST T*)up;
#else
    return (const MHC_CONST T*)p;
#endif
}

__device__ __forceinline__ float bf16w_lo(std::uint32_t w) { return __uint_as_float(w << 16u); }
__device__ __forceinline__ float bf16w_hi(std::uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ std::uint32_t ldg_u16(const std::uint16_t* p) { return *as_global(p); }

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float ndiv(float num, float den) {
#if defined(__HIP_DEVICE_COMPILE__)
    float y = __builtin_amdgcn_rcpf(den);
    y = fmaf(fmaf(-den, y, 1.0f), y, y);
    return num * y;
#else
    return num / den;
#endif
}

template <int CTRL>
__device__ __forceinline__ float dpp(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), CTRL, 0xf, 0xf, false));
#else
    return v;
#endif
}

template <int CTRL>
__device__ __forceinline__ int dppi(int v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_update_dpp(0, v, CTRL, 0xf, 0xf, false);
#else
    return v;
#endif
}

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

__device__ __forceinline__ void load_f32x4(const float* base, std::size_t vec_idx, float (&dst)[4]) {
    const u32x4 raw = as_global(reinterpret_cast<const u32x4*>(base))[vec_idx];
    dst[0] = __uint_as_float(raw[0]);
    dst[1] = __uint_as_float(raw[1]);
    dst[2] = __uint_as_float(raw[2]);
    dst[3] = __uint_as_float(raw[3]);
}

__device__ __forceinline__ void store_f32x4(float* base, std::size_t vec_idx, const float (&src)[4]) {
    u32x4 raw;
    raw[0] = __float_as_uint(src[0]);
    raw[1] = __float_as_uint(src[1]);
    raw[2] = __float_as_uint(src[2]);
    raw[3] = __float_as_uint(src[3]);
    as_global_mut(reinterpret_cast<u32x4*>(base))[vec_idx] = raw;
}

__global__ __launch_bounds__(kMhcBlockSize) R4D_WAVES(4) void hc_pre_vec4_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ pre,
    float* __restrict__ out,
    std::size_t rows,
    std::size_t dim) {
    const std::size_t dim4 = dim >> 2u;
    const std::size_t col_stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const std::size_t col_start =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + threadIdx.x;

    for (std::size_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const auto* p_row = uniform_const(pre + r * 4u);
        const float p0 = p_row[0];
        const float p1 = p_row[1];
        const float p2 = p_row[2];
        const float p3 = p_row[3];

        const float* s0 = streams + (r * 4u + 0u) * dim;
        const float* s1 = streams + (r * 4u + 1u) * dim;
        const float* s2 = streams + (r * 4u + 2u) * dim;
        const float* s3 = streams + (r * 4u + 3u) * dim;
        float* o_row = out + r * dim;

        for (std::size_t d4 = col_start; d4 < dim4; d4 += col_stride) {
            float v0[4];
            float v1[4];
            float v2[4];
            float v3[4];
            load_f32x4(s0, d4, v0);
            load_f32x4(s1, d4, v1);
            load_f32x4(s2, d4, v2);
            load_f32x4(s3, d4, v3);
            float ov[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                ov[c] = fmaf(p3, v3[c], fmaf(p2, v2[c], fmaf(p1, v1[c], p0 * v0[c])));
            }
            store_f32x4(o_row, d4, ov);
        }
    }
}

__global__ __launch_bounds__(kMhcBlockSize) R4D_WAVES(4) void hc_pre_scalar_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ pre,
    float* __restrict__ out,
    std::size_t rows,
    std::size_t dim) {
    const std::size_t col_stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const std::size_t col_start =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + threadIdx.x;

    for (std::size_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const auto* p_row = uniform_const(pre + r * 4u);
        const float p0 = p_row[0];
        const float p1 = p_row[1];
        const float p2 = p_row[2];
        const float p3 = p_row[3];

        const auto* s0 = as_global(streams + (r * 4u + 0u) * dim);
        const auto* s1 = as_global(streams + (r * 4u + 1u) * dim);
        const auto* s2 = as_global(streams + (r * 4u + 2u) * dim);
        const auto* s3 = as_global(streams + (r * 4u + 3u) * dim);
        auto* o_row = as_global_mut(out + r * dim);

        for (std::size_t d = col_start; d < dim; d += col_stride) {
            o_row[d] = fmaf(p3, s3[d], fmaf(p2, s2[d], fmaf(p1, s1[d], p0 * s0[d])));
        }
    }
}

template <bool XIsBf16>
__global__ __launch_bounds__(kMhcBlockSize) R4D_WAVES(4) void hc_post_vec4_kernel(
    const void* __restrict__ x,
    const float* residual,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    float* out,
    std::size_t rows,
    std::size_t dim) {
    const std::size_t dim4 = dim >> 2u;
    const std::size_t col_stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const std::size_t col_start =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + threadIdx.x;

    for (std::size_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const auto* p_row = uniform_const(post + r * 4u);
        const auto* c_row = uniform_const(comb + r * 16u);
        float pv[4];
        float cv[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pv[j] = p_row[j];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                cv[i][j] = c_row[i * 4 + j];
            }
        }

        const float* r0 = residual + (r * 4u + 0u) * dim;
        const float* r1 = residual + (r * 4u + 1u) * dim;
        const float* r2 = residual + (r * 4u + 2u) * dim;
        const float* r3 = residual + (r * 4u + 3u) * dim;
        float* o0 = out + (r * 4u + 0u) * dim;
        float* o1 = out + (r * 4u + 1u) * dim;
        float* o2 = out + (r * 4u + 2u) * dim;
        float* o3 = out + (r * 4u + 3u) * dim;

        for (std::size_t d4 = col_start; d4 < dim4; d4 += col_stride) {
            float xv[4];
            if constexpr (XIsBf16) {
                const auto* x_row = reinterpret_cast<const std::uint16_t*>(x) + r * dim;
                const u32x2 xw = as_global(reinterpret_cast<const u32x2*>(x_row))[d4];
                xv[0] = bf16w_lo(xw[0]);
                xv[1] = bf16w_hi(xw[0]);
                xv[2] = bf16w_lo(xw[1]);
                xv[3] = bf16w_hi(xw[1]);
            } else {
                const auto* x_row = reinterpret_cast<const float*>(x) + r * dim;
                load_f32x4(x_row, d4, xv);
            }

            // Load all 4 residual streams before storing so exact in-place out == residual is race-free.
            float v0[4];
            float v1[4];
            float v2[4];
            float v3[4];
            load_f32x4(r0, d4, v0);
            load_f32x4(r1, d4, v1);
            load_f32x4(r2, d4, v2);
            load_f32x4(r3, d4, v3);

            float* outs[4] = {o0, o1, o2, o3};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float ov[4];
                const float pj = pv[j];
                const float c0 = cv[0][j];
                const float c1 = cv[1][j];
                const float c2 = cv[2][j];
                const float c3 = cv[3][j];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float res_mix = fmaf(c3, v3[k], fmaf(c2, v2[k], fmaf(c1, v1[k], c0 * v0[k])));
                    ov[k] = fmaf(pj, xv[k], res_mix);
                }
                store_f32x4(outs[j], d4, ov);
            }
        }
    }
}

template <bool XIsBf16>
__global__ __launch_bounds__(kMhcBlockSize) R4D_WAVES(4) void hc_post_scalar_kernel(
    const void* __restrict__ x,
    const float* residual,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    float* out,
    std::size_t rows,
    std::size_t dim) {
    const std::size_t col_stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const std::size_t col_start =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + threadIdx.x;

    for (std::size_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const auto* p_row = uniform_const(post + r * 4u);
        const auto* c_row = uniform_const(comb + r * 16u);
        float pv[4];
        float cv[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pv[j] = p_row[j];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                cv[i][j] = c_row[i * 4 + j];
            }
        }

        const auto* r0 = as_global(residual + (r * 4u + 0u) * dim);
        const auto* r1 = as_global(residual + (r * 4u + 1u) * dim);
        const auto* r2 = as_global(residual + (r * 4u + 2u) * dim);
        const auto* r3 = as_global(residual + (r * 4u + 3u) * dim);
        auto* o0 = as_global_mut(out + (r * 4u + 0u) * dim);
        auto* o1 = as_global_mut(out + (r * 4u + 1u) * dim);
        auto* o2 = as_global_mut(out + (r * 4u + 2u) * dim);
        auto* o3 = as_global_mut(out + (r * 4u + 3u) * dim);

        for (std::size_t d = col_start; d < dim; d += col_stride) {
            float xv = 0.0f;
            if constexpr (XIsBf16) {
                const auto* x_row = reinterpret_cast<const std::uint16_t*>(x) + r * dim;
                xv = __uint_as_float(ldg_u16(x_row + d) << 16u);
            } else {
                const auto* x_row = as_global(reinterpret_cast<const float*>(x) + r * dim);
                xv = x_row[d];
            }

            const float v0 = r0[d];
            const float v1 = r1[d];
            const float v2 = r2[d];
            const float v3 = r3[d];

            o0[d] = fmaf(pv[0], xv, fmaf(cv[3][0], v3, fmaf(cv[2][0], v2, fmaf(cv[1][0], v1, cv[0][0] * v0))));
            o1[d] = fmaf(pv[1], xv, fmaf(cv[3][1], v3, fmaf(cv[2][1], v2, fmaf(cv[1][1], v1, cv[0][1] * v0))));
            o2[d] = fmaf(pv[2], xv, fmaf(cv[3][2], v3, fmaf(cv[2][2], v2, fmaf(cv[1][2], v1, cv[0][2] * v0))));
            o3[d] = fmaf(pv[3], xv, fmaf(cv[3][3], v3, fmaf(cv[2][3], v2, fmaf(cv[1][3], v1, cv[0][3] * v0))));
        }
    }
}

__global__ __launch_bounds__(kMhcBlockSize) R4D_WAVES(4) void hc_split_sinkhorn_kernel(
    const float* __restrict__ mixes,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    std::size_t rows,
    int sinkhorn_iters,
    float eps) {
    const auto* scale_c = uniform_const(hc_scale);
    const float s0 = scale_c[0];
    const float s1 = scale_c[1];
    const float s2 = scale_c[2];

    const auto* base_g = as_global(hc_base);
    const std::uint32_t local_row = threadIdx.x >> 4u;
    const std::uint32_t e = threadIdx.x & 15u;
    const int r = static_cast<int>(e >> 2u);
    const int sr1 = dppi<0x124>(r);
    const int sr2 = dppi<0x128>(r);

    auto col_sum = [&](float val) {
        const float y1 = dpp<0x124>(val);
        const float y2 = dpp<0x128>(val);
        const float y3 = dpp<0x12c>(val);
        float cv[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            cv[k] = (r == k) ? val : ((sr1 == k) ? y1 : ((sr2 == k) ? y2 : y3));
        }
        return ((cv[0] + cv[1]) + cv[2]) + cv[3];
    };

    const float base_pre = (e < 4u) ? base_g[e] : 0.0f;
    const float base_post = (e < 4u) ? base_g[4u + e] : 0.0f;
    const float base_comb = base_g[8u + e];

    const std::size_t row_stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(kMhcSinkhornRowsPerBlock);
    for (std::size_t row_base =
             static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kMhcSinkhornRowsPerBlock);
         row_base < rows;
         row_base += row_stride) {
        const std::size_t row = row_base + static_cast<std::size_t>(local_row);
        const bool live = row < rows;
        const std::size_t safe_row = live ? row : (rows - 1u);
        const auto* mix_row = as_global(mixes + safe_row * 24u);

        if (e < 4u) {
            const float pre_v = sigm(mix_row[e] * s0 + base_pre) + eps;
            const float post_v = 2.0f * sigm(mix_row[4u + e] * s1 + base_post);
            if (live) {
                as_global_mut(pre_out + row * 4u)[e] = pre_v;
                as_global_mut(post_out + row * 4u)[e] = post_v;
            }
        }

        float x = mix_row[8u + e] * s2 + base_comb;
        {
            const float v0 = dpp<0x00>(x);
            const float v1 = dpp<0x55>(x);
            const float v2 = dpp<0xaa>(x);
            const float v3 = dpp<0xff>(x);
            const float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
            const float ex = expf(x - mx);
            const float e0 = dpp<0x00>(ex);
            const float e1 = dpp<0x55>(ex);
            const float e2 = dpp<0xaa>(ex);
            const float e3 = dpp<0xff>(ex);
            x = ex / ((e0 + e2) + (e1 + e3)) + eps;
        }
        x = ndiv(x, col_sum(x) + eps);
        for (int it = 1; it < sinkhorn_iters; ++it) {
            const float v0 = dpp<0x00>(x);
            const float v1 = dpp<0x55>(x);
            const float v2 = dpp<0xaa>(x);
            const float v3 = dpp<0xff>(x);
            x = ndiv(x, ((v0 + v1) + (v2 + v3)) + eps);
            x = ndiv(x, col_sum(x) + eps);
        }
        if (live) {
            as_global_mut(comb_out + row * 16u)[e] = x;
        }
    }
}

template <bool DecodeNT, bool Aligned16>
__global__ __launch_bounds__(kMhcBlockSize) R4D_WAVES(4) void hc_mixes_decode_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ fn,
    float* __restrict__ out,
    std::size_t dim,
    float norm_eps) {
    const std::size_t col = blockIdx.x;
    const std::size_t row = blockIdx.y;
    const std::size_t flat_k = 4u * dim;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t wave = threadIdx.x >> 5u;

    const float* x_row = streams + row * flat_k;
    const float* fn_row = fn + col * flat_k;

    float dot = 0.0f;
    float sq = 0.0f;
    if constexpr (Aligned16) {
        const auto* x4 = as_global(reinterpret_cast<const u32x4*>(x_row));
        const auto* f4 = as_global(reinterpret_cast<const u32x4*>(fn_row));
        for (std::size_t idx = threadIdx.x; idx < dim; idx += kMhcBlockSize) {
            const u32x4 xv = x4[idx];
            u32x4 fv;
            if constexpr (DecodeNT) {
                fv = __builtin_nontemporal_load(f4 + idx);
            } else {
                fv = f4[idx];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float xf = __uint_as_float(xv[i]);
                const float ff = __uint_as_float(fv[i]);
                dot = fmaf(xf, ff, dot);
                sq = fmaf(xf, xf, sq);
            }
        }
    } else {
        const auto* xg = as_global(x_row);
        const auto* fg = as_global(fn_row);
        for (std::size_t k = threadIdx.x; k < flat_k; k += kMhcBlockSize) {
            const float xf = xg[k];
            float ff = 0.0f;
            if constexpr (DecodeNT) {
                ff = __builtin_nontemporal_load(fg + k);
            } else {
                ff = fg[k];
            }
            dot = fmaf(xf, ff, dot);
            sq = fmaf(xf, xf, sq);
        }
    }

    dot = wave_sum(dot);
    sq = wave_sum(sq);

    __shared__ float smem_dot[8];
    __shared__ float smem_sq[8];
    if (lane == 0u) {
        smem_dot[wave] = dot;
        smem_sq[wave] = sq;
    }
    lds_barrier();

    if (threadIdx.x == 0u) {
        float total_dot = 0.0f;
        float total_sq = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            total_dot += smem_dot[w];
            total_sq += smem_sq[w];
        }
        const float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(flat_k)) + norm_eps);
        as_global_mut(out + row * 24u)[col] = total_dot * inv_rms;
    }
}

template <bool Aligned16>
__global__ __launch_bounds__(kMhcBlockSize) R4D_WAVES(4) void hc_mixes_prefill_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ fn,
    float* __restrict__ out,
    std::size_t rows,
    std::size_t dim,
    float norm_eps) {
    constexpr std::size_t kTileK = 1024u;
    __shared__ alignas(16) float x_tile[kTileK];

    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::size_t c0 = static_cast<std::size_t>(wave) * 3u;
    const std::size_t flat_k = 4u * dim;

    const float* f0_base = fn + (c0 + 0u) * flat_k;
    const float* f1_base = fn + (c0 + 1u) * flat_k;
    const float* f2_base = fn + (c0 + 2u) * flat_k;

    for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const float* x_row = streams + row * flat_k;
        float dot0 = 0.0f;
        float dot1 = 0.0f;
        float dot2 = 0.0f;
        float sq = 0.0f;

        for (std::size_t k0 = 0u; k0 < flat_k; k0 += kTileK) {
            const std::size_t rem = flat_k - k0;
            const std::size_t tile_len = (rem < kTileK) ? rem : kTileK;

            if constexpr (Aligned16) {
                const std::size_t tile_len4 = tile_len >> 2u;
                if (threadIdx.x < tile_len4) {
                    reinterpret_cast<u32x4*>(x_tile)[threadIdx.x] =
                        as_global(reinterpret_cast<const u32x4*>(x_row + k0))[threadIdx.x];
                }
                lds_barrier();

                const auto* xt4 = reinterpret_cast<const u32x4*>(x_tile);
                const auto* f0_4 = as_global(reinterpret_cast<const u32x4*>(f0_base + k0));
                const auto* f1_4 = as_global(reinterpret_cast<const u32x4*>(f1_base + k0));
                const auto* f2_4 = as_global(reinterpret_cast<const u32x4*>(f2_base + k0));
                for (std::size_t t4 = lane; t4 < tile_len4; t4 += 32u) {
                    const u32x4 xv = xt4[t4];
                    const u32x4 fv0 = f0_4[t4];
                    const u32x4 fv1 = f1_4[t4];
                    const u32x4 fv2 = f2_4[t4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float xf = __uint_as_float(xv[i]);
                        sq = fmaf(xf, xf, sq);
                        dot0 = fmaf(xf, __uint_as_float(fv0[i]), dot0);
                        dot1 = fmaf(xf, __uint_as_float(fv1[i]), dot1);
                        dot2 = fmaf(xf, __uint_as_float(fv2[i]), dot2);
                    }
                }
            } else {
                const auto* xg = as_global(x_row + k0);
                for (std::size_t t = threadIdx.x; t < tile_len; t += kMhcBlockSize) {
                    x_tile[t] = xg[t];
                }
                lds_barrier();

                const auto* f0g = as_global(f0_base + k0);
                const auto* f1g = as_global(f1_base + k0);
                const auto* f2g = as_global(f2_base + k0);
                for (std::size_t t = lane; t < tile_len; t += 32u) {
                    const float xf = x_tile[t];
                    sq = fmaf(xf, xf, sq);
                    dot0 = fmaf(xf, f0g[t], dot0);
                    dot1 = fmaf(xf, f1g[t], dot1);
                    dot2 = fmaf(xf, f2g[t], dot2);
                }
            }
            lds_barrier();
        }

        const float row_sq = wave_sum(sq);
        const float inv_rms = rsqrtf(row_sq * (1.0f / static_cast<float>(flat_k)) + norm_eps);
        const float r0 = wave_sum(dot0) * inv_rms;
        const float r1 = wave_sum(dot1) * inv_rms;
        const float r2 = wave_sum(dot2) * inv_rms;
        if (lane == 0u) {
            auto* o_row = as_global_mut(out + row * 24u);
            o_row[c0 + 0u] = r0;
            o_row[c0 + 1u] = r1;
            o_row[c0 + 2u] = r2;
        }
    }
}

}  // namespace

void launch_hc_mixes_kernel(
    const float* streams,
    const float* fn,
    float* out,
    std::size_t rows,
    std::size_t dim,
    float norm_eps,
    HcMixesLaunchConfig config,
    hipStream_t stream) {
    if (rows == 0u || dim == 0u || config.grid_x == 0u || config.grid_y == 0u || config.block_x == 0u) {
        return;
    }

    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(streams) & 15u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(fn) & 15u) == 0u);
    const dim3 grid(config.grid_x, config.grid_y);
    const dim3 block(config.block_x);

    if (config.use_prefill) {
        if (aligned16) {
            hc_mixes_prefill_kernel<true><<<grid, block, 0, stream>>>(streams, fn, out, rows, dim, norm_eps);
        } else {
            hc_mixes_prefill_kernel<false><<<grid, block, 0, stream>>>(streams, fn, out, rows, dim, norm_eps);
        }
    } else {
        const bool decode_nt = config.use_nontemporal_fn && (rows == 1u);
        if (decode_nt) {
            if (aligned16) {
                hc_mixes_decode_kernel<true, true><<<grid, block, 0, stream>>>(streams, fn, out, dim, norm_eps);
            } else {
                hc_mixes_decode_kernel<true, false><<<grid, block, 0, stream>>>(streams, fn, out, dim, norm_eps);
            }
        } else {
            if (aligned16) {
                hc_mixes_decode_kernel<false, true><<<grid, block, 0, stream>>>(streams, fn, out, dim, norm_eps);
            } else {
                hc_mixes_decode_kernel<false, false><<<grid, block, 0, stream>>>(streams, fn, out, dim, norm_eps);
            }
        }
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_hc_split_sinkhorn_kernel(
    const float* mixes,
    const float* hc_scale,
    const float* hc_base,
    float* pre_out,
    float* post_out,
    float* comb_out,
    std::size_t rows,
    int sinkhorn_iters,
    float eps,
    HcSinkhornLaunchConfig config,
    hipStream_t stream) {
    if (rows == 0u || config.grid_x == 0u || config.block_x == 0u) {
        return;
    }

    const dim3 grid(config.grid_x);
    const dim3 block(config.block_x);
    hc_split_sinkhorn_kernel<<<grid, block, 0, stream>>>(
        mixes, hc_scale, hc_base, pre_out, post_out, comb_out, rows, sinkhorn_iters, eps);
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_hc_pre_kernel(
    const float* streams,
    const float* pre,
    float* out,
    std::size_t rows,
    std::size_t dim,
    HcStreamLaunchConfig config,
    hipStream_t stream) {
    if (rows == 0u || dim == 0u || config.grid_x == 0u || config.grid_y == 0u || config.block_x == 0u) {
        return;
    }

    const dim3 grid(config.grid_x, config.grid_y);
    const dim3 block(config.block_x);
    if (config.vectorized) {
        hc_pre_vec4_kernel<<<grid, block, 0, stream>>>(streams, pre, out, rows, dim);
    } else {
        hc_pre_scalar_kernel<<<grid, block, 0, stream>>>(streams, pre, out, rows, dim);
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_hc_post_kernel(
    const void* x,
    DataType x_dtype,
    const float* residual,
    const float* post,
    const float* comb,
    float* out,
    std::size_t rows,
    std::size_t dim,
    HcStreamLaunchConfig config,
    hipStream_t stream) {
    if (rows == 0u || dim == 0u || config.grid_x == 0u || config.grid_y == 0u || config.block_x == 0u) {
        return;
    }

    const dim3 grid(config.grid_x, config.grid_y);
    const dim3 block(config.block_x);
    if (x_dtype == DataType::BF16) {
        if (config.vectorized) {
            hc_post_vec4_kernel<true><<<grid, block, 0, stream>>>(x, residual, post, comb, out, rows, dim);
        } else {
            hc_post_scalar_kernel<true><<<grid, block, 0, stream>>>(x, residual, post, comb, out, rows, dim);
        }
    } else if (x_dtype == DataType::F32) {
        if (config.vectorized) {
            hc_post_vec4_kernel<false><<<grid, block, 0, stream>>>(x, residual, post, comb, out, rows, dim);
        } else {
            hc_post_scalar_kernel<false><<<grid, block, 0, stream>>>(x, residual, post, comb, out, rows, dim);
        }
    } else {
        throw std::invalid_argument("amiom::ops::hc_post: unsupported x dtype " + std::string(dtype_name(x_dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace amiom::ops::detail
