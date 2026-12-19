// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "amiom/error.hpp"
#include "ops/stream_mean/stream_mean_detail.hpp"

namespace amiom::ops::detail {

namespace {

// Local gfx1201 helpers (zero sibling op dependencies).
#define R4D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

using u32x4 = unsigned int __attribute__((ext_vector_type(4)));

#ifdef __HIP_DEVICE_COMPILE__
#define SM_GLOBAL __attribute__((address_space(1)))
#define SM_CONST __attribute__((address_space(4)))
#else
#define SM_GLOBAL
#define SM_CONST
#endif

template <class T>
__device__ __forceinline__ SM_GLOBAL T* as_global_mut(T* p) {
    return (SM_GLOBAL T*)p;
}

__device__ __forceinline__ std::uintptr_t readfirstlane_addr(const void* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    const auto u = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p));
    const auto lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u)));
    const auto hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u >> 32u)));
    return static_cast<std::uintptr_t>((static_cast<std::uint64_t>(hi) << 32u) | lo);
#else
    return reinterpret_cast<std::uintptr_t>(p);
#endif
}

template <class T>
const __device__ __forceinline__ SM_CONST T* uniform_const(const T* p) {
    return (const SM_CONST T*)reinterpret_cast<const T*>(readfirstlane_addr(p));
}

template <class T>
const __device__ __forceinline__ SM_GLOBAL T* uniform_global(const T* p) {
    return (const SM_GLOBAL T*)reinterpret_cast<const T*>(readfirstlane_addr(p));
}

template <class T, bool DecodeNT>
__device__ __forceinline__ T load_elem(const T* base, std::uint64_t idx) {
    if constexpr (DecodeNT) {
        return __builtin_nontemporal_load(uniform_global(base) + idx);
    } else {
        return uniform_const(base)[idx];
    }
}

__device__ __forceinline__ float mean4_f32(float s0, float s1, float s2, float s3) {
    return (((s0 + s1) + s2) + s3) * 0.25f;
}

// Round F32 to BF16 using RNE into the upper 16 bits, preserving quiet NaNs (matching BFloat16::from_float_rne).
__device__ __forceinline__ std::uint32_t bf16_hi_rne_qnan(float f) {
    const std::uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return u | 0x00400000u;
    }
    return u + 0x7FFFu + ((u >> 16u) & 1u);
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_rne(float f) {
    return static_cast<std::uint16_t>(bf16_hi_rne_qnan(f) >> 16u);
}

__device__ __forceinline__ std::uint32_t bf16_pack_hi(std::uint32_t lo_hi, std::uint32_t hi_hi) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(hi_hi, lo_hi, 0x07060302u);
#else
    return (lo_hi >> 16u) | (hi_hi & 0xFFFF0000u);
#endif
}

template <bool DecodeNT>
__global__ __launch_bounds__(kStreamMaxBlockThreads) R4D_WAVES(8) void stream_mean_f32_vec_kernel(
    const u32x4* __restrict__ streams,
    u32x4* __restrict__ out,
    std::uint64_t rows,
    std::uint64_t vec_dim,
    std::uint64_t vec_out_cols,
    std::uint64_t vec_out_off) {
    const std::uint64_t x0 = static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
                             static_cast<std::uint64_t>(threadIdx.x);
    if (x0 >= vec_dim) {
        return;
    }
    const std::uint64_t x_stride = static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
    SM_GLOBAL u32x4* out_g = as_global_mut(out);

    for (std::uint64_t r = static_cast<std::uint64_t>(blockIdx.y); r < rows;
         r += static_cast<std::uint64_t>(gridDim.y)) {
        const std::uint64_t s0_base = (r * 4u) * vec_dim;
        const std::uint64_t s1_base = s0_base + vec_dim;
        const std::uint64_t s2_base = s1_base + vec_dim;
        const std::uint64_t s3_base = s2_base + vec_dim;
        const std::uint64_t out_base = r * vec_out_cols + vec_out_off;

        for (std::uint64_t v = x0; v < vec_dim; v += x_stride) {
            const u32x4 a0 = load_elem<u32x4, DecodeNT>(streams, s0_base + v);
            const u32x4 a1 = load_elem<u32x4, DecodeNT>(streams, s1_base + v);
            const u32x4 a2 = load_elem<u32x4, DecodeNT>(streams, s2_base + v);
            const u32x4 a3 = load_elem<u32x4, DecodeNT>(streams, s3_base + v);

            u32x4 res;
#pragma unroll
            for (std::uint32_t i = 0u; i < 4u; ++i) {
                const float m = mean4_f32(
                    __uint_as_float(a0[i]), __uint_as_float(a1[i]), __uint_as_float(a2[i]), __uint_as_float(a3[i]));
                res[i] = __float_as_uint(m);
            }
            out_g[out_base + v] = res;
        }
    }
}

template <bool DecodeNT>
__global__ __launch_bounds__(kStreamMaxBlockThreads) R4D_WAVES(8) void stream_mean_bf16_vec_kernel(
    const u32x4* __restrict__ streams,
    u32x4* __restrict__ out,
    std::uint64_t rows,
    std::uint64_t vec8_dim,
    std::uint64_t vec8_out_cols,
    std::uint64_t vec8_out_off) {
    const std::uint64_t x0 = static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
                             static_cast<std::uint64_t>(threadIdx.x);
    if (x0 >= vec8_dim) {
        return;
    }
    const std::uint64_t x_stride = static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
    const std::uint64_t vec4_dim = vec8_dim * 2u;
    SM_GLOBAL u32x4* out_g = as_global_mut(out);

    for (std::uint64_t r = static_cast<std::uint64_t>(blockIdx.y); r < rows;
         r += static_cast<std::uint64_t>(gridDim.y)) {
        const std::uint64_t s0_base = (r * 4u) * vec4_dim;
        const std::uint64_t s1_base = s0_base + vec4_dim;
        const std::uint64_t s2_base = s1_base + vec4_dim;
        const std::uint64_t s3_base = s2_base + vec4_dim;
        const std::uint64_t out_base = r * vec8_out_cols + vec8_out_off;

        for (std::uint64_t u = x0; u < vec8_dim; u += x_stride) {
            const std::uint64_t v0 = u * 2u;
            const std::uint64_t v1 = v0 + 1u;

            const u32x4 a0 = load_elem<u32x4, DecodeNT>(streams, s0_base + v0);
            const u32x4 a1 = load_elem<u32x4, DecodeNT>(streams, s1_base + v0);
            const u32x4 a2 = load_elem<u32x4, DecodeNT>(streams, s2_base + v0);
            const u32x4 a3 = load_elem<u32x4, DecodeNT>(streams, s3_base + v0);

            const u32x4 b0 = load_elem<u32x4, DecodeNT>(streams, s0_base + v1);
            const u32x4 b1 = load_elem<u32x4, DecodeNT>(streams, s1_base + v1);
            const u32x4 b2 = load_elem<u32x4, DecodeNT>(streams, s2_base + v1);
            const u32x4 b3 = load_elem<u32x4, DecodeNT>(streams, s3_base + v1);

            const float m0 = mean4_f32(
                __uint_as_float(a0[0]), __uint_as_float(a1[0]), __uint_as_float(a2[0]), __uint_as_float(a3[0]));
            const float m1 = mean4_f32(
                __uint_as_float(a0[1]), __uint_as_float(a1[1]), __uint_as_float(a2[1]), __uint_as_float(a3[1]));
            const float m2 = mean4_f32(
                __uint_as_float(a0[2]), __uint_as_float(a1[2]), __uint_as_float(a2[2]), __uint_as_float(a3[2]));
            const float m3 = mean4_f32(
                __uint_as_float(a0[3]), __uint_as_float(a1[3]), __uint_as_float(a2[3]), __uint_as_float(a3[3]));

            const float m4 = mean4_f32(
                __uint_as_float(b0[0]), __uint_as_float(b1[0]), __uint_as_float(b2[0]), __uint_as_float(b3[0]));
            const float m5 = mean4_f32(
                __uint_as_float(b0[1]), __uint_as_float(b1[1]), __uint_as_float(b2[1]), __uint_as_float(b3[1]));
            const float m6 = mean4_f32(
                __uint_as_float(b0[2]), __uint_as_float(b1[2]), __uint_as_float(b2[2]), __uint_as_float(b3[2]));
            const float m7 = mean4_f32(
                __uint_as_float(b0[3]), __uint_as_float(b1[3]), __uint_as_float(b2[3]), __uint_as_float(b3[3]));

            u32x4 packed;
            packed[0] = bf16_pack_hi(bf16_hi_rne_qnan(m0), bf16_hi_rne_qnan(m1));
            packed[1] = bf16_pack_hi(bf16_hi_rne_qnan(m2), bf16_hi_rne_qnan(m3));
            packed[2] = bf16_pack_hi(bf16_hi_rne_qnan(m4), bf16_hi_rne_qnan(m5));
            packed[3] = bf16_pack_hi(bf16_hi_rne_qnan(m6), bf16_hi_rne_qnan(m7));
            out_g[out_base + u] = packed;
        }
    }
}

template <class OutElem, bool DecodeNT>
__global__ __launch_bounds__(kStreamMaxBlockThreads) R4D_WAVES(8) void stream_mean_scalar_kernel(
    const float* __restrict__ streams,
    OutElem* __restrict__ out,
    std::uint64_t rows,
    std::uint64_t dim,
    std::uint64_t out_cols,
    std::uint64_t out_col_offset) {
    const std::uint64_t x0 = static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
                             static_cast<std::uint64_t>(threadIdx.x);
    if (x0 >= dim) {
        return;
    }
    const std::uint64_t x_stride = static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
    SM_GLOBAL OutElem* out_g = as_global_mut(out);

    for (std::uint64_t r = static_cast<std::uint64_t>(blockIdx.y); r < rows;
         r += static_cast<std::uint64_t>(gridDim.y)) {
        const std::uint64_t s0_base = (r * 4u) * dim;
        const std::uint64_t s1_base = s0_base + dim;
        const std::uint64_t s2_base = s1_base + dim;
        const std::uint64_t s3_base = s2_base + dim;
        const std::uint64_t out_base = r * out_cols + out_col_offset;

        for (std::uint64_t d = x0; d < dim; d += x_stride) {
            const float s0 = load_elem<float, DecodeNT>(streams, s0_base + d);
            const float s1 = load_elem<float, DecodeNT>(streams, s1_base + d);
            const float s2 = load_elem<float, DecodeNT>(streams, s2_base + d);
            const float s3 = load_elem<float, DecodeNT>(streams, s3_base + d);
            const float m = mean4_f32(s0, s1, s2, s3);
            if constexpr (sizeof(OutElem) == 4u) {
                out_g[out_base + d] = m;
            } else {
                out_g[out_base + d] = f32_to_bf16_rne(m);
            }
        }
    }
}

template <bool DecodeNT>
__global__ __launch_bounds__(kStreamMaxBlockThreads) R4D_WAVES(8) void stream_expand_f32_vec_kernel(
    const u32x4* __restrict__ embed, u32x4* __restrict__ out, std::uint64_t rows, std::uint64_t vec_dim) {
    const std::uint64_t x0 = static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
                             static_cast<std::uint64_t>(threadIdx.x);
    if (x0 >= vec_dim) {
        return;
    }
    const std::uint64_t x_stride = static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
    SM_GLOBAL u32x4* out_g = as_global_mut(out);

    for (std::uint64_t r = static_cast<std::uint64_t>(blockIdx.y); r < rows;
         r += static_cast<std::uint64_t>(gridDim.y)) {
        const std::uint64_t in_base = r * vec_dim;
        const std::uint64_t s0_base = (r * 4u) * vec_dim;
        const std::uint64_t s1_base = s0_base + vec_dim;
        const std::uint64_t s2_base = s1_base + vec_dim;
        const std::uint64_t s3_base = s2_base + vec_dim;

        for (std::uint64_t v = x0; v < vec_dim; v += x_stride) {
            const u32x4 val = load_elem<u32x4, DecodeNT>(embed, in_base + v);
            out_g[s0_base + v] = val;
            out_g[s1_base + v] = val;
            out_g[s2_base + v] = val;
            out_g[s3_base + v] = val;
        }
    }
}

template <bool DecodeNT>
__global__ __launch_bounds__(kStreamMaxBlockThreads) R4D_WAVES(8) void stream_expand_bf16_vec_kernel(
    const u32x4* __restrict__ embed, u32x4* __restrict__ out, std::uint64_t rows, std::uint64_t vec8_dim) {
    const std::uint64_t x0 = static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
                             static_cast<std::uint64_t>(threadIdx.x);
    if (x0 >= vec8_dim) {
        return;
    }
    const std::uint64_t x_stride = static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
    const std::uint64_t vec4_dim = vec8_dim * 2u;
    SM_GLOBAL u32x4* out_g = as_global_mut(out);

    for (std::uint64_t r = static_cast<std::uint64_t>(blockIdx.y); r < rows;
         r += static_cast<std::uint64_t>(gridDim.y)) {
        const std::uint64_t in_base = r * vec8_dim;
        const std::uint64_t s0_base = (r * 4u) * vec4_dim;
        const std::uint64_t s1_base = s0_base + vec4_dim;
        const std::uint64_t s2_base = s1_base + vec4_dim;
        const std::uint64_t s3_base = s2_base + vec4_dim;

        for (std::uint64_t u = x0; u < vec8_dim; u += x_stride) {
            const u32x4 raw = load_elem<u32x4, DecodeNT>(embed, in_base + u);
            const u32x4 lo_f32 = {raw[0] << 16u, raw[0] & 0xFFFF0000u, raw[1] << 16u, raw[1] & 0xFFFF0000u};
            const u32x4 hi_f32 = {raw[2] << 16u, raw[2] & 0xFFFF0000u, raw[3] << 16u, raw[3] & 0xFFFF0000u};

            const std::uint64_t v0 = u * 2u;
            const std::uint64_t v1 = v0 + 1u;
            out_g[s0_base + v0] = lo_f32;
            out_g[s0_base + v1] = hi_f32;
            out_g[s1_base + v0] = lo_f32;
            out_g[s1_base + v1] = hi_f32;
            out_g[s2_base + v0] = lo_f32;
            out_g[s2_base + v1] = hi_f32;
            out_g[s3_base + v0] = lo_f32;
            out_g[s3_base + v1] = hi_f32;
        }
    }
}

template <class InElem, bool DecodeNT>
__global__ __launch_bounds__(kStreamMaxBlockThreads) R4D_WAVES(8) void stream_expand_scalar_kernel(
    const InElem* __restrict__ embed, std::uint32_t* __restrict__ out, std::uint64_t rows, std::uint64_t dim) {
    const std::uint64_t x0 = static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
                             static_cast<std::uint64_t>(threadIdx.x);
    if (x0 >= dim) {
        return;
    }
    const std::uint64_t x_stride = static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
    SM_GLOBAL std::uint32_t* out_g = as_global_mut(out);

    for (std::uint64_t r = static_cast<std::uint64_t>(blockIdx.y); r < rows;
         r += static_cast<std::uint64_t>(gridDim.y)) {
        const std::uint64_t in_base = r * dim;
        const std::uint64_t s0_base = (r * 4u) * dim;
        const std::uint64_t s1_base = s0_base + dim;
        const std::uint64_t s2_base = s1_base + dim;
        const std::uint64_t s3_base = s2_base + dim;

        for (std::uint64_t d = x0; d < dim; d += x_stride) {
            std::uint32_t bits = 0u;
            if constexpr (sizeof(InElem) == 4u) {
                bits = load_elem<std::uint32_t, DecodeNT>(embed, in_base + d);
            } else {
                const std::uint32_t h =
                    static_cast<std::uint32_t>(load_elem<std::uint16_t, DecodeNT>(embed, in_base + d));
                bits = h << 16u;
            }
            out_g[s0_base + d] = bits;
            out_g[s1_base + d] = bits;
            out_g[s2_base + d] = bits;
            out_g[s3_base + d] = bits;
        }
    }
}

template <bool DecodeNT>
void dispatch_stream_mean(
    const float* streams,
    void* out,
    DataType out_dtype,
    std::uint64_t rows,
    std::uint64_t dim,
    std::uint64_t out_cols,
    std::uint64_t out_col_offset,
    StreamMeanPath path,
    dim3 grid,
    dim3 block,
    hipStream_t stream) {
    if (path == StreamMeanPath::Vec) {
        if (out_dtype == DataType::BF16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(stream_mean_bf16_vec_kernel<DecodeNT>),
                grid,
                block,
                0,
                stream,
                reinterpret_cast<const u32x4*>(streams),
                static_cast<u32x4*>(out),
                rows,
                dim / 8u,
                out_cols / 8u,
                out_col_offset / 8u);
        } else if (out_dtype == DataType::F32) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(stream_mean_f32_vec_kernel<DecodeNT>),
                grid,
                block,
                0,
                stream,
                reinterpret_cast<const u32x4*>(streams),
                static_cast<u32x4*>(out),
                rows,
                dim / 4u,
                out_cols / 4u,
                out_col_offset / 4u);
        } else {
            throw std::invalid_argument("amiom::ops::stream_mean: unsupported output dtype");
        }
        return;
    }

    if (out_dtype == DataType::BF16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(stream_mean_scalar_kernel<std::uint16_t, DecodeNT>),
            grid,
            block,
            0,
            stream,
            streams,
            static_cast<std::uint16_t*>(out),
            rows,
            dim,
            out_cols,
            out_col_offset);
    } else if (out_dtype == DataType::F32) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(stream_mean_scalar_kernel<float, DecodeNT>),
            grid,
            block,
            0,
            stream,
            streams,
            static_cast<float*>(out),
            rows,
            dim,
            out_cols,
            out_col_offset);
    } else {
        throw std::invalid_argument("amiom::ops::stream_mean: unsupported output dtype");
    }
}

template <bool DecodeNT>
void dispatch_stream_expand(
    const void* embed,
    float* out,
    DataType embed_dtype,
    std::uint64_t rows,
    std::uint64_t dim,
    StreamMeanPath path,
    dim3 grid,
    dim3 block,
    hipStream_t stream) {
    if (path == StreamMeanPath::Vec) {
        if (embed_dtype == DataType::BF16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(stream_expand_bf16_vec_kernel<DecodeNT>),
                grid,
                block,
                0,
                stream,
                static_cast<const u32x4*>(embed),
                reinterpret_cast<u32x4*>(out),
                rows,
                dim / 8u);
        } else if (embed_dtype == DataType::F32) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(stream_expand_f32_vec_kernel<DecodeNT>),
                grid,
                block,
                0,
                stream,
                static_cast<const u32x4*>(embed),
                reinterpret_cast<u32x4*>(out),
                rows,
                dim / 4u);
        } else {
            throw std::invalid_argument("amiom::ops::stream_expand: unsupported embed dtype");
        }
        return;
    }

    if (embed_dtype == DataType::BF16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(stream_expand_scalar_kernel<std::uint16_t, DecodeNT>),
            grid,
            block,
            0,
            stream,
            static_cast<const std::uint16_t*>(embed),
            reinterpret_cast<std::uint32_t*>(out),
            rows,
            dim);
    } else if (embed_dtype == DataType::F32) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(stream_expand_scalar_kernel<std::uint32_t, DecodeNT>),
            grid,
            block,
            0,
            stream,
            static_cast<const std::uint32_t*>(embed),
            reinterpret_cast<std::uint32_t*>(out),
            rows,
            dim);
    } else {
        throw std::invalid_argument("amiom::ops::stream_expand: unsupported embed dtype");
    }
}

}  // namespace

void launch_stream_mean_kernel(
    const float* streams,
    void* out,
    DataType out_dtype,
    std::size_t rows,
    std::size_t dim,
    std::size_t out_cols,
    std::size_t out_col_offset,
    StreamMeanPath path,
    bool use_nontemporal,
    StreamMeanLaunchConfig config,
    hipStream_t stream) {
    if (config.grid_x == 0u || config.grid_y == 0u || config.block_x == 0u) {
        return;
    }

    const dim3 grid(config.grid_x, config.grid_y, 1u);
    const dim3 block(config.block_x, 1u, 1u);
    const bool decode_nt = use_nontemporal && (rows == 1u);

    if (decode_nt) {
        dispatch_stream_mean<true>(
            streams,
            out,
            out_dtype,
            static_cast<std::uint64_t>(rows),
            static_cast<std::uint64_t>(dim),
            static_cast<std::uint64_t>(out_cols),
            static_cast<std::uint64_t>(out_col_offset),
            path,
            grid,
            block,
            stream);
    } else {
        dispatch_stream_mean<false>(
            streams,
            out,
            out_dtype,
            static_cast<std::uint64_t>(rows),
            static_cast<std::uint64_t>(dim),
            static_cast<std::uint64_t>(out_cols),
            static_cast<std::uint64_t>(out_col_offset),
            path,
            grid,
            block,
            stream);
    }

    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_stream_expand_kernel(
    const void* embed,
    float* out,
    DataType embed_dtype,
    std::size_t rows,
    std::size_t dim,
    StreamMeanPath path,
    bool use_nontemporal,
    StreamMeanLaunchConfig config,
    hipStream_t stream) {
    if (config.grid_x == 0u || config.grid_y == 0u || config.block_x == 0u) {
        return;
    }

    const dim3 grid(config.grid_x, config.grid_y, 1u);
    const dim3 block(config.block_x, 1u, 1u);
    const bool decode_nt = use_nontemporal && (rows == 1u);

    if (decode_nt) {
        dispatch_stream_expand<true>(
            embed,
            out,
            embed_dtype,
            static_cast<std::uint64_t>(rows),
            static_cast<std::uint64_t>(dim),
            path,
            grid,
            block,
            stream);
    } else {
        dispatch_stream_expand<false>(
            embed,
            out,
            embed_dtype,
            static_cast<std::uint64_t>(rows),
            static_cast<std::uint64_t>(dim),
            path,
            grid,
            block,
            stream);
    }

    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace amiom::ops::detail
