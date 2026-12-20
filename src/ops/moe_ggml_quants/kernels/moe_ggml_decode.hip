// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "ops/moe_ggml_quants/kernels/iq_tables.cuh"
#include "ops/moe_ggml_quants/moe_ggml_quants_detail.hpp"

// Local gfx1201 (RDNA4) Wave32 helper macros (zero sibling op header dependencies).
#define R4D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

namespace amiom::ops::detail {

namespace {

using u32x2 = unsigned int __attribute__((ext_vector_type(2)));
using u32x4 = unsigned int __attribute__((ext_vector_type(4)));

template <typename T>
using GlobalPtr = const T __attribute__((address_space(1)))*;

template <typename T>
using GlobalMutPtr = T __attribute__((address_space(1)))*;

template <typename T>
using ConstPtr = const T __attribute__((address_space(4)))*;

template <typename T>
__device__ __forceinline__ GlobalPtr<T> as_global(const void* ptr) {
    return (GlobalPtr<T>)ptr;
}

template <typename T>
__device__ __forceinline__ GlobalMutPtr<T> as_global_mut(void* ptr) {
    return (GlobalMutPtr<T>)ptr;
}

template <typename T>
__device__ __forceinline__ ConstPtr<T> make_wave_uniform_const_ptr(const T* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    const std::uintptr_t u = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(u));
    const std::uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(u >> 32));
    const std::uintptr_t uniform_u = (static_cast<std::uintptr_t>(hi) << 32) | static_cast<std::uintptr_t>(lo);
    return (ConstPtr<T>)uniform_u;
#else
    return (ConstPtr<T>)ptr;
#endif
}

template <int N>
__device__ __forceinline__ std::uint32_t xor_lane_u32(std::uint32_t v) {
    static_assert(N == 1 || N == 2 || N == 4 || N == 8 || N == 16);
    if constexpr (N < 16) {
        return static_cast<std::uint32_t>(
            __builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x160 | N, 0xF, 0xF, true));
    } else {
        return static_cast<std::uint32_t>(__builtin_amdgcn_permlanex16(
            static_cast<int>(v), static_cast<int>(v), 0x76543210u, 0xFEDCBA98u, false, false));
    }
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += __uint_as_float(xor_lane_u32<16>(__float_as_uint(v)));
    v += __uint_as_float(xor_lane_u32<8>(__float_as_uint(v)));
    v += __uint_as_float(xor_lane_u32<4>(__float_as_uint(v)));
    v += __uint_as_float(xor_lane_u32<2>(__float_as_uint(v)));
    v += __uint_as_float(xor_lane_u32<1>(__float_as_uint(v)));
    return v;
}

__device__ __forceinline__ void lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
    __builtin_amdgcn_s_barrier_wait(-1);
#else
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#endif
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ std::uint32_t bf16_hi_rne_nan(float f) {
    const std::uint32_t u = __float_as_uint(f);
    const std::uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    const std::uint32_t q = u | 0x00400000u;
    return (f != f) ? q : r;
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_bits(float f) {
    return static_cast<std::uint16_t>(bf16_hi_rne_nan(f) >> 16);
}

__device__ __forceinline__ float bf16_u16_to_f32(std::uint16_t b) {
    return __uint_as_float(static_cast<std::uint32_t>(b) << 16);
}

__device__ __forceinline__ float f16_u16_to_f32(std::uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __half2float(__ushort_as_half(h));
#else
    (void)h;
    return 0.0f;
#endif
}

template <int ByteIdx>
__device__ __forceinline__ float cvt_f32_ubyte(std::uint32_t word) {
    static_assert(ByteIdx >= 0 && ByteIdx <= 3);
    float out;
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (ByteIdx == 0) {
        asm("v_cvt_f32_ubyte0 %0, %1" : "=v"(out) : "v"(word));
    } else if constexpr (ByteIdx == 1) {
        asm("v_cvt_f32_ubyte1 %0, %1" : "=v"(out) : "v"(word));
    } else if constexpr (ByteIdx == 2) {
        asm("v_cvt_f32_ubyte2 %0, %1" : "=v"(out) : "v"(word));
    } else {
        asm("v_cvt_f32_ubyte3 %0, %1" : "=v"(out) : "v"(word));
    }
#else
    out = static_cast<float>((word >> (ByteIdx * 8)) & 0xFFu);
#endif
    return out;
}

template <bool UseNt>
__device__ __forceinline__ std::uint8_t load_u8_g(const void* ptr) {
    const GlobalPtr<std::uint8_t> p = as_global<std::uint8_t>(ptr);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (UseNt) {
        return __builtin_nontemporal_load(p);
    }
#endif
    return *p;
}

template <bool UseNt>
__device__ __forceinline__ std::uint16_t load_u16_g(const void* ptr) {
    const GlobalPtr<std::uint16_t> p = as_global<std::uint16_t>(ptr);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (UseNt) {
        return __builtin_nontemporal_load(p);
    }
#endif
    return *p;
}

template <bool UseNt>
__device__ __forceinline__ std::uint32_t load_u32_a2(const void* ptr) {
    const auto* p = static_cast<const std::uint16_t*>(ptr);
    const std::uint32_t lo = load_u16_g<UseNt>(p + 0u);
    const std::uint32_t hi = load_u16_g<UseNt>(p + 1u);
    return lo | (hi << 16);
}

__device__ __forceinline__ u32x4 load_bf16x8_safe(const std::uint16_t* ptr) {
    if ((reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0u) {
        return *as_global<u32x4>(ptr);
    }
    return u32x4{
        load_u32_a2<false>(ptr + 0u),
        load_u32_a2<false>(ptr + 2u),
        load_u32_a2<false>(ptr + 4u),
        load_u32_a2<false>(ptr + 6u),
    };
}

__device__ __forceinline__ float apply_sign_bit(float mag, std::uint32_t signs, int bit) {
    const std::uint32_t s_mask = ((signs >> bit) & 1u) << 31;
    return __uint_as_float(__float_as_uint(mag) ^ s_mask);
}

template <int Rows>
__device__ __forceinline__ void iq_accum_8_rows(
    const std::uint16_t* x_base,
    std::size_t x_stride,
    std::size_t elem_idx,
    std::uint32_t g_lo,
    std::uint32_t g_hi,
    std::uint32_t signs,
    float scale,
    float (&acc)[Rows]) {
    const float w0 = apply_sign_bit(cvt_f32_ubyte<0>(g_lo), signs, 0);
    const float w1 = apply_sign_bit(cvt_f32_ubyte<1>(g_lo), signs, 1);
    const float w2 = apply_sign_bit(cvt_f32_ubyte<2>(g_lo), signs, 2);
    const float w3 = apply_sign_bit(cvt_f32_ubyte<3>(g_lo), signs, 3);
    const float w4 = apply_sign_bit(cvt_f32_ubyte<0>(g_hi), signs, 4);
    const float w5 = apply_sign_bit(cvt_f32_ubyte<1>(g_hi), signs, 5);
    const float w6 = apply_sign_bit(cvt_f32_ubyte<2>(g_hi), signs, 6);
    const float w7 = apply_sign_bit(cvt_f32_ubyte<3>(g_hi), signs, 7);

#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const u32x4 xv = load_bf16x8_safe(x_base + static_cast<std::size_t>(r) * x_stride + elem_idx);
        float sub = 0.0f;
        sub = fmaf(w0, __uint_as_float(xv[0] << 16), sub);
        sub = fmaf(w1, __uint_as_float(xv[0] & 0xFFFF0000u), sub);
        sub = fmaf(w2, __uint_as_float(xv[1] << 16), sub);
        sub = fmaf(w3, __uint_as_float(xv[1] & 0xFFFF0000u), sub);
        sub = fmaf(w4, __uint_as_float(xv[2] << 16), sub);
        sub = fmaf(w5, __uint_as_float(xv[2] & 0xFFFF0000u), sub);
        sub = fmaf(w6, __uint_as_float(xv[3] << 16), sub);
        sub = fmaf(w7, __uint_as_float(xv[3] & 0xFFFF0000u), sub);
        acc[r] = fmaf(scale, sub, acc[r]);
    }
}

template <bool OutBf16>
__device__ __forceinline__ void store_scalar_out(void* out, std::size_t idx, float val) {
    if constexpr (OutBf16) {
        *as_global_mut<std::uint16_t>(static_cast<std::uint16_t*>(out) + idx) = f32_to_bf16_bits(val);
    } else {
        *as_global_mut<float>(static_cast<float*>(out) + idx) = val;
    }
}

// --- Q8_0 (32 elems, 34 B/block): 4 blocks per wave iter (8 lanes/block, 4 elems/lane) ---

template <bool UseNt, int Rows>
__device__ __forceinline__ void decode_wave_q8_0_rows(
    const std::uint16_t* x_base,
    std::size_t x_stride,
    const std::uint8_t* w_row,
    std::size_t k,
    std::uint32_t lane,
    float (&acc)[Rows]) {
    const std::size_t k_blocks = k >> 5;
    const std::uint32_t g = lane >> 3;  // 0..3
    const std::uint32_t s = lane & 7u;  // 0..7
    const std::size_t elem_off = static_cast<std::size_t>(s) * 4u;

#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        acc[r] = 0.0f;
    }

    for (std::size_t b = g; b < k_blocks; b += 4u) {
        const std::uint8_t* blk = w_row + b * 34u;
        const float d = f16_u16_to_f32(load_u16_g<UseNt>(blk));
        const std::uint32_t q4 = load_u32_a2<UseNt>(blk + 2u + elem_off);
        const float fq0 = static_cast<float>(static_cast<std::int8_t>(q4 & 0xFFu));
        const float fq1 = static_cast<float>(static_cast<std::int8_t>((q4 >> 8) & 0xFFu));
        const float fq2 = static_cast<float>(static_cast<std::int8_t>((q4 >> 16) & 0xFFu));
        const float fq3 = static_cast<float>(static_cast<std::int8_t>((q4 >> 24) & 0xFFu));
        const std::size_t k_idx = (b << 5) + elem_off;

#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const std::uint16_t* xr = x_base + static_cast<std::size_t>(r) * x_stride + k_idx;
            const std::uint32_t x01 = load_u32_a2<false>(xr);
            const std::uint32_t x23 = load_u32_a2<false>(xr + 2u);
            const float x0 = __uint_as_float(x01 << 16);
            const float x1 = __uint_as_float(x01 & 0xFFFF0000u);
            const float x2 = __uint_as_float(x23 << 16);
            const float x3 = __uint_as_float(x23 & 0xFFFF0000u);
            const float sub = fmaf(fq0, x0, fmaf(fq1, x1, fmaf(fq2, x2, fq3 * x3)));
            acc[r] = fmaf(d, sub, acc[r]);
        }
    }
}

// --- Q6_K (256 elems, 210 B/block): 1 block per wave iter (32 lanes, 8 elems/lane) ---

template <bool UseNt, int Rows>
__device__ __forceinline__ void decode_wave_q6_k_rows(
    const std::uint16_t* x_base,
    std::size_t x_stride,
    const std::uint8_t* w_row,
    std::size_t k,
    std::uint32_t lane,
    float (&acc)[Rows]) {
    const std::size_t k_blocks = k >> 8;
    const std::uint32_t is = lane >> 4;  // 0 or 1

#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        acc[r] = 0.0f;
    }

    for (std::size_t b = 0u; b < k_blocks; ++b) {
        const std::uint8_t* blk = w_row + b * 210u;
        const std::uint8_t* ql = blk;
        const std::uint8_t* qh = blk + 128u;
        const std::uint8_t* sc = blk + 192u;
        const float d = f16_u16_to_f32(load_u16_g<UseNt>(blk + 208u));

        float sub[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            sub[r] = 0.0f;
        }

#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const std::uint32_t ql0 = load_u8_g<UseNt>(ql + j * 64u + lane);
            const std::uint32_t ql1 = load_u8_g<UseNt>(ql + j * 64u + 32u + lane);
            const std::uint32_t qhv = load_u8_g<UseNt>(qh + j * 32u + lane);

            const float s0 = static_cast<float>(static_cast<std::int8_t>(load_u8_g<UseNt>(sc + j * 8u + is + 0u)));
            const float s1 = static_cast<float>(static_cast<std::int8_t>(load_u8_g<UseNt>(sc + j * 8u + is + 2u)));
            const float s2 = static_cast<float>(static_cast<std::int8_t>(load_u8_g<UseNt>(sc + j * 8u + is + 4u)));
            const float s3 = static_cast<float>(static_cast<std::int8_t>(load_u8_g<UseNt>(sc + j * 8u + is + 6u)));

            const float w0 = s0 * static_cast<float>(static_cast<int>((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32);
            const float w1 = s1 * static_cast<float>(static_cast<int>((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32);
            const float w2 = s2 * static_cast<float>(static_cast<int>((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32);
            const float w3 = s3 * static_cast<float>(static_cast<int>((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32);

            const std::size_t base_k = (b << 8) + static_cast<std::size_t>(j) * 128u + lane;
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const std::uint16_t* xr = x_base + static_cast<std::size_t>(r) * x_stride + base_k;
                const float x0 = bf16_u16_to_f32(load_u16_g<false>(xr + 0u));
                const float x1 = bf16_u16_to_f32(load_u16_g<false>(xr + 32u));
                const float x2 = bf16_u16_to_f32(load_u16_g<false>(xr + 64u));
                const float x3 = bf16_u16_to_f32(load_u16_g<false>(xr + 96u));
                sub[r] = fmaf(w0, x0, fmaf(w1, x1, fmaf(w2, x2, fmaf(w3, x3, sub[r]))));
            }
        }

#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            acc[r] = fmaf(d, sub[r], acc[r]);
        }
    }
}

// --- Q3_K (256 elems, 110 B/block): 1 block per wave iter (32 lanes, 8 elems/lane) ---

__device__ __forceinline__ float q3k_scale_byte(std::uint32_t word, std::uint32_t byte_idx) {
    return static_cast<float>(static_cast<int>((word >> (byte_idx * 8u)) & 0xFFu) - 32);
}

template <bool UseNt, int Rows>
__device__ __forceinline__ void decode_wave_q3_k_rows(
    const std::uint16_t* x_base,
    std::size_t x_stride,
    const std::uint8_t* w_row,
    std::size_t k,
    std::uint32_t lane,
    float (&acc)[Rows]) {
    const std::size_t k_blocks = k >> 8;
    const std::uint32_t is = lane >> 4;  // 0 or 1

#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        acc[r] = 0.0f;
    }

    for (std::size_t b = 0u; b < k_blocks; ++b) {
        const std::uint8_t* blk = w_row + b * 110u;
        const std::uint32_t hm = load_u8_g<UseNt>(blk + lane);
        const std::uint32_t aux0 = load_u32_a2<UseNt>(blk + 96u);
        const std::uint32_t aux1 = load_u32_a2<UseNt>(blk + 100u);
        const std::uint32_t aux2 = load_u32_a2<UseNt>(blk + 104u);
        const float d = f16_u16_to_f32(load_u16_g<UseNt>(blk + 108u));

        const std::uint32_t u0 = (aux0 & 0x0F0F0F0Fu) | (((aux2 >> 0) & 0x03030303u) << 4);
        const std::uint32_t u1 = (aux1 & 0x0F0F0F0Fu) | (((aux2 >> 2) & 0x03030303u) << 4);
        const std::uint32_t u2 = ((aux0 >> 4) & 0x0F0F0F0Fu) | (((aux2 >> 4) & 0x03030303u) << 4);
        const std::uint32_t u3 = ((aux1 >> 4) & 0x0F0F0F0Fu) | (((aux2 >> 6) & 0x03030303u) << 4);

        float sub[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            sub[r] = 0.0f;
        }

#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const std::uint32_t q3 = load_u8_g<UseNt>(blk + 32u + j * 32u + lane);
            const std::uint32_t sw_lo = (j == 0) ? u0 : u2;
            const std::uint32_t sw_hi = (j == 0) ? u1 : u3;
            const std::uint32_t hb = hm >> (j * 4);

            const float w0 = q3k_scale_byte(sw_lo, is + 0u) *
                             static_cast<float>(static_cast<int>((q3 >> 0) & 3u) - ((hb & 1u) ? 0 : 4));
            const float w1 = q3k_scale_byte(sw_lo, is + 2u) *
                             static_cast<float>(static_cast<int>((q3 >> 2) & 3u) - ((hb & 2u) ? 0 : 4));
            const float w2 = q3k_scale_byte(sw_hi, is + 0u) *
                             static_cast<float>(static_cast<int>((q3 >> 4) & 3u) - ((hb & 4u) ? 0 : 4));
            const float w3 = q3k_scale_byte(sw_hi, is + 2u) *
                             static_cast<float>(static_cast<int>((q3 >> 6) & 3u) - ((hb & 8u) ? 0 : 4));

            const std::size_t base_k = (b << 8) + static_cast<std::size_t>(j) * 128u + lane;
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const std::uint16_t* xr = x_base + static_cast<std::size_t>(r) * x_stride + base_k;
                const float x0 = bf16_u16_to_f32(load_u16_g<false>(xr + 0u));
                const float x1 = bf16_u16_to_f32(load_u16_g<false>(xr + 32u));
                const float x2 = bf16_u16_to_f32(load_u16_g<false>(xr + 64u));
                const float x3 = bf16_u16_to_f32(load_u16_g<false>(xr + 96u));
                sub[r] = fmaf(w0, x0, fmaf(w1, x1, fmaf(w2, x2, fmaf(w3, x3, sub[r]))));
            }
        }

#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            acc[r] = fmaf(d, sub[r], acc[r]);
        }
    }
}

struct EmptyLdsLut {
    __device__ __forceinline__ void load(std::uint32_t) {}
};

template <std::uint32_t GridWords, bool WithSigns>
struct IqLdsLut {
    std::uint32_t grid[GridWords];
    std::uint8_t signs[128];

    __device__ __forceinline__ void load_from(const std::uint32_t* src_grid, std::uint32_t tid, std::uint32_t threads) {
        for (std::uint32_t i = tid; i < GridWords; i += threads) {
            grid[i] = src_grid[i];
        }
        for (std::uint32_t i = tid; i < 128u; i += threads) {
            signs[i] = kKsignsIq2xsU8[i];
        }
    }
};

template <std::uint32_t GridWords>
struct IqLdsLut<GridWords, false> {
    std::uint32_t grid[GridWords];

    __device__ __forceinline__ void load_from(const std::uint32_t* src_grid, std::uint32_t tid, std::uint32_t threads) {
        for (std::uint32_t i = tid; i < GridWords; i += threads) {
            grid[i] = src_grid[i];
        }
    }
};

template <GgmlQuantKind Kind>
struct DecodeFormatTraits;

template <>
struct DecodeFormatTraits<GgmlQuantKind::Q8_0> {
    static constexpr std::size_t kBlockElems = 32u;
    static constexpr std::size_t kBlockBytes = 34u;
    static constexpr bool kHasLdsLut = false;
    using LdsLut = EmptyLdsLut;

    __device__ __forceinline__ static void load_lut(LdsLut&, std::uint32_t, std::uint32_t) {}

    template <bool UseNt, int Rows>
    __device__ __forceinline__ static void dot_rows(
        const LdsLut&,
        const std::uint16_t* x_base,
        std::size_t x_stride,
        const std::uint8_t* w_row,
        std::size_t k,
        std::uint32_t lane,
        float (&acc)[Rows]) {
        decode_wave_q8_0_rows<UseNt, Rows>(x_base, x_stride, w_row, k, lane, acc);
    }
};

template <>
struct DecodeFormatTraits<GgmlQuantKind::Q6_K> {
    static constexpr std::size_t kBlockElems = 256u;
    static constexpr std::size_t kBlockBytes = 210u;
    static constexpr bool kHasLdsLut = false;
    using LdsLut = EmptyLdsLut;

    __device__ __forceinline__ static void load_lut(LdsLut&, std::uint32_t, std::uint32_t) {}

    template <bool UseNt, int Rows>
    __device__ __forceinline__ static void dot_rows(
        const LdsLut&,
        const std::uint16_t* x_base,
        std::size_t x_stride,
        const std::uint8_t* w_row,
        std::size_t k,
        std::uint32_t lane,
        float (&acc)[Rows]) {
        decode_wave_q6_k_rows<UseNt, Rows>(x_base, x_stride, w_row, k, lane, acc);
    }
};

template <>
struct DecodeFormatTraits<GgmlQuantKind::Q3_K> {
    static constexpr std::size_t kBlockElems = 256u;
    static constexpr std::size_t kBlockBytes = 110u;
    static constexpr bool kHasLdsLut = false;
    using LdsLut = EmptyLdsLut;

    __device__ __forceinline__ static void load_lut(LdsLut&, std::uint32_t, std::uint32_t) {}

    template <bool UseNt, int Rows>
    __device__ __forceinline__ static void dot_rows(
        const LdsLut&,
        const std::uint16_t* x_base,
        std::size_t x_stride,
        const std::uint8_t* w_row,
        std::size_t k,
        std::uint32_t lane,
        float (&acc)[Rows]) {
        decode_wave_q3_k_rows<UseNt, Rows>(x_base, x_stride, w_row, k, lane, acc);
    }
};

template <>
struct DecodeFormatTraits<GgmlQuantKind::IQ2_XXS> {
    static constexpr std::size_t kBlockElems = 256u;
    static constexpr std::size_t kBlockBytes = 66u;
    static constexpr bool kHasLdsLut = true;
    using LdsLut = IqLdsLut<512u, true>;

    __device__ __forceinline__ static void load_lut(LdsLut& lut, std::uint32_t tid, std::uint32_t threads) {
        lut.load_from(kIq2xxsGridU32, tid, threads);
    }

    template <bool UseNt, int Rows>
    __device__ __forceinline__ static void dot_rows(
        const LdsLut& lut,
        const std::uint16_t* x_base,
        std::size_t x_stride,
        const std::uint8_t* w_row,
        std::size_t k,
        std::uint32_t lane,
        float (&acc)[Rows]) {
        const std::size_t k_blocks = k >> 8;
        const std::uint32_t ib32 = lane >> 2;
        const std::uint32_t l = lane & 3u;
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            acc[r] = 0.0f;
        }
        for (std::size_t b = 0u; b < k_blocks; ++b) {
            const std::uint8_t* blk = w_row + b * 66u;
            const float d = f16_u16_to_f32(load_u16_g<UseNt>(blk));
            const std::uint32_t gidx = load_u8_g<UseNt>(blk + 2u + ib32 * 8u + l);
            const std::uint32_t w1 = load_u32_a2<UseNt>(blk + 2u + ib32 * 8u + 4u);
            const float scale = d * (0.5f + static_cast<float>(w1 >> 28)) * 0.25f;
            const std::uint32_t g_lo = lut.grid[gidx * 2u + 0u];
            const std::uint32_t g_hi = lut.grid[gidx * 2u + 1u];
            const std::uint32_t signs = lut.signs[(w1 >> (7u * l)) & 127u];
            iq_accum_8_rows<Rows>(x_base, x_stride, (b << 8) + (lane << 3), g_lo, g_hi, signs, scale, acc);
        }
    }
};

template <>
struct DecodeFormatTraits<GgmlQuantKind::IQ2_XS> {
    static constexpr std::size_t kBlockElems = 256u;
    static constexpr std::size_t kBlockBytes = 74u;
    static constexpr bool kHasLdsLut = true;
    using LdsLut = IqLdsLut<1024u, true>;

    __device__ __forceinline__ static void load_lut(LdsLut& lut, std::uint32_t tid, std::uint32_t threads) {
        lut.load_from(kIq2xsGridU32, tid, threads);
    }

    template <bool UseNt, int Rows>
    __device__ __forceinline__ static void dot_rows(
        const LdsLut& lut,
        const std::uint16_t* x_base,
        std::size_t x_stride,
        const std::uint8_t* w_row,
        std::size_t k,
        std::uint32_t lane,
        float (&acc)[Rows]) {
        const std::size_t k_blocks = k >> 8;
        const std::uint32_t ib32 = lane >> 2;
        const std::uint32_t l = lane & 3u;
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            acc[r] = 0.0f;
        }
        for (std::size_t b = 0u; b < k_blocks; ++b) {
            const std::uint8_t* blk = w_row + b * 74u;
            const float d = f16_u16_to_f32(load_u16_g<UseNt>(blk));
            const std::uint32_t qv = load_u16_g<UseNt>(blk + 2u + lane * 2u);
            const std::uint32_t sc_byte = load_u8_g<UseNt>(blk + 66u + ib32);
            const std::uint32_t ls = (l < 2u) ? (sc_byte & 0xFu) : (sc_byte >> 4);
            const float scale = d * (0.5f + static_cast<float>(ls)) * 0.25f;
            const std::uint32_t gidx = qv & 511u;
            const std::uint32_t g_lo = lut.grid[gidx * 2u + 0u];
            const std::uint32_t g_hi = lut.grid[gidx * 2u + 1u];
            const std::uint32_t signs = lut.signs[qv >> 9];
            iq_accum_8_rows<Rows>(x_base, x_stride, (b << 8) + (lane << 3), g_lo, g_hi, signs, scale, acc);
        }
    }
};

template <>
struct DecodeFormatTraits<GgmlQuantKind::IQ2_S> {
    static constexpr std::size_t kBlockElems = 256u;
    static constexpr std::size_t kBlockBytes = 82u;
    static constexpr bool kHasLdsLut = true;
    using LdsLut = IqLdsLut<2048u, false>;

    __device__ __forceinline__ static void load_lut(LdsLut& lut, std::uint32_t tid, std::uint32_t threads) {
        lut.load_from(kIq2sGridU32, tid, threads);
    }

    template <bool UseNt, int Rows>
    __device__ __forceinline__ static void dot_rows(
        const LdsLut& lut,
        const std::uint16_t* x_base,
        std::size_t x_stride,
        const std::uint8_t* w_row,
        std::size_t k,
        std::uint32_t lane,
        float (&acc)[Rows]) {
        const std::size_t k_blocks = k >> 8;
        const std::uint32_t ib32 = lane >> 2;
        const std::uint32_t l = lane & 3u;
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            acc[r] = 0.0f;
        }
        for (std::size_t b = 0u; b < k_blocks; ++b) {
            const std::uint8_t* blk = w_row + b * 82u;
            const float d = f16_u16_to_f32(load_u16_g<UseNt>(blk));
            const std::uint32_t q_lo = load_u8_g<UseNt>(blk + 2u + lane);
            const std::uint32_t signs = load_u8_g<UseNt>(blk + 34u + lane);
            const std::uint32_t qh_b = load_u8_g<UseNt>(blk + 66u + ib32);
            const std::uint32_t sc_byte = load_u8_g<UseNt>(blk + 74u + ib32);
            const std::uint32_t ls = (l < 2u) ? (sc_byte & 0xFu) : (sc_byte >> 4);
            const float scale = d * (0.5f + static_cast<float>(ls)) * 0.25f;
            const std::uint32_t gidx = q_lo | (((qh_b >> (2u * l)) & 3u) << 8);
            const std::uint32_t g_lo = lut.grid[gidx * 2u + 0u];
            const std::uint32_t g_hi = lut.grid[gidx * 2u + 1u];
            iq_accum_8_rows<Rows>(x_base, x_stride, (b << 8) + (lane << 3), g_lo, g_hi, signs, scale, acc);
        }
    }
};

template <>
struct DecodeFormatTraits<GgmlQuantKind::IQ3_XXS> {
    static constexpr std::size_t kBlockElems = 256u;
    static constexpr std::size_t kBlockBytes = 98u;
    static constexpr bool kHasLdsLut = true;
    using LdsLut = IqLdsLut<256u, true>;

    __device__ __forceinline__ static void load_lut(LdsLut& lut, std::uint32_t tid, std::uint32_t threads) {
        lut.load_from(kIq3xxsGridU32, tid, threads);
    }

    template <bool UseNt, int Rows>
    __device__ __forceinline__ static void dot_rows(
        const LdsLut& lut,
        const std::uint16_t* x_base,
        std::size_t x_stride,
        const std::uint8_t* w_row,
        std::size_t k,
        std::uint32_t lane,
        float (&acc)[Rows]) {
        const std::size_t k_blocks = k >> 8;
        const std::uint32_t ib32 = lane >> 2;
        const std::uint32_t l = lane & 3u;
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            acc[r] = 0.0f;
        }
        for (std::size_t b = 0u; b < k_blocks; ++b) {
            const std::uint8_t* blk = w_row + b * 98u;
            const float d = f16_u16_to_f32(load_u16_g<UseNt>(blk));
            const std::uint32_t q_pair = load_u16_g<UseNt>(blk + 2u + lane * 2u);
            const std::uint32_t aux = load_u32_a2<UseNt>(blk + 66u + ib32 * 4u);
            const float scale = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const std::uint32_t g_lo = lut.grid[q_pair & 0xFFu];
            const std::uint32_t g_hi = lut.grid[q_pair >> 8];
            const std::uint32_t signs = lut.signs[(aux >> (7u * l)) & 127u];
            iq_accum_8_rows<Rows>(x_base, x_stride, (b << 8) + (lane << 3), g_lo, g_hi, signs, scale, acc);
        }
    }
};

template <>
struct DecodeFormatTraits<GgmlQuantKind::IQ3_S> {
    static constexpr std::size_t kBlockElems = 256u;
    static constexpr std::size_t kBlockBytes = 110u;
    static constexpr bool kHasLdsLut = true;
    using LdsLut = IqLdsLut<512u, false>;

    __device__ __forceinline__ static void load_lut(LdsLut& lut, std::uint32_t tid, std::uint32_t threads) {
        lut.load_from(kIq3sGridU32, tid, threads);
    }

    template <bool UseNt, int Rows>
    __device__ __forceinline__ static void dot_rows(
        const LdsLut& lut,
        const std::uint16_t* x_base,
        std::size_t x_stride,
        const std::uint8_t* w_row,
        std::size_t k,
        std::uint32_t lane,
        float (&acc)[Rows]) {
        const std::size_t k_blocks = k >> 8;
        const std::uint32_t ib32 = lane >> 2;
        const std::uint32_t l = lane & 3u;
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            acc[r] = 0.0f;
        }
        for (std::size_t b = 0u; b < k_blocks; ++b) {
            const std::uint8_t* blk = w_row + b * 110u;
            const float d = f16_u16_to_f32(load_u16_g<UseNt>(blk));
            const std::uint32_t q_pair = load_u16_g<UseNt>(blk + 2u + lane * 2u);
            const std::uint32_t qh_b = load_u8_g<UseNt>(blk + 66u + ib32);
            const std::uint32_t signs = load_u8_g<UseNt>(blk + 74u + lane);
            const std::uint32_t sc_byte = load_u8_g<UseNt>(blk + 106u + (ib32 >> 1));
            const std::uint32_t ls = (ib32 & 1u) ? (sc_byte >> 4) : (sc_byte & 0xFu);
            const float scale = d * static_cast<float>(1u + 2u * ls);
            const std::uint32_t i_lo = (q_pair & 0xFFu) | (((qh_b >> (2u * l + 0u)) & 1u) << 8);
            const std::uint32_t i_hi = (q_pair >> 8) | (((qh_b >> (2u * l + 1u)) & 1u) << 8);
            const std::uint32_t g_lo = lut.grid[i_lo];
            const std::uint32_t g_hi = lut.grid[i_hi];
            iq_accum_8_rows<Rows>(x_base, x_stride, (b << 8) + (lane << 3), g_lo, g_hi, signs, scale, acc);
        }
    }
};

template <typename Fn>
__device__ __forceinline__ void for_each_small_m_chunk(std::size_t m, Fn&& fn) {
    for (std::size_t r0 = 0u; r0 < m; r0 += 4u) {
        const std::size_t rem = m - r0;
        if (rem >= 4u) {
            fn(r0, std::integral_constant<int, 4>{});
        } else if (rem == 3u) {
            fn(r0, std::integral_constant<int, 3>{});
        } else if (rem == 2u) {
            fn(r0, std::integral_constant<int, 2>{});
        } else {
            fn(r0, std::integral_constant<int, 1>{});
        }
    }
}

template <typename Traits, bool OutBf16, bool UseNt, int Rows>
__device__ __forceinline__ void decode_store_row_chunk(
    const typename Traits::LdsLut& s_lut,
    const std::uint16_t* x_rows,
    const std::uint8_t* w_row,
    void* out,
    std::size_t out_row_base,
    std::size_t col,
    std::size_t n,
    std::size_t k,
    std::uint32_t lane) {
    float acc[Rows];
    Traits::template dot_rows<UseNt, Rows>(s_lut, x_rows, k, w_row, k, lane, acc);
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const float sum = wave32_sum(acc[r]);
        if (lane == 0u) {
            store_scalar_out<OutBf16>(out, (out_row_base + static_cast<std::size_t>(r)) * n + col, sum);
        }
    }
}

template <typename Traits, bool OutBf16>
__device__ __forceinline__ void decode_store_small_m(
    const typename Traits::LdsLut& s_lut,
    const std::uint16_t* x_tile,
    const std::uint8_t* w_row,
    void* out,
    std::size_t row_base,
    std::size_t m,
    std::size_t col,
    std::size_t n,
    std::size_t k,
    std::uint32_t lane) {
    for_each_small_m_chunk(m, [&](std::size_t r0, auto rows_tag) {
        decode_store_row_chunk<Traits, OutBf16, false, decltype(rows_tag)::value>(
            s_lut, x_tile + r0 * k, w_row, out, row_base + r0, col, n, k, lane);
    });
}

template <GgmlQuantKind Kind, bool OutBf16, bool UseNt>
__global__ __launch_bounds__(kMoeGgmlDecodeThreads) R4D_WAVES(4) void ggml_gemm_decode_kernel(
    const std::uint16_t* __restrict__ x_bf16,
    const std::uint8_t* __restrict__ w_quant,
    void* __restrict__ out,
    std::size_t m,
    std::size_t n,
    std::size_t k) {
    using Traits = DecodeFormatTraits<Kind>;
    __shared__ typename Traits::LdsLut s_lut;
    const std::uint32_t tid = threadIdx.x;
    if constexpr (Traits::kHasLdsLut) {
        Traits::load_lut(s_lut, tid, kMoeGgmlDecodeThreads);
        lds_barrier();
    }

    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const std::size_t col =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kMoeGgmlDecodeColsPerCta) + wave;
    if (col >= n) {
        return;
    }

    const std::size_t row_bytes = (k / Traits::kBlockElems) * Traits::kBlockBytes;
    const std::uint8_t* w_row = w_quant + col * row_bytes;

    if constexpr (UseNt) {
        decode_store_row_chunk<Traits, OutBf16, true, 1>(s_lut, x_bf16, w_row, out, 0u, col, n, k, lane);
    } else {
        decode_store_small_m<Traits, OutBf16>(s_lut, x_bf16, w_row, out, 0u, m, col, n, k, lane);
    }
}

template <GgmlQuantKind Kind>
void launch_decode_kind(
    const std::uint16_t* x_bf16,
    const std::uint8_t* w_quant,
    void* out,
    DataType out_dtype,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    hipStream_t stream) {
    const MoeGgmlLaunchConfig cfg = compute_ggml_decode_launch_config(m, n);
    if (cfg.grid_x == 0u || cfg.block_x == 0u) {
        return;
    }
    const dim3 grid(cfg.grid_x, cfg.grid_y, cfg.grid_z);
    const dim3 block(cfg.block_x);
    const bool out_bf16 = (out_dtype == DataType::BF16);
    const bool is_m1 = (m == 1u);
    if (out_bf16 && is_m1) {
        ggml_gemm_decode_kernel<Kind, true, true><<<grid, block, 0, stream>>>(x_bf16, w_quant, out, m, n, k);
    } else if (out_bf16 && !is_m1) {
        ggml_gemm_decode_kernel<Kind, true, false><<<grid, block, 0, stream>>>(x_bf16, w_quant, out, m, n, k);
    } else if (!out_bf16 && is_m1) {
        ggml_gemm_decode_kernel<Kind, false, true><<<grid, block, 0, stream>>>(x_bf16, w_quant, out, m, n, k);
    } else {
        ggml_gemm_decode_kernel<Kind, false, false><<<grid, block, 0, stream>>>(x_bf16, w_quant, out, m, n, k);
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

__device__ __forceinline__ std::uint32_t clamp_live_rows(const std::int32_t* active_tokens, std::size_t max_tokens) {
    if (active_tokens == nullptr) {
        return static_cast<std::uint32_t>(max_tokens);
    }
    const std::int32_t raw = *make_wave_uniform_const_ptr(active_tokens);
    if (raw <= 0) {
        return 0u;
    }
    const std::size_t u = static_cast<std::size_t>(raw);
    return static_cast<std::uint32_t>((u < max_tokens) ? u : max_tokens);
}

__device__ __forceinline__ float clamped_swiglu_f32(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    const float silu_g = (g < -88.0f) ? 0.0f : (g / (1.0f + expf(-g)));
    return silu_g * u;
}

__device__ __forceinline__ void store_grouped_tile(
    GgmlGroupedTile* dst, std::uint32_t expert, std::uint32_t row_start, std::uint32_t row_count) {
    *as_global_mut<u32x4>(dst) = u32x4{expert, row_start, row_count, 0u};
}

__device__ __forceinline__ GgmlGroupedTile load_grouped_tile(const GgmlGroupedTile* src) {
    const u32x4 v = *make_wave_uniform_const_ptr(reinterpret_cast<const u32x4*>(src));
    return GgmlGroupedTile{v[0], v[1], v[2], v[3]};
}

__global__ __launch_bounds__(256) R4D_WAVES(4) void ggml_build_grouped_worklist_kernel(
    const std::int32_t* __restrict__ expert_offsets,
    std::size_t num_experts,
    std::size_t max_rows,
    std::uint32_t* __restrict__ tile_counts,
    GgmlGroupedTile* __restrict__ small_tiles,
    GgmlGroupedTile* __restrict__ wmma_tiles) {
    __shared__ std::uint32_t s_small_cnt;
    __shared__ std::uint32_t s_wmma_cnt;
    if (threadIdx.x == 0u) {
        s_small_cnt = 0u;
        s_wmma_cnt = 0u;
    }
    lds_barrier();

    for (std::size_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
        const std::int32_t raw_start = *as_global<std::int32_t>(expert_offsets + e);
        const std::int32_t raw_end = *as_global<std::int32_t>(expert_offsets + e + 1u);
        const std::size_t u0 = (raw_start > 0) ? static_cast<std::size_t>(raw_start) : 0u;
        const std::size_t u1 = (raw_end > 0) ? static_cast<std::size_t>(raw_end) : 0u;
        const std::size_t s0 = (u0 < max_rows) ? u0 : max_rows;
        const std::size_t s1 = (u1 < max_rows) ? u1 : max_rows;
        if (s1 <= s0) {
            continue;
        }
        const std::uint32_t start = static_cast<std::uint32_t>(s0);
        const std::uint32_t cnt = static_cast<std::uint32_t>(s1 - s0);
        if (cnt <= kMoeGgmlDecodeMaxM) {
            const std::uint32_t pos = atomicAdd(&s_small_cnt, 1u);
            store_grouped_tile(small_tiles + pos, static_cast<std::uint32_t>(e), start, cnt);
        } else {
            const std::uint32_t n_tiles = (cnt + kMoeGgmlWmmaBm - 1u) / kMoeGgmlWmmaBm;
            const std::uint32_t base = atomicAdd(&s_wmma_cnt, n_tiles);
            for (std::uint32_t t = 0u; t < n_tiles; ++t) {
                const std::uint32_t off = t * kMoeGgmlWmmaBm;
                const std::uint32_t rem = cnt - off;
                const std::uint32_t t_cnt = (rem < kMoeGgmlWmmaBm) ? rem : kMoeGgmlWmmaBm;
                store_grouped_tile(wmma_tiles + base + t, static_cast<std::uint32_t>(e), start + off, t_cnt);
            }
        }
    }

    lds_barrier();
    if (threadIdx.x == 0u) {
        *as_global_mut<std::uint32_t>(tile_counts + 0u) = s_small_cnt;
        *as_global_mut<std::uint32_t>(tile_counts + 1u) = s_wmma_cnt;
    }
}

template <GgmlQuantKind Kind, bool OutBf16>
__global__ __launch_bounds__(kMoeGgmlDecodeThreads) R4D_WAVES(4) void ggml_grouped_small_kernel(
    const std::uint16_t* __restrict__ x_sorted,
    const std::uint8_t* __restrict__ w_stacked,
    const std::uint32_t* __restrict__ tile_counts,
    const GgmlGroupedTile* __restrict__ small_tiles,
    void* __restrict__ out,
    std::size_t n,
    std::size_t k) {
    using Traits = DecodeFormatTraits<Kind>;
    __shared__ typename Traits::LdsLut s_lut;

    const std::uint32_t num_small = *make_wave_uniform_const_ptr(tile_counts + 0u);
    if (blockIdx.y >= num_small) {
        return;
    }

    const std::uint32_t tid = threadIdx.x;
    if constexpr (Traits::kHasLdsLut) {
        Traits::load_lut(s_lut, tid, kMoeGgmlDecodeThreads);
        lds_barrier();
    }

    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const std::size_t col =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kMoeGgmlDecodeColsPerCta) + wave;
    if (col >= n) {
        return;
    }

    const std::size_t row_bytes = (k / Traits::kBlockElems) * Traits::kBlockBytes;
    const std::size_t expert_w_stride = n * row_bytes;

    for (std::uint32_t ti = blockIdx.y; ti < num_small; ti += gridDim.y) {
        const GgmlGroupedTile tile = load_grouped_tile(small_tiles + ti);
        const std::uint8_t* w_row =
            w_stacked + static_cast<std::size_t>(tile.expert) * expert_w_stride + col * row_bytes;
        const std::size_t r_start = static_cast<std::size_t>(tile.row_start);
        const std::size_t m = static_cast<std::size_t>(tile.row_count);
        const std::uint16_t* x_tile = x_sorted + r_start * k;

        if (m == 1u) {
            decode_store_row_chunk<Traits, OutBf16, true, 1>(s_lut, x_tile, w_row, out, r_start, col, n, k, lane);
        } else {
            decode_store_small_m<Traits, OutBf16>(s_lut, x_tile, w_row, out, r_start, m, col, n, k, lane);
        }
    }
}

template <typename Traits, bool UseNt, int Rows>
__device__ __forceinline__ void fused_gate_up_store_row_chunk(
    const typename Traits::LdsLut& s_lut,
    const std::uint16_t* x_rows,
    const std::uint8_t* w1_row,
    const std::uint8_t* w3_row,
    const float* sorted_weights,
    float swiglu_limit,
    std::uint16_t* h_out,
    std::size_t out_row_base,
    std::size_t col,
    std::size_t inter_dim,
    std::size_t dim,
    std::uint32_t lane) {
    float g_acc[Rows];
    float u_acc[Rows];
    Traits::template dot_rows<UseNt, Rows>(s_lut, x_rows, dim, w1_row, dim, lane, g_acc);
    Traits::template dot_rows<UseNt, Rows>(s_lut, x_rows, dim, w3_row, dim, lane, u_acc);
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const float g = wave32_sum(g_acc[r]);
        const float u = wave32_sum(u_acc[r]);
        if (lane == 0u) {
            const std::size_t p = out_row_base + static_cast<std::size_t>(r);
            const float rw = *as_global<float>(sorted_weights + p);
            *as_global_mut<std::uint16_t>(h_out + p * inter_dim + col) =
                f32_to_bf16_bits(rw * clamped_swiglu_f32(g, u, swiglu_limit));
        }
    }
}

template <GgmlQuantKind Kind>
__global__ __launch_bounds__(kMoeGgmlDecodeThreads) R4D_WAVES(4) void ggml_grouped_fused_gate_up_small_kernel(
    const std::uint16_t* __restrict__ x_sorted,
    const std::uint8_t* __restrict__ w1_stacked,
    const std::uint8_t* __restrict__ w3_stacked,
    const std::uint32_t* __restrict__ tile_counts,
    const GgmlGroupedTile* __restrict__ small_tiles,
    const float* __restrict__ sorted_weights,
    float swiglu_limit,
    std::uint16_t* __restrict__ h_out,
    std::size_t inter_dim,
    std::size_t dim) {
    using Traits = DecodeFormatTraits<Kind>;
    __shared__ typename Traits::LdsLut s_lut;

    const std::uint32_t num_small = *make_wave_uniform_const_ptr(tile_counts + 0u);
    if (blockIdx.y >= num_small) {
        return;
    }

    const std::uint32_t tid = threadIdx.x;
    if constexpr (Traits::kHasLdsLut) {
        Traits::load_lut(s_lut, tid, kMoeGgmlDecodeThreads);
        lds_barrier();
    }

    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const std::size_t col =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kMoeGgmlDecodeColsPerCta) + wave;
    if (col >= inter_dim) {
        return;
    }

    const std::size_t row_bytes = (dim / Traits::kBlockElems) * Traits::kBlockBytes;
    const std::size_t expert_w_stride = inter_dim * row_bytes;

    for (std::uint32_t ti = blockIdx.y; ti < num_small; ti += gridDim.y) {
        const GgmlGroupedTile tile = load_grouped_tile(small_tiles + ti);
        const std::size_t w_off = static_cast<std::size_t>(tile.expert) * expert_w_stride + col * row_bytes;
        const std::uint8_t* w1_row = w1_stacked + w_off;
        const std::uint8_t* w3_row = w3_stacked + w_off;
        const std::size_t r_start = static_cast<std::size_t>(tile.row_start);
        const std::size_t m = static_cast<std::size_t>(tile.row_count);
        const std::uint16_t* x_tile = x_sorted + r_start * dim;

        if (m == 1u) {
            fused_gate_up_store_row_chunk<Traits, true, 1>(
                s_lut, x_tile, w1_row, w3_row, sorted_weights, swiglu_limit, h_out, r_start, col, inter_dim, dim, lane);
        } else {
            for_each_small_m_chunk(m, [&](std::size_t r0, auto rows_tag) {
                fused_gate_up_store_row_chunk<Traits, false, decltype(rows_tag)::value>(
                    s_lut,
                    x_tile + r0 * dim,
                    w1_row,
                    w3_row,
                    sorted_weights,
                    swiglu_limit,
                    h_out,
                    r_start + r0,
                    col,
                    inter_dim,
                    dim,
                    lane);
            });
        }
    }
}

__global__ __launch_bounds__(256) R4D_WAVES(8) void ggml_swiglu_weight_wmma_tiles_kernel(
    const float* __restrict__ gate_f32,
    const float* __restrict__ up_f32,
    const float* __restrict__ sorted_weights,
    const std::uint32_t* __restrict__ tile_counts,
    const GgmlGroupedTile* __restrict__ wmma_tiles,
    std::size_t inter_dim,
    float swiglu_limit,
    std::uint16_t* __restrict__ h_out) {
    const std::uint32_t num_wmma = *make_wave_uniform_const_ptr(tile_counts + 1u);
    if (blockIdx.y >= num_wmma) {
        return;
    }
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= inter_dim) {
        return;
    }
    for (std::uint32_t ti = blockIdx.y; ti < num_wmma; ti += gridDim.y) {
        const GgmlGroupedTile tile = load_grouped_tile(wmma_tiles + ti);
        const std::size_t r_start = static_cast<std::size_t>(tile.row_start);
        const std::size_t r_end = r_start + static_cast<std::size_t>(tile.row_count);
        for (std::size_t p = r_start; p < r_end; ++p) {
            const float rw = *as_global<float>(sorted_weights + p);
            const std::size_t idx = p * inter_dim + col;
            const float g = *as_global<float>(gate_f32 + idx);
            const float u = *as_global<float>(up_f32 + idx);
            *as_global_mut<std::uint16_t>(h_out + idx) = f32_to_bf16_bits(rw * clamped_swiglu_f32(g, u, swiglu_limit));
        }
    }
}

// In-place 256-thread Blelloch exclusive scan in LDS.
__device__ __forceinline__ std::uint32_t blelloch_exclusive_scan_256(std::uint32_t (&s_blk)[256], std::uint32_t tid) {
    for (std::uint32_t d = 1u; d < 256u; d <<= 1) {
        const std::uint32_t ai = (tid + 1u) * (d << 1) - 1u;
        if (ai < 256u) {
            s_blk[ai] += s_blk[ai - d];
        }
        lds_barrier();
    }
    std::uint32_t total = 0u;
    if (tid == 0u) {
        total = s_blk[255u];
        s_blk[255u] = 0u;
    }
    lds_barrier();
    for (std::uint32_t d = 128u; d >= 1u; d >>= 1) {
        const std::uint32_t ai = (tid + 1u) * (d << 1) - 1u;
        if (ai < 256u) {
            const std::uint32_t t = s_blk[ai - d];
            s_blk[ai - d] = s_blk[ai];
            s_blk[ai] += t;
        }
        lds_barrier();
    }
    return total;
}

__global__ __launch_bounds__(256) R4D_WAVES(4) void moe_ggml_counting_sort_lds_kernel(
    const std::int32_t* __restrict__ expert_ids,
    const std::int32_t* __restrict__ active_tokens,
    std::size_t max_tokens,
    std::size_t top_k,
    std::size_t num_experts,
    std::int32_t* __restrict__ expert_offsets,
    std::uint32_t* __restrict__ sorted_tok_slot,
    std::int32_t* __restrict__ tok_sorted_pos) {
    __shared__ std::uint32_t s_counts[kMoeGgmlLdsSortMaxExperts];
    __shared__ std::uint32_t s_cursors[kMoeGgmlLdsSortMaxExperts];
    __shared__ std::uint32_t s_blk[256];
    static_assert(
        sizeof(s_counts) + sizeof(s_cursors) + sizeof(s_blk) <= 32768u, "LDS counting sort must fit within 32 KiB");

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t live_m = clamp_live_rows(active_tokens, max_tokens);
    const std::size_t live_picks = static_cast<std::size_t>(live_m) * top_k;

    for (std::uint32_t e = tid; e < kMoeGgmlLdsSortMaxExperts; e += 256u) {
        s_counts[e] = 0u;
    }
    lds_barrier();

    for (std::size_t idx = tid; idx < live_picks; idx += 256u) {
        const std::int32_t eid = *as_global<std::int32_t>(expert_ids + idx);
        if (eid >= 0 && static_cast<std::size_t>(eid) < num_experts) {
            atomicAdd(&s_counts[static_cast<std::uint32_t>(eid)], 1u);
        }
    }
    lds_barrier();

    const std::uint32_t base_e = tid * 4u;
    const std::uint32_t v0 = s_counts[base_e + 0u];
    const std::uint32_t v1 = s_counts[base_e + 1u];
    const std::uint32_t v2 = s_counts[base_e + 2u];
    const std::uint32_t v3 = s_counts[base_e + 3u];
    s_blk[tid] = v0 + v1 + v2 + v3;
    lds_barrier();

    const std::uint32_t total = blelloch_exclusive_scan_256(s_blk, tid);

    const std::uint32_t p0 = s_blk[tid];
    const std::uint32_t p1 = p0 + v0;
    const std::uint32_t p2 = p1 + v1;
    const std::uint32_t p3 = p2 + v2;
    s_cursors[base_e + 0u] = p0;
    s_cursors[base_e + 1u] = p1;
    s_cursors[base_e + 2u] = p2;
    s_cursors[base_e + 3u] = p3;

    if (base_e + 0u < num_experts) {
        *as_global_mut<std::int32_t>(expert_offsets + base_e + 0u) = static_cast<std::int32_t>(p0);
    }
    if (base_e + 1u < num_experts) {
        *as_global_mut<std::int32_t>(expert_offsets + base_e + 1u) = static_cast<std::int32_t>(p1);
    }
    if (base_e + 2u < num_experts) {
        *as_global_mut<std::int32_t>(expert_offsets + base_e + 2u) = static_cast<std::int32_t>(p2);
    }
    if (base_e + 3u < num_experts) {
        *as_global_mut<std::int32_t>(expert_offsets + base_e + 3u) = static_cast<std::int32_t>(p3);
    }
    if (tid == 0u) {
        *as_global_mut<std::int32_t>(expert_offsets + num_experts) = static_cast<std::int32_t>(total);
    }
    lds_barrier();

    for (std::size_t idx = tid; idx < live_picks; idx += 256u) {
        const std::int32_t eid = *as_global<std::int32_t>(expert_ids + idx);
        if (eid >= 0 && static_cast<std::size_t>(eid) < num_experts) {
            const std::uint32_t pos = atomicAdd(&s_cursors[static_cast<std::uint32_t>(eid)], 1u);
            *as_global_mut<std::uint32_t>(sorted_tok_slot + pos) = static_cast<std::uint32_t>(idx);
            *as_global_mut<std::int32_t>(tok_sorted_pos + idx) = static_cast<std::int32_t>(pos);
        } else {
            *as_global_mut<std::int32_t>(tok_sorted_pos + idx) = -1;
        }
    }
}

__global__ __launch_bounds__(256) R4D_WAVES(4) void moe_ggml_count_global_kernel(
    const std::int32_t* __restrict__ expert_ids,
    const std::int32_t* __restrict__ active_tokens,
    std::size_t max_tokens,
    std::size_t top_k,
    std::size_t num_experts,
    std::uint32_t* __restrict__ expert_counts) {
    const std::uint32_t live_m = clamp_live_rows(active_tokens, max_tokens);
    const std::size_t live_picks = static_cast<std::size_t>(live_m) * top_k;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < live_picks;
         idx += stride) {
        const std::int32_t eid = *as_global<std::int32_t>(expert_ids + idx);
        if (eid >= 0 && static_cast<std::size_t>(eid) < num_experts) {
            atomicAdd(&expert_counts[static_cast<std::size_t>(eid)], 1u);
        }
    }
}

__global__ __launch_bounds__(256) R4D_WAVES(4) void moe_ggml_prefix_sum_global_kernel(
    const std::uint32_t* __restrict__ expert_counts,
    std::size_t num_experts,
    std::int32_t* __restrict__ expert_offsets,
    std::uint32_t* __restrict__ write_cursors) {
    __shared__ std::uint32_t s_blk[256];
    __shared__ std::uint32_t s_carry;
    const std::uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        s_carry = 0u;
    }
    lds_barrier();

    for (std::size_t base = 0u; base < num_experts; base += 256u) {
        const std::size_t e = base + tid;
        s_blk[tid] = (e < num_experts) ? *as_global<std::uint32_t>(expert_counts + e) : 0u;
        lds_barrier();

        const std::uint32_t chunk_sum = blelloch_exclusive_scan_256(s_blk, tid);

        if (e < num_experts) {
            const std::uint32_t off = s_carry + s_blk[tid];
            *as_global_mut<std::int32_t>(expert_offsets + e) = static_cast<std::int32_t>(off);
            *as_global_mut<std::uint32_t>(write_cursors + e) = off;
        }
        lds_barrier();
        if (tid == 0u) {
            s_carry += chunk_sum;
        }
        lds_barrier();
    }

    if (tid == 0u) {
        *as_global_mut<std::int32_t>(expert_offsets + num_experts) = static_cast<std::int32_t>(s_carry);
    }
}

__global__ __launch_bounds__(256) R4D_WAVES(4) void moe_ggml_scatter_global_kernel(
    const std::int32_t* __restrict__ expert_ids,
    const std::int32_t* __restrict__ active_tokens,
    std::size_t max_tokens,
    std::size_t top_k,
    std::size_t num_experts,
    std::uint32_t* __restrict__ write_cursors,
    std::uint32_t* __restrict__ sorted_tok_slot,
    std::int32_t* __restrict__ tok_sorted_pos) {
    const std::uint32_t live_m = clamp_live_rows(active_tokens, max_tokens);
    const std::size_t live_picks = static_cast<std::size_t>(live_m) * top_k;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < live_picks;
         idx += stride) {
        const std::int32_t eid = *as_global<std::int32_t>(expert_ids + idx);
        if (eid >= 0 && static_cast<std::size_t>(eid) < num_experts) {
            const std::uint32_t pos = atomicAdd(&write_cursors[static_cast<std::size_t>(eid)], 1u);
            *as_global_mut<std::uint32_t>(sorted_tok_slot + pos) = static_cast<std::uint32_t>(idx);
            *as_global_mut<std::int32_t>(tok_sorted_pos + idx) = static_cast<std::int32_t>(pos);
        } else {
            *as_global_mut<std::int32_t>(tok_sorted_pos + idx) = -1;
        }
    }
}

template <bool RwBf16>
__global__ __launch_bounds__(256) R4D_WAVES(8) void moe_ggml_gather_bf16_and_weights_kernel(
    const std::uint16_t* __restrict__ x_bf16,
    const void* __restrict__ router_weights,
    const std::uint32_t* __restrict__ sorted_tok_slot,
    const std::int32_t* __restrict__ expert_offsets,
    std::size_t num_experts,
    std::size_t top_k,
    std::size_t dim,
    std::uint16_t* __restrict__ x_sorted,
    float* __restrict__ sorted_weights_f32) {
    const std::int32_t raw_total = *make_wave_uniform_const_ptr(expert_offsets + num_experts);
    const std::size_t total_picks = (raw_total > 0) ? static_cast<std::size_t>(raw_total) : 0u;
    const bool vec_ok = ((reinterpret_cast<std::uintptr_t>(x_bf16) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(x_sorted) & 15u) == 0u) && ((dim & 7u) == 0u);
    const std::size_t dim8 = dim >> 3;

    for (std::size_t p = blockIdx.x; p < total_picks; p += gridDim.x) {
        const std::uint32_t flat = *make_wave_uniform_const_ptr(sorted_tok_slot + p);
        const std::size_t tok = static_cast<std::size_t>(flat) / top_k;
        if (threadIdx.x == 0u) {
            float rw = 1.0f;
            if constexpr (RwBf16) {
                rw = bf16_u16_to_f32(
                    *as_global<std::uint16_t>(static_cast<const std::uint16_t*>(router_weights) + flat));
            } else {
                rw = *as_global<float>(static_cast<const float*>(router_weights) + flat);
            }
            *as_global_mut<float>(sorted_weights_f32 + p) = rw;
        }
        if (vec_ok) {
            const auto* src = reinterpret_cast<const u32x4*>(x_bf16 + tok * dim);
            auto* dst = reinterpret_cast<u32x4*>(x_sorted + p * dim);
            for (std::size_t i = threadIdx.x; i < dim8; i += blockDim.x) {
                *as_global_mut<u32x4>(dst + i) = *as_global<u32x4>(src + i);
            }
        } else {
            const std::uint16_t* src = x_bf16 + tok * dim;
            std::uint16_t* dst = x_sorted + p * dim;
            for (std::size_t i = threadIdx.x; i < dim; i += blockDim.x) {
                *as_global_mut<std::uint16_t>(dst + i) = *as_global<std::uint16_t>(src + i);
            }
        }
    }
}

__global__ __launch_bounds__(256) R4D_WAVES(8) void moe_ggml_swiglu_weight_bf16_kernel(
    const float* __restrict__ gate_f32,
    const float* __restrict__ up_f32,
    const float* __restrict__ sorted_weights_f32,
    const std::int32_t* __restrict__ expert_offsets,
    std::size_t num_experts,
    std::size_t inter_dim,
    float swiglu_limit,
    std::uint16_t* __restrict__ h_out) {
    const std::int32_t raw_total = *make_wave_uniform_const_ptr(expert_offsets + num_experts);
    const std::size_t total_picks = (raw_total > 0) ? static_cast<std::size_t>(raw_total) : 0u;
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= inter_dim) {
        return;
    }
    for (std::size_t p = blockIdx.y; p < total_picks; p += gridDim.y) {
        const float rw = *make_wave_uniform_const_ptr(sorted_weights_f32 + p);
        const std::size_t idx = p * inter_dim + col;
        const float g = *as_global<float>(gate_f32 + idx);
        const float u = *as_global<float>(up_f32 + idx);
        *as_global_mut<std::uint16_t>(h_out + idx) = f32_to_bf16_bits(rw * clamped_swiglu_f32(g, u, swiglu_limit));
    }
}

__device__ __forceinline__ bool find_next_ascending_pick(
    const std::int32_t* expert_ids,
    const std::int32_t* tok_sorted_pos,
    std::size_t row_base,
    std::size_t top_k,
    bool has_prev,
    std::int32_t prev_e,
    std::size_t prev_s,
    std::int32_t& best_e,
    std::size_t& best_s,
    std::int32_t& best_p) {
    best_e = 0x7FFFFFFF;
    best_s = top_k;
    best_p = -1;
    for (std::size_t s = 0u; s < top_k; ++s) {
        const std::int32_t p = *as_global<std::int32_t>(tok_sorted_pos + row_base + s);
        if (p < 0) {
            continue;
        }
        const std::int32_t e = *as_global<std::int32_t>(expert_ids + row_base + s);
        if (has_prev && (e < prev_e || (e == prev_e && s <= prev_s))) {
            continue;
        }
        if (best_p < 0 || e < best_e || (e == best_e && s < best_s)) {
            best_e = e;
            best_s = s;
            best_p = p;
        }
    }
    return best_p >= 0;
}

template <bool OutBf16>
__global__ __launch_bounds__(256) R4D_WAVES(8) void moe_ggml_reduce_ascending_kernel(
    const float* __restrict__ y2_f32,
    const std::int32_t* __restrict__ expert_ids,
    const std::int32_t* __restrict__ tok_sorted_pos,
    const std::int32_t* __restrict__ active_tokens,
    std::size_t max_tokens,
    std::size_t top_k,
    std::size_t dim,
    void* __restrict__ out) {
    constexpr std::uint32_t kMaxSharedTopK = 64u;
    __shared__ std::int32_t s_pos[kMaxSharedTopK];
    __shared__ std::uint32_t s_valid;

    const std::uint32_t live_m = clamp_live_rows(active_tokens, max_tokens);
    const std::size_t d = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool use_shared = (top_k <= kMaxSharedTopK);

    for (std::size_t tok = blockIdx.y; tok < live_m; tok += gridDim.y) {
        const std::size_t row_base = tok * top_k;
        if (use_shared) {
            if (threadIdx.x == 0u) {
                std::uint32_t count = 0u;
                std::int32_t prev_e = -1;
                std::size_t prev_s = 0u;
                bool has_prev = false;
                for (std::size_t iter = 0u; iter < top_k; ++iter) {
                    std::int32_t best_e = 0;
                    std::size_t best_s = 0u;
                    std::int32_t best_p = -1;
                    if (!find_next_ascending_pick(
                            expert_ids,
                            tok_sorted_pos,
                            row_base,
                            top_k,
                            has_prev,
                            prev_e,
                            prev_s,
                            best_e,
                            best_s,
                            best_p)) {
                        break;
                    }
                    s_pos[count++] = best_p;
                    prev_e = best_e;
                    prev_s = best_s;
                    has_prev = true;
                }
                s_valid = count;
            }
            lds_barrier();

            if (d < dim) {
                float acc = 0.0f;
                const std::uint32_t n_valid = s_valid;
                for (std::uint32_t i = 0u; i < n_valid; ++i) {
                    const std::size_t p = static_cast<std::size_t>(s_pos[i]);
                    acc += *as_global<float>(y2_f32 + p * dim + d);
                }
                store_scalar_out<OutBf16>(out, tok * dim + d, acc);
            }
            if (tok + gridDim.y < live_m) {
                lds_barrier();
            }
        } else if (d < dim) {
            float acc = 0.0f;
            std::int32_t prev_e = -1;
            std::size_t prev_s = 0u;
            bool has_prev = false;
            for (std::size_t iter = 0u; iter < top_k; ++iter) {
                std::int32_t best_e = 0;
                std::size_t best_s = 0u;
                std::int32_t best_p = -1;
                if (!find_next_ascending_pick(
                        expert_ids,
                        tok_sorted_pos,
                        row_base,
                        top_k,
                        has_prev,
                        prev_e,
                        prev_s,
                        best_e,
                        best_s,
                        best_p)) {
                    break;
                }
                acc += *as_global<float>(y2_f32 + static_cast<std::size_t>(best_p) * dim + d);
                prev_e = best_e;
                prev_s = best_s;
                has_prev = true;
            }
            store_scalar_out<OutBf16>(out, tok * dim + d, acc);
        }
    }
}

template <GgmlQuantKind Kind>
void launch_grouped_small_kind(
    const std::uint16_t* x_sorted,
    const std::uint8_t* w_stacked,
    const std::uint32_t* tile_counts,
    const GgmlGroupedTile* small_tiles,
    std::size_t max_small_tiles,
    void* out,
    DataType out_dtype,
    std::size_t n,
    std::size_t k,
    hipStream_t stream) {
    if (max_small_tiles == 0u || n == 0u || k == 0u) {
        return;
    }
    const std::uint32_t gx = static_cast<std::uint32_t>((n + kMoeGgmlDecodeColsPerCta - 1u) / kMoeGgmlDecodeColsPerCta);
    const std::uint32_t gy =
        static_cast<std::uint32_t>(max_small_tiles < kMoeGgmlMaxGridYz ? max_small_tiles : kMoeGgmlMaxGridYz);
    if (out_dtype == DataType::BF16) {
        ggml_grouped_small_kernel<Kind, true><<<dim3(gx, gy, 1u), dim3(kMoeGgmlDecodeThreads), 0, stream>>>(
            x_sorted, w_stacked, tile_counts, small_tiles, out, n, k);
    } else if (out_dtype == DataType::F32) {
        ggml_grouped_small_kernel<Kind, false><<<dim3(gx, gy, 1u), dim3(kMoeGgmlDecodeThreads), 0, stream>>>(
            x_sorted, w_stacked, tile_counts, small_tiles, out, n, k);
    } else {
        throw std::invalid_argument(
            "amiom::ops::ggml_grouped_gemm: unsupported output dtype " + std::string(dtype_name(out_dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

template <GgmlQuantKind Kind>
void launch_grouped_fused_gate_up_small_kind(
    const std::uint16_t* x_sorted,
    const std::uint8_t* w1_stacked,
    const std::uint8_t* w3_stacked,
    const std::uint32_t* tile_counts,
    const GgmlGroupedTile* small_tiles,
    std::size_t max_small_tiles,
    const float* sorted_weights,
    float swiglu_limit,
    std::uint16_t* h_out,
    std::size_t inter_dim,
    std::size_t dim,
    hipStream_t stream) {
    if (max_small_tiles == 0u || inter_dim == 0u || dim == 0u) {
        return;
    }
    const std::uint32_t gx =
        static_cast<std::uint32_t>((inter_dim + kMoeGgmlDecodeColsPerCta - 1u) / kMoeGgmlDecodeColsPerCta);
    const std::uint32_t gy =
        static_cast<std::uint32_t>(max_small_tiles < kMoeGgmlMaxGridYz ? max_small_tiles : kMoeGgmlMaxGridYz);
    ggml_grouped_fused_gate_up_small_kernel<Kind><<<dim3(gx, gy, 1u), dim3(kMoeGgmlDecodeThreads), 0, stream>>>(
        x_sorted,
        w1_stacked,
        w3_stacked,
        tile_counts,
        small_tiles,
        sorted_weights,
        swiglu_limit,
        h_out,
        inter_dim,
        dim);
    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace

void launch_ggml_gemm_decode_kernel(
    GgmlQuantKind kind,
    const void* x_bf16,
    const void* w_quant,
    void* out,
    DataType out_dtype,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    hipStream_t stream) {
    const auto* xp = static_cast<const std::uint16_t*>(x_bf16);
    const auto* wp = static_cast<const std::uint8_t*>(w_quant);
    dispatch_ggml_kind(
        kind, [&](auto tag) { launch_decode_kind<decltype(tag)::value>(xp, wp, out, out_dtype, m, n, k, stream); });
}

void launch_ggml_build_grouped_worklist_kernel(
    const std::int32_t* expert_offsets,
    std::size_t num_experts,
    std::size_t max_rows,
    std::uint32_t* tile_counts,
    GgmlGroupedTile* small_tiles,
    GgmlGroupedTile* wmma_tiles,
    hipStream_t stream) {
    ggml_build_grouped_worklist_kernel<<<dim3(1u), dim3(256u), 0, stream>>>(
        expert_offsets, num_experts, max_rows, tile_counts, small_tiles, wmma_tiles);
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_ggml_grouped_small_kernel(
    GgmlQuantKind kind,
    const void* x_sorted_bf16,
    const void* w_stacked,
    const std::uint32_t* tile_counts,
    const GgmlGroupedTile* small_tiles,
    std::size_t max_small_tiles,
    void* out,
    DataType out_dtype,
    std::size_t n,
    std::size_t k,
    hipStream_t stream) {
    const auto* xp = static_cast<const std::uint16_t*>(x_sorted_bf16);
    const auto* wp = static_cast<const std::uint8_t*>(w_stacked);
    dispatch_ggml_kind(kind, [&](auto tag) {
        launch_grouped_small_kind<decltype(tag)::value>(
            xp, wp, tile_counts, small_tiles, max_small_tiles, out, out_dtype, n, k, stream);
    });
}

void launch_ggml_grouped_fused_gate_up_small_kernel(
    GgmlQuantKind kind,
    const void* x_sorted_bf16,
    const void* w1_stacked,
    const void* w3_stacked,
    const std::uint32_t* tile_counts,
    const GgmlGroupedTile* small_tiles,
    std::size_t max_small_tiles,
    const float* sorted_weights,
    float swiglu_limit,
    void* h_out_bf16,
    std::size_t inter_dim,
    std::size_t dim,
    hipStream_t stream) {
    const auto* xp = static_cast<const std::uint16_t*>(x_sorted_bf16);
    const auto* w1p = static_cast<const std::uint8_t*>(w1_stacked);
    const auto* w3p = static_cast<const std::uint8_t*>(w3_stacked);
    auto* hp = static_cast<std::uint16_t*>(h_out_bf16);
    dispatch_ggml_kind(kind, [&](auto tag) {
        launch_grouped_fused_gate_up_small_kind<decltype(tag)::value>(
            xp,
            w1p,
            w3p,
            tile_counts,
            small_tiles,
            max_small_tiles,
            sorted_weights,
            swiglu_limit,
            hp,
            inter_dim,
            dim,
            stream);
    });
}

void launch_ggml_swiglu_weight_wmma_tiles_kernel(
    const float* gate_f32,
    const float* up_f32,
    const float* sorted_weights,
    const std::uint32_t* tile_counts,
    const GgmlGroupedTile* wmma_tiles,
    std::size_t max_wmma_tiles,
    std::size_t inter_dim,
    float swiglu_limit,
    void* h_out_bf16,
    hipStream_t stream) {
    if (max_wmma_tiles == 0u || inter_dim == 0u) {
        return;
    }
    const std::uint32_t gx = static_cast<std::uint32_t>((inter_dim + 255u) / 256u);
    const std::uint32_t gy =
        static_cast<std::uint32_t>(max_wmma_tiles < kMoeGgmlMaxGridYz ? max_wmma_tiles : kMoeGgmlMaxGridYz);
    ggml_swiglu_weight_wmma_tiles_kernel<<<dim3(gx, gy, 1u), dim3(256u), 0, stream>>>(
        gate_f32,
        up_f32,
        sorted_weights,
        tile_counts,
        wmma_tiles,
        inter_dim,
        swiglu_limit,
        static_cast<std::uint16_t*>(h_out_bf16));
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_moe_ggml_counting_sort_kernel(
    const std::int32_t* expert_ids,
    const std::int32_t* active_tokens,
    std::size_t max_tokens,
    std::size_t top_k,
    std::size_t num_experts,
    std::uint32_t* expert_counts,
    std::int32_t* expert_offsets,
    std::uint32_t* write_cursors,
    std::uint32_t* sorted_tok_slot,
    std::int32_t* tok_sorted_pos,
    hipStream_t stream) {
    const std::size_t max_picks = max_tokens * top_k;
    if (num_experts <= kMoeGgmlLdsSortMaxExperts && max_picks <= kMoeGgmlLdsSortMaxPicks) {
        moe_ggml_counting_sort_lds_kernel<<<dim3(1u), dim3(256u), 0, stream>>>(
            expert_ids, active_tokens, max_tokens, top_k, num_experts, expert_offsets, sorted_tok_slot, tok_sorted_pos);
        AMIOM_HIP_CHECK(hipGetLastError());
    } else {
        AMIOM_HIP_CHECK(hipMemsetAsync(expert_counts, 0, num_experts * sizeof(std::uint32_t), stream));
        const std::size_t raw_ctas = (max_picks + 255u) / 256u;
        const std::uint32_t grid_x =
            static_cast<std::uint32_t>(raw_ctas == 0u ? 1u : (raw_ctas < 65535u ? raw_ctas : 65535u));
        moe_ggml_count_global_kernel<<<dim3(grid_x), dim3(256u), 0, stream>>>(
            expert_ids, active_tokens, max_tokens, top_k, num_experts, expert_counts);
        AMIOM_HIP_CHECK(hipGetLastError());
        moe_ggml_prefix_sum_global_kernel<<<dim3(1u), dim3(256u), 0, stream>>>(
            expert_counts, num_experts, expert_offsets, write_cursors);
        AMIOM_HIP_CHECK(hipGetLastError());
        moe_ggml_scatter_global_kernel<<<dim3(grid_x), dim3(256u), 0, stream>>>(
            expert_ids, active_tokens, max_tokens, top_k, num_experts, write_cursors, sorted_tok_slot, tok_sorted_pos);
        AMIOM_HIP_CHECK(hipGetLastError());
    }
}

void launch_moe_ggml_gather_bf16_and_weights_kernel(
    const void* x_bf16,
    const void* router_weights,
    DataType router_weights_dtype,
    const std::uint32_t* sorted_tok_slot,
    const std::int32_t* expert_offsets,
    std::size_t num_experts,
    std::size_t max_picks,
    std::size_t top_k,
    std::size_t dim,
    void* x_sorted_bf16,
    float* sorted_weights_f32,
    hipStream_t stream) {
    if (max_picks == 0u || dim == 0u) {
        return;
    }
    const std::uint32_t grid_x = static_cast<std::uint32_t>(max_picks < 65535u ? max_picks : 65535u);
    if (router_weights_dtype == DataType::BF16) {
        moe_ggml_gather_bf16_and_weights_kernel<true><<<dim3(grid_x), dim3(256u), 0, stream>>>(
            static_cast<const std::uint16_t*>(x_bf16),
            router_weights,
            sorted_tok_slot,
            expert_offsets,
            num_experts,
            top_k,
            dim,
            static_cast<std::uint16_t*>(x_sorted_bf16),
            sorted_weights_f32);
    } else if (router_weights_dtype == DataType::F32) {
        moe_ggml_gather_bf16_and_weights_kernel<false><<<dim3(grid_x), dim3(256u), 0, stream>>>(
            static_cast<const std::uint16_t*>(x_bf16),
            router_weights,
            sorted_tok_slot,
            expert_offsets,
            num_experts,
            top_k,
            dim,
            static_cast<std::uint16_t*>(x_sorted_bf16),
            sorted_weights_f32);
    } else {
        throw std::invalid_argument(
            "amiom::ops::moe_ggml: unsupported router_weights dtype " + std::string(dtype_name(router_weights_dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_moe_ggml_swiglu_weight_bf16_kernel(
    const float* gate_f32,
    const float* up_f32,
    const float* sorted_weights_f32,
    const std::int32_t* expert_offsets,
    std::size_t num_experts,
    std::size_t max_picks,
    std::size_t inter_dim,
    float swiglu_limit,
    void* h_out_bf16,
    hipStream_t stream) {
    if (max_picks == 0u || inter_dim == 0u) {
        return;
    }
    const std::uint32_t gx = static_cast<std::uint32_t>((inter_dim + 255u) / 256u);
    const std::uint32_t gy = static_cast<std::uint32_t>(max_picks < kMoeGgmlMaxGridYz ? max_picks : kMoeGgmlMaxGridYz);
    moe_ggml_swiglu_weight_bf16_kernel<<<dim3(gx, gy, 1u), dim3(256u), 0, stream>>>(
        gate_f32,
        up_f32,
        sorted_weights_f32,
        expert_offsets,
        num_experts,
        inter_dim,
        swiglu_limit,
        static_cast<std::uint16_t*>(h_out_bf16));
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_moe_ggml_reduce_ascending_kernel(
    const float* y2_f32,
    const std::int32_t* expert_ids,
    const std::int32_t* tok_sorted_pos,
    const std::int32_t* active_tokens,
    std::size_t max_tokens,
    std::size_t top_k,
    std::size_t dim,
    void* out,
    DataType out_dtype,
    hipStream_t stream) {
    if (max_tokens == 0u || dim == 0u) {
        return;
    }
    const std::uint32_t gx = static_cast<std::uint32_t>((dim + 255u) / 256u);
    const std::uint32_t gy =
        static_cast<std::uint32_t>(max_tokens < kMoeGgmlMaxGridYz ? max_tokens : kMoeGgmlMaxGridYz);
    if (out_dtype == DataType::BF16) {
        moe_ggml_reduce_ascending_kernel<true><<<dim3(gx, gy, 1u), dim3(256u), 0, stream>>>(
            y2_f32, expert_ids, tok_sorted_pos, active_tokens, max_tokens, top_k, dim, out);
    } else if (out_dtype == DataType::F32) {
        moe_ggml_reduce_ascending_kernel<false><<<dim3(gx, gy, 1u), dim3(256u), 0, stream>>>(
            y2_f32, expert_ids, tok_sorted_pos, active_tokens, max_tokens, top_k, dim, out);
    } else {
        throw std::invalid_argument(
            "amiom::ops::moe_ggml: unsupported output dtype " + std::string(dtype_name(out_dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace amiom::ops::detail
