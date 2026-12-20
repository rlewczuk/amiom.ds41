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

using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
using v8bf = short __attribute__((ext_vector_type(8)));
using v8f = float __attribute__((ext_vector_type(8)));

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

// Pack two exact BF16-representable floats (integers in [-255, 255]) into one u32 word.
__device__ __forceinline__ std::uint32_t pack_exact_bf16x2(float f0, float f1) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
#else
    return (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xFFFF0000u);
#endif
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

__device__ __forceinline__ float apply_sign_bit(float mag, std::uint32_t signs, int bit) {
    const std::uint32_t s_mask = ((signs >> bit) & 1u) << 31;
    return __uint_as_float(__float_as_uint(mag) ^ s_mask);
}

__device__ __forceinline__ std::uint8_t load_u8_g(const void* ptr) { return *as_global<std::uint8_t>(ptr); }

__device__ __forceinline__ std::uint16_t load_u16_g(const void* ptr) { return *as_global<std::uint16_t>(ptr); }

__device__ __forceinline__ std::uint32_t load_u32_a2(const void* ptr) {
    const auto* p = static_cast<const std::uint16_t*>(ptr);
    const std::uint32_t lo = load_u16_g(p + 0u);
    const std::uint32_t hi = load_u16_g(p + 1u);
    return lo | (hi << 16);
}

__device__ __forceinline__ u32x4 load_bf16x8_safe(const std::uint16_t* ptr) {
    if ((reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0u) {
        return *as_global<u32x4>(ptr);
    }
    return u32x4{
        load_u32_a2(ptr + 0u),
        load_u32_a2(ptr + 2u),
        load_u32_a2(ptr + 4u),
        load_u32_a2(ptr + 6u),
    };
}

__device__ __forceinline__ v8f v8f_zero() { return v8f{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; }

__device__ __forceinline__ v8f wmma_bf16(u32x4 a, u32x4 b, v8f c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
        __builtin_bit_cast(v8bf, a), __builtin_bit_cast(v8bf, b), c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

template <bool OutBf16>
__device__ __forceinline__ void store_scalar_out(void* out, std::size_t idx, float val) {
    if constexpr (OutBf16) {
        *as_global_mut<std::uint16_t>(static_cast<std::uint16_t*>(out) + idx) = f32_to_bf16_bits(val);
    } else {
        *as_global_mut<float>(static_cast<float*>(out) + idx) = val;
    }
}

__device__ __forceinline__ u32x4 unpack_iq8_to_bf16x8(std::uint32_t g_lo, std::uint32_t g_hi, std::uint32_t signs) {
    const float w0 = apply_sign_bit(cvt_f32_ubyte<0>(g_lo), signs, 0);
    const float w1 = apply_sign_bit(cvt_f32_ubyte<1>(g_lo), signs, 1);
    const float w2 = apply_sign_bit(cvt_f32_ubyte<2>(g_lo), signs, 2);
    const float w3 = apply_sign_bit(cvt_f32_ubyte<3>(g_lo), signs, 3);
    const float w4 = apply_sign_bit(cvt_f32_ubyte<0>(g_hi), signs, 4);
    const float w5 = apply_sign_bit(cvt_f32_ubyte<1>(g_hi), signs, 5);
    const float w6 = apply_sign_bit(cvt_f32_ubyte<2>(g_hi), signs, 6);
    const float w7 = apply_sign_bit(cvt_f32_ubyte<3>(g_hi), signs, 7);
    return u32x4{
        pack_exact_bf16x2(w0, w1),
        pack_exact_bf16x2(w2, w3),
        pack_exact_bf16x2(w4, w5),
        pack_exact_bf16x2(w6, w7),
    };
}

// --- Per-format LDS lookup tables (<= 8,192 B) and 16-element exact-BF16 unpackers ---

struct PrefillEmptyLut {};

template <std::uint32_t GridWords, bool WithSigns>
struct PrefillIqLut {
    std::uint32_t grid[GridWords];
    std::uint8_t signs[128];

    __device__ __forceinline__ void load_from(const std::uint32_t* src, std::uint32_t tid) {
        for (std::uint32_t i = tid; i < GridWords; i += kMoeGgmlWmmaThreads) {
            grid[i] = src[i];
        }
        if (tid < 128u) {
            signs[tid] = kKsignsIq2xsU8[tid];
        }
    }
};

template <std::uint32_t GridWords>
struct PrefillIqLut<GridWords, false> {
    std::uint32_t grid[GridWords];

    __device__ __forceinline__ void load_from(const std::uint32_t* src, std::uint32_t tid) {
        for (std::uint32_t i = tid; i < GridWords; i += kMoeGgmlWmmaThreads) {
            grid[i] = src[i];
        }
    }
};

template <GgmlQuantKind Kind>
struct PrefillFormatTraits;

template <>
struct PrefillFormatTraits<GgmlQuantKind::Q8_0> {
    static constexpr std::size_t kBlockElems = 32u;
    static constexpr std::size_t kBlockBytes = 34u;
    static constexpr bool kScalePer16 = false;
    static constexpr bool kHasLdsLut = false;
    using LdsLut = PrefillEmptyLut;

    __device__ __forceinline__ static void load_lut(LdsLut&, std::uint32_t) {}

    __device__ __forceinline__ static void unpack_16(
        const LdsLut&,
        const std::uint8_t* w_row,
        std::size_t k0,
        std::uint32_t half16,
        u32x4& lo8,
        u32x4& hi8,
        float& scale) {
        const std::uint8_t* blk = w_row + (k0 >> 5) * 34u;
        scale = f16_u16_to_f32(load_u16_g(blk));
        const std::uint8_t* qp = blk + 2u + half16 * 16u;
        auto pack4 = [&](std::uint32_t off) -> std::uint32_t {
            const float f0 = static_cast<float>(static_cast<std::int8_t>(load_u8_g(qp + off)));
            const float f1 = static_cast<float>(static_cast<std::int8_t>(load_u8_g(qp + off + 1u)));
            return pack_exact_bf16x2(f0, f1);
        };
        lo8 = u32x4{pack4(0u), pack4(2u), pack4(4u), pack4(6u)};
        hi8 = u32x4{pack4(8u), pack4(10u), pack4(12u), pack4(14u)};
    }
};

template <>
struct PrefillFormatTraits<GgmlQuantKind::Q6_K> {
    static constexpr std::size_t kBlockElems = 256u;
    static constexpr std::size_t kBlockBytes = 210u;
    static constexpr bool kScalePer16 = true;
    static constexpr bool kHasLdsLut = false;
    using LdsLut = PrefillEmptyLut;

    __device__ __forceinline__ static void load_lut(LdsLut&, std::uint32_t) {}

    __device__ __forceinline__ static void unpack_16(
        const LdsLut&,
        const std::uint8_t* w_row,
        std::size_t k0,
        std::uint32_t half16,
        u32x4& lo8,
        u32x4& hi8,
        float& scale) {
        const std::uint8_t* blk = w_row + (k0 >> 8) * 210u;
        const std::uint32_t ib32 = static_cast<std::uint32_t>((k0 >> 5) & 7u);
        const std::uint32_t h128 = ib32 >> 2;
        const std::uint32_t qtr = ib32 & 3u;
        const std::uint32_t l0 = half16 * 16u;

        const float d = f16_u16_to_f32(load_u16_g(blk + 208u));
        const float sc =
            static_cast<float>(static_cast<std::int8_t>(load_u8_g(blk + 192u + h128 * 8u + qtr * 2u + half16)));
        scale = d * sc;

        const std::uint8_t* ql_p = blk + h128 * 64u + ((qtr & 1u) ? 32u : 0u) + l0;
        const std::uint8_t* qh_p = blk + 128u + h128 * 32u + l0;
        const std::uint32_t ql_sh = (qtr >= 2u) ? 4u : 0u;
        const std::uint32_t qh_sh = qtr * 2u;

        auto unpack2 = [&](std::uint32_t i) -> std::uint32_t {
            const std::uint32_t q0 =
                ((load_u8_g(ql_p + i) >> ql_sh) & 0xFu) | (((load_u8_g(qh_p + i) >> qh_sh) & 3u) << 4);
            const std::uint32_t q1 =
                ((load_u8_g(ql_p + i + 1u) >> ql_sh) & 0xFu) | (((load_u8_g(qh_p + i + 1u) >> qh_sh) & 3u) << 4);
            return pack_exact_bf16x2(
                static_cast<float>(static_cast<int>(q0) - 32), static_cast<float>(static_cast<int>(q1) - 32));
        };
        lo8 = u32x4{unpack2(0u), unpack2(2u), unpack2(4u), unpack2(6u)};
        hi8 = u32x4{unpack2(8u), unpack2(10u), unpack2(12u), unpack2(14u)};
    }
};

template <>
struct PrefillFormatTraits<GgmlQuantKind::Q3_K> {
    static constexpr std::size_t kBlockElems = 256u;
    static constexpr std::size_t kBlockBytes = 110u;
    static constexpr bool kScalePer16 = true;
    static constexpr bool kHasLdsLut = false;
    using LdsLut = PrefillEmptyLut;

    __device__ __forceinline__ static void load_lut(LdsLut&, std::uint32_t) {}

    __device__ __forceinline__ static void unpack_16(
        const LdsLut&,
        const std::uint8_t* w_row,
        std::size_t k0,
        std::uint32_t half16,
        u32x4& lo8,
        u32x4& hi8,
        float& scale) {
        const std::uint8_t* blk = w_row + (k0 >> 8) * 110u;
        const std::uint32_t ib32 = static_cast<std::uint32_t>((k0 >> 5) & 7u);
        const std::uint32_t h128 = ib32 >> 2;
        const std::uint32_t qtr = ib32 & 3u;
        const std::uint32_t l0 = half16 * 16u;
        const std::uint32_t g16 = ib32 * 2u + half16;

        const std::uint32_t sc_lo =
            (g16 < 8u) ? (load_u8_g(blk + 96u + g16) & 0xFu) : (load_u8_g(blk + 96u + (g16 - 8u)) >> 4);
        const std::uint32_t sc_hi = (load_u8_g(blk + 104u + (g16 & 3u)) >> (2u * (g16 >> 2))) & 3u;
        const float d = f16_u16_to_f32(load_u16_g(blk + 108u));
        scale = d * static_cast<float>(static_cast<int>(sc_lo | (sc_hi << 4)) - 32);

        const std::uint8_t* hm_p = blk + l0;
        const std::uint8_t* qs_p = blk + 32u + h128 * 32u + l0;
        const std::uint32_t hm_bit = 1u << (h128 * 4u + qtr);
        const std::uint32_t q_sh = qtr * 2u;

        auto unpack2 = [&](std::uint32_t i) -> std::uint32_t {
            const int q0 =
                static_cast<int>((load_u8_g(qs_p + i) >> q_sh) & 3u) - ((load_u8_g(hm_p + i) & hm_bit) ? 0 : 4);
            const int q1 = static_cast<int>((load_u8_g(qs_p + i + 1u) >> q_sh) & 3u) -
                           ((load_u8_g(hm_p + i + 1u) & hm_bit) ? 0 : 4);
            return pack_exact_bf16x2(static_cast<float>(q0), static_cast<float>(q1));
        };
        lo8 = u32x4{unpack2(0u), unpack2(2u), unpack2(4u), unpack2(6u)};
        hi8 = u32x4{unpack2(8u), unpack2(10u), unpack2(12u), unpack2(14u)};
    }
};

template <>
struct PrefillFormatTraits<GgmlQuantKind::IQ2_XXS> {
    static constexpr std::size_t kBlockElems = 256u;
    static constexpr std::size_t kBlockBytes = 66u;
    static constexpr bool kScalePer16 = false;
    static constexpr bool kHasLdsLut = true;
    using LdsLut = PrefillIqLut<512u, true>;

    __device__ __forceinline__ static void load_lut(LdsLut& lut, std::uint32_t tid) {
        lut.load_from(kIq2xxsGridU32, tid);
    }

    __device__ __forceinline__ static void unpack_16(
        const LdsLut& lut,
        const std::uint8_t* w_row,
        std::size_t k0,
        std::uint32_t half16,
        u32x4& lo8,
        u32x4& hi8,
        float& scale) {
        const std::uint8_t* blk = w_row + (k0 >> 8) * 66u;
        const std::uint32_t ib32 = static_cast<std::uint32_t>((k0 >> 5) & 7u);
        const float d = f16_u16_to_f32(load_u16_g(blk));
        const std::uint32_t w1 = load_u32_a2(blk + 2u + ib32 * 8u + 4u);
        scale = d * (0.5f + static_cast<float>(w1 >> 28)) * 0.25f;

        const std::uint32_t l0 = half16 * 2u;
        const std::uint32_t g0 = load_u8_g(blk + 2u + ib32 * 8u + l0);
        const std::uint32_t g1 = load_u8_g(blk + 2u + ib32 * 8u + l0 + 1u);
        const std::uint32_t s0 = lut.signs[(w1 >> (7u * l0)) & 127u];
        const std::uint32_t s1 = lut.signs[(w1 >> (7u * (l0 + 1u))) & 127u];
        lo8 = unpack_iq8_to_bf16x8(lut.grid[g0 * 2u], lut.grid[g0 * 2u + 1u], s0);
        hi8 = unpack_iq8_to_bf16x8(lut.grid[g1 * 2u], lut.grid[g1 * 2u + 1u], s1);
    }
};

template <>
struct PrefillFormatTraits<GgmlQuantKind::IQ2_XS> {
    static constexpr std::size_t kBlockElems = 256u;
    static constexpr std::size_t kBlockBytes = 74u;
    static constexpr bool kScalePer16 = true;
    static constexpr bool kHasLdsLut = true;
    using LdsLut = PrefillIqLut<1024u, true>;

    __device__ __forceinline__ static void load_lut(LdsLut& lut, std::uint32_t tid) {
        lut.load_from(kIq2xsGridU32, tid);
    }

    __device__ __forceinline__ static void unpack_16(
        const LdsLut& lut,
        const std::uint8_t* w_row,
        std::size_t k0,
        std::uint32_t half16,
        u32x4& lo8,
        u32x4& hi8,
        float& scale) {
        const std::uint8_t* blk = w_row + (k0 >> 8) * 74u;
        const std::uint32_t ib32 = static_cast<std::uint32_t>((k0 >> 5) & 7u);
        const float d = f16_u16_to_f32(load_u16_g(blk));
        const std::uint32_t sc_byte = load_u8_g(blk + 66u + ib32);
        const std::uint32_t ls = (half16 == 0u) ? (sc_byte & 0xFu) : (sc_byte >> 4);
        scale = d * (0.5f + static_cast<float>(ls)) * 0.25f;

        const std::uint32_t l0 = half16 * 2u;
        const std::uint32_t qv0 = load_u16_g(blk + 2u + (ib32 * 4u + l0) * 2u);
        const std::uint32_t qv1 = load_u16_g(blk + 2u + (ib32 * 4u + l0 + 1u) * 2u);
        const std::uint32_t g0 = qv0 & 511u;
        const std::uint32_t g1 = qv1 & 511u;
        lo8 = unpack_iq8_to_bf16x8(lut.grid[g0 * 2u], lut.grid[g0 * 2u + 1u], lut.signs[qv0 >> 9]);
        hi8 = unpack_iq8_to_bf16x8(lut.grid[g1 * 2u], lut.grid[g1 * 2u + 1u], lut.signs[qv1 >> 9]);
    }
};

template <>
struct PrefillFormatTraits<GgmlQuantKind::IQ2_S> {
    static constexpr std::size_t kBlockElems = 256u;
    static constexpr std::size_t kBlockBytes = 82u;
    static constexpr bool kScalePer16 = true;
    static constexpr bool kHasLdsLut = true;
    using LdsLut = PrefillIqLut<2048u, false>;

    __device__ __forceinline__ static void load_lut(LdsLut& lut, std::uint32_t tid) {
        lut.load_from(kIq2sGridU32, tid);
    }

    __device__ __forceinline__ static void unpack_16(
        const LdsLut& lut,
        const std::uint8_t* w_row,
        std::size_t k0,
        std::uint32_t half16,
        u32x4& lo8,
        u32x4& hi8,
        float& scale) {
        const std::uint8_t* blk = w_row + (k0 >> 8) * 82u;
        const std::uint32_t ib32 = static_cast<std::uint32_t>((k0 >> 5) & 7u);
        const float d = f16_u16_to_f32(load_u16_g(blk));
        const std::uint32_t sc_byte = load_u8_g(blk + 74u + ib32);
        const std::uint32_t ls = (half16 == 0u) ? (sc_byte & 0xFu) : (sc_byte >> 4);
        scale = d * (0.5f + static_cast<float>(ls)) * 0.25f;

        const std::uint32_t qh_b = load_u8_g(blk + 66u + ib32);
        const std::uint32_t l0 = half16 * 2u;
        const std::uint32_t g0 = load_u8_g(blk + 2u + ib32 * 4u + l0) | (((qh_b >> (2u * l0)) & 3u) << 8);
        const std::uint32_t g1 = load_u8_g(blk + 2u + ib32 * 4u + l0 + 1u) | (((qh_b >> (2u * (l0 + 1u))) & 3u) << 8);
        const std::uint32_t s0 = load_u8_g(blk + 34u + ib32 * 4u + l0);
        const std::uint32_t s1 = load_u8_g(blk + 34u + ib32 * 4u + l0 + 1u);
        lo8 = unpack_iq8_to_bf16x8(lut.grid[g0 * 2u], lut.grid[g0 * 2u + 1u], s0);
        hi8 = unpack_iq8_to_bf16x8(lut.grid[g1 * 2u], lut.grid[g1 * 2u + 1u], s1);
    }
};

template <>
struct PrefillFormatTraits<GgmlQuantKind::IQ3_XXS> {
    static constexpr std::size_t kBlockElems = 256u;
    static constexpr std::size_t kBlockBytes = 98u;
    static constexpr bool kScalePer16 = false;
    static constexpr bool kHasLdsLut = true;
    using LdsLut = PrefillIqLut<256u, true>;

    __device__ __forceinline__ static void load_lut(LdsLut& lut, std::uint32_t tid) {
        lut.load_from(kIq3xxsGridU32, tid);
    }

    __device__ __forceinline__ static void unpack_16(
        const LdsLut& lut,
        const std::uint8_t* w_row,
        std::size_t k0,
        std::uint32_t half16,
        u32x4& lo8,
        u32x4& hi8,
        float& scale) {
        const std::uint8_t* blk = w_row + (k0 >> 8) * 98u;
        const std::uint32_t ib32 = static_cast<std::uint32_t>((k0 >> 5) & 7u);
        const float d = f16_u16_to_f32(load_u16_g(blk));
        const std::uint32_t aux = load_u32_a2(blk + 66u + ib32 * 4u);
        scale = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;

        const std::uint32_t l0 = half16 * 2u;
        const std::uint32_t qp0 = load_u16_g(blk + 2u + (ib32 * 4u + l0) * 2u);
        const std::uint32_t qp1 = load_u16_g(blk + 2u + (ib32 * 4u + l0 + 1u) * 2u);
        const std::uint32_t s0 = lut.signs[(aux >> (7u * l0)) & 127u];
        const std::uint32_t s1 = lut.signs[(aux >> (7u * (l0 + 1u))) & 127u];
        lo8 = unpack_iq8_to_bf16x8(lut.grid[qp0 & 0xFFu], lut.grid[qp0 >> 8], s0);
        hi8 = unpack_iq8_to_bf16x8(lut.grid[qp1 & 0xFFu], lut.grid[qp1 >> 8], s1);
    }
};

template <>
struct PrefillFormatTraits<GgmlQuantKind::IQ3_S> {
    static constexpr std::size_t kBlockElems = 256u;
    static constexpr std::size_t kBlockBytes = 110u;
    static constexpr bool kScalePer16 = false;
    static constexpr bool kHasLdsLut = true;
    using LdsLut = PrefillIqLut<512u, false>;

    __device__ __forceinline__ static void load_lut(LdsLut& lut, std::uint32_t tid) {
        lut.load_from(kIq3sGridU32, tid);
    }

    __device__ __forceinline__ static void unpack_16(
        const LdsLut& lut,
        const std::uint8_t* w_row,
        std::size_t k0,
        std::uint32_t half16,
        u32x4& lo8,
        u32x4& hi8,
        float& scale) {
        const std::uint8_t* blk = w_row + (k0 >> 8) * 110u;
        const std::uint32_t ib32 = static_cast<std::uint32_t>((k0 >> 5) & 7u);
        const float d = f16_u16_to_f32(load_u16_g(blk));
        const std::uint32_t sc_byte = load_u8_g(blk + 106u + (ib32 >> 1));
        const std::uint32_t ls = (ib32 & 1u) ? (sc_byte >> 4) : (sc_byte & 0xFu);
        scale = d * static_cast<float>(1u + 2u * ls);

        const std::uint32_t qh_b = load_u8_g(blk + 66u + ib32);
        const std::uint32_t l0 = half16 * 2u;
        const std::uint32_t qp0 = load_u16_g(blk + 2u + (ib32 * 4u + l0) * 2u);
        const std::uint32_t qp1 = load_u16_g(blk + 2u + (ib32 * 4u + l0 + 1u) * 2u);
        const std::uint32_t i0_lo = (qp0 & 0xFFu) | (((qh_b >> (2u * l0 + 0u)) & 1u) << 8);
        const std::uint32_t i0_hi = (qp0 >> 8) | (((qh_b >> (2u * l0 + 1u)) & 1u) << 8);
        const std::uint32_t i1_lo = (qp1 & 0xFFu) | (((qh_b >> (2u * (l0 + 1u) + 0u)) & 1u) << 8);
        const std::uint32_t i1_hi = (qp1 >> 8) | (((qh_b >> (2u * (l0 + 1u) + 1u)) & 1u) << 8);
        const std::uint32_t s0 = load_u8_g(blk + 74u + ib32 * 4u + l0);
        const std::uint32_t s1 = load_u8_g(blk + 74u + ib32 * 4u + l0 + 1u);
        lo8 = unpack_iq8_to_bf16x8(lut.grid[i0_lo], lut.grid[i0_hi], s0);
        hi8 = unpack_iq8_to_bf16x8(lut.grid[i1_lo], lut.grid[i1_hi], s1);
    }
};

// Shared exact-scale BF16 WMMA tile body (BM=64, BN=128, BK=32, 8 waves, <= 21,632 B LDS).
template <GgmlQuantKind Kind, bool OutBf16>
__device__ __forceinline__ void ggml_wmma_64x128_bk32_tile(
    const typename PrefillFormatTraits<Kind>::LdsLut& s_lut,
    u32x4 (&s_a)[64][4],
    u32x4 (&s_b)[128][4],
    float (&s_sb)[128][2],
    const std::uint16_t* x_tile,
    const std::uint8_t* w_expert,
    void* out_tile,
    std::size_t m_cnt,
    std::size_t n,
    std::size_t k,
    std::size_t n0,
    std::uint32_t tid) {
    using Traits = PrefillFormatTraits<Kind>;

    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const std::uint32_t wm = wave >> 2;  // 0..1 (32 M-rows per wave)
    const std::uint32_t wn = wave & 3u;  // 0..3 (32 N-cols per wave)
    const std::uint32_t l16 = lane & 15u;
    const std::uint32_t hf = lane >> 4;

    const std::uint32_t a_row = tid >> 2;  // 0..63
    const std::uint32_t a_c16 = tid & 3u;  // 0..3
    const std::uint32_t a_swz = a_c16 ^ (a_row & 3u);
    const bool a_valid = a_row < m_cnt;
    const std::uint16_t* xa_ptr = x_tile + (a_valid ? static_cast<std::size_t>(a_row) : 0u) * k + a_c16 * 8u;

    const std::uint32_t b_row = tid >> 1;  // 0..127
    const std::uint32_t b_h = tid & 1u;    // 0..1
    const std::size_t gn_load = n0 + b_row;
    const bool b_valid = gn_load < n;
    const std::size_t row_bytes = (k / Traits::kBlockElems) * Traits::kBlockBytes;
    const std::uint8_t* wb_row = w_expert + (b_valid ? gn_load : 0u) * row_bytes;
    const std::uint32_t b_swz0 = (b_h * 2u + 0u) ^ (b_row & 3u);
    const std::uint32_t b_swz1 = (b_h * 2u + 1u) ^ (b_row & 3u);

    const std::uint32_t m_lds0 = wm * 32u;
    const std::uint32_t n_lds0 = wn * 32u;
    const std::uint32_t a_r0 = m_lds0 + l16;
    const std::uint32_t a_r1 = m_lds0 + 16u + l16;
    const std::uint32_t b_r0 = n_lds0 + l16;
    const std::uint32_t b_r1 = n_lds0 + 16u + l16;

    const u32x4 zero4 = {0u, 0u, 0u, 0u};
    v8f acc00 = v8f_zero();
    v8f acc01 = v8f_zero();
    v8f acc10 = v8f_zero();
    v8f acc11 = v8f_zero();

    for (std::size_t k0 = 0u; k0 < k; k0 += kMoeGgmlWmmaBk) {
        s_a[a_row][a_swz] = a_valid ? load_bf16x8_safe(xa_ptr + k0) : zero4;

        u32x4 lo8 = zero4;
        u32x4 hi8 = zero4;
        float sc = 0.0f;
        if (b_valid) {
            Traits::unpack_16(s_lut, wb_row, k0, b_h, lo8, hi8, sc);
        }
        s_b[b_row][b_swz0] = lo8;
        s_b[b_row][b_swz1] = hi8;
        s_sb[b_row][b_h] = sc;
        lds_barrier();

        if constexpr (Traits::kScalePer16) {
#pragma unroll
            for (std::uint32_t k16 = 0u; k16 < 2u; ++k16) {
                const std::uint32_t c_idx = k16 * 2u + hf;
                const u32x4 a0 = s_a[a_r0][c_idx ^ (a_r0 & 3u)];
                const u32x4 a1 = s_a[a_r1][c_idx ^ (a_r1 & 3u)];
                const u32x4 b0 = s_b[b_r0][c_idx ^ (b_r0 & 3u)];
                const u32x4 b1 = s_b[b_r1][c_idx ^ (b_r1 & 3u)];
                const float sb0 = s_sb[b_r0][k16];
                const float sb1 = s_sb[b_r1][k16];

                const v8f p00 = wmma_bf16(a0, b0, v8f_zero());
                const v8f p01 = wmma_bf16(a0, b1, v8f_zero());
                const v8f p10 = wmma_bf16(a1, b0, v8f_zero());
                const v8f p11 = wmma_bf16(a1, b1, v8f_zero());
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    acc00[e] = fmaf(p00[e], sb0, acc00[e]);
                    acc01[e] = fmaf(p01[e], sb1, acc01[e]);
                    acc10[e] = fmaf(p10[e], sb0, acc10[e]);
                    acc11[e] = fmaf(p11[e], sb1, acc11[e]);
                }
            }
        } else {
            const u32x4 a0_0 = s_a[a_r0][hf ^ (a_r0 & 3u)];
            const u32x4 a1_0 = s_a[a_r1][hf ^ (a_r1 & 3u)];
            const u32x4 b0_0 = s_b[b_r0][hf ^ (b_r0 & 3u)];
            const u32x4 b1_0 = s_b[b_r1][hf ^ (b_r1 & 3u)];

            v8f p00 = wmma_bf16(a0_0, b0_0, v8f_zero());
            v8f p01 = wmma_bf16(a0_0, b1_0, v8f_zero());
            v8f p10 = wmma_bf16(a1_0, b0_0, v8f_zero());
            v8f p11 = wmma_bf16(a1_0, b1_0, v8f_zero());

            const std::uint32_t c1 = 2u + hf;
            const u32x4 a0_1 = s_a[a_r0][c1 ^ (a_r0 & 3u)];
            const u32x4 a1_1 = s_a[a_r1][c1 ^ (a_r1 & 3u)];
            const u32x4 b0_1 = s_b[b_r0][c1 ^ (b_r0 & 3u)];
            const u32x4 b1_1 = s_b[b_r1][c1 ^ (b_r1 & 3u)];

            p00 = wmma_bf16(a0_1, b0_1, p00);
            p01 = wmma_bf16(a0_1, b1_1, p01);
            p10 = wmma_bf16(a1_1, b0_1, p10);
            p11 = wmma_bf16(a1_1, b1_1, p11);

            const float sb0 = s_sb[b_r0][0];
            const float sb1 = s_sb[b_r1][0];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                acc00[e] = fmaf(p00[e], sb0, acc00[e]);
                acc01[e] = fmaf(p01[e], sb1, acc01[e]);
                acc10[e] = fmaf(p10[e], sb0, acc10[e]);
                acc11[e] = fmaf(p11[e], sb1, acc11[e]);
            }
        }

        if (k0 + kMoeGgmlWmmaBk < k) {
            lds_barrier();
        }
    }

    const std::size_t gn0 = n0 + b_r0;
    const std::size_t gn1 = n0 + b_r1;
    const std::size_t gm0_base = static_cast<std::size_t>(m_lds0) + static_cast<std::size_t>(hf) * 8u;
    const std::size_t gm1_base = gm0_base + 16u;

    if (gn0 < n) {
#pragma unroll
        for (std::size_t e = 0u; e < 8u; ++e) {
            if (gm0_base + e < m_cnt) {
                store_scalar_out<OutBf16>(out_tile, (gm0_base + e) * n + gn0, acc00[e]);
            }
            if (gm1_base + e < m_cnt) {
                store_scalar_out<OutBf16>(out_tile, (gm1_base + e) * n + gn0, acc10[e]);
            }
        }
    }
    if (gn1 < n) {
#pragma unroll
        for (std::size_t e = 0u; e < 8u; ++e) {
            if (gm0_base + e < m_cnt) {
                store_scalar_out<OutBf16>(out_tile, (gm0_base + e) * n + gn1, acc01[e]);
            }
            if (gm1_base + e < m_cnt) {
                store_scalar_out<OutBf16>(out_tile, (gm1_base + e) * n + gn1, acc11[e]);
            }
        }
    }
}

template <GgmlQuantKind Kind, bool OutBf16>
__global__ R4D_WAVES(4) __attribute__((amdgpu_flat_work_group_size(256, 256))) void ggml_gemm_wmma_64x128_bk32_kernel(
    const std::uint16_t* __restrict__ x_bf16,
    const std::uint8_t* __restrict__ w_quant,
    void* __restrict__ out,
    std::size_t m,
    std::size_t n,
    std::size_t k) {
    using Traits = PrefillFormatTraits<Kind>;
    __shared__ __attribute__((aligned(16))) u32x4 s_a[64][4];
    __shared__ __attribute__((aligned(16))) u32x4 s_b[128][4];
    __shared__ __attribute__((aligned(16))) float s_sb[128][2];
    __shared__ typename Traits::LdsLut s_lut;
    static_assert(
        sizeof(s_a) + sizeof(s_b) + sizeof(s_sb) + sizeof(s_lut) <= 32768u,
        "GGML WMMA LDS must stay <= 32,768 B for 2 CTAs/CU");

    const std::size_t n0 = static_cast<std::size_t>(blockIdx.x) * kMoeGgmlWmmaBn;
    const std::size_t m0 = static_cast<std::size_t>(blockIdx.y) * kMoeGgmlWmmaBm;
    if (n0 >= n || m0 >= m) {
        return;
    }

    const std::uint32_t tid = threadIdx.x;
    if constexpr (Traits::kHasLdsLut) {
        Traits::load_lut(s_lut, tid);
        lds_barrier();
    }

    const std::size_t m_rem = m - m0;
    const std::size_t m_cnt = (m_rem < kMoeGgmlWmmaBm) ? m_rem : kMoeGgmlWmmaBm;
    void* out_tile = OutBf16 ? static_cast<void*>(static_cast<std::uint16_t*>(out) + m0 * n)
                             : static_cast<void*>(static_cast<float*>(out) + m0 * n);

    ggml_wmma_64x128_bk32_tile<Kind, OutBf16>(
        s_lut, s_a, s_b, s_sb, x_bf16 + m0 * k, w_quant, out_tile, m_cnt, n, k, n0, tid);
}

template <GgmlQuantKind Kind>
void launch_wmma_kind(
    const std::uint16_t* x_bf16,
    const std::uint8_t* w_quant,
    void* out,
    DataType out_dtype,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    hipStream_t stream) {
    const MoeGgmlLaunchConfig cfg = compute_ggml_wmma_launch_config(m, n);
    if (cfg.grid_x == 0u || cfg.grid_y == 0u || cfg.block_x == 0u) {
        return;
    }
    const dim3 grid(cfg.grid_x, cfg.grid_y, cfg.grid_z);
    const dim3 block(cfg.block_x);
    if (out_dtype == DataType::BF16) {
        ggml_gemm_wmma_64x128_bk32_kernel<Kind, true><<<grid, block, 0, stream>>>(x_bf16, w_quant, out, m, n, k);
    } else if (out_dtype == DataType::F32) {
        ggml_gemm_wmma_64x128_bk32_kernel<Kind, false><<<grid, block, 0, stream>>>(x_bf16, w_quant, out, m, n, k);
    } else {
        throw std::invalid_argument(
            "amiom::ops::quant_gemm: unsupported output dtype " + std::string(dtype_name(out_dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

template <GgmlQuantKind Kind, bool OutBf16>
__global__ R4D_WAVES(4)
    __attribute__((amdgpu_flat_work_group_size(256, 256))) void ggml_grouped_wmma_64x128_bk32_kernel(
        const std::uint16_t* __restrict__ x_sorted,
        const std::uint8_t* __restrict__ w_stacked,
        const std::uint32_t* __restrict__ tile_counts,
        const GgmlGroupedTile* __restrict__ wmma_tiles,
        void* __restrict__ out,
        std::size_t n,
        std::size_t k) {
    using Traits = PrefillFormatTraits<Kind>;
    __shared__ __attribute__((aligned(16))) u32x4 s_a[64][4];
    __shared__ __attribute__((aligned(16))) u32x4 s_b[128][4];
    __shared__ __attribute__((aligned(16))) float s_sb[128][2];
    __shared__ typename Traits::LdsLut s_lut;
    static_assert(
        sizeof(s_a) + sizeof(s_b) + sizeof(s_sb) + sizeof(s_lut) <= 32768u,
        "Grouped GGML WMMA LDS must stay <= 32,768 B for 2 CTAs/CU");

    const std::uint32_t num_wmma = *make_wave_uniform_const_ptr(tile_counts + 1u);
    if (blockIdx.y >= num_wmma) {
        return;
    }
    const std::size_t n0 = static_cast<std::size_t>(blockIdx.x) * kMoeGgmlWmmaBn;
    if (n0 >= n) {
        return;
    }

    const std::uint32_t tid = threadIdx.x;
    if constexpr (Traits::kHasLdsLut) {
        Traits::load_lut(s_lut, tid);
        lds_barrier();
    }

    const std::size_t expert_w_stride = n * (k / Traits::kBlockElems) * Traits::kBlockBytes;
    for (std::uint32_t ti = blockIdx.y; ti < num_wmma; ti += gridDim.y) {
        const u32x4 tv = *make_wave_uniform_const_ptr(reinterpret_cast<const u32x4*>(wmma_tiles + ti));
        const std::size_t expert = static_cast<std::size_t>(tv[0]);
        const std::size_t r_start = static_cast<std::size_t>(tv[1]);
        const std::size_t m_cnt = static_cast<std::size_t>(tv[2]);
        void* out_tile = OutBf16 ? static_cast<void*>(static_cast<std::uint16_t*>(out) + r_start * n)
                                 : static_cast<void*>(static_cast<float*>(out) + r_start * n);
        ggml_wmma_64x128_bk32_tile<Kind, OutBf16>(
            s_lut,
            s_a,
            s_b,
            s_sb,
            x_sorted + r_start * k,
            w_stacked + expert * expert_w_stride,
            out_tile,
            m_cnt,
            n,
            k,
            n0,
            tid);
        if (ti + gridDim.y < num_wmma) {
            lds_barrier();
        }
    }
}

template <GgmlQuantKind Kind>
void launch_grouped_wmma_kind(
    const std::uint16_t* x_sorted,
    const std::uint8_t* w_stacked,
    const std::uint32_t* tile_counts,
    const GgmlGroupedTile* wmma_tiles,
    std::size_t max_wmma_tiles,
    void* out,
    DataType out_dtype,
    std::size_t n,
    std::size_t k,
    hipStream_t stream) {
    if (max_wmma_tiles == 0u || n == 0u || k == 0u) {
        return;
    }
    const std::uint32_t gx = static_cast<std::uint32_t>((n + kMoeGgmlWmmaBn - 1u) / kMoeGgmlWmmaBn);
    const std::uint32_t gy =
        static_cast<std::uint32_t>(max_wmma_tiles < kMoeGgmlMaxGridYz ? max_wmma_tiles : kMoeGgmlMaxGridYz);
    if (out_dtype == DataType::BF16) {
        ggml_grouped_wmma_64x128_bk32_kernel<Kind, true><<<dim3(gx, gy, 1u), dim3(kMoeGgmlWmmaThreads), 0, stream>>>(
            x_sorted, w_stacked, tile_counts, wmma_tiles, out, n, k);
    } else if (out_dtype == DataType::F32) {
        ggml_grouped_wmma_64x128_bk32_kernel<Kind, false><<<dim3(gx, gy, 1u), dim3(kMoeGgmlWmmaThreads), 0, stream>>>(
            x_sorted, w_stacked, tile_counts, wmma_tiles, out, n, k);
    } else {
        throw std::invalid_argument(
            "amiom::ops::ggml_grouped_gemm: unsupported output dtype " + std::string(dtype_name(out_dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace

void launch_ggml_gemm_wmma_kernel(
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
        kind, [&](auto tag) { launch_wmma_kind<decltype(tag)::value>(xp, wp, out, out_dtype, m, n, k, stream); });
}

void launch_ggml_grouped_wmma_kernel(
    GgmlQuantKind kind,
    const void* x_sorted_bf16,
    const void* w_stacked,
    const std::uint32_t* tile_counts,
    const GgmlGroupedTile* wmma_tiles,
    std::size_t max_wmma_tiles,
    void* out,
    DataType out_dtype,
    std::size_t n,
    std::size_t k,
    hipStream_t stream) {
    const auto* xp = static_cast<const std::uint16_t*>(x_sorted_bf16);
    const auto* wp = static_cast<const std::uint8_t*>(w_stacked);
    dispatch_ggml_kind(kind, [&](auto tag) {
        launch_grouped_wmma_kind<decltype(tag)::value>(
            xp, wp, tile_counts, wmma_tiles, max_wmma_tiles, out, out_dtype, n, k, stream);
    });
}

}  // namespace amiom::ops::detail
