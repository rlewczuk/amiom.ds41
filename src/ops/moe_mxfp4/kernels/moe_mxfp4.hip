// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "ops/moe_mxfp4/moe_mxfp4_detail.hpp"

// Local gfx1201 (RDNA4) Wave32 helper macros (zero sibling op header dependencies).
#define R4D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

namespace amiom::ops::detail {

namespace {

using u32x2 = unsigned int __attribute__((ext_vector_type(2)));
using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
using i2v = int __attribute__((ext_vector_type(2)));
using f2v = float __attribute__((ext_vector_type(2)));
using f8v = float __attribute__((ext_vector_type(8)));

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

template <int Ctrl>
__device__ __forceinline__ std::uint32_t dpp_quad_perm_u32(std::uint32_t v) {
    return static_cast<std::uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(v), Ctrl, 0xF, 0xF, true));
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += __uint_as_float(xor_lane_u32<16>(__float_as_uint(v)));
    v += __uint_as_float(xor_lane_u32<8>(__float_as_uint(v)));
    v += __uint_as_float(xor_lane_u32<4>(__float_as_uint(v)));
    v += __uint_as_float(xor_lane_u32<2>(__float_as_uint(v)));
    v += __uint_as_float(xor_lane_u32<1>(__float_as_uint(v)));
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, __uint_as_float(xor_lane_u32<16>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(xor_lane_u32<8>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(xor_lane_u32<4>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(xor_lane_u32<2>(__float_as_uint(v))));
    v = fmaxf(v, __uint_as_float(xor_lane_u32<1>(__float_as_uint(v))));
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

__device__ __forceinline__ std::uint32_t bf16x2_pack(float lo, float hi) {
    return __builtin_amdgcn_perm(bf16_hi_rne_nan(hi), bf16_hi_rne_nan(lo), 0x07060302u);
}

__device__ __forceinline__ float ue8m0_u32_to_f32(std::uint32_t s) {
    std::uint32_t bits = s << 23;
    bits = (s == 0u) ? 0x00400000u : bits;
    bits = (s == 255u) ? 0x7FC00000u : bits;
    return __uint_as_float(bits);
}

template <bool Hi>
__device__ __forceinline__ f2v e4m3_pk_to_f32(std::uint32_t word) {
#if __has_builtin(__builtin_amdgcn_cvt_pk_f32_fp8)
    return __builtin_amdgcn_cvt_pk_f32_fp8(word, Hi);
#else
    constexpr std::uint32_t kShift = Hi ? 16u : 0u;
    auto dec = [](std::uint32_t b) -> float {
        const std::uint32_t sign = (b & 0x80u) << 24;
        const std::uint32_t ex = (b >> 3) & 0x0Fu;
        const std::uint32_t mn = b & 0x07u;
        const float nrm = __uint_as_float(((ex + 120u) << 23) | (mn << 20));
        const float sub = static_cast<float>(mn) * (1.0f / 512.0f);
        return __uint_as_float(__float_as_uint(ex ? nrm : sub) | sign);
    };
    return f2v{dec((word >> kShift) & 0xFFu), dec((word >> (kShift + 8u)) & 0xFFu)};
#endif
}

// 2-VGPR register-LUT MXFP4 (E2M1) -> F8_E4M3 unpack via v_perm_b32:
// kMagLo = {0.0, 0.5, 1.0, 1.5} in E4M3FN = {0x00, 0x30, 0x38, 0x3C}
// kMagHi = {2.0, 3.0, 4.0, 6.0} in E4M3FN = {0x40, 0x44, 0x48, 0x4C}
inline constexpr std::uint32_t kMxfp4MagLo = 0x3C383000u;
inline constexpr std::uint32_t kMxfp4MagHi = 0x4C484440u;

__device__ __forceinline__ std::uint32_t unpack_mxfp4_lo_to_fp8(std::uint32_t q) {
    const std::uint32_t sel = q & 0x07070707u;
    const std::uint32_t sgn = (q & 0x08080808u) << 4;
    return __builtin_amdgcn_perm(kMxfp4MagHi, kMxfp4MagLo, sel) | sgn;
}

__device__ __forceinline__ std::uint32_t unpack_mxfp4_hi_to_fp8(std::uint32_t q) {
    const std::uint32_t sel = (q >> 4) & 0x07070707u;
    const std::uint32_t sgn = q & 0x80808080u;
    return __builtin_amdgcn_perm(kMxfp4MagHi, kMxfp4MagLo, sel) | sgn;
}

template <bool NonTemporal>
__device__ __forceinline__ std::uint32_t load_u32_global(const std::uint32_t* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(as_global<std::uint32_t>(p));
    } else {
        return *as_global<std::uint32_t>(p);
    }
}

__device__ __forceinline__ std::uint32_t load_u32_bytes(const std::uint8_t* p, bool aligned4) {
    if (aligned4) {
        return *as_global<std::uint32_t>(p);
    }
    const std::uint32_t b0 = *as_global<std::uint8_t>(p + 0);
    const std::uint32_t b1 = *as_global<std::uint8_t>(p + 1);
    const std::uint32_t b2 = *as_global<std::uint8_t>(p + 2);
    const std::uint32_t b3 = *as_global<std::uint8_t>(p + 3);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Loads 17-byte block_mxfp4 across a 4-lane quad (sub = lane & 3 in 0..3):
// Each lane loads 1 aligned word (lane 3 also loads word 4), extracts e from base[0]
// via quad-perm 0x00, and aligns qs[sub*4 .. sub*4+3] via v_alignbyte_b32.
// Safe at any 1-byte Tensor::view() alignment; NonTemporal strictly gated to MT == 1.
template <bool NonTemporal>
__device__ __forceinline__ void load_mxfp4_block_sub4(
    const std::uint8_t* blk_ptr, std::uint32_t sub, std::uint32_t& e_out, std::uint32_t& q_word_out) {
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(blk_ptr);
    const std::uint32_t off = static_cast<std::uint32_t>(addr & 3u);
    const auto* base = reinterpret_cast<const std::uint32_t*>(addr & ~std::uintptr_t{3});

    const std::uint32_t w_cur = load_u32_global<NonTemporal>(base + sub);
    const std::uint32_t w0 = dpp_quad_perm_u32<0x00>(w_cur);
    const std::uint32_t w_hi_dpp = dpp_quad_perm_u32<0xF9>(w_cur);
    const std::uint32_t w_hi = (sub == 3u) ? load_u32_global<NonTemporal>(base + 4u) : w_hi_dpp;

    e_out = (w0 >> (off * 8u)) & 0xFFu;
    const std::uint32_t sh = (off + 1u) & 3u;
    q_word_out = (off == 3u) ? w_hi : __builtin_amdgcn_alignbyte(w_hi, w_cur, sh);
}

// Scalar 1-thread load of one 17-byte block_mxfp4 (used by prefill/grouped WMMA staging, never NT).
__device__ __forceinline__ void load_mxfp4_block_scalar(
    const std::uint8_t* blk_ptr, std::uint8_t& e_out, u32x4& qs_out) {
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(blk_ptr);
    const std::uint32_t off = static_cast<std::uint32_t>(addr & 3u);
    const auto* base = reinterpret_cast<const std::uint32_t*>(addr & ~std::uintptr_t{3});

    const std::uint32_t w0 = *as_global<std::uint32_t>(base + 0u);
    const std::uint32_t w1 = *as_global<std::uint32_t>(base + 1u);
    const std::uint32_t w2 = *as_global<std::uint32_t>(base + 2u);
    const std::uint32_t w3 = *as_global<std::uint32_t>(base + 3u);
    const std::uint32_t w4 = *as_global<std::uint32_t>(base + 4u);

    e_out = static_cast<std::uint8_t>((w0 >> (off * 8u)) & 0xFFu);
    const bool s3 = (off == 3u);
    const std::uint32_t sh = (off + 1u) & 3u;
    qs_out[0] = s3 ? w1 : __builtin_amdgcn_alignbyte(w1, w0, sh);
    qs_out[1] = s3 ? w2 : __builtin_amdgcn_alignbyte(w2, w1, sh);
    qs_out[2] = s3 ? w3 : __builtin_amdgcn_alignbyte(w3, w2, sh);
    qs_out[3] = s3 ? w4 : __builtin_amdgcn_alignbyte(w4, w3, sh);
}

__device__ __forceinline__ u32x4 load_16b_fp8(const std::uint8_t* p, bool aligned16) {
    if (aligned16) {
        return *as_global<u32x4>(p);
    }
    u32x4 v = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        std::uint32_t word = 0u;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            word |= static_cast<std::uint32_t>(*as_global<std::uint8_t>(p + w * 4 + b)) << (8 * b);
        }
        v[w] = word;
    }
    return v;
}

__device__ __forceinline__ f8v f8v_zero() {
    f8v z;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        z[j] = 0.0f;
    }
    return z;
}

__device__ __forceinline__ f8v wmma_fp8(i2v a, i2v b, f8v c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

template <std::uint32_t Rows>
__device__ __forceinline__ void store_swz_a_16b(
    std::uint8_t (&lds)[Rows][64], std::uint32_t row, std::uint32_t c16_swz_byte, bool swap_halves, u32x4 v) {
    const u32x4 out_v = swap_halves ? u32x4{v[2], v[3], v[0], v[1]} : v;
    *reinterpret_cast<u32x4*>(&lds[row][c16_swz_byte]) = out_v;
}

template <std::uint32_t Rows>
__device__ __forceinline__ i2v
load_swz_a_frag(const std::uint8_t (&lds)[Rows][64], std::uint32_t row0, std::uint32_t k_off, std::uint32_t lane) {
    const std::uint32_t row = row0 + (lane & 15u);
    const std::uint32_t g = (k_off >> 3) + (lane >> 4);
    const std::uint32_t g_swz = g ^ ((row >> 1) & 7u);
    const u32x2 v = *reinterpret_cast<const u32x2*>(&lds[row][g_swz * 8u]);
    return i2v{static_cast<int>(v[0]), static_cast<int>(v[1])};
}

template <std::uint32_t Rows>
__device__ __forceinline__ u32x2
load_swz_w_qs(const std::uint8_t (&lds)[Rows][32], std::uint32_t n_lds, std::uint32_t kg, std::uint32_t lane) {
    const std::uint32_t row = n_lds + (lane & 15u);
    const std::uint32_t g = (kg << 1) + (lane >> 4);
    const std::uint32_t g_swz = g ^ ((row >> 2) & 3u);
    return *reinterpret_cast<const u32x2*>(&lds[row][g_swz * 8u]);
}

template <bool OutBf16>
__device__ __forceinline__ void store_wmma_tile8(
    void* __restrict__ out, std::size_t m, std::size_t n, std::size_t row, std::size_t col, const f8v& v) {
    if (row >= m) {
        return;
    }
    if constexpr (OutBf16) {
        std::uint16_t* dst = static_cast<std::uint16_t*>(out) + row * n + col;
        if (col + 8u <= n && (reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u) {
            const u32x4 packed = {
                bf16x2_pack(v[0], v[1]),
                bf16x2_pack(v[2], v[3]),
                bf16x2_pack(v[4], v[5]),
                bf16x2_pack(v[6], v[7]),
            };
            *as_global_mut<u32x4>(dst) = packed;
        } else {
#pragma unroll
            for (std::uint32_t j = 0u; j < 8u; ++j) {
                if (col + j < n) {
                    *as_global_mut<std::uint16_t>(dst + j) = f32_to_bf16_bits(v[j]);
                }
            }
        }
    } else {
        float* dst = static_cast<float*>(out) + row * n + col;
        if (col + 8u <= n && (reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u) {
            const u32x4 lo = {
                __float_as_uint(v[0]),
                __float_as_uint(v[1]),
                __float_as_uint(v[2]),
                __float_as_uint(v[3]),
            };
            const u32x4 hi = {
                __float_as_uint(v[4]),
                __float_as_uint(v[5]),
                __float_as_uint(v[6]),
                __float_as_uint(v[7]),
            };
            *as_global_mut<u32x4>(dst) = lo;
            *as_global_mut<u32x4>(dst + 4) = hi;
        } else {
#pragma unroll
            for (std::uint32_t j = 0u; j < 8u; ++j) {
                if (col + j < n) {
                    *as_global_mut<float>(dst + j) = v[j];
                }
            }
        }
    }
}

__device__ __forceinline__ void mxfp4_wmma_load_w_ntile(
    const std::uint8_t (&sw_qs)[128][32],
    const std::uint8_t (&sw_sc)[2][128],
    std::uint32_t n_lds,
    std::uint32_t kg,
    std::uint32_t lane,
    i2v& wf_a,
    i2v& wf_b,
    float (&ws)[8]) {
    const u32x2 q = load_swz_w_qs(sw_qs, n_lds, kg, lane);
    wf_a = {
        static_cast<int>(unpack_mxfp4_lo_to_fp8(q[0])),
        static_cast<int>(unpack_mxfp4_lo_to_fp8(q[1])),
    };
    wf_b = {
        static_cast<int>(unpack_mxfp4_hi_to_fp8(q[0])),
        static_cast<int>(unpack_mxfp4_hi_to_fp8(q[1])),
    };

    const std::uint32_t col_lds = n_lds + (lane >> 4) * 8u;
    const u32x2 sc8 = *reinterpret_cast<const u32x2*>(&sw_sc[kg][col_lds]);
    ws[0] = ue8m0_u32_to_f32(sc8[0] & 0xFFu);
    ws[1] = ue8m0_u32_to_f32((sc8[0] >> 8) & 0xFFu);
    ws[2] = ue8m0_u32_to_f32((sc8[0] >> 16) & 0xFFu);
    ws[3] = ue8m0_u32_to_f32((sc8[0] >> 24) & 0xFFu);
    ws[4] = ue8m0_u32_to_f32(sc8[1] & 0xFFu);
    ws[5] = ue8m0_u32_to_f32((sc8[1] >> 8) & 0xFFu);
    ws[6] = ue8m0_u32_to_f32((sc8[1] >> 16) & 0xFFu);
    ws[7] = ue8m0_u32_to_f32((sc8[1] >> 24) & 0xFFu);
}

template <std::uint32_t ARows>
__device__ __forceinline__ void mxfp4_wmma_2m_step(
    const std::uint8_t (&sa)[ARows][64],
    std::uint32_t m_lds,
    std::uint32_t k_base,
    std::uint32_t lane,
    i2v wf_a,
    i2v wf_b,
    const float (&ws)[8],
    float as0,
    float as1,
    f8v& acc0,
    f8v& acc1) {
    const i2v af0 = load_swz_a_frag(sa, m_lds + 0u, k_base, lane);
    const i2v af1 = load_swz_a_frag(sa, m_lds + 16u, k_base, lane);
    const i2v af0b = load_swz_a_frag(sa, m_lds + 0u, k_base + 16u, lane);
    const i2v af1b = load_swz_a_frag(sa, m_lds + 16u, k_base + 16u, lane);
    __builtin_amdgcn_sched_barrier(0);
    f8v t0 = wmma_fp8(wf_a, af0, f8v_zero());
    f8v t1 = wmma_fp8(wf_a, af1, f8v_zero());
    __builtin_amdgcn_sched_barrier(0);
    t0 = wmma_fp8(wf_b, af0b, t0);
    t1 = wmma_fp8(wf_b, af1b, t1);
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc0[j] = __builtin_fmaf(t0[j], as0 * ws[j], acc0[j]);
        acc1[j] = __builtin_fmaf(t1[j], as1 * ws[j], acc1[j]);
    }
}

template <std::uint32_t ARows>
__device__ __forceinline__ void mxfp4_wmma_ntile_2m_group32(
    const std::uint8_t (&sa)[ARows][64],
    const std::uint8_t (&sw_qs)[128][32],
    const std::uint8_t (&sw_sc)[2][128],
    std::uint32_t m_lds0,
    std::uint32_t n_lds,
    std::uint32_t kg,
    std::uint32_t lane,
    float as0,
    float as1,
    f8v& acc0,
    f8v& acc1) {
    i2v wf_a;
    i2v wf_b;
    float ws[8];
    mxfp4_wmma_load_w_ntile(sw_qs, sw_sc, n_lds, kg, lane, wf_a, wf_b, ws);
    mxfp4_wmma_2m_step(sa, m_lds0, kg << 5, lane, wf_a, wf_b, ws, as0, as1, acc0, acc1);
}

template <std::uint32_t ARows>
__device__ __forceinline__ void mxfp4_wmma_ntile_4m_group32(
    const std::uint8_t (&sa)[ARows][64],
    const std::uint8_t (&sw_qs)[128][32],
    const std::uint8_t (&sw_sc)[2][128],
    std::uint32_t m_lds0,
    std::uint32_t n_lds,
    std::uint32_t kg,
    std::uint32_t lane,
    float as0,
    float as1,
    float as2,
    float as3,
    f8v& acc0,
    f8v& acc1,
    f8v& acc2,
    f8v& acc3) {
    i2v wf_a;
    i2v wf_b;
    float ws[8];
    mxfp4_wmma_load_w_ntile(sw_qs, sw_sc, n_lds, kg, lane, wf_a, wf_b, ws);
    const std::uint32_t k_base = kg << 5;
    mxfp4_wmma_2m_step(sa, m_lds0 + 0u, k_base, lane, wf_a, wf_b, ws, as0, as1, acc0, acc1);
    mxfp4_wmma_2m_step(sa, m_lds0 + 32u, k_base, lane, wf_a, wf_b, ws, as2, as3, acc2, acc3);
}

__device__ __forceinline__ float dot4_fp8(std::uint32_t a_word, std::uint32_t w_word) {
    const f2v a_lo = e4m3_pk_to_f32<false>(a_word);
    const f2v w_lo = e4m3_pk_to_f32<false>(w_word);
    const f2v a_hi = e4m3_pk_to_f32<true>(a_word);
    const f2v w_hi = e4m3_pk_to_f32<true>(w_word);
    float d = a_lo[0] * w_lo[0];
    d = __builtin_fmaf(a_lo[1], w_lo[1], d);
    d = __builtin_fmaf(a_hi[0], w_hi[0], d);
    d = __builtin_fmaf(a_hi[1], w_hi[1], d);
    return d;
}

__device__ __forceinline__ float dot8_fp8_predec(
    std::uint32_t a_lo_w, std::uint32_t a_hi_w, f2v wl0, f2v wl1, f2v wh0, f2v wh1) {
    const f2v al0 = e4m3_pk_to_f32<false>(a_lo_w);
    const f2v al1 = e4m3_pk_to_f32<true>(a_lo_w);
    const f2v ah0 = e4m3_pk_to_f32<false>(a_hi_w);
    const f2v ah1 = e4m3_pk_to_f32<true>(a_hi_w);
    float d = al0[0] * wl0[0];
    d = __builtin_fmaf(al0[1], wl0[1], d);
    d = __builtin_fmaf(al1[0], wl1[0], d);
    d = __builtin_fmaf(al1[1], wl1[1], d);
    d = __builtin_fmaf(ah0[0], wh0[0], d);
    d = __builtin_fmaf(ah0[1], wh0[1], d);
    d = __builtin_fmaf(ah1[0], wh1[0], d);
    d = __builtin_fmaf(ah1[1], wh1[1], d);
    return d;
}

// Bit-exact fp8_e8m0(32) activation quantization matching OPS-CORE/OP-ROUNDING.
__device__ __forceinline__ std::uint8_t f32_to_e4m3_rne_satfinite(float q) {
    const std::uint32_t u = __float_as_uint(q);
    const std::uint8_t sign = static_cast<std::uint8_t>((u >> 24) & 0x80u);
    const std::uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x43E00000u) {
        return static_cast<std::uint8_t>(sign | 0x7Eu);
    }
    const std::uint32_t f32_exp = abs_u >> 23;
    if (f32_exp >= 121u) {
        const std::uint32_t f32_mant = abs_u & 0x007FFFFFu;
        const std::uint32_t m = f32_mant >> 20;
        const std::uint32_t rem = f32_mant & 0x000FFFFFu;
        std::uint32_t code = ((f32_exp - 120u) << 3) | m;
        if (rem > 0x00080000u || (rem == 0x00080000u && ((m & 1u) != 0u))) {
            ++code;
        }
        return static_cast<std::uint8_t>(sign | code);
    }
    if (f32_exp < 117u) {
        return sign;
    }
    const std::uint32_t sig = 0x00800000u | (abs_u & 0x007FFFFFu);
    const std::uint32_t shift = 141u - f32_exp;
    std::uint32_t q_sub = sig >> shift;
    const std::uint32_t half = 1u << (shift - 1u);
    const std::uint32_t rem = sig & ((1u << shift) - 1u);
    if (rem > half || (rem == half && ((q_sub & 1u) != 0u))) {
        ++q_sub;
    }
    return static_cast<std::uint8_t>(sign | q_sub);
}

__device__ __forceinline__ std::uint32_t clamp_live_rows(const std::int32_t* active_tokens, std::size_t max_rows) {
    if (active_tokens == nullptr) {
        return static_cast<std::uint32_t>(max_rows);
    }
    const std::int32_t v = *make_wave_uniform_const_ptr(active_tokens);
    if (v <= 0) {
        return 0u;
    }
    const std::size_t uv = static_cast<std::size_t>(v);
    return static_cast<std::uint32_t>(uv < max_rows ? uv : max_rows);
}

__device__ __forceinline__ void quantize_and_store_fp8_e8m0_32_wave(
    float val,
    bool active,
    std::uint32_t lane,
    std::size_t blk,
    std::size_t elem_idx,
    std::uint8_t* out_fp8,
    std::uint8_t* out_scales) {
    constexpr float kInv448 = static_cast<float>(1.0 / 448.0);
    const float amax = wave32_max(fabsf(val));
    const float p = fmaxf(amax, 1e-4f) * kInv448;
    const std::uint32_t pu = __float_as_uint(p);
    const std::uint32_t biased_k = ((pu >> 23) & 0xFFu) + (((pu & 0x007FFFFFu) != 0u) ? 1u : 0u);
    const float inv_s = __uint_as_float((254u - biased_k) << 23);
    const std::uint32_t code = f32_to_e4m3_rne_satfinite(val * inv_s);

    const std::uint32_t c01 = code | (xor_lane_u32<1>(code) << 8);
    const std::uint32_t c0123 = c01 | (xor_lane_u32<2>(c01) << 16);
    if (active) {
        if ((lane & 3u) == 0u) {
            *as_global_mut<std::uint32_t>(out_fp8 + elem_idx) = c0123;
        }
        if (lane == 0u) {
            *as_global_mut<std::uint8_t>(out_scales + blk) = static_cast<std::uint8_t>(biased_k);
        }
    }
}

inline constexpr std::uint32_t kQuantBlockThreads = 256u;  // 8 waves = 8 x 32-elem blocks

__global__ __launch_bounds__(kQuantBlockThreads) R4D_WAVES(8) void quantize_bf16_to_fp8_e8m0_32_kernel(
    const std::uint16_t* __restrict__ x,
    std::uint8_t* __restrict__ out_fp8,
    std::uint8_t* __restrict__ out_scales,
    std::size_t max_rows,
    std::size_t cols,
    const std::int32_t* __restrict__ active_tokens) {
    constexpr std::size_t kBlocksPerCta = kQuantBlockThreads / 32u;
    const std::uint32_t live_rows = clamp_live_rows(active_tokens, max_rows);
    const std::size_t k_blocks = cols >> 5;
    const std::size_t total_blocks = static_cast<std::size_t>(live_rows) * k_blocks;
    const std::uint32_t local_blk = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * kBlocksPerCta;

    for (std::size_t cta_blk = static_cast<std::size_t>(blockIdx.x) * kBlocksPerCta; cta_blk < total_blocks;
         cta_blk += stride) {
        const std::size_t blk = cta_blk + local_blk;
        const bool active = blk < total_blocks;
        const std::size_t elem_idx = (blk << 5) + lane;
        const float val =
            active ? __uint_as_float(static_cast<std::uint32_t>(*as_global<std::uint16_t>(x + elem_idx)) << 16) : 0.0f;
        quantize_and_store_fp8_e8m0_32_wave(val, active, lane, blk, elem_idx, out_fp8, out_scales);
    }
}

template <bool ActScaleF32>
__device__ __forceinline__ float load_act_scale(const void* a_scales, std::size_t idx) {
    if constexpr (ActScaleF32) {
        return *as_global<float>(static_cast<const float*>(a_scales) + idx);
    } else {
        return ue8m0_u32_to_f32(
            static_cast<std::uint32_t>(*as_global<std::uint8_t>(static_cast<const std::uint8_t*>(a_scales) + idx)));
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

// Single-row (MT == 1) wave32 decode GEMV inner loop; __builtin_nontemporal_load gated strictly here.
template <bool ActScaleF32, bool ActBlock128>
__device__ __forceinline__ float decode_wave_m1_range(
    const std::uint8_t* a_row,
    const void* a_scales_row,
    const std::uint8_t* w_row,
    std::size_t kb_begin,
    std::size_t kb_end,
    std::uint32_t g_in_wave,
    std::uint32_t sub,
    bool aligned4) {
    float acc = 0.0f;
    for (std::size_t kb = kb_begin + g_in_wave; kb < kb_end; kb += 8u) {
        std::uint32_t e = 0u;
        std::uint32_t q_word = 0u;
        load_mxfp4_block_sub4<true>(w_row + kb * kMoeMxfp4BlockBytes, sub, e, q_word);
        const std::uint32_t w_lo = unpack_mxfp4_lo_to_fp8(q_word);
        const std::uint32_t w_hi = unpack_mxfp4_hi_to_fp8(q_word);

        const std::size_t k_off_lo = (kb << 5) + (sub << 2);
        const std::uint32_t a_lo = load_u32_bytes(a_row + k_off_lo, aligned4);
        const std::uint32_t a_hi = load_u32_bytes(a_row + k_off_lo + 16u, aligned4);

        const float d = dot4_fp8(a_lo, w_lo) + dot4_fp8(a_hi, w_hi);
        const float ws = ue8m0_u32_to_f32(e);
        const std::size_t sb = ActBlock128 ? (kb >> 2) : kb;
        const float as = load_act_scale<ActScaleF32>(a_scales_row, sb);
        acc = __builtin_fmaf(d, as * ws, acc);
    }
    return wave32_sum(acc);
}

// Small-M (2 <= M <= 16) 4-row-blocked wave32 GEMV inner loop (regular cached loads, never NT).
template <bool OutBf16, bool ActScaleF32, bool ActBlock128>
__device__ __forceinline__ void decode_wave_small_m(
    const std::uint8_t* a_base,
    const void* a_scales_base,
    const std::uint8_t* w_row,
    void* out,
    std::size_t row_offset,
    std::size_t m,
    std::size_t n,
    std::size_t col,
    std::size_t k,
    std::size_t k_blocks,
    std::size_t s_blocks,
    std::uint32_t lane,
    std::uint32_t g_in_wave,
    std::uint32_t sub,
    bool aligned4) {
    for (std::size_t m0 = 0u; m0 < m; m0 += 4u) {
        const std::size_t rows = (m - m0 < 4u) ? (m - m0) : 4u;
        const std::uint8_t* a_ptrs[4] = {
            a_base + m0 * k,
            (rows > 1u) ? (a_base + (m0 + 1u) * k) : (a_base + m0 * k),
            (rows > 2u) ? (a_base + (m0 + 2u) * k) : (a_base + m0 * k),
            (rows > 3u) ? (a_base + (m0 + 3u) * k) : (a_base + m0 * k),
        };
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (std::size_t kb = g_in_wave; kb < k_blocks; kb += 8u) {
            std::uint32_t e = 0u;
            std::uint32_t q_word = 0u;
            load_mxfp4_block_sub4<false>(w_row + kb * kMoeMxfp4BlockBytes, sub, e, q_word);
            const std::uint32_t w_lo = unpack_mxfp4_lo_to_fp8(q_word);
            const std::uint32_t w_hi = unpack_mxfp4_hi_to_fp8(q_word);
            const f2v wl0 = e4m3_pk_to_f32<false>(w_lo);
            const f2v wl1 = e4m3_pk_to_f32<true>(w_lo);
            const f2v wh0 = e4m3_pk_to_f32<false>(w_hi);
            const f2v wh1 = e4m3_pk_to_f32<true>(w_hi);
            const float ws = ue8m0_u32_to_f32(e);
            const std::size_t k_off_lo = (kb << 5) + (sub << 2);
            const std::size_t sb = ActBlock128 ? (kb >> 2) : kb;

#pragma unroll
            for (std::size_t r = 0u; r < 4u; ++r) {
                if (r == 0u || r < rows) {
                    const float d = dot8_fp8_predec(
                        load_u32_bytes(a_ptrs[r] + k_off_lo, aligned4),
                        load_u32_bytes(a_ptrs[r] + k_off_lo + 16u, aligned4),
                        wl0,
                        wl1,
                        wh0,
                        wh1);
                    const float as = load_act_scale<ActScaleF32>(a_scales_base, (m0 + r) * s_blocks + sb);
                    acc[r] = __builtin_fmaf(d, as * ws, acc[r]);
                }
            }
        }

#pragma unroll
        for (std::size_t r = 0u; r < 4u; ++r) {
            if (r == 0u || r < rows) {
                const float s = wave32_sum(acc[r]);
                if (lane == 0u) {
                    store_scalar_out<OutBf16>(out, (row_offset + m0 + r) * n + col, s);
                }
            }
        }
    }
}

// Direct-global / split-K decode and small-M (M <= 16) MXFP4 GEMV:
// 4 waves/CTA (4 cols/CTA <= 16), 4 lanes/block (8 blocks = 256 K-elems/iter),
// __builtin_nontemporal_load gated strictly to IsM1 (MT == 1).
template <bool OutBf16, bool IsM1, bool UseSplitK, bool ActScaleF32, bool ActBlock128>
__global__ __launch_bounds__(kMoeMxfp4DecodeThreads) R4D_WAVES(4) void mxfp4_gemm_decode_kernel(
    const std::uint8_t* __restrict__ a,
    const void* __restrict__ a_scales,
    const std::uint8_t* __restrict__ w,
    void* __restrict__ out,
    float* __restrict__ split_k_buf,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    std::uint32_t split_k) {
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const std::size_t col =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kMoeMxfp4DecodeColsPerCta) + wave;
    if (col >= n) {
        return;
    }

    const std::size_t k_blocks = k >> 5;
    const std::size_t s_blocks = ActBlock128 ? (k >> 7) : k_blocks;
    const std::uint32_t g_in_wave = lane >> 2;  // 0..7
    const std::uint32_t sub = lane & 3u;        // 0..3
    const bool aligned4 = (reinterpret_cast<std::uintptr_t>(a) & 3u) == 0u;
    const std::uint8_t* w_row = w + col * k_blocks * kMoeMxfp4BlockBytes;

    if constexpr (IsM1) {
        std::size_t kb_begin = 0u;
        std::size_t kb_end = k_blocks;
        if constexpr (UseSplitK) {
            const std::size_t sk = static_cast<std::size_t>(blockIdx.y);
            kb_begin = (k_blocks * sk) / split_k;
            kb_end = (k_blocks * (sk + 1u)) / split_k;
        }
        const float sum = decode_wave_m1_range<ActScaleF32, ActBlock128>(
            a, a_scales, w_row, kb_begin, kb_end, g_in_wave, sub, aligned4);
        if (lane == 0u) {
            if constexpr (UseSplitK) {
                *as_global_mut<float>(split_k_buf + static_cast<std::size_t>(blockIdx.y) * n + col) = sum;
            } else {
                store_scalar_out<OutBf16>(out, col, sum);
            }
        }
    } else {
        decode_wave_small_m<OutBf16, ActScaleF32, ActBlock128>(
            a, a_scales, w_row, out, 0u, m, n, col, k, k_blocks, s_blocks, lane, g_in_wave, sub, aligned4);
    }
}

template <bool OutBf16>
__global__ __launch_bounds__(256) R4D_WAVES(8) void mxfp4_gemm_splitk_reduce_kernel(
    const float* __restrict__ split_k_buf, void* __restrict__ out, std::size_t n, std::uint32_t split_k) {
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (col >= n) {
        return;
    }
    float acc = 0.0f;
    for (std::uint32_t sk = 0u; sk < split_k; ++sk) {
        acc += *as_global<float>(split_k_buf + static_cast<std::size_t>(sk) * n + col);
    }
    store_scalar_out<OutBf16>(out, col, acc);
}

template <bool OutBf16, bool IsM1, bool UseSplitK>
void launch_decode_scale_dispatch(
    const std::uint8_t* a,
    const void* a_scales,
    DataType a_scales_dtype,
    std::size_t act_block_size,
    const std::uint8_t* w,
    void* out,
    float* split_k_buf,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    std::uint32_t split_k,
    dim3 grid,
    dim3 block,
    hipStream_t stream) {
    const bool scale_f32 = (a_scales_dtype == DataType::F32);
    const bool blk128 = (act_block_size == 128u);
    if (!scale_f32 && !blk128) {
        mxfp4_gemm_decode_kernel<OutBf16, IsM1, UseSplitK, false, false>
            <<<grid, block, 0, stream>>>(a, a_scales, w, out, split_k_buf, m, n, k, split_k);
    } else if (!scale_f32 && blk128) {
        mxfp4_gemm_decode_kernel<OutBf16, IsM1, UseSplitK, false, true>
            <<<grid, block, 0, stream>>>(a, a_scales, w, out, split_k_buf, m, n, k, split_k);
    } else if (scale_f32 && !blk128) {
        mxfp4_gemm_decode_kernel<OutBf16, IsM1, UseSplitK, true, false>
            <<<grid, block, 0, stream>>>(a, a_scales, w, out, split_k_buf, m, n, k, split_k);
    } else {
        mxfp4_gemm_decode_kernel<OutBf16, IsM1, UseSplitK, true, true>
            <<<grid, block, 0, stream>>>(a, a_scales, w, out, split_k_buf, m, n, k, split_k);
    }
}

template <bool OutBf16>
void launch_decode_out_dispatch(
    const std::uint8_t* a,
    const void* a_scales,
    DataType a_scales_dtype,
    std::size_t act_block_size,
    const std::uint8_t* w,
    void* out,
    float* split_k_buf,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    std::uint32_t split_k,
    hipStream_t stream) {
    const MoeMxfp4LaunchConfig cfg = compute_decode_launch_config(m, n, split_k);
    if (cfg.grid_x == 0u || cfg.block_x == 0u) {
        return;
    }
    const dim3 grid(cfg.grid_x, cfg.grid_y, cfg.grid_z);
    const dim3 block(cfg.block_x);

    if (m == 1u) {
        if (split_k > 1u) {
            launch_decode_scale_dispatch<OutBf16, true, true>(
                a,
                a_scales,
                a_scales_dtype,
                act_block_size,
                w,
                out,
                split_k_buf,
                m,
                n,
                k,
                split_k,
                grid,
                block,
                stream);
            const dim3 rgrid(static_cast<std::uint32_t>((n + 255u) / 256u));
            mxfp4_gemm_splitk_reduce_kernel<OutBf16><<<rgrid, dim3(256u), 0, stream>>>(split_k_buf, out, n, split_k);
        } else {
            launch_decode_scale_dispatch<OutBf16, true, false>(
                a, a_scales, a_scales_dtype, act_block_size, w, out, split_k_buf, m, n, k, 1u, grid, block, stream);
        }
    } else {
        launch_decode_scale_dispatch<OutBf16, false, false>(
            a, a_scales, a_scales_dtype, act_block_size, w, out, split_k_buf, m, n, k, 1u, grid, block, stream);
    }
}

// Prefill MXFP4 -> F8_E4M3 WMMA kernel (128x128x64, 8 waves, 25,088 B <= 32 KiB LDS, 2 CTAs/CU).
template <bool OutBf16, bool ActScaleF32, bool ActBlock128>
__global__ R4D_WAVES(4) __attribute__((amdgpu_flat_work_group_size(256, 256))) void mxfp4_wmma_128x128_bk64_kernel(
    const std::uint8_t* __restrict__ a,
    const void* __restrict__ a_scales,
    const std::uint8_t* __restrict__ w,
    void* __restrict__ out,
    std::size_t m,
    std::size_t n,
    std::size_t k) {
    __shared__ __attribute__((aligned(16))) std::uint8_t s_a[2][128][64];
    __shared__ __attribute__((aligned(16))) std::uint8_t s_w_qs[2][128][32];
    __shared__ __attribute__((aligned(16))) std::uint8_t s_w_sc[2][2][128];
    static_assert(
        sizeof(s_a) + sizeof(s_w_qs) + sizeof(s_w_sc) == 25088u &&
            sizeof(s_a) + sizeof(s_w_qs) + sizeof(s_w_sc) <= 32768u,
        "MXFP4 WMMA LDS must stay <= 32 KiB (2 CTAs/CU)");

    // L2 CTA band swizzle (kW12Band = 4).
    const std::uint32_t cols = gridDim.x;
    const std::uint32_t rows = gridDim.y;
    std::uint32_t bx = blockIdx.x;
    std::uint32_t by = blockIdx.y;
    if (rows > kMoeMxfp4WmmaBand) {
        const std::uint32_t b = blockIdx.y * cols + blockIdx.x;
        const std::uint32_t per = kMoeMxfp4WmmaBand * cols;
        const std::uint32_t first = (b / per) * kMoeMxfp4WmmaBand;
        const std::uint32_t in_band = b % per;
        const std::uint32_t height = (rows - first < kMoeMxfp4WmmaBand) ? (rows - first) : kMoeMxfp4WmmaBand;
        by = first + (in_band % height);
        bx = in_band / height;
    }

    const std::size_t m0 = static_cast<std::size_t>(by) * kMoeMxfp4WmmaBm;
    const std::size_t n0 = static_cast<std::size_t>(bx) * kMoeMxfp4WmmaBn;
    if (m0 >= m || n0 >= n) {
        return;
    }

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const std::uint32_t wn = wave & 3u;  // 4 N-waves x 32 cols = 128 cols
    const std::uint32_t wm = wave >> 2;  // 2 M-waves x 64 rows = 128 rows

    // A staging: 4 threads per 64-byte row, 2 rows per thread.
    const std::uint32_t r0 = tid >> 2;   // 0..63
    const std::uint32_t r1 = r0 + 64u;   // 64..127
    const std::uint32_t c16 = tid & 3u;  // 0..3
    const std::uint32_t c_byte = c16 * 16u;
    const std::uint32_t c16_swz_byte = (c16 ^ ((r0 >> 2) & 3u)) * 16u;
    const bool swap_halves = ((r0 >> 1) & 1u) != 0u;

    const std::size_t gm0 = (m0 + r0 < m) ? (m0 + r0) : (m - 1u);
    const std::size_t gm1 = (m0 + r1 < m) ? (m0 + r1) : (m - 1u);
    const std::uint8_t* pa0 = a + gm0 * k + c_byte;
    const std::uint8_t* pa1 = a + gm1 * k + c_byte;

    // W staging: 128 rows x 2 MXFP4 blocks = 256 threads (1 block/thread).
    const std::size_t k_blocks = k >> 5;
    const std::size_t s_blocks = ActBlock128 ? (k >> 7) : k_blocks;
    const std::uint32_t w_r = tid >> 1;   // 0..127
    const std::uint32_t w_kg = tid & 1u;  // 0..1
    const std::size_t gn = (n0 + w_r < n) ? (n0 + w_r) : (n - 1u);
    const std::uint8_t* pw_row = w + gn * k_blocks * kMoeMxfp4BlockBytes;
    const std::uint32_t w_swz0 = ((w_kg * 2u) ^ ((w_r >> 2) & 3u)) * 8u;
    const std::uint32_t w_swz1 = ((w_kg * 2u + 1u) ^ ((w_r >> 2) & 3u)) * 8u;

    const std::uint32_t c_lane = lane & 15u;
    const std::uint32_t n_lds0 = wn * 32u;
    const std::uint32_t n_lds1 = n_lds0 + 16u;
    const std::uint32_t m_lds0 = wm * 64u;

    const std::size_t ar0_idx = (m0 + m_lds0 + 0u + c_lane < m) ? (m0 + m_lds0 + 0u + c_lane) : (m - 1u);
    const std::size_t ar1_idx = (m0 + m_lds0 + 16u + c_lane < m) ? (m0 + m_lds0 + 16u + c_lane) : (m - 1u);
    const std::size_t ar2_idx = (m0 + m_lds0 + 32u + c_lane < m) ? (m0 + m_lds0 + 32u + c_lane) : (m - 1u);
    const std::size_t ar3_idx = (m0 + m_lds0 + 48u + c_lane < m) ? (m0 + m_lds0 + 48u + c_lane) : (m - 1u);

    f8v acc00 = f8v_zero(), acc01 = f8v_zero();
    f8v acc10 = f8v_zero(), acc11 = f8v_zero();
    f8v acc20 = f8v_zero(), acc21 = f8v_zero();
    f8v acc30 = f8v_zero(), acc31 = f8v_zero();

    const u32x4 zero4 = {0u, 0u, 0u, 0u};
    const bool aligned16 = (reinterpret_cast<std::uintptr_t>(a) & 15u) == 0u;

    // Prologue: load k0 = 0 into buffer 0.
    u32x4 ra0 = (c_byte < k) ? load_16b_fp8(pa0, aligned16) : zero4;
    u32x4 ra1 = (c_byte < k) ? load_16b_fp8(pa1, aligned16) : zero4;
    std::uint8_t we = 127u;
    u32x4 wqs = zero4;
    if (w_kg < k_blocks) {
        load_mxfp4_block_scalar(pw_row + static_cast<std::size_t>(w_kg) * kMoeMxfp4BlockBytes, we, wqs);
    }

    store_swz_a_16b(s_a[0], r0, c16_swz_byte, swap_halves, ra0);
    store_swz_a_16b(s_a[0], r1, c16_swz_byte, swap_halves, ra1);
    s_w_sc[0][w_kg][w_r] = we;
    *reinterpret_cast<u32x2*>(&s_w_qs[0][w_r][w_swz0]) = u32x2{wqs[0], wqs[1]};
    *reinterpret_cast<u32x2*>(&s_w_qs[0][w_r][w_swz1]) = u32x2{wqs[2], wqs[3]};
    lds_barrier();

    std::uint32_t buf = 0u;
    for (std::size_t k0 = 0u; k0 < k; k0 += 64u) {
        const std::size_t kn = k0 + 64u;
        const bool has_next = kn < k;
        if (has_next) {
            const bool k_live = (kn + c_byte) < k;
            ra0 = k_live ? load_16b_fp8(pa0 + kn, aligned16) : zero4;
            ra1 = k_live ? load_16b_fp8(pa1 + kn, aligned16) : zero4;
            const std::size_t kn_blk = (kn >> 5) + w_kg;
            if (kn_blk < k_blocks) {
                load_mxfp4_block_scalar(pw_row + kn_blk * kMoeMxfp4BlockBytes, we, wqs);
            } else {
                we = 127u;
                wqs = zero4;
            }
        }

        const std::size_t kg0 = k0 >> 5;
        {
            const std::size_t sb = ActBlock128 ? (kg0 >> 2) : kg0;
            const float as0 = load_act_scale<ActScaleF32>(a_scales, ar0_idx * s_blocks + sb);
            const float as1 = load_act_scale<ActScaleF32>(a_scales, ar1_idx * s_blocks + sb);
            const float as2 = load_act_scale<ActScaleF32>(a_scales, ar2_idx * s_blocks + sb);
            const float as3 = load_act_scale<ActScaleF32>(a_scales, ar3_idx * s_blocks + sb);
            mxfp4_wmma_ntile_4m_group32(
                s_a[buf],
                s_w_qs[buf],
                s_w_sc[buf],
                m_lds0,
                n_lds0,
                0u,
                lane,
                as0,
                as1,
                as2,
                as3,
                acc00,
                acc10,
                acc20,
                acc30);
            mxfp4_wmma_ntile_4m_group32(
                s_a[buf],
                s_w_qs[buf],
                s_w_sc[buf],
                m_lds0,
                n_lds1,
                0u,
                lane,
                as0,
                as1,
                as2,
                as3,
                acc01,
                acc11,
                acc21,
                acc31);
        }

        if (kg0 + 1u < k_blocks) {
            const std::size_t kg1 = kg0 + 1u;
            const std::size_t sb = ActBlock128 ? (kg1 >> 2) : kg1;
            const float as0 = load_act_scale<ActScaleF32>(a_scales, ar0_idx * s_blocks + sb);
            const float as1 = load_act_scale<ActScaleF32>(a_scales, ar1_idx * s_blocks + sb);
            const float as2 = load_act_scale<ActScaleF32>(a_scales, ar2_idx * s_blocks + sb);
            const float as3 = load_act_scale<ActScaleF32>(a_scales, ar3_idx * s_blocks + sb);
            mxfp4_wmma_ntile_4m_group32(
                s_a[buf],
                s_w_qs[buf],
                s_w_sc[buf],
                m_lds0,
                n_lds0,
                1u,
                lane,
                as0,
                as1,
                as2,
                as3,
                acc00,
                acc10,
                acc20,
                acc30);
            mxfp4_wmma_ntile_4m_group32(
                s_a[buf],
                s_w_qs[buf],
                s_w_sc[buf],
                m_lds0,
                n_lds1,
                1u,
                lane,
                as0,
                as1,
                as2,
                as3,
                acc01,
                acc11,
                acc21,
                acc31);
        }

        if (has_next) {
            buf ^= 1u;
            store_swz_a_16b(s_a[buf], r0, c16_swz_byte, swap_halves, ra0);
            store_swz_a_16b(s_a[buf], r1, c16_swz_byte, swap_halves, ra1);
            s_w_sc[buf][w_kg][w_r] = we;
            *reinterpret_cast<u32x2*>(&s_w_qs[buf][w_r][w_swz0]) = u32x2{wqs[0], wqs[1]};
            *reinterpret_cast<u32x2*>(&s_w_qs[buf][w_r][w_swz1]) = u32x2{wqs[2], wqs[3]};
            lds_barrier();
        }
    }

    const std::uint32_t n_half = (lane >> 4) * 8u;
    const std::size_t col0 = n0 + wn * 32u + n_half;
    const std::size_t col1 = col0 + 16u;
    store_wmma_tile8<OutBf16>(out, m, n, m0 + m_lds0 + 0u + c_lane, col0, acc00);
    store_wmma_tile8<OutBf16>(out, m, n, m0 + m_lds0 + 0u + c_lane, col1, acc01);
    store_wmma_tile8<OutBf16>(out, m, n, m0 + m_lds0 + 16u + c_lane, col0, acc10);
    store_wmma_tile8<OutBf16>(out, m, n, m0 + m_lds0 + 16u + c_lane, col1, acc11);
    store_wmma_tile8<OutBf16>(out, m, n, m0 + m_lds0 + 32u + c_lane, col0, acc20);
    store_wmma_tile8<OutBf16>(out, m, n, m0 + m_lds0 + 32u + c_lane, col1, acc21);
    store_wmma_tile8<OutBf16>(out, m, n, m0 + m_lds0 + 48u + c_lane, col0, acc30);
    store_wmma_tile8<OutBf16>(out, m, n, m0 + m_lds0 + 48u + c_lane, col1, acc31);
}

template <bool OutBf16>
void launch_wmma_out_dispatch(
    const std::uint8_t* a,
    const void* a_scales,
    DataType a_scales_dtype,
    std::size_t act_block_size,
    const std::uint8_t* w,
    void* out,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    hipStream_t stream) {
    const MoeMxfp4LaunchConfig cfg = compute_wmma_launch_config(m, n);
    if (cfg.grid_x == 0u || cfg.grid_y == 0u || cfg.block_x == 0u) {
        return;
    }
    const dim3 grid(cfg.grid_x, cfg.grid_y, cfg.grid_z);
    const dim3 block(cfg.block_x);
    const bool scale_f32 = (a_scales_dtype == DataType::F32);
    const bool blk128 = (act_block_size == 128u);
    if (!scale_f32 && !blk128) {
        mxfp4_wmma_128x128_bk64_kernel<OutBf16, false, false><<<grid, block, 0, stream>>>(a, a_scales, w, out, m, n, k);
    } else if (!scale_f32 && blk128) {
        mxfp4_wmma_128x128_bk64_kernel<OutBf16, false, true><<<grid, block, 0, stream>>>(a, a_scales, w, out, m, n, k);
    } else if (scale_f32 && !blk128) {
        mxfp4_wmma_128x128_bk64_kernel<OutBf16, true, false><<<grid, block, 0, stream>>>(a, a_scales, w, out, m, n, k);
    } else {
        mxfp4_wmma_128x128_bk64_kernel<OutBf16, true, true><<<grid, block, 0, stream>>>(a, a_scales, w, out, m, n, k);
    }
}

__device__ __forceinline__ void store_grouped_tile(
    GroupedTile* dst, std::uint32_t expert, std::uint32_t row_start, std::uint32_t row_count) {
    *as_global_mut<u32x4>(dst) = u32x4{expert, row_start, row_count, 0u};
}

__device__ __forceinline__ GroupedTile load_grouped_tile(const GroupedTile* src) {
    const u32x4 v = *make_wave_uniform_const_ptr(reinterpret_cast<const u32x4*>(src));
    return GroupedTile{v[0], v[1], v[2], v[3]};
}

__global__ __launch_bounds__(256) R4D_WAVES(4) void build_grouped_worklist_kernel(
    const std::int32_t* __restrict__ expert_offsets,
    std::size_t num_experts,
    std::size_t max_rows,
    std::uint32_t* __restrict__ tile_counts,
    GroupedTile* __restrict__ small_tiles,
    GroupedTile* __restrict__ wmma_tiles) {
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
        if (cnt <= kMoeMxfp4DecodeMaxM) {
            const std::uint32_t pos = atomicAdd(&s_small_cnt, 1u);
            store_grouped_tile(small_tiles + pos, static_cast<std::uint32_t>(e), start, cnt);
        } else {
            const std::uint32_t n_tiles = (cnt + kMoeMxfp4GroupedWmmaBm - 1u) / kMoeMxfp4GroupedWmmaBm;
            const std::uint32_t base = atomicAdd(&s_wmma_cnt, n_tiles);
            for (std::uint32_t t = 0u; t < n_tiles; ++t) {
                const std::uint32_t off = t * kMoeMxfp4GroupedWmmaBm;
                const std::uint32_t rem = cnt - off;
                const std::uint32_t t_cnt = (rem < kMoeMxfp4GroupedWmmaBm) ? rem : kMoeMxfp4GroupedWmmaBm;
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

template <bool OutBf16>
__global__ __launch_bounds__(kMoeMxfp4DecodeThreads) R4D_WAVES(4) void mxfp4_grouped_small_kernel(
    const std::uint8_t* __restrict__ a_sorted,
    const std::uint8_t* __restrict__ a_scales,
    const std::uint8_t* __restrict__ w_stacked,
    const std::uint32_t* __restrict__ tile_counts,
    const GroupedTile* __restrict__ small_tiles,
    void* __restrict__ out,
    std::size_t n,
    std::size_t k) {
    const std::uint32_t num_small = *make_wave_uniform_const_ptr(tile_counts + 0u);
    if (blockIdx.y >= num_small) {
        return;
    }

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const std::size_t col =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kMoeMxfp4DecodeColsPerCta) + wave;
    if (col >= n) {
        return;
    }

    const std::size_t k_blocks = k >> 5;
    const std::size_t expert_w_stride = n * k_blocks * kMoeMxfp4BlockBytes;
    const std::uint32_t g_in_wave = lane >> 2;
    const std::uint32_t sub = lane & 3u;

    for (std::uint32_t ti = blockIdx.y; ti < num_small; ti += gridDim.y) {
        const GroupedTile tile = load_grouped_tile(small_tiles + ti);
        const std::uint8_t* w_row =
            w_stacked + static_cast<std::size_t>(tile.expert) * expert_w_stride + col * k_blocks * kMoeMxfp4BlockBytes;
        const std::size_t r_start = static_cast<std::size_t>(tile.row_start);
        const std::size_t m = static_cast<std::size_t>(tile.row_count);
        const std::uint8_t* a_base = a_sorted + r_start * k;
        const std::uint8_t* as_base = a_scales + r_start * k_blocks;

        if (m == 1u) {
            const float sum =
                decode_wave_m1_range<false, false>(a_base, as_base, w_row, 0u, k_blocks, g_in_wave, sub, true);
            if (lane == 0u) {
                store_scalar_out<OutBf16>(out, r_start * n + col, sum);
            }
        } else {
            decode_wave_small_m<OutBf16, false, false>(
                a_base, as_base, w_row, out, r_start, m, n, col, k, k_blocks, k_blocks, lane, g_in_wave, sub, true);
        }
    }
}

// Grouped WMMA kernel (BM=64, BN=128, BK=64, 8 waves, 16,896 B <= 32 KiB LDS).
template <bool OutBf16>
__global__ R4D_WAVES(4)
    __attribute__((amdgpu_flat_work_group_size(256, 256))) void mxfp4_grouped_wmma_64x128_bk64_kernel(
        const std::uint8_t* __restrict__ a_sorted,
        const std::uint8_t* __restrict__ a_scales,
        const std::uint8_t* __restrict__ w_stacked,
        const std::uint32_t* __restrict__ tile_counts,
        const GroupedTile* __restrict__ wmma_tiles,
        void* __restrict__ out,
        std::size_t n,
        std::size_t k) {
    __shared__ __attribute__((aligned(16))) std::uint8_t s_a[2][64][64];
    __shared__ __attribute__((aligned(16))) std::uint8_t s_w_qs[2][128][32];
    __shared__ __attribute__((aligned(16))) std::uint8_t s_w_sc[2][2][128];
    static_assert(
        sizeof(s_a) + sizeof(s_w_qs) + sizeof(s_w_sc) == 16896u &&
            sizeof(s_a) + sizeof(s_w_qs) + sizeof(s_w_sc) <= 32768u,
        "Grouped MXFP4 WMMA LDS must stay at 16,896 B (<= 32 KiB)");

    const std::uint32_t num_wmma = *make_wave_uniform_const_ptr(tile_counts + 1u);
    if (blockIdx.y >= num_wmma) {
        return;
    }

    const std::size_t n0 = static_cast<std::size_t>(blockIdx.x) * kMoeMxfp4GroupedWmmaBn;
    if (n0 >= n) {
        return;
    }

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const std::uint32_t wn = wave & 3u;  // 4 N-waves x 32 cols = 128 cols
    const std::uint32_t wm = wave >> 2;  // 2 M-waves x 32 rows = 64 rows

    const std::uint32_t r0 = tid >> 2;   // 0..63
    const std::uint32_t c16 = tid & 3u;  // 0..3
    const std::uint32_t c_byte = c16 * 16u;
    const std::uint32_t c16_swz_byte = (c16 ^ ((r0 >> 2) & 3u)) * 16u;
    const bool swap_halves = ((r0 >> 1) & 1u) != 0u;

    const std::size_t k_blocks = k >> 5;
    const std::size_t expert_w_stride = n * k_blocks * kMoeMxfp4BlockBytes;
    const std::uint32_t w_r = tid >> 1;   // 0..127
    const std::uint32_t w_kg = tid & 1u;  // 0..1
    const std::size_t gn = (n0 + w_r < n) ? (n0 + w_r) : (n - 1u);
    const std::uint32_t w_swz0 = ((w_kg * 2u) ^ ((w_r >> 2) & 3u)) * 8u;
    const std::uint32_t w_swz1 = ((w_kg * 2u + 1u) ^ ((w_r >> 2) & 3u)) * 8u;

    const std::uint32_t c_lane = lane & 15u;
    const std::uint32_t n_lds0 = wn * 32u;
    const std::uint32_t n_lds1 = n_lds0 + 16u;
    const std::uint32_t m_lds0 = wm * 32u;
    const u32x4 zero4 = {0u, 0u, 0u, 0u};

    for (std::uint32_t ti = blockIdx.y; ti < num_wmma; ti += gridDim.y) {
        const GroupedTile tile = load_grouped_tile(wmma_tiles + ti);
        const std::size_t r_start = static_cast<std::size_t>(tile.row_start);
        const std::size_t m_cnt = static_cast<std::size_t>(tile.row_count);
        const std::uint8_t* a_tile = a_sorted + r_start * k;
        const std::uint8_t* as_tile = a_scales + r_start * k_blocks;
        const std::uint8_t* pw_row =
            w_stacked + static_cast<std::size_t>(tile.expert) * expert_w_stride + gn * k_blocks * kMoeMxfp4BlockBytes;

        const std::size_t gm0 = (r0 < m_cnt) ? r0 : (m_cnt - 1u);
        const std::uint8_t* pa0 = a_tile + gm0 * k + c_byte;
        const std::size_t ar0_idx = (m_lds0 + 0u + c_lane < m_cnt) ? (m_lds0 + 0u + c_lane) : (m_cnt - 1u);
        const std::size_t ar1_idx = (m_lds0 + 16u + c_lane < m_cnt) ? (m_lds0 + 16u + c_lane) : (m_cnt - 1u);

        f8v acc00 = f8v_zero(), acc01 = f8v_zero();
        f8v acc10 = f8v_zero(), acc11 = f8v_zero();

        u32x4 ra0 = (c_byte < k) ? *as_global<u32x4>(pa0) : zero4;
        std::uint8_t we = 127u;
        u32x4 wqs = zero4;
        if (w_kg < k_blocks) {
            load_mxfp4_block_scalar(pw_row + static_cast<std::size_t>(w_kg) * kMoeMxfp4BlockBytes, we, wqs);
        }

        store_swz_a_16b(s_a[0], r0, c16_swz_byte, swap_halves, ra0);
        s_w_sc[0][w_kg][w_r] = we;
        *reinterpret_cast<u32x2*>(&s_w_qs[0][w_r][w_swz0]) = u32x2{wqs[0], wqs[1]};
        *reinterpret_cast<u32x2*>(&s_w_qs[0][w_r][w_swz1]) = u32x2{wqs[2], wqs[3]};
        lds_barrier();

        std::uint32_t buf = 0u;
        for (std::size_t k0 = 0u; k0 < k; k0 += 64u) {
            const std::size_t kn = k0 + 64u;
            const bool has_next = kn < k;
            if (has_next) {
                ra0 = ((kn + c_byte) < k) ? *as_global<u32x4>(pa0 + kn) : zero4;
                const std::size_t kn_blk = (kn >> 5) + w_kg;
                if (kn_blk < k_blocks) {
                    load_mxfp4_block_scalar(pw_row + kn_blk * kMoeMxfp4BlockBytes, we, wqs);
                } else {
                    we = 127u;
                    wqs = zero4;
                }
            }

            const std::size_t kg0 = k0 >> 5;
            {
                const float as0 = ue8m0_u32_to_f32(
                    static_cast<std::uint32_t>(*as_global<std::uint8_t>(as_tile + ar0_idx * k_blocks + kg0)));
                const float as1 = ue8m0_u32_to_f32(
                    static_cast<std::uint32_t>(*as_global<std::uint8_t>(as_tile + ar1_idx * k_blocks + kg0)));
                mxfp4_wmma_ntile_2m_group32(
                    s_a[buf], s_w_qs[buf], s_w_sc[buf], m_lds0, n_lds0, 0u, lane, as0, as1, acc00, acc10);
                mxfp4_wmma_ntile_2m_group32(
                    s_a[buf], s_w_qs[buf], s_w_sc[buf], m_lds0, n_lds1, 0u, lane, as0, as1, acc01, acc11);
            }

            if (kg0 + 1u < k_blocks) {
                const std::size_t kg1 = kg0 + 1u;
                const float as0 = ue8m0_u32_to_f32(
                    static_cast<std::uint32_t>(*as_global<std::uint8_t>(as_tile + ar0_idx * k_blocks + kg1)));
                const float as1 = ue8m0_u32_to_f32(
                    static_cast<std::uint32_t>(*as_global<std::uint8_t>(as_tile + ar1_idx * k_blocks + kg1)));
                mxfp4_wmma_ntile_2m_group32(
                    s_a[buf], s_w_qs[buf], s_w_sc[buf], m_lds0, n_lds0, 1u, lane, as0, as1, acc00, acc10);
                mxfp4_wmma_ntile_2m_group32(
                    s_a[buf], s_w_qs[buf], s_w_sc[buf], m_lds0, n_lds1, 1u, lane, as0, as1, acc01, acc11);
            }

            if (has_next) {
                buf ^= 1u;
                store_swz_a_16b(s_a[buf], r0, c16_swz_byte, swap_halves, ra0);
                s_w_sc[buf][w_kg][w_r] = we;
                *reinterpret_cast<u32x2*>(&s_w_qs[buf][w_r][w_swz0]) = u32x2{wqs[0], wqs[1]};
                *reinterpret_cast<u32x2*>(&s_w_qs[buf][w_r][w_swz1]) = u32x2{wqs[2], wqs[3]};
                lds_barrier();
            }
        }

        const std::uint32_t n_half = (lane >> 4) * 8u;
        const std::size_t col0 = n0 + wn * 32u + n_half;
        const std::size_t col1 = col0 + 16u;
        void* out_tile = OutBf16 ? static_cast<void*>(static_cast<std::uint16_t*>(out) + r_start * n)
                                 : static_cast<void*>(static_cast<float*>(out) + r_start * n);
        store_wmma_tile8<OutBf16>(out_tile, m_cnt, n, m_lds0 + 0u + c_lane, col0, acc00);
        store_wmma_tile8<OutBf16>(out_tile, m_cnt, n, m_lds0 + 0u + c_lane, col1, acc01);
        store_wmma_tile8<OutBf16>(out_tile, m_cnt, n, m_lds0 + 16u + c_lane, col0, acc10);
        store_wmma_tile8<OutBf16>(out_tile, m_cnt, n, m_lds0 + 16u + c_lane, col1, acc11);

        if (ti + gridDim.y < num_wmma) {
            lds_barrier();
        }
    }
}

template <bool OutBf16>
void launch_grouped_gemm_typed(
    const std::uint8_t* a_sorted_fp8,
    const std::uint8_t* a_sorted_scales,
    const std::uint8_t* w_stacked_mxfp4,
    const std::uint32_t* tile_counts,
    const GroupedTile* small_tiles,
    const GroupedTile* wmma_tiles,
    std::size_t max_small_tiles,
    std::size_t max_wmma_tiles,
    void* out,
    std::size_t n,
    std::size_t k,
    hipStream_t stream) {
    if (n == 0u || k == 0u) {
        return;
    }
    if (max_small_tiles > 0u) {
        const std::uint32_t gx =
            static_cast<std::uint32_t>((n + kMoeMxfp4DecodeColsPerCta - 1u) / kMoeMxfp4DecodeColsPerCta);
        const std::uint32_t gy =
            static_cast<std::uint32_t>(max_small_tiles < kMoeMxfp4MaxGridYz ? max_small_tiles : kMoeMxfp4MaxGridYz);
        mxfp4_grouped_small_kernel<OutBf16><<<dim3(gx, gy, 1u), dim3(kMoeMxfp4DecodeThreads), 0, stream>>>(
            a_sorted_fp8, a_sorted_scales, w_stacked_mxfp4, tile_counts, small_tiles, out, n, k);
    }
    if (max_wmma_tiles > 0u) {
        const std::uint32_t gx = static_cast<std::uint32_t>((n + kMoeMxfp4GroupedWmmaBn - 1u) / kMoeMxfp4GroupedWmmaBn);
        const std::uint32_t gy =
            static_cast<std::uint32_t>(max_wmma_tiles < kMoeMxfp4MaxGridYz ? max_wmma_tiles : kMoeMxfp4MaxGridYz);
        mxfp4_grouped_wmma_64x128_bk64_kernel<OutBf16>
            <<<dim3(gx, gy, 1u), dim3(kMoeMxfp4GroupedWmmaThreads), 0, stream>>>(
                a_sorted_fp8, a_sorted_scales, w_stacked_mxfp4, tile_counts, wmma_tiles, out, n, k);
    }
}

// In-place 256-thread Blelloch exclusive scan in LDS; returns total sum on tid == 0 (0 on other threads).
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

// 1-CTA LDS counting sort for E <= 1024 and S <= 4096 (9,220 B <= 32 KiB LDS).
__global__ __launch_bounds__(256) R4D_WAVES(4) void moe_counting_sort_lds_kernel(
    const std::int32_t* __restrict__ expert_ids,
    const std::int32_t* __restrict__ active_tokens,
    std::size_t max_tokens,
    std::size_t top_k,
    std::size_t num_experts,
    std::int32_t* __restrict__ expert_offsets,
    std::uint32_t* __restrict__ sorted_tok_slot,
    std::int32_t* __restrict__ tok_sorted_pos) {
    __shared__ std::uint32_t s_counts[kMoeMxfp4LdsSortMaxExperts];
    __shared__ std::uint32_t s_cursors[kMoeMxfp4LdsSortMaxExperts];
    __shared__ std::uint32_t s_blk[256];
    static_assert(
        sizeof(s_counts) + sizeof(s_cursors) + sizeof(s_blk) <= 32768u, "LDS counting sort must fit within 32 KiB");

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t live_m = clamp_live_rows(active_tokens, max_tokens);
    const std::size_t live_picks = static_cast<std::size_t>(live_m) * top_k;

    for (std::uint32_t e = tid; e < kMoeMxfp4LdsSortMaxExperts; e += 256u) {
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

    // 256-thread exclusive prefix sum over 1024 bins (4 bins/thread + Blelloch over 256 sums).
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

__global__ __launch_bounds__(256) R4D_WAVES(4) void moe_count_global_kernel(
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

__global__ __launch_bounds__(256) R4D_WAVES(4) void moe_prefix_sum_global_kernel(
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

__global__ __launch_bounds__(256) R4D_WAVES(4) void moe_scatter_global_kernel(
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

__global__ __launch_bounds__(256) R4D_WAVES(8) void moe_gather_fp8_kernel(
    const std::uint8_t* __restrict__ x_fp8,
    const std::uint8_t* __restrict__ x_scales,
    const std::uint32_t* __restrict__ sorted_tok_slot,
    const std::int32_t* __restrict__ expert_offsets,
    std::size_t num_experts,
    std::size_t top_k,
    std::size_t dim,
    std::uint8_t* __restrict__ x_sorted_fp8,
    std::uint8_t* __restrict__ x_sorted_scales) {
    const std::int32_t raw_total = *make_wave_uniform_const_ptr(expert_offsets + num_experts);
    const std::size_t total_picks = (raw_total > 0) ? static_cast<std::size_t>(raw_total) : 0u;
    const std::size_t dim16 = dim >> 4;
    const std::size_t k_blocks = dim >> 5;

    for (std::size_t p = blockIdx.x; p < total_picks; p += gridDim.x) {
        const std::uint32_t flat = *make_wave_uniform_const_ptr(sorted_tok_slot + p);
        const std::size_t tok = static_cast<std::size_t>(flat) / top_k;
        const auto* src16 = reinterpret_cast<const u32x4*>(x_fp8 + tok * dim);
        auto* dst16 = reinterpret_cast<u32x4*>(x_sorted_fp8 + p * dim);
        for (std::size_t i = threadIdx.x; i < dim16; i += blockDim.x) {
            *as_global_mut<u32x4>(dst16 + i) = *as_global<u32x4>(src16 + i);
        }
        const std::uint8_t* src_s = x_scales + tok * k_blocks;
        std::uint8_t* dst_s = x_sorted_scales + p * k_blocks;
        for (std::size_t i = threadIdx.x; i < k_blocks; i += blockDim.x) {
            *as_global_mut<std::uint8_t>(dst_s + i) = *as_global<std::uint8_t>(src_s + i);
        }
    }
}

template <bool RwBf16>
__global__ __launch_bounds__(kQuantBlockThreads) R4D_WAVES(8) void moe_swiglu_quant_fp8_kernel(
    const float* __restrict__ gate_f32,
    const float* __restrict__ up_f32,
    const void* __restrict__ router_weights,
    const std::uint32_t* __restrict__ sorted_tok_slot,
    const std::int32_t* __restrict__ expert_offsets,
    std::size_t num_experts,
    std::size_t inter_dim,
    float swiglu_limit,
    std::uint8_t* __restrict__ h_fp8,
    std::uint8_t* __restrict__ h_scales) {
    constexpr std::size_t kBlocksPerCta = kQuantBlockThreads / 32u;
    const std::int32_t raw_total = *make_wave_uniform_const_ptr(expert_offsets + num_experts);
    const std::size_t total_picks = (raw_total > 0) ? static_cast<std::size_t>(raw_total) : 0u;
    const std::size_t k_blocks = inter_dim >> 5;
    const std::size_t total_blocks = total_picks * k_blocks;

    const std::uint32_t local_blk = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * kBlocksPerCta;

    for (std::size_t cta_blk = static_cast<std::size_t>(blockIdx.x) * kBlocksPerCta; cta_blk < total_blocks;
         cta_blk += stride) {
        const std::size_t blk = cta_blk + local_blk;
        const bool active = blk < total_blocks;
        float h = 0.0f;
        const std::size_t elem_idx = (blk << 5) + lane;
        if (active) {
            const std::size_t p = blk / k_blocks;
            const std::uint32_t flat = *as_global<std::uint32_t>(sorted_tok_slot + p);
            float rw = 1.0f;
            if constexpr (RwBf16) {
                const std::uint32_t b =
                    *as_global<std::uint16_t>(static_cast<const std::uint16_t*>(router_weights) + flat);
                rw = __uint_as_float(b << 16);
            } else {
                rw = *as_global<float>(static_cast<const float*>(router_weights) + flat);
            }
            float g = *as_global<float>(gate_f32 + elem_idx);
            float u = *as_global<float>(up_f32 + elem_idx);
            if (swiglu_limit > 0.0f) {
                g = fminf(g, swiglu_limit);
                u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
            }
            const float silu_g = (g < -88.0f) ? 0.0f : (g / (1.0f + expf(-g)));
            h = rw * (silu_g * u);
        }

        quantize_and_store_fp8_e8m0_32_wave(h, active, lane, blk, elem_idx, h_fp8, h_scales);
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
__global__ __launch_bounds__(256) R4D_WAVES(8) void moe_reduce_ascending_kernel(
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

}  // namespace

void launch_quantize_bf16_to_fp8_e8m0_32_kernel(
    const void* x_bf16,
    void* out_fp8,
    void* out_scales,
    std::size_t rows,
    std::size_t cols,
    const std::int32_t* active_tokens,
    hipStream_t stream) {
    if (rows == 0u || cols == 0u) {
        return;
    }
    const std::size_t total_blocks = rows * (cols >> 5);
    constexpr std::size_t kBlocksPerCta = kQuantBlockThreads / 32u;
    const std::size_t raw_ctas = (total_blocks + kBlocksPerCta - 1u) / kBlocksPerCta;
    const std::uint32_t grid_x = static_cast<std::uint32_t>(raw_ctas < 65535u ? raw_ctas : 65535u);
    quantize_bf16_to_fp8_e8m0_32_kernel<<<dim3(grid_x), dim3(kQuantBlockThreads), 0, stream>>>(
        static_cast<const std::uint16_t*>(x_bf16),
        static_cast<std::uint8_t*>(out_fp8),
        static_cast<std::uint8_t*>(out_scales),
        rows,
        cols,
        active_tokens);
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_mxfp4_gemm_decode_kernel(
    const void* a_fp8,
    const void* a_scales,
    DataType a_scales_dtype,
    std::size_t act_block_size,
    const void* w_mxfp4,
    void* out,
    DataType out_dtype,
    void* split_k_buf,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    std::uint32_t split_k,
    hipStream_t stream) {
    const auto* a_ptr = static_cast<const std::uint8_t*>(a_fp8);
    const auto* w_ptr = static_cast<const std::uint8_t*>(w_mxfp4);
    auto* sk_ptr = static_cast<float*>(split_k_buf);

    if (out_dtype == DataType::BF16) {
        launch_decode_out_dispatch<true>(
            a_ptr, a_scales, a_scales_dtype, act_block_size, w_ptr, out, sk_ptr, m, n, k, split_k, stream);
    } else if (out_dtype == DataType::F32) {
        launch_decode_out_dispatch<false>(
            a_ptr, a_scales, a_scales_dtype, act_block_size, w_ptr, out, sk_ptr, m, n, k, split_k, stream);
    } else {
        throw std::invalid_argument(
            "amiom::ops::mxfp4_gemm: unsupported output dtype " + std::string(dtype_name(out_dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_mxfp4_gemm_wmma_kernel(
    const void* a_fp8,
    const void* a_scales,
    DataType a_scales_dtype,
    std::size_t act_block_size,
    const void* w_mxfp4,
    void* out,
    DataType out_dtype,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    hipStream_t stream) {
    const auto* a_ptr = static_cast<const std::uint8_t*>(a_fp8);
    const auto* w_ptr = static_cast<const std::uint8_t*>(w_mxfp4);
    if (out_dtype == DataType::BF16) {
        launch_wmma_out_dispatch<true>(a_ptr, a_scales, a_scales_dtype, act_block_size, w_ptr, out, m, n, k, stream);
    } else if (out_dtype == DataType::F32) {
        launch_wmma_out_dispatch<false>(a_ptr, a_scales, a_scales_dtype, act_block_size, w_ptr, out, m, n, k, stream);
    } else {
        throw std::invalid_argument(
            "amiom::ops::mxfp4_gemm: unsupported output dtype " + std::string(dtype_name(out_dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_build_grouped_worklist_kernel(
    const std::int32_t* expert_offsets,
    std::size_t num_experts,
    std::size_t max_rows,
    std::uint32_t* tile_counts,
    GroupedTile* small_tiles,
    GroupedTile* wmma_tiles,
    hipStream_t stream) {
    build_grouped_worklist_kernel<<<dim3(1u), dim3(256u), 0, stream>>>(
        expert_offsets, num_experts, max_rows, tile_counts, small_tiles, wmma_tiles);
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_mxfp4_grouped_gemm_fp8_kernel(
    const void* a_sorted_fp8,
    const void* a_sorted_scales,
    const void* w_stacked_mxfp4,
    const std::uint32_t* tile_counts,
    const GroupedTile* small_tiles,
    const GroupedTile* wmma_tiles,
    std::size_t max_small_tiles,
    std::size_t max_wmma_tiles,
    void* out,
    DataType out_dtype,
    std::size_t n,
    std::size_t k,
    hipStream_t stream) {
    const auto* a_ptr = static_cast<const std::uint8_t*>(a_sorted_fp8);
    const auto* as_ptr = static_cast<const std::uint8_t*>(a_sorted_scales);
    const auto* w_ptr = static_cast<const std::uint8_t*>(w_stacked_mxfp4);
    if (out_dtype == DataType::BF16) {
        launch_grouped_gemm_typed<true>(
            a_ptr,
            as_ptr,
            w_ptr,
            tile_counts,
            small_tiles,
            wmma_tiles,
            max_small_tiles,
            max_wmma_tiles,
            out,
            n,
            k,
            stream);
    } else if (out_dtype == DataType::F32) {
        launch_grouped_gemm_typed<false>(
            a_ptr,
            as_ptr,
            w_ptr,
            tile_counts,
            small_tiles,
            wmma_tiles,
            max_small_tiles,
            max_wmma_tiles,
            out,
            n,
            k,
            stream);
    } else {
        throw std::invalid_argument(
            "amiom::ops::mxfp4_grouped_gemm: unsupported output dtype " + std::string(dtype_name(out_dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_moe_counting_sort_kernel(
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
    if (num_experts <= kMoeMxfp4LdsSortMaxExperts && max_picks <= kMoeMxfp4LdsSortMaxPicks) {
        moe_counting_sort_lds_kernel<<<dim3(1u), dim3(256u), 0, stream>>>(
            expert_ids, active_tokens, max_tokens, top_k, num_experts, expert_offsets, sorted_tok_slot, tok_sorted_pos);
    } else {
        AMIOM_HIP_CHECK(hipMemsetAsync(expert_counts, 0, num_experts * sizeof(std::uint32_t), stream));
        const std::size_t raw_ctas = (max_picks + 255u) / 256u;
        const std::uint32_t grid_x =
            static_cast<std::uint32_t>(raw_ctas == 0u ? 1u : (raw_ctas < 65535u ? raw_ctas : 65535u));
        moe_count_global_kernel<<<dim3(grid_x), dim3(256u), 0, stream>>>(
            expert_ids, active_tokens, max_tokens, top_k, num_experts, expert_counts);
        moe_prefix_sum_global_kernel<<<dim3(1u), dim3(256u), 0, stream>>>(
            expert_counts, num_experts, expert_offsets, write_cursors);
        moe_scatter_global_kernel<<<dim3(grid_x), dim3(256u), 0, stream>>>(
            expert_ids, active_tokens, max_tokens, top_k, num_experts, write_cursors, sorted_tok_slot, tok_sorted_pos);
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_moe_gather_fp8_kernel(
    const void* x_fp8,
    const void* x_scales,
    const std::uint32_t* sorted_tok_slot,
    const std::int32_t* expert_offsets,
    std::size_t num_experts,
    std::size_t max_picks,
    std::size_t top_k,
    std::size_t dim,
    void* x_sorted_fp8,
    void* x_sorted_scales,
    hipStream_t stream) {
    if (max_picks == 0u || dim == 0u) {
        return;
    }
    const std::uint32_t grid_x = static_cast<std::uint32_t>(max_picks < 65535u ? max_picks : 65535u);
    moe_gather_fp8_kernel<<<dim3(grid_x), dim3(256u), 0, stream>>>(
        static_cast<const std::uint8_t*>(x_fp8),
        static_cast<const std::uint8_t*>(x_scales),
        sorted_tok_slot,
        expert_offsets,
        num_experts,
        top_k,
        dim,
        static_cast<std::uint8_t*>(x_sorted_fp8),
        static_cast<std::uint8_t*>(x_sorted_scales));
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_moe_swiglu_quant_fp8_kernel(
    const float* gate_f32,
    const float* up_f32,
    const void* router_weights,
    DataType router_weights_dtype,
    const std::uint32_t* sorted_tok_slot,
    const std::int32_t* expert_offsets,
    std::size_t num_experts,
    std::size_t max_picks,
    std::size_t inter_dim,
    float swiglu_limit,
    void* h_fp8,
    void* h_scales,
    hipStream_t stream) {
    if (max_picks == 0u || inter_dim == 0u) {
        return;
    }
    const std::size_t total_blocks = max_picks * (inter_dim >> 5);
    constexpr std::size_t kBlocksPerCta = kQuantBlockThreads / 32u;
    const std::size_t raw_ctas = (total_blocks + kBlocksPerCta - 1u) / kBlocksPerCta;
    const std::uint32_t grid_x = static_cast<std::uint32_t>(raw_ctas < 65535u ? raw_ctas : 65535u);
    if (router_weights_dtype == DataType::BF16) {
        moe_swiglu_quant_fp8_kernel<true><<<dim3(grid_x), dim3(kQuantBlockThreads), 0, stream>>>(
            gate_f32,
            up_f32,
            router_weights,
            sorted_tok_slot,
            expert_offsets,
            num_experts,
            inter_dim,
            swiglu_limit,
            static_cast<std::uint8_t*>(h_fp8),
            static_cast<std::uint8_t*>(h_scales));
    } else if (router_weights_dtype == DataType::F32) {
        moe_swiglu_quant_fp8_kernel<false><<<dim3(grid_x), dim3(kQuantBlockThreads), 0, stream>>>(
            gate_f32,
            up_f32,
            router_weights,
            sorted_tok_slot,
            expert_offsets,
            num_experts,
            inter_dim,
            swiglu_limit,
            static_cast<std::uint8_t*>(h_fp8),
            static_cast<std::uint8_t*>(h_scales));
    } else {
        throw std::invalid_argument(
            "amiom::ops::moe_mxfp4: unsupported router_weights dtype " + std::string(dtype_name(router_weights_dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_moe_reduce_ascending_kernel(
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
        static_cast<std::uint32_t>(max_tokens < kMoeMxfp4MaxGridYz ? max_tokens : kMoeMxfp4MaxGridYz);
    if (out_dtype == DataType::BF16) {
        moe_reduce_ascending_kernel<true><<<dim3(gx, gy, 1u), dim3(256u), 0, stream>>>(
            y2_f32, expert_ids, tok_sorted_pos, active_tokens, max_tokens, top_k, dim, out);
    } else if (out_dtype == DataType::F32) {
        moe_reduce_ascending_kernel<false><<<dim3(gx, gy, 1u), dim3(256u), 0, stream>>>(
            y2_f32, expert_ids, tok_sorted_pos, active_tokens, max_tokens, top_k, dim, out);
    } else {
        throw std::invalid_argument(
            "amiom::ops::moe_mxfp4: unsupported output dtype " + std::string(dtype_name(out_dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace amiom::ops::detail
