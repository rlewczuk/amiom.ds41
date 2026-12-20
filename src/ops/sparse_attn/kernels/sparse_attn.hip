// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "amiom/error.hpp"
#include "ops/sparse_attn/sparse_attn_detail.hpp"

// Local gfx1201 (RDNA4) Wave32 helpers (zero sibling op header dependencies).
#define AMIOM_R4D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

namespace amiom::ops::detail {

namespace {

using u32x2 = unsigned int __attribute__((ext_vector_type(2)));
using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
using f2v = float __attribute__((ext_vector_type(2)));
using v2bf16 = __bf16 __attribute__((ext_vector_type(2)));
using v8bf16 = __bf16 __attribute__((ext_vector_type(8)));
using v8f32 = float __attribute__((ext_vector_type(8)));

template <typename T>
using GlobalPtr = __attribute__((address_space(1))) const T*;

template <typename T>
using ConstPtr = __attribute__((address_space(4))) const T*;

constexpr int kD = static_cast<int>(kSparseAttnHeadDim);
constexpr int kRowBytes = kD * 2;        // 1024 B per BF16 row
constexpr int kChunks = kRowBytes / 16;  // 64 chunks of 16 B per row
constexpr float kLog2E = 1.4426950408889634f;

template <typename T>
__device__ __forceinline__ GlobalPtr<T> as_global(const void* ptr) {
    return (GlobalPtr<T>)ptr;
}

template <typename T>
__device__ __forceinline__ ConstPtr<T> make_wave_uniform_const_ptr(const T* ptr) {
    const std::uintptr_t u = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(u));
    const std::uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(u >> 32));
    const std::uintptr_t uniform_u = (static_cast<std::uintptr_t>(hi) << 32) | static_cast<std::uintptr_t>(lo);
    return (ConstPtr<T>)uniform_u;
}

__device__ __forceinline__ int koff(int row, int chunk) {
    return row * kRowBytes + (((chunk + row) & (kChunks - 1)) << 4);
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

__device__ __forceinline__ float swap16_f32(float x) {
    const int xi = static_cast<int>(__float_as_uint(x));
    return __uint_as_float(
        static_cast<std::uint32_t>(__builtin_amdgcn_permlanex16(xi, xi, 0x76543210u, 0xFEDCBA98u, false, false)));
}

template <int Ctrl>
__device__ __forceinline__ float dpp_xor_f32(float v) {
    return __uint_as_float(
        static_cast<std::uint32_t>(
            __builtin_amdgcn_update_dpp(0, static_cast<int>(__float_as_uint(v)), Ctrl, 0xF, 0xF, true)));
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, swap16_f32(v));
    v = fmaxf(v, dpp_xor_f32<0x168>(v));
    v = fmaxf(v, dpp_xor_f32<0x164>(v));
    v = fmaxf(v, dpp_xor_f32<0x162>(v));
    v = fmaxf(v, dpp_xor_f32<0x161>(v));
    return v;
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += swap16_f32(v);
    v += dpp_xor_f32<0x168>(v);
    v += dpp_xor_f32<0x164>(v);
    v += dpp_xor_f32<0x162>(v);
    v += dpp_xor_f32<0x161>(v);
    return v;
}

__device__ __forceinline__ std::uint32_t bf16_hi_rne(float f) {
    const std::uint32_t u = __float_as_uint(f);
    const std::uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    const std::uint32_t q = u | 0x00400000u;
    return (f != f) ? q : r;
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_bits(float f) {
    return static_cast<std::uint16_t>(bf16_hi_rne(f) >> 16);
}

__device__ __forceinline__ std::uint32_t bf16x2_pack_rne(float lo, float hi) {
    return __builtin_amdgcn_perm(bf16_hi_rne(hi), bf16_hi_rne(lo), 0x07060302u);
}

__device__ __forceinline__ std::uint32_t bf16x2_pack_exact(float lo, float hi) {
    return __builtin_amdgcn_perm(__float_as_uint(hi), __float_as_uint(lo), 0x07060302u);
}

__device__ __forceinline__ float ue8m0_to_f32(std::uint8_t s) {
    std::uint32_t bits = static_cast<std::uint32_t>(s) << 23;
    bits = (s == 0u) ? 0x00400000u : bits;
    bits = (s == 255u) ? 0x7FC00000u : bits;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float e4m3_to_f32(std::uint8_t b) {
#if __has_builtin(__builtin_amdgcn_cvt_f32_fp8)
    return __builtin_amdgcn_cvt_f32_fp8(static_cast<int>(b), 0);
#else
    const std::uint32_t em = static_cast<std::uint32_t>(b) & 0x7Fu;
    const float mag = (em >= 0x08u) ? __uint_as_float((em + (120u << 3)) << 20) : static_cast<float>(em) * 0x1p-9f;
    return ((b & 0x80u) != 0u) ? -mag : mag;
#endif
}

template <bool Hi>
__device__ __forceinline__ f2v e4m3_pk_to_f32(std::uint32_t word) {
#if __has_builtin(__builtin_amdgcn_cvt_pk_f32_fp8)
    return __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(word), Hi);
#else
    constexpr std::uint32_t kShift = Hi ? 16u : 0u;
    f2v r;
    r[0] = e4m3_to_f32(static_cast<std::uint8_t>((word >> kShift) & 0xFFu));
    r[1] = e4m3_to_f32(static_cast<std::uint8_t>((word >> (kShift + 8u)) & 0xFFu));
    return r;
#endif
}

__device__ __forceinline__ u32x4 widen_fp8x8_to_bf16(std::uint32_t w0, std::uint32_t w1, float sc) {
    const f2v a0 = e4m3_pk_to_f32<false>(w0);
    const f2v a1 = e4m3_pk_to_f32<true>(w0);
    const f2v b0 = e4m3_pk_to_f32<false>(w1);
    const f2v b1 = e4m3_pk_to_f32<true>(w1);
    return u32x4{
        bf16x2_pack_exact(a0[0] * sc, a0[1] * sc),
        bf16x2_pack_exact(a1[0] * sc, a1[1] * sc),
        bf16x2_pack_exact(b0[0] * sc, b0[1] * sc),
        bf16x2_pack_exact(b1[0] * sc, b1[1] * sc),
    };
}

// Branchless 2-v_perm_b32 unpack of 8 low-nibble-first E2M1 codes (1 u32) -> 8 E4M3 codes (u32x2).
__device__ __forceinline__ u32x2 unpack_e2m1x8_to_e4m3(std::uint32_t wv) {
    constexpr std::uint32_t kMagLo = 0x3c383000u;  // {0.0, 0.5, 1.0, 1.5} in OCP E4M3
    constexpr std::uint32_t kMagHi = 0x4c484440u;  // {2.0, 3.0, 4.0, 6.0} in OCP E4M3
    const std::uint32_t ev = wv & 0x0F0F0F0Fu;
    const std::uint32_t od = (wv >> 4) & 0x0F0F0F0Fu;
    const std::uint32_t be = __builtin_amdgcn_perm(kMagHi, kMagLo, ev & 0x07070707u) | ((ev & 0x08080808u) << 4);
    const std::uint32_t bo = __builtin_amdgcn_perm(kMagHi, kMagLo, od & 0x07070707u) | ((od & 0x08080808u) << 4);
    return u32x2{
        __builtin_amdgcn_perm(bo, be, 0x05010400u),
        __builtin_amdgcn_perm(bo, be, 0x07030602u),
    };
}

__device__ __forceinline__ v8f32 wmma_bf16(u32x4 a, u32x4 b, v8f32 c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
        __builtin_bit_cast(v8bf16, a), __builtin_bit_cast(v8bf16, b), c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

template <bool NonTemporal>
__device__ __forceinline__ std::uint8_t gld_u8(const std::uint8_t* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(as_global<std::uint8_t>(p));
    } else {
        return *as_global<std::uint8_t>(p);
    }
}

template <bool NonTemporal>
__device__ __forceinline__ std::uint16_t gld_u16(const std::uint16_t* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(as_global<std::uint16_t>(p));
    } else {
        return *as_global<std::uint16_t>(p);
    }
}

template <bool NonTemporal>
__device__ __forceinline__ u32x2 gld_u32x2(const void* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(as_global<u32x2>(p));
    } else {
        return *as_global<u32x2>(p);
    }
}

template <bool NonTemporal>
__device__ __forceinline__ u32x4 gld_u32x4(const void* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(as_global<u32x4>(p));
    } else {
        return *as_global<u32x4>(p);
    }
}

template <bool NonTemporal>
__device__ __forceinline__ u32x4 gld_u32x4_maybe_unaligned_u16(const std::uint16_t* p, bool aligned16) {
    if (aligned16) {
        return gld_u32x4<NonTemporal>(p);
    }
    u32x4 v = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t lo = static_cast<std::uint32_t>(gld_u16<NonTemporal>(p + 2 * i));
        const std::uint32_t hi = static_cast<std::uint32_t>(gld_u16<NonTemporal>(p + 2 * i + 1));
        v[i] = lo | (hi << 16);
    }
    return v;
}

template <bool NonTemporal>
__device__ __forceinline__ u32x4 gld_u32x4_maybe_unaligned_u8(const std::uint8_t* p, bool aligned16) {
    if (aligned16) {
        return gld_u32x4<NonTemporal>(p);
    }
    u32x4 v = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        std::uint32_t word = 0u;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            word |= static_cast<std::uint32_t>(gld_u8<NonTemporal>(p + w * 4 + b)) << (8 * b);
        }
        v[w] = word;
    }
    return v;
}

template <bool NonTemporal>
__device__ __forceinline__ u32x2 gld_u32x2_maybe_unaligned_u8(const std::uint8_t* p, bool aligned8) {
    if (aligned8) {
        return gld_u32x2<NonTemporal>(p);
    }
    u32x2 v = {0u, 0u};
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        std::uint32_t word = 0u;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            word |= static_cast<std::uint32_t>(gld_u8<NonTemporal>(p + w * 4 + b)) << (8 * b);
        }
        v[w] = word;
    }
    return v;
}

__device__ __forceinline__ void stage_zero_row(std::uint8_t* lds_k, int row, int lane) {
    const u32x4 zero = {0u, 0u, 0u, 0u};
    *reinterpret_cast<u32x4*>(lds_k + koff(row, lane)) = zero;
    *reinterpret_cast<u32x4*>(lds_k + koff(row, lane + 32)) = zero;
}

// One wave (32 lanes) stages 1 complete KV row (512 dims) into swizzled BF16 LDS.
template <KvEncoding Enc, bool NonTemporal>
__device__ __forceinline__ void stage_kv_row_typed(
    std::uint8_t* lds_k, int row, int lane, const std::uint8_t* row_ptr, bool aligned_base) {
    if constexpr (Enc == KvEncoding::Bf16) {
        const auto* bf16_row = reinterpret_cast<const std::uint16_t*>(row_ptr);
        const u32x4 c0 = gld_u32x4_maybe_unaligned_u16<NonTemporal>(bf16_row + lane * 8, aligned_base);
        const u32x4 c1 = gld_u32x4_maybe_unaligned_u16<NonTemporal>(bf16_row + (lane + 32) * 8, aligned_base);
        *reinterpret_cast<u32x4*>(lds_k + koff(row, lane)) = c0;
        *reinterpret_cast<u32x4*>(lds_k + koff(row, lane + 32)) = c1;
    } else if constexpr (Enc == KvEncoding::Fp8E8m0) {
        const u32x4 raw = gld_u32x4_maybe_unaligned_u8<NonTemporal>(row_ptr + lane * 16, aligned_base);
        const float sc = ue8m0_to_f32(gld_u8<NonTemporal>(row_ptr + 512 + (lane >> 1)));
        *reinterpret_cast<u32x4*>(lds_k + koff(row, 2 * lane)) = widen_fp8x8_to_bf16(raw[0], raw[1], sc);
        *reinterpret_cast<u32x4*>(lds_k + koff(row, 2 * lane + 1)) = widen_fp8x8_to_bf16(raw[2], raw[3], sc);
    } else {
        const u32x2 raw = gld_u32x2_maybe_unaligned_u8<NonTemporal>(row_ptr + lane * 8, aligned_base);
        const float sc = e4m3_to_f32(gld_u8<NonTemporal>(row_ptr + 256 + lane));
        const u32x2 e0 = unpack_e2m1x8_to_e4m3(raw[0]);
        const u32x2 e1 = unpack_e2m1x8_to_e4m3(raw[1]);
        *reinterpret_cast<u32x4*>(lds_k + koff(row, 2 * lane)) = widen_fp8x8_to_bf16(e0[0], e0[1], sc);
        *reinterpret_cast<u32x4*>(lds_k + koff(row, 2 * lane + 1)) = widen_fp8x8_to_bf16(e1[0], e1[1], sc);
    }
}

template <bool NonTemporal>
__device__ __forceinline__ void stage_kv_row_runtime(
    std::uint8_t* lds_k, int row, int lane, const std::uint8_t* row_ptr, KvEncoding enc, bool aligned_base) {
    if (enc == KvEncoding::Bf16) {
        stage_kv_row_typed<KvEncoding::Bf16, NonTemporal>(lds_k, row, lane, row_ptr, aligned_base);
    } else if (enc == KvEncoding::Fp8E8m0) {
        stage_kv_row_typed<KvEncoding::Fp8E8m0, NonTemporal>(lds_k, row, lane, row_ptr, aligned_base);
    } else {
        stage_kv_row_typed<KvEncoding::Fp4E4m3, NonTemporal>(lds_k, row, lane, row_ptr, aligned_base);
    }
}

__device__ __forceinline__ bool is_kv_ptr_aligned(const std::uint8_t* ptr, KvEncoding enc) {
    const std::uintptr_t u = reinterpret_cast<std::uintptr_t>(ptr);
    return (enc == KvEncoding::Fp4E4m3) ? ((u & 7u) == 0u) : ((u & 15u) == 0u);
}

// Compile-time single-pool KV source (zero branches, minimal VGPRs).
template <KvEncoding Enc>
struct SinglePoolSource {
    const std::uint8_t* kv;
    std::size_t n_kv;

    __device__ __forceinline__ std::size_t total_kv() const { return n_kv; }

    template <bool NonTemporal>
    __device__ __forceinline__ void stage_row(std::uint8_t* lds_k, int row, int lane, std::size_t b, int slot) const {
        if (slot >= 0 && static_cast<std::size_t>(slot) < n_kv) {
            constexpr std::size_t kStride = kv_encoding_row_bytes(Enc);
            const std::uint8_t* row_ptr = kv + (b * n_kv + static_cast<std::size_t>(slot)) * kStride;
            stage_kv_row_typed<Enc, NonTemporal>(lds_k, row, lane, row_ptr, is_kv_ptr_aligned(kv, Enc));
        } else {
            stage_zero_row(lds_k, row, lane);
        }
    }
};

// Compile-time specialized dual-pool KV source (L2-39 Fp8E8m0 + Fp4E4m3, and BF16 + BF16).
template <KvEncoding SwaEnc, KvEncoding GlobEnc>
struct DualPoolSource {
    const std::uint8_t* swa_kv;
    const std::uint8_t* global_kv;
    std::size_t n_swa;
    std::size_t n_global;
    std::size_t window_offset;

    __device__ __forceinline__ std::size_t total_kv() const { return window_offset + n_global; }

    template <bool NonTemporal>
    __device__ __forceinline__ void stage_row(std::uint8_t* lds_k, int row, int lane, std::size_t b, int slot) const {
        if (slot >= 0 && static_cast<std::size_t>(slot) < window_offset) {
            constexpr std::size_t kSwaStride = kv_encoding_row_bytes(SwaEnc);
            const std::uint8_t* row_ptr = swa_kv + (b * n_swa + static_cast<std::size_t>(slot)) * kSwaStride;
            stage_kv_row_typed<SwaEnc, NonTemporal>(lds_k, row, lane, row_ptr, is_kv_ptr_aligned(swa_kv, SwaEnc));
        } else if (slot >= 0 && static_cast<std::size_t>(slot) < window_offset + n_global) {
            constexpr std::size_t kGlobStride = kv_encoding_row_bytes(GlobEnc);
            const std::size_t gidx = static_cast<std::size_t>(slot) - window_offset;
            const std::uint8_t* row_ptr = global_kv + (b * n_global + gidx) * kGlobStride;
            stage_kv_row_typed<GlobEnc, NonTemporal>(lds_k, row, lane, row_ptr, is_kv_ptr_aligned(global_kv, GlobEnc));
        } else {
            stage_zero_row(lds_k, row, lane);
        }
    }
};

// General dual-pool KV source for any other encoding combination.
struct RuntimeDualPoolSource {
    const std::uint8_t* swa_kv;
    const std::uint8_t* global_kv;
    std::size_t n_swa;
    std::size_t n_global;
    std::size_t window_offset;
    KvEncoding swa_enc;
    KvEncoding global_enc;

    __device__ __forceinline__ std::size_t total_kv() const { return window_offset + n_global; }

    template <bool NonTemporal>
    __device__ __forceinline__ void stage_row(std::uint8_t* lds_k, int row, int lane, std::size_t b, int slot) const {
        if (slot >= 0 && static_cast<std::size_t>(slot) < window_offset) {
            const std::size_t swa_stride = kv_encoding_row_bytes(swa_enc);
            const std::uint8_t* row_ptr = swa_kv + (b * n_swa + static_cast<std::size_t>(slot)) * swa_stride;
            stage_kv_row_runtime<NonTemporal>(lds_k, row, lane, row_ptr, swa_enc, is_kv_ptr_aligned(swa_kv, swa_enc));
        } else if (slot >= 0 && static_cast<std::size_t>(slot) < window_offset + n_global) {
            const std::size_t glob_stride = kv_encoding_row_bytes(global_enc);
            const std::size_t gidx = static_cast<std::size_t>(slot) - window_offset;
            const std::uint8_t* row_ptr = global_kv + (b * n_global + gidx) * glob_stride;
            stage_kv_row_runtime<NonTemporal>(
                lds_k, row, lane, row_ptr, global_enc, is_kv_ptr_aligned(global_kv, global_enc));
        } else {
            stage_zero_row(lds_k, row, lane);
        }
    }
};

__device__ __forceinline__ u32x4
load_q_chunk_const(ConstPtr<u32x4> q_vec, ConstPtr<std::uint16_t> q_scalar, int chunk, bool q_aligned16) {
    if (q_aligned16) {
        return q_vec[chunk];
    }
    const int base = chunk * 8;
    u32x4 v = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t lo = static_cast<std::uint32_t>(q_scalar[base + 2 * i]);
        const std::uint32_t hi = static_cast<std::uint32_t>(q_scalar[base + 2 * i + 1]);
        v[i] = lo | (hi << 16);
    }
    return v;
}

__device__ __forceinline__ void store_bf16x8(std::uint16_t* dst, const float (&vals)[8], bool aligned16) {
    if (aligned16) {
        *reinterpret_cast<u32x4*>(dst) = u32x4{
            bf16x2_pack_rne(vals[0], vals[1]),
            bf16x2_pack_rne(vals[2], vals[3]),
            bf16x2_pack_rne(vals[4], vals[5]),
            bf16x2_pack_rne(vals[6], vals[7]),
        };
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i] = f32_to_bf16_bits(vals[i]);
        }
    }
}

__device__ __forceinline__ void store_bf16x8_zero(std::uint16_t* dst, bool aligned16) {
    if (aligned16) {
        *reinterpret_cast<u32x4*>(dst) = u32x4{0u, 0u, 0u, 0u};
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i] = 0u;
        }
    }
}

__device__ __forceinline__ float compute_sink_inv_scale(float m, float l_sum, float sink) {
    const float sink_l2 = sink * kLog2E;
    const float m_eff = fmaxf(m, sink_l2);
    const float num_scale = __builtin_amdgcn_exp2f(m - m_eff);
    const float sink_exp = __builtin_amdgcn_exp2f(sink_l2 - m_eff);
    const float denom = l_sum * num_scale + sink_exp;
    return (denom > 0.0f) ? (num_scale / denom) : 0.0f;
}

// Decode kernel (M == 1): 256 threads (8 waves = 8 heads), TR = 32 rows -> exact 32,768 B LDS (2 CTAs/CU).
// Non-temporal KV loads are strictly gated here (M == 1).
template <typename KvSource, bool Partial>
__global__ __launch_bounds__(kSparseAttnDecodeThreads) AMIOM_R4D_WAVES(4) void sparse_attn_decode_kernel(
    const std::uint16_t* __restrict__ q,
    KvSource kv_src,
    const float* __restrict__ attn_sink,
    const std::int32_t* __restrict__ topk_idxs,
    std::uint16_t* __restrict__ out,
    float* __restrict__ scratch,
    std::size_t batch_size,
    std::size_t num_heads,
    std::size_t k_idx,
    float scale_log2,
    std::uint32_t nsplit) {
    constexpr int kTR = static_cast<int>(kSparseAttnDecodeTileRows);  // 32

    __shared__ alignas(16) std::uint8_t lds_k[kTR * kRowBytes];  // Exact 32,768 B

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);  // 0..7
    const std::size_t h =
        static_cast<std::size_t>(blockIdx.x) * kSparseAttnDecodeHeadsPerBlock + static_cast<std::size_t>(wave);
    const bool hvalid = h < num_heads;
    const std::uint32_t split = blockIdx.y;

    const std::size_t chunk_k = (k_idx + nsplit - 1u) / nsplit;
    const std::size_t r0 =
        (static_cast<std::size_t>(split) * chunk_k < k_idx) ? (static_cast<std::size_t>(split) * chunk_k) : k_idx;
    const std::size_t r1 = (r0 + chunk_k < k_idx) ? (r0 + chunk_k) : k_idx;

    const std::size_t total_kv = kv_src.total_kv();
    const bool out_aligned16 = (reinterpret_cast<std::uintptr_t>(out) & 15u) == 0u;
    const bool scratch_aligned16 = (reinterpret_cast<std::uintptr_t>(scratch) & 15u) == 0u;

    for (std::size_t b = blockIdx.z; b < batch_size; b += gridDim.z) {
        const std::uint16_t* q_head = q + (b * num_heads + (hvalid ? h : 0u)) * kSparseAttnHeadDim;
        const bool q_aligned16 = (reinterpret_cast<std::uintptr_t>(q_head) & 15u) == 0u;
        const ConstPtr<u32x4> q_vec = make_wave_uniform_const_ptr(reinterpret_cast<const u32x4*>(q_head));
        const ConstPtr<std::uint16_t> q_scalar = make_wave_uniform_const_ptr(q_head);

        const std::int32_t* slots_b = topk_idxs + b * k_idx;

        float m = -INFINITY;
        float l_sum = 0.0f;
        float acc0[8];
        float acc1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }

        for (std::size_t base = r0; base < r1; base += static_cast<std::size_t>(kTR)) {
            const int nrows = static_cast<int>((r1 - base < static_cast<std::size_t>(kTR)) ? (r1 - base) : kTR);

            // Stage 32 rows (4 rows per wave, wave-uniform slot routing & OOB/-1 guard, NT loads).
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int row = wave + p * 8;
                const int slot = (row < nrows) ? __builtin_amdgcn_readfirstlane(slots_b[base + row]) : -1;
                kv_src.template stage_row<true>(lds_k, row, lane, b, slot);
            }
            lds_barrier();

            if (hvalid) {
                float s = -INFINITY;
                const int lane_slot = (lane < nrows) ? slots_b[base + lane] : -1;
                const bool rvalid =
                    (lane < nrows) && (lane_slot >= 0) && (static_cast<std::size_t>(lane_slot) < total_kv);
                if (rvalid) {
                    float d0 = 0.0f;
                    float d1 = 0.0f;
                    const std::uint8_t* kr = lds_k + lane * kRowBytes;
#pragma unroll 8
                    for (int c = 0; c < kChunks; ++c) {
                        const v8bf16 kv8 = *reinterpret_cast<const v8bf16*>(kr + (((c + lane) & (kChunks - 1)) << 4));
                        const v8bf16 qv8 =
                            __builtin_bit_cast(v8bf16, load_q_chunk_const(q_vec, q_scalar, c, q_aligned16));
                        const v2bf16 k0 = {kv8[0], kv8[1]};
                        const v2bf16 k1 = {kv8[2], kv8[3]};
                        const v2bf16 k2 = {kv8[4], kv8[5]};
                        const v2bf16 k3 = {kv8[6], kv8[7]};
                        const v2bf16 q0 = {qv8[0], qv8[1]};
                        const v2bf16 q1 = {qv8[2], qv8[3]};
                        const v2bf16 q2 = {qv8[4], qv8[5]};
                        const v2bf16 q3 = {qv8[6], qv8[7]};
                        d0 = __builtin_amdgcn_fdot2_f32_bf16(k0, q0, d0, false);
                        d1 = __builtin_amdgcn_fdot2_f32_bf16(k1, q1, d1, false);
                        d0 = __builtin_amdgcn_fdot2_f32_bf16(k2, q2, d0, false);
                        d1 = __builtin_amdgcn_fdot2_f32_bf16(k3, q3, d1, false);
                    }
                    s = (d0 + d1) * scale_log2;
                }

                const float tmax = wave32_max(s);
                if (tmax > -INFINITY) {
                    const float m_new = fmaxf(m, tmax);
                    const float alpha = (m == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(m - m_new);
                    const float p_f32 = rvalid ? __builtin_amdgcn_exp2f(s - m_new) : 0.0f;
                    l_sum = l_sum * alpha + wave32_sum(p_f32);
                    m = m_new;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc0[i] *= alpha;
                        acc1[i] *= alpha;
                    }
                    // PV: lane l owns chunks l (dims [8l..8l+7]) and l+32 (dims [256+8l..256+8l+7]).
                    // Keep P in full F32 in decode so split-K partials remain associative across arbitrary splits.
                    for (int r = 0; r < nrows; ++r) {
                        const float pr = __uint_as_float(
                            static_cast<std::uint32_t>(
                                __builtin_amdgcn_readlane(static_cast<int>(__float_as_uint(p_f32)), r)));
                        if (pr == 0.0f) {
                            continue;
                        }
                        const std::uint8_t* vr = lds_k + r * kRowBytes;
                        const v8bf16 v0 = *reinterpret_cast<const v8bf16*>(vr + (((lane + r) & (kChunks - 1)) << 4));
                        const v8bf16 v1 =
                            *reinterpret_cast<const v8bf16*>(vr + (((lane + 32 + r) & (kChunks - 1)) << 4));
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc0[i] = __builtin_fmaf(pr, static_cast<float>(v0[i]), acc0[i]);
                            acc1[i] = __builtin_fmaf(pr, static_cast<float>(v1[i]), acc1[i]);
                        }
                    }
                }
            }
            lds_barrier();
        }

        if (hvalid) {
            if constexpr (Partial) {
                const std::size_t part_idx = (b * static_cast<std::size_t>(nsplit) + split) * num_heads + h;
                float* p = scratch + part_idx * kSparseAttnPartialFloats;
                if (scratch_aligned16) {
                    *reinterpret_cast<u32x4*>(p + lane * 8) = u32x4{
                        __float_as_uint(acc0[0]),
                        __float_as_uint(acc0[1]),
                        __float_as_uint(acc0[2]),
                        __float_as_uint(acc0[3]),
                    };
                    *reinterpret_cast<u32x4*>(p + lane * 8 + 4) = u32x4{
                        __float_as_uint(acc0[4]),
                        __float_as_uint(acc0[5]),
                        __float_as_uint(acc0[6]),
                        __float_as_uint(acc0[7]),
                    };
                    *reinterpret_cast<u32x4*>(p + 256 + lane * 8) = u32x4{
                        __float_as_uint(acc1[0]),
                        __float_as_uint(acc1[1]),
                        __float_as_uint(acc1[2]),
                        __float_as_uint(acc1[3]),
                    };
                    *reinterpret_cast<u32x4*>(p + 256 + lane * 8 + 4) = u32x4{
                        __float_as_uint(acc1[4]),
                        __float_as_uint(acc1[5]),
                        __float_as_uint(acc1[6]),
                        __float_as_uint(acc1[7]),
                    };
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        p[lane * 8 + i] = acc0[i];
                        p[256 + lane * 8 + i] = acc1[i];
                    }
                }
                if (lane == 0) {
                    p[kSparseAttnHeadDim + 0u] = m;
                    p[kSparseAttnHeadDim + 1u] = l_sum;
                    p[kSparseAttnHeadDim + 2u] = 0.0f;
                    p[kSparseAttnHeadDim + 3u] = 0.0f;
                }
            } else {
                std::uint16_t* o_head = out + (b * num_heads + h) * kSparseAttnHeadDim;
                if (l_sum > 0.0f && isfinite(m)) {
                    const float inv = compute_sink_inv_scale(m, l_sum, attn_sink[h]);
                    float y0[8];
                    float y1[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        y0[i] = acc0[i] * inv;
                        y1[i] = acc1[i] * inv;
                    }
                    store_bf16x8(o_head + lane * 8, y0, out_aligned16);
                    store_bf16x8(o_head + 256 + lane * 8, y1, out_aligned16);
                } else {
                    store_bf16x8_zero(o_head + lane * 8, out_aligned16);
                    store_bf16x8_zero(o_head + 256 + lane * 8, out_aligned16);
                }
            }
        }
    }
}

__global__ __launch_bounds__(kSparseAttnDecodeThreads) AMIOM_R4D_WAVES(8) void sparse_attn_decode_merge_kernel(
    const float* __restrict__ scratch,
    const float* __restrict__ attn_sink,
    std::uint16_t* __restrict__ out,
    std::size_t batch_size,
    std::size_t num_heads,
    std::uint32_t nsplit) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const std::size_t h =
        static_cast<std::size_t>(blockIdx.x) * kSparseAttnDecodeHeadsPerBlock + static_cast<std::size_t>(wave);
    if (h >= num_heads) {
        return;
    }

    const bool out_aligned16 = (reinterpret_cast<std::uintptr_t>(out) & 15u) == 0u;
    const bool scratch_aligned16 = (reinterpret_cast<std::uintptr_t>(scratch) & 15u) == 0u;

    for (std::size_t b = blockIdx.y; b < batch_size; b += gridDim.y) {
        float m_max = -INFINITY;
        for (std::uint32_t s = 0u; s < nsplit; ++s) {
            const std::size_t part_idx = (b * static_cast<std::size_t>(nsplit) + s) * num_heads + h;
            const float m_s = scratch[part_idx * kSparseAttnPartialFloats + kSparseAttnHeadDim];
            m_max = fmaxf(m_max, m_s);
        }

        float l_tot = 0.0f;
        float acc0[8];
        float acc1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }

        if (isfinite(m_max)) {
            for (std::uint32_t s = 0u; s < nsplit; ++s) {
                const std::size_t part_idx = (b * static_cast<std::size_t>(nsplit) + s) * num_heads + h;
                const float* p = scratch + part_idx * kSparseAttnPartialFloats;
                const float m_s = p[kSparseAttnHeadDim + 0u];
                const float l_s = p[kSparseAttnHeadDim + 1u];
                if (l_s > 0.0f && isfinite(m_s)) {
                    const float w = __builtin_amdgcn_exp2f(m_s - m_max);
                    l_tot += w * l_s;
                    if (scratch_aligned16) {
                        const u32x4 a0 = *reinterpret_cast<const u32x4*>(p + lane * 8);
                        const u32x4 a1 = *reinterpret_cast<const u32x4*>(p + lane * 8 + 4);
                        const u32x4 b0 = *reinterpret_cast<const u32x4*>(p + 256 + lane * 8);
                        const u32x4 b1 = *reinterpret_cast<const u32x4*>(p + 256 + lane * 8 + 4);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            acc0[i] = __builtin_fmaf(w, __uint_as_float(a0[i]), acc0[i]);
                            acc0[4 + i] = __builtin_fmaf(w, __uint_as_float(a1[i]), acc0[4 + i]);
                            acc1[i] = __builtin_fmaf(w, __uint_as_float(b0[i]), acc1[i]);
                            acc1[4 + i] = __builtin_fmaf(w, __uint_as_float(b1[i]), acc1[4 + i]);
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc0[i] = __builtin_fmaf(w, p[lane * 8 + i], acc0[i]);
                            acc1[i] = __builtin_fmaf(w, p[256 + lane * 8 + i], acc1[i]);
                        }
                    }
                }
            }
        }

        std::uint16_t* o_head = out + (b * num_heads + h) * kSparseAttnHeadDim;
        if (l_tot > 0.0f && isfinite(m_max)) {
            const float inv = compute_sink_inv_scale(m_max, l_tot, attn_sink[h]);
            float y0[8];
            float y1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                y0[i] = acc0[i] * inv;
                y1[i] = acc1[i] * inv;
            }
            store_bf16x8(o_head + lane * 8, y0, out_aligned16);
            store_bf16x8(o_head + 256 + lane * 8, y1, out_aligned16);
        } else {
            store_bf16x8_zero(o_head + lane * 8, out_aligned16);
            store_bf16x8_zero(o_head + 256 + lane * 8, out_aligned16);
        }
    }
}

// Prefill WMMA kernel (M > 1): 128 threads (4 waves), 16-head x 64-key softmax tiles (four 16-key WMMA sub-tiles),
// 23,552 B LDS (2 CTAs/CU). Temporal loads ONLY (NonTemporal = false).
template <typename KvSource>
__global__ __launch_bounds__(kSparseAttnPrefillThreads) AMIOM_R4D_WAVES(2) void sparse_attn_prefill_kernel(
    const std::uint16_t* __restrict__ q,
    KvSource kv_src,
    const float* __restrict__ attn_sink,
    const std::int32_t* __restrict__ topk_idxs,
    std::uint16_t* __restrict__ out,
    std::size_t batch_size,
    std::size_t query_rows,
    std::size_t num_heads,
    std::size_t k_idx,
    float scale_log2) {
    constexpr int kTR = static_cast<int>(kSparseAttnPrefillTileRows);  // 16 rows per WMMA sub-tile
    constexpr int kTileK = static_cast<int>(kSparseAttnTileK);         // 64 rows per softmax tile
    constexpr int kSubTiles = kTileK / kTR;                            // 4 sub-tiles per softmax tile

    __shared__ alignas(16) std::uint8_t lds_k[kTR * kRowBytes];           // 16,384 B
    __shared__ alignas(16) float lds_sbuf[4u * 32u * 8u];                 //  4,096 B
    __shared__ alignas(16) float lds_scores[(kSubTiles - 1) * 32u * 8u];  //  3,072 B (total 23,552 B <= 32,768 B)

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int hf = lane >> 4;                                   // 0 or 1
    const int kq = lane & 15;                                   // 0..15
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);  // 0..3
    const std::size_t hl =
        static_cast<std::size_t>(blockIdx.x) * kSparseAttnPrefillHeadsPerBlock + static_cast<std::size_t>(kq);
    const bool hok = hl < num_heads;
    const int c0 = wave * 128;  // 128 latent dims per wave

    const std::size_t total_kv = kv_src.total_kv();
    const bool q_aligned16 = (reinterpret_cast<std::uintptr_t>(q) & 15u) == 0u;
    const bool out_aligned16 = (reinterpret_cast<std::uintptr_t>(out) & 15u) == 0u;
    auto* sbuf4 = reinterpret_cast<float4*>(lds_sbuf);
    auto* scores4 = reinterpret_cast<float4*>(lds_scores);
    const int elem_in_chunk = lane & 7;
    const int half_col_chunk = kq >> 3;

    for (std::size_t b = blockIdx.z; b < batch_size; b += gridDim.z) {
        for (std::size_t m = blockIdx.y; m < query_rows; m += gridDim.y) {
            const std::int32_t* slots_bm = topk_idxs + (b * query_rows + m) * k_idx;

            // Load Q^T into registers (zeroed for h >= num_heads; temporal loads only).
            u32x4 qf[8];
            const std::uint16_t* q_ptr =
                q + ((b * query_rows + m) * num_heads + (hok ? hl : 0u)) * kSparseAttnHeadDim + c0 + 64 * hf;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qf[i] = hok ? gld_u32x4_maybe_unaligned_u16<false>(q_ptr + 8 * i, q_aligned16) : u32x4{0u, 0u, 0u, 0u};
            }

            v8f32 o[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                o[j] = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }
            float mrun = -INFINITY;
            float den = 0.0f;

            for (std::size_t base64 = 0u; base64 < k_idx; base64 += static_cast<std::size_t>(kTileK)) {
                // Wave-uniform 64-bit validity mask for the 4 x 16-slot sub-tiles (zero LDS, zero barriers).
                const std::size_t idx0 = base64 + static_cast<std::size_t>(lane);
                const int s0 = (idx0 < k_idx) ? slots_bm[idx0] : -1;
                const bool v0 = (s0 >= 0) && (static_cast<std::size_t>(s0) < total_kv);
                const std::uint32_t m01 = static_cast<std::uint32_t>(__builtin_amdgcn_ballot_w32(v0));

                const std::size_t idx1 = base64 + 32u + static_cast<std::size_t>(lane);
                const int s1 = (idx1 < k_idx) ? slots_bm[idx1] : -1;
                const bool v1 = (s1 >= 0) && (static_cast<std::size_t>(s1) < total_kv);
                const std::uint32_t m23 = static_cast<std::uint32_t>(__builtin_amdgcn_ballot_w32(v1));

                const std::uint64_t vmask64 = static_cast<std::uint64_t>(m01) | (static_cast<std::uint64_t>(m23) << 32);
                if (vmask64 == 0u) {
                    continue;
                }

                // Pass 1: Compute scaled scores across all non-empty 16-key sub-tiles to obtain the 64-key tile max.
                float tile_tmax = -INFINITY;
                float last_x[8];
                int last_sub = -1;

#pragma nounroll
                for (int sub = 0; sub < kSubTiles; ++sub) {
                    const std::uint32_t sub_vmask = static_cast<std::uint32_t>((vmask64 >> (sub * 16)) & 0xFFFFu);
                    if (sub_vmask == 0u) {
                        continue;
                    }
                    const std::size_t sub_base = base64 + static_cast<std::size_t>(sub * kTR);
                    const int nrows =
                        static_cast<int>((k_idx - sub_base < static_cast<std::size_t>(kTR)) ? (k_idx - sub_base) : kTR);

                    // Stage 16 KV rows (4 rows per wave; temporal loads ONLY).
#pragma nounroll
                    for (int p = 0; p < 4; ++p) {
                        const int row = wave + p * 4;
                        const int slot = (row < nrows) ? __builtin_amdgcn_readfirstlane(slots_bm[sub_base + row]) : -1;
                        kv_src.template stage_row<false>(lds_k, row, lane, b, slot);
                    }
                    lds_barrier();

                    // S^T = K * Q^T over this wave's 128 latent columns.
                    v8f32 sp = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int ch = wave * 16 + hf * 8 + i;
                        const u32x4 kn_i = *reinterpret_cast<const u32x4*>(lds_k + koff(kq, ch));
                        sp = wmma_bf16(kn_i, qf[i], sp);
                    }

                    sbuf4[wave * 64 + lane] = make_float4(sp[0], sp[1], sp[2], sp[3]);
                    sbuf4[wave * 64 + 32 + lane] = make_float4(sp[4], sp[5], sp[6], sp[7]);
                    lds_barrier();

                    const float4 l0 = sbuf4[lane];
                    const float4 h0 = sbuf4[32 + lane];
                    last_x[0] = l0.x;
                    last_x[1] = l0.y;
                    last_x[2] = l0.z;
                    last_x[3] = l0.w;
                    last_x[4] = h0.x;
                    last_x[5] = h0.y;
                    last_x[6] = h0.z;
                    last_x[7] = h0.w;
#pragma unroll
                    for (int w = 1; w < 4; ++w) {
                        const float4 lw = sbuf4[w * 64 + lane];
                        const float4 hw = sbuf4[w * 64 + 32 + lane];
                        last_x[0] += lw.x;
                        last_x[1] += lw.y;
                        last_x[2] += lw.z;
                        last_x[3] += lw.w;
                        last_x[4] += hw.x;
                        last_x[5] += hw.y;
                        last_x[6] += hw.z;
                        last_x[7] += hw.w;
                    }

                    const std::uint32_t vm = sub_vmask >> (8 * hf);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const bool valid_e = ((vm >> e) & 1u) != 0u;
                        last_x[e] = valid_e ? (last_x[e] * scale_log2) : -INFINITY;
                        tile_tmax = fmaxf(tile_tmax, last_x[e]);
                    }
                    if (wave == 0 && sub < kSubTiles - 1) {
                        scores4[sub * 64 + lane] = make_float4(last_x[0], last_x[1], last_x[2], last_x[3]);
                        scores4[sub * 64 + 32 + lane] = make_float4(last_x[4], last_x[5], last_x[6], last_x[7]);
                    }
                    last_sub = sub;
                }

                // Online softmax update once per 64-slot tile (per-head scalar guard; full EXEC mask on WMMA).
                tile_tmax = fmaxf(tile_tmax, swap16_f32(tile_tmax));
                const bool has_score = (tile_tmax > -INFINITY);
                const float m_new = has_score ? fmaxf(mrun, tile_tmax) : mrun;
                const float alpha =
                    has_score ? ((mrun == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(mrun - m_new)) : 1.0f;
                den *= alpha;
                if (__builtin_amdgcn_ballot_w32(alpha != 1.0f) != 0u) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        o[j] *= alpha;
                    }
                }
                mrun = m_new;

                // Pass 2: Accumulate PV over all non-empty sub-tiles using the 64-slot running max mrun.
                // Step 0 reuses last_sub already staged in lds_k with last_x in registers; later steps re-stage
                // 0..last_sub-1.
#pragma nounroll
                for (int step = 0; step < kSubTiles; ++step) {
                    const int sub = (step == 0) ? last_sub : (step - 1);
                    if (step > 0 && sub >= last_sub) {
                        break;
                    }
                    const std::uint32_t sub_vmask = static_cast<std::uint32_t>((vmask64 >> (sub * 16)) & 0xFFFFu);
                    if (sub_vmask == 0u) {
                        continue;
                    }
                    if (step > 0) {
                        lds_barrier();
                        const std::size_t sub_base = base64 + static_cast<std::size_t>(sub * kTR);
                        const int nrows = static_cast<int>(
                            (k_idx - sub_base < static_cast<std::size_t>(kTR)) ? (k_idx - sub_base) : kTR);
#pragma nounroll
                        for (int p = 0; p < 4; ++p) {
                            const int row = wave + p * 4;
                            const int slot =
                                (row < nrows) ? __builtin_amdgcn_readfirstlane(slots_bm[sub_base + row]) : -1;
                            kv_src.template stage_row<false>(lds_k, row, lane, b, slot);
                        }
                        lds_barrier();

                        const float4 l = scores4[sub * 64 + lane];
                        const float4 h = scores4[sub * 64 + 32 + lane];
                        last_x[0] = l.x;
                        last_x[1] = l.y;
                        last_x[2] = l.z;
                        last_x[3] = l.w;
                        last_x[4] = h.x;
                        last_x[5] = h.y;
                        last_x[6] = h.z;
                        last_x[7] = h.w;
                    }

                    const std::uint32_t vm = sub_vmask >> (8 * hf);
                    float ps = 0.0f;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const bool valid_e = ((vm >> e) & 1u) != 0u;
                        const float p_val = (has_score && valid_e) ? __builtin_amdgcn_exp2f(last_x[e] - mrun) : 0.0f;
                        last_x[e] = p_val;
                        ps += p_val;
                    }
                    den += ps;

                    // BF16-rounded P against the 64-slot tile running max (kernels.py:165), while den sums F32 P.
                    u32x4 ph;
#pragma unroll
                    for (int q_idx = 0; q_idx < 4; ++q_idx) {
                        ph[q_idx] = bf16x2_pack_rne(last_x[2 * q_idx], last_x[2 * q_idx + 1]);
                    }

                    // O^T += K^T * P^T, loading K^T one j tile at a time from swizzled LDS.
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int ch = wave * 16 + 2 * j + half_col_chunk;
                        u32x4 kt_j;
#pragma unroll
                        for (int q_idx = 0; q_idx < 4; ++q_idx) {
                            const int r0 = 8 * hf + 2 * q_idx;
                            const int r1 = r0 + 1;
                            const std::uint32_t e0 =
                                *reinterpret_cast<const std::uint16_t*>(lds_k + koff(r0, ch) + elem_in_chunk * 2);
                            const std::uint32_t e1 =
                                *reinterpret_cast<const std::uint16_t*>(lds_k + koff(r1, ch) + elem_in_chunk * 2);
                            kt_j[q_idx] = e0 | (e1 << 16);
                        }
                        o[j] = wmma_bf16(kt_j, ph, o[j]);
                    }
                }
                lds_barrier();
            }

            const float den_tot = den + swap16_f32(den);
            if (hok) {
                std::uint16_t* o_base =
                    out + ((b * query_rows + m) * num_heads + hl) * kSparseAttnHeadDim + c0 + 8 * hf;
                if (den_tot > 0.0f && isfinite(mrun)) {
                    const float inv = compute_sink_inv_scale(mrun, den_tot, attn_sink[hl]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float vals[8];
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            vals[e] = o[j][e] * inv;
                        }
                        store_bf16x8(o_base + 16 * j, vals, out_aligned16);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        store_bf16x8_zero(o_base + 16 * j, out_aligned16);
                    }
                }
            }
        }
    }
}

template <typename KvSource>
void dispatch_kv_source(
    const std::uint16_t* q,
    KvSource kv_src,
    const float* attn_sink,
    const std::int32_t* topk_idxs,
    std::uint16_t* out,
    float* scratch,
    const SparseAttnValidatedSpec& spec,
    const SparseAttnLaunchConfig& config,
    float scale_log2,
    hipStream_t stream) {
    const dim3 grid(config.grid_x, config.grid_y, config.grid_z);
    const dim3 block(config.block_x);
    if (config.is_decode) {
        if (config.nsplit > 1u) {
            sparse_attn_decode_kernel<KvSource, true><<<grid, block, 0, stream>>>(
                q,
                kv_src,
                attn_sink,
                topk_idxs,
                out,
                scratch,
                spec.batch_size,
                spec.num_heads,
                spec.k_idx,
                scale_log2,
                config.nsplit);
            AMIOM_HIP_CHECK(hipGetLastError());
            const dim3 mgrid(config.merge_grid_x, config.merge_grid_y);
            const dim3 mblock(config.merge_block_x);
            sparse_attn_decode_merge_kernel<<<mgrid, mblock, 0, stream>>>(
                scratch, attn_sink, out, spec.batch_size, spec.num_heads, config.nsplit);
        } else {
            sparse_attn_decode_kernel<KvSource, false><<<grid, block, 0, stream>>>(
                q,
                kv_src,
                attn_sink,
                topk_idxs,
                out,
                nullptr,
                spec.batch_size,
                spec.num_heads,
                spec.k_idx,
                scale_log2,
                1u);
        }
    } else {
        sparse_attn_prefill_kernel<KvSource><<<grid, block, 0, stream>>>(
            q,
            kv_src,
            attn_sink,
            topk_idxs,
            out,
            spec.batch_size,
            spec.query_rows,
            spec.num_heads,
            spec.k_idx,
            scale_log2);
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace

void launch_sparse_attn_kernel(
    const void* q,
    const void* kv,
    const void* attn_sink,
    const void* topk_idxs,
    void* out,
    void* workspace,
    const SparseAttnValidatedSpec& spec,
    const SparseAttnLaunchConfig& config,
    float softmax_scale,
    hipStream_t stream) {
    if (spec.is_empty || config.grid_x == 0u || config.block_x == 0u) {
        return;
    }

    const auto* q_ptr = static_cast<const std::uint16_t*>(q);
    const auto* kv_ptr = static_cast<const std::uint8_t*>(kv);
    const auto* sink_ptr = static_cast<const float*>(attn_sink);
    const auto* idx_ptr = static_cast<const std::int32_t*>(topk_idxs);
    auto* out_ptr = static_cast<std::uint16_t*>(out);
    auto* scratch_ptr = static_cast<float*>(workspace);
    const float scale_log2 = softmax_scale * kLog2E;

    switch (spec.swa_encoding) {
        case KvEncoding::Bf16:
            dispatch_kv_source(
                q_ptr,
                SinglePoolSource<KvEncoding::Bf16>{kv_ptr, spec.n_swa},
                sink_ptr,
                idx_ptr,
                out_ptr,
                scratch_ptr,
                spec,
                config,
                scale_log2,
                stream);
            break;
        case KvEncoding::Fp4E4m3:
            dispatch_kv_source(
                q_ptr,
                SinglePoolSource<KvEncoding::Fp4E4m3>{kv_ptr, spec.n_swa},
                sink_ptr,
                idx_ptr,
                out_ptr,
                scratch_ptr,
                spec,
                config,
                scale_log2,
                stream);
            break;
        case KvEncoding::Fp8E8m0:
            dispatch_kv_source(
                q_ptr,
                SinglePoolSource<KvEncoding::Fp8E8m0>{kv_ptr, spec.n_swa},
                sink_ptr,
                idx_ptr,
                out_ptr,
                scratch_ptr,
                spec,
                config,
                scale_log2,
                stream);
            break;
        default: throw std::invalid_argument("amiom::ops::sparse_attn: unknown KvEncoding");
    }
}

void launch_sparse_attn_dual_kernel(
    const void* q,
    const void* swa_kv,
    const void* global_kv,
    const void* attn_sink,
    const void* topk_idxs,
    void* out,
    void* workspace,
    const SparseAttnValidatedSpec& spec,
    const SparseAttnLaunchConfig& config,
    float softmax_scale,
    hipStream_t stream) {
    if (spec.is_empty || config.grid_x == 0u || config.block_x == 0u) {
        return;
    }

    const auto* q_ptr = static_cast<const std::uint16_t*>(q);
    const auto* swa_ptr = static_cast<const std::uint8_t*>(swa_kv);
    const auto* glob_ptr = static_cast<const std::uint8_t*>(global_kv);
    const auto* sink_ptr = static_cast<const float*>(attn_sink);
    const auto* idx_ptr = static_cast<const std::int32_t*>(topk_idxs);
    auto* out_ptr = static_cast<std::uint16_t*>(out);
    auto* scratch_ptr = static_cast<float*>(workspace);
    const float scale_log2 = softmax_scale * kLog2E;

    if (spec.swa_encoding == KvEncoding::Fp8E8m0 && spec.global_encoding == KvEncoding::Fp4E4m3) {
        dispatch_kv_source(
            q_ptr,
            DualPoolSource<KvEncoding::Fp8E8m0, KvEncoding::Fp4E4m3>{
                swa_ptr, glob_ptr, spec.n_swa, spec.n_global, spec.window_offset},
            sink_ptr,
            idx_ptr,
            out_ptr,
            scratch_ptr,
            spec,
            config,
            scale_log2,
            stream);
    } else if (spec.swa_encoding == KvEncoding::Bf16 && spec.global_encoding == KvEncoding::Bf16) {
        dispatch_kv_source(
            q_ptr,
            DualPoolSource<KvEncoding::Bf16, KvEncoding::Bf16>{
                swa_ptr, glob_ptr, spec.n_swa, spec.n_global, spec.window_offset},
            sink_ptr,
            idx_ptr,
            out_ptr,
            scratch_ptr,
            spec,
            config,
            scale_log2,
            stream);
    } else {
        dispatch_kv_source(
            q_ptr,
            RuntimeDualPoolSource{
                swa_ptr,
                glob_ptr,
                spec.n_swa,
                spec.n_global,
                spec.window_offset,
                spec.swa_encoding,
                spec.global_encoding},
            sink_ptr,
            idx_ptr,
            out_ptr,
            scratch_ptr,
            spec,
            config,
            scale_log2,
            stream);
    }
}

}  // namespace amiom::ops::detail
