// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>

#include "amiom/error.hpp"
#include "ops/indexer_score/indexer_score_detail.hpp"

// Local gfx1201 (RDNA4) Wave32 helpers (zero sibling op header dependencies).
#define R4D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

namespace amiom::ops::detail {

namespace {

using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
using u32x4_a4 = unsigned int __attribute__((ext_vector_type(4), aligned(4)));
using u16x8_a2 = unsigned short __attribute__((ext_vector_type(8), aligned(2)));
using f2v = float __attribute__((ext_vector_type(2)));
using v8f = float __attribute__((ext_vector_type(8)));
#if defined(__HIP_DEVICE_COMPILE__)
using v8bf = __bf16 __attribute__((ext_vector_type(8)));
#endif

template <typename T>
using GlobalPtr = __attribute__((address_space(1))) const T*;

template <typename T>
using ConstPtr = __attribute__((address_space(4))) const T*;

template <typename T>
__device__ __forceinline__ GlobalPtr<T> as_global(const void* ptr) {
    return (GlobalPtr<T>)ptr;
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

__device__ __forceinline__ std::uint32_t swap16_u32(std::uint32_t v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<std::uint32_t>(
        __builtin_amdgcn_permlanex16(static_cast<int>(v), static_cast<int>(v), 0x76543210u, 0xFEDCBA98u, false, false));
#else
    return v;
#endif
}

__device__ __forceinline__ float swap16_f32(float v) { return __uint_as_float(swap16_u32(__float_as_uint(v))); }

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

template <int N>
__device__ __forceinline__ float xor_lane_f32(float v) {
    static_assert(N == 1 || N == 2 || N == 4 || N == 8, "N must be 1, 2, 4, or 8");
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(
        static_cast<std::uint32_t>(
            __builtin_amdgcn_update_dpp(0, static_cast<int>(__float_as_uint(v)), 0x160 | N, 0xF, 0xF, true)));
#else
    return v;
#endif
}

__device__ __forceinline__ float bf16_bits_to_f32(std::uint16_t h) {
    return __uint_as_float(static_cast<std::uint32_t>(h) << 16);
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_bits(float f) {
    const std::uint32_t u = __float_as_uint(f);
    const std::uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    const std::uint32_t q = u | 0x00400000u;
    return static_cast<std::uint16_t>(((f != f) ? q : r) >> 16);
}

__device__ __forceinline__ float ue8m0_to_f32(std::uint8_t s) {
    std::uint32_t bits = static_cast<std::uint32_t>(s) << 23;
    bits = (s == 0u) ? 0x00400000u : bits;
    bits = (s == 255u) ? 0x7FC00000u : bits;
    return __uint_as_float(bits);
}

template <bool Hi>
__device__ __forceinline__ f2v e4m3_pk_to_f32(std::uint32_t word) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_cvt_pk_f32_fp8)
    return __builtin_amdgcn_cvt_pk_f32_fp8(word, Hi);
#else
    constexpr std::uint32_t kShift = Hi ? 16u : 0u;
    auto one = [](std::uint32_t b) -> float {
        const std::uint32_t sign = (b & 0x80u) << 24;
        const std::uint32_t ex = (b >> 3) & 0x0Fu;
        const std::uint32_t mn = b & 0x07u;
        const float nrm = __uint_as_float(((ex + 120u) << 23) | (mn << 20));
        const float sub = static_cast<float>(mn) * (1.0f / 512.0f);
        return __uint_as_float(__float_as_uint(ex ? nrm : sub) | sign);
    };
    f2v r;
    r[0] = one((word >> kShift) & 0xFFu);
    r[1] = one((word >> (kShift + 8u)) & 0xFFu);
    return r;
#endif
}

// Unpacks 8 adjacent low-nibble-first E2M1 FP4 codes into 8 exact BF16 values (u32x4).
__device__ __forceinline__ u32x4 unpack_e2m1x8_to_bf16x8(std::uint32_t wv) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr std::uint32_t kLut0 = 0x3C383000u;
    constexpr std::uint32_t kLut1 = 0x4C484440u;
    const std::uint32_t ev = wv & 0x0F0F0F0Fu;
    const std::uint32_t od = (wv >> 4) & 0x0F0F0F0Fu;
    const std::uint32_t be = __builtin_amdgcn_perm(kLut1, kLut0, ev & 0x07070707u) | ((ev & 0x08080808u) << 4);
    const std::uint32_t bo = __builtin_amdgcn_perm(kLut1, kLut0, od & 0x07070707u) | ((od & 0x08080808u) << 4);
    const std::uint32_t p0 = __builtin_amdgcn_perm(bo, be, 0x05010400u);
    const std::uint32_t p1 = __builtin_amdgcn_perm(bo, be, 0x07030602u);

    const f2v f0 = e4m3_pk_to_f32<false>(p0);
    const f2v f1 = e4m3_pk_to_f32<true>(p0);
    const f2v f2 = e4m3_pk_to_f32<false>(p1);
    const f2v f3 = e4m3_pk_to_f32<true>(p1);

    // Every E2M1 value is exact in BF16 (low 16 F32 mantissa bits are 0).
    return u32x4{
        __builtin_amdgcn_perm(__float_as_uint(f0[1]), __float_as_uint(f0[0]), 0x07060302u),
        __builtin_amdgcn_perm(__float_as_uint(f1[1]), __float_as_uint(f1[0]), 0x07060302u),
        __builtin_amdgcn_perm(__float_as_uint(f2[1]), __float_as_uint(f2[0]), 0x07060302u),
        __builtin_amdgcn_perm(__float_as_uint(f3[1]), __float_as_uint(f3[0]), 0x07060302u),
    };
#else
    (void)wv;
    return u32x4{0u, 0u, 0u, 0u};
#endif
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

template <bool UseNt>
__device__ __forceinline__ u32x4 load_u32x4_a4(const void* ptr) {
    const GlobalPtr<u32x4_a4> p = as_global<u32x4_a4>(ptr);
    u32x4_a4 v;
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (UseNt) {
        v = __builtin_nontemporal_load(p);
    } else {
        v = *p;
    }
#else
    v = *p;
#endif
    return u32x4{v[0], v[1], v[2], v[3]};
}

template <bool UseNt>
__device__ __forceinline__ std::uint32_t load_u32_g(const void* ptr) {
    const GlobalPtr<std::uint32_t> p = as_global<std::uint32_t>(ptr);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (UseNt) {
        return __builtin_nontemporal_load(p);
    }
#endif
    return *p;
}

template <bool UseNt>
__device__ __forceinline__ u32x4 load_bf16x8(const std::uint16_t* ptr, bool aligned4) {
    if (aligned4) {
        return load_u32x4_a4<UseNt>(ptr);
    }
    const GlobalPtr<u16x8_a2> p = as_global<u16x8_a2>(ptr);
    const u16x8_a2 v = *p;
    return u32x4{
        static_cast<std::uint32_t>(v[0]) | (static_cast<std::uint32_t>(v[1]) << 16),
        static_cast<std::uint32_t>(v[2]) | (static_cast<std::uint32_t>(v[3]) << 16),
        static_cast<std::uint32_t>(v[4]) | (static_cast<std::uint32_t>(v[5]) << 16),
        static_cast<std::uint32_t>(v[6]) | (static_cast<std::uint32_t>(v[7]) << 16),
    };
}

__device__ __forceinline__ void compute_row_bounds(
    std::size_t m, const IndexerScoreKernelArgs& args, std::int64_t& base_out, std::int64_t& reach_out) {
    const std::int64_t base = (args.k_start != nullptr) ? static_cast<std::int64_t>(args.k_start[m]) : 0;
    base_out = base;
    const std::int64_t k_total = static_cast<std::int64_t>(args.k_total);
    if (base < 0 || base >= k_total) {
        reach_out = 0;
        return;
    }
    const std::int64_t avail = k_total - base;
    const std::int64_t out_cols = static_cast<std::int64_t>(args.out_cols);
    const std::int64_t max_reach = (avail < out_cols) ? avail : out_cols;
    std::int64_t raw_reach = out_cols;
    if (args.k_len != nullptr) {
        raw_reach = static_cast<std::int64_t>(args.k_len[m]);
    } else if (args.pos != nullptr) {
        const std::int64_t p = static_cast<std::int64_t>(args.pos[m]);
        raw_reach = (p >= 0) ? ((p + 1) / static_cast<std::int64_t>(args.compress_ratio)) : 0;
    }
    if (raw_reach < 0) {
        reach_out = 0;
    } else if (raw_reach > max_reach) {
        reach_out = max_reach;
    } else {
        reach_out = raw_reach;
    }
}

__device__ __forceinline__ float load_weight_f32(
    const void* weights_base, std::size_t row, int head, bool w_is_f32, float weight_scale) {
    const std::size_t row_off = row * kIndexNumHeads;
    const float w = w_is_f32 ? make_wave_uniform_const_ptr(static_cast<const float*>(weights_base) + row_off)[head]
                             : bf16_bits_to_f32(make_wave_uniform_const_ptr(
                                   static_cast<const std::uint16_t*>(weights_base) + row_off)[head]);
    return w * weight_scale;
}

__device__ __forceinline__ bool wave_any(bool pred) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_ballot_w32(pred) != 0u;
#else
    return pred;
#endif
}

__device__ __forceinline__ void atomic_max_f32(float* addr, float val) {
    auto* uaddr = reinterpret_cast<unsigned int*>(addr);
    unsigned int old = *uaddr;
    while (__uint_as_float(old) < val) {
        const unsigned int expected = old;
        old = atomicCAS(uaddr, expected, __float_as_uint(val));
        if (old == expected) {
            break;
        }
    }
}

__device__ __forceinline__ bool is_col_masked_in(
    const std::uint32_t* candidate_mask, std::size_t mask_row_off, std::size_t j, std::size_t block_size) {
    if (candidate_mask == nullptr) {
        return true;
    }
    const std::size_t blk = (block_size == kIndexCandidateBlockSize) ? (j >> 3) : (j / block_size);
    const std::uint32_t word = make_wave_uniform_const_ptr(candidate_mask + mask_row_off)[blk >> 5];
    return ((word >> (blk & 31u)) & 1u) != 0u;
}

__device__ __forceinline__ void store_fast_block_max_neginf(
    float* block_max_out, std::size_t bmax_row_off, std::size_t num_blocks, std::size_t j0, int hf, int l16) {
    if (hf == 0 && (l16 == 0 || l16 == 8)) {
        const std::size_t blk = (j0 + static_cast<std::size_t>(l16)) >> 3;
        if (blk < num_blocks) {
            block_max_out[bmax_row_off + blk] = -std::numeric_limits<float>::infinity();
        }
    }
}

__device__ __forceinline__ void store_score(void* out_base, std::size_t idx, float score, bool out_is_f32) {
    if (out_is_f32) {
        static_cast<float*>(out_base)[idx] = score;
    } else {
        static_cast<std::uint16_t*>(out_base)[idx] = f32_to_bf16_bits(score);
    }
}

__device__ __forceinline__ void store_tile16_neginf(
    const IndexerScoreKernelArgs& args,
    std::size_t out_row_off,
    std::size_t bmax_row_off,
    std::size_t j0,
    std::size_t j,
    bool in_cols,
    bool out_is_f32,
    bool fast_block_max,
    int hf,
    int l16) {
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    if (hf == 0 && in_cols) {
        store_score(args.out, out_row_off + j, kNegInf, out_is_f32);
    }
    if (fast_block_max) {
        store_fast_block_max_neginf(args.block_max_out, bmax_row_off, args.num_blocks, j0, hf, l16);
    }
}

__device__ __forceinline__ void load_q_and_weights(
    const IndexerScoreKernelArgs& args,
    std::size_t m,
    bool w_is_f32,
    int hf,
    int l16,
    u32x4 (&qf)[2][8],
    float (&w0)[8],
    float (&w1)[8]) {
    const std::uint16_t* q_row = static_cast<const std::uint16_t*>(args.q) + m * kIndexNumHeads * kIndexHeadDim;
    const bool q_aligned4 = (reinterpret_cast<std::uintptr_t>(q_row) & 3u) == 0u;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const std::uint16_t* qp = q_row + static_cast<std::size_t>(t * 16 + l16) * kIndexHeadDim + 8 * hf;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            qf[t][s] = load_bf16x8<false>(qp + 16 * s, q_aligned4);
        }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        w0[e] = load_weight_f32(args.weights, m, 8 * hf + e, w_is_f32, args.weight_scale);
        w1[e] = load_weight_f32(args.weights, m, 16 + 8 * hf + e, w_is_f32, args.weight_scale);
    }
}

__device__ __forceinline__ float reduce_heads_f32(
    const v8f& d0, const v8f& d1, const float (&w0)[8], const float (&w1)[8]) {
    float acc = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        acc = fmaf(w0[e], fmaxf(0.0f, d0[e]), acc);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        acc = fmaf(w1[e], fmaxf(0.0f, d1[e]), acc);
    }
    return acc + swap16_f32(acc);
}

__device__ __forceinline__ void store_tile16_block_max(
    const IndexerScoreKernelArgs& args,
    std::size_t bmax_row_off,
    std::size_t j0,
    std::size_t j,
    bool in_cols,
    bool active,
    float final_score,
    bool fast_block_max,
    int hf,
    int l16) {
    if (args.block_max_out == nullptr) {
        return;
    }
    if (fast_block_max) {
        float bmax = in_cols ? final_score : -std::numeric_limits<float>::infinity();
        bmax = fmaxf(bmax, xor_lane_f32<4>(bmax));
        bmax = fmaxf(bmax, xor_lane_f32<2>(bmax));
        bmax = fmaxf(bmax, xor_lane_f32<1>(bmax));
        if (hf == 0 && (l16 == 0 || l16 == 8)) {
            const std::size_t blk = (j0 + static_cast<std::size_t>(l16)) >> 3;
            if (blk < args.num_blocks) {
                args.block_max_out[bmax_row_off + blk] = bmax;
            }
        }
    } else if (hf == 0 && active) {
        const std::size_t blk = j / args.block_size;
        atomic_max_f32(args.block_max_out + bmax_row_off + blk, final_score);
    }
}

__global__ __launch_bounds__(256) void fill_neginf_kernel(float* dst, std::size_t count) {
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
                         static_cast<std::size_t>(threadIdx.x);
         i < count;
         i += stride) {
        dst[i] = kNegInf;
    }
}

// Compute 32-head score for 16 keys (one per lane & 15) from preloaded Q and weights.
template <bool IsFp4, bool UseNtK>
__device__ __forceinline__ float compute_tile16_score(
    const u32x4 (&qf)[2][8],
    const float (&w0)[8],
    const float (&w1)[8],
    const void* k_base,
    bool k_aligned4,
    std::int64_t base,
    std::size_t j,
    bool active,
    int hf) {
    v8f d0 = v8f_zero();
    v8f d1 = v8f_zero();

    if constexpr (IsFp4) {
        u32x4 v0 = u32x4{0u, 0u, 0u, 0u};
        u32x4 v1 = u32x4{0u, 0u, 0u, 0u};
        std::uint32_t s4 = 0u;
        if (active) {
            const auto* k_row = static_cast<const std::uint8_t*>(k_base) +
                                static_cast<std::size_t>(base + static_cast<std::int64_t>(j)) * kIndexerKFp4RowBytes;
            const std::size_t byte_off = static_cast<std::size_t>(hf) * 32u;
            v0 = load_u32x4_a4<UseNtK>(k_row + byte_off);
            v1 = load_u32x4_a4<UseNtK>(k_row + byte_off + 16u);
            if (hf == 0) {
                s4 = load_u32_g<UseNtK>(k_row + 64u);
            }
        }
        const std::uint32_t s4_other = swap16_u32(s4);
        s4 = (hf == 0) ? s4 : s4_other;

        const std::uint32_t x0 = swap16_u32(hf == 0 ? v0[1] : v0[0]);
        const std::uint32_t x1 = swap16_u32(hf == 0 ? v0[3] : v0[2]);
        const std::uint32_t x2 = swap16_u32(hf == 0 ? v1[1] : v1[0]);
        const std::uint32_t x3 = swap16_u32(hf == 0 ? v1[3] : v1[2]);

        const std::uint32_t grp_w[4][2] = {
            {(hf == 0) ? v0[0] : x0, (hf == 0) ? v0[2] : x1},
            {(hf == 0) ? v1[0] : x2, (hf == 0) ? v1[2] : x3},
            {(hf == 0) ? x0 : v0[1], (hf == 0) ? x1 : v0[3]},
            {(hf == 0) ? x2 : v1[1], (hf == 0) ? x3 : v1[3]},
        };

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const u32x4 kb0 = unpack_e2m1x8_to_bf16x8(grp_w[g][0]);
            const u32x4 kb1 = unpack_e2m1x8_to_bf16x8(grp_w[g][1]);
            v8f p0 = wmma_bf16(qf[0][2 * g], kb0, v8f_zero());
            p0 = wmma_bf16(qf[0][2 * g + 1], kb1, p0);
            v8f p1 = wmma_bf16(qf[1][2 * g], kb0, v8f_zero());
            p1 = wmma_bf16(qf[1][2 * g + 1], kb1, p1);
            const float sc = ue8m0_to_f32(static_cast<std::uint8_t>(s4 >> (8 * g)));
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                d0[e] = fmaf(p0[e], sc, d0[e]);
                d1[e] = fmaf(p1[e], sc, d1[e]);
            }
        }
    } else {
        const std::uint16_t* k_row =
            active ? (static_cast<const std::uint16_t*>(k_base) +
                      static_cast<std::size_t>(base + static_cast<std::int64_t>(j)) * kIndexHeadDim + 8 * hf)
                   : nullptr;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const u32x4 kb = active ? load_bf16x8<UseNtK>(k_row + 16 * s, k_aligned4) : u32x4{0u, 0u, 0u, 0u};
            d0 = wmma_bf16(qf[0][s], kb, d0);
            d1 = wmma_bf16(qf[1][s], kb, d1);
        }
    }

    return reduce_heads_f32(d0, d1, w0, w1);
}

template <bool IsFp4, bool UseNtK>
__global__ __launch_bounds__(kIndexerDecodeThreads)
    R4D_WAVES(4) void indexer_score_decode_kernel(IndexerScoreKernelArgs args) {
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int hf = lane >> 4;
    const int l16 = lane & 15;
    const int wave =
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_readfirstlane(tid >> 5);
#else
        (tid >> 5);
#endif

    const std::size_t m = static_cast<std::size_t>(blockIdx.y);
    if (m >= args.rows) {
        return;
    }

    std::int64_t base = 0;
    std::int64_t reach = 0;
    compute_row_bounds(m, args, base, reach);

    const bool w_is_f32 = (args.weights_dtype == DataType::F32);
    const bool out_is_f32 = (args.out_dtype == DataType::F32);
    const bool k_aligned4 = (reinterpret_cast<std::uintptr_t>(args.k) & 3u) == 0u;

    u32x4 qf[2][8];
    float w0[8];
    float w1[8];
    bool q_loaded = false;

    const std::size_t out_row_off = m * args.out_cols;
    const std::size_t mask_row_off = m * args.mask_words;
    const std::size_t bmax_row_off = m * args.num_blocks;
    const bool fast_block_max = (args.block_max_out != nullptr) && (args.block_size == kIndexCandidateBlockSize);
    const std::size_t grid_stride = static_cast<std::size_t>(gridDim.x) * kIndexerDecodeColsPerCta;
    for (std::size_t col_base = static_cast<std::size_t>(blockIdx.x) * kIndexerDecodeColsPerCta;
         col_base < args.out_cols;
         col_base += grid_stride) {
        const std::size_t j0 = col_base + static_cast<std::size_t>(wave) * 16u;
        if (j0 >= args.out_cols) {
            continue;
        }
        const std::size_t j = j0 + static_cast<std::size_t>(l16);
        const bool in_cols = j < args.out_cols;

        if (static_cast<std::int64_t>(j0) >= reach) {
            store_tile16_neginf(args, out_row_off, bmax_row_off, j0, j, in_cols, out_is_f32, fast_block_max, hf, l16);
            continue;
        }

        const bool active = in_cols && (static_cast<std::int64_t>(j) < reach) &&
                            is_col_masked_in(args.candidate_mask, mask_row_off, j, args.block_size);
        if (!wave_any(active)) {
            store_tile16_neginf(args, out_row_off, bmax_row_off, j0, j, in_cols, out_is_f32, fast_block_max, hf, l16);
            continue;
        }

        if (!q_loaded) {
            load_q_and_weights(args, m, w_is_f32, hf, l16, qf, w0, w1);
            q_loaded = true;
        }

        const float score = compute_tile16_score<IsFp4, UseNtK>(qf, w0, w1, args.k, k_aligned4, base, j, active, hf);
        const float final_score = active ? score : kNegInf;
        if (hf == 0 && in_cols) {
            store_score(args.out, out_row_off + j, final_score, out_is_f32);
        }
        store_tile16_block_max(args, bmax_row_off, j0, j, in_cols, active, final_score, fast_block_max, hf, l16);
    }
}

template <bool IsFp4>
__global__ __launch_bounds__(kIndexerPrefillThreads)
    R4D_WAVES(4) void indexer_score_prefill_kernel(IndexerScoreKernelArgs args) {
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    __shared__ u32x4 s_k[8][32];
    __shared__ std::uint32_t s_scales[16];
    __shared__ std::int64_t s_bases[kIndexerPrefillRowsPerCta];
    __shared__ std::int64_t s_reaches[kIndexerPrefillRowsPerCta];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int hf = lane >> 4;
    const int l16 = lane & 15;
    const int wave =
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_readfirstlane(tid >> 5);
#else
        (tid >> 5);
#endif

    const bool w_is_f32 = (args.weights_dtype == DataType::F32);
    const bool out_is_f32 = (args.out_dtype == DataType::F32);
    const bool k_aligned4 = (reinterpret_cast<std::uintptr_t>(args.k) & 3u) == 0u;
    const bool fast_block_max = (args.block_max_out != nullptr) && (args.block_size == kIndexCandidateBlockSize);

    const std::size_t row_stride = static_cast<std::size_t>(gridDim.y) * kIndexerPrefillRowsPerCta;
    const std::size_t col_stride = static_cast<std::size_t>(gridDim.x) * kIndexerPrefillColsPerCta;

    for (std::size_t m_base = static_cast<std::size_t>(blockIdx.y) * kIndexerPrefillRowsPerCta; m_base < args.rows;
         m_base += row_stride) {
        const std::size_t m = m_base + static_cast<std::size_t>(wave);
        const bool row_valid = m < args.rows;

        std::int64_t base = 0;
        std::int64_t reach = 0;
        if (row_valid) {
            compute_row_bounds(m, args, base, reach);
        }
        if (lane == 0) {
            s_bases[wave] = base;
            s_reaches[wave] = row_valid ? reach : 0;
        }
        lds_barrier();

        std::int64_t common_base = 0;
        std::int64_t cta_max_reach = 0;
        bool has_any_reach = false;
        bool shared_k = true;
#pragma unroll
        for (std::uint32_t r = 0u; r < kIndexerPrefillRowsPerCta; ++r) {
            const std::int64_t rr = s_reaches[r];
            if (rr > 0) {
                if (!has_any_reach) {
                    common_base = s_bases[r];
                    has_any_reach = true;
                } else if (s_bases[r] != common_base) {
                    shared_k = false;
                }
                if (rr > cta_max_reach) {
                    cta_max_reach = rr;
                }
            }
        }

        u32x4 qf[2][8];
        float w0[8];
        float w1[8];
        if (row_valid && reach > 0) {
            load_q_and_weights(args, m, w_is_f32, hf, l16, qf, w0, w1);
        }

        const std::size_t out_row_off = m * args.out_cols;
        const std::size_t mask_row_off = m * args.mask_words;
        const std::size_t bmax_row_off = m * args.num_blocks;

        for (std::size_t col_base = static_cast<std::size_t>(blockIdx.x) * kIndexerPrefillColsPerCta;
             col_base < args.out_cols;
             col_base += col_stride) {
            const std::size_t col_end = (col_base + kIndexerPrefillColsPerCta < args.out_cols)
                                            ? (col_base + kIndexerPrefillColsPerCta)
                                            : args.out_cols;

            if (shared_k) {
                for (std::size_t j0 = col_base; j0 < col_end; j0 += 16u) {
                    const std::size_t j = j0 + static_cast<std::size_t>(l16);
                    const bool in_cols = j < args.out_cols;

                    if (static_cast<std::int64_t>(j0) >= cta_max_reach) {
                        if (row_valid) {
                            store_tile16_neginf(
                                args, out_row_off, bmax_row_off, j0, j, in_cols, out_is_f32, fast_block_max, hf, l16);
                        }
                        continue;
                    }

                    // Cooperatively load & unpack 16 keys into LDS across all 8 waves (256 threads -> 8x32 slots).
                    const bool load_valid = static_cast<std::int64_t>(j) < cta_max_reach;
                    if constexpr (IsFp4) {
                        u32x4 unpacked = u32x4{0u, 0u, 0u, 0u};
                        if (load_valid) {
                            const auto* k_row = static_cast<const std::uint8_t*>(args.k) +
                                                static_cast<std::size_t>(common_base + static_cast<std::int64_t>(j)) *
                                                    kIndexerKFp4RowBytes;
                            const std::uint32_t wv = load_u32_g<false>(
                                k_row + static_cast<std::size_t>(wave) * 8u + static_cast<std::size_t>(hf) * 4u);
                            unpacked = unpack_e2m1x8_to_bf16x8(wv);
                            if (wave == 0 && hf == 0) {
                                s_scales[l16] = load_u32_g<false>(k_row + 64u);
                            }
                        } else if (wave == 0 && hf == 0) {
                            s_scales[l16] = 0u;
                        }
                        s_k[wave][lane] = unpacked;
                    } else {
                        u32x4 loaded = u32x4{0u, 0u, 0u, 0u};
                        if (load_valid) {
                            const std::uint16_t* k_row =
                                static_cast<const std::uint16_t*>(args.k) +
                                static_cast<std::size_t>(common_base + static_cast<std::int64_t>(j)) * kIndexHeadDim;
                            loaded = load_bf16x8<false>(
                                k_row + static_cast<std::size_t>(wave) * 16u + static_cast<std::size_t>(hf) * 8u,
                                k_aligned4);
                        }
                        s_k[wave][lane] = loaded;
                    }
                    lds_barrier();

                    if (row_valid) {
                        const bool active = in_cols && (static_cast<std::int64_t>(j) < reach) &&
                                            is_col_masked_in(args.candidate_mask, mask_row_off, j, args.block_size);
                        if (!wave_any(active)) {
                            store_tile16_neginf(
                                args, out_row_off, bmax_row_off, j0, j, in_cols, out_is_f32, fast_block_max, hf, l16);
                        } else {
                            v8f d0 = v8f_zero();
                            v8f d1 = v8f_zero();
                            if constexpr (IsFp4) {
                                const std::uint32_t s4 = s_scales[l16];
#pragma unroll
                                for (int g = 0; g < 4; ++g) {
                                    const u32x4 kb0 = s_k[2 * g][lane];
                                    const u32x4 kb1 = s_k[2 * g + 1][lane];
                                    v8f p0 = wmma_bf16(qf[0][2 * g], kb0, v8f_zero());
                                    p0 = wmma_bf16(qf[0][2 * g + 1], kb1, p0);
                                    v8f p1 = wmma_bf16(qf[1][2 * g], kb0, v8f_zero());
                                    p1 = wmma_bf16(qf[1][2 * g + 1], kb1, p1);
                                    const float sc = ue8m0_to_f32(static_cast<std::uint8_t>(s4 >> (8 * g)));
#pragma unroll
                                    for (int e = 0; e < 8; ++e) {
                                        d0[e] = fmaf(p0[e], sc, d0[e]);
                                        d1[e] = fmaf(p1[e], sc, d1[e]);
                                    }
                                }
                            } else {
#pragma unroll
                                for (int s = 0; s < 8; ++s) {
                                    const u32x4 kb = s_k[s][lane];
                                    d0 = wmma_bf16(qf[0][s], kb, d0);
                                    d1 = wmma_bf16(qf[1][s], kb, d1);
                                }
                            }

                            const float score = reduce_heads_f32(d0, d1, w0, w1);
                            const float final_score = active ? score : kNegInf;
                            if (hf == 0 && in_cols) {
                                store_score(args.out, out_row_off + j, final_score, out_is_f32);
                            }
                            store_tile16_block_max(
                                args, bmax_row_off, j0, j, in_cols, active, final_score, fast_block_max, hf, l16);
                        }
                    }
                    lds_barrier();
                }
            } else if (row_valid) {
                for (std::size_t j0 = col_base; j0 < col_end; j0 += 16u) {
                    const std::size_t j = j0 + static_cast<std::size_t>(l16);
                    const bool in_cols = j < args.out_cols;
                    if (static_cast<std::int64_t>(j0) >= reach) {
                        store_tile16_neginf(
                            args, out_row_off, bmax_row_off, j0, j, in_cols, out_is_f32, fast_block_max, hf, l16);
                        continue;
                    }
                    const bool active = in_cols && (static_cast<std::int64_t>(j) < reach) &&
                                        is_col_masked_in(args.candidate_mask, mask_row_off, j, args.block_size);
                    if (!wave_any(active)) {
                        store_tile16_neginf(
                            args, out_row_off, bmax_row_off, j0, j, in_cols, out_is_f32, fast_block_max, hf, l16);
                        continue;
                    }
                    const float score =
                        compute_tile16_score<IsFp4, false>(qf, w0, w1, args.k, k_aligned4, base, j, active, hf);
                    const float final_score = active ? score : kNegInf;
                    if (hf == 0 && in_cols) {
                        store_score(args.out, out_row_off + j, final_score, out_is_f32);
                    }
                    store_tile16_block_max(
                        args, bmax_row_off, j0, j, in_cols, active, final_score, fast_block_max, hf, l16);
                }
            }
        }
        lds_barrier();
    }
}

}  // namespace

void launch_indexer_score_kernel(
    const IndexerScoreKernelArgs& args, IndexerScoreLaunchConfig config, hipStream_t stream) {
    if (config.kind == IndexerKernelKind::Empty) {
        return;
    }

    if (args.block_max_out != nullptr && !config.fast_block_max) {
        const std::size_t total_blocks = args.rows * args.num_blocks;
        if (total_blocks > 0u) {
            constexpr std::uint32_t kFillThreads = 256u;
            const std::size_t needed = (total_blocks - 1u) / kFillThreads + 1u;
            const std::uint32_t fill_grid = (needed > static_cast<std::size_t>(kMaxIndexerGridX))
                                                ? kMaxIndexerGridX
                                                : static_cast<std::uint32_t>(needed);
            fill_neginf_kernel<<<fill_grid, kFillThreads, 0, stream>>>(args.block_max_out, total_blocks);
            AMIOM_HIP_CHECK(hipGetLastError());
        }
    }

    if (config.kind == IndexerKernelKind::Decode) {
        const dim3 grid(config.grid_x, config.grid_y, 1u);
        const dim3 block(config.block_x, 1u, 1u);
        const bool is_fp4 = (args.key_kind == IndexerKeyKind::Fp4E8m0);
        if (is_fp4) {
            if (config.use_nt_k) {
                indexer_score_decode_kernel<true, true><<<grid, block, 0, stream>>>(args);
            } else {
                indexer_score_decode_kernel<true, false><<<grid, block, 0, stream>>>(args);
            }
        } else {
            if (config.use_nt_k) {
                indexer_score_decode_kernel<false, true><<<grid, block, 0, stream>>>(args);
            } else {
                indexer_score_decode_kernel<false, false><<<grid, block, 0, stream>>>(args);
            }
        }
        AMIOM_HIP_CHECK(hipGetLastError());
        return;
    }

    const dim3 grid(config.grid_x, config.grid_y, 1u);
    const dim3 block(config.block_x, 1u, 1u);
    if (args.key_kind == IndexerKeyKind::Fp4E8m0) {
        indexer_score_prefill_kernel<true><<<grid, block, 0, stream>>>(args);
    } else {
        indexer_score_prefill_kernel<false><<<grid, block, 0, stream>>>(args);
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace amiom::ops::detail
