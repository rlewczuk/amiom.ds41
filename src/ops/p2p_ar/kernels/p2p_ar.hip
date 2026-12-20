// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "ops/p2p_ar/p2p_ar_detail.hpp"

namespace amiom::ops::detail {

namespace {

// Local gfx1201 (RDNA4) helpers (zero sibling op header dependencies).
#define R4D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

using u32x4 = unsigned int __attribute__((ext_vector_type(4)));

#ifdef __HIP_DEVICE_COMPILE__
#define P2P_GLOBAL __attribute__((address_space(1)))
#define P2P_CONST __attribute__((address_space(4)))
#else
#define P2P_GLOBAL
#define P2P_CONST
#endif

template <class T>
__device__ __forceinline__ const P2P_GLOBAL T* as_global(const T* p) {
    return (const P2P_GLOBAL T*)p;
}

template <class T>
__device__ __forceinline__ P2P_GLOBAL T* as_global_mut(T* p) {
    return (P2P_GLOBAL T*)p;
}

template <class T>
const __device__ __forceinline__ P2P_CONST T* uniform_const(const T* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    const auto u = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p));
    const auto lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u)));
    const auto hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u >> 32u)));
    const auto* up =
        reinterpret_cast<const T*>(static_cast<std::uintptr_t>((static_cast<std::uint64_t>(hi) << 32u) | lo));
    return (const P2P_CONST T*)up;
#else
    return (const P2P_CONST T*)p;
#endif
}

__device__ __forceinline__ float bf16_u16_to_f32(std::uint16_t bits) {
    return __uint_as_float(static_cast<std::uint32_t>(bits) << 16u);
}

__device__ __forceinline__ float bf16w_lo(std::uint32_t w) { return __uint_as_float(w << 16u); }
__device__ __forceinline__ float bf16w_hi(std::uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

// NaN-safe RNE float -> BF16 (high 16 bits of returned u32), matching include/amiom/bf16.hpp.
__device__ __forceinline__ std::uint32_t f32_to_bf16_hi_rne(float f) {
    const std::uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return u | 0x00400000u;
    }
    return u + 0x7FFFu + ((u >> 16u) & 1u);
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_rne(float f) {
    return static_cast<std::uint16_t>(f32_to_bf16_hi_rne(f) >> 16u);
}

__device__ __forceinline__ std::uint32_t bf16_pack_pair(float lo, float hi) {
    return __builtin_amdgcn_perm(f32_to_bf16_hi_rne(hi), f32_to_bf16_hi_rne(lo), 0x07060302u);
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

template <std::uint32_t kWaves>
__device__ __forceinline__ float block_sum(float v, float (&smem)[kWaves], std::uint32_t lane, std::uint32_t wave) {
    v = wave_sum(v);
    if constexpr (kWaves == 1u) {
        return v;
    } else {
        if (lane == 0u) {
            smem[wave] = v;
        }
        lds_barrier();
        float total = 0.0f;
#pragma unroll
        for (std::uint32_t w = 0u; w < kWaves; ++w) {
            total += smem[w];
        }
        return total;
    }
}

__device__ __forceinline__ void load_f32x4(const float* base, std::size_t vec_idx, bool aligned_16b, float (&dst)[4]) {
    if (aligned_16b) {
        const u32x4 raw = as_global(reinterpret_cast<const u32x4*>(base))[vec_idx];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            dst[k] = __uint_as_float(raw[k]);
        }
        return;
    }
    const auto* p = as_global(base + vec_idx * 4u);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        dst[k] = p[k];
    }
}

__device__ __forceinline__ void store_f32x4(float* base, std::size_t vec_idx, bool aligned_16b, const float (&src)[4]) {
    if (aligned_16b) {
        u32x4 raw;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            raw[k] = __float_as_uint(src[k]);
        }
        as_global_mut(reinterpret_cast<u32x4*>(base))[vec_idx] = raw;
        return;
    }
    auto* p = as_global_mut(base + vec_idx * 4u);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        p[k] = src[k];
    }
}

__device__ __forceinline__ u32x4 load_bf16x8(const std::uint16_t* base, std::size_t vec_idx, bool aligned_16b) {
    if (aligned_16b) {
        return as_global(reinterpret_cast<const u32x4*>(base))[vec_idx];
    }
    const auto* p = as_global(base + vec_idx * 8u);
    u32x4 v;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const std::uint32_t lo = p[2 * k + 0];
        const std::uint32_t hi = p[2 * k + 1];
        v[k] = lo | (hi << 16u);
    }
    return v;
}

__device__ __forceinline__ void store_bf16x8(std::uint16_t* base, std::size_t vec_idx, u32x4 v, bool aligned_16b) {
    if (aligned_16b) {
        as_global_mut(reinterpret_cast<u32x4*>(base))[vec_idx] = v;
        return;
    }
    auto* p = as_global_mut(base + vec_idx * 8u);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        p[2 * k + 0] = static_cast<std::uint16_t>(v[k] & 0xFFFFu);
        p[2 * k + 1] = static_cast<std::uint16_t>(v[k] >> 16u);
    }
}

__device__ __forceinline__ std::uint64_t advance_seq_step(
    std::uint64_t* seq_counter, std::uint32_t nblocks, std::uint64_t& s_step) {
    if (threadIdx.x == 0u) {
        const std::uint32_t b = blockIdx.x;
        const std::uint64_t next = seq_counter[b] + 1u;
        seq_counter[b] = next;
        // Block 0 advances idle counters so variable-grid calls stay lockstep.
        if (b == 0u) {
            for (std::uint32_t j = nblocks; j < kP2pMaxBlocks; ++j) {
                seq_counter[j] = next;
            }
        }
        s_step = next;
    }
    __syncthreads();
    return s_step;
}

template <int WorldSize, bool IsPeerVram>
__device__ __forceinline__ bool p2p_drain_and_handshake(
    const P2pKernelPointers& ptrs,
    std::uint32_t block,
    int rank,
    std::uint64_t step,
    std::uint32_t* err_flag,
    std::uint64_t timeout_ticks,
    std::uint32_t& s_timed_out) {
    const std::uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        s_timed_out = 0u;
    }

    // Drain every wave's global/host stores before publishing arrival flags.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    asm volatile("s_wait_storecnt 0" ::: "memory");
#endif
    __syncthreads();

    if constexpr (!IsPeerVram) {
        if (tid == 0u) {
            std::uint64_t* my_flag = ptrs.flags[0] + p2p_flag_u64_offset(block, rank, WorldSize);
            __hip_atomic_store(my_flag, step, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    } else {
        if (tid < static_cast<std::uint32_t>(WorldSize) && static_cast<int>(tid) != rank) {
            std::uint64_t* dst_flag = ptrs.flags[tid] + p2p_flag_u64_offset(block, rank, WorldSize);
            __hip_atomic_store(dst_flag, step, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }

    if (tid < static_cast<std::uint32_t>(WorldSize) && static_cast<int>(tid) != rank) {
        std::uint64_t* peer_base = IsPeerVram ? ptrs.flags[rank] : ptrs.flags[0];
        std::uint64_t* peer_flag = peer_base + p2p_flag_u64_offset(block, static_cast<int>(tid), WorldSize);
        const std::uint64_t wait_t0 = wall_clock64();
        while (__hip_atomic_load(peer_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < step) {
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - wait_t0 > timeout_ticks) {
                __hip_atomic_store(err_flag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                atomicOr(&s_timed_out, 1u);
                break;
            }
        }
    }

    __syncthreads();
    return s_timed_out == 0u;
}

template <int WorldSize, bool IsPeerVram>
__device__ __forceinline__ std::uint16_t* inbox_rank_u16(
    const P2pKernelPointers& ptrs, int owner_rank, std::uint32_t slot, int sender_rank, std::size_t slot_stride_u16) {
    void* base = IsPeerVram ? ptrs.inbox[owner_rank] : ptrs.inbox[0];
    const std::size_t off =
        (static_cast<std::size_t>(slot) * static_cast<std::size_t>(WorldSize) + static_cast<std::size_t>(sender_rank)) *
        slot_stride_u16;
    return reinterpret_cast<std::uint16_t*>(base) + off;
}

template <int WorldSize, bool IsPeerVram>
__device__ __forceinline__ void push_inbox_vec8(
    const P2pKernelPointers& ptrs,
    int rank,
    std::uint32_t slot,
    std::size_t slot_stride_u16,
    std::size_t vec_idx,
    u32x4 v) {
    if constexpr (!IsPeerVram) {
        auto* dst_vec =
            reinterpret_cast<u32x4*>(inbox_rank_u16<WorldSize, false>(ptrs, 0, slot, rank, slot_stride_u16));
        as_global_mut(dst_vec)[vec_idx] = v;
    } else {
#pragma unroll
        for (int q = 0; q < WorldSize; ++q) {
            if (q != rank) {
                auto* dst_vec =
                    reinterpret_cast<u32x4*>(inbox_rank_u16<WorldSize, true>(ptrs, q, slot, rank, slot_stride_u16));
                as_global_mut(dst_vec)[vec_idx] = v;
            }
        }
    }
}

template <int WorldSize, bool IsPeerVram>
__device__ __forceinline__ void push_inbox_scalar(
    const P2pKernelPointers& ptrs,
    int rank,
    std::uint32_t slot,
    std::size_t slot_stride_u16,
    std::size_t elem_idx,
    std::uint16_t v) {
    if constexpr (!IsPeerVram) {
        as_global_mut(inbox_rank_u16<WorldSize, false>(ptrs, 0, slot, rank, slot_stride_u16))[elem_idx] = v;
    } else {
#pragma unroll
        for (int q = 0; q < WorldSize; ++q) {
            if (q != rank) {
                as_global_mut(inbox_rank_u16<WorldSize, true>(ptrs, q, slot, rank, slot_stride_u16))[elem_idx] = v;
            }
        }
    }
}

template <int WorldSize, bool IsPeerVram>
__device__ __forceinline__ void reduce_inbox_vec8(
    const std::uint16_t* src,
    bool src_aligned_16b,
    const P2pKernelPointers& ptrs,
    int rank,
    std::uint32_t slot,
    std::size_t slot_stride_u16,
    std::size_t vec_idx,
    float (&acc)[8]) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        acc[k] = 0.0f;
    }
#pragma unroll
    for (int p = 0; p < WorldSize; ++p) {
        u32x4 v;
        if (p == rank) {
            v = load_bf16x8(src, vec_idx, src_aligned_16b);
        } else {
            const auto* peer_vec = reinterpret_cast<const u32x4*>(
                inbox_rank_u16<WorldSize, IsPeerVram>(ptrs, rank, slot, p, slot_stride_u16));
            v = as_global(peer_vec)[vec_idx];
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc[2 * k + 0] += bf16w_lo(v[k]);
            acc[2 * k + 1] += bf16w_hi(v[k]);
        }
    }
}

template <int WorldSize, bool IsPeerVram>
__device__ __forceinline__ float reduce_inbox_scalar(
    const std::uint16_t* src,
    const P2pKernelPointers& ptrs,
    int rank,
    std::uint32_t slot,
    std::size_t slot_stride_u16,
    std::size_t elem_idx) {
    float acc = 0.0f;
#pragma unroll
    for (int p = 0; p < WorldSize; ++p) {
        const std::uint16_t raw =
            (p == rank)
                ? as_global(src)[elem_idx]
                : as_global(inbox_rank_u16<WorldSize, IsPeerVram>(ptrs, rank, slot, p, slot_stride_u16))[elem_idx];
        acc += bf16_u16_to_f32(raw);
    }
    return acc;
}

template <int WorldSize, bool IsPeerVram>
__global__ __launch_bounds__(kP2pBlockSize) R4D_WAVES(4) void p2p_allreduce_kernel(P2pArLaunchArgs a) {
    const std::uint32_t b = blockIdx.x;
    const std::uint32_t nblocks = gridDim.x;
    const std::uint32_t tid = threadIdx.x;

    __shared__ std::uint64_t s_step;
    __shared__ std::uint32_t s_timed_out;

    const std::uint64_t step = advance_seq_step(a.seq_counter, nblocks, s_step);
    const std::uint32_t slot = static_cast<std::uint32_t>(step & static_cast<std::uint64_t>(kP2pSlots - 1u));

    // Partition on 8-element (16 B) boundaries identically across all ranks regardless of view alignment.
    const std::size_t n_chunks8 = (a.numel + 7u) / 8u;
    const std::size_t chunks_per_block = (n_chunks8 + static_cast<std::size_t>(nblocks) - 1u) / nblocks;
    const std::size_t c_start = static_cast<std::size_t>(b) * chunks_per_block;
    const std::size_t c_end = (c_start + chunks_per_block < n_chunks8) ? (c_start + chunks_per_block) : n_chunks8;
    const std::size_t e_start = (c_start * 8u < a.numel) ? (c_start * 8u) : a.numel;
    const std::size_t e_end = (c_end * 8u < a.numel) ? (c_end * 8u) : a.numel;
    const std::size_t full_c_end = c_start + (e_end - e_start) / 8u;
    const std::size_t full_e_end = full_c_end * 8u;

    const bool src_aligned_16b = (reinterpret_cast<std::uintptr_t>(a.src) & (kP2pVecAlignBytes - 1u)) == 0u;
    const bool dst_aligned_16b = (reinterpret_cast<std::uintptr_t>(a.dst) & (kP2pVecAlignBytes - 1u)) == 0u;

    // Phase 1: Push this block's slice to the active transport inbox.
    for (std::size_t c = c_start + tid; c < full_c_end; c += kP2pBlockSize) {
        const u32x4 v = load_bf16x8(a.src, c, src_aligned_16b);
        push_inbox_vec8<WorldSize, IsPeerVram>(a.ptrs, a.rank, slot, a.slot_stride_u16, c, v);
    }
    for (std::size_t e = full_e_end + tid; e < e_end; e += kP2pBlockSize) {
        push_inbox_scalar<WorldSize, IsPeerVram>(a.ptrs, a.rank, slot, a.slot_stride_u16, e, as_global(a.src)[e]);
    }

    // Phase 2 & 3: Drain stores and lockstep system-scope release/acquire handshake.
    if (!p2p_drain_and_handshake<WorldSize, IsPeerVram>(
            a.ptrs, b, a.rank, step, a.err_flag, a.timeout_ticks, s_timed_out)) {
        return;
    }

    // Phase 4: Exact ascending-rank F32 reduction and single RNE cast to BF16.
    for (std::size_t c = c_start + tid; c < full_c_end; c += kP2pBlockSize) {
        float acc[8];
        reduce_inbox_vec8<WorldSize, IsPeerVram>(
            a.src, src_aligned_16b, a.ptrs, a.rank, slot, a.slot_stride_u16, c, acc);
        u32x4 out_v;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            out_v[k] = bf16_pack_pair(acc[2 * k + 0], acc[2 * k + 1]);
        }
        store_bf16x8(a.dst, c, out_v, dst_aligned_16b);
    }

    for (std::size_t e = full_e_end + tid; e < e_end; e += kP2pBlockSize) {
        const float acc = reduce_inbox_scalar<WorldSize, IsPeerVram>(a.src, a.ptrs, a.rank, slot, a.slot_stride_u16, e);
        as_global_mut(a.dst)[e] = f32_to_bf16_rne(acc);
    }
}

template <int WorldSize, bool IsPeerVram, bool WtIsBf16, bool OutIsBf16>
__global__ __launch_bounds__(kP2pBlockSize) R4D_WAVES(4) void p2p_allreduce_mhc_rmsnorm_kernel(P2pFusedLaunchArgs a) {
    constexpr std::uint32_t kWaves = kP2pBlockSize / 32u;
    const std::uint32_t b = blockIdx.x;
    const std::uint32_t nblocks = gridDim.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wave = tid >> 5u;

    extern __shared__ float x_c_lds[];
    __shared__ float smem[kWaves];
    __shared__ std::uint64_t s_step;
    __shared__ std::uint32_t s_timed_out;

    const std::uint64_t step = advance_seq_step(a.seq_counter, nblocks, s_step);
    const std::uint32_t slot = static_cast<std::uint32_t>(step & static_cast<std::uint64_t>(kP2pSlots - 1u));

    const std::size_t r0 = (static_cast<std::size_t>(b) * a.rows) / static_cast<std::size_t>(nblocks);
    const std::size_t r1 = (static_cast<std::size_t>(b + 1u) * a.rows) / static_cast<std::size_t>(nblocks);
    const std::size_t e_start = r0 * a.width;
    const std::size_t e_end = r1 * a.width;

    const bool vec8_ok = (a.width % 8u) == 0u;
    const bool src_aligned_16b = (reinterpret_cast<std::uintptr_t>(a.src) & (kP2pVecAlignBytes - 1u)) == 0u;

    // Phase 1: Push whole-row slice [r0, r1) to the active transport inbox.
    if (vec8_ok) {
        const std::size_t c_start = e_start / 8u;
        const std::size_t c_end = e_end / 8u;
        for (std::size_t c = c_start + tid; c < c_end; c += kP2pBlockSize) {
            const u32x4 v = load_bf16x8(a.src, c, src_aligned_16b);
            push_inbox_vec8<WorldSize, IsPeerVram>(a.ptrs, a.rank, slot, a.slot_stride_u16, c, v);
        }
    } else {
        for (std::size_t e = e_start + tid; e < e_end; e += kP2pBlockSize) {
            push_inbox_scalar<WorldSize, IsPeerVram>(a.ptrs, a.rank, slot, a.slot_stride_u16, e, as_global(a.src)[e]);
        }
    }

    // Phase 2 & 3: Drain stores and lockstep system-scope release/acquire handshake.
    if (!p2p_drain_and_handshake<WorldSize, IsPeerVram>(
            a.ptrs, b, a.rank, step, a.err_flag, a.timeout_ticks, s_timed_out)) {
        return;
    }

    // Phase 4: Per-row exact ascending-rank BF16 AR -> F32 mHC post -> F32 mHC pre collapse -> RMSNorm.
    const bool use_lds_cache = (a.width <= kP2pFusedLdsCacheMaxDim);
    const bool res_aligned_16b =
        vec8_ok && ((reinterpret_cast<std::uintptr_t>(a.residual) & (kP2pVecAlignBytes - 1u)) == 0u);
    const bool sout_aligned_16b =
        vec8_ok && ((reinterpret_cast<std::uintptr_t>(a.streams_out) & (kP2pVecAlignBytes - 1u)) == 0u);
    const bool wt_aligned_16b =
        vec8_ok && ((reinterpret_cast<std::uintptr_t>(a.norm_weight) & (kP2pVecAlignBytes - 1u)) == 0u);
    const bool nout_aligned_16b =
        vec8_ok && ((reinterpret_cast<std::uintptr_t>(a.norm_out) & (kP2pVecAlignBytes - 1u)) == 0u);

    for (std::size_t row = r0; row < r1; ++row) {
        const auto* post_row = uniform_const(a.post + row * 4u);
        const auto* pre_row = uniform_const(a.pre + row * 4u);
        const auto* comb_row = uniform_const(a.comb + row * 16u);

        float pv[4];
        float pr[4];
        float cv[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            pv[s] = post_row[s];
            pr[s] = pre_row[s];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                cv[j][s] = comb_row[j * 4 + s];
            }
        }

        const float* res0 = a.residual + (row * 4u + 0u) * a.width;
        const float* res1 = a.residual + (row * 4u + 1u) * a.width;
        const float* res2 = a.residual + (row * 4u + 2u) * a.width;
        const float* res3 = a.residual + (row * 4u + 3u) * a.width;
        float* so0 = a.streams_out + (row * 4u + 0u) * a.width;
        float* so1 = a.streams_out + (row * 4u + 1u) * a.width;
        float* so2 = a.streams_out + (row * 4u + 2u) * a.width;
        float* so3 = a.streams_out + (row * 4u + 3u) * a.width;

        float ss = 0.0f;

        if (vec8_ok) {
            const std::size_t row_c0 = (row * a.width) / 8u;
            const std::size_t width8 = a.width / 8u;
            for (std::size_t c = tid; c < width8; c += kP2pBlockSize) {
                const std::size_t gc = row_c0 + c;
                float acc[8];
                reduce_inbox_vec8<WorldSize, IsPeerVram>(
                    a.src, src_aligned_16b, a.ptrs, a.rank, slot, a.slot_stride_u16, gc, acc);

                // Round to BF16 matching standalone p2p_allreduce before mHC post.
                float xar[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    xar[k] = bf16_u16_to_f32(f32_to_bf16_rne(acc[k]));
                }

#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const std::size_t d4 = c * 2u + static_cast<std::size_t>(sub);
                    float v0[4];
                    float v1[4];
                    float v2[4];
                    float v3[4];
                    load_f32x4(res0, d4, res_aligned_16b, v0);
                    load_f32x4(res1, d4, res_aligned_16b, v1);
                    load_f32x4(res2, d4, res_aligned_16b, v2);
                    load_f32x4(res3, d4, res_aligned_16b, v3);

                    float s_out[4][4];
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const float ps = pv[s];
                        const float c0 = cv[0][s];
                        const float c1 = cv[1][s];
                        const float c2 = cv[2][s];
                        const float c3 = cv[3][s];
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float res_mix = fmaf(c3, v3[k], fmaf(c2, v2[k], fmaf(c1, v1[k], c0 * v0[k])));
                            s_out[s][k] = fmaf(ps, xar[sub * 4 + k], res_mix);
                        }
                    }
                    store_f32x4(so0, d4, sout_aligned_16b, s_out[0]);
                    store_f32x4(so1, d4, sout_aligned_16b, s_out[1]);
                    store_f32x4(so2, d4, sout_aligned_16b, s_out[2]);
                    store_f32x4(so3, d4, sout_aligned_16b, s_out[3]);

#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float xc = fmaf(
                            pr[3],
                            s_out[3][k],
                            fmaf(pr[2], s_out[2][k], fmaf(pr[1], s_out[1][k], pr[0] * s_out[0][k])));
                        ss = fmaf(xc, xc, ss);
                        if (use_lds_cache) {
                            x_c_lds[d4 * 4u + static_cast<std::size_t>(k)] = xc;
                        }
                    }
                }
            }
        } else {
            const std::size_t row_off = row * a.width;
            for (std::size_t d = tid; d < a.width; d += kP2pBlockSize) {
                const float acc = reduce_inbox_scalar<WorldSize, IsPeerVram>(
                    a.src, a.ptrs, a.rank, slot, a.slot_stride_u16, row_off + d);
                const float xf = bf16_u16_to_f32(f32_to_bf16_rne(acc));

                // Load all 4 residual streams before storing streams_out for safe in-place streams_out == residual.
                const float v0 = as_global(res0)[d];
                const float v1 = as_global(res1)[d];
                const float v2 = as_global(res2)[d];
                const float v3 = as_global(res3)[d];

                const float s0 =
                    fmaf(pv[0], xf, fmaf(cv[3][0], v3, fmaf(cv[2][0], v2, fmaf(cv[1][0], v1, cv[0][0] * v0))));
                const float s1 =
                    fmaf(pv[1], xf, fmaf(cv[3][1], v3, fmaf(cv[2][1], v2, fmaf(cv[1][1], v1, cv[0][1] * v0))));
                const float s2 =
                    fmaf(pv[2], xf, fmaf(cv[3][2], v3, fmaf(cv[2][2], v2, fmaf(cv[1][2], v1, cv[0][2] * v0))));
                const float s3 =
                    fmaf(pv[3], xf, fmaf(cv[3][3], v3, fmaf(cv[2][3], v2, fmaf(cv[1][3], v1, cv[0][3] * v0))));

                as_global_mut(so0)[d] = s0;
                as_global_mut(so1)[d] = s1;
                as_global_mut(so2)[d] = s2;
                as_global_mut(so3)[d] = s3;

                const float xc = fmaf(pr[3], s3, fmaf(pr[2], s2, fmaf(pr[1], s1, pr[0] * s0)));
                ss = fmaf(xc, xc, ss);
                if (use_lds_cache) {
                    x_c_lds[d] = xc;
                }
            }
        }

        const float total_ss = block_sum<kWaves>(ss, smem, lane, wave);
        const float inv = rsqrtf(total_ss / static_cast<float>(a.width) + a.eps);

        // Pass 2: RMSNorm weight multiply + cast to norm_out (from LDS x_c when D <= 8128, else recompute).
        if (vec8_ok) {
            const std::size_t row_off = row * a.width;
            const std::size_t width8 = a.width / 8u;
            for (std::size_t c = tid; c < width8; c += kP2pBlockSize) {
                float xc[8];
                if (use_lds_cache) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        xc[k] = x_c_lds[c * 8u + static_cast<std::size_t>(k)];
                    }
                } else {
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const std::size_t d4 = c * 2u + static_cast<std::size_t>(sub);
                        float s0[4];
                        float s1[4];
                        float s2[4];
                        float s3[4];
                        load_f32x4(so0, d4, sout_aligned_16b, s0);
                        load_f32x4(so1, d4, sout_aligned_16b, s1);
                        load_f32x4(so2, d4, sout_aligned_16b, s2);
                        load_f32x4(so3, d4, sout_aligned_16b, s3);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            xc[sub * 4 + k] = fmaf(pr[3], s3[k], fmaf(pr[2], s2[k], fmaf(pr[1], s1[k], pr[0] * s0[k])));
                        }
                    }
                }

                float wf[8];
                if constexpr (WtIsBf16) {
                    const u32x4 wv =
                        load_bf16x8(reinterpret_cast<const std::uint16_t*>(a.norm_weight), c, wt_aligned_16b);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        wf[2 * k + 0] = bf16w_lo(wv[k]);
                        wf[2 * k + 1] = bf16w_hi(wv[k]);
                    }
                } else {
                    float w0[4];
                    float w1[4];
                    load_f32x4(reinterpret_cast<const float*>(a.norm_weight), c * 2u + 0u, wt_aligned_16b, w0);
                    load_f32x4(reinterpret_cast<const float*>(a.norm_weight), c * 2u + 1u, wt_aligned_16b, w1);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        wf[k] = w0[k];
                        wf[k + 4] = w1[k];
                    }
                }

                float y[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    y[k] = wf[k] * (xc[k] * inv);
                }

                if constexpr (OutIsBf16) {
                    u32x4 ov;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        ov[k] = bf16_pack_pair(y[2 * k + 0], y[2 * k + 1]);
                    }
                    store_bf16x8(reinterpret_cast<std::uint16_t*>(a.norm_out) + row_off, c, ov, nout_aligned_16b);
                } else {
                    float y0[4] = {y[0], y[1], y[2], y[3]};
                    float y1[4] = {y[4], y[5], y[6], y[7]};
                    float* o_row = reinterpret_cast<float*>(a.norm_out) + row_off;
                    store_f32x4(o_row, c * 2u + 0u, nout_aligned_16b, y0);
                    store_f32x4(o_row, c * 2u + 1u, nout_aligned_16b, y1);
                }
            }
        } else {
            const std::size_t row_off = row * a.width;
            for (std::size_t d = tid; d < a.width; d += kP2pBlockSize) {
                float xc = 0.0f;
                if (use_lds_cache) {
                    xc = x_c_lds[d];
                } else {
                    xc = fmaf(
                        pr[3],
                        as_global(so3)[d],
                        fmaf(pr[2], as_global(so2)[d], fmaf(pr[1], as_global(so1)[d], pr[0] * as_global(so0)[d])));
                }

                float wf = 0.0f;
                if constexpr (WtIsBf16) {
                    wf = bf16_u16_to_f32(uniform_const(reinterpret_cast<const std::uint16_t*>(a.norm_weight))[d]);
                } else {
                    wf = uniform_const(reinterpret_cast<const float*>(a.norm_weight))[d];
                }

                const float y = wf * (xc * inv);
                if constexpr (OutIsBf16) {
                    as_global_mut(reinterpret_cast<std::uint16_t*>(a.norm_out) + row_off)[d] = f32_to_bf16_rne(y);
                } else {
                    as_global_mut(reinterpret_cast<float*>(a.norm_out) + row_off)[d] = y;
                }
            }
        }

        if (row + 1u < r1) {
            lds_barrier();
        }
    }
}

template <class Fn>
void dispatch_world_and_transport(int world_size, bool is_peer_vram, const char* op_name, Fn&& fn) {
    if (world_size == 2) {
        if (is_peer_vram) {
            fn.template operator()<2, true>();
        } else {
            fn.template operator()<2, false>();
        }
    } else if (world_size == 4) {
        if (is_peer_vram) {
            fn.template operator()<4, true>();
        } else {
            fn.template operator()<4, false>();
        }
    } else {
        throw std::invalid_argument(std::string(op_name) + ": unsupported world_size");
    }
}

}  // namespace

void launch_p2p_allreduce_kernel(const P2pArLaunchArgs& args) {
    if (args.numel == 0u || args.nblocks == 0u) {
        return;
    }
    dispatch_world_and_transport(
        args.world_size, args.is_peer_vram, "launch_p2p_allreduce_kernel", [&]<int WS, bool PeerVram>() {
            p2p_allreduce_kernel<WS, PeerVram><<<dim3(args.nblocks), dim3(kP2pBlockSize), 0u, args.stream>>>(args);
        });
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_p2p_allreduce_mhc_rmsnorm_kernel(const P2pFusedLaunchArgs& args) {
    if (args.rows == 0u || args.width == 0u || args.nblocks == 0u) {
        return;
    }
    const auto is_supported = [](DataType dt) noexcept { return dt == DataType::F32 || dt == DataType::BF16; };
    if (!is_supported(args.norm_weight_dtype) || !is_supported(args.norm_out_dtype)) {
        throw std::invalid_argument("launch_p2p_allreduce_mhc_rmsnorm_kernel: unsupported dtype");
    }
    const std::size_t dyn_lds = (args.width <= kP2pFusedLdsCacheMaxDim) ? (args.width * sizeof(float)) : 0u;
    const int key =
        ((args.norm_weight_dtype == DataType::BF16) ? 2 : 0) | ((args.norm_out_dtype == DataType::BF16) ? 1 : 0);
    dispatch_world_and_transport(
        args.world_size, args.is_peer_vram, "launch_p2p_allreduce_mhc_rmsnorm_kernel", [&]<int WS, bool PeerVram>() {
            switch (key) {
                case 0:
                    p2p_allreduce_mhc_rmsnorm_kernel<WS, PeerVram, false, false>
                        <<<dim3(args.nblocks), dim3(kP2pBlockSize), dyn_lds, args.stream>>>(args);
                    return;
                case 1:
                    p2p_allreduce_mhc_rmsnorm_kernel<WS, PeerVram, false, true>
                        <<<dim3(args.nblocks), dim3(kP2pBlockSize), dyn_lds, args.stream>>>(args);
                    return;
                case 2:
                    p2p_allreduce_mhc_rmsnorm_kernel<WS, PeerVram, true, false>
                        <<<dim3(args.nblocks), dim3(kP2pBlockSize), dyn_lds, args.stream>>>(args);
                    return;
                case 3:
                    p2p_allreduce_mhc_rmsnorm_kernel<WS, PeerVram, true, true>
                        <<<dim3(args.nblocks), dim3(kP2pBlockSize), dyn_lds, args.stream>>>(args);
                    return;
            }
        });
    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace amiom::ops::detail
