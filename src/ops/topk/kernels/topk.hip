// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "ops/topk/topk_detail.hpp"

namespace amiom::ops::detail {

namespace {

// Local gfx1201 helpers (zero sibling op dependencies).
#define R4D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

using u32x4 = unsigned int __attribute__((ext_vector_type(4)));

inline constexpr std::uint32_t kTopkWaveSize = 32u;

#ifdef __HIP_DEVICE_COMPILE__
#define TOPK_GLOBAL __attribute__((address_space(1)))
#define TOPK_CONST __attribute__((address_space(4)))
#else
#define TOPK_GLOBAL
#define TOPK_CONST
#endif

template <class T>
__device__ __forceinline__ const T* readfirstlane_ptr(const T* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    const auto u = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p));
    const auto lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u)));
    const auto hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u >> 32u)));
    return reinterpret_cast<const T*>(static_cast<std::uintptr_t>((static_cast<std::uint64_t>(hi) << 32u) | lo));
#else
    return p;
#endif
}

template <class T>
const __device__ __forceinline__ TOPK_GLOBAL T* uniform_global(const T* p) {
    return (const TOPK_GLOBAL T*)readfirstlane_ptr(p);
}

template <class T>
const __device__ __forceinline__ TOPK_CONST T* uniform_const(const T* p) {
    return (const TOPK_CONST T*)readfirstlane_ptr(p);
}

template <class T>
__device__ __forceinline__ TOPK_GLOBAL T* as_global_mut(T* p) {
    return (TOPK_GLOBAL T*)p;
}

__device__ __forceinline__ std::uint32_t bf16_lo_to_f32_bits(std::uint32_t w) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(w, 0u, 0x05040000u);
#else
    return (w & 0xFFFFu) << 16u;
#endif
}

__device__ __forceinline__ std::uint32_t bf16_hi_to_f32_bits(std::uint32_t w) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(w, 0u, 0x07060000u);
#else
    return w & 0xFFFF0000u;
#endif
}

// Integer bit-level IEEE-754 order-preserving key:
//   NaN and -inf -> 0 (invalid)
//   -FLT_MAX (0x00800000) < neg finite < -0.0 == +0.0 (0x80000000) < pos finite < +inf (0xFF800000).
__device__ __forceinline__ std::uint32_t f32_bits_to_ds_key(std::uint32_t u) {
    const bool is_invalid = ((u & 0x7FFFFFFFu) > 0x7F800000u) || (u == 0xFF800000u);
    const std::uint32_t u_norm = (u == 0x80000000u) ? 0u : u;
    const std::uint32_t neg_mask = static_cast<std::uint32_t>(-static_cast<std::int32_t>(u_norm >> 31u));
    const std::uint32_t ordered = u_norm ^ (neg_mask | 0x80000000u);
    return is_invalid ? 0u : ordered;
}

__device__ __forceinline__ void lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
    __builtin_amdgcn_s_barrier_wait(-1);
#else
    __builtin_amdgcn_s_barrier();
#endif
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ std::uint32_t wave32_prefix_u32(std::uint32_t x, std::uint32_t lane) {
#if defined(__HIP_DEVICE_COMPILE__)
    x += static_cast<std::uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x111, 0xF, 0xF, true));
    x += static_cast<std::uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x112, 0xF, 0xF, true));
    x += static_cast<std::uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x114, 0xF, 0xF, true));
    x += static_cast<std::uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x118, 0xF, 0xF, true));
    const auto lo = static_cast<std::uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(x), 15));
    return (lane >= 16u) ? (x + lo) : x;
#else
    (void)lane;
    return x;
#endif
}

struct TopkShared {
    std::uint32_t hist[2048];
    std::uint32_t ws[33];
    std::uint32_t prefix;
    std::uint32_t need;
    std::uint32_t total;
    std::uint32_t all;
    std::uint32_t digit;
};
static_assert(sizeof(TopkShared) <= 32768u);

__device__ __forceinline__ std::uint32_t block_excl_scan_u32(std::uint32_t v, std::uint32_t* ws, std::uint32_t* total) {
    const std::uint32_t lane = threadIdx.x & (kTopkWaveSize - 1u);
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t inc = wave32_prefix_u32(v, lane);
    if (lane == 31u) {
        ws[wave] = inc;
    }
    lds_barrier();
    if (wave == 0u) {
        const std::uint32_t w = ws[lane];
        const std::uint32_t wi = wave32_prefix_u32(w, lane);
        ws[lane] = wi - w;
        if (lane == 31u) {
            ws[32] = wi;
        }
    }
    lds_barrier();
    const std::uint32_t r = ws[wave] + inc - v;
    *total = ws[32];
    lds_barrier();
    return r;
}

__device__ __forceinline__ void ds_find_digit(TopkShared& s, std::uint32_t nbins) {
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t need = s.need;
    const std::uint32_t r0 = 2u * t;
    const std::uint32_t r1 = 2u * t + 1u;
    const std::uint32_t c0 = (r0 < nbins) ? s.hist[nbins - 1u - r0] : 0u;
    const std::uint32_t c1 = (r1 < nbins) ? s.hist[nbins - 1u - r1] : 0u;
    std::uint32_t total = 0u;
    const std::uint32_t above = block_excl_scan_u32(c0 + c1, s.ws, &total);
    if (c0 != 0u && above < need && need <= above + c0) {
        s.digit = nbins - 1u - r0;
        s.need = need - above;
    } else if (c1 != 0u && above + c0 < need && need <= above + c0 + c1) {
        s.digit = nbins - 1u - r1;
        s.need = need - above - c0;
    }
    if (t == 0u) {
        s.total = total;
    }
    lds_barrier();
}

template <typename Elem, bool Nontemporal>
__device__ __forceinline__ std::uint32_t load_scalar_f32_bits(const Elem* row_ptr, std::uint32_t idx) {
    if constexpr (sizeof(Elem) == 4u) {
        const auto* u32_ptr = reinterpret_cast<const std::uint32_t*>(row_ptr);
        if constexpr (Nontemporal) {
            return __builtin_nontemporal_load(uniform_global(u32_ptr) + idx);
        } else {
            return uniform_const(u32_ptr)[idx];
        }
    } else {
        std::uint32_t w = 0u;
        if constexpr (Nontemporal) {
            w = static_cast<std::uint32_t>(__builtin_nontemporal_load(uniform_global(row_ptr) + idx));
        } else {
            w = static_cast<std::uint32_t>(uniform_const(row_ptr)[idx]);
        }
        return bf16_lo_to_f32_bits(w);
    }
}

template <typename Elem, bool Nontemporal>
__device__ __forceinline__ void load_score_chunk8(
    const Elem* row_ptr,
    const std::uint32_t* mask_row,
    std::uint32_t col0,
    std::uint32_t limit,
    std::uint32_t block_size,
    bool row_aligned_16,
    std::uint32_t (&reg_keys)[kTopkElemsPerThread]) {
    static_assert(sizeof(Elem) == 2u || sizeof(Elem) == 4u);
    if (col0 >= limit) {
#pragma unroll
        for (std::uint32_t u = 0u; u < kTopkElemsPerThread; ++u) {
            reg_keys[u] = 0u;
        }
        return;
    }

    // Fast path for default block_size == 8: all 8 contiguous columns share one mask bit (wave-uniform word).
    if (mask_row != nullptr && block_size == 8u) {
        const std::uint32_t blk = col0 >> 3u;
        const std::uint32_t word = uniform_const(mask_row)[blk >> 5u];
        if (((word >> (blk & 31u)) & 1u) == 0u) {
#pragma unroll
            for (std::uint32_t u = 0u; u < kTopkElemsPerThread; ++u) {
                reg_keys[u] = 0u;
            }
            return;
        }
    }

    const bool full_aligned = row_aligned_16 && (col0 + kTopkElemsPerThread <= limit);
    if (full_aligned) {
        std::uint32_t f32_bits[kTopkElemsPerThread];
        const auto* vec_base = reinterpret_cast<const u32x4*>(row_ptr);
        if constexpr (sizeof(Elem) == 4u) {
            const std::size_t vec_idx = static_cast<std::size_t>(col0) >> 2u;
            u32x4 v0;
            u32x4 v1;
            if constexpr (Nontemporal) {
                const auto* vg = uniform_global(vec_base);
                v0 = __builtin_nontemporal_load(vg + vec_idx);
                v1 = __builtin_nontemporal_load(vg + vec_idx + 1u);
            } else {
                const auto* vc = uniform_const(vec_base);
                v0 = vc[vec_idx];
                v1 = vc[vec_idx + 1u];
            }
            f32_bits[0] = v0[0];
            f32_bits[1] = v0[1];
            f32_bits[2] = v0[2];
            f32_bits[3] = v0[3];
            f32_bits[4] = v1[0];
            f32_bits[5] = v1[1];
            f32_bits[6] = v1[2];
            f32_bits[7] = v1[3];
        } else {
            const std::size_t vec_idx = static_cast<std::size_t>(col0) >> 3u;
            u32x4 v;
            if constexpr (Nontemporal) {
                v = __builtin_nontemporal_load(uniform_global(vec_base) + vec_idx);
            } else {
                v = uniform_const(vec_base)[vec_idx];
            }
#pragma unroll
            for (std::uint32_t i = 0u; i < 4u; ++i) {
                const std::uint32_t w = v[i];
                f32_bits[2u * i] = bf16_lo_to_f32_bits(w);
                f32_bits[2u * i + 1u] = bf16_hi_to_f32_bits(w);
            }
        }
#pragma unroll
        for (std::uint32_t u = 0u; u < kTopkElemsPerThread; ++u) {
            std::uint32_t key = f32_bits_to_ds_key(f32_bits[u]);
            if (mask_row != nullptr && block_size != 8u) {
                const std::uint32_t blk = (col0 + u) / block_size;
                const std::uint32_t word = uniform_global(mask_row)[blk >> 5u];
                if (((word >> (blk & 31u)) & 1u) == 0u) {
                    key = 0u;
                }
            }
            reg_keys[u] = key;
        }
    } else {
#pragma unroll
        for (std::uint32_t u = 0u; u < kTopkElemsPerThread; ++u) {
            const std::uint32_t c = col0 + u;
            if (c >= limit) {
                reg_keys[u] = 0u;
                continue;
            }
            if (mask_row != nullptr && block_size != 8u) {
                const std::uint32_t blk = c / block_size;
                const std::uint32_t word = uniform_global(mask_row)[blk >> 5u];
                if (((word >> (blk & 31u)) & 1u) == 0u) {
                    reg_keys[u] = 0u;
                    continue;
                }
            }
            reg_keys[u] = f32_bits_to_ds_key(load_scalar_f32_bits<Elem, Nontemporal>(row_ptr, c));
        }
    }
}

template <class Emit>
__device__ __forceinline__ void emit_chunk8(
    std::uint32_t chunk_base,
    const std::uint32_t (&reg_keys)[kTopkElemsPerThread],
    std::uint32_t threshold,
    std::uint32_t need,
    std::uint32_t& base_gt,
    std::uint32_t& base_eq,
    TopkShared& s,
    const Emit& emit) {
    const std::uint32_t tid = threadIdx.x;
    std::uint32_t my_gt = 0u;
    std::uint32_t my_eq = 0u;
#pragma unroll
    for (std::uint32_t u = 0u; u < kTopkElemsPerThread; ++u) {
        const std::uint32_t key = reg_keys[u];
        my_gt += (key > threshold) ? 1u : 0u;
        my_eq += (threshold != 0u && key == threshold) ? 1u : 0u;
    }

    std::uint32_t chunk_tot = 0u;
    const std::uint32_t ex = block_excl_scan_u32(my_gt | (my_eq << 16u), s.ws, &chunk_tot);
    std::uint32_t gt_pos = base_gt + (ex & 0xFFFFu);
    std::uint32_t eq_pos = base_eq + (ex >> 16u);
    const std::uint32_t col0 = chunk_base + kTopkElemsPerThread * tid;

#pragma unroll
    for (std::uint32_t u = 0u; u < kTopkElemsPerThread; ++u) {
        const std::uint32_t key = reg_keys[u];
        if (key > threshold) {
            const std::uint32_t out_pos = gt_pos + ((eq_pos < need) ? eq_pos : need);
            emit(col0 + u, key, out_pos);
            ++gt_pos;
        } else if (threshold != 0u && key == threshold) {
            if (eq_pos < need) {
                emit(col0 + u, key, gt_pos + eq_pos);
            }
            ++eq_pos;
        }
    }

    base_gt += (chunk_tot & 0xFFFFu);
    base_eq += (chunk_tot >> 16u);
}

// Register-cached 1024-thread 3-pass radix top-k + ascending index-order compaction.
template <class LoadChunk, class Emit, class Finish>
__device__ __forceinline__ void radix_select_and_emit(
    std::uint32_t n,
    std::uint32_t k,
    TopkShared& s,
    const LoadChunk& load_chunk,
    const Emit& emit,
    const Finish& finish) {
    const std::uint32_t tid = threadIdx.x;
    if (n == 0u) {
        finish(0u);
        return;
    }

    std::uint32_t reg_keys[kTopkElemsPerThread];
    const bool cached = (n <= kTopkChunkCols);

    // Fast path when n <= k: skip radix passes and compact all valid elements directly.
    if (n <= k) {
        std::uint32_t base_gt = 0u;
        std::uint32_t base_eq = 0u;
        if (cached) {
            load_chunk(0u, reg_keys);
            emit_chunk8(0u, reg_keys, 0u, 0u, base_gt, base_eq, s, emit);
        } else {
            for (std::uint32_t base = 0u; base < n; base += kTopkChunkCols) {
                load_chunk(base, reg_keys);
                emit_chunk8(base, reg_keys, 0u, 0u, base_gt, base_eq, s, emit);
            }
        }
        finish(base_gt);
        return;
    }

    // Pass 0 (top 11 bits: key >> 21, 2048 bins).
    s.hist[tid] = 0u;
    s.hist[tid + kTopkThreads] = 0u;
    if (tid == 0u) {
        s.need = k;
        s.prefix = 0u;
        s.all = 0u;
    }
    lds_barrier();

    {
        std::uint32_t cur = ~0u;
        std::uint32_t cnt = 0u;
        for (std::uint32_t base = 0u; base < n; base += kTopkChunkCols) {
            load_chunk(base, reg_keys);
#pragma unroll
            for (std::uint32_t u = 0u; u < kTopkElemsPerThread; ++u) {
                const std::uint32_t key = reg_keys[u];
                if (key != 0u) {
                    const std::uint32_t d = key >> 21u;
                    if (d == cur) {
                        ++cnt;
                    } else {
                        if (cnt != 0u) {
                            atomicAdd(&s.hist[cur], cnt);
                        }
                        cur = d;
                        cnt = 1u;
                    }
                }
            }
        }
        if (cnt != 0u) {
            atomicAdd(&s.hist[cur], cnt);
        }
    }
    lds_barrier();

    ds_find_digit(s, 2048u);
    if (s.total <= k) {
        std::uint32_t base_gt = 0u;
        std::uint32_t base_eq = 0u;
        if (cached) {
            emit_chunk8(0u, reg_keys, 0u, 0u, base_gt, base_eq, s, emit);
        } else {
            for (std::uint32_t base = 0u; base < n; base += kTopkChunkCols) {
                load_chunk(base, reg_keys);
                emit_chunk8(base, reg_keys, 0u, 0u, base_gt, base_eq, s, emit);
            }
        }
        finish(base_gt);
        return;
    }

    // Pass 1 (middle 11 bits: (key >> 10) & 0x7FF, 2048 bins) and Pass 2 (low 10 bits: key & 0x3FF, 1024 bins).
    std::uint32_t prefix = s.digit;
    for (int pass = 1; pass < 3; ++pass) {
        const std::uint32_t shift = (pass == 1) ? 10u : 0u;
        const std::uint32_t nbits = (pass == 1) ? 11u : 10u;
        const std::uint32_t hi = shift + nbits;
        const std::uint32_t mask = (1u << nbits) - 1u;

        s.hist[tid] = 0u;
        if (pass == 1) {
            s.hist[tid + kTopkThreads] = 0u;
        }
        lds_barrier();

        std::uint32_t cur = ~0u;
        std::uint32_t cnt = 0u;
        if (cached) {
#pragma unroll
            for (std::uint32_t u = 0u; u < kTopkElemsPerThread; ++u) {
                const std::uint32_t key = reg_keys[u];
                if (key != 0u && (key >> hi) == prefix) {
                    const std::uint32_t d = (key >> shift) & mask;
                    if (d == cur) {
                        ++cnt;
                    } else {
                        if (cnt != 0u) {
                            atomicAdd(&s.hist[cur], cnt);
                        }
                        cur = d;
                        cnt = 1u;
                    }
                }
            }
        } else {
            for (std::uint32_t base = 0u; base < n; base += kTopkChunkCols) {
                load_chunk(base, reg_keys);
#pragma unroll
                for (std::uint32_t u = 0u; u < kTopkElemsPerThread; ++u) {
                    const std::uint32_t key = reg_keys[u];
                    if (key != 0u && (key >> hi) == prefix) {
                        const std::uint32_t d = (key >> shift) & mask;
                        if (d == cur) {
                            ++cnt;
                        } else {
                            if (cnt != 0u) {
                                atomicAdd(&s.hist[cur], cnt);
                            }
                            cur = d;
                            cnt = 1u;
                        }
                    }
                }
            }
        }
        if (cnt != 0u) {
            atomicAdd(&s.hist[cur], cnt);
        }
        lds_barrier();

        ds_find_digit(s, 1u << nbits);
        prefix = (prefix << nbits) | s.digit;
    }

    const std::uint32_t threshold = prefix;
    const std::uint32_t need = s.need;
    std::uint32_t base_gt = 0u;
    std::uint32_t base_eq = 0u;
    if (cached) {
        emit_chunk8(0u, reg_keys, threshold, need, base_gt, base_eq, s, emit);
    } else {
        for (std::uint32_t base = 0u; base < n; base += kTopkChunkCols) {
            load_chunk(base, reg_keys);
            emit_chunk8(base, reg_keys, threshold, need, base_gt, base_eq, s, emit);
        }
    }
    finish(base_gt + ((base_eq < need) ? base_eq : need));
}

template <typename Elem, bool Nontemporal>
__global__ __launch_bounds__(kTopkThreads) R4D_WAVES(8) void index_topk_single_cta_kernel(
    const Elem* __restrict__ scores,
    const std::int32_t* __restrict__ compress_lens,
    const std::uint32_t* __restrict__ candidate_mask,
    std::int32_t* __restrict__ out,
    std::size_t rows,
    std::size_t cols,
    std::uint32_t k,
    std::int32_t window_offset,
    std::uint32_t block_size,
    std::size_t mask_words) {
    __shared__ TopkShared s;

    const std::uint32_t tid = threadIdx.x;
    auto* out_g = as_global_mut(out);

    for (std::size_t m = blockIdx.x; m < rows; m += gridDim.x) {
        std::uint32_t limit = static_cast<std::uint32_t>(cols);
        if (compress_lens != nullptr) {
            const std::int32_t raw_lim = uniform_const(compress_lens)[m];
            if (raw_lim <= 0) {
                limit = 0u;
            } else if (static_cast<std::uint32_t>(raw_lim) < limit) {
                limit = static_cast<std::uint32_t>(raw_lim);
            }
        }

        const Elem* row_ptr = (limit > 0u) ? (scores + m * cols) : nullptr;
        const std::uint32_t* mask_row =
            (candidate_mask != nullptr && limit > 0u) ? (candidate_mask + m * mask_words) : nullptr;
        const bool row_aligned_16 = (reinterpret_cast<std::uintptr_t>(row_ptr) & 15u) == 0u;
        auto* out_row = out_g + m * static_cast<std::size_t>(k);

        radix_select_and_emit(
            limit,
            k,
            s,
            [&](std::uint32_t chunk_base, std::uint32_t (&reg_keys)[kTopkElemsPerThread]) {
                load_score_chunk8<Elem, Nontemporal>(
                    row_ptr,
                    mask_row,
                    chunk_base + kTopkElemsPerThread * tid,
                    limit,
                    block_size,
                    row_aligned_16,
                    reg_keys);
            },
            [&](std::uint32_t col, std::uint32_t /*key*/, std::uint32_t out_pos) {
                out_row[out_pos] = static_cast<std::int32_t>(col) + window_offset;
            },
            [&](std::uint32_t total_taken) {
                for (std::uint32_t j = total_taken + tid; j < k; j += kTopkThreads) {
                    out_row[j] = -1;
                }
            });

        if (rows - m > static_cast<std::size_t>(gridDim.x)) {
            lds_barrier();
        }
    }
}

template <typename Elem, bool Nontemporal>
__global__ __launch_bounds__(kTopkThreads) R4D_WAVES(8) void index_topk_split1_kernel(
    const Elem* __restrict__ scores,
    const std::int32_t* __restrict__ compress_lens,
    const std::uint32_t* __restrict__ candidate_mask,
    std::uint64_t* __restrict__ cand_buf,
    std::uint32_t* __restrict__ counts_buf,
    std::size_t rows,
    std::size_t cols,
    std::uint32_t k,
    std::size_t num_splits,
    std::uint32_t block_size,
    std::size_t mask_words) {
    __shared__ TopkShared s;

    const std::uint32_t tid = threadIdx.x;
    auto* cand_g = as_global_mut(cand_buf);
    auto* counts_g = as_global_mut(counts_buf);

    for (std::size_t m = blockIdx.y; m < rows; m += gridDim.y) {
        std::uint32_t row_limit = static_cast<std::uint32_t>(cols);
        if (compress_lens != nullptr) {
            const std::int32_t raw_lim = uniform_const(compress_lens)[m];
            if (raw_lim <= 0) {
                row_limit = 0u;
            } else if (static_cast<std::uint32_t>(raw_lim) < row_limit) {
                row_limit = static_cast<std::uint32_t>(raw_lim);
            }
        }

        const Elem* row_ptr = (row_limit > 0u) ? (scores + m * cols) : nullptr;
        const std::uint32_t* mask_row =
            (candidate_mask != nullptr && row_limit > 0u) ? (candidate_mask + m * mask_words) : nullptr;
        const bool row_aligned_16 = (reinterpret_cast<std::uintptr_t>(row_ptr) & 15u) == 0u;

        for (std::size_t sp = blockIdx.x; sp < num_splits; sp += gridDim.x) {
            const std::uint32_t col_start = static_cast<std::uint32_t>(sp * static_cast<std::size_t>(kTopkChunkCols));
            std::uint32_t split_len = 0u;
            if (row_limit > col_start) {
                const std::uint32_t rem = row_limit - col_start;
                split_len = (rem > kTopkChunkCols) ? kTopkChunkCols : rem;
            }
            const std::uint32_t split_end = col_start + split_len;

            auto* cand_out = cand_g + (m * num_splits + sp) * static_cast<std::size_t>(k);
            auto* count_out = counts_g + (m * num_splits + sp);

            radix_select_and_emit(
                split_len,
                k,
                s,
                [&](std::uint32_t chunk_base, std::uint32_t (&reg_keys)[kTopkElemsPerThread]) {
                    load_score_chunk8<Elem, Nontemporal>(
                        row_ptr,
                        mask_row,
                        col_start + chunk_base + kTopkElemsPerThread * tid,
                        split_end,
                        block_size,
                        row_aligned_16,
                        reg_keys);
                },
                [&](std::uint32_t local_col, std::uint32_t key, std::uint32_t out_pos) {
                    cand_out[out_pos] =
                        (static_cast<std::uint64_t>(key) << 32u) | static_cast<std::uint64_t>(col_start + local_col);
                },
                [&](std::uint32_t total_taken) {
                    if (tid == 0u) {
                        *count_out = total_taken;
                    }
                });

            if ((num_splits - sp > static_cast<std::size_t>(gridDim.x)) ||
                (rows - m > static_cast<std::size_t>(gridDim.y))) {
                lds_barrier();
            }
        }
    }
}

__global__ __launch_bounds__(kTopkThreads) R4D_WAVES(8) void index_topk_split2_kernel(
    const std::uint64_t* __restrict__ cand_buf,
    const std::uint32_t* __restrict__ counts_buf,
    std::int32_t* __restrict__ out,
    std::size_t rows,
    std::uint32_t k,
    std::size_t num_splits,
    std::int32_t window_offset) {
    __shared__ TopkShared s;

    const std::uint32_t tid = threadIdx.x;
    const auto num_splits_u32 = static_cast<std::uint32_t>(num_splits);
    const std::uint32_t n_cand = num_splits_u32 * k;
    auto* out_g = as_global_mut(out);

    for (std::size_t m = blockIdx.x; m < rows; m += gridDim.x) {
        const std::uint64_t* cand_row = cand_buf + m * static_cast<std::size_t>(n_cand);
        const std::uint32_t* counts_row = counts_buf + m * num_splits;
        auto* out_row = out_g + m * static_cast<std::size_t>(k);

        radix_select_and_emit(
            n_cand,
            k,
            s,
            [&](std::uint32_t chunk_base, std::uint32_t (&reg_keys)[kTopkElemsPerThread]) {
                const std::uint32_t i0 = chunk_base + kTopkElemsPerThread * tid;
                if (i0 >= n_cand) {
#pragma unroll
                    for (std::uint32_t u = 0u; u < kTopkElemsPerThread; ++u) {
                        reg_keys[u] = 0u;
                    }
                    return;
                }
                const auto* cand_c = uniform_const(cand_row);
                const auto* counts_g_ro = uniform_global(counts_row);
                std::uint32_t sp = i0 / k;
                std::uint32_t j = i0 - sp * k;
                std::uint32_t sp_cnt = (sp < num_splits_u32) ? counts_g_ro[sp] : 0u;
#pragma unroll
                for (std::uint32_t u = 0u; u < kTopkElemsPerThread; ++u) {
                    const std::uint32_t idx = i0 + u;
                    if (idx < n_cand && j < sp_cnt) {
                        reg_keys[u] = static_cast<std::uint32_t>(cand_c[idx] >> 32u);
                    } else {
                        reg_keys[u] = 0u;
                    }
                    ++j;
                    if (j == k) {
                        j = 0u;
                        ++sp;
                        sp_cnt = (sp < num_splits_u32) ? counts_g_ro[sp] : 0u;
                    }
                }
            },
            [&](std::uint32_t cand_idx, std::uint32_t /*key*/, std::uint32_t out_pos) {
                const auto col = static_cast<std::uint32_t>(uniform_const(cand_row)[cand_idx]);
                out_row[out_pos] = static_cast<std::int32_t>(col) + window_offset;
            },
            [&](std::uint32_t total_taken) {
                for (std::uint32_t j = total_taken + tid; j < k; j += kTopkThreads) {
                    out_row[j] = -1;
                }
            });

        if (rows - m > static_cast<std::size_t>(gridDim.x)) {
            lds_barrier();
        }
    }
}

__global__ __launch_bounds__(kWindowTopkThreads) R4D_WAVES(8) void window_topk_idxs_kernel(
    std::int32_t* __restrict__ out,
    std::size_t total,
    std::size_t seqlen,
    std::size_t win_cols,
    std::size_t window_size,
    std::size_t start_pos) {
    auto* out_g = as_global_mut(out);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const std::uint64_t win64 = static_cast<std::uint64_t>(window_size);
    const std::uint64_t start64 = static_cast<std::uint64_t>(start_pos);

    for (std::size_t flat = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         flat < total;
         flat += stride) {
        const std::size_t row = flat / win_cols;
        const std::size_t j = flat - row * win_cols;
        const std::size_t s = row % seqlen;

        std::int32_t val = -1;
        if (start64 == 0u) {
            const std::uint64_t s64 = static_cast<std::uint64_t>(s);
            const std::uint64_t base = (s64 + 1u > win64) ? (s64 + 1u - win64) : 0u;
            const std::uint64_t idx = base + static_cast<std::uint64_t>(j);
            val = (idx > s64) ? -1 : static_cast<std::int32_t>(idx);
        } else {
            const std::uint64_t p = start64 + static_cast<std::uint64_t>(s);
            const std::uint64_t oldest = (p % win64) + 1u;
            const std::uint64_t slot = (oldest + static_cast<std::uint64_t>(j)) % win64;
            val = (slot > p) ? -1 : static_cast<std::int32_t>(slot);
        }
        out_g[flat] = val;
    }
}

}  // namespace

void launch_index_topk_single_cta_kernel(
    const void* scores,
    const std::int32_t* compress_lens,
    const std::uint32_t* candidate_mask,
    std::int32_t* out,
    std::size_t rows,
    std::size_t cols,
    std::size_t k,
    std::int32_t window_offset,
    std::size_t block_size,
    std::size_t mask_words,
    DataType dtype,
    std::uint32_t grid_x,
    bool use_nontemporal,
    hipStream_t stream) {
    if (rows == 0u || grid_x == 0u) {
        return;
    }

    const dim3 grid(grid_x);
    const dim3 block(kTopkThreads);
    const bool decode_nt = use_nontemporal && (rows == 1u);
    const auto k_u32 = static_cast<std::uint32_t>(k);
    const std::uint32_t blk_u32 = (block_size > 0x7FFFFFFFu) ? 0x80000000u : static_cast<std::uint32_t>(block_size);

    if (dtype == DataType::F32) {
        const auto* ptr = static_cast<const float*>(scores);
        if (decode_nt) {
            index_topk_single_cta_kernel<float, true><<<grid, block, 0, stream>>>(
                ptr, compress_lens, candidate_mask, out, rows, cols, k_u32, window_offset, blk_u32, mask_words);
        } else {
            index_topk_single_cta_kernel<float, false><<<grid, block, 0, stream>>>(
                ptr, compress_lens, candidate_mask, out, rows, cols, k_u32, window_offset, blk_u32, mask_words);
        }
    } else if (dtype == DataType::BF16) {
        const auto* ptr = static_cast<const std::uint16_t*>(scores);
        if (decode_nt) {
            index_topk_single_cta_kernel<std::uint16_t, true><<<grid, block, 0, stream>>>(
                ptr, compress_lens, candidate_mask, out, rows, cols, k_u32, window_offset, blk_u32, mask_words);
        } else {
            index_topk_single_cta_kernel<std::uint16_t, false><<<grid, block, 0, stream>>>(
                ptr, compress_lens, candidate_mask, out, rows, cols, k_u32, window_offset, blk_u32, mask_words);
        }
    } else {
        throw std::invalid_argument("amiom::ops::index_topk: unsupported dtype " + std::string(dtype_name(dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_index_topk_split_k_kernels(
    const void* scores,
    const std::int32_t* compress_lens,
    const std::uint32_t* candidate_mask,
    std::uint64_t* cand_buf,
    std::uint32_t* counts_buf,
    std::int32_t* out,
    std::size_t rows,
    std::size_t cols,
    std::size_t k,
    std::int32_t window_offset,
    std::size_t block_size,
    std::size_t mask_words,
    DataType dtype,
    const IndexTopkPlan& plan,
    hipStream_t stream) {
    if (rows == 0u || plan.num_splits == 0u || plan.split1_grid_x == 0u || plan.split1_grid_y == 0u) {
        return;
    }

    const dim3 grid1(plan.split1_grid_x, plan.split1_grid_y);
    const dim3 grid2(plan.split2_grid_x);
    const dim3 block(kTopkThreads);
    const bool decode_nt = plan.use_nontemporal && (rows == 1u);
    const auto k_u32 = static_cast<std::uint32_t>(k);
    const std::uint32_t blk_u32 = (block_size > 0x7FFFFFFFu) ? 0x80000000u : static_cast<std::uint32_t>(block_size);

    if (dtype == DataType::F32) {
        const auto* ptr = static_cast<const float*>(scores);
        if (decode_nt) {
            index_topk_split1_kernel<float, true><<<grid1, block, 0, stream>>>(
                ptr,
                compress_lens,
                candidate_mask,
                cand_buf,
                counts_buf,
                rows,
                cols,
                k_u32,
                plan.num_splits,
                blk_u32,
                mask_words);
        } else {
            index_topk_split1_kernel<float, false><<<grid1, block, 0, stream>>>(
                ptr,
                compress_lens,
                candidate_mask,
                cand_buf,
                counts_buf,
                rows,
                cols,
                k_u32,
                plan.num_splits,
                blk_u32,
                mask_words);
        }
    } else if (dtype == DataType::BF16) {
        const auto* ptr = static_cast<const std::uint16_t*>(scores);
        if (decode_nt) {
            index_topk_split1_kernel<std::uint16_t, true><<<grid1, block, 0, stream>>>(
                ptr,
                compress_lens,
                candidate_mask,
                cand_buf,
                counts_buf,
                rows,
                cols,
                k_u32,
                plan.num_splits,
                blk_u32,
                mask_words);
        } else {
            index_topk_split1_kernel<std::uint16_t, false><<<grid1, block, 0, stream>>>(
                ptr,
                compress_lens,
                candidate_mask,
                cand_buf,
                counts_buf,
                rows,
                cols,
                k_u32,
                plan.num_splits,
                blk_u32,
                mask_words);
        }
    } else {
        throw std::invalid_argument("amiom::ops::index_topk: unsupported dtype " + std::string(dtype_name(dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());

    index_topk_split2_kernel<<<grid2, block, 0, stream>>>(
        cand_buf, counts_buf, out, rows, k_u32, plan.num_splits, window_offset);
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_window_topk_idxs_kernel(
    std::int32_t* out,
    std::size_t bsz,
    std::size_t seqlen,
    std::size_t win_cols,
    std::size_t window_size,
    std::size_t start_pos,
    std::uint32_t grid_x,
    std::uint32_t block_x,
    hipStream_t stream) {
    if (grid_x == 0u || block_x == 0u || bsz == 0u || seqlen == 0u || win_cols == 0u) {
        return;
    }
    const std::size_t total = bsz * seqlen * win_cols;
    window_topk_idxs_kernel<<<dim3(grid_x), dim3(block_x), 0, stream>>>(
        out, total, seqlen, win_cols, window_size, start_pos);
    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace amiom::ops::detail
