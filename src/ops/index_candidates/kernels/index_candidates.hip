// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "ops/index_candidates/index_candidates_detail.hpp"

namespace amiom::ops::detail {

namespace {

// Local gfx1201 helpers (zero sibling op dependencies).
#define R4D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

using u32x4 = unsigned int __attribute__((ext_vector_type(4)));

inline constexpr std::uint32_t kWaveSize = 32u;
inline constexpr std::uint32_t kSelectNumWaves = kSelectBlockSize / kWaveSize;
inline constexpr std::uint32_t kRadixHistBins = 2048u;
inline constexpr std::uint32_t kPosInfKey = 0xFF800000u;

static_assert(kSelectBlockSize % kWaveSize == 0u, "kSelectBlockSize must be a multiple of Wave32");
static_assert(kSelectNumWaves <= kWaveSize, "Wave 0 scans all wave totals in one Wave32 pass");

#ifdef __HIP_DEVICE_COMPILE__
#define IC_GLOBAL __attribute__((address_space(1)))
#define IC_CONST __attribute__((address_space(4)))
#else
#define IC_GLOBAL
#define IC_CONST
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
const __device__ __forceinline__ IC_GLOBAL T* uniform_global(const T* p) {
    return (const IC_GLOBAL T*)readfirstlane_ptr(p);
}

template <class T>
const __device__ __forceinline__ IC_CONST T* uniform_const(const T* p) {
    return (const IC_CONST T*)readfirstlane_ptr(p);
}

template <class T>
__device__ __forceinline__ IC_GLOBAL T* as_global_mut(T* p) {
    return (IC_GLOBAL T*)p;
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

// Order-preserving uint32_t candidate key from IEEE-754 F32 bits:
//   NaN / -inf -> 0 (not a candidate)
//   -FLT_MAX (0x00800000) < ... < -0.0 == +0.0 (0x80000000) < ... < +FLT_MAX (0xFF7FFFFF) < +inf (0xFF800000).
__device__ __forceinline__ std::uint32_t f32_bits_to_candidate_key(std::uint32_t raw) {
    const bool is_invalid = ((raw & 0x7FFFFFFFu) > 0x7F800000u) || (raw == 0xFF800000u);
    const std::uint32_t u = (raw == 0x80000000u) ? 0u : raw;
    const std::uint32_t key = ((u & 0x80000000u) != 0u) ? ~u : (u | 0x80000000u);
    return is_invalid ? 0u : key;
}

__device__ __forceinline__ std::uint32_t wave32_ballot(bool predicate) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<std::uint32_t>(__builtin_amdgcn_ballot_w32(predicate));
#else
    return predicate ? 1u : 0u;
#endif
}

// Wave32 inclusive prefix sum via DPP16 row_shr:1,2,4,8 + readlane(15). Requires all 32 lanes active.
__device__ __forceinline__ std::uint32_t wave32_prefix_u32(std::uint32_t x, std::uint32_t lane) {
#if defined(__HIP_DEVICE_COMPILE__)
    x += static_cast<std::uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x111, 0xF, 0xF, true));
    x += static_cast<std::uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x112, 0xF, 0xF, true));
    x += static_cast<std::uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x114, 0xF, 0xF, true));
    x += static_cast<std::uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x118, 0xF, 0xF, true));
    const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(x), 15));
    return (lane >= 16u) ? (x + lo) : x;
#else
    (void)lane;
    return x;
#endif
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

__device__ __forceinline__ std::uint32_t block_excl_scan_u32(std::uint32_t v, std::uint32_t* ws, std::uint32_t* total) {
    const std::uint32_t lane = threadIdx.x & (kWaveSize - 1u);
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t inc = wave32_prefix_u32(v, lane);
    if (lane == kWaveSize - 1u) {
        ws[wave] = inc;
    }
    lds_barrier();
    if (wave == 0u) {
        const std::uint32_t w = (lane < kSelectNumWaves) ? ws[lane] : 0u;
        const std::uint32_t wi = wave32_prefix_u32(w, lane);
        if (lane < kSelectNumWaves) {
            ws[lane] = wi - w;
        }
        if (lane == kSelectNumWaves - 1u) {
            ws[kSelectNumWaves] = wi;
        }
    }
    lds_barrier();
    const std::uint32_t r = ws[wave] + inc - v;
    *total = ws[kSelectNumWaves];
    lds_barrier();
    return r;
}

struct RadixShared {
    std::uint32_t hist[kRadixHistBins];
    std::uint32_t ws[kSelectNumWaves + 1u];
    std::uint32_t prefix;
    std::uint32_t need;
    std::uint32_t total;
    std::uint32_t all;
    std::uint32_t digit;
};

static_assert(sizeof(RadixShared) == 8280u, "RadixShared layout matches LDS budget");
static_assert(
    sizeof(RadixShared) + static_cast<std::size_t>(kSelectKeyCacheCap) * sizeof(std::uint32_t) <= 32768u,
    "Total LDS must stay <= 32,768 B for 2 CTAs/CU");

// Finds the highest digit whose cumulative count from the top reaches s->need (4 bins/thread for 512 threads).
__device__ __forceinline__ void find_digit(RadixShared* s, std::uint32_t nbins) {
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t need = s->need;
    const std::uint32_t r0 = 4u * t;
    const std::uint32_t c0 = (r0 + 0u < nbins) ? s->hist[nbins - 1u - (r0 + 0u)] : 0u;
    const std::uint32_t c1 = (r0 + 1u < nbins) ? s->hist[nbins - 1u - (r0 + 1u)] : 0u;
    const std::uint32_t c2 = (r0 + 2u < nbins) ? s->hist[nbins - 1u - (r0 + 2u)] : 0u;
    const std::uint32_t c3 = (r0 + 3u < nbins) ? s->hist[nbins - 1u - (r0 + 3u)] : 0u;

    std::uint32_t total = 0u;
    const std::uint32_t above = block_excl_scan_u32(c0 + c1 + c2 + c3, s->ws, &total);

    if (c0 != 0u && above < need && need <= above + c0) {
        s->digit = nbins - 1u - (r0 + 0u);
        s->need = need - above;
    } else if (c1 != 0u && above + c0 < need && need <= above + c0 + c1) {
        s->digit = nbins - 1u - (r0 + 1u);
        s->need = need - above - c0;
    } else if (c2 != 0u && above + c0 + c1 < need && need <= above + c0 + c1 + c2) {
        s->digit = nbins - 1u - (r0 + 2u);
        s->need = need - above - c0 - c1;
    } else if (c3 != 0u && above + c0 + c1 + c2 < need && need <= above + c0 + c1 + c2 + c3) {
        s->digit = nbins - 1u - (r0 + 3u);
        s->need = need - above - c0 - c1 - c2;
    }
    if (t == 0u) {
        s->total = total;
    }
    lds_barrier();
}

template <typename Elem, bool Nontemporal, bool ScoresAreBlockMax>
struct RowBlockEvaluator {
    const Elem* row_ptr;
    std::size_t width;
    std::size_t block_size;
    std::size_t eff_len;
    std::size_t pin;
    std::size_t last_valid_block;
    bool has_valid;
    bool vec_b8_aligned;

    __device__ __forceinline__ std::uint32_t load_scalar_bits(std::size_t idx) const {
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

    __device__ __forceinline__ std::uint32_t operator()(std::uint32_t b) const {
        const std::size_t blk = static_cast<std::size_t>(b);
        if (blk == pin) {
            return kPosInfKey;
        }
        if constexpr (ScoresAreBlockMax) {
            if (!has_valid || blk > last_valid_block) {
                return 0u;
            }
            return f32_bits_to_candidate_key(load_scalar_bits(blk));
        } else {
            const std::size_t j0 = blk * block_size;
            if (j0 >= eff_len) {
                return 0u;
            }
            if (vec_b8_aligned && j0 + 8u <= eff_len) {
                const auto* vec_ptr = reinterpret_cast<const u32x4*>(row_ptr);
                std::uint32_t best = 0u;
                if constexpr (sizeof(Elem) == 2u) {
                    const u32x4 raw = Nontemporal ? __builtin_nontemporal_load(uniform_global(vec_ptr) + blk)
                                                  : uniform_const(vec_ptr)[blk];
#pragma unroll
                    for (std::uint32_t i = 0u; i < 4u; ++i) {
                        const std::uint32_t w = raw[i];
                        const std::uint32_t k0 = f32_bits_to_candidate_key(bf16_lo_to_f32_bits(w));
                        if (k0 > best) {
                            best = k0;
                        }
                        const std::uint32_t k1 = f32_bits_to_candidate_key(bf16_hi_to_f32_bits(w));
                        if (k1 > best) {
                            best = k1;
                        }
                    }
                } else {
                    const std::size_t v0 = blk * 2u;
                    const u32x4 raw0 = Nontemporal ? __builtin_nontemporal_load(uniform_global(vec_ptr) + v0)
                                                   : uniform_const(vec_ptr)[v0];
                    const u32x4 raw1 = Nontemporal ? __builtin_nontemporal_load(uniform_global(vec_ptr) + v0 + 1u)
                                                   : uniform_const(vec_ptr)[v0 + 1u];
#pragma unroll
                    for (std::uint32_t i = 0u; i < 4u; ++i) {
                        const std::uint32_t k0 = f32_bits_to_candidate_key(raw0[i]);
                        if (k0 > best) {
                            best = k0;
                        }
                        const std::uint32_t k1 = f32_bits_to_candidate_key(raw1[i]);
                        if (k1 > best) {
                            best = k1;
                        }
                    }
                }
                return best;
            }

            const std::size_t j1 = (j0 + block_size < eff_len) ? (j0 + block_size) : eff_len;
            std::uint32_t best = 0u;
            for (std::size_t j = j0; j < j1; ++j) {
                const std::uint32_t k = f32_bits_to_candidate_key(load_scalar_bits(j));
                if (k > best) {
                    best = k;
                }
            }
            return best;
        }
    }
};

template <typename Elem, bool Nontemporal, bool ScoresAreBlockMax>
__device__ __forceinline__ RowBlockEvaluator<Elem, Nontemporal, ScoresAreBlockMax> make_row_evaluator(
    const Elem* row_ptr, std::int32_t len, std::size_t width, std::size_t num_blocks, std::size_t block_size) {
    const bool has_valid = (len >= 1);
    const std::size_t eff_len =
        has_valid ? ((static_cast<std::size_t>(len) < width) ? static_cast<std::size_t>(len) : width) : 0u;
    const std::size_t last_valid_block = has_valid ? (static_cast<std::size_t>(len - 1) / block_size) : 0u;
    const std::size_t pin = (has_valid && last_valid_block < num_blocks) ? last_valid_block : ~std::size_t{0};
    const bool vec_b8_aligned =
        (!ScoresAreBlockMax) && (block_size == 8u) && ((reinterpret_cast<std::uintptr_t>(row_ptr) & 15u) == 0u);
    return RowBlockEvaluator<Elem, Nontemporal, ScoresAreBlockMax>{
        .row_ptr = row_ptr,
        .width = width,
        .block_size = block_size,
        .eff_len = eff_len,
        .pin = pin,
        .last_valid_block = last_valid_block,
        .has_valid = has_valid,
        .vec_b8_aligned = vec_b8_aligned,
    };
}

__global__ __launch_bounds__(kFillNeg1BlockSize)
    R4D_WAVES(4) void fill_neg1_kernel(std::int32_t* __restrict__ out, std::size_t total_elems) {
    auto* out_g = as_global_mut(out);
    const std::size_t start =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kFillNeg1BlockSize) + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(kFillNeg1BlockSize);
    for (std::size_t i = start; i < total_elems; i += stride) {
        out_g[i] = -1;
    }
}

// Fast path (num_blocks <= topk_blocks) without top_blocks_out: 0 B LDS, zero barriers.
template <typename Elem, bool Nontemporal, bool ScoresAreBlockMax>
__global__ __launch_bounds__(kSelectBlockSize) R4D_WAVES(4) void select_candidate_fast_mask_only_kernel(
    const Elem* __restrict__ scores,
    const std::int32_t* __restrict__ compress_lens,
    std::uint32_t* __restrict__ mask_out,
    std::size_t rows,
    std::size_t width,
    std::uint32_t num_blocks,
    std::size_t mask_words,
    std::size_t block_size) {
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & (kWaveSize - 1u);
    const auto* lens_c = uniform_const(compress_lens);

    for (std::size_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const std::int32_t len = lens_c[r];
        const auto eval = make_row_evaluator<Elem, Nontemporal, ScoresAreBlockMax>(
            scores + r * width, len, width, num_blocks, block_size);
        auto* mask_row = as_global_mut(mask_out + r * mask_words);

        for (std::uint32_t b0 = 0u; b0 < num_blocks; b0 += kSelectBlockSize) {
            const std::uint32_t b = b0 + tid;
            const bool valid_b = (b < num_blocks);
            const bool take = valid_b && (eval(b) != 0u);
            const std::uint32_t word = wave32_ballot(take);
            if (lane == 0u && valid_b) {
                mask_row[b >> 5u] = word;
            }
        }
    }
}

// Fast path (num_blocks <= topk_blocks) with top_blocks_out: 68 B LDS.
template <typename Elem, bool Nontemporal, bool ScoresAreBlockMax>
__global__ __launch_bounds__(kSelectBlockSize) R4D_WAVES(4) void select_candidate_fast_with_top_kernel(
    const Elem* __restrict__ scores,
    const std::int32_t* __restrict__ compress_lens,
    std::uint32_t* __restrict__ mask_out,
    std::int32_t* __restrict__ top_blocks_out,
    std::size_t rows,
    std::size_t width,
    std::uint32_t num_blocks,
    std::size_t mask_words,
    std::size_t block_size,
    std::size_t topk_blocks) {
    __shared__ std::uint32_t s_ws[kSelectNumWaves + 1u];  // 68 B LDS

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & (kWaveSize - 1u);
    const auto* lens_c = uniform_const(compress_lens);

    for (std::size_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const std::int32_t len = lens_c[r];
        const auto eval = make_row_evaluator<Elem, Nontemporal, ScoresAreBlockMax>(
            scores + r * width, len, width, num_blocks, block_size);
        auto* mask_row = as_global_mut(mask_out + r * mask_words);
        auto* top_row = as_global_mut(top_blocks_out + r * topk_blocks);

        std::uint32_t taken_count = 0u;
        for (std::uint32_t b0 = 0u; b0 < num_blocks; b0 += kSelectBlockSize) {
            const std::uint32_t b = b0 + tid;
            const bool valid_b = (b < num_blocks);
            const bool take = valid_b && (eval(b) != 0u);
            const std::uint32_t word = wave32_ballot(take);
            if (lane == 0u && valid_b) {
                mask_row[b >> 5u] = word;
            }
            std::uint32_t tot = 0u;
            const std::uint32_t ex = block_excl_scan_u32(take ? 1u : 0u, s_ws, &tot);
            if (take) {
                top_row[static_cast<std::size_t>(taken_count) + ex] = static_cast<std::int32_t>(b);
            }
            taken_count += tot;
        }
        for (std::size_t k = static_cast<std::size_t>(taken_count) + tid; k < topk_blocks; k += kSelectBlockSize) {
            top_row[k] = -1;
        }
    }
}

// Radix path (num_blocks > topk_blocks): 8,280 B (uncached) or 24,664 B (cached) LDS <= 32,768 B.
template <typename Elem, bool Nontemporal, bool ScoresAreBlockMax, bool UseLdsCache>
__global__ __launch_bounds__(kSelectBlockSize) R4D_WAVES(4) void select_candidate_radix_kernel(
    const Elem* __restrict__ scores,
    const std::int32_t* __restrict__ compress_lens,
    std::uint32_t* __restrict__ mask_out,
    std::int32_t* __restrict__ top_blocks_out,
    std::size_t rows,
    std::size_t width,
    std::uint32_t num_blocks,
    std::size_t mask_words,
    std::size_t block_size,
    std::uint32_t topk_blocks) {
    __shared__ RadixShared s;
    __shared__ std::uint32_t s_cache[UseLdsCache ? kSelectKeyCacheCap : 1u];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & (kWaveSize - 1u);
    const auto* lens_c = uniform_const(compress_lens);

    for (std::size_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const std::int32_t len = lens_c[r];
        const auto eval = make_row_evaluator<Elem, Nontemporal, ScoresAreBlockMax>(
            scores + r * width, len, width, num_blocks, block_size);
        auto* mask_row = as_global_mut(mask_out + r * mask_words);
        auto* top_row = (top_blocks_out != nullptr)
                            ? as_global_mut(top_blocks_out + r * static_cast<std::size_t>(topk_blocks))
                            : nullptr;

        // Pass 0: 11-bit MSB histogram (bits 31..21) + optional LDS key cache population.
        for (std::uint32_t i = tid; i < kRadixHistBins; i += kSelectBlockSize) {
            s.hist[i] = 0u;
        }
        if (tid == 0u) {
            s.need = topk_blocks;
            s.prefix = 0u;
            s.all = 0u;
        }
        lds_barrier();

        {
            std::uint32_t cur = ~0u;
            std::uint32_t cnt = 0u;
            for (std::uint32_t b = tid; b < num_blocks; b += kSelectBlockSize) {
                const std::uint32_t key = eval(b);
                if constexpr (UseLdsCache) {
                    s_cache[b] = key;
                }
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
            if (cnt != 0u) {
                atomicAdd(&s.hist[cur], cnt);
            }
        }
        lds_barrier();

        find_digit(&s, kRadixHistBins);

        if (s.total <= topk_blocks) {
            lds_barrier();
            if (tid == 0u) {
                s.all = 1u;
            }
            lds_barrier();
        } else {
            std::uint32_t prefix = s.digit;
            for (int pass = 1; pass < 3; ++pass) {
                const std::uint32_t shift = (pass == 1) ? 10u : 0u;
                const std::uint32_t nbits = (pass == 1) ? 11u : 10u;
                const std::uint32_t hi = shift + nbits;
                const std::uint32_t nbins = 1u << nbits;
                const std::uint32_t mask = nbins - 1u;

                lds_barrier();
                for (std::uint32_t i = tid; i < nbins; i += kSelectBlockSize) {
                    s.hist[i] = 0u;
                }
                lds_barrier();

                std::uint32_t cur = ~0u;
                std::uint32_t cnt = 0u;
                for (std::uint32_t b = tid; b < num_blocks; b += kSelectBlockSize) {
                    const std::uint32_t key = UseLdsCache ? s_cache[b] : eval(b);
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
                if (cnt != 0u) {
                    atomicAdd(&s.hist[cur], cnt);
                }
                lds_barrier();

                find_digit(&s, nbins);
                prefix = (prefix << nbits) | s.digit;
            }
            lds_barrier();
            if (tid == 0u) {
                s.prefix = prefix;
            }
            lds_barrier();
        }

        // Emit pass: walk blocks in index order, ballot into U32 mask words, compact ascending top_blocks_out.
        const bool all = (s.all != 0u);
        const std::uint32_t thresh = all ? 0u : s.prefix;
        const std::uint32_t need = all ? 0u : s.need;
        std::uint32_t base_gt = 0u;
        std::uint32_t base_eq = 0u;

        for (std::uint32_t b0 = 0u; b0 < num_blocks; b0 += kSelectBlockSize) {
            const std::uint32_t b = b0 + tid;
            const bool valid_b = (b < num_blocks);
            const std::uint32_t key = valid_b ? (UseLdsCache ? s_cache[b] : eval(b)) : 0u;
            const std::uint32_t gt = (key > thresh) ? 1u : 0u;
            const std::uint32_t eq = (!all && key == thresh) ? 1u : 0u;

            std::uint32_t tot = 0u;
            const std::uint32_t ex = block_excl_scan_u32(gt | (eq << 16u), s.ws, &tot);
            const std::uint32_t eq_rank = base_eq + (ex >> 16u);
            const bool take = (gt != 0u) || ((eq != 0u) && (eq_rank < need));

            const std::uint32_t word = wave32_ballot(take);
            if (lane == 0u && valid_b) {
                mask_row[b >> 5u] = word;
            }
            if (top_row != nullptr && take) {
                const std::uint32_t eq_before = (eq_rank < need) ? eq_rank : need;
                const std::uint32_t out_idx = base_gt + (ex & 0xFFFFu) + eq_before;
                top_row[out_idx] = static_cast<std::int32_t>(b);
            }

            base_gt += (tot & 0xFFFFu);
            base_eq += (tot >> 16u);
        }

        if (top_row != nullptr) {
            const std::uint32_t taken = base_gt + ((base_eq < need) ? base_eq : need);
            for (std::uint32_t k = taken + tid; k < topk_blocks; k += kSelectBlockSize) {
                top_row[k] = -1;
            }
        }

        if (rows - r > static_cast<std::size_t>(gridDim.x)) {
            lds_barrier();
        }
    }
}

template <typename Elem, bool Nontemporal, bool ScoresAreBlockMax>
void dispatch_select_typed(
    const Elem* scores,
    const std::int32_t* compress_lens,
    std::uint32_t* mask_out,
    std::int32_t* top_blocks_out,
    const SelectCandidateDims& dims,
    SelectLaunchConfig config,
    hipStream_t stream) {
    const dim3 grid(config.grid_x);
    const dim3 block(config.block_x);
    const auto num_blocks_u32 = static_cast<std::uint32_t>(dims.num_blocks);

    if (config.path == SelectKernelPath::Fast) {
        if (top_blocks_out == nullptr) {
            select_candidate_fast_mask_only_kernel<Elem, Nontemporal, ScoresAreBlockMax><<<grid, block, 0, stream>>>(
                scores,
                compress_lens,
                mask_out,
                dims.rows,
                dims.width,
                num_blocks_u32,
                dims.mask_words,
                dims.block_size);
        } else {
            select_candidate_fast_with_top_kernel<Elem, Nontemporal, ScoresAreBlockMax><<<grid, block, 0, stream>>>(
                scores,
                compress_lens,
                mask_out,
                top_blocks_out,
                dims.rows,
                dims.width,
                num_blocks_u32,
                dims.mask_words,
                dims.block_size,
                dims.topk_blocks);
        }
        return;
    }

    const auto topk_u32 = static_cast<std::uint32_t>(dims.topk_blocks);
    if (config.use_lds_cache) {
        select_candidate_radix_kernel<Elem, Nontemporal, ScoresAreBlockMax, true><<<grid, block, 0, stream>>>(
            scores,
            compress_lens,
            mask_out,
            top_blocks_out,
            dims.rows,
            dims.width,
            num_blocks_u32,
            dims.mask_words,
            dims.block_size,
            topk_u32);
    } else {
        select_candidate_radix_kernel<Elem, Nontemporal, ScoresAreBlockMax, false><<<grid, block, 0, stream>>>(
            scores,
            compress_lens,
            mask_out,
            top_blocks_out,
            dims.rows,
            dims.width,
            num_blocks_u32,
            dims.mask_words,
            dims.block_size,
            topk_u32);
    }
}

template <typename RawElem, bool Nontemporal>
__global__ __launch_bounds__(kMaskBlockSize) R4D_WAVES(4) void apply_candidate_mask_kernel(
    const RawElem* scores,
    const std::uint32_t* __restrict__ candidate_mask,
    RawElem* out,
    std::size_t rows,
    std::size_t width,
    std::size_t mask_words,
    std::size_t block_size) {
    static_assert(sizeof(RawElem) == 2u || sizeof(RawElem) == 4u);
    constexpr std::size_t kElemsPerVec = 16u / sizeof(RawElem);
    constexpr RawElem kNegInfScalar =
        (sizeof(RawElem) == 4u) ? static_cast<RawElem>(0xFF800000u) : static_cast<RawElem>(0xFF80u);
    constexpr std::uint32_t kNegInfWord = (sizeof(RawElem) == 4u) ? 0xFF800000u : 0xFF80FF80u;
    const u32x4 neg_inf_vec = {kNegInfWord, kNegInfWord, kNegInfWord, kNegInfWord};

    const std::size_t col_start =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kMaskBlockSize) + threadIdx.x;
    const std::size_t col_stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(kMaskBlockSize);

    for (std::size_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const RawElem* row_in = scores + r * width;
        RawElem* row_out = out + r * width;
        const bool in_place = (row_in == row_out);
        const auto* mask_c = uniform_const(candidate_mask + r * mask_words);

        const std::uintptr_t in_addr = reinterpret_cast<std::uintptr_t>(row_in);
        const std::uintptr_t out_addr = reinterpret_cast<std::uintptr_t>(row_out);
        const bool can_vec = (((in_addr | out_addr) & 15u) == 0u) && ((block_size % kElemsPerVec) == 0u);

        if (can_vec) {
            const std::size_t num_vecs = width / kElemsPerVec;
            const std::size_t vecs_per_block = block_size / kElemsPerVec;
            const auto* in_vec = reinterpret_cast<const u32x4*>(row_in);
            auto* out_vec_g = as_global_mut(reinterpret_cast<u32x4*>(row_out));

            for (std::size_t v = col_start; v < num_vecs; v += col_stride) {
                const std::size_t b = (vecs_per_block == 1u) ? v : (v / vecs_per_block);
                const bool keep = ((mask_c[b >> 5u] >> (b & 31u)) & 1u) != 0u;
                if (!keep) {
                    out_vec_g[v] = neg_inf_vec;
                } else if (!in_place) {
                    if constexpr (Nontemporal) {
                        out_vec_g[v] = __builtin_nontemporal_load(uniform_global(in_vec) + v);
                    } else {
                        out_vec_g[v] = uniform_const(in_vec)[v];
                    }
                }
            }

            const std::size_t tail_start = num_vecs * kElemsPerVec;
            auto* out_g = as_global_mut(row_out);
            for (std::size_t t = tail_start + col_start; t < width; t += col_stride) {
                const std::size_t b = t / block_size;
                const bool keep = ((mask_c[b >> 5u] >> (b & 31u)) & 1u) != 0u;
                if (!keep) {
                    out_g[t] = kNegInfScalar;
                } else if (!in_place) {
                    if constexpr (Nontemporal) {
                        out_g[t] = __builtin_nontemporal_load(uniform_global(row_in) + t);
                    } else {
                        out_g[t] = uniform_const(row_in)[t];
                    }
                }
            }
        } else {
            auto* out_g = as_global_mut(row_out);
            for (std::size_t t = col_start; t < width; t += col_stride) {
                const std::size_t b = t / block_size;
                const bool keep = ((mask_c[b >> 5u] >> (b & 31u)) & 1u) != 0u;
                if (!keep) {
                    out_g[t] = kNegInfScalar;
                } else if (!in_place) {
                    if constexpr (Nontemporal) {
                        out_g[t] = __builtin_nontemporal_load(uniform_global(row_in) + t);
                    } else {
                        out_g[t] = uniform_const(row_in)[t];
                    }
                }
            }
        }
    }
}

}  // namespace

void launch_select_candidate_blocks_kernel(
    const void* scores,
    const std::int32_t* compress_lens,
    std::uint32_t* mask_out,
    std::int32_t* top_blocks_out,
    const SelectCandidateDims& dims,
    DataType scores_dtype,
    SelectLaunchConfig config,
    hipStream_t stream) {
    if (config.path == SelectKernelPath::Noop || config.grid_x == 0u || config.block_x == 0u) {
        return;
    }

    if (config.path == SelectKernelPath::FillNeg1Only) {
        if (top_blocks_out != nullptr) {
            const dim3 grid(config.grid_x);
            const dim3 block(config.block_x);
            fill_neg1_kernel<<<grid, block, 0, stream>>>(top_blocks_out, dims.rows * dims.topk_blocks);
            AMIOM_HIP_CHECK(hipGetLastError());
        }
        return;
    }

    const bool decode_nt = config.use_nontemporal && (dims.rows == 1u);

    if (dims.scores_are_block_max) {
        const auto* ptr = static_cast<const float*>(scores);
        if (decode_nt) {
            dispatch_select_typed<float, true, true>(
                ptr, compress_lens, mask_out, top_blocks_out, dims, config, stream);
        } else {
            dispatch_select_typed<float, false, true>(
                ptr, compress_lens, mask_out, top_blocks_out, dims, config, stream);
        }
    } else if (scores_dtype == DataType::F32) {
        const auto* ptr = static_cast<const float*>(scores);
        if (decode_nt) {
            dispatch_select_typed<float, true, false>(
                ptr, compress_lens, mask_out, top_blocks_out, dims, config, stream);
        } else {
            dispatch_select_typed<float, false, false>(
                ptr, compress_lens, mask_out, top_blocks_out, dims, config, stream);
        }
    } else if (scores_dtype == DataType::BF16) {
        const auto* ptr = static_cast<const std::uint16_t*>(scores);
        if (decode_nt) {
            dispatch_select_typed<std::uint16_t, true, false>(
                ptr, compress_lens, mask_out, top_blocks_out, dims, config, stream);
        } else {
            dispatch_select_typed<std::uint16_t, false, false>(
                ptr, compress_lens, mask_out, top_blocks_out, dims, config, stream);
        }
    } else {
        throw std::invalid_argument(
            "amiom::ops::select_candidate_blocks: unsupported dtype " + std::string(dtype_name(scores_dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_apply_candidate_mask_kernel(
    const void* scores,
    const std::uint32_t* candidate_mask,
    void* out,
    const ApplyMaskDims& dims,
    DataType scores_dtype,
    MaskLaunchConfig config,
    hipStream_t stream) {
    if (dims.rows == 0u || dims.width == 0u || config.grid_x == 0u || config.grid_y == 0u || config.block_x == 0u) {
        return;
    }

    const dim3 grid(config.grid_x, config.grid_y);
    const dim3 block(config.block_x);
    const bool decode_nt = config.use_nontemporal && (dims.rows == 1u);

    if (scores_dtype == DataType::F32) {
        const auto* in_ptr = static_cast<const std::uint32_t*>(scores);
        auto* out_ptr = static_cast<std::uint32_t*>(out);
        if (decode_nt) {
            apply_candidate_mask_kernel<std::uint32_t, true><<<grid, block, 0, stream>>>(
                in_ptr, candidate_mask, out_ptr, dims.rows, dims.width, dims.mask_words, dims.block_size);
        } else {
            apply_candidate_mask_kernel<std::uint32_t, false><<<grid, block, 0, stream>>>(
                in_ptr, candidate_mask, out_ptr, dims.rows, dims.width, dims.mask_words, dims.block_size);
        }
    } else if (scores_dtype == DataType::BF16) {
        const auto* in_ptr = static_cast<const std::uint16_t*>(scores);
        auto* out_ptr = static_cast<std::uint16_t*>(out);
        if (decode_nt) {
            apply_candidate_mask_kernel<std::uint16_t, true><<<grid, block, 0, stream>>>(
                in_ptr, candidate_mask, out_ptr, dims.rows, dims.width, dims.mask_words, dims.block_size);
        } else {
            apply_candidate_mask_kernel<std::uint16_t, false><<<grid, block, 0, stream>>>(
                in_ptr, candidate_mask, out_ptr, dims.rows, dims.width, dims.mask_words, dims.block_size);
        }
    } else {
        throw std::invalid_argument(
            "amiom::ops::apply_candidate_mask: unsupported dtype " + std::string(dtype_name(scores_dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace amiom::ops::detail
