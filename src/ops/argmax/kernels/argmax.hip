// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "ops/argmax/argmax_detail.hpp"

namespace amiom::ops::detail {

namespace {

// Local gfx1201 helpers (zero sibling op dependencies).
#define R4D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

using u32x4 = unsigned int __attribute__((ext_vector_type(4)));

inline constexpr std::uint32_t kArgmaxWaveSize = 32u;
inline constexpr std::uint32_t kArgmaxNumWaves = kArgmaxBlockSize / kArgmaxWaveSize;

#ifdef __HIP_DEVICE_COMPILE__
#define ARGMAX_GLOBAL __attribute__((address_space(1)))
#define ARGMAX_CONST __attribute__((address_space(4)))
#else
#define ARGMAX_GLOBAL
#define ARGMAX_CONST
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
const __device__ __forceinline__ ARGMAX_GLOBAL T* uniform_global(const T* p) {
    return (const ARGMAX_GLOBAL T*)readfirstlane_ptr(p);
}

template <class T>
const __device__ __forceinline__ ARGMAX_CONST T* uniform_const(const T* p) {
    return (const ARGMAX_CONST T*)readfirstlane_ptr(p);
}

template <class T>
__device__ __forceinline__ ARGMAX_GLOBAL T* as_global_mut(T* p) {
    return (ARGMAX_GLOBAL T*)p;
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

// Total order on IEEE-754 F32 bits:
//   NaN -> 0 < -inf (0x007FFFFF) < neg finite < -0.0 == +0.0 (0x80000000) < pos finite < +inf (0xFF800000).
// Combined with ~idx in the low 32 bits, a single unsigned u64 `>` comparison yields exact
// non-NaN > NaN ordering, lowest-ID tie-breaking (including -0.0 == +0.0), all-NaN -> 0,
// and ensures any valid element (even NaN at INT32_MAX) strictly beats empty sentinel 0ull.
__device__ __forceinline__ std::uint32_t f32_bits_to_ordered_key(std::uint32_t u) {
    const bool is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
    const std::uint32_t u_norm = (u == 0x80000000u) ? 0u : u;
    const std::uint32_t neg_mask = static_cast<std::uint32_t>(-static_cast<std::int32_t>(u_norm >> 31u));
    const std::uint32_t ordered = u_norm ^ (neg_mask | 0x80000000u);
    return is_nan ? 0u : ordered;
}

__device__ __forceinline__ std::uint64_t make_argmax_key(std::uint32_t f32_bits, std::uint32_t idx) {
    const std::uint32_t ord = f32_bits_to_ordered_key(f32_bits);
    return (static_cast<std::uint64_t>(ord) << 32u) | static_cast<std::uint64_t>(~idx);
}

template <int Ctrl>
__device__ __forceinline__ std::uint64_t dpp_xor_u64(std::uint64_t k) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int lo =
        __builtin_amdgcn_update_dpp(0, static_cast<int>(static_cast<std::uint32_t>(k)), Ctrl, 0xF, 0xF, true);
    const int hi =
        __builtin_amdgcn_update_dpp(0, static_cast<int>(static_cast<std::uint32_t>(k >> 32u)), Ctrl, 0xF, 0xF, true);
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(hi)) << 32u) |
           static_cast<std::uint64_t>(static_cast<std::uint32_t>(lo));
#else
    return k;
#endif
}

__device__ __forceinline__ std::uint64_t swap16_u64(std::uint64_t k) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int lo_in = static_cast<int>(static_cast<std::uint32_t>(k));
    const int hi_in = static_cast<int>(static_cast<std::uint32_t>(k >> 32u));
    const int lo = __builtin_amdgcn_permlanex16(lo_in, lo_in, 0x76543210u, 0xFEDCBA98u, false, false);
    const int hi = __builtin_amdgcn_permlanex16(hi_in, hi_in, 0x76543210u, 0xFEDCBA98u, false, false);
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(hi)) << 32u) |
           static_cast<std::uint64_t>(static_cast<std::uint32_t>(lo));
#else
    return k;
#endif
}

__device__ __forceinline__ std::uint64_t row16_max_u64(std::uint64_t k) {
    std::uint64_t other = dpp_xor_u64<0x168>(k);
    if (other > k) {
        k = other;
    }
    other = dpp_xor_u64<0x164>(k);
    if (other > k) {
        k = other;
    }
    other = dpp_xor_u64<0x162>(k);
    if (other > k) {
        k = other;
    }
    other = dpp_xor_u64<0x161>(k);
    if (other > k) {
        k = other;
    }
    return k;
}

__device__ __forceinline__ std::uint64_t wave32_max_u64(std::uint64_t k) {
    const std::uint64_t other = swap16_u64(k);
    if (other > k) {
        k = other;
    }
    return row16_max_u64(k);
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

template <typename Elem, bool Nontemporal>
__device__ __forceinline__ std::uint32_t load_scalar_f32_bits(const Elem* row_ptr, std::size_t idx) {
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
__global__ __launch_bounds__(kArgmaxBlockSize) R4D_WAVES(4) void argmax_kernel(
    const Elem* __restrict__ logits, std::int32_t* __restrict__ out, std::size_t rows, std::size_t vocab_size) {
    static_assert(sizeof(Elem) == 2u || sizeof(Elem) == 4u);
    constexpr std::size_t kElemsPerVec = 16u / sizeof(Elem);

    __shared__ std::uint64_t s_wave_best[kArgmaxNumWaves];  // 16 * 8 B = 128 B LDS

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & (kArgmaxWaveSize - 1u);
    const std::uint32_t wave = tid >> 5u;
    auto* out_g = as_global_mut(out);

    for (std::size_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const Elem* row_ptr = logits + r * vocab_size;
        const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(row_ptr);
        const std::size_t misalign_bytes = static_cast<std::size_t>(addr & 15u);
        const std::size_t lead_bytes = (misalign_bytes == 0u) ? 0u : (16u - misalign_bytes);
        std::size_t lead = lead_bytes / sizeof(Elem);
        if (lead > vocab_size) {
            lead = vocab_size;
        }

        std::uint64_t best = 0ull;

        // Phase 1: leading scalars up to the 16 B boundary.
        if (tid < lead) {
            const std::uint32_t f32_bits = load_scalar_f32_bits<Elem, Nontemporal>(row_ptr, tid);
            const std::uint64_t k = make_argmax_key(f32_bits, tid);
            if (k > best) {
                best = k;
            }
        }

        // Phase 2: 16 B aligned u32x4 bulk loads (4x F32 or 8x BF16).
        const std::size_t rem = vocab_size - lead;
        const std::size_t num_vecs = rem / kElemsPerVec;
        const auto* vec_ptr = reinterpret_cast<const u32x4*>(row_ptr + lead);
        if constexpr (Nontemporal) {
            const auto* vec_g = uniform_global(vec_ptr);
            for (std::size_t v = tid; v < num_vecs; v += kArgmaxBlockSize) {
                const u32x4 raw = __builtin_nontemporal_load(vec_g + v);
                const std::uint32_t base_idx = static_cast<std::uint32_t>(lead + v * kElemsPerVec);
                if constexpr (sizeof(Elem) == 4u) {
#pragma unroll
                    for (std::uint32_t i = 0u; i < 4u; ++i) {
                        const std::uint64_t k = make_argmax_key(raw[i], base_idx + i);
                        if (k > best) {
                            best = k;
                        }
                    }
                } else {
#pragma unroll
                    for (std::uint32_t i = 0u; i < 4u; ++i) {
                        const std::uint32_t w = raw[i];
                        const std::uint64_t k0 = make_argmax_key(bf16_lo_to_f32_bits(w), base_idx + 2u * i);
                        if (k0 > best) {
                            best = k0;
                        }
                        const std::uint64_t k1 = make_argmax_key(bf16_hi_to_f32_bits(w), base_idx + 2u * i + 1u);
                        if (k1 > best) {
                            best = k1;
                        }
                    }
                }
            }
        } else {
            const auto* vec_c = uniform_const(vec_ptr);
            for (std::size_t v = tid; v < num_vecs; v += kArgmaxBlockSize) {
                const u32x4 raw = vec_c[v];
                const std::uint32_t base_idx = static_cast<std::uint32_t>(lead + v * kElemsPerVec);
                if constexpr (sizeof(Elem) == 4u) {
#pragma unroll
                    for (std::uint32_t i = 0u; i < 4u; ++i) {
                        const std::uint64_t k = make_argmax_key(raw[i], base_idx + i);
                        if (k > best) {
                            best = k;
                        }
                    }
                } else {
#pragma unroll
                    for (std::uint32_t i = 0u; i < 4u; ++i) {
                        const std::uint32_t w = raw[i];
                        const std::uint64_t k0 = make_argmax_key(bf16_lo_to_f32_bits(w), base_idx + 2u * i);
                        if (k0 > best) {
                            best = k0;
                        }
                        const std::uint64_t k1 = make_argmax_key(bf16_hi_to_f32_bits(w), base_idx + 2u * i + 1u);
                        if (k1 > best) {
                            best = k1;
                        }
                    }
                }
            }
        }

        // Phase 3: trailing scalars past the last complete 16 B vector.
        const std::size_t tail_start = lead + num_vecs * kElemsPerVec;
        const std::size_t tail_count = vocab_size - tail_start;
        if (tid < tail_count) {
            const std::size_t idx = tail_start + tid;
            const std::uint32_t f32_bits = load_scalar_f32_bits<Elem, Nontemporal>(row_ptr, idx);
            const std::uint64_t k = make_argmax_key(f32_bits, static_cast<std::uint32_t>(idx));
            if (k > best) {
                best = k;
            }
        }

        // Stage 1: Wave32 DPP16 + permlanex16 reduction.
        best = wave32_max_u64(best);
        if (lane == 0u) {
            s_wave_best[wave] = best;
        }
        lds_barrier();

        // Stage 2: Wave 0 reduces the 16 wave winners in a single 16-lane DPP16 pass.
        if (wave == 0u) {
            std::uint64_t wave_key = (lane < kArgmaxNumWaves) ? s_wave_best[lane] : 0ull;
            wave_key = row16_max_u64(wave_key);
            if (lane == 0u) {
                out_g[r] = static_cast<std::int32_t>(~static_cast<std::uint32_t>(wave_key));
            }
        }

        // Uniform LDS hazard guard before next grid-stride row reuses s_wave_best.
        if (rows - r > static_cast<std::size_t>(gridDim.x)) {
            lds_barrier();
        }
    }
}

}  // namespace

void launch_argmax_kernel(
    const void* logits,
    std::int32_t* out,
    std::size_t rows,
    std::size_t vocab_size,
    DataType dtype,
    ArgmaxLaunchConfig config,
    hipStream_t stream) {
    if (rows == 0u || vocab_size == 0u || config.grid_x == 0u || config.block_x == 0u) {
        return;
    }

    const dim3 grid(config.grid_x);
    const dim3 block(config.block_x);
    const bool decode_nt = config.use_nontemporal && (rows == 1u);

    if (dtype == DataType::F32) {
        const auto* ptr = static_cast<const float*>(logits);
        if (decode_nt) {
            argmax_kernel<float, true><<<grid, block, 0, stream>>>(ptr, out, rows, vocab_size);
        } else {
            argmax_kernel<float, false><<<grid, block, 0, stream>>>(ptr, out, rows, vocab_size);
        }
    } else if (dtype == DataType::BF16) {
        const auto* ptr = static_cast<const std::uint16_t*>(logits);
        if (decode_nt) {
            argmax_kernel<std::uint16_t, true><<<grid, block, 0, stream>>>(ptr, out, rows, vocab_size);
        } else {
            argmax_kernel<std::uint16_t, false><<<grid, block, 0, stream>>>(ptr, out, rows, vocab_size);
        }
    } else {
        throw std::invalid_argument("amiom::ops::argmax: unsupported dtype " + std::string(dtype_name(dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace amiom::ops::detail
