// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "ops/linear/linear_detail.hpp"

#define AMIOM_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

namespace amiom::ops::detail {

namespace {

using u32x2 = unsigned int __attribute__((ext_vector_type(2)));
using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
using i2v = int __attribute__((ext_vector_type(2)));
using f8v = float __attribute__((ext_vector_type(8)));
using f2v = float __attribute__((ext_vector_type(2)));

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
    const std::uintptr_t u = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(u));
    const std::uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(u >> 32));
    const std::uintptr_t uniform_u = (static_cast<std::uintptr_t>(hi) << 32) | static_cast<std::uintptr_t>(lo);
    return (ConstPtr<T>)uniform_u;
}

__device__ __forceinline__ float swap16(float x) {
    return __uint_as_float(
        static_cast<std::uint32_t>(__builtin_amdgcn_permlanex16(
            static_cast<int>(__float_as_uint(x)),
            static_cast<int>(__float_as_uint(x)),
            0x76543210u,
            0xFEDCBA98u,
            false,
            false)));
}

template <int Ctrl>
__device__ __forceinline__ float dpp_xor_add(float v) {
    return v + __uint_as_float(
                   static_cast<std::uint32_t>(
                       __builtin_amdgcn_update_dpp(0, static_cast<int>(__float_as_uint(v)), Ctrl, 0xF, 0xF, true)));
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += swap16(v);
    v = dpp_xor_add<0x168>(v);
    v = dpp_xor_add<0x164>(v);
    v = dpp_xor_add<0x162>(v);
    v = dpp_xor_add<0x161>(v);
    return v;
}

__device__ __forceinline__ float bf16w_lo(std::uint32_t w) { return __uint_as_float(w << 16); }

__device__ __forceinline__ float bf16w_hi(std::uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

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

__device__ __forceinline__ float ue8m0_to_f32(std::uint8_t s) {
    std::uint32_t bits = static_cast<std::uint32_t>(s) << 23;
    bits = (s == 0u) ? 0x00400000u : bits;
    bits = (s == 255u) ? 0x7FC00000u : bits;
    return __uint_as_float(bits);
}

#if !__has_builtin(__builtin_amdgcn_cvt_pk_f32_fp8)
__device__ __forceinline__ float e4m3_byte_to_f32(std::uint32_t b) {
#if __has_builtin(__builtin_amdgcn_cvt_f32_fp8)
    return __builtin_amdgcn_cvt_f32_fp8(b, 0);
#else
    const std::uint32_t sign = (b & 0x80u) << 24;
    const std::uint32_t ex = (b >> 3) & 0x0Fu;
    const std::uint32_t mn = b & 0x07u;
    const float nrm = __uint_as_float(((ex + 120u) << 23) | (mn << 20));
    const float sub = static_cast<float>(mn) * (1.0f / 512.0f);
    return __uint_as_float(__float_as_uint(ex ? nrm : sub) | sign);
#endif
}
#endif

template <bool Hi>
__device__ __forceinline__ f2v e4m3_pk_to_f32(std::uint32_t word) {
#if __has_builtin(__builtin_amdgcn_cvt_pk_f32_fp8)
    return __builtin_amdgcn_cvt_pk_f32_fp8(word, Hi);
#else
    constexpr std::uint32_t kShift = Hi ? 16u : 0u;
    f2v r;
    r[0] = e4m3_byte_to_f32((word >> kShift) & 0xFFu);
    r[1] = e4m3_byte_to_f32((word >> (kShift + 8u)) & 0xFFu);
    return r;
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

__device__ __forceinline__ void lds_barrier_signal() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
#else
    lds_barrier();
#endif
}

__device__ __forceinline__ void lds_barrier_wait() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    __builtin_amdgcn_s_barrier_wait(-1);
#endif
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

template <bool NonTemporal>
__device__ __forceinline__ std::uint8_t load_u8(const std::uint8_t* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(as_global<std::uint8_t>(p));
    } else {
        return *as_global<std::uint8_t>(p);
    }
}

template <bool NonTemporal, bool Aligned8>
__device__ __forceinline__ u32x2 load_u32x2_bytes(const std::uint8_t* p) {
    if constexpr (Aligned8) {
        if constexpr (NonTemporal) {
            return __builtin_nontemporal_load(as_global<u32x2>(p));
        } else {
            return *as_global<u32x2>(p);
        }
    } else {
        std::uint32_t w0 = 0u;
        std::uint32_t w1 = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w0 |= static_cast<std::uint32_t>(load_u8<NonTemporal>(p + i)) << (8 * i);
            w1 |= static_cast<std::uint32_t>(load_u8<NonTemporal>(p + 4 + i)) << (8 * i);
        }
        return u32x2{w0, w1};
    }
}

template <bool Aligned16>
__device__ __forceinline__ u32x4 load_16b_fp8(const std::uint8_t* p) {
    if constexpr (Aligned16) {
        return *as_global<u32x4>(p);
    } else {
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

__device__ __forceinline__ float dot8_fp8(u32x2 a_pair, f2v w0_lo, f2v w0_hi, f2v w1_lo, f2v w1_hi) {
    const f2v a0_lo = e4m3_pk_to_f32<false>(a_pair[0]);
    const f2v a0_hi = e4m3_pk_to_f32<true>(a_pair[0]);
    const f2v a1_lo = e4m3_pk_to_f32<false>(a_pair[1]);
    const f2v a1_hi = e4m3_pk_to_f32<true>(a_pair[1]);
    float d = a0_lo[0] * w0_lo[0];
    d = __builtin_fmaf(a0_lo[1], w0_lo[1], d);
    d = __builtin_fmaf(a0_hi[0], w0_hi[0], d);
    d = __builtin_fmaf(a0_hi[1], w0_hi[1], d);
    d = __builtin_fmaf(a1_lo[0], w1_lo[0], d);
    d = __builtin_fmaf(a1_lo[1], w1_lo[1], d);
    d = __builtin_fmaf(a1_hi[0], w1_hi[0], d);
    d = __builtin_fmaf(a1_hi[1], w1_hi[1], d);
    return d;
}

template <bool NonTemporal>
__device__ __forceinline__ u32x4 load_u32x4(const void* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(as_global<u32x4>(p));
    } else {
        return *as_global<u32x4>(p);
    }
}

struct F32Traits {
    using Elem = float;
    static constexpr std::size_t kElemsPerVec = 4u;

    template <bool NonTemporal>
    __device__ __forceinline__ static float load_global(const Elem* p) {
        if constexpr (NonTemporal) {
            return __builtin_nontemporal_load(as_global<Elem>(p));
        } else {
            return *as_global<Elem>(p);
        }
    }

    __device__ __forceinline__ static float load_const(ConstPtr<Elem> p, std::size_t idx) { return p[idx]; }

    __device__ __forceinline__ static float fma_vec(u32x4 a, u32x4 w, float acc) {
        acc = __builtin_fmaf(__uint_as_float(a[0]), __uint_as_float(w[0]), acc);
        acc = __builtin_fmaf(__uint_as_float(a[1]), __uint_as_float(w[1]), acc);
        acc = __builtin_fmaf(__uint_as_float(a[2]), __uint_as_float(w[2]), acc);
        acc = __builtin_fmaf(__uint_as_float(a[3]), __uint_as_float(w[3]), acc);
        return acc;
    }

    __device__ __forceinline__ static void store_scalar(Elem* p, float v) { *p = v; }
};

struct Bf16Traits {
    using Elem = std::uint16_t;
    static constexpr std::size_t kElemsPerVec = 8u;

    template <bool NonTemporal>
    __device__ __forceinline__ static float load_global(const Elem* p) {
        std::uint32_t u = 0u;
        if constexpr (NonTemporal) {
            u = static_cast<std::uint32_t>(__builtin_nontemporal_load(as_global<Elem>(p)));
        } else {
            u = static_cast<std::uint32_t>(*as_global<Elem>(p));
        }
        return __uint_as_float(u << 16);
    }

    __device__ __forceinline__ static float load_const(ConstPtr<Elem> p, std::size_t idx) {
        return __uint_as_float(static_cast<std::uint32_t>(p[idx]) << 16);
    }

    __device__ __forceinline__ static float fma_vec(u32x4 a, u32x4 w, float acc) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc = __builtin_fmaf(bf16w_lo(a[i]), bf16w_lo(w[i]), acc);
            acc = __builtin_fmaf(bf16w_hi(a[i]), bf16w_hi(w[i]), acc);
        }
        return acc;
    }

    __device__ __forceinline__ static void store_scalar(Elem* p, float v) { *p = f32_to_bf16_bits(v); }
};

struct F16Traits {
    using Elem = std::uint16_t;
    static constexpr std::size_t kElemsPerVec = 8u;

    template <bool NonTemporal>
    __device__ __forceinline__ static float load_global(const Elem* p) {
        std::uint16_t h = 0u;
        if constexpr (NonTemporal) {
            h = __builtin_nontemporal_load(as_global<Elem>(p));
        } else {
            h = *as_global<Elem>(p);
        }
        return __half2float(__builtin_bit_cast(__half, h));
    }

    __device__ __forceinline__ static float load_const(ConstPtr<Elem> p, std::size_t idx) {
        return __half2float(__builtin_bit_cast(__half, p[idx]));
    }

    __device__ __forceinline__ static float fma_vec(u32x4 a, u32x4 w, float acc) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a0 = __half2float(__builtin_bit_cast(__half, static_cast<std::uint16_t>(a[i] & 0xFFFFu)));
            const float a1 = __half2float(__builtin_bit_cast(__half, static_cast<std::uint16_t>(a[i] >> 16)));
            const float w0 = __half2float(__builtin_bit_cast(__half, static_cast<std::uint16_t>(w[i] & 0xFFFFu)));
            const float w1 = __half2float(__builtin_bit_cast(__half, static_cast<std::uint16_t>(w[i] >> 16)));
            acc = __builtin_fmaf(a0, w0, acc);
            acc = __builtin_fmaf(a1, w1, acc);
        }
        return acc;
    }

    __device__ __forceinline__ static void store_scalar(Elem* p, float v) {
        *p = __builtin_bit_cast(std::uint16_t, __float2half(v));
    }
};

template <typename Traits, bool IsM1>
__global__ AMIOM_WAVES(4) void skinny_dense_nt_kernel(
    const typename Traits::Elem* __restrict__ a,
    const typename Traits::Elem* __restrict__ w,
    typename Traits::Elem* __restrict__ out,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    std::size_t lda,
    std::size_t stride_a,
    std::size_t ldw,
    std::size_t stride_w,
    std::size_t ldc,
    std::size_t stride_c) {
    using Elem = typename Traits::Elem;
    constexpr std::size_t kVec = Traits::kElemsPerVec;

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const std::size_t col =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kLinearGemvNtWavesPerBlock) + wave;
    if (col >= n) {
        return;
    }
    const std::size_t grp = static_cast<std::size_t>(blockIdx.z);
    const Elem* w_row = w + grp * stride_w + col * ldw;
    const Elem* a_grp = a + grp * stride_a;
    Elem* c_grp = out + grp * stride_c;

    if constexpr (IsM1) {
        float acc = 0.0f;
        const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(w_row) & 15u) == 0u) &&
                               ((reinterpret_cast<std::uintptr_t>(a_grp) & 15u) == 0u);
        if (aligned16) {
            const std::size_t k_vec = k & ~(kVec - 1u);
            for (std::size_t p = static_cast<std::size_t>(lane) * kVec; p < k_vec; p += 32u * kVec) {
                const u32x4 wv = load_u32x4<true>(w_row + p);
                const u32x4 av = load_u32x4<false>(a_grp + p);
                acc = Traits::fma_vec(av, wv, acc);
            }
            for (std::size_t p = k_vec + lane; p < k; p += 32u) {
                acc = __builtin_fmaf(
                    Traits::template load_global<false>(a_grp + p), Traits::template load_global<true>(w_row + p), acc);
            }
        } else {
            for (std::size_t p = lane; p < k; p += 32u) {
                acc = __builtin_fmaf(
                    Traits::template load_global<false>(a_grp + p), Traits::template load_global<true>(w_row + p), acc);
            }
        }
        const float sum = wave32_sum(acc);
        if (lane == 0u) {
            Traits::store_scalar(c_grp + col, sum);
        }
    } else {
        const bool w_aligned16 = (reinterpret_cast<std::uintptr_t>(w_row) & 15u) == 0u;
        const bool lda_aligned16 = ((lda * sizeof(Elem)) & 15u) == 0u;
        for (std::size_t m0 = 0u; m0 < m; m0 += 4u) {
            const std::size_t rows = (m - m0 < 4u) ? (m - m0) : 4u;
            const Elem* a0 = a_grp + m0 * lda;
            const Elem* a1 = (rows > 1u) ? (a0 + lda) : a0;
            const Elem* a2 = (rows > 2u) ? (a0 + 2u * lda) : a0;
            const Elem* a3 = (rows > 3u) ? (a0 + 3u * lda) : a0;

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;

            const bool aligned16 =
                w_aligned16 && ((reinterpret_cast<std::uintptr_t>(a0) & 15u) == 0u) && (rows == 1u || lda_aligned16);
            if (aligned16) {
                const std::size_t k_vec = k & ~(kVec - 1u);
                for (std::size_t p = static_cast<std::size_t>(lane) * kVec; p < k_vec; p += 32u * kVec) {
                    const u32x4 wv = load_u32x4<false>(w_row + p);
                    acc0 = Traits::fma_vec(load_u32x4<false>(a0 + p), wv, acc0);
                    if (rows > 1u) {
                        acc1 = Traits::fma_vec(load_u32x4<false>(a1 + p), wv, acc1);
                    }
                    if (rows > 2u) {
                        acc2 = Traits::fma_vec(load_u32x4<false>(a2 + p), wv, acc2);
                    }
                    if (rows > 3u) {
                        acc3 = Traits::fma_vec(load_u32x4<false>(a3 + p), wv, acc3);
                    }
                }
                for (std::size_t p = k_vec + lane; p < k; p += 32u) {
                    const float wv = Traits::template load_global<false>(w_row + p);
                    acc0 = __builtin_fmaf(Traits::template load_global<false>(a0 + p), wv, acc0);
                    if (rows > 1u) {
                        acc1 = __builtin_fmaf(Traits::template load_global<false>(a1 + p), wv, acc1);
                    }
                    if (rows > 2u) {
                        acc2 = __builtin_fmaf(Traits::template load_global<false>(a2 + p), wv, acc2);
                    }
                    if (rows > 3u) {
                        acc3 = __builtin_fmaf(Traits::template load_global<false>(a3 + p), wv, acc3);
                    }
                }
            } else {
                for (std::size_t p = lane; p < k; p += 32u) {
                    const float wv = Traits::template load_global<false>(w_row + p);
                    acc0 = __builtin_fmaf(Traits::template load_global<false>(a0 + p), wv, acc0);
                    if (rows > 1u) {
                        acc1 = __builtin_fmaf(Traits::template load_global<false>(a1 + p), wv, acc1);
                    }
                    if (rows > 2u) {
                        acc2 = __builtin_fmaf(Traits::template load_global<false>(a2 + p), wv, acc2);
                    }
                    if (rows > 3u) {
                        acc3 = __builtin_fmaf(Traits::template load_global<false>(a3 + p), wv, acc3);
                    }
                }
            }

            const float s0 = wave32_sum(acc0);
            if (lane == 0u) {
                Traits::store_scalar(c_grp + m0 * ldc + col, s0);
            }
            if (rows > 1u) {
                const float s1 = wave32_sum(acc1);
                if (lane == 0u) {
                    Traits::store_scalar(c_grp + (m0 + 1u) * ldc + col, s1);
                }
            }
            if (rows > 2u) {
                const float s2 = wave32_sum(acc2);
                if (lane == 0u) {
                    Traits::store_scalar(c_grp + (m0 + 2u) * ldc + col, s2);
                }
            }
            if (rows > 3u) {
                const float s3 = wave32_sum(acc3);
                if (lane == 0u) {
                    Traits::store_scalar(c_grp + (m0 + 3u) * ldc + col, s3);
                }
            }
        }
    }
}

template <typename Traits, bool IsM1>
__global__ AMIOM_WAVES(4) void skinny_dense_nn_kernel(
    const typename Traits::Elem* __restrict__ a,
    const typename Traits::Elem* __restrict__ b,
    typename Traits::Elem* __restrict__ out,
    std::size_t m,
    std::size_t n,
    std::size_t k) {
    using Elem = typename Traits::Elem;

    const std::size_t col =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kLinearGemvNnBlockThreads) + threadIdx.x;
    if (col >= n) {
        return;
    }

    if constexpr (IsM1) {
        const ConstPtr<Elem> a_const = make_wave_uniform_const_ptr(a);
        float acc = 0.0f;
        for (std::size_t p = 0u; p < k; ++p) {
            const float av = Traits::load_const(a_const, p);
            const float bv = Traits::template load_global<true>(b + p * n + col);
            acc = __builtin_fmaf(av, bv, acc);
        }
        Traits::store_scalar(out + col, acc);
    } else {
        for (std::size_t m0 = 0u; m0 < m; m0 += 4u) {
            const std::size_t rows = (m - m0 < 4u) ? (m - m0) : 4u;
            const ConstPtr<Elem> a0 = make_wave_uniform_const_ptr(a + m0 * k);
            const ConstPtr<Elem> a1 = make_wave_uniform_const_ptr(a + ((rows > 1u) ? (m0 + 1u) : m0) * k);
            const ConstPtr<Elem> a2 = make_wave_uniform_const_ptr(a + ((rows > 2u) ? (m0 + 2u) : m0) * k);
            const ConstPtr<Elem> a3 = make_wave_uniform_const_ptr(a + ((rows > 3u) ? (m0 + 3u) : m0) * k);

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;
            for (std::size_t p = 0u; p < k; ++p) {
                const float bv = Traits::template load_global<false>(b + p * n + col);
                acc0 = __builtin_fmaf(Traits::load_const(a0, p), bv, acc0);
                if (rows > 1u) {
                    acc1 = __builtin_fmaf(Traits::load_const(a1, p), bv, acc1);
                }
                if (rows > 2u) {
                    acc2 = __builtin_fmaf(Traits::load_const(a2, p), bv, acc2);
                }
                if (rows > 3u) {
                    acc3 = __builtin_fmaf(Traits::load_const(a3, p), bv, acc3);
                }
            }
            Traits::store_scalar(out + m0 * n + col, acc0);
            if (rows > 1u) {
                Traits::store_scalar(out + (m0 + 1u) * n + col, acc1);
            }
            if (rows > 2u) {
                Traits::store_scalar(out + (m0 + 2u) * n + col, acc2);
            }
            if (rows > 3u) {
                Traits::store_scalar(out + (m0 + 3u) * n + col, acc3);
            }
        }
    }
}

template <typename Traits>
void dispatch_skinny_nt(
    const void* a,
    const void* w,
    void* out,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    std::size_t batch,
    std::size_t lda,
    std::size_t stride_a,
    std::size_t ldw,
    std::size_t stride_w,
    std::size_t ldc,
    std::size_t stride_c,
    hipStream_t stream) {
    using Elem = typename Traits::Elem;
    const LinearLaunchConfig cfg = compute_skinny_nt_launch_config(m, n, batch);
    if (cfg.grid_x == 0u || cfg.block_x == 0u) {
        return;
    }
    const dim3 grid(cfg.grid_x, cfg.grid_y, cfg.grid_z);
    const dim3 block(cfg.block_x);
    if (m == 1u) {
        skinny_dense_nt_kernel<Traits, true><<<grid, block, 0, stream>>>(
            static_cast<const Elem*>(a),
            static_cast<const Elem*>(w),
            static_cast<Elem*>(out),
            m,
            n,
            k,
            lda,
            stride_a,
            ldw,
            stride_w,
            ldc,
            stride_c);
    } else {
        skinny_dense_nt_kernel<Traits, false><<<grid, block, 0, stream>>>(
            static_cast<const Elem*>(a),
            static_cast<const Elem*>(w),
            static_cast<Elem*>(out),
            m,
            n,
            k,
            lda,
            stride_a,
            ldw,
            stride_w,
            ldc,
            stride_c);
    }
}

template <typename Traits>
void dispatch_skinny_nn(
    const void* a, const void* b, void* out, std::size_t m, std::size_t n, std::size_t k, hipStream_t stream) {
    using Elem = typename Traits::Elem;
    const LinearLaunchConfig cfg = compute_skinny_nn_launch_config(m, n);
    if (cfg.grid_x == 0u || cfg.block_x == 0u) {
        return;
    }
    const dim3 grid(cfg.grid_x, cfg.grid_y, cfg.grid_z);
    const dim3 block(cfg.block_x);
    if (m == 1u) {
        skinny_dense_nn_kernel<Traits, true><<<grid, block, 0, stream>>>(
            static_cast<const Elem*>(a), static_cast<const Elem*>(b), static_cast<Elem*>(out), m, n, k);
    } else {
        skinny_dense_nn_kernel<Traits, false><<<grid, block, 0, stream>>>(
            static_cast<const Elem*>(a), static_cast<const Elem*>(b), static_cast<Elem*>(out), m, n, k);
    }
}

template <bool OutBf16, bool IsM1, bool Aligned8>
__global__ AMIOM_WAVES(4) void fp8_skinny_kernel(
    const std::uint8_t* __restrict__ a,
    const std::uint8_t* __restrict__ a_scale,
    const std::uint8_t* __restrict__ w,
    const std::uint8_t* __restrict__ w_scale,
    void* __restrict__ out,
    std::size_t m,
    std::size_t n,
    std::size_t k) {
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const std::size_t col =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kLinearGemvNtWavesPerBlock) + wave;
    if (col >= n) {
        return;
    }

    const std::size_t k_blocks = k >> 5;
    const std::uint32_t g_in_wave = lane >> 2;           // 0..7 (8 32-K scale groups per wave)
    const std::uint32_t byte_in_grp = (lane & 3u) * 8u;  // 0, 8, 16, 24 (4 lanes * 8 B = 32 B)

    const std::uint8_t* w_row = w + col * k;
    const std::uint8_t* ws_row = w_scale + (col >> 5) * k_blocks;

    auto store_out = [&](std::size_t row, float val) {
        if constexpr (OutBf16) {
            static_cast<std::uint16_t*>(out)[row * n + col] = f32_to_bf16_bits(val);
        } else {
            static_cast<float*>(out)[row * n + col] = val;
        }
    };

    if constexpr (IsM1) {
        float acc = 0.0f;
        for (std::size_t kb = g_in_wave; kb < k_blocks; kb += 8u) {
            const std::size_t k_off = (kb << 5) + byte_in_grp;
            const u32x2 w8 = load_u32x2_bytes<true, Aligned8>(w_row + k_off);
            const u32x2 a8 = load_u32x2_bytes<false, Aligned8>(a + k_off);
            const float d = dot4_fp8(a8[0], w8[0]) + dot4_fp8(a8[1], w8[1]);
            const float ws = ue8m0_to_f32(load_u8<false>(ws_row + kb));
            const float as = ue8m0_to_f32(load_u8<false>(a_scale + kb));
            acc = __builtin_fmaf(d, as * ws, acc);
        }
        const float sum = wave32_sum(acc);
        if (lane == 0u) {
            store_out(0u, sum);
        }
    } else {
        for (std::size_t m0 = 0u; m0 < m; m0 += 4u) {
            const std::size_t rows = (m - m0 < 4u) ? (m - m0) : 4u;
            const std::uint8_t* a0 = a + m0 * k;
            const std::uint8_t* a1 = (rows > 1u) ? (a0 + k) : a0;
            const std::uint8_t* a2 = (rows > 2u) ? (a0 + 2u * k) : a0;
            const std::uint8_t* a3 = (rows > 3u) ? (a0 + 3u * k) : a0;
            const std::uint8_t* as0 = a_scale + m0 * k_blocks;
            const std::uint8_t* as1 = (rows > 1u) ? (as0 + k_blocks) : as0;
            const std::uint8_t* as2 = (rows > 2u) ? (as0 + 2u * k_blocks) : as0;
            const std::uint8_t* as3 = (rows > 3u) ? (as0 + 3u * k_blocks) : as0;

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;

            for (std::size_t kb = g_in_wave; kb < k_blocks; kb += 8u) {
                const std::size_t k_off = (kb << 5) + byte_in_grp;
                const u32x2 w8 = load_u32x2_bytes<false, Aligned8>(w_row + k_off);
                const f2v w0_lo = e4m3_pk_to_f32<false>(w8[0]);
                const f2v w0_hi = e4m3_pk_to_f32<true>(w8[0]);
                const f2v w1_lo = e4m3_pk_to_f32<false>(w8[1]);
                const f2v w1_hi = e4m3_pk_to_f32<true>(w8[1]);
                const float ws = ue8m0_to_f32(load_u8<false>(ws_row + kb));

                {
                    const u32x2 a8 = load_u32x2_bytes<false, Aligned8>(a0 + k_off);
                    const float d = dot8_fp8(a8, w0_lo, w0_hi, w1_lo, w1_hi);
                    const float as = ue8m0_to_f32(load_u8<false>(as0 + kb));
                    acc0 = __builtin_fmaf(d, as * ws, acc0);
                }
                if (rows > 1u) {
                    const u32x2 a8 = load_u32x2_bytes<false, Aligned8>(a1 + k_off);
                    const float d = dot8_fp8(a8, w0_lo, w0_hi, w1_lo, w1_hi);
                    const float as = ue8m0_to_f32(load_u8<false>(as1 + kb));
                    acc1 = __builtin_fmaf(d, as * ws, acc1);
                }
                if (rows > 2u) {
                    const u32x2 a8 = load_u32x2_bytes<false, Aligned8>(a2 + k_off);
                    const float d = dot8_fp8(a8, w0_lo, w0_hi, w1_lo, w1_hi);
                    const float as = ue8m0_to_f32(load_u8<false>(as2 + kb));
                    acc2 = __builtin_fmaf(d, as * ws, acc2);
                }
                if (rows > 3u) {
                    const u32x2 a8 = load_u32x2_bytes<false, Aligned8>(a3 + k_off);
                    const float d = dot8_fp8(a8, w0_lo, w0_hi, w1_lo, w1_hi);
                    const float as = ue8m0_to_f32(load_u8<false>(as3 + kb));
                    acc3 = __builtin_fmaf(d, as * ws, acc3);
                }
            }

            const float s0 = wave32_sum(acc0);
            if (lane == 0u) {
                store_out(m0, s0);
            }
            if (rows > 1u) {
                const float s1 = wave32_sum(acc1);
                if (lane == 0u) {
                    store_out(m0 + 1u, s1);
                }
            }
            if (rows > 2u) {
                const float s2 = wave32_sum(acc2);
                if (lane == 0u) {
                    store_out(m0 + 2u, s2);
                }
            }
            if (rows > 3u) {
                const float s3 = wave32_sum(acc3);
                if (lane == 0u) {
                    store_out(m0 + 3u, s3);
                }
            }
        }
    }
}

__device__ __forceinline__ float ue8m0_u32_to_f32(std::uint32_t e) {
    std::uint32_t bits = e << 23;
    bits = (e == 0u) ? 0x00400000u : bits;
    bits = (e == 255u) ? 0x7fc00000u : bits;
    return __uint_as_float(bits);
}

template <std::uint32_t Rows>
__device__ __forceinline__ void store_swz_16b_pre(
    std::uint8_t (&lds)[Rows][64], std::uint32_t row, std::uint32_t c16_swz_byte, bool swap_halves, u32x4 v) {
    const u32x4 out_v = swap_halves ? u32x4{v[2], v[3], v[0], v[1]} : v;
    *reinterpret_cast<u32x4*>(&lds[row][c16_swz_byte]) = out_v;
}

template <std::uint32_t Rows>
__device__ __forceinline__ i2v
load_swz_frag(const std::uint8_t (&lds)[Rows][64], std::uint32_t row0, std::uint32_t k_off, std::uint32_t lane) {
    const std::uint32_t row = row0 + (lane & 15u);
    const std::uint32_t g = (k_off >> 3) + (lane >> 4);
    const std::uint32_t g_swz = g ^ ((row >> 1) & 7u);
    const u32x2 v = *reinterpret_cast<const u32x2*>(&lds[row][g_swz * 8u]);
    return i2v{static_cast<int>(v[0]), static_cast<int>(v[1])};
}

template <bool OutBf16>
__device__ __forceinline__ void store_fp8_tile8(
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
            *reinterpret_cast<u32x4*>(dst) = packed;
        } else {
#pragma unroll
            for (std::uint32_t j = 0u; j < 8u; ++j) {
                if (col + j < n) {
                    dst[j] = f32_to_bf16_bits(v[j]);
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
            *reinterpret_cast<u32x4*>(dst) = lo;
            *reinterpret_cast<u32x4*>(dst + 4) = hi;
        } else {
#pragma unroll
            for (std::uint32_t j = 0u; j < 8u; ++j) {
                if (col + j < n) {
                    dst[j] = v[j];
                }
            }
        }
    }
}

// Compute one 32-K scale group (16 WMMAs across 4 M-tiles x 2 N-tiles) using 4-way
// temporary accumulators (32 VGPRs) while reusing the 4 W-fragments across both M-halves.
// Explicit sched_barrier(0) fences prevent LLVM from collapsing t00..t11 into a single
// serialized accumulator register.
template <std::uint32_t WRows>
__device__ __forceinline__ void fp8_wmma_group32(
    const std::uint8_t (&sa)[128][64],
    const std::uint8_t (&sw)[WRows][64],
    std::uint32_t m_lds0,
    std::uint32_t n_lds0,
    std::uint32_t n_lds1,
    std::uint32_t k_base,
    std::uint32_t lane,
    float sc0,
    float sc1,
    float sc2,
    float sc3,
    f8v& acc00,
    f8v& acc01,
    f8v& acc10,
    f8v& acc11,
    f8v& acc20,
    f8v& acc21,
    f8v& acc30,
    f8v& acc31) {
    const i2v wf0 = load_swz_frag(sw, n_lds0, k_base, lane);
    const i2v wf1 = load_swz_frag(sw, n_lds1, k_base, lane);
    const i2v wf0b = load_swz_frag(sw, n_lds0, k_base + 16u, lane);
    const i2v wf1b = load_swz_frag(sw, n_lds1, k_base + 16u, lane);

    // M-tiles 0 and 1 (4-way WMMA, 32 VGPRs for temps)
    {
        const i2v af0 = load_swz_frag(sa, m_lds0 + 0u, k_base, lane);
        const i2v af1 = load_swz_frag(sa, m_lds0 + 16u, k_base, lane);
        const i2v af0b = load_swz_frag(sa, m_lds0 + 0u, k_base + 16u, lane);
        const i2v af1b = load_swz_frag(sa, m_lds0 + 16u, k_base + 16u, lane);
        __builtin_amdgcn_sched_barrier(0);
        f8v t00 = wmma_fp8(wf0, af0, f8v_zero());
        f8v t01 = wmma_fp8(wf1, af0, f8v_zero());
        f8v t10 = wmma_fp8(wf0, af1, f8v_zero());
        f8v t11 = wmma_fp8(wf1, af1, f8v_zero());
        __builtin_amdgcn_sched_barrier(0);
        t00 = wmma_fp8(wf0b, af0b, t00);
        t01 = wmma_fp8(wf1b, af0b, t01);
        t10 = wmma_fp8(wf0b, af1b, t10);
        t11 = wmma_fp8(wf1b, af1b, t11);
        __builtin_amdgcn_sched_barrier(0);

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc00[j] = __builtin_fmaf(t00[j], sc0, acc00[j]);
            acc01[j] = __builtin_fmaf(t01[j], sc0, acc01[j]);
            acc10[j] = __builtin_fmaf(t10[j], sc1, acc10[j]);
            acc11[j] = __builtin_fmaf(t11[j], sc1, acc11[j]);
        }
    }

    // M-tiles 2 and 3 (reuses wf0, wf1, wf0b, wf1b already in registers)
    {
        const i2v af2 = load_swz_frag(sa, m_lds0 + 32u, k_base, lane);
        const i2v af3 = load_swz_frag(sa, m_lds0 + 48u, k_base, lane);
        const i2v af2b = load_swz_frag(sa, m_lds0 + 32u, k_base + 16u, lane);
        const i2v af3b = load_swz_frag(sa, m_lds0 + 48u, k_base + 16u, lane);
        __builtin_amdgcn_sched_barrier(0);
        f8v t20 = wmma_fp8(wf0, af2, f8v_zero());
        f8v t21 = wmma_fp8(wf1, af2, f8v_zero());
        f8v t30 = wmma_fp8(wf0, af3, f8v_zero());
        f8v t31 = wmma_fp8(wf1, af3, f8v_zero());
        __builtin_amdgcn_sched_barrier(0);
        t20 = wmma_fp8(wf0b, af2b, t20);
        t21 = wmma_fp8(wf1b, af2b, t21);
        t30 = wmma_fp8(wf0b, af3b, t30);
        t31 = wmma_fp8(wf1b, af3b, t31);
        __builtin_amdgcn_sched_barrier(0);

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc20[j] = __builtin_fmaf(t20[j], sc2, acc20[j]);
            acc21[j] = __builtin_fmaf(t21[j], sc2, acc21[j]);
            acc30[j] = __builtin_fmaf(t30[j], sc3, acc30[j]);
            acc31[j] = __builtin_fmaf(t31[j], sc3, acc31[j]);
        }
    }
}

template <std::uint32_t Rows>
__device__ __forceinline__ void store_lds_swz_b64(
    std::uint8_t (&lds)[Rows][64], std::uint32_t row, std::uint32_t off_lo, std::uint32_t off_hi, u32x4 v) {
    *reinterpret_cast<u32x2*>(&lds[row][off_lo]) = u32x2{v[0], v[1]};
    *reinterpret_cast<u32x2*>(&lds[row][off_hi]) = u32x2{v[2], v[3]};
}

template <bool OutBf16>
__device__ __forceinline__ void store_fp8_tile8_aligned(
    void* __restrict__ out, std::size_t n, std::size_t row, std::size_t col, const f8v& v) {
    if constexpr (OutBf16) {
        std::uint16_t* dst = static_cast<std::uint16_t*>(out) + row * n + col;
        const u32x4 packed = {
            bf16x2_pack(v[0], v[1]),
            bf16x2_pack(v[2], v[3]),
            bf16x2_pack(v[4], v[5]),
            bf16x2_pack(v[6], v[7]),
        };
        *reinterpret_cast<u32x4*>(dst) = packed;
    } else {
        float* dst = static_cast<float*>(out) + row * n + col;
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
        *reinterpret_cast<u32x4*>(dst) = lo;
        *reinterpret_cast<u32x4*>(dst + 4) = hi;
    }
}

// Single-buffered 128x128x64 4x4 FP8 WMMA fast-path kernel for fully tile-aligned
// M % 128 == 0, N % 128 == 0, K % 64 == 0, 16-byte-aligned A/W/out, 2-byte-aligned scales.
// Uses 4 waves (128 threads, 4x4 = 16 accumulators/wave) and 17,408 B LDS (3 CTAs/CU):
//   - 4x4 cuts LDS read bandwidth by 33% (0.50 frags/WMMA vs 0.75), breaking the 64 B/clk/CU wall
//   - Direct swizzled b64 LDS stores eliminate 16 preswap cndmasks per K-step and save ~10 VGPRs
//   - Uniform SGPR base pointers + 32-bit voff keep register usage at ~244 VGPRs with 0 spills
//   - Split prefetch (W before group 0, A + scales before group 1), overlapped A-fragment loads,
//     Band=4 serpentine CTA swizzle, and split Barrier #1 sustain > 180 TFLOP/s across M >= 512
template <bool OutBf16>
__global__ __launch_bounds__(128, 3) void fp8_wmma_128x128_bk64_4x4_sb_kernel(
    const std::uint8_t* __restrict__ a,
    const std::uint8_t* __restrict__ a_scale,
    const std::uint8_t* __restrict__ w,
    const std::uint8_t* __restrict__ w_scale,
    void* __restrict__ out,
    std::uint32_t m,
    std::uint32_t n,
    std::uint32_t k) {
    (void)m;
    __shared__ __attribute__((aligned(16))) std::uint8_t s_a[128][64];
    __shared__ __attribute__((aligned(16))) std::uint8_t s_w[128][64];
    __shared__ __attribute__((aligned(16))) float s_as[2][128];
    static_assert(
        sizeof(s_a) + sizeof(s_w) + sizeof(s_as) == 17408u,
        "4x4 BK=64 FP8 WMMA LDS must stay at 17,408 B (3 CTAs/CU, <= 32 KiB)");

    constexpr std::uint32_t kBand = 4u;
    const std::uint32_t cols = gridDim.x;
    const std::uint32_t rows = gridDim.y;
    std::uint32_t bx = blockIdx.x;
    std::uint32_t by = blockIdx.y;
    if (rows > 1u) {
        const std::uint32_t b = blockIdx.y * cols + blockIdx.x;
        const std::uint32_t per = kBand * cols;
        const std::uint32_t band_idx = b / per;
        const std::uint32_t first = band_idx * kBand;
        const std::uint32_t in_band = b % per;
        const std::uint32_t height = (rows - first < kBand) ? (rows - first) : kBand;
        by = first + (in_band % height);
        bx = in_band / height;
        if ((band_idx & 1u) != 0u) {
            bx = cols - 1u - bx;
        }
    }

    const std::uint32_t m0 = by * 128u;
    const std::uint32_t n0 = bx * 128u;

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const std::uint32_t wn = __builtin_amdgcn_readfirstlane(wave & 1u);  // 2 N-waves (64 cols each)
    const std::uint32_t wm = __builtin_amdgcn_readfirstlane(wave >> 1);  // 2 M-waves (64 rows each)

    const std::uint32_t r0 = tid >> 2;   // 0..31
    const std::uint32_t c16 = tid & 3u;  // 0..3 (4 threads x 16 B = 64 B coalesced row)
    const std::uint32_t c16_swz = (c16 ^ ((r0 >> 2) & 3u)) * 16u;
    const bool sh = ((r0 >> 1) & 1u) != 0u;
    const std::uint32_t off_lo = c16_swz + (sh ? 8u : 0u);
    const std::uint32_t off_hi = c16_swz + (sh ? 0u : 8u);

    const std::uint32_t kb = k >> 5;
    const std::uint8_t* const ab0 = a + static_cast<std::size_t>(m0) * k;
    const std::uint8_t* const ab1 = ab0 + static_cast<std::size_t>(32u) * k;
    const std::uint8_t* const ab2 = ab0 + static_cast<std::size_t>(64u) * k;
    const std::uint8_t* const ab3 = ab0 + static_cast<std::size_t>(96u) * k;
    const std::uint8_t* const wb0 = w + static_cast<std::size_t>(n0) * k;
    const std::uint8_t* const wb1 = wb0 + static_cast<std::size_t>(32u) * k;
    const std::uint8_t* const wb2 = wb0 + static_cast<std::size_t>(64u) * k;
    const std::uint8_t* const wb3 = wb0 + static_cast<std::size_t>(96u) * k;
    const std::uint32_t voff = r0 * k + c16 * 16u;

    const std::uint8_t* const as_base = a_scale + static_cast<std::size_t>(m0) * kb;
    const std::uint32_t as_off = tid * kb;
    const std::uint16_t* const pws0 =
        reinterpret_cast<const std::uint16_t*>(w_scale + static_cast<std::size_t>((n0 >> 5) + wn * 2u) * kb);
    const std::uint16_t* const pws1 =
        reinterpret_cast<const std::uint16_t*>(w_scale + static_cast<std::size_t>((n0 >> 5) + wn * 2u + 1u) * kb);

    // Prologue: stage k0 = 0 into LDS.
    store_lds_swz_b64(s_a, r0, off_lo, off_hi, *reinterpret_cast<const u32x4*>(ab0 + voff));
    store_lds_swz_b64(s_a, r0 + 32u, off_lo, off_hi, *reinterpret_cast<const u32x4*>(ab1 + voff));
    store_lds_swz_b64(s_a, r0 + 64u, off_lo, off_hi, *reinterpret_cast<const u32x4*>(ab2 + voff));
    store_lds_swz_b64(s_a, r0 + 96u, off_lo, off_hi, *reinterpret_cast<const u32x4*>(ab3 + voff));
    store_lds_swz_b64(s_w, r0, off_lo, off_hi, *reinterpret_cast<const u32x4*>(wb0 + voff));
    store_lds_swz_b64(s_w, r0 + 32u, off_lo, off_hi, *reinterpret_cast<const u32x4*>(wb1 + voff));
    store_lds_swz_b64(s_w, r0 + 64u, off_lo, off_hi, *reinterpret_cast<const u32x4*>(wb2 + voff));
    store_lds_swz_b64(s_w, r0 + 96u, off_lo, off_hi, *reinterpret_cast<const u32x4*>(wb3 + voff));
    std::uint16_t as16 = *reinterpret_cast<const std::uint16_t*>(as_base + as_off);
    s_as[0][tid] = ue8m0_u32_to_f32(static_cast<std::uint32_t>(as16 & 255u));
    s_as[1][tid] = ue8m0_u32_to_f32(static_cast<std::uint32_t>(as16 >> 8));
    std::uint32_t ws_a = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(pws0[0]));
    std::uint32_t ws_b = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(pws1[0]));
    lds_barrier();

    f8v acc00 = f8v_zero(), acc01 = f8v_zero(), acc02 = f8v_zero(), acc03 = f8v_zero();
    f8v acc10 = f8v_zero(), acc11 = f8v_zero(), acc12 = f8v_zero(), acc13 = f8v_zero();
    f8v acc20 = f8v_zero(), acc21 = f8v_zero(), acc22 = f8v_zero(), acc23 = f8v_zero();
    f8v acc30 = f8v_zero(), acc31 = f8v_zero(), acc32 = f8v_zero(), acc33 = f8v_zero();

    const std::uint32_t cl = lane & 15u;
    const std::uint32_t ml = wm * 64u;
    const std::uint32_t nl = wn * 64u;
    const std::uint32_t k_last = k - 64u;

    for (std::uint32_t k0 = 0u; k0 < k; k0 += 64u) {
        const std::uint32_t kn = (k0 + 64u < k) ? (k0 + 64u) : k_last;

        // Prefetch next W tile before group 0.
        const u32x4 rw0 = *reinterpret_cast<const u32x4*>(wb0 + kn + voff);
        const u32x4 rw1 = *reinterpret_cast<const u32x4*>(wb1 + kn + voff);
        const u32x4 rw2 = *reinterpret_cast<const u32x4*>(wb2 + kn + voff);
        const u32x4 rw3 = *reinterpret_cast<const u32x4*>(wb3 + kn + voff);

        const float wsa0 = ue8m0_u32_to_f32(ws_a & 255u);
        const float wsb0 = ue8m0_u32_to_f32(ws_b & 255u);
        const float wsa1 = ue8m0_u32_to_f32(ws_a >> 8);
        const float wsb1 = ue8m0_u32_to_f32(ws_b >> 8);

        auto do_grp = [&](std::uint32_t slot, std::uint32_t k_off, float wsa, float wsb, bool signal_last) {
            const i2v w0 = load_swz_frag(s_w, nl + 0u, k_off, lane);
            const i2v w1 = load_swz_frag(s_w, nl + 16u, k_off, lane);
            const i2v w2 = load_swz_frag(s_w, nl + 32u, k_off, lane);
            const i2v w3 = load_swz_frag(s_w, nl + 48u, k_off, lane);
            const i2v w0b = load_swz_frag(s_w, nl + 0u, k_off + 16u, lane);
            const i2v w1b = load_swz_frag(s_w, nl + 16u, k_off + 16u, lane);
            const i2v w2b = load_swz_frag(s_w, nl + 32u, k_off + 16u, lane);
            const i2v w3b = load_swz_frag(s_w, nl + 48u, k_off + 16u, lane);

            i2v af = load_swz_frag(s_a, ml + 0u, k_off, lane);
            i2v afb = load_swz_frag(s_a, ml + 0u, k_off + 16u, lane);
            float asv = s_as[slot][ml + 0u + cl];

            auto step_row = [&](int nxt_ro, f8v& c0, f8v& c1, f8v& c2, f8v& c3, bool sig) {
                const float sa_ = asv * wsa;
                const float sb_ = asv * wsb;
                if (sig) {
                    lds_barrier_signal();
                }
                __builtin_amdgcn_sched_barrier(0);
                f8v t0 = wmma_fp8(w0, af, f8v_zero());
                f8v t1 = wmma_fp8(w1, af, f8v_zero());
                f8v t2 = wmma_fp8(w2, af, f8v_zero());
                f8v t3 = wmma_fp8(w3, af, f8v_zero());
                __builtin_amdgcn_sched_barrier(0);
                t0 = wmma_fp8(w0b, afb, t0);
                t1 = wmma_fp8(w1b, afb, t1);
                t2 = wmma_fp8(w2b, afb, t2);
                t3 = wmma_fp8(w3b, afb, t3);
                __builtin_amdgcn_sched_barrier(0);
                if (nxt_ro >= 0) {
                    const std::uint32_t nr = static_cast<std::uint32_t>(nxt_ro);
                    af = load_swz_frag(s_a, ml + nr, k_off, lane);
                    afb = load_swz_frag(s_a, ml + nr, k_off + 16u, lane);
                    asv = s_as[slot][ml + nr + cl];
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    c0[j] = __builtin_fmaf(t0[j], sa_, c0[j]);
                    c1[j] = __builtin_fmaf(t1[j], sa_, c1[j]);
                    c2[j] = __builtin_fmaf(t2[j], sb_, c2[j]);
                    c3[j] = __builtin_fmaf(t3[j], sb_, c3[j]);
                }
            };
            step_row(16, acc00, acc01, acc02, acc03, false);
            step_row(32, acc10, acc11, acc12, acc13, false);
            step_row(48, acc20, acc21, acc22, acc23, false);
            step_row(-1, acc30, acc31, acc32, acc33, signal_last);
        };

        do_grp(0u, 0u, wsa0, wsb0, false);

        // Prefetch next A tile and scales before group 1.
        const u32x4 ra0 = *reinterpret_cast<const u32x4*>(ab0 + kn + voff);
        const u32x4 ra1 = *reinterpret_cast<const u32x4*>(ab1 + kn + voff);
        const u32x4 ra2 = *reinterpret_cast<const u32x4*>(ab2 + kn + voff);
        const u32x4 ra3 = *reinterpret_cast<const u32x4*>(ab3 + kn + voff);
        as16 = *reinterpret_cast<const std::uint16_t*>(as_base + (kn >> 5) + as_off);
        ws_a = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(pws0[kn >> 6]));
        ws_b = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(pws1[kn >> 6]));

        do_grp(1u, 32u, wsa1, wsb1, true);
        __builtin_amdgcn_sched_barrier(0);

        const float asf0 = ue8m0_u32_to_f32(static_cast<std::uint32_t>(as16 & 255u));
        const float asf1 = ue8m0_u32_to_f32(static_cast<std::uint32_t>(as16 >> 8));
        lds_barrier_wait();
        store_lds_swz_b64(s_a, r0, off_lo, off_hi, ra0);
        store_lds_swz_b64(s_a, r0 + 32u, off_lo, off_hi, ra1);
        store_lds_swz_b64(s_a, r0 + 64u, off_lo, off_hi, ra2);
        store_lds_swz_b64(s_a, r0 + 96u, off_lo, off_hi, ra3);
        store_lds_swz_b64(s_w, r0, off_lo, off_hi, rw0);
        store_lds_swz_b64(s_w, r0 + 32u, off_lo, off_hi, rw1);
        store_lds_swz_b64(s_w, r0 + 64u, off_lo, off_hi, rw2);
        store_lds_swz_b64(s_w, r0 + 96u, off_lo, off_hi, rw3);
        s_as[0][tid] = asf0;
        s_as[1][tid] = asf1;
        lds_barrier();
    }

    const std::size_t col0 = static_cast<std::size_t>(n0 + nl + (lane >> 4) * 8u);
    const std::size_t rbase = static_cast<std::size_t>(m0 + ml + cl);
    store_fp8_tile8_aligned<OutBf16>(out, n, rbase + 0u, col0 + 0u, acc00);
    store_fp8_tile8_aligned<OutBf16>(out, n, rbase + 0u, col0 + 16u, acc01);
    store_fp8_tile8_aligned<OutBf16>(out, n, rbase + 0u, col0 + 32u, acc02);
    store_fp8_tile8_aligned<OutBf16>(out, n, rbase + 0u, col0 + 48u, acc03);
    store_fp8_tile8_aligned<OutBf16>(out, n, rbase + 16u, col0 + 0u, acc10);
    store_fp8_tile8_aligned<OutBf16>(out, n, rbase + 16u, col0 + 16u, acc11);
    store_fp8_tile8_aligned<OutBf16>(out, n, rbase + 16u, col0 + 32u, acc12);
    store_fp8_tile8_aligned<OutBf16>(out, n, rbase + 16u, col0 + 48u, acc13);
    store_fp8_tile8_aligned<OutBf16>(out, n, rbase + 32u, col0 + 0u, acc20);
    store_fp8_tile8_aligned<OutBf16>(out, n, rbase + 32u, col0 + 16u, acc21);
    store_fp8_tile8_aligned<OutBf16>(out, n, rbase + 32u, col0 + 32u, acc22);
    store_fp8_tile8_aligned<OutBf16>(out, n, rbase + 32u, col0 + 48u, acc23);
    store_fp8_tile8_aligned<OutBf16>(out, n, rbase + 48u, col0 + 0u, acc30);
    store_fp8_tile8_aligned<OutBf16>(out, n, rbase + 48u, col0 + 16u, acc31);
    store_fp8_tile8_aligned<OutBf16>(out, n, rbase + 48u, col0 + 32u, acc32);
    store_fp8_tile8_aligned<OutBf16>(out, n, rbase + 48u, col0 + 48u, acc33);
}

template <bool OutBf16, bool Aligned16>
__global__ AMIOM_WAVES(4) __attribute__((amdgpu_flat_work_group_size(256, 256))) void fp8_wmma_128x128_bk64_kernel(
    const std::uint8_t* __restrict__ a,
    const std::uint8_t* __restrict__ a_scale,
    const std::uint8_t* __restrict__ w,
    const std::uint8_t* __restrict__ w_scale,
    void* __restrict__ out,
    std::size_t m,
    std::size_t n,
    std::size_t k) {
    __shared__ __attribute__((aligned(16))) std::uint8_t s_a[2][128][64];
    __shared__ __attribute__((aligned(16))) std::uint8_t s_w[2][128][64];
    static_assert(sizeof(s_a) + sizeof(s_w) == 32768u, "FP8 WMMA LDS must stay at 32 KiB exact (2 CTAs/CU)");

    // L2 CTA band swizzle (kW12Band = 4): consecutive M-blocks reuse W across N.
    const std::uint32_t cols = gridDim.x;
    const std::uint32_t rows = gridDim.y;
    std::uint32_t bx = blockIdx.x;
    std::uint32_t by = blockIdx.y;
    if (rows > kLinearFp8WmmaBand) {
        const std::uint32_t b = blockIdx.y * cols + blockIdx.x;
        const std::uint32_t per = kLinearFp8WmmaBand * cols;
        const std::uint32_t first = (b / per) * kLinearFp8WmmaBand;
        const std::uint32_t in_band = b % per;
        const std::uint32_t height = (rows - first < kLinearFp8WmmaBand) ? (rows - first) : kLinearFp8WmmaBand;
        by = first + (in_band % height);
        bx = in_band / height;
    }

    const std::size_t m0 = static_cast<std::size_t>(by) * kLinearFp8WmmaBm;
    const std::size_t n0 = static_cast<std::size_t>(bx) * kLinearFp8WmmaBn;
    if (m0 >= m || n0 >= n) {
        return;
    }

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const std::uint32_t wn = wave & 3u;  // 4 N-waves (32 cols each = 1 exact w_scale row!)
    const std::uint32_t wm = wave >> 2;  // 2 M-waves (64 rows each = 4 x 16 M-tiles)

    // Staging indices: 4 threads per 64 B row, 2 rows per thread (r0 and r0 + 64).
    const std::uint32_t r0 = tid >> 2;   // 0..63
    const std::uint32_t r1 = r0 + 64u;   // 64..127
    const std::uint32_t c16 = tid & 3u;  // 0..3 (16-byte chunk)
    const std::uint32_t c_byte = c16 * 16u;
    const std::uint32_t c16_swz_byte = (c16 ^ ((r0 >> 2) & 3u)) * 16u;
    const bool swap_halves = ((r0 >> 1) & 1u) != 0u;

    const std::size_t gm0 = (m0 + r0 < m) ? (m0 + r0) : (m - 1u);
    const std::size_t gm1 = (m0 + r1 < m) ? (m0 + r1) : (m - 1u);
    const std::size_t gn0 = (n0 + r0 < n) ? (n0 + r0) : (n - 1u);
    const std::size_t gn1 = (n0 + r1 < n) ? (n0 + r1) : (n - 1u);

    const std::uint8_t* pa0 = a + gm0 * k + c_byte;
    const std::uint8_t* pa1 = a + gm1 * k + c_byte;
    const std::uint8_t* pw0 = w + gn0 * k + c_byte;
    const std::uint8_t* pw1 = w + gn1 * k + c_byte;

    const std::size_t k_blocks = k >> 5;
    const std::size_t n_blocks = (n + 31u) >> 5;
    const std::size_t ws_row_idx = ((n0 >> 5) + wn < n_blocks) ? ((n0 >> 5) + wn) : (n_blocks - 1u);
    const ConstPtr<std::uint8_t> ws_row = make_wave_uniform_const_ptr(w_scale + ws_row_idx * k_blocks);

    const std::uint32_t c_lane = lane & 15u;
    const std::uint32_t n_lds0 = wn * 32u;
    const std::uint32_t n_lds1 = n_lds0 + 16u;
    const std::uint32_t m_lds0 = wm * 64u;

    const std::size_t ar0_idx = (m0 + m_lds0 + 0u + c_lane < m) ? (m0 + m_lds0 + 0u + c_lane) : (m - 1u);
    const std::size_t ar1_idx = (m0 + m_lds0 + 16u + c_lane < m) ? (m0 + m_lds0 + 16u + c_lane) : (m - 1u);
    const std::size_t ar2_idx = (m0 + m_lds0 + 32u + c_lane < m) ? (m0 + m_lds0 + 32u + c_lane) : (m - 1u);
    const std::size_t ar3_idx = (m0 + m_lds0 + 48u + c_lane < m) ? (m0 + m_lds0 + 48u + c_lane) : (m - 1u);

    f8v acc00 = f8v_zero();
    f8v acc01 = f8v_zero();
    f8v acc10 = f8v_zero();
    f8v acc11 = f8v_zero();
    f8v acc20 = f8v_zero();
    f8v acc21 = f8v_zero();
    f8v acc30 = f8v_zero();
    f8v acc31 = f8v_zero();

    // General path: any K % 32 == 0 (including odd k_blocks) and arbitrary alignment.
    const std::uint8_t* const as_r0 = a_scale + ar0_idx * k_blocks;
    const std::uint8_t* const as_r1 = a_scale + ar1_idx * k_blocks;
    const std::uint8_t* const as_r2 = a_scale + ar2_idx * k_blocks;
    const std::uint8_t* const as_r3 = a_scale + ar3_idx * k_blocks;
    const u32x4 zero4 = {0u, 0u, 0u, 0u};

    u32x4 ra0 = (c_byte < k) ? load_16b_fp8<Aligned16>(pa0) : zero4;
    u32x4 ra1 = (c_byte < k) ? load_16b_fp8<Aligned16>(pa1) : zero4;
    u32x4 rw0 = (c_byte < k) ? load_16b_fp8<Aligned16>(pw0) : zero4;
    u32x4 rw1 = (c_byte < k) ? load_16b_fp8<Aligned16>(pw1) : zero4;

    store_swz_16b_pre(s_a[0], r0, c16_swz_byte, swap_halves, ra0);
    store_swz_16b_pre(s_a[0], r1, c16_swz_byte, swap_halves, ra1);
    store_swz_16b_pre(s_w[0], r0, c16_swz_byte, swap_halves, rw0);
    store_swz_16b_pre(s_w[0], r1, c16_swz_byte, swap_halves, rw1);
    lds_barrier();

    std::uint32_t buf = 0u;
    for (std::size_t k0 = 0u; k0 < k; k0 += 64u) {
        const std::size_t kn = k0 + 64u;
        const bool has_next = kn < k;
        if (has_next) {
            const bool k_live = (kn + c_byte) < k;
            ra0 = k_live ? load_16b_fp8<Aligned16>(pa0 + kn) : zero4;
            ra1 = k_live ? load_16b_fp8<Aligned16>(pa1 + kn) : zero4;
            rw0 = k_live ? load_16b_fp8<Aligned16>(pw0 + kn) : zero4;
            rw1 = k_live ? load_16b_fp8<Aligned16>(pw1 + kn) : zero4;
        }

        const std::size_t kg0 = k0 >> 5;
        {
            const float ws0 = ue8m0_u32_to_f32(static_cast<std::uint32_t>(ws_row[kg0]));
            fp8_wmma_group32(
                s_a[buf],
                s_w[buf],
                m_lds0,
                n_lds0,
                n_lds1,
                0u,
                lane,
                ue8m0_u32_to_f32(static_cast<std::uint32_t>(load_u8<false>(as_r0 + kg0))) * ws0,
                ue8m0_u32_to_f32(static_cast<std::uint32_t>(load_u8<false>(as_r1 + kg0))) * ws0,
                ue8m0_u32_to_f32(static_cast<std::uint32_t>(load_u8<false>(as_r2 + kg0))) * ws0,
                ue8m0_u32_to_f32(static_cast<std::uint32_t>(load_u8<false>(as_r3 + kg0))) * ws0,
                acc00,
                acc01,
                acc10,
                acc11,
                acc20,
                acc21,
                acc30,
                acc31);
        }

        if (kg0 + 1u < k_blocks) {
            const std::size_t kg1 = kg0 + 1u;
            const float ws1 = ue8m0_u32_to_f32(static_cast<std::uint32_t>(ws_row[kg1]));
            fp8_wmma_group32(
                s_a[buf],
                s_w[buf],
                m_lds0,
                n_lds0,
                n_lds1,
                32u,
                lane,
                ue8m0_u32_to_f32(static_cast<std::uint32_t>(load_u8<false>(as_r0 + kg1))) * ws1,
                ue8m0_u32_to_f32(static_cast<std::uint32_t>(load_u8<false>(as_r1 + kg1))) * ws1,
                ue8m0_u32_to_f32(static_cast<std::uint32_t>(load_u8<false>(as_r2 + kg1))) * ws1,
                ue8m0_u32_to_f32(static_cast<std::uint32_t>(load_u8<false>(as_r3 + kg1))) * ws1,
                acc00,
                acc01,
                acc10,
                acc11,
                acc20,
                acc21,
                acc30,
                acc31);
        }

        if (has_next) {
            buf ^= 1u;
            store_swz_16b_pre(s_a[buf], r0, c16_swz_byte, swap_halves, ra0);
            store_swz_16b_pre(s_a[buf], r1, c16_swz_byte, swap_halves, ra1);
            store_swz_16b_pre(s_w[buf], r0, c16_swz_byte, swap_halves, rw0);
            store_swz_16b_pre(s_w[buf], r1, c16_swz_byte, swap_halves, rw1);
            lds_barrier();
        }
    }

    const std::uint32_t n_half = (lane >> 4) * 8u;
    const std::size_t col0 = n0 + wn * 32u + n_half;
    const std::size_t col1 = col0 + 16u;
    store_fp8_tile8<OutBf16>(out, m, n, m0 + m_lds0 + 0u + c_lane, col0, acc00);
    store_fp8_tile8<OutBf16>(out, m, n, m0 + m_lds0 + 0u + c_lane, col1, acc01);
    store_fp8_tile8<OutBf16>(out, m, n, m0 + m_lds0 + 16u + c_lane, col0, acc10);
    store_fp8_tile8<OutBf16>(out, m, n, m0 + m_lds0 + 16u + c_lane, col1, acc11);
    store_fp8_tile8<OutBf16>(out, m, n, m0 + m_lds0 + 32u + c_lane, col0, acc20);
    store_fp8_tile8<OutBf16>(out, m, n, m0 + m_lds0 + 32u + c_lane, col1, acc21);
    store_fp8_tile8<OutBf16>(out, m, n, m0 + m_lds0 + 48u + c_lane, col0, acc30);
    store_fp8_tile8<OutBf16>(out, m, n, m0 + m_lds0 + 48u + c_lane, col1, acc31);
}

template <bool OutBf16>
void dispatch_fp8_skinny(
    const void* a,
    const void* a_scale,
    const void* w,
    const void* w_scale,
    void* out,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    hipStream_t stream) {
    const LinearLaunchConfig cfg = compute_skinny_nt_launch_config(m, n, 1u);
    if (cfg.grid_x == 0u || cfg.block_x == 0u) {
        return;
    }
    const dim3 grid(cfg.grid_x, cfg.grid_y, cfg.grid_z);
    const dim3 block(cfg.block_x);
    const bool aligned8 =
        ((reinterpret_cast<std::uintptr_t>(a) & 7u) == 0u) && ((reinterpret_cast<std::uintptr_t>(w) & 7u) == 0u);
    const auto* a_ptr = static_cast<const std::uint8_t*>(a);
    const auto* as_ptr = static_cast<const std::uint8_t*>(a_scale);
    const auto* w_ptr = static_cast<const std::uint8_t*>(w);
    const auto* ws_ptr = static_cast<const std::uint8_t*>(w_scale);
    if (m == 1u) {
        if (aligned8) {
            fp8_skinny_kernel<OutBf16, true, true>
                <<<grid, block, 0, stream>>>(a_ptr, as_ptr, w_ptr, ws_ptr, out, m, n, k);
        } else {
            fp8_skinny_kernel<OutBf16, true, false>
                <<<grid, block, 0, stream>>>(a_ptr, as_ptr, w_ptr, ws_ptr, out, m, n, k);
        }
    } else {
        if (aligned8) {
            fp8_skinny_kernel<OutBf16, false, true>
                <<<grid, block, 0, stream>>>(a_ptr, as_ptr, w_ptr, ws_ptr, out, m, n, k);
        } else {
            fp8_skinny_kernel<OutBf16, false, false>
                <<<grid, block, 0, stream>>>(a_ptr, as_ptr, w_ptr, ws_ptr, out, m, n, k);
        }
    }
}

template <bool OutBf16>
void dispatch_fp8_wmma(
    const void* a,
    const void* a_scale,
    const void* w,
    const void* w_scale,
    void* out,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    hipStream_t stream) {
    const LinearLaunchConfig cfg = compute_fp8_wmma_launch_config(m, n);
    if (cfg.grid_x == 0u || cfg.grid_y == 0u || cfg.block_x == 0u) {
        return;
    }
    const dim3 grid(cfg.grid_x, cfg.grid_y, cfg.grid_z);
    const dim3 block(cfg.block_x);
    const bool aligned16 =
        ((reinterpret_cast<std::uintptr_t>(a) & 15u) == 0u) && ((reinterpret_cast<std::uintptr_t>(w) & 15u) == 0u);
    const bool out_aligned16 = (reinterpret_cast<std::uintptr_t>(out) & 15u) == 0u;
    const bool scales_aligned2 = ((reinterpret_cast<std::uintptr_t>(a_scale) & 1u) == 0u) &&
                                 ((reinterpret_cast<std::uintptr_t>(w_scale) & 1u) == 0u);
    const auto* a_ptr = static_cast<const std::uint8_t*>(a);
    const auto* as_ptr = static_cast<const std::uint8_t*>(a_scale);
    const auto* w_ptr = static_cast<const std::uint8_t*>(w);
    const auto* ws_ptr = static_cast<const std::uint8_t*>(w_scale);
    if (aligned16 && out_aligned16 && scales_aligned2 && (m & 127u) == 0u && (n & 127u) == 0u && (k & 63u) == 0u &&
        m <= (std::size_t{1} << 24) && n <= (std::size_t{1} << 24) && k <= (std::size_t{1} << 24)) {
        fp8_wmma_128x128_bk64_4x4_sb_kernel<OutBf16><<<grid, dim3(128u), 0, stream>>>(
            a_ptr,
            as_ptr,
            w_ptr,
            ws_ptr,
            out,
            static_cast<std::uint32_t>(m),
            static_cast<std::uint32_t>(n),
            static_cast<std::uint32_t>(k));
    } else if (aligned16) {
        fp8_wmma_128x128_bk64_kernel<OutBf16, true>
            <<<grid, block, 0, stream>>>(a_ptr, as_ptr, w_ptr, ws_ptr, out, m, n, k);
    } else {
        fp8_wmma_128x128_bk64_kernel<OutBf16, false>
            <<<grid, block, 0, stream>>>(a_ptr, as_ptr, w_ptr, ws_ptr, out, m, n, k);
    }
}

}  // namespace

void launch_skinny_dense_nt_kernel(
    const void* a,
    const void* w,
    void* out,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    std::size_t batch,
    std::size_t lda,
    std::size_t stride_a,
    std::size_t ldw,
    std::size_t stride_w,
    std::size_t ldc,
    std::size_t stride_c,
    DataType dtype,
    hipStream_t stream) {
    switch (dtype) {
        case DataType::F32:
            dispatch_skinny_nt<F32Traits>(
                a, w, out, m, n, k, batch, lda, stride_a, ldw, stride_w, ldc, stride_c, stream);
            break;
        case DataType::BF16:
            dispatch_skinny_nt<Bf16Traits>(
                a, w, out, m, n, k, batch, lda, stride_a, ldw, stride_w, ldc, stride_c, stream);
            break;
        case DataType::F16:
            dispatch_skinny_nt<F16Traits>(
                a, w, out, m, n, k, batch, lda, stride_a, ldw, stride_w, ldc, stride_c, stream);
            break;
        default: throw std::invalid_argument("amiom::ops::linear: unsupported dtype " + std::string(dtype_name(dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_skinny_dense_nn_kernel(
    const void* a,
    const void* b,
    void* out,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    DataType dtype,
    hipStream_t stream) {
    switch (dtype) {
        case DataType::F32: dispatch_skinny_nn<F32Traits>(a, b, out, m, n, k, stream); break;
        case DataType::BF16: dispatch_skinny_nn<Bf16Traits>(a, b, out, m, n, k, stream); break;
        case DataType::F16: dispatch_skinny_nn<F16Traits>(a, b, out, m, n, k, stream); break;
        default: throw std::invalid_argument("amiom::ops::matmul: unsupported dtype " + std::string(dtype_name(dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_fp8_skinny_kernel(
    const void* a,
    const void* a_scale,
    const void* w,
    const void* w_scale,
    void* out,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    DataType out_dtype,
    hipStream_t stream) {
    switch (out_dtype) {
        case DataType::BF16: dispatch_fp8_skinny<true>(a, a_scale, w, w_scale, out, m, n, k, stream); break;
        case DataType::F32: dispatch_fp8_skinny<false>(a, a_scale, w, w_scale, out, m, n, k, stream); break;
        default:
            throw std::invalid_argument(
                "amiom::ops::linear_fp8: unsupported output dtype " + std::string(dtype_name(out_dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_fp8_wmma_kernel(
    const void* a,
    const void* a_scale,
    const void* w,
    const void* w_scale,
    void* out,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    DataType out_dtype,
    hipStream_t stream) {
    switch (out_dtype) {
        case DataType::BF16: dispatch_fp8_wmma<true>(a, a_scale, w, w_scale, out, m, n, k, stream); break;
        case DataType::F32: dispatch_fp8_wmma<false>(a, a_scale, w, w_scale, out, m, n, k, stream); break;
        default:
            throw std::invalid_argument(
                "amiom::ops::linear_fp8: unsupported output dtype " + std::string(dtype_name(out_dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace amiom::ops::detail
