// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "ops/router_act/router_act_detail.hpp"

namespace amiom::ops::detail {

namespace {

// Local gfx1201 helpers (zero sibling op dependencies).
#define R4D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

using u32x4 = unsigned int __attribute__((ext_vector_type(4)));

#ifdef __HIP_DEVICE_COMPILE__
#define ROUTER_GLOBAL __attribute__((address_space(1)))
#define ROUTER_CONST __attribute__((address_space(4)))
#else
#define ROUTER_GLOBAL
#define ROUTER_CONST
#endif

template <class T>
__device__ __forceinline__ const ROUTER_GLOBAL T* as_global(const T* p) {
    return (const ROUTER_GLOBAL T*)p;
}

template <class T>
__device__ __forceinline__ ROUTER_GLOBAL T* as_global_mut(T* p) {
    return (ROUTER_GLOBAL T*)p;
}

template <class T>
const __device__ __forceinline__ ROUTER_CONST T* uniform_const(const T* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    const auto u = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p));
    const auto lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u)));
    const auto hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u >> 32u)));
    const auto* up =
        reinterpret_cast<const T*>(static_cast<std::uintptr_t>((static_cast<std::uint64_t>(hi) << 32u) | lo));
    return (const ROUTER_CONST T*)up;
#else
    return (const ROUTER_CONST T*)p;
#endif
}

__device__ __forceinline__ float bf16w_lo(std::uint32_t w) { return __uint_as_float(w << 16u); }
__device__ __forceinline__ float bf16w_hi(std::uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ std::uint32_t ldg_u16(const std::uint16_t* p) { return *as_global(p); }

template <bool UseNT, class T>
__device__ __forceinline__ T ld_nt_or_global(const ROUTER_GLOBAL T* p) {
    if constexpr (UseNT) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

template <bool UseNT>
__device__ __forceinline__ std::uint32_t ld_nt_or_global_u16(const std::uint16_t* p) {
    if constexpr (UseNT) {
        return static_cast<std::uint32_t>(__builtin_nontemporal_load(as_global(p)));
    } else {
        return ldg_u16(p);
    }
}

__device__ __forceinline__ float load_elem_f32_or_bf16(const void* base, bool is_bf16, std::size_t idx) {
    if (is_bf16) {
        return __uint_as_float(ldg_u16(reinterpret_cast<const std::uint16_t*>(base) + idx) << 16u);
    }
    return as_global(reinterpret_cast<const float*>(base))[idx];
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

__device__ __forceinline__ float readlane_f32(float v, int src_lane) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int uniform_lane = __builtin_amdgcn_readfirstlane(src_lane);
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), uniform_lane));
#else
    (void)src_lane;
    return v;
#endif
}

template <int N>
__device__ __forceinline__ std::uint32_t xor_lane_u32(std::uint32_t v) {
    static_assert(N >= 1 && N <= 16 && (N & (N - 1)) == 0, "lane xor offset must be a power of 2 in [1, 16]");
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (N < 16) {
        return static_cast<std::uint32_t>(
            __builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x160 | N, 0xf, 0xf, true));
    } else {
        return static_cast<std::uint32_t>(__builtin_amdgcn_permlanex16(
            static_cast<int>(v), static_cast<int>(v), 0x76543210u, 0xFEDCBA98u, false, false));
    }
#else
    return v;
#endif
}

template <int N>
__device__ __forceinline__ std::uint64_t xor_lane_u64(std::uint64_t v) {
    const std::uint32_t lo = xor_lane_u32<N>(static_cast<std::uint32_t>(v));
    const std::uint32_t hi = xor_lane_u32<N>(static_cast<std::uint32_t>(v >> 32u));
    return (static_cast<std::uint64_t>(hi) << 32u) | lo;
}

__device__ __forceinline__ std::uint64_t wave_max_u64(std::uint64_t b) {
    std::uint64_t o = xor_lane_u64<16>(b);
    b = (b > o) ? b : o;
    o = xor_lane_u64<8>(b);
    b = (b > o) ? b : o;
    o = xor_lane_u64<4>(b);
    b = (b > o) ? b : o;
    o = xor_lane_u64<2>(b);
    b = (b > o) ? b : o;
    o = xor_lane_u64<1>(b);
    b = (b > o) ? b : o;
    return b;
}

__device__ __forceinline__ bool read_image_mask(const void* image_mask, int elem_bytes, std::size_t row) {
    if (image_mask == nullptr || elem_bytes == 0) {
        return false;
    }
    if (elem_bytes == 4) {
        return uniform_const(reinterpret_cast<const std::int32_t*>(image_mask))[row] != 0;
    }
    return uniform_const(reinterpret_cast<const std::uint8_t*>(image_mask))[row] != 0u;
}

__device__ __forceinline__ float router_sqrt_softplus(float z) {
    if (isnan(z)) {
        return z;
    }
    if (z > 20.0f) {
        return sqrtf(z);
    }
    const float e = expf(z);
    const float sp = (z < -10.0f) ? (e - 0.5f * e * e) : log1pf(e);
    return sqrtf(sp);
}

__device__ __forceinline__ std::uint64_t router_rank_key(float rank, std::uint32_t e) {
    std::uint32_t u = __float_as_uint(rank);
    if (u == 0x80000000u) {
        u = 0u;
    }
    const std::uint32_t ordered = ((u & 0x80000000u) != 0u) ? ~u : (u | 0x80000000u);
    return (rank > -INFINITY) ? ((static_cast<std::uint64_t>(ordered) << 32u) | ~e) : 0ull;
}

template <int OWN>
__device__ __forceinline__ void router_select_wave(
    const float (&z)[OWN],
    const float* bias,
    const float* bias_vl,
    const void* image_mask,
    int image_mask_elem_bytes,
    std::int32_t* picks,
    float* weights,
    std::size_t row,
    std::uint32_t experts,
    std::int32_t top_k,
    float route_scale,
    bool norm_topk_prob) {
    const std::uint32_t lane = threadIdx.x & 31u;
    const bool use_vl = read_image_mask(image_mask, image_mask_elem_bytes, row);
    const auto* bsel = uniform_const(use_vl ? bias_vl : bias);

    float s[OWN];
    std::uint64_t key[OWN];
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const std::uint32_t e = lane + 32u * static_cast<std::uint32_t>(i);
        const std::uint32_t ec = (e < experts) ? e : 0u;
        const float b = bsel[ec];
        const float score = (e < experts) ? router_sqrt_softplus(z[i]) : 0.0f;
        s[i] = score;
        key[i] = (e < experts) ? router_rank_key(score + b, e) : 0ull;
    }

    std::int32_t my_pick = -1;
    float my_score = 0.0f;
    std::uint64_t below = ~0ull;

    for (std::int32_t j = 0; j < top_k; ++j) {
        std::uint64_t best = 0ull;
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const std::uint64_t cand = (key[i] < below) ? key[i] : 0ull;
            best = (cand > best) ? cand : best;
        }
        best = wave_max_u64(best);
        if (best == 0ull) {
            break;
        }
        const std::uint32_t win_e = ~static_cast<std::uint32_t>(best);
        const std::uint32_t win_slot = win_e >> 5u;
        float slot_s = 0.0f;
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            if (static_cast<std::uint32_t>(i) == win_slot) {
                slot_s = s[i];
            }
        }
        const float win_s = readlane_f32(slot_s, static_cast<int>(win_e & 31u));
        if (static_cast<std::int32_t>(lane) == j) {
            my_pick = static_cast<std::int32_t>(win_e);
            my_score = win_s;
        }
        below = best;
    }

    float sum_w = 0.0f;
    for (std::int32_t j = 0; j < top_k; ++j) {
        sum_w += readlane_f32(my_score, j);
    }

    if (static_cast<std::int32_t>(lane) < top_k) {
        float out_w = 0.0f;
        if (my_pick >= 0) {
            out_w = (norm_topk_prob && top_k > 1) ? ((my_score / (sum_w + 1e-20f)) * route_scale)
                                                  : (my_score * route_scale);
        }
        const std::size_t out_base = row * static_cast<std::size_t>(top_k);
        as_global_mut(picks + out_base)[lane] = my_pick;
        as_global_mut(weights + out_base)[lane] = out_w;
    }
}

template <int OWN>
__global__ __launch_bounds__(kRouterSelectBlockSize) R4D_WAVES(4) void router_select_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const void* __restrict__ image_mask,
    int image_mask_elem_bytes,
    std::int32_t* __restrict__ picks,
    float* __restrict__ weights,
    std::size_t rows,
    std::uint32_t experts,
    std::int32_t top_k,
    float route_scale,
    float gate_temp,
    bool norm_topk_prob) {
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::size_t row_stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(kRouterSelectRowsPerBlock);

    for (std::size_t row =
             static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kRouterSelectRowsPerBlock) + wave;
         row < rows;
         row += row_stride) {
        const auto* row_logits = as_global(logits + row * static_cast<std::size_t>(experts));
        float z[OWN];
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const std::uint32_t e = lane + 32u * static_cast<std::uint32_t>(i);
            const std::uint32_t ec = (e < experts) ? e : 0u;
            const float raw = row_logits[ec];
            z[i] = (e < experts) ? (raw / gate_temp) : 0.0f;
        }
        router_select_wave<OWN>(
            z,
            bias,
            bias_vl,
            image_mask,
            image_mask_elem_bytes,
            picks,
            weights,
            row,
            experts,
            top_k,
            route_scale,
            norm_topk_prob);
    }
}

template <int OWN, bool WIsBf16, bool UseNT>
__global__ __launch_bounds__(kRouterActBlockSize) R4D_WAVES(4) void router_act_kernel(
    const void* __restrict__ x,
    bool x_is_bf16,
    const void* __restrict__ w_gate,
    bool w_aligned16,
    const float* __restrict__ bias,
    const void* __restrict__ norm_weight,
    bool norm_weight_is_bf16,
    const float* __restrict__ bias_vl,
    const void* __restrict__ image_mask,
    int image_mask_elem_bytes,
    std::int32_t* __restrict__ picks,
    float* __restrict__ weights,
    std::size_t rows,
    std::uint32_t experts,
    std::size_t dim,
    std::int32_t top_k,
    float route_scale,
    float gate_temp,
    float norm_eps,
    bool norm_topk_prob) {
    __shared__ alignas(16) float xn_tile[kRouterActTileD];
    __shared__ alignas(16) float z_lds[kRouterMaxExperts];
    __shared__ float rms_red[8];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wave = tid >> 5u;

    for (std::size_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const std::size_t x_row_off = r * dim;
        float inv = 1.0f;
        if (norm_weight != nullptr) {
            float sum_sq = 0.0f;
            for (std::size_t d = tid; d < dim; d += kRouterActBlockSize) {
                const float xv = load_elem_f32_or_bf16(x, x_is_bf16, x_row_off + d);
                sum_sq = fmaf(xv, xv, sum_sq);
            }
            sum_sq = wave_sum(sum_sq);
            if (lane == 0u) {
                rms_red[wave] = sum_sq;
            }
            lds_barrier();
            float total_sq = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                total_sq += rms_red[w];
            }
            inv = rsqrtf(total_sq / static_cast<float>(dim) + norm_eps);
        }

        for (std::size_t d0 = 0u; d0 < dim; d0 += kRouterActTileD) {
            const std::size_t rem = dim - d0;
            const std::size_t tile_len = (rem < kRouterActTileD) ? rem : kRouterActTileD;

            for (std::size_t t = tid; t < tile_len; t += kRouterActBlockSize) {
                float xv = load_elem_f32_or_bf16(x, x_is_bf16, x_row_off + d0 + t);
                if (norm_weight != nullptr) {
                    const float nw = load_elem_f32_or_bf16(norm_weight, norm_weight_is_bf16, d0 + t);
                    xv = nw * (xv * inv);
                }
                xn_tile[t] = xv;
            }
            lds_barrier();

            const bool first_tile = (d0 == 0u);
            const bool last_tile = (d0 + tile_len >= dim);
            const auto* x4 = reinterpret_cast<const u32x4*>(xn_tile);

            for (std::size_t e = wave; e < static_cast<std::size_t>(experts); e += 8u) {
                float acc = 0.0f;
                if constexpr (WIsBf16) {
                    const auto* w_row = reinterpret_cast<const std::uint16_t*>(w_gate) + e * dim + d0;
                    if (w_aligned16) {
                        const std::size_t tile_vec = tile_len >> 3u;
                        const auto* w4 = as_global(reinterpret_cast<const u32x4*>(w_row));
                        for (std::size_t v = lane; v < tile_vec; v += 32u) {
                            const u32x4 wv = ld_nt_or_global<UseNT>(w4 + v);
                            const u32x4 xv0 = x4[v * 2u];
                            const u32x4 xv1 = x4[v * 2u + 1u];
                            acc = fmaf(__uint_as_float(xv0[0]), bf16w_lo(wv[0]), acc);
                            acc = fmaf(__uint_as_float(xv0[1]), bf16w_hi(wv[0]), acc);
                            acc = fmaf(__uint_as_float(xv0[2]), bf16w_lo(wv[1]), acc);
                            acc = fmaf(__uint_as_float(xv0[3]), bf16w_hi(wv[1]), acc);
                            acc = fmaf(__uint_as_float(xv1[0]), bf16w_lo(wv[2]), acc);
                            acc = fmaf(__uint_as_float(xv1[1]), bf16w_hi(wv[2]), acc);
                            acc = fmaf(__uint_as_float(xv1[2]), bf16w_lo(wv[3]), acc);
                            acc = fmaf(__uint_as_float(xv1[3]), bf16w_hi(wv[3]), acc);
                        }
                    } else {
                        for (std::size_t t = lane; t < tile_len; t += 32u) {
                            const float wf = __uint_as_float(ld_nt_or_global_u16<UseNT>(w_row + t) << 16u);
                            acc = fmaf(xn_tile[t], wf, acc);
                        }
                    }
                } else {
                    const auto* w_row = reinterpret_cast<const float*>(w_gate) + e * dim + d0;
                    if (w_aligned16) {
                        const std::size_t tile_vec = tile_len >> 2u;
                        const auto* w4 = as_global(reinterpret_cast<const u32x4*>(w_row));
                        for (std::size_t v = lane; v < tile_vec; v += 32u) {
                            const u32x4 wv = ld_nt_or_global<UseNT>(w4 + v);
                            const u32x4 xv = x4[v];
                            acc = fmaf(__uint_as_float(xv[0]), __uint_as_float(wv[0]), acc);
                            acc = fmaf(__uint_as_float(xv[1]), __uint_as_float(wv[1]), acc);
                            acc = fmaf(__uint_as_float(xv[2]), __uint_as_float(wv[2]), acc);
                            acc = fmaf(__uint_as_float(xv[3]), __uint_as_float(wv[3]), acc);
                        }
                    } else {
                        const auto* wg = as_global(w_row);
                        for (std::size_t t = lane; t < tile_len; t += 32u) {
                            const float wf = ld_nt_or_global<UseNT>(wg + t);
                            acc = fmaf(xn_tile[t], wf, acc);
                        }
                    }
                }

                acc = wave_sum(acc);
                if (lane == 0u) {
                    float total = first_tile ? acc : (z_lds[e] + acc);
                    if (last_tile) {
                        total /= gate_temp;
                    }
                    z_lds[e] = total;
                }
            }
            lds_barrier();
        }

        if (wave == 0u) {
            float z[OWN];
#pragma unroll
            for (int i = 0; i < OWN; ++i) {
                const std::uint32_t e = lane + 32u * static_cast<std::uint32_t>(i);
                z[i] = (e < experts) ? z_lds[e] : 0.0f;
            }
            router_select_wave<OWN>(
                z,
                bias,
                bias_vl,
                image_mask,
                image_mask_elem_bytes,
                picks,
                weights,
                r,
                experts,
                top_k,
                route_scale,
                norm_topk_prob);
        }

        if (r + static_cast<std::size_t>(gridDim.x) < rows) {
            lds_barrier();
        }
    }
}

template <class Fn>
void dispatch_own(std::uint32_t own, const char* op_name, Fn&& fn) {
    switch (own) {
        case 4u: fn(std::integral_constant<int, 4>{}); break;
        case 8u: fn(std::integral_constant<int, 8>{}); break;
        case 12u: fn(std::integral_constant<int, 12>{}); break;
        case 16u: fn(std::integral_constant<int, 16>{}); break;
        default: throw std::invalid_argument(std::string(op_name) + ": unsupported OWN=" + std::to_string(own));
    }
}

template <class Fn>
void dispatch_bool(bool value, Fn&& fn) {
    if (value) {
        fn(std::true_type{});
    } else {
        fn(std::false_type{});
    }
}

[[nodiscard]] int mask_elem_bytes(const void* image_mask, DataType dtype) {
    if (image_mask == nullptr) {
        return 0;
    }
    if (dtype == DataType::I32) {
        return 4;
    }
    if (dtype == DataType::U8 || dtype == DataType::BOOL) {
        return 1;
    }
    throw std::invalid_argument(
        "amiom::ops::router_act: unsupported image_mask dtype " + std::string(dtype_name(dtype)));
}

}  // namespace

void launch_router_act_kernel(
    const void* x,
    DataType x_dtype,
    const void* w_gate,
    DataType w_gate_dtype,
    const float* bias,
    const void* norm_weight,
    DataType norm_weight_dtype,
    const float* bias_vl,
    const void* image_mask,
    DataType image_mask_dtype,
    std::int32_t* picks,
    float* weights,
    std::size_t rows,
    std::size_t experts,
    std::size_t dim,
    std::int32_t top_k,
    float route_scale,
    float gate_temp,
    float norm_eps,
    bool norm_topk_prob,
    RouterActLaunchConfig config,
    hipStream_t stream) {
    if (rows == 0u || experts == 0u || dim == 0u || config.grid_x == 0u || config.block_x == 0u) {
        return;
    }

    if (x_dtype != DataType::F32 && x_dtype != DataType::BF16) {
        throw std::invalid_argument("amiom::ops::router_act: unsupported x dtype " + std::string(dtype_name(x_dtype)));
    }
    if (w_gate_dtype != DataType::F32 && w_gate_dtype != DataType::BF16) {
        throw std::invalid_argument(
            "amiom::ops::router_act: unsupported w_gate dtype " + std::string(dtype_name(w_gate_dtype)));
    }
    if (norm_weight != nullptr && norm_weight_dtype != DataType::F32 && norm_weight_dtype != DataType::BF16) {
        throw std::invalid_argument(
            "amiom::ops::router_act: unsupported norm_weight dtype " + std::string(dtype_name(norm_weight_dtype)));
    }

    const bool x_is_bf16 = (x_dtype == DataType::BF16);
    const bool w_is_bf16 = (w_gate_dtype == DataType::BF16);
    const bool nw_is_bf16 = (norm_weight != nullptr) && (norm_weight_dtype == DataType::BF16);
    const std::size_t w_elem_bytes = w_is_bf16 ? 2u : 4u;
    const bool w_aligned16 =
        ((reinterpret_cast<std::uintptr_t>(w_gate) & 15u) == 0u) && (((dim * w_elem_bytes) & 15u) == 0u);
    const bool use_nt = config.use_nontemporal_w && (rows == 1u);
    const int mask_bytes = mask_elem_bytes(image_mask, image_mask_dtype);

    const dim3 grid(config.grid_x);
    const dim3 block(config.block_x);
    const auto experts_u32 = static_cast<std::uint32_t>(experts);

    dispatch_own(config.own, "amiom::ops::router_act", [&](auto own_c) {
        dispatch_bool(w_is_bf16, [&](auto w_bf16_c) {
            dispatch_bool(use_nt, [&](auto use_nt_c) {
                router_act_kernel<decltype(own_c)::value, decltype(w_bf16_c)::value, decltype(use_nt_c)::value>
                    <<<grid, block, 0, stream>>>(
                        x,
                        x_is_bf16,
                        w_gate,
                        w_aligned16,
                        bias,
                        norm_weight,
                        nw_is_bf16,
                        bias_vl,
                        image_mask,
                        mask_bytes,
                        picks,
                        weights,
                        rows,
                        experts_u32,
                        dim,
                        top_k,
                        route_scale,
                        gate_temp,
                        norm_eps,
                        norm_topk_prob);
            });
        });
    });
    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_router_select_kernel(
    const float* logits,
    const float* bias,
    const float* bias_vl,
    const void* image_mask,
    DataType image_mask_dtype,
    std::int32_t* picks,
    float* weights,
    std::size_t rows,
    std::size_t experts,
    std::int32_t top_k,
    float route_scale,
    float gate_temp,
    bool norm_topk_prob,
    RouterSelectLaunchConfig config,
    hipStream_t stream) {
    if (rows == 0u || experts == 0u || config.grid_x == 0u || config.block_x == 0u) {
        return;
    }

    const int mask_bytes = mask_elem_bytes(image_mask, image_mask_dtype);
    const dim3 grid(config.grid_x);
    const dim3 block(config.block_x);
    const auto experts_u32 = static_cast<std::uint32_t>(experts);

    dispatch_own(config.own, "amiom::ops::router_select", [&](auto own_c) {
        router_select_kernel<decltype(own_c)::value><<<grid, block, 0, stream>>>(
            logits,
            bias,
            bias_vl,
            image_mask,
            mask_bytes,
            picks,
            weights,
            rows,
            experts_u32,
            top_k,
            route_scale,
            gate_temp,
            norm_topk_prob);
    });
    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace amiom::ops::detail
