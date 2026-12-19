// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "ops/silu_glu/silu_glu_detail.hpp"

namespace amiom::ops::detail {

namespace {

// Local gfx1201 helpers (zero sibling op header dependencies).
#define R4D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

using u32x4 = unsigned int __attribute__((ext_vector_type(4)));

#ifdef __HIP_DEVICE_COMPILE__
#define SILU_GLU_GLOBAL __attribute__((address_space(1)))
#define SILU_GLU_CONST __attribute__((address_space(4)))
#else
#define SILU_GLU_GLOBAL
#define SILU_GLU_CONST
#endif

template <class T>
__device__ __forceinline__ const SILU_GLU_GLOBAL T* as_global(const T* p) {
    return (const SILU_GLU_GLOBAL T*)p;
}

template <class T>
__device__ __forceinline__ SILU_GLU_GLOBAL T* as_global_mut(T* p) {
    return (SILU_GLU_GLOBAL T*)p;
}

template <class T>
const __device__ __forceinline__ SILU_GLU_CONST T* uniform_const(const T* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    const auto u = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p));
    const auto lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u)));
    const auto hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u >> 32u)));
    const auto* up =
        reinterpret_cast<const T*>(static_cast<std::uintptr_t>((static_cast<std::uint64_t>(hi) << 32u) | lo));
    return (const SILU_GLU_CONST T*)up;
#else
    return (const SILU_GLU_CONST T*)p;
#endif
}

template <bool DecodeNT, class T>
__device__ __forceinline__ T load_global(const T* p) {
    const auto* gp = as_global(p);
    if constexpr (DecodeNT) {
        return __builtin_nontemporal_load(gp);
    } else {
        return *gp;
    }
}

__device__ __forceinline__ float bf16w_lo(std::uint32_t w) { return __uint_as_float(w << 16u); }
__device__ __forceinline__ float bf16w_hi(std::uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

__device__ __forceinline__ std::uint32_t f32_to_bf16_hi_rne(float f) {
    const std::uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return u | 0x00400000u;
    }
    return u + 0x00007FFFu + ((u >> 16u) & 1u);
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_rne(float f) {
    return static_cast<std::uint16_t>(f32_to_bf16_hi_rne(f) >> 16u);
}

__device__ __forceinline__ std::uint32_t pack_bf16x2(float lo, float hi) {
    return __builtin_amdgcn_perm(f32_to_bf16_hi_rne(hi), f32_to_bf16_hi_rne(lo), 0x07060302u);
}

enum class ElemType : int { F32 = 0, BF16 = 1 };
enum class WeightKind : int { None = 0, F32 = 1, BF16 = 2 };

template <WeightKind Wt>
__device__ __forceinline__ float load_row_weight(const void* row_weights, std::size_t r) {
    if constexpr (Wt == WeightKind::F32) {
        const auto* wc = uniform_const(reinterpret_cast<const float*>(row_weights));
        return wc[r];
    } else if constexpr (Wt == WeightKind::BF16) {
        const auto* wc = uniform_const(reinterpret_cast<const std::uint16_t*>(row_weights));
        return __uint_as_float(static_cast<std::uint32_t>(wc[r]) << 16u);
    } else {
        return 1.0f;
    }
}

template <WeightKind Wt>
__device__ __forceinline__ float eval_silu_glu(float g, float u, float limit, float rw) {
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    const float silu_g = (g < -88.0f) ? 0.0f : (g / (1.0f + expf(-g)));
    float h = silu_g * u;
    if constexpr (Wt != WeightKind::None) {
        h *= rw;
    }
    return h;
}

template <bool IsConcat, bool DecodeNT, ElemType InT, ElemType OutT, WeightKind Wt>
__global__ __launch_bounds__(kSiluGluBlockSize) R4D_WAVES(4) void silu_glu_vec8_kernel(
    const void* gate,
    const void* up,
    void* out,
    const void* __restrict__ row_weights,
    std::size_t rows,
    std::size_t inter_dim,
    float limit) {
    const std::size_t dim8 = inter_dim >> 3u;
    const std::size_t col_stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const std::size_t col_start =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const std::size_t in_row_stride = IsConcat ? (2u * inter_dim) : inter_dim;

    for (std::size_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const float rw = load_row_weight<Wt>(row_weights, r);

        for (std::size_t c8 = col_start; c8 < dim8; c8 += col_stride) {
            float gv[8];
            float uv[8];

            if constexpr (InT == ElemType::BF16) {
                const auto* g_row = reinterpret_cast<const std::uint16_t*>(gate) + r * in_row_stride;
                const auto* u_row =
                    IsConcat ? (g_row + inter_dim) : (reinterpret_cast<const std::uint16_t*>(up) + r * inter_dim);
                const u32x4 gr = load_global<DecodeNT>(reinterpret_cast<const u32x4*>(g_row) + c8);
                const u32x4 ur = load_global<DecodeNT>(reinterpret_cast<const u32x4*>(u_row) + c8);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    gv[2 * k + 0] = bf16w_lo(gr[k]);
                    gv[2 * k + 1] = bf16w_hi(gr[k]);
                    uv[2 * k + 0] = bf16w_lo(ur[k]);
                    uv[2 * k + 1] = bf16w_hi(ur[k]);
                }
            } else {
                const auto* g_row = reinterpret_cast<const float*>(gate) + r * in_row_stride;
                const auto* u_row =
                    IsConcat ? (g_row + inter_dim) : (reinterpret_cast<const float*>(up) + r * inter_dim);
                const auto* g4 = reinterpret_cast<const u32x4*>(g_row);
                const auto* u4 = reinterpret_cast<const u32x4*>(u_row);
                const u32x4 gr0 = load_global<DecodeNT>(g4 + 2u * c8);
                const u32x4 gr1 = load_global<DecodeNT>(g4 + 2u * c8 + 1u);
                const u32x4 ur0 = load_global<DecodeNT>(u4 + 2u * c8);
                const u32x4 ur1 = load_global<DecodeNT>(u4 + 2u * c8 + 1u);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    gv[k] = __uint_as_float(gr0[k]);
                    gv[k + 4] = __uint_as_float(gr1[k]);
                    uv[k] = __uint_as_float(ur0[k]);
                    uv[k + 4] = __uint_as_float(ur1[k]);
                }
            }

            float ov[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                ov[k] = eval_silu_glu<Wt>(gv[k], uv[k], limit, rw);
            }

            if constexpr (OutT == ElemType::BF16) {
                auto* o_row = reinterpret_cast<std::uint16_t*>(out) + r * inter_dim;
                u32x4 packed;
                packed[0] = pack_bf16x2(ov[0], ov[1]);
                packed[1] = pack_bf16x2(ov[2], ov[3]);
                packed[2] = pack_bf16x2(ov[4], ov[5]);
                packed[3] = pack_bf16x2(ov[6], ov[7]);
                as_global_mut(reinterpret_cast<u32x4*>(o_row))[c8] = packed;
            } else {
                auto* o_row = reinterpret_cast<float*>(out) + r * inter_dim;
                u32x4 out0;
                u32x4 out1;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    out0[k] = __float_as_uint(ov[k]);
                    out1[k] = __float_as_uint(ov[k + 4]);
                }
                auto* o4 = as_global_mut(reinterpret_cast<u32x4*>(o_row));
                o4[2u * c8] = out0;
                o4[2u * c8 + 1u] = out1;
            }
        }
    }
}

template <bool IsConcat, bool DecodeNT, ElemType InT, ElemType OutT, WeightKind Wt>
__global__ __launch_bounds__(kSiluGluBlockSize) R4D_WAVES(4) void silu_glu_scalar_kernel(
    const void* gate,
    const void* up,
    void* out,
    const void* __restrict__ row_weights,
    std::size_t rows,
    std::size_t inter_dim,
    float limit) {
    const std::size_t col_stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const std::size_t col_start =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const std::size_t in_row_stride = IsConcat ? (2u * inter_dim) : inter_dim;

    for (std::size_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const float rw = load_row_weight<Wt>(row_weights, r);

        for (std::size_t c = col_start; c < inter_dim; c += col_stride) {
            float g = 0.0f;
            float u = 0.0f;
            if constexpr (InT == ElemType::BF16) {
                const auto* g_row = reinterpret_cast<const std::uint16_t*>(gate) + r * in_row_stride;
                const auto* u_row =
                    IsConcat ? (g_row + inter_dim) : (reinterpret_cast<const std::uint16_t*>(up) + r * inter_dim);
                const std::uint32_t gb = load_global<DecodeNT>(g_row + c);
                const std::uint32_t ub = load_global<DecodeNT>(u_row + c);
                g = __uint_as_float(gb << 16u);
                u = __uint_as_float(ub << 16u);
            } else {
                const auto* g_row = reinterpret_cast<const float*>(gate) + r * in_row_stride;
                const auto* u_row =
                    IsConcat ? (g_row + inter_dim) : (reinterpret_cast<const float*>(up) + r * inter_dim);
                g = load_global<DecodeNT>(g_row + c);
                u = load_global<DecodeNT>(u_row + c);
            }

            const float y = eval_silu_glu<Wt>(g, u, limit, rw);

            if constexpr (OutT == ElemType::BF16) {
                auto* o_row = as_global_mut(reinterpret_cast<std::uint16_t*>(out) + r * inter_dim);
                o_row[c] = f32_to_bf16_rne(y);
            } else {
                auto* o_row = as_global_mut(reinterpret_cast<float*>(out) + r * inter_dim);
                o_row[c] = y;
            }
        }
    }
}

template <bool IsConcat, bool DecodeNT, ElemType InT, ElemType OutT, WeightKind Wt>
void launch_typed(
    const void* gate,
    const void* up,
    void* out,
    const void* row_weights,
    std::size_t rows,
    std::size_t inter_dim,
    float limit,
    SiluGluLaunchConfig config,
    hipStream_t stream) {
    const dim3 grid(config.grid_x, config.grid_y);
    const dim3 block(config.block_x);
    if (config.use_vec8) {
        silu_glu_vec8_kernel<IsConcat, DecodeNT, InT, OutT, Wt>
            <<<grid, block, 0, stream>>>(gate, up, out, row_weights, rows, inter_dim, limit);
    } else {
        silu_glu_scalar_kernel<IsConcat, DecodeNT, InT, OutT, Wt>
            <<<grid, block, 0, stream>>>(gate, up, out, row_weights, rows, inter_dim, limit);
    }
}

template <bool IsConcat, bool DecodeNT, ElemType InT, ElemType OutT>
void dispatch_weight(
    const void* gate,
    const void* up,
    void* out,
    const void* row_weights,
    WeightKind wt,
    std::size_t rows,
    std::size_t inter_dim,
    float limit,
    SiluGluLaunchConfig config,
    hipStream_t stream) {
    if (wt == WeightKind::None) {
        launch_typed<IsConcat, DecodeNT, InT, OutT, WeightKind::None>(
            gate, up, out, row_weights, rows, inter_dim, limit, config, stream);
    } else if (wt == WeightKind::F32) {
        launch_typed<IsConcat, DecodeNT, InT, OutT, WeightKind::F32>(
            gate, up, out, row_weights, rows, inter_dim, limit, config, stream);
    } else {
        launch_typed<IsConcat, DecodeNT, InT, OutT, WeightKind::BF16>(
            gate, up, out, row_weights, rows, inter_dim, limit, config, stream);
    }
}

template <bool IsConcat, bool DecodeNT>
void dispatch_dtypes(
    const void* gate,
    const void* up,
    void* out,
    ElemType in_t,
    ElemType out_t,
    const void* row_weights,
    WeightKind wt,
    std::size_t rows,
    std::size_t inter_dim,
    float limit,
    SiluGluLaunchConfig config,
    hipStream_t stream) {
    if (in_t == ElemType::BF16 && out_t == ElemType::BF16) {
        dispatch_weight<IsConcat, DecodeNT, ElemType::BF16, ElemType::BF16>(
            gate, up, out, row_weights, wt, rows, inter_dim, limit, config, stream);
    } else if (in_t == ElemType::BF16 && out_t == ElemType::F32) {
        dispatch_weight<IsConcat, DecodeNT, ElemType::BF16, ElemType::F32>(
            gate, up, out, row_weights, wt, rows, inter_dim, limit, config, stream);
    } else if (in_t == ElemType::F32 && out_t == ElemType::BF16) {
        dispatch_weight<IsConcat, DecodeNT, ElemType::F32, ElemType::BF16>(
            gate, up, out, row_weights, wt, rows, inter_dim, limit, config, stream);
    } else {
        dispatch_weight<IsConcat, DecodeNT, ElemType::F32, ElemType::F32>(
            gate, up, out, row_weights, wt, rows, inter_dim, limit, config, stream);
    }
}

[[nodiscard]] ElemType to_elem_type(DataType dt, const char* arg_name) {
    if (dt == DataType::F32) {
        return ElemType::F32;
    }
    if (dt == DataType::BF16) {
        return ElemType::BF16;
    }
    throw std::invalid_argument(
        std::string("amiom::ops::silu_glu: unsupported ") + arg_name + " dtype " + std::string(dtype_name(dt)));
}

[[nodiscard]] WeightKind to_weight_kind(const void* row_weights, DataType dt) {
    if (row_weights == nullptr) {
        return WeightKind::None;
    }
    if (dt == DataType::F32) {
        return WeightKind::F32;
    }
    if (dt == DataType::BF16) {
        return WeightKind::BF16;
    }
    throw std::invalid_argument("amiom::ops::silu_glu: unsupported row_weights dtype " + std::string(dtype_name(dt)));
}

}  // namespace

void launch_silu_glu_kernel(
    const void* gate,
    const void* up,
    void* out,
    DataType in_dtype,
    DataType out_dtype,
    const void* row_weights,
    DataType row_weights_dtype,
    std::size_t rows,
    std::size_t inter_dim,
    float limit,
    bool is_concat,
    SiluGluLaunchConfig config,
    hipStream_t stream) {
    if (rows == 0u || inter_dim == 0u || config.grid_x == 0u || config.grid_y == 0u || config.block_x == 0u) {
        return;
    }

    const ElemType in_t = to_elem_type(in_dtype, "input");
    const ElemType out_t = to_elem_type(out_dtype, "output");
    const WeightKind wt = to_weight_kind(row_weights, row_weights_dtype);
    const bool decode_nt = config.use_nontemporal && (rows == 1u);

    if (is_concat) {
        if (decode_nt) {
            dispatch_dtypes<true, true>(
                gate, up, out, in_t, out_t, row_weights, wt, rows, inter_dim, limit, config, stream);
        } else {
            dispatch_dtypes<true, false>(
                gate, up, out, in_t, out_t, row_weights, wt, rows, inter_dim, limit, config, stream);
        }
    } else {
        if (decode_nt) {
            dispatch_dtypes<false, true>(
                gate, up, out, in_t, out_t, row_weights, wt, rows, inter_dim, limit, config, stream);
        } else {
            dispatch_dtypes<false, false>(
                gate, up, out, in_t, out_t, row_weights, wt, rows, inter_dim, limit, config, stream);
        }
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace amiom::ops::detail
