// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "ops/rope/rope_detail.hpp"

namespace amiom::ops::detail {

namespace {

// Local gfx1201 (RDNA4) Wave32 helpers (zero sibling op header dependencies).
#define R4D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

using u32x2 = unsigned int __attribute__((ext_vector_type(2)));
using u32x4 = unsigned int __attribute__((ext_vector_type(4)));

#ifdef __HIP_DEVICE_COMPILE__
#define ROPE_GLOBAL __attribute__((address_space(1)))
#define ROPE_CONST __attribute__((address_space(4)))
#else
#define ROPE_GLOBAL
#define ROPE_CONST
#endif

template <class T>
using GlobalConstPtr = const ROPE_GLOBAL T*;

template <class T>
using GlobalMutPtr = ROPE_GLOBAL T*;

template <class T>
using ConstPtr = const ROPE_CONST T*;

template <class T>
__device__ __forceinline__ GlobalConstPtr<T> as_global(const T* p) {
    return (GlobalConstPtr<T>)p;
}

template <class T>
__device__ __forceinline__ GlobalMutPtr<T> as_global_mut(T* p) {
    return (GlobalMutPtr<T>)p;
}

template <class T>
__device__ __forceinline__ ConstPtr<T> uniform_const(const T* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    const auto u = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p));
    const auto lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u)));
    const auto hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u >> 32u)));
    const auto* up =
        reinterpret_cast<const T*>(static_cast<std::uintptr_t>((static_cast<std::uint64_t>(hi) << 32u) | lo));
    return (ConstPtr<T>)up;
#else
    return (ConstPtr<T>)p;
#endif
}

template <bool kDecodeNT, class T>
__device__ __forceinline__ T load_global(const T* p) {
    if constexpr (kDecodeNT) {
        return __builtin_nontemporal_load(as_global(p));
    } else {
        return *as_global(p);
    }
}

template <class T>
__device__ __forceinline__ void store_global(T* p, T val) {
    *as_global_mut(p) = val;
}

__device__ __forceinline__ float bf16w_lo(std::uint32_t w) { return __uint_as_float(w << 16u); }
__device__ __forceinline__ float bf16w_hi(std::uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ float bf16_u16_to_f32(std::uint16_t h) {
    return __uint_as_float(static_cast<std::uint32_t>(h) << 16u);
}

__device__ __forceinline__ std::uint32_t bf16_hi_rne(float f) {
    const std::uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return u | 0x00400000u;
    }
    return u + 0x7FFFu + ((u >> 16u) & 1u);
}

__device__ __forceinline__ std::uint32_t bf16_pack_hi(std::uint32_t lo_hi, std::uint32_t hi_hi) {
    return __builtin_amdgcn_perm(hi_hi, lo_hi, 0x07060302u);
}

struct RotatedPair {
    float y0;
    float y1;
};

__device__ __forceinline__ RotatedPair rotate_pair(float a, float b, float c, float s, std::uint32_t sin_sign_mask) {
    const float s_eff = __uint_as_float(__float_as_uint(s) ^ sin_sign_mask);
    return RotatedPair{
        __builtin_fmaf(a, c, -(b * s_eff)),
        __builtin_fmaf(a, s_eff, b * c),
    };
}

template <class Elem, bool kDecodeNT>
__device__ __forceinline__ void copy_prefix(const Elem* x_head, Elem* o_head, std::size_t prefix, std::uint32_t lane) {
    using RawElem = std::conditional_t<sizeof(Elem) == 4u, std::uint32_t, std::uint16_t>;
    static_assert(sizeof(RawElem) == sizeof(Elem));
    const auto* xr = reinterpret_cast<const RawElem*>(x_head);
    auto* oraw = reinterpret_cast<RawElem*>(o_head);
    constexpr std::size_t kVecElems = sizeof(u32x4) / sizeof(RawElem);

    const bool vec16 = ((reinterpret_cast<std::uintptr_t>(xr) | reinterpret_cast<std::uintptr_t>(oraw)) & 15u) == 0u;
    std::size_t tail_start = 0u;
    if (vec16) {
        const std::size_t vec_count = prefix / kVecElems;
        const auto* xv = reinterpret_cast<const u32x4*>(xr);
        auto* ov = reinterpret_cast<u32x4*>(oraw);
        for (std::size_t vi = lane; vi < vec_count; vi += kRopeWaveSize) {
            store_global(ov + vi, load_global<kDecodeNT>(xv + vi));
        }
        tail_start = vec_count * kVecElems;
    }
    for (std::size_t d = tail_start + lane; d < prefix; d += kRopeWaveSize) {
        store_global(oraw + d, load_global<kDecodeNT>(xr + d));
    }
}

template <bool kDecodeNT>
__device__ __forceinline__ void rotate_tail(
    const float* x_tail,
    float* o_tail,
    ConstPtr<float> cs_cos,
    ConstPtr<float> cs_sin,
    std::size_t half,
    std::uint32_t lane,
    std::uint32_t sin_sign_mask) {
    const bool pair_vec8 =
        ((reinterpret_cast<std::uintptr_t>(x_tail) | reinterpret_cast<std::uintptr_t>(o_tail)) & 7u) == 0u;
    if (pair_vec8) {
        const auto* xp = reinterpret_cast<const u32x2*>(x_tail);
        auto* op = reinterpret_cast<u32x2*>(o_tail);
        for (std::size_t i = lane; i < half; i += kRopeWaveSize) {
            const u32x2 pair = load_global<kDecodeNT>(xp + i);
            const RotatedPair y =
                rotate_pair(__uint_as_float(pair[0]), __uint_as_float(pair[1]), cs_cos[i], cs_sin[i], sin_sign_mask);
            u32x2 out_pair;
            out_pair[0] = __float_as_uint(y.y0);
            out_pair[1] = __float_as_uint(y.y1);
            store_global(op + i, out_pair);
        }
    } else {
        for (std::size_t i = lane; i < half; i += kRopeWaveSize) {
            const float a = load_global<kDecodeNT>(x_tail + 2u * i);
            const float b = load_global<kDecodeNT>(x_tail + 2u * i + 1u);
            const RotatedPair y = rotate_pair(a, b, cs_cos[i], cs_sin[i], sin_sign_mask);
            store_global(o_tail + 2u * i, y.y0);
            store_global(o_tail + 2u * i + 1u, y.y1);
        }
    }
}

template <bool kDecodeNT>
__device__ __forceinline__ void rotate_tail(
    const std::uint16_t* x_tail,
    std::uint16_t* o_tail,
    ConstPtr<float> cs_cos,
    ConstPtr<float> cs_sin,
    std::size_t half,
    std::uint32_t lane,
    std::uint32_t sin_sign_mask) {
    const bool pair_aligned =
        ((reinterpret_cast<std::uintptr_t>(x_tail) | reinterpret_cast<std::uintptr_t>(o_tail)) & 3u) == 0u;
    if (pair_aligned) {
        const auto* xp = reinterpret_cast<const std::uint32_t*>(x_tail);
        auto* op = reinterpret_cast<std::uint32_t*>(o_tail);
        for (std::size_t i = lane; i < half; i += kRopeWaveSize) {
            const std::uint32_t packed = load_global<kDecodeNT>(xp + i);
            const RotatedPair y = rotate_pair(bf16w_lo(packed), bf16w_hi(packed), cs_cos[i], cs_sin[i], sin_sign_mask);
            store_global(op + i, bf16_pack_hi(bf16_hi_rne(y.y0), bf16_hi_rne(y.y1)));
        }
    } else {
        for (std::size_t i = lane; i < half; i += kRopeWaveSize) {
            const float a = bf16_u16_to_f32(load_global<kDecodeNT>(x_tail + 2u * i));
            const float b = bf16_u16_to_f32(load_global<kDecodeNT>(x_tail + 2u * i + 1u));
            const RotatedPair y = rotate_pair(a, b, cs_cos[i], cs_sin[i], sin_sign_mask);
            store_global(o_tail + 2u * i, static_cast<std::uint16_t>(bf16_hi_rne(y.y0) >> 16u));
            store_global(o_tail + 2u * i + 1u, static_cast<std::uint16_t>(bf16_hi_rne(y.y1) >> 16u));
        }
    }
}

// x and out omit __restrict__ because exact in-place execution (x == out) is supported.
// cos_sin and positions are validated to never overlap out.
template <class Elem, bool kDecodeNT>
__global__ __launch_bounds__(kDecodeNT ? kRopeWaveSize : (kRopeMaxHeadsPerBlock* kRopeWaveSize))
    R4D_WAVES(4) void rope_kernel(
        const Elem* x,
        const float* __restrict__ cos_sin,
        const std::int32_t* __restrict__ positions,
        Elem* out,
        std::size_t rows,
        std::size_t heads,
        std::size_t head_dim,
        std::size_t rope_dim,
        std::size_t max_pos,
        std::uint32_t sin_sign_mask,
        bool in_place) {
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t wave_id = threadIdx.x >> 5u;
    const std::uint32_t heads_per_block = blockDim.x >> 5u;
    const std::size_t prefix = head_dim - rope_dim;
    const std::size_t half = rope_dim >> 1u;
    const std::size_t h_stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(heads_per_block);

    for (std::size_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const auto* pos_ptr = uniform_const(positions + r);
#if defined(__HIP_DEVICE_COMPILE__)
        const std::int32_t p = __builtin_amdgcn_readfirstlane(*pos_ptr);
#else
        const std::int32_t p = *pos_ptr;
#endif
        if (p < 0 || static_cast<std::size_t>(p) >= max_pos) {
            continue;
        }

        const float* cs_row = cos_sin + static_cast<std::size_t>(p) * rope_dim;
        const auto* cs_cos = uniform_const(cs_row);
        const auto* cs_sin = uniform_const(cs_row + half);
        const std::size_t row_base = r * heads * head_dim;

        for (std::size_t h = static_cast<std::size_t>(blockIdx.x) * heads_per_block + wave_id; h < heads;
             h += h_stride) {
            const std::size_t head_off = row_base + h * head_dim;
            const Elem* x_head = x + head_off;
            Elem* o_head = out + head_off;

            if (!in_place && prefix > 0u) {
                copy_prefix<Elem, kDecodeNT>(x_head, o_head, prefix, lane);
            }
            rotate_tail<kDecodeNT>(x_head + prefix, o_head + prefix, cs_cos, cs_sin, half, lane, sin_sign_mask);
        }
    }
}

template <class Elem, bool kDecodeNT>
void launch_rope_inst(
    const void* x,
    const float* cos_sin,
    const std::int32_t* positions,
    void* out,
    const RopeDims& dims,
    std::uint32_t sin_sign_mask,
    dim3 grid,
    dim3 block,
    hipStream_t stream) {
    hipLaunchKernelGGL(
        (rope_kernel<Elem, kDecodeNT>),
        grid,
        block,
        0,
        stream,
        static_cast<const Elem*>(x),
        cos_sin,
        positions,
        static_cast<Elem*>(out),
        dims.rows,
        dims.heads,
        dims.head_dim,
        dims.rope_dim,
        dims.max_pos,
        sin_sign_mask,
        dims.in_place);
}

}  // namespace

void launch_rope_kernel(
    const void* x,
    const float* cos_sin,
    const std::int32_t* positions,
    void* out,
    DataType dtype,
    const RopeDims& dims,
    bool inverse,
    const RopeLaunchConfig& config,
    hipStream_t stream) {
    if (dims.rows == 0u || config.grid_x == 0u || config.grid_y == 0u) {
        return;
    }
    const dim3 grid(config.grid_x, config.grid_y, 1u);
    const dim3 block(config.block_x, 1u, 1u);
    const std::uint32_t sin_sign_mask = inverse ? 0x80000000u : 0u;

    if (dtype == DataType::BF16) {
        if (config.decode_nt) {
            launch_rope_inst<std::uint16_t, true>(x, cos_sin, positions, out, dims, sin_sign_mask, grid, block, stream);
        } else {
            launch_rope_inst<std::uint16_t, false>(
                x, cos_sin, positions, out, dims, sin_sign_mask, grid, block, stream);
        }
    } else if (dtype == DataType::F32) {
        if (config.decode_nt) {
            launch_rope_inst<float, true>(x, cos_sin, positions, out, dims, sin_sign_mask, grid, block, stream);
        } else {
            launch_rope_inst<float, false>(x, cos_sin, positions, out, dims, sin_sign_mask, grid, block, stream);
        }
    } else {
        throw std::invalid_argument("amiom::ops::rope: unsupported dtype " + std::string(dtype_name(dtype)));
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace amiom::ops::detail
