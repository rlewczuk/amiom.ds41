// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "ops/rmsnorm/rmsnorm_detail.hpp"

namespace amiom::ops::detail {

namespace {

// Local gfx1201 (RDNA4) helpers (zero sibling op header dependencies).
#define R4D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

using u32x2 = unsigned int __attribute__((ext_vector_type(2)));
using u32x4 = unsigned int __attribute__((ext_vector_type(4)));

#ifdef __HIP_DEVICE_COMPILE__
#define RMS_GLOBAL __attribute__((address_space(1)))
#define RMS_CONST __attribute__((address_space(4)))
#else
#define RMS_GLOBAL
#define RMS_CONST
#endif

template <class T>
__device__ __forceinline__ const RMS_GLOBAL T* as_global(const T* p) {
    return (const RMS_GLOBAL T*)p;
}

template <class T>
__device__ __forceinline__ RMS_GLOBAL T* as_global_mut(T* p) {
    return (RMS_GLOBAL T*)p;
}

template <class T>
const __device__ __forceinline__ RMS_CONST T* uniform_const(const T* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    const auto u = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p));
    const auto lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u)));
    const auto hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u >> 32u)));
    const auto* up =
        reinterpret_cast<const T*>(static_cast<std::uintptr_t>((static_cast<std::uint64_t>(hi) << 32u) | lo));
    return (const RMS_CONST T*)up;
#else
    return (const RMS_CONST T*)p;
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

template <class VecT, bool Nt>
__device__ __forceinline__ VecT load_global_vec(const RMS_GLOBAL VecT* ptr, std::size_t idx) {
    if constexpr (Nt) {
        return __builtin_nontemporal_load(ptr + idx);
    } else {
        return ptr[idx];
    }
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

template <bool IsBf16, std::uint32_t ChunkElems>
struct PackedChunk;

template <>
struct PackedChunk<true, 4u> {
    u32x2 v;
};

template <>
struct PackedChunk<false, 4u> {
    u32x4 v;
};

template <>
struct PackedChunk<true, 8u> {
    u32x4 v;
};

template <>
struct PackedChunk<false, 8u> {
    u32x4 v0;
    u32x4 v1;
};

template <bool XIsBf16, std::uint32_t ChunkElems, bool NtX>
__device__ __forceinline__ PackedChunk<XIsBf16, ChunkElems> load_x_chunk(
    const void* x, std::size_t row_elem_offset, std::size_t vec_idx) {
    if constexpr (ChunkElems == 4u && XIsBf16) {
        const auto* row =
            as_global(reinterpret_cast<const u32x2*>(reinterpret_cast<const std::uint16_t*>(x) + row_elem_offset));
        return {load_global_vec<u32x2, NtX>(row, vec_idx)};
    } else if constexpr (ChunkElems == 4u && !XIsBf16) {
        const auto* row =
            as_global(reinterpret_cast<const u32x4*>(reinterpret_cast<const float*>(x) + row_elem_offset));
        return {load_global_vec<u32x4, NtX>(row, vec_idx)};
    } else if constexpr (ChunkElems == 8u && XIsBf16) {
        const auto* row =
            as_global(reinterpret_cast<const u32x4*>(reinterpret_cast<const std::uint16_t*>(x) + row_elem_offset));
        return {load_global_vec<u32x4, NtX>(row, vec_idx)};
    } else {
        const auto* row =
            as_global(reinterpret_cast<const u32x4*>(reinterpret_cast<const float*>(x) + row_elem_offset));
        return {
            load_global_vec<u32x4, NtX>(row, vec_idx * 2u + 0u),
            load_global_vec<u32x4, NtX>(row, vec_idx * 2u + 1u),
        };
    }
}

template <bool IsBf16, std::uint32_t ChunkElems>
__device__ __forceinline__ void unpack_chunk(const PackedChunk<IsBf16, ChunkElems>& p, float (&vals)[ChunkElems]) {
    if constexpr (ChunkElems == 4u && IsBf16) {
        vals[0] = bf16w_lo(p.v[0]);
        vals[1] = bf16w_hi(p.v[0]);
        vals[2] = bf16w_lo(p.v[1]);
        vals[3] = bf16w_hi(p.v[1]);
    } else if constexpr (ChunkElems == 4u && !IsBf16) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            vals[k] = __uint_as_float(p.v[k]);
        }
    } else if constexpr (ChunkElems == 8u && IsBf16) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            vals[2 * k + 0] = bf16w_lo(p.v[k]);
            vals[2 * k + 1] = bf16w_hi(p.v[k]);
        }
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            vals[k] = __uint_as_float(p.v0[k]);
            vals[k + 4] = __uint_as_float(p.v1[k]);
        }
    }
}

template <bool WtIsBf16, std::uint32_t ChunkElems>
__device__ __forceinline__ void load_w_chunk(const void* weight, std::size_t vec_idx, float (&wf)[ChunkElems]) {
    PackedChunk<WtIsBf16, ChunkElems> p;
    if constexpr (ChunkElems == 4u && WtIsBf16) {
        p = {uniform_const(reinterpret_cast<const u32x2*>(weight))[vec_idx]};
    } else if constexpr (ChunkElems == 4u && !WtIsBf16) {
        p = {uniform_const(reinterpret_cast<const u32x4*>(weight))[vec_idx]};
    } else if constexpr (ChunkElems == 8u && WtIsBf16) {
        p = {uniform_const(reinterpret_cast<const u32x4*>(weight))[vec_idx]};
    } else {
        const auto* w_ptr = uniform_const(reinterpret_cast<const u32x4*>(weight));
        p = {w_ptr[vec_idx * 2u + 0u], w_ptr[vec_idx * 2u + 1u]};
    }
    unpack_chunk<WtIsBf16, ChunkElems>(p, wf);
}

template <bool OutIsBf16, std::uint32_t ChunkElems>
__device__ __forceinline__ void store_out_chunk(
    void* out, std::size_t row_elem_offset, std::size_t vec_idx, const float (&y)[ChunkElems]) {
    if constexpr (ChunkElems == 4u && OutIsBf16) {
        u32x2 ov;
        ov[0] = bf16_pack_pair(y[0], y[1]);
        ov[1] = bf16_pack_pair(y[2], y[3]);
        as_global_mut(reinterpret_cast<u32x2*>(reinterpret_cast<std::uint16_t*>(out) + row_elem_offset))[vec_idx] = ov;
    } else if constexpr (ChunkElems == 4u && !OutIsBf16) {
        u32x4 ov;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            ov[k] = __float_as_uint(y[k]);
        }
        as_global_mut(reinterpret_cast<u32x4*>(reinterpret_cast<float*>(out) + row_elem_offset))[vec_idx] = ov;
    } else if constexpr (ChunkElems == 8u && OutIsBf16) {
        u32x4 ov;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            ov[k] = bf16_pack_pair(y[2 * k + 0], y[2 * k + 1]);
        }
        as_global_mut(reinterpret_cast<u32x4*>(reinterpret_cast<std::uint16_t*>(out) + row_elem_offset))[vec_idx] = ov;
    } else {
        u32x4 ov0;
        u32x4 ov1;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            ov0[k] = __float_as_uint(y[k]);
            ov1[k] = __float_as_uint(y[k + 4]);
        }
        auto* o_row = as_global_mut(reinterpret_cast<u32x4*>(reinterpret_cast<float*>(out) + row_elem_offset));
        o_row[vec_idx * 2u + 0u] = ov0;
        o_row[vec_idx * 2u + 1u] = ov1;
    }
}

template <
    bool XIsBf16,
    bool WtIsBf16,
    bool OutIsBf16,
    std::uint32_t BlockSize,
    std::uint32_t Chunks,
    std::uint32_t ChunkElems,
    bool NtX>
__global__ __launch_bounds__(BlockSize)
    R4D_WAVES(4) void rmsnorm_fast_kernel(const void* x, const void* weight, void* out, std::size_t rows, float eps) {
    static_assert(BlockSize % 32u == 0u);
    static_assert(ChunkElems == 4u || ChunkElems == 8u);
    constexpr std::uint32_t kWaves = BlockSize / 32u;
    constexpr std::size_t kWidth =
        static_cast<std::size_t>(BlockSize) * static_cast<std::size_t>(Chunks) * static_cast<std::size_t>(ChunkElems);

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wave = tid >> 5u;

    __shared__ float smem[kWaves];

    for (std::size_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const std::size_t row_off = r * kWidth;
        PackedChunk<XIsBf16, ChunkElems> x_cache[Chunks];
        float ss = 0.0f;

#pragma unroll
        for (std::uint32_t c = 0u; c < Chunks; ++c) {
            const std::size_t vec_idx = static_cast<std::size_t>(c) * BlockSize + tid;
            x_cache[c] = load_x_chunk<XIsBf16, ChunkElems, NtX>(x, row_off, vec_idx);
            float xf[ChunkElems];
            unpack_chunk<XIsBf16, ChunkElems>(x_cache[c], xf);
#pragma unroll
            for (std::uint32_t k = 0u; k < ChunkElems; ++k) {
                ss = fmaf(xf[k], xf[k], ss);
            }
        }

        const float total_ss = block_sum<kWaves>(ss, smem, lane, wave);
        const float inv = rsqrtf(total_ss / static_cast<float>(kWidth) + eps);

#pragma unroll
        for (std::uint32_t c = 0u; c < Chunks; ++c) {
            const std::size_t vec_idx = static_cast<std::size_t>(c) * BlockSize + tid;
            float xf[ChunkElems];
            float wf[ChunkElems];
            float y[ChunkElems];
            unpack_chunk<XIsBf16, ChunkElems>(x_cache[c], xf);
            load_w_chunk<WtIsBf16, ChunkElems>(weight, vec_idx, wf);
#pragma unroll
            for (std::uint32_t k = 0u; k < ChunkElems; ++k) {
                y[k] = wf[k] * (xf[k] * inv);
            }
            store_out_chunk<OutIsBf16, ChunkElems>(out, row_off, vec_idx, y);
        }

        if constexpr (kWaves > 1u) {
            if (r + gridDim.x < rows) {
                lds_barrier();
            }
        }
    }
}

template <bool XIsBf16, bool WtIsBf16, bool OutIsBf16, bool NtX>
__global__ __launch_bounds__(kRmsNormGeneralBlockSize) R4D_WAVES(4) void rmsnorm_general_kernel(
    const void* x, const void* weight, void* out, std::size_t rows, std::size_t width, float eps) {
    constexpr std::uint32_t kWaves = kRmsNormGeneralBlockSize / 32u;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wave = tid >> 5u;

    __shared__ float smem[kWaves];

    for (std::size_t r = blockIdx.x; r < rows; r += gridDim.x) {
        float ss = 0.0f;
        if constexpr (XIsBf16) {
            const auto* x_row = as_global(reinterpret_cast<const std::uint16_t*>(x) + r * width);
            for (std::size_t i = tid; i < width; i += kRmsNormGeneralBlockSize) {
                const float v = bf16_u16_to_f32(x_row[i]);
                ss = fmaf(v, v, ss);
            }
        } else {
            const auto* x_row = as_global(reinterpret_cast<const float*>(x) + r * width);
            for (std::size_t i = tid; i < width; i += kRmsNormGeneralBlockSize) {
                const float v = x_row[i];
                ss = fmaf(v, v, ss);
            }
        }

        const float total_ss = block_sum<kWaves>(ss, smem, lane, wave);
        const float inv = rsqrtf(total_ss / static_cast<float>(width) + eps);

        for (std::size_t i = tid; i < width; i += kRmsNormGeneralBlockSize) {
            float xf = 0.0f;
            if constexpr (XIsBf16) {
                const auto* x_row = as_global(reinterpret_cast<const std::uint16_t*>(x) + r * width);
                std::uint16_t raw = 0u;
                if constexpr (NtX) {
                    raw = __builtin_nontemporal_load(x_row + i);
                } else {
                    raw = x_row[i];
                }
                xf = bf16_u16_to_f32(raw);
            } else {
                const auto* x_row = as_global(reinterpret_cast<const float*>(x) + r * width);
                if constexpr (NtX) {
                    xf = __builtin_nontemporal_load(x_row + i);
                } else {
                    xf = x_row[i];
                }
            }

            float wf = 0.0f;
            if constexpr (WtIsBf16) {
                const auto* w_ptr = uniform_const(reinterpret_cast<const std::uint16_t*>(weight));
                wf = bf16_u16_to_f32(w_ptr[i]);
            } else {
                const auto* w_ptr = uniform_const(reinterpret_cast<const float*>(weight));
                wf = w_ptr[i];
            }

            const float y = wf * (xf * inv);
            if constexpr (OutIsBf16) {
                as_global_mut(reinterpret_cast<std::uint16_t*>(out) + r * width)[i] = f32_to_bf16_rne(y);
            } else {
                as_global_mut(reinterpret_cast<float*>(out) + r * width)[i] = y;
            }
        }

        if (r + gridDim.x < rows) {
            lds_barrier();
        }
    }
}

template <bool XIsBf16, bool WtIsBf16, bool OutIsBf16, bool NtX>
void dispatch_rmsnorm_typed(
    const void* x,
    const void* weight,
    void* out,
    std::size_t rows,
    std::size_t width,
    float eps,
    RmsNormLaunchConfig config,
    hipStream_t stream) {
    switch (config.kind) {
        case RmsNormKernelKind::Fast128:
            rmsnorm_fast_kernel<XIsBf16, WtIsBf16, OutIsBf16, 32u, 1u, 4u, NtX>
                <<<dim3(config.grid_x), dim3(32u), 0u, stream>>>(x, weight, out, rows, eps);
            return;
        case RmsNormKernelKind::Fast512:
            rmsnorm_fast_kernel<XIsBf16, WtIsBf16, OutIsBf16, 64u, 1u, 8u, NtX>
                <<<dim3(config.grid_x), dim3(64u), 0u, stream>>>(x, weight, out, rows, eps);
            return;
        case RmsNormKernelKind::Fast1280:
            rmsnorm_fast_kernel<XIsBf16, WtIsBf16, OutIsBf16, 160u, 1u, 8u, NtX>
                <<<dim3(config.grid_x), dim3(160u), 0u, stream>>>(x, weight, out, rows, eps);
            return;
        case RmsNormKernelKind::Fast5120:
            rmsnorm_fast_kernel<XIsBf16, WtIsBf16, OutIsBf16, 320u, 2u, 8u, NtX>
                <<<dim3(config.grid_x), dim3(320u), 0u, stream>>>(x, weight, out, rows, eps);
            return;
        case RmsNormKernelKind::General:
            rmsnorm_general_kernel<XIsBf16, WtIsBf16, OutIsBf16, NtX>
                <<<dim3(config.grid_x), dim3(kRmsNormGeneralBlockSize), 0u, stream>>>(x, weight, out, rows, width, eps);
            return;
        case RmsNormKernelKind::None: return;
    }
    throw std::invalid_argument("launch_rmsnorm_kernel: invalid kernel kind");
}

template <bool XIsBf16, bool WtIsBf16, bool OutIsBf16>
void dispatch_rmsnorm_nt(
    const void* x,
    const void* weight,
    void* out,
    std::size_t rows,
    std::size_t width,
    float eps,
    RmsNormLaunchConfig config,
    hipStream_t stream) {
    if (config.use_nontemporal_x) {
        dispatch_rmsnorm_typed<XIsBf16, WtIsBf16, OutIsBf16, true>(x, weight, out, rows, width, eps, config, stream);
    } else {
        dispatch_rmsnorm_typed<XIsBf16, WtIsBf16, OutIsBf16, false>(x, weight, out, rows, width, eps, config, stream);
    }
}

}  // namespace

void launch_rmsnorm_kernel(
    const void* x,
    DataType x_dtype,
    const void* weight,
    DataType weight_dtype,
    void* out,
    DataType out_dtype,
    std::size_t rows,
    std::size_t width,
    float eps,
    RmsNormLaunchConfig config,
    hipStream_t stream) {
    if (rows == 0u || width == 0u || config.grid_x == 0u || config.block_x == 0u ||
        config.kind == RmsNormKernelKind::None) {
        return;
    }

    const auto is_supported = [](DataType dt) noexcept { return dt == DataType::F32 || dt == DataType::BF16; };
    if (!is_supported(x_dtype) || !is_supported(weight_dtype) || !is_supported(out_dtype)) {
        throw std::invalid_argument("launch_rmsnorm_kernel: unsupported dtype combination");
    }

    const int dtype_key = ((x_dtype == DataType::BF16) ? 4 : 0) | ((weight_dtype == DataType::BF16) ? 2 : 0) |
                          ((out_dtype == DataType::BF16) ? 1 : 0);

    switch (dtype_key) {
        case 0: dispatch_rmsnorm_nt<false, false, false>(x, weight, out, rows, width, eps, config, stream); break;
        case 1: dispatch_rmsnorm_nt<false, false, true>(x, weight, out, rows, width, eps, config, stream); break;
        case 2: dispatch_rmsnorm_nt<false, true, false>(x, weight, out, rows, width, eps, config, stream); break;
        case 3: dispatch_rmsnorm_nt<false, true, true>(x, weight, out, rows, width, eps, config, stream); break;
        case 4: dispatch_rmsnorm_nt<true, false, false>(x, weight, out, rows, width, eps, config, stream); break;
        case 5: dispatch_rmsnorm_nt<true, false, true>(x, weight, out, rows, width, eps, config, stream); break;
        case 6: dispatch_rmsnorm_nt<true, true, false>(x, weight, out, rows, width, eps, config, stream); break;
        case 7: dispatch_rmsnorm_nt<true, true, true>(x, weight, out, rows, width, eps, config, stream); break;
    }
    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace amiom::ops::detail
