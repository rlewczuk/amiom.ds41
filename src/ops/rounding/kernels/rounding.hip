// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "amiom/error.hpp"
#include "ops/rounding/rounding_detail.hpp"

namespace amiom::ops::detail {

namespace {

// Local gfx1201 (RDNA4) Wave32 helpers (zero sibling op header dependencies).
#define AMIOM_R4D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
using GlobalU16Ptr = const std::uint16_t __attribute__((address_space(1)))*;

__device__ __forceinline__ std::uint32_t ldg_u16(const std::uint16_t* p) { return *(GlobalU16Ptr)p; }

__device__ __forceinline__ float bf16_u32_to_f32(std::uint32_t h) { return __uint_as_float(h << 16); }

__device__ __forceinline__ std::uint32_t bf16_hi_rne(float f) {
    const std::uint32_t u = __float_as_uint(f);
    return u + 0x7FFFu + ((u >> 16) & 1u);
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_rne(float f) {
    return static_cast<std::uint16_t>(bf16_hi_rne(f) >> 16);
}

__device__ __forceinline__ std::uint32_t bf16_pack_hi(std::uint32_t lo, std::uint32_t hi) {
    return __builtin_amdgcn_perm(hi, lo, 0x07060302u);
}

template <int N>
__device__ __forceinline__ std::uint32_t xor_lane_u32(std::uint32_t v) {
    static_assert(N >= 1 && N <= 16 && (N & (N - 1)) == 0, "N must be a power of two in [1, 16]");
    if constexpr (N < 16) {
        return static_cast<std::uint32_t>(
            __builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x160 | N, 0xF, 0xF, true));
    } else {
        return static_cast<std::uint32_t>(__builtin_amdgcn_permlanex16(
            static_cast<int>(v), static_cast<int>(v), 0x76543210u, 0xFEDCBA98u, true, false));
    }
}

template <int N>
__device__ __forceinline__ float xor_lane_f32(float v) {
    return __uint_as_float(xor_lane_u32<N>(__float_as_uint(v)));
}

template <int W>
__device__ __forceinline__ float wave_group_max(float v) {
    static_assert(W == 16 || W == 32, "W must be 16 or 32");
    if constexpr (W >= 32) {
        v = fmaxf(v, xor_lane_f32<16>(v));
    }
    v = fmaxf(v, xor_lane_f32<8>(v));
    v = fmaxf(v, xor_lane_f32<4>(v));
    v = fmaxf(v, xor_lane_f32<2>(v));
    v = fmaxf(v, xor_lane_f32<1>(v));
    return v;
}

// Bit-exact IEEE F32 quantization math matching src/ttiom.ds41/python/src/ttiom/ref/rounding.py.
__device__ __forceinline__ void pow2_ceil_ue8m0(float p, std::uint8_t& scale_byte, float& scale_f32) {
    const std::uint32_t u = __float_as_uint(p);
    const std::uint32_t biased_k = ((u >> 23) & 0xFFu) + (((u & 0x007FFFFFu) != 0u) ? 1u : 0u);
    scale_byte = static_cast<std::uint8_t>(biased_k);
    scale_f32 = __uint_as_float(biased_k << 23);
}

__device__ __forceinline__ std::uint8_t f32_to_e4m3_rne_satfinite(float q) {
    const std::uint32_t u = __float_as_uint(q);
    const std::uint8_t sign = static_cast<std::uint8_t>((u >> 24) & 0x80u);
    const std::uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x43E00000u) {
        return static_cast<std::uint8_t>(sign | 0x7Eu);
    }
    const std::uint32_t f32_exp = abs_u >> 23;
    if (f32_exp >= 121u) {
        const std::uint32_t f32_mant = abs_u & 0x007FFFFFu;
        const std::uint32_t m = f32_mant >> 20;
        const std::uint32_t rem = f32_mant & 0x000FFFFFu;
        std::uint32_t code = ((f32_exp - 120u) << 3) | m;
        if (rem > 0x00080000u || (rem == 0x00080000u && ((m & 1u) != 0u))) {
            ++code;
        }
        return static_cast<std::uint8_t>(sign | code);
    }
    if (f32_exp < 117u) {
        return sign;
    }
    const std::uint32_t sig = 0x00800000u | (abs_u & 0x007FFFFFu);
    const std::uint32_t shift = 141u - f32_exp;
    std::uint32_t q_sub = sig >> shift;
    const std::uint32_t half = 1u << (shift - 1u);
    const std::uint32_t rem = sig & ((1u << shift) - 1u);
    if (rem > half || (rem == half && ((q_sub & 1u) != 0u))) {
        ++q_sub;
    }
    return static_cast<std::uint8_t>(sign | q_sub);
}

__device__ __forceinline__ float e4m3_to_f32(std::uint8_t code) {
    const std::uint32_t sign = static_cast<std::uint32_t>(code & 0x80u) << 24;
    const std::uint32_t exp = (code >> 3) & 0x0Fu;
    const std::uint32_t mant = code & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) {
            return __uint_as_float(sign);
        }
        const float mag = static_cast<float>(mant) * 0x1p-9f;
        return __uint_as_float(sign | __float_as_uint(mag));
    }
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ std::uint8_t f32_to_e2m1_rne(float q) {
    const std::uint32_t u = __float_as_uint(q);
    const std::uint8_t sign = static_cast<std::uint8_t>((u >> 28) & 0x8u);
    const float a = fabsf(q);
    std::uint8_t mag = 0u;
    mag += static_cast<std::uint8_t>(a > 0.25f);
    mag += static_cast<std::uint8_t>(a >= 0.75f);
    mag += static_cast<std::uint8_t>(a > 1.25f);
    mag += static_cast<std::uint8_t>(a >= 1.75f);
    mag += static_cast<std::uint8_t>(a > 2.5f);
    mag += static_cast<std::uint8_t>(a >= 3.5f);
    mag += static_cast<std::uint8_t>(a > 5.0f);
    return static_cast<std::uint8_t>(sign | mag);
}

__device__ __forceinline__ float e2m1_to_f32(std::uint8_t code) {
    const std::uint32_t sign = static_cast<std::uint32_t>(code & 0x8u) << 28;
    const std::uint32_t m = code & 0x7u;
    const std::uint32_t mag_bits =
        (m == 0u) ? 0u : ((m == 1u) ? 0x3F000000u : (((126u + (m >> 1)) << 23) | ((m & 1u) << 22)));
    return __uint_as_float(sign | mag_bits);
}

template <RoundingMode Mode>
__device__ __forceinline__ void compute_block_scale(float block_amax, std::uint8_t& scale_byte, float& scale_f32) {
    if constexpr (Mode == RoundingMode::Fp8E8m0) {
        constexpr float kInv448 = static_cast<float>(1.0 / 448.0);
        pow2_ceil_ue8m0(fmaxf(block_amax, 1e-4f) * kInv448, scale_byte, scale_f32);
    } else if constexpr (Mode == RoundingMode::Fp4E8m0) {
        constexpr float kInv6 = static_cast<float>(1.0 / 6.0);
        pow2_ceil_ue8m0(fmaxf(block_amax, 6.0f * 0x1p-126f) * kInv6, scale_byte, scale_f32);
    } else {
        const float floored = fmaxf(block_amax, 6.0f * 0x1p-9f);
        scale_byte = f32_to_e4m3_rne_satfinite(__fdiv_rn(floored, 6.0f));
        scale_f32 = e4m3_to_f32(scale_byte);
    }
}

template <RoundingMode Mode>
__device__ __forceinline__ std::uint8_t quantize_elem(float val, std::uint8_t scale_byte, float scale_f32) {
    if constexpr (Mode == RoundingMode::Fp8E8m0) {
        const float inv_s = __uint_as_float((254u - static_cast<std::uint32_t>(scale_byte)) << 23);
        return f32_to_e4m3_rne_satfinite(val * inv_s);
    } else if constexpr (Mode == RoundingMode::Fp4E8m0) {
        const float inv_s = __uint_as_float((254u - static_cast<std::uint32_t>(scale_byte)) << 23);
        return f32_to_e2m1_rne(val * inv_s);
    } else {
        return f32_to_e2m1_rne(__fdiv_rn(val, scale_f32));
    }
}

template <RoundingMode Mode>
__device__ __forceinline__ float dequantize_elem(std::uint8_t code, float scale_f32) {
    if constexpr (Mode == RoundingMode::Fp8E8m0) {
        return e4m3_to_f32(code) * scale_f32;
    } else {
        return e2m1_to_f32(code) * scale_f32;
    }
}

template <RoundingMode Mode, int kBlock>
__global__ __launch_bounds__(kRoundingBlockThreads) AMIOM_R4D_WAVES(8) void round_activations_dpp_kernel(
    const std::uint16_t* x, std::uint16_t* out, std::size_t total_blocks, bool out_aligned4) {
    constexpr std::size_t kBlocksPerCta = kRoundingBlockThreads / kBlock;
    const std::uint32_t local_blk = threadIdx.x / kBlock;
    const std::uint32_t lane = threadIdx.x % kBlock;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * kBlocksPerCta;

    for (std::size_t cta_blk = static_cast<std::size_t>(blockIdx.x) * kBlocksPerCta; cta_blk < total_blocks;
         cta_blk += stride) {
        const std::size_t blk = cta_blk + local_blk;
        const bool active = blk < total_blocks;
        const std::size_t elem_idx = blk * kBlock + lane;

        const float val = active ? bf16_u32_to_f32(ldg_u16(x + elem_idx)) : 0.0f;
        const float amax = wave_group_max<kBlock>(fabsf(val));

        std::uint8_t scale_byte = 0u;
        float scale_f32 = 1.0f;
        compute_block_scale<Mode>(amax, scale_byte, scale_f32);

        const std::uint8_t code = quantize_elem<Mode>(val, scale_byte, scale_f32);
        const std::uint32_t y_hi = bf16_hi_rne(dequantize_elem<Mode>(code, scale_f32));
        const std::uint32_t partner_hi = xor_lane_u32<1>(y_hi);

        if (active) {
            if (out_aligned4) {
                if ((lane & 1u) == 0u) {
                    *reinterpret_cast<std::uint32_t*>(out + elem_idx) = bf16_pack_hi(y_hi, partner_hi);
                }
            } else {
                out[elem_idx] = static_cast<std::uint16_t>(y_hi >> 16);
            }
        }
    }
}

template <RoundingMode Mode>
__global__ __launch_bounds__(kRoundingBlockThreads) AMIOM_R4D_WAVES(8) void round_activations_fallback_kernel(
    const std::uint16_t* x, std::uint16_t* out, std::size_t total_blocks, std::size_t block_size) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t blk = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         blk < total_blocks;
         blk += stride) {
        const std::size_t base = blk * block_size;
        float amax = 0.0f;
        for (std::size_t i = 0; i < block_size; ++i) {
            amax = fmaxf(amax, fabsf(bf16_u32_to_f32(ldg_u16(x + base + i))));
        }

        std::uint8_t scale_byte = 0u;
        float scale_f32 = 1.0f;
        compute_block_scale<Mode>(amax, scale_byte, scale_f32);

        for (std::size_t i = 0; i < block_size; ++i) {
            const float val = bf16_u32_to_f32(ldg_u16(x + base + i));
            const std::uint8_t code = quantize_elem<Mode>(val, scale_byte, scale_f32);
            out[base + i] = f32_to_bf16_rne(dequantize_elem<Mode>(code, scale_f32));
        }
    }
}

template <RoundingMode Mode, int kBlock>
__global__ __launch_bounds__(kRoundingBlockThreads) AMIOM_R4D_WAVES(8) void quantize_activations_dpp_kernel(
    const std::uint16_t* x,
    std::uint8_t* codes_out,
    std::uint8_t* scales_out,
    std::size_t total_blocks,
    bool codes_aligned4) {
    constexpr std::size_t kBlocksPerCta = kRoundingBlockThreads / kBlock;
    const std::uint32_t local_blk = threadIdx.x / kBlock;
    const std::uint32_t lane = threadIdx.x % kBlock;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * kBlocksPerCta;

    for (std::size_t cta_blk = static_cast<std::size_t>(blockIdx.x) * kBlocksPerCta; cta_blk < total_blocks;
         cta_blk += stride) {
        const std::size_t blk = cta_blk + local_blk;
        const bool active = blk < total_blocks;
        const std::size_t elem_idx = blk * kBlock + lane;

        const float val = active ? bf16_u32_to_f32(ldg_u16(x + elem_idx)) : 0.0f;
        const float amax = wave_group_max<kBlock>(fabsf(val));

        std::uint8_t scale_byte = 0u;
        float scale_f32 = 1.0f;
        compute_block_scale<Mode>(amax, scale_byte, scale_f32);

        const std::uint32_t code = quantize_elem<Mode>(val, scale_byte, scale_f32);

        if constexpr (Mode == RoundingMode::Fp8E8m0) {
            const std::uint32_t c01 = code | (xor_lane_u32<1>(code) << 8);
            const std::uint32_t c0123 = c01 | (xor_lane_u32<2>(c01) << 16);
            if (active) {
                if (codes_aligned4) {
                    if ((lane & 3u) == 0u) {
                        *reinterpret_cast<std::uint32_t*>(codes_out + elem_idx) = c0123;
                    }
                } else {
                    codes_out[elem_idx] = static_cast<std::uint8_t>(code);
                }
                if (lane == 0u) {
                    scales_out[blk] = scale_byte;
                }
            }
        } else {
            const std::uint32_t nib = code & 0x0Fu;
            const std::uint32_t byte0 = nib | (xor_lane_u32<1>(nib) << 4);
            const std::uint32_t u16_0 = byte0 | (xor_lane_u32<2>(byte0) << 8);
            const std::uint32_t u32_0 = u16_0 | (xor_lane_u32<4>(u16_0) << 16);
            if (active) {
                const std::size_t code_base = blk * (kBlock / 2u);
                if (codes_aligned4) {
                    if ((lane & 7u) == 0u) {
                        *reinterpret_cast<std::uint32_t*>(codes_out + code_base + (lane >> 1)) = u32_0;
                    }
                } else if ((lane & 1u) == 0u) {
                    codes_out[code_base + (lane >> 1)] = static_cast<std::uint8_t>(byte0);
                }
                if (lane == 0u) {
                    scales_out[blk] = scale_byte;
                }
            }
        }
    }
}

template <RoundingMode Mode>
__global__ __launch_bounds__(kRoundingBlockThreads) AMIOM_R4D_WAVES(8) void quantize_activations_fallback_kernel(
    const std::uint16_t* x,
    std::uint8_t* codes_out,
    std::uint8_t* scales_out,
    std::size_t total_blocks,
    std::size_t block_size) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t blk = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         blk < total_blocks;
         blk += stride) {
        const std::size_t base = blk * block_size;
        float amax = 0.0f;
        for (std::size_t i = 0; i < block_size; ++i) {
            amax = fmaxf(amax, fabsf(bf16_u32_to_f32(ldg_u16(x + base + i))));
        }

        std::uint8_t scale_byte = 0u;
        float scale_f32 = 1.0f;
        compute_block_scale<Mode>(amax, scale_byte, scale_f32);
        scales_out[blk] = scale_byte;

        if constexpr (Mode == RoundingMode::Fp8E8m0) {
            for (std::size_t i = 0; i < block_size; ++i) {
                const float val = bf16_u32_to_f32(ldg_u16(x + base + i));
                codes_out[base + i] = quantize_elem<Mode>(val, scale_byte, scale_f32);
            }
        } else {
            const std::size_t code_base = blk * (block_size / 2u);
            for (std::size_t i = 0; i < block_size; i += 2u) {
                const std::uint8_t c0 =
                    quantize_elem<Mode>(bf16_u32_to_f32(ldg_u16(x + base + i)), scale_byte, scale_f32);
                const std::uint8_t c1 =
                    quantize_elem<Mode>(bf16_u32_to_f32(ldg_u16(x + base + i + 1u)), scale_byte, scale_f32);
                codes_out[code_base + (i >> 1)] = static_cast<std::uint8_t>((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4));
            }
        }
    }
}

template <RoundingMode Mode, int kBlock, std::size_t kBlocksPerRow, std::size_t kRowBytes, std::size_t kCodeBytes>
__global__ __launch_bounds__(kRoundingBlockThreads) AMIOM_R4D_WAVES(8) void pack_kv_rows_dpp_kernel(
    const std::uint16_t* x, std::uint8_t* out, std::size_t total_blocks) {
    constexpr std::size_t kBlocksPerCta = kRoundingBlockThreads / kBlock;
    const std::uint32_t local_blk = threadIdx.x / kBlock;
    const std::uint32_t lane = threadIdx.x % kBlock;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * kBlocksPerCta;

    for (std::size_t cta_blk = static_cast<std::size_t>(blockIdx.x) * kBlocksPerCta; cta_blk < total_blocks;
         cta_blk += stride) {
        const std::size_t blk = cta_blk + local_blk;
        const bool active = blk < total_blocks;
        const std::size_t elem_idx = blk * kBlock + lane;

        const float val = active ? bf16_u32_to_f32(ldg_u16(x + elem_idx)) : 0.0f;
        const float amax = wave_group_max<kBlock>(fabsf(val));

        std::uint8_t scale_byte = 0u;
        float scale_f32 = 1.0f;
        compute_block_scale<Mode>(amax, scale_byte, scale_f32);

        const std::uint32_t code = quantize_elem<Mode>(val, scale_byte, scale_f32);
        const std::size_t row = blk / kBlocksPerRow;
        const std::size_t blk_in_row = blk % kBlocksPerRow;

        if constexpr (Mode == RoundingMode::Fp8E8m0) {
            const std::uint32_t c01 = code | (xor_lane_u32<1>(code) << 8);
            const std::uint32_t c0123 = c01 | (xor_lane_u32<2>(c01) << 16);
            if (active) {
                std::uint8_t* row_dst = out + row * kRowBytes;
                if ((lane & 3u) == 0u) {
                    *reinterpret_cast<std::uint32_t*>(row_dst + blk_in_row * kBlock + lane) = c0123;
                }
                if (lane == 0u) {
                    row_dst[kCodeBytes + blk_in_row] = scale_byte;
                }
            }
        } else {
            const std::uint32_t nib = code & 0x0Fu;
            const std::uint32_t byte0 = nib | (xor_lane_u32<1>(nib) << 4);
            const std::uint32_t u16_0 = byte0 | (xor_lane_u32<2>(byte0) << 8);
            const std::uint32_t u32_0 = u16_0 | (xor_lane_u32<4>(u16_0) << 16);
            if (active) {
                std::uint8_t* row_dst = out + row * kRowBytes;
                if ((lane & 7u) == 0u) {
                    *reinterpret_cast<std::uint32_t*>(row_dst + blk_in_row * (kBlock / 2u) + (lane >> 1)) = u32_0;
                }
                if (lane == 0u) {
                    row_dst[kCodeBytes + blk_in_row] = scale_byte;
                }
            }
        }
    }
}

template <RoundingMode Mode>
void dispatch_round_mode(
    const std::uint16_t* x,
    std::uint16_t* out,
    std::size_t total_blocks,
    std::size_t block_size,
    RoundingLaunchConfig config,
    hipStream_t stream) {
    const dim3 grid(config.grid_x);
    const dim3 block(config.block_x);
    const bool out_aligned4 = (reinterpret_cast<std::uintptr_t>(out) & 3u) == 0u;
    if (config.use_fast_dpp && block_size == 32u) {
        round_activations_dpp_kernel<Mode, 32><<<grid, block, 0, stream>>>(x, out, total_blocks, out_aligned4);
    } else if (config.use_fast_dpp && block_size == 16u) {
        round_activations_dpp_kernel<Mode, 16><<<grid, block, 0, stream>>>(x, out, total_blocks, out_aligned4);
    } else {
        round_activations_fallback_kernel<Mode><<<grid, block, 0, stream>>>(x, out, total_blocks, block_size);
    }
}

template <RoundingMode Mode>
void dispatch_quantize_mode(
    const std::uint16_t* x,
    std::uint8_t* codes_out,
    std::uint8_t* scales_out,
    std::size_t total_blocks,
    std::size_t block_size,
    RoundingLaunchConfig config,
    hipStream_t stream) {
    const dim3 grid(config.grid_x);
    const dim3 block(config.block_x);
    const bool codes_aligned4 = (reinterpret_cast<std::uintptr_t>(codes_out) & 3u) == 0u;
    if (config.use_fast_dpp && block_size == 32u) {
        quantize_activations_dpp_kernel<Mode, 32>
            <<<grid, block, 0, stream>>>(x, codes_out, scales_out, total_blocks, codes_aligned4);
    } else if (config.use_fast_dpp && block_size == 16u) {
        quantize_activations_dpp_kernel<Mode, 16>
            <<<grid, block, 0, stream>>>(x, codes_out, scales_out, total_blocks, codes_aligned4);
    } else {
        quantize_activations_fallback_kernel<Mode>
            <<<grid, block, 0, stream>>>(x, codes_out, scales_out, total_blocks, block_size);
    }
}

template <CompactKvKind Kind>
void dispatch_pack_kv_kind(
    const std::uint16_t* x, std::uint8_t* out, std::size_t rows, RoundingLaunchConfig config, hipStream_t stream) {
    constexpr CompactKvLayout k = compact_kv_layout(Kind);
    constexpr std::size_t kBlocksPerRow = k.in_cols / k.block_size;
    static_assert(k.block_size == 16u || k.block_size == 32u);
    static_assert(k.in_cols % k.block_size == 0u);
    static_assert(k.scale_bytes == kBlocksPerRow);
    const dim3 grid(config.grid_x);
    const dim3 block(config.block_x);
    pack_kv_rows_dpp_kernel<k.mode, static_cast<int>(k.block_size), kBlocksPerRow, k.out_row_bytes, k.code_bytes>
        <<<grid, block, 0, stream>>>(x, out, rows * kBlocksPerRow);
}

}  // namespace

void launch_round_activations_kernel(
    const void* x,
    void* out,
    std::size_t total_blocks,
    std::size_t block_size,
    RoundingMode mode,
    RoundingLaunchConfig config,
    hipStream_t stream) {
    if (total_blocks == 0u || config.grid_x == 0u || config.block_x == 0u) {
        return;
    }

    const auto* x_ptr = static_cast<const std::uint16_t*>(x);
    auto* out_ptr = static_cast<std::uint16_t*>(out);
    switch (mode) {
        case RoundingMode::Fp8E8m0:
            dispatch_round_mode<RoundingMode::Fp8E8m0>(x_ptr, out_ptr, total_blocks, block_size, config, stream);
            break;
        case RoundingMode::Fp4E8m0:
            dispatch_round_mode<RoundingMode::Fp4E8m0>(x_ptr, out_ptr, total_blocks, block_size, config, stream);
            break;
        case RoundingMode::Fp4E4m3:
            dispatch_round_mode<RoundingMode::Fp4E4m3>(x_ptr, out_ptr, total_blocks, block_size, config, stream);
            break;
        default: throw std::invalid_argument("amiom::ops::round_activations: unknown RoundingMode");
    }

    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_quantize_activations_kernel(
    const void* x,
    void* codes_out,
    void* scales_out,
    std::size_t total_blocks,
    std::size_t block_size,
    RoundingMode mode,
    RoundingLaunchConfig config,
    hipStream_t stream) {
    if (total_blocks == 0u || config.grid_x == 0u || config.block_x == 0u) {
        return;
    }

    const auto* x_ptr = static_cast<const std::uint16_t*>(x);
    auto* codes_ptr = static_cast<std::uint8_t*>(codes_out);
    auto* scales_ptr = static_cast<std::uint8_t*>(scales_out);
    switch (mode) {
        case RoundingMode::Fp8E8m0:
            dispatch_quantize_mode<RoundingMode::Fp8E8m0>(
                x_ptr, codes_ptr, scales_ptr, total_blocks, block_size, config, stream);
            break;
        case RoundingMode::Fp4E8m0:
            dispatch_quantize_mode<RoundingMode::Fp4E8m0>(
                x_ptr, codes_ptr, scales_ptr, total_blocks, block_size, config, stream);
            break;
        case RoundingMode::Fp4E4m3:
            dispatch_quantize_mode<RoundingMode::Fp4E4m3>(
                x_ptr, codes_ptr, scales_ptr, total_blocks, block_size, config, stream);
            break;
        default: throw std::invalid_argument("amiom::ops::quantize_activations: unknown RoundingMode");
    }

    AMIOM_HIP_CHECK(hipGetLastError());
}

void launch_pack_kv_rows_kernel(
    const void* x, void* out, std::size_t rows, CompactKvKind kind, RoundingLaunchConfig config, hipStream_t stream) {
    if (rows == 0u || config.grid_x == 0u || config.block_x == 0u) {
        return;
    }

    const auto* x_ptr = static_cast<const std::uint16_t*>(x);
    auto* out_ptr = static_cast<std::uint8_t*>(out);

    switch (kind) {
        case CompactKvKind::SwaKvFp8:
            dispatch_pack_kv_kind<CompactKvKind::SwaKvFp8>(x_ptr, out_ptr, rows, config, stream);
            break;
        case CompactKvKind::IndexKFp4:
            dispatch_pack_kv_kind<CompactKvKind::IndexKFp4>(x_ptr, out_ptr, rows, config, stream);
            break;
        case CompactKvKind::CompressedKvFp4:
            dispatch_pack_kv_kind<CompactKvKind::CompressedKvFp4>(x_ptr, out_ptr, rows, config, stream);
            break;
        default: throw std::invalid_argument("amiom::ops::pack_kv_rows: unknown CompactKvKind");
    }

    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace amiom::ops::detail
