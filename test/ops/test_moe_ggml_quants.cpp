// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>
#include <cstdlib>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/graph.hpp"
#include "amiom/layout.hpp"
#include "amiom/loader/quant_format.hpp"
#include "amiom/ops/moe_ggml_quants.hpp"
#include "amiom/ops/moe_mxfp4.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/moe_ggml_quants/moe_ggml_quants_detail.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "host/ggml/ggml-common.h"

namespace {

using amiom::DataType;
using amiom::KernelBinding;
using amiom::QuantCapability;
using amiom::QuantFormatRegistry;
using amiom::ScopedGpuKernel;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::find_gpu_quant_kernel;
using amiom::ops::GpuQuantKernelOps;
using amiom::ops::kGpuQuantKernelAbiTag;
using amiom::ops::moe_ggml_workspace_bytes;
using amiom::ops::moe_mxfp4_workspace_bytes;
using amiom::ops::mxfp4_gemm_workspace_bytes;
using amiom::ops::mxfp4_grouped_gemm_workspace_bytes;
using amiom::ops::quant_gemm_workspace_bytes;
using amiom::ops::register_builtin_gpu_quant_kernels;
using amiom::ops::detail::builtin_mxfp4_gpu_quant_kernel_ops;
using amiom::ops::detail::compute_ggml_decode_launch_config;
using amiom::ops::detail::compute_ggml_wmma_launch_config;
using amiom::ops::detail::compute_moe_ggml_scratch_layout;
using amiom::ops::detail::kMoeGgmlDecodeThreads;
using amiom::ops::detail::kMoeGgmlWmmaBm;
using amiom::ops::detail::kMoeGgmlWmmaBn;
using amiom::ops::detail::kMoeGgmlWmmaThreads;
using amiom::ops::detail::MoeGgmlDispatchPlan;
using amiom::ops::detail::MoeGgmlGemmBackend;
using amiom::ops::detail::MoeGgmlLaunchConfig;
using amiom::ops::detail::MoeGgmlTensorMeta;
using amiom::ops::detail::resolve_gpu_quant_kernel;
using amiom::ops::detail::resolve_moe_ggml_dispatch;
using amiom::ops::detail::select_ggml_gemm_backend;
using amiom::ops::detail::validate_moe_ggml_inputs;
using amiom::ops::detail::validate_quant_gemm_inputs;

MoeGgmlTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer,
    std::size_t byte_offset = 0,
    std::size_t byte_size = 64,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    return MoeGgmlTensorMeta{
        .has_buffer = has_buffer,
        .buffer = buffer,
        .byte_offset = byte_offset,
        .byte_size = byte_size,
        .shape = &shape,
        .dtype = dtype,
        .layout = layout,
        .device = device,
    };
}

struct SplitMix64 {
    std::uint64_t state = 0x123456789ABCDEF0ULL;

    explicit SplitMix64(std::uint64_t seed) : state(seed) {}

    std::uint64_t next_u64() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    float uniform(float lo, float hi) {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + u * (hi - lo));
    }
};

std::uint16_t f32_to_bf16_rne(float f) {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    }
    const std::uint32_t rounded = u + 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(rounded >> 16);
}

double bf16_to_f64(std::uint16_t b) {
    return static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16));
}

// IEEE-754 binary16 -> fp64 scalar decoder.
double f16_to_f64(std::uint16_t h) {
    const std::uint32_t sign = (h >> 15) & 1u;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x3FFu;
    double val = 0.0;
    if (exp == 0u) {
        val = std::ldexp(static_cast<double>(mant), -24);
    } else if (exp == 31u) {
        val = (mant == 0u) ? std::numeric_limits<double>::infinity() : std::numeric_limits<double>::quiet_NaN();
    } else {
        val = std::ldexp(static_cast<double>(1024u + mant), static_cast<int>(exp) - 25);
    }
    return sign ? -val : val;
}

// IEEE-754 binary32 -> binary16 encoder (normal/zero range for test scales).
std::uint16_t f32_to_f16_rne(float f) {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
    const std::uint16_t sign = static_cast<std::uint16_t>((u >> 16) & 0x8000u);
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127;
    const std::uint32_t mant = u & 0x007FFFFFu;
    if (exp == 128) {
        return static_cast<std::uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    if (exp < -24) {
        return sign;
    }
    if (exp < -14) {
        const std::uint32_t full = 0x00800000u | mant;
        const int shift = -14 - exp + 13;
        return static_cast<std::uint16_t>(sign | (full >> shift));
    }
    const std::uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (rounded >= 0x00800000u) {
        return static_cast<std::uint16_t>(sign | static_cast<std::uint16_t>((exp + 16) << 10));
    }
    return static_cast<std::uint16_t>(sign | static_cast<std::uint16_t>((exp + 15) << 10) | (rounded >> 13));
}

// Independent scalar fp64 GGML block dequantizer covering all 9 built-in formats.
void dequantize_row_fp64(DataType dt, const std::uint8_t* src, std::size_t k, double* dst) {
    const std::size_t blk_elems = amiom::dtype_info(dt).block_elements;
    const std::size_t blk_bytes = amiom::dtype_info(dt).block_bytes;
    REQUIRE(k % blk_elems == 0u);
    const std::size_t nb = k / blk_elems;

    auto read_u16 = [](const std::uint8_t* p) -> std::uint16_t {
        std::uint16_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return v;
    };
    auto read_u32 = [](const std::uint8_t* p) -> std::uint32_t {
        std::uint32_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return v;
    };

    for (std::size_t b = 0u; b < nb; ++b) {
        const std::uint8_t* blk = src + b * blk_bytes;
        double* out = dst + b * blk_elems;

        switch (dt) {
            case DataType::MXFP4: {
                constexpr std::array<double, 16> kE2M1 = {
                    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0};
                const std::uint8_t e = blk[0];
                const double scale = (e == 0u) ? std::ldexp(1.0, -127) : std::ldexp(1.0, static_cast<int>(e) - 127);
                for (std::size_t j = 0u; j < 16u; ++j) {
                    const std::uint8_t q = blk[1u + j];
                    out[j] = scale * kE2M1[q & 0xFu];
                    out[j + 16u] = scale * kE2M1[q >> 4];
                }
                break;
            }
            case DataType::Q8_0: {
                const double d = f16_to_f64(read_u16(blk));
                for (std::size_t j = 0u; j < 32u; ++j) {
                    out[j] = d * static_cast<double>(static_cast<std::int8_t>(blk[2u + j]));
                }
                break;
            }
            case DataType::Q6_K: {
                const std::uint8_t* ql = blk;
                const std::uint8_t* qh = blk + 128u;
                const auto* sc = reinterpret_cast<const std::int8_t*>(blk + 192u);
                const double d = f16_to_f64(read_u16(blk + 208u));
                for (std::size_t half = 0u; half < 2u; ++half) {
                    const std::uint8_t* qlp = ql + half * 64u;
                    const std::uint8_t* qhp = qh + half * 32u;
                    const std::int8_t* scp = sc + half * 8u;
                    double* yp = out + half * 128u;
                    for (std::size_t l = 0u; l < 32u; ++l) {
                        const std::size_t is = l / 16u;
                        const int q1 = static_cast<int>((qlp[l] & 0xFu) | (((qhp[l] >> 0) & 3u) << 4)) - 32;
                        const int q2 = static_cast<int>((qlp[l + 32u] & 0xFu) | (((qhp[l] >> 2) & 3u) << 4)) - 32;
                        const int q3 = static_cast<int>((qlp[l] >> 4) | (((qhp[l] >> 4) & 3u) << 4)) - 32;
                        const int q4 = static_cast<int>((qlp[l + 32u] >> 4) | (((qhp[l] >> 6) & 3u) << 4)) - 32;
                        yp[l + 0u] = d * static_cast<double>(scp[is + 0u]) * static_cast<double>(q1);
                        yp[l + 32u] = d * static_cast<double>(scp[is + 2u]) * static_cast<double>(q2);
                        yp[l + 64u] = d * static_cast<double>(scp[is + 4u]) * static_cast<double>(q3);
                        yp[l + 96u] = d * static_cast<double>(scp[is + 6u]) * static_cast<double>(q4);
                    }
                }
                break;
            }
            case DataType::Q3_K: {
                const std::uint8_t* hmask = blk;
                const std::uint8_t* qs = blk + 32u;
                const std::uint32_t aux0 = read_u32(blk + 96u);
                const std::uint32_t aux1 = read_u32(blk + 100u);
                const std::uint32_t aux2 = read_u32(blk + 104u);
                const double d = f16_to_f64(read_u16(blk + 108u));

                const std::array<std::uint32_t, 4> u = {
                    (aux0 & 0x0F0F0F0Fu) | (((aux2 >> 0) & 0x03030303u) << 4),
                    (aux1 & 0x0F0F0F0Fu) | (((aux2 >> 2) & 0x03030303u) << 4),
                    ((aux0 >> 4) & 0x0F0F0F0Fu) | (((aux2 >> 4) & 0x03030303u) << 4),
                    ((aux1 >> 4) & 0x0F0F0F0Fu) | (((aux2 >> 6) & 0x03030303u) << 4),
                };
                std::array<int, 16> sc{};
                for (std::size_t g = 0u; g < 16u; ++g) {
                    sc[g] = static_cast<int>((u[g >> 2] >> (8u * (g & 3u))) & 0xFFu) - 32;
                }
                for (std::size_t half = 0u; half < 2u; ++half) {
                    const std::uint8_t* qsp = qs + half * 32u;
                    for (std::size_t m = 0u; m < 4u; ++m) {
                        const std::uint32_t shift = static_cast<std::uint32_t>(m * 2u);
                        const std::uint32_t hm_bit = 1u << (half * 4u + m);
                        for (std::size_t l = 0u; l < 32u; ++l) {
                            const int q = static_cast<int>((qsp[l] >> shift) & 3u) - ((hmask[l] & hm_bit) ? 0 : 4);
                            const std::size_t idx = half * 128u + m * 32u + l;
                            const std::size_t g = idx / 16u;
                            out[idx] = d * static_cast<double>(sc[g]) * static_cast<double>(q);
                        }
                    }
                }
                break;
            }
            case DataType::IQ2_XXS: {
                const double d = f16_to_f64(read_u16(blk));
                const std::uint8_t* qs = blk + 2u;
                for (std::size_t ib32 = 0u; ib32 < 8u; ++ib32) {
                    const std::uint32_t w0 = read_u32(qs + ib32 * 8u);
                    const std::uint32_t w1 = read_u32(qs + ib32 * 8u + 4u);
                    const double db = d * (0.5 + static_cast<double>(w1 >> 28)) * 0.25;
                    for (std::size_t l = 0u; l < 4u; ++l) {
                        const std::uint64_t grid = iq2xxs_grid[(w0 >> (8u * l)) & 0xFFu];
                        const std::uint8_t signs = ksigns_iq2xs[(w1 >> (7u * l)) & 127u];
                        for (std::size_t j = 0u; j < 8u; ++j) {
                            const double mag = static_cast<double>((grid >> (8u * j)) & 0xFFu);
                            out[ib32 * 32u + l * 8u + j] = db * ((signs & (1u << j)) ? -mag : mag);
                        }
                    }
                }
                break;
            }
            case DataType::IQ2_XS: {
                const double d = f16_to_f64(read_u16(blk));
                const std::uint8_t* qs = blk + 2u;
                const std::uint8_t* sc = blk + 66u;
                for (std::size_t ib32 = 0u; ib32 < 8u; ++ib32) {
                    const double db0 = d * (0.5 + static_cast<double>(sc[ib32] & 0xFu)) * 0.25;
                    const double db1 = d * (0.5 + static_cast<double>(sc[ib32] >> 4)) * 0.25;
                    for (std::size_t l = 0u; l < 4u; ++l) {
                        const std::uint16_t qv = read_u16(qs + (ib32 * 4u + l) * 2u);
                        const std::uint64_t grid = iq2xs_grid[qv & 511u];
                        const std::uint8_t signs = ksigns_iq2xs[qv >> 9];
                        const double db = (l < 2u) ? db0 : db1;
                        for (std::size_t j = 0u; j < 8u; ++j) {
                            const double mag = static_cast<double>((grid >> (8u * j)) & 0xFFu);
                            out[ib32 * 32u + l * 8u + j] = db * ((signs & (1u << j)) ? -mag : mag);
                        }
                    }
                }
                break;
            }
            case DataType::IQ2_S: {
                const double d = f16_to_f64(read_u16(blk));
                const std::uint8_t* qs = blk + 2u;
                const std::uint8_t* signs_ptr = blk + 34u;
                const std::uint8_t* qh = blk + 66u;
                const std::uint8_t* sc = blk + 74u;
                for (std::size_t ib32 = 0u; ib32 < 8u; ++ib32) {
                    const double db0 = d * (0.5 + static_cast<double>(sc[ib32] & 0xFu)) * 0.25;
                    const double db1 = d * (0.5 + static_cast<double>(sc[ib32] >> 4)) * 0.25;
                    for (std::size_t l = 0u; l < 4u; ++l) {
                        const std::uint32_t gidx = static_cast<std::uint32_t>(qs[ib32 * 4u + l]) |
                                                   (((static_cast<std::uint32_t>(qh[ib32]) >> (2u * l)) & 3u) << 8);
                        const std::uint64_t grid = iq2s_grid[gidx];
                        const std::uint8_t signs = signs_ptr[ib32 * 4u + l];
                        const double db = (l < 2u) ? db0 : db1;
                        for (std::size_t j = 0u; j < 8u; ++j) {
                            const double mag = static_cast<double>((grid >> (8u * j)) & 0xFFu);
                            out[ib32 * 32u + l * 8u + j] = db * ((signs & (1u << j)) ? -mag : mag);
                        }
                    }
                }
                break;
            }
            case DataType::IQ3_XXS: {
                const double d = f16_to_f64(read_u16(blk));
                const std::uint8_t* qs = blk + 2u;
                const std::uint8_t* gas = blk + 66u;
                for (std::size_t ib32 = 0u; ib32 < 8u; ++ib32) {
                    const std::uint32_t aux = read_u32(gas + ib32 * 4u);
                    const double db = d * (0.5 + static_cast<double>(aux >> 28)) * 0.5;
                    for (std::size_t l = 0u; l < 4u; ++l) {
                        const std::uint32_t g_lo = iq3xxs_grid[qs[ib32 * 8u + l * 2u + 0u]];
                        const std::uint32_t g_hi = iq3xxs_grid[qs[ib32 * 8u + l * 2u + 1u]];
                        const std::uint8_t signs = ksigns_iq2xs[(aux >> (7u * l)) & 127u];
                        for (std::size_t j = 0u; j < 4u; ++j) {
                            const double mag = static_cast<double>((g_lo >> (8u * j)) & 0xFFu);
                            out[ib32 * 32u + l * 8u + j] = db * ((signs & (1u << j)) ? -mag : mag);
                        }
                        for (std::size_t j = 0u; j < 4u; ++j) {
                            const double mag = static_cast<double>((g_hi >> (8u * j)) & 0xFFu);
                            out[ib32 * 32u + l * 8u + 4u + j] = db * ((signs & (1u << (4u + j))) ? -mag : mag);
                        }
                    }
                }
                break;
            }
            case DataType::IQ3_S: {
                const double d = f16_to_f64(read_u16(blk));
                const std::uint8_t* qs = blk + 2u;
                const std::uint8_t* qh = blk + 66u;
                const std::uint8_t* signs_ptr = blk + 74u;
                const std::uint8_t* sc = blk + 106u;
                for (std::size_t ib32 = 0u; ib32 < 8u; ++ib32) {
                    const std::uint32_t ls = (ib32 & 1u) ? (sc[ib32 >> 1] >> 4) : (sc[ib32 >> 1] & 0xFu);
                    const double db = d * static_cast<double>(1u + 2u * ls);
                    for (std::size_t l = 0u; l < 4u; ++l) {
                        const std::uint32_t i_lo =
                            static_cast<std::uint32_t>(qs[ib32 * 8u + l * 2u + 0u]) |
                            (((static_cast<std::uint32_t>(qh[ib32]) >> (2u * l + 0u)) & 1u) << 8);
                        const std::uint32_t i_hi =
                            static_cast<std::uint32_t>(qs[ib32 * 8u + l * 2u + 1u]) |
                            (((static_cast<std::uint32_t>(qh[ib32]) >> (2u * l + 1u)) & 1u) << 8);
                        const std::uint32_t g_lo = iq3s_grid[i_lo];
                        const std::uint32_t g_hi = iq3s_grid[i_hi];
                        const std::uint8_t signs = signs_ptr[ib32 * 4u + l];
                        for (std::size_t j = 0u; j < 4u; ++j) {
                            const double mag = static_cast<double>((g_lo >> (8u * j)) & 0xFFu);
                            out[ib32 * 32u + l * 8u + j] = db * ((signs & (1u << j)) ? -mag : mag);
                        }
                        for (std::size_t j = 0u; j < 4u; ++j) {
                            const double mag = static_cast<double>((g_hi >> (8u * j)) & 0xFFu);
                            out[ib32 * 32u + l * 8u + 4u + j] = db * ((signs & (1u << (4u + j))) ? -mag : mag);
                        }
                    }
                }
                break;
            }
            default: FAIL("Unsupported DataType in fp64 test dequantizer");
        }
    }
}

// Deterministic synthetic GGML block generator with realistic finite F16/UE8M0 scales.
std::vector<std::uint8_t> make_random_quant_bytes(DataType dt, std::size_t rows, std::size_t k, SplitMix64& rng) {
    const std::size_t blk_elems = amiom::dtype_info(dt).block_elements;
    const std::size_t blk_bytes = amiom::dtype_info(dt).block_bytes;
    REQUIRE(k % blk_elems == 0u);
    const std::size_t total_blocks = rows * (k / blk_elems);
    std::vector<std::uint8_t> buf(total_blocks * blk_bytes);

    auto write_u16 = [](std::uint8_t* p, std::uint16_t v) { std::memcpy(p, &v, sizeof(v)); };

    for (std::size_t b = 0u; b < total_blocks; ++b) {
        std::uint8_t* blk = buf.data() + b * blk_bytes;
        for (std::size_t i = 0u; i < blk_bytes; ++i) {
            blk[i] = static_cast<std::uint8_t>(rng.next_u64() & 0xFFu);
        }
        if (dt == DataType::MXFP4) {
            // UE8M0 scale in [2^-6, 2^-2] so outputs stay well-scaled in BF16.
            blk[0] = static_cast<std::uint8_t>(121u + (rng.next_u64() % 5u));
        } else {
            const float d_mag = rng.uniform(0.002f, 0.02f);
            const std::uint16_t d_f16 = f32_to_f16_rne((rng.next_u64() & 1u) ? d_mag : -d_mag);
            const std::size_t d_off = (dt == DataType::Q6_K) ? 208u : (dt == DataType::Q3_K) ? 108u : 0u;
            write_u16(blk + d_off, d_f16);
        }
    }
    return buf;
}

std::vector<std::uint16_t> make_random_bf16(std::size_t count, SplitMix64& rng, float scale = 1.0f) {
    std::vector<std::uint16_t> out(count);
    for (std::size_t i = 0u; i < count; ++i) {
        out[i] = f32_to_bf16_rne(rng.uniform(-scale, scale));
    }
    return out;
}

double e4m3_to_f64(std::uint8_t code) {
    const double sign = ((code & 0x80u) != 0u) ? -1.0 : 1.0;
    const std::uint32_t exp = (code >> 3) & 0x0Fu;
    const std::uint32_t mant = code & 0x07u;
    if (exp == 0u) {
        return sign * static_cast<double>(mant) / 512.0;
    }
    return sign * std::ldexp(1.0 + static_cast<double>(mant) / 8.0, static_cast<int>(exp) - 7);
}

std::uint8_t quantize_e4m3_fp64(double x) {
    const std::uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
    const double mag = std::min(std::fabs(x), 448.0);
    std::uint8_t best = 0u;
    double best_err = std::numeric_limits<double>::infinity();
    for (std::uint32_t c = 0u; c < 127u; ++c) {
        const double v = e4m3_to_f64(static_cast<std::uint8_t>(c));
        const double err = std::fabs(mag - v);
        if (err < best_err || (err == best_err && (best & 1u) != 0u)) {
            best_err = err;
            best = static_cast<std::uint8_t>(c);
        }
    }
    return static_cast<std::uint8_t>(sign | best);
}

std::vector<double> f64_to_fp8_e8m0_32_fp64(const std::vector<double>& vals, std::size_t m, std::size_t k) {
    std::vector<double> out = vals;
    const std::size_t k_blocks = k / 32u;
    for (std::size_t r = 0u; r < m; ++r) {
        for (std::size_t kb = 0u; kb < k_blocks; ++kb) {
            const std::size_t base = r * k + kb * 32u;
            double amax = 0.0;
            for (std::size_t j = 0u; j < 32u; ++j) {
                amax = std::max(amax, std::fabs(out[base + j]));
            }
            const int exp = static_cast<int>(std::ceil(std::log2(std::max(amax, 1e-4) / 448.0)));
            const int e_byte = std::clamp(exp + 127, 0, 254);
            const double sc = (e_byte == 0) ? std::ldexp(1.0, -127) : std::ldexp(1.0, e_byte - 127);
            for (std::size_t j = 0u; j < 32u; ++j) {
                out[base + j] = e4m3_to_f64(quantize_e4m3_fp64(out[base + j] / sc)) * sc;
            }
        }
    }
    return out;
}

// OP-MOE-MXFP4 quantizes BF16 activations to FP8 E4M3 (UE8M0/32) before MXFP4 matmul.
std::vector<double> bf16_to_act_fp64(
    const std::vector<std::uint16_t>& x_bf16, DataType w_dtype, std::size_t m, std::size_t k) {
    std::vector<double> out(m * k);
    for (std::size_t i = 0u; i < m * k; ++i) {
        out[i] = bf16_to_f64(x_bf16[i]);
    }
    if (w_dtype != DataType::MXFP4) {
        return out;
    }
    return f64_to_fp8_e8m0_32_fp64(out, m, k);
}

std::vector<double> ref_quant_gemm_fp64(
    const std::vector<std::uint16_t>& x_bf16,
    DataType w_dtype,
    const std::vector<std::uint8_t>& w_bytes,
    std::size_t m,
    std::size_t n,
    std::size_t k) {
    const std::size_t row_bytes =
        (k / amiom::dtype_info(w_dtype).block_elements) * amiom::dtype_info(w_dtype).block_bytes;
    const auto x_act = bf16_to_act_fp64(x_bf16, w_dtype, m, k);
    std::vector<double> w_row(k);
    std::vector<double> out(m * n, 0.0);
    for (std::size_t col = 0u; col < n; ++col) {
        dequantize_row_fp64(w_dtype, w_bytes.data() + col * row_bytes, k, w_row.data());
        for (std::size_t row = 0u; row < m; ++row) {
            double acc = 0.0;
            const double* xr = x_act.data() + row * k;
            for (std::size_t i = 0u; i < k; ++i) {
                acc += xr[i] * w_row[i];
            }
            out[row * n + col] = acc;
        }
    }
    return out;
}

double relative_l2_error(std::span<const double> actual, std::span<const double> expected) {
    REQUIRE(actual.size() == expected.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0u; i < actual.size(); ++i) {
        const double diff = actual[i] - expected[i];
        num += diff * diff;
        den += expected[i] * expected[i];
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
}

std::vector<double> tensor_to_f64(const amiom::Tensor& t) {
    if (t.dtype() == DataType::BF16) {
        const auto v = t.to_vector<std::uint16_t>();
        std::vector<double> out(v.size());
        for (std::size_t i = 0u; i < v.size(); ++i) {
            out[i] = bf16_to_f64(v[i]);
        }
        return out;
    }
    const auto v = t.to_vector<float>();
    std::vector<double> out(v.size());
    for (std::size_t i = 0u; i < v.size(); ++i) {
        out[i] = static_cast<double>(v[i]);
    }
    return out;
}

void check_quant_gemm_case(
    amiom::Device& dev, DataType dt, std::size_t m, std::size_t n, std::size_t k, std::uint64_t seed) {
    SplitMix64 rng(seed);
    const auto x_host = make_random_bf16(m * k, rng, 0.75f);
    const auto w_host = make_random_quant_bytes(dt, n, k, rng);
    const auto ref = ref_quant_gemm_fp64(x_host, dt, w_host, m, n, k);

    const amiom::Tensor x_dev = amiom::Tensor::from_vector<std::uint16_t>(x_host, Shape{m, k}, DataType::BF16, dev);
    const amiom::Tensor w_dev = amiom::Tensor::from_vector<std::uint8_t>(w_host, Shape{n, k}, dt, dev);

    // 1. Allocating overload -> BF16
    const amiom::Tensor out_bf16 = amiom::ops::quant_gemm(x_dev, w_dev);
    dev.compute_stream().synchronize();
    const double err_bf16 = relative_l2_error(tensor_to_f64(out_bf16), ref);
    INFO("dtype=" << amiom::dtype_name(dt) << " M=" << m << " N=" << n << " K=" << k << " BF16 err=" << err_bf16);
    CHECK(err_bf16 <= 2e-3);

    // 2. Preallocated F32 overload with explicit scratch
    amiom::Tensor out_f32 = amiom::create_device_tensor(Shape{m, n}, DataType::F32, dev);
    const std::size_t ws_bytes = amiom::ops::quant_gemm_workspace_bytes(dt, m, n, k);
    amiom::Tensor ws = amiom::create_device_tensor(Shape{ws_bytes > 0u ? ws_bytes : 256u}, DataType::U8, dev);
    amiom::ops::quant_gemm(x_dev, w_dev, out_f32, &ws);
    dev.compute_stream().synchronize();
    const double err_f32 = relative_l2_error(tensor_to_f64(out_f32), ref);
    INFO("dtype=" << amiom::dtype_name(dt) << " M=" << m << " N=" << n << " K=" << k << " F32 err=" << err_f32);
    CHECK(err_f32 <= 2e-3);

    if (dt == DataType::MXFP4) {
        const amiom::Tensor direct = amiom::ops::mxfp4_gemm(x_dev, w_dev);
        dev.compute_stream().synchronize();
        CHECK(out_bf16.to_vector<std::uint16_t>() == direct.to_vector<std::uint16_t>());
    }
}

std::vector<double> ref_moe_ggml_fp64(
    const std::vector<std::uint16_t>& x_bf16,
    DataType w1_dt,
    const std::vector<std::uint8_t>& w1_bytes,
    DataType w3_dt,
    const std::vector<std::uint8_t>& w3_bytes,
    DataType w2_dt,
    const std::vector<std::uint8_t>& w2_bytes,
    const std::vector<std::int32_t>& expert_ids,
    const std::vector<float>& router_weights,
    std::size_t m,
    std::size_t live_m,
    std::size_t top_k,
    std::size_t dim,
    std::size_t inter_dim,
    std::size_t num_experts,
    float swiglu_limit) {
    const std::size_t w1_row_b = (dim / amiom::dtype_info(w1_dt).block_elements) * amiom::dtype_info(w1_dt).block_bytes;
    const std::size_t w3_row_b = (dim / amiom::dtype_info(w3_dt).block_elements) * amiom::dtype_info(w3_dt).block_bytes;
    const std::size_t w2_row_b =
        (inter_dim / amiom::dtype_info(w2_dt).block_elements) * amiom::dtype_info(w2_dt).block_bytes;
    const std::size_t w1_exp_b = inter_dim * w1_row_b;
    const std::size_t w3_exp_b = inter_dim * w3_row_b;
    const std::size_t w2_exp_b = dim * w2_row_b;

    const auto x_act_w1 = bf16_to_act_fp64(x_bf16, w1_dt, m, dim);
    const auto x_act_w3 = bf16_to_act_fp64(x_bf16, w3_dt, m, dim);

    std::vector<double> out(live_m * dim, 0.0);
    std::vector<double> w_row(std::max(dim, inter_dim));
    std::vector<double> h_vec(inter_dim);
    std::vector<std::uint16_t> h_bf16(inter_dim);

    for (std::size_t tok = 0u; tok < live_m; ++tok) {
        std::vector<std::pair<std::int32_t, std::size_t>> picks;
        for (std::size_t slot = 0u; slot < top_k; ++slot) {
            const std::int32_t eid = expert_ids[tok * top_k + slot];
            if (eid >= 0 && static_cast<std::size_t>(eid) < num_experts) {
                picks.emplace_back(eid, slot);
            }
        }
        std::sort(picks.begin(), picks.end());

        for (const auto& [eid, slot] : picks) {
            const std::size_t e = static_cast<std::size_t>(eid);
            const double rw = static_cast<double>(router_weights[tok * top_k + slot]);
            for (std::size_t c = 0u; c < inter_dim; ++c) {
                dequantize_row_fp64(w1_dt, w1_bytes.data() + e * w1_exp_b + c * w1_row_b, dim, w_row.data());
                double g = 0.0;
                for (std::size_t i = 0u; i < dim; ++i) {
                    g += x_act_w1[tok * dim + i] * w_row[i];
                }
                dequantize_row_fp64(w3_dt, w3_bytes.data() + e * w3_exp_b + c * w3_row_b, dim, w_row.data());
                double u = 0.0;
                for (std::size_t i = 0u; i < dim; ++i) {
                    u += x_act_w3[tok * dim + i] * w_row[i];
                }
                if (swiglu_limit > 0.0f) {
                    const double lim = static_cast<double>(swiglu_limit);
                    g = std::min(g, lim);
                    u = std::clamp(u, -lim, lim);
                }
                const double silu_g = (g < -88.0) ? 0.0 : (g / (1.0 + std::exp(-g)));
                const double h = rw * silu_g * u;
                h_vec[c] = static_cast<double>(static_cast<float>(h));
                h_bf16[c] = f32_to_bf16_rne(static_cast<float>(h));
            }
            const bool all_mxfp4 = (w1_dt == DataType::MXFP4 && w3_dt == DataType::MXFP4 && w2_dt == DataType::MXFP4);
            const auto h_act = all_mxfp4 ? f64_to_fp8_e8m0_32_fp64(h_vec, 1u, inter_dim)
                                         : bf16_to_act_fp64(h_bf16, w2_dt, 1u, inter_dim);
            for (std::size_t d = 0u; d < dim; ++d) {
                dequantize_row_fp64(w2_dt, w2_bytes.data() + e * w2_exp_b + d * w2_row_b, inter_dim, w_row.data());
                double y2 = 0.0;
                for (std::size_t c = 0u; c < inter_dim; ++c) {
                    y2 += h_act[c] * w_row[c];
                }
                out[tok * dim + d] += y2;
            }
        }
    }
    return out;
}

void check_moe_ggml_case(
    amiom::Device& dev,
    DataType w1_dt,
    DataType w3_dt,
    DataType w2_dt,
    std::size_t m,
    std::size_t top_k,
    std::size_t dim,
    std::size_t inter_dim,
    std::size_t num_experts,
    float swiglu_limit,
    bool bf16_rw,
    float x_scale,
    std::uint64_t seed) {
    SplitMix64 rng(seed);
    const auto x_host = make_random_bf16(m * dim, rng, x_scale);
    const auto w1_host = make_random_quant_bytes(w1_dt, num_experts * inter_dim, dim, rng);
    const auto w3_host = make_random_quant_bytes(w3_dt, num_experts * inter_dim, dim, rng);
    const auto w2_host = make_random_quant_bytes(w2_dt, num_experts * dim, inter_dim, rng);

    std::vector<std::int32_t> ids_host(m * top_k);
    std::vector<float> rw_host(m * top_k);
    for (std::size_t tok = 0u; tok < m; ++tok) {
        for (std::size_t slot = 0u; slot < top_k; ++slot) {
            // Mix hot expert 0 (for WMMA buckets when m is large), spread experts, and < 0 skipped slots.
            if (tok == m - 1u && slot == top_k - 1u) {
                ids_host[tok * top_k + slot] = -1;
            } else if (slot == 0u && m >= 20u) {
                ids_host[tok * top_k + slot] = 0;
            } else {
                ids_host[tok * top_k + slot] = static_cast<std::int32_t>(rng.next_u64() % num_experts);
            }
            const float raw_rw = rng.uniform(0.15f, 0.85f);
            rw_host[tok * top_k + slot] = bf16_rw ? static_cast<float>(bf16_to_f64(f32_to_bf16_rne(raw_rw))) : raw_rw;
        }
    }

    const auto ref = ref_moe_ggml_fp64(
        x_host,
        w1_dt,
        w1_host,
        w3_dt,
        w3_host,
        w2_dt,
        w2_host,
        ids_host,
        rw_host,
        m,
        m,
        top_k,
        dim,
        inter_dim,
        num_experts,
        swiglu_limit);

    const amiom::Tensor x_dev = amiom::Tensor::from_vector<std::uint16_t>(x_host, Shape{m, dim}, DataType::BF16, dev);
    const amiom::Tensor w1_dev =
        amiom::Tensor::from_vector<std::uint8_t>(w1_host, Shape{num_experts, inter_dim, dim}, w1_dt, dev);
    const amiom::Tensor w3_dev =
        amiom::Tensor::from_vector<std::uint8_t>(w3_host, Shape{num_experts, inter_dim, dim}, w3_dt, dev);
    const amiom::Tensor w2_dev =
        amiom::Tensor::from_vector<std::uint8_t>(w2_host, Shape{num_experts, dim, inter_dim}, w2_dt, dev);
    const amiom::Tensor ids_dev =
        amiom::Tensor::from_vector<std::int32_t>(ids_host, Shape{m, top_k}, DataType::I32, dev);
    amiom::Tensor rw_dev;
    if (bf16_rw) {
        std::vector<std::uint16_t> rw_bf16(rw_host.size());
        for (std::size_t i = 0u; i < rw_host.size(); ++i) {
            rw_bf16[i] = f32_to_bf16_rne(rw_host[i]);
        }
        rw_dev = amiom::Tensor::from_vector<std::uint16_t>(rw_bf16, Shape{m, top_k}, DataType::BF16, dev);
    } else {
        rw_dev = amiom::Tensor::from_vector<float>(rw_host, Shape{m, top_k}, DataType::F32, dev);
    }

    amiom::ops::MoeGgmlParams params;
    params.swiglu_limit = swiglu_limit;

    const amiom::Tensor out1 = amiom::ops::moe_ggml(x_dev, w1_dev, w3_dev, w2_dev, ids_dev, rw_dev, params);
    const amiom::Tensor out2 = amiom::ops::moe_ggml(x_dev, w1_dev, w3_dev, w2_dev, ids_dev, rw_dev, params);
    dev.compute_stream().synchronize();

    const auto bits1 = out1.to_vector<std::uint16_t>();
    const auto bits2 = out2.to_vector<std::uint16_t>();
    CHECK(bits1 == bits2);  // Bit-identical across repeated runs.

    const double err = relative_l2_error(tensor_to_f64(out1), ref);
    INFO(
        "moe_ggml w1=" << amiom::dtype_name(w1_dt) << " w3=" << amiom::dtype_name(w3_dt)
                       << " w2=" << amiom::dtype_name(w2_dt) << " M=" << m << " err=" << err);
    CHECK(err <= 2e-3);

    if (w1_dt == DataType::MXFP4 && w3_dt == DataType::MXFP4 && w2_dt == DataType::MXFP4) {
        amiom::ops::MoeMxfp4Params mp;
        mp.swiglu_limit = swiglu_limit;
        const amiom::Tensor direct = amiom::ops::moe_mxfp4(x_dev, w1_dev, w3_dev, w2_dev, ids_dev, rw_dev, mp);
        dev.compute_stream().synchronize();
        CHECK(bits1 == direct.to_vector<std::uint16_t>());
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("moe_ggml_quants registers all 9 built-in GPU quant kernels and routes MXFP4 to OP-MOE-MXFP4") {
        register_builtin_gpu_quant_kernels();
        // Idempotent second call must not throw.
        register_builtin_gpu_quant_kernels();

        constexpr std::array<DataType, 9> kBuiltins = {
            DataType::MXFP4,
            DataType::IQ3_XXS,
            DataType::Q3_K,
            DataType::IQ2_S,
            DataType::IQ2_XXS,
            DataType::IQ2_XS,
            DataType::IQ3_S,
            DataType::Q8_0,
            DataType::Q6_K,
        };

        auto& reg = QuantFormatRegistry::instance();
        for (const DataType dt : kBuiltins) {
            const auto gguf_dt = amiom::dtype_to_gguf(dt);
            REQUIRE(gguf_dt.has_value());
            if (!(gguf_dt)) {
                std::abort();
            }
            CHECK((reg.capabilities(*gguf_dt) & QuantCapability::kHasGpuKernel) != 0u);

            const auto binding = reg.gpu_kernel(*gguf_dt);
            REQUIRE(binding.has_value());
            if (!(binding)) {
                std::abort();
            }
            CHECK(binding->abi_tag == kGpuQuantKernelAbiTag);
            CHECK(binding->backend == "hip_gfx1201");

            const GpuQuantKernelOps* ops = find_gpu_quant_kernel(dt);
            REQUIRE(ops != nullptr);
            CHECK(ops->gemm != nullptr);
            CHECK(ops->grouped_gemm != nullptr);
            CHECK(ops->workspace_bytes != nullptr);
            if (dt == DataType::MXFP4) {
                CHECK(ops == builtin_mxfp4_gpu_quant_kernel_ops());
                CHECK(ops->fused_gate_up_swiglu == nullptr);
            } else {
                CHECK(ops->fused_gate_up_swiglu != nullptr);
            }
        }

        // MXFP4 workspace routes directly to OP-MOE-MXFP4.
        CHECK(
            quant_gemm_workspace_bytes(DataType::MXFP4, 32, 2304, 5120) == mxfp4_gemm_workspace_bytes(32, 2304, 5120));
        CHECK(
            moe_ggml_workspace_bytes(DataType::MXFP4, DataType::MXFP4, DataType::MXFP4, 8, 6, 5120, 2304, 384) ==
            moe_mxfp4_workspace_bytes(8, 6, 5120, 2304, 384));
        const GpuQuantKernelOps* mxfp4_ops = find_gpu_quant_kernel(DataType::MXFP4);
        REQUIRE(mxfp4_ops != nullptr);
        CHECK(
            mxfp4_ops->workspace_bytes(16, 2304, 5120, 384) == mxfp4_grouped_gemm_workspace_bytes(16, 2304, 5120, 384));

        const MoeGgmlDispatchPlan mxfp4_plan =
            resolve_moe_ggml_dispatch(DataType::MXFP4, DataType::MXFP4, DataType::MXFP4, "test");
        CHECK(mxfp4_plan.delegate_moe_mxfp4);
        CHECK_FALSE(mxfp4_plan.use_fused_gate_up);

        const MoeGgmlDispatchPlan mixed_plan =
            resolve_moe_ggml_dispatch(DataType::IQ2_S, DataType::IQ2_S, DataType::MXFP4, "test");
        CHECK_FALSE(mixed_plan.delegate_moe_mxfp4);
        CHECK(mixed_plan.use_fused_gate_up);

        const MoeGgmlDispatchPlan diff_gate_up_plan =
            resolve_moe_ggml_dispatch(DataType::IQ2_XXS, DataType::IQ2_XS, DataType::Q6_K, "test");
        CHECK_FALSE(diff_gate_up_plan.delegate_moe_mxfp4);
        CHECK_FALSE(diff_gate_up_plan.use_fused_gate_up);

        // Unregistered and unmapped formats return nullptr from find_gpu_quant_kernel.
        CHECK(find_gpu_quant_kernel(DataType::Q4_0) == nullptr);
        CHECK(find_gpu_quant_kernel(DataType::IQ4_NL) == nullptr);
        CHECK(find_gpu_quant_kernel(DataType::F8_E4M3) == nullptr);
    }

    TEST_CASE("moe_ggml_quants ScopedGpuKernel mock format dispatch and ABI validation") {
        register_builtin_gpu_quant_kernels();
        REQUIRE(find_gpu_quant_kernel(DataType::Q4_0) == nullptr);

        static int s_ws_calls = 0;
        static std::size_t s_last_num_experts = 999u;
        s_ws_calls = 0;
        s_last_num_experts = 999u;

        auto mock_gemm =
            [](const amiom::Tensor&, const amiom::Tensor&, amiom::Tensor&, amiom::Tensor*, amiom::Stream&) {};
        auto mock_grouped = [](const amiom::Tensor&,
                               const amiom::Tensor&,
                               const amiom::Tensor&,
                               amiom::Tensor&,
                               amiom::Tensor*,
                               amiom::Stream&) {};
        auto mock_ws = [](std::size_t max_rows, std::size_t n, std::size_t k, std::size_t num_experts) -> std::size_t {
            ++s_ws_calls;
            s_last_num_experts = num_experts;
            return (max_rows + n + k) * 4u;
        };

        const GpuQuantKernelOps mock_ops{
            .gemm = mock_gemm,
            .grouped_gemm = mock_grouped,
            .fused_gate_up_swiglu = nullptr,
            .workspace_bytes = mock_ws,
        };

        {
            const ScopedGpuKernel guard(
                amiom::gguf::Type::Q4_0, KernelBinding{&mock_ops, kGpuQuantKernelAbiTag, "mock_gpu"});
            CHECK(
                (QuantFormatRegistry::instance().capabilities(amiom::gguf::Type::Q4_0) &
                 QuantCapability::kHasGpuKernel) != 0u);

            const GpuQuantKernelOps* found = find_gpu_quant_kernel(DataType::Q4_0);
            CHECK(found == &mock_ops);
            CHECK(resolve_gpu_quant_kernel(DataType::Q4_0, "test", false) == &mock_ops);
            CHECK(resolve_gpu_quant_kernel(DataType::Q4_0, "test", true) == &mock_ops);

            // Dispatch through public workspace helpers without any dispatch-code edits.
            const std::size_t gemm_ws = quant_gemm_workspace_bytes(DataType::Q4_0, 4, 64, 128);
            CHECK(gemm_ws == (4u + 64u + 128u) * 4u);
            CHECK(s_ws_calls == 1);
            CHECK(s_last_num_experts == 0u);

            const std::size_t moe_ws =
                moe_ggml_workspace_bytes(DataType::Q4_0, DataType::Q4_0, DataType::Q4_0, 2, 2, 128, 64, 4);
            CHECK(moe_ws > 0u);
            CHECK(s_ws_calls == 4);
            CHECK(s_last_num_experts == 4u);

            // Validate quant_gemm input resolution picks up the mock format directly.
            const int dev_a = 1;
            const int buf_x = 1;
            const int buf_w = 2;
            const int buf_o = 3;
            const Shape sx{4, 128};
            const Shape sw{64, 128};
            const Shape so{4, 64};
            const auto v = validate_quant_gemm_inputs(
                make_meta(sx, DataType::BF16, &dev_a, &buf_x),
                make_meta(sw, DataType::Q4_0, &dev_a, &buf_w),
                nullptr,
                nullptr,
                &dev_a);
            CHECK(v.ops == &mock_ops);
            CHECK(v.m == 4u);
            CHECK(v.n == 64u);
            CHECK(v.k == 128u);
            (void)so;
            (void)buf_o;
        }

        // Restored to unregistered on scope exit.
        CHECK(find_gpu_quant_kernel(DataType::Q4_0) == nullptr);
        CHECK(
            (QuantFormatRegistry::instance().capabilities(amiom::gguf::Type::Q4_0) & QuantCapability::kHasGpuKernel) ==
            0u);
        CHECK_THROWS_AS((void)quant_gemm_workspace_bytes(DataType::Q4_0, 4, 64, 128), std::invalid_argument);

        // ABI tag mismatch must throw std::invalid_argument.
        {
            const ScopedGpuKernel bad_abi(
                amiom::gguf::Type::Q4_0, KernelBinding{&mock_ops, kGpuQuantKernelAbiTag ^ 1u, "bad_abi"});
            CHECK_THROWS_AS((void)find_gpu_quant_kernel(DataType::Q4_0), std::invalid_argument);
        }
        CHECK(find_gpu_quant_kernel(DataType::Q4_0) == nullptr);
    }

    TEST_CASE("moe_ggml_quants host validation rejects invalid formats, shapes, layouts, devices, and scratch") {
        register_builtin_gpu_quant_kernels();

        CHECK(select_ggml_gemm_backend(0, 64, 256) == MoeGgmlGemmBackend::Empty);
        CHECK(select_ggml_gemm_backend(4, 0, 256) == MoeGgmlGemmBackend::Empty);
        CHECK(select_ggml_gemm_backend(4, 64, 0) == MoeGgmlGemmBackend::ZeroOut);
        CHECK(select_ggml_gemm_backend(1, 64, 256) == MoeGgmlGemmBackend::DecodeGemv);
        CHECK(select_ggml_gemm_backend(16, 64, 256) == MoeGgmlGemmBackend::DecodeGemv);
        CHECK(select_ggml_gemm_backend(17, 64, 256) == MoeGgmlGemmBackend::PrefillWmma);

        CHECK(compute_ggml_decode_launch_config(0, 64) == MoeGgmlLaunchConfig{0u, 0u, 0u, 0u});
        CHECK(compute_ggml_decode_launch_config(1, 1) == MoeGgmlLaunchConfig{1u, 1u, 1u, kMoeGgmlDecodeThreads});
        CHECK(
            compute_ggml_wmma_launch_config(kMoeGgmlWmmaBm, kMoeGgmlWmmaBn) ==
            MoeGgmlLaunchConfig{1u, 1u, 1u, kMoeGgmlWmmaThreads});

        const int dev_a = 1;
        const int dev_b = 2;
        const int b_x = 1, b_w1 = 2, b_w3 = 3, b_w2 = 4, b_ids = 5, b_rw = 6, b_out = 7, b_ws = 8, b_act = 9;

        const Shape sx{4, 256};
        const Shape sw{64, 256};
        const Shape sout{4, 64};
        const Shape sbad_k{4, 128};
        const Shape sw_bad_k{64, 128};

        // Valid quant_gemm for IQ3_XXS (block_elements = 256).
        const auto xm = make_meta(sx, DataType::BF16, &dev_a, &b_x);
        const auto wm = make_meta(sw, DataType::IQ3_XXS, &dev_a, &b_w1);
        const auto om = make_meta(sout, DataType::BF16, &dev_a, &b_out);
        CHECK_NOTHROW((void)validate_quant_gemm_inputs(xm, wm, &om, nullptr, &dev_a));

        // Unregistered weight format rejected.
        const auto w_unreg = make_meta(sw, DataType::Q4_0, &dev_a, &b_w1);
        CHECK_THROWS_AS((void)validate_quant_gemm_inputs(xm, w_unreg, &om, nullptr, &dev_a), std::invalid_argument);

        // K % block_elements != 0 rejected (128 % 256 != 0 for IQ3_XXS; 128 % 32 == 0 for Q8_0).
        const auto x_k128 = make_meta(sbad_k, DataType::BF16, &dev_a, &b_x);
        const auto w_iq3_k128 = make_meta(sw_bad_k, DataType::IQ3_XXS, &dev_a, &b_w1);
        const auto w_q8_k128 = make_meta(sw_bad_k, DataType::Q8_0, &dev_a, &b_w1);
        CHECK_THROWS_AS(
            (void)validate_quant_gemm_inputs(x_k128, w_iq3_k128, &om, nullptr, &dev_a), std::invalid_argument);
        CHECK_NOTHROW((void)validate_quant_gemm_inputs(x_k128, w_q8_k128, &om, nullptr, &dev_a));

        // OpaquePacked rejected.
        const auto w_opaque = make_meta(sw, DataType::IQ3_XXS, &dev_a, &b_w1, 0, 64, StorageLayout::OpaquePacked);
        CHECK_THROWS_AS((void)validate_quant_gemm_inputs(xm, w_opaque, &om, nullptr, &dev_a), std::invalid_argument);

        // Cross-device mismatch rejected.
        const auto w_dev_b = make_meta(sw, DataType::IQ3_XXS, &dev_b, &b_w1);
        CHECK_THROWS_AS((void)validate_quant_gemm_inputs(xm, w_dev_b, &om, nullptr, &dev_a), std::invalid_argument);
        CHECK_THROWS_AS((void)validate_quant_gemm_inputs(xm, wm, &om, nullptr, &dev_b), std::invalid_argument);

        // Undersized scratch rejected for MXFP4 quant_gemm.
        const auto w_mxfp4 = make_meta(sw, DataType::MXFP4, &dev_a, &b_w1);
        const std::size_t mxfp4_ws_req = quant_gemm_workspace_bytes(DataType::MXFP4, 4, 64, 256);
        REQUIRE(mxfp4_ws_req > 0u);
        const Shape s_ws_small{mxfp4_ws_req - 1u};
        const auto ws_small = make_meta(s_ws_small, DataType::U8, &dev_a, &b_ws, 0, mxfp4_ws_req - 1u);
        CHECK_THROWS_AS((void)validate_quant_gemm_inputs(xm, w_mxfp4, &om, &ws_small, &dev_a), std::invalid_argument);

        // Full moe_ggml validation (mixed quant: w1=IQ2_S, w3=IQ2_S, w2=Q3_K).
        const Shape sm_x{4, 512};
        const Shape sm_w13{8, 256, 512};
        const Shape sm_w2{8, 512, 256};
        const Shape sm_ids{4, 2};
        const Shape sm_rw{4, 2};
        const Shape sm_out{4, 512};
        const Shape sm_act{1};
        const std::size_t moe_ws_req =
            moe_ggml_workspace_bytes(DataType::IQ2_S, DataType::IQ2_S, DataType::Q3_K, 4, 2, 512, 256, 8);
        REQUIRE(moe_ws_req > 0u);
        const Shape sm_ws_ok{moe_ws_req};
        const Shape sm_ws_bad{moe_ws_req - 1u};

        const auto mx = make_meta(sm_x, DataType::BF16, &dev_a, &b_x);
        const auto mw1 = make_meta(sm_w13, DataType::IQ2_S, &dev_a, &b_w1);
        const auto mw3 = make_meta(sm_w13, DataType::IQ2_S, &dev_a, &b_w3);
        const auto mw2 = make_meta(sm_w2, DataType::Q3_K, &dev_a, &b_w2);
        const auto mids = make_meta(sm_ids, DataType::I32, &dev_a, &b_ids);
        const auto mrw = make_meta(sm_rw, DataType::F32, &dev_a, &b_rw);
        const auto mout = make_meta(sm_out, DataType::BF16, &dev_a, &b_out);
        const auto mws_ok = make_meta(sm_ws_ok, DataType::U8, &dev_a, &b_ws, 0, moe_ws_req);
        const auto mws_bad = make_meta(sm_ws_bad, DataType::U8, &dev_a, &b_ws, 0, moe_ws_req - 1u);
        const auto mact = make_meta(sm_act, DataType::I32, &dev_a, &b_act);

        CHECK_NOTHROW(
            (void)validate_moe_ggml_inputs(mx, mw1, mw3, mw2, mids, mrw, &mout, &mws_ok, 10.0f, 0, &mact, &dev_a));
        CHECK_THROWS_AS(
            (void)validate_moe_ggml_inputs(mx, mw1, mw3, mw2, mids, mrw, &mout, &mws_bad, 10.0f, 0, &mact, &dev_a),
            std::invalid_argument);
        // Non-finite swiglu_limit rejected.
        CHECK_THROWS_AS(
            (void)validate_moe_ggml_inputs(
                mx,
                mw1,
                mw3,
                mw2,
                mids,
                mrw,
                &mout,
                &mws_ok,
                std::numeric_limits<float>::quiet_NaN(),
                0,
                &mact,
                &dev_a),
            std::invalid_argument);
        // Aliasing scratch with out rejected.
        const auto mws_alias = make_meta(sm_ws_ok, DataType::U8, &dev_a, &b_out, 0, moe_ws_req);
        CHECK_THROWS_AS(
            (void)validate_moe_ggml_inputs(mx, mw1, mw3, mw2, mids, mrw, &mout, &mws_alias, 10.0f, 0, &mact, &dev_a),
            std::invalid_argument);

        // Scratch layout verification.
        const auto layout =
            compute_moe_ggml_scratch_layout(DataType::IQ2_S, DataType::IQ2_S, DataType::MXFP4, 4, 2, 512, 256, 8);
        CHECK_FALSE(layout.delegate_moe_mxfp4);
        CHECK(layout.sub_scratch_bytes >= mxfp4_grouped_gemm_workspace_bytes(8, 512, 256, 8));

        // Grouped & fused gate+up validators must reject e == 0 when s > 0 and n > 0.
        const Shape sg_x{4, 256};
        const Shape sg_w0{0, 64, 256};
        const Shape sg_off0{1};
        const Shape sg_sw{4};
        const Shape sg_out{4, 64};
        const auto gx = make_meta(sg_x, DataType::BF16, &dev_a, &b_x);
        const auto gw1_e0 = make_meta(sg_w0, DataType::IQ2_S, &dev_a, &b_w1);
        const auto gw3_e0 = make_meta(sg_w0, DataType::IQ2_S, &dev_a, &b_w3);
        const auto goff_e0 = make_meta(sg_off0, DataType::I32, &dev_a, &b_ids);
        const auto gsw = make_meta(sg_sw, DataType::F32, &dev_a, &b_rw);
        const auto gout = make_meta(sg_out, DataType::BF16, &dev_a, &b_out);
        CHECK_THROWS_AS(
            (void)validate_ggml_grouped_gemm_inputs(
                gx, gw1_e0, goff_e0, gout, nullptr, DataType::IQ2_S, &dev_a, "test"),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_ggml_fused_gate_up_inputs(
                gx, gw1_e0, gw3_e0, goff_e0, gsw, 10.0f, gout, nullptr, DataType::IQ2_S, &dev_a, "test"),
            std::invalid_argument);
    }

    TEST_CASE("moe_ggml_quants non-fused w2 and mixed-quant omit redundant gate_f32/up_f32 from sub_scratch") {
        register_builtin_gpu_quant_kernels();

        // 1214 prefill dimensions: max_tokens=2048, top_k=6 (max_picks=12288), dim=5120, inter_dim=2304, E=1.
        // Previously sub_scratch reserved 2 * 12288 * 5120 * 4 B = 480 MiB for non-fused w2 (total ~894.15 MiB).
        // With fused_workspace_bytes only queried for fused w1/w3 (inter_dim=2304 -> 216 MiB), total drops by 264 MiB
        // to ~630.15 MiB (well below 632 MiB and >= 220 MiB below the 894 MiB baseline).
        constexpr std::size_t kMiB = std::size_t{1024} * 1024u;
        const std::size_t iq3_ws =
            moe_ggml_workspace_bytes(DataType::IQ3_XXS, DataType::IQ3_XXS, DataType::IQ3_XXS, 2048, 6, 5120, 2304, 1);
        CHECK(iq3_ws <= 632u * kMiB);
        CHECK(iq3_ws >= 629u * kMiB);

        // Non-fused mixed-quant (w1 != w3): none of w1/w3/w2 uses fused_gate_up_swiglu, so sub_scratch only needs
        // the grouped worklist (~few KiB), not gate_f32/up_f32.
        const auto mixed_layout = compute_moe_ggml_scratch_layout(
            DataType::IQ2_XXS, DataType::IQ2_XS, DataType::IQ3_XXS, 2048, 6, 5120, 2304, 1);
        CHECK(mixed_layout.sub_scratch_bytes < 1u * kMiB);

        // Non-fused grouped scratch layout omits gate_f32/up_f32 so total_bytes == worklist_bytes.
        const auto grouped_nonfused =
            amiom::ops::detail::compute_ggml_grouped_scratch_layout(12288, 5120, 2304, 1, 256, false);
        CHECK(grouped_nonfused.total_bytes == grouped_nonfused.worklist_bytes);
        CHECK(grouped_nonfused.total_bytes < 1u * kMiB);
    }
}

TEST_SUITE("device") {
    TEST_CASE("moe_ggml_decode_k_legacy: MXFP4, Q8_0, Q6_K, Q3_K decode M=1 and M=4 match fp64 reference") {
        amiom::Device dev(0);
        constexpr std::array<DataType, 4> kFormats = {
            DataType::MXFP4,
            DataType::Q8_0,
            DataType::Q6_K,
            DataType::Q3_K,
        };
        std::uint64_t seed = 0xA100u;
        for (const DataType dt : kFormats) {
            check_quant_gemm_case(dev, dt, 1u, 128u, 512u, seed++);
            check_quant_gemm_case(dev, dt, 4u, 96u, 512u, seed++);
        }
        // Non-multiple-of-4 Q8_0 block count (K = 160 -> 5 blocks).
        check_quant_gemm_case(dev, DataType::Q8_0, 1u, 37u, 160u, 0xA1FFu);
    }

    TEST_CASE("moe_ggml_decode_iq: all 5 IQ formats decode M=1 and M=4 match fp64 reference") {
        amiom::Device dev(0);
        constexpr std::array<DataType, 5> kIqFormats = {
            DataType::IQ2_XXS,
            DataType::IQ2_XS,
            DataType::IQ2_S,
            DataType::IQ3_XXS,
            DataType::IQ3_S,
        };
        std::uint64_t seed = 0xB200u;
        for (const DataType dt : kIqFormats) {
            check_quant_gemm_case(dev, dt, 1u, 128u, 512u, seed++);
            check_quant_gemm_case(dev, dt, 4u, 96u, 512u, seed++);
            check_quant_gemm_case(dev, dt, 7u, 65u, 256u, seed++);
        }
    }

    TEST_CASE("moe_ggml_prefill_wmma: all 9 formats prefill M=32/64 and full 2304x5120 smoke match fp64 reference") {
        amiom::Device dev(0);
        constexpr std::array<DataType, 9> kAllBuiltins = {
            DataType::MXFP4,
            DataType::IQ3_XXS,
            DataType::Q3_K,
            DataType::IQ2_S,
            DataType::IQ2_XXS,
            DataType::IQ2_XS,
            DataType::IQ3_S,
            DataType::Q8_0,
            DataType::Q6_K,
        };

        std::uint64_t seed = 0xC300u;
        for (const DataType dt : kAllBuiltins) {
            check_quant_gemm_case(dev, dt, 32u, 256u, 512u, seed++);
            check_quant_gemm_case(dev, dt, 64u, 256u, 512u, seed++);
        }
        // Tail M and N not divisible by 16/64/128.
        check_quant_gemm_case(dev, DataType::IQ2_S, 37u, 135u, 512u, 0xC3E0u);
        check_quant_gemm_case(dev, DataType::Q3_K, 71u, 133u, 512u, 0xC3E1u);

        // Production DS4.1 expert geometry smoke: D=5120, I=2304 (M=1 decode and M=64 prefill WMMA).
        constexpr std::size_t kDim = 5120u;
        constexpr std::size_t kInter = 2304u;
        constexpr std::array<DataType, 3> kSmokeFormats = {
            DataType::IQ3_XXS,
            DataType::IQ2_S,
            DataType::Q6_K,
        };
        for (const DataType dt : kSmokeFormats) {
            SplitMix64 rng(0xD400u + static_cast<std::uint64_t>(dt));
            const auto w_host = make_random_quant_bytes(dt, kInter, kDim, rng);
            const amiom::Tensor w_dev = amiom::Tensor::from_vector<std::uint8_t>(w_host, Shape{kInter, kDim}, dt, dev);

            // M = 1 decode: verify all 2304 outputs against fp64.
            {
                const auto x1_host = make_random_bf16(kDim, rng, 0.5f);
                const amiom::Tensor x1_dev =
                    amiom::Tensor::from_vector<std::uint16_t>(x1_host, Shape{1u, kDim}, DataType::BF16, dev);
                const amiom::Tensor y1_dev = amiom::ops::quant_gemm(x1_dev, w_dev);
                dev.compute_stream().synchronize();
                const auto ref1 = ref_quant_gemm_fp64(x1_host, dt, w_host, 1u, kInter, kDim);
                const double err1 = relative_l2_error(tensor_to_f64(y1_dev), ref1);
                INFO("smoke M=1 2304x5120 dtype=" << amiom::dtype_name(dt) << " err=" << err1);
                CHECK(err1 <= 2e-3);
            }

            // M = 64 prefill WMMA: verify deterministic strided 64 output columns x all 64 rows against fp64.
            {
                constexpr std::size_t kM = 64u;
                const auto x64_host = make_random_bf16(kM * kDim, rng, 0.5f);
                const amiom::Tensor x64_dev =
                    amiom::Tensor::from_vector<std::uint16_t>(x64_host, Shape{kM, kDim}, DataType::BF16, dev);
                const amiom::Tensor y64_dev = amiom::ops::quant_gemm(x64_dev, w_dev);
                dev.compute_stream().synchronize();
                const auto got_all = tensor_to_f64(y64_dev);

                const std::size_t row_bytes =
                    (kDim / amiom::dtype_info(dt).block_elements) * amiom::dtype_info(dt).block_bytes;
                std::vector<double> w_row(kDim);
                std::vector<double> got_sub;
                std::vector<double> ref_sub;
                got_sub.reserve(kM * 64u);
                ref_sub.reserve(kM * 64u);
                for (std::size_t c = 0u; c < kInter; c += 36u) {
                    dequantize_row_fp64(dt, w_host.data() + c * row_bytes, kDim, w_row.data());
                    for (std::size_t r = 0u; r < kM; ++r) {
                        double acc = 0.0;
                        const std::uint16_t* xr = x64_host.data() + r * kDim;
                        for (std::size_t i = 0u; i < kDim; ++i) {
                            acc += bf16_to_f64(xr[i]) * w_row[i];
                        }
                        got_sub.push_back(got_all[r * kInter + c]);
                        ref_sub.push_back(acc);
                    }
                }
                const double err64 = relative_l2_error(got_sub, ref_sub);
                INFO("smoke M=64 2304x5120 dtype=" << amiom::dtype_name(dt) << " err=" << err64);
                CHECK(err64 <= 2e-3);
            }
        }
    }

    TEST_CASE("moe_ggml_end_to_end: homogeneous MXFP4/GGML and mixed per-matrix quant with clamped SwiGLU") {
        amiom::Device dev(0);

        // 1. Homogeneous MXFP4 (delegates directly to OP-MOE-MXFP4, bit-identical).
        check_moe_ggml_case(
            dev,
            DataType::MXFP4,
            DataType::MXFP4,
            DataType::MXFP4,
            1u,
            3u,
            256u,
            256u,
            6u,
            10.0f,
            false,
            0.75f,
            0xE100u);
        check_moe_ggml_case(
            dev,
            DataType::MXFP4,
            DataType::MXFP4,
            DataType::MXFP4,
            24u,
            2u,
            256u,
            256u,
            4u,
            10.0f,
            true,
            0.75f,
            0xE101u);

        // 2. Homogeneous GGML (fused gate+up decode at M=1 and hybrid small+WMMA at M=24; large x_scale triggers +-10
        // clamp).
        check_moe_ggml_case(
            dev,
            DataType::IQ3_XXS,
            DataType::IQ3_XXS,
            DataType::IQ3_XXS,
            1u,
            3u,
            512u,
            256u,
            6u,
            10.0f,
            false,
            4.0f,
            0xE200u);
        check_moe_ggml_case(
            dev,
            DataType::IQ3_XXS,
            DataType::IQ3_XXS,
            DataType::IQ3_XXS,
            24u,
            2u,
            512u,
            256u,
            4u,
            10.0f,
            true,
            1.5f,
            0xE201u);
        check_moe_ggml_case(
            dev, DataType::Q8_0, DataType::Q8_0, DataType::Q8_0, 22u, 2u, 256u, 256u, 4u, 10.0f, false, 1.0f, 0xE202u);

        // 3. Mixed per-matrix quant combinations (fused w1==w3 + MXFP4/GGML w2, and unfused w1!=w3).
        check_moe_ggml_case(
            dev,
            DataType::IQ2_S,
            DataType::IQ2_S,
            DataType::MXFP4,
            1u,
            3u,
            512u,
            256u,
            6u,
            10.0f,
            false,
            1.0f,
            0xE300u);
        check_moe_ggml_case(
            dev,
            DataType::IQ2_S,
            DataType::IQ2_S,
            DataType::MXFP4,
            24u,
            2u,
            512u,
            256u,
            4u,
            10.0f,
            false,
            1.0f,
            0xE301u);
        check_moe_ggml_case(
            dev, DataType::IQ3_S, DataType::IQ3_S, DataType::Q3_K, 4u, 3u, 512u, 256u, 6u, 10.0f, true, 1.0f, 0xE302u);
        check_moe_ggml_case(
            dev,
            DataType::IQ2_XXS,
            DataType::IQ2_XS,
            DataType::Q6_K,
            22u,
            2u,
            512u,
            256u,
            4u,
            10.0f,
            false,
            1.0f,
            0xE303u);
    }

    TEST_CASE("moe_ggml_views_graph_and_active_tokens: Tensor::view, zero-alloc Graph replay, and pad-row isolation") {
        amiom::Device dev(0);
        constexpr std::size_t kMaxM = 8u;
        constexpr std::size_t kLiveM = 3u;
        constexpr std::size_t kTopK = 3u;
        constexpr std::size_t kDim = 512u;
        constexpr std::size_t kInter = 256u;
        constexpr std::size_t kExperts = 6u;
        constexpr float kLimit = 10.0f;

        SplitMix64 rng(0xF500u);
        auto x_host = make_random_bf16(kMaxM * kDim, rng, 1.0f);
        const auto w1_host = make_random_quant_bytes(DataType::IQ2_S, kExperts * kInter, kDim, rng);
        const auto w3_host = make_random_quant_bytes(DataType::IQ2_S, kExperts * kInter, kDim, rng);
        const auto w2_host = make_random_quant_bytes(DataType::Q3_K, kExperts * kDim, kInter, rng);

        std::vector<std::int32_t> ids_host(kMaxM * kTopK);
        std::vector<float> rw_host(kMaxM * kTopK);
        for (std::size_t tok = 0u; tok < kLiveM; ++tok) {
            for (std::size_t slot = 0u; slot < kTopK; ++slot) {
                ids_host[tok * kTopK + slot] =
                    (tok == 1u && slot == 2u) ? -1 : static_cast<std::int32_t>(rng.next_u64() % kExperts);
                rw_host[tok * kTopK + slot] = rng.uniform(0.2f, 0.8f);
            }
        }
        // Poison pad rows [kLiveM .. kMaxM-1] with NaN/Inf and out-of-range expert IDs.
        const std::uint16_t kBf16Nan = 0x7FC0u;
        const std::uint16_t kSentinel = 0xBEEFu;
        for (std::size_t tok = kLiveM; tok < kMaxM; ++tok) {
            for (std::size_t d = 0u; d < kDim; ++d) {
                x_host[tok * kDim + d] = kBf16Nan;
            }
            for (std::size_t slot = 0u; slot < kTopK; ++slot) {
                ids_host[tok * kTopK + slot] = 0;  // Valid expert ID on pad row: must still be ignored!
                rw_host[tok * kTopK + slot] = std::numeric_limits<float>::quiet_NaN();
            }
        }

        // Pack every tensor inside an oversized buffer with aligned non-zero Tensor::view() byte offsets.
        auto make_offset_view = [&dev](
                                    std::span<const std::byte> data, const Shape& shape, DataType dt, std::size_t off) {
            amiom::Tensor backing = amiom::zeros(Shape{off + data.size() + 64u}, DataType::U8, dev);
            amiom::Tensor v = backing.view(off, shape, dt);
            amiom::copy_to_device(dev.compute_stream(), data, v);
            return v;
        };

        // Use 2 B-aligned (non-16 B-aligned) offsets on BF16/GGML views to exercise scalar alignment fallbacks
        // in moe_ggml_gather_bf16_and_weights_kernel and weight loaders; scratch keeps 16 B alignment.
        amiom::Tensor x_v = make_offset_view(std::as_bytes(std::span{x_host}), Shape{kMaxM, kDim}, DataType::BF16, 2u);
        amiom::Tensor w1_v =
            make_offset_view(std::as_bytes(std::span{w1_host}), Shape{kExperts, kInter, kDim}, DataType::IQ2_S, 2u);
        amiom::Tensor w3_v =
            make_offset_view(std::as_bytes(std::span{w3_host}), Shape{kExperts, kInter, kDim}, DataType::IQ2_S, 6u);
        amiom::Tensor w2_v =
            make_offset_view(std::as_bytes(std::span{w2_host}), Shape{kExperts, kDim, kInter}, DataType::Q3_K, 10u);
        amiom::Tensor ids_v =
            make_offset_view(std::as_bytes(std::span{ids_host}), Shape{kMaxM, kTopK}, DataType::I32, 4u);
        amiom::Tensor rw_v =
            make_offset_view(std::as_bytes(std::span{rw_host}), Shape{kMaxM, kTopK}, DataType::F32, 4u);

        std::vector<std::uint16_t> out_init(kMaxM * kDim, kSentinel);
        amiom::Tensor out_v =
            make_offset_view(std::as_bytes(std::span{out_init}), Shape{kMaxM, kDim}, DataType::BF16, 6u);

        const std::size_t ws_bytes = amiom::ops::moe_ggml_workspace_bytes(
            DataType::IQ2_S, DataType::IQ2_S, DataType::Q3_K, kMaxM, kTopK, kDim, kInter, kExperts);
        amiom::Tensor ws_backing = amiom::zeros(Shape{256u + ws_bytes}, DataType::U8, dev);
        amiom::Tensor ws_v = ws_backing.view(64u, Shape{ws_bytes}, DataType::U8);

        std::vector<std::int32_t> act_host{static_cast<std::int32_t>(kLiveM)};
        amiom::Tensor act_v = make_offset_view(std::as_bytes(std::span{act_host}), Shape{1u}, DataType::I32, 4u);
        dev.compute_stream().synchronize();

        amiom::ops::MoeGgmlParams params;
        params.swiglu_limit = kLimit;
        params.active_tokens = &act_v;

        // Capture into amiom::Graph and verify zero device allocations during capture & replay.
        amiom::Graph graph(dev);
        const std::size_t alloc_before = dev.allocated_bytes();
        graph.begin_capture(dev.compute_stream());
        amiom::ops::moe_ggml(x_v, w1_v, w3_v, w2_v, ids_v, rw_v, out_v, ws_v, params, &dev.compute_stream());
        graph.end_capture(dev.compute_stream());
        CHECK(dev.allocated_bytes() == alloc_before);

        graph.replay(dev.compute_stream());
        dev.compute_stream().synchronize();
        CHECK(dev.allocated_bytes() == alloc_before);

        const auto ref1 = ref_moe_ggml_fp64(
            x_host,
            DataType::IQ2_S,
            w1_host,
            DataType::IQ2_S,
            w3_host,
            DataType::Q3_K,
            w2_host,
            ids_host,
            rw_host,
            kMaxM,
            kLiveM,
            kTopK,
            kDim,
            kInter,
            kExperts,
            kLimit);
        const auto got1_bits = out_v.to_vector<std::uint16_t>();
        std::vector<double> got1_live(kLiveM * kDim);
        for (std::size_t i = 0u; i < kLiveM * kDim; ++i) {
            got1_live[i] = bf16_to_f64(got1_bits[i]);
        }
        CHECK(relative_l2_error(got1_live, ref1) <= 2e-3);
        // Verify pad rows untouched.
        for (std::size_t i = kLiveM * kDim; i < kMaxM * kDim; ++i) {
            CHECK(got1_bits[i] == kSentinel);
        }

        // Mutate x_v live rows in place and replay the same graph; confirm updated outputs & zero allocs.
        auto x2_host = make_random_bf16(kMaxM * kDim, rng, 1.0f);
        for (std::size_t i = kLiveM * kDim; i < kMaxM * kDim; ++i) {
            x2_host[i] = kBf16Nan;
        }
        amiom::copy_to_device(dev.compute_stream(), std::as_bytes(std::span{x2_host}), x_v);
        graph.replay(dev.compute_stream());
        dev.compute_stream().synchronize();
        CHECK(dev.allocated_bytes() == alloc_before);

        const auto ref2 = ref_moe_ggml_fp64(
            x2_host,
            DataType::IQ2_S,
            w1_host,
            DataType::IQ2_S,
            w3_host,
            DataType::Q3_K,
            w2_host,
            ids_host,
            rw_host,
            kMaxM,
            kLiveM,
            kTopK,
            kDim,
            kInter,
            kExperts,
            kLimit);
        const auto got2_bits = out_v.to_vector<std::uint16_t>();
        std::vector<double> got2_live(kLiveM * kDim);
        for (std::size_t i = 0u; i < kLiveM * kDim; ++i) {
            got2_live[i] = bf16_to_f64(got2_bits[i]);
        }
        CHECK(relative_l2_error(got2_live, ref2) <= 2e-3);
        for (std::size_t i = kLiveM * kDim; i < kMaxM * kDim; ++i) {
            CHECK(got2_bits[i] == kSentinel);
        }

        // Verify 2 B-aligned (non-16 B-aligned) non-zero-offset Tensor::view() operands on quant_gemm
        // for both decode (M=1, M=4) and prefill WMMA (M=32), with BF16 and F32 outputs against fp64 reference.
        {
            struct ViewGemmCase {
                DataType dt;
                std::size_t m;
                std::size_t n;
                std::size_t k;
                std::uint64_t seed;
            };
            constexpr std::array<ViewGemmCase, 4> kViewCases = {{
                {DataType::Q8_0, 1u, 37u, 160u, 0xF601u},
                {DataType::IQ3_XXS, 4u, 65u, 256u, 0xF602u},
                {DataType::IQ2_S, 32u, 128u, 256u, 0xF603u},
                {DataType::Q8_0, 32u, 133u, 256u, 0xF604u},
            }};
            for (const ViewGemmCase& vc : kViewCases) {
                SplitMix64 vrng(vc.seed);
                const auto vx_host = make_random_bf16(vc.m * vc.k, vrng, 0.5f);
                const auto vw_host = make_random_quant_bytes(vc.dt, vc.n, vc.k, vrng);
                const auto vref = ref_quant_gemm_fp64(vx_host, vc.dt, vw_host, vc.m, vc.n, vc.k);

                amiom::Tensor vx_v =
                    make_offset_view(std::as_bytes(std::span{vx_host}), Shape{vc.m, vc.k}, DataType::BF16, 2u);
                amiom::Tensor vw_v = make_offset_view(std::as_bytes(std::span{vw_host}), Shape{vc.n, vc.k}, vc.dt, 2u);

                amiom::Tensor vo_bf16_buf =
                    amiom::zeros(Shape{6u + vc.m * vc.n * sizeof(std::uint16_t) + 32u}, DataType::U8, dev);
                amiom::Tensor vo_bf16_v = vo_bf16_buf.view(6u, Shape{vc.m, vc.n}, DataType::BF16);
                amiom::ops::quant_gemm(vx_v, vw_v, vo_bf16_v);

                amiom::Tensor vo_f32_buf =
                    amiom::zeros(Shape{4u + vc.m * vc.n * sizeof(float) + 32u}, DataType::U8, dev);
                amiom::Tensor vo_f32_v = vo_f32_buf.view(4u, Shape{vc.m, vc.n}, DataType::F32);
                amiom::ops::quant_gemm(vx_v, vw_v, vo_f32_v);
                dev.compute_stream().synchronize();

                const double err_bf16 = relative_l2_error(tensor_to_f64(vo_bf16_v), vref);
                const double err_f32 = relative_l2_error(tensor_to_f64(vo_f32_v), vref);
                INFO(
                    "quant_gemm 2B-view dtype=" << amiom::dtype_name(vc.dt) << " M=" << vc.m << " N=" << vc.n
                                                << " K=" << vc.k << " err_bf16=" << err_bf16 << " err_f32=" << err_f32);
                CHECK(err_bf16 <= 2e-3);
                CHECK(err_f32 <= 2e-3);
            }
        }

        // Verify direct GpuQuantKernelOps::gemm validation via find_gpu_quant_kernel().
        {
            const GpuQuantKernelOps* q8_ops = find_gpu_quant_kernel(DataType::Q8_0);
            REQUIRE(q8_ops != nullptr);
            amiom::Tensor ok_x = amiom::zeros(Shape{2u, 64u}, DataType::BF16, dev);
            amiom::Tensor ok_w = amiom::zeros(Shape{16u, 64u}, DataType::Q8_0, dev);
            amiom::Tensor ok_o = amiom::zeros(Shape{2u, 16u}, DataType::BF16, dev);
            amiom::Tensor empty_t;
            amiom::Tensor bad_x_dtype = amiom::zeros(Shape{2u, 64u}, DataType::F32, dev);
            amiom::Tensor bad_w_dtype = amiom::zeros(Shape{16u, 256u}, DataType::IQ3_XXS, dev);
            amiom::Tensor bad_k_x = amiom::zeros(Shape{2u, 16u}, DataType::BF16, dev);
            amiom::Tensor bad_o_shape = amiom::zeros(Shape{2u, 8u}, DataType::BF16, dev);
            amiom::Tensor rank0_x = amiom::zeros(Shape{}, DataType::BF16, dev);

            CHECK_THROWS_AS(q8_ops->gemm(empty_t, ok_w, ok_o, nullptr, dev.compute_stream()), std::invalid_argument);
            CHECK_THROWS_AS(q8_ops->gemm(rank0_x, ok_w, ok_o, nullptr, dev.compute_stream()), std::invalid_argument);
            CHECK_THROWS_AS(
                q8_ops->gemm(bad_x_dtype, ok_w, ok_o, nullptr, dev.compute_stream()), std::invalid_argument);
            CHECK_THROWS_AS(
                q8_ops->gemm(
                    amiom::zeros(Shape{2u, 256u}, DataType::BF16, dev),
                    bad_w_dtype,
                    ok_o,
                    nullptr,
                    dev.compute_stream()),
                std::invalid_argument);
            CHECK_THROWS_AS(q8_ops->gemm(bad_k_x, ok_w, ok_o, nullptr, dev.compute_stream()), std::invalid_argument);
            CHECK_THROWS_AS(
                q8_ops->gemm(ok_x, ok_w, bad_o_shape, nullptr, dev.compute_stream()), std::invalid_argument);
        }

        // Verify end-to-end ScopedGpuKernel mock dispatch on device.
        {
            static int s_mock_gemm_calls = 0;
            s_mock_gemm_calls = 0;
            const GpuQuantKernelOps mock_ops{
                .gemm =
                    [](const amiom::Tensor&, const amiom::Tensor&, amiom::Tensor&, amiom::Tensor*, amiom::Stream&) {
                        ++s_mock_gemm_calls;
                    },
                .grouped_gemm = [](const amiom::Tensor&,
                                   const amiom::Tensor&,
                                   const amiom::Tensor&,
                                   amiom::Tensor&,
                                   amiom::Tensor*,
                                   amiom::Stream&) {},
                .fused_gate_up_swiglu = nullptr,
                .workspace_bytes = nullptr,
            };
            const ScopedGpuKernel guard(
                amiom::gguf::Type::Q4_0, KernelBinding{&mock_ops, kGpuQuantKernelAbiTag, "mock_device"});
            amiom::Tensor mx = amiom::zeros(Shape{2u, 64u}, DataType::BF16, dev);
            amiom::Tensor mw = amiom::zeros(Shape{16u, 64u}, DataType::Q4_0, dev);
            amiom::Tensor mo = amiom::zeros(Shape{2u, 16u}, DataType::BF16, dev);
            amiom::ops::quant_gemm(mx, mw, mo);
            CHECK(s_mock_gemm_calls == 1);
        }
    }

    TEST_CASE(
        "moe_ggml_global_sort_f32_and_slot_permutation: max_picks > 4096, F32 output, num_experts slice, and "
        "slot-order-independent reduction") {
        amiom::Device dev(0);

        // 1. Global counting-sort fallback (max_picks = 1025 * 4 = 4100 > 4096), DataType::F32 output
        //    (moe_ggml_reduce_ascending_kernel<false>), and params.num_experts < w1.shape()[0] weight slicing.
        {
            constexpr std::size_t kM = 1025u;
            constexpr std::size_t kTopK = 4u;
            constexpr std::size_t kDim = 256u;
            constexpr std::size_t kInter = 256u;
            constexpr std::size_t kAllocExperts = 4u;
            constexpr std::size_t kActiveExperts = 2u;
            constexpr float kLimit = 10.0f;

            SplitMix64 rng(0xF700u);
            const auto x_host = make_random_bf16(kM * kDim, rng, 0.75f);
            const auto w1_host = make_random_quant_bytes(DataType::IQ3_XXS, kAllocExperts * kInter, kDim, rng);
            const auto w3_host = make_random_quant_bytes(DataType::IQ3_XXS, kAllocExperts * kInter, kDim, rng);
            const auto w2_host = make_random_quant_bytes(DataType::Q8_0, kAllocExperts * kDim, kInter, rng);

            std::vector<std::int32_t> ids_host(kM * kTopK);
            std::vector<float> rw_host(kM * kTopK);
            for (std::size_t tok = 0u; tok < kM; ++tok) {
                for (std::size_t slot = 0u; slot < kTopK; ++slot) {
                    if (slot == 3u && (tok % 5u == 0u)) {
                        ids_host[tok * kTopK + slot] = -1;  // Exercise global scatter skipped-pick branch.
                    } else if (slot == 2u && (tok % 7u == 0u)) {
                        // Valid for w1.shape()[0]=4, but >= params.num_experts=2: must be ignored!
                        ids_host[tok * kTopK + slot] = 2;
                    } else {
                        ids_host[tok * kTopK + slot] = static_cast<std::int32_t>((tok + slot) % kActiveExperts);
                    }
                    rw_host[tok * kTopK + slot] = rng.uniform(0.15f, 0.85f);
                }
            }

            const amiom::Tensor x_dev =
                amiom::Tensor::from_vector<std::uint16_t>(x_host, Shape{kM, kDim}, DataType::BF16, dev);
            const amiom::Tensor w1_dev = amiom::Tensor::from_vector<std::uint8_t>(
                w1_host, Shape{kAllocExperts, kInter, kDim}, DataType::IQ3_XXS, dev);
            const amiom::Tensor w3_dev = amiom::Tensor::from_vector<std::uint8_t>(
                w3_host, Shape{kAllocExperts, kInter, kDim}, DataType::IQ3_XXS, dev);
            const amiom::Tensor w2_dev = amiom::Tensor::from_vector<std::uint8_t>(
                w2_host, Shape{kAllocExperts, kDim, kInter}, DataType::Q8_0, dev);
            const amiom::Tensor ids_dev =
                amiom::Tensor::from_vector<std::int32_t>(ids_host, Shape{kM, kTopK}, DataType::I32, dev);
            const amiom::Tensor rw_dev =
                amiom::Tensor::from_vector<float>(rw_host, Shape{kM, kTopK}, DataType::F32, dev);

            const std::size_t ws_bytes = amiom::ops::moe_ggml_workspace_bytes(
                DataType::IQ3_XXS, DataType::IQ3_XXS, DataType::Q8_0, kM, kTopK, kDim, kInter, kActiveExperts);
            amiom::Tensor ws_dev = amiom::create_device_tensor(Shape{ws_bytes}, DataType::U8, dev);
            amiom::Tensor out1_f32 = amiom::zeros(Shape{kM, kDim}, DataType::F32, dev);
            amiom::Tensor out2_f32 = amiom::zeros(Shape{kM, kDim}, DataType::F32, dev);

            amiom::ops::MoeGgmlParams params;
            params.swiglu_limit = kLimit;
            params.num_experts = kActiveExperts;

            amiom::ops::moe_ggml(x_dev, w1_dev, w3_dev, w2_dev, ids_dev, rw_dev, out1_f32, ws_dev, params);
            amiom::ops::moe_ggml(x_dev, w1_dev, w3_dev, w2_dev, ids_dev, rw_dev, out2_f32, ws_dev, params);
            dev.compute_stream().synchronize();

            const auto got1 = out1_f32.to_vector<float>();
            const auto got2 = out2_f32.to_vector<float>();
            REQUIRE(got1.size() == got2.size());
            CHECK(std::memcmp(got1.data(), got2.data(), got1.size() * sizeof(float)) == 0);

            // Verify a deterministic subset covering head, strided middle, and tail tokens against fp64 reference.
            std::vector<std::size_t> check_toks;
            check_toks.reserve(8u + kM / 64u + 8u);
            for (std::size_t t = 0u; t < 8u; ++t) {
                check_toks.push_back(t);
            }
            for (std::size_t t = 64u; t < kM - 8u; t += 64u) {
                check_toks.push_back(t);
            }
            for (std::size_t t = kM - 8u; t < kM; ++t) {
                check_toks.push_back(t);
            }

            const std::size_t sub_m = check_toks.size();
            std::vector<std::uint16_t> sub_x(sub_m * kDim);
            std::vector<std::int32_t> sub_ids(sub_m * kTopK);
            std::vector<float> sub_rw(sub_m * kTopK);
            std::vector<double> got_sub(sub_m * kDim);
            for (std::size_t i = 0u; i < sub_m; ++i) {
                const std::size_t tok = check_toks[i];
                std::copy_n(x_host.data() + tok * kDim, kDim, sub_x.data() + i * kDim);
                std::copy_n(ids_host.data() + tok * kTopK, kTopK, sub_ids.data() + i * kTopK);
                std::copy_n(rw_host.data() + tok * kTopK, kTopK, sub_rw.data() + i * kTopK);
                for (std::size_t d = 0u; d < kDim; ++d) {
                    got_sub[i * kDim + d] = static_cast<double>(got1[tok * kDim + d]);
                }
            }
            const auto ref_sub = ref_moe_ggml_fp64(
                sub_x,
                DataType::IQ3_XXS,
                w1_host,
                DataType::IQ3_XXS,
                w3_host,
                DataType::Q8_0,
                w2_host,
                sub_ids,
                sub_rw,
                sub_m,
                sub_m,
                kTopK,
                kDim,
                kInter,
                kActiveExperts,
                kLimit);
            const double err = relative_l2_error(got_sub, ref_sub);
            INFO("moe_ggml global-sort F32 num_experts slice err=" << err);
            CHECK(err <= 2e-3);
        }

        // 2. Permuting (expert_ids, router_weights) slot order per token must produce bit-identical outputs
        //    (verifies ascending-expert_id deterministic reduction on both decode M=1 and prefill/WMMA M=24,
        //    and on both BF16 and F32 outputs).
        {
            struct PermCase {
                std::size_t m;
                std::size_t top_k;
                std::size_t num_experts;
                DataType out_dt;
                std::uint64_t seed;
            };
            constexpr std::array<PermCase, 3> kPermCases = {{
                {1u, 6u, 8u, DataType::BF16, 0xF801u},
                {24u, 4u, 6u, DataType::BF16, 0xF802u},
                {24u, 4u, 6u, DataType::F32, 0xF803u},
            }};
            constexpr std::size_t kDim = 256u;
            constexpr std::size_t kInter = 256u;
            constexpr float kLimit = 10.0f;

            for (const PermCase& pc : kPermCases) {
                SplitMix64 rng(pc.seed);
                const auto x_host = make_random_bf16(pc.m * kDim, rng, 1.0f);
                const auto w1_host = make_random_quant_bytes(DataType::IQ2_S, pc.num_experts * kInter, kDim, rng);
                const auto w3_host = make_random_quant_bytes(DataType::IQ2_S, pc.num_experts * kInter, kDim, rng);
                const auto w2_host = make_random_quant_bytes(DataType::Q3_K, pc.num_experts * kDim, kInter, rng);

                // Generate distinct expert IDs per token (with one -1 skipped pick on odd tokens) in scrambled order,
                // then construct a permuted copy that moves (expert_id, router_weight) pairs across slots.
                std::vector<std::int32_t> ids_orig(pc.m * pc.top_k);
                std::vector<float> rw_orig(pc.m * pc.top_k);
                std::vector<std::int32_t> ids_perm(pc.m * pc.top_k);
                std::vector<float> rw_perm(pc.m * pc.top_k);

                std::vector<std::int32_t> pool(pc.num_experts);
                std::iota(pool.begin(), pool.end(), 0);
                for (std::size_t tok = 0u; tok < pc.m; ++tok) {
                    // Fisher-Yates shuffle with deterministic rng to pick distinct experts per token.
                    for (std::size_t i = pc.num_experts; i > 1u; --i) {
                        const std::size_t j = static_cast<std::size_t>(rng.next_u64() % i);
                        std::swap(pool[i - 1u], pool[j]);
                    }
                    for (std::size_t s = 0u; s < pc.top_k; ++s) {
                        // Force expert 0 onto slot 0 for most tokens when M=24 so WMMA buckets are exercised.
                        ids_orig[tok * pc.top_k + s] = (s == pc.top_k - 1u && (tok % 3u == 1u)) ? -1 : pool[s];
                        rw_orig[tok * pc.top_k + s] = rng.uniform(0.15f, 0.85f);
                    }
                    // Ensure at least one hot expert (> 16 rows) when M >= 20 while keeping distinct IDs per token.
                    if (pc.m >= 20u) {
                        bool has_e0 = false;
                        for (std::size_t s = 0u; s < pc.top_k; ++s) {
                            if (ids_orig[tok * pc.top_k + s] == 0) {
                                has_e0 = true;
                                break;
                            }
                        }
                        if (!has_e0) {
                            ids_orig[tok * pc.top_k + 0u] = 0;
                        }
                    }
                    // Permute slots (reverse + cyclic shift by tok % top_k).
                    const std::size_t shift = (tok + 1u) % pc.top_k;
                    for (std::size_t s = 0u; s < pc.top_k; ++s) {
                        const std::size_t src_s = (pc.top_k - 1u - s + shift) % pc.top_k;
                        ids_perm[tok * pc.top_k + s] = ids_orig[tok * pc.top_k + src_s];
                        rw_perm[tok * pc.top_k + s] = rw_orig[tok * pc.top_k + src_s];
                    }
                }

                const amiom::Tensor x_dev =
                    amiom::Tensor::from_vector<std::uint16_t>(x_host, Shape{pc.m, kDim}, DataType::BF16, dev);
                const amiom::Tensor w1_dev = amiom::Tensor::from_vector<std::uint8_t>(
                    w1_host, Shape{pc.num_experts, kInter, kDim}, DataType::IQ2_S, dev);
                const amiom::Tensor w3_dev = amiom::Tensor::from_vector<std::uint8_t>(
                    w3_host, Shape{pc.num_experts, kInter, kDim}, DataType::IQ2_S, dev);
                const amiom::Tensor w2_dev = amiom::Tensor::from_vector<std::uint8_t>(
                    w2_host, Shape{pc.num_experts, kDim, kInter}, DataType::Q3_K, dev);
                const amiom::Tensor ids_a =
                    amiom::Tensor::from_vector<std::int32_t>(ids_orig, Shape{pc.m, pc.top_k}, DataType::I32, dev);
                const amiom::Tensor rw_a =
                    amiom::Tensor::from_vector<float>(rw_orig, Shape{pc.m, pc.top_k}, DataType::F32, dev);
                const amiom::Tensor ids_b =
                    amiom::Tensor::from_vector<std::int32_t>(ids_perm, Shape{pc.m, pc.top_k}, DataType::I32, dev);
                const amiom::Tensor rw_b =
                    amiom::Tensor::from_vector<float>(rw_perm, Shape{pc.m, pc.top_k}, DataType::F32, dev);

                const std::size_t ws_bytes = amiom::ops::moe_ggml_workspace_bytes(
                    DataType::IQ2_S, DataType::IQ2_S, DataType::Q3_K, pc.m, pc.top_k, kDim, kInter, pc.num_experts);
                amiom::Tensor ws_dev = amiom::create_device_tensor(Shape{ws_bytes}, DataType::U8, dev);
                amiom::Tensor out_a = amiom::zeros(Shape{pc.m, kDim}, pc.out_dt, dev);
                amiom::Tensor out_b = amiom::zeros(Shape{pc.m, kDim}, pc.out_dt, dev);

                amiom::ops::MoeGgmlParams params;
                params.swiglu_limit = kLimit;

                amiom::ops::moe_ggml(x_dev, w1_dev, w3_dev, w2_dev, ids_a, rw_a, out_a, ws_dev, params);
                amiom::ops::moe_ggml(x_dev, w1_dev, w3_dev, w2_dev, ids_b, rw_b, out_b, ws_dev, params);
                dev.compute_stream().synchronize();

                if (pc.out_dt == DataType::BF16) {
                    CHECK(out_a.to_vector<std::uint16_t>() == out_b.to_vector<std::uint16_t>());
                } else {
                    const auto fa = out_a.to_vector<float>();
                    const auto fb = out_b.to_vector<float>();
                    REQUIRE(fa.size() == fb.size());
                    CHECK(std::memcmp(fa.data(), fb.data(), fa.size() * sizeof(float)) == 0);
                }

                const auto ref = ref_moe_ggml_fp64(
                    x_host,
                    DataType::IQ2_S,
                    w1_host,
                    DataType::IQ2_S,
                    w3_host,
                    DataType::Q3_K,
                    w2_host,
                    ids_orig,
                    rw_orig,
                    pc.m,
                    pc.m,
                    pc.top_k,
                    kDim,
                    kInter,
                    pc.num_experts,
                    kLimit);
                const double err = relative_l2_error(tensor_to_f64(out_a), ref);
                INFO("moe_ggml slot-perm M=" << pc.m << " out=" << amiom::dtype_name(pc.out_dt) << " err=" << err);
                CHECK(err <= 2e-3);
            }
        }
    }
}
