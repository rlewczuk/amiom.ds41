// SPDX-License-Identifier: Apache-2.0
#include "host/decode.hpp"

#include <immintrin.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include "amiom/bf16.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "host/ggml/ggml-common.h"

namespace amiom::host::detail {
using gguf::Type;

bool supports_decode(Type type) noexcept {
    switch (type) {
        case Type::MXFP4:
        case Type::Q3_K:
        case Type::IQ2_XXS:
        case Type::IQ2_XS:
        case Type::IQ2_S:
        case Type::IQ3_XXS:
        case Type::IQ3_S: return true;
        default: return false;
    }
}

void round_decode_activation(bool mx, const float* x, float* out, int k) noexcept {
    if (!mx) {
        for (int i = 0; i < k; ++i) {
            out[i] = BFloat16::from_float_rne(x[i]).to_float();
        }
        return;
    }
    // E4M3 RNE with one E8M0 scale per 32 values. Keep the decoded value so the
    // power-of-two scale can be folded into x exactly before the lane dot.
    for (int b = 0; b < k; b += 32) {
        float peak = 1e-4f;
        for (int i = b; i < b + 32; ++i) {
            peak = std::max(peak, std::abs(x[i]));
        }
        const auto bits = std::bit_cast<std::uint32_t>(peak * (1.f / 448.f));
        const int scale = static_cast<int>(bits >> 23) - 127 + ((bits & 0x7fffffu) != 0u);
        for (int i = b; i < b + 32; ++i) {
            const int exponent = static_cast<int>((std::bit_cast<std::uint32_t>(x[i]) >> 23) & 255u) - 127;
            const int step = std::max(scale - 9, exponent - 3);
            const float unit = std::bit_cast<float>(static_cast<std::uint32_t>(step + 127) << 23);
            out[i] = std::nearbyint(x[i] / unit) * unit;
        }
    }
}

namespace {
using Byte = std::uint8_t;
template <typename T>
T load(const Byte* src) noexcept {
    T word;
    std::memcpy(&word, src, sizeof(word));
    return word;
}

float half_value(const Byte* src) noexcept { return _cvtsh_ss(load<std::uint16_t>(src)); }

void mx_dot(const Byte* w, const float* x, int k, float* lanes, bool single) noexcept {
    constexpr float value[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, 0, -.5f, -1, -1.5f, -2, -3, -4, -6};
    for (int b = 0; b < k / 32; ++b, w += 17, x += 32) {
        const float scale = std::bit_cast<float>(w[0] == 0 ? 0x400000u : static_cast<unsigned>(w[0]) << 23);
        for (int part = 0; part < 4; ++part) {
            // Single-row decode adds two dot4s. Multi-row decode uses one dot8.
            float lo = 0;
            for (int j = part * 4; j < part * 4 + 4; ++j) {
                lo = std::fma(value[w[1 + j] & 15], x[j], lo);
            }
            float sum = single ? 0 : lo;
            for (int j = part * 4; j < part * 4 + 4; ++j) {
                sum = std::fma(value[w[1 + j] >> 4], x[j + 16], sum);
            }
            if (single) {
                sum += lo;
            }
            auto& lane = lanes[(b % 8) * 4 + part];
            lane = std::fma(scale, sum, lane);
        }
    }
}

void q3_dot(const Byte* w, const float* x, int k, float* lanes) noexcept {
    for (int b = 0; b < k / 256; ++b, w += 110, x += 256) {
        const float d = half_value(w + 108);
        int scales[16];
        for (int i = 0; i < 16; ++i) {
            const int lo = (w[96 + i % 8] >> (4 * (i / 8))) & 15;
            const int hi = (w[104 + i % 4] >> (2 * (i / 4))) & 3;
            scales[i] = lo + 16 * hi - 32;
        }
        for (int lane = 0; lane < 32; ++lane) {
            float sum = 0;
            // Each half-block is a nested four-term FMA in reverse order.
            for (int j : {3, 2, 1, 0, 7, 6, 5, 4}) {
                const int packed = w[32 + 32 * (j / 4) + lane];
                const int q = ((packed >> (2 * (j % 4))) & 3) - ((w[lane] & (1 << j)) ? 0 : 4);
                const int i = 32 * j + lane;
                const int scale = scales[i / 16];
                sum = std::fma(static_cast<float>(scale * q), x[i], sum);
            }
            lanes[lane] = std::fma(d, sum, lanes[lane]);
        }
    }
}

// As in moe_ggml_decode, apply the group scale *after* eight signed grid values.
template <Type T, int Bytes>
void iq_dot(const Byte* w, const float* x, int k, float* lanes) noexcept {
    for (int b = 0; b < k / 256; ++b, w += Bytes, x += 256) {
        const float d = half_value(w);
        for (int lane = 0; lane < 32; ++lane) {
            const int group = lane / 4;
            const int sub = lane % 4;
            std::uint64_t grid;
            int signs;
            float scale;
            if constexpr (T == Type::IQ2_XXS || T == Type::IQ3_XXS) {
                constexpr bool three = T == Type::IQ3_XXS;
                const auto aux = load<std::uint32_t>(w + (three ? 66 + group * 4 : 6 + group * 8));
                scale = d * (.5f + static_cast<float>(aux >> 28)) * (three ? .5f : .25f);
                signs = ksigns_iq2xs[(aux >> (7 * sub)) & 127];
                if constexpr (three) {
                    grid = iq3xxs_grid[w[2 + 2 * lane]] | (std::uint64_t{iq3xxs_grid[w[3 + 2 * lane]]} << 32);
                } else {
                    grid = iq2xxs_grid[w[2 + group * 8 + sub]];
                }
            } else if constexpr (T == Type::IQ3_S) {
                const int hi = w[66 + group] >> (2 * sub);
                const int sc = (w[106 + group / 2] >> (4 * (group % 2))) & 15;
                grid = iq3s_grid[w[2 + 2 * lane] + 256 * (hi & 1)] |
                       (std::uint64_t{iq3s_grid[w[3 + 2 * lane] + 128 * (hi & 2)]} << 32);
                signs = w[74 + lane];
                scale = d * static_cast<float>(1 + 2 * sc);
            } else {
                const int sc = (w[Bytes - 8 + group] >> (4 * (sub / 2))) & 15;
                scale = d * (.5f + static_cast<float>(sc)) * .25f;
                if constexpr (T == Type::IQ2_S) {
                    grid = iq2s_grid[w[2 + lane] + 256 * ((w[66 + group] >> (2 * sub)) & 3)];
                    signs = w[34 + lane];
                } else {
                    const auto q = load<std::uint16_t>(w + 2 + std::ptrdiff_t{2} * lane);
                    grid = iq2xs_grid[q & 511];
                    signs = ksigns_iq2xs[q >> 9];
                }
            }
            float sum = 0;
            for (int j = 0; j < 8; ++j) {
                const float v = static_cast<float>((grid >> (8 * j)) & 255u);
                sum = std::fma((signs & (1 << j)) ? -v : v, x[static_cast<std::ptrdiff_t>(lane) * 8 + j], sum);
            }
            lanes[lane] = std::fma(scale, sum, lanes[lane]);
        }
    }
}
}  // namespace

float decode_dot(Type type, const std::byte* row, const float* x, int k, bool single) noexcept {
    const auto* w = reinterpret_cast<const Byte*>(row);
    float lanes[32]{};
    switch (type) {
        case Type::MXFP4: mx_dot(w, x, k, lanes, single); break;
        case Type::Q3_K: q3_dot(w, x, k, lanes); break;
        case Type::IQ2_XXS: iq_dot<Type::IQ2_XXS, 66>(w, x, k, lanes); break;
        case Type::IQ2_XS: iq_dot<Type::IQ2_XS, 74>(w, x, k, lanes); break;
        case Type::IQ2_S: iq_dot<Type::IQ2_S, 82>(w, x, k, lanes); break;
        case Type::IQ3_XXS: iq_dot<Type::IQ3_XXS, 98>(w, x, k, lanes); break;
        case Type::IQ3_S: iq_dot<Type::IQ3_S, 110>(w, x, k, lanes); break;
        default: std::terminate();
    }
    // Lane zero of the wave32 XOR butterfly.
    for (int stride = 16; stride; stride /= 2) {
        for (int i = 0; i < stride; ++i) {
            lanes[i] += lanes[i + stride];
        }
    }
    return lanes[0];
}
}  // namespace amiom::host::detail
