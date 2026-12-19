// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <doctest/doctest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace amiom::host::test_helpers {

inline std::uint64_t xorshift64(std::uint64_t& s) noexcept {
    s ^= s << 13U;
    s ^= s >> 7U;
    s ^= s << 17U;
    return s;
}

inline float fp16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
    std::uint32_t exp = (h >> 10U) & 0x1FU;
    std::uint32_t man = h & 0x3FFU;
    std::uint32_t bits = 0;
    if (exp == 0x1FU) {
        bits = sign | 0x7F800000U | (man << 13U);
    } else if (exp != 0) {
        bits = sign | ((exp + 112U) << 23U) | (man << 13U);
    } else if (man == 0) {
        bits = sign;
    } else {
        exp = 113U;
        while ((man & 0x400U) == 0) {
            man <<= 1U;
            --exp;
        }
        bits = sign | (exp << 23U) | ((man & 0x3FFU) << 13U);
    }
    float out = 0.0F;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline std::uint16_t f32_to_fp16(float f) noexcept {
    constexpr float kScaleToInf = 0x1.0p+112F;
    constexpr float kScaleToZero = 0x1.0p-110F;
    float base = (std::fabs(f) * kScaleToInf) * kScaleToZero;
    std::uint32_t w = 0;
    std::memcpy(&w, &f, sizeof(w));
    const std::uint32_t shl1_w = w + w;
    const std::uint32_t sign = w & 0x80000000U;
    std::uint32_t bias = shl1_w & 0xFF000000U;
    if (bias < 0x71000000U) {
        bias = 0x71000000U;
    }
    const std::uint32_t bias_bits = (bias >> 1U) + 0x07800000U;
    float bias_f = 0.0F;
    std::memcpy(&bias_f, &bias_bits, sizeof(bias_f));
    base += bias_f;
    std::uint32_t bits = 0;
    std::memcpy(&bits, &base, sizeof(bits));
    const std::uint32_t exp_bits = (bits >> 13U) & 0x00007C00U;
    const std::uint32_t mantissa_bits = bits & 0x00000FFFU;
    const std::uint32_t nonsign = exp_bits + mantissa_bits;
    return static_cast<std::uint16_t>((sign >> 16U) | (shl1_w > 0xFF000000U ? 0x7E00U : nonsign));
}

inline double rel_l2(const std::vector<float>& got, const std::vector<double>& ref) {
    REQUIRE(got.size() == ref.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return den == 0.0 ? std::sqrt(num) : std::sqrt(num / den);
}

inline double rel_l2_f32(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return den == 0.0 ? std::sqrt(num) : std::sqrt(num / den);
}

}  // namespace amiom::host::test_helpers
