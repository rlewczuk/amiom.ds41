// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include "amiom/engram/policy.hpp"

namespace amiom::engram {

namespace {

constexpr std::size_t kBlock = 32;  // values per E8M0 scale

// Every E4M3fn code: 1 sign, 4 exponent (bias 7), 3 mantissa bits; S.1111.111 is NaN, there is no infinity.
const std::array<float, 256>& e4m3_table() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        for (unsigned c = 0; c < 256; ++c) {
            const unsigned e = (c >> 3) & 15, m = c & 7;
            float v = std::ldexp(e ? 1.0f + static_cast<float>(m) / 8 : static_cast<float>(m) / 8, e ? int(e) - 7 : -6);
            if ((c & 0x7F) == 0x7F) {
                v = std::numeric_limits<float>::quiet_NaN();
            }
            t[c] = c & 0x80 ? -v : v;
        }
        return t;
    }();
    return table;
}

// E8M0 e: 2^(e - 127), exact (e = 0 is a subnormal fp32); 255 is NaN.
const std::array<float, 256>& e8m0_table() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        for (int e = 0; e < 256; ++e) {
            t[e] = e == 255 ? std::numeric_limits<float>::quiet_NaN() : std::ldexp(1.0f, e - 127);
        }
        return t;
    }();
    return table;
}

// Exact IEEE-754 binary16 -> binary32 conversion.
float fp16_to_fp32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) {
            return std::bit_cast<float>(sign);
        }
        const float val = std::ldexp(static_cast<float>(mant), -24);
        return (sign != 0) ? -val : val;
    }
    if (exp == 31) {
        const std::uint32_t f = sign | 0x7F800000u | (mant << 13);
        return std::bit_cast<float>(f);
    }
    const std::uint32_t f = sign | ((exp + 112u) << 23) | (mant << 13);
    return std::bit_cast<float>(f);
}

std::uint16_t load_u16(const std::byte* p) noexcept {
    std::uint16_t v = 0;
    std::memcpy(&v, p, sizeof v);
    return v;
}

// Standard GGML IQ4_NL 4-bit nonlinear lookup table (ggml-quants.c kvalues_iq4nl).
constexpr std::array<std::int8_t, 16> kValuesIq4Nl{
    -127,
    -104,
    -83,
    -65,
    -49,
    -35,
    -22,
    -10,
    1,
    13,
    25,
    38,
    53,
    69,
    89,
    113,
};

void dequantize_q8_0(std::span<const std::byte> raw, std::span<BFloat16> out) {
    constexpr std::size_t kBlockBytes = 34;
    constexpr std::size_t kBlocks = kRowValues / 32;
    if (raw.size() != kBlocks * kBlockBytes) {
        throw std::invalid_argument(
            "dequantize_engram_row(Q8_0): expected " + std::to_string(kBlocks * kBlockBytes) + " B, got " +
            std::to_string(raw.size()));
    }
    for (std::size_t b = 0; b < kBlocks; ++b) {
        const std::byte* blk = raw.data() + b * kBlockBytes;
        const float d = fp16_to_fp32(load_u16(blk));
        const auto* qs = reinterpret_cast<const std::int8_t*>(blk + 2);
        for (std::size_t i = 0; i < 32; ++i) {
            out[b * 32 + i] = BFloat16::from_float_rne(d * static_cast<float>(qs[i]));
        }
    }
}

void dequantize_iq4_nl(std::span<const std::byte> raw, std::span<BFloat16> out) {
    constexpr std::size_t kBlockBytes = 18;
    constexpr std::size_t kBlocks = kRowValues / 32;
    if (raw.size() != kBlocks * kBlockBytes) {
        throw std::invalid_argument(
            "dequantize_engram_row(IQ4_NL): expected " + std::to_string(kBlocks * kBlockBytes) + " B, got " +
            std::to_string(raw.size()));
    }
    for (std::size_t b = 0; b < kBlocks; ++b) {
        const std::byte* blk = raw.data() + b * kBlockBytes;
        const float d = fp16_to_fp32(load_u16(blk));
        const auto* qs = reinterpret_cast<const std::uint8_t*>(blk + 2);
        for (std::size_t j = 0; j < 16; ++j) {
            const std::uint8_t byte = qs[j];
            out[b * 32 + j] = BFloat16::from_float_rne(d * static_cast<float>(kValuesIq4Nl[byte & 0x0Fu]));
            out[b * 32 + 16 + j] = BFloat16::from_float_rne(d * static_cast<float>(kValuesIq4Nl[byte >> 4]));
        }
    }
}

// Standard GGML block_q6_K (210 B -> 256 values): ql[128], qh[64], scales[16], fp16 d.
void dequantize_q6_k(std::span<const std::byte> raw, std::span<BFloat16> out) {
    constexpr std::size_t kBlockBytes = 210;
    if (raw.size() != kBlockBytes) {
        throw std::invalid_argument("dequantize_engram_row(Q6_K): expected 210 B, got " + std::to_string(raw.size()));
    }
    const auto* ql = reinterpret_cast<const std::uint8_t*>(raw.data());
    const auto* qh = reinterpret_cast<const std::uint8_t*>(raw.data() + 128);
    const auto* sc = reinterpret_cast<const std::int8_t*>(raw.data() + 192);
    const float d = fp16_to_fp32(load_u16(raw.data() + 208));

    BFloat16* y = out.data();
    for (int n = 0; n < kRowValues; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            y[l + 0] = BFloat16::from_float_rne(d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1));
            y[l + 32] = BFloat16::from_float_rne(d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2));
            y[l + 64] = BFloat16::from_float_rne(d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3));
            y[l + 96] = BFloat16::from_float_rne(d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4));
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

// Standard GGML block_q5_K (176 B -> 256 values): fp16 d, fp16 dmin, scales[12], qh[32], qs[128].
void dequantize_q5_k(std::span<const std::byte> raw, std::span<BFloat16> out) {
    constexpr std::size_t kBlockBytes = 176;
    if (raw.size() != kBlockBytes) {
        throw std::invalid_argument("dequantize_engram_row(Q5_K): expected 176 B, got " + std::to_string(raw.size()));
    }
    const float d = fp16_to_fp32(load_u16(raw.data()));
    const float dmin = fp16_to_fp32(load_u16(raw.data() + 2));
    const auto* scales = reinterpret_cast<const std::uint8_t*>(raw.data() + 4);
    const auto* qh = reinterpret_cast<const std::uint8_t*>(raw.data() + 16);
    const auto* ql = reinterpret_cast<const std::uint8_t*>(raw.data() + 48);

    const auto get_scale_min_k4 = [&](int j, std::uint8_t& sc, std::uint8_t& m) {
        if (j < 4) {
            sc = scales[j] & 63u;
            m = scales[j + 4] & 63u;
        } else {
            sc = static_cast<std::uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
            m = static_cast<std::uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
        }
    };

    BFloat16* y = out.data();
    int is = 0;
    std::uint8_t u1 = 1;
    std::uint8_t u2 = 2;
    for (int j = 0; j < kRowValues; j += 64) {
        std::uint8_t sc = 0;
        std::uint8_t m = 0;
        get_scale_min_k4(is + 0, sc, m);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = dmin * static_cast<float>(m);
        get_scale_min_k4(is + 1, sc, m);
        const float d2 = d * static_cast<float>(sc);
        const float m2 = dmin * static_cast<float>(m);
        for (int l = 0; l < 32; ++l) {
            const int q = static_cast<int>(ql[l] & 0x0Fu) + ((qh[l] & u1) != 0 ? 16 : 0);
            *y++ = BFloat16::from_float_rne(d1 * static_cast<float>(q) - m1);
        }
        for (int l = 0; l < 32; ++l) {
            const int q = static_cast<int>(ql[l] >> 4) + ((qh[l] & u2) != 0 ? 16 : 0);
            *y++ = BFloat16::from_float_rne(d2 * static_cast<float>(q) - m2);
        }
        ql += 32;
        is += 2;
        u1 = static_cast<std::uint8_t>(u1 << 2);
        u2 = static_cast<std::uint8_t>(u2 << 2);
    }
}

void dequantize_bf16(std::span<const std::byte> raw, std::span<BFloat16> out) {
    constexpr std::size_t kExpected = static_cast<std::size_t>(kRowValues) * sizeof(BFloat16);
    if (raw.size() != kExpected) {
        throw std::invalid_argument(
            "dequantize_engram_row(BF16): expected " + std::to_string(kExpected) + " B, got " +
            std::to_string(raw.size()));
    }
    std::memcpy(out.data(), raw.data(), kExpected);
}

}  // namespace

void dequantize_e4m3(std::span<const std::byte> row, std::span<BFloat16> out) {
    const std::size_t n = out.size();
    if (n % kBlock != 0 || row.size() != n + n / kBlock) {
        throw std::invalid_argument(
            "dequantize_e4m3: " + std::to_string(row.size()) + " B into " + std::to_string(n) +
            " values, not a multiple of 32 values with one scale per 32");
    }
    const auto& values = e4m3_table();
    const auto& scales = e8m0_table();
    for (std::size_t b = 0; b < n / kBlock; ++b) {
        const float scale = scales[std::to_integer<unsigned>(row[n + b])];
        for (std::size_t i = b * kBlock; i < (b + 1) * kBlock; ++i) {
            out[i] = BFloat16::from_float_rne(values[std::to_integer<unsigned>(row[i])] * scale);
        }
    }
}

void dequantize_engram_row(gguf::Type type, std::span<const std::byte> raw, std::span<BFloat16> out) {
    if (out.size() != static_cast<std::size_t>(kRowValues)) {
        throw std::invalid_argument(
            "dequantize_engram_row: expected " + std::to_string(kRowValues) + " output values, got " +
            std::to_string(out.size()));
    }
    switch (type) {
        case gguf::Type::I8: dequantize_e4m3(raw, out); return;
        case gguf::Type::Q8_0: dequantize_q8_0(raw, out); return;
        case gguf::Type::Q6_K: dequantize_q6_k(raw, out); return;
        case gguf::Type::IQ4_NL: dequantize_iq4_nl(raw, out); return;
        case gguf::Type::Q5_K: dequantize_q5_k(raw, out); return;
        case gguf::Type::BF16: dequantize_bf16(raw, out); return;
        default:
            throw std::invalid_argument(
                "dequantize_engram_row: unsupported type " + std::string(gguf::type_name(type)));
    }
}

}  // namespace amiom::engram
