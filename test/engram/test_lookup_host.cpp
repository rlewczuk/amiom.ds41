// SPDX-License-Identifier: Apache-2.0

// Unit tests for amiom::BFloat16, Hasher/SessionHashers, dequantize_e4m3, and GGML Q8_0 / Q6_K / Q5_K / IQ4_NL / BF16
// dequantization using hand-constructed literal blocks and independent encode->decode round-trips.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/engram/lookup.hpp"
#include "amiom/engram/policy.hpp"

using namespace amiom::engram;
using amiom::BFloat16;
using amiom::dense::Logits;
using amiom::dense::Mode;
using amiom::dense::Step;
using amiom::gguf::Type;

namespace {

double e4m3_fp64(unsigned c) {
    const unsigned s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const double v = std::ldexp(e ? 1.0 + m / 8.0 : m / 8.0, e ? static_cast<int>(e) - 7 : -6);
    return s ? -v : v;
}

double fp16_to_fp64(std::uint16_t h) {
    const bool neg = (h & 0x8000u) != 0;
    const int exp = (h >> 10) & 0x1F;
    const int mant = h & 0x03FF;
    double val = 0.0;
    if (exp == 0) {
        val = std::ldexp(static_cast<double>(mant), -24);
    } else if (exp == 31) {
        val = mant == 0 ? std::numeric_limits<double>::infinity() : std::numeric_limits<double>::quiet_NaN();
    } else {
        val = std::ldexp(1.0 + static_cast<double>(mant) / 1024.0, exp - 15);
    }
    return neg ? -val : val;
}

// Converts a double in normal/zero range to IEEE-754 fp16 (round-to-nearest).
std::uint16_t fp64_to_fp16(double x) {
    if (x == 0.0) {
        return std::signbit(x) ? 0x8000u : 0x0000u;
    }
    const std::uint16_t sign = x < 0.0 ? 0x8000u : 0x0000u;
    const double ax = std::abs(x);
    int e = 0;
    double m = std::frexp(ax, &e);  // ax = m * 2^e, m in [0.5, 1)
    int biased = e - 1 + 15;
    if (biased <= 0) {
        return sign;
    }
    if (biased >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7BFFu);
    }
    int mant = static_cast<int>(std::llround((m * 2.0 - 1.0) * 1024.0));
    if (mant == 1024) {
        mant = 0;
        ++biased;
    }
    return static_cast<std::uint16_t>(sign | (biased << 10) | (mant & 0x3FF));
}

// 1 ULP of bf16 at value x.
double bf16_ulp(double x) {
    const double ax = std::abs(x);
    if (ax == 0.0) {
        return std::ldexp(1.0, -133);
    }
    int e = 0;
    (void)std::frexp(ax, &e);
    return std::ldexp(1.0, std::max(e - 8, -133));
}

HashTables make_test_tables() {
    HashTables h{};
    h.token_map.resize(64);
    for (int i = 0; i < 64; ++i) {
        h.token_map[i] = i * 5 + 3;
    }
    h.pad_id = h.token_map[2];
    const std::array<int, 2> layers{1, 14};
    for (int t = 0; t < kEngramLayers; ++t) {
        h.tables[t].layer = layers[t];
        h.tables[t].rows = 1000;
        for (int c = 0; c < kColumns; ++c) {
            h.tables[t].primes[c] = 31 + c * 2 + t * 5;
            h.tables[t].offsets[c] = static_cast<std::int64_t>(c) * 17;
        }
        for (int m = 0; m < kMultipliers; ++m) {
            h.tables[t].multipliers[m] = 1009LL * (m + 1) + t * 37LL;
        }
    }
    return h;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("bf16: RNE rounding, round-trip, and quiet NaN preservation") {
        // Exact BF16 values (<= 7 mantissa bits) round-trip cleanly.
        for (const float v :
             {0.0f,
              -0.0f,
              1.0f,
              -1.0f,
              1.5f,
              -3.25f,
              65280.0f,
              std::numeric_limits<float>::infinity(),
              -std::numeric_limits<float>::infinity()}) {
            const BFloat16 b = BFloat16::from_float_rne(v);
            CHECK(std::bit_cast<std::uint32_t>(b.to_float()) == std::bit_cast<std::uint32_t>(v));
        }
        CHECK(BFloat16::from_float_rne(65504.0f).to_float() == 65536.0f);

        // Tie-to-even: halfway between 1.0 (0x3F80) and 1.0 + 2^-7 (0x3F81) rounds to even (0x3F80);
        // halfway between 0x3F81 and 0x3F82 rounds up to even (0x3F82).
        const float tie_even_down = std::bit_cast<float>(0x3F808000u);
        const float tie_even_up = std::bit_cast<float>(0x3F818000u);
        const float above_half = std::bit_cast<float>(0x3F808001u);
        CHECK(BFloat16::from_float_rne(tie_even_down).bits == 0x3F80u);
        CHECK(BFloat16::from_float_rne(tie_even_up).bits == 0x3F82u);
        CHECK(BFloat16::from_float_rne(above_half).bits == 0x3F81u);

        // Quiet NaNs and signaling NaNs (including payload 0x7FFFFFFF which would carry into Inf!) stay quiet NaNs.
        for (const std::uint32_t nan_bits : {0x7FC00000u, 0x7F800001u, 0x7FFFFFFFu, 0xFFC00000u, 0xFFFFFFFFu}) {
            const float f = std::bit_cast<float>(nan_bits);
            const BFloat16 b = BFloat16::from_float_rne(f);
            CHECK(std::isnan(b.to_float()));
            CHECK((b.bits & 0x0040u) != 0);  // quiet bit set
        }
    }

    TEST_CASE("engram hasher: split-invariance, reset, seed, and SessionHashers isolation") {
        const HashPolicy policy(make_test_tables());
        const std::vector<std::int32_t> seq{5, 12, 3, 27, 9, 41, 18, 2, 60, 11};

        Hasher whole(policy);
        const auto expected = whole.hash(Step{Mode::Prefill, seq, 0, Logits::None});

        // Any step split matches the single-pass hash.
        Hasher stepped(policy);
        std::vector<std::uint32_t> got;
        for (std::size_t pos = 0; pos < seq.size();) {
            const std::size_t n = std::min<std::size_t>(pos % 3 + 1, seq.size() - pos);
            const auto part = stepped.hash(
                Step{
                    n == 1 ? Mode::Decode : Mode::Prefill,
                    std::span(seq).subspan(pos, n),
                    static_cast<std::int64_t>(pos),
                    Logits::None});
            got.insert(got.end(), part.begin(), part.end());
            pos += n;
        }
        CHECK(got == expected);

        // seed(R, tail) reproduces the suffix identically.
        Hasher seeded(policy);
        const std::int64_t R = 5;
        seeded.seed(R, std::span(seq).subspan(R - kHistory, kHistory));
        CHECK(seeded.next_position() == R);
        const auto suffix = seeded.hash(Step{Mode::Prefill, std::span(seq).subspan(R), R, Logits::None});
        const std::size_t stride = static_cast<std::size_t>(kEngramLayers) * static_cast<std::size_t>(kColumns);
        CHECK(std::equal(suffix.begin(), suffix.end(), expected.begin() + static_cast<std::ptrdiff_t>(R * stride)));

        // reset() restarts at 0; wrong start_pos or out-of-range token throws without mutating state.
        seeded.reset();
        CHECK(seeded.next_position() == 0);
        CHECK_THROWS_AS(
            seeded.hash(Step{Mode::Decode, std::span(seq).first(1), 2, Logits::None}), std::invalid_argument);
        const std::vector<std::int32_t> bad_tok{999};
        CHECK_THROWS_AS(seeded.hash(Step{Mode::Decode, bad_tok, 0, Logits::None}), std::out_of_range);

        // SessionHashers handles interleaved multi-session steps independently.
        SessionHashers sh(policy);
        const std::vector<std::int32_t> seq_b{20, 21, 22, 23};
        Hasher h_b(policy);
        const auto expected_b = h_b.hash(Step{Mode::Prefill, seq_b, 0, Logits::None});

        const std::vector<std::int32_t> mix_tok{seq[0], seq[1], seq_b[0], seq_b[1], seq_b[2]};
        const std::vector<std::int32_t> mix_ses{1, 1, 4, 4, 4};
        const std::vector<std::int64_t> mix_pos{0, 1, 0, 1, 2};
        const std::vector<Mode> mix_mod{Mode::Prefill, Mode::Prefill, Mode::Prefill, Mode::Prefill, Mode::Prefill};
        const auto mix_out = sh.hash(
            Step{
                .mode = Mode::Prefill,
                .tokens = mix_tok,
                .start_pos = 0,
                .logits = Logits::None,
                .sessions = mix_ses,
                .positions = mix_pos,
                .modes = mix_mod});
        CHECK(std::equal(mix_out.begin(), mix_out.begin() + static_cast<std::ptrdiff_t>(2 * stride), expected.begin()));
        CHECK(std::equal(mix_out.begin() + static_cast<std::ptrdiff_t>(2 * stride), mix_out.end(), expected_b.begin()));

        // Reset and seed by session.
        sh.reset(4);
        sh.seed(4, 2, std::span(seq_b).first(2));
        const std::vector<std::int32_t> s4_tok{seq_b[2], seq_b[3]};
        const std::vector<std::int32_t> s4_ses{4, 4};
        const std::vector<std::int64_t> s4_pos{2, 3};
        const std::vector<Mode> s4_mod{Mode::Prefill, Mode::Prefill};
        const auto s4_out = sh.hash(Step{Mode::Prefill, s4_tok, 2, Logits::None, s4_ses, s4_pos, s4_mod});
        CHECK(std::equal(s4_out.begin(), s4_out.end(), expected_b.begin() + static_cast<std::ptrdiff_t>(2 * stride)));
    }

    TEST_CASE("engram dequant: dequantize_e4m3 matches fp64 ldexp reference bit-for-bit") {
        std::vector<std::byte> row(kRowBytes);
        for (int c = 0; c < 256; ++c) {
            row[c] = static_cast<std::byte>(c);
        }
        const std::array<std::uint8_t, 8> scales{120, 127, 128, 135, 110, 126, 130, 255};
        for (int b = 0; b < 8; ++b) {
            row[256 + b] = static_cast<std::byte>(scales[b]);
        }
        std::vector<BFloat16> out(kRowValues);
        dequantize_e4m3(row, out);

        for (int b = 0; b < 8; ++b) {
            for (int i = 0; i < 32; ++i) {
                const int idx = b * 32 + i;
                const bool is_nan = (idx & 0x7F) == 0x7F || scales[b] == 255;
                if (is_nan) {
                    CHECK(std::isnan(out[idx].to_float()));
                } else {
                    const double ref = e4m3_fp64(static_cast<unsigned>(idx)) * std::ldexp(1.0, scales[b] - 127);
                    CHECK(std::abs(static_cast<double>(out[idx].to_float()) - ref) <= bf16_ulp(ref));
                }
            }
        }
    }

    TEST_CASE("engram dequant: GGML Q8_0, Q6_K, Q5_K, IQ4_NL, and BF16 literal blocks and encode-decode round-trips") {
        // 1) Q8_0: 8 blocks x 34 B = 272 B
        {
            std::vector<std::byte> raw(272);
            std::array<double, kRowValues> ref{};
            std::mt19937 rng(42);
            for (int b = 0; b < 8; ++b) {
                const std::uint16_t d16 = fp64_to_fp16(0.05 * (b + 1));
                const double d = fp16_to_fp64(d16);
                std::memcpy(raw.data() + static_cast<std::ptrdiff_t>(b) * 34, &d16, 2);
                for (int i = 0; i < 32; ++i) {
                    const auto q = static_cast<std::int8_t>(static_cast<int>(rng() % 255) - 127);
                    raw[b * 34 + 2 + i] = static_cast<std::byte>(static_cast<std::uint8_t>(q));
                    ref[b * 32 + i] = d * static_cast<double>(q);
                }
            }
            std::array<BFloat16, kRowValues> out{};
            dequantize_engram_row(Type::Q8_0, raw, out);
            for (int i = 0; i < kRowValues; ++i) {
                CHECK(std::abs(static_cast<double>(out[i].to_float()) - ref[i]) <= bf16_ulp(ref[i]));
            }
        }

        // 2) Q6_K: hand-constructed 210 B block with literal expected outputs across both halves, all 4 quadrants,
        //    low/high nibbles, all 4 qh bit pairs, positive/negative int8 scales, and -32/0/+31 quant edges.
        {
            std::vector<std::byte> raw(210, std::byte{0});
            const std::array<std::int8_t, 16> scales{1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16};
            for (int k = 0; k < 16; ++k) {
                raw[192 + k] = static_cast<std::byte>(static_cast<std::uint8_t>(scales[k]));
            }
            const std::uint16_t fp16_quarter = 0x3400u;  // exact 0.25
            std::memcpy(raw.data() + 208, &fp16_quarter, 2);

            // Half 0, l=0 (elems 0, 32, 64, 96): ql[0]=0xF5, ql[32]=0x00, qh[0]=0b10'11'00'10=0xB2
            raw[0] = std::byte{0xF5};
            raw[32] = std::byte{0x00};
            raw[128 + 0] = std::byte{0xB2};

            // Half 0, l=17 (elems 17, 49, 81, 113): ql[17]=0xC3, ql[49]=0x1A, qh[17]=0b00'11'10'01=0x39
            raw[17] = std::byte{0xC3};
            raw[49] = std::byte{0x1A};
            raw[128 + 17] = std::byte{0x39};

            // Half 1, l=0 (elems 128, 160, 192, 224): ql[64]=0x24, ql[96]=0xE8, qh[32]=0b11'10'01'10=0xE6
            raw[64] = std::byte{0x24};
            raw[96] = std::byte{0xE8};
            raw[128 + 32] = std::byte{0xE6};

            // Half 1, l=31 (elem 255): ql[127]=0x70, qh[63]=0b10'00'00'00=0x80
            raw[127] = std::byte{0x70};
            raw[128 + 63] = std::byte{0x80};

            std::array<BFloat16, kRowValues> out{};
            dequantize_engram_row(Type::Q6_K, raw, out);

            // Literal expected values (every product is exact in BF16):
            CHECK(out[0].to_float() == 1.25f);     // 0.25 * (+1) * (37 - 32)
            CHECK(out[32].to_float() == -24.0f);   // 0.25 * (+3) * (0 - 32)
            CHECK(out[64].to_float() == 38.75f);   // 0.25 * (+5) * (63 - 32)
            CHECK(out[96].to_float() == 0.0f);     // 0.25 * (+7) * (32 - 32)
            CHECK(out[17].to_float() == 6.5f);     // 0.25 * (-2) * (19 - 32)
            CHECK(out[49].to_float() == -10.0f);   // 0.25 * (-4) * (42 - 32)
            CHECK(out[81].to_float() == -42.0f);   // 0.25 * (-6) * (60 - 32)
            CHECK(out[113].to_float() == 62.0f);   // 0.25 * (-8) * (1 - 32)
            CHECK(out[128].to_float() == 9.0f);    // 0.25 * (+9) * (36 - 32)
            CHECK(out[160].to_float() == -22.0f);  // 0.25 * (+11) * (24 - 32)
            CHECK(out[192].to_float() == 6.5f);    // 0.25 * (+13) * (34 - 32)
            CHECK(out[224].to_float() == 112.5f);  // 0.25 * (+15) * (62 - 32)
            CHECK(out[255].to_float() == -28.0f);  // 0.25 * (-16) * (39 - 32)

            // All untouched indices have q = 0 (q - 32 = -32) -> exact -8 * scales[i / 16].
            for (int i = 0; i < kRowValues; ++i) {
                if (i == 0 || i == 32 || i == 64 || i == 96 || i == 17 || i == 49 || i == 81 || i == 113 || i == 128 ||
                    i == 160 || i == 192 || i == 224 || i == 255) {
                    continue;
                }
                CHECK(out[i].to_float() == static_cast<float>(-8 * scales[i / 16]));
            }
        }

        // 3) IQ4_NL: hand-constructed 144 B (8 x 18 B) blocks with literal expected outputs covering all 16 LUT
        //    entries, low/high nibbles, positive and negative fp16 scales.
        {
            std::vector<std::byte> raw(144, std::byte{0});
            const std::uint16_t fp16_one = 0x3C00u;       // +1.0
            const std::uint16_t fp16_neg_half = 0xB800u;  // -0.5
            std::memcpy(raw.data() + std::ptrdiff_t{0} * 18, &fp16_one, 2);
            std::memcpy(raw.data() + std::ptrdiff_t{7} * 18, &fp16_neg_half, 2);

            // Block 0 (d = +1.0): encode all 16 LUT indices across qs[0..7] (lo=j, hi=8+j) plus qs[15]=0xC3.
            for (int j = 0; j < 8; ++j) {
                raw[2 + j] = static_cast<std::byte>(static_cast<std::uint8_t>(j | ((8 + j) << 4)));
            }
            raw[2 + 15] = std::byte{0xC3};  // lo=3 (-65), hi=12 (+53)
            // Block 7 (d = -0.5): qs[0]=0x91 (lo=1 -> -104, hi=9 -> +13).
            raw[7 * 18 + 2 + 0] = std::byte{0x91};

            std::array<BFloat16, kRowValues> out{};
            dequantize_engram_row(Type::IQ4_NL, raw, out);

            const std::array<float, 16> kExpectedLut{
                -127.0f,
                -104.0f,
                -83.0f,
                -65.0f,
                -49.0f,
                -35.0f,
                -22.0f,
                -10.0f,
                1.0f,
                13.0f,
                25.0f,
                38.0f,
                53.0f,
                69.0f,
                89.0f,
                113.0f};
            for (int j = 0; j < 8; ++j) {
                CHECK(out[j].to_float() == kExpectedLut[j]);
                CHECK(out[16 + j].to_float() == kExpectedLut[8 + j]);
            }
            CHECK(out[15].to_float() == -65.0f);
            CHECK(out[31].to_float() == 53.0f);
            CHECK(out[224].to_float() == 52.0f);  // -0.5 * (-104)
            CHECK(out[240].to_float() == -6.5f);  // -0.5 * (+13)
        }

        // 4) Q5_K: hand-constructed 176 B block with literal expected outputs covering j<4 and j>=4 6-bit scale/min
        //    unpacking, all 8 qh bit positions, and low/high qs nibbles.
        {
            std::vector<std::byte> raw(176, std::byte{0});
            const std::uint16_t fp16_half = 0x3800u;     // d = 0.5
            const std::uint16_t fp16_quarter = 0x3400u;  // dmin = 0.25
            std::memcpy(raw.data() + 0, &fp16_half, 2);
            std::memcpy(raw.data() + 2, &fp16_quarter, 2);

            // scales[12] encoding sc={2,4,6,8,17,34,51,20} and m={1,3,5,7,18,35,52,21}:
            const std::array<std::uint8_t, 12> packed_scales{
                0x42, 0x84, 0xC6, 0x48, 0x41, 0x83, 0xC5, 0x47, 0x21, 0x32, 0x43, 0x54};
            for (int i = 0; i < 12; ++i) {
                raw[4 + i] = static_cast<std::byte>(packed_scales[i]);
            }

            // qh[32] at offset 16: l=0 sets odd-group high bits (0xAA), l=15 sets even-group high bits (0x55).
            raw[16 + 0] = std::byte{0xAA};
            raw[16 + 15] = std::byte{0x55};

            // qs[128] at offset 48:
            raw[48 + 0] = std::byte{0x35};    // g=0 l=0 (q=5),      g=1 l=0 (q=3+16=19)
            raw[48 + 32] = std::byte{0x02};   // g=2 l=0 (q=2),      g=3 l=0 (q=0+16=16)
            raw[48 + 64] = std::byte{0x11};   // g=4 l=0 (q=1),      g=5 l=0 (q=1+16=17)
            raw[48 + 96] = std::byte{0x01};   // g=6 l=0 (q=1),      g=7 l=0 (q=0+16=16)
            raw[48 + 15] = std::byte{0x2F};   // g=0 l=15 (q=15+16), g=1 l=15 (q=2)
            raw[48 + 47] = std::byte{0x41};   // g=2 l=15 (q=1+16),  g=3 l=15 (q=4)
            raw[48 + 79] = std::byte{0x00};   // g=4 l=15 (q=0+16),  g=5 l=15 (q=0)
            raw[48 + 111] = std::byte{0x10};  // g=6 l=15 (q=0+16),  g=7 l=15 (q=1)

            std::array<BFloat16, kRowValues> out{};
            dequantize_engram_row(Type::Q5_K, raw, out);

            CHECK(out[0].to_float() == 4.75f);     // 0.5*2*5 - 0.25*1
            CHECK(out[32].to_float() == 37.25f);   // 0.5*4*19 - 0.25*3
            CHECK(out[64].to_float() == 4.75f);    // 0.5*6*2 - 0.25*5
            CHECK(out[96].to_float() == 62.25f);   // 0.5*8*16 - 0.25*7
            CHECK(out[128].to_float() == 4.0f);    // 0.5*17*1 - 0.25*18
            CHECK(out[160].to_float() == 280.0f);  // rne_bf16(0.5*34*17 - 0.25*35 = 280.25)
            CHECK(out[192].to_float() == 12.5f);   // 0.5*51*1 - 0.25*52
            CHECK(out[224].to_float() == 155.0f);  // rne_bf16(0.5*20*16 - 0.25*21 = 154.75)

            CHECK(out[15].to_float() == 30.75f);   // 0.5*2*31 - 0.25*1 (max 5-bit quant)
            CHECK(out[47].to_float() == 3.25f);    // 0.5*4*2 - 0.25*3
            CHECK(out[79].to_float() == 49.75f);   // 0.5*6*17 - 0.25*5
            CHECK(out[111].to_float() == 14.25f);  // 0.5*8*4 - 0.25*7
            CHECK(out[143].to_float() == 132.0f);  // rne_bf16(0.5*17*16 - 0.25*18 = 131.5, tie-to-even)
            CHECK(out[175].to_float() == -8.75f);  // 0.5*34*0 - 0.25*35
            CHECK(out[207].to_float() == 396.0f);  // rne_bf16(0.5*51*16 - 0.25*52 = 395.0, tie-to-even)
            CHECK(out[239].to_float() == 4.75f);   // 0.5*20*1 - 0.25*21

            // Untouched elements have q = 0 -> exact -0.25 * m[g].
            const std::array<float, 8> kNegMins{-0.25f, -0.75f, -1.25f, -1.75f, -4.5f, -8.75f, -13.0f, -5.25f};
            for (int g = 0; g < 8; ++g) {
                CHECK(out[g * 32 + 1].to_float() == kNegMins[g]);
                CHECK(out[g * 32 + 31].to_float() == kNegMins[g]);
            }
        }

        // 5) BF16: exact 512 B pass-through preserving sign of zero, infinities, and quiet NaN bit patterns.
        {
            std::array<BFloat16, kRowValues> expected{};
            for (int i = 0; i < kRowValues; ++i) {
                expected[i] = BFloat16::from_float_rne(static_cast<float>(i - 128) * 0.25f);
            }
            expected[0] = BFloat16{0x0000u};  // +0.0
            expected[1] = BFloat16{0x8000u};  // -0.0
            expected[2] = BFloat16{0x7F80u};  // +Inf
            expected[3] = BFloat16{0xFF80u};  // -Inf
            expected[4] = BFloat16{0x7FC1u};  // quiet NaN with payload

            std::vector<std::byte> raw(static_cast<std::size_t>(kRowValues) * sizeof(BFloat16));
            std::memcpy(raw.data(), expected.data(), raw.size());
            std::array<BFloat16, kRowValues> out{};
            dequantize_engram_row(Type::BF16, raw, out);
            for (int i = 0; i < kRowValues; ++i) {
                CHECK(out[i].bits == expected[i].bits);
            }
        }

        // 6) Smooth-signal encode -> decode round-trip checks for Q8_0, Q6_K, Q5_K, and IQ4_NL.
        std::array<double, kRowValues> signal{};
        for (int i = 0; i < kRowValues; ++i) {
            signal[i] = std::sin(static_cast<double>(i) * 0.1) * 3.0 + 0.5;
        }
        const auto rel_l2 = [&](std::span<const BFloat16> got) {
            double num = 0.0, den = 0.0;
            for (int i = 0; i < kRowValues; ++i) {
                const double diff = static_cast<double>(got[i].to_float()) - signal[i];
                num += diff * diff;
                den += signal[i] * signal[i];
            }
            return std::sqrt(num / den);
        };

        // 6a) Q8_0 round-trip (<= 2e-2 relative).
        {
            std::vector<std::byte> raw(272);
            for (int b = 0; b < 8; ++b) {
                double amax = 0.0;
                for (int i = 0; i < 32; ++i) {
                    amax = std::max(amax, std::abs(signal[b * 32 + i]));
                }
                const std::uint16_t d16 = fp64_to_fp16(amax / 127.0);
                const double d_actual = fp16_to_fp64(d16);
                std::memcpy(raw.data() + static_cast<std::ptrdiff_t>(b) * 34, &d16, 2);
                for (int i = 0; i < 32; ++i) {
                    const int q = std::clamp(static_cast<int>(std::llround(signal[b * 32 + i] / d_actual)), -127, 127);
                    raw[b * 34 + 2 + i] =
                        static_cast<std::byte>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
                }
            }
            std::array<BFloat16, kRowValues> out{};
            dequantize_engram_row(Type::Q8_0, raw, out);
            CHECK(rel_l2(out) <= 2e-2);
        }

        // 6b) Q6_K round-trip (<= 2e-2 relative).
        {
            std::vector<std::byte> raw(210, std::byte{0});
            std::array<double, 16> sub_max{};
            double max_sub = 0.0;
            for (int sb = 0; sb < 16; ++sb) {
                for (int i = 0; i < 16; ++i) {
                    sub_max[sb] = std::max(sub_max[sb], std::abs(signal[sb * 16 + i]));
                }
                max_sub = std::max(max_sub, sub_max[sb]);
            }
            const std::uint16_t d16 = fp64_to_fp16(max_sub / (31.0 * 63.0));
            const double d_actual = fp16_to_fp64(d16);
            std::memcpy(raw.data() + 208, &d16, 2);

            std::array<int, 16> sc{};
            for (int sb = 0; sb < 16; ++sb) {
                sc[sb] = std::clamp(static_cast<int>(std::llround(sub_max[sb] / (31.0 * d_actual))), 1, 127);
                raw[192 + sb] = static_cast<std::byte>(static_cast<std::uint8_t>(static_cast<std::int8_t>(sc[sb])));
            }
            for (int i = 0; i < kRowValues; ++i) {
                const int sb = i / 16;
                const int q = std::clamp(static_cast<int>(std::llround(signal[i] / (d_actual * sc[sb]))) + 32, 0, 63);
                const int half = i / 128;
                const int rem = i % 128;
                const int quad = rem / 32;
                const int l = rem % 32;
                const int ql_idx = half * 64 + (quad & 1) * 32 + l;
                const int qh_idx = 128 + half * 32 + l;
                const auto lo4 = static_cast<std::uint8_t>(q & 0x0F);
                const auto hi2 = static_cast<std::uint8_t>((q >> 4) & 0x03);
                raw[ql_idx] |= static_cast<std::byte>(lo4 << (quad >= 2 ? 4 : 0));
                raw[qh_idx] |= static_cast<std::byte>(hi2 << (2 * quad));
            }
            std::array<BFloat16, kRowValues> out{};
            dequantize_engram_row(Type::Q6_K, raw, out);
            CHECK(rel_l2(out) <= 2e-2);
        }

        // 6c) Q5_K round-trip (<= 2e-2 relative).
        {
            std::vector<std::byte> raw(176, std::byte{0});
            std::array<double, 8> g_min{};
            std::array<double, 8> g_range{};
            double max_range = 0.0;
            double max_min = 0.0;
            for (int g = 0; g < 8; ++g) {
                double lo = signal[static_cast<std::size_t>(g) * 32u];
                double hi = signal[static_cast<std::size_t>(g) * 32u];
                for (int i = 1; i < 32; ++i) {
                    lo = std::min(lo, signal[g * 32 + i]);
                    hi = std::max(hi, signal[g * 32 + i]);
                }
                g_min[g] = std::max(0.0, -lo);
                g_range[g] = hi + g_min[g];
                max_range = std::max(max_range, g_range[g]);
                max_min = std::max(max_min, g_min[g]);
            }
            const std::uint16_t d16 = fp64_to_fp16(max_range / (31.0 * 63.0));
            const std::uint16_t dmin16 = fp64_to_fp16(max_min / 63.0);
            const double d_actual = fp16_to_fp64(d16);
            const double dmin_actual = fp16_to_fp64(dmin16);
            std::memcpy(raw.data() + 0, &d16, 2);
            std::memcpy(raw.data() + 2, &dmin16, 2);

            std::array<std::uint8_t, 8> sc{};
            std::array<std::uint8_t, 8> mn{};
            for (int g = 0; g < 8; ++g) {
                sc[g] = static_cast<std::uint8_t>(
                    std::clamp(static_cast<int>(std::llround(g_range[g] / (31.0 * d_actual))), 1, 63));
                mn[g] = static_cast<std::uint8_t>(
                    std::clamp(static_cast<int>(std::llround(g_min[g] / dmin_actual)), 0, 63));
            }
            for (int g = 0; g < 4; ++g) {
                raw[4 + g] = static_cast<std::byte>(sc[g] | ((sc[g + 4] >> 4) << 6));
                raw[4 + 4 + g] = static_cast<std::byte>(mn[g] | ((mn[g + 4] >> 4) << 6));
                raw[4 + 8 + g] = static_cast<std::byte>((sc[g + 4] & 0x0Fu) | ((mn[g + 4] & 0x0Fu) << 4));
            }
            for (int g = 0; g < 8; ++g) {
                const double scale = d_actual * sc[g];
                const double offset = dmin_actual * mn[g];
                for (int l = 0; l < 32; ++l) {
                    const int q =
                        std::clamp(static_cast<int>(std::llround((signal[g * 32 + l] + offset) / scale)), 0, 31);
                    const int chunk = g / 2;
                    const bool hi_nib = (g % 2) != 0;
                    raw[48 + chunk * 32 + l] |= static_cast<std::byte>((q & 0x0F) << (hi_nib ? 4 : 0));
                    if ((q & 16) != 0) {
                        raw[16 + l] |= static_cast<std::byte>(1u << g);
                    }
                }
            }
            std::array<BFloat16, kRowValues> out{};
            dequantize_engram_row(Type::Q5_K, raw, out);
            CHECK(rel_l2(out) <= 2e-2);
        }

        // 6d) IQ4_NL round-trip (4-bit nonlinear quant, <= 7e-2 relative).
        {
            constexpr std::array<double, 16> kLut{
                -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
            std::vector<std::byte> raw(144, std::byte{0});
            const auto nearest = [&](double scale, double x) {
                std::uint8_t best = 0;
                double best_err = std::abs(scale * kLut[0] - x);
                for (std::uint8_t k = 1; k < 16; ++k) {
                    const double err = std::abs(scale * kLut[k] - x);
                    if (err < best_err) {
                        best_err = err;
                        best = k;
                    }
                }
                return best;
            };
            for (int b = 0; b < 8; ++b) {
                double amax = 0.0;
                for (int i = 0; i < 32; ++i) {
                    amax = std::max(amax, std::abs(signal[b * 32 + i]));
                }
                double d_est = amax / 120.0;
                for (int iter = 0; iter < 2; ++iter) {
                    double xq = 0.0, qq = 0.0;
                    for (int i = 0; i < 32; ++i) {
                        const double x = signal[b * 32 + i];
                        const std::uint8_t best = nearest(d_est, x);
                        xq += x * kLut[best];
                        qq += kLut[best] * kLut[best];
                    }
                    if (qq > 0.0) {
                        d_est = xq / qq;
                    }
                }
                const std::uint16_t d16 = fp64_to_fp16(d_est);
                const double d_actual = fp16_to_fp64(d16);
                std::memcpy(raw.data() + static_cast<std::ptrdiff_t>(b) * 18, &d16, 2);
                for (int j = 0; j < 16; ++j) {
                    const std::uint8_t lo = nearest(d_actual, signal[b * 32 + j]);
                    const std::uint8_t hi = nearest(d_actual, signal[b * 32 + 16 + j]);
                    raw[b * 18 + 2 + j] = static_cast<std::byte>(lo | (hi << 4));
                }
            }
            std::array<BFloat16, kRowValues> out{};
            dequantize_engram_row(Type::IQ4_NL, raw, out);
            CHECK(rel_l2(out) <= 7e-2);
        }

        // 7) Error checks for unsupported type / bad sizes.
        std::array<BFloat16, kRowValues> out{};
        std::vector<std::byte> bad(10);
        CHECK_THROWS_AS(dequantize_engram_row(Type::MXFP4, bad, out), std::invalid_argument);
        CHECK_THROWS_AS(dequantize_engram_row(Type::Q8_0, bad, out), std::invalid_argument);
        CHECK_THROWS_AS(dequantize_engram_row(Type::Q6_K, bad, out), std::invalid_argument);
        CHECK_THROWS_AS(dequantize_engram_row(Type::Q5_K, bad, out), std::invalid_argument);
        CHECK_THROWS_AS(dequantize_engram_row(Type::IQ4_NL, bad, out), std::invalid_argument);
        CHECK_THROWS_AS(dequantize_engram_row(Type::BF16, bad, out), std::invalid_argument);
    }
}
