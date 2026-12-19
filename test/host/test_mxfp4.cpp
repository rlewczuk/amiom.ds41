// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/host/quant_registry.hpp"
#include "amiom/loader/quant_format.hpp"
#include "host/mxfp4_avx2.hpp"
#include "host_test_helpers.hpp"

using amiom::QuantCapability;
using amiom::QuantFormatRegistry;
using amiom::gguf::Type;
using amiom::host::act_bytes;
using amiom::host::ActFormat;
using amiom::host::quantize_act_row;
using amiom::host::QuantMatmulArgs;
using amiom::host::QuantRegistry;
using amiom::host::test_helpers::fp16_to_f32;
using amiom::host::test_helpers::rel_l2;
using amiom::host::test_helpers::rel_l2_f32;
using amiom::host::test_helpers::xorshift64;

namespace {

constexpr std::array<double, 16> kRefE2M1 = {
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
};

struct BlockMxfp4 {
    std::uint8_t e;
    std::uint8_t qs[16];
};
static_assert(sizeof(BlockMxfp4) == 17);

double ref_e8m0_scale(std::uint8_t e) {
    if (e == 0) {
        return 0.0;
    }
    return std::ldexp(1.0, static_cast<int>(e) - 127);
}

void ref_decode_mxfp4_block(const BlockMxfp4& blk, double out[32]) {
    const double sc = ref_e8m0_scale(blk.e);
    for (int j = 0; j < 16; ++j) {
        out[j] = kRefE2M1[blk.qs[j] & 0x0FU] * sc;
        out[j + 16] = kRefE2M1[blk.qs[j] >> 4U] * sc;
    }
}

}  // namespace

TEST_SUITE("mxfp4") {
    TEST_CASE("MXFP4 is registered on startup in QuantRegistry and QuantFormatRegistry") {
        const auto& kern = QuantRegistry::instance().require(Type::MXFP4);
        CHECK(kern.type == Type::MXFP4);
        CHECK(kern.act_format == ActFormat::bf16_act_quant);
        CHECK(kern.min_k_multiple == 32);
        CHECK((QuantFormatRegistry::instance().capabilities(Type::MXFP4) & QuantCapability::kHasCpuKernel) != 0);
    }

    TEST_CASE("single-block decode covers all 16 E2M1 codes, nibble split, and E8M0 exponents") {
        // Pack codes 0..15 in low nibbles (weights 0..15) and reversed 15..0 in high nibbles (weights 16..31).
        BlockMxfp4 blk{};
        for (int j = 0; j < 16; ++j) {
            blk.qs[j] = static_cast<std::uint8_t>((j & 0x0F) | (((15 - j) & 0x0F) << 4));
        }

        for (const std::uint8_t e :
             {std::uint8_t{0}, std::uint8_t{1}, std::uint8_t{127}, std::uint8_t{128}, std::uint8_t{246}}) {
            CAPTURE(static_cast<int>(e));
            blk.e = e;
            double ref[32]{};
            ref_decode_mxfp4_block(blk, ref);
            float got[32]{};
            amiom::host::detail::mxfp4::decode_block_f32(&blk, got);
            for (int i = 0; i < 32; ++i) {
                CAPTURE(i);
                if (e == 0) {
                    CHECK(got[i] == 0.0F);
                } else {
                    const double err = std::fabs(static_cast<double>(got[i]) - ref[i]);
                    CHECK(err <= 1e-5);
                }
            }
        }
    }

    TEST_CASE("matrix matmul_rows matches fp64 oracle across m in {1,2,3,4,8,15,16,32,64}") {
        constexpr int kN = 48;
        constexpr int kK = 256;
        constexpr int kNb = kK / 32;
        const std::size_t row_bytes = static_cast<std::size_t>(kNb) * sizeof(BlockMxfp4);

        std::vector<BlockMxfp4> weights(static_cast<std::size_t>(kN) * kNb);
        std::uint64_t seed = 0x4D58465034ULL;
        for (auto& b : weights) {
            const std::uint64_t r0 = xorshift64(seed);
            const std::uint64_t r1 = xorshift64(seed);
            // Include e == 0 occasionally alongside realistic exponents around 120..129.
            b.e = (r0 & 31U) == 0 ? 0 : static_cast<std::uint8_t>(120U + (r0 % 10U));
            std::memcpy(b.qs, &r0, 8);
            std::memcpy(b.qs + 8, &r1, 8);
        }

        // Precompute fp64 dequantized weights W[n, k].
        std::vector<double> w_f64(static_cast<std::size_t>(kN) * kK);
        for (int n = 0; n < kN; ++n) {
            for (int b = 0; b < kNb; ++b) {
                ref_decode_mxfp4_block(
                    weights[static_cast<std::size_t>(n) * kNb + b],
                    w_f64.data() + static_cast<std::size_t>(n) * kK + static_cast<std::size_t>(b) * 32);
            }
        }

        // Generate 64 fp32 activation rows and their quantized BF16 forms.
        constexpr int kMaxM = 64;
        std::vector<float> x_f32(static_cast<std::size_t>(kMaxM) * kK);
        std::vector<double> x_bf16_f64(static_cast<std::size_t>(kMaxM) * kK);
        const std::size_t x_stride = act_bytes(ActFormat::bf16_act_quant, kK);
        std::vector<std::byte> x_quant(static_cast<std::size_t>(kMaxM) * x_stride);
        for (int r = 0; r < kMaxM; ++r) {
            float* xr = x_f32.data() + static_cast<std::size_t>(r) * kK;
            for (int j = 0; j < kK; ++j) {
                const std::uint64_t u = xorshift64(seed);
                xr[j] = (static_cast<float>(u & 0xFFFFU) / 32768.0F - 1.0F) * 1.7F;
            }
            std::byte* dst = x_quant.data() + static_cast<std::size_t>(r) * x_stride;
            quantize_act_row(ActFormat::bf16_act_quant, xr, kK, dst);
            const auto* bf = reinterpret_cast<const amiom::BFloat16*>(dst);
            for (int j = 0; j < kK; ++j) {
                x_bf16_f64[static_cast<std::size_t>(r) * kK + j] = static_cast<double>(bf[j].to_float());
            }
        }

        // Ground-truth fp64 oracles for all 64 rows.
        std::vector<double> ref_q(static_cast<std::size_t>(kMaxM) * kN, 0.0);
        std::vector<double> ref_raw(static_cast<std::size_t>(kMaxM) * kN, 0.0);
        for (int r = 0; r < kMaxM; ++r) {
            for (int n = 0; n < kN; ++n) {
                double sq = 0.0;
                double sr = 0.0;
                for (int j = 0; j < kK; ++j) {
                    const double w = w_f64[static_cast<std::size_t>(n) * kK + j];
                    sq += w * x_bf16_f64[static_cast<std::size_t>(r) * kK + j];
                    sr += w * static_cast<double>(x_f32[static_cast<std::size_t>(r) * kK + j]);
                }
                ref_q[static_cast<std::size_t>(r) * kN + n] = sq;
                ref_raw[static_cast<std::size_t>(r) * kN + n] = sr;
            }
        }

        const auto& kern = QuantRegistry::instance().require(Type::MXFP4);
        void* ws = kern.workspace_bytes > 0 ? ::operator new(kern.workspace_bytes, std::align_val_t{64}) : nullptr;

        std::vector<float> y_m15;
        std::vector<float> y_m16;

        for (const int m : {1, 2, 3, 4, 8, 15, 16, 32, 64}) {
            CAPTURE(m);
            std::vector<const void*> xp(static_cast<std::size_t>(m));
            std::vector<float> y(static_cast<std::size_t>(m) * kN, 0.0F);
            std::vector<float*> yp(static_cast<std::size_t>(m));
            for (int r = 0; r < m; ++r) {
                xp[static_cast<std::size_t>(r)] = x_quant.data() + static_cast<std::size_t>(r) * x_stride;
                yp[static_cast<std::size_t>(r)] = y.data() + static_cast<std::size_t>(r) * kN;
            }

            // Exercise non-zero c0 split (0..16 then 16..48) and accumulate=false.
            kern.matmul_rows(QuantMatmulArgs{weights.data(), row_bytes, kK, 0, 16, m, xp.data(), yp.data(), false, ws});
            std::vector<float*> yp2(static_cast<std::size_t>(m));
            for (int r = 0; r < m; ++r) {
                yp2[static_cast<std::size_t>(r)] = yp[static_cast<std::size_t>(r)] + 16;
            }
            kern.matmul_rows(
                QuantMatmulArgs{weights.data(), row_bytes, kK, 16, kN, m, xp.data(), yp2.data(), false, ws});

            const std::vector<double> sub_q(ref_q.begin(), ref_q.begin() + static_cast<std::ptrdiff_t>(m) * kN);
            const std::vector<double> sub_raw(ref_raw.begin(), ref_raw.begin() + static_cast<std::ptrdiff_t>(m) * kN);
            CHECK(rel_l2(y, sub_q) <= 1e-3);
            CHECK(rel_l2(y, sub_raw) <= 1e-2);

            if (m == 15) {
                y_m15 = y;
            }
            if (m == 16) {
                y_m16.assign(y.begin(), y.begin() + static_cast<std::ptrdiff_t>(15) * kN);
            }

            // Verify accumulate=true doubles the output.
            kern.matmul_rows(QuantMatmulArgs{weights.data(), row_bytes, kK, 0, kN, m, xp.data(), yp.data(), true, ws});
            std::vector<double> doubled = sub_q;
            for (double& v : doubled) {
                v *= 2.0;
            }
            CHECK(rel_l2(y, doubled) <= 1e-3);
        }

        // m < 16 (stack L1-hot a_perm) vs m >= 16 (shared a_perm) must agree within rel_l2 <= 1e-4.
        REQUIRE(y_m15.size() == y_m16.size());
        CHECK(rel_l2_f32(y_m15, y_m16) <= 1e-4);

        if (ws != nullptr) {
            ::operator delete(ws, std::align_val_t{64});
        }
    }

    TEST_CASE("matrix matmul_rows K-tiles at K=5120 (m=15) and handles null workspace fallback (m=16)") {
        constexpr int kN = 16;
        constexpr int kK = 5120;
        constexpr int kNb = kK / 32;
        constexpr int kMaxM = 16;
        const std::size_t row_bytes = static_cast<std::size_t>(kNb) * sizeof(BlockMxfp4);

        std::vector<BlockMxfp4> weights(static_cast<std::size_t>(kN) * kNb);
        std::uint64_t seed = 0x4B35313230ULL;
        for (auto& b : weights) {
            const std::uint64_t r0 = xorshift64(seed);
            const std::uint64_t r1 = xorshift64(seed);
            b.e = (r0 & 31U) == 0 ? 0 : static_cast<std::uint8_t>(120U + (r0 % 10U));
            std::memcpy(b.qs, &r0, 8);
            std::memcpy(b.qs + 8, &r1, 8);
        }

        std::vector<double> w_f64(static_cast<std::size_t>(kN) * kK);
        for (int n = 0; n < kN; ++n) {
            for (int b = 0; b < kNb; ++b) {
                ref_decode_mxfp4_block(
                    weights[static_cast<std::size_t>(n) * kNb + b],
                    w_f64.data() + static_cast<std::size_t>(n) * kK + static_cast<std::size_t>(b) * 32);
            }
        }

        const std::size_t x_stride = act_bytes(ActFormat::bf16_act_quant, kK);
        std::vector<std::byte> x_quant(static_cast<std::size_t>(kMaxM) * x_stride);
        std::vector<double> x_bf16_f64(static_cast<std::size_t>(kMaxM) * kK);
        std::vector<float> xr(kK);
        for (int r = 0; r < kMaxM; ++r) {
            for (int j = 0; j < kK; ++j) {
                xr[static_cast<std::size_t>(j)] = (static_cast<float>(xorshift64(seed) & 0xFFFFU) / 32768.0F - 1.0F);
            }
            std::byte* dst = x_quant.data() + static_cast<std::size_t>(r) * x_stride;
            quantize_act_row(ActFormat::bf16_act_quant, xr.data(), kK, dst);
            const auto* bf = reinterpret_cast<const amiom::BFloat16*>(dst);
            for (int j = 0; j < kK; ++j) {
                x_bf16_f64[static_cast<std::size_t>(r) * kK + j] = static_cast<double>(bf[j].to_float());
            }
        }

        std::vector<double> ref_q(static_cast<std::size_t>(kMaxM) * kN, 0.0);
        for (int r = 0; r < kMaxM; ++r) {
            for (int n = 0; n < kN; ++n) {
                double sq = 0.0;
                for (int j = 0; j < kK; ++j) {
                    sq +=
                        w_f64[static_cast<std::size_t>(n) * kK + j] * x_bf16_f64[static_cast<std::size_t>(r) * kK + j];
                }
                ref_q[static_cast<std::size_t>(r) * kN + n] = sq;
            }
        }

        const auto& kern = QuantRegistry::instance().require(Type::MXFP4);
        void* ws = kern.workspace_bytes > 0 ? ::operator new(kern.workspace_bytes, std::align_val_t{64}) : nullptr;

        // m = 15 with K = 5120: 15 * 5120 = 76800 > kStackPermFloats (32768), forcing multi-tile K loop (b0 > 0).
        {
            constexpr int kM = 15;
            std::vector<const void*> xp(kM);
            std::vector<float> y(static_cast<std::size_t>(kM) * kN, 0.0F);
            std::vector<float*> yp(kM);
            for (int r = 0; r < kM; ++r) {
                xp[static_cast<std::size_t>(r)] = x_quant.data() + static_cast<std::size_t>(r) * x_stride;
                yp[static_cast<std::size_t>(r)] = y.data() + static_cast<std::size_t>(r) * kN;
            }
            kern.matmul_rows(
                QuantMatmulArgs{weights.data(), row_bytes, kK, 0, kN, kM, xp.data(), yp.data(), false, ws});
            const std::vector<double> sub_q(ref_q.begin(), ref_q.begin() + static_cast<std::ptrdiff_t>(kM) * kN);
            CHECK(rel_l2(y, sub_q) <= 1e-3);

            kern.matmul_rows(QuantMatmulArgs{weights.data(), row_bytes, kK, 0, kN, kM, xp.data(), yp.data(), true, ws});
            std::vector<double> doubled = sub_q;
            for (double& v : doubled) {
                v *= 2.0;
            }
            CHECK(rel_l2(y, doubled) <= 1e-3);
        }

        // m = 16 with workspace = nullptr exercises the null-workspace fallback chunked at 15 rows + K-tiling.
        {
            constexpr int kM = 16;
            std::vector<const void*> xp(kM);
            std::vector<float> y_null(static_cast<std::size_t>(kM) * kN, 0.0F);
            std::vector<float> y_ws(static_cast<std::size_t>(kM) * kN, 0.0F);
            std::vector<float*> yp_null(kM);
            std::vector<float*> yp_ws(kM);
            for (int r = 0; r < kM; ++r) {
                xp[static_cast<std::size_t>(r)] = x_quant.data() + static_cast<std::size_t>(r) * x_stride;
                yp_null[static_cast<std::size_t>(r)] = y_null.data() + static_cast<std::size_t>(r) * kN;
                yp_ws[static_cast<std::size_t>(r)] = y_ws.data() + static_cast<std::size_t>(r) * kN;
            }
            kern.matmul_rows(
                QuantMatmulArgs{weights.data(), row_bytes, kK, 0, kN, kM, xp.data(), yp_null.data(), false, nullptr});
            kern.matmul_rows(
                QuantMatmulArgs{weights.data(), row_bytes, kK, 0, kN, kM, xp.data(), yp_ws.data(), false, ws});
            CHECK(rel_l2(y_null, ref_q) <= 1e-3);
            CHECK(rel_l2(y_ws, ref_q) <= 1e-3);
            CHECK(rel_l2_f32(y_null, y_ws) <= 1e-4);

            kern.matmul_rows(
                QuantMatmulArgs{weights.data(), row_bytes, kK, 0, kN, kM, xp.data(), yp_null.data(), true, nullptr});
            std::vector<double> doubled = ref_q;
            for (double& v : doubled) {
                v *= 2.0;
            }
            CHECK(rel_l2(y_null, doubled) <= 1e-3);
        }

        if (ws != nullptr) {
            ::operator delete(ws, std::align_val_t{64});
        }
    }

    TEST_CASE("q8_0 +12 unsigned-shift MXFP4 variant matches fp64 oracle") {
        constexpr int kN = 32;
        constexpr int kK = 256;
        constexpr int kNb = kK / 32;
        const std::size_t row_bytes = static_cast<std::size_t>(kNb) * sizeof(BlockMxfp4);

        std::vector<BlockMxfp4> weights(static_cast<std::size_t>(kN) * kNb);
        std::uint64_t seed = 0x5138304D58ULL;
        for (auto& b : weights) {
            const std::uint64_t r0 = xorshift64(seed);
            const std::uint64_t r1 = xorshift64(seed);
            b.e = (r0 & 31U) == 0 ? 0 : static_cast<std::uint8_t>(122U + (r0 % 8U));
            std::memcpy(b.qs, &r0, 8);
            std::memcpy(b.qs + 8, &r1, 8);
        }

        std::vector<double> w_f64(static_cast<std::size_t>(kN) * kK);
        for (int n = 0; n < kN; ++n) {
            for (int b = 0; b < kNb; ++b) {
                ref_decode_mxfp4_block(
                    weights[static_cast<std::size_t>(n) * kNb + b],
                    w_f64.data() + static_cast<std::size_t>(n) * kK + static_cast<std::size_t>(b) * 32);
            }
        }

        constexpr int kMaxM = 16;
        const std::size_t x_stride = act_bytes(ActFormat::q8_0, kK);
        std::vector<std::byte> x_q8(static_cast<std::size_t>(kMaxM) * x_stride);
        std::vector<double> x_deq(static_cast<std::size_t>(kMaxM) * kK);
        for (int r = 0; r < kMaxM; ++r) {
            std::vector<float> xr(kK);
            for (int j = 0; j < kK; ++j) {
                xr[static_cast<std::size_t>(j)] = (static_cast<float>(xorshift64(seed) & 0xFFFFU) / 32768.0F - 1.0F);
            }
            std::byte* dst = x_q8.data() + static_cast<std::size_t>(r) * x_stride;
            quantize_act_row(ActFormat::q8_0, xr.data(), kK, dst);
            for (int b = 0; b < kNb; ++b) {
                const std::byte* bp = dst + static_cast<std::size_t>(b) * 34;
                std::uint16_t d16 = 0;
                std::memcpy(&d16, bp, sizeof(d16));
                const double d = static_cast<double>(fp16_to_f32(d16));
                const auto* qs = reinterpret_cast<const std::int8_t*>(bp + 2);
                for (int j = 0; j < 32; ++j) {
                    x_deq[static_cast<std::size_t>(r) * kK + static_cast<std::size_t>(b) * 32 + j] =
                        d * static_cast<double>(qs[j]);
                }
            }
        }

        for (const int m : {1, 2, 3, 4, 8, 16}) {
            CAPTURE(m);
            std::vector<const void*> xp(static_cast<std::size_t>(m));
            std::vector<float> y(static_cast<std::size_t>(m) * kN, 0.0F);
            std::vector<float*> yp(static_cast<std::size_t>(m));
            for (int r = 0; r < m; ++r) {
                xp[static_cast<std::size_t>(r)] = x_q8.data() + static_cast<std::size_t>(r) * x_stride;
                yp[static_cast<std::size_t>(r)] = y.data() + static_cast<std::size_t>(r) * kN;
            }
            amiom::host::detail::mxfp4::q8_0_matmul_rows(
                QuantMatmulArgs{weights.data(), row_bytes, kK, 0, kN, m, xp.data(), yp.data(), false, nullptr});

            std::vector<double> ref(static_cast<std::size_t>(m) * kN, 0.0);
            for (int r = 0; r < m; ++r) {
                for (int n = 0; n < kN; ++n) {
                    double s = 0.0;
                    for (int j = 0; j < kK; ++j) {
                        s += w_f64[static_cast<std::size_t>(n) * kK + j] * x_deq[static_cast<std::size_t>(r) * kK + j];
                    }
                    ref[static_cast<std::size_t>(r) * kN + n] = s;
                }
            }
            CHECK(rel_l2(y, ref) <= 1e-3);
        }
    }
}
