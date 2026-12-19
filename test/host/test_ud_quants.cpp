// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "amiom/host/quant_registry.hpp"
#include "amiom/loader/gguf.hpp"
#include "ggml/ref_dequant.h"
#include "ggml/ref_dequant_i.h"
#include "ggml/ref_dequant_k.h"
#include "ggml/ref_dequant_legacy.h"
#include "host_test_helpers.hpp"

using amiom::gguf::traits;
using amiom::gguf::Type;
using amiom::gguf::type_name;
using amiom::host::act_bytes;
using amiom::host::ActFormat;
using amiom::host::quantize_act_row;
using amiom::host::QuantMatmulArgs;
using amiom::host::QuantRegistry;
using amiom::host::test_helpers::f32_to_fp16;
using amiom::host::test_helpers::fp16_to_f32;
using amiom::host::test_helpers::rel_l2;
using amiom::host::test_helpers::xorshift64;

namespace {

// Fill synthetic blocks with realistic finite fp16 scales and deterministic pseudo-random payloads.
// Notice: in GGML, block_q6_K has `d` at the LAST 2 bytes (offset 208), whereas Q3_K has `d` at
// offset 108 (last 2 bytes), and IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/Q8_0 have `d` at offset 0.
std::size_t d_offset_for(Type t) {
    switch (t) {
        case Type::Q3_K: return 108;
        case Type::Q6_K: return 208;
        default: return 0;
    }
}

void fill_valid_blocks(Type t, std::vector<std::byte>& buf, int n_rows, int k, std::uint64_t& seed) {
    const auto tr = traits(t);
    const std::size_t nb = static_cast<std::size_t>(k / static_cast<int>(tr.block_elems));
    const std::size_t row_bytes = nb * tr.block_bytes;
    const std::size_t d_off = d_offset_for(t);
    buf.resize(static_cast<std::size_t>(n_rows) * row_bytes);

    for (int r = 0; r < n_rows; ++r) {
        for (std::size_t b = 0; b < nb; ++b) {
            std::byte* blk = buf.data() + static_cast<std::size_t>(r) * row_bytes + b * tr.block_bytes;
            for (std::size_t i = 0; i < tr.block_bytes; ++i) {
                blk[i] = static_cast<std::byte>(xorshift64(seed) & 0xFFU);
            }
            // Write a finite, non-zero fp16 block scale in [0.005, 0.05] (positive or negative).
            const std::uint64_t u = xorshift64(seed);
            const float mag = 0.005F + static_cast<float>(u & 0xFFU) / 255.0F * 0.045F;
            const float sc = ((u >> 8U) & 1U) != 0 ? -mag : mag;
            const std::uint16_t d16 = f32_to_fp16(sc);
            std::memcpy(blk + d_off, &d16, sizeof(d16));
        }
    }
}

void ref_dequant_row(Type t, const void* wrow, float* out, int k) {
    switch (t) {
        case Type::IQ3_XXS: dequantize_row_iq3_xxs(wrow, out, k); return;
        case Type::IQ2_S: dequantize_row_iq2_s(wrow, out, k); return;
        case Type::IQ2_XXS: dequantize_row_iq2_xxs(wrow, out, k); return;
        case Type::IQ2_XS: dequantize_row_iq2_xs(wrow, out, k); return;
        case Type::IQ3_S: dequantize_row_iq3_s(wrow, out, k); return;
        case Type::Q3_K: dequantize_row_q3_K(wrow, out, k); return;
        case Type::Q6_K: dequantize_row_q6_K(wrow, out, k); return;
        case Type::Q8_0: dequantize_row_q8_0(wrow, out, k); return;
        default: FAIL("unexpected quant type");
    }
}

void dequant_act_row(ActFormat fmt, const std::byte* act, int k, std::vector<double>& out) {
    out.resize(static_cast<std::size_t>(k));
    if (fmt == ActFormat::q8_k) {
        const int nb = k / 256;
        for (int b = 0; b < nb; ++b) {
            const std::byte* p = act + static_cast<std::size_t>(b) * 292;
            float d = 0.0F;
            std::memcpy(&d, p, sizeof(d));
            const auto* qs = reinterpret_cast<const std::int8_t*>(p + 4);
            for (int j = 0; j < 256; ++j) {
                out[static_cast<std::size_t>(b) * 256 + j] = static_cast<double>(d) * static_cast<double>(qs[j]);
            }
        }
        return;
    }
    REQUIRE(fmt == ActFormat::q8_0);
    const int nb = k / 32;
    for (int b = 0; b < nb; ++b) {
        const std::byte* p = act + static_cast<std::size_t>(b) * 34;
        std::uint16_t d16 = 0;
        std::memcpy(&d16, p, sizeof(d16));
        const double d = static_cast<double>(fp16_to_f32(d16));
        const auto* qs = reinterpret_cast<const std::int8_t*>(p + 2);
        for (int j = 0; j < 32; ++j) {
            out[static_cast<std::size_t>(b) * 32 + j] = d * static_cast<double>(qs[j]);
        }
    }
}

void verify_quant_type(Type t) {
    CAPTURE(type_name(t));
    constexpr int kN = 32;
    constexpr int kK = 512;
    constexpr int kMaxM = 64;

    const auto& kern = QuantRegistry::instance().require(t);
    const auto tr = traits(t);
    const std::size_t row_bytes = static_cast<std::size_t>(kK / static_cast<int>(tr.block_elems)) * tr.block_bytes;

    std::uint64_t seed = 0x55445155414E5400ULL ^ static_cast<std::uint64_t>(t);
    std::vector<std::byte> weights;
    fill_valid_blocks(t, weights, kN, kK, seed);

    // Reference dequantized weights W[n, k] in fp64.
    std::vector<double> w_f64(static_cast<std::size_t>(kN) * kK);
    std::vector<float> tmp_w(kK);
    for (int n = 0; n < kN; ++n) {
        ref_dequant_row(t, weights.data() + static_cast<std::size_t>(n) * row_bytes, tmp_w.data(), kK);
        for (int j = 0; j < kK; ++j) {
            w_f64[static_cast<std::size_t>(n) * kK + j] = static_cast<double>(tmp_w[static_cast<std::size_t>(j)]);
        }
    }

    // Generate 64 activation rows in fp32 and quantized ActFormat.
    const std::size_t x_stride = act_bytes(kern.act_format, kK);
    std::vector<float> x_f32(static_cast<std::size_t>(kMaxM) * kK);
    std::vector<std::byte> x_quant(static_cast<std::size_t>(kMaxM) * x_stride);
    std::vector<double> x_deq_all(static_cast<std::size_t>(kMaxM) * kK);
    std::vector<double> row_deq;
    for (int r = 0; r < kMaxM; ++r) {
        float* xr = x_f32.data() + static_cast<std::size_t>(r) * kK;
        for (int j = 0; j < kK; ++j) {
            const std::uint64_t u = xorshift64(seed);
            xr[j] = (static_cast<float>(u & 0xFFFFU) / 32768.0F - 1.0F) * 1.5F;
        }
        std::byte* dst = x_quant.data() + static_cast<std::size_t>(r) * x_stride;
        quantize_act_row(kern.act_format, xr, kK, dst);
        dequant_act_row(kern.act_format, dst, kK, row_deq);
        std::copy(row_deq.begin(), row_deq.end(), x_deq_all.begin() + static_cast<std::ptrdiff_t>(r) * kK);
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
                sq += w * x_deq_all[static_cast<std::size_t>(r) * kK + j];
                sr += w * static_cast<double>(x_f32[static_cast<std::size_t>(r) * kK + j]);
            }
            ref_q[static_cast<std::size_t>(r) * kN + n] = sq;
            ref_raw[static_cast<std::size_t>(r) * kN + n] = sr;
        }
    }

    for (const int m : {1, 2, 3, 4, 8, 15, 16, 32, 35, 64}) {
        CAPTURE(m);
        std::vector<const void*> xp(static_cast<std::size_t>(m));
        std::vector<float> y(static_cast<std::size_t>(m) * kN, 0.0F);
        std::vector<float*> yp(static_cast<std::size_t>(m));
        for (int r = 0; r < m; ++r) {
            xp[static_cast<std::size_t>(r)] = x_quant.data() + static_cast<std::size_t>(r) * x_stride;
            yp[static_cast<std::size_t>(r)] = y.data() + static_cast<std::size_t>(r) * kN;
        }

        // Exercise non-zero c0 slice (0..13 then 13..32, testing odd column counts as well).
        kern.matmul_rows(
            QuantMatmulArgs{weights.data(), row_bytes, kK, 0, 13, m, xp.data(), yp.data(), false, nullptr});
        std::vector<float*> yp2(static_cast<std::size_t>(m));
        for (int r = 0; r < m; ++r) {
            yp2[static_cast<std::size_t>(r)] = yp[static_cast<std::size_t>(r)] + 13;
        }
        kern.matmul_rows(
            QuantMatmulArgs{weights.data(), row_bytes, kK, 13, kN, m, xp.data(), yp2.data(), false, nullptr});

        const std::vector<double> sub_q(ref_q.begin(), ref_q.begin() + static_cast<std::ptrdiff_t>(m) * kN);
        const std::vector<double> sub_raw(ref_raw.begin(), ref_raw.begin() + static_cast<std::ptrdiff_t>(m) * kN);

        const double q_bound = (m < 32) ? 1e-4 : 1e-2;
        CHECK(rel_l2(y, sub_q) <= q_bound);
        CHECK(rel_l2(y, sub_raw) <= 0.05);

        // Verify accumulate=true adds cleanly onto existing y.
        kern.matmul_rows(QuantMatmulArgs{weights.data(), row_bytes, kK, 0, kN, m, xp.data(), yp.data(), true, nullptr});
        std::vector<double> doubled = sub_q;
        for (double& v : doubled) {
            v *= 2.0;
        }
        CHECK(rel_l2(y, doubled) <= q_bound);
    }
}

}  // namespace

TEST_SUITE("ud_quants") {
    TEST_CASE("IQ3_XXS matches fp64 oracle for m in {1..64}") { verify_quant_type(Type::IQ3_XXS); }
    TEST_CASE("Q3_K matches fp64 oracle for m in {1..64}") { verify_quant_type(Type::Q3_K); }
    TEST_CASE("IQ2_S matches fp64 oracle for m in {1..64}") { verify_quant_type(Type::IQ2_S); }
    TEST_CASE("IQ2_XXS matches fp64 oracle for m in {1..64}") { verify_quant_type(Type::IQ2_XXS); }
    TEST_CASE("IQ2_XS matches fp64 oracle for m in {1..64}") { verify_quant_type(Type::IQ2_XS); }
    TEST_CASE("IQ3_S matches fp64 oracle for m in {1..64}") { verify_quant_type(Type::IQ3_S); }
    TEST_CASE("Q8_0 matches fp64 oracle for m in {1..64}") { verify_quant_type(Type::Q8_0); }
    TEST_CASE("Q6_K matches fp64 oracle for m in {1..64}") { verify_quant_type(Type::Q6_K); }
}
