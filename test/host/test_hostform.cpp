// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/host/cpu_features.hpp"
#include "amiom/host/host_form.hpp"
#include "amiom/host/quant_registry.hpp"
#include "amiom/host/thread_pool.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/moe/moe_shape.hpp"
#include "amiom/reader/reader.hpp"
#include "ggml/ref_dequant.h"
#include "ggml/ref_dequant_i.h"
#include "ggml/ref_dequant_k.h"
#include "ggml/ref_dequant_legacy.h"
#include "gguf_writer.hpp"
#include "host/gguf_host_form.hpp"
#include "host_test_helpers.hpp"
#include "temp_dir.hpp"

using amiom::GgufSet;
using amiom::Matrix;
using amiom::gguf::traits;
using amiom::gguf::Type;
using amiom::host::act_bytes;
using amiom::host::ActFormat;
using amiom::host::ccx_spread_cpus;
using amiom::host::ColdPick;
using amiom::host::CpuFeatures;
using amiom::host::make_host_form;
using amiom::host::quantize_act_row;
using amiom::host::QuantRegistry;
using amiom::host::ScopedCpuFeatures;
using amiom::host::ThreadPool;
using amiom::host::ThreadPoolOptions;
using amiom::host::WaveReads;
using amiom::host::detail::clamped_swiglu_f32;
using amiom::host::test_helpers::f32_to_fp16;
using amiom::host::test_helpers::fp16_to_f32;
using amiom::host::test_helpers::rel_l2;
using amiom::host::test_helpers::xorshift64;
using amiom::moe::MoeShape;
using amiom::reader::file_pack;
using amiom::reader::Pack;
using amiom::test::GgufWriter;
using amiom::test::TempDir;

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

std::vector<std::byte> make_valid_payload(
    Type t, std::uint64_t k, std::uint64_t n, std::uint64_t experts, std::uint64_t& seed) {
    const auto tr = traits(t);
    const std::size_t n_blocks = static_cast<std::size_t>((k / tr.block_elems) * n * experts);
    std::vector<std::byte> buf(n_blocks * tr.block_bytes);
    const std::size_t d_off = (t == Type::Q3_K) ? 108 : ((t == Type::Q6_K) ? 208 : 0);
    for (std::size_t b = 0; b < n_blocks; ++b) {
        std::byte* blk = buf.data() + b * tr.block_bytes;
        for (std::size_t i = 0; i < tr.block_bytes; ++i) {
            blk[i] = static_cast<std::byte>(xorshift64(seed) & 0xFFU);
        }
        if (t == Type::MXFP4) {
            blk[0] = static_cast<std::byte>(119U + (xorshift64(seed) % 7U));
        } else {
            const std::uint64_t u = xorshift64(seed);
            const float mag = 0.004F + static_cast<float>(u & 0xFFU) / 255.0F * 0.02F;
            const std::uint16_t d16 = f32_to_fp16(((u >> 8U) & 1U) != 0 ? -mag : mag);
            std::memcpy(blk + d_off, &d16, sizeof(d16));
        }
    }
    return buf;
}

void dequant_row_f64(Type t, const std::byte* wrow, int k, std::vector<double>& out) {
    out.resize(static_cast<std::size_t>(k));
    if (t == Type::MXFP4) {
        const int nb = k / 32;
        for (int b = 0; b < nb; ++b) {
            const auto* p = reinterpret_cast<const std::uint8_t*>(wrow + static_cast<std::size_t>(b) * 17);
            const double sc = p[0] == 0 ? 0.0 : std::ldexp(1.0, static_cast<int>(p[0]) - 127);
            for (int j = 0; j < 16; ++j) {
                out[static_cast<std::size_t>(b) * 32 + j] = kRefE2M1[p[1 + j] & 0x0FU] * sc;
                out[static_cast<std::size_t>(b) * 32 + 16 + j] = kRefE2M1[p[1 + j] >> 4U] * sc;
            }
        }
        return;
    }
    std::vector<float> tmp(static_cast<std::size_t>(k));
    switch (t) {
        case Type::IQ3_XXS: dequantize_row_iq3_xxs(wrow, tmp.data(), k); break;
        case Type::IQ2_S: dequantize_row_iq2_s(wrow, tmp.data(), k); break;
        case Type::IQ2_XXS: dequantize_row_iq2_xxs(wrow, tmp.data(), k); break;
        case Type::IQ2_XS: dequantize_row_iq2_xs(wrow, tmp.data(), k); break;
        case Type::IQ3_S: dequantize_row_iq3_s(wrow, tmp.data(), k); break;
        case Type::Q3_K: dequantize_row_q3_K(wrow, tmp.data(), k); break;
        case Type::Q6_K: dequantize_row_q6_K(wrow, tmp.data(), k); break;
        case Type::Q8_0: dequantize_row_q8_0(wrow, tmp.data(), k); break;
        default: FAIL("unsupported type");
    }
    for (int i = 0; i < k; ++i) {
        out[static_cast<std::size_t>(i)] = static_cast<double>(tmp[static_cast<std::size_t>(i)]);
    }
}

void dequant_act_f64(ActFormat fmt, const std::byte* act, int k, std::vector<double>& out) {
    out.resize(static_cast<std::size_t>(k));
    if (fmt == ActFormat::bf16_act_quant) {
        const auto* bf = reinterpret_cast<const amiom::BFloat16*>(act);
        for (int i = 0; i < k; ++i) {
            out[static_cast<std::size_t>(i)] = static_cast<double>(bf[i].to_float());
        }
        return;
    }
    if (fmt == ActFormat::q8_k) {
        for (int b = 0; b < k / 256; ++b) {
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
    for (int b = 0; b < k / 32; ++b) {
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

std::filesystem::path write_synthetic_gguf(
    const std::filesystem::path& path,
    const MoeShape& shape,
    const std::vector<std::array<Type, 3>>& layer_types,
    std::uint64_t& seed) {
    GgufWriter w;
    w.set_alignment(4096);
    w.add_string("general.architecture", "deepseek41");
    w.add_u32("deepseek41.block_count", static_cast<std::uint32_t>(shape.layers));
    w.add_u32("deepseek41.expert_count", static_cast<std::uint32_t>(shape.experts));
    w.add_u32("deepseek41.embedding_length", static_cast<std::uint32_t>(shape.dim));
    w.add_u32("deepseek41.expert_feed_forward_length", static_cast<std::uint32_t>(shape.inter));
    w.add_tensor("token_embd.weight", Type::BF16, {static_cast<std::uint64_t>(shape.dim), 4});
    for (int l = 0; l < shape.layers; ++l) {
        const auto pfx = "blk." + std::to_string(l) + ".";
        const auto& lt = layer_types[static_cast<std::size_t>(l)];
        w.add_tensor(
            pfx + "ffn_gate_exps.weight",
            lt[0],
            {static_cast<std::uint64_t>(shape.dim),
             static_cast<std::uint64_t>(shape.inter),
             static_cast<std::uint64_t>(shape.experts)},
            make_valid_payload(lt[0], shape.dim, shape.inter, shape.experts, seed));
        w.add_tensor(
            pfx + "ffn_up_exps.weight",
            lt[1],
            {static_cast<std::uint64_t>(shape.dim),
             static_cast<std::uint64_t>(shape.inter),
             static_cast<std::uint64_t>(shape.experts)},
            make_valid_payload(lt[1], shape.dim, shape.inter, shape.experts, seed));
        w.add_tensor(
            pfx + "ffn_down_exps.weight",
            lt[2],
            {static_cast<std::uint64_t>(shape.inter),
             static_cast<std::uint64_t>(shape.dim),
             static_cast<std::uint64_t>(shape.experts)},
            make_valid_payload(lt[2], shape.inter, shape.dim, shape.experts, seed));
    }
    w.write(path);
    return path;
}

}  // namespace

TEST_SUITE("hostform") {
    TEST_CASE("clamped F32 SwiGLU matches fp64 across negative, -inf, near-zero, and saturated inputs") {
        constexpr float kLimit = 10.0F;
        const std::vector<float> gs = {
            -std::numeric_limits<float>::infinity(),
            -1000.0F,
            -90.0F,
            -25.0F,
            -10.0F,
            -1.0F,
            -1e-4F,
            0.0F,
            1e-4F,
            1.0F,
            9.5F,
            10.0F,
            15.0F,
            100.0F,
        };
        const std::vector<float> us = {-100.0F, -12.0F, -10.0F, -1.5F, -1e-4F, 0.0F, 1e-4F, 2.5F, 10.0F, 15.0F, 100.0F};
        for (const float g : gs) {
            for (const float u : us) {
                CAPTURE(g);
                CAPTURE(u);
                const float got = clamped_swiglu_f32(g, u, kLimit);
                CHECK(std::isfinite(got));
                const double gd = std::min(static_cast<double>(g), static_cast<double>(kLimit));
                const double ud =
                    std::clamp(static_cast<double>(u), -static_cast<double>(kLimit), static_cast<double>(kLimit));
                const double silu = (gd <= -500.0) ? 0.0 : (gd / (1.0 + std::exp(-gd)));
                const double ref = silu * ud;
                CHECK(std::fabs(static_cast<double>(got) - ref) <= 1e-5);
            }
        }
    }

    TEST_CASE("make_host_form validates types, CPU features, and shape, and computes accurate FFN") {
        const TempDir tmp;
        const MoeShape shape{.layers = 2, .experts = 4, .k = 2, .dim = 256, .inter = 256, .swiglu_limit = 10.0F};
        const std::vector<std::array<Type, 3>> layer_types = {
            {Type::MXFP4, Type::MXFP4, Type::MXFP4},
            {Type::IQ3_XXS, Type::Q3_K, Type::Q8_0},
        };
        std::uint64_t seed = 0x484F535446ULL;
        const auto gguf_path = write_synthetic_gguf(tmp.path("mixed.gguf"), shape, layer_types, seed);
        const GgufSet gs(gguf_path);

        // Missing AVX2 / FMA / F16C causes make_host_form to throw naming quant type and missing ISA.
        for (const char* missing : {"AVX2", "FMA", "F16C"}) {
            CpuFeatures f;
            f.avx2 = std::string(missing) != "AVX2";
            f.fma = std::string(missing) != "FMA";
            f.f16c = std::string(missing) != "F16C";
            const ScopedCpuFeatures guard(f);
            bool threw = false;
            try {
                (void)make_host_form(gs, shape, true);
            } catch (const std::runtime_error& e) {
                threw = true;
                const std::string msg = e.what();
                CHECK(msg.find("MXFP4") != std::string::npos);
                CHECK(msg.find(missing) != std::string::npos);
            }
            CHECK(threw);
        }

        // Shape mismatch fails fast.
        MoeShape bad_shape = shape;
        bad_shape.dim = 512;
        CHECK_THROWS_AS((void)make_host_form(gs, bad_shape, true), std::invalid_argument);

        // Unregistered quant type fails fast.
        {
            const MoeShape tiny{.layers = 1, .experts = 2, .k = 1, .dim = 256, .inter = 256, .swiglu_limit = 10.0F};
            const auto bad_path =
                write_synthetic_gguf(tmp.path("q4_0.gguf"), tiny, {{Type::Q4_0, Type::Q4_0, Type::Q4_0}}, seed);
            const GgufSet bad_gs(bad_path);
            CHECK_THROWS_AS((void)make_host_form(bad_gs, tiny, true), std::runtime_error);
        }

        // K-alignment mismatch for IQ3_XXS (needs K % 256 == 0) fails fast.
        {
            const MoeShape bad_k{.layers = 1, .experts = 2, .k = 1, .dim = 128, .inter = 128, .swiglu_limit = 10.0F};
            // GgufSet itself enforces block alignment, so test directly through make_gguf_kernel.
            auto cpus = ccx_spread_cpus(0);
            if (cpus.size() > 2) {
                cpus.resize(2);
            }
            ThreadPool pool(ThreadPoolOptions{cpus});
            const std::array<std::array<Type, 3>, 1> lt = {{{Type::IQ3_XXS, Type::IQ3_XXS, Type::IQ3_XXS}}};
            CHECK_THROWS_AS((void)amiom::host::detail::make_gguf_kernel(lt, bad_k, pool, 4), std::invalid_argument);
        }

        const auto form_main = make_host_form(gs, shape, true);
        const auto form_host = make_host_form(gs, shape, false);
        CHECK(form_main->copies_feed_promotions());
        CHECK_FALSE(form_host->copies_feed_promotions());
        CHECK(file_pack(form_main->locate(0, 0).file) == Pack::coded);
        CHECK(file_pack(form_host->locate(0, 0).file) == Pack::host);
        CHECK(form_main->slot_bytes(0, 0) % 4096 == 0);
        CHECK(form_main->slot_bytes(1, 0) % 4096 == 0);
        CHECK(form_main->scratch_bytes(8) > 0);

        // Execute both layers through HostKernel against fp64 FFN oracle.
        auto cpus = ccx_spread_cpus(0);
        if (cpus.size() > 4) {
            cpus.resize(4);
        }
        ThreadPool pool(ThreadPoolOptions{cpus});
        auto kernel = form_main->make_kernel(pool, 8);

        constexpr int kRows = 6;
        std::vector<float> x(static_cast<std::size_t>(kRows) * shape.dim);
        for (float& v : x) {
            v = (static_cast<float>(xorshift64(seed) & 0xFFFFU) / 32768.0F - 1.0F) * 0.8F;
        }

        for (int layer = 0; layer < shape.layers; ++layer) {
            CAPTURE(layer);
            // Load contiguous (gate, up, down) records from GgufSet via form_main->locate_slices.
            std::vector<std::vector<std::byte>> records(static_cast<std::size_t>(shape.experts));
            amiom::io::AlignedBuffer io_buf(form_main->slot_bytes(layer, 0));
            for (int e = 0; e < shape.experts; ++e) {
                const auto slices = form_main->locate_slices(layer, e);
                const std::size_t total = slices[0].size + slices[1].size + slices[2].size;
                records[static_cast<std::size_t>(e)].resize(total);
                std::size_t off = 0;
                for (int m = 0; m < 3; ++m) {
                    const amiom::FileRange raw_r = gs.expert_slice(layer, static_cast<Matrix>(m), e);
                    const auto span = gs.read(raw_r, io_buf);
                    REQUIRE(span.size() == slices[static_cast<std::size_t>(m)].size);
                    std::memcpy(records[static_cast<std::size_t>(e)].data() + off, span.data(), span.size());
                    off += span.size();
                }
            }

            std::vector<ColdPick> picks;
            for (int r = 0; r < kRows; ++r) {
                const int e0 = (r * 2) % shape.experts;
                const int e1 = (e0 + 1) % shape.experts;
                picks.push_back(ColdPick{r, e0, 0.9F, 0, records[static_cast<std::size_t>(e0)].data(), nullptr});
                picks.push_back(ColdPick{r, e1, 0.6F, 0, records[static_cast<std::size_t>(e1)].data(), nullptr});
            }

            std::vector<float> y(static_cast<std::size_t>(kRows) * shape.dim, -999.0F);
            kernel->start(layer, x, kRows, picks, y, -1, WaveReads{});
            (void)kernel->wait();

            // Independent fp64 FFN oracle (both quantized-activation and raw fp32).
            const auto& lt = layer_types[static_cast<std::size_t>(layer)];
            const auto& kg = QuantRegistry::instance().require(lt[0]);
            const auto& ku = QuantRegistry::instance().require(lt[1]);
            const auto& kd = QuantRegistry::instance().require(lt[2]);
            const std::size_t g_rb =
                static_cast<std::size_t>(shape.dim / traits(lt[0]).block_elems) * traits(lt[0]).block_bytes;
            const std::size_t u_rb =
                static_cast<std::size_t>(shape.dim / traits(lt[1]).block_elems) * traits(lt[1]).block_bytes;
            const std::size_t d_rb =
                static_cast<std::size_t>(shape.inter / traits(lt[2]).block_elems) * traits(lt[2]).block_bytes;
            const std::size_t u_off = static_cast<std::size_t>(shape.inter) * g_rb;
            const std::size_t d_off = u_off + static_cast<std::size_t>(shape.inter) * u_rb;

            std::vector<double> ref_q(static_cast<std::size_t>(kRows) * shape.dim, 0.0);
            std::vector<double> ref_raw(static_cast<std::size_t>(kRows) * shape.dim, 0.0);
            std::vector<double> wrow;
            std::vector<double> xqg_f64;
            std::vector<double> xqu_f64;
            std::vector<double> hqd_f64;
            std::vector<std::byte> qbuf_g(act_bytes(kg.act_format, shape.dim));
            std::vector<std::byte> qbuf_u(act_bytes(ku.act_format, shape.dim));
            std::vector<std::byte> qbuf_h(act_bytes(kd.act_format, shape.inter));

            for (const ColdPick& p : picks) {
                const float* xr = x.data() + static_cast<std::size_t>(p.row) * shape.dim;
                quantize_act_row(kg.act_format, xr, shape.dim, qbuf_g.data());
                quantize_act_row(ku.act_format, xr, shape.dim, qbuf_u.data());
                dequant_act_f64(kg.act_format, qbuf_g.data(), shape.dim, xqg_f64);
                dequant_act_f64(ku.act_format, qbuf_u.data(), shape.dim, xqu_f64);

                std::vector<float> h_f32(static_cast<std::size_t>(shape.inter));
                std::vector<double> h_raw(static_cast<std::size_t>(shape.inter));
                for (int i = 0; i < shape.inter; ++i) {
                    dequant_row_f64(lt[0], p.record + static_cast<std::size_t>(i) * g_rb, shape.dim, wrow);
                    double gq = 0.0;
                    double gr = 0.0;
                    for (int j = 0; j < shape.dim; ++j) {
                        gq += wrow[static_cast<std::size_t>(j)] * xqg_f64[static_cast<std::size_t>(j)];
                        gr += wrow[static_cast<std::size_t>(j)] * static_cast<double>(xr[j]);
                    }
                    dequant_row_f64(lt[1], p.record + u_off + static_cast<std::size_t>(i) * u_rb, shape.dim, wrow);
                    double uq = 0.0;
                    double ur = 0.0;
                    for (int j = 0; j < shape.dim; ++j) {
                        uq += wrow[static_cast<std::size_t>(j)] * xqu_f64[static_cast<std::size_t>(j)];
                        ur += wrow[static_cast<std::size_t>(j)] * static_cast<double>(xr[j]);
                    }
                    const double lim = static_cast<double>(shape.swiglu_limit);
                    const double gqc = std::min(gq, lim);
                    const double uqc = std::clamp(uq, -lim, lim);
                    h_f32[static_cast<std::size_t>(i)] =
                        static_cast<float>(static_cast<double>(p.weight) * (gqc / (1.0 + std::exp(-gqc))) * uqc);
                    const double grc = std::min(gr, lim);
                    const double urc = std::clamp(ur, -lim, lim);
                    h_raw[static_cast<std::size_t>(i)] =
                        static_cast<double>(p.weight) * (grc / (1.0 + std::exp(-grc))) * urc;
                }

                quantize_act_row(kd.act_format, h_f32.data(), shape.inter, qbuf_h.data());
                dequant_act_f64(kd.act_format, qbuf_h.data(), shape.inter, hqd_f64);

                for (int o = 0; o < shape.dim; ++o) {
                    dequant_row_f64(lt[2], p.record + d_off + static_cast<std::size_t>(o) * d_rb, shape.inter, wrow);
                    double sq = 0.0;
                    double sr = 0.0;
                    for (int i = 0; i < shape.inter; ++i) {
                        sq += wrow[static_cast<std::size_t>(i)] * hqd_f64[static_cast<std::size_t>(i)];
                        sr += wrow[static_cast<std::size_t>(i)] * h_raw[static_cast<std::size_t>(i)];
                    }
                    ref_q[static_cast<std::size_t>(p.row) * shape.dim + o] += sq;
                    ref_raw[static_cast<std::size_t>(p.row) * shape.dim + o] += sr;
                }
            }

            CHECK(rel_l2(y, ref_q) <= 1e-3);
            CHECK(rel_l2(y, ref_raw) <= 0.05);
        }
    }
}
