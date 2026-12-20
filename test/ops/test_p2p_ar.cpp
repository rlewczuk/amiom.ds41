// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/buffer.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "amiom/graph.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/mhc.hpp"
#include "amiom/ops/p2p_ar.hpp"
#include "amiom/ops/rmsnorm.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/p2p_ar/p2p_ar_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::kDefaultP2pRmsNormEps;
using amiom::ops::P2pArConfig;
using amiom::ops::P2pTransport;
using amiom::ops::detail::compute_ar_grid_blocks;
using amiom::ops::detail::compute_fused_grid_blocks;
using amiom::ops::detail::compute_p2p_layout;
using amiom::ops::detail::kP2pFlagStrideU64;
using amiom::ops::detail::kP2pMaxBlocks;
using amiom::ops::detail::kP2pSlots;
using amiom::ops::detail::p2p_flag_u64_offset;
using amiom::ops::detail::p2p_slot_rank_byte_offset;
using amiom::ops::detail::P2pDeviceDesc;
using amiom::ops::detail::P2pDims;
using amiom::ops::detail::P2pLayout;
using amiom::ops::detail::P2pTensorMeta;
using amiom::ops::detail::select_p2p_transport;
using amiom::ops::detail::validate_p2p_ar_inputs;
using amiom::ops::detail::validate_p2p_context_config;
using amiom::ops::detail::validate_p2p_fused_inputs;

P2pTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer,
    std::size_t byte_offset = 0u,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    const std::size_t bytes = (shape.rank() > 0u) ? amiom::byte_size(dtype, shape) : 0u;
    return P2pTensorMeta{
        .has_buffer = has_buffer,
        .buffer = buffer,
        .byte_offset = byte_offset,
        .byte_size = bytes,
        .shape = &shape,
        .dtype = dtype,
        .layout = layout,
        .device = device,
    };
}

std::vector<amiom::BFloat16> make_bf16_data(std::size_t count, std::uint32_t seed) {
    std::vector<amiom::BFloat16> out(count);
    std::uint32_t state = seed;
    for (std::size_t i = 0u; i < count; ++i) {
        state = state * 1664525u + 1013904223u;
        const float u = static_cast<float>((state >> 8u) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
        out[i] = amiom::BFloat16::from_float_rne((u - 0.5f) * 3.0f);
    }
    return out;
}

std::vector<float> make_f32_data(std::size_t count, std::uint32_t seed, float scale = 2.0f) {
    std::vector<float> out(count);
    std::uint32_t state = seed;
    for (std::size_t i = 0u; i < count; ++i) {
        state = state * 1664525u + 1013904223u;
        const float u = static_cast<float>((state >> 8u) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
        out[i] = (u - 0.5f) * scale;
    }
    return out;
}

double relative_l2_f32(std::span<const float> actual, std::span<const float> expected) {
    REQUIRE(actual.size() == expected.size());
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0u; i < actual.size(); ++i) {
        const double a = static_cast<double>(actual[i]);
        const double e = static_cast<double>(expected[i]);
        const double d = a - e;
        diff_sq += d * d;
        ref_sq += e * e;
    }
    if (ref_sq == 0.0) {
        return std::sqrt(diff_sq);
    }
    return std::sqrt(diff_sq / ref_sq);
}

double relative_l2_bf16(std::span<const amiom::BFloat16> actual, std::span<const amiom::BFloat16> expected) {
    REQUIRE(actual.size() == expected.size());
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0u; i < actual.size(); ++i) {
        const double a = static_cast<double>(actual[i].to_float());
        const double e = static_cast<double>(expected[i].to_float());
        const double d = a - e;
        diff_sq += d * d;
        ref_sq += e * e;
    }
    if (ref_sq == 0.0) {
        return std::sqrt(diff_sq);
    }
    return std::sqrt(diff_sq / ref_sq);
}

double relative_l2_bf16_vs_f64(std::span<const amiom::BFloat16> actual, std::span<const double> expected) {
    REQUIRE(actual.size() == expected.size());
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0u; i < actual.size(); ++i) {
        const double a = static_cast<double>(actual[i].to_float());
        const double e = expected[i];
        const double d = a - e;
        diff_sq += d * d;
        ref_sq += e * e;
    }
    if (ref_sq == 0.0) {
        return std::sqrt(diff_sq);
    }
    return std::sqrt(diff_sq / ref_sq);
}

std::vector<double> allreduce_ref_f64(const std::vector<std::vector<amiom::BFloat16>>& rank_inputs) {
    REQUIRE(!rank_inputs.empty());
    const std::size_t n = rank_inputs[0].size();
    std::vector<double> out(n, 0.0);
    for (std::size_t i = 0u; i < n; ++i) {
        double s = 0.0;
        for (const auto& vec : rank_inputs) {
            s += static_cast<double>(vec[i].to_float());
        }
        out[i] = static_cast<double>(amiom::BFloat16::from_float_rne(static_cast<float>(s)).to_float());
    }
    return out;
}

bool all_pairs_can_access_peer(const std::vector<amiom::Device*>& devs) {
    for (std::size_t i = 0u; i < devs.size(); ++i) {
        for (std::size_t j = 0u; j < devs.size(); ++j) {
            if (i == j) {
                continue;
            }
            int can_access = 0;
            AMIOM_HIP_CHECK(hipDeviceCanAccessPeer(&can_access, devs[i]->ordinal(), devs[j]->ordinal()));
            if (can_access == 0) {
                return false;
            }
        }
    }
    return true;
}

void run_ar_correctness_tests(int world_size) {
    REQUIRE(amiom::Device::device_count() >= world_size);
    std::vector<std::unique_ptr<amiom::Device>> owned_devs;
    std::vector<amiom::Device*> devs;
    owned_devs.reserve(static_cast<std::size_t>(world_size));
    devs.reserve(static_cast<std::size_t>(world_size));
    for (int r = 0; r < world_size; ++r) {
        owned_devs.push_back(std::make_unique<amiom::Device>(r));
        devs.push_back(owned_devs.back().get());
    }

    const bool peer_capable = all_pairs_can_access_peer(devs);
    if (!peer_capable) {
        CHECK_THROWS_AS(
            amiom::ops::P2pArContext(devs, P2pArConfig{.transport = P2pTransport::PeerVramUncached}),
            std::runtime_error);
    }

    amiom::ops::P2pArContext ctx(devs, P2pArConfig{.max_payload_bytes = 65536u});
    CHECK(ctx.world_size() == world_size);
    CHECK(ctx.max_payload_bytes() == 65536u);
    CHECK(ctx.active_transport() == (peer_capable ? P2pTransport::PeerVramUncached : P2pTransport::CoherentShm));

    // Zero-row (R == 0) no-op
    {
        std::vector<amiom::Tensor> srcs;
        std::vector<amiom::Tensor> dsts;
        for (int r = 0; r < world_size; ++r) {
            srcs.push_back(amiom::create_device_tensor(Shape{0u, 128u}, DataType::BF16, *devs[r]));
            dsts.push_back(amiom::create_device_tensor(Shape{0u, 128u}, DataType::BF16, *devs[r]));
        }
        for (int r = 0; r < world_size; ++r) {
            amiom::ops::p2p_allreduce(ctx, r, srcs[r], dsts[r]);
        }
        for (int r = 0; r < world_size; ++r) {
            devs[r]->synchronize();
            CHECK(amiom::ops::detail::read_p2p_error_flag(ctx, r) == 0u);
        }
    }

    // Sweep {4, 10, 16, 32, 64} KiB out-of-place and in-place, plus mixed payload order
    const std::array<std::size_t, 6> payload_bytes_list{4096u, 10240u, 16384u, 32768u, 65536u, 4096u};
    for (std::size_t tc = 0u; tc < payload_bytes_list.size(); ++tc) {
        const std::size_t bytes = payload_bytes_list[tc];
        const std::size_t numel = bytes / sizeof(amiom::BFloat16);
        const Shape shape{1u, numel};

        std::vector<std::vector<amiom::BFloat16>> host_in(static_cast<std::size_t>(world_size));
        std::vector<amiom::Tensor> srcs;
        std::vector<amiom::Tensor> dsts;
        for (int r = 0; r < world_size; ++r) {
            host_in[static_cast<std::size_t>(r)] = make_bf16_data(
                numel, 1000u + static_cast<std::uint32_t>(tc) * 37u + static_cast<std::uint32_t>(r) * 13u);
            srcs.push_back(
                amiom::Tensor::from_vector<amiom::BFloat16>(
                    host_in[static_cast<std::size_t>(r)], shape, DataType::BF16, *devs[r]));
            dsts.push_back(amiom::zeros(shape, DataType::BF16, *devs[r]));
        }

        // Out-of-place
        for (int r = 0; r < world_size; ++r) {
            amiom::ops::p2p_allreduce(ctx, r, srcs[r], dsts[r]);
        }
        const std::vector<double> ref = allreduce_ref_f64(host_in);
        std::vector<amiom::BFloat16> rank0_out;
        for (int r = 0; r < world_size; ++r) {
            devs[r]->synchronize();
            CHECK(amiom::ops::detail::read_p2p_error_flag(ctx, r) == 0u);
            const auto got = dsts[r].to_vector<amiom::BFloat16>();
            CHECK(relative_l2_bf16_vs_f64(got, ref) <= 1e-6);
            if (r == 0) {
                rank0_out = got;
            } else {
                CHECK(got == rank0_out);
            }
        }

        // In-place (dst == src)
        for (int r = 0; r < world_size; ++r) {
            amiom::ops::p2p_allreduce(ctx, r, srcs[r], srcs[r]);
        }
        for (int r = 0; r < world_size; ++r) {
            devs[r]->synchronize();
            CHECK(amiom::ops::detail::read_p2p_error_flag(ctx, r) == 0u);
            const auto got = srcs[r].to_vector<amiom::BFloat16>();
            CHECK(relative_l2_bf16_vs_f64(got, ref) <= 1e-6);
            CHECK(got == rank0_out);
        }
    }

    // Aligned non-zero-offset Tensor::view() + poisoned pad rows (and odd width tail)
    for (const std::size_t width : {std::size_t{2560u}, std::size_t{333u}}) {
        const std::size_t pad_rows = 2u;
        const std::size_t active_rows = 3u;
        const std::size_t total_rows = pad_rows + active_rows + pad_rows;
        const amiom::BFloat16 poison = amiom::BFloat16::from_float_rne(123.5f);

        std::vector<std::vector<amiom::BFloat16>> active_host(static_cast<std::size_t>(world_size));
        std::vector<amiom::Tensor> src_backing;
        std::vector<amiom::Tensor> dst_backing;
        std::vector<amiom::Tensor> src_views;
        std::vector<amiom::Tensor> dst_views;

        const std::size_t offset_bytes = pad_rows * width * sizeof(amiom::BFloat16);
        for (int r = 0; r < world_size; ++r) {
            active_host[static_cast<std::size_t>(r)] = make_bf16_data(
                active_rows * width, 7000u + static_cast<std::uint32_t>(width) + static_cast<std::uint32_t>(r) * 19u);
            std::vector<amiom::BFloat16> full_src(total_rows * width, poison);
            std::copy(
                active_host[static_cast<std::size_t>(r)].begin(),
                active_host[static_cast<std::size_t>(r)].end(),
                full_src.begin() + static_cast<std::ptrdiff_t>(pad_rows * width));
            std::vector<amiom::BFloat16> full_dst(total_rows * width, poison);

            src_backing.push_back(
                amiom::Tensor::from_vector<amiom::BFloat16>(
                    full_src, Shape{total_rows, width}, DataType::BF16, *devs[r]));
            dst_backing.push_back(
                amiom::Tensor::from_vector<amiom::BFloat16>(
                    full_dst, Shape{total_rows, width}, DataType::BF16, *devs[r]));
            src_views.push_back(src_backing.back().view(offset_bytes, Shape{active_rows, width}, DataType::BF16));
            dst_views.push_back(dst_backing.back().view(offset_bytes, Shape{active_rows, width}, DataType::BF16));
        }

        ctx.reset_sequence();
        for (int r = 0; r < world_size; ++r) {
            amiom::ops::p2p_allreduce(ctx, r, src_views[r], dst_views[r]);
        }
        const std::vector<double> ref = allreduce_ref_f64(active_host);
        for (int r = 0; r < world_size; ++r) {
            devs[r]->synchronize();
            CHECK(amiom::ops::detail::read_p2p_error_flag(ctx, r) == 0u);
            const auto full_got = dst_backing[r].to_vector<amiom::BFloat16>();
            for (std::size_t i = 0u; i < pad_rows * width; ++i) {
                CHECK(full_got[i] == poison);
            }
            for (std::size_t i = (pad_rows + active_rows) * width; i < total_rows * width; ++i) {
                CHECK(full_got[i] == poison);
            }
            const std::span<const amiom::BFloat16> active_got(full_got.data() + pad_rows * width, active_rows * width);
            CHECK(relative_l2_bf16_vs_f64(active_got, ref) <= 1e-6);
        }

        // In-place (src_view == dst_view) verifying pad-row isolation in src_backing
        for (int r = 0; r < world_size; ++r) {
            amiom::ops::p2p_allreduce(ctx, r, src_views[r], src_views[r]);
        }
        for (int r = 0; r < world_size; ++r) {
            devs[r]->synchronize();
            CHECK(amiom::ops::detail::read_p2p_error_flag(ctx, r) == 0u);
            const auto full_got = src_backing[r].to_vector<amiom::BFloat16>();
            for (std::size_t i = 0u; i < pad_rows * width; ++i) {
                CHECK(full_got[i] == poison);
            }
            for (std::size_t i = (pad_rows + active_rows) * width; i < total_rows * width; ++i) {
                CHECK(full_got[i] == poison);
            }
            const std::span<const amiom::BFloat16> active_got(full_got.data() + pad_rows * width, active_rows * width);
            CHECK(relative_l2_bf16_vs_f64(active_got, ref) <= 1e-6);
        }
    }
}

void run_fused_correctness_tests(int world_size) {
    REQUIRE(amiom::Device::device_count() >= world_size);
    std::vector<std::unique_ptr<amiom::Device>> owned_devs;
    std::vector<amiom::Device*> devs;
    owned_devs.reserve(static_cast<std::size_t>(world_size));
    devs.reserve(static_cast<std::size_t>(world_size));
    for (int r = 0; r < world_size; ++r) {
        owned_devs.push_back(std::make_unique<amiom::Device>(r));
        devs.push_back(owned_devs.back().get());
    }

    amiom::ops::P2pArContext ctx(devs, P2pArConfig{.max_payload_bytes = 65536u});

    // Zero-row (R == 0) no-op
    {
        for (int r = 0; r < world_size; ++r) {
            auto src = amiom::create_device_tensor(Shape{0u, 128u}, DataType::BF16, *devs[r]);
            auto res = amiom::create_device_tensor(Shape{0u, 4u, 128u}, DataType::F32, *devs[r]);
            auto post = amiom::create_device_tensor(Shape{0u, 4u}, DataType::F32, *devs[r]);
            auto comb = amiom::create_device_tensor(Shape{0u, 4u, 4u}, DataType::F32, *devs[r]);
            auto pre = amiom::create_device_tensor(Shape{0u, 4u}, DataType::F32, *devs[r]);
            auto wt = amiom::create_device_tensor(Shape{128u}, DataType::BF16, *devs[r]);
            auto sout = amiom::create_device_tensor(Shape{0u, 4u, 128u}, DataType::F32, *devs[r]);
            auto nout = amiom::create_device_tensor(Shape{0u, 128u}, DataType::BF16, *devs[r]);
            amiom::ops::p2p_allreduce_mhc_rmsnorm(ctx, r, src, res, post, comb, pre, wt, sout, nout);
        }
        for (int r = 0; r < world_size; ++r) {
            devs[r]->synchronize();
            CHECK(amiom::ops::detail::read_p2p_error_flag(ctx, r) == 0u);
        }
    }

    struct FusedCase {
        std::size_t rows;
        std::size_t width;
        DataType weight_dtype;
        DataType out_dtype;
        bool in_place;
    };
    const std::array<FusedCase, 7> cases{{
        {.rows = 1u, .width = 5120u, .weight_dtype = DataType::BF16, .out_dtype = DataType::BF16, .in_place = false},
        {.rows = 2u, .width = 5120u, .weight_dtype = DataType::F32, .out_dtype = DataType::F32, .in_place = false},
        {.rows = 4u, .width = 5120u, .weight_dtype = DataType::BF16, .out_dtype = DataType::F32, .in_place = false},
        {.rows = 3u, .width = 5120u, .weight_dtype = DataType::F32, .out_dtype = DataType::BF16, .in_place = true},
        {.rows = 3u, .width = 333u, .weight_dtype = DataType::BF16, .out_dtype = DataType::BF16, .in_place = false},
        {.rows = 2u, .width = 8448u, .weight_dtype = DataType::F32, .out_dtype = DataType::F32, .in_place = false},
        {.rows = 2u, .width = 8448u, .weight_dtype = DataType::BF16, .out_dtype = DataType::BF16, .in_place = true},
    }};

    for (std::size_t ci = 0u; ci < cases.size(); ++ci) {
        const auto& c = cases[ci];
        const std::uint32_t seed_base = 20000u + static_cast<std::uint32_t>(ci * 101u);

        const auto h_res = make_f32_data(c.rows * 4u * c.width, seed_base + 1u);
        const auto h_post = make_f32_data(c.rows * 4u, seed_base + 2u, 1.5f);
        const auto h_comb = make_f32_data(c.rows * 16u, seed_base + 3u, 0.5f);
        const auto h_pre = make_f32_data(c.rows * 4u, seed_base + 4u, 1.5f);
        const auto h_wt_f32 = make_f32_data(c.width, seed_base + 5u, 1.5f);
        std::vector<amiom::BFloat16> h_wt_bf16(c.width);
        for (std::size_t i = 0u; i < c.width; ++i) {
            h_wt_bf16[i] = amiom::BFloat16::from_float_rne(h_wt_f32[i]);
        }

        std::vector<amiom::Tensor> srcs;
        std::vector<amiom::Tensor> srcs_unfused;
        std::vector<amiom::Tensor> ar_unfused;
        std::vector<amiom::Tensor> residuals;
        std::vector<amiom::Tensor> posts;
        std::vector<amiom::Tensor> combs;
        std::vector<amiom::Tensor> pres;
        std::vector<amiom::Tensor> wts;
        std::vector<amiom::Tensor> fused_souts;
        std::vector<amiom::Tensor> fused_nouts;

        for (int r = 0; r < world_size; ++r) {
            const auto h_src = make_bf16_data(c.rows * c.width, seed_base + 10u + static_cast<std::uint32_t>(r * 7u));
            srcs.push_back(
                amiom::Tensor::from_vector<amiom::BFloat16>(h_src, Shape{c.rows, c.width}, DataType::BF16, *devs[r]));
            srcs_unfused.push_back(
                amiom::Tensor::from_vector<amiom::BFloat16>(h_src, Shape{c.rows, c.width}, DataType::BF16, *devs[r]));
            ar_unfused.push_back(amiom::zeros(Shape{c.rows, c.width}, DataType::BF16, *devs[r]));
            residuals.push_back(
                amiom::Tensor::from_vector<float>(h_res, Shape{c.rows, 4u, c.width}, DataType::F32, *devs[r]));
            posts.push_back(amiom::Tensor::from_vector<float>(h_post, Shape{c.rows, 4u}, DataType::F32, *devs[r]));
            combs.push_back(amiom::Tensor::from_vector<float>(h_comb, Shape{c.rows, 4u, 4u}, DataType::F32, *devs[r]));
            pres.push_back(amiom::Tensor::from_vector<float>(h_pre, Shape{c.rows, 4u}, DataType::F32, *devs[r]));
            if (c.weight_dtype == DataType::BF16) {
                wts.push_back(
                    amiom::Tensor::from_vector<amiom::BFloat16>(h_wt_bf16, Shape{c.width}, DataType::BF16, *devs[r]));
            } else {
                wts.push_back(amiom::Tensor::from_vector<float>(h_wt_f32, Shape{c.width}, DataType::F32, *devs[r]));
            }
            if (!c.in_place) {
                fused_souts.push_back(amiom::zeros(Shape{c.rows, 4u, c.width}, DataType::F32, *devs[r]));
                fused_nouts.push_back(amiom::zeros(Shape{c.rows, c.width}, c.out_dtype, *devs[r]));
            }
        }

        // Unfused reference on all ranks via p2p_allreduce + OP-MHC + OP-RMSNORM
        for (int r = 0; r < world_size; ++r) {
            amiom::ops::p2p_allreduce(ctx, r, srcs_unfused[r], ar_unfused[r]);
        }
        for (int r = 0; r < world_size; ++r) {
            devs[r]->synchronize();
        }
        const amiom::Tensor ref_streams = amiom::ops::hc_post(ar_unfused[0], residuals[0], posts[0], combs[0]);
        const amiom::Tensor ref_collapsed = amiom::ops::hc_pre(ref_streams, pres[0]);
        const amiom::Tensor ref_norm = amiom::ops::rmsnorm(ref_collapsed, wts[0], c.out_dtype, kDefaultP2pRmsNormEps);
        devs[0]->synchronize();
        const auto ref_streams_vec = ref_streams.to_vector<float>();

        // Fused op across all ranks
        for (int r = 0; r < world_size; ++r) {
            amiom::Tensor& sout = c.in_place ? residuals[r] : fused_souts[r];
            amiom::Tensor& nout = c.in_place ? srcs[r] : fused_nouts[r];
            amiom::ops::p2p_allreduce_mhc_rmsnorm(
                ctx, r, srcs[r], residuals[r], posts[r], combs[r], pres[r], wts[r], sout, nout, kDefaultP2pRmsNormEps);
        }

        std::vector<float> rank0_streams;
        std::vector<float> rank0_norm_f32;
        std::vector<amiom::BFloat16> rank0_norm_bf16;
        for (int r = 0; r < world_size; ++r) {
            devs[r]->synchronize();
            CHECK(amiom::ops::detail::read_p2p_error_flag(ctx, r) == 0u);
            const amiom::Tensor& sout = c.in_place ? residuals[r] : fused_souts[r];
            const amiom::Tensor& nout = c.in_place ? srcs[r] : fused_nouts[r];

            const auto got_streams = sout.to_vector<float>();
            CHECK(relative_l2_f32(got_streams, ref_streams_vec) <= 1e-5);
            if (r == 0) {
                rank0_streams = got_streams;
            } else {
                CHECK(got_streams == rank0_streams);
            }

            if (c.out_dtype == DataType::F32) {
                const auto ref_norm_vec = ref_norm.to_vector<float>();
                const auto got_norm = nout.to_vector<float>();
                CHECK(relative_l2_f32(got_norm, ref_norm_vec) <= 1e-5);
                if (r == 0) {
                    rank0_norm_f32 = got_norm;
                } else {
                    CHECK(got_norm == rank0_norm_f32);
                }
            } else {
                const auto ref_norm_vec = ref_norm.to_vector<amiom::BFloat16>();
                const auto got_norm = nout.to_vector<amiom::BFloat16>();
                CHECK(relative_l2_bf16(got_norm, ref_norm_vec) <= 1e-3);
                if (r == 0) {
                    rank0_norm_bf16 = got_norm;
                } else {
                    CHECK(got_norm == rank0_norm_bf16);
                }
            }
        }
    }

    // Non-zero-offset Tensor::view() + poisoned pad rows on fused op
    {
        const std::size_t pad_rows = 1u;
        const std::size_t active_rows = 2u;
        const std::size_t total_rows = pad_rows + active_rows + pad_rows;
        const std::size_t width = 5120u;
        const float f32_poison = -777.25f;
        const amiom::BFloat16 bf16_poison = amiom::BFloat16::from_float_rne(-256.0f);

        const auto h_res_act = make_f32_data(active_rows * 4u * width, 41001u);
        const auto h_post_act = make_f32_data(active_rows * 4u, 41002u, 1.25f);
        const auto h_comb_act = make_f32_data(active_rows * 16u, 41003u, 0.5f);
        const auto h_pre_act = make_f32_data(active_rows * 4u, 41004u, 1.25f);
        const auto h_wt_bf16 = make_bf16_data(width, 41005u);

        std::vector<amiom::Tensor> src_back;
        std::vector<amiom::Tensor> res_back;
        std::vector<amiom::Tensor> sout_back;
        std::vector<amiom::Tensor> nout_back;
        std::vector<amiom::Tensor> src_v;
        std::vector<amiom::Tensor> res_v;
        std::vector<amiom::Tensor> sout_v;
        std::vector<amiom::Tensor> nout_v;
        std::vector<amiom::Tensor> post_t;
        std::vector<amiom::Tensor> comb_t;
        std::vector<amiom::Tensor> pre_t;
        std::vector<amiom::Tensor> wt_t;
        std::vector<amiom::Tensor> ar_ref;

        for (int r = 0; r < world_size; ++r) {
            const auto h_src_act = make_bf16_data(active_rows * width, 42000u + static_cast<std::uint32_t>(r * 17u));
            std::vector<amiom::BFloat16> full_src(total_rows * width, bf16_poison);
            std::copy(
                h_src_act.begin(), h_src_act.end(), full_src.begin() + static_cast<std::ptrdiff_t>(pad_rows * width));
            std::vector<float> full_res(total_rows * 4u * width, f32_poison);
            std::copy(
                h_res_act.begin(),
                h_res_act.end(),
                full_res.begin() + static_cast<std::ptrdiff_t>(pad_rows * 4u * width));
            std::vector<float> full_sout(total_rows * 4u * width, f32_poison);
            std::vector<amiom::BFloat16> full_nout(total_rows * width, bf16_poison);

            src_back.push_back(
                amiom::Tensor::from_vector<amiom::BFloat16>(
                    full_src, Shape{total_rows, width}, DataType::BF16, *devs[r]));
            res_back.push_back(
                amiom::Tensor::from_vector<float>(full_res, Shape{total_rows, 4u, width}, DataType::F32, *devs[r]));
            sout_back.push_back(
                amiom::Tensor::from_vector<float>(full_sout, Shape{total_rows, 4u, width}, DataType::F32, *devs[r]));
            nout_back.push_back(
                amiom::Tensor::from_vector<amiom::BFloat16>(
                    full_nout, Shape{total_rows, width}, DataType::BF16, *devs[r]));

            src_v.push_back(src_back.back().view(
                pad_rows * width * sizeof(amiom::BFloat16), Shape{active_rows, width}, DataType::BF16));
            res_v.push_back(res_back.back().view(
                pad_rows * 4u * width * sizeof(float), Shape{active_rows, 4u, width}, DataType::F32));
            sout_v.push_back(sout_back.back().view(
                pad_rows * 4u * width * sizeof(float), Shape{active_rows, 4u, width}, DataType::F32));
            nout_v.push_back(nout_back.back().view(
                pad_rows * width * sizeof(amiom::BFloat16), Shape{active_rows, width}, DataType::BF16));

            post_t.push_back(
                amiom::Tensor::from_vector<float>(h_post_act, Shape{active_rows, 4u}, DataType::F32, *devs[r]));
            comb_t.push_back(
                amiom::Tensor::from_vector<float>(h_comb_act, Shape{active_rows, 4u, 4u}, DataType::F32, *devs[r]));
            pre_t.push_back(
                amiom::Tensor::from_vector<float>(h_pre_act, Shape{active_rows, 4u}, DataType::F32, *devs[r]));
            wt_t.push_back(
                amiom::Tensor::from_vector<amiom::BFloat16>(h_wt_bf16, Shape{width}, DataType::BF16, *devs[r]));
            ar_ref.push_back(amiom::zeros(Shape{active_rows, width}, DataType::BF16, *devs[r]));
        }

        for (int r = 0; r < world_size; ++r) {
            amiom::ops::p2p_allreduce(ctx, r, src_v[r], ar_ref[r]);
        }
        for (int r = 0; r < world_size; ++r) {
            devs[r]->synchronize();
        }
        const amiom::Tensor ref_streams = amiom::ops::hc_post(ar_ref[0], res_v[0], post_t[0], comb_t[0]);
        const amiom::Tensor ref_collapsed = amiom::ops::hc_pre(ref_streams, pre_t[0]);
        const amiom::Tensor ref_norm =
            amiom::ops::rmsnorm(ref_collapsed, wt_t[0], DataType::BF16, kDefaultP2pRmsNormEps);
        devs[0]->synchronize();
        const auto ref_streams_vec = ref_streams.to_vector<float>();
        const auto ref_norm_vec = ref_norm.to_vector<amiom::BFloat16>();

        for (int r = 0; r < world_size; ++r) {
            amiom::ops::p2p_allreduce_mhc_rmsnorm(
                ctx,
                r,
                src_v[r],
                res_v[r],
                post_t[r],
                comb_t[r],
                pre_t[r],
                wt_t[r],
                sout_v[r],
                nout_v[r],
                kDefaultP2pRmsNormEps);
        }
        for (int r = 0; r < world_size; ++r) {
            devs[r]->synchronize();
            CHECK(amiom::ops::detail::read_p2p_error_flag(ctx, r) == 0u);
            const auto full_s = sout_back[r].to_vector<float>();
            const auto full_n = nout_back[r].to_vector<amiom::BFloat16>();

            for (std::size_t i = 0u; i < pad_rows * 4u * width; ++i) {
                CHECK(full_s[i] == f32_poison);
            }
            for (std::size_t i = (pad_rows + active_rows) * 4u * width; i < total_rows * 4u * width; ++i) {
                CHECK(full_s[i] == f32_poison);
            }
            for (std::size_t i = 0u; i < pad_rows * width; ++i) {
                CHECK(full_n[i] == bf16_poison);
            }
            for (std::size_t i = (pad_rows + active_rows) * width; i < total_rows * width; ++i) {
                CHECK(full_n[i] == bf16_poison);
            }

            const std::span<const float> active_s(full_s.data() + pad_rows * 4u * width, active_rows * 4u * width);
            const std::span<const amiom::BFloat16> active_n(full_n.data() + pad_rows * width, active_rows * width);
            CHECK(relative_l2_f32(active_s, ref_streams_vec) <= 1e-5);
            CHECK(relative_l2_bf16(active_n, ref_norm_vec) <= 1e-3);
        }
    }
}

void run_graph_replay_tests(int world_size) {
    REQUIRE(amiom::Device::device_count() >= world_size);
    std::vector<std::unique_ptr<amiom::Device>> owned_devs;
    std::vector<amiom::Device*> devs;
    owned_devs.reserve(static_cast<std::size_t>(world_size));
    devs.reserve(static_cast<std::size_t>(world_size));
    for (int r = 0; r < world_size; ++r) {
        owned_devs.push_back(std::make_unique<amiom::Device>(r));
        devs.push_back(owned_devs.back().get());
    }

    constexpr std::size_t kRows = 1u;
    constexpr std::size_t kWidth = 5120u;  // 10 KiB decode payload
    constexpr int kTotalReplays = 10000;
    constexpr int kBatchSize = 500;

    amiom::ops::P2pArContext ctx(devs, P2pArConfig{.max_payload_bytes = 65536u});

    const auto h_res = make_f32_data(kRows * 4u * kWidth, 61001u);
    const auto h_post = make_f32_data(kRows * 4u, 61002u, 1.25f);
    const auto h_comb = make_f32_data(kRows * 16u, 61003u, 0.5f);
    const auto h_pre = make_f32_data(kRows * 4u, 61004u, 1.25f);
    const auto h_wt = make_bf16_data(kWidth, 61005u);

    std::vector<std::vector<amiom::BFloat16>> h_src_init(static_cast<std::size_t>(world_size));
    std::vector<std::vector<amiom::BFloat16>> h_src_final(static_cast<std::size_t>(world_size));
    std::vector<amiom::Tensor> srcs;
    std::vector<amiom::Tensor> ar_dsts;
    std::vector<amiom::Tensor> residuals;
    std::vector<amiom::Tensor> posts;
    std::vector<amiom::Tensor> combs;
    std::vector<amiom::Tensor> pres;
    std::vector<amiom::Tensor> wts;
    std::vector<amiom::Tensor> souts;
    std::vector<amiom::Tensor> nouts;
    std::vector<std::unique_ptr<amiom::Graph>> graphs;

    for (int r = 0; r < world_size; ++r) {
        h_src_init[static_cast<std::size_t>(r)] =
            make_bf16_data(kRows * kWidth, 62000u + static_cast<std::uint32_t>(r * 23u));
        h_src_final[static_cast<std::size_t>(r)] =
            make_bf16_data(kRows * kWidth, 63000u + static_cast<std::uint32_t>(r * 29u));

        srcs.push_back(
            amiom::Tensor::from_vector<amiom::BFloat16>(
                h_src_init[static_cast<std::size_t>(r)], Shape{kRows, kWidth}, DataType::BF16, *devs[r]));
        ar_dsts.push_back(amiom::zeros(Shape{kRows, kWidth}, DataType::BF16, *devs[r]));
        residuals.push_back(
            amiom::Tensor::from_vector<float>(h_res, Shape{kRows, 4u, kWidth}, DataType::F32, *devs[r]));
        posts.push_back(amiom::Tensor::from_vector<float>(h_post, Shape{kRows, 4u}, DataType::F32, *devs[r]));
        combs.push_back(amiom::Tensor::from_vector<float>(h_comb, Shape{kRows, 4u, 4u}, DataType::F32, *devs[r]));
        pres.push_back(amiom::Tensor::from_vector<float>(h_pre, Shape{kRows, 4u}, DataType::F32, *devs[r]));
        wts.push_back(amiom::Tensor::from_vector<amiom::BFloat16>(h_wt, Shape{kWidth}, DataType::BF16, *devs[r]));
        souts.push_back(amiom::zeros(Shape{kRows, 4u, kWidth}, DataType::F32, *devs[r]));
        nouts.push_back(amiom::zeros(Shape{kRows, kWidth}, DataType::BF16, *devs[r]));
        graphs.push_back(std::make_unique<amiom::Graph>(*devs[r]));
    }

    // Record pre-capture device allocations to assert zero allocations during capture and replay.
    std::vector<std::size_t> alloc_before(static_cast<std::size_t>(world_size), 0u);
    for (int r = 0; r < world_size; ++r) {
        devs[r]->synchronize();
        alloc_before[static_cast<std::size_t>(r)] = devs[r]->allocated_bytes();
    }

    // Capture independent per-rank graphs containing both p2p_allreduce and p2p_allreduce_mhc_rmsnorm.
    for (int r = 0; r < world_size; ++r) {
        amiom::Stream& st = devs[r]->compute_stream();
        graphs[r]->begin_capture(st);
        amiom::ops::p2p_allreduce(ctx, r, srcs[r], ar_dsts[r], &st);
        amiom::ops::p2p_allreduce_mhc_rmsnorm(
            ctx,
            r,
            srcs[r],
            residuals[r],
            posts[r],
            combs[r],
            pres[r],
            wts[r],
            souts[r],
            nouts[r],
            kDefaultP2pRmsNormEps,
            &st);
        graphs[r]->end_capture(st);
        CHECK(graphs[r]->is_captured());
        CHECK(devs[r]->allocated_bytes() == alloc_before[static_cast<std::size_t>(r)]);
    }

    // Replay 9,999 times in back-to-back async batches, then mutate inputs and run replay #10,000.
    int completed = 0;
    while (completed < kTotalReplays - 1) {
        const int chunk = std::min(kBatchSize, (kTotalReplays - 1) - completed);
        for (int i = 0; i < chunk; ++i) {
            for (int r = 0; r < world_size; ++r) {
                graphs[r]->replay(devs[r]->compute_stream());
            }
        }
        for (int r = 0; r < world_size; ++r) {
            devs[r]->compute_stream().synchronize();
        }
        completed += chunk;
    }

    // Mutate preallocated inputs in place before the final replay to prove fresh execution.
    for (int r = 0; r < world_size; ++r) {
        amiom::copy_to_device(
            devs[r]->compute_stream(),
            std::as_bytes(std::span<const amiom::BFloat16>(h_src_final[static_cast<std::size_t>(r)])),
            srcs[r],
            0u);
        devs[r]->compute_stream().synchronize();
    }
    for (int r = 0; r < world_size; ++r) {
        graphs[r]->replay(devs[r]->compute_stream());
    }
    for (int r = 0; r < world_size; ++r) {
        devs[r]->compute_stream().synchronize();
        CHECK(devs[r]->allocated_bytes() == alloc_before[static_cast<std::size_t>(r)]);
        CHECK(amiom::ops::detail::read_p2p_error_flag(ctx, r) == 0u);
    }

    // Verify exact final AR and fused outputs against host/unfused reference on the mutated final inputs.
    const std::vector<double> ar_ref = allreduce_ref_f64(h_src_final);
    const amiom::Tensor ref_streams = amiom::ops::hc_post(ar_dsts[0], residuals[0], posts[0], combs[0]);
    const amiom::Tensor ref_collapsed = amiom::ops::hc_pre(ref_streams, pres[0]);
    const amiom::Tensor ref_norm = amiom::ops::rmsnorm(ref_collapsed, wts[0], DataType::BF16, kDefaultP2pRmsNormEps);
    devs[0]->synchronize();
    const auto ref_streams_vec = ref_streams.to_vector<float>();
    const auto ref_norm_vec = ref_norm.to_vector<amiom::BFloat16>();

    for (int r = 0; r < world_size; ++r) {
        const auto got_ar = ar_dsts[r].to_vector<amiom::BFloat16>();
        const auto got_s = souts[r].to_vector<float>();
        const auto got_n = nouts[r].to_vector<amiom::BFloat16>();
        CHECK(relative_l2_bf16_vs_f64(got_ar, ar_ref) <= 1e-6);
        CHECK(relative_l2_f32(got_s, ref_streams_vec) <= 1e-5);
        CHECK(relative_l2_bf16(got_n, ref_norm_vec) <= 1e-3);
    }
}

void run_peer_vram_live_or_skip_test(int world_size) {
    REQUIRE(amiom::Device::device_count() >= world_size);
    std::vector<std::unique_ptr<amiom::Device>> owned_devs;
    std::vector<amiom::Device*> devs;
    owned_devs.reserve(static_cast<std::size_t>(world_size));
    devs.reserve(static_cast<std::size_t>(world_size));
    for (int r = 0; r < world_size; ++r) {
        owned_devs.push_back(std::make_unique<amiom::Device>(r));
        devs.push_back(owned_devs.back().get());
    }

    if (!all_pairs_can_access_peer(devs)) {
        CHECK_THROWS_AS(
            amiom::ops::P2pArContext(devs, P2pArConfig{.transport = P2pTransport::PeerVramUncached}),
            std::runtime_error);
        std::printf(
            "[SKIP] live PeerVramUncached (%d-GPU): hipDeviceCanAccessPeer == 0 (ReBAR disabled); "
            "PeerVramUncached kernels compiled and CoherentShm verified\n",
            world_size);
        return;
    }

    amiom::ops::P2pArContext ctx(
        devs, P2pArConfig{.max_payload_bytes = 65536u, .transport = P2pTransport::PeerVramUncached});
    CHECK(ctx.active_transport() == P2pTransport::PeerVramUncached);

    constexpr std::size_t kRows = 2u;
    constexpr std::size_t kWidth = 5120u;
    std::vector<std::vector<amiom::BFloat16>> host_in(static_cast<std::size_t>(world_size));
    std::vector<amiom::Tensor> srcs;
    std::vector<amiom::Tensor> dsts;
    std::vector<amiom::Tensor> residuals;
    std::vector<amiom::Tensor> posts;
    std::vector<amiom::Tensor> combs;
    std::vector<amiom::Tensor> pres;
    std::vector<amiom::Tensor> wts;
    std::vector<amiom::Tensor> souts;
    std::vector<amiom::Tensor> nouts;

    const auto h_res = make_f32_data(kRows * 4u * kWidth, 71001u);
    const auto h_post = make_f32_data(kRows * 4u, 71002u, 1.25f);
    const auto h_comb = make_f32_data(kRows * 16u, 71003u, 0.5f);
    const auto h_pre = make_f32_data(kRows * 4u, 71004u, 1.25f);
    const auto h_wt = make_bf16_data(kWidth, 71005u);

    for (int r = 0; r < world_size; ++r) {
        host_in[static_cast<std::size_t>(r)] =
            make_bf16_data(kRows * kWidth, 72000u + static_cast<std::uint32_t>(r * 31u));
        srcs.push_back(
            amiom::Tensor::from_vector<amiom::BFloat16>(
                host_in[static_cast<std::size_t>(r)], Shape{kRows, kWidth}, DataType::BF16, *devs[r]));
        dsts.push_back(amiom::zeros(Shape{kRows, kWidth}, DataType::BF16, *devs[r]));
        residuals.push_back(
            amiom::Tensor::from_vector<float>(h_res, Shape{kRows, 4u, kWidth}, DataType::F32, *devs[r]));
        posts.push_back(amiom::Tensor::from_vector<float>(h_post, Shape{kRows, 4u}, DataType::F32, *devs[r]));
        combs.push_back(amiom::Tensor::from_vector<float>(h_comb, Shape{kRows, 4u, 4u}, DataType::F32, *devs[r]));
        pres.push_back(amiom::Tensor::from_vector<float>(h_pre, Shape{kRows, 4u}, DataType::F32, *devs[r]));
        wts.push_back(amiom::Tensor::from_vector<amiom::BFloat16>(h_wt, Shape{kWidth}, DataType::BF16, *devs[r]));
        souts.push_back(amiom::zeros(Shape{kRows, 4u, kWidth}, DataType::F32, *devs[r]));
        nouts.push_back(amiom::zeros(Shape{kRows, kWidth}, DataType::BF16, *devs[r]));
    }

    for (int r = 0; r < world_size; ++r) {
        amiom::ops::p2p_allreduce(ctx, r, srcs[r], dsts[r]);
    }
    const std::vector<double> ar_ref = allreduce_ref_f64(host_in);
    for (int r = 0; r < world_size; ++r) {
        devs[r]->synchronize();
        CHECK(amiom::ops::detail::read_p2p_error_flag(ctx, r) == 0u);
        CHECK(relative_l2_bf16_vs_f64(dsts[r].to_vector<amiom::BFloat16>(), ar_ref) <= 1e-6);
    }

    const amiom::Tensor ref_streams = amiom::ops::hc_post(dsts[0], residuals[0], posts[0], combs[0]);
    const amiom::Tensor ref_collapsed = amiom::ops::hc_pre(ref_streams, pres[0]);
    const amiom::Tensor ref_norm = amiom::ops::rmsnorm(ref_collapsed, wts[0], DataType::BF16, kDefaultP2pRmsNormEps);
    devs[0]->synchronize();
    const auto ref_streams_vec = ref_streams.to_vector<float>();
    const auto ref_norm_vec = ref_norm.to_vector<amiom::BFloat16>();

    for (int r = 0; r < world_size; ++r) {
        amiom::ops::p2p_allreduce_mhc_rmsnorm(
            ctx,
            r,
            srcs[r],
            residuals[r],
            posts[r],
            combs[r],
            pres[r],
            wts[r],
            souts[r],
            nouts[r],
            kDefaultP2pRmsNormEps);
    }
    for (int r = 0; r < world_size; ++r) {
        devs[r]->synchronize();
        CHECK(amiom::ops::detail::read_p2p_error_flag(ctx, r) == 0u);
        CHECK(relative_l2_f32(souts[r].to_vector<float>(), ref_streams_vec) <= 1e-5);
        CHECK(relative_l2_bf16(nouts[r].to_vector<amiom::BFloat16>(), ref_norm_vec) <= 1e-3);
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("validate_p2p_context_config accepts valid 2-GPU and 4-GPU configs and rejects invalid ones") {
        const int d0 = 0;
        const int d1 = 1;
        const int d2 = 2;
        const int d3 = 3;
        const std::array<P2pDeviceDesc, 2> two{{{.device = &d0, .ordinal = 0}, {.device = &d1, .ordinal = 1}}};
        const std::array<P2pDeviceDesc, 4> four{{
            {.device = &d0, .ordinal = 0},
            {.device = &d1, .ordinal = 1},
            {.device = &d2, .ordinal = 2},
            {.device = &d3, .ordinal = 3},
        }};

        CHECK_NOTHROW(validate_p2p_context_config(two, P2pArConfig{}));
        CHECK_NOTHROW(validate_p2p_context_config(four, P2pArConfig{}));

        // World sizes outside {2, 4}
        CHECK_THROWS_AS(validate_p2p_context_config({}, P2pArConfig{}), std::invalid_argument);
        const std::array<P2pDeviceDesc, 1> one{{{.device = &d0, .ordinal = 0}}};
        CHECK_THROWS_AS(validate_p2p_context_config(one, P2pArConfig{}), std::invalid_argument);
        const std::array<P2pDeviceDesc, 3> three{{
            {.device = &d0, .ordinal = 0},
            {.device = &d1, .ordinal = 1},
            {.device = &d2, .ordinal = 2},
        }};
        CHECK_THROWS_AS(validate_p2p_context_config(three, P2pArConfig{}), std::invalid_argument);
        const int d4 = 4;
        const std::array<P2pDeviceDesc, 5> five{{
            {.device = &d0, .ordinal = 0},
            {.device = &d1, .ordinal = 1},
            {.device = &d2, .ordinal = 2},
            {.device = &d3, .ordinal = 3},
            {.device = &d4, .ordinal = 4},
        }};
        CHECK_THROWS_AS(validate_p2p_context_config(five, P2pArConfig{}), std::invalid_argument);

        // Null Device*, negative ordinal, duplicate Device*, duplicate ordinal
        const std::array<P2pDeviceDesc, 2> null_dev{{{.device = nullptr, .ordinal = 0}, {.device = &d1, .ordinal = 1}}};
        CHECK_THROWS_AS(validate_p2p_context_config(null_dev, P2pArConfig{}), std::invalid_argument);

        const std::array<P2pDeviceDesc, 2> neg_ord{{{.device = &d0, .ordinal = -1}, {.device = &d1, .ordinal = 1}}};
        CHECK_THROWS_AS(validate_p2p_context_config(neg_ord, P2pArConfig{}), std::invalid_argument);

        const std::array<P2pDeviceDesc, 2> dup_ptr{{{.device = &d0, .ordinal = 0}, {.device = &d0, .ordinal = 1}}};
        CHECK_THROWS_AS(validate_p2p_context_config(dup_ptr, P2pArConfig{}), std::invalid_argument);

        const std::array<P2pDeviceDesc, 2> dup_ord{{{.device = &d0, .ordinal = 0}, {.device = &d1, .ordinal = 0}}};
        CHECK_THROWS_AS(validate_p2p_context_config(dup_ord, P2pArConfig{}), std::invalid_argument);

        // Invalid config parameters
        CHECK_THROWS_AS(validate_p2p_context_config(two, P2pArConfig{.max_payload_bytes = 0u}), std::invalid_argument);
        CHECK_THROWS_AS(validate_p2p_context_config(two, P2pArConfig{.timeout_ms = 0u}), std::invalid_argument);
        CHECK_THROWS_AS(
            validate_p2p_context_config(two, P2pArConfig{.max_payload_bytes = std::numeric_limits<std::size_t>::max()}),
            std::invalid_argument);
    }

    TEST_CASE("select_p2p_transport honors Auto, CoherentShm, and PeerVramUncached across capability matrices") {
        // 2x2 matrices
        const std::array<int, 4> p2p2_all{0, 1, 1, 0};
        const std::array<int, 4> p2p2_none{0, 0, 0, 0};
        const std::array<int, 4> p2p2_asym{0, 1, 0, 0};

        CHECK(select_p2p_transport(P2pTransport::Auto, 2, p2p2_all) == P2pTransport::PeerVramUncached);
        CHECK(select_p2p_transport(P2pTransport::Auto, 2, p2p2_none) == P2pTransport::CoherentShm);
        CHECK(select_p2p_transport(P2pTransport::Auto, 2, p2p2_asym) == P2pTransport::CoherentShm);

        CHECK(select_p2p_transport(P2pTransport::CoherentShm, 2, p2p2_all) == P2pTransport::CoherentShm);
        CHECK(select_p2p_transport(P2pTransport::CoherentShm, 2, p2p2_none) == P2pTransport::CoherentShm);

        CHECK(select_p2p_transport(P2pTransport::PeerVramUncached, 2, p2p2_all) == P2pTransport::PeerVramUncached);
        CHECK_THROWS_AS((void)select_p2p_transport(P2pTransport::PeerVramUncached, 2, p2p2_none), std::runtime_error);
        CHECK_THROWS_AS((void)select_p2p_transport(P2pTransport::PeerVramUncached, 2, p2p2_asym), std::runtime_error);

        // 4x4 matrices
        std::array<int, 16> p2p4_all{};
        p2p4_all.fill(1);
        for (std::size_t i = 0u; i < 4u; ++i) {
            p2p4_all[i * 4u + i] = 0;
        }
        auto p2p4_one_missing = p2p4_all;
        p2p4_one_missing[2 * 4 + 3] = 0;

        CHECK(select_p2p_transport(P2pTransport::Auto, 4, p2p4_all) == P2pTransport::PeerVramUncached);
        CHECK(select_p2p_transport(P2pTransport::Auto, 4, p2p4_one_missing) == P2pTransport::CoherentShm);
        CHECK(select_p2p_transport(P2pTransport::PeerVramUncached, 4, p2p4_all) == P2pTransport::PeerVramUncached);
        CHECK_THROWS_AS(
            (void)select_p2p_transport(P2pTransport::PeerVramUncached, 4, p2p4_one_missing), std::runtime_error);

        // Bad world size or matrix length
        CHECK_THROWS_AS((void)select_p2p_transport(P2pTransport::Auto, 3, p2p2_all), std::invalid_argument);
        CHECK_THROWS_AS((void)select_p2p_transport(P2pTransport::Auto, 4, p2p2_all), std::invalid_argument);
    }

    TEST_CASE("compute_p2p_layout and offset helpers compute aligned slot/rank/flag strides") {
        const P2pLayout l4 = compute_p2p_layout(4, 65536u);
        CHECK(l4.world_size == 4);
        CHECK(l4.max_payload_bytes == 65536u);
        CHECK(l4.slot_stride_bytes == 65536u);
        CHECK(l4.slot_stride_u16 == 32768u);
        CHECK(l4.slot_stride_vec4 == 4096u);
        CHECK(l4.inbox_bytes == std::size_t{kP2pSlots} * 4u * 65536u);
        CHECK(l4.flags_u64_count == std::size_t{kP2pMaxBlocks} * 4u * kP2pFlagStrideU64);
        CHECK(l4.flags_bytes == l4.flags_u64_count * sizeof(std::uint64_t));

        // Unaligned max_payload_bytes rounds up to 64 B boundary
        const P2pLayout l2 = compute_p2p_layout(2, 100u);
        CHECK(l2.slot_stride_bytes == 128u);
        CHECK(l2.slot_stride_u16 == 64u);
        CHECK(l2.slot_stride_vec4 == 8u);
        CHECK(l2.inbox_bytes == std::size_t{kP2pSlots} * 2u * 128u);

        // Slot/rank and flag offset math
        CHECK(p2p_slot_rank_byte_offset(0u, 0, 4, 65536u) == 0u);
        CHECK(p2p_slot_rank_byte_offset(2u, 3, 4, 65536u) == (2u * 4u + 3u) * 65536u);
        CHECK(p2p_flag_u64_offset(0u, 0, 4) == 0u);
        CHECK(p2p_flag_u64_offset(3u, 2, 4) == (3u * 4u + 2u) * kP2pFlagStrideU64);
        // 64 B separation between adjacent flags
        CHECK((p2p_flag_u64_offset(0u, 1, 4) - p2p_flag_u64_offset(0u, 0, 4)) * sizeof(std::uint64_t) == 64u);

        CHECK_THROWS_AS((void)compute_p2p_layout(1, 65536u), std::invalid_argument);
        CHECK_THROWS_AS((void)compute_p2p_layout(4, 0u), std::invalid_argument);
    }

    TEST_CASE("compute_ar_grid_blocks and compute_fused_grid_blocks enforce lockstep grid thresholds") {
        CHECK(compute_ar_grid_blocks(0u) == 0u);
        CHECK(compute_ar_grid_blocks(2u) == 1u);
        CHECK(compute_ar_grid_blocks(4096u) == 1u);
        CHECK(compute_ar_grid_blocks(10240u) == 1u);
        CHECK(compute_ar_grid_blocks(16383u) == 1u);
        CHECK(compute_ar_grid_blocks(16384u) == 4u);
        CHECK(compute_ar_grid_blocks(32768u) == 4u);
        CHECK(compute_ar_grid_blocks(65536u) == 4u);
        CHECK(compute_ar_grid_blocks(65538u) == 5u);
        CHECK(compute_ar_grid_blocks(262144u) == 16u);
        CHECK(compute_ar_grid_blocks(1048576u) == 16u);

        CHECK(compute_fused_grid_blocks(0u, 0u) == 0u);
        CHECK(compute_fused_grid_blocks(1u, 10240u) == 1u);
        CHECK(compute_fused_grid_blocks(1u, 32768u) == 1u);
        CHECK(compute_fused_grid_blocks(2u, 32768u) == 2u);
        CHECK(compute_fused_grid_blocks(4u, 40960u) == 4u);
        CHECK(compute_fused_grid_blocks(8u, 40960u) == 4u);
        CHECK(compute_fused_grid_blocks(32u, 327680u) == 16u);
    }

    TEST_CASE("validate_p2p_ar_inputs checks shapes, dtypes, devices, rank, payload cap, and aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf_a = 10;
        const int buf_b = 20;

        const Shape s_ok{2u, 5120u};
        const auto src = make_meta(s_ok, DataType::BF16, &dev0, &buf_a);
        const auto dst = make_meta(s_ok, DataType::BF16, &dev0, &buf_b);

        const P2pDims dims = validate_p2p_ar_inputs(4, 0, &dev0, 65536u, src, dst, &dev0);
        CHECK(dims == P2pDims{.rows = 2u, .width = 5120u, .numel = 10240u, .payload_bytes = 20480u});

        // Exact in-place src == dst allowed
        CHECK_NOTHROW((void)validate_p2p_ar_inputs(4, 0, &dev0, 65536u, src, src, nullptr));

        // Zero rows is a valid no-op
        const Shape s_zero{0u, 5120u};
        const auto src0 = make_meta(s_zero, DataType::BF16, &dev0, &buf_a);
        const auto dst0 = make_meta(s_zero, DataType::BF16, &dev0, &buf_b);
        const P2pDims d0 = validate_p2p_ar_inputs(2, 1, &dev0, 65536u, src0, dst0, nullptr);
        CHECK(d0 == P2pDims{.rows = 0u, .width = 5120u, .numel = 0u, .payload_bytes = 0u});

        // Bad world_size / rank
        CHECK_THROWS_AS((void)validate_p2p_ar_inputs(3, 0, &dev0, 65536u, src, dst, nullptr), std::invalid_argument);
        CHECK_THROWS_AS((void)validate_p2p_ar_inputs(4, -1, &dev0, 65536u, src, dst, nullptr), std::invalid_argument);
        CHECK_THROWS_AS((void)validate_p2p_ar_inputs(4, 4, &dev0, 65536u, src, dst, nullptr), std::invalid_argument);

        // Mismatched device / stream device
        const auto dst_other_dev = make_meta(s_ok, DataType::BF16, &dev1, &buf_b);
        CHECK_THROWS_AS(
            (void)validate_p2p_ar_inputs(4, 0, &dev0, 65536u, src, dst_other_dev, nullptr), std::invalid_argument);
        CHECK_THROWS_AS((void)validate_p2p_ar_inputs(4, 0, &dev1, 65536u, src, dst, nullptr), std::invalid_argument);
        CHECK_THROWS_AS((void)validate_p2p_ar_inputs(4, 0, &dev0, 65536u, src, dst, &dev1), std::invalid_argument);

        // Wrong dtype or OpaquePacked
        const auto src_f32 = make_meta(s_ok, DataType::F32, &dev0, &buf_a);
        CHECK_THROWS_AS(
            (void)validate_p2p_ar_inputs(4, 0, &dev0, 65536u, src_f32, dst, nullptr), std::invalid_argument);
        const auto dst_opaque = make_meta(s_ok, DataType::BF16, &dev0, &buf_b, 0u, StorageLayout::OpaquePacked);
        CHECK_THROWS_AS(
            (void)validate_p2p_ar_inputs(4, 0, &dev0, 65536u, src, dst_opaque, nullptr), std::invalid_argument);

        // Shape mismatch or zero width
        const Shape s_other{2u, 2560u};
        const auto dst_other_shape = make_meta(s_other, DataType::BF16, &dev0, &buf_b);
        CHECK_THROWS_AS(
            (void)validate_p2p_ar_inputs(4, 0, &dev0, 65536u, src, dst_other_shape, nullptr), std::invalid_argument);
        const Shape s_zero_d{2u, 0u};
        const auto src_zd = make_meta(s_zero_d, DataType::BF16, &dev0, &buf_a);
        const auto dst_zd = make_meta(s_zero_d, DataType::BF16, &dev0, &buf_b);
        CHECK_THROWS_AS(
            (void)validate_p2p_ar_inputs(4, 0, &dev0, 65536u, src_zd, dst_zd, nullptr), std::invalid_argument);

        // Payload exceeds max_payload_bytes
        CHECK_THROWS_AS((void)validate_p2p_ar_inputs(4, 0, &dev0, 10240u, src, dst, nullptr), std::invalid_argument);

        // Partial aliasing rejected
        const auto dst_partial = make_meta(s_ok, DataType::BF16, &dev0, &buf_a, 16u);
        CHECK_THROWS_AS(
            (void)validate_p2p_ar_inputs(4, 0, &dev0, 65536u, src, dst_partial, nullptr), std::invalid_argument);
    }

    TEST_CASE("validate_p2p_fused_inputs checks shapes, dtypes, eps, payload cap, and aliasing rules") {
        const int dev0 = 0;
        const int dev1 = 1;
        const std::array<int, 8> bufs{1, 2, 3, 4, 5, 6, 7, 8};

        const Shape s_x{2u, 5120u};
        const Shape s_res{2u, 4u, 5120u};
        const Shape s_p{2u, 4u};
        const Shape s_c{2u, 4u, 4u};
        const Shape s_w{5120u};

        const auto src = make_meta(s_x, DataType::BF16, &dev0, &bufs[0]);
        const auto res = make_meta(s_res, DataType::F32, &dev0, &bufs[1]);
        const auto post = make_meta(s_p, DataType::F32, &dev0, &bufs[2]);
        const auto comb = make_meta(s_c, DataType::F32, &dev0, &bufs[3]);
        const auto pre = make_meta(s_p, DataType::F32, &dev0, &bufs[4]);
        const auto wt_bf16 = make_meta(s_w, DataType::BF16, &dev0, &bufs[5]);
        const auto wt_f32 = make_meta(s_w, DataType::F32, &dev0, &bufs[5]);
        const auto s_out = make_meta(s_res, DataType::F32, &dev0, &bufs[6]);
        const auto n_out_bf16 = make_meta(s_x, DataType::BF16, &dev0, &bufs[7]);
        const auto n_out_f32 = make_meta(s_x, DataType::F32, &dev0, &bufs[7]);

        const P2pDims dims = validate_p2p_fused_inputs(
            4, 2, &dev0, 65536u, src, res, post, comb, pre, wt_bf16, s_out, n_out_bf16, kDefaultP2pRmsNormEps, &dev0);
        CHECK(dims == P2pDims{.rows = 2u, .width = 5120u, .numel = 10240u, .payload_bytes = 20480u});
        CHECK_NOTHROW((void)validate_p2p_fused_inputs(
            4, 2, &dev0, 65536u, src, res, post, comb, pre, wt_f32, s_out, n_out_f32, 0.0f, nullptr));

        // Allowed exact in-place aliases: streams_out == residual and BF16 norm_out == src
        CHECK_NOTHROW((void)validate_p2p_fused_inputs(
            4, 0, &dev0, 65536u, src, res, post, comb, pre, wt_bf16, res, src, kDefaultP2pRmsNormEps, nullptr));

        // Invalid eps (negative, NaN, inf)
        CHECK_THROWS_AS(
            (void)validate_p2p_fused_inputs(
                4, 0, &dev0, 65536u, src, res, post, comb, pre, wt_bf16, s_out, n_out_bf16, -1e-6f, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_p2p_fused_inputs(
                4,
                0,
                &dev0,
                65536u,
                src,
                res,
                post,
                comb,
                pre,
                wt_bf16,
                s_out,
                n_out_bf16,
                std::numeric_limits<float>::quiet_NaN(),
                nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_p2p_fused_inputs(
                4,
                0,
                &dev0,
                65536u,
                src,
                res,
                post,
                comb,
                pre,
                wt_bf16,
                s_out,
                n_out_bf16,
                std::numeric_limits<float>::infinity(),
                nullptr),
            std::invalid_argument);

        // Partial alias on residual/streams_out or src/norm_out, or F32 norm_out aliasing BF16 src
        const auto s_out_partial = make_meta(s_res, DataType::F32, &dev0, &bufs[1], 16u);
        CHECK_THROWS_AS(
            (void)validate_p2p_fused_inputs(
                4, 0, &dev0, 65536u, src, res, post, comb, pre, wt_bf16, s_out_partial, n_out_bf16, 1e-20f, nullptr),
            std::invalid_argument);
        const auto n_out_f32_alias_src = make_meta(s_x, DataType::F32, &dev0, &bufs[0]);
        CHECK_THROWS_AS(
            (void)validate_p2p_fused_inputs(
                4, 0, &dev0, 65536u, src, res, post, comb, pre, wt_bf16, s_out, n_out_f32_alias_src, 1e-20f, nullptr),
            std::invalid_argument);
        // Cross-output overlap (streams_out and norm_out share buffer)
        const auto n_out_overlap_sout = make_meta(s_x, DataType::BF16, &dev0, &bufs[6], 0u);
        CHECK_THROWS_AS(
            (void)validate_p2p_fused_inputs(
                4, 0, &dev0, 65536u, src, res, post, comb, pre, wt_bf16, s_out, n_out_overlap_sout, 1e-20f, nullptr),
            std::invalid_argument);

        // Wrong dtype, wrong device, OpaquePacked, payload > max
        const auto res_bf16 = make_meta(s_res, DataType::BF16, &dev0, &bufs[1]);
        CHECK_THROWS_AS(
            (void)validate_p2p_fused_inputs(
                4, 0, &dev0, 65536u, src, res_bf16, post, comb, pre, wt_bf16, s_out, n_out_bf16, 1e-20f, nullptr),
            std::invalid_argument);
        const auto wt_f16 = make_meta(s_w, DataType::F16, &dev0, &bufs[5]);
        CHECK_THROWS_AS(
            (void)validate_p2p_fused_inputs(
                4, 0, &dev0, 65536u, src, res, post, comb, pre, wt_f16, s_out, n_out_bf16, 1e-20f, nullptr),
            std::invalid_argument);
        const auto pre_other_dev = make_meta(s_p, DataType::F32, &dev1, &bufs[4]);
        CHECK_THROWS_AS(
            (void)validate_p2p_fused_inputs(
                4, 0, &dev0, 65536u, src, res, post, comb, pre_other_dev, wt_bf16, s_out, n_out_bf16, 1e-20f, nullptr),
            std::invalid_argument);
        const auto comb_opaque = make_meta(s_c, DataType::F32, &dev0, &bufs[3], 0u, StorageLayout::OpaquePacked);
        CHECK_THROWS_AS(
            (void)validate_p2p_fused_inputs(
                4, 0, &dev0, 65536u, src, res, post, comb_opaque, pre, wt_bf16, s_out, n_out_bf16, 1e-20f, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_p2p_fused_inputs(
                4, 0, &dev0, 10240u, src, res, post, comb, pre, wt_bf16, s_out, n_out_bf16, 1e-20f, nullptr),
            std::invalid_argument);

        // Shape mismatches on fused operands
        const Shape s_res_bad{2u, 2u, 5120u};
        const auto res_bad_shape = make_meta(s_res_bad, DataType::F32, &dev0, &bufs[1]);
        CHECK_THROWS_AS(
            (void)validate_p2p_fused_inputs(
                4, 0, &dev0, 65536u, src, res_bad_shape, post, comb, pre, wt_bf16, s_out, n_out_bf16, 1e-20f, nullptr),
            std::invalid_argument);
        const Shape s_p_bad{2u, 3u};
        const auto post_bad_shape = make_meta(s_p_bad, DataType::F32, &dev0, &bufs[2]);
        CHECK_THROWS_AS(
            (void)validate_p2p_fused_inputs(
                4, 0, &dev0, 65536u, src, res, post_bad_shape, comb, pre, wt_bf16, s_out, n_out_bf16, 1e-20f, nullptr),
            std::invalid_argument);
        const Shape s_c_bad{2u, 4u, 3u};
        const auto comb_bad_shape = make_meta(s_c_bad, DataType::F32, &dev0, &bufs[3]);
        CHECK_THROWS_AS(
            (void)validate_p2p_fused_inputs(
                4, 0, &dev0, 65536u, src, res, post, comb_bad_shape, pre, wt_bf16, s_out, n_out_bf16, 1e-20f, nullptr),
            std::invalid_argument);
        const Shape s_w_bad{2560u};
        const auto wt_bad_shape = make_meta(s_w_bad, DataType::BF16, &dev0, &bufs[5]);
        CHECK_THROWS_AS(
            (void)validate_p2p_fused_inputs(
                4, 0, &dev0, 65536u, src, res, post, comb, pre, wt_bad_shape, s_out, n_out_bf16, 1e-20f, nullptr),
            std::invalid_argument);
        const auto sout_bad_shape = make_meta(s_res_bad, DataType::F32, &dev0, &bufs[6]);
        CHECK_THROWS_AS(
            (void)validate_p2p_fused_inputs(
                4, 0, &dev0, 65536u, src, res, post, comb, pre, wt_bf16, sout_bad_shape, n_out_bf16, 1e-20f, nullptr),
            std::invalid_argument);
        const Shape s_x_bad{1u, 5120u};
        const auto nout_bad_shape = make_meta(s_x_bad, DataType::BF16, &dev0, &bufs[7]);
        CHECK_THROWS_AS(
            (void)validate_p2p_fused_inputs(
                4, 0, &dev0, 65536u, src, res, post, comb, pre, wt_bf16, s_out, nout_bad_shape, 1e-20f, nullptr),
            std::invalid_argument);
    }

}  // TEST_SUITE("host")

TEST_SUITE("device_1gpu") {
    TEST_CASE("P2pArContext rejects world_size == 1, duplicate Device*, and duplicate ordinal on 1 GPU") {
        amiom::Device dev0(0);
        const std::size_t before_bytes = dev0.allocated_bytes();

        CHECK_THROWS_AS(amiom::ops::P2pArContext({&dev0}), std::invalid_argument);
        CHECK_THROWS_AS(amiom::ops::P2pArContext({&dev0, &dev0}), std::invalid_argument);
        CHECK_THROWS_AS(amiom::ops::P2pArContext({&dev0, nullptr}), std::invalid_argument);

        amiom::Device dev0_dup(0);
        CHECK_THROWS_AS(amiom::ops::P2pArContext({&dev0, &dev0_dup}), std::invalid_argument);

        CHECK(dev0.allocated_bytes() == before_bytes);
        CHECK(dev0_dup.allocated_bytes() == 0u);
    }

    TEST_CASE("CoherentHostBuffer, UncachedDeviceBuffer, and seq_counter DeviceBuffer allocate, reset, and teardown") {
        amiom::Device dev0(0);
        const std::size_t before_bytes = dev0.allocated_bytes();

        {
            const std::size_t shm_bytes = 4096u;
            amiom::ops::detail::CoherentHostBuffer shm(shm_bytes);
            REQUIRE(shm.data() != nullptr);
            CHECK(shm.size_bytes() == shm_bytes);

            auto* words = static_cast<std::uint32_t*>(shm.data());
            words[0] = 0xDEADBEEFu;
            words[shm_bytes / sizeof(std::uint32_t) - 1u] = 0xCAFEBABEu;
            shm.zero();
            CHECK(words[0] == 0u);
            CHECK(words[shm_bytes / sizeof(std::uint32_t) - 1u] == 0u);

            const std::size_t uc_bytes = 4096u;
            amiom::ops::detail::UncachedDeviceBuffer uc(dev0.ordinal(), uc_bytes);
            REQUIRE(uc.data() != nullptr);
            CHECK(uc.size_bytes() == uc_bytes);
            CHECK(uc.device_ordinal() == dev0.ordinal());

            std::vector<std::uint32_t> pattern(uc_bytes / sizeof(std::uint32_t), 0x12345678u);
            AMIOM_HIP_CHECK(hipMemcpy(uc.data(), pattern.data(), uc_bytes, hipMemcpyHostToDevice));
            uc.zero();
            dev0.synchronize();

            std::vector<std::uint32_t> readback(pattern.size(), 1u);
            AMIOM_HIP_CHECK(hipMemcpy(readback.data(), uc.data(), uc_bytes, hipMemcpyDeviceToHost));
            for (const std::uint32_t v : readback) {
                CHECK(v == 0u);
            }

            const std::size_t seq_bytes = std::size_t{kP2pMaxBlocks} * sizeof(std::uint64_t);
            std::shared_ptr<amiom::DeviceBuffer> seq = amiom::DeviceBuffer::allocate(dev0, seq_bytes);
            CHECK(dev0.allocated_bytes() == before_bytes + seq_bytes);

            std::vector<std::uint64_t> seq_init(kP2pMaxBlocks, 42u);
            AMIOM_HIP_CHECK(hipMemcpy(seq->data(), seq_init.data(), seq_bytes, hipMemcpyHostToDevice));
            AMIOM_HIP_CHECK(hipMemset(seq->data(), 0, seq_bytes));
            dev0.synchronize();

            std::vector<std::uint64_t> seq_out(kP2pMaxBlocks, 99u);
            AMIOM_HIP_CHECK(hipMemcpy(seq_out.data(), seq->data(), seq_bytes, hipMemcpyDeviceToHost));
            for (const std::uint64_t v : seq_out) {
                CHECK(v == 0u);
            }
        }

        CHECK(dev0.allocated_bytes() == before_bytes);
    }
}

TEST_SUITE("device_2gpu") {
    TEST_CASE("2-GPU p2p_allreduce correctness, in-place, views, and pad-row isolation") {
        run_ar_correctness_tests(2);
    }

    TEST_CASE("2-GPU fused p2p_allreduce_mhc_rmsnorm matches unfused AR + OP-MHC + OP-RMSNORM") {
        run_fused_correctness_tests(2);
    }

    TEST_CASE("2-GPU per-rank Graph replays >= 10,000 times with zero alloc and exact final output") {
        run_graph_replay_tests(2);
    }

    TEST_CASE("2-GPU PeerVramUncached live verification or clean ReBAR-off skip") {
        run_peer_vram_live_or_skip_test(2);
    }

    TEST_CASE("2-GPU wall_clock64 timeout exits cleanly, sets err_flag, and recovers after reset_sequence") {
        REQUIRE(amiom::Device::device_count() >= 2);
        amiom::Device dev0(0);
        amiom::Device dev1(1);
        std::vector<amiom::Device*> devs{&dev0, &dev1};

        amiom::ops::P2pArContext ctx(devs, P2pArConfig{.max_payload_bytes = 65536u, .timeout_ms = 10u});

        // 16 KiB exercises multi-block (4-block) timeout and uniform barrier exit.
        constexpr std::size_t kNumel = 8192u;
        const Shape shape{1u, kNumel};
        const amiom::BFloat16 sentinel = amiom::BFloat16::from_float_rne(-42.5f);

        const auto h_src0 = make_bf16_data(kNumel, 81001u);
        const auto h_src1 = make_bf16_data(kNumel, 81002u);
        const std::vector<amiom::BFloat16> h_sentinel(kNumel, sentinel);

        auto src0 = amiom::Tensor::from_vector<amiom::BFloat16>(h_src0, shape, DataType::BF16, dev0);
        auto src1 = amiom::Tensor::from_vector<amiom::BFloat16>(h_src1, shape, DataType::BF16, dev1);
        auto dst0 = amiom::Tensor::from_vector<amiom::BFloat16>(h_sentinel, shape, DataType::BF16, dev0);
        auto dst1 = amiom::Tensor::from_vector<amiom::BFloat16>(h_sentinel, shape, DataType::BF16, dev1);

        // Launch only rank 0 so peer arrival never arrives and wall_clock64() timeout triggers.
        const auto t0 = std::chrono::steady_clock::now();
        amiom::ops::p2p_allreduce(ctx, 0, src0, dst0);
        dev0.synchronize();
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();

        CHECK(elapsed_ms < 2000);
        CHECK(amiom::ops::detail::read_p2p_error_flag(ctx, 0) == 1u);
        CHECK(amiom::ops::detail::read_p2p_error_flag(ctx, 1) == 0u);
        const auto dst0_after_timeout = dst0.to_vector<amiom::BFloat16>();
        for (const amiom::BFloat16 v : dst0_after_timeout) {
            CHECK(v == sentinel);
        }

        // Reset clears error flags and sequence counters; subsequent healthy 2-GPU AR succeeds.
        ctx.reset_sequence();
        CHECK(amiom::ops::detail::read_p2p_error_flag(ctx, 0) == 0u);
        CHECK(amiom::ops::detail::read_p2p_error_flag(ctx, 1) == 0u);

        amiom::ops::p2p_allreduce(ctx, 0, src0, dst0);
        amiom::ops::p2p_allreduce(ctx, 1, src1, dst1);
        dev0.synchronize();
        dev1.synchronize();

        CHECK(amiom::ops::detail::read_p2p_error_flag(ctx, 0) == 0u);
        CHECK(amiom::ops::detail::read_p2p_error_flag(ctx, 1) == 0u);
        const std::vector<double> ref = allreduce_ref_f64({h_src0, h_src1});
        CHECK(relative_l2_bf16_vs_f64(dst0.to_vector<amiom::BFloat16>(), ref) <= 1e-6);
        CHECK(relative_l2_bf16_vs_f64(dst1.to_vector<amiom::BFloat16>(), ref) <= 1e-6);
    }
}

TEST_SUITE("device_4gpu") {
    TEST_CASE("4-GPU p2p_allreduce correctness, in-place, views, and pad-row isolation") {
        run_ar_correctness_tests(4);
    }

    TEST_CASE("4-GPU fused p2p_allreduce_mhc_rmsnorm matches unfused AR + OP-MHC + OP-RMSNORM") {
        run_fused_correctness_tests(4);
    }

    TEST_CASE("4-GPU per-rank Graph replays >= 10,000 times with zero alloc and exact final output") {
        run_graph_replay_tests(4);
    }

    TEST_CASE("4-GPU PeerVramUncached live verification or clean ReBAR-off skip") {
        run_peer_vram_live_or_skip_test(4);
    }
}
