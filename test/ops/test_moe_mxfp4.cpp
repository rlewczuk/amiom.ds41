// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/graph.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/moe_mxfp4.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/moe_mxfp4/moe_mxfp4_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::moe_mxfp4_workspace_bytes;
using amiom::ops::mxfp4_gemm_workspace_bytes;
using amiom::ops::mxfp4_grouped_gemm_workspace_bytes;
using amiom::ops::detail::compute_decode_launch_config;
using amiom::ops::detail::compute_moe_mxfp4_scratch_layout;
using amiom::ops::detail::compute_mxfp4_gemm_scratch_layout;
using amiom::ops::detail::compute_mxfp4_grouped_gemm_scratch_layout;
using amiom::ops::detail::compute_wmma_launch_config;
using amiom::ops::detail::kMoeMxfp4BlockBytes;
using amiom::ops::detail::kMoeMxfp4DecodeColsPerCta;
using amiom::ops::detail::kMoeMxfp4DecodeThreads;
using amiom::ops::detail::kMoeMxfp4ScratchAlign;
using amiom::ops::detail::kMoeMxfp4WmmaBm;
using amiom::ops::detail::kMoeMxfp4WmmaBn;
using amiom::ops::detail::kMoeMxfp4WmmaThreads;
using amiom::ops::detail::MoeMxfp4GemmBackend;
using amiom::ops::detail::MoeMxfp4LaunchConfig;
using amiom::ops::detail::MoeMxfp4TensorMeta;
using amiom::ops::detail::repack_adjacent_fp4_to_block_mxfp4;
using amiom::ops::detail::select_decode_split_k;
using amiom::ops::detail::select_gemm_backend;
using amiom::ops::detail::validate_moe_mxfp4_inputs;
using amiom::ops::detail::validate_mxfp4_gemm_fp8_inputs;
using amiom::ops::detail::validate_mxfp4_gemm_inputs;
using amiom::ops::detail::validate_mxfp4_grouped_gemm_inputs;

MoeMxfp4TensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer,
    std::size_t byte_offset = 0,
    std::size_t byte_size = 64,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    return MoeMxfp4TensorMeta{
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

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("moe_mxfp4 dispatch, split-K selection, and launch configs") {
        CHECK(select_gemm_backend(0, 256, 5120) == MoeMxfp4GemmBackend::Empty);
        CHECK(select_gemm_backend(32, 0, 5120) == MoeMxfp4GemmBackend::Empty);
        CHECK(select_gemm_backend(32, 256, 0) == MoeMxfp4GemmBackend::ZeroOut);
        CHECK(select_gemm_backend(1, 256, 5120) == MoeMxfp4GemmBackend::DecodeGemv);
        CHECK(select_gemm_backend(16, 256, 5120) == MoeMxfp4GemmBackend::DecodeGemv);
        CHECK(select_gemm_backend(17, 256, 5120) == MoeMxfp4GemmBackend::PrefillWmma);
        CHECK(select_gemm_backend(300, 5120, 2304) == MoeMxfp4GemmBackend::PrefillWmma);

        // Split-K only activates for M == 1 when N-CTAs < 256 and K-blocks >= 16.
        CHECK(select_decode_split_k(1, 256, 5120) == 4u);
        CHECK(select_decode_split_k(1, 64, 5120) == 8u);
        CHECK(select_decode_split_k(1, 2304, 5120) == 1u);
        CHECK(select_decode_split_k(1, 5120, 2304) == 1u);
        CHECK(select_decode_split_k(1, 32, 64) == 1u);
        CHECK(select_decode_split_k(2, 256, 5120) == 1u);
        CHECK(select_decode_split_k(16, 256, 5120) == 1u);
        CHECK(select_decode_split_k(0, 256, 5120) == 1u);
        CHECK(select_decode_split_k(1, 0, 5120) == 1u);
        CHECK(select_decode_split_k(1, 256, 0) == 1u);

        CHECK(compute_decode_launch_config(0, 256, 1) == MoeMxfp4LaunchConfig{0u, 0u, 0u, 0u});
        CHECK(compute_decode_launch_config(1, 0, 1) == MoeMxfp4LaunchConfig{0u, 0u, 0u, 0u});
        CHECK(compute_decode_launch_config(1, 1, 1) == MoeMxfp4LaunchConfig{1u, 1u, 1u, kMoeMxfp4DecodeThreads});
        CHECK(compute_decode_launch_config(1, 256, 4) == MoeMxfp4LaunchConfig{64u, 4u, 1u, kMoeMxfp4DecodeThreads});
        CHECK(compute_decode_launch_config(8, 257, 1) == MoeMxfp4LaunchConfig{65u, 1u, 1u, kMoeMxfp4DecodeThreads});
        CHECK_THROWS_AS((void)compute_decode_launch_config(1, 256, 0), std::invalid_argument);
        CHECK_THROWS_AS((void)compute_decode_launch_config(4, 256, 2), std::invalid_argument);

        CHECK(compute_wmma_launch_config(0, 128) == MoeMxfp4LaunchConfig{0u, 0u, 0u, 0u});
        CHECK(compute_wmma_launch_config(128, 0) == MoeMxfp4LaunchConfig{0u, 0u, 0u, 0u});
        CHECK(
            compute_wmma_launch_config(kMoeMxfp4WmmaBm, kMoeMxfp4WmmaBn) ==
            MoeMxfp4LaunchConfig{1u, 1u, 1u, kMoeMxfp4WmmaThreads});
        CHECK(compute_wmma_launch_config(300, 2304) == MoeMxfp4LaunchConfig{18u, 3u, 1u, kMoeMxfp4WmmaThreads});
        CHECK_THROWS_AS(
            (void)compute_wmma_launch_config(std::size_t{65536} * kMoeMxfp4WmmaBm, kMoeMxfp4WmmaBn),
            std::invalid_argument);
    }

    TEST_CASE("moe_mxfp4 workspace size calculations, alignment, and monotonicity") {
        // Gemm workspace: zero on empty, throws on K % 32 != 0, monotonic in max_tokens.
        CHECK(mxfp4_gemm_workspace_bytes(0, 256, 5120) == 0u);
        CHECK(mxfp4_gemm_workspace_bytes(32, 0, 5120) == 0u);
        CHECK(mxfp4_gemm_workspace_bytes(32, 256, 0) == 0u);
        CHECK_THROWS_AS((void)mxfp4_gemm_workspace_bytes(1, 256, 48), std::invalid_argument);

        const auto gl1 = compute_mxfp4_gemm_scratch_layout(1, 256, 5120);
        const auto gl32 = compute_mxfp4_gemm_scratch_layout(32, 256, 5120);
        CHECK(gl1.total_bytes == mxfp4_gemm_workspace_bytes(1, 256, 5120));
        CHECK(gl1.total_bytes > 0u);
        CHECK(gl1.a_fp8_off % kMoeMxfp4ScratchAlign == 0u);
        CHECK(gl1.a_scales_off % kMoeMxfp4ScratchAlign == 0u);
        CHECK(gl1.split_k_off % kMoeMxfp4ScratchAlign == 0u);
        CHECK(gl1.split_k_bytes >= std::size_t{4} * 256u * sizeof(float));
        CHECK(gl1.total_bytes <= gl32.total_bytes);
        CHECK(gl32.split_k_bytes == gl1.split_k_bytes);

        // Grouped GEMM workspace.
        CHECK(mxfp4_grouped_gemm_workspace_bytes(0, 2304, 5120, 384) == 0u);
        CHECK(mxfp4_grouped_gemm_workspace_bytes(64, 0, 5120, 384) == 0u);
        CHECK(mxfp4_grouped_gemm_workspace_bytes(64, 2304, 0, 384) == 0u);
        CHECK(mxfp4_grouped_gemm_workspace_bytes(64, 2304, 5120, 0) == 0u);
        CHECK_THROWS_AS((void)mxfp4_grouped_gemm_workspace_bytes(64, 2304, 48, 384), std::invalid_argument);

        const auto ggl_small = compute_mxfp4_grouped_gemm_scratch_layout(6, 2304, 5120, 384);
        const auto ggl_big = compute_mxfp4_grouped_gemm_scratch_layout(384, 2304, 5120, 384);
        CHECK(ggl_small.max_small_tiles == 6u);
        CHECK(ggl_small.max_wmma_tiles == 0u);
        CHECK(ggl_big.max_small_tiles == 384u);
        CHECK(ggl_big.max_wmma_tiles == 384u / 17u);
        CHECK(ggl_small.total_bytes <= ggl_big.total_bytes);
        CHECK(ggl_big.tile_counts_off % kMoeMxfp4ScratchAlign == 0u);
        CHECK(ggl_big.small_tiles_off % kMoeMxfp4ScratchAlign == 0u);
        CHECK(ggl_big.wmma_tiles_off % kMoeMxfp4ScratchAlign == 0u);

        // Full MoE workspace: verify y2 shares gate+up space and all slices are 256 B aligned.
        CHECK(moe_mxfp4_workspace_bytes(0, 6, 5120, 2304, 384) == 0u);
        CHECK(moe_mxfp4_workspace_bytes(1, 0, 5120, 2304, 384) == 0u);
        CHECK(moe_mxfp4_workspace_bytes(1, 6, 0, 2304, 384) == 0u);
        CHECK(moe_mxfp4_workspace_bytes(1, 6, 5120, 0, 384) == 0u);
        CHECK(moe_mxfp4_workspace_bytes(1, 6, 5120, 2304, 0) == 0u);
        CHECK_THROWS_AS((void)moe_mxfp4_workspace_bytes(1, 6, 5124, 2304, 384), std::invalid_argument);
        CHECK_THROWS_AS((void)moe_mxfp4_workspace_bytes(1, 6, 5120, 2300, 384), std::invalid_argument);

        const auto ml1 = compute_moe_mxfp4_scratch_layout(1, 6, 5120, 2304, 384);
        const auto ml64 = compute_moe_mxfp4_scratch_layout(64, 6, 5120, 2304, 384);
        CHECK(ml1.total_bytes == moe_mxfp4_workspace_bytes(1, 6, 5120, 2304, 384));
        CHECK(ml1.total_bytes <= ml64.total_bytes);
        CHECK(ml64.expert_counts_off % kMoeMxfp4ScratchAlign == 0u);
        CHECK(ml64.expert_offsets_off % kMoeMxfp4ScratchAlign == 0u);
        CHECK(ml64.sorted_tok_slot_off % kMoeMxfp4ScratchAlign == 0u);
        CHECK(ml64.tok_sorted_pos_off % kMoeMxfp4ScratchAlign == 0u);
        CHECK(ml64.x_fp8_off % kMoeMxfp4ScratchAlign == 0u);
        CHECK(ml64.act_fp8_off % kMoeMxfp4ScratchAlign == 0u);
        CHECK(ml64.stage_buf_off % kMoeMxfp4ScratchAlign == 0u);
        CHECK(ml64.up_f32_off > ml64.stage_buf_off);
        CHECK(ml64.up_f32_off % kMoeMxfp4ScratchAlign == 0u);
        CHECK(ml64.stage_buf_off + std::size_t{384} * 5120u * sizeof(float) <= ml64.total_bytes);
    }

    TEST_CASE("repack_adjacent_fp4_to_block_mxfp4 converts adjacent nibbles to GGML split-half block_mxfp4") {
        // Worked example: N = 2, K = 64 (2 blocks per row).
        constexpr std::size_t kN = 2u;
        constexpr std::size_t kK = 64u;
        constexpr std::size_t kBlocks = kK / 32u;

        std::vector<std::uint8_t> codes(kN * kK);
        for (std::size_t row = 0; row < kN; ++row) {
            for (std::size_t c = 0; c < kK; ++c) {
                codes[row * kK + c] = static_cast<std::uint8_t>((row * 7u + c * 3u + 1u) & 0x0Fu);
            }
        }
        std::vector<std::uint8_t> b_adj(kN * (kK / 2u));
        for (std::size_t row = 0; row < kN; ++row) {
            for (std::size_t i = 0; i < kK / 2u; ++i) {
                b_adj[row * (kK / 2u) + i] =
                    static_cast<std::uint8_t>(codes[row * kK + 2u * i] | (codes[row * kK + 2u * i + 1u] << 4));
            }
        }
        const std::vector<std::uint8_t> b_s = {120u, 127u, 130u, 115u};
        std::vector<std::uint8_t> dst(kN * kBlocks * kMoeMxfp4BlockBytes, 0u);

        repack_adjacent_fp4_to_block_mxfp4(b_adj, b_s, kN, kK, dst);

        for (std::size_t row = 0; row < kN; ++row) {
            for (std::size_t kb = 0; kb < kBlocks; ++kb) {
                const std::uint8_t* blk = dst.data() + (row * kBlocks + kb) * kMoeMxfp4BlockBytes;
                CHECK(blk[0] == b_s[row * kBlocks + kb]);
                for (std::size_t j = 0; j < 16u; ++j) {
                    const std::uint8_t lo = blk[1u + j] & 0x0Fu;
                    const std::uint8_t hi = static_cast<std::uint8_t>(blk[1u + j] >> 4);
                    CHECK(lo == codes[row * kK + kb * 32u + j]);
                    CHECK(hi == codes[row * kK + kb * 32u + j + 16u]);
                }
            }
        }

        // Error checks: K % 32 != 0 and mismatched buffer sizes.
        std::vector<std::uint8_t> short_dst(dst.size() - 1u);
        CHECK_THROWS_AS(repack_adjacent_fp4_to_block_mxfp4(b_adj, b_s, kN, 48u, dst), std::invalid_argument);
        CHECK_THROWS_AS(repack_adjacent_fp4_to_block_mxfp4(b_adj, b_s, kN, kK, short_dst), std::invalid_argument);
        CHECK_THROWS_AS(
            repack_adjacent_fp4_to_block_mxfp4(std::span<const std::uint8_t>{b_adj}.subspan(1), b_s, kN, kK, dst),
            std::invalid_argument);
        CHECK_THROWS_AS(
            repack_adjacent_fp4_to_block_mxfp4(b_adj, std::span<const std::uint8_t>{b_s}.subspan(1), kN, kK, dst),
            std::invalid_argument);
    }

    TEST_CASE("validate_mxfp4_gemm_inputs and validate_mxfp4_gemm_fp8_inputs enforce contract") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int bx = 0;
        const int bs = 1;
        const int bw = 2;
        const int bo = 3;
        const int bsc = 4;

        // 3D leading dims [2, 3, 128] -> M = 6, K = 128, N = 256.
        const Shape sx{2, 3, 128};
        const Shape sw{256, 128};
        const Shape so{2, 3, 256};
        const Shape sas32{2, 3, 4};
        const Shape sas128{2, 3, 1};
        const std::size_t req_ws = mxfp4_gemm_workspace_bytes(6, 256, 128);
        const Shape sws{req_ws};

        const auto x = make_meta(sx, DataType::BF16, &dev0, &bx);
        const auto w = make_meta(sw, DataType::MXFP4, &dev0, &bw);
        const auto out_bf16 = make_meta(so, DataType::BF16, &dev0, &bo);
        const auto out_f32 = make_meta(so, DataType::F32, &dev0, &bo);
        const auto sc_ok = make_meta(sws, DataType::U8, &dev0, &bsc, 0, req_ws);

        const auto v1 = validate_mxfp4_gemm_inputs(x, w, &out_bf16, &sc_ok, &dev0);
        CHECK(v1.m == 6u);
        CHECK(v1.n == 256u);
        CHECK(v1.k == 128u);
        CHECK(v1.out_dtype == DataType::BF16);
        CHECK_NOTHROW((void)validate_mxfp4_gemm_inputs(x, w, &out_f32, nullptr, &dev0));

        // 1D x [128] -> M = 1, out [256].
        const Shape sx1{128};
        const Shape so1{256};
        const auto x1 = make_meta(sx1, DataType::BF16, &dev0, &bx);
        const auto o1 = make_meta(so1, DataType::BF16, &dev0, &bo);
        CHECK(validate_mxfp4_gemm_inputs(x1, w, &o1, nullptr, &dev0).m == 1u);

        // Reject bad dtypes, OpaquePacked, K % 32 != 0, device mismatch, undersized scratch, aliasing.
        CHECK_THROWS_AS(
            (void)validate_mxfp4_gemm_inputs(make_meta(sx, DataType::F32, &dev0, &bx), w, nullptr, nullptr, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_mxfp4_gemm_inputs(x, make_meta(sw, DataType::BF16, &dev0, &bw), nullptr, nullptr, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_mxfp4_gemm_inputs(
                x,
                make_meta(sw, DataType::MXFP4, &dev0, &bw, 0, 64, StorageLayout::OpaquePacked),
                nullptr,
                nullptr,
                nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS((void)validate_mxfp4_gemm_inputs(x, w, nullptr, nullptr, &dev1), std::invalid_argument);
        const Shape sx_badk{2, 48};
        const Shape sw_badk{256, 48};
        CHECK_THROWS_AS(
            (void)validate_mxfp4_gemm_inputs(
                make_meta(sx_badk, DataType::BF16, &dev0, &bx),
                make_meta(sw_badk, DataType::MXFP4, &dev0, &bw),
                nullptr,
                nullptr,
                nullptr),
            std::invalid_argument);
        const Shape sws_small{req_ws - 1u};
        const auto sc_small = make_meta(sws_small, DataType::U8, &dev0, &bsc, 0, req_ws - 1u);
        CHECK_THROWS_AS((void)validate_mxfp4_gemm_inputs(x, w, &out_bf16, &sc_small, &dev0), std::invalid_argument);
        for (std::size_t bad_off : {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{8}}) {
            const auto sc_unaligned = make_meta(sws, DataType::U8, &dev0, &bsc, bad_off, req_ws);
            CHECK_THROWS_AS(
                (void)validate_mxfp4_gemm_inputs(x, w, &out_bf16, &sc_unaligned, &dev0), std::invalid_argument);
        }
        const auto sc_aligned16 = make_meta(sws, DataType::U8, &dev0, &bsc, 16u, req_ws);
        CHECK_NOTHROW((void)validate_mxfp4_gemm_inputs(x, w, &out_bf16, &sc_aligned16, &dev0));

        const int shared = 9;
        const auto xa = make_meta(sx, DataType::BF16, &dev0, &shared, 0, 64);
        const auto wa = make_meta(sw, DataType::MXFP4, &dev0, &shared, 64, 64);
        const auto oa_bad = make_meta(so, DataType::BF16, &dev0, &shared, 32, 64);
        CHECK_THROWS_AS((void)validate_mxfp4_gemm_inputs(xa, wa, &oa_bad, nullptr, &dev0), std::invalid_argument);

        // FP8 gemm validation: act_block_size in {32, 128}, U8 or F32 a_scales.
        const auto af = make_meta(sx, DataType::F8_E4M3, &dev0, &bx);
        const auto as32_u8 = make_meta(sas32, DataType::U8, &dev0, &bs);
        const auto as128_f32 = make_meta(sas128, DataType::F32, &dev0, &bs);
        CHECK_NOTHROW((void)validate_mxfp4_gemm_fp8_inputs(af, as32_u8, w, &out_bf16, 32u, &sc_ok, &dev0));
        CHECK_NOTHROW((void)validate_mxfp4_gemm_fp8_inputs(af, as128_f32, w, &out_f32, 128u, nullptr, &dev0));
        CHECK_THROWS_AS(
            (void)validate_mxfp4_gemm_fp8_inputs(af, as32_u8, w, &out_bf16, 64u, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_mxfp4_gemm_fp8_inputs(af, as128_f32, w, &out_bf16, 32u, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_mxfp4_gemm_fp8_inputs(
                af, make_meta(sas32, DataType::BF16, &dev0, &bs), w, &out_bf16, 32u, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_mxfp4_gemm_fp8_inputs(
                make_meta(sx, DataType::BF16, &dev0, &bx), as32_u8, w, &out_bf16, 32u, nullptr, &dev0),
            std::invalid_argument);

        // Undersized scratch rejected when split-K > 1 (M=1, N=256, K=5120 -> split_k=4 -> 4096 B).
        const Shape sa_m1{1, 5120};
        const Shape sas_m1{1, 160};
        const Shape sw_m1{256, 5120};
        const Shape so_m1{1, 256};
        const Shape tiny_ws{16};
        CHECK_THROWS_AS(
            (void)validate_mxfp4_gemm_fp8_inputs(
                make_meta(sa_m1, DataType::F8_E4M3, &dev0, &bx),
                make_meta(sas_m1, DataType::U8, &dev0, &bs),
                make_meta(sw_m1, DataType::MXFP4, &dev0, &bw),
                &out_bf16,
                32u,
                nullptr,
                &dev0),
            std::invalid_argument);
        const auto o_m1 = make_meta(so_m1, DataType::BF16, &dev0, &bo);
        const auto tiny = make_meta(tiny_ws, DataType::U8, &dev0, &bsc, 0, 16);
        CHECK_THROWS_AS(
            (void)validate_mxfp4_gemm_fp8_inputs(
                make_meta(sa_m1, DataType::F8_E4M3, &dev0, &bx),
                make_meta(sas_m1, DataType::U8, &dev0, &bs),
                make_meta(sw_m1, DataType::MXFP4, &dev0, &bw),
                &o_m1,
                32u,
                &tiny,
                &dev0),
            std::invalid_argument);
        const Shape ok_sk_ws{4096};
        const auto unaligned_sk = make_meta(ok_sk_ws, DataType::U8, &dev0, &bsc, 4u, 4096u);
        CHECK_THROWS_AS(
            (void)validate_mxfp4_gemm_fp8_inputs(
                make_meta(sa_m1, DataType::F8_E4M3, &dev0, &bx),
                make_meta(sas_m1, DataType::U8, &dev0, &bs),
                make_meta(sw_m1, DataType::MXFP4, &dev0, &bw),
                &o_m1,
                32u,
                &unaligned_sk,
                &dev0),
            std::invalid_argument);
    }

    TEST_CASE("validate_mxfp4_grouped_gemm_inputs and validate_moe_mxfp4_inputs enforce contract") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int b0 = 0, b1 = 1, b2 = 2, b3 = 3, b4 = 4, b5 = 5, b6 = 6, b7 = 7, b8 = 8;

        // Grouped GEMM
        const Shape s_xs{12, 64};
        const Shape s_ws{4, 32, 64};
        const Shape s_off{5};
        const Shape s_out{12, 32};
        const std::size_t g_req = mxfp4_grouped_gemm_workspace_bytes(12, 32, 64, 4);
        const Shape s_gsc{g_req};

        const auto xs = make_meta(s_xs, DataType::BF16, &dev0, &b0);
        const auto ws = make_meta(s_ws, DataType::MXFP4, &dev0, &b1);
        const auto off = make_meta(s_off, DataType::I32, &dev0, &b2);
        const auto gout = make_meta(s_out, DataType::F32, &dev0, &b3);
        const auto gsc = make_meta(s_gsc, DataType::U8, &dev0, &b4, 0, g_req);

        const auto gv = validate_mxfp4_grouped_gemm_inputs(xs, ws, off, gout, &gsc, &dev0);
        CHECK(gv.s == 12u);
        CHECK(gv.e == 4u);
        CHECK(gv.n == 32u);
        CHECK(gv.k == 64u);

        const Shape bad_off{4};
        CHECK_THROWS_AS(
            (void)validate_mxfp4_grouped_gemm_inputs(
                xs, ws, make_meta(bad_off, DataType::I32, &dev0, &b2), gout, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_mxfp4_grouped_gemm_inputs(
                xs, ws, make_meta(s_off, DataType::U32, &dev0, &b2), gout, nullptr, &dev0),
            std::invalid_argument);
        const auto gsc_unaligned = make_meta(s_gsc, DataType::U8, &dev0, &b4, 8u, g_req);
        CHECK_THROWS_AS(
            (void)validate_mxfp4_grouped_gemm_inputs(xs, ws, off, gout, &gsc_unaligned, &dev0), std::invalid_argument);

        // Full MoE
        const Shape sm_x{8, 128};
        const Shape sm_w13{16, 64, 128};
        const Shape sm_w2{16, 128, 64};
        const Shape sm_ids{8, 6};
        const Shape sm_out{8, 128};
        const Shape sm_act{1};
        const std::size_t m_req = moe_mxfp4_workspace_bytes(8, 6, 128, 64, 16);
        const Shape sm_sc{m_req};

        const auto mx = make_meta(sm_x, DataType::BF16, &dev0, &b0);
        const auto mw1 = make_meta(sm_w13, DataType::MXFP4, &dev0, &b1);
        const auto mw3 = make_meta(sm_w13, DataType::MXFP4, &dev0, &b2);
        const auto mw2 = make_meta(sm_w2, DataType::MXFP4, &dev0, &b3);
        const auto mids = make_meta(sm_ids, DataType::I32, &dev0, &b4);
        const auto mrw_f32 = make_meta(sm_ids, DataType::F32, &dev0, &b5);
        const auto mrw_bf16 = make_meta(sm_ids, DataType::BF16, &dev0, &b5);
        const auto mout = make_meta(sm_out, DataType::BF16, &dev0, &b6);
        const auto msc = make_meta(sm_sc, DataType::U8, &dev0, &b7, 0, m_req);
        const auto mact = make_meta(sm_act, DataType::I32, &dev0, &b8);

        const auto mv =
            validate_moe_mxfp4_inputs(mx, mw1, mw3, mw2, mids, mrw_f32, &mout, &msc, 10.0f, 0u, &mact, &dev0);
        CHECK(mv.num_experts == 16u);
        CHECK(mv.has_active_tokens);
        CHECK_NOTHROW(
            (void)validate_moe_mxfp4_inputs(mx, mw1, mw3, mw2, mids, mrw_bf16, &mout, &msc, 0.0f, 8u, nullptr, &dev0));

        // Non-finite swiglu_limit rejected.
        CHECK_THROWS_AS(
            (void)validate_moe_mxfp4_inputs(
                mx,
                mw1,
                mw3,
                mw2,
                mids,
                mrw_f32,
                &mout,
                &msc,
                std::numeric_limits<float>::quiet_NaN(),
                0u,
                nullptr,
                &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_moe_mxfp4_inputs(
                mx,
                mw1,
                mw3,
                mw2,
                mids,
                mrw_f32,
                &mout,
                &msc,
                std::numeric_limits<float>::infinity(),
                0u,
                nullptr,
                &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_moe_mxfp4_inputs(
                mx,
                mw1,
                mw3,
                mw2,
                mids,
                mrw_f32,
                &mout,
                &msc,
                -std::numeric_limits<float>::infinity(),
                0u,
                nullptr,
                &dev0),
            std::invalid_argument);

        // num_experts > w1.shape()[0] rejected.
        CHECK_THROWS_AS(
            (void)validate_moe_mxfp4_inputs(mx, mw1, mw3, mw2, mids, mrw_f32, &mout, &msc, 10.0f, 17u, nullptr, &dev0),
            std::invalid_argument);

        // Bad active_tokens shape/dtype/device rejected.
        const Shape sm_act2{2};
        const auto act_bad_shape = make_meta(sm_act2, DataType::I32, &dev0, &b8);
        CHECK_THROWS_AS(
            (void)validate_moe_mxfp4_inputs(
                mx, mw1, mw3, mw2, mids, mrw_f32, &mout, &msc, 10.0f, 0u, &act_bad_shape, &dev0),
            std::invalid_argument);
        const auto act_dev1 = make_meta(sm_act, DataType::I32, &dev1, &b8);
        CHECK_THROWS_AS(
            (void)validate_moe_mxfp4_inputs(mx, mw1, mw3, mw2, mids, mrw_f32, &mout, &msc, 10.0f, 0u, &act_dev1, &dev0),
            std::invalid_argument);

        // Undersized or misaligned scratch and bad expert_ids dtype rejected.
        const auto msc_small = make_meta(sm_sc, DataType::U8, &dev0, &b7, 0, m_req - 1u);
        CHECK_THROWS_AS(
            (void)validate_moe_mxfp4_inputs(
                mx, mw1, mw3, mw2, mids, mrw_f32, &mout, &msc_small, 10.0f, 0u, nullptr, &dev0),
            std::invalid_argument);
        const auto msc_unaligned = make_meta(sm_sc, DataType::U8, &dev0, &b7, 4u, m_req);
        CHECK_THROWS_AS(
            (void)validate_moe_mxfp4_inputs(
                mx, mw1, mw3, mw2, mids, mrw_f32, &mout, &msc_unaligned, 10.0f, 0u, nullptr, &dev0),
            std::invalid_argument);
        const auto mids_bad = make_meta(sm_ids, DataType::U32, &dev0, &b4);
        CHECK_THROWS_AS(
            (void)validate_moe_mxfp4_inputs(
                mx, mw1, mw3, mw2, mids_bad, mrw_f32, &mout, &msc, 10.0f, 0u, nullptr, &dev0),
            std::invalid_argument);
    }
}  // TEST_SUITE("host")

namespace {

constexpr double kE2M1Table[16] = {
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
};

[[nodiscard]] double bf16_bits_to_double(std::uint16_t bits) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    return static_cast<double>(std::bit_cast<float>(u));
}

[[nodiscard]] std::uint16_t float_to_bf16_bits(float f) noexcept {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<std::uint16_t>((u | 0x00400000u) >> 16);
    }
    const std::uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(r >> 16);
}

[[nodiscard]] double ue8m0_to_double(std::uint8_t s) noexcept {
    if (s == 255u) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::ldexp(1.0, static_cast<int>(s) - 127);
}

[[nodiscard]] double e4m3_to_double(std::uint8_t code) noexcept {
    const double sign = ((code & 0x80u) != 0u) ? -1.0 : 1.0;
    const int exp = (code >> 3) & 0x0F;
    const int mant = code & 0x07;
    if (exp == 0) {
        return sign * static_cast<double>(mant) * std::ldexp(1.0, -9);
    }
    return sign * (1.0 + static_cast<double>(mant) / 8.0) * std::ldexp(1.0, exp - 7);
}

// Independent fp64 nearest-even E4M3FN quantizer built directly from e4m3_to_double magnitudes.
[[nodiscard]] std::uint8_t quantize_e4m3_fp64_rne(double q) noexcept {
    static const std::array<double, 127> kE4m3Mag = []() {
        std::array<double, 127> tbl{};
        for (std::uint8_t code = 0u; code < 127u; ++code) {
            tbl[code] = e4m3_to_double(code);
        }
        return tbl;
    }();
    const std::uint8_t sign = std::signbit(q) ? 0x80u : 0x00u;
    const double mag = std::fabs(q);
    if (mag >= kE4m3Mag.back()) {
        return static_cast<std::uint8_t>(sign | 0x7Eu);
    }
    const auto it = std::lower_bound(kE4m3Mag.begin(), kE4m3Mag.end(), mag);
    const std::size_t hi = static_cast<std::size_t>(it - kE4m3Mag.begin());
    if (hi == 0u) {
        return sign;
    }
    const std::size_t lo = hi - 1u;
    const double d_lo = mag - kE4m3Mag[lo];
    const double d_hi = kE4m3Mag[hi] - mag;
    std::size_t best = lo;
    if (d_hi < d_lo || (d_hi == d_lo && (lo & 1u) != 0u)) {
        best = hi;
    }
    return static_cast<std::uint8_t>(sign | static_cast<std::uint8_t>(best));
}

// Independent fp64 fp8_e8m0(32) quantize+dequantize reference shared by BF16 and F32 inputs.
[[nodiscard]] std::vector<double> fp8_e8m0_32_quant_deq_fp64(
    std::span<const double> x, std::size_t rows, std::size_t cols) {
    const std::size_t k_blocks = cols / 32u;
    std::vector<double> out(rows * cols);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t kb = 0; kb < k_blocks; ++kb) {
            const std::size_t base = r * cols + kb * 32u;
            double amax = 0.0;
            for (std::size_t j = 0; j < 32u; ++j) {
                amax = std::max(amax, std::fabs(x[base + j]));
            }
            const int scale_exp = static_cast<int>(std::ceil(std::log2(std::max(amax, 1e-4) / 448.0)));
            const auto scale_byte = static_cast<std::uint8_t>(std::clamp(scale_exp + 127, 0, 254));
            const double scale = ue8m0_to_double(scale_byte);
            for (std::size_t j = 0; j < 32u; ++j) {
                const std::uint8_t code = quantize_e4m3_fp64_rne(x[base + j] / scale);
                out[base + j] = e4m3_to_double(code) * scale;
            }
        }
    }
    return out;
}

[[nodiscard]] std::vector<double> fp8_e8m0_32_bf16_quant_deq_fp64(
    std::span<const std::uint16_t> x_bf16, std::size_t rows, std::size_t cols) {
    std::vector<double> xd(x_bf16.size());
    for (std::size_t i = 0; i < x_bf16.size(); ++i) {
        xd[i] = bf16_bits_to_double(x_bf16[i]);
    }
    return fp8_e8m0_32_quant_deq_fp64(xd, rows, cols);
}

[[nodiscard]] std::vector<double> fp8_e8m0_32_f32_quant_deq_fp64(
    std::span<const float> x_f32, std::size_t rows, std::size_t cols) {
    std::vector<double> xd(x_f32.size());
    for (std::size_t i = 0; i < x_f32.size(); ++i) {
        xd[i] = static_cast<double>(x_f32[i]);
    }
    return fp8_e8m0_32_quant_deq_fp64(xd, rows, cols);
}

[[nodiscard]] std::vector<double> dequant_fp8_fp64(
    std::span<const std::uint8_t> codes,
    std::span<const std::uint8_t> scales_u8,
    std::span<const float> scales_f32,
    std::size_t rows,
    std::size_t cols,
    std::size_t act_block_size) {
    const std::size_t s_blocks = cols / act_block_size;
    std::vector<double> out(rows * cols);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const std::size_t sb = c / act_block_size;
            const double sc = !scales_u8.empty() ? ue8m0_to_double(scales_u8[r * s_blocks + sb])
                                                 : static_cast<double>(scales_f32[r * s_blocks + sb]);
            out[r * cols + c] = e4m3_to_double(codes[r * cols + c]) * sc;
        }
    }
    return out;
}

[[nodiscard]] std::vector<double> dequant_block_mxfp4_fp64(
    std::span<const std::uint8_t> w_mxfp4, std::size_t n, std::size_t k) {
    const std::size_t k_blocks = k / 32u;
    std::vector<double> out(n * k);
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t kb = 0; kb < k_blocks; ++kb) {
            const std::uint8_t* blk = w_mxfp4.data() + (row * k_blocks + kb) * kMoeMxfp4BlockBytes;
            const double sc = ue8m0_to_double(blk[0]);
            for (std::size_t j = 0; j < 16u; ++j) {
                const std::uint8_t lo = blk[1u + j] & 0x0Fu;
                const std::uint8_t hi = static_cast<std::uint8_t>(blk[1u + j] >> 4);
                out[row * k + kb * 32u + j] = kE2M1Table[lo] * sc;
                out[row * k + kb * 32u + j + 16u] = kE2M1Table[hi] * sc;
            }
        }
    }
    return out;
}

[[nodiscard]] std::vector<double> gemm_fp64_ref(
    std::span<const double> a_deq, std::span<const double> w_deq, std::size_t m, std::size_t n, std::size_t k) {
    std::vector<double> out(m * n, 0.0);
    for (std::size_t r = 0; r < m; ++r) {
        const double* ar = a_deq.data() + r * k;
        for (std::size_t c = 0; c < n; ++c) {
            const double* wr = w_deq.data() + c * k;
            double acc = 0.0;
            for (std::size_t p = 0; p < k; ++p) {
                acc += ar[p] * wr[p];
            }
            out[r * n + c] = acc;
        }
    }
    return out;
}

[[nodiscard]] double compute_rel_l2(std::span<const double> got, std::span<const double> ref) noexcept {
    double err2 = 0.0;
    double ref2 = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = got[i] - ref[i];
        err2 += d * d;
        ref2 += ref[i] * ref[i];
    }
    if (ref2 == 0.0) {
        return std::sqrt(err2);
    }
    return std::sqrt(err2 / ref2);
}

[[nodiscard]] std::uint32_t splitmix32(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<std::uint32_t>(x ^ (x >> 31));
}

[[nodiscard]] std::uint16_t sample_bf16(std::size_t idx, std::uint32_t seed) noexcept {
    const std::uint32_t r = splitmix32((static_cast<std::uint64_t>(seed) << 32) ^ idx);
    const float u = static_cast<float>(static_cast<std::int32_t>(r) >> 8) / 8388608.0f;  // [-1, 1)
    return float_to_bf16_bits(u * 2.5f);
}

[[nodiscard]] std::uint8_t sample_e4m3(std::size_t idx, std::uint32_t seed) noexcept {
    const std::uint32_t r = splitmix32((static_cast<std::uint64_t>(seed) << 32) ^ idx);
    const std::uint8_t sign = static_cast<std::uint8_t>((r & 1u) << 7);
    const std::uint8_t exp = static_cast<std::uint8_t>(4u + ((r >> 1) % 7u));  // 4..10
    const std::uint8_t mant = static_cast<std::uint8_t>((r >> 5) & 7u);
    return static_cast<std::uint8_t>(sign | (exp << 3) | mant);
}

[[nodiscard]] std::uint8_t sample_ue8m0(std::size_t idx, std::uint32_t seed) noexcept {
    const std::uint32_t r = splitmix32((static_cast<std::uint64_t>(seed) << 32) ^ idx);
    return static_cast<std::uint8_t>(120u + (r % 10u));  // 2^-7 .. 2^2
}

[[nodiscard]] std::vector<std::uint8_t> sample_mxfp4_weights(std::size_t n, std::size_t k, std::uint32_t seed) {
    const std::size_t k_blocks = k / 32u;
    std::vector<std::uint8_t> w(n * k_blocks * kMoeMxfp4BlockBytes);
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t kb = 0; kb < k_blocks; ++kb) {
            std::uint8_t* blk = w.data() + (row * k_blocks + kb) * kMoeMxfp4BlockBytes;
            const std::size_t bidx = row * k_blocks + kb;
            blk[0] = sample_ue8m0(bidx, seed);
            for (std::size_t j = 0; j < 16u; ++j) {
                const std::uint32_t r = splitmix32((static_cast<std::uint64_t>(seed + 17u) << 32) ^ (bidx * 16u + j));
                blk[1u + j] = static_cast<std::uint8_t>(r & 0xFFu);
            }
        }
    }
    return w;
}

[[nodiscard]] std::vector<double> read_tensor_as_double(const amiom::Tensor& t) {
    if (t.dtype() == DataType::BF16) {
        const auto bits = t.to_vector<std::uint16_t>();
        std::vector<double> out(bits.size());
        for (std::size_t i = 0; i < bits.size(); ++i) {
            out[i] = bf16_bits_to_double(bits[i]);
        }
        return out;
    }
    const auto vals = t.to_vector<float>();
    std::vector<double> out(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) {
        out[i] = static_cast<double>(vals[i]);
    }
    return out;
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE(
        "mxfp4_gemm_decode matches fp64 reference for M in {1,4,16}, U8/F32 scales, block 32/128, split-K and direct") {
        amiom::Device dev(0);

        struct DecodeCase {
            std::size_t m;
            std::size_t n;
            std::size_t k;
            std::size_t act_block_size;
            DataType scale_dtype;
            DataType out_dtype;
            bool bf16_entry;
            bool use_scratch;
        };

        const std::vector<DecodeCase> cases = {
            // Split-K M=1 (N=256, K=5120 -> split_k=4) + direct M=1 (2304x5120, 5120x2304)
            {1, 256, 5120, 32, DataType::U8, DataType::BF16, false, true},
            {1, 256, 5120, 32, DataType::U8, DataType::F32, false, false},
            {1, 256, 5120, 128, DataType::F32, DataType::BF16, false, true},
            {1, 2304, 5120, 32, DataType::U8, DataType::BF16, true, true},
            {1, 5120, 2304, 32, DataType::U8, DataType::F32, true, true},
            // Small-M (M=4, 16)
            {4, 133, 256, 32, DataType::U8, DataType::BF16, true, true},
            {4, 133, 256, 128, DataType::F32, DataType::F32, false, false},
            {16, 256, 512, 32, DataType::U8, DataType::BF16, true, false},
            {16, 65, 256, 128, DataType::U8, DataType::F32, false, true},
            // Edge K=32, N=1
            {1, 1, 32, 32, DataType::U8, DataType::F32, true, true},
        };

        std::uint32_t seed = 1001u;
        for (const DecodeCase& c : cases) {
            INFO(
                "m=" << c.m << " n=" << c.n << " k=" << c.k << " bs=" << c.act_block_size
                     << " bf16_entry=" << c.bf16_entry << " use_scratch=" << c.use_scratch);
            const std::vector<std::uint8_t> hw = sample_mxfp4_weights(c.n, c.k, seed++);
            const std::vector<double> w_deq = dequant_block_mxfp4_fp64(hw, c.n, c.k);
            const amiom::Tensor dw =
                amiom::Tensor::from_vector(std::span<const std::uint8_t>{hw}, Shape{c.n, c.k}, DataType::MXFP4, dev);

            std::vector<double> ref;
            amiom::Tensor dout = amiom::create_device_tensor(Shape{c.m, c.n}, c.out_dtype, dev);
            const std::size_t ws_bytes = mxfp4_gemm_workspace_bytes(c.m, c.n, c.k);
            amiom::Tensor scratch =
                amiom::create_device_tensor(Shape{std::max<std::size_t>(ws_bytes, 256u)}, DataType::U8, dev);

            if (c.bf16_entry) {
                std::vector<std::uint16_t> hx(c.m * c.k);
                for (std::size_t i = 0; i < hx.size(); ++i) {
                    hx[i] = sample_bf16(i, seed);
                }
                ++seed;
                const std::vector<double> a_deq = fp8_e8m0_32_bf16_quant_deq_fp64(hx, c.m, c.k);
                ref = gemm_fp64_ref(a_deq, w_deq, c.m, c.n, c.k);

                const amiom::Tensor dx = amiom::Tensor::from_vector(
                    std::span<const std::uint16_t>{hx}, Shape{c.m, c.k}, DataType::BF16, dev);
                if (c.use_scratch) {
                    amiom::ops::mxfp4_gemm(dx, dw, dout, &scratch);
                } else {
                    amiom::ops::mxfp4_gemm(dx, dw, dout, nullptr);
                }
            } else {
                std::vector<std::uint8_t> ha(c.m * c.k);
                for (std::size_t i = 0; i < ha.size(); ++i) {
                    ha[i] = sample_e4m3(i, seed);
                }
                ++seed;
                const std::size_t s_cols = c.k / c.act_block_size;
                const amiom::Tensor da = amiom::Tensor::from_vector(
                    std::span<const std::uint8_t>{ha}, Shape{c.m, c.k}, DataType::F8_E4M3, dev);
                if (c.scale_dtype == DataType::U8) {
                    std::vector<std::uint8_t> has(c.m * s_cols);
                    for (std::size_t i = 0; i < has.size(); ++i) {
                        has[i] = sample_ue8m0(i, seed);
                    }
                    ++seed;
                    const std::vector<double> a_deq = dequant_fp8_fp64(ha, has, {}, c.m, c.k, c.act_block_size);
                    ref = gemm_fp64_ref(a_deq, w_deq, c.m, c.n, c.k);
                    const amiom::Tensor das = amiom::Tensor::from_vector(
                        std::span<const std::uint8_t>{has}, Shape{c.m, s_cols}, DataType::U8, dev);
                    amiom::ops::mxfp4_gemm_fp8(da, das, dw, dout, c.act_block_size, c.use_scratch ? &scratch : nullptr);
                } else {
                    std::vector<float> has(c.m * s_cols);
                    for (std::size_t i = 0; i < has.size(); ++i) {
                        has[i] = 0.05f + 0.15f * static_cast<float>(splitmix32(std::uint64_t{seed} * 1000u + i) & 15u);
                    }
                    ++seed;
                    const std::vector<double> a_deq = dequant_fp8_fp64(ha, {}, has, c.m, c.k, c.act_block_size);
                    ref = gemm_fp64_ref(a_deq, w_deq, c.m, c.n, c.k);
                    const amiom::Tensor das =
                        amiom::Tensor::from_vector(std::span<const float>{has}, Shape{c.m, s_cols}, DataType::F32, dev);
                    amiom::ops::mxfp4_gemm_fp8(da, das, dw, dout, c.act_block_size, c.use_scratch ? &scratch : nullptr);
                }
            }

            const std::vector<double> got = read_tensor_as_double(dout);
            const double rel_l2 = compute_rel_l2(got, ref);
            INFO("rel_l2=" << rel_l2);
            CHECK(rel_l2 <= 2e-3);
        }

        // Unaligned 1-byte and 3-byte Tensor::view() offsets for block_mxfp4 weights and a_fp8.
        for (std::size_t off : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
            constexpr std::size_t kM = 1u;
            constexpr std::size_t kN = 37u;
            constexpr std::size_t kK = 128u;
            const std::vector<std::uint8_t> hw = sample_mxfp4_weights(kN, kK, 2000u + static_cast<std::uint32_t>(off));
            std::vector<std::uint8_t> ha(kM * kK);
            std::vector<std::uint8_t> has(kM * (kK / 32u));
            for (std::size_t i = 0; i < ha.size(); ++i) {
                ha[i] = sample_e4m3(i, 2100u + static_cast<std::uint32_t>(off));
            }
            for (std::size_t i = 0; i < has.size(); ++i) {
                has[i] = sample_ue8m0(i, 2200u + static_cast<std::uint32_t>(off));
            }
            const std::vector<double> ref = gemm_fp64_ref(
                dequant_fp8_fp64(ha, has, {}, kM, kK, 32u), dequant_block_mxfp4_fp64(hw, kN, kK), kM, kN, kK);

            std::vector<std::uint8_t> w_pad(off + hw.size() + 7u, 0xA5u);
            std::copy(hw.begin(), hw.end(), w_pad.begin() + static_cast<std::ptrdiff_t>(off));
            std::vector<std::uint8_t> a_pad(off + ha.size() + 7u, 0x5Au);
            std::copy(ha.begin(), ha.end(), a_pad.begin() + static_cast<std::ptrdiff_t>(off));

            const amiom::Tensor w_parent = amiom::Tensor::from_vector(
                std::span<const std::uint8_t>{w_pad}, Shape{w_pad.size()}, DataType::U8, dev);
            const amiom::Tensor a_parent = amiom::Tensor::from_vector(
                std::span<const std::uint8_t>{a_pad}, Shape{a_pad.size()}, DataType::U8, dev);
            const amiom::Tensor vw = w_parent.view(off, Shape{kN, kK}, DataType::MXFP4);
            const amiom::Tensor va = a_parent.view(off, Shape{kM, kK}, DataType::F8_E4M3);
            const amiom::Tensor das =
                amiom::Tensor::from_vector(std::span<const std::uint8_t>{has}, Shape{kM, kK / 32u}, DataType::U8, dev);

            const amiom::Tensor dout = amiom::ops::mxfp4_gemm_fp8(va, das, vw, 32u);
            const double rel_l2 = compute_rel_l2(read_tensor_as_double(dout), ref);
            INFO("unaligned off=" << off << " rel_l2=" << rel_l2);
            CHECK(rel_l2 <= 2e-3);
        }

        // Allocating mxfp4_gemm(x, w) overload on a non-empty 3D [2, 3, 128] tensor.
        {
            constexpr std::size_t kM = 6u;
            constexpr std::size_t kN = 64u;
            constexpr std::size_t kK = 128u;
            std::vector<std::uint16_t> hx(kM * kK);
            for (std::size_t i = 0; i < hx.size(); ++i) {
                hx[i] = sample_bf16(i, 2500u);
            }
            const std::vector<std::uint8_t> hw = sample_mxfp4_weights(kN, kK, 2501u);
            const std::vector<double> ref = gemm_fp64_ref(
                fp8_e8m0_32_bf16_quant_deq_fp64(hx, kM, kK), dequant_block_mxfp4_fp64(hw, kN, kK), kM, kN, kK);
            const amiom::Tensor dx =
                amiom::Tensor::from_vector(std::span<const std::uint16_t>{hx}, Shape{2, 3, kK}, DataType::BF16, dev);
            const amiom::Tensor dw =
                amiom::Tensor::from_vector(std::span<const std::uint8_t>{hw}, Shape{kN, kK}, DataType::MXFP4, dev);
            const amiom::Tensor dout = amiom::ops::mxfp4_gemm(dx, dw);
            CHECK(dout.shape() == Shape{2, 3, kN});
            CHECK(dout.dtype() == DataType::BF16);
            CHECK(compute_rel_l2(read_tensor_as_double(dout), ref) <= 2e-3);
        }
    }

    TEST_CASE(
        "mxfp4_gemm_prefill WMMA matches fp64 reference across M in {17,32,77,128}, DS4.1 shapes, and edge cases") {
        amiom::Device dev(0);

        struct PrefillCase {
            std::size_t m;
            std::size_t n;
            std::size_t k;
            std::size_t act_block_size;
            DataType scale_dtype;
            DataType out_dtype;
            bool bf16_entry;
        };

        const std::vector<PrefillCase> cases = {
            // Non-tile multiples + odd K-blocks (K=32, 96) + act_block_size 128 & F32 scales
            {17, 33, 32, 32, DataType::U8, DataType::BF16, true},
            {17, 65, 96, 32, DataType::U8, DataType::F32, false},
            {32, 128, 256, 32, DataType::U8, DataType::BF16, true},
            {32, 133, 256, 128, DataType::F32, DataType::BF16, false},
            {77, 257, 256, 128, DataType::U8, DataType::F32, false},
            {128, 128, 128, 32, DataType::U8, DataType::BF16, true},
            // DS4.1 production shapes (2304, 5120) and (5120, 2304)
            {32, 2304, 5120, 32, DataType::U8, DataType::BF16, true},
            {32, 5120, 2304, 32, DataType::U8, DataType::F32, true},
            {77, 2304, 5120, 32, DataType::U8, DataType::BF16, false},
            {77, 5120, 2304, 32, DataType::U8, DataType::BF16, false},
        };

        std::uint32_t seed = 3001u;
        for (const PrefillCase& c : cases) {
            INFO(
                "m=" << c.m << " n=" << c.n << " k=" << c.k << " bs=" << c.act_block_size
                     << " bf16_entry=" << c.bf16_entry);
            const std::vector<std::uint8_t> hw = sample_mxfp4_weights(c.n, c.k, seed++);
            const std::vector<double> w_deq = dequant_block_mxfp4_fp64(hw, c.n, c.k);
            const amiom::Tensor dw =
                amiom::Tensor::from_vector(std::span<const std::uint8_t>{hw}, Shape{c.n, c.k}, DataType::MXFP4, dev);

            std::vector<double> ref;
            amiom::Tensor dout = amiom::create_device_tensor(Shape{c.m, c.n}, c.out_dtype, dev);
            const std::size_t ws_bytes = mxfp4_gemm_workspace_bytes(c.m, c.n, c.k);
            amiom::Tensor scratch =
                amiom::create_device_tensor(Shape{std::max<std::size_t>(ws_bytes, 256u)}, DataType::U8, dev);

            if (c.bf16_entry) {
                std::vector<std::uint16_t> hx(c.m * c.k);
                for (std::size_t i = 0; i < hx.size(); ++i) {
                    hx[i] = sample_bf16(i, seed);
                }
                ++seed;
                const std::vector<double> a_deq = fp8_e8m0_32_bf16_quant_deq_fp64(hx, c.m, c.k);
                ref = gemm_fp64_ref(a_deq, w_deq, c.m, c.n, c.k);

                const amiom::Tensor dx = amiom::Tensor::from_vector(
                    std::span<const std::uint16_t>{hx}, Shape{c.m, c.k}, DataType::BF16, dev);
                amiom::ops::mxfp4_gemm(dx, dw, dout, &scratch);
            } else {
                std::vector<std::uint8_t> ha(c.m * c.k);
                for (std::size_t i = 0; i < ha.size(); ++i) {
                    ha[i] = sample_e4m3(i, seed);
                }
                ++seed;
                const std::size_t s_cols = c.k / c.act_block_size;
                const amiom::Tensor da = amiom::Tensor::from_vector(
                    std::span<const std::uint8_t>{ha}, Shape{c.m, c.k}, DataType::F8_E4M3, dev);
                if (c.scale_dtype == DataType::U8) {
                    std::vector<std::uint8_t> has(c.m * s_cols);
                    for (std::size_t i = 0; i < has.size(); ++i) {
                        has[i] = sample_ue8m0(i, seed);
                    }
                    ++seed;
                    const std::vector<double> a_deq = dequant_fp8_fp64(ha, has, {}, c.m, c.k, c.act_block_size);
                    ref = gemm_fp64_ref(a_deq, w_deq, c.m, c.n, c.k);
                    const amiom::Tensor das = amiom::Tensor::from_vector(
                        std::span<const std::uint8_t>{has}, Shape{c.m, s_cols}, DataType::U8, dev);
                    amiom::ops::mxfp4_gemm_fp8(da, das, dw, dout, c.act_block_size, &scratch);
                } else {
                    std::vector<float> has(c.m * s_cols);
                    for (std::size_t i = 0; i < has.size(); ++i) {
                        has[i] = 0.05f + 0.15f * static_cast<float>(splitmix32(std::uint64_t{seed} * 1000u + i) & 15u);
                    }
                    ++seed;
                    const std::vector<double> a_deq = dequant_fp8_fp64(ha, {}, has, c.m, c.k, c.act_block_size);
                    ref = gemm_fp64_ref(a_deq, w_deq, c.m, c.n, c.k);
                    const amiom::Tensor das =
                        amiom::Tensor::from_vector(std::span<const float>{has}, Shape{c.m, s_cols}, DataType::F32, dev);
                    amiom::ops::mxfp4_gemm_fp8(da, das, dw, dout, c.act_block_size, &scratch);
                }
            }

            const double rel_l2 = compute_rel_l2(read_tensor_as_double(dout), ref);
            INFO("rel_l2=" << rel_l2);
            CHECK(rel_l2 <= 2e-3);
        }

        // Empty M=0, N=0 no-ops and K=0 zero-fill.
        {
            const amiom::Tensor x0 = amiom::create_device_tensor(Shape{0, 64}, DataType::BF16, dev);
            const amiom::Tensor w0 = amiom::create_device_tensor(Shape{32, 64}, DataType::MXFP4, dev);
            const amiom::Tensor o0 = amiom::ops::mxfp4_gemm(x0, w0);
            CHECK(o0.shape() == Shape{0, 32});

            const amiom::Tensor xk0 = amiom::create_device_tensor(Shape{4, 0}, DataType::BF16, dev);
            const amiom::Tensor wk0 = amiom::create_device_tensor(Shape{16, 0}, DataType::MXFP4, dev);
            std::vector<float> init_vals(std::size_t{4} * 16u, 9.0f);
            amiom::Tensor ok0 =
                amiom::Tensor::from_vector(std::span<const float>{init_vals}, Shape{4, 16}, DataType::F32, dev);
            amiom::ops::mxfp4_gemm(xk0, wk0, ok0);
            for (float v : ok0.to_vector<float>()) {
                CHECK(v == 0.0f);
            }
        }

        // Unaligned 3-byte view offset on prefill WMMA (M=20).
        {
            constexpr std::size_t kM = 20u;
            constexpr std::size_t kN = 37u;
            constexpr std::size_t kK = 96u;
            const std::vector<std::uint8_t> hw = sample_mxfp4_weights(kN, kK, 4100u);
            std::vector<std::uint8_t> ha(kM * kK);
            std::vector<std::uint8_t> has(kM * (kK / 32u));
            for (std::size_t i = 0; i < ha.size(); ++i) {
                ha[i] = sample_e4m3(i, 4101u);
            }
            for (std::size_t i = 0; i < has.size(); ++i) {
                has[i] = sample_ue8m0(i, 4102u);
            }
            const std::vector<double> ref = gemm_fp64_ref(
                dequant_fp8_fp64(ha, has, {}, kM, kK, 32u), dequant_block_mxfp4_fp64(hw, kN, kK), kM, kN, kK);
            std::vector<std::uint8_t> w_pad(3u + hw.size() + 5u, 0xA5u);
            std::copy(hw.begin(), hw.end(), w_pad.begin() + 3);
            std::vector<std::uint8_t> a_pad(3u + ha.size() + 5u, 0x5Au);
            std::copy(ha.begin(), ha.end(), a_pad.begin() + 3);
            const amiom::Tensor wp = amiom::Tensor::from_vector(
                std::span<const std::uint8_t>{w_pad}, Shape{w_pad.size()}, DataType::U8, dev);
            const amiom::Tensor ap = amiom::Tensor::from_vector(
                std::span<const std::uint8_t>{a_pad}, Shape{a_pad.size()}, DataType::U8, dev);
            const amiom::Tensor das =
                amiom::Tensor::from_vector(std::span<const std::uint8_t>{has}, Shape{kM, kK / 32u}, DataType::U8, dev);
            const amiom::Tensor dout = amiom::ops::mxfp4_gemm_fp8(
                ap.view(3u, Shape{kM, kK}, DataType::F8_E4M3), das, wp.view(3u, Shape{kN, kK}, DataType::MXFP4), 32u);
            CHECK(compute_rel_l2(read_tensor_as_double(dout), ref) <= 2e-3);
        }
    }

    TEST_CASE("mxfp4_grouped_gemm handles empty, MT==1, small (<=16), and large (>16, multi-tile) buckets") {
        amiom::Device dev(0);

        // 8 experts with uneven counts: 0, 1, 5, 0, 16, 17, 64, 83 (total S = 186 rows)
        const std::vector<std::size_t> counts = {0u, 1u, 5u, 0u, 16u, 17u, 64u, 83u};
        const std::size_t e = counts.size();
        std::vector<std::int32_t> offsets(e + 1u, 0);
        for (std::size_t i = 0; i < e; ++i) {
            offsets[i + 1u] = offsets[i] + static_cast<std::int32_t>(counts[i]);
        }
        const std::size_t s = static_cast<std::size_t>(offsets.back());

        struct GroupedCase {
            std::size_t n;
            std::size_t k;
            DataType out_dtype;
            bool use_scratch;
        };
        const std::vector<GroupedCase> cases = {
            {133u, 96u, DataType::BF16, true},
            {256u, 256u, DataType::F32, true},
            {65u, 32u, DataType::BF16, false},
        };

        std::uint32_t seed = 5001u;
        for (const GroupedCase& c : cases) {
            INFO("n=" << c.n << " k=" << c.k << " use_scratch=" << c.use_scratch);
            std::vector<std::uint16_t> hx(s * c.k);
            for (std::size_t i = 0; i < hx.size(); ++i) {
                hx[i] = sample_bf16(i, seed);
            }
            ++seed;
            const std::vector<double> a_deq = fp8_e8m0_32_bf16_quant_deq_fp64(hx, s, c.k);

            const std::size_t expert_w_bytes = c.n * (c.k / 32u) * kMoeMxfp4BlockBytes;
            std::vector<std::uint8_t> hw(e * expert_w_bytes);
            std::vector<double> ref(s * c.n, 0.0);
            for (std::size_t ei = 0; ei < e; ++ei) {
                const auto ew = sample_mxfp4_weights(c.n, c.k, seed++);
                std::copy(ew.begin(), ew.end(), hw.begin() + static_cast<std::ptrdiff_t>(ei * expert_w_bytes));
                if (counts[ei] == 0u) {
                    continue;
                }
                const auto ew_deq = dequant_block_mxfp4_fp64(ew, c.n, c.k);
                const std::size_t r0 = static_cast<std::size_t>(offsets[ei]);
                const auto sub_ref = gemm_fp64_ref(
                    std::span<const double>{a_deq}.subspan(r0 * c.k, counts[ei] * c.k), ew_deq, counts[ei], c.n, c.k);
                std::copy(sub_ref.begin(), sub_ref.end(), ref.begin() + static_cast<std::ptrdiff_t>(r0 * c.n));
            }

            const amiom::Tensor dx =
                amiom::Tensor::from_vector(std::span<const std::uint16_t>{hx}, Shape{s, c.k}, DataType::BF16, dev);
            const amiom::Tensor dw =
                amiom::Tensor::from_vector(std::span<const std::uint8_t>{hw}, Shape{e, c.n, c.k}, DataType::MXFP4, dev);
            const amiom::Tensor doff =
                amiom::Tensor::from_vector(std::span<const std::int32_t>{offsets}, Shape{e + 1u}, DataType::I32, dev);
            amiom::Tensor dout = amiom::create_device_tensor(Shape{s, c.n}, c.out_dtype, dev);

            if (c.use_scratch) {
                const std::size_t ws = mxfp4_grouped_gemm_workspace_bytes(s, c.n, c.k, e);
                amiom::Tensor scratch = amiom::create_device_tensor(Shape{ws}, DataType::U8, dev);
                amiom::ops::mxfp4_grouped_gemm(dx, dw, doff, dout, &scratch);
            } else {
                amiom::ops::mxfp4_grouped_gemm(dx, dw, doff, dout, nullptr);
            }

            const double rel_l2 = compute_rel_l2(read_tensor_as_double(dout), ref);
            INFO("rel_l2=" << rel_l2);
            CHECK(rel_l2 <= 2e-3);
        }
    }

    TEST_CASE("moe_mxfp4 matches fp64 reference, handles skips/duplicates/clamping/global-sort, and is bit-identical") {
        amiom::Device dev(0);

        auto run_moe_case = [&](std::size_t m,
                                std::size_t top_k,
                                std::size_t dim,
                                std::size_t inter_dim,
                                std::size_t num_experts_w,
                                std::size_t num_experts_param,
                                float swiglu_limit,
                                DataType rw_dtype,
                                DataType out_dtype,
                                float x_scale,
                                std::uint32_t seed) {
            INFO(
                "m=" << m << " top_k=" << top_k << " dim=" << dim << " inter=" << inter_dim << " E=" << num_experts_w
                     << " E_param=" << num_experts_param << " limit=" << swiglu_limit);
            const std::size_t eff_e = (num_experts_param == 0u) ? num_experts_w : num_experts_param;

            std::vector<std::uint16_t> hx(m * dim);
            for (std::size_t i = 0; i < hx.size(); ++i) {
                const float v = static_cast<float>(bf16_bits_to_double(sample_bf16(i, seed))) * x_scale;
                hx[i] = float_to_bf16_bits(v);
            }
            ++seed;

            const std::size_t w13_ebytes = inter_dim * (dim / 32u) * kMoeMxfp4BlockBytes;
            const std::size_t w2_ebytes = dim * (inter_dim / 32u) * kMoeMxfp4BlockBytes;
            std::vector<std::uint8_t> hw1(num_experts_w * w13_ebytes);
            std::vector<std::uint8_t> hw3(num_experts_w * w13_ebytes);
            std::vector<std::uint8_t> hw2(num_experts_w * w2_ebytes);
            std::vector<std::vector<double>> w1_deq(eff_e);
            std::vector<std::vector<double>> w3_deq(eff_e);
            std::vector<std::vector<double>> w2_deq(eff_e);
            for (std::size_t e = 0; e < num_experts_w; ++e) {
                const auto e1 = sample_mxfp4_weights(inter_dim, dim, seed++);
                const auto e3 = sample_mxfp4_weights(inter_dim, dim, seed++);
                const auto e2 = sample_mxfp4_weights(dim, inter_dim, seed++);
                std::copy(e1.begin(), e1.end(), hw1.begin() + static_cast<std::ptrdiff_t>(e * w13_ebytes));
                std::copy(e3.begin(), e3.end(), hw3.begin() + static_cast<std::ptrdiff_t>(e * w13_ebytes));
                std::copy(e2.begin(), e2.end(), hw2.begin() + static_cast<std::ptrdiff_t>(e * w2_ebytes));
                if (e < eff_e) {
                    w1_deq[e] = dequant_block_mxfp4_fp64(e1, inter_dim, dim);
                    w3_deq[e] = dequant_block_mxfp4_fp64(e3, inter_dim, dim);
                    w2_deq[e] = dequant_block_mxfp4_fp64(e2, dim, inter_dim);
                }
            }

            std::vector<std::int32_t> hids(m * top_k);
            std::vector<float> hrw_f32(m * top_k);
            std::vector<std::uint16_t> hrw_bf16(m * top_k);
            for (std::size_t tok = 0; tok < m; ++tok) {
                for (std::size_t s = 0; s < top_k; ++s) {
                    const std::uint32_t r = splitmix32((static_cast<std::uint64_t>(seed) << 32) ^ (tok * top_k + s));
                    // Force row 1 (when m >= 3) to all -1 skipped, row 0 to include a duplicate + a skip,
                    // and bias some picks to expert 0 to trigger >16 WMMA buckets on larger M.
                    std::int32_t eid = static_cast<std::int32_t>(r % eff_e);
                    if ((r & 15u) == 0u) {
                        eid = -1;
                    } else if ((r & 3u) == 0u) {
                        eid = 0;  // hot expert
                    }
                    if ((m >= 3u && tok == 1u) || (tok == 0u && top_k >= 3u && s == 0u)) {
                        eid = -1;
                    } else if (tok == 0u && top_k >= 3u && (s == 1u || s == 2u)) {
                        eid = 0;  // duplicate expert ID
                    } else if (eff_e > 1024u && tok == 2u && s < 4u) {
                        // Span all 256-expert chunks (including final partial chunk) to exercise s_carry propagation.
                        constexpr std::size_t kChunkTargets[4] = {1u, 256u, 513u, 1024u};
                        eid = static_cast<std::int32_t>(std::min(kChunkTargets[s], eff_e - 1u));
                    }
                    hids[tok * top_k + s] = eid;
                    const float wv = 0.1f + 0.15f * static_cast<float>((r >> 8) & 7u);
                    hrw_bf16[tok * top_k + s] = float_to_bf16_bits(wv);
                    hrw_f32[tok * top_k + s] = (rw_dtype == DataType::BF16)
                                                   ? static_cast<float>(bf16_bits_to_double(hrw_bf16[tok * top_k + s]))
                                                   : wv;
                }
            }

            // Host fp64 reference
            const std::vector<double> x_deq = fp8_e8m0_32_bf16_quant_deq_fp64(hx, m, dim);

            std::vector<double> ref(m * dim, 0.0);
            for (std::size_t tok = 0; tok < m; ++tok) {
                std::vector<std::pair<std::int32_t, std::size_t>> picks;
                for (std::size_t s = 0; s < top_k; ++s) {
                    const std::int32_t eid = hids[tok * top_k + s];
                    if (eid >= 0 && static_cast<std::size_t>(eid) < eff_e) {
                        picks.emplace_back(eid, s);
                    }
                }
                std::sort(picks.begin(), picks.end());
                const double* xr = x_deq.data() + tok * dim;
                for (const auto& [eid_i, slot] : picks) {
                    const std::size_t e = static_cast<std::size_t>(eid_i);
                    const double rw = static_cast<double>(hrw_f32[tok * top_k + slot]);
                    std::vector<float> h_f32(inter_dim);
                    for (std::size_t j = 0; j < inter_dim; ++j) {
                        double g = 0.0;
                        double u = 0.0;
                        const double* w1r = w1_deq[e].data() + j * dim;
                        const double* w3r = w3_deq[e].data() + j * dim;
                        for (std::size_t d = 0; d < dim; ++d) {
                            g += xr[d] * w1r[d];
                            u += xr[d] * w3r[d];
                        }
                        if (swiglu_limit > 0.0f) {
                            const double lim = static_cast<double>(swiglu_limit);
                            g = std::min(g, lim);
                            u = std::clamp(u, -lim, lim);
                        }
                        const double silu_g = (g < -88.0) ? 0.0 : (g / (1.0 + std::exp(-g)));
                        h_f32[j] = static_cast<float>(rw * (silu_g * u));
                    }
                    const std::vector<double> h_deq = fp8_e8m0_32_f32_quant_deq_fp64(h_f32, 1u, inter_dim);
                    for (std::size_t d = 0; d < dim; ++d) {
                        double y2 = 0.0;
                        const double* w2r = w2_deq[e].data() + d * inter_dim;
                        for (std::size_t j = 0; j < inter_dim; ++j) {
                            y2 += h_deq[j] * w2r[j];
                        }
                        ref[tok * dim + d] += y2;
                    }
                }
            }

            const amiom::Tensor dx =
                amiom::Tensor::from_vector(std::span<const std::uint16_t>{hx}, Shape{m, dim}, DataType::BF16, dev);
            const amiom::Tensor dw1 = amiom::Tensor::from_vector(
                std::span<const std::uint8_t>{hw1}, Shape{num_experts_w, inter_dim, dim}, DataType::MXFP4, dev);
            const amiom::Tensor dw3 = amiom::Tensor::from_vector(
                std::span<const std::uint8_t>{hw3}, Shape{num_experts_w, inter_dim, dim}, DataType::MXFP4, dev);
            const amiom::Tensor dw2 = amiom::Tensor::from_vector(
                std::span<const std::uint8_t>{hw2}, Shape{num_experts_w, dim, inter_dim}, DataType::MXFP4, dev);
            const amiom::Tensor dids =
                amiom::Tensor::from_vector(std::span<const std::int32_t>{hids}, Shape{m, top_k}, DataType::I32, dev);
            const amiom::Tensor drw =
                (rw_dtype == DataType::F32)
                    ? amiom::Tensor::from_vector(std::span<const float>{hrw_f32}, Shape{m, top_k}, DataType::F32, dev)
                    : amiom::Tensor::from_vector(
                          std::span<const std::uint16_t>{hrw_bf16}, Shape{m, top_k}, DataType::BF16, dev);

            amiom::ops::MoeMxfp4Params params{};
            params.swiglu_limit = swiglu_limit;
            params.num_experts = num_experts_param;

            const std::size_t ws_bytes = moe_mxfp4_workspace_bytes(m, top_k, dim, inter_dim, eff_e);
            amiom::Tensor scratch = amiom::create_device_tensor(Shape{ws_bytes}, DataType::U8, dev);
            amiom::Tensor out1 = amiom::create_device_tensor(Shape{m, dim}, out_dtype, dev);
            amiom::Tensor out2 = amiom::create_device_tensor(Shape{m, dim}, out_dtype, dev);

            amiom::ops::moe_mxfp4(dx, dw1, dw3, dw2, dids, drw, out1, scratch, params);
            amiom::ops::moe_mxfp4(dx, dw1, dw3, dw2, dids, drw, out2, scratch, params);

            // Bit-identical across repeated runs.
            if (out_dtype == DataType::BF16) {
                CHECK(out1.to_vector<std::uint16_t>() == out2.to_vector<std::uint16_t>());
            } else {
                CHECK(out1.to_vector<std::uint32_t>() == out2.to_vector<std::uint32_t>());
            }

            const std::vector<double> got = read_tensor_as_double(out1);
            const double rel_l2 = compute_rel_l2(got, ref);
            INFO("rel_l2=" << rel_l2);
            CHECK(rel_l2 <= 2e-3);

            // Verify all -1 row (row 1 when m >= 3) is exact 0.0.
            if (m >= 3u) {
                for (std::size_t d = 0; d < dim; ++d) {
                    CHECK(got[dim + d] == 0.0);
                }
            }
        };

        // Decode (M=1, top_k=6 backbone), DSpark (M=8, top_k=3, BF16 weights, F32 out),
        // Prefill with large + small buckets (M=36, top_k=6, large x_scale triggering +-10 clamp),
        // Unclamped (limit=0) + num_experts subset, global fallback sort (S=4100 > 4096),
        // and multi-chunk global prefix-sum (E=1025 > 1024 spanning 5 x 256-expert chunks).
        run_moe_case(1, 6, 128, 128, 16, 0, 10.0f, DataType::F32, DataType::BF16, 1.0f, 6001u);
        run_moe_case(8, 3, 128, 256, 12, 0, 10.0f, DataType::BF16, DataType::F32, 1.0f, 6101u);
        run_moe_case(36, 6, 128, 128, 12, 0, 10.0f, DataType::F32, DataType::BF16, 8.0f, 6201u);
        run_moe_case(6, 3, 128, 128, 12, 8, 0.0f, DataType::F32, DataType::F32, 1.0f, 6301u);
        run_moe_case(1025, 4, 32, 32, 8, 0, 10.0f, DataType::F32, DataType::BF16, 1.0f, 6401u);
        run_moe_case(8, 4, 32, 32, 1025, 0, 10.0f, DataType::F32, DataType::BF16, 1.0f, 6501u);
    }

    TEST_CASE("moe_mxfp4 views, zero-alloc Graph capture/replay, and active_tokens poisoned pad-row isolation") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);

        constexpr std::size_t kMaxM = 8u;
        constexpr std::size_t kTopK = 6u;
        constexpr std::size_t kDim = 128u;
        constexpr std::size_t kInter = 128u;
        constexpr std::size_t kE = 12u;
        constexpr std::uint16_t kPoison = 0xDEADu;

        // Place x, out, and scratch at aligned non-zero Tensor::view() offsets with sentinel guards.
        // Rows 5..7 of x and router_weights are poisoned with quiet NaN (row 5 retains valid expert_ids,
        // rows 6..7 use out-of-range expert_ids) to prove pad rows >= active_tokens are never read.
        constexpr std::uint16_t kBf16QNaN = 0x7FC0u;
        const std::size_t x_guard = 32u;
        std::vector<std::uint16_t> hx_backing(x_guard + kMaxM * kDim + x_guard, kPoison);
        for (std::size_t i = 0; i < kMaxM * kDim; ++i) {
            hx_backing[x_guard + i] = (i >= 5u * kDim) ? kBf16QNaN : sample_bf16(i, 7001u);
        }
        amiom::Tensor x_parent = amiom::Tensor::from_vector(
            std::span<const std::uint16_t>{hx_backing}, Shape{hx_backing.size()}, DataType::BF16, dev, &stream);
        const amiom::Tensor vx = x_parent.view(x_guard * sizeof(std::uint16_t), Shape{kMaxM, kDim}, DataType::BF16);

        const std::size_t w13_ebytes = kInter * (kDim / 32u) * kMoeMxfp4BlockBytes;
        const std::size_t w2_ebytes = kDim * (kInter / 32u) * kMoeMxfp4BlockBytes;
        std::vector<std::uint8_t> hw1(kE * w13_ebytes), hw3(kE * w13_ebytes), hw2(kE * w2_ebytes);
        std::uint32_t seed = 7100u;
        for (std::size_t e = 0; e < kE; ++e) {
            const auto e1 = sample_mxfp4_weights(kInter, kDim, seed++);
            const auto e3 = sample_mxfp4_weights(kInter, kDim, seed++);
            const auto e2 = sample_mxfp4_weights(kDim, kInter, seed++);
            std::copy(e1.begin(), e1.end(), hw1.begin() + static_cast<std::ptrdiff_t>(e * w13_ebytes));
            std::copy(e3.begin(), e3.end(), hw3.begin() + static_cast<std::ptrdiff_t>(e * w13_ebytes));
            std::copy(e2.begin(), e2.end(), hw2.begin() + static_cast<std::ptrdiff_t>(e * w2_ebytes));
        }
        // Non-zero 3-byte offset view for w1!
        std::vector<std::uint8_t> w1_pad(3u + hw1.size() + 5u, 0xA5u);
        std::copy(hw1.begin(), hw1.end(), w1_pad.begin() + 3);
        const amiom::Tensor w1_parent = amiom::Tensor::from_vector(
            std::span<const std::uint8_t>{w1_pad}, Shape{w1_pad.size()}, DataType::U8, dev, &stream);
        const amiom::Tensor vw1 = w1_parent.view(3u, Shape{kE, kInter, kDim}, DataType::MXFP4);
        const amiom::Tensor dw3 = amiom::Tensor::from_vector(
            std::span<const std::uint8_t>{hw3}, Shape{kE, kInter, kDim}, DataType::MXFP4, dev, &stream);
        const amiom::Tensor dw2 = amiom::Tensor::from_vector(
            std::span<const std::uint8_t>{hw2}, Shape{kE, kDim, kInter}, DataType::MXFP4, dev, &stream);

        std::vector<std::int32_t> hids(kMaxM * kTopK);
        std::vector<float> hrw(kMaxM * kTopK);
        for (std::size_t i = 0; i < hids.size(); ++i) {
            hids[i] = static_cast<std::int32_t>(splitmix32(7200u + i) % kE);
            hrw[i] = 0.25f;
        }
        // Poison pad rows >= 5 of router_weights with quiet NaN and rows >= 6 of expert_ids with out-of-range values
        // (row 5 keeps valid expert_ids with NaN x/router_weights; rows 3..4 stay live-capable for live=5).
        for (std::size_t tok = 5u; tok < kMaxM; ++tok) {
            for (std::size_t s = 0; s < kTopK; ++s) {
                hrw[tok * kTopK + s] = std::numeric_limits<float>::quiet_NaN();
                if (tok >= 6u) {
                    hids[tok * kTopK + s] = 999999;
                }
            }
        }
        const amiom::Tensor dids = amiom::Tensor::from_vector(
            std::span<const std::int32_t>{hids}, Shape{kMaxM, kTopK}, DataType::I32, dev, &stream);
        const amiom::Tensor drw =
            amiom::Tensor::from_vector(std::span<const float>{hrw}, Shape{kMaxM, kTopK}, DataType::F32, dev, &stream);

        const std::size_t out_guard = 32u;
        std::vector<std::uint16_t> out_poison(out_guard + kMaxM * kDim + out_guard, kPoison);
        amiom::Tensor out_parent = amiom::Tensor::from_vector(
            std::span<const std::uint16_t>{out_poison}, Shape{out_poison.size()}, DataType::BF16, dev, &stream);
        amiom::Tensor vout = out_parent.view(out_guard * sizeof(std::uint16_t), Shape{kMaxM, kDim}, DataType::BF16);

        const std::size_t ws_bytes = moe_mxfp4_workspace_bytes(kMaxM, kTopK, kDim, kInter, kE);
        amiom::Tensor scratch_parent = amiom::create_device_tensor(Shape{256u + ws_bytes + 256u}, DataType::U8, dev);
        amiom::Tensor vscratch = scratch_parent.view(256u, Shape{ws_bytes}, DataType::U8);

        std::int32_t init_active = 3;
        amiom::Tensor d_active = amiom::Tensor::from_vector(
            std::span<const std::int32_t>{&init_active, 1u}, Shape{1}, DataType::I32, dev, &stream);
        stream.synchronize();

        amiom::ops::MoeMxfp4Params params{};
        params.active_tokens = &d_active;

        // Capture Graph with zero device allocations.
        const std::size_t alloc_base = dev.allocated_bytes();
        amiom::Graph graph(dev);
        graph.begin_capture(stream);
        amiom::ops::moe_mxfp4(vx, vw1, dw3, dw2, dids, drw, vout, vscratch, params, &stream);
        graph.end_capture(stream);
        CHECK(graph.is_captured());
        CHECK(dev.allocated_bytes() == alloc_base);

        // Replay 1: active_tokens = 3 -> rows 0..2 match eager slice, rows 3..7 and guards remain 0xDEAD.
        for (std::int32_t live : {3, 5, 0}) {
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{out_poison}), out_parent);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::int32_t>{&live, 1u}), d_active);
            graph.replay(stream);
            stream.synchronize();
            CHECK(dev.allocated_bytes() == alloc_base);

            const std::vector<std::uint16_t> got_full = out_parent.to_vector<std::uint16_t>(&stream);
            for (std::size_t i = 0; i < out_guard; ++i) {
                CHECK(got_full[i] == kPoison);
                CHECK(got_full[out_guard + kMaxM * kDim + i] == kPoison);
            }
            for (std::size_t tok = static_cast<std::size_t>(live); tok < kMaxM; ++tok) {
                for (std::size_t d = 0; d < kDim; ++d) {
                    CHECK(got_full[out_guard + tok * kDim + d] == kPoison);
                }
            }
            if (live > 0) {
                // Compare live rows bit-identically against eager allocating moe_mxfp4 on the exact live prefix.
                const std::size_t lm = static_cast<std::size_t>(live);
                const amiom::Tensor x_live = amiom::Tensor::from_vector(
                    std::span<const std::uint16_t>{hx_backing}.subspan(x_guard, lm * kDim),
                    Shape{lm, kDim},
                    DataType::BF16,
                    dev);
                const amiom::Tensor ids_live = amiom::Tensor::from_vector(
                    std::span<const std::int32_t>{hids}.subspan(0, lm * kTopK), Shape{lm, kTopK}, DataType::I32, dev);
                const amiom::Tensor rw_live = amiom::Tensor::from_vector(
                    std::span<const float>{hrw}.subspan(0, lm * kTopK), Shape{lm, kTopK}, DataType::F32, dev);
                const amiom::Tensor eager = amiom::ops::moe_mxfp4(x_live, vw1, dw3, dw2, ids_live, rw_live);
                const std::vector<std::uint16_t> eager_u16 = eager.to_vector<std::uint16_t>();
                for (std::size_t i = 0; i < lm * kDim; ++i) {
                    CHECK(got_full[out_guard + i] == eager_u16[i]);
                }
            }
        }
    }
}  // TEST_SUITE("device")

namespace {

struct LocalSafetensors {
    struct Entry {
        std::string dtype;
        std::vector<std::size_t> shape;
        std::size_t begin = 0;
        std::size_t end = 0;
    };
    std::vector<std::byte> bytes;
    std::size_t data_offset = 0;
    std::map<std::string, Entry> tensors;

    static LocalSafetensors load(const std::filesystem::path& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            throw std::runtime_error("cannot open safetensors file: " + path.string());
        }
        const std::streamsize size = f.tellg();
        if (size < 8) {
            throw std::runtime_error("safetensors file too small: " + path.string());
        }
        LocalSafetensors st;
        st.bytes.resize(static_cast<std::size_t>(size));
        f.seekg(0, std::ios::beg);
        if (!f.read(reinterpret_cast<char*>(st.bytes.data()), size)) {
            throw std::runtime_error("failed reading safetensors file: " + path.string());
        }
        std::uint64_t header_len = 0;
        for (int i = 7; i >= 0; --i) {
            header_len = (header_len << 8) | std::to_integer<std::uint64_t>(st.bytes[static_cast<std::size_t>(i)]);
        }
        if (header_len > st.bytes.size() - 8u) {
            throw std::runtime_error("invalid safetensors header length: " + path.string());
        }
        st.data_offset = 8u + static_cast<std::size_t>(header_len);
        const auto* hdr = reinterpret_cast<const char*>(st.bytes.data() + 8u);
        const auto j = nlohmann::json::parse(hdr, hdr + header_len);
        for (const auto& [name, obj] : j.items()) {
            if (name == "__metadata__") {
                continue;
            }
            Entry e;
            e.dtype = obj.at("dtype").get<std::string>();
            for (const auto& d : obj.at("shape")) {
                e.shape.push_back(d.get<std::size_t>());
            }
            e.begin = obj.at("data_offsets").at(0).get<std::size_t>();
            e.end = obj.at("data_offsets").at(1).get<std::size_t>();
            if (e.begin > e.end || st.data_offset + e.end > st.bytes.size()) {
                throw std::runtime_error("invalid data_offsets for tensor " + name);
            }
            st.tensors.emplace(name, std::move(e));
        }
        return st;
    }

    template <typename T>
    std::span<const T> span(const std::string& name) const {
        const Entry& e = tensors.at(name);
        const std::size_t nbytes = e.end - e.begin;
        if (nbytes % sizeof(T) != 0u) {
            throw std::runtime_error("tensor byte size not divisible by element size: " + name);
        }
        return {reinterpret_cast<const T*>(bytes.data() + data_offset + e.begin), nbytes / sizeof(T)};
    }
};

}  // namespace

TEST_SUITE("device_golden") {
    TEST_CASE("mxfp4_gemm_fp8 matches all 8 golden fp4_gemm safetensors fixtures repacked to block_mxfp4") {
        const char* data_dir_env = std::getenv("AMIOM_DATA_DIR");
        REQUIRE(data_dir_env != nullptr);
        const std::filesystem::path gemm_dir = std::filesystem::path(data_dir_env) / "refdata" / "kernels" / "gemm";
        REQUIRE(std::filesystem::exists(gemm_dir));

        std::vector<std::filesystem::path> files;
        for (const auto& entry : std::filesystem::directory_iterator(gemm_dir)) {
            if (!entry.is_regular_file()) {
                continue;
            }
            const std::string fname = entry.path().filename().string();
            if (fname.starts_with("fp4_gemm_") && fname.ends_with(".safetensors")) {
                files.push_back(entry.path());
            }
        }
        std::sort(files.begin(), files.end());
        REQUIRE(files.size() == 8u);

        amiom::Device dev(0);
        for (const std::filesystem::path& file : files) {
            INFO("golden file: " << file.filename().string());
            const LocalSafetensors st = LocalSafetensors::load(file);
            const auto& a_e = st.tensors.at("a");
            const auto& as_e = st.tensors.at("a_s");
            const auto& b_e = st.tensors.at("b");
            const auto& c_e = st.tensors.at("c");
            REQUIRE(a_e.shape.size() == 2u);
            REQUIRE(b_e.shape.size() == 2u);
            REQUIRE(c_e.shape.size() == 2u);
            const std::size_t m = a_e.shape[0];
            const std::size_t k = a_e.shape[1];
            const std::size_t n = b_e.shape[0];
            REQUIRE(b_e.shape[1] == k / 2u);
            REQUIRE(c_e.shape[0] == m);
            REQUIRE(c_e.shape[1] == n);
            const std::size_t act_block_size = k / as_e.shape[1];

            std::vector<std::uint8_t> w_mxfp4(n * (k / 32u) * kMoeMxfp4BlockBytes);
            repack_adjacent_fp4_to_block_mxfp4(st.span<std::uint8_t>("b"), st.span<std::uint8_t>("b_s"), n, k, w_mxfp4);

            const amiom::Tensor da =
                amiom::Tensor::from_vector(st.span<std::uint8_t>("a"), Shape{m, k}, DataType::F8_E4M3, dev);
            const amiom::Tensor das = amiom::Tensor::from_vector(
                st.span<std::uint8_t>("a_s"), Shape{as_e.shape[0], as_e.shape[1]}, DataType::U8, dev);
            const amiom::Tensor dw =
                amiom::Tensor::from_vector(std::span<const std::uint8_t>{w_mxfp4}, Shape{n, k}, DataType::MXFP4, dev);

            const auto ref_u16 = st.span<std::uint16_t>("c");
            std::vector<double> ref(ref_u16.size());
            for (std::size_t i = 0; i < ref_u16.size(); ++i) {
                ref[i] = bf16_bits_to_double(ref_u16[i]);
            }

            const amiom::Tensor dout = amiom::ops::mxfp4_gemm_fp8(da, das, dw, act_block_size);
            const double rel_l2 = compute_rel_l2(read_tensor_as_double(dout), ref);
            INFO("rel_l2=" << rel_l2);
            CHECK(rel_l2 <= 2e-3);
        }
    }
}  // TEST_SUITE("device_golden")
