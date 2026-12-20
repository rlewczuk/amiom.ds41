// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/graph.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/sparse_attn.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/sparse_attn/sparse_attn_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::kKvFp4E4m3RowBytes;
using amiom::ops::kKvFp8E8m0RowBytes;
using amiom::ops::kSparseAttnDefaultScale;
using amiom::ops::kSparseAttnHeadDim;
using amiom::ops::kSparseAttnHeads;
using amiom::ops::kSparseAttnTileK;
using amiom::ops::KvEncoding;
using amiom::ops::sparse_attn_workspace_bytes;
using amiom::ops::detail::compute_sparse_attn_decode_splits;
using amiom::ops::detail::compute_sparse_attn_launch_config;
using amiom::ops::detail::compute_sparse_attn_workspace_bytes;
using amiom::ops::detail::kSparseAttnDecodeHeadsPerBlock;
using amiom::ops::detail::kSparseAttnDecodeThreads;
using amiom::ops::detail::kSparseAttnMaxDecodeSplits;
using amiom::ops::detail::kSparseAttnPartialBytes;
using amiom::ops::detail::kSparseAttnPrefillHeadsPerBlock;
using amiom::ops::detail::kSparseAttnPrefillThreads;
using amiom::ops::detail::kv_encoding_row_bytes;
using amiom::ops::detail::SparseAttnLaunchConfig;
using amiom::ops::detail::SparseAttnTensorMeta;
using amiom::ops::detail::SparseAttnValidatedSpec;
using amiom::ops::detail::validate_sparse_attn_dual_inputs;
using amiom::ops::detail::validate_sparse_attn_inputs;

SparseAttnTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer,
    std::size_t byte_offset = 0u,
    std::size_t byte_size = 0u,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    const std::size_t resolved_bytes = (byte_size > 0u) ? byte_size : amiom::byte_size(dtype, shape);
    return SparseAttnTensorMeta{
        .has_buffer = has_buffer,
        .buffer = buffer,
        .byte_offset = byte_offset,
        .byte_size = resolved_bytes,
        .shape = &shape,
        .dtype = dtype,
        .layout = layout,
        .device = device,
    };
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("sparse_attn constants and KV row widths match specification") {
        CHECK(kSparseAttnHeads == 64u);
        CHECK(kSparseAttnHeadDim == 512u);
        CHECK(kSparseAttnTileK == 64u);
        CHECK(kKvFp4E4m3RowBytes == 288u);
        CHECK(kKvFp8E8m0RowBytes == 528u);
        CHECK(std::bit_cast<std::uint32_t>(kSparseAttnDefaultScale) == 0x3D3504F3u);

        CHECK(kv_encoding_row_bytes(KvEncoding::Bf16) == 1024u);
        CHECK(kv_encoding_row_bytes(KvEncoding::Fp4E4m3) == 288u);
        CHECK(kv_encoding_row_bytes(KvEncoding::Fp8E8m0) == 528u);
        CHECK(kSparseAttnPartialBytes == 2064u);
        CHECK(kSparseAttnPartialBytes % 16u == 0u);
    }

    TEST_CASE("sparse_attn_workspace_bytes and decode split-K heuristic cover general H and prefill") {
        // Default 3-arg call assumes H = 64.
        CHECK(sparse_attn_workspace_bytes(1u, 1u, 640u) == sparse_attn_workspace_bytes(1u, 1u, 640u, 64u));

        // Decode B=1, M=1, H=64, K_idx=640 -> 8 head groups, target 64 CTAs -> 8 splits.
        CHECK(compute_sparse_attn_decode_splits(1u, 1u, 640u, 64u) == 8u);
        CHECK(sparse_attn_workspace_bytes(1u, 1u, 640u, 64u) == std::size_t{8} * 64u * kSparseAttnPartialBytes);

        // Decode B=1, M=1, H=16 (TP4), K_idx=640 -> 2 head groups, want 32, cap min(16, 640/64=10) -> 10 splits.
        CHECK(compute_sparse_attn_decode_splits(1u, 1u, 640u, 16u) == 10u);
        CHECK(sparse_attn_workspace_bytes(1u, 1u, 640u, 16u) == std::size_t{10} * 16u * kSparseAttnPartialBytes);

        // Decode B=1, M=1, H=16, K_idx=2048 -> capped at kSparseAttnMaxDecodeSplits (16).
        CHECK(compute_sparse_attn_decode_splits(1u, 1u, 2048u, 16u) == kSparseAttnMaxDecodeSplits);
        CHECK(
            sparse_attn_workspace_bytes(1u, 1u, 2048u, 16u) ==
            static_cast<std::size_t>(kSparseAttnMaxDecodeSplits) * 16u * kSparseAttnPartialBytes);

        // Decode B=1, M=1, H=7, K_idx=256 -> 1 head group, max_by_k = 4 -> 4 splits.
        CHECK(compute_sparse_attn_decode_splits(1u, 1u, 256u, 7u) == 4u);
        CHECK(sparse_attn_workspace_bytes(1u, 1u, 256u, 7u) == std::size_t{4} * 7u * kSparseAttnPartialBytes);

        // Small K_idx (< 128) or K_idx == 0 -> single-pass, 0 workspace bytes.
        CHECK(compute_sparse_attn_decode_splits(1u, 1u, 0u, 64u) == 1u);
        CHECK(compute_sparse_attn_decode_splits(1u, 1u, 127u, 64u) == 1u);
        CHECK(sparse_attn_workspace_bytes(1u, 1u, 64u, 64u) == 0u);
        CHECK(sparse_attn_workspace_bytes(1u, 1u, 0u, 16u) == 0u);

        // Large batch already saturating 64 CTAs (B=8, H=64 -> 64 CTAs) -> nsplit = 1, 0 bytes.
        CHECK(compute_sparse_attn_decode_splits(8u, 1u, 640u, 64u) == 1u);
        CHECK(sparse_attn_workspace_bytes(8u, 1u, 640u, 64u) == 0u);

        // Prefill (M > 1) -> always nsplit = 1, 0 workspace bytes.
        CHECK(compute_sparse_attn_decode_splits(1u, 2u, 640u, 64u) == 1u);
        CHECK(sparse_attn_workspace_bytes(1u, 16u, 640u, 64u) == 0u);
        CHECK(sparse_attn_workspace_bytes(1u, 64u, 640u, 16u) == 0u);

        // Empty batch or query rows -> 0 bytes.
        CHECK(sparse_attn_workspace_bytes(0u, 1u, 640u, 64u) == 0u);
        CHECK(sparse_attn_workspace_bytes(1u, 0u, 640u, 64u) == 0u);

        // H == 0 is rejected.
        CHECK_THROWS_AS((void)sparse_attn_workspace_bytes(1u, 1u, 640u, 0u), std::invalid_argument);
        CHECK_THROWS_AS((void)compute_sparse_attn_decode_splits(1u, 1u, 640u, 0u), std::invalid_argument);
    }

    TEST_CASE("compute_sparse_attn_launch_config separates decode split-K, single-pass, and WMMA prefill") {
        // Decode split-K (H=64, B=1, K_idx=640).
        const SparseAttnLaunchConfig dec_split = compute_sparse_attn_launch_config(1u, 1u, 640u, 64u, true);
        CHECK(dec_split.is_decode);
        CHECK(dec_split.nsplit == 8u);
        CHECK(dec_split.grid_x == 8u);
        CHECK(dec_split.grid_y == 8u);
        CHECK(dec_split.grid_z == 1u);
        CHECK(dec_split.block_x == kSparseAttnDecodeThreads);
        CHECK(dec_split.merge_grid_x == 8u);
        CHECK(dec_split.merge_grid_y == 1u);
        CHECK(dec_split.merge_block_x == kSparseAttnDecodeThreads);

        // Decode single-pass when allow_split_k == false (workspace == nullptr).
        const SparseAttnLaunchConfig dec_single = compute_sparse_attn_launch_config(1u, 1u, 640u, 16u, false);
        CHECK(dec_single.is_decode);
        CHECK(dec_single.nsplit == 1u);
        CHECK(dec_single.grid_x == 2u);
        CHECK(dec_single.grid_y == 1u);
        CHECK(dec_single.grid_z == 1u);
        CHECK(dec_single.block_x == kSparseAttnDecodeThreads);
        CHECK(dec_single.merge_grid_x == 0u);
        CHECK(dec_single.merge_grid_y == 0u);
        CHECK(dec_single.merge_block_x == 0u);

        // Prefill WMMA (M=16, H=16 -> 1 head group of 16; H=64 -> 4 head groups of 16; H=7 -> 1 head group).
        const SparseAttnLaunchConfig pre_16 = compute_sparse_attn_launch_config(2u, 16u, 640u, 16u, true);
        CHECK_FALSE(pre_16.is_decode);
        CHECK(pre_16.nsplit == 1u);
        CHECK(pre_16.grid_x == 1u);
        CHECK(pre_16.grid_y == 16u);
        CHECK(pre_16.grid_z == 2u);
        CHECK(pre_16.block_x == kSparseAttnPrefillThreads);
        CHECK(pre_16.merge_grid_x == 0u);

        const SparseAttnLaunchConfig pre_64 = compute_sparse_attn_launch_config(1u, 37u, 128u, 64u, true);
        CHECK_FALSE(pre_64.is_decode);
        CHECK(pre_64.grid_x == 4u);
        CHECK(pre_64.grid_y == 37u);
        CHECK(pre_64.grid_z == 1u);
        CHECK(pre_64.block_x == kSparseAttnPrefillThreads);

        const SparseAttnLaunchConfig pre_7 = compute_sparse_attn_launch_config(1u, 3u, 0u, 7u, true);
        CHECK_FALSE(pre_7.is_decode);
        CHECK(pre_7.grid_x == 1u);
        CHECK(pre_7.grid_y == 3u);
        CHECK(pre_7.grid_z == 1u);

        // Empty batch/query produces empty launch config.
        CHECK(compute_sparse_attn_launch_config(0u, 1u, 64u, 64u, true) == SparseAttnLaunchConfig{});
        CHECK(compute_sparse_attn_launch_config(1u, 0u, 64u, 64u, true) == SparseAttnLaunchConfig{});
        CHECK_THROWS_AS((void)compute_sparse_attn_launch_config(1u, 1u, 64u, 0u, true), std::invalid_argument);
    }

    TEST_CASE(
        "validate_sparse_attn_inputs enforces shapes, H>=1, dtypes, layouts, scale, device, workspace, aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf_q = 0;
        const int buf_kv = 1;
        const int buf_sink = 2;
        const int buf_idx = 3;
        const int buf_out = 4;
        const int buf_ws = 5;

        // Valid 3D and 4D across H in {1, 7, 16, 64} and all three KV encodings.
        for (std::size_t h : {std::size_t{1}, std::size_t{7}, std::size_t{16}, std::size_t{64}}) {
            const Shape sq3{1u, h, 512u};
            const Shape sq4{2u, 4u, h, 512u};
            const Shape ssink{h};
            const Shape sidx3{1u, 256u};
            const Shape sidx4{2u, 4u, 128u};

            for (KvEncoding enc : {KvEncoding::Bf16, KvEncoding::Fp4E4m3, KvEncoding::Fp8E8m0}) {
                const DataType kv_dt = (enc == KvEncoding::Bf16) ? DataType::BF16 : DataType::U8;
                const std::size_t kv_w = (enc == KvEncoding::Bf16)
                                             ? 512u
                                             : ((enc == KvEncoding::Fp4E4m3) ? kKvFp4E4m3RowBytes : kKvFp8E8m0RowBytes);
                const Shape skv2{300u, kv_w};
                const Shape skv3{2u, 300u, kv_w};

                const auto q3 = make_meta(sq3, DataType::BF16, &dev0, &buf_q, 2u);
                const auto kv2 = make_meta(skv2, kv_dt, &dev0, &buf_kv, (kv_dt == DataType::U8) ? 3u : 2u);
                const auto sink = make_meta(ssink, DataType::F32, &dev0, &buf_sink, 4u);
                const auto idx2 = make_meta(sidx3, DataType::I32, &dev0, &buf_idx, 4u);
                const auto out3 = make_meta(sq3, DataType::BF16, &dev0, &buf_out, 2u);

                // Allocating decode (split-K required bytes computed).
                const SparseAttnValidatedSpec sp3 = validate_sparse_attn_inputs(
                    q3, kv2, sink, idx2, nullptr, enc, kSparseAttnDefaultScale, nullptr, &dev0);
                CHECK(sp3.batch_size == 1u);
                CHECK(sp3.query_rows == 1u);
                CHECK(sp3.num_heads == h);
                CHECK(sp3.k_idx == 256u);
                CHECK(sp3.n_swa == 300u);
                CHECK(sp3.nsplit == compute_sparse_attn_decode_splits(1u, 1u, 256u, h));
                CHECK(sp3.required_workspace_bytes == compute_sparse_attn_workspace_bytes(1u, 1u, 256u, h));
                CHECK_FALSE(sp3.is_dual);

                // Preallocated decode without workspace forces single-pass (nsplit == 1).
                const SparseAttnValidatedSpec sp3_single = validate_sparse_attn_inputs(
                    q3, kv2, sink, idx2, &out3, enc, kSparseAttnDefaultScale, nullptr, &dev0);
                CHECK(sp3_single.nsplit == 1u);
                CHECK(sp3_single.required_workspace_bytes == 0u);

                // Preallocated decode with properly sized workspace enables split-K.
                const std::size_t ws_bytes = sparse_attn_workspace_bytes(1u, 1u, 256u, h);
                const Shape sws{ws_bytes > 0u ? ws_bytes : 64u};
                const auto ws = make_meta(sws, DataType::U8, &dev0, &buf_ws, 16u);
                const SparseAttnValidatedSpec sp3_split =
                    validate_sparse_attn_inputs(q3, kv2, sink, idx2, &out3, enc, kSparseAttnDefaultScale, &ws, &dev0);
                CHECK(sp3_split.nsplit == compute_sparse_attn_decode_splits(1u, 1u, 256u, h));

                // 4D prefill.
                const auto q4 = make_meta(sq4, DataType::BF16, &dev0, &buf_q);
                const auto kv3 = make_meta(skv3, kv_dt, &dev0, &buf_kv);
                const auto idx3 = make_meta(sidx4, DataType::I32, &dev0, &buf_idx);
                const auto out4 = make_meta(sq4, DataType::BF16, &dev0, &buf_out);
                const SparseAttnValidatedSpec sp4 = validate_sparse_attn_inputs(
                    q4, kv3, sink, idx3, &out4, enc, kSparseAttnDefaultScale, nullptr, nullptr);
                CHECK(sp4.batch_size == 2u);
                CHECK(sp4.query_rows == 4u);
                CHECK(sp4.num_heads == h);
                CHECK(sp4.k_idx == 128u);
                CHECK(sp4.nsplit == 1u);
            }
        }

        // Rejection tests.
        const Shape sq{1u, 64u, 512u};
        const Shape skv_bf16{128u, 512u};
        const Shape skv_fp4{128u, 288u};
        const Shape skv_fp8{128u, 528u};
        const Shape ssink{64u};
        const Shape sidx{1u, 256u};
        const auto q = make_meta(sq, DataType::BF16, &dev0, &buf_q);
        const auto kv_bf16 = make_meta(skv_bf16, DataType::BF16, &dev0, &buf_kv);
        const auto kv_fp4 = make_meta(skv_fp4, DataType::U8, &dev0, &buf_kv);
        const auto kv_fp8 = make_meta(skv_fp8, DataType::U8, &dev0, &buf_kv);
        const auto sink = make_meta(ssink, DataType::F32, &dev0, &buf_sink);
        const auto idx = make_meta(sidx, DataType::I32, &dev0, &buf_idx);
        const auto out = make_meta(sq, DataType::BF16, &dev0, &buf_out);

        // H == 0, D != 512, bad ranks.
        const Shape sq_h0{1u, 0u, 512u};
        const Shape sq_d256{1u, 64u, 256u};
        const Shape sq_2d{64u, 512u};
        const auto q_h0 = make_meta(sq_h0, DataType::BF16, &dev0, &buf_q, 0u, 0u);
        const auto q_d256 = make_meta(sq_d256, DataType::BF16, &dev0, &buf_q);
        const auto q_2d = make_meta(sq_2d, DataType::BF16, &dev0, &buf_q);
        const Shape ssink0{0u};
        const auto sink0 = make_meta(ssink0, DataType::F32, &dev0, &buf_sink, 0u, 0u);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(
                q_h0, kv_bf16, sink0, idx, nullptr, KvEncoding::Bf16, 1.0f, nullptr, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(
                q_d256, kv_bf16, sink, idx, nullptr, KvEncoding::Bf16, 1.0f, nullptr, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(
                q_2d, kv_bf16, sink, idx, nullptr, KvEncoding::Bf16, 1.0f, nullptr, nullptr),
            std::invalid_argument);

        // Mismatched dtypes / KV row widths / encodings.
        const auto q_f32 = make_meta(sq, DataType::F32, &dev0, &buf_q);
        const auto sink_bf16 = make_meta(ssink, DataType::BF16, &dev0, &buf_sink);
        const auto idx_u32 = make_meta(sidx, DataType::U32, &dev0, &buf_idx);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(
                q_f32, kv_bf16, sink, idx, nullptr, KvEncoding::Bf16, 1.0f, nullptr, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(q, kv_fp4, sink, idx, nullptr, KvEncoding::Bf16, 1.0f, nullptr, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(
                q, kv_fp8, sink, idx, nullptr, KvEncoding::Fp4E4m3, 1.0f, nullptr, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(
                q, kv_fp4, sink, idx, nullptr, KvEncoding::Fp8E8m0, 1.0f, nullptr, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(
                q, kv_bf16, sink_bf16, idx, nullptr, KvEncoding::Bf16, 1.0f, nullptr, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(
                q, kv_bf16, sink, idx_u32, nullptr, KvEncoding::Bf16, 1.0f, nullptr, nullptr),
            std::invalid_argument);
        // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange) -- intentional invalid enum test
        const auto bad_enc = static_cast<KvEncoding>(99);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(q, kv_bf16, sink, idx, nullptr, bad_enc, 1.0f, nullptr, nullptr),
            std::invalid_argument);

        // Layout check.
        const auto q_packed = make_meta(sq, DataType::BF16, &dev0, &buf_q, 0u, 0u, StorageLayout::OpaquePacked);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(
                q_packed, kv_bf16, sink, idx, nullptr, KvEncoding::Bf16, 1.0f, nullptr, nullptr),
            std::invalid_argument);

        // attn_sink head count mismatch & topk_idxs shape mismatch.
        const Shape ssink16{16u};
        const auto sink16 = make_meta(ssink16, DataType::F32, &dev0, &buf_sink);
        const Shape sidx_bad_m{2u, 256u};
        const auto idx_bad_m = make_meta(sidx_bad_m, DataType::I32, &dev0, &buf_idx);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(
                q, kv_bf16, sink16, idx, nullptr, KvEncoding::Bf16, 1.0f, nullptr, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(
                q, kv_bf16, sink, idx_bad_m, nullptr, KvEncoding::Bf16, 1.0f, nullptr, nullptr),
            std::invalid_argument);

        // Non-finite softmax_scale.
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(
                q,
                kv_bf16,
                sink,
                idx,
                nullptr,
                KvEncoding::Bf16,
                std::numeric_limits<float>::quiet_NaN(),
                nullptr,
                nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(
                q,
                kv_bf16,
                sink,
                idx,
                nullptr,
                KvEncoding::Bf16,
                std::numeric_limits<float>::infinity(),
                nullptr,
                nullptr),
            std::invalid_argument);

        // Device affinity.
        const auto kv_dev1 = make_meta(skv_bf16, DataType::BF16, &dev1, &buf_kv);
        const auto out_dev1 = make_meta(sq, DataType::BF16, &dev1, &buf_out);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(q, kv_dev1, sink, idx, nullptr, KvEncoding::Bf16, 1.0f, nullptr, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(
                q, kv_bf16, sink, idx, &out_dev1, KvEncoding::Bf16, 1.0f, nullptr, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(q, kv_bf16, sink, idx, &out, KvEncoding::Bf16, 1.0f, nullptr, &dev1),
            std::invalid_argument);

        // Output aliasing.
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(q, kv_bf16, sink, idx, &q, KvEncoding::Bf16, 1.0f, nullptr, nullptr),
            std::invalid_argument);

        // Workspace too small, wrong dtype, unaligned, or aliasing.
        const std::size_t req_ws = sparse_attn_workspace_bytes(1u, 1u, 256u, 64u);
        REQUIRE(req_ws > 0u);
        const Shape sws_small{req_ws - 1u};
        const Shape sws_ok{req_ws};
        const auto ws_small = make_meta(sws_small, DataType::U8, &dev0, &buf_ws);
        const auto ws_f32 = make_meta(sws_ok, DataType::F32, &dev0, &buf_ws);
        const auto ws_unaligned = make_meta(sws_ok, DataType::U8, &dev0, &buf_ws, 2u);
        const auto ws_alias_out = make_meta(sws_ok, DataType::U8, &dev0, &buf_out);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(q, kv_bf16, sink, idx, &out, KvEncoding::Bf16, 1.0f, &ws_small, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(q, kv_bf16, sink, idx, &out, KvEncoding::Bf16, 1.0f, &ws_f32, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(
                q, kv_bf16, sink, idx, &out, KvEncoding::Bf16, 1.0f, &ws_unaligned, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_inputs(
                q, kv_bf16, sink, idx, &out, KvEncoding::Bf16, 1.0f, &ws_alias_out, nullptr),
            std::invalid_argument);
    }

    TEST_CASE("validate_sparse_attn_dual_inputs enforces window_offset bounds, encodings, and pool affinity") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf_q = 0;
        const int buf_swa = 1;
        const int buf_glob = 2;
        const int buf_sink = 3;
        const int buf_idx = 4;
        const int buf_out = 5;

        const Shape sq{2u, 1u, 16u, 512u};
        const Shape sswa{2u, 128u, kKvFp8E8m0RowBytes};
        const Shape sglob{2u, 512u, kKvFp4E4m3RowBytes};
        const Shape ssink{16u};
        const Shape sidx{2u, 1u, 640u};

        const auto q = make_meta(sq, DataType::BF16, &dev0, &buf_q);
        const auto swa = make_meta(sswa, DataType::U8, &dev0, &buf_swa);
        const auto glob = make_meta(sglob, DataType::U8, &dev0, &buf_glob);
        const auto sink = make_meta(ssink, DataType::F32, &dev0, &buf_sink);
        const auto idx = make_meta(sidx, DataType::I32, &dev0, &buf_idx);
        const auto out = make_meta(sq, DataType::BF16, &dev0, &buf_out);

        // Valid boundary window_offset == 0, mid == 64, max == N_swa (128).
        for (std::size_t off : {std::size_t{0}, std::size_t{64}, std::size_t{128}}) {
            const SparseAttnValidatedSpec sp = validate_sparse_attn_dual_inputs(
                q,
                swa,
                glob,
                sink,
                idx,
                off,
                &out,
                KvEncoding::Fp8E8m0,
                KvEncoding::Fp4E4m3,
                kSparseAttnDefaultScale,
                nullptr,
                &dev0);
            CHECK(sp.is_dual);
            CHECK(sp.batch_size == 2u);
            CHECK(sp.query_rows == 1u);
            CHECK(sp.num_heads == 16u);
            CHECK(sp.n_swa == 128u);
            CHECK(sp.n_global == 512u);
            CHECK(sp.window_offset == off);
            CHECK(sp.swa_encoding == KvEncoding::Fp8E8m0);
            CHECK(sp.global_encoding == KvEncoding::Fp4E4m3);
        }

        // window_offset > N_swa must throw.
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_dual_inputs(
                q,
                swa,
                glob,
                sink,
                idx,
                129u,
                &out,
                KvEncoding::Fp8E8m0,
                KvEncoding::Fp4E4m3,
                kSparseAttnDefaultScale,
                nullptr,
                &dev0),
            std::invalid_argument);

        // Batch mismatch on global_kv, wrong device on global_kv, aliasing out with global_kv.
        const Shape sglob_bad_b{1u, 512u, kKvFp4E4m3RowBytes};
        const auto glob_bad_b = make_meta(sglob_bad_b, DataType::U8, &dev0, &buf_glob);
        const auto glob_dev1 = make_meta(sglob, DataType::U8, &dev1, &buf_glob);
        const auto out_alias_glob = make_meta(sq, DataType::BF16, &dev0, &buf_glob);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_dual_inputs(
                q,
                swa,
                glob_bad_b,
                sink,
                idx,
                128u,
                &out,
                KvEncoding::Fp8E8m0,
                KvEncoding::Fp4E4m3,
                kSparseAttnDefaultScale,
                nullptr,
                &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_dual_inputs(
                q,
                swa,
                glob_dev1,
                sink,
                idx,
                128u,
                &out,
                KvEncoding::Fp8E8m0,
                KvEncoding::Fp4E4m3,
                kSparseAttnDefaultScale,
                nullptr,
                &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_sparse_attn_dual_inputs(
                q,
                swa,
                glob,
                sink,
                idx,
                128u,
                &out_alias_glob,
                KvEncoding::Fp8E8m0,
                KvEncoding::Fp4E4m3,
                kSparseAttnDefaultScale,
                nullptr,
                &dev0),
            std::invalid_argument);
    }
}  // TEST_SUITE("host")

namespace {

float ref_bf16_to_f32(std::uint16_t h) noexcept { return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16); }

std::uint16_t ref_f32_to_bf16_rne(float f) noexcept {
    if (std::isnan(f)) {
        return static_cast<std::uint16_t>((std::bit_cast<std::uint32_t>(f) | 0x00400000u) >> 16);
    }
    const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
    return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

double ref_e4m3_to_f64(std::uint8_t code) noexcept {
    const bool neg = (code & 0x80u) != 0u;
    const std::uint32_t exp = (code >> 3) & 0x0Fu;
    const std::uint32_t mant = code & 0x07u;
    double mag = 0.0;
    if (exp == 0u) {
        mag = static_cast<double>(mant) * std::ldexp(1.0, -9);
    } else if (exp == 15u && mant == 7u) {
        return std::numeric_limits<double>::quiet_NaN();
    } else {
        mag = (1.0 + static_cast<double>(mant) / 8.0) * std::ldexp(1.0, static_cast<int>(exp) - 7);
    }
    return neg ? -mag : mag;
}

double ref_ue8m0_to_f64(std::uint8_t byte) noexcept {
    if (byte == 0u) {
        return std::ldexp(1.0, -127);
    }
    if (byte == 255u) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::ldexp(1.0, static_cast<int>(byte) - 127);
}

double ref_e2m1_to_f64(std::uint8_t nibble) noexcept {
    static constexpr double kTable[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double mag = kTable[nibble & 0x7u];
    return ((nibble & 0x8u) != 0u) ? -mag : mag;
}

std::uint8_t ref_f32_to_e4m3_rne(float q) noexcept {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(q);
    const std::uint8_t sign = static_cast<std::uint8_t>((u >> 24) & 0x80u);
    const std::uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x43E00000u) {
        return static_cast<std::uint8_t>(sign | 0x7Eu);
    }
    const std::uint32_t f32_exp = abs_u >> 23;
    if (f32_exp >= 121u) {
        const std::uint32_t f32_mant = abs_u & 0x007FFFFFu;
        const std::uint32_t m = f32_mant >> 20;
        const std::uint32_t rem = f32_mant & 0x000FFFFFu;
        std::uint32_t code = ((f32_exp - 120u) << 3) | m;
        if (rem > 0x00080000u || (rem == 0x00080000u && ((m & 1u) != 0u))) {
            ++code;
        }
        return static_cast<std::uint8_t>(sign | code);
    }
    if (f32_exp < 117u) {
        return sign;
    }
    const std::uint32_t sig = 0x00800000u | (abs_u & 0x007FFFFFu);
    const std::uint32_t shift = 141u - f32_exp;
    std::uint32_t q_sub = sig >> shift;
    const std::uint32_t half = 1u << (shift - 1u);
    const std::uint32_t rem = sig & ((1u << shift) - 1u);
    if (rem > half || (rem == half && ((q_sub & 1u) != 0u))) {
        ++q_sub;
    }
    return static_cast<std::uint8_t>(sign | q_sub);
}

std::uint8_t ref_f32_to_e2m1_rne(float q) noexcept {
    const std::uint8_t sign = (std::signbit(q)) ? 0x8u : 0x0u;
    const float a = std::fabs(q);
    std::uint8_t mag = 0u;
    mag += static_cast<std::uint8_t>(a > 0.25f);
    mag += static_cast<std::uint8_t>(a >= 0.75f);
    mag += static_cast<std::uint8_t>(a > 1.25f);
    mag += static_cast<std::uint8_t>(a >= 1.75f);
    mag += static_cast<std::uint8_t>(a > 2.5f);
    mag += static_cast<std::uint8_t>(a >= 3.5f);
    mag += static_cast<std::uint8_t>(a > 5.0f);
    return static_cast<std::uint8_t>(sign | mag);
}

std::vector<std::uint8_t> ref_pack_fp8_e8m0(std::span<const std::uint16_t> bf16_rows, std::size_t num_rows) {
    std::vector<std::uint8_t> out(num_rows * kKvFp8E8m0RowBytes, 0u);
    for (std::size_t r = 0; r < num_rows; ++r) {
        const std::uint16_t* src = bf16_rows.data() + r * kSparseAttnHeadDim;
        std::uint8_t* dst = out.data() + r * kKvFp8E8m0RowBytes;
        for (std::size_t blk = 0; blk < 16u; ++blk) {
            float amax = 0.0f;
            for (std::size_t i = 0; i < 32u; ++i) {
                amax = std::max(amax, std::fabs(ref_bf16_to_f32(src[blk * 32u + i])));
            }
            const float p = std::max(amax, 1e-4f) * static_cast<float>(1.0 / 448.0);
            const std::uint32_t u = std::bit_cast<std::uint32_t>(p);
            const std::uint32_t k = ((u >> 23) & 0xFFu) + (((u & 0x007FFFFFu) != 0u) ? 1u : 0u);
            const auto scale_byte = static_cast<std::uint8_t>(k);
            const float inv_s = std::bit_cast<float>((254u - k) << 23);
            dst[512u + blk] = scale_byte;
            for (std::size_t i = 0; i < 32u; ++i) {
                dst[blk * 32u + i] = ref_f32_to_e4m3_rne(ref_bf16_to_f32(src[blk * 32u + i]) * inv_s);
            }
        }
    }
    return out;
}

std::vector<std::uint8_t> ref_pack_fp4_e4m3(std::span<const std::uint16_t> bf16_rows, std::size_t num_rows) {
    std::vector<std::uint8_t> out(num_rows * kKvFp4E4m3RowBytes, 0u);
    for (std::size_t r = 0; r < num_rows; ++r) {
        const std::uint16_t* src = bf16_rows.data() + r * kSparseAttnHeadDim;
        std::uint8_t* dst = out.data() + r * kKvFp4E4m3RowBytes;
        for (std::size_t blk = 0; blk < 32u; ++blk) {
            float amax = 0.0f;
            for (std::size_t i = 0; i < 16u; ++i) {
                amax = std::max(amax, std::fabs(ref_bf16_to_f32(src[blk * 16u + i])));
            }
            const float floored = std::max(amax, 6.0f * std::ldexp(1.0f, -9));
            const std::uint8_t scale_byte = ref_f32_to_e4m3_rne(floored / 6.0f);
            const auto scale_f32 = static_cast<float>(ref_e4m3_to_f64(scale_byte));
            dst[256u + blk] = scale_byte;
            for (std::size_t i = 0; i < 16u; i += 2u) {
                const std::uint8_t c0 = ref_f32_to_e2m1_rne(ref_bf16_to_f32(src[blk * 16u + i]) / scale_f32);
                const std::uint8_t c1 = ref_f32_to_e2m1_rne(ref_bf16_to_f32(src[blk * 16u + i + 1u]) / scale_f32);
                dst[blk * 8u + (i >> 1)] = static_cast<std::uint8_t>((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4));
            }
        }
    }
    return out;
}

void ref_dequant_kv_row_f64(
    const std::uint8_t* raw_bytes, std::size_t row_idx, KvEncoding enc, std::array<double, kSparseAttnHeadDim>& out) {
    if (enc == KvEncoding::Bf16) {
        const auto* row = reinterpret_cast<const std::uint16_t*>(raw_bytes) + row_idx * kSparseAttnHeadDim;
        for (std::size_t d = 0; d < kSparseAttnHeadDim; ++d) {
            out[d] = static_cast<double>(ref_bf16_to_f32(row[d]));
        }
    } else if (enc == KvEncoding::Fp8E8m0) {
        const std::uint8_t* row = raw_bytes + row_idx * kKvFp8E8m0RowBytes;
        for (std::size_t blk = 0; blk < 16u; ++blk) {
            const double sc = ref_ue8m0_to_f64(row[512u + blk]);
            for (std::size_t i = 0; i < 32u; ++i) {
                out[blk * 32u + i] = ref_e4m3_to_f64(row[blk * 32u + i]) * sc;
            }
        }
    } else {
        const std::uint8_t* row = raw_bytes + row_idx * kKvFp4E4m3RowBytes;
        for (std::size_t blk = 0; blk < 32u; ++blk) {
            const double sc = ref_e4m3_to_f64(row[256u + blk]);
            for (std::size_t i = 0; i < 8u; ++i) {
                const std::uint8_t b = row[blk * 8u + i];
                out[blk * 16u + 2u * i] = ref_e2m1_to_f64(b & 0x0Fu) * sc;
                out[blk * 16u + 2u * i + 1u] = ref_e2m1_to_f64((b >> 4) & 0x0Fu) * sc;
            }
        }
    }
}

std::vector<std::uint16_t> ref_sparse_attn_f64(
    std::span<const std::uint16_t> q,
    const std::uint8_t* swa_bytes,
    std::size_t n_swa,
    KvEncoding swa_enc,
    const std::uint8_t* glob_bytes,
    std::size_t n_global,
    KvEncoding glob_enc,
    std::size_t window_offset,
    std::span<const float> attn_sink,
    std::span<const std::int32_t> topk_idxs,
    std::size_t batch_size,
    std::size_t query_rows,
    std::size_t num_heads,
    std::size_t k_idx,
    float softmax_scale) {
    const std::size_t swa_row_bytes = kv_encoding_row_bytes(swa_enc);
    const std::size_t glob_row_bytes = (glob_bytes != nullptr) ? kv_encoding_row_bytes(glob_enc) : 0u;
    const std::size_t total_kv = (glob_bytes != nullptr) ? (window_offset + n_global) : n_swa;

    std::vector<std::uint16_t> out(batch_size * query_rows * num_heads * kSparseAttnHeadDim, 0u);
    std::array<double, kSparseAttnHeadDim> kv_row{};
    std::vector<double> scores;
    std::vector<std::array<double, kSparseAttnHeadDim>> valid_rows;

    for (std::size_t b = 0; b < batch_size; ++b) {
        const std::uint8_t* swa_b = swa_bytes + b * n_swa * swa_row_bytes;
        const std::uint8_t* glob_b = (glob_bytes != nullptr) ? (glob_bytes + b * n_global * glob_row_bytes) : nullptr;
        for (std::size_t m = 0; m < query_rows; ++m) {
            const std::int32_t* row_idxs = topk_idxs.data() + (b * query_rows + m) * k_idx;
            valid_rows.clear();
            for (std::size_t k = 0; k < k_idx; ++k) {
                const std::int32_t slot = row_idxs[k];
                if (slot < 0 || static_cast<std::size_t>(slot) >= total_kv) {
                    continue;
                }
                const auto u = static_cast<std::size_t>(slot);
                if (glob_b == nullptr || u < window_offset) {
                    ref_dequant_kv_row_f64(swa_b, u, swa_enc, kv_row);
                } else {
                    ref_dequant_kv_row_f64(glob_b, u - window_offset, glob_enc, kv_row);
                }
                valid_rows.push_back(kv_row);
            }

            if (valid_rows.empty()) {
                continue;  // output stays exact 0x0000
            }

            scores.resize(valid_rows.size());
            for (std::size_t h = 0; h < num_heads; ++h) {
                const std::uint16_t* q_ptr = q.data() + ((b * query_rows + m) * num_heads + h) * kSparseAttnHeadDim;
                std::uint16_t* o_ptr = out.data() + ((b * query_rows + m) * num_heads + h) * kSparseAttnHeadDim;

                double max_s = -std::numeric_limits<double>::infinity();
                for (std::size_t j = 0; j < valid_rows.size(); ++j) {
                    double dot = 0.0;
                    for (std::size_t d = 0; d < kSparseAttnHeadDim; ++d) {
                        dot += static_cast<double>(ref_bf16_to_f32(q_ptr[d])) * valid_rows[j][d];
                    }
                    scores[j] = dot * static_cast<double>(softmax_scale);
                    max_s = std::max(max_s, scores[j]);
                }

                const double sink_val = static_cast<double>(attn_sink[h]);
                const double m_eff = std::max(max_s, sink_val);
                double denom = std::exp(sink_val - m_eff);
                std::array<double, kSparseAttnHeadDim> acc{};
                acc.fill(0.0);
                // Decode (M == 1) keeps full F32 P for split-K associativity; prefill WMMA (M > 1) rounds P to BF16
                // per spec (kernels.py:165).
                const bool round_p_bf16 = (query_rows > 1u);
                for (std::size_t j = 0; j < valid_rows.size(); ++j) {
                    const double p_f64 = std::exp(scores[j] - m_eff);
                    denom += p_f64;
                    const double p_pv = round_p_bf16 ? (static_cast<double>(ref_bf16_to_f32(ref_f32_to_bf16_rne(
                                                            static_cast<float>(std::exp(scores[j] - max_s))))) *
                                                        std::exp(max_s - m_eff))
                                                     : p_f64;
                    for (std::size_t d = 0; d < kSparseAttnHeadDim; ++d) {
                        acc[d] += p_pv * valid_rows[j][d];
                    }
                }
                for (std::size_t d = 0; d < kSparseAttnHeadDim; ++d) {
                    o_ptr[d] = ref_f32_to_bf16_rne(static_cast<float>(acc[d] / denom));
                }
            }
        }
    }
    return out;
}

double rel_l2_error(std::span<const std::uint16_t> got, std::span<const std::uint16_t> expected) {
    REQUIRE(got.size() == expected.size());
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const float g = ref_bf16_to_f32(got[i]);
        const float e = ref_bf16_to_f32(expected[i]);
        REQUIRE_FALSE(std::isnan(g));
        REQUIRE_FALSE(std::isinf(g));
        const double d = static_cast<double>(g) - static_cast<double>(e);
        diff_sq += d * d;
        ref_sq += static_cast<double>(e) * static_cast<double>(e);
    }
    if (ref_sq == 0.0) {
        return std::sqrt(diff_sq);
    }
    return std::sqrt(diff_sq / ref_sq);
}

std::vector<std::uint16_t> make_random_bf16(std::size_t count, std::uint64_t seed, float stddev = 1.0f) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, stddev);
    std::vector<std::uint16_t> v(count);
    for (std::uint16_t& x : v) {
        x = ref_f32_to_bf16_rne(dist(rng));
    }
    return v;
}

std::vector<float> make_random_sink(std::size_t num_heads, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    std::vector<float> v(num_heads);
    for (float& x : v) {
        x = dist(rng);
    }
    return v;
}

std::vector<std::int32_t> make_random_topk_idxs(
    std::size_t batch_size,
    std::size_t query_rows,
    std::size_t k_idx,
    std::size_t total_kv,
    double drop_prob,
    std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::int32_t> slot_dist(0, static_cast<std::int32_t>(total_kv - 1u));
    std::uniform_real_distribution<double> u_dist(0.0, 1.0);
    std::vector<std::int32_t> idxs(batch_size * query_rows * k_idx, -1);
    for (std::size_t i = 0; i < idxs.size(); ++i) {
        if (u_dist(rng) >= drop_prob) {
            idxs[i] = slot_dist(rng);
        }
    }
    return idxs;
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("decode single-pool BF16 matches fp64 reference across H=64, H=16, H=7, split-K and single-pass") {
        amiom::Device dev(0);
        amiom::Stream& stream = dev.compute_stream();

        struct DecodeCase {
            std::size_t b;
            std::size_t h;
            std::size_t n_kv;
            std::size_t k_idx;
            std::uint64_t seed;
        };
        const DecodeCase cases[] = {
            {1u, 64u, 700u, 640u, 101u},
            {1u, 16u, 700u, 640u, 202u},
            {2u, 7u, 300u, 193u, 303u},
            {1u, 16u, 100u, 45u, 404u},
        };

        for (const DecodeCase& c : cases) {
            CAPTURE(c.b);
            CAPTURE(c.h);
            CAPTURE(c.n_kv);
            CAPTURE(c.k_idx);
            const auto h_q = make_random_bf16(c.b * 1u * c.h * kSparseAttnHeadDim, c.seed);
            const auto h_kv = make_random_bf16(c.b * c.n_kv * kSparseAttnHeadDim, c.seed + 1u);
            const auto h_sink = make_random_sink(c.h, c.seed + 2u);
            const auto h_idxs = make_random_topk_idxs(c.b, 1u, c.k_idx, c.n_kv, 0.15, c.seed + 3u);

            const auto ref = ref_sparse_attn_f64(
                h_q,
                reinterpret_cast<const std::uint8_t*>(h_kv.data()),
                c.n_kv,
                KvEncoding::Bf16,
                nullptr,
                0u,
                KvEncoding::Bf16,
                c.n_kv,
                h_sink,
                h_idxs,
                c.b,
                1u,
                c.h,
                c.k_idx,
                kSparseAttnDefaultScale);

            const Shape sq = (c.b == 1u) ? Shape{1u, c.h, kSparseAttnHeadDim} : Shape{c.b, 1u, c.h, kSparseAttnHeadDim};
            const Shape skv = (c.b == 1u) ? Shape{c.n_kv, kSparseAttnHeadDim} : Shape{c.b, c.n_kv, kSparseAttnHeadDim};
            const Shape sidx = (c.b == 1u) ? Shape{1u, c.k_idx} : Shape{c.b, 1u, c.k_idx};

            const amiom::Tensor d_q =
                amiom::Tensor::from_vector(std::span<const std::uint16_t>{h_q}, sq, DataType::BF16, dev);
            const amiom::Tensor d_kv =
                amiom::Tensor::from_vector(std::span<const std::uint16_t>{h_kv}, skv, DataType::BF16, dev);
            const amiom::Tensor d_sink =
                amiom::Tensor::from_vector(std::span<const float>{h_sink}, Shape{c.h}, DataType::F32, dev);
            const amiom::Tensor d_idx =
                amiom::Tensor::from_vector(std::span<const std::int32_t>{h_idxs}, sidx, DataType::I32, dev);

            // 1. Allocating overload (uses split-K when nsplit > 1).
            const amiom::Tensor d_out_alloc =
                amiom::ops::sparse_attn(d_q, d_kv, d_sink, d_idx, KvEncoding::Bf16, kSparseAttnDefaultScale, &stream);
            stream.synchronize();
            CHECK(rel_l2_error(d_out_alloc.to_vector<std::uint16_t>(&stream), ref) <= 2e-3);

            // 2. Preallocated with explicit workspace (split-K).
            amiom::Tensor d_out_ws = amiom::create_device_tensor(sq, DataType::BF16, dev);
            const std::size_t ws_bytes = sparse_attn_workspace_bytes(c.b, 1u, c.k_idx, c.h);
            amiom::Tensor d_ws = amiom::create_device_tensor(Shape{ws_bytes > 0u ? ws_bytes : 64u}, DataType::U8, dev);
            amiom::ops::sparse_attn(
                d_q, d_kv, d_sink, d_idx, d_out_ws, KvEncoding::Bf16, kSparseAttnDefaultScale, &d_ws, &stream);
            stream.synchronize();
            CHECK(rel_l2_error(d_out_ws.to_vector<std::uint16_t>(&stream), ref) <= 2e-3);

            // 3. Preallocated with workspace == nullptr (single-pass zero-alloc).
            amiom::Tensor d_out_single = amiom::create_device_tensor(sq, DataType::BF16, dev);
            amiom::ops::sparse_attn(
                d_q, d_kv, d_sink, d_idx, d_out_single, KvEncoding::Bf16, kSparseAttnDefaultScale, nullptr, &stream);
            stream.synchronize();
            CHECK(rel_l2_error(d_out_single.to_vector<std::uint16_t>(&stream), ref) <= 2e-3);
        }
    }

    TEST_CASE("decode single-pool Fp8E8m0 (528B) and Fp4E4m3 (288B) match fp64 dequantized-KV reference") {
        amiom::Device dev(0);
        amiom::Stream& stream = dev.compute_stream();

        for (std::size_t h : {std::size_t{16}, std::size_t{64}}) {
            constexpr std::size_t kNKv = 512u;
            constexpr std::size_t kIdx = 384u;
            const auto h_q = make_random_bf16(h * kSparseAttnHeadDim, 500u + h);
            const auto h_kv_bf16 = make_random_bf16(kNKv * kSparseAttnHeadDim, 600u + h);
            const auto h_sink = make_random_sink(h, 700u + h);
            const auto h_idxs = make_random_topk_idxs(1u, 1u, kIdx, kNKv, 0.1, 800u + h);

            const auto h_fp8 = ref_pack_fp8_e8m0(h_kv_bf16, kNKv);
            const auto h_fp4 = ref_pack_fp4_e4m3(h_kv_bf16, kNKv);

            const auto ref_fp8 = ref_sparse_attn_f64(
                h_q,
                h_fp8.data(),
                kNKv,
                KvEncoding::Fp8E8m0,
                nullptr,
                0u,
                KvEncoding::Fp8E8m0,
                kNKv,
                h_sink,
                h_idxs,
                1u,
                1u,
                h,
                kIdx,
                kSparseAttnDefaultScale);
            const auto ref_fp4 = ref_sparse_attn_f64(
                h_q,
                h_fp4.data(),
                kNKv,
                KvEncoding::Fp4E4m3,
                nullptr,
                0u,
                KvEncoding::Fp4E4m3,
                kNKv,
                h_sink,
                h_idxs,
                1u,
                1u,
                h,
                kIdx,
                kSparseAttnDefaultScale);

            const Shape sq{1u, h, kSparseAttnHeadDim};
            const amiom::Tensor d_q =
                amiom::Tensor::from_vector(std::span<const std::uint16_t>{h_q}, sq, DataType::BF16, dev);
            const amiom::Tensor d_sink =
                amiom::Tensor::from_vector(std::span<const float>{h_sink}, Shape{h}, DataType::F32, dev);
            const amiom::Tensor d_idx =
                amiom::Tensor::from_vector(std::span<const std::int32_t>{h_idxs}, Shape{1u, kIdx}, DataType::I32, dev);

            // Fp8E8m0 (528 B/row) — split-K and single-pass.
            const amiom::Tensor d_fp8 = amiom::Tensor::from_vector(
                std::span<const std::uint8_t>{h_fp8}, Shape{kNKv, kKvFp8E8m0RowBytes}, DataType::U8, dev);
            const amiom::Tensor d_out_fp8 = amiom::ops::sparse_attn(
                d_q, d_fp8, d_sink, d_idx, KvEncoding::Fp8E8m0, kSparseAttnDefaultScale, &stream);
            stream.synchronize();
            CHECK(rel_l2_error(d_out_fp8.to_vector<std::uint16_t>(&stream), ref_fp8) <= 5e-3);

            amiom::Tensor d_out_fp8_sp = amiom::create_device_tensor(sq, DataType::BF16, dev);
            amiom::ops::sparse_attn(
                d_q,
                d_fp8,
                d_sink,
                d_idx,
                d_out_fp8_sp,
                KvEncoding::Fp8E8m0,
                kSparseAttnDefaultScale,
                nullptr,
                &stream);
            stream.synchronize();
            CHECK(rel_l2_error(d_out_fp8_sp.to_vector<std::uint16_t>(&stream), ref_fp8) <= 5e-3);

            // Fp4E4m3 (288 B/row) — split-K and single-pass.
            const amiom::Tensor d_fp4 = amiom::Tensor::from_vector(
                std::span<const std::uint8_t>{h_fp4}, Shape{kNKv, kKvFp4E4m3RowBytes}, DataType::U8, dev);
            const amiom::Tensor d_out_fp4 = amiom::ops::sparse_attn(
                d_q, d_fp4, d_sink, d_idx, KvEncoding::Fp4E4m3, kSparseAttnDefaultScale, &stream);
            stream.synchronize();
            CHECK(rel_l2_error(d_out_fp4.to_vector<std::uint16_t>(&stream), ref_fp4) <= 2e-2);

            amiom::Tensor d_out_fp4_sp = amiom::create_device_tensor(sq, DataType::BF16, dev);
            amiom::ops::sparse_attn(
                d_q,
                d_fp4,
                d_sink,
                d_idx,
                d_out_fp4_sp,
                KvEncoding::Fp4E4m3,
                kSparseAttnDefaultScale,
                nullptr,
                &stream);
            stream.synchronize();
            CHECK(rel_l2_error(d_out_fp4_sp.to_vector<std::uint16_t>(&stream), ref_fp4) <= 2e-2);
        }
    }

    TEST_CASE("decode all--1, K_idx==0, poisoned kv[0], and large attn_sink emit exact 0x0000 with zero NaNs") {
        amiom::Device dev(0);
        amiom::Stream& stream = dev.compute_stream();

        constexpr std::size_t kH = 16u;
        constexpr std::size_t kNKv = 16u;
        const auto h_q = make_random_bf16(kH * kSparseAttnHeadDim, 901u);
        std::vector<std::uint16_t> h_kv = make_random_bf16(kNKv * kSparseAttnHeadDim, 902u);
        // Poison kv[0] with quiet NaN and +Inf/-Inf so any erroneous read leaks immediately.
        for (std::size_t d = 0; d < kSparseAttnHeadDim; ++d) {
            h_kv[d] = (d % 3u == 0u) ? 0x7FC0u : ((d % 3u == 1u) ? 0x7F80u : 0xFF80u);
        }
        std::vector<float> h_sink(kH, 120.0f);  // Large sink (120 * LOG2E > 173) tests overflow-safe finalize.

        const amiom::Tensor d_q = amiom::Tensor::from_vector(
            std::span<const std::uint16_t>{h_q}, Shape{1u, kH, kSparseAttnHeadDim}, DataType::BF16, dev);
        const amiom::Tensor d_kv = amiom::Tensor::from_vector(
            std::span<const std::uint16_t>{h_kv}, Shape{kNKv, kSparseAttnHeadDim}, DataType::BF16, dev);
        const amiom::Tensor d_sink =
            amiom::Tensor::from_vector(std::span<const float>{h_sink}, Shape{kH}, DataType::F32, dev);

        // 1. All -1 (with K_idx = 256 so split-K runs too).
        const std::vector<std::int32_t> h_all_neg1(256u, -1);
        const amiom::Tensor d_idx_neg1 =
            amiom::Tensor::from_vector(std::span<const std::int32_t>{h_all_neg1}, Shape{1u, 256u}, DataType::I32, dev);
        const amiom::Tensor d_out_neg1 =
            amiom::ops::sparse_attn(d_q, d_kv, d_sink, d_idx_neg1, KvEncoding::Bf16, kSparseAttnDefaultScale, &stream);
        stream.synchronize();
        for (std::uint16_t v : d_out_neg1.to_vector<std::uint16_t>(&stream)) {
            REQUIRE(v == 0x0000u);
        }

        // 2. K_idx == 0.
        const amiom::Tensor d_idx_zero = amiom::create_device_tensor(Shape{1u, 0u}, DataType::I32, dev);
        amiom::Tensor d_out_zero = amiom::create_device_tensor(Shape{1u, kH, kSparseAttnHeadDim}, DataType::BF16, dev);
        // Pre-fill out with non-zero poison to verify kernel overwrites with exact 0x0000.
        const std::vector<std::uint16_t> out_poison(kH * kSparseAttnHeadDim, 0x7FC0u);
        amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{out_poison}), d_out_zero);
        amiom::ops::sparse_attn(
            d_q, d_kv, d_sink, d_idx_zero, d_out_zero, KvEncoding::Bf16, kSparseAttnDefaultScale, nullptr, &stream);
        stream.synchronize();
        for (std::uint16_t v : d_out_zero.to_vector<std::uint16_t>(&stream)) {
            REQUIRE(v == 0x0000u);
        }

        // 3. Valid slot (index 1, skipping poisoned kv[0]) + huge attn_sink = 120.0f -> finite ~0, zero NaNs.
        std::vector<std::int32_t> h_idx_huge(256u, -1);
        h_idx_huge[5] = 1;
        h_idx_huge[130] = 2;
        h_idx_huge[200] = 999;  // OOB must also be safely skipped without faulting.
        const amiom::Tensor d_idx_huge =
            amiom::Tensor::from_vector(std::span<const std::int32_t>{h_idx_huge}, Shape{1u, 256u}, DataType::I32, dev);
        const amiom::Tensor d_out_huge =
            amiom::ops::sparse_attn(d_q, d_kv, d_sink, d_idx_huge, KvEncoding::Bf16, kSparseAttnDefaultScale, &stream);
        stream.synchronize();
        const auto got_huge = d_out_huge.to_vector<std::uint16_t>(&stream);
        const auto ref_huge = ref_sparse_attn_f64(
            h_q,
            reinterpret_cast<const std::uint8_t*>(h_kv.data()),
            kNKv,
            KvEncoding::Bf16,
            nullptr,
            0u,
            KvEncoding::Bf16,
            kNKv,
            h_sink,
            h_idx_huge,
            1u,
            1u,
            kH,
            256u,
            kSparseAttnDefaultScale);
        CHECK(rel_l2_error(got_huge, ref_huge) <= 2e-3);
    }

    TEST_CASE("prefill single-pool BF16 matches fp64 reference across M={2,16,37}, H={7,16,64}, and partial K_idx") {
        amiom::Device dev(0);
        amiom::Stream& stream = dev.compute_stream();

        struct PrefillCase {
            std::size_t b;
            std::size_t m;
            std::size_t h;
            std::size_t n_kv;
            std::size_t k_idx;
            std::uint64_t seed;
        };
        const PrefillCase cases[] = {
            {1u, 2u, 16u, 128u, 73u, 1101u},
            {1u, 16u, 64u, 300u, 145u, 1202u},
            {2u, 37u, 7u, 200u, 91u, 1303u},
        };

        for (const PrefillCase& c : cases) {
            CAPTURE(c.b);
            CAPTURE(c.m);
            CAPTURE(c.h);
            CAPTURE(c.n_kv);
            CAPTURE(c.k_idx);
            const auto h_q = make_random_bf16(c.b * c.m * c.h * kSparseAttnHeadDim, c.seed);
            auto h_kv = make_random_bf16(c.b * c.n_kv * kSparseAttnHeadDim, c.seed + 1u);
            // Poison kv[0] in batch 0 with NaN/Inf and make sure row 0 has all -1 (never touches kv[0]).
            for (std::size_t d = 0; d < kSparseAttnHeadDim; ++d) {
                h_kv[d] = (d & 1u) ? 0x7FC0u : 0x7F80u;
            }
            const auto h_sink = make_random_sink(c.h, c.seed + 2u);
            auto h_idxs = make_random_topk_idxs(c.b, c.m, c.k_idx, c.n_kv, 0.15, c.seed + 3u);
            // Replace any slot 0 in batch 0 with 1 so poisoned kv[0] is never referenced by valid slots.
            for (std::size_t i = 0; i < c.m * c.k_idx; ++i) {
                if (h_idxs[i] == 0) {
                    h_idxs[i] = 1;
                }
            }
            // Force query row 0 (batch 0) to all -1, and query row 1 to only partial first 23 valid slots.
            for (std::size_t k = 0; k < c.k_idx; ++k) {
                h_idxs[k] = -1;
                if (c.m > 1u && k >= 23u) {
                    h_idxs[c.k_idx + k] = -1;
                }
            }

            const auto ref = ref_sparse_attn_f64(
                h_q,
                reinterpret_cast<const std::uint8_t*>(h_kv.data()),
                c.n_kv,
                KvEncoding::Bf16,
                nullptr,
                0u,
                KvEncoding::Bf16,
                c.n_kv,
                h_sink,
                h_idxs,
                c.b,
                c.m,
                c.h,
                c.k_idx,
                kSparseAttnDefaultScale);

            const Shape sq =
                (c.b == 1u) ? Shape{c.m, c.h, kSparseAttnHeadDim} : Shape{c.b, c.m, c.h, kSparseAttnHeadDim};
            const Shape skv = (c.b == 1u) ? Shape{c.n_kv, kSparseAttnHeadDim} : Shape{c.b, c.n_kv, kSparseAttnHeadDim};
            const Shape sidx = (c.b == 1u) ? Shape{c.m, c.k_idx} : Shape{c.b, c.m, c.k_idx};

            const amiom::Tensor d_q =
                amiom::Tensor::from_vector(std::span<const std::uint16_t>{h_q}, sq, DataType::BF16, dev);
            const amiom::Tensor d_kv =
                amiom::Tensor::from_vector(std::span<const std::uint16_t>{h_kv}, skv, DataType::BF16, dev);
            const amiom::Tensor d_sink =
                amiom::Tensor::from_vector(std::span<const float>{h_sink}, Shape{c.h}, DataType::F32, dev);
            const amiom::Tensor d_idx =
                amiom::Tensor::from_vector(std::span<const std::int32_t>{h_idxs}, sidx, DataType::I32, dev);

            const amiom::Tensor d_out =
                amiom::ops::sparse_attn(d_q, d_kv, d_sink, d_idx, KvEncoding::Bf16, kSparseAttnDefaultScale, &stream);
            stream.synchronize();
            const auto got = d_out.to_vector<std::uint16_t>(&stream);
            // Row 0 must be exact 0x0000.
            for (std::size_t i = 0; i < c.h * kSparseAttnHeadDim; ++i) {
                REQUIRE(got[i] == 0x0000u);
            }
            CHECK(rel_l2_error(got, ref) <= 2e-3);
        }
    }

    TEST_CASE("prefill single-pool Fp8E8m0 (528B) and Fp4E4m3 (288B) match fp64 reference across H=16 and H=64") {
        amiom::Device dev(0);
        amiom::Stream& stream = dev.compute_stream();

        for (std::size_t h : {std::size_t{16}, std::size_t{64}}) {
            constexpr std::size_t kM = 12u;
            constexpr std::size_t kNKv = 256u;
            constexpr std::size_t kIdx = 140u;
            const auto h_q = make_random_bf16(kM * h * kSparseAttnHeadDim, 1400u + h);
            const auto h_kv_bf16 = make_random_bf16(kNKv * kSparseAttnHeadDim, 1500u + h);
            const auto h_sink = make_random_sink(h, 1600u + h);
            const auto h_idxs = make_random_topk_idxs(1u, kM, kIdx, kNKv, 0.12, 1700u + h);

            const auto h_fp8 = ref_pack_fp8_e8m0(h_kv_bf16, kNKv);
            const auto h_fp4 = ref_pack_fp4_e4m3(h_kv_bf16, kNKv);

            const auto ref_fp8 = ref_sparse_attn_f64(
                h_q,
                h_fp8.data(),
                kNKv,
                KvEncoding::Fp8E8m0,
                nullptr,
                0u,
                KvEncoding::Fp8E8m0,
                kNKv,
                h_sink,
                h_idxs,
                1u,
                kM,
                h,
                kIdx,
                kSparseAttnDefaultScale);
            const auto ref_fp4 = ref_sparse_attn_f64(
                h_q,
                h_fp4.data(),
                kNKv,
                KvEncoding::Fp4E4m3,
                nullptr,
                0u,
                KvEncoding::Fp4E4m3,
                kNKv,
                h_sink,
                h_idxs,
                1u,
                kM,
                h,
                kIdx,
                kSparseAttnDefaultScale);

            const Shape sq{kM, h, kSparseAttnHeadDim};
            const amiom::Tensor d_q =
                amiom::Tensor::from_vector(std::span<const std::uint16_t>{h_q}, sq, DataType::BF16, dev);
            const amiom::Tensor d_sink =
                amiom::Tensor::from_vector(std::span<const float>{h_sink}, Shape{h}, DataType::F32, dev);
            const amiom::Tensor d_idx =
                amiom::Tensor::from_vector(std::span<const std::int32_t>{h_idxs}, Shape{kM, kIdx}, DataType::I32, dev);

            const amiom::Tensor d_fp8 = amiom::Tensor::from_vector(
                std::span<const std::uint8_t>{h_fp8}, Shape{kNKv, kKvFp8E8m0RowBytes}, DataType::U8, dev);
            const amiom::Tensor d_out_fp8 = amiom::ops::sparse_attn(
                d_q, d_fp8, d_sink, d_idx, KvEncoding::Fp8E8m0, kSparseAttnDefaultScale, &stream);
            stream.synchronize();
            CHECK(rel_l2_error(d_out_fp8.to_vector<std::uint16_t>(&stream), ref_fp8) <= 5e-3);

            const amiom::Tensor d_fp4 = amiom::Tensor::from_vector(
                std::span<const std::uint8_t>{h_fp4}, Shape{kNKv, kKvFp4E4m3RowBytes}, DataType::U8, dev);
            const amiom::Tensor d_out_fp4 = amiom::ops::sparse_attn(
                d_q, d_fp4, d_sink, d_idx, KvEncoding::Fp4E4m3, kSparseAttnDefaultScale, &stream);
            stream.synchronize();
            CHECK(rel_l2_error(d_out_fp4.to_vector<std::uint16_t>(&stream), ref_fp4) <= 2e-2);
        }
    }

    TEST_CASE("prefill edge cases: K_idx==0, all--1 rows, poisoned kv[0], OOB slots, and large attn_sink") {
        amiom::Device dev(0);
        amiom::Stream& stream = dev.compute_stream();

        constexpr std::size_t kM = 4u;
        constexpr std::size_t kH = 16u;
        constexpr std::size_t kNKv = 16u;
        const auto h_q = make_random_bf16(kM * kH * kSparseAttnHeadDim, 1801u);
        auto h_kv = make_random_bf16(kNKv * kSparseAttnHeadDim, 1802u);
        for (std::size_t d = 0; d < kSparseAttnHeadDim; ++d) {
            h_kv[d] = 0x7FC0u;  // NaN poison on kv[0]
        }
        std::vector<float> h_sink(kH, 120.0f);

        const amiom::Tensor d_q = amiom::Tensor::from_vector(
            std::span<const std::uint16_t>{h_q}, Shape{kM, kH, kSparseAttnHeadDim}, DataType::BF16, dev);
        const amiom::Tensor d_kv = amiom::Tensor::from_vector(
            std::span<const std::uint16_t>{h_kv}, Shape{kNKv, kSparseAttnHeadDim}, DataType::BF16, dev);
        const amiom::Tensor d_sink =
            amiom::Tensor::from_vector(std::span<const float>{h_sink}, Shape{kH}, DataType::F32, dev);

        // K_idx == 0 overwrites poisoned output with exact 0x0000.
        const amiom::Tensor d_idx_zero = amiom::create_device_tensor(Shape{kM, 0u}, DataType::I32, dev);
        amiom::Tensor d_out_zero = amiom::create_device_tensor(Shape{kM, kH, kSparseAttnHeadDim}, DataType::BF16, dev);
        const std::vector<std::uint16_t> poison(kM * kH * kSparseAttnHeadDim, 0x7FC0u);
        amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{poison}), d_out_zero);
        amiom::ops::sparse_attn(
            d_q, d_kv, d_sink, d_idx_zero, d_out_zero, KvEncoding::Bf16, kSparseAttnDefaultScale, nullptr, &stream);
        stream.synchronize();
        for (std::uint16_t v : d_out_zero.to_vector<std::uint16_t>(&stream)) {
            REQUIRE(v == 0x0000u);
        }

        // Row 0 all -1, row 1 OOB only, rows 2-3 valid slots > 0 + huge attn_sink.
        std::vector<std::int32_t> h_idxs(kM * 32u, -1);
        h_idxs[1u * 32u + 3u] = 999;
        h_idxs[2u * 32u + 0u] = 1;
        h_idxs[2u * 32u + 17u] = 5;
        h_idxs[3u * 32u + 4u] = 2;
        const amiom::Tensor d_idx =
            amiom::Tensor::from_vector(std::span<const std::int32_t>{h_idxs}, Shape{kM, 32u}, DataType::I32, dev);
        const amiom::Tensor d_out =
            amiom::ops::sparse_attn(d_q, d_kv, d_sink, d_idx, KvEncoding::Bf16, kSparseAttnDefaultScale, &stream);
        stream.synchronize();
        const auto got = d_out.to_vector<std::uint16_t>(&stream);
        for (std::size_t i = 0; i < 2u * kH * kSparseAttnHeadDim; ++i) {
            REQUIRE(got[i] == 0x0000u);
        }
        const auto ref = ref_sparse_attn_f64(
            h_q,
            reinterpret_cast<const std::uint8_t*>(h_kv.data()),
            kNKv,
            KvEncoding::Bf16,
            nullptr,
            0u,
            KvEncoding::Bf16,
            kNKv,
            h_sink,
            h_idxs,
            1u,
            kM,
            kH,
            32u,
            kSparseAttnDefaultScale);
        CHECK(rel_l2_error(got, ref) <= 2e-3);
    }

    TEST_CASE("prefill single-head -inf score overflow does not corrupt sibling heads in the 16-head wave") {
        amiom::Device dev(0);
        amiom::Stream& stream = dev.compute_stream();

        constexpr std::size_t kM = 4u;
        constexpr std::size_t kH = 16u;
        constexpr std::size_t kNKv = 64u;
        constexpr std::size_t kIdx = 48u;

        auto h_q = make_random_bf16(kM * kH * kSparseAttnHeadDim, 1901u);
        auto h_kv = make_random_bf16(kNKv * kSparseAttnHeadDim, 1902u);
        const auto h_sink = make_random_sink(kH, 1903u);
        const auto h_idxs = make_random_topk_idxs(1u, kM, kIdx, kNKv, 0.1, 1904u);

        // Make kv[row, 0..15] = +1.0f (0x3F80). In the overflow input, set q[m, 0, 0..15] = -max_bf16 (0xFF7F) and
        // q[m, 0, 16..511] = 0.0f so head 0's dot * scale_log2 overflows F32 to -inf on every valid key, while
        // heads 1..15 stay finite. Compare both against ref_sparse_attn_f64 and bit-exact against a clean control
        // run where head 0 is finite.
        for (std::size_t r = 0; r < kNKv; ++r) {
            for (std::size_t d = 0; d < 16u; ++d) {
                h_kv[r * kSparseAttnHeadDim + d] = 0x3F80u;
            }
        }
        const auto h_q_clean = h_q;
        for (std::size_t m = 0; m < kM; ++m) {
            std::uint16_t* q_h0 = h_q.data() + (m * kH + 0u) * kSparseAttnHeadDim;
            for (std::size_t d = 0; d < 16u; ++d) {
                q_h0[d] = 0xFF7Fu;
            }
            for (std::size_t d = 16u; d < kSparseAttnHeadDim; ++d) {
                q_h0[d] = 0x0000u;
            }
        }

        const auto ref = ref_sparse_attn_f64(
            h_q,
            reinterpret_cast<const std::uint8_t*>(h_kv.data()),
            kNKv,
            KvEncoding::Bf16,
            nullptr,
            0u,
            KvEncoding::Bf16,
            kNKv,
            h_sink,
            h_idxs,
            1u,
            kM,
            kH,
            kIdx,
            kSparseAttnDefaultScale);

        const amiom::Tensor d_q = amiom::Tensor::from_vector(
            std::span<const std::uint16_t>{h_q}, Shape{kM, kH, kSparseAttnHeadDim}, DataType::BF16, dev);
        const amiom::Tensor d_q_clean = amiom::Tensor::from_vector(
            std::span<const std::uint16_t>{h_q_clean}, Shape{kM, kH, kSparseAttnHeadDim}, DataType::BF16, dev);
        const amiom::Tensor d_kv = amiom::Tensor::from_vector(
            std::span<const std::uint16_t>{h_kv}, Shape{kNKv, kSparseAttnHeadDim}, DataType::BF16, dev);
        const amiom::Tensor d_sink =
            amiom::Tensor::from_vector(std::span<const float>{h_sink}, Shape{kH}, DataType::F32, dev);
        const amiom::Tensor d_idx =
            amiom::Tensor::from_vector(std::span<const std::int32_t>{h_idxs}, Shape{kM, kIdx}, DataType::I32, dev);

        const amiom::Tensor d_out =
            amiom::ops::sparse_attn(d_q, d_kv, d_sink, d_idx, KvEncoding::Bf16, kSparseAttnDefaultScale, &stream);
        const amiom::Tensor d_out_clean =
            amiom::ops::sparse_attn(d_q_clean, d_kv, d_sink, d_idx, KvEncoding::Bf16, kSparseAttnDefaultScale, &stream);
        stream.synchronize();
        const auto got = d_out.to_vector<std::uint16_t>(&stream);
        const auto got_clean = d_out_clean.to_vector<std::uint16_t>(&stream);

        for (std::size_t m = 0; m < kM; ++m) {
            CAPTURE(m);
            // Head 0 overflowed all scores to -inf -> exact 0x0000.
            const std::size_t h0_off = (m * kH + 0u) * kSparseAttnHeadDim;
            for (std::size_t d = 0; d < kSparseAttnHeadDim; ++d) {
                REQUIRE(got[h0_off + d] == 0x0000u);
            }
            // Heads 1..15 must be bit-exact identical to the non-overflow control run and match fp64 reference.
            const std::size_t sib_off = (m * kH + 1u) * kSparseAttnHeadDim;
            const std::size_t sib_elems = (kH - 1u) * kSparseAttnHeadDim;
            for (std::size_t i = 0; i < sib_elems; ++i) {
                REQUIRE(got[sib_off + i] == got_clean[sib_off + i]);
            }
            CHECK(
                rel_l2_error(
                    std::span<const std::uint16_t>{got.data() + sib_off, sib_elems},
                    std::span<const std::uint16_t>{ref.data() + sib_off, sib_elems}) <= 2e-3);
        }
    }

    TEST_CASE(
        "dual-pool sparse_attn_dual (Fp8+Fp4 and BF16+BF16 parity) matches references across decode and prefill") {
        amiom::Device dev(0);
        amiom::Stream& stream = dev.compute_stream();

        for (std::size_t h : {std::size_t{16}, std::size_t{64}}) {
            for (std::size_t m : {std::size_t{1}, std::size_t{8}}) {
                CAPTURE(h);
                CAPTURE(m);
                constexpr std::size_t kNSwa = 160u;
                constexpr std::size_t kWindowOffset = 128u;  // strictly < kNSwa to test SWA tail isolation
                constexpr std::size_t kNGlobal = 256u;
                constexpr std::size_t kTotalKv = kWindowOffset + kNGlobal;
                constexpr std::size_t kIdx = 256u;

                const auto h_q = make_random_bf16(m * h * kSparseAttnHeadDim, 2100u + h * 10u + m);
                auto h_swa_bf16 = make_random_bf16(kNSwa * kSparseAttnHeadDim, 2200u + h * 10u + m);
                // Poison swa rows [window_offset .. kNSwa) with NaN to ensure routing uses global_kv, not swa tail.
                for (std::size_t r = kWindowOffset; r < kNSwa; ++r) {
                    for (std::size_t d = 0; d < kSparseAttnHeadDim; ++d) {
                        h_swa_bf16[r * kSparseAttnHeadDim + d] = 0x7FC0u;
                    }
                }
                const auto h_glob_bf16 = make_random_bf16(kNGlobal * kSparseAttnHeadDim, 2300u + h * 10u + m);
                const auto h_sink = make_random_sink(h, 2400u + h * 10u + m);
                auto h_idxs = make_random_topk_idxs(1u, m, kIdx, kTotalKv, 0.1, 2500u + h * 10u + m);
                // Ensure both pools are exercised and add an OOB slot >= kTotalKv.
                h_idxs[0] = 0;
                h_idxs[1] = static_cast<std::int32_t>(kWindowOffset - 1u);
                h_idxs[2] = static_cast<std::int32_t>(kWindowOffset);
                h_idxs[3] = static_cast<std::int32_t>(kTotalKv - 1u);
                h_idxs[4] = static_cast<std::int32_t>(kTotalKv);  // OOB -> safely masked

                const auto h_swa_fp8 = ref_pack_fp8_e8m0(h_swa_bf16, kNSwa);
                const auto h_glob_fp4 = ref_pack_fp4_e4m3(h_glob_bf16, kNGlobal);

                const auto ref_mixed = ref_sparse_attn_f64(
                    h_q,
                    h_swa_fp8.data(),
                    kNSwa,
                    KvEncoding::Fp8E8m0,
                    h_glob_fp4.data(),
                    kNGlobal,
                    KvEncoding::Fp4E4m3,
                    kWindowOffset,
                    h_sink,
                    h_idxs,
                    1u,
                    m,
                    h,
                    kIdx,
                    kSparseAttnDefaultScale);

                const Shape sq{m, h, kSparseAttnHeadDim};
                const amiom::Tensor d_q =
                    amiom::Tensor::from_vector(std::span<const std::uint16_t>{h_q}, sq, DataType::BF16, dev);
                const amiom::Tensor d_sink =
                    amiom::Tensor::from_vector(std::span<const float>{h_sink}, Shape{h}, DataType::F32, dev);
                const amiom::Tensor d_idx = amiom::Tensor::from_vector(
                    std::span<const std::int32_t>{h_idxs}, Shape{m, kIdx}, DataType::I32, dev);

                // 1. Mixed Fp8E8m0 SWA + Fp4E4m3 Global (allocating split-K/prefill & workspace==nullptr single-pass).
                const amiom::Tensor d_swa_fp8 = amiom::Tensor::from_vector(
                    std::span<const std::uint8_t>{h_swa_fp8}, Shape{kNSwa, kKvFp8E8m0RowBytes}, DataType::U8, dev);
                const amiom::Tensor d_glob_fp4 = amiom::Tensor::from_vector(
                    std::span<const std::uint8_t>{h_glob_fp4}, Shape{kNGlobal, kKvFp4E4m3RowBytes}, DataType::U8, dev);

                const amiom::Tensor d_out_mixed = amiom::ops::sparse_attn_dual(
                    d_q,
                    d_swa_fp8,
                    d_glob_fp4,
                    d_sink,
                    d_idx,
                    kWindowOffset,
                    KvEncoding::Fp8E8m0,
                    KvEncoding::Fp4E4m3,
                    kSparseAttnDefaultScale,
                    &stream);
                stream.synchronize();
                CHECK(rel_l2_error(d_out_mixed.to_vector<std::uint16_t>(&stream), ref_mixed) <= 2e-2);

                amiom::Tensor d_out_mixed_sp = amiom::create_device_tensor(sq, DataType::BF16, dev);
                amiom::ops::sparse_attn_dual(
                    d_q,
                    d_swa_fp8,
                    d_glob_fp4,
                    d_sink,
                    d_idx,
                    kWindowOffset,
                    d_out_mixed_sp,
                    KvEncoding::Fp8E8m0,
                    KvEncoding::Fp4E4m3,
                    kSparseAttnDefaultScale,
                    nullptr,
                    &stream);
                stream.synchronize();
                CHECK(rel_l2_error(d_out_mixed_sp.to_vector<std::uint16_t>(&stream), ref_mixed) <= 2e-2);

                // 2. BF16 + BF16 dual-pool parity against concatenated single-pool sparse_attn.
                std::vector<std::uint16_t> h_concat(kTotalKv * kSparseAttnHeadDim);
                std::copy_n(h_swa_bf16.data(), kWindowOffset * kSparseAttnHeadDim, h_concat.data());
                std::copy_n(
                    h_glob_bf16.data(),
                    kNGlobal * kSparseAttnHeadDim,
                    h_concat.data() + kWindowOffset * kSparseAttnHeadDim);

                const amiom::Tensor d_swa_bf16 = amiom::Tensor::from_vector(
                    std::span<const std::uint16_t>{h_swa_bf16}, Shape{kNSwa, kSparseAttnHeadDim}, DataType::BF16, dev);
                const amiom::Tensor d_glob_bf16 = amiom::Tensor::from_vector(
                    std::span<const std::uint16_t>{h_glob_bf16},
                    Shape{kNGlobal, kSparseAttnHeadDim},
                    DataType::BF16,
                    dev);
                const amiom::Tensor d_concat = amiom::Tensor::from_vector(
                    std::span<const std::uint16_t>{h_concat}, Shape{kTotalKv, kSparseAttnHeadDim}, DataType::BF16, dev);

                const amiom::Tensor d_out_dual_bf16 = amiom::ops::sparse_attn_dual(
                    d_q,
                    d_swa_bf16,
                    d_glob_bf16,
                    d_sink,
                    d_idx,
                    kWindowOffset,
                    KvEncoding::Bf16,
                    KvEncoding::Bf16,
                    kSparseAttnDefaultScale,
                    &stream);
                const amiom::Tensor d_out_single_bf16 = amiom::ops::sparse_attn(
                    d_q, d_concat, d_sink, d_idx, KvEncoding::Bf16, kSparseAttnDefaultScale, &stream);
                stream.synchronize();
                CHECK(
                    rel_l2_error(
                        d_out_dual_bf16.to_vector<std::uint16_t>(&stream),
                        d_out_single_bf16.to_vector<std::uint16_t>(&stream)) <= 2e-3);
            }
        }
    }

    TEST_CASE("dual-pool runtime encoding pairs and default stream==nullptr match fp64 reference") {
        amiom::Device dev(0);
        amiom::Stream& stream = dev.compute_stream();

        constexpr std::size_t kH = 16u;
        constexpr std::size_t kNSwa = 48u;
        constexpr std::size_t kWindowOffset = 32u;
        constexpr std::size_t kNGlobal = 64u;
        constexpr std::size_t kTotalKv = kWindowOffset + kNGlobal;
        constexpr std::size_t kIdx = 160u;

        // Exercise both non-specialized pairs (Bf16+Fp4E4m3 and Fp8E8m0+Bf16) so all 3 RuntimeDualPoolSource kernels
        // (decode split-K, decode single-pass, prefill WMMA) and all 3 stage_kv_row_runtime branches run on device.
        struct RuntimePair {
            KvEncoding swa_enc;
            KvEncoding glob_enc;
            double tol;
        };
        const RuntimePair pairs[] = {
            {KvEncoding::Bf16, KvEncoding::Fp4E4m3, 2e-2},
            {KvEncoding::Fp8E8m0, KvEncoding::Bf16, 5e-3},
        };

        for (std::size_t m : {std::size_t{1}, std::size_t{4}}) {
            const auto h_q = make_random_bf16(m * kH * kSparseAttnHeadDim, 2600u + m);
            const auto h_swa_bf16 = make_random_bf16(kNSwa * kSparseAttnHeadDim, 2700u + m);
            const auto h_glob_bf16 = make_random_bf16(kNGlobal * kSparseAttnHeadDim, 2800u + m);
            const auto h_swa_fp8 = ref_pack_fp8_e8m0(h_swa_bf16, kNSwa);
            const auto h_glob_fp4 = ref_pack_fp4_e4m3(h_glob_bf16, kNGlobal);
            const auto h_sink = make_random_sink(kH, 2900u + m);
            auto h_idxs = make_random_topk_idxs(1u, m, kIdx, kTotalKv, 0.1, 3000u + m);
            h_idxs[0] = 0;
            h_idxs[1] = static_cast<std::int32_t>(kWindowOffset - 1u);
            h_idxs[2] = static_cast<std::int32_t>(kWindowOffset);
            h_idxs[3] = static_cast<std::int32_t>(kTotalKv - 1u);
            h_idxs[4] = static_cast<std::int32_t>(kTotalKv);  // OOB -> safely masked

            const Shape sq{m, kH, kSparseAttnHeadDim};
            const amiom::Tensor d_q =
                amiom::Tensor::from_vector(std::span<const std::uint16_t>{h_q}, sq, DataType::BF16, dev);
            const amiom::Tensor d_swa_bf16 = amiom::Tensor::from_vector(
                std::span<const std::uint16_t>{h_swa_bf16}, Shape{kNSwa, kSparseAttnHeadDim}, DataType::BF16, dev);
            const amiom::Tensor d_glob_bf16 = amiom::Tensor::from_vector(
                std::span<const std::uint16_t>{h_glob_bf16}, Shape{kNGlobal, kSparseAttnHeadDim}, DataType::BF16, dev);
            const amiom::Tensor d_swa_fp8 = amiom::Tensor::from_vector(
                std::span<const std::uint8_t>{h_swa_fp8}, Shape{kNSwa, kKvFp8E8m0RowBytes}, DataType::U8, dev);
            const amiom::Tensor d_glob_fp4 = amiom::Tensor::from_vector(
                std::span<const std::uint8_t>{h_glob_fp4}, Shape{kNGlobal, kKvFp4E4m3RowBytes}, DataType::U8, dev);
            const amiom::Tensor d_sink =
                amiom::Tensor::from_vector(std::span<const float>{h_sink}, Shape{kH}, DataType::F32, dev);
            const amiom::Tensor d_idx =
                amiom::Tensor::from_vector(std::span<const std::int32_t>{h_idxs}, Shape{m, kIdx}, DataType::I32, dev);
            const std::size_t ws_bytes = sparse_attn_workspace_bytes(1u, m, kIdx, kH);
            amiom::Tensor d_ws = amiom::create_device_tensor(Shape{ws_bytes > 0u ? ws_bytes : 64u}, DataType::U8, dev);

            for (const RuntimePair& rp : pairs) {
                CAPTURE(m);
                CAPTURE(static_cast<int>(rp.swa_enc));
                CAPTURE(static_cast<int>(rp.glob_enc));

                const std::uint8_t* swa_ref = (rp.swa_enc == KvEncoding::Bf16)
                                                  ? reinterpret_cast<const std::uint8_t*>(h_swa_bf16.data())
                                                  : h_swa_fp8.data();
                const std::uint8_t* glob_ref = (rp.glob_enc == KvEncoding::Bf16)
                                                   ? reinterpret_cast<const std::uint8_t*>(h_glob_bf16.data())
                                                   : h_glob_fp4.data();
                const amiom::Tensor& d_swa = (rp.swa_enc == KvEncoding::Bf16) ? d_swa_bf16 : d_swa_fp8;
                const amiom::Tensor& d_glob = (rp.glob_enc == KvEncoding::Bf16) ? d_glob_bf16 : d_glob_fp4;

                const auto ref = ref_sparse_attn_f64(
                    h_q,
                    swa_ref,
                    kNSwa,
                    rp.swa_enc,
                    glob_ref,
                    kNGlobal,
                    rp.glob_enc,
                    kWindowOffset,
                    h_sink,
                    h_idxs,
                    1u,
                    m,
                    kH,
                    kIdx,
                    kSparseAttnDefaultScale);

                // 1. Allocating overload with omitted stream (defaults to device.compute_stream()).
                const amiom::Tensor d_out_alloc = amiom::ops::sparse_attn_dual(
                    d_q, d_swa, d_glob, d_sink, d_idx, kWindowOffset, rp.swa_enc, rp.glob_enc, kSparseAttnDefaultScale);
                stream.synchronize();
                CHECK(rel_l2_error(d_out_alloc.to_vector<std::uint16_t>(&stream), ref) <= rp.tol);

                // 2. Preallocated with explicit workspace and omitted stream (split-K decode / prefill).
                amiom::Tensor d_out_ws = amiom::create_device_tensor(sq, DataType::BF16, dev);
                amiom::ops::sparse_attn_dual(
                    d_q,
                    d_swa,
                    d_glob,
                    d_sink,
                    d_idx,
                    kWindowOffset,
                    d_out_ws,
                    rp.swa_enc,
                    rp.glob_enc,
                    kSparseAttnDefaultScale,
                    &d_ws);
                stream.synchronize();
                CHECK(rel_l2_error(d_out_ws.to_vector<std::uint16_t>(&stream), ref) <= rp.tol);

                // 3. Preallocated with workspace == nullptr and omitted stream (single-pass decode / prefill).
                amiom::Tensor d_out_sp = amiom::create_device_tensor(sq, DataType::BF16, dev);
                amiom::ops::sparse_attn_dual(
                    d_q,
                    d_swa,
                    d_glob,
                    d_sink,
                    d_idx,
                    kWindowOffset,
                    d_out_sp,
                    rp.swa_enc,
                    rp.glob_enc,
                    kSparseAttnDefaultScale);
                stream.synchronize();
                CHECK(rel_l2_error(d_out_sp.to_vector<std::uint16_t>(&stream), ref) <= rp.tol);
            }

            // Also cover single-pool allocating and preallocated overloads with default stream == nullptr.
            const auto h_idxs_single = make_random_topk_idxs(1u, m, kIdx, kNSwa, 0.1, 3050u + m);
            const amiom::Tensor d_idx_single = amiom::Tensor::from_vector(
                std::span<const std::int32_t>{h_idxs_single}, Shape{m, kIdx}, DataType::I32, dev);
            const auto ref_single = ref_sparse_attn_f64(
                h_q,
                reinterpret_cast<const std::uint8_t*>(h_swa_bf16.data()),
                kNSwa,
                KvEncoding::Bf16,
                nullptr,
                0u,
                KvEncoding::Bf16,
                kNSwa,
                h_sink,
                h_idxs_single,
                1u,
                m,
                kH,
                kIdx,
                kSparseAttnDefaultScale);
            const amiom::Tensor d_out_single_alloc = amiom::ops::sparse_attn(d_q, d_swa_bf16, d_sink, d_idx_single);
            amiom::Tensor d_out_single_pre = amiom::create_device_tensor(sq, DataType::BF16, dev);
            amiom::ops::sparse_attn(d_q, d_swa_bf16, d_sink, d_idx_single, d_out_single_pre);
            stream.synchronize();
            CHECK(rel_l2_error(d_out_single_alloc.to_vector<std::uint16_t>(&stream), ref_single) <= 2e-3);
            CHECK(rel_l2_error(d_out_single_pre.to_vector<std::uint16_t>(&stream), ref_single) <= 2e-3);
        }
    }

    TEST_CASE("non-zero-offset and non-16B-aligned Tensor::view() operands work for single-pool and dual-pool") {
        amiom::Device dev(0);
        amiom::Stream& stream = dev.compute_stream();

        constexpr std::size_t kH = 16u;
        constexpr std::size_t kNSwa = 64u;
        constexpr std::size_t kNGlobal = 96u;
        constexpr std::size_t kIdx = 160u;

        for (std::size_t m : {std::size_t{1}, std::size_t{4}}) {
            const auto h_q = make_random_bf16(m * kH * kSparseAttnHeadDim, 3100u + m);
            const auto h_swa_bf16 = make_random_bf16(kNSwa * kSparseAttnHeadDim, 3200u + m);
            const auto h_glob_bf16 = make_random_bf16(kNGlobal * kSparseAttnHeadDim, 3300u + m);
            const auto h_swa_fp8 = ref_pack_fp8_e8m0(h_swa_bf16, kNSwa);
            const auto h_glob_fp4 = ref_pack_fp4_e4m3(h_glob_bf16, kNGlobal);
            const auto h_sink = make_random_sink(kH, 3400u + m);
            const auto h_idxs = make_random_topk_idxs(1u, m, kIdx, kNSwa + kNGlobal, 0.1, 3500u + m);

            // Create oversized backing tensors and slice non-16B-aligned views (+2 B BF16, +3/+5 B U8, +4 B
            // F32/I32/ws).
            amiom::Tensor q_back =
                amiom::create_device_tensor(Shape{m * kH * kSparseAttnHeadDim + 16u}, DataType::BF16, dev);
            amiom::Tensor swa_back =
                amiom::create_device_tensor(Shape{kNSwa * kKvFp8E8m0RowBytes + 32u}, DataType::U8, dev);
            amiom::Tensor glob_back =
                amiom::create_device_tensor(Shape{kNGlobal * kKvFp4E4m3RowBytes + 32u}, DataType::U8, dev);
            amiom::Tensor bf16_kv_back =
                amiom::create_device_tensor(Shape{kNSwa * kSparseAttnHeadDim + 16u}, DataType::BF16, dev);
            amiom::Tensor sink_back = amiom::create_device_tensor(Shape{kH + 8u}, DataType::F32, dev);
            amiom::Tensor idx_back = amiom::create_device_tensor(Shape{m * kIdx + 8u}, DataType::I32, dev);
            amiom::Tensor out_back =
                amiom::create_device_tensor(Shape{m * kH * kSparseAttnHeadDim + 16u}, DataType::BF16, dev);
            const std::size_t req_ws = sparse_attn_workspace_bytes(1u, m, kIdx, kH);
            amiom::Tensor ws_back = amiom::create_device_tensor(Shape{req_ws + 64u}, DataType::U8, dev);

            amiom::Tensor q_v = q_back.view(2u, Shape{m, kH, kSparseAttnHeadDim}, DataType::BF16);
            amiom::Tensor swa_v = swa_back.view(3u, Shape{kNSwa, kKvFp8E8m0RowBytes}, DataType::U8);
            amiom::Tensor glob_v = glob_back.view(5u, Shape{kNGlobal, kKvFp4E4m3RowBytes}, DataType::U8);
            amiom::Tensor bf16_kv_v = bf16_kv_back.view(6u, Shape{kNSwa, kSparseAttnHeadDim}, DataType::BF16);
            amiom::Tensor sink_v = sink_back.view(4u, Shape{kH}, DataType::F32);
            amiom::Tensor idx_v = idx_back.view(4u, Shape{m, kIdx}, DataType::I32);
            amiom::Tensor out_v = out_back.view(6u, Shape{m, kH, kSparseAttnHeadDim}, DataType::BF16);
            amiom::Tensor ws_v = ws_back.view(4u, Shape{req_ws > 0u ? req_ws : 16u}, DataType::U8);

            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{h_q}), q_v);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint8_t>{h_swa_fp8}), swa_v);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint8_t>{h_glob_fp4}), glob_v);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{h_swa_bf16}), bf16_kv_v);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{h_sink}), sink_v);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::int32_t>{h_idxs}), idx_v);

            // Dual-pool on unaligned views + 4B-aligned workspace.
            const auto ref_dual = ref_sparse_attn_f64(
                h_q,
                h_swa_fp8.data(),
                kNSwa,
                KvEncoding::Fp8E8m0,
                h_glob_fp4.data(),
                kNGlobal,
                KvEncoding::Fp4E4m3,
                kNSwa,
                h_sink,
                h_idxs,
                1u,
                m,
                kH,
                kIdx,
                kSparseAttnDefaultScale);
            amiom::ops::sparse_attn_dual(
                q_v,
                swa_v,
                glob_v,
                sink_v,
                idx_v,
                kNSwa,
                out_v,
                KvEncoding::Fp8E8m0,
                KvEncoding::Fp4E4m3,
                kSparseAttnDefaultScale,
                &ws_v,
                &stream);
            stream.synchronize();
            CHECK(rel_l2_error(out_v.to_vector<std::uint16_t>(&stream), ref_dual) <= 2e-2);

            // Single-pool BF16 on unaligned views.
            const auto h_idxs_single = make_random_topk_idxs(1u, m, kIdx, kNSwa, 0.1, 3600u + m);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::int32_t>{h_idxs_single}), idx_v);
            const auto ref_single = ref_sparse_attn_f64(
                h_q,
                reinterpret_cast<const std::uint8_t*>(h_swa_bf16.data()),
                kNSwa,
                KvEncoding::Bf16,
                nullptr,
                0u,
                KvEncoding::Bf16,
                kNSwa,
                h_sink,
                h_idxs_single,
                1u,
                m,
                kH,
                kIdx,
                kSparseAttnDefaultScale);
            amiom::ops::sparse_attn(
                q_v, bf16_kv_v, sink_v, idx_v, out_v, KvEncoding::Bf16, kSparseAttnDefaultScale, &ws_v, &stream);
            stream.synchronize();
            CHECK(rel_l2_error(out_v.to_vector<std::uint16_t>(&stream), ref_single) <= 2e-3);
        }
    }

    TEST_CASE("zero-alloc Graph capture, repeated replay, and poisoned pad-row isolation (single and dual)") {
        amiom::Device dev(0);
        amiom::Stream& stream = dev.compute_stream();

        constexpr std::size_t kH = 16u;
        constexpr std::size_t kNSwa = 64u;
        constexpr std::size_t kNGlobal = 96u;
        constexpr std::size_t kIdx = 256u;
        constexpr std::uint16_t kOutSentinel = 0xBEEFu;

        struct GraphScenario {
            bool is_dual;
            bool use_workspace;
            std::size_t active_m;
            std::size_t pad_m;
        };
        const GraphScenario scenarios[] = {
            {false, true, 1u, 2u},
            {false, false, 1u, 2u},
            {false, false, 4u, 2u},
            {true, true, 1u, 2u},
            {true, false, 1u, 2u},
            {true, false, 4u, 2u},
        };

        for (const GraphScenario& sc : scenarios) {
            CAPTURE(sc.is_dual);
            CAPTURE(sc.use_workspace);
            CAPTURE(sc.active_m);

            const std::size_t total_m = sc.active_m + sc.pad_m;
            amiom::Tensor q_full =
                amiom::create_device_tensor(Shape{total_m, kH, kSparseAttnHeadDim}, DataType::BF16, dev);
            amiom::Tensor out_full =
                amiom::create_device_tensor(Shape{total_m, kH, kSparseAttnHeadDim}, DataType::BF16, dev);
            amiom::Tensor idx_full = amiom::create_device_tensor(Shape{total_m, kIdx}, DataType::I32, dev);
            amiom::Tensor sink = amiom::create_device_tensor(Shape{kH}, DataType::F32, dev);
            amiom::Tensor swa_kv = amiom::create_device_tensor(
                sc.is_dual ? Shape{kNSwa, kKvFp8E8m0RowBytes} : Shape{kNSwa, kSparseAttnHeadDim},
                sc.is_dual ? DataType::U8 : DataType::BF16,
                dev);
            amiom::Tensor glob_kv = amiom::create_device_tensor(Shape{kNGlobal, kKvFp4E4m3RowBytes}, DataType::U8, dev);

            const std::size_t ws_bytes = sparse_attn_workspace_bytes(1u, sc.active_m, kIdx, kH);
            amiom::Tensor ws = amiom::create_device_tensor(Shape{ws_bytes > 0u ? ws_bytes : 64u}, DataType::U8, dev);

            amiom::Tensor q_act = q_full.view(0u, Shape{sc.active_m, kH, kSparseAttnHeadDim}, DataType::BF16);
            amiom::Tensor out_act = out_full.view(0u, Shape{sc.active_m, kH, kSparseAttnHeadDim}, DataType::BF16);
            amiom::Tensor idx_act = idx_full.view(0u, Shape{sc.active_m, kIdx}, DataType::I32);

            const std::vector<std::uint16_t> out_init(total_m * kH * kSparseAttnHeadDim, kOutSentinel);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{out_init}), out_full);
            stream.synchronize();

            const std::size_t alloc_baseline = dev.allocated_bytes();
            amiom::Graph graph(dev);
            graph.begin_capture(stream);
            if (sc.is_dual) {
                amiom::ops::sparse_attn_dual(
                    q_act,
                    swa_kv,
                    glob_kv,
                    sink,
                    idx_act,
                    kNSwa,
                    out_act,
                    KvEncoding::Fp8E8m0,
                    KvEncoding::Fp4E4m3,
                    kSparseAttnDefaultScale,
                    sc.use_workspace ? &ws : nullptr,
                    &stream);
            } else {
                amiom::ops::sparse_attn(
                    q_act,
                    swa_kv,
                    sink,
                    idx_act,
                    out_act,
                    KvEncoding::Bf16,
                    kSparseAttnDefaultScale,
                    sc.use_workspace ? &ws : nullptr,
                    &stream);
            }
            graph.end_capture(stream);
            REQUIRE(graph.is_captured());
            CHECK(dev.allocated_bytes() == alloc_baseline);

            for (int round = 0; round < 3; ++round) {
                const std::uint64_t seed = 4000u + static_cast<std::uint64_t>(round) * 100u + sc.active_m;
                std::vector<std::uint16_t> h_q_full(total_m * kH * kSparseAttnHeadDim, 0x7FC0u);  // poison pad rows
                const auto h_q_act = make_random_bf16(sc.active_m * kH * kSparseAttnHeadDim, seed);
                std::copy(h_q_act.begin(), h_q_act.end(), h_q_full.begin());

                const auto h_swa_bf16 = make_random_bf16(kNSwa * kSparseAttnHeadDim, seed + 1u);
                const auto h_glob_bf16 = make_random_bf16(kNGlobal * kSparseAttnHeadDim, seed + 2u);
                const auto h_sink = make_random_sink(kH, seed + 3u);
                const std::size_t total_kv = sc.is_dual ? (kNSwa + kNGlobal) : kNSwa;
                std::vector<std::int32_t> h_idx_full(total_m * kIdx, 999999);  // poisoned pad row indices
                const auto h_idx_act = make_random_topk_idxs(1u, sc.active_m, kIdx, total_kv, 0.1, seed + 4u);
                std::copy(h_idx_act.begin(), h_idx_act.end(), h_idx_full.begin());

                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{h_q_full}), q_full);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::int32_t>{h_idx_full}), idx_full);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{h_sink}), sink);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{out_init}), out_full);

                std::vector<std::uint16_t> expected;
                if (sc.is_dual) {
                    const auto h_swa_fp8 = ref_pack_fp8_e8m0(h_swa_bf16, kNSwa);
                    const auto h_glob_fp4 = ref_pack_fp4_e4m3(h_glob_bf16, kNGlobal);
                    amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint8_t>{h_swa_fp8}), swa_kv);
                    amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint8_t>{h_glob_fp4}), glob_kv);
                    expected = ref_sparse_attn_f64(
                        h_q_act,
                        h_swa_fp8.data(),
                        kNSwa,
                        KvEncoding::Fp8E8m0,
                        h_glob_fp4.data(),
                        kNGlobal,
                        KvEncoding::Fp4E4m3,
                        kNSwa,
                        h_sink,
                        h_idx_act,
                        1u,
                        sc.active_m,
                        kH,
                        kIdx,
                        kSparseAttnDefaultScale);
                } else {
                    amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{h_swa_bf16}), swa_kv);
                    expected = ref_sparse_attn_f64(
                        h_q_act,
                        reinterpret_cast<const std::uint8_t*>(h_swa_bf16.data()),
                        kNSwa,
                        KvEncoding::Bf16,
                        nullptr,
                        0u,
                        KvEncoding::Bf16,
                        kNSwa,
                        h_sink,
                        h_idx_act,
                        1u,
                        sc.active_m,
                        kH,
                        kIdx,
                        kSparseAttnDefaultScale);
                }

                graph.replay(stream);
                stream.synchronize();
                CHECK(dev.allocated_bytes() == alloc_baseline);

                const auto got_full = out_full.to_vector<std::uint16_t>(&stream);
                const std::size_t active_elems = sc.active_m * kH * kSparseAttnHeadDim;
                CHECK(
                    rel_l2_error(std::span<const std::uint16_t>{got_full.data(), active_elems}, expected) <=
                    (sc.is_dual ? 2e-2 : 2e-3));
                for (std::size_t i = active_elems; i < got_full.size(); ++i) {
                    REQUIRE(got_full[i] == kOutSentinel);
                }
            }
        }
    }
}  // TEST_SUITE("device")

namespace {

struct SafetensorsFile {
    std::vector<std::uint8_t> bytes;
    std::size_t data_offset = 0;
    nlohmann::json header;

    static SafetensorsFile load(const std::filesystem::path& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            throw std::runtime_error("cannot open safetensors file: " + path.string());
        }
        const auto size = static_cast<std::size_t>(f.tellg());
        if (size < 8u) {
            throw std::runtime_error("safetensors file too small: " + path.string());
        }
        f.seekg(0, std::ios::beg);
        SafetensorsFile sf;
        sf.bytes.resize(size);
        if (!f.read(reinterpret_cast<char*>(sf.bytes.data()), static_cast<std::streamsize>(size))) {
            throw std::runtime_error("failed to read safetensors file: " + path.string());
        }
        std::uint64_t header_len = 0;
        std::memcpy(&header_len, sf.bytes.data(), sizeof(header_len));
        if (header_len > size - 8u) {
            throw std::runtime_error("safetensors header length exceeds file size: " + path.string());
        }
        sf.data_offset = 8u + static_cast<std::size_t>(header_len);
        const auto* hdr = reinterpret_cast<const char*>(sf.bytes.data() + 8u);
        sf.header = nlohmann::json::parse(hdr, hdr + header_len);
        return sf;
    }

    std::vector<std::size_t> shape(const std::string& name) const {
        std::vector<std::size_t> dims;
        for (const auto& d : header.at(name).at("shape")) {
            dims.push_back(d.get<std::size_t>());
        }
        return dims;
    }

    std::string dtype(const std::string& name) const { return header.at(name).at("dtype").get<std::string>(); }

    template <typename T>
    std::vector<T> read(const std::string& name) const {
        const auto& obj = header.at(name);
        const auto begin = obj.at("data_offsets").at(0).get<std::size_t>();
        const auto end = obj.at("data_offsets").at(1).get<std::size_t>();
        if (begin > end || end > bytes.size() - data_offset || (end - begin) % sizeof(T) != 0u) {
            throw std::runtime_error("invalid data_offsets for tensor " + name);
        }
        std::vector<T> out((end - begin) / sizeof(T));
        if (!out.empty()) {
            std::memcpy(out.data(), bytes.data() + data_offset + begin, end - begin);
        }
        return out;
    }
};

}  // namespace

TEST_SUITE("device_golden") {
    TEST_CASE("sparse_attn matches REFDATA-1017 golden safetensors for full H=64 and H=16 slice") {
        const char* data_dir_env = std::getenv("AMIOM_DATA_DIR");
        REQUIRE(data_dir_env != nullptr);
        REQUIRE(std::string(data_dir_env).size() > 0u);
        const std::filesystem::path attn_dir =
            std::filesystem::path(data_dir_env) / "refdata" / "kernels" / "sparse_attn";

        amiom::Device dev(0);
        amiom::Stream& stream = dev.compute_stream();

        struct GoldenCase {
            std::string_view filename;
            std::size_t n_kv;
            std::size_t k_idx;
        };
        const GoldenCase cases[] = {
            {"n900_topk640.safetensors", 900u, 640u},
            {"n4096_topk640.safetensors", 4096u, 640u},
            {"n300_topk128.safetensors", 300u, 128u},
        };

        for (const GoldenCase& gc : cases) {
            CAPTURE(gc.filename);
            const SafetensorsFile sf = SafetensorsFile::load(attn_dir / gc.filename);

            REQUIRE(sf.dtype("q") == "BF16");
            REQUIRE(sf.dtype("kv") == "BF16");
            REQUIRE(sf.dtype("attn_sink") == "F32");
            REQUIRE(sf.dtype("topk_idxs") == "I32");
            REQUIRE(sf.dtype("o") == "BF16");

            const std::vector<std::size_t> q_shape = sf.shape("q");
            REQUIRE(q_shape == std::vector<std::size_t>{1u, 16u, 64u, 512u});
            REQUIRE(sf.shape("kv") == std::vector<std::size_t>{1u, gc.n_kv, 512u});
            REQUIRE(sf.shape("attn_sink") == std::vector<std::size_t>{64u});
            REQUIRE(sf.shape("topk_idxs") == std::vector<std::size_t>{1u, 16u, gc.k_idx});
            REQUIRE(sf.shape("o") == q_shape);

            const auto h_q = sf.read<std::uint16_t>("q");
            const auto h_kv = sf.read<std::uint16_t>("kv");
            const auto h_sink = sf.read<float>("attn_sink");
            const auto h_idxs = sf.read<std::int32_t>("topk_idxs");
            const auto golden_o = sf.read<std::uint16_t>("o");

            const amiom::Tensor d_q = amiom::Tensor::from_vector(
                std::span<const std::uint16_t>{h_q}, Shape{1u, 16u, 64u, 512u}, DataType::BF16, dev);
            const amiom::Tensor d_kv = amiom::Tensor::from_vector(
                std::span<const std::uint16_t>{h_kv}, Shape{1u, gc.n_kv, 512u}, DataType::BF16, dev);
            const amiom::Tensor d_sink =
                amiom::Tensor::from_vector(std::span<const float>{h_sink}, Shape{64u}, DataType::F32, dev);
            const amiom::Tensor d_idxs = amiom::Tensor::from_vector(
                std::span<const std::int32_t>{h_idxs}, Shape{1u, 16u, gc.k_idx}, DataType::I32, dev);

            // 1. Full H=64 prefill [1, 16, 64, 512].
            const amiom::Tensor d_out =
                amiom::ops::sparse_attn(d_q, d_kv, d_sink, d_idxs, KvEncoding::Bf16, kSparseAttnDefaultScale, &stream);
            stream.synchronize();
            const auto got = d_out.to_vector<std::uint16_t>(&stream);

            constexpr std::size_t kRowElems = std::size_t{64} * std::size_t{512};
            // Row 0 (all -1): exact 0x0000.
            for (std::size_t i = 0; i < kRowElems; ++i) {
                REQUIRE(got[i] == 0x0000u);
                REQUIRE(golden_o[i] == 0x0000u);
            }
            // Every non-empty row 1..15 (including partial-tile row 1, 0..47): rel. L2 <= 2e-3 individually.
            for (std::size_t row = 1u; row < 16u; ++row) {
                CAPTURE(row);
                CHECK(
                    rel_l2_error(
                        std::span<const std::uint16_t>{got.data() + row * kRowElems, kRowElems},
                        std::span<const std::uint16_t>{golden_o.data() + row * kRowElems, kRowElems}) <= 2e-3);
            }

            // 2. Decode (M=1) on row 0 (all -1 -> exact 0x0000) and rows 1..2 (against independent fp64 ref on golden).
            for (std::size_t row : {std::size_t{0}, std::size_t{1}, std::size_t{2}}) {
                const amiom::Tensor q_row = d_q.view(row * kRowElems * 2u, Shape{1u, 1u, 64u, 512u}, DataType::BF16);
                const amiom::Tensor idx_row = d_idxs.view(row * gc.k_idx * 4u, Shape{1u, 1u, gc.k_idx}, DataType::I32);
                const amiom::Tensor out_row = amiom::ops::sparse_attn(
                    q_row, d_kv, d_sink, idx_row, KvEncoding::Bf16, kSparseAttnDefaultScale, &stream);
                stream.synchronize();
                const auto got_row = out_row.to_vector<std::uint16_t>(&stream);
                if (row == 0u) {
                    for (std::uint16_t v : got_row) {
                        REQUIRE(v == 0x0000u);
                    }
                } else {
                    const auto ref_row = ref_sparse_attn_f64(
                        std::span<const std::uint16_t>{h_q.data() + row * kRowElems, kRowElems},
                        reinterpret_cast<const std::uint8_t*>(h_kv.data()),
                        gc.n_kv,
                        KvEncoding::Bf16,
                        nullptr,
                        0u,
                        KvEncoding::Bf16,
                        gc.n_kv,
                        h_sink,
                        std::span<const std::int32_t>{h_idxs.data() + row * gc.k_idx, gc.k_idx},
                        1u,
                        1u,
                        64u,
                        gc.k_idx,
                        kSparseAttnDefaultScale);
                    CHECK(rel_l2_error(got_row, ref_row) <= 2e-3);
                }
            }

            // 3. H=16 head slice (TP4 native head count without padding 16->64): prefill [1, 16, 16, 512] vs golden_o.
            constexpr std::size_t kH16RowElems = std::size_t{16} * std::size_t{512};
            std::vector<std::uint16_t> h_q16(std::size_t{16} * kH16RowElems);
            std::vector<std::uint16_t> golden_o16(std::size_t{16} * kH16RowElems);
            for (std::size_t m = 0; m < 16u; ++m) {
                std::copy_n(h_q.data() + m * kRowElems, kH16RowElems, h_q16.data() + m * kH16RowElems);
                std::copy_n(golden_o.data() + m * kRowElems, kH16RowElems, golden_o16.data() + m * kH16RowElems);
            }
            const amiom::Tensor d_q16 = amiom::Tensor::from_vector(
                std::span<const std::uint16_t>{h_q16}, Shape{1u, 16u, 16u, 512u}, DataType::BF16, dev);
            const amiom::Tensor d_sink16 =
                amiom::Tensor::from_vector(std::span<const float>{h_sink.data(), 16u}, Shape{16u}, DataType::F32, dev);
            const amiom::Tensor d_out16 = amiom::ops::sparse_attn(
                d_q16, d_kv, d_sink16, d_idxs, KvEncoding::Bf16, kSparseAttnDefaultScale, &stream);
            stream.synchronize();
            const auto got16 = d_out16.to_vector<std::uint16_t>(&stream);
            for (std::size_t i = 0; i < kH16RowElems; ++i) {
                REQUIRE(got16[i] == 0x0000u);
            }
            for (std::size_t row = 1u; row < 16u; ++row) {
                CAPTURE(row);
                CHECK(
                    rel_l2_error(
                        std::span<const std::uint16_t>{got16.data() + row * kH16RowElems, kH16RowElems},
                        std::span<const std::uint16_t>{golden_o16.data() + row * kH16RowElems, kH16RowElems}) <= 2e-3);
            }
        }
    }
}  // TEST_SUITE("device_golden")
