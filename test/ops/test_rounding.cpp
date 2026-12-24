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
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/graph.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/rounding.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/rounding/rounding_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::default_block_size;
using amiom::ops::kCompressedKvFp4RowBytes;
using amiom::ops::kIndexKFp4RowBytes;
using amiom::ops::kSwaKvFp8RowBytes;
using amiom::ops::RoundingMode;
using amiom::ops::detail::compact_kv_layout;
using amiom::ops::detail::CompactKvKind;
using amiom::ops::detail::compute_rounding_launch_config;
using amiom::ops::detail::kMaxRoundingGridX;
using amiom::ops::detail::kRoundingBlockThreads;
using amiom::ops::detail::QuantizedOutputSpec;
using amiom::ops::detail::RoundingLaunchConfig;
using amiom::ops::detail::RoundingTensorMeta;
using amiom::ops::detail::validate_pack_kv_inputs;
using amiom::ops::detail::validate_quantize_inputs;
using amiom::ops::detail::validate_round_inputs;

RoundingTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer,
    std::size_t byte_offset = 0,
    std::size_t byte_size = 1024,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    return RoundingTensorMeta{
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
    TEST_CASE("default_block_size and compact KV layout constants match specification") {
        CHECK(default_block_size(RoundingMode::Fp8E8m0) == 32u);
        CHECK(default_block_size(RoundingMode::Fp4E8m0) == 32u);
        CHECK(default_block_size(RoundingMode::Fp4E4m3) == 16u);

        CHECK(kSwaKvFp8RowBytes == 528u);
        CHECK(kIndexKFp4RowBytes == 68u);
        CHECK(kCompressedKvFp4RowBytes == 288u);

        const auto swa = compact_kv_layout(CompactKvKind::SwaKvFp8);
        CHECK(swa.in_cols == 512u);
        CHECK(swa.out_row_bytes == 528u);
        CHECK(swa.code_bytes == 512u);
        CHECK(swa.scale_bytes == 16u);
        CHECK(swa.block_size == 32u);
        CHECK(swa.mode == RoundingMode::Fp8E8m0);

        const auto idx_k = compact_kv_layout(CompactKvKind::IndexKFp4);
        CHECK(idx_k.in_cols == 128u);
        CHECK(idx_k.out_row_bytes == 68u);
        CHECK(idx_k.code_bytes == 64u);
        CHECK(idx_k.scale_bytes == 4u);
        CHECK(idx_k.block_size == 32u);
        CHECK(idx_k.mode == RoundingMode::Fp4E8m0);

        const auto ckv = compact_kv_layout(CompactKvKind::CompressedKvFp4);
        CHECK(ckv.in_cols == 512u);
        CHECK(ckv.out_row_bytes == 288u);
        CHECK(ckv.code_bytes == 256u);
        CHECK(ckv.scale_bytes == 32u);
        CHECK(ckv.block_size == 16u);
        CHECK(ckv.mode == RoundingMode::Fp4E4m3);
    }

    TEST_CASE("compute_rounding_launch_config handles zero, fast DPP paths, fallback path, and grid cap") {
        // Zero blocks yields empty launch config for valid block sizes.
        CHECK(compute_rounding_launch_config(0u, 32u) == RoundingLaunchConfig{0u, 0u, false});
        CHECK(compute_rounding_launch_config(0u, 16u) == RoundingLaunchConfig{0u, 0u, false});
        CHECK(compute_rounding_launch_config(0u, 64u) == RoundingLaunchConfig{0u, 0u, false});

        // Fast DPP16 path: block_size == 32 -> 8 blocks per 256-thread CTA.
        CHECK(compute_rounding_launch_config(1u, 32u) == RoundingLaunchConfig{1u, kRoundingBlockThreads, true});
        CHECK(compute_rounding_launch_config(8u, 32u) == RoundingLaunchConfig{1u, kRoundingBlockThreads, true});
        CHECK(compute_rounding_launch_config(9u, 32u) == RoundingLaunchConfig{2u, kRoundingBlockThreads, true});
        CHECK(compute_rounding_launch_config(16u, 32u) == RoundingLaunchConfig{2u, kRoundingBlockThreads, true});

        // Fast DPP16 path: block_size == 16 -> 16 blocks per 256-thread CTA.
        CHECK(compute_rounding_launch_config(1u, 16u) == RoundingLaunchConfig{1u, kRoundingBlockThreads, true});
        CHECK(compute_rounding_launch_config(16u, 16u) == RoundingLaunchConfig{1u, kRoundingBlockThreads, true});
        CHECK(compute_rounding_launch_config(17u, 16u) == RoundingLaunchConfig{2u, kRoundingBlockThreads, true});

        // General fallback path: 1 thread per quantization block (256 blocks per CTA).
        CHECK(compute_rounding_launch_config(1u, 64u) == RoundingLaunchConfig{1u, kRoundingBlockThreads, false});
        CHECK(compute_rounding_launch_config(256u, 8u) == RoundingLaunchConfig{1u, kRoundingBlockThreads, false});
        CHECK(compute_rounding_launch_config(257u, 8u) == RoundingLaunchConfig{2u, kRoundingBlockThreads, false});
        CHECK(compute_rounding_launch_config(5u, 1u) == RoundingLaunchConfig{1u, kRoundingBlockThreads, false});

        // Grid cap without overflow.
        const std::size_t cap32 = static_cast<std::size_t>(kMaxRoundingGridX) * 8u;
        CHECK(compute_rounding_launch_config(cap32, 32u) == RoundingLaunchConfig{kMaxRoundingGridX, 256u, true});
        CHECK(compute_rounding_launch_config(cap32 + 1u, 32u) == RoundingLaunchConfig{kMaxRoundingGridX, 256u, true});
        CHECK(
            compute_rounding_launch_config(std::numeric_limits<std::size_t>::max(), 16u) ==
            RoundingLaunchConfig{kMaxRoundingGridX, 256u, true});
        CHECK(
            compute_rounding_launch_config(std::numeric_limits<std::size_t>::max(), 64u) ==
            RoundingLaunchConfig{kMaxRoundingGridX, 256u, false});

        // Zero block_size is rejected.
        CHECK_THROWS_AS((void)compute_rounding_launch_config(1u, 0u), std::invalid_argument);
        CHECK_THROWS_AS((void)compute_rounding_launch_config(0u, 0u), std::invalid_argument);
    }

    TEST_CASE("validate_round_inputs enforces dtype, layout, shape, alignment, device, and aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf_x = 0;
        const int buf_out = 1;
        const Shape s2d{4, 512};
        const Shape s3d{2, 3, 64};

        // Valid allocating, out-of-place, and exact in-place views across all modes.
        for (RoundingMode mode : {RoundingMode::Fp8E8m0, RoundingMode::Fp4E8m0, RoundingMode::Fp4E4m3}) {
            const std::size_t bs = default_block_size(mode);
            const auto x = make_meta(s2d, DataType::BF16, &dev0, &buf_x, 2u, std::size_t{4} * 512u * 2u);
            const auto out = make_meta(s2d, DataType::BF16, &dev0, &buf_out, 6u, std::size_t{4} * 512u * 2u);
            const QuantizedOutputSpec spec = validate_round_inputs(x, mode, bs, nullptr, &dev0);
            CHECK(spec.rows == 4u);
            CHECK(spec.cols == 512u);
            CHECK(spec.total_blocks == 4u * (512u / bs));
            CHECK_NOTHROW((void)validate_round_inputs(x, mode, bs, &out, nullptr));
            // Exact in-place view is allowed on round_activations.
            CHECK_NOTHROW((void)validate_round_inputs(x, mode, bs, &x, &dev0));
        }

        // Rank-3 and zero-row shapes are valid; odd block_size allowed for Fp8E8m0, rejected for Fp4*.
        {
            const auto x3 = make_meta(s3d, DataType::BF16, &dev0, &buf_x, 0u, std::size_t{2} * 3u * 64u * 2u);
            const QuantizedOutputSpec spec = validate_round_inputs(x3, RoundingMode::Fp8E8m0, 32u, nullptr, nullptr);
            CHECK(spec.rows == 6u);
            CHECK(spec.cols == 64u);
            CHECK(spec.total_blocks == 12u);

            const Shape s_zero_rows{0, 64};
            const auto x0 = make_meta(s_zero_rows, DataType::BF16, &dev0, &buf_x, 0u, 0u);
            const QuantizedOutputSpec spec0 = validate_round_inputs(x0, RoundingMode::Fp4E4m3, 16u, &x0, nullptr);
            CHECK(spec0.rows == 0u);
            CHECK(spec0.cols == 64u);
            CHECK(spec0.total_blocks == 0u);

            const Shape s_odd{2, 9};
            const auto x_odd = make_meta(s_odd, DataType::BF16, &dev0, &buf_x, 0u, 36u);
            CHECK_NOTHROW((void)validate_round_inputs(x_odd, RoundingMode::Fp8E8m0, 3u, nullptr, nullptr));
            CHECK_THROWS_AS(
                (void)validate_round_inputs(x_odd, RoundingMode::Fp4E8m0, 3u, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_round_inputs(x_odd, RoundingMode::Fp4E4m3, 3u, nullptr, nullptr), std::invalid_argument);
        }

        // Invalid tensors, dtypes, layouts, shapes, divisibility, alignment, device, partial overlap.
        {
            const auto x = make_meta(s2d, DataType::BF16, &dev0, &buf_x, 0u, 4096u);
            const auto uninit = make_meta(s2d, DataType::BF16, &dev0, nullptr, 0u, 0u, StorageLayout::RowMajor, false);
            const auto x_f32 = make_meta(s2d, DataType::F32, &dev0, &buf_x, 0u, 8192u);
            const auto x_packed = make_meta(s2d, DataType::BF16, &dev0, &buf_x, 0u, 4096u, StorageLayout::OpaquePacked);
            const auto x_unaligned = make_meta(s2d, DataType::BF16, &dev0, &buf_x, 1u, 4096u);
            const Shape s_rank0{};
            const Shape s_n0{4, 0};
            const Shape s_bad_n{4, 500};
            const auto x_r0 = make_meta(s_rank0, DataType::BF16, &dev0, &buf_x, 0u, 2u);
            const auto x_n0 = make_meta(s_n0, DataType::BF16, &dev0, &buf_x, 0u, 0u);
            const auto x_bad_n = make_meta(s_bad_n, DataType::BF16, &dev0, &buf_x, 0u, 4000u);

            CHECK_THROWS_AS(
                (void)validate_round_inputs(uninit, RoundingMode::Fp8E8m0, 32u, nullptr, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_round_inputs(x_f32, RoundingMode::Fp8E8m0, 32u, nullptr, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_round_inputs(x_packed, RoundingMode::Fp8E8m0, 32u, nullptr, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_round_inputs(x_unaligned, RoundingMode::Fp8E8m0, 32u, nullptr, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_round_inputs(x_r0, RoundingMode::Fp8E8m0, 32u, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_round_inputs(x_n0, RoundingMode::Fp8E8m0, 32u, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_round_inputs(x, RoundingMode::Fp8E8m0, 0u, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_round_inputs(x_bad_n, RoundingMode::Fp8E8m0, 32u, nullptr, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_round_inputs(x, static_cast<RoundingMode>(99), 32u, nullptr, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_round_inputs(x, RoundingMode::Fp8E8m0, 32u, nullptr, &dev1), std::invalid_argument);

            // Output mismatches and partial overlap.
            const auto out_f32 = make_meta(s2d, DataType::F32, &dev0, &buf_out, 0u, 8192u);
            const auto out_dev1 = make_meta(s2d, DataType::BF16, &dev1, &buf_out, 0u, 4096u);
            const auto out_bad_shape = make_meta(s3d, DataType::BF16, &dev0, &buf_out, 0u, 768u);
            const auto out_unaligned = make_meta(s2d, DataType::BF16, &dev0, &buf_out, 3u, 4096u);
            const auto out_partial = make_meta(s2d, DataType::BF16, &dev0, &buf_x, 64u, 4096u);
            const auto out_disjoint = make_meta(s2d, DataType::BF16, &dev0, &buf_x, 4096u, 4096u);
            CHECK_THROWS_AS(
                (void)validate_round_inputs(x, RoundingMode::Fp8E8m0, 32u, &out_f32, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_round_inputs(x, RoundingMode::Fp8E8m0, 32u, &out_dev1, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_round_inputs(x, RoundingMode::Fp8E8m0, 32u, &out_bad_shape, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_round_inputs(x, RoundingMode::Fp8E8m0, 32u, &out_unaligned, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_round_inputs(x, RoundingMode::Fp8E8m0, 32u, &out_partial, nullptr),
                std::invalid_argument);
            CHECK_NOTHROW((void)validate_round_inputs(x, RoundingMode::Fp8E8m0, 32u, &out_disjoint, nullptr));
        }
    }

    TEST_CASE("validate_quantize_inputs checks output shapes, dtypes, byte offsets, and aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int shared_buf = 7;
        const Shape sx{2, 3, 64};

        // Fp8E8m0: codes F8_E4M3 [2, 3, 64], scales U8 [2, 3, 2].
        {
            const Shape sc{2, 3, 64};
            const Shape ss{2, 3, 2};
            const auto x = make_meta(sx, DataType::BF16, &dev0, &shared_buf, 0u, 768u);
            // 1-byte non-zero view offsets are valid for U8/F8_E4M3 outputs.
            const auto c = make_meta(sc, DataType::F8_E4M3, &dev0, &shared_buf, 769u, 384u);
            const auto s = make_meta(ss, DataType::U8, &dev0, &shared_buf, 1153u, 12u);
            const QuantizedOutputSpec spec = validate_quantize_inputs(x, RoundingMode::Fp8E8m0, 32u, &c, &s, &dev0);
            CHECK(spec.codes_shape == sc);
            CHECK(spec.codes_dtype == DataType::F8_E4M3);
            CHECK(spec.scales_shape == ss);
            CHECK(spec.scales_dtype == DataType::U8);
            CHECK(spec.total_blocks == 12u);
        }

        // Fp4E8m0: codes U8 [2, 3, 32], scales U8 [2, 3, 2].
        {
            const Shape sc{2, 3, 32};
            const Shape ss{2, 3, 2};
            const auto x = make_meta(sx, DataType::BF16, &dev0, &shared_buf, 0u, 768u);
            const auto c = make_meta(sc, DataType::U8, &dev0, &shared_buf, 768u, 192u);
            const auto s = make_meta(ss, DataType::U8, &dev0, &shared_buf, 960u, 12u);
            const QuantizedOutputSpec spec = validate_quantize_inputs(x, RoundingMode::Fp4E8m0, 32u, &c, &s, nullptr);
            CHECK(spec.codes_shape == sc);
            CHECK(spec.codes_dtype == DataType::U8);
            CHECK(spec.scales_shape == ss);
            CHECK(spec.scales_dtype == DataType::U8);
        }

        // Fp4E4m3: codes U8 [2, 3, 32], scales F8_E4M3 [2, 3, 4].
        {
            const Shape sc{2, 3, 32};
            const Shape ss{2, 3, 4};
            const auto x = make_meta(sx, DataType::BF16, &dev0, &shared_buf, 0u, 768u);
            const auto c = make_meta(sc, DataType::U8, &dev0, &shared_buf, 768u, 192u);
            const auto s = make_meta(ss, DataType::F8_E4M3, &dev0, &shared_buf, 960u, 24u);
            const QuantizedOutputSpec spec = validate_quantize_inputs(x, RoundingMode::Fp4E4m3, 16u, &c, &s, nullptr);
            CHECK(spec.codes_shape == sc);
            CHECK(spec.codes_dtype == DataType::U8);
            CHECK(spec.scales_shape == ss);
            CHECK(spec.scales_dtype == DataType::F8_E4M3);
            CHECK(spec.total_blocks == 24u);

            // Wrong dtypes, wrong shapes, device mismatch, and aliasing are all rejected.
            const Shape sc_bad{2, 3, 16};
            const Shape ss_bad{2, 3, 2};
            const auto c_bad_dt = make_meta(sc, DataType::F8_E4M3, &dev0, &shared_buf, 768u, 192u);
            const auto s_bad_dt = make_meta(ss, DataType::U8, &dev0, &shared_buf, 960u, 24u);
            const auto c_bad_shape = make_meta(sc_bad, DataType::U8, &dev0, &shared_buf, 768u, 96u);
            const auto s_bad_shape = make_meta(ss_bad, DataType::F8_E4M3, &dev0, &shared_buf, 960u, 12u);
            const auto c_dev1 = make_meta(sc, DataType::U8, &dev1, &shared_buf, 768u, 192u);
            const auto s_dev1 = make_meta(ss, DataType::F8_E4M3, &dev1, &shared_buf, 960u, 24u);
            const auto c_alias_x = make_meta(sc, DataType::U8, &dev0, &shared_buf, 0u, 192u);
            const auto s_alias_x = make_meta(ss, DataType::F8_E4M3, &dev0, &shared_buf, 750u, 24u);
            const auto s_alias_c = make_meta(ss, DataType::F8_E4M3, &dev0, &shared_buf, 950u, 24u);
            CHECK_THROWS_AS(
                (void)validate_quantize_inputs(x, RoundingMode::Fp4E4m3, 16u, &c_bad_dt, &s, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_quantize_inputs(x, RoundingMode::Fp4E4m3, 16u, &c, &s_bad_dt, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_quantize_inputs(x, RoundingMode::Fp4E4m3, 16u, &c_bad_shape, &s, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_quantize_inputs(x, RoundingMode::Fp4E4m3, 16u, &c, &s_bad_shape, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_quantize_inputs(x, RoundingMode::Fp4E4m3, 16u, &c_dev1, &s, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_quantize_inputs(x, RoundingMode::Fp4E4m3, 16u, &c, &s_dev1, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_quantize_inputs(x, RoundingMode::Fp4E4m3, 16u, &c_alias_x, &s, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_quantize_inputs(x, RoundingMode::Fp4E4m3, 16u, &c, &s_alias_x, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_quantize_inputs(x, RoundingMode::Fp4E4m3, 16u, &c, &s_alias_c, nullptr),
                std::invalid_argument);
            // Passing only one of codes_out / scales_out is rejected.
            CHECK_THROWS_AS(
                (void)validate_quantize_inputs(x, RoundingMode::Fp4E4m3, 16u, &c, nullptr, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_quantize_inputs(x, RoundingMode::Fp4E4m3, 16u, nullptr, &s, nullptr),
                std::invalid_argument);
        }
    }

    TEST_CASE(
        "validate_pack_kv_inputs enforces exact 2D shapes, compact row widths, 4-byte out alignment, and aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf_x = 1;
        const int buf_out = 2;

        struct KvCase {
            CompactKvKind kind;
            std::size_t in_cols;
            std::size_t out_bytes;
        };
        const KvCase cases[] = {
            {CompactKvKind::SwaKvFp8, 512u, kSwaKvFp8RowBytes},
            {CompactKvKind::IndexKFp4, 128u, kIndexKFp4RowBytes},
            {CompactKvKind::CompressedKvFp4, 512u, kCompressedKvFp4RowBytes},
        };

        for (const KvCase& kc : cases) {
            const Shape sx{5, kc.in_cols};
            const Shape so{5, kc.out_bytes};
            const auto x = make_meta(sx, DataType::BF16, &dev0, &buf_x, 2u, 5u * kc.in_cols * 2u);
            // 4-byte aligned out offset (e.g., 68 for index K, 4 for general) is accepted.
            const auto out = make_meta(so, DataType::U8, &dev0, &buf_out, kc.out_bytes, 5u * kc.out_bytes);
            CHECK(validate_pack_kv_inputs(x, kc.kind, nullptr, &dev0) == 5u);
            CHECK(validate_pack_kv_inputs(x, kc.kind, &out, &dev0) == 5u);

            // Zero rows is valid.
            const Shape sx0{0, kc.in_cols};
            const Shape so0{0, kc.out_bytes};
            const auto x0 = make_meta(sx0, DataType::BF16, &dev0, &buf_x, 0u, 0u);
            const auto out0 = make_meta(so0, DataType::U8, &dev0, &buf_x, 0u, 0u);
            CHECK(validate_pack_kv_inputs(x0, kc.kind, &out0, nullptr) == 0u);

            // Wrong rank, wrong width, wrong dtype, unaligned out (not 4-byte aligned), wrong device, aliasing.
            const Shape s_3d{1, 5, kc.in_cols};
            const Shape sx_bad_w{5, kc.in_cols + 32u};
            const Shape so_bad_w{5, kc.out_bytes + 4u};
            const auto x_3d = make_meta(s_3d, DataType::BF16, &dev0, &buf_x, 0u, 5u * kc.in_cols * 2u);
            const auto x_bad_w = make_meta(sx_bad_w, DataType::BF16, &dev0, &buf_x, 0u, 5u * (kc.in_cols + 32u) * 2u);
            const auto out_bad_w = make_meta(so_bad_w, DataType::U8, &dev0, &buf_out, 0u, 5u * (kc.out_bytes + 4u));
            const auto out_bad_dt = make_meta(so, DataType::F8_E4M3, &dev0, &buf_out, 0u, 5u * kc.out_bytes);
            const auto out_align2 = make_meta(so, DataType::U8, &dev0, &buf_out, 2u, 5u * kc.out_bytes);
            const auto out_align1 = make_meta(so, DataType::U8, &dev0, &buf_out, 1u, 5u * kc.out_bytes);
            const auto out_dev1 = make_meta(so, DataType::U8, &dev1, &buf_out, 0u, 5u * kc.out_bytes);
            const auto out_alias = make_meta(so, DataType::U8, &dev0, &buf_x, 4u, 5u * kc.out_bytes);

            CHECK_THROWS_AS((void)validate_pack_kv_inputs(x_3d, kc.kind, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_pack_kv_inputs(x_bad_w, kc.kind, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_pack_kv_inputs(x, kc.kind, &out_bad_w, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_pack_kv_inputs(x, kc.kind, &out_bad_dt, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_pack_kv_inputs(x, kc.kind, &out_align2, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_pack_kv_inputs(x, kc.kind, &out_align1, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_pack_kv_inputs(x, kc.kind, &out_dev1, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_pack_kv_inputs(x, kc.kind, &out_alias, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_pack_kv_inputs(x, kc.kind, nullptr, &dev1), std::invalid_argument);
        }
    }

}  // TEST_SUITE("host")

namespace {

// Independent host IEEE F32 reference derived directly from the mathematical grid definitions
// (table-search ties-to-even rather than bitwise shifts) to avoid sharing bugs with GPU kernels.
float ref_bf16_to_f32(std::uint16_t h) { return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16); }

std::uint16_t ref_f32_to_bf16_rne(float x) {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(x);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    }
    const std::uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>((u + bias) >> 16);
}

const std::array<float, 127>& ref_e4m3_pos_grid() {
    static const std::array<float, 127> grid = [] {
        std::array<float, 127> g{};
        for (std::uint32_t code = 0; code < 127u; ++code) {
            const std::uint32_t exp = (code >> 3) & 0x0Fu;
            const std::uint32_t mant = code & 0x07u;
            if (exp == 0u) {
                g[code] = std::ldexp(static_cast<float>(mant), -9);
            } else {
                g[code] = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
            }
        }
        return g;
    }();
    return grid;
}

float ref_e4m3_to_f32(std::uint8_t code) {
    const std::uint32_t mag_code = code & 0x7Fu;
    if (mag_code == 0x7Fu) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const float mag = ref_e4m3_pos_grid()[mag_code];
    return ((code & 0x80u) != 0u) ? -mag : mag;
}

std::uint8_t ref_f32_to_e4m3_satfinite(float q) {
    const std::uint8_t sign = std::signbit(q) ? 0x80u : 0x00u;
    const double a = std::min(static_cast<double>(std::fabs(q)), 448.0);
    const auto& grid = ref_e4m3_pos_grid();
    std::uint8_t best = 0u;
    double best_dist = std::fabs(static_cast<double>(grid[0]) - a);
    for (std::uint8_t c = 1u; c < 127u; ++c) {
        const double dist = std::fabs(static_cast<double>(grid[c]) - a);
        if (dist < best_dist || (dist == best_dist && ((c & 1u) == 0u))) {
            best = c;
            best_dist = dist;
        }
    }
    return static_cast<std::uint8_t>(sign | best);
}

constexpr std::array<float, 8> kRefE2m1PosGrid = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

float ref_e2m1_to_f32(std::uint8_t code) {
    const float mag = kRefE2m1PosGrid[code & 0x07u];
    return ((code & 0x08u) != 0u) ? -mag : mag;
}

std::uint8_t ref_f32_to_e2m1(float q) {
    const std::uint8_t sign = std::signbit(q) ? 0x08u : 0x00u;
    const double a = std::min(static_cast<double>(std::fabs(q)), 6.0);
    std::uint8_t best = 0u;
    double best_dist = std::fabs(static_cast<double>(kRefE2m1PosGrid[0]) - a);
    for (std::uint8_t c = 1u; c < 8u; ++c) {
        const double dist = std::fabs(static_cast<double>(kRefE2m1PosGrid[c]) - a);
        if (dist < best_dist || (dist == best_dist && ((c & 1u) == 0u))) {
            best = c;
            best_dist = dist;
        }
    }
    return static_cast<std::uint8_t>(sign | best);
}

std::pair<std::uint8_t, float> ref_pow2_ceil(float p) {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(p);
    const std::int32_t k = static_cast<std::int32_t>((u >> 23) & 0xFFu) - 127 + (((u & 0x7FFFFFu) != 0u) ? 1 : 0);
    const auto biased = static_cast<std::uint32_t>(k + 127);
    return {static_cast<std::uint8_t>(biased), std::bit_cast<float>(biased << 23)};
}

struct HostRoundingRef {
    std::vector<std::uint16_t> y_bf16;
    std::vector<std::uint8_t> codes;
    std::vector<std::uint8_t> scales;
};

HostRoundingRef ref_quantize_blocks(std::span<const std::uint16_t> x_bf16, RoundingMode mode, std::size_t block_size) {
    REQUIRE(x_bf16.size() % block_size == 0u);
    const std::size_t total_blocks = x_bf16.size() / block_size;
    const bool is_fp4 = (mode != RoundingMode::Fp8E8m0);

    HostRoundingRef out;
    out.y_bf16.resize(x_bf16.size());
    out.codes.resize(is_fp4 ? (x_bf16.size() / 2u) : x_bf16.size());
    out.scales.resize(total_blocks);

    for (std::size_t b = 0; b < total_blocks; ++b) {
        const std::size_t base = b * block_size;
        float amax = 0.0f;
        for (std::size_t i = 0; i < block_size; ++i) {
            amax = std::max(amax, std::fabs(ref_bf16_to_f32(x_bf16[base + i])));
        }

        std::uint8_t scale_byte = 0u;
        float s = 1.0f;
        if (mode == RoundingMode::Fp8E8m0) {
            const float floored = std::max(amax, 1e-4f);
            std::tie(scale_byte, s) = ref_pow2_ceil(floored * static_cast<float>(1.0 / 448.0));
        } else if (mode == RoundingMode::Fp4E8m0) {
            const float floored = std::max(amax, 6.0f * std::ldexp(1.0f, -126));
            std::tie(scale_byte, s) = ref_pow2_ceil(floored * static_cast<float>(1.0 / 6.0));
        } else {
            const float floored = std::max(amax, 6.0f * std::ldexp(1.0f, -9));
            scale_byte = ref_f32_to_e4m3_satfinite(floored / 6.0f);
            s = ref_e4m3_to_f32(scale_byte);
        }
        out.scales[b] = scale_byte;

        if (!is_fp4) {
            for (std::size_t i = 0; i < block_size; ++i) {
                const float xf = ref_bf16_to_f32(x_bf16[base + i]);
                const std::uint8_t c = ref_f32_to_e4m3_satfinite(xf / s);
                out.codes[base + i] = c;
                out.y_bf16[base + i] = ref_f32_to_bf16_rne(ref_e4m3_to_f32(c) * s);
            }
        } else {
            for (std::size_t i = 0; i < block_size; i += 2u) {
                const float x0 = ref_bf16_to_f32(x_bf16[base + i]);
                const float x1 = ref_bf16_to_f32(x_bf16[base + i + 1u]);
                const std::uint8_t c0 = ref_f32_to_e2m1(x0 / s);
                const std::uint8_t c1 = ref_f32_to_e2m1(x1 / s);
                out.codes[(base + i) / 2u] = static_cast<std::uint8_t>((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4));
                out.y_bf16[base + i] = ref_f32_to_bf16_rne(ref_e2m1_to_f32(c0) * s);
                out.y_bf16[base + i + 1u] = ref_f32_to_bf16_rne(ref_e2m1_to_f32(c1) * s);
            }
        }
    }
    return out;
}

std::vector<std::uint8_t> ref_pack_kv(std::span<const std::uint16_t> h_x, std::size_t rows, CompactKvKind kind) {
    const auto layout = compact_kv_layout(kind);
    const HostRoundingRef q = ref_quantize_blocks(h_x, layout.mode, layout.block_size);
    std::vector<std::uint8_t> out(rows * layout.out_row_bytes, 0u);
    for (std::size_t r = 0; r < rows; ++r) {
        std::uint8_t* dst = out.data() + r * layout.out_row_bytes;
        std::copy_n(q.codes.data() + r * layout.code_bytes, layout.code_bytes, dst);
        std::copy_n(q.scales.data() + r * layout.scale_bytes, layout.scale_bytes, dst + layout.code_bytes);
    }
    return out;
}

std::vector<std::uint16_t> build_synthetic_edge_inputs(RoundingMode mode, std::size_t block_size) {
    std::vector<std::uint16_t> blocks;
    auto push_block = [&](const std::vector<std::uint16_t>& vals) {
        const std::size_t start = blocks.size();
        blocks.resize(start + block_size, 0x0000u);
        for (std::size_t i = 0; i < vals.size() && i < block_size; ++i) {
            blocks[start + i] = vals[i];
        }
    };
    auto push_value_blocks = [&](float amax_val, const std::vector<float>& vals) {
        const std::uint16_t amax_h = ref_f32_to_bf16_rne(amax_val);
        const std::size_t per_blk = (block_size > 1u) ? (block_size - 1u) : 1u;
        for (std::size_t off = 0; off < vals.size(); off += per_blk) {
            std::vector<std::uint16_t> b;
            b.reserve(block_size);
            b.push_back(amax_h);
            for (std::size_t j = 0; j < per_blk && (off + j) < vals.size(); ++j) {
                b.push_back(ref_f32_to_bf16_rne(vals[off + j]));
            }
            push_block(b);
        }
    };

    // 1. +0.0, -0.0, and mixed +0.0 / -0.0 blocks.
    push_block(std::vector<std::uint16_t>(block_size, 0x0000u));
    push_block(std::vector<std::uint16_t>(block_size, 0x8000u));
    {
        std::vector<std::uint16_t> mixed(block_size, 0x0000u);
        for (std::size_t i = 0; i < block_size; ++i) {
            mixed[i] = ((i & 1u) != 0u) ? 0x8000u : 0x0000u;
        }
        push_block(mixed);
    }

    if (mode == RoundingMode::Fp8E8m0) {
        // Exact floor boundaries: bf16 neighbors of 1e-4 (0x38D1 below, 0x38D2 above) and sub-floor.
        push_block({0x38D1u, 0xB8D1u, 0x0000u, 0x8000u});
        push_block({0x38D2u, 0xB8D2u, 0x0000u, 0x8000u});
        push_block({ref_f32_to_bf16_rne(std::ldexp(1.0f, -20)), ref_f32_to_bf16_rne(-std::ldexp(1.0f, -20))});
        // E4M3 midpoint ties-to-even (all 126 positive midpoints and negatives) at s = 1 and s = 2^-20.
        const auto& grid = ref_e4m3_pos_grid();
        std::vector<float> mids;
        mids.reserve(252u);
        for (std::size_t i = 0; i + 1u < grid.size(); ++i) {
            const float m = 0.5f * (grid[i] + grid[i + 1u]);
            mids.push_back(m);
            mids.push_back(-m);
        }
        // Negative tiny values that round to -0.0.
        mids.push_back(-std::ldexp(1.0f, -10));
        mids.push_back(-std::ldexp(1.0f, -11));
        mids.push_back(-std::ldexp(1.0f, -20));
        push_value_blocks(448.0f, mids);
        std::vector<float> scaled_mids;
        scaled_mids.reserve(mids.size());
        for (float v : mids) {
            scaled_mids.push_back(v * std::ldexp(1.0f, -20));
        }
        push_value_blocks(448.0f * std::ldexp(1.0f, -20), scaled_mids);
    } else if (mode == RoundingMode::Fp4E8m0) {
        // Exact floor 6 * 2^-126 and below it (including subnormal bf16).
        const float floor = 6.0f * std::ldexp(1.0f, -126);
        push_block({ref_f32_to_bf16_rne(floor), ref_f32_to_bf16_rne(-floor), 0x8000u});
        push_block({ref_f32_to_bf16_rne(0.5f * floor), ref_f32_to_bf16_rne(-0.25f * floor)});
        // E2M1 midpoint ties-to-even + negative rounding to -0.0 at multiple scales.
        const std::vector<float> mids = {
            0.25f,
            -0.25f,
            0.75f,
            -0.75f,
            1.25f,
            -1.25f,
            1.75f,
            -1.75f,
            2.5f,
            -2.5f,
            3.5f,
            -3.5f,
            5.0f,
            -5.0f,
            -0.1f,
            -std::ldexp(1.0f, -20),
        };
        for (float s : {1.0f, std::ldexp(1.0f, -100), std::ldexp(1.0f, 100)}) {
            std::vector<float> vals;
            vals.reserve(mids.size());
            for (float v : mids) {
                vals.push_back(v * s);
            }
            push_value_blocks(6.0f * s, vals);
        }
    } else {
        // Fp4E4m3: exact floor 6 * 2^-9 and below.
        const float floor = 6.0f * std::ldexp(1.0f, -9);
        push_block({ref_f32_to_bf16_rne(floor), ref_f32_to_bf16_rne(-floor), 0x8000u});
        push_block({ref_f32_to_bf16_rne(0.5f * floor), ref_f32_to_bf16_rne(-std::ldexp(1.0f, -20))});
        // Scale saturation at 448.0 (amax >= 6 * 448 = 2688, up to BF16 max 0x7F7F).
        push_block({ref_f32_to_bf16_rne(2688.0f), ref_f32_to_bf16_rne(-2688.0f), ref_f32_to_bf16_rne(1000.0f)});
        push_block({ref_f32_to_bf16_rne(4096.0f), ref_f32_to_bf16_rne(-4096.0f), ref_f32_to_bf16_rne(2000.0f)});
        push_block({0x7F7Fu, 0xFF7Fu, ref_f32_to_bf16_rne(1e20f), ref_f32_to_bf16_rne(-1e20f)});
        // Non-power-of-two E4M3 scales exercising exact IEEE F32 x / s division at E2M1 midpoints!
        const std::vector<float> mids = {
            0.25f,
            -0.25f,
            0.75f,
            -0.75f,
            1.25f,
            -1.25f,
            1.75f,
            -1.75f,
            2.5f,
            -2.5f,
            3.5f,
            -3.5f,
            5.0f,
            -5.0f,
            -0.1f,
        };
        for (float s : {1.0f, 1.125f, 0.8125f, 0.1875f, 1.875f, 3.0f, 104.0f}) {
            std::vector<float> vals;
            vals.reserve(mids.size());
            for (float v : mids) {
                vals.push_back(v * s);
            }
            push_value_blocks(6.0f * s, vals);
        }
        // Specific x / s vs x * (1.0f / s) discriminator block:
        // amax = 11.25f (BF16 0x4134) -> s = 11.25f / 6.0f = 1.875f (E4M3 0x3F).
        // x in {±2.34375f, ±4.6875f, ±9.375f} are BF16-exact (0x4016/0xC016, 0x4096/0xC096, 0x4116/0xC116):
        // exact IEEE F32 x / s = {±1.25, ±2.5, ±5.0} -> ties-to-even E2M1 codes {2, 10, 4, 12, 6, 14},
        // whereas x * (1.0f / 1.875f) = {±1.2500001, ±2.5000002, ±5.0000005} -> odd codes {3, 11, 5, 13, 7, 15}.
        push_value_blocks(11.25f, {2.34375f, -2.34375f, 4.6875f, -4.6875f, 9.375f, -9.375f});
    }

    // Deterministic pseudo-random blocks spanning wide exponents.
    std::uint64_t rng = 0x9E3779B97F4A7C15ull ^ static_cast<std::uint64_t>(mode);
    auto next_u32 = [&]() -> std::uint32_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return static_cast<std::uint32_t>((rng * 0x2545F4914F6CDD1Dull) >> 32);
    };
    const std::size_t rand_blocks = 17u;  // odd count exercises partial tail half-wave for block_size == 16
    for (std::size_t b = 0; b < rand_blocks; ++b) {
        std::vector<std::uint16_t> blk(block_size);
        const int base_exp = static_cast<int>(next_u32() % 61u) - 30;
        for (std::size_t i = 0; i < block_size; ++i) {
            const std::uint32_t r = next_u32();
            const float sign = ((r & 1u) != 0u) ? -1.0f : 1.0f;
            const int de = static_cast<int>((r >> 1) % 7u) - 3;
            const float mant = 1.0f + static_cast<float>((r >> 4) & 0x7Fu) / 128.0f;
            blk[i] = ref_f32_to_bf16_rne(sign * std::ldexp(mant, base_exp + de));
        }
        push_block(blk);
    }

    return blocks;
}

template <typename T>
void check_bitwise_equal(std::span<const T> got, std::span<const T> expected, const char* label) {
    REQUIRE(got.size() == expected.size());
    std::size_t mismatches = 0u;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] != expected[i]) {
            if (mismatches < 5u) {
                FAIL_CHECK(
                    label << " mismatch at index " << i << ": got=0x" << std::hex << static_cast<std::uint64_t>(got[i])
                          << " expected=0x" << static_cast<std::uint64_t>(expected[i]) << std::dec);
            }
            ++mismatches;
        }
    }
    CHECK(mismatches == 0u);
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("round_activations and quantize_activations match independent host IEEE F32 reference bitwise") {
        amiom::Device dev(0);

        struct ModeCase {
            RoundingMode mode;
            std::size_t block_size;
        };
        const ModeCase cases[] = {
            {RoundingMode::Fp8E8m0, 32u},
            {RoundingMode::Fp4E8m0, 32u},
            {RoundingMode::Fp4E4m3, 16u},
            // Exercise fallback 1-thread-per-block path and non-default block sizes too.
            {RoundingMode::Fp8E8m0, 64u},
            {RoundingMode::Fp8E8m0, 12u},
            {RoundingMode::Fp4E8m0, 8u},
            {RoundingMode::Fp4E4m3, 24u},
        };

        for (const ModeCase& mc : cases) {
            const std::vector<std::uint16_t> h_x = build_synthetic_edge_inputs(mc.mode, mc.block_size);
            const std::size_t total_blocks = h_x.size() / mc.block_size;
            const Shape shape{total_blocks, mc.block_size};
            const HostRoundingRef ref = ref_quantize_blocks(h_x, mc.mode, mc.block_size);

            const amiom::Tensor d_x =
                amiom::Tensor::from_vector(std::span<const std::uint16_t>{h_x}, shape, DataType::BF16, dev);

            // 1. Allocating round_activations.
            const amiom::Tensor d_y = amiom::ops::round_activations(d_x, mc.mode, mc.block_size);
            CHECK(d_y.shape() == shape);
            CHECK(d_y.dtype() == DataType::BF16);
            check_bitwise_equal<std::uint16_t>(d_y.to_vector<std::uint16_t>(), ref.y_bf16, "round_alloc");

            // 2. Preallocated out-of-place round_activations.
            amiom::Tensor d_y_pre = amiom::create_device_tensor(shape, DataType::BF16, dev);
            const std::size_t alloc_before_rt = dev.allocated_bytes();
            amiom::ops::round_activations(d_x, mc.mode, mc.block_size, d_y_pre);
            CHECK(dev.allocated_bytes() == alloc_before_rt);
            check_bitwise_equal<std::uint16_t>(d_y_pre.to_vector<std::uint16_t>(), ref.y_bf16, "round_prealloc");

            // 3. In-place round_activations (out aliases exact same x view).
            amiom::Tensor d_inplace =
                amiom::Tensor::from_vector(std::span<const std::uint16_t>{h_x}, shape, DataType::BF16, dev);
            const std::size_t alloc_before_ip = dev.allocated_bytes();
            amiom::ops::round_activations(d_inplace, mc.mode, mc.block_size, d_inplace);
            CHECK(dev.allocated_bytes() == alloc_before_ip);
            check_bitwise_equal<std::uint16_t>(d_inplace.to_vector<std::uint16_t>(), ref.y_bf16, "round_inplace");

            // 4. Allocating quantize_activations.
            const amiom::ops::QuantizedActivations q = amiom::ops::quantize_activations(d_x, mc.mode, mc.block_size);
            check_bitwise_equal<std::uint8_t>(q.codes.to_vector<std::uint8_t>(), ref.codes, "quant_alloc_codes");
            check_bitwise_equal<std::uint8_t>(q.scales.to_vector<std::uint8_t>(), ref.scales, "quant_alloc_scales");

            // 5. Preallocated quantize_activations.
            amiom::Tensor d_codes = amiom::create_device_tensor(q.codes.shape(), q.codes.dtype(), dev);
            amiom::Tensor d_scales = amiom::create_device_tensor(q.scales.shape(), q.scales.dtype(), dev);
            const std::size_t alloc_before_q = dev.allocated_bytes();
            amiom::ops::quantize_activations(d_x, mc.mode, mc.block_size, d_codes, d_scales);
            CHECK(dev.allocated_bytes() == alloc_before_q);
            check_bitwise_equal<std::uint8_t>(d_codes.to_vector<std::uint8_t>(), ref.codes, "quant_pre_codes");
            check_bitwise_equal<std::uint8_t>(d_scales.to_vector<std::uint8_t>(), ref.scales, "quant_pre_scales");
        }
    }

    TEST_CASE("Fp4E4m3 executes exact IEEE F32 x / s division rather than reciprocal multiply") {
        amiom::Device dev(0);

        constexpr float kAmax = 11.25f;
        constexpr float kScale = 1.875f;  // 11.25f / 6.0f, exact E4M3 0x3F
        constexpr std::array<float, 6> kVals = {2.34375f, -2.34375f, 4.6875f, -4.6875f, 9.375f, -9.375f};
        constexpr std::array<std::uint8_t, 6> kExactCodes = {2u, 10u, 4u, 12u, 6u, 14u};
        constexpr std::array<std::uint8_t, 6> kRecipCodes = {3u, 11u, 5u, 13u, 7u, 15u};

        // Guard that the test inputs genuinely discriminate exact division from x * (1.0f / s).
        volatile float inv_scale_v = 1.0f / kScale;
        const float inv_scale = inv_scale_v;
        for (std::size_t i = 0; i < kVals.size(); ++i) {
            const std::uint16_t bf = ref_f32_to_bf16_rne(kVals[i]);
            REQUIRE(ref_bf16_to_f32(bf) == kVals[i]);
            CHECK(ref_f32_to_e2m1(kVals[i] / kScale) == kExactCodes[i]);
            CHECK(ref_f32_to_e2m1(kVals[i] * inv_scale) == kRecipCodes[i]);
            CHECK(kExactCodes[i] != kRecipCodes[i]);
        }

        for (std::size_t bs : {std::size_t{16}, std::size_t{24}}) {
            std::vector<std::uint16_t> h_x(bs, 0x0000u);
            h_x[0] = ref_f32_to_bf16_rne(kAmax);
            for (std::size_t i = 0; i < kVals.size(); ++i) {
                h_x[1u + i] = ref_f32_to_bf16_rne(kVals[i]);
            }

            const amiom::Tensor d_x =
                amiom::Tensor::from_vector(std::span<const std::uint16_t>{h_x}, Shape{1, bs}, DataType::BF16, dev);
            const amiom::ops::QuantizedActivations q = amiom::ops::quantize_activations(d_x, RoundingMode::Fp4E4m3, bs);
            const std::vector<std::uint8_t> got_codes = q.codes.to_vector<std::uint8_t>();
            const std::vector<std::uint8_t> got_scales = q.scales.to_vector<std::uint8_t>();

            REQUIRE(got_scales.size() == 1u);
            CHECK(got_scales[0] == 0x3Fu);
            for (std::size_t i = 0; i < kVals.size(); ++i) {
                const std::size_t elem = 1u + i;
                const std::uint8_t packed = got_codes[elem / 2u];
                const std::uint8_t nib = ((elem & 1u) == 0u) ? (packed & 0x0Fu) : ((packed >> 4) & 0x0Fu);
                CHECK(nib == kExactCodes[i]);
            }
        }
    }

    TEST_CASE("round_activations and quantize_activations handle zero-row tensors and rank-3 shapes") {
        amiom::Device dev(0);

        // Zero-row tensor: [0, 64]
        for (RoundingMode mode : {RoundingMode::Fp8E8m0, RoundingMode::Fp4E8m0, RoundingMode::Fp4E4m3}) {
            const std::size_t bs = default_block_size(mode);
            const amiom::Tensor d_empty = amiom::create_device_tensor(Shape{0, 64}, DataType::BF16, dev);
            const amiom::Tensor d_y = amiom::ops::round_activations(d_empty, mode, bs);
            CHECK(d_y.shape() == Shape{0, 64});
            CHECK(d_y.byte_size() == 0u);
            const auto q = amiom::ops::quantize_activations(d_empty, mode, bs);
            CHECK(q.codes.byte_size() == 0u);
            CHECK(q.scales.byte_size() == 0u);
        }

        // Rank-3 tensor: [2, 3, 64]
        const std::vector<std::uint16_t> h_x = build_synthetic_edge_inputs(RoundingMode::Fp4E4m3, 16u);
        std::vector<std::uint16_t> h_3d(h_x.begin(), h_x.begin() + std::ptrdiff_t{2} * 3 * 64);
        const HostRoundingRef ref = ref_quantize_blocks(h_3d, RoundingMode::Fp4E4m3, 16u);
        const amiom::Tensor d_x =
            amiom::Tensor::from_vector(std::span<const std::uint16_t>{h_3d}, Shape{2, 3, 64}, DataType::BF16, dev);
        const auto q = amiom::ops::quantize_activations(d_x, RoundingMode::Fp4E4m3, 16u);
        CHECK(q.codes.shape() == Shape{2, 3, 32});
        CHECK(q.scales.shape() == Shape{2, 3, 4});
        check_bitwise_equal<std::uint8_t>(q.codes.to_vector<std::uint8_t>(), ref.codes, "rank3_codes");
        check_bitwise_equal<std::uint8_t>(q.scales.to_vector<std::uint8_t>(), ref.scales, "rank3_scales");
    }

    TEST_CASE(
        "round_activations and quantize_activations support non-zero-offset Tensor::view slices without corrupting "
        "guards") {
        amiom::Device dev(0);

        for (RoundingMode mode : {RoundingMode::Fp8E8m0, RoundingMode::Fp4E8m0, RoundingMode::Fp4E4m3}) {
            const std::size_t bs = default_block_size(mode);
            const std::size_t rows = 5u;
            const std::size_t cols = 64u;
            const Shape sx{rows, cols};

            std::vector<std::uint16_t> full_edges = build_synthetic_edge_inputs(mode, bs);
            std::vector<std::uint16_t> h_x(full_edges.begin(), full_edges.begin() + rows * cols);
            const HostRoundingRef ref = ref_quantize_blocks(h_x, mode, bs);

            // Place x at byte_offset = 2 (2-byte aligned, NOT 4-byte aligned!),
            // round_out at byte_offset = 2 + x_bytes + 6 (also 2-byte aligned, not 4-byte aligned!),
            // codes_out at odd 1-byte offset, scales_out at odd 1-byte offset inside one backing U8 buffer!
            const std::size_t x_bytes = h_x.size() * 2u;
            const std::size_t x_off = 2u;
            const std::size_t y_off = x_off + x_bytes + 6u;  // 2-byte aligned, mod 4 == 2
            const std::size_t c_off = y_off + x_bytes + 5u;  // odd 1-byte offset!
            const std::size_t s_off = c_off + ref.codes.size() + 7u;
            const std::size_t total_bytes = s_off + ref.scales.size() + 16u;

            constexpr std::uint8_t kGuard = 0xA5u;
            std::vector<std::uint8_t> backing(total_bytes, kGuard);
            std::copy_n(reinterpret_cast<const std::uint8_t*>(h_x.data()), x_bytes, backing.data() + x_off);

            const amiom::Tensor parent = amiom::Tensor::from_vector(
                std::span<const std::uint8_t>{backing}, Shape{total_bytes}, DataType::U8, dev);

            const amiom::Tensor view_x = parent.view(x_off, sx, DataType::BF16);
            amiom::Tensor view_y = parent.view(y_off, sx, DataType::BF16);
            const DataType c_dt = (mode == RoundingMode::Fp8E8m0) ? DataType::F8_E4M3 : DataType::U8;
            const DataType s_dt = (mode == RoundingMode::Fp4E4m3) ? DataType::F8_E4M3 : DataType::U8;
            const Shape sc{rows, (mode == RoundingMode::Fp8E8m0) ? cols : (cols / 2u)};
            const Shape ss{rows, cols / bs};
            amiom::Tensor view_c = parent.view(c_off, sc, c_dt);
            amiom::Tensor view_s = parent.view(s_off, ss, s_dt);

            const std::size_t alloc_before = dev.allocated_bytes();
            amiom::ops::round_activations(view_x, mode, bs, view_y);
            amiom::ops::quantize_activations(view_x, mode, bs, view_c, view_s);
            CHECK(dev.allocated_bytes() == alloc_before);

            const std::vector<std::uint8_t> got = parent.to_vector<std::uint8_t>();
            // Verify outputs bitwise.
            std::vector<std::uint16_t> got_y(h_x.size());
            std::copy_n(got.data() + y_off, x_bytes, reinterpret_cast<std::uint8_t*>(got_y.data()));
            check_bitwise_equal<std::uint16_t>(got_y, ref.y_bf16, "view_y");
            check_bitwise_equal<std::uint8_t>(
                std::span<const std::uint8_t>{got.data() + c_off, ref.codes.size()}, ref.codes, "view_codes");
            check_bitwise_equal<std::uint8_t>(
                std::span<const std::uint8_t>{got.data() + s_off, ref.scales.size()}, ref.scales, "view_scales");

            // Verify all guard bytes untouched.
            auto check_guard = [&](std::size_t begin, std::size_t end) {
                for (std::size_t i = begin; i < end; ++i) {
                    CHECK(got[i] == kGuard);
                }
            };
            check_guard(0u, x_off);
            check_guard(x_off + x_bytes, y_off);
            check_guard(y_off + x_bytes, c_off);
            check_guard(c_off + ref.codes.size(), s_off);
            check_guard(s_off + ref.scales.size(), total_bytes);
        }
    }

    TEST_CASE(
        "round_activations and quantize_activations capture and replay in amiom::Graph with zero allocs and untouched "
        "pad rows") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);

        constexpr std::size_t kActiveRows = 4u;
        constexpr std::size_t kPadRows = 2u;
        constexpr std::size_t kCols = 64u;
        constexpr std::uint8_t kPoisonByte = 0x5Au;
        constexpr std::uint16_t kPoisonBf16 = 0x5A5Au;

        for (RoundingMode mode : {RoundingMode::Fp8E8m0, RoundingMode::Fp4E8m0, RoundingMode::Fp4E4m3}) {
            const std::size_t bs = default_block_size(mode);
            const DataType c_dt = (mode == RoundingMode::Fp8E8m0) ? DataType::F8_E4M3 : DataType::U8;
            const DataType s_dt = (mode == RoundingMode::Fp4E4m3) ? DataType::F8_E4M3 : DataType::U8;
            const std::size_t code_cols = (mode == RoundingMode::Fp8E8m0) ? kCols : (kCols / 2u);
            const std::size_t scale_cols = kCols / bs;

            // Backing buffers hold kActiveRows + kPadRows; captured ops run on the active prefix view only.
            amiom::Tensor x_full =
                amiom::create_device_tensor(Shape{kActiveRows + kPadRows, kCols}, DataType::BF16, dev);
            amiom::Tensor y_full =
                amiom::create_device_tensor(Shape{kActiveRows + kPadRows, kCols}, DataType::BF16, dev);
            amiom::Tensor c_full = amiom::create_device_tensor(Shape{kActiveRows + kPadRows, code_cols}, c_dt, dev);
            amiom::Tensor s_full = amiom::create_device_tensor(Shape{kActiveRows + kPadRows, scale_cols}, s_dt, dev);

            const amiom::Tensor x_act = x_full.view(0u, Shape{kActiveRows, kCols}, DataType::BF16);
            amiom::Tensor y_act = y_full.view(0u, Shape{kActiveRows, kCols}, DataType::BF16);
            amiom::Tensor c_act = c_full.view(0u, Shape{kActiveRows, code_cols}, c_dt);
            amiom::Tensor s_act = s_full.view(0u, Shape{kActiveRows, scale_cols}, s_dt);

            const std::vector<std::uint16_t> y_poison((kActiveRows + kPadRows) * kCols, kPoisonBf16);
            const std::vector<std::uint8_t> c_poison((kActiveRows + kPadRows) * code_cols, kPoisonByte);
            const std::vector<std::uint8_t> s_poison((kActiveRows + kPadRows) * scale_cols, kPoisonByte);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{y_poison}), y_full);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint8_t>{c_poison}), c_full);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint8_t>{s_poison}), s_full);
            stream.synchronize();

            const std::size_t alloc_baseline = dev.allocated_bytes();
            amiom::Graph graph(dev);
            graph.begin_capture(stream);
            amiom::ops::round_activations(x_act, mode, bs, y_act, &stream);
            amiom::ops::quantize_activations(x_act, mode, bs, c_act, s_act, &stream);
            graph.end_capture(stream);
            CHECK(graph.is_captured());
            CHECK(dev.allocated_bytes() == alloc_baseline);

            for (int round = 0; round < 3; ++round) {
                std::vector<std::uint16_t> h_x_full((kActiveRows + kPadRows) * kCols, kPoisonBf16);
                for (std::size_t i = 0; i < kActiveRows * kCols; ++i) {
                    const float val =
                        static_cast<float>(
                            (static_cast<int>((i * 37u + static_cast<std::size_t>(round) * 101u) % 201u) - 100)) *
                        std::ldexp(1.0f, (round - 1) * 3);
                    h_x_full[i] = ref_f32_to_bf16_rne(val);
                }
                const HostRoundingRef ref =
                    ref_quantize_blocks(std::span<const std::uint16_t>{h_x_full.data(), kActiveRows * kCols}, mode, bs);

                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{h_x_full}), x_full);
                graph.replay(stream);
                stream.synchronize();
                CHECK(dev.allocated_bytes() == alloc_baseline);

                const std::vector<std::uint16_t> got_y = y_full.to_vector<std::uint16_t>(&stream);
                const std::vector<std::uint8_t> got_c = c_full.to_vector<std::uint8_t>(&stream);
                const std::vector<std::uint8_t> got_s = s_full.to_vector<std::uint8_t>(&stream);

                check_bitwise_equal<std::uint16_t>(
                    std::span<const std::uint16_t>{got_y.data(), kActiveRows * kCols}, ref.y_bf16, "graph_y");
                check_bitwise_equal<std::uint8_t>(
                    std::span<const std::uint8_t>{got_c.data(), kActiveRows * code_cols}, ref.codes, "graph_c");
                check_bitwise_equal<std::uint8_t>(
                    std::span<const std::uint8_t>{got_s.data(), kActiveRows * scale_cols}, ref.scales, "graph_s");

                // Poisoned pad rows must remain completely untouched.
                for (std::size_t i = kActiveRows * kCols; i < got_y.size(); ++i) {
                    CHECK(got_y[i] == kPoisonBf16);
                }
                for (std::size_t i = kActiveRows * code_cols; i < got_c.size(); ++i) {
                    CHECK(got_c[i] == kPoisonByte);
                }
                for (std::size_t i = kActiveRows * scale_cols; i < got_s.size(); ++i) {
                    CHECK(got_s[i] == kPoisonByte);
                }
            }
        }
    }

    TEST_CASE("compact KV row packers match host reference bitwise across 528B, 68B, and 288B layouts") {
        amiom::Device dev(0);

        auto run_pack_alloc = [](const amiom::Tensor& x, CompactKvKind kind) -> amiom::Tensor {
            switch (kind) {
                case CompactKvKind::SwaKvFp8: return amiom::ops::pack_swa_kv_rows(x);
                case CompactKvKind::IndexKFp4: return amiom::ops::pack_index_k_rows(x);
                case CompactKvKind::CompressedKvFp4: return amiom::ops::pack_compressed_kv_rows(x);
            }
            throw std::logic_error("unreachable");
        };

        auto run_pack_prealloc = [](const amiom::Tensor& x, amiom::Tensor& out, CompactKvKind kind, amiom::Stream* s) {
            switch (kind) {
                case CompactKvKind::SwaKvFp8: amiom::ops::pack_swa_kv_rows(x, out, s); break;
                case CompactKvKind::IndexKFp4: amiom::ops::pack_index_k_rows(x, out, s); break;
                case CompactKvKind::CompressedKvFp4: amiom::ops::pack_compressed_kv_rows(x, out, s); break;
            }
        };

        for (CompactKvKind kind : {CompactKvKind::SwaKvFp8, CompactKvKind::IndexKFp4, CompactKvKind::CompressedKvFp4}) {
            const auto layout = compact_kv_layout(kind);
            // Odd row count (7 rows) exercises non-16-byte-aligned row starts for 68 B index K.
            constexpr std::size_t kRows = 7u;
            std::vector<std::uint16_t> edge = build_synthetic_edge_inputs(layout.mode, layout.block_size);
            std::vector<std::uint16_t> h_x(kRows * layout.in_cols);
            for (std::size_t i = 0; i < h_x.size(); ++i) {
                h_x[i] = edge[i % edge.size()];
            }
            const std::vector<std::uint8_t> expected = ref_pack_kv(h_x, kRows, kind);

            const amiom::Tensor d_x = amiom::Tensor::from_vector(
                std::span<const std::uint16_t>{h_x}, Shape{kRows, layout.in_cols}, DataType::BF16, dev);

            // Allocating overload.
            const amiom::Tensor d_alloc = run_pack_alloc(d_x, kind);
            CHECK(d_alloc.shape() == Shape{kRows, layout.out_row_bytes});
            CHECK(d_alloc.dtype() == DataType::U8);
            check_bitwise_equal<std::uint8_t>(d_alloc.to_vector<std::uint8_t>(), expected, "pack_kv_alloc");

            // Preallocated overload.
            amiom::Tensor d_pre = amiom::create_device_tensor(Shape{kRows, layout.out_row_bytes}, DataType::U8, dev);
            const std::size_t alloc_before = dev.allocated_bytes();
            run_pack_prealloc(d_x, d_pre, kind, nullptr);
            CHECK(dev.allocated_bytes() == alloc_before);
            check_bitwise_equal<std::uint8_t>(d_pre.to_vector<std::uint8_t>(), expected, "pack_kv_prealloc");

            // Zero-row input.
            const amiom::Tensor d_empty = amiom::create_device_tensor(Shape{0, layout.in_cols}, DataType::BF16, dev);
            const amiom::Tensor d_empty_out = run_pack_alloc(d_empty, kind);
            CHECK(d_empty_out.shape() == Shape{0, layout.out_row_bytes});
            CHECK(d_empty_out.byte_size() == 0u);

            // Non-zero-offset Tensor::view(): x at byte_offset=2, out at byte_offset=layout.out_row_bytes
            // (68 B for index K, 4-byte aligned and NOT 8/16-byte aligned!).
            const std::size_t x_bytes = h_x.size() * 2u;
            const std::size_t x_off = 2u;
            const std::size_t out_off = ((x_off + x_bytes + 8u + 3u) / 4u) * 4u + layout.out_row_bytes;
            const std::size_t total_bytes = out_off + expected.size() + 16u;
            constexpr std::uint8_t kGuard = 0xC3u;
            std::vector<std::uint8_t> backing(total_bytes, kGuard);
            std::copy_n(reinterpret_cast<const std::uint8_t*>(h_x.data()), x_bytes, backing.data() + x_off);

            const amiom::Tensor parent = amiom::Tensor::from_vector(
                std::span<const std::uint8_t>{backing}, Shape{total_bytes}, DataType::U8, dev);
            const amiom::Tensor view_x = parent.view(x_off, Shape{kRows, layout.in_cols}, DataType::BF16);
            amiom::Tensor view_out = parent.view(out_off, Shape{kRows, layout.out_row_bytes}, DataType::U8);

            const std::size_t view_alloc_before = dev.allocated_bytes();
            run_pack_prealloc(view_x, view_out, kind, nullptr);
            CHECK(dev.allocated_bytes() == view_alloc_before);

            const std::vector<std::uint8_t> got_backing = parent.to_vector<std::uint8_t>();
            check_bitwise_equal<std::uint8_t>(
                std::span<const std::uint8_t>{got_backing.data() + out_off, expected.size()}, expected, "pack_kv_view");
            for (std::size_t i = 0; i < x_off; ++i) {
                CHECK(got_backing[i] == kGuard);
            }
            for (std::size_t i = x_off + x_bytes; i < out_off; ++i) {
                CHECK(got_backing[i] == kGuard);
            }
            for (std::size_t i = out_off + expected.size(); i < total_bytes; ++i) {
                CHECK(got_backing[i] == kGuard);
            }
        }
    }

    TEST_CASE("compact KV row packers capture and replay in amiom::Graph with zero allocs and untouched pad rows") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);

        constexpr std::size_t kActiveRows = 5u;
        constexpr std::size_t kPadRows = 3u;
        constexpr std::uint8_t kPoisonByte = 0x3Cu;
        constexpr std::uint16_t kPoisonBf16 = 0x3C3Cu;

        for (CompactKvKind kind : {CompactKvKind::SwaKvFp8, CompactKvKind::IndexKFp4, CompactKvKind::CompressedKvFp4}) {
            const auto layout = compact_kv_layout(kind);
            amiom::Tensor x_full =
                amiom::create_device_tensor(Shape{kActiveRows + kPadRows, layout.in_cols}, DataType::BF16, dev);
            amiom::Tensor out_full =
                amiom::create_device_tensor(Shape{kActiveRows + kPadRows, layout.out_row_bytes}, DataType::U8, dev);

            const amiom::Tensor x_act = x_full.view(0u, Shape{kActiveRows, layout.in_cols}, DataType::BF16);
            amiom::Tensor out_act = out_full.view(0u, Shape{kActiveRows, layout.out_row_bytes}, DataType::U8);

            const std::vector<std::uint8_t> out_poison((kActiveRows + kPadRows) * layout.out_row_bytes, kPoisonByte);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint8_t>{out_poison}), out_full);
            stream.synchronize();

            const std::size_t alloc_baseline = dev.allocated_bytes();
            amiom::Graph graph(dev);
            graph.begin_capture(stream);
            switch (kind) {
                case CompactKvKind::SwaKvFp8: amiom::ops::pack_swa_kv_rows(x_act, out_act, &stream); break;
                case CompactKvKind::IndexKFp4: amiom::ops::pack_index_k_rows(x_act, out_act, &stream); break;
                case CompactKvKind::CompressedKvFp4:
                    amiom::ops::pack_compressed_kv_rows(x_act, out_act, &stream);
                    break;
            }
            graph.end_capture(stream);
            CHECK(graph.is_captured());
            CHECK(dev.allocated_bytes() == alloc_baseline);

            for (int round = 0; round < 3; ++round) {
                std::vector<std::uint16_t> h_x_full((kActiveRows + kPadRows) * layout.in_cols, kPoisonBf16);
                for (std::size_t i = 0; i < kActiveRows * layout.in_cols; ++i) {
                    const float val =
                        static_cast<float>(
                            (static_cast<int>((i * 53u + static_cast<std::size_t>(round) * 131u) % 257u) - 128)) *
                        std::ldexp(1.0f, round - 2);
                    h_x_full[i] = ref_f32_to_bf16_rne(val);
                }
                const std::vector<std::uint8_t> expected = ref_pack_kv(
                    std::span<const std::uint16_t>{h_x_full.data(), kActiveRows * layout.in_cols}, kActiveRows, kind);

                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{h_x_full}), x_full);
                graph.replay(stream);
                stream.synchronize();
                CHECK(dev.allocated_bytes() == alloc_baseline);

                const std::vector<std::uint8_t> got = out_full.to_vector<std::uint8_t>(&stream);
                check_bitwise_equal<std::uint8_t>(
                    std::span<const std::uint8_t>{got.data(), kActiveRows * layout.out_row_bytes},
                    expected,
                    "graph_pack_kv");
                for (std::size_t i = kActiveRows * layout.out_row_bytes; i < got.size(); ++i) {
                    CHECK(got[i] == kPoisonByte);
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

float decode_ue8m0_to_f32(std::uint8_t byte) { return std::bit_cast<float>(static_cast<std::uint32_t>(byte) << 23); }

}  // namespace

TEST_SUITE("device_golden") {
    TEST_CASE("rounding ops match REFDATA-1017 golden safetensors 100% bitwise across all three modes") {
        const char* data_dir_env = std::getenv("AMIOM_DATA_DIR");
        REQUIRE(data_dir_env != nullptr);
        REQUIRE(std::string(data_dir_env).size() > 0u);
        const std::filesystem::path rounding_dir =
            std::filesystem::path(data_dir_env) / "refdata" / "kernels" / "rounding";

        amiom::Device dev(0);

        struct GoldenCase {
            const char* filename;
            RoundingMode mode;
            std::size_t block_size;
            std::size_t expected_rows;
            CompactKvKind kv_kind;
        };
        const GoldenCase cases[] = {
            {"fp8_e8m0_32.safetensors", RoundingMode::Fp8E8m0, 32u, 2077u, CompactKvKind::SwaKvFp8},
            {"fp4_e8m0_32.safetensors", RoundingMode::Fp4E8m0, 32u, 2096u, CompactKvKind::IndexKFp4},
            {"fp4_e4m3_16.safetensors", RoundingMode::Fp4E4m3, 16u, 2055u, CompactKvKind::CompressedKvFp4},
        };

        for (const GoldenCase& gc : cases) {
            CAPTURE(gc.filename);
            const SafetensorsFile sf = SafetensorsFile::load(rounding_dir / gc.filename);

            REQUIRE(sf.dtype("x") == "BF16");
            REQUIRE(sf.dtype("y") == "BF16");
            REQUIRE(sf.dtype("scale") == "F32");
            REQUIRE(sf.dtype("code") == "U8");

            const std::vector<std::size_t> x_shape = sf.shape("x");
            REQUIRE(x_shape == std::vector<std::size_t>{gc.expected_rows, 512u});
            REQUIRE(sf.shape("y") == x_shape);
            REQUIRE(sf.shape("code") == x_shape);
            REQUIRE(sf.shape("scale") == std::vector<std::size_t>{gc.expected_rows, 512u / gc.block_size});

            const std::vector<std::uint16_t> h_x = sf.read<std::uint16_t>("x");
            const std::vector<std::uint16_t> golden_y = sf.read<std::uint16_t>("y");
            const std::vector<float> golden_scale = sf.read<float>("scale");
            const std::vector<std::uint8_t> golden_code = sf.read<std::uint8_t>("code");

            const Shape sx{gc.expected_rows, 512u};
            const amiom::Tensor d_x =
                amiom::Tensor::from_vector(std::span<const std::uint16_t>{h_x}, sx, DataType::BF16, dev);

            // 1. Out-of-place round_activations: 100% bitwise on y.
            const amiom::Tensor d_y = amiom::ops::round_activations(d_x, gc.mode, gc.block_size);
            check_bitwise_equal<std::uint16_t>(d_y.to_vector<std::uint16_t>(), golden_y, "golden_y_oop");

            // 2. In-place round_activations: 100% bitwise on y.
            amiom::Tensor d_ip =
                amiom::Tensor::from_vector(std::span<const std::uint16_t>{h_x}, sx, DataType::BF16, dev);
            amiom::ops::round_activations(d_ip, gc.mode, gc.block_size, d_ip);
            check_bitwise_equal<std::uint16_t>(d_ip.to_vector<std::uint16_t>(), golden_y, "golden_y_inplace");

            // 3. quantize_activations: 100% bitwise on unpacked code and decoded F32 scale.
            const amiom::ops::QuantizedActivations q = amiom::ops::quantize_activations(d_x, gc.mode, gc.block_size);
            const std::vector<std::uint8_t> got_codes_raw = q.codes.to_vector<std::uint8_t>();
            const std::vector<std::uint8_t> got_scales_raw = q.scales.to_vector<std::uint8_t>();

            if (gc.mode == RoundingMode::Fp8E8m0) {
                check_bitwise_equal<std::uint8_t>(got_codes_raw, golden_code, "golden_code_fp8");
            } else {
                REQUIRE(got_codes_raw.size() * 2u == golden_code.size());
                std::vector<std::uint8_t> unpacked(golden_code.size());
                for (std::size_t i = 0; i < got_codes_raw.size(); ++i) {
                    unpacked[2u * i] = static_cast<std::uint8_t>(got_codes_raw[i] & 0x0Fu);
                    unpacked[2u * i + 1u] = static_cast<std::uint8_t>((got_codes_raw[i] >> 4) & 0x0Fu);
                }
                check_bitwise_equal<std::uint8_t>(unpacked, golden_code, "golden_code_fp4");
            }

            REQUIRE(got_scales_raw.size() == golden_scale.size());
            std::vector<std::uint32_t> got_scale_bits(got_scales_raw.size());
            std::vector<std::uint32_t> golden_scale_bits(golden_scale.size());
            for (std::size_t i = 0; i < got_scales_raw.size(); ++i) {
                const float decoded = (gc.mode == RoundingMode::Fp4E4m3) ? ref_e4m3_to_f32(got_scales_raw[i])
                                                                         : decode_ue8m0_to_f32(got_scales_raw[i]);
                got_scale_bits[i] = std::bit_cast<std::uint32_t>(decoded);
                golden_scale_bits[i] = std::bit_cast<std::uint32_t>(golden_scale[i]);
            }
            check_bitwise_equal<std::uint32_t>(got_scale_bits, golden_scale_bits, "golden_scale_f32");

            // 4. Compact KV packer cross-check on the full golden rows.
            const auto layout = compact_kv_layout(gc.kv_kind);
            const std::size_t kv_rows = (gc.expected_rows * 512u) / layout.in_cols;
            const amiom::Tensor d_x_kv = d_x.view(0u, Shape{kv_rows, layout.in_cols}, DataType::BF16);
            amiom::Tensor d_packed;
            switch (gc.kv_kind) {
                case CompactKvKind::SwaKvFp8: d_packed = amiom::ops::pack_swa_kv_rows(d_x_kv); break;
                case CompactKvKind::IndexKFp4: d_packed = amiom::ops::pack_index_k_rows(d_x_kv); break;
                case CompactKvKind::CompressedKvFp4: d_packed = amiom::ops::pack_compressed_kv_rows(d_x_kv); break;
            }
            const std::vector<std::uint8_t> packed = d_packed.to_vector<std::uint8_t>();
            REQUIRE(packed.size() == kv_rows * layout.out_row_bytes);

            std::vector<std::uint8_t> kv_codes(got_codes_raw.size());
            std::vector<std::uint8_t> kv_scales(got_scales_raw.size());
            for (std::size_t r = 0; r < kv_rows; ++r) {
                const std::uint8_t* src = packed.data() + r * layout.out_row_bytes;
                std::copy_n(src, layout.code_bytes, kv_codes.data() + r * layout.code_bytes);
                std::copy_n(src + layout.code_bytes, layout.scale_bytes, kv_scales.data() + r * layout.scale_bytes);
            }
            check_bitwise_equal<std::uint8_t>(kv_codes, got_codes_raw, "golden_kv_codes");
            check_bitwise_equal<std::uint8_t>(kv_scales, got_scales_raw, "golden_kv_scales");
        }
    }

}  // TEST_SUITE("device_golden")
