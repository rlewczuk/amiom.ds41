// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/graph.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/index_candidates.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/index_candidates/index_candidates_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::kDefaultCandidateBlockSize;
using amiom::ops::kDefaultCandidateTopkBlocks;
using amiom::ops::detail::ApplyMaskDims;
using amiom::ops::detail::compute_mask_launch_config;
using amiom::ops::detail::compute_mask_words;
using amiom::ops::detail::compute_num_blocks;
using amiom::ops::detail::compute_select_launch_config;
using amiom::ops::detail::IndexCandidateTensorMeta;
using amiom::ops::detail::kFillNeg1BlockSize;
using amiom::ops::detail::kMaskBlockSize;
using amiom::ops::detail::kMaxCandidateGridX;
using amiom::ops::detail::kMaxCandidateGridY;
using amiom::ops::detail::kSelectBlockSize;
using amiom::ops::detail::kSelectKeyCacheCap;
using amiom::ops::detail::MaskLaunchConfig;
using amiom::ops::detail::SelectCandidateDims;
using amiom::ops::detail::SelectKernelPath;
using amiom::ops::detail::SelectLaunchConfig;
using amiom::ops::detail::validate_apply_candidate_mask_inputs;
using amiom::ops::detail::validate_select_candidate_blocks_inputs;

IndexCandidateTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer = nullptr,
    std::size_t byte_offset = 0u,
    std::size_t byte_size = 0u,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    return IndexCandidateTensorMeta{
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
    TEST_CASE("compute_num_blocks and compute_mask_words handle boundaries and avoid overflow") {
        CHECK(kDefaultCandidateBlockSize == 8u);
        CHECK(kDefaultCandidateTopkBlocks == 2048u);

        CHECK_THROWS_AS((void)compute_num_blocks(0u, 0u, false), std::invalid_argument);
        CHECK_THROWS_AS((void)compute_num_blocks(16u, 0u, false), std::invalid_argument);
        CHECK_THROWS_AS((void)compute_num_blocks(16u, 0u, true), std::invalid_argument);

        CHECK(compute_num_blocks(0u, 8u, false) == 0u);
        CHECK(compute_num_blocks(1u, 8u, false) == 1u);
        CHECK(compute_num_blocks(8u, 8u, false) == 1u);
        CHECK(compute_num_blocks(9u, 8u, false) == 2u);
        CHECK(compute_num_blocks(13u, 8u, false) == 2u);
        CHECK(compute_num_blocks(131072u, 8u, false) == 16384u);
        CHECK(compute_num_blocks(13u, 1u, false) == 13u);
        CHECK(compute_num_blocks(17u, 16u, false) == 2u);

        CHECK(compute_num_blocks(0u, 8u, true) == 0u);
        CHECK(compute_num_blocks(13u, 8u, true) == 13u);
        CHECK(compute_num_blocks(16384u, 8u, true) == 16384u);

        // Overflow-safe ceiling for SIZE_MAX.
        const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
        CHECK(compute_num_blocks(max_sz, 8u, false) == (max_sz / 8u) + 1u);
        CHECK(compute_num_blocks(max_sz, 1u, false) == max_sz);
        CHECK(compute_num_blocks(max_sz, 8u, true) == max_sz);

        CHECK(compute_mask_words(0u) == 0u);
        CHECK(compute_mask_words(1u) == 1u);
        CHECK(compute_mask_words(31u) == 1u);
        CHECK(compute_mask_words(32u) == 1u);
        CHECK(compute_mask_words(33u) == 2u);
        CHECK(compute_mask_words(64u) == 2u);
        CHECK(compute_mask_words(2048u) == 64u);
        CHECK(compute_mask_words(16384u) == 512u);
        CHECK(compute_mask_words(max_sz) == (max_sz / 32u) + 1u);
    }

    TEST_CASE("compute_select_launch_config selects path, LDS cache, grid bounds, and decode-only NT gating") {
        // M == 0 -> Noop.
        CHECK(
            compute_select_launch_config(0u, 64u, 2048u, false) ==
            SelectLaunchConfig{SelectKernelPath::Noop, 0u, 0u, false, false});
        CHECK(
            compute_select_launch_config(0u, 0u, 2048u, true) ==
            SelectLaunchConfig{SelectKernelPath::Noop, 0u, 0u, false, false});

        // M > 0, num_blocks == 0 -> Noop without top_blocks_out, FillNeg1Only with top_blocks_out.
        CHECK(
            compute_select_launch_config(4u, 0u, 2048u, false) ==
            SelectLaunchConfig{SelectKernelPath::Noop, 0u, 0u, false, false});
        CHECK(
            compute_select_launch_config(1u, 0u, 64u, true) ==
            SelectLaunchConfig{SelectKernelPath::FillNeg1Only, 1u, kFillNeg1BlockSize, false, false});
        CHECK(
            compute_select_launch_config(4u, 0u, 2048u, true) ==
            SelectLaunchConfig{SelectKernelPath::FillNeg1Only, 32u, kFillNeg1BlockSize, false, false});

        // Fast path: num_blocks <= topk_blocks.
        CHECK(
            compute_select_launch_config(1u, 2048u, 2048u, false) ==
            SelectLaunchConfig{SelectKernelPath::Fast, 1u, kSelectBlockSize, true, false});
        CHECK(
            compute_select_launch_config(7u, 100u, 2048u, true) ==
            SelectLaunchConfig{SelectKernelPath::Fast, 7u, kSelectBlockSize, false, false});

        // Radix path: num_blocks > topk_blocks, LDS cache iff num_blocks <= 4096.
        CHECK(
            compute_select_launch_config(1u, kSelectKeyCacheCap, 2048u, false) ==
            SelectLaunchConfig{SelectKernelPath::Radix, 1u, kSelectBlockSize, true, true});
        CHECK(
            compute_select_launch_config(1u, kSelectKeyCacheCap + 1u, 2048u, false) ==
            SelectLaunchConfig{SelectKernelPath::Radix, 1u, kSelectBlockSize, true, false});
        CHECK(
            compute_select_launch_config(32u, 16384u, 2048u, true) ==
            SelectLaunchConfig{SelectKernelPath::Radix, 32u, kSelectBlockSize, false, false});

        // Grid X cap at kMaxCandidateGridX.
        CHECK(
            compute_select_launch_config(static_cast<std::size_t>(kMaxCandidateGridX) + 5u, 64u, 16u, false) ==
            SelectLaunchConfig{SelectKernelPath::Radix, kMaxCandidateGridX, kSelectBlockSize, false, true});
    }

    TEST_CASE("compute_mask_launch_config sets 2D grid, block size, and decode-only NT gating") {
        CHECK(compute_mask_launch_config(0u, 128u, DataType::F32, 8u) == MaskLaunchConfig{0u, 0u, 0u, false});
        CHECK(compute_mask_launch_config(4u, 0u, DataType::BF16, 8u) == MaskLaunchConfig{0u, 0u, 0u, false});

        // M == 1, C == 131072, BF16, B == 8 -> 16384 u32x4 chunks / 256 = 64 blocks, decode NT = true.
        CHECK(
            compute_mask_launch_config(1u, 131072u, DataType::BF16, 8u) ==
            MaskLaunchConfig{64u, 1u, kMaskBlockSize, true});
        // M == 1, C == 131072, F32, B == 8 -> 32768 u32x4 chunks / 256 = 128 blocks, decode NT = true.
        CHECK(
            compute_mask_launch_config(1u, 131072u, DataType::F32, 8u) ==
            MaskLaunchConfig{128u, 1u, kMaskBlockSize, true});
        // M > 1 -> decode NT = false.
        CHECK(
            compute_mask_launch_config(8u, 131072u, DataType::BF16, 8u) ==
            MaskLaunchConfig{64u, 8u, kMaskBlockSize, false});
        // Non-vectorizable B (e.g. B = 1) uses element chunks -> ceil(1024 / 256) = 4.
        CHECK(
            compute_mask_launch_config(1u, 1024u, DataType::BF16, 1u) ==
            MaskLaunchConfig{4u, 1u, kMaskBlockSize, true});
        // Grid caps at 65535.
        CHECK(
            compute_mask_launch_config(static_cast<std::size_t>(kMaxCandidateGridY) + 10u, 16u, DataType::F32, 8u) ==
            MaskLaunchConfig{1u, kMaxCandidateGridY, kMaskBlockSize, false});
    }

    TEST_CASE("validate_select_candidate_blocks_inputs accepts valid configurations and disjoint views") {
        const int dev0 = 0;
        const int buf0 = 0;
        const int buf1 = 1;
        const int buf2 = 2;
        const int buf3 = 3;

        // Standard F32 and BF16 with scores_are_block_max == false.
        for (DataType dt : {DataType::F32, DataType::BF16}) {
            const Shape scores_shape{4u, 131072u};
            const Shape lens_shape{4u};
            const Shape mask_shape{4u, 512u};
            const Shape top_shape{4u, 2048u};

            const auto s_meta = make_meta(scores_shape, dt, &dev0, &buf0, 0u, amiom::byte_size(dt, scores_shape));
            const auto l_meta =
                make_meta(lens_shape, DataType::I32, &dev0, &buf1, 0u, amiom::byte_size(DataType::I32, lens_shape));
            const auto m_meta =
                make_meta(mask_shape, DataType::U32, &dev0, &buf2, 0u, amiom::byte_size(DataType::U32, mask_shape));
            const auto t_meta =
                make_meta(top_shape, DataType::I32, &dev0, &buf3, 0u, amiom::byte_size(DataType::I32, top_shape));

            const SelectCandidateDims expected{4u, 131072u, 16384u, 512u, 8u, 2048u, false};
            CHECK(
                validate_select_candidate_blocks_inputs(s_meta, l_meta, nullptr, nullptr, 8u, 2048u, false, nullptr) ==
                expected);
            CHECK(
                validate_select_candidate_blocks_inputs(s_meta, l_meta, &m_meta, &t_meta, 8u, 2048u, false, &dev0) ==
                expected);
        }

        // Precomputed F32 block maxima (scores_are_block_max == true).
        {
            const Shape scores_shape{3u, 50u};
            const Shape lens_shape{3u};
            const Shape mask_shape{3u, 2u};
            const Shape top_shape{3u, 16u};

            const auto s_meta =
                make_meta(scores_shape, DataType::F32, &dev0, &buf0, 0u, amiom::byte_size(DataType::F32, scores_shape));
            const auto l_meta =
                make_meta(lens_shape, DataType::I32, &dev0, &buf1, 0u, amiom::byte_size(DataType::I32, lens_shape));
            const auto m_meta =
                make_meta(mask_shape, DataType::U32, &dev0, &buf2, 0u, amiom::byte_size(DataType::U32, mask_shape));
            const auto t_meta =
                make_meta(top_shape, DataType::I32, &dev0, &buf3, 0u, amiom::byte_size(DataType::I32, top_shape));

            CHECK(
                validate_select_candidate_blocks_inputs(s_meta, l_meta, &m_meta, &t_meta, 8u, 16u, true, &dev0) ==
                SelectCandidateDims{3u, 50u, 50u, 2u, 8u, 16u, true});
        }

        // Zero-row and zero-width no-op shapes are valid.
        {
            const Shape s_m0{0u, 64u};
            const Shape l_m0{0u};
            const Shape m_m0{0u, 1u};
            const Shape t_m0{0u, 8u};
            const auto m_m0_meta = make_meta(m_m0, DataType::U32, &dev0, &buf0, 0u, 0u);
            const auto t_m0_meta = make_meta(t_m0, DataType::I32, &dev0, &buf0, 0u, 0u);
            CHECK(
                validate_select_candidate_blocks_inputs(
                    make_meta(s_m0, DataType::F32, &dev0, &buf0, 0u, 0u),
                    make_meta(l_m0, DataType::I32, &dev0, &buf0, 0u, 0u),
                    &m_m0_meta,
                    &t_m0_meta,
                    8u,
                    8u,
                    false,
                    &dev0) == SelectCandidateDims{0u, 64u, 8u, 1u, 8u, 8u, false});

            const Shape s_w0{4u, 0u};
            const Shape l_w0{4u};
            const Shape m_w0{4u, 0u};
            const Shape t_w0{4u, 8u};
            const auto m_w0_meta = make_meta(m_w0, DataType::U32, &dev0, &buf2, 0u, 0u);
            const auto t_w0_meta = make_meta(t_w0, DataType::I32, &dev0, &buf3, 0u, 128u);
            CHECK(
                validate_select_candidate_blocks_inputs(
                    make_meta(s_w0, DataType::BF16, &dev0, &buf0, 0u, 0u),
                    make_meta(l_w0, DataType::I32, &dev0, &buf1, 0u, 16u),
                    &m_w0_meta,
                    &t_w0_meta,
                    8u,
                    8u,
                    false,
                    &dev0) == SelectCandidateDims{4u, 0u, 0u, 0u, 8u, 8u, false});
        }

        // Disjoint same-buffer adjacent views succeed.
        {
            const Shape s_sh{2u, 64u};
            const Shape l_sh{2u};
            const Shape m_sh{2u, 1u};
            const Shape t_sh{2u, 4u};
            const std::size_t sb = amiom::byte_size(DataType::F32, s_sh);
            const std::size_t lb = amiom::byte_size(DataType::I32, l_sh);
            const std::size_t mb = amiom::byte_size(DataType::U32, m_sh);
            const std::size_t tb = amiom::byte_size(DataType::I32, t_sh);

            const auto s_v = make_meta(s_sh, DataType::F32, &dev0, &buf0, 0u, sb);
            const auto l_v = make_meta(l_sh, DataType::I32, &dev0, &buf0, sb, lb);
            const auto m_v = make_meta(m_sh, DataType::U32, &dev0, &buf0, sb + lb, mb);
            const auto t_v = make_meta(t_sh, DataType::I32, &dev0, &buf0, sb + lb + mb, tb);
            CHECK(
                validate_select_candidate_blocks_inputs(s_v, l_v, &m_v, &t_v, 8u, 4u, false, &dev0) ==
                SelectCandidateDims{2u, 64u, 8u, 1u, 8u, 4u, false});
        }
    }

    TEST_CASE("validate_select_candidate_blocks_inputs rejects invalid inputs, layouts, dtypes, shapes, and aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf0 = 0;
        const int buf1 = 1;
        const int buf2 = 2;
        const int buf3 = 3;

        const Shape s_sh{4u, 64u};
        const Shape l_sh{4u};
        const Shape m_sh{4u, 1u};
        const Shape t_sh{4u, 4u};

        const auto ok_s = make_meta(s_sh, DataType::F32, &dev0, &buf0, 0u, 1024u);
        const auto ok_l = make_meta(l_sh, DataType::I32, &dev0, &buf1, 0u, 16u);
        const auto ok_m = make_meta(m_sh, DataType::U32, &dev0, &buf2, 0u, 16u);
        const auto ok_t = make_meta(t_sh, DataType::I32, &dev0, &buf3, 0u, 64u);

        // block_size == 0 or topk_blocks == 0.
        CHECK_THROWS_AS(
            (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &ok_m, &ok_t, 0u, 4u, false, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &ok_m, &ok_t, 8u, 0u, false, &dev0),
            std::invalid_argument);

        // OpaquePacked rejected on every tensor.
        {
            auto bad_s = ok_s;
            bad_s.layout = StorageLayout::OpaquePacked;
            auto bad_l = ok_l;
            bad_l.layout = StorageLayout::OpaquePacked;
            auto bad_m = ok_m;
            bad_m.layout = StorageLayout::OpaquePacked;
            auto bad_t = ok_t;
            bad_t.layout = StorageLayout::OpaquePacked;

            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(bad_s, ok_l, &ok_m, &ok_t, 8u, 4u, false, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, bad_l, &ok_m, &ok_t, 8u, 4u, false, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &bad_m, &ok_t, 8u, 4u, false, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &ok_m, &bad_t, 8u, 4u, false, &dev0),
                std::invalid_argument);
        }

        // Uninitialized tensors rejected.
        {
            auto empty_s = ok_s;
            empty_s.has_buffer = false;
            auto empty_l = ok_l;
            empty_l.has_buffer = false;
            auto empty_m = ok_m;
            empty_m.has_buffer = false;
            auto empty_t = ok_t;
            empty_t.has_buffer = false;

            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(empty_s, ok_l, nullptr, nullptr, 8u, 4u, false, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, empty_l, nullptr, nullptr, 8u, 4u, false, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &empty_m, nullptr, 8u, 4u, false, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &ok_m, &empty_t, 8u, 4u, false, nullptr),
                std::invalid_argument);
        }

        // Wrong ranks.
        {
            const Shape r1{64u};
            const Shape r3{2u, 2u, 64u};
            const Shape l2{4u, 1u};
            const Shape m1{4u};
            const Shape t1{16u};
            const auto s_r1 = make_meta(r1, DataType::F32, &dev0, &buf0, 0u, 256u);
            const auto s_r3 = make_meta(r3, DataType::F32, &dev0, &buf0, 0u, 1024u);
            const auto l_r2 = make_meta(l2, DataType::I32, &dev0, &buf1, 0u, 16u);
            const auto m_r1 = make_meta(m1, DataType::U32, &dev0, &buf2, 0u, 16u);
            const auto t_r1 = make_meta(t1, DataType::I32, &dev0, &buf3, 0u, 64u);

            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(s_r1, ok_l, nullptr, nullptr, 8u, 4u, false, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(s_r3, ok_l, nullptr, nullptr, 8u, 4u, false, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, l_r2, nullptr, nullptr, 8u, 4u, false, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &m_r1, nullptr, 8u, 4u, false, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &ok_m, &t_r1, 8u, 4u, false, nullptr),
                std::invalid_argument);
        }

        // Wrong dtypes (including BF16 with scores_are_block_max == true).
        {
            const auto bf16_s = make_meta(s_sh, DataType::BF16, &dev0, &buf0, 0u, 512u);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(bf16_s, ok_l, nullptr, nullptr, 8u, 4u, true, &dev0),
                std::invalid_argument);

            for (DataType bad_dt : {DataType::F16, DataType::F8_E4M3, DataType::I32, DataType::U32, DataType::Q4_0}) {
                const auto bad_s = make_meta(s_sh, bad_dt, &dev0, &buf0, 0u, 512u);
                CHECK_THROWS_AS(
                    (void)validate_select_candidate_blocks_inputs(bad_s, ok_l, nullptr, nullptr, 8u, 4u, false, &dev0),
                    std::invalid_argument);
            }

            const auto bad_l = make_meta(l_sh, DataType::U32, &dev0, &buf1, 0u, 16u);
            const auto bad_m = make_meta(m_sh, DataType::I32, &dev0, &buf2, 0u, 16u);
            const auto bad_t = make_meta(t_sh, DataType::U32, &dev0, &buf3, 0u, 64u);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, bad_l, nullptr, nullptr, 8u, 4u, false, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &bad_m, nullptr, 8u, 4u, false, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &ok_m, &bad_t, 8u, 4u, false, &dev0),
                std::invalid_argument);
        }

        // Mismatched M, mask widths, top_blocks_out shapes, and num_blocks > INT32_MAX.
        {
            const Shape bad_l_sh{3u};
            const Shape bad_m_rows{3u, 1u};
            const Shape bad_m_cols{4u, 2u};
            const Shape bad_t_rows{3u, 4u};
            const Shape bad_t_cols{4u, 5u};
            const auto bad_l = make_meta(bad_l_sh, DataType::I32, &dev0, &buf1, 0u, 12u);
            const auto bad_mr = make_meta(bad_m_rows, DataType::U32, &dev0, &buf2, 0u, 12u);
            const auto bad_mc = make_meta(bad_m_cols, DataType::U32, &dev0, &buf2, 0u, 32u);
            const auto bad_tr = make_meta(bad_t_rows, DataType::I32, &dev0, &buf3, 0u, 48u);
            const auto bad_tc = make_meta(bad_t_cols, DataType::I32, &dev0, &buf3, 0u, 80u);

            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, bad_l, nullptr, nullptr, 8u, 4u, false, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &bad_mr, nullptr, 8u, 4u, false, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &bad_mc, nullptr, 8u, 4u, false, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &ok_m, &bad_tr, 8u, 4u, false, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &ok_m, &bad_tc, 8u, 4u, false, &dev0),
                std::invalid_argument);

            const std::size_t over_i32 = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) + 1u;
            const Shape huge_blocks{1u, over_i32};
            const Shape l1{1u};
            const auto huge_s = make_meta(huge_blocks, DataType::F32, &dev0, &buf0, 0u, 4u);
            const auto ok_l1 = make_meta(l1, DataType::I32, &dev0, &buf1, 0u, 4u);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(huge_s, ok_l1, nullptr, nullptr, 8u, 4u, true, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(huge_s, ok_l1, nullptr, nullptr, 1u, 4u, false, &dev0),
                std::invalid_argument);
        }

        // Device and stream mismatches.
        {
            auto l_dev1 = ok_l;
            l_dev1.device = &dev1;
            auto m_dev1 = ok_m;
            m_dev1.device = &dev1;
            auto t_dev1 = ok_t;
            t_dev1.device = &dev1;

            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, l_dev1, nullptr, nullptr, 8u, 4u, false, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &m_dev1, nullptr, 8u, 4u, false, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &ok_m, &t_dev1, 8u, 4u, false, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &ok_m, &ok_t, 8u, 4u, false, &dev1),
                std::invalid_argument);
        }

        // Illegal aliasing between outputs and any input or each other.
        {
            const auto m_alias_s = make_meta(m_sh, DataType::U32, &dev0, &buf0, 1020u, 16u);
            const auto m_alias_l = make_meta(m_sh, DataType::U32, &dev0, &buf1, 0u, 16u);
            const auto t_alias_s = make_meta(t_sh, DataType::I32, &dev0, &buf0, 0u, 64u);
            const auto t_alias_l = make_meta(t_sh, DataType::I32, &dev0, &buf1, 12u, 64u);
            const auto t_alias_m = make_meta(t_sh, DataType::I32, &dev0, &buf2, 8u, 64u);

            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &m_alias_s, nullptr, 8u, 4u, false, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &m_alias_l, nullptr, 8u, 4u, false, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &ok_m, &t_alias_s, 8u, 4u, false, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &ok_m, &t_alias_l, 8u, 4u, false, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_select_candidate_blocks_inputs(ok_s, ok_l, &ok_m, &t_alias_m, 8u, 4u, false, &dev0),
                std::invalid_argument);
        }
    }

    TEST_CASE("validate_apply_candidate_mask_inputs accepts valid inputs and in-place aliasing and rejects errors") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf0 = 0;
        const int buf1 = 1;
        const int buf2 = 2;

        const Shape s_sh{4u, 260u};  // ceil(260 / 8) = 33 blocks -> ceil(33 / 32) = 2 mask words
        const Shape m_sh{4u, 2u};
        const std::size_t s_f32_bytes = amiom::byte_size(DataType::F32, s_sh);
        const std::size_t s_bf16_bytes = amiom::byte_size(DataType::BF16, s_sh);
        const std::size_t m_bytes = amiom::byte_size(DataType::U32, m_sh);

        const auto ok_s_f32 = make_meta(s_sh, DataType::F32, &dev0, &buf0, 0u, s_f32_bytes);
        const auto ok_s_bf16 = make_meta(s_sh, DataType::BF16, &dev0, &buf0, 0u, s_bf16_bytes);
        const auto ok_m = make_meta(m_sh, DataType::U32, &dev0, &buf1, 0u, m_bytes);
        const auto ok_o_f32 = make_meta(s_sh, DataType::F32, &dev0, &buf2, 0u, s_f32_bytes);
        const auto ok_o_bf16 = make_meta(s_sh, DataType::BF16, &dev0, &buf2, 0u, s_bf16_bytes);

        const ApplyMaskDims expected{4u, 260u, 33u, 2u, 8u};
        CHECK(validate_apply_candidate_mask_inputs(ok_s_f32, ok_m, nullptr, 8u, &dev0) == expected);
        CHECK(validate_apply_candidate_mask_inputs(ok_s_f32, ok_m, &ok_o_f32, 8u, &dev0) == expected);
        CHECK(validate_apply_candidate_mask_inputs(ok_s_bf16, ok_m, &ok_o_bf16, 8u, &dev0) == expected);

        // Exact same-address in-place aliasing is allowed.
        CHECK(validate_apply_candidate_mask_inputs(ok_s_f32, ok_m, &ok_s_f32, 8u, &dev0) == expected);
        CHECK(validate_apply_candidate_mask_inputs(ok_s_bf16, ok_m, &ok_s_bf16, 8u, &dev0) == expected);

        // Disjoint same-buffer views are allowed.
        const auto disjoint_o = make_meta(s_sh, DataType::F32, &dev0, &buf0, s_f32_bytes, s_f32_bytes);
        CHECK(validate_apply_candidate_mask_inputs(ok_s_f32, ok_m, &disjoint_o, 8u, &dev0) == expected);

        // Zero-row and zero-width valid no-ops.
        {
            const Shape s0{0u, 16u};
            const Shape m0{0u, 1u};
            CHECK(
                validate_apply_candidate_mask_inputs(
                    make_meta(s0, DataType::F32, &dev0, &buf0, 0u, 0u),
                    make_meta(m0, DataType::U32, &dev0, &buf1, 0u, 0u),
                    nullptr,
                    8u,
                    &dev0) == ApplyMaskDims{0u, 16u, 2u, 1u, 8u});

            const Shape c0{3u, 0u};
            const Shape mc0{3u, 0u};
            CHECK(
                validate_apply_candidate_mask_inputs(
                    make_meta(c0, DataType::BF16, &dev0, &buf0, 0u, 0u),
                    make_meta(mc0, DataType::U32, &dev0, &buf1, 0u, 0u),
                    nullptr,
                    8u,
                    &dev0) == ApplyMaskDims{3u, 0u, 0u, 0u, 8u});
        }

        // Reject block_size == 0.
        CHECK_THROWS_AS(
            (void)validate_apply_candidate_mask_inputs(ok_s_f32, ok_m, &ok_o_f32, 0u, &dev0), std::invalid_argument);

        // Reject OpaquePacked.
        {
            auto p_s = ok_s_f32;
            p_s.layout = StorageLayout::OpaquePacked;
            auto p_m = ok_m;
            p_m.layout = StorageLayout::OpaquePacked;
            auto p_o = ok_o_f32;
            p_o.layout = StorageLayout::OpaquePacked;

            CHECK_THROWS_AS(
                (void)validate_apply_candidate_mask_inputs(p_s, ok_m, &ok_o_f32, 8u, &dev0), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_apply_candidate_mask_inputs(ok_s_f32, p_m, &ok_o_f32, 8u, &dev0), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_apply_candidate_mask_inputs(ok_s_f32, ok_m, &p_o, 8u, &dev0), std::invalid_argument);
        }

        // Reject wrong ranks, dtypes, shapes, devices, stream.
        {
            const Shape r1{260u};
            const Shape m_bad_cols{4u, 1u};
            const Shape m_bad_rows{3u, 2u};
            const Shape o_bad_shape{4u, 256u};
            const auto s_r1 = make_meta(r1, DataType::F32, &dev0, &buf0, 0u, 1040u);
            const auto m_r1 = make_meta(r1, DataType::U32, &dev0, &buf1, 0u, 1040u);
            const auto m_bc = make_meta(m_bad_cols, DataType::U32, &dev0, &buf1, 0u, 16u);
            const auto m_br = make_meta(m_bad_rows, DataType::U32, &dev0, &buf1, 0u, 24u);
            const auto o_bs = make_meta(o_bad_shape, DataType::F32, &dev0, &buf2, 0u, 4096u);

            CHECK_THROWS_AS(
                (void)validate_apply_candidate_mask_inputs(s_r1, ok_m, nullptr, 8u, &dev0), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_apply_candidate_mask_inputs(ok_s_f32, m_r1, nullptr, 8u, &dev0), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_apply_candidate_mask_inputs(ok_s_f32, m_bc, nullptr, 8u, &dev0), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_apply_candidate_mask_inputs(ok_s_f32, m_br, nullptr, 8u, &dev0), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_apply_candidate_mask_inputs(ok_s_f32, ok_m, &o_bs, 8u, &dev0), std::invalid_argument);

            const auto s_f16 = make_meta(s_sh, DataType::F16, &dev0, &buf0, 0u, s_bf16_bytes);
            const auto m_i32 = make_meta(m_sh, DataType::I32, &dev0, &buf1, 0u, m_bytes);
            CHECK_THROWS_AS(
                (void)validate_apply_candidate_mask_inputs(s_f16, ok_m, nullptr, 8u, &dev0), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_apply_candidate_mask_inputs(ok_s_f32, m_i32, nullptr, 8u, &dev0), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_apply_candidate_mask_inputs(ok_s_f32, ok_m, &ok_o_bf16, 8u, &dev0),
                std::invalid_argument);

            auto m_dev1 = ok_m;
            m_dev1.device = &dev1;
            auto o_dev1 = ok_o_f32;
            o_dev1.device = &dev1;
            CHECK_THROWS_AS(
                (void)validate_apply_candidate_mask_inputs(ok_s_f32, m_dev1, nullptr, 8u, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_apply_candidate_mask_inputs(ok_s_f32, ok_m, &o_dev1, 8u, &dev0), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_apply_candidate_mask_inputs(ok_s_f32, ok_m, &ok_o_f32, 8u, &dev1),
                std::invalid_argument);
        }

        // Reject partial overlap with scores and any overlap with candidate_mask.
        {
            const auto partial_o = make_meta(s_sh, DataType::F32, &dev0, &buf0, 16u, s_f32_bytes);
            const auto o_alias_m = make_meta(s_sh, DataType::F32, &dev0, &buf1, 0u, s_f32_bytes);
            const auto m_on_buf0 = make_meta(m_sh, DataType::U32, &dev0, &buf0, 0u, m_bytes);

            CHECK_THROWS_AS(
                (void)validate_apply_candidate_mask_inputs(ok_s_f32, ok_m, &partial_o, 8u, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_apply_candidate_mask_inputs(ok_s_f32, ok_m, &o_alias_m, 8u, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_apply_candidate_mask_inputs(ok_s_f32, m_on_buf0, &ok_s_f32, 8u, &dev0),
                std::invalid_argument);
        }
    }
}  // TEST_SUITE("host")

namespace {

struct RefSelectResult {
    std::vector<std::uint32_t> mask;
    std::vector<std::int32_t> top_blocks;
};

RefSelectResult ref_select_candidate_blocks_f64(
    std::span<const double> scores,
    std::size_t rows,
    std::size_t width,
    std::span<const std::int32_t> compress_lens,
    std::size_t block_size,
    std::size_t topk_blocks,
    bool scores_are_block_max) {
    const std::size_t num_blocks = compute_num_blocks(width, block_size, scores_are_block_max);
    const std::size_t mask_words = compute_mask_words(num_blocks);

    RefSelectResult out;
    out.mask.assign(rows * mask_words, 0u);
    out.top_blocks.assign(rows * topk_blocks, -1);

    if (rows == 0u || num_blocks == 0u) {
        return out;
    }

    const double neg_inf = -std::numeric_limits<double>::infinity();
    const double pos_inf = std::numeric_limits<double>::infinity();

    struct Cand {
        double score;
        std::uint32_t block;
    };

    std::vector<double> block_scores(num_blocks);
    std::vector<Cand> cands;
    cands.reserve(num_blocks);

    for (std::size_t m = 0u; m < rows; ++m) {
        std::fill(block_scores.begin(), block_scores.end(), neg_inf);
        const std::int32_t len = compress_lens[m];

        if (!scores_are_block_max) {
            const std::size_t eff_len = (len <= 0) ? 0u : std::min(width, static_cast<std::size_t>(len));
            for (std::size_t b = 0u; b < num_blocks; ++b) {
                const std::size_t j0 = b * block_size;
                if (j0 >= eff_len) {
                    break;
                }
                const std::size_t j1 = std::min(j0 + block_size, eff_len);
                double bs = neg_inf;
                for (std::size_t j = j0; j < j1; ++j) {
                    const double v = scores[m * width + j];
                    if (!std::isnan(v) && v > bs) {
                        bs = v;
                    }
                }
                block_scores[b] = bs;
            }
        } else if (len >= 1) {
            const std::size_t last_valid = static_cast<std::size_t>(len - 1) / block_size;
            const std::size_t limit = std::min(num_blocks, last_valid + 1u);
            for (std::size_t b = 0u; b < limit; ++b) {
                const double v = scores[m * width + b];
                if (!std::isnan(v)) {
                    block_scores[b] = v;
                }
            }
        }

        if (len >= 1) {
            const std::size_t last = static_cast<std::size_t>(len - 1) / block_size;
            if (last < num_blocks) {
                block_scores[last] = pos_inf;
            }
        }

        cands.clear();
        for (std::size_t b = 0u; b < num_blocks; ++b) {
            const double bs = block_scores[b];
            if (!std::isnan(bs) && bs > neg_inf) {
                cands.push_back(Cand{bs + 0.0, static_cast<std::uint32_t>(b)});
            }
        }

        const std::size_t take_n = std::min(cands.size(), topk_blocks);
        std::partial_sort(
            cands.begin(),
            cands.begin() + static_cast<std::ptrdiff_t>(take_n),
            cands.end(),
            [](const Cand& a, const Cand& b) {
                return (a.score != b.score) ? (a.score > b.score) : (a.block < b.block);
            });

        std::vector<std::uint32_t> kept;
        kept.reserve(take_n);
        for (std::size_t k = 0u; k < take_n; ++k) {
            kept.push_back(cands[k].block);
        }
        std::sort(kept.begin(), kept.end());

        for (std::size_t k = 0u; k < take_n; ++k) {
            const std::uint32_t b = kept[k];
            out.mask[m * mask_words + (b >> 5u)] |= (1u << (b & 31u));
            out.top_blocks[m * topk_blocks + k] = static_cast<std::int32_t>(b);
        }
    }

    return out;
}

std::vector<amiom::BFloat16> to_bf16_vec(std::span<const float> src) {
    std::vector<amiom::BFloat16> dst(src.size());
    for (std::size_t i = 0u; i < src.size(); ++i) {
        dst[i] = amiom::BFloat16::from_float_rne(src[i]);
    }
    return dst;
}

std::vector<double> f32_to_f64(std::span<const float> src) {
    std::vector<double> dst(src.size());
    for (std::size_t i = 0u; i < src.size(); ++i) {
        dst[i] = static_cast<double>(src[i]);
    }
    return dst;
}

std::vector<double> bf16_to_f64(std::span<const amiom::BFloat16> src) {
    std::vector<double> dst(src.size());
    for (std::size_t i = 0u; i < src.size(); ++i) {
        dst[i] = static_cast<double>(src[i].to_float());
    }
    return dst;
}

void verify_select_case(
    amiom::Device& dev,
    amiom::Stream& stream,
    std::span<const float> host_scores_f32,
    std::size_t rows,
    std::size_t width,
    std::span<const std::int32_t> host_lens,
    DataType dt,
    std::size_t block_size,
    std::size_t topk_blocks,
    bool scores_are_block_max) {
    const std::size_t num_blocks = compute_num_blocks(width, block_size, scores_are_block_max);
    const std::size_t mask_words = compute_mask_words(num_blocks);

    std::vector<double> ref_in;
    amiom::Tensor d_scores;
    if (dt == DataType::F32) {
        ref_in = f32_to_f64(host_scores_f32);
        d_scores = amiom::Tensor::from_vector(host_scores_f32, Shape{rows, width}, DataType::F32, dev, &stream);
    } else {
        const auto bf16 = to_bf16_vec(host_scores_f32);
        ref_in = bf16_to_f64(bf16);
        d_scores = amiom::Tensor::from_vector(
            std::span<const amiom::BFloat16>{bf16}, Shape{rows, width}, DataType::BF16, dev, &stream);
    }

    const amiom::Tensor d_lens = amiom::Tensor::from_vector(host_lens, Shape{rows}, DataType::I32, dev, &stream);

    const RefSelectResult expected =
        ref_select_candidate_blocks_f64(ref_in, rows, width, host_lens, block_size, topk_blocks, scores_are_block_max);

    // 1. Allocating overload without top_blocks_out.
    {
        amiom::ops::IndexCandidateOptions opts;
        opts.block_size = block_size;
        opts.topk_blocks = topk_blocks;
        opts.scores_are_block_max = scores_are_block_max;

        const amiom::Tensor alloc_mask = amiom::ops::select_candidate_blocks(d_scores, d_lens, opts, &stream);
        CHECK(alloc_mask.shape() == Shape{rows, mask_words});
        CHECK(alloc_mask.dtype() == DataType::U32);
        CHECK(alloc_mask.to_vector<std::uint32_t>(&stream) == expected.mask);
    }

    // 2. Preallocated overload with poisoned mask_out + poisoned top_blocks_out.
    {
        std::vector<std::uint32_t> poison_mask(rows * mask_words, 0xFFFFFFFFu);
        std::vector<std::int32_t> poison_top(rows * topk_blocks, 0x12345678);
        amiom::Tensor d_mask = amiom::Tensor::from_vector(
            std::span<const std::uint32_t>{poison_mask}, Shape{rows, mask_words}, DataType::U32, dev, &stream);
        amiom::Tensor d_top = amiom::Tensor::from_vector(
            std::span<const std::int32_t>{poison_top}, Shape{rows, topk_blocks}, DataType::I32, dev, &stream);

        amiom::ops::IndexCandidateOptions opts;
        opts.block_size = block_size;
        opts.topk_blocks = topk_blocks;
        opts.top_blocks_out = &d_top;
        opts.scores_are_block_max = scores_are_block_max;

        amiom::ops::select_candidate_blocks(d_scores, d_lens, d_mask, opts, &stream);
        CHECK(d_mask.to_vector<std::uint32_t>(&stream) == expected.mask);
        CHECK(d_top.to_vector<std::int32_t>(&stream) == expected.top_blocks);
    }
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("select_candidate_blocks matches fp64 reference across matrix") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);
        std::mt19937 rng(0x5E1EC742u);
        std::uniform_real_distribution<float> dist(-25.0f, 25.0f);

        auto run_random =
            [&](std::size_t m, std::size_t c, std::size_t b, std::size_t kb, bool is_block_max, DataType dt) {
                const std::size_t width = is_block_max ? compute_num_blocks(c, b, false) : c;
                std::vector<float> scores(m * width);
                for (float& v : scores) {
                    v = dist(rng);
                }
                std::vector<std::int32_t> lens(m);
                for (std::size_t r = 0u; r < m; ++r) {
                    if (c == 0u) {
                        lens[r] = 0;
                    } else if (r % 5u == 0u) {
                        lens[r] = static_cast<std::int32_t>(c);
                    } else if (r % 5u == 1u) {
                        lens[r] = static_cast<std::int32_t>(std::max<std::size_t>(1u, c / 2u + 1u));
                    } else if (r % 5u == 2u) {
                        lens[r] = static_cast<std::int32_t>(std::max<std::size_t>(1u, c / 3u));
                    } else if (r % 5u == 3u) {
                        lens[r] = 1;
                    } else {
                        lens[r] = static_cast<std::int32_t>(c) + 7;  // > C: pin past end
                    }
                }
                verify_select_case(dev, stream, scores, m, width, lens, dt, b, kb, is_block_max);
            };

        // Zero-row and zero-width cases (including M > 0, W == 0 filling top_blocks_out with -1).
        for (DataType dt : {DataType::F32, DataType::BF16}) {
            run_random(0u, 64u, 8u, 4u, false, dt);
            run_random(0u, 0u, 8u, 4u, false, dt);
            run_random(1u, 0u, 8u, 64u, false, dt);
            run_random(7u, 0u, 8u, 4u, false, dt);
        }
        run_random(7u, 0u, 8u, 64u, true, DataType::F32);

        // Small & medium shapes covering B in {1, 8, 16}, K_B in {4, 64, 2048}, M in {1, 7, 32},
        // C in {1, 13, 64, 4096}, non-multiple-of-32 num_blocks, fast path & cached radix path.
        struct CaseCfg {
            std::size_t m;
            std::size_t c;
            std::size_t b;
            std::size_t kb;
        };
        const CaseCfg small_cases[] = {
            {1u, 1u, 1u, 4u},
            {1u, 13u, 1u, 4u},
            {7u, 13u, 8u, 4u},
            {7u, 64u, 8u, 4u},
            {32u, 64u, 1u, 4u},
            {32u, 64u, 16u, 4u},
            {1u, 4096u, 8u, 64u},
            {7u, 4096u, 8u, 2048u},
            {32u, 4096u, 16u, 64u},
            {7u, 4096u, 1u, 64u},  // num_blocks = 4096 == kSelectKeyCacheCap
            {1u, 265u, 8u, 4u},    // num_blocks = 34 (non-multiple-of-32, radix)
            {7u, 265u, 8u, 64u},   // num_blocks = 34 (non-multiple-of-32, fast)
        };
        for (const auto& cfg : small_cases) {
            run_random(cfg.m, cfg.c, cfg.b, cfg.kb, false, DataType::F32);
            run_random(cfg.m, cfg.c, cfg.b, cfg.kb, false, DataType::BF16);
            run_random(cfg.m, cfg.c, cfg.b, cfg.kb, true, DataType::F32);
        }

        // Large C in {32768, 131072} exercising both fast path (num_blocks <= 2048 at C=16384)
        // and uncached radix path (num_blocks = 4096..16384 > kSelectKeyCacheCap).
        const CaseCfg large_cases[] = {
            {1u, 32768u, 8u, 2048u},   // 4096 blocks (cached radix)
            {7u, 32768u, 8u, 64u},     // 4096 blocks (cached radix, multi-row)
            {32u, 32768u, 8u, 2048u},  // 4096 blocks, M = 32
            {1u, 32777u, 8u, 2048u},   // 4098 blocks (uncached radix + non-multiple-of-32 tail)
            {1u, 131072u, 8u, 2048u},  // 16384 blocks (DS4.1 full 128K context, M = 1 decode NT)
            {4u, 131072u, 8u, 2048u},  // 16384 blocks, multi-row
            {1u, 131072u, 16u, 64u},   // 8192 blocks, B = 16
            {1u, 131072u, 8u, 4u},     // 16384 blocks, small K_B = 4
        };
        for (const auto& cfg : large_cases) {
            run_random(cfg.m, cfg.c, cfg.b, cfg.kb, false, DataType::F32);
            run_random(cfg.m, cfg.c, cfg.b, cfg.kb, false, DataType::BF16);
            run_random(cfg.m, cfg.c, cfg.b, cfg.kb, true, DataType::F32);
        }
    }

    TEST_CASE("select_candidate_blocks handles pinning, zero len, ties, -0.0/+0.0, NaN, -inf, and past-len") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);

        const float neg_inf = -std::numeric_limits<float>::infinity();
        const float pos_inf = std::numeric_limits<float>::infinity();
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float neg_zero = -0.0f;
        const float pos_zero = +0.0f;

        // Build 9 crafted edge rows across B = 8, num_blocks = 600 (straddles 512-thread chunk boundary
        // and non-multiple-of-32 word boundary: 600 % 32 == 24) tested with:
        // - K_B = 1024 (fast path)
        // - K_B = 20   (cached radix path)
        constexpr std::size_t kRows = 9u;
        constexpr std::size_t kB = 8u;
        constexpr std::size_t kBlocks = 600u;
        constexpr std::size_t kWidth = kBlocks * kB;

        std::vector<float> scores(kRows * kWidth, -10.0f);
        std::vector<std::int32_t> lens(kRows, static_cast<std::int32_t>(kWidth));

        auto set_block = [&](std::size_t row, std::size_t blk, float v) {
            for (std::size_t j = 0u; j < kB; ++j) {
                scores[row * kWidth + blk * kB + j] = v;
            }
        };

        // Row 0: newest block (block 599) has ALL -inf scores -> MUST be pinned to +inf and win.
        for (std::size_t b = 0u; b < kBlocks; ++b) {
            set_block(0u, b, static_cast<float>(b));
        }
        set_block(0u, 599u, neg_inf);
        lens[0u] = static_cast<std::int32_t>(kWidth);

        // Row 1: newest block (block 100, partial len = 803) has minimal negative scores;
        // columns past compress_lens (blocks 101..599) have +inf -> MUST NOT be selected.
        for (std::size_t b = 0u; b < 100u; ++b) {
            set_block(1u, b, 50.0f - 0.1f * static_cast<float>(b));
        }
        set_block(1u, 100u, -1e30f);
        for (std::size_t b = 101u; b < kBlocks; ++b) {
            set_block(1u, b, pos_inf);
        }
        lens[1u] = 803;  // (803 - 1) / 8 == 100

        // Row 2: compress_lens == 0 -> pin nothing, all-zero mask, all -1 top_blocks_out even with +inf scores.
        for (std::size_t b = 0u; b < kBlocks; ++b) {
            set_block(2u, b, pos_inf);
        }
        lens[2u] = 0;

        // Row 3: negative compress_lens == -7 -> pin nothing, all-zero mask, all -1 top_blocks_out.
        for (std::size_t b = 0u; b < kBlocks; ++b) {
            set_block(3u, b, 100.0f);
        }
        lens[3u] = -7;

        // Row 4: heavy boundary ties including -0.0f and +0.0f straddling the 512-block chunk boundary.
        // Put 3 winners > 0 (blocks 5, 515, and pinned 599) and make EVERY other block alternate -0.0/+0.0.
        // For K_B = 20, the remaining 17 slots must deterministically go to lowest block indices!
        for (std::size_t b = 0u; b < kBlocks; ++b) {
            set_block(4u, b, (b & 1u) ? neg_zero : pos_zero);
        }
        set_block(4u, 5u, 3.5f);
        set_block(4u, 515u, 3.5f);
        set_block(4u, 599u, -1.0f);
        lens[4u] = static_cast<std::int32_t>(kWidth);

        // Row 5: NaN and all--inf blocks excluded; NaN mixed with finite takes finite.
        for (std::size_t b = 0u; b < kBlocks; ++b) {
            if (b % 3u == 0u) {
                set_block(5u, b, qnan);
            } else if (b % 3u == 1u) {
                set_block(5u, b, neg_inf);
            } else {
                set_block(5u, b, qnan);
                scores[5u * kWidth + b * kB + (b % kB)] = -5.0f + 0.01f * static_cast<float>(b);
            }
        }
        lens[5u] = static_cast<std::int32_t>(kWidth - 3u);  // pins block 599 even though block 599 is NaN

        // Row 6: fewer valid blocks than K_B on radix path (only 5 valid blocks: 7, 19, 512, 550, pinned 590).
        for (std::size_t b = 0u; b < kBlocks; ++b) {
            set_block(6u, b, neg_inf);
        }
        set_block(6u, 7u, 1.0f);
        set_block(6u, 19u, 2.0f);
        set_block(6u, 512u, 3.0f);
        set_block(6u, 550u, 4.0f);
        lens[6u] = 590 * 8 + 1;  // pins block 590 (all -inf -> +inf)

        // Row 7: multiple +inf blocks competing with pinned block -> lowest-ID tie break at +inf.
        for (std::size_t b = 0u; b < kBlocks; ++b) {
            set_block(7u, b, -1.0f);
        }
        for (std::size_t b = 0u; b < 30u; ++b) {
            set_block(7u, b * 17u, pos_inf);
        }
        lens[7u] = static_cast<std::int32_t>(kWidth);

        // Row 8: compress_lens > W -> pins nothing, all W elements participate.
        for (std::size_t b = 0u; b < kBlocks; ++b) {
            set_block(8u, b, static_cast<float>(b % 13u));
        }
        lens[8u] = static_cast<std::int32_t>(kWidth) + 64;

        for (std::size_t kb : {std::size_t{20u}, std::size_t{1024u}}) {
            verify_select_case(dev, stream, scores, kRows, kWidth, lens, DataType::F32, kB, kb, false);
            verify_select_case(dev, stream, scores, kRows, kWidth, lens, DataType::BF16, kB, kb, false);

            // Single-row decode NT path on representative edge rows (0, 1, 2, 4, 5, 6).
            for (std::size_t r :
                 {std::size_t{0u},
                  std::size_t{1u},
                  std::size_t{2u},
                  std::size_t{4u},
                  std::size_t{5u},
                  std::size_t{6u}}) {
                const std::span<const float> row_span{scores.data() + r * kWidth, kWidth};
                const std::span<const std::int32_t> len_span{lens.data() + r, 1u};
                verify_select_case(dev, stream, row_span, 1u, kWidth, len_span, DataType::F32, kB, kb, false);
                verify_select_case(dev, stream, row_span, 1u, kWidth, len_span, DataType::BF16, kB, kb, false);
            }
        }

        // Precomputed block_max (scores_are_block_max == true) edge cases including NaN, -inf, -0/+0 ties,
        // newest-block pin over -inf, compress_lens == 0, and past-compress_lens exclusion.
        {
            std::vector<float> bmax(kRows * kBlocks);
            for (std::size_t r = 0u; r < kRows; ++r) {
                for (std::size_t b = 0u; b < kBlocks; ++b) {
                    float v = neg_inf;
                    for (std::size_t j = 0u; j < kB; ++j) {
                        const float s = scores[r * kWidth + b * kB + j];
                        if (!std::isnan(s) && s > v) {
                            v = s;
                        }
                    }
                    bmax[r * kBlocks + b] = (r == 5u && b % 3u == 0u) ? qnan : v;
                }
            }
            for (std::size_t kb : {std::size_t{20u}, std::size_t{1024u}}) {
                verify_select_case(dev, stream, bmax, kRows, kBlocks, lens, DataType::F32, kB, kb, true);
            }
        }

        // Uncached radix path (num_blocks = 5000 > kSelectKeyCacheCap = 4096) with heavy boundary ties.
        {
            constexpr std::size_t kBigBlocks = 5000u;
            constexpr std::size_t kBigWidth = kBigBlocks * kB;
            std::vector<float> big_scores(kBigWidth, neg_zero);
            for (std::size_t b = 0u; b < kBigBlocks; ++b) {
                const float val = (b % 2u == 0u) ? pos_zero : neg_zero;
                for (std::size_t j = 0u; j < kB; ++j) {
                    big_scores[b * kB + j] = val;
                }
            }
            // Pin block 4999 (all -inf -> +inf) and boost block 4500.
            for (std::size_t j = 0u; j < kB; ++j) {
                big_scores[4500u * kB + j] = 7.0f;
                big_scores[4999u * kB + j] = neg_inf;
            }
            const std::vector<std::int32_t> big_len{static_cast<std::int32_t>(kBigWidth)};
            verify_select_case(dev, stream, big_scores, 1u, kBigWidth, big_len, DataType::F32, kB, 100u, false);
            verify_select_case(dev, stream, big_scores, 1u, kBigWidth, big_len, DataType::BF16, kB, 100u, false);
        }
    }

    TEST_CASE("apply_candidate_mask preserves kept payloads bit-identically and writes exact -inf on masked blocks") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);
        std::mt19937 rng(0xA9917CA5u);

        constexpr std::uint32_t kF32NegInfBits = 0xFF800000u;
        constexpr std::uint16_t kBf16NegInfBits = 0xFF80u;

        // Special bit patterns: -0.0, +0.0, +/-subnormals, +/-inf, custom quiet NaN payloads, finite values.
        const std::uint32_t f32_specials[] = {
            0x80000000u,  // -0.0f
            0x00000000u,  // +0.0f
            0x00000001u,  // +min subnormal
            0x80000001u,  // -min subnormal
            0x7F800000u,  // +inf
            0xFF800000u,  // -inf
            0x7FC12345u,  // custom +qNaN payload
            0xFFC54321u,  // custom -qNaN payload
            0x3F800000u,  // +1.0f
            0xBF800000u,  // -1.0f
        };
        const std::uint16_t bf16_specials[] = {
            0x8000u,  // -0.0
            0x0000u,  // +0.0
            0x0001u,  // +min subnormal
            0x8001u,  // -min subnormal
            0x7F80u,  // +inf
            0xFF80u,  // -inf
            0x7FC3u,  // custom +qNaN payload
            0xFFCDu,  // custom -qNaN payload
            0x3F80u,  // +1.0
            0xBF80u,  // -1.0
        };

        auto run_mask_case = [&](std::size_t m, std::size_t c, std::size_t b) {
            const std::size_t num_blocks = compute_num_blocks(c, b, false);
            const std::size_t mask_words = compute_mask_words(num_blocks);

            std::vector<std::uint32_t> mask_host(m * mask_words);
            for (std::uint32_t& w : mask_host) {
                w = rng();
            }
            const amiom::Tensor d_mask = amiom::Tensor::from_vector(
                std::span<const std::uint32_t>{mask_host}, Shape{m, mask_words}, DataType::U32, dev, &stream);

            // F32 bit-exact verification (allocating, preallocated out-of-place, exact in-place).
            {
                std::vector<std::uint32_t> in_bits(m * c);
                for (std::size_t i = 0u; i < in_bits.size(); ++i) {
                    in_bits[i] =
                        (i < 64u)
                            ? f32_specials[i % 10u]
                            : std::bit_cast<std::uint32_t>(static_cast<float>(static_cast<int>(i % 97u) - 48) * 0.375f);
                }
                std::vector<std::uint32_t> expected(m * c);
                for (std::size_t r = 0u; r < m; ++r) {
                    for (std::size_t t = 0u; t < c; ++t) {
                        const std::size_t blk = t / b;
                        const bool keep = ((mask_host[r * mask_words + (blk >> 5u)] >> (blk & 31u)) & 1u) != 0u;
                        expected[r * c + t] = keep ? in_bits[r * c + t] : kF32NegInfBits;
                    }
                }

                std::vector<float> in_f32(m * c);
                for (std::size_t i = 0u; i < in_bits.size(); ++i) {
                    in_f32[i] = std::bit_cast<float>(in_bits[i]);
                }

                amiom::Tensor d_scores = amiom::Tensor::from_vector(
                    std::span<const float>{in_f32}, Shape{m, c}, DataType::F32, dev, &stream);

                // Allocating.
                const amiom::Tensor alloc_out = amiom::ops::apply_candidate_mask(d_scores, d_mask, b, &stream);
                CHECK(alloc_out.shape() == Shape{m, c});
                CHECK(alloc_out.dtype() == DataType::F32);
                const auto alloc_f32 = alloc_out.to_vector<float>(&stream);
                std::vector<std::uint32_t> alloc_bits(alloc_f32.size());
                for (std::size_t i = 0u; i < alloc_f32.size(); ++i) {
                    alloc_bits[i] = std::bit_cast<std::uint32_t>(alloc_f32[i]);
                }
                CHECK(alloc_bits == expected);

                // Preallocated out-of-place.
                amiom::Tensor d_out = amiom::create_device_tensor(Shape{m, c}, DataType::F32, dev);
                amiom::ops::apply_candidate_mask(d_scores, d_mask, d_out, b, &stream);
                const auto pre_f32 = d_out.to_vector<float>(&stream);
                std::vector<std::uint32_t> pre_bits(pre_f32.size());
                for (std::size_t i = 0u; i < pre_f32.size(); ++i) {
                    pre_bits[i] = std::bit_cast<std::uint32_t>(pre_f32[i]);
                }
                CHECK(pre_bits == expected);

                // Exact same-address in-place.
                amiom::ops::apply_candidate_mask(d_scores, d_mask, d_scores, b, &stream);
                const auto inp_f32 = d_scores.to_vector<float>(&stream);
                std::vector<std::uint32_t> inp_bits(inp_f32.size());
                for (std::size_t i = 0u; i < inp_f32.size(); ++i) {
                    inp_bits[i] = std::bit_cast<std::uint32_t>(inp_f32[i]);
                }
                CHECK(inp_bits == expected);
            }

            // BF16 bit-exact verification (allocating, preallocated out-of-place, exact in-place).
            {
                std::vector<amiom::BFloat16> in_bf16(m * c);
                for (std::size_t i = 0u; i < in_bf16.size(); ++i) {
                    in_bf16[i].bits =
                        (i < 64u)
                            ? bf16_specials[i % 10u]
                            : amiom::BFloat16::from_float_rne(static_cast<float>(static_cast<int>(i % 73u) - 36)).bits;
                }
                std::vector<std::uint16_t> expected(m * c);
                for (std::size_t r = 0u; r < m; ++r) {
                    for (std::size_t t = 0u; t < c; ++t) {
                        const std::size_t blk = t / b;
                        const bool keep = ((mask_host[r * mask_words + (blk >> 5u)] >> (blk & 31u)) & 1u) != 0u;
                        expected[r * c + t] = keep ? in_bf16[r * c + t].bits : kBf16NegInfBits;
                    }
                }

                amiom::Tensor d_scores = amiom::Tensor::from_vector(
                    std::span<const amiom::BFloat16>{in_bf16}, Shape{m, c}, DataType::BF16, dev, &stream);

                const amiom::Tensor alloc_out = amiom::ops::apply_candidate_mask(d_scores, d_mask, b, &stream);
                CHECK(alloc_out.shape() == Shape{m, c});
                CHECK(alloc_out.dtype() == DataType::BF16);
                const auto alloc_bf16 = alloc_out.to_vector<amiom::BFloat16>(&stream);
                std::vector<std::uint16_t> alloc_bits(alloc_bf16.size());
                for (std::size_t i = 0u; i < alloc_bf16.size(); ++i) {
                    alloc_bits[i] = alloc_bf16[i].bits;
                }
                CHECK(alloc_bits == expected);

                amiom::Tensor d_out = amiom::create_device_tensor(Shape{m, c}, DataType::BF16, dev);
                amiom::ops::apply_candidate_mask(d_scores, d_mask, d_out, b, &stream);
                const auto pre_bf16 = d_out.to_vector<amiom::BFloat16>(&stream);
                std::vector<std::uint16_t> pre_bits(pre_bf16.size());
                for (std::size_t i = 0u; i < pre_bf16.size(); ++i) {
                    pre_bits[i] = pre_bf16[i].bits;
                }
                CHECK(pre_bits == expected);

                amiom::ops::apply_candidate_mask(d_scores, d_mask, d_scores, b, &stream);
                const auto inp_bf16 = d_scores.to_vector<amiom::BFloat16>(&stream);
                std::vector<std::uint16_t> inp_bits(inp_bf16.size());
                for (std::size_t i = 0u; i < inp_bf16.size(); ++i) {
                    inp_bits[i] = inp_bf16[i].bits;
                }
                CHECK(inp_bits == expected);
            }
        };

        struct MaskCase {
            std::size_t m;
            std::size_t c;
            std::size_t b;
        };
        const MaskCase cases[] = {
            {0u, 64u, 8u},
            {4u, 0u, 8u},
            {1u, 1u, 8u},
            {1u, 13u, 8u},      // non-multiple of B=8, decode NT
            {7u, 13u, 8u},      // non-multiple of B=8, multi-row
            {1u, 64u, 8u},      // exact u32x4 aligned
            {7u, 265u, 8u},     // non-multiple of B=8 and non-multiple of 32 blocks
            {3u, 265u, 3u},     // non-vectorizable B=3 scalar fallback
            {1u, 1029u, 1u},    // B=1 decode NT scalar fallback
            {4u, 4099u, 16u},   // B=16 + tail
            {1u, 131072u, 8u},  // DS4.1 128K decode NT (2D grid saturation)
            {2u, 131072u, 8u},  // DS4.1 128K multi-row
            {1u, 131075u, 8u},  // DS4.1 128K + non-multiple-of-B tail
        };
        for (const auto& cfg : cases) {
            run_mask_case(cfg.m, cfg.c, cfg.b);
        }
    }

    TEST_CASE("select_candidate_blocks and apply_candidate_mask support non-zero-offset views with sentinels") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);
        constexpr std::uint32_t kMaskPoison = 0xA5A55A5Au;
        constexpr std::int32_t kTopPoison = 0x3C3C1234;
        constexpr std::uint32_t kF32PoisonBits = 0x41234567u;
        constexpr std::uint16_t kBf16PoisonBits = 0x4123u;
        constexpr std::uint32_t kF32NegInfBits = 0xFF800000u;
        constexpr std::uint16_t kBf16NegInfBits = 0xFF80u;

        // Exercise both 16 B-aligned and non-16 B-aligned (element-aligned) offsets for F32 and BF16,
        // across M = 1 (decode NT) and M = 3 (multi-row), fast path and radix path.
        for (const DataType dt : {DataType::F32, DataType::BF16}) {
            const std::size_t elem_bytes = (dt == DataType::F32) ? 4u : 2u;
            const std::vector<std::size_t> lead_offsets =
                (dt == DataType::F32) ? std::vector<std::size_t>{1u, 3u, 4u} : std::vector<std::size_t>{1u, 5u, 8u};

            for (const std::size_t lead_elems : lead_offsets) {
                for (const std::size_t rows : {std::size_t{1u}, std::size_t{3u}}) {
                    constexpr std::size_t kB = 8u;
                    constexpr std::size_t kWidth = 300u;  // 38 blocks -> 2 mask words (non-multiple of 32)
                    const std::size_t num_blocks = compute_num_blocks(kWidth, kB, false);
                    const std::size_t mask_words = compute_mask_words(num_blocks);
                    constexpr std::size_t kGuardAfter = 16u;
                    const std::size_t total_elems = lead_elems + rows * kWidth + kGuardAfter;

                    // Fill outside view with +inf to catch any out-of-bounds read.
                    std::vector<float> scores_backing_f32(total_elems, std::numeric_limits<float>::infinity());
                    for (std::size_t r = 0u; r < rows; ++r) {
                        for (std::size_t j = 0u; j < kWidth; ++j) {
                            scores_backing_f32[lead_elems + r * kWidth + j] =
                                -12.0f + static_cast<float>((j * 7u + r * 13u) % 61u) * 0.25f;
                        }
                    }

                    std::vector<double> ref_in;
                    amiom::Tensor full_scores;
                    if (dt == DataType::F32) {
                        ref_in =
                            f32_to_f64(std::span<const float>{scores_backing_f32.data() + lead_elems, rows * kWidth});
                        full_scores = amiom::Tensor::from_vector(
                            std::span<const float>{scores_backing_f32},
                            Shape{total_elems},
                            DataType::F32,
                            dev,
                            &stream);
                    } else {
                        const auto bf16 = to_bf16_vec(scores_backing_f32);
                        ref_in = bf16_to_f64(std::span<const amiom::BFloat16>{bf16.data() + lead_elems, rows * kWidth});
                        full_scores = amiom::Tensor::from_vector(
                            std::span<const amiom::BFloat16>{bf16}, Shape{total_elems}, DataType::BF16, dev, &stream);
                    }
                    const amiom::Tensor scores_view =
                        full_scores.view(lead_elems * elem_bytes, Shape{rows, kWidth}, dt);

                    // Non-zero-offset compress_lens view with poisoned neighbors.
                    const std::size_t lens_lead = 3u;
                    std::vector<std::int32_t> lens_backing_host(lens_lead + rows + 4u, 0);
                    std::vector<std::int32_t> lens_host(rows);
                    for (std::size_t r = 0u; r < rows; ++r) {
                        lens_host[r] = static_cast<std::int32_t>(kWidth - r * 37u);
                        lens_backing_host[lens_lead + r] = lens_host[r];
                    }
                    const amiom::Tensor full_lens = amiom::Tensor::from_vector(
                        std::span<const std::int32_t>{lens_backing_host},
                        Shape{lens_backing_host.size()},
                        DataType::I32,
                        dev,
                        &stream);
                    const amiom::Tensor lens_view =
                        full_lens.view(lens_lead * sizeof(std::int32_t), Shape{rows}, DataType::I32);

                    for (const std::size_t kb : {std::size_t{10u}, std::size_t{64u}}) {
                        const std::size_t mask_lead = 5u;
                        const std::size_t mask_total = mask_lead + rows * mask_words + 6u;
                        std::vector<std::uint32_t> mask_init(mask_total, kMaskPoison);
                        amiom::Tensor full_mask = amiom::Tensor::from_vector(
                            std::span<const std::uint32_t>{mask_init}, Shape{mask_total}, DataType::U32, dev, &stream);
                        amiom::Tensor mask_view =
                            full_mask.view(mask_lead * sizeof(std::uint32_t), Shape{rows, mask_words}, DataType::U32);

                        const std::size_t top_lead = 7u;
                        const std::size_t top_total = top_lead + rows * kb + 9u;
                        std::vector<std::int32_t> top_init(top_total, kTopPoison);
                        amiom::Tensor full_top = amiom::Tensor::from_vector(
                            std::span<const std::int32_t>{top_init}, Shape{top_total}, DataType::I32, dev, &stream);
                        amiom::Tensor top_view =
                            full_top.view(top_lead * sizeof(std::int32_t), Shape{rows, kb}, DataType::I32);

                        amiom::ops::IndexCandidateOptions opts;
                        opts.block_size = kB;
                        opts.topk_blocks = kb;
                        opts.top_blocks_out = &top_view;

                        amiom::ops::select_candidate_blocks(scores_view, lens_view, mask_view, opts, &stream);

                        const RefSelectResult expected =
                            ref_select_candidate_blocks_f64(ref_in, rows, kWidth, lens_host, kB, kb, false);

                        const auto actual_mask = full_mask.to_vector<std::uint32_t>(&stream);
                        for (std::size_t i = 0u; i < mask_lead; ++i) {
                            CHECK(actual_mask[i] == kMaskPoison);
                        }
                        for (std::size_t i = 0u; i < rows * mask_words; ++i) {
                            CHECK(actual_mask[mask_lead + i] == expected.mask[i]);
                        }
                        for (std::size_t i = mask_lead + rows * mask_words; i < mask_total; ++i) {
                            CHECK(actual_mask[i] == kMaskPoison);
                        }

                        const auto actual_top = full_top.to_vector<std::int32_t>(&stream);
                        for (std::size_t i = 0u; i < top_lead; ++i) {
                            CHECK(actual_top[i] == kTopPoison);
                        }
                        for (std::size_t i = 0u; i < rows * kb; ++i) {
                            CHECK(actual_top[top_lead + i] == expected.top_blocks[i]);
                        }
                        for (std::size_t i = top_lead + rows * kb; i < top_total; ++i) {
                            CHECK(actual_top[i] == kTopPoison);
                        }

                        // Now verify apply_candidate_mask with non-zero-offset views + sentinel guards.
                        const std::size_t out_lead = lead_elems;
                        const std::size_t out_total = out_lead + rows * kWidth + kGuardAfter;
                        if (dt == DataType::F32) {
                            std::vector<float> out_init(out_total, std::bit_cast<float>(kF32PoisonBits));
                            amiom::Tensor full_out = amiom::Tensor::from_vector(
                                std::span<const float>{out_init}, Shape{out_total}, DataType::F32, dev, &stream);
                            amiom::Tensor out_view =
                                full_out.view(out_lead * sizeof(float), Shape{rows, kWidth}, DataType::F32);

                            amiom::ops::apply_candidate_mask(scores_view, mask_view, out_view, kB, &stream);

                            const auto actual_out = full_out.to_vector<float>(&stream);
                            for (std::size_t i = 0u; i < out_lead; ++i) {
                                CHECK(std::bit_cast<std::uint32_t>(actual_out[i]) == kF32PoisonBits);
                            }
                            for (std::size_t r = 0u; r < rows; ++r) {
                                for (std::size_t t = 0u; t < kWidth; ++t) {
                                    const std::size_t blk = t / kB;
                                    const bool keep =
                                        ((expected.mask[r * mask_words + (blk >> 5u)] >> (blk & 31u)) & 1u) != 0u;
                                    const std::uint32_t exp_bits =
                                        keep ? std::bit_cast<std::uint32_t>(
                                                   scores_backing_f32[lead_elems + r * kWidth + t])
                                             : kF32NegInfBits;
                                    CHECK(
                                        std::bit_cast<std::uint32_t>(actual_out[out_lead + r * kWidth + t]) ==
                                        exp_bits);
                                }
                            }
                            for (std::size_t i = out_lead + rows * kWidth; i < out_total; ++i) {
                                CHECK(std::bit_cast<std::uint32_t>(actual_out[i]) == kF32PoisonBits);
                            }
                        } else {
                            std::vector<amiom::BFloat16> out_init(out_total, amiom::BFloat16{kBf16PoisonBits});
                            amiom::Tensor full_out = amiom::Tensor::from_vector(
                                std::span<const amiom::BFloat16>{out_init},
                                Shape{out_total},
                                DataType::BF16,
                                dev,
                                &stream);
                            amiom::Tensor out_view =
                                full_out.view(out_lead * sizeof(amiom::BFloat16), Shape{rows, kWidth}, DataType::BF16);

                            amiom::ops::apply_candidate_mask(scores_view, mask_view, out_view, kB, &stream);

                            const auto src_bf16 = to_bf16_vec(scores_backing_f32);
                            const auto actual_out = full_out.to_vector<amiom::BFloat16>(&stream);
                            for (std::size_t i = 0u; i < out_lead; ++i) {
                                CHECK(actual_out[i].bits == kBf16PoisonBits);
                            }
                            for (std::size_t r = 0u; r < rows; ++r) {
                                for (std::size_t t = 0u; t < kWidth; ++t) {
                                    const std::size_t blk = t / kB;
                                    const bool keep =
                                        ((expected.mask[r * mask_words + (blk >> 5u)] >> (blk & 31u)) & 1u) != 0u;
                                    const std::uint16_t exp_bits =
                                        keep ? src_bf16[lead_elems + r * kWidth + t].bits : kBf16NegInfBits;
                                    CHECK(actual_out[out_lead + r * kWidth + t].bits == exp_bits);
                                }
                            }
                            for (std::size_t i = out_lead + rows * kWidth; i < out_total; ++i) {
                                CHECK(actual_out[i].bits == kBf16PoisonBits);
                            }
                        }
                    }
                }
            }
        }

        // Verify live device rejection of illegal aliasing on shared DeviceBuffer views.
        {
            amiom::Tensor arena = amiom::zeros(Shape{4096u}, DataType::U8, dev, &stream);
            amiom::Tensor s_v = arena.view(0u, Shape{2u, 64u}, DataType::F32);
            amiom::Tensor l_v = arena.view(512u, Shape{2u}, DataType::I32);
            amiom::Tensor m_v = arena.view(520u, Shape{2u, 1u}, DataType::U32);
            amiom::Tensor partial_out = arena.view(4u, Shape{2u, 64u}, DataType::F32);
            amiom::Tensor alias_mask_out = arena.view(0u, Shape{2u, 1u}, DataType::U32);

            CHECK_THROWS_AS(
                amiom::ops::select_candidate_blocks(s_v, l_v, alias_mask_out, {}, &stream), std::invalid_argument);
            CHECK_THROWS_AS(
                amiom::ops::apply_candidate_mask(s_v, m_v, partial_out, 8u, &stream), std::invalid_argument);
        }
    }

    TEST_CASE("Graph capture and repeated replay is zero-alloc and preserves poisoned pad rows for both ops") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);
        constexpr std::size_t kPadBefore = 2u;
        constexpr std::size_t kPadAfter = 3u;
        constexpr std::uint32_t kMaskPoison = 0xDEADBEEFu;
        constexpr std::int32_t kTopPoison = 0x5A5A4321;
        constexpr std::uint32_t kF32PoisonBits = 0x42424242u;
        constexpr std::uint16_t kBf16PoisonBits = 0x4242u;
        constexpr std::uint32_t kF32NegInfBits = 0xFF800000u;
        constexpr std::uint16_t kBf16NegInfBits = 0xFF80u;

        // Capture select_candidate_blocks + out-of-place apply_candidate_mask + in-place apply_candidate_mask
        // into one amiom::Graph and replay 3 times with mutated scores & compress_lens (including len == 0).
        auto run_graph_pipeline = [&](std::size_t rows,
                                      std::size_t width,
                                      std::size_t block_size,
                                      std::size_t topk_blocks,
                                      DataType dt) {
            const std::size_t num_blocks = compute_num_blocks(width, block_size, false);
            const std::size_t mask_words = compute_mask_words(num_blocks);
            const std::size_t elem_bytes = (dt == DataType::F32) ? 4u : 2u;

            amiom::Tensor d_scores = amiom::create_device_tensor(Shape{rows, width}, dt, dev);
            amiom::Tensor d_lens = amiom::create_device_tensor(Shape{rows}, DataType::I32, dev);

            // Padded backing buffers with poisoned rows before and after the captured view.
            const std::size_t padded_rows = kPadBefore + rows + kPadAfter;

            std::vector<std::uint32_t> mask_init(padded_rows * mask_words, kMaskPoison);
            amiom::Tensor mask_backing = amiom::Tensor::from_vector(
                std::span<const std::uint32_t>{mask_init}, Shape{padded_rows, mask_words}, DataType::U32, dev, &stream);
            amiom::Tensor d_mask_view = mask_backing.view(
                kPadBefore * mask_words * sizeof(std::uint32_t), Shape{rows, mask_words}, DataType::U32);

            std::vector<std::int32_t> top_init(padded_rows * topk_blocks, kTopPoison);
            amiom::Tensor top_backing = amiom::Tensor::from_vector(
                std::span<const std::int32_t>{top_init}, Shape{padded_rows, topk_blocks}, DataType::I32, dev, &stream);
            amiom::Tensor d_top_view = top_backing.view(
                kPadBefore * topk_blocks * sizeof(std::int32_t), Shape{rows, topk_blocks}, DataType::I32);

            amiom::Tensor out_backing;
            amiom::Tensor inp_backing;
            if (dt == DataType::F32) {
                std::vector<float> p(padded_rows * width, std::bit_cast<float>(kF32PoisonBits));
                out_backing = amiom::Tensor::from_vector(
                    std::span<const float>{p}, Shape{padded_rows, width}, DataType::F32, dev, &stream);
                inp_backing = amiom::Tensor::from_vector(
                    std::span<const float>{p}, Shape{padded_rows, width}, DataType::F32, dev, &stream);
            } else {
                std::vector<amiom::BFloat16> p(padded_rows * width, amiom::BFloat16{kBf16PoisonBits});
                out_backing = amiom::Tensor::from_vector(
                    std::span<const amiom::BFloat16>{p}, Shape{padded_rows, width}, DataType::BF16, dev, &stream);
                inp_backing = amiom::Tensor::from_vector(
                    std::span<const amiom::BFloat16>{p}, Shape{padded_rows, width}, DataType::BF16, dev, &stream);
            }
            amiom::Tensor d_out_view = out_backing.view(kPadBefore * width * elem_bytes, Shape{rows, width}, dt);
            amiom::Tensor d_inp_view = inp_backing.view(kPadBefore * width * elem_bytes, Shape{rows, width}, dt);

            stream.synchronize();
            const std::size_t alloc_before = dev.allocated_bytes();

            amiom::ops::IndexCandidateOptions opts;
            opts.block_size = block_size;
            opts.topk_blocks = topk_blocks;
            opts.top_blocks_out = &d_top_view;

            amiom::Graph graph(dev);
            graph.begin_capture(stream);
            amiom::ops::select_candidate_blocks(d_scores, d_lens, d_mask_view, opts, &stream);
            amiom::ops::apply_candidate_mask(d_scores, d_mask_view, d_out_view, block_size, &stream);
            amiom::ops::apply_candidate_mask(d_inp_view, d_mask_view, d_inp_view, block_size, &stream);
            graph.end_capture(stream);
            CHECK(dev.allocated_bytes() == alloc_before);

            for (std::size_t rep = 0u; rep < 3u; ++rep) {
                std::vector<float> host_f32(rows * width);
                std::vector<std::int32_t> host_lens(rows);
                for (std::size_t r = 0u; r < rows; ++r) {
                    if (rep == 2u && r == 0u) {
                        host_lens[r] = 0;  // Exercise zero-len replay inside the same captured graph.
                    } else {
                        host_lens[r] = static_cast<std::int32_t>(std::max<std::size_t>(
                            1u, width - ((rep * 131u + r * 29u) % std::max<std::size_t>(1u, width / 2u))));
                    }
                    for (std::size_t t = 0u; t < width; ++t) {
                        host_f32[r * width + t] =
                            -5.0f + static_cast<float>(((t * 17u + rep * 37u + r * 53u) % 89u)) * 0.25f;
                    }
                }

                std::vector<double> ref_in;
                std::vector<amiom::BFloat16> host_bf16;
                if (dt == DataType::F32) {
                    ref_in = f32_to_f64(host_f32);
                    amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{host_f32}), d_scores);
                    amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{host_f32}), d_inp_view);
                } else {
                    host_bf16 = to_bf16_vec(host_f32);
                    ref_in = bf16_to_f64(host_bf16);
                    amiom::copy_to_device(stream, std::as_bytes(std::span<const amiom::BFloat16>{host_bf16}), d_scores);
                    amiom::copy_to_device(
                        stream, std::as_bytes(std::span<const amiom::BFloat16>{host_bf16}), d_inp_view);
                }
                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::int32_t>{host_lens}), d_lens);

                graph.replay(stream);
                stream.synchronize();
                CHECK(dev.allocated_bytes() == alloc_before);

                const RefSelectResult expected =
                    ref_select_candidate_blocks_f64(ref_in, rows, width, host_lens, block_size, topk_blocks, false);

                // Verify mask_backing (active view + poisoned pad rows).
                const auto full_mask = mask_backing.to_vector<std::uint32_t>(&stream);
                std::size_t mask_pad_bad = 0u;
                std::size_t mask_val_bad = 0u;
                for (std::size_t i = 0u; i < kPadBefore * mask_words; ++i) {
                    mask_pad_bad += (full_mask[i] != kMaskPoison) ? 1u : 0u;
                }
                for (std::size_t i = 0u; i < rows * mask_words; ++i) {
                    mask_val_bad += (full_mask[kPadBefore * mask_words + i] != expected.mask[i]) ? 1u : 0u;
                }
                for (std::size_t i = (kPadBefore + rows) * mask_words; i < padded_rows * mask_words; ++i) {
                    mask_pad_bad += (full_mask[i] != kMaskPoison) ? 1u : 0u;
                }
                CHECK(mask_pad_bad == 0u);
                CHECK(mask_val_bad == 0u);

                // Verify top_backing (active view + poisoned pad rows).
                const auto full_top = top_backing.to_vector<std::int32_t>(&stream);
                std::size_t top_pad_bad = 0u;
                std::size_t top_val_bad = 0u;
                for (std::size_t i = 0u; i < kPadBefore * topk_blocks; ++i) {
                    top_pad_bad += (full_top[i] != kTopPoison) ? 1u : 0u;
                }
                for (std::size_t i = 0u; i < rows * topk_blocks; ++i) {
                    top_val_bad += (full_top[kPadBefore * topk_blocks + i] != expected.top_blocks[i]) ? 1u : 0u;
                }
                for (std::size_t i = (kPadBefore + rows) * topk_blocks; i < padded_rows * topk_blocks; ++i) {
                    top_pad_bad += (full_top[i] != kTopPoison) ? 1u : 0u;
                }
                CHECK(top_pad_bad == 0u);
                CHECK(top_val_bad == 0u);

                // Verify out-of-place and in-place masked outputs + poisoned pad rows.
                std::size_t out_pad_bad = 0u;
                std::size_t out_val_bad = 0u;
                std::size_t inp_pad_bad = 0u;
                std::size_t inp_val_bad = 0u;
                if (dt == DataType::F32) {
                    const auto full_out = out_backing.to_vector<float>(&stream);
                    const auto full_inp = inp_backing.to_vector<float>(&stream);
                    for (std::size_t i = 0u; i < kPadBefore * width; ++i) {
                        out_pad_bad += (std::bit_cast<std::uint32_t>(full_out[i]) != kF32PoisonBits) ? 1u : 0u;
                        inp_pad_bad += (std::bit_cast<std::uint32_t>(full_inp[i]) != kF32PoisonBits) ? 1u : 0u;
                    }
                    for (std::size_t r = 0u; r < rows; ++r) {
                        for (std::size_t t = 0u; t < width; ++t) {
                            const std::size_t blk = t / block_size;
                            const bool keep = ((expected.mask[r * mask_words + (blk >> 5u)] >> (blk & 31u)) & 1u) != 0u;
                            const std::uint32_t exp_bits =
                                keep ? std::bit_cast<std::uint32_t>(host_f32[r * width + t]) : kF32NegInfBits;
                            const std::size_t idx = (kPadBefore + r) * width + t;
                            out_val_bad += (std::bit_cast<std::uint32_t>(full_out[idx]) != exp_bits) ? 1u : 0u;
                            inp_val_bad += (std::bit_cast<std::uint32_t>(full_inp[idx]) != exp_bits) ? 1u : 0u;
                        }
                    }
                    for (std::size_t i = (kPadBefore + rows) * width; i < padded_rows * width; ++i) {
                        out_pad_bad += (std::bit_cast<std::uint32_t>(full_out[i]) != kF32PoisonBits) ? 1u : 0u;
                        inp_pad_bad += (std::bit_cast<std::uint32_t>(full_inp[i]) != kF32PoisonBits) ? 1u : 0u;
                    }
                } else {
                    const auto full_out = out_backing.to_vector<amiom::BFloat16>(&stream);
                    const auto full_inp = inp_backing.to_vector<amiom::BFloat16>(&stream);
                    for (std::size_t i = 0u; i < kPadBefore * width; ++i) {
                        out_pad_bad += (full_out[i].bits != kBf16PoisonBits) ? 1u : 0u;
                        inp_pad_bad += (full_inp[i].bits != kBf16PoisonBits) ? 1u : 0u;
                    }
                    for (std::size_t r = 0u; r < rows; ++r) {
                        for (std::size_t t = 0u; t < width; ++t) {
                            const std::size_t blk = t / block_size;
                            const bool keep = ((expected.mask[r * mask_words + (blk >> 5u)] >> (blk & 31u)) & 1u) != 0u;
                            const std::uint16_t exp_bits = keep ? host_bf16[r * width + t].bits : kBf16NegInfBits;
                            const std::size_t idx = (kPadBefore + r) * width + t;
                            out_val_bad += (full_out[idx].bits != exp_bits) ? 1u : 0u;
                            inp_val_bad += (full_inp[idx].bits != exp_bits) ? 1u : 0u;
                        }
                    }
                    for (std::size_t i = (kPadBefore + rows) * width; i < padded_rows * width; ++i) {
                        out_pad_bad += (full_out[i].bits != kBf16PoisonBits) ? 1u : 0u;
                        inp_pad_bad += (full_inp[i].bits != kBf16PoisonBits) ? 1u : 0u;
                    }
                }
                CHECK(out_pad_bad == 0u);
                CHECK(out_val_bad == 0u);
                CHECK(inp_pad_bad == 0u);
                CHECK(inp_val_bad == 0u);
            }
        };

        // Fast path (num_blocks = 32 <= K_B = 64), cached radix path (num_blocks = 512 > K_B = 64),
        // and DS4.1 uncached radix decode path (M = 1, C = 131072, B = 8, K_B = 2048).
        run_graph_pipeline(4u, 256u, 8u, 64u, DataType::F32);
        run_graph_pipeline(4u, 256u, 8u, 64u, DataType::BF16);
        run_graph_pipeline(3u, 4096u, 8u, 64u, DataType::F32);
        run_graph_pipeline(3u, 4096u, 8u, 64u, DataType::BF16);
        run_graph_pipeline(1u, 131072u, 8u, 2048u, DataType::BF16);
        run_graph_pipeline(1u, 131072u, 8u, 2048u, DataType::F32);
    }
}  // TEST_SUITE("device")
