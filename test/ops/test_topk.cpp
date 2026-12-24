// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
#include "amiom/ops/topk.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/topk/topk_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::index_topk_scratch_bytes;
using amiom::ops::kDefaultIndexTopk;
using amiom::ops::kDefaultTopkBlockSize;
using amiom::ops::kDefaultWindowSize;
using amiom::ops::detail::compute_index_topk_plan;
using amiom::ops::detail::IndexTopkPlan;
using amiom::ops::detail::IndexTopkValidated;
using amiom::ops::detail::kMaxTopkGridRows;
using amiom::ops::detail::kTopkChunkCols;
using amiom::ops::detail::kTopkScratchAlign;
using amiom::ops::detail::kWindowTopkThreads;
using amiom::ops::detail::TopkTensorMeta;
using amiom::ops::detail::validate_index_topk_inputs;
using amiom::ops::detail::validate_window_topk_inputs;
using amiom::ops::detail::WindowTopkValidated;

TopkTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer = nullptr,
    std::size_t byte_offset = 0u,
    std::size_t byte_size = 0u,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    return TopkTensorMeta{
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
    TEST_CASE("compute_index_topk_plan and index_topk_scratch_bytes geometry") {
        // k == 0 is invalid.
        CHECK_THROWS_AS((void)compute_index_topk_plan(1u, 16384u, 0u), std::invalid_argument);
        CHECK_THROWS_AS((void)index_topk_scratch_bytes(1u, 16384u, 0u), std::invalid_argument);

        // Zero rows: no-op, zero scratch, zero grids.
        {
            const IndexTopkPlan p = compute_index_topk_plan(0u, 131072u, 512u);
            CHECK_FALSE(p.use_split_k);
            CHECK(p.scratch_bytes == 0u);
            CHECK(p.single_grid_x == 0u);
            CHECK(p.split1_grid_x == 0u);
            CHECK(p.split1_grid_y == 0u);
            CHECK(p.split2_grid_x == 0u);
            CHECK(index_topk_scratch_bytes(0u, 131072u, 512u) == 0u);
        }

        // Single-CTA cases: C == 0, C == 1, C == 8192, or k >= 8192.
        for (const std::size_t cols : {std::size_t{0u}, std::size_t{1u}, std::size_t{512u}, std::size_t{8192u}}) {
            const IndexTopkPlan p1 = compute_index_topk_plan(1u, cols, 512u);
            CHECK_FALSE(p1.use_split_k);
            CHECK(p1.scratch_bytes == 0u);
            CHECK(p1.single_grid_x == 1u);
            CHECK(p1.use_nontemporal);
            CHECK(index_topk_scratch_bytes(1u, cols, 512u) == 0u);

            const IndexTopkPlan p4 = compute_index_topk_plan(4u, cols, 512u);
            CHECK_FALSE(p4.use_split_k);
            CHECK(p4.scratch_bytes == 0u);
            CHECK(p4.single_grid_x == 4u);
            CHECK_FALSE(p4.use_nontemporal);
        }

        // C > 8192 but k >= 8192 stays single-CTA (split-K offers no reduction).
        {
            const IndexTopkPlan p = compute_index_topk_plan(2u, 16384u, 8192u);
            CHECK_FALSE(p.use_split_k);
            CHECK(p.scratch_bytes == 0u);
            CHECK(p.single_grid_x == 2u);
            CHECK(index_topk_scratch_bytes(2u, 16384u, 8192u) == 0u);
        }

        // Split-K threshold: C = 8193 -> 2 splits of 8192.
        {
            const IndexTopkPlan p = compute_index_topk_plan(1u, 8193u, 512u);
            CHECK(p.use_split_k);
            CHECK(p.num_splits == 2u);
            CHECK(p.split_cols == kTopkChunkCols);
            CHECK(p.cand_bytes == std::size_t{2} * 512u * sizeof(std::uint64_t));
            CHECK(p.counts_offset == 8192u);
            CHECK(p.counts_bytes == 2u * sizeof(std::uint32_t));
            CHECK(p.scratch_bytes == kTopkScratchAlign + 8192u + 8u);
            CHECK(p.split1_grid_x == 2u);
            CHECK(p.split1_grid_y == 1u);
            CHECK(p.split2_grid_x == 1u);
            CHECK(p.use_nontemporal);
            CHECK(index_topk_scratch_bytes(1u, 8193u, 512u) == p.scratch_bytes);
        }

        // Alignment of counts_offset to 16 bytes when cand_bytes is not a multiple of 16 (3 * 1 * 8 = 24 -> 32).
        {
            const IndexTopkPlan p = compute_index_topk_plan(1u, 16385u, 1u);
            CHECK(p.use_split_k);
            CHECK(p.num_splits == 3u);
            CHECK(p.cand_bytes == 24u);
            CHECK(p.counts_offset == 32u);
            CHECK(p.counts_bytes == 12u);
            CHECK(p.scratch_bytes == kTopkScratchAlign + 32u + 12u);
            CHECK(index_topk_scratch_bytes(1u, 16385u, 1u) == 60u);
        }

        // DS4.1 decode 131072x512: 16 splits, 65536 B cand + 64 B counts + 16 B align = 65616 B.
        {
            const IndexTopkPlan p = compute_index_topk_plan(1u, 131072u, kDefaultIndexTopk);
            CHECK(p.use_split_k);
            CHECK(p.num_splits == 16u);
            CHECK(p.cand_bytes == 65536u);
            CHECK(p.counts_offset == 65536u);
            CHECK(p.counts_bytes == 64u);
            CHECK(p.scratch_bytes == 65616u);
            CHECK(p.split1_grid_x == 16u);
            CHECK(p.split1_grid_y == 1u);
            CHECK(p.split2_grid_x == 1u);
            CHECK(p.use_nontemporal);
            CHECK(index_topk_scratch_bytes(1u, 131072u) == 65616u);
        }

        // Multi-row grid capping at kMaxTopkGridRows (65535) and non-NT gating.
        {
            const std::size_t many_rows = static_cast<std::size_t>(kMaxTopkGridRows) + 5u;
            const IndexTopkPlan p = compute_index_topk_plan(many_rows, 16384u, 16u);
            CHECK(p.use_split_k);
            CHECK(p.single_grid_x == kMaxTopkGridRows);
            CHECK(p.split1_grid_x == 2u);
            CHECK(p.split1_grid_y == kMaxTopkGridRows);
            CHECK(p.split2_grid_x == kMaxTopkGridRows);
            CHECK_FALSE(p.use_nontemporal);
        }

        // Overflow in scratch byte calculation throws std::invalid_argument.
        {
            const std::size_t huge_rows = std::numeric_limits<std::size_t>::max() / 16u;
            CHECK_THROWS_AS((void)compute_index_topk_plan(huge_rows, 65536u, 512u), std::invalid_argument);
            CHECK_THROWS_AS((void)index_topk_scratch_bytes(huge_rows, 65536u, 512u), std::invalid_argument);
        }
    }

    TEST_CASE("validate_index_topk_inputs accepts valid combinations and disjoint views") {
        const int dev0 = 0;
        const int buf0 = 0;
        const int buf1 = 1;
        const int buf2 = 2;
        const int buf3 = 3;
        const int buf4 = 4;

        for (const DataType dt : {DataType::F32, DataType::BF16}) {
            const Shape sc_shape{4u, 16384u};
            const Shape out_shape{4u, 512u};
            const Shape len_shape{4u};
            // ceil(16384 / 8) = 2048 blocks -> ceil(2048 / 32) = 64 words.
            const Shape mask_shape{4u, 64u};
            const std::size_t req_scratch = index_topk_scratch_bytes(4u, 16384u, 512u);
            const Shape scratch_shape{req_scratch};

            const auto sc = make_meta(sc_shape, dt, &dev0, &buf0, 0u, amiom::byte_size(dt, sc_shape));
            const auto out =
                make_meta(out_shape, DataType::I32, &dev0, &buf1, 0u, amiom::byte_size(DataType::I32, out_shape));
            const auto lens =
                make_meta(len_shape, DataType::I32, &dev0, &buf2, 0u, amiom::byte_size(DataType::I32, len_shape));
            const auto mask =
                make_meta(mask_shape, DataType::U32, &dev0, &buf3, 0u, amiom::byte_size(DataType::U32, mask_shape));
            const auto scratch = make_meta(scratch_shape, DataType::U8, &dev0, &buf4, 0u, req_scratch);

            // Allocating overload uses split-K when beneficial.
            const IndexTopkValidated v_alloc =
                validate_index_topk_inputs(sc, nullptr, 512u, kDefaultTopkBlockSize, &lens, &mask, nullptr, &dev0);
            CHECK(v_alloc.rows == 4u);
            CHECK(v_alloc.cols == 16384u);
            CHECK(v_alloc.k == 512u);
            CHECK(v_alloc.mask_words == 64u);
            CHECK(v_alloc.use_split_k);

            // Preallocated without scratch stays single-CTA (zero-alloc).
            const IndexTopkValidated v_single =
                validate_index_topk_inputs(sc, &out, 0u, kDefaultTopkBlockSize, &lens, &mask, nullptr, &dev0);
            CHECK_FALSE(v_single.use_split_k);
            CHECK(v_single.k == 512u);

            // Preallocated with scratch uses split-K.
            const IndexTopkValidated v_split =
                validate_index_topk_inputs(sc, &out, 0u, kDefaultTopkBlockSize, &lens, &mask, &scratch, &dev0);
            CHECK(v_split.use_split_k);
        }

        // Edge shapes: M == 0, C == 0, non-power-of-two block_size = 7.
        {
            const Shape sc_m0{0u, 100u};
            const Shape out_m0{0u, 16u};
            const Shape mask_m0{0u, 1u};  // ceil(ceil(100/7)/32) = ceil(15/32) = 1
            const auto sc = make_meta(sc_m0, DataType::F32, &dev0, &buf0, 0u, 0u);
            const auto out = make_meta(out_m0, DataType::I32, &dev0, &buf1, 0u, 0u);
            const auto mask = make_meta(mask_m0, DataType::U32, &dev0, &buf2, 0u, 0u);
            const auto v = validate_index_topk_inputs(sc, &out, 0u, 7u, nullptr, &mask, nullptr, &dev0);
            CHECK(v.rows == 0u);
            CHECK(v.cols == 100u);
            CHECK(v.mask_words == 1u);
            CHECK_FALSE(v.use_split_k);
        }
        {
            const Shape sc_c0{3u, 0u};
            const Shape out_c0{3u, 8u};
            const Shape mask_c0{3u, 0u};
            const auto sc = make_meta(sc_c0, DataType::BF16, &dev0, &buf0, 0u, 0u);
            const auto out = make_meta(out_c0, DataType::I32, &dev0, &buf1, 0u, 96u);
            const auto mask = make_meta(mask_c0, DataType::U32, &dev0, &buf2, 0u, 0u);
            const auto v = validate_index_topk_inputs(sc, &out, 0u, 8u, nullptr, &mask, nullptr, &dev0);
            CHECK(v.rows == 3u);
            CHECK(v.cols == 0u);
            CHECK(v.mask_words == 0u);
            CHECK_FALSE(v.use_split_k);
        }

        // Disjoint same-buffer views (scores + out + scratch adjacent in one arena).
        {
            const Shape sc_s{1u, 16384u};
            const Shape out_s{1u, 16u};
            const std::size_t sc_b = amiom::byte_size(DataType::F32, sc_s);
            const std::size_t out_b = amiom::byte_size(DataType::I32, out_s);
            const std::size_t scr_b = index_topk_scratch_bytes(1u, 16384u, 16u);
            const Shape scr_s{scr_b};

            const auto sc = make_meta(sc_s, DataType::F32, &dev0, &buf0, 0u, sc_b);
            const auto out = make_meta(out_s, DataType::I32, &dev0, &buf0, sc_b, out_b);
            const auto scr = make_meta(scr_s, DataType::U8, &dev0, &buf0, sc_b + out_b, scr_b);
            CHECK_NOTHROW((void)validate_index_topk_inputs(sc, &out, 0u, 8u, nullptr, nullptr, &scr, &dev0));
        }
    }

    TEST_CASE("validate_index_topk_inputs rejects invalid layouts, dtypes, shapes, scratch, devices, and aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf0 = 0;
        const int buf1 = 1;
        const int buf2 = 2;
        const int buf3 = 3;
        const int buf4 = 4;

        const Shape sc_shape{2u, 16384u};
        const Shape out_shape{2u, 64u};
        const Shape len_shape{2u};
        const Shape mask_shape{2u, 64u};
        const std::size_t req_scr = index_topk_scratch_bytes(2u, 16384u, 64u);
        const Shape scr_shape{req_scr};

        const auto ok_sc =
            make_meta(sc_shape, DataType::F32, &dev0, &buf0, 0u, amiom::byte_size(DataType::F32, sc_shape));
        const auto ok_out =
            make_meta(out_shape, DataType::I32, &dev0, &buf1, 0u, amiom::byte_size(DataType::I32, out_shape));
        const auto ok_len =
            make_meta(len_shape, DataType::I32, &dev0, &buf2, 0u, amiom::byte_size(DataType::I32, len_shape));
        const auto ok_mask =
            make_meta(mask_shape, DataType::U32, &dev0, &buf3, 0u, amiom::byte_size(DataType::U32, mask_shape));
        const auto ok_scr = make_meta(scr_shape, DataType::U8, &dev0, &buf4, 0u, req_scr);

        // Uninitialized tensors.
        {
            auto bad = ok_sc;
            bad.has_buffer = false;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(bad, nullptr, 64u, 8u, nullptr, nullptr, nullptr, &dev0),
                std::invalid_argument);
        }

        // OpaquePacked on every tensor operand.
        {
            auto bad_sc = ok_sc;
            bad_sc.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(bad_sc, &ok_out, 0u, 8u, nullptr, nullptr, nullptr, &dev0),
                std::invalid_argument);

            auto bad_out = ok_out;
            bad_out.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &bad_out, 0u, 8u, nullptr, nullptr, nullptr, &dev0),
                std::invalid_argument);

            auto bad_len = ok_len;
            bad_len.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 8u, &bad_len, nullptr, nullptr, &dev0),
                std::invalid_argument);

            auto bad_mask = ok_mask;
            bad_mask.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 8u, nullptr, &bad_mask, nullptr, &dev0),
                std::invalid_argument);

            auto bad_scr = ok_scr;
            bad_scr.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 8u, nullptr, nullptr, &bad_scr, &dev0),
                std::invalid_argument);
        }

        // k == 0 and block_size == 0.
        {
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, nullptr, 0u, 8u, nullptr, nullptr, nullptr, &dev0),
                std::invalid_argument);
            const Shape out_k0{2u, 0u};
            const auto bad_out = make_meta(out_k0, DataType::I32, &dev0, &buf1, 0u, 0u);
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &bad_out, 0u, 8u, nullptr, nullptr, nullptr, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, nullptr, 64u, 0u, nullptr, nullptr, nullptr, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 0u, nullptr, &ok_mask, nullptr, &dev0),
                std::invalid_argument);
        }

        // Unsupported dtypes.
        for (const DataType dt : {DataType::F16, DataType::I32, DataType::U32, DataType::U8}) {
            auto bad_sc = ok_sc;
            bad_sc.dtype = dt;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(bad_sc, nullptr, 64u, 8u, nullptr, nullptr, nullptr, &dev0),
                std::invalid_argument);
        }
        {
            auto bad_out = ok_out;
            bad_out.dtype = DataType::U32;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &bad_out, 0u, 8u, nullptr, nullptr, nullptr, &dev0),
                std::invalid_argument);

            auto bad_len = ok_len;
            bad_len.dtype = DataType::U32;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 8u, &bad_len, nullptr, nullptr, &dev0),
                std::invalid_argument);

            auto bad_mask = ok_mask;
            bad_mask.dtype = DataType::I32;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 8u, nullptr, &bad_mask, nullptr, &dev0),
                std::invalid_argument);

            auto bad_scr = ok_scr;
            bad_scr.dtype = DataType::I32;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 8u, nullptr, nullptr, &bad_scr, &dev0),
                std::invalid_argument);
        }

        // Mismatched ranks, M, and mask widths.
        {
            const Shape s1d{16384u};
            const Shape s3d{1u, 2u, 16384u};
            const auto sc1 = make_meta(s1d, DataType::F32, &dev0, &buf0, 0u, 65536u);
            const auto sc3 = make_meta(s3d, DataType::F32, &dev0, &buf0, 0u, 131072u);
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(sc1, nullptr, 64u, 8u, nullptr, nullptr, nullptr, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(sc3, nullptr, 64u, 8u, nullptr, nullptr, nullptr, &dev0),
                std::invalid_argument);

            const Shape bad_out_m{3u, 64u};
            const auto o_m = make_meta(bad_out_m, DataType::I32, &dev0, &buf1, 0u, 768u);
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &o_m, 0u, 8u, nullptr, nullptr, nullptr, &dev0),
                std::invalid_argument);

            const Shape bad_len_m{3u};
            const Shape bad_len_2d{2u, 1u};
            const auto l_m = make_meta(bad_len_m, DataType::I32, &dev0, &buf2, 0u, 12u);
            const auto l_2d = make_meta(bad_len_2d, DataType::I32, &dev0, &buf2, 0u, 8u);
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 8u, &l_m, nullptr, nullptr, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 8u, &l_2d, nullptr, nullptr, &dev0),
                std::invalid_argument);

            const Shape bad_mask_w1{2u, 63u};
            const Shape bad_mask_w2{2u, 65u};
            const Shape bad_mask_m{3u, 64u};
            const auto mw1 = make_meta(bad_mask_w1, DataType::U32, &dev0, &buf3, 0u, 504u);
            const auto mw2 = make_meta(bad_mask_w2, DataType::U32, &dev0, &buf3, 0u, 520u);
            const auto mm = make_meta(bad_mask_m, DataType::U32, &dev0, &buf3, 0u, 768u);
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 8u, nullptr, &mw1, nullptr, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 8u, nullptr, &mw2, nullptr, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 8u, nullptr, &mm, nullptr, &dev0),
                std::invalid_argument);

            const Shape bad_scr_2d{1u, req_scr};
            const auto scr_2d = make_meta(bad_scr_2d, DataType::U8, &dev0, &buf4, 0u, req_scr);
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 8u, nullptr, nullptr, &scr_2d, &dev0),
                std::invalid_argument);
        }

        // Undersized scratch.
        {
            const Shape short_scr_shape{req_scr - 1u};
            const auto short_scr = make_meta(short_scr_shape, DataType::U8, &dev0, &buf4, 0u, req_scr - 1u);
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 8u, nullptr, nullptr, &short_scr, &dev0),
                std::invalid_argument);
        }

        // Device and stream mismatches.
        {
            auto d_out = ok_out;
            d_out.device = &dev1;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &d_out, 0u, 8u, nullptr, nullptr, nullptr, &dev0),
                std::invalid_argument);

            auto d_len = ok_len;
            d_len.device = &dev1;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 8u, &d_len, nullptr, nullptr, &dev0),
                std::invalid_argument);

            auto d_mask = ok_mask;
            d_mask.device = &dev1;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 8u, nullptr, &d_mask, nullptr, &dev0),
                std::invalid_argument);

            auto d_scr = ok_scr;
            d_scr.device = &dev1;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 8u, nullptr, nullptr, &d_scr, &dev0),
                std::invalid_argument);

            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 8u, nullptr, nullptr, nullptr, &dev1),
                std::invalid_argument);
        }

        // Output and scratch aliasing.
        {
            auto alias_out_sc = ok_out;
            alias_out_sc.buffer = &buf0;
            alias_out_sc.byte_offset = 16u;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &alias_out_sc, 0u, 8u, nullptr, nullptr, nullptr, &dev0),
                std::invalid_argument);

            auto alias_out_len = ok_out;
            alias_out_len.buffer = &buf2;
            alias_out_len.byte_offset = 0u;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &alias_out_len, 0u, 8u, &ok_len, nullptr, nullptr, &dev0),
                std::invalid_argument);

            auto alias_out_mask = ok_out;
            alias_out_mask.buffer = &buf3;
            alias_out_mask.byte_offset = 4u;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &alias_out_mask, 0u, 8u, nullptr, &ok_mask, nullptr, &dev0),
                std::invalid_argument);

            auto alias_scr_out = ok_scr;
            alias_scr_out.buffer = &buf1;
            alias_scr_out.byte_offset = 0u;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 8u, nullptr, nullptr, &alias_scr_out, &dev0),
                std::invalid_argument);

            auto alias_scr_sc = ok_scr;
            alias_scr_sc.buffer = &buf0;
            alias_scr_sc.byte_offset = 128u;
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(ok_sc, &ok_out, 0u, 8u, nullptr, nullptr, &alias_scr_sc, &dev0),
                std::invalid_argument);
        }

        // C > INT32_MAX rejected.
        {
            const std::size_t too_big = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) + 1u;
            const Shape sc_big{1u, too_big};
            const auto big = make_meta(sc_big, DataType::BF16, &dev0, &buf0, 0u, 0u);
            CHECK_THROWS_AS(
                (void)validate_index_topk_inputs(big, nullptr, 512u, 8u, nullptr, nullptr, nullptr, &dev0),
                std::invalid_argument);
        }
    }

    TEST_CASE("validate_window_topk_inputs accepts valid shapes and rejects invalid parameters") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf0 = 0;

        // Prefill (start_pos == 0): win_cols = min(seqlen, window_size).
        {
            const auto v_short = validate_window_topk_inputs(kDefaultWindowSize, 2u, 5u, 0u, &dev0, nullptr, &dev0);
            CHECK(v_short.bsz == 2u);
            CHECK(v_short.seqlen == 5u);
            CHECK(v_short.win_cols == 5u);
            CHECK(v_short.grid_x == 1u);
            CHECK(v_short.block_x == kWindowTopkThreads);

            const auto v_long = validate_window_topk_inputs(kDefaultWindowSize, 2u, 260u, 0u, &dev0, nullptr, nullptr);
            CHECK(v_long.win_cols == 128u);
            CHECK(v_long.grid_x == (2u * 260u * 128u + kWindowTopkThreads - 1u) / kWindowTopkThreads);
        }

        // Decode / verify (start_pos > 0): win_cols = window_size.
        {
            const Shape out_shape{3u, 4u, 128u};
            const auto out =
                make_meta(out_shape, DataType::I32, &dev0, &buf0, 0u, amiom::byte_size(DataType::I32, out_shape));
            const auto v = validate_window_topk_inputs(128u, 0u, 4u, 513u, &dev0, &out, &dev0);
            CHECK(v.bsz == 3u);
            CHECK(v.seqlen == 4u);
            CHECK(v.win_cols == 128u);
            CHECK(v.start_pos == 513u);
        }

        // Zero bsz or zero seqlen are valid no-ops.
        {
            const auto v0 = validate_window_topk_inputs(128u, 0u, 4u, 10u, &dev0, nullptr, &dev0);
            CHECK(v0.grid_x == 0u);
            CHECK(v0.block_x == 0u);

            const Shape s_zero{2u, 0u, 0u};
            const auto out0 = make_meta(s_zero, DataType::I32, &dev0, &buf0, 0u, 0u);
            const auto v1 = validate_window_topk_inputs(128u, 0u, 0u, 0u, &dev0, &out0, &dev0);
            CHECK(v1.bsz == 2u);
            CHECK(v1.seqlen == 0u);
            CHECK(v1.win_cols == 0u);
            CHECK(v1.grid_x == 0u);
        }

        // Rejections.
        {
            // window_size == 0.
            CHECK_THROWS_AS(
                (void)validate_window_topk_inputs(0u, 1u, 4u, 0u, &dev0, nullptr, &dev0), std::invalid_argument);
            // stream device mismatch.
            CHECK_THROWS_AS(
                (void)validate_window_topk_inputs(128u, 1u, 4u, 0u, &dev0, nullptr, &dev1), std::invalid_argument);

            // out OpaquePacked, wrong dtype, wrong rank, wrong seqlen, wrong win_cols, device mismatch.
            const Shape ok_s{2u, 4u, 4u};
            const auto ok_out = make_meta(ok_s, DataType::I32, &dev0, &buf0, 0u, 128u);

            auto bad_layout = ok_out;
            bad_layout.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_window_topk_inputs(128u, 0u, 4u, 0u, &dev0, &bad_layout, &dev0), std::invalid_argument);

            auto bad_dtype = ok_out;
            bad_dtype.dtype = DataType::F32;
            CHECK_THROWS_AS(
                (void)validate_window_topk_inputs(128u, 0u, 4u, 0u, &dev0, &bad_dtype, &dev0), std::invalid_argument);

            const Shape s2d{4u, 4u};
            const auto bad_rank = make_meta(s2d, DataType::I32, &dev0, &buf0, 0u, 64u);
            CHECK_THROWS_AS(
                (void)validate_window_topk_inputs(128u, 0u, 4u, 0u, &dev0, &bad_rank, &dev0), std::invalid_argument);

            const Shape bad_seq{2u, 5u, 4u};
            const auto o_seq = make_meta(bad_seq, DataType::I32, &dev0, &buf0, 0u, 160u);
            CHECK_THROWS_AS(
                (void)validate_window_topk_inputs(128u, 0u, 4u, 0u, &dev0, &o_seq, &dev0), std::invalid_argument);

            const Shape bad_cols{2u, 4u, 128u};
            const auto o_cols = make_meta(bad_cols, DataType::I32, &dev0, &buf0, 0u, 4096u);
            CHECK_THROWS_AS(
                (void)validate_window_topk_inputs(128u, 0u, 4u, 0u, &dev0, &o_cols, &dev0), std::invalid_argument);

            CHECK_THROWS_AS(
                (void)validate_window_topk_inputs(128u, 0u, 4u, 10u, &dev0, &ok_out, &dev0), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_window_topk_inputs(128u, 0u, 4u, 0u, &dev0, &ok_out, &dev1), std::invalid_argument);
        }
    }
}  // TEST_SUITE("host")

namespace {

std::vector<std::int32_t> ref_window_topk_idxs(
    std::size_t window_size, std::size_t bsz, std::size_t seqlen, std::size_t start_pos) {
    const std::size_t win_cols = (start_pos == 0u) ? std::min(seqlen, window_size) : window_size;
    std::vector<std::int32_t> out(bsz * seqlen * win_cols, -1);
    for (std::size_t b = 0u; b < bsz; ++b) {
        for (std::size_t s = 0u; s < seqlen; ++s) {
            const std::size_t row_off = (b * seqlen + s) * win_cols;
            if (start_pos == 0u) {
                const std::size_t base = (s + 1u > window_size) ? (s + 1u - window_size) : 0u;
                for (std::size_t j = 0u; j < win_cols; ++j) {
                    const std::size_t idx = base + j;
                    out[row_off + j] = (idx > s) ? -1 : static_cast<std::int32_t>(idx);
                }
            } else {
                const std::uint64_t p = static_cast<std::uint64_t>(start_pos) + static_cast<std::uint64_t>(s);
                const std::uint64_t oldest = (p % static_cast<std::uint64_t>(window_size)) + 1u;
                for (std::size_t j = 0u; j < win_cols; ++j) {
                    const std::uint64_t slot =
                        (oldest + static_cast<std::uint64_t>(j)) % static_cast<std::uint64_t>(window_size);
                    out[row_off + j] = (slot > p) ? -1 : static_cast<std::int32_t>(slot);
                }
            }
        }
    }
    return out;
}

std::vector<std::int32_t> ref_index_topk_fp64(
    std::span<const double> scores,
    std::size_t rows,
    std::size_t cols,
    std::size_t k,
    std::int32_t window_offset = 0,
    std::span<const std::int32_t> compress_lens = {},
    std::span<const std::uint32_t> candidate_mask = {},
    std::size_t block_size = kDefaultTopkBlockSize) {
    const std::size_t num_blocks = (cols == 0u) ? 0u : (1u + (cols - 1u) / block_size);
    const std::size_t mask_words = candidate_mask.empty() ? 0u : ((num_blocks + 31u) / 32u);
    std::vector<std::int32_t> out(rows * k, -1);
    for (std::size_t m = 0u; m < rows; ++m) {
        std::size_t limit = cols;
        if (!compress_lens.empty()) {
            const std::int32_t raw_lim = compress_lens[m];
            limit = (raw_lim <= 0) ? 0u : std::min(cols, static_cast<std::size_t>(raw_lim));
        }
        std::vector<std::pair<double, std::size_t>> valid;
        valid.reserve(limit);
        for (std::size_t t = 0u; t < limit; ++t) {
            if (!candidate_mask.empty()) {
                const std::size_t b = t / block_size;
                const std::uint32_t word = candidate_mask[m * mask_words + (b >> 5u)];
                if (((word >> (b & 31u)) & 1u) == 0u) {
                    continue;
                }
            }
            const double v = scores[m * cols + t];
            if (std::isnan(v) || v == -std::numeric_limits<double>::infinity()) {
                continue;
            }
            valid.emplace_back(v + 0.0, t);
        }
        const std::size_t n_sel = std::min(k, valid.size());
        std::partial_sort(
            valid.begin(),
            valid.begin() + static_cast<std::ptrdiff_t>(n_sel),
            valid.end(),
            [](const auto& a, const auto& b) {
                if (a.first != b.first) {
                    return a.first > b.first;
                }
                return a.second < b.second;
            });
        std::vector<std::size_t> selected;
        selected.reserve(n_sel);
        for (std::size_t i = 0u; i < n_sel; ++i) {
            selected.push_back(valid[i].second);
        }
        std::sort(selected.begin(), selected.end());
        for (std::size_t i = 0u; i < n_sel; ++i) {
            out[m * k + i] = static_cast<std::int32_t>(selected[i]) + window_offset;
        }
    }
    return out;
}

std::vector<double> f32_to_fp64(std::span<const float> src) {
    std::vector<double> dst(src.size());
    for (std::size_t i = 0u; i < src.size(); ++i) {
        dst[i] = static_cast<double>(src[i]);
    }
    return dst;
}

std::vector<amiom::BFloat16> f32_to_bf16(std::span<const float> src) {
    std::vector<amiom::BFloat16> dst(src.size());
    for (std::size_t i = 0u; i < src.size(); ++i) {
        dst[i] = amiom::BFloat16::from_float_rne(src[i]);
    }
    return dst;
}

std::vector<double> bf16_to_fp64(std::span<const amiom::BFloat16> src) {
    std::vector<double> dst(src.size());
    for (std::size_t i = 0u; i < src.size(); ++i) {
        dst[i] = static_cast<double>(src[i].to_float());
    }
    return dst;
}

void check_ascending_and_sentinels(std::span<const std::int32_t> out, std::size_t rows, std::size_t k) {
    REQUIRE(out.size() == rows * k);
    for (std::size_t m = 0u; m < rows; ++m) {
        bool seen_sentinel = false;
        std::int32_t prev = std::numeric_limits<std::int32_t>::min();
        for (std::size_t j = 0u; j < k; ++j) {
            const std::int32_t val = out[m * k + j];
            if (val == -1) {
                seen_sentinel = true;
            } else {
                CHECK_FALSE(seen_sentinel);
                if (j > 0u) {
                    CHECK(val > prev);
                }
                prev = val;
            }
        }
    }
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("window_topk_idxs matches model.py formula across prefill, decode, verify, and empty shapes") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);

        // Prefill (start_pos == 0).
        for (const std::size_t window_size : {std::size_t{4u}, kDefaultWindowSize}) {
            for (const std::size_t bsz : {std::size_t{1u}, std::size_t{3u}}) {
                for (const std::size_t seqlen :
                     {std::size_t{1u}, std::size_t{5u}, std::size_t{128u}, std::size_t{260u}}) {
                    const auto expected = ref_window_topk_idxs(window_size, bsz, seqlen, 0u);
                    const std::size_t win_cols = std::min(seqlen, window_size);

                    const amiom::Tensor alloc_out =
                        amiom::ops::window_topk_idxs(dev, window_size, bsz, seqlen, 0u, &stream);
                    CHECK(alloc_out.shape() == Shape{bsz, seqlen, win_cols});
                    CHECK(alloc_out.to_vector<std::int32_t>(&stream) == expected);

                    amiom::Tensor pre_out =
                        amiom::create_device_tensor(Shape{bsz, seqlen, win_cols}, DataType::I32, dev);
                    amiom::ops::window_topk_idxs(window_size, seqlen, 0u, pre_out, &stream);
                    CHECK(pre_out.to_vector<std::int32_t>(&stream) == expected);
                }
            }
        }

        // Decode and speculative verify (start_pos > 0).
        for (const std::size_t start_pos :
             {std::size_t{1u}, std::size_t{63u}, std::size_t{127u}, std::size_t{128u}, std::size_t{513u}}) {
            for (const std::size_t seqlen : {std::size_t{1u}, std::size_t{4u}}) {
                for (const std::size_t bsz : {std::size_t{1u}, std::size_t{3u}}) {
                    const auto expected = ref_window_topk_idxs(kDefaultWindowSize, bsz, seqlen, start_pos);

                    const amiom::Tensor alloc_out =
                        amiom::ops::window_topk_idxs(dev, kDefaultWindowSize, bsz, seqlen, start_pos, &stream);
                    CHECK(alloc_out.shape() == Shape{bsz, seqlen, kDefaultWindowSize});
                    CHECK(alloc_out.to_vector<std::int32_t>(&stream) == expected);

                    amiom::Tensor pre_out =
                        amiom::create_device_tensor(Shape{bsz, seqlen, kDefaultWindowSize}, DataType::I32, dev);
                    amiom::ops::window_topk_idxs(kDefaultWindowSize, seqlen, start_pos, pre_out, &stream);
                    CHECK(pre_out.to_vector<std::int32_t>(&stream) == expected);
                }
            }
        }

        // Small window ring wraparound sanity check.
        for (const std::size_t start_pos : {std::size_t{1u}, std::size_t{3u}, std::size_t{4u}, std::size_t{7u}}) {
            const auto expected = ref_window_topk_idxs(4u, 2u, 3u, start_pos);
            const amiom::Tensor out = amiom::ops::window_topk_idxs(dev, 4u, 2u, 3u, start_pos, &stream);
            CHECK(out.to_vector<std::int32_t>(&stream) == expected);
        }

        // Zero bsz / seqlen no-ops.
        {
            const amiom::Tensor z_bsz = amiom::ops::window_topk_idxs(dev, 128u, 0u, 4u, 10u, &stream);
            CHECK(z_bsz.shape() == Shape{0u, 4u, 128u});
            CHECK(z_bsz.numel() == 0u);

            const amiom::Tensor z_seq = amiom::ops::window_topk_idxs(dev, 128u, 2u, 0u, 0u, &stream);
            CHECK(z_seq.shape() == Shape{2u, 0u, 0u});
            CHECK(z_seq.numel() == 0u);
        }
    }

    TEST_CASE("window_topk_idxs respects non-zero-offset views and zero-alloc Graph replay") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);
        constexpr std::int32_t kPoison = 0x3C3C7711;
        constexpr std::size_t kGuardBefore = 17u;
        constexpr std::size_t kGuardAfter = 23u;

        // Prefill view with guards.
        {
            constexpr std::size_t kBsz = 2u;
            constexpr std::size_t kSeq = 6u;
            constexpr std::size_t kWin = 4u;
            const std::size_t inner_elems = kBsz * kSeq * kWin;
            const std::size_t total_elems = kGuardBefore + inner_elems + kGuardAfter;

            std::vector<std::int32_t> init(total_elems, kPoison);
            amiom::Tensor backing = amiom::Tensor::from_vector(
                std::span<const std::int32_t>{init}, Shape{total_elems}, DataType::I32, dev, &stream);
            amiom::Tensor out_view =
                backing.view(kGuardBefore * sizeof(std::int32_t), Shape{kBsz, kSeq, kWin}, DataType::I32);

            amiom::ops::window_topk_idxs(kWin, kSeq, 0u, out_view, &stream);
            const auto actual = backing.to_vector<std::int32_t>(&stream);
            const auto expected = ref_window_topk_idxs(kWin, kBsz, kSeq, 0u);
            for (std::size_t i = 0u; i < kGuardBefore; ++i) {
                CHECK(actual[i] == kPoison);
            }
            for (std::size_t i = 0u; i < inner_elems; ++i) {
                CHECK(actual[kGuardBefore + i] == expected[i]);
            }
            for (std::size_t i = kGuardBefore + inner_elems; i < total_elems; ++i) {
                CHECK(actual[i] == kPoison);
            }
        }

        // Graph capture + repeated replay (decode/verify) with poisoned pad rows outside view.
        {
            constexpr std::size_t kBsz = 2u;
            constexpr std::size_t kSeq = 4u;
            constexpr std::size_t kWin = kDefaultWindowSize;
            constexpr std::size_t kStartPos = 127u;
            const std::size_t inner_elems = kBsz * kSeq * kWin;
            const std::size_t total_elems = kGuardBefore + inner_elems + kGuardAfter;

            std::vector<std::int32_t> init(total_elems, kPoison);
            amiom::Tensor backing = amiom::Tensor::from_vector(
                std::span<const std::int32_t>{init}, Shape{total_elems}, DataType::I32, dev, &stream);
            amiom::Tensor out_view =
                backing.view(kGuardBefore * sizeof(std::int32_t), Shape{kBsz, kSeq, kWin}, DataType::I32);

            const std::size_t alloc_before = dev.allocated_bytes();
            amiom::Graph graph(dev);
            graph.begin_capture(stream);
            amiom::ops::window_topk_idxs(kWin, kSeq, kStartPos, out_view, &stream);
            graph.end_capture(stream);
            CHECK(dev.allocated_bytes() == alloc_before);

            const auto expected = ref_window_topk_idxs(kWin, kBsz, kSeq, kStartPos);
            for (int rep = 0; rep < 3; ++rep) {
                // Overwrite inside view with poison before each replay to confirm replay writes all elements.
                std::vector<std::int32_t> reset(total_elems, kPoison);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::int32_t>{reset}), backing);

                graph.replay(stream);
                stream.synchronize();
                CHECK(dev.allocated_bytes() == alloc_before);

                const auto actual = backing.to_vector<std::int32_t>(&stream);
                for (std::size_t i = 0u; i < kGuardBefore; ++i) {
                    CHECK(actual[i] == kPoison);
                }
                for (std::size_t i = 0u; i < inner_elems; ++i) {
                    CHECK(actual[kGuardBefore + i] == expected[i]);
                }
                for (std::size_t i = kGuardBefore + inner_elems; i < total_elems; ++i) {
                    CHECK(actual[i] == kPoison);
                }
            }
        }
    }

    TEST_CASE("index_topk single_cta matches fp64 reference across F32/BF16, shapes, k, and window_offset") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);
        std::mt19937 rng(0x13579BDFu);
        std::uniform_real_distribution<float> dist(-20.0f, 20.0f);

        struct ShapeCase {
            std::size_t rows;
            std::size_t cols;
            std::size_t k;
            std::int32_t window_offset;
        };
        const ShapeCase cases[] = {
            {0u, 512u, 16u, 0},
            {1u, 0u, 16u, 0},
            {7u, 0u, 512u, 128},
            {1u, 1u, 1u, 0},
            {1u, 1u, 16u, 128},
            {7u, 17u, 1u, 0},
            {7u, 17u, 16u, 128},
            {7u, 17u, 512u, 4096},
            {1u, 512u, 512u, 0},
            {1u, 512u, 640u, 128},
            {32u, 512u, 16u, 4096},
            {1u, 4096u, 1u, 0},
            {1u, 4096u, 16u, 128},
            {1u, 4096u, 512u, 4096},
            {1u, 4096u, 640u, 0},
            {7u, 4096u, 512u, 128},
            {32u, 4096u, 512u, 4096},
            // C > 8192 with scratch == nullptr exercises single-CTA multi-chunk streaming.
            {1u, 16384u, 512u, 128},
            {7u, 16384u, 640u, 4096},
        };

        for (const ShapeCase& sc : cases) {
            std::vector<float> host_f32(sc.rows * sc.cols);
            for (float& v : host_f32) {
                v = dist(rng);
            }
            const auto host_bf16 = f32_to_bf16(host_f32);

            amiom::ops::TopkOptions opts{};
            opts.window_offset = sc.window_offset;

            // F32 check.
            {
                const auto expected =
                    ref_index_topk_fp64(f32_to_fp64(host_f32), sc.rows, sc.cols, sc.k, sc.window_offset);
                amiom::Tensor d_scores =
                    (sc.rows * sc.cols == 0u)
                        ? amiom::create_device_tensor(Shape{sc.rows, sc.cols}, DataType::F32, dev)
                        : amiom::Tensor::from_vector(
                              std::span<const float>{host_f32}, Shape{sc.rows, sc.cols}, DataType::F32, dev, &stream);

                amiom::Tensor d_out = amiom::create_device_tensor(Shape{sc.rows, sc.k}, DataType::I32, dev);
                amiom::ops::index_topk(d_scores, d_out, opts, nullptr, &stream);
                const auto actual = d_out.to_vector<std::int32_t>(&stream);
                CHECK(actual == expected);
                check_ascending_and_sentinels(actual, sc.rows, sc.k);

                if (sc.cols <= kTopkChunkCols) {
                    const amiom::Tensor alloc_out = amiom::ops::index_topk(d_scores, sc.k, opts, &stream);
                    CHECK(alloc_out.to_vector<std::int32_t>(&stream) == expected);
                }
            }

            // BF16 check.
            {
                const auto expected =
                    ref_index_topk_fp64(bf16_to_fp64(host_bf16), sc.rows, sc.cols, sc.k, sc.window_offset);
                amiom::Tensor d_scores = (sc.rows * sc.cols == 0u)
                                             ? amiom::create_device_tensor(Shape{sc.rows, sc.cols}, DataType::BF16, dev)
                                             : amiom::Tensor::from_vector(
                                                   std::span<const amiom::BFloat16>{host_bf16},
                                                   Shape{sc.rows, sc.cols},
                                                   DataType::BF16,
                                                   dev,
                                                   &stream);

                amiom::Tensor d_out = amiom::create_device_tensor(Shape{sc.rows, sc.k}, DataType::I32, dev);
                amiom::ops::index_topk(d_scores, d_out, opts, nullptr, &stream);
                const auto actual = d_out.to_vector<std::int32_t>(&stream);
                CHECK(actual == expected);
                check_ascending_and_sentinels(actual, sc.rows, sc.k);

                if (sc.cols <= kTopkChunkCols) {
                    const amiom::Tensor alloc_out = amiom::ops::index_topk(d_scores, sc.k, opts, &stream);
                    CHECK(alloc_out.to_vector<std::int32_t>(&stream) == expected);
                }
            }
        }
    }

    TEST_CASE("index_topk single_cta handles edge cases, massive ties, +inf, compress_lens, and candidate_mask") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);

        constexpr std::size_t kRows = 9u;
        constexpr std::size_t kCols = 4096u;
        constexpr std::size_t kK = 512u;
        const float pos_inf = std::numeric_limits<float>::infinity();
        const float neg_inf = -std::numeric_limits<float>::infinity();
        const float qnan_pos = std::bit_cast<float>(std::uint32_t{0x7FC00001u});
        const float qnan_neg = std::bit_cast<float>(std::uint32_t{0xFFC00001u});
        const float pos_zero = 0.0f;
        const float neg_zero = -0.0f;
        const float sub_pos = std::numeric_limits<float>::denorm_min();
        const float sub_neg = -std::numeric_limits<float>::denorm_min();

        std::vector<float> scores(kRows * kCols, neg_inf);
        auto row = [&](std::size_t r) { return std::span<float>{scores.data() + r * kCols, kCols}; };

        // Row 0: all -inf -> all -1.
        // Row 1: all NaN (both signs) -> all -1.
        for (std::size_t j = 0u; j < kCols; ++j) {
            row(1)[j] = (j % 2u == 0u) ? qnan_pos : qnan_neg;
        }
        // Row 2: compress_lens == 0 despite +inf values -> all -1.
        for (std::size_t j = 0u; j < kCols; ++j) {
            row(2)[j] = pos_inf;
        }
        // Row 3: negative compress_lens == -7 -> clamped to 0 -> all -1.
        for (std::size_t j = 0u; j < kCols; ++j) {
            row(3)[j] = 10.0f;
        }
        // Row 4: n_valid < k (only 13 valid elements scattered among -inf and NaN).
        for (std::size_t j = 0u; j < kCols; ++j) {
            row(4)[j] = (j % 3u == 0u) ? qnan_pos : neg_inf;
        }
        for (std::size_t p :
             {std::size_t{0u},
              std::size_t{7u},
              std::size_t{8u},
              std::size_t{63u},
              std::size_t{511u},
              std::size_t{512u},
              std::size_t{1024u},
              std::size_t{2047u},
              std::size_t{2048u},
              std::size_t{3000u},
              std::size_t{4090u},
              std::size_t{4094u},
              std::size_t{4095u}}) {
            row(4)[p] = -100.0f + static_cast<float>(p) * 0.01f;
        }
        // Row 5: massive ties at threshold with -0.0 and +0.0 interleaved; 100 strictly greater.
        for (std::size_t j = 0u; j < kCols; ++j) {
            row(5)[j] = (j % 2u == 0u) ? neg_zero : pos_zero;
        }
        for (std::size_t j = 0u; j < 100u; ++j) {
            row(5)[j * 37u + 13u] = 2.5f;
        }
        // Row 6: +inf ranked highest, multiple +inf ties, mixed with FLT_MAX, NaN, -inf.
        for (std::size_t j = 0u; j < kCols; ++j) {
            row(6)[j] = (j % 5u == 0u) ? qnan_neg : -5.0f;
        }
        for (std::size_t j = 0u; j < 600u; ++j) {
            row(6)[j * 6u + 1u] = pos_inf;
        }
        row(6)[0u] = std::numeric_limits<float>::max();
        // Row 7: subnormals and extremal finite floats (F32 exact ordering).
        for (std::size_t j = 0u; j < kCols; ++j) {
            row(7)[j] = -std::numeric_limits<float>::max();
        }
        for (std::size_t j = 0u; j < 200u; ++j) {
            row(7)[100u + j * 3u] = sub_neg;
            row(7)[101u + j * 3u] = (j % 2u == 0u) ? neg_zero : pos_zero;
            row(7)[102u + j * 3u] = sub_pos;
        }
        // Row 8: compress_lens > C clamped to C, all equal constant value -> first k columns 0..511.
        for (std::size_t j = 0u; j < kCols; ++j) {
            row(8)[j] = -3.25f;
        }

        const std::vector<std::int32_t> lens{
            static_cast<std::int32_t>(kCols),
            static_cast<std::int32_t>(kCols),
            0,
            -7,
            static_cast<std::int32_t>(kCols),
            static_cast<std::int32_t>(kCols),
            static_cast<std::int32_t>(kCols),
            static_cast<std::int32_t>(kCols),
            static_cast<std::int32_t>(kCols) + 500,
        };

        // Multi-row F32 + compress_lens.
        {
            const auto expected = ref_index_topk_fp64(f32_to_fp64(scores), kRows, kCols, kK, 128, lens);
            amiom::Tensor d_scores = amiom::Tensor::from_vector(
                std::span<const float>{scores}, Shape{kRows, kCols}, DataType::F32, dev, &stream);
            amiom::Tensor d_lens = amiom::Tensor::from_vector(
                std::span<const std::int32_t>{lens}, Shape{kRows}, DataType::I32, dev, &stream);
            amiom::ops::TopkOptions opts{.window_offset = 128, .compress_lens = &d_lens};
            const amiom::Tensor d_out = amiom::ops::index_topk(d_scores, kK, opts, &stream);
            const auto actual = d_out.to_vector<std::int32_t>(&stream);
            CHECK(actual == expected);
            check_ascending_and_sentinels(actual, kRows, kK);

            // Verify all -1 for rows 0, 1, 2, 3.
            for (std::size_t r : {std::size_t{0u}, std::size_t{1u}, std::size_t{2u}, std::size_t{3u}}) {
                for (std::size_t j = 0u; j < kK; ++j) {
                    CHECK(actual[r * kK + j] == -1);
                }
            }
        }

        // Single-row (NT) F32 and BF16 checks for key edge rows.
        const auto scores_bf16 = f32_to_bf16(scores);
        for (const std::size_t r :
             {std::size_t{0u}, std::size_t{1u}, std::size_t{4u}, std::size_t{5u}, std::size_t{6u}, std::size_t{7u}}) {
            const std::span<const float> rf{scores.data() + r * kCols, kCols};
            const auto exp_f32 = ref_index_topk_fp64(f32_to_fp64(rf), 1u, kCols, kK, 0);
            amiom::Tensor d_rf = amiom::Tensor::from_vector(rf, Shape{1u, kCols}, DataType::F32, dev, &stream);
            CHECK(amiom::ops::index_topk(d_rf, kK, {}, &stream).to_vector<std::int32_t>(&stream) == exp_f32);

            const std::span<const amiom::BFloat16> rb{scores_bf16.data() + r * kCols, kCols};
            const auto exp_bf16 = ref_index_topk_fp64(bf16_to_fp64(rb), 1u, kCols, kK, 0);
            amiom::Tensor d_rb = amiom::Tensor::from_vector(rb, Shape{1u, kCols}, DataType::BF16, dev, &stream);
            CHECK(amiom::ops::index_topk(d_rb, kK, {}, &stream).to_vector<std::int32_t>(&stream) == exp_bf16);
        }

        // candidate_mask (B = 8 and non-8 B = 7) filtering without mutating scores.
        for (const std::size_t block_size : {kDefaultTopkBlockSize, std::size_t{7u}}) {
            constexpr std::size_t kM = 3u;
            constexpr std::size_t kC = 4096u;
            const std::size_t num_blocks = (kC + block_size - 1u) / block_size;
            const std::size_t mask_words = (num_blocks + 31u) / 32u;

            std::vector<float> sc(kM * kC);
            for (std::size_t m = 0u; m < kM; ++m) {
                for (std::size_t t = 0u; t < kC; ++t) {
                    // Make masked-out positions have higher scores so a mask bug is immediately visible.
                    sc[m * kC + t] = static_cast<float>((t * 17u + m * 31u) % 1024u) * 0.25f;
                }
            }
            std::vector<std::uint32_t> mask(kM * mask_words, 0u);
            // Row 0: ~25% active blocks. Row 1: all masked out -> all -1. Row 2: alternating bits.
            for (std::size_t w = 0u; w < mask_words; ++w) {
                mask[0u * mask_words + w] = 0x11111111u;
                mask[1u * mask_words + w] = 0u;
                mask[2u * mask_words + w] = 0xAAAAAAAAu;
            }
            const std::vector<std::int32_t> row_lens{3500, 4096, 2000};

            amiom::Tensor d_sc =
                amiom::Tensor::from_vector(std::span<const float>{sc}, Shape{kM, kC}, DataType::F32, dev, &stream);
            amiom::Tensor d_mask = amiom::Tensor::from_vector(
                std::span<const std::uint32_t>{mask}, Shape{kM, mask_words}, DataType::U32, dev, &stream);
            amiom::Tensor d_lens = amiom::Tensor::from_vector(
                std::span<const std::int32_t>{row_lens}, Shape{kM}, DataType::I32, dev, &stream);

            amiom::ops::TopkOptions opts{
                .window_offset = 128,
                .block_size = block_size,
                .compress_lens = &d_lens,
                .candidate_mask = &d_mask,
            };
            const auto expected = ref_index_topk_fp64(f32_to_fp64(sc), kM, kC, 512u, 128, row_lens, mask, block_size);
            const amiom::Tensor d_out = amiom::ops::index_topk(d_sc, 512u, opts, &stream);
            CHECK(d_out.to_vector<std::int32_t>(&stream) == expected);

            // Confirm scores tensor was NOT mutated.
            CHECK(d_sc.to_vector<float>(&stream) == sc);
        }
    }

    TEST_CASE("index_topk split_k matches fp64 reference and single-CTA bit-for-bit at C > 8192") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);
        std::mt19937 rng(0x2468ACE1u);
        std::uniform_real_distribution<float> dist(-30.0f, 30.0f);

        struct SplitCase {
            std::size_t rows;
            std::size_t cols;
            std::size_t k;
            std::int32_t window_offset;
        };
        const SplitCase cases[] = {
            {1u, 16384u, 1u, 0},
            {1u, 16384u, 16u, 128},
            {4u, 16384u, 512u, 4096},
            {1u, 65536u, 512u, 128},
            {1u, 65536u, 640u, 0},
            {1u, 131072u, 16u, 0},
            {1u, 131072u, 512u, 128},
            // 16 splits * 640 = 10240 > 8192 exercises Stage 2 multi-chunk streaming.
            {1u, 131072u, 640u, 4096},
        };

        for (const SplitCase& sc : cases) {
            std::vector<float> host_f32(sc.rows * sc.cols);
            for (float& v : host_f32) {
                v = dist(rng);
            }
            const auto host_bf16 = f32_to_bf16(host_f32);
            const std::size_t scr_bytes = index_topk_scratch_bytes(sc.rows, sc.cols, sc.k);
            REQUIRE(scr_bytes > 0u);
            // Poison scratch with 0xFF so stale scratch reads would corrupt Stage 2.
            std::vector<std::uint8_t> poison_scr(scr_bytes, 0xFFu);

            amiom::ops::TopkOptions opts{};
            opts.window_offset = sc.window_offset;

            // F32.
            {
                const auto expected =
                    ref_index_topk_fp64(f32_to_fp64(host_f32), sc.rows, sc.cols, sc.k, sc.window_offset);
                amiom::Tensor d_scores = amiom::Tensor::from_vector(
                    std::span<const float>{host_f32}, Shape{sc.rows, sc.cols}, DataType::F32, dev, &stream);
                amiom::Tensor d_scr = amiom::Tensor::from_vector(
                    std::span<const std::uint8_t>{poison_scr}, Shape{scr_bytes}, DataType::U8, dev, &stream);

                amiom::Tensor out_single = amiom::create_device_tensor(Shape{sc.rows, sc.k}, DataType::I32, dev);
                amiom::ops::index_topk(d_scores, out_single, opts, nullptr, &stream);
                const auto got_single = out_single.to_vector<std::int32_t>(&stream);

                amiom::Tensor out_split = amiom::create_device_tensor(Shape{sc.rows, sc.k}, DataType::I32, dev);
                amiom::ops::index_topk(d_scores, out_split, opts, &d_scr, &stream);
                const auto got_split = out_split.to_vector<std::int32_t>(&stream);

                const amiom::Tensor out_alloc = amiom::ops::index_topk(d_scores, sc.k, opts, &stream);
                const auto got_alloc = out_alloc.to_vector<std::int32_t>(&stream);

                CHECK(got_split == expected);
                CHECK(got_split == got_single);
                CHECK(got_alloc == expected);
                check_ascending_and_sentinels(got_split, sc.rows, sc.k);
            }

            // BF16.
            {
                const auto expected =
                    ref_index_topk_fp64(bf16_to_fp64(host_bf16), sc.rows, sc.cols, sc.k, sc.window_offset);
                amiom::Tensor d_scores = amiom::Tensor::from_vector(
                    std::span<const amiom::BFloat16>{host_bf16}, Shape{sc.rows, sc.cols}, DataType::BF16, dev, &stream);
                amiom::Tensor d_scr = amiom::Tensor::from_vector(
                    std::span<const std::uint8_t>{poison_scr}, Shape{scr_bytes}, DataType::U8, dev, &stream);

                amiom::Tensor out_single = amiom::create_device_tensor(Shape{sc.rows, sc.k}, DataType::I32, dev);
                amiom::ops::index_topk(d_scores, out_single, opts, nullptr, &stream);
                const auto got_single = out_single.to_vector<std::int32_t>(&stream);

                amiom::Tensor out_split = amiom::create_device_tensor(Shape{sc.rows, sc.k}, DataType::I32, dev);
                amiom::ops::index_topk(d_scores, out_split, opts, &d_scr, &stream);
                const auto got_split = out_split.to_vector<std::int32_t>(&stream);

                CHECK(got_split == expected);
                CHECK(got_split == got_single);
            }
        }

        // Cross-split ties (-0.0/+0.0 straddling 8192 boundaries), partial compress_lens, empty splits, and
        // candidate_mask.
        {
            constexpr std::size_t kRows = 4u;
            constexpr std::size_t kCols = 24576u;  // 3 splits of 8192
            constexpr std::size_t kK = 512u;
            constexpr std::size_t kMaskWords = (kCols / 8u + 31u) / 32u;
            const float neg_inf = -std::numeric_limits<float>::infinity();
            const float qnan = std::numeric_limits<float>::quiet_NaN();

            std::vector<float> sc(kRows * kCols, neg_inf);
            std::vector<std::uint32_t> mask(kRows * kMaskWords, 0xFFFFFFFFu);
            const std::vector<std::int32_t> lens{24576, 9000, 24576, 24576};

            // Row 0: 200 strictly > 0.0f across splits, plus 2000 tied -0.0f/+0.0f crossing 8192 & 16384 boundaries.
            for (std::size_t t = 7800u; t < 17000u; ++t) {
                sc[0u * kCols + t] = (t % 2u == 0u) ? -0.0f : 0.0f;
            }
            for (std::size_t i = 0u; i < 200u; ++i) {
                sc[0u * kCols + i * 119u + 7u] = 5.0f;
            }
            // Row 1: compress_lens = 9000 -> split 2 is completely empty; scores beyond 9000 are +inf (must be
            // ignored).
            for (std::size_t t = 0u; t < kCols; ++t) {
                sc[1u * kCols + t] = (t < 9000u) ? (-10.0f + 0.001f * static_cast<float>(t)) : 1000.0f;
            }
            // Row 2: split 0 completely masked out; ties across splits 1 and 2.
            for (std::size_t w = 0u; w < 32u; ++w) {
                mask[2u * kMaskWords + w] = 0u;  // 32 words * 32 bits * 8 cols = 8192 cols masked out.
            }
            for (std::size_t t = 0u; t < kCols; ++t) {
                sc[2u * kCols + t] = (t < 8192u) ? 999.0f : 3.5f;
            }
            // Row 3: all -inf and NaN across all splits -> all -1.
            for (std::size_t t = 0u; t < kCols; ++t) {
                sc[3u * kCols + t] = (t % 3u == 0u) ? qnan : neg_inf;
            }

            const std::size_t scr_bytes = index_topk_scratch_bytes(kRows, kCols, kK);
            std::vector<std::uint8_t> poison_scr(scr_bytes, 0xA5u);

            amiom::Tensor d_sc = amiom::Tensor::from_vector(
                std::span<const float>{sc}, Shape{kRows, kCols}, DataType::F32, dev, &stream);
            amiom::Tensor d_lens = amiom::Tensor::from_vector(
                std::span<const std::int32_t>{lens}, Shape{kRows}, DataType::I32, dev, &stream);
            amiom::Tensor d_mask = amiom::Tensor::from_vector(
                std::span<const std::uint32_t>{mask}, Shape{kRows, kMaskWords}, DataType::U32, dev, &stream);
            amiom::Tensor d_scr = amiom::Tensor::from_vector(
                std::span<const std::uint8_t>{poison_scr}, Shape{scr_bytes}, DataType::U8, dev, &stream);

            amiom::ops::TopkOptions opts{
                .window_offset = 128,
                .block_size = 8u,
                .compress_lens = &d_lens,
                .candidate_mask = &d_mask,
            };

            const auto expected = ref_index_topk_fp64(f32_to_fp64(sc), kRows, kCols, kK, 128, lens, mask, 8u);

            amiom::Tensor out_single = amiom::create_device_tensor(Shape{kRows, kK}, DataType::I32, dev);
            amiom::ops::index_topk(d_sc, out_single, opts, nullptr, &stream);

            amiom::Tensor out_split = amiom::create_device_tensor(Shape{kRows, kK}, DataType::I32, dev);
            amiom::ops::index_topk(d_sc, out_split, opts, &d_scr, &stream);

            const auto got_single = out_single.to_vector<std::int32_t>(&stream);
            const auto got_split = out_split.to_vector<std::int32_t>(&stream);
            CHECK(got_split == expected);
            CHECK(got_split == got_single);
            const auto sc_after = d_sc.to_vector<float>(&stream);
            REQUIRE(sc_after.size() == sc.size());
            CHECK(std::memcmp(sc_after.data(), sc.data(), sc.size() * sizeof(float)) == 0);
        }
    }

    TEST_CASE("index_topk respects aligned non-zero-offset views and unaligned U8 scratch views") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);
        constexpr std::int32_t kPoison = 0x5A5A2345;
        constexpr std::uint8_t kScrPoison = 0x5Cu;
        const float pos_inf = std::numeric_limits<float>::infinity();

        auto run_view_case = [&](std::size_t rows, std::size_t cols, std::size_t k, DataType dt, bool use_scratch) {
            const std::size_t sc_lead = (dt == DataType::F32) ? 1u : 3u;  // 4 B or 6 B (non-16 B aligned!)
            const std::size_t sc_guard = 11u;
            const std::size_t sc_total = sc_lead + rows * cols + sc_guard;

            std::vector<float> sc_backing_f32(sc_total, pos_inf);
            for (std::size_t r = 0u; r < rows; ++r) {
                for (std::size_t c = 0u; c < cols; ++c) {
                    sc_backing_f32[sc_lead + r * cols + c] =
                        -12.0f + static_cast<float>((c * 29u + r * 17u) % 997u) * 0.03125f;
                }
            }

            const std::size_t len_lead = 2u;
            std::vector<std::int32_t> len_backing_h(len_lead + rows + 3u, 0);
            for (std::size_t r = 0u; r < rows; ++r) {
                len_backing_h[len_lead + r] = static_cast<std::int32_t>(cols - r * 37u);
            }
            amiom::Tensor len_backing = amiom::Tensor::from_vector(
                std::span<const std::int32_t>{len_backing_h}, Shape{len_backing_h.size()}, DataType::I32, dev, &stream);
            amiom::Tensor len_view = len_backing.view(len_lead * sizeof(std::int32_t), Shape{rows}, DataType::I32);

            const std::size_t mask_words = ((cols + 7u) / 8u + 31u) / 32u;
            const std::size_t mask_lead = 3u;
            std::vector<std::uint32_t> mask_backing_h(mask_lead + rows * mask_words + 5u, 0u);
            for (std::size_t i = 0u; i < rows * mask_words; ++i) {
                mask_backing_h[mask_lead + i] = 0xD555AAABu;
            }
            amiom::Tensor mask_backing = amiom::Tensor::from_vector(
                std::span<const std::uint32_t>{mask_backing_h},
                Shape{mask_backing_h.size()},
                DataType::U32,
                dev,
                &stream);
            amiom::Tensor mask_view =
                mask_backing.view(mask_lead * sizeof(std::uint32_t), Shape{rows, mask_words}, DataType::U32);

            const std::size_t out_lead = 5u;
            const std::size_t out_guard = 7u;
            const std::size_t out_total = out_lead + rows * k + out_guard;
            std::vector<std::int32_t> out_init(out_total, kPoison);
            amiom::Tensor out_backing = amiom::Tensor::from_vector(
                std::span<const std::int32_t>{out_init}, Shape{out_total}, DataType::I32, dev, &stream);
            amiom::Tensor out_view = out_backing.view(out_lead * sizeof(std::int32_t), Shape{rows, k}, DataType::I32);

            // Scratch view with 3-byte misaligned offset (must still stay within [scr_lead .. scr_lead + req)).
            const std::size_t scr_req = index_topk_scratch_bytes(rows, cols, k);
            const std::size_t scr_lead = 3u;
            const std::size_t scr_guard = 19u;
            amiom::Tensor scr_backing;
            amiom::Tensor scr_view;
            if (use_scratch) {
                std::vector<std::uint8_t> scr_init(scr_lead + scr_req + scr_guard, kScrPoison);
                scr_backing = amiom::Tensor::from_vector(
                    std::span<const std::uint8_t>{scr_init}, Shape{scr_init.size()}, DataType::U8, dev, &stream);
                scr_view = scr_backing.view(scr_lead, Shape{scr_req}, DataType::U8);
            }

            amiom::ops::TopkOptions opts{
                .window_offset = 128,
                .block_size = 8u,
                .compress_lens = &len_view,
                .candidate_mask = &mask_view,
            };

            std::vector<std::int32_t> expected;
            if (dt == DataType::F32) {
                amiom::Tensor sc_backing = amiom::Tensor::from_vector(
                    std::span<const float>{sc_backing_f32}, Shape{sc_total}, DataType::F32, dev, &stream);
                amiom::Tensor sc_view = sc_backing.view(sc_lead * sizeof(float), Shape{rows, cols}, DataType::F32);
                expected = ref_index_topk_fp64(
                    f32_to_fp64(std::span<const float>{sc_backing_f32.data() + sc_lead, rows * cols}),
                    rows,
                    cols,
                    k,
                    128,
                    std::span<const std::int32_t>{len_backing_h.data() + len_lead, rows},
                    std::span<const std::uint32_t>{mask_backing_h.data() + mask_lead, rows * mask_words},
                    8u);
                amiom::ops::index_topk(sc_view, out_view, opts, use_scratch ? &scr_view : nullptr, &stream);
            } else {
                const auto sc_backing_bf16 = f32_to_bf16(sc_backing_f32);
                amiom::Tensor sc_backing = amiom::Tensor::from_vector(
                    std::span<const amiom::BFloat16>{sc_backing_bf16}, Shape{sc_total}, DataType::BF16, dev, &stream);
                amiom::Tensor sc_view =
                    sc_backing.view(sc_lead * sizeof(amiom::BFloat16), Shape{rows, cols}, DataType::BF16);
                expected = ref_index_topk_fp64(
                    bf16_to_fp64(std::span<const amiom::BFloat16>{sc_backing_bf16.data() + sc_lead, rows * cols}),
                    rows,
                    cols,
                    k,
                    128,
                    std::span<const std::int32_t>{len_backing_h.data() + len_lead, rows},
                    std::span<const std::uint32_t>{mask_backing_h.data() + mask_lead, rows * mask_words},
                    8u);
                amiom::ops::index_topk(sc_view, out_view, opts, use_scratch ? &scr_view : nullptr, &stream);
            }

            const auto out_full = out_backing.to_vector<std::int32_t>(&stream);
            for (std::size_t i = 0u; i < out_lead; ++i) {
                CHECK(out_full[i] == kPoison);
            }
            for (std::size_t i = 0u; i < rows * k; ++i) {
                CHECK(out_full[out_lead + i] == expected[i]);
            }
            for (std::size_t i = out_lead + rows * k; i < out_total; ++i) {
                CHECK(out_full[i] == kPoison);
            }

            if (use_scratch) {
                const auto scr_full = scr_backing.to_vector<std::uint8_t>(&stream);
                for (std::size_t i = 0u; i < scr_lead; ++i) {
                    CHECK(scr_full[i] == kScrPoison);
                }
                for (std::size_t i = scr_lead + scr_req; i < scr_full.size(); ++i) {
                    CHECK(scr_full[i] == kScrPoison);
                }
            }
        };

        run_view_case(1u, 4096u, 512u, DataType::F32, false);
        run_view_case(3u, 4096u, 512u, DataType::BF16, false);
        run_view_case(1u, 16384u, 512u, DataType::F32, true);
        run_view_case(3u, 16384u, 512u, DataType::BF16, true);
    }

    TEST_CASE("index_topk Graph capture and repeated replay is zero-alloc for single-CTA and split-K") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);
        constexpr std::int32_t kPoison = 0x4E4E1122;
        constexpr std::size_t kPadRowsBefore = 1u;
        constexpr std::size_t kPadRowsAfter = 2u;

        auto run_graph_case = [&](std::size_t rows, std::size_t cols, std::size_t k, DataType dt, bool use_split_k) {
            amiom::Tensor d_scores = amiom::create_device_tensor(Shape{rows, cols}, dt, dev);
            amiom::Tensor d_lens = amiom::create_device_tensor(Shape{rows}, DataType::I32, dev);

            const std::size_t total_out_rows = kPadRowsBefore + rows + kPadRowsAfter;
            std::vector<std::int32_t> out_init(total_out_rows * k, kPoison);
            amiom::Tensor out_backing = amiom::Tensor::from_vector(
                std::span<const std::int32_t>{out_init}, Shape{total_out_rows, k}, DataType::I32, dev, &stream);
            amiom::Tensor d_out_view =
                out_backing.view(kPadRowsBefore * k * sizeof(std::int32_t), Shape{rows, k}, DataType::I32);

            amiom::Tensor d_scratch;
            if (use_split_k) {
                const std::size_t scr_bytes = index_topk_scratch_bytes(rows, cols, k);
                REQUIRE(scr_bytes > 0u);
                std::vector<std::uint8_t> scr_init(scr_bytes, 0xEEu);
                d_scratch = amiom::Tensor::from_vector(
                    std::span<const std::uint8_t>{scr_init}, Shape{scr_bytes}, DataType::U8, dev, &stream);
            }

            amiom::ops::TopkOptions opts{
                .window_offset = 128,
                .block_size = 8u,
                .compress_lens = &d_lens,
            };

            const std::size_t alloc_before = dev.allocated_bytes();
            amiom::Graph graph(dev);
            graph.begin_capture(stream);
            amiom::ops::index_topk(d_scores, d_out_view, opts, use_split_k ? &d_scratch : nullptr, &stream);
            graph.end_capture(stream);
            CHECK(dev.allocated_bytes() == alloc_before);

            std::mt19937 rng(0xCAFEBABEu + static_cast<std::uint32_t>(cols));
            std::uniform_real_distribution<float> dist(-15.0f, 15.0f);
            for (int rep = 0; rep < 3; ++rep) {
                std::vector<float> host_f32(rows * cols);
                std::vector<std::int32_t> host_lens(rows);
                for (std::size_t r = 0u; r < rows; ++r) {
                    if (rep == 2 && r == rows - 1u) {
                        // Replay 2 last row: all -inf (must emit all -1 despite previous replay's scratch contents).
                        std::fill(
                            host_f32.begin() + static_cast<std::ptrdiff_t>(r * cols),
                            host_f32.begin() + static_cast<std::ptrdiff_t>((r + 1u) * cols),
                            -std::numeric_limits<float>::infinity());
                        host_lens[r] = static_cast<std::int32_t>(cols);
                    } else {
                        for (std::size_t c = 0u; c < cols; ++c) {
                            host_f32[r * cols + c] = dist(rng);
                        }
                        host_lens[r] =
                            (rep == 1) ? static_cast<std::int32_t>(cols / 3u) : static_cast<std::int32_t>(cols);
                    }
                }

                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::int32_t>{host_lens}), d_lens);
                std::vector<std::int32_t> expected;
                if (dt == DataType::F32) {
                    expected = ref_index_topk_fp64(f32_to_fp64(host_f32), rows, cols, k, 128, host_lens);
                    amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{host_f32}), d_scores);
                } else {
                    const auto host_bf16 = f32_to_bf16(host_f32);
                    expected = ref_index_topk_fp64(bf16_to_fp64(host_bf16), rows, cols, k, 128, host_lens);
                    amiom::copy_to_device(stream, std::as_bytes(std::span<const amiom::BFloat16>{host_bf16}), d_scores);
                }

                graph.replay(stream);
                stream.synchronize();
                CHECK(dev.allocated_bytes() == alloc_before);

                const auto out_full = out_backing.to_vector<std::int32_t>(&stream);
                for (std::size_t i = 0u; i < kPadRowsBefore * k; ++i) {
                    CHECK(out_full[i] == kPoison);
                }
                for (std::size_t i = 0u; i < rows * k; ++i) {
                    CHECK(out_full[kPadRowsBefore * k + i] == expected[i]);
                }
                for (std::size_t i = (kPadRowsBefore + rows) * k; i < total_out_rows * k; ++i) {
                    CHECK(out_full[i] == kPoison);
                }
            }
        };

        // Single-CTA Graph replay (NT decode and multi-row prefill).
        run_graph_case(1u, 4096u, 512u, DataType::F32, false);
        run_graph_case(4u, 4096u, 512u, DataType::BF16, false);
        // Split-K Graph replay (NT decode at 16k and 64k, multi-row at 16k).
        run_graph_case(1u, 16384u, 512u, DataType::F32, true);
        run_graph_case(2u, 16384u, 512u, DataType::BF16, true);
        run_graph_case(1u, 65536u, 512u, DataType::F32, true);
    }
}  // TEST_SUITE("device")
