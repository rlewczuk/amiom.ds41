// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/graph.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/row_write.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/row_write/row_write_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::kSkipRow;
using amiom::ops::detail::compute_row_write_launch_config;
using amiom::ops::detail::kMaxRowWriteGridX;
using amiom::ops::detail::kMaxRowWriteGridY;
using amiom::ops::detail::kRowWriteMaxBlockThreads;
using amiom::ops::detail::kRowWriteWaveSize;
using amiom::ops::detail::row_write_unit_bytes;
using amiom::ops::detail::RowWriteLaunchConfig;
using amiom::ops::detail::RowWritePath;
using amiom::ops::detail::RowWritePlan;
using amiom::ops::detail::RowWriteTensorMeta;
using amiom::ops::detail::select_row_write_path;
using amiom::ops::detail::validate_row_write_inputs;

RowWriteTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer,
    std::size_t byte_offset = 0,
    std::size_t byte_size = 1024,
    std::uintptr_t data_addr = 0x10000u,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    return RowWriteTensorMeta{
        .has_buffer = has_buffer,
        .buffer = buffer,
        .byte_offset = byte_offset,
        .byte_size = byte_size,
        .data_addr = data_addr,
        .shape = &shape,
        .dtype = dtype,
        .layout = layout,
        .device = device,
    };
}

std::vector<std::uint8_t> make_pattern_bytes(std::size_t n, std::uint32_t seed) {
    std::vector<std::uint8_t> out(n);
    std::uint32_t x = seed * 0x9e3779b9u + 0x13579bdfu;
    for (std::size_t i = 0; i < n; ++i) {
        x ^= x << 13u;
        x ^= x >> 17u;
        x ^= x << 5u;
        out[i] = static_cast<std::uint8_t>(x & 0xffu);
    }
    return out;
}

std::vector<std::uint8_t> host_row_write_reference(
    std::span<const std::uint8_t> src,
    std::span<const std::int32_t> row_ids,
    std::vector<std::uint8_t> dst,
    std::size_t dst_rows,
    std::size_t row_bytes,
    std::int64_t row_offset) {
    if (row_bytes == 0u || dst_rows == 0u) {
        return dst;
    }
    for (std::size_t r = 0; r < row_ids.size(); ++r) {
        const std::int32_t id = row_ids[r];
        if (id < 0) {
            continue;
        }
        const std::uint64_t target = static_cast<std::uint64_t>(id) + static_cast<std::uint64_t>(row_offset);
        if (target >= static_cast<std::uint64_t>(dst_rows)) {
            continue;
        }
        std::memcpy(dst.data() + static_cast<std::size_t>(target) * row_bytes, src.data() + r * row_bytes, row_bytes);
    }
    return dst;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("kSkipRow and unit byte constants match specification") {
        CHECK(kSkipRow == -1);
        CHECK(row_write_unit_bytes(RowWritePath::Vec16) == 16u);
        CHECK(row_write_unit_bytes(RowWritePath::Vec4) == 4u);
        CHECK(row_write_unit_bytes(RowWritePath::Byte1) == 1u);
    }

    TEST_CASE("select_row_write_path chooses 16B, 4B, and 1B paths from width and pointer alignment") {
        // DS4.1 16-byte-aligned row widths with 16-byte-aligned pointers -> Vec16.
        CHECK(select_row_write_path(256u, 0x1000u, 0x2000u) == RowWritePath::Vec16);
        CHECK(select_row_write_path(288u, 0x1000u, 0x2000u) == RowWritePath::Vec16);
        CHECK(select_row_write_path(528u, 0x1000u, 0x2000u) == RowWritePath::Vec16);
        CHECK(select_row_write_path(1024u, 0x1000u, 0x2000u) == RowWritePath::Vec16);
        CHECK(select_row_write_path(4096u, 0x1000u, 0x2000u) == RowWritePath::Vec16);
        CHECK(select_row_write_path(16u, 0x1010u, 0x2020u) == RowWritePath::Vec16);

        // 68 B index K FP4 is 4-byte aligned, NOT 16-byte aligned -> Vec4.
        CHECK(select_row_write_path(68u, 0x1000u, 0x2000u) == RowWritePath::Vec4);
        CHECK(select_row_write_path(68u, 0x1004u, 0x2008u) == RowWritePath::Vec4);
        CHECK(select_row_write_path(4u, 0x100cu, 0x2004u) == RowWritePath::Vec4);

        // 16-byte multiple width with 4-byte-only aligned view -> Vec4.
        CHECK(select_row_write_path(288u, 0x1004u, 0x2000u) == RowWritePath::Vec4);
        CHECK(select_row_write_path(528u, 0x1000u, 0x2008u) == RowWritePath::Vec4);
        CHECK(select_row_write_path(1024u, 0x100cu, 0x2004u) == RowWritePath::Vec4);
        CHECK(select_row_write_path(4096u, 0x1008u, 0x2000u) == RowWritePath::Vec4);

        // Non-multiple-of-4 widths -> Byte1 regardless of pointer alignment.
        CHECK(select_row_write_path(1u, 0x1000u, 0x2000u) == RowWritePath::Byte1);
        CHECK(select_row_write_path(2u, 0x1000u, 0x2000u) == RowWritePath::Byte1);
        CHECK(select_row_write_path(13u, 0x1000u, 0x2000u) == RowWritePath::Byte1);
        CHECK(select_row_write_path(66u, 0x1000u, 0x2000u) == RowWritePath::Byte1);
        CHECK(select_row_write_path(69u, 0x1000u, 0x2000u) == RowWritePath::Byte1);

        // 1-byte or 2-byte aligned offsets -> Byte1 even for 16-byte/4-byte widths.
        CHECK(select_row_write_path(288u, 0x1001u, 0x2000u) == RowWritePath::Byte1);
        CHECK(select_row_write_path(288u, 0x1000u, 0x2002u) == RowWritePath::Byte1);
        CHECK(select_row_write_path(68u, 0x1002u, 0x2000u) == RowWritePath::Byte1);
        CHECK(select_row_write_path(68u, 0x1000u, 0x2003u) == RowWritePath::Byte1);

        // Zero width falls back cleanly to Byte1.
        CHECK(select_row_write_path(0u, 0x1000u, 0x2000u) == RowWritePath::Byte1);
    }

    TEST_CASE("compute_row_write_launch_config handles no-ops, wave32 block sizing, and grid caps") {
        // Any zero extent yields an empty launch config.
        CHECK(compute_row_write_launch_config(0u, 16u, 33u) == RowWriteLaunchConfig{0u, 0u, 0u});
        CHECK(compute_row_write_launch_config(4u, 0u, 33u) == RowWriteLaunchConfig{0u, 0u, 0u});
        CHECK(compute_row_write_launch_config(4u, 16u, 0u) == RowWriteLaunchConfig{0u, 0u, 0u});

        // DS4.1 widths: block_x rounds up to Wave32 multiples up to 256.
        // 68 B -> 17 Vec4 units -> 1 wave (32 threads).
        CHECK(compute_row_write_launch_config(5u, 128u, 17u) == RowWriteLaunchConfig{1u, 5u, kRowWriteWaveSize});
        // 288 B -> 18 Vec16 units -> 1 wave (32 threads).
        CHECK(compute_row_write_launch_config(8u, 128u, 18u) == RowWriteLaunchConfig{1u, 8u, kRowWriteWaveSize});
        // 528 B -> 33 Vec16 units -> 2 waves (64 threads).
        CHECK(compute_row_write_launch_config(8u, 128u, 33u) == RowWriteLaunchConfig{1u, 8u, 64u});
        // 1024 B -> 64 Vec16 units -> 2 waves (64 threads).
        CHECK(compute_row_write_launch_config(8u, 128u, 64u) == RowWriteLaunchConfig{1u, 8u, 64u});
        // 4096 B -> 256 Vec16 units -> 8 waves (256 threads).
        CHECK(compute_row_write_launch_config(3u, 16u, 256u) == RowWriteLaunchConfig{1u, 3u, kRowWriteMaxBlockThreads});

        // Multi-CTA X for wide rows.
        CHECK(compute_row_write_launch_config(2u, 10u, 257u) == RowWriteLaunchConfig{2u, 2u, kRowWriteMaxBlockThreads});
        CHECK(compute_row_write_launch_config(2u, 10u, 512u) == RowWriteLaunchConfig{2u, 2u, kRowWriteMaxBlockThreads});

        // Grid X and Grid Y caps without integer overflow.
        const std::size_t cap_x_units =
            static_cast<std::size_t>(kMaxRowWriteGridX) * static_cast<std::size_t>(kRowWriteMaxBlockThreads);
        CHECK(
            compute_row_write_launch_config(1u, 1u, cap_x_units) ==
            RowWriteLaunchConfig{kMaxRowWriteGridX, 1u, kRowWriteMaxBlockThreads});
        CHECK(
            compute_row_write_launch_config(1u, 1u, cap_x_units + 1u) ==
            RowWriteLaunchConfig{kMaxRowWriteGridX, 1u, kRowWriteMaxBlockThreads});
        CHECK(
            compute_row_write_launch_config(
                std::numeric_limits<std::size_t>::max(), 1u, std::numeric_limits<std::size_t>::max()) ==
            RowWriteLaunchConfig{kMaxRowWriteGridX, kMaxRowWriteGridY, kRowWriteMaxBlockThreads});
        CHECK(
            compute_row_write_launch_config(kMaxRowWriteGridY, 1u, 1u) ==
            RowWriteLaunchConfig{1u, kMaxRowWriteGridY, 32u});
        CHECK(
            compute_row_write_launch_config(static_cast<std::size_t>(kMaxRowWriteGridY) + 1u, 1u, 1u) ==
            RowWriteLaunchConfig{1u, kMaxRowWriteGridY, 32u});
    }

    TEST_CASE("validate_row_write_inputs produces valid plans for allocating, preallocated, and no-op calls") {
        const int dev0 = 0;
        const int buf_src = 0;
        const int buf_ids = 0;
        const int buf_dst = 0;

        // Preallocated rank-2 528 B U8 (SWA FP8).
        {
            const Shape src_shape{4, 528};
            const Shape ids_shape{4};
            const Shape dst_shape{128, 528};
            const auto src = make_meta(src_shape, DataType::U8, &dev0, &buf_src, 0, std::size_t{4} * 528, 0x10000u);
            const auto ids = make_meta(ids_shape, DataType::I32, &dev0, &buf_ids, 0, std::size_t{4} * 4, 0x20000u);
            const auto dst = make_meta(dst_shape, DataType::U8, &dev0, &buf_dst, 0, std::size_t{128} * 528, 0x30000u);

            const RowWritePlan plan = validate_row_write_inputs(src, ids, &dst, 0u, 7, &dev0);
            CHECK(plan.dst_shape == dst_shape);
            CHECK(plan.src_rows == 4u);
            CHECK(plan.dst_rows == 128u);
            CHECK(plan.row_bytes == 528u);
            CHECK(plan.path == RowWritePath::Vec16);
            CHECK(plan.units_per_row == 33u);
            CHECK(plan.launch == RowWriteLaunchConfig{1u, 4u, 64u});
            CHECK_FALSE(plan.is_noop);
        }

        // Allocating rank-3 BF16 [3, 4, 32] -> row_bytes = 256 -> Vec16 (16 units -> 32 threads).
        {
            const Shape src_shape{3, 4, 32};
            const Shape ids_shape{3};
            const auto src = make_meta(src_shape, DataType::BF16, &dev0, &buf_src, 0, std::size_t{3} * 256, 0x10000u);
            const auto ids = make_meta(ids_shape, DataType::I32, &dev0, &buf_ids, 0, std::size_t{3} * 4, 0x20000u);

            const RowWritePlan plan = validate_row_write_inputs(src, ids, nullptr, 10u, 0, nullptr);
            CHECK(plan.dst_shape == Shape{10, 4, 32});
            CHECK(plan.src_rows == 3u);
            CHECK(plan.dst_rows == 10u);
            CHECK(plan.row_bytes == 256u);
            CHECK(plan.path == RowWritePath::Vec16);
            CHECK(plan.units_per_row == 16u);
            CHECK(plan.launch == RowWriteLaunchConfig{1u, 3u, 32u});
            CHECK_FALSE(plan.is_noop);
        }

        // Preallocated 68 B index K with 4-byte-aligned non-16-byte view -> Vec4.
        {
            const Shape src_shape{6, 68};
            const Shape ids_shape{6};
            const Shape dst_shape{32, 68};
            const auto src = make_meta(src_shape, DataType::U8, &dev0, &buf_src, 4u, std::size_t{6} * 68, 0x10004u);
            const auto ids = make_meta(ids_shape, DataType::I32, &dev0, &buf_ids, 0, std::size_t{6} * 4, 0x20000u);
            const auto dst = make_meta(dst_shape, DataType::U8, &dev0, &buf_dst, 8u, std::size_t{32} * 68, 0x30008u);

            const RowWritePlan plan = validate_row_write_inputs(src, ids, &dst, 0u, 0, &dev0);
            CHECK(plan.row_bytes == 68u);
            CHECK(plan.path == RowWritePath::Vec4);
            CHECK(plan.units_per_row == 17u);
            CHECK(plan.launch == RowWriteLaunchConfig{1u, 6u, 32u});
            CHECK_FALSE(plan.is_noop);
        }

        // R == 0 is a valid no-op.
        {
            const Shape src_shape{0, 68};
            const Shape ids_shape{0};
            const Shape dst_shape{16, 68};
            const auto src = make_meta(src_shape, DataType::U8, &dev0, &buf_src, 0, 0, 0u);
            const auto ids = make_meta(ids_shape, DataType::I32, &dev0, &buf_ids, 0, 0, 0u);
            const auto dst = make_meta(dst_shape, DataType::U8, &dev0, &buf_dst, 0, std::size_t{16} * 68, 0x30000u);

            const RowWritePlan plan = validate_row_write_inputs(src, ids, &dst, 0u, 0, &dev0);
            CHECK(plan.src_rows == 0u);
            CHECK(plan.dst_rows == 16u);
            CHECK(plan.row_bytes == 68u);
            CHECK(plan.is_noop);
            CHECK(plan.launch == RowWriteLaunchConfig{0u, 0u, 0u});
        }

        // dst_rows == 0 (T == 0) is a valid no-op.
        {
            const Shape src_shape{4, 16};
            const Shape ids_shape{4};
            const Shape dst_shape{0, 16};
            const auto src = make_meta(src_shape, DataType::F32, &dev0, &buf_src, 0, std::size_t{4} * 64, 0x10000u);
            const auto ids = make_meta(ids_shape, DataType::I32, &dev0, &buf_ids, 0, 16, 0x20000u);
            const auto dst = make_meta(dst_shape, DataType::F32, &dev0, &buf_dst, 0, 0, 0u);

            const RowWritePlan pre_plan = validate_row_write_inputs(src, ids, &dst, 0u, 0, &dev0);
            CHECK(pre_plan.is_noop);
            CHECK(pre_plan.dst_rows == 0u);
            CHECK(pre_plan.launch == RowWriteLaunchConfig{0u, 0u, 0u});

            const RowWritePlan alloc_plan = validate_row_write_inputs(src, ids, nullptr, 0u, 0, &dev0);
            CHECK(alloc_plan.is_noop);
            CHECK(alloc_plan.dst_shape == dst_shape);
            CHECK(alloc_plan.launch == RowWriteLaunchConfig{0u, 0u, 0u});
        }

        // row_bytes == 0 (zero trailing dim) is a valid no-op.
        {
            const Shape src_shape{4, 0, 8};
            const Shape ids_shape{4};
            const Shape dst_shape{10, 0, 8};
            const auto src = make_meta(src_shape, DataType::F8_E4M3, &dev0, &buf_src, 0, 0, 0u);
            const auto ids = make_meta(ids_shape, DataType::I32, &dev0, &buf_ids, 0, 16, 0x20000u);
            const auto dst = make_meta(dst_shape, DataType::F8_E4M3, &dev0, &buf_dst, 0, 0, 0u);

            const RowWritePlan plan = validate_row_write_inputs(src, ids, &dst, 0u, 0, &dev0);
            CHECK(plan.is_noop);
            CHECK(plan.row_bytes == 0u);
            CHECK(plan.launch == RowWriteLaunchConfig{0u, 0u, 0u});
        }
    }

    TEST_CASE(
        "validate_row_write_inputs rejects invalid tensors, shapes, dtypes, layouts, devices, offsets, and aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf_src = 0;
        const int buf_ids = 0;
        const int buf_dst = 0;

        const Shape src_shape{4, 68};
        const Shape ids_shape{4};
        const Shape dst_shape{16, 68};
        const auto valid_src = make_meta(src_shape, DataType::U8, &dev0, &buf_src, 0, std::size_t{4} * 68, 0x10000u);
        const auto valid_ids = make_meta(ids_shape, DataType::I32, &dev0, &buf_ids, 0, std::size_t{4} * 4, 0x20000u);
        const auto valid_dst = make_meta(dst_shape, DataType::U8, &dev0, &buf_dst, 0, std::size_t{16} * 68, 0x30000u);

        // Uninitialized tensors.
        {
            auto bad = valid_src;
            bad.has_buffer = false;
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(bad, valid_ids, &valid_dst, 0u, 0, &dev0), std::invalid_argument);
        }
        {
            auto bad = valid_ids;
            bad.has_buffer = false;
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(valid_src, bad, &valid_dst, 0u, 0, &dev0), std::invalid_argument);
        }
        {
            auto bad = valid_dst;
            bad.has_buffer = false;
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(valid_src, valid_ids, &bad, 0u, 0, &dev0), std::invalid_argument);
        }

        // Non-RowMajor layouts.
        {
            auto bad = valid_src;
            bad.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(bad, valid_ids, &valid_dst, 0u, 0, &dev0), std::invalid_argument);
        }
        {
            auto bad = valid_ids;
            bad.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(valid_src, bad, &valid_dst, 0u, 0, &dev0), std::invalid_argument);
        }
        {
            auto bad = valid_dst;
            bad.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(valid_src, valid_ids, &bad, 0u, 0, &dev0), std::invalid_argument);
        }

        // Quantized dtypes rejected.
        for (DataType qdt : {DataType::MXFP4, DataType::Q4_0, DataType::Q8_0, DataType::IQ3_XXS}) {
            auto bad_src = valid_src;
            bad_src.dtype = qdt;
            auto bad_dst = valid_dst;
            bad_dst.dtype = qdt;
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(bad_src, valid_ids, &bad_dst, 0u, 0, &dev0), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(bad_src, valid_ids, nullptr, 16u, 0, &dev0), std::invalid_argument);
        }

        // row_ids must be I32 and rank-1 matching src[0].
        {
            auto bad = valid_ids;
            bad.dtype = DataType::U32;
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(valid_src, bad, &valid_dst, 0u, 0, &dev0), std::invalid_argument);
        }
        {
            const Shape bad_shape{4, 1};
            auto bad = valid_ids;
            bad.shape = &bad_shape;
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(valid_src, bad, &valid_dst, 0u, 0, &dev0), std::invalid_argument);
        }
        {
            const Shape bad_shape{5};
            auto bad = valid_ids;
            bad.shape = &bad_shape;
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(valid_src, bad, &valid_dst, 0u, 0, &dev0), std::invalid_argument);
        }

        // src must have rank >= 2.
        {
            const Shape rank1{4};
            auto bad = valid_src;
            bad.shape = &rank1;
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(bad, valid_ids, nullptr, 16u, 0, &dev0), std::invalid_argument);
        }
        {
            const Shape rank0{};
            auto bad = valid_src;
            bad.shape = &rank0;
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(bad, valid_ids, nullptr, 16u, 0, &dev0), std::invalid_argument);
        }

        // dst rank, trailing dim, and dtype mismatches.
        {
            const Shape bad_dst_shape{16, 2, 34};
            auto bad = valid_dst;
            bad.shape = &bad_dst_shape;
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(valid_src, valid_ids, &bad, 0u, 0, &dev0), std::invalid_argument);
        }
        {
            const Shape bad_dst_shape{16, 72};
            auto bad = valid_dst;
            bad.shape = &bad_dst_shape;
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(valid_src, valid_ids, &bad, 0u, 0, &dev0), std::invalid_argument);
        }
        {
            auto bad = valid_dst;
            bad.dtype = DataType::F8_E4M3;
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(valid_src, valid_ids, &bad, 0u, 0, &dev0), std::invalid_argument);
        }

        // Byte offset alignment for dtype.
        {
            auto bad_ids = valid_ids;
            bad_ids.byte_offset = 2u;
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(valid_src, bad_ids, &valid_dst, 0u, 0, &dev0), std::invalid_argument);
        }
        {
            const Shape bf_src_shape{2, 16};
            const Shape bf_ids_shape{2};
            const Shape bf_dst_shape{4, 16};
            const auto bf_src = make_meta(bf_src_shape, DataType::BF16, &dev0, &buf_src, 1u, 64, 0x10001u);
            const auto bf_ids = make_meta(bf_ids_shape, DataType::I32, &dev0, &buf_ids, 0, 8, 0x20000u);
            const auto bf_dst = make_meta(bf_dst_shape, DataType::BF16, &dev0, &buf_dst, 0, 128, 0x30000u);
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(bf_src, bf_ids, &bf_dst, 0u, 0, &dev0), std::invalid_argument);
        }
        {
            const Shape f32_src_shape{2, 8};
            const Shape f32_ids_shape{2};
            const Shape f32_dst_shape{4, 8};
            const auto f32_src = make_meta(f32_src_shape, DataType::F32, &dev0, &buf_src, 0, 64, 0x10000u);
            const auto f32_ids = make_meta(f32_ids_shape, DataType::I32, &dev0, &buf_ids, 0, 8, 0x20000u);
            const auto f32_dst = make_meta(f32_dst_shape, DataType::F32, &dev0, &buf_dst, 2u, 128, 0x30002u);
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(f32_src, f32_ids, &f32_dst, 0u, 0, &dev0), std::invalid_argument);
        }

        // row_offset < 0 rejected.
        CHECK_THROWS_AS(
            (void)validate_row_write_inputs(valid_src, valid_ids, &valid_dst, 0u, -1, &dev0), std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_row_write_inputs(
                valid_src, valid_ids, nullptr, 16u, std::numeric_limits<std::int64_t>::min(), &dev0),
            std::invalid_argument);

        // Cross-device tensors and streams rejected.
        {
            auto bad = valid_ids;
            bad.device = &dev1;
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(valid_src, bad, &valid_dst, 0u, 0, &dev0), std::invalid_argument);
        }
        {
            auto bad = valid_dst;
            bad.device = &dev1;
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(valid_src, valid_ids, &bad, 0u, 0, &dev0), std::invalid_argument);
        }
        CHECK_THROWS_AS(
            (void)validate_row_write_inputs(valid_src, valid_ids, &valid_dst, 0u, 0, &dev1), std::invalid_argument);

        // Aliasing: src vs dst and row_ids vs dst rejected (exact and partial overlap).
        {
            const int shared_buf = 0;
            const auto s = make_meta(src_shape, DataType::U8, &dev0, &shared_buf, 0u, 272u, 0x10000u);
            const auto d_exact = make_meta(dst_shape, DataType::U8, &dev0, &shared_buf, 0u, 1088u, 0x10000u);
            const auto d_partial = make_meta(dst_shape, DataType::U8, &dev0, &shared_buf, 271u, 1088u, 0x1010fu);
            const auto d_disjoint = make_meta(dst_shape, DataType::U8, &dev0, &shared_buf, 272u, 1088u, 0x10110u);

            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(s, valid_ids, &d_exact, 0u, 0, &dev0), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(s, valid_ids, &d_partial, 0u, 0, &dev0), std::invalid_argument);
            CHECK_NOTHROW((void)validate_row_write_inputs(s, valid_ids, &d_disjoint, 0u, 0, &dev0));

            const auto ids_overlap = make_meta(ids_shape, DataType::I32, &dev0, &shared_buf, 272u, 16u, 0x10110u);
            const auto ids_disjoint = make_meta(ids_shape, DataType::I32, &dev0, &shared_buf, 256u, 16u, 0x10100u);
            CHECK_THROWS_AS(
                (void)validate_row_write_inputs(s, ids_overlap, &d_disjoint, 0u, 0, &dev0), std::invalid_argument);
            // src and row_ids are both read-only and may share a buffer range.
            CHECK_NOTHROW((void)validate_row_write_inputs(s, ids_disjoint, &d_disjoint, 0u, 0, &dev0));
        }

        // Row byte size overflow rejected.
        {
            const std::size_t big = (std::numeric_limits<std::size_t>::max() / 2u) + 1u;
            const Shape overflow_shape{1, big, 4};
            const Shape one_id{1};
            const auto s = make_meta(overflow_shape, DataType::F32, &dev0, &buf_src, 0, 0, 0x10000u);
            const auto ids = make_meta(one_id, DataType::I32, &dev0, &buf_ids, 0, 4, 0x20000u);
            CHECK_THROWS_AS((void)validate_row_write_inputs(s, ids, nullptr, 1u, 0, &dev0), std::overflow_error);
        }
    }
}

TEST_SUITE("device") {
    TEST_CASE("scatter covers all DS4.1 widths and odd widths for preallocated and allocating overloads") {
        amiom::Device dev(0);
        const std::vector<std::size_t> widths{1u, 13u, 68u, 69u, 256u, 288u, 528u, 1024u, 4096u};
        const std::vector<std::int32_t> row_ids{9, 0, 14, 3, 7, 15, 2};
        const std::size_t src_rows = row_ids.size();
        const std::size_t dst_rows = 16u;

        const amiom::Tensor ids_dev =
            amiom::Tensor::from_vector<std::int32_t>(row_ids, Shape{src_rows}, DataType::I32, dev);

        for (std::size_t w_idx = 0; w_idx < widths.size(); ++w_idx) {
            const std::size_t width = widths[w_idx];
            CAPTURE(width);
            const auto src_host = make_pattern_bytes(src_rows * width, 100u + static_cast<std::uint32_t>(w_idx));
            const auto dst_init = make_pattern_bytes(dst_rows * width, 500u + static_cast<std::uint32_t>(w_idx));

            const amiom::Tensor src_dev =
                amiom::Tensor::from_vector<std::uint8_t>(src_host, Shape{src_rows, width}, DataType::U8, dev);

            // Preallocated overload preserves untouched rows.
            amiom::Tensor dst_dev =
                amiom::Tensor::from_vector<std::uint8_t>(dst_init, Shape{dst_rows, width}, DataType::U8, dev);
            amiom::ops::row_write(src_dev, ids_dev, dst_dev);
            const auto pre_out = dst_dev.to_vector<std::uint8_t>();
            const auto pre_expected = host_row_write_reference(src_host, row_ids, dst_init, dst_rows, width, 0);
            CHECK(pre_out == pre_expected);

            // Allocating overload zero-fills untouched rows and scatters written rows.
            const amiom::Tensor alloc_dev = amiom::ops::row_write(src_dev, ids_dev, dst_rows);
            CHECK(alloc_dev.shape() == Shape{dst_rows, width});
            CHECK(alloc_dev.dtype() == DataType::U8);
            const auto alloc_out = alloc_dev.to_vector<std::uint8_t>();
            const auto alloc_expected = host_row_write_reference(
                src_host, row_ids, std::vector<std::uint8_t>(dst_rows * width, 0u), dst_rows, width, 0);
            CHECK(alloc_out == alloc_expected);
        }
    }

    TEST_CASE("scatter preserves bit-exact bytes across dtypes, ranks, row_offset, and explicit streams") {
        amiom::Device dev(0);
        amiom::Stream custom_stream(dev);

        struct Case {
            DataType dtype;
            Shape src_shape;
            Shape dst_shape;
            std::vector<std::int32_t> row_ids;
            std::int64_t row_offset;
        };

        const std::vector<Case> cases{
            {DataType::U8, Shape{5, 2, 34}, Shape{20, 2, 34}, {0, 4, 9, 12, 1}, 5},
            {DataType::F8_E4M3, Shape{4, 16, 33}, Shape{32, 16, 33}, {10, 0, 21, 3}, 10},
            {DataType::BF16, Shape{4, 2, 4, 16}, Shape{18, 2, 4, 16}, {2, 11, 0, 6}, 3},
            {DataType::F32, Shape{3, 2, 2, 256}, Shape{12, 2, 2, 256}, {5, 1, 7}, 2},
        };

        for (std::size_t idx = 0; idx < cases.size(); ++idx) {
            const auto& tc = cases[idx];
            CAPTURE(idx);
            const std::size_t src_rows = tc.src_shape[0];
            const std::size_t dst_rows = tc.dst_shape[0];
            const std::size_t src_bytes = amiom::byte_size(tc.dtype, tc.src_shape);
            const std::size_t dst_bytes = amiom::byte_size(tc.dtype, tc.dst_shape);
            const std::size_t row_bytes = src_bytes / src_rows;

            auto src_host = make_pattern_bytes(src_bytes, 1000u + static_cast<std::uint32_t>(idx));
            // Inject special floating-point bit patterns (all-ones NaN payload, -0.0, all-zeros).
            if (src_bytes >= 16u) {
                src_host[0] = 0xffu;
                src_host[1] = 0x7fu;
                src_host[2] = 0xffu;
                src_host[3] = 0xffu;
                src_host[4] = 0x00u;
                src_host[5] = 0x00u;
                src_host[6] = 0x00u;
                src_host[7] = 0x80u;
            }
            const auto dst_init = make_pattern_bytes(dst_bytes, 2000u + static_cast<std::uint32_t>(idx));

            const amiom::Tensor src_dev =
                amiom::Tensor::from_vector<std::uint8_t>(src_host, tc.src_shape, tc.dtype, dev, &custom_stream);
            const amiom::Tensor ids_dev = amiom::Tensor::from_vector<std::int32_t>(
                tc.row_ids, Shape{src_rows}, DataType::I32, dev, &custom_stream);

            amiom::Tensor dst_dev =
                amiom::Tensor::from_vector<std::uint8_t>(dst_init, tc.dst_shape, tc.dtype, dev, &custom_stream);
            amiom::ops::row_write(src_dev, ids_dev, dst_dev, tc.row_offset, &custom_stream);
            const auto pre_out = dst_dev.to_vector<std::uint8_t>(&custom_stream);
            const auto pre_expected =
                host_row_write_reference(src_host, tc.row_ids, dst_init, dst_rows, row_bytes, tc.row_offset);
            CHECK(pre_out == pre_expected);

            const amiom::Tensor alloc_dev =
                amiom::ops::row_write(src_dev, ids_dev, dst_rows, tc.row_offset, &custom_stream);
            CHECK(alloc_dev.shape() == tc.dst_shape);
            CHECK(alloc_dev.dtype() == tc.dtype);
            const auto alloc_out = alloc_dev.to_vector<std::uint8_t>(&custom_stream);
            const auto alloc_expected = host_row_write_reference(
                src_host, tc.row_ids, std::vector<std::uint8_t>(dst_bytes, 0u), dst_rows, row_bytes, tc.row_offset);
            CHECK(alloc_out == alloc_expected);
        }
    }

    TEST_CASE("scatter handles zero-extent no-ops and multi-CTA grid_x/grid_y stride loops") {
        amiom::Device dev(0);

        // R == 0 no-op.
        {
            const amiom::Tensor src = amiom::create_device_tensor(Shape{0, 68}, DataType::U8, dev);
            const amiom::Tensor ids = amiom::create_device_tensor(Shape{0}, DataType::I32, dev);
            const auto dst_init = make_pattern_bytes(std::size_t{8} * 68u, 3001u);
            amiom::Tensor dst = amiom::Tensor::from_vector<std::uint8_t>(dst_init, Shape{8, 68}, DataType::U8, dev);

            amiom::ops::row_write(src, ids, dst);
            CHECK(dst.to_vector<std::uint8_t>() == dst_init);

            const amiom::Tensor alloc_dst = amiom::ops::row_write(src, ids, 8u);
            CHECK(alloc_dst.shape() == Shape{8, 68});
            CHECK(alloc_dst.to_vector<std::uint8_t>() == std::vector<std::uint8_t>(std::size_t{8} * 68u, 0u));
        }

        // T == 0 no-op.
        {
            const auto src_host = make_pattern_bytes(std::size_t{3} * 16u, 3002u);
            const std::vector<std::int32_t> ids_host{0, 1, 2};
            const amiom::Tensor src =
                amiom::Tensor::from_vector<std::uint8_t>(src_host, Shape{3, 16}, DataType::U8, dev);
            const amiom::Tensor ids = amiom::Tensor::from_vector<std::int32_t>(ids_host, Shape{3}, DataType::I32, dev);
            amiom::Tensor dst = amiom::create_device_tensor(Shape{0, 16}, DataType::U8, dev);

            CHECK_NOTHROW(amiom::ops::row_write(src, ids, dst));
            const amiom::Tensor alloc_dst = amiom::ops::row_write(src, ids, 0u);
            CHECK(alloc_dst.shape() == Shape{0, 16});
            CHECK(alloc_dst.byte_size() == 0u);
        }

        // row_bytes == 0 no-op.
        {
            const std::vector<std::int32_t> ids_host{0, 2};
            const amiom::Tensor src = amiom::create_device_tensor(Shape{2, 0, 8}, DataType::BF16, dev);
            const amiom::Tensor ids = amiom::Tensor::from_vector<std::int32_t>(ids_host, Shape{2}, DataType::I32, dev);
            amiom::Tensor dst = amiom::create_device_tensor(Shape{4, 0, 8}, DataType::BF16, dev);

            CHECK_NOTHROW(amiom::ops::row_write(src, ids, dst));
            const amiom::Tensor alloc_dst = amiom::ops::row_write(src, ids, 4u);
            CHECK(alloc_dst.shape() == Shape{4, 0, 8});
            CHECK(alloc_dst.byte_size() == 0u);
        }

        // grid_x > 1: 8192 B (512 u32x4 units -> grid_x = 2) and 515 B (515 Byte1 units -> grid_x = 3).
        for (std::size_t width : {std::size_t{8192u}, std::size_t{515u}}) {
            CAPTURE(width);
            const std::vector<std::int32_t> ids_host{3, 0, 5};
            const auto src_host = make_pattern_bytes(3u * width, 3100u + static_cast<std::uint32_t>(width));
            const auto dst_init = make_pattern_bytes(6u * width, 3200u + static_cast<std::uint32_t>(width));

            const amiom::Tensor src =
                amiom::Tensor::from_vector<std::uint8_t>(src_host, Shape{3, width}, DataType::U8, dev);
            const amiom::Tensor ids = amiom::Tensor::from_vector<std::int32_t>(ids_host, Shape{3}, DataType::I32, dev);
            amiom::Tensor dst = amiom::Tensor::from_vector<std::uint8_t>(dst_init, Shape{6, width}, DataType::U8, dev);

            amiom::ops::row_write(src, ids, dst);
            CHECK(
                dst.to_vector<std::uint8_t>() == host_row_write_reference(src_host, ids_host, dst_init, 6u, width, 0));
        }

        // grid_y stride loop: R = 65540 > kMaxRowWriteGridY (65535).
        {
            const std::size_t rows = 65540u;
            std::vector<std::uint32_t> src_host(rows);
            std::vector<std::int32_t> ids_host(rows);
            std::vector<std::uint32_t> expected(rows, 0u);
            for (std::size_t r = 0; r < rows; ++r) {
                src_host[r] = static_cast<std::uint32_t>(r * 2654435761u + 17u);
                const std::size_t target = rows - 1u - r;
                ids_host[r] = static_cast<std::int32_t>(target);
                expected[target] = src_host[r];
            }

            const amiom::Tensor src =
                amiom::Tensor::from_vector<std::uint32_t>(src_host, Shape{rows, 1}, DataType::U32, dev);
            const amiom::Tensor ids =
                amiom::Tensor::from_vector<std::int32_t>(ids_host, Shape{rows}, DataType::I32, dev);
            const amiom::Tensor dst = amiom::ops::row_write(src, ids, rows);
            CHECK(dst.to_vector<std::uint32_t>() == expected);
        }
    }

    TEST_CASE("kSkipRow, negative IDs, and out-of-range targets leave sentinel slots bit-for-bit untouched") {
        amiom::Device dev(0);
        const std::size_t dst_rows = 12u;
        const std::int32_t i32_min = std::numeric_limits<std::int32_t>::min();
        const std::int32_t i32_max = std::numeric_limits<std::int32_t>::max();
        const std::int64_t i64_max = std::numeric_limits<std::int64_t>::max();

        // Mix valid targets, kSkipRow (-1), other negative IDs, and OOB targets across all 3 paths.
        const std::vector<std::int32_t> mixed_ids{kSkipRow, 2, -2, 12, 7, i32_min, i32_max, 0, -100, 11};
        const std::vector<std::int32_t> all_skip_ids{kSkipRow, -5, i32_min, 12, 99, i32_max};

        const amiom::Tensor mixed_ids_dev =
            amiom::Tensor::from_vector<std::int32_t>(mixed_ids, Shape{mixed_ids.size()}, DataType::I32, dev);
        const amiom::Tensor all_skip_dev =
            amiom::Tensor::from_vector<std::int32_t>(all_skip_ids, Shape{all_skip_ids.size()}, DataType::I32, dev);

        for (std::size_t width : {std::size_t{528u}, std::size_t{68u}, std::size_t{13u}}) {
            CAPTURE(width);
            const auto src_host =
                make_pattern_bytes(mixed_ids.size() * width, 4000u + static_cast<std::uint32_t>(width));
            const auto dst_init = make_pattern_bytes(dst_rows * width, 4100u + static_cast<std::uint32_t>(width));

            const amiom::Tensor src_dev =
                amiom::Tensor::from_vector<std::uint8_t>(src_host, Shape{mixed_ids.size(), width}, DataType::U8, dev);

            // Mixed skip + OOB with row_offset == 0.
            {
                amiom::Tensor dst_dev =
                    amiom::Tensor::from_vector<std::uint8_t>(dst_init, Shape{dst_rows, width}, DataType::U8, dev);
                amiom::ops::row_write(src_dev, mixed_ids_dev, dst_dev, 0);
                CHECK(
                    dst_dev.to_vector<std::uint8_t>() ==
                    host_row_write_reference(src_host, mixed_ids, dst_init, dst_rows, width, 0));
            }

            // Mixed skip + OOB with row_offset == 5 (pushes id=7 and id=11 out of bounds >= 12).
            {
                amiom::Tensor dst_dev =
                    amiom::Tensor::from_vector<std::uint8_t>(dst_init, Shape{dst_rows, width}, DataType::U8, dev);
                amiom::ops::row_write(src_dev, mixed_ids_dev, dst_dev, 5);
                CHECK(
                    dst_dev.to_vector<std::uint8_t>() ==
                    host_row_write_reference(src_host, mixed_ids, dst_init, dst_rows, width, 5));
            }

            // Huge row_offset near INT64_MAX must not wrap into valid range [0, dst_rows).
            {
                amiom::Tensor dst_dev =
                    amiom::Tensor::from_vector<std::uint8_t>(dst_init, Shape{dst_rows, width}, DataType::U8, dev);
                amiom::ops::row_write(src_dev, mixed_ids_dev, dst_dev, i64_max - 1);
                CHECK(dst_dev.to_vector<std::uint8_t>() == dst_init);
                amiom::ops::row_write(src_dev, mixed_ids_dev, dst_dev, i64_max);
                CHECK(dst_dev.to_vector<std::uint8_t>() == dst_init);
            }

            // All-skip / all-OOB batch leaves every sentinel byte untouched (prealloc) and zeroed (alloc).
            {
                const auto skip_src_host =
                    make_pattern_bytes(all_skip_ids.size() * width, 4200u + static_cast<std::uint32_t>(width));
                const amiom::Tensor skip_src = amiom::Tensor::from_vector<std::uint8_t>(
                    skip_src_host, Shape{all_skip_ids.size(), width}, DataType::U8, dev);
                amiom::Tensor dst_dev =
                    amiom::Tensor::from_vector<std::uint8_t>(dst_init, Shape{dst_rows, width}, DataType::U8, dev);
                amiom::ops::row_write(skip_src, all_skip_dev, dst_dev, 0);
                CHECK(dst_dev.to_vector<std::uint8_t>() == dst_init);

                const amiom::Tensor alloc_dst = amiom::ops::row_write(skip_src, all_skip_dev, dst_rows, 0);
                CHECK(alloc_dst.to_vector<std::uint8_t>() == std::vector<std::uint8_t>(dst_rows * width, 0u));
            }
        }
    }

    TEST_CASE("aligned and unaligned Tensor::view operands preserve surrounding canaries and enforce aliasing") {
        amiom::Device dev(0);

        struct ViewCase {
            std::size_t width;
            std::size_t src_offset;
            std::size_t dst_offset;
            std::size_t ids_offset;
            std::size_t guard_tail;
        };

        const std::vector<ViewCase> view_cases{
            // 16-byte-aligned views (Vec16).
            {288u, 64u, 128u, 16u, 64u},
            // 4-byte-aligned non-16-byte-aligned views for 68 B index K and 288 B rows (Vec4).
            {68u, 4u, 8u, 4u, 36u},
            {288u, 4u, 12u, 8u, 28u},
            // 1-byte-aligned U8 views (Byte1).
            {68u, 1u, 3u, 4u, 29u},
            {13u, 3u, 1u, 12u, 19u},
        };

        const std::vector<std::int32_t> ids_host{5, kSkipRow, 0, 7, 2};
        const std::size_t src_rows = ids_host.size();
        const std::size_t dst_rows = 8u;

        for (std::size_t idx = 0; idx < view_cases.size(); ++idx) {
            const auto& vc = view_cases[idx];
            CAPTURE(idx);
            CAPTURE(vc.width);
            CAPTURE(vc.src_offset);
            CAPTURE(vc.dst_offset);

            const std::size_t src_bytes = src_rows * vc.width;
            const std::size_t dst_bytes = dst_rows * vc.width;
            const std::size_t ids_bytes = src_rows * sizeof(std::int32_t);

            auto src_backing_host =
                make_pattern_bytes(vc.src_offset + src_bytes + vc.guard_tail, 5000u + static_cast<std::uint32_t>(idx));
            auto dst_backing_host =
                make_pattern_bytes(vc.dst_offset + dst_bytes + vc.guard_tail, 5100u + static_cast<std::uint32_t>(idx));
            auto ids_backing_host =
                make_pattern_bytes(vc.ids_offset + ids_bytes + 16u, 5200u + static_cast<std::uint32_t>(idx));
            std::memcpy(ids_backing_host.data() + vc.ids_offset, ids_host.data(), ids_bytes);

            const amiom::Tensor src_backing = amiom::Tensor::from_vector<std::uint8_t>(
                src_backing_host, Shape{src_backing_host.size()}, DataType::U8, dev);
            amiom::Tensor dst_backing = amiom::Tensor::from_vector<std::uint8_t>(
                dst_backing_host, Shape{dst_backing_host.size()}, DataType::U8, dev);
            const amiom::Tensor ids_backing = amiom::Tensor::from_vector<std::uint8_t>(
                ids_backing_host, Shape{ids_backing_host.size()}, DataType::U8, dev);

            const amiom::Tensor src_view = src_backing.view(vc.src_offset, Shape{src_rows, vc.width}, DataType::U8);
            amiom::Tensor dst_view = dst_backing.view(vc.dst_offset, Shape{dst_rows, vc.width}, DataType::U8);
            const amiom::Tensor ids_view = ids_backing.view(vc.ids_offset, Shape{src_rows}, DataType::I32);

            amiom::ops::row_write(src_view, ids_view, dst_view, 0);

            const auto dst_backing_out = dst_backing.to_vector<std::uint8_t>();
            std::vector<std::uint8_t> expected_backing = dst_backing_host;
            const std::vector<std::uint8_t> src_slice(
                src_backing_host.begin() + static_cast<std::ptrdiff_t>(vc.src_offset),
                src_backing_host.begin() + static_cast<std::ptrdiff_t>(vc.src_offset + src_bytes));
            const std::vector<std::uint8_t> dst_slice(
                dst_backing_host.begin() + static_cast<std::ptrdiff_t>(vc.dst_offset),
                dst_backing_host.begin() + static_cast<std::ptrdiff_t>(vc.dst_offset + dst_bytes));
            const auto expected_view = host_row_write_reference(src_slice, ids_host, dst_slice, dst_rows, vc.width, 0);
            std::memcpy(expected_backing.data() + vc.dst_offset, expected_view.data(), dst_bytes);
            CHECK(dst_backing_out == expected_backing);
        }

        // Disjoint views inside one DeviceBuffer succeed; overlapping views throw std::invalid_argument.
        {
            const std::size_t width = 68u;
            const std::size_t ids_off = 4u;
            const std::size_t ids_bytes = src_rows * sizeof(std::int32_t);  // 20 B -> ends at 24
            const std::size_t src_off = 36u;                                // 4-byte aligned, non-16-byte aligned
            const std::size_t src_bytes = src_rows * width;                 // 340 B -> ends at 376
            const std::size_t dst_off = 396u;                               // 4-byte aligned, 20 B canary gap
            const std::size_t dst_bytes = dst_rows * width;                 // 544 B -> ends at 940
            const std::size_t total_bytes = 980u;

            auto arena_host = make_pattern_bytes(total_bytes, 5300u);
            std::memcpy(arena_host.data() + ids_off, ids_host.data(), ids_bytes);

            amiom::Tensor arena =
                amiom::Tensor::from_vector<std::uint8_t>(arena_host, Shape{total_bytes}, DataType::U8, dev);
            const amiom::Tensor ids_view = arena.view(ids_off, Shape{src_rows}, DataType::I32);
            const amiom::Tensor src_view = arena.view(src_off, Shape{src_rows, width}, DataType::U8);
            amiom::Tensor dst_view = arena.view(dst_off, Shape{dst_rows, width}, DataType::U8);

            amiom::ops::row_write(src_view, ids_view, dst_view, 0);

            auto expected_arena = arena_host;
            const std::vector<std::uint8_t> src_slice(
                arena_host.begin() + static_cast<std::ptrdiff_t>(src_off),
                arena_host.begin() + static_cast<std::ptrdiff_t>(src_off + src_bytes));
            const std::vector<std::uint8_t> dst_slice(
                arena_host.begin() + static_cast<std::ptrdiff_t>(dst_off),
                arena_host.begin() + static_cast<std::ptrdiff_t>(dst_off + dst_bytes));
            const auto expected_dst = host_row_write_reference(src_slice, ids_host, dst_slice, dst_rows, width, 0);
            std::memcpy(expected_arena.data() + dst_off, expected_dst.data(), dst_bytes);
            CHECK(arena.to_vector<std::uint8_t>() == expected_arena);

            // Overlapping src/dst and row_ids/dst in the same DeviceBuffer throw.
            amiom::Tensor overlap_src_dst = arena.view(src_off + width, Shape{dst_rows, width}, DataType::U8);
            CHECK_THROWS_AS(amiom::ops::row_write(src_view, ids_view, overlap_src_dst, 0), std::invalid_argument);
            amiom::Tensor overlap_ids_dst = arena.view(ids_off, Shape{dst_rows, width}, DataType::U8);
            CHECK_THROWS_AS(amiom::ops::row_write(src_view, ids_view, overlap_ids_dst, 0), std::invalid_argument);
        }
    }

    TEST_CASE("zero-alloc Graph capture and repeated replay scatter mutated rows without corrupting skipped slots") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);

        for (std::size_t width : {std::size_t{528u}, std::size_t{68u}, std::size_t{13u}}) {
            CAPTURE(width);
            const std::size_t src_rows = 6u;
            const std::size_t dst_rows = 16u;
            const std::int64_t row_offset = 2;

            const auto dst_init = make_pattern_bytes(dst_rows * width, 6000u + static_cast<std::uint32_t>(width));
            auto src_round1 = make_pattern_bytes(src_rows * width, 6100u + static_cast<std::uint32_t>(width));
            // Poison padded rows (indices 1, 3, 5) that will carry kSkipRow = -1.
            for (std::size_t pad : {std::size_t{1u}, std::size_t{3u}, std::size_t{5u}}) {
                std::memset(src_round1.data() + pad * width, 0xde, width);
            }
            const std::vector<std::int32_t> ids_round1{0, kSkipRow, 5, kSkipRow, 10, kSkipRow};

            amiom::Tensor src = amiom::Tensor::from_vector<std::uint8_t>(
                src_round1, Shape{src_rows, width}, DataType::U8, dev, &stream);
            amiom::Tensor row_ids =
                amiom::Tensor::from_vector<std::int32_t>(ids_round1, Shape{src_rows}, DataType::I32, dev, &stream);
            amiom::Tensor dst =
                amiom::Tensor::from_vector<std::uint8_t>(dst_init, Shape{dst_rows, width}, DataType::U8, dev, &stream);

            const std::size_t alloc_before = dev.allocated_bytes();
            amiom::Graph graph(dev);
            graph.begin_capture(stream);
            amiom::ops::row_write(src, row_ids, dst, row_offset, &stream);
            graph.end_capture(stream);
            CHECK(dev.allocated_bytes() == alloc_before);

            // Replay 1: scatter rows {0, 2, 4} into dst slots {2, 7, 12}; poisoned pad rows stay skipped.
            graph.replay(stream);
            stream.synchronize();
            CHECK(dev.allocated_bytes() == alloc_before);
            auto expected = host_row_write_reference(src_round1, ids_round1, dst_init, dst_rows, width, row_offset);
            CHECK(dst.to_vector<std::uint8_t>(&stream) == expected);

            // Replay 2: mutate src & row_ids in place -> new slots {3, 8, 15} (plus OOB id=14 -> 16 >= 16 and
            // kSkipRow).
            auto src_round2 = make_pattern_bytes(src_rows * width, 6200u + static_cast<std::uint32_t>(width));
            for (std::size_t pad : {std::size_t{0u}, std::size_t{2u}, std::size_t{4u}}) {
                std::memset(src_round2.data() + pad * width, 0xad, width);
            }
            const std::vector<std::int32_t> ids_round2{kSkipRow, 1, kSkipRow, 6, 14, 13};
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint8_t>{src_round2}), src);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::int32_t>{ids_round2}), row_ids);
            graph.replay(stream);
            stream.synchronize();
            CHECK(dev.allocated_bytes() == alloc_before);
            expected = host_row_write_reference(src_round2, ids_round2, expected, dst_rows, width, row_offset);
            CHECK(dst.to_vector<std::uint8_t>(&stream) == expected);

            // Replay 3: all rows poisoned with kSkipRow = -1 -> dst stays completely unchanged.
            const std::vector<std::uint8_t> src_poison(src_rows * width, 0xfeu);
            const std::vector<std::int32_t> ids_all_skip(src_rows, kSkipRow);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint8_t>{src_poison}), src);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::int32_t>{ids_all_skip}), row_ids);
            graph.replay(stream);
            stream.synchronize();
            CHECK(dev.allocated_bytes() == alloc_before);
            CHECK(dst.to_vector<std::uint8_t>(&stream) == expected);
        }
    }
}
