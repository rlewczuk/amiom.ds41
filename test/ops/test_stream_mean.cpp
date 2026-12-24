// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/graph.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/stream_mean.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/stream_mean/stream_mean_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::detail::compute_stream_launch_config;
using amiom::ops::detail::kMaxStreamGridX;
using amiom::ops::detail::kMaxStreamGridY;
using amiom::ops::detail::kStreamCount;
using amiom::ops::detail::kStreamMaxBlockThreads;
using amiom::ops::detail::kStreamWaveSize;
using amiom::ops::detail::select_stream_expand_path;
using amiom::ops::detail::select_stream_mean_path;
using amiom::ops::detail::stream_mean_unit_elems;
using amiom::ops::detail::StreamExpandPlan;
using amiom::ops::detail::StreamMeanLaunchConfig;
using amiom::ops::detail::StreamMeanPath;
using amiom::ops::detail::StreamMeanPlan;
using amiom::ops::detail::StreamMeanTensorMeta;
using amiom::ops::detail::validate_stream_expand_inputs;
using amiom::ops::detail::validate_stream_mean_inputs;

StreamMeanTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer,
    std::size_t byte_offset = 0,
    std::size_t byte_size = 1024,
    std::uintptr_t data_addr = 0x10000u,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    return StreamMeanTensorMeta{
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

std::vector<float> make_f32_pattern(std::size_t n, std::uint32_t seed) {
    std::vector<float> out(n);
    std::uint32_t x = seed * 0x9e3779b9u + 0x13579bdfu;
    for (std::size_t i = 0; i < n; ++i) {
        x ^= x << 13u;
        x ^= x >> 17u;
        x ^= x << 5u;
        const double u = static_cast<double>(x & 0x00ffffffu) / static_cast<double>(0x01000000u);
        out[i] = static_cast<float>((u * 2.0 - 1.0) * 3.5);
    }
    return out;
}

std::vector<amiom::BFloat16> make_bf16_pattern(std::size_t n, std::uint32_t seed) {
    const auto f32 = make_f32_pattern(n, seed);
    std::vector<amiom::BFloat16> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = amiom::BFloat16::from_float_rne(f32[i]);
    }
    return out;
}

std::vector<double> host_stream_mean_ref_f64(std::span<const float> streams, std::size_t rows, std::size_t dim) {
    std::vector<double> out(rows * dim, 0.0);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t d = 0; d < dim; ++d) {
            const double s0 = static_cast<double>(streams[(r * 4u + 0u) * dim + d]);
            const double s1 = static_cast<double>(streams[(r * 4u + 1u) * dim + d]);
            const double s2 = static_cast<double>(streams[(r * 4u + 2u) * dim + d]);
            const double s3 = static_cast<double>(streams[(r * 4u + 3u) * dim + d]);
            out[r * dim + d] = (((s0 + s1) + s2) + s3) * 0.25;
        }
    }
    return out;
}

double compute_rel_l2(std::span<const double> got, std::span<const double> ref) {
    REQUIRE(got.size() == ref.size());
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = got[i] - ref[i];
        diff_sq += d * d;
        ref_sq += ref[i] * ref[i];
    }
    const double denom = std::sqrt(ref_sq);
    return (denom > 0.0) ? (std::sqrt(diff_sq) / denom) : std::sqrt(diff_sq);
}

std::vector<double> f32_to_f64(std::span<const float> src) {
    std::vector<double> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        out[i] = static_cast<double>(src[i]);
    }
    return out;
}

std::vector<double> bf16_to_f64(std::span<const amiom::BFloat16> src) {
    std::vector<double> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        out[i] = static_cast<double>(src[i].to_float());
    }
    return out;
}

std::vector<double> round_ref_to_bf16_f64(std::span<const double> ref_f64) {
    std::vector<double> out(ref_f64.size());
    for (std::size_t i = 0; i < ref_f64.size(); ++i) {
        out[i] = static_cast<double>(amiom::BFloat16::from_float_rne(static_cast<float>(ref_f64[i])).to_float());
    }
    return out;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("stream_mean_unit_elems and constants match specification") {
        CHECK(kStreamCount == 4u);
        CHECK(kStreamWaveSize == 32u);
        CHECK(kStreamMaxBlockThreads == 256u);
        CHECK(stream_mean_unit_elems(StreamMeanPath::Vec, DataType::F32) == 4u);
        CHECK(stream_mean_unit_elems(StreamMeanPath::Vec, DataType::BF16) == 8u);
        CHECK(stream_mean_unit_elems(StreamMeanPath::Scalar, DataType::F32) == 1u);
        CHECK(stream_mean_unit_elems(StreamMeanPath::Scalar, DataType::BF16) == 1u);
    }

    TEST_CASE("select_stream_mean_path requires vector-width divisibility and 16B alignment for Vec") {
        // DS4.1 D = 5120 contiguous and DSpark L37-39 strided taps (out_cols = 3 * 5120).
        CHECK(select_stream_mean_path(DataType::BF16, 5120u, 5120u, 0u, 0x1000u, 0x2000u) == StreamMeanPath::Vec);
        CHECK(select_stream_mean_path(DataType::F32, 5120u, 5120u, 0u, 0x1000u, 0x2000u) == StreamMeanPath::Vec);
        for (std::size_t off : {std::size_t{0u}, std::size_t{5120u}, std::size_t{10240u}}) {
            CHECK(select_stream_mean_path(DataType::BF16, 5120u, 15360u, off, 0x1000u, 0x2000u) == StreamMeanPath::Vec);
            CHECK(select_stream_mean_path(DataType::F32, 5120u, 15360u, off, 0x1000u, 0x2000u) == StreamMeanPath::Vec);
        }

        // D = 4: Vec for F32 (4 elems = 16 B), Scalar for BF16 (needs 8 elems = 16 B).
        CHECK(select_stream_mean_path(DataType::F32, 4u, 4u, 0u, 0x1000u, 0x2000u) == StreamMeanPath::Vec);
        CHECK(select_stream_mean_path(DataType::BF16, 4u, 4u, 0u, 0x1000u, 0x2000u) == StreamMeanPath::Scalar);
        CHECK(select_stream_mean_path(DataType::BF16, 8u, 8u, 0u, 0x1000u, 0x2000u) == StreamMeanPath::Vec);

        // Unaligned D -> Scalar.
        for (std::size_t d : {std::size_t{0u}, std::size_t{1u}, std::size_t{3u}, std::size_t{17u}, std::size_t{129u}}) {
            CHECK(select_stream_mean_path(DataType::F32, d, d, 0u, 0x1000u, 0x2000u) == StreamMeanPath::Scalar);
            CHECK(select_stream_mean_path(DataType::BF16, d, d, 0u, 0x1000u, 0x2000u) == StreamMeanPath::Scalar);
        }

        // Unaligned out_cols or out_col_offset -> Scalar even if D is aligned.
        CHECK(select_stream_mean_path(DataType::F32, 16u, 18u, 0u, 0x1000u, 0x2000u) == StreamMeanPath::Scalar);
        CHECK(select_stream_mean_path(DataType::F32, 16u, 32u, 2u, 0x1000u, 0x2000u) == StreamMeanPath::Scalar);
        CHECK(select_stream_mean_path(DataType::BF16, 16u, 20u, 0u, 0x1000u, 0x2000u) == StreamMeanPath::Scalar);
        CHECK(select_stream_mean_path(DataType::BF16, 16u, 32u, 4u, 0x1000u, 0x2000u) == StreamMeanPath::Scalar);

        // Non-16B-aligned base pointers -> Scalar.
        CHECK(select_stream_mean_path(DataType::F32, 5120u, 5120u, 0u, 0x1004u, 0x2000u) == StreamMeanPath::Scalar);
        CHECK(select_stream_mean_path(DataType::F32, 5120u, 5120u, 0u, 0x1000u, 0x2008u) == StreamMeanPath::Scalar);
        CHECK(select_stream_mean_path(DataType::BF16, 5120u, 5120u, 0u, 0x1004u, 0x2000u) == StreamMeanPath::Scalar);
        CHECK(select_stream_mean_path(DataType::BF16, 5120u, 5120u, 0u, 0x1000u, 0x2002u) == StreamMeanPath::Scalar);
    }

    TEST_CASE("select_stream_expand_path requires vector-width divisibility and 16B alignment for Vec") {
        CHECK(select_stream_expand_path(DataType::BF16, 5120u, 0x1000u, 0x2000u) == StreamMeanPath::Vec);
        CHECK(select_stream_expand_path(DataType::F32, 5120u, 0x1000u, 0x2000u) == StreamMeanPath::Vec);
        CHECK(select_stream_expand_path(DataType::F32, 4u, 0x1000u, 0x2000u) == StreamMeanPath::Vec);
        CHECK(select_stream_expand_path(DataType::BF16, 4u, 0x1000u, 0x2000u) == StreamMeanPath::Scalar);
        CHECK(select_stream_expand_path(DataType::BF16, 8u, 0x1000u, 0x2000u) == StreamMeanPath::Vec);

        for (std::size_t d : {std::size_t{0u}, std::size_t{1u}, std::size_t{3u}, std::size_t{17u}, std::size_t{129u}}) {
            CHECK(select_stream_expand_path(DataType::F32, d, 0x1000u, 0x2000u) == StreamMeanPath::Scalar);
            CHECK(select_stream_expand_path(DataType::BF16, d, 0x1000u, 0x2000u) == StreamMeanPath::Scalar);
        }

        CHECK(select_stream_expand_path(DataType::F32, 5120u, 0x1004u, 0x2000u) == StreamMeanPath::Scalar);
        CHECK(select_stream_expand_path(DataType::F32, 5120u, 0x1000u, 0x2004u) == StreamMeanPath::Scalar);
        CHECK(select_stream_expand_path(DataType::BF16, 5120u, 0x1002u, 0x2000u) == StreamMeanPath::Scalar);
        CHECK(select_stream_expand_path(DataType::BF16, 5120u, 0x1000u, 0x2008u) == StreamMeanPath::Scalar);
    }

    TEST_CASE("compute_stream_launch_config handles no-ops, wave32 block sizing, and grid caps") {
        CHECK(compute_stream_launch_config(0u, 640u) == StreamMeanLaunchConfig{0u, 0u, 0u});
        CHECK(compute_stream_launch_config(4u, 0u) == StreamMeanLaunchConfig{0u, 0u, 0u});

        // Wave32 rounding up to 256 threads.
        CHECK(compute_stream_launch_config(1u, 1u) == StreamMeanLaunchConfig{1u, 1u, 32u});
        CHECK(compute_stream_launch_config(1u, 32u) == StreamMeanLaunchConfig{1u, 1u, 32u});
        CHECK(compute_stream_launch_config(3u, 33u) == StreamMeanLaunchConfig{1u, 3u, 64u});
        CHECK(compute_stream_launch_config(7u, 129u) == StreamMeanLaunchConfig{1u, 7u, 160u});
        CHECK(compute_stream_launch_config(2u, 256u) == StreamMeanLaunchConfig{1u, 2u, 256u});

        // DS4.1 D = 5120: 640 BF16 Vec units -> grid_x = 3; 1280 F32 Vec units -> grid_x = 5.
        CHECK(compute_stream_launch_config(1u, 640u) == StreamMeanLaunchConfig{3u, 1u, 256u});
        CHECK(compute_stream_launch_config(16u, 1280u) == StreamMeanLaunchConfig{5u, 16u, 256u});

        // Grid X and Grid Y caps without integer overflow.
        const std::size_t cap_x_units =
            static_cast<std::size_t>(kMaxStreamGridX) * static_cast<std::size_t>(kStreamMaxBlockThreads);
        CHECK(
            compute_stream_launch_config(1u, cap_x_units) ==
            StreamMeanLaunchConfig{kMaxStreamGridX, 1u, kStreamMaxBlockThreads});
        CHECK(
            compute_stream_launch_config(1u, cap_x_units + 1u) ==
            StreamMeanLaunchConfig{kMaxStreamGridX, 1u, kStreamMaxBlockThreads});
        CHECK(
            compute_stream_launch_config(
                std::numeric_limits<std::size_t>::max(), std::numeric_limits<std::size_t>::max()) ==
            StreamMeanLaunchConfig{kMaxStreamGridX, kMaxStreamGridY, kStreamMaxBlockThreads});
        CHECK(
            compute_stream_launch_config(static_cast<std::size_t>(kMaxStreamGridY) + 1u, 1u) ==
            StreamMeanLaunchConfig{1u, kMaxStreamGridY, 32u});
    }

    TEST_CASE("validate_stream_mean_inputs produces valid plans and enforces decode-only NT policy") {
        const int dev0 = 0;
        const int buf_in = 0;
        const int buf_out = 0;

        // Decode (R == 1) allocating BF16 D = 5120 -> Vec, use_nontemporal = true.
        {
            const Shape s_shape{1, 4, 5120};
            const auto streams =
                make_meta(s_shape, DataType::F32, &dev0, &buf_in, 0u, std::size_t{4} * 5120 * 4, 0x10000u);
            const StreamMeanPlan plan =
                validate_stream_mean_inputs(streams, nullptr, DataType::BF16, 0u, false, nullptr);
            CHECK(plan.out_shape == Shape{1, 5120});
            CHECK(plan.out_dtype == DataType::BF16);
            CHECK(plan.rows == 1u);
            CHECK(plan.dim == 5120u);
            CHECK(plan.out_cols == 5120u);
            CHECK(plan.out_col_offset == 0u);
            CHECK(plan.path == StreamMeanPath::Vec);
            CHECK(plan.units_per_row == 640u);
            CHECK(plan.launch == StreamMeanLaunchConfig{3u, 1u, 256u});
            CHECK(plan.use_nontemporal);
            CHECK_FALSE(plan.is_noop);
        }

        // Prefill (R == 7 > 1) strided DSpark L38 tap into [7, 3 * 5120] at offset 5120 -> use_nontemporal = false.
        {
            const Shape s_shape{7, 4, 5120};
            const Shape o_shape{7, 15360};
            const auto streams =
                make_meta(s_shape, DataType::F32, &dev0, &buf_in, 0u, std::size_t{7} * 4 * 5120 * 4, 0x10000u);
            const auto out =
                make_meta(o_shape, DataType::BF16, &dev0, &buf_out, 0u, std::size_t{7} * 15360 * 2, 0x40000u);
            const StreamMeanPlan plan = validate_stream_mean_inputs(streams, &out, DataType::BF16, 5120u, true, &dev0);
            CHECK(plan.out_shape == o_shape);
            CHECK(plan.out_dtype == DataType::BF16);
            CHECK(plan.rows == 7u);
            CHECK(plan.dim == 5120u);
            CHECK(plan.out_cols == 15360u);
            CHECK(plan.out_col_offset == 5120u);
            CHECK(plan.path == StreamMeanPath::Vec);
            CHECK(plan.units_per_row == 640u);
            CHECK(plan.launch == StreamMeanLaunchConfig{3u, 7u, 256u});
            CHECK_FALSE(plan.use_nontemporal);
            CHECK_FALSE(plan.is_noop);
        }

        // R == 0 no-op succeeds without launching a kernel and sets use_nontemporal = false.
        {
            const Shape s_shape{0, 4, 5120};
            const Shape o_shape{0, 15360};
            const auto streams = make_meta(s_shape, DataType::F32, &dev0, &buf_in, 0u, 0u, 0u);
            const auto out = make_meta(o_shape, DataType::F32, &dev0, &buf_out, 0u, 0u, 0u);
            const StreamMeanPlan plan =
                validate_stream_mean_inputs(streams, &out, DataType::F32, 10240u, true, nullptr);
            CHECK(plan.is_noop);
            CHECK_FALSE(plan.use_nontemporal);
            CHECK(plan.launch == StreamMeanLaunchConfig{0u, 0u, 0u});
        }

        // Disjoint views inside one DeviceBuffer are permitted.
        {
            const Shape s_shape{2, 4, 17};
            const Shape o_shape{2, 17};
            const std::size_t s_bytes = std::size_t{2} * 4 * 17 * 4;
            const std::size_t o_bytes = std::size_t{2} * 17 * 4;
            const auto streams = make_meta(s_shape, DataType::F32, &dev0, &buf_in, 0u, s_bytes, 0x10000u);
            const auto out = make_meta(o_shape, DataType::F32, &dev0, &buf_in, s_bytes, o_bytes, 0x10000u + s_bytes);
            const StreamMeanPlan plan = validate_stream_mean_inputs(streams, &out, DataType::F32, 0u, false, &dev0);
            CHECK(plan.path == StreamMeanPath::Scalar);
            CHECK(plan.units_per_row == 17u);
            CHECK(plan.launch == StreamMeanLaunchConfig{1u, 2u, 32u});
            CHECK_FALSE(plan.use_nontemporal);
        }
    }

    TEST_CASE("validate_stream_mean_inputs rejects invalid metadata, shapes, offsets, dtypes, layouts, and aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf_in = 0;
        const int buf_out = 0;
        const Shape valid_s{2, 4, 16};
        const Shape valid_o{2, 16};
        const auto s_ok = make_meta(valid_s, DataType::F32, &dev0, &buf_in, 0u, std::size_t{2} * 4 * 16 * 4, 0x10000u);
        const auto o_ok = make_meta(valid_o, DataType::BF16, &dev0, &buf_out, 0u, std::size_t{2} * 16 * 2, 0x20000u);

        // Uninitialized / empty buffers.
        {
            auto bad = s_ok;
            bad.has_buffer = false;
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(bad, &o_ok, DataType::BF16, 0u, false, nullptr),
                std::invalid_argument);
        }
        {
            auto bad = o_ok;
            bad.has_buffer = false;
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(s_ok, &bad, DataType::BF16, 0u, false, nullptr),
                std::invalid_argument);
        }

        // OpaquePacked layout rejected on both streams and out.
        {
            auto bad = s_ok;
            bad.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(bad, &o_ok, DataType::BF16, 0u, false, nullptr),
                std::invalid_argument);
        }
        {
            auto bad = o_ok;
            bad.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(s_ok, &bad, DataType::BF16, 0u, false, nullptr),
                std::invalid_argument);
        }

        // Unsupported dtypes.
        {
            auto bad = s_ok;
            bad.dtype = DataType::BF16;
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(bad, &o_ok, DataType::BF16, 0u, false, nullptr),
                std::invalid_argument);
        }
        {
            auto bad = o_ok;
            bad.dtype = DataType::F16;
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(s_ok, &bad, DataType::BF16, 0u, false, nullptr),
                std::invalid_argument);
        }
        CHECK_THROWS_AS(
            (void)validate_stream_mean_inputs(s_ok, nullptr, DataType::F16, 0u, false, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_stream_mean_inputs(s_ok, nullptr, DataType::I32, 0u, false, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_stream_mean_inputs(s_ok, nullptr, DataType::MXFP4, 0u, false, nullptr),
            std::invalid_argument);

        // Misaligned byte_offset.
        {
            auto bad = s_ok;
            bad.byte_offset = 2u;
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(bad, &o_ok, DataType::BF16, 0u, false, nullptr),
                std::invalid_argument);
        }
        {
            auto bad = o_ok;
            bad.byte_offset = 1u;
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(s_ok, &bad, DataType::BF16, 0u, false, nullptr),
                std::invalid_argument);
        }

        // Wrong ranks, dim[1] != 4, D == 0.
        {
            const Shape bad_rank{2, 64};
            const auto bad = make_meta(bad_rank, DataType::F32, &dev0, &buf_in);
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(bad, &o_ok, DataType::BF16, 0u, false, nullptr),
                std::invalid_argument);
        }
        {
            const Shape bad_s4{2, 3, 16};
            const auto bad = make_meta(bad_s4, DataType::F32, &dev0, &buf_in);
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(bad, &o_ok, DataType::BF16, 0u, false, nullptr),
                std::invalid_argument);
        }
        {
            const Shape bad_d0{2, 4, 0};
            const auto bad = make_meta(bad_d0, DataType::F32, &dev0, &buf_in, 0u, 0u, 0u);
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(bad, nullptr, DataType::BF16, 0u, false, nullptr),
                std::invalid_argument);
        }
        {
            const Shape bad_o_rank{2, 1, 16};
            const auto bad = make_meta(bad_o_rank, DataType::BF16, &dev0, &buf_out);
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(s_ok, &bad, DataType::BF16, 0u, false, nullptr),
                std::invalid_argument);
        }

        // Row mismatch.
        {
            const Shape bad_rows{3, 16};
            const auto bad = make_meta(bad_rows, DataType::BF16, &dev0, &buf_out);
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(s_ok, &bad, DataType::BF16, 0u, false, nullptr),
                std::invalid_argument);
        }

        // Contiguous overload rejects out.shape() != [R, D] or nonzero offset.
        {
            const Shape wide_o{2, 48};
            const auto wide = make_meta(wide_o, DataType::BF16, &dev0, &buf_out, 0u, std::size_t{2} * 48 * 2, 0x20000u);
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(s_ok, &wide, DataType::BF16, 0u, false, nullptr),
                std::invalid_argument);
            CHECK_NOTHROW((void)validate_stream_mean_inputs(s_ok, &wide, DataType::BF16, 0u, true, nullptr));
            CHECK_NOTHROW((void)validate_stream_mean_inputs(s_ok, &wide, DataType::BF16, 32u, true, nullptr));
            // Out-of-bounds and overflow out_col_offset in strided mode.
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(s_ok, &wide, DataType::BF16, 33u, true, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(s_ok, &wide, DataType::BF16, 48u, true, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(s_ok, &wide, DataType::BF16, 49u, true, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(
                    s_ok, &wide, DataType::BF16, std::numeric_limits<std::size_t>::max(), true, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(
                    s_ok, &wide, DataType::BF16, std::numeric_limits<std::size_t>::max() - 8u, true, nullptr),
                std::invalid_argument);
        }

        // Device and stream mismatches.
        {
            auto bad = o_ok;
            bad.device = &dev1;
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(s_ok, &bad, DataType::BF16, 0u, false, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(s_ok, &o_ok, DataType::BF16, 0u, false, &dev1),
                std::invalid_argument);
        }

        // Input/output aliasing.
        {
            auto alias = o_ok;
            alias.buffer = &buf_in;
            alias.byte_offset = 64u;
            CHECK_THROWS_AS(
                (void)validate_stream_mean_inputs(s_ok, &alias, DataType::BF16, 0u, false, nullptr),
                std::invalid_argument);
        }
    }

    TEST_CASE("validate_stream_expand_inputs produces valid plans and rejects invalid inputs") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf_in = 0;
        const int buf_out = 0;

        // Valid decode (R == 1) allocating BF16 D = 5120 -> Vec, use_nontemporal = true.
        {
            const Shape e_shape{1, 5120};
            const auto embed = make_meta(e_shape, DataType::BF16, &dev0, &buf_in, 0u, std::size_t{5120} * 2, 0x10000u);
            const StreamExpandPlan plan = validate_stream_expand_inputs(embed, nullptr, nullptr);
            CHECK(plan.out_shape == Shape{1, 4, 5120});
            CHECK(plan.embed_dtype == DataType::BF16);
            CHECK(plan.rows == 1u);
            CHECK(plan.dim == 5120u);
            CHECK(plan.path == StreamMeanPath::Vec);
            CHECK(plan.units_per_row == 640u);
            CHECK(plan.launch == StreamMeanLaunchConfig{3u, 1u, 256u});
            CHECK(plan.use_nontemporal);
            CHECK_FALSE(plan.is_noop);
        }

        // Valid prefill (R == 8) preallocated F32 -> use_nontemporal = false.
        {
            const Shape e_shape{8, 5120};
            const Shape o_shape{8, 4, 5120};
            const auto embed =
                make_meta(e_shape, DataType::F32, &dev0, &buf_in, 0u, std::size_t{8} * 5120 * 4, 0x10000u);
            const auto out =
                make_meta(o_shape, DataType::F32, &dev0, &buf_out, 0u, std::size_t{8} * 4 * 5120 * 4, 0x40000u);
            const StreamExpandPlan plan = validate_stream_expand_inputs(embed, &out, &dev0);
            CHECK(plan.path == StreamMeanPath::Vec);
            CHECK(plan.units_per_row == 1280u);
            CHECK(plan.launch == StreamMeanLaunchConfig{5u, 8u, 256u});
            CHECK_FALSE(plan.use_nontemporal);
            CHECK_FALSE(plan.is_noop);
        }

        // R == 0 no-op.
        {
            const Shape e_shape{0, 17};
            const Shape o_shape{0, 4, 17};
            const auto embed = make_meta(e_shape, DataType::BF16, &dev0, &buf_in, 0u, 0u, 0u);
            const auto out = make_meta(o_shape, DataType::F32, &dev0, &buf_out, 0u, 0u, 0u);
            const StreamExpandPlan plan = validate_stream_expand_inputs(embed, &out, nullptr);
            CHECK(plan.is_noop);
            CHECK_FALSE(plan.use_nontemporal);
            CHECK(plan.launch == StreamMeanLaunchConfig{0u, 0u, 0u});
        }

        // Rejections.
        const Shape valid_e{2, 16};
        const Shape valid_o{2, 4, 16};
        const auto e_ok = make_meta(valid_e, DataType::BF16, &dev0, &buf_in, 0u, std::size_t{2} * 16 * 2, 0x10000u);
        const auto o_ok = make_meta(valid_o, DataType::F32, &dev0, &buf_out, 0u, std::size_t{2} * 4 * 16 * 4, 0x20000u);

        {
            auto bad = e_ok;
            bad.has_buffer = false;
            CHECK_THROWS_AS((void)validate_stream_expand_inputs(bad, &o_ok, nullptr), std::invalid_argument);
        }
        {
            auto bad = e_ok;
            bad.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS((void)validate_stream_expand_inputs(bad, &o_ok, nullptr), std::invalid_argument);
        }
        {
            auto bad = o_ok;
            bad.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS((void)validate_stream_expand_inputs(e_ok, &bad, nullptr), std::invalid_argument);
        }
        {
            auto bad = e_ok;
            bad.dtype = DataType::F16;
            CHECK_THROWS_AS((void)validate_stream_expand_inputs(bad, &o_ok, nullptr), std::invalid_argument);
        }
        {
            auto bad = o_ok;
            bad.dtype = DataType::BF16;
            CHECK_THROWS_AS((void)validate_stream_expand_inputs(e_ok, &bad, nullptr), std::invalid_argument);
        }
        {
            auto bad = e_ok;
            bad.byte_offset = 1u;
            CHECK_THROWS_AS((void)validate_stream_expand_inputs(bad, &o_ok, nullptr), std::invalid_argument);
        }
        {
            auto bad = o_ok;
            bad.byte_offset = 2u;
            CHECK_THROWS_AS((void)validate_stream_expand_inputs(e_ok, &bad, nullptr), std::invalid_argument);
        }
        {
            const Shape bad_rank{2, 1, 16};
            const auto bad = make_meta(bad_rank, DataType::BF16, &dev0, &buf_in);
            CHECK_THROWS_AS((void)validate_stream_expand_inputs(bad, &o_ok, nullptr), std::invalid_argument);
        }
        {
            const Shape bad_d0{2, 0};
            const auto bad = make_meta(bad_d0, DataType::BF16, &dev0, &buf_in, 0u, 0u, 0u);
            CHECK_THROWS_AS((void)validate_stream_expand_inputs(bad, nullptr, nullptr), std::invalid_argument);
        }
        {
            const Shape bad_o_s{2, 3, 16};
            const auto bad = make_meta(bad_o_s, DataType::F32, &dev0, &buf_out);
            CHECK_THROWS_AS((void)validate_stream_expand_inputs(e_ok, &bad, nullptr), std::invalid_argument);
        }
        {
            const Shape bad_o_d{2, 4, 32};
            const auto bad = make_meta(bad_o_d, DataType::F32, &dev0, &buf_out);
            CHECK_THROWS_AS((void)validate_stream_expand_inputs(e_ok, &bad, nullptr), std::invalid_argument);
        }
        {
            auto bad = o_ok;
            bad.device = &dev1;
            CHECK_THROWS_AS((void)validate_stream_expand_inputs(e_ok, &bad, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_stream_expand_inputs(e_ok, &o_ok, &dev1), std::invalid_argument);
        }
        {
            auto alias = o_ok;
            alias.buffer = &buf_in;
            alias.byte_offset = 0u;
            CHECK_THROWS_AS((void)validate_stream_expand_inputs(e_ok, &alias, nullptr), std::invalid_argument);
        }
    }
}

TEST_SUITE("device") {
    TEST_CASE("stream_mean matches fp64 reference across DS4.1 D=5120 and unaligned D for F32 and BF16") {
        amiom::Device dev(0);

        struct MeanCase {
            std::size_t rows;
            std::size_t dim;
        };
        const std::vector<MeanCase> cases{
            {1u, 5120u},
            {7u, 5120u},
            {16u, 5120u},
            {1u, 1u},
            {5u, 1u},
            {1u, 3u},
            {5u, 3u},
            {1u, 4u},
            {5u, 4u},
            {1u, 17u},
            {5u, 17u},
            {1u, 129u},
            {5u, 129u},
        };

        for (std::size_t idx = 0; idx < cases.size(); ++idx) {
            const auto& c = cases[idx];
            CAPTURE(c.rows);
            CAPTURE(c.dim);

            const auto streams_host = make_f32_pattern(c.rows * 4u * c.dim, 1000u + static_cast<std::uint32_t>(idx));
            const auto ref_f64 = host_stream_mean_ref_f64(streams_host, c.rows, c.dim);
            const amiom::Tensor streams_dev =
                amiom::Tensor::from_vector<float>(streams_host, Shape{c.rows, 4u, c.dim}, DataType::F32, dev);

            // F32 allocating and preallocated contiguous.
            {
                const amiom::Tensor out_alloc = amiom::ops::stream_mean(streams_dev, DataType::F32);
                REQUIRE(out_alloc.shape() == Shape{c.rows, c.dim});
                REQUIRE(out_alloc.dtype() == DataType::F32);
                const auto got_alloc = out_alloc.to_vector<float>();
                CHECK(compute_rel_l2(f32_to_f64(got_alloc), ref_f64) <= 1e-5);

                amiom::Tensor out_pre = amiom::create_device_tensor(Shape{c.rows, c.dim}, DataType::F32, dev);
                amiom::ops::stream_mean(streams_dev, out_pre);
                CHECK(out_pre.to_vector<float>() == got_alloc);
            }

            // BF16 allocating (default out_dtype) and preallocated contiguous.
            {
                const auto ref_bf16_f64 = round_ref_to_bf16_f64(ref_f64);
                const amiom::Tensor out_alloc = amiom::ops::stream_mean(streams_dev);
                REQUIRE(out_alloc.shape() == Shape{c.rows, c.dim});
                REQUIRE(out_alloc.dtype() == DataType::BF16);
                const auto got_alloc = out_alloc.to_vector<amiom::BFloat16>();
                CHECK(compute_rel_l2(bf16_to_f64(got_alloc), ref_bf16_f64) <= 1e-3);
                CHECK(compute_rel_l2(bf16_to_f64(got_alloc), ref_f64) <= 3e-3);

                amiom::Tensor out_pre = amiom::create_device_tensor(Shape{c.rows, c.dim}, DataType::BF16, dev);
                amiom::ops::stream_mean(streams_dev, out_pre);
                CHECK(out_pre.to_vector<amiom::BFloat16>() == got_alloc);
            }
        }

        // R == 0 no-op across allocating, preallocated contiguous, and preallocated strided.
        for (std::size_t dim : {std::size_t{5120u}, std::size_t{17u}}) {
            const amiom::Tensor empty_streams = amiom::create_device_tensor(Shape{0u, 4u, dim}, DataType::F32, dev);
            const amiom::Tensor out_bf16 = amiom::ops::stream_mean(empty_streams, DataType::BF16);
            CHECK(out_bf16.shape() == Shape{0u, dim});
            CHECK(out_bf16.byte_size() == 0u);
            const amiom::Tensor out_f32 = amiom::ops::stream_mean(empty_streams, DataType::F32);
            CHECK(out_f32.shape() == Shape{0u, dim});
            CHECK(out_f32.byte_size() == 0u);

            amiom::Tensor pre_contig = amiom::create_device_tensor(Shape{0u, dim}, DataType::BF16, dev);
            CHECK_NOTHROW(amiom::ops::stream_mean(empty_streams, pre_contig));

            amiom::Tensor pre_strided = amiom::create_device_tensor(Shape{0u, 3u * dim}, DataType::BF16, dev);
            CHECK_NOTHROW(amiom::ops::stream_mean(empty_streams, pre_strided, dim));
        }

        // Quiet NaN preservation on BF16 RNE path (both Vec D=8 and Scalar D=3).
        for (std::size_t dim : {std::size_t{8u}, std::size_t{3u}}) {
            std::vector<float> streams_host(4u * dim, 1.0f);
            streams_host[0] = std::bit_cast<float>(0x7fffffffu);  // quiet NaN with all-ones payload
            const amiom::Tensor streams_dev =
                amiom::Tensor::from_vector<float>(streams_host, Shape{1u, 4u, dim}, DataType::F32, dev);
            const amiom::Tensor out = amiom::ops::stream_mean(streams_dev, DataType::BF16);
            const auto got = out.to_vector<amiom::BFloat16>();
            CHECK(std::isnan(got[0].to_float()));
            for (std::size_t d = 1; d < dim; ++d) {
                CHECK(got[d].to_float() == doctest::Approx(1.0f));
            }
        }
    }

    TEST_CASE("stream_mean strided DSpark L37-39 tap writes preserve non-target sentinel columns bit-for-bit") {
        amiom::Device dev(0);

        // DSpark [R, 3 * 5120] Vec path (BF16 and F32) for decode (R=1) and prefill (R=7).
        for (std::size_t rows : {std::size_t{1u}, std::size_t{7u}}) {
            constexpr std::size_t kDim = 5120u;
            constexpr std::size_t kOutCols = 3u * kDim;
            CAPTURE(rows);

            // BF16 taps: write offset 0, 5120, 10240 sequentially and verify sentinels after every write.
            {
                const amiom::BFloat16 sentinel{0xbeefu};
                std::vector<amiom::BFloat16> expected(rows * kOutCols, sentinel);
                amiom::Tensor tap_buf =
                    amiom::Tensor::from_vector<amiom::BFloat16>(expected, Shape{rows, kOutCols}, DataType::BF16, dev);

                std::vector<bool> written_slot(3u, false);
                for (std::size_t slot = 0; slot < 3u; ++slot) {
                    const std::size_t col_off = slot * kDim;
                    const auto s_host =
                        make_f32_pattern(rows * 4u * kDim, 2000u + static_cast<std::uint32_t>(rows * 10u + slot));
                    const auto ref_f64 = host_stream_mean_ref_f64(s_host, rows, kDim);
                    const amiom::Tensor s_dev =
                        amiom::Tensor::from_vector<float>(s_host, Shape{rows, 4u, kDim}, DataType::F32, dev);

                    amiom::ops::stream_mean(s_dev, tap_buf, col_off);
                    const auto got_all = tap_buf.to_vector<amiom::BFloat16>();
                    written_slot[slot] = true;

                    std::vector<double> got_slice_f64;
                    got_slice_f64.reserve(rows * kDim);
                    for (std::size_t r = 0; r < rows; ++r) {
                        for (std::size_t d = 0; d < kDim; ++d) {
                            const amiom::BFloat16 v = got_all[r * kOutCols + col_off + d];
                            expected[r * kOutCols + col_off + d] = v;
                            got_slice_f64.push_back(static_cast<double>(v.to_float()));
                        }
                    }
                    CHECK(compute_rel_l2(got_slice_f64, round_ref_to_bf16_f64(ref_f64)) <= 1e-3);
                    CHECK(compute_rel_l2(got_slice_f64, ref_f64) <= 3e-3);

                    // Every untouched column and previously written tap stays bit-identical.
                    for (std::size_t s = 0; s < 3u; ++s) {
                        if (s == slot) {
                            continue;
                        }
                        const std::size_t off = s * kDim;
                        for (std::size_t r = 0; r < rows; ++r) {
                            for (std::size_t d = 0; d < kDim; ++d) {
                                const std::size_t idx = r * kOutCols + off + d;
                                REQUIRE(got_all[idx].bits == (written_slot[s] ? expected[idx].bits : sentinel.bits));
                            }
                        }
                    }
                }
            }

            // F32 taps: write offset 10240, 0, 5120 in non-monotonic order.
            {
                const float sentinel_f32 = std::bit_cast<float>(0xc1234567u);
                const std::uint32_t sentinel_bits = std::bit_cast<std::uint32_t>(sentinel_f32);
                std::vector<float> expected(rows * kOutCols, sentinel_f32);
                amiom::Tensor tap_buf =
                    amiom::Tensor::from_vector<float>(expected, Shape{rows, kOutCols}, DataType::F32, dev);

                std::vector<bool> written_slot(3u, false);
                for (std::size_t slot : {std::size_t{2u}, std::size_t{0u}, std::size_t{1u}}) {
                    const std::size_t col_off = slot * kDim;
                    const auto s_host =
                        make_f32_pattern(rows * 4u * kDim, 2500u + static_cast<std::uint32_t>(rows * 10u + slot));
                    const auto ref_f64 = host_stream_mean_ref_f64(s_host, rows, kDim);
                    const amiom::Tensor s_dev =
                        amiom::Tensor::from_vector<float>(s_host, Shape{rows, 4u, kDim}, DataType::F32, dev);

                    amiom::ops::stream_mean(s_dev, tap_buf, col_off);
                    const auto got_all = tap_buf.to_vector<float>();
                    written_slot[slot] = true;

                    std::vector<double> got_slice_f64;
                    got_slice_f64.reserve(rows * kDim);
                    for (std::size_t r = 0; r < rows; ++r) {
                        for (std::size_t d = 0; d < kDim; ++d) {
                            const float v = got_all[r * kOutCols + col_off + d];
                            expected[r * kOutCols + col_off + d] = v;
                            got_slice_f64.push_back(static_cast<double>(v));
                        }
                    }
                    CHECK(compute_rel_l2(got_slice_f64, ref_f64) <= 1e-5);

                    for (std::size_t s = 0; s < 3u; ++s) {
                        if (s == slot) {
                            continue;
                        }
                        const std::size_t off = s * kDim;
                        for (std::size_t r = 0; r < rows; ++r) {
                            for (std::size_t d = 0; d < kDim; ++d) {
                                const std::size_t idx = r * kOutCols + off + d;
                                const std::uint32_t exp_bits =
                                    written_slot[s] ? std::bit_cast<std::uint32_t>(expected[idx]) : sentinel_bits;
                                REQUIRE(std::bit_cast<std::uint32_t>(got_all[idx]) == exp_bits);
                            }
                        }
                    }
                }
            }
        }

        // Unaligned scalar strided write (D=17 into out_cols=53 at out_col_offset=19) for R=1 and R=4.
        for (std::size_t rows : {std::size_t{1u}, std::size_t{4u}}) {
            constexpr std::size_t kDim = 17u;
            constexpr std::size_t kOutCols = 53u;
            constexpr std::size_t kColOff = 19u;
            const auto s_host = make_f32_pattern(rows * 4u * kDim, 2900u + static_cast<std::uint32_t>(rows));
            const auto ref_f64 = host_stream_mean_ref_f64(s_host, rows, kDim);
            const amiom::Tensor s_dev =
                amiom::Tensor::from_vector<float>(s_host, Shape{rows, 4u, kDim}, DataType::F32, dev);

            // BF16 scalar strided.
            {
                const amiom::BFloat16 sentinel{0xcafeu};
                const std::vector<amiom::BFloat16> init(rows * kOutCols, sentinel);
                amiom::Tensor out =
                    amiom::Tensor::from_vector<amiom::BFloat16>(init, Shape{rows, kOutCols}, DataType::BF16, dev);
                amiom::ops::stream_mean(s_dev, out, kColOff);
                const auto got = out.to_vector<amiom::BFloat16>();
                std::vector<double> slice_f64;
                for (std::size_t r = 0; r < rows; ++r) {
                    for (std::size_t c = 0; c < kOutCols; ++c) {
                        if (c >= kColOff && c < kColOff + kDim) {
                            slice_f64.push_back(static_cast<double>(got[r * kOutCols + c].to_float()));
                        } else {
                            REQUIRE(got[r * kOutCols + c].bits == sentinel.bits);
                        }
                    }
                }
                CHECK(compute_rel_l2(slice_f64, round_ref_to_bf16_f64(ref_f64)) <= 1e-3);
                CHECK(compute_rel_l2(slice_f64, ref_f64) <= 3e-3);
            }

            // F32 scalar strided.
            {
                const float sentinel = std::bit_cast<float>(0x41aabbccu);
                const std::uint32_t sentinel_bits = std::bit_cast<std::uint32_t>(sentinel);
                const std::vector<float> init(rows * kOutCols, sentinel);
                amiom::Tensor out = amiom::Tensor::from_vector<float>(init, Shape{rows, kOutCols}, DataType::F32, dev);
                amiom::ops::stream_mean(s_dev, out, kColOff);
                const auto got = out.to_vector<float>();
                std::vector<double> slice_f64;
                for (std::size_t r = 0; r < rows; ++r) {
                    for (std::size_t c = 0; c < kOutCols; ++c) {
                        if (c >= kColOff && c < kColOff + kDim) {
                            slice_f64.push_back(static_cast<double>(got[r * kOutCols + c]));
                        } else {
                            REQUIRE(std::bit_cast<std::uint32_t>(got[r * kOutCols + c]) == sentinel_bits);
                        }
                    }
                }
                CHECK(compute_rel_l2(slice_f64, ref_f64) <= 1e-5);
            }
        }
    }

    TEST_CASE("stream_expand replicates BF16 and F32 embeds bit-for-bit across all 4 streams with scale=1.0") {
        amiom::Device dev(0);

        struct ExpandCase {
            std::size_t rows;
            std::size_t dim;
        };
        const std::vector<ExpandCase> cases{
            {1u, 5120u},
            {7u, 5120u},
            {16u, 5120u},
            {1u, 1u},
            {5u, 1u},
            {1u, 3u},
            {5u, 3u},
            {1u, 4u},
            {5u, 4u},
            {1u, 17u},
            {5u, 17u},
            {1u, 129u},
            {5u, 129u},
        };

        for (std::size_t idx = 0; idx < cases.size(); ++idx) {
            const auto& c = cases[idx];
            CAPTURE(c.rows);
            CAPTURE(c.dim);

            // BF16 -> F32 [R, 4, D].
            {
                const auto embed_host = make_bf16_pattern(c.rows * c.dim, 3000u + static_cast<std::uint32_t>(idx));
                const amiom::Tensor embed_dev =
                    amiom::Tensor::from_vector<amiom::BFloat16>(embed_host, Shape{c.rows, c.dim}, DataType::BF16, dev);

                const amiom::Tensor out_alloc = amiom::ops::stream_expand(embed_dev);
                REQUIRE(out_alloc.shape() == Shape{c.rows, 4u, c.dim});
                REQUIRE(out_alloc.dtype() == DataType::F32);
                const auto got = out_alloc.to_vector<float>();

                std::vector<double> ref_f64(c.rows * 4u * c.dim);
                for (std::size_t r = 0; r < c.rows; ++r) {
                    for (std::size_t d = 0; d < c.dim; ++d) {
                        const float expected_f = embed_host[r * c.dim + d].to_float();
                        const std::uint32_t expected_bits = std::bit_cast<std::uint32_t>(expected_f);
                        const std::uint32_t s0_bits = std::bit_cast<std::uint32_t>(got[(r * 4u + 0u) * c.dim + d]);
                        REQUIRE(s0_bits == expected_bits);
                        for (std::size_t s = 0; s < 4u; ++s) {
                            const std::size_t out_idx = (r * 4u + s) * c.dim + d;
                            REQUIRE(std::bit_cast<std::uint32_t>(got[out_idx]) == s0_bits);
                            ref_f64[out_idx] = static_cast<double>(expected_f);
                        }
                    }
                }
                CHECK(compute_rel_l2(f32_to_f64(got), ref_f64) <= 1e-5);

                amiom::Tensor out_pre = amiom::create_device_tensor(Shape{c.rows, 4u, c.dim}, DataType::F32, dev);
                amiom::ops::stream_expand(embed_dev, out_pre);
                CHECK(out_pre.to_vector<float>() == got);
            }

            // F32 -> F32 [R, 4, D].
            {
                const auto embed_host = make_f32_pattern(c.rows * c.dim, 3500u + static_cast<std::uint32_t>(idx));
                const amiom::Tensor embed_dev =
                    amiom::Tensor::from_vector<float>(embed_host, Shape{c.rows, c.dim}, DataType::F32, dev);

                const amiom::Tensor out_alloc = amiom::ops::stream_expand(embed_dev);
                REQUIRE(out_alloc.shape() == Shape{c.rows, 4u, c.dim});
                REQUIRE(out_alloc.dtype() == DataType::F32);
                const auto got = out_alloc.to_vector<float>();

                std::vector<double> ref_f64(c.rows * 4u * c.dim);
                for (std::size_t r = 0; r < c.rows; ++r) {
                    for (std::size_t d = 0; d < c.dim; ++d) {
                        const float expected_f = embed_host[r * c.dim + d];
                        const std::uint32_t expected_bits = std::bit_cast<std::uint32_t>(expected_f);
                        const std::uint32_t s0_bits = std::bit_cast<std::uint32_t>(got[(r * 4u + 0u) * c.dim + d]);
                        REQUIRE(s0_bits == expected_bits);
                        for (std::size_t s = 0; s < 4u; ++s) {
                            const std::size_t out_idx = (r * 4u + s) * c.dim + d;
                            REQUIRE(std::bit_cast<std::uint32_t>(got[out_idx]) == s0_bits);
                            ref_f64[out_idx] = static_cast<double>(expected_f);
                        }
                    }
                }
                CHECK(compute_rel_l2(f32_to_f64(got), ref_f64) <= 1e-5);

                amiom::Tensor out_pre = amiom::create_device_tensor(Shape{c.rows, 4u, c.dim}, DataType::F32, dev);
                amiom::ops::stream_expand(embed_dev, out_pre);
                CHECK(out_pre.to_vector<float>() == got);
            }
        }

        // R == 0 no-op for BF16 and F32.
        for (DataType dt : {DataType::BF16, DataType::F32}) {
            const amiom::Tensor empty_embed = amiom::create_device_tensor(Shape{0u, 5120u}, dt, dev);
            const amiom::Tensor out_alloc = amiom::ops::stream_expand(empty_embed);
            CHECK(out_alloc.shape() == Shape{0u, 4u, 5120u});
            CHECK(out_alloc.dtype() == DataType::F32);
            CHECK(out_alloc.byte_size() == 0u);

            amiom::Tensor out_pre = amiom::create_device_tensor(Shape{0u, 4u, 5120u}, DataType::F32, dev);
            CHECK_NOTHROW(amiom::ops::stream_expand(empty_embed, out_pre));
        }
    }

    TEST_CASE("non-zero-offset Tensor::view slices, scalar fallback views, and same-buffer aliasing") {
        amiom::Device dev(0);

        // 1. Row-sliced [R, 3 * 5120] view into a larger [R_cap, 3 * 5120] tap buffer (BF16 & F32).
        {
            constexpr std::size_t kDim = 5120u;
            constexpr std::size_t kOutCols = 3u * kDim;
            constexpr std::size_t kRowCap = 10u;
            constexpr std::size_t kStartRow = 2u;
            constexpr std::size_t kActiveRows = 5u;

            // Source streams also taken from a non-zero row offset in a larger backing buffer.
            const auto streams_backing_host = make_f32_pattern(kRowCap * 4u * kDim, 4000u);
            const amiom::Tensor streams_backing =
                amiom::Tensor::from_vector<float>(streams_backing_host, Shape{kRowCap, 4u, kDim}, DataType::F32, dev);
            const amiom::Tensor streams_view = streams_backing.view(
                kStartRow * 4u * kDim * sizeof(float), Shape{kActiveRows, 4u, kDim}, DataType::F32);

            const std::vector<float> active_streams_host(
                streams_backing_host.begin() + static_cast<std::ptrdiff_t>(kStartRow * 4u * kDim),
                streams_backing_host.begin() + static_cast<std::ptrdiff_t>((kStartRow + kActiveRows) * 4u * kDim));
            const auto ref_f64 = host_stream_mean_ref_f64(active_streams_host, kActiveRows, kDim);
            const auto ref_bf16_f64 = round_ref_to_bf16_f64(ref_f64);

            // BF16 row-sliced view, writing L38 tap at col offset 5120.
            {
                const amiom::BFloat16 sentinel{0xdeadu};
                const std::vector<amiom::BFloat16> backing_init(kRowCap * kOutCols, sentinel);
                amiom::Tensor tap_backing = amiom::Tensor::from_vector<amiom::BFloat16>(
                    backing_init, Shape{kRowCap, kOutCols}, DataType::BF16, dev);
                amiom::Tensor tap_view = tap_backing.view(
                    kStartRow * kOutCols * sizeof(amiom::BFloat16), Shape{kActiveRows, kOutCols}, DataType::BF16);

                amiom::ops::stream_mean(streams_view, tap_view, kDim);
                const auto got_backing = tap_backing.to_vector<amiom::BFloat16>();

                std::vector<double> got_slice_f64;
                got_slice_f64.reserve(kActiveRows * kDim);
                for (std::size_t r = 0; r < kRowCap; ++r) {
                    for (std::size_t c = 0; c < kOutCols; ++c) {
                        const bool in_target =
                            (r >= kStartRow && r < kStartRow + kActiveRows) && (c >= kDim && c < 2u * kDim);
                        const amiom::BFloat16 val = got_backing[r * kOutCols + c];
                        if (in_target) {
                            got_slice_f64.push_back(static_cast<double>(val.to_float()));
                        } else {
                            REQUIRE(val.bits == sentinel.bits);
                        }
                    }
                }
                CHECK(compute_rel_l2(got_slice_f64, ref_bf16_f64) <= 1e-3);
            }

            // F32 row-sliced view, writing L39 tap at col offset 10240.
            {
                const float sentinel = std::bit_cast<float>(0xc0ffee42u);
                const std::uint32_t sentinel_bits = std::bit_cast<std::uint32_t>(sentinel);
                const std::vector<float> backing_init(kRowCap * kOutCols, sentinel);
                amiom::Tensor tap_backing =
                    amiom::Tensor::from_vector<float>(backing_init, Shape{kRowCap, kOutCols}, DataType::F32, dev);
                amiom::Tensor tap_view =
                    tap_backing.view(kStartRow * kOutCols * sizeof(float), Shape{kActiveRows, kOutCols}, DataType::F32);

                amiom::ops::stream_mean(streams_view, tap_view, 2u * kDim);
                const auto got_backing = tap_backing.to_vector<float>();

                std::vector<double> got_slice_f64;
                got_slice_f64.reserve(kActiveRows * kDim);
                for (std::size_t r = 0; r < kRowCap; ++r) {
                    for (std::size_t c = 0; c < kOutCols; ++c) {
                        const bool in_target = (r >= kStartRow && r < kStartRow + kActiveRows) && (c >= 2u * kDim);
                        const float val = got_backing[r * kOutCols + c];
                        if (in_target) {
                            got_slice_f64.push_back(static_cast<double>(val));
                        } else {
                            REQUIRE(std::bit_cast<std::uint32_t>(val) == sentinel_bits);
                        }
                    }
                }
                CHECK(compute_rel_l2(got_slice_f64, ref_f64) <= 1e-5);
            }
        }

        // 2. Non-16B-aligned scalar-fallback views (2 B / 4 B offsets) with untouched canary guards.
        {
            constexpr std::size_t kRows = 3u;
            constexpr std::size_t kDim = 64u;  // Divisible by 8, so scalar path is triggered purely by pointer offset.
            constexpr std::size_t kGuardF32 = 5u;   // +20 B -> 4 B aligned, not 16 B aligned
            constexpr std::size_t kGuardBf16 = 3u;  // +6 B -> 2 B aligned, not 16 B aligned

            // stream_mean BF16 with +20 B streams offset and +6 B out offset.
            {
                const std::size_t s_elems = kRows * 4u * kDim;
                const std::size_t o_elems = kRows * kDim;
                const auto s_host = make_f32_pattern(s_elems, 4100u);
                const auto ref_bf16 = round_ref_to_bf16_f64(host_stream_mean_ref_f64(s_host, kRows, kDim));

                std::vector<float> s_backing_host(kGuardF32 + s_elems + kGuardF32, -99.25f);
                for (std::size_t i = 0; i < s_elems; ++i) {
                    s_backing_host[kGuardF32 + i] = s_host[i];
                }
                const amiom::BFloat16 canary{0xa55au};
                const std::vector<amiom::BFloat16> o_backing_init(kGuardBf16 + o_elems + kGuardBf16, canary);

                const amiom::Tensor s_backing =
                    amiom::Tensor::from_vector<float>(s_backing_host, Shape{s_backing_host.size()}, DataType::F32, dev);
                amiom::Tensor o_backing = amiom::Tensor::from_vector<amiom::BFloat16>(
                    o_backing_init, Shape{o_backing_init.size()}, DataType::BF16, dev);

                const amiom::Tensor s_view =
                    s_backing.view(kGuardF32 * sizeof(float), Shape{kRows, 4u, kDim}, DataType::F32);
                amiom::Tensor o_view =
                    o_backing.view(kGuardBf16 * sizeof(amiom::BFloat16), Shape{kRows, kDim}, DataType::BF16);

                amiom::ops::stream_mean(s_view, o_view);
                const auto got = o_backing.to_vector<amiom::BFloat16>();
                for (std::size_t i = 0; i < kGuardBf16; ++i) {
                    CHECK(got[i].bits == canary.bits);
                    CHECK(got[kGuardBf16 + o_elems + i].bits == canary.bits);
                }
                const std::span<const amiom::BFloat16> slice(got.data() + kGuardBf16, o_elems);
                CHECK(compute_rel_l2(bf16_to_f64(slice), ref_bf16) <= 1e-3);
            }

            // stream_expand BF16 with +6 B embed offset and +20 B out offset.
            {
                const std::size_t e_elems = kRows * kDim;
                const std::size_t o_elems = kRows * 4u * kDim;
                const auto e_host = make_bf16_pattern(e_elems, 4200u);

                std::vector<amiom::BFloat16> e_backing_host(
                    kGuardBf16 + e_elems + kGuardBf16, amiom::BFloat16{0x5aa5u});
                for (std::size_t i = 0; i < e_elems; ++i) {
                    e_backing_host[kGuardBf16 + i] = e_host[i];
                }
                const float canary = std::bit_cast<float>(0xcafe1234u);
                const std::uint32_t canary_bits = std::bit_cast<std::uint32_t>(canary);
                const std::vector<float> o_backing_init(kGuardF32 + o_elems + kGuardF32, canary);

                const amiom::Tensor e_backing = amiom::Tensor::from_vector<amiom::BFloat16>(
                    e_backing_host, Shape{e_backing_host.size()}, DataType::BF16, dev);
                amiom::Tensor o_backing =
                    amiom::Tensor::from_vector<float>(o_backing_init, Shape{o_backing_init.size()}, DataType::F32, dev);

                const amiom::Tensor e_view =
                    e_backing.view(kGuardBf16 * sizeof(amiom::BFloat16), Shape{kRows, kDim}, DataType::BF16);
                amiom::Tensor o_view = o_backing.view(kGuardF32 * sizeof(float), Shape{kRows, 4u, kDim}, DataType::F32);

                amiom::ops::stream_expand(e_view, o_view);
                const auto got = o_backing.to_vector<float>();
                for (std::size_t i = 0; i < kGuardF32; ++i) {
                    CHECK(std::bit_cast<std::uint32_t>(got[i]) == canary_bits);
                    CHECK(std::bit_cast<std::uint32_t>(got[kGuardF32 + o_elems + i]) == canary_bits);
                }
                for (std::size_t r = 0; r < kRows; ++r) {
                    for (std::size_t d = 0; d < kDim; ++d) {
                        const std::uint32_t exp_bits = std::bit_cast<std::uint32_t>(e_host[r * kDim + d].to_float());
                        for (std::size_t s = 0; s < 4u; ++s) {
                            const std::size_t idx = kGuardF32 + (r * 4u + s) * kDim + d;
                            REQUIRE(std::bit_cast<std::uint32_t>(got[idx]) == exp_bits);
                        }
                    }
                }
            }
        }

        // 3. Disjoint views inside one DeviceBuffer succeed while overlapping views throw std::invalid_argument.
        {
            constexpr std::size_t kRows = 2u;
            constexpr std::size_t kDim = 32u;
            constexpr std::size_t kStreamsElems = kRows * 4u * kDim;  // 256 F32 = 1024 B
            constexpr std::size_t kGapElems = 16u;                    // 64 B canary gap
            constexpr std::size_t kOutElems = kRows * kDim;           // 64 F32 = 256 B
            constexpr std::size_t kTotalElems = kStreamsElems + kGapElems + kOutElems;

            const float gap_canary = std::bit_cast<float>(0xdeadc0deu);
            const std::uint32_t gap_canary_bits = std::bit_cast<std::uint32_t>(gap_canary);
            std::vector<float> arena_host(kTotalElems, gap_canary);
            const auto streams_host = make_f32_pattern(kStreamsElems, 4300u);
            for (std::size_t i = 0; i < kStreamsElems; ++i) {
                arena_host[i] = streams_host[i];
            }

            amiom::Tensor arena = amiom::Tensor::from_vector<float>(arena_host, Shape{kTotalElems}, DataType::F32, dev);
            const amiom::Tensor streams_view = arena.view(0u, Shape{kRows, 4u, kDim}, DataType::F32);
            amiom::Tensor out_disjoint =
                arena.view((kStreamsElems + kGapElems) * sizeof(float), Shape{kRows, kDim}, DataType::F32);

            amiom::ops::stream_mean(streams_view, out_disjoint);
            const auto arena_after = arena.to_vector<float>();
            for (std::size_t i = 0; i < kGapElems; ++i) {
                CHECK(std::bit_cast<std::uint32_t>(arena_after[kStreamsElems + i]) == gap_canary_bits);
            }
            const std::span<const float> got_out(arena_after.data() + kStreamsElems + kGapElems, kOutElems);
            CHECK(compute_rel_l2(f32_to_f64(got_out), host_stream_mean_ref_f64(streams_host, kRows, kDim)) <= 1e-5);

            // Disjoint stream_expand back into streams_view from out_disjoint succeeds.
            amiom::Tensor streams_mut = arena.view(0u, Shape{kRows, 4u, kDim}, DataType::F32);
            amiom::ops::stream_expand(out_disjoint, streams_mut);
            const auto expanded = streams_mut.to_vector<float>();
            for (std::size_t r = 0; r < kRows; ++r) {
                for (std::size_t d = 0; d < kDim; ++d) {
                    const std::uint32_t exp_bits = std::bit_cast<std::uint32_t>(got_out[r * kDim + d]);
                    for (std::size_t s = 0; s < 4u; ++s) {
                        REQUIRE(std::bit_cast<std::uint32_t>(expanded[(r * 4u + s) * kDim + d]) == exp_bits);
                    }
                }
            }

            // Overlapping views throw for both stream_mean and stream_expand.
            amiom::Tensor overlap_mean_out = arena.view(64u, Shape{kRows, kDim}, DataType::F32);
            CHECK_THROWS_AS(amiom::ops::stream_mean(streams_view, overlap_mean_out), std::invalid_argument);
            CHECK_THROWS_AS(
                amiom::ops::stream_mean(streams_view, overlap_mean_out, std::size_t{0u}), std::invalid_argument);

            const amiom::Tensor embed_view = arena.view(64u, Shape{kRows, kDim}, DataType::F32);
            CHECK_THROWS_AS(amiom::ops::stream_expand(embed_view, streams_mut), std::invalid_argument);
        }
    }

    TEST_CASE("zero-alloc Graph capture and repeated replay preserve poisoned pad rows for both ops") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);

        constexpr std::size_t kDim = 5120u;
        constexpr std::size_t kOutCols = 3u * kDim;
        constexpr std::size_t kRowCap = 8u;

        // Test both decode (R=1, DecodeNT=true) and prefill (R=4, DecodeNT=false) under Graph capture/replay.
        for (std::size_t active_rows : {std::size_t{1u}, std::size_t{4u}}) {
            CAPTURE(active_rows);

            // Preallocate larger backing buffers with poisoned pad rows [active_rows, kRowCap).
            const float poison_f32 = std::bit_cast<float>(0x7fbabebeu);  // distinct quiet NaN poison
            const std::uint32_t poison_f32_bits = std::bit_cast<std::uint32_t>(poison_f32);
            const amiom::BFloat16 poison_bf16{0xbeefu};

            amiom::Tensor embed_buf = amiom::create_device_tensor(Shape{active_rows, kDim}, DataType::BF16, dev);
            amiom::Tensor streams_backing = amiom::Tensor::from_vector<float>(
                std::vector<float>(kRowCap * 4u * kDim, poison_f32),
                Shape{kRowCap, 4u, kDim},
                DataType::F32,
                dev,
                &stream);
            amiom::Tensor mean_contig_backing = amiom::Tensor::from_vector<float>(
                std::vector<float>(kRowCap * kDim, poison_f32), Shape{kRowCap, kDim}, DataType::F32, dev, &stream);
            amiom::Tensor tap_backing = amiom::Tensor::from_vector<amiom::BFloat16>(
                std::vector<amiom::BFloat16>(kRowCap * kOutCols, poison_bf16),
                Shape{kRowCap, kOutCols},
                DataType::BF16,
                dev,
                &stream);
            amiom::Tensor tap_src_streams =
                amiom::create_device_tensor(Shape{active_rows, 4u, kDim}, DataType::F32, dev);

            // Row-sliced views covering only [0, active_rows); pad rows [active_rows, kRowCap) stay poisoned.
            amiom::Tensor streams_view = streams_backing.view(0u, Shape{active_rows, 4u, kDim}, DataType::F32);
            amiom::Tensor mean_contig_view = mean_contig_backing.view(0u, Shape{active_rows, kDim}, DataType::F32);
            amiom::Tensor tap_view = tap_backing.view(0u, Shape{active_rows, kOutCols}, DataType::BF16);

            stream.synchronize();
            const std::size_t alloc_before = dev.allocated_bytes();

            // Capture stream_expand -> contiguous stream_mean (F32) + strided DSpark tap stream_mean (BF16).
            amiom::Graph graph(dev);
            graph.begin_capture(stream);
            amiom::ops::stream_expand(embed_buf, streams_view, &stream);
            amiom::ops::stream_mean(streams_view, mean_contig_view, &stream);
            amiom::ops::stream_mean(tap_src_streams, tap_view, kDim, &stream);
            graph.end_capture(stream);
            CHECK(dev.allocated_bytes() == alloc_before);

            // Replay 3 times with mutated inputs in place.
            for (std::uint32_t round = 0u; round < 3u; ++round) {
                CAPTURE(round);
                const auto embed_host = make_bf16_pattern(
                    active_rows * kDim, 5000u + static_cast<std::uint32_t>(active_rows * 10u) + round);
                const auto tap_streams_host = make_f32_pattern(
                    active_rows * 4u * kDim, 6000u + static_cast<std::uint32_t>(active_rows * 10u) + round);

                amiom::copy_to_device(stream, std::as_bytes(std::span<const amiom::BFloat16>{embed_host}), embed_buf);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{tap_streams_host}), tap_src_streams);

                graph.replay(stream);
                stream.synchronize();
                CHECK(dev.allocated_bytes() == alloc_before);

                // 1. Check stream_expand active rows + untouched poisoned pad rows.
                const auto got_streams_all = streams_backing.to_vector<float>(&stream);
                for (std::size_t r = 0; r < active_rows; ++r) {
                    for (std::size_t d = 0; d < kDim; ++d) {
                        const std::uint32_t exp_bits =
                            std::bit_cast<std::uint32_t>(embed_host[r * kDim + d].to_float());
                        for (std::size_t s = 0; s < 4u; ++s) {
                            REQUIRE(std::bit_cast<std::uint32_t>(got_streams_all[(r * 4u + s) * kDim + d]) == exp_bits);
                        }
                    }
                }
                for (std::size_t i = active_rows * 4u * kDim; i < got_streams_all.size(); ++i) {
                    REQUIRE(std::bit_cast<std::uint32_t>(got_streams_all[i]) == poison_f32_bits);
                }

                // 2. Check contiguous stream_mean(stream_expand(embed)) == float(embed) + untouched pad rows.
                const auto got_mean_all = mean_contig_backing.to_vector<float>(&stream);
                std::vector<double> embed_ref_f64(active_rows * kDim);
                for (std::size_t i = 0; i < active_rows * kDim; ++i) {
                    embed_ref_f64[i] = static_cast<double>(embed_host[i].to_float());
                }
                CHECK(
                    compute_rel_l2(
                        f32_to_f64(std::span<const float>(got_mean_all.data(), active_rows * kDim)), embed_ref_f64) <=
                    1e-5);
                for (std::size_t i = active_rows * kDim; i < got_mean_all.size(); ++i) {
                    REQUIRE(std::bit_cast<std::uint32_t>(got_mean_all[i]) == poison_f32_bits);
                }

                // 3. Check strided DSpark tap stream_mean active slice + untouched non-target cols & pad rows.
                const auto got_tap_all = tap_backing.to_vector<amiom::BFloat16>(&stream);
                const auto tap_ref_bf16 =
                    round_ref_to_bf16_f64(host_stream_mean_ref_f64(tap_streams_host, active_rows, kDim));
                std::vector<double> got_tap_slice_f64;
                got_tap_slice_f64.reserve(active_rows * kDim);
                for (std::size_t r = 0; r < kRowCap; ++r) {
                    for (std::size_t c = 0; c < kOutCols; ++c) {
                        const bool in_target = (r < active_rows) && (c >= kDim && c < 2u * kDim);
                        const amiom::BFloat16 val = got_tap_all[r * kOutCols + c];
                        if (in_target) {
                            got_tap_slice_f64.push_back(static_cast<double>(val.to_float()));
                        } else {
                            REQUIRE(val.bits == poison_bf16.bits);
                        }
                    }
                }
                CHECK(compute_rel_l2(got_tap_slice_f64, tap_ref_bf16) <= 1e-3);
            }
        }
    }
}
