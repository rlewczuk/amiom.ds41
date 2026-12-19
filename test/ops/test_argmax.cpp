// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/graph.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/argmax.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/argmax/argmax_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::detail::ArgmaxDims;
using amiom::ops::detail::ArgmaxLaunchConfig;
using amiom::ops::detail::ArgmaxTensorMeta;
using amiom::ops::detail::compute_argmax_launch_config;
using amiom::ops::detail::kArgmaxBlockSize;
using amiom::ops::detail::kMaxArgmaxGridX;
using amiom::ops::detail::validate_argmax_inputs;

ArgmaxTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer = nullptr,
    std::size_t byte_offset = 0u,
    std::size_t byte_size = 0u,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    return ArgmaxTensorMeta{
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
    TEST_CASE("compute_argmax_launch_config sets grid, block, and decode-only NT gating") {
        CHECK(compute_argmax_launch_config(0u) == ArgmaxLaunchConfig{0u, 0u, false});
        CHECK(compute_argmax_launch_config(1u) == ArgmaxLaunchConfig{1u, kArgmaxBlockSize, true});
        CHECK(compute_argmax_launch_config(2u) == ArgmaxLaunchConfig{2u, kArgmaxBlockSize, false});
        CHECK(compute_argmax_launch_config(8u) == ArgmaxLaunchConfig{8u, kArgmaxBlockSize, false});
        CHECK(compute_argmax_launch_config(16u) == ArgmaxLaunchConfig{16u, kArgmaxBlockSize, false});
        CHECK(
            compute_argmax_launch_config(kMaxArgmaxGridX) ==
            ArgmaxLaunchConfig{kMaxArgmaxGridX, kArgmaxBlockSize, false});
        CHECK(
            compute_argmax_launch_config(static_cast<std::size_t>(kMaxArgmaxGridX) + 1u) ==
            ArgmaxLaunchConfig{kMaxArgmaxGridX, kArgmaxBlockSize, false});
        CHECK(
            compute_argmax_launch_config(std::numeric_limits<std::size_t>::max()) ==
            ArgmaxLaunchConfig{kMaxArgmaxGridX, kArgmaxBlockSize, false});
    }

    TEST_CASE("validate_argmax_inputs accepts valid 2D, 3D, zero-row, and disjoint-view inputs") {
        const int dev0 = 0;
        const int buf0 = 0;
        const int buf1 = 1;

        for (DataType dt : {DataType::F32, DataType::BF16}) {
            const Shape logits_2d{8u, 129280u};
            const Shape out_1d{8u};
            const std::size_t logits_bytes = amiom::byte_size(dt, logits_2d);
            const std::size_t out_bytes = amiom::byte_size(DataType::I32, out_1d);

            const auto logits_meta = make_meta(logits_2d, dt, &dev0, &buf0, 0u, logits_bytes);
            const auto out_meta = make_meta(out_1d, DataType::I32, &dev0, &buf1, 0u, out_bytes);

            CHECK(validate_argmax_inputs(logits_meta, nullptr, nullptr) == ArgmaxDims{8u, 129280u});
            CHECK(validate_argmax_inputs(logits_meta, nullptr, &dev0) == ArgmaxDims{8u, 129280u});
            CHECK(validate_argmax_inputs(logits_meta, &out_meta, &dev0) == ArgmaxDims{8u, 129280u});
        }

        // 3D [B, T, V] -> [B, T] with rows = B * T.
        {
            const Shape logits_3d{2u, 4u, 33u};
            const Shape out_2d{2u, 4u};
            const auto logits_meta =
                make_meta(logits_3d, DataType::BF16, &dev0, &buf0, 0u, amiom::byte_size(DataType::BF16, logits_3d));
            const auto out_meta =
                make_meta(out_2d, DataType::I32, &dev0, &buf1, 0u, amiom::byte_size(DataType::I32, out_2d));
            CHECK(validate_argmax_inputs(logits_meta, &out_meta, &dev0) == ArgmaxDims{8u, 33u});
        }

        // Edge vocab widths: V = 1 and V = INT32_MAX.
        {
            const Shape logits_min{1u, 1u};
            const Shape out_min{1u};
            const auto l_min = make_meta(logits_min, DataType::F32, &dev0, &buf0, 0u, 4u);
            const auto o_min = make_meta(out_min, DataType::I32, &dev0, &buf1, 0u, 4u);
            CHECK(validate_argmax_inputs(l_min, &o_min, &dev0) == ArgmaxDims{1u, 1u});

            const std::size_t max_v = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
            const Shape logits_max{1u, max_v};
            const auto l_max = make_meta(logits_max, DataType::BF16, &dev0, &buf0, 0u, max_v * 2u);
            CHECK(validate_argmax_inputs(l_max, nullptr, &dev0) == ArgmaxDims{1u, max_v});
        }

        // Zero-row tensors with valid V succeed as no-ops.
        {
            const Shape logits_zero_2d{0u, 129280u};
            const Shape out_zero_1d{0u};
            const auto l0 = make_meta(logits_zero_2d, DataType::F32, &dev0, &buf0, 0u, 0u);
            const auto o0 = make_meta(out_zero_1d, DataType::I32, &dev0, &buf0, 0u, 0u);
            CHECK(validate_argmax_inputs(l0, &o0, &dev0) == ArgmaxDims{0u, 129280u});

            const Shape logits_zero_3d{2u, 0u, 17u};
            const Shape out_zero_2d{2u, 0u};
            const auto l3 = make_meta(logits_zero_3d, DataType::BF16, &dev0, &buf0, 0u, 0u);
            const auto o3 = make_meta(out_zero_2d, DataType::I32, &dev0, &buf1, 0u, 0u);
            CHECK(validate_argmax_inputs(l3, &o3, &dev0) == ArgmaxDims{0u, 17u});
        }

        // Disjoint same-buffer views (including exact adjacent boundaries) are accepted.
        {
            const Shape logits_shape{4u, 16u};
            const Shape out_shape{4u};
            const std::size_t logits_bytes = amiom::byte_size(DataType::F32, logits_shape);
            const std::size_t out_bytes = amiom::byte_size(DataType::I32, out_shape);

            const auto logits_first = make_meta(logits_shape, DataType::F32, &dev0, &buf0, 0u, logits_bytes);
            const auto out_after = make_meta(out_shape, DataType::I32, &dev0, &buf0, logits_bytes, out_bytes);
            CHECK(validate_argmax_inputs(logits_first, &out_after, &dev0) == ArgmaxDims{4u, 16u});

            const auto out_first = make_meta(out_shape, DataType::I32, &dev0, &buf0, 0u, out_bytes);
            const auto logits_after = make_meta(logits_shape, DataType::F32, &dev0, &buf0, out_bytes, logits_bytes);
            CHECK(validate_argmax_inputs(logits_after, &out_first, &dev0) == ArgmaxDims{4u, 16u});
        }
    }

    TEST_CASE("validate_argmax_inputs rejects invalid ranks, vocab sizes, dtypes, layouts, devices, and aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf0 = 0;
        const int buf1 = 1;

        const Shape valid_logits{4u, 16u};
        const Shape valid_out{4u};
        const auto ok_logits = make_meta(valid_logits, DataType::F32, &dev0, &buf0, 0u, 256u);
        const auto ok_out = make_meta(valid_out, DataType::I32, &dev0, &buf1, 0u, 16u);

        // Invalid ranks (< 2).
        {
            const Shape rank0{};
            const Shape rank1{16u};
            CHECK_THROWS_AS(
                (void)validate_argmax_inputs(make_meta(rank0, DataType::F32, &dev0, &buf0, 0u, 0u), nullptr, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_argmax_inputs(make_meta(rank1, DataType::F32, &dev0, &buf0, 0u, 64u), nullptr, nullptr),
                std::invalid_argument);
        }

        // V == 0 and V > INT32_MAX (including when R == 0).
        {
            const Shape v_zero{4u, 0u};
            const Shape r0_v_zero{0u, 0u};
            const std::size_t v_overflow = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) + 1u;
            const Shape v_too_big{1u, v_overflow};
            const Shape r0_v_too_big{0u, v_overflow};

            CHECK_THROWS_AS(
                (void)validate_argmax_inputs(make_meta(v_zero, DataType::F32, &dev0, &buf0, 0u, 0u), nullptr, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_argmax_inputs(
                    make_meta(r0_v_zero, DataType::F32, &dev0, &buf0, 0u, 0u), nullptr, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_argmax_inputs(
                    make_meta(v_too_big, DataType::F32, &dev0, &buf0, 0u, 0u), nullptr, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_argmax_inputs(
                    make_meta(r0_v_too_big, DataType::BF16, &dev0, &buf0, 0u, 0u), nullptr, nullptr),
                std::invalid_argument);
        }

        // Unsupported logits and out dtypes.
        for (DataType bad_dt :
             {DataType::F16, DataType::F8_E4M3, DataType::I32, DataType::U32, DataType::I8, DataType::Q4_0}) {
            const auto bad_logits = make_meta(valid_logits, bad_dt, &dev0, &buf0, 0u, 256u);
            CHECK_THROWS_AS((void)validate_argmax_inputs(bad_logits, nullptr, nullptr), std::invalid_argument);
        }
        for (DataType bad_out_dt : {DataType::F32, DataType::BF16, DataType::F16, DataType::U32, DataType::I16}) {
            const auto bad_out = make_meta(valid_out, bad_out_dt, &dev0, &buf1, 0u, 16u);
            CHECK_THROWS_AS((void)validate_argmax_inputs(ok_logits, &bad_out, nullptr), std::invalid_argument);
        }

        // OpaquePacked layout rejected on logits and out.
        {
            const auto packed_logits =
                make_meta(valid_logits, DataType::F32, &dev0, &buf0, 0u, 256u, StorageLayout::OpaquePacked);
            const auto packed_out =
                make_meta(valid_out, DataType::I32, &dev0, &buf1, 0u, 16u, StorageLayout::OpaquePacked);
            CHECK_THROWS_AS((void)validate_argmax_inputs(packed_logits, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_argmax_inputs(ok_logits, &packed_out, nullptr), std::invalid_argument);
        }

        // Empty / uninitialized buffers rejected.
        {
            const auto empty_logits =
                make_meta(valid_logits, DataType::F32, &dev0, nullptr, 0u, 0u, StorageLayout::RowMajor, false);
            const auto empty_out =
                make_meta(valid_out, DataType::I32, &dev0, nullptr, 0u, 0u, StorageLayout::RowMajor, false);
            ArgmaxTensorMeta null_shape = ok_logits;
            null_shape.shape = nullptr;
            ArgmaxTensorMeta null_device = ok_logits;
            null_device.device = nullptr;

            CHECK_THROWS_AS((void)validate_argmax_inputs(empty_logits, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_argmax_inputs(ok_logits, &empty_out, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_argmax_inputs(null_shape, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_argmax_inputs(null_device, nullptr, nullptr), std::invalid_argument);
        }

        // Device and stream mismatches rejected.
        {
            const auto out_dev1 = make_meta(valid_out, DataType::I32, &dev1, &buf1, 0u, 16u);
            CHECK_THROWS_AS((void)validate_argmax_inputs(ok_logits, &out_dev1, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_argmax_inputs(ok_logits, nullptr, &dev1), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_argmax_inputs(ok_logits, &ok_out, &dev1), std::invalid_argument);
        }

        // Output shape mismatches rejected.
        {
            const Shape bad_out_len{5u};
            const Shape bad_out_rank{4u, 1u};
            const auto out_len = make_meta(bad_out_len, DataType::I32, &dev0, &buf1, 0u, 20u);
            const auto out_rank = make_meta(bad_out_rank, DataType::I32, &dev0, &buf1, 0u, 16u);
            CHECK_THROWS_AS((void)validate_argmax_inputs(ok_logits, &out_len, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_argmax_inputs(ok_logits, &out_rank, nullptr), std::invalid_argument);

            const Shape logits_3d{2u, 3u, 8u};
            const Shape flat_out{6u};
            const auto l3 =
                make_meta(logits_3d, DataType::F32, &dev0, &buf0, 0u, amiom::byte_size(DataType::F32, logits_3d));
            const auto o_flat = make_meta(flat_out, DataType::I32, &dev0, &buf1, 0u, 24u);
            CHECK_THROWS_AS((void)validate_argmax_inputs(l3, &o_flat, nullptr), std::invalid_argument);
        }

        // Byte-range aliasing rejected (same buffer with overlapping byte intervals).
        {
            const auto logits_mid = make_meta(valid_logits, DataType::F32, &dev0, &buf0, 64u, 256u);
            const auto out_same_start = make_meta(valid_out, DataType::I32, &dev0, &buf0, 64u, 16u);
            const auto out_inside = make_meta(valid_out, DataType::I32, &dev0, &buf0, 128u, 16u);
            const auto out_overlap_left = make_meta(valid_out, DataType::I32, &dev0, &buf0, 60u, 16u);
            const auto out_overlap_right = make_meta(valid_out, DataType::I32, &dev0, &buf0, 316u, 16u);

            CHECK_THROWS_AS((void)validate_argmax_inputs(logits_mid, &out_same_start, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_argmax_inputs(logits_mid, &out_inside, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_argmax_inputs(logits_mid, &out_overlap_left, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_argmax_inputs(logits_mid, &out_overlap_right, nullptr), std::invalid_argument);
        }
    }
}  // TEST_SUITE("host")

namespace {

// Independent fp64 host reference (uses std::isnan + double + strict > for lowest-ID tie-breaking).
std::vector<std::int32_t> ref_argmax_fp64(std::span<const double> values, std::size_t rows, std::size_t vocab_size) {
    std::vector<std::int32_t> expected(rows, 0);
    for (std::size_t r = 0u; r < rows; ++r) {
        bool has_non_nan = false;
        double best_val = 0.0;
        std::int32_t best_idx = 0;
        const std::size_t row_off = r * vocab_size;
        for (std::size_t j = 0u; j < vocab_size; ++j) {
            const double v = values[row_off + j];
            if (std::isnan(v)) {
                continue;
            }
            if (!has_non_nan || v > best_val) {
                has_non_nan = true;
                best_val = v;
                best_idx = static_cast<std::int32_t>(j);
            }
        }
        expected[r] = best_idx;
    }
    return expected;
}

std::vector<std::int32_t> ref_argmax_f32(std::span<const float> values, std::size_t rows, std::size_t vocab_size) {
    std::vector<double> wide(values.size());
    for (std::size_t i = 0u; i < values.size(); ++i) {
        wide[i] = static_cast<double>(values[i]);
    }
    return ref_argmax_fp64(wide, rows, vocab_size);
}

std::vector<std::int32_t> ref_argmax_bf16(
    std::span<const amiom::BFloat16> values, std::size_t rows, std::size_t vocab_size) {
    std::vector<double> wide(values.size());
    for (std::size_t i = 0u; i < values.size(); ++i) {
        wide[i] = static_cast<double>(values[i].to_float());
    }
    return ref_argmax_fp64(wide, rows, vocab_size);
}

std::vector<amiom::BFloat16> to_bf16_vec(std::span<const float> src) {
    std::vector<amiom::BFloat16> dst(src.size());
    for (std::size_t i = 0u; i < src.size(); ++i) {
        dst[i] = amiom::BFloat16::from_float_rne(src[i]);
    }
    return dst;
}

void check_argmax_f32(
    amiom::Device& dev,
    const Shape& logits_shape,
    std::span<const float> host_logits,
    amiom::Stream* stream = nullptr) {
    const std::size_t rank = logits_shape.rank();
    const std::size_t vocab_size = logits_shape[rank - 1u];
    const Shape out_shape(logits_shape.dims().subspan(0u, rank - 1u));
    const std::size_t rows = out_shape.numel();
    const auto expected = ref_argmax_f32(host_logits, rows, vocab_size);

    const amiom::Tensor d_logits = amiom::Tensor::from_vector(host_logits, logits_shape, DataType::F32, dev, stream);

    const amiom::Tensor d_alloc = amiom::ops::argmax(d_logits, stream);
    CHECK(d_alloc.shape() == out_shape);
    CHECK(d_alloc.dtype() == DataType::I32);
    CHECK(d_alloc.to_vector<std::int32_t>(stream) == expected);

    std::vector<std::int32_t> poison(rows, -1234567);
    amiom::Tensor d_out =
        amiom::Tensor::from_vector(std::span<const std::int32_t>{poison}, out_shape, DataType::I32, dev, stream);
    amiom::ops::argmax(d_logits, d_out, stream);
    CHECK(d_out.to_vector<std::int32_t>(stream) == expected);
}

void check_argmax_bf16(
    amiom::Device& dev,
    const Shape& logits_shape,
    std::span<const amiom::BFloat16> host_logits,
    amiom::Stream* stream = nullptr) {
    const std::size_t rank = logits_shape.rank();
    const std::size_t vocab_size = logits_shape[rank - 1u];
    const Shape out_shape(logits_shape.dims().subspan(0u, rank - 1u));
    const std::size_t rows = out_shape.numel();
    const auto expected = ref_argmax_bf16(host_logits, rows, vocab_size);

    const amiom::Tensor d_logits = amiom::Tensor::from_vector(host_logits, logits_shape, DataType::BF16, dev, stream);

    const amiom::Tensor d_alloc = amiom::ops::argmax(d_logits, stream);
    CHECK(d_alloc.shape() == out_shape);
    CHECK(d_alloc.dtype() == DataType::I32);
    CHECK(d_alloc.to_vector<std::int32_t>(stream) == expected);

    std::vector<std::int32_t> poison(rows, -1234567);
    amiom::Tensor d_out =
        amiom::Tensor::from_vector(std::span<const std::int32_t>{poison}, out_shape, DataType::I32, dev, stream);
    amiom::ops::argmax(d_logits, d_out, stream);
    CHECK(d_out.to_vector<std::int32_t>(stream) == expected);
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("argmax matches fp64 reference on DS4.1 vocab V=129280 for F32 and BF16") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);
        constexpr std::size_t kVocab = 129280u;
        std::mt19937 rng(42u);
        std::uniform_real_distribution<float> dist(-12.0f, 12.0f);

        for (std::size_t rows : {std::size_t{1u}, std::size_t{8u}, std::size_t{16u}}) {
            std::vector<float> host(rows * kVocab);
            for (float& v : host) {
                v = dist(rng);
            }
            // Inject distinct edge maxima and cross-wave ties across rows.
            if (rows == 1u) {
                host[kVocab - 1u] = 25.5f;
            } else {
                host[0u * kVocab + 0u] = 30.0f;
                host[1u * kVocab + (kVocab - 1u)] = 30.0f;
                host[2u * kVocab + 511u] = 30.0f;
                host[2u * kVocab + 65536u] = 30.0f;
                host[3u * kVocab + 17u] = 30.0f;
                host[3u * kVocab + 129279u] = 30.0f;
            }

            // Exercise default stream on R=1 and explicit stream on R>1.
            amiom::Stream* opt_stream = (rows == 1u) ? nullptr : &stream;
            check_argmax_f32(dev, Shape{rows, kVocab}, host, opt_stream);

            const auto host_bf16 = to_bf16_vec(host);
            check_argmax_bf16(dev, Shape{rows, kVocab}, host_bf16, opt_stream);
        }
    }

    TEST_CASE("argmax matches fp64 reference across general widths, 3D shapes, and R==0") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);
        std::mt19937 rng(1337u);
        std::uniform_real_distribution<float> dist(-8.0f, 8.0f);

        const std::size_t widths[] = {1u, 3u, 7u, 31u, 32u, 33u, 257u, 4097u};
        for (const std::size_t vocab : widths) {
            for (const std::size_t rows : {std::size_t{1u}, std::size_t{5u}}) {
                std::vector<float> host(rows * vocab);
                for (float& v : host) {
                    v = dist(rng);
                }
                check_argmax_f32(dev, Shape{rows, vocab}, host, &stream);
                const auto host_bf16 = to_bf16_vec(host);
                check_argmax_bf16(dev, Shape{rows, vocab}, host_bf16, &stream);
            }
        }

        // 3D [B, T, V] -> [B, T].
        {
            const Shape shape_3d{2u, 3u, 513u};
            std::vector<float> host(shape_3d.numel());
            for (float& v : host) {
                v = dist(rng);
            }
            check_argmax_f32(dev, shape_3d, host, &stream);
            const auto host_bf16 = to_bf16_vec(host);
            check_argmax_bf16(dev, shape_3d, host_bf16, &stream);
        }

        // Verify BF16 u32x4 unpacking selects every single lane 0..7 accurately without byte/half swaps.
        {
            constexpr std::size_t kRows = 16u;
            constexpr std::size_t kWidth = 32u;
            std::vector<amiom::BFloat16> host(kRows * kWidth, amiom::BFloat16::from_float_rne(-2.0f));
            for (std::size_t r = 0u; r < kRows; ++r) {
                host[r * kWidth + r] = amiom::BFloat16::from_float_rne(3.5f);
            }
            check_argmax_bf16(dev, Shape{kRows, kWidth}, host, &stream);
        }

        // R == 0 no-op for both overloads and both dtypes.
        for (DataType dt : {DataType::F32, DataType::BF16}) {
            const amiom::Tensor empty_2d = amiom::create_device_tensor(Shape{0u, 129280u}, dt, dev);
            const amiom::Tensor alloc_1d = amiom::ops::argmax(empty_2d, &stream);
            CHECK(alloc_1d.shape() == Shape{0u});
            CHECK(alloc_1d.dtype() == DataType::I32);

            amiom::Tensor pre_1d = amiom::create_device_tensor(Shape{0u}, DataType::I32, dev);
            CHECK_NOTHROW(amiom::ops::argmax(empty_2d, pre_1d, &stream));

            const amiom::Tensor empty_3d = amiom::create_device_tensor(Shape{2u, 0u, 33u}, dt, dev);
            const amiom::Tensor alloc_2d = amiom::ops::argmax(empty_3d, &stream);
            CHECK(alloc_2d.shape() == Shape{2u, 0u});
            CHECK(alloc_2d.dtype() == DataType::I32);
        }
    }

    TEST_CASE("argmax tie-breaking and special IEEE-754 values match fp64 reference") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);

        const float pos_inf = std::numeric_limits<float>::infinity();
        const float neg_inf = -std::numeric_limits<float>::infinity();
        const float qnan_pos = std::bit_cast<float>(0x7FC00001u);
        const float qnan_neg = std::bit_cast<float>(0xFFC00007u);
        const float neg_zero = -0.0f;
        const float pos_zero = +0.0f;
        const float flt_min_sub = std::bit_cast<float>(0x00000001u);

        constexpr std::size_t kWidth = 2055u;  // Spans 16 Wave32s + multiple u32x4 chunks + scalar tail.
        constexpr std::size_t kRows = 13u;
        std::vector<float> host(kRows * kWidth, -5.0f);

        auto row = [&](std::size_t r) -> std::span<float> {
            return std::span<float>{host.data() + r * kWidth, kWidth};
        };

        // Row 0: cross-wave equal maxima -> lowest ID (17).
        row(0)[17] = 4.0f;
        row(0)[33] = 4.0f;
        row(0)[512] = 4.0f;
        row(0)[1025] = 4.0f;
        row(0)[kWidth - 1u] = 4.0f;

        // Row 1: same-vector equal maxima -> lowest ID (4).
        row(1)[4] = 7.5f;
        row(1)[5] = 7.5f;
        row(1)[6] = 7.5f;
        row(1)[7] = 7.5f;

        // Row 2: -0.0 before +0.0 (all others negative) -> lowest ID (10).
        row(2)[10] = neg_zero;
        row(2)[500] = pos_zero;
        row(2)[1500] = neg_zero;

        // Row 3: +0.0 before -0.0 (all others negative) -> lowest ID (11).
        row(3)[11] = pos_zero;
        row(3)[500] = neg_zero;

        // Row 4: max at index 0.
        row(4)[0] = 9.0f;
        row(4)[kWidth - 1u] = 8.5f;

        // Row 5: max at index V - 1 (scalar tail).
        row(5)[0] = 8.5f;
        row(5)[kWidth - 1u] = 9.0f;

        // Row 6: all-negative values (including very negative and slightly negative).
        for (std::size_t j = 0u; j < kWidth; ++j) {
            row(6)[j] = -1000.0f - static_cast<float>(j);
        }
        row(6)[1333] = -0.25f;
        row(6)[1900] = -0.25f;  // Tie picks 1333.

        // Row 7: +inf beats finite, +inf tie picks lowest ID (259).
        row(7)[0] = std::numeric_limits<float>::max();
        row(7)[259] = pos_inf;
        row(7)[1800] = pos_inf;

        // Row 8: all -inf and NaN -> -inf strictly beats NaN; lowest -inf ID (700) wins.
        for (std::size_t j = 0u; j < kWidth; ++j) {
            row(8)[j] = (j % 2u == 0u) ? qnan_pos : qnan_neg;
        }
        row(8)[700] = neg_inf;
        row(8)[1400] = neg_inf;

        // Row 9: mixed NaN (including at index 0) + finite negative -> finite wins (1023).
        for (std::size_t j = 0u; j < kWidth; ++j) {
            row(9)[j] = qnan_pos;
        }
        row(9)[1023] = -123.5f;
        row(9)[2000] = -123.5f;

        // Row 10: all NaN (both signs) -> deterministically returns 0.
        for (std::size_t j = 0u; j < kWidth; ++j) {
            row(10)[j] = (j % 3u == 0u) ? qnan_neg : qnan_pos;
        }

        // Row 11: negative subnormal vs -0.0 -> -0.0 beats negative subnormal.
        for (std::size_t j = 0u; j < kWidth; ++j) {
            row(11)[j] = -flt_min_sub;
        }
        row(11)[777] = neg_zero;

        // Row 12: +subnormal beats +0.0.
        for (std::size_t j = 0u; j < kWidth; ++j) {
            row(12)[j] = pos_zero;
        }
        row(12)[888] = flt_min_sub;

        // Multi-row (non-NT) check in F32.
        check_argmax_f32(dev, Shape{kRows, kWidth}, host, &stream);

        // Single-row (NT) check for each corner case in F32 and BF16.
        const auto host_bf16 = to_bf16_vec(host);
        check_argmax_bf16(dev, Shape{kRows, kWidth}, host_bf16, &stream);

        for (std::size_t r : {std::size_t{0u}, std::size_t{2u}, std::size_t{6u}, std::size_t{8u}, std::size_t{10u}}) {
            check_argmax_f32(dev, Shape{1u, kWidth}, row(r), &stream);
            check_argmax_bf16(
                dev,
                Shape{1u, kWidth},
                std::span<const amiom::BFloat16>{host_bf16.data() + r * kWidth, kWidth},
                &stream);
        }
    }

    TEST_CASE("argmax supports aligned non-zero-offset Tensor::view() and rejects aliasing") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);
        constexpr std::int32_t kPoison = 0x5A5A1234;

        // Non-16 B aligned F32 view offsets (4, 8, 12 bytes) across R=1 (NT) and R=3 (non-NT),
        // exercising lead, u32x4 bulk, tail, and per-row varying alignment.
        for (const std::size_t lead_elems : {std::size_t{1u}, std::size_t{2u}, std::size_t{3u}}) {
            for (const std::size_t rows : {std::size_t{1u}, std::size_t{3u}}) {
                for (const std::size_t vocab : {std::size_t{2u}, std::size_t{35u}, std::size_t{2051u}}) {
                    constexpr std::size_t kGuardAfter = 8u;
                    const std::size_t total_elems = lead_elems + rows * vocab + kGuardAfter;
                    // Put giant +inf sentinels outside the view to catch any out-of-bounds read.
                    std::vector<float> backing(total_elems, std::numeric_limits<float>::infinity());
                    for (std::size_t r = 0u; r < rows; ++r) {
                        for (std::size_t j = 0u; j < vocab; ++j) {
                            backing[lead_elems + r * vocab + j] = -10.0f + 0.001f * static_cast<float>(j);
                        }
                        // Place maxima across lead (0), middle, and tail (vocab - 1) depending on row.
                        const std::size_t win = (r == 0u) ? 0u : ((r == 1u) ? (vocab - 1u) : (vocab / 2u));
                        backing[lead_elems + r * vocab + win] = 42.0f;
                    }

                    const amiom::Tensor full_logits = amiom::Tensor::from_vector(
                        std::span<const float>{backing}, Shape{total_elems}, DataType::F32, dev, &stream);
                    const amiom::Tensor logits_view =
                        full_logits.view(lead_elems * sizeof(float), Shape{rows, vocab}, DataType::F32);

                    const std::size_t out_lead = 3u;
                    const std::size_t out_total = out_lead + rows + 4u;
                    std::vector<std::int32_t> out_backing_host(out_total, kPoison);
                    amiom::Tensor out_backing = amiom::Tensor::from_vector(
                        std::span<const std::int32_t>{out_backing_host}, Shape{out_total}, DataType::I32, dev, &stream);
                    amiom::Tensor out_view =
                        out_backing.view(out_lead * sizeof(std::int32_t), Shape{rows}, DataType::I32);

                    const auto expected =
                        ref_argmax_f32(std::span<const float>{backing.data() + lead_elems, rows * vocab}, rows, vocab);

                    const amiom::Tensor alloc_res = amiom::ops::argmax(logits_view, &stream);
                    CHECK(alloc_res.to_vector<std::int32_t>(&stream) == expected);

                    amiom::ops::argmax(logits_view, out_view, &stream);
                    const auto actual_full = out_backing.to_vector<std::int32_t>(&stream);
                    for (std::size_t i = 0u; i < out_lead; ++i) {
                        CHECK(actual_full[i] == kPoison);
                    }
                    for (std::size_t r = 0u; r < rows; ++r) {
                        CHECK(actual_full[out_lead + r] == expected[r]);
                    }
                    for (std::size_t i = out_lead + rows; i < out_total; ++i) {
                        CHECK(actual_full[i] == kPoison);
                    }
                }
            }
        }

        // Non-16 B aligned BF16 view offsets (2, 6, 10, 14 bytes) across R=1 (NT) and R=3 (non-NT).
        for (const std::size_t lead_elems : {std::size_t{1u}, std::size_t{3u}, std::size_t{5u}, std::size_t{7u}}) {
            for (const std::size_t rows : {std::size_t{1u}, std::size_t{3u}}) {
                for (const std::size_t vocab : {std::size_t{3u}, std::size_t{37u}, std::size_t{2053u}}) {
                    constexpr std::size_t kGuardAfter = 16u;
                    const std::size_t total_elems = lead_elems + rows * vocab + kGuardAfter;
                    std::vector<amiom::BFloat16> backing(
                        total_elems, amiom::BFloat16::from_float_rne(std::numeric_limits<float>::infinity()));
                    for (std::size_t r = 0u; r < rows; ++r) {
                        for (std::size_t j = 0u; j < vocab; ++j) {
                            backing[lead_elems + r * vocab + j] =
                                amiom::BFloat16::from_float_rne(-8.0f + static_cast<float>(j % 17u) * 0.25f);
                        }
                        const std::size_t win = (r == 0u) ? (vocab - 1u) : ((r == 1u) ? 0u : (vocab / 2u));
                        backing[lead_elems + r * vocab + win] = amiom::BFloat16::from_float_rne(19.5f);
                    }

                    const amiom::Tensor full_logits = amiom::Tensor::from_vector(
                        std::span<const amiom::BFloat16>{backing}, Shape{total_elems}, DataType::BF16, dev, &stream);
                    const amiom::Tensor logits_view =
                        full_logits.view(lead_elems * sizeof(amiom::BFloat16), Shape{rows, vocab}, DataType::BF16);

                    const auto expected = ref_argmax_bf16(
                        std::span<const amiom::BFloat16>{backing.data() + lead_elems, rows * vocab}, rows, vocab);

                    const amiom::Tensor alloc_res = amiom::ops::argmax(logits_view, &stream);
                    CHECK(alloc_res.to_vector<std::int32_t>(&stream) == expected);

                    amiom::Tensor d_out = amiom::create_device_tensor(Shape{rows}, DataType::I32, dev);
                    amiom::ops::argmax(logits_view, d_out, &stream);
                    CHECK(d_out.to_vector<std::int32_t>(&stream) == expected);
                }
            }
        }

        // Disjoint same-DeviceBuffer views succeed; overlapping views throw std::invalid_argument.
        {
            constexpr std::size_t kRows = 4u;
            constexpr std::size_t kVocab = 64u;
            const std::size_t logits_bytes = kRows * kVocab * sizeof(float);
            const std::size_t out_bytes = kRows * sizeof(std::int32_t);
            const std::size_t arena_bytes = logits_bytes + out_bytes + 64u;

            amiom::Tensor arena = amiom::zeros(Shape{arena_bytes}, DataType::U8, dev, &stream);
            amiom::Tensor logits_view = arena.view(0u, Shape{kRows, kVocab}, DataType::F32);
            amiom::Tensor disjoint_out = arena.view(logits_bytes, Shape{kRows}, DataType::I32);
            amiom::Tensor overlap_out = arena.view(logits_bytes - 4u, Shape{kRows}, DataType::I32);

            std::vector<float> host(kRows * kVocab, -1.0f);
            host[0u * kVocab + 5u] = 2.0f;
            host[1u * kVocab + 19u] = 2.0f;
            host[2u * kVocab + 33u] = 2.0f;
            host[3u * kVocab + 63u] = 2.0f;
            amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{host}), logits_view);

            CHECK_NOTHROW(amiom::ops::argmax(logits_view, disjoint_out, &stream));
            CHECK(disjoint_out.to_vector<std::int32_t>(&stream) == std::vector<std::int32_t>{5, 19, 33, 63});

            CHECK_THROWS_AS(amiom::ops::argmax(logits_view, overlap_out, &stream), std::invalid_argument);
        }
    }

    TEST_CASE("argmax Graph capture and repeated replay is zero-alloc and preserves pad rows") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);
        constexpr std::int32_t kPoison = 0x4C4F4C4F;
        constexpr std::size_t kPadBefore = 2u;
        constexpr std::size_t kPadAfter = 4u;

        auto run_graph_test = [&](std::size_t rows, std::size_t vocab, DataType dt) {
            amiom::Tensor d_logits = amiom::create_device_tensor(Shape{rows, vocab}, dt, dev);

            const std::size_t out_total = kPadBefore + rows + kPadAfter;
            std::vector<std::int32_t> out_init(out_total, kPoison);
            amiom::Tensor out_backing = amiom::Tensor::from_vector(
                std::span<const std::int32_t>{out_init}, Shape{out_total}, DataType::I32, dev, &stream);
            amiom::Tensor d_out_view = out_backing.view(kPadBefore * sizeof(std::int32_t), Shape{rows}, DataType::I32);

            // Warm up runtime state outside capture, then assert zero allocations during capture & replay.
            const std::size_t alloc_before = dev.allocated_bytes();
            amiom::Graph graph(dev);
            graph.begin_capture(stream);
            amiom::ops::argmax(d_logits, d_out_view, &stream);
            graph.end_capture(stream);
            CHECK(dev.allocated_bytes() == alloc_before);

            const std::size_t replay_winners[3] = {0u, vocab / 2u + 7u, vocab - 1u};
            for (std::size_t rep = 0u; rep < 3u; ++rep) {
                std::vector<float> host_f32(rows * vocab, -3.0f);
                for (std::size_t r = 0u; r < rows; ++r) {
                    const std::size_t w0 = (replay_winners[rep] + r * 131u) % vocab;
                    const std::size_t w1 = (w0 + 512u < vocab) ? (w0 + 512u) : w0;
                    host_f32[r * vocab + w0] = 15.0f + static_cast<float>(rep);
                    host_f32[r * vocab + w1] = 15.0f + static_cast<float>(rep);  // Equal tie -> lower ID wins.
                    if (rep == 2u && r == rows - 1u) {
                        for (std::size_t j = 0u; j < vocab; ++j) {
                            host_f32[r * vocab + j] = std::numeric_limits<float>::quiet_NaN();
                        }
                    }
                }

                std::vector<std::int32_t> expected;
                if (dt == DataType::F32) {
                    expected = ref_argmax_f32(host_f32, rows, vocab);
                    amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{host_f32}), d_logits);
                } else {
                    const auto host_bf16 = to_bf16_vec(host_f32);
                    expected = ref_argmax_bf16(host_bf16, rows, vocab);
                    amiom::copy_to_device(stream, std::as_bytes(std::span<const amiom::BFloat16>{host_bf16}), d_logits);
                }

                graph.replay(stream);
                stream.synchronize();
                CHECK(dev.allocated_bytes() == alloc_before);

                const auto full_out = out_backing.to_vector<std::int32_t>(&stream);
                for (std::size_t i = 0u; i < kPadBefore; ++i) {
                    CHECK(full_out[i] == kPoison);
                }
                for (std::size_t r = 0u; r < rows; ++r) {
                    CHECK(full_out[kPadBefore + r] == expected[r]);
                }
                for (std::size_t i = kPadBefore + rows; i < out_total; ++i) {
                    CHECK(full_out[i] == kPoison);
                }
            }
        };

        // R = 1 (NT decode path, full DS4.1 vocab) and R = 8 (non-NT path) in F32 and BF16.
        run_graph_test(1u, 129280u, DataType::F32);
        run_graph_test(1u, 129280u, DataType::BF16);
        run_graph_test(8u, 2053u, DataType::F32);
        run_graph_test(8u, 2053u, DataType::BF16);
    }
}  // TEST_SUITE("device")
