// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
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
#include "amiom/ops/rmsnorm.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/rmsnorm/rmsnorm_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::kDefaultRmsNormEps;
using amiom::ops::detail::compute_rmsnorm_launch_config;
using amiom::ops::detail::kMaxRmsNormGridX;
using amiom::ops::detail::kRmsNormGeneralBlockSize;
using amiom::ops::detail::RmsNormDims;
using amiom::ops::detail::RmsNormKernelKind;
using amiom::ops::detail::RmsNormLaunchConfig;
using amiom::ops::detail::RmsNormTensorMeta;
using amiom::ops::detail::validate_rmsnorm_inputs;

RmsNormTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer,
    std::size_t byte_offset = 0u,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    const std::size_t bytes = (shape.rank() > 0u) ? amiom::byte_size(dtype, shape) : 0u;
    return RmsNormTensorMeta{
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

std::vector<float> make_deterministic_floats(std::size_t count, std::uint32_t seed) {
    std::vector<float> out(count);
    std::uint32_t state = seed;
    for (std::size_t i = 0u; i < count; ++i) {
        state = state * 1664525u + 1013904223u;
        const float u = static_cast<float>((state >> 8u) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
        out[i] = (u - 0.5f) * 4.0f;
    }
    return out;
}

std::vector<amiom::BFloat16> f32_to_bf16_vec(std::span<const float> src) {
    std::vector<amiom::BFloat16> dst(src.size());
    for (std::size_t i = 0u; i < src.size(); ++i) {
        dst[i] = amiom::BFloat16::from_float_rne(src[i]);
    }
    return dst;
}

std::vector<float> bf16_to_f32_vec(std::span<const amiom::BFloat16> src) {
    std::vector<float> dst(src.size());
    for (std::size_t i = 0u; i < src.size(); ++i) {
        dst[i] = src[i].to_float();
    }
    return dst;
}

// Independent fp64 host reference matching src/ttiom.ds41/python/src/ttiom/ref/model.py:109-115.
// For BF16 output, applies a single RNE cast from the fp64 product to BF16 (matching the op contract).
std::vector<double> rmsnorm_ref_f64(
    std::span<const float> x,
    std::span<const float> weight,
    std::size_t rows,
    std::size_t width,
    double eps,
    DataType out_dtype) {
    std::vector<double> out(rows * width, 0.0);
    for (std::size_t r = 0u; r < rows; ++r) {
        double ss = 0.0;
        const std::size_t base = r * width;
        for (std::size_t i = 0u; i < width; ++i) {
            const double v = static_cast<double>(x[base + i]);
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(width) + eps);
        for (std::size_t i = 0u; i < width; ++i) {
            const double y = static_cast<double>(weight[i]) * (static_cast<double>(x[base + i]) * inv);
            out[base + i] = (out_dtype == DataType::BF16)
                                ? static_cast<double>(amiom::BFloat16::from_float_rne(static_cast<float>(y)).to_float())
                                : y;
        }
    }
    return out;
}

double relative_l2_error(std::span<const float> actual, std::span<const double> expected) {
    REQUIRE(actual.size() == expected.size());
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0u; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i])) {
            FAIL("non-finite output at index " << i << ": " << actual[i]);
        }
        const double d = static_cast<double>(actual[i]) - expected[i];
        diff_sq += d * d;
        ref_sq += expected[i] * expected[i];
    }
    if (ref_sq == 0.0) {
        return std::sqrt(diff_sq);
    }
    return std::sqrt(diff_sq / ref_sq);
}

amiom::Tensor upload_tensor(
    std::span<const float> host_f32,
    const Shape& shape,
    DataType dtype,
    amiom::Device& dev,
    std::vector<float>& actual_in) {
    if (dtype == DataType::F32) {
        actual_in.assign(host_f32.begin(), host_f32.end());
        return amiom::Tensor::from_vector(std::span<const float>{actual_in}, shape, DataType::F32, dev);
    }
    const auto bf16 = f32_to_bf16_vec(host_f32);
    actual_in = bf16_to_f32_vec(bf16);
    return amiom::Tensor::from_vector(std::span<const amiom::BFloat16>{bf16}, shape, DataType::BF16, dev);
}

std::vector<float> download_as_f32(const amiom::Tensor& t) {
    if (t.dtype() == DataType::F32) {
        return t.to_vector<float>();
    }
    const auto bf16 = t.to_vector<amiom::BFloat16>();
    return bf16_to_f32_vec(bf16);
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("compute_rmsnorm_launch_config selects fast paths, alignment fallback, NT flag, and grid cap") {
        CHECK(compute_rmsnorm_launch_config(0u, 5120u) == RmsNormLaunchConfig{0u, 0u, RmsNormKernelKind::None, false});
        CHECK(compute_rmsnorm_launch_config(4u, 0u) == RmsNormLaunchConfig{0u, 0u, RmsNormKernelKind::None, false});

        // Fast paths when 16-byte aligned; NT enabled strictly for R == 1.
        CHECK(
            compute_rmsnorm_launch_config(1u, 128u, true) ==
            RmsNormLaunchConfig{1u, 32u, RmsNormKernelKind::Fast128, true});
        CHECK(
            compute_rmsnorm_launch_config(2u, 128u, true) ==
            RmsNormLaunchConfig{2u, 32u, RmsNormKernelKind::Fast128, false});
        CHECK(
            compute_rmsnorm_launch_config(1u, 512u, true) ==
            RmsNormLaunchConfig{1u, 64u, RmsNormKernelKind::Fast512, true});
        CHECK(
            compute_rmsnorm_launch_config(64u, 512u, true) ==
            RmsNormLaunchConfig{64u, 64u, RmsNormKernelKind::Fast512, false});
        CHECK(
            compute_rmsnorm_launch_config(1u, 1280u, true) ==
            RmsNormLaunchConfig{1u, 160u, RmsNormKernelKind::Fast1280, true});
        CHECK(
            compute_rmsnorm_launch_config(16u, 1280u, true) ==
            RmsNormLaunchConfig{16u, 160u, RmsNormKernelKind::Fast1280, false});
        CHECK(
            compute_rmsnorm_launch_config(1u, 5120u, true) ==
            RmsNormLaunchConfig{1u, 320u, RmsNormKernelKind::Fast5120, true});
        CHECK(
            compute_rmsnorm_launch_config(512u, 5120u, true) ==
            RmsNormLaunchConfig{512u, 320u, RmsNormKernelKind::Fast5120, false});

        // Non-16-byte-aligned views fall back to general kernel even for DS4.1 widths.
        for (const std::size_t w : {128u, 512u, 1280u, 5120u}) {
            CHECK(
                compute_rmsnorm_launch_config(1u, w, false) ==
                RmsNormLaunchConfig{1u, kRmsNormGeneralBlockSize, RmsNormKernelKind::General, true});
            CHECK(
                compute_rmsnorm_launch_config(8u, w, false) ==
                RmsNormLaunchConfig{8u, kRmsNormGeneralBlockSize, RmsNormKernelKind::General, false});
        }

        // Arbitrary widths use general kernel.
        for (const std::size_t w : {1u, 7u, 127u, 129u, 5123u}) {
            CHECK(
                compute_rmsnorm_launch_config(1u, w, true) ==
                RmsNormLaunchConfig{1u, kRmsNormGeneralBlockSize, RmsNormKernelKind::General, true});
            CHECK(
                compute_rmsnorm_launch_config(7u, w, true) ==
                RmsNormLaunchConfig{7u, kRmsNormGeneralBlockSize, RmsNormKernelKind::General, false});
        }

        // Grid X is capped at kMaxRmsNormGridX.
        CHECK(
            compute_rmsnorm_launch_config(kMaxRmsNormGridX, 5120u, true) ==
            RmsNormLaunchConfig{kMaxRmsNormGridX, 320u, RmsNormKernelKind::Fast5120, false});
        CHECK(
            compute_rmsnorm_launch_config(static_cast<std::size_t>(kMaxRmsNormGridX) + 100u, 5120u, true) ==
            RmsNormLaunchConfig{kMaxRmsNormGridX, 320u, RmsNormKernelKind::Fast5120, false});
    }

    TEST_CASE("validate_rmsnorm_inputs accepts valid dtypes, ranks, eps, and zero-row no-ops") {
        const int dev0 = 0;
        const int buf_x = 0;
        const int buf_w = 0;
        const int buf_o = 0;

        const Shape shape_2d{4u, 128u};
        const Shape shape_w{128u};

        for (const DataType x_dt : {DataType::F32, DataType::BF16}) {
            for (const DataType w_dt : {DataType::BF16, DataType::F32}) {
                for (const DataType o_dt : {DataType::BF16, DataType::F32}) {
                    const auto x = make_meta(shape_2d, x_dt, &dev0, &buf_x);
                    const auto w = make_meta(shape_w, w_dt, &dev0, &buf_w);
                    const auto out = make_meta(shape_2d, o_dt, &dev0, &buf_o);
                    CHECK(
                        validate_rmsnorm_inputs(x, w, nullptr, o_dt, kDefaultRmsNormEps, nullptr) ==
                        RmsNormDims{4u, 128u});
                    CHECK(
                        validate_rmsnorm_inputs(x, w, &out, o_dt, kDefaultRmsNormEps, &dev0) == RmsNormDims{4u, 128u});
                }
            }
        }

        // Rank-1 and rank-3 inputs.
        {
            const Shape shape_1d{512u};
            const Shape shape_3d{2u, 3u, 512u};
            const Shape w_shape{512u};
            const auto x1 = make_meta(shape_1d, DataType::BF16, &dev0, &buf_x);
            const auto x3 = make_meta(shape_3d, DataType::F32, &dev0, &buf_x);
            const auto w = make_meta(w_shape, DataType::BF16, &dev0, &buf_w);
            const auto o1 = make_meta(shape_1d, DataType::BF16, &dev0, &buf_o);
            const auto o3 = make_meta(shape_3d, DataType::BF16, &dev0, &buf_o);
            CHECK(validate_rmsnorm_inputs(x1, w, &o1, DataType::BF16, 0.0f, &dev0) == RmsNormDims{1u, 512u});
            CHECK(validate_rmsnorm_inputs(x3, w, &o3, DataType::BF16, 1e-6f, &dev0) == RmsNormDims{6u, 512u});
        }

        // R == 0 is a valid no-op.
        {
            const Shape zero_2d{0u, 128u};
            const Shape zero_3d{2u, 0u, 128u};
            const auto x0 = make_meta(zero_2d, DataType::BF16, &dev0, &buf_x);
            const auto o0 = make_meta(zero_2d, DataType::F32, &dev0, &buf_x);
            const auto w = make_meta(shape_w, DataType::BF16, &dev0, &buf_w);
            CHECK(
                validate_rmsnorm_inputs(x0, w, &o0, DataType::F32, kDefaultRmsNormEps, &dev0) == RmsNormDims{0u, 128u});

            const auto x3_0 = make_meta(zero_3d, DataType::F32, &dev0, &buf_x);
            const auto o3_0 = make_meta(zero_3d, DataType::F32, &dev0, &buf_o);
            CHECK(
                validate_rmsnorm_inputs(x3_0, w, &o3_0, DataType::F32, kDefaultRmsNormEps, &dev0) ==
                RmsNormDims{0u, 128u});
        }
    }

    TEST_CASE("validate_rmsnorm_inputs rejects empty tensors, OpaquePacked, and unsupported dtypes") {
        const int dev0 = 0;
        const int buf_x = 0;
        const int buf_w = 0;
        const int buf_o = 0;
        const Shape shape_x{4u, 128u};
        const Shape shape_w{128u};

        const auto valid_x = make_meta(shape_x, DataType::BF16, &dev0, &buf_x);
        const auto valid_w = make_meta(shape_w, DataType::BF16, &dev0, &buf_w);
        const auto valid_o = make_meta(shape_x, DataType::BF16, &dev0, &buf_o);

        // Empty / uninitialized tensors.
        const auto empty_x = make_meta(shape_x, DataType::BF16, &dev0, nullptr, 0u, StorageLayout::RowMajor, false);
        const auto empty_w = make_meta(shape_w, DataType::BF16, &dev0, nullptr, 0u, StorageLayout::RowMajor, false);
        const auto empty_o = make_meta(shape_x, DataType::BF16, &dev0, nullptr, 0u, StorageLayout::RowMajor, false);
        CHECK_THROWS_AS(
            (void)validate_rmsnorm_inputs(empty_x, valid_w, nullptr, DataType::BF16, kDefaultRmsNormEps, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_rmsnorm_inputs(valid_x, empty_w, nullptr, DataType::BF16, kDefaultRmsNormEps, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_rmsnorm_inputs(valid_x, valid_w, &empty_o, DataType::BF16, kDefaultRmsNormEps, nullptr),
            std::invalid_argument);

        // Public API rejects default-constructed empty tensors without opening a GPU.
        {
            amiom::Tensor empty;
            CHECK_THROWS_AS((void)amiom::ops::rmsnorm(empty, empty), std::invalid_argument);
            CHECK_THROWS_AS((void)amiom::ops::rmsnorm(empty, empty, DataType::BF16), std::invalid_argument);
            CHECK_THROWS_AS(amiom::ops::rmsnorm(empty, empty, empty), std::invalid_argument);
        }

        // OpaquePacked layout.
        const auto packed_x = make_meta(shape_x, DataType::BF16, &dev0, &buf_x, 0u, StorageLayout::OpaquePacked);
        const auto packed_w = make_meta(shape_w, DataType::BF16, &dev0, &buf_w, 0u, StorageLayout::OpaquePacked);
        const auto packed_o = make_meta(shape_x, DataType::BF16, &dev0, &buf_o, 0u, StorageLayout::OpaquePacked);
        CHECK_THROWS_AS(
            (void)validate_rmsnorm_inputs(packed_x, valid_w, &valid_o, DataType::BF16, kDefaultRmsNormEps, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_rmsnorm_inputs(valid_x, packed_w, &valid_o, DataType::BF16, kDefaultRmsNormEps, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_rmsnorm_inputs(valid_x, valid_w, &packed_o, DataType::BF16, kDefaultRmsNormEps, nullptr),
            std::invalid_argument);

        // Unsupported dtypes.
        for (const DataType bad_dt : {DataType::F16, DataType::I32, DataType::Q4_0, DataType::F8_E4M3, DataType::U8}) {
            const auto bad_x = make_meta(shape_x, bad_dt, &dev0, &buf_x);
            const auto bad_w = make_meta(shape_w, bad_dt, &dev0, &buf_w);
            const auto bad_o = make_meta(shape_x, bad_dt, &dev0, &buf_o);
            CHECK_THROWS_AS(
                (void)validate_rmsnorm_inputs(bad_x, valid_w, nullptr, DataType::BF16, kDefaultRmsNormEps, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_rmsnorm_inputs(valid_x, bad_w, nullptr, DataType::BF16, kDefaultRmsNormEps, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_rmsnorm_inputs(valid_x, valid_w, nullptr, bad_dt, kDefaultRmsNormEps, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_rmsnorm_inputs(valid_x, valid_w, &bad_o, bad_dt, kDefaultRmsNormEps, nullptr),
                std::invalid_argument);
        }
    }

    TEST_CASE("validate_rmsnorm_inputs rejects shape, width, device, stream, eps, and illegal aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf_x = 0;
        const int buf_w = 0;
        const int buf_o = 0;
        const Shape shape_x{4u, 128u};
        const Shape shape_w{128u};

        const auto valid_x = make_meta(shape_x, DataType::BF16, &dev0, &buf_x);
        const auto valid_w = make_meta(shape_w, DataType::BF16, &dev0, &buf_w);
        const auto valid_o = make_meta(shape_x, DataType::BF16, &dev0, &buf_o);

        // Rank-0 x and W == 0.
        {
            const Shape rank0{};
            const Shape zero_w{4u, 0u};
            const Shape zero_1d{0u};
            const auto x_r0 = make_meta(rank0, DataType::BF16, &dev0, &buf_x);
            const auto x_w0 = make_meta(zero_w, DataType::BF16, &dev0, &buf_x);
            const auto x_1d0 = make_meta(zero_1d, DataType::BF16, &dev0, &buf_x);
            const auto w_0 = make_meta(zero_1d, DataType::BF16, &dev0, &buf_w);
            CHECK_THROWS_AS(
                (void)validate_rmsnorm_inputs(x_r0, valid_w, nullptr, DataType::BF16, kDefaultRmsNormEps, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_rmsnorm_inputs(x_w0, w_0, nullptr, DataType::BF16, kDefaultRmsNormEps, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_rmsnorm_inputs(x_1d0, w_0, nullptr, DataType::BF16, kDefaultRmsNormEps, nullptr),
                std::invalid_argument);
        }

        // Weight shape/rank/width mismatches and output shape mismatches.
        {
            const Shape w_2d{1u, 128u};
            const Shape w_wrong{64u};
            const Shape o_wrong_rows{3u, 128u};
            const Shape o_wrong_rank{512u};
            const auto mw_2d = make_meta(w_2d, DataType::BF16, &dev0, &buf_w);
            const auto mw_wrong = make_meta(w_wrong, DataType::BF16, &dev0, &buf_w);
            const auto mo_rows = make_meta(o_wrong_rows, DataType::BF16, &dev0, &buf_o);
            const auto mo_rank = make_meta(o_wrong_rank, DataType::BF16, &dev0, &buf_o);
            CHECK_THROWS_AS(
                (void)validate_rmsnorm_inputs(valid_x, mw_2d, nullptr, DataType::BF16, kDefaultRmsNormEps, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_rmsnorm_inputs(valid_x, mw_wrong, nullptr, DataType::BF16, kDefaultRmsNormEps, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_rmsnorm_inputs(valid_x, valid_w, &mo_rows, DataType::BF16, kDefaultRmsNormEps, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_rmsnorm_inputs(valid_x, valid_w, &mo_rank, DataType::BF16, kDefaultRmsNormEps, nullptr),
                std::invalid_argument);
        }

        // Device and stream mismatches.
        {
            const auto w_dev1 = make_meta(shape_w, DataType::BF16, &dev1, &buf_w);
            const auto o_dev1 = make_meta(shape_x, DataType::BF16, &dev1, &buf_o);
            CHECK_THROWS_AS(
                (void)validate_rmsnorm_inputs(valid_x, w_dev1, nullptr, DataType::BF16, kDefaultRmsNormEps, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_rmsnorm_inputs(valid_x, valid_w, &o_dev1, DataType::BF16, kDefaultRmsNormEps, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_rmsnorm_inputs(valid_x, valid_w, &valid_o, DataType::BF16, kDefaultRmsNormEps, &dev1),
                std::invalid_argument);
        }

        // Invalid eps values.
        for (const float bad_eps : {
                 std::numeric_limits<float>::quiet_NaN(),
                 std::numeric_limits<float>::infinity(),
                 -std::numeric_limits<float>::infinity(),
                 -1e-20f,
                 -1.0f,
             }) {
            CHECK_THROWS_AS(
                (void)validate_rmsnorm_inputs(valid_x, valid_w, &valid_o, DataType::BF16, bad_eps, &dev0),
                std::invalid_argument);
        }

        // Aliasing rules.
        {
            // Exact same-address, same-dtype in-place out == x is allowed.
            const auto x_f32 = make_meta(shape_x, DataType::F32, &dev0, &buf_x, 64u);
            const auto o_f32_inplace = make_meta(shape_x, DataType::F32, &dev0, &buf_x, 64u);
            CHECK(
                validate_rmsnorm_inputs(x_f32, valid_w, &o_f32_inplace, DataType::F32, kDefaultRmsNormEps, &dev0) ==
                RmsNormDims{4u, 128u});

            // Read-only x aliasing weight is allowed.
            const Shape shape_1d{128u};
            const auto x_alias_w = make_meta(shape_1d, DataType::BF16, &dev0, &buf_w, 0u);
            const auto o_1d = make_meta(shape_1d, DataType::BF16, &dev0, &buf_o, 0u);
            CHECK(
                validate_rmsnorm_inputs(x_alias_w, valid_w, &o_1d, DataType::BF16, kDefaultRmsNormEps, &dev0) ==
                RmsNormDims{1u, 128u});

            // Partial overlap out / x rejected.
            const auto o_partial = make_meta(shape_x, DataType::F32, &dev0, &buf_x, 128u);
            CHECK_THROWS_AS(
                (void)validate_rmsnorm_inputs(x_f32, valid_w, &o_partial, DataType::F32, kDefaultRmsNormEps, &dev0),
                std::invalid_argument);

            // Cross-dtype aliasing out / x rejected (same start offset).
            const auto o_cross_dt = make_meta(shape_x, DataType::BF16, &dev0, &buf_x, 64u);
            CHECK_THROWS_AS(
                (void)validate_rmsnorm_inputs(x_f32, valid_w, &o_cross_dt, DataType::BF16, kDefaultRmsNormEps, &dev0),
                std::invalid_argument);

            // Disjoint views inside the same buffer are allowed.
            const auto o_disjoint = make_meta(shape_x, DataType::F32, &dev0, &buf_x, 64u + x_f32.byte_size);
            CHECK(
                validate_rmsnorm_inputs(x_f32, valid_w, &o_disjoint, DataType::F32, kDefaultRmsNormEps, &dev0) ==
                RmsNormDims{4u, 128u});

            // Any overlap between out and weight rejected (exact or partial).
            const auto o_alias_w = make_meta(shape_1d, DataType::BF16, &dev0, &buf_w, 0u);
            const auto x_1d = make_meta(shape_1d, DataType::BF16, &dev0, &buf_x, 0u);
            CHECK_THROWS_AS(
                (void)validate_rmsnorm_inputs(x_1d, valid_w, &o_alias_w, DataType::BF16, kDefaultRmsNormEps, &dev0),
                std::invalid_argument);
            const auto o_partial_w = make_meta(shape_x, DataType::BF16, &dev0, &buf_w, 16u);
            CHECK_THROWS_AS(
                (void)validate_rmsnorm_inputs(
                    valid_x, valid_w, &o_partial_w, DataType::BF16, kDefaultRmsNormEps, &dev0),
                std::invalid_argument);
        }
    }

    TEST_CASE("launch_rmsnorm_kernel rejects unsupported dtypes before kernel dispatch") {
        const RmsNormLaunchConfig cfg{1u, 32u, RmsNormKernelKind::Fast128, true};
        for (const DataType bad_dt : {DataType::F16, DataType::I32, DataType::Q4_0}) {
            CHECK_THROWS_AS(
                amiom::ops::detail::launch_rmsnorm_kernel(
                    nullptr,
                    bad_dt,
                    nullptr,
                    DataType::BF16,
                    nullptr,
                    DataType::BF16,
                    1u,
                    128u,
                    kDefaultRmsNormEps,
                    cfg,
                    nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                amiom::ops::detail::launch_rmsnorm_kernel(
                    nullptr,
                    DataType::BF16,
                    nullptr,
                    bad_dt,
                    nullptr,
                    DataType::BF16,
                    1u,
                    128u,
                    kDefaultRmsNormEps,
                    cfg,
                    nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                amiom::ops::detail::launch_rmsnorm_kernel(
                    nullptr,
                    DataType::BF16,
                    nullptr,
                    DataType::BF16,
                    nullptr,
                    bad_dt,
                    1u,
                    128u,
                    kDefaultRmsNormEps,
                    cfg,
                    nullptr),
                std::invalid_argument);
        }
    }
}

TEST_SUITE("device") {
    TEST_CASE("rmsnorm matches fp64 reference across dtype matrix, DS4.1 and general widths, and row counts") {
        amiom::Device dev(0);

        const std::size_t widths[] = {1u, 7u, 128u, 512u, 1280u, 5120u, 5123u};
        const std::size_t row_counts[] = {0u, 1u, 7u, 64u};
        const DataType dtypes[] = {DataType::F32, DataType::BF16};

        std::uint32_t seed = 1001u;
        for (const std::size_t width : widths) {
            const auto w_raw = make_deterministic_floats(width, seed++);
            for (const DataType w_dt : dtypes) {
                std::vector<float> w_eff;
                const amiom::Tensor w_dev = upload_tensor(w_raw, Shape{width}, w_dt, dev, w_eff);

                for (const std::size_t rows : row_counts) {
                    const auto x_raw = make_deterministic_floats(rows * width, seed++);
                    const Shape shape{rows, width};

                    for (const DataType x_dt : dtypes) {
                        std::vector<float> x_eff;
                        const amiom::Tensor x_dev = upload_tensor(x_raw, shape, x_dt, dev, x_eff);

                        for (const DataType o_dt : dtypes) {
                            const auto expected = rmsnorm_ref_f64(x_eff, w_eff, rows, width, kDefaultRmsNormEps, o_dt);
                            const double tol = (o_dt == DataType::F32) ? 1e-5 : 1e-3;
                            amiom::Tensor out = (o_dt == x_dt)
                                                    ? amiom::ops::rmsnorm(x_dev, w_dev, kDefaultRmsNormEps)
                                                    : amiom::ops::rmsnorm(x_dev, w_dev, o_dt, kDefaultRmsNormEps);
                            REQUIRE(out.shape() == shape);
                            REQUIRE(out.dtype() == o_dt);
                            const auto actual = download_as_f32(out);
                            if (rows == 0u) {
                                CHECK(actual.empty());
                            } else {
                                const double err = relative_l2_error(actual, expected);
                                CAPTURE(width);
                                CAPTURE(rows);
                                CAPTURE(amiom::dtype_name(x_dt));
                                CAPTURE(amiom::dtype_name(w_dt));
                                CAPTURE(amiom::dtype_name(o_dt));
                                CHECK(err <= tol);
                            }
                        }
                    }
                }
            }
        }

        // Rank-1 [W] and rank-3 [2, 3, W] inputs via preallocated overload.
        {
            const std::size_t width = 128u;
            const auto w_raw = make_deterministic_floats(width, 9001u);
            std::vector<float> w_eff;
            const amiom::Tensor w_dev = upload_tensor(w_raw, Shape{width}, DataType::BF16, dev, w_eff);

            const auto x1_raw = make_deterministic_floats(width, 9002u);
            std::vector<float> x1_eff;
            const amiom::Tensor x1_dev = upload_tensor(x1_raw, Shape{width}, DataType::BF16, dev, x1_eff);
            amiom::Tensor o1_dev = amiom::create_device_tensor(Shape{width}, DataType::F32, dev);
            amiom::ops::rmsnorm(x1_dev, w_dev, o1_dev, kDefaultRmsNormEps);
            CHECK(
                relative_l2_error(
                    download_as_f32(o1_dev), rmsnorm_ref_f64(x1_eff, w_eff, 1u, width, 1e-20, DataType::F32)) <= 1e-5);

            const auto x3_raw = make_deterministic_floats(6u * width, 9003u);
            std::vector<float> x3_eff;
            const amiom::Tensor x3_dev = upload_tensor(x3_raw, Shape{2u, 3u, width}, DataType::F32, dev, x3_eff);
            amiom::Tensor o3_dev = amiom::create_device_tensor(Shape{2u, 3u, width}, DataType::BF16, dev);
            amiom::ops::rmsnorm(x3_dev, w_dev, o3_dev, kDefaultRmsNormEps);
            CHECK(
                relative_l2_error(
                    download_as_f32(o3_dev), rmsnorm_ref_f64(x3_eff, w_eff, 6u, width, 1e-20, DataType::BF16)) <= 1e-3);
        }
    }

    TEST_CASE("rmsnorm preserves eps=1e-20 stability on zero and subnormal rows") {
        amiom::Device dev(0);

        for (const std::size_t width : {7u, 128u, 5120u}) {
            std::vector<float> w_host(width, 1.5f);
            const amiom::Tensor w_dev =
                amiom::Tensor::from_vector(std::span<const float>{w_host}, Shape{width}, DataType::F32, dev);

            // Row 0: all zeros.
            // Row 1: tiny 1e-12 (squared = 1e-24 < 1e-20; eps dominates stably without NaN/Inf).
            // Row 2: 1e-8 (squared = 1e-16 >> 1e-20; eps=1e-20 preserves scale instead of drowning out).
            // Row 3: F32 subnormal values.
            const std::size_t rows = 4u;
            std::vector<float> x_host(rows * width, 0.0f);
            for (std::size_t i = 0u; i < width; ++i) {
                x_host[1u * width + i] = ((i & 1u) == 0u) ? 1e-12f : -1e-12f;
                x_host[2u * width + i] = ((i & 1u) == 0u) ? 1e-8f : -1e-8f;
                x_host[3u * width + i] = ((i & 1u) == 0u) ? 1e-40f : -1e-40f;
            }

            const amiom::Tensor x_dev =
                amiom::Tensor::from_vector(std::span<const float>{x_host}, Shape{rows, width}, DataType::F32, dev);
            const amiom::Tensor out_dev = amiom::ops::rmsnorm(x_dev, w_dev, DataType::F32, kDefaultRmsNormEps);
            const auto actual = out_dev.to_vector<float>();
            const auto expected = rmsnorm_ref_f64(x_host, w_host, rows, width, kDefaultRmsNormEps, DataType::F32);

            // Row 0 must be exact zero.
            for (std::size_t i = 0u; i < width; ++i) {
                CHECK(actual[i] == 0.0f);
            }
            // Row 2 must normalize near +/-1.5 (confirming eps=1e-20 rather than e.g. 1e-6).
            CHECK(std::fabs(actual[2u * width] - 1.5f) < 1e-3f);
            // Check each non-zero scale regime independently so large rows cannot mask tiny/subnormal rows.
            for (std::size_t r = 1u; r < rows; ++r) {
                CAPTURE(width);
                CAPTURE(r);
                CHECK(
                    relative_l2_error(
                        std::span<const float>{actual}.subspan(r * width, width),
                        std::span<const double>{expected}.subspan(r * width, width)) <= 1e-5);
            }
        }
    }

    TEST_CASE("rmsnorm handles grid-stride rows > kMaxRmsNormGridX across general and multi-wave fast paths") {
        amiom::Device dev(0);
        constexpr std::size_t kStrideRows = static_cast<std::size_t>(kMaxRmsNormGridX) + 2u;
        constexpr std::size_t kPatterns = 7u;  // 65535 % 7 == 2 != 0, so stride-paired rows differ in scale/pattern.

        struct StrideCase {
            std::size_t width;
            DataType dt;
            double tol;
        };
        const StrideCase cases[] = {
            // General kernel (8 waves) with trailing lds_barrier().
            {7u, DataType::F32, 1e-5},
            // Multi-wave fast-path kernel (W=512, 2 waves) with trailing lds_barrier().
            {512u, DataType::BF16, 1e-3},
        };

        for (const StrideCase& sc : cases) {
            const auto w_raw = make_deterministic_floats(sc.width, 9500u + static_cast<std::uint32_t>(sc.width));
            std::vector<float> w_eff;
            const amiom::Tensor w_dev = upload_tensor(w_raw, Shape{sc.width}, sc.dt, dev, w_eff);

            // Build kPatterns distinct row templates with varying scales so grid-stride iteration 0 and 1 differ.
            std::vector<float> pat_raw(kPatterns * sc.width);
            for (std::size_t p = 0u; p < kPatterns; ++p) {
                const auto row = make_deterministic_floats(
                    sc.width, 9600u + static_cast<std::uint32_t>(sc.width) * 16u + static_cast<std::uint32_t>(p));
                const float scale = 0.25f * static_cast<float>(1u << p);
                for (std::size_t i = 0u; i < sc.width; ++i) {
                    pat_raw[p * sc.width + i] = row[i] * scale;
                }
            }

            std::vector<float> pat_eff;
            amiom::Tensor x_dev;
            if (sc.dt == DataType::F32) {
                pat_eff = pat_raw;
                std::vector<float> x_host(kStrideRows * sc.width);
                for (std::size_t r = 0u; r < kStrideRows; ++r) {
                    const std::size_t p = r % kPatterns;
                    std::copy_n(pat_eff.data() + p * sc.width, sc.width, x_host.data() + r * sc.width);
                }
                x_dev = amiom::Tensor::from_vector(
                    std::span<const float>{x_host}, Shape{kStrideRows, sc.width}, DataType::F32, dev);
            } else {
                const auto pat_bf16 = f32_to_bf16_vec(pat_raw);
                pat_eff = bf16_to_f32_vec(pat_bf16);
                std::vector<amiom::BFloat16> x_host(kStrideRows * sc.width);
                for (std::size_t r = 0u; r < kStrideRows; ++r) {
                    const std::size_t p = r % kPatterns;
                    std::copy_n(pat_bf16.data() + p * sc.width, sc.width, x_host.data() + r * sc.width);
                }
                x_dev = amiom::Tensor::from_vector(
                    std::span<const amiom::BFloat16>{x_host}, Shape{kStrideRows, sc.width}, DataType::BF16, dev);
            }

            const auto expected_pats = rmsnorm_ref_f64(pat_eff, w_eff, kPatterns, sc.width, kDefaultRmsNormEps, sc.dt);

            const amiom::Tensor out_dev = amiom::ops::rmsnorm(x_dev, w_dev, sc.dt, kDefaultRmsNormEps);
            const auto actual = download_as_f32(out_dev);

            // Verify every row across both grid-stride iterations (including r = 0, 1 and r = 65535, 65536).
            for (std::size_t r = 0u; r < kStrideRows; ++r) {
                const std::size_t p = r % kPatterns;
                const double err = relative_l2_error(
                    std::span<const float>{actual}.subspan(r * sc.width, sc.width),
                    std::span<const double>{expected_pats}.subspan(p * sc.width, sc.width));
                if (err > sc.tol) {
                    FAIL(
                        "grid-stride mismatch at width=" << sc.width << " row=" << r << " err=" << err
                                                         << " tol=" << sc.tol);
                }
            }
        }
    }

    TEST_CASE("rmsnorm supports exact in-place out == x execution") {
        amiom::Device dev(0);

        for (const std::size_t width : {7u, 128u, 512u, 1280u, 5120u, 5123u}) {
            for (const std::size_t rows : {1u, 7u}) {
                for (const DataType dt : {DataType::BF16, DataType::F32}) {
                    const auto x_raw =
                        make_deterministic_floats(rows * width, 3000u + static_cast<std::uint32_t>(width));
                    const auto w_raw = make_deterministic_floats(width, 4000u + static_cast<std::uint32_t>(width));
                    std::vector<float> x_eff;
                    std::vector<float> w_eff;
                    amiom::Tensor x_dev = upload_tensor(x_raw, Shape{rows, width}, dt, dev, x_eff);
                    const amiom::Tensor w_dev = upload_tensor(w_raw, Shape{width}, DataType::BF16, dev, w_eff);

                    amiom::ops::rmsnorm(x_dev, w_dev, x_dev, kDefaultRmsNormEps);
                    const auto actual = download_as_f32(x_dev);
                    const auto expected = rmsnorm_ref_f64(x_eff, w_eff, rows, width, kDefaultRmsNormEps, dt);
                    const double tol = (dt == DataType::F32) ? 1e-5 : 1e-3;
                    CHECK(relative_l2_error(actual, expected) <= tol);
                }
            }
        }
    }

    TEST_CASE("rmsnorm uses single-cast F32 weight multiply distinct from intermediate BF16 double-cast") {
        amiom::Device dev(0);

        // Pattern [1, 1, 1, 2] repeated W/4 times has exact mean square = 7/4 = 1.75.
        // inv = rsqrt(1.75) = 0.755928946...
        // Single-cast: bf16(1.3125 * 0.755928946) = bf16(0.99215674) = 0x3f7e (0.9921875).
        // Double-cast: bf16(1.3125 * bf16(0.755928946)) = bf16(1.3125 * 0.7578125) = bf16(0.9946289) = 0x3f7f.
        constexpr float kWeightVal = 1.3125f;
        const amiom::BFloat16 expected_single = amiom::BFloat16{0x3f7eu};
        const amiom::BFloat16 expected_double = amiom::BFloat16{0x3f7fu};
        REQUIRE(expected_single != expected_double);

        for (const std::size_t width : {4u, 128u, 512u, 1280u, 5120u}) {
            std::vector<amiom::BFloat16> x_bf16(width);
            std::vector<amiom::BFloat16> w_bf16(width, amiom::BFloat16::from_float_rne(kWeightVal));
            for (std::size_t i = 0u; i < width; ++i) {
                x_bf16[i] = amiom::BFloat16::from_float_rne(((i & 3u) == 3u) ? 2.0f : 1.0f);
            }

            const amiom::Tensor x_dev = amiom::Tensor::from_vector(
                std::span<const amiom::BFloat16>{x_bf16}, Shape{1u, width}, DataType::BF16, dev);
            const amiom::Tensor w_dev =
                amiom::Tensor::from_vector(std::span<const amiom::BFloat16>{w_bf16}, Shape{width}, DataType::BF16, dev);

            const amiom::Tensor out_dev = amiom::ops::rmsnorm(x_dev, w_dev, DataType::BF16, kDefaultRmsNormEps);
            const auto out_bf16 = out_dev.to_vector<amiom::BFloat16>();
            for (std::size_t i = 0u; i < width; i += 4u) {
                CHECK(out_bf16[i] == expected_single);
                CHECK(out_bf16[i] != expected_double);
            }
        }
    }

    TEST_CASE("rmsnorm handles non-16B-aligned views on DS4.1 fast-path widths") {
        amiom::Device dev(0);

        for (const std::size_t width : {128u, 512u, 1280u, 5120u}) {
            for (const std::size_t rows : {1u, 4u}) {
                for (const DataType dt : {DataType::BF16, DataType::F32}) {
                    const std::size_t elem_bytes = amiom::dtype_info(dt).block_bytes;
                    // Offset by 1 element (2 B for BF16, 4 B for F32): element-aligned, NOT 16B-aligned.
                    const std::size_t pad_elems = 1u;
                    const std::size_t total_x = pad_elems + rows * width + pad_elems;
                    const std::size_t total_w = pad_elems + width + pad_elems;

                    const auto x_raw = make_deterministic_floats(total_x, 5000u + static_cast<std::uint32_t>(width));
                    const auto w_raw = make_deterministic_floats(total_w, 6000u + static_cast<std::uint32_t>(width));
                    std::vector<float> x_eff_all;
                    std::vector<float> w_eff_all;
                    const amiom::Tensor x_buf = upload_tensor(x_raw, Shape{total_x}, dt, dev, x_eff_all);
                    const amiom::Tensor w_buf = upload_tensor(w_raw, Shape{total_w}, dt, dev, w_eff_all);
                    amiom::Tensor o_buf = amiom::zeros(Shape{total_x}, dt, dev);

                    const amiom::Tensor x_view = x_buf.view(pad_elems * elem_bytes, Shape{rows, width}, dt);
                    const amiom::Tensor w_view = w_buf.view(pad_elems * elem_bytes, Shape{width}, dt);
                    amiom::Tensor o_view = o_buf.view(pad_elems * elem_bytes, Shape{rows, width}, dt);

                    amiom::ops::rmsnorm(x_view, w_view, o_view, kDefaultRmsNormEps);
                    const auto actual = download_as_f32(o_view);
                    const auto expected = rmsnorm_ref_f64(
                        std::span<const float>{x_eff_all}.subspan(pad_elems, rows * width),
                        std::span<const float>{w_eff_all}.subspan(pad_elems, width),
                        rows,
                        width,
                        kDefaultRmsNormEps,
                        dt);
                    const double tol = (dt == DataType::F32) ? 1e-5 : 1e-3;
                    CHECK(relative_l2_error(actual, expected) <= tol);
                }
            }
        }
    }

    TEST_CASE("rmsnorm respects non-zero-offset Tensor::view() bounds and preserves sentinel guards") {
        amiom::Device dev(0);
        amiom::Stream& stream = dev.compute_stream();

        struct ViewCase {
            std::size_t rows;
            std::size_t width;
            std::size_t pad_elems;
            DataType dt;
        };
        const ViewCase cases[] = {
            // 16B-aligned non-zero offset (fast path).
            {4u, 512u, 16u, DataType::BF16},
            {4u, 512u, 16u, DataType::F32},
            // Element-aligned non-16B offset (general fallback).
            {3u, 128u, 1u, DataType::BF16},
            {3u, 128u, 1u, DataType::F32},
        };

        for (const ViewCase& vc : cases) {
            const std::size_t elem_bytes = amiom::dtype_info(vc.dt).block_bytes;
            const std::size_t active_x = vc.rows * vc.width;
            const std::size_t total_x = vc.pad_elems + active_x + vc.pad_elems;
            const std::size_t total_w = vc.pad_elems + vc.width + vc.pad_elems;

            // Poison guard elements of x and weight with NaN so any OOB read corrupts output.
            const float nan_val = std::numeric_limits<float>::quiet_NaN();
            std::vector<float> x_host(total_x, nan_val);
            std::vector<float> w_host(total_w, nan_val);
            const auto x_active_raw = make_deterministic_floats(active_x, 7001u + static_cast<std::uint32_t>(vc.width));
            const auto w_active_raw = make_deterministic_floats(vc.width, 7101u + static_cast<std::uint32_t>(vc.width));
            std::copy(
                x_active_raw.begin(), x_active_raw.end(), x_host.begin() + static_cast<std::ptrdiff_t>(vc.pad_elems));
            std::copy(
                w_active_raw.begin(), w_active_raw.end(), w_host.begin() + static_cast<std::ptrdiff_t>(vc.pad_elems));

            std::vector<float> x_eff_all;
            std::vector<float> w_eff_all;
            const amiom::Tensor x_buf = upload_tensor(x_host, Shape{total_x}, vc.dt, dev, x_eff_all);
            const amiom::Tensor w_buf = upload_tensor(w_host, Shape{total_w}, vc.dt, dev, w_eff_all);

            // Fill output buffer with distinct bit-pattern sentinel.
            constexpr float kSentinelF32 = -987.5f;
            const amiom::BFloat16 kSentinelBf16{0xC234u};
            amiom::Tensor o_buf;
            if (vc.dt == DataType::F32) {
                std::vector<float> o_init(total_x, kSentinelF32);
                o_buf = amiom::Tensor::from_vector(std::span<const float>{o_init}, Shape{total_x}, DataType::F32, dev);
            } else {
                std::vector<amiom::BFloat16> o_init(total_x, kSentinelBf16);
                o_buf = amiom::Tensor::from_vector(
                    std::span<const amiom::BFloat16>{o_init}, Shape{total_x}, DataType::BF16, dev);
            }

            const amiom::Tensor x_view = x_buf.view(vc.pad_elems * elem_bytes, Shape{vc.rows, vc.width}, vc.dt);
            const amiom::Tensor w_view = w_buf.view(vc.pad_elems * elem_bytes, Shape{vc.width}, vc.dt);
            amiom::Tensor o_view = o_buf.view(vc.pad_elems * elem_bytes, Shape{vc.rows, vc.width}, vc.dt);

            amiom::ops::rmsnorm(x_view, w_view, o_view, kDefaultRmsNormEps, &stream);
            stream.synchronize();

            // Check active slice matches fp64 ref.
            const auto actual = download_as_f32(o_view);
            const auto expected = rmsnorm_ref_f64(
                std::span<const float>{x_eff_all}.subspan(vc.pad_elems, active_x),
                std::span<const float>{w_eff_all}.subspan(vc.pad_elems, vc.width),
                vc.rows,
                vc.width,
                kDefaultRmsNormEps,
                vc.dt);
            const double tol = (vc.dt == DataType::F32) ? 1e-5 : 1e-3;
            CHECK(relative_l2_error(actual, expected) <= tol);

            // Check leading and trailing sentinel guards untouched.
            if (vc.dt == DataType::F32) {
                const auto o_full = o_buf.to_vector<float>();
                for (std::size_t i = 0u; i < vc.pad_elems; ++i) {
                    CHECK(o_full[i] == kSentinelF32);
                    CHECK(o_full[vc.pad_elems + active_x + i] == kSentinelF32);
                }
            } else {
                const auto o_full = o_buf.to_vector<amiom::BFloat16>();
                for (std::size_t i = 0u; i < vc.pad_elems; ++i) {
                    CHECK(o_full[i] == kSentinelBf16);
                    CHECK(o_full[vc.pad_elems + active_x + i] == kSentinelBf16);
                }
            }
        }
    }

    TEST_CASE("rmsnorm supports zero-alloc Graph capture and repeated replay with poisoned pad rows") {
        amiom::Device dev(0);
        amiom::Stream& stream = dev.compute_stream();

        struct GraphCase {
            std::size_t rows;
            std::size_t width;
            DataType x_dt;
            DataType o_dt;
        };
        const GraphCase cases[] = {
            // Decode (R=1, NT load enabled) BF16 -> BF16 at W=5120.
            {1u, 5120u, DataType::BF16, DataType::BF16},
            // Prefill (R=4, temporal load) F32 -> BF16 at W=5120.
            {4u, 5120u, DataType::F32, DataType::BF16},
        };

        for (const GraphCase& gc : cases) {
            const std::size_t total_rows = gc.rows + 2u;
            const std::size_t x_elem_bytes = amiom::dtype_info(gc.x_dt).block_bytes;
            const std::size_t o_elem_bytes = amiom::dtype_info(gc.o_dt).block_bytes;
            const std::size_t x_row_bytes = gc.width * x_elem_bytes;
            const std::size_t o_row_bytes = gc.width * o_elem_bytes;

            const auto w_raw = make_deterministic_floats(gc.width, 8001u);
            std::vector<float> w_eff;
            const amiom::Tensor w_dev = upload_tensor(w_raw, Shape{gc.width}, DataType::BF16, dev, w_eff);

            // Poison row 0 and row (rows+1) of x with NaN; fill all rows of o_buf with sentinel.
            const float nan_val = std::numeric_limits<float>::quiet_NaN();
            std::vector<float> x_init(total_rows * gc.width, nan_val);
            std::vector<float> x_init_eff;
            amiom::Tensor x_buf = upload_tensor(x_init, Shape{total_rows, gc.width}, gc.x_dt, dev, x_init_eff);

            const amiom::BFloat16 kPadSentinel{0xC123u};
            std::vector<amiom::BFloat16> o_init(total_rows * gc.width, kPadSentinel);
            amiom::Tensor o_buf = amiom::Tensor::from_vector(
                std::span<const amiom::BFloat16>{o_init}, Shape{total_rows, gc.width}, DataType::BF16, dev);

            // Active views start at row 1 (16B-aligned).
            amiom::Tensor x_view = x_buf.view(x_row_bytes, Shape{gc.rows, gc.width}, gc.x_dt);
            amiom::Tensor o_view = o_buf.view(o_row_bytes, Shape{gc.rows, gc.width}, gc.o_dt);

            const std::size_t alloc_before = dev.allocated_bytes();

            amiom::Graph graph(dev);
            graph.begin_capture(stream);
            amiom::ops::rmsnorm(x_view, w_dev, o_view, kDefaultRmsNormEps, &stream);
            graph.end_capture(stream);
            CHECK(dev.allocated_bytes() == alloc_before);

            for (std::uint32_t rep = 0u; rep < 3u; ++rep) {
                const auto x_step_raw = make_deterministic_floats(gc.rows * gc.width, 8100u + rep * 37u);
                std::vector<float> x_step_eff;
                if (gc.x_dt == DataType::F32) {
                    x_step_eff = x_step_raw;
                    amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{x_step_eff}), x_view, 0u);
                } else {
                    const auto x_step_bf16 = f32_to_bf16_vec(x_step_raw);
                    x_step_eff = bf16_to_f32_vec(x_step_bf16);
                    amiom::copy_to_device(
                        stream, std::as_bytes(std::span<const amiom::BFloat16>{x_step_bf16}), x_view, 0u);
                }

                graph.replay(stream);
                stream.synchronize();
                CHECK(dev.allocated_bytes() == alloc_before);

                const auto actual = download_as_f32(o_view);
                const auto expected =
                    rmsnorm_ref_f64(x_step_eff, w_eff, gc.rows, gc.width, kDefaultRmsNormEps, gc.o_dt);
                CHECK(relative_l2_error(actual, expected) <= 1e-3);

                // Verify poisoned pad rows outside the captured view are untouched.
                const auto o_full = o_buf.to_vector<amiom::BFloat16>();
                for (std::size_t i = 0u; i < gc.width; ++i) {
                    if (o_full[i] != kPadSentinel) {
                        FAIL("leading pad row overwritten at col " << i);
                    }
                    if (o_full[(gc.rows + 1u) * gc.width + i] != kPadSentinel) {
                        FAIL("trailing pad row overwritten at col " << i);
                    }
                }
            }
        }
    }
}
