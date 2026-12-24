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

#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/graph.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/matmul.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/matmul/matmul_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::detail::compute_matmul_launch_config;
using amiom::ops::detail::kMatmulBlockDimX;
using amiom::ops::detail::kMatmulBlockDimY;
using amiom::ops::detail::kMaxMatmulGridDim;
using amiom::ops::detail::MatmulLaunchConfig;
using amiom::ops::detail::MatmulTensorMeta;
using amiom::ops::detail::validate_matmul_inputs;

MatmulTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer,
    std::size_t byte_offset = 0,
    std::size_t byte_size = 64,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    return MatmulTensorMeta{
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
    TEST_CASE("compute_matmul_launch_config handles zero, 1x1, non-multiples, rectangular, and grid caps") {
        // Zero M or N produces an empty launch config.
        CHECK(compute_matmul_launch_config(0, 0) == MatmulLaunchConfig{0u, 0u, 0u, 0u});
        CHECK(compute_matmul_launch_config(0, 17) == MatmulLaunchConfig{0u, 0u, 0u, 0u});
        CHECK(compute_matmul_launch_config(17, 0) == MatmulLaunchConfig{0u, 0u, 0u, 0u});

        // 1x1 and exact/non-multiple of block dims (x -> N col, y -> M row).
        CHECK(compute_matmul_launch_config(1, 1) == MatmulLaunchConfig{1u, 1u, kMatmulBlockDimX, kMatmulBlockDimY});
        CHECK(compute_matmul_launch_config(16, 16) == MatmulLaunchConfig{1u, 1u, kMatmulBlockDimX, kMatmulBlockDimY});
        CHECK(compute_matmul_launch_config(17, 16) == MatmulLaunchConfig{1u, 2u, kMatmulBlockDimX, kMatmulBlockDimY});
        CHECK(compute_matmul_launch_config(16, 17) == MatmulLaunchConfig{2u, 1u, kMatmulBlockDimX, kMatmulBlockDimY});
        CHECK(compute_matmul_launch_config(17, 19) == MatmulLaunchConfig{2u, 2u, kMatmulBlockDimX, kMatmulBlockDimY});

        // Rectangular matrices verify M -> grid_y and N -> grid_x mapping.
        CHECK(compute_matmul_launch_config(64, 48) == MatmulLaunchConfig{3u, 4u, kMatmulBlockDimX, kMatmulBlockDimY});
        CHECK(compute_matmul_launch_config(5, 100, 8u, 4u) == MatmulLaunchConfig{13u, 2u, 8u, 4u});

        // Large dimensions cap at kMaxMatmulGridDim without overflow.
        const std::size_t max_uncapped_m = static_cast<std::size_t>(kMaxMatmulGridDim) * kMatmulBlockDimY;
        const std::size_t max_uncapped_n = static_cast<std::size_t>(kMaxMatmulGridDim) * kMatmulBlockDimX;
        CHECK(
            compute_matmul_launch_config(max_uncapped_m, max_uncapped_n) ==
            MatmulLaunchConfig{kMaxMatmulGridDim, kMaxMatmulGridDim, kMatmulBlockDimX, kMatmulBlockDimY});
        CHECK(
            compute_matmul_launch_config(max_uncapped_m + 1, max_uncapped_n + 1) ==
            MatmulLaunchConfig{kMaxMatmulGridDim, kMaxMatmulGridDim, kMatmulBlockDimX, kMatmulBlockDimY});
        CHECK(
            compute_matmul_launch_config(
                std::numeric_limits<std::size_t>::max(), std::numeric_limits<std::size_t>::max()) ==
            MatmulLaunchConfig{kMaxMatmulGridDim, kMaxMatmulGridDim, kMatmulBlockDimX, kMatmulBlockDimY});

        // Zero block dimensions are rejected.
        CHECK_THROWS_AS((void)compute_matmul_launch_config(1, 1, 0u, 16u), std::invalid_argument);
        CHECK_THROWS_AS((void)compute_matmul_launch_config(1, 1, 16u, 0u), std::invalid_argument);
        CHECK_THROWS_AS((void)compute_matmul_launch_config(0, 0, 0u, 0u), std::invalid_argument);
    }

    TEST_CASE("validate_matmul_inputs enforces rank, shapes, dtypes, layout, devices, and aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf_a = 0;
        const int buf_b = 1;
        const int buf_out = 2;

        const Shape shape_a{17, 35};
        const Shape shape_b{35, 19};
        const Shape shape_out{17, 19};

        // Valid inputs for F32, BF16, F16 (allocating and preallocated, default and explicit stream).
        for (DataType dt : {DataType::F32, DataType::BF16, DataType::F16}) {
            const auto a = make_meta(shape_a, dt, &dev0, &buf_a);
            const auto b = make_meta(shape_b, dt, &dev0, &buf_b);
            const auto out = make_meta(shape_out, dt, &dev0, &buf_out);
            CHECK_NOTHROW(validate_matmul_inputs(a, b, nullptr, nullptr));
            CHECK_NOTHROW(validate_matmul_inputs(a, b, nullptr, &dev0));
            CHECK_NOTHROW(validate_matmul_inputs(a, b, &out, &dev0));
        }

        // a aliasing b (A @ A) is permitted.
        {
            const Shape sq{8, 8};
            const auto a = make_meta(sq, DataType::F32, &dev0, &buf_a, 0, 256);
            const auto out = make_meta(sq, DataType::F32, &dev0, &buf_out, 0, 256);
            CHECK_NOTHROW(validate_matmul_inputs(a, a, nullptr, nullptr));
            CHECK_NOTHROW(validate_matmul_inputs(a, a, &out, nullptr));
        }

        // Zero-dimension shapes (M == 0, N == 0, K == 0) are valid, even sharing a buffer when byte_size == 0.
        {
            const Shape m0_a{0, 8};
            const Shape m0_b{8, 4};
            const Shape m0_out{0, 4};
            const auto a = make_meta(m0_a, DataType::F32, &dev0, &buf_a, 0, 0);
            const auto b = make_meta(m0_b, DataType::F32, &dev0, &buf_b, 0, 128);
            const auto out = make_meta(m0_out, DataType::F32, &dev0, &buf_a, 0, 0);
            CHECK_NOTHROW(validate_matmul_inputs(a, b, &out, &dev0));
        }
        {
            const Shape k0_a{4, 0};
            const Shape k0_b{0, 5};
            const Shape k0_out{4, 5};
            const auto a = make_meta(k0_a, DataType::F32, &dev0, &buf_a, 0, 0);
            const auto b = make_meta(k0_b, DataType::F32, &dev0, &buf_a, 0, 0);
            const auto out = make_meta(k0_out, DataType::F32, &dev0, &buf_a, 0, 80);
            CHECK_NOTHROW(validate_matmul_inputs(a, b, &out, &dev0));
        }

        // Uninitialized / missing buffer tensors are rejected.
        {
            const auto a = make_meta(shape_a, DataType::F32, &dev0, &buf_a);
            const auto b = make_meta(shape_b, DataType::F32, &dev0, &buf_b);
            const auto uninit = make_meta(shape_a, DataType::F32, &dev0, nullptr, 0, 0, StorageLayout::RowMajor, false);
            CHECK_THROWS_AS(validate_matmul_inputs(uninit, b, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_matmul_inputs(a, uninit, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_matmul_inputs(a, b, &uninit, nullptr), std::invalid_argument);
        }

        // Rank != 2 is rejected for a, b, and out.
        {
            const Shape s1{16};
            const Shape s3{2, 4, 8};
            const auto a = make_meta(shape_a, DataType::F32, &dev0, &buf_a);
            const auto b = make_meta(shape_b, DataType::F32, &dev0, &buf_b);
            const auto a1 = make_meta(s1, DataType::F32, &dev0, &buf_a);
            const auto b3 = make_meta(s3, DataType::F32, &dev0, &buf_b);
            const auto out3 = make_meta(s3, DataType::F32, &dev0, &buf_out);
            CHECK_THROWS_AS(validate_matmul_inputs(a1, b, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_matmul_inputs(a, b3, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_matmul_inputs(a, b, &out3, nullptr), std::invalid_argument);
        }

        // Inner K mismatch and out shape mismatch are rejected.
        {
            const Shape bad_b{36, 19};
            const Shape bad_out{17, 20};
            const auto a = make_meta(shape_a, DataType::F32, &dev0, &buf_a);
            const auto b = make_meta(shape_b, DataType::F32, &dev0, &buf_b);
            const auto b_mismatch = make_meta(bad_b, DataType::F32, &dev0, &buf_b);
            const auto out_mismatch = make_meta(bad_out, DataType::F32, &dev0, &buf_out);
            CHECK_THROWS_AS(validate_matmul_inputs(a, b_mismatch, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_matmul_inputs(a, b, &out_mismatch, nullptr), std::invalid_argument);
        }

        // Dtype mismatches and unsupported dtypes are rejected.
        {
            const auto a_f32 = make_meta(shape_a, DataType::F32, &dev0, &buf_a);
            const auto b_f32 = make_meta(shape_b, DataType::F32, &dev0, &buf_b);
            const auto b_f16 = make_meta(shape_b, DataType::F16, &dev0, &buf_b);
            const auto out_bf16 = make_meta(shape_out, DataType::BF16, &dev0, &buf_out);
            const auto a_i32 = make_meta(shape_a, DataType::I32, &dev0, &buf_a);
            const auto b_i32 = make_meta(shape_b, DataType::I32, &dev0, &buf_b);
            const auto a_q40 = make_meta(shape_a, DataType::Q4_0, &dev0, &buf_a);
            const auto b_q40 = make_meta(shape_b, DataType::Q4_0, &dev0, &buf_b);
            CHECK_THROWS_AS(validate_matmul_inputs(a_f32, b_f16, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_matmul_inputs(a_f32, b_f32, &out_bf16, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_matmul_inputs(a_i32, b_i32, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_matmul_inputs(a_q40, b_q40, nullptr, nullptr), std::invalid_argument);
        }

        // Non-RowMajor layouts are rejected.
        {
            const auto a = make_meta(shape_a, DataType::F32, &dev0, &buf_a);
            const auto b = make_meta(shape_b, DataType::F32, &dev0, &buf_b);
            const auto a_packed = make_meta(shape_a, DataType::F32, &dev0, &buf_a, 0, 64, StorageLayout::OpaquePacked);
            const auto b_packed = make_meta(shape_b, DataType::F32, &dev0, &buf_b, 0, 64, StorageLayout::OpaquePacked);
            const auto out_packed =
                make_meta(shape_out, DataType::F32, &dev0, &buf_out, 0, 64, StorageLayout::OpaquePacked);
            CHECK_THROWS_AS(validate_matmul_inputs(a_packed, b, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_matmul_inputs(a, b_packed, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_matmul_inputs(a, b, &out_packed, nullptr), std::invalid_argument);
        }

        // Device and stream device mismatches are rejected.
        {
            const auto a0 = make_meta(shape_a, DataType::F32, &dev0, &buf_a);
            const auto b0 = make_meta(shape_b, DataType::F32, &dev0, &buf_b);
            const auto b1 = make_meta(shape_b, DataType::F32, &dev1, &buf_b);
            const auto out1 = make_meta(shape_out, DataType::F32, &dev1, &buf_out);
            CHECK_THROWS_AS(validate_matmul_inputs(a0, b1, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_matmul_inputs(a0, b0, &out1, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_matmul_inputs(a0, b0, nullptr, &dev1), std::invalid_argument);
        }

        // Disjoint views inside a single buffer are accepted; overlapping out with a or b is rejected.
        {
            const Shape sq{4, 4};
            const int shared_buf = 99;
            // Disjoint adjacent slices: [0, 64), [64, 128), [128, 192).
            const auto a_view = make_meta(sq, DataType::F32, &dev0, &shared_buf, 0, 64);
            const auto b_view = make_meta(sq, DataType::F32, &dev0, &shared_buf, 64, 64);
            const auto out_disjoint = make_meta(sq, DataType::F32, &dev0, &shared_buf, 128, 64);
            CHECK_NOTHROW(validate_matmul_inputs(a_view, b_view, &out_disjoint, nullptr));

            // Exact overlap with a or b.
            const auto out_same_a = make_meta(sq, DataType::F32, &dev0, &shared_buf, 0, 64);
            const auto out_same_b = make_meta(sq, DataType::F32, &dev0, &shared_buf, 64, 64);
            CHECK_THROWS_AS(validate_matmul_inputs(a_view, b_view, &out_same_a, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_matmul_inputs(a_view, b_view, &out_same_b, nullptr), std::invalid_argument);

            // Partial overlap (tail of a, head of b, and spanning before a).
            const auto out_partial_a = make_meta(sq, DataType::F32, &dev0, &shared_buf, 32, 64);
            const auto out_partial_b = make_meta(sq, DataType::F32, &dev0, &shared_buf, 96, 64);
            const auto a_shifted = make_meta(sq, DataType::F32, &dev0, &shared_buf, 32, 64);
            const auto out_before_a = make_meta(sq, DataType::F32, &dev0, &shared_buf, 0, 64);
            CHECK_THROWS_AS(validate_matmul_inputs(a_view, b_view, &out_partial_a, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_matmul_inputs(a_view, b_view, &out_partial_b, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_matmul_inputs(a_shifted, b_view, &out_before_a, nullptr), std::invalid_argument);
        }
    }

}  // TEST_SUITE("host")

namespace {

std::uint16_t float_to_bf16_bits(float x) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(x);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);
    }
    const std::uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    return static_cast<std::uint16_t>((bits + rounding_bias) >> 16);
}

double bf16_bits_to_double(std::uint16_t h) {
    const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
    return static_cast<double>(std::bit_cast<float>(bits));
}

std::uint16_t float_to_f16_bits(float x) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(x);
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 127;
    const std::uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 128) {
        if (mant != 0u) {
            return static_cast<std::uint16_t>(sign | 0x7E00u | (mant >> 13));
        }
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    if (exp > 15) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    if (exp >= -14) {
        const std::uint32_t half_exp = static_cast<std::uint32_t>(exp + 15);
        constexpr std::uint32_t kRoundBit = 0x00001000u;
        const std::uint32_t rem = mant & 0x00001FFFu;
        std::uint32_t half_mant = mant >> 13;
        if (rem > kRoundBit || (rem == kRoundBit && (half_mant & 1u) != 0u)) {
            ++half_mant;
            if (half_mant == 0x0400u) {
                if (half_exp + 1u >= 31u) {
                    return static_cast<std::uint16_t>(sign | 0x7C00u);
                }
                return static_cast<std::uint16_t>(sign | ((half_exp + 1u) << 10));
            }
        }
        return static_cast<std::uint16_t>(sign | (half_exp << 10) | half_mant);
    }
    if (exp >= -24) {
        const std::uint32_t full_mant = 0x00800000u | mant;
        const std::uint32_t shift = static_cast<std::uint32_t>(-14 - exp + 13);
        const std::uint32_t round_bit = 1u << (shift - 1u);
        const std::uint32_t mask = (1u << shift) - 1u;
        const std::uint32_t rem = full_mant & mask;
        std::uint32_t half_mant = full_mant >> shift;
        if (rem > round_bit || (rem == round_bit && (half_mant & 1u) != 0u)) {
            ++half_mant;
        }
        return static_cast<std::uint16_t>(sign | half_mant);
    }
    return sign;
}

double f16_bits_to_double(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;
    std::uint32_t f32_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            f32_bits = sign;
        } else {
            std::uint32_t m = mant;
            std::int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            f32_bits = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        f32_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f32_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return static_cast<double>(std::bit_cast<float>(f32_bits));
}

float scaled_sample(std::size_t idx, int seed, double scale) {
    const std::int64_t centered =
        static_cast<std::int64_t>((idx * 73u + static_cast<std::size_t>(seed) * 197u) % 2001u) - 1000;
    return static_cast<float>((static_cast<double>(centered) / 1000.0) * scale);
}

std::vector<double> matmul_ref_fp64(
    const std::vector<double>& a, const std::vector<double>& b, std::size_t m, std::size_t n, std::size_t k) {
    std::vector<double> c(m * n, 0.0);
    for (std::size_t row = 0; row < m; ++row) {
        for (std::size_t col = 0; col < n; ++col) {
            double acc = 0.0;
            for (std::size_t p = 0; p < k; ++p) {
                acc += a[row * k + p] * b[p * n + col];
            }
            c[row * n + col] = acc;
        }
    }
    return c;
}

void check_matrix_close(
    const std::vector<double>& got, const std::vector<double>& ref, double atol, double rtol, double max_rel_l2) {
    REQUIRE(got.size() == ref.size());
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double diff = std::abs(got[i] - ref[i]);
        const double tol = atol + rtol * std::abs(ref[i]);
        if (diff > tol) {
            FAIL_CHECK("index " << i << ": got=" << got[i] << " ref=" << ref[i] << " diff=" << diff << " tol=" << tol);
        }
        err_sq += diff * diff;
        ref_sq += ref[i] * ref[i];
    }
    if (ref_sq > 0.0) {
        const double rel_l2 = std::sqrt(err_sq) / std::sqrt(ref_sq);
        CHECK(rel_l2 <= max_rel_l2);
    } else {
        CHECK(err_sq == 0.0);
    }
}

struct MatmulCase {
    std::size_t m;
    std::size_t k;
    std::size_t n;
};

void verify_matmul_f32(amiom::Device& dev, MatmulCase mc) {
    const Shape shape_a{mc.m, mc.k};
    const Shape shape_b{mc.k, mc.n};
    const Shape shape_out{mc.m, mc.n};
    const double scale = (mc.k > 0u) ? (1.0 / std::sqrt(static_cast<double>(mc.k))) : 1.0;

    std::vector<float> h_a(mc.m * mc.k);
    std::vector<float> h_b(mc.k * mc.n);
    std::vector<double> ref_a(mc.m * mc.k);
    std::vector<double> ref_b(mc.k * mc.n);
    for (std::size_t i = 0; i < h_a.size(); ++i) {
        h_a[i] = scaled_sample(i, 1, scale);
        ref_a[i] = static_cast<double>(h_a[i]);
    }
    for (std::size_t i = 0; i < h_b.size(); ++i) {
        h_b[i] = scaled_sample(i, 2, scale);
        ref_b[i] = static_cast<double>(h_b[i]);
    }
    const std::vector<double> ref = matmul_ref_fp64(ref_a, ref_b, mc.m, mc.n, mc.k);

    const amiom::Tensor d_a = amiom::Tensor::from_vector(std::span<const float>{h_a}, shape_a, DataType::F32, dev);
    const amiom::Tensor d_b = amiom::Tensor::from_vector(std::span<const float>{h_b}, shape_b, DataType::F32, dev);

    const amiom::Tensor d_alloc = amiom::ops::matmul(d_a, d_b);
    CHECK(d_alloc.shape() == shape_out);
    CHECK(d_alloc.dtype() == DataType::F32);
    const std::vector<float> got_alloc_f = d_alloc.to_vector<float>();
    std::vector<double> got_alloc(got_alloc_f.begin(), got_alloc_f.end());
    check_matrix_close(got_alloc, ref, 1e-4, 1e-4, 1e-5);

    // Pre-fill preallocated output with a non-zero sentinel to verify K == 0 overwrites with zeros.
    const std::vector<float> sentinel(mc.m * mc.n, -42.5f);
    amiom::Tensor d_out = amiom::Tensor::from_vector(std::span<const float>{sentinel}, shape_out, DataType::F32, dev);
    const std::size_t alloc_before = dev.allocated_bytes();
    amiom::ops::matmul(d_a, d_b, d_out);
    CHECK(dev.allocated_bytes() == alloc_before);
    const std::vector<float> got_pre_f = d_out.to_vector<float>();
    std::vector<double> got_pre(got_pre_f.begin(), got_pre_f.end());
    check_matrix_close(got_pre, ref, 1e-4, 1e-4, 1e-5);
}

void verify_matmul_u16_float(
    amiom::Device& dev,
    MatmulCase mc,
    DataType dt,
    std::uint16_t (*to_bits)(float),
    double (*to_double)(std::uint16_t),
    double atol,
    double rtol,
    double max_rel_l2) {
    const Shape shape_a{mc.m, mc.k};
    const Shape shape_b{mc.k, mc.n};
    const Shape shape_out{mc.m, mc.n};
    const double scale = (mc.k > 0u) ? (1.0 / std::sqrt(static_cast<double>(mc.k))) : 1.0;

    std::vector<std::uint16_t> h_a(mc.m * mc.k);
    std::vector<std::uint16_t> h_b(mc.k * mc.n);
    std::vector<double> ref_a(mc.m * mc.k);
    std::vector<double> ref_b(mc.k * mc.n);
    for (std::size_t i = 0; i < h_a.size(); ++i) {
        h_a[i] = to_bits(scaled_sample(i, 3, scale));
        ref_a[i] = to_double(h_a[i]);
    }
    for (std::size_t i = 0; i < h_b.size(); ++i) {
        h_b[i] = to_bits(scaled_sample(i, 4, scale));
        ref_b[i] = to_double(h_b[i]);
    }
    const std::vector<double> ref = matmul_ref_fp64(ref_a, ref_b, mc.m, mc.n, mc.k);

    const amiom::Tensor d_a = amiom::Tensor::from_vector(std::span<const std::uint16_t>{h_a}, shape_a, dt, dev);
    const amiom::Tensor d_b = amiom::Tensor::from_vector(std::span<const std::uint16_t>{h_b}, shape_b, dt, dev);

    const amiom::Tensor d_alloc = amiom::ops::matmul(d_a, d_b);
    CHECK(d_alloc.shape() == shape_out);
    CHECK(d_alloc.dtype() == dt);
    const std::vector<std::uint16_t> got_alloc_u = d_alloc.to_vector<std::uint16_t>();
    std::vector<double> got_alloc(got_alloc_u.size());
    for (std::size_t i = 0; i < got_alloc_u.size(); ++i) {
        got_alloc[i] = to_double(got_alloc_u[i]);
    }
    check_matrix_close(got_alloc, ref, atol, rtol, max_rel_l2);

    const std::vector<std::uint16_t> sentinel(mc.m * mc.n, to_bits(-7.5f));
    amiom::Tensor d_out = amiom::Tensor::from_vector(std::span<const std::uint16_t>{sentinel}, shape_out, dt, dev);
    const std::size_t alloc_before = dev.allocated_bytes();
    amiom::ops::matmul(d_a, d_b, d_out);
    CHECK(dev.allocated_bytes() == alloc_before);
    const std::vector<std::uint16_t> got_pre_u = d_out.to_vector<std::uint16_t>();
    std::vector<double> got_pre(got_pre_u.size());
    for (std::size_t i = 0; i < got_pre_u.size(); ++i) {
        got_pre[i] = to_double(got_pre_u[i]);
    }
    check_matrix_close(got_pre, ref, atol, rtol, max_rel_l2);
}

std::vector<MatmulCase> default_matmul_cases() {
    return {
        MatmulCase{1, 1, 1},
        MatmulCase{17, 35, 19},
        MatmulCase{64, 256, 48},
        MatmulCase{0, 8, 5},
        MatmulCase{5, 8, 0},
        MatmulCase{17, 0, 19},
    };
}

}  // namespace

TEST_SUITE("device") {
    // Note: first hipBLASLt dispatch per dtype in a process causes ROCm 10.2 amd_comgr to unpack
    // its Tensile .co fatbin into $TMPDIR (8-64 MiB transient scratch per dtype, immediately unlinked).
    TEST_CASE("amiom::ops::matmul matches fp64 reference across shapes for F32") {
        amiom::Device dev(0);
        for (const MatmulCase& mc : default_matmul_cases()) {
            verify_matmul_f32(dev, mc);
        }
    }

    // Disk writes (~36 MiB): ROCm libamd_comgr fatbin/JIT temp files in $TMPDIR on first BF16 hipBLASLt/rocBLAS init.
    TEST_CASE("amiom::ops::matmul matches fp64 reference across shapes for BF16") {
        amiom::Device dev(0);
        for (const MatmulCase& mc : default_matmul_cases()) {
            verify_matmul_u16_float(dev, mc, DataType::BF16, float_to_bf16_bits, bf16_bits_to_double, 2e-2, 1e-2, 1e-2);
        }
    }

    // Disk writes (~32 MiB): ROCm libamd_comgr fatbin/JIT temp files in $TMPDIR on first F16 hipBLASLt/rocBLAS init.
    TEST_CASE("amiom::ops::matmul matches fp64 reference across shapes for F16") {
        amiom::Device dev(0);
        for (const MatmulCase& mc : default_matmul_cases()) {
            verify_matmul_u16_float(dev, mc, DataType::F16, float_to_f16_bits, f16_bits_to_double, 5e-3, 2e-3, 2e-3);
        }
    }

    TEST_CASE("amiom::ops::matmul operates on zero-copy Tensor::view slices without disturbing guards") {
        amiom::Device dev(0);

        constexpr std::size_t kGuardElems = 16;
        constexpr std::size_t kM = 17;
        constexpr std::size_t kK = 23;
        constexpr std::size_t kN = 19;
        constexpr std::size_t kAElems = kM * kK;
        constexpr std::size_t kBElems = kK * kN;
        constexpr std::size_t kOutElems = kM * kN;
        constexpr std::size_t kTotalElems = kGuardElems * 4 + kAElems + kBElems + kOutElems;
        const std::size_t a_off = kGuardElems;
        const std::size_t b_off = a_off + kAElems + kGuardElems;
        const std::size_t out_off = b_off + kBElems + kGuardElems;
        const Shape shape_a{kM, kK};
        const Shape shape_b{kK, kN};
        const Shape shape_out{kM, kN};
        const double scale = 1.0 / std::sqrt(static_cast<double>(kK));

        // F32 views inside a single DeviceBuffer with sentinel guards around each slice.
        {
            constexpr float kSentinel = -9876.5f;
            std::vector<float> backing(kTotalElems, kSentinel);
            std::vector<double> ref_a(kAElems);
            std::vector<double> ref_b(kBElems);
            for (std::size_t i = 0; i < kAElems; ++i) {
                backing[a_off + i] = scaled_sample(i, 11, scale);
                ref_a[i] = static_cast<double>(backing[a_off + i]);
            }
            for (std::size_t i = 0; i < kBElems; ++i) {
                backing[b_off + i] = scaled_sample(i, 12, scale);
                ref_b[i] = static_cast<double>(backing[b_off + i]);
            }
            for (std::size_t i = 0; i < kOutElems; ++i) {
                backing[out_off + i] = 0.0f;
            }
            const std::vector<double> ref = matmul_ref_fp64(ref_a, ref_b, kM, kN, kK);

            const amiom::Tensor parent =
                amiom::Tensor::from_vector(std::span<const float>{backing}, Shape{kTotalElems}, DataType::F32, dev);
            const amiom::Tensor view_a = parent.view(a_off * sizeof(float), shape_a, DataType::F32);
            const amiom::Tensor view_b = parent.view(b_off * sizeof(float), shape_b, DataType::F32);
            amiom::Tensor view_out = parent.view(out_off * sizeof(float), shape_out, DataType::F32);

            const std::size_t alloc_before = dev.allocated_bytes();
            amiom::ops::matmul(view_a, view_b, view_out);
            CHECK(dev.allocated_bytes() == alloc_before);

            const std::vector<float> got_backing = parent.to_vector<float>();
            REQUIRE(got_backing.size() == kTotalElems);

            std::vector<double> got(kOutElems);
            for (std::size_t i = 0; i < kOutElems; ++i) {
                got[i] = static_cast<double>(got_backing[out_off + i]);
            }
            check_matrix_close(got, ref, 1e-4, 1e-4, 1e-5);

            for (std::size_t i = 0; i < kGuardElems; ++i) {
                CHECK(got_backing[i] == kSentinel);
                CHECK(got_backing[a_off + kAElems + i] == kSentinel);
                CHECK(got_backing[b_off + kBElems + i] == kSentinel);
                CHECK(got_backing[out_off + kOutElems + i] == kSentinel);
            }
        }

        // BF16 and F16 views inside a single DeviceBuffer.
        auto check_u16_views = [&](DataType dt,
                                   std::uint16_t (*to_bits)(float),
                                   double (*to_double)(std::uint16_t),
                                   double atol,
                                   double rtol,
                                   double max_rel_l2) {
            constexpr std::uint16_t kSentinelBits = 0xBEEFu;
            std::vector<std::uint16_t> backing(kTotalElems, kSentinelBits);
            std::vector<double> ref_a(kAElems);
            std::vector<double> ref_b(kBElems);
            for (std::size_t i = 0; i < kAElems; ++i) {
                backing[a_off + i] = to_bits(scaled_sample(i, 13, scale));
                ref_a[i] = to_double(backing[a_off + i]);
            }
            for (std::size_t i = 0; i < kBElems; ++i) {
                backing[b_off + i] = to_bits(scaled_sample(i, 14, scale));
                ref_b[i] = to_double(backing[b_off + i]);
            }
            for (std::size_t i = 0; i < kOutElems; ++i) {
                backing[out_off + i] = 0u;
            }
            const std::vector<double> ref = matmul_ref_fp64(ref_a, ref_b, kM, kN, kK);

            const amiom::Tensor parent =
                amiom::Tensor::from_vector(std::span<const std::uint16_t>{backing}, Shape{kTotalElems}, dt, dev);
            const amiom::Tensor view_a = parent.view(a_off * sizeof(std::uint16_t), shape_a, dt);
            const amiom::Tensor view_b = parent.view(b_off * sizeof(std::uint16_t), shape_b, dt);
            amiom::Tensor view_out = parent.view(out_off * sizeof(std::uint16_t), shape_out, dt);

            const std::size_t alloc_before = dev.allocated_bytes();
            amiom::ops::matmul(view_a, view_b, view_out);
            CHECK(dev.allocated_bytes() == alloc_before);

            const std::vector<std::uint16_t> got_backing = parent.to_vector<std::uint16_t>();
            REQUIRE(got_backing.size() == kTotalElems);

            std::vector<double> got(kOutElems);
            for (std::size_t i = 0; i < kOutElems; ++i) {
                got[i] = to_double(got_backing[out_off + i]);
            }
            check_matrix_close(got, ref, atol, rtol, max_rel_l2);

            for (std::size_t i = 0; i < kGuardElems; ++i) {
                CHECK(got_backing[i] == kSentinelBits);
                CHECK(got_backing[a_off + kAElems + i] == kSentinelBits);
                CHECK(got_backing[b_off + kBElems + i] == kSentinelBits);
                CHECK(got_backing[out_off + kOutElems + i] == kSentinelBits);
            }
        };

        check_u16_views(DataType::BF16, float_to_bf16_bits, bf16_bits_to_double, 2e-2, 1e-2, 1e-2);
        check_u16_views(DataType::F16, float_to_f16_bits, f16_bits_to_double, 5e-3, 2e-3, 2e-3);
    }

    TEST_CASE("amiom::ops::matmul preallocated overload captures and replays in amiom::Graph with zero allocations") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);
        constexpr std::size_t kM = 19;
        constexpr std::size_t kK = 37;
        constexpr std::size_t kN = 23;
        const Shape shape_a{kM, kK};
        const Shape shape_b{kK, kN};
        const Shape shape_out{kM, kN};
        const double scale = 1.0 / std::sqrt(static_cast<double>(kK));

        auto run_graph_check_f32 = [&]() {
            amiom::Tensor d_a = amiom::create_device_tensor(shape_a, DataType::F32, dev);
            amiom::Tensor d_b = amiom::create_device_tensor(shape_b, DataType::F32, dev);
            amiom::Tensor d_out = amiom::zeros(shape_out, DataType::F32, dev, &stream);
            stream.synchronize();

            const std::size_t alloc_baseline = dev.allocated_bytes();

            amiom::Graph graph(dev);
            graph.begin_capture(stream);
            amiom::ops::matmul(d_a, d_b, d_out, &stream);
            graph.end_capture(stream);
            CHECK(graph.is_captured());
            CHECK(dev.allocated_bytes() == alloc_baseline);

            for (int round = 1; round <= 2; ++round) {
                std::vector<float> h_a(kM * kK);
                std::vector<float> h_b(kK * kN);
                std::vector<float> h_zero(kM * kN, 0.0f);
                std::vector<double> ref_a(kM * kK);
                std::vector<double> ref_b(kK * kN);
                for (std::size_t i = 0; i < h_a.size(); ++i) {
                    h_a[i] = scaled_sample(i, 20 + round * 2, scale);
                    ref_a[i] = static_cast<double>(h_a[i]);
                }
                for (std::size_t i = 0; i < h_b.size(); ++i) {
                    h_b[i] = scaled_sample(i, 21 + round * 2, scale);
                    ref_b[i] = static_cast<double>(h_b[i]);
                }
                const std::vector<double> ref = matmul_ref_fp64(ref_a, ref_b, kM, kN, kK);

                amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{h_a}), d_a);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{h_b}), d_b);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{h_zero}), d_out);

                graph.replay(stream);
                stream.synchronize();
                CHECK(dev.allocated_bytes() == alloc_baseline);

                const std::vector<float> got_f = d_out.to_vector<float>(&stream);
                std::vector<double> got(got_f.begin(), got_f.end());
                check_matrix_close(got, ref, 1e-4, 1e-4, 1e-5);
            }
        };

        auto run_graph_check_u16 = [&](DataType dt,
                                       std::uint16_t (*to_bits)(float),
                                       double (*to_double)(std::uint16_t),
                                       double atol,
                                       double rtol,
                                       double max_rel_l2) {
            amiom::Tensor d_a = amiom::create_device_tensor(shape_a, dt, dev);
            amiom::Tensor d_b = amiom::create_device_tensor(shape_b, dt, dev);
            amiom::Tensor d_out = amiom::zeros(shape_out, dt, dev, &stream);
            stream.synchronize();

            const std::size_t alloc_baseline = dev.allocated_bytes();

            amiom::Graph graph(dev);
            graph.begin_capture(stream);
            amiom::ops::matmul(d_a, d_b, d_out, &stream);
            graph.end_capture(stream);
            CHECK(graph.is_captured());
            CHECK(dev.allocated_bytes() == alloc_baseline);

            std::vector<std::uint16_t> h_a(kM * kK);
            std::vector<std::uint16_t> h_b(kK * kN);
            std::vector<std::uint16_t> h_zero(kM * kN, 0u);
            std::vector<double> ref_a(kM * kK);
            std::vector<double> ref_b(kK * kN);
            for (std::size_t i = 0; i < h_a.size(); ++i) {
                h_a[i] = to_bits(scaled_sample(i, 31, scale));
                ref_a[i] = to_double(h_a[i]);
            }
            for (std::size_t i = 0; i < h_b.size(); ++i) {
                h_b[i] = to_bits(scaled_sample(i, 32, scale));
                ref_b[i] = to_double(h_b[i]);
            }
            const std::vector<double> ref = matmul_ref_fp64(ref_a, ref_b, kM, kN, kK);

            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{h_a}), d_a);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{h_b}), d_b);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{h_zero}), d_out);

            graph.replay(stream);
            stream.synchronize();
            CHECK(dev.allocated_bytes() == alloc_baseline);

            const std::vector<std::uint16_t> got_u = d_out.to_vector<std::uint16_t>(&stream);
            std::vector<double> got(got_u.size());
            for (std::size_t i = 0; i < got_u.size(); ++i) {
                got[i] = to_double(got_u[i]);
            }
            check_matrix_close(got, ref, atol, rtol, max_rel_l2);
        };

        run_graph_check_f32();
        run_graph_check_u16(DataType::BF16, float_to_bf16_bits, bf16_bits_to_double, 2e-2, 1e-2, 1e-2);
        run_graph_check_u16(DataType::F16, float_to_f16_bits, f16_bits_to_double, 5e-3, 2e-3, 2e-3);
    }

    TEST_CASE("amiom::ops::matmul rejects invalid device tensors and aliasing with std::invalid_argument") {
        amiom::Device dev(0);

        amiom::Tensor a = amiom::create_device_tensor(Shape{4, 8}, DataType::F32, dev);
        amiom::Tensor b = amiom::create_device_tensor(Shape{8, 6}, DataType::F32, dev);
        amiom::Tensor out_ok = amiom::create_device_tensor(Shape{4, 6}, DataType::F32, dev);

        const amiom::Tensor a_1d = amiom::create_device_tensor(Shape{32}, DataType::F32, dev);
        const amiom::Tensor b_3d = amiom::create_device_tensor(Shape{2, 8, 6}, DataType::F32, dev);
        amiom::Tensor out_3d = amiom::create_device_tensor(Shape{1, 4, 6}, DataType::F32, dev);
        const amiom::Tensor b_k_mismatch = amiom::create_device_tensor(Shape{7, 6}, DataType::F32, dev);
        amiom::Tensor out_shape_mismatch = amiom::create_device_tensor(Shape{4, 5}, DataType::F32, dev);
        const amiom::Tensor b_dtype_mismatch = amiom::create_device_tensor(Shape{8, 6}, DataType::F16, dev);
        amiom::Tensor out_dtype_mismatch = amiom::create_device_tensor(Shape{4, 6}, DataType::BF16, dev);
        const amiom::Tensor a_i32 = amiom::create_device_tensor(Shape{4, 8}, DataType::I32, dev);
        const amiom::Tensor b_i32 = amiom::create_device_tensor(Shape{8, 6}, DataType::I32, dev);
        const amiom::Tensor a_q40 = amiom::create_device_tensor(Shape{4, 32}, DataType::Q4_0, dev);
        const amiom::Tensor b_q40 = amiom::create_device_tensor(Shape{32, 32}, DataType::Q4_0, dev);
        const amiom::Tensor a_packed =
            amiom::create_device_tensor(Shape{4, 8}, DataType::F32, dev, StorageLayout::OpaquePacked);
        const amiom::Tensor b_packed =
            amiom::create_device_tensor(Shape{8, 6}, DataType::F32, dev, StorageLayout::OpaquePacked);
        amiom::Tensor out_packed =
            amiom::create_device_tensor(Shape{4, 6}, DataType::F32, dev, StorageLayout::OpaquePacked);
        amiom::Tensor empty;

        // Allocating overload errors.
        CHECK_THROWS_AS((void)amiom::ops::matmul(a_1d, b), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::matmul(a, b_3d), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::matmul(a, b_k_mismatch), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::matmul(a, b_dtype_mismatch), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::matmul(a_i32, b_i32), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::matmul(a_q40, b_q40), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::matmul(a_packed, b), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::matmul(a, b_packed), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::matmul(empty, b), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::matmul(a, empty), std::invalid_argument);

        // Preallocated overload errors.
        CHECK_THROWS_AS(amiom::ops::matmul(a, b, out_3d), std::invalid_argument);
        CHECK_THROWS_AS(amiom::ops::matmul(a, b_k_mismatch, out_ok), std::invalid_argument);
        CHECK_THROWS_AS(amiom::ops::matmul(a, b, out_shape_mismatch), std::invalid_argument);
        CHECK_THROWS_AS(amiom::ops::matmul(a, b, out_dtype_mismatch), std::invalid_argument);
        CHECK_THROWS_AS(amiom::ops::matmul(a, b, out_packed), std::invalid_argument);
        CHECK_THROWS_AS(amiom::ops::matmul(a, b, empty), std::invalid_argument);

        // Exact and partial aliasing of out with a or b throws; a == b (A @ A) is valid.
        amiom::Tensor sq_a = amiom::zeros(Shape{4, 4}, DataType::F32, dev);
        amiom::Tensor sq_b = amiom::zeros(Shape{4, 4}, DataType::F32, dev);
        amiom::Tensor sq_out = amiom::zeros(Shape{4, 4}, DataType::F32, dev);
        CHECK_NOTHROW((void)amiom::ops::matmul(sq_a, sq_a));
        CHECK_NOTHROW(amiom::ops::matmul(sq_a, sq_a, sq_out));
        CHECK_THROWS_AS(amiom::ops::matmul(sq_a, sq_b, sq_a), std::invalid_argument);
        CHECK_THROWS_AS(amiom::ops::matmul(sq_a, sq_b, sq_b), std::invalid_argument);

        const amiom::Tensor shared = amiom::zeros(Shape{48}, DataType::F32, dev);
        const amiom::Tensor v_a = shared.view(0, Shape{4, 4}, DataType::F32);
        const amiom::Tensor v_b = shared.view(16 * sizeof(float), Shape{4, 4}, DataType::F32);
        amiom::Tensor v_out_overlap_a = shared.view(8 * sizeof(float), Shape{4, 4}, DataType::F32);
        amiom::Tensor v_out_overlap_b = shared.view(24 * sizeof(float), Shape{4, 4}, DataType::F32);
        CHECK_THROWS_AS(amiom::ops::matmul(v_a, v_b, v_out_overlap_a), std::invalid_argument);
        CHECK_THROWS_AS(amiom::ops::matmul(v_a, v_b, v_out_overlap_b), std::invalid_argument);
    }

}  // TEST_SUITE("device")
