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
#include "amiom/ops/add.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/add/add_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::detail::AddLaunchConfig;
using amiom::ops::detail::AddTensorMeta;
using amiom::ops::detail::compute_add_launch_config;
using amiom::ops::detail::kAddBlockSize;
using amiom::ops::detail::kMaxAddGridX;
using amiom::ops::detail::validate_add_inputs;

AddTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    return AddTensorMeta{
        .has_buffer = has_buffer,
        .shape = &shape,
        .dtype = dtype,
        .layout = layout,
        .device = device,
    };
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("compute_add_launch_config handles boundary and large counts") {
        CHECK(compute_add_launch_config(0) == AddLaunchConfig{0u, 0u});
        CHECK(compute_add_launch_config(1) == AddLaunchConfig{1u, kAddBlockSize});
        CHECK(compute_add_launch_config(kAddBlockSize - 1) == AddLaunchConfig{1u, kAddBlockSize});
        CHECK(compute_add_launch_config(kAddBlockSize) == AddLaunchConfig{1u, kAddBlockSize});
        CHECK(compute_add_launch_config(kAddBlockSize + 1) == AddLaunchConfig{2u, kAddBlockSize});
        CHECK(compute_add_launch_config(129, 64u) == AddLaunchConfig{3u, 64u});

        const std::size_t max_uncapped = static_cast<std::size_t>(kMaxAddGridX) * kAddBlockSize;
        CHECK(compute_add_launch_config(max_uncapped) == AddLaunchConfig{kMaxAddGridX, kAddBlockSize});
        CHECK(compute_add_launch_config(max_uncapped + 1) == AddLaunchConfig{kMaxAddGridX, kAddBlockSize});
        CHECK(
            compute_add_launch_config(std::numeric_limits<std::size_t>::max()) ==
            AddLaunchConfig{kMaxAddGridX, kAddBlockSize});

        CHECK_THROWS_AS((void)compute_add_launch_config(1, 0u), std::invalid_argument);
        CHECK_THROWS_AS((void)compute_add_launch_config(0, 0u), std::invalid_argument);
    }

    TEST_CASE("validate_add_inputs accepts supported inputs and rejects mismatches") {
        const int dev0 = 0;
        const int dev1 = 1;
        const Shape shape{4, 17};
        const Shape other_shape{4, 18};
        const Shape empty_shape{4, 0, 8};

        for (DataType dt : {DataType::F32, DataType::BF16, DataType::F16}) {
            const auto a = make_meta(shape, dt, &dev0);
            const auto b = make_meta(shape, dt, &dev0);
            const auto out = make_meta(shape, dt, &dev0);
            CHECK_NOTHROW(validate_add_inputs(a, b, nullptr, nullptr));
            CHECK_NOTHROW(validate_add_inputs(a, b, nullptr, &dev0));
            CHECK_NOTHROW(validate_add_inputs(a, b, &out, &dev0));
        }

        // Zero-element tensors with matching valid metadata are accepted.
        {
            const auto a = make_meta(empty_shape, DataType::F32, &dev0);
            const auto b = make_meta(empty_shape, DataType::F32, &dev0);
            const auto out = make_meta(empty_shape, DataType::F32, &dev0);
            CHECK_NOTHROW(validate_add_inputs(a, b, &out, &dev0));
        }

        // Empty/uninitialized tensors without backing buffers are rejected.
        {
            const auto valid = make_meta(shape, DataType::F32, &dev0);
            const auto empty_a = make_meta(shape, DataType::F32, &dev0, StorageLayout::RowMajor, false);
            CHECK_THROWS_AS(validate_add_inputs(empty_a, valid, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_add_inputs(valid, empty_a, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_add_inputs(valid, valid, &empty_a, nullptr), std::invalid_argument);
        }

        // Shape mismatches are rejected.
        {
            const auto a = make_meta(shape, DataType::F32, &dev0);
            const auto b_bad = make_meta(other_shape, DataType::F32, &dev0);
            const auto out_bad = make_meta(other_shape, DataType::F32, &dev0);
            CHECK_THROWS_AS(validate_add_inputs(a, b_bad, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_add_inputs(a, a, &out_bad, nullptr), std::invalid_argument);
        }

        // Dtype mismatches and unsupported dtypes are rejected.
        {
            const auto f32 = make_meta(shape, DataType::F32, &dev0);
            const auto f16 = make_meta(shape, DataType::F16, &dev0);
            const auto i32 = make_meta(shape, DataType::I32, &dev0);
            const auto q40 = make_meta(shape, DataType::Q4_0, &dev0);
            CHECK_THROWS_AS(validate_add_inputs(f32, f16, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_add_inputs(f32, f32, &f16, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_add_inputs(i32, i32, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_add_inputs(q40, q40, nullptr, nullptr), std::invalid_argument);
        }

        // Non-RowMajor layouts are rejected.
        {
            const auto row = make_meta(shape, DataType::F32, &dev0, StorageLayout::RowMajor);
            const auto packed = make_meta(shape, DataType::F32, &dev0, StorageLayout::OpaquePacked);
            CHECK_THROWS_AS(validate_add_inputs(packed, row, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_add_inputs(row, packed, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_add_inputs(row, row, &packed, nullptr), std::invalid_argument);
        }

        // Cross-device tensor and stream mismatches are rejected.
        {
            const auto a0 = make_meta(shape, DataType::F32, &dev0);
            const auto b1 = make_meta(shape, DataType::F32, &dev1);
            const auto out1 = make_meta(shape, DataType::F32, &dev1);
            CHECK_THROWS_AS(validate_add_inputs(a0, b1, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_add_inputs(a0, a0, &out1, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(validate_add_inputs(a0, a0, nullptr, &dev1), std::invalid_argument);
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
                half_mant = 0u;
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

float sample_value(std::size_t idx, int seed) {
    const std::int64_t centered =
        static_cast<std::int64_t>((idx * 37u + static_cast<std::size_t>(seed) * 101u) % 2001u) - 1000;
    return static_cast<float>(centered) * 0.03125f;
}

void check_close(double got, double ref, double atol, double rtol, std::size_t idx) {
    const double diff = std::abs(got - ref);
    const double tol = atol + rtol * std::abs(ref);
    if (diff > tol) {
        FAIL_CHECK("index " << idx << ": got=" << got << " ref=" << ref << " diff=" << diff << " tol=" << tol);
    }
}

void verify_add_f32(amiom::Device& dev, const Shape& shape) {
    const std::size_t n = shape.numel();
    std::vector<float> h_a(n);
    std::vector<float> h_b(n);
    for (std::size_t i = 0; i < n; ++i) {
        h_a[i] = sample_value(i, 1);
        h_b[i] = sample_value(i, 2);
    }

    const amiom::Tensor d_a = amiom::Tensor::from_vector(std::span<const float>{h_a}, shape, DataType::F32, dev);
    const amiom::Tensor d_b = amiom::Tensor::from_vector(std::span<const float>{h_b}, shape, DataType::F32, dev);

    const amiom::Tensor d_alloc = amiom::ops::add(d_a, d_b);
    CHECK(d_alloc.shape() == shape);
    CHECK(d_alloc.dtype() == DataType::F32);
    const std::vector<float> got_alloc = d_alloc.to_vector<float>();
    REQUIRE(got_alloc.size() == n);

    amiom::Tensor d_out = amiom::create_device_tensor(shape, DataType::F32, dev);
    const std::size_t alloc_before = dev.allocated_bytes();
    amiom::ops::add(d_a, d_b, d_out);
    CHECK(dev.allocated_bytes() == alloc_before);
    const std::vector<float> got_pre = d_out.to_vector<float>();
    REQUIRE(got_pre.size() == n);

    for (std::size_t i = 0; i < n; ++i) {
        const double ref = static_cast<double>(h_a[i]) + static_cast<double>(h_b[i]);
        check_close(static_cast<double>(got_alloc[i]), ref, 1e-6, 1e-6, i);
        check_close(static_cast<double>(got_pre[i]), ref, 1e-6, 1e-6, i);
    }
}

void verify_add_u16_float(
    amiom::Device& dev,
    const Shape& shape,
    DataType dt,
    std::uint16_t (*to_bits)(float),
    double (*to_double)(std::uint16_t),
    double atol,
    double rtol) {
    const std::size_t n = shape.numel();
    std::vector<std::uint16_t> h_a(n);
    std::vector<std::uint16_t> h_b(n);
    for (std::size_t i = 0; i < n; ++i) {
        h_a[i] = to_bits(sample_value(i, 3));
        h_b[i] = to_bits(sample_value(i, 4));
    }

    const amiom::Tensor d_a = amiom::Tensor::from_vector(std::span<const std::uint16_t>{h_a}, shape, dt, dev);
    const amiom::Tensor d_b = amiom::Tensor::from_vector(std::span<const std::uint16_t>{h_b}, shape, dt, dev);

    const amiom::Tensor d_alloc = amiom::ops::add(d_a, d_b);
    CHECK(d_alloc.shape() == shape);
    CHECK(d_alloc.dtype() == dt);
    const std::vector<std::uint16_t> got_alloc = d_alloc.to_vector<std::uint16_t>();
    REQUIRE(got_alloc.size() == n);

    amiom::Tensor d_out = amiom::create_device_tensor(shape, dt, dev);
    const std::size_t alloc_before = dev.allocated_bytes();
    amiom::ops::add(d_a, d_b, d_out);
    CHECK(dev.allocated_bytes() == alloc_before);
    const std::vector<std::uint16_t> got_pre = d_out.to_vector<std::uint16_t>();
    REQUIRE(got_pre.size() == n);

    for (std::size_t i = 0; i < n; ++i) {
        const double ref = to_double(h_a[i]) + to_double(h_b[i]);
        check_close(to_double(got_alloc[i]), ref, atol, rtol, i);
        check_close(to_double(got_pre[i]), ref, atol, rtol, i);
    }
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("amiom::ops::add matches fp64 reference across F32, BF16, F16 and shapes") {
        amiom::Device dev(0);
        const std::vector<Shape> shapes = {
            Shape{1},
            Shape{257},
            Shape{37, 131},
            Shape{4, 17, 65},
            Shape{0},
            Shape{4, 0, 8},
        };

        for (const Shape& shape : shapes) {
            verify_add_f32(dev, shape);
            verify_add_u16_float(dev, shape, DataType::BF16, float_to_bf16_bits, bf16_bits_to_double, 1e-3, 1e-2);
            verify_add_u16_float(dev, shape, DataType::F16, float_to_f16_bits, f16_bits_to_double, 1e-3, 2e-3);
        }
    }

    TEST_CASE("amiom::ops::add operates on zero-copy Tensor::view slices without disturbing guards") {
        amiom::Device dev(0);

        constexpr std::size_t kGuardElems = 16;
        constexpr std::size_t kSliceElems = 73;
        constexpr std::size_t kTotalElems = kGuardElems * 4 + kSliceElems * 3;
        const Shape view_shape{73};

        // F32 views inside a single DeviceBuffer with sentinel guards around each slice.
        {
            constexpr float kSentinel = -9876.5f;
            std::vector<float> backing(kTotalElems, kSentinel);
            const std::size_t a_off = kGuardElems;
            const std::size_t b_off = kGuardElems * 2 + kSliceElems;
            const std::size_t out_off = kGuardElems * 3 + kSliceElems * 2;
            for (std::size_t i = 0; i < kSliceElems; ++i) {
                backing[a_off + i] = sample_value(i, 11);
                backing[b_off + i] = sample_value(i, 12);
                backing[out_off + i] = 0.0f;
            }

            const amiom::Tensor parent =
                amiom::Tensor::from_vector(std::span<const float>{backing}, Shape{kTotalElems}, DataType::F32, dev);
            const amiom::Tensor view_a = parent.view(a_off * sizeof(float), view_shape, DataType::F32);
            const amiom::Tensor view_b = parent.view(b_off * sizeof(float), view_shape, DataType::F32);
            amiom::Tensor view_out = parent.view(out_off * sizeof(float), view_shape, DataType::F32);

            const std::size_t alloc_before = dev.allocated_bytes();
            amiom::ops::add(view_a, view_b, view_out);
            CHECK(dev.allocated_bytes() == alloc_before);

            const std::vector<float> got_backing = parent.to_vector<float>();
            REQUIRE(got_backing.size() == kTotalElems);

            for (std::size_t i = 0; i < kSliceElems; ++i) {
                const double ref = static_cast<double>(backing[a_off + i]) + static_cast<double>(backing[b_off + i]);
                check_close(static_cast<double>(got_backing[out_off + i]), ref, 1e-6, 1e-6, i);
            }
            // Verify all guard elements remain untouched.
            for (std::size_t i = 0; i < kGuardElems; ++i) {
                CHECK(got_backing[i] == kSentinel);
                CHECK(got_backing[a_off + kSliceElems + i] == kSentinel);
                CHECK(got_backing[b_off + kSliceElems + i] == kSentinel);
                CHECK(got_backing[out_off + kSliceElems + i] == kSentinel);
            }
        }

        // BF16 and F16 views inside a single DeviceBuffer.
        auto check_u16_views = [&](DataType dt,
                                   std::uint16_t (*to_bits)(float),
                                   double (*to_double)(std::uint16_t),
                                   double atol,
                                   double rtol) {
            constexpr std::uint16_t kSentinelBits = 0xBEEFu;
            std::vector<std::uint16_t> backing(kTotalElems, kSentinelBits);
            const std::size_t a_off = kGuardElems;
            const std::size_t b_off = kGuardElems * 2 + kSliceElems;
            const std::size_t out_off = kGuardElems * 3 + kSliceElems * 2;
            for (std::size_t i = 0; i < kSliceElems; ++i) {
                backing[a_off + i] = to_bits(sample_value(i, 13));
                backing[b_off + i] = to_bits(sample_value(i, 14));
                backing[out_off + i] = 0u;
            }

            const amiom::Tensor parent =
                amiom::Tensor::from_vector(std::span<const std::uint16_t>{backing}, Shape{kTotalElems}, dt, dev);
            const amiom::Tensor view_a = parent.view(a_off * sizeof(std::uint16_t), view_shape, dt);
            const amiom::Tensor view_b = parent.view(b_off * sizeof(std::uint16_t), view_shape, dt);
            amiom::Tensor view_out = parent.view(out_off * sizeof(std::uint16_t), view_shape, dt);

            const std::size_t alloc_before = dev.allocated_bytes();
            amiom::ops::add(view_a, view_b, view_out);
            CHECK(dev.allocated_bytes() == alloc_before);

            const std::vector<std::uint16_t> got_backing = parent.to_vector<std::uint16_t>();
            REQUIRE(got_backing.size() == kTotalElems);

            for (std::size_t i = 0; i < kSliceElems; ++i) {
                const double ref = to_double(backing[a_off + i]) + to_double(backing[b_off + i]);
                check_close(to_double(got_backing[out_off + i]), ref, atol, rtol, i);
            }
            for (std::size_t i = 0; i < kGuardElems; ++i) {
                CHECK(got_backing[i] == kSentinelBits);
                CHECK(got_backing[a_off + kSliceElems + i] == kSentinelBits);
                CHECK(got_backing[b_off + kSliceElems + i] == kSentinelBits);
                CHECK(got_backing[out_off + kSliceElems + i] == kSentinelBits);
            }
        };

        check_u16_views(DataType::BF16, float_to_bf16_bits, bf16_bits_to_double, 1e-3, 1e-2);
        check_u16_views(DataType::F16, float_to_f16_bits, f16_bits_to_double, 1e-3, 2e-3);
    }

    TEST_CASE("amiom::ops::add preallocated overload captures and replays in amiom::Graph with zero allocations") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);
        const Shape shape{19, 31};
        const std::size_t n = shape.numel();

        auto run_graph_check_f32 = [&]() {
            amiom::Tensor d_a = amiom::create_device_tensor(shape, DataType::F32, dev);
            amiom::Tensor d_b = amiom::create_device_tensor(shape, DataType::F32, dev);
            amiom::Tensor d_out = amiom::zeros(shape, DataType::F32, dev, &stream);
            stream.synchronize();

            const std::size_t alloc_baseline = dev.allocated_bytes();

            amiom::Graph graph(dev);
            graph.begin_capture(stream);
            amiom::ops::add(d_a, d_b, d_out, &stream);
            graph.end_capture(stream);
            CHECK(graph.is_captured());
            CHECK(dev.allocated_bytes() == alloc_baseline);

            for (int round = 1; round <= 2; ++round) {
                std::vector<float> h_a(n);
                std::vector<float> h_b(n);
                std::vector<float> h_zero(n, 0.0f);
                for (std::size_t i = 0; i < n; ++i) {
                    h_a[i] = sample_value(i, 20 + round * 2);
                    h_b[i] = sample_value(i, 21 + round * 2);
                }
                amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{h_a}), d_a);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{h_b}), d_b);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{h_zero}), d_out);

                graph.replay(stream);
                stream.synchronize();
                CHECK(dev.allocated_bytes() == alloc_baseline);

                const std::vector<float> got = d_out.to_vector<float>(&stream);
                REQUIRE(got.size() == n);
                for (std::size_t i = 0; i < n; ++i) {
                    const double ref = static_cast<double>(h_a[i]) + static_cast<double>(h_b[i]);
                    check_close(static_cast<double>(got[i]), ref, 1e-6, 1e-6, i);
                }
            }
        };

        auto run_graph_check_u16 = [&](DataType dt,
                                       std::uint16_t (*to_bits)(float),
                                       double (*to_double)(std::uint16_t),
                                       double atol,
                                       double rtol) {
            amiom::Tensor d_a = amiom::create_device_tensor(shape, dt, dev);
            amiom::Tensor d_b = amiom::create_device_tensor(shape, dt, dev);
            amiom::Tensor d_out = amiom::zeros(shape, dt, dev, &stream);
            stream.synchronize();

            const std::size_t alloc_baseline = dev.allocated_bytes();

            amiom::Graph graph(dev);
            graph.begin_capture(stream);
            amiom::ops::add(d_a, d_b, d_out, &stream);
            graph.end_capture(stream);
            CHECK(graph.is_captured());
            CHECK(dev.allocated_bytes() == alloc_baseline);

            std::vector<std::uint16_t> h_a(n);
            std::vector<std::uint16_t> h_b(n);
            std::vector<std::uint16_t> h_zero(n, 0u);
            for (std::size_t i = 0; i < n; ++i) {
                h_a[i] = to_bits(sample_value(i, 31));
                h_b[i] = to_bits(sample_value(i, 32));
            }
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{h_a}), d_a);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{h_b}), d_b);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{h_zero}), d_out);

            graph.replay(stream);
            stream.synchronize();
            CHECK(dev.allocated_bytes() == alloc_baseline);

            const std::vector<std::uint16_t> got = d_out.to_vector<std::uint16_t>(&stream);
            REQUIRE(got.size() == n);
            for (std::size_t i = 0; i < n; ++i) {
                const double ref = to_double(h_a[i]) + to_double(h_b[i]);
                check_close(to_double(got[i]), ref, atol, rtol, i);
            }
        };

        run_graph_check_f32();
        run_graph_check_u16(DataType::BF16, float_to_bf16_bits, bf16_bits_to_double, 1e-3, 1e-2);
        run_graph_check_u16(DataType::F16, float_to_f16_bits, f16_bits_to_double, 1e-3, 2e-3);
    }

    TEST_CASE("amiom::ops::add rejects invalid device tensors with std::invalid_argument") {
        amiom::Device dev(0);

        const amiom::Tensor a = amiom::create_device_tensor(Shape{4, 32}, DataType::F32, dev);
        const amiom::Tensor b_shape = amiom::create_device_tensor(Shape{4, 16}, DataType::F32, dev);
        const amiom::Tensor b_dtype = amiom::create_device_tensor(Shape{4, 32}, DataType::F16, dev);
        const amiom::Tensor a_i32 = amiom::create_device_tensor(Shape{4, 32}, DataType::I32, dev);
        const amiom::Tensor b_i32 = amiom::create_device_tensor(Shape{4, 32}, DataType::I32, dev);
        const amiom::Tensor a_q40 = amiom::create_device_tensor(Shape{4, 32}, DataType::Q4_0, dev);
        const amiom::Tensor b_q40 = amiom::create_device_tensor(Shape{4, 32}, DataType::Q4_0, dev);
        const amiom::Tensor packed =
            amiom::create_device_tensor(Shape{4, 32}, DataType::F32, dev, StorageLayout::OpaquePacked);
        amiom::Tensor out_ok = amiom::create_device_tensor(Shape{4, 32}, DataType::F32, dev);
        amiom::Tensor out_bad_shape = amiom::create_device_tensor(Shape{4, 16}, DataType::F32, dev);
        amiom::Tensor out_bad_dtype = amiom::create_device_tensor(Shape{4, 32}, DataType::BF16, dev);
        amiom::Tensor out_packed =
            amiom::create_device_tensor(Shape{4, 32}, DataType::F32, dev, StorageLayout::OpaquePacked);
        amiom::Tensor empty;

        // Allocating overload errors.
        CHECK_THROWS_AS((void)amiom::ops::add(a, b_shape), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::add(a, b_dtype), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::add(a_i32, b_i32), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::add(a_q40, b_q40), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::add(packed, a), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::add(a, packed), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::add(empty, a), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::add(a, empty), std::invalid_argument);

        // Preallocated overload errors.
        CHECK_THROWS_AS(amiom::ops::add(a, b_shape, out_ok), std::invalid_argument);
        CHECK_THROWS_AS(amiom::ops::add(a, a, out_bad_shape), std::invalid_argument);
        CHECK_THROWS_AS(amiom::ops::add(a, a, out_bad_dtype), std::invalid_argument);
        CHECK_THROWS_AS(amiom::ops::add(a, a, out_packed), std::invalid_argument);
        CHECK_THROWS_AS(amiom::ops::add(a, a, empty), std::invalid_argument);
    }

}  // TEST_SUITE("device")
