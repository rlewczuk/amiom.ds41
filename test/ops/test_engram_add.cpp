// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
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
#include "amiom/ops/engram_add.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/engram_add/engram_add_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::EngramAddParams;
using amiom::ops::kEngramAddDefaultEps;
using amiom::ops::kEngramAddDefaultGateEps;
using amiom::ops::detail::compute_engram_add_launch_config;
using amiom::ops::detail::EngramAddDims;
using amiom::ops::detail::EngramAddLaunchConfig;
using amiom::ops::detail::EngramAddTensorMeta;
using amiom::ops::detail::EngramMaskKind;
using amiom::ops::detail::kEngramAddBlockSize;
using amiom::ops::detail::kMaxEngramAddGridDim;
using amiom::ops::detail::validate_engram_add_inputs;

EngramAddTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer,
    std::size_t byte_offset = 0u,
    std::size_t byte_size = 0u,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    const std::size_t bytes = (byte_size != 0u) ? byte_size : amiom::byte_size(dtype, shape);
    return EngramAddTensorMeta{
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

float det_value(std::size_t idx, std::uint64_t seed) noexcept {
    std::uint64_t z = (static_cast<std::uint64_t>(idx) + 1u) * 0x9e3779b97f4a7c15ull ^ seed;
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
    z = z ^ (z >> 31u);
    const double u = static_cast<double>(z >> 11u) * (1.0 / 9007199254740992.0);
    return static_cast<float>(u * 3.0 - 1.5);
}

std::uint16_t float_to_bf16_bits(float x) noexcept {
    std::uint32_t u = std::bit_cast<std::uint32_t>(x);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return static_cast<std::uint16_t>((u >> 16u) | 0x0040u);
    }
    const std::uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(u >> 16u);
}

double bf16_bits_to_double(std::uint16_t bits) noexcept {
    return static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16u));
}

amiom::Tensor make_input_tensor(
    std::size_t count,
    const Shape& shape,
    DataType dtype,
    std::uint64_t seed,
    amiom::Device& dev,
    std::vector<double>& out_f64) {
    out_f64.resize(count);
    if (dtype == DataType::BF16) {
        std::vector<std::uint16_t> h(count);
        for (std::size_t i = 0; i < count; ++i) {
            h[i] = float_to_bf16_bits(det_value(i, seed));
            out_f64[i] = bf16_bits_to_double(h[i]);
        }
        return amiom::Tensor::from_vector(std::span<const std::uint16_t>{h}, shape, DataType::BF16, dev);
    }
    std::vector<float> h(count);
    for (std::size_t i = 0; i < count; ++i) {
        h[i] = det_value(i, seed);
        out_f64[i] = static_cast<double>(h[i]);
    }
    return amiom::Tensor::from_vector(std::span<const float>{h}, shape, DataType::F32, dev);
}

std::vector<double> ref_engram_add_fp64(
    std::span<const float> streams,
    std::span<const double> kv,
    std::span<const double> q_weight,
    std::span<const double> k_weight,
    std::span<const std::uint8_t> masked_rows,
    std::size_t rows,
    std::size_t stream_count,
    std::size_t dim,
    EngramAddParams params) {
    std::vector<double> out(rows * stream_count * dim, 0.0);
    const std::size_t kv_stride = (stream_count + 1u) * dim;
    const double inv_dim = 1.0 / static_cast<double>(dim);
    const double inv_sqrt_dim = 1.0 / std::sqrt(static_cast<double>(dim));
    const double eps = static_cast<double>(params.eps);
    const double gate_eps = static_cast<double>(params.gate_eps);

    for (std::size_t r = 0; r < rows; ++r) {
        const bool is_masked = !masked_rows.empty() && (masked_rows[r] != 0u);
        const double* v_row = kv.data() + r * kv_stride + stream_count * dim;
        for (std::size_t s = 0; s < stream_count; ++s) {
            const float* h_row = streams.data() + (r * stream_count + s) * dim;
            double* o_row = out.data() + (r * stream_count + s) * dim;
            if (is_masked) {
                for (std::size_t d = 0; d < dim; ++d) {
                    o_row[d] = static_cast<double>(h_row[d]);
                }
                continue;
            }
            const double* k_row = kv.data() + r * kv_stride + s * dim;
            const double* qw_row = q_weight.data() + s * dim;
            const double* kw_row = k_weight.data() + s * dim;
            double sum_h2 = 0.0;
            double sum_k2 = 0.0;
            double sum_dot = 0.0;
            for (std::size_t d = 0; d < dim; ++d) {
                const double hv = static_cast<double>(h_row[d]);
                const double kv_d = k_row[d];
                sum_h2 += hv * hv;
                sum_k2 += kv_d * kv_d;
                sum_dot += hv * qw_row[d] * kw_row[d] * kv_d;
            }
            const double rstd = (1.0 / std::sqrt(sum_h2 * inv_dim + eps)) * (1.0 / std::sqrt(sum_k2 * inv_dim + eps));
            const double dot = sum_dot * rstd * inv_sqrt_dim;
            const double t = std::copysign(std::sqrt(std::max(std::abs(dot), gate_eps)), dot);
            const double gate = 1.0 / (1.0 + std::exp(-t));
            for (std::size_t d = 0; d < dim; ++d) {
                o_row[d] = static_cast<double>(h_row[d]) + gate * v_row[d];
            }
        }
    }
    return out;
}

double rel_l2(std::span<const float> got, std::span<const double> ref) {
    REQUIRE(got.size() == ref.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        CHECK(std::isfinite(got[i]));
        const double diff = static_cast<double>(got[i]) - ref[i];
        num += diff * diff;
        den += ref[i] * ref[i];
    }
    if (den == 0.0) {
        return std::sqrt(num);
    }
    return std::sqrt(num / den);
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("engram_add public defaults match DeepSeek-V4.1-Flash contract") {
        const EngramAddParams defaults{};
        CHECK(kEngramAddDefaultEps == 1e-20f);
        CHECK(kEngramAddDefaultGateEps == 1e-6f);
        CHECK(defaults.eps == 1e-20f);
        CHECK(defaults.gate_eps == 1e-6f);
    }

    TEST_CASE("compute_engram_add_launch_config handles zero dims, vectorization, and grid caps") {
        CHECK(compute_engram_add_launch_config(0u, 4u, 5120u, true) == EngramAddLaunchConfig{0u, 0u, 0u, false});
        CHECK(compute_engram_add_launch_config(8u, 0u, 5120u, true) == EngramAddLaunchConfig{0u, 0u, 0u, false});
        CHECK(compute_engram_add_launch_config(8u, 4u, 0u, true) == EngramAddLaunchConfig{0u, 0u, 0u, false});

        // Primary DS4.1 geometry: S = 4, D = 5120.
        CHECK(
            compute_engram_add_launch_config(1u, 4u, 5120u, true) ==
            EngramAddLaunchConfig{4u, 1u, kEngramAddBlockSize, true});
        CHECK(
            compute_engram_add_launch_config(32u, 4u, 64u, true) ==
            EngramAddLaunchConfig{4u, 32u, kEngramAddBlockSize, true});

        // Scalar fallback for odd D or unaligned view pointers.
        CHECK(
            compute_engram_add_launch_config(7u, 4u, 313u, true) ==
            EngramAddLaunchConfig{4u, 7u, kEngramAddBlockSize, false});
        CHECK(
            compute_engram_add_launch_config(7u, 4u, 1u, true) ==
            EngramAddLaunchConfig{4u, 7u, kEngramAddBlockSize, false});
        CHECK(
            compute_engram_add_launch_config(7u, 4u, 5120u, false) ==
            EngramAddLaunchConfig{4u, 7u, kEngramAddBlockSize, false});

        // Grid caps at 65535 on both axes.
        CHECK(
            compute_engram_add_launch_config(static_cast<std::size_t>(kMaxEngramAddGridDim) + 10u, 4u, 64u, true) ==
            EngramAddLaunchConfig{4u, kMaxEngramAddGridDim, kEngramAddBlockSize, true});
        CHECK(
            compute_engram_add_launch_config(
                std::numeric_limits<std::size_t>::max(), std::numeric_limits<std::size_t>::max(), 64u, true) ==
            EngramAddLaunchConfig{kMaxEngramAddGridDim, kMaxEngramAddGridDim, kEngramAddBlockSize, true});
    }

    TEST_CASE("validate_engram_add_inputs accepts valid shapes, dtypes, masks, and zero rows") {
        const int dev0 = 0;
        const int b_streams = 0;
        const int b_kv = 0;
        const int b_qw = 0;
        const int b_kw = 0;
        const int b_out = 0;
        const int b_mask = 0;

        // Primary DS4.1 shape [7, 4, 5120] with BF16 kv/weights and no mask.
        {
            const Shape s_shape{7, 4, 5120};
            const Shape kv_shape{7, 25600};
            const Shape w_shape{4, 5120};
            const EngramAddDims dims = validate_engram_add_inputs(
                make_meta(s_shape, DataType::F32, &dev0, &b_streams),
                make_meta(kv_shape, DataType::BF16, &dev0, &b_kv),
                make_meta(w_shape, DataType::BF16, &dev0, &b_qw),
                make_meta(w_shape, DataType::BF16, &dev0, &b_kw),
                nullptr,
                nullptr,
                EngramAddParams{},
                &dev0);
            CHECK(dims == EngramAddDims{7u, 4u, 5120u, EngramMaskKind::None});
        }

        // Mixed BF16/F32 independent dtypes, S=1, D=1, zero eps/gate_eps, and I32/U8/BOOL masks.
        {
            const Shape s_shape{3, 1, 1};
            const Shape kv_shape{3, 2};
            const Shape w_shape{1, 1};
            const Shape m_shape{3};
            const EngramAddParams zero_eps{.eps = 0.0f, .gate_eps = 0.0f};
            const EngramAddTensorMeta out = make_meta(s_shape, DataType::F32, &dev0, &b_out);

            const struct MaskCase {
                DataType dtype;
                EngramMaskKind expected;
            } mask_cases[] = {
                {DataType::I32, EngramMaskKind::I32},
                {DataType::U8, EngramMaskKind::U8},
                {DataType::BOOL, EngramMaskKind::Bool},
            };
            for (const MaskCase& mc : mask_cases) {
                const EngramAddTensorMeta mask = make_meta(m_shape, mc.dtype, &dev0, &b_mask);
                const EngramAddDims dims = validate_engram_add_inputs(
                    make_meta(s_shape, DataType::F32, &dev0, &b_streams),
                    make_meta(kv_shape, DataType::F32, &dev0, &b_kv),
                    make_meta(w_shape, DataType::BF16, &dev0, &b_qw),
                    make_meta(w_shape, DataType::F32, &dev0, &b_kw),
                    &out,
                    &mask,
                    zero_eps,
                    nullptr);
                CHECK(dims == EngramAddDims{3u, 1u, 1u, mc.expected});
            }
        }

        // R == 0 is a valid no-op.
        {
            const Shape s_shape{0, 4, 64};
            const Shape kv_shape{0, 320};
            const Shape w_shape{4, 64};
            const Shape m_shape{0};
            const EngramAddTensorMeta out = make_meta(s_shape, DataType::F32, &dev0, &b_out);
            const EngramAddTensorMeta mask = make_meta(m_shape, DataType::I32, &dev0, &b_mask);
            const EngramAddDims dims = validate_engram_add_inputs(
                make_meta(s_shape, DataType::F32, &dev0, &b_streams),
                make_meta(kv_shape, DataType::BF16, &dev0, &b_kv),
                make_meta(w_shape, DataType::F32, &dev0, &b_qw),
                make_meta(w_shape, DataType::BF16, &dev0, &b_kw),
                &out,
                &mask,
                EngramAddParams{},
                &dev0);
            CHECK(dims == EngramAddDims{0u, 4u, 64u, EngramMaskKind::I32});
        }
    }

    TEST_CASE("validate_engram_add_inputs rejects bad initialization, layout, shapes, dtypes, params, and devices") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int b0 = 0;
        const int b1 = 0;
        const int b2 = 0;
        const int b3 = 0;
        const int b4 = 0;
        const int b5 = 0;

        const Shape s_shape{4, 4, 64};
        const Shape kv_shape{4, 320};
        const Shape w_shape{4, 64};
        const Shape m_shape{4};

        const EngramAddTensorMeta streams = make_meta(s_shape, DataType::F32, &dev0, &b0);
        const EngramAddTensorMeta kv = make_meta(kv_shape, DataType::BF16, &dev0, &b1);
        const EngramAddTensorMeta qw = make_meta(w_shape, DataType::BF16, &dev0, &b2);
        const EngramAddTensorMeta kw = make_meta(w_shape, DataType::BF16, &dev0, &b3);
        const EngramAddTensorMeta out = make_meta(s_shape, DataType::F32, &dev0, &b4);
        const EngramAddTensorMeta mask = make_meta(m_shape, DataType::I32, &dev0, &b5);

        // Uninitialized tensors.
        {
            EngramAddTensorMeta bad = streams;
            bad.has_buffer = false;
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(bad, kv, qw, kw, &out, &mask, EngramAddParams{}, &dev0),
                std::invalid_argument);
            EngramAddTensorMeta bad_out = out;
            bad_out.has_buffer = false;
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, qw, kw, &bad_out, &mask, EngramAddParams{}, &dev0),
                std::invalid_argument);
            EngramAddTensorMeta bad_mask = mask;
            bad_mask.has_buffer = false;
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, qw, kw, &out, &bad_mask, EngramAddParams{}, &dev0),
                std::invalid_argument);
        }

        // Non-RowMajor layouts.
        {
            EngramAddTensorMeta packed_s = streams;
            packed_s.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(packed_s, kv, qw, kw, &out, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            EngramAddTensorMeta packed_kv = kv;
            packed_kv.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, packed_kv, qw, kw, &out, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            EngramAddTensorMeta packed_qw = qw;
            packed_qw.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, packed_qw, kw, &out, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            EngramAddTensorMeta packed_kw = kw;
            packed_kw.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, qw, packed_kw, &out, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            EngramAddTensorMeta packed_out = out;
            packed_out.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, qw, kw, &packed_out, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            EngramAddTensorMeta packed_mask = mask;
            packed_mask.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, qw, kw, &out, &packed_mask, EngramAddParams{}, &dev0),
                std::invalid_argument);
        }

        // Invalid dtypes.
        {
            const EngramAddTensorMeta bf16_s = make_meta(s_shape, DataType::BF16, &dev0, &b0);
            const EngramAddTensorMeta bf16_out = make_meta(s_shape, DataType::BF16, &dev0, &b4);
            const EngramAddTensorMeta f16_kv = make_meta(kv_shape, DataType::F16, &dev0, &b1);
            const EngramAddTensorMeta f16_qw = make_meta(w_shape, DataType::F16, &dev0, &b2);
            const EngramAddTensorMeta i32_kw = make_meta(w_shape, DataType::I32, &dev0, &b3);
            const EngramAddTensorMeta f32_mask = make_meta(m_shape, DataType::F32, &dev0, &b5);
            const EngramAddTensorMeta i8_mask = make_meta(m_shape, DataType::I8, &dev0, &b5);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(bf16_s, kv, qw, kw, &out, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, qw, kw, &bf16_out, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, f16_kv, qw, kw, &out, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, f16_qw, kw, &out, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, qw, i32_kw, &out, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, qw, kw, &out, &f32_mask, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, qw, kw, &out, &i8_mask, EngramAddParams{}, &dev0),
                std::invalid_argument);
        }

        // Invalid shapes, zero S/D, and (S + 1) * D overflow.
        {
            const Shape bad_rank2{4, 64};
            const Shape bad_rank4{1, 4, 4, 64};
            const Shape zero_s{4, 0, 64};
            const Shape zero_d{4, 4, 0};
            const Shape bad_kv_cols{4, 256};
            const Shape bad_kv_rows{3, 320};
            const Shape bad_w{4, 32};
            const Shape bad_out{4, 4, 32};
            const Shape bad_mask_rows{5};
            const Shape bad_mask_rank{4, 1};
            const Shape overflow_s{1, std::numeric_limits<std::size_t>::max(), 2};
            const Shape overflow_mul{1, std::numeric_limits<std::size_t>::max() / 2u, 4};

            const EngramAddTensorMeta s_r2 = make_meta(bad_rank2, DataType::F32, &dev0, &b0);
            const EngramAddTensorMeta s_r4 = make_meta(bad_rank4, DataType::F32, &dev0, &b0);
            const EngramAddTensorMeta s_zs = make_meta(zero_s, DataType::F32, &dev0, &b0);
            const EngramAddTensorMeta s_zd = make_meta(zero_d, DataType::F32, &dev0, &b0);
            const EngramAddTensorMeta kv_bc = make_meta(bad_kv_cols, DataType::BF16, &dev0, &b1);
            const EngramAddTensorMeta kv_br = make_meta(bad_kv_rows, DataType::BF16, &dev0, &b1);
            const EngramAddTensorMeta w_bad = make_meta(bad_w, DataType::BF16, &dev0, &b2);
            const EngramAddTensorMeta o_bad = make_meta(bad_out, DataType::F32, &dev0, &b4);
            const EngramAddTensorMeta m_br = make_meta(bad_mask_rows, DataType::I32, &dev0, &b5);
            const EngramAddTensorMeta m_rk = make_meta(bad_mask_rank, DataType::I32, &dev0, &b5);
            const EngramAddTensorMeta s_ov1 = make_meta(overflow_s, DataType::F32, &dev0, &b0, 0u, 64u);
            const EngramAddTensorMeta s_ov2 = make_meta(overflow_mul, DataType::F32, &dev0, &b0, 0u, 64u);

            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(s_r2, kv, qw, kw, nullptr, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(s_r4, kv, qw, kw, nullptr, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(s_zs, kv, qw, kw, nullptr, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(s_zd, kv, qw, kw, nullptr, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv_bc, qw, kw, nullptr, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv_br, qw, kw, nullptr, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, w_bad, kw, nullptr, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, qw, w_bad, nullptr, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, qw, kw, &o_bad, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, qw, kw, &out, &m_br, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, qw, kw, &out, &m_rk, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(s_ov1, kv, qw, kw, nullptr, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(s_ov2, kv, qw, kw, nullptr, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
        }

        // Invalid params: negative, NaN, inf.
        {
            const float nan_f = std::numeric_limits<float>::quiet_NaN();
            const float inf_f = std::numeric_limits<float>::infinity();
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(
                    streams, kv, qw, kw, nullptr, nullptr, EngramAddParams{-1e-6f, 1e-6f}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(
                    streams, kv, qw, kw, nullptr, nullptr, EngramAddParams{nan_f, 1e-6f}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(
                    streams, kv, qw, kw, nullptr, nullptr, EngramAddParams{inf_f, 1e-6f}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(
                    streams, kv, qw, kw, nullptr, nullptr, EngramAddParams{1e-20f, -1e-6f}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(
                    streams, kv, qw, kw, nullptr, nullptr, EngramAddParams{1e-20f, nan_f}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(
                    streams, kv, qw, kw, nullptr, nullptr, EngramAddParams{1e-20f, inf_f}, &dev0),
                std::invalid_argument);
        }

        // Cross-device tensors and streams.
        {
            const EngramAddTensorMeta kv_d1 = make_meta(kv_shape, DataType::BF16, &dev1, &b1);
            const EngramAddTensorMeta qw_d1 = make_meta(w_shape, DataType::BF16, &dev1, &b2);
            const EngramAddTensorMeta kw_d1 = make_meta(w_shape, DataType::BF16, &dev1, &b3);
            const EngramAddTensorMeta out_d1 = make_meta(s_shape, DataType::F32, &dev1, &b4);
            const EngramAddTensorMeta mask_d1 = make_meta(m_shape, DataType::I32, &dev1, &b5);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv_d1, qw, kw, &out, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, qw_d1, kw, &out, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, qw, kw_d1, &out, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, qw, kw, &out_d1, nullptr, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, qw, kw, &out, &mask_d1, EngramAddParams{}, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_engram_add_inputs(streams, kv, qw, kw, &out, nullptr, EngramAddParams{}, &dev1),
                std::invalid_argument);
        }
    }

    TEST_CASE("validate_engram_add_inputs enforces exact in-place streams aliasing and rejects other overlaps") {
        const int dev0 = 0;
        const int shared_buf = 0;
        const int other_buf = 0;

        const Shape s_shape{2, 4, 32};  // 256 F32 = 1024 B
        const Shape kv_shape{2, 160};   // 320 BF16 = 640 B
        const Shape w_shape{4, 32};     // 128 BF16 = 256 B
        const Shape m_shape{2};         // 2 I32 = 8 B

        const std::size_t s_bytes = amiom::byte_size(DataType::F32, s_shape);
        const std::size_t kv_bytes = amiom::byte_size(DataType::BF16, kv_shape);
        const std::size_t w_bytes = amiom::byte_size(DataType::BF16, w_shape);

        // Disjoint views inside the same backing buffer are accepted.
        const EngramAddTensorMeta streams = make_meta(s_shape, DataType::F32, &dev0, &shared_buf, 64u);
        const EngramAddTensorMeta kv = make_meta(kv_shape, DataType::BF16, &dev0, &shared_buf, 64u + s_bytes);
        const EngramAddTensorMeta qw = make_meta(w_shape, DataType::BF16, &dev0, &shared_buf, 64u + s_bytes + kv_bytes);
        const EngramAddTensorMeta kw =
            make_meta(w_shape, DataType::BF16, &dev0, &shared_buf, 64u + s_bytes + kv_bytes + w_bytes);
        const EngramAddTensorMeta mask =
            make_meta(m_shape, DataType::I32, &dev0, &shared_buf, 64u + s_bytes + kv_bytes + 2u * w_bytes);
        const EngramAddTensorMeta disjoint_out =
            make_meta(s_shape, DataType::F32, &dev0, &shared_buf, 64u + s_bytes + kv_bytes + 2u * w_bytes + 64u);

        CHECK(
            validate_engram_add_inputs(streams, kv, qw, kw, &disjoint_out, &mask, EngramAddParams{}, &dev0) ==
            EngramAddDims{2u, 4u, 32u, EngramMaskKind::I32});

        // Exact in-place out == streams (same buffer + same non-zero byte_offset) is accepted.
        const EngramAddTensorMeta exact_inplace = make_meta(s_shape, DataType::F32, &dev0, &shared_buf, 64u);
        CHECK(
            validate_engram_add_inputs(streams, kv, qw, kw, &exact_inplace, &mask, EngramAddParams{}, &dev0) ==
            EngramAddDims{2u, 4u, 32u, EngramMaskKind::I32});

        // Partial overlap with streams (shifted lower or higher) is rejected.
        const EngramAddTensorMeta partial_lo = make_meta(s_shape, DataType::F32, &dev0, &shared_buf, 32u);
        const EngramAddTensorMeta partial_hi = make_meta(s_shape, DataType::F32, &dev0, &shared_buf, 96u);
        CHECK_THROWS_AS(
            (void)validate_engram_add_inputs(streams, kv, qw, kw, &partial_lo, nullptr, EngramAddParams{}, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_engram_add_inputs(streams, kv, qw, kw, &partial_hi, nullptr, EngramAddParams{}, &dev0),
            std::invalid_argument);

        // Any overlap of out with kv, q_weight, k_weight, or image_mask is rejected.
        const EngramAddTensorMeta streams_sep = make_meta(s_shape, DataType::F32, &dev0, &other_buf, 0u);
        const EngramAddTensorMeta out_hit_kv = make_meta(s_shape, DataType::F32, &dev0, &shared_buf, 64u + s_bytes);
        const EngramAddTensorMeta out_hit_qw =
            make_meta(s_shape, DataType::F32, &dev0, &shared_buf, 64u + s_bytes + kv_bytes);
        const EngramAddTensorMeta out_hit_kw =
            make_meta(s_shape, DataType::F32, &dev0, &shared_buf, 64u + s_bytes + kv_bytes + w_bytes);
        const EngramAddTensorMeta out_hit_mask =
            make_meta(s_shape, DataType::F32, &dev0, &shared_buf, 64u + s_bytes + kv_bytes + 2u * w_bytes);
        CHECK_THROWS_AS(
            (void)validate_engram_add_inputs(streams_sep, kv, qw, kw, &out_hit_kv, &mask, EngramAddParams{}, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_engram_add_inputs(streams_sep, kv, qw, kw, &out_hit_qw, &mask, EngramAddParams{}, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_engram_add_inputs(streams_sep, kv, qw, kw, &out_hit_kw, &mask, EngramAddParams{}, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_engram_add_inputs(streams_sep, kv, qw, kw, &out_hit_mask, &mask, EngramAddParams{}, &dev0),
            std::invalid_argument);
    }
}

TEST_SUITE("device") {
    TEST_CASE("engram_add device zero_rows R=0 is a safe no-op") {
        amiom::Device dev(0);
        const amiom::Tensor d_streams = amiom::create_device_tensor(Shape{0, 4, 64}, DataType::F32, dev);
        const amiom::Tensor d_kv = amiom::create_device_tensor(Shape{0, 320}, DataType::BF16, dev);
        const amiom::Tensor d_qw = amiom::zeros(Shape{4, 64}, DataType::BF16, dev);
        const amiom::Tensor d_kw = amiom::zeros(Shape{4, 64}, DataType::BF16, dev);
        const amiom::Tensor d_mask = amiom::create_device_tensor(Shape{0}, DataType::I32, dev);

        const amiom::Tensor d_alloc = amiom::ops::engram_add(d_streams, d_kv, d_qw, d_kw, &d_mask);
        CHECK(d_alloc.shape() == Shape{0, 4, 64});
        CHECK(d_alloc.dtype() == DataType::F32);
        CHECK(d_alloc.numel() == 0u);

        amiom::Tensor d_out = amiom::create_device_tensor(Shape{0, 4, 64}, DataType::F32, dev);
        const std::size_t alloc_before = dev.allocated_bytes();
        amiom::ops::engram_add(d_streams, d_kv, d_qw, d_kw, d_out, &d_mask);
        dev.compute_stream().synchronize();
        CHECK(dev.allocated_bytes() == alloc_before);
    }

    TEST_CASE("engram_add device accuracy matches fp64 ref across shapes and BF16/F32 dtypes") {
        amiom::Device dev(0);

        struct ShapeCase {
            std::size_t rows;
            std::size_t streams;
            std::size_t dim;
        };
        const std::vector<ShapeCase> shape_cases = {
            {1u, 4u, 64u},
            {7u, 4u, 64u},
            {32u, 4u, 64u},
            {1u, 4u, 313u},
            {7u, 4u, 313u},
            {32u, 4u, 313u},
            {1u, 4u, 5120u},
            {7u, 4u, 5120u},
            {32u, 4u, 5120u},
            {5u, 1u, 64u},
            {5u, 3u, 313u},
        };

        for (std::size_t ci = 0; ci < shape_cases.size(); ++ci) {
            const ShapeCase& c = shape_cases[ci];
            const std::uint64_t seed_base = 1000u + ci * 17u;
            const std::size_t s_elems = c.rows * c.streams * c.dim;
            const std::size_t kv_cols = (c.streams + 1u) * c.dim;
            const std::size_t w_elems = c.streams * c.dim;

            std::vector<float> h_streams(s_elems);
            for (std::size_t i = 0; i < s_elems; ++i) {
                h_streams[i] = det_value(i, seed_base + 1u);
            }
            const amiom::Tensor d_streams = amiom::Tensor::from_vector(
                std::span<const float>{h_streams}, Shape{c.rows, c.streams, c.dim}, DataType::F32, dev);

            std::vector<double> h_kv_f64;
            std::vector<double> h_qw_f64;
            std::vector<double> h_kw_f64;
            const amiom::Tensor d_kv = make_input_tensor(
                c.rows * kv_cols, Shape{c.rows, kv_cols}, DataType::BF16, seed_base + 2u, dev, h_kv_f64);
            const amiom::Tensor d_qw =
                make_input_tensor(w_elems, Shape{c.streams, c.dim}, DataType::BF16, seed_base + 3u, dev, h_qw_f64);
            const amiom::Tensor d_kw =
                make_input_tensor(w_elems, Shape{c.streams, c.dim}, DataType::BF16, seed_base + 4u, dev, h_kw_f64);

            const amiom::Tensor d_alloc = amiom::ops::engram_add(d_streams, d_kv, d_qw, d_kw);

            amiom::Tensor d_out = amiom::create_device_tensor(Shape{c.rows, c.streams, c.dim}, DataType::F32, dev);
            const std::size_t alloc_before = dev.allocated_bytes();
            amiom::ops::engram_add(d_streams, d_kv, d_qw, d_kw, d_out);
            CHECK(dev.allocated_bytes() == alloc_before);

            const std::vector<double> ref =
                ref_engram_add_fp64(h_streams, h_kv_f64, h_qw_f64, h_kw_f64, {}, c.rows, c.streams, c.dim, {});
            CHECK(rel_l2(d_alloc.to_vector<float>(), ref) <= 1e-5);
            CHECK(rel_l2(d_out.to_vector<float>(), ref) <= 1e-5);
        }

        // All 8 independent BF16/F32 combinations of (kv, q_weight, k_weight) across both Vec4 and scalar paths.
        const DataType dtypes[2] = {DataType::BF16, DataType::F32};
        const std::size_t dims_to_test[2] = {64u, 313u};
        for (const std::size_t dim : dims_to_test) {
            constexpr std::size_t kRows = 4u;
            constexpr std::size_t kStreams = 4u;
            const std::size_t kv_cols = (kStreams + 1u) * dim;
            std::vector<float> h_streams(kRows * kStreams * dim);
            for (std::size_t i = 0; i < h_streams.size(); ++i) {
                h_streams[i] = det_value(i, 2000u + dim);
            }
            const amiom::Tensor d_streams = amiom::Tensor::from_vector(
                std::span<const float>{h_streams}, Shape{kRows, kStreams, dim}, DataType::F32, dev);

            std::uint64_t combo = 0u;
            for (const DataType kv_dt : dtypes) {
                for (const DataType qw_dt : dtypes) {
                    for (const DataType kw_dt : dtypes) {
                        ++combo;
                        std::vector<double> h_kv_f64;
                        std::vector<double> h_qw_f64;
                        std::vector<double> h_kw_f64;
                        const amiom::Tensor d_kv = make_input_tensor(
                            kRows * kv_cols, Shape{kRows, kv_cols}, kv_dt, 2100u + dim + combo * 3u, dev, h_kv_f64);
                        const amiom::Tensor d_qw = make_input_tensor(
                            kStreams * dim, Shape{kStreams, dim}, qw_dt, 2101u + dim + combo * 3u, dev, h_qw_f64);
                        const amiom::Tensor d_kw = make_input_tensor(
                            kStreams * dim, Shape{kStreams, dim}, kw_dt, 2102u + dim + combo * 3u, dev, h_kw_f64);

                        const amiom::Tensor d_out = amiom::ops::engram_add(d_streams, d_kv, d_qw, d_kw);
                        const std::vector<double> ref =
                            ref_engram_add_fp64(h_streams, h_kv_f64, h_qw_f64, h_kw_f64, {}, kRows, kStreams, dim, {});
                        CHECK(rel_l2(d_out.to_vector<float>(), ref) <= 1e-5);
                    }
                }
            }
        }
    }

    TEST_CASE("engram_add device inplace out == streams matches fp64 ref") {
        amiom::Device dev(0);

        struct InplaceCase {
            std::size_t rows;
            std::size_t dim;
            DataType kv_dt;
            DataType w_dt;
        };
        const std::vector<InplaceCase> cases = {
            {1u, 64u, DataType::BF16, DataType::BF16},
            {7u, 313u, DataType::BF16, DataType::F32},
            {32u, 5120u, DataType::BF16, DataType::BF16},
            {7u, 5120u, DataType::F32, DataType::F32},
        };

        for (std::size_t ci = 0; ci < cases.size(); ++ci) {
            const InplaceCase& c = cases[ci];
            constexpr std::size_t kStreams = 4u;
            const std::size_t kv_cols = (kStreams + 1u) * c.dim;
            const std::uint64_t seed = 3000u + ci * 13u;

            std::vector<float> h_streams(c.rows * kStreams * c.dim);
            for (std::size_t i = 0; i < h_streams.size(); ++i) {
                h_streams[i] = det_value(i, seed + 1u);
            }
            amiom::Tensor d_streams = amiom::Tensor::from_vector(
                std::span<const float>{h_streams}, Shape{c.rows, kStreams, c.dim}, DataType::F32, dev);

            std::vector<double> h_kv_f64;
            std::vector<double> h_qw_f64;
            std::vector<double> h_kw_f64;
            const amiom::Tensor d_kv =
                make_input_tensor(c.rows * kv_cols, Shape{c.rows, kv_cols}, c.kv_dt, seed + 2u, dev, h_kv_f64);
            const amiom::Tensor d_qw =
                make_input_tensor(kStreams * c.dim, Shape{kStreams, c.dim}, c.w_dt, seed + 3u, dev, h_qw_f64);
            const amiom::Tensor d_kw =
                make_input_tensor(kStreams * c.dim, Shape{kStreams, c.dim}, c.w_dt, seed + 4u, dev, h_kw_f64);

            const std::size_t alloc_before = dev.allocated_bytes();
            amiom::ops::engram_add(d_streams, d_kv, d_qw, d_kw, d_streams);
            CHECK(dev.allocated_bytes() == alloc_before);

            const std::vector<double> ref =
                ref_engram_add_fp64(h_streams, h_kv_f64, h_qw_f64, h_kw_f64, {}, c.rows, kStreams, c.dim, {});
            CHECK(rel_l2(d_streams.to_vector<float>(), ref) <= 1e-5);
        }
    }

    TEST_CASE("engram_add device image_mask I32/U8/BOOL leaves masked rows bit-exact") {
        amiom::Device dev(0);

        const std::size_t dims_to_test[2] = {64u, 313u};
        const DataType mask_dtypes[3] = {DataType::I32, DataType::U8, DataType::BOOL};

        for (const std::size_t dim : dims_to_test) {
            constexpr std::size_t kRows = 6u;
            constexpr std::size_t kStreams = 4u;
            const std::size_t kv_cols = (kStreams + 1u) * dim;

            std::vector<float> h_streams(kRows * kStreams * dim);
            for (std::size_t r = 0; r < kRows; ++r) {
                for (std::size_t s = 0; s < kStreams; ++s) {
                    for (std::size_t d = 0; d < dim; ++d) {
                        const std::size_t idx = (r * kStreams + s) * dim + d;
                        if (d == 0u) {
                            h_streams[idx] = -0.0f;
                        } else if (d == 1u) {
                            h_streams[idx] = +0.0f;
                        } else if (d == 2u) {
                            h_streams[idx] = -std::numeric_limits<float>::denorm_min();
                        } else {
                            h_streams[idx] = det_value(idx, 4000u + dim);
                        }
                    }
                }
            }

            // Use F32 kv so masked rows can be poisoned with NaN without affecting unmasked rows.
            std::vector<float> h_kv(kRows * kv_cols);
            std::vector<double> h_kv_f64(kRows * kv_cols);
            const std::vector<std::uint8_t> masked = {0u, 1u, 0u, 1u, 1u, 0u};
            for (std::size_t r = 0; r < kRows; ++r) {
                for (std::size_t c = 0; c < kv_cols; ++c) {
                    const std::size_t idx = r * kv_cols + c;
                    if (masked[r] != 0u) {
                        h_kv[idx] = std::numeric_limits<float>::quiet_NaN();
                        h_kv_f64[idx] = 0.0;
                    } else {
                        h_kv[idx] = det_value(idx, 4001u + dim);
                        h_kv_f64[idx] = static_cast<double>(h_kv[idx]);
                    }
                }
            }

            std::vector<double> h_qw_f64;
            std::vector<double> h_kw_f64;
            const amiom::Tensor d_streams = amiom::Tensor::from_vector(
                std::span<const float>{h_streams}, Shape{kRows, kStreams, dim}, DataType::F32, dev);
            const amiom::Tensor d_kv =
                amiom::Tensor::from_vector(std::span<const float>{h_kv}, Shape{kRows, kv_cols}, DataType::F32, dev);
            const amiom::Tensor d_qw =
                make_input_tensor(kStreams * dim, Shape{kStreams, dim}, DataType::BF16, 4002u + dim, dev, h_qw_f64);
            const amiom::Tensor d_kw =
                make_input_tensor(kStreams * dim, Shape{kStreams, dim}, DataType::BF16, 4003u + dim, dev, h_kw_f64);

            const std::vector<double> ref =
                ref_engram_add_fp64(h_streams, h_kv_f64, h_qw_f64, h_kw_f64, masked, kRows, kStreams, dim, {});

            for (const DataType m_dt : mask_dtypes) {
                amiom::Tensor d_mask;
                if (m_dt == DataType::I32) {
                    const std::vector<std::int32_t> m = {0, 1, 0, -7, 42, 0};
                    d_mask = amiom::Tensor::from_vector(std::span<const std::int32_t>{m}, Shape{kRows}, m_dt, dev);
                } else if (m_dt == DataType::U8) {
                    const std::vector<std::uint8_t> m = {0u, 1u, 0u, 2u, 255u, 0u};
                    d_mask = amiom::Tensor::from_vector(std::span<const std::uint8_t>{m}, Shape{kRows}, m_dt, dev);
                } else {
                    const std::vector<std::uint8_t> m = {0u, 1u, 0u, 1u, 7u, 0u};
                    d_mask = amiom::Tensor::from_vector(std::span<const std::uint8_t>{m}, Shape{kRows}, m_dt, dev);
                }

                // Out-of-place allocating + preallocated.
                const amiom::Tensor d_alloc = amiom::ops::engram_add(d_streams, d_kv, d_qw, d_kw, &d_mask);
                amiom::Tensor d_out = amiom::create_device_tensor(Shape{kRows, kStreams, dim}, DataType::F32, dev);
                amiom::ops::engram_add(d_streams, d_kv, d_qw, d_kw, d_out, &d_mask);

                // Exact in-place out == streams.
                amiom::Tensor d_inplace = amiom::Tensor::from_vector(
                    std::span<const float>{h_streams}, Shape{kRows, kStreams, dim}, DataType::F32, dev);
                amiom::ops::engram_add(d_inplace, d_kv, d_qw, d_kw, d_inplace, &d_mask);

                const std::vector<float> got_alloc = d_alloc.to_vector<float>();
                const std::vector<float> got_out = d_out.to_vector<float>();
                const std::vector<float> got_inplace = d_inplace.to_vector<float>();

                for (const auto* got : {&got_alloc, &got_out, &got_inplace}) {
                    CHECK(rel_l2(*got, ref) <= 1e-5);
                    for (std::size_t r = 0; r < kRows; ++r) {
                        if (masked[r] == 0u) {
                            continue;
                        }
                        const std::size_t row_base = r * kStreams * dim;
                        for (std::size_t i = 0; i < kStreams * dim; ++i) {
                            CHECK(
                                std::bit_cast<std::uint32_t>((*got)[row_base + i]) ==
                                std::bit_cast<std::uint32_t>(h_streams[row_base + i]));
                        }
                    }
                }
            }
        }
    }

    TEST_CASE("engram_add device edge cases: zero h/key, near-zero +-dot copysign, large +-dot saturation") {
        amiom::Device dev(0);

        const std::size_t dims_to_test[2] = {64u, 313u};
        for (const std::size_t dim : dims_to_test) {
            constexpr std::size_t kRows = 6u;
            constexpr std::size_t kStreams = 4u;
            const std::size_t kv_cols = (kStreams + 1u) * dim;

            std::vector<float> h_streams(kRows * kStreams * dim, 0.0f);
            std::vector<float> h_kv(kRows * kv_cols, 0.0f);
            std::vector<float> h_qw(kStreams * dim, 1.0f);
            std::vector<float> h_kw(kStreams * dim, 1.0f);

            // Stream weights for large +-dot saturation on row 5 (streams 0,2 positive; 1,3 negative)
            // and sign-preserving near-zero +-dot on rows 3..4.
            for (std::size_t s = 0; s < kStreams; ++s) {
                for (std::size_t d = 0; d < dim; ++d) {
                    h_qw[s * dim + d] = 1.0f;
                    h_kw[s * dim + d] = (s % 2u == 0u) ? 1.0f : -1.0f;
                }
            }

            // Row 0: h == 0, key != 0, value = 1.0 -> eps=1e-20 guards rsqrt(0 + eps).
            for (std::size_t s = 0; s < kStreams; ++s) {
                for (std::size_t d = 0; d < dim; ++d) {
                    h_kv[0u * kv_cols + s * dim + d] = 0.5f;
                }
            }
            for (std::size_t d = 0; d < dim; ++d) {
                h_kv[0u * kv_cols + kStreams * dim + d] = 1.0f;
            }

            // Row 1: h != 0, key == 0, value = 1.0 -> eps=1e-20 guards rsqrt(0 + eps).
            for (std::size_t s = 0; s < kStreams; ++s) {
                for (std::size_t d = 0; d < dim; ++d) {
                    h_streams[(1u * kStreams + s) * dim + d] = 0.75f;
                }
            }
            for (std::size_t d = 0; d < dim; ++d) {
                h_kv[1u * kv_cols + kStreams * dim + d] = 1.0f;
            }

            // Row 2: h == 0 and key == 0, value = 2.0.
            for (std::size_t d = 0; d < dim; ++d) {
                h_kv[2u * kv_cols + kStreams * dim + d] = 2.0f;
            }

            // Row 3: tiny positive dot (+1e-9 < gate_eps=1e-6) on even streams, tiny negative (-1e-9) on odd streams.
            // h = 1.0, key = [1.0, 1e-9, ...] is still unit-ish; make key orthogonal except dim 0 so dot = +-1e-9.
            for (std::size_t s = 0; s < kStreams; ++s) {
                for (std::size_t d = 0; d < dim; ++d) {
                    h_streams[(3u * kStreams + s) * dim + d] = (d == 0u) ? 1e-8f : ((d % 2u == 0u) ? 1.0f : -1.0f);
                    h_kv[3u * kv_cols + s * dim + d] = (d == 0u) ? 1.0f : 0.0f;
                }
            }
            for (std::size_t d = 0; d < dim; ++d) {
                h_kv[3u * kv_cols + kStreams * dim + d] = 4.0f;
            }

            // Row 4: exact opposite sign on dim 0 to test negative near-zero dot copysign on even streams.
            for (std::size_t s = 0; s < kStreams; ++s) {
                for (std::size_t d = 0; d < dim; ++d) {
                    h_streams[(4u * kStreams + s) * dim + d] = (d == 0u) ? -1e-8f : ((d % 2u == 0u) ? 1.0f : -1.0f);
                    h_kv[4u * kv_cols + s * dim + d] = (d == 0u) ? 1.0f : 0.0f;
                }
            }
            for (std::size_t d = 0; d < dim; ++d) {
                h_kv[4u * kv_cols + kStreams * dim + d] = 4.0f;
            }

            // Row 5: huge +-dot via large weights tested separately below; here fill moderate aligned values.
            for (std::size_t s = 0; s < kStreams; ++s) {
                for (std::size_t d = 0; d < dim; ++d) {
                    h_streams[(5u * kStreams + s) * dim + d] = 1.25f;
                    h_kv[5u * kv_cols + s * dim + d] = 1.0f;
                }
            }
            for (std::size_t d = 0; d < dim; ++d) {
                h_kv[5u * kv_cols + kStreams * dim + d] = 3.0f;
            }

            std::vector<double> h_kv_f64(h_kv.begin(), h_kv.end());
            std::vector<double> h_qw_f64(h_qw.begin(), h_qw.end());
            std::vector<double> h_kw_f64(h_kw.begin(), h_kw.end());

            const amiom::Tensor d_streams = amiom::Tensor::from_vector(
                std::span<const float>{h_streams}, Shape{kRows, kStreams, dim}, DataType::F32, dev);
            const amiom::Tensor d_kv =
                amiom::Tensor::from_vector(std::span<const float>{h_kv}, Shape{kRows, kv_cols}, DataType::F32, dev);
            const amiom::Tensor d_qw =
                amiom::Tensor::from_vector(std::span<const float>{h_qw}, Shape{kStreams, dim}, DataType::F32, dev);
            const amiom::Tensor d_kw =
                amiom::Tensor::from_vector(std::span<const float>{h_kw}, Shape{kStreams, dim}, DataType::F32, dev);

            const amiom::Tensor d_out = amiom::ops::engram_add(d_streams, d_kv, d_qw, d_kw);
            const std::vector<float> got = d_out.to_vector<float>();
            const std::vector<double> ref =
                ref_engram_add_fp64(h_streams, h_kv_f64, h_qw_f64, h_kw_f64, {}, kRows, kStreams, dim, {});
            CHECK(rel_l2(got, ref) <= 1e-5);

            // Verify copysign clamping at gate_eps = 1e-6:
            // Row 3 stream 0 has tiny positive dot -> gate = sigmoid(+1e-3) > 0.5 -> delta = gate * 4.0 > 2.0.
            // Row 4 stream 0 has tiny negative dot -> gate = sigmoid(-1e-3) < 0.5 -> delta = gate * 4.0 < 2.0.
            const float delta_pos = got[(3u * kStreams + 0u) * dim + 1u] - h_streams[(3u * kStreams + 0u) * dim + 1u];
            const float delta_neg = got[(4u * kStreams + 0u) * dim + 1u] - h_streams[(4u * kStreams + 0u) * dim + 1u];
            CHECK(delta_pos > 2.0005f);
            CHECK(delta_neg < 1.9995f);

            // Large +-|dot| saturation (|dot| >> 1e4 -> sigmoid saturates to exact 1.0f / 0.0f without NaN).
            std::vector<float> sat_qw(kStreams * dim, 1000.0f);
            std::vector<float> sat_kw(kStreams * dim);
            for (std::size_t s = 0; s < kStreams; ++s) {
                for (std::size_t d = 0; d < dim; ++d) {
                    sat_kw[s * dim + d] = (s % 2u == 0u) ? 1000.0f : -1000.0f;
                }
            }
            const amiom::Tensor d_sat_qw =
                amiom::Tensor::from_vector(std::span<const float>{sat_qw}, Shape{kStreams, dim}, DataType::F32, dev);
            const amiom::Tensor d_sat_kw =
                amiom::Tensor::from_vector(std::span<const float>{sat_kw}, Shape{kStreams, dim}, DataType::F32, dev);
            const amiom::Tensor d_sat_out = amiom::ops::engram_add(d_streams, d_kv, d_sat_qw, d_sat_kw);
            const std::vector<float> sat_got = d_sat_out.to_vector<float>();
            for (const float v : sat_got) {
                CHECK(std::isfinite(v));
            }
            // Row 5: streams 0, 2 saturate gate -> 1.0f (out = 1.25 + 3.0 = 4.25); streams 1, 3 saturate gate -> 0.0f
            // (out = 1.25).
            CHECK(sat_got[(5u * kStreams + 0u) * dim + 0u] == doctest::Approx(4.25f));
            CHECK(sat_got[(5u * kStreams + 1u) * dim + 0u] == doctest::Approx(1.25f));
            CHECK(sat_got[(5u * kStreams + 2u) * dim + 0u] == doctest::Approx(4.25f));
            CHECK(sat_got[(5u * kStreams + 3u) * dim + 0u] == doctest::Approx(1.25f));
        }
    }

    TEST_CASE("engram_add device non-zero-offset Tensor::view() with sentinel guards (Vec4 and scalar)") {
        amiom::Device dev(0);

        constexpr std::size_t kRows = 3u;
        constexpr std::size_t kStreams = 4u;
        constexpr std::size_t kDim = 64u;
        constexpr std::size_t kSCount = kRows * kStreams * kDim;
        constexpr std::size_t kKvCols = (kStreams + 1u) * kDim;
        constexpr std::size_t kKvCount = kRows * kKvCols;
        constexpr std::size_t kWCount = kStreams * kDim;
        constexpr std::uint32_t kF32GuardBits = 0x7fc0beefu;
        constexpr std::uint16_t kBf16GuardBits = 0x7fc1u;

        // Subcase A: 16B/8B-aligned non-zero-offset views (Vec4 path) + odd-offset U8 mask.
        {
            constexpr std::size_t kF32Guard = 16u;
            constexpr std::size_t kBf16Guard = 8u;
            const std::size_t s_off = kF32Guard;
            const std::size_t o_off = s_off + kSCount + kF32Guard;
            const std::size_t f32_total = o_off + kSCount + kF32Guard;

            std::vector<float> f32_buf(f32_total, std::bit_cast<float>(kF32GuardBits));
            for (std::size_t i = 0; i < kSCount; ++i) {
                f32_buf[s_off + i] = (i == 0u) ? -0.0f : det_value(i, 5001u);
            }

            const std::size_t kv_off = kBf16Guard;
            const std::size_t qw_off = kv_off + kKvCount + kBf16Guard;
            const std::size_t kw_off = qw_off + kWCount + kBf16Guard;
            const std::size_t bf16_total = kw_off + kWCount + kBf16Guard;

            std::vector<std::uint16_t> bf16_buf(bf16_total, kBf16GuardBits);
            std::vector<double> h_kv_f64(kKvCount);
            std::vector<double> h_qw_f64(kWCount);
            std::vector<double> h_kw_f64(kWCount);
            for (std::size_t i = 0; i < kKvCount; ++i) {
                bf16_buf[kv_off + i] = float_to_bf16_bits(det_value(i, 5002u));
                h_kv_f64[i] = bf16_bits_to_double(bf16_buf[kv_off + i]);
            }
            for (std::size_t i = 0; i < kWCount; ++i) {
                bf16_buf[qw_off + i] = float_to_bf16_bits(det_value(i, 5003u));
                h_qw_f64[i] = bf16_bits_to_double(bf16_buf[qw_off + i]);
                bf16_buf[kw_off + i] = float_to_bf16_bits(det_value(i, 5004u));
                h_kw_f64[i] = bf16_bits_to_double(bf16_buf[kw_off + i]);
            }

            // Odd 3-byte offset U8 mask flanked by 0xFF guards.
            constexpr std::size_t kMaskOff = 3u;
            std::vector<std::uint8_t> mask_buf = {0xffu, 0xffu, 0xffu, 1u, 0u, 5u, 0xffu, 0xffu};
            const std::vector<std::uint8_t> masked = {1u, 0u, 1u};

            const amiom::Tensor f32_parent =
                amiom::Tensor::from_vector(std::span<const float>{f32_buf}, Shape{f32_total}, DataType::F32, dev);
            const amiom::Tensor bf16_parent = amiom::Tensor::from_vector(
                std::span<const std::uint16_t>{bf16_buf}, Shape{bf16_total}, DataType::BF16, dev);
            const amiom::Tensor mask_parent = amiom::Tensor::from_vector(
                std::span<const std::uint8_t>{mask_buf}, Shape{mask_buf.size()}, DataType::U8, dev);

            const amiom::Tensor v_streams =
                f32_parent.view(s_off * sizeof(float), Shape{kRows, kStreams, kDim}, DataType::F32);
            amiom::Tensor v_out = f32_parent.view(o_off * sizeof(float), Shape{kRows, kStreams, kDim}, DataType::F32);
            const amiom::Tensor v_kv =
                bf16_parent.view(kv_off * sizeof(std::uint16_t), Shape{kRows, kKvCols}, DataType::BF16);
            const amiom::Tensor v_qw =
                bf16_parent.view(qw_off * sizeof(std::uint16_t), Shape{kStreams, kDim}, DataType::BF16);
            const amiom::Tensor v_kw =
                bf16_parent.view(kw_off * sizeof(std::uint16_t), Shape{kStreams, kDim}, DataType::BF16);
            const amiom::Tensor v_mask = mask_parent.view(kMaskOff, Shape{kRows}, DataType::U8);

            const std::size_t alloc_before = dev.allocated_bytes();
            amiom::ops::engram_add(v_streams, v_kv, v_qw, v_kw, v_out, &v_mask);
            CHECK(dev.allocated_bytes() == alloc_before);

            const std::vector<float> got_f32 = f32_parent.to_vector<float>();
            const std::vector<double> ref = ref_engram_add_fp64(
                std::span<const float>{f32_buf.data() + s_off, kSCount},
                h_kv_f64,
                h_qw_f64,
                h_kw_f64,
                masked,
                kRows,
                kStreams,
                kDim,
                {});
            CHECK(rel_l2(std::span<const float>{got_f32.data() + o_off, kSCount}, ref) <= 1e-5);
            // Row 0 is masked and starts with -0.0f -> verify bit-exact copy.
            CHECK(std::bit_cast<std::uint32_t>(got_f32[o_off]) == std::bit_cast<std::uint32_t>(-0.0f));

            // All surrounding F32 guards untouched.
            for (std::size_t i = 0; i < kF32Guard; ++i) {
                CHECK(std::bit_cast<std::uint32_t>(got_f32[i]) == kF32GuardBits);
                CHECK(std::bit_cast<std::uint32_t>(got_f32[s_off + kSCount + i]) == kF32GuardBits);
                CHECK(std::bit_cast<std::uint32_t>(got_f32[o_off + kSCount + i]) == kF32GuardBits);
            }
            CHECK(bf16_parent.to_vector<std::uint16_t>() == bf16_buf);
            CHECK(mask_parent.to_vector<std::uint8_t>() == mask_buf);
        }

        // Subcase B: 4B-only F32 and 2B-only BF16 non-zero-offset views (Scalar fallback path) + in-place view.
        {
            constexpr std::size_t kF32Guard = 5u;   // odd -> 4B-only offsets
            constexpr std::size_t kBf16Guard = 3u;  // odd -> 2B-only offsets
            const std::size_t s_off = 1u;           // 4 B
            const std::size_t o_off = s_off + kSCount + kF32Guard;
            const std::size_t f32_total = o_off + kSCount + kF32Guard;

            std::vector<float> f32_buf(f32_total, std::bit_cast<float>(kF32GuardBits));
            for (std::size_t i = 0; i < kSCount; ++i) {
                f32_buf[s_off + i] = det_value(i, 5101u);
            }

            const std::size_t kv_off = 1u;  // 2 B
            const std::size_t qw_off = kv_off + kKvCount + kBf16Guard;
            const std::size_t kw_off = qw_off + kWCount + kBf16Guard;
            const std::size_t bf16_total = kw_off + kWCount + kBf16Guard;

            std::vector<std::uint16_t> bf16_buf(bf16_total, kBf16GuardBits);
            std::vector<double> h_kv_f64(kKvCount);
            std::vector<double> h_qw_f64(kWCount);
            std::vector<double> h_kw_f64(kWCount);
            for (std::size_t i = 0; i < kKvCount; ++i) {
                bf16_buf[kv_off + i] = float_to_bf16_bits(det_value(i, 5102u));
                h_kv_f64[i] = bf16_bits_to_double(bf16_buf[kv_off + i]);
            }
            for (std::size_t i = 0; i < kWCount; ++i) {
                bf16_buf[qw_off + i] = float_to_bf16_bits(det_value(i, 5103u));
                h_qw_f64[i] = bf16_bits_to_double(bf16_buf[qw_off + i]);
                bf16_buf[kw_off + i] = float_to_bf16_bits(det_value(i, 5104u));
                h_kw_f64[i] = bf16_bits_to_double(bf16_buf[kw_off + i]);
            }

            std::vector<std::int32_t> mask_buf = {99, 0, -3, 0, 99};
            const std::vector<std::uint8_t> masked = {0u, 1u, 0u};

            const amiom::Tensor f32_parent =
                amiom::Tensor::from_vector(std::span<const float>{f32_buf}, Shape{f32_total}, DataType::F32, dev);
            const amiom::Tensor bf16_parent = amiom::Tensor::from_vector(
                std::span<const std::uint16_t>{bf16_buf}, Shape{bf16_total}, DataType::BF16, dev);
            const amiom::Tensor mask_parent = amiom::Tensor::from_vector(
                std::span<const std::int32_t>{mask_buf}, Shape{mask_buf.size()}, DataType::I32, dev);

            amiom::Tensor v_streams =
                f32_parent.view(s_off * sizeof(float), Shape{kRows, kStreams, kDim}, DataType::F32);
            amiom::Tensor v_out = f32_parent.view(o_off * sizeof(float), Shape{kRows, kStreams, kDim}, DataType::F32);
            const amiom::Tensor v_kv =
                bf16_parent.view(kv_off * sizeof(std::uint16_t), Shape{kRows, kKvCols}, DataType::BF16);
            const amiom::Tensor v_qw =
                bf16_parent.view(qw_off * sizeof(std::uint16_t), Shape{kStreams, kDim}, DataType::BF16);
            const amiom::Tensor v_kw =
                bf16_parent.view(kw_off * sizeof(std::uint16_t), Shape{kStreams, kDim}, DataType::BF16);
            const amiom::Tensor v_mask = mask_parent.view(sizeof(std::int32_t), Shape{kRows}, DataType::I32);

            amiom::ops::engram_add(v_streams, v_kv, v_qw, v_kw, v_out, &v_mask);
            // Also verify exact in-place on 4B-only offset view.
            amiom::ops::engram_add(v_streams, v_kv, v_qw, v_kw, v_streams, &v_mask);

            const std::vector<float> got_f32 = f32_parent.to_vector<float>();
            const std::vector<double> ref = ref_engram_add_fp64(
                std::span<const float>{f32_buf.data() + s_off, kSCount},
                h_kv_f64,
                h_qw_f64,
                h_kw_f64,
                masked,
                kRows,
                kStreams,
                kDim,
                {});
            CHECK(rel_l2(std::span<const float>{got_f32.data() + o_off, kSCount}, ref) <= 1e-5);
            CHECK(rel_l2(std::span<const float>{got_f32.data() + s_off, kSCount}, ref) <= 1e-5);

            CHECK(std::bit_cast<std::uint32_t>(got_f32[0]) == kF32GuardBits);
            for (std::size_t i = 0; i < kF32Guard; ++i) {
                CHECK(std::bit_cast<std::uint32_t>(got_f32[s_off + kSCount + i]) == kF32GuardBits);
                CHECK(std::bit_cast<std::uint32_t>(got_f32[o_off + kSCount + i]) == kF32GuardBits);
            }
            CHECK(bf16_parent.to_vector<std::uint16_t>() == bf16_buf);
            CHECK(mask_parent.to_vector<std::int32_t>() == mask_buf);
        }
    }

    TEST_CASE("engram_add device zero-alloc Graph capture and 3x replay with mutated inputs and mask") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);

        constexpr std::size_t kRows = 8u;
        constexpr std::size_t kStreams = 4u;
        constexpr std::size_t kDim = 128u;
        constexpr std::size_t kSCount = kRows * kStreams * kDim;
        constexpr std::size_t kKvCols = (kStreams + 1u) * kDim;
        constexpr std::size_t kKvCount = kRows * kKvCols;
        constexpr std::size_t kWCount = kStreams * kDim;

        amiom::Tensor d_streams = amiom::create_device_tensor(Shape{kRows, kStreams, kDim}, DataType::F32, dev);
        amiom::Tensor d_kv = amiom::create_device_tensor(Shape{kRows, kKvCols}, DataType::BF16, dev);
        amiom::Tensor d_out = amiom::create_device_tensor(Shape{kRows, kStreams, kDim}, DataType::F32, dev);
        amiom::Tensor d_mask = amiom::create_device_tensor(Shape{kRows}, DataType::I32, dev);

        std::vector<double> h_qw_f64;
        std::vector<double> h_kw_f64;
        const amiom::Tensor d_qw =
            make_input_tensor(kWCount, Shape{kStreams, kDim}, DataType::BF16, 6001u, dev, h_qw_f64);
        const amiom::Tensor d_kw =
            make_input_tensor(kWCount, Shape{kStreams, kDim}, DataType::BF16, 6002u, dev, h_kw_f64);

        const std::size_t alloc_before = dev.allocated_bytes();

        amiom::Graph graph(dev);
        graph.begin_capture(stream);
        amiom::ops::engram_add(d_streams, d_kv, d_qw, d_kw, d_out, &d_mask, EngramAddParams{}, &stream);
        graph.end_capture(stream);
        CHECK(graph.is_captured());
        CHECK(dev.allocated_bytes() == alloc_before);

        const std::vector<std::int32_t> replay_masks[3] = {
            {0, 1, 0, 1, 1, 0, 1, 1},
            {1, 0, 1, 0, 0, 1, 1, 1},
            {0, 0, 0, 0, 0, 0, 1, 1},
        };

        for (std::size_t rep = 0; rep < 3u; ++rep) {
            std::vector<float> h_streams(kSCount);
            std::vector<std::uint16_t> h_kv(kKvCount);
            std::vector<double> h_kv_f64(kKvCount);
            std::vector<std::uint8_t> masked(kRows);

            for (std::size_t r = 0; r < kRows; ++r) {
                masked[r] = (replay_masks[rep][r] != 0) ? 1u : 0u;
                for (std::size_t s = 0; s < kStreams; ++s) {
                    for (std::size_t d = 0; d < kDim; ++d) {
                        const std::size_t idx = (r * kStreams + s) * kDim + d;
                        h_streams[idx] = (masked[r] != 0u && d == 0u) ? -0.0f : det_value(idx, 6100u + rep * 31u + r);
                    }
                }
                for (std::size_t c = 0; c < kKvCols; ++c) {
                    const std::size_t idx = r * kKvCols + c;
                    if (masked[r] != 0u) {
                        // Poison masked/pad KV rows with BF16 NaN to prove graph replay skips them.
                        h_kv[idx] = 0x7fc1u;
                        h_kv_f64[idx] = 0.0;
                    } else {
                        h_kv[idx] = float_to_bf16_bits(det_value(idx, 6200u + rep * 31u + r));
                        h_kv_f64[idx] = bf16_bits_to_double(h_kv[idx]);
                    }
                }
            }

            amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{h_streams}), d_streams);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{h_kv}), d_kv);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::int32_t>{replay_masks[rep]}), d_mask);
            graph.replay(stream);
            stream.synchronize();
            CHECK(dev.allocated_bytes() == alloc_before);

            const std::vector<float> got = d_out.to_vector<float>(&stream);
            const std::vector<double> ref =
                ref_engram_add_fp64(h_streams, h_kv_f64, h_qw_f64, h_kw_f64, masked, kRows, kStreams, kDim, {});
            CHECK(rel_l2(got, ref) <= 1e-5);

            // Poisoned masked/pad rows are preserved bit-exact.
            for (std::size_t r = 0; r < kRows; ++r) {
                if (masked[r] == 0u) {
                    continue;
                }
                const std::size_t row_base = r * kStreams * kDim;
                for (std::size_t i = 0; i < kStreams * kDim; ++i) {
                    CHECK(
                        std::bit_cast<std::uint32_t>(got[row_base + i]) ==
                        std::bit_cast<std::uint32_t>(h_streams[row_base + i]));
                }
            }
        }
    }
}
