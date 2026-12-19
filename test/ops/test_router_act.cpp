// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/graph.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/router_act.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/router_act/router_act_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::RouterActParams;
using amiom::ops::detail::compute_router_act_launch_config;
using amiom::ops::detail::compute_router_select_launch_config;
using amiom::ops::detail::kRouterActBlockSize;
using amiom::ops::detail::kRouterMaxExperts;
using amiom::ops::detail::kRouterMaxGridDim;
using amiom::ops::detail::kRouterMaxTopK;
using amiom::ops::detail::kRouterSelectBlockSize;
using amiom::ops::detail::kRouterSelectRowsPerBlock;
using amiom::ops::detail::RouterActDims;
using amiom::ops::detail::RouterActLaunchConfig;
using amiom::ops::detail::RouterSelectDims;
using amiom::ops::detail::RouterSelectLaunchConfig;
using amiom::ops::detail::RouterTensorMeta;
using amiom::ops::detail::RouterValidationParams;
using amiom::ops::detail::validate_router_act_inputs;
using amiom::ops::detail::validate_router_select_inputs;

RouterTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer,
    std::size_t byte_offset = 0u,
    std::size_t byte_size = 64u,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    return RouterTensorMeta{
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

struct RefRouterOutputs {
    std::vector<std::int32_t> picks;
    std::vector<float> weights;
};

[[nodiscard]] double ref_sqrt_softplus_f64(double z) {
    if (std::isnan(z)) {
        return z;
    }
    if (z > 20.0) {
        return std::sqrt(z);
    }
    const double e = std::exp(z);
    const double sp = (z < -10.0) ? (e - 0.5 * e * e) : std::log1p(e);
    return std::sqrt(sp);
}

template <class LogitT>
[[nodiscard]] RefRouterOutputs ref_router_select_f64(
    const std::vector<LogitT>& logits,
    const std::vector<float>& bias,
    const std::vector<float>* bias_vl,
    const std::vector<bool>* image_mask,
    std::size_t rows,
    std::size_t experts,
    std::int32_t top_k,
    float route_scale,
    float gate_temp,
    bool norm_topk_prob) {
    const auto k = static_cast<std::size_t>(top_k);
    RefRouterOutputs out;
    out.picks.assign(rows * k, -1);
    out.weights.assign(rows * k, 0.0f);

    std::vector<double> scores(experts);
    std::vector<double> choices(experts);
    std::vector<std::size_t> order;
    order.reserve(experts);

    for (std::size_t r = 0u; r < rows; ++r) {
        const bool use_vl = (bias_vl != nullptr) && (image_mask != nullptr) && (*image_mask)[r];
        const std::vector<float>& b = use_vl ? *bias_vl : bias;

        order.clear();
        for (std::size_t e = 0u; e < experts; ++e) {
            const double z = static_cast<double>(logits[r * experts + e]) / static_cast<double>(gate_temp);
            const double s = ref_sqrt_softplus_f64(z);
            scores[e] = s;
            const double ch = s + static_cast<double>(b[e]);
            choices[e] = ch;
            if (ch > -std::numeric_limits<double>::infinity()) {
                order.push_back(e);
            }
        }

        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t c) {
            if (choices[a] != choices[c]) {
                return choices[a] > choices[c];
            }
            return a < c;
        });

        const std::size_t valid = std::min(k, order.size());
        std::vector<double> raw_w(k, 0.0);
        double sum_w = 0.0;
        for (std::size_t j = 0u; j < valid; ++j) {
            out.picks[r * k + j] = static_cast<std::int32_t>(order[j]);
            raw_w[j] = scores[order[j]];
            sum_w += raw_w[j];
        }

        for (std::size_t j = 0u; j < valid; ++j) {
            const double w = (norm_topk_prob && top_k > 1)
                                 ? ((raw_w[j] / (sum_w + 1e-20)) * static_cast<double>(route_scale))
                                 : (raw_w[j] * static_cast<double>(route_scale));
            out.weights[r * k + j] = static_cast<float>(w);
        }
    }
    return out;
}

void check_router_outputs(
    const std::vector<std::int32_t>& got_picks,
    const std::vector<float>& got_weights,
    const RefRouterOutputs& ref,
    double max_rel_l2 = 1e-5) {
    REQUIRE(got_picks.size() == ref.picks.size());
    REQUIRE(got_weights.size() == ref.weights.size());
    CHECK(got_picks == ref.picks);

    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0u; i < ref.weights.size(); ++i) {
        if (ref.picks[i] < 0) {
            CHECK(got_weights[i] == 0.0f);
        }
        const double g = static_cast<double>(got_weights[i]);
        const double r = static_cast<double>(ref.weights[i]);
        CHECK(std::isfinite(g) == std::isfinite(r));
        if (std::isfinite(g) && std::isfinite(r)) {
            const double diff = g - r;
            err_sq += diff * diff;
            ref_sq += r * r;
        }
    }
    if (ref_sq == 0.0) {
        CHECK(err_sq == 0.0);
    } else {
        const double rel_l2 = std::sqrt(err_sq) / std::sqrt(ref_sq);
        CHECK(rel_l2 <= max_rel_l2);
    }
}

[[nodiscard]] std::vector<float> make_seeded_floats(std::size_t count, std::uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(count);
    for (float& v : out) {
        v = dist(rng);
    }
    return out;
}

[[nodiscard]] std::uint16_t f32_to_bf16_rne(float f) {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return static_cast<std::uint16_t>((u >> 16u) | 0x0040u);
    }
    return static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
}

[[nodiscard]] float bf16_to_f32(std::uint16_t h) { return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16u); }

[[nodiscard]] std::vector<std::uint16_t> to_bf16_vec(const std::vector<float>& src, std::vector<float>* quantized_out) {
    std::vector<std::uint16_t> out(src.size());
    if (quantized_out != nullptr) {
        quantized_out->resize(src.size());
    }
    for (std::size_t i = 0u; i < src.size(); ++i) {
        out[i] = f32_to_bf16_rne(src[i]);
        if (quantized_out != nullptr) {
            (*quantized_out)[i] = bf16_to_f32(out[i]);
        }
    }
    return out;
}

[[nodiscard]] amiom::Tensor upload_float_tensor(
    const std::vector<float>& src,
    Shape shape,
    DataType dtype,
    amiom::Device& device,
    std::vector<float>* quantized_out = nullptr) {
    if (dtype == DataType::BF16) {
        const auto bf = to_bf16_vec(src, quantized_out);
        return amiom::Tensor::from_vector<std::uint16_t>(bf, std::move(shape), DataType::BF16, device);
    }
    if (quantized_out != nullptr) {
        *quantized_out = src;
    }
    return amiom::Tensor::from_vector<float>(src, std::move(shape), DataType::F32, device);
}

[[nodiscard]] RefRouterOutputs ref_router_act_f64(
    const std::vector<float>& x,
    const std::vector<float>& w_gate,
    const std::vector<float>& bias,
    const std::vector<float>* norm_weight,
    const std::vector<float>* bias_vl,
    const std::vector<bool>* image_mask,
    std::size_t rows,
    std::size_t experts,
    std::size_t dim,
    std::int32_t top_k,
    float route_scale,
    float gate_temp,
    float norm_eps,
    bool norm_topk_prob,
    std::vector<float>* logits_f32_out = nullptr) {
    std::vector<double> logits(rows * experts, 0.0);
    std::vector<double> xn(dim, 0.0);
    if (logits_f32_out != nullptr) {
        logits_f32_out->resize(rows * experts);
    }
    for (std::size_t r = 0u; r < rows; ++r) {
        if (norm_weight != nullptr) {
            double sum_sq = 0.0;
            for (std::size_t d = 0u; d < dim; ++d) {
                const double xv = static_cast<double>(x[r * dim + d]);
                sum_sq += xv * xv;
            }
            const double inv = 1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + static_cast<double>(norm_eps));
            for (std::size_t d = 0u; d < dim; ++d) {
                xn[d] = static_cast<double>((*norm_weight)[d]) * (static_cast<double>(x[r * dim + d]) * inv);
            }
        } else {
            for (std::size_t d = 0u; d < dim; ++d) {
                xn[d] = static_cast<double>(x[r * dim + d]);
            }
        }
        for (std::size_t e = 0u; e < experts; ++e) {
            double dot = 0.0;
            for (std::size_t d = 0u; d < dim; ++d) {
                dot += xn[d] * static_cast<double>(w_gate[e * dim + d]);
            }
            logits[r * experts + e] = dot;
            if (logits_f32_out != nullptr) {
                (*logits_f32_out)[r * experts + e] = static_cast<float>(dot);
            }
        }
    }
    return ref_router_select_f64(
        logits, bias, bias_vl, image_mask, rows, experts, top_k, route_scale, gate_temp, norm_topk_prob);
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("RouterActParams defaults match DeepSeek-V4.1-Flash contract") {
        const RouterActParams params{};
        CHECK(params.top_k == 6);
        CHECK(params.route_scale == 1.5f);
        CHECK(params.gate_temp == 1.0f);
        CHECK(params.norm_eps == 1e-20f);
        CHECK(params.norm_topk_prob == true);
        CHECK(params.norm_weight == nullptr);
        CHECK(params.bias_vl == nullptr);
        CHECK(params.image_mask == nullptr);
    }

    TEST_CASE("compute_router_act_launch_config boundaries, OWN buckets, and decode-only NT gating") {
        CHECK(compute_router_act_launch_config(0u, 384u, 5120u) == RouterActLaunchConfig{0u, 0u, 0u, false});
        CHECK(compute_router_act_launch_config(4u, 0u, 5120u) == RouterActLaunchConfig{0u, 0u, 0u, false});
        CHECK(compute_router_act_launch_config(4u, 384u, 0u) == RouterActLaunchConfig{0u, 0u, 0u, false});

        // Decode (R == 1): non-temporal weight loads enabled.
        CHECK(
            compute_router_act_launch_config(1u, 384u, 5120u) ==
            RouterActLaunchConfig{1u, kRouterActBlockSize, 12u, true});
        // R > 1: non-temporal weight loads disabled.
        CHECK(
            compute_router_act_launch_config(2u, 384u, 5120u) ==
            RouterActLaunchConfig{2u, kRouterActBlockSize, 12u, false});
        CHECK(
            compute_router_act_launch_config(4u, 384u, 5120u) ==
            RouterActLaunchConfig{4u, kRouterActBlockSize, 12u, false});
        CHECK(
            compute_router_act_launch_config(5u, 384u, 5120u) ==
            RouterActLaunchConfig{5u, kRouterActBlockSize, 12u, false});

        // Grid cap.
        CHECK(
            compute_router_act_launch_config(kRouterMaxGridDim, 128u, 5120u) ==
            RouterActLaunchConfig{kRouterMaxGridDim, kRouterActBlockSize, 4u, false});
        CHECK(
            compute_router_act_launch_config(static_cast<std::size_t>(kRouterMaxGridDim) + 1u, 128u, 5120u) ==
            RouterActLaunchConfig{kRouterMaxGridDim, kRouterActBlockSize, 4u, false});
        CHECK(
            compute_router_act_launch_config(std::numeric_limits<std::size_t>::max(), 512u, 5120u) ==
            RouterActLaunchConfig{kRouterMaxGridDim, kRouterActBlockSize, 16u, false});

        // OWN buckets across E boundaries.
        CHECK(compute_router_act_launch_config(1u, 1u, 64u).own == 4u);
        CHECK(compute_router_act_launch_config(1u, 128u, 64u).own == 4u);
        CHECK(compute_router_act_launch_config(1u, 129u, 64u).own == 8u);
        CHECK(compute_router_act_launch_config(1u, 256u, 64u).own == 8u);
        CHECK(compute_router_act_launch_config(1u, 257u, 64u).own == 12u);
        CHECK(compute_router_act_launch_config(1u, 384u, 64u).own == 12u);
        CHECK(compute_router_act_launch_config(1u, 385u, 64u).own == 16u);
        CHECK(compute_router_act_launch_config(1u, kRouterMaxExperts, 64u).own == 16u);
    }

    TEST_CASE("compute_router_select_launch_config packs 4 rows per CTA, maps OWN, and caps grid") {
        CHECK(compute_router_select_launch_config(0u, 384u) == RouterSelectLaunchConfig{0u, 0u, 0u});
        CHECK(compute_router_select_launch_config(4u, 0u) == RouterSelectLaunchConfig{0u, 0u, 0u});

        CHECK(
            compute_router_select_launch_config(1u, 128u) == RouterSelectLaunchConfig{1u, kRouterSelectBlockSize, 4u});
        CHECK(
            compute_router_select_launch_config(4u, 128u) == RouterSelectLaunchConfig{1u, kRouterSelectBlockSize, 4u});
        CHECK(
            compute_router_select_launch_config(5u, 128u) == RouterSelectLaunchConfig{2u, kRouterSelectBlockSize, 4u});

        const std::size_t max_uncapped = static_cast<std::size_t>(kRouterMaxGridDim) * kRouterSelectRowsPerBlock;
        CHECK(
            compute_router_select_launch_config(max_uncapped, 384u) ==
            RouterSelectLaunchConfig{kRouterMaxGridDim, kRouterSelectBlockSize, 12u});
        CHECK(
            compute_router_select_launch_config(max_uncapped + 1u, 384u) ==
            RouterSelectLaunchConfig{kRouterMaxGridDim, kRouterSelectBlockSize, 12u});
        CHECK(
            compute_router_select_launch_config(std::numeric_limits<std::size_t>::max(), 512u) ==
            RouterSelectLaunchConfig{kRouterMaxGridDim, kRouterSelectBlockSize, 16u});

        // OWN buckets across E boundaries.
        CHECK(compute_router_select_launch_config(1u, 1u).own == 4u);
        CHECK(compute_router_select_launch_config(1u, 128u).own == 4u);
        CHECK(compute_router_select_launch_config(1u, 129u).own == 8u);
        CHECK(compute_router_select_launch_config(1u, 256u).own == 8u);
        CHECK(compute_router_select_launch_config(1u, 257u).own == 12u);
        CHECK(compute_router_select_launch_config(1u, 384u).own == 12u);
        CHECK(compute_router_select_launch_config(1u, 385u).own == 16u);
        CHECK(compute_router_select_launch_config(1u, kRouterMaxExperts).own == 16u);
    }

    TEST_CASE("validate_router_act_inputs accepts valid configs and rejects invalid contracts") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int bufs[8] = {};

        const Shape x_shape{4u, 5120u};
        const Shape w_shape{384u, 5120u};
        const Shape b_shape{384u};
        const Shape nw_shape{5120u};
        const Shape mask_shape{4u};
        const Shape out_shape{4u, 6u};

        const auto x = make_meta(x_shape, DataType::BF16, &dev0, &bufs[0]);
        const auto w = make_meta(w_shape, DataType::F32, &dev0, &bufs[1]);
        const auto b = make_meta(b_shape, DataType::F32, &dev0, &bufs[2]);
        const auto nw = make_meta(nw_shape, DataType::F32, &dev0, &bufs[3]);
        const auto bvl = make_meta(b_shape, DataType::F32, &dev0, &bufs[4]);
        const auto mask = make_meta(mask_shape, DataType::U8, &dev0, &bufs[5]);
        const auto picks = make_meta(out_shape, DataType::I32, &dev0, &bufs[6]);
        const auto weights = make_meta(out_shape, DataType::F32, &dev0, &bufs[7]);
        const RouterValidationParams params{};

        // Valid backbone with all optionals and preallocated outputs.
        CHECK(
            validate_router_act_inputs(x, w, b, params, &nw, &bvl, &mask, &picks, &weights, &dev0) ==
            RouterActDims{.rows = 4u, .experts = 384u, .dim = 5120u, .top_k = 6});

        // Valid alternative dtypes: F32 x, BF16 w_gate, BF16 norm_weight, I32 and BOOL image_mask.
        const auto x_f32 = make_meta(x_shape, DataType::F32, &dev0, &bufs[0]);
        const auto w_bf16 = make_meta(w_shape, DataType::BF16, &dev0, &bufs[1]);
        const auto nw_bf16 = make_meta(nw_shape, DataType::BF16, &dev0, &bufs[3]);
        const auto mask_i32 = make_meta(mask_shape, DataType::I32, &dev0, &bufs[5]);
        const auto mask_bool = make_meta(mask_shape, DataType::BOOL, &dev0, &bufs[5]);
        CHECK(
            validate_router_act_inputs(
                x_f32, w_bf16, b, params, &nw_bf16, &bvl, &mask_i32, nullptr, nullptr, nullptr) ==
            RouterActDims{4u, 384u, 5120u, 6});
        CHECK(
            validate_router_act_inputs(x, w, b, params, nullptr, &bvl, &mask_bool, &picks, &weights, &dev0) ==
            RouterActDims{4u, 384u, 5120u, 6});

        // Valid R == 0 no-op.
        const Shape x0_shape{0u, 5120u};
        const Shape mask0_shape{0u};
        const Shape out0_shape{0u, 6u};
        const auto x0 = make_meta(x0_shape, DataType::F32, &dev0, &bufs[0], 0u, 0u);
        const auto mask0 = make_meta(mask0_shape, DataType::U8, &dev0, &bufs[5], 0u, 0u);
        const auto picks0 = make_meta(out0_shape, DataType::I32, &dev0, &bufs[6], 0u, 0u);
        const auto weights0 = make_meta(out0_shape, DataType::F32, &dev0, &bufs[7], 0u, 0u);
        CHECK(
            validate_router_act_inputs(x0, w, b, params, &nw, &bvl, &mask0, &picks0, &weights0, &dev0) ==
            RouterActDims{0u, 384u, 5120u, 6});

        // Empty buffers.
        const auto empty_x = make_meta(x_shape, DataType::F32, &dev0, nullptr, 0u, 0u, StorageLayout::RowMajor, false);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(empty_x, w, b, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        const auto empty_w = make_meta(w_shape, DataType::F32, &dev0, nullptr, 0u, 0u, StorageLayout::RowMajor, false);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, empty_w, b, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        const auto empty_b = make_meta(b_shape, DataType::F32, &dev0, nullptr, 0u, 0u, StorageLayout::RowMajor, false);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, empty_b, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);

        // OpaquePacked rejected everywhere.
        const auto packed_x = make_meta(x_shape, DataType::BF16, &dev0, &bufs[0], 0u, 64u, StorageLayout::OpaquePacked);
        const auto packed_w = make_meta(w_shape, DataType::F32, &dev0, &bufs[1], 0u, 64u, StorageLayout::OpaquePacked);
        const auto packed_p =
            make_meta(out_shape, DataType::I32, &dev0, &bufs[6], 0u, 64u, StorageLayout::OpaquePacked);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(
                packed_x, w, b, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(
                x, packed_w, b, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, nullptr, nullptr, nullptr, &packed_p, &weights, &dev0),
            std::invalid_argument);

        // Device and stream mismatches.
        const auto w_dev1 = make_meta(w_shape, DataType::F32, &dev1, &bufs[1]);
        const auto nw_dev1 = make_meta(nw_shape, DataType::F32, &dev1, &bufs[3]);
        const auto bvl_dev1 = make_meta(b_shape, DataType::F32, &dev1, &bufs[4]);
        const auto picks_dev1 = make_meta(out_shape, DataType::I32, &dev1, &bufs[6]);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w_dev1, b, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, &nw_dev1, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, nullptr, &bvl_dev1, &mask, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, nullptr, nullptr, nullptr, &picks_dev1, &weights, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev1),
            std::invalid_argument);

        // Invalid dtypes.
        const auto x_f16 = make_meta(x_shape, DataType::F16, &dev0, &bufs[0]);
        const auto w_f16 = make_meta(w_shape, DataType::F16, &dev0, &bufs[1]);
        const auto b_bf16 = make_meta(b_shape, DataType::BF16, &dev0, &bufs[2]);
        const auto nw_f16 = make_meta(nw_shape, DataType::F16, &dev0, &bufs[3]);
        const auto bvl_bf16 = make_meta(b_shape, DataType::BF16, &dev0, &bufs[4]);
        const auto mask_f32 = make_meta(mask_shape, DataType::F32, &dev0, &bufs[5]);
        const auto picks_f32 = make_meta(out_shape, DataType::F32, &dev0, &bufs[6]);
        const auto weights_bf16 = make_meta(out_shape, DataType::BF16, &dev0, &bufs[7]);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x_f16, w, b, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w_f16, b, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b_bf16, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, &nw_f16, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, nullptr, &bvl_bf16, &mask, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, nullptr, &bvl, &mask_f32, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, nullptr, nullptr, nullptr, &picks_f32, &weights, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, nullptr, nullptr, nullptr, &picks, &weights_bf16, &dev0),
            std::invalid_argument);

        // Invalid ranks and shapes.
        const Shape rank1{5120u};
        const Shape rank3{2u, 2u, 5120u};
        const Shape zero_d{4u, 0u};
        const Shape bad_w_d{384u, 1024u};
        const Shape bad_e0{0u, 5120u};
        const Shape bad_e513{513u, 5120u};
        const Shape bad_b{128u};
        const Shape bad_nw{1024u};
        const Shape bad_mask{3u};
        const Shape bad_out{4u, 3u};
        const auto x_r1 = make_meta(rank1, DataType::F32, &dev0, &bufs[0]);
        const auto x_r3 = make_meta(rank3, DataType::F32, &dev0, &bufs[0]);
        const auto x_d0 = make_meta(zero_d, DataType::F32, &dev0, &bufs[0]);
        const auto w_bad_d = make_meta(bad_w_d, DataType::F32, &dev0, &bufs[1]);
        const auto w_e0 = make_meta(bad_e0, DataType::F32, &dev0, &bufs[1]);
        const auto w_e513 = make_meta(bad_e513, DataType::F32, &dev0, &bufs[1]);
        const auto b_e513 = make_meta(Shape{513u}, DataType::F32, &dev0, &bufs[2]);
        const auto b_bad = make_meta(bad_b, DataType::F32, &dev0, &bufs[2]);
        const auto nw_bad = make_meta(bad_nw, DataType::F32, &dev0, &bufs[3]);
        const auto mask_bad = make_meta(bad_mask, DataType::U8, &dev0, &bufs[5]);
        const auto out_bad = make_meta(bad_out, DataType::I32, &dev0, &bufs[6]);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x_r1, w, b, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x_r3, w, b, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x_d0, w, b, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w_bad_d, b, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w_e0, b, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(
                x, w_e513, b_e513, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b_bad, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, &nw_bad, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, nullptr, &bvl, &mask_bad, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, nullptr, nullptr, nullptr, &out_bad, &weights, &dev0),
            std::invalid_argument);

        // Parameter bounds: top_k, gate_temp, route_scale, norm_eps.
        {
            auto bad = params;
            bad.top_k = 0;
            CHECK_THROWS_AS(
                (void)validate_router_act_inputs(x, w, b, bad, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
                std::invalid_argument);
            bad.top_k = kRouterMaxTopK + 1;
            CHECK_THROWS_AS(
                (void)validate_router_act_inputs(x, w, b, bad, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
                std::invalid_argument);
            // top_k > E
            const Shape w_e4{4u, 5120u};
            const Shape b_e4{4u};
            const auto w4 = make_meta(w_e4, DataType::F32, &dev0, &bufs[1]);
            const auto b4 = make_meta(b_e4, DataType::F32, &dev0, &bufs[2]);
            bad.top_k = 5;
            CHECK_THROWS_AS(
                (void)validate_router_act_inputs(x, w4, b4, bad, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
                std::invalid_argument);
        }
        {
            const float bad_pos[] = {
                0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()};
            for (const float v : bad_pos) {
                auto bad_t = params;
                bad_t.gate_temp = v;
                CHECK_THROWS_AS(
                    (void)validate_router_act_inputs(
                        x, w, b, bad_t, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
                    std::invalid_argument);
                auto bad_s = params;
                bad_s.route_scale = v;
                CHECK_THROWS_AS(
                    (void)validate_router_act_inputs(
                        x, w, b, bad_s, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
                    std::invalid_argument);
            }
            const float bad_eps[] = {
                -1e-6f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()};
            for (const float v : bad_eps) {
                auto bad_e = params;
                bad_e.norm_eps = v;
                CHECK_THROWS_AS(
                    (void)validate_router_act_inputs(
                        x, w, b, bad_e, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
                    std::invalid_argument);
            }
            // norm_eps == 0.0f is allowed.
            auto zero_eps = params;
            zero_eps.norm_eps = 0.0f;
            CHECK(
                validate_router_act_inputs(x, w, b, zero_eps, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0) ==
                RouterActDims{4u, 384u, 5120u, 6});
        }

        // Unpaired bias_vl / image_mask and unpaired picks / weights.
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, nullptr, &bvl, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, nullptr, nullptr, &mask, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, nullptr, nullptr, nullptr, &picks, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, nullptr, nullptr, nullptr, nullptr, &weights, &dev0),
            std::invalid_argument);

        // Output aliasing: picks <-> weights and outputs <-> inputs/optionals (including partial byte overlap).
        const auto picks_alias_w = make_meta(out_shape, DataType::I32, &dev0, &bufs[7], 32u, 64u);
        const auto picks_alias_x = make_meta(out_shape, DataType::I32, &dev0, &bufs[0], 0u, 64u);
        const auto weights_alias_wgate = make_meta(out_shape, DataType::F32, &dev0, &bufs[1], 16u, 64u);
        const auto weights_alias_bias = make_meta(out_shape, DataType::F32, &dev0, &bufs[2], 0u, 64u);
        const auto picks_alias_nw = make_meta(out_shape, DataType::I32, &dev0, &bufs[3], 0u, 64u);
        const auto weights_alias_bvl = make_meta(out_shape, DataType::F32, &dev0, &bufs[4], 0u, 64u);
        const auto picks_alias_mask = make_meta(out_shape, DataType::I32, &dev0, &bufs[5], 0u, 64u);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, &nw, &bvl, &mask, &picks_alias_w, &weights, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, &nw, &bvl, &mask, &picks_alias_x, &weights, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, &nw, &bvl, &mask, &picks, &weights_alias_wgate, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, &nw, &bvl, &mask, &picks, &weights_alias_bias, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, &nw, &bvl, &mask, &picks_alias_nw, &weights, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, &nw, &bvl, &mask, &picks, &weights_alias_bvl, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_act_inputs(x, w, b, params, &nw, &bvl, &mask, &picks_alias_mask, &weights, &dev0),
            std::invalid_argument);

        // Non-overlapping views inside the same buffer ARE allowed.
        const auto picks_same_buf_disjoint = make_meta(out_shape, DataType::I32, &dev0, &bufs[0], 64u, 96u);
        const auto weights_same_buf_disjoint = make_meta(out_shape, DataType::F32, &dev0, &bufs[0], 160u, 96u);
        CHECK(
            validate_router_act_inputs(
                x,
                w,
                b,
                params,
                nullptr,
                nullptr,
                nullptr,
                &picks_same_buf_disjoint,
                &weights_same_buf_disjoint,
                &dev0) == RouterActDims{4u, 384u, 5120u, 6});
    }

    TEST_CASE("validate_router_select_inputs accepts valid configs and rejects norm_weight and invalid contracts") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int bufs[7] = {};

        const Shape logits_shape{4u, 128u};
        const Shape b_shape{128u};
        const Shape nw_shape{128u};
        const Shape mask_shape{4u};
        const Shape out_shape{4u, 3u};

        const auto logits = make_meta(logits_shape, DataType::F32, &dev0, &bufs[0]);
        const auto b = make_meta(b_shape, DataType::F32, &dev0, &bufs[1]);
        const auto nw = make_meta(nw_shape, DataType::F32, &dev0, &bufs[2]);
        const auto bvl = make_meta(b_shape, DataType::F32, &dev0, &bufs[3]);
        const auto mask = make_meta(mask_shape, DataType::I32, &dev0, &bufs[4]);
        const auto picks = make_meta(out_shape, DataType::I32, &dev0, &bufs[5]);
        const auto weights = make_meta(out_shape, DataType::F32, &dev0, &bufs[6]);

        RouterValidationParams params{};
        params.top_k = 3;

        CHECK(
            validate_router_select_inputs(logits, b, params, nullptr, &bvl, &mask, &picks, &weights, &dev0) ==
            RouterSelectDims{.rows = 4u, .experts = 128u, .top_k = 3});

        // norm_weight MUST be null on router_select.
        CHECK_THROWS_AS(
            (void)validate_router_select_inputs(logits, b, params, &nw, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);

        // Logits must be F32 (BF16 rejected).
        const auto logits_bf16 = make_meta(logits_shape, DataType::BF16, &dev0, &bufs[0]);
        CHECK_THROWS_AS(
            (void)validate_router_select_inputs(
                logits_bf16, b, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);

        // OpaquePacked, device/stream mismatch, E > 512, top_k > E, unpaired bias_vl/image_mask, aliasing.
        const auto packed_logits =
            make_meta(logits_shape, DataType::F32, &dev0, &bufs[0], 0u, 64u, StorageLayout::OpaquePacked);
        CHECK_THROWS_AS(
            (void)validate_router_select_inputs(
                packed_logits, b, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_select_inputs(logits, b, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev1),
            std::invalid_argument);
        const Shape logits_513{2u, 513u};
        const Shape b_513{513u};
        const auto l513 = make_meta(logits_513, DataType::F32, &dev0, &bufs[0]);
        const auto b513 = make_meta(b_513, DataType::F32, &dev0, &bufs[1]);
        CHECK_THROWS_AS(
            (void)validate_router_select_inputs(l513, b513, params, nullptr, nullptr, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_select_inputs(logits, b, params, nullptr, &bvl, nullptr, nullptr, nullptr, &dev0),
            std::invalid_argument);
        const auto picks_alias_logits = make_meta(out_shape, DataType::I32, &dev0, &bufs[0], 0u, 64u);
        const auto weights_alias_picks = make_meta(out_shape, DataType::F32, &dev0, &bufs[5], 0u, 64u);
        CHECK_THROWS_AS(
            (void)validate_router_select_inputs(
                logits, b, params, nullptr, nullptr, nullptr, &picks_alias_logits, &weights, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_router_select_inputs(
                logits, b, params, nullptr, nullptr, nullptr, &picks, &weights_alias_picks, &dev0),
            std::invalid_argument);

        // R == 0 no-op succeeds.
        const Shape l0_shape{0u, 128u};
        const Shape o0_shape{0u, 3u};
        const auto l0 = make_meta(l0_shape, DataType::F32, &dev0, &bufs[0], 0u, 0u);
        const auto p0 = make_meta(o0_shape, DataType::I32, &dev0, &bufs[5], 0u, 0u);
        const auto w0 = make_meta(o0_shape, DataType::F32, &dev0, &bufs[6], 0u, 0u);
        CHECK(
            validate_router_select_inputs(l0, b, params, nullptr, nullptr, nullptr, &p0, &w0, &dev0) ==
            RouterSelectDims{0u, 128u, 3});
    }
}

TEST_SUITE("device") {
    TEST_CASE("router_select matches fp64 ref on backbone, DSpark, and general (R, E, k) shapes") {
        amiom::Device device(0);

        struct CaseCfg {
            std::size_t rows;
            std::size_t experts;
            std::int32_t top_k;
            float route_scale;
            float gate_temp;
            bool norm_topk_prob;
            std::uint32_t seed;
        };

        const std::vector<CaseCfg> cases = {
            // Backbone (E=384, k=6)
            {1u, 384u, 6, 1.5f, 1.0f, true, 101u},
            {7u, 384u, 6, 1.5f, 1.0f, true, 102u},
            // DSpark (E=128, k=3)
            {1u, 128u, 3, 1.5f, 1.0f, true, 103u},
            {9u, 128u, 3, 1.5f, 1.0f, false, 104u},
            // General E across OWN={4,8,12,16} and k={1,3,6,32} + gate_temp != 1.0
            {5u, 1u, 1, 2.25f, 1.0f, true, 105u},
            {6u, 17u, 3, 1.2f, 0.7f, true, 106u},
            {5u, 129u, 6, 1.5f, 1.3f, true, 107u},
            {4u, 257u, 1, 1.75f, 0.85f, true, 108u},
            {3u, 512u, 32, 1.5f, 1.25f, true, 109u},
            {3u, 512u, 32, 1.5f, 1.25f, false, 110u},
        };

        for (const CaseCfg& c : cases) {
            const auto logits_h = make_seeded_floats(c.rows * c.experts, c.seed, -8.0f, 8.0f);
            const auto bias_h = make_seeded_floats(c.experts, c.seed + 1000u, -0.5f, 0.5f);

            const auto logits_d =
                amiom::Tensor::from_vector<float>(logits_h, Shape{c.rows, c.experts}, DataType::F32, device);
            const auto bias_d = amiom::Tensor::from_vector<float>(bias_h, Shape{c.experts}, DataType::F32, device);

            RouterActParams params{};
            params.top_k = c.top_k;
            params.route_scale = c.route_scale;
            params.gate_temp = c.gate_temp;
            params.norm_topk_prob = c.norm_topk_prob;

            const auto ref = ref_router_select_f64(
                logits_h,
                bias_h,
                nullptr,
                nullptr,
                c.rows,
                c.experts,
                c.top_k,
                c.route_scale,
                c.gate_temp,
                c.norm_topk_prob);

            // Allocating overload.
            const auto alloc_res = amiom::ops::router_select(logits_d, bias_d, params);
            check_router_outputs(alloc_res.picks.to_vector<std::int32_t>(), alloc_res.weights.to_vector<float>(), ref);

            // Preallocated overload.
            auto picks_d =
                amiom::create_device_tensor(Shape{c.rows, static_cast<std::size_t>(c.top_k)}, DataType::I32, device);
            auto weights_d =
                amiom::create_device_tensor(Shape{c.rows, static_cast<std::size_t>(c.top_k)}, DataType::F32, device);
            amiom::ops::router_select(logits_d, bias_d, picks_d, weights_d, params);
            check_router_outputs(picks_d.to_vector<std::int32_t>(), weights_d.to_vector<float>(), ref);
        }

        // R == 0 no-op succeeds cleanly.
        const auto empty_logits = amiom::create_device_tensor(Shape{0u, 384u}, DataType::F32, device);
        const auto bias_d = amiom::zeros(Shape{384u}, DataType::F32, device);
        const auto res0 = amiom::ops::router_select(empty_logits, bias_d);
        CHECK(res0.picks.shape() == Shape{0u, 6u});
        CHECK(res0.weights.shape() == Shape{0u, 6u});
        auto p0 = amiom::create_device_tensor(Shape{0u, 6u}, DataType::I32, device);
        auto w0 = amiom::create_device_tensor(Shape{0u, 6u}, DataType::F32, device);
        amiom::ops::router_select(empty_logits, bias_d, p0, w0);
        device.compute_stream().synchronize();
    }

    TEST_CASE("router_select bias_vl and image_mask swap across I32, U8, and BOOL") {
        amiom::Device device(0);
        constexpr std::size_t kRows = 6u;
        constexpr std::size_t kExperts = 384u;
        constexpr std::int32_t kTopK = 6;

        const auto logits_h = make_seeded_floats(kRows * kExperts, 201u, -4.0f, 4.0f);
        const auto bias_h = make_seeded_floats(kExperts, 202u, -1.0f, 1.0f);
        const auto bias_vl_h = make_seeded_floats(kExperts, 203u, -1.0f, 1.0f);
        const std::vector<bool> mask_bool_v = {false, true, false, true, true, false};

        const auto logits_d =
            amiom::Tensor::from_vector<float>(logits_h, Shape{kRows, kExperts}, DataType::F32, device);
        const auto bias_d = amiom::Tensor::from_vector<float>(bias_h, Shape{kExperts}, DataType::F32, device);
        const auto bias_vl_d = amiom::Tensor::from_vector<float>(bias_vl_h, Shape{kExperts}, DataType::F32, device);

        const auto ref =
            ref_router_select_f64(logits_h, bias_h, &bias_vl_h, &mask_bool_v, kRows, kExperts, kTopK, 1.5f, 1.0f, true);

        // I32 mask (including nonzero != 1 and negative values).
        const std::vector<std::int32_t> mask_i32_h = {0, 1, 0, -5, 42, 0};
        const auto mask_i32_d =
            amiom::Tensor::from_vector<std::int32_t>(mask_i32_h, Shape{kRows}, DataType::I32, device);
        RouterActParams params{};
        params.top_k = kTopK;
        params.bias_vl = &bias_vl_d;
        params.image_mask = &mask_i32_d;
        const auto res_i32 = amiom::ops::router_select(logits_d, bias_d, params);
        check_router_outputs(res_i32.picks.to_vector<std::int32_t>(), res_i32.weights.to_vector<float>(), ref);

        // U8 mask.
        const std::vector<std::uint8_t> mask_u8_h = {0u, 1u, 0u, 255u, 7u, 0u};
        const auto mask_u8_d = amiom::Tensor::from_vector<std::uint8_t>(mask_u8_h, Shape{kRows}, DataType::U8, device);
        params.image_mask = &mask_u8_d;
        const auto res_u8 = amiom::ops::router_select(logits_d, bias_d, params);
        check_router_outputs(res_u8.picks.to_vector<std::int32_t>(), res_u8.weights.to_vector<float>(), ref);

        // BOOL mask.
        const std::vector<std::uint8_t> mask_b_h = {0u, 1u, 0u, 1u, 1u, 0u};
        const auto mask_b_d = amiom::Tensor::from_vector<std::uint8_t>(mask_b_h, Shape{kRows}, DataType::BOOL, device);
        params.image_mask = &mask_b_d;
        const auto res_b = amiom::ops::router_select(logits_d, bias_d, params);
        check_router_outputs(res_b.picks.to_vector<std::int32_t>(), res_b.weights.to_vector<float>(), ref);
    }

    TEST_CASE("router_select piecewise softplus regimes, exact ties, -0.0/+0.0, and NaN/-inf injection") {
        amiom::Device device(0);
        constexpr std::size_t kExperts = 128u;
        constexpr std::int32_t kTopK = 6;
        constexpr std::size_t kRows = 5u;

        std::vector<float> logits_h(kRows * kExperts, -30.0f);
        std::vector<float> bias_h(kExperts, 0.0f);

        // Row 0: all 3 softplus regimes (z > 20, -10 <= z <= 20, z < -10) with distinct ranks.
        logits_h[0u * kExperts + 10u] = 25.0f;    // z > 20 linear tail
        logits_h[0u * kExperts + 33u] = 20.5f;    // z > 20 just above threshold
        logits_h[0u * kExperts + 65u] = 0.5f;     // middle log1p regime
        logits_h[0u * kExperts + 99u] = -10.0f;   // boundary -10.0
        logits_h[0u * kExperts + 100u] = -10.5f;  // z < -10 quadratic tail
        logits_h[0u * kExperts + 127u] = -18.0f;  // deep negative tail

        // Row 1: exact equal-key ties across lanes and OWN slots -> must pick lowest IDs.
        for (std::size_t e = 0u; e < kExperts; ++e) {
            logits_h[1u * kExperts + e] = 1.25f;
        }
        // Experts 5, 37, 69, 101 share lane 5; 2, 34 share lane 2 -> top 6 must be 0, 1, 2, 3, 4, 5.
        // Raise a specific tied subset {101, 69, 37, 5, 34, 2, 127, 95} to exact same logit 3.0f.
        const std::vector<std::size_t> tied_ids = {101u, 69u, 37u, 5u, 34u, 2u, 127u, 95u};
        for (const std::size_t e : tied_ids) {
            logits_h[1u * kExperts + e] = 3.0f;
        }

        // Row 2: -0.0f vs +0.0f tie breaking (via z = -1000 -> s = 0.0f in both F32 and F64, bias = -0.0/+0.0).
        for (std::size_t e = 0u; e < kExperts; ++e) {
            logits_h[2u * kExperts + e] = std::numeric_limits<float>::quiet_NaN();
        }
        for (const std::size_t e : {3u, 12u, 35u, 44u, 67u, 76u, 99u, 108u}) {
            logits_h[2u * kExperts + e] = -1000.0f;
        }
        // Make bias = -0.0f on odd experts and +0.0f on even experts to verify -0.0f == +0.0f normalization.
        for (std::size_t e = 0u; e < kExperts; ++e) {
            bias_h[e] = ((e & 1u) != 0u) ? -0.0f : 0.0f;
        }

        // Row 3: NaN injection on all but 7 finite experts (finite keys must always beat NaN).
        for (std::size_t e = 0u; e < kExperts; ++e) {
            logits_h[3u * kExperts + e] = std::numeric_limits<float>::quiet_NaN();
        }
        logits_h[3u * kExperts + 11u] = -5.0f;
        logits_h[3u * kExperts + 22u] = -2.0f;
        logits_h[3u * kExperts + 33u] = 0.0f;
        logits_h[3u * kExperts + 44u] = 1.0f;
        logits_h[3u * kExperts + 55u] = 2.0f;
        logits_h[3u * kExperts + 66u] = 3.0f;
        logits_h[3u * kExperts + 77u] = -8.0f;

        // Row 4: fewer than k finite keys (only 2 finite, rest NaN -> remaining 4 slots emit pick=-1, weight=0.0f).
        for (std::size_t e = 0u; e < kExperts; ++e) {
            logits_h[4u * kExperts + e] = std::numeric_limits<float>::quiet_NaN();
        }
        logits_h[4u * kExperts + 88u] = 2.5f;
        logits_h[4u * kExperts + 19u] = 4.0f;

        const auto logits_d =
            amiom::Tensor::from_vector<float>(logits_h, Shape{kRows, kExperts}, DataType::F32, device);
        const auto bias_d = amiom::Tensor::from_vector<float>(bias_h, Shape{kExperts}, DataType::F32, device);

        RouterActParams params{};
        params.top_k = kTopK;
        const auto res = amiom::ops::router_select(logits_d, bias_d, params);
        const auto ref = ref_router_select_f64(
            logits_h, bias_h, nullptr, nullptr, kRows, kExperts, kTopK, params.route_scale, params.gate_temp, true);

        const auto got_picks = res.picks.to_vector<std::int32_t>();
        const auto got_weights = res.weights.to_vector<float>();
        check_router_outputs(got_picks, got_weights, ref);

        // Explicit spot checks on ties and < k finite slots.
        constexpr std::size_t kTopKSz = static_cast<std::size_t>(kTopK);
        CHECK(got_picks[1u * kTopKSz + 0u] == 2);
        CHECK(got_picks[1u * kTopKSz + 1u] == 5);
        CHECK(got_picks[1u * kTopKSz + 2u] == 34);
        CHECK(got_picks[1u * kTopKSz + 3u] == 37);
        CHECK(got_picks[1u * kTopKSz + 4u] == 69);
        CHECK(got_picks[1u * kTopKSz + 5u] == 95);

        CHECK(got_picks[4u * kTopKSz + 0u] == 19);
        CHECK(got_picks[4u * kTopKSz + 1u] == 88);
        for (std::size_t j = 2u; j < kTopKSz; ++j) {
            CHECK(got_picks[4u * kTopKSz + j] == -1);
            CHECK(got_weights[4u * kTopKSz + j] == 0.0f);
        }

        // Also test explicit -inf in bias (so choice = s + (-inf) = -inf) and -0.0f vs +0.0f with s = 0.0f.
        std::vector<float> logits_inf(2u * kExperts, -1000.0f);  // s = 0.0f in F32 and F64
        std::vector<float> bias_inf(kExperts, -std::numeric_limits<float>::infinity());
        // Only 3 experts have finite bias; two of them tie at -0.0f vs +0.0f.
        bias_inf[40u] = +0.0f;
        bias_inf[8u] = -0.0f;
        bias_inf[120u] = -1.5f;  // finite negative choice still beats -inf!
        logits_inf[1u * kExperts + 8u] = 2.0f;
        logits_inf[1u * kExperts + 40u] = 2.0f;
        logits_inf[1u * kExperts + 120u] = 0.5f;

        const auto li_d = amiom::Tensor::from_vector<float>(logits_inf, Shape{2u, kExperts}, DataType::F32, device);
        const auto bi_d = amiom::Tensor::from_vector<float>(bias_inf, Shape{kExperts}, DataType::F32, device);
        const auto res_inf = amiom::ops::router_select(li_d, bi_d, params);
        const auto ref_inf = ref_router_select_f64(
            logits_inf, bias_inf, nullptr, nullptr, 2u, kExperts, kTopK, params.route_scale, params.gate_temp, true);
        const auto got_inf_picks = res_inf.picks.to_vector<std::int32_t>();
        const auto got_inf_weights = res_inf.weights.to_vector<float>();
        check_router_outputs(got_inf_picks, got_inf_weights, ref_inf);
        CHECK(got_inf_picks[0] == 8);
        CHECK(got_inf_picks[1] == 40);
        CHECK(got_inf_picks[2] == 120);
        CHECK(got_inf_picks[3] == -1);
        CHECK(got_inf_weights[3] == 0.0f);

        // Dedicated z < -10 checks where all active experts stay in the quadratic tail so rel_l2 <= 1e-5
        // directly constrains the z < -10 branch without masking from larger positive logits.
        const std::vector<std::vector<float>> neg_tail_sets = {
            {-10.05f, -10.5f, -11.0f, -11.5f, -12.0f, -13.0f},
            {-15.0f, -16.0f, -17.0f, -18.0f, -19.0f, -20.0f},
        };
        const std::vector<float> zero_bias(kExperts, 0.0f);
        const auto zero_bias_d = amiom::Tensor::from_vector<float>(zero_bias, Shape{kExperts}, DataType::F32, device);
        for (const auto& z_vals : neg_tail_sets) {
            std::vector<float> neg_logits(kExperts, -40.0f);
            for (std::size_t j = 0u; j < z_vals.size(); ++j) {
                neg_logits[7u + j * 19u] = z_vals[j];
            }
            const auto neg_logits_d =
                amiom::Tensor::from_vector<float>(neg_logits, Shape{1u, kExperts}, DataType::F32, device);
            for (const bool norm_prob : {true, false}) {
                RouterActParams tail_params{};
                tail_params.top_k = kTopK;
                tail_params.norm_topk_prob = norm_prob;
                const auto res_neg = amiom::ops::router_select(neg_logits_d, zero_bias_d, tail_params);
                const auto ref_neg = ref_router_select_f64(
                    neg_logits,
                    zero_bias,
                    nullptr,
                    nullptr,
                    1u,
                    kExperts,
                    kTopK,
                    tail_params.route_scale,
                    tail_params.gate_temp,
                    norm_prob);
                check_router_outputs(
                    res_neg.picks.to_vector<std::int32_t>(), res_neg.weights.to_vector<float>(), ref_neg);
            }
        }
    }

    TEST_CASE("router_act matches fp64 ref on backbone, DSpark, decode/prefill R, and all (x, w_gate) dtypes") {
        amiom::Device device(0);

        struct ActCase {
            std::size_t rows;
            std::size_t experts;
            std::size_t dim;
            std::int32_t top_k;
            DataType x_dtype;
            DataType w_dtype;
            bool use_norm;
            DataType nw_dtype;
            bool use_vl;
            DataType mask_dtype;
            float gate_temp;
            bool norm_topk_prob;
            std::uint32_t seed;
        };

        const std::vector<ActCase> cases = {
            // Backbone decode (R=1 -> UseNT=true) and prefill (R=7, R=16 -> UseNT=false), all 4 (x, w_gate) combos.
            {1u,
             384u,
             5120u,
             6,
             DataType::BF16,
             DataType::F32,
             false,
             DataType::F32,
             false,
             DataType::U8,
             1.0f,
             true,
             301u},
            {1u,
             384u,
             5120u,
             6,
             DataType::BF16,
             DataType::BF16,
             true,
             DataType::F32,
             true,
             DataType::U8,
             1.0f,
             true,
             302u},
            {7u,
             384u,
             5120u,
             6,
             DataType::F32,
             DataType::F32,
             true,
             DataType::BF16,
             true,
             DataType::I32,
             1.2f,
             true,
             303u},
            {16u,
             384u,
             5120u,
             6,
             DataType::F32,
             DataType::BF16,
             false,
             DataType::F32,
             false,
             DataType::BOOL,
             0.8f,
             false,
             304u},
            // DSpark (E=128, k=3, D=5120)
            {1u,
             128u,
             5120u,
             3,
             DataType::BF16,
             DataType::F32,
             true,
             DataType::F32,
             false,
             DataType::U8,
             1.0f,
             true,
             305u},
            {7u,
             128u,
             5120u,
             3,
             DataType::BF16,
             DataType::BF16,
             true,
             DataType::BF16,
             true,
             DataType::BOOL,
             1.0f,
             true,
             306u},
            // Non-aligned D in {1, 7, 33, 1025} across OWN={4, 8, 12, 16}
            {1u, 16u, 1u, 4, DataType::F32, DataType::F32, false, DataType::F32, false, DataType::U8, 1.0f, true, 307u},
            {1u,
             129u,
             7u,
             6,
             DataType::BF16,
             DataType::BF16,
             true,
             DataType::BF16,
             false,
             DataType::U8,
             1.0f,
             true,
             308u},
            {5u,
             257u,
             33u,
             6,
             DataType::F32,
             DataType::BF16,
             true,
             DataType::F32,
             true,
             DataType::I32,
             1.1f,
             true,
             309u},
            {3u,
             512u,
             1025u,
             8,
             DataType::BF16,
             DataType::F32,
             true,
             DataType::F32,
             false,
             DataType::U8,
             1.0f,
             true,
             310u},
        };

        for (const ActCase& c : cases) {
            const auto x_raw = make_seeded_floats(c.rows * c.dim, c.seed, -1.0f, 1.0f);
            const auto w_raw = make_seeded_floats(c.experts * c.dim, c.seed + 100u, -0.25f, 0.25f);
            const auto b_h = make_seeded_floats(c.experts, c.seed + 200u, -0.4f, 0.4f);

            std::vector<float> x_q;
            std::vector<float> w_q;
            const auto x_d = upload_float_tensor(x_raw, Shape{c.rows, c.dim}, c.x_dtype, device, &x_q);
            const auto w_d = upload_float_tensor(w_raw, Shape{c.experts, c.dim}, c.w_dtype, device, &w_q);
            const auto b_d = amiom::Tensor::from_vector<float>(b_h, Shape{c.experts}, DataType::F32, device);

            std::vector<float> nw_q;
            amiom::Tensor nw_d;
            if (c.use_norm) {
                const auto nw_raw = make_seeded_floats(c.dim, c.seed + 300u, 0.5f, 1.5f);
                nw_d = upload_float_tensor(nw_raw, Shape{c.dim}, c.nw_dtype, device, &nw_q);
            }

            std::vector<float> bvl_h;
            std::vector<bool> mask_b;
            amiom::Tensor bvl_d;
            amiom::Tensor mask_d;
            if (c.use_vl) {
                bvl_h = make_seeded_floats(c.experts, c.seed + 400u, -0.4f, 0.4f);
                bvl_d = amiom::Tensor::from_vector<float>(bvl_h, Shape{c.experts}, DataType::F32, device);
                mask_b.resize(c.rows);
                for (std::size_t r = 0u; r < c.rows; ++r) {
                    mask_b[r] = ((r & 1u) != 0u);
                }
                if (c.mask_dtype == DataType::I32) {
                    std::vector<std::int32_t> m(c.rows);
                    for (std::size_t r = 0u; r < c.rows; ++r) {
                        m[r] = mask_b[r] ? 3 : 0;
                    }
                    mask_d = amiom::Tensor::from_vector<std::int32_t>(m, Shape{c.rows}, DataType::I32, device);
                } else {
                    std::vector<std::uint8_t> m(c.rows);
                    for (std::size_t r = 0u; r < c.rows; ++r) {
                        m[r] = mask_b[r] ? 1u : 0u;
                    }
                    mask_d = amiom::Tensor::from_vector<std::uint8_t>(m, Shape{c.rows}, c.mask_dtype, device);
                }
            }

            RouterActParams params{};
            params.top_k = c.top_k;
            params.gate_temp = c.gate_temp;
            params.norm_topk_prob = c.norm_topk_prob;
            params.norm_weight = c.use_norm ? &nw_d : nullptr;
            params.bias_vl = c.use_vl ? &bvl_d : nullptr;
            params.image_mask = c.use_vl ? &mask_d : nullptr;

            std::vector<float> ref_logits_f32;
            const auto ref = ref_router_act_f64(
                x_q,
                w_q,
                b_h,
                c.use_norm ? &nw_q : nullptr,
                c.use_vl ? &bvl_h : nullptr,
                c.use_vl ? &mask_b : nullptr,
                c.rows,
                c.experts,
                c.dim,
                c.top_k,
                params.route_scale,
                params.gate_temp,
                params.norm_eps,
                params.norm_topk_prob,
                &ref_logits_f32);

            // Allocating overload.
            const auto res = amiom::ops::router_act(x_d, w_d, b_d, params);
            check_router_outputs(res.picks.to_vector<std::int32_t>(), res.weights.to_vector<float>(), ref);

            // Preallocated overload.
            auto picks_d =
                amiom::create_device_tensor(Shape{c.rows, static_cast<std::size_t>(c.top_k)}, DataType::I32, device);
            auto weights_d =
                amiom::create_device_tensor(Shape{c.rows, static_cast<std::size_t>(c.top_k)}, DataType::F32, device);
            amiom::ops::router_act(x_d, w_d, b_d, picks_d, weights_d, params);
            check_router_outputs(picks_d.to_vector<std::int32_t>(), weights_d.to_vector<float>(), ref);

            // Cross-check router_act vs router_select on the reference logits for the first backbone case.
            if (c.seed == 301u || c.seed == 303u) {
                const auto logits_d =
                    amiom::Tensor::from_vector<float>(ref_logits_f32, Shape{c.rows, c.experts}, DataType::F32, device);
                RouterActParams sel_params = params;
                sel_params.norm_weight = nullptr;
                const auto sel_res = amiom::ops::router_select(logits_d, b_d, sel_params);
                CHECK(res.picks.to_vector<std::int32_t>() == sel_res.picks.to_vector<std::int32_t>());
            }
        }

        // R == 0 no-op succeeds cleanly.
        const auto x0 = amiom::create_device_tensor(Shape{0u, 5120u}, DataType::BF16, device);
        const auto w0 = amiom::zeros(Shape{384u, 5120u}, DataType::F32, device);
        const auto b0 = amiom::zeros(Shape{384u}, DataType::F32, device);
        const auto res0 = amiom::ops::router_act(x0, w0, b0);
        CHECK(res0.picks.shape() == Shape{0u, 6u});
        CHECK(res0.weights.shape() == Shape{0u, 6u});
        auto p0 = amiom::create_device_tensor(Shape{0u, 6u}, DataType::I32, device);
        auto wt0 = amiom::create_device_tensor(Shape{0u, 6u}, DataType::F32, device);
        amiom::ops::router_act(x0, w0, b0, p0, wt0);
        device.compute_stream().synchronize();
    }

    TEST_CASE("router_act deterministic lowest-ID tie-break with identical weight rows") {
        amiom::Device device(0);
        constexpr std::size_t kRows = 3u;
        constexpr std::size_t kExperts = 384u;
        constexpr std::size_t kDim = 256u;
        constexpr std::int32_t kTopK = 6;

        const auto x_h = make_seeded_floats(kRows * kDim, 401u, 0.25f, 1.0f);
        std::vector<float> w_h(kExperts * kDim, -0.05f);
        std::vector<float> b_h(kExperts, 0.0f);

        // Give 8 experts across different lanes & OWN slots the exact same positive weight row and bias.
        const std::vector<std::size_t> tied = {350u, 222u, 94u, 30u, 193u, 65u, 1u, 383u};
        const auto strong_row = make_seeded_floats(kDim, 402u, 0.2f, 0.6f);
        for (const std::size_t e : tied) {
            std::copy(strong_row.begin(), strong_row.end(), w_h.begin() + static_cast<std::ptrdiff_t>(e * kDim));
            b_h[e] = 0.25f;
        }

        const auto x_d = amiom::Tensor::from_vector<float>(x_h, Shape{kRows, kDim}, DataType::F32, device);
        const auto w_d = amiom::Tensor::from_vector<float>(w_h, Shape{kExperts, kDim}, DataType::F32, device);
        const auto b_d = amiom::Tensor::from_vector<float>(b_h, Shape{kExperts}, DataType::F32, device);

        RouterActParams params{};
        params.top_k = kTopK;
        const auto res = amiom::ops::router_act(x_d, w_d, b_d, params);
        const auto ref = ref_router_act_f64(
            x_h,
            w_h,
            b_h,
            nullptr,
            nullptr,
            nullptr,
            kRows,
            kExperts,
            kDim,
            kTopK,
            params.route_scale,
            1.0f,
            1e-20f,
            true);

        const auto got_picks = res.picks.to_vector<std::int32_t>();
        const auto got_weights = res.weights.to_vector<float>();
        check_router_outputs(got_picks, got_weights, ref);

        // Lowest 6 IDs from {1, 30, 65, 94, 193, 222, 350, 383} on every row.
        const std::vector<std::int32_t> expected_row = {1, 30, 65, 94, 193, 222};
        for (std::size_t r = 0u; r < kRows; ++r) {
            for (std::size_t j = 0u; j < static_cast<std::size_t>(kTopK); ++j) {
                CHECK(got_picks[r * static_cast<std::size_t>(kTopK) + j] == expected_row[j]);
            }
        }
    }

    TEST_CASE("router_act and router_select accept aligned non-zero-offset Tensor::view() operands") {
        amiom::Device device(0);
        constexpr std::size_t kRows = 3u;
        constexpr std::size_t kExperts = 136u;
        constexpr std::size_t kDim = 128u;
        constexpr std::int32_t kTopK = 6;
        constexpr std::int32_t kPoisonPick = -777;
        const float kPoisonWeight = std::bit_cast<float>(0x7fc01234u);

        auto make_padded_f32_view = [&](const std::vector<float>& vals, std::size_t lead_elems, Shape shape) {
            std::vector<float> buf(lead_elems + vals.size() + 3u, -999.0f);
            std::copy(vals.begin(), vals.end(), buf.begin() + static_cast<std::ptrdiff_t>(lead_elems));
            auto base = amiom::Tensor::from_vector<float>(buf, Shape{buf.size()}, DataType::F32, device);
            return base.view(lead_elems * sizeof(float), std::move(shape), DataType::F32);
        };

        auto make_padded_bf16_view =
            [&](const std::vector<float>& vals, std::size_t lead_elems, Shape shape, std::vector<float>* quantized) {
                const auto bf = to_bf16_vec(vals, quantized);
                std::vector<std::uint16_t> buf(lead_elems + bf.size() + 5u, 0xffffu);
                std::copy(bf.begin(), bf.end(), buf.begin() + static_cast<std::ptrdiff_t>(lead_elems));
                auto base = amiom::Tensor::from_vector<std::uint16_t>(buf, Shape{buf.size()}, DataType::BF16, device);
                return base.view(lead_elems * sizeof(std::uint16_t), std::move(shape), DataType::BF16);
            };

        const auto x_raw = make_seeded_floats(kRows * kDim, 501u, -1.0f, 1.0f);
        const auto w_raw = make_seeded_floats(kExperts * kDim, 502u, -0.3f, 0.3f);
        const auto nw_raw = make_seeded_floats(kDim, 503u, 0.5f, 1.5f);
        const auto b_h = make_seeded_floats(kExperts, 504u, -0.4f, 0.4f);
        const auto bvl_h = make_seeded_floats(kExperts, 505u, -0.4f, 0.4f);
        const std::vector<bool> mask_b = {false, true, true};

        // Case A: non-16B-aligned 4B offsets on F32 tensors + I32 image_mask.
        {
            const auto x_v = make_padded_f32_view(x_raw, 1u, Shape{kRows, kDim});
            const auto w_v = make_padded_f32_view(w_raw, 1u, Shape{kExperts, kDim});
            const auto nw_v = make_padded_f32_view(nw_raw, 1u, Shape{kDim});
            const auto b_v = make_padded_f32_view(b_h, 1u, Shape{kExperts});
            const auto bvl_v = make_padded_f32_view(bvl_h, 1u, Shape{kExperts});

            const std::vector<std::int32_t> mask_buf = {99, 0, 1, -2, 88};
            const auto mask_base =
                amiom::Tensor::from_vector<std::int32_t>(mask_buf, Shape{mask_buf.size()}, DataType::I32, device);
            const auto mask_v = mask_base.view(sizeof(std::int32_t), Shape{kRows}, DataType::I32);

            const std::size_t out_row_elems = static_cast<std::size_t>(kTopK);
            const std::vector<std::int32_t> picks_init((kRows + 2u) * out_row_elems, kPoisonPick);
            const std::vector<float> weights_init((kRows + 2u) * out_row_elems, kPoisonWeight);
            auto picks_base = amiom::Tensor::from_vector<std::int32_t>(
                picks_init, Shape{kRows + 2u, out_row_elems}, DataType::I32, device);
            auto weights_base = amiom::Tensor::from_vector<float>(
                weights_init, Shape{kRows + 2u, out_row_elems}, DataType::F32, device);
            auto picks_v =
                picks_base.view(out_row_elems * sizeof(std::int32_t), Shape{kRows, out_row_elems}, DataType::I32);
            auto weights_v =
                weights_base.view(out_row_elems * sizeof(float), Shape{kRows, out_row_elems}, DataType::F32);

            RouterActParams params{};
            params.top_k = kTopK;
            params.norm_weight = &nw_v;
            params.bias_vl = &bvl_v;
            params.image_mask = &mask_v;

            amiom::ops::router_act(x_v, w_v, b_v, picks_v, weights_v, params);

            std::vector<float> ref_logits;
            const auto ref = ref_router_act_f64(
                x_raw,
                w_raw,
                b_h,
                &nw_raw,
                &bvl_h,
                &mask_b,
                kRows,
                kExperts,
                kDim,
                kTopK,
                params.route_scale,
                params.gate_temp,
                params.norm_eps,
                params.norm_topk_prob,
                &ref_logits);
            check_router_outputs(picks_v.to_vector<std::int32_t>(), weights_v.to_vector<float>(), ref);

            // Flanking poisoned pad rows must remain untouched.
            const auto all_picks = picks_base.to_vector<std::int32_t>();
            const auto all_weights = weights_base.to_vector<float>();
            for (std::size_t j = 0u; j < out_row_elems; ++j) {
                CHECK(all_picks[j] == kPoisonPick);
                CHECK(all_picks[(kRows + 1u) * out_row_elems + j] == kPoisonPick);
                CHECK(std::bit_cast<std::uint32_t>(all_weights[j]) == std::bit_cast<std::uint32_t>(kPoisonWeight));
                CHECK(
                    std::bit_cast<std::uint32_t>(all_weights[(kRows + 1u) * out_row_elems + j]) ==
                    std::bit_cast<std::uint32_t>(kPoisonWeight));
            }

            // Also check router_select on 4B-offset logits view.
            const auto logits_v = make_padded_f32_view(ref_logits, 1u, Shape{kRows, kExperts});
            RouterActParams sel_params = params;
            sel_params.norm_weight = nullptr;
            const auto sel_res = amiom::ops::router_select(logits_v, b_v, sel_params);
            check_router_outputs(sel_res.picks.to_vector<std::int32_t>(), sel_res.weights.to_vector<float>(), ref);
        }

        // Case B: non-16B-aligned 2B offsets on BF16 tensors + 1B-offset U8 image_mask.
        {
            std::vector<float> x_q;
            std::vector<float> w_q;
            std::vector<float> nw_q;
            const auto x_v = make_padded_bf16_view(x_raw, 1u, Shape{kRows, kDim}, &x_q);
            const auto w_v = make_padded_bf16_view(w_raw, 1u, Shape{kExperts, kDim}, &w_q);
            const auto nw_v = make_padded_bf16_view(nw_raw, 1u, Shape{kDim}, &nw_q);
            const auto b_v = make_padded_f32_view(b_h, 3u, Shape{kExperts});
            const auto bvl_v = make_padded_f32_view(bvl_h, 3u, Shape{kExperts});

            const std::vector<std::uint8_t> mask_buf = {77u, 0u, 1u, 1u, 66u};
            const auto mask_base =
                amiom::Tensor::from_vector<std::uint8_t>(mask_buf, Shape{mask_buf.size()}, DataType::U8, device);
            const auto mask_v = mask_base.view(1u, Shape{kRows}, DataType::U8);

            RouterActParams params{};
            params.top_k = kTopK;
            params.norm_weight = &nw_v;
            params.bias_vl = &bvl_v;
            params.image_mask = &mask_v;

            const auto res = amiom::ops::router_act(x_v, w_v, b_v, params);
            const auto ref = ref_router_act_f64(
                x_q,
                w_q,
                b_h,
                &nw_q,
                &bvl_h,
                &mask_b,
                kRows,
                kExperts,
                kDim,
                kTopK,
                params.route_scale,
                params.gate_temp,
                params.norm_eps,
                params.norm_topk_prob);
            check_router_outputs(res.picks.to_vector<std::int32_t>(), res.weights.to_vector<float>(), ref);
        }
    }

    TEST_CASE("router_act and router_select zero-alloc amiom::Graph capture and 3x replay") {
        amiom::Device device(0);
        amiom::Stream stream(device);
        constexpr std::int32_t kPoisonPick = -777;
        const float kPoisonWeight = std::bit_cast<float>(0x7fc01234u);

        // 1. router_act inside Graph (backbone E=384, k=6, D=5120, R=3, BF16 x, F32 w_gate, norm_weight, bias_vl).
        {
            constexpr std::size_t kRows = 3u;
            constexpr std::size_t kExperts = 384u;
            constexpr std::size_t kDim = 5120u;
            constexpr std::int32_t kTopK = 6;
            const std::size_t k = static_cast<std::size_t>(kTopK);

            const auto w_h = make_seeded_floats(kExperts * kDim, 601u, -0.2f, 0.2f);
            const auto nw_h = make_seeded_floats(kDim, 602u, 0.5f, 1.5f);
            const auto b_h = make_seeded_floats(kExperts, 603u, -0.4f, 0.4f);
            const auto bvl_h = make_seeded_floats(kExperts, 604u, -0.4f, 0.4f);

            auto x_d = amiom::create_device_tensor(Shape{kRows, kDim}, DataType::BF16, device);
            const auto w_d = amiom::Tensor::from_vector<float>(w_h, Shape{kExperts, kDim}, DataType::F32, device);
            const auto nw_d = amiom::Tensor::from_vector<float>(nw_h, Shape{kDim}, DataType::F32, device);
            const auto b_d = amiom::Tensor::from_vector<float>(b_h, Shape{kExperts}, DataType::F32, device);
            const auto bvl_d = amiom::Tensor::from_vector<float>(bvl_h, Shape{kExperts}, DataType::F32, device);
            auto mask_d = amiom::create_device_tensor(Shape{kRows}, DataType::U8, device);

            const std::vector<std::int32_t> picks_init((kRows + 2u) * k, kPoisonPick);
            const std::vector<float> weights_init((kRows + 2u) * k, kPoisonWeight);
            auto picks_base =
                amiom::Tensor::from_vector<std::int32_t>(picks_init, Shape{kRows + 2u, k}, DataType::I32, device);
            auto weights_base =
                amiom::Tensor::from_vector<float>(weights_init, Shape{kRows + 2u, k}, DataType::F32, device);
            auto picks_v = picks_base.view(k * sizeof(std::int32_t), Shape{kRows, k}, DataType::I32);
            auto weights_v = weights_base.view(k * sizeof(float), Shape{kRows, k}, DataType::F32);

            RouterActParams params{};
            params.top_k = kTopK;
            params.norm_weight = &nw_d;
            params.bias_vl = &bvl_d;
            params.image_mask = &mask_d;

            const std::size_t bytes_before = device.allocated_bytes();

            amiom::Graph graph(device);
            graph.begin_capture(stream);
            amiom::ops::router_act(x_d, w_d, b_d, picks_v, weights_v, params, &stream);
            graph.end_capture(stream);
            CHECK(device.allocated_bytes() == bytes_before);

            for (int iter = 0; iter < 3; ++iter) {
                const auto x_raw =
                    make_seeded_floats(kRows * kDim, 610u + static_cast<std::uint32_t>(iter), -1.0f, 1.0f);
                std::vector<float> x_q;
                const auto x_bf16 = to_bf16_vec(x_raw, &x_q);
                const std::vector<std::uint8_t> mask_u8 = {
                    static_cast<std::uint8_t>((iter + 0) & 1),
                    static_cast<std::uint8_t>((iter + 1) & 1),
                    static_cast<std::uint8_t>((iter + 2) & 1),
                };
                const std::vector<bool> mask_b = {mask_u8[0] != 0u, mask_u8[1] != 0u, mask_u8[2] != 0u};

                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{x_bf16}), x_d);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint8_t>{mask_u8}), mask_d);
                graph.replay(stream);
                stream.synchronize();
                CHECK(device.allocated_bytes() == bytes_before);

                const auto ref = ref_router_act_f64(
                    x_q,
                    w_h,
                    b_h,
                    &nw_h,
                    &bvl_h,
                    &mask_b,
                    kRows,
                    kExperts,
                    kDim,
                    kTopK,
                    params.route_scale,
                    params.gate_temp,
                    params.norm_eps,
                    params.norm_topk_prob);
                check_router_outputs(
                    picks_v.to_vector<std::int32_t>(&stream), weights_v.to_vector<float>(&stream), ref);

                const auto all_picks = picks_base.to_vector<std::int32_t>(&stream);
                const auto all_weights = weights_base.to_vector<float>(&stream);
                for (std::size_t j = 0u; j < k; ++j) {
                    CHECK(all_picks[j] == kPoisonPick);
                    CHECK(all_picks[(kRows + 1u) * k + j] == kPoisonPick);
                    CHECK(std::bit_cast<std::uint32_t>(all_weights[j]) == std::bit_cast<std::uint32_t>(kPoisonWeight));
                    CHECK(
                        std::bit_cast<std::uint32_t>(all_weights[(kRows + 1u) * k + j]) ==
                        std::bit_cast<std::uint32_t>(kPoisonWeight));
                }
            }
            graph.release();
        }

        // 2. router_select inside Graph (DSpark E=128, k=3, R=4, bias_vl + image_mask).
        {
            constexpr std::size_t kRows = 4u;
            constexpr std::size_t kExperts = 128u;
            constexpr std::int32_t kTopK = 3;
            const std::size_t k = static_cast<std::size_t>(kTopK);

            const auto b_h = make_seeded_floats(kExperts, 701u, -0.5f, 0.5f);
            const auto bvl_h = make_seeded_floats(kExperts, 702u, -0.5f, 0.5f);

            auto logits_d = amiom::create_device_tensor(Shape{kRows, kExperts}, DataType::F32, device);
            const auto b_d = amiom::Tensor::from_vector<float>(b_h, Shape{kExperts}, DataType::F32, device);
            const auto bvl_d = amiom::Tensor::from_vector<float>(bvl_h, Shape{kExperts}, DataType::F32, device);
            auto mask_d = amiom::create_device_tensor(Shape{kRows}, DataType::I32, device);

            const std::vector<std::int32_t> picks_init((kRows + 2u) * k, kPoisonPick);
            const std::vector<float> weights_init((kRows + 2u) * k, kPoisonWeight);
            auto picks_base =
                amiom::Tensor::from_vector<std::int32_t>(picks_init, Shape{kRows + 2u, k}, DataType::I32, device);
            auto weights_base =
                amiom::Tensor::from_vector<float>(weights_init, Shape{kRows + 2u, k}, DataType::F32, device);
            auto picks_v = picks_base.view(k * sizeof(std::int32_t), Shape{kRows, k}, DataType::I32);
            auto weights_v = weights_base.view(k * sizeof(float), Shape{kRows, k}, DataType::F32);

            RouterActParams params{};
            params.top_k = kTopK;
            params.bias_vl = &bvl_d;
            params.image_mask = &mask_d;

            const std::size_t bytes_before = device.allocated_bytes();

            amiom::Graph graph(device);
            graph.begin_capture(stream);
            amiom::ops::router_select(logits_d, b_d, picks_v, weights_v, params, &stream);
            graph.end_capture(stream);
            CHECK(device.allocated_bytes() == bytes_before);

            for (int iter = 0; iter < 3; ++iter) {
                const auto logits_h =
                    make_seeded_floats(kRows * kExperts, 710u + static_cast<std::uint32_t>(iter), -6.0f, 6.0f);
                const std::vector<std::int32_t> mask_i32 = {iter & 1, (iter + 1) & 1, 0, 1};
                const std::vector<bool> mask_b = {mask_i32[0] != 0, mask_i32[1] != 0, false, true};

                amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{logits_h}), logits_d);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::int32_t>{mask_i32}), mask_d);
                graph.replay(stream);
                stream.synchronize();
                CHECK(device.allocated_bytes() == bytes_before);

                const auto ref = ref_router_select_f64(
                    logits_h,
                    b_h,
                    &bvl_h,
                    &mask_b,
                    kRows,
                    kExperts,
                    kTopK,
                    params.route_scale,
                    params.gate_temp,
                    params.norm_topk_prob);
                check_router_outputs(
                    picks_v.to_vector<std::int32_t>(&stream), weights_v.to_vector<float>(&stream), ref);

                const auto all_picks = picks_base.to_vector<std::int32_t>(&stream);
                const auto all_weights = weights_base.to_vector<float>(&stream);
                for (std::size_t j = 0u; j < k; ++j) {
                    CHECK(all_picks[j] == kPoisonPick);
                    CHECK(all_picks[(kRows + 1u) * k + j] == kPoisonPick);
                    CHECK(std::bit_cast<std::uint32_t>(all_weights[j]) == std::bit_cast<std::uint32_t>(kPoisonWeight));
                    CHECK(
                        std::bit_cast<std::uint32_t>(all_weights[(kRows + 1u) * k + j]) ==
                        std::bit_cast<std::uint32_t>(kPoisonWeight));
                }
            }
            graph.release();
        }
    }
}
