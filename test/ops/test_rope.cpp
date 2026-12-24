// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/graph.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/rope.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/rope/rope_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::build_rope_cos_sin_host;
using amiom::ops::kRopeHeadDim;
using amiom::ops::RopeTableConfig;
using amiom::ops::detail::compute_rope_launch_config;
using amiom::ops::detail::kMaxRopeGridDim;
using amiom::ops::detail::kRopeMaxHeadsPerBlock;
using amiom::ops::detail::kRopeWaveSize;
using amiom::ops::detail::RopeDims;
using amiom::ops::detail::RopeLaunchConfig;
using amiom::ops::detail::RopeTensorMeta;
using amiom::ops::detail::validate_rope_config;
using amiom::ops::detail::validate_rope_inputs;

RopeTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer,
    std::size_t byte_offset = 0u,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    return RopeTensorMeta{
        .has_buffer = has_buffer,
        .buffer = has_buffer ? buffer : nullptr,
        .byte_offset = byte_offset,
        .byte_size = amiom::byte_size(dtype, shape),
        .shape = &shape,
        .dtype = dtype,
        .layout = layout,
        .device = device,
    };
}

struct PairAnchor {
    std::size_t pair;
    double expected_cos;
    double expected_sin;
};

void check_row_anchors(
    const std::vector<float>& table,
    std::size_t row_idx,
    std::size_t rope_dim,
    std::span<const PairAnchor> anchors,
    double tol = 1e-6) {
    const std::size_t half = rope_dim / 2u;
    const std::size_t base = row_idx * rope_dim;
    for (const PairAnchor& a : anchors) {
        CHECK(std::abs(static_cast<double>(table[base + a.pair]) - a.expected_cos) <= tol);
        CHECK(std::abs(static_cast<double>(table[base + half + a.pair]) - a.expected_sin) <= tol);
    }
}

void check_unit_circle_and_addition(
    const std::vector<float>& table, std::size_t p, std::size_t q, std::size_t rope_dim, double tol = 1e-6) {
    const std::size_t half = rope_dim / 2u;
    const std::size_t bp = p * rope_dim;
    const std::size_t bq = q * rope_dim;
    const std::size_t bpq = (p + q) * rope_dim;
    for (std::size_t i = 0; i < half; ++i) {
        const double cp = static_cast<double>(table[bp + i]);
        const double sp = static_cast<double>(table[bp + half + i]);
        const double cq = static_cast<double>(table[bq + i]);
        const double sq = static_cast<double>(table[bq + half + i]);
        const double cpq = static_cast<double>(table[bpq + i]);
        const double spq = static_cast<double>(table[bpq + half + i]);
        CHECK(std::abs((cp * cp + sp * sp) - 1.0) <= tol);
        CHECK(std::abs((cp * cq - sp * sq) - cpq) <= tol);
        CHECK(std::abs((sp * cq + cp * sq) - spq) <= tol);
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("RopeTableConfig presets match DeepSeek-V4.1-Flash specification") {
        constexpr RopeTableConfig win = RopeTableConfig::window();
        CHECK(win.rope_dim == kRopeHeadDim);
        CHECK(win.rope_dim == 64u);
        CHECK(win.base == doctest::Approx(10000.0));
        CHECK(win.original_seq_len == 0u);
        CHECK(win.factor == doctest::Approx(1.0));
        CHECK(win.beta_fast == doctest::Approx(32.0));
        CHECK(win.beta_slow == doctest::Approx(1.0));

        constexpr RopeTableConfig comp = RopeTableConfig::compressed();
        CHECK(comp.rope_dim == kRopeHeadDim);
        CHECK(comp.rope_dim == 64u);
        CHECK(comp.base == doctest::Approx(160000.0));
        CHECK(comp.original_seq_len == 65536u);
        CHECK(comp.factor == doctest::Approx(16.0));
        CHECK(comp.beta_fast == doctest::Approx(32.0));
        CHECK(comp.beta_slow == doctest::Approx(1.0));
    }

    TEST_CASE("build_rope_cos_sin_host matches hand-worked fp64 values for window and compressed YaRN") {
        // 1) Window preset (dim=64, base=10000 = 10^4, no YaRN):
        //    Exact frequencies at i={0, 8, 16, 24} are {1, 0.1, 0.01, 0.001}; i=31 is 10000^(-62/64).
        {
            const RopeTableConfig win = RopeTableConfig::window();
            const std::vector<float> full = build_rope_cos_sin_host(0u, 32u, win);
            REQUIRE(full.size() == 32u * win.rope_dim);

            // Position 0 must be exact cos=1, sin=0.
            const std::size_t half = win.rope_dim / 2u;
            for (std::size_t i = 0; i < half; ++i) {
                CHECK(full[i] == 1.0f);
                CHECK(full[half + i] == 0.0f);
            }

            constexpr PairAnchor kWinPos1[] = {
                {0u, 0.540302306, 0.841470985},
                {8u, 0.995004165, 0.099833417},
                {16u, 0.999950000, 0.009999833},
                {24u, 0.999999500, 0.001000000},
                {31u, 0.999999991, 0.000133352},
            };
            constexpr PairAnchor kWinPos7[] = {
                {0u, 0.753902254, 0.656986599},
                {8u, 0.764842187, 0.644217687},
                {16u, 0.997551000, 0.069942847},
                {24u, 0.999975500, 0.006999943},
                {31u, 0.999999564, 0.000933465},
            };
            check_row_anchors(full, 1u, win.rope_dim, kWinPos1);
            check_row_anchors(full, 7u, win.rope_dim, kWinPos7);
            check_unit_circle_and_addition(full, 3u, 4u, win.rope_dim);
            check_unit_circle_and_addition(full, 11u, 13u, win.rope_dim);

            // Slice invariance: [11, 25) matches the corresponding slice of [0, 32) bit-for-bit.
            const std::vector<float> slice = build_rope_cos_sin_host(11u, 25u, win);
            REQUIRE(slice.size() == 14u * win.rope_dim);
            for (std::size_t i = 0; i < slice.size(); ++i) {
                CHECK(slice[i] == full[11u * win.rope_dim + i]);
            }
        }

        // 2) Compressed YaRN preset (dim=64, base=160000 = 20^4, orig=65536, factor=16, beta_fast=32, beta_slow=1):
        //    corrected_dim(32) = 15.453... -> low = 15; corrected_dim(1) = 24.708... -> high = 25.
        //    Anchors span all three YaRN bands plus asymmetric ramp boundaries (catching smooth / 1-smooth swaps):
        //      i = 0, 15: unscaled (scale = 1)
        //      i = 16:    ramp = 0.1, scale = 29/32 = 0.90625, base_freq = 1/400  -> theta(65536) = 148.48 exact
        //      i = 20:    ramp = 0.5, scale = 17/32 = 0.53125 (midpoint blend)
        //      i = 24:    ramp = 0.9, scale =  5/32 = 0.15625, base_freq = 1/8000 -> theta(65536) = 1.28 exact
        //      i = 25,31: fully scaled (scale = 1/16 = 0.0625)
        {
            const RopeTableConfig comp = RopeTableConfig::compressed();
            const std::vector<float> full = build_rope_cos_sin_host(0u, 32u, comp);
            REQUIRE(full.size() == 32u * comp.rope_dim);

            const std::size_t half = comp.rope_dim / 2u;
            for (std::size_t i = 0; i < half; ++i) {
                CHECK(full[i] == 1.0f);
                CHECK(full[half + i] == 0.0f);
            }

            constexpr PairAnchor kCompPos1[] = {
                {0u, 0.540302306, 0.841470985},
                {15u, 0.999993391, 0.003635531},
                {16u, 0.999997433, 0.002265623},
                {20u, 0.999999956, 0.000296978},
                {24u, 1.000000000, 0.000019531},
                {25u, 1.000000000, 0.000005372},
                {31u, 1.000000000, 0.000000568},
            };
            check_row_anchors(full, 1u, comp.rope_dim, kCompPos1);
            check_unit_circle_and_addition(full, 11u, 13u, comp.rope_dim);

            const std::vector<float> slice = build_rope_cos_sin_host(11u, 25u, comp);
            REQUIRE(slice.size() == 14u * comp.rope_dim);
            for (std::size_t i = 0; i < slice.size(); ++i) {
                CHECK(slice[i] == full[11u * comp.rope_dim + i]);
            }

            // Anchors at original_seq_len (pos = 65536).
            const std::vector<float> at_orig = build_rope_cos_sin_host(65536u, 65537u, comp);
            REQUIRE(at_orig.size() == comp.rope_dim);
            constexpr PairAnchor kCompPos65536[] = {
                {0u, -0.721834751, 0.692065454},
                {15u, 0.876436610, -0.481517257},
                {16u, -0.678450242, -0.734646356},
                {20u, 0.817822299, 0.575470839},
                {24u, 0.286715210, 0.958015860},
                {25u, 0.938657494, 0.344850850},
                {31u, 0.999307121, 0.037219317},
            };
            check_row_anchors(at_orig, 0u, comp.rope_dim, kCompPos65536);

            // Large YaRN position slice (> original_seq_len = 65536): pos = 131072 = 2 * 65536.
            const std::vector<float> large = build_rope_cos_sin_host(131072u, 131080u, comp);
            REQUIRE(large.size() == 8u * comp.rope_dim);
            constexpr PairAnchor kCompPos131072[] = {
                {0u, 0.042090815, -0.999113789},
                {15u, 0.536282262, -0.844038705},
                {16u, -0.079410537, 0.996841997},
                {20u, 0.337666626, 0.941265770},
                {24u, -0.835588777, 0.549355436},
                {25u, 0.762155783, 0.647393669},
                {31u, 0.997229445, 0.074387056},
            };
            check_row_anchors(large, 0u, comp.rope_dim, kCompPos131072);

            // Double-angle identity across all 32 pairs: row[131072] == row[65536]^2.
            for (std::size_t i = 0; i < half; ++i) {
                const double c = static_cast<double>(at_orig[i]);
                const double s = static_cast<double>(at_orig[half + i]);
                CHECK(std::abs(static_cast<double>(large[i]) - (c * c - s * s)) <= 1e-6);
                CHECK(std::abs(static_cast<double>(large[half + i]) - (2.0 * s * c)) <= 1e-6);
            }
        }

        // Empty range [p, p) returns empty vector after validating config.
        CHECK(build_rope_cos_sin_host(5u, 5u, RopeTableConfig::window()).empty());
    }

    TEST_CASE("validate_rope_config and build_rope_cos_sin_host reject invalid configs") {
        CHECK_NOTHROW(validate_rope_config(RopeTableConfig::window()));
        CHECK_NOTHROW(validate_rope_config(RopeTableConfig::compressed()));

        {
            RopeTableConfig cfg = RopeTableConfig::window();
            cfg.rope_dim = 0u;
            CHECK_THROWS_AS(validate_rope_config(cfg), std::invalid_argument);
            CHECK_THROWS_AS((void)build_rope_cos_sin_host(0u, 0u, cfg), std::invalid_argument);
        }
        {
            RopeTableConfig cfg = RopeTableConfig::window();
            cfg.rope_dim = 63u;
            CHECK_THROWS_AS(validate_rope_config(cfg), std::invalid_argument);
        }
        {
            RopeTableConfig cfg = RopeTableConfig::window();
            cfg.rope_dim = 1u;
            CHECK_THROWS_AS(validate_rope_config(cfg), std::invalid_argument);
        }
        for (double bad :
             {0.0, -10.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
            RopeTableConfig cfg = RopeTableConfig::window();
            cfg.base = bad;
            CHECK_THROWS_AS(validate_rope_config(cfg), std::invalid_argument);

            cfg = RopeTableConfig::window();
            cfg.factor = bad;
            CHECK_THROWS_AS(validate_rope_config(cfg), std::invalid_argument);
        }
        // YaRN requires base > 1.0 and finite positive beta_fast/beta_slow.
        {
            RopeTableConfig cfg = RopeTableConfig::compressed();
            cfg.base = 1.0;
            CHECK_THROWS_AS(validate_rope_config(cfg), std::invalid_argument);
            cfg.base = 0.5;
            CHECK_THROWS_AS(validate_rope_config(cfg), std::invalid_argument);
        }
        for (double bad :
             {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
            RopeTableConfig cfg = RopeTableConfig::compressed();
            cfg.beta_fast = bad;
            CHECK_THROWS_AS(validate_rope_config(cfg), std::invalid_argument);

            cfg = RopeTableConfig::compressed();
            cfg.beta_slow = bad;
            CHECK_THROWS_AS(validate_rope_config(cfg), std::invalid_argument);
        }
        // Reversed range end_pos < start_pos.
        CHECK_THROWS_AS((void)build_rope_cos_sin_host(10u, 9u, RopeTableConfig::window()), std::invalid_argument);
    }

    TEST_CASE("compute_rope_launch_config handles decode NT, prefill packing, and grid caps") {
        CHECK(compute_rope_launch_config(0u, 64u) == RopeLaunchConfig{0u, 0u, 0u, 0u, false});
        CHECK(compute_rope_launch_config(8u, 0u) == RopeLaunchConfig{0u, 0u, 0u, 0u, false});

        // Decode (R == 1): 1 head per block, NT loads enabled.
        CHECK(compute_rope_launch_config(1u, 1u) == RopeLaunchConfig{1u, 1u, kRopeWaveSize, 1u, true});
        CHECK(compute_rope_launch_config(1u, 32u) == RopeLaunchConfig{32u, 1u, kRopeWaveSize, 1u, true});
        CHECK(compute_rope_launch_config(1u, 64u) == RopeLaunchConfig{64u, 1u, kRopeWaveSize, 1u, true});

        // Prefill (R > 1): up to 4 heads per block, NT loads disabled.
        CHECK(compute_rope_launch_config(2u, 1u) == RopeLaunchConfig{1u, 2u, kRopeWaveSize, 1u, false});
        CHECK(compute_rope_launch_config(7u, 3u) == RopeLaunchConfig{1u, 7u, 3u * kRopeWaveSize, 3u, false});
        CHECK(
            compute_rope_launch_config(7u, 5u) ==
            RopeLaunchConfig{2u, 7u, kRopeMaxHeadsPerBlock * kRopeWaveSize, 4u, false});
        CHECK(compute_rope_launch_config(512u, 64u) == RopeLaunchConfig{16u, 512u, 128u, 4u, false});

        // Grid caps at 65535.
        CHECK(compute_rope_launch_config(100000u, 64u) == RopeLaunchConfig{16u, kMaxRopeGridDim, 128u, 4u, false});
        CHECK(
            compute_rope_launch_config(1u, 100000u) == RopeLaunchConfig{kMaxRopeGridDim, 1u, kRopeWaveSize, 1u, true});
        CHECK(compute_rope_launch_config(4u, 400000u) == RopeLaunchConfig{kMaxRopeGridDim, 4u, 128u, 4u, false});
    }

    TEST_CASE("validate_rope_inputs accepts valid inputs and rejects mismatches and partial aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf_x = 0;
        const int buf_cs = 0;
        const int buf_pos = 0;
        const int buf_out = 0;

        const Shape x_shape_3d{8u, 64u, 512u};
        const Shape x_shape_2d{8u, 64u};
        const Shape cs_shape{1024u, 64u};
        const Shape pos_shape{8u};

        for (DataType dt : {DataType::BF16, DataType::F32}) {
            const auto x = make_meta(x_shape_3d, dt, &dev0, &buf_x);
            const auto cs = make_meta(cs_shape, DataType::F32, &dev0, &buf_cs);
            const auto pos = make_meta(pos_shape, DataType::I32, &dev0, &buf_pos);
            const auto out = make_meta(x_shape_3d, dt, &dev0, &buf_out);

            const RopeDims d_alloc = validate_rope_inputs(x, cs, pos, nullptr, nullptr);
            CHECK(d_alloc == RopeDims{8u, 64u, 512u, 64u, 1024u, false});

            const RopeDims d_oop = validate_rope_inputs(x, cs, pos, &out, &dev0);
            CHECK(d_oop == RopeDims{8u, 64u, 512u, 64u, 1024u, false});

            // Exact in-place aliasing (same buffer, offset, byte_size).
            const RopeDims d_inp = validate_rope_inputs(x, cs, pos, &x, &dev0);
            CHECK(d_inp == RopeDims{8u, 64u, 512u, 64u, 1024u, true});
        }

        // Rank-2 [R, D] and R == 0 and max_pos == 0 are valid.
        {
            const auto x = make_meta(x_shape_2d, DataType::BF16, &dev0, &buf_x);
            const auto cs = make_meta(cs_shape, DataType::F32, &dev0, &buf_cs);
            const auto pos = make_meta(pos_shape, DataType::I32, &dev0, &buf_pos);
            CHECK(validate_rope_inputs(x, cs, pos, nullptr, &dev0) == RopeDims{8u, 1u, 64u, 64u, 1024u, false});
        }
        {
            const Shape r0_shape{0u, 32u, 128u};
            const Shape pos0_shape{0u};
            const Shape cs0_shape{0u, 64u};
            const auto x = make_meta(r0_shape, DataType::F32, &dev0, &buf_x);
            const auto cs = make_meta(cs0_shape, DataType::F32, &dev0, &buf_cs);
            const auto pos = make_meta(pos0_shape, DataType::I32, &dev0, &buf_pos);
            CHECK(validate_rope_inputs(x, cs, pos, nullptr, nullptr) == RopeDims{0u, 32u, 128u, 64u, 0u, false});
        }

        const auto x_ok = make_meta(x_shape_3d, DataType::BF16, &dev0, &buf_x);
        const auto cs_ok = make_meta(cs_shape, DataType::F32, &dev0, &buf_cs);
        const auto pos_ok = make_meta(pos_shape, DataType::I32, &dev0, &buf_pos);
        const auto out_ok = make_meta(x_shape_3d, DataType::BF16, &dev0, &buf_out);

        // Empty / uninitialized tensors rejected.
        {
            const auto uninit =
                make_meta(x_shape_3d, DataType::BF16, &dev0, &buf_x, 0u, StorageLayout::RowMajor, false);
            CHECK_THROWS_AS((void)validate_rope_inputs(uninit, cs_ok, pos_ok, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_rope_inputs(x_ok, uninit, pos_ok, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_rope_inputs(x_ok, cs_ok, uninit, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_rope_inputs(x_ok, cs_ok, pos_ok, &uninit, nullptr), std::invalid_argument);
        }

        // OpaquePacked layout rejected.
        {
            const auto packed_x = make_meta(x_shape_3d, DataType::BF16, &dev0, &buf_x, 0u, StorageLayout::OpaquePacked);
            const auto packed_cs = make_meta(cs_shape, DataType::F32, &dev0, &buf_cs, 0u, StorageLayout::OpaquePacked);
            const auto packed_pos =
                make_meta(pos_shape, DataType::I32, &dev0, &buf_pos, 0u, StorageLayout::OpaquePacked);
            const auto packed_out =
                make_meta(x_shape_3d, DataType::BF16, &dev0, &buf_out, 0u, StorageLayout::OpaquePacked);
            CHECK_THROWS_AS(
                (void)validate_rope_inputs(packed_x, cs_ok, pos_ok, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_rope_inputs(x_ok, packed_cs, pos_ok, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_rope_inputs(x_ok, cs_ok, packed_pos, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_rope_inputs(x_ok, cs_ok, pos_ok, &packed_out, nullptr), std::invalid_argument);
        }

        // Unsupported dtypes & dtype mismatches rejected.
        {
            const auto x_f16 = make_meta(x_shape_3d, DataType::F16, &dev0, &buf_x);
            const auto x_fp8 = make_meta(x_shape_3d, DataType::F8_E4M3, &dev0, &buf_x);
            const auto out_f32 = make_meta(x_shape_3d, DataType::F32, &dev0, &buf_out);
            const auto cs_bf16 = make_meta(cs_shape, DataType::BF16, &dev0, &buf_cs);
            const auto pos_u32 = make_meta(pos_shape, DataType::U32, &dev0, &buf_pos);
            CHECK_THROWS_AS((void)validate_rope_inputs(x_f16, cs_ok, pos_ok, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_rope_inputs(x_fp8, cs_ok, pos_ok, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_rope_inputs(x_ok, cs_ok, pos_ok, &out_f32, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_rope_inputs(x_ok, cs_bf16, pos_ok, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_rope_inputs(x_ok, cs_ok, pos_u32, nullptr, nullptr), std::invalid_argument);
        }

        // Invalid ranks, H == 0, odd/0 rope_dim, D < rope_dim, positions length, out shape mismatch.
        {
            const Shape r1{64u};
            const Shape r4{1u, 8u, 64u, 512u};
            const Shape h0{8u, 0u, 512u};
            const Shape d_small{8u, 64u, 32u};
            const Shape cs_odd{1024u, 63u};
            const Shape cs_zero_dim{1024u, 0u};
            const Shape cs_r1{64u};
            const Shape pos_bad_len{7u};
            const Shape pos_r2{1u, 8u};
            const Shape out_bad_shape{8u, 32u, 512u};

            const auto x_r1 = make_meta(r1, DataType::BF16, &dev0, &buf_x);
            const auto x_r4 = make_meta(r4, DataType::BF16, &dev0, &buf_x);
            const auto x_h0 = make_meta(h0, DataType::BF16, &dev0, &buf_x);
            const auto x_d_small = make_meta(d_small, DataType::BF16, &dev0, &buf_x);
            const auto cs_m_odd = make_meta(cs_odd, DataType::F32, &dev0, &buf_cs);
            const auto cs_m_zero = make_meta(cs_zero_dim, DataType::F32, &dev0, &buf_cs);
            const auto cs_m_r1 = make_meta(cs_r1, DataType::F32, &dev0, &buf_cs);
            const auto pos_m_bad = make_meta(pos_bad_len, DataType::I32, &dev0, &buf_pos);
            const auto pos_m_r2 = make_meta(pos_r2, DataType::I32, &dev0, &buf_pos);
            const auto out_m_bad = make_meta(out_bad_shape, DataType::BF16, &dev0, &buf_out);

            CHECK_THROWS_AS((void)validate_rope_inputs(x_r1, cs_ok, pos_ok, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_rope_inputs(x_r4, cs_ok, pos_ok, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_rope_inputs(x_h0, cs_ok, pos_ok, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_rope_inputs(x_d_small, cs_ok, pos_ok, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_rope_inputs(x_ok, cs_m_odd, pos_ok, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_rope_inputs(x_ok, cs_m_zero, pos_ok, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_rope_inputs(x_ok, cs_m_r1, pos_ok, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_rope_inputs(x_ok, cs_ok, pos_m_bad, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_rope_inputs(x_ok, cs_ok, pos_m_r2, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_rope_inputs(x_ok, cs_ok, pos_ok, &out_m_bad, nullptr), std::invalid_argument);
        }

        // Cross-device and stream mismatches rejected.
        {
            const auto cs_d1 = make_meta(cs_shape, DataType::F32, &dev1, &buf_cs);
            const auto pos_d1 = make_meta(pos_shape, DataType::I32, &dev1, &buf_pos);
            const auto out_d1 = make_meta(x_shape_3d, DataType::BF16, &dev1, &buf_out);
            CHECK_THROWS_AS((void)validate_rope_inputs(x_ok, cs_d1, pos_ok, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_rope_inputs(x_ok, cs_ok, pos_d1, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_rope_inputs(x_ok, cs_ok, pos_ok, &out_d1, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_rope_inputs(x_ok, cs_ok, pos_ok, &out_ok, &dev1), std::invalid_argument);
        }

        // Partial aliasing between out and x, and any overlap between out and cos_sin or positions rejected.
        {
            const auto out_partial = make_meta(x_shape_3d, DataType::BF16, &dev0, &buf_x, 64u);
            CHECK_THROWS_AS(
                (void)validate_rope_inputs(x_ok, cs_ok, pos_ok, &out_partial, nullptr), std::invalid_argument);

            // Disjoint slices of the same backing buffer are allowed.
            const auto out_disjoint = make_meta(x_shape_3d, DataType::BF16, &dev0, &buf_x, x_ok.byte_size);
            CHECK(validate_rope_inputs(x_ok, cs_ok, pos_ok, &out_disjoint, nullptr).in_place == false);

            // out overlapping cos_sin or positions is rejected.
            const auto out_alias_cs = make_meta(x_shape_3d, DataType::BF16, &dev0, &buf_cs, 0u);
            const auto out_alias_pos = make_meta(x_shape_3d, DataType::BF16, &dev0, &buf_pos, 0u);
            CHECK_THROWS_AS(
                (void)validate_rope_inputs(x_ok, cs_ok, pos_ok, &out_alias_cs, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_rope_inputs(x_ok, cs_ok, pos_ok, &out_alias_pos, nullptr), std::invalid_argument);
        }
    }

}  // TEST_SUITE("host")

namespace {

// Host fp64 table generator used by device_op_rope as an independent CPU reference for the HIP kernel.
std::vector<double> reference_cos_sin_fp64(std::size_t start_pos, std::size_t end_pos, const RopeTableConfig& cfg) {
    const std::size_t half = cfg.rope_dim / 2u;
    std::vector<double> freqs(half, 0.0);
    for (std::size_t i = 0; i < half; ++i) {
        freqs[i] = 1.0 / std::pow(cfg.base, static_cast<double>(2u * i) / static_cast<double>(cfg.rope_dim));
    }
    if (cfg.original_seq_len > 0u) {
        const auto corrected_dim = [&](double rot) {
            return static_cast<double>(cfg.rope_dim) *
                   std::log(static_cast<double>(cfg.original_seq_len) / (rot * 2.0 * std::numbers::pi)) /
                   (2.0 * std::log(cfg.base));
        };
        const double low = std::max(std::floor(corrected_dim(cfg.beta_fast)), 0.0);
        const double high = std::min(std::ceil(corrected_dim(cfg.beta_slow)), static_cast<double>(cfg.rope_dim - 1u));
        const double span = std::max(high - low, 1e-3);
        for (std::size_t i = 0; i < half; ++i) {
            const double ramp = std::clamp((static_cast<double>(i) - low) / span, 0.0, 1.0);
            const double smooth = 1.0 - ramp;
            freqs[i] = (freqs[i] / cfg.factor) * (1.0 - smooth) + freqs[i] * smooth;
        }
    }

    const std::size_t rows = end_pos - start_pos;
    std::vector<double> out(rows * cfg.rope_dim, 0.0);
    for (std::size_t r = 0; r < rows; ++r) {
        const double p = static_cast<double>(start_pos + r);
        for (std::size_t i = 0; i < half; ++i) {
            const double theta = p * freqs[i];
            out[r * cfg.rope_dim + i] = std::cos(theta);
            out[r * cfg.rope_dim + half + i] = std::sin(theta);
        }
    }
    return out;
}

std::uint16_t float_to_bf16_bits(float x) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(x);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);
    }
    const std::uint32_t bias = 0x00007FFFu + ((bits >> 16) & 1u);
    return static_cast<std::uint16_t>((bits + bias) >> 16);
}

double bf16_bits_to_double(std::uint16_t h) {
    return static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16u));
}

float det_val(std::size_t idx, int seed) {
    std::uint64_t x = static_cast<std::uint64_t>(idx) * 0x9E3779B97F4A7C15ULL +
                      static_cast<std::uint64_t>(seed) * 0xBF58476D1CE4E5B9ULL + 1ULL;
    x ^= (x >> 30u);
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= (x >> 27u);
    x *= 0x94D049BB133111EBULL;
    x ^= (x >> 31u);
    const double u = static_cast<double>(x >> 11u) * (1.0 / 9007199254740992.0);
    return static_cast<float>(u * 4.0 - 2.0);
}

std::vector<double> reference_rope_fp64(
    const std::vector<double>& x,
    const std::vector<double>& cos_sin,
    const std::vector<std::int32_t>& positions,
    std::size_t rows,
    std::size_t heads,
    std::size_t head_dim,
    std::size_t rope_dim,
    std::size_t max_pos,
    bool inverse,
    const std::vector<double>* initial_out = nullptr) {
    const std::size_t total = rows * heads * head_dim;
    std::vector<double> out = (initial_out != nullptr) ? *initial_out : std::vector<double>(total, 0.0);
    const std::size_t prefix = head_dim - rope_dim;
    const std::size_t half = rope_dim / 2u;

    for (std::size_t r = 0; r < rows; ++r) {
        const std::int32_t pos = positions[r];
        if (pos < 0 || static_cast<std::size_t>(pos) >= max_pos) {
            continue;
        }
        const double* cs = cos_sin.data() + static_cast<std::size_t>(pos) * rope_dim;
        for (std::size_t h = 0; h < heads; ++h) {
            const std::size_t base = (r * heads + h) * head_dim;
            for (std::size_t d = 0; d < prefix; ++d) {
                out[base + d] = x[base + d];
            }
            for (std::size_t i = 0; i < half; ++i) {
                const double a = x[base + prefix + 2u * i];
                const double b = x[base + prefix + 2u * i + 1u];
                const double c = cs[i];
                const double s = cs[half + i];
                if (!inverse) {
                    out[base + prefix + 2u * i] = a * c - b * s;
                    out[base + prefix + 2u * i + 1u] = a * s + b * c;
                } else {
                    out[base + prefix + 2u * i] = a * c + b * s;
                    out[base + prefix + 2u * i + 1u] = -a * s + b * c;
                }
            }
        }
    }
    return out;
}

double compute_rel_l2(const std::vector<double>& got, const std::vector<double>& ref) {
    REQUIRE(got.size() == ref.size());
    double err2 = 0.0;
    double ref2 = 0.0;
    std::size_t non_finite = 0u;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++non_finite;
            continue;
        }
        const double d = got[i] - ref[i];
        err2 += d * d;
        ref2 += ref[i] * ref[i];
    }
    CHECK(non_finite == 0u);
    if (ref2 == 0.0) {
        return std::sqrt(err2);
    }
    return std::sqrt(err2 / ref2);
}

std::vector<double> round_ref_to_bf16(const std::vector<double>& ref) {
    std::vector<double> out(ref.size());
    for (std::size_t i = 0; i < ref.size(); ++i) {
        out[i] = bf16_bits_to_double(float_to_bf16_bits(static_cast<float>(ref[i])));
    }
    return out;
}

void check_rope_case(
    amiom::Device& dev,
    const amiom::Tensor& cos_sin_dev,
    const std::vector<double>& cos_sin_ref,
    std::size_t max_pos,
    std::size_t rope_dim,
    const Shape& shape,
    DataType dtype,
    const std::vector<std::int32_t>& positions,
    bool inverse,
    bool in_place,
    int seed) {
    const std::size_t rows = shape[0];
    const std::size_t heads = (shape.rank() == 3u) ? shape[1] : 1u;
    const std::size_t head_dim = (shape.rank() == 3u) ? shape[2] : shape[1];
    const std::size_t total = rows * heads * head_dim;
    const std::size_t prefix = head_dim - rope_dim;

    const amiom::Tensor pos_dev = amiom::Tensor::from_vector<std::int32_t>(positions, Shape{rows}, DataType::I32, dev);

    if (dtype == DataType::F32) {
        std::vector<float> x_host(total);
        std::vector<double> x_ref(total);
        for (std::size_t i = 0; i < total; ++i) {
            x_host[i] = det_val(i, seed);
            x_ref[i] = static_cast<double>(x_host[i]);
        }
        amiom::Tensor x_dev = amiom::Tensor::from_vector<float>(x_host, shape, DataType::F32, dev);
        amiom::Tensor out_dev;
        if (in_place) {
            amiom::ops::rope(x_dev, cos_sin_dev, pos_dev, x_dev, inverse);
            out_dev = x_dev;
        } else {
            out_dev = amiom::ops::rope(x_dev, cos_sin_dev, pos_dev, inverse);
        }
        const std::vector<float> got_f = out_dev.to_vector<float>();
        const std::vector<double> ref =
            reference_rope_fp64(x_ref, cos_sin_ref, positions, rows, heads, head_dim, rope_dim, max_pos, inverse);

        std::vector<double> got_d(total);
        for (std::size_t i = 0; i < total; ++i) {
            got_d[i] = static_cast<double>(got_f[i]);
        }
        CHECK(compute_rel_l2(got_d, ref) <= 1e-5);

        // Unrotated prefix must be bit-identical.
        std::size_t prefix_mismatches = 0u;
        for (std::size_t r = 0; r < rows; ++r) {
            if (positions[r] < 0 || static_cast<std::size_t>(positions[r]) >= max_pos) {
                continue;
            }
            for (std::size_t h = 0; h < heads; ++h) {
                const std::size_t base = (r * heads + h) * head_dim;
                for (std::size_t d = 0; d < prefix; ++d) {
                    if (std::bit_cast<std::uint32_t>(got_f[base + d]) !=
                        std::bit_cast<std::uint32_t>(x_host[base + d])) {
                        ++prefix_mismatches;
                    }
                }
            }
        }
        CHECK(prefix_mismatches == 0u);
    } else {
        REQUIRE(dtype == DataType::BF16);
        std::vector<std::uint16_t> x_host(total);
        std::vector<double> x_ref(total);
        for (std::size_t i = 0; i < total; ++i) {
            x_host[i] = float_to_bf16_bits(det_val(i, seed));
            x_ref[i] = bf16_bits_to_double(x_host[i]);
        }
        amiom::Tensor x_dev = amiom::Tensor::from_vector<std::uint16_t>(x_host, shape, DataType::BF16, dev);
        amiom::Tensor out_dev;
        if (in_place) {
            amiom::ops::rope(x_dev, cos_sin_dev, pos_dev, x_dev, inverse);
            out_dev = x_dev;
        } else {
            out_dev = amiom::ops::rope(x_dev, cos_sin_dev, pos_dev, inverse);
        }
        const std::vector<std::uint16_t> got_h = out_dev.to_vector<std::uint16_t>();
        const std::vector<double> ref =
            reference_rope_fp64(x_ref, cos_sin_ref, positions, rows, heads, head_dim, rope_dim, max_pos, inverse);

        std::vector<double> got_d(total);
        for (std::size_t i = 0; i < total; ++i) {
            got_d[i] = bf16_bits_to_double(got_h[i]);
        }
        CHECK(compute_rel_l2(got_d, round_ref_to_bf16(ref)) <= 1e-3);
        CHECK(compute_rel_l2(got_d, ref) <= 2.5e-3);

        // Unrotated prefix must be bit-identical.
        std::size_t prefix_mismatches = 0u;
        for (std::size_t r = 0; r < rows; ++r) {
            if (positions[r] < 0 || static_cast<std::size_t>(positions[r]) >= max_pos) {
                continue;
            }
            for (std::size_t h = 0; h < heads; ++h) {
                const std::size_t base = (r * heads + h) * head_dim;
                for (std::size_t d = 0; d < prefix; ++d) {
                    if (got_h[base + d] != x_host[base + d]) {
                        ++prefix_mismatches;
                    }
                }
            }
        }
        CHECK(prefix_mismatches == 0u);
    }
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("build_rope_cos_sin uploads window, compressed YaRN, and zero-row tables") {
        amiom::Device dev(0);
        for (const RopeTableConfig& cfg : {RopeTableConfig::window(), RopeTableConfig::compressed()}) {
            const std::size_t max_pos = 128u;
            const amiom::Tensor table = amiom::ops::build_rope_cos_sin(max_pos, cfg, dev);
            CHECK(table.shape() == Shape{max_pos, cfg.rope_dim});
            CHECK(table.dtype() == DataType::F32);
            CHECK(table.layout() == StorageLayout::RowMajor);

            const std::vector<float> got = table.to_vector<float>();
            const std::vector<double> ref = reference_cos_sin_fp64(0u, max_pos, cfg);
            REQUIRE(got.size() == ref.size());
            double max_abs = 0.0;
            for (std::size_t i = 0; i < got.size(); ++i) {
                max_abs = std::max(max_abs, std::abs(static_cast<double>(got[i]) - ref[i]));
            }
            CHECK(max_abs <= 1e-6);
        }

        // Zero-row table (max_pos == 0) is valid.
        const amiom::Tensor empty_tbl = amiom::ops::build_rope_cos_sin(0u, RopeTableConfig::window(), dev);
        CHECK(empty_tbl.shape() == Shape{0u, kRopeHeadDim});
        CHECK(empty_tbl.byte_size() == 0u);
    }

    TEST_CASE("rope forward and inverse match fp64 across DS4.1 shapes, dtypes, and non-monotonic positions") {
        amiom::Device dev(0);
        constexpr std::size_t kMaxPos = 256u;
        const RopeTableConfig win_cfg = RopeTableConfig::window();
        const amiom::Tensor cos_sin = amiom::ops::build_rope_cos_sin(kMaxPos, win_cfg, dev);
        const std::vector<double> cos_sin_ref = reference_cos_sin_fp64(0u, kMaxPos, win_cfg);

        const std::vector<Shape> shape_templates = {
            Shape{1u, 64u},
            Shape{1u, 1u, 512u},
            Shape{1u, 32u, 128u},
            Shape{1u, 64u, 512u},
        };
        const std::vector<std::size_t> row_counts = {0u, 1u, 7u, 32u};

        int seed = 10;
        for (const std::size_t rows : row_counts) {
            std::vector<std::int32_t> positions(rows);
            for (std::size_t r = 0; r < rows; ++r) {
                // Non-monotonic with ratio-2 (pos & ~1) duplicates.
                const std::int32_t base_p = static_cast<std::int32_t>((r * 37u + 13u) % kMaxPos);
                positions[r] = (r % 3u == 0u) ? (base_p & ~1) : base_p;
            }
            for (const Shape& tmpl : shape_templates) {
                Shape s = (tmpl.rank() == 2u) ? Shape{rows, tmpl[1]} : Shape{rows, tmpl[1], tmpl[2]};
                for (const DataType dt : {DataType::F32, DataType::BF16}) {
                    for (const bool inverse : {false, true}) {
                        check_rope_case(
                            dev, cos_sin, cos_sin_ref, kMaxPos, kRopeHeadDim, s, dt, positions, inverse, false, seed++);
                    }
                }
            }
        }
    }

    TEST_CASE("rope handles large YaRN positions, in-place execution, and fwd-inv round-trip") {
        amiom::Device dev(0);
        constexpr std::size_t kMaxPos = 70000u;
        const RopeTableConfig comp_cfg = RopeTableConfig::compressed();
        const amiom::Tensor cos_sin = amiom::ops::build_rope_cos_sin(kMaxPos, comp_cfg, dev);
        const std::vector<double> cos_sin_ref = reference_cos_sin_fp64(0u, kMaxPos, comp_cfg);

        // Large YaRN positions above original_seq_len (65536) plus pos & ~1 duplicates.
        const std::vector<std::int32_t> yarn_pos = {0, 65536, 65536, 69998, 69999, 12344, 12344};
        for (const DataType dt : {DataType::F32, DataType::BF16}) {
            for (const bool inverse : {false, true}) {
                // In-place decode (R=1) and prefill (R=7).
                check_rope_case(
                    dev,
                    cos_sin,
                    cos_sin_ref,
                    kMaxPos,
                    kRopeHeadDim,
                    Shape{1u, 64u, 512u},
                    dt,
                    {69998},
                    inverse,
                    true,
                    100 + static_cast<int>(inverse));
                check_rope_case(
                    dev,
                    cos_sin,
                    cos_sin_ref,
                    kMaxPos,
                    kRopeHeadDim,
                    Shape{7u, 32u, 128u},
                    dt,
                    yarn_pos,
                    inverse,
                    true,
                    200 + static_cast<int>(inverse));
            }
        }

        // Round-trip: rope(rope(x, fwd), inv) == x within tolerance, prefix bit-identical.
        const Shape rt_shape{7u, 16u, 128u};
        const std::size_t total = rt_shape.numel();
        const amiom::Tensor pos_dev = amiom::Tensor::from_vector<std::int32_t>(yarn_pos, Shape{7u}, DataType::I32, dev);

        {
            std::vector<float> x_host(total);
            std::vector<double> x_ref(total);
            for (std::size_t i = 0; i < total; ++i) {
                x_host[i] = det_val(i, 301);
                x_ref[i] = static_cast<double>(x_host[i]);
            }
            const amiom::Tensor x_dev = amiom::Tensor::from_vector<float>(x_host, rt_shape, DataType::F32, dev);
            const amiom::Tensor fwd = amiom::ops::rope(x_dev, cos_sin, pos_dev, false);
            const amiom::Tensor rt = amiom::ops::rope(fwd, cos_sin, pos_dev, true);
            const std::vector<float> got_f = rt.to_vector<float>();
            std::vector<double> got_d(total);
            for (std::size_t i = 0; i < total; ++i) {
                got_d[i] = static_cast<double>(got_f[i]);
            }
            CHECK(compute_rel_l2(got_d, x_ref) <= 1e-5);
        }
        {
            std::vector<std::uint16_t> x_host(total);
            std::vector<double> x_ref(total);
            for (std::size_t i = 0; i < total; ++i) {
                x_host[i] = float_to_bf16_bits(det_val(i, 302));
                x_ref[i] = bf16_bits_to_double(x_host[i]);
            }
            const amiom::Tensor x_dev =
                amiom::Tensor::from_vector<std::uint16_t>(x_host, rt_shape, DataType::BF16, dev);
            const amiom::Tensor fwd = amiom::ops::rope(x_dev, cos_sin, pos_dev, false);
            const amiom::Tensor rt = amiom::ops::rope(fwd, cos_sin, pos_dev, true);
            const std::vector<std::uint16_t> got_h = rt.to_vector<std::uint16_t>();
            std::vector<double> got_d(total);
            for (std::size_t i = 0; i < total; ++i) {
                got_d[i] = bf16_bits_to_double(got_h[i]);
            }
            CHECK(compute_rel_l2(got_d, x_ref) <= 1e-3);
        }
    }

    TEST_CASE("rope skips negative and out-of-range positions leaving poisoned output rows untouched") {
        amiom::Device dev(0);
        constexpr std::size_t kMaxPos = 16u;
        const RopeTableConfig cfg = RopeTableConfig::window();
        const amiom::Tensor cos_sin = amiom::ops::build_rope_cos_sin(kMaxPos, cfg, dev);
        const std::vector<double> cos_sin_ref = reference_cos_sin_fp64(0u, kMaxPos, cfg);

        const Shape shape{6u, 4u, 128u};
        const std::size_t row_elems = std::size_t{4} * 128u;
        const std::size_t total = shape.numel();
        const std::vector<std::int32_t> positions = {-1, 3, 16, -42, 15, 999};
        const amiom::Tensor pos_dev =
            amiom::Tensor::from_vector<std::int32_t>(positions, Shape{6u}, DataType::I32, dev);

        // BF16 poisoned output.
        {
            constexpr std::uint16_t kPoison = 0xDEADu;
            std::vector<std::uint16_t> x_host(total);
            std::vector<double> x_ref(total);
            for (std::size_t i = 0; i < total; ++i) {
                x_host[i] = float_to_bf16_bits(det_val(i, 401));
                x_ref[i] = bf16_bits_to_double(x_host[i]);
            }
            std::vector<std::uint16_t> out_init(total, kPoison);
            const amiom::Tensor x_dev = amiom::Tensor::from_vector<std::uint16_t>(x_host, shape, DataType::BF16, dev);
            amiom::Tensor out_dev = amiom::Tensor::from_vector<std::uint16_t>(out_init, shape, DataType::BF16, dev);

            amiom::ops::rope(x_dev, cos_sin, pos_dev, out_dev, false);
            const std::vector<std::uint16_t> got = out_dev.to_vector<std::uint16_t>();
            const std::vector<double> ref =
                reference_rope_fp64(x_ref, cos_sin_ref, positions, 6u, 4u, 128u, 64u, kMaxPos, false);

            for (std::size_t r = 0; r < 6u; ++r) {
                const bool skipped = (positions[r] < 0 || static_cast<std::size_t>(positions[r]) >= kMaxPos);
                if (skipped) {
                    std::size_t poison_mismatches = 0u;
                    for (std::size_t k = 0; k < row_elems; ++k) {
                        if (got[r * row_elems + k] != kPoison) {
                            ++poison_mismatches;
                        }
                    }
                    CHECK(poison_mismatches == 0u);
                } else {
                    std::vector<double> row_got(row_elems);
                    std::vector<double> row_ref(row_elems);
                    for (std::size_t k = 0; k < row_elems; ++k) {
                        row_got[k] = bf16_bits_to_double(got[r * row_elems + k]);
                        row_ref[k] = ref[r * row_elems + k];
                    }
                    CHECK(compute_rel_l2(row_got, round_ref_to_bf16(row_ref)) <= 1e-3);
                    CHECK(compute_rel_l2(row_got, row_ref) <= 2.5e-3);
                }
            }
        }

        // F32 poisoned output with zero-row cos_sin table (max_pos == 0 skips all rows).
        {
            constexpr std::uint32_t kPoisonBits = 0xDEADBEEFu;
            const amiom::Tensor empty_cs = amiom::ops::build_rope_cos_sin(0u, cfg, dev);
            std::vector<float> x_host(total, 1.0f);
            std::vector<std::uint32_t> out_init(total, kPoisonBits);
            const amiom::Tensor x_dev = amiom::Tensor::from_vector<float>(x_host, shape, DataType::F32, dev);
            amiom::Tensor out_dev = amiom::Tensor::from_vector<std::uint32_t>(out_init, shape, DataType::F32, dev);

            amiom::ops::rope(x_dev, empty_cs, pos_dev, out_dev, false);
            const std::vector<std::uint32_t> got = out_dev.to_vector<std::uint32_t>();
            std::size_t poison_mismatches = 0u;
            for (std::size_t i = 0; i < total; ++i) {
                if (got[i] != kPoisonBits) {
                    ++poison_mismatches;
                }
            }
            CHECK(poison_mismatches == 0u);
        }
    }

    TEST_CASE("rope handles general even rope_dim and odd unaligned head_dim") {
        amiom::Device dev(0);
        struct EdgeCase {
            std::size_t rope_dim;
            std::size_t head_dim;
            std::size_t heads;
        };
        constexpr EdgeCase kEdges[] = {
            {2u, 5u, 3u},     // odd D, tiny rope_dim (half = 1 < 32), 2B-only stride in BF16
            {16u, 20u, 5u},   // half = 8 < 32
            {80u, 100u, 2u},  // half = 40 > 32 (multi-iteration lane loop)
        };
        int seed = 500;
        for (const EdgeCase& e : kEdges) {
            RopeTableConfig cfg = RopeTableConfig::window();
            cfg.rope_dim = e.rope_dim;
            const amiom::Tensor cos_sin = amiom::ops::build_rope_cos_sin(32u, cfg, dev);
            const std::vector<double> cos_sin_ref = reference_cos_sin_fp64(0u, 32u, cfg);
            for (const DataType dt : {DataType::F32, DataType::BF16}) {
                for (const bool inverse : {false, true}) {
                    check_rope_case(
                        dev,
                        cos_sin,
                        cos_sin_ref,
                        32u,
                        e.rope_dim,
                        Shape{5u, e.heads, e.head_dim},
                        dt,
                        {0, 7, 31, 4, 4},
                        inverse,
                        false,
                        seed++);
                }
            }
        }
    }

    TEST_CASE("rope handles 16-byte, 4-byte, and 2-byte non-zero-offset Tensor::view slices with untouched guards") {
        amiom::Device dev(0);
        constexpr std::size_t kMaxPos = 64u;
        const RopeTableConfig cfg = RopeTableConfig::window();
        const std::vector<float> cs_host = build_rope_cos_sin_host(0u, kMaxPos, cfg);
        const std::vector<double> cs_ref = reference_cos_sin_fp64(0u, kMaxPos, cfg);

        // Wrap cos_sin in a larger buffer with non-zero offset (16 floats = 64 B guard on each side).
        constexpr std::size_t kCsGuard = 16u;
        constexpr std::uint32_t kGuardF32 = 0xCAFEBABEu;
        std::vector<std::uint32_t> cs_backing(2u * kCsGuard + cs_host.size(), kGuardF32);
        for (std::size_t i = 0; i < cs_host.size(); ++i) {
            cs_backing[kCsGuard + i] = std::bit_cast<std::uint32_t>(cs_host[i]);
        }
        const amiom::Tensor cs_full =
            amiom::Tensor::from_vector<std::uint32_t>(cs_backing, Shape{cs_backing.size()}, DataType::F32, dev);
        const amiom::Tensor cs_view =
            cs_full.view(kCsGuard * sizeof(float), Shape{kMaxPos, kRopeHeadDim}, DataType::F32);

        // 1) F32 16-byte-aligned and 4-byte-only-aligned views inside one backing buffer.
        for (const std::size_t guard_elems : {std::size_t{4u}, std::size_t{1u}}) {
            const Shape shape{4u, 8u, 128u};
            const std::size_t n = shape.numel();
            const std::vector<std::int32_t> pos_vals = {5, 19, 0, 63};

            constexpr std::size_t kPosGuard = 3u;
            constexpr std::int32_t kPosPoison = 0x12345678;
            std::vector<std::int32_t> pos_backing(2u * kPosGuard + pos_vals.size(), kPosPoison);
            std::copy(pos_vals.begin(), pos_vals.end(), pos_backing.begin() + static_cast<std::ptrdiff_t>(kPosGuard));
            const amiom::Tensor pos_full =
                amiom::Tensor::from_vector<std::int32_t>(pos_backing, Shape{pos_backing.size()}, DataType::I32, dev);
            const amiom::Tensor pos_view =
                pos_full.view(kPosGuard * sizeof(std::int32_t), Shape{pos_vals.size()}, DataType::I32);

            const std::size_t total_elems = 3u * guard_elems + 2u * n;
            std::vector<std::uint32_t> backing(total_elems, kGuardF32);
            std::vector<double> x_ref(n);
            for (std::size_t i = 0; i < n; ++i) {
                const float v = det_val(i, 600 + static_cast<int>(guard_elems));
                backing[guard_elems + i] = std::bit_cast<std::uint32_t>(v);
                x_ref[i] = static_cast<double>(v);
            }
            amiom::Tensor buf =
                amiom::Tensor::from_vector<std::uint32_t>(backing, Shape{total_elems}, DataType::F32, dev);
            const std::size_t x_off = guard_elems;
            const std::size_t out_off = 2u * guard_elems + n;
            const amiom::Tensor x_view = buf.view(x_off * sizeof(float), shape, DataType::F32);
            amiom::Tensor out_view = buf.view(out_off * sizeof(float), shape, DataType::F32);

            amiom::ops::rope(x_view, cs_view, pos_view, out_view, true);
            const std::vector<std::uint32_t> got_buf = buf.to_vector<std::uint32_t>();
            const std::vector<double> ref =
                reference_rope_fp64(x_ref, cs_ref, pos_vals, 4u, 8u, 128u, kRopeHeadDim, kMaxPos, true);

            std::vector<double> got_d(n);
            for (std::size_t i = 0; i < n; ++i) {
                got_d[i] = static_cast<double>(std::bit_cast<float>(got_buf[out_off + i]));
            }
            CHECK(compute_rel_l2(got_d, ref) <= 1e-5);

            // Check every guard region (before x, between x and out, after out) is bit-identically untouched.
            std::size_t guard_mismatches = 0u;
            for (std::size_t i = 0; i < guard_elems; ++i) {
                if (got_buf[i] != kGuardF32) {
                    ++guard_mismatches;
                }
                if (got_buf[guard_elems + n + i] != kGuardF32) {
                    ++guard_mismatches;
                }
                if (got_buf[out_off + n + i] != kGuardF32) {
                    ++guard_mismatches;
                }
            }
            CHECK(guard_mismatches == 0u);
        }

        // 2) BF16 16-byte-aligned (8 elems = 16 B) and 2-byte-only-aligned (1 elem = 2 B) views,
        // exercising both decode (R=1, NT loads) and prefill (R=4).
        constexpr std::uint16_t kGuardBf16 = 0xBEEFu;
        for (const std::size_t guard_pre : {std::size_t{8u}, std::size_t{1u}}) {
            // Keep out_off at the same alignment class mod 16 as x_off.
            const std::size_t guard_mid = (guard_pre == 1u) ? 2u : 8u;
            for (const std::size_t rows : {std::size_t{1u}, std::size_t{4u}}) {
                const Shape shape{rows, 6u, 128u};
                const std::size_t n = shape.numel();
                std::vector<std::int32_t> pos_vals(rows);
                for (std::size_t r = 0; r < rows; ++r) {
                    pos_vals[r] = static_cast<std::int32_t>((r * 17u + 3u) % kMaxPos);
                }
                const amiom::Tensor pos_dev =
                    amiom::Tensor::from_vector<std::int32_t>(pos_vals, Shape{rows}, DataType::I32, dev);

                const std::size_t x_off = guard_pre;
                const std::size_t out_off = guard_pre + n + guard_mid;
                const std::size_t total_elems = out_off + n + guard_pre;
                std::vector<std::uint16_t> backing(total_elems, kGuardBf16);
                std::vector<double> x_ref(n);
                for (std::size_t i = 0; i < n; ++i) {
                    const std::uint16_t h = float_to_bf16_bits(det_val(i, 700 + static_cast<int>(guard_pre + rows)));
                    backing[x_off + i] = h;
                    x_ref[i] = bf16_bits_to_double(h);
                }
                amiom::Tensor buf =
                    amiom::Tensor::from_vector<std::uint16_t>(backing, Shape{total_elems}, DataType::BF16, dev);
                const amiom::Tensor x_view = buf.view(x_off * sizeof(std::uint16_t), shape, DataType::BF16);
                amiom::Tensor out_view = buf.view(out_off * sizeof(std::uint16_t), shape, DataType::BF16);

                amiom::ops::rope(x_view, cs_view, pos_dev, out_view, false);
                const std::vector<std::uint16_t> got_buf = buf.to_vector<std::uint16_t>();
                const std::vector<double> ref =
                    reference_rope_fp64(x_ref, cs_ref, pos_vals, rows, 6u, 128u, kRopeHeadDim, kMaxPos, false);

                std::vector<double> got_d(n);
                for (std::size_t i = 0; i < n; ++i) {
                    got_d[i] = bf16_bits_to_double(got_buf[out_off + i]);
                }
                CHECK(compute_rel_l2(got_d, round_ref_to_bf16(ref)) <= 1e-3);
                CHECK(compute_rel_l2(got_d, ref) <= 2.5e-3);

                std::size_t guard_mismatches = 0u;
                for (std::size_t i = 0; i < guard_pre; ++i) {
                    if (got_buf[i] != kGuardBf16 || got_buf[out_off + n + i] != kGuardBf16) {
                        ++guard_mismatches;
                    }
                }
                for (std::size_t i = 0; i < guard_mid; ++i) {
                    if (got_buf[x_off + n + i] != kGuardBf16) {
                        ++guard_mismatches;
                    }
                }
                CHECK(guard_mismatches == 0u);
            }
        }
    }

    TEST_CASE("rope supports zero-alloc Graph capture and repeated replay with poisoned pad rows") {
        amiom::Device dev(0);
        amiom::Stream& stream = dev.compute_stream();

        constexpr std::size_t kMaxPos = 256u;
        const RopeTableConfig cfg = RopeTableConfig::compressed();
        const amiom::Tensor cos_sin = amiom::ops::build_rope_cos_sin(kMaxPos, cfg, dev, &stream);
        const std::vector<double> cs_ref = reference_cos_sin_fp64(0u, kMaxPos, cfg);

        constexpr std::size_t kAllocRows = 8u;
        constexpr std::size_t kViewRows = 6u;
        constexpr std::size_t kActiveRows = 4u;
        constexpr std::size_t kHeads = 16u;
        constexpr std::size_t kHeadDim = 128u;
        constexpr std::size_t kRowElems = kHeads * kHeadDim;
        constexpr std::uint16_t kPoisonBf16 = 0xDEADu;
        constexpr std::uint32_t kPoisonF32 = 0xDEADBEEFu;

        const Shape full_shape{kAllocRows, kHeads, kHeadDim};
        const Shape view_shape{kViewRows, kHeads, kHeadDim};
        const Shape pos_shape{kViewRows};

        amiom::Tensor x_bf16_full = amiom::zeros(full_shape, DataType::BF16, dev, &stream);
        amiom::Tensor out_bf16_full = amiom::zeros(full_shape, DataType::BF16, dev, &stream);
        amiom::Tensor x_f32_full = amiom::zeros(full_shape, DataType::F32, dev, &stream);
        amiom::Tensor out_f32_full = amiom::zeros(full_shape, DataType::F32, dev, &stream);
        amiom::Tensor pos_dev = amiom::zeros(pos_shape, DataType::I32, dev, &stream);
        stream.synchronize();

        // Active views cover rows 0..5; rows 6..7 remain outside view bounds.
        amiom::Tensor x_bf16_view = x_bf16_full.view(0u, view_shape, DataType::BF16);
        amiom::Tensor out_bf16_view = out_bf16_full.view(0u, view_shape, DataType::BF16);
        amiom::Tensor x_f32_view = x_f32_full.view(0u, view_shape, DataType::F32);
        amiom::Tensor out_f32_view = out_f32_full.view(0u, view_shape, DataType::F32);

        const std::size_t alloc_before = dev.allocated_bytes();

        amiom::Graph graph(dev);
        graph.begin_capture(stream);
        amiom::ops::rope(x_bf16_view, cos_sin, pos_dev, out_bf16_view, false, &stream);
        amiom::ops::rope(x_f32_view, cos_sin, pos_dev, out_f32_view, true, &stream);
        graph.end_capture(stream);

        CHECK(dev.allocated_bytes() == alloc_before);

        for (int replay = 0; replay < 3; ++replay) {
            // Rows 0..3 active, rows 4..5 have pos == -1 sentinel inside view bounds.
            const std::vector<std::int32_t> pos_vals = {
                replay * 23 + 1,
                replay * 23 + 10,
                (replay * 31 + 7) & ~1,
                replay * 19 + 40,
                -1,
                -1,
            };
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::int32_t>{pos_vals}), pos_dev);

            const std::size_t view_elems = kViewRows * kRowElems;
            const std::size_t full_elems = kAllocRows * kRowElems;

            std::vector<std::uint16_t> x_bf16_host(view_elems);
            std::vector<double> x_bf16_ref(view_elems);
            std::vector<float> x_f32_host(view_elems);
            std::vector<double> x_f32_ref(view_elems);
            for (std::size_t i = 0; i < view_elems; ++i) {
                x_bf16_host[i] = float_to_bf16_bits(det_val(i, 800 + replay * 10));
                x_bf16_ref[i] = bf16_bits_to_double(x_bf16_host[i]);
                x_f32_host[i] = det_val(i, 805 + replay * 10);
                x_f32_ref[i] = static_cast<double>(x_f32_host[i]);
            }
            const std::vector<std::uint16_t> poison_bf16(full_elems, kPoisonBf16);
            const std::vector<std::uint32_t> poison_f32(full_elems, kPoisonF32);

            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{x_bf16_host}), x_bf16_view);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{poison_bf16}), out_bf16_full);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{x_f32_host}), x_f32_view);
            amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint32_t>{poison_f32}), out_f32_full);

            graph.replay(stream);
            stream.synchronize();
            CHECK(dev.allocated_bytes() == alloc_before);

            const std::vector<std::uint16_t> got_bf16 = out_bf16_full.to_vector<std::uint16_t>(&stream);
            const std::vector<std::uint32_t> got_f32_u = out_f32_full.to_vector<std::uint32_t>(&stream);

            const std::vector<double> ref_bf16 = reference_rope_fp64(
                x_bf16_ref, cs_ref, pos_vals, kViewRows, kHeads, kHeadDim, kRopeHeadDim, kMaxPos, false);
            const std::vector<double> ref_f32 = reference_rope_fp64(
                x_f32_ref, cs_ref, pos_vals, kViewRows, kHeads, kHeadDim, kRopeHeadDim, kMaxPos, true);

            // Active rows 0..3 match reference.
            const std::size_t active_elems = kActiveRows * kRowElems;
            std::vector<double> active_bf16_got(active_elems);
            std::vector<double> active_bf16_ref(
                ref_bf16.begin(), ref_bf16.begin() + static_cast<std::ptrdiff_t>(active_elems));
            std::vector<double> active_f32_got(active_elems);
            std::vector<double> active_f32_ref(
                ref_f32.begin(), ref_f32.begin() + static_cast<std::ptrdiff_t>(active_elems));
            for (std::size_t i = 0; i < active_elems; ++i) {
                active_bf16_got[i] = bf16_bits_to_double(got_bf16[i]);
                active_f32_got[i] = static_cast<double>(std::bit_cast<float>(got_f32_u[i]));
            }
            CHECK(compute_rel_l2(active_bf16_got, round_ref_to_bf16(active_bf16_ref)) <= 1e-3);
            CHECK(compute_rel_l2(active_bf16_got, active_bf16_ref) <= 2.5e-3);
            CHECK(compute_rel_l2(active_f32_got, active_f32_ref) <= 1e-5);

            // Pad rows 4..5 (pos == -1 sentinel) and 6..7 (outside view bounds) must stay poisoned.
            std::size_t bf16_pad_mismatches = 0u;
            std::size_t f32_pad_mismatches = 0u;
            for (std::size_t i = active_elems; i < full_elems; ++i) {
                if (got_bf16[i] != kPoisonBf16) {
                    ++bf16_pad_mismatches;
                }
                if (got_f32_u[i] != kPoisonF32) {
                    ++f32_pad_mismatches;
                }
            }
            CHECK(bf16_pad_mismatches == 0u);
            CHECK(f32_pad_mismatches == 0u);
        }
    }

}  // TEST_SUITE("device")
