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
#include "amiom/ops/silu_glu.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/silu_glu/silu_glu_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::kDefaultSwiGluLimit;
using amiom::ops::detail::compute_silu_glu_launch_config;
using amiom::ops::detail::kMaxSiluGluGridDim;
using amiom::ops::detail::kSiluGluBlockSize;
using amiom::ops::detail::SiluGluDims;
using amiom::ops::detail::SiluGluLaunchConfig;
using amiom::ops::detail::SiluGluTensorMeta;
using amiom::ops::detail::validate_silu_glu_concat_inputs;
using amiom::ops::detail::validate_silu_glu_inputs;

SiluGluTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer,
    std::size_t byte_offset = 0u,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    const std::size_t elem_bytes = amiom::dtype_info(dtype).block_bytes;
    const std::size_t nbytes = amiom::dtype_info(dtype).is_quantized ? 64u : (shape.numel() * elem_bytes);
    return SiluGluTensorMeta{
        .has_buffer = has_buffer,
        .buffer = buffer,
        .byte_offset = byte_offset,
        .byte_size = nbytes,
        .shape = &shape,
        .dtype = dtype,
        .layout = layout,
        .device = device,
    };
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("kDefaultSwiGluLimit matches DeepSeek-V4.1-Flash contract") { CHECK(kDefaultSwiGluLimit == 10.0f); }

    TEST_CASE("compute_silu_glu_launch_config handles vec8, NT decode gate, and grid caps") {
        // Zero rows or zero width yields a no-op launch config.
        CHECK(compute_silu_glu_launch_config(0u, 2304u, true) == SiluGluLaunchConfig{0u, 0u, 0u, false, false});
        CHECK(compute_silu_glu_launch_config(4u, 0u, true) == SiluGluLaunchConfig{0u, 0u, 0u, false, false});

        // Primary width I=2304 (288 vec8 work items): decode (R==1) enables NT loads; R>1 disables them.
        const std::uint32_t expected_vec8_2304_gx = (288u + kSiluGluBlockSize - 1u) / kSiluGluBlockSize;
        CHECK(
            compute_silu_glu_launch_config(1u, 2304u, true) ==
            SiluGluLaunchConfig{expected_vec8_2304_gx, 1u, kSiluGluBlockSize, true, true});
        CHECK(
            compute_silu_glu_launch_config(2u, 2304u, true) ==
            SiluGluLaunchConfig{expected_vec8_2304_gx, 2u, kSiluGluBlockSize, true, false});
        CHECK(
            compute_silu_glu_launch_config(512u, 2304u, true) ==
            SiluGluLaunchConfig{expected_vec8_2304_gx, 512u, kSiluGluBlockSize, true, false});

        // Unaligned pointer disables vec8 even when I % 8 == 0.
        const std::uint32_t expected_scalar_2304_gx = (2304u + kSiluGluBlockSize - 1u) / kSiluGluBlockSize;
        CHECK(
            compute_silu_glu_launch_config(1u, 2304u, false) ==
            SiluGluLaunchConfig{expected_scalar_2304_gx, 1u, kSiluGluBlockSize, false, true});

        // Non-multiple-of-8 widths fall back to scalar path.
        CHECK(
            compute_silu_glu_launch_config(1u, 1u, true) ==
            SiluGluLaunchConfig{1u, 1u, kSiluGluBlockSize, false, true});
        CHECK(
            compute_silu_glu_launch_config(7u, 7u, true) ==
            SiluGluLaunchConfig{1u, 7u, kSiluGluBlockSize, false, false});
        const std::uint32_t expected_scalar_2307_gx = (2307u + kSiluGluBlockSize - 1u) / kSiluGluBlockSize;
        CHECK(
            compute_silu_glu_launch_config(64u, 2307u, true) ==
            SiluGluLaunchConfig{expected_scalar_2307_gx, 64u, kSiluGluBlockSize, false, false});

        // Grid dimensions cap at kMaxSiluGluGridDim.
        const std::size_t huge_rows = static_cast<std::size_t>(kMaxSiluGluGridDim) + 123u;
        const std::size_t huge_dim = static_cast<std::size_t>(kMaxSiluGluGridDim) * kSiluGluBlockSize * 8u + 8u;
        CHECK(
            compute_silu_glu_launch_config(huge_rows, huge_dim, true) ==
            SiluGluLaunchConfig{kMaxSiluGluGridDim, kMaxSiluGluGridDim, kSiluGluBlockSize, true, false});
    }

    TEST_CASE("validate_silu_glu_inputs accepts valid separate inputs and rejects invalid arguments") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf_g = 1;
        const int buf_u = 2;
        const int buf_o = 3;
        const int buf_w = 4;

        const Shape shape_2d{4, 2304};
        const Shape shape_1d{2304};
        const Shape shape_3d{2, 3, 2304};
        const Shape shape_zero{0, 2304};
        const Shape shape_zero_3d{2, 0, 2304};

        // All 4 input/output dtype pairs are valid; limit <= 0 disables clamping.
        for (DataType in_dt : {DataType::BF16, DataType::F32}) {
            for (DataType out_dt : {DataType::BF16, DataType::F32}) {
                const auto g = make_meta(shape_2d, in_dt, &dev0, &buf_g);
                const auto u = make_meta(shape_2d, in_dt, &dev0, &buf_u);
                const auto o = make_meta(shape_2d, out_dt, &dev0, &buf_o);
                CHECK(validate_silu_glu_inputs(g, u, nullptr, 10.0f, nullptr, nullptr) == SiluGluDims{4u, 2304u});
                CHECK(validate_silu_glu_inputs(g, u, &o, 10.0f, nullptr, &dev0) == SiluGluDims{4u, 2304u});
                CHECK(validate_silu_glu_inputs(g, u, &o, 0.0f, nullptr, &dev0) == SiluGluDims{4u, 2304u});
                CHECK(validate_silu_glu_inputs(g, u, &o, -5.0f, nullptr, &dev0) == SiluGluDims{4u, 2304u});
            }
        }

        // Rank 1, rank 3, zero-row shapes, and row_weights ([R] and [..., 1]) in F32/BF16.
        {
            const Shape w_1d{1};
            const auto g1 = make_meta(shape_1d, DataType::BF16, &dev0, &buf_g);
            const auto u1 = make_meta(shape_1d, DataType::BF16, &dev0, &buf_u);
            const auto w1 = make_meta(w_1d, DataType::F32, &dev0, &buf_w);
            CHECK(validate_silu_glu_inputs(g1, u1, nullptr, 10.0f, &w1, &dev0) == SiluGluDims{1u, 2304u});

            const Shape w3_flat{6};
            const Shape w3_lead{2, 3, 1};
            const auto g3 = make_meta(shape_3d, DataType::F32, &dev0, &buf_g);
            const auto u3 = make_meta(shape_3d, DataType::F32, &dev0, &buf_u);
            const auto wf = make_meta(w3_flat, DataType::BF16, &dev0, &buf_w);
            const auto wl = make_meta(w3_lead, DataType::F32, &dev0, &buf_w);
            CHECK(validate_silu_glu_inputs(g3, u3, nullptr, 10.0f, &wf, &dev0) == SiluGluDims{6u, 2304u});
            CHECK(validate_silu_glu_inputs(g3, u3, nullptr, 10.0f, &wl, &dev0) == SiluGluDims{6u, 2304u});

            const Shape wz_1d{0};
            const Shape wz_2d{0, 1};
            const Shape wz_3d{2, 0, 1};
            const auto gz = make_meta(shape_zero, DataType::BF16, &dev0, &buf_g);
            const auto uz = make_meta(shape_zero, DataType::BF16, &dev0, &buf_u);
            const auto oz = make_meta(shape_zero, DataType::F32, &dev0, &buf_o);
            const auto wz1 = make_meta(wz_1d, DataType::F32, &dev0, &buf_w);
            const auto wz2 = make_meta(wz_2d, DataType::BF16, &dev0, &buf_w);
            CHECK(validate_silu_glu_inputs(gz, uz, &oz, 10.0f, &wz1, &dev0) == SiluGluDims{0u, 2304u});
            CHECK(validate_silu_glu_inputs(gz, uz, &oz, 10.0f, &wz2, &dev0) == SiluGluDims{0u, 2304u});

            const auto gz3 = make_meta(shape_zero_3d, DataType::F32, &dev0, &buf_g);
            const auto uz3 = make_meta(shape_zero_3d, DataType::F32, &dev0, &buf_u);
            const auto wz3 = make_meta(wz_3d, DataType::F32, &dev0, &buf_w);
            CHECK(validate_silu_glu_inputs(gz3, uz3, nullptr, 10.0f, &wz3, &dev0) == SiluGluDims{0u, 2304u});
        }

        // Empty / uninitialized tensors are rejected.
        {
            const auto g = make_meta(shape_2d, DataType::F32, &dev0, &buf_g);
            const auto u = make_meta(shape_2d, DataType::F32, &dev0, &buf_u);
            const auto o = make_meta(shape_2d, DataType::F32, &dev0, &buf_o);
            const Shape w_shape{4};
            const auto empty = make_meta(shape_2d, DataType::F32, &dev0, &buf_g, 0u, StorageLayout::RowMajor, false);
            const auto empty_w = make_meta(w_shape, DataType::F32, &dev0, &buf_w, 0u, StorageLayout::RowMajor, false);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(empty, u, nullptr, 10.0f, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(g, empty, nullptr, 10.0f, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(g, u, &empty, 10.0f, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_silu_glu_inputs(g, u, &o, 10.0f, &empty_w, nullptr), std::invalid_argument);

            // Public entry points reject empty Tensor without opening a GPU.
            const amiom::Tensor empty_t;
            amiom::Tensor empty_out;
            CHECK_THROWS_AS((void)amiom::ops::silu_glu(empty_t, empty_t), std::invalid_argument);
            CHECK_THROWS_AS(amiom::ops::silu_glu(empty_t, empty_t, empty_out), std::invalid_argument);
        }

        // OpaquePacked rejected on all operands.
        {
            const Shape w_shape{4};
            const auto g = make_meta(shape_2d, DataType::BF16, &dev0, &buf_g);
            const auto u = make_meta(shape_2d, DataType::BF16, &dev0, &buf_u);
            const auto o = make_meta(shape_2d, DataType::BF16, &dev0, &buf_o);
            const auto gp = make_meta(shape_2d, DataType::BF16, &dev0, &buf_g, 0u, StorageLayout::OpaquePacked);
            const auto up = make_meta(shape_2d, DataType::BF16, &dev0, &buf_u, 0u, StorageLayout::OpaquePacked);
            const auto op = make_meta(shape_2d, DataType::BF16, &dev0, &buf_o, 0u, StorageLayout::OpaquePacked);
            const auto wp = make_meta(w_shape, DataType::F32, &dev0, &buf_w, 0u, StorageLayout::OpaquePacked);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(gp, u, nullptr, 10.0f, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(g, up, nullptr, 10.0f, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_silu_glu_inputs(g, u, &op, 10.0f, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_silu_glu_inputs(g, u, &o, 10.0f, &wp, nullptr), std::invalid_argument);
        }

        // Unsupported dtypes (F16, I32, Q4_0) and gate/up dtype mismatch rejected.
        {
            const Shape w_shape{4};
            const auto g_bf = make_meta(shape_2d, DataType::BF16, &dev0, &buf_g);
            const auto u_f32 = make_meta(shape_2d, DataType::F32, &dev0, &buf_u);
            const auto u_bf = make_meta(shape_2d, DataType::BF16, &dev0, &buf_u);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(g_bf, u_f32, nullptr, 10.0f, nullptr, nullptr), std::invalid_argument);

            for (DataType bad_dt : {DataType::F16, DataType::I32, DataType::Q4_0}) {
                const auto gb = make_meta(shape_2d, bad_dt, &dev0, &buf_g);
                const auto ub = make_meta(shape_2d, bad_dt, &dev0, &buf_u);
                const auto ob = make_meta(shape_2d, bad_dt, &dev0, &buf_o);
                const auto wb = make_meta(w_shape, bad_dt, &dev0, &buf_w);
                CHECK_THROWS_AS(
                    (void)validate_silu_glu_inputs(gb, ub, nullptr, 10.0f, nullptr, nullptr), std::invalid_argument);
                CHECK_THROWS_AS(
                    (void)validate_silu_glu_inputs(g_bf, u_bf, &ob, 10.0f, nullptr, nullptr), std::invalid_argument);
                CHECK_THROWS_AS(
                    (void)validate_silu_glu_inputs(g_bf, u_bf, nullptr, 10.0f, &wb, nullptr), std::invalid_argument);
            }
        }

        // Shape, rank, inter_dim==0, and row_weights shape mismatches rejected.
        {
            const Shape scalar{};
            const Shape zero_last{4, 0};
            const Shape other_shape{4, 2303};
            const auto gs = make_meta(scalar, DataType::F32, &dev0, &buf_g);
            const auto us = make_meta(scalar, DataType::F32, &dev0, &buf_u);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(gs, us, nullptr, 10.0f, nullptr, nullptr), std::invalid_argument);

            const auto gz = make_meta(zero_last, DataType::F32, &dev0, &buf_g);
            const auto uz = make_meta(zero_last, DataType::F32, &dev0, &buf_u);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(gz, uz, nullptr, 10.0f, nullptr, nullptr), std::invalid_argument);

            const auto g = make_meta(shape_2d, DataType::F32, &dev0, &buf_g);
            const auto u = make_meta(shape_2d, DataType::F32, &dev0, &buf_u);
            const auto u_bad = make_meta(other_shape, DataType::F32, &dev0, &buf_u);
            const auto o_bad = make_meta(other_shape, DataType::F32, &dev0, &buf_o);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(g, u_bad, nullptr, 10.0f, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(g, u, &o_bad, 10.0f, nullptr, nullptr), std::invalid_argument);

            const auto g3 = make_meta(shape_3d, DataType::F32, &dev0, &buf_g);
            const auto u3 = make_meta(shape_3d, DataType::F32, &dev0, &buf_u);
            const Shape w_bad_rank{2, 3};
            const Shape w_bad_lead{3, 2, 1};
            const Shape w_bad_len{5};
            const Shape w_bad_2d{6, 1};
            for (const Shape* ws : {&w_bad_rank, &w_bad_lead, &w_bad_len, &w_bad_2d}) {
                const auto w = make_meta(*ws, DataType::F32, &dev0, &buf_w);
                CHECK_THROWS_AS(
                    (void)validate_silu_glu_inputs(g3, u3, nullptr, 10.0f, &w, nullptr), std::invalid_argument);
            }
        }

        // Non-finite limit rejected.
        {
            const auto g = make_meta(shape_2d, DataType::F32, &dev0, &buf_g);
            const auto u = make_meta(shape_2d, DataType::F32, &dev0, &buf_u);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(
                    g, u, nullptr, std::numeric_limits<float>::quiet_NaN(), nullptr, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(g, u, nullptr, std::numeric_limits<float>::infinity(), nullptr, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(
                    g, u, nullptr, -std::numeric_limits<float>::infinity(), nullptr, nullptr),
                std::invalid_argument);
        }

        // Cross-device tensor and stream mismatches rejected.
        {
            const Shape w_shape{4};
            const auto g0 = make_meta(shape_2d, DataType::F32, &dev0, &buf_g);
            const auto u0 = make_meta(shape_2d, DataType::F32, &dev0, &buf_u);
            const auto u1 = make_meta(shape_2d, DataType::F32, &dev1, &buf_u);
            const auto o1 = make_meta(shape_2d, DataType::F32, &dev1, &buf_o);
            const auto w1 = make_meta(w_shape, DataType::F32, &dev1, &buf_w);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(g0, u1, nullptr, 10.0f, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(g0, u0, &o1, 10.0f, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(g0, u0, nullptr, 10.0f, &w1, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(g0, u0, nullptr, 10.0f, nullptr, &dev1), std::invalid_argument);
        }

        // Aliasing rules for separate silu_glu.
        {
            const Shape s{2, 16};
            const Shape ws{2};
            const auto g = make_meta(s, DataType::F32, &dev0, &buf_g, 0u);
            const auto u = make_meta(s, DataType::F32, &dev0, &buf_u, 0u);
            // Exact in-place out == gate, out == up, and out == gate == up allowed.
            CHECK_NOTHROW((void)validate_silu_glu_inputs(g, u, &g, 10.0f, nullptr, &dev0));
            CHECK_NOTHROW((void)validate_silu_glu_inputs(g, u, &u, 10.0f, nullptr, &dev0));
            CHECK_NOTHROW((void)validate_silu_glu_inputs(g, g, &g, 10.0f, nullptr, &dev0));

            // Read-read aliasing with separate out is allowed.
            const auto u_partial_g = make_meta(s, DataType::F32, &dev0, &buf_g, 16u);
            const auto o_sep = make_meta(s, DataType::F32, &dev0, &buf_o, 0u);
            CHECK_NOTHROW((void)validate_silu_glu_inputs(g, u_partial_g, &o_sep, 10.0f, nullptr, &dev0));
            // But out == gate when gate partially overlaps up must be rejected!
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(g, u_partial_g, &g, 10.0f, nullptr, &dev0), std::invalid_argument);

            // Partial overlap between out and gate or up rejected.
            const auto o_part_g = make_meta(s, DataType::F32, &dev0, &buf_g, 16u);
            const auto o_part_u = make_meta(s, DataType::F32, &dev0, &buf_u, 16u);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(g, u, &o_part_g, 10.0f, nullptr, &dev0), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(g, u, &o_part_u, 10.0f, nullptr, &dev0), std::invalid_argument);

            // Cross-dtype aliasing at same offset rejected.
            const auto o_bf16_same = make_meta(s, DataType::BF16, &dev0, &buf_g, 0u);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(g, u, &o_bf16_same, 10.0f, nullptr, &dev0), std::invalid_argument);

            // Any overlap between out and row_weights rejected.
            const auto w_overlap = make_meta(ws, DataType::F32, &dev0, &buf_o, 0u);
            const auto w_overlap_mid = make_meta(ws, DataType::F32, &dev0, &buf_o, 16u);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(g, u, &o_sep, 10.0f, &w_overlap, &dev0), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_inputs(g, u, &o_sep, 10.0f, &w_overlap_mid, &dev0), std::invalid_argument);
        }
    }

    TEST_CASE("validate_silu_glu_concat_inputs accepts valid concatenated inputs and rejects invalid arguments") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf_gu = 1;
        const int buf_o = 2;
        const int buf_w = 3;

        const Shape gu_2d{4, 4608};
        const Shape out_2d{4, 2304};
        const Shape gu_1d{2};
        const Shape out_1d{1};
        const Shape gu_3d{2, 3, 14};
        const Shape out_3d{2, 3, 7};
        const Shape gu_zero{0, 4608};
        const Shape out_zero{0, 2304};

        // All 4 dtype pairs accepted.
        for (DataType in_dt : {DataType::BF16, DataType::F32}) {
            for (DataType out_dt : {DataType::BF16, DataType::F32}) {
                const auto gu = make_meta(gu_2d, in_dt, &dev0, &buf_gu);
                const auto o = make_meta(out_2d, out_dt, &dev0, &buf_o);
                CHECK(validate_silu_glu_concat_inputs(gu, nullptr, 10.0f, nullptr, nullptr) == SiluGluDims{4u, 2304u});
                CHECK(validate_silu_glu_concat_inputs(gu, &o, 10.0f, nullptr, &dev0) == SiluGluDims{4u, 2304u});
                CHECK(validate_silu_glu_concat_inputs(gu, &o, -1.0f, nullptr, &dev0) == SiluGluDims{4u, 2304u});
            }
        }

        // 1D (I=1), 3D, zero-row, and row_weights ([R] and [..., 1]).
        {
            const Shape w1_s{1};
            const auto gu1 = make_meta(gu_1d, DataType::BF16, &dev0, &buf_gu);
            const auto o1 = make_meta(out_1d, DataType::F32, &dev0, &buf_o);
            const auto w1 = make_meta(w1_s, DataType::BF16, &dev0, &buf_w);
            CHECK(validate_silu_glu_concat_inputs(gu1, &o1, 10.0f, &w1, &dev0) == SiluGluDims{1u, 1u});

            const Shape w3_flat{6};
            const Shape w3_lead{2, 3, 1};
            const auto gu3 = make_meta(gu_3d, DataType::F32, &dev0, &buf_gu);
            const auto o3 = make_meta(out_3d, DataType::BF16, &dev0, &buf_o);
            const auto wf = make_meta(w3_flat, DataType::F32, &dev0, &buf_w);
            const auto wl = make_meta(w3_lead, DataType::BF16, &dev0, &buf_w);
            CHECK(validate_silu_glu_concat_inputs(gu3, &o3, 10.0f, &wf, &dev0) == SiluGluDims{6u, 7u});
            CHECK(validate_silu_glu_concat_inputs(gu3, &o3, 10.0f, &wl, &dev0) == SiluGluDims{6u, 7u});

            const auto guz = make_meta(gu_zero, DataType::BF16, &dev0, &buf_gu);
            const auto oz = make_meta(out_zero, DataType::BF16, &dev0, &buf_o);
            CHECK(validate_silu_glu_concat_inputs(guz, &oz, 10.0f, nullptr, &dev0) == SiluGluDims{0u, 2304u});
        }

        // Odd or zero last dim, rank 0, wrong out shape rejected.
        {
            const Shape scalar{};
            const Shape zero_last{4, 0};
            const Shape odd_1{4, 1};
            const Shape odd_7{4, 7};
            const Shape odd_2305{4, 2305};
            for (const Shape* bad_s : {&scalar, &zero_last, &odd_1, &odd_7, &odd_2305}) {
                const auto gu = make_meta(*bad_s, DataType::F32, &dev0, &buf_gu);
                CHECK_THROWS_AS(
                    (void)validate_silu_glu_concat_inputs(gu, nullptr, 10.0f, nullptr, nullptr), std::invalid_argument);
            }

            const auto gu = make_meta(gu_2d, DataType::F32, &dev0, &buf_gu);
            const auto o_same_width = make_meta(gu_2d, DataType::F32, &dev0, &buf_o);
            const Shape wrong_lead{2, 2, 2304};
            const auto o_wrong_lead = make_meta(wrong_lead, DataType::F32, &dev0, &buf_o);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_concat_inputs(gu, &o_same_width, 10.0f, nullptr, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_concat_inputs(gu, &o_wrong_lead, 10.0f, nullptr, nullptr),
                std::invalid_argument);
        }

        // Empty tensors, OpaquePacked, unsupported dtypes, non-finite limit, device/stream mismatch rejected.
        {
            const auto gu = make_meta(gu_2d, DataType::BF16, &dev0, &buf_gu);
            const auto o = make_meta(out_2d, DataType::BF16, &dev0, &buf_o);
            const auto empty = make_meta(gu_2d, DataType::BF16, &dev0, &buf_gu, 0u, StorageLayout::RowMajor, false);
            const auto packed = make_meta(gu_2d, DataType::BF16, &dev0, &buf_gu, 0u, StorageLayout::OpaquePacked);
            const auto o_packed = make_meta(out_2d, DataType::BF16, &dev0, &buf_o, 0u, StorageLayout::OpaquePacked);
            const auto o_dev1 = make_meta(out_2d, DataType::BF16, &dev1, &buf_o);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_concat_inputs(empty, nullptr, 10.0f, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_concat_inputs(gu, &empty, 10.0f, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_concat_inputs(packed, nullptr, 10.0f, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_concat_inputs(gu, &o_packed, 10.0f, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_concat_inputs(gu, &o_dev1, 10.0f, nullptr, nullptr), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_concat_inputs(gu, &o, 10.0f, nullptr, &dev1), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_concat_inputs(
                    gu, &o, std::numeric_limits<float>::quiet_NaN(), nullptr, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_concat_inputs(gu, &o, std::numeric_limits<float>::infinity(), nullptr, nullptr),
                std::invalid_argument);

            for (DataType bad_dt : {DataType::F16, DataType::I32, DataType::Q4_0}) {
                const auto gu_bad = make_meta(gu_2d, bad_dt, &dev0, &buf_gu);
                const auto o_bad = make_meta(out_2d, bad_dt, &dev0, &buf_o);
                CHECK_THROWS_AS(
                    (void)validate_silu_glu_concat_inputs(gu_bad, nullptr, 10.0f, nullptr, nullptr),
                    std::invalid_argument);
                CHECK_THROWS_AS(
                    (void)validate_silu_glu_concat_inputs(gu, &o_bad, 10.0f, nullptr, nullptr), std::invalid_argument);
            }

            const amiom::Tensor empty_t;
            amiom::Tensor empty_out;
            CHECK_THROWS_AS((void)amiom::ops::silu_glu_concat(empty_t), std::invalid_argument);
            CHECK_THROWS_AS(amiom::ops::silu_glu_concat(empty_t, empty_out), std::invalid_argument);
        }

        // Concat rejects ANY overlap between out and gate_up or out and row_weights.
        {
            const Shape s_gu{2, 32};
            const Shape s_out{2, 16};
            const Shape ws{2};
            const auto gu = make_meta(s_gu, DataType::F32, &dev0, &buf_gu, 0u);
            const auto o_same_start = make_meta(s_out, DataType::F32, &dev0, &buf_gu, 0u);
            const auto o_second_half = make_meta(s_out, DataType::F32, &dev0, &buf_gu, 64u);
            const auto o_sep = make_meta(s_out, DataType::F32, &dev0, &buf_o, 0u);
            const auto w_overlap = make_meta(ws, DataType::F32, &dev0, &buf_o, 0u);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_concat_inputs(gu, &o_same_start, 10.0f, nullptr, &dev0), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_concat_inputs(gu, &o_second_half, 10.0f, nullptr, &dev0),
                std::invalid_argument);
            CHECK_THROWS_AS(
                (void)validate_silu_glu_concat_inputs(gu, &o_sep, 10.0f, &w_overlap, &dev0), std::invalid_argument);
        }
    }

}  // TEST_SUITE("host")

namespace {

double silu_glu_ref_fp64(double g, double u, double limit, double row_weight) {
    if (limit > 0.0) {
        g = std::min(g, limit);
        u = std::clamp(u, -limit, limit);
    }
    const double silu_g = (std::isinf(g) && g < 0.0) ? 0.0 : (g / (1.0 + std::exp(-g)));
    return row_weight * (silu_g * u);
}

float gen_val(std::size_t idx, int seed) {
    const std::int64_t centered =
        static_cast<std::int64_t>((idx * 73u + static_cast<std::size_t>(seed) * 197u) % 2401u) - 1200;
    return static_cast<float>(centered) * 0.0125f;  // range [-15.0, +15.0], exercises clamping at +/-10
}

float gen_weight(std::size_t row, int seed) {
    const std::int64_t centered =
        static_cast<std::int64_t>((row * 29u + static_cast<std::size_t>(seed) * 53u) % 401u) - 100;
    return static_cast<float>(centered) * 0.01f;  // range [-1.0, +3.0]
}

amiom::Tensor upload_floats_as(const std::vector<float>& vals, const Shape& shape, DataType dt, amiom::Device& dev) {
    if (dt == DataType::F32) {
        return amiom::Tensor::from_vector(std::span<const float>{vals}, shape, DataType::F32, dev);
    }
    std::vector<amiom::BFloat16> bf(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) {
        bf[i] = amiom::BFloat16::from_float_rne(vals[i]);
    }
    return amiom::Tensor::from_vector(std::span<const amiom::BFloat16>{bf}, shape, DataType::BF16, dev);
}

std::vector<double> quantize_input_to_fp64(const std::vector<float>& vals, DataType dt) {
    std::vector<double> out(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) {
        if (dt == DataType::BF16) {
            out[i] = static_cast<double>(amiom::BFloat16::from_float_rne(vals[i]).to_float());
        } else {
            out[i] = static_cast<double>(vals[i]);
        }
    }
    return out;
}

std::vector<double> download_to_fp64(const amiom::Tensor& t, amiom::Stream* stream = nullptr) {
    if (t.dtype() == DataType::F32) {
        const std::vector<float> vals = t.to_vector<float>(stream);
        std::vector<double> out(vals.size());
        for (std::size_t i = 0; i < vals.size(); ++i) {
            out[i] = static_cast<double>(vals[i]);
        }
        return out;
    }
    const std::vector<amiom::BFloat16> vals = t.to_vector<amiom::BFloat16>(stream);
    std::vector<double> out(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) {
        out[i] = static_cast<double>(vals[i].to_float());
    }
    return out;
}

double compute_rel_l2(const std::vector<double>& got, const std::vector<double>& ref) {
    REQUIRE(got.size() == ref.size());
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        REQUIRE(std::isfinite(got[i]));
        const double d = got[i] - ref[i];
        err_sq += d * d;
        ref_sq += ref[i] * ref[i];
    }
    const double denom = std::max(std::sqrt(ref_sq), 1e-12);
    return std::sqrt(err_sq) / denom;
}

void verify_silu_glu_case(
    amiom::Device& dev,
    const Shape& out_shape,
    std::size_t rows,
    std::size_t inter_dim,
    DataType in_dt,
    DataType out_dt,
    bool is_concat,
    bool use_weights,
    DataType weight_dt,
    bool weight_nd_shape,
    float limit) {
    const std::size_t n = rows * inter_dim;
    std::vector<float> h_gate(n);
    std::vector<float> h_up(n);
    for (std::size_t i = 0; i < n; ++i) {
        h_gate[i] = gen_val(i, 11);
        h_up[i] = gen_val(i, 23);
    }
    const std::vector<double> g_ref = quantize_input_to_fp64(h_gate, in_dt);
    const std::vector<double> u_ref = quantize_input_to_fp64(h_up, in_dt);

    std::vector<float> h_w(rows, 1.0f);
    std::vector<double> w_ref(rows, 1.0);
    amiom::Tensor d_w;
    const amiom::Tensor* d_w_ptr = nullptr;
    if (use_weights) {
        for (std::size_t r = 0; r < rows; ++r) {
            h_w[r] = gen_weight(r, 37);
        }
        w_ref = quantize_input_to_fp64(h_w, weight_dt);
        Shape w_shape{rows};
        if (weight_nd_shape) {
            std::vector<std::size_t> dims;
            dims.reserve(out_shape.rank());
            for (std::size_t d = 0; d + 1u < out_shape.rank(); ++d) {
                dims.push_back(out_shape[d]);
            }
            dims.push_back(1u);
            w_shape = Shape(std::move(dims));
        }
        d_w = upload_floats_as(h_w, w_shape, weight_dt, dev);
        d_w_ptr = &d_w;
    }

    std::vector<double> ref(n);
    for (std::size_t r = 0; r < rows; ++r) {
        const double rw = w_ref[r];
        for (std::size_t c = 0; c < inter_dim; ++c) {
            const double val = silu_glu_ref_fp64(g_ref[r * inter_dim + c], u_ref[r * inter_dim + c], limit, rw);
            if (out_dt == DataType::BF16) {
                ref[r * inter_dim + c] =
                    static_cast<double>(amiom::BFloat16::from_float_rne(static_cast<float>(val)).to_float());
            } else {
                ref[r * inter_dim + c] = val;
            }
        }
    }

    const double tol = (out_dt == DataType::F32) ? 1e-5 : 1e-3;
    amiom::Tensor d_out = amiom::create_device_tensor(out_shape, out_dt, dev);

    if (!is_concat) {
        const amiom::Tensor d_g = upload_floats_as(h_gate, out_shape, in_dt, dev);
        const amiom::Tensor d_u = upload_floats_as(h_up, out_shape, in_dt, dev);

        const std::size_t alloc_before = dev.allocated_bytes();
        amiom::ops::silu_glu(d_g, d_u, d_out, limit, d_w_ptr);
        CHECK(dev.allocated_bytes() == alloc_before);
        const std::vector<double> got_pre = download_to_fp64(d_out);
        CHECK(compute_rel_l2(got_pre, ref) <= tol);

        if (out_dt == in_dt) {
            const amiom::Tensor d_alloc = amiom::ops::silu_glu(d_g, d_u, limit, d_w_ptr);
            CHECK(d_alloc.shape() == out_shape);
            CHECK(d_alloc.dtype() == in_dt);
            const std::vector<double> got_alloc = download_to_fp64(d_alloc);
            CHECK(compute_rel_l2(got_alloc, ref) <= tol);
        }
    } else {
        std::vector<std::size_t> gu_dims;
        gu_dims.reserve(out_shape.rank());
        for (std::size_t d = 0; d + 1u < out_shape.rank(); ++d) {
            gu_dims.push_back(out_shape[d]);
        }
        gu_dims.push_back(2u * inter_dim);
        const Shape gu_shape(std::move(gu_dims));

        std::vector<float> h_gu(rows * 2u * inter_dim);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < inter_dim; ++c) {
                h_gu[r * 2u * inter_dim + c] = h_gate[r * inter_dim + c];
                h_gu[r * 2u * inter_dim + inter_dim + c] = h_up[r * inter_dim + c];
            }
        }
        const amiom::Tensor d_gu = upload_floats_as(h_gu, gu_shape, in_dt, dev);

        const std::size_t alloc_before = dev.allocated_bytes();
        amiom::ops::silu_glu_concat(d_gu, d_out, limit, d_w_ptr);
        CHECK(dev.allocated_bytes() == alloc_before);
        const std::vector<double> got_pre = download_to_fp64(d_out);
        CHECK(compute_rel_l2(got_pre, ref) <= tol);

        if (out_dt == in_dt) {
            const amiom::Tensor d_alloc = amiom::ops::silu_glu_concat(d_gu, limit, d_w_ptr);
            CHECK(d_alloc.shape() == out_shape);
            CHECK(d_alloc.dtype() == in_dt);
            const std::vector<double> got_alloc = download_to_fp64(d_alloc);
            CHECK(compute_rel_l2(got_alloc, ref) <= tol);
        }
    }
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("silu_glu and silu_glu_concat accuracy matches fp64 reference across dtypes, shapes, and row_weights") {
        amiom::Device dev(0);

        constexpr std::size_t kRows[] = {0u, 1u, 7u, 64u};
        constexpr std::size_t kWidths[] = {1u, 7u, 2304u, 2307u};
        constexpr DataType kDTypes[] = {DataType::BF16, DataType::F32};

        // Full grid of rows x widths x (sep, concat) x all 4 dtype pairs x weight modes (none, F32, BF16).
        for (const std::size_t rows : kRows) {
            for (const std::size_t width : kWidths) {
                const Shape shape{rows, width};
                for (const bool is_concat : {false, true}) {
                    for (const DataType in_dt : kDTypes) {
                        for (const DataType out_dt : kDTypes) {
                            verify_silu_glu_case(
                                dev, shape, rows, width, in_dt, out_dt, is_concat, false, DataType::F32, false, 10.0f);
                            verify_silu_glu_case(
                                dev, shape, rows, width, in_dt, out_dt, is_concat, true, DataType::F32, false, 10.0f);
                            verify_silu_glu_case(
                                dev, shape, rows, width, in_dt, out_dt, is_concat, true, DataType::BF16, true, 10.0f);
                        }
                    }
                }
            }
        }

        // Also check 1D [I] and 3D [B, T, I] shapes with [R] and [..., 1] row_weights.
        verify_silu_glu_case(
            dev, Shape{2304u}, 1u, 2304u, DataType::BF16, DataType::BF16, false, true, DataType::F32, true, 10.0f);
        verify_silu_glu_case(
            dev, Shape{2304u}, 1u, 2304u, DataType::F32, DataType::BF16, true, true, DataType::BF16, false, 10.0f);
        verify_silu_glu_case(
            dev,
            Shape{2u, 3u, 2304u},
            6u,
            2304u,
            DataType::BF16,
            DataType::F32,
            false,
            true,
            DataType::F32,
            true,
            10.0f);
        verify_silu_glu_case(
            dev, Shape{2u, 3u, 7u}, 6u, 7u, DataType::F32, DataType::F32, true, true, DataType::BF16, false, 10.0f);
    }

    TEST_CASE("silu_glu enforces pre-silu clamp placement, unclamped mode, extreme negative no-NaN, and in-place") {
        amiom::Device dev(0);

        // 1. Pre-silu clamp placement (Q1): silu(min(g, limit)) * clamp(u, -limit, limit)
        // Explicitly distinguishes pre-silu clamping from post-silu clamping (min(silu(g), limit)).
        for (const bool is_concat : {false, true}) {
            for (const std::size_t width : {std::size_t{5u}, std::size_t{8u}}) {
                // limit = 1.0: g = 15.0 -> silu(1.0) = 0.73105858 (post-silu would give 1.0).
                // g = -2.0 (< -limit) is NOT lower-clamped: silu(-2.0) = -0.23840584 (not silu(-1.0) = -0.26894142).
                // u = 25.0 -> +1.0, u = -25.0 -> -1.0.
                std::vector<float> h_g(width, 0.5f);
                std::vector<float> h_u(width, 0.5f);
                h_g[0] = 15.0f;
                h_u[0] = 1.0f;
                h_g[1] = -2.0f;
                h_u[1] = 1.0f;
                h_g[2] = 15.0f;
                h_u[2] = 25.0f;
                h_g[3] = 15.0f;
                h_u[3] = -25.0f;
                h_g[4] = -15.0f;
                h_u[4] = 25.0f;

                auto run_f32 = [&](const std::vector<float>& g, const std::vector<float>& u, float limit) {
                    const Shape s{1u, width};
                    if (!is_concat) {
                        const amiom::Tensor dg = upload_floats_as(g, s, DataType::F32, dev);
                        const amiom::Tensor du = upload_floats_as(u, s, DataType::F32, dev);
                        return amiom::ops::silu_glu(dg, du, limit).to_vector<float>();
                    }
                    std::vector<float> gu(2u * width);
                    std::copy(g.begin(), g.end(), gu.begin());
                    std::copy(u.begin(), u.end(), gu.begin() + static_cast<std::ptrdiff_t>(width));
                    const amiom::Tensor dgu = upload_floats_as(gu, Shape{1u, 2u * width}, DataType::F32, dev);
                    return amiom::ops::silu_glu_concat(dgu, limit).to_vector<float>();
                };

                // limit = 1.0f
                {
                    const std::vector<float> got = run_f32(h_g, h_u, 1.0f);
                    const double silu_1 = 1.0 / (1.0 + std::exp(-1.0));
                    const double silu_neg2 = -2.0 / (1.0 + std::exp(2.0));
                    const double silu_neg1 = -1.0 / (1.0 + std::exp(1.0));
                    const double silu_neg15 = -15.0 / (1.0 + std::exp(15.0));

                    CHECK(std::abs(static_cast<double>(got[0]) - silu_1) <= 1e-5);
                    CHECK(std::abs(static_cast<double>(got[0]) - 1.0) > 0.2);  // rules out post-silu clamp
                    CHECK(std::abs(static_cast<double>(got[1]) - silu_neg2) <= 1e-5);
                    CHECK(std::abs(static_cast<double>(got[1]) - silu_neg1) > 0.02);  // rules out lower gate clamp
                    CHECK(std::abs(static_cast<double>(got[2]) - silu_1) <= 1e-5);
                    CHECK(std::abs(static_cast<double>(got[3]) - (-silu_1)) <= 1e-5);
                    CHECK(std::abs(static_cast<double>(got[4]) - silu_neg15) <= 1e-5);
                }

                // limit = 10.0f: g = 20.0, u = 1.0 -> silu(10.0) = 9.99954602 (post-silu would give 10.0).
                {
                    std::vector<float> g10(width, 2.0f);
                    std::vector<float> u10(width, 1.0f);
                    g10[0] = 20.0f;
                    u10[0] = 1.0f;
                    g10[1] = 20.0f;
                    u10[1] = 25.0f;
                    g10[2] = 20.0f;
                    u10[2] = -25.0f;
                    g10[3] = -15.0f;
                    u10[3] = 25.0f;

                    const std::vector<float> got = run_f32(g10, u10, 10.0f);
                    const double silu_10 = 10.0 / (1.0 + std::exp(-10.0));
                    const double silu_neg15 = -15.0 / (1.0 + std::exp(15.0));

                    CHECK(std::abs(static_cast<double>(got[0]) - silu_10) <= 1e-5);
                    CHECK(std::abs(static_cast<double>(got[0]) - 10.0) > 3e-4);  // rules out post-silu clamp
                    CHECK(std::abs(static_cast<double>(got[1]) - (silu_10 * 10.0)) <= 1e-4);
                    CHECK(std::abs(static_cast<double>(got[2]) - (-silu_10 * 10.0)) <= 1e-4);
                    CHECK(std::abs(static_cast<double>(got[3]) - (silu_neg15 * 10.0)) <= 1e-5);
                }

                // limit <= 0.0f disables clamping.
                for (const float unclamped_limit : {0.0f, -5.0f}) {
                    std::vector<float> gu_g(width, 15.0f);
                    std::vector<float> gu_u(width, 20.0f);
                    gu_u[1] = -20.0f;
                    const std::vector<float> got = run_f32(gu_g, gu_u, unclamped_limit);
                    const double silu_15 = 15.0 / (1.0 + std::exp(-15.0));
                    CHECK(std::abs(static_cast<double>(got[0]) - (silu_15 * 20.0)) <= 1e-3);
                    CHECK(std::abs(static_cast<double>(got[1]) - (-silu_15 * 20.0)) <= 1e-3);
                }
            }
        }

        // 2. Extreme negative g and -inf produce 0.0 without NaN on both vec8 and scalar paths, F32 and BF16.
        for (const std::size_t width : {std::size_t{5u}, std::size_t{8u}}) {
            std::vector<float> g_ext(width, -100.0f);
            std::vector<float> u_ext(width, 3.5f);
            g_ext[0] = -std::numeric_limits<float>::infinity();
            g_ext[1] = -1e20f;
            g_ext[2] = -100.0f;
            g_ext[3] = -88.5f;
            g_ext[4] = -88.0f;
            u_ext[0] = -25.0f;

            for (const DataType dt : {DataType::F32, DataType::BF16}) {
                const Shape s{1u, width};
                const amiom::Tensor dg = upload_floats_as(g_ext, s, dt, dev);
                const amiom::Tensor du = upload_floats_as(u_ext, s, dt, dev);
                const amiom::Tensor out_sep = amiom::ops::silu_glu(dg, du, 10.0f);
                const std::vector<double> got_sep = download_to_fp64(out_sep);
                for (std::size_t i = 0; i < width; ++i) {
                    CHECK(std::isfinite(got_sep[i]));
                    if (i < 4u) {
                        CHECK(got_sep[i] == 0.0);
                    }
                }
            }
        }

        // 3. Exact in-place out == gate, out == up, and out == gate == up for silu_glu (F32 & BF16, vec8 & scalar).
        for (const DataType dt : {DataType::F32, DataType::BF16}) {
            for (const Shape& shape : {Shape{4u, 2304u}, Shape{3u, 17u}}) {
                const std::size_t rows = shape[0];
                const std::size_t width = shape[1];
                const std::size_t n = shape.numel();
                std::vector<float> h_g(n);
                std::vector<float> h_u(n);
                std::vector<float> h_w(rows);
                for (std::size_t i = 0; i < n; ++i) {
                    h_g[i] = gen_val(i, 41);
                    h_u[i] = gen_val(i, 43);
                }
                for (std::size_t r = 0; r < rows; ++r) {
                    h_w[r] = gen_weight(r, 47);
                }
                const std::vector<double> g_ref = quantize_input_to_fp64(h_g, dt);
                const std::vector<double> u_ref = quantize_input_to_fp64(h_u, dt);
                const std::vector<double> w_ref = quantize_input_to_fp64(h_w, DataType::F32);
                const amiom::Tensor d_w = upload_floats_as(h_w, Shape{rows}, DataType::F32, dev);
                const double tol = (dt == DataType::F32) ? 1e-5 : 1e-3;

                std::vector<double> ref_gu(n);
                std::vector<double> ref_gg(n);
                for (std::size_t r = 0; r < rows; ++r) {
                    for (std::size_t c = 0; c < width; ++c) {
                        const double v_gu =
                            silu_glu_ref_fp64(g_ref[r * width + c], u_ref[r * width + c], 10.0, w_ref[r]);
                        const double v_gg = silu_glu_ref_fp64(g_ref[r * width + c], g_ref[r * width + c], 10.0, 1.0);
                        ref_gu[r * width + c] =
                            (dt == DataType::BF16)
                                ? static_cast<double>(
                                      amiom::BFloat16::from_float_rne(static_cast<float>(v_gu)).to_float())
                                : v_gu;
                        ref_gg[r * width + c] =
                            (dt == DataType::BF16)
                                ? static_cast<double>(
                                      amiom::BFloat16::from_float_rne(static_cast<float>(v_gg)).to_float())
                                : v_gg;
                    }
                }

                // out == gate
                {
                    amiom::Tensor d_g = upload_floats_as(h_g, shape, dt, dev);
                    const amiom::Tensor d_u = upload_floats_as(h_u, shape, dt, dev);
                    const std::size_t alloc_before = dev.allocated_bytes();
                    amiom::ops::silu_glu(d_g, d_u, d_g, 10.0f, &d_w);
                    CHECK(dev.allocated_bytes() == alloc_before);
                    CHECK(compute_rel_l2(download_to_fp64(d_g), ref_gu) <= tol);
                }

                // out == up
                {
                    const amiom::Tensor d_g = upload_floats_as(h_g, shape, dt, dev);
                    amiom::Tensor d_u = upload_floats_as(h_u, shape, dt, dev);
                    const std::size_t alloc_before = dev.allocated_bytes();
                    amiom::ops::silu_glu(d_g, d_u, d_u, 10.0f, &d_w);
                    CHECK(dev.allocated_bytes() == alloc_before);
                    CHECK(compute_rel_l2(download_to_fp64(d_u), ref_gu) <= tol);
                }

                // out == gate == up
                {
                    amiom::Tensor d_g = upload_floats_as(h_g, shape, dt, dev);
                    const std::size_t alloc_before = dev.allocated_bytes();
                    amiom::ops::silu_glu(d_g, d_g, d_g, 10.0f, nullptr);
                    CHECK(dev.allocated_bytes() == alloc_before);
                    CHECK(compute_rel_l2(download_to_fp64(d_g), ref_gg) <= tol);
                }
            }
        }

        // 4. Device-side validation rejects illegal aliasing on real device buffers.
        {
            const amiom::Tensor backing = amiom::zeros(Shape{64u}, DataType::F32, dev);
            const amiom::Tensor g = backing.view(0u, Shape{2u, 16u}, DataType::F32);
            const amiom::Tensor u = backing.view(32u * sizeof(float), Shape{2u, 16u}, DataType::F32);
            amiom::Tensor out_partial = backing.view(4u * sizeof(float), Shape{2u, 16u}, DataType::F32);
            amiom::Tensor out_cross_dt = backing.view(0u, Shape{2u, 16u}, DataType::BF16);
            amiom::Tensor out_concat_alias = backing.view(0u, Shape{2u, 8u}, DataType::F32);
            const amiom::Tensor w_alias = backing.view(0u, Shape{2u}, DataType::F32);
            amiom::Tensor out_w_alias = backing.view(0u, Shape{2u, 16u}, DataType::F32);

            CHECK_THROWS_AS(amiom::ops::silu_glu(g, u, out_partial), std::invalid_argument);
            CHECK_THROWS_AS(amiom::ops::silu_glu(g, u, out_cross_dt), std::invalid_argument);
            CHECK_THROWS_AS(amiom::ops::silu_glu(g, u, out_w_alias, 10.0f, &w_alias), std::invalid_argument);
            CHECK_THROWS_AS(amiom::ops::silu_glu_concat(g, out_concat_alias), std::invalid_argument);
        }
    }

    TEST_CASE("silu_glu and silu_glu_concat preserve sentinels on aligned and sub-16B non-zero-offset views") {
        amiom::Device dev(0);

        auto check_views = [&](DataType dt, std::size_t guard_elems, std::size_t rows, std::size_t width) {
            const std::size_t n = rows * width;
            const std::size_t w_pad = guard_elems;
            // Layout inside one backing buffer:
            // [guard] [gate: n] [guard] [up: n] [guard] [gate_up: 2n] [guard] [weights: rows] [guard]
            // [out_sep: n] [guard] [out_concat: n] [guard]
            const std::size_t g_off = guard_elems;
            const std::size_t u_off = g_off + n + guard_elems;
            const std::size_t gu_off = u_off + n + guard_elems;
            const std::size_t w_off = gu_off + 2u * n + guard_elems;
            const std::size_t os_off = w_off + rows + w_pad;
            const std::size_t oc_off = os_off + n + guard_elems;
            const std::size_t total = oc_off + n + guard_elems;

            std::vector<float> h_gate(n);
            std::vector<float> h_up(n);
            std::vector<float> h_w(rows);
            for (std::size_t i = 0; i < n; ++i) {
                h_gate[i] = gen_val(i, 61);
                h_up[i] = gen_val(i, 67);
            }
            for (std::size_t r = 0; r < rows; ++r) {
                h_w[r] = gen_weight(r, 71);
            }

            const std::vector<double> g_ref = quantize_input_to_fp64(h_gate, dt);
            const std::vector<double> u_ref = quantize_input_to_fp64(h_up, dt);
            const std::vector<double> w_ref = quantize_input_to_fp64(h_w, dt);
            std::vector<double> ref(n);
            for (std::size_t r = 0; r < rows; ++r) {
                for (std::size_t c = 0; c < width; ++c) {
                    const double v = silu_glu_ref_fp64(g_ref[r * width + c], u_ref[r * width + c], 10.0, w_ref[r]);
                    ref[r * width + c] =
                        (dt == DataType::BF16)
                            ? static_cast<double>(amiom::BFloat16::from_float_rne(static_cast<float>(v)).to_float())
                            : v;
                }
            }

            const std::size_t elem_bytes = amiom::dtype_info(dt).block_bytes;
            const double tol = (dt == DataType::F32) ? 1e-5 : 1e-3;

            auto check_guards = [&](const auto& got_backing, auto sentinel) {
                auto verify_range = [&](std::size_t begin, std::size_t count) {
                    for (std::size_t i = 0; i < count; ++i) {
                        CHECK(got_backing[begin + i] == sentinel);
                    }
                };
                verify_range(0u, guard_elems);
                verify_range(g_off + n, guard_elems);
                verify_range(u_off + n, guard_elems);
                verify_range(gu_off + 2u * n, guard_elems);
                verify_range(w_off + rows, w_pad);
                verify_range(os_off + n, guard_elems);
                verify_range(oc_off + n, guard_elems);
            };

            if (dt == DataType::F32) {
                constexpr float kSentinel = -9876.5f;
                std::vector<float> backing(total, kSentinel);
                for (std::size_t i = 0; i < n; ++i) {
                    backing[g_off + i] = h_gate[i];
                    backing[u_off + i] = h_up[i];
                    backing[os_off + i] = 0.0f;
                    backing[oc_off + i] = 0.0f;
                }
                for (std::size_t r = 0; r < rows; ++r) {
                    backing[w_off + r] = h_w[r];
                    for (std::size_t c = 0; c < width; ++c) {
                        backing[gu_off + r * 2u * width + c] = h_gate[r * width + c];
                        backing[gu_off + r * 2u * width + width + c] = h_up[r * width + c];
                    }
                }
                const amiom::Tensor parent =
                    amiom::Tensor::from_vector(std::span<const float>{backing}, Shape{total}, DataType::F32, dev);
                const amiom::Tensor vg = parent.view(g_off * elem_bytes, Shape{rows, width}, DataType::F32);
                const amiom::Tensor vu = parent.view(u_off * elem_bytes, Shape{rows, width}, DataType::F32);
                const amiom::Tensor vgu = parent.view(gu_off * elem_bytes, Shape{rows, 2u * width}, DataType::F32);
                const amiom::Tensor vw = parent.view(w_off * elem_bytes, Shape{rows, 1u}, DataType::F32);
                amiom::Tensor vos = parent.view(os_off * elem_bytes, Shape{rows, width}, DataType::F32);
                amiom::Tensor voc = parent.view(oc_off * elem_bytes, Shape{rows, width}, DataType::F32);

                const std::size_t alloc_before = dev.allocated_bytes();
                amiom::ops::silu_glu(vg, vu, vos, 10.0f, &vw);
                amiom::ops::silu_glu_concat(vgu, voc, 10.0f, &vw);
                CHECK(dev.allocated_bytes() == alloc_before);

                CHECK(compute_rel_l2(download_to_fp64(vos), ref) <= tol);
                CHECK(compute_rel_l2(download_to_fp64(voc), ref) <= tol);
                check_guards(parent.to_vector<float>(), kSentinel);
            } else {
                constexpr std::uint16_t kSentinelBits = 0xBEEFu;
                const amiom::BFloat16 sentinel{kSentinelBits};
                std::vector<amiom::BFloat16> backing(total, sentinel);
                for (std::size_t i = 0; i < n; ++i) {
                    backing[g_off + i] = amiom::BFloat16::from_float_rne(h_gate[i]);
                    backing[u_off + i] = amiom::BFloat16::from_float_rne(h_up[i]);
                    backing[os_off + i] = amiom::BFloat16{0u};
                    backing[oc_off + i] = amiom::BFloat16{0u};
                }
                for (std::size_t r = 0; r < rows; ++r) {
                    backing[w_off + r] = amiom::BFloat16::from_float_rne(h_w[r]);
                    for (std::size_t c = 0; c < width; ++c) {
                        backing[gu_off + r * 2u * width + c] = amiom::BFloat16::from_float_rne(h_gate[r * width + c]);
                        backing[gu_off + r * 2u * width + width + c] =
                            amiom::BFloat16::from_float_rne(h_up[r * width + c]);
                    }
                }
                const amiom::Tensor parent = amiom::Tensor::from_vector(
                    std::span<const amiom::BFloat16>{backing}, Shape{total}, DataType::BF16, dev);
                const amiom::Tensor vg = parent.view(g_off * elem_bytes, Shape{rows, width}, DataType::BF16);
                const amiom::Tensor vu = parent.view(u_off * elem_bytes, Shape{rows, width}, DataType::BF16);
                const amiom::Tensor vgu = parent.view(gu_off * elem_bytes, Shape{rows, 2u * width}, DataType::BF16);
                const amiom::Tensor vw = parent.view(w_off * elem_bytes, Shape{rows}, DataType::BF16);
                amiom::Tensor vos = parent.view(os_off * elem_bytes, Shape{rows, width}, DataType::BF16);
                amiom::Tensor voc = parent.view(oc_off * elem_bytes, Shape{rows, width}, DataType::BF16);

                const std::size_t alloc_before = dev.allocated_bytes();
                amiom::ops::silu_glu(vg, vu, vos, 10.0f, &vw);
                amiom::ops::silu_glu_concat(vgu, voc, 10.0f, &vw);
                CHECK(dev.allocated_bytes() == alloc_before);

                CHECK(compute_rel_l2(download_to_fp64(vos), ref) <= tol);
                CHECK(compute_rel_l2(download_to_fp64(voc), ref) <= tol);
                check_guards(parent.to_vector<amiom::BFloat16>(), sentinel);
            }
        };

        // 16-byte-aligned views (exercises vec8 on I=2304, decode R=1 and multi-row R=4).
        check_views(DataType::F32, 16u, 4u, 2304u);
        check_views(DataType::BF16, 16u, 4u, 2304u);
        check_views(DataType::BF16, 16u, 1u, 2304u);

        // Sub-16-byte-aligned views (4B for F32, 2B for BF16) with I % 8 == 0 -> forces scalar fallback safely.
        check_views(DataType::F32, 1u, 3u, 32u);
        check_views(DataType::BF16, 3u, 3u, 32u);
    }

    TEST_CASE("silu_glu and silu_glu_concat capture and replay in amiom::Graph with zero allocations") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);

        auto run_graph_test = [&](DataType dt, std::size_t active_rows, std::size_t pad_rows, std::size_t width) {
            const std::size_t total_rows = active_rows + pad_rows;
            const std::size_t active_n = active_rows * width;
            const std::size_t total_n = total_rows * width;
            const std::size_t elem_bytes = amiom::dtype_info(dt).block_bytes;
            const double tol = (dt == DataType::F32) ? 1e-5 : 1e-3;

            amiom::Tensor buf_g = amiom::create_device_tensor(Shape{total_rows, width}, dt, dev);
            amiom::Tensor buf_u = amiom::create_device_tensor(Shape{total_rows, width}, dt, dev);
            amiom::Tensor buf_gu = amiom::create_device_tensor(Shape{total_rows, 2u * width}, dt, dev);
            amiom::Tensor buf_w = amiom::create_device_tensor(Shape{total_rows}, DataType::F32, dev);
            amiom::Tensor buf_out_sep = amiom::create_device_tensor(Shape{total_rows, width}, dt, dev);
            amiom::Tensor buf_out_cat = amiom::create_device_tensor(Shape{total_rows, width}, dt, dev);

            // Poison the full output buffers so pad rows outside the captured view hold a sentinel pattern.
            constexpr float kPoisonF32 = -4321.25f;
            const amiom::BFloat16 kPoisonBf16{0xC507u};
            if (dt == DataType::F32) {
                const std::vector<float> poison(total_n, kPoisonF32);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{poison}), buf_out_sep);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{poison}), buf_out_cat);
            } else {
                const std::vector<amiom::BFloat16> poison(total_n, kPoisonBf16);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const amiom::BFloat16>{poison}), buf_out_sep);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const amiom::BFloat16>{poison}), buf_out_cat);
            }
            stream.synchronize();

            const amiom::Tensor vg = buf_g.view(0u, Shape{active_rows, width}, dt);
            const amiom::Tensor vu = buf_u.view(0u, Shape{active_rows, width}, dt);
            const amiom::Tensor vgu = buf_gu.view(0u, Shape{active_rows, 2u * width}, dt);
            const amiom::Tensor vw = buf_w.view(0u, Shape{active_rows}, DataType::F32);
            amiom::Tensor vos = buf_out_sep.view(0u, Shape{active_rows, width}, dt);
            amiom::Tensor voc = buf_out_cat.view(0u, Shape{active_rows, width}, dt);

            const std::size_t alloc_baseline = dev.allocated_bytes();

            amiom::Graph graph(dev);
            graph.begin_capture(stream);
            amiom::ops::silu_glu(vg, vu, vos, 10.0f, &vw, &stream);
            amiom::ops::silu_glu_concat(vgu, voc, 10.0f, &vw, &stream);
            graph.end_capture(stream);
            CHECK(graph.is_captured());
            CHECK(dev.allocated_bytes() == alloc_baseline);

            for (int round = 1; round <= 3; ++round) {
                std::vector<float> h_g(active_n);
                std::vector<float> h_u(active_n);
                std::vector<float> h_gu(2u * active_n);
                std::vector<float> h_w(active_rows);
                for (std::size_t i = 0; i < active_n; ++i) {
                    h_g[i] = gen_val(i, 80 + round * 3);
                    h_u[i] = gen_val(i, 81 + round * 3);
                }
                for (std::size_t r = 0; r < active_rows; ++r) {
                    h_w[r] = gen_weight(r, 82 + round * 3);
                    for (std::size_t c = 0; c < width; ++c) {
                        h_gu[r * 2u * width + c] = h_g[r * width + c];
                        h_gu[r * 2u * width + width + c] = h_u[r * width + c];
                    }
                }

                if (dt == DataType::F32) {
                    amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{h_g}), buf_g, 0u);
                    amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{h_u}), buf_u, 0u);
                    amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{h_gu}), buf_gu, 0u);
                } else {
                    auto pack = [](const std::vector<float>& src) {
                        std::vector<amiom::BFloat16> dst(src.size());
                        for (std::size_t i = 0; i < src.size(); ++i) {
                            dst[i] = amiom::BFloat16::from_float_rne(src[i]);
                        }
                        return dst;
                    };
                    const auto bf_g = pack(h_g);
                    const auto bf_u = pack(h_u);
                    const auto bf_gu = pack(h_gu);
                    amiom::copy_to_device(stream, std::as_bytes(std::span<const amiom::BFloat16>{bf_g}), buf_g, 0u);
                    amiom::copy_to_device(stream, std::as_bytes(std::span<const amiom::BFloat16>{bf_u}), buf_u, 0u);
                    amiom::copy_to_device(stream, std::as_bytes(std::span<const amiom::BFloat16>{bf_gu}), buf_gu, 0u);
                }
                amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{h_w}), buf_w, 0u);

                // Re-poison pad rows before replay and zero active output region.
                const std::vector<std::byte> zero_active(active_n * elem_bytes, std::byte{0});
                amiom::copy_to_device(stream, zero_active, buf_out_sep, 0u);
                amiom::copy_to_device(stream, zero_active, buf_out_cat, 0u);

                graph.replay(stream);
                stream.synchronize();
                CHECK(dev.allocated_bytes() == alloc_baseline);

                const std::vector<double> g_ref = quantize_input_to_fp64(h_g, dt);
                const std::vector<double> u_ref = quantize_input_to_fp64(h_u, dt);
                std::vector<double> ref(active_n);
                for (std::size_t r = 0; r < active_rows; ++r) {
                    for (std::size_t c = 0; c < width; ++c) {
                        const double v = silu_glu_ref_fp64(g_ref[r * width + c], u_ref[r * width + c], 10.0, h_w[r]);
                        ref[r * width + c] =
                            (dt == DataType::BF16)
                                ? static_cast<double>(amiom::BFloat16::from_float_rne(static_cast<float>(v)).to_float())
                                : v;
                    }
                }

                CHECK(compute_rel_l2(download_to_fp64(vos, &stream), ref) <= tol);
                CHECK(compute_rel_l2(download_to_fp64(voc, &stream), ref) <= tol);

                // Verify poisoned pad rows outside the captured view are untouched.
                if (dt == DataType::F32) {
                    const std::vector<float> full_sep = buf_out_sep.to_vector<float>(&stream);
                    const std::vector<float> full_cat = buf_out_cat.to_vector<float>(&stream);
                    for (std::size_t i = active_n; i < total_n; ++i) {
                        CHECK(full_sep[i] == kPoisonF32);
                        CHECK(full_cat[i] == kPoisonF32);
                    }
                } else {
                    const std::vector<amiom::BFloat16> full_sep = buf_out_sep.to_vector<amiom::BFloat16>(&stream);
                    const std::vector<amiom::BFloat16> full_cat = buf_out_cat.to_vector<amiom::BFloat16>(&stream);
                    for (std::size_t i = active_n; i < total_n; ++i) {
                        CHECK(full_sep[i] == kPoisonBf16);
                        CHECK(full_cat[i] == kPoisonBf16);
                    }
                }
            }
        };

        // Decode (R=1, NT loads) and prefill (R=4) with poisoned pad rows for both BF16 and F32.
        run_graph_test(DataType::BF16, 1u, 3u, 2304u);
        run_graph_test(DataType::F32, 4u, 4u, 2304u);
        run_graph_test(DataType::BF16, 3u, 2u, 2307u);
    }

}  // TEST_SUITE("device")
