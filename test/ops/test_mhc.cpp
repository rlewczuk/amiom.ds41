// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/graph.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/mhc.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/mhc/mhc_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::kHcDefaultNormEps;
using amiom::ops::kHcDefaultSinkhornEps;
using amiom::ops::kHcDefaultSinkhornIters;
using amiom::ops::kHcMixDim;
using amiom::ops::kHcMult;
using amiom::ops::detail::compute_hc_mixes_launch_config;
using amiom::ops::detail::compute_hc_post_launch_config;
using amiom::ops::detail::compute_hc_pre_launch_config;
using amiom::ops::detail::compute_hc_sinkhorn_launch_config;
using amiom::ops::detail::HcMixesDims;
using amiom::ops::detail::HcMixesLaunchConfig;
using amiom::ops::detail::HcPostDims;
using amiom::ops::detail::HcPreDims;
using amiom::ops::detail::HcSinkhornLaunchConfig;
using amiom::ops::detail::HcSplitDims;
using amiom::ops::detail::HcStreamLaunchConfig;
using amiom::ops::detail::kMaxMhcGridDim;
using amiom::ops::detail::kMhcBlockSize;
using amiom::ops::detail::kMhcPrefillRowThreshold;
using amiom::ops::detail::kMhcSinkhornRowsPerBlock;
using amiom::ops::detail::MhcTensorMeta;
using amiom::ops::detail::validate_hc_mixes_inputs;
using amiom::ops::detail::validate_hc_post_inputs;
using amiom::ops::detail::validate_hc_pre_inputs;
using amiom::ops::detail::validate_hc_split_sinkhorn_inputs;

MhcTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer,
    std::size_t byte_offset = 0u,
    std::size_t byte_size = 64u,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    return MhcTensorMeta{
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
    TEST_CASE("mHC public constants match DeepSeek-V4.1-Flash contract") {
        CHECK(kHcMult == 4u);
        CHECK(kHcMixDim == 24u);
        CHECK(kHcDefaultNormEps == 1e-20f);
        CHECK(kHcDefaultSinkhornEps == 1e-6f);
        CHECK(kHcDefaultSinkhornIters == 20);
    }

    TEST_CASE("compute_hc_mixes_launch_config gates NT loads strictly to R == 1 and splits decode vs prefill") {
        CHECK(compute_hc_mixes_launch_config(0u, 5120u) == HcMixesLaunchConfig{0u, 0u, 0u, false, false});
        CHECK(compute_hc_mixes_launch_config(4u, 0u) == HcMixesLaunchConfig{0u, 0u, 0u, false, false});

        // Decode (R == 1): 24 CTAs x 1 row, non-temporal fn loads enabled.
        CHECK(
            compute_hc_mixes_launch_config(1u, 5120u) ==
            HcMixesLaunchConfig{static_cast<std::uint32_t>(kHcMixDim), 1u, kMhcBlockSize, false, true});

        // Small batch (1 < R < 16): decode kernel without NT loads.
        CHECK(
            compute_hc_mixes_launch_config(2u, 5120u) ==
            HcMixesLaunchConfig{static_cast<std::uint32_t>(kHcMixDim), 2u, kMhcBlockSize, false, false});
        CHECK(
            compute_hc_mixes_launch_config(kMhcPrefillRowThreshold - 1u, 5120u) ==
            HcMixesLaunchConfig{
                static_cast<std::uint32_t>(kHcMixDim),
                static_cast<std::uint32_t>(kMhcPrefillRowThreshold - 1u),
                kMhcBlockSize,
                false,
                false});

        // Prefill (R >= 16): LDS-staged kernel, NT loads disabled, grid_x capped at kMaxMhcGridDim.
        CHECK(
            compute_hc_mixes_launch_config(kMhcPrefillRowThreshold, 5120u) ==
            HcMixesLaunchConfig{static_cast<std::uint32_t>(kMhcPrefillRowThreshold), 1u, kMhcBlockSize, true, false});
        CHECK(compute_hc_mixes_launch_config(128u, 5120u) == HcMixesLaunchConfig{128u, 1u, kMhcBlockSize, true, false});
        CHECK(
            compute_hc_mixes_launch_config(static_cast<std::size_t>(kMaxMhcGridDim) + 100u, 5120u) ==
            HcMixesLaunchConfig{kMaxMhcGridDim, 1u, kMhcBlockSize, true, false});
        CHECK(
            compute_hc_mixes_launch_config(std::numeric_limits<std::size_t>::max(), 5120u) ==
            HcMixesLaunchConfig{kMaxMhcGridDim, 1u, kMhcBlockSize, true, false});
    }

    TEST_CASE("compute_hc_sinkhorn_launch_config packs 16 rows per 256-thread CTA and caps grid") {
        CHECK(compute_hc_sinkhorn_launch_config(0u) == HcSinkhornLaunchConfig{0u, 0u});
        CHECK(compute_hc_sinkhorn_launch_config(1u) == HcSinkhornLaunchConfig{1u, kMhcBlockSize});
        CHECK(compute_hc_sinkhorn_launch_config(kMhcSinkhornRowsPerBlock) == HcSinkhornLaunchConfig{1u, kMhcBlockSize});
        CHECK(
            compute_hc_sinkhorn_launch_config(kMhcSinkhornRowsPerBlock + 1u) ==
            HcSinkhornLaunchConfig{2u, kMhcBlockSize});
        CHECK(compute_hc_sinkhorn_launch_config(1024u) == HcSinkhornLaunchConfig{64u, kMhcBlockSize});

        const std::size_t max_uncapped = static_cast<std::size_t>(kMaxMhcGridDim) * kMhcSinkhornRowsPerBlock;
        CHECK(compute_hc_sinkhorn_launch_config(max_uncapped) == HcSinkhornLaunchConfig{kMaxMhcGridDim, kMhcBlockSize});
        CHECK(
            compute_hc_sinkhorn_launch_config(max_uncapped + 1u) ==
            HcSinkhornLaunchConfig{kMaxMhcGridDim, kMhcBlockSize});
        CHECK(
            compute_hc_sinkhorn_launch_config(std::numeric_limits<std::size_t>::max()) ==
            HcSinkhornLaunchConfig{kMaxMhcGridDim, kMhcBlockSize});
    }

    TEST_CASE("compute_hc_pre_launch_config and compute_hc_post_launch_config handle vectorized, scalar, and caps") {
        // Empty dimensions.
        CHECK(compute_hc_pre_launch_config(0u, 5120u, true) == HcStreamLaunchConfig{0u, 0u, 0u, false});
        CHECK(compute_hc_pre_launch_config(4u, 0u, true) == HcStreamLaunchConfig{0u, 0u, 0u, false});
        CHECK(compute_hc_post_launch_config(0u, 5120u, true) == HcStreamLaunchConfig{0u, 0u, 0u, false});
        CHECK(compute_hc_post_launch_config(4u, 0u, true) == HcStreamLaunchConfig{0u, 0u, 0u, false});

        // Vectorized D = 5120 -> 5120 / 4 = 1280 vec4 items -> ceil(1280 / 256) = 5 blocks/row.
        CHECK(compute_hc_pre_launch_config(1u, 5120u, true) == HcStreamLaunchConfig{5u, 1u, kMhcBlockSize, true});
        CHECK(compute_hc_post_launch_config(32u, 5120u, true) == HcStreamLaunchConfig{5u, 32u, kMhcBlockSize, true});

        // Non-multiple of 4 forces scalar path even when vectorized=true is requested.
        CHECK(compute_hc_pre_launch_config(3u, 77u, true) == HcStreamLaunchConfig{1u, 3u, kMhcBlockSize, false});
        CHECK(compute_hc_post_launch_config(3u, 513u, true) == HcStreamLaunchConfig{3u, 3u, kMhcBlockSize, false});

        // Explicit scalar path on D = 5120 -> ceil(5120 / 256) = 20 blocks/row.
        CHECK(compute_hc_pre_launch_config(2u, 5120u, false) == HcStreamLaunchConfig{20u, 2u, kMhcBlockSize, false});
        CHECK(compute_hc_post_launch_config(2u, 5120u, false) == HcStreamLaunchConfig{20u, 2u, kMhcBlockSize, false});

        // Large rows and dim cap at kMaxMhcGridDim.
        CHECK(
            compute_hc_pre_launch_config(static_cast<std::size_t>(kMaxMhcGridDim) + 5u, 5120u, true) ==
            HcStreamLaunchConfig{5u, kMaxMhcGridDim, kMhcBlockSize, true});
        CHECK(
            compute_hc_post_launch_config(
                std::numeric_limits<std::size_t>::max(), std::numeric_limits<std::size_t>::max() - 3u, false) ==
            HcStreamLaunchConfig{kMaxMhcGridDim, kMaxMhcGridDim, kMhcBlockSize, false});
    }

    TEST_CASE("validate_hc_mixes_inputs enforces shapes, dtypes, layout, norm_eps, device affinity, and aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf_s = 0;
        const int buf_fn = 1;
        const int buf_out = 2;

        // Valid rank-2 ([4, D]), rank-3 ([R, 4, D]), rank-4 ([B, S, 4, D]), and R == 0 shapes.
        {
            const Shape s2{4, 64};
            const Shape fn{24, 256};
            const Shape out2{24};
            const auto ms = make_meta(s2, DataType::F32, &dev0, &buf_s);
            const auto mfn = make_meta(fn, DataType::F32, &dev0, &buf_fn);
            const auto mout = make_meta(out2, DataType::F32, &dev0, &buf_out);
            CHECK(validate_hc_mixes_inputs(ms, mfn, nullptr, kHcDefaultNormEps, nullptr) == HcMixesDims{1u, 64u});
            CHECK(validate_hc_mixes_inputs(ms, mfn, &mout, 0.0f, &dev0) == HcMixesDims{1u, 64u});
        }
        {
            const Shape s4{2, 3, 4, 5120};
            const Shape fn{24, 20480};
            const Shape out4{2, 3, 24};
            const auto ms = make_meta(s4, DataType::F32, &dev0, &buf_s);
            const auto mfn = make_meta(fn, DataType::F32, &dev0, &buf_fn);
            const auto mout = make_meta(out4, DataType::F32, &dev0, &buf_out);
            CHECK(validate_hc_mixes_inputs(ms, mfn, &mout, 1e-20f, &dev0) == HcMixesDims{6u, 5120u});
        }
        {
            const Shape s0{0, 4, 32};
            const Shape fn{24, 128};
            const Shape out0{0, 24};
            const auto ms = make_meta(s0, DataType::F32, &dev0, &buf_s, 0u, 0u);
            const auto mfn = make_meta(fn, DataType::F32, &dev0, &buf_fn, 0u, 12288u);
            const auto mout = make_meta(out0, DataType::F32, &dev0, &buf_s, 0u, 0u);
            CHECK(validate_hc_mixes_inputs(ms, mfn, &mout, 1e-20f, &dev0) == HcMixesDims{0u, 32u});
        }

        const Shape s_ok{5, 4, 16};
        const Shape fn_ok{24, 64};
        const Shape out_ok{5, 24};
        const auto ms = make_meta(s_ok, DataType::F32, &dev0, &buf_s, 0u, 1280u);
        const auto mfn = make_meta(fn_ok, DataType::F32, &dev0, &buf_fn, 0u, 6144u);
        const auto mout = make_meta(out_ok, DataType::F32, &dev0, &buf_out, 0u, 480u);

        // Uninitialized tensors rejected.
        const auto uninit = make_meta(s_ok, DataType::F32, &dev0, nullptr, 0u, 0u, StorageLayout::RowMajor, false);
        CHECK_THROWS_AS((void)validate_hc_mixes_inputs(uninit, mfn, nullptr, 1e-20f, nullptr), std::invalid_argument);
        CHECK_THROWS_AS((void)validate_hc_mixes_inputs(ms, uninit, nullptr, 1e-20f, nullptr), std::invalid_argument);
        CHECK_THROWS_AS((void)validate_hc_mixes_inputs(ms, mfn, &uninit, 1e-20f, nullptr), std::invalid_argument);

        // Layout must be RowMajor.
        const auto packed_s = make_meta(s_ok, DataType::F32, &dev0, &buf_s, 0u, 1280u, StorageLayout::OpaquePacked);
        const auto packed_fn = make_meta(fn_ok, DataType::F32, &dev0, &buf_fn, 0u, 6144u, StorageLayout::OpaquePacked);
        const auto packed_out =
            make_meta(out_ok, DataType::F32, &dev0, &buf_out, 0u, 480u, StorageLayout::OpaquePacked);
        CHECK_THROWS_AS((void)validate_hc_mixes_inputs(packed_s, mfn, nullptr, 1e-20f, nullptr), std::invalid_argument);
        CHECK_THROWS_AS((void)validate_hc_mixes_inputs(ms, packed_fn, nullptr, 1e-20f, nullptr), std::invalid_argument);
        CHECK_THROWS_AS((void)validate_hc_mixes_inputs(ms, mfn, &packed_out, 1e-20f, nullptr), std::invalid_argument);

        // Dtype must be F32.
        const auto bf16_s = make_meta(s_ok, DataType::BF16, &dev0, &buf_s);
        const auto bf16_fn = make_meta(fn_ok, DataType::BF16, &dev0, &buf_fn);
        const auto bf16_out = make_meta(out_ok, DataType::BF16, &dev0, &buf_out);
        CHECK_THROWS_AS((void)validate_hc_mixes_inputs(bf16_s, mfn, nullptr, 1e-20f, nullptr), std::invalid_argument);
        CHECK_THROWS_AS((void)validate_hc_mixes_inputs(ms, bf16_fn, nullptr, 1e-20f, nullptr), std::invalid_argument);
        CHECK_THROWS_AS((void)validate_hc_mixes_inputs(ms, mfn, &bf16_out, 1e-20f, nullptr), std::invalid_argument);

        // Bad shapes: rank < 2, hc_mult != 4, D == 0, fn wrong shape/rank, out wrong shape.
        const Shape s_rank1{16};
        const Shape s_bad_mult{5, 3, 16};
        const Shape s_d0{5, 4, 0};
        const Shape fn_d0{24, 0};
        const Shape fn_bad_rows{20, 64};
        const Shape fn_bad_k{24, 60};
        const Shape fn_rank3{1, 24, 64};
        const Shape out_bad{5, 16};
        const Shape out_flat{1, 5, 24};
        CHECK_THROWS_AS(
            (void)validate_hc_mixes_inputs(
                make_meta(s_rank1, DataType::F32, &dev0, &buf_s), mfn, nullptr, 1e-20f, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_mixes_inputs(
                make_meta(s_bad_mult, DataType::F32, &dev0, &buf_s), mfn, nullptr, 1e-20f, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_mixes_inputs(
                make_meta(s_d0, DataType::F32, &dev0, &buf_s),
                make_meta(fn_d0, DataType::F32, &dev0, &buf_fn),
                nullptr,
                1e-20f,
                nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_mixes_inputs(
                ms, make_meta(fn_bad_rows, DataType::F32, &dev0, &buf_fn), nullptr, 1e-20f, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_mixes_inputs(
                ms, make_meta(fn_bad_k, DataType::F32, &dev0, &buf_fn), nullptr, 1e-20f, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_mixes_inputs(
                ms, make_meta(fn_rank3, DataType::F32, &dev0, &buf_fn), nullptr, 1e-20f, nullptr),
            std::invalid_argument);
        {
            const auto bad_out = make_meta(out_bad, DataType::F32, &dev0, &buf_out);
            const auto bad_out2 = make_meta(out_flat, DataType::F32, &dev0, &buf_out);
            CHECK_THROWS_AS((void)validate_hc_mixes_inputs(ms, mfn, &bad_out, 1e-20f, nullptr), std::invalid_argument);
            CHECK_THROWS_AS((void)validate_hc_mixes_inputs(ms, mfn, &bad_out2, 1e-20f, nullptr), std::invalid_argument);
        }

        // Invalid norm_eps (negative, NaN, inf).
        CHECK_THROWS_AS((void)validate_hc_mixes_inputs(ms, mfn, nullptr, -1e-6f, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_mixes_inputs(ms, mfn, nullptr, std::numeric_limits<float>::quiet_NaN(), nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_mixes_inputs(ms, mfn, nullptr, std::numeric_limits<float>::infinity(), nullptr),
            std::invalid_argument);

        // Device and stream affinity.
        const auto fn_dev1 = make_meta(fn_ok, DataType::F32, &dev1, &buf_fn);
        const auto out_dev1 = make_meta(out_ok, DataType::F32, &dev1, &buf_out);
        CHECK_THROWS_AS((void)validate_hc_mixes_inputs(ms, fn_dev1, nullptr, 1e-20f, nullptr), std::invalid_argument);
        CHECK_THROWS_AS((void)validate_hc_mixes_inputs(ms, mfn, &out_dev1, 1e-20f, nullptr), std::invalid_argument);
        CHECK_THROWS_AS((void)validate_hc_mixes_inputs(ms, mfn, &mout, 1e-20f, &dev1), std::invalid_argument);

        // Aliasing: out overlapping streams or fn rejected; disjoint views in same buffer allowed.
        const auto alias_s = make_meta(out_ok, DataType::F32, &dev0, &buf_s, 128u, 480u);
        const auto alias_fn = make_meta(out_ok, DataType::F32, &dev0, &buf_fn, 0u, 480u);
        const auto disjoint_s = make_meta(out_ok, DataType::F32, &dev0, &buf_s, 1280u, 480u);
        CHECK_THROWS_AS((void)validate_hc_mixes_inputs(ms, mfn, &alias_s, 1e-20f, nullptr), std::invalid_argument);
        CHECK_THROWS_AS((void)validate_hc_mixes_inputs(ms, mfn, &alias_fn, 1e-20f, nullptr), std::invalid_argument);
        CHECK_NOTHROW((void)validate_hc_mixes_inputs(ms, mfn, &disjoint_s, 1e-20f, nullptr));
    }

    TEST_CASE("validate_hc_split_sinkhorn_inputs enforces shapes, params, dtypes, layout, devices, and aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf_m = 0;
        const int buf_sc = 1;
        const int buf_b = 2;
        const int buf_pre = 3;
        const int buf_post = 4;
        const int buf_comb = 5;

        const Shape mixes_shape{2, 17, 24};
        const Shape scale_shape{3};
        const Shape base_shape{24};
        const Shape pre_shape{2, 17, 4};
        const Shape post_shape{2, 17, 4};
        const Shape comb_shape{2, 17, 4, 4};

        const auto mm = make_meta(mixes_shape, DataType::F32, &dev0, &buf_m, 0u, 3264u);
        const auto msc = make_meta(scale_shape, DataType::F32, &dev0, &buf_sc, 0u, 12u);
        const auto mb = make_meta(base_shape, DataType::F32, &dev0, &buf_b, 0u, 96u);
        const auto mpre = make_meta(pre_shape, DataType::F32, &dev0, &buf_pre, 0u, 544u);
        const auto mpost = make_meta(post_shape, DataType::F32, &dev0, &buf_post, 0u, 544u);
        const auto mcomb = make_meta(comb_shape, DataType::F32, &dev0, &buf_comb, 0u, 2176u);

        CHECK(
            validate_hc_split_sinkhorn_inputs(
                mm, msc, mb, nullptr, nullptr, nullptr, kHcDefaultSinkhornIters, kHcDefaultSinkhornEps, nullptr) ==
            HcSplitDims{34u});
        CHECK(
            validate_hc_split_sinkhorn_inputs(mm, msc, mb, &mpre, &mpost, &mcomb, 1, 0.0f, &dev0) == HcSplitDims{34u});

        // Rank-1 [24] -> R = 1, outputs [4], [4], [4, 4].
        {
            const Shape m1{24};
            const Shape p1{4};
            const Shape c1{4, 4};
            const auto mm1 = make_meta(m1, DataType::F32, &dev0, &buf_m);
            const auto mp1 = make_meta(p1, DataType::F32, &dev0, &buf_pre);
            const auto mq1 = make_meta(p1, DataType::F32, &dev0, &buf_post);
            const auto mc1 = make_meta(c1, DataType::F32, &dev0, &buf_comb);
            CHECK(
                validate_hc_split_sinkhorn_inputs(mm1, msc, mb, &mp1, &mq1, &mc1, 20, 1e-6f, &dev0) == HcSplitDims{1u});
        }

        // Zero rows valid.
        {
            const Shape m0{0, 24};
            const Shape p0{0, 4};
            const Shape c0{0, 4, 4};
            const auto mm0 = make_meta(m0, DataType::F32, &dev0, &buf_m, 0u, 0u);
            const auto mp0 = make_meta(p0, DataType::F32, &dev0, &buf_m, 0u, 0u);
            const auto mq0 = make_meta(p0, DataType::F32, &dev0, &buf_m, 0u, 0u);
            const auto mc0 = make_meta(c0, DataType::F32, &dev0, &buf_m, 0u, 0u);
            CHECK(
                validate_hc_split_sinkhorn_inputs(mm0, msc, mb, &mp0, &mq0, &mc0, 20, 1e-6f, &dev0) == HcSplitDims{0u});
        }

        // Partial output pointers rejected.
        CHECK_THROWS_AS(
            (void)validate_hc_split_sinkhorn_inputs(mm, msc, mb, &mpre, nullptr, nullptr, 20, 1e-6f, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_split_sinkhorn_inputs(mm, msc, mb, &mpre, &mpost, nullptr, 20, 1e-6f, nullptr),
            std::invalid_argument);

        // Parameter bounds: sinkhorn_iters < 1 or bad eps.
        CHECK_THROWS_AS(
            (void)validate_hc_split_sinkhorn_inputs(mm, msc, mb, nullptr, nullptr, nullptr, 0, 1e-6f, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_split_sinkhorn_inputs(mm, msc, mb, nullptr, nullptr, nullptr, -5, 1e-6f, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_split_sinkhorn_inputs(mm, msc, mb, nullptr, nullptr, nullptr, 20, -1e-6f, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_split_sinkhorn_inputs(
                mm, msc, mb, nullptr, nullptr, nullptr, 20, std::numeric_limits<float>::quiet_NaN(), nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_split_sinkhorn_inputs(
                mm, msc, mb, nullptr, nullptr, nullptr, 20, std::numeric_limits<float>::infinity(), nullptr),
            std::invalid_argument);

        // Shape/dtype/layout errors.
        const Shape bad_mixes{2, 17, 20};
        const Shape bad_scale{4};
        const Shape bad_base{16};
        const Shape bad_comb{2, 17, 16};
        const auto m_bad_comb = make_meta(bad_comb, DataType::F32, &dev0, &buf_comb);
        CHECK_THROWS_AS(
            (void)validate_hc_split_sinkhorn_inputs(
                make_meta(bad_mixes, DataType::F32, &dev0, &buf_m),
                msc,
                mb,
                nullptr,
                nullptr,
                nullptr,
                20,
                1e-6f,
                nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_split_sinkhorn_inputs(
                mm,
                make_meta(bad_scale, DataType::F32, &dev0, &buf_sc),
                mb,
                nullptr,
                nullptr,
                nullptr,
                20,
                1e-6f,
                nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_split_sinkhorn_inputs(
                mm,
                msc,
                make_meta(bad_base, DataType::F32, &dev0, &buf_b),
                nullptr,
                nullptr,
                nullptr,
                20,
                1e-6f,
                nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_split_sinkhorn_inputs(mm, msc, mb, &mpre, &mpost, &m_bad_comb, 20, 1e-6f, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_split_sinkhorn_inputs(
                make_meta(mixes_shape, DataType::BF16, &dev0, &buf_m),
                msc,
                mb,
                nullptr,
                nullptr,
                nullptr,
                20,
                1e-6f,
                nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_split_sinkhorn_inputs(
                make_meta(mixes_shape, DataType::F32, &dev0, &buf_m, 0u, 3264u, StorageLayout::OpaquePacked),
                msc,
                mb,
                nullptr,
                nullptr,
                nullptr,
                20,
                1e-6f,
                nullptr),
            std::invalid_argument);

        // Device/stream mismatch.
        CHECK_THROWS_AS(
            (void)validate_hc_split_sinkhorn_inputs(
                mm,
                make_meta(scale_shape, DataType::F32, &dev1, &buf_sc),
                mb,
                nullptr,
                nullptr,
                nullptr,
                20,
                1e-6f,
                nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_split_sinkhorn_inputs(mm, msc, mb, &mpre, &mpost, &mcomb, 20, 1e-6f, &dev1),
            std::invalid_argument);

        // Output aliasing inputs or other outputs rejected.
        const auto pre_alias_m = make_meta(pre_shape, DataType::F32, &dev0, &buf_m, 0u, 544u);
        const auto post_alias_pre = make_meta(post_shape, DataType::F32, &dev0, &buf_pre, 256u, 544u);
        CHECK_THROWS_AS(
            (void)validate_hc_split_sinkhorn_inputs(mm, msc, mb, &pre_alias_m, &mpost, &mcomb, 20, 1e-6f, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_split_sinkhorn_inputs(mm, msc, mb, &mpre, &post_alias_pre, &mcomb, 20, 1e-6f, nullptr),
            std::invalid_argument);
    }

    TEST_CASE("validate_hc_pre_inputs enforces shapes, dtypes, layout, devices, and aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf_s = 0;
        const int buf_p = 1;
        const int buf_o = 2;

        const Shape s_shape{3, 5, 4, 77};
        const Shape p_shape{3, 5, 4};
        const Shape o_shape{3, 5, 77};
        const auto ms = make_meta(s_shape, DataType::F32, &dev0, &buf_s, 0u, 18480u);
        const auto mp = make_meta(p_shape, DataType::F32, &dev0, &buf_p, 0u, 240u);
        const auto mo = make_meta(o_shape, DataType::F32, &dev0, &buf_o, 0u, 4620u);

        CHECK(validate_hc_pre_inputs(ms, mp, nullptr, nullptr) == HcPreDims{15u, 77u});
        CHECK(validate_hc_pre_inputs(ms, mp, &mo, &dev0) == HcPreDims{15u, 77u});

        // D == 0 or R == 0 is valid no-op for hc_pre.
        {
            const Shape s_d0{4, 4, 0};
            const Shape p_d0{4, 4};
            const Shape o_d0{4, 0};
            const auto ms0 = make_meta(s_d0, DataType::F32, &dev0, &buf_s, 0u, 0u);
            const auto mp0 = make_meta(p_d0, DataType::F32, &dev0, &buf_p, 0u, 64u);
            const auto mo0 = make_meta(o_d0, DataType::F32, &dev0, &buf_s, 0u, 0u);
            CHECK(validate_hc_pre_inputs(ms0, mp0, &mo0, &dev0) == HcPreDims{4u, 0u});
        }

        // Leading dims must match structurally (not just flattened product).
        const Shape p_flat{15, 4};
        CHECK_THROWS_AS(
            (void)validate_hc_pre_inputs(ms, make_meta(p_flat, DataType::F32, &dev0, &buf_p), nullptr, nullptr),
            std::invalid_argument);

        // Wrong dtype, hc_mult, device, or output alias rejected.
        const Shape s_bad_mult{3, 5, 2, 77};
        CHECK_THROWS_AS(
            (void)validate_hc_pre_inputs(make_meta(s_bad_mult, DataType::F32, &dev0, &buf_s), mp, nullptr, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_pre_inputs(make_meta(s_shape, DataType::BF16, &dev0, &buf_s), mp, nullptr, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_pre_inputs(ms, make_meta(p_shape, DataType::F32, &dev1, &buf_p), nullptr, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS((void)validate_hc_pre_inputs(ms, mp, &mo, &dev1), std::invalid_argument);

        const auto o_alias_s = make_meta(o_shape, DataType::F32, &dev0, &buf_s, 0u, 4620u);
        CHECK_THROWS_AS((void)validate_hc_pre_inputs(ms, mp, &o_alias_s, nullptr), std::invalid_argument);
    }

    TEST_CASE("validate_hc_post_inputs supports BF16/F32 x, exact in-place residual, and rejects partial overlap") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf_x = 0;
        const int buf_r = 1;
        const int buf_p = 2;
        const int buf_c = 3;
        const int buf_o = 4;

        const Shape x_shape{2, 7, 5120};
        const Shape r_shape{2, 7, 4, 5120};
        const Shape p_shape{2, 7, 4};
        const Shape c_shape{2, 7, 4, 4};

        const auto mx_f32 = make_meta(x_shape, DataType::F32, &dev0, &buf_x, 0u, 286720u);
        const auto mx_bf16 = make_meta(x_shape, DataType::BF16, &dev0, &buf_x, 0u, 143360u);
        const auto mr = make_meta(r_shape, DataType::F32, &dev0, &buf_r, 64u, 1146880u);
        const auto mp = make_meta(p_shape, DataType::F32, &dev0, &buf_p, 0u, 224u);
        const auto mc = make_meta(c_shape, DataType::F32, &dev0, &buf_c, 0u, 896u);
        const auto mo = make_meta(r_shape, DataType::F32, &dev0, &buf_o, 0u, 1146880u);

        CHECK(validate_hc_post_inputs(mx_f32, mr, mp, mc, nullptr, nullptr) == HcPostDims{14u, 5120u});
        CHECK(validate_hc_post_inputs(mx_bf16, mr, mp, mc, &mo, &dev0) == HcPostDims{14u, 5120u});

        // Exact in-place out == residual is allowed.
        CHECK(validate_hc_post_inputs(mx_bf16, mr, mp, mc, &mr, &dev0) == HcPostDims{14u, 5120u});

        // Partial overlap with residual is rejected.
        const auto mo_partial_r = make_meta(r_shape, DataType::F32, &dev0, &buf_r, 128u, 1146880u);
        CHECK_THROWS_AS(
            (void)validate_hc_post_inputs(mx_bf16, mr, mp, mc, &mo_partial_r, nullptr), std::invalid_argument);

        // Overlap with x, post, or comb is rejected.
        const auto mo_alias_x = make_meta(r_shape, DataType::F32, &dev0, &buf_x, 0u, 1146880u);
        const auto mo_alias_p = make_meta(r_shape, DataType::F32, &dev0, &buf_p, 0u, 1146880u);
        const auto mo_alias_c = make_meta(r_shape, DataType::F32, &dev0, &buf_c, 0u, 1146880u);
        CHECK_THROWS_AS((void)validate_hc_post_inputs(mx_f32, mr, mp, mc, &mo_alias_x, nullptr), std::invalid_argument);
        CHECK_THROWS_AS((void)validate_hc_post_inputs(mx_f32, mr, mp, mc, &mo_alias_p, nullptr), std::invalid_argument);
        CHECK_THROWS_AS((void)validate_hc_post_inputs(mx_f32, mr, mp, mc, &mo_alias_c, nullptr), std::invalid_argument);

        // Unsupported x dtype (F16) or non-F32 residual/post/comb/out rejected.
        const auto mx_f16 = make_meta(x_shape, DataType::F16, &dev0, &buf_x);
        const auto mr_bf16 = make_meta(r_shape, DataType::BF16, &dev0, &buf_r);
        const auto mo_bf16 = make_meta(r_shape, DataType::BF16, &dev0, &buf_o);
        CHECK_THROWS_AS((void)validate_hc_post_inputs(mx_f16, mr, mp, mc, nullptr, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_post_inputs(mx_f32, mr_bf16, mp, mc, nullptr, nullptr), std::invalid_argument);
        CHECK_THROWS_AS((void)validate_hc_post_inputs(mx_f32, mr, mp, mc, &mo_bf16, nullptr), std::invalid_argument);

        // Cross-device rejected.
        CHECK_THROWS_AS((void)validate_hc_post_inputs(mx_f32, mr, mp, mc, &mo, &dev1), std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_hc_post_inputs(
                mx_f32, mr, mp, make_meta(c_shape, DataType::F32, &dev1, &buf_c), nullptr, nullptr),
            std::invalid_argument);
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
    return static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16));
}

float det_value(std::size_t idx, std::uint64_t seed) {
    std::uint64_t x = idx * 0x9E3779B97F4A7C15ull + seed * 0xBF58476D1CE4E5B9ull + 0x94D049BB133111EBull;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    const double u = static_cast<double>(x & 0xFFFFFFull) / static_cast<double>(0x1000000ull);
    return static_cast<float>(u * 2.0 - 1.0);
}

double rel_l2(std::span<const float> got, std::span<const double> ref) {
    REQUIRE(got.size() == ref.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            FAIL_CHECK("non-finite value at index " << i << ": " << got[i]);
            return std::numeric_limits<double>::infinity();
        }
        const double diff = static_cast<double>(got[i]) - ref[i];
        num += diff * diff;
        den += ref[i] * ref[i];
    }
    if (den == 0.0) {
        return std::sqrt(num);
    }
    return std::sqrt(num / den);
}

struct RefSplitOutputs {
    std::vector<double> pre;
    std::vector<double> post;
    std::vector<double> comb;
};

RefSplitOutputs ref_hc_split_sinkhorn_fp64(
    std::span<const float> mixes,
    std::span<const float> hc_scale,
    std::span<const float> hc_base,
    std::size_t rows,
    int sinkhorn_iters,
    double eps) {
    if (hc_scale.size() < 3u || hc_base.size() < kHcMixDim) {
        throw std::invalid_argument("ref_hc_split_sinkhorn_fp64: scale/base size too small");
    }
    RefSplitOutputs out;
    out.pre.resize(rows * kHcMult);
    out.post.resize(rows * kHcMult);
    out.comb.resize(rows * 16u);

    const double s0 = static_cast<double>(hc_scale[0]);
    const double s1 = static_cast<double>(hc_scale[1]);
    const double s2 = static_cast<double>(hc_scale[2]);
    auto sigmoid_f64 = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };

    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t j = 0; j < kHcMult; ++j) {
            const double p_in = static_cast<double>(mixes[r * kHcMixDim + j]) * s0 + static_cast<double>(hc_base[j]);
            out.pre[r * kHcMult + j] = sigmoid_f64(p_in) + eps;
            const double q_in = static_cast<double>(mixes[r * kHcMixDim + kHcMult + j]) * s1 +
                                static_cast<double>(hc_base[kHcMult + j]);
            out.post[r * kHcMult + j] = 2.0 * sigmoid_f64(q_in);
        }

        std::array<std::array<double, kHcMult>, kHcMult> c{};
        for (std::size_t i = 0; i < kHcMult; ++i) {
            double row_max = -std::numeric_limits<double>::infinity();
            for (std::size_t j = 0; j < kHcMult; ++j) {
                const std::size_t idx = 2u * kHcMult + i * kHcMult + j;
                c[i][j] = static_cast<double>(mixes[r * kHcMixDim + idx]) * s2 + static_cast<double>(hc_base[idx]);
                row_max = std::max(row_max, c[i][j]);
            }
            double row_sum = 0.0;
            for (std::size_t j = 0; j < kHcMult; ++j) {
                c[i][j] = std::exp(c[i][j] - row_max);
                row_sum += c[i][j];
            }
            for (std::size_t j = 0; j < kHcMult; ++j) {
                c[i][j] = c[i][j] / row_sum + eps;
            }
        }

        auto col_norm = [&]() {
            for (std::size_t j = 0; j < kHcMult; ++j) {
                double sum = 0.0;
                for (std::size_t i = 0; i < kHcMult; ++i) {
                    sum += c[i][j];
                }
                for (std::size_t i = 0; i < kHcMult; ++i) {
                    c[i][j] /= (sum + eps);
                }
            }
        };
        auto row_norm = [&]() {
            for (std::size_t i = 0; i < kHcMult; ++i) {
                double sum = 0.0;
                for (std::size_t j = 0; j < kHcMult; ++j) {
                    sum += c[i][j];
                }
                for (std::size_t j = 0; j < kHcMult; ++j) {
                    c[i][j] /= (sum + eps);
                }
            }
        };

        col_norm();
        for (int it = 1; it < sinkhorn_iters; ++it) {
            row_norm();
            col_norm();
        }
        for (std::size_t i = 0; i < kHcMult; ++i) {
            for (std::size_t j = 0; j < kHcMult; ++j) {
                out.comb[r * 16u + i * kHcMult + j] = c[i][j];
            }
        }
    }
    return out;
}

struct LocalSafetensors {
    struct Entry {
        std::string dtype;
        std::vector<std::size_t> shape;
        std::size_t begin = 0u;
        std::size_t size = 0u;
    };
    std::vector<char> data;
    std::map<std::string, Entry> entries;

    static LocalSafetensors load(const std::filesystem::path& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            throw std::runtime_error("cannot open safetensors file: " + path.string());
        }
        const auto file_size = static_cast<std::size_t>(f.tellg());
        if (file_size < 8u) {
            throw std::runtime_error("safetensors file too small: " + path.string());
        }
        f.seekg(0);
        std::array<unsigned char, 8> len_bytes{};
        f.read(reinterpret_cast<char*>(len_bytes.data()), 8);
        std::uint64_t header_len = 0u;
        for (int i = 7; i >= 0; --i) {
            header_len = (header_len << 8u) | len_bytes[static_cast<std::size_t>(i)];
        }
        if (header_len > file_size - 8u) {
            throw std::runtime_error("safetensors header overflows file: " + path.string());
        }
        std::string header(static_cast<std::size_t>(header_len), '\0');
        f.read(header.data(), static_cast<std::streamsize>(header_len));
        const std::size_t data_size = file_size - 8u - static_cast<std::size_t>(header_len);

        LocalSafetensors out;
        out.data.resize(data_size);
        if (data_size > 0u) {
            f.read(out.data.data(), static_cast<std::streamsize>(data_size));
        }
        const auto json = nlohmann::json::parse(header);
        for (const auto& [name, obj] : json.items()) {
            if (name == "__metadata__") {
                continue;
            }
            Entry e;
            e.dtype = obj.at("dtype").get<std::string>();
            for (const auto& d : obj.at("shape")) {
                e.shape.push_back(d.get<std::size_t>());
            }
            e.begin = obj.at("data_offsets").at(0).get<std::size_t>();
            const std::size_t end = obj.at("data_offsets").at(1).get<std::size_t>();
            if (e.begin > end || end > data_size) {
                throw std::runtime_error("invalid safetensors data_offsets for " + name);
            }
            e.size = end - e.begin;
            out.entries.emplace(name, std::move(e));
        }
        return out;
    }

    [[nodiscard]] Shape shape(const std::string& name) const { return Shape(entries.at(name).shape); }

    [[nodiscard]] std::vector<float> f32(const std::string& name) const {
        const Entry& e = entries.at(name);
        if (e.dtype != "F32" || (e.size % sizeof(float)) != 0u) {
            throw std::runtime_error("tensor " + name + " is not F32");
        }
        std::vector<float> out(e.size / sizeof(float));
        if (e.size > 0u) {
            std::memcpy(out.data(), data.data() + e.begin, e.size);
        }
        return out;
    }
};

std::vector<double> ref_hc_mixes_fp64(
    std::span<const float> streams, std::span<const float> fn, std::size_t rows, std::size_t dim, double norm_eps) {
    const std::size_t flat_k = kHcMult * dim;
    std::vector<double> out(rows * kHcMixDim, 0.0);
    for (std::size_t r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (std::size_t k = 0; k < flat_k; ++k) {
            const double x = static_cast<double>(streams[r * flat_k + k]);
            sq += x * x;
        }
        const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(flat_k) + norm_eps);
        for (std::size_t c = 0; c < kHcMixDim; ++c) {
            double dot = 0.0;
            for (std::size_t k = 0; k < flat_k; ++k) {
                dot += static_cast<double>(streams[r * flat_k + k]) * static_cast<double>(fn[c * flat_k + k]);
            }
            out[r * kHcMixDim + c] = dot * inv_rms;
        }
    }
    return out;
}

std::vector<double> ref_hc_pre_fp64(
    std::span<const float> streams, std::span<const float> pre, std::size_t rows, std::size_t dim) {
    std::vector<double> out(rows * dim, 0.0);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t d = 0; d < dim; ++d) {
            double acc = 0.0;
            for (std::size_t s = 0; s < kHcMult; ++s) {
                acc += static_cast<double>(pre[r * kHcMult + s]) *
                       static_cast<double>(streams[(r * kHcMult + s) * dim + d]);
            }
            out[r * dim + d] = acc;
        }
    }
    return out;
}

std::vector<double> ref_hc_post_fp64(
    std::span<const double> x_f64,
    std::span<const float> residual,
    std::span<const float> post,
    std::span<const float> comb,
    std::size_t rows,
    std::size_t dim) {
    std::vector<double> out(rows * kHcMult * dim, 0.0);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t j = 0; j < kHcMult; ++j) {
            const double pj = static_cast<double>(post[r * kHcMult + j]);
            for (std::size_t d = 0; d < dim; ++d) {
                double acc = pj * x_f64[r * dim + d];
                for (std::size_t i = 0; i < kHcMult; ++i) {
                    const double cij = static_cast<double>(comb[r * 16u + i * kHcMult + j]);
                    acc += cij * static_cast<double>(residual[(r * kHcMult + i) * dim + d]);
                }
                out[(r * kHcMult + j) * dim + d] = acc;
            }
        }
    }
    return out;
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("amiom::ops::hc_pre matches fp64 reference across decode, prefill, shapes, and Tensor::view offsets") {
        amiom::Device dev(0);

        struct CaseCfg {
            Shape streams_shape;
            Shape pre_shape;
            Shape out_shape;
            std::size_t rows;
            std::size_t dim;
        };
        const std::vector<CaseCfg> cases = {
            {Shape{4, 5120}, Shape{4}, Shape{5120}, 1u, 5120u},
            {Shape{1, 4, 5120}, Shape{1, 4}, Shape{1, 5120}, 1u, 5120u},
            {Shape{2, 9, 4, 5120}, Shape{2, 9, 4}, Shape{2, 9, 5120}, 18u, 5120u},
            {Shape{5, 4, 77}, Shape{5, 4}, Shape{5, 77}, 5u, 77u},
            {Shape{0, 4, 32}, Shape{0, 4}, Shape{0, 32}, 0u, 32u},
            {Shape{3, 4, 0}, Shape{3, 4}, Shape{3, 0}, 3u, 0u},
        };

        for (const CaseCfg& c : cases) {
            std::vector<float> h_streams(c.rows * kHcMult * c.dim);
            std::vector<float> h_pre(c.rows * kHcMult);
            for (std::size_t i = 0; i < h_streams.size(); ++i) {
                h_streams[i] = det_value(i, 101u + c.dim);
            }
            for (std::size_t i = 0; i < h_pre.size(); ++i) {
                h_pre[i] = det_value(i, 202u + c.rows);
            }

            const amiom::Tensor d_streams =
                amiom::Tensor::from_vector(std::span<const float>{h_streams}, c.streams_shape, DataType::F32, dev);
            const amiom::Tensor d_pre =
                amiom::Tensor::from_vector(std::span<const float>{h_pre}, c.pre_shape, DataType::F32, dev);

            const amiom::Tensor d_alloc = amiom::ops::hc_pre(d_streams, d_pre);
            CHECK(d_alloc.shape() == c.out_shape);
            CHECK(d_alloc.dtype() == DataType::F32);

            amiom::Tensor d_out = amiom::create_device_tensor(c.out_shape, DataType::F32, dev);
            const std::size_t alloc_before = dev.allocated_bytes();
            amiom::ops::hc_pre(d_streams, d_pre, d_out);
            CHECK(dev.allocated_bytes() == alloc_before);

            const std::vector<double> ref = ref_hc_pre_fp64(h_streams, h_pre, c.rows, c.dim);
            CHECK(rel_l2(d_alloc.to_vector<float>(), ref) <= 1e-5);
            CHECK(rel_l2(d_out.to_vector<float>(), ref) <= 1e-5);
        }

        // Non-zero-offset Tensor::view() with both 16B-aligned and 4B-only aligned offsets, plus sentinel guards.
        for (const std::size_t elem_offset : {std::size_t{4}, std::size_t{1}}) {
            constexpr std::size_t kRows = 3u;
            constexpr std::size_t kDim = 256u;
            constexpr std::size_t kGuard = 16u;
            constexpr float kSentinel = -12345.25f;

            const std::size_t s_elems = kRows * kHcMult * kDim;
            const std::size_t p_elems = kRows * kHcMult;
            const std::size_t o_elems = kRows * kDim;
            const std::size_t s_off = elem_offset;
            const std::size_t p_off = s_off + s_elems + kGuard;
            const std::size_t o_off = p_off + p_elems + kGuard;
            const std::size_t total = o_off + o_elems + kGuard;

            std::vector<float> backing(total, kSentinel);
            for (std::size_t i = 0; i < s_elems; ++i) {
                backing[s_off + i] = det_value(i, 303u + elem_offset);
            }
            for (std::size_t i = 0; i < p_elems; ++i) {
                backing[p_off + i] = det_value(i, 404u + elem_offset);
            }
            for (std::size_t i = 0; i < o_elems; ++i) {
                backing[o_off + i] = 0.0f;
            }

            const amiom::Tensor parent =
                amiom::Tensor::from_vector(std::span<const float>{backing}, Shape{total}, DataType::F32, dev);
            const amiom::Tensor v_s = parent.view(s_off * sizeof(float), Shape{kRows, kHcMult, kDim}, DataType::F32);
            const amiom::Tensor v_p = parent.view(p_off * sizeof(float), Shape{kRows, kHcMult}, DataType::F32);
            amiom::Tensor v_o = parent.view(o_off * sizeof(float), Shape{kRows, kDim}, DataType::F32);

            const std::size_t alloc_before = dev.allocated_bytes();
            amiom::ops::hc_pre(v_s, v_p, v_o);
            CHECK(dev.allocated_bytes() == alloc_before);

            const std::vector<float> got_backing = parent.to_vector<float>();
            const std::vector<double> ref = ref_hc_pre_fp64(
                std::span<const float>{backing.data() + s_off, s_elems},
                std::span<const float>{backing.data() + p_off, p_elems},
                kRows,
                kDim);
            CHECK(rel_l2(std::span<const float>{got_backing.data() + o_off, o_elems}, ref) <= 1e-5);
            for (std::size_t i = 0; i < elem_offset; ++i) {
                CHECK(got_backing[i] == kSentinel);
            }
            for (std::size_t i = 0; i < kGuard; ++i) {
                CHECK(got_backing[s_off + s_elems + i] == kSentinel);
                CHECK(got_backing[p_off + p_elems + i] == kSentinel);
                CHECK(got_backing[o_off + o_elems + i] == kSentinel);
            }
        }
    }

    TEST_CASE("amiom::ops::hc_post matches fp64 reference for BF16/F32 x, asymmetric comb, in-place, and views") {
        amiom::Device dev(0);

        struct CaseCfg {
            Shape x_shape;
            Shape res_shape;
            Shape post_shape;
            Shape comb_shape;
            std::size_t rows;
            std::size_t dim;
        };
        const std::vector<CaseCfg> cases = {
            {Shape{5120}, Shape{4, 5120}, Shape{4}, Shape{4, 4}, 1u, 5120u},
            {Shape{1, 5120}, Shape{1, 4, 5120}, Shape{1, 4}, Shape{1, 4, 4}, 1u, 5120u},
            {Shape{2, 7, 5120}, Shape{2, 7, 4, 5120}, Shape{2, 7, 4}, Shape{2, 7, 4, 4}, 14u, 5120u},
            {Shape{5, 77}, Shape{5, 4, 77}, Shape{5, 4}, Shape{5, 4, 4}, 5u, 77u},
            {Shape{0, 64}, Shape{0, 4, 64}, Shape{0, 4}, Shape{0, 4, 4}, 0u, 64u},
            {Shape{3, 0}, Shape{3, 4, 0}, Shape{3, 4}, Shape{3, 4, 4}, 3u, 0u},
        };

        for (const CaseCfg& c : cases) {
            std::vector<float> h_res(c.rows * kHcMult * c.dim);
            std::vector<float> h_post(c.rows * kHcMult);
            std::vector<float> h_comb(c.rows * 16u);
            for (std::size_t i = 0; i < h_res.size(); ++i) {
                h_res[i] = det_value(i, 501u + c.dim);
            }
            for (std::size_t i = 0; i < h_post.size(); ++i) {
                h_post[i] = 1.0f + det_value(i, 502u + c.rows);
            }
            // Deliberately asymmetric comb[r, i, j] to catch any transposed (j, i) indexing bug.
            for (std::size_t r = 0; r < c.rows; ++r) {
                for (std::size_t i = 0; i < kHcMult; ++i) {
                    for (std::size_t j = 0; j < kHcMult; ++j) {
                        h_comb[r * 16u + i * kHcMult + j] = 0.1f * static_cast<float>(i + 1u) -
                                                            0.37f * static_cast<float>(j + 1u) +
                                                            0.25f * det_value(r * 16u + i * kHcMult + j, 503u);
                    }
                }
            }

            const amiom::Tensor d_res =
                amiom::Tensor::from_vector(std::span<const float>{h_res}, c.res_shape, DataType::F32, dev);
            const amiom::Tensor d_post =
                amiom::Tensor::from_vector(std::span<const float>{h_post}, c.post_shape, DataType::F32, dev);
            const amiom::Tensor d_comb =
                amiom::Tensor::from_vector(std::span<const float>{h_comb}, c.comb_shape, DataType::F32, dev);

            // F32 x (including exact in-place out == residual)
            {
                std::vector<float> h_x(c.rows * c.dim);
                std::vector<double> h_x_f64(c.rows * c.dim);
                for (std::size_t i = 0; i < h_x.size(); ++i) {
                    h_x[i] = det_value(i, 601u + c.dim);
                    h_x_f64[i] = static_cast<double>(h_x[i]);
                }
                const amiom::Tensor d_x =
                    amiom::Tensor::from_vector(std::span<const float>{h_x}, c.x_shape, DataType::F32, dev);
                const amiom::Tensor d_alloc = amiom::ops::hc_post(d_x, d_res, d_post, d_comb);
                CHECK(d_alloc.shape() == c.res_shape);
                CHECK(d_alloc.dtype() == DataType::F32);

                amiom::Tensor d_out = amiom::create_device_tensor(c.res_shape, DataType::F32, dev);
                const std::size_t alloc_before = dev.allocated_bytes();
                amiom::ops::hc_post(d_x, d_res, d_post, d_comb, d_out);
                CHECK(dev.allocated_bytes() == alloc_before);

                amiom::Tensor d_inplace =
                    amiom::Tensor::from_vector(std::span<const float>{h_res}, c.res_shape, DataType::F32, dev);
                const std::size_t inplace_alloc_before = dev.allocated_bytes();
                amiom::ops::hc_post(d_x, d_inplace, d_post, d_comb, d_inplace);
                CHECK(dev.allocated_bytes() == inplace_alloc_before);

                const std::vector<double> ref = ref_hc_post_fp64(h_x_f64, h_res, h_post, h_comb, c.rows, c.dim);
                CHECK(rel_l2(d_alloc.to_vector<float>(), ref) <= 1e-5);
                CHECK(rel_l2(d_out.to_vector<float>(), ref) <= 1e-5);
                CHECK(rel_l2(d_inplace.to_vector<float>(), ref) <= 1e-5);
            }

            // BF16 x (including exact in-place out == residual)
            {
                std::vector<std::uint16_t> h_x_bf16(c.rows * c.dim);
                std::vector<double> h_x_f64(c.rows * c.dim);
                for (std::size_t i = 0; i < h_x_bf16.size(); ++i) {
                    h_x_bf16[i] = float_to_bf16_bits(det_value(i, 701u + c.dim));
                    h_x_f64[i] = bf16_bits_to_double(h_x_bf16[i]);
                }
                const amiom::Tensor d_x = amiom::Tensor::from_vector(
                    std::span<const std::uint16_t>{h_x_bf16}, c.x_shape, DataType::BF16, dev);
                const amiom::Tensor d_alloc = amiom::ops::hc_post(d_x, d_res, d_post, d_comb);

                amiom::Tensor d_inplace =
                    amiom::Tensor::from_vector(std::span<const float>{h_res}, c.res_shape, DataType::F32, dev);
                const std::size_t alloc_before = dev.allocated_bytes();
                amiom::ops::hc_post(d_x, d_inplace, d_post, d_comb, d_inplace);
                CHECK(dev.allocated_bytes() == alloc_before);

                const std::vector<double> ref = ref_hc_post_fp64(h_x_f64, h_res, h_post, h_comb, c.rows, c.dim);
                CHECK(rel_l2(d_alloc.to_vector<float>(), ref) <= 1e-5);
                CHECK(rel_l2(d_inplace.to_vector<float>(), ref) <= 1e-5);
            }
        }

        // Unaligned 2B BF16 view and 4B F32 view with sentinel guards.
        {
            constexpr std::size_t kRows = 2u;
            constexpr std::size_t kDim = 256u;
            constexpr std::size_t kGuard = 16u;
            constexpr float kSentinel = -54321.5f;

            std::vector<std::uint16_t> x_backing(1u + kRows * kDim + kGuard, 0xCAFEu);
            std::vector<double> x_f64(kRows * kDim);
            for (std::size_t i = 0; i < kRows * kDim; ++i) {
                x_backing[1u + i] = float_to_bf16_bits(det_value(i, 801u));
                x_f64[i] = bf16_bits_to_double(x_backing[1u + i]);
            }
            const amiom::Tensor x_parent = amiom::Tensor::from_vector(
                std::span<const std::uint16_t>{x_backing}, Shape{x_backing.size()}, DataType::BF16, dev);
            const amiom::Tensor v_x = x_parent.view(sizeof(std::uint16_t), Shape{kRows, kDim}, DataType::BF16);

            const std::size_t r_elems = kRows * kHcMult * kDim;
            const std::size_t p_elems = kRows * kHcMult;
            const std::size_t c_elems = kRows * 16u;
            const std::size_t r_off = 1u;  // 4B-only aligned
            const std::size_t p_off = r_off + r_elems + kGuard;
            const std::size_t c_off = p_off + p_elems + kGuard;
            const std::size_t o_off = c_off + c_elems + kGuard;
            const std::size_t total = o_off + r_elems + kGuard;

            std::vector<float> backing(total, kSentinel);
            for (std::size_t i = 0; i < r_elems; ++i) {
                backing[r_off + i] = det_value(i, 802u);
            }
            for (std::size_t i = 0; i < p_elems; ++i) {
                backing[p_off + i] = det_value(i, 803u);
            }
            for (std::size_t i = 0; i < c_elems; ++i) {
                backing[c_off + i] = det_value(i, 804u);
            }

            const amiom::Tensor parent =
                amiom::Tensor::from_vector(std::span<const float>{backing}, Shape{total}, DataType::F32, dev);
            const amiom::Tensor v_r = parent.view(r_off * sizeof(float), Shape{kRows, kHcMult, kDim}, DataType::F32);
            const amiom::Tensor v_p = parent.view(p_off * sizeof(float), Shape{kRows, kHcMult}, DataType::F32);
            const amiom::Tensor v_c = parent.view(c_off * sizeof(float), Shape{kRows, kHcMult, kHcMult}, DataType::F32);
            amiom::Tensor v_o = parent.view(o_off * sizeof(float), Shape{kRows, kHcMult, kDim}, DataType::F32);

            amiom::ops::hc_post(v_x, v_r, v_p, v_c, v_o);

            const std::vector<float> got_backing = parent.to_vector<float>();
            const std::vector<double> ref = ref_hc_post_fp64(
                x_f64,
                std::span<const float>{backing.data() + r_off, r_elems},
                std::span<const float>{backing.data() + p_off, p_elems},
                std::span<const float>{backing.data() + c_off, c_elems},
                kRows,
                kDim);
            CHECK(rel_l2(std::span<const float>{got_backing.data() + o_off, r_elems}, ref) <= 1e-5);
            CHECK(got_backing[0] == kSentinel);
            for (std::size_t i = 0; i < kGuard; ++i) {
                CHECK(got_backing[r_off + r_elems + i] == kSentinel);
                CHECK(got_backing[p_off + p_elems + i] == kSentinel);
                CHECK(got_backing[c_off + c_elems + i] == kSentinel);
                CHECK(got_backing[o_off + r_elems + i] == kSentinel);
            }
        }
    }

    TEST_CASE("amiom::ops::hc_split_sinkhorn matches fp64 ref across odd rows, iters, extreme logits, and views") {
        amiom::Device dev(0);

        struct CaseCfg {
            Shape mixes_shape;
            Shape pre_shape;
            Shape comb_shape;
            std::size_t rows;
            int iters;
            float logit_scale;
        };
        const std::vector<CaseCfg> cases = {
            {Shape{24}, Shape{4}, Shape{4, 4}, 1u, 20, 2.0f},
            {Shape{1, 24}, Shape{1, 4}, Shape{1, 4, 4}, 1u, 1, 2.0f},
            {Shape{17, 24}, Shape{17, 4}, Shape{17, 4, 4}, 17u, 20, 2.5f},
            {Shape{3, 11, 24}, Shape{3, 11, 4}, Shape{3, 11, 4, 4}, 33u, 20, 3.0f},
            // Extreme logits verify max-stabilized Pass 0 softmax without expf overflow/NaN.
            {Shape{5, 24}, Shape{5, 4}, Shape{5, 4, 4}, 5u, 20, 1e4f},
            {Shape{0, 24}, Shape{0, 4}, Shape{0, 4, 4}, 0u, 20, 1.0f},
        };

        for (const CaseCfg& c : cases) {
            std::vector<float> h_mixes(c.rows * kHcMixDim);
            std::vector<float> h_scale{0.45f, 0.73f, 0.62f};
            std::vector<float> h_base(kHcMixDim);
            for (std::size_t i = 0; i < kHcMixDim; ++i) {
                h_base[i] = 0.5f * det_value(i, 901u + static_cast<std::uint64_t>(c.iters));
            }
            for (std::size_t r = 0; r < c.rows; ++r) {
                for (std::size_t col = 0; col < kHcMixDim; ++col) {
                    float val = det_value(r * kHcMixDim + col, 902u + c.rows);
                    if (col >= 8u) {
                        // Add row/col asymmetry to verify row-vs-column Sinkhorn orientation.
                        const std::size_t i = (col - 8u) / kHcMult;
                        const std::size_t j = (col - 8u) % kHcMult;
                        val = val * c.logit_scale + 0.4f * static_cast<float>(i) - 0.9f * static_cast<float>(j);
                        if (c.logit_scale > 100.0f && r % 2u == 1u) {
                            val -= c.logit_scale;  // negative extreme logits too
                        }
                    }
                    h_mixes[r * kHcMixDim + col] = val;
                }
            }

            const amiom::Tensor d_mixes =
                amiom::Tensor::from_vector(std::span<const float>{h_mixes}, c.mixes_shape, DataType::F32, dev);
            const amiom::Tensor d_scale =
                amiom::Tensor::from_vector(std::span<const float>{h_scale}, Shape{3}, DataType::F32, dev);
            const amiom::Tensor d_base =
                amiom::Tensor::from_vector(std::span<const float>{h_base}, Shape{kHcMixDim}, DataType::F32, dev);

            const amiom::ops::HcSplitOutputs alloc =
                amiom::ops::hc_split_sinkhorn(d_mixes, d_scale, d_base, c.iters, kHcDefaultSinkhornEps);
            CHECK(alloc.pre.shape() == c.pre_shape);
            CHECK(alloc.post.shape() == c.pre_shape);
            CHECK(alloc.comb.shape() == c.comb_shape);

            amiom::Tensor d_pre = amiom::create_device_tensor(c.pre_shape, DataType::F32, dev);
            amiom::Tensor d_post = amiom::create_device_tensor(c.pre_shape, DataType::F32, dev);
            amiom::Tensor d_comb = amiom::create_device_tensor(c.comb_shape, DataType::F32, dev);
            const std::size_t alloc_before = dev.allocated_bytes();
            amiom::ops::hc_split_sinkhorn(
                d_mixes, d_scale, d_base, d_pre, d_post, d_comb, c.iters, kHcDefaultSinkhornEps);
            CHECK(dev.allocated_bytes() == alloc_before);

            const RefSplitOutputs ref =
                ref_hc_split_sinkhorn_fp64(h_mixes, h_scale, h_base, c.rows, c.iters, kHcDefaultSinkhornEps);
            CHECK(rel_l2(alloc.pre.to_vector<float>(), ref.pre) <= 1e-5);
            CHECK(rel_l2(alloc.post.to_vector<float>(), ref.post) <= 1e-5);
            CHECK(rel_l2(alloc.comb.to_vector<float>(), ref.comb) <= 1e-5);
            CHECK(rel_l2(d_pre.to_vector<float>(), ref.pre) <= 1e-5);
            CHECK(rel_l2(d_post.to_vector<float>(), ref.post) <= 1e-5);
            CHECK(rel_l2(d_comb.to_vector<float>(), ref.comb) <= 1e-5);
        }

        // Non-zero-offset 4B-aligned views with sentinel guards.
        {
            constexpr std::size_t kRows = 19u;
            constexpr std::size_t kGuard = 16u;
            constexpr float kSentinel = -7777.5f;

            const std::size_t m_off = 1u;
            const std::size_t sc_off = m_off + kRows * kHcMixDim + kGuard;
            const std::size_t b_off = sc_off + 3u + kGuard;
            const std::size_t pre_off = b_off + kHcMixDim + kGuard;
            const std::size_t post_off = pre_off + kRows * kHcMult + kGuard;
            const std::size_t comb_off = post_off + kRows * kHcMult + kGuard;
            const std::size_t total = comb_off + kRows * 16u + kGuard;

            std::vector<float> backing(total, kSentinel);
            for (std::size_t i = 0; i < kRows * kHcMixDim; ++i) {
                backing[m_off + i] = det_value(i, 951u);
            }
            backing[sc_off + 0u] = 0.33f;
            backing[sc_off + 1u] = 0.66f;
            backing[sc_off + 2u] = 0.99f;
            for (std::size_t i = 0; i < kHcMixDim; ++i) {
                backing[b_off + i] = det_value(i, 952u);
            }

            const amiom::Tensor parent =
                amiom::Tensor::from_vector(std::span<const float>{backing}, Shape{total}, DataType::F32, dev);
            const amiom::Tensor v_m = parent.view(m_off * sizeof(float), Shape{kRows, kHcMixDim}, DataType::F32);
            const amiom::Tensor v_sc = parent.view(sc_off * sizeof(float), Shape{3}, DataType::F32);
            const amiom::Tensor v_b = parent.view(b_off * sizeof(float), Shape{kHcMixDim}, DataType::F32);
            amiom::Tensor v_pre = parent.view(pre_off * sizeof(float), Shape{kRows, kHcMult}, DataType::F32);
            amiom::Tensor v_post = parent.view(post_off * sizeof(float), Shape{kRows, kHcMult}, DataType::F32);
            amiom::Tensor v_comb = parent.view(comb_off * sizeof(float), Shape{kRows, kHcMult, kHcMult}, DataType::F32);

            amiom::ops::hc_split_sinkhorn(v_m, v_sc, v_b, v_pre, v_post, v_comb);

            const std::vector<float> got = parent.to_vector<float>();
            const RefSplitOutputs ref = ref_hc_split_sinkhorn_fp64(
                std::span<const float>{backing.data() + m_off, kRows * kHcMixDim},
                std::span<const float>{backing.data() + sc_off, 3u},
                std::span<const float>{backing.data() + b_off, kHcMixDim},
                kRows,
                kHcDefaultSinkhornIters,
                kHcDefaultSinkhornEps);
            CHECK(rel_l2(std::span<const float>{got.data() + pre_off, kRows * kHcMult}, ref.pre) <= 1e-5);
            CHECK(rel_l2(std::span<const float>{got.data() + post_off, kRows * kHcMult}, ref.post) <= 1e-5);
            CHECK(rel_l2(std::span<const float>{got.data() + comb_off, kRows * 16u}, ref.comb) <= 1e-5);
            CHECK(got[0] == kSentinel);
            for (std::size_t i = 0; i < kGuard; ++i) {
                CHECK(got[m_off + kRows * kHcMixDim + i] == kSentinel);
                CHECK(got[pre_off + kRows * kHcMult + i] == kSentinel);
                CHECK(got[post_off + kRows * kHcMult + i] == kSentinel);
                CHECK(got[comb_off + kRows * 16u + i] == kSentinel);
            }
        }
    }

    TEST_CASE("amiom::ops::hc_mixes matches fp64 ref across decode NT, small-batch, prefill LDS, D, and views") {
        amiom::Device dev(0);

        struct CaseCfg {
            Shape streams_shape;
            Shape out_shape;
            std::size_t rows;
            std::size_t dim;
        };
        const std::vector<CaseCfg> cases = {
            // Decode R == 1 (NT loads on fn): rank-2 and rank-3, D = 5120 and non-default D = 77.
            {Shape{4, 5120}, Shape{24}, 1u, 5120u},
            {Shape{1, 4, 5120}, Shape{1, 24}, 1u, 5120u},
            {Shape{1, 4, 77}, Shape{1, 24}, 1u, 77u},
            // Small batch (1 < R < 16): cached decode path (no NT loads).
            {Shape{3, 4, 5120}, Shape{3, 24}, 3u, 5120u},
            {Shape{3, 5, 4, 77}, Shape{3, 5, 24}, 15u, 77u},
            // Prefill (R >= 16): LDS-staged path across tile boundaries and non-default D.
            {Shape{16, 4, 77}, Shape{16, 24}, 16u, 77u},
            {Shape{2, 12, 4, 5120}, Shape{2, 12, 24}, 24u, 5120u},
            {Shape{64, 4, 5120}, Shape{64, 24}, 64u, 5120u},
            // Zero rows no-op.
            {Shape{0, 4, 64}, Shape{0, 24}, 0u, 64u},
        };

        for (const CaseCfg& c : cases) {
            const std::size_t flat_k = kHcMult * c.dim;
            std::vector<float> h_streams(c.rows * flat_k);
            std::vector<float> h_fn(kHcMixDim * flat_k);
            for (std::size_t i = 0; i < h_streams.size(); ++i) {
                h_streams[i] = det_value(i, 1001u + c.rows * 17u + c.dim);
            }
            for (std::size_t i = 0; i < h_fn.size(); ++i) {
                h_fn[i] = det_value(i, 1002u + c.dim);
            }

            const amiom::Tensor d_streams =
                amiom::Tensor::from_vector(std::span<const float>{h_streams}, c.streams_shape, DataType::F32, dev);
            const amiom::Tensor d_fn =
                amiom::Tensor::from_vector(std::span<const float>{h_fn}, Shape{kHcMixDim, flat_k}, DataType::F32, dev);

            const amiom::Tensor d_alloc = amiom::ops::hc_mixes(d_streams, d_fn, kHcDefaultNormEps);
            CHECK(d_alloc.shape() == c.out_shape);
            CHECK(d_alloc.dtype() == DataType::F32);

            amiom::Tensor d_out = amiom::create_device_tensor(c.out_shape, DataType::F32, dev);
            const std::size_t alloc_before = dev.allocated_bytes();
            amiom::ops::hc_mixes(d_streams, d_fn, d_out, kHcDefaultNormEps);
            CHECK(dev.allocated_bytes() == alloc_before);

            const std::vector<double> ref = ref_hc_mixes_fp64(h_streams, h_fn, c.rows, c.dim, kHcDefaultNormEps);
            CHECK(rel_l2(d_alloc.to_vector<float>(), ref) <= 1e-5);
            CHECK(rel_l2(d_out.to_vector<float>(), ref) <= 1e-5);
        }

        // Non-zero-offset 16B-aligned and 4B-only aligned Tensor::view() across both decode (R = 1) and prefill (R =
        // 20).
        for (const std::size_t rows : {std::size_t{1}, std::size_t{20}}) {
            for (const std::size_t elem_off : {std::size_t{4}, std::size_t{1}}) {
                constexpr std::size_t kDim = 320u;
                constexpr std::size_t kGuard = 16u;
                constexpr float kSentinel = -3333.25f;
                const std::size_t flat_k = kHcMult * kDim;
                const std::size_t s_elems = rows * flat_k;
                const std::size_t fn_elems = kHcMixDim * flat_k;
                const std::size_t o_elems = rows * kHcMixDim;

                const std::size_t s_off = elem_off;
                const std::size_t fn_off = s_off + s_elems + kGuard;
                const std::size_t o_off = fn_off + fn_elems + kGuard;
                const std::size_t total = o_off + o_elems + kGuard;

                std::vector<float> backing(total, kSentinel);
                for (std::size_t i = 0; i < s_elems; ++i) {
                    backing[s_off + i] = det_value(i, 1101u + rows + elem_off);
                }
                for (std::size_t i = 0; i < fn_elems; ++i) {
                    backing[fn_off + i] = det_value(i, 1102u + rows + elem_off);
                }
                for (std::size_t i = 0; i < o_elems; ++i) {
                    backing[o_off + i] = 0.0f;
                }

                const amiom::Tensor parent =
                    amiom::Tensor::from_vector(std::span<const float>{backing}, Shape{total}, DataType::F32, dev);
                const amiom::Tensor v_s = parent.view(s_off * sizeof(float), Shape{rows, kHcMult, kDim}, DataType::F32);
                const amiom::Tensor v_fn = parent.view(fn_off * sizeof(float), Shape{kHcMixDim, flat_k}, DataType::F32);
                amiom::Tensor v_o = parent.view(o_off * sizeof(float), Shape{rows, kHcMixDim}, DataType::F32);

                amiom::ops::hc_mixes(v_s, v_fn, v_o, kHcDefaultNormEps);

                const std::vector<float> got = parent.to_vector<float>();
                const std::vector<double> ref = ref_hc_mixes_fp64(
                    std::span<const float>{backing.data() + s_off, s_elems},
                    std::span<const float>{backing.data() + fn_off, fn_elems},
                    rows,
                    kDim,
                    kHcDefaultNormEps);
                CHECK(rel_l2(std::span<const float>{got.data() + o_off, o_elems}, ref) <= 1e-5);
                for (std::size_t i = 0; i < elem_off; ++i) {
                    CHECK(got[i] == kSentinel);
                }
                for (std::size_t i = 0; i < kGuard; ++i) {
                    CHECK(got[s_off + s_elems + i] == kSentinel);
                    CHECK(got[fn_off + fn_elems + i] == kSentinel);
                    CHECK(got[o_off + o_elems + i] == kSentinel);
                }
            }
        }
    }

    TEST_CASE("amiom::ops::hc_* pipeline captures and replays in amiom::Graph with zero allocs and poisoned pad rows") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);

        constexpr std::uint32_t kPoisonBits = 0x7FC0DEADu;
        const float kPoisonNan = std::bit_cast<float>(kPoisonBits);
        constexpr std::uint16_t kPoisonBf16 = 0x7FC1u;

        // Run both decode (R = 1, NT path) and prefill (R = 20, LDS path).
        for (const std::size_t active_rows : {std::size_t{1}, std::size_t{20}}) {
            constexpr std::size_t kPadRows = 2u;
            constexpr std::size_t kDim = 256u;
            const std::size_t total_rows = active_rows + 2u * kPadRows;
            const std::size_t flat_k = kHcMult * kDim;

            std::vector<float> h_fn(kHcMixDim * flat_k);
            std::vector<float> h_scale{0.42f, 0.78f, 0.55f};
            std::vector<float> h_base(kHcMixDim);
            for (std::size_t i = 0; i < h_fn.size(); ++i) {
                h_fn[i] = det_value(i, 1201u + active_rows);
            }
            for (std::size_t i = 0; i < kHcMixDim; ++i) {
                h_base[i] = 0.25f * det_value(i, 1202u + active_rows);
            }
            const amiom::Tensor d_fn = amiom::Tensor::from_vector(
                std::span<const float>{h_fn}, Shape{kHcMixDim, flat_k}, DataType::F32, dev, &stream);
            const amiom::Tensor d_scale =
                amiom::Tensor::from_vector(std::span<const float>{h_scale}, Shape{3}, DataType::F32, dev, &stream);
            const amiom::Tensor d_base = amiom::Tensor::from_vector(
                std::span<const float>{h_base}, Shape{kHcMixDim}, DataType::F32, dev, &stream);

            // Backing tensors with kPadRows poisoned NaN rows before and after the active view.
            std::vector<float> init_streams(total_rows * flat_k, kPoisonNan);
            std::vector<float> init_mixes(total_rows * kHcMixDim, kPoisonNan);
            std::vector<float> init_pre(total_rows * kHcMult, kPoisonNan);
            std::vector<float> init_post(total_rows * kHcMult, kPoisonNan);
            std::vector<float> init_comb(total_rows * 16u, kPoisonNan);
            std::vector<float> init_pre_out(total_rows * kDim, kPoisonNan);
            std::vector<std::uint16_t> init_x_bf16(total_rows * kDim, kPoisonBf16);
            std::vector<float> init_post_out(total_rows * flat_k, kPoisonNan);

            amiom::Tensor buf_streams = amiom::Tensor::from_vector(
                std::span<const float>{init_streams}, Shape{total_rows, kHcMult, kDim}, DataType::F32, dev, &stream);
            amiom::Tensor buf_mixes = amiom::Tensor::from_vector(
                std::span<const float>{init_mixes}, Shape{total_rows, kHcMixDim}, DataType::F32, dev, &stream);
            amiom::Tensor buf_pre = amiom::Tensor::from_vector(
                std::span<const float>{init_pre}, Shape{total_rows, kHcMult}, DataType::F32, dev, &stream);
            amiom::Tensor buf_post = amiom::Tensor::from_vector(
                std::span<const float>{init_post}, Shape{total_rows, kHcMult}, DataType::F32, dev, &stream);
            amiom::Tensor buf_comb = amiom::Tensor::from_vector(
                std::span<const float>{init_comb}, Shape{total_rows, kHcMult, kHcMult}, DataType::F32, dev, &stream);
            amiom::Tensor buf_pre_out = amiom::Tensor::from_vector(
                std::span<const float>{init_pre_out}, Shape{total_rows, kDim}, DataType::F32, dev, &stream);
            amiom::Tensor buf_x_bf16 = amiom::Tensor::from_vector(
                std::span<const std::uint16_t>{init_x_bf16}, Shape{total_rows, kDim}, DataType::BF16, dev, &stream);
            amiom::Tensor buf_post_out = amiom::Tensor::from_vector(
                std::span<const float>{init_post_out}, Shape{total_rows, kHcMult, kDim}, DataType::F32, dev, &stream);

            amiom::Tensor v_streams =
                buf_streams.view(kPadRows * flat_k * sizeof(float), Shape{active_rows, kHcMult, kDim}, DataType::F32);
            amiom::Tensor v_mixes =
                buf_mixes.view(kPadRows * kHcMixDim * sizeof(float), Shape{active_rows, kHcMixDim}, DataType::F32);
            amiom::Tensor v_pre =
                buf_pre.view(kPadRows * kHcMult * sizeof(float), Shape{active_rows, kHcMult}, DataType::F32);
            amiom::Tensor v_post =
                buf_post.view(kPadRows * kHcMult * sizeof(float), Shape{active_rows, kHcMult}, DataType::F32);
            amiom::Tensor v_comb =
                buf_comb.view(kPadRows * 16u * sizeof(float), Shape{active_rows, kHcMult, kHcMult}, DataType::F32);
            amiom::Tensor v_pre_out =
                buf_pre_out.view(kPadRows * kDim * sizeof(float), Shape{active_rows, kDim}, DataType::F32);
            amiom::Tensor v_x_bf16 =
                buf_x_bf16.view(kPadRows * kDim * sizeof(std::uint16_t), Shape{active_rows, kDim}, DataType::BF16);
            amiom::Tensor v_post_out =
                buf_post_out.view(kPadRows * flat_k * sizeof(float), Shape{active_rows, kHcMult, kDim}, DataType::F32);
            stream.synchronize();

            const std::size_t alloc_baseline = dev.allocated_bytes();

            amiom::Graph graph(dev);
            graph.begin_capture(stream);
            amiom::ops::hc_mixes(v_streams, d_fn, v_mixes, kHcDefaultNormEps, &stream);
            amiom::ops::hc_split_sinkhorn(
                v_mixes,
                d_scale,
                d_base,
                v_pre,
                v_post,
                v_comb,
                kHcDefaultSinkhornIters,
                kHcDefaultSinkhornEps,
                &stream);
            amiom::ops::hc_pre(v_streams, v_pre, v_pre_out, &stream);
            amiom::ops::hc_post(v_x_bf16, v_streams, v_post, v_comb, v_post_out, &stream);
            graph.end_capture(stream);
            CHECK(graph.is_captured());
            CHECK(dev.allocated_bytes() == alloc_baseline);

            auto check_pad_rows_untouched = [&](const std::vector<float>& full, std::size_t row_elems) {
                for (std::size_t i = 0; i < kPadRows * row_elems; ++i) {
                    CHECK(std::bit_cast<std::uint32_t>(full[i]) == kPoisonBits);
                }
                const std::size_t tail_start = (kPadRows + active_rows) * row_elems;
                for (std::size_t i = tail_start; i < total_rows * row_elems; ++i) {
                    CHECK(std::bit_cast<std::uint32_t>(full[i]) == kPoisonBits);
                }
            };

            for (int round = 1; round <= 3; ++round) {
                std::vector<float> h_streams(active_rows * flat_k);
                std::vector<std::uint16_t> h_x_bf16(active_rows * kDim);
                std::vector<double> h_x_f64(active_rows * kDim);
                for (std::size_t i = 0; i < h_streams.size(); ++i) {
                    h_streams[i] = det_value(i, 1300u + active_rows * 13u + static_cast<std::uint64_t>(round));
                }
                for (std::size_t i = 0; i < h_x_bf16.size(); ++i) {
                    h_x_bf16[i] =
                        float_to_bf16_bits(det_value(i, 1400u + active_rows * 13u + static_cast<std::uint64_t>(round)));
                    h_x_f64[i] = bf16_bits_to_double(h_x_bf16[i]);
                }

                amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{h_streams}), v_streams);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{h_x_bf16}), v_x_bf16);

                graph.replay(stream);
                stream.synchronize();
                CHECK(dev.allocated_bytes() == alloc_baseline);

                // Compute chained fp64 reference.
                const std::vector<double> ref_mix_d =
                    ref_hc_mixes_fp64(h_streams, h_fn, active_rows, kDim, kHcDefaultNormEps);
                std::vector<float> ref_mix_f(ref_mix_d.size());
                for (std::size_t i = 0; i < ref_mix_d.size(); ++i) {
                    ref_mix_f[i] = static_cast<float>(ref_mix_d[i]);
                }
                const RefSplitOutputs ref_split = ref_hc_split_sinkhorn_fp64(
                    ref_mix_f, h_scale, h_base, active_rows, kHcDefaultSinkhornIters, kHcDefaultSinkhornEps);
                std::vector<float> ref_pre_f(ref_split.pre.size());
                std::vector<float> ref_post_f(ref_split.post.size());
                std::vector<float> ref_comb_f(ref_split.comb.size());
                for (std::size_t i = 0; i < ref_split.pre.size(); ++i) {
                    ref_pre_f[i] = static_cast<float>(ref_split.pre[i]);
                    ref_post_f[i] = static_cast<float>(ref_split.post[i]);
                }
                for (std::size_t i = 0; i < ref_split.comb.size(); ++i) {
                    ref_comb_f[i] = static_cast<float>(ref_split.comb[i]);
                }
                const std::vector<double> ref_pre_out = ref_hc_pre_fp64(h_streams, ref_pre_f, active_rows, kDim);
                const std::vector<double> ref_post_out =
                    ref_hc_post_fp64(h_x_f64, h_streams, ref_post_f, ref_comb_f, active_rows, kDim);

                CHECK(rel_l2(v_mixes.to_vector<float>(&stream), ref_mix_d) <= 1e-5);
                CHECK(rel_l2(v_pre.to_vector<float>(&stream), ref_split.pre) <= 1e-5);
                CHECK(rel_l2(v_post.to_vector<float>(&stream), ref_split.post) <= 1e-5);
                CHECK(rel_l2(v_comb.to_vector<float>(&stream), ref_split.comb) <= 1e-5);
                CHECK(rel_l2(v_pre_out.to_vector<float>(&stream), ref_pre_out) <= 1e-5);
                CHECK(rel_l2(v_post_out.to_vector<float>(&stream), ref_post_out) <= 1e-5);

                check_pad_rows_untouched(buf_mixes.to_vector<float>(&stream), kHcMixDim);
                check_pad_rows_untouched(buf_pre.to_vector<float>(&stream), kHcMult);
                check_pad_rows_untouched(buf_post.to_vector<float>(&stream), kHcMult);
                check_pad_rows_untouched(buf_comb.to_vector<float>(&stream), 16u);
                check_pad_rows_untouched(buf_pre_out.to_vector<float>(&stream), kDim);
                check_pad_rows_untouched(buf_post_out.to_vector<float>(&stream), flat_k);
            }
        }
    }

    TEST_CASE("amiom::ops::hc_* rejects invalid device tensors with std::invalid_argument") {
        amiom::Device dev(0);

        const amiom::Tensor streams = amiom::create_device_tensor(Shape{2, 4, 32}, DataType::F32, dev);
        const amiom::Tensor fn = amiom::create_device_tensor(Shape{24, 128}, DataType::F32, dev);
        const amiom::Tensor fn_bad = amiom::create_device_tensor(Shape{24, 64}, DataType::F32, dev);
        const amiom::Tensor mixes = amiom::create_device_tensor(Shape{2, 24}, DataType::F32, dev);
        const amiom::Tensor scale = amiom::create_device_tensor(Shape{3}, DataType::F32, dev);
        const amiom::Tensor base = amiom::create_device_tensor(Shape{24}, DataType::F32, dev);
        const amiom::Tensor pre = amiom::create_device_tensor(Shape{2, 4}, DataType::F32, dev);
        const amiom::Tensor comb = amiom::create_device_tensor(Shape{2, 4, 4}, DataType::F32, dev);
        const amiom::Tensor x_f16 = amiom::create_device_tensor(Shape{2, 32}, DataType::F16, dev);
        amiom::Tensor empty;

        CHECK_THROWS_AS((void)amiom::ops::hc_mixes(streams, fn_bad), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::hc_mixes(streams, fn, -1.0f), std::invalid_argument);
        CHECK_THROWS_AS(amiom::ops::hc_mixes(streams, fn, empty), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::hc_split_sinkhorn(mixes, scale, base, 0), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::hc_pre(empty, pre), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::ops::hc_post(x_f16, streams, pre, comb), std::invalid_argument);
    }

}  // TEST_SUITE("device")

TEST_SUITE("device_golden") {
    TEST_CASE("amiom::ops::hc_split_sinkhorn matches golden rows1024.safetensors within rel L2 <= 1e-5") {
        const char* data_dir = std::getenv("AMIOM_DATA_DIR");
        REQUIRE(data_dir != nullptr);
        const std::filesystem::path path =
            std::filesystem::path(data_dir) / "refdata/kernels/sinkhorn/rows1024.safetensors";
        const LocalSafetensors st = LocalSafetensors::load(path);

        const std::vector<float> h_mixes = st.f32("mixes");
        const std::vector<float> h_scale = st.f32("hc_scale");
        const std::vector<float> h_base = st.f32("hc_base");
        const std::vector<float> gold_pre_f32 = st.f32("pre");
        const std::vector<float> gold_post_f32 = st.f32("post");
        const std::vector<float> gold_comb_f32 = st.f32("comb");

        REQUIRE(st.shape("mixes") == Shape{1, 1024, 24});
        REQUIRE(st.shape("pre") == Shape{1, 1024, 4});
        REQUIRE(st.shape("post") == Shape{1, 1024, 4});
        REQUIRE(st.shape("comb") == Shape{1, 1024, 4, 4});

        amiom::Device dev(0);
        const amiom::Tensor d_mixes =
            amiom::Tensor::from_vector(std::span<const float>{h_mixes}, st.shape("mixes"), DataType::F32, dev);
        const amiom::Tensor d_scale =
            amiom::Tensor::from_vector(std::span<const float>{h_scale}, st.shape("hc_scale"), DataType::F32, dev);
        const amiom::Tensor d_base =
            amiom::Tensor::from_vector(std::span<const float>{h_base}, st.shape("hc_base"), DataType::F32, dev);

        const amiom::ops::HcSplitOutputs out =
            amiom::ops::hc_split_sinkhorn(d_mixes, d_scale, d_base, kHcDefaultSinkhornIters, kHcDefaultSinkhornEps);

        auto to_f64 = [](const std::vector<float>& v) {
            std::vector<double> d(v.size());
            for (std::size_t i = 0; i < v.size(); ++i) {
                d[i] = static_cast<double>(v[i]);
            }
            return d;
        };

        CHECK(rel_l2(out.pre.to_vector<float>(), to_f64(gold_pre_f32)) <= 1e-5);
        CHECK(rel_l2(out.post.to_vector<float>(), to_f64(gold_post_f32)) <= 1e-5);
        CHECK(rel_l2(out.comb.to_vector<float>(), to_f64(gold_comb_f32)) <= 1e-5);
    }

}  // TEST_SUITE("device_golden")
