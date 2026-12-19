// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/graph.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/compressor_pool.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/compressor_pool/compressor_pool_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::kCompressorSkip;
using amiom::ops::detail::CompressorPoolDims;
using amiom::ops::detail::CompressorPoolLaunchConfig;
using amiom::ops::detail::CompressorPoolTensorMeta;
using amiom::ops::detail::compute_compressor_pool_launch_config;
using amiom::ops::detail::kCompressorScalarBlockSize;
using amiom::ops::detail::kCompressorVecBlockSize;
using amiom::ops::detail::kMaxCompressorGridDim;
using amiom::ops::detail::validate_compressor_pool_inputs;

CompressorPoolTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer,
    std::size_t byte_offset = 0u,
    std::size_t byte_size = 64u,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    return CompressorPoolTensorMeta{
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
    TEST_CASE("compressor_pool public sentinel constant") { CHECK(kCompressorSkip == -1); }

    TEST_CASE("compute_compressor_pool_launch_config handles vectorized, scalar, empty, and grid caps") {
        // Empty dimensions.
        CHECK(compute_compressor_pool_launch_config(0u, 512u, true) == CompressorPoolLaunchConfig{0u, 0u, 0u, false});
        CHECK(compute_compressor_pool_launch_config(4u, 0u, true) == CompressorPoolLaunchConfig{0u, 0u, 0u, false});

        // Primary D = 512 vectorized: 512 / 4 = 128 items -> 1 block of 128 threads (100% active).
        CHECK(
            compute_compressor_pool_launch_config(1u, 512u, true) ==
            CompressorPoolLaunchConfig{1u, 1u, kCompressorVecBlockSize, true});
        CHECK(
            compute_compressor_pool_launch_config(16u, 512u, true) ==
            CompressorPoolLaunchConfig{1u, 16u, kCompressorVecBlockSize, true});
        CHECK(
            compute_compressor_pool_launch_config(8u, 516u, true) ==
            CompressorPoolLaunchConfig{2u, 8u, kCompressorVecBlockSize, true});
        CHECK(
            compute_compressor_pool_launch_config(4u, 64u, true) ==
            CompressorPoolLaunchConfig{1u, 4u, kCompressorVecBlockSize, true});

        // Non-multiple of 4 forces scalar path with 256-thread blocks even when vectorized=true.
        CHECK(
            compute_compressor_pool_launch_config(3u, 1u, true) ==
            CompressorPoolLaunchConfig{1u, 3u, kCompressorScalarBlockSize, false});
        CHECK(
            compute_compressor_pool_launch_config(3u, 313u, true) ==
            CompressorPoolLaunchConfig{2u, 3u, kCompressorScalarBlockSize, false});

        // Explicit scalar path (e.g., misaligned Tensor::view) on D = 512: ceil(512 / 256) = 2 blocks.
        CHECK(
            compute_compressor_pool_launch_config(5u, 512u, false) ==
            CompressorPoolLaunchConfig{2u, 5u, kCompressorScalarBlockSize, false});

        // Large rows and dim cap at kMaxCompressorGridDim without overflow.
        CHECK(
            compute_compressor_pool_launch_config(static_cast<std::size_t>(kMaxCompressorGridDim) + 17u, 512u, true) ==
            CompressorPoolLaunchConfig{1u, kMaxCompressorGridDim, kCompressorVecBlockSize, true});
        CHECK(
            compute_compressor_pool_launch_config(
                std::numeric_limits<std::size_t>::max(), std::numeric_limits<std::size_t>::max() - 3u, true) ==
            CompressorPoolLaunchConfig{kMaxCompressorGridDim, kMaxCompressorGridDim, kCompressorVecBlockSize, true});
        CHECK(
            compute_compressor_pool_launch_config(
                std::numeric_limits<std::size_t>::max(), std::numeric_limits<std::size_t>::max(), false) ==
            CompressorPoolLaunchConfig{
                kMaxCompressorGridDim, kMaxCompressorGridDim, kCompressorScalarBlockSize, false});
    }

    TEST_CASE("validate_compressor_pool_inputs accepts valid shapes, dtypes, R == 0, and non-overlapping views") {
        const int dev0 = 0;
        const int b_kv = 0;
        const int b_sc = 1;
        const int b_st = 2;
        const int b_pbr = 3;
        const int b_pss = 4;
        const int b_wss = 5;
        const int b_out = 6;

        // Primary [R=8, D=512], state [S=4, 1024], both BF16 and F32 out (allocating & preallocated).
        {
            const Shape kv_s{8, 512};
            const Shape st_s{4, 1024};
            const Shape idx_s{8};
            const auto kv = make_meta(kv_s, DataType::F32, &dev0, &b_kv, 0u, std::size_t{8} * 512u * 4u);
            const auto sc = make_meta(kv_s, DataType::F32, &dev0, &b_sc, 0u, std::size_t{8} * 512u * 4u);
            const auto st = make_meta(st_s, DataType::F32, &dev0, &b_st, 0u, std::size_t{4} * 1024u * 4u);
            const auto pbr = make_meta(idx_s, DataType::I32, &dev0, &b_pbr, 0u, std::size_t{8} * 4u);
            const auto pss = make_meta(idx_s, DataType::I32, &dev0, &b_pss, 0u, std::size_t{8} * 4u);
            const auto wss = make_meta(idx_s, DataType::I32, &dev0, &b_wss, 0u, std::size_t{8} * 4u);
            const auto out_bf16 = make_meta(kv_s, DataType::BF16, &dev0, &b_out, 0u, std::size_t{8} * 512u * 2u);
            const auto out_f32 = make_meta(kv_s, DataType::F32, &dev0, &b_out, 0u, std::size_t{8} * 512u * 4u);

            CHECK(
                validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, nullptr, DataType::BF16, nullptr) ==
                CompressorPoolDims{8u, 512u, 4u});
            CHECK(
                validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, nullptr, DataType::F32, &dev0) ==
                CompressorPoolDims{8u, 512u, 4u});
            CHECK(
                validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, &out_bf16, DataType::BF16, &dev0) ==
                CompressorPoolDims{8u, 512u, 4u});
            CHECK(
                validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, &out_f32, DataType::F32, nullptr) ==
                CompressorPoolDims{8u, 512u, 4u});
        }

        // General non-multiple-of-4 D = 313 and D = 1.
        {
            const Shape kv_s{3, 313};
            const Shape st_s{1, 626};
            const Shape idx_s{3};
            const auto kv = make_meta(kv_s, DataType::F32, &dev0, &b_kv);
            const auto sc = make_meta(kv_s, DataType::F32, &dev0, &b_sc);
            const auto st = make_meta(st_s, DataType::F32, &dev0, &b_st);
            const auto pbr = make_meta(idx_s, DataType::I32, &dev0, &b_pbr);
            const auto pss = make_meta(idx_s, DataType::I32, &dev0, &b_pss);
            const auto wss = make_meta(idx_s, DataType::I32, &dev0, &b_wss);
            CHECK(
                validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, nullptr, DataType::BF16, nullptr) ==
                CompressorPoolDims{3u, 313u, 1u});
        }

        // R == 0 no-op with zero-byte views sharing the same buffer does not trip aliasing.
        {
            const Shape kv_s{0, 512};
            const Shape st_s{2, 1024};
            const Shape idx_s{0};
            const auto kv = make_meta(kv_s, DataType::F32, &dev0, &b_st, 0u, 0u);
            const auto sc = make_meta(kv_s, DataType::F32, &dev0, &b_st, 0u, 0u);
            const auto st = make_meta(st_s, DataType::F32, &dev0, &b_st, 0u, std::size_t{2} * 1024u * 4u);
            const auto pbr = make_meta(idx_s, DataType::I32, &dev0, &b_st, 0u, 0u);
            const auto pss = make_meta(idx_s, DataType::I32, &dev0, &b_st, 0u, 0u);
            const auto wss = make_meta(idx_s, DataType::I32, &dev0, &b_st, 0u, 0u);
            const auto out = make_meta(kv_s, DataType::BF16, &dev0, &b_st, 0u, 0u);
            CHECK(
                validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, &out, DataType::BF16, &dev0) ==
                CompressorPoolDims{0u, 512u, 2u});
        }

        // Adjacent non-overlapping views within a single buffer are accepted.
        {
            const int shared = 99;
            const Shape kv_s{2, 4};
            const Shape st_s{1, 8};
            const Shape idx_s{2};
            const auto kv = make_meta(kv_s, DataType::F32, &dev0, &shared, 0u, 32u);
            const auto sc = make_meta(kv_s, DataType::F32, &dev0, &shared, 32u, 32u);
            const auto st = make_meta(st_s, DataType::F32, &dev0, &shared, 64u, 32u);
            const auto pbr = make_meta(idx_s, DataType::I32, &dev0, &shared, 96u, 8u);
            const auto pss = make_meta(idx_s, DataType::I32, &dev0, &shared, 104u, 8u);
            const auto wss = make_meta(idx_s, DataType::I32, &dev0, &shared, 112u, 8u);
            const auto out = make_meta(kv_s, DataType::F32, &dev0, &shared, 120u, 32u);
            CHECK(
                validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, &out, DataType::F32, &dev0) ==
                CompressorPoolDims{2u, 4u, 1u});
        }
    }

    TEST_CASE("validate_compressor_pool_inputs rejects invalid tensors, shapes, dtypes, devices, and aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int b_kv = 0;
        const int b_sc = 1;
        const int b_st = 2;
        const int b_pbr = 3;
        const int b_pss = 4;
        const int b_wss = 5;
        const int b_out = 6;

        const Shape kv_s{4, 64};
        const Shape st_s{2, 128};
        const Shape idx_s{4};

        const auto kv = make_meta(kv_s, DataType::F32, &dev0, &b_kv, 0u, 1024u);
        const auto sc = make_meta(kv_s, DataType::F32, &dev0, &b_sc, 0u, 1024u);
        const auto st = make_meta(st_s, DataType::F32, &dev0, &b_st, 0u, 1024u);
        const auto pbr = make_meta(idx_s, DataType::I32, &dev0, &b_pbr, 0u, 16u);
        const auto pss = make_meta(idx_s, DataType::I32, &dev0, &b_pss, 0u, 16u);
        const auto wss = make_meta(idx_s, DataType::I32, &dev0, &b_wss, 0u, 16u);
        const auto out = make_meta(kv_s, DataType::BF16, &dev0, &b_out, 0u, 512u);

        // Uninitialized tensors.
        {
            auto bad = kv;
            bad.has_buffer = false;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(bad, sc, st, pbr, pss, wss, &out, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto bad = st;
            bad.shape = nullptr;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, bad, pbr, pss, wss, &out, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto bad = out;
            bad.device = nullptr;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, &bad, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto bad = wss;
            bad.has_buffer = false;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, pbr, pss, bad, nullptr, DataType::BF16, nullptr),
                std::invalid_argument);
        }

        // Non-RowMajor layout.
        {
            auto bad = kv;
            bad.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(bad, sc, st, pbr, pss, wss, &out, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto bad = st;
            bad.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, bad, pbr, pss, wss, &out, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto bad = out;
            bad.layout = StorageLayout::OpaquePacked;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, &bad, DataType::BF16, nullptr),
                std::invalid_argument);
        }

        // Wrong DataTypes.
        {
            auto bad = kv;
            bad.dtype = DataType::BF16;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(bad, sc, st, pbr, pss, wss, nullptr, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto bad = sc;
            bad.dtype = DataType::F16;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, bad, st, pbr, pss, wss, nullptr, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto bad = st;
            bad.dtype = DataType::BF16;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, bad, pbr, pss, wss, nullptr, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto bad = pbr;
            bad.dtype = DataType::U32;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, bad, pss, wss, nullptr, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto bad = pss;
            bad.dtype = DataType::F32;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, pbr, bad, wss, nullptr, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto bad = wss;
            bad.dtype = DataType::I16;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, pbr, pss, bad, nullptr, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, nullptr, DataType::F16, nullptr),
                std::invalid_argument);
            auto bad = out;
            bad.dtype = DataType::F16;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, &bad, DataType::F16, nullptr),
                std::invalid_argument);
        }

        // Shape and state-width validation.
        {
            const Shape bad_rank{4, 1, 64};
            auto bad = kv;
            bad.shape = &bad_rank;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(bad, sc, st, pbr, pss, wss, nullptr, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            const Shape zero_d{4, 0};
            auto bad_kv = kv;
            bad_kv.shape = &zero_d;
            auto bad_sc = sc;
            bad_sc.shape = &zero_d;
            const Shape zero_st{2, 0};
            auto bad_st = st;
            bad_st.shape = &zero_st;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(
                    bad_kv, bad_sc, bad_st, pbr, pss, wss, nullptr, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            const Shape overflow_d{1, (std::numeric_limits<std::size_t>::max() / 2u) + 1u};
            auto bad_kv = kv;
            bad_kv.shape = &overflow_d;
            auto bad_sc = sc;
            bad_sc.shape = &overflow_d;
            const Shape idx1{1};
            auto i1 = pbr;
            i1.shape = &idx1;
            auto i2 = pss;
            i2.shape = &idx1;
            auto i3 = wss;
            i3.shape = &idx1;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(bad_kv, bad_sc, st, i1, i2, i3, nullptr, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            const Shape wrong_sc{4, 32};
            auto bad = sc;
            bad.shape = &wrong_sc;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, bad, st, pbr, pss, wss, nullptr, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            const Shape bad_st_rank{1, 2, 128};
            auto bad = st;
            bad.shape = &bad_st_rank;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, bad, pbr, pss, wss, nullptr, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            const Shape zero_s{0, 128};
            auto bad = st;
            bad.shape = &zero_s;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, bad, pbr, pss, wss, nullptr, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            const Shape wrong_w{2, 64};
            auto bad = st;
            bad.shape = &wrong_w;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, bad, pbr, pss, wss, nullptr, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            const Shape wrong_idx{5};
            auto bad = pbr;
            bad.shape = &wrong_idx;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, bad, pss, wss, nullptr, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            const Shape bad_idx_rank{4, 1};
            auto bad = pss;
            bad.shape = &bad_idx_rank;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, pbr, bad, wss, nullptr, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            const Shape wrong_out{4, 32};
            auto bad = out;
            bad.shape = &wrong_out;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, &bad, DataType::BF16, nullptr),
                std::invalid_argument);
        }

        // Cross-device tensors and streams.
        {
            auto bad = sc;
            bad.device = &dev1;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, bad, st, pbr, pss, wss, nullptr, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto bad = st;
            bad.device = &dev1;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, bad, pbr, pss, wss, nullptr, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto bad = pbr;
            bad.device = &dev1;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, bad, pss, wss, nullptr, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto bad = out;
            bad.device = &dev1;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, &bad, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, &out, DataType::BF16, &dev1),
                std::invalid_argument);
        }

        // Aliasing / byte-range overlap checks for state and out.
        {
            auto overlap_st = st;
            overlap_st.buffer = &b_kv;
            overlap_st.byte_offset = 512u;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, overlap_st, pbr, pss, wss, &out, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto overlap_st = st;
            overlap_st.buffer = &b_sc;
            overlap_st.byte_offset = 0u;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, overlap_st, pbr, pss, wss, &out, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto overlap_st = st;
            overlap_st.buffer = &b_pbr;
            overlap_st.byte_offset = 8u;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, overlap_st, pbr, pss, wss, &out, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto overlap_st = st;
            overlap_st.buffer = &b_pss;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, overlap_st, pbr, pss, wss, &out, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto overlap_st = st;
            overlap_st.buffer = &b_wss;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, overlap_st, pbr, pss, wss, &out, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto overlap_out = out;
            overlap_out.buffer = &b_st;
            overlap_out.byte_offset = 1000u;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, &overlap_out, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto overlap_out = out;
            overlap_out.buffer = &b_kv;
            overlap_out.byte_offset = 100u;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, &overlap_out, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto overlap_out = out;
            overlap_out.buffer = &b_sc;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, &overlap_out, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto overlap_out = out;
            overlap_out.buffer = &b_pbr;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, &overlap_out, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto overlap_out = out;
            overlap_out.buffer = &b_pss;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, &overlap_out, DataType::BF16, nullptr),
                std::invalid_argument);
        }
        {
            auto overlap_out = out;
            overlap_out.buffer = &b_wss;
            CHECK_THROWS_AS(
                (void)validate_compressor_pool_inputs(kv, sc, st, pbr, pss, wss, &overlap_out, DataType::BF16, nullptr),
                std::invalid_argument);
        }
    }
}

namespace {

[[nodiscard]] float bf16_to_f32(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16u);
}

[[nodiscard]] std::uint16_t f32_to_bf16_rne_host(float f) noexcept {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<std::uint16_t>((u >> 16u) | 0x0040u);
    }
    const std::uint32_t rounded = u + 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<std::uint16_t>(rounded >> 16u);
}

[[nodiscard]] std::vector<float> make_pattern_f32(std::size_t n, std::uint32_t seed, float scale = 1.0f) {
    std::vector<float> out(n);
    std::uint32_t x = seed * 747796405u + 2891336453u;
    for (std::size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        const float u = static_cast<float>((x >> 8u) & 0x00FFFFFFu) * (1.0f / static_cast<float>(0x01000000u));
        out[i] = (u * 2.0f - 1.0f) * scale;
    }
    return out;
}

struct RefStepResult {
    std::vector<double> out_f64;
    std::vector<bool> row_pooled;
    std::vector<float> state_after;
};

[[nodiscard]] RefStepResult ref_compressor_pool_f64(
    const std::vector<float>& kv,
    const std::vector<float>& score,
    const std::vector<float>& state_before,
    const std::vector<std::int32_t>& partner_batch_row,
    const std::vector<std::int32_t>& partner_state_slot,
    const std::vector<std::int32_t>& write_state_slot,
    std::size_t rows,
    std::size_t dim,
    std::size_t state_slots) {
    RefStepResult res;
    res.out_f64.assign(rows * dim, 0.0);
    res.row_pooled.assign(rows, false);
    res.state_after = state_before;

    const double min_f32 = -static_cast<double>(std::numeric_limits<float>::max());

    // Phase 1: Partner gather + 2-way softmax pool in fp64 against state_before.
    for (std::size_t r = 0; r < rows; ++r) {
        const std::int32_t p = partner_batch_row[r];
        const std::int32_t s = partner_state_slot[r];
        const float* kv0_ptr = nullptr;
        const float* s0_ptr = nullptr;
        if (p >= 0 && static_cast<std::size_t>(p) < rows) {
            kv0_ptr = kv.data() + static_cast<std::size_t>(p) * dim;
            s0_ptr = score.data() + static_cast<std::size_t>(p) * dim;
        } else if (s >= 0 && static_cast<std::size_t>(s) < state_slots) {
            kv0_ptr = state_before.data() + static_cast<std::size_t>(s) * (2u * dim);
            s0_ptr = kv0_ptr + dim;
        } else {
            continue;
        }
        res.row_pooled[r] = true;
        const float* kv1_ptr = kv.data() + r * dim;
        const float* s1_ptr = score.data() + r * dim;
        double* out_row = res.out_f64.data() + r * dim;
        for (std::size_t c = 0; c < dim; ++c) {
            const double s0 = std::max(static_cast<double>(s0_ptr[c]), min_f32);
            const double s1 = static_cast<double>(s1_ptr[c]);
            const double m = std::max(s0, s1);
            const double e0 = std::exp(s0 - m);
            const double e1 = std::exp(s1 - m);
            const double denom = e0 + e1;
            out_row[c] =
                (e0 / denom) * static_cast<double>(kv0_ptr[c]) + (e1 / denom) * static_cast<double>(kv1_ptr[c]);
        }
    }

    // Phase 2: Read-before-write carry state update.
    for (std::size_t r = 0; r < rows; ++r) {
        const std::int32_t slot = write_state_slot[r];
        if (slot >= 0 && static_cast<std::size_t>(slot) < state_slots) {
            float* dst = res.state_after.data() + static_cast<std::size_t>(slot) * (2u * dim);
            std::copy_n(kv.data() + r * dim, dim, dst);
            std::copy_n(score.data() + r * dim, dim, dst + dim);
        }
    }
    return res;
}

[[nodiscard]] double rel_l2_pooled_rows(
    const std::vector<float>& got,
    const std::vector<double>& ref,
    const std::vector<bool>& row_pooled,
    std::size_t rows,
    std::size_t dim,
    DataType out_dtype) {
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t r = 0; r < rows; ++r) {
        if (!row_pooled[r]) {
            continue;
        }
        for (std::size_t c = 0; c < dim; ++c) {
            const double g = static_cast<double>(got[r * dim + c]);
            const double raw_t = ref[r * dim + c];
            const double t = (out_dtype == DataType::BF16)
                                 ? static_cast<double>(bf16_to_f32(f32_to_bf16_rne_host(static_cast<float>(raw_t))))
                                 : raw_t;
            const double d = g - t;
            err_sq += d * d;
            ref_sq += t * t;
        }
    }
    return std::sqrt(err_sq / std::max(ref_sq, 1e-30));
}

void check_state_bit_exact(const std::vector<float>& got, const std::vector<float>& expected) {
    REQUIRE(got.size() == expected.size());
    std::size_t mismatches = 0u;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(expected[i])) {
            ++mismatches;
        }
    }
    CHECK(mismatches == 0u);
}

[[nodiscard]] std::vector<float> decode_output_to_f32(const amiom::Tensor& out) {
    if (out.dtype() == DataType::F32) {
        return out.to_vector<float>();
    }
    const auto raw = out.to_vector<std::uint16_t>();
    std::vector<float> f32(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        f32[i] = bf16_to_f32(raw[i]);
    }
    return f32;
}

struct PrefillPlan {
    std::vector<std::int32_t> partner_batch_row;
    std::vector<std::int32_t> partner_state_slot;
    std::vector<std::int32_t> write_state_slot;
};

[[nodiscard]] PrefillPlan make_single_session_prefill_plan(
    std::size_t start_pos, std::size_t seqlen, std::int32_t slot) {
    PrefillPlan plan;
    plan.partner_batch_row.assign(seqlen, kCompressorSkip);
    plan.partner_state_slot.assign(seqlen, kCompressorSkip);
    plan.write_state_slot.assign(seqlen, kCompressorSkip);
    for (std::size_t r = 0; r < seqlen; ++r) {
        const std::size_t pos = start_pos + r;
        if ((pos & 1u) == 1u) {
            if (r > 0u) {
                plan.partner_batch_row[r] = static_cast<std::int32_t>(r - 1u);
            } else {
                plan.partner_state_slot[r] = slot;
            }
        }
    }
    // If the last token is at an even position, it carries forward into state[slot].
    if (seqlen > 0u && (((start_pos + seqlen - 1u) & 1u) == 0u)) {
        plan.write_state_slot[seqlen - 1u] = slot;
    }
    return plan;
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("compressor_pool single-session prefill matches fp64 ref across D and parities") {
        amiom::Device dev(0);
        constexpr std::size_t kDims[] = {64u, 313u, 512u};
        constexpr std::size_t kStartPositions[] = {0u, 5u};
        constexpr std::size_t kSeqLens[] = {4u, 5u};
        constexpr DataType kOutDtypes[] = {DataType::F32, DataType::BF16};

        std::uint32_t seed = 101u;
        for (const std::size_t dim : kDims) {
            for (const std::size_t start_pos : kStartPositions) {
                for (const std::size_t seqlen : kSeqLens) {
                    const std::size_t state_slots = 2u;
                    const std::int32_t active_slot = 1;
                    const auto kv_h = make_pattern_f32(seqlen * dim, seed++, 2.0f);
                    const auto sc_h = make_pattern_f32(seqlen * dim, seed++, 3.0f);
                    auto state_h = make_pattern_f32(state_slots * 2u * dim, seed++, 1.5f);
                    const auto plan = make_single_session_prefill_plan(start_pos, seqlen, active_slot);

                    const auto ref = ref_compressor_pool_f64(
                        kv_h,
                        sc_h,
                        state_h,
                        plan.partner_batch_row,
                        plan.partner_state_slot,
                        plan.write_state_slot,
                        seqlen,
                        dim,
                        state_slots);

                    auto kv_d = amiom::Tensor::from_vector<float>(kv_h, Shape{seqlen, dim}, DataType::F32, dev);
                    auto sc_d = amiom::Tensor::from_vector<float>(sc_h, Shape{seqlen, dim}, DataType::F32, dev);
                    auto pbr_d = amiom::Tensor::from_vector<std::int32_t>(
                        plan.partner_batch_row, Shape{seqlen}, DataType::I32, dev);
                    auto pss_d = amiom::Tensor::from_vector<std::int32_t>(
                        plan.partner_state_slot, Shape{seqlen}, DataType::I32, dev);
                    auto wss_d = amiom::Tensor::from_vector<std::int32_t>(
                        plan.write_state_slot, Shape{seqlen}, DataType::I32, dev);

                    for (const DataType out_dtype : kOutDtypes) {
                        const double tol = (out_dtype == DataType::F32) ? 1e-5 : 1e-3;

                        // Allocating overload.
                        {
                            auto state_d = amiom::Tensor::from_vector<float>(
                                state_h, Shape{state_slots, 2u * dim}, DataType::F32, dev);
                            auto out_d =
                                amiom::ops::compressor_pool(kv_d, sc_d, state_d, pbr_d, pss_d, wss_d, out_dtype);
                            CHECK(out_d.shape() == Shape{seqlen, dim});
                            CHECK(out_d.dtype() == out_dtype);

                            const auto got_out = decode_output_to_f32(out_d);
                            CHECK(
                                rel_l2_pooled_rows(got_out, ref.out_f64, ref.row_pooled, seqlen, dim, out_dtype) <=
                                tol);
                            check_state_bit_exact(state_d.to_vector<float>(), ref.state_after);
                        }

                        // Preallocated overload.
                        {
                            auto state_d = amiom::Tensor::from_vector<float>(
                                state_h, Shape{state_slots, 2u * dim}, DataType::F32, dev);
                            auto out_d = amiom::create_device_tensor(Shape{seqlen, dim}, out_dtype, dev);
                            amiom::ops::compressor_pool(kv_d, sc_d, state_d, pbr_d, pss_d, wss_d, out_d);

                            const auto got_out = decode_output_to_f32(out_d);
                            CHECK(
                                rel_l2_pooled_rows(got_out, ref.out_f64, ref.row_pooled, seqlen, dim, out_dtype) <=
                                tol);
                            check_state_bit_exact(state_d.to_vector<float>(), ref.state_after);
                        }
                    }
                }
            }
        }
    }

    TEST_CASE("compressor_pool multi-session decode batches match fp64 ref across D") {
        amiom::Device dev(0);
        constexpr std::size_t kDims[] = {64u, 313u, 512u};
        constexpr DataType kOutDtypes[] = {DataType::F32, DataType::BF16};

        // 8 rows: 4 odd-pos decode sessions pooling with state, 2 even-pos decode sessions writing state, 2 pad rows.
        const std::size_t rows = 8u;
        const std::size_t state_slots = 6u;
        const std::vector<std::int32_t> pbr(rows, kCompressorSkip);
        const std::vector<std::int32_t> pss = {
            0, kCompressorSkip, 2, kCompressorSkip, 4, kCompressorSkip, 5, kCompressorSkip};
        const std::vector<std::int32_t> wss = {
            kCompressorSkip, 1, kCompressorSkip, 3, kCompressorSkip, kCompressorSkip, kCompressorSkip, kCompressorSkip};

        std::uint32_t seed = 500u;
        for (const std::size_t dim : kDims) {
            const auto kv_h = make_pattern_f32(rows * dim, seed++, 2.5f);
            const auto sc_h = make_pattern_f32(rows * dim, seed++, 4.0f);
            const auto state_h = make_pattern_f32(state_slots * 2u * dim, seed++, 2.0f);
            const auto ref = ref_compressor_pool_f64(kv_h, sc_h, state_h, pbr, pss, wss, rows, dim, state_slots);

            auto kv_d = amiom::Tensor::from_vector<float>(kv_h, Shape{rows, dim}, DataType::F32, dev);
            auto sc_d = amiom::Tensor::from_vector<float>(sc_h, Shape{rows, dim}, DataType::F32, dev);
            auto pbr_d = amiom::Tensor::from_vector<std::int32_t>(pbr, Shape{rows}, DataType::I32, dev);
            auto pss_d = amiom::Tensor::from_vector<std::int32_t>(pss, Shape{rows}, DataType::I32, dev);
            auto wss_d = amiom::Tensor::from_vector<std::int32_t>(wss, Shape{rows}, DataType::I32, dev);

            for (const DataType out_dtype : kOutDtypes) {
                const double tol = (out_dtype == DataType::F32) ? 1e-5 : 1e-3;
                auto state_d =
                    amiom::Tensor::from_vector<float>(state_h, Shape{state_slots, 2u * dim}, DataType::F32, dev);
                auto out_d = amiom::ops::compressor_pool(kv_d, sc_d, state_d, pbr_d, pss_d, wss_d, out_dtype);

                const auto got_out = decode_output_to_f32(out_d);
                CHECK(rel_l2_pooled_rows(got_out, ref.out_f64, ref.row_pooled, rows, dim, out_dtype) <= tol);
                check_state_bit_exact(state_d.to_vector<float>(), ref.state_after);
            }
        }
    }

    TEST_CASE("compressor_pool mixed multi-session read-before-write and partner precedence") {
        amiom::Device dev(0);
        constexpr std::size_t kDims[] = {64u, 313u, 512u};
        constexpr DataType kOutDtypes[] = {DataType::F32, DataType::BF16};

        // 7-row mixed batch across 4 sessions:
        // - row 0: session 0 odd pos -> reads OLD state[0]
        // - row 1: session 1 odd pos -> reads OLD state[1]
        // - row 2: session 0 even pos -> writes NEW state[0] (must NOT race with row 0!)
        // - row 3: session 1 even pos -> no state write (partner for row 4)
        // - row 4: session 1 odd pos -> pools with batch row 3 AND sets partner_state_slot=1 to prove batch precedence
        // - row 5: session 1 even pos -> writes NEW state[1] (must NOT race with row 1!)
        // - row 6: session 2 even decode -> writes NEW state[2]; session 3 untouched.
        const std::size_t rows = 7u;
        const std::size_t state_slots = 4u;
        const std::vector<std::int32_t> pbr = {
            kCompressorSkip, kCompressorSkip, kCompressorSkip, kCompressorSkip, 3, kCompressorSkip, kCompressorSkip};
        const std::vector<std::int32_t> pss = {
            0, 1, kCompressorSkip, kCompressorSkip, 1, kCompressorSkip, kCompressorSkip};
        const std::vector<std::int32_t> wss = {
            kCompressorSkip, kCompressorSkip, 0, kCompressorSkip, kCompressorSkip, 1, 2};

        std::uint32_t seed = 900u;
        for (const std::size_t dim : kDims) {
            auto kv_h = make_pattern_f32(rows * dim, seed++, 2.0f);
            auto sc_h = make_pattern_f32(rows * dim, seed++, 2.0f);
            auto state_h = make_pattern_f32(state_slots * 2u * dim, seed++, 2.0f);

            // Make OLD state[0] strongly positive (+10) and row 2's NEW kv strongly negative (-10) with high score
            // so any read-after-write race on state[0] would cause a huge error on row 0.
            for (std::size_t c = 0; c < dim; ++c) {
                state_h[c] = 10.0f;
                state_h[dim + c] = 5.0f;
                kv_h[2u * dim + c] = -10.0f;
                sc_h[2u * dim + c] = 5.0f;
            }

            const auto ref = ref_compressor_pool_f64(kv_h, sc_h, state_h, pbr, pss, wss, rows, dim, state_slots);

            auto kv_d = amiom::Tensor::from_vector<float>(kv_h, Shape{rows, dim}, DataType::F32, dev);
            auto sc_d = amiom::Tensor::from_vector<float>(sc_h, Shape{rows, dim}, DataType::F32, dev);
            auto pbr_d = amiom::Tensor::from_vector<std::int32_t>(pbr, Shape{rows}, DataType::I32, dev);
            auto pss_d = amiom::Tensor::from_vector<std::int32_t>(pss, Shape{rows}, DataType::I32, dev);
            auto wss_d = amiom::Tensor::from_vector<std::int32_t>(wss, Shape{rows}, DataType::I32, dev);

            for (const DataType out_dtype : kOutDtypes) {
                const double tol = (out_dtype == DataType::F32) ? 1e-5 : 1e-3;
                auto state_d =
                    amiom::Tensor::from_vector<float>(state_h, Shape{state_slots, 2u * dim}, DataType::F32, dev);
                auto out_d = amiom::ops::compressor_pool(kv_d, sc_d, state_d, pbr_d, pss_d, wss_d, out_dtype);

                const auto got_out = decode_output_to_f32(out_d);
                CHECK(rel_l2_pooled_rows(got_out, ref.out_f64, ref.row_pooled, rows, dim, out_dtype) <= tol);
                check_state_bit_exact(state_d.to_vector<float>(), ref.state_after);
            }
        }
    }

    TEST_CASE("compressor_pool empty R == 0 no-op preserves state") {
        amiom::Device dev(0);
        const std::size_t dim = 512u;
        const std::size_t state_slots = 2u;
        const auto state_h = make_pattern_f32(state_slots * 2u * dim, 42u, 1.0f);

        auto kv_d = amiom::create_device_tensor(Shape{0, dim}, DataType::F32, dev);
        auto sc_d = amiom::create_device_tensor(Shape{0, dim}, DataType::F32, dev);
        auto state_d = amiom::Tensor::from_vector<float>(state_h, Shape{state_slots, 2u * dim}, DataType::F32, dev);
        auto pbr_d = amiom::create_device_tensor(Shape{0}, DataType::I32, dev);
        auto pss_d = amiom::create_device_tensor(Shape{0}, DataType::I32, dev);
        auto wss_d = amiom::create_device_tensor(Shape{0}, DataType::I32, dev);

        auto out_bf16 = amiom::ops::compressor_pool(kv_d, sc_d, state_d, pbr_d, pss_d, wss_d, DataType::BF16);
        CHECK(out_bf16.shape() == Shape{0, dim});
        CHECK(out_bf16.dtype() == DataType::BF16);

        auto out_f32 = amiom::create_device_tensor(Shape{0, dim}, DataType::F32, dev);
        amiom::ops::compressor_pool(kv_d, sc_d, state_d, pbr_d, pss_d, wss_d, out_f32);
        check_state_bit_exact(state_d.to_vector<float>(), state_h);
    }

    TEST_CASE("compressor_pool reset -inf carry state, +/-100 scores, and untouched skip rows") {
        amiom::Device dev(0);
        constexpr std::size_t kDims[] = {64u, 313u, 512u};
        constexpr DataType kOutDtypes[] = {DataType::F32, DataType::BF16};

        // 5 rows, 3 state slots:
        // - state[0] is reset carry state (0.0f, -inf)
        // - state[1] has sentinel pattern including -0.0f and -inf (untouched)
        // - state[2] is overwritten by row 4 (which carries -0.0f and -inf bit patterns)
        // Rows:
        // - row 0: pools with reset state[0] (scores = -50.0f, -100.0f, 0.0f, -FLT_MAX) -> finite pooled == kv[0]
        // - row 1: even row, partner = skip, state write = skip -> out[1] stays poisoned bit-exact
        // - row 2: pools with batch row 1 using large opposing scores (+100 vs -100, alternating)
        // - row 3: pad row (all skip) -> out[3] stays poisoned bit-exact
        // - row 4: even row with -0.0f / -inf bit patterns, writes state[2], out[4] stays poisoned bit-exact
        const std::size_t rows = 5u;
        const std::size_t state_slots = 3u;
        const std::vector<std::int32_t> pbr = {kCompressorSkip, kCompressorSkip, 1, kCompressorSkip, kCompressorSkip};
        const std::vector<std::int32_t> pss = {0, kCompressorSkip, kCompressorSkip, kCompressorSkip, kCompressorSkip};
        const std::vector<std::int32_t> wss = {kCompressorSkip, kCompressorSkip, kCompressorSkip, kCompressorSkip, 2};

        const float neg_inf = -std::numeric_limits<float>::infinity();
        const float neg_zero = -0.0f;
        const float min_f32 = -std::numeric_limits<float>::max();

        std::uint32_t seed = 1300u;
        for (const std::size_t dim : kDims) {
            auto kv_h = make_pattern_f32(rows * dim, seed++, 3.0f);
            auto sc_h = make_pattern_f32(rows * dim, seed++, 1.0f);
            std::vector<float> state_h(state_slots * 2u * dim, 0.0f);

            // Reset state[0] = (0.0f, -inf).
            for (std::size_t c = 0; c < dim; ++c) {
                state_h[c] = 0.0f;
                state_h[dim + c] = neg_inf;
            }
            // Untouched state[1] sentinel including -0.0f and -inf.
            for (std::size_t c = 0; c < dim; ++c) {
                state_h[2u * dim + c] = (c % 2u == 0u) ? neg_zero : (1.25f + static_cast<float>(c) * 0.01f);
                state_h[3u * dim + c] = (c % 3u == 0u) ? neg_inf : -2.5f;
            }
            // Row 0 scores: mix of 0, -50, -100, and -FLT_MAX (all must stay finite with zero NaNs).
            for (std::size_t c = 0; c < dim; ++c) {
                if (c % 4u == 0u) {
                    sc_h[c] = 0.0f;
                } else if (c % 4u == 1u) {
                    sc_h[c] = -50.0f;
                } else if (c % 4u == 2u) {
                    sc_h[c] = -100.0f;
                } else {
                    sc_h[c] = min_f32;
                }
            }
            // Row 1 vs Row 2 large opposing scores (+/-100) so winner is deterministic.
            for (std::size_t c = 0; c < dim; ++c) {
                const bool r1_wins = (c % 2u == 0u);
                sc_h[1u * dim + c] = r1_wins ? 100.0f : -100.0f;
                sc_h[2u * dim + c] = r1_wins ? -100.0f : 100.0f;
            }
            // Row 4 special IEEE bit patterns copied into state[2].
            for (std::size_t c = 0; c < dim; ++c) {
                kv_h[4u * dim + c] = (c % 2u == 0u) ? neg_zero : kv_h[4u * dim + c];
                sc_h[4u * dim + c] = (c % 2u == 0u) ? neg_inf : sc_h[4u * dim + c];
            }

            const auto ref = ref_compressor_pool_f64(kv_h, sc_h, state_h, pbr, pss, wss, rows, dim, state_slots);

            auto kv_d = amiom::Tensor::from_vector<float>(kv_h, Shape{rows, dim}, DataType::F32, dev);
            auto sc_d = amiom::Tensor::from_vector<float>(sc_h, Shape{rows, dim}, DataType::F32, dev);
            auto pbr_d = amiom::Tensor::from_vector<std::int32_t>(pbr, Shape{rows}, DataType::I32, dev);
            auto pss_d = amiom::Tensor::from_vector<std::int32_t>(pss, Shape{rows}, DataType::I32, dev);
            auto wss_d = amiom::Tensor::from_vector<std::int32_t>(wss, Shape{rows}, DataType::I32, dev);

            for (const DataType out_dtype : kOutDtypes) {
                auto state_d =
                    amiom::Tensor::from_vector<float>(state_h, Shape{state_slots, 2u * dim}, DataType::F32, dev);

                constexpr std::uint32_t kPoisonF32 = 0xDEADBEEFu;
                constexpr std::uint16_t kPoisonBf16 = 0xBEEFu;
                amiom::Tensor out_d;
                if (out_dtype == DataType::F32) {
                    const std::vector<std::uint32_t> poison(rows * dim, kPoisonF32);
                    out_d = amiom::Tensor::from_vector<std::uint32_t>(poison, Shape{rows, dim}, DataType::F32, dev);
                } else {
                    const std::vector<std::uint16_t> poison(rows * dim, kPoisonBf16);
                    out_d = amiom::Tensor::from_vector<std::uint16_t>(poison, Shape{rows, dim}, DataType::BF16, dev);
                }

                amiom::ops::compressor_pool(kv_d, sc_d, state_d, pbr_d, pss_d, wss_d, out_d);
                check_state_bit_exact(state_d.to_vector<float>(), ref.state_after);

                if (out_dtype == DataType::F32) {
                    const auto got_u32 = out_d.to_vector<std::uint32_t>();
                    std::size_t bad_skip = 0u;
                    std::size_t non_finite = 0u;
                    std::size_t bad_reset = 0u;
                    std::size_t bad_extreme = 0u;
                    for (std::size_t r = 0; r < rows; ++r) {
                        for (std::size_t c = 0; c < dim; ++c) {
                            const std::uint32_t bits = got_u32[r * dim + c];
                            if (!ref.row_pooled[r]) {
                                if (bits != kPoisonF32) {
                                    ++bad_skip;
                                }
                                continue;
                            }
                            const float val = std::bit_cast<float>(bits);
                            if (!std::isfinite(val)) {
                                ++non_finite;
                                continue;
                            }
                            if (r == 0u) {
                                // For finite s1 > -FLT_MAX, reset partner (-inf -> -FLT_MAX) has weight 0 -> kv[0].
                                // For s1 == -FLT_MAX, both weights are 0.5 -> 0.5 * kv[0] (still finite, zero NaN).
                                const float expected = (c % 4u == 3u) ? (0.5f * kv_h[c]) : kv_h[c];
                                if (std::fabs(val - expected) > 1e-5f * (1.0f + std::fabs(expected))) {
                                    ++bad_reset;
                                }
                            } else if (r == 2u) {
                                const float winner = (c % 2u == 0u) ? kv_h[1u * dim + c] : kv_h[2u * dim + c];
                                if (std::fabs(val - winner) > 1e-5f * (1.0f + std::fabs(winner))) {
                                    ++bad_extreme;
                                }
                            }
                        }
                    }
                    CHECK(bad_skip == 0u);
                    CHECK(non_finite == 0u);
                    CHECK(bad_reset == 0u);
                    CHECK(bad_extreme == 0u);
                } else {
                    const auto got_u16 = out_d.to_vector<std::uint16_t>();
                    std::size_t bad_skip = 0u;
                    std::size_t non_finite = 0u;
                    std::size_t bad_reset = 0u;
                    std::size_t bad_extreme = 0u;
                    for (std::size_t r = 0; r < rows; ++r) {
                        for (std::size_t c = 0; c < dim; ++c) {
                            const std::uint16_t bits = got_u16[r * dim + c];
                            if (!ref.row_pooled[r]) {
                                if (bits != kPoisonBf16) {
                                    ++bad_skip;
                                }
                                continue;
                            }
                            const float val = bf16_to_f32(bits);
                            if (!std::isfinite(val)) {
                                ++non_finite;
                                continue;
                            }
                            if (r == 0u) {
                                const float expected = (c % 4u == 3u) ? (0.5f * kv_h[c]) : kv_h[c];
                                if (bits != f32_to_bf16_rne_host(expected)) {
                                    ++bad_reset;
                                }
                            } else if (r == 2u) {
                                const float winner = (c % 2u == 0u) ? kv_h[1u * dim + c] : kv_h[2u * dim + c];
                                if (bits != f32_to_bf16_rne_host(winner)) {
                                    ++bad_extreme;
                                }
                            }
                        }
                    }
                    CHECK(bad_skip == 0u);
                    CHECK(non_finite == 0u);
                    CHECK(bad_reset == 0u);
                    CHECK(bad_extreme == 0u);
                }
            }
        }
    }

    TEST_CASE("compressor_pool aligned non-zero-offset Tensor::view preserves sentinel guards") {
        amiom::Device dev(0);
        const std::size_t rows = 4u;
        const std::size_t dim = 512u;
        const std::size_t state_slots = 2u;

        const std::vector<std::int32_t> pbr = {kCompressorSkip, 0, kCompressorSkip, kCompressorSkip};
        const std::vector<std::int32_t> pss = {0, kCompressorSkip, kCompressorSkip, 1};
        const std::vector<std::int32_t> wss = {kCompressorSkip, kCompressorSkip, 0, kCompressorSkip};

        const auto kv_h = make_pattern_f32(rows * dim, 2001u, 2.0f);
        const auto sc_h = make_pattern_f32(rows * dim, 2002u, 2.5f);
        const auto state_h = make_pattern_f32(state_slots * 2u * dim, 2003u, 1.5f);
        const auto ref = ref_compressor_pool_f64(kv_h, sc_h, state_h, pbr, pss, wss, rows, dim, state_slots);

        struct OffsetCase {
            std::size_t f32_offset_bytes;
            std::size_t bf16_out_offset_bytes;
        };
        // Case 0: 16 B aligned (exercises u32x4 fast path).
        // Case 1: 4 B F32 / 2 B BF16 aligned (exercises scalar fallback path on D = 512).
        constexpr OffsetCase kCases[] = {
            {.f32_offset_bytes = 64u, .bf16_out_offset_bytes = 64u},
            {.f32_offset_bytes = 4u, .bf16_out_offset_bytes = 2u},
        };
        constexpr DataType kOutDtypes[] = {DataType::F32, DataType::BF16};

        for (const OffsetCase& oc : kCases) {
            const std::size_t f32_pad_elems = 32u;
            const std::size_t i32_pad_elems = 32u;
            const std::size_t f32_lead_elems = oc.f32_offset_bytes / sizeof(float);

            auto make_padded_f32 = [&](const std::vector<float>& payload, float sentinel) {
                std::vector<float> buf(f32_lead_elems + payload.size() + f32_pad_elems, sentinel);
                std::copy(payload.begin(), payload.end(), buf.begin() + static_cast<std::ptrdiff_t>(f32_lead_elems));
                return buf;
            };
            auto make_padded_i32 = [&](const std::vector<std::int32_t>& payload, std::int32_t sentinel) {
                std::vector<std::int32_t> buf(f32_lead_elems + payload.size() + i32_pad_elems, sentinel);
                std::copy(payload.begin(), payload.end(), buf.begin() + static_cast<std::ptrdiff_t>(f32_lead_elems));
                return buf;
            };

            const float kSentinelF32 = std::bit_cast<float>(0x7B5A3C1Eu);
            const std::uint16_t kSentinelBf16 = 0x5A3Cu;

            auto kv_parent = amiom::Tensor::from_vector<float>(
                make_padded_f32(kv_h, kSentinelF32),
                Shape{f32_lead_elems + kv_h.size() + f32_pad_elems},
                DataType::F32,
                dev);
            auto sc_parent = amiom::Tensor::from_vector<float>(
                make_padded_f32(sc_h, kSentinelF32),
                Shape{f32_lead_elems + sc_h.size() + f32_pad_elems},
                DataType::F32,
                dev);
            auto pbr_parent = amiom::Tensor::from_vector<std::int32_t>(
                make_padded_i32(pbr, 777), Shape{f32_lead_elems + pbr.size() + i32_pad_elems}, DataType::I32, dev);
            auto pss_parent = amiom::Tensor::from_vector<std::int32_t>(
                make_padded_i32(pss, 888), Shape{f32_lead_elems + pss.size() + i32_pad_elems}, DataType::I32, dev);
            auto wss_parent = amiom::Tensor::from_vector<std::int32_t>(
                make_padded_i32(wss, 999), Shape{f32_lead_elems + wss.size() + i32_pad_elems}, DataType::I32, dev);

            auto kv_v = kv_parent.view(oc.f32_offset_bytes, Shape{rows, dim}, DataType::F32);
            auto sc_v = sc_parent.view(oc.f32_offset_bytes, Shape{rows, dim}, DataType::F32);
            auto pbr_v = pbr_parent.view(oc.f32_offset_bytes, Shape{rows}, DataType::I32);
            auto pss_v = pss_parent.view(oc.f32_offset_bytes, Shape{rows}, DataType::I32);
            auto wss_v = wss_parent.view(oc.f32_offset_bytes, Shape{rows}, DataType::I32);

            for (const DataType out_dtype : kOutDtypes) {
                const double tol = (out_dtype == DataType::F32) ? 1e-5 : 1e-3;
                const auto state_padded_init = make_padded_f32(state_h, kSentinelF32);
                auto state_parent = amiom::Tensor::from_vector<float>(
                    state_padded_init, Shape{state_padded_init.size()}, DataType::F32, dev);
                auto state_v = state_parent.view(oc.f32_offset_bytes, Shape{state_slots, 2u * dim}, DataType::F32);

                const std::size_t out_offset =
                    (out_dtype == DataType::BF16) ? oc.bf16_out_offset_bytes : oc.f32_offset_bytes;
                const std::size_t out_elem_bytes = (out_dtype == DataType::BF16) ? 2u : 4u;
                const std::size_t out_lead_elems = out_offset / out_elem_bytes;
                const std::size_t out_tail_elems = 32u;
                const std::size_t out_total_elems = out_lead_elems + rows * dim + out_tail_elems;

                amiom::Tensor out_parent;
                if (out_dtype == DataType::F32) {
                    const std::vector<float> init(out_total_elems, kSentinelF32);
                    out_parent = amiom::Tensor::from_vector<float>(init, Shape{out_total_elems}, DataType::F32, dev);
                } else {
                    const std::vector<std::uint16_t> init(out_total_elems, kSentinelBf16);
                    out_parent =
                        amiom::Tensor::from_vector<std::uint16_t>(init, Shape{out_total_elems}, DataType::BF16, dev);
                }
                auto out_v = out_parent.view(out_offset, Shape{rows, dim}, out_dtype);

                amiom::ops::compressor_pool(kv_v, sc_v, state_v, pbr_v, pss_v, wss_v, out_v);

                const auto got_out = decode_output_to_f32(out_v);
                CHECK(rel_l2_pooled_rows(got_out, ref.out_f64, ref.row_pooled, rows, dim, out_dtype) <= tol);
                check_state_bit_exact(state_v.to_vector<float>(), ref.state_after);

                // Verify surrounding sentinels in state_parent are bit-exact untouched.
                const auto state_parent_after = state_parent.to_vector<float>();
                std::size_t bad_state_guard = 0u;
                const std::uint32_t sentinel_f32_bits = std::bit_cast<std::uint32_t>(kSentinelF32);
                for (std::size_t i = 0; i < f32_lead_elems; ++i) {
                    if (std::bit_cast<std::uint32_t>(state_parent_after[i]) != sentinel_f32_bits) {
                        ++bad_state_guard;
                    }
                }
                for (std::size_t i = f32_lead_elems + state_h.size(); i < state_parent_after.size(); ++i) {
                    if (std::bit_cast<std::uint32_t>(state_parent_after[i]) != sentinel_f32_bits) {
                        ++bad_state_guard;
                    }
                }
                CHECK(bad_state_guard == 0u);

                // Verify surrounding sentinels and skipped row 2 in out_parent are bit-exact untouched.
                std::size_t bad_out_guard = 0u;
                if (out_dtype == DataType::F32) {
                    const auto out_parent_after = out_parent.to_vector<std::uint32_t>();
                    for (std::size_t i = 0; i < out_lead_elems; ++i) {
                        if (out_parent_after[i] != sentinel_f32_bits) {
                            ++bad_out_guard;
                        }
                    }
                    for (std::size_t c = 0; c < dim; ++c) {
                        if (out_parent_after[out_lead_elems + 2u * dim + c] != sentinel_f32_bits) {
                            ++bad_out_guard;
                        }
                    }
                    for (std::size_t i = out_lead_elems + rows * dim; i < out_parent_after.size(); ++i) {
                        if (out_parent_after[i] != sentinel_f32_bits) {
                            ++bad_out_guard;
                        }
                    }
                } else {
                    const auto out_parent_after = out_parent.to_vector<std::uint16_t>();
                    for (std::size_t i = 0; i < out_lead_elems; ++i) {
                        if (out_parent_after[i] != kSentinelBf16) {
                            ++bad_out_guard;
                        }
                    }
                    for (std::size_t c = 0; c < dim; ++c) {
                        if (out_parent_after[out_lead_elems + 2u * dim + c] != kSentinelBf16) {
                            ++bad_out_guard;
                        }
                    }
                    for (std::size_t i = out_lead_elems + rows * dim; i < out_parent_after.size(); ++i) {
                        if (out_parent_after[i] != kSentinelBf16) {
                            ++bad_out_guard;
                        }
                    }
                }
                CHECK(bad_out_guard == 0u);
            }
        }
    }

    TEST_CASE("compressor_pool zero-alloc Graph capture and multi-step replay advances state") {
        amiom::Device dev(0);
        amiom::Stream& stream = dev.compute_stream();

        const std::size_t rows = 4u;
        const std::size_t dim = 512u;
        const std::size_t state_slots = 2u;
        constexpr DataType kOutDtypes[] = {DataType::F32, DataType::BF16};

        struct ReplayStep {
            std::vector<std::int32_t> pbr;
            std::vector<std::int32_t> pss;
            std::vector<std::int32_t> wss;
            std::uint32_t seed;
        };
        // Row 3 is always a poisoned pad row across all 4 replays.
        // Step 0: prefill 3 tokens (start_pos = 0): row 1 pools w/ row 0; row 2 writes state[0].
        // Step 1: decode 1 token (pos = 3, odd): row 0 pools w/ state[0] from Step 0.
        // Step 2: decode 1 token (pos = 4, even): row 0 writes new state[0] (out[0] untouched).
        // Step 3: decode 1 token (pos = 5, odd): row 0 pools w/ state[0] from Step 2.
        const std::vector<ReplayStep> steps = {
            {.pbr = {kCompressorSkip, 0, kCompressorSkip, kCompressorSkip},
             .pss = {kCompressorSkip, kCompressorSkip, kCompressorSkip, kCompressorSkip},
             .wss = {kCompressorSkip, kCompressorSkip, 0, kCompressorSkip},
             .seed = 3100u},
            {.pbr = {kCompressorSkip, kCompressorSkip, kCompressorSkip, kCompressorSkip},
             .pss = {0, kCompressorSkip, kCompressorSkip, kCompressorSkip},
             .wss = {kCompressorSkip, kCompressorSkip, kCompressorSkip, kCompressorSkip},
             .seed = 3200u},
            {.pbr = {kCompressorSkip, kCompressorSkip, kCompressorSkip, kCompressorSkip},
             .pss = {kCompressorSkip, kCompressorSkip, kCompressorSkip, kCompressorSkip},
             .wss = {0, kCompressorSkip, kCompressorSkip, kCompressorSkip},
             .seed = 3300u},
            {.pbr = {kCompressorSkip, kCompressorSkip, kCompressorSkip, kCompressorSkip},
             .pss = {0, kCompressorSkip, kCompressorSkip, kCompressorSkip},
             .wss = {kCompressorSkip, kCompressorSkip, kCompressorSkip, kCompressorSkip},
             .seed = 3400u},
        };

        for (const DataType out_dtype : kOutDtypes) {
            const double tol = (out_dtype == DataType::F32) ? 1e-5 : 1e-3;
            auto state_ref = make_pattern_f32(state_slots * 2u * dim, 3000u, 1.0f);
            // Reset slot 0 to (0.0f, -inf) initially; keep slot 1 as untouched sentinel.
            for (std::size_t c = 0; c < dim; ++c) {
                state_ref[c] = 0.0f;
                state_ref[dim + c] = -std::numeric_limits<float>::infinity();
            }

            auto kv_d = amiom::create_device_tensor(Shape{rows, dim}, DataType::F32, dev);
            auto sc_d = amiom::create_device_tensor(Shape{rows, dim}, DataType::F32, dev);
            auto state_d =
                amiom::Tensor::from_vector<float>(state_ref, Shape{state_slots, 2u * dim}, DataType::F32, dev);
            auto pbr_d = amiom::create_device_tensor(Shape{rows}, DataType::I32, dev);
            auto pss_d = amiom::create_device_tensor(Shape{rows}, DataType::I32, dev);
            auto wss_d = amiom::create_device_tensor(Shape{rows}, DataType::I32, dev);

            constexpr std::uint32_t kPoisonF32 = 0xCAFEBABEu;
            constexpr std::uint16_t kPoisonBf16 = 0xCAFEu;
            amiom::Tensor out_d;
            if (out_dtype == DataType::F32) {
                const std::vector<std::uint32_t> poison(rows * dim, kPoisonF32);
                out_d = amiom::Tensor::from_vector<std::uint32_t>(poison, Shape{rows, dim}, DataType::F32, dev);
            } else {
                const std::vector<std::uint16_t> poison(rows * dim, kPoisonBf16);
                out_d = amiom::Tensor::from_vector<std::uint16_t>(poison, Shape{rows, dim}, DataType::BF16, dev);
            }

            const std::size_t alloc_before = dev.allocated_bytes();
            amiom::Graph graph(dev);
            graph.begin_capture(stream);
            amiom::ops::compressor_pool(kv_d, sc_d, state_d, pbr_d, pss_d, wss_d, out_d, &stream);
            graph.end_capture(stream);
            CHECK(graph.is_captured());
            CHECK(dev.allocated_bytes() == alloc_before);

            for (std::size_t step_idx = 0; step_idx < steps.size(); ++step_idx) {
                const ReplayStep& st = steps[step_idx];
                const auto kv_h = make_pattern_f32(rows * dim, st.seed, 2.0f);
                const auto sc_h = make_pattern_f32(rows * dim, st.seed + 1u, 2.5f);

                amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{kv_h}), kv_d);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{sc_h}), sc_d);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::int32_t>{st.pbr}), pbr_d);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::int32_t>{st.pss}), pss_d);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::int32_t>{st.wss}), wss_d);

                graph.replay(stream);
                stream.synchronize();
                CHECK(dev.allocated_bytes() == alloc_before);

                const auto ref =
                    ref_compressor_pool_f64(kv_h, sc_h, state_ref, st.pbr, st.pss, st.wss, rows, dim, state_slots);
                state_ref = ref.state_after;

                // Verify pooled rows (if any in this step).
                const bool any_pooled =
                    std::any_of(ref.row_pooled.begin(), ref.row_pooled.end(), [](bool v) { return v; });
                if (any_pooled) {
                    const auto got_out = decode_output_to_f32(out_d);
                    CHECK(rel_l2_pooled_rows(got_out, ref.out_f64, ref.row_pooled, rows, dim, out_dtype) <= tol);
                }

                // Verify carry state advanced bit-exact across replays.
                check_state_bit_exact(state_d.to_vector<float>(), state_ref);

                // Verify poisoned pad row 3 in out_d remained bit-exact untouched across every replay.
                std::size_t bad_pad = 0u;
                if (out_dtype == DataType::F32) {
                    const auto raw = out_d.to_vector<std::uint32_t>();
                    for (std::size_t c = 0; c < dim; ++c) {
                        if (raw[3u * dim + c] != kPoisonF32) {
                            ++bad_pad;
                        }
                    }
                } else {
                    const auto raw = out_d.to_vector<std::uint16_t>();
                    for (std::size_t c = 0; c < dim; ++c) {
                        if (raw[3u * dim + c] != kPoisonBf16) {
                            ++bad_pad;
                        }
                    }
                }
                CHECK(bad_pad == 0u);
            }
        }
    }
}
