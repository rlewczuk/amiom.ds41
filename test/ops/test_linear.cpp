// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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
#include "amiom/error.hpp"
#include "amiom/graph.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/linear.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/linear/linear_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::ops::GroupedLayout;
using amiom::ops::linear_workspace_bytes;
using amiom::ops::detail::compute_fp8_wmma_launch_config;
using amiom::ops::detail::compute_skinny_nn_launch_config;
using amiom::ops::detail::compute_skinny_nt_launch_config;
using amiom::ops::detail::kLinearFp8WmmaBm;
using amiom::ops::detail::kLinearFp8WmmaBn;
using amiom::ops::detail::kLinearFp8WmmaThreads;
using amiom::ops::detail::kLinearGemvNnBlockThreads;
using amiom::ops::detail::kLinearGemvNtWavesPerBlock;
using amiom::ops::detail::kLinearHipBlasLtWorkspaceBytes;
using amiom::ops::detail::kLinearWaveSize;
using amiom::ops::detail::LinearBackendKind;
using amiom::ops::detail::LinearLaunchConfig;
using amiom::ops::detail::LinearTensorMeta;
using amiom::ops::detail::select_dense_backend;
using amiom::ops::detail::select_fp8_backend;
using amiom::ops::detail::validate_grouped_linear_inputs;
using amiom::ops::detail::validate_linear_fp8_inputs;
using amiom::ops::detail::validate_linear_inputs;

LinearTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer,
    std::size_t byte_offset = 0,
    std::size_t byte_size = 64,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    return LinearTensorMeta{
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
    TEST_CASE("linear_workspace_bytes returns 32 MiB for dense prefill, 0 for skinny/empty/fp8, throws on bad dtype") {
        for (DataType dt : {DataType::F32, DataType::BF16, DataType::F16}) {
            CHECK(linear_workspace_bytes(17, 128, 256, dt) == kLinearHipBlasLtWorkspaceBytes);
            CHECK(linear_workspace_bytes(512, 5120, 5120, dt) == kLinearHipBlasLtWorkspaceBytes);
            CHECK(linear_workspace_bytes(1, 5120, 5120, dt) == 0u);
            CHECK(linear_workspace_bytes(16, 5120, 5120, dt) == 0u);
            CHECK(linear_workspace_bytes(0, 5120, 5120, dt) == 0u);
            CHECK(linear_workspace_bytes(64, 0, 5120, dt) == 0u);
            CHECK(linear_workspace_bytes(64, 5120, 0, dt) == 0u);
        }

        CHECK(linear_workspace_bytes(1, 256, 5120, DataType::F8_E4M3) == 0u);
        CHECK(linear_workspace_bytes(512, 5120, 5120, DataType::F8_E4M3) == 0u);
        CHECK(linear_workspace_bytes(0, 0, 0, DataType::F8_E4M3) == 0u);

        for (DataType bad :
             {DataType::F8_E5M2, DataType::I8, DataType::U8, DataType::I32, DataType::MXFP4, DataType::Q4_0}) {
            CHECK_THROWS_AS((void)linear_workspace_bytes(32, 64, 64, bad), std::invalid_argument);
            CHECK_THROWS_AS((void)linear_workspace_bytes(0, 64, 64, bad), std::invalid_argument);
        }
    }

    TEST_CASE("select_dense_backend, select_fp8_backend, and launch config helpers") {
        CHECK(select_dense_backend(0, 64, 64, 1) == LinearBackendKind::Empty);
        CHECK(select_dense_backend(32, 0, 64, 1) == LinearBackendKind::Empty);
        CHECK(select_dense_backend(32, 64, 64, 0) == LinearBackendKind::Empty);
        CHECK(select_dense_backend(32, 64, 0, 1) == LinearBackendKind::ZeroOut);
        CHECK(select_dense_backend(1, 64, 64, 1) == LinearBackendKind::SkinnyGemv);
        CHECK(select_dense_backend(16, 64, 64, 8) == LinearBackendKind::SkinnyGemv);
        CHECK(select_dense_backend(17, 64, 64, 1) == LinearBackendKind::HipBlasLt);
        CHECK(select_dense_backend(512, 5120, 5120, 1) == LinearBackendKind::HipBlasLt);

        CHECK(select_fp8_backend(0, 64, 64) == LinearBackendKind::Empty);
        CHECK(select_fp8_backend(32, 0, 64) == LinearBackendKind::Empty);
        CHECK(select_fp8_backend(32, 64, 0) == LinearBackendKind::ZeroOut);
        CHECK(select_fp8_backend(1, 256, 5120) == LinearBackendKind::SkinnyGemv);
        CHECK(select_fp8_backend(16, 256, 5120) == LinearBackendKind::SkinnyGemv);
        CHECK(select_fp8_backend(17, 256, 5120) == LinearBackendKind::Fp8Wmma);
        CHECK(select_fp8_backend(300, 5120, 2304) == LinearBackendKind::Fp8Wmma);

        const std::uint32_t nt_threads = kLinearGemvNtWavesPerBlock * kLinearWaveSize;
        CHECK(compute_skinny_nt_launch_config(0, 64, 1) == LinearLaunchConfig{0u, 0u, 0u, 0u});
        CHECK(compute_skinny_nt_launch_config(4, 0, 1) == LinearLaunchConfig{0u, 0u, 0u, 0u});
        CHECK(compute_skinny_nt_launch_config(4, 64, 0) == LinearLaunchConfig{0u, 0u, 0u, 0u});
        CHECK(compute_skinny_nt_launch_config(1, 1, 1) == LinearLaunchConfig{1u, 1u, 1u, nt_threads});
        CHECK(compute_skinny_nt_launch_config(8, 17, 8) == LinearLaunchConfig{5u, 1u, 8u, nt_threads});
        CHECK(compute_skinny_nt_launch_config(1, 64, 65535u) == LinearLaunchConfig{16u, 1u, 65535u, nt_threads});
        CHECK_THROWS_AS((void)compute_skinny_nt_launch_config(1, 64, 65536u), std::invalid_argument);
        const std::size_t max_u32 = static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());
        CHECK_THROWS_AS(
            (void)compute_skinny_nt_launch_config(1, (max_u32 + 1u) * kLinearGemvNtWavesPerBlock, 1u),
            std::invalid_argument);

        CHECK(compute_skinny_nn_launch_config(0, 64) == LinearLaunchConfig{0u, 0u, 0u, 0u});
        CHECK(compute_skinny_nn_launch_config(1, 0) == LinearLaunchConfig{0u, 0u, 0u, 0u});
        CHECK(compute_skinny_nn_launch_config(1, 1) == LinearLaunchConfig{1u, 1u, 1u, kLinearGemvNnBlockThreads});
        CHECK(compute_skinny_nn_launch_config(7, 257) == LinearLaunchConfig{2u, 1u, 1u, kLinearGemvNnBlockThreads});
        CHECK_THROWS_AS(
            (void)compute_skinny_nn_launch_config(1, (max_u32 + 1u) * kLinearGemvNnBlockThreads),
            std::invalid_argument);

        CHECK(compute_fp8_wmma_launch_config(0, 128) == LinearLaunchConfig{0u, 0u, 0u, 0u});
        CHECK(compute_fp8_wmma_launch_config(128, 0) == LinearLaunchConfig{0u, 0u, 0u, 0u});
        CHECK(
            compute_fp8_wmma_launch_config(kLinearFp8WmmaBm, kLinearFp8WmmaBn) ==
            LinearLaunchConfig{1u, 1u, 1u, kLinearFp8WmmaThreads});
        CHECK(compute_fp8_wmma_launch_config(300, 257) == LinearLaunchConfig{3u, 3u, 1u, kLinearFp8WmmaThreads});
        CHECK(
            compute_fp8_wmma_launch_config(std::size_t{65535} * kLinearFp8WmmaBm, kLinearFp8WmmaBn) ==
            LinearLaunchConfig{1u, 65535u, 1u, kLinearFp8WmmaThreads});
        CHECK_THROWS_AS(
            (void)compute_fp8_wmma_launch_config(std::size_t{65536} * kLinearFp8WmmaBm, kLinearFp8WmmaBn),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)compute_fp8_wmma_launch_config(kLinearFp8WmmaBm, (max_u32 + 1u) * kLinearFp8WmmaBn),
            std::invalid_argument);
    }

    TEST_CASE("validate_linear_inputs enforces shapes, dtypes, layout, devices, workspace, and aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int buf_a = 0;
        const int buf_w = 1;
        const int buf_out = 2;
        const int buf_ws = 3;

        const Shape shape_a{17, 35};
        const Shape shape_w{19, 35};
        const Shape shape_out{17, 19};
        const Shape shape_ws{1024};

        for (DataType dt : {DataType::F32, DataType::BF16, DataType::F16}) {
            const auto a = make_meta(shape_a, dt, &dev0, &buf_a);
            const auto w = make_meta(shape_w, dt, &dev0, &buf_w);
            const auto out = make_meta(shape_out, dt, &dev0, &buf_out);
            const auto ws = make_meta(shape_ws, DataType::U8, &dev0, &buf_ws, 0, 1024);
            CHECK_NOTHROW(validate_linear_inputs(a, w, nullptr, nullptr, nullptr));
            CHECK_NOTHROW(validate_linear_inputs(a, w, nullptr, &ws, &dev0));
            CHECK_NOTHROW(validate_linear_inputs(a, w, &out, &ws, &dev0));
        }

        // a aliasing w (A @ A^T) is valid.
        {
            const Shape sq{8, 16};
            const Shape sq_out{8, 8};
            const auto a = make_meta(sq, DataType::BF16, &dev0, &buf_a, 0, 256);
            const auto out = make_meta(sq_out, DataType::BF16, &dev0, &buf_out, 0, 128);
            CHECK_NOTHROW(validate_linear_inputs(a, a, &out, nullptr, &dev0));
        }

        // Uninitialized, rank, shape, dtype, layout, device, stream checks.
        const auto a = make_meta(shape_a, DataType::BF16, &dev0, &buf_a);
        const auto w = make_meta(shape_w, DataType::BF16, &dev0, &buf_w);
        const auto out = make_meta(shape_out, DataType::BF16, &dev0, &buf_out);
        const auto ws = make_meta(shape_ws, DataType::U8, &dev0, &buf_ws, 0, 1024);

        const auto uninit = make_meta(shape_a, DataType::BF16, &dev0, nullptr, 0, 0, StorageLayout::RowMajor, false);
        CHECK_THROWS_AS(validate_linear_inputs(uninit, w, nullptr, nullptr, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(validate_linear_inputs(a, uninit, nullptr, nullptr, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(validate_linear_inputs(a, w, &uninit, nullptr, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(validate_linear_inputs(a, w, &out, &uninit, nullptr), std::invalid_argument);

        const Shape s1{35};
        const Shape s3{1, 17, 35};
        const auto a1 = make_meta(s1, DataType::BF16, &dev0, &buf_a);
        const auto w3 = make_meta(s3, DataType::BF16, &dev0, &buf_w);
        const auto out3 = make_meta(s3, DataType::BF16, &dev0, &buf_out);
        CHECK_THROWS_AS(validate_linear_inputs(a1, w, nullptr, nullptr, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(validate_linear_inputs(a, w3, nullptr, nullptr, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(validate_linear_inputs(a, w, &out3, nullptr, nullptr), std::invalid_argument);

        const Shape bad_w{19, 36};
        const Shape bad_out{17, 20};
        const auto w_bad = make_meta(bad_w, DataType::BF16, &dev0, &buf_w);
        const auto out_bad = make_meta(bad_out, DataType::BF16, &dev0, &buf_out);
        CHECK_THROWS_AS(validate_linear_inputs(a, w_bad, nullptr, nullptr, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(validate_linear_inputs(a, w, &out_bad, nullptr, nullptr), std::invalid_argument);

        const auto w_f32 = make_meta(shape_w, DataType::F32, &dev0, &buf_w);
        const auto out_f32 = make_meta(shape_out, DataType::F32, &dev0, &buf_out);
        const auto a_fp8 = make_meta(shape_a, DataType::F8_E4M3, &dev0, &buf_a);
        const auto w_fp8 = make_meta(shape_w, DataType::F8_E4M3, &dev0, &buf_w);
        CHECK_THROWS_AS(validate_linear_inputs(a, w_f32, nullptr, nullptr, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(validate_linear_inputs(a, w, &out_f32, nullptr, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(validate_linear_inputs(a_fp8, w_fp8, nullptr, nullptr, nullptr), std::invalid_argument);

        const auto a_packed = make_meta(shape_a, DataType::BF16, &dev0, &buf_a, 0, 64, StorageLayout::OpaquePacked);
        const auto w_packed = make_meta(shape_w, DataType::BF16, &dev0, &buf_w, 0, 64, StorageLayout::OpaquePacked);
        const auto out_packed =
            make_meta(shape_out, DataType::BF16, &dev0, &buf_out, 0, 64, StorageLayout::OpaquePacked);
        const auto ws_packed = make_meta(shape_ws, DataType::U8, &dev0, &buf_ws, 0, 1024, StorageLayout::OpaquePacked);
        CHECK_THROWS_AS(validate_linear_inputs(a_packed, w, nullptr, nullptr, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(validate_linear_inputs(a, w_packed, nullptr, nullptr, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(validate_linear_inputs(a, w, &out_packed, nullptr, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(validate_linear_inputs(a, w, &out, &ws_packed, nullptr), std::invalid_argument);

        const auto w_dev1 = make_meta(shape_w, DataType::BF16, &dev1, &buf_w);
        const auto out_dev1 = make_meta(shape_out, DataType::BF16, &dev1, &buf_out);
        const auto ws_dev1 = make_meta(shape_ws, DataType::U8, &dev1, &buf_ws, 0, 1024);
        CHECK_THROWS_AS(validate_linear_inputs(a, w_dev1, nullptr, nullptr, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(validate_linear_inputs(a, w, &out_dev1, nullptr, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(validate_linear_inputs(a, w, &out, &ws_dev1, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(validate_linear_inputs(a, w, &out, &ws, &dev1), std::invalid_argument);

        // Workspace must be 1D U8.
        const Shape ws_2d_shape{32, 32};
        const auto ws_2d = make_meta(ws_2d_shape, DataType::U8, &dev0, &buf_ws, 0, 1024);
        const auto ws_f32 = make_meta(shape_ws, DataType::F32, &dev0, &buf_ws, 0, 4096);
        CHECK_THROWS_AS(validate_linear_inputs(a, w, &out, &ws_2d, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(validate_linear_inputs(a, w, &out, &ws_f32, nullptr), std::invalid_argument);

        // Aliasing checks across shared buffer.
        const int shared = 77;
        const auto va = make_meta(shape_a, DataType::BF16, &dev0, &shared, 0, 64);
        const auto vw = make_meta(shape_w, DataType::BF16, &dev0, &shared, 64, 64);
        const auto vout_ok = make_meta(shape_out, DataType::BF16, &dev0, &shared, 128, 64);
        const auto vws_ok = make_meta(shape_ws, DataType::U8, &dev0, &shared, 192, 64);
        CHECK_NOTHROW(validate_linear_inputs(va, vw, &vout_ok, &vws_ok, &dev0));

        const auto vout_hit_a = make_meta(shape_out, DataType::BF16, &dev0, &shared, 32, 64);
        const auto vout_hit_w = make_meta(shape_out, DataType::BF16, &dev0, &shared, 96, 64);
        const auto vws_hit_a = make_meta(shape_ws, DataType::U8, &dev0, &shared, 16, 64);
        const auto vws_hit_w = make_meta(shape_ws, DataType::U8, &dev0, &shared, 80, 64);
        const auto vws_hit_out = make_meta(shape_ws, DataType::U8, &dev0, &shared, 160, 64);
        CHECK_THROWS_AS(validate_linear_inputs(va, vw, &vout_hit_a, nullptr, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(validate_linear_inputs(va, vw, &vout_hit_w, nullptr, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(validate_linear_inputs(va, vw, &vout_ok, &vws_hit_a, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(validate_linear_inputs(va, vw, &vout_ok, &vws_hit_w, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(validate_linear_inputs(va, vw, &vout_ok, &vws_hit_out, nullptr), std::invalid_argument);
    }

    TEST_CASE("validate_linear_fp8_inputs enforces F8_E4M3/U8, K % 32 == 0, ceil(N/32) scales, and aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int ba = 0;
        const int bas = 1;
        const int bw = 2;
        const int bws = 3;
        const int bout = 4;

        // Non-multiple N=33 -> ceil(33/32) = 2; K=96 -> 96/32 = 3.
        const Shape sa{17, 96};
        const Shape sas{17, 3};
        const Shape sw{33, 96};
        const Shape sws{2, 3};
        const Shape sout{17, 33};

        const auto a = make_meta(sa, DataType::F8_E4M3, &dev0, &ba);
        const auto as = make_meta(sas, DataType::U8, &dev0, &bas);
        const auto w = make_meta(sw, DataType::F8_E4M3, &dev0, &bw);
        const auto ws = make_meta(sws, DataType::U8, &dev0, &bws);
        const auto out_bf16 = make_meta(sout, DataType::BF16, &dev0, &bout);
        const auto out_f32 = make_meta(sout, DataType::F32, &dev0, &bout);

        CHECK_NOTHROW(validate_linear_fp8_inputs(a, as, w, ws, nullptr, DataType::BF16, nullptr));
        CHECK_NOTHROW(validate_linear_fp8_inputs(a, as, w, ws, nullptr, DataType::F32, &dev0));
        CHECK_NOTHROW(validate_linear_fp8_inputs(a, as, w, ws, &out_bf16, DataType::BF16, &dev0));
        CHECK_NOTHROW(validate_linear_fp8_inputs(a, as, w, ws, &out_f32, DataType::F32, &dev0));

        // Zero K is valid with [M, 0] and [ceil(N/32), 0] scales.
        {
            const Shape sa0{5, 0};
            const Shape sas0{5, 0};
            const Shape sw0{33, 0};
            const Shape sws0{2, 0};
            const Shape sout0{5, 33};
            CHECK_NOTHROW(validate_linear_fp8_inputs(
                make_meta(sa0, DataType::F8_E4M3, &dev0, &ba, 0, 0),
                make_meta(sas0, DataType::U8, &dev0, &bas, 0, 0),
                make_meta(sw0, DataType::F8_E4M3, &dev0, &bw, 0, 0),
                make_meta(sws0, DataType::U8, &dev0, &bws, 0, 0),
                nullptr,
                DataType::BF16,
                &dev0));
            const auto out0 = make_meta(sout0, DataType::BF16, &dev0, &bout, 0, 330);
            CHECK_NOTHROW(validate_linear_fp8_inputs(
                make_meta(sa0, DataType::F8_E4M3, &dev0, &ba, 0, 0),
                make_meta(sas0, DataType::U8, &dev0, &bas, 0, 0),
                make_meta(sw0, DataType::F8_E4M3, &dev0, &bw, 0, 0),
                make_meta(sws0, DataType::U8, &dev0, &bws, 0, 0),
                &out0,
                DataType::BF16,
                &dev0));
        }

        // K % 32 != 0 rejected.
        {
            const Shape sa_bad{17, 48};
            const Shape sw_bad{33, 48};
            const Shape sas_bad{17, 1};
            const Shape sws_bad{2, 1};
            CHECK_THROWS_AS(
                validate_linear_fp8_inputs(
                    make_meta(sa_bad, DataType::F8_E4M3, &dev0, &ba),
                    make_meta(sas_bad, DataType::U8, &dev0, &bas),
                    make_meta(sw_bad, DataType::F8_E4M3, &dev0, &bw),
                    make_meta(sws_bad, DataType::U8, &dev0, &bws),
                    nullptr,
                    DataType::BF16,
                    nullptr),
                std::invalid_argument);
        }

        // Bad dtypes.
        const auto a_e5m2 = make_meta(sa, DataType::F8_E5M2, &dev0, &ba);
        const auto w_bf16 = make_meta(sw, DataType::BF16, &dev0, &bw);
        const auto as_f32 = make_meta(sas, DataType::F32, &dev0, &bas);
        const auto ws_f32 = make_meta(sws, DataType::F32, &dev0, &bws);
        const auto out_f16 = make_meta(sout, DataType::F16, &dev0, &bout);
        CHECK_THROWS_AS(
            validate_linear_fp8_inputs(a_e5m2, as, w, ws, nullptr, DataType::BF16, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(
            validate_linear_fp8_inputs(a, as, w_bf16, ws, nullptr, DataType::BF16, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(
            validate_linear_fp8_inputs(a, as_f32, w, ws, nullptr, DataType::BF16, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(
            validate_linear_fp8_inputs(a, as, w, ws_f32, nullptr, DataType::BF16, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(
            validate_linear_fp8_inputs(a, as, w, ws, nullptr, DataType::F16, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(
            validate_linear_fp8_inputs(a, as, w, ws, &out_f16, DataType::F16, nullptr), std::invalid_argument);

        // Wrong scale shapes.
        const Shape bad_sas{17, 2};
        const Shape bad_sws{1, 3};
        CHECK_THROWS_AS(
            validate_linear_fp8_inputs(
                a, make_meta(bad_sas, DataType::U8, &dev0, &bas), w, ws, nullptr, DataType::BF16, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            validate_linear_fp8_inputs(
                a, as, w, make_meta(bad_sws, DataType::U8, &dev0, &bws), nullptr, DataType::BF16, nullptr),
            std::invalid_argument);

        // Layout and device mismatches.
        const auto w_packed = make_meta(sw, DataType::F8_E4M3, &dev0, &bw, 0, 64, StorageLayout::OpaquePacked);
        const auto ws_dev1 = make_meta(sws, DataType::U8, &dev1, &bws);
        CHECK_THROWS_AS(
            validate_linear_fp8_inputs(a, as, w_packed, ws, nullptr, DataType::BF16, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(
            validate_linear_fp8_inputs(a, as, w, ws_dev1, nullptr, DataType::BF16, nullptr), std::invalid_argument);
        CHECK_THROWS_AS(
            validate_linear_fp8_inputs(a, as, w, ws, nullptr, DataType::BF16, &dev1), std::invalid_argument);

        // Aliasing out with any of a, a_scale, w, w_scale.
        const int shared = 55;
        const auto sa_m = make_meta(sa, DataType::F8_E4M3, &dev0, &shared, 0, 64);
        const auto sas_m = make_meta(sas, DataType::U8, &dev0, &shared, 64, 64);
        const auto sw_m = make_meta(sw, DataType::F8_E4M3, &dev0, &shared, 128, 64);
        const auto sws_m = make_meta(sws, DataType::U8, &dev0, &shared, 192, 64);
        const auto sout_ok = make_meta(sout, DataType::BF16, &dev0, &shared, 256, 64);
        CHECK_NOTHROW(validate_linear_fp8_inputs(sa_m, sas_m, sw_m, sws_m, &sout_ok, DataType::BF16, nullptr));
        for (std::size_t off : {0u, 64u, 128u, 192u}) {
            const auto sout_hit = make_meta(sout, DataType::BF16, &dev0, &shared, off, 64);
            CHECK_THROWS_AS(
                validate_linear_fp8_inputs(sa_m, sas_m, sw_m, sws_m, &sout_hit, DataType::BF16, nullptr),
                std::invalid_argument);
        }
    }

    TEST_CASE("validate_grouped_linear_inputs enforces strict BF16/F32, layouts, shapes, and aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int ba = 0;
        const int bw = 1;
        const int bout = 2;
        const int bws = 3;

        // Primary wo_a shapes: G=8, R=17, K=4096, N=1024.
        const Shape a_gf{8, 17, 4096};
        const Shape a_rf{17, 8, 4096};
        const Shape w_shape{8, 1024, 4096};
        const Shape out_gf{8, 17, 1024};
        const Shape out_rf{17, 8, 1024};
        const Shape ws_shape{4096};

        for (DataType dt : {DataType::BF16, DataType::F32}) {
            const auto ag = make_meta(a_gf, dt, &dev0, &ba);
            const auto ar = make_meta(a_rf, dt, &dev0, &ba);
            const auto w = make_meta(w_shape, dt, &dev0, &bw);
            const auto og = make_meta(out_gf, dt, &dev0, &bout);
            const auto orf = make_meta(out_rf, dt, &dev0, &bout);
            const auto ws = make_meta(ws_shape, DataType::U8, &dev0, &bws, 0, 4096);

            CHECK_NOTHROW(validate_grouped_linear_inputs(ag, w, nullptr, GroupedLayout::GroupFirst, nullptr, nullptr));
            CHECK_NOTHROW(validate_grouped_linear_inputs(ag, w, &og, GroupedLayout::GroupFirst, &ws, &dev0));
            CHECK_NOTHROW(validate_grouped_linear_inputs(ar, w, nullptr, GroupedLayout::RowFirst, nullptr, nullptr));
            CHECK_NOTHROW(validate_grouped_linear_inputs(ar, w, &orf, GroupedLayout::RowFirst, &ws, &dev0));
        }

        // Strictly reject F8_E4M3, F8_E5M2, F16, MXFP4, GGML/int types.
        for (DataType forbidden :
             {DataType::F8_E4M3, DataType::F8_E5M2, DataType::F16, DataType::MXFP4, DataType::Q4_0, DataType::I32}) {
            const auto ag = make_meta(a_gf, forbidden, &dev0, &ba);
            const auto w = make_meta(w_shape, forbidden, &dev0, &bw);
            const auto og = make_meta(out_gf, forbidden, &dev0, &bout);
            CHECK_THROWS_AS(
                validate_grouped_linear_inputs(ag, w, nullptr, GroupedLayout::GroupFirst, nullptr, nullptr),
                std::invalid_argument);
            CHECK_THROWS_AS(
                validate_grouped_linear_inputs(ag, w, &og, GroupedLayout::GroupFirst, nullptr, nullptr),
                std::invalid_argument);
        }

        // Swapped layout shape mismatches rejected.
        const auto ag = make_meta(a_gf, DataType::BF16, &dev0, &ba);
        const auto ar = make_meta(a_rf, DataType::BF16, &dev0, &ba);
        const auto w = make_meta(w_shape, DataType::BF16, &dev0, &bw);
        const auto og = make_meta(out_gf, DataType::BF16, &dev0, &bout);
        const auto orf = make_meta(out_rf, DataType::BF16, &dev0, &bout);
        CHECK_THROWS_AS(
            validate_grouped_linear_inputs(ag, w, &orf, GroupedLayout::GroupFirst, nullptr, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            validate_grouped_linear_inputs(ar, w, &og, GroupedLayout::RowFirst, nullptr, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            validate_grouped_linear_inputs(ag, w, nullptr, GroupedLayout::RowFirst, nullptr, nullptr),
            std::invalid_argument);

        // Rank != 3, device mismatch, OpaquePacked, aliasing.
        const Shape s2{8, 4096};
        CHECK_THROWS_AS(
            validate_grouped_linear_inputs(
                make_meta(s2, DataType::BF16, &dev0, &ba), w, nullptr, GroupedLayout::GroupFirst, nullptr, nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            validate_grouped_linear_inputs(
                ag,
                make_meta(w_shape, DataType::BF16, &dev1, &bw),
                nullptr,
                GroupedLayout::GroupFirst,
                nullptr,
                nullptr),
            std::invalid_argument);
        CHECK_THROWS_AS(
            validate_grouped_linear_inputs(
                ag,
                make_meta(w_shape, DataType::BF16, &dev0, &bw, 0, 64, StorageLayout::OpaquePacked),
                nullptr,
                GroupedLayout::GroupFirst,
                nullptr,
                nullptr),
            std::invalid_argument);

        const int shared = 88;
        const auto va = make_meta(a_gf, DataType::BF16, &dev0, &shared, 0, 64);
        const auto vw = make_meta(w_shape, DataType::BF16, &dev0, &shared, 64, 64);
        const auto vout_hit = make_meta(out_gf, DataType::BF16, &dev0, &shared, 32, 64);
        CHECK_THROWS_AS(
            validate_grouped_linear_inputs(va, vw, &vout_hit, GroupedLayout::GroupFirst, nullptr, nullptr),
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

double e4m3_to_double(std::uint8_t b) {
    const double sign = ((b & 0x80u) != 0u) ? -1.0 : 1.0;
    const std::uint32_t exp = (b >> 3) & 0x0Fu;
    const std::uint32_t mant = b & 0x07u;
    if (exp == 15u && mant == 7u) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (exp == 0u) {
        return sign * static_cast<double>(mant) * std::ldexp(1.0, -9);
    }
    return sign * (1.0 + static_cast<double>(mant) / 8.0) * std::ldexp(1.0, static_cast<int>(exp) - 7);
}

double ue8m0_to_double(std::uint8_t s) {
    if (s == 255u) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::ldexp(1.0, static_cast<int>(s) - 127);
}

std::uint8_t sample_e4m3_code(std::size_t idx, int seed) {
    // Valid finite E4M3FN codes excluding 0x7F and 0xFF (NaN).
    const std::uint32_t raw = static_cast<std::uint32_t>((idx * 53u + static_cast<std::size_t>(seed) * 131u) % 254u);
    const std::uint8_t mag = static_cast<std::uint8_t>(raw % 127u);  // 0x00..0x7E (0..448)
    const std::uint8_t sign = (raw >= 127u) ? 0x80u : 0x00u;
    return static_cast<std::uint8_t>(sign | mag);
}

std::uint8_t sample_ue8m0(std::size_t idx, int seed) {
    // Exponents in [2^-6, 2^1] (bytes 121..128) keep outputs well-scaled without BF16 overflow.
    return static_cast<std::uint8_t>(121u + ((idx * 29u + static_cast<std::size_t>(seed) * 67u) % 8u));
}

std::vector<double> linear_fp8_ref_fp64(
    const std::vector<std::uint8_t>& a,
    const std::vector<std::uint8_t>& a_scale,
    const std::vector<std::uint8_t>& w,
    const std::vector<std::uint8_t>& w_scale,
    std::size_t m,
    std::size_t n,
    std::size_t k) {
    const std::size_t k_blocks = k / 32u;
    std::vector<double> out(m * n, 0.0);
    for (std::size_t row = 0; row < m; ++row) {
        for (std::size_t col = 0; col < n; ++col) {
            const std::size_t ws_row = col / 32u;
            double total = 0.0;
            for (std::size_t kb = 0; kb < k_blocks; ++kb) {
                double blk_acc = 0.0;
                const std::size_t k0 = kb * 32u;
                for (std::size_t p = 0; p < 32u; ++p) {
                    blk_acc += e4m3_to_double(a[row * k + k0 + p]) * e4m3_to_double(w[col * k + k0 + p]);
                }
                const double scale =
                    ue8m0_to_double(a_scale[row * k_blocks + kb]) * ue8m0_to_double(w_scale[ws_row * k_blocks + kb]);
                total += blk_acc * scale;
            }
            out[row * n + col] = total;
        }
    }
    return out;
}

float sample_val(std::size_t idx, int seed, double scale) {
    const std::int64_t centered =
        static_cast<std::int64_t>((idx * 73u + static_cast<std::size_t>(seed) * 197u) % 2001u) - 1000;
    return static_cast<float>((static_cast<double>(centered) / 1000.0) * scale);
}

std::vector<double> linear_ref_fp64(
    const std::vector<double>& a, const std::vector<double>& w, std::size_t m, std::size_t n, std::size_t k) {
    std::vector<double> out(m * n, 0.0);
    for (std::size_t row = 0; row < m; ++row) {
        const double* a_row = a.data() + row * k;
        for (std::size_t col = 0; col < n; ++col) {
            const double* w_row = w.data() + col * k;
            double acc = 0.0;
            for (std::size_t p = 0; p < k; ++p) {
                acc += a_row[p] * w_row[p];
            }
            out[row * n + col] = acc;
        }
    }
    return out;
}

std::vector<double> grouped_linear_ref_fp64(
    const std::vector<double>& a,
    const std::vector<double>& w,
    std::size_t g,
    std::size_t r,
    std::size_t n,
    std::size_t k,
    GroupedLayout layout) {
    std::vector<double> out(g * r * n, 0.0);
    for (std::size_t grp = 0; grp < g; ++grp) {
        for (std::size_t row = 0; row < r; ++row) {
            const std::size_t a_base =
                (layout == GroupedLayout::GroupFirst) ? ((grp * r + row) * k) : ((row * g + grp) * k);
            const std::size_t o_base =
                (layout == GroupedLayout::GroupFirst) ? ((grp * r + row) * n) : ((row * g + grp) * n);
            const double* a_row = a.data() + a_base;
            for (std::size_t col = 0; col < n; ++col) {
                const double* w_row = w.data() + (grp * n + col) * k;
                double acc = 0.0;
                for (std::size_t p = 0; p < k; ++p) {
                    acc += a_row[p] * w_row[p];
                }
                out[o_base + col] = acc;
            }
        }
    }
    return out;
}

std::vector<double> round_ref_to_dtype(const std::vector<double>& ref, DataType dt) {
    if (dt == DataType::F32) {
        return ref;
    }
    std::vector<double> out(ref.size());
    if (dt == DataType::BF16) {
        for (std::size_t i = 0; i < ref.size(); ++i) {
            out[i] = bf16_bits_to_double(float_to_bf16_bits(static_cast<float>(ref[i])));
        }
    } else if (dt == DataType::F16) {
        for (std::size_t i = 0; i < ref.size(); ++i) {
            out[i] = f16_bits_to_double(float_to_f16_bits(static_cast<float>(ref[i])));
        }
    } else {
        return ref;
    }
    return out;
}

double compute_rel_l2(const std::vector<double>& got, const std::vector<double>& ref) {
    REQUIRE(got.size() == ref.size());
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        CHECK(std::isfinite(got[i]));
        const double diff = got[i] - ref[i];
        err_sq += diff * diff;
        ref_sq += ref[i] * ref[i];
    }
    if (ref_sq == 0.0) {
        return std::sqrt(err_sq);
    }
    return std::sqrt(err_sq) / std::sqrt(ref_sq);
}

struct LinearCase {
    std::size_t m;
    std::size_t n;
    std::size_t k;
};

void verify_linear_case(amiom::Device& dev, LinearCase lc, DataType dt, double max_rel_l2) {
    const Shape sa{lc.m, lc.k};
    const Shape sw{lc.n, lc.k};
    const Shape sout{lc.m, lc.n};
    const double scale = (lc.k > 0u) ? (1.0 / std::sqrt(static_cast<double>(lc.k))) : 1.0;

    std::vector<double> ref_a(lc.m * lc.k);
    std::vector<double> ref_w(lc.n * lc.k);
    amiom::Tensor d_a;
    amiom::Tensor d_w;
    if (dt == DataType::F32) {
        std::vector<float> ha(lc.m * lc.k);
        std::vector<float> hw(lc.n * lc.k);
        for (std::size_t i = 0; i < ha.size(); ++i) {
            ha[i] = sample_val(i, 1, scale);
            ref_a[i] = static_cast<double>(ha[i]);
        }
        for (std::size_t i = 0; i < hw.size(); ++i) {
            hw[i] = sample_val(i, 2, scale);
            ref_w[i] = static_cast<double>(hw[i]);
        }
        d_a = amiom::Tensor::from_vector(std::span<const float>{ha}, sa, dt, dev);
        d_w = amiom::Tensor::from_vector(std::span<const float>{hw}, sw, dt, dev);
    } else {
        auto to_bits = (dt == DataType::BF16) ? float_to_bf16_bits : float_to_f16_bits;
        auto to_double = (dt == DataType::BF16) ? bf16_bits_to_double : f16_bits_to_double;
        std::vector<std::uint16_t> ha(lc.m * lc.k);
        std::vector<std::uint16_t> hw(lc.n * lc.k);
        for (std::size_t i = 0; i < ha.size(); ++i) {
            ha[i] = to_bits(sample_val(i, 3, scale));
            ref_a[i] = to_double(ha[i]);
        }
        for (std::size_t i = 0; i < hw.size(); ++i) {
            hw[i] = to_bits(sample_val(i, 4, scale));
            ref_w[i] = to_double(hw[i]);
        }
        d_a = amiom::Tensor::from_vector(std::span<const std::uint16_t>{ha}, sa, dt, dev);
        d_w = amiom::Tensor::from_vector(std::span<const std::uint16_t>{hw}, sw, dt, dev);
    }

    const std::vector<double> ref_raw = linear_ref_fp64(ref_a, ref_w, lc.m, lc.n, lc.k);
    const std::vector<double> ref = round_ref_to_dtype(ref_raw, dt);

    auto read_out = [&](const amiom::Tensor& t) {
        std::vector<double> out(lc.m * lc.n);
        if (dt == DataType::F32) {
            const auto v = t.to_vector<float>();
            for (std::size_t i = 0; i < v.size(); ++i) {
                out[i] = static_cast<double>(v[i]);
            }
        } else {
            auto to_double = (dt == DataType::BF16) ? bf16_bits_to_double : f16_bits_to_double;
            const auto v = t.to_vector<std::uint16_t>();
            for (std::size_t i = 0; i < v.size(); ++i) {
                out[i] = to_double(v[i]);
            }
        }
        return out;
    };

    // Allocating overload without workspace.
    INFO("m=" << lc.m << " n=" << lc.n << " k=" << lc.k << " dt=" << amiom::dtype_name(dt));
    const amiom::Tensor d_alloc = amiom::ops::linear(d_a, d_w);
    CHECK(d_alloc.shape() == sout);
    CHECK(d_alloc.dtype() == dt);
    CHECK(compute_rel_l2(read_out(d_alloc), ref) <= max_rel_l2);

    // Preallocated overload with sentinel fill, tested both without and with workspace.
    amiom::Tensor d_out = amiom::create_device_tensor(sout, dt, dev);
    const std::size_t ws_bytes = linear_workspace_bytes(lc.m, lc.n, lc.k, dt);
    amiom::Tensor d_ws = amiom::create_device_tensor(Shape{ws_bytes > 0u ? ws_bytes : 64u}, DataType::U8, dev);

    for (bool use_ws : {false, true}) {
        if (dt == DataType::F32) {
            const std::vector<float> sentinel(lc.m * lc.n, -33.5f);
            amiom::copy_to_device(dev.compute_stream(), std::as_bytes(std::span<const float>{sentinel}), d_out);
        } else {
            auto to_bits = (dt == DataType::BF16) ? float_to_bf16_bits : float_to_f16_bits;
            const std::vector<std::uint16_t> sentinel(lc.m * lc.n, to_bits(-7.25f));
            amiom::copy_to_device(dev.compute_stream(), std::as_bytes(std::span<const std::uint16_t>{sentinel}), d_out);
        }
        const std::size_t alloc_before = dev.allocated_bytes();
        amiom::ops::linear(d_a, d_w, d_out, nullptr, use_ws ? &d_ws : nullptr);
        CHECK(dev.allocated_bytes() == alloc_before);
        CHECK(compute_rel_l2(read_out(d_out), ref) <= max_rel_l2);
    }
}

void verify_grouped_linear_case(
    amiom::Device& dev,
    std::size_t g,
    std::size_t r,
    std::size_t n,
    std::size_t k,
    DataType dt,
    GroupedLayout layout,
    double max_rel_l2) {
    const Shape sa = (layout == GroupedLayout::GroupFirst) ? Shape{g, r, k} : Shape{r, g, k};
    const Shape sw{g, n, k};
    const Shape sout = (layout == GroupedLayout::GroupFirst) ? Shape{g, r, n} : Shape{r, g, n};
    const double scale = (k > 0u) ? (1.0 / std::sqrt(static_cast<double>(k))) : 1.0;

    std::vector<double> ref_a(g * r * k);
    std::vector<double> ref_w(g * n * k);
    amiom::Tensor d_a;
    amiom::Tensor d_w;
    if (dt == DataType::F32) {
        std::vector<float> ha(g * r * k);
        std::vector<float> hw(g * n * k);
        for (std::size_t i = 0; i < ha.size(); ++i) {
            ha[i] = sample_val(i, 7, scale);
            ref_a[i] = static_cast<double>(ha[i]);
        }
        for (std::size_t i = 0; i < hw.size(); ++i) {
            hw[i] = sample_val(i, 8, scale);
            ref_w[i] = static_cast<double>(hw[i]);
        }
        d_a = amiom::Tensor::from_vector(std::span<const float>{ha}, sa, dt, dev);
        d_w = amiom::Tensor::from_vector(std::span<const float>{hw}, sw, dt, dev);
    } else {
        std::vector<std::uint16_t> ha(g * r * k);
        std::vector<std::uint16_t> hw(g * n * k);
        for (std::size_t i = 0; i < ha.size(); ++i) {
            ha[i] = float_to_bf16_bits(sample_val(i, 9, scale));
            ref_a[i] = bf16_bits_to_double(ha[i]);
        }
        for (std::size_t i = 0; i < hw.size(); ++i) {
            hw[i] = float_to_bf16_bits(sample_val(i, 10, scale));
            ref_w[i] = bf16_bits_to_double(hw[i]);
        }
        d_a = amiom::Tensor::from_vector(std::span<const std::uint16_t>{ha}, sa, dt, dev);
        d_w = amiom::Tensor::from_vector(std::span<const std::uint16_t>{hw}, sw, dt, dev);
    }

    const std::vector<double> ref_raw = grouped_linear_ref_fp64(ref_a, ref_w, g, r, n, k, layout);
    const std::vector<double> ref = round_ref_to_dtype(ref_raw, dt);

    auto read_out = [&](const amiom::Tensor& t) {
        std::vector<double> out(g * r * n);
        if (dt == DataType::F32) {
            const auto v = t.to_vector<float>();
            for (std::size_t i = 0; i < v.size(); ++i) {
                out[i] = static_cast<double>(v[i]);
            }
        } else {
            const auto v = t.to_vector<std::uint16_t>();
            for (std::size_t i = 0; i < v.size(); ++i) {
                out[i] = bf16_bits_to_double(v[i]);
            }
        }
        return out;
    };

    const amiom::Tensor d_alloc = amiom::ops::grouped_linear(d_a, d_w, layout);
    CHECK(d_alloc.shape() == sout);
    CHECK(compute_rel_l2(read_out(d_alloc), ref) <= max_rel_l2);

    amiom::Tensor d_out = amiom::create_device_tensor(sout, dt, dev);
    const std::size_t ws_bytes = linear_workspace_bytes(r, n, k, dt);
    amiom::Tensor d_ws = amiom::create_device_tensor(Shape{ws_bytes > 0u ? ws_bytes : 64u}, DataType::U8, dev);
    const std::size_t alloc_before = dev.allocated_bytes();
    amiom::ops::grouped_linear(d_a, d_w, d_out, layout, nullptr, &d_ws);
    CHECK(dev.allocated_bytes() == alloc_before);
    CHECK(compute_rel_l2(read_out(d_out), ref) <= max_rel_l2);
}

}  // namespace

TEST_SUITE("device") {
    // Note: first hipBLASLt dispatch per dtype in a process causes ROCm 10.2 amd_comgr to unpack
    // its Tensile .co fatbin into $TMPDIR (~25-37 MiB transient scratch, immediately unlinked).
    TEST_CASE("amiom::ops::linear prefill matches fp64 ref for F32 and edge shapes") {
        amiom::Device dev(0);
        const std::vector<LinearCase> cases = {
            LinearCase{17, 19, 35},
            LinearCase{32, 64, 128},
            LinearCase{64, 48, 256},
            LinearCase{0, 19, 32},
            LinearCase{17, 0, 32},
            LinearCase{17, 19, 0},
        };
        for (const LinearCase& lc : cases) {
            verify_linear_case(dev, lc, DataType::F32, 1e-5);
        }
    }

    // Disk writes (~58 MiB): ROCm libamd_comgr fatbin/JIT temp files in $TMPDIR on first hipBLASLt/rocBLAS init.
    TEST_CASE("amiom::ops::linear prefill matches fp64 ref for BF16 and edge shapes") {
        amiom::Device dev(0);
        const std::vector<LinearCase> cases = {
            LinearCase{17, 19, 35},
            LinearCase{32, 64, 128},
            LinearCase{64, 48, 256},
            LinearCase{0, 19, 32},
            LinearCase{17, 0, 32},
            LinearCase{17, 19, 0},
        };
        for (const LinearCase& lc : cases) {
            verify_linear_case(dev, lc, DataType::BF16, 1e-3);
        }
    }

    // Disk writes (~51 MiB): ROCm libamd_comgr fatbin/JIT temp files in $TMPDIR on F16 hipBLASLt/rocBLAS kernel init.
    TEST_CASE("amiom::ops::linear prefill matches fp64 ref for F16 and edge shapes") {
        amiom::Device dev(0);
        const std::vector<LinearCase> cases = {
            LinearCase{17, 19, 35},
            LinearCase{32, 64, 128},
            LinearCase{64, 48, 256},
            LinearCase{0, 19, 32},
            LinearCase{17, 0, 32},
            LinearCase{17, 19, 0},
        };
        for (const LinearCase& lc : cases) {
            verify_linear_case(dev, lc, DataType::F16, 1e-3);
        }
    }

    TEST_CASE("amiom::ops::linear prefill auto-tuned BF16 path matches fp64 ref") {
        amiom::Device dev(0);
        verify_linear_case(dev, LinearCase{256, 1024, 1024}, DataType::BF16, 1e-3);
    }

    TEST_CASE("amiom::ops::grouped_linear prefill matches fp64 ref in GroupFirst and RowFirst including wo_a") {
        amiom::Device dev(0);
        for (GroupedLayout layout : {GroupedLayout::GroupFirst, GroupedLayout::RowFirst}) {
            verify_grouped_linear_case(dev, 3, 19, 37, 64, DataType::F32, layout, 1e-5);
            verify_grouped_linear_case(dev, 3, 19, 37, 64, DataType::BF16, layout, 1e-3);
            verify_grouped_linear_case(dev, 8, 17, 1024, 4096, DataType::BF16, layout, 1e-3);
            verify_grouped_linear_case(dev, 2, 17, 19, 0, DataType::BF16, layout, 0.0);
            verify_grouped_linear_case(dev, 0, 17, 19, 32, DataType::BF16, layout, 0.0);
            verify_grouped_linear_case(dev, 2, 0, 19, 32, DataType::BF16, layout, 0.0);
        }
    }

    TEST_CASE("amiom::ops::linear and grouped_linear respect non-zero-offset Tensor::view sentinel guards") {
        amiom::Device dev(0);
        constexpr std::size_t kGuard = 16;
        constexpr std::size_t kWsGuard = 256;
        constexpr std::uint16_t kSentinel = 0xBEEFu;
        constexpr std::uint8_t kWsSentinel = 0xA5u;
        auto align_up = [](std::size_t v, std::size_t align) { return ((v + align - 1u) / align) * align; };

        auto make_guarded_workspace = [&](std::size_t ws_bytes) {
            amiom::Tensor ws_parent =
                amiom::create_device_tensor(Shape{kWsGuard + ws_bytes + kWsGuard}, DataType::U8, dev);
            const std::vector<std::uint8_t> guard(kWsGuard, kWsSentinel);
            amiom::Tensor lead = ws_parent.view(0u, Shape{kWsGuard}, DataType::U8);
            amiom::Tensor trail = ws_parent.view(kWsGuard + ws_bytes, Shape{kWsGuard}, DataType::U8);
            amiom::copy_to_device(dev.compute_stream(), std::as_bytes(std::span<const std::uint8_t>{guard}), lead);
            amiom::copy_to_device(dev.compute_stream(), std::as_bytes(std::span<const std::uint8_t>{guard}), trail);
            dev.compute_stream().synchronize();
            return ws_parent;
        };
        auto check_workspace_guards = [&](const amiom::Tensor& ws_parent, std::size_t ws_bytes) {
            const auto lead = ws_parent.view(0u, Shape{kWsGuard}, DataType::U8).to_vector<std::uint8_t>();
            const auto trail =
                ws_parent.view(kWsGuard + ws_bytes, Shape{kWsGuard}, DataType::U8).to_vector<std::uint8_t>();
            for (std::size_t i = 0; i < kWsGuard; ++i) {
                CHECK(lead[i] == kWsSentinel);
                CHECK(trail[i] == kWsSentinel);
            }
        };

        // 1. linear with aligned non-zero-offset views for a, w, out, and workspace.
        {
            constexpr std::size_t kM = 19;
            constexpr std::size_t kN = 23;
            constexpr std::size_t kK = 35;
            const std::size_t a_off = kGuard;
            const std::size_t w_off = align_up(a_off + kM * kK + kGuard, 16u);
            const std::size_t out_off = align_up(w_off + kN * kK + kGuard, 16u);
            const std::size_t total = out_off + kM * kN + kGuard;
            const double scale = 1.0 / std::sqrt(static_cast<double>(kK));

            std::vector<std::uint16_t> backing(total, kSentinel);
            std::vector<double> ref_a(kM * kK);
            std::vector<double> ref_w(kN * kK);
            for (std::size_t i = 0; i < kM * kK; ++i) {
                backing[a_off + i] = float_to_bf16_bits(sample_val(i, 21, scale));
                ref_a[i] = bf16_bits_to_double(backing[a_off + i]);
            }
            for (std::size_t i = 0; i < kN * kK; ++i) {
                backing[w_off + i] = float_to_bf16_bits(sample_val(i, 22, scale));
                ref_w[i] = bf16_bits_to_double(backing[w_off + i]);
            }
            const std::vector<double> ref =
                round_ref_to_dtype(linear_ref_fp64(ref_a, ref_w, kM, kN, kK), DataType::BF16);

            const amiom::Tensor parent =
                amiom::Tensor::from_vector(std::span<const std::uint16_t>{backing}, Shape{total}, DataType::BF16, dev);
            const amiom::Tensor va = parent.view(a_off * sizeof(std::uint16_t), Shape{kM, kK}, DataType::BF16);
            const amiom::Tensor vw = parent.view(w_off * sizeof(std::uint16_t), Shape{kN, kK}, DataType::BF16);
            amiom::Tensor vout = parent.view(out_off * sizeof(std::uint16_t), Shape{kM, kN}, DataType::BF16);

            const std::size_t ws_bytes = linear_workspace_bytes(kM, kN, kK, DataType::BF16);
            amiom::Tensor ws_parent = make_guarded_workspace(ws_bytes);
            amiom::Tensor vws = ws_parent.view(kWsGuard, Shape{ws_bytes}, DataType::U8);

            amiom::ops::linear(va, vw, vout, nullptr, &vws);
            const std::vector<std::uint16_t> got_backing = parent.to_vector<std::uint16_t>();
            std::vector<double> got(kM * kN);
            for (std::size_t i = 0; i < kM * kN; ++i) {
                got[i] = bf16_bits_to_double(got_backing[out_off + i]);
            }
            CHECK(compute_rel_l2(got, ref) <= 1e-3);
            for (std::size_t i = 0; i < a_off; ++i) {
                CHECK(got_backing[i] == kSentinel);
            }
            for (std::size_t i = a_off + kM * kK; i < w_off; ++i) {
                CHECK(got_backing[i] == kSentinel);
            }
            for (std::size_t i = w_off + kN * kK; i < out_off; ++i) {
                CHECK(got_backing[i] == kSentinel);
            }
            for (std::size_t i = out_off + kM * kN; i < total; ++i) {
                CHECK(got_backing[i] == kSentinel);
            }
            check_workspace_guards(ws_parent, ws_bytes);
        }

        // 2. grouped_linear (GroupFirst & RowFirst, skinny & prefill) with aligned non-zero-offset views.
        for (GroupedLayout layout : {GroupedLayout::GroupFirst, GroupedLayout::RowFirst}) {
            for (std::size_t r : {std::size_t{5}, std::size_t{19}}) {
                constexpr std::size_t kG = 3;
                constexpr std::size_t kGN = 23;
                constexpr std::size_t kGK = 35;
                const Shape sa = (layout == GroupedLayout::GroupFirst) ? Shape{kG, r, kGK} : Shape{r, kG, kGK};
                const Shape sw{kG, kGN, kGK};
                const Shape sout = (layout == GroupedLayout::GroupFirst) ? Shape{kG, r, kGN} : Shape{r, kG, kGN};
                const std::size_t a_numel = kG * r * kGK;
                const std::size_t w_numel = kG * kGN * kGK;
                const std::size_t out_numel = kG * r * kGN;

                const std::size_t a_off = kGuard;
                const std::size_t w_off = align_up(a_off + a_numel + kGuard, 16u);
                const std::size_t out_off = align_up(w_off + w_numel + kGuard, 16u);
                const std::size_t total = out_off + out_numel + kGuard;
                const double scale = 1.0 / std::sqrt(static_cast<double>(kGK));

                std::vector<std::uint16_t> backing(total, kSentinel);
                std::vector<double> ref_a(a_numel);
                std::vector<double> ref_w(w_numel);
                for (std::size_t i = 0; i < a_numel; ++i) {
                    backing[a_off + i] = float_to_bf16_bits(sample_val(i, 23 + static_cast<int>(r), scale));
                    ref_a[i] = bf16_bits_to_double(backing[a_off + i]);
                }
                for (std::size_t i = 0; i < w_numel; ++i) {
                    backing[w_off + i] = float_to_bf16_bits(sample_val(i, 24 + static_cast<int>(r), scale));
                    ref_w[i] = bf16_bits_to_double(backing[w_off + i]);
                }
                const std::vector<double> ref =
                    round_ref_to_dtype(grouped_linear_ref_fp64(ref_a, ref_w, kG, r, kGN, kGK, layout), DataType::BF16);

                const amiom::Tensor parent = amiom::Tensor::from_vector(
                    std::span<const std::uint16_t>{backing}, Shape{total}, DataType::BF16, dev);
                const amiom::Tensor va = parent.view(a_off * sizeof(std::uint16_t), sa, DataType::BF16);
                const amiom::Tensor vw = parent.view(w_off * sizeof(std::uint16_t), sw, DataType::BF16);
                amiom::Tensor vout = parent.view(out_off * sizeof(std::uint16_t), sout, DataType::BF16);

                const std::size_t ws_bytes =
                    std::max<std::size_t>(linear_workspace_bytes(r, kGN, kGK, DataType::BF16), 4096u);
                amiom::Tensor ws_parent = make_guarded_workspace(ws_bytes);
                amiom::Tensor vws = ws_parent.view(kWsGuard, Shape{ws_bytes}, DataType::U8);

                amiom::ops::grouped_linear(va, vw, vout, layout, nullptr, &vws);
                const std::vector<std::uint16_t> got_backing = parent.to_vector<std::uint16_t>();
                std::vector<double> got(out_numel);
                for (std::size_t i = 0; i < out_numel; ++i) {
                    got[i] = bf16_bits_to_double(got_backing[out_off + i]);
                }
                CHECK(compute_rel_l2(got, ref) <= 1e-3);
                for (std::size_t i = 0; i < a_off; ++i) {
                    CHECK(got_backing[i] == kSentinel);
                }
                for (std::size_t i = a_off + a_numel; i < w_off; ++i) {
                    CHECK(got_backing[i] == kSentinel);
                }
                for (std::size_t i = w_off + w_numel; i < out_off; ++i) {
                    CHECK(got_backing[i] == kSentinel);
                }
                for (std::size_t i = out_off + out_numel; i < total; ++i) {
                    CHECK(got_backing[i] == kSentinel);
                }
                check_workspace_guards(ws_parent, ws_bytes);
            }
        }
    }

    TEST_CASE("amiom::ops::linear and grouped_linear capture and replay in Graph with zero alloc and untouched pad") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);

        constexpr std::size_t kM = 19;
        constexpr std::size_t kPadRows = 5;
        constexpr std::size_t kN = 23;
        constexpr std::size_t kK = 35;
        constexpr std::uint16_t kPoison = 0xDEADu;
        const double scale = 1.0 / std::sqrt(static_cast<double>(kK));

        // Linear with and without workspace (pre-warm handle before capture, matching opbench/engine flow).
        (void)dev.hipblaslt_handle();
        for (bool use_ws : {false, true}) {
            amiom::Tensor d_a = amiom::create_device_tensor(Shape{kM, kK}, DataType::BF16, dev);
            amiom::Tensor d_w = amiom::create_device_tensor(Shape{kN, kK}, DataType::BF16, dev);
            std::vector<std::uint16_t> out_init((kM + kPadRows) * kN, kPoison);
            amiom::Tensor d_out_buf = amiom::Tensor::from_vector(
                std::span<const std::uint16_t>{out_init}, Shape{kM + kPadRows, kN}, DataType::BF16, dev, &stream);
            amiom::Tensor d_out = d_out_buf.view(0u, Shape{kM, kN}, DataType::BF16);
            amiom::Tensor d_ws = amiom::create_device_tensor(
                Shape{linear_workspace_bytes(kM, kN, kK, DataType::BF16)}, DataType::U8, dev);
            stream.synchronize();

            const std::size_t alloc_base = dev.allocated_bytes();
            amiom::Graph graph(dev);
            graph.begin_capture(stream);
            amiom::ops::linear(d_a, d_w, d_out, &stream, use_ws ? &d_ws : nullptr);
            graph.end_capture(stream);
            CHECK(graph.is_captured());
            CHECK(dev.allocated_bytes() == alloc_base);

            for (int round = 1; round <= 2; ++round) {
                std::vector<std::uint16_t> ha(kM * kK);
                std::vector<std::uint16_t> hw(kN * kK);
                std::vector<double> ref_a(kM * kK);
                std::vector<double> ref_w(kN * kK);
                for (std::size_t i = 0; i < ha.size(); ++i) {
                    ha[i] = float_to_bf16_bits(sample_val(i, 30 + round, scale));
                    ref_a[i] = bf16_bits_to_double(ha[i]);
                }
                for (std::size_t i = 0; i < hw.size(); ++i) {
                    hw[i] = float_to_bf16_bits(sample_val(i, 40 + round, scale));
                    ref_w[i] = bf16_bits_to_double(hw[i]);
                }
                const std::vector<double> ref =
                    round_ref_to_dtype(linear_ref_fp64(ref_a, ref_w, kM, kN, kK), DataType::BF16);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{ha}), d_a);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{hw}), d_w);

                graph.replay(stream);
                stream.synchronize();
                CHECK(dev.allocated_bytes() == alloc_base);

                const std::vector<std::uint16_t> full_out = d_out_buf.to_vector<std::uint16_t>(&stream);
                std::vector<double> got(kM * kN);
                for (std::size_t i = 0; i < kM * kN; ++i) {
                    got[i] = bf16_bits_to_double(full_out[i]);
                }
                CHECK(compute_rel_l2(got, ref) <= 1e-3);
                for (std::size_t i = kM * kN; i < full_out.size(); ++i) {
                    CHECK(full_out[i] == kPoison);
                }
            }
        }

        // Grouped linear (RowFirst & GroupFirst, with and without workspace) repeated replay in Graph.
        for (GroupedLayout layout : {GroupedLayout::GroupFirst, GroupedLayout::RowFirst}) {
            for (bool use_ws : {false, true}) {
                constexpr std::size_t kG = 4;
                constexpr std::size_t kR = 18;
                constexpr std::size_t kGN = 32;
                constexpr std::size_t kGK = 64;
                const Shape sa = (layout == GroupedLayout::GroupFirst) ? Shape{kG, kR, kGK} : Shape{kR, kG, kGK};
                const Shape sw{kG, kGN, kGK};
                const Shape sout = (layout == GroupedLayout::GroupFirst) ? Shape{kG, kR, kGN} : Shape{kR, kG, kGN};
                const double gscale = 1.0 / std::sqrt(static_cast<double>(kGK));

                amiom::Tensor d_a = amiom::create_device_tensor(sa, DataType::BF16, dev);
                amiom::Tensor d_w = amiom::create_device_tensor(sw, DataType::BF16, dev);
                std::vector<std::uint16_t> out_init(kG * kR * kGN + 128u, kPoison);
                amiom::Tensor d_out_buf = amiom::Tensor::from_vector(
                    std::span<const std::uint16_t>{out_init}, Shape{out_init.size()}, DataType::BF16, dev, &stream);
                amiom::Tensor d_out = d_out_buf.view(0u, sout, DataType::BF16);
                amiom::Tensor d_ws = amiom::create_device_tensor(
                    Shape{linear_workspace_bytes(kR, kGN, kGK, DataType::BF16)}, DataType::U8, dev);
                stream.synchronize();

                const std::size_t alloc_base = dev.allocated_bytes();
                amiom::Graph graph(dev);
                graph.begin_capture(stream);
                amiom::ops::grouped_linear(d_a, d_w, d_out, layout, &stream, use_ws ? &d_ws : nullptr);
                graph.end_capture(stream);
                CHECK(graph.is_captured());
                CHECK(dev.allocated_bytes() == alloc_base);

                for (int round = 1; round <= 2; ++round) {
                    std::vector<std::uint16_t> ha(kG * kR * kGK);
                    std::vector<std::uint16_t> hw(kG * kGN * kGK);
                    std::vector<double> ref_a(ha.size());
                    std::vector<double> ref_w(hw.size());
                    for (std::size_t i = 0; i < ha.size(); ++i) {
                        ha[i] = float_to_bf16_bits(sample_val(i, 50 + round, gscale));
                        ref_a[i] = bf16_bits_to_double(ha[i]);
                    }
                    for (std::size_t i = 0; i < hw.size(); ++i) {
                        hw[i] = float_to_bf16_bits(sample_val(i, 60 + round, gscale));
                        ref_w[i] = bf16_bits_to_double(hw[i]);
                    }
                    const std::vector<double> ref = round_ref_to_dtype(
                        grouped_linear_ref_fp64(ref_a, ref_w, kG, kR, kGN, kGK, layout), DataType::BF16);
                    amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{ha}), d_a);
                    amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{hw}), d_w);

                    graph.replay(stream);
                    stream.synchronize();
                    CHECK(dev.allocated_bytes() == alloc_base);

                    const std::vector<std::uint16_t> full_out = d_out_buf.to_vector<std::uint16_t>(&stream);
                    std::vector<double> got(kG * kR * kGN);
                    for (std::size_t i = 0; i < got.size(); ++i) {
                        got[i] = bf16_bits_to_double(full_out[i]);
                    }
                    CHECK(compute_rel_l2(got, ref) <= 1e-3);
                    for (std::size_t i = got.size(); i < full_out.size(); ++i) {
                        CHECK(full_out[i] == kPoison);
                    }
                }
            }
        }
    }

    TEST_CASE("amiom::ops::linear surfaces invalidated capture stream directly instead of falling through to kernel") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);
        (void)dev.hipblaslt_handle();

        constexpr std::size_t kM = 19;
        constexpr std::size_t kN = 23;
        constexpr std::size_t kK = 35;
        amiom::Tensor d_a = amiom::create_device_tensor(Shape{kM, kK}, DataType::BF16, dev);
        amiom::Tensor d_w = amiom::create_device_tensor(Shape{kN, kK}, DataType::BF16, dev);
        amiom::Tensor d_out = amiom::create_device_tensor(Shape{kM, kN}, DataType::BF16, dev);
        amiom::Tensor d_ws =
            amiom::create_device_tensor(Shape{linear_workspace_bytes(kM, kN, kK, DataType::BF16)}, DataType::U8, dev);
        stream.synchronize();

        amiom::Graph graph(dev);
        graph.begin_capture(stream);
        // Trigger a capture-invalidating API call on the capturing stream.
        const hipError_t sync_err = hipStreamSynchronize(stream.raw());
        CHECK(sync_err != hipSuccess);
        (void)hipGetLastError();

        bool threw = false;
        std::string msg;
        try {
            amiom::ops::linear(d_a, d_w, d_out, &stream, &d_ws);
        } catch (const amiom::HipError& e) {
            threw = true;
            msg = e.what();
        }
        // Terminate the invalidated capture cleanly through Graph so the stream is usable again.
        graph.release();
        (void)hipGetLastError();

        REQUIRE(threw);
        // Must report capture invalidation directly with shape/op context, not mask it in linear.hip.
        CHECK(msg.find("linear.hip") == std::string::npos);
        CHECK(msg.find("execute_dense_gemm") != std::string::npos);
        CHECK(msg.find("m=19") != std::string::npos);
        CHECK(msg.find("n=23") != std::string::npos);
        CHECK(msg.find("k=35") != std::string::npos);
    }

    TEST_CASE("amiom::ops::linear skinny-M decode matches fp64 ref across M in {1,2,7,16} and unaligned views") {
        amiom::Device dev(0);
        const std::vector<LinearCase> cases = {
            LinearCase{1, 1, 1},
            LinearCase{1, 37, 259},
            LinearCase{1, 256, 5120},
            LinearCase{2, 19, 35},
            LinearCase{7, 65, 131},
            LinearCase{16, 128, 256},
        };
        for (const LinearCase& lc : cases) {
            verify_linear_case(dev, lc, DataType::F32, 1e-5);
            verify_linear_case(dev, lc, DataType::BF16, 1e-3);
            verify_linear_case(dev, lc, DataType::F16, 1e-3);
        }

        // Unaligned (2-byte offset, not 16-byte aligned) BF16 Tensor::view() with sentinel guards for M=1 and M=5.
        for (std::size_t m : {std::size_t{1}, std::size_t{5}}) {
            constexpr std::size_t kGuard = 17;  // odd element offset => 2-byte aligned, NOT 16-byte aligned
            constexpr std::size_t kN = 13;
            constexpr std::size_t kK = 41;
            const std::size_t a_off = kGuard;
            const std::size_t w_off = a_off + m * kK + kGuard;
            const std::size_t out_off = w_off + kN * kK + kGuard;
            const std::size_t total = out_off + m * kN + kGuard;
            const double scale = 1.0 / std::sqrt(static_cast<double>(kK));
            constexpr std::uint16_t kSentinel = 0xCAFEu;

            std::vector<std::uint16_t> backing(total, kSentinel);
            std::vector<double> ref_a(m * kK);
            std::vector<double> ref_w(kN * kK);
            for (std::size_t i = 0; i < m * kK; ++i) {
                backing[a_off + i] = float_to_bf16_bits(sample_val(i, 61, scale));
                ref_a[i] = bf16_bits_to_double(backing[a_off + i]);
            }
            for (std::size_t i = 0; i < kN * kK; ++i) {
                backing[w_off + i] = float_to_bf16_bits(sample_val(i, 62, scale));
                ref_w[i] = bf16_bits_to_double(backing[w_off + i]);
            }
            const std::vector<double> ref =
                round_ref_to_dtype(linear_ref_fp64(ref_a, ref_w, m, kN, kK), DataType::BF16);

            const amiom::Tensor parent =
                amiom::Tensor::from_vector(std::span<const std::uint16_t>{backing}, Shape{total}, DataType::BF16, dev);
            const amiom::Tensor va = parent.view(a_off * sizeof(std::uint16_t), Shape{m, kK}, DataType::BF16);
            const amiom::Tensor vw = parent.view(w_off * sizeof(std::uint16_t), Shape{kN, kK}, DataType::BF16);
            amiom::Tensor vout = parent.view(out_off * sizeof(std::uint16_t), Shape{m, kN}, DataType::BF16);

            amiom::ops::linear(va, vw, vout);
            const std::vector<std::uint16_t> got_backing = parent.to_vector<std::uint16_t>();
            std::vector<double> got(m * kN);
            for (std::size_t i = 0; i < m * kN; ++i) {
                got[i] = bf16_bits_to_double(got_backing[out_off + i]);
            }
            CHECK(compute_rel_l2(got, ref) <= 1e-3);
            for (std::size_t i = 0; i < kGuard; ++i) {
                CHECK(got_backing[i] == kSentinel);
                CHECK(got_backing[a_off + m * kK + i] == kSentinel);
                CHECK(got_backing[w_off + kN * kK + i] == kSentinel);
                CHECK(got_backing[out_off + m * kN + i] == kSentinel);
            }
        }
    }

    TEST_CASE("amiom::ops::grouped_linear skinny-M decode matches fp64 ref in GroupFirst and RowFirst including wo_a") {
        amiom::Device dev(0);
        for (GroupedLayout layout : {GroupedLayout::GroupFirst, GroupedLayout::RowFirst}) {
            verify_grouped_linear_case(dev, 3, 1, 37, 67, DataType::F32, layout, 1e-5);
            verify_grouped_linear_case(dev, 3, 1, 37, 67, DataType::BF16, layout, 1e-3);
            verify_grouped_linear_case(dev, 3, 7, 37, 67, DataType::BF16, layout, 1e-3);
            verify_grouped_linear_case(dev, 8, 1, 1024, 4096, DataType::BF16, layout, 1e-3);
            verify_grouped_linear_case(dev, 8, 4, 1024, 4096, DataType::BF16, layout, 1e-3);
            verify_grouped_linear_case(dev, 8, 16, 1024, 4096, DataType::BF16, layout, 1e-3);
        }
    }

    TEST_CASE("amiom::ops::grouped_linear and linear reject forbidden dtypes and invalid device tensors") {
        amiom::Device dev(0);
        for (DataType forbidden : {DataType::F8_E4M3, DataType::F8_E5M2, DataType::F16, DataType::MXFP4}) {
            const Shape a_s{2, 4, 32};
            const Shape w_s{2, 32, 32};
            const amiom::Tensor a = amiom::create_device_tensor(a_s, forbidden, dev);
            const amiom::Tensor w = amiom::create_device_tensor(w_s, forbidden, dev);
            CHECK_THROWS_AS((void)amiom::ops::grouped_linear(a, w), std::invalid_argument);
        }
        const amiom::Tensor packed_a =
            amiom::create_device_tensor(Shape{4, 8}, DataType::BF16, dev, StorageLayout::OpaquePacked);
        const amiom::Tensor w = amiom::create_device_tensor(Shape{6, 8}, DataType::BF16, dev);
        CHECK_THROWS_AS((void)amiom::ops::linear(packed_a, w), std::invalid_argument);

        // linear_fp8 device-side rejections (K % 32 != 0, bad output dtype, aliasing).
        const amiom::Tensor fa_badk = amiom::create_device_tensor(Shape{4, 48}, DataType::F8_E4M3, dev);
        const amiom::Tensor fas_badk = amiom::create_device_tensor(Shape{4, 1}, DataType::U8, dev);
        const amiom::Tensor fw_badk = amiom::create_device_tensor(Shape{32, 48}, DataType::F8_E4M3, dev);
        const amiom::Tensor fws_badk = amiom::create_device_tensor(Shape{1, 1}, DataType::U8, dev);
        CHECK_THROWS_AS(
            (void)amiom::ops::linear_fp8(fa_badk, fas_badk, fw_badk, fws_badk, DataType::BF16), std::invalid_argument);

        const amiom::Tensor fa = amiom::create_device_tensor(Shape{4, 32}, DataType::F8_E4M3, dev);
        const amiom::Tensor fas = amiom::create_device_tensor(Shape{4, 1}, DataType::U8, dev);
        const amiom::Tensor fw = amiom::create_device_tensor(Shape{32, 32}, DataType::F8_E4M3, dev);
        const amiom::Tensor fws = amiom::create_device_tensor(Shape{1, 1}, DataType::U8, dev);
        CHECK_THROWS_AS((void)amiom::ops::linear_fp8(fa, fas, fw, fws, DataType::F16), std::invalid_argument);
    }

    TEST_CASE("amiom::ops::linear_fp8 matches fp64 ref across skinny-M, WMMA, non-multiple shapes, and UE8M0 edges") {
        amiom::Device dev(0);

        auto verify_fp8 =
            [&](std::size_t m, std::size_t n, std::size_t k, DataType out_dt, int seed, bool edge_scales = false) {
                INFO("fp8 m=" << m << " n=" << n << " k=" << k << " out=" << amiom::dtype_name(out_dt));
                const std::size_t k_blocks = k / 32u;
                const std::size_t n_blocks = (n == 0u) ? 0u : ((n - 1u) / 32u + 1u);
                std::vector<std::uint8_t> ha(m * k);
                std::vector<std::uint8_t> has(m * k_blocks);
                std::vector<std::uint8_t> hw(n * k);
                std::vector<std::uint8_t> hws(n_blocks * k_blocks);

                for (std::size_t i = 0; i < ha.size(); ++i) {
                    ha[i] = sample_e4m3_code(i, seed);
                }
                for (std::size_t i = 0; i < hw.size(); ++i) {
                    hw[i] = sample_e4m3_code(i, seed + 17);
                }
                for (std::size_t i = 0; i < has.size(); ++i) {
                    if (edge_scales) {
                        constexpr std::uint8_t kEdges[] = {0u, 127u, 246u};
                        has[i] = kEdges[i % 3u];
                    } else {
                        has[i] = sample_ue8m0(i, seed + 3);
                    }
                }
                for (std::size_t i = 0; i < hws.size(); ++i) {
                    if (edge_scales) {
                        // Pair edge scales so products stay within finite BF16/F32 range (e.g. 0+246 -> 2^-8, 127+127
                        // -> 1).
                        constexpr std::uint8_t kComp[] = {246u, 127u, 0u};
                        hws[i] = kComp[i % 3u];
                    } else {
                        hws[i] = sample_ue8m0(i, seed + 5);
                    }
                }

                const std::vector<double> ref_raw = linear_fp8_ref_fp64(ha, has, hw, hws, m, n, k);
                const std::vector<double> ref = round_ref_to_dtype(ref_raw, out_dt);

                const amiom::Tensor da =
                    amiom::Tensor::from_vector(std::span<const std::uint8_t>{ha}, Shape{m, k}, DataType::F8_E4M3, dev);
                const amiom::Tensor das = amiom::Tensor::from_vector(
                    std::span<const std::uint8_t>{has}, Shape{m, k_blocks}, DataType::U8, dev);
                const amiom::Tensor dw =
                    amiom::Tensor::from_vector(std::span<const std::uint8_t>{hw}, Shape{n, k}, DataType::F8_E4M3, dev);
                const amiom::Tensor dws = amiom::Tensor::from_vector(
                    std::span<const std::uint8_t>{hws}, Shape{n_blocks, k_blocks}, DataType::U8, dev);

                auto read_out = [&](const amiom::Tensor& t) {
                    std::vector<double> out(m * n);
                    if (out_dt == DataType::F32) {
                        const auto v = t.to_vector<float>();
                        for (std::size_t i = 0; i < v.size(); ++i) {
                            out[i] = static_cast<double>(v[i]);
                        }
                    } else {
                        const auto v = t.to_vector<std::uint16_t>();
                        for (std::size_t i = 0; i < v.size(); ++i) {
                            out[i] = bf16_bits_to_double(v[i]);
                        }
                    }
                    return out;
                };

                const double tol = (out_dt == DataType::F32) ? 1e-4 : 1e-3;
                const amiom::Tensor d_alloc = amiom::ops::linear_fp8(da, das, dw, dws, out_dt);
                CHECK(d_alloc.shape() == Shape{m, n});
                CHECK(d_alloc.dtype() == out_dt);
                CHECK(compute_rel_l2(read_out(d_alloc), ref) <= tol);

                amiom::Tensor d_out = amiom::create_device_tensor(Shape{m, n}, out_dt, dev);
                if (out_dt == DataType::F32) {
                    const std::vector<float> sent(m * n, -99.5f);
                    amiom::copy_to_device(dev.compute_stream(), std::as_bytes(std::span<const float>{sent}), d_out);
                } else {
                    const std::vector<std::uint16_t> sent(m * n, float_to_bf16_bits(-99.5f));
                    amiom::copy_to_device(
                        dev.compute_stream(), std::as_bytes(std::span<const std::uint16_t>{sent}), d_out);
                }
                const std::size_t alloc_before = dev.allocated_bytes();
                amiom::ops::linear_fp8(da, das, dw, dws, d_out);
                CHECK(dev.allocated_bytes() == alloc_before);
                CHECK(compute_rel_l2(read_out(d_out), ref) <= tol);
            };

        const std::vector<LinearCase> cases = {
            LinearCase{1, 33, 32},
            LinearCase{1, 256, 256},
            LinearCase{7, 65, 96},
            LinearCase{16, 128, 128},
            LinearCase{17, 33, 32},
            LinearCase{17, 257, 96},
            LinearCase{32, 128, 256},
            LinearCase{77, 256, 256},
            LinearCase{128, 128, 128},
            LinearCase{1152, 256, 64},
            LinearCase{300, 133, 96},
            LinearCase{17, 256, 2304},
            LinearCase{0, 64, 64},
            LinearCase{17, 0, 64},
            LinearCase{17, 64, 0},
        };
        int seed = 101;
        for (const LinearCase& lc : cases) {
            verify_fp8(lc.m, lc.n, lc.k, DataType::BF16, seed++);
            verify_fp8(lc.m, lc.n, lc.k, DataType::F32, seed++);
        }

        // UE8M0 edge bytes (0, 127, 246) on both skinny-M and WMMA paths.
        verify_fp8(1, 35, 96, DataType::F32, 301, true);
        verify_fp8(5, 35, 96, DataType::BF16, 302, true);
        verify_fp8(20, 67, 96, DataType::F32, 303, true);
        verify_fp8(20, 67, 96, DataType::BF16, 304, true);
    }

    TEST_CASE("amiom::ops::linear_fp8 views with sentinel guards and zero-alloc Graph replay") {
        amiom::Device dev(0);
        amiom::Stream stream(dev);

        for (std::size_t m : {std::size_t{1}, std::size_t{20}}) {
            constexpr std::size_t kN = 37;
            constexpr std::size_t kK = 96;
            constexpr std::size_t kKb = kK / 32u;
            constexpr std::size_t kNb = (kN + 31u) / 32u;
            constexpr std::size_t kPadRows = 4;
            constexpr std::uint8_t kGuardByte = 0xA5u;
            constexpr std::uint16_t kPoison = 0xDEADu;

            // Unaligned 1-byte/17-byte view offsets inside a single U8 backing buffer for inputs.
            const std::size_t a_off = 17u;
            const std::size_t as_off = a_off + m * kK + 19u;
            const std::size_t w_off = as_off + m * kKb + 23u;
            const std::size_t ws_off = w_off + kN * kK + 13u;
            const std::size_t total_in = ws_off + kNb * kKb + 17u;

            std::vector<std::uint8_t> backing(total_in, kGuardByte);
            std::vector<std::uint8_t> ha(m * kK);
            std::vector<std::uint8_t> has(m * kKb);
            std::vector<std::uint8_t> hw(kN * kK);
            std::vector<std::uint8_t> hws(kNb * kKb);

            auto fill_round = [&](int round) {
                for (std::size_t i = 0; i < ha.size(); ++i) {
                    ha[i] = sample_e4m3_code(i, 400 + round * 10);
                    backing[a_off + i] = ha[i];
                }
                for (std::size_t i = 0; i < has.size(); ++i) {
                    has[i] = sample_ue8m0(i, 401 + round * 10);
                    backing[as_off + i] = has[i];
                }
                for (std::size_t i = 0; i < hw.size(); ++i) {
                    hw[i] = sample_e4m3_code(i, 402 + round * 10);
                    backing[w_off + i] = hw[i];
                }
                for (std::size_t i = 0; i < hws.size(); ++i) {
                    hws[i] = sample_ue8m0(i, 403 + round * 10);
                    backing[ws_off + i] = hws[i];
                }
                return round_ref_to_dtype(linear_fp8_ref_fp64(ha, has, hw, hws, m, kN, kK), DataType::BF16);
            };

            amiom::Tensor in_parent = amiom::create_device_tensor(Shape{total_in}, DataType::U8, dev);
            const amiom::Tensor va = in_parent.view(a_off, Shape{m, kK}, DataType::F8_E4M3);
            const amiom::Tensor vas = in_parent.view(as_off, Shape{m, kKb}, DataType::U8);
            const amiom::Tensor vw = in_parent.view(w_off, Shape{kN, kK}, DataType::F8_E4M3);
            const amiom::Tensor vws = in_parent.view(ws_off, Shape{kNb, kKb}, DataType::U8);

            const std::size_t out_guard = 17u;
            std::vector<std::uint16_t> out_backing(out_guard + (m + kPadRows) * kN + out_guard, kPoison);
            amiom::Tensor out_parent = amiom::Tensor::from_vector(
                std::span<const std::uint16_t>{out_backing}, Shape{out_backing.size()}, DataType::BF16, dev, &stream);
            amiom::Tensor vout = out_parent.view(out_guard * sizeof(std::uint16_t), Shape{m, kN}, DataType::BF16);
            stream.synchronize();

            const std::size_t alloc_base = dev.allocated_bytes();
            amiom::Graph graph(dev);
            graph.begin_capture(stream);
            amiom::ops::linear_fp8(va, vas, vw, vws, vout, &stream);
            graph.end_capture(stream);
            CHECK(graph.is_captured());
            CHECK(dev.allocated_bytes() == alloc_base);

            for (int round = 1; round <= 2; ++round) {
                const std::vector<double> ref = fill_round(round);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint8_t>{backing}), in_parent);
                graph.replay(stream);
                stream.synchronize();
                CHECK(dev.allocated_bytes() == alloc_base);

                const std::vector<std::uint16_t> got_full = out_parent.to_vector<std::uint16_t>(&stream);
                std::vector<double> got(m * kN);
                for (std::size_t i = 0; i < m * kN; ++i) {
                    got[i] = bf16_bits_to_double(got_full[out_guard + i]);
                }
                CHECK(compute_rel_l2(got, ref) <= 1e-3);
                for (std::size_t i = 0; i < out_guard; ++i) {
                    CHECK(got_full[i] == kPoison);
                    CHECK(got_full[out_guard + (m + kPadRows) * kN + i] == kPoison);
                }
                for (std::size_t i = out_guard + m * kN; i < out_guard + (m + kPadRows) * kN; ++i) {
                    CHECK(got_full[i] == kPoison);
                }
            }
        }
    }

}  // TEST_SUITE("device")

namespace {

struct LocalSafetensors {
    struct Entry {
        std::string dtype;
        std::vector<std::size_t> shape;
        std::size_t begin = 0;
        std::size_t end = 0;
    };

    std::vector<std::byte> bytes;
    std::size_t data_offset = 0;
    std::map<std::string, Entry> tensors;

    static LocalSafetensors load(const std::filesystem::path& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            throw std::runtime_error("cannot open safetensors file: " + path.string());
        }
        const std::streamsize size = f.tellg();
        if (size < 8) {
            throw std::runtime_error("safetensors file too small: " + path.string());
        }
        LocalSafetensors st;
        st.bytes.resize(static_cast<std::size_t>(size));
        f.seekg(0, std::ios::beg);
        if (!f.read(reinterpret_cast<char*>(st.bytes.data()), size)) {
            throw std::runtime_error("failed reading safetensors file: " + path.string());
        }
        std::uint64_t header_len = 0;
        for (int i = 7; i >= 0; --i) {
            header_len = (header_len << 8) | std::to_integer<std::uint64_t>(st.bytes[static_cast<std::size_t>(i)]);
        }
        if (header_len > st.bytes.size() - 8u) {
            throw std::runtime_error("invalid safetensors header length: " + path.string());
        }
        st.data_offset = 8u + static_cast<std::size_t>(header_len);
        const auto* hdr = reinterpret_cast<const char*>(st.bytes.data() + 8u);
        const auto j = nlohmann::json::parse(hdr, hdr + header_len);
        for (const auto& [name, obj] : j.items()) {
            if (name == "__metadata__") {
                continue;
            }
            Entry e;
            e.dtype = obj.at("dtype").get<std::string>();
            for (const auto& d : obj.at("shape")) {
                e.shape.push_back(d.get<std::size_t>());
            }
            e.begin = obj.at("data_offsets").at(0).get<std::size_t>();
            e.end = obj.at("data_offsets").at(1).get<std::size_t>();
            if (e.begin > e.end || st.data_offset + e.end > st.bytes.size()) {
                throw std::runtime_error("invalid data_offsets for tensor " + name);
            }
            st.tensors.emplace(name, std::move(e));
        }
        return st;
    }

    template <typename T>
    std::span<const T> span(const std::string& name) const {
        const Entry& e = tensors.at(name);
        const std::size_t nbytes = e.end - e.begin;
        if (nbytes % sizeof(T) != 0u) {
            throw std::runtime_error("tensor byte size not divisible by element size: " + name);
        }
        return {reinterpret_cast<const T*>(bytes.data() + data_offset + e.begin), nbytes / sizeof(T)};
    }
};

}  // namespace

TEST_SUITE("golden") {
    TEST_CASE("amiom::ops::linear_fp8 matches all 8 golden fp8_gemm safetensors cases within rel. L2 <= 1e-3") {
        const char* data_dir_env = std::getenv("AMIOM_DATA_DIR");
        REQUIRE(data_dir_env != nullptr);
        const std::filesystem::path gemm_dir = std::filesystem::path(data_dir_env) / "refdata" / "kernels" / "gemm";
        REQUIRE(std::filesystem::exists(gemm_dir));

        std::vector<std::filesystem::path> files;
        for (const auto& entry : std::filesystem::directory_iterator(gemm_dir)) {
            if (!entry.is_regular_file()) {
                continue;
            }
            const std::string fname = entry.path().filename().string();
            if (fname.starts_with("fp8_gemm_") && fname.ends_with(".safetensors")) {
                files.push_back(entry.path());
            }
        }
        std::sort(files.begin(), files.end());
        REQUIRE(files.size() == 8u);

        amiom::Device dev(0);
        for (const std::filesystem::path& file : files) {
            INFO("golden file: " << file.filename().string());
            const LocalSafetensors st = LocalSafetensors::load(file);
            const auto& a_e = st.tensors.at("a");
            const auto& as_e = st.tensors.at("a_s");
            const auto& b_e = st.tensors.at("b");
            const auto& bs_e = st.tensors.at("b_s");
            const auto& c_e = st.tensors.at("c");
            REQUIRE(a_e.shape.size() == 2u);
            REQUIRE(b_e.shape.size() == 2u);
            REQUIRE(c_e.shape.size() == 2u);
            const std::size_t m = a_e.shape[0];
            const std::size_t k = a_e.shape[1];
            const std::size_t n = b_e.shape[0];
            REQUIRE(b_e.shape[1] == k);
            REQUIRE(c_e.shape[0] == m);
            REQUIRE(c_e.shape[1] == n);

            const amiom::Tensor da =
                amiom::Tensor::from_vector(st.span<std::uint8_t>("a"), Shape{m, k}, DataType::F8_E4M3, dev);
            const amiom::Tensor das = amiom::Tensor::from_vector(
                st.span<std::uint8_t>("a_s"), Shape{as_e.shape[0], as_e.shape[1]}, DataType::U8, dev);
            const amiom::Tensor dw =
                amiom::Tensor::from_vector(st.span<std::uint8_t>("b"), Shape{n, k}, DataType::F8_E4M3, dev);
            const amiom::Tensor dws = amiom::Tensor::from_vector(
                st.span<std::uint8_t>("b_s"), Shape{bs_e.shape[0], bs_e.shape[1]}, DataType::U8, dev);

            const auto ref_u16 = st.span<std::uint16_t>("c");
            std::vector<double> ref(ref_u16.size());
            for (std::size_t i = 0; i < ref_u16.size(); ++i) {
                ref[i] = bf16_bits_to_double(ref_u16[i]);
            }

            const amiom::Tensor d_out = amiom::ops::linear_fp8(da, das, dw, dws, DataType::BF16);
            const std::vector<std::uint16_t> got_u16 = d_out.to_vector<std::uint16_t>();
            std::vector<double> got(got_u16.size());
            for (std::size_t i = 0; i < got_u16.size(); ++i) {
                got[i] = bf16_bits_to_double(got_u16[i]);
            }
            const double rel_l2 = compute_rel_l2(got, ref);
            INFO("rel_l2=" << rel_l2);
            CHECK(rel_l2 <= 1e-3);
        }
    }
}  // TEST_SUITE("golden")
