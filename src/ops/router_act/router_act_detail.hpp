// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::size_t kRouterMaxExperts = 512u;
inline constexpr std::int32_t kRouterMaxTopK = 32;
inline constexpr std::uint32_t kRouterActBlockSize = 256u;
inline constexpr std::uint32_t kRouterSelectBlockSize = 128u;
inline constexpr std::uint32_t kRouterSelectRowsPerBlock = 4u;
inline constexpr std::uint32_t kRouterMaxGridDim = 65535u;
inline constexpr std::size_t kRouterActTileD = 1024u;

struct RouterTensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
    const Shape* shape = nullptr;
    DataType dtype = DataType::F32;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

struct RouterValidationParams {
    std::int32_t top_k = 6;
    float route_scale = 1.5f;
    float gate_temp = 1.0f;
    float norm_eps = 1e-20f;
    bool norm_topk_prob = true;
};

struct RouterActDims {
    std::size_t rows = 0;
    std::size_t experts = 0;
    std::size_t dim = 0;
    std::int32_t top_k = 0;

    [[nodiscard]] bool operator==(const RouterActDims&) const = default;
};

struct RouterSelectDims {
    std::size_t rows = 0;
    std::size_t experts = 0;
    std::int32_t top_k = 0;

    [[nodiscard]] bool operator==(const RouterSelectDims&) const = default;
};

struct RouterActLaunchConfig {
    std::uint32_t grid_x = 0;
    std::uint32_t block_x = 0;
    std::uint32_t own = 0;
    bool use_nontemporal_w = false;

    [[nodiscard]] bool operator==(const RouterActLaunchConfig&) const = default;
};

struct RouterSelectLaunchConfig {
    std::uint32_t grid_x = 0;
    std::uint32_t block_x = 0;
    std::uint32_t own = 0;

    [[nodiscard]] bool operator==(const RouterSelectLaunchConfig&) const = default;
};

[[nodiscard]] RouterActDims validate_router_act_inputs(
    const RouterTensorMeta& x,
    const RouterTensorMeta& w_gate,
    const RouterTensorMeta& bias,
    const RouterValidationParams& params,
    const RouterTensorMeta* norm_weight,
    const RouterTensorMeta* bias_vl,
    const RouterTensorMeta* image_mask,
    const RouterTensorMeta* picks,
    const RouterTensorMeta* weights,
    const void* stream_device);

[[nodiscard]] RouterSelectDims validate_router_select_inputs(
    const RouterTensorMeta& logits,
    const RouterTensorMeta& bias,
    const RouterValidationParams& params,
    const RouterTensorMeta* norm_weight,
    const RouterTensorMeta* bias_vl,
    const RouterTensorMeta* image_mask,
    const RouterTensorMeta* picks,
    const RouterTensorMeta* weights,
    const void* stream_device);

[[nodiscard]] RouterActLaunchConfig compute_router_act_launch_config(
    std::size_t rows, std::size_t experts, std::size_t dim);

[[nodiscard]] RouterSelectLaunchConfig compute_router_select_launch_config(std::size_t rows, std::size_t experts);

void launch_router_act_kernel(
    const void* x,
    DataType x_dtype,
    const void* w_gate,
    DataType w_gate_dtype,
    const float* bias,
    const void* norm_weight,
    DataType norm_weight_dtype,
    const float* bias_vl,
    const void* image_mask,
    DataType image_mask_dtype,
    std::int32_t* picks,
    float* weights,
    std::size_t rows,
    std::size_t experts,
    std::size_t dim,
    std::int32_t top_k,
    float route_scale,
    float gate_temp,
    float norm_eps,
    bool norm_topk_prob,
    RouterActLaunchConfig config,
    hipStream_t stream);

void launch_router_select_kernel(
    const float* logits,
    const float* bias,
    const float* bias_vl,
    const void* image_mask,
    DataType image_mask_dtype,
    std::int32_t* picks,
    float* weights,
    std::size_t rows,
    std::size_t experts,
    std::int32_t top_k,
    float route_scale,
    float gate_temp,
    bool norm_topk_prob,
    RouterSelectLaunchConfig config,
    hipStream_t stream);

}  // namespace amiom::ops::detail
