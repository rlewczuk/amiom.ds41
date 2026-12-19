// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::uint32_t kMhcBlockSize = 256u;
inline constexpr std::size_t kMhcPrefillRowThreshold = 16u;
inline constexpr std::uint32_t kMhcSinkhornRowsPerBlock = 16u;
inline constexpr std::uint32_t kMaxMhcGridDim = 65535u;
inline constexpr std::size_t kHcScaleDim = 3u;

struct MhcTensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
    const Shape* shape = nullptr;
    DataType dtype = DataType::F32;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

struct HcMixesDims {
    std::size_t rows = 0;
    std::size_t dim = 0;

    [[nodiscard]] bool operator==(const HcMixesDims&) const = default;
};

struct HcSplitDims {
    std::size_t rows = 0;

    [[nodiscard]] bool operator==(const HcSplitDims&) const = default;
};

struct HcPreDims {
    std::size_t rows = 0;
    std::size_t dim = 0;

    [[nodiscard]] bool operator==(const HcPreDims&) const = default;
};

struct HcPostDims {
    std::size_t rows = 0;
    std::size_t dim = 0;

    [[nodiscard]] bool operator==(const HcPostDims&) const = default;
};

struct HcMixesLaunchConfig {
    std::uint32_t grid_x = 0;
    std::uint32_t grid_y = 0;
    std::uint32_t block_x = 0;
    bool use_prefill = false;
    bool use_nontemporal_fn = false;

    [[nodiscard]] bool operator==(const HcMixesLaunchConfig&) const = default;
};

struct HcSinkhornLaunchConfig {
    std::uint32_t grid_x = 0;
    std::uint32_t block_x = 0;

    [[nodiscard]] bool operator==(const HcSinkhornLaunchConfig&) const = default;
};

struct HcStreamLaunchConfig {
    std::uint32_t grid_x = 0;
    std::uint32_t grid_y = 0;
    std::uint32_t block_x = 0;
    bool vectorized = false;

    [[nodiscard]] bool operator==(const HcStreamLaunchConfig&) const = default;
};

[[nodiscard]] HcMixesDims validate_hc_mixes_inputs(
    const MhcTensorMeta& streams,
    const MhcTensorMeta& fn,
    const MhcTensorMeta* out,
    float norm_eps,
    const void* stream_device);

[[nodiscard]] HcSplitDims validate_hc_split_sinkhorn_inputs(
    const MhcTensorMeta& mixes,
    const MhcTensorMeta& hc_scale,
    const MhcTensorMeta& hc_base,
    const MhcTensorMeta* pre_out,
    const MhcTensorMeta* post_out,
    const MhcTensorMeta* comb_out,
    int sinkhorn_iters,
    float eps,
    const void* stream_device);

[[nodiscard]] HcPreDims validate_hc_pre_inputs(
    const MhcTensorMeta& streams, const MhcTensorMeta& pre, const MhcTensorMeta* out, const void* stream_device);

[[nodiscard]] HcPostDims validate_hc_post_inputs(
    const MhcTensorMeta& x,
    const MhcTensorMeta& residual,
    const MhcTensorMeta& post,
    const MhcTensorMeta& comb,
    const MhcTensorMeta* out,
    const void* stream_device);

[[nodiscard]] HcMixesLaunchConfig compute_hc_mixes_launch_config(std::size_t rows, std::size_t dim);

[[nodiscard]] HcSinkhornLaunchConfig compute_hc_sinkhorn_launch_config(std::size_t rows);

[[nodiscard]] HcStreamLaunchConfig compute_hc_pre_launch_config(
    std::size_t rows, std::size_t dim, bool vectorized = true);

[[nodiscard]] HcStreamLaunchConfig compute_hc_post_launch_config(
    std::size_t rows, std::size_t dim, bool vectorized = true);

void launch_hc_mixes_kernel(
    const float* streams,
    const float* fn,
    float* out,
    std::size_t rows,
    std::size_t dim,
    float norm_eps,
    HcMixesLaunchConfig config,
    hipStream_t stream);

void launch_hc_split_sinkhorn_kernel(
    const float* mixes,
    const float* hc_scale,
    const float* hc_base,
    float* pre_out,
    float* post_out,
    float* comb_out,
    std::size_t rows,
    int sinkhorn_iters,
    float eps,
    HcSinkhornLaunchConfig config,
    hipStream_t stream);

void launch_hc_pre_kernel(
    const float* streams,
    const float* pre,
    float* out,
    std::size_t rows,
    std::size_t dim,
    HcStreamLaunchConfig config,
    hipStream_t stream);

void launch_hc_post_kernel(
    const void* x,
    DataType x_dtype,
    const float* residual,
    const float* post,
    const float* comb,
    float* out,
    std::size_t rows,
    std::size_t dim,
    HcStreamLaunchConfig config,
    hipStream_t stream);

}  // namespace amiom::ops::detail
