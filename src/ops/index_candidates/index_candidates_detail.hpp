// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::uint32_t kSelectBlockSize = 512u;
inline constexpr std::uint32_t kSelectKeyCacheCap = 4096u;
inline constexpr std::uint32_t kFillNeg1BlockSize = 256u;
inline constexpr std::uint32_t kMaskBlockSize = 256u;
inline constexpr std::uint32_t kMaxCandidateGridX = 65535u;
inline constexpr std::uint32_t kMaxCandidateGridY = 65535u;

struct IndexCandidateTensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0u;
    std::size_t byte_size = 0u;
    const Shape* shape = nullptr;
    DataType dtype = DataType::F32;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

struct SelectCandidateDims {
    std::size_t rows = 0u;
    std::size_t width = 0u;
    std::size_t num_blocks = 0u;
    std::size_t mask_words = 0u;
    std::size_t block_size = 0u;
    std::size_t topk_blocks = 0u;
    bool scores_are_block_max = false;

    [[nodiscard]] bool operator==(const SelectCandidateDims&) const = default;
};

struct ApplyMaskDims {
    std::size_t rows = 0u;
    std::size_t width = 0u;
    std::size_t num_blocks = 0u;
    std::size_t mask_words = 0u;
    std::size_t block_size = 0u;

    [[nodiscard]] bool operator==(const ApplyMaskDims&) const = default;
};

enum class SelectKernelPath : std::uint8_t {
    Noop = 0,
    FillNeg1Only = 1,
    Fast = 2,
    Radix = 3,
};

struct SelectLaunchConfig {
    SelectKernelPath path = SelectKernelPath::Noop;
    std::uint32_t grid_x = 0u;
    std::uint32_t block_x = 0u;
    bool use_nontemporal = false;
    bool use_lds_cache = false;

    [[nodiscard]] bool operator==(const SelectLaunchConfig&) const = default;
};

struct MaskLaunchConfig {
    std::uint32_t grid_x = 0u;
    std::uint32_t grid_y = 0u;
    std::uint32_t block_x = 0u;
    bool use_nontemporal = false;

    [[nodiscard]] bool operator==(const MaskLaunchConfig&) const = default;
};

[[nodiscard]] std::size_t compute_num_blocks(std::size_t width, std::size_t block_size, bool scores_are_block_max);

[[nodiscard]] std::size_t compute_mask_words(std::size_t num_blocks) noexcept;

[[nodiscard]] SelectCandidateDims validate_select_candidate_blocks_inputs(
    const IndexCandidateTensorMeta& scores,
    const IndexCandidateTensorMeta& compress_lens,
    const IndexCandidateTensorMeta* mask_out,
    const IndexCandidateTensorMeta* top_blocks_out,
    std::size_t block_size,
    std::size_t topk_blocks,
    bool scores_are_block_max,
    const void* stream_device);

[[nodiscard]] ApplyMaskDims validate_apply_candidate_mask_inputs(
    const IndexCandidateTensorMeta& scores,
    const IndexCandidateTensorMeta& candidate_mask,
    const IndexCandidateTensorMeta* out,
    std::size_t block_size,
    const void* stream_device);

[[nodiscard]] SelectLaunchConfig compute_select_launch_config(
    std::size_t rows, std::size_t num_blocks, std::size_t topk_blocks, bool has_top_blocks_out);

[[nodiscard]] MaskLaunchConfig compute_mask_launch_config(
    std::size_t rows, std::size_t width, DataType dtype, std::size_t block_size);

void launch_select_candidate_blocks_kernel(
    const void* scores,
    const std::int32_t* compress_lens,
    std::uint32_t* mask_out,
    std::int32_t* top_blocks_out,
    const SelectCandidateDims& dims,
    DataType scores_dtype,
    SelectLaunchConfig config,
    hipStream_t stream);

void launch_apply_candidate_mask_kernel(
    const void* scores,
    const std::uint32_t* candidate_mask,
    void* out,
    const ApplyMaskDims& dims,
    DataType scores_dtype,
    MaskLaunchConfig config,
    hipStream_t stream);

}  // namespace amiom::ops::detail
