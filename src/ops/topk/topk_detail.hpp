// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/topk.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::uint32_t kTopkThreads = 1024u;
inline constexpr std::uint32_t kTopkElemsPerThread = 8u;
inline constexpr std::uint32_t kTopkChunkCols = kTopkThreads * kTopkElemsPerThread;  // 8192
inline constexpr std::size_t kTopkSplitThreshold = kTopkChunkCols;                   // 8192
inline constexpr std::size_t kTopkScratchAlign = 16u;
inline constexpr std::uint32_t kMaxTopkGridRows = 65535u;
inline constexpr std::uint32_t kMaxTopkGridSplits = 65535u;
inline constexpr std::uint32_t kWindowTopkThreads = 256u;

struct TopkTensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
    const Shape* shape = nullptr;
    DataType dtype = DataType::F32;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

struct IndexTopkPlan {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t k = 0;
    bool use_split_k = false;
    std::size_t num_splits = 0;
    std::size_t split_cols = 0;
    std::size_t cand_bytes = 0;
    std::size_t counts_offset = 0;
    std::size_t counts_bytes = 0;
    std::size_t scratch_bytes = 0;
    std::uint32_t single_grid_x = 0;
    std::uint32_t split1_grid_x = 0;
    std::uint32_t split1_grid_y = 0;
    std::uint32_t split2_grid_x = 0;
    bool use_nontemporal = false;

    [[nodiscard]] bool operator==(const IndexTopkPlan&) const = default;
};

struct IndexTopkValidated {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t k = 0;
    std::size_t block_size = kDefaultTopkBlockSize;
    std::size_t mask_words = 0;
    bool use_split_k = false;
    IndexTopkPlan plan{};

    [[nodiscard]] bool operator==(const IndexTopkValidated&) const = default;
};

struct WindowTopkValidated {
    std::size_t bsz = 0;
    std::size_t seqlen = 0;
    std::size_t win_cols = 0;
    std::size_t window_size = 0;
    std::size_t start_pos = 0;
    std::uint32_t grid_x = 0;
    std::uint32_t block_x = 0;

    [[nodiscard]] bool operator==(const WindowTopkValidated&) const = default;
};

[[nodiscard]] IndexTopkPlan compute_index_topk_plan(std::size_t rows, std::size_t cols, std::size_t k);

[[nodiscard]] IndexTopkValidated validate_index_topk_inputs(
    const TopkTensorMeta& scores,
    const TopkTensorMeta* out,
    std::size_t k_arg,
    std::size_t block_size,
    const TopkTensorMeta* compress_lens,
    const TopkTensorMeta* candidate_mask,
    const TopkTensorMeta* scratch,
    const void* stream_device);

[[nodiscard]] WindowTopkValidated validate_window_topk_inputs(
    std::size_t window_size,
    std::size_t bsz,
    std::size_t seqlen,
    std::size_t start_pos,
    const void* target_device,
    const TopkTensorMeta* out,
    const void* stream_device);

void launch_index_topk_single_cta_kernel(
    const void* scores,
    const std::int32_t* compress_lens,
    const std::uint32_t* candidate_mask,
    std::int32_t* out,
    std::size_t rows,
    std::size_t cols,
    std::size_t k,
    std::int32_t window_offset,
    std::size_t block_size,
    std::size_t mask_words,
    DataType dtype,
    std::uint32_t grid_x,
    bool use_nontemporal,
    hipStream_t stream);

void launch_index_topk_split_k_kernels(
    const void* scores,
    const std::int32_t* compress_lens,
    const std::uint32_t* candidate_mask,
    std::uint64_t* cand_buf,
    std::uint32_t* counts_buf,
    std::int32_t* out,
    std::size_t rows,
    std::size_t cols,
    std::size_t k,
    std::int32_t window_offset,
    std::size_t block_size,
    std::size_t mask_words,
    DataType dtype,
    const IndexTopkPlan& plan,
    hipStream_t stream);

void launch_window_topk_idxs_kernel(
    std::int32_t* out,
    std::size_t bsz,
    std::size_t seqlen,
    std::size_t win_cols,
    std::size_t window_size,
    std::size_t start_pos,
    std::uint32_t grid_x,
    std::uint32_t block_x,
    hipStream_t stream);

}  // namespace amiom::ops::detail
