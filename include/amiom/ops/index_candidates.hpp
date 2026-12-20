// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

inline constexpr std::size_t kDefaultCandidateBlockSize = 8u;
inline constexpr std::size_t kDefaultCandidateTopkBlocks = 2048u;

struct IndexCandidateOptions {
    std::size_t block_size = kDefaultCandidateBlockSize;    // B >= 1 (DS4.1: 8)
    std::size_t topk_blocks = kDefaultCandidateTopkBlocks;  // K_B >= 1 (DS4.1: 2048)
    Tensor* top_blocks_out = nullptr;                       // optional I32 [M, K_B] (-1 padded, ascending)
    bool scores_are_block_max = false;                      // true: scores is F32 [M, num_blocks]
};

// Allocating overload: selects top-K_B candidate blocks per row and emits compact U32 [M, ceil(num_blocks / 32)] mask.
[[nodiscard]] Tensor select_candidate_blocks(
    const Tensor& scores,
    const Tensor& compress_lens,
    const IndexCandidateOptions& opts = {},
    Stream* stream = nullptr);

// Graph-safe preallocated overload: zero device allocations.
void select_candidate_blocks(
    const Tensor& scores,
    const Tensor& compress_lens,
    Tensor& mask_out,
    const IndexCandidateOptions& opts = {},
    Stream* stream = nullptr);

// Allocating overload: masks scores [M, C] with candidate_mask U32 [M, ceil(ceil(C / B) / 32)], writing -inf where 0.
[[nodiscard]] Tensor apply_candidate_mask(
    const Tensor& scores,
    const Tensor& candidate_mask,
    std::size_t block_size = kDefaultCandidateBlockSize,
    Stream* stream = nullptr);

// Graph-safe preallocated overload: zero device allocations; out may alias scores only at identical address and dtype.
void apply_candidate_mask(
    const Tensor& scores,
    const Tensor& candidate_mask,
    Tensor& out,
    std::size_t block_size = kDefaultCandidateBlockSize,
    Stream* stream = nullptr);

}  // namespace amiom::ops
