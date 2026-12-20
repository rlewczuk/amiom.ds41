// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "amiom/device.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

constexpr std::size_t kDefaultIndexTopk = 512;
constexpr std::size_t kDefaultWindowSize = 128;
constexpr std::size_t kDefaultTopkBlockSize = 8;

struct TopkOptions {
    std::int32_t window_offset = 0;                  // added to every emitted valid index
    std::size_t block_size = kDefaultTopkBlockSize;  // block size B for candidate_mask
    const Tensor* compress_lens = nullptr;           // optional I32 [M]: per-row valid column limit
    const Tensor* candidate_mask = nullptr;          // optional U32 [M, ceil(ceil(C / B) / 32)]
};

// Scratch bytes required for 2-stage split-K index_topk (0 when single-CTA is used).
[[nodiscard]] std::size_t index_topk_scratch_bytes(
    std::size_t rows, std::size_t cols, std::size_t k = kDefaultIndexTopk);

// Allocating overload: scores [M, C] (F32/BF16) -> out [M, k] (I32).
[[nodiscard]] Tensor index_topk(
    const Tensor& scores, std::size_t k = kDefaultIndexTopk, const TopkOptions& opts = {}, Stream* stream = nullptr);

// Graph-safe preallocated overload: zero device allocations.
// Uses single-CTA radix select when scratch == nullptr; uses 2-stage split-K when scratch != nullptr and C > 8192.
void index_topk(
    const Tensor& scores,
    Tensor& out,
    const TopkOptions& opts = {},
    Tensor* scratch = nullptr,
    Stream* stream = nullptr);

// Allocating SWA window index generator: returns I32 [bsz, seqlen, win_cols].
[[nodiscard]] Tensor window_topk_idxs(
    Device& device,
    std::size_t window_size,
    std::size_t bsz,
    std::size_t seqlen,
    std::size_t start_pos,
    Stream* stream = nullptr);

// Graph-safe preallocated SWA window index generator: writes I32 [bsz, seqlen, win_cols] into out.
void window_topk_idxs(
    std::size_t window_size, std::size_t seqlen, std::size_t start_pos, Tensor& out, Stream* stream = nullptr);

}  // namespace amiom::ops
