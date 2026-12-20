// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

#include "amiom/dtype.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

inline constexpr std::size_t kIndexNumHeads = 32;
inline constexpr std::size_t kIndexHeadDim = 128;
inline constexpr std::size_t kIndexerKFp4RowBytes = 68;
inline constexpr std::size_t kIndexCandidateBlockSize = 8;

struct IndexerScoreOptions {
    float weight_scale = 1.0f;
    std::size_t compress_ratio = 1;
    std::size_t block_size = kIndexCandidateBlockSize;
    const Tensor* pos = nullptr;
    const Tensor* k_len = nullptr;
    const Tensor* k_start = nullptr;
    const Tensor* candidate_mask = nullptr;
    Tensor* block_max_out = nullptr;
};

[[nodiscard]] Tensor indexer_score(
    const Tensor& q,
    const Tensor& weights,
    const Tensor& k,
    std::size_t out_cols,
    DataType out_dtype = DataType::F32,
    const IndexerScoreOptions& opts = {},
    Stream* stream = nullptr);

void indexer_score(
    const Tensor& q,
    const Tensor& weights,
    const Tensor& k,
    Tensor& out,
    const IndexerScoreOptions& opts = {},
    Stream* stream = nullptr);

}  // namespace amiom::ops
