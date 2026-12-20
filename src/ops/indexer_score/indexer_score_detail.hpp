// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/indexer_score.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::uint32_t kIndexerDecodeWaves = 4u;
inline constexpr std::uint32_t kIndexerDecodeThreads = kIndexerDecodeWaves * 32u;
inline constexpr std::uint32_t kIndexerDecodeColsPerCta = 64u;

inline constexpr std::uint32_t kIndexerPrefillWaves = 8u;
inline constexpr std::uint32_t kIndexerPrefillThreads = kIndexerPrefillWaves * 32u;
inline constexpr std::uint32_t kIndexerPrefillRowsPerCta = 8u;
inline constexpr std::uint32_t kIndexerPrefillColsPerCta = 128u;

inline constexpr std::size_t kIndexerDecodeMaxM = 8u;
inline constexpr std::uint32_t kMaxIndexerGridX = 65535u;
inline constexpr std::uint32_t kMaxIndexerGridY = 65535u;

enum class IndexerKernelKind : std::uint8_t {
    Empty,
    Decode,
    Prefill,
};

enum class IndexerKeyKind : std::uint8_t {
    Fp4E8m0,
    Bf16,
};

struct IndexerScoreTensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
    const Shape* shape = nullptr;
    DataType dtype = DataType::BF16;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

struct IndexerScoreOptionsMeta {
    float weight_scale = 1.0f;
    std::size_t compress_ratio = 1;
    std::size_t block_size = kIndexCandidateBlockSize;
    const IndexerScoreTensorMeta* pos = nullptr;
    const IndexerScoreTensorMeta* k_len = nullptr;
    const IndexerScoreTensorMeta* k_start = nullptr;
    const IndexerScoreTensorMeta* candidate_mask = nullptr;
    const IndexerScoreTensorMeta* block_max_out = nullptr;
};

struct IndexerScoreSpec {
    std::size_t rows = 0;
    std::size_t out_cols = 0;
    std::size_t k_total = 0;
    std::size_t num_blocks = 0;
    std::size_t mask_words = 0;
    std::size_t compress_ratio = 1;
    std::size_t block_size = kIndexCandidateBlockSize;
    float weight_scale = 1.0f;
    IndexerKeyKind key_kind = IndexerKeyKind::Fp4E8m0;
    DataType weights_dtype = DataType::F32;
    DataType out_dtype = DataType::F32;
    bool use_pos = false;
    bool use_k_len = false;
    bool use_k_start = false;
    bool use_candidate_mask = false;
    bool use_block_max_out = false;
};

struct IndexerScoreLaunchConfig {
    IndexerKernelKind kind = IndexerKernelKind::Empty;
    std::uint32_t grid_x = 0;
    std::uint32_t grid_y = 0;
    std::uint32_t block_x = 0;
    bool use_nt_k = false;
    bool fast_block_max = false;

    [[nodiscard]] bool operator==(const IndexerScoreLaunchConfig&) const = default;
};

struct IndexerScoreKernelArgs {
    const void* q = nullptr;
    const void* weights = nullptr;
    const void* k = nullptr;
    const std::int32_t* pos = nullptr;
    const std::int32_t* k_len = nullptr;
    const std::int32_t* k_start = nullptr;
    const std::uint32_t* candidate_mask = nullptr;
    void* out = nullptr;
    float* block_max_out = nullptr;
    std::size_t rows = 0;
    std::size_t out_cols = 0;
    std::size_t k_total = 0;
    std::size_t num_blocks = 0;
    std::size_t mask_words = 0;
    std::size_t compress_ratio = 1;
    std::size_t block_size = kIndexCandidateBlockSize;
    float weight_scale = 1.0f;
    IndexerKeyKind key_kind = IndexerKeyKind::Fp4E8m0;
    DataType weights_dtype = DataType::F32;
    DataType out_dtype = DataType::F32;
};

[[nodiscard]] std::size_t compute_indexer_num_blocks(std::size_t out_cols, std::size_t block_size);

[[nodiscard]] std::size_t compute_indexer_mask_words(std::size_t num_blocks) noexcept;

[[nodiscard]] IndexerScoreLaunchConfig compute_indexer_score_launch_config(
    std::size_t rows, std::size_t out_cols, std::size_t block_size, bool has_block_max_out);

[[nodiscard]] IndexerScoreSpec validate_indexer_score_inputs(
    const IndexerScoreTensorMeta& q,
    const IndexerScoreTensorMeta& weights,
    const IndexerScoreTensorMeta& k,
    std::size_t out_cols,
    DataType out_dtype,
    const IndexerScoreTensorMeta* out,
    const IndexerScoreOptionsMeta& opts,
    const void* stream_device);

void launch_indexer_score_kernel(
    const IndexerScoreKernelArgs& args, IndexerScoreLaunchConfig config, hipStream_t stream);

}  // namespace amiom::ops::detail
