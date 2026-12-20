// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/sparse_attn.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::uint32_t kSparseAttnDecodeThreads = 256u;
inline constexpr std::uint32_t kSparseAttnDecodeHeadsPerBlock = 8u;
inline constexpr std::uint32_t kSparseAttnDecodeTileRows = 32u;

inline constexpr std::uint32_t kSparseAttnPrefillThreads = 128u;
inline constexpr std::uint32_t kSparseAttnPrefillHeadsPerBlock = 16u;
inline constexpr std::uint32_t kSparseAttnPrefillTileRows = 16u;

inline constexpr std::size_t kSparseAttnMinSlotsPerSplit = 64u;
inline constexpr std::uint32_t kSparseAttnMaxDecodeSplits = 16u;
inline constexpr std::size_t kSparseAttnTargetDecodeCtas = 64u;

inline constexpr std::size_t kSparseAttnPartialFloats = kSparseAttnHeadDim + 4u;  // acc[512], m, l, pad[2]
inline constexpr std::size_t kSparseAttnPartialBytes = kSparseAttnPartialFloats * sizeof(float);  // 2064 B (16 B align)

inline constexpr std::uint32_t kSparseAttnMaxGridY = 65535u;
inline constexpr std::uint32_t kSparseAttnMaxGridZ = 65535u;

[[nodiscard]] constexpr std::size_t kv_encoding_row_bytes(KvEncoding encoding) noexcept {
    switch (encoding) {
        case KvEncoding::Bf16: return kSparseAttnHeadDim * 2u;
        case KvEncoding::Fp4E4m3: return kKvFp4E4m3RowBytes;
        case KvEncoding::Fp8E8m0: return kKvFp8E8m0RowBytes;
    }
    return 0u;
}

struct SparseAttnTensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
    const Shape* shape = nullptr;
    DataType dtype = DataType::BF16;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

struct SparseAttnValidatedSpec {
    std::size_t batch_size = 0;
    std::size_t query_rows = 0;
    std::size_t num_heads = 0;
    std::size_t k_idx = 0;
    std::size_t n_swa = 0;
    std::size_t n_global = 0;
    std::size_t window_offset = 0;
    std::size_t required_workspace_bytes = 0;
    std::uint32_t nsplit = 1;
    bool is_dual = false;
    KvEncoding swa_encoding = KvEncoding::Bf16;
    KvEncoding global_encoding = KvEncoding::Bf16;
    bool is_empty = false;
};

struct SparseAttnLaunchConfig {
    bool is_decode = false;
    std::uint32_t nsplit = 1;
    std::uint32_t grid_x = 0;
    std::uint32_t grid_y = 0;
    std::uint32_t grid_z = 0;
    std::uint32_t block_x = 0;
    std::uint32_t merge_grid_x = 0;
    std::uint32_t merge_grid_y = 0;
    std::uint32_t merge_block_x = 0;

    [[nodiscard]] bool operator==(const SparseAttnLaunchConfig&) const = default;
};

[[nodiscard]] std::uint32_t compute_sparse_attn_decode_splits(
    std::size_t batch_size, std::size_t query_rows, std::size_t k_idx, std::size_t num_heads);

[[nodiscard]] std::size_t compute_sparse_attn_workspace_bytes(
    std::size_t batch_size, std::size_t query_rows, std::size_t k_idx, std::size_t num_heads = kSparseAttnHeads);

[[nodiscard]] SparseAttnLaunchConfig compute_sparse_attn_launch_config(
    std::size_t batch_size, std::size_t query_rows, std::size_t k_idx, std::size_t num_heads, bool allow_split_k);

[[nodiscard]] SparseAttnValidatedSpec validate_sparse_attn_inputs(
    const SparseAttnTensorMeta& q,
    const SparseAttnTensorMeta& kv,
    const SparseAttnTensorMeta& attn_sink,
    const SparseAttnTensorMeta& topk_idxs,
    const SparseAttnTensorMeta* out,
    KvEncoding kv_encoding,
    float softmax_scale,
    const SparseAttnTensorMeta* workspace,
    const void* stream_device);

[[nodiscard]] SparseAttnValidatedSpec validate_sparse_attn_dual_inputs(
    const SparseAttnTensorMeta& q,
    const SparseAttnTensorMeta& swa_kv,
    const SparseAttnTensorMeta& global_kv,
    const SparseAttnTensorMeta& attn_sink,
    const SparseAttnTensorMeta& topk_idxs,
    std::size_t window_offset,
    const SparseAttnTensorMeta* out,
    KvEncoding swa_encoding,
    KvEncoding global_encoding,
    float softmax_scale,
    const SparseAttnTensorMeta* workspace,
    const void* stream_device);

void launch_sparse_attn_kernel(
    const void* q,
    const void* kv,
    const void* attn_sink,
    const void* topk_idxs,
    void* out,
    void* workspace,
    const SparseAttnValidatedSpec& spec,
    const SparseAttnLaunchConfig& config,
    float softmax_scale,
    hipStream_t stream);

void launch_sparse_attn_dual_kernel(
    const void* q,
    const void* swa_kv,
    const void* global_kv,
    const void* attn_sink,
    const void* topk_idxs,
    void* out,
    void* workspace,
    const SparseAttnValidatedSpec& spec,
    const SparseAttnLaunchConfig& config,
    float softmax_scale,
    hipStream_t stream);

}  // namespace amiom::ops::detail
