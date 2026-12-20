// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

enum class KvEncoding : std::uint8_t {
    Bf16,
    Fp4E4m3,
    Fp8E8m0,
};

inline constexpr std::size_t kSparseAttnHeads = 64;
inline constexpr std::size_t kSparseAttnHeadDim = 512;
inline constexpr std::size_t kSparseAttnTileK = 64;
inline constexpr std::size_t kKvFp4E4m3RowBytes = 288;
inline constexpr std::size_t kKvFp8E8m0RowBytes = 528;
inline constexpr float kSparseAttnDefaultScale = 0.04419417382415922f;  // 512^-0.5 (IEEE F32 0x3D3504F3)

[[nodiscard]] std::size_t sparse_attn_workspace_bytes(
    std::size_t batch_size, std::size_t query_rows, std::size_t k_idx, std::size_t num_heads = kSparseAttnHeads);

[[nodiscard]] Tensor sparse_attn(
    const Tensor& q,
    const Tensor& kv,
    const Tensor& attn_sink,
    const Tensor& topk_idxs,
    KvEncoding kv_encoding = KvEncoding::Bf16,
    float softmax_scale = kSparseAttnDefaultScale,
    Stream* stream = nullptr);

void sparse_attn(
    const Tensor& q,
    const Tensor& kv,
    const Tensor& attn_sink,
    const Tensor& topk_idxs,
    Tensor& out,
    KvEncoding kv_encoding = KvEncoding::Bf16,
    float softmax_scale = kSparseAttnDefaultScale,
    Tensor* workspace = nullptr,
    Stream* stream = nullptr);

[[nodiscard]] Tensor sparse_attn_dual(
    const Tensor& q,
    const Tensor& swa_kv,
    const Tensor& global_kv,
    const Tensor& attn_sink,
    const Tensor& topk_idxs,
    std::size_t window_offset,
    KvEncoding swa_encoding = KvEncoding::Fp8E8m0,
    KvEncoding global_encoding = KvEncoding::Fp4E4m3,
    float softmax_scale = kSparseAttnDefaultScale,
    Stream* stream = nullptr);

void sparse_attn_dual(
    const Tensor& q,
    const Tensor& swa_kv,
    const Tensor& global_kv,
    const Tensor& attn_sink,
    const Tensor& topk_idxs,
    std::size_t window_offset,
    Tensor& out,
    KvEncoding swa_encoding = KvEncoding::Fp8E8m0,
    KvEncoding global_encoding = KvEncoding::Fp4E4m3,
    float softmax_scale = kSparseAttnDefaultScale,
    Tensor* workspace = nullptr,
    Stream* stream = nullptr);

}  // namespace amiom::ops
