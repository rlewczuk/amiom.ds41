// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

constexpr float kDefaultMoeSwiGluLimit = 10.0f;

struct MoeMxfp4Params {
    float swiglu_limit = kDefaultMoeSwiGluLimit;
    std::size_t num_experts = 0;            // 0 -> infer from w1.shape()[0]
    const Tensor* active_tokens = nullptr;  // optional device I32 [1] for Graph-safe padding
};

[[nodiscard]] std::size_t mxfp4_gemm_workspace_bytes(std::size_t max_tokens, std::size_t n, std::size_t k);

[[nodiscard]] std::size_t mxfp4_grouped_gemm_workspace_bytes(
    std::size_t max_rows, std::size_t n, std::size_t k, std::size_t num_experts);

[[nodiscard]] std::size_t moe_mxfp4_workspace_bytes(
    std::size_t max_tokens, std::size_t top_k, std::size_t dim, std::size_t inter_dim, std::size_t num_experts);

// Single-expert MXFP4 GEMM/GEMV: x BF16 [..., K], w MXFP4 [N, K] -> BF16/F32 [..., N]
[[nodiscard]] Tensor mxfp4_gemm(const Tensor& x, const Tensor& w, Stream* stream = nullptr);

void mxfp4_gemm(const Tensor& x, const Tensor& w, Tensor& out, Tensor* scratch = nullptr, Stream* stream = nullptr);

// Pre-quantized FP8 activation GEMM (matches kernels/gemm/fp4_gemm_*):
// a_fp8 F8_E4M3 [..., K], a_scales U8(UE8M0)|F32 [..., K / act_block_size], w MXFP4 [N, K]
[[nodiscard]] Tensor mxfp4_gemm_fp8(
    const Tensor& a_fp8,
    const Tensor& a_scales,
    const Tensor& w,
    std::size_t act_block_size = 32,
    Stream* stream = nullptr);

void mxfp4_gemm_fp8(
    const Tensor& a_fp8,
    const Tensor& a_scales,
    const Tensor& w,
    Tensor& out,
    std::size_t act_block_size = 32,
    Tensor* scratch = nullptr,
    Stream* stream = nullptr);

// Counting-sorted multi-expert grouped GEMM (used by moe_mxfp4 & OP-MOE-GGML-QUANTS):
// x_sorted BF16 [S, K], w_stacked MXFP4 [E, N, K], expert_offsets I32 [E+1] -> BF16/F32 [S, N]
void mxfp4_grouped_gemm(
    const Tensor& x_sorted,
    const Tensor& w_stacked,
    const Tensor& expert_offsets,
    Tensor& out,
    Tensor* scratch = nullptr,
    Stream* stream = nullptr);

// Routed-expert MoE: x BF16 [M, D], w1/w3 MXFP4 [E, I, D], w2 MXFP4 [E, D, I],
// expert_ids I32 [M, top_k] (< 0 skips), router_weights F32|BF16 [M, top_k] -> BF16/F32 [M, D]
[[nodiscard]] Tensor moe_mxfp4(
    const Tensor& x,
    const Tensor& w1,
    const Tensor& w3,
    const Tensor& w2,
    const Tensor& expert_ids,
    const Tensor& router_weights,
    const MoeMxfp4Params& params = {},
    Stream* stream = nullptr);

void moe_mxfp4(
    const Tensor& x,
    const Tensor& w1,
    const Tensor& w3,
    const Tensor& w2,
    const Tensor& expert_ids,
    const Tensor& router_weights,
    Tensor& out,
    Tensor& scratch,
    const MoeMxfp4Params& params = {},
    Stream* stream = nullptr);

}  // namespace amiom::ops
