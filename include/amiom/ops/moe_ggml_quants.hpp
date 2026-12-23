// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

constexpr std::uint32_t kGpuQuantKernelAbiTag = 0x414D4731u;  // "AMG1"

struct GpuQuantKernelOps {
    void (*gemm)(const Tensor& x, const Tensor& w, Tensor& out, Tensor* scratch, Stream& stream);
    void (*grouped_gemm)(
        const Tensor& x_sorted,
        const Tensor& w_stacked,
        const Tensor& expert_offsets,
        Tensor& out,
        Tensor* scratch,
        Stream& stream);
    // Optional decode fast-path (MT == 1 / small-M) fusing w1 + w3 + clamped F32 SwiGLU + weight.
    void (*fused_gate_up_swiglu)(
        const Tensor& x_sorted,
        const Tensor& w1_stacked,
        const Tensor& w3_stacked,
        const Tensor& expert_offsets,
        const Tensor& sorted_weights,
        float swiglu_limit,
        Tensor& h_out,
        Tensor* scratch,
        Stream& stream);
    std::size_t (*workspace_bytes)(std::size_t max_rows, std::size_t n, std::size_t k, std::size_t num_experts);
    // Optional workspace query for fused_gate_up_swiglu (falls back to workspace_bytes when null).
    std::size_t (*fused_workspace_bytes)(std::size_t max_rows, std::size_t n, std::size_t k, std::size_t num_experts) =
        nullptr;
};

// Idempotent (std::call_once); automatically invoked on registry lookup and dispatch.
void register_builtin_gpu_quant_kernels();

// Looks up a registered GPU kernel table for dt, verifying kGpuQuantKernelAbiTag.
// Returns nullptr when dt is unmapped or unregistered; throws std::invalid_argument on ABI mismatch.
[[nodiscard]] const GpuQuantKernelOps* find_gpu_quant_kernel(DataType dt);

struct MoeGgmlParams {
    float swiglu_limit = 10.0f;
    std::size_t num_experts = 0;            // 0 -> infer from w1.shape()[0]
    const Tensor* active_tokens = nullptr;  // optional device I32 [1] for Graph-safe padding
};

[[nodiscard]] std::size_t quant_gemm_workspace_bytes(
    DataType w_dtype, std::size_t max_tokens, std::size_t n, std::size_t k);

[[nodiscard]] std::size_t moe_ggml_workspace_bytes(
    DataType w1_dtype,
    DataType w3_dtype,
    DataType w2_dtype,
    std::size_t max_tokens,
    std::size_t top_k,
    std::size_t dim,
    std::size_t inter_dim,
    std::size_t num_experts);

// Registry-dispatched quantized GEMM/GEMV: x BF16 [..., K], w <registered> [N, K] -> BF16/F32 [..., N]
[[nodiscard]] Tensor quant_gemm(const Tensor& x, const Tensor& w, Stream* stream = nullptr);

void quant_gemm(const Tensor& x, const Tensor& w, Tensor& out, Tensor* scratch = nullptr, Stream* stream = nullptr);

// Routed-expert MoE (homogeneous or mixed per-matrix w1/w3/w2 dtypes):
// x BF16 [M, D], w1/w3 <reg> [E, I, D], w2 <reg> [E, D, I],
// expert_ids I32 [M, top_k] (< 0 skips), router_weights F32|BF16 [M, top_k] -> BF16/F32 [M, D]
[[nodiscard]] Tensor moe_ggml(
    const Tensor& x,
    const Tensor& w1,
    const Tensor& w3,
    const Tensor& w2,
    const Tensor& expert_ids,
    const Tensor& router_weights,
    const MoeGgmlParams& params = {},
    Stream* stream = nullptr);

void moe_ggml(
    const Tensor& x,
    const Tensor& w1,
    const Tensor& w3,
    const Tensor& w2,
    const Tensor& expert_ids,
    const Tensor& router_weights,
    Tensor& out,
    Tensor& scratch,
    const MoeGgmlParams& params = {},
    Stream* stream = nullptr);

}  // namespace amiom::ops
