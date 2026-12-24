// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/moe_ggml_quants.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::size_t kMoeGgmlScratchAlign = 256u;
inline constexpr std::size_t kMoeGgmlScratchMinAlign = 16u;

inline constexpr std::size_t kMoeGgmlDecodeMaxM = 16u;
inline constexpr std::uint32_t kMoeGgmlWaveSize = 32u;
inline constexpr std::uint32_t kMoeGgmlDecodeColsPerCta = 4u;  // 4 waves/CTA
inline constexpr std::uint32_t kMoeGgmlDecodeThreads = kMoeGgmlDecodeColsPerCta * kMoeGgmlWaveSize;

inline constexpr std::uint32_t kMoeGgmlWmmaBm = 64u;
inline constexpr std::uint32_t kMoeGgmlWmmaBn = 128u;
inline constexpr std::uint32_t kMoeGgmlWmmaBk = 32u;
inline constexpr std::uint32_t kMoeGgmlWmmaThreads = 256u;  // 8 waves (2x4 layout)

inline constexpr std::size_t kMoeGgmlLdsSortMaxExperts = 1024u;
inline constexpr std::size_t kMoeGgmlLdsSortMaxPicks = 4096u;
inline constexpr std::size_t kMoeGgmlMaxGridYz = 65535u;

enum class GgmlQuantKind : std::uint8_t {
    Q8_0 = 0,
    Q6_K = 1,
    Q3_K = 2,
    IQ2_XXS = 3,
    IQ2_XS = 4,
    IQ2_S = 5,
    IQ3_XXS = 6,
    IQ3_S = 7,
};

template <typename Fn>
decltype(auto) dispatch_ggml_kind(GgmlQuantKind kind, Fn&& fn) {
    switch (kind) {
        case GgmlQuantKind::Q8_0: return fn(std::integral_constant<GgmlQuantKind, GgmlQuantKind::Q8_0>{});
        case GgmlQuantKind::Q6_K: return fn(std::integral_constant<GgmlQuantKind, GgmlQuantKind::Q6_K>{});
        case GgmlQuantKind::Q3_K: return fn(std::integral_constant<GgmlQuantKind, GgmlQuantKind::Q3_K>{});
        case GgmlQuantKind::IQ2_XXS: return fn(std::integral_constant<GgmlQuantKind, GgmlQuantKind::IQ2_XXS>{});
        case GgmlQuantKind::IQ2_XS: return fn(std::integral_constant<GgmlQuantKind, GgmlQuantKind::IQ2_XS>{});
        case GgmlQuantKind::IQ2_S: return fn(std::integral_constant<GgmlQuantKind, GgmlQuantKind::IQ2_S>{});
        case GgmlQuantKind::IQ3_XXS: return fn(std::integral_constant<GgmlQuantKind, GgmlQuantKind::IQ3_XXS>{});
        case GgmlQuantKind::IQ3_S: return fn(std::integral_constant<GgmlQuantKind, GgmlQuantKind::IQ3_S>{});
    }
    throw std::invalid_argument("amiom::ops::moe_ggml_quants: unknown GgmlQuantKind");
}

struct GgmlGroupedTile {
    std::uint32_t expert = 0;
    std::uint32_t row_start = 0;
    std::uint32_t row_count = 0;
    std::uint32_t pad = 0;
};
static_assert(sizeof(GgmlGroupedTile) == 16u);

struct MoeGgmlTensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
    const Shape* shape = nullptr;
    DataType dtype = DataType::F32;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

[[nodiscard]] inline MoeGgmlTensorMeta extract_meta(const Tensor& tensor) noexcept {
    const auto& buf = tensor.buffer();
    const bool has_buf = static_cast<bool>(buf);
    return MoeGgmlTensorMeta{
        .has_buffer = has_buf,
        .buffer = buf.get(),
        .byte_offset = tensor.byte_offset(),
        .byte_size = tensor.byte_size(),
        .shape = &tensor.shape(),
        .dtype = tensor.dtype(),
        .layout = tensor.layout(),
        .device = has_buf ? &tensor.device() : nullptr,
    };
}

struct MoeGgmlLaunchConfig {
    std::uint32_t grid_x = 0;
    std::uint32_t grid_y = 0;
    std::uint32_t grid_z = 0;
    std::uint32_t block_x = 0;

    [[nodiscard]] bool operator==(const MoeGgmlLaunchConfig&) const noexcept = default;
};

enum class MoeGgmlGemmBackend : std::uint8_t {
    Empty = 0,
    ZeroOut = 1,
    DecodeGemv = 2,
    PrefillWmma = 3,
};

struct QuantGemmValidated {
    std::size_t m = 0;
    std::size_t n = 0;
    std::size_t k = 0;
    DataType w_dtype = DataType::F32;
    DataType out_dtype = DataType::BF16;
    const GpuQuantKernelOps* ops = nullptr;
};

struct QuantGroupedGemmValidated {
    std::size_t s = 0;
    std::size_t e = 0;
    std::size_t n = 0;
    std::size_t k = 0;
    DataType w_dtype = DataType::F32;
    DataType out_dtype = DataType::BF16;
};

struct MoeGgmlDispatchPlan {
    const GpuQuantKernelOps* ops1 = nullptr;
    const GpuQuantKernelOps* ops3 = nullptr;
    const GpuQuantKernelOps* ops2 = nullptr;
    bool delegate_moe_mxfp4 = false;
    bool use_fused_gate_up = false;
};

struct MoeGgmlValidated {
    std::size_t m = 0;
    std::size_t top_k = 0;
    std::size_t dim = 0;
    std::size_t inter_dim = 0;
    std::size_t num_experts = 0;
    DataType w1_dtype = DataType::F32;
    DataType w3_dtype = DataType::F32;
    DataType w2_dtype = DataType::F32;
    DataType router_weights_dtype = DataType::F32;
    DataType out_dtype = DataType::BF16;
    float swiglu_limit = 10.0f;
    bool has_active_tokens = false;
    MoeGgmlDispatchPlan plan{};
};

struct GgmlGroupedScratchLayout {
    std::size_t tile_counts_off = 0;
    std::size_t small_tiles_off = 0;
    std::size_t wmma_tiles_off = 0;
    std::size_t gate_f32_off = 0;
    std::size_t up_f32_off = 0;
    std::size_t worklist_bytes = 0;
    std::size_t total_bytes = 0;
    std::size_t max_small_tiles = 0;
    std::size_t max_wmma_tiles = 0;
};

struct MoeGgmlScratchLayout {
    std::size_t expert_counts_off = 0;
    std::size_t expert_offsets_off = 0;
    std::size_t write_cursors_off = 0;
    std::size_t sorted_tok_slot_off = 0;
    std::size_t tok_sorted_pos_off = 0;
    std::size_t sorted_weights_off = 0;
    std::size_t x_sorted_off = 0;
    std::size_t h_bf16_off = 0;
    std::size_t stage_buf_off = 0;
    std::size_t up_f32_off = 0;
    std::size_t sub_scratch_off = 0;
    std::size_t sub_scratch_bytes = 0;
    std::size_t total_bytes = 0;
    bool delegate_moe_mxfp4 = false;
};

// Returns pointer to the built-in MXFP4 GpuQuantKernelOps table registered by quant_registry_gpu.cpp.
[[nodiscard]] const GpuQuantKernelOps* builtin_mxfp4_gpu_quant_kernel_ops() noexcept;

// Registry lookup helpers (never hardcode DataType switches).
[[nodiscard]] const GpuQuantKernelOps* resolve_gpu_quant_kernel(
    DataType dt, const char* op_name, bool require_grouped = false);

[[nodiscard]] MoeGgmlDispatchPlan resolve_moe_ggml_dispatch(
    DataType w1_dtype, DataType w3_dtype, DataType w2_dtype, const char* op_name);

[[nodiscard]] MoeGgmlGemmBackend select_ggml_gemm_backend(std::size_t m, std::size_t n, std::size_t k) noexcept;

[[nodiscard]] MoeGgmlLaunchConfig compute_ggml_decode_launch_config(std::size_t m, std::size_t n);

[[nodiscard]] MoeGgmlLaunchConfig compute_ggml_wmma_launch_config(std::size_t m, std::size_t n);

[[nodiscard]] GgmlGroupedScratchLayout compute_ggml_grouped_scratch_layout(
    std::size_t max_rows,
    std::size_t n,
    std::size_t k,
    std::size_t num_experts,
    std::size_t block_elements,
    bool include_fused_gate_up = true);

[[nodiscard]] MoeGgmlScratchLayout compute_moe_ggml_scratch_layout(
    DataType w1_dtype,
    DataType w3_dtype,
    DataType w2_dtype,
    std::size_t max_tokens,
    std::size_t top_k,
    std::size_t dim,
    std::size_t inter_dim,
    std::size_t num_experts);

[[nodiscard]] QuantGemmValidated validate_quant_gemm_inputs(
    const MoeGgmlTensorMeta& x,
    const MoeGgmlTensorMeta& w,
    const MoeGgmlTensorMeta* out,
    const MoeGgmlTensorMeta* scratch,
    const void* stream_device);

[[nodiscard]] QuantGroupedGemmValidated validate_ggml_grouped_gemm_inputs(
    const MoeGgmlTensorMeta& x_sorted,
    const MoeGgmlTensorMeta& w_stacked,
    const MoeGgmlTensorMeta& expert_offsets,
    const MoeGgmlTensorMeta& out,
    const MoeGgmlTensorMeta* scratch,
    DataType expected_w_dtype,
    const void* stream_device,
    const char* op_name);

[[nodiscard]] QuantGroupedGemmValidated validate_ggml_fused_gate_up_inputs(
    const MoeGgmlTensorMeta& x_sorted,
    const MoeGgmlTensorMeta& w1_stacked,
    const MoeGgmlTensorMeta& w3_stacked,
    const MoeGgmlTensorMeta& expert_offsets,
    const MoeGgmlTensorMeta& sorted_weights,
    float swiglu_limit,
    const MoeGgmlTensorMeta& h_out,
    const MoeGgmlTensorMeta* scratch,
    DataType expected_w_dtype,
    const void* stream_device,
    const char* op_name);

[[nodiscard]] MoeGgmlValidated validate_moe_ggml_inputs(
    const MoeGgmlTensorMeta& x,
    const MoeGgmlTensorMeta& w1,
    const MoeGgmlTensorMeta& w3,
    const MoeGgmlTensorMeta& w2,
    const MoeGgmlTensorMeta& expert_ids,
    const MoeGgmlTensorMeta& router_weights,
    const MoeGgmlTensorMeta* out,
    const MoeGgmlTensorMeta* scratch,
    float swiglu_limit,
    std::size_t num_experts_param,
    const MoeGgmlTensorMeta* active_tokens,
    const void* stream_device);

// Built-in GGML kernel launchers (implemented in kernels/moe_ggml_decode.hip and kernels/moe_ggml_prefill.hip).
void launch_ggml_gemm_decode_kernel(
    GgmlQuantKind kind,
    const void* x_bf16,
    const void* w_quant,
    void* out,
    DataType out_dtype,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    hipStream_t stream);

void launch_ggml_gemm_wmma_kernel(
    GgmlQuantKind kind,
    const void* x_bf16,
    const void* w_quant,
    void* out,
    DataType out_dtype,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    hipStream_t stream);

void launch_ggml_build_grouped_worklist_kernel(
    const std::int32_t* expert_offsets,
    std::size_t num_experts,
    std::size_t max_rows,
    std::uint32_t* tile_counts,
    GgmlGroupedTile* small_tiles,
    GgmlGroupedTile* wmma_tiles,
    hipStream_t stream);

void launch_ggml_grouped_small_kernel(
    GgmlQuantKind kind,
    const void* x_sorted_bf16,
    const void* w_stacked,
    const std::uint32_t* tile_counts,
    const GgmlGroupedTile* small_tiles,
    std::size_t max_small_tiles,
    void* out,
    DataType out_dtype,
    std::size_t n,
    std::size_t k,
    hipStream_t stream);

void launch_ggml_grouped_wmma_kernel(
    GgmlQuantKind kind,
    const void* x_sorted_bf16,
    const void* w_stacked,
    const std::uint32_t* tile_counts,
    const GgmlGroupedTile* wmma_tiles,
    std::size_t max_wmma_tiles,
    void* out,
    DataType out_dtype,
    std::size_t n,
    std::size_t k,
    hipStream_t stream);

void launch_ggml_grouped_fused_gate_up_small_kernel(
    GgmlQuantKind kind,
    const void* x_sorted_bf16,
    const void* w1_stacked,
    const void* w3_stacked,
    const std::uint32_t* tile_counts,
    const GgmlGroupedTile* small_tiles,
    std::size_t max_small_tiles,
    const float* sorted_weights,
    float swiglu_limit,
    void* h_out_bf16,
    std::size_t inter_dim,
    std::size_t dim,
    hipStream_t stream);

void launch_ggml_swiglu_weight_wmma_tiles_kernel(
    const float* gate_f32,
    const float* up_f32,
    const float* sorted_weights,
    const std::uint32_t* tile_counts,
    const GgmlGroupedTile* wmma_tiles,
    std::size_t max_wmma_tiles,
    std::size_t inter_dim,
    float swiglu_limit,
    void* h_out_bf16,
    hipStream_t stream);

void launch_moe_ggml_counting_sort_kernel(
    const std::int32_t* expert_ids,
    const std::int32_t* active_tokens,
    std::size_t max_tokens,
    std::size_t top_k,
    std::size_t num_experts,
    std::uint32_t* expert_counts,
    std::int32_t* expert_offsets,
    std::uint32_t* write_cursors,
    std::uint32_t* sorted_tok_slot,
    std::int32_t* tok_sorted_pos,
    hipStream_t stream);

void launch_moe_ggml_gather_bf16_and_weights_kernel(
    const void* x_bf16,
    const void* router_weights,
    DataType router_weights_dtype,
    const std::uint32_t* sorted_tok_slot,
    const std::int32_t* expert_offsets,
    std::size_t num_experts,
    std::size_t max_picks,
    std::size_t top_k,
    std::size_t dim,
    void* x_sorted_bf16,
    float* sorted_weights_f32,
    hipStream_t stream);

void launch_moe_ggml_swiglu_weight_bf16_kernel(
    const float* gate_f32,
    const float* up_f32,
    const float* sorted_weights_f32,
    const std::int32_t* expert_offsets,
    std::size_t num_experts,
    std::size_t max_picks,
    std::size_t inter_dim,
    float swiglu_limit,
    void* h_out_bf16,
    hipStream_t stream);

void launch_moe_ggml_reduce_ascending_kernel(
    const float* y2_f32,
    const std::int32_t* expert_ids,
    const std::int32_t* tok_sorted_pos,
    const std::int32_t* active_tokens,
    std::size_t max_tokens,
    std::size_t top_k,
    std::size_t dim,
    void* out,
    DataType out_dtype,
    hipStream_t stream);

}  // namespace amiom::ops::detail
