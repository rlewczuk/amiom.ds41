// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::size_t kMoeMxfp4BlockElements = 32u;
inline constexpr std::size_t kMoeMxfp4BlockBytes = 17u;
inline constexpr std::size_t kMoeMxfp4ScratchAlign = 256u;
inline constexpr std::size_t kMoeMxfp4ScratchMinAlign = 16u;

inline constexpr std::size_t kMoeMxfp4DecodeMaxM = 16u;
inline constexpr std::uint32_t kMoeMxfp4WaveSize = 32u;
inline constexpr std::uint32_t kMoeMxfp4DecodeColsPerCta = 4u;  // 4 waves/CTA (<= 16 cols)
inline constexpr std::uint32_t kMoeMxfp4DecodeThreads = kMoeMxfp4DecodeColsPerCta * kMoeMxfp4WaveSize;

inline constexpr std::uint32_t kMoeMxfp4WmmaBm = 128u;
inline constexpr std::uint32_t kMoeMxfp4WmmaBn = 128u;
inline constexpr std::uint32_t kMoeMxfp4WmmaBk = 64u;
inline constexpr std::uint32_t kMoeMxfp4WmmaThreads = 256u;  // 8 waves
inline constexpr std::uint32_t kMoeMxfp4WmmaBand = 4u;

inline constexpr std::uint32_t kMoeMxfp4GroupedWmmaBm = 64u;
inline constexpr std::uint32_t kMoeMxfp4GroupedWmmaBn = 128u;
inline constexpr std::uint32_t kMoeMxfp4GroupedWmmaBk = 64u;
inline constexpr std::uint32_t kMoeMxfp4GroupedWmmaThreads = 256u;  // 8 waves

inline constexpr std::size_t kMoeMxfp4LdsSortMaxExperts = 1024u;
inline constexpr std::size_t kMoeMxfp4LdsSortMaxPicks = 4096u;
inline constexpr std::size_t kMoeMxfp4MaxGridYz = 65535u;

struct GroupedTile {
    std::uint32_t expert = 0;
    std::uint32_t row_start = 0;
    std::uint32_t row_count = 0;
    std::uint32_t pad = 0;
};
static_assert(sizeof(GroupedTile) == 16u);

struct MoeMxfp4TensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
    const Shape* shape = nullptr;
    DataType dtype = DataType::F32;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

struct MoeMxfp4LaunchConfig {
    std::uint32_t grid_x = 0;
    std::uint32_t grid_y = 0;
    std::uint32_t grid_z = 0;
    std::uint32_t block_x = 0;

    [[nodiscard]] bool operator==(const MoeMxfp4LaunchConfig&) const noexcept = default;
};

enum class MoeMxfp4GemmBackend : std::uint8_t {
    Empty = 0,
    ZeroOut = 1,
    DecodeGemv = 2,
    PrefillWmma = 3,
};

struct Mxfp4GemmValidated {
    std::size_t m = 0;
    std::size_t n = 0;
    std::size_t k = 0;
    std::size_t act_block_size = 32;
    DataType a_scales_dtype = DataType::U8;
    DataType out_dtype = DataType::BF16;
};

struct Mxfp4GroupedGemmValidated {
    std::size_t s = 0;
    std::size_t e = 0;
    std::size_t n = 0;
    std::size_t k = 0;
    DataType out_dtype = DataType::BF16;
};

struct MoeMxfp4Validated {
    std::size_t m = 0;
    std::size_t top_k = 0;
    std::size_t dim = 0;
    std::size_t inter_dim = 0;
    std::size_t num_experts = 0;
    DataType router_weights_dtype = DataType::F32;
    DataType out_dtype = DataType::BF16;
    float swiglu_limit = 10.0f;
    bool has_active_tokens = false;
};

struct Mxfp4GemmScratchLayout {
    std::size_t a_fp8_off = 0;
    std::size_t a_scales_off = 0;
    std::size_t split_k_off = 0;
    std::size_t split_k_bytes = 0;
    std::size_t total_bytes = 0;
    std::uint32_t max_split_k = 1;
};

struct Mxfp4GroupedGemmScratchLayout {
    std::size_t a_fp8_off = 0;
    std::size_t a_scales_off = 0;
    std::size_t tile_counts_off = 0;
    std::size_t small_tiles_off = 0;
    std::size_t wmma_tiles_off = 0;
    std::size_t total_bytes = 0;
    std::size_t max_small_tiles = 0;
    std::size_t max_wmma_tiles = 0;
};

struct MoeMxfp4ScratchLayout {
    std::size_t expert_counts_off = 0;
    std::size_t expert_offsets_off = 0;
    std::size_t write_cursors_off = 0;
    std::size_t sorted_tok_slot_off = 0;
    std::size_t tok_sorted_pos_off = 0;
    std::size_t tile_counts_off = 0;
    std::size_t small_tiles_off = 0;
    std::size_t wmma_tiles_off = 0;
    std::size_t x_fp8_off = 0;
    std::size_t x_scales_off = 0;
    std::size_t act_fp8_off = 0;     // shared between x_sorted_fp8 [S, D] and h_fp8 [S, I]
    std::size_t act_scales_off = 0;  // shared between x_sorted_scales [S, D/32] and h_scales [S, I/32]
    std::size_t stage_buf_off = 0;   // shared between gate_f32 [S, I] + up_f32 [S, I] and y2_f32 [S, D]
    std::size_t up_f32_off = 0;      // offset of up_f32 inside stage_buf
    std::size_t total_bytes = 0;
    std::size_t max_small_tiles = 0;
    std::size_t max_wmma_tiles = 0;
};

[[nodiscard]] std::uint32_t select_decode_split_k(std::size_t m, std::size_t n, std::size_t k) noexcept;

[[nodiscard]] MoeMxfp4GemmBackend select_gemm_backend(std::size_t m, std::size_t n, std::size_t k) noexcept;

[[nodiscard]] MoeMxfp4LaunchConfig compute_decode_launch_config(std::size_t m, std::size_t n, std::uint32_t split_k);

[[nodiscard]] MoeMxfp4LaunchConfig compute_wmma_launch_config(std::size_t m, std::size_t n);

[[nodiscard]] Mxfp4GemmScratchLayout compute_mxfp4_gemm_scratch_layout(
    std::size_t max_tokens, std::size_t n, std::size_t k);

[[nodiscard]] Mxfp4GroupedGemmScratchLayout compute_mxfp4_grouped_gemm_scratch_layout(
    std::size_t max_rows, std::size_t n, std::size_t k, std::size_t num_experts);

[[nodiscard]] MoeMxfp4ScratchLayout compute_moe_mxfp4_scratch_layout(
    std::size_t max_tokens, std::size_t top_k, std::size_t dim, std::size_t inter_dim, std::size_t num_experts);

[[nodiscard]] Mxfp4GemmValidated validate_mxfp4_gemm_inputs(
    const MoeMxfp4TensorMeta& x,
    const MoeMxfp4TensorMeta& w,
    const MoeMxfp4TensorMeta* out,
    const MoeMxfp4TensorMeta* scratch,
    const void* stream_device);

[[nodiscard]] Mxfp4GemmValidated validate_mxfp4_gemm_fp8_inputs(
    const MoeMxfp4TensorMeta& a_fp8,
    const MoeMxfp4TensorMeta& a_scales,
    const MoeMxfp4TensorMeta& w,
    const MoeMxfp4TensorMeta* out,
    std::size_t act_block_size,
    const MoeMxfp4TensorMeta* scratch,
    const void* stream_device);

[[nodiscard]] Mxfp4GroupedGemmValidated validate_mxfp4_grouped_gemm_inputs(
    const MoeMxfp4TensorMeta& x_sorted,
    const MoeMxfp4TensorMeta& w_stacked,
    const MoeMxfp4TensorMeta& expert_offsets,
    const MoeMxfp4TensorMeta& out,
    const MoeMxfp4TensorMeta* scratch,
    const void* stream_device);

[[nodiscard]] MoeMxfp4Validated validate_moe_mxfp4_inputs(
    const MoeMxfp4TensorMeta& x,
    const MoeMxfp4TensorMeta& w1,
    const MoeMxfp4TensorMeta& w3,
    const MoeMxfp4TensorMeta& w2,
    const MoeMxfp4TensorMeta& expert_ids,
    const MoeMxfp4TensorMeta& router_weights,
    const MoeMxfp4TensorMeta* out,
    const MoeMxfp4TensorMeta* scratch,
    float swiglu_limit,
    std::size_t num_experts_param,
    const MoeMxfp4TensorMeta* active_tokens,
    const void* stream_device);

// Losslessly repacks adjacent low-nibble-first FP4 weights (b [N, K/2] + b_s [N, K/32] UE8M0)
// into GGML block_mxfp4 (17 B/32 elems: byte 0 = e, qs[j] = low_j | (high_{j+16} << 4)).
void repack_adjacent_fp4_to_block_mxfp4(
    std::span<const std::uint8_t> b_adj,
    std::span<const std::uint8_t> b_s,
    std::size_t n,
    std::size_t k,
    std::span<std::uint8_t> dst);

// Kernel launchers implemented in kernels/moe_mxfp4.hip.
void launch_quantize_bf16_to_fp8_e8m0_32_kernel(
    const void* x_bf16,
    void* out_fp8,
    void* out_scales,
    std::size_t rows,
    std::size_t cols,
    const std::int32_t* active_tokens,
    hipStream_t stream);

void launch_mxfp4_gemm_decode_kernel(
    const void* a_fp8,
    const void* a_scales,
    DataType a_scales_dtype,
    std::size_t act_block_size,
    const void* w_mxfp4,
    void* out,
    DataType out_dtype,
    void* split_k_buf,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    std::uint32_t split_k,
    hipStream_t stream);

void launch_mxfp4_gemm_wmma_kernel(
    const void* a_fp8,
    const void* a_scales,
    DataType a_scales_dtype,
    std::size_t act_block_size,
    const void* w_mxfp4,
    void* out,
    DataType out_dtype,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    hipStream_t stream);

void launch_build_grouped_worklist_kernel(
    const std::int32_t* expert_offsets,
    std::size_t num_experts,
    std::size_t max_rows,
    std::uint32_t* tile_counts,
    GroupedTile* small_tiles,
    GroupedTile* wmma_tiles,
    hipStream_t stream);

void launch_mxfp4_grouped_gemm_fp8_kernel(
    const void* a_sorted_fp8,
    const void* a_sorted_scales,
    const void* w_stacked_mxfp4,
    const std::uint32_t* tile_counts,
    const GroupedTile* small_tiles,
    const GroupedTile* wmma_tiles,
    std::size_t max_small_tiles,
    std::size_t max_wmma_tiles,
    void* out,
    DataType out_dtype,
    std::size_t n,
    std::size_t k,
    hipStream_t stream);

void launch_moe_counting_sort_kernel(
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

void launch_moe_gather_fp8_kernel(
    const void* x_fp8,
    const void* x_scales,
    const std::uint32_t* sorted_tok_slot,
    const std::int32_t* expert_offsets,
    std::size_t num_experts,
    std::size_t max_picks,
    std::size_t top_k,
    std::size_t dim,
    void* x_sorted_fp8,
    void* x_sorted_scales,
    hipStream_t stream);

void launch_moe_swiglu_quant_fp8_kernel(
    const float* gate_f32,
    const float* up_f32,
    const void* router_weights,
    DataType router_weights_dtype,
    const std::uint32_t* sorted_tok_slot,
    const std::int32_t* expert_offsets,
    std::size_t num_experts,
    std::size_t max_picks,
    std::size_t inter_dim,
    float swiglu_limit,
    void* h_fp8,
    void* h_scales,
    hipStream_t stream);

void launch_moe_reduce_ascending_kernel(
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
