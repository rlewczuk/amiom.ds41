// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/moe_ggml_quants.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "amiom/error.hpp"
#include "amiom/loader/quant_format.hpp"
#include "amiom/ops/moe_mxfp4.hpp"
#include "ops/moe_ggml_quants/moe_ggml_quants_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace {

[[nodiscard]] std::size_t ceil_div(std::size_t num, std::size_t den) noexcept {
    return (num == 0u) ? 0u : ((num - 1u) / den + 1u);
}

[[nodiscard]] std::size_t checked_mul(std::size_t a, std::size_t b, const char* what) {
    if (a != 0u && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string("amiom::ops::moe_ggml: size overflow in ") + what);
    }
    return a * b;
}

[[nodiscard]] std::size_t checked_add(std::size_t a, std::size_t b, const char* what) {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        throw std::overflow_error(std::string("amiom::ops::moe_ggml: size overflow in ") + what);
    }
    return a + b;
}

[[nodiscard]] std::size_t align_up(std::size_t n, std::size_t align, const char* what) {
    if (n == 0u) {
        return 0u;
    }
    const std::size_t rem = n % align;
    if (rem == 0u) {
        return n;
    }
    return checked_add(n, align - rem, what);
}

[[nodiscard]] std::size_t alloc_slice(std::size_t& cursor, std::size_t bytes, const char* what) {
    const std::size_t off = cursor;
    cursor = checked_add(cursor, align_up(bytes, detail::kMoeGgmlScratchAlign, what), what);
    return off;
}

[[nodiscard]] std::uint32_t to_grid_dim_x(std::size_t blocks, const char* op_name) {
    constexpr std::size_t kMaxGridX = static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());
    if (blocks > kMaxGridX) {
        throw std::invalid_argument(
            std::string(op_name) + ": grid_x " + std::to_string(blocks) + " exceeds HIP launch limit");
    }
    return static_cast<std::uint32_t>(blocks);
}

[[nodiscard]] std::uint32_t to_grid_dim_yz(std::size_t blocks, const char* op_name) {
    if (blocks > detail::kMoeGgmlMaxGridYz) {
        throw std::invalid_argument(
            std::string(op_name) + ": grid_y/z " + std::to_string(blocks) + " exceeds HIP launch limit (65535)");
    }
    return static_cast<std::uint32_t>(blocks);
}

[[nodiscard]] bool is_supported_out_dtype(DataType dt) noexcept { return dt == DataType::BF16 || dt == DataType::F32; }

[[nodiscard]] bool ranges_overlap(const detail::MoeGgmlTensorMeta& lhs, const detail::MoeGgmlTensorMeta& rhs) noexcept {
    if (lhs.buffer == nullptr || lhs.buffer != rhs.buffer) {
        return false;
    }
    if (lhs.byte_size == 0u || rhs.byte_size == 0u) {
        return false;
    }
    if (lhs.byte_offset < rhs.byte_offset) {
        return lhs.byte_size > rhs.byte_offset - lhs.byte_offset;
    }
    return rhs.byte_size > lhs.byte_offset - rhs.byte_offset;
}

void validate_tensor_init_layout(const detail::MoeGgmlTensorMeta& meta, const char* op_name, const char* arg_name) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(std::string(op_name) + ": " + arg_name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
}

void validate_tensor_rank(
    const detail::MoeGgmlTensorMeta& meta, const char* op_name, const char* arg_name, std::size_t expected_rank) {
    validate_tensor_init_layout(meta, op_name, arg_name);
    if (meta.shape->rank() != expected_rank) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must be rank-" + std::to_string(expected_rank) + ", got shape " +
            meta.shape->to_string());
    }
}

void validate_same_device(
    const detail::MoeGgmlTensorMeta& meta, const void* expected_device, const char* op_name, const char* arg_name) {
    if (meta.device != expected_device) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must reside on the same device as inputs");
    }
}

[[nodiscard]] std::size_t flatten_leading_dims(const Shape& shape, const char* op_name, const char* arg_name) {
    if (shape.rank() < 1u) {
        throw std::invalid_argument(std::string(op_name) + ": " + arg_name + " must have rank >= 1");
    }
    std::size_t m = 1u;
    const auto dims = shape.dims();
    for (std::size_t i = 0; i + 1u < dims.size(); ++i) {
        m = checked_mul(m, dims[i], op_name);
    }
    return m;
}

[[nodiscard]] bool leading_dims_match(const Shape& lhs, const Shape& rhs) noexcept {
    if (lhs.rank() != rhs.rank() || lhs.rank() < 1u) {
        return false;
    }
    const auto ld = lhs.dims();
    const auto rd = rhs.dims();
    for (std::size_t i = 0; i + 1u < ld.size(); ++i) {
        if (ld[i] != rd[i]) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] Shape make_output_shape_like(const Shape& x_shape, std::size_t n) {
    const auto dims = x_shape.dims();
    std::vector<std::size_t> out_dims(dims.begin(), dims.end());
    out_dims.back() = n;
    return Shape(std::move(out_dims));
}

void validate_scratch_basic(
    const detail::MoeGgmlTensorMeta& scratch,
    const void* expected_device,
    std::size_t required_bytes,
    const char* op_name) {
    validate_tensor_rank(scratch, op_name, "scratch", 1u);
    if (scratch.dtype != DataType::U8) {
        throw std::invalid_argument(
            std::string(op_name) + ": scratch must have dtype U8, got " + std::string(dtype_name(scratch.dtype)));
    }
    validate_same_device(scratch, expected_device, op_name, "scratch");
    if (scratch.byte_size < required_bytes) {
        throw std::invalid_argument(
            std::string(op_name) + ": scratch too small (" + std::to_string(scratch.byte_size) + " B < required " +
            std::to_string(required_bytes) + " B)");
    }
    if (required_bytes > 0u && (scratch.byte_offset % detail::kMoeGgmlScratchMinAlign) != 0u) {
        throw std::invalid_argument(
            std::string(op_name) + ": scratch byte_offset (" + std::to_string(scratch.byte_offset) +
            ") must be a multiple of " + std::to_string(detail::kMoeGgmlScratchMinAlign));
    }
}

void check_no_alias(
    const detail::MoeGgmlTensorMeta& target,
    const detail::MoeGgmlTensorMeta& other,
    const char* op_name,
    const char* target_name,
    const char* other_name) {
    if (ranges_overlap(target, other)) {
        throw std::invalid_argument(std::string(op_name) + ": " + target_name + " must not alias " + other_name);
    }
}

[[nodiscard]] std::size_t block_elements_for(DataType dt, const char* op_name) {
    const auto desc = QuantFormatRegistry::instance().find(dt);
    if (desc.has_value()) {
        if (desc->block_elems == 0u) {
            throw std::invalid_argument(
                std::string(op_name) + ": invalid block_elems=0 for " + std::string(dtype_name(dt)));
        }
        return desc->block_elems;
    }
    const DTypeInfo& info = dtype_info(dt);
    return info.block_elements;
}

void validate_k_divisible(std::size_t k, DataType w_dtype, const char* op_name, const char* dim_name) {
    const std::size_t blk = block_elements_for(w_dtype, op_name);
    if (blk == 0u || (k % blk) != 0u) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + dim_name + " (" + std::to_string(k) +
            ") must be divisible by block_elements (" + std::to_string(blk) + ") for " +
            std::string(dtype_name(w_dtype)));
    }
}

[[nodiscard]] std::size_t query_ops_workspace(
    const GpuQuantKernelOps* ops, std::size_t max_rows, std::size_t n, std::size_t k, std::size_t num_experts) {
    if (ops == nullptr || ops->workspace_bytes == nullptr) {
        return 0u;
    }
    return ops->workspace_bytes(max_rows, n, k, num_experts);
}

[[nodiscard]] std::size_t query_ops_fused_workspace(
    const GpuQuantKernelOps* ops, std::size_t max_rows, std::size_t n, std::size_t k, std::size_t num_experts) {
    if (ops == nullptr) {
        return 0u;
    }
    if (ops->fused_workspace_bytes != nullptr) {
        return ops->fused_workspace_bytes(max_rows, n, k, num_experts);
    }
    return query_ops_workspace(ops, max_rows, n, k, num_experts);
}

}  // namespace

namespace detail {

const GpuQuantKernelOps* resolve_gpu_quant_kernel(DataType dt, const char* op_name, bool require_grouped) {
    const GpuQuantKernelOps* ops = find_gpu_quant_kernel(dt);
    if (ops == nullptr) {
        throw std::invalid_argument(
            std::string(op_name) + ": no registered GPU quant kernel for dtype " + std::string(dtype_name(dt)));
    }
    if (!require_grouped && ops->gemm == nullptr) {
        throw std::invalid_argument(
            std::string(op_name) + ": registered GPU quant kernel for " + std::string(dtype_name(dt)) +
            " has null gemm callback");
    }
    if (require_grouped && ops->grouped_gemm == nullptr) {
        throw std::invalid_argument(
            std::string(op_name) + ": registered GPU quant kernel for " + std::string(dtype_name(dt)) +
            " has null grouped_gemm callback");
    }
    return ops;
}

MoeGgmlDispatchPlan resolve_moe_ggml_dispatch(
    DataType w1_dtype, DataType w3_dtype, DataType w2_dtype, const char* op_name) {
    const GpuQuantKernelOps* ops1 = resolve_gpu_quant_kernel(w1_dtype, op_name, true);
    const GpuQuantKernelOps* ops3 = resolve_gpu_quant_kernel(w3_dtype, op_name, true);
    const GpuQuantKernelOps* ops2 = resolve_gpu_quant_kernel(w2_dtype, op_name, true);
    const GpuQuantKernelOps* mxfp4_ops = builtin_mxfp4_gpu_quant_kernel_ops();

    const bool all_mxfp4 = (ops1 == mxfp4_ops) && (ops3 == mxfp4_ops) && (ops2 == mxfp4_ops);
    const bool use_fused =
        !all_mxfp4 && (ops1 == ops3) && (w1_dtype == w3_dtype) && (ops1->fused_gate_up_swiglu != nullptr);
    return MoeGgmlDispatchPlan{
        .ops1 = ops1,
        .ops3 = ops3,
        .ops2 = ops2,
        .delegate_moe_mxfp4 = all_mxfp4,
        .use_fused_gate_up = use_fused,
    };
}

MoeGgmlGemmBackend select_ggml_gemm_backend(std::size_t m, std::size_t n, std::size_t k) noexcept {
    if (m == 0u || n == 0u) {
        return MoeGgmlGemmBackend::Empty;
    }
    if (k == 0u) {
        return MoeGgmlGemmBackend::ZeroOut;
    }
    if (m <= kMoeGgmlDecodeMaxM) {
        return MoeGgmlGemmBackend::DecodeGemv;
    }
    return MoeGgmlGemmBackend::PrefillWmma;
}

MoeGgmlLaunchConfig compute_ggml_decode_launch_config(std::size_t m, std::size_t n) {
    if (m == 0u || n == 0u) {
        return MoeGgmlLaunchConfig{0u, 0u, 0u, 0u};
    }
    const std::size_t n_blocks = ceil_div(n, kMoeGgmlDecodeColsPerCta);
    return MoeGgmlLaunchConfig{
        .grid_x = to_grid_dim_x(n_blocks, "amiom::ops::quant_gemm"),
        .grid_y = 1u,
        .grid_z = 1u,
        .block_x = kMoeGgmlDecodeThreads,
    };
}

MoeGgmlLaunchConfig compute_ggml_wmma_launch_config(std::size_t m, std::size_t n) {
    if (m == 0u || n == 0u) {
        return MoeGgmlLaunchConfig{0u, 0u, 0u, 0u};
    }
    const std::size_t n_tiles = ceil_div(n, kMoeGgmlWmmaBn);
    const std::size_t m_tiles = ceil_div(m, kMoeGgmlWmmaBm);
    return MoeGgmlLaunchConfig{
        .grid_x = to_grid_dim_x(n_tiles, "amiom::ops::quant_gemm"),
        .grid_y = to_grid_dim_yz(m_tiles, "amiom::ops::quant_gemm"),
        .grid_z = 1u,
        .block_x = kMoeGgmlWmmaThreads,
    };
}

GgmlGroupedScratchLayout compute_ggml_grouped_scratch_layout(
    std::size_t max_rows,
    std::size_t n,
    std::size_t k,
    std::size_t num_experts,
    std::size_t block_elements,
    bool include_fused_gate_up) {
    if (block_elements == 0u || (k % block_elements) != 0u) {
        throw std::invalid_argument(
            "amiom::ops::ggml_grouped_gemm: k (" + std::to_string(k) + ") must be divisible by block_elements (" +
            std::to_string(block_elements) + ")");
    }
    GgmlGroupedScratchLayout layout{};
    if (max_rows == 0u || n == 0u || k == 0u || num_experts == 0u) {
        return layout;
    }

    const std::size_t max_small = std::min(num_experts, max_rows);
    const std::size_t max_wmma = std::min(
        max_rows / (kMoeGgmlDecodeMaxM + 1u),
        checked_add(num_experts, max_rows / kMoeGgmlWmmaBm, "ggml grouped max_wmma"));

    std::size_t cursor = 0u;
    layout.tile_counts_off = alloc_slice(cursor, 2u * sizeof(std::uint32_t), "ggml grouped tile_counts");
    layout.small_tiles_off = alloc_slice(
        cursor,
        checked_mul(max_small, sizeof(GgmlGroupedTile), "ggml grouped small_tiles"),
        "ggml grouped small_tiles");
    layout.wmma_tiles_off = alloc_slice(
        cursor, checked_mul(max_wmma, sizeof(GgmlGroupedTile), "ggml grouped wmma_tiles"), "ggml grouped wmma_tiles");
    layout.worklist_bytes = cursor;

    if (include_fused_gate_up && max_wmma > 0u) {
        const std::size_t f32_bytes =
            checked_mul(checked_mul(max_rows, n, "ggml fused wmma rows*n"), sizeof(float), "ggml fused wmma f32");
        layout.gate_f32_off = alloc_slice(cursor, f32_bytes, "ggml fused gate_f32");
        layout.up_f32_off = alloc_slice(cursor, f32_bytes, "ggml fused up_f32");
    }
    layout.total_bytes = cursor;
    layout.max_small_tiles = max_small;
    layout.max_wmma_tiles = max_wmma;
    return layout;
}

MoeGgmlScratchLayout compute_moe_ggml_scratch_layout(
    DataType w1_dtype,
    DataType w3_dtype,
    DataType w2_dtype,
    std::size_t max_tokens,
    std::size_t top_k,
    std::size_t dim,
    std::size_t inter_dim,
    std::size_t num_experts) {
    constexpr const char* kOp = "amiom::ops::moe_ggml_workspace_bytes";
    const MoeGgmlDispatchPlan plan = resolve_moe_ggml_dispatch(w1_dtype, w3_dtype, w2_dtype, kOp);
    validate_k_divisible(dim, w1_dtype, kOp, "dim");
    validate_k_divisible(dim, w3_dtype, kOp, "dim");
    validate_k_divisible(inter_dim, w2_dtype, kOp, "inter_dim");

    MoeGgmlScratchLayout layout{};
    layout.delegate_moe_mxfp4 = plan.delegate_moe_mxfp4;
    if (max_tokens == 0u || top_k == 0u || dim == 0u || inter_dim == 0u || num_experts == 0u) {
        return layout;
    }

    if (plan.delegate_moe_mxfp4) {
        layout.total_bytes = moe_mxfp4_workspace_bytes(max_tokens, top_k, dim, inter_dim, num_experts);
        return layout;
    }

    const std::size_t max_picks = checked_mul(max_tokens, top_k, "moe_ggml max_picks");
    const std::size_t ws_gate_up = plan.use_fused_gate_up
                                       ? query_ops_fused_workspace(plan.ops1, max_picks, inter_dim, dim, num_experts)
                                       : std::max(
                                             query_ops_workspace(plan.ops1, max_picks, inter_dim, dim, num_experts),
                                             query_ops_workspace(plan.ops3, max_picks, inter_dim, dim, num_experts));
    const std::size_t ws2 = query_ops_workspace(plan.ops2, max_picks, dim, inter_dim, num_experts);
    const std::size_t sub_ws = std::max(ws_gate_up, ws2);

    const std::size_t gate_bytes = align_up(
        checked_mul(checked_mul(max_picks, inter_dim, "moe_ggml gate"), sizeof(float), "moe_ggml gate bytes"),
        kMoeGgmlScratchAlign,
        "moe_ggml gate aligned");
    const std::size_t gate_up_bytes = plan.use_fused_gate_up ? 0u : checked_add(gate_bytes, gate_bytes, "moe_ggml g+u");
    const std::size_t y2_bytes = align_up(
        checked_mul(checked_mul(max_picks, dim, "moe_ggml y2"), sizeof(float), "moe_ggml y2 bytes"),
        kMoeGgmlScratchAlign,
        "moe_ggml y2 aligned");
    const std::size_t stage_bytes = std::max(gate_up_bytes, y2_bytes);

    std::size_t cursor = 0u;
    layout.expert_counts_off = alloc_slice(
        cursor, checked_mul(num_experts, sizeof(std::uint32_t), "moe_ggml expert_counts"), "moe_ggml expert_counts");
    layout.expert_offsets_off = alloc_slice(
        cursor,
        checked_mul(checked_add(num_experts, 1u, "moe_ggml e+1"), sizeof(std::int32_t), "moe_ggml expert_offsets"),
        "moe_ggml expert_offsets");
    layout.write_cursors_off = alloc_slice(
        cursor, checked_mul(num_experts, sizeof(std::uint32_t), "moe_ggml write_cursors"), "moe_ggml write_cursors");
    layout.sorted_tok_slot_off = alloc_slice(
        cursor, checked_mul(max_picks, sizeof(std::uint32_t), "moe_ggml sorted_tok_slot"), "moe_ggml sorted_tok_slot");
    layout.tok_sorted_pos_off = alloc_slice(
        cursor, checked_mul(max_picks, sizeof(std::int32_t), "moe_ggml tok_sorted_pos"), "moe_ggml tok_sorted_pos");
    layout.sorted_weights_off = alloc_slice(
        cursor, checked_mul(max_picks, sizeof(float), "moe_ggml sorted_weights"), "moe_ggml sorted_weights");
    layout.x_sorted_off = alloc_slice(
        cursor,
        checked_mul(checked_mul(max_picks, dim, "moe_ggml x_sorted"), sizeof(std::uint16_t), "moe_ggml x_sorted b"),
        "moe_ggml x_sorted");
    layout.h_bf16_off = alloc_slice(
        cursor,
        checked_mul(checked_mul(max_picks, inter_dim, "moe_ggml h_bf16"), sizeof(std::uint16_t), "moe_ggml h_bf16 b"),
        "moe_ggml h_bf16");
    layout.stage_buf_off = alloc_slice(cursor, stage_bytes, "moe_ggml stage_buf");
    layout.up_f32_off = checked_add(layout.stage_buf_off, gate_bytes, "moe_ggml up_f32_off");
    layout.sub_scratch_off = alloc_slice(cursor, sub_ws, "moe_ggml sub_scratch");
    layout.sub_scratch_bytes = align_up(sub_ws, kMoeGgmlScratchAlign, "moe_ggml sub_scratch aligned");
    layout.total_bytes = cursor;
    return layout;
}

QuantGemmValidated validate_quant_gemm_inputs(
    const MoeGgmlTensorMeta& x,
    const MoeGgmlTensorMeta& w,
    const MoeGgmlTensorMeta* out,
    const MoeGgmlTensorMeta* scratch,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::quant_gemm";
    validate_tensor_init_layout(x, kOp, "x");
    validate_tensor_rank(w, kOp, "w", 2u);

    if (x.dtype != DataType::BF16) {
        throw std::invalid_argument(
            std::string(kOp) + ": x must have dtype BF16, got " + std::string(dtype_name(x.dtype)));
    }

    const GpuQuantKernelOps* ops = resolve_gpu_quant_kernel(w.dtype, kOp, false);

    validate_same_device(w, x.device, kOp, "w");
    if (stream_device != nullptr && stream_device != x.device) {
        throw std::invalid_argument(std::string(kOp) + ": stream must belong to the same device as inputs");
    }

    const std::size_t m = flatten_leading_dims(*x.shape, kOp, "x");
    const std::size_t k = x.shape->dims().back();
    const std::size_t n = w.shape->dims()[0];
    const std::size_t w_k = w.shape->dims()[1];
    if (k != w_k) {
        throw std::invalid_argument(
            std::string(kOp) + ": K mismatch between x " + x.shape->to_string() + " and w " + w.shape->to_string());
    }
    validate_k_divisible(k, w.dtype, kOp, "K");

    DataType out_dtype = DataType::BF16;
    if (out != nullptr) {
        validate_tensor_init_layout(*out, kOp, "out");
        if (!is_supported_out_dtype(out->dtype)) {
            throw std::invalid_argument(
                std::string(kOp) + ": out must have dtype BF16 or F32, got " + std::string(dtype_name(out->dtype)));
        }
        validate_same_device(*out, x.device, kOp, "out");
        if (!leading_dims_match(*x.shape, *out->shape) || out->shape->dims().back() != n) {
            throw std::invalid_argument(
                std::string(kOp) + ": out shape " + out->shape->to_string() + " does not match x " +
                x.shape->to_string() + " and w " + w.shape->to_string());
        }
        check_no_alias(*out, x, kOp, "out", "x");
        check_no_alias(*out, w, kOp, "out", "w");
        out_dtype = out->dtype;
    }

    if (scratch != nullptr) {
        const std::size_t req = (m == 0u || n == 0u || k == 0u) ? 0u : query_ops_workspace(ops, m, n, k, 0u);
        validate_scratch_basic(*scratch, x.device, req, kOp);
        check_no_alias(*scratch, x, kOp, "scratch", "x");
        check_no_alias(*scratch, w, kOp, "scratch", "w");
        if (out != nullptr) {
            check_no_alias(*scratch, *out, kOp, "scratch", "out");
        }
    }

    return QuantGemmValidated{
        .m = m,
        .n = n,
        .k = k,
        .w_dtype = w.dtype,
        .out_dtype = out_dtype,
        .ops = ops,
    };
}

QuantGroupedGemmValidated validate_ggml_grouped_gemm_inputs(
    const MoeGgmlTensorMeta& x_sorted,
    const MoeGgmlTensorMeta& w_stacked,
    const MoeGgmlTensorMeta& expert_offsets,
    const MoeGgmlTensorMeta& out,
    const MoeGgmlTensorMeta* scratch,
    DataType expected_w_dtype,
    const void* stream_device,
    const char* op_name) {
    validate_tensor_rank(x_sorted, op_name, "x_sorted", 2u);
    validate_tensor_rank(w_stacked, op_name, "w_stacked", 3u);
    validate_tensor_rank(expert_offsets, op_name, "expert_offsets", 1u);
    validate_tensor_rank(out, op_name, "out", 2u);

    if (x_sorted.dtype != DataType::BF16) {
        throw std::invalid_argument(
            std::string(op_name) + ": x_sorted must have dtype BF16, got " + std::string(dtype_name(x_sorted.dtype)));
    }
    if (w_stacked.dtype != expected_w_dtype) {
        throw std::invalid_argument(
            std::string(op_name) + ": w_stacked must have dtype " + std::string(dtype_name(expected_w_dtype)) +
            ", got " + std::string(dtype_name(w_stacked.dtype)));
    }
    if (expert_offsets.dtype != DataType::I32) {
        throw std::invalid_argument(
            std::string(op_name) + ": expert_offsets must have dtype I32, got " +
            std::string(dtype_name(expert_offsets.dtype)));
    }
    if (!is_supported_out_dtype(out.dtype)) {
        throw std::invalid_argument(
            std::string(op_name) + ": out must have dtype BF16 or F32, got " + std::string(dtype_name(out.dtype)));
    }

    validate_same_device(w_stacked, x_sorted.device, op_name, "w_stacked");
    validate_same_device(expert_offsets, x_sorted.device, op_name, "expert_offsets");
    validate_same_device(out, x_sorted.device, op_name, "out");
    if (stream_device != nullptr && stream_device != x_sorted.device) {
        throw std::invalid_argument(std::string(op_name) + ": stream must belong to the same device as inputs");
    }

    const std::size_t s = x_sorted.shape->dims()[0];
    const std::size_t k = x_sorted.shape->dims()[1];
    const std::size_t e = w_stacked.shape->dims()[0];
    const std::size_t n = w_stacked.shape->dims()[1];
    const std::size_t w_k = w_stacked.shape->dims()[2];

    if (k != w_k) {
        throw std::invalid_argument(
            std::string(op_name) + ": K mismatch between x_sorted " + x_sorted.shape->to_string() + " and w_stacked " +
            w_stacked.shape->to_string());
    }
    validate_k_divisible(k, expected_w_dtype, op_name, "K");
    if (expert_offsets.shape->dims()[0] != e + 1u) {
        throw std::invalid_argument(
            std::string(op_name) + ": expert_offsets shape " + expert_offsets.shape->to_string() + " must be [" +
            std::to_string(e + 1u) + "]");
    }
    if (out.shape->dims()[0] != s || out.shape->dims()[1] != n) {
        throw std::invalid_argument(
            std::string(op_name) + ": out shape " + out.shape->to_string() + " must be [" + std::to_string(s) + ", " +
            std::to_string(n) + "]");
    }
    if (s > 0u && n > 0u && e == 0u) {
        throw std::invalid_argument(std::string(op_name) + ": num_experts must be >= 1 when rows > 0");
    }

    check_no_alias(out, x_sorted, op_name, "out", "x_sorted");
    check_no_alias(out, w_stacked, op_name, "out", "w_stacked");
    check_no_alias(out, expert_offsets, op_name, "out", "expert_offsets");

    if (scratch != nullptr) {
        const std::size_t req =
            compute_ggml_grouped_scratch_layout(s, n, k, e, block_elements_for(expected_w_dtype, op_name))
                .worklist_bytes;
        validate_scratch_basic(*scratch, x_sorted.device, req, op_name);
        check_no_alias(*scratch, x_sorted, op_name, "scratch", "x_sorted");
        check_no_alias(*scratch, w_stacked, op_name, "scratch", "w_stacked");
        check_no_alias(*scratch, expert_offsets, op_name, "scratch", "expert_offsets");
        check_no_alias(*scratch, out, op_name, "scratch", "out");
    }

    return QuantGroupedGemmValidated{
        .s = s,
        .e = e,
        .n = n,
        .k = k,
        .w_dtype = expected_w_dtype,
        .out_dtype = out.dtype,
    };
}

QuantGroupedGemmValidated validate_ggml_fused_gate_up_inputs(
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
    const char* op_name) {
    if (!std::isfinite(swiglu_limit)) {
        throw std::invalid_argument(std::string(op_name) + ": swiglu_limit must be finite");
    }
    validate_tensor_rank(x_sorted, op_name, "x_sorted", 2u);
    validate_tensor_rank(w1_stacked, op_name, "w1_stacked", 3u);
    validate_tensor_rank(w3_stacked, op_name, "w3_stacked", 3u);
    validate_tensor_rank(expert_offsets, op_name, "expert_offsets", 1u);
    validate_tensor_rank(sorted_weights, op_name, "sorted_weights", 1u);
    validate_tensor_rank(h_out, op_name, "h_out", 2u);

    if (x_sorted.dtype != DataType::BF16) {
        throw std::invalid_argument(std::string(op_name) + ": x_sorted must have dtype BF16");
    }
    if (w1_stacked.dtype != expected_w_dtype || w3_stacked.dtype != expected_w_dtype) {
        throw std::invalid_argument(
            std::string(op_name) + ": w1_stacked and w3_stacked must have dtype " +
            std::string(dtype_name(expected_w_dtype)));
    }
    if (expert_offsets.dtype != DataType::I32) {
        throw std::invalid_argument(std::string(op_name) + ": expert_offsets must have dtype I32");
    }
    if (sorted_weights.dtype != DataType::F32) {
        throw std::invalid_argument(std::string(op_name) + ": sorted_weights must have dtype F32");
    }
    if (h_out.dtype != DataType::BF16) {
        throw std::invalid_argument(std::string(op_name) + ": h_out must have dtype BF16");
    }

    validate_same_device(w1_stacked, x_sorted.device, op_name, "w1_stacked");
    validate_same_device(w3_stacked, x_sorted.device, op_name, "w3_stacked");
    validate_same_device(expert_offsets, x_sorted.device, op_name, "expert_offsets");
    validate_same_device(sorted_weights, x_sorted.device, op_name, "sorted_weights");
    validate_same_device(h_out, x_sorted.device, op_name, "h_out");
    if (stream_device != nullptr && stream_device != x_sorted.device) {
        throw std::invalid_argument(std::string(op_name) + ": stream must belong to the same device as inputs");
    }

    const std::size_t s = x_sorted.shape->dims()[0];
    const std::size_t k = x_sorted.shape->dims()[1];
    const std::size_t e = w1_stacked.shape->dims()[0];
    const std::size_t n = w1_stacked.shape->dims()[1];
    if (w1_stacked.shape->dims()[2] != k || w3_stacked.shape->dims()[0] != e || w3_stacked.shape->dims()[1] != n ||
        w3_stacked.shape->dims()[2] != k) {
        throw std::invalid_argument(std::string(op_name) + ": w1_stacked/w3_stacked shape mismatch");
    }
    validate_k_divisible(k, expected_w_dtype, op_name, "K");
    if (expert_offsets.shape->dims()[0] != e + 1u || sorted_weights.shape->dims()[0] != s ||
        h_out.shape->dims()[0] != s || h_out.shape->dims()[1] != n) {
        throw std::invalid_argument(std::string(op_name) + ": expert_offsets/sorted_weights/h_out shape mismatch");
    }
    if (s > 0u && n > 0u && e == 0u) {
        throw std::invalid_argument(std::string(op_name) + ": num_experts must be >= 1 when rows > 0");
    }

    check_no_alias(h_out, x_sorted, op_name, "h_out", "x_sorted");
    check_no_alias(h_out, w1_stacked, op_name, "h_out", "w1_stacked");
    check_no_alias(h_out, w3_stacked, op_name, "h_out", "w3_stacked");
    check_no_alias(h_out, expert_offsets, op_name, "h_out", "expert_offsets");
    check_no_alias(h_out, sorted_weights, op_name, "h_out", "sorted_weights");

    if (scratch != nullptr) {
        const std::size_t req =
            compute_ggml_grouped_scratch_layout(s, n, k, e, block_elements_for(expected_w_dtype, op_name)).total_bytes;
        validate_scratch_basic(*scratch, x_sorted.device, req, op_name);
        check_no_alias(*scratch, x_sorted, op_name, "scratch", "x_sorted");
        check_no_alias(*scratch, w1_stacked, op_name, "scratch", "w1_stacked");
        check_no_alias(*scratch, w3_stacked, op_name, "scratch", "w3_stacked");
        check_no_alias(*scratch, expert_offsets, op_name, "scratch", "expert_offsets");
        check_no_alias(*scratch, sorted_weights, op_name, "scratch", "sorted_weights");
        check_no_alias(*scratch, h_out, op_name, "scratch", "h_out");
    }

    return QuantGroupedGemmValidated{
        .s = s,
        .e = e,
        .n = n,
        .k = k,
        .w_dtype = expected_w_dtype,
        .out_dtype = h_out.dtype,
    };
}

MoeGgmlValidated validate_moe_ggml_inputs(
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
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::moe_ggml";
    if (!std::isfinite(swiglu_limit)) {
        throw std::invalid_argument(std::string(kOp) + ": swiglu_limit must be finite");
    }

    validate_tensor_rank(x, kOp, "x", 2u);
    validate_tensor_rank(w1, kOp, "w1", 3u);
    validate_tensor_rank(w3, kOp, "w3", 3u);
    validate_tensor_rank(w2, kOp, "w2", 3u);
    validate_tensor_rank(expert_ids, kOp, "expert_ids", 2u);
    validate_tensor_rank(router_weights, kOp, "router_weights", 2u);

    if (x.dtype != DataType::BF16) {
        throw std::invalid_argument(
            std::string(kOp) + ": x must have dtype BF16, got " + std::string(dtype_name(x.dtype)));
    }
    if (expert_ids.dtype != DataType::I32) {
        throw std::invalid_argument(
            std::string(kOp) + ": expert_ids must have dtype I32, got " + std::string(dtype_name(expert_ids.dtype)));
    }
    if (router_weights.dtype != DataType::F32 && router_weights.dtype != DataType::BF16) {
        throw std::invalid_argument(
            std::string(kOp) + ": router_weights must have dtype F32 or BF16, got " +
            std::string(dtype_name(router_weights.dtype)));
    }

    const MoeGgmlDispatchPlan plan = resolve_moe_ggml_dispatch(w1.dtype, w3.dtype, w2.dtype, kOp);

    validate_same_device(w1, x.device, kOp, "w1");
    validate_same_device(w3, x.device, kOp, "w3");
    validate_same_device(w2, x.device, kOp, "w2");
    validate_same_device(expert_ids, x.device, kOp, "expert_ids");
    validate_same_device(router_weights, x.device, kOp, "router_weights");
    if (stream_device != nullptr && stream_device != x.device) {
        throw std::invalid_argument(std::string(kOp) + ": stream must belong to the same device as inputs");
    }

    const std::size_t m = x.shape->dims()[0];
    const std::size_t dim = x.shape->dims()[1];
    const std::size_t w_experts = w1.shape->dims()[0];
    const std::size_t inter_dim = w1.shape->dims()[1];
    const std::size_t w1_dim = w1.shape->dims()[2];
    const std::size_t num_experts = (num_experts_param == 0u) ? w_experts : num_experts_param;

    if (w1_dim != dim) {
        throw std::invalid_argument(
            std::string(kOp) + ": w1 dim mismatch (" + std::to_string(w1_dim) + " != " + std::to_string(dim) + ")");
    }
    if (w3.shape->dims()[0] != w_experts || w3.shape->dims()[1] != inter_dim || w3.shape->dims()[2] != dim) {
        throw std::invalid_argument(
            std::string(kOp) + ": w3 shape " + w3.shape->to_string() + " does not match w1 " + w1.shape->to_string());
    }
    if (w2.shape->dims()[0] != w_experts || w2.shape->dims()[1] != dim || w2.shape->dims()[2] != inter_dim) {
        throw std::invalid_argument(
            std::string(kOp) + ": w2 shape " + w2.shape->to_string() + " must be [" + std::to_string(w_experts) + ", " +
            std::to_string(dim) + ", " + std::to_string(inter_dim) + "]");
    }
    if (num_experts > w_experts) {
        throw std::invalid_argument(
            std::string(kOp) + ": params.num_experts (" + std::to_string(num_experts) + ") exceeds w1.shape()[0] (" +
            std::to_string(w_experts) + ")");
    }
    if (m > 0u && dim > 0u && inter_dim > 0u && expert_ids.shape->dims()[1] > 0u && num_experts == 0u) {
        throw std::invalid_argument(std::string(kOp) + ": num_experts must be >= 1 when tokens and top_k are non-zero");
    }

    validate_k_divisible(dim, w1.dtype, kOp, "dim");
    validate_k_divisible(dim, w3.dtype, kOp, "dim");
    validate_k_divisible(inter_dim, w2.dtype, kOp, "inter_dim");

    const std::size_t top_k = expert_ids.shape->dims()[1];
    if (expert_ids.shape->dims()[0] != m) {
        throw std::invalid_argument(
            std::string(kOp) + ": expert_ids rows (" + std::to_string(expert_ids.shape->dims()[0]) + ") != x rows (" +
            std::to_string(m) + ")");
    }
    if (router_weights.shape->dims()[0] != m || router_weights.shape->dims()[1] != top_k) {
        throw std::invalid_argument(
            std::string(kOp) + ": router_weights shape " + router_weights.shape->to_string() +
            " does not match expert_ids " + expert_ids.shape->to_string());
    }

    if (active_tokens != nullptr) {
        validate_tensor_rank(*active_tokens, kOp, "active_tokens", 1u);
        if (active_tokens->dtype != DataType::I32) {
            throw std::invalid_argument(
                std::string(kOp) + ": active_tokens must have dtype I32, got " +
                std::string(dtype_name(active_tokens->dtype)));
        }
        if (active_tokens->shape->dims()[0] != 1u) {
            throw std::invalid_argument(
                std::string(kOp) + ": active_tokens must have shape [1], got " + active_tokens->shape->to_string());
        }
        validate_same_device(*active_tokens, x.device, kOp, "active_tokens");
    }

    DataType out_dtype = DataType::BF16;
    if (out != nullptr) {
        validate_tensor_rank(*out, kOp, "out", 2u);
        if (!is_supported_out_dtype(out->dtype)) {
            throw std::invalid_argument(
                std::string(kOp) + ": out must have dtype BF16 or F32, got " + std::string(dtype_name(out->dtype)));
        }
        validate_same_device(*out, x.device, kOp, "out");
        if (out->shape->dims()[0] != m || out->shape->dims()[1] != dim) {
            throw std::invalid_argument(
                std::string(kOp) + ": out shape " + out->shape->to_string() + " must be [" + std::to_string(m) + ", " +
                std::to_string(dim) + "]");
        }
        check_no_alias(*out, x, kOp, "out", "x");
        check_no_alias(*out, w1, kOp, "out", "w1");
        check_no_alias(*out, w3, kOp, "out", "w3");
        check_no_alias(*out, w2, kOp, "out", "w2");
        check_no_alias(*out, expert_ids, kOp, "out", "expert_ids");
        check_no_alias(*out, router_weights, kOp, "out", "router_weights");
        if (active_tokens != nullptr) {
            check_no_alias(*out, *active_tokens, kOp, "out", "active_tokens");
        }
        out_dtype = out->dtype;
    }

    if (scratch != nullptr) {
        const std::size_t req =
            compute_moe_ggml_scratch_layout(w1.dtype, w3.dtype, w2.dtype, m, top_k, dim, inter_dim, num_experts)
                .total_bytes;
        validate_scratch_basic(*scratch, x.device, req, kOp);
        check_no_alias(*scratch, x, kOp, "scratch", "x");
        check_no_alias(*scratch, w1, kOp, "scratch", "w1");
        check_no_alias(*scratch, w3, kOp, "scratch", "w3");
        check_no_alias(*scratch, w2, kOp, "scratch", "w2");
        check_no_alias(*scratch, expert_ids, kOp, "scratch", "expert_ids");
        check_no_alias(*scratch, router_weights, kOp, "scratch", "router_weights");
        if (out != nullptr) {
            check_no_alias(*scratch, *out, kOp, "scratch", "out");
        }
        if (active_tokens != nullptr) {
            check_no_alias(*scratch, *active_tokens, kOp, "scratch", "active_tokens");
        }
    }

    return MoeGgmlValidated{
        .m = m,
        .top_k = top_k,
        .dim = dim,
        .inter_dim = inter_dim,
        .num_experts = num_experts,
        .w1_dtype = w1.dtype,
        .w3_dtype = w3.dtype,
        .w2_dtype = w2.dtype,
        .router_weights_dtype = router_weights.dtype,
        .out_dtype = out_dtype,
        .swiglu_limit = swiglu_limit,
        .has_active_tokens = active_tokens != nullptr,
        .plan = plan,
    };
}

}  // namespace detail

std::size_t quant_gemm_workspace_bytes(DataType w_dtype, std::size_t max_tokens, std::size_t n, std::size_t k) {
    constexpr const char* kOp = "amiom::ops::quant_gemm_workspace_bytes";
    const GpuQuantKernelOps* ops = detail::resolve_gpu_quant_kernel(w_dtype, kOp, false);
    validate_k_divisible(k, w_dtype, kOp, "k");
    if (max_tokens == 0u || n == 0u || k == 0u) {
        return 0u;
    }
    return query_ops_workspace(ops, max_tokens, n, k, 0u);
}

std::size_t moe_ggml_workspace_bytes(
    DataType w1_dtype,
    DataType w3_dtype,
    DataType w2_dtype,
    std::size_t max_tokens,
    std::size_t top_k,
    std::size_t dim,
    std::size_t inter_dim,
    std::size_t num_experts) {
    return detail::compute_moe_ggml_scratch_layout(
               w1_dtype, w3_dtype, w2_dtype, max_tokens, top_k, dim, inter_dim, num_experts)
        .total_bytes;
}

void quant_gemm(const Tensor& x, const Tensor& w, Tensor& out, Tensor* scratch, Stream* stream) {
    const auto x_meta = detail::extract_meta(x);
    const auto w_meta = detail::extract_meta(w);
    const auto out_meta = detail::extract_meta(out);
    const auto scratch_meta = (scratch != nullptr) ? detail::extract_meta(*scratch) : detail::MoeGgmlTensorMeta{};
    const void* stream_dev = (stream != nullptr) ? &stream->device() : nullptr;

    const detail::QuantGemmValidated v = detail::validate_quant_gemm_inputs(
        x_meta, w_meta, &out_meta, scratch != nullptr ? &scratch_meta : nullptr, stream_dev);

    if (v.m == 0u || v.n == 0u) {
        return;
    }

    Device& dev = x.device();
    Stream& target_stream = (stream != nullptr) ? *stream : dev.compute_stream();
    if (v.k == 0u) {
        amiom::detail::ScopedDevice scoped(dev.ordinal());
        AMIOM_HIP_CHECK(hipMemsetAsync(out.data(), 0, out.byte_size(), target_stream.raw()));
        return;
    }

    v.ops->gemm(x, w, out, scratch, target_stream);
}

Tensor quant_gemm(const Tensor& x, const Tensor& w, Stream* stream) {
    const auto x_meta = detail::extract_meta(x);
    const auto w_meta = detail::extract_meta(w);
    const void* stream_dev = (stream != nullptr) ? &stream->device() : nullptr;

    const detail::QuantGemmValidated v =
        detail::validate_quant_gemm_inputs(x_meta, w_meta, nullptr, nullptr, stream_dev);

    Device& dev = x.device();
    Tensor out = create_device_tensor(make_output_shape_like(x.shape(), v.n), DataType::BF16, dev);
    quant_gemm(x, w, out, nullptr, stream);
    return out;
}

void moe_ggml(
    const Tensor& x,
    const Tensor& w1,
    const Tensor& w3,
    const Tensor& w2,
    const Tensor& expert_ids,
    const Tensor& router_weights,
    Tensor& out,
    Tensor& scratch,
    const MoeGgmlParams& params,
    Stream* stream) {
    const auto x_meta = detail::extract_meta(x);
    const auto w1_meta = detail::extract_meta(w1);
    const auto w3_meta = detail::extract_meta(w3);
    const auto w2_meta = detail::extract_meta(w2);
    const auto ids_meta = detail::extract_meta(expert_ids);
    const auto rw_meta = detail::extract_meta(router_weights);
    const auto out_meta = detail::extract_meta(out);
    const auto scratch_meta = detail::extract_meta(scratch);
    const auto act_meta =
        (params.active_tokens != nullptr) ? detail::extract_meta(*params.active_tokens) : detail::MoeGgmlTensorMeta{};
    const void* stream_dev = (stream != nullptr) ? &stream->device() : nullptr;

    const detail::MoeGgmlValidated v = detail::validate_moe_ggml_inputs(
        x_meta,
        w1_meta,
        w3_meta,
        w2_meta,
        ids_meta,
        rw_meta,
        &out_meta,
        &scratch_meta,
        params.swiglu_limit,
        params.num_experts,
        params.active_tokens != nullptr ? &act_meta : nullptr,
        stream_dev);

    if (v.m == 0u || v.dim == 0u) {
        return;
    }

    Device& dev = x.device();
    Stream& target_stream = (stream != nullptr) ? *stream : dev.compute_stream();

    // Registry-first MXFP4 delegation: all three matrices resolved to OP-MOE-MXFP4.
    if (v.plan.delegate_moe_mxfp4) {
        const MoeMxfp4Params mxfp4_params{
            .swiglu_limit = params.swiglu_limit,
            .num_experts = params.num_experts,
            .active_tokens = params.active_tokens,
        };
        moe_mxfp4(x, w1, w3, w2, expert_ids, router_weights, out, scratch, mxfp4_params, &target_stream);
        return;
    }

    amiom::detail::ScopedDevice scoped(dev.ordinal());
    const hipStream_t hip_stream = target_stream.raw();
    const auto* active_ptr =
        (params.active_tokens != nullptr) ? params.active_tokens->data_as<std::int32_t>() : nullptr;

    if (v.top_k == 0u || v.inter_dim == 0u) {
        detail::launch_moe_ggml_reduce_ascending_kernel(
            nullptr,
            expert_ids.data_as<std::int32_t>(),
            nullptr,
            active_ptr,
            v.m,
            0u,
            v.dim,
            out.data(),
            v.out_dtype,
            hip_stream);
        return;
    }

    const detail::MoeGgmlScratchLayout sl = detail::compute_moe_ggml_scratch_layout(
        v.w1_dtype, v.w3_dtype, v.w2_dtype, v.m, v.top_k, v.dim, v.inter_dim, v.num_experts);
    const std::size_t max_picks = v.m * v.top_k;

    auto* expert_counts = reinterpret_cast<std::uint32_t*>(scratch.data() + sl.expert_counts_off);
    auto* expert_offsets_ptr = reinterpret_cast<std::int32_t*>(scratch.data() + sl.expert_offsets_off);
    auto* write_cursors = reinterpret_cast<std::uint32_t*>(scratch.data() + sl.write_cursors_off);
    auto* sorted_tok_slot = reinterpret_cast<std::uint32_t*>(scratch.data() + sl.sorted_tok_slot_off);
    auto* tok_sorted_pos = reinterpret_cast<std::int32_t*>(scratch.data() + sl.tok_sorted_pos_off);
    auto* sorted_weights_ptr = reinterpret_cast<float*>(scratch.data() + sl.sorted_weights_off);

    // Zero-copy aligned views into scratch for registry-dispatched sub-ops (zero allocations).
    Tensor expert_offsets = scratch.view(sl.expert_offsets_off, Shape{v.num_experts + 1u}, DataType::I32);
    Tensor sorted_weights = scratch.view(sl.sorted_weights_off, Shape{max_picks}, DataType::F32);
    Tensor x_sorted = scratch.view(sl.x_sorted_off, Shape{max_picks, v.dim}, DataType::BF16);
    Tensor h_bf16 = scratch.view(sl.h_bf16_off, Shape{max_picks, v.inter_dim}, DataType::BF16);
    Tensor y2_f32 = scratch.view(sl.stage_buf_off, Shape{max_picks, v.dim}, DataType::F32);
    Tensor sub_scratch;
    Tensor* sub_scratch_ptr = nullptr;
    if (sl.sub_scratch_bytes > 0u) {
        sub_scratch = scratch.view(sl.sub_scratch_off, Shape{sl.sub_scratch_bytes}, DataType::U8);
        sub_scratch_ptr = &sub_scratch;
    }

    // Slice weights to [num_experts, ...] when params.num_experts < w.shape()[0].
    const Tensor w1_view = (v.num_experts == w1.shape().dims()[0])
                               ? w1
                               : w1.view(0u, Shape{v.num_experts, v.inter_dim, v.dim}, v.w1_dtype);
    const Tensor w3_view = (v.num_experts == w3.shape().dims()[0])
                               ? w3
                               : w3.view(0u, Shape{v.num_experts, v.inter_dim, v.dim}, v.w3_dtype);
    const Tensor w2_view = (v.num_experts == w2.shape().dims()[0])
                               ? w2
                               : w2.view(0u, Shape{v.num_experts, v.dim, v.inter_dim}, v.w2_dtype);

    // 1. Counting-sort live picks by expert_id (< 0 skipped; rows >= active_tokens skipped).
    detail::launch_moe_ggml_counting_sort_kernel(
        expert_ids.data_as<std::int32_t>(),
        active_ptr,
        v.m,
        v.top_k,
        v.num_experts,
        expert_counts,
        expert_offsets_ptr,
        write_cursors,
        sorted_tok_slot,
        tok_sorted_pos,
        hip_stream);

    // 2. Gather BF16 activations and F32 router weights into expert-sorted order.
    detail::launch_moe_ggml_gather_bf16_and_weights_kernel(
        x.data(),
        router_weights.data(),
        v.router_weights_dtype,
        sorted_tok_slot,
        expert_offsets_ptr,
        v.num_experts,
        max_picks,
        v.top_k,
        v.dim,
        x_sorted.data(),
        sorted_weights_ptr,
        hip_stream);

    // 3. Gate + Up projections + clamped F32 SwiGLU + pre-w2 router_weight -> h_bf16.
    if (v.plan.use_fused_gate_up) {
        v.plan.ops1->fused_gate_up_swiglu(
            x_sorted,
            w1_view,
            w3_view,
            expert_offsets,
            sorted_weights,
            v.swiglu_limit,
            h_bf16,
            sub_scratch_ptr,
            target_stream);
    } else {
        Tensor gate_f32 = scratch.view(sl.stage_buf_off, Shape{max_picks, v.inter_dim}, DataType::F32);
        Tensor up_f32 = scratch.view(sl.up_f32_off, Shape{max_picks, v.inter_dim}, DataType::F32);
        v.plan.ops1->grouped_gemm(x_sorted, w1_view, expert_offsets, gate_f32, sub_scratch_ptr, target_stream);
        v.plan.ops3->grouped_gemm(x_sorted, w3_view, expert_offsets, up_f32, sub_scratch_ptr, target_stream);
        detail::launch_moe_ggml_swiglu_weight_bf16_kernel(
            gate_f32.data_as<float>(),
            up_f32.data_as<float>(),
            sorted_weights_ptr,
            expert_offsets_ptr,
            v.num_experts,
            max_picks,
            v.inter_dim,
            v.swiglu_limit,
            h_bf16.data(),
            hip_stream);
    }

    // 4. Down projection (w2) into y2_f32 (reusing stage_buf).
    v.plan.ops2->grouped_gemm(h_bf16, w2_view, expert_offsets, y2_f32, sub_scratch_ptr, target_stream);

    // 5. Deterministic ascending-(expert_id, slot) F32 reduce -> out.dtype() (pad rows untouched).
    detail::launch_moe_ggml_reduce_ascending_kernel(
        y2_f32.data_as<float>(),
        expert_ids.data_as<std::int32_t>(),
        tok_sorted_pos,
        active_ptr,
        v.m,
        v.top_k,
        v.dim,
        out.data(),
        v.out_dtype,
        hip_stream);
}

Tensor moe_ggml(
    const Tensor& x,
    const Tensor& w1,
    const Tensor& w3,
    const Tensor& w2,
    const Tensor& expert_ids,
    const Tensor& router_weights,
    const MoeGgmlParams& params,
    Stream* stream) {
    const auto x_meta = detail::extract_meta(x);
    const auto w1_meta = detail::extract_meta(w1);
    const auto w3_meta = detail::extract_meta(w3);
    const auto w2_meta = detail::extract_meta(w2);
    const auto ids_meta = detail::extract_meta(expert_ids);
    const auto rw_meta = detail::extract_meta(router_weights);
    const auto act_meta =
        (params.active_tokens != nullptr) ? detail::extract_meta(*params.active_tokens) : detail::MoeGgmlTensorMeta{};
    const void* stream_dev = (stream != nullptr) ? &stream->device() : nullptr;

    const detail::MoeGgmlValidated v = detail::validate_moe_ggml_inputs(
        x_meta,
        w1_meta,
        w3_meta,
        w2_meta,
        ids_meta,
        rw_meta,
        nullptr,
        nullptr,
        params.swiglu_limit,
        params.num_experts,
        params.active_tokens != nullptr ? &act_meta : nullptr,
        stream_dev);

    Device& dev = x.device();
    Tensor out = create_device_tensor(Shape{v.m, v.dim}, DataType::BF16, dev);
    const std::size_t ws_bytes =
        moe_ggml_workspace_bytes(v.w1_dtype, v.w3_dtype, v.w2_dtype, v.m, v.top_k, v.dim, v.inter_dim, v.num_experts);
    Tensor scratch = create_device_tensor(Shape{ws_bytes > 0u ? ws_bytes : 256u}, DataType::U8, dev);
    moe_ggml(x, w1, w3, w2, expert_ids, router_weights, out, scratch, params, stream);
    return out;
}

}  // namespace amiom::ops
