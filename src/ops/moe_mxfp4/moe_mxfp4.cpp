// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/moe_mxfp4.hpp"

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
#include "ops/moe_mxfp4/moe_mxfp4_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace {

[[nodiscard]] std::size_t ceil_div(std::size_t num, std::size_t den) noexcept {
    return (num == 0u) ? 0u : ((num - 1u) / den + 1u);
}

[[nodiscard]] std::size_t checked_mul(std::size_t a, std::size_t b, const char* what) {
    if (a != 0u && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string("amiom::ops::moe_mxfp4: size overflow in ") + what);
    }
    return a * b;
}

[[nodiscard]] std::size_t checked_add(std::size_t a, std::size_t b, const char* what) {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        throw std::overflow_error(std::string("amiom::ops::moe_mxfp4: size overflow in ") + what);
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
    cursor = checked_add(cursor, align_up(bytes, detail::kMoeMxfp4ScratchAlign, what), what);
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
    if (blocks > detail::kMoeMxfp4MaxGridYz) {
        throw std::invalid_argument(
            std::string(op_name) + ": grid_y/z " + std::to_string(blocks) + " exceeds HIP launch limit (65535)");
    }
    return static_cast<std::uint32_t>(blocks);
}

[[nodiscard]] bool is_supported_out_dtype(DataType dt) noexcept { return dt == DataType::BF16 || dt == DataType::F32; }

[[nodiscard]] bool ranges_overlap(
    const detail::MoeMxfp4TensorMeta& lhs, const detail::MoeMxfp4TensorMeta& rhs) noexcept {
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

void validate_tensor_init_layout(const detail::MoeMxfp4TensorMeta& meta, const char* op_name, const char* arg_name) {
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
    const detail::MoeMxfp4TensorMeta& meta, const char* op_name, const char* arg_name, std::size_t expected_rank) {
    validate_tensor_init_layout(meta, op_name, arg_name);
    if (meta.shape->rank() != expected_rank) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must be rank-" + std::to_string(expected_rank) + ", got shape " +
            meta.shape->to_string());
    }
}

void validate_same_device(
    const detail::MoeMxfp4TensorMeta& meta, const void* expected_device, const char* op_name, const char* arg_name) {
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

[[nodiscard]] detail::MoeMxfp4TensorMeta extract_meta(const Tensor& tensor) noexcept {
    const auto& buf = tensor.buffer();
    const bool has_buf = static_cast<bool>(buf);
    return detail::MoeMxfp4TensorMeta{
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

void validate_scratch_basic(
    const detail::MoeMxfp4TensorMeta& scratch,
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
    if (required_bytes > 0u && (scratch.byte_offset % detail::kMoeMxfp4ScratchMinAlign) != 0u) {
        throw std::invalid_argument(
            std::string(op_name) + ": scratch byte_offset (" + std::to_string(scratch.byte_offset) +
            ") must be a multiple of " + std::to_string(detail::kMoeMxfp4ScratchMinAlign));
    }
}

void check_no_alias(
    const detail::MoeMxfp4TensorMeta& target,
    const detail::MoeMxfp4TensorMeta& other,
    const char* op_name,
    const char* target_name,
    const char* other_name) {
    if (ranges_overlap(target, other)) {
        throw std::invalid_argument(std::string(op_name) + ": " + target_name + " must not alias " + other_name);
    }
}

[[nodiscard]] std::byte* slice_ptr(Tensor& scratch, std::size_t offset) noexcept { return scratch.data() + offset; }

}  // namespace

namespace detail {

std::uint32_t select_decode_split_k(std::size_t m, std::size_t n, std::size_t k) noexcept {
    if (m != 1u || n == 0u || k == 0u || (k % kMoeMxfp4BlockElements) != 0u) {
        return 1u;
    }
    const std::size_t n_ctas = ceil_div(n, kMoeMxfp4DecodeColsPerCta);
    const std::size_t k_blocks = k / kMoeMxfp4BlockElements;
    if (n_ctas >= 256u || k_blocks < 16u) {
        return 1u;
    }
    std::uint32_t split_k = 1u;
    while (split_k < 8u && n_ctas * split_k < 256u && k_blocks >= 8u * static_cast<std::size_t>(split_k * 2u)) {
        split_k *= 2u;
    }
    return split_k;
}

MoeMxfp4GemmBackend select_gemm_backend(std::size_t m, std::size_t n, std::size_t k) noexcept {
    if (m == 0u || n == 0u) {
        return MoeMxfp4GemmBackend::Empty;
    }
    if (k == 0u) {
        return MoeMxfp4GemmBackend::ZeroOut;
    }
    if (m <= kMoeMxfp4DecodeMaxM) {
        return MoeMxfp4GemmBackend::DecodeGemv;
    }
    return MoeMxfp4GemmBackend::PrefillWmma;
}

MoeMxfp4LaunchConfig compute_decode_launch_config(std::size_t m, std::size_t n, std::uint32_t split_k) {
    if (m == 0u || n == 0u) {
        return MoeMxfp4LaunchConfig{0u, 0u, 0u, 0u};
    }
    if (split_k == 0u || (m > 1u && split_k != 1u)) {
        throw std::invalid_argument("amiom::ops::mxfp4_gemm: invalid decode split_k " + std::to_string(split_k));
    }
    const std::size_t n_blocks = ceil_div(n, kMoeMxfp4DecodeColsPerCta);
    return MoeMxfp4LaunchConfig{
        .grid_x = to_grid_dim_x(n_blocks, "amiom::ops::mxfp4_gemm"),
        .grid_y = to_grid_dim_yz(split_k, "amiom::ops::mxfp4_gemm"),
        .grid_z = 1u,
        .block_x = kMoeMxfp4DecodeThreads,
    };
}

MoeMxfp4LaunchConfig compute_wmma_launch_config(std::size_t m, std::size_t n) {
    if (m == 0u || n == 0u) {
        return MoeMxfp4LaunchConfig{0u, 0u, 0u, 0u};
    }
    const std::size_t n_tiles = ceil_div(n, kMoeMxfp4WmmaBn);
    const std::size_t m_tiles = ceil_div(m, kMoeMxfp4WmmaBm);
    return MoeMxfp4LaunchConfig{
        .grid_x = to_grid_dim_x(n_tiles, "amiom::ops::mxfp4_gemm"),
        .grid_y = to_grid_dim_yz(m_tiles, "amiom::ops::mxfp4_gemm"),
        .grid_z = 1u,
        .block_x = kMoeMxfp4WmmaThreads,
    };
}

Mxfp4GemmScratchLayout compute_mxfp4_gemm_scratch_layout(std::size_t max_tokens, std::size_t n, std::size_t k) {
    if (k % kMoeMxfp4BlockElements != 0u) {
        throw std::invalid_argument(
            "amiom::ops::mxfp4_gemm_workspace_bytes: k (" + std::to_string(k) + ") must be divisible by 32");
    }
    Mxfp4GemmScratchLayout layout{};
    if (max_tokens == 0u || n == 0u || k == 0u) {
        return layout;
    }

    const std::size_t k_blocks = k / kMoeMxfp4BlockElements;
    const std::size_t a_fp8_bytes = checked_mul(max_tokens, k, "mxfp4_gemm a_fp8");
    const std::size_t a_scales_bytes = checked_mul(max_tokens, k_blocks, "mxfp4_gemm a_scales");
    const std::uint32_t sk = select_decode_split_k(1u, n, k);
    const std::size_t split_k_raw =
        (sk > 1u) ? checked_mul(checked_mul(static_cast<std::size_t>(sk), n, "mxfp4_gemm split_k"), sizeof(float), "sk")
                  : 0u;
    const std::size_t split_k_aligned = align_up(split_k_raw, kMoeMxfp4ScratchAlign, "mxfp4_gemm split_k");

    std::size_t cursor = 0u;
    layout.a_fp8_off = alloc_slice(cursor, a_fp8_bytes, "mxfp4_gemm a_fp8");
    layout.a_scales_off = alloc_slice(cursor, a_scales_bytes, "mxfp4_gemm a_scales");
    layout.split_k_off = alloc_slice(cursor, split_k_aligned, "mxfp4_gemm split_k");
    layout.split_k_bytes = split_k_aligned;
    layout.total_bytes = cursor;
    layout.max_split_k = sk;
    return layout;
}

Mxfp4GroupedGemmScratchLayout compute_mxfp4_grouped_gemm_scratch_layout(
    std::size_t max_rows, std::size_t n, std::size_t k, std::size_t num_experts) {
    if (k % kMoeMxfp4BlockElements != 0u) {
        throw std::invalid_argument(
            "amiom::ops::mxfp4_grouped_gemm_workspace_bytes: k (" + std::to_string(k) + ") must be divisible by 32");
    }
    Mxfp4GroupedGemmScratchLayout layout{};
    if (max_rows == 0u || n == 0u || k == 0u || num_experts == 0u) {
        return layout;
    }

    const std::size_t k_blocks = k / kMoeMxfp4BlockElements;
    const std::size_t max_small = std::min(num_experts, max_rows);
    const std::size_t max_wmma = std::min(
        max_rows / (kMoeMxfp4DecodeMaxM + 1u),
        checked_add(num_experts, max_rows / kMoeMxfp4GroupedWmmaBm, "grouped max_wmma"));

    std::size_t cursor = 0u;
    layout.a_fp8_off = alloc_slice(cursor, checked_mul(max_rows, k, "grouped a_fp8"), "grouped a_fp8");
    layout.a_scales_off = alloc_slice(cursor, checked_mul(max_rows, k_blocks, "grouped a_scales"), "grouped a_scales");
    layout.tile_counts_off = alloc_slice(cursor, 2u * sizeof(std::uint32_t), "grouped tile_counts");
    layout.small_tiles_off =
        alloc_slice(cursor, checked_mul(max_small, sizeof(GroupedTile), "grouped small_tiles"), "grouped small_tiles");
    layout.wmma_tiles_off =
        alloc_slice(cursor, checked_mul(max_wmma, sizeof(GroupedTile), "grouped wmma_tiles"), "grouped wmma_tiles");
    layout.total_bytes = cursor;
    layout.max_small_tiles = max_small;
    layout.max_wmma_tiles = max_wmma;
    return layout;
}

MoeMxfp4ScratchLayout compute_moe_mxfp4_scratch_layout(
    std::size_t max_tokens, std::size_t top_k, std::size_t dim, std::size_t inter_dim, std::size_t num_experts) {
    if (dim % kMoeMxfp4BlockElements != 0u) {
        throw std::invalid_argument(
            "amiom::ops::moe_mxfp4_workspace_bytes: dim (" + std::to_string(dim) + ") must be divisible by 32");
    }
    if (inter_dim % kMoeMxfp4BlockElements != 0u) {
        throw std::invalid_argument(
            "amiom::ops::moe_mxfp4_workspace_bytes: inter_dim (" + std::to_string(inter_dim) +
            ") must be divisible by 32");
    }
    MoeMxfp4ScratchLayout layout{};
    if (max_tokens == 0u || top_k == 0u || dim == 0u || inter_dim == 0u || num_experts == 0u) {
        return layout;
    }

    const std::size_t max_picks = checked_mul(max_tokens, top_k, "moe max_picks");
    const std::size_t max_small = std::min(num_experts, max_picks);
    const std::size_t max_wmma = std::min(
        max_picks / (kMoeMxfp4DecodeMaxM + 1u),
        checked_add(num_experts, max_picks / kMoeMxfp4GroupedWmmaBm, "moe max_wmma"));

    const std::size_t dim_blocks = dim / kMoeMxfp4BlockElements;
    const std::size_t inter_blocks = inter_dim / kMoeMxfp4BlockElements;
    const std::size_t max_act_cols = std::max(dim, inter_dim);
    const std::size_t max_act_blocks = std::max(dim_blocks, inter_blocks);

    const std::size_t gate_bytes = align_up(
        checked_mul(checked_mul(max_picks, inter_dim, "moe gate"), sizeof(float), "moe gate bytes"),
        kMoeMxfp4ScratchAlign,
        "moe gate aligned");
    const std::size_t gate_up_bytes = checked_add(gate_bytes, gate_bytes, "moe gate+up");
    const std::size_t y2_bytes = align_up(
        checked_mul(checked_mul(max_picks, dim, "moe y2"), sizeof(float), "moe y2 bytes"),
        kMoeMxfp4ScratchAlign,
        "moe y2 aligned");
    const std::size_t stage_bytes = std::max(gate_up_bytes, y2_bytes);

    std::size_t cursor = 0u;
    layout.expert_counts_off =
        alloc_slice(cursor, checked_mul(num_experts, sizeof(std::uint32_t), "moe expert_counts"), "moe expert_counts");
    layout.expert_offsets_off = alloc_slice(
        cursor,
        checked_mul(checked_add(num_experts, 1u, "moe e+1"), sizeof(std::int32_t), "moe expert_offsets"),
        "moe expert_offsets");
    layout.write_cursors_off =
        alloc_slice(cursor, checked_mul(num_experts, sizeof(std::uint32_t), "moe write_cursors"), "moe write_cursors");
    layout.sorted_tok_slot_off = alloc_slice(
        cursor, checked_mul(max_picks, sizeof(std::uint32_t), "moe sorted_tok_slot"), "moe sorted_tok_slot");
    layout.tok_sorted_pos_off =
        alloc_slice(cursor, checked_mul(max_picks, sizeof(std::int32_t), "moe tok_sorted_pos"), "moe tok_sorted_pos");
    layout.tile_counts_off = alloc_slice(cursor, 2u * sizeof(std::uint32_t), "moe tile_counts");
    layout.small_tiles_off =
        alloc_slice(cursor, checked_mul(max_small, sizeof(GroupedTile), "moe small_tiles"), "moe small_tiles");
    layout.wmma_tiles_off =
        alloc_slice(cursor, checked_mul(max_wmma, sizeof(GroupedTile), "moe wmma_tiles"), "moe wmma_tiles");
    layout.x_fp8_off = alloc_slice(cursor, checked_mul(max_tokens, dim, "moe x_fp8"), "moe x_fp8");
    layout.x_scales_off = alloc_slice(cursor, checked_mul(max_tokens, dim_blocks, "moe x_scales"), "moe x_scales");
    layout.act_fp8_off = alloc_slice(cursor, checked_mul(max_picks, max_act_cols, "moe act_fp8"), "moe act_fp8");
    layout.act_scales_off =
        alloc_slice(cursor, checked_mul(max_picks, max_act_blocks, "moe act_scales"), "moe act_scales");
    layout.stage_buf_off = alloc_slice(cursor, stage_bytes, "moe stage_buf");
    layout.up_f32_off = checked_add(layout.stage_buf_off, gate_bytes, "moe up_f32_off");
    layout.total_bytes = cursor;
    layout.max_small_tiles = max_small;
    layout.max_wmma_tiles = max_wmma;
    return layout;
}

Mxfp4GemmValidated validate_mxfp4_gemm_inputs(
    const MoeMxfp4TensorMeta& x,
    const MoeMxfp4TensorMeta& w,
    const MoeMxfp4TensorMeta* out,
    const MoeMxfp4TensorMeta* scratch,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::mxfp4_gemm";
    validate_tensor_init_layout(x, kOp, "x");
    validate_tensor_rank(w, kOp, "w", 2u);

    if (x.dtype != DataType::BF16) {
        throw std::invalid_argument(
            std::string(kOp) + ": x must have dtype BF16, got " + std::string(dtype_name(x.dtype)));
    }
    if (w.dtype != DataType::MXFP4) {
        throw std::invalid_argument(
            std::string(kOp) + ": w must have dtype MXFP4, got " + std::string(dtype_name(w.dtype)));
    }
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
    if (k % kMoeMxfp4BlockElements != 0u) {
        throw std::invalid_argument(std::string(kOp) + ": K (" + std::to_string(k) + ") must be divisible by 32");
    }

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
        const std::size_t req = compute_mxfp4_gemm_scratch_layout(m, n, k).total_bytes;
        validate_scratch_basic(*scratch, x.device, req, kOp);
        check_no_alias(*scratch, x, kOp, "scratch", "x");
        check_no_alias(*scratch, w, kOp, "scratch", "w");
        if (out != nullptr) {
            check_no_alias(*scratch, *out, kOp, "scratch", "out");
        }
    }

    return Mxfp4GemmValidated{
        .m = m,
        .n = n,
        .k = k,
        .act_block_size = 32u,
        .a_scales_dtype = DataType::U8,
        .out_dtype = out_dtype,
    };
}

Mxfp4GemmValidated validate_mxfp4_gemm_fp8_inputs(
    const MoeMxfp4TensorMeta& a_fp8,
    const MoeMxfp4TensorMeta& a_scales,
    const MoeMxfp4TensorMeta& w,
    const MoeMxfp4TensorMeta* out,
    std::size_t act_block_size,
    const MoeMxfp4TensorMeta* scratch,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::mxfp4_gemm_fp8";
    if (act_block_size != 32u && act_block_size != 128u) {
        throw std::invalid_argument(
            std::string(kOp) + ": act_block_size must be 32 or 128, got " + std::to_string(act_block_size));
    }

    validate_tensor_init_layout(a_fp8, kOp, "a_fp8");
    validate_tensor_init_layout(a_scales, kOp, "a_scales");
    validate_tensor_rank(w, kOp, "w", 2u);

    if (a_fp8.dtype != DataType::F8_E4M3) {
        throw std::invalid_argument(
            std::string(kOp) + ": a_fp8 must have dtype F8_E4M3, got " + std::string(dtype_name(a_fp8.dtype)));
    }
    if (a_scales.dtype != DataType::U8 && a_scales.dtype != DataType::F32) {
        throw std::invalid_argument(
            std::string(kOp) + ": a_scales must have dtype U8 or F32, got " + std::string(dtype_name(a_scales.dtype)));
    }
    if (w.dtype != DataType::MXFP4) {
        throw std::invalid_argument(
            std::string(kOp) + ": w must have dtype MXFP4, got " + std::string(dtype_name(w.dtype)));
    }

    validate_same_device(a_scales, a_fp8.device, kOp, "a_scales");
    validate_same_device(w, a_fp8.device, kOp, "w");
    if (stream_device != nullptr && stream_device != a_fp8.device) {
        throw std::invalid_argument(std::string(kOp) + ": stream must belong to the same device as inputs");
    }

    const std::size_t m = flatten_leading_dims(*a_fp8.shape, kOp, "a_fp8");
    const std::size_t k = a_fp8.shape->dims().back();
    const std::size_t n = w.shape->dims()[0];
    const std::size_t w_k = w.shape->dims()[1];
    if (k != w_k) {
        throw std::invalid_argument(
            std::string(kOp) + ": K mismatch between a_fp8 " + a_fp8.shape->to_string() + " and w " +
            w.shape->to_string());
    }
    if (k % kMoeMxfp4BlockElements != 0u) {
        throw std::invalid_argument(std::string(kOp) + ": K (" + std::to_string(k) + ") must be divisible by 32");
    }
    if (k % act_block_size != 0u) {
        throw std::invalid_argument(
            std::string(kOp) + ": K (" + std::to_string(k) + ") must be divisible by act_block_size (" +
            std::to_string(act_block_size) + ")");
    }
    if (!leading_dims_match(*a_fp8.shape, *a_scales.shape) || a_scales.shape->dims().back() != k / act_block_size) {
        throw std::invalid_argument(
            std::string(kOp) + ": a_scales shape " + a_scales.shape->to_string() + " does not match a_fp8 " +
            a_fp8.shape->to_string() + " with act_block_size=" + std::to_string(act_block_size));
    }

    DataType out_dtype = DataType::BF16;
    if (out != nullptr) {
        validate_tensor_init_layout(*out, kOp, "out");
        if (!is_supported_out_dtype(out->dtype)) {
            throw std::invalid_argument(
                std::string(kOp) + ": out must have dtype BF16 or F32, got " + std::string(dtype_name(out->dtype)));
        }
        validate_same_device(*out, a_fp8.device, kOp, "out");
        if (!leading_dims_match(*a_fp8.shape, *out->shape) || out->shape->dims().back() != n) {
            throw std::invalid_argument(
                std::string(kOp) + ": out shape " + out->shape->to_string() + " does not match a_fp8 " +
                a_fp8.shape->to_string() + " and w " + w.shape->to_string());
        }
        check_no_alias(*out, a_fp8, kOp, "out", "a_fp8");
        check_no_alias(*out, a_scales, kOp, "out", "a_scales");
        check_no_alias(*out, w, kOp, "out", "w");
        out_dtype = out->dtype;
    }

    if (scratch != nullptr) {
        const std::uint32_t sk = select_decode_split_k(m, n, k);
        const std::size_t req = (sk > 1u) ? align_up(
                                                checked_mul(
                                                    checked_mul(static_cast<std::size_t>(sk), n, "fp8 split_k"),
                                                    sizeof(float),
                                                    "fp8 split_k bytes"),
                                                kMoeMxfp4ScratchAlign,
                                                "fp8 split_k aligned")
                                          : 0u;
        validate_scratch_basic(*scratch, a_fp8.device, req, kOp);
        check_no_alias(*scratch, a_fp8, kOp, "scratch", "a_fp8");
        check_no_alias(*scratch, a_scales, kOp, "scratch", "a_scales");
        check_no_alias(*scratch, w, kOp, "scratch", "w");
        if (out != nullptr) {
            check_no_alias(*scratch, *out, kOp, "scratch", "out");
        }
    }

    return Mxfp4GemmValidated{
        .m = m,
        .n = n,
        .k = k,
        .act_block_size = act_block_size,
        .a_scales_dtype = a_scales.dtype,
        .out_dtype = out_dtype,
    };
}

Mxfp4GroupedGemmValidated validate_mxfp4_grouped_gemm_inputs(
    const MoeMxfp4TensorMeta& x_sorted,
    const MoeMxfp4TensorMeta& w_stacked,
    const MoeMxfp4TensorMeta& expert_offsets,
    const MoeMxfp4TensorMeta& out,
    const MoeMxfp4TensorMeta* scratch,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::mxfp4_grouped_gemm";
    validate_tensor_rank(x_sorted, kOp, "x_sorted", 2u);
    validate_tensor_rank(w_stacked, kOp, "w_stacked", 3u);
    validate_tensor_rank(expert_offsets, kOp, "expert_offsets", 1u);
    validate_tensor_rank(out, kOp, "out", 2u);

    if (x_sorted.dtype != DataType::BF16) {
        throw std::invalid_argument(
            std::string(kOp) + ": x_sorted must have dtype BF16, got " + std::string(dtype_name(x_sorted.dtype)));
    }
    if (w_stacked.dtype != DataType::MXFP4) {
        throw std::invalid_argument(
            std::string(kOp) + ": w_stacked must have dtype MXFP4, got " + std::string(dtype_name(w_stacked.dtype)));
    }
    if (expert_offsets.dtype != DataType::I32) {
        throw std::invalid_argument(
            std::string(kOp) + ": expert_offsets must have dtype I32, got " +
            std::string(dtype_name(expert_offsets.dtype)));
    }
    if (!is_supported_out_dtype(out.dtype)) {
        throw std::invalid_argument(
            std::string(kOp) + ": out must have dtype BF16 or F32, got " + std::string(dtype_name(out.dtype)));
    }

    validate_same_device(w_stacked, x_sorted.device, kOp, "w_stacked");
    validate_same_device(expert_offsets, x_sorted.device, kOp, "expert_offsets");
    validate_same_device(out, x_sorted.device, kOp, "out");
    if (stream_device != nullptr && stream_device != x_sorted.device) {
        throw std::invalid_argument(std::string(kOp) + ": stream must belong to the same device as inputs");
    }

    const std::size_t s = x_sorted.shape->dims()[0];
    const std::size_t k = x_sorted.shape->dims()[1];
    const std::size_t e = w_stacked.shape->dims()[0];
    const std::size_t n = w_stacked.shape->dims()[1];
    const std::size_t w_k = w_stacked.shape->dims()[2];

    if (k != w_k) {
        throw std::invalid_argument(
            std::string(kOp) + ": K mismatch between x_sorted " + x_sorted.shape->to_string() + " and w_stacked " +
            w_stacked.shape->to_string());
    }
    if (k % kMoeMxfp4BlockElements != 0u) {
        throw std::invalid_argument(std::string(kOp) + ": K (" + std::to_string(k) + ") must be divisible by 32");
    }
    if (expert_offsets.shape->dims()[0] != e + 1u) {
        throw std::invalid_argument(
            std::string(kOp) + ": expert_offsets shape " + expert_offsets.shape->to_string() + " must be [" +
            std::to_string(e + 1u) + "]");
    }
    if (out.shape->dims()[0] != s || out.shape->dims()[1] != n) {
        throw std::invalid_argument(
            std::string(kOp) + ": out shape " + out.shape->to_string() + " must be [" + std::to_string(s) + ", " +
            std::to_string(n) + "]");
    }
    if (s > 0u && n > 0u && e == 0u) {
        throw std::invalid_argument(std::string(kOp) + ": num_experts must be >= 1 when rows > 0");
    }

    check_no_alias(out, x_sorted, kOp, "out", "x_sorted");
    check_no_alias(out, w_stacked, kOp, "out", "w_stacked");
    check_no_alias(out, expert_offsets, kOp, "out", "expert_offsets");

    if (scratch != nullptr) {
        const std::size_t req = compute_mxfp4_grouped_gemm_scratch_layout(s, n, k, e).total_bytes;
        validate_scratch_basic(*scratch, x_sorted.device, req, kOp);
        check_no_alias(*scratch, x_sorted, kOp, "scratch", "x_sorted");
        check_no_alias(*scratch, w_stacked, kOp, "scratch", "w_stacked");
        check_no_alias(*scratch, expert_offsets, kOp, "scratch", "expert_offsets");
        check_no_alias(*scratch, out, kOp, "scratch", "out");
    }

    return Mxfp4GroupedGemmValidated{
        .s = s,
        .e = e,
        .n = n,
        .k = k,
        .out_dtype = out.dtype,
    };
}

MoeMxfp4Validated validate_moe_mxfp4_inputs(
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
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::moe_mxfp4";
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
    if (w1.dtype != DataType::MXFP4 || w3.dtype != DataType::MXFP4 || w2.dtype != DataType::MXFP4) {
        throw std::invalid_argument(std::string(kOp) + ": w1, w3, and w2 must have dtype MXFP4");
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
    const std::size_t e_w = w1.shape->dims()[0];
    const std::size_t inter_dim = w1.shape->dims()[1];

    if (w1.shape->dims()[2] != dim) {
        throw std::invalid_argument(
            std::string(kOp) + ": w1 shape " + w1.shape->to_string() + " does not match x dim " + std::to_string(dim));
    }
    if (*w3.shape != *w1.shape) {
        throw std::invalid_argument(
            std::string(kOp) + ": w3 shape " + w3.shape->to_string() + " must match w1 shape " + w1.shape->to_string());
    }
    if (w2.shape->dims()[0] != e_w || w2.shape->dims()[1] != dim || w2.shape->dims()[2] != inter_dim) {
        throw std::invalid_argument(
            std::string(kOp) + ": w2 shape " + w2.shape->to_string() + " must be [" + std::to_string(e_w) + ", " +
            std::to_string(dim) + ", " + std::to_string(inter_dim) + "]");
    }
    if (dim % kMoeMxfp4BlockElements != 0u) {
        throw std::invalid_argument(std::string(kOp) + ": dim (" + std::to_string(dim) + ") must be divisible by 32");
    }
    if (inter_dim % kMoeMxfp4BlockElements != 0u) {
        throw std::invalid_argument(
            std::string(kOp) + ": inter_dim (" + std::to_string(inter_dim) + ") must be divisible by 32");
    }

    const std::size_t num_experts = (num_experts_param == 0u) ? e_w : num_experts_param;
    if (num_experts_param > e_w) {
        throw std::invalid_argument(
            std::string(kOp) + ": params.num_experts (" + std::to_string(num_experts_param) +
            ") exceeds w1.shape()[0] (" + std::to_string(e_w) + ")");
    }
    const std::size_t top_k = expert_ids.shape->dims()[1];
    if (expert_ids.shape->dims()[0] != m) {
        throw std::invalid_argument(
            std::string(kOp) + ": expert_ids shape " + expert_ids.shape->to_string() + " does not match x rows " +
            std::to_string(m));
    }
    if (*router_weights.shape != *expert_ids.shape) {
        throw std::invalid_argument(
            std::string(kOp) + ": router_weights shape " + router_weights.shape->to_string() +
            " must match expert_ids shape " + expert_ids.shape->to_string());
    }
    if (m > 0u && dim > 0u && top_k > 0u && inter_dim > 0u && num_experts == 0u) {
        throw std::invalid_argument(std::string(kOp) + ": num_experts must be >= 1 when active");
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
        const std::size_t req = compute_moe_mxfp4_scratch_layout(m, top_k, dim, inter_dim, num_experts).total_bytes;
        validate_scratch_basic(*scratch, x.device, req, kOp);
        check_no_alias(*scratch, x, kOp, "scratch", "x");
        check_no_alias(*scratch, w1, kOp, "scratch", "w1");
        check_no_alias(*scratch, w3, kOp, "scratch", "w3");
        check_no_alias(*scratch, w2, kOp, "scratch", "w2");
        check_no_alias(*scratch, expert_ids, kOp, "scratch", "expert_ids");
        check_no_alias(*scratch, router_weights, kOp, "scratch", "router_weights");
        if (active_tokens != nullptr) {
            check_no_alias(*scratch, *active_tokens, kOp, "scratch", "active_tokens");
        }
        if (out != nullptr) {
            check_no_alias(*scratch, *out, kOp, "scratch", "out");
        }
    }

    return MoeMxfp4Validated{
        .m = m,
        .top_k = top_k,
        .dim = dim,
        .inter_dim = inter_dim,
        .num_experts = num_experts,
        .router_weights_dtype = router_weights.dtype,
        .out_dtype = out_dtype,
        .swiglu_limit = swiglu_limit,
        .has_active_tokens = (active_tokens != nullptr),
    };
}

void repack_adjacent_fp4_to_block_mxfp4(
    std::span<const std::uint8_t> b_adj,
    std::span<const std::uint8_t> b_s,
    std::size_t n,
    std::size_t k,
    std::span<std::uint8_t> dst) {
    if (k % kMoeMxfp4BlockElements != 0u) {
        throw std::invalid_argument(
            "repack_adjacent_fp4_to_block_mxfp4: K (" + std::to_string(k) + ") must be divisible by 32");
    }
    const std::size_t k_blocks = k / kMoeMxfp4BlockElements;
    const std::size_t exp_adj = checked_mul(n, k / 2u, "repack b_adj");
    const std::size_t exp_s = checked_mul(n, k_blocks, "repack b_s");
    const std::size_t exp_dst =
        checked_mul(checked_mul(n, k_blocks, "repack blocks"), kMoeMxfp4BlockBytes, "repack dst");
    if (b_adj.size() != exp_adj) {
        throw std::invalid_argument(
            "repack_adjacent_fp4_to_block_mxfp4: b_adj size " + std::to_string(b_adj.size()) + " != expected " +
            std::to_string(exp_adj));
    }
    if (b_s.size() != exp_s) {
        throw std::invalid_argument(
            "repack_adjacent_fp4_to_block_mxfp4: b_s size " + std::to_string(b_s.size()) + " != expected " +
            std::to_string(exp_s));
    }
    if (dst.size() != exp_dst) {
        throw std::invalid_argument(
            "repack_adjacent_fp4_to_block_mxfp4: dst size " + std::to_string(dst.size()) + " != expected " +
            std::to_string(exp_dst));
    }

    for (std::size_t row = 0u; row < n; ++row) {
        const std::uint8_t* adj_row = b_adj.data() + row * (k / 2u);
        const std::uint8_t* sc_row = b_s.data() + row * k_blocks;
        std::uint8_t* dst_row = dst.data() + row * k_blocks * kMoeMxfp4BlockBytes;
        for (std::size_t kb = 0u; kb < k_blocks; ++kb) {
            const std::uint8_t* adj_blk = adj_row + kb * 16u;
            std::uint8_t* dst_blk = dst_row + kb * kMoeMxfp4BlockBytes;
            dst_blk[0] = sc_row[kb];
            // Adjacent low-nibble-first: elem 2*i = adj_blk[i] & 0xF, elem 2*i+1 = adj_blk[i] >> 4.
            // GGML block_mxfp4 split-half: qs[j] & 0xF = elem j, qs[j] >> 4 = elem j + 16.
            for (std::size_t j = 0u; j < 16u; ++j) {
                const std::uint8_t lo_byte = adj_blk[j >> 1];
                const std::uint8_t lo_nib =
                    ((j & 1u) == 0u) ? (lo_byte & 0x0Fu) : static_cast<std::uint8_t>(lo_byte >> 4);
                const std::uint8_t hi_idx = static_cast<std::uint8_t>(j + 16u);
                const std::uint8_t hi_byte = adj_blk[hi_idx >> 1];
                const std::uint8_t hi_nib =
                    ((hi_idx & 1u) == 0u) ? (hi_byte & 0x0Fu) : static_cast<std::uint8_t>(hi_byte >> 4);
                dst_blk[1u + j] = static_cast<std::uint8_t>(lo_nib | (hi_nib << 4));
            }
        }
    }
}

}  // namespace detail

std::size_t mxfp4_gemm_workspace_bytes(std::size_t max_tokens, std::size_t n, std::size_t k) {
    return detail::compute_mxfp4_gemm_scratch_layout(max_tokens, n, k).total_bytes;
}

std::size_t mxfp4_grouped_gemm_workspace_bytes(
    std::size_t max_rows, std::size_t n, std::size_t k, std::size_t num_experts) {
    return detail::compute_mxfp4_grouped_gemm_scratch_layout(max_rows, n, k, num_experts).total_bytes;
}

std::size_t moe_mxfp4_workspace_bytes(
    std::size_t max_tokens, std::size_t top_k, std::size_t dim, std::size_t inter_dim, std::size_t num_experts) {
    return detail::compute_moe_mxfp4_scratch_layout(max_tokens, top_k, dim, inter_dim, num_experts).total_bytes;
}

void mxfp4_gemm_fp8(
    const Tensor& a_fp8,
    const Tensor& a_scales,
    const Tensor& w,
    Tensor& out,
    std::size_t act_block_size,
    Tensor* scratch,
    Stream* stream) {
    const auto a_meta = extract_meta(a_fp8);
    const auto as_meta = extract_meta(a_scales);
    const auto w_meta = extract_meta(w);
    const auto out_meta = extract_meta(out);
    const auto scratch_meta = (scratch != nullptr) ? extract_meta(*scratch) : detail::MoeMxfp4TensorMeta{};
    const void* stream_dev = (stream != nullptr) ? &stream->device() : nullptr;

    const detail::Mxfp4GemmValidated v = detail::validate_mxfp4_gemm_fp8_inputs(
        a_meta, as_meta, w_meta, &out_meta, act_block_size, scratch != nullptr ? &scratch_meta : nullptr, stream_dev);

    const detail::MoeMxfp4GemmBackend backend = detail::select_gemm_backend(v.m, v.n, v.k);
    if (backend == detail::MoeMxfp4GemmBackend::Empty) {
        return;
    }

    Device& dev = a_fp8.device();
    Stream& target_stream = (stream != nullptr) ? *stream : dev.compute_stream();
    amiom::detail::ScopedDevice scoped(dev.ordinal());

    if (backend == detail::MoeMxfp4GemmBackend::ZeroOut) {
        AMIOM_HIP_CHECK(hipMemsetAsync(out.data(), 0, out.byte_size(), target_stream.raw()));
        return;
    }

    if (backend == detail::MoeMxfp4GemmBackend::DecodeGemv) {
        const std::uint32_t split_k = (scratch != nullptr) ? detail::select_decode_split_k(v.m, v.n, v.k) : 1u;
        void* split_k_buf = (split_k > 1u) ? static_cast<void*>(scratch->data()) : nullptr;
        detail::launch_mxfp4_gemm_decode_kernel(
            a_fp8.data(),
            a_scales.data(),
            v.a_scales_dtype,
            v.act_block_size,
            w.data(),
            out.data(),
            v.out_dtype,
            split_k_buf,
            v.m,
            v.n,
            v.k,
            split_k,
            target_stream.raw());
        return;
    }

    detail::launch_mxfp4_gemm_wmma_kernel(
        a_fp8.data(),
        a_scales.data(),
        v.a_scales_dtype,
        v.act_block_size,
        w.data(),
        out.data(),
        v.out_dtype,
        v.m,
        v.n,
        v.k,
        target_stream.raw());
}

Tensor mxfp4_gemm_fp8(
    const Tensor& a_fp8, const Tensor& a_scales, const Tensor& w, std::size_t act_block_size, Stream* stream) {
    const auto a_meta = extract_meta(a_fp8);
    const auto as_meta = extract_meta(a_scales);
    const auto w_meta = extract_meta(w);
    const void* stream_dev = (stream != nullptr) ? &stream->device() : nullptr;

    const detail::Mxfp4GemmValidated v =
        detail::validate_mxfp4_gemm_fp8_inputs(a_meta, as_meta, w_meta, nullptr, act_block_size, nullptr, stream_dev);

    Device& dev = a_fp8.device();
    Tensor out = create_device_tensor(make_output_shape_like(a_fp8.shape(), v.n), DataType::BF16, dev);
    const std::uint32_t sk = detail::select_decode_split_k(v.m, v.n, v.k);
    if (sk > 1u) {
        const std::size_t sk_bytes = detail::compute_mxfp4_gemm_scratch_layout(v.m, v.n, v.k).split_k_bytes;
        Tensor scratch = create_device_tensor(Shape{sk_bytes}, DataType::U8, dev);
        mxfp4_gemm_fp8(a_fp8, a_scales, w, out, act_block_size, &scratch, stream);
    } else {
        mxfp4_gemm_fp8(a_fp8, a_scales, w, out, act_block_size, nullptr, stream);
    }
    return out;
}

void mxfp4_gemm(const Tensor& x, const Tensor& w, Tensor& out, Tensor* scratch, Stream* stream) {
    const auto x_meta = extract_meta(x);
    const auto w_meta = extract_meta(w);
    const auto out_meta = extract_meta(out);
    const auto scratch_meta = (scratch != nullptr) ? extract_meta(*scratch) : detail::MoeMxfp4TensorMeta{};
    const void* stream_dev = (stream != nullptr) ? &stream->device() : nullptr;

    const detail::Mxfp4GemmValidated v = detail::validate_mxfp4_gemm_inputs(
        x_meta, w_meta, &out_meta, scratch != nullptr ? &scratch_meta : nullptr, stream_dev);

    const detail::MoeMxfp4GemmBackend backend = detail::select_gemm_backend(v.m, v.n, v.k);
    if (backend == detail::MoeMxfp4GemmBackend::Empty) {
        return;
    }

    Device& dev = x.device();
    Stream& target_stream = (stream != nullptr) ? *stream : dev.compute_stream();
    amiom::detail::ScopedDevice scoped(dev.ordinal());

    if (backend == detail::MoeMxfp4GemmBackend::ZeroOut) {
        AMIOM_HIP_CHECK(hipMemsetAsync(out.data(), 0, out.byte_size(), target_stream.raw()));
        return;
    }

    const detail::Mxfp4GemmScratchLayout sl = detail::compute_mxfp4_gemm_scratch_layout(v.m, v.n, v.k);
    Tensor owned_scratch;
    Tensor* ws = scratch;
    if (ws == nullptr) {
        owned_scratch = create_device_tensor(Shape{sl.total_bytes}, DataType::U8, dev);
        ws = &owned_scratch;
    }

    std::byte* a_fp8_ptr = slice_ptr(*ws, sl.a_fp8_off);
    std::byte* a_scales_ptr = slice_ptr(*ws, sl.a_scales_off);
    std::byte* split_k_ptr = (sl.max_split_k > 1u) ? slice_ptr(*ws, sl.split_k_off) : nullptr;

    detail::launch_quantize_bf16_to_fp8_e8m0_32_kernel(
        x.data(), a_fp8_ptr, a_scales_ptr, v.m, v.k, nullptr, target_stream.raw());

    if (backend == detail::MoeMxfp4GemmBackend::DecodeGemv) {
        const std::uint32_t split_k = detail::select_decode_split_k(v.m, v.n, v.k);
        detail::launch_mxfp4_gemm_decode_kernel(
            a_fp8_ptr,
            a_scales_ptr,
            DataType::U8,
            32u,
            w.data(),
            out.data(),
            v.out_dtype,
            (split_k > 1u) ? static_cast<void*>(split_k_ptr) : nullptr,
            v.m,
            v.n,
            v.k,
            split_k,
            target_stream.raw());
        return;
    }

    detail::launch_mxfp4_gemm_wmma_kernel(
        a_fp8_ptr,
        a_scales_ptr,
        DataType::U8,
        32u,
        w.data(),
        out.data(),
        v.out_dtype,
        v.m,
        v.n,
        v.k,
        target_stream.raw());
}

Tensor mxfp4_gemm(const Tensor& x, const Tensor& w, Stream* stream) {
    const auto x_meta = extract_meta(x);
    const auto w_meta = extract_meta(w);
    const void* stream_dev = (stream != nullptr) ? &stream->device() : nullptr;

    const detail::Mxfp4GemmValidated v =
        detail::validate_mxfp4_gemm_inputs(x_meta, w_meta, nullptr, nullptr, stream_dev);

    Device& dev = x.device();
    Tensor out = create_device_tensor(make_output_shape_like(x.shape(), v.n), DataType::BF16, dev);
    mxfp4_gemm(x, w, out, nullptr, stream);
    return out;
}

void mxfp4_grouped_gemm(
    const Tensor& x_sorted,
    const Tensor& w_stacked,
    const Tensor& expert_offsets,
    Tensor& out,
    Tensor* scratch,
    Stream* stream) {
    const auto x_meta = extract_meta(x_sorted);
    const auto w_meta = extract_meta(w_stacked);
    const auto off_meta = extract_meta(expert_offsets);
    const auto out_meta = extract_meta(out);
    const auto scratch_meta = (scratch != nullptr) ? extract_meta(*scratch) : detail::MoeMxfp4TensorMeta{};
    const void* stream_dev = (stream != nullptr) ? &stream->device() : nullptr;

    const detail::Mxfp4GroupedGemmValidated v = detail::validate_mxfp4_grouped_gemm_inputs(
        x_meta, w_meta, off_meta, out_meta, scratch != nullptr ? &scratch_meta : nullptr, stream_dev);

    if (v.s == 0u || v.n == 0u || v.e == 0u) {
        return;
    }

    Device& dev = x_sorted.device();
    Stream& target_stream = (stream != nullptr) ? *stream : dev.compute_stream();
    amiom::detail::ScopedDevice scoped(dev.ordinal());

    if (v.k == 0u) {
        AMIOM_HIP_CHECK(hipMemsetAsync(out.data(), 0, out.byte_size(), target_stream.raw()));
        return;
    }

    const detail::Mxfp4GroupedGemmScratchLayout sl =
        detail::compute_mxfp4_grouped_gemm_scratch_layout(v.s, v.n, v.k, v.e);
    Tensor owned_scratch;
    Tensor* ws = scratch;
    if (ws == nullptr) {
        owned_scratch = create_device_tensor(Shape{sl.total_bytes}, DataType::U8, dev);
        ws = &owned_scratch;
    }

    std::byte* a_fp8_ptr = slice_ptr(*ws, sl.a_fp8_off);
    std::byte* a_scales_ptr = slice_ptr(*ws, sl.a_scales_off);
    auto* tile_counts_ptr = reinterpret_cast<std::uint32_t*>(slice_ptr(*ws, sl.tile_counts_off));
    auto* small_tiles_ptr = reinterpret_cast<detail::GroupedTile*>(slice_ptr(*ws, sl.small_tiles_off));
    auto* wmma_tiles_ptr = reinterpret_cast<detail::GroupedTile*>(slice_ptr(*ws, sl.wmma_tiles_off));

    detail::launch_quantize_bf16_to_fp8_e8m0_32_kernel(
        x_sorted.data(), a_fp8_ptr, a_scales_ptr, v.s, v.k, nullptr, target_stream.raw());

    detail::launch_build_grouped_worklist_kernel(
        expert_offsets.data_as<std::int32_t>(),
        v.e,
        v.s,
        tile_counts_ptr,
        small_tiles_ptr,
        wmma_tiles_ptr,
        target_stream.raw());

    detail::launch_mxfp4_grouped_gemm_fp8_kernel(
        a_fp8_ptr,
        a_scales_ptr,
        w_stacked.data(),
        tile_counts_ptr,
        small_tiles_ptr,
        wmma_tiles_ptr,
        sl.max_small_tiles,
        sl.max_wmma_tiles,
        out.data(),
        v.out_dtype,
        v.n,
        v.k,
        target_stream.raw());
}

void moe_mxfp4(
    const Tensor& x,
    const Tensor& w1,
    const Tensor& w3,
    const Tensor& w2,
    const Tensor& expert_ids,
    const Tensor& router_weights,
    Tensor& out,
    Tensor& scratch,
    const MoeMxfp4Params& params,
    Stream* stream) {
    const auto x_meta = extract_meta(x);
    const auto w1_meta = extract_meta(w1);
    const auto w3_meta = extract_meta(w3);
    const auto w2_meta = extract_meta(w2);
    const auto ids_meta = extract_meta(expert_ids);
    const auto rw_meta = extract_meta(router_weights);
    const auto out_meta = extract_meta(out);
    const auto scratch_meta = extract_meta(scratch);
    const auto act_meta =
        (params.active_tokens != nullptr) ? extract_meta(*params.active_tokens) : detail::MoeMxfp4TensorMeta{};
    const void* stream_dev = (stream != nullptr) ? &stream->device() : nullptr;

    const detail::MoeMxfp4Validated v = detail::validate_moe_mxfp4_inputs(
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
    amiom::detail::ScopedDevice scoped(dev.ordinal());
    const hipStream_t hip_stream = target_stream.raw();
    const auto* active_ptr =
        (params.active_tokens != nullptr) ? params.active_tokens->data_as<std::int32_t>() : nullptr;

    if (v.top_k == 0u || v.inter_dim == 0u) {
        detail::launch_moe_reduce_ascending_kernel(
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

    const detail::MoeMxfp4ScratchLayout sl =
        detail::compute_moe_mxfp4_scratch_layout(v.m, v.top_k, v.dim, v.inter_dim, v.num_experts);
    const std::size_t max_picks = v.m * v.top_k;

    auto* expert_counts = reinterpret_cast<std::uint32_t*>(slice_ptr(scratch, sl.expert_counts_off));
    auto* expert_offsets = reinterpret_cast<std::int32_t*>(slice_ptr(scratch, sl.expert_offsets_off));
    auto* write_cursors = reinterpret_cast<std::uint32_t*>(slice_ptr(scratch, sl.write_cursors_off));
    auto* sorted_tok_slot = reinterpret_cast<std::uint32_t*>(slice_ptr(scratch, sl.sorted_tok_slot_off));
    auto* tok_sorted_pos = reinterpret_cast<std::int32_t*>(slice_ptr(scratch, sl.tok_sorted_pos_off));
    auto* tile_counts = reinterpret_cast<std::uint32_t*>(slice_ptr(scratch, sl.tile_counts_off));
    auto* small_tiles = reinterpret_cast<detail::GroupedTile*>(slice_ptr(scratch, sl.small_tiles_off));
    auto* wmma_tiles = reinterpret_cast<detail::GroupedTile*>(slice_ptr(scratch, sl.wmma_tiles_off));
    std::byte* x_fp8 = slice_ptr(scratch, sl.x_fp8_off);
    std::byte* x_scales = slice_ptr(scratch, sl.x_scales_off);
    std::byte* act_fp8 = slice_ptr(scratch, sl.act_fp8_off);
    std::byte* act_scales = slice_ptr(scratch, sl.act_scales_off);
    auto* gate_f32 = reinterpret_cast<float*>(slice_ptr(scratch, sl.stage_buf_off));
    auto* up_f32 = reinterpret_cast<float*>(slice_ptr(scratch, sl.up_f32_off));
    auto* y2_f32 = reinterpret_cast<float*>(slice_ptr(scratch, sl.stage_buf_off));

    // 1. Counting-sort live picks by expert_id (< 0 skipped; rows >= active_tokens skipped).
    detail::launch_moe_counting_sort_kernel(
        expert_ids.data_as<std::int32_t>(),
        active_ptr,
        v.m,
        v.top_k,
        v.num_experts,
        expert_counts,
        expert_offsets,
        write_cursors,
        sorted_tok_slot,
        tok_sorted_pos,
        hip_stream);

    // 2. Build small-bucket and WMMA worklists from expert_offsets.
    detail::launch_build_grouped_worklist_kernel(
        expert_offsets, v.num_experts, max_picks, tile_counts, small_tiles, wmma_tiles, hip_stream);

    // 3. Quantize x once [live_M, D] -> fp8_e8m0(32) and gather into sorted order.
    detail::launch_quantize_bf16_to_fp8_e8m0_32_kernel(x.data(), x_fp8, x_scales, v.m, v.dim, active_ptr, hip_stream);
    detail::launch_moe_gather_fp8_kernel(
        x_fp8,
        x_scales,
        sorted_tok_slot,
        expert_offsets,
        v.num_experts,
        max_picks,
        v.top_k,
        v.dim,
        act_fp8,
        act_scales,
        hip_stream);

    // 4. Grouped gate (w1) and up (w3) projections into F32 accumulators.
    detail::launch_mxfp4_grouped_gemm_fp8_kernel(
        act_fp8,
        act_scales,
        w1.data(),
        tile_counts,
        small_tiles,
        wmma_tiles,
        sl.max_small_tiles,
        sl.max_wmma_tiles,
        gate_f32,
        DataType::F32,
        v.inter_dim,
        v.dim,
        hip_stream);

    detail::launch_mxfp4_grouped_gemm_fp8_kernel(
        act_fp8,
        act_scales,
        w3.data(),
        tile_counts,
        small_tiles,
        wmma_tiles,
        sl.max_small_tiles,
        sl.max_wmma_tiles,
        up_f32,
        DataType::F32,
        v.inter_dim,
        v.dim,
        hip_stream);

    // 5. Fused clamped F32 SwiGLU + pre-w2 router_weight + fp8_e8m0(32) quantize into act_fp8/act_scales.
    detail::launch_moe_swiglu_quant_fp8_kernel(
        gate_f32,
        up_f32,
        router_weights.data(),
        v.router_weights_dtype,
        sorted_tok_slot,
        expert_offsets,
        v.num_experts,
        max_picks,
        v.inter_dim,
        v.swiglu_limit,
        act_fp8,
        act_scales,
        hip_stream);

    // 6. Grouped down (w2) projection into F32 (reusing gate+up stage buffer).
    detail::launch_mxfp4_grouped_gemm_fp8_kernel(
        act_fp8,
        act_scales,
        w2.data(),
        tile_counts,
        small_tiles,
        wmma_tiles,
        sl.max_small_tiles,
        sl.max_wmma_tiles,
        y2_f32,
        DataType::F32,
        v.dim,
        v.inter_dim,
        hip_stream);

    // 7. Deterministic ascending-(expert_id, slot) F32 reduce -> out.dtype() (rows >= live_M untouched).
    detail::launch_moe_reduce_ascending_kernel(
        y2_f32,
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

Tensor moe_mxfp4(
    const Tensor& x,
    const Tensor& w1,
    const Tensor& w3,
    const Tensor& w2,
    const Tensor& expert_ids,
    const Tensor& router_weights,
    const MoeMxfp4Params& params,
    Stream* stream) {
    const auto x_meta = extract_meta(x);
    const auto w1_meta = extract_meta(w1);
    const auto w3_meta = extract_meta(w3);
    const auto w2_meta = extract_meta(w2);
    const auto ids_meta = extract_meta(expert_ids);
    const auto rw_meta = extract_meta(router_weights);
    const auto act_meta =
        (params.active_tokens != nullptr) ? extract_meta(*params.active_tokens) : detail::MoeMxfp4TensorMeta{};
    const void* stream_dev = (stream != nullptr) ? &stream->device() : nullptr;

    const detail::MoeMxfp4Validated v = detail::validate_moe_mxfp4_inputs(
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
    const std::size_t ws_bytes = moe_mxfp4_workspace_bytes(v.m, v.top_k, v.dim, v.inter_dim, v.num_experts);
    Tensor scratch = create_device_tensor(Shape{ws_bytes}, DataType::U8, dev);
    moe_mxfp4(x, w1, w3, w2, expert_ids, router_weights, out, scratch, params, stream);
    return out;
}

}  // namespace amiom::ops
