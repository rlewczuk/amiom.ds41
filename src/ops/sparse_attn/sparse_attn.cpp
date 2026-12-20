// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/sparse_attn.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "ops/sparse_attn/sparse_attn_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace detail {

namespace {

[[nodiscard]] bool is_valid_kv_encoding(KvEncoding enc) noexcept {
    return enc == KvEncoding::Bf16 || enc == KvEncoding::Fp4E4m3 || enc == KvEncoding::Fp8E8m0;
}

[[nodiscard]] DataType expected_kv_dtype(KvEncoding enc) noexcept {
    return (enc == KvEncoding::Bf16) ? DataType::BF16 : DataType::U8;
}

[[nodiscard]] std::size_t expected_kv_width(KvEncoding enc) noexcept {
    switch (enc) {
        case KvEncoding::Bf16: return kSparseAttnHeadDim;
        case KvEncoding::Fp4E4m3: return kKvFp4E4m3RowBytes;
        case KvEncoding::Fp8E8m0: return kKvFp8E8m0RowBytes;
    }
    return 0u;
}

[[nodiscard]] bool ranges_overlap(const SparseAttnTensorMeta& lhs, const SparseAttnTensorMeta& rhs) noexcept {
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

void reject_if_overlap(
    const SparseAttnTensorMeta& lhs,
    const char* lhs_name,
    const SparseAttnTensorMeta& rhs,
    const char* rhs_name,
    const char* op_name) {
    if (ranges_overlap(lhs, rhs)) {
        throw std::invalid_argument(std::string(op_name) + ": " + lhs_name + " must not alias " + rhs_name);
    }
}

[[nodiscard]] std::size_t checked_mul(std::size_t a, std::size_t b, const char* op_name) {
    if (a != 0u && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(op_name) + ": size calculation overflow");
    }
    return a * b;
}

void validate_initialized_row_major(const SparseAttnTensorMeta& meta, const char* op_name, const char* arg_name) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(std::string(op_name) + ": " + arg_name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
}

void validate_kv_tensor(
    const SparseAttnTensorMeta& kv,
    KvEncoding enc,
    std::size_t q_rank,
    std::size_t batch_size,
    const void* q_device,
    const char* op_name,
    const char* arg_name,
    std::size_t& out_num_rows) {
    if (!is_valid_kv_encoding(enc)) {
        throw std::invalid_argument(std::string(op_name) + ": unknown KvEncoding for " + arg_name);
    }
    validate_initialized_row_major(kv, op_name, arg_name);
    if (kv.device != q_device) {
        throw std::invalid_argument(std::string(op_name) + ": " + arg_name + " must reside on the same device as q");
    }
    const DataType req_dt = expected_kv_dtype(enc);
    if (kv.dtype != req_dt) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " dtype mismatch (expected " + std::string(dtype_name(req_dt)) +
            ", got " + std::string(dtype_name(kv.dtype)) + ")");
    }
    if (req_dt == DataType::BF16 && (kv.byte_offset & 1u) != 0u) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " byte_offset must be 2-byte aligned for BF16");
    }
    const std::size_t expected_rank = q_rank - 1u;
    if (kv.shape->rank() != expected_rank) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must be rank-" + std::to_string(expected_rank) +
            " matching q, got shape " + kv.shape->to_string());
    }
    const std::size_t width = expected_kv_width(enc);
    if (q_rank == 4u) {
        if ((*kv.shape)[0] != batch_size) {
            throw std::invalid_argument(
                std::string(op_name) + ": " + arg_name + " batch dimension " + std::to_string((*kv.shape)[0]) +
                " does not match q batch " + std::to_string(batch_size));
        }
        out_num_rows = (*kv.shape)[1];
        if ((*kv.shape)[2] != width) {
            throw std::invalid_argument(
                std::string(op_name) + ": " + arg_name + " width must be " + std::to_string(width) + ", got " +
                std::to_string((*kv.shape)[2]));
        }
    } else {
        out_num_rows = (*kv.shape)[0];
        if ((*kv.shape)[1] != width) {
            throw std::invalid_argument(
                std::string(op_name) + ": " + arg_name + " width must be " + std::to_string(width) + ", got " +
                std::to_string((*kv.shape)[1]));
        }
    }
}

SparseAttnValidatedSpec validate_common(
    const SparseAttnTensorMeta& q,
    const SparseAttnTensorMeta& kv0,
    const SparseAttnTensorMeta* kv1,
    const SparseAttnTensorMeta& attn_sink,
    const SparseAttnTensorMeta& topk_idxs,
    const SparseAttnTensorMeta* out,
    bool is_dual,
    std::size_t window_offset,
    KvEncoding enc0,
    KvEncoding enc1,
    float softmax_scale,
    const SparseAttnTensorMeta* workspace,
    const void* stream_device,
    const char* op_name) {
    validate_initialized_row_major(q, op_name, "q");
    if (q.dtype != DataType::BF16) {
        throw std::invalid_argument(
            std::string(op_name) + ": q must have dtype BF16, got " + std::string(dtype_name(q.dtype)));
    }
    if ((q.byte_offset & 1u) != 0u) {
        throw std::invalid_argument(std::string(op_name) + ": q byte_offset must be 2-byte aligned for BF16");
    }
    const std::size_t q_rank = q.shape->rank();
    if (q_rank != 3u && q_rank != 4u) {
        throw std::invalid_argument(
            std::string(op_name) + ": q must be rank-3 [M, H, 512] or rank-4 [B, M, H, 512], got shape " +
            q.shape->to_string());
    }

    const std::size_t batch_size = (q_rank == 4u) ? (*q.shape)[0] : 1u;
    const std::size_t query_rows = (q_rank == 4u) ? (*q.shape)[1] : (*q.shape)[0];
    const std::size_t num_heads = (q_rank == 4u) ? (*q.shape)[2] : (*q.shape)[1];
    const std::size_t head_dim = (q_rank == 4u) ? (*q.shape)[3] : (*q.shape)[2];

    if (num_heads == 0u) {
        throw std::invalid_argument(
            std::string(op_name) + ": q num_heads must be >= 1, got shape " + q.shape->to_string());
    }
    if (head_dim != kSparseAttnHeadDim) {
        throw std::invalid_argument(
            std::string(op_name) + ": q head_dim must be " + std::to_string(kSparseAttnHeadDim) + ", got " +
            std::to_string(head_dim));
    }
    if (!std::isfinite(softmax_scale)) {
        throw std::invalid_argument(std::string(op_name) + ": softmax_scale must be finite");
    }
    if (stream_device != nullptr && stream_device != q.device) {
        throw std::invalid_argument(std::string(op_name) + ": stream must belong to the same device as q");
    }

    std::size_t n_swa = 0u;
    std::size_t n_global = 0u;
    validate_kv_tensor(kv0, enc0, q_rank, batch_size, q.device, op_name, is_dual ? "swa_kv" : "kv", n_swa);
    if (is_dual) {
        if (kv1 == nullptr) {
            throw std::invalid_argument(std::string(op_name) + ": global_kv must be provided");
        }
        validate_kv_tensor(*kv1, enc1, q_rank, batch_size, q.device, op_name, "global_kv", n_global);
        if (window_offset > n_swa) {
            throw std::invalid_argument(
                std::string(op_name) + ": window_offset (" + std::to_string(window_offset) + ") exceeds swa_kv rows (" +
                std::to_string(n_swa) + ")");
        }
        if (window_offset > std::numeric_limits<std::size_t>::max() - n_global) {
            throw std::overflow_error(std::string(op_name) + ": window_offset + global_kv rows overflow");
        }
    } else {
        window_offset = n_swa;
    }

    validate_initialized_row_major(attn_sink, op_name, "attn_sink");
    if (attn_sink.device != q.device) {
        throw std::invalid_argument(std::string(op_name) + ": attn_sink must reside on the same device as q");
    }
    if (attn_sink.dtype != DataType::F32) {
        throw std::invalid_argument(
            std::string(op_name) + ": attn_sink must have dtype F32, got " + std::string(dtype_name(attn_sink.dtype)));
    }
    if ((attn_sink.byte_offset & 3u) != 0u) {
        throw std::invalid_argument(std::string(op_name) + ": attn_sink byte_offset must be 4-byte aligned for F32");
    }
    if (attn_sink.shape->rank() != 1u || (*attn_sink.shape)[0] != num_heads) {
        throw std::invalid_argument(
            std::string(op_name) + ": attn_sink must have shape [" + std::to_string(num_heads) + "], got " +
            attn_sink.shape->to_string());
    }

    validate_initialized_row_major(topk_idxs, op_name, "topk_idxs");
    if (topk_idxs.device != q.device) {
        throw std::invalid_argument(std::string(op_name) + ": topk_idxs must reside on the same device as q");
    }
    if (topk_idxs.dtype != DataType::I32) {
        throw std::invalid_argument(
            std::string(op_name) + ": topk_idxs must have dtype I32, got " + std::string(dtype_name(topk_idxs.dtype)));
    }
    if ((topk_idxs.byte_offset & 3u) != 0u) {
        throw std::invalid_argument(std::string(op_name) + ": topk_idxs byte_offset must be 4-byte aligned for I32");
    }
    const std::size_t expected_idx_rank = q_rank - 1u;
    if (topk_idxs.shape->rank() != expected_idx_rank) {
        throw std::invalid_argument(
            std::string(op_name) + ": topk_idxs must be rank-" + std::to_string(expected_idx_rank) +
            " matching q, got shape " + topk_idxs.shape->to_string());
    }
    std::size_t k_idx = 0u;
    if (q_rank == 4u) {
        if ((*topk_idxs.shape)[0] != batch_size || (*topk_idxs.shape)[1] != query_rows) {
            throw std::invalid_argument(
                std::string(op_name) + ": topk_idxs leading dims must match q [B, M], got " +
                topk_idxs.shape->to_string());
        }
        k_idx = (*topk_idxs.shape)[2];
    } else {
        if ((*topk_idxs.shape)[0] != query_rows) {
            throw std::invalid_argument(
                std::string(op_name) + ": topk_idxs leading dim must match q [M], got " + topk_idxs.shape->to_string());
        }
        k_idx = (*topk_idxs.shape)[1];
    }

    if (out != nullptr) {
        validate_initialized_row_major(*out, op_name, "out");
        if (out->device != q.device) {
            throw std::invalid_argument(std::string(op_name) + ": out must reside on the same device as q");
        }
        if (out->dtype != DataType::BF16) {
            throw std::invalid_argument(
                std::string(op_name) + ": out must have dtype BF16, got " + std::string(dtype_name(out->dtype)));
        }
        if ((out->byte_offset & 1u) != 0u) {
            throw std::invalid_argument(std::string(op_name) + ": out byte_offset must be 2-byte aligned for BF16");
        }
        if (*out->shape != *q.shape) {
            throw std::invalid_argument(
                std::string(op_name) + ": out shape mismatch (expected " + q.shape->to_string() + ", got " +
                out->shape->to_string() + ")");
        }
        const char* kv0_name = is_dual ? "swa_kv" : "kv";
        reject_if_overlap(*out, "out", q, "q", op_name);
        reject_if_overlap(*out, "out", kv0, kv0_name, op_name);
        if (kv1 != nullptr) {
            reject_if_overlap(*out, "out", *kv1, "global_kv", op_name);
        }
        reject_if_overlap(*out, "out", attn_sink, "attn_sink", op_name);
        reject_if_overlap(*out, "out", topk_idxs, "topk_idxs", op_name);
    }

    const bool allow_split_k = (out == nullptr) || (workspace != nullptr);
    const std::uint32_t nsplit =
        allow_split_k ? compute_sparse_attn_decode_splits(batch_size, query_rows, k_idx, num_heads) : 1u;
    const std::size_t req_ws_bytes =
        allow_split_k ? compute_sparse_attn_workspace_bytes(batch_size, query_rows, k_idx, num_heads) : 0u;

    if (workspace != nullptr) {
        validate_initialized_row_major(*workspace, op_name, "workspace");
        if (workspace->device != q.device) {
            throw std::invalid_argument(std::string(op_name) + ": workspace must reside on the same device as q");
        }
        if (workspace->dtype != DataType::U8) {
            throw std::invalid_argument(
                std::string(op_name) + ": workspace must have dtype U8, got " +
                std::string(dtype_name(workspace->dtype)));
        }
        if (workspace->shape->rank() != 1u) {
            throw std::invalid_argument(
                std::string(op_name) + ": workspace must be rank-1 U8, got shape " + workspace->shape->to_string());
        }
        if (workspace->byte_size < req_ws_bytes) {
            throw std::invalid_argument(
                std::string(op_name) + ": workspace size " + std::to_string(workspace->byte_size) +
                " B is smaller than required " + std::to_string(req_ws_bytes) + " B");
        }
        if (req_ws_bytes > 0u && (workspace->byte_offset & 3u) != 0u) {
            throw std::invalid_argument(
                std::string(op_name) + ": workspace byte_offset must be 4-byte aligned when split-K is active");
        }
        const char* kv0_name = is_dual ? "swa_kv" : "kv";
        reject_if_overlap(*workspace, "workspace", q, "q", op_name);
        reject_if_overlap(*workspace, "workspace", kv0, kv0_name, op_name);
        if (kv1 != nullptr) {
            reject_if_overlap(*workspace, "workspace", *kv1, "global_kv", op_name);
        }
        reject_if_overlap(*workspace, "workspace", attn_sink, "attn_sink", op_name);
        reject_if_overlap(*workspace, "workspace", topk_idxs, "topk_idxs", op_name);
        if (out != nullptr) {
            reject_if_overlap(*workspace, "workspace", *out, "out", op_name);
        }
    }

    return SparseAttnValidatedSpec{
        .batch_size = batch_size,
        .query_rows = query_rows,
        .num_heads = num_heads,
        .k_idx = k_idx,
        .n_swa = n_swa,
        .n_global = n_global,
        .window_offset = window_offset,
        .required_workspace_bytes = req_ws_bytes,
        .nsplit = nsplit,
        .is_dual = is_dual,
        .swa_encoding = enc0,
        .global_encoding = is_dual ? enc1 : enc0,
        .is_empty = (batch_size == 0u || query_rows == 0u),
    };
}

}  // namespace

std::uint32_t compute_sparse_attn_decode_splits(
    std::size_t batch_size, std::size_t query_rows, std::size_t k_idx, std::size_t num_heads) {
    if (num_heads == 0u) {
        throw std::invalid_argument("amiom::ops::sparse_attn: num_heads must be >= 1");
    }
    if (batch_size == 0u || query_rows != 1u || k_idx < 2u * kSparseAttnMinSlotsPerSplit) {
        return 1u;
    }
    const std::size_t head_groups = (num_heads - 1u) / static_cast<std::size_t>(kSparseAttnDecodeHeadsPerBlock) + 1u;
    if (batch_size >= kSparseAttnTargetDecodeCtas || head_groups >= kSparseAttnTargetDecodeCtas ||
        batch_size > kSparseAttnTargetDecodeCtas / head_groups) {
        return 1u;
    }
    const std::size_t base_ctas = batch_size * head_groups;
    if (base_ctas >= kSparseAttnTargetDecodeCtas) {
        return 1u;
    }
    const std::size_t want_splits = (kSparseAttnTargetDecodeCtas + base_ctas - 1u) / base_ctas;
    const std::size_t max_by_k = k_idx / kSparseAttnMinSlotsPerSplit;
    const std::size_t nsplit = std::min({want_splits, max_by_k, static_cast<std::size_t>(kSparseAttnMaxDecodeSplits)});
    return static_cast<std::uint32_t>(std::max<std::size_t>(1u, nsplit));
}

std::size_t compute_sparse_attn_workspace_bytes(
    std::size_t batch_size, std::size_t query_rows, std::size_t k_idx, std::size_t num_heads) {
    const std::uint32_t nsplit = compute_sparse_attn_decode_splits(batch_size, query_rows, k_idx, num_heads);
    if (nsplit <= 1u || batch_size == 0u || query_rows != 1u) {
        return 0u;
    }
    constexpr const char* kOp = "amiom::ops::sparse_attn_workspace_bytes";
    const std::size_t batch_splits = checked_mul(batch_size, static_cast<std::size_t>(nsplit), kOp);
    const std::size_t partials = checked_mul(batch_splits, num_heads, kOp);
    return checked_mul(partials, kSparseAttnPartialBytes, kOp);
}

SparseAttnLaunchConfig compute_sparse_attn_launch_config(
    std::size_t batch_size, std::size_t query_rows, std::size_t k_idx, std::size_t num_heads, bool allow_split_k) {
    if (num_heads == 0u) {
        throw std::invalid_argument("amiom::ops::sparse_attn: num_heads must be >= 1");
    }
    if (batch_size == 0u || query_rows == 0u) {
        return SparseAttnLaunchConfig{};
    }

    if (query_rows == 1u) {
        const std::uint32_t nsplit =
            allow_split_k ? compute_sparse_attn_decode_splits(batch_size, query_rows, k_idx, num_heads) : 1u;
        const std::size_t head_groups =
            (num_heads - 1u) / static_cast<std::size_t>(kSparseAttnDecodeHeadsPerBlock) + 1u;
        if (head_groups > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
            throw std::overflow_error("amiom::ops::sparse_attn: head_groups exceeds uint32 grid_x limit");
        }
        const auto grid_x = static_cast<std::uint32_t>(head_groups);
        const auto grid_z = static_cast<std::uint32_t>(
            std::min<std::size_t>(batch_size, static_cast<std::size_t>(kSparseAttnMaxGridZ)));
        return SparseAttnLaunchConfig{
            .is_decode = true,
            .nsplit = nsplit,
            .grid_x = grid_x,
            .grid_y = nsplit,
            .grid_z = grid_z,
            .block_x = kSparseAttnDecodeThreads,
            .merge_grid_x = (nsplit > 1u) ? grid_x : 0u,
            .merge_grid_y = (nsplit > 1u) ? grid_z : 0u,
            .merge_block_x = (nsplit > 1u) ? kSparseAttnDecodeThreads : 0u,
        };
    }

    const std::size_t head_groups = (num_heads - 1u) / static_cast<std::size_t>(kSparseAttnPrefillHeadsPerBlock) + 1u;
    if (head_groups > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::overflow_error("amiom::ops::sparse_attn: head_groups exceeds uint32 grid_x limit");
    }
    return SparseAttnLaunchConfig{
        .is_decode = false,
        .nsplit = 1u,
        .grid_x = static_cast<std::uint32_t>(head_groups),
        .grid_y = static_cast<std::uint32_t>(
            std::min<std::size_t>(query_rows, static_cast<std::size_t>(kSparseAttnMaxGridY))),
        .grid_z = static_cast<std::uint32_t>(
            std::min<std::size_t>(batch_size, static_cast<std::size_t>(kSparseAttnMaxGridZ))),
        .block_x = kSparseAttnPrefillThreads,
        .merge_grid_x = 0u,
        .merge_grid_y = 0u,
        .merge_block_x = 0u,
    };
}

SparseAttnValidatedSpec validate_sparse_attn_inputs(
    const SparseAttnTensorMeta& q,
    const SparseAttnTensorMeta& kv,
    const SparseAttnTensorMeta& attn_sink,
    const SparseAttnTensorMeta& topk_idxs,
    const SparseAttnTensorMeta* out,
    KvEncoding kv_encoding,
    float softmax_scale,
    const SparseAttnTensorMeta* workspace,
    const void* stream_device) {
    return validate_common(
        q,
        kv,
        nullptr,
        attn_sink,
        topk_idxs,
        out,
        false,
        0u,
        kv_encoding,
        kv_encoding,
        softmax_scale,
        workspace,
        stream_device,
        "amiom::ops::sparse_attn");
}

SparseAttnValidatedSpec validate_sparse_attn_dual_inputs(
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
    const void* stream_device) {
    return validate_common(
        q,
        swa_kv,
        &global_kv,
        attn_sink,
        topk_idxs,
        out,
        true,
        window_offset,
        swa_encoding,
        global_encoding,
        softmax_scale,
        workspace,
        stream_device,
        "amiom::ops::sparse_attn_dual");
}

}  // namespace detail

namespace {

[[nodiscard]] detail::SparseAttnTensorMeta extract_meta(const Tensor& tensor) noexcept {
    const auto& buf = tensor.buffer();
    const bool has_buf = static_cast<bool>(buf);
    return detail::SparseAttnTensorMeta{
        .has_buffer = has_buf,
        .buffer = buf.get(),
        .byte_offset = tensor.byte_offset(),
        .byte_size = tensor.byte_size(),
        .shape = &tensor.shape(),
        .dtype = tensor.dtype(),
        .layout = tensor.layout(),
        .device = has_buf ? static_cast<const void*>(&tensor.device()) : nullptr,
    };
}

Tensor run_sparse_attn(
    const Tensor& q,
    const Tensor& kv0,
    const Tensor* kv1,
    const Tensor& attn_sink,
    const Tensor& topk_idxs,
    std::size_t window_offset,
    Tensor* out,
    KvEncoding enc0,
    KvEncoding enc1,
    float softmax_scale,
    Tensor* workspace,
    Stream* stream) {
    const detail::SparseAttnTensorMeta q_meta = extract_meta(q);
    const detail::SparseAttnTensorMeta kv0_meta = extract_meta(kv0);
    const detail::SparseAttnTensorMeta kv1_meta =
        (kv1 != nullptr) ? extract_meta(*kv1) : detail::SparseAttnTensorMeta{};
    const detail::SparseAttnTensorMeta sink_meta = extract_meta(attn_sink);
    const detail::SparseAttnTensorMeta idx_meta = extract_meta(topk_idxs);
    const detail::SparseAttnTensorMeta out_meta =
        (out != nullptr) ? extract_meta(*out) : detail::SparseAttnTensorMeta{};
    const detail::SparseAttnTensorMeta ws_meta =
        (workspace != nullptr) ? extract_meta(*workspace) : detail::SparseAttnTensorMeta{};
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;

    const detail::SparseAttnValidatedSpec spec = (kv1 != nullptr) ? detail::validate_sparse_attn_dual_inputs(
                                                                        q_meta,
                                                                        kv0_meta,
                                                                        kv1_meta,
                                                                        sink_meta,
                                                                        idx_meta,
                                                                        window_offset,
                                                                        (out != nullptr) ? &out_meta : nullptr,
                                                                        enc0,
                                                                        enc1,
                                                                        softmax_scale,
                                                                        (workspace != nullptr) ? &ws_meta : nullptr,
                                                                        stream_device)
                                                                  : detail::validate_sparse_attn_inputs(
                                                                        q_meta,
                                                                        kv0_meta,
                                                                        sink_meta,
                                                                        idx_meta,
                                                                        (out != nullptr) ? &out_meta : nullptr,
                                                                        enc0,
                                                                        softmax_scale,
                                                                        (workspace != nullptr) ? &ws_meta : nullptr,
                                                                        stream_device);

    Tensor allocated_out;
    Tensor* target_out = out;
    if (target_out == nullptr) {
        allocated_out = create_device_tensor(q.shape(), DataType::BF16, q.device(), q.layout());
        target_out = &allocated_out;
    }
    if (spec.is_empty) {
        return allocated_out;
    }

    Tensor temp_ws;
    void* ws_ptr = nullptr;
    bool sync_temp_ws = false;
    if (spec.required_workspace_bytes > 0u) {
        if (workspace != nullptr) {
            ws_ptr = workspace->data();
        } else if (out == nullptr) {
            temp_ws = create_device_tensor(Shape{spec.required_workspace_bytes}, DataType::U8, q.device());
            ws_ptr = temp_ws.data();
            sync_temp_ws = true;
        }
    }

    const detail::SparseAttnLaunchConfig config = detail::compute_sparse_attn_launch_config(
        spec.batch_size, spec.query_rows, spec.k_idx, spec.num_heads, ws_ptr != nullptr);
    Stream& target_stream = (stream != nullptr) ? *stream : q.device().compute_stream();
    amiom::detail::ScopedDevice guard(q.device().ordinal());
    if (kv1 != nullptr) {
        detail::launch_sparse_attn_dual_kernel(
            q.data(),
            kv0.data(),
            kv1->data(),
            attn_sink.data(),
            topk_idxs.data(),
            target_out->data(),
            ws_ptr,
            spec,
            config,
            softmax_scale,
            target_stream.raw());
    } else {
        detail::launch_sparse_attn_kernel(
            q.data(),
            kv0.data(),
            attn_sink.data(),
            topk_idxs.data(),
            target_out->data(),
            ws_ptr,
            spec,
            config,
            softmax_scale,
            target_stream.raw());
    }
    if (sync_temp_ws) {
        target_stream.synchronize();
    }
    return allocated_out;
}

}  // namespace

std::size_t sparse_attn_workspace_bytes(
    std::size_t batch_size, std::size_t query_rows, std::size_t k_idx, std::size_t num_heads) {
    return detail::compute_sparse_attn_workspace_bytes(batch_size, query_rows, k_idx, num_heads);
}

Tensor sparse_attn(
    const Tensor& q,
    const Tensor& kv,
    const Tensor& attn_sink,
    const Tensor& topk_idxs,
    KvEncoding kv_encoding,
    float softmax_scale,
    Stream* stream) {
    return run_sparse_attn(
        q, kv, nullptr, attn_sink, topk_idxs, 0u, nullptr, kv_encoding, kv_encoding, softmax_scale, nullptr, stream);
}

void sparse_attn(
    const Tensor& q,
    const Tensor& kv,
    const Tensor& attn_sink,
    const Tensor& topk_idxs,
    Tensor& out,
    KvEncoding kv_encoding,
    float softmax_scale,
    Tensor* workspace,
    Stream* stream) {
    (void)run_sparse_attn(
        q, kv, nullptr, attn_sink, topk_idxs, 0u, &out, kv_encoding, kv_encoding, softmax_scale, workspace, stream);
}

Tensor sparse_attn_dual(
    const Tensor& q,
    const Tensor& swa_kv,
    const Tensor& global_kv,
    const Tensor& attn_sink,
    const Tensor& topk_idxs,
    std::size_t window_offset,
    KvEncoding swa_encoding,
    KvEncoding global_encoding,
    float softmax_scale,
    Stream* stream) {
    return run_sparse_attn(
        q,
        swa_kv,
        &global_kv,
        attn_sink,
        topk_idxs,
        window_offset,
        nullptr,
        swa_encoding,
        global_encoding,
        softmax_scale,
        nullptr,
        stream);
}

void sparse_attn_dual(
    const Tensor& q,
    const Tensor& swa_kv,
    const Tensor& global_kv,
    const Tensor& attn_sink,
    const Tensor& topk_idxs,
    std::size_t window_offset,
    Tensor& out,
    KvEncoding swa_encoding,
    KvEncoding global_encoding,
    float softmax_scale,
    Tensor* workspace,
    Stream* stream) {
    (void)run_sparse_attn(
        q,
        swa_kv,
        &global_kv,
        attn_sink,
        topk_idxs,
        window_offset,
        &out,
        swa_encoding,
        global_encoding,
        softmax_scale,
        workspace,
        stream);
}

}  // namespace amiom::ops
