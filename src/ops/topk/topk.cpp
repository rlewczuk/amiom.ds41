// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/topk.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "ops/topk/topk_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace detail {

namespace {

[[nodiscard]] bool is_supported_score_dtype(DataType dt) noexcept {
    return dt == DataType::F32 || dt == DataType::BF16;
}

[[nodiscard]] std::size_t ceil_div(std::size_t num, std::size_t den) noexcept {
    return (num == 0u) ? 0u : (1u + (num - 1u) / den);
}

[[nodiscard]] std::size_t mul_checked(std::size_t a, std::size_t b, const char* context) {
    if (a != 0u && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::invalid_argument(std::string(context) + ": size overflow");
    }
    return a * b;
}

[[nodiscard]] std::size_t add_checked(std::size_t a, std::size_t b, const char* context) {
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw std::invalid_argument(std::string(context) + ": size overflow");
    }
    return a + b;
}

[[nodiscard]] std::size_t align_up_checked(std::size_t value, std::size_t align, const char* context) {
    const std::size_t rem = value % align;
    if (rem == 0u) {
        return value;
    }
    return add_checked(value, align - rem, context);
}

[[nodiscard]] bool ranges_overlap(const TopkTensorMeta& lhs, const TopkTensorMeta& rhs) noexcept {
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

void validate_tensor_basic(
    const TopkTensorMeta& meta, const char* op_name, const char* arg_name, std::size_t expected_rank) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(std::string(op_name) + ": " + arg_name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
    if (meta.shape->rank() != expected_rank) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have rank " + std::to_string(expected_rank) +
            ", got shape " + meta.shape->to_string());
    }
}

void reject_if_overlap(
    const TopkTensorMeta& lhs, const char* lhs_name, const TopkTensorMeta& rhs, const char* rhs_name) {
    if (ranges_overlap(lhs, rhs)) {
        throw std::invalid_argument(std::string("amiom::ops::index_topk: ") + lhs_name + " must not alias " + rhs_name);
    }
}

}  // namespace

IndexTopkPlan compute_index_topk_plan(std::size_t rows, std::size_t cols, std::size_t k) {
    constexpr auto kMaxI32 = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    if (k == 0u || k > kMaxI32) {
        throw std::invalid_argument("amiom::ops::index_topk: k must be in [1, INT32_MAX], got " + std::to_string(k));
    }
    if (cols > kMaxI32) {
        throw std::invalid_argument("amiom::ops::index_topk: cols must be <= INT32_MAX, got " + std::to_string(cols));
    }

    IndexTopkPlan plan{};
    plan.rows = rows;
    plan.cols = cols;
    plan.k = k;
    plan.use_nontemporal = (rows == 1u);
    if (rows == 0u) {
        return plan;
    }

    plan.single_grid_x =
        (rows > static_cast<std::size_t>(kMaxTopkGridRows)) ? kMaxTopkGridRows : static_cast<std::uint32_t>(rows);

    if (cols > kTopkSplitThreshold && k < static_cast<std::size_t>(kTopkChunkCols)) {
        const std::size_t split_cols = static_cast<std::size_t>(kTopkChunkCols);
        const std::size_t num_splits = ceil_div(cols, split_cols);

        const std::size_t row_cands = mul_checked(num_splits, k, "amiom::ops::index_topk_scratch_bytes");
        if (row_cands > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
            throw std::invalid_argument("amiom::ops::index_topk: split-K candidate count exceeds UINT32_MAX");
        }
        const std::size_t total_cands = mul_checked(rows, row_cands, "amiom::ops::index_topk_scratch_bytes");
        const std::size_t cand_bytes =
            mul_checked(total_cands, sizeof(std::uint64_t), "amiom::ops::index_topk_scratch_bytes");
        const std::size_t counts_offset =
            align_up_checked(cand_bytes, kTopkScratchAlign, "amiom::ops::index_topk_scratch_bytes");
        const std::size_t total_counts = mul_checked(rows, num_splits, "amiom::ops::index_topk_scratch_bytes");
        const std::size_t counts_bytes =
            mul_checked(total_counts, sizeof(std::uint32_t), "amiom::ops::index_topk_scratch_bytes");
        const std::size_t payload_bytes =
            add_checked(counts_offset, counts_bytes, "amiom::ops::index_topk_scratch_bytes");
        const std::size_t scratch_bytes =
            add_checked(kTopkScratchAlign, payload_bytes, "amiom::ops::index_topk_scratch_bytes");

        plan.use_split_k = true;
        plan.num_splits = num_splits;
        plan.split_cols = split_cols;
        plan.cand_bytes = cand_bytes;
        plan.counts_offset = counts_offset;
        plan.counts_bytes = counts_bytes;
        plan.scratch_bytes = scratch_bytes;
        plan.split1_grid_x = (num_splits > static_cast<std::size_t>(kMaxTopkGridSplits))
                                 ? kMaxTopkGridSplits
                                 : static_cast<std::uint32_t>(num_splits);
        plan.split1_grid_y = plan.single_grid_x;
        plan.split2_grid_x = plan.single_grid_x;
    }

    return plan;
}

IndexTopkValidated validate_index_topk_inputs(
    const TopkTensorMeta& scores,
    const TopkTensorMeta* out,
    std::size_t k_arg,
    std::size_t block_size,
    const TopkTensorMeta* compress_lens,
    const TopkTensorMeta* candidate_mask,
    const TopkTensorMeta* scratch,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::index_topk";
    validate_tensor_basic(scores, kOp, "scores", 2u);
    if (!is_supported_score_dtype(scores.dtype)) {
        throw std::invalid_argument(
            "amiom::ops::index_topk: unsupported scores dtype " + std::string(dtype_name(scores.dtype)) +
            " (expected F32 or BF16)");
    }
    if (block_size == 0u) {
        throw std::invalid_argument("amiom::ops::index_topk: block_size must be >= 1");
    }

    const std::size_t rows = (*scores.shape)[0];
    const std::size_t cols = (*scores.shape)[1];
    std::size_t k = k_arg;

    if (out != nullptr) {
        validate_tensor_basic(*out, kOp, "out", 2u);
        if (out->dtype != DataType::I32) {
            throw std::invalid_argument(
                "amiom::ops::index_topk: out must have dtype I32, got " + std::string(dtype_name(out->dtype)));
        }
        if (out->device != scores.device) {
            throw std::invalid_argument("amiom::ops::index_topk: out must reside on the same device as scores");
        }
        if ((*out->shape)[0] != rows) {
            throw std::invalid_argument(
                "amiom::ops::index_topk: out row count " + std::to_string((*out->shape)[0]) +
                " does not match scores row count " + std::to_string(rows));
        }
        k = (*out->shape)[1];
    }

    const IndexTopkPlan plan = compute_index_topk_plan(rows, cols, k);

    if (compress_lens != nullptr) {
        validate_tensor_basic(*compress_lens, kOp, "compress_lens", 1u);
        if (compress_lens->dtype != DataType::I32) {
            throw std::invalid_argument(
                "amiom::ops::index_topk: compress_lens must have dtype I32, got " +
                std::string(dtype_name(compress_lens->dtype)));
        }
        if (compress_lens->device != scores.device) {
            throw std::invalid_argument(
                "amiom::ops::index_topk: compress_lens must reside on the same device as scores");
        }
        if ((*compress_lens->shape)[0] != rows) {
            throw std::invalid_argument(
                "amiom::ops::index_topk: compress_lens length " + std::to_string((*compress_lens->shape)[0]) +
                " does not match scores row count " + std::to_string(rows));
        }
    }

    std::size_t mask_words = 0u;
    if (candidate_mask != nullptr) {
        validate_tensor_basic(*candidate_mask, kOp, "candidate_mask", 2u);
        if (candidate_mask->dtype != DataType::U32) {
            throw std::invalid_argument(
                "amiom::ops::index_topk: candidate_mask must have dtype U32, got " +
                std::string(dtype_name(candidate_mask->dtype)));
        }
        if (candidate_mask->device != scores.device) {
            throw std::invalid_argument(
                "amiom::ops::index_topk: candidate_mask must reside on the same device as scores");
        }
        const std::size_t num_blocks = ceil_div(cols, block_size);
        const std::size_t expected_words = ceil_div(num_blocks, 32u);
        if ((*candidate_mask->shape)[0] != rows || (*candidate_mask->shape)[1] != expected_words) {
            throw std::invalid_argument(
                "amiom::ops::index_topk: candidate_mask shape " + candidate_mask->shape->to_string() +
                " does not match expected [" + std::to_string(rows) + ", " + std::to_string(expected_words) + "]");
        }
        mask_words = expected_words;
    }

    if (scratch != nullptr) {
        validate_tensor_basic(*scratch, kOp, "scratch", 1u);
        if (scratch->dtype != DataType::U8) {
            throw std::invalid_argument(
                "amiom::ops::index_topk: scratch must have dtype U8, got " + std::string(dtype_name(scratch->dtype)));
        }
        if (scratch->device != scores.device) {
            throw std::invalid_argument("amiom::ops::index_topk: scratch must reside on the same device as scores");
        }
        if (scratch->byte_size < plan.scratch_bytes) {
            throw std::invalid_argument(
                "amiom::ops::index_topk: scratch byte size " + std::to_string(scratch->byte_size) +
                " is smaller than required " + std::to_string(plan.scratch_bytes));
        }
        reject_if_overlap(*scratch, "scratch", scores, "scores");
        if (compress_lens != nullptr) {
            reject_if_overlap(*scratch, "scratch", *compress_lens, "compress_lens");
        }
        if (candidate_mask != nullptr) {
            reject_if_overlap(*scratch, "scratch", *candidate_mask, "candidate_mask");
        }
    }

    if (out != nullptr) {
        reject_if_overlap(*out, "out", scores, "scores");
        if (compress_lens != nullptr) {
            reject_if_overlap(*out, "out", *compress_lens, "compress_lens");
        }
        if (candidate_mask != nullptr) {
            reject_if_overlap(*out, "out", *candidate_mask, "candidate_mask");
        }
        if (scratch != nullptr) {
            reject_if_overlap(*out, "out", *scratch, "scratch");
        }
    }

    if (stream_device != nullptr && stream_device != scores.device) {
        throw std::invalid_argument("amiom::ops::index_topk: stream must belong to the same device as scores");
    }

    const bool use_split_k = plan.use_split_k && (out == nullptr || scratch != nullptr);
    return IndexTopkValidated{
        .rows = rows,
        .cols = cols,
        .k = k,
        .block_size = block_size,
        .mask_words = mask_words,
        .use_split_k = use_split_k,
        .plan = plan,
    };
}

WindowTopkValidated validate_window_topk_inputs(
    std::size_t window_size,
    std::size_t bsz,
    std::size_t seqlen,
    std::size_t start_pos,
    const void* target_device,
    const TopkTensorMeta* out,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::window_topk_idxs";
    constexpr auto kMaxI32 = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    if (window_size == 0u || window_size > kMaxI32) {
        throw std::invalid_argument(
            "amiom::ops::window_topk_idxs: window_size must be in [1, INT32_MAX], got " + std::to_string(window_size));
    }
    if (start_pos > std::numeric_limits<std::uint64_t>::max() - seqlen) {
        throw std::invalid_argument("amiom::ops::window_topk_idxs: start_pos + seqlen overflows uint64_t");
    }
    if (start_pos == 0u && seqlen > 0u && (seqlen - 1u) > kMaxI32) {
        throw std::invalid_argument("amiom::ops::window_topk_idxs: seqlen exceeds INT32_MAX + 1 for prefill");
    }

    const std::size_t win_cols = (start_pos == 0u) ? std::min(seqlen, window_size) : window_size;
    std::size_t bsz_eff = bsz;
    const void* dev_eff = target_device;

    if (out != nullptr) {
        validate_tensor_basic(*out, kOp, "out", 3u);
        if (out->dtype != DataType::I32) {
            throw std::invalid_argument(
                "amiom::ops::window_topk_idxs: out must have dtype I32, got " + std::string(dtype_name(out->dtype)));
        }
        if (target_device != nullptr && out->device != target_device) {
            throw std::invalid_argument("amiom::ops::window_topk_idxs: out device mismatch");
        }
        if ((*out->shape)[1] != seqlen || (*out->shape)[2] != win_cols) {
            throw std::invalid_argument(
                "amiom::ops::window_topk_idxs: out shape " + out->shape->to_string() +
                " does not match expected [bsz, " + std::to_string(seqlen) + ", " + std::to_string(win_cols) + "]");
        }
        bsz_eff = (*out->shape)[0];
        dev_eff = out->device;
    } else if (dev_eff == nullptr) {
        throw std::invalid_argument("amiom::ops::window_topk_idxs: target device must not be null");
    }

    if (stream_device != nullptr && stream_device != dev_eff) {
        throw std::invalid_argument("amiom::ops::window_topk_idxs: stream must belong to the same device as out");
    }

    const std::size_t row_elems = mul_checked(seqlen, win_cols, kOp);
    const std::size_t total = mul_checked(bsz_eff, row_elems, kOp);

    std::uint32_t grid_x = 0u;
    std::uint32_t block_x = 0u;
    if (total > 0u) {
        const std::size_t blocks = ceil_div(total, static_cast<std::size_t>(kWindowTopkThreads));
        grid_x = (blocks > static_cast<std::size_t>(kMaxTopkGridRows)) ? kMaxTopkGridRows
                                                                       : static_cast<std::uint32_t>(blocks);
        block_x = kWindowTopkThreads;
    }

    return WindowTopkValidated{
        .bsz = bsz_eff,
        .seqlen = seqlen,
        .win_cols = win_cols,
        .window_size = window_size,
        .start_pos = start_pos,
        .grid_x = grid_x,
        .block_x = block_x,
    };
}

}  // namespace detail

namespace {

[[nodiscard]] detail::TopkTensorMeta extract_meta(const Tensor& tensor) noexcept {
    const auto& buf = tensor.buffer();
    const bool has_buf = static_cast<bool>(buf);
    return detail::TopkTensorMeta{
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

void dispatch_index_topk(
    const Tensor& scores,
    Tensor& out,
    const TopkOptions& opts,
    const detail::IndexTopkValidated& v,
    Tensor* scratch,
    Stream* stream) {
    if (v.rows == 0u) {
        return;
    }

    const std::int32_t* compress_lens_ptr =
        (opts.compress_lens != nullptr) ? opts.compress_lens->data_as<std::int32_t>() : nullptr;
    const std::uint32_t* candidate_mask_ptr =
        (opts.candidate_mask != nullptr) ? opts.candidate_mask->data_as<std::uint32_t>() : nullptr;

    Stream& target_stream = (stream != nullptr) ? *stream : scores.device().compute_stream();
    amiom::detail::ScopedDevice guard(scores.device().ordinal());

    if (v.use_split_k) {
        if (scratch == nullptr) {
            throw std::invalid_argument("amiom::ops::index_topk: split-K requires a non-null scratch tensor");
        }
        auto* raw_bytes = static_cast<std::byte*>(scratch->data());
        const std::size_t rem = reinterpret_cast<std::uintptr_t>(raw_bytes) % detail::kTopkScratchAlign;
        const std::size_t pad = (rem == 0u) ? 0u : (detail::kTopkScratchAlign - rem);
        auto* aligned = raw_bytes + pad;
        auto* cand_buf = reinterpret_cast<std::uint64_t*>(aligned);
        auto* counts_buf = reinterpret_cast<std::uint32_t*>(aligned + v.plan.counts_offset);

        detail::launch_index_topk_split_k_kernels(
            scores.data(),
            compress_lens_ptr,
            candidate_mask_ptr,
            cand_buf,
            counts_buf,
            out.data_as<std::int32_t>(),
            v.rows,
            v.cols,
            v.k,
            opts.window_offset,
            v.block_size,
            v.mask_words,
            scores.dtype(),
            v.plan,
            target_stream.raw());
    } else {
        detail::launch_index_topk_single_cta_kernel(
            scores.data(),
            compress_lens_ptr,
            candidate_mask_ptr,
            out.data_as<std::int32_t>(),
            v.rows,
            v.cols,
            v.k,
            opts.window_offset,
            v.block_size,
            v.mask_words,
            scores.dtype(),
            v.plan.single_grid_x,
            v.plan.use_nontemporal,
            target_stream.raw());
    }
}

}  // namespace

std::size_t index_topk_scratch_bytes(std::size_t rows, std::size_t cols, std::size_t k) {
    return detail::compute_index_topk_plan(rows, cols, k).scratch_bytes;
}

Tensor index_topk(const Tensor& scores, std::size_t k, const TopkOptions& opts, Stream* stream) {
    const detail::TopkTensorMeta scores_meta = extract_meta(scores);
    const detail::TopkTensorMeta lens_meta =
        (opts.compress_lens != nullptr) ? extract_meta(*opts.compress_lens) : detail::TopkTensorMeta{};
    const detail::TopkTensorMeta mask_meta =
        (opts.candidate_mask != nullptr) ? extract_meta(*opts.candidate_mask) : detail::TopkTensorMeta{};
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;

    const detail::IndexTopkValidated v = detail::validate_index_topk_inputs(
        scores_meta,
        nullptr,
        k,
        opts.block_size,
        opts.compress_lens != nullptr ? &lens_meta : nullptr,
        opts.candidate_mask != nullptr ? &mask_meta : nullptr,
        nullptr,
        stream_device);

    Tensor out = create_device_tensor(Shape{v.rows, v.k}, DataType::I32, scores.device(), StorageLayout::RowMajor);
    if (v.rows == 0u) {
        return out;
    }

    if (v.use_split_k) {
        Tensor scratch =
            create_device_tensor(Shape{v.plan.scratch_bytes}, DataType::U8, scores.device(), StorageLayout::RowMajor);
        dispatch_index_topk(scores, out, opts, v, &scratch, stream);
        Stream& target_stream = (stream != nullptr) ? *stream : scores.device().compute_stream();
        target_stream.synchronize();
    } else {
        dispatch_index_topk(scores, out, opts, v, nullptr, stream);
    }
    return out;
}

void index_topk(const Tensor& scores, Tensor& out, const TopkOptions& opts, Tensor* scratch, Stream* stream) {
    const detail::TopkTensorMeta scores_meta = extract_meta(scores);
    const detail::TopkTensorMeta out_meta = extract_meta(out);
    const detail::TopkTensorMeta lens_meta =
        (opts.compress_lens != nullptr) ? extract_meta(*opts.compress_lens) : detail::TopkTensorMeta{};
    const detail::TopkTensorMeta mask_meta =
        (opts.candidate_mask != nullptr) ? extract_meta(*opts.candidate_mask) : detail::TopkTensorMeta{};
    const detail::TopkTensorMeta scratch_meta =
        (scratch != nullptr) ? extract_meta(*scratch) : detail::TopkTensorMeta{};
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;

    const detail::IndexTopkValidated v = detail::validate_index_topk_inputs(
        scores_meta,
        &out_meta,
        0u,
        opts.block_size,
        opts.compress_lens != nullptr ? &lens_meta : nullptr,
        opts.candidate_mask != nullptr ? &mask_meta : nullptr,
        scratch != nullptr ? &scratch_meta : nullptr,
        stream_device);

    dispatch_index_topk(scores, out, opts, v, scratch, stream);
}

Tensor window_topk_idxs(
    Device& device,
    std::size_t window_size,
    std::size_t bsz,
    std::size_t seqlen,
    std::size_t start_pos,
    Stream* stream) {
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    const detail::WindowTopkValidated v =
        detail::validate_window_topk_inputs(window_size, bsz, seqlen, start_pos, &device, nullptr, stream_device);

    Tensor out =
        create_device_tensor(Shape{v.bsz, v.seqlen, v.win_cols}, DataType::I32, device, StorageLayout::RowMajor);
    if (v.grid_x == 0u) {
        return out;
    }

    Stream& target_stream = (stream != nullptr) ? *stream : device.compute_stream();
    amiom::detail::ScopedDevice guard(device.ordinal());
    detail::launch_window_topk_idxs_kernel(
        out.data_as<std::int32_t>(),
        v.bsz,
        v.seqlen,
        v.win_cols,
        v.window_size,
        v.start_pos,
        v.grid_x,
        v.block_x,
        target_stream.raw());
    return out;
}

void window_topk_idxs(std::size_t window_size, std::size_t seqlen, std::size_t start_pos, Tensor& out, Stream* stream) {
    const detail::TopkTensorMeta out_meta = extract_meta(out);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    const detail::WindowTopkValidated v = detail::validate_window_topk_inputs(
        window_size, 0u, seqlen, start_pos, out_meta.device, &out_meta, stream_device);
    if (v.grid_x == 0u) {
        return;
    }

    Stream& target_stream = (stream != nullptr) ? *stream : out.device().compute_stream();
    amiom::detail::ScopedDevice guard(out.device().ordinal());
    detail::launch_window_topk_idxs_kernel(
        out.data_as<std::int32_t>(),
        v.bsz,
        v.seqlen,
        v.win_cols,
        v.window_size,
        v.start_pos,
        v.grid_x,
        v.block_x,
        target_stream.raw());
}

}  // namespace amiom::ops
