// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/indexer_score.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

#include "ops/indexer_score/indexer_score_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace detail {

namespace {

constexpr const char* kOpName = "amiom::ops::indexer_score";

[[nodiscard]] bool ranges_overlap(const IndexerScoreTensorMeta& lhs, const IndexerScoreTensorMeta& rhs) noexcept {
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

void validate_initialized_row_major(const IndexerScoreTensorMeta& meta, const char* name) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(std::string(kOpName) + ": " + name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string(kOpName) + ": " + name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
}

void validate_alignment(const IndexerScoreTensorMeta& meta, std::size_t align, const char* name) {
    if ((meta.byte_offset % align) != 0u) {
        throw std::invalid_argument(
            std::string(kOpName) + ": " + name + " byte_offset must be " + std::to_string(align) + "-byte aligned");
    }
}

void validate_same_device(const IndexerScoreTensorMeta& meta, const void* expected_device, const char* name) {
    if (meta.device != expected_device) {
        throw std::invalid_argument(std::string(kOpName) + ": " + name + " must reside on the same device as q");
    }
}

void validate_i32_row_vector(
    const IndexerScoreTensorMeta& meta, std::size_t rows, const void* expected_device, const char* name) {
    validate_initialized_row_major(meta, name);
    validate_same_device(meta, expected_device, name);
    if (meta.dtype != DataType::I32) {
        throw std::invalid_argument(
            std::string(kOpName) + ": " + name + " must have dtype I32, got " + std::string(dtype_name(meta.dtype)));
    }
    validate_alignment(meta, 4u, name);
    const Shape expected{rows};
    if (*meta.shape != expected) {
        throw std::invalid_argument(
            std::string(kOpName) + ": " + name + " shape mismatch (expected " + expected.to_string() + ", got " +
            meta.shape->to_string() + ")");
    }
}

void check_no_input_alias(
    const IndexerScoreTensorMeta& target,
    const char* target_name,
    const IndexerScoreTensorMeta& q,
    const IndexerScoreTensorMeta& weights,
    const IndexerScoreTensorMeta& k,
    const IndexerScoreOptionsMeta& opts) {
    auto check_one = [&](const IndexerScoreTensorMeta* input, const char* input_name) {
        if (input != nullptr && ranges_overlap(target, *input)) {
            throw std::invalid_argument(std::string(kOpName) + ": " + target_name + " must not alias " + input_name);
        }
    };
    check_one(&q, "q");
    check_one(&weights, "weights");
    check_one(&k, "k");
    check_one(opts.pos, "pos");
    check_one(opts.k_len, "k_len");
    check_one(opts.k_start, "k_start");
    check_one(opts.candidate_mask, "candidate_mask");
}

}  // namespace

std::size_t compute_indexer_num_blocks(std::size_t out_cols, std::size_t block_size) {
    if (block_size == 0u) {
        throw std::invalid_argument(std::string(kOpName) + ": block_size must be positive");
    }
    if (out_cols == 0u) {
        return 0u;
    }
    return (out_cols - 1u) / block_size + 1u;
}

std::size_t compute_indexer_mask_words(std::size_t num_blocks) noexcept {
    if (num_blocks == 0u) {
        return 0u;
    }
    return (num_blocks - 1u) / 32u + 1u;
}

IndexerScoreLaunchConfig compute_indexer_score_launch_config(
    std::size_t rows, std::size_t out_cols, std::size_t block_size, bool has_block_max_out) {
    if (block_size == 0u) {
        throw std::invalid_argument(std::string(kOpName) + ": block_size must be positive");
    }
    if (rows == 0u || out_cols == 0u) {
        return IndexerScoreLaunchConfig{};
    }

    const bool fast_block_max = has_block_max_out && (block_size == kIndexCandidateBlockSize);
    if (rows <= kIndexerDecodeMaxM) {
        const std::size_t needed_x = (out_cols - 1u) / kIndexerDecodeColsPerCta + 1u;
        const std::uint32_t grid_x = (needed_x > static_cast<std::size_t>(kMaxIndexerGridX))
                                         ? kMaxIndexerGridX
                                         : static_cast<std::uint32_t>(needed_x);
        return IndexerScoreLaunchConfig{
            .kind = IndexerKernelKind::Decode,
            .grid_x = grid_x,
            .grid_y = static_cast<std::uint32_t>(rows),
            .block_x = kIndexerDecodeThreads,
            .use_nt_k = (rows == 1u),
            .fast_block_max = fast_block_max,
        };
    }

    const std::size_t needed_x = (out_cols - 1u) / kIndexerPrefillColsPerCta + 1u;
    const std::uint32_t grid_x = (needed_x > static_cast<std::size_t>(kMaxIndexerGridX))
                                     ? kMaxIndexerGridX
                                     : static_cast<std::uint32_t>(needed_x);
    const std::size_t needed_y = (rows - 1u) / kIndexerPrefillRowsPerCta + 1u;
    const std::uint32_t grid_y = (needed_y > static_cast<std::size_t>(kMaxIndexerGridY))
                                     ? kMaxIndexerGridY
                                     : static_cast<std::uint32_t>(needed_y);
    return IndexerScoreLaunchConfig{
        .kind = IndexerKernelKind::Prefill,
        .grid_x = grid_x,
        .grid_y = grid_y,
        .block_x = kIndexerPrefillThreads,
        .use_nt_k = false,
        .fast_block_max = fast_block_max,
    };
}

IndexerScoreSpec validate_indexer_score_inputs(
    const IndexerScoreTensorMeta& q,
    const IndexerScoreTensorMeta& weights,
    const IndexerScoreTensorMeta& k,
    std::size_t out_cols,
    DataType out_dtype,
    const IndexerScoreTensorMeta* out,
    const IndexerScoreOptionsMeta& opts,
    const void* stream_device) {
    if (!std::isfinite(opts.weight_scale)) {
        throw std::invalid_argument(std::string(kOpName) + ": weight_scale must be finite");
    }
    if (opts.compress_ratio == 0u) {
        throw std::invalid_argument(std::string(kOpName) + ": compress_ratio must be >= 1");
    }
    if (opts.block_size == 0u) {
        throw std::invalid_argument(std::string(kOpName) + ": block_size must be >= 1");
    }
    if (opts.pos != nullptr && opts.k_len != nullptr) {
        throw std::invalid_argument(std::string(kOpName) + ": pos and k_len are mutually exclusive");
    }

    validate_initialized_row_major(q, "q");
    if (q.dtype != DataType::BF16) {
        throw std::invalid_argument(
            std::string(kOpName) + ": q must have dtype BF16, got " + std::string(dtype_name(q.dtype)));
    }
    validate_alignment(q, 2u, "q");
    if (q.shape->rank() != 3u) {
        throw std::invalid_argument(
            std::string(kOpName) + ": q must be rank-3 [M, 32, 128], got shape " + q.shape->to_string());
    }
    const std::size_t rows = (*q.shape)[0];
    if ((*q.shape)[1] != kIndexNumHeads || (*q.shape)[2] != kIndexHeadDim) {
        throw std::invalid_argument(
            std::string(kOpName) + ": q must have shape [M, 32, 128], got " + q.shape->to_string());
    }
    if (stream_device != nullptr && stream_device != q.device) {
        throw std::invalid_argument(std::string(kOpName) + ": stream must belong to the same device as q");
    }

    validate_initialized_row_major(weights, "weights");
    validate_same_device(weights, q.device, "weights");
    if (weights.dtype != DataType::F32 && weights.dtype != DataType::BF16) {
        throw std::invalid_argument(
            std::string(kOpName) + ": weights must have dtype F32 or BF16, got " +
            std::string(dtype_name(weights.dtype)));
    }
    validate_alignment(weights, weights.dtype == DataType::F32 ? 4u : 2u, "weights");
    const Shape expected_weights{rows, kIndexNumHeads};
    if (*weights.shape != expected_weights) {
        throw std::invalid_argument(
            std::string(kOpName) + ": weights shape mismatch (expected " + expected_weights.to_string() + ", got " +
            weights.shape->to_string() + ")");
    }

    validate_initialized_row_major(k, "k");
    validate_same_device(k, q.device, "k");
    if (k.shape->rank() != 2u) {
        throw std::invalid_argument(std::string(kOpName) + ": k must be rank-2, got shape " + k.shape->to_string());
    }
    IndexerKeyKind key_kind = IndexerKeyKind::Fp4E8m0;
    if (k.dtype == DataType::U8) {
        if ((*k.shape)[1] != kIndexerKFp4RowBytes) {
            throw std::invalid_argument(
                std::string(kOpName) + ": packed FP4 k width must be 68, got " + std::to_string((*k.shape)[1]));
        }
        validate_alignment(k, 4u, "k");
        key_kind = IndexerKeyKind::Fp4E8m0;
    } else if (k.dtype == DataType::BF16) {
        if ((*k.shape)[1] != kIndexHeadDim) {
            throw std::invalid_argument(
                std::string(kOpName) + ": BF16 k width must be 128, got " + std::to_string((*k.shape)[1]));
        }
        validate_alignment(k, 2u, "k");
        key_kind = IndexerKeyKind::Bf16;
    } else {
        throw std::invalid_argument(
            std::string(kOpName) + ": k must have dtype U8 or BF16, got " + std::string(dtype_name(k.dtype)));
    }
    const std::size_t k_total = (*k.shape)[0];

    std::size_t effective_out_cols = out_cols;
    DataType effective_out_dtype = out_dtype;
    if (out != nullptr) {
        validate_initialized_row_major(*out, "out");
        validate_same_device(*out, q.device, "out");
        if (out->dtype != DataType::F32 && out->dtype != DataType::BF16) {
            throw std::invalid_argument(
                std::string(kOpName) + ": out must have dtype F32 or BF16, got " + std::string(dtype_name(out->dtype)));
        }
        validate_alignment(*out, out->dtype == DataType::F32 ? 4u : 2u, "out");
        if (out->shape->rank() != 2u || (*out->shape)[0] != rows) {
            throw std::invalid_argument(
                std::string(kOpName) + ": out must have shape [" + std::to_string(rows) + ", C], got " +
                out->shape->to_string());
        }
        effective_out_cols = (*out->shape)[1];
        effective_out_dtype = out->dtype;
    } else if (effective_out_dtype != DataType::F32 && effective_out_dtype != DataType::BF16) {
        throw std::invalid_argument(
            std::string(kOpName) + ": out_dtype must be F32 or BF16, got " +
            std::string(dtype_name(effective_out_dtype)));
    }

    const std::size_t num_blocks = compute_indexer_num_blocks(effective_out_cols, opts.block_size);
    const std::size_t mask_words = compute_indexer_mask_words(num_blocks);

    if (opts.pos != nullptr) {
        validate_i32_row_vector(*opts.pos, rows, q.device, "pos");
    }
    if (opts.k_len != nullptr) {
        validate_i32_row_vector(*opts.k_len, rows, q.device, "k_len");
    }
    if (opts.k_start != nullptr) {
        validate_i32_row_vector(*opts.k_start, rows, q.device, "k_start");
    }

    if (opts.candidate_mask != nullptr) {
        validate_initialized_row_major(*opts.candidate_mask, "candidate_mask");
        validate_same_device(*opts.candidate_mask, q.device, "candidate_mask");
        if (opts.candidate_mask->dtype != DataType::U32) {
            throw std::invalid_argument(
                std::string(kOpName) + ": candidate_mask must have dtype U32, got " +
                std::string(dtype_name(opts.candidate_mask->dtype)));
        }
        validate_alignment(*opts.candidate_mask, 4u, "candidate_mask");
        const Shape expected_mask{rows, mask_words};
        if (*opts.candidate_mask->shape != expected_mask) {
            throw std::invalid_argument(
                std::string(kOpName) + ": candidate_mask shape mismatch (expected " + expected_mask.to_string() +
                ", got " + opts.candidate_mask->shape->to_string() + ")");
        }
    }

    if (opts.block_max_out != nullptr) {
        validate_initialized_row_major(*opts.block_max_out, "block_max_out");
        validate_same_device(*opts.block_max_out, q.device, "block_max_out");
        if (opts.block_max_out->dtype != DataType::F32) {
            throw std::invalid_argument(
                std::string(kOpName) + ": block_max_out must have dtype F32, got " +
                std::string(dtype_name(opts.block_max_out->dtype)));
        }
        validate_alignment(*opts.block_max_out, 4u, "block_max_out");
        const Shape expected_bmax{rows, num_blocks};
        if (*opts.block_max_out->shape != expected_bmax) {
            throw std::invalid_argument(
                std::string(kOpName) + ": block_max_out shape mismatch (expected " + expected_bmax.to_string() +
                ", got " + opts.block_max_out->shape->to_string() + ")");
        }
    }

    if (out != nullptr) {
        check_no_input_alias(*out, "out", q, weights, k, opts);
    }
    if (opts.block_max_out != nullptr) {
        if (out != nullptr && ranges_overlap(*opts.block_max_out, *out)) {
            throw std::invalid_argument(std::string(kOpName) + ": block_max_out must not alias out");
        }
        check_no_input_alias(*opts.block_max_out, "block_max_out", q, weights, k, opts);
    }

    return IndexerScoreSpec{
        .rows = rows,
        .out_cols = effective_out_cols,
        .k_total = k_total,
        .num_blocks = num_blocks,
        .mask_words = mask_words,
        .compress_ratio = opts.compress_ratio,
        .block_size = opts.block_size,
        .weight_scale = opts.weight_scale,
        .key_kind = key_kind,
        .weights_dtype = weights.dtype,
        .out_dtype = effective_out_dtype,
        .use_pos = opts.pos != nullptr,
        .use_k_len = opts.k_len != nullptr,
        .use_k_start = opts.k_start != nullptr,
        .use_candidate_mask = opts.candidate_mask != nullptr,
        .use_block_max_out = opts.block_max_out != nullptr,
    };
}

}  // namespace detail

namespace {

[[nodiscard]] detail::IndexerScoreTensorMeta extract_meta(const Tensor& tensor) noexcept {
    const auto& buf = tensor.buffer();
    const bool has_buf = static_cast<bool>(buf);
    return detail::IndexerScoreTensorMeta{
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

struct ExtractedOptions {
    float weight_scale = 1.0f;
    std::size_t compress_ratio = 1;
    std::size_t block_size = kIndexCandidateBlockSize;
    std::optional<detail::IndexerScoreTensorMeta> pos;
    std::optional<detail::IndexerScoreTensorMeta> k_len;
    std::optional<detail::IndexerScoreTensorMeta> k_start;
    std::optional<detail::IndexerScoreTensorMeta> candidate_mask;
    std::optional<detail::IndexerScoreTensorMeta> block_max_out;

    [[nodiscard]] detail::IndexerScoreOptionsMeta meta() const noexcept {
        return detail::IndexerScoreOptionsMeta{
            .weight_scale = weight_scale,
            .compress_ratio = compress_ratio,
            .block_size = block_size,
            .pos = pos.has_value() ? &(*pos) : nullptr,
            .k_len = k_len.has_value() ? &(*k_len) : nullptr,
            .k_start = k_start.has_value() ? &(*k_start) : nullptr,
            .candidate_mask = candidate_mask.has_value() ? &(*candidate_mask) : nullptr,
            .block_max_out = block_max_out.has_value() ? &(*block_max_out) : nullptr,
        };
    }
};

[[nodiscard]] ExtractedOptions extract_options(const IndexerScoreOptions& opts) noexcept {
    ExtractedOptions out{
        .weight_scale = opts.weight_scale,
        .compress_ratio = opts.compress_ratio,
        .block_size = opts.block_size,
    };
    if (opts.pos != nullptr) {
        out.pos = extract_meta(*opts.pos);
    }
    if (opts.k_len != nullptr) {
        out.k_len = extract_meta(*opts.k_len);
    }
    if (opts.k_start != nullptr) {
        out.k_start = extract_meta(*opts.k_start);
    }
    if (opts.candidate_mask != nullptr) {
        out.candidate_mask = extract_meta(*opts.candidate_mask);
    }
    if (opts.block_max_out != nullptr) {
        out.block_max_out = extract_meta(*opts.block_max_out);
    }
    return out;
}

void dispatch_indexer_score(
    const Tensor& q,
    const Tensor& weights,
    const Tensor& k,
    Tensor& out,
    const IndexerScoreOptions& opts,
    const detail::IndexerScoreSpec& spec,
    Stream* stream) {
    if (spec.rows == 0u || spec.out_cols == 0u) {
        return;
    }

    const detail::IndexerScoreLaunchConfig config =
        detail::compute_indexer_score_launch_config(spec.rows, spec.out_cols, spec.block_size, spec.use_block_max_out);
    if (config.kind == detail::IndexerKernelKind::Empty) {
        return;
    }

    const detail::IndexerScoreKernelArgs args{
        .q = q.data(),
        .weights = weights.data(),
        .k = k.data(),
        .pos = opts.pos != nullptr ? opts.pos->data_as<const std::int32_t>() : nullptr,
        .k_len = opts.k_len != nullptr ? opts.k_len->data_as<const std::int32_t>() : nullptr,
        .k_start = opts.k_start != nullptr ? opts.k_start->data_as<const std::int32_t>() : nullptr,
        .candidate_mask =
            opts.candidate_mask != nullptr ? opts.candidate_mask->data_as<const std::uint32_t>() : nullptr,
        .out = out.data(),
        .block_max_out = opts.block_max_out != nullptr ? opts.block_max_out->data_as<float>() : nullptr,
        .rows = spec.rows,
        .out_cols = spec.out_cols,
        .k_total = spec.k_total,
        .num_blocks = spec.num_blocks,
        .mask_words = spec.mask_words,
        .compress_ratio = spec.compress_ratio,
        .block_size = spec.block_size,
        .weight_scale = spec.weight_scale,
        .key_kind = spec.key_kind,
        .weights_dtype = spec.weights_dtype,
        .out_dtype = spec.out_dtype,
    };

    Stream& target_stream = (stream != nullptr) ? *stream : q.device().compute_stream();
    amiom::detail::ScopedDevice guard(q.device().ordinal());
    detail::launch_indexer_score_kernel(args, config, target_stream.raw());
}

}  // namespace

Tensor indexer_score(
    const Tensor& q,
    const Tensor& weights,
    const Tensor& k,
    std::size_t out_cols,
    DataType out_dtype,
    const IndexerScoreOptions& opts,
    Stream* stream) {
    const detail::IndexerScoreTensorMeta q_meta = extract_meta(q);
    const detail::IndexerScoreTensorMeta w_meta = extract_meta(weights);
    const detail::IndexerScoreTensorMeta k_meta = extract_meta(k);
    const ExtractedOptions opt_meta = extract_options(opts);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;

    const detail::IndexerScoreSpec spec = detail::validate_indexer_score_inputs(
        q_meta, w_meta, k_meta, out_cols, out_dtype, nullptr, opt_meta.meta(), stream_device);

    Tensor out = create_device_tensor(Shape{spec.rows, spec.out_cols}, spec.out_dtype, q.device(), q.layout());
    dispatch_indexer_score(q, weights, k, out, opts, spec, stream);
    return out;
}

void indexer_score(
    const Tensor& q,
    const Tensor& weights,
    const Tensor& k,
    Tensor& out,
    const IndexerScoreOptions& opts,
    Stream* stream) {
    const detail::IndexerScoreTensorMeta q_meta = extract_meta(q);
    const detail::IndexerScoreTensorMeta w_meta = extract_meta(weights);
    const detail::IndexerScoreTensorMeta k_meta = extract_meta(k);
    const detail::IndexerScoreTensorMeta out_meta = extract_meta(out);
    const ExtractedOptions opt_meta = extract_options(opts);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;

    const std::size_t out_cols = (out.shape().rank() == 2u) ? out.shape()[1] : 0u;
    const detail::IndexerScoreSpec spec = detail::validate_indexer_score_inputs(
        q_meta, w_meta, k_meta, out_cols, out.dtype(), &out_meta, opt_meta.meta(), stream_device);

    dispatch_indexer_score(q, weights, k, out, opts, spec, stream);
}

}  // namespace amiom::ops
