// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/index_candidates.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "ops/index_candidates/index_candidates_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace detail {

namespace {

[[nodiscard]] bool is_supported_scores_dtype(DataType dt) noexcept {
    return dt == DataType::F32 || dt == DataType::BF16;
}

[[nodiscard]] bool ranges_overlap(const IndexCandidateTensorMeta& lhs, const IndexCandidateTensorMeta& rhs) noexcept {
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

void validate_single_tensor_meta(const IndexCandidateTensorMeta& meta, const char* op_name, const char* tensor_name) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(
            std::string("amiom::ops::") + op_name + ": " + tensor_name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string("amiom::ops::") + op_name + ": " + tensor_name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
}

[[nodiscard]] std::uint32_t clamp_grid(std::size_t value, std::uint32_t max_grid) noexcept {
    return (value > static_cast<std::size_t>(max_grid)) ? max_grid : static_cast<std::uint32_t>(value);
}

}  // namespace

std::size_t compute_num_blocks(std::size_t width, std::size_t block_size, bool scores_are_block_max) {
    if (block_size == 0u) {
        throw std::invalid_argument("amiom::ops::index_candidates: block_size must be >= 1");
    }
    if (scores_are_block_max || width == 0u) {
        return width;
    }
    return 1u + (width - 1u) / block_size;
}

std::size_t compute_mask_words(std::size_t num_blocks) noexcept {
    if (num_blocks == 0u) {
        return 0u;
    }
    return 1u + (num_blocks - 1u) / 32u;
}

SelectCandidateDims validate_select_candidate_blocks_inputs(
    const IndexCandidateTensorMeta& scores,
    const IndexCandidateTensorMeta& compress_lens,
    const IndexCandidateTensorMeta* mask_out,
    const IndexCandidateTensorMeta* top_blocks_out,
    std::size_t block_size,
    std::size_t topk_blocks,
    bool scores_are_block_max,
    const void* stream_device) {
    constexpr const char* kOp = "select_candidate_blocks";

    validate_single_tensor_meta(scores, kOp, "scores");
    validate_single_tensor_meta(compress_lens, kOp, "compress_lens");
    if (mask_out != nullptr) {
        validate_single_tensor_meta(*mask_out, kOp, "mask_out");
    }
    if (top_blocks_out != nullptr) {
        validate_single_tensor_meta(*top_blocks_out, kOp, "top_blocks_out");
    }

    if (block_size == 0u) {
        throw std::invalid_argument("amiom::ops::select_candidate_blocks: block_size must be >= 1");
    }
    if (topk_blocks == 0u) {
        throw std::invalid_argument("amiom::ops::select_candidate_blocks: topk_blocks must be >= 1");
    }

    if (scores_are_block_max) {
        if (scores.dtype != DataType::F32) {
            throw std::invalid_argument(
                "amiom::ops::select_candidate_blocks: scores must have dtype F32 when scores_are_block_max is true, "
                "got " +
                std::string(dtype_name(scores.dtype)));
        }
    } else if (!is_supported_scores_dtype(scores.dtype)) {
        throw std::invalid_argument(
            "amiom::ops::select_candidate_blocks: unsupported scores dtype " + std::string(dtype_name(scores.dtype)) +
            " (expected F32 or BF16)");
    }

    if (scores.shape->rank() != 2u) {
        throw std::invalid_argument(
            "amiom::ops::select_candidate_blocks: scores must be 2D [M, W], got shape " + scores.shape->to_string());
    }
    const std::size_t rows = (*scores.shape)[0u];
    const std::size_t width = (*scores.shape)[1u];

    if (compress_lens.dtype != DataType::I32) {
        throw std::invalid_argument(
            "amiom::ops::select_candidate_blocks: compress_lens must have dtype I32, got " +
            std::string(dtype_name(compress_lens.dtype)));
    }
    if (compress_lens.device != scores.device) {
        throw std::invalid_argument(
            "amiom::ops::select_candidate_blocks: compress_lens must reside on the same device as scores");
    }
    const Shape expected_lens{rows};
    if (*compress_lens.shape != expected_lens) {
        throw std::invalid_argument(
            "amiom::ops::select_candidate_blocks: shape mismatch for compress_lens " +
            compress_lens.shape->to_string() + " (expected " + expected_lens.to_string() + ")");
    }

    const std::size_t num_blocks = compute_num_blocks(width, block_size, scores_are_block_max);
    const auto max_blocks = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    if (num_blocks > max_blocks) {
        throw std::invalid_argument(
            "amiom::ops::select_candidate_blocks: num_blocks exceeds INT32_MAX, got " + std::to_string(num_blocks));
    }
    const std::size_t mask_words = compute_mask_words(num_blocks);

    if (mask_out != nullptr) {
        if (mask_out->dtype != DataType::U32) {
            throw std::invalid_argument(
                "amiom::ops::select_candidate_blocks: mask_out must have dtype U32, got " +
                std::string(dtype_name(mask_out->dtype)));
        }
        if (mask_out->device != scores.device) {
            throw std::invalid_argument(
                "amiom::ops::select_candidate_blocks: mask_out must reside on the same device as scores");
        }
        const Shape expected_mask{rows, mask_words};
        if (*mask_out->shape != expected_mask) {
            throw std::invalid_argument(
                "amiom::ops::select_candidate_blocks: shape mismatch for mask_out " + mask_out->shape->to_string() +
                " (expected " + expected_mask.to_string() + ")");
        }
        if (ranges_overlap(*mask_out, scores) || ranges_overlap(*mask_out, compress_lens)) {
            throw std::invalid_argument("amiom::ops::select_candidate_blocks: mask_out must not alias inputs");
        }
    }

    if (top_blocks_out != nullptr) {
        if (top_blocks_out->dtype != DataType::I32) {
            throw std::invalid_argument(
                "amiom::ops::select_candidate_blocks: top_blocks_out must have dtype I32, got " +
                std::string(dtype_name(top_blocks_out->dtype)));
        }
        if (top_blocks_out->device != scores.device) {
            throw std::invalid_argument(
                "amiom::ops::select_candidate_blocks: top_blocks_out must reside on the same device as scores");
        }
        if (rows > 0u && topk_blocks > std::numeric_limits<std::size_t>::max() / rows) {
            throw std::invalid_argument("amiom::ops::select_candidate_blocks: top_blocks_out element count overflows");
        }
        const Shape expected_top{rows, topk_blocks};
        if (*top_blocks_out->shape != expected_top) {
            throw std::invalid_argument(
                "amiom::ops::select_candidate_blocks: shape mismatch for top_blocks_out " +
                top_blocks_out->shape->to_string() + " (expected " + expected_top.to_string() + ")");
        }
        if (ranges_overlap(*top_blocks_out, scores) || ranges_overlap(*top_blocks_out, compress_lens)) {
            throw std::invalid_argument("amiom::ops::select_candidate_blocks: top_blocks_out must not alias inputs");
        }
        if (mask_out != nullptr && ranges_overlap(*top_blocks_out, *mask_out)) {
            throw std::invalid_argument("amiom::ops::select_candidate_blocks: top_blocks_out must not alias mask_out");
        }
    }

    if (stream_device != nullptr && stream_device != scores.device) {
        throw std::invalid_argument(
            "amiom::ops::select_candidate_blocks: stream must belong to the same device as scores");
    }

    return SelectCandidateDims{
        .rows = rows,
        .width = width,
        .num_blocks = num_blocks,
        .mask_words = mask_words,
        .block_size = block_size,
        .topk_blocks = topk_blocks,
        .scores_are_block_max = scores_are_block_max,
    };
}

ApplyMaskDims validate_apply_candidate_mask_inputs(
    const IndexCandidateTensorMeta& scores,
    const IndexCandidateTensorMeta& candidate_mask,
    const IndexCandidateTensorMeta* out,
    std::size_t block_size,
    const void* stream_device) {
    constexpr const char* kOp = "apply_candidate_mask";

    validate_single_tensor_meta(scores, kOp, "scores");
    validate_single_tensor_meta(candidate_mask, kOp, "candidate_mask");
    if (out != nullptr) {
        validate_single_tensor_meta(*out, kOp, "out");
    }

    if (block_size == 0u) {
        throw std::invalid_argument("amiom::ops::apply_candidate_mask: block_size must be >= 1");
    }
    if (!is_supported_scores_dtype(scores.dtype)) {
        throw std::invalid_argument(
            "amiom::ops::apply_candidate_mask: unsupported scores dtype " + std::string(dtype_name(scores.dtype)) +
            " (expected F32 or BF16)");
    }
    if (scores.shape->rank() != 2u) {
        throw std::invalid_argument(
            "amiom::ops::apply_candidate_mask: scores must be 2D [M, C], got shape " + scores.shape->to_string());
    }

    const std::size_t rows = (*scores.shape)[0u];
    const std::size_t width = (*scores.shape)[1u];
    const std::size_t num_blocks = compute_num_blocks(width, block_size, false);
    const std::size_t mask_words = compute_mask_words(num_blocks);

    if (candidate_mask.dtype != DataType::U32) {
        throw std::invalid_argument(
            "amiom::ops::apply_candidate_mask: candidate_mask must have dtype U32, got " +
            std::string(dtype_name(candidate_mask.dtype)));
    }
    if (candidate_mask.device != scores.device) {
        throw std::invalid_argument(
            "amiom::ops::apply_candidate_mask: candidate_mask must reside on the same device as scores");
    }
    const Shape expected_mask{rows, mask_words};
    if (*candidate_mask.shape != expected_mask) {
        throw std::invalid_argument(
            "amiom::ops::apply_candidate_mask: shape mismatch for candidate_mask " + candidate_mask.shape->to_string() +
            " (expected " + expected_mask.to_string() + ")");
    }

    if (out != nullptr) {
        if (out->dtype != scores.dtype) {
            throw std::invalid_argument(
                "amiom::ops::apply_candidate_mask: out dtype " + std::string(dtype_name(out->dtype)) +
                " must match scores dtype " + std::string(dtype_name(scores.dtype)));
        }
        if (out->device != scores.device) {
            throw std::invalid_argument(
                "amiom::ops::apply_candidate_mask: out must reside on the same device as scores");
        }
        if (*out->shape != *scores.shape) {
            throw std::invalid_argument(
                "amiom::ops::apply_candidate_mask: shape mismatch for out " + out->shape->to_string() + " (expected " +
                scores.shape->to_string() + ")");
        }
        if (ranges_overlap(*out, candidate_mask)) {
            throw std::invalid_argument("amiom::ops::apply_candidate_mask: out must not alias candidate_mask");
        }
        if (ranges_overlap(*out, scores) && (out->buffer != scores.buffer || out->byte_offset != scores.byte_offset)) {
            throw std::invalid_argument(
                "amiom::ops::apply_candidate_mask: out may alias scores only at identical byte address and dtype");
        }
    }

    if (stream_device != nullptr && stream_device != scores.device) {
        throw std::invalid_argument(
            "amiom::ops::apply_candidate_mask: stream must belong to the same device as scores");
    }

    return ApplyMaskDims{
        .rows = rows,
        .width = width,
        .num_blocks = num_blocks,
        .mask_words = mask_words,
        .block_size = block_size,
    };
}

SelectLaunchConfig compute_select_launch_config(
    std::size_t rows, std::size_t num_blocks, std::size_t topk_blocks, bool has_top_blocks_out) {
    if (rows == 0u) {
        return SelectLaunchConfig{SelectKernelPath::Noop, 0u, 0u, false, false};
    }
    if (num_blocks == 0u) {
        if (!has_top_blocks_out || topk_blocks == 0u) {
            return SelectLaunchConfig{SelectKernelPath::Noop, 0u, 0u, false, false};
        }
        const std::size_t total = (topk_blocks > std::numeric_limits<std::size_t>::max() / rows)
                                      ? std::numeric_limits<std::size_t>::max()
                                      : (rows * topk_blocks);
        const std::size_t blocks = 1u + (total - 1u) / static_cast<std::size_t>(kFillNeg1BlockSize);
        return SelectLaunchConfig{
            .path = SelectKernelPath::FillNeg1Only,
            .grid_x = clamp_grid(blocks, kMaxCandidateGridX),
            .block_x = kFillNeg1BlockSize,
            .use_nontemporal = false,
            .use_lds_cache = false,
        };
    }

    const bool is_fast = (num_blocks <= topk_blocks);
    return SelectLaunchConfig{
        .path = is_fast ? SelectKernelPath::Fast : SelectKernelPath::Radix,
        .grid_x = clamp_grid(rows, kMaxCandidateGridX),
        .block_x = kSelectBlockSize,
        .use_nontemporal = (rows == 1u),
        .use_lds_cache = (!is_fast && num_blocks <= static_cast<std::size_t>(kSelectKeyCacheCap)),
    };
}

MaskLaunchConfig compute_mask_launch_config(
    std::size_t rows, std::size_t width, DataType dtype, std::size_t block_size) {
    if (rows == 0u || width == 0u || block_size == 0u) {
        return MaskLaunchConfig{0u, 0u, 0u, false};
    }
    const std::size_t elems_per_vec = (dtype == DataType::BF16) ? 8u : 4u;
    const std::size_t chunks = ((block_size % elems_per_vec) == 0u) ? (1u + (width - 1u) / elems_per_vec) : width;
    const std::size_t blocks_x = 1u + (chunks - 1u) / static_cast<std::size_t>(kMaskBlockSize);
    return MaskLaunchConfig{
        .grid_x = clamp_grid(blocks_x, kMaxCandidateGridX),
        .grid_y = clamp_grid(rows, kMaxCandidateGridY),
        .block_x = kMaskBlockSize,
        .use_nontemporal = (rows == 1u),
    };
}

}  // namespace detail

namespace {

[[nodiscard]] detail::IndexCandidateTensorMeta extract_meta(const Tensor& tensor) noexcept {
    const auto& buf = tensor.buffer();
    const bool has_buf = static_cast<bool>(buf);
    return detail::IndexCandidateTensorMeta{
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

}  // namespace

Tensor select_candidate_blocks(
    const Tensor& scores, const Tensor& compress_lens, const IndexCandidateOptions& opts, Stream* stream) {
    const detail::IndexCandidateTensorMeta scores_meta = extract_meta(scores);
    const detail::IndexCandidateTensorMeta lens_meta = extract_meta(compress_lens);
    detail::IndexCandidateTensorMeta top_meta{};
    const detail::IndexCandidateTensorMeta* top_meta_ptr = nullptr;
    if (opts.top_blocks_out != nullptr) {
        top_meta = extract_meta(*opts.top_blocks_out);
        top_meta_ptr = &top_meta;
    }
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;

    const detail::SelectCandidateDims dims = detail::validate_select_candidate_blocks_inputs(
        scores_meta,
        lens_meta,
        nullptr,
        top_meta_ptr,
        opts.block_size,
        opts.topk_blocks,
        opts.scores_are_block_max,
        stream_device);

    Tensor mask_out = create_device_tensor(
        Shape{dims.rows, dims.mask_words}, DataType::U32, scores.device(), StorageLayout::RowMajor);

    const detail::SelectLaunchConfig config = detail::compute_select_launch_config(
        dims.rows, dims.num_blocks, dims.topk_blocks, opts.top_blocks_out != nullptr);
    if (config.path == detail::SelectKernelPath::Noop) {
        return mask_out;
    }

    Stream& target_stream = (stream != nullptr) ? *stream : scores.device().compute_stream();
    amiom::detail::ScopedDevice guard(scores.device().ordinal());
    detail::launch_select_candidate_blocks_kernel(
        scores.data(),
        compress_lens.data_as<std::int32_t>(),
        mask_out.data_as<std::uint32_t>(),
        (opts.top_blocks_out != nullptr) ? opts.top_blocks_out->data_as<std::int32_t>() : nullptr,
        dims,
        scores.dtype(),
        config,
        target_stream.raw());
    return mask_out;
}

void select_candidate_blocks(
    const Tensor& scores,
    const Tensor& compress_lens,
    Tensor& mask_out,
    const IndexCandidateOptions& opts,
    Stream* stream) {
    const detail::IndexCandidateTensorMeta scores_meta = extract_meta(scores);
    const detail::IndexCandidateTensorMeta lens_meta = extract_meta(compress_lens);
    const detail::IndexCandidateTensorMeta mask_meta = extract_meta(mask_out);
    detail::IndexCandidateTensorMeta top_meta{};
    const detail::IndexCandidateTensorMeta* top_meta_ptr = nullptr;
    if (opts.top_blocks_out != nullptr) {
        top_meta = extract_meta(*opts.top_blocks_out);
        top_meta_ptr = &top_meta;
    }
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;

    const detail::SelectCandidateDims dims = detail::validate_select_candidate_blocks_inputs(
        scores_meta,
        lens_meta,
        &mask_meta,
        top_meta_ptr,
        opts.block_size,
        opts.topk_blocks,
        opts.scores_are_block_max,
        stream_device);

    const detail::SelectLaunchConfig config = detail::compute_select_launch_config(
        dims.rows, dims.num_blocks, dims.topk_blocks, opts.top_blocks_out != nullptr);
    if (config.path == detail::SelectKernelPath::Noop) {
        return;
    }

    Stream& target_stream = (stream != nullptr) ? *stream : scores.device().compute_stream();
    amiom::detail::ScopedDevice guard(scores.device().ordinal());
    detail::launch_select_candidate_blocks_kernel(
        scores.data(),
        compress_lens.data_as<std::int32_t>(),
        mask_out.data_as<std::uint32_t>(),
        (opts.top_blocks_out != nullptr) ? opts.top_blocks_out->data_as<std::int32_t>() : nullptr,
        dims,
        scores.dtype(),
        config,
        target_stream.raw());
}

Tensor apply_candidate_mask(
    const Tensor& scores, const Tensor& candidate_mask, std::size_t block_size, Stream* stream) {
    const detail::IndexCandidateTensorMeta scores_meta = extract_meta(scores);
    const detail::IndexCandidateTensorMeta mask_meta = extract_meta(candidate_mask);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;

    const detail::ApplyMaskDims dims =
        detail::validate_apply_candidate_mask_inputs(scores_meta, mask_meta, nullptr, block_size, stream_device);

    Tensor out = create_device_tensor(scores.shape(), scores.dtype(), scores.device(), StorageLayout::RowMajor);

    const detail::MaskLaunchConfig config =
        detail::compute_mask_launch_config(dims.rows, dims.width, scores.dtype(), dims.block_size);
    if (config.grid_x == 0u || config.grid_y == 0u) {
        return out;
    }

    Stream& target_stream = (stream != nullptr) ? *stream : scores.device().compute_stream();
    amiom::detail::ScopedDevice guard(scores.device().ordinal());
    detail::launch_apply_candidate_mask_kernel(
        scores.data(),
        candidate_mask.data_as<std::uint32_t>(),
        out.data(),
        dims,
        scores.dtype(),
        config,
        target_stream.raw());
    return out;
}

void apply_candidate_mask(
    const Tensor& scores, const Tensor& candidate_mask, Tensor& out, std::size_t block_size, Stream* stream) {
    const detail::IndexCandidateTensorMeta scores_meta = extract_meta(scores);
    const detail::IndexCandidateTensorMeta mask_meta = extract_meta(candidate_mask);
    const detail::IndexCandidateTensorMeta out_meta = extract_meta(out);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;

    const detail::ApplyMaskDims dims =
        detail::validate_apply_candidate_mask_inputs(scores_meta, mask_meta, &out_meta, block_size, stream_device);

    const detail::MaskLaunchConfig config =
        detail::compute_mask_launch_config(dims.rows, dims.width, scores.dtype(), dims.block_size);
    if (config.grid_x == 0u || config.grid_y == 0u) {
        return;
    }

    Stream& target_stream = (stream != nullptr) ? *stream : scores.device().compute_stream();
    amiom::detail::ScopedDevice guard(scores.device().ordinal());
    detail::launch_apply_candidate_mask_kernel(
        scores.data(),
        candidate_mask.data_as<std::uint32_t>(),
        out.data(),
        dims,
        scores.dtype(),
        config,
        target_stream.raw());
}

}  // namespace amiom::ops
