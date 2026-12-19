// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/argmax.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "ops/argmax/argmax_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace detail {

namespace {

[[nodiscard]] bool is_supported_argmax_dtype(DataType dt) noexcept {
    return dt == DataType::F32 || dt == DataType::BF16;
}

[[nodiscard]] bool ranges_overlap(const ArgmaxTensorMeta& lhs, const ArgmaxTensorMeta& rhs) noexcept {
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

void validate_single_tensor_meta(const ArgmaxTensorMeta& meta, const char* name) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(std::string("amiom::ops::argmax: ") + name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string("amiom::ops::argmax: ") + name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
}

[[nodiscard]] std::size_t compute_leading_rows(const Shape& shape) {
    const auto leading = shape.dims().subspan(0u, shape.rank() - 1u);
    for (const std::size_t dim : leading) {
        if (dim == 0u) {
            return 0u;
        }
    }
    std::size_t rows = 1u;
    for (const std::size_t dim : leading) {
        if (dim > std::numeric_limits<std::size_t>::max() / rows) {
            throw std::invalid_argument(
                "amiom::ops::argmax: leading dimensions overflow row count for shape " + shape.to_string());
        }
        rows *= dim;
    }
    return rows;
}

}  // namespace

ArgmaxLaunchConfig compute_argmax_launch_config(std::size_t rows) {
    if (rows == 0u) {
        return ArgmaxLaunchConfig{0u, 0u, false};
    }
    const std::uint32_t grid_x =
        (rows > static_cast<std::size_t>(kMaxArgmaxGridX)) ? kMaxArgmaxGridX : static_cast<std::uint32_t>(rows);
    return ArgmaxLaunchConfig{
        .grid_x = grid_x,
        .block_x = kArgmaxBlockSize,
        .use_nontemporal = (rows == 1u),
    };
}

ArgmaxDims validate_argmax_inputs(
    const ArgmaxTensorMeta& logits, const ArgmaxTensorMeta* out, const void* stream_device) {
    validate_single_tensor_meta(logits, "logits");
    if (out != nullptr) {
        validate_single_tensor_meta(*out, "out");
    }

    if (!is_supported_argmax_dtype(logits.dtype)) {
        throw std::invalid_argument(
            "amiom::ops::argmax: unsupported logits dtype " + std::string(dtype_name(logits.dtype)) +
            " (expected F32 or BF16)");
    }

    const std::size_t rank = logits.shape->rank();
    if (rank < 2u) {
        throw std::invalid_argument(
            "amiom::ops::argmax: logits must have rank >= 2, got shape " + logits.shape->to_string());
    }

    const std::size_t vocab_size = (*logits.shape)[rank - 1u];
    const auto max_vocab = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    if (vocab_size == 0u || vocab_size > max_vocab) {
        throw std::invalid_argument(
            "amiom::ops::argmax: innermost dimension V must be in [1, INT32_MAX], got " + std::to_string(vocab_size));
    }

    const std::size_t rows = compute_leading_rows(*logits.shape);

    if (out != nullptr) {
        if (out->dtype != DataType::I32) {
            throw std::invalid_argument(
                "amiom::ops::argmax: out must have dtype I32, got " + std::string(dtype_name(out->dtype)));
        }
        if (out->device != logits.device) {
            throw std::invalid_argument("amiom::ops::argmax: out must reside on the same device as logits");
        }
        const Shape expected_out(logits.shape->dims().subspan(0u, rank - 1u));
        if (*out->shape != expected_out) {
            throw std::invalid_argument(
                "amiom::ops::argmax: shape mismatch for out " + out->shape->to_string() + " (expected " +
                expected_out.to_string() + ")");
        }
        if (ranges_overlap(logits, *out)) {
            throw std::invalid_argument("amiom::ops::argmax: out must not alias logits");
        }
    }

    if (stream_device != nullptr && stream_device != logits.device) {
        throw std::invalid_argument("amiom::ops::argmax: stream must belong to the same device as logits");
    }

    return ArgmaxDims{.rows = rows, .vocab_size = vocab_size};
}

}  // namespace detail

namespace {

[[nodiscard]] detail::ArgmaxTensorMeta extract_meta(const Tensor& tensor) noexcept {
    const auto& buf = tensor.buffer();
    const bool has_buf = static_cast<bool>(buf);
    return detail::ArgmaxTensorMeta{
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

Tensor argmax(const Tensor& logits, Stream* stream) {
    const detail::ArgmaxTensorMeta logits_meta = extract_meta(logits);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    const detail::ArgmaxDims dims = detail::validate_argmax_inputs(logits_meta, nullptr, stream_device);

    const Shape out_shape(logits.shape().dims().subspan(0u, logits.shape().rank() - 1u));
    Tensor out = create_device_tensor(out_shape, DataType::I32, logits.device(), StorageLayout::RowMajor);
    if (dims.rows == 0u) {
        return out;
    }

    const detail::ArgmaxLaunchConfig config = detail::compute_argmax_launch_config(dims.rows);
    Stream& target_stream = (stream != nullptr) ? *stream : logits.device().compute_stream();
    amiom::detail::ScopedDevice guard(logits.device().ordinal());
    detail::launch_argmax_kernel(
        logits.data(),
        out.data_as<std::int32_t>(),
        dims.rows,
        dims.vocab_size,
        logits.dtype(),
        config,
        target_stream.raw());
    return out;
}

void argmax(const Tensor& logits, Tensor& out, Stream* stream) {
    const detail::ArgmaxTensorMeta logits_meta = extract_meta(logits);
    const detail::ArgmaxTensorMeta out_meta = extract_meta(out);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    const detail::ArgmaxDims dims = detail::validate_argmax_inputs(logits_meta, &out_meta, stream_device);
    if (dims.rows == 0u) {
        return;
    }

    const detail::ArgmaxLaunchConfig config = detail::compute_argmax_launch_config(dims.rows);
    Stream& target_stream = (stream != nullptr) ? *stream : logits.device().compute_stream();
    amiom::detail::ScopedDevice guard(logits.device().ordinal());
    detail::launch_argmax_kernel(
        logits.data(),
        out.data_as<std::int32_t>(),
        dims.rows,
        dims.vocab_size,
        logits.dtype(),
        config,
        target_stream.raw());
}

}  // namespace amiom::ops
