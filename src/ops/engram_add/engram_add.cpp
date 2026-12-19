// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/engram_add.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "ops/engram_add/engram_add_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace detail {

namespace {

[[nodiscard]] bool ranges_overlap(const EngramAddTensorMeta& lhs, const EngramAddTensorMeta& rhs) noexcept {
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

[[nodiscard]] bool is_exact_same_range(const EngramAddTensorMeta& lhs, const EngramAddTensorMeta& rhs) noexcept {
    return lhs.buffer != nullptr && lhs.buffer == rhs.buffer && lhs.byte_offset == rhs.byte_offset &&
           lhs.byte_size == rhs.byte_size;
}

void validate_single_tensor_meta(const EngramAddTensorMeta& meta, const char* op_name, const char* arg_name) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(std::string(op_name) + ": " + arg_name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
}

void require_f32(const EngramAddTensorMeta& meta, const char* op_name, const char* arg_name) {
    if (meta.dtype != DataType::F32) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have dtype F32, got " +
            std::string(dtype_name(meta.dtype)));
    }
}

void require_bf16_or_f32(const EngramAddTensorMeta& meta, const char* op_name, const char* arg_name) {
    if (meta.dtype != DataType::BF16 && meta.dtype != DataType::F32) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have dtype BF16 or F32, got " +
            std::string(dtype_name(meta.dtype)));
    }
}

[[nodiscard]] EngramMaskKind validate_mask_dtype(const EngramAddTensorMeta& mask, const char* op_name) {
    switch (mask.dtype) {
        case DataType::I32: return EngramMaskKind::I32;
        case DataType::U8: return EngramMaskKind::U8;
        case DataType::BOOL: return EngramMaskKind::Bool;
        default:
            throw std::invalid_argument(
                std::string(op_name) + ": image_mask must have dtype I32, U8, or BOOL, got " +
                std::string(dtype_name(mask.dtype)));
    }
}

void require_same_device(
    const EngramAddTensorMeta& meta, const void* ref_device, const char* op_name, const char* arg_name) {
    if (meta.device != ref_device) {
        throw std::invalid_argument(std::string(op_name) + ": " + arg_name + " must reside on the same device");
    }
}

void require_stream_device(const void* stream_device, const void* ref_device, const char* op_name) {
    if (stream_device != nullptr && stream_device != ref_device) {
        throw std::invalid_argument(std::string(op_name) + ": stream must belong to the same device as inputs");
    }
}

void require_shape(const EngramAddTensorMeta& meta, const Shape& expected, const char* op_name, const char* arg_name) {
    if (*meta.shape != expected) {
        throw std::invalid_argument(
            std::string(op_name) + ": shape mismatch for " + arg_name + " " + meta.shape->to_string() + " (expected " +
            expected.to_string() + ")");
    }
}

void require_no_overlap(
    const EngramAddTensorMeta& out,
    const EngramAddTensorMeta& other,
    const char* op_name,
    const char* out_name,
    const char* other_name) {
    if (ranges_overlap(out, other)) {
        throw std::invalid_argument(std::string(op_name) + ": " + out_name + " must not alias " + other_name);
    }
}

}  // namespace

EngramAddDims validate_engram_add_inputs(
    const EngramAddTensorMeta& streams,
    const EngramAddTensorMeta& kv,
    const EngramAddTensorMeta& q_weight,
    const EngramAddTensorMeta& k_weight,
    const EngramAddTensorMeta* out,
    const EngramAddTensorMeta* image_mask,
    EngramAddParams params,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::engram_add";
    validate_single_tensor_meta(streams, kOp, "streams");
    validate_single_tensor_meta(kv, kOp, "kv");
    validate_single_tensor_meta(q_weight, kOp, "q_weight");
    validate_single_tensor_meta(k_weight, kOp, "k_weight");
    if (out != nullptr) {
        validate_single_tensor_meta(*out, kOp, "out");
    }
    if (image_mask != nullptr) {
        validate_single_tensor_meta(*image_mask, kOp, "image_mask");
    }

    require_f32(streams, kOp, "streams");
    require_bf16_or_f32(kv, kOp, "kv");
    require_bf16_or_f32(q_weight, kOp, "q_weight");
    require_bf16_or_f32(k_weight, kOp, "k_weight");
    require_same_device(kv, streams.device, kOp, "kv");
    require_same_device(q_weight, streams.device, kOp, "q_weight");
    require_same_device(k_weight, streams.device, kOp, "k_weight");

    EngramMaskKind mask_kind = EngramMaskKind::None;
    if (image_mask != nullptr) {
        mask_kind = validate_mask_dtype(*image_mask, kOp);
        require_same_device(*image_mask, streams.device, kOp, "image_mask");
    }

    if (!std::isfinite(params.eps) || params.eps < 0.0f) {
        throw std::invalid_argument(std::string(kOp) + ": eps must be finite and >= 0");
    }
    if (!std::isfinite(params.gate_eps) || params.gate_eps < 0.0f) {
        throw std::invalid_argument(std::string(kOp) + ": gate_eps must be finite and >= 0");
    }

    if (streams.shape->rank() != 3u) {
        throw std::invalid_argument(
            std::string(kOp) + ": streams must have rank 3 ([R, S, D]), got " + streams.shape->to_string());
    }
    const std::size_t rows = (*streams.shape)[0];
    const std::size_t stream_count = (*streams.shape)[1];
    const std::size_t dim = (*streams.shape)[2];
    if (stream_count == 0u) {
        throw std::invalid_argument(std::string(kOp) + ": streams dim S must be >= 1");
    }
    if (dim == 0u) {
        throw std::invalid_argument(std::string(kOp) + ": streams dim D must be >= 1");
    }
    if (stream_count == std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument(std::string(kOp) + ": (S + 1) * D overflows size_t");
    }
    const std::size_t kv_groups = stream_count + 1u;
    if (kv_groups > std::numeric_limits<std::size_t>::max() / dim) {
        throw std::invalid_argument(std::string(kOp) + ": (S + 1) * D overflows size_t");
    }
    const std::size_t kv_cols = kv_groups * dim;

    require_shape(kv, Shape{rows, kv_cols}, kOp, "kv");
    require_shape(q_weight, Shape{stream_count, dim}, kOp, "q_weight");
    require_shape(k_weight, Shape{stream_count, dim}, kOp, "k_weight");
    if (image_mask != nullptr) {
        require_shape(*image_mask, Shape{rows}, kOp, "image_mask");
    }

    if (out != nullptr) {
        require_f32(*out, kOp, "out");
        require_same_device(*out, streams.device, kOp, "out");
        require_shape(*out, Shape{rows, stream_count, dim}, kOp, "out");
        require_no_overlap(*out, kv, kOp, "out", "kv");
        require_no_overlap(*out, q_weight, kOp, "out", "q_weight");
        require_no_overlap(*out, k_weight, kOp, "out", "k_weight");
        if (image_mask != nullptr) {
            require_no_overlap(*out, *image_mask, kOp, "out", "image_mask");
        }
        if (ranges_overlap(*out, streams) && !is_exact_same_range(*out, streams)) {
            throw std::invalid_argument(
                std::string(kOp) + ": out may only alias streams when pointing to the exact same tensor range");
        }
    }

    require_stream_device(stream_device, streams.device, kOp);
    return EngramAddDims{.rows = rows, .streams = stream_count, .dim = dim, .mask_kind = mask_kind};
}

EngramAddLaunchConfig compute_engram_add_launch_config(
    std::size_t rows, std::size_t streams, std::size_t dim, bool aligned) noexcept {
    if (rows == 0u || streams == 0u || dim == 0u) {
        return EngramAddLaunchConfig{0u, 0u, 0u, false};
    }
    const std::uint32_t grid_x = (streams > static_cast<std::size_t>(kMaxEngramAddGridDim))
                                     ? kMaxEngramAddGridDim
                                     : static_cast<std::uint32_t>(streams);
    const std::uint32_t grid_y = (rows > static_cast<std::size_t>(kMaxEngramAddGridDim))
                                     ? kMaxEngramAddGridDim
                                     : static_cast<std::uint32_t>(rows);
    return EngramAddLaunchConfig{
        .grid_x = grid_x,
        .grid_y = grid_y,
        .block_x = kEngramAddBlockSize,
        .vectorized = aligned && (dim % 4u == 0u),
    };
}

}  // namespace detail

namespace {

[[nodiscard]] detail::EngramAddTensorMeta extract_meta(const Tensor& tensor) noexcept {
    const auto& buf = tensor.buffer();
    const bool has_buf = static_cast<bool>(buf);
    return detail::EngramAddTensorMeta{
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

[[nodiscard]] const void* stream_device_ptr(const Stream* stream) noexcept {
    return (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
}

[[nodiscard]] bool is_ptr_aligned(const void* ptr, std::size_t alignment) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) & (alignment - 1u)) == 0u;
}

void dispatch_engram_add(
    const Tensor& streams,
    const Tensor& kv,
    const Tensor& q_weight,
    const Tensor& k_weight,
    Tensor& out,
    const Tensor* image_mask,
    const detail::EngramAddDims& dims,
    EngramAddParams params,
    Stream* stream) {
    if (dims.rows == 0u) {
        return;
    }
    const std::size_t kv_align = (kv.dtype() == DataType::BF16) ? 8u : 16u;
    const std::size_t qw_align = (q_weight.dtype() == DataType::BF16) ? 8u : 16u;
    const std::size_t kw_align = (k_weight.dtype() == DataType::BF16) ? 8u : 16u;
    const bool aligned = is_ptr_aligned(streams.data(), 16u) && is_ptr_aligned(out.data(), 16u) &&
                         is_ptr_aligned(kv.data(), kv_align) && is_ptr_aligned(q_weight.data(), qw_align) &&
                         is_ptr_aligned(k_weight.data(), kw_align);
    const detail::EngramAddLaunchConfig config =
        detail::compute_engram_add_launch_config(dims.rows, dims.streams, dims.dim, aligned);
    Stream& target_stream = (stream != nullptr) ? *stream : streams.device().compute_stream();
    amiom::detail::ScopedDevice guard(streams.device().ordinal());
    detail::launch_engram_add_kernel(
        streams.data_as<const float>(),
        kv.data(),
        kv.dtype(),
        q_weight.data(),
        q_weight.dtype(),
        k_weight.data(),
        k_weight.dtype(),
        out.data_as<float>(),
        (image_mask != nullptr) ? static_cast<const void*>(image_mask->data()) : nullptr,
        dims.mask_kind,
        dims.rows,
        dims.streams,
        dims.dim,
        params,
        config,
        target_stream.raw());
}

}  // namespace

Tensor engram_add(
    const Tensor& streams,
    const Tensor& kv,
    const Tensor& q_weight,
    const Tensor& k_weight,
    const Tensor* image_mask,
    EngramAddParams params,
    Stream* stream) {
    const detail::EngramAddTensorMeta streams_meta = extract_meta(streams);
    const detail::EngramAddTensorMeta kv_meta = extract_meta(kv);
    const detail::EngramAddTensorMeta qw_meta = extract_meta(q_weight);
    const detail::EngramAddTensorMeta kw_meta = extract_meta(k_weight);
    const detail::EngramAddTensorMeta mask_meta =
        (image_mask != nullptr) ? extract_meta(*image_mask) : detail::EngramAddTensorMeta{};
    const detail::EngramAddDims dims = detail::validate_engram_add_inputs(
        streams_meta,
        kv_meta,
        qw_meta,
        kw_meta,
        nullptr,
        (image_mask != nullptr) ? &mask_meta : nullptr,
        params,
        stream_device_ptr(stream));

    Tensor out = create_device_tensor(streams.shape(), DataType::F32, streams.device(), StorageLayout::RowMajor);
    dispatch_engram_add(streams, kv, q_weight, k_weight, out, image_mask, dims, params, stream);
    return out;
}

void engram_add(
    const Tensor& streams,
    const Tensor& kv,
    const Tensor& q_weight,
    const Tensor& k_weight,
    Tensor& out,
    const Tensor* image_mask,
    EngramAddParams params,
    Stream* stream) {
    const detail::EngramAddTensorMeta streams_meta = extract_meta(streams);
    const detail::EngramAddTensorMeta kv_meta = extract_meta(kv);
    const detail::EngramAddTensorMeta qw_meta = extract_meta(q_weight);
    const detail::EngramAddTensorMeta kw_meta = extract_meta(k_weight);
    const detail::EngramAddTensorMeta out_meta = extract_meta(out);
    const detail::EngramAddTensorMeta mask_meta =
        (image_mask != nullptr) ? extract_meta(*image_mask) : detail::EngramAddTensorMeta{};
    const detail::EngramAddDims dims = detail::validate_engram_add_inputs(
        streams_meta,
        kv_meta,
        qw_meta,
        kw_meta,
        &out_meta,
        (image_mask != nullptr) ? &mask_meta : nullptr,
        params,
        stream_device_ptr(stream));
    dispatch_engram_add(streams, kv, q_weight, k_weight, out, image_mask, dims, params, stream);
}

}  // namespace amiom::ops
