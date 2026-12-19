// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/silu_glu.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "ops/silu_glu/silu_glu_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace {

[[nodiscard]] Shape make_shape_with_leading(
    const Shape& src, std::size_t src_trailing_rank, std::initializer_list<std::size_t> new_trailing) {
    const std::size_t leading_rank = src.rank() - src_trailing_rank;
    std::vector<std::size_t> dims;
    dims.reserve(leading_rank + new_trailing.size());
    for (std::size_t i = 0; i < leading_rank; ++i) {
        dims.push_back(src[i]);
    }
    for (const std::size_t d : new_trailing) {
        dims.push_back(d);
    }
    return Shape(std::move(dims));
}

}  // namespace

namespace detail {

namespace {

[[nodiscard]] bool ranges_overlap(const SiluGluTensorMeta& lhs, const SiluGluTensorMeta& rhs) noexcept {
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

[[nodiscard]] bool is_exact_same_range(const SiluGluTensorMeta& lhs, const SiluGluTensorMeta& rhs) noexcept {
    return lhs.buffer != nullptr && lhs.buffer == rhs.buffer && lhs.byte_offset == rhs.byte_offset &&
           lhs.byte_size == rhs.byte_size;
}

void validate_single_tensor_meta(const SiluGluTensorMeta& meta, const char* op_name, const char* arg_name) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(std::string(op_name) + ": " + arg_name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
}

void require_bf16_or_f32(const SiluGluTensorMeta& meta, const char* op_name, const char* arg_name) {
    if (meta.dtype != DataType::BF16 && meta.dtype != DataType::F32) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have dtype BF16 or F32, got " +
            std::string(dtype_name(meta.dtype)));
    }
}

void require_same_device(
    const SiluGluTensorMeta& meta, const void* ref_device, const char* op_name, const char* arg_name) {
    if (meta.device != ref_device) {
        throw std::invalid_argument(std::string(op_name) + ": " + arg_name + " must reside on the same device");
    }
}

void require_stream_device(const void* stream_device, const void* ref_device, const char* op_name) {
    if (stream_device != nullptr && stream_device != ref_device) {
        throw std::invalid_argument(std::string(op_name) + ": stream must belong to the same device as inputs");
    }
}

void require_finite_limit(float limit, const char* op_name) {
    if (!std::isfinite(limit)) {
        throw std::invalid_argument(std::string(op_name) + ": limit must be finite");
    }
}

[[nodiscard]] std::size_t compute_leading_rows(const Shape& shape, std::size_t trailing_rank, const char* op_name) {
    const std::size_t leading_rank = shape.rank() - trailing_rank;
    for (std::size_t i = 0; i < leading_rank; ++i) {
        if (shape[i] == 0u) {
            return 0u;
        }
    }
    std::size_t rows = 1u;
    for (std::size_t i = 0; i < leading_rank; ++i) {
        const std::size_t dim = shape[i];
        if (rows > std::numeric_limits<std::size_t>::max() / dim) {
            throw std::invalid_argument(
                std::string(op_name) + ": leading dimensions overflow row count for shape " + shape.to_string());
        }
        rows *= dim;
    }
    return rows;
}

void validate_row_weights(
    const SiluGluTensorMeta& row_weights,
    const Shape& input_shape,
    std::size_t rows,
    const void* ref_device,
    const char* op_name) {
    validate_single_tensor_meta(row_weights, op_name, "row_weights");
    require_bf16_or_f32(row_weights, op_name, "row_weights");
    require_same_device(row_weights, ref_device, op_name, "row_weights");

    const Shape expected_1d{rows};
    const Shape expected_nd = make_shape_with_leading(input_shape, 1u, {1u});
    if (*row_weights.shape != expected_1d && *row_weights.shape != expected_nd) {
        throw std::invalid_argument(
            std::string(op_name) + ": row_weights shape " + row_weights.shape->to_string() + " must be " +
            expected_1d.to_string() + " or " + expected_nd.to_string());
    }
}

[[nodiscard]] std::uint32_t capped_grid_dim(std::size_t count, std::uint32_t divisor) noexcept {
    const std::size_t blocks = (count - 1u) / static_cast<std::size_t>(divisor) + 1u;
    return (blocks > static_cast<std::size_t>(kMaxSiluGluGridDim)) ? kMaxSiluGluGridDim
                                                                   : static_cast<std::uint32_t>(blocks);
}

}  // namespace

SiluGluDims validate_silu_glu_inputs(
    const SiluGluTensorMeta& gate,
    const SiluGluTensorMeta& up,
    const SiluGluTensorMeta* out,
    float limit,
    const SiluGluTensorMeta* row_weights,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::silu_glu";
    validate_single_tensor_meta(gate, kOp, "gate");
    validate_single_tensor_meta(up, kOp, "up");
    if (out != nullptr) {
        validate_single_tensor_meta(*out, kOp, "out");
    }

    require_bf16_or_f32(gate, kOp, "gate");
    require_bf16_or_f32(up, kOp, "up");
    if (gate.dtype != up.dtype) {
        throw std::invalid_argument(
            std::string(kOp) + ": gate and up must have matching dtypes, got " + std::string(dtype_name(gate.dtype)) +
            " and " + std::string(dtype_name(up.dtype)));
    }
    require_same_device(up, gate.device, kOp, "up");
    require_finite_limit(limit, kOp);

    if (gate.shape->rank() < 1u) {
        throw std::invalid_argument(
            std::string(kOp) + ": gate must have rank >= 1 ([..., I]), got " + gate.shape->to_string());
    }
    const std::size_t inter_dim = (*gate.shape)[gate.shape->rank() - 1u];
    if (inter_dim == 0u) {
        throw std::invalid_argument(std::string(kOp) + ": gate last dim I must be >= 1");
    }
    if (*up.shape != *gate.shape) {
        throw std::invalid_argument(
            std::string(kOp) + ": shape mismatch for up " + up.shape->to_string() + " (expected " +
            gate.shape->to_string() + ")");
    }

    const std::size_t rows = compute_leading_rows(*gate.shape, 1u, kOp);

    if (row_weights != nullptr) {
        validate_row_weights(*row_weights, *gate.shape, rows, gate.device, kOp);
    }

    if (out != nullptr) {
        require_bf16_or_f32(*out, kOp, "out");
        require_same_device(*out, gate.device, kOp, "out");
        if (*out->shape != *gate.shape) {
            throw std::invalid_argument(
                std::string(kOp) + ": shape mismatch for out " + out->shape->to_string() + " (expected " +
                gate.shape->to_string() + ")");
        }
        if (ranges_overlap(*out, gate) && (!is_exact_same_range(*out, gate) || out->dtype != gate.dtype)) {
            throw std::invalid_argument(
                std::string(kOp) + ": out may only alias gate at the exact same address and dtype");
        }
        if (ranges_overlap(*out, up) && (!is_exact_same_range(*out, up) || out->dtype != up.dtype)) {
            throw std::invalid_argument(
                std::string(kOp) + ": out may only alias up at the exact same address and dtype");
        }
        if (row_weights != nullptr && ranges_overlap(*out, *row_weights)) {
            throw std::invalid_argument(std::string(kOp) + ": out must not alias row_weights");
        }
    }

    require_stream_device(stream_device, gate.device, kOp);
    return SiluGluDims{.rows = rows, .inter_dim = inter_dim};
}

SiluGluDims validate_silu_glu_concat_inputs(
    const SiluGluTensorMeta& gate_up,
    const SiluGluTensorMeta* out,
    float limit,
    const SiluGluTensorMeta* row_weights,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::silu_glu_concat";
    validate_single_tensor_meta(gate_up, kOp, "gate_up");
    if (out != nullptr) {
        validate_single_tensor_meta(*out, kOp, "out");
    }

    require_bf16_or_f32(gate_up, kOp, "gate_up");
    require_finite_limit(limit, kOp);

    if (gate_up.shape->rank() < 1u) {
        throw std::invalid_argument(
            std::string(kOp) + ": gate_up must have rank >= 1 ([..., 2*I]), got " + gate_up.shape->to_string());
    }
    const std::size_t last_dim = (*gate_up.shape)[gate_up.shape->rank() - 1u];
    if (last_dim < 2u || (last_dim % 2u) != 0u) {
        throw std::invalid_argument(
            std::string(kOp) + ": gate_up last dim must be an even integer >= 2, got " + gate_up.shape->to_string());
    }
    const std::size_t inter_dim = last_dim / 2u;
    const std::size_t rows = compute_leading_rows(*gate_up.shape, 1u, kOp);

    if (row_weights != nullptr) {
        validate_row_weights(*row_weights, *gate_up.shape, rows, gate_up.device, kOp);
    }

    if (out != nullptr) {
        require_bf16_or_f32(*out, kOp, "out");
        require_same_device(*out, gate_up.device, kOp, "out");
        const Shape expected_out = make_shape_with_leading(*gate_up.shape, 1u, {inter_dim});
        if (*out->shape != expected_out) {
            throw std::invalid_argument(
                std::string(kOp) + ": shape mismatch for out " + out->shape->to_string() + " (expected " +
                expected_out.to_string() + ")");
        }
        if (ranges_overlap(*out, gate_up)) {
            throw std::invalid_argument(std::string(kOp) + ": out must not alias gate_up");
        }
        if (row_weights != nullptr && ranges_overlap(*out, *row_weights)) {
            throw std::invalid_argument(std::string(kOp) + ": out must not alias row_weights");
        }
    }

    require_stream_device(stream_device, gate_up.device, kOp);
    return SiluGluDims{.rows = rows, .inter_dim = inter_dim};
}

SiluGluLaunchConfig compute_silu_glu_launch_config(std::size_t rows, std::size_t inter_dim, bool aligned16) {
    if (rows == 0u || inter_dim == 0u) {
        return SiluGluLaunchConfig{0u, 0u, 0u, false, false};
    }
    const bool use_vec8 = aligned16 && (inter_dim % 8u == 0u);
    const std::size_t work_items = use_vec8 ? (inter_dim / 8u) : inter_dim;
    const std::uint32_t grid_x = capped_grid_dim(work_items, kSiluGluBlockSize);
    const std::uint32_t grid_y =
        (rows > static_cast<std::size_t>(kMaxSiluGluGridDim)) ? kMaxSiluGluGridDim : static_cast<std::uint32_t>(rows);
    return SiluGluLaunchConfig{
        .grid_x = grid_x,
        .grid_y = grid_y,
        .block_x = kSiluGluBlockSize,
        .use_vec8 = use_vec8,
        .use_nontemporal = (rows == 1u),
    };
}

}  // namespace detail

namespace {

[[nodiscard]] detail::SiluGluTensorMeta extract_meta(const Tensor& tensor) noexcept {
    const auto& buf = tensor.buffer();
    const bool has_buf = static_cast<bool>(buf);
    return detail::SiluGluTensorMeta{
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

void dispatch_silu_glu(
    const Tensor& gate,
    const Tensor& up,
    Tensor& out,
    detail::SiluGluDims dims,
    float limit,
    const Tensor* row_weights,
    Stream* stream) {
    if (dims.rows == 0u) {
        return;
    }
    const bool aligned16 =
        is_ptr_aligned(gate.data(), 16u) && is_ptr_aligned(up.data(), 16u) && is_ptr_aligned(out.data(), 16u);
    const detail::SiluGluLaunchConfig config =
        detail::compute_silu_glu_launch_config(dims.rows, dims.inter_dim, aligned16);
    Stream& target_stream = (stream != nullptr) ? *stream : gate.device().compute_stream();
    amiom::detail::ScopedDevice guard(gate.device().ordinal());
    detail::launch_silu_glu_kernel(
        gate.data(),
        up.data(),
        out.data(),
        gate.dtype(),
        out.dtype(),
        (row_weights != nullptr) ? row_weights->data() : nullptr,
        (row_weights != nullptr) ? row_weights->dtype() : DataType::F32,
        dims.rows,
        dims.inter_dim,
        limit,
        false,
        config,
        target_stream.raw());
}

void dispatch_silu_glu_concat(
    const Tensor& gate_up,
    Tensor& out,
    detail::SiluGluDims dims,
    float limit,
    const Tensor* row_weights,
    Stream* stream) {
    if (dims.rows == 0u) {
        return;
    }
    const bool aligned16 = is_ptr_aligned(gate_up.data(), 16u) && is_ptr_aligned(out.data(), 16u);
    const detail::SiluGluLaunchConfig config =
        detail::compute_silu_glu_launch_config(dims.rows, dims.inter_dim, aligned16);
    Stream& target_stream = (stream != nullptr) ? *stream : gate_up.device().compute_stream();
    amiom::detail::ScopedDevice guard(gate_up.device().ordinal());
    detail::launch_silu_glu_kernel(
        gate_up.data(),
        nullptr,
        out.data(),
        gate_up.dtype(),
        out.dtype(),
        (row_weights != nullptr) ? row_weights->data() : nullptr,
        (row_weights != nullptr) ? row_weights->dtype() : DataType::F32,
        dims.rows,
        dims.inter_dim,
        limit,
        true,
        config,
        target_stream.raw());
}

}  // namespace

Tensor silu_glu(const Tensor& gate, const Tensor& up, float limit, const Tensor* row_weights, Stream* stream) {
    const detail::SiluGluTensorMeta gate_meta = extract_meta(gate);
    const detail::SiluGluTensorMeta up_meta = extract_meta(up);
    detail::SiluGluTensorMeta weight_meta;
    const detail::SiluGluTensorMeta* weight_ptr = nullptr;
    if (row_weights != nullptr) {
        weight_meta = extract_meta(*row_weights);
        weight_ptr = &weight_meta;
    }
    const detail::SiluGluDims dims =
        detail::validate_silu_glu_inputs(gate_meta, up_meta, nullptr, limit, weight_ptr, stream_device_ptr(stream));

    Tensor out = create_device_tensor(gate.shape(), gate.dtype(), gate.device(), StorageLayout::RowMajor);
    dispatch_silu_glu(gate, up, out, dims, limit, row_weights, stream);
    return out;
}

void silu_glu(
    const Tensor& gate, const Tensor& up, Tensor& out, float limit, const Tensor* row_weights, Stream* stream) {
    const detail::SiluGluTensorMeta gate_meta = extract_meta(gate);
    const detail::SiluGluTensorMeta up_meta = extract_meta(up);
    const detail::SiluGluTensorMeta out_meta = extract_meta(out);
    detail::SiluGluTensorMeta weight_meta;
    const detail::SiluGluTensorMeta* weight_ptr = nullptr;
    if (row_weights != nullptr) {
        weight_meta = extract_meta(*row_weights);
        weight_ptr = &weight_meta;
    }
    const detail::SiluGluDims dims =
        detail::validate_silu_glu_inputs(gate_meta, up_meta, &out_meta, limit, weight_ptr, stream_device_ptr(stream));
    dispatch_silu_glu(gate, up, out, dims, limit, row_weights, stream);
}

Tensor silu_glu_concat(const Tensor& gate_up, float limit, const Tensor* row_weights, Stream* stream) {
    const detail::SiluGluTensorMeta gu_meta = extract_meta(gate_up);
    detail::SiluGluTensorMeta weight_meta;
    const detail::SiluGluTensorMeta* weight_ptr = nullptr;
    if (row_weights != nullptr) {
        weight_meta = extract_meta(*row_weights);
        weight_ptr = &weight_meta;
    }
    const detail::SiluGluDims dims =
        detail::validate_silu_glu_concat_inputs(gu_meta, nullptr, limit, weight_ptr, stream_device_ptr(stream));

    Tensor out = create_device_tensor(
        make_shape_with_leading(gate_up.shape(), 1u, {dims.inter_dim}),
        gate_up.dtype(),
        gate_up.device(),
        StorageLayout::RowMajor);
    dispatch_silu_glu_concat(gate_up, out, dims, limit, row_weights, stream);
    return out;
}

void silu_glu_concat(const Tensor& gate_up, Tensor& out, float limit, const Tensor* row_weights, Stream* stream) {
    const detail::SiluGluTensorMeta gu_meta = extract_meta(gate_up);
    const detail::SiluGluTensorMeta out_meta = extract_meta(out);
    detail::SiluGluTensorMeta weight_meta;
    const detail::SiluGluTensorMeta* weight_ptr = nullptr;
    if (row_weights != nullptr) {
        weight_meta = extract_meta(*row_weights);
        weight_ptr = &weight_meta;
    }
    const detail::SiluGluDims dims =
        detail::validate_silu_glu_concat_inputs(gu_meta, &out_meta, limit, weight_ptr, stream_device_ptr(stream));
    dispatch_silu_glu_concat(gate_up, out, dims, limit, row_weights, stream);
}

}  // namespace amiom::ops
