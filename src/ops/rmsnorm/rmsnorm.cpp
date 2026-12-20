// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/rmsnorm.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "ops/rmsnorm/rmsnorm_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace detail {

namespace {

[[nodiscard]] bool is_supported_dtype(DataType dtype) noexcept {
    return dtype == DataType::F32 || dtype == DataType::BF16;
}

[[nodiscard]] bool ranges_overlap(const RmsNormTensorMeta& lhs, const RmsNormTensorMeta& rhs) noexcept {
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

[[nodiscard]] bool is_exact_same_range(const RmsNormTensorMeta& lhs, const RmsNormTensorMeta& rhs) noexcept {
    return lhs.buffer != nullptr && lhs.buffer == rhs.buffer && lhs.byte_offset == rhs.byte_offset &&
           lhs.byte_size == rhs.byte_size;
}

void validate_tensor_meta(const RmsNormTensorMeta& meta, const char* arg_name) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(std::string("rmsnorm: ") + arg_name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string("rmsnorm: ") + arg_name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
    if (!is_supported_dtype(meta.dtype)) {
        throw std::invalid_argument(
            std::string("rmsnorm: ") + arg_name + " must have dtype F32 or BF16, got " +
            std::string(dtype_name(meta.dtype)));
    }
}

[[nodiscard]] std::size_t compute_leading_rows(const Shape& shape) {
    const std::size_t leading_rank = shape.rank() - 1u;
    for (std::size_t i = 0u; i < leading_rank; ++i) {
        if (shape[i] == 0u) {
            return 0u;
        }
    }
    std::size_t rows = 1u;
    for (std::size_t i = 0u; i < leading_rank; ++i) {
        const std::size_t dim = shape[i];
        if (rows > std::numeric_limits<std::size_t>::max() / dim) {
            throw std::invalid_argument(
                "rmsnorm: leading dimensions overflow row count for shape " + shape.to_string());
        }
        rows *= dim;
    }
    return rows;
}

[[nodiscard]] RmsNormTensorMeta make_tensor_meta(const Tensor& tensor) noexcept {
    if (!tensor.buffer()) {
        return RmsNormTensorMeta{};
    }
    return RmsNormTensorMeta{
        .has_buffer = true,
        .buffer = tensor.buffer().get(),
        .byte_offset = tensor.byte_offset(),
        .byte_size = tensor.byte_size(),
        .shape = &tensor.shape(),
        .dtype = tensor.dtype(),
        .layout = tensor.layout(),
        .device = &tensor.device(),
    };
}

[[nodiscard]] bool is_16b_aligned(const void* ptr) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) & (kRmsNormFastAlignBytes - 1u)) == 0u;
}

}  // namespace

RmsNormDims validate_rmsnorm_inputs(
    const RmsNormTensorMeta& x,
    const RmsNormTensorMeta& weight,
    const RmsNormTensorMeta* out,
    DataType out_dtype,
    float eps,
    const void* stream_device) {
    validate_tensor_meta(x, "x");
    if (x.shape->rank() < 1u) {
        throw std::invalid_argument("rmsnorm: x must have rank >= 1, got " + x.shape->to_string());
    }
    const std::size_t width = (*x.shape)[x.shape->rank() - 1u];
    if (width == 0u) {
        throw std::invalid_argument("rmsnorm: x last dimension (width) must be >= 1, got " + x.shape->to_string());
    }
    const std::size_t rows = compute_leading_rows(*x.shape);

    validate_tensor_meta(weight, "weight");
    if (weight.device != x.device) {
        throw std::invalid_argument("rmsnorm: weight must reside on the same device as x");
    }
    const Shape expected_weight_shape{width};
    if (*weight.shape != expected_weight_shape) {
        throw std::invalid_argument(
            "rmsnorm: weight shape " + weight.shape->to_string() + " must be 1D [" + std::to_string(width) + "]");
    }

    if (!std::isfinite(eps) || eps < 0.0f) {
        throw std::invalid_argument("rmsnorm: eps must be finite and >= 0");
    }

    if (stream_device != nullptr && stream_device != x.device) {
        throw std::invalid_argument("rmsnorm: stream must belong to the same device as x");
    }

    if (!is_supported_dtype(out_dtype)) {
        throw std::invalid_argument(
            "rmsnorm: out_dtype must be F32 or BF16, got " + std::string(dtype_name(out_dtype)));
    }

    if (out != nullptr) {
        validate_tensor_meta(*out, "out");
        if (out->device != x.device) {
            throw std::invalid_argument("rmsnorm: out must reside on the same device as x");
        }
        if (*out->shape != *x.shape) {
            throw std::invalid_argument(
                "rmsnorm: out shape " + out->shape->to_string() + " must match x shape " + x.shape->to_string());
        }
        if (ranges_overlap(*out, weight)) {
            throw std::invalid_argument("rmsnorm: out must not alias weight");
        }
        if (ranges_overlap(*out, x) && (!is_exact_same_range(*out, x) || out->dtype != x.dtype)) {
            throw std::invalid_argument("rmsnorm: out may alias x only at identical byte range and identical dtype");
        }
    }

    return RmsNormDims{
        .rows = rows,
        .width = width,
    };
}

RmsNormLaunchConfig compute_rmsnorm_launch_config(std::size_t rows, std::size_t width, bool aligned_16b) {
    if (rows == 0u || width == 0u) {
        return RmsNormLaunchConfig{0u, 0u, RmsNormKernelKind::None, false};
    }
    const std::uint32_t grid_x =
        (rows > static_cast<std::size_t>(kMaxRmsNormGridX)) ? kMaxRmsNormGridX : static_cast<std::uint32_t>(rows);
    const bool use_nt_x = (rows == 1u);

    if (aligned_16b) {
        switch (width) {
            case 128u: return RmsNormLaunchConfig{grid_x, 32u, RmsNormKernelKind::Fast128, use_nt_x};
            case 512u: return RmsNormLaunchConfig{grid_x, 64u, RmsNormKernelKind::Fast512, use_nt_x};
            case 1280u: return RmsNormLaunchConfig{grid_x, 160u, RmsNormKernelKind::Fast1280, use_nt_x};
            case 5120u: return RmsNormLaunchConfig{grid_x, 320u, RmsNormKernelKind::Fast5120, use_nt_x};
            default: break;
        }
    }
    return RmsNormLaunchConfig{grid_x, kRmsNormGeneralBlockSize, RmsNormKernelKind::General, use_nt_x};
}

}  // namespace detail

Tensor rmsnorm(const Tensor& x, const Tensor& weight, float eps, Stream* stream) {
    return rmsnorm(x, weight, x.dtype(), eps, stream);
}

Tensor rmsnorm(const Tensor& x, const Tensor& weight, DataType out_dtype, float eps, Stream* stream) {
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    (void)detail::validate_rmsnorm_inputs(
        detail::make_tensor_meta(x), detail::make_tensor_meta(weight), nullptr, out_dtype, eps, stream_device);
    Tensor out = create_device_tensor(x.shape(), out_dtype, x.device());
    rmsnorm(x, weight, out, eps, stream);
    return out;
}

void rmsnorm(const Tensor& x, const Tensor& weight, Tensor& out, float eps, Stream* stream) {
    const detail::RmsNormTensorMeta x_meta = detail::make_tensor_meta(x);
    const detail::RmsNormTensorMeta w_meta = detail::make_tensor_meta(weight);
    const detail::RmsNormTensorMeta o_meta = detail::make_tensor_meta(out);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;

    const detail::RmsNormDims dims =
        detail::validate_rmsnorm_inputs(x_meta, w_meta, &o_meta, o_meta.dtype, eps, stream_device);
    if (dims.rows == 0u) {
        return;
    }

    const bool aligned_16b =
        detail::is_16b_aligned(x.data()) && detail::is_16b_aligned(weight.data()) && detail::is_16b_aligned(out.data());
    const detail::RmsNormLaunchConfig config =
        detail::compute_rmsnorm_launch_config(dims.rows, dims.width, aligned_16b);

    Stream& target_stream = (stream != nullptr) ? *stream : x.device().compute_stream();
    amiom::detail::ScopedDevice guard(x.device().ordinal());
    detail::launch_rmsnorm_kernel(
        x.data(),
        x.dtype(),
        weight.data(),
        weight.dtype(),
        out.data(),
        out.dtype(),
        dims.rows,
        dims.width,
        eps,
        config,
        target_stream.raw());
}

}  // namespace amiom::ops
