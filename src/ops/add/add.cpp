// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/add.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "ops/add/add_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace detail {

namespace {

[[nodiscard]] bool is_supported_add_dtype(DataType dt) noexcept {
    return dt == DataType::F32 || dt == DataType::BF16 || dt == DataType::F16;
}

void validate_single_tensor_meta(const AddTensorMeta& meta, const char* name) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(std::string("amiom::ops::add: ") + name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string("amiom::ops::add: ") + name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
}

}  // namespace

AddLaunchConfig compute_add_launch_config(std::size_t numel, std::uint32_t block_size) {
    if (block_size == 0u) {
        throw std::invalid_argument("amiom::ops::add: block_size must be non-zero");
    }
    if (numel == 0u) {
        return AddLaunchConfig{0u, 0u};
    }
    const std::size_t blocks = (numel - 1u) / static_cast<std::size_t>(block_size) + 1u;
    const std::uint32_t grid_x =
        (blocks > static_cast<std::size_t>(kMaxAddGridX)) ? kMaxAddGridX : static_cast<std::uint32_t>(blocks);
    return AddLaunchConfig{grid_x, block_size};
}

void validate_add_inputs(
    const AddTensorMeta& a, const AddTensorMeta& b, const AddTensorMeta* out, const void* stream_device) {
    validate_single_tensor_meta(a, "a");
    validate_single_tensor_meta(b, "b");
    if (out != nullptr) {
        validate_single_tensor_meta(*out, "out");
    }

    if (!is_supported_add_dtype(a.dtype)) {
        throw std::invalid_argument(
            "amiom::ops::add: unsupported dtype " + std::string(dtype_name(a.dtype)) + " (expected F32, BF16, or F16)");
    }
    if (a.dtype != b.dtype) {
        throw std::invalid_argument(
            "amiom::ops::add: dtype mismatch between a (" + std::string(dtype_name(a.dtype)) + ") and b (" +
            std::string(dtype_name(b.dtype)) + ")");
    }
    if (*a.shape != *b.shape) {
        throw std::invalid_argument(
            "amiom::ops::add: shape mismatch between a " + a.shape->to_string() + " and b " + b.shape->to_string());
    }
    if (a.device != b.device) {
        throw std::invalid_argument("amiom::ops::add: a and b must reside on the same device");
    }

    if (out != nullptr) {
        if (out->dtype != a.dtype) {
            throw std::invalid_argument(
                "amiom::ops::add: dtype mismatch between inputs (" + std::string(dtype_name(a.dtype)) + ") and out (" +
                std::string(dtype_name(out->dtype)) + ")");
        }
        if (*out->shape != *a.shape) {
            throw std::invalid_argument(
                "amiom::ops::add: shape mismatch between inputs " + a.shape->to_string() + " and out " +
                out->shape->to_string());
        }
        if (out->device != a.device) {
            throw std::invalid_argument("amiom::ops::add: out must reside on the same device as inputs");
        }
    }

    if (stream_device != nullptr && stream_device != a.device) {
        throw std::invalid_argument("amiom::ops::add: stream must belong to the same device as inputs");
    }
}

}  // namespace detail

namespace {

[[nodiscard]] detail::AddTensorMeta extract_meta(const Tensor& tensor) noexcept {
    const bool has_buf = static_cast<bool>(tensor.buffer());
    return detail::AddTensorMeta{
        .has_buffer = has_buf,
        .shape = &tensor.shape(),
        .dtype = tensor.dtype(),
        .layout = tensor.layout(),
        .device = has_buf ? static_cast<const void*>(&tensor.device()) : nullptr,
    };
}

}  // namespace

Tensor add(const Tensor& a, const Tensor& b, Stream* stream) {
    const detail::AddTensorMeta a_meta = extract_meta(a);
    const detail::AddTensorMeta b_meta = extract_meta(b);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    detail::validate_add_inputs(a_meta, b_meta, nullptr, stream_device);

    Tensor out = create_device_tensor(a.shape(), a.dtype(), a.device(), a.layout());
    const std::size_t numel = a.numel();
    if (numel == 0u) {
        return out;
    }

    const detail::AddLaunchConfig config = detail::compute_add_launch_config(numel);
    Stream& target_stream = (stream != nullptr) ? *stream : a.device().compute_stream();
    amiom::detail::ScopedDevice guard(a.device().ordinal());
    detail::launch_add_kernel(a.data(), b.data(), out.data(), numel, a.dtype(), config, target_stream.raw());
    return out;
}

void add(const Tensor& a, const Tensor& b, Tensor& out, Stream* stream) {
    const detail::AddTensorMeta a_meta = extract_meta(a);
    const detail::AddTensorMeta b_meta = extract_meta(b);
    const detail::AddTensorMeta out_meta = extract_meta(out);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    detail::validate_add_inputs(a_meta, b_meta, &out_meta, stream_device);

    const std::size_t numel = a.numel();
    if (numel == 0u) {
        return;
    }

    const detail::AddLaunchConfig config = detail::compute_add_launch_config(numel);
    Stream& target_stream = (stream != nullptr) ? *stream : a.device().compute_stream();
    amiom::detail::ScopedDevice guard(a.device().ordinal());
    detail::launch_add_kernel(a.data(), b.data(), out.data(), numel, a.dtype(), config, target_stream.raw());
}

}  // namespace amiom::ops
