// SPDX-License-Identifier: Apache-2.0

#include "amiom/tensor.hpp"

#include <hip/hip_runtime.h>

#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "amiom/error.hpp"
#include "shim/scoped_device.hpp"

namespace amiom {

namespace detail {

std::size_t validate_view_range(
    std::size_t base_offset,
    std::size_t rel_offset,
    std::size_t view_bytes,
    std::size_t alignment,
    std::size_t buffer_bytes) {
    if (rel_offset > std::numeric_limits<std::size_t>::max() - base_offset) {
        throw std::invalid_argument("Tensor::view byte offset overflow");
    }
    const std::size_t abs_offset = base_offset + rel_offset;

    if (alignment == 0 || (abs_offset % alignment) != 0) {
        throw std::invalid_argument(
            "Tensor::view byte offset " + std::to_string(abs_offset) + " is not aligned to " +
            std::to_string(alignment) + " bytes");
    }
    if (abs_offset > buffer_bytes || view_bytes > buffer_bytes - abs_offset) {
        throw std::invalid_argument(
            "Tensor::view range [" + std::to_string(abs_offset) + ", " + std::to_string(abs_offset) + "+" +
            std::to_string(view_bytes) + ") exceeds buffer size " + std::to_string(buffer_bytes));
    }
    return abs_offset;
}

void validate_transfer_range(std::size_t transfer_bytes, std::size_t dst_offset, std::size_t tensor_bytes) {
    if (dst_offset > tensor_bytes || transfer_bytes > tensor_bytes - dst_offset) {
        throw std::invalid_argument(
            "Transfer range [" + std::to_string(dst_offset) + ", +" + std::to_string(transfer_bytes) +
            ") exceeds tensor size " + std::to_string(tensor_bytes));
    }
}

}  // namespace detail

Tensor::Tensor(
    std::shared_ptr<DeviceBuffer> buffer, std::size_t byte_offset, Shape shape, DataType dtype, StorageLayout layout) {
    if (!buffer) {
        throw std::invalid_argument("Tensor requires a non-null DeviceBuffer");
    }
    const std::size_t bytes = amiom::byte_size(dtype, shape);
    const std::size_t elems = shape.numel();
    const std::size_t align = dtype_info(dtype).alignment;
    (void)detail::validate_view_range(0, byte_offset, bytes, align, buffer->size_bytes());

    device_ = &buffer->device();
    buffer_ = std::move(buffer);
    byte_offset_ = byte_offset;
    byte_size_ = bytes;
    numel_ = elems;
    shape_ = std::move(shape);
    dtype_ = dtype;
    layout_ = layout;
}

Tensor Tensor::view(std::size_t byte_offset, Shape shape, DataType dtype, StorageLayout layout) const {
    if (!buffer_) {
        throw std::invalid_argument("Cannot create view of an empty amiom::Tensor");
    }
    const std::size_t view_bytes = amiom::byte_size(dtype, shape);
    const std::size_t align = dtype_info(dtype).alignment;
    const std::size_t abs_offset =
        detail::validate_view_range(byte_offset_, byte_offset, view_bytes, align, buffer_->size_bytes());
    return Tensor(buffer_, abs_offset, std::move(shape), dtype, layout);
}

Tensor create_device_tensor(Shape shape, DataType dtype, Device& device, StorageLayout layout) {
    const std::size_t bytes = amiom::byte_size(dtype, shape);
    auto buffer = DeviceBuffer::allocate(device, bytes);
    return Tensor(std::move(buffer), 0, std::move(shape), dtype, layout);
}

Tensor zeros(Shape shape, DataType dtype, Device& device, Stream* stream, StorageLayout layout) {
    Stream& target_stream = (stream != nullptr) ? *stream : device.compute_stream();
    if (&target_stream.device() != &device) {
        throw std::invalid_argument("zeros stream must belong to the target Device");
    }
    Tensor tensor = create_device_tensor(std::move(shape), dtype, device, layout);
    if (tensor.byte_size() > 0) {
        detail::ScopedDevice guard(device.ordinal());
        AMIOM_HIP_CHECK(hipMemsetAsync(tensor.data(), 0, tensor.byte_size(), target_stream.raw()));
    }
    return tensor;
}

void copy_to_device(Stream& stream, std::span<const std::byte> src, Tensor& dst, std::size_t dst_byte_offset) {
    if (!dst.buffer()) {
        throw std::invalid_argument("copy_to_device destination Tensor is empty");
    }
    if (&stream.device() != &dst.device()) {
        throw std::invalid_argument("copy_to_device stream and destination Tensor must belong to the same Device");
    }
    detail::validate_transfer_range(src.size(), dst_byte_offset, dst.byte_size());
    if (src.empty()) {
        return;
    }
    detail::ScopedDevice guard(dst.device().ordinal());
    AMIOM_HIP_CHECK(
        hipMemcpyAsync(dst.data() + dst_byte_offset, src.data(), src.size(), hipMemcpyHostToDevice, stream.raw()));
}

void copy_to_host(Stream& stream, const Tensor& src, std::span<std::byte> dst, bool blocking) {
    if (!src.buffer()) {
        throw std::invalid_argument("copy_to_host source Tensor is empty");
    }
    if (&stream.device() != &src.device()) {
        throw std::invalid_argument("copy_to_host stream and source Tensor must belong to the same Device");
    }
    if (dst.size() != src.byte_size()) {
        throw std::invalid_argument(
            "copy_to_host destination span size (" + std::to_string(dst.size()) +
            ") does not match source Tensor byte_size (" + std::to_string(src.byte_size()) + ")");
    }
    copy_to_host(stream, src, 0, dst, blocking);
}

void copy_to_host(
    Stream& stream, const Tensor& src, std::size_t src_byte_offset, std::span<std::byte> dst, bool blocking) {
    if (!src.buffer()) {
        throw std::invalid_argument("copy_to_host source Tensor is empty");
    }
    if (&stream.device() != &src.device()) {
        throw std::invalid_argument("copy_to_host stream and source Tensor must belong to the same Device");
    }
    detail::validate_transfer_range(dst.size(), src_byte_offset, src.byte_size());
    if (!dst.empty()) {
        detail::ScopedDevice guard(src.device().ordinal());
        AMIOM_HIP_CHECK(
            hipMemcpyAsync(dst.data(), src.data() + src_byte_offset, dst.size(), hipMemcpyDeviceToHost, stream.raw()));
    }
    if (blocking) {
        stream.synchronize();
    }
}

void copy_peer(const Tensor& src, Tensor& dst, Stream& stream) {
    if (!src.buffer() || !dst.buffer()) {
        throw std::invalid_argument("copy_peer requires non-empty source and destination Tensors");
    }
    if (src.byte_size() != dst.byte_size()) {
        throw std::invalid_argument(
            "copy_peer byte size mismatch: src has " + std::to_string(src.byte_size()) + " bytes, dst has " +
            std::to_string(dst.byte_size()) + " bytes");
    }
    if (&stream.device() != &src.device() && &stream.device() != &dst.device()) {
        throw std::invalid_argument("copy_peer stream must belong to either the source or destination Device");
    }
    if (src.byte_size() == 0) {
        return;
    }

    if (&src.device() == &dst.device()) {
        detail::ScopedDevice guard(stream.device().ordinal());
        AMIOM_HIP_CHECK(hipMemcpyAsync(dst.data(), src.data(), src.byte_size(), hipMemcpyDeviceToDevice, stream.raw()));
        return;
    }

    const bool dst_to_src = dst.device().enable_peer_access(src.device());
    const bool src_to_dst = src.device().enable_peer_access(dst.device());
    if (dst_to_src || src_to_dst) {
        detail::ScopedDevice guard(stream.device().ordinal());
        AMIOM_HIP_CHECK(hipMemcpyPeerAsync(
            dst.data(), dst.device().ordinal(), src.data(), src.device().ordinal(), src.byte_size(), stream.raw()));
        return;
    }

    // Host-staged fallback when P2P is unavailable.
    stream.synchronize();
    std::vector<std::byte> staging(src.byte_size());
    Stream& src_stream = (&stream.device() == &src.device()) ? stream : src.device().transfer_stream();
    copy_to_host(src_stream, src, staging, true);
    Stream& dst_stream = (&stream.device() == &dst.device()) ? stream : dst.device().transfer_stream();
    copy_to_device(dst_stream, staging, dst, 0);
    dst_stream.synchronize();
}

}  // namespace amiom
