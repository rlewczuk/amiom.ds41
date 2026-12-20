// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "amiom/buffer.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"

namespace amiom {

namespace detail {

[[nodiscard]] std::size_t validate_view_range(
    std::size_t base_offset,
    std::size_t rel_offset,
    std::size_t view_bytes,
    std::size_t alignment,
    std::size_t buffer_bytes);

void validate_transfer_range(std::size_t transfer_bytes, std::size_t dst_offset, std::size_t tensor_bytes);

}  // namespace detail

class Tensor {
public:
    Tensor() = default;
    Tensor(
        std::shared_ptr<DeviceBuffer> buffer,
        std::size_t byte_offset,
        Shape shape,
        DataType dtype,
        StorageLayout layout = StorageLayout::RowMajor);

    [[nodiscard]] const Shape& shape() const noexcept { return shape_; }
    [[nodiscard]] DataType dtype() const noexcept { return dtype_; }
    [[nodiscard]] StorageLayout layout() const noexcept { return layout_; }
    [[nodiscard]] Device& device() const noexcept { return *device_; }
    [[nodiscard]] const std::shared_ptr<DeviceBuffer>& buffer() const noexcept { return buffer_; }
    [[nodiscard]] std::size_t byte_offset() const noexcept { return byte_offset_; }
    [[nodiscard]] std::size_t byte_size() const noexcept { return byte_size_; }
    [[nodiscard]] std::size_t numel() const noexcept { return numel_; }

    [[nodiscard]] std::byte* data() const noexcept {
        if (!buffer_ || buffer_->data() == nullptr) {
            return nullptr;
        }
        return buffer_->data() + byte_offset_;
    }

    template <typename T>
    [[nodiscard]] T* data_as() const noexcept {
        return reinterpret_cast<T*>(data());
    }

    [[nodiscard]] Tensor view(
        std::size_t byte_offset, Shape shape, DataType dtype, StorageLayout layout = StorageLayout::RowMajor) const;

    template <typename T>
    [[nodiscard]] static Tensor from_vector(
        std::span<const T> src,
        Shape shape,
        DataType dtype,
        Device& device,
        Stream* stream = nullptr,
        StorageLayout layout = StorageLayout::RowMajor);

    template <typename T>
    [[nodiscard]] std::vector<T> to_vector(Stream* stream = nullptr) const;

private:
    std::shared_ptr<DeviceBuffer> buffer_;
    std::size_t byte_offset_ = 0;
    std::size_t byte_size_ = 0;
    std::size_t numel_ = 0;
    Shape shape_;
    DataType dtype_ = DataType::F32;
    StorageLayout layout_ = StorageLayout::RowMajor;
    Device* device_ = nullptr;
};

[[nodiscard]] Tensor create_device_tensor(
    Shape shape, DataType dtype, Device& device, StorageLayout layout = StorageLayout::RowMajor);

[[nodiscard]] Tensor zeros(
    Shape shape,
    DataType dtype,
    Device& device,
    Stream* stream = nullptr,
    StorageLayout layout = StorageLayout::RowMajor);

void copy_to_device(Stream& stream, std::span<const std::byte> src, Tensor& dst, std::size_t dst_byte_offset = 0);

void copy_to_host(Stream& stream, const Tensor& src, std::span<std::byte> dst, bool blocking = true);

void copy_to_host(
    Stream& stream, const Tensor& src, std::size_t src_byte_offset, std::span<std::byte> dst, bool blocking = true);

void copy_peer(const Tensor& src, Tensor& dst, Stream& stream);

template <typename T>
Tensor Tensor::from_vector(
    std::span<const T> src, Shape shape, DataType dtype, Device& device, Stream* stream, StorageLayout layout) {
    static_assert(std::is_trivially_copyable_v<T>, "Tensor::from_vector requires a trivially copyable type");
    const std::size_t expected_bytes = amiom::byte_size(dtype, shape);
    if (src.size_bytes() != expected_bytes) {
        throw std::invalid_argument(
            "Tensor::from_vector byte size mismatch: host span has " + std::to_string(src.size_bytes()) +
            " bytes, tensor requires " + std::to_string(expected_bytes) + " bytes");
    }

    Tensor tensor = create_device_tensor(std::move(shape), dtype, device, layout);
    Stream& target_stream = (stream != nullptr) ? *stream : device.compute_stream();
    copy_to_device(target_stream, std::as_bytes(src), tensor, 0);
    target_stream.synchronize();
    return tensor;
}

template <typename T>
std::vector<T> Tensor::to_vector(Stream* stream) const {
    static_assert(std::is_trivially_copyable_v<T>, "Tensor::to_vector requires a trivially copyable type");
    if (device_ == nullptr) {
        throw std::invalid_argument("Cannot call to_vector on an empty amiom::Tensor");
    }
    if (byte_size_ % sizeof(T) != 0) {
        throw std::invalid_argument(
            "Tensor::to_vector byte size " + std::to_string(byte_size_) +
            " is not divisible by sizeof(T) = " + std::to_string(sizeof(T)));
    }

    std::vector<T> out(byte_size_ / sizeof(T));
    Stream& target_stream = (stream != nullptr) ? *stream : device_->compute_stream();
    copy_to_host(target_stream, *this, std::as_writable_bytes(std::span<T>{out}), true);
    return out;
}

}  // namespace amiom
