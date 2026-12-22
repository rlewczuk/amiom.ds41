// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <span>

#include "amiom/error.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::model {

template <typename T>
class PinnedBuffer {
public:
    PinnedBuffer() = default;
    PinnedBuffer(int device_ordinal, std::size_t count) : device_ordinal_(device_ordinal), count_(count) {
        if (count_ == 0u) {
            return;
        }
        amiom::detail::ScopedDevice guard(device_ordinal_);
        void* raw = nullptr;
        AMIOM_HIP_CHECK(hipHostMalloc(&raw, count_ * sizeof(T), hipHostMallocPortable));
        data_ = static_cast<T*>(raw);
    }

    ~PinnedBuffer() noexcept { reset(); }

    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    PinnedBuffer(PinnedBuffer&& other) noexcept :
        device_ordinal_(other.device_ordinal_), data_(other.data_), count_(other.count_) {
        other.data_ = nullptr;
        other.count_ = 0u;
    }

    PinnedBuffer& operator=(PinnedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            device_ordinal_ = other.device_ordinal_;
            data_ = other.data_;
            count_ = other.count_;
            other.data_ = nullptr;
            other.count_ = 0u;
        }
        return *this;
    }

    void reset() noexcept {
        if (data_ != nullptr) {
            amiom::detail::ScopedDeviceNoThrow guard(device_ordinal_);
            (void)hipHostFree(data_);
            data_ = nullptr;
            count_ = 0u;
        }
    }

    [[nodiscard]] T* data() noexcept { return data_; }
    [[nodiscard]] const T* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return count_; }
    [[nodiscard]] std::span<T> span(std::size_t n) noexcept { return {data_, n}; }
    [[nodiscard]] std::span<const T> span(std::size_t n) const noexcept { return {data_, n}; }
    [[nodiscard]] std::span<const std::byte> bytes(std::size_t n) const noexcept {
        return std::as_bytes(std::span<const T>{data_, n});
    }
    [[nodiscard]] std::span<std::byte> writable_bytes(std::size_t n) noexcept {
        return std::as_writable_bytes(std::span<T>{data_, n});
    }

private:
    int device_ordinal_ = 0;
    T* data_ = nullptr;
    std::size_t count_ = 0u;
};

}  // namespace amiom::model
