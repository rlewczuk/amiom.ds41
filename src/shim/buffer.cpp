// SPDX-License-Identifier: Apache-2.0

#include "amiom/buffer.hpp"

#include <hip/hip_runtime.h>

#include "amiom/device.hpp"
#include "amiom/error.hpp"
#include "shim/scoped_device.hpp"

namespace amiom {

std::shared_ptr<DeviceBuffer> DeviceBuffer::allocate(Device& device, std::size_t bytes) {
    if (bytes == 0) {
        return std::make_shared<DeviceBuffer>(PrivateTag{}, device, nullptr, 0);
    }

    detail::ScopedDevice guard(device.ordinal());
    void* ptr = nullptr;
    AMIOM_HIP_CHECK(hipMalloc(&ptr, bytes));
    try {
        return std::make_shared<DeviceBuffer>(PrivateTag{}, device, static_cast<std::byte*>(ptr), bytes);
    } catch (...) {
        (void)hipFree(ptr);
        throw;
    }
}

DeviceBuffer::DeviceBuffer(PrivateTag, Device& device, std::byte* data, std::size_t bytes) noexcept :
    device_(&device), data_(data), size_bytes_(bytes) {
    if (data_ != nullptr) {
        device_->track_allocation(size_bytes_);
    }
}

DeviceBuffer::~DeviceBuffer() noexcept {
    if (data_ != nullptr && device_ != nullptr) {
        detail::ScopedDeviceNoThrow guard(device_->ordinal());
        (void)hipFree(data_);
        device_->track_deallocation(size_bytes_);
        data_ = nullptr;
    }
}

}  // namespace amiom
