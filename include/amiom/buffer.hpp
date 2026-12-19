// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <memory>

namespace amiom {

class Device;

class DeviceBuffer {
    struct PrivateTag {};

public:
    [[nodiscard]] static std::shared_ptr<DeviceBuffer> allocate(Device& device, std::size_t bytes);

    DeviceBuffer(PrivateTag, Device& device, std::byte* data, std::size_t bytes) noexcept;
    ~DeviceBuffer() noexcept;

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&&) = delete;
    DeviceBuffer& operator=(DeviceBuffer&&) = delete;

    [[nodiscard]] std::byte* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size_bytes() const noexcept { return size_bytes_; }
    [[nodiscard]] Device& device() const noexcept { return *device_; }

private:
    Device* device_ = nullptr;
    std::byte* data_ = nullptr;
    std::size_t size_bytes_ = 0;
};

}  // namespace amiom
