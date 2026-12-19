// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

namespace amiom {

class Device;
class Event;

class Stream {
public:
    explicit Stream(Device& device);
    ~Stream() noexcept;

    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    Stream(Stream&& other) noexcept;
    Stream& operator=(Stream&& other) noexcept;

    [[nodiscard]] hipStream_t raw() const noexcept { return stream_; }
    [[nodiscard]] Device& device() const noexcept { return *device_; }

    void synchronize() const;
    void wait_event(const Event& event) const;

private:
    void destroy() noexcept;

    Device* device_ = nullptr;
    hipStream_t stream_ = nullptr;
};

}  // namespace amiom
