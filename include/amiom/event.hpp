// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

namespace amiom {

class Device;
class Stream;

class Event {
public:
    explicit Event(Device& device, bool enable_timing = true);
    ~Event() noexcept;

    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    Event(Event&& other) noexcept;
    Event& operator=(Event&& other) noexcept;

    [[nodiscard]] hipEvent_t raw() const noexcept { return event_; }
    [[nodiscard]] Device& device() const noexcept { return *device_; }

    void record(Stream& stream) const;
    void wait(Stream& stream) const;
    void synchronize() const;
    [[nodiscard]] bool query() const;

    [[nodiscard]] static float elapsed_ms(const Event& start, const Event& end);

private:
    void destroy() noexcept;

    Device* device_ = nullptr;
    hipEvent_t event_ = nullptr;
};

}  // namespace amiom
