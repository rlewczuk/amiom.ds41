// SPDX-License-Identifier: Apache-2.0

#include "amiom/event.hpp"

#include <stdexcept>

#include "amiom/device.hpp"
#include "amiom/error.hpp"
#include "amiom/stream.hpp"
#include "shim/scoped_device.hpp"

namespace amiom {

Event::Event(Device& device, bool enable_timing) : device_(&device) {
    detail::ScopedDevice guard(device_->ordinal());
    const unsigned int flags = enable_timing ? hipEventDefault : hipEventDisableTiming;
    AMIOM_HIP_CHECK(hipEventCreateWithFlags(&event_, flags));
}

Event::~Event() noexcept { destroy(); }

Event::Event(Event&& other) noexcept : device_(other.device_), event_(other.event_) {
    other.device_ = nullptr;
    other.event_ = nullptr;
}

Event& Event::operator=(Event&& other) noexcept {
    if (this != &other) {
        destroy();
        device_ = other.device_;
        event_ = other.event_;
        other.device_ = nullptr;
        other.event_ = nullptr;
    }
    return *this;
}

void Event::record(Stream& stream) const {
    if (device_ == nullptr || event_ == nullptr) {
        throw std::logic_error("Cannot record a moved-from amiom::Event");
    }
    if (stream.raw() == nullptr) {
        throw std::logic_error("Cannot record an Event on a moved-from amiom::Stream");
    }
    if (&stream.device() != device_) {
        throw std::invalid_argument("Event::record requires stream and event to belong to the same Device");
    }
    detail::ScopedDevice guard(device_->ordinal());
    AMIOM_HIP_CHECK(hipEventRecord(event_, stream.raw()));
}

void Event::wait(Stream& stream) const { stream.wait_event(*this); }

void Event::synchronize() const {
    if (device_ == nullptr || event_ == nullptr) {
        throw std::logic_error("Cannot synchronize a moved-from amiom::Event");
    }
    detail::ScopedDevice guard(device_->ordinal());
    AMIOM_HIP_CHECK(hipEventSynchronize(event_));
}

bool Event::query() const {
    if (device_ == nullptr || event_ == nullptr) {
        throw std::logic_error("Cannot query a moved-from amiom::Event");
    }
    detail::ScopedDevice guard(device_->ordinal());
    const hipError_t err = hipEventQuery(event_);
    if (err == hipSuccess) {
        return true;
    }
    if (err == hipErrorNotReady) {
        return false;
    }
    AMIOM_HIP_CHECK(err);
    return false;
}

float Event::elapsed_ms(const Event& start, const Event& end) {
    if (start.device_ == nullptr || start.event_ == nullptr || end.device_ == nullptr || end.event_ == nullptr) {
        throw std::logic_error("Cannot compute elapsed_ms on a moved-from amiom::Event");
    }
    if (start.device_ != end.device_) {
        throw std::invalid_argument("Event::elapsed_ms requires both events to belong to the same Device");
    }
    detail::ScopedDevice guard(start.device_->ordinal());
    float ms = 0.0f;
    AMIOM_HIP_CHECK(hipEventElapsedTime(&ms, start.event_, end.event_));
    return ms;
}

void Event::destroy() noexcept {
    if (event_ != nullptr && device_ != nullptr) {
        detail::ScopedDeviceNoThrow guard(device_->ordinal());
        (void)hipEventDestroy(event_);
        event_ = nullptr;
    }
}

}  // namespace amiom
