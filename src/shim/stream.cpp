// SPDX-License-Identifier: Apache-2.0

#include "amiom/stream.hpp"

#include <stdexcept>

#include "amiom/device.hpp"
#include "amiom/error.hpp"
#include "amiom/event.hpp"
#include "shim/scoped_device.hpp"

namespace amiom {

Stream::Stream(Device& device) : device_(&device) {
    detail::ScopedDevice guard(device_->ordinal());
    AMIOM_HIP_CHECK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
}

Stream::~Stream() noexcept { destroy(); }

Stream::Stream(Stream&& other) noexcept : device_(other.device_), stream_(other.stream_) {
    other.device_ = nullptr;
    other.stream_ = nullptr;
}

Stream& Stream::operator=(Stream&& other) noexcept {
    if (this != &other) {
        destroy();
        device_ = other.device_;
        stream_ = other.stream_;
        other.device_ = nullptr;
        other.stream_ = nullptr;
    }
    return *this;
}

void Stream::synchronize() const {
    if (device_ == nullptr || stream_ == nullptr) {
        throw std::logic_error("Cannot synchronize a moved-from amiom::Stream");
    }
    detail::ScopedDevice guard(device_->ordinal());
    AMIOM_HIP_CHECK(hipStreamSynchronize(stream_));
}

void Stream::wait_event(const Event& event) const {
    if (device_ == nullptr || stream_ == nullptr) {
        throw std::logic_error("Cannot wait_event on a moved-from amiom::Stream");
    }
    if (event.raw() == nullptr) {
        throw std::logic_error("Cannot wait on a moved-from amiom::Event");
    }
    detail::ScopedDevice guard(device_->ordinal());
    AMIOM_HIP_CHECK(hipStreamWaitEvent(stream_, event.raw(), 0));
}

void Stream::destroy() noexcept {
    if (stream_ != nullptr && device_ != nullptr) {
        detail::ScopedDeviceNoThrow guard(device_->ordinal());
        (void)hipStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

}  // namespace amiom
