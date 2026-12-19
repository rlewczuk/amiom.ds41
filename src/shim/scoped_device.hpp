// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include "amiom/error.hpp"

namespace amiom::detail {

// RAII guard that sets the thread's active HIP device to `ordinal` and restores
// the previous active device on destruction. Avoids hipSetDevice calls when the
// thread is already on the requested device.
class ScopedDevice {
public:
    explicit ScopedDevice(int ordinal) {
        const hipError_t get_err = hipGetDevice(&prev_ordinal_);
        if (get_err == hipSuccess && prev_ordinal_ == ordinal) {
            return;
        }
        has_prev_ = (get_err == hipSuccess);
        AMIOM_HIP_CHECK(hipSetDevice(ordinal));
        switched_ = true;
    }

    ~ScopedDevice() noexcept {
        if (switched_ && has_prev_) {
            (void)hipSetDevice(prev_ordinal_);
        }
    }

    ScopedDevice(const ScopedDevice&) = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;
    ScopedDevice(ScopedDevice&&) = delete;
    ScopedDevice& operator=(ScopedDevice&&) = delete;

private:
    int prev_ordinal_ = 0;
    bool has_prev_ = false;
    bool switched_ = false;
};

// Non-throwing variant for destructors and noexcept release paths.
class ScopedDeviceNoThrow {
public:
    explicit ScopedDeviceNoThrow(int ordinal) noexcept {
        const hipError_t get_err = hipGetDevice(&prev_ordinal_);
        if (get_err == hipSuccess && prev_ordinal_ == ordinal) {
            return;
        }
        has_prev_ = (get_err == hipSuccess);
        if (hipSetDevice(ordinal) == hipSuccess) {
            switched_ = true;
        }
    }

    ~ScopedDeviceNoThrow() noexcept {
        if (switched_ && has_prev_) {
            (void)hipSetDevice(prev_ordinal_);
        }
    }

    ScopedDeviceNoThrow(const ScopedDeviceNoThrow&) = delete;
    ScopedDeviceNoThrow& operator=(const ScopedDeviceNoThrow&) = delete;
    ScopedDeviceNoThrow(ScopedDeviceNoThrow&&) = delete;
    ScopedDeviceNoThrow& operator=(ScopedDeviceNoThrow&&) = delete;

private:
    int prev_ordinal_ = 0;
    bool has_prev_ = false;
    bool switched_ = false;
};

}  // namespace amiom::detail
