// SPDX-License-Identifier: Apache-2.0

#include "amiom/device.hpp"

#include <stdexcept>
#include <string>

#include "amiom/error.hpp"
#include "amiom/stream.hpp"
#include "shim/scoped_device.hpp"

namespace amiom {

int Device::device_count() {
    int count = 0;
    const hipError_t err = hipGetDeviceCount(&count);
    if (err == hipErrorNoDevice) {
        return 0;
    }
    AMIOM_HIP_CHECK(err);
    return count;
}

Device::Device(int ordinal) : ordinal_(ordinal) {
    const int count = device_count();
    if (ordinal < 0 || ordinal >= count) {
        throw std::invalid_argument(
            "Invalid HIP device ordinal " + std::to_string(ordinal) + " (device count: " + std::to_string(count) + ")");
    }

    detail::ScopedDevice guard(ordinal_);

    hipDeviceProp_t prop{};
    AMIOM_HIP_CHECK(hipGetDeviceProperties(&prop, ordinal_));
    name_ = prop.name;
    arch_ = prop.gcnArchName;
    total_bytes_ = prop.totalGlobalMem;

    int large_bar = 0;
    AMIOM_HIP_CHECK(hipDeviceGetAttribute(&large_bar, hipDeviceAttributeIsLargeBar, ordinal_));
    is_large_bar_ = (large_bar != 0);

    compute_stream_ = std::make_unique<Stream>(*this);
    transfer_stream_ = std::make_unique<Stream>(*this);
}

Device::~Device() noexcept {
    detail::ScopedDeviceNoThrow guard(ordinal_);
    if (hipblaslt_handle_ != nullptr) {
        (void)hipblasLtDestroy(hipblaslt_handle_);
        hipblaslt_handle_ = nullptr;
    }
    if (rocblas_handle_ != nullptr) {
        (void)rocblas_destroy_handle(rocblas_handle_);
        rocblas_handle_ = nullptr;
    }
    compute_stream_.reset();
    transfer_stream_.reset();
}

std::size_t Device::free_bytes() const {
    detail::ScopedDevice guard(ordinal_);
    std::size_t free_mem = 0;
    std::size_t total_mem = 0;
    AMIOM_HIP_CHECK(hipMemGetInfo(&free_mem, &total_mem));
    return free_mem;
}

void Device::synchronize() const {
    detail::ScopedDevice guard(ordinal_);
    AMIOM_HIP_CHECK(hipDeviceSynchronize());
}

hipblasLtHandle_t Device::hipblaslt_handle() {
    std::call_once(hipblaslt_once_, [this]() {
        detail::ScopedDevice guard(ordinal_);
        hipblasLtHandle_t handle = nullptr;
        const hipblasStatus_t st = hipblasLtCreate(&handle);
        if (st != HIPBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("hipblasLtCreate failed with status " + std::to_string(static_cast<int>(st)));
        }
        hipblaslt_handle_ = handle;
        hipblaslt_ready_.store(true, std::memory_order_release);
    });
    return hipblaslt_handle_;
}

::rocblas_handle Device::rocblas_handle() {
    std::call_once(rocblas_once_, [this]() {
        detail::ScopedDevice guard(ordinal_);
        ::rocblas_handle handle = nullptr;
        const rocblas_status st = rocblas_create_handle(&handle);
        if (st != rocblas_status_success) {
            throw std::runtime_error(
                "rocblas_create_handle failed with status " + std::to_string(static_cast<int>(st)));
        }
        rocblas_handle_ = handle;
    });
    return rocblas_handle_;
}

bool Device::enable_peer_access(const Device& peer) {
    if (peer.ordinal() == ordinal_) {
        return true;
    }

    std::lock_guard<std::mutex> lock(peer_mutex_);
    if (const auto it = peer_access_cache_.find(peer.ordinal()); it != peer_access_cache_.end()) {
        return it->second;
    }

    detail::ScopedDevice guard(ordinal_);
    int can_access = 0;
    AMIOM_HIP_CHECK(hipDeviceCanAccessPeer(&can_access, ordinal_, peer.ordinal()));
    if (can_access == 0) {
        peer_access_cache_.emplace(peer.ordinal(), false);
        return false;
    }

    const hipError_t err = hipDeviceEnablePeerAccess(peer.ordinal(), 0);
    if (err == hipErrorPeerAccessAlreadyEnabled) {
        // Peer access survives Device wrappers. Consume this handled status so the
        // next kernel launch check cannot misattribute it to the new operation.
        (void)hipGetLastError();
    } else if (err != hipSuccess) {
        AMIOM_HIP_CHECK(err);
    }

    peer_access_cache_.emplace(peer.ordinal(), true);
    return true;
}

}  // namespace amiom
