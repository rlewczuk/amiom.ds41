// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <rocblas/rocblas.h>

#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

namespace amiom {

class DeviceBuffer;
class Stream;

class Device {
public:
    [[nodiscard]] static int device_count();

    explicit Device(int ordinal = 0);
    ~Device() noexcept;

    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&&) = delete;
    Device& operator=(Device&&) = delete;

    [[nodiscard]] int ordinal() const noexcept { return ordinal_; }
    [[nodiscard]] std::string_view name() const noexcept { return name_; }
    [[nodiscard]] std::string_view arch() const noexcept { return arch_; }
    [[nodiscard]] std::size_t total_bytes() const noexcept { return total_bytes_; }
    [[nodiscard]] std::size_t free_bytes() const;
    [[nodiscard]] std::size_t allocated_bytes() const noexcept {
        return allocated_bytes_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool is_large_bar() const noexcept { return is_large_bar_; }

    [[nodiscard]] Stream& compute_stream() noexcept { return *compute_stream_; }
    [[nodiscard]] const Stream& compute_stream() const noexcept { return *compute_stream_; }
    [[nodiscard]] Stream& transfer_stream() noexcept { return *transfer_stream_; }
    [[nodiscard]] const Stream& transfer_stream() const noexcept { return *transfer_stream_; }

    void synchronize() const;

    [[nodiscard]] hipblasLtHandle_t hipblaslt_handle();
    [[nodiscard]] bool has_hipblaslt_handle() const noexcept {
        return hipblaslt_ready_.load(std::memory_order_acquire);
    }
    [[nodiscard]] ::rocblas_handle rocblas_handle();

    [[nodiscard]] bool enable_peer_access(const Device& peer);

private:
    friend class DeviceBuffer;

    void track_allocation(std::size_t bytes) noexcept { allocated_bytes_.fetch_add(bytes, std::memory_order_relaxed); }
    void track_deallocation(std::size_t bytes) noexcept {
        allocated_bytes_.fetch_sub(bytes, std::memory_order_relaxed);
    }

    int ordinal_ = 0;
    std::string name_;
    std::string arch_;
    std::size_t total_bytes_ = 0;
    bool is_large_bar_ = false;
    std::atomic<std::size_t> allocated_bytes_{0};

    std::unique_ptr<Stream> compute_stream_;
    std::unique_ptr<Stream> transfer_stream_;

    std::once_flag hipblaslt_once_;
    std::atomic<bool> hipblaslt_ready_{false};
    hipblasLtHandle_t hipblaslt_handle_ = nullptr;

    std::once_flag rocblas_once_;
    ::rocblas_handle rocblas_handle_ = nullptr;

    std::mutex peer_mutex_;
    std::unordered_map<int, bool> peer_access_cache_;
};

}  // namespace amiom
