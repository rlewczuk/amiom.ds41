// SPDX-License-Identifier: Apache-2.0

#include "amiom/hostcache/thp_pool.hpp"

#include <hip/hip_runtime.h>
#include <sys/mman.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "hostcache/thp_pool.hpp"

#ifndef MADV_COLD
#define MADV_COLD 20
#endif

#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif

namespace amiom::hostcache {

namespace detail {

bool is_transient_collapse_errno(int err) noexcept { return err == EAGAIN || err == EBUSY || err == ENOMEM; }

CollapseResult collapse_region(
    std::byte* base,
    std::size_t total_bytes,
    std::size_t chunk_bytes,
    const std::function<int(void*, std::size_t)>& collapse_fn,
    const std::function<void(std::chrono::milliseconds)>& sleep_fn,
    CollapseRetryPolicy policy) {
    CollapseResult res{};
    if (base == nullptr || total_bytes == 0 || chunk_bytes == 0) {
        return res;
    }
    const int max_retries = std::max(0, policy.max_transient_retries);
    const std::chrono::milliseconds initial_backoff = std::max(std::chrono::milliseconds{0}, policy.initial_backoff);
    const std::chrono::milliseconds max_backoff = std::max(initial_backoff, policy.max_backoff);

    for (std::size_t off = 0; off < total_bytes; off += chunk_bytes) {
        const std::size_t len = std::min(chunk_bytes, total_bytes - off);
        int transient_retries = 0;
        std::chrono::milliseconds backoff = initial_backoff;
        for (;;) {
            const int err = collapse_fn(base + off, len);
            if (err == 0) {
                ++res.chunks_ok;
                break;
            }
            if (err == EINTR) {
                continue;
            }
            if (is_transient_collapse_errno(err) && transient_retries < max_retries) {
                if (sleep_fn && backoff.count() > 0) {
                    sleep_fn(backoff);
                }
                ++transient_retries;
                backoff = (backoff <= max_backoff / 2) ? (backoff * 2) : max_backoff;
                continue;
            }
            ++res.chunks_failed;
            break;
        }
    }
    return res;
}

void validate_full_thp(std::size_t mapped_bytes, std::size_t anon_huge_bytes, std::uint32_t collapse_chunks_failed) {
    if (collapse_chunks_failed > 0 || anon_huge_bytes < mapped_bytes) {
        throw std::runtime_error(
            "thp_pool: require_full_thp failed before hipHostRegister: anon_huge_bytes=" +
            std::to_string(anon_huge_bytes) + " mapped_bytes=" + std::to_string(mapped_bytes) +
            " collapse_chunks_failed=" + std::to_string(collapse_chunks_failed));
    }
}

std::pair<std::size_t, std::size_t> align_inward_2m(std::size_t offset, std::size_t len) noexcept {
    if (len == 0) {
        return {0, 0};
    }
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    if (offset > kMax - (kHugePageSize - 1)) {
        return {0, 0};
    }
    const std::size_t end = (offset > kMax - len) ? kMax : (offset + len);
    const std::size_t aligned_start = (offset + kHugePageSize - 1) & ~(kHugePageSize - 1);
    const std::size_t aligned_end = end & ~(kHugePageSize - 1);
    if (aligned_end <= aligned_start) {
        return {0, 0};
    }
    return {aligned_start, aligned_end - aligned_start};
}

std::size_t parse_smaps_anon_huge(std::istream& smaps, std::uintptr_t range_start, std::uintptr_t range_end) {
    if (range_end <= range_start) {
        return 0;
    }
    const std::size_t range_bytes = static_cast<std::size_t>(range_end - range_start);
    std::size_t total_anon_huge = 0;
    std::size_t current_overlap = 0;

    std::string line;
    while (std::getline(smaps, line)) {
        const std::string_view sv(line);
        const std::size_t sp = sv.find(' ');
        const std::size_t dash = (sp == std::string_view::npos) ? std::string_view::npos : sv.find('-');
        const std::size_t colon = sv.find(':');

        // VMA header lines have the form "<hex>-<hex> <perms> ..." with '-' before ' ' and no ':' before '-'.
        if (dash != std::string_view::npos && dash < sp && (colon == std::string_view::npos || colon > dash)) {
            std::uintptr_t vma_start = 0;
            std::uintptr_t vma_end = 0;
            const auto r1 = std::from_chars(sv.data(), sv.data() + dash, vma_start, 16);
            const auto r2 = std::from_chars(sv.data() + dash + 1, sv.data() + sp, vma_end, 16);
            if (r1.ec == std::errc{} && r1.ptr == sv.data() + dash && r2.ec == std::errc{} &&
                r2.ptr == sv.data() + sp && vma_end > vma_start) {
                if (vma_end > range_start && vma_start < range_end) {
                    const std::uintptr_t ov_start = std::max(vma_start, range_start);
                    const std::uintptr_t ov_end = std::min(vma_end, range_end);
                    current_overlap = static_cast<std::size_t>(ov_end - ov_start);
                } else {
                    current_overlap = 0;
                }
                continue;
            }
        }

        if (current_overlap == 0) {
            continue;
        }
        constexpr std::string_view kPrefix = "AnonHugePages:";
        if (sv.size() > kPrefix.size() && sv.substr(0, kPrefix.size()) == kPrefix) {
            std::size_t pos = kPrefix.size();
            while (pos < sv.size() && (sv[pos] == ' ' || sv[pos] == '\t')) {
                ++pos;
            }
            std::size_t kb = 0;
            const auto r = std::from_chars(sv.data() + pos, sv.data() + sv.size(), kb, 10);
            if (r.ec == std::errc{}) {
                const std::size_t vma_huge =
                    (kb > std::numeric_limits<std::size_t>::max() / 1024ULL) ? current_overlap : kb * 1024ULL;
                total_anon_huge += std::min(vma_huge, current_overlap);
            }
        }
    }

    return std::min(total_anon_huge, range_bytes);
}

}  // namespace detail

namespace {

int madvise_retry(void* addr, std::size_t len, int advice) noexcept {
    int rc = 0;
    do {
        rc = madvise(addr, len, advice);
    } while (rc != 0 && errno == EINTR);
    return rc;
}

std::size_t read_self_smaps_anon_huge(const std::byte* ptr, std::size_t bytes) {
    if (ptr == nullptr || bytes == 0) {
        return 0;
    }
    std::ifstream in("/proc/self/smaps");
    if (!in) {
        return 0;
    }
    const auto start = reinterpret_cast<std::uintptr_t>(ptr);
    return detail::parse_smaps_anon_huge(in, start, start + bytes);
}

}  // namespace

ThpPinnedPool::ThpPinnedPool(const ThpPoolConfig& cfg) {
    if (cfg.bytes == 0) {
        return;
    }
    if (cfg.collapse_chunk_bytes == 0 || (cfg.collapse_chunk_bytes % detail::kHugePageSize) != 0) {
        throw std::invalid_argument("thp_pool: collapse_chunk_bytes must be a positive multiple of 2 MiB");
    }

    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    if (cfg.bytes > kMax - detail::kHugePageSize) {
        throw std::invalid_argument("thp_pool: requested bytes overflow 2 MiB rounding");
    }
    const std::size_t mapped_bytes =
        ((cfg.bytes + detail::kHugePageSize - 1) / detail::kHugePageSize) * detail::kHugePageSize;
    if (mapped_bytes > kMax - detail::kHugePageSize) {
        throw std::invalid_argument("thp_pool: requested bytes overflow alignment over-allocation");
    }

    // Over-allocate by 2 MiB and trim leading/trailing slack so [data_, data_ + bytes_) is 2 MiB-aligned.
    const std::size_t raw_bytes = mapped_bytes + detail::kHugePageSize;
    void* raw = mmap(nullptr, raw_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        const int err = errno;
        throw std::runtime_error("thp_pool: mmap of " + std::to_string(raw_bytes) + " B failed: " + std::strerror(err));
    }

    const auto raw_addr = reinterpret_cast<std::uintptr_t>(raw);
    const std::uintptr_t aligned_addr =
        (raw_addr + detail::kHugePageSize - 1) & ~static_cast<std::uintptr_t>(detail::kHugePageSize - 1);
    if (aligned_addr > raw_addr) {
        (void)munmap(raw, static_cast<std::size_t>(aligned_addr - raw_addr));
    }
    const std::uintptr_t raw_end = raw_addr + raw_bytes;
    const std::uintptr_t aligned_end = aligned_addr + mapped_bytes;
    if (raw_end > aligned_end) {
        (void)munmap(reinterpret_cast<void*>(aligned_end), static_cast<std::size_t>(raw_end - aligned_end));
    }

    data_ = reinterpret_cast<std::byte*>(aligned_addr);
    bytes_ = mapped_bytes;

    try {
        // 1. Advise kernel for Transparent Huge Pages before touching any page.
        (void)madvise_retry(data_, bytes_, MADV_HUGEPAGE);

        // 2. Parallel 4 KiB-stride touch to fault every PTE before collapse.
        const std::size_t total_huge = bytes_ / detail::kHugePageSize;
        const std::size_t requested_threads = static_cast<std::size_t>(std::max(1, cfg.touch_threads));
        const std::size_t n_threads = std::min(requested_threads, total_huge);
        auto touch_range = [ptr = data_](std::size_t lo, std::size_t hi) {
            volatile std::byte* vp = ptr;
            for (std::size_t off = lo; off < hi; off += detail::kPageSize) {
                vp[off] = std::byte{0};
            }
        };
        if (n_threads <= 1) {
            touch_range(0, bytes_);
        } else {
            std::vector<std::jthread> workers;
            workers.reserve(n_threads);
            for (std::size_t t = 0; t < n_threads; ++t) {
                const std::size_t hp_lo = (total_huge * t) / n_threads;
                const std::size_t hp_hi = (total_huge * (t + 1)) / n_threads;
                workers.emplace_back(touch_range, hp_lo * detail::kHugePageSize, hp_hi * detail::kHugePageSize);
            }
        }

        // 3. Synchronously collapse in collapse_chunk_bytes chunks BEFORE hipHostRegister.
        const detail::CollapseResult collapse_res = detail::collapse_region(
            data_,
            bytes_,
            cfg.collapse_chunk_bytes,
            [](void* addr, std::size_t len) noexcept -> int {
                if (madvise(addr, len, MADV_COLLAPSE) == 0) {
                    return 0;
                }
                const int err = errno;
                return err != 0 ? err : EIO;
            },
            [](std::chrono::milliseconds delay) { std::this_thread::sleep_for(delay); });
        collapse_chunks_ok_ = collapse_res.chunks_ok;
        collapse_chunks_failed_ = collapse_res.chunks_failed;

        // 4. Snapshot AnonHugePages before hipHostRegister; fail fast if full THP is required.
        pre_register_anon_huge_bytes_ = read_self_smaps_anon_huge(data_, bytes_);
        if (cfg.require_full_thp) {
            detail::validate_full_thp(bytes_, pre_register_anon_huge_bytes_, collapse_chunks_failed_);
        }

        // 5. Optional HIP host registration strictly after MADV_COLLAPSE.
        if (cfg.register_with_hip) {
            const hipError_t err = hipHostRegister(data_, bytes_, hipHostRegisterDefault);
            if (err != hipSuccess) {
                throw std::runtime_error(
                    "thp_pool: hipHostRegister of " + std::to_string(bytes_) +
                    " B failed: " + std::string(hipGetErrorString(err)));
            }
            hip_registered_ = true;
        }
    } catch (...) {
        release();
        throw;
    }
}

ThpPinnedPool::ThpPinnedPool(ThpPinnedPool&& other) noexcept :
    data_(other.data_),
    bytes_(other.bytes_),
    hip_registered_(other.hip_registered_),
    pre_register_anon_huge_bytes_(other.pre_register_anon_huge_bytes_),
    collapse_chunks_ok_(other.collapse_chunks_ok_),
    collapse_chunks_failed_(other.collapse_chunks_failed_),
    madvise_cold_calls_(other.madvise_cold_calls_),
    madvise_cold_bytes_(other.madvise_cold_bytes_) {
    other.data_ = nullptr;
    other.bytes_ = 0;
    other.hip_registered_ = false;
    other.pre_register_anon_huge_bytes_ = 0;
    other.collapse_chunks_ok_ = 0;
    other.collapse_chunks_failed_ = 0;
    other.madvise_cold_calls_ = 0;
    other.madvise_cold_bytes_ = 0;
}

ThpPinnedPool& ThpPinnedPool::operator=(ThpPinnedPool&& other) noexcept {
    if (this != &other) {
        release();
        data_ = other.data_;
        bytes_ = other.bytes_;
        hip_registered_ = other.hip_registered_;
        pre_register_anon_huge_bytes_ = other.pre_register_anon_huge_bytes_;
        collapse_chunks_ok_ = other.collapse_chunks_ok_;
        collapse_chunks_failed_ = other.collapse_chunks_failed_;
        madvise_cold_calls_ = other.madvise_cold_calls_;
        madvise_cold_bytes_ = other.madvise_cold_bytes_;
        other.data_ = nullptr;
        other.bytes_ = 0;
        other.hip_registered_ = false;
        other.pre_register_anon_huge_bytes_ = 0;
        other.collapse_chunks_ok_ = 0;
        other.collapse_chunks_failed_ = 0;
        other.madvise_cold_calls_ = 0;
        other.madvise_cold_bytes_ = 0;
    }
    return *this;
}

ThpPinnedPool::~ThpPinnedPool() { release(); }

void ThpPinnedPool::release() noexcept {
    if (data_ == nullptr) {
        return;
    }
    if (hip_registered_) {
        (void)hipHostUnregister(data_);
        hip_registered_ = false;
    }
    (void)munmap(data_, bytes_);
    data_ = nullptr;
    bytes_ = 0;
}

ThpPoolStats ThpPinnedPool::verify_anon_huge_pages() const {
    return {
        .mapped_bytes = bytes_,
        .anon_huge_bytes = read_self_smaps_anon_huge(data_, bytes_),
        .collapse_chunks_ok = collapse_chunks_ok_,
        .collapse_chunks_failed = collapse_chunks_failed_,
    };
}

bool ThpPinnedPool::madvise_cold(std::size_t offset, std::size_t len) {
    if (len == 0) {
        return true;
    }
    if (data_ == nullptr || offset > bytes_ || len > bytes_ - offset) {
        return false;
    }
    const auto [aligned_offset, aligned_len] = detail::align_inward_2m(offset, len);
    if (aligned_len == 0) {
        return true;
    }
    if (madvise_retry(data_ + aligned_offset, aligned_len, MADV_COLD) != 0) {
        return false;
    }
    ++madvise_cold_calls_;
    madvise_cold_bytes_ += aligned_len;
    return true;
}

}  // namespace amiom::hostcache
