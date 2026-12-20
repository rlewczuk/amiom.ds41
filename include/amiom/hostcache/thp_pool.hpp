// SPDX-License-Identifier: Apache-2.0

// Transparent Huge Page (THP) pinned host memory pool for the exclusive-tier Host Cache.
// Enforces the mandatory ROCm/KFD pinning sequence:
//   2 MiB-aligned mmap -> madvise(MADV_HUGEPAGE) -> parallel 4 KiB-stride touch
//   -> chunked madvise(MADV_COLLAPSE) -> optional hipHostRegister.

#pragma once

#include <cstddef>
#include <cstdint>

namespace amiom::hostcache {

struct ThpPoolConfig {
    std::size_t bytes = 0;
    std::size_t collapse_chunk_bytes = 1ULL << 30;  // 1 GiB chunks for MADV_COLLAPSE
    bool register_with_hip = true;
    bool require_full_thp = false;
    int touch_threads = 8;
};

struct ThpPoolStats {
    std::size_t mapped_bytes = 0;
    std::size_t anon_huge_bytes = 0;
    std::uint32_t collapse_chunks_ok = 0;
    std::uint32_t collapse_chunks_failed = 0;
    bool operator==(const ThpPoolStats&) const = default;
};

class ThpPinnedPool {
public:
    explicit ThpPinnedPool(const ThpPoolConfig& cfg);
    ThpPinnedPool(const ThpPinnedPool&) = delete;
    ThpPinnedPool& operator=(const ThpPinnedPool&) = delete;
    ThpPinnedPool(ThpPinnedPool&& other) noexcept;
    ThpPinnedPool& operator=(ThpPinnedPool&& other) noexcept;
    ~ThpPinnedPool();

    [[nodiscard]] std::byte* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] bool hip_registered() const noexcept { return hip_registered_; }
    [[nodiscard]] std::size_t pre_register_anon_huge_bytes() const noexcept { return pre_register_anon_huge_bytes_; }
    [[nodiscard]] std::uint32_t collapse_chunks_ok() const noexcept { return collapse_chunks_ok_; }
    [[nodiscard]] std::uint32_t collapse_chunks_failed() const noexcept { return collapse_chunks_failed_; }
    [[nodiscard]] std::uint64_t madvise_cold_calls() const noexcept { return madvise_cold_calls_; }
    [[nodiscard]] std::uint64_t madvise_cold_bytes() const noexcept { return madvise_cold_bytes_; }

    [[nodiscard]] ThpPoolStats verify_anon_huge_pages() const;

    // Rounds [offset, offset + len) inward to whole 2 MiB THP pages and issues madvise(MADV_COLD).
    // Aligning inward to 2 MiB avoids Linux split_huge_pmd on partially covered huge pages.
    // Safe no-op returning true when len == 0 or no whole 2 MiB page lies inside the range.
    bool madvise_cold(std::size_t offset, std::size_t len);

private:
    void release() noexcept;

    std::byte* data_ = nullptr;
    std::size_t bytes_ = 0;
    bool hip_registered_ = false;
    std::size_t pre_register_anon_huge_bytes_ = 0;
    std::uint32_t collapse_chunks_ok_ = 0;
    std::uint32_t collapse_chunks_failed_ = 0;
    std::uint64_t madvise_cold_calls_ = 0;
    std::uint64_t madvise_cold_bytes_ = 0;
};

}  // namespace amiom::hostcache
