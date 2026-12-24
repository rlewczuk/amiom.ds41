// SPDX-License-Identifier: Apache-2.0

// Exclusive-tier THP-pinned Host Cache for DeepSeek-V4.1-Flash Cold Experts:
// one contiguous ThpPinnedPool partitioned into ascending Size Classes, slot state machine,
// Reserve reuse order, Demand Read / join, Wave reads, Stream Slot isolation with MADV_COLD,
// pin/unpin, 64-token recency hooks, backup-first Duplicate GC, D2H demotion leasing,
// Policy Decision execution, and background Fill.

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "amiom/hostcache/thp_pool.hpp"
#include "amiom/loader/io.hpp"
#include "amiom/placement/policy.hpp"
#include "amiom/reader/reader.hpp"

namespace amiom::hostcache {

struct HostCacheConfig {
    std::uint16_t layers = 0, experts = 0;
    bool register_with_hip = true;
    std::vector<int> fill_cpus{};
    std::function<void(std::string_view code, std::string_view message)> warn{};
    bool require_full_thp = false;
    std::size_t collapse_chunk_bytes = 1ULL << 30;
    int touch_threads = 8;
};

// Pure-host fill completion report mirroring amiom::HostCacheLoadReport without depending on amiom_engine.
struct HostCacheLoadReport {
    double ms = 0.0;
    std::uint32_t experts = 0;
    std::uint32_t failed = 0;
    std::uint64_t bytes = 0;
};

struct HostSlot {
    std::uint8_t cls = 0;
    std::uint32_t index = 0;
    std::byte* data = nullptr;
    bool operator==(const HostSlot&) const = default;
};

// The reads the Host Cache submits: reader::Reader's, or a test's fake that completes them by hand.
class HostReads {
public:
    virtual ~HostReads() = default;
    virtual reader::Ticket submit(reader::ReadRequest) = 0;
    virtual void raise(reader::Ticket, reader::Priority) = 0;
    virtual bool cancel(reader::Ticket) = 0;
    virtual int lanes(reader::Pack) const = 0;
};

class HostCache {
public:
    enum class State : std::uint8_t { free, loading, transient, resident };
    enum Flag : std::uint8_t { duplicate = 1, tail = 2, pinned = 4 };

    struct Digest {
        std::uint32_t count = 0;
        std::uint64_t hash = 0;
        bool operator==(const Digest&) const = default;
    };

    HostCache(
        const placement::HostBudget&, std::span<const FileRange> records, reader::Reader&, const HostCacheConfig&);
    HostCache(const placement::HostBudget&, std::span<const FileRange> records, HostReads&, const HostCacheConfig&);
    HostCache(
        const placement::HostBudget&,
        std::span<const std::array<FileRange, 3>> records,
        reader::Reader&,
        const HostCacheConfig&);
    HostCache(
        const placement::HostBudget&,
        std::span<const std::array<FileRange, 3>> records,
        HostReads&,
        const HostCacheConfig&);
    HostCache(const HostCache&) = delete;
    HostCache& operator=(const HostCache&) = delete;
    ~HostCache();

    [[nodiscard]] const ThpPinnedPool& pool() const noexcept;

    // Lookup & flags (Step Thread).
    [[nodiscard]] std::optional<HostSlot> find(int layer, int expert) const;
    [[nodiscard]] std::uint8_t class_of(int layer, int expert) const;
    [[nodiscard]] State state(const HostSlot&) const;
    [[nodiscard]] std::uint8_t flags(const HostSlot&) const;
    [[nodiscard]] bool failed(const HostSlot&) const;
    [[nodiscard]] Digest resident_digest() const;

    // Reserve, demand, waves & streaming.
    void touch(const HostSlot&);
    [[nodiscard]] std::optional<HostSlot> lease(int layer, int expert);
    [[nodiscard]] std::optional<HostSlot> stream_slot(std::uint8_t cls);
    void stream_head(const HostSlot&);
    // Submits (layer, expert)'s read into a Stream Slot (from stream_slot) through the cache's own HostReads
    // at demand priority as a wave read (single or stacked slices; landed sets once all slices land, failed on
    // failure). std::logic_error for a slot that is not a stream slot; std::invalid_argument for an out-of-range
    // record or one of another class than the slot's.
    void stream_read(const HostSlot&, int layer, int expert);
    void end_stream(std::span<const HostSlot> slots, bool madvise_cold_pages = true);
    std::uint32_t madvise_cold_transient(std::span<const HostSlot> slots = {});
    void demand(const HostSlot&);
    [[nodiscard]] reader::ReadRequest wave_read(const HostSlot&, int layer, int expert) const;
    [[nodiscard]] std::array<reader::ReadRequest, 3> wave_reads(const HostSlot&, int layer, int expert) const;
    void end_waves(std::span<const std::pair<HostSlot, placement::ExpertRef>> last);

    // Pinning, hot/tail flags & recency.
    void pin(const HostSlot&);
    void unpin(const HostSlot&);
    void set_hot(int layer, int expert, bool hot);
    void tail_set(int layer, int expert);
    void tail_clear(int layer, int expert);
    void record_access(int layer, int expert, std::uint64_t token_step);
    [[nodiscard]] std::uint64_t last_access_step(int layer, int expert) const;

    // Exclusive-tier GC & D2H demotion.
    std::uint32_t gc_duplicates(
        std::span<const placement::ExpertRef> candidates = {},
        std::uint64_t current_step = 0,
        std::uint64_t recency_window = 64);
    [[nodiscard]] std::optional<HostSlot> lease_for_demotion(int layer, int expert);
    void commit_demotion(const HostSlot& slot, bool ok);

    // Policy execution & background Fill.
    void check(const placement::Decisions&) const;
    void apply(const placement::Decisions&);
    void set_heat(std::span<const float> heat);
    [[nodiscard]] std::span<const placement::ExpertRef> transients() const;
    std::vector<placement::Result> commit_loads();
    void start_fill(
        std::span<const placement::Prefetch> host_loads, std::function<void(const HostCacheLoadReport&)> done);
    void wait_fill(const std::function<void()>& on_progress = {});

    // Any thread.
    [[nodiscard]] const std::atomic<bool>& landed(const HostSlot&) const;

    [[nodiscard]] static std::uint64_t metadata_bytes(std::uint32_t layers, std::uint32_t experts, std::uint32_t slots);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace amiom::hostcache
