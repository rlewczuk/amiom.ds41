// SPDX-License-Identifier: Apache-2.0

// Exclusive multi-GPU (world_size in {1, 2, 4}) EP4 Expert Cache for DeepSeek-V4.1-Flash:
// manages WEIGHT-LOADER's ExpertSlotTable/RankLayerPool with 512 KiB chunked async H2D Promotion,
// PromotionPacingGate active-fetch preemption, async 512 KiB D2H demotion into HostCache,
// non-blocking Event::query() Commit with generation IDs, and the LoanedSlotPool seam for VRAM-LOAN.

#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "amiom/cache/loaned_slot_pool.hpp"
#include "amiom/device.hpp"
#include "amiom/hostcache/host_cache.hpp"
#include "amiom/loader/io.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/placement/policy.hpp"
#include "amiom/reader/reader.hpp"

namespace amiom::cache {

struct ExpertCacheConfig {
    std::size_t promotion_chunk_bytes = std::size_t{512} * 1024;  // 98.5% PCIe efficiency (BENCH-TOPO)
    bool enable_d2h_demotion = true;                              // zero-SSD-read exclusive eviction
    bool copies_feed_promotions = true;                           // H2D from THP HostCache when resident
    bool gc_duplicates_on_commit = true;  // false when Policy owns exclusive Host GC via host_evict
    std::vector<int> cpus{};              // pipeline thread affinity; empty = unpinned
    std::function<void(std::string_view code, std::string_view message)> warn{};
    std::function<void(int rank, bool uploading)> upload{};  // Reader::uploading hook
};

struct InitialLoadReport {
    double ms = 0.0;
    std::uint32_t experts = 0;
    std::uint32_t failed = 0;
};

struct ExpertCacheStats {
    std::uint64_t h2d_promotion_bytes = 0;
    std::uint64_t d2h_demotion_bytes = 0;
    std::uint64_t ssd_promotion_bytes = 0;
    std::uint64_t done = 0;
    std::uint64_t failed = 0;
    std::uint64_t cancelled = 0;
    std::uint64_t rejected = 0;
    std::uint64_t evictions = 0;
    std::uint64_t from_host = 0;
    double read_ms = 0.0;
    double upload_ms = 0.0;
    double total_ms = 0.0;
};

// Lock-free active-fetch preemption gate shared between HYBRID-DISPATCH and background Promotion workers.
class PromotionPacingGate {
public:
    void begin_active_fetch() noexcept;
    void end_active_fetch();
    [[nodiscard]] bool is_active_fetch_pending() const noexcept;
    void wait_until_clear(const std::atomic<bool>& stop);
    void notify_all() noexcept;

private:
    std::atomic<std::uint32_t> active_{0};
    std::mutex mu_;
    std::condition_variable cv_;
};

// Virtual seam for GPU slot transfers and device-only Event fencing (real HIP DeviceSlotWriter or host test fake).
class SlotWriter {
public:
    virtual ~SlotWriter() = default;

    // Called from rank's pipeline worker thread (under WriteGate).
    virtual void wait_free(int rank, int layer, std::int32_t slot) = 0;
    virtual void write_h2d(
        int rank,
        int layer,
        int matrix,
        std::int32_t slot,
        std::size_t byte_offset,
        std::span<const std::byte> src) = 0;
    virtual void read_d2h(
        int rank, int layer, int matrix, std::int32_t slot, std::size_t byte_offset, std::span<std::byte> dst) = 0;
    virtual void record_ready(int rank, std::uint32_t id) = 0;

    // Called from the Step Thread.
    [[nodiscard]] virtual bool is_ready(int rank, std::uint32_t id) = 0;
    virtual void record_free(int rank, int layer, std::int32_t slot) = 0;
    // Loaned-slot target operations (VRAM-LOAN). Host fakes that never route loaned Promotions need not override.
    virtual void wait_free_loaned(int, int, std::int32_t) {
        throw std::logic_error("SlotWriter: loaned slot operations are not supported");
    }
    virtual void write_h2d_loaned(int, int, int, std::int32_t, std::size_t, std::span<const std::byte>) {
        throw std::logic_error("SlotWriter: loaned slot operations are not supported");
    }
    virtual void record_free_loaned(int, int, std::int32_t) {
        throw std::logic_error("SlotWriter: loaned slot operations are not supported");
    }
    virtual void mark_compute_step_complete(int rank) = 0;
    virtual void wait_ready_on_compute(int rank, std::uint32_t id) = 0;
    virtual void wait_ready_on_compute_all(int rank) = 0;
    virtual void drop_ready(int rank, std::uint32_t id) = 0;
    virtual void finish() = 0;
};

class ExpertCache {
public:
    // Device-backed constructor: manages world_size in {1, 2, 4} Devices over ExpertSlotTable's RankLayerPools.
    ExpertCache(
        std::vector<Device*> devices,
        model::ExpertSlotTable& slot_table,
        hostcache::HostCache* host_cache,
        reader::Reader* reader,
        PromotionPacingGate& pacing_gate,
        const ExpertCacheConfig& config = {},
        std::span<const std::array<FileRange, 3>> expert_records = {});

    // Host / custom SlotWriter constructor (zero-GPU tests).
    ExpertCache(
        model::ExpertSlotTable& slot_table,
        SlotWriter& writer,
        hostcache::HostCache* host_cache,
        reader::Reader* reader,
        PromotionPacingGate& pacing_gate,
        const ExpertCacheConfig& config = {},
        std::span<const std::array<FileRange, 3>> expert_records = {});

    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;
    ~ExpertCache();

    void start_initial_load(
        std::span<const placement::CardPlacement> placements, std::function<void(const InitialLoadReport&)> done = {});
    void wait_initial_load();

    void apply(const placement::Decisions& decisions);
    std::vector<placement::Result> commit();
    // Cancels/drains pending loaned-slot Promotions and absorbs them until none remain. Must be called at a step
    // barrier with writes not paused (call resume_writes() first): a write gate closed by pause_writes() can block
    // an in-flight loaned worker until resume. Returns the number of pending loaned Promotions drained.
    std::size_t drain_loaned_promotions();
    // Releases the retained HostCache pins of committed loaned mappings and detaches every layer of loaned_pool().
    void detach_loaned_pool();

    void mark_compute_step_complete(int rank);
    void wait_ready_on_compute(int rank);

    void pause_writes();
    void resume_writes();
    void freeze();

    [[nodiscard]] model::ExpertSlot slot(int layer, int expert) const;
    [[nodiscard]] std::uint64_t slot_generation(int rank, int layer, std::int32_t slot) const;
    [[nodiscard]] LoanedSlotPool& loaned_pool() noexcept;
    [[nodiscard]] const LoanedSlotPool& loaned_pool() const noexcept;
    [[nodiscard]] PromotionPacingGate& pacing_gate() noexcept;
    [[nodiscard]] const PromotionPacingGate& pacing_gate() const noexcept;
    [[nodiscard]] const model::ExpertSlotTable& slot_table() const noexcept;
    // cppcheck-suppress returnByReference
    [[nodiscard]] ExpertCacheStats stats() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace amiom::cache
