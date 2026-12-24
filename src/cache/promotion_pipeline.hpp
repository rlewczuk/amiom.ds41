// SPDX-License-Identifier: Apache-2.0

// Per-rank background Promotion pipeline:
// spawns world_size worker threads sharing PromotionPacingGate and WriteGate,
// slices H2D promotions and D2H demotions into <= promotion_chunk_bytes (512 KiB) chunks,
// and streams cold-start/offline reads through a lazy per-rank 4 x chunk THP staging ring.

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "amiom/cache/expert_cache.hpp"
#include "amiom/device.hpp"
#include "amiom/event.hpp"
#include "amiom/hostcache/thp_pool.hpp"
#include "amiom/loader/io.hpp"
#include "amiom/placement/policy.hpp"
#include "amiom/reader/reader.hpp"

namespace amiom::cache::detail {

using Clock = std::chrono::steady_clock;

// Dekker-style write gate: workers mark busy_ before reading open_; close() clears open_ and waits for busy_ == 0.
class WriteGate {
public:
    bool enter();
    void leave();
    void close();
    void open();
    [[nodiscard]] bool is_open() const noexcept { return open_.load(std::memory_order_acquire); }
    void stop();

private:
    std::atomic<bool> open_{true};
    std::atomic<bool> stopped_{false};
    std::atomic<int> busy_{0};
    std::mutex mu_;
    std::condition_variable cv_;
};

struct PromotionJob {
    std::uint32_t id = 0;
    int rank = 0;
    int layer = 0;
    int expert = 0;
    int replaces = -1;
    std::int32_t target_slot = -1;
    std::int32_t victim_slot = -1;
    bool is_load = false;
    bool d2h_only = false;  // Phase 1 of zero-spare in-place replacement: D2H demotion only, no H2D.
    bool loaned = false;    // Target the LoanedSlotPool rather than permanent RankLayerPool slots.
    Clock::time_point applied{};

    std::array<std::size_t, 3> slice_bytes{0, 0, 0};

    // H2D source: either pinned HostCache slot (host_src != nullptr) or 3 FileRanges via Reader.
    const std::byte* host_src = nullptr;
    bool has_ssd_ranges = false;
    std::array<FileRange, 3> ssd_ranges{};

    // D2H demotion destination (leased HostSlot data pointer); nullptr when no D2H demotion is needed.
    std::byte* demotion_dst = nullptr;

    std::atomic<bool> cancel{false};
};

struct PipelineFinished {
    std::uint32_t id = 0;
    int rank = 0;
    placement::Result::Status status = placement::Result::Status::done;
    std::uint64_t h2d_bytes = 0;
    std::uint64_t d2h_bytes = 0;
    std::uint64_t ssd_bytes = 0;
    float queue_ms = 0.0f;
    float read_ms = 0.0f;
    float upload_ms = 0.0f;
    float total_ms = 0.0f;
    bool from_host = false;
    bool d2h_completed = false;
    bool h2d_started = false;
    bool event_recorded = false;
    std::string cause;
};

class PromotionPipeline {
public:
    static constexpr int kStagingBuffers = 4;

    PromotionPipeline(
        int world_size,
        const ExpertCacheConfig& config,
        SlotWriter& writer,
        PromotionPacingGate& pacing_gate,
        reader::Reader* reader,
        std::span<Device* const> devices = {});
    PromotionPipeline(const PromotionPipeline&) = delete;
    PromotionPipeline& operator=(const PromotionPipeline&) = delete;
    ~PromotionPipeline();

    void push(std::shared_ptr<PromotionJob> job);

    enum class CancelOutcome : std::uint8_t { queued, in_flight, unknown };
    CancelOutcome cancel(std::uint32_t id);

    [[nodiscard]] std::vector<PipelineFinished> take_finished();
    [[nodiscard]] std::vector<std::string> take_pin_errors();

    void start_loads(std::size_t n, std::uint32_t already_failed, std::function<void(const InitialLoadReport&)> done);
    void wait_loads();

    [[nodiscard]] WriteGate& write_gate() noexcept { return write_gate_; }
    [[nodiscard]] const WriteGate& write_gate() const noexcept { return write_gate_; }

private:
    struct RankWorker {
        int rank = 0;
        Device* device = nullptr;
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::shared_ptr<PromotionJob>> queue;
        std::unordered_map<std::uint32_t, std::shared_ptr<PromotionJob>> in_flight;
        std::thread thread;
    };

    void run_rank(RankWorker& worker);
    void execute_job(
        RankWorker& worker,
        PromotionJob& job,
        std::unique_ptr<hostcache::ThpPinnedPool>& staging_pool,
        std::array<std::unique_ptr<Event>, kStagingBuffers>& staging_events,
        std::array<bool, kStagingBuffers>& staging_used);
    void pin_worker(int rank);
    void loads_progress(bool ok, std::unique_lock<std::mutex>& lock);
    void report_loads(std::unique_lock<std::mutex>& lock);
    template <typename F>
    bool gated(F&& fn);

    std::size_t chunk_bytes_ = std::size_t{512} * 1024;
    SlotWriter& writer_;
    PromotionPacingGate& pacing_gate_;
    reader::Reader* reader_ = nullptr;
    std::size_t loads_left_ = 0;
    Clock::time_point loads_start_{};
    InitialLoadReport loads_report_{};
    std::vector<int> cpus_;
    std::vector<PipelineFinished> finished_;
    std::vector<std::string> pin_errors_;
    std::vector<std::unique_ptr<RankWorker>> workers_;
    std::function<void(int, bool)> upload_;
    std::function<void(const InitialLoadReport&)> loads_done_;
    std::mutex mu_;
    std::condition_variable loads_cv_;
    WriteGate write_gate_;
    int world_size_ = 1;
    bool register_staging_with_hip_ = false;
    std::atomic<bool> stop_{false};
    bool loads_started_ = false;
    bool loads_reported_ = false;
};

}  // namespace amiom::cache::detail
