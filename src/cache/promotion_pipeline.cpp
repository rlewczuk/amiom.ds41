// SPDX-License-Identifier: Apache-2.0

#include "cache/promotion_pipeline.hpp"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <utility>

namespace amiom::cache::detail {

namespace {

[[nodiscard]] double ms_between(Clock::time_point a, Clock::time_point b) noexcept {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

[[nodiscard]] std::size_t align_up_4k(std::size_t n) noexcept {
    constexpr std::size_t kAlign = 4096;
    return ((n + kAlign - 1u) / kAlign) * kAlign;
}

struct ReadWaiter {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    reader::ReadResult result{};
};

struct SsdChunk {
    int matrix = 0;
    std::size_t mat_offset = 0;
    std::size_t size = 0;
    FileRange range{};
};

struct InFlightRead {
    int buf_idx = 0;
    int matrix = 0;
    std::size_t mat_offset = 0;
    std::size_t size = 0;
    reader::Ticket ticket = 0;
    std::shared_ptr<ReadWaiter> waiter;
};

}  // namespace

bool WriteGate::enter() {
    for (;;) {
        busy_.fetch_add(1, std::memory_order_seq_cst);
        if (open_.load(std::memory_order_seq_cst)) {
            if (stopped_.load(std::memory_order_seq_cst)) {
                busy_.fetch_sub(1, std::memory_order_seq_cst);
                return false;
            }
            return true;
        }
        busy_.fetch_sub(1, std::memory_order_seq_cst);
        std::unique_lock lock(mu_);
        cv_.wait(
            lock, [this] { return open_.load(std::memory_order_seq_cst) || stopped_.load(std::memory_order_seq_cst); });
        if (stopped_.load(std::memory_order_seq_cst)) {
            return false;
        }
    }
}

void WriteGate::leave() { busy_.fetch_sub(1, std::memory_order_seq_cst); }

void WriteGate::close() {
    {
        const std::lock_guard lock(mu_);
        open_.store(false, std::memory_order_seq_cst);
    }
    while (busy_.load(std::memory_order_seq_cst) != 0) {
        std::this_thread::yield();
    }
}

void WriteGate::open() {
    {
        const std::lock_guard lock(mu_);
        open_.store(true, std::memory_order_seq_cst);
    }
    cv_.notify_all();
}

void WriteGate::stop() {
    {
        const std::lock_guard lock(mu_);
        stopped_.store(true, std::memory_order_seq_cst);
        open_.store(true, std::memory_order_seq_cst);
    }
    cv_.notify_all();
}

PromotionPipeline::PromotionPipeline(
    int world_size,
    const ExpertCacheConfig& config,
    SlotWriter& writer,
    PromotionPacingGate& pacing_gate,
    reader::Reader* reader,
    std::span<Device* const> devices) :
    chunk_bytes_(config.promotion_chunk_bytes),
    writer_(writer),
    pacing_gate_(pacing_gate),
    reader_(reader),
    cpus_(config.cpus),
    upload_(config.upload),
    world_size_(world_size),
    register_staging_with_hip_(!devices.empty()) {
    if (world_size != 1 && world_size != 2 && world_size != 4) {
        throw std::invalid_argument(
            "PromotionPipeline: world_size must be 1, 2, or 4 (got " + std::to_string(world_size) + ")");
    }
    if (chunk_bytes_ == 0u) {
        throw std::invalid_argument("PromotionPipeline: promotion_chunk_bytes must be > 0");
    }
    if (!devices.empty() && devices.size() != static_cast<std::size_t>(world_size)) {
        throw std::invalid_argument("PromotionPipeline: devices.size() must match world_size");
    }

    workers_.reserve(static_cast<std::size_t>(world_size));
    for (int r = 0; r < world_size; ++r) {
        auto worker = std::make_unique<RankWorker>();
        worker->rank = r;
        worker->device = devices.empty() ? nullptr : devices[static_cast<std::size_t>(r)];
        workers_.push_back(std::move(worker));
    }
    for (auto& worker : workers_) {
        RankWorker* raw = worker.get();
        raw->thread = std::thread([this, raw] { run_rank(*raw); });
    }
}

PromotionPipeline::~PromotionPipeline() {
    stop_.store(true, std::memory_order_release);
    for (auto& worker : workers_) {
        {
            const std::lock_guard lock(worker->mu);
            for (auto& [id, job] : worker->in_flight) {
                job->cancel.store(true, std::memory_order_release);
            }
            worker->queue.clear();
        }
        worker->cv.notify_all();
    }
    pacing_gate_.notify_all();
    write_gate_.stop();
    loads_cv_.notify_all();

    for (auto& worker : workers_) {
        if (worker->thread.joinable()) {
            worker->thread.join();
        }
    }

    std::unique_lock lock(mu_);
    if (loads_started_ && !loads_reported_) {
        loads_report_.failed += static_cast<std::uint32_t>(loads_left_);
        loads_left_ = 0;
        report_loads(lock);
    }
}

void PromotionPipeline::push(std::shared_ptr<PromotionJob> job) {
    if (!job || job->rank < 0 || job->rank >= world_size_) {
        throw std::invalid_argument("PromotionPipeline::push: invalid job rank");
    }
    RankWorker& worker = *workers_[static_cast<std::size_t>(job->rank)];
    {
        const std::lock_guard lock(worker.mu);
        worker.queue.push_back(std::move(job));
    }
    worker.cv.notify_one();
}

PromotionPipeline::CancelOutcome PromotionPipeline::cancel(std::uint32_t id) {
    for (auto& worker : workers_) {
        bool is_load = false;
        bool erased_queued = false;
        {
            const std::lock_guard lock(worker->mu);
            if (auto it = worker->in_flight.find(id); it != worker->in_flight.end()) {
                it->second->cancel.store(true, std::memory_order_release);
                return CancelOutcome::in_flight;
            }
            auto qit = std::find_if(
                worker->queue.begin(), worker->queue.end(), [id](const auto& job) { return job->id == id; });
            if (qit != worker->queue.end()) {
                is_load = (*qit)->is_load;
                worker->queue.erase(qit);
                erased_queued = true;
            }
        }
        if (erased_queued) {
            if (is_load) {
                std::unique_lock lock(mu_);
                loads_progress(false, lock);
            }
            return CancelOutcome::queued;
        }
    }
    return CancelOutcome::unknown;
}

std::vector<PipelineFinished> PromotionPipeline::take_finished() {
    const std::lock_guard lock(mu_);
    return std::exchange(finished_, {});
}

std::vector<std::string> PromotionPipeline::take_pin_errors() {
    const std::lock_guard lock(mu_);
    return std::exchange(pin_errors_, {});
}

void PromotionPipeline::start_loads(
    std::size_t n, std::uint32_t already_failed, std::function<void(const InitialLoadReport&)> done) {
    std::unique_lock lock(mu_);
    loads_started_ = true;
    loads_left_ = n;
    loads_report_.failed = already_failed;
    loads_start_ = Clock::now();
    loads_done_ = std::move(done);
    if (n == 0u) {
        report_loads(lock);
    }
}

void PromotionPipeline::wait_loads() {
    std::unique_lock lock(mu_);
    loads_cv_.wait(lock, [this] { return stop_.load(std::memory_order_acquire) || loads_reported_; });
}

void PromotionPipeline::loads_progress(bool ok, std::unique_lock<std::mutex>& lock) {
    if (!loads_started_ || loads_reported_) {
        return;
    }
    ++(ok ? loads_report_.experts : loads_report_.failed);
    if (loads_left_ > 0u) {
        --loads_left_;
        if (loads_left_ == 0u) {
            report_loads(lock);
        }
    }
}

void PromotionPipeline::report_loads(std::unique_lock<std::mutex>& lock) {
    loads_report_.ms = ms_between(loads_start_, Clock::now());
    const InitialLoadReport report = loads_report_;
    auto callback = std::move(loads_done_);
    lock.unlock();
    if (callback) {
        callback(report);
    }
    lock.lock();
    loads_reported_ = true;
    lock.unlock();
    loads_cv_.notify_all();
}

void PromotionPipeline::pin_worker(int rank) {
    if (cpus_.empty()) {
        return;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    std::string listed;
    for (int cpu : cpus_) {
        listed += (listed.empty() ? "" : ",") + std::to_string(cpu);
        if (cpu >= 0 && cpu < CPU_SETSIZE) {
            CPU_SET(cpu, &set);
        }
    }
    cpu_set_t got;
    CPU_ZERO(&got);
    const int set_err = pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    const int get_err = pthread_getaffinity_np(pthread_self(), sizeof got, &got);
    if (set_err != 0 || get_err != 0 || !CPU_EQUAL(&set, &got)) {
        const std::lock_guard lock(mu_);
        pin_errors_.push_back(
            "ExpertCache rank " + std::to_string(rank) + " worker could not be pinned to cpus " + listed +
            (set_err != 0 ? ": none of them is allowed; running unpinned" : ": some of them are not allowed"));
    }
}

template <typename F>
bool PromotionPipeline::gated(F&& fn) {
    if (!write_gate_.enter()) {
        return false;
    }
    try {
        fn();
    } catch (...) {
        write_gate_.leave();
        throw;
    }
    write_gate_.leave();
    return true;
}

void PromotionPipeline::run_rank(RankWorker& worker) {
    pin_worker(worker.rank);
    std::unique_ptr<hostcache::ThpPinnedPool> staging_pool;
    std::array<std::unique_ptr<Event>, kStagingBuffers> staging_events{};
    std::array<bool, kStagingBuffers> staging_used{false, false, false, false};

    for (;;) {
        std::shared_ptr<PromotionJob> job;
        {
            std::unique_lock lock(worker.mu);
            worker.cv.wait(lock, [&] { return stop_.load(std::memory_order_acquire) || !worker.queue.empty(); });
            if (stop_.load(std::memory_order_acquire)) {
                break;
            }
            job = std::move(worker.queue.front());
            worker.queue.pop_front();
            worker.in_flight.emplace(job->id, job);
        }

        execute_job(worker, *job, staging_pool, staging_events, staging_used);

        {
            const std::lock_guard lock(worker.mu);
            worker.in_flight.erase(job->id);
        }
    }

    if (worker.device != nullptr) {
        for (int b = 0; b < kStagingBuffers; ++b) {
            if (staging_used[static_cast<std::size_t>(b)] && staging_events[static_cast<std::size_t>(b)]) {
                try {
                    staging_events[static_cast<std::size_t>(b)]->synchronize();
                } catch (...) {  // NOLINT(bugprone-empty-catch) -- destructor teardown path
                    // Destructor teardown path: swallow synchronize errors after stop.
                }
            }
        }
    }
}

void PromotionPipeline::execute_job(
    RankWorker& worker,
    PromotionJob& job,
    std::unique_ptr<hostcache::ThpPinnedPool>& staging_pool,
    std::array<std::unique_ptr<Event>, kStagingBuffers>& staging_events,
    std::array<bool, kStagingBuffers>& staging_used) {
    const int rank = worker.rank;
    const Clock::time_point start_time = Clock::now();
    Clock::time_point upload_start{};
    Clock::time_point upload_end{};

    placement::Result::Status status = placement::Result::Status::done;
    std::string cause;
    std::uint64_t h2d_bytes = 0;
    std::uint64_t d2h_bytes = 0;
    std::uint64_t ssd_bytes = 0;
    double read_ms = 0.0;
    bool d2h_completed = false;
    bool h2d_started = false;
    bool any_gpu_copy = false;
    bool event_recorded = false;
    bool uploading = false;

    auto cancelled = [&]() noexcept {
        return stop_.load(std::memory_order_acquire) || job.cancel.load(std::memory_order_acquire);
    };

    auto pace_before_chunk = [&]() -> bool {
        if (cancelled()) {
            status = placement::Result::Status::cancelled;
            return false;
        }
        if (pacing_gate_.is_active_fetch_pending()) {
            pacing_gate_.wait_until_clear(stop_);
            if (cancelled()) {
                status = placement::Result::Status::cancelled;
                return false;
            }
        }
        return true;
    };

    auto begin_upload = [&]() {
        if (!uploading) {
            upload_start = Clock::now();
            upload_end = upload_start;
            if (upload_) {
                upload_(rank, true);
            }
            uploading = true;
        }
    };

    // Phase 1: Async 512 KiB D2H demotion of unique VRAM victim before overwriting target slot.
    if (job.demotion_dst != nullptr) {
        if (cancelled()) {
            status = placement::Result::Status::cancelled;
        } else {
            try {
                if (!gated([&] { writer_.wait_free(rank, job.layer, job.victim_slot); })) {
                    status = placement::Result::Status::cancelled;
                }
                std::size_t dst_off = 0;
                for (int m = 0; m < 3 && status == placement::Result::Status::done; ++m) {
                    const std::size_t mat_bytes = job.slice_bytes[static_cast<std::size_t>(m)];
                    for (std::size_t off = 0; off < mat_bytes && status == placement::Result::Status::done;
                         off += chunk_bytes_) {
                        if (!pace_before_chunk()) {
                            break;
                        }
                        const std::size_t n = std::min(chunk_bytes_, mat_bytes - off);
                        const bool ran = gated([&] {
                            writer_.read_d2h(rank, job.layer, m, job.victim_slot, off, {job.demotion_dst + dst_off, n});
                        });
                        if (!ran) {
                            status = placement::Result::Status::cancelled;
                            break;
                        }
                        any_gpu_copy = true;
                        d2h_bytes += n;
                        dst_off += n;
                    }
                }
                if (status == placement::Result::Status::done) {
                    d2h_completed = true;
                }
            } catch (const std::exception& e) {
                status = placement::Result::Status::failed;
                cause = std::string("D2H demotion failed: ") + e.what();
            }
        }
    }

    // Phase 2: Async 512 KiB H2D promotion (from pinned HostCache or via Reader + THP staging ring).
    if (!job.d2h_only && status == placement::Result::Status::done) {
        if (cancelled()) {
            status = placement::Result::Status::cancelled;
        } else if (job.host_src != nullptr) {
            try {
                if (!gated([&] {
                        if (job.loaned) {
                            writer_.wait_free_loaned(rank, job.layer, job.target_slot);
                        } else {
                            writer_.wait_free(rank, job.layer, job.target_slot);
                        }
                    })) {
                    status = placement::Result::Status::cancelled;
                }
                std::size_t src_off = 0;
                for (int m = 0; m < 3 && status == placement::Result::Status::done; ++m) {
                    const std::size_t mat_bytes = job.slice_bytes[static_cast<std::size_t>(m)];
                    for (std::size_t off = 0; off < mat_bytes && status == placement::Result::Status::done;
                         off += chunk_bytes_) {
                        if (!pace_before_chunk()) {
                            break;
                        }
                        const std::size_t n = std::min(chunk_bytes_, mat_bytes - off);
                        const bool ran = gated([&] {
                            begin_upload();
                            if (job.loaned) {
                                writer_.write_h2d_loaned(
                                    rank, job.layer, m, job.target_slot, off, {job.host_src + src_off, n});
                            } else {
                                writer_.write_h2d(
                                    rank, job.layer, m, job.target_slot, off, {job.host_src + src_off, n});
                            }
                            upload_end = Clock::now();
                        });
                        if (!ran) {
                            status = placement::Result::Status::cancelled;
                            break;
                        }
                        any_gpu_copy = true;
                        h2d_started = true;
                        h2d_bytes += n;
                        src_off += n;
                    }
                }
            } catch (const std::exception& e) {
                status = placement::Result::Status::failed;
                cause = std::string("H2D promotion failed: ") + e.what();
            }
        } else {
            // Cold-start / Offline Expert fallback via Reader -> 4 x chunk THP staging ring -> H2D.
            if (job.loaned) {
                status = placement::Result::Status::failed;
                cause = "loaned Promotion requires a resident HostCache copy";
            } else if (reader_ == nullptr || !job.has_ssd_ranges) {
                status = placement::Result::Status::failed;
                cause = "no HostCache copy and no Reader source available";
            } else {
                try {
                    const std::size_t buf_stride = align_up_4k(chunk_bytes_);
                    if (!staging_pool) {
                        hostcache::ThpPoolConfig tcfg{};
                        tcfg.bytes = static_cast<std::size_t>(kStagingBuffers) * buf_stride;
                        tcfg.register_with_hip = register_staging_with_hip_;
                        tcfg.require_full_thp = false;
                        tcfg.touch_threads = 1;
                        staging_pool = std::make_unique<hostcache::ThpPinnedPool>(tcfg);
                        if (worker.device != nullptr) {
                            for (int b = 0; b < kStagingBuffers; ++b) {
                                staging_events[static_cast<std::size_t>(b)] =
                                    std::make_unique<Event>(*worker.device, /*enable_timing=*/false);
                            }
                        }
                    }

                    std::vector<SsdChunk> chunks;
                    for (int m = 0; m < 3; ++m) {
                        const std::size_t mat_bytes = job.slice_bytes[static_cast<std::size_t>(m)];
                        const FileRange& base = job.ssd_ranges[static_cast<std::size_t>(m)];
                        for (std::size_t off = 0; off < mat_bytes; off += chunk_bytes_) {
                            const std::size_t n = std::min(chunk_bytes_, mat_bytes - off);
                            chunks.push_back(
                                SsdChunk{
                                    m,
                                    off,
                                    n,
                                    FileRange{base.file, base.offset + off, n},
                                });
                        }
                    }

                    bool target_fenced = false;
                    std::deque<int> free_bufs{0, 1, 2, 3};
                    std::deque<InFlightRead> pending;
                    struct PendingReadGuard {
                        reader::Reader& reader;
                        std::deque<InFlightRead>& pending;

                        ~PendingReadGuard() {
                            for (const auto& p : pending) {
                                try {
                                    reader.cancel(p.ticket);
                                } catch (...) {  // NOLINT(bugprone-empty-catch) -- noexcept destructor cleanup
                                }
                            }
                            for (auto& p : pending) {
                                std::unique_lock lock(p.waiter->mu);
                                p.waiter->cv.wait(lock, [&] { return p.waiter->done; });
                            }
                            pending.clear();
                        }
                    } pending_guard{*reader_, pending};
                    std::size_t next_chunk = 0;
                    bool readers_cancelled = false;

                    auto cancel_pending_reads = [&]() {
                        if (readers_cancelled) {
                            return;
                        }
                        readers_cancelled = true;
                        for (const auto& p : pending) {
                            reader_->cancel(p.ticket);
                        }
                    };

                    while (next_chunk < chunks.size() || !pending.empty()) {
                        while (!free_bufs.empty() && next_chunk < chunks.size() &&
                               status == placement::Result::Status::done && !cancelled()) {
                            const int b = free_bufs.front();
                            free_bufs.pop_front();
                            const auto bu = static_cast<std::size_t>(b);
                            if (worker.device != nullptr && staging_used[bu]) {
                                staging_events[bu]->synchronize();
                                staging_used[bu] = false;
                            }
                            const SsdChunk& ch = chunks[next_chunk];
                            std::byte* dst = staging_pool->data() + bu * buf_stride;
                            auto waiter = std::make_shared<ReadWaiter>();
                            try {
                                const reader::Ticket ticket = reader_->submit(
                                    reader::ReadRequest{
                                        ch.range,
                                        {dst, ch.size},
                                        reader::Priority::promotion,
                                        reader::ByteClass::promotion,
                                        [waiter](const reader::ReadResult& r) {
                                            {
                                                const std::lock_guard lock(waiter->mu);
                                                waiter->result = r;
                                                waiter->done = true;
                                            }
                                            waiter->cv.notify_one();
                                        },
                                    });
                                pending.push_back(InFlightRead{b, ch.matrix, ch.mat_offset, ch.size, ticket, waiter});
                                ++next_chunk;
                            } catch (const std::exception& e) {
                                free_bufs.push_back(b);
                                status = placement::Result::Status::failed;
                                cause = std::string("Reader submit failed: ") + e.what();
                                cancel_pending_reads();
                                break;
                            }
                        }

                        if (pending.empty()) {
                            if (status == placement::Result::Status::done && cancelled()) {
                                status = placement::Result::Status::cancelled;
                            }
                            break;
                        }

                        InFlightRead& front = pending.front();
                        if (status != placement::Result::Status::done || cancelled()) {
                            if (status == placement::Result::Status::done) {
                                status = placement::Result::Status::cancelled;
                            }
                            cancel_pending_reads();
                        }

                        {
                            std::unique_lock lock(front.waiter->mu);
                            front.waiter->cv.wait(lock, [&] { return front.waiter->done; });
                        }
                        InFlightRead cur = std::move(pending.front());
                        pending.pop_front();
                        read_ms += cur.waiter->result.read_ms;

                        if (status == placement::Result::Status::done) {
                            if (cancelled()) {
                                status = placement::Result::Status::cancelled;
                                cancel_pending_reads();
                            } else if (
                                cur.waiter->result.status != reader::ReadResult::Status::done ||
                                cur.waiter->result.bytes < cur.size) {
                                status = placement::Result::Status::failed;
                                cause = "Reader short or failed promotion read";
                                cancel_pending_reads();
                            } else {
                                ssd_bytes += cur.waiter->result.bytes;
                                if (!pace_before_chunk()) {
                                    cancel_pending_reads();
                                } else {
                                    if (!target_fenced) {
                                        if (!gated([&] { writer_.wait_free(rank, job.layer, job.target_slot); })) {
                                            status = placement::Result::Status::cancelled;
                                            cancel_pending_reads();
                                        } else {
                                            target_fenced = true;
                                        }
                                    }
                                    if (status == placement::Result::Status::done) {
                                        const auto bu = static_cast<std::size_t>(cur.buf_idx);
                                        const std::byte* src = staging_pool->data() + bu * buf_stride;
                                        const bool ran = gated([&] {
                                            begin_upload();
                                            writer_.write_h2d(
                                                rank,
                                                job.layer,
                                                cur.matrix,
                                                job.target_slot,
                                                cur.mat_offset,
                                                {src, cur.size});
                                            if (worker.device != nullptr && staging_events[bu]) {
                                                staging_events[bu]->record(worker.device->transfer_stream());
                                                staging_used[bu] = true;
                                            }
                                            upload_end = Clock::now();
                                        });
                                        if (!ran) {
                                            status = placement::Result::Status::cancelled;
                                            cancel_pending_reads();
                                        } else {
                                            any_gpu_copy = true;
                                            h2d_started = true;
                                            h2d_bytes += cur.size;
                                        }
                                    }
                                }
                            }
                        }

                        free_bufs.push_back(cur.buf_idx);
                    }
                } catch (const std::exception& e) {
                    status = placement::Result::Status::failed;
                    cause = std::string("SSD promotion failed: ") + e.what();
                }
            }
        }
    }

    // Always record E_ready when any GPU copy was enqueued (even on cancel/fail) to prevent DMA use-after-unpin.
    if (any_gpu_copy) {
        try {
            if (gated([&] { writer_.record_ready(rank, job.id); })) {
                event_recorded = true;
            } else if (status == placement::Result::Status::done) {
                status = placement::Result::Status::cancelled;
            }
        } catch (const std::exception& e) {
            if (status == placement::Result::Status::done) {
                status = placement::Result::Status::failed;
                cause = std::string("E_ready record failed: ") + e.what();
            }
        }
    }

    if (uploading && upload_) {
        try {
            upload_(rank, false);
        } catch (...) {  // NOLINT(bugprone-empty-catch) -- best-effort upload callback reset
        }
    }

    const Clock::time_point end_time = Clock::now();
    PipelineFinished finished{
        job.id,
        rank,
        status,
        h2d_bytes,
        d2h_bytes,
        ssd_bytes,
        static_cast<float>(ms_between(job.applied, start_time)),
        static_cast<float>(read_ms),
        uploading ? static_cast<float>(ms_between(upload_start, upload_end)) : 0.0f,
        static_cast<float>(ms_between(job.applied, end_time)),
        job.host_src != nullptr,
        d2h_completed,
        h2d_started,
        event_recorded,
        std::move(cause),
    };

    std::unique_lock lock(mu_);
    finished_.push_back(std::move(finished));
    if (job.is_load) {
        loads_progress(status == placement::Result::Status::done, lock);
    }
}

}  // namespace amiom::cache::detail
