// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace amiom::host {

struct ThreadPoolOptions {
    std::vector<int> cpus;   // one worker per entry, pinned with pthread_setaffinity_np
    int spin_us = 2000;      // after a run, workers spin this long, then block
    int test_jitter_us = 0;  // tests only: random sleep of 0..N us before each task
    int unpinned = 0;        // > 0: that many workers instead, each with all of cpus as its mask
};

// When a job ran (steady_clock): its start call, its first task's claim, its last task's end,
// the end of its last resident unit (a HostKernel job with landed marks; else equal to done),
// and the sweep's all-idle starved duration (else 0).
struct JobTimes {
    std::chrono::steady_clock::time_point start, first_task, done, resident_done;
    std::chrono::nanoseconds starved{0};
};

// Zero-allocation multi-phase worker pool for cold routed experts.
// One pinned worker per CPU (or unpinned when options.unpinned > 0). A job has up to kMaxPhases
// sequential phases; one caller and one job in flight; start() and wait() never allocate.
// Task functions must not throw (std::terminate).
class ThreadPool {
public:
    using TaskFn = void (*)(void* ctx, std::size_t task, int worker);
    struct Phase {
        std::size_t n_tasks = 0;
        TaskFn fn = nullptr;
        void* ctx = nullptr;

        // fn(task, worker) per task; fn must outlive the job.
        template <class F>
        static Phase of(std::size_t n_tasks, F& fn) {
            return {
                n_tasks,
                [](void* c, std::size_t task, int worker) { (*static_cast<F*>(c))(task, worker); },
                const_cast<void*>(static_cast<const void*>(&fn))};
        }
    };
    static constexpr std::size_t kMaxPhases = 4;

    // Throws std::invalid_argument on an empty, duplicate, or disallowed CPU (outside process
    // affinity) or negative unpinned; throws std::system_error if a thread cannot start.
    explicit ThreadPool(ThreadPoolOptions options);
    ~ThreadPool();  // waits for a job in flight
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    [[nodiscard]] int size() const;
    [[nodiscard]] int cpu_of(int worker) const;  // -1 for an unpinned worker

    // Publishes the job and returns immediately. spin_us >= 0 overrides the pool's spin_us for
    // this job. Throws std::logic_error while a job is in flight, std::invalid_argument on more
    // than kMaxPhases phases or 2^32 - 1 or more tasks.
    void start(std::span<const Phase> phases, int spin_us = -1);
    // Returns once the job's last task has ended (immediately if no job is in flight).
    void wait();
    [[nodiscard]] bool busy() const;
    [[nodiscard]] JobTimes last_job() const;

    // start + wait of one phase; the caller does not compute.
    template <class F>
    void run(std::size_t n_tasks, F&& fn) {
        const Phase phase = Phase::of(n_tasks, fn);
        start(std::span(&phase, 1));
        wait();
    }

private:
    struct State;
    std::unique_ptr<State> state_;
};

// Linux cpulist syntax, e.g. "0-3,8,10-11", in the order given; surrounding whitespace is ignored.
// Throws std::invalid_argument on a malformed list.
[[nodiscard]] std::vector<int> parse_cpu_list(std::string_view list);

// Selects physical CPUs spread round-robin across Zen L3/CCX groups, intersected with the process
// affinity mask, reserving `decode_reserve` trailing physical cores (default 2, >= 0) for GPU
// driver, Engram I/O, and PCIe upload threads (retaining at least 1 CPU if any allowed CPU exists).
// When `override_order` is non-empty, validates that its CPUs are unique and within process
// affinity, then drops `decode_reserve` trailing CPUs from that order.
// Throws std::invalid_argument if decode_reserve < 0 or override_order contains invalid/duplicate
// or out-of-affinity CPUs.
[[nodiscard]] std::vector<int> ccx_spread_cpus(int decode_reserve = 2, std::span<const int> override_order = {});

namespace detail {

// Testable sysfs seam for ccx_spread_cpus(): reads `<sysfs_cpu_dir>/cpuN/cache/index3/shared_cpu_list`
// and `<sysfs_cpu_dir>/cpuN/topology/thread_siblings_list` intersected with `allowed_cpus`.
[[nodiscard]] std::vector<int> ccx_spread_cpus_from_sysfs(
    const std::filesystem::path& sysfs_cpu_dir,
    std::span<const int> allowed_cpus,
    int decode_reserve = 2,
    std::span<const int> override_order = {});

}  // namespace detail

}  // namespace amiom::host
