// SPDX-License-Identifier: Apache-2.0

#pragma once

// Ordered deterministic sweep for HostKernel: executes prologue + gate+up + down units
// across ThreadPool workers while accumulating each output block's experts strictly in
// ascending expert ID order regardless of arrival or completion order.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>

#include "amiom/host/host_form.hpp"
#include "amiom/host/thread_pool.hpp"

namespace amiom::host::detail {

// 64-byte aligned, zeroed scratch allocated via aligned operator new.
class Scratch {
public:
    Scratch() = default;
    explicit Scratch(std::size_t bytes);
    Scratch(Scratch&& o) noexcept : p_(o.p_) { o.p_ = nullptr; }
    Scratch& operator=(Scratch&& o) noexcept {
        std::swap(p_, o.p_);
        return *this;
    }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    ~Scratch();

    template <class T>
    T* as() const {
        return static_cast<T*>(p_);
    }

private:
    void* p_ = nullptr;
};

struct SweepUnits {
    int gate_up_units = 0;
    int down_blocks = 0;
    ThreadPool::TaskFn prologue = nullptr;
    void (*gate_up)(void* ctx, int a, int unit, int worker) = nullptr;
    void (*down)(void* ctx, int a, int block, int worker) = nullptr;
    void* ctx = nullptr;
};

struct SweepWave {
    int after_a;
    int expert_a;
    const WaveRead* read;
};

struct SweepJob {
    std::size_t prologue_tasks = 0;
    int n_active = 0;
    std::span<const std::atomic<bool>* const> landed;
    std::span<const SweepWave> waves;
    WaveReads hook;
    int spin_us = -1;
};

// Validates and counting-sorts picks by (expert, row) without post-construction allocation.
class PickTable {
public:
    PickTable(std::string who, int max_rows, int max_picks, int max_experts);

    int prepare(
        int layer,
        int n_layers,
        std::span<const float> x,
        int n_rows,
        std::span<const ColdPick> picks,
        std::span<float> y,
        int hidden);
    int prepare_waves(const WaveReads& waves);

    [[noreturn]] void invalid(const std::string& what) const;

    [[nodiscard]] int max_rows() const { return max_rows_; }
    [[nodiscard]] int max_picks() const { return max_picks_; }
    [[nodiscard]] int max_experts() const { return max_experts_; }
    [[nodiscard]] std::size_t bytes() const { return bytes_; }
    [[nodiscard]] static std::size_t bytes_for(int max_rows, int max_picks, int max_experts);
    [[nodiscard]] static int max_picks_for(const std::string& who, int max_rows, int expert_used_count);

    [[nodiscard]] int n_active() const { return n_active_; }
    [[nodiscard]] const int* exp_start() const { return exp_start_.as<int>(); }
    [[nodiscard]] const int* active() const { return active_.as<int>(); }
    [[nodiscard]] const std::int32_t* slot_row() const { return slot_row_.as<std::int32_t>(); }
    [[nodiscard]] const float* slot_weight() const { return slot_weight_.as<float>(); }
    [[nodiscard]] const std::byte* record(int expert) const { return exp_record_.as<const std::byte*>()[expert]; }
    [[nodiscard]] std::span<const std::atomic<bool>* const> active_landed() const {
        return {active_landed_.as<const std::atomic<bool>*>(), static_cast<std::size_t>(n_active_)};
    }
    [[nodiscard]] std::span<const SweepWave> waves(int n) const {
        return {waves_.as<SweepWave>(), static_cast<std::size_t>(n)};
    }

private:
    std::string who_;
    int max_rows_;
    int max_picks_;
    int max_experts_;
    int n_active_ = 0;
    std::size_t bytes_ = 0;
    Scratch row_start_;
    Scratch row_group_;
    Scratch by_row_;
    Scratch exp_start_;
    Scratch exp_fill_;
    Scratch exp_record_;
    Scratch exp_landed_;
    Scratch exp_active_;
    Scratch exp_wave_;
    Scratch active_;
    Scratch active_landed_;
    Scratch waves_;
    Scratch slot_row_;
    Scratch slot_weight_;
};

class AllIdle {
public:
    void reset(int loops) {
        loops_ = static_cast<std::uint32_t>(loops);
        count_.store(0, std::memory_order_relaxed);
        since_.store(0, std::memory_order_relaxed);
        starved_.store(0, std::memory_order_relaxed);
    }
    std::uint32_t enter() {
        const std::uint64_t old = count_.fetch_add(kEntry, std::memory_order_acq_rel);
        return static_cast<std::uint32_t>(old) + 1 == loops_ ? static_cast<std::uint32_t>(old >> 32) + 1 : 0;
    }
    void stamp(std::uint32_t tag, std::int64_t now) {
        since_.store(stamp_tag(tag) | (static_cast<std::uint64_t>(now) & kTimeMask), std::memory_order_relaxed);
    }
    std::uint32_t leave() {
        const std::uint64_t old = count_.fetch_sub(1, std::memory_order_acq_rel);
        return static_cast<std::uint32_t>(old) == loops_ ? static_cast<std::uint32_t>(old >> 32) : 0;
    }
    void close(std::uint32_t tag, std::int64_t now) {
        const std::uint64_t s = since_.exchange(0, std::memory_order_relaxed);
        if (s != 0 && (s & ~kTimeMask) == stamp_tag(tag)) {
            const std::uint64_t d = (static_cast<std::uint64_t>(now) - s) & kTimeMask;
            if (d < kForward) {
                starved_.fetch_add(static_cast<std::int64_t>(d), std::memory_order_relaxed);
            }
        }
    }
    [[nodiscard]] std::int64_t starved_ns() const { return starved_.load(std::memory_order_relaxed); }

private:
    static constexpr std::uint64_t kEntry = (std::uint64_t{1} << 32) + 1;
    static constexpr int kTimeBits = 40;
    static constexpr std::uint64_t kTimeMask = (std::uint64_t{1} << kTimeBits) - 1;
    static constexpr std::uint64_t kForward = std::uint64_t{1} << (kTimeBits - 1);
    static std::uint64_t stamp_tag(std::uint32_t tag) {
        return static_cast<std::uint64_t>(tag & 0xFFFFFFU) << kTimeBits;
    }

    alignas(64) std::atomic<std::uint64_t> count_{0};
    std::uint32_t loops_ = 0;
    std::atomic<std::uint64_t> since_{0};
    std::atomic<std::int64_t> starved_{0};
};

class Sweep {
public:
    Sweep(ThreadPool& pool, const SweepUnits& units, int max_active);
    ~Sweep();
    Sweep(const Sweep&) = delete;
    Sweep& operator=(const Sweep&) = delete;

    void start(const SweepJob& job);
    JobTimes wait();
    [[nodiscard]] bool in_flight() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace amiom::host::detail
