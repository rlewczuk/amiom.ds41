// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/event.hpp"
#include "amiom/hostcache/host_cache.hpp"
#include "amiom/hostcache/thp_pool.hpp"
#include "amiom/placement/policy.hpp"
#include "amiom/tensor.hpp"
#include "hostcache/thp_pool.hpp"

namespace amiom::hostcache {

namespace {

using placement::ExpertRef;
using reader::ReadRequest;
using reader::ReadResult;
using reader::Ticket;
using State = HostCache::State;

constexpr std::uint16_t kLayers = 3;
constexpr std::uint16_t kExperts = 8;
constexpr std::uint64_t kMxfp4ExpertBytes = 18'800'640ULL;

std::byte pattern(std::uint64_t offset) { return static_cast<std::byte>((offset / 4096) * 7 + 1); }

HostSlot must(const std::optional<HostSlot>& s) {
    REQUIRE(s.has_value());
    return *s;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
}

ExpertRef ref(int layer, int expert) {
    return {static_cast<std::uint16_t>(layer), static_cast<placement::Expert>(expert)};
}

class FakeReads final : public HostReads {
public:
    struct Submitted {
        Ticket ticket;
        FileRange range;
        std::span<std::byte> dst;
        reader::Priority priority;
        reader::ByteClass cls;
        std::vector<int> cpus;
    };

    FakeReads() = default;
    FakeReads(const FakeReads&) = delete;
    FakeReads& operator=(const FakeReads&) = delete;
    ~FakeReads() override { stop_completer(); }

    Ticket submit(ReadRequest q) override {
        std::unique_lock lock(m_);
        if (refuse_ > 0) {
            --refuse_;
            throw std::invalid_argument("reader submit: range past the file end");
        }
        const Ticket t = next_++;
        submitted_.push_back({t, q.range, q.dst, q.priority, q.cls, affinity()});
        const auto due = std::chrono::steady_clock::now() + delay();
        open_.push_back({t, std::move(q.done), due, q.cls == reader::ByteClass::fill});
        if (q.cls == reader::ByteClass::fill) {
            max_fill_open_ = std::max(max_fill_open_, ++fill_open_);
        }
        cv_.notify_all();
        if (held_ != nullptr && q.dst.data() == held_) {
            entered_ = true;
            cv_.notify_all();
            cv_.wait(lock, [this] { return held_ == nullptr; });
        }
        return t;
    }

    void raise(Ticket t, reader::Priority p) override {
        const std::lock_guard lock(m_);
        raised_.emplace_back(t, p);
    }

    bool cancel(Ticket t) override {
        const std::lock_guard lock(m_);
        cancelled_.push_back(t);
        return true;
    }

    int lanes(reader::Pack) const override { return lanes_.load(); }
    void set_lanes(int n) { lanes_ = n; }

    void complete(
        Ticket t,
        ReadResult::Status status = ReadResult::Status::done,
        std::uint64_t bytes = 0,
        double queue_ms = 0.5,
        double read_ms = 1.5) {
        REQUIRE(try_complete(t, status, bytes, queue_ms, read_ms));
    }

    bool try_complete(
        Ticket t,
        ReadResult::Status status = ReadResult::Status::done,
        std::uint64_t bytes = 0,
        double queue_ms = 0.5,
        double read_ms = 1.5) {
        std::function<void(const ReadResult&)> done;
        Submitted s{};
        {
            const std::lock_guard lock(m_);
            auto it = std::find_if(open_.begin(), open_.end(), [t](const Open& o) { return o.ticket == t; });
            if (it == open_.end()) {
                return false;
            }
            done = take(it);
            s = *std::find_if(submitted_.begin(), submitted_.end(), [t](const auto& x) { return x.ticket == t; });
        }
        run(s, done, status, bytes, queue_ms, read_ms);
        return true;
    }

    void refuse(int n = 1) {
        const std::lock_guard lock(m_);
        refuse_ = n;
    }

    Ticket add(ReadRequest q) { return submit(std::move(q)); }

    void hold(std::byte* dst) {
        const std::lock_guard lock(m_);
        held_ = dst;
        entered_ = false;
    }
    void wait_held() {
        std::unique_lock lock(m_);
        REQUIRE(cv_.wait_for(lock, std::chrono::seconds(5), [this] { return entered_; }));
    }
    void release() {
        const std::lock_guard lock(m_);
        held_ = nullptr;
        cv_.notify_all();
    }
    void wait_submitted(std::size_t n) {
        std::unique_lock lock(m_);
        REQUIRE(cv_.wait_for(lock, std::chrono::seconds(5), [this, n] { return submitted_.size() >= n; }));
    }
    std::size_t max_fill_open() const {
        const std::lock_guard lock(m_);
        return max_fill_open_;
    }

    void start_completer(std::uint32_t seed) {
        {
            const std::lock_guard lock(m_);
            rng_.seed(seed);
            delays_ = true;
            for (Open& o : open_) {
                o.due = std::chrono::steady_clock::now() + delay();
            }
        }
        stop_ = false;
        for (int i = 0; i < 2; ++i) {
            completers_.emplace_back([this] { complete_due(); });
        }
    }

    void stop_completer() {
        {
            const std::lock_guard lock(m_);
            stop_ = true;
            delays_ = false;
            cv_.notify_all();
        }
        for (std::thread& t : completers_) {
            t.join();
        }
        completers_.clear();
    }

    std::vector<Submitted> submitted() const {
        const std::lock_guard lock(m_);
        return submitted_;
    }
    std::vector<std::pair<Ticket, reader::Priority>> raised() const {
        const std::lock_guard lock(m_);
        return raised_;
    }
    std::vector<Ticket> cancelled() const {
        const std::lock_guard lock(m_);
        return cancelled_;
    }
    Ticket last() const {
        const std::lock_guard lock(m_);
        REQUIRE(!submitted_.empty());
        return submitted_.back().ticket;
    }
    std::size_t open() const {
        const std::lock_guard lock(m_);
        return open_.size();
    }

    void settle() {
        for (;;) {
            Ticket t = 0;
            {
                const std::lock_guard lock(m_);
                if (open_.empty()) {
                    return;
                }
                t = open_.front().ticket;
            }
            try_complete(t, ReadResult::Status::cancelled);
        }
    }

private:
    struct Open {
        Ticket ticket;
        std::function<void(const ReadResult&)> done;
        std::chrono::steady_clock::time_point due;
        bool fill;
    };

    static std::vector<int> affinity() {
        cpu_set_t set;
        CPU_ZERO(&set);
        std::vector<int> cpus;
        if (pthread_getaffinity_np(pthread_self(), sizeof set, &set) == 0) {
            for (int c = 0; c < CPU_SETSIZE; ++c) {
                if (CPU_ISSET(c, &set)) {
                    cpus.push_back(c);
                }
            }
        }
        return cpus;
    }

    std::chrono::steady_clock::duration delay() {
        if (!delays_) {
            return {};
        }
        const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng_);
        return std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double, std::milli>(u * u * u));
    }

    std::function<void(const ReadResult&)> take(std::vector<Open>::iterator it) {
        std::function<void(const ReadResult&)> done = std::move(it->done);
        fill_open_ -= it->fill ? 1 : 0;
        open_.erase(it);
        return done;
    }

    static void run(
        const Submitted& s,
        const std::function<void(const ReadResult&)>& done,
        ReadResult::Status status,
        std::uint64_t bytes,
        double queue_ms,
        double read_ms) {
        if (status == ReadResult::Status::done) {
            std::fill(s.dst.begin(), s.dst.end(), pattern(s.range.offset));
        }
        done({s.ticket, status, bytes != 0 ? bytes : s.range.size, queue_ms, read_ms});
    }

    void complete_due() {
        std::unique_lock lock(m_);
        while (!stop_) {
            auto it = std::min_element(
                open_.begin(), open_.end(), [](const Open& a, const Open& b) { return a.due < b.due; });
            if (it == open_.end()) {
                cv_.wait(lock);
                continue;
            }
            if (it->due > std::chrono::steady_clock::now()) {
                const auto due = it->due;
                cv_.wait_until(lock, due);
                continue;
            }
            const Ticket t = it->ticket;
            std::function<void(const ReadResult&)> done = take(it);
            const Submitted s =
                *std::find_if(submitted_.begin(), submitted_.end(), [t](const auto& x) { return x.ticket == t; });
            lock.unlock();
            run(s, done, ReadResult::Status::done, 0, 0.5, 1.5);
            lock.lock();
        }
    }

    mutable std::mutex m_;
    std::condition_variable cv_;
    Ticket next_ = 1;
    int refuse_ = 0;
    std::atomic<int> lanes_{1};
    std::byte* held_ = nullptr;
    bool entered_ = false;
    std::size_t fill_open_ = 0;
    std::size_t max_fill_open_ = 0;
    std::mt19937 rng_;
    bool delays_ = false;
    bool stop_ = false;
    std::vector<std::thread> completers_;
    std::vector<Submitted> submitted_;
    std::vector<Open> open_;
    std::vector<std::pair<Ticket, reader::Priority>> raised_;
    std::vector<Ticket> cancelled_;
};

placement::HostBudget make_budget(
    std::vector<std::uint32_t> slots,
    std::vector<std::uint32_t> floors,
    std::uint16_t layers = kLayers,
    std::uint16_t experts = kExperts,
    std::uint64_t slot_unit = 4096ULL) {
    placement::HostBudget b;
    for (std::size_t c = 0; c < slots.size(); ++c) {
        b.classes.push_back({(c + 1) * slot_unit, slots[c], floors[c]});
    }
    for (std::uint32_t e = 0; e < std::uint32_t{layers} * experts; ++e) {
        b.record_class.push_back(static_cast<std::uint8_t>(std::min<std::size_t>(e / experts, slots.size() - 1)));
    }
    return b;
}

std::vector<FileRange> make_records(const placement::HostBudget& b) {
    std::vector<FileRange> r;
    r.reserve(b.record_class.size());
    for (std::uint32_t e = 0; e < b.record_class.size(); ++e) {
        r.push_back(
            {static_cast<std::uint32_t>(reader::Pack::host),
             std::uint64_t{e} * 12288,
             b.classes[b.record_class[e]].slot_bytes - 96});
    }
    return r;
}

struct Warning {
    std::string code;
    std::string message;
};

struct Fixture {
    explicit Fixture(
        std::vector<std::uint32_t> slots = {6, 4, 4},
        std::vector<std::uint32_t> floors = {1, 1, 1},
        std::uint16_t layers = kLayers,
        std::uint16_t experts = kExperts,
        std::vector<int> fill_cpus = {},
        std::uint64_t slot_unit = 4096ULL) :
        b(make_budget(std::move(slots), std::move(floors), layers, experts, slot_unit)), recs(make_records(b)) {
        HostCacheConfig cfg;
        cfg.layers = layers;
        cfg.experts = experts;
        cfg.register_with_hip = false;
        cfg.fill_cpus = std::move(fill_cpus);
        cfg.warn = [this](std::string_view code, std::string_view message) {
            warnings.push_back({std::string(code), std::string(message)});
        };
        cache = std::make_unique<HostCache>(b, recs, reads, cfg);
    }

    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;

    ~Fixture() {
        reads.release();
        std::atomic<bool> gone{false};
        std::thread settler([this, &gone] {
            while (!gone.load()) {
                reads.settle();
                std::this_thread::yield();
            }
        });
        cache.reset();
        gone = true;
        settler.join();
    }

    placement::HostBudget b;
    std::vector<FileRange> recs;
    std::vector<Warning> warnings;
    FakeReads reads;
    std::unique_ptr<HostCache> cache;

    HostCache& c() { return *cache; }

    HostSlot leased(int layer, int expert) {
        const HostSlot s = must(cache->lease(layer, expert));
        cache->demand(s);
        reads.complete(reads.last());
        return s;
    }
};

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("Decisions::madvise_cold_prefill defaults to false") {
        const placement::Decisions d{};
        CHECK_FALSE(d.madvise_cold_prefill);
    }

    TEST_CASE("align_inward_2m rounds strictly inside [offset, offset + len)") {
        using detail::align_inward_2m;
        constexpr std::size_t k2M = detail::kHugePageSize;

        // Exact 2 MiB-aligned range.
        CHECK(align_inward_2m(0, 2 * k2M) == std::pair<std::size_t, std::size_t>{0, 2 * k2M});
        CHECK(align_inward_2m(k2M, 3 * k2M) == std::pair<std::size_t, std::size_t>{k2M, 3 * k2M});

        // Unaligned ends round inward so 2 MiB huge pages partially outside are untouched.
        CHECK(align_inward_2m(4096, 3 * k2M) == std::pair<std::size_t, std::size_t>{k2M, 2 * k2M});
        CHECK(align_inward_2m(k2M, 2 * k2M - 1) == std::pair<std::size_t, std::size_t>{k2M, k2M});
        CHECK(align_inward_2m(1, 2 * k2M - 2) == std::pair<std::size_t, std::size_t>{0, 0});
        CHECK(align_inward_2m(k2M - 1, k2M + 1) == std::pair<std::size_t, std::size_t>{k2M, k2M});

        // MXFP4 consecutive 18,800,640 B slots cover interior 16 MiB without splitting boundary PMDs.
        CHECK(align_inward_2m(0, kMxfp4ExpertBytes) == std::pair<std::size_t, std::size_t>{0, 8 * k2M});
        CHECK(
            align_inward_2m(kMxfp4ExpertBytes, kMxfp4ExpertBytes) ==
            std::pair<std::size_t, std::size_t>{9 * k2M, 8 * k2M});

        // Empty or sub-2 MiB ranges return {0, 0}.
        CHECK(align_inward_2m(0, 0) == std::pair<std::size_t, std::size_t>{0, 0});
        CHECK(align_inward_2m(0, k2M - 1) == std::pair<std::size_t, std::size_t>{0, 0});
        CHECK(align_inward_2m(k2M, 0) == std::pair<std::size_t, std::size_t>{0, 0});
    }

    TEST_CASE("parse_smaps_anon_huge handles exact, split, merged, and disjoint VMAs") {
        using detail::parse_smaps_anon_huge;

        const char* sample =
            "7f0000000000-7f0000200000 rw-p 00000000 00:00 0\n"
            "Size:               2048 kB\n"
            "AnonHugePages:      2048 kB\n"
            "7f0000200000-7f0000600000 rw-p 00000000 00:00 0\n"
            "Size:               4096 kB\n"
            "AnonHugePages:      2048 kB\n"
            "7f0000600000-7f0000a00000 rw-p 00000000 00:00 0\n"
            "Size:               4096 kB\n"
            "AnonHugePages:      4096 kB\n"
            "7f0001000000-7f0001400000 rw-p 00000000 00:00 0\n"
            "Size:               4096 kB\n"
            "AnonHugePages:      4096 kB\n";

        {
            std::istringstream in(sample);
            CHECK(parse_smaps_anon_huge(in, 0x7f0000000000ULL, 0x7f0000200000ULL) == (2ULL << 20));
        }
        {
            std::istringstream in(sample);
            CHECK(parse_smaps_anon_huge(in, 0x7f0000000000ULL, 0x7f0000a00000ULL) == (8ULL << 20));
        }
        {
            std::istringstream in(sample);
            CHECK(parse_smaps_anon_huge(in, 0x7f0000600000ULL, 0x7f0000800000ULL) == (2ULL << 20));
        }
        {
            std::istringstream in(sample);
            CHECK(parse_smaps_anon_huge(in, 0x7f0000a00000ULL, 0x7f0001000000ULL) == 0);
        }
        {
            std::istringstream in(sample);
            CHECK(parse_smaps_anon_huge(in, 0x7f0000000000ULL, 0x7f0000000000ULL) == 0);
        }
    }

    TEST_CASE("ThpPinnedPool collapse_region retries transient EAGAIN, EBUSY, and ENOMEM with capped backoff") {
        std::array<std::byte, 3 * detail::kPageSize> buf{};
        std::vector<std::chrono::milliseconds> sleeps;
        int call_idx = 0;

        // Chunk 0: EAGAIN -> ok
        // Chunk 1: EBUSY -> ENOMEM -> ok
        // Chunk 2: ENOMEM -> ENOMEM -> ENOMEM -> ok
        const std::vector<int> responses = {
            EAGAIN,
            0,
            EBUSY,
            ENOMEM,
            0,
            ENOMEM,
            ENOMEM,
            ENOMEM,
            0,
        };
        const detail::CollapseRetryPolicy policy{
            .max_transient_retries = 4,
            .initial_backoff = std::chrono::milliseconds{50},
            .max_backoff = std::chrono::milliseconds{150},
        };

        const detail::CollapseResult res = detail::collapse_region(
            buf.data(),
            buf.size(),
            detail::kPageSize,
            [&](void* addr, std::size_t len) -> int {
                REQUIRE(len == detail::kPageSize);
                REQUIRE(addr >= buf.data());
                REQUIRE(addr < buf.data() + buf.size());
                REQUIRE(call_idx < static_cast<int>(responses.size()));
                return responses[static_cast<std::size_t>(call_idx++)];
            },
            [&](std::chrono::milliseconds d) { sleeps.push_back(d); },
            policy);

        CHECK(res.chunks_ok == 3);
        CHECK(res.chunks_failed == 0);
        CHECK(call_idx == static_cast<int>(responses.size()));
        const std::vector<std::chrono::milliseconds> expected_sleeps = {
            std::chrono::milliseconds{50},
            std::chrono::milliseconds{50},
            std::chrono::milliseconds{100},
            std::chrono::milliseconds{50},
            std::chrono::milliseconds{100},
            std::chrono::milliseconds{150},
        };
        CHECK(sleeps == expected_sleeps);
    }

    TEST_CASE("ThpPinnedPool collapse_region retries EINTR without sleeping or consuming retry budget") {
        std::array<std::byte, detail::kPageSize> buf{};
        std::vector<std::chrono::milliseconds> sleeps;
        int call_idx = 0;

        const std::vector<int> responses = {EINTR, EINTR, ENOMEM, EINTR, 0};
        const detail::CollapseRetryPolicy policy{
            .max_transient_retries = 1,
            .initial_backoff = std::chrono::milliseconds{50},
            .max_backoff = std::chrono::milliseconds{200},
        };

        const detail::CollapseResult res = detail::collapse_region(
            buf.data(),
            buf.size(),
            detail::kPageSize,
            [&](void*, std::size_t) -> int { return responses[static_cast<std::size_t>(call_idx++)]; },
            [&](std::chrono::milliseconds d) { sleeps.push_back(d); },
            policy);

        CHECK(res.chunks_ok == 1);
        CHECK(res.chunks_failed == 0);
        CHECK(call_idx == static_cast<int>(responses.size()));
        CHECK(sleeps == std::vector<std::chrono::milliseconds>{std::chrono::milliseconds{50}});
    }

    TEST_CASE("ThpPinnedPool collapse_region fails cleanly on permanent errno or exhausted retry budget") {
        std::array<std::byte, 2 * detail::kPageSize> buf{};
        std::vector<std::chrono::milliseconds> sleeps;
        int calls = 0;

        // Chunk 0: permanent EINVAL -> fails immediately with zero sleeps.
        // Chunk 1: persistent ENOMEM -> fails after max_transient_retries (2) sleeps, no infinite spin.
        const detail::CollapseRetryPolicy policy{
            .max_transient_retries = 2,
            .initial_backoff = std::chrono::milliseconds{50},
            .max_backoff = std::chrono::milliseconds{500},
        };

        const detail::CollapseResult res = detail::collapse_region(
            buf.data(),
            buf.size(),
            detail::kPageSize,
            [&](void* addr, std::size_t) -> int {
                ++calls;
                return (addr == buf.data()) ? EINVAL : ENOMEM;
            },
            [&](std::chrono::milliseconds d) { sleeps.push_back(d); },
            policy);

        CHECK(res.chunks_ok == 0);
        CHECK(res.chunks_failed == 2);
        CHECK(calls == 1 + 3);  // 1 call for EINVAL + (1 initial + 2 retries) for ENOMEM
        CHECK(
            sleeps ==
            std::vector<std::chrono::milliseconds>{std::chrono::milliseconds{50}, std::chrono::milliseconds{100}});

        // require_full_thp validation throws on any permanent collapse failure or sub-100% huge pages.
        CHECK_THROWS_AS(detail::validate_full_thp(4ULL << 20, 4ULL << 20, res.chunks_failed), std::runtime_error);
        CHECK_THROWS_AS(detail::validate_full_thp(4ULL << 20, 2ULL << 20, 0), std::runtime_error);
        CHECK_NOTHROW(detail::validate_full_thp(4ULL << 20, 4ULL << 20, 0));
    }

    TEST_CASE("ThpPinnedPool zero-byte config is an empty safe no-op") {
        ThpPoolConfig cfg;
        cfg.bytes = 0;
        cfg.register_with_hip = false;
        ThpPinnedPool pool(cfg);
        CHECK(pool.data() == nullptr);  // NOLINT(bugprone-use-after-move) -- testing moved-from invariant
        CHECK(pool.bytes() == 0);       // NOLINT(bugprone-use-after-move) -- testing moved-from invariant
        CHECK_FALSE(pool.hip_registered());
        CHECK(pool.pre_register_anon_huge_bytes() == 0);
        CHECK(pool.collapse_chunks_ok() == 0);
        CHECK(pool.collapse_chunks_failed() == 0);
        CHECK(pool.verify_anon_huge_pages() == ThpPoolStats{0, 0, 0, 0});
        CHECK(pool.madvise_cold(0, 0));
        CHECK(pool.madvise_cold_calls() == 0);
        CHECK_FALSE(pool.madvise_cold(0, 4096));
    }

    TEST_CASE("ThpPinnedPool rejects invalid collapse_chunk_bytes") {
        ThpPoolConfig cfg;
        cfg.bytes = 4ULL << 20;
        cfg.register_with_hip = false;

        cfg.collapse_chunk_bytes = 0;
        CHECK_THROWS_AS((void)ThpPinnedPool(cfg), std::invalid_argument);

        cfg.collapse_chunk_bytes = 4096;  // Not a multiple of 2 MiB.
        CHECK_THROWS_AS((void)ThpPinnedPool(cfg), std::invalid_argument);
    }

    TEST_CASE("ThpPinnedPool allocates 2 MiB-aligned THP region without HIP and supports MADV_COLD") {
        ThpPoolConfig cfg;
        cfg.bytes = (5ULL << 20) + 12345;       // Rounds up to 6 MiB.
        cfg.collapse_chunk_bytes = 2ULL << 20;  // 3 collapse chunks.
        cfg.register_with_hip = false;
        cfg.touch_threads = 4;

        ThpPinnedPool pool(cfg);
        REQUIRE(pool.data() != nullptr);
        CHECK(pool.bytes() == (6ULL << 20));
        CHECK(reinterpret_cast<std::uintptr_t>(pool.data()) % detail::kHugePageSize == 0);
        CHECK_FALSE(pool.hip_registered());
        CHECK(pool.collapse_chunks_ok() == 3);
        CHECK(pool.collapse_chunks_failed() == 0);

        const ThpPoolStats stats = pool.verify_anon_huge_pages();
        CHECK(stats.mapped_bytes == (6ULL << 20));
        CHECK(stats.collapse_chunks_ok == 3);
        CHECK(stats.collapse_chunks_failed == 0);
        CHECK(stats.anon_huge_bytes >= stats.mapped_bytes * 95 / 100);
        CHECK(pool.pre_register_anon_huge_bytes() >= stats.mapped_bytes * 95 / 100);

        std::memset(pool.data(), 0x5A, 4096);
        std::memset(pool.data() + pool.bytes() - 4096, 0xA5, 4096);
        CHECK(pool.data()[0] == std::byte{0x5A});
        CHECK(pool.data()[pool.bytes() - 1] == std::byte{0xA5});

        CHECK(pool.madvise_cold(0, 0));
        CHECK(pool.madvise_cold_calls() == 0);

        // Sub-2 MiB ranges are a safe no-op that never split 2 MiB THPs.
        CHECK(pool.madvise_cold(100, 12288));
        CHECK(pool.madvise_cold_calls() == 0);
        CHECK(pool.madvise_cold_bytes() == 0);
        CHECK(pool.verify_anon_huge_pages().anon_huge_bytes >= stats.mapped_bytes * 95 / 100);

        // Unaligned range covering [2 MiB, 4 MiB) rounds inward to [2 MiB, 4 MiB) without splitting THPs.
        CHECK(pool.madvise_cold(4096, (4ULL << 20) + 4096));
        CHECK(pool.madvise_cold_calls() == 1);
        CHECK(pool.madvise_cold_bytes() == detail::kHugePageSize);
        CHECK(pool.verify_anon_huge_pages().anon_huge_bytes >= stats.mapped_bytes * 95 / 100);

        CHECK_FALSE(pool.madvise_cold(pool.bytes(), 4096));
        CHECK(pool.madvise_cold_calls() == 1);

        // Consecutive non-2 MiB-aligned MXFP4 slots (18,800,640 B) advise interior 2 MiB pages with zero PMD splits.
        {
            ThpPoolConfig mxfp4_cfg;
            mxfp4_cfg.bytes = 2 * kMxfp4ExpertBytes;  // rounds to 38 MiB
            mxfp4_cfg.collapse_chunk_bytes = 1ULL << 30;
            mxfp4_cfg.register_with_hip = false;
            mxfp4_cfg.touch_threads = 4;
            ThpPinnedPool mxfp4_pool(mxfp4_cfg);
            const std::size_t before_huge = mxfp4_pool.verify_anon_huge_pages().anon_huge_bytes;
            CHECK(before_huge >= (mxfp4_pool.bytes() * 95) / 100);

            // Slot 0: [0, 18,800,640) -> inward [0, 16 MiB) = 16 MiB.
            // Slot 1: [18,800,640, 37,601,280) -> inward [18 MiB, 34 MiB) = 16 MiB.
            CHECK(mxfp4_pool.madvise_cold(0, kMxfp4ExpertBytes));
            CHECK(mxfp4_pool.madvise_cold(kMxfp4ExpertBytes, kMxfp4ExpertBytes));
            CHECK(mxfp4_pool.madvise_cold_calls() == 2);
            CHECK(mxfp4_pool.madvise_cold_bytes() == (32ULL << 20));
            const ThpPoolStats after_stats = mxfp4_pool.verify_anon_huge_pages();
            CHECK(after_stats.anon_huge_bytes >= (after_stats.mapped_bytes * 95) / 100);
        }

        std::byte* const orig_ptr = pool.data();
        const std::size_t orig_bytes = pool.bytes();
        ThpPinnedPool moved(std::move(pool));
        CHECK(moved.data() == orig_ptr);
        CHECK(moved.bytes() == orig_bytes);
        CHECK(pool.data() == nullptr);  // NOLINT(bugprone-use-after-move) -- testing moved-from invariant
        CHECK(pool.bytes() == 0);       // NOLINT(bugprone-use-after-move) -- testing moved-from invariant
    }

    TEST_CASE("HostCache Size Class validation rejects malformed MXFP4 and multi-class configs") {
        FakeReads reads;
        HostCacheConfig cfg;
        cfg.layers = 2;
        cfg.experts = 4;
        cfg.register_with_hip = false;

        // Empty classes.
        {
            placement::HostBudget b;
            std::vector<FileRange> recs(8, {1, 0, 4096});
            CHECK_THROWS_AS((void)HostCache(b, recs, reads, cfg), std::invalid_argument);
        }
        // Non-4 KiB slot_bytes.
        {
            placement::HostBudget b;
            b.classes = {{4100, 2, 1}};
            b.record_class.assign(8, 0);
            std::vector<FileRange> recs(8, {1, 0, 4096});
            CHECK_THROWS_AS((void)HostCache(b, recs, reads, cfg), std::invalid_argument);
        }
        // Non-ascending classes.
        {
            placement::HostBudget b;
            b.classes = {{8192, 2, 1}, {8192, 2, 1}};
            b.record_class.assign(8, 0);
            std::vector<FileRange> recs(8, {1, 0, 4096});
            CHECK_THROWS_AS((void)HostCache(b, recs, reads, cfg), std::invalid_argument);
        }
        // reserve_floor > slots.
        {
            placement::HostBudget b;
            b.classes = {{4096, 2, 3}};
            b.record_class.assign(8, 0);
            std::vector<FileRange> recs(8, {1, 0, 4096});
            CHECK_THROWS_AS((void)HostCache(b, recs, reads, cfg), std::invalid_argument);
        }
        // Record class out of range.
        {
            placement::HostBudget b;
            b.classes = {{4096, 2, 1}};
            b.record_class.assign(8, 0);
            b.record_class[3] = 1;
            std::vector<FileRange> recs(8, {1, 0, 4096});
            CHECK_THROWS_AS((void)HostCache(b, recs, reads, cfg), std::invalid_argument);
        }
        // Record larger than class slot.
        {
            placement::HostBudget b;
            b.classes = {{4096, 2, 1}};
            b.record_class.assign(8, 0);
            std::vector<FileRange> recs(8, {1, 0, 4096});
            recs[0].size = 4097;
            CHECK_THROWS_AS((void)HostCache(b, recs, reads, cfg), std::invalid_argument);
        }
        // Stacked 3-slice: sum of slices exceeds slot_bytes, empty slice, or mixed packs.
        {
            placement::HostBudget b;
            b.classes = {{8192, 2, 1}};
            b.record_class.assign(8, 0);
            const std::uint32_t coded0 = reader::file_id(reader::Pack::coded, 0);
            const std::uint32_t host0 = reader::file_id(reader::Pack::host, 0);
            std::vector<std::array<FileRange, 3>> recs(
                8, {{{coded0, 0, 2000}, {coded0, 2000, 2000}, {coded0, 4000, 2000}}});
            recs[0][2].size = 5000;  // 9000 > 8192
            CHECK_THROWS_AS((void)HostCache(b, recs, reads, cfg), std::invalid_argument);

            recs[0][2].size = 0;  // empty slice
            CHECK_THROWS_AS((void)HostCache(b, recs, reads, cfg), std::invalid_argument);

            recs[0][2] = {host0, 4000, 2000};  // mixed pack
            CHECK_THROWS_AS((void)HostCache(b, recs, reads, cfg), std::invalid_argument);

            // Stacked 3-slice sum overflow (would wrap past slot_bytes without overflow check).
            recs[0] = {{
                {coded0, 0, std::numeric_limits<std::uint64_t>::max() - 1000},
                {coded0, 0, 2000},
                {coded0, 0, 1000},
            }};
            CHECK_THROWS_AS((void)HostCache(b, recs, reads, cfg), std::invalid_argument);
        }
        // More than 255 size classes.
        {
            placement::HostBudget b;
            for (std::size_t i = 0; i < 256; ++i) {
                b.classes.push_back({(i + 1) * 4096ULL, 0, 0});
            }
            b.record_class.assign(8, 0);
            std::vector<FileRange> recs(8, {1, 0, 4096});
            CHECK_THROWS_AS((void)HostCache(b, recs, reads, cfg), std::invalid_argument);
        }
        // Per-class slot_bytes * slots overflow.
        {
            placement::HostBudget b;
            b.classes = {{(1ULL << 60), 32, 0}};
            b.record_class.assign(8, 0);
            std::vector<FileRange> recs(8, {1, 0, 4096});
            CHECK_THROWS_AS((void)HostCache(b, recs, reads, cfg), std::invalid_argument);
        }
        // Cumulative region_bytes overflow across classes.
        {
            placement::HostBudget b;
            b.classes = {{(1ULL << 61), 4, 0}, {(1ULL << 62), 4, 0}};
            b.record_class.assign(8, 0);
            std::vector<FileRange> recs(8, {1, 0, 4096});
            CHECK_THROWS_AS((void)HostCache(b, recs, reads, cfg), std::invalid_argument);
        }
        // Total slot count reaching kNone (UINT32_MAX) or overflowing uint32_t across classes.
        {
            placement::HostBudget b;
            b.classes = {{4096, 1U << 31, 0}, {8192, (1U << 31) - 1U, 0}};
            b.record_class.assign(8, 0);
            std::vector<FileRange> recs(8, {1, 0, 4096});
            CHECK_THROWS_AS((void)HostCache(b, recs, reads, cfg), std::invalid_argument);

            b.classes[1].slots = 1U << 31;
            CHECK_THROWS_AS((void)HostCache(b, recs, reads, cfg), std::invalid_argument);
        }
        // Single-record size exceeding uint32_t limit or wrapping round_up_4k.
        {
            placement::HostBudget b;
            b.classes = {{1ULL << 34, 0, 0}};
            b.record_class.assign(8, 0);
            std::vector<FileRange> recs(8, {1, 0, 4096});
            recs[0].size = std::uint64_t{std::numeric_limits<std::uint32_t>::max()} + 1ULL;
            CHECK_THROWS_AS((void)HostCache(b, recs, reads, cfg), std::invalid_argument);

            recs[0].size = std::numeric_limits<std::uint64_t>::max() - 100;
            CHECK_THROWS_AS((void)HostCache(b, recs, reads, cfg), std::invalid_argument);
        }
    }

    TEST_CASE("HostCache partitions uniform MXFP4 (18,800,640 B) and 7-quant UD-IQ3_XXS stacked budgets") {
        // Uniform MXFP4 single Size Class: 18,800,640 B/slot.
        {
            FakeReads reads;
            placement::HostBudget b;
            b.classes = {{kMxfp4ExpertBytes, 2, 1}};
            b.record_class.assign(4, 0);
            std::vector<FileRange> recs;
            recs.reserve(4);
            for (std::uint32_t e = 0; e < 4; ++e) {
                recs.push_back(
                    {static_cast<std::uint32_t>(reader::Pack::host), e * kMxfp4ExpertBytes, kMxfp4ExpertBytes});
            }
            HostCacheConfig cfg;
            cfg.layers = 1;
            cfg.experts = 4;
            cfg.register_with_hip = false;
            HostCache hc(b, recs, reads, cfg);

            CHECK(hc.pool().bytes() >= 2 * kMxfp4ExpertBytes);
            CHECK(hc.pool().bytes() % detail::kHugePageSize == 0);

            const HostSlot s0 = must(hc.lease(0, 0));
            const HostSlot s1 = must(hc.lease(0, 1));
            CHECK(s0.cls == 0);
            CHECK(s0.index == 0);
            CHECK(s1.cls == 0);
            CHECK(s1.index == 1);
            CHECK(static_cast<std::size_t>(s1.data - s0.data) == kMxfp4ExpertBytes);
            CHECK_FALSE(hc.lease(0, 2).has_value());
        }

        // 7-quant UD-IQ3_XXS multi-class stacked 3-slice layout across shards of Pack::coded.
        {
            FakeReads reads;
            placement::HostBudget b;
            b.classes = {{8192, 2, 1}, {12288, 2, 1}, {16384, 2, 1}};
            // 3 layers x 2 experts: layer L in class L.
            b.record_class = {0, 0, 1, 1, 2, 2};
            const std::uint32_t shard0 = reader::file_id(reader::Pack::coded, 0);
            const std::uint32_t shard1 = reader::file_id(reader::Pack::coded, 1);
            std::vector<std::array<FileRange, 3>> recs = {
                {{{shard0, 100, 2500}, {shard0, 2600, 2500}, {shard1, 300, 3000}}},  // sum=8000 <= 8192
                {{{shard0, 8200, 2500}, {shard0, 10700, 2500}, {shard1, 3300, 3000}}},
                {{{shard0, 20000, 4000}, {shard1, 10000, 4000}, {shard1, 14000, 4000}}},  // sum=12000 <= 12288
                {{{shard0, 24000, 4000}, {shard1, 18000, 4000}, {shard1, 22000, 4000}}},
                {{{shard0, 40000, 5000}, {shard0, 45000, 5000}, {shard1, 30000, 6000}}},  // sum=16000 <= 16384
                {{{shard0, 50000, 5000}, {shard0, 55000, 5000}, {shard1, 36000, 6000}}},
            };
            HostCacheConfig cfg;
            cfg.layers = 3;
            cfg.experts = 2;
            cfg.register_with_hip = false;
            HostCache hc(b, recs, reads, cfg);

            const HostSlot c0 = must(hc.lease(0, 0));
            const HostSlot c1 = must(hc.lease(1, 0));
            const HostSlot c2 = must(hc.lease(2, 0));
            CHECK(c0.cls == 0);
            CHECK(c1.cls == 1);
            CHECK(c2.cls == 2);
            CHECK(static_cast<std::size_t>(c1.data - c0.data) == 2 * 8192ULL);
            CHECK(static_cast<std::size_t>(c2.data - c1.data) == 2 * 12288ULL);

            // Demand submits 3 contiguous slice reads; landed flips true only after all 3 complete.
            hc.demand(c0);
            const auto subs = reads.submitted();
            REQUIRE(subs.size() == 3);
            CHECK(subs[0].dst.data() == c0.data);
            CHECK(subs[0].dst.size() == 2500);
            CHECK(subs[1].dst.data() == c0.data + 2500);
            CHECK(subs[1].dst.size() == 2500);
            CHECK(subs[2].dst.data() == c0.data + 5000);
            CHECK(subs[2].dst.size() == 3000);

            reads.complete(subs[0].ticket);
            CHECK_FALSE(hc.landed(c0).load(std::memory_order_acquire));
            reads.complete(subs[1].ticket);
            CHECK_FALSE(hc.landed(c0).load(std::memory_order_acquire));
            reads.complete(subs[2].ticket);
            CHECK(hc.landed(c0).load(std::memory_order_acquire));
            CHECK_FALSE(hc.failed(c0));

            // wave_reads returns 3 coordinated ReadRequests; failure of 1 slice marks failed(slot).
            auto wqs = hc.wave_reads(c0, 0, 1);
            CHECK_FALSE(hc.landed(c0).load(std::memory_order_acquire));
            const Ticket t0 = reads.add(std::move(wqs[0]));
            const Ticket t1 = reads.add(std::move(wqs[1]));
            const Ticket t2 = reads.add(std::move(wqs[2]));
            reads.complete(t0);
            reads.complete(t1, ReadResult::Status::failed);
            CHECK_FALSE(hc.landed(c0).load(std::memory_order_acquire));
            reads.complete(t2);
            CHECK(hc.landed(c0).load(std::memory_order_acquire));
            CHECK(hc.failed(c0));
        }
    }

    TEST_CASE("HostCache Reserve reuse order, touch, wave_read, end_waves, and pin/unpin") {
        // 3 slots in class 0 (layer 0), floor 1.
        Fixture f({3, 2, 2}, {1, 1, 1});
        HostCache& hc = f.c();

        // Set heat so expert 0 < expert 1 < expert 2.
        std::vector<float> heat(static_cast<std::size_t>(kLayers) * static_cast<std::size_t>(kExperts), 10.0f);
        heat[0] = 1.0f;
        heat[1] = 2.0f;
        heat[2] = 3.0f;
        hc.set_heat(heat);

        // Tier 1: never_used slots 0, 1, 2 in order.
        const HostSlot s0 = f.leased(0, 0);
        const HostSlot s1 = f.leased(0, 1);
        const HostSlot s2 = f.leased(0, 2);
        CHECK(s0.index == 0);
        CHECK(s1.index == 1);
        CHECK(s2.index == 2);
        CHECK(hc.state(s0) == State::transient);
        CHECK(hc.find(0, 0) == s0);
        CHECK(hc.landed(s0).load(std::memory_order_acquire));
        CHECK(s0.data[0] == pattern(f.recs[0].offset));
        CHECK_FALSE(hc.lease(0, 3).has_value());

        // Single-record wave_read + end_waves remaps s2 from (0,2) to (0,4) and marks all transients computed.
        {
            auto wq = hc.wave_read(s2, 0, 4);
            CHECK_FALSE(hc.landed(s2).load(std::memory_order_acquire));
            const Ticket wt = f.reads.add(std::move(wq));
            f.reads.complete(wt);
            CHECK(hc.landed(s2).load(std::memory_order_acquire));
            const std::array<std::pair<HostSlot, ExpertRef>, 1> remap{{{s2, ref(0, 4)}}};
            hc.end_waves(remap);
            CHECK_FALSE(hc.find(0, 2).has_value());
            CHECK(hc.find(0, 4) == s2);
        }

        // Pin s0 (coldest transient) so Tier 3 skips s0 and reuses s1 (next coldest computed transient).
        hc.pin(s0);
        CHECK((hc.flags(s0) & HostCache::pinned) != 0);
        CHECK_THROWS_AS(hc.pin(s0), std::logic_error);

        const HostSlot s_reuse = must(hc.lease(0, 5));
        CHECK(s_reuse == s1);
        CHECK_FALSE(hc.find(0, 1).has_value());
        CHECK(hc.find(0, 5) == s1);

        // Unpin s0 and lease again -> now s0 (coldest computed transient) is reused.
        hc.unpin(s0);
        CHECK((hc.flags(s0) & HostCache::pinned) == 0);
        CHECK_THROWS_AS(hc.unpin(s0), std::logic_error);
        const HostSlot s_reuse2 = must(hc.lease(0, 6));
        CHECK(s_reuse2 == s0);

        // Pinning a never-used slot throws std::logic_error.
        const HostSlot never_used{1, 0, nullptr};
        CHECK_THROWS_AS(hc.pin(never_used), std::logic_error);
    }

    TEST_CASE("HostCache Reserve reuse order: never_used -> freed FIFO -> lingering FIFO -> computed transient") {
        // Class 0 has 6 slots, floor 1.
        Fixture f({6, 2, 2}, {1, 1, 1});
        HostCache& hc = f.c();

        // Populate never_used slots 0..3: two lingering (s0, s1) and two freed (s2, s3).
        const HostSlot s0 = f.leased(0, 0);
        const HostSlot s1 = f.leased(0, 1);
        const HostSlot s2 = must(hc.stream_slot(0));
        const HostSlot s3 = must(hc.stream_slot(0));
        CHECK(s0.index == 0);
        CHECK(s1.index == 1);
        CHECK(s2.index == 2);
        CHECK(s3.index == 3);

        const std::array<HostSlot, 2> free_23{s2, s3};
        hc.end_stream(free_23, false);  // freed FIFO: [s2, s3]
        {
            placement::Decisions d;
            d.release = {ref(0, 0), ref(0, 1)};
            hc.apply(d);  // lingering FIFO: [s0, s1]
        }

        // Tier 1 (never_used) takes precedence over freed and lingering.
        const HostSlot s4 = f.leased(0, 2);
        const HostSlot s5 = must(hc.stream_slot(0));
        CHECK(s4.index == 4);
        CHECK(s5.index == 5);
        const std::array<HostSlot, 1> free_5{s5};
        hc.end_stream(free_5, false);  // freed FIFO: [s2, s3, s5]
        hc.end_waves({});              // s4 is now a computed transient

        // Pin head of freed (s2) and head of lingering (s0); first_unpinned must skip both.
        hc.pin(s2);
        hc.pin(s0);

        // Tier 2a (freed FIFO skipping pinned s2): s3 then s5.
        const HostSlot g0 = must(hc.stream_slot(0));
        const HostSlot g1 = must(hc.stream_slot(0));
        CHECK(g0 == s3);
        CHECK(g1 == s5);

        // Tier 2b (lingering FIFO skipping pinned s0): s1 before computed transient s4.
        const HostSlot g2 = must(hc.stream_slot(0));
        CHECK(g2 == s1);
        CHECK_FALSE(hc.find(0, 1).has_value());
        CHECK(hc.find(0, 0) == s0);  // pinned lingering slot preserved

        // Tier 3 (computed transient): s4, then Reserve is exhausted because s2 and s0 are pinned.
        const HostSlot g3 = must(hc.stream_slot(0));
        CHECK(g3 == s4);
        CHECK_FALSE(hc.find(0, 2).has_value());
        CHECK_FALSE(hc.stream_slot(0).has_value());

        // Unpinning s2 and s0 restores Tier 2a (s2 from freed) before Tier 2b (s0 from lingering).
        hc.unpin(s2);
        hc.unpin(s0);
        const HostSlot g4 = must(hc.stream_slot(0));
        const HostSlot g5 = must(hc.stream_slot(0));
        CHECK(g4 == s2);
        CHECK(g5 == s0);
        CHECK_FALSE(hc.find(0, 0).has_value());

        // Verify pinned_free accounting gates prefetch at free_unpinned >= floor + 1 (= 2).
        const std::array<HostSlot, 2> ret_two{g0, g1};
        hc.end_stream(ret_two, false);  // k.free == 2, k.pinned_free == 0
        hc.pin(g0);                     // k.free == 2, k.pinned_free == 1 -> free_unpinned == 1 < floor + 1
        {
            placement::Decisions d;
            d.prefetch = {{placement::kFirstPrefetchId + 0, 0, 6}};
            hc.apply(d);
        }
        const auto res_rejected = hc.commit_loads();
        REQUIRE(res_rejected.size() == 1);
        CHECK(res_rejected[0].status == placement::Result::Status::cancelled);
        CHECK_FALSE(hc.find(0, 6).has_value());

        hc.unpin(g0);  // free_unpinned == 2 >= floor + 1 -> prefetch succeeds
        {
            placement::Decisions d;
            d.prefetch = {{placement::kFirstPrefetchId + 1, 0, 6}};
            hc.apply(d);
        }
        CHECK(hc.find(0, 6).has_value());
        f.reads.complete(f.reads.last());
        const auto res_ok = hc.commit_loads();
        REQUIRE(res_ok.size() == 1);
        CHECK(res_ok[0].status == placement::Result::Status::done);

        const std::array<HostSlot, 4> cleanup{g2, g3, g4, g5};
        hc.end_stream(cleanup, false);
    }

    TEST_CASE("HostCache Stream Slot isolation preserves residents and invokes madvise_cold") {
        // Class 0 has 3 slots of 2 MiB each, floor 1, so madvise_cold issues real 2 MiB-aligned MADV_COLD calls.
        Fixture f({3, 1, 1}, {1, 1, 1}, kLayers, kExperts, {}, detail::kHugePageSize);
        HostCache& hc = f.c();

        const HostSlot st0 = must(hc.stream_slot(0));
        CHECK(hc.state(st0) == State::transient);
        const HostSlot st1 = must(hc.stream_slot(0));
        const HostSlot st2 = must(hc.stream_slot(0));
        CHECK_FALSE(hc.stream_slot(0).has_value());

        // end_stream with madvise_cold_pages = true calls madvise_cold on each returned slot without splitting THPs.
        const std::uint64_t before_calls = hc.pool().madvise_cold_calls();
        const std::uint64_t before_bytes = hc.pool().madvise_cold_bytes();
        const std::array<HostSlot, 2> to_end{st0, st1};
        hc.end_stream(to_end, true);
        CHECK(hc.state(st0) == State::free);
        CHECK(hc.state(st1) == State::free);
        CHECK(hc.pool().madvise_cold_calls() == before_calls + 2);
        CHECK(hc.pool().madvise_cold_bytes() == before_bytes + 2 * f.b.classes[0].slot_bytes);
        CHECK(hc.pool().verify_anon_huge_pages().anon_huge_bytes >= (hc.pool().bytes() * 95) / 100);

        // end_stream with madvise_cold_pages = false skips madvise_cold.
        const std::array<HostSlot, 1> to_end2{st2};
        hc.end_stream(to_end2, false);
        CHECK(hc.state(st2) == State::free);
        CHECK(hc.pool().madvise_cold_calls() == before_calls + 2);

        // madvise_cold_transient({}) advises all active transient and stream slots.
        const HostSlot tr = f.leased(0, 0);
        const HostSlot st3 = must(hc.stream_slot(0));
        const std::uint32_t advised = hc.madvise_cold_transient();
        CHECK(advised == 2);
        CHECK(hc.pool().madvise_cold_calls() == before_calls + 4);
        CHECK(hc.state(tr) == State::transient);
        CHECK(hc.pool().verify_anon_huge_pages().anon_huge_bytes >= (hc.pool().bytes() * 95) / 100);
        const std::array<HostSlot, 1> cleanup_stream{st3};
        hc.end_stream(cleanup_stream, false);

        // Duplicate or non-stream slot in end_stream throws std::logic_error.
        const std::array<HostSlot, 1> bad_stream{tr};
        CHECK_THROWS_AS(hc.end_stream(bad_stream, true), std::logic_error);
        CHECK_THROWS_AS((void)hc.stream_slot(99), std::invalid_argument);
    }

    TEST_CASE(
        "HostCache madvise_cold_transient validates explicit spans and rejects non-transient or duplicate slots") {
        // Class 0: 5 slots of 2 MiB each, floor 1.
        Fixture f({5, 1, 1}, {1, 1, 1}, kLayers, kExperts, {}, detail::kHugePageSize);
        HostCache& hc = f.c();

        const HostSlot res = must(hc.lease_for_demotion(0, 0));
        hc.commit_demotion(res, true);
        const HostSlot loading = must(hc.lease_for_demotion(0, 1));
        const HostSlot tr = f.leased(0, 2);
        const HostSlot st = must(hc.stream_slot(0));
        const HostSlot free_slot = must(hc.stream_slot(0));
        const std::array<HostSlot, 1> end_free{free_slot};
        hc.end_stream(end_free, false);

        // Valid explicit span with transient + stream slot succeeds.
        const std::uint64_t calls0 = hc.pool().madvise_cold_calls();
        const std::uint64_t bytes0 = hc.pool().madvise_cold_bytes();
        const std::array<HostSlot, 2> valid_span{tr, st};
        CHECK(hc.madvise_cold_transient(valid_span) == 2);
        CHECK(hc.pool().madvise_cold_calls() == calls0 + 2);
        CHECK(hc.pool().madvise_cold_bytes() == bytes0 + 2 * detail::kHugePageSize);

        // Non-transient slots (resident, loading, free) and duplicates are rejected with zero side effects.
        const std::uint64_t calls_before_err = hc.pool().madvise_cold_calls();
        const std::array<HostSlot, 2> with_resident{tr, res};
        const std::array<HostSlot, 2> with_loading{tr, loading};
        const std::array<HostSlot, 2> with_free{tr, free_slot};
        const std::array<HostSlot, 2> with_dup{tr, tr};
        const std::array<HostSlot, 2> with_bad{tr, HostSlot{99, 0, nullptr}};

        CHECK_THROWS_AS((void)hc.madvise_cold_transient(with_resident), std::logic_error);
        CHECK_THROWS_AS((void)hc.madvise_cold_transient(with_loading), std::logic_error);
        CHECK_THROWS_AS((void)hc.madvise_cold_transient(with_free), std::logic_error);
        CHECK_THROWS_AS((void)hc.madvise_cold_transient(with_dup), std::logic_error);
        CHECK_THROWS_AS((void)hc.madvise_cold_transient(with_bad), std::invalid_argument);
        CHECK(hc.pool().madvise_cold_calls() == calls_before_err);

        hc.commit_demotion(loading, false);
        const std::array<HostSlot, 1> cleanup_st{st};
        hc.end_stream(cleanup_st, false);
    }

    TEST_CASE("HostCache class_of maps uniform and mixed record classes and rejects out-of-range") {
        Fixture f({4, 3, 2}, {1, 1, 1});
        HostCache& hc = f.c();
        CHECK(hc.class_of(0, 0) == 0);
        CHECK(hc.class_of(1, 7) == 1);
        CHECK(hc.class_of(2, 3) == 2);
        CHECK_THROWS_AS((void)hc.class_of(-1, 0), std::invalid_argument);
        CHECK_THROWS_AS((void)hc.class_of(3, 0), std::invalid_argument);
        CHECK_THROWS_AS((void)hc.class_of(0, -1), std::invalid_argument);
        CHECK_THROWS_AS((void)hc.class_of(0, kExperts), std::invalid_argument);

        placement::HostBudget uniform;
        uniform.classes = {{4096, 2, 1}};
        uniform.record_class.assign(static_cast<std::size_t>(kLayers) * static_cast<std::size_t>(kExperts), 0);
        std::vector<FileRange> recs(
            static_cast<std::size_t>(kLayers) * static_cast<std::size_t>(kExperts),
            {static_cast<std::uint32_t>(reader::Pack::host), 0, 4000});
        FakeReads reads;
        HostCacheConfig cfg;
        cfg.layers = kLayers;
        cfg.experts = kExperts;
        cfg.register_with_hip = false;
        HostCache hc2(uniform, recs, reads, cfg);
        for (int l = 0; l < kLayers; ++l) {
            for (int e = 0; e < kExperts; ++e) {
                CHECK(hc2.class_of(l, e) == 0);
            }
        }
    }

    TEST_CASE("HostCache stream_read submits one wave read into an unmapped stream slot and marks failure") {
        Fixture f({4, 2, 2}, {1, 1, 1});
        HostCache& hc = f.c();
        const HostSlot slot = must(hc.stream_slot(0));
        CHECK_FALSE(hc.find(0, 3).has_value());
        CHECK(hc.state(slot) == State::transient);
        hc.stream_read(slot, 0, 3);
        {
            const auto subs = f.reads.submitted();
            REQUIRE(subs.size() == 1u);
            const std::size_t rounded = (f.recs[3].size + 4095u) / 4096u * 4096u;
            CHECK(subs[0].range.file == f.recs[3].file);
            CHECK(subs[0].range.offset == f.recs[3].offset);
            CHECK(subs[0].range.size == rounded);
            CHECK(subs[0].dst.data() == slot.data);
            CHECK(subs[0].dst.size() == rounded);
            CHECK(subs[0].priority == reader::Priority::demand);
            CHECK(subs[0].cls == reader::ByteClass::demand);
            CHECK_FALSE(hc.landed(slot).load(std::memory_order_acquire));
            f.reads.complete(subs[0].ticket);
            CHECK(hc.landed(slot).load(std::memory_order_acquire));
            CHECK_FALSE(hc.failed(slot));
            CHECK_FALSE(hc.find(0, 3).has_value());
            CHECK(hc.state(slot) == State::transient);
        }
        const std::array<HostSlot, 1> done{slot};
        hc.end_stream(done, false);

        // A failed read marks the stream slot failed after landing.
        const HostSlot bad = must(hc.stream_slot(0));
        hc.stream_read(bad, 0, 4);
        f.reads.complete(f.reads.last(), ReadResult::Status::failed);
        CHECK(hc.landed(bad).load(std::memory_order_acquire));
        CHECK(hc.failed(bad));
        const std::array<HostSlot, 1> bad_arr{bad};
        hc.end_stream(bad_arr, false);

        // Mapped transient, freed (non-stream), wrong-class, and out-of-range calls are rejected.
        const HostSlot leased = f.leased(0, 0);
        CHECK_THROWS_AS(hc.stream_read(leased, 0, 0), std::logic_error);
        CHECK_THROWS_AS(hc.stream_read(slot, 0, 0), std::logic_error);
        const HostSlot cls1 = must(hc.stream_slot(1));
        CHECK_THROWS_AS(hc.stream_read(cls1, 0, 0), std::invalid_argument);
        CHECK_THROWS_AS(hc.stream_read(cls1, 1, kExperts), std::invalid_argument);
        const std::array<HostSlot, 1> cls1_end{cls1};
        hc.end_stream(cls1_end, false);
    }

    TEST_CASE("HostCache stream_read submits stacked slices as one coordinated wave read") {
        FakeReads reads;
        placement::HostBudget b;
        b.classes = {{8192, 2, 1}, {12288, 2, 1}, {16384, 2, 1}};
        b.record_class = {0, 0, 1, 1, 2, 2};
        const std::uint32_t shard0 = reader::file_id(reader::Pack::coded, 0);
        const std::uint32_t shard1 = reader::file_id(reader::Pack::coded, 1);
        std::vector<std::array<FileRange, 3>> recs = {
            {{{shard0, 100, 2500}, {shard0, 2600, 2500}, {shard1, 300, 3000}}},
            {{{shard0, 8200, 2500}, {shard0, 10700, 2500}, {shard1, 3300, 3000}}},
            {{{shard0, 20000, 4000}, {shard1, 10000, 4000}, {shard1, 14000, 4000}}},
            {{{shard0, 24000, 4000}, {shard1, 18000, 4000}, {shard1, 22000, 4000}}},
            {{{shard0, 40000, 5000}, {shard0, 45000, 5000}, {shard1, 30000, 6000}}},
            {{{shard0, 50000, 5000}, {shard0, 55000, 5000}, {shard1, 36000, 6000}}},
        };
        HostCacheConfig cfg;
        cfg.layers = 3;
        cfg.experts = 2;
        cfg.register_with_hip = false;
        HostCache hc(b, recs, reads, cfg);

        const HostSlot s0 = must(hc.stream_slot(0));
        CHECK_FALSE(hc.find(0, 0).has_value());
        hc.stream_read(s0, 0, 0);
        {
            const auto subs = reads.submitted();
            REQUIRE(subs.size() == 3u);
            CHECK(subs[0].range == recs[0][0]);
            CHECK(subs[1].range == recs[0][1]);
            CHECK(subs[2].range == recs[0][2]);
            CHECK(subs[0].dst.data() == s0.data);
            CHECK(subs[0].dst.size() == 2500u);
            CHECK(subs[1].dst.data() == s0.data + 2500);
            CHECK(subs[1].dst.size() == 2500u);
            CHECK(subs[2].dst.data() == s0.data + 5000);
            CHECK(subs[2].dst.size() == 3000u);
            CHECK_FALSE(hc.landed(s0).load(std::memory_order_acquire));
            reads.complete(subs[0].ticket);
            reads.complete(subs[1].ticket, ReadResult::Status::failed);
            CHECK_FALSE(hc.landed(s0).load(std::memory_order_acquire));
            reads.complete(subs[2].ticket);
            CHECK(hc.landed(s0).load(std::memory_order_acquire));
            CHECK(hc.failed(s0));
        }
        const std::array<HostSlot, 1> end0{s0};
        hc.end_stream(end0, false);

        const HostSlot s1 = must(hc.stream_slot(0));
        hc.stream_read(s1, 0, 1);
        {
            const auto subs = reads.submitted();
            REQUIRE(subs.size() == 6u);
            reads.complete(subs[3].ticket);
            reads.complete(subs[4].ticket);
            CHECK_FALSE(hc.landed(s1).load(std::memory_order_acquire));
            reads.complete(subs[5].ticket);
            CHECK(hc.landed(s1).load(std::memory_order_acquire));
            CHECK_FALSE(hc.failed(s1));
        }
        const std::array<HostSlot, 1> end1{s1};
        hc.end_stream(end1, false);
    }

    TEST_CASE("HostCache destructor does not wait on completed stream wave reads") {
        Fixture f({2, 1, 1}, {1, 1, 1});
        HostCacheConfig cfg;
        cfg.layers = kLayers;
        cfg.experts = kExperts;
        cfg.register_with_hip = false;
        {
            HostCache hc(f.b, f.recs, f.reads, cfg);
            const HostSlot s = must(hc.stream_slot(0));
            hc.stream_read(s, 0, 0);
            f.reads.complete(f.reads.last());
            CHECK(hc.landed(s).load(std::memory_order_acquire));
            CHECK_FALSE(hc.failed(s));
        }
    }

    TEST_CASE("HostCache destructor waits for an in-flight cancelled stream wave read") {
        Fixture f({2, 1, 1}, {1, 1, 1});
        HostCacheConfig cfg;
        cfg.layers = kLayers;
        cfg.experts = kExperts;
        cfg.register_with_hip = false;
        auto hc = std::make_unique<HostCache>(f.b, f.recs, f.reads, cfg);
        const HostSlot s = must(hc->stream_slot(0));
        hc->stream_read(s, 0, 0);
        const Ticket t = f.reads.last();
        std::atomic<bool> destroyed{false};
        std::thread destroy([&] {
            hc.reset();
            destroyed.store(true, std::memory_order_release);
        });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (f.reads.cancelled().empty() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        REQUIRE(!f.reads.cancelled().empty());
        const bool returned_early = destroyed.load(std::memory_order_acquire);
        CHECK_FALSE(returned_early);
        if (!returned_early) {
            f.reads.complete(t);  // writes into the slot while the destructor is still waiting
        }
        destroy.join();
        if (!returned_early) {
            CHECK(destroyed.load(std::memory_order_acquire));
        }
    }

    TEST_CASE("HostCache failed stream wave read does not free a later lease of the same expert") {
        Fixture f({1, 1, 1}, {1, 1, 1});
        HostCache& hc = f.c();
        const HostSlot streamed = must(hc.stream_slot(0));
        hc.stream_read(streamed, 0, 3);
        f.reads.complete(f.reads.last(), ReadResult::Status::failed);
        REQUIRE(hc.failed(streamed));
        const std::array<HostSlot, 1> ended{streamed};
        hc.end_stream(ended, false);

        const HostSlot leased = f.leased(0, 3);  // reuses the freed stream slot for the same expert
        CHECK(leased == streamed);
        (void)hc.commit_loads();
        CHECK(hc.find(0, 3) == leased);
        CHECK(hc.state(leased) == State::transient);
    }

    TEST_CASE("HostCache flags, metadata_bytes, and resident_digest basics") {
        Fixture f({4, 2, 2}, {1, 1, 1});
        HostCache& hc = f.c();

        CHECK(HostCache::metadata_bytes(kLayers, kExperts, 8) > 0);
        const HostCache::Digest empty_digest = hc.resident_digest();
        CHECK(empty_digest.count == 0);

        const HostSlot s0 = f.leased(0, 0);
        CHECK(hc.flags(s0) == 0);
        hc.set_hot(0, 0, true);
        CHECK(hc.flags(s0) == HostCache::duplicate);
        hc.tail_set(0, 0);
        CHECK(hc.flags(s0) == (HostCache::duplicate | HostCache::tail));
        hc.tail_clear(0, 0);
        CHECK(hc.flags(s0) == HostCache::duplicate);
        hc.set_hot(0, 0, false);
        CHECK(hc.flags(s0) == 0);
    }

    TEST_CASE("HostCache record_access, last_access_step, and 64-token recency gc_duplicates") {
        // Class 0 has 7 slots, floor 1 (holds 6 residents while preserving reserve_floor = 1).
        Fixture f({7, 2, 2}, {1, 1, 1});
        HostCache& hc = f.c();

        CHECK(hc.last_access_step(0, 0) == 0);
        CHECK_THROWS_AS(hc.record_access(99, 0, 10), std::invalid_argument);
        CHECK_THROWS_AS((void)hc.last_access_step(0, 99), std::invalid_argument);

        auto make_resident = [&](int expert) -> HostSlot {
            const HostSlot s = must(hc.lease_for_demotion(0, expert));
            hc.commit_demotion(s, true);
            return s;
        };

        const HostSlot s0 = make_resident(0);  // non-duplicate resident
        const HostSlot s1 = make_resident(1);  // Tail Duplicate
        const HostSlot s2 = make_resident(2);  // pinned Duplicate
        const HostSlot s3 = make_resident(3);  // recent Duplicate (step 50)
        const HostSlot s4 = make_resident(4);  // stale Duplicate (step 30)
        const HostSlot s5 = make_resident(5);  // never-accessed Duplicate

        hc.set_hot(0, 1, true);
        hc.tail_set(0, 1);

        hc.set_hot(0, 2, true);
        hc.pin(s2);

        hc.set_hot(0, 3, true);
        hc.record_access(0, 3, 50);
        CHECK(hc.last_access_step(0, 3) == 50);

        hc.set_hot(0, 4, true);
        hc.record_access(0, 4, 30);
        CHECK(hc.last_access_step(0, 4) == 30);

        hc.set_hot(0, 5, true);  // never accessed -> kHasAccess == 0

        // Unaccessed expert 5 is NOT protected even when current_step < 64.
        const std::array<ExpertRef, 2> early_cands{ref(0, 3), ref(0, 5)};
        CHECK(hc.gc_duplicates(early_cands, /*current_step=*/55, /*recency_window=*/64) == 1);
        CHECK_FALSE(hc.find(0, 5).has_value());
        CHECK(hc.state(s5) == State::free);
        CHECK(hc.find(0, 3) == s3);

        // Re-populate expert 5 as never-accessed Duplicate, then run full-cache GC at step 100 (window 64).
        const HostSlot s5_again = make_resident(5);
        hc.set_hot(0, 5, true);

        // Expert 4 (100 - 30 = 70 >= 64) and expert 5 (unaccessed) are reclaimed;
        // Expert 0 (non-dup), 1 (tail), 2 (pinned), 3 (100 - 50 = 50 < 64) are preserved.
        CHECK(hc.gc_duplicates({}, /*current_step=*/100, /*recency_window=*/64) == 2);
        CHECK(hc.find(0, 0) == s0);
        CHECK(hc.find(0, 1) == s1);
        CHECK(hc.find(0, 2) == s2);
        CHECK(hc.find(0, 3) == s3);
        CHECK_FALSE(hc.find(0, 4).has_value());
        CHECK_FALSE(hc.find(0, 5).has_value());
        CHECK(hc.state(s4) == State::free);
        CHECK(hc.state(s5_again) == State::free);

        // At step 114 (114 - 50 = 64 >= 64), expert 3 exits the 64-token recency window and is reclaimed.
        CHECK(hc.gc_duplicates({}, /*current_step=*/114, /*recency_window=*/64) == 1);
        CHECK_FALSE(hc.find(0, 3).has_value());

        // Tail Duplicate (1) and pinned Duplicate (2) are never reclaimed even with recency_window = 0.
        const std::array<ExpertRef, 2> protected_cands{ref(0, 1), ref(0, 2)};
        CHECK(hc.gc_duplicates(protected_cands, /*current_step=*/1000, /*recency_window=*/0) == 0);
        CHECK(hc.find(0, 1) == s1);
        CHECK(hc.find(0, 2) == s2);

        hc.unpin(s2);
        CHECK(hc.gc_duplicates(protected_cands, /*current_step=*/1000, /*recency_window=*/0) == 1);
        CHECK(hc.find(0, 1) == s1);
        CHECK_FALSE(hc.find(0, 2).has_value());
        CHECK(f.reads.submitted().empty());
    }

    TEST_CASE("HostCache gc_duplicates reclaims coldest-first by heat and deduplicates repeated candidates") {
        // Class 0 has 5 slots, floor 1 (4 residents + 1 Reserve slot).
        Fixture f({5, 2, 2}, {1, 1, 1});
        HostCache& hc = f.c();

        std::vector<float> heat(static_cast<std::size_t>(kLayers) * static_cast<std::size_t>(kExperts), 10.0f);
        heat[0] = 5.0f;
        heat[1] = 1.0f;  // coldest, lower ExpertIndex tie-break
        heat[2] = 3.0f;
        heat[3] = 1.0f;  // tied coldest, higher ExpertIndex
        hc.set_heat(heat);

        auto make_dup = [&](int expert) -> HostSlot {
            const HostSlot s = must(hc.lease_for_demotion(0, expert));
            hc.commit_demotion(s, true);
            hc.set_hot(0, expert, true);
            return s;
        };
        const HostSlot s0 = make_dup(0);
        const HostSlot s1 = make_dup(1);
        const HostSlot s2 = make_dup(2);
        const HostSlot s3 = make_dup(3);

        // Hold the 5th (never_used) slot so freed FIFO starts empty and directly reflects reclamation order.
        const HostSlot held_reserve = must(hc.stream_slot(0));
        CHECK_FALSE(hc.stream_slot(0).has_value());

        // Repeated candidates must be deduplicated and reclaimed coldest-first: (0,1) -> (0,3) -> (0,2) -> (0,0).
        const std::array<ExpertRef, 6> dup_cands{ref(0, 0), ref(0, 2), ref(0, 1), ref(0, 2), ref(0, 3), ref(0, 0)};
        CHECK(hc.gc_duplicates(dup_cands, /*current_step=*/0, /*recency_window=*/0) == 4);

        const HostSlot r0 = must(hc.stream_slot(0));
        const HostSlot r1 = must(hc.stream_slot(0));
        const HostSlot r2 = must(hc.stream_slot(0));
        const HostSlot r3 = must(hc.stream_slot(0));
        CHECK(r0 == s1);
        CHECK(r1 == s3);
        CHECK(r2 == s2);
        CHECK(r3 == s0);

        const std::array<HostSlot, 5> cleanup{held_reserve, r0, r1, r2, r3};
        hc.end_stream(cleanup, false);
    }

    TEST_CASE("HostCache lease_for_demotion and commit_demotion: zero SSD reads and backup-first eviction") {
        // Class 0 has 5 slots, floor 1: at most 4 non-reserve residents while preserving reserve_floor = 1.
        Fixture f({5, 2, 2}, {1, 1, 1});
        HostCache& hc = f.c();

        std::vector<float> heat(static_cast<std::size_t>(kLayers) * static_cast<std::size_t>(kExperts), 10.0f);
        heat[0] = 1.0f;
        heat[1] = 0.5f;  // coldest overall, but Tail Duplicate (protected)
        heat[2] = 4.0f;  // warmer backup Duplicate
        heat[3] = 2.0f;  // colder backup Duplicate
        hc.set_heat(heat);

        // Lease slot for (0,0) -> loading | pinned, zero HostReads::submit.
        hc.set_hot(0, 0, true);
        const HostSlot d0 = must(hc.lease_for_demotion(0, 0));
        CHECK(hc.state(d0) == State::loading);
        CHECK((hc.flags(d0) & HostCache::pinned) != 0);
        CHECK_FALSE(hc.landed(d0).load(std::memory_order_acquire));
        CHECK(f.reads.submitted().empty());

        // Already loading -> returns nullopt; demand() / unpin() refused on demotion slot.
        CHECK_FALSE(hc.lease_for_demotion(0, 0).has_value());
        CHECK_THROWS_AS(hc.demand(d0), std::logic_error);
        CHECK_THROWS_AS(hc.unpin(d0), std::logic_error);

        // Simulate D2H write and commit_demotion(true): resident, non-duplicate, non-pinned, landed.
        std::memset(d0.data, 0x3C, f.b.classes[0].slot_bytes);
        hc.commit_demotion(d0, true);
        CHECK(hc.state(d0) == State::resident);
        CHECK(hc.flags(d0) == 0);
        CHECK(hc.landed(d0).load(std::memory_order_acquire));
        CHECK_FALSE(hc.failed(d0));
        CHECK(hc.resident_digest().count == 1);
        CHECK(f.reads.submitted().empty());

        // Already resident -> lease_for_demotion returns nullopt (caller skips D2H).
        CHECK_FALSE(hc.lease_for_demotion(0, 0).has_value());

        // Failed demotion cleans up and returns slot to free.
        const HostSlot d_fail = must(hc.lease_for_demotion(0, 7));
        hc.commit_demotion(d_fail, false);
        CHECK(hc.state(d_fail) == State::free);
        CHECK((hc.flags(d_fail) & HostCache::pinned) == 0);
        CHECK_FALSE(hc.find(0, 7).has_value());
        CHECK_THROWS_AS(hc.commit_demotion(d_fail, true), std::logic_error);

        // Fill remaining 3 non-reserve slots: (0,1) Tail Duplicate, (0,2) and (0,3) pinned Duplicates.
        const HostSlot d1 = must(hc.lease_for_demotion(0, 1));
        hc.commit_demotion(d1, true);
        hc.set_hot(0, 1, true);
        hc.tail_set(0, 1);

        const HostSlot d2 = must(hc.lease_for_demotion(0, 2));
        hc.commit_demotion(d2, true);
        hc.set_hot(0, 2, true);
        hc.pin(d2);

        const HostSlot d3 = must(hc.lease_for_demotion(0, 3));
        hc.commit_demotion(d3, true);
        hc.set_hot(0, 3, true);
        hc.pin(d3);

        // Now free_unpinned == reserve_floor (1), and all 4 residents are protected:
        // lease_for_demotion MUST NOT breach reserve_floor; stream_slot(0) still succeeds using Reserve.
        CHECK_FALSE(hc.lease_for_demotion(0, 4).has_value());
        {
            const HostSlot st = must(hc.stream_slot(0));
            CHECK_FALSE(hc.stream_slot(0).has_value());
            const std::array<HostSlot, 1> end_st{st};
            hc.end_stream(end_st, false);
        }

        // Unpin both (0,2) [heat=4.0] and (0,3) [heat=2.0]: backup-first eviction reclaims coldest
        // eligible Duplicate (0,3) while preserving Reserve, (0,0), Tail Duplicate (0,1), and warmer (0,2).
        hc.unpin(d2);
        hc.unpin(d3);
        const HostSlot d4 = must(hc.lease_for_demotion(0, 4));
        CHECK(d4 == d3);
        CHECK_FALSE(hc.find(0, 3).has_value());
        CHECK(hc.find(0, 0) == d0);
        CHECK(hc.find(0, 1) == d1);
        CHECK(hc.find(0, 2) == d2);
        hc.commit_demotion(d4, true);
        CHECK(hc.state(d4) == State::resident);
        CHECK(hc.find(0, 4) == d4);
        CHECK(f.reads.submitted().empty());

        // Reserve slot is still intact after backup-first eviction.
        const HostSlot lingering5 = f.leased(0, 5);
        {
            placement::Decisions d;
            d.release = {ref(0, 5)};
            hc.apply(d);
        }
        CHECK(hc.state(lingering5) == State::free);
        CHECK(hc.find(0, 5) == lingering5);

        // Lingering (0,5) sits in the single Reserve slot (free_unpinned == floor == 1).
        // With (0,2) pinned (no reclaimable backup Duplicate), demoting (0,5) must not breach reserve_floor.
        hc.pin(d2);
        CHECK_FALSE(hc.lease_for_demotion(0, 5).has_value());
        CHECK(hc.find(0, 5) == lingering5);

        // Unpinning (0,2) allows demoting lingering (0,5) by reclaiming (0,2) to freed first,
        // keeping free_unpinned == reserve_floor (1).
        hc.unpin(d2);
        const std::size_t reads_before_dem5 = f.reads.submitted().size();
        const HostSlot d5 = must(hc.lease_for_demotion(0, 5));
        CHECK(d5 == lingering5);
        CHECK_FALSE(hc.find(0, 2).has_value());
        CHECK(hc.state(d2) == State::free);
        hc.commit_demotion(d5, true);
        CHECK(hc.state(d5) == State::resident);
        CHECK(f.reads.submitted().size() == reads_before_dem5);

        // Reserve slot (freed from d2) is still available to stream_slot(0).
        const HostSlot st_after = must(hc.stream_slot(0));
        CHECK(st_after == d2);
        const std::array<HostSlot, 1> end_after{st_after};
        hc.end_stream(end_after, false);
    }

    TEST_CASE("HostCache check, apply (with madvise_cold_prefill), touch, stream_head, and commit_loads") {
        // Class 0 has 5 slots of 2 MiB each, floor 1, so madvise_cold_prefill exercises real 2 MiB MADV_COLD calls.
        Fixture f({5, 1, 1}, {1, 1, 1}, kLayers, kExperts, {}, detail::kHugePageSize);
        HostCache& hc = f.c();

        const HostSlot t0 = f.leased(0, 0);
        const HostSlot t1 = f.leased(0, 1);
        const HostSlot t_unread = must(hc.lease(0, 2));  // never demanded

        // Record access on (0,0) and confirm check/apply preserves kHasAccess.
        hc.record_access(0, 0, 42);

        // check() rejects incomplete transient partition.
        {
            placement::Decisions bad;
            bad.admit = {ref(0, 0)};
            CHECK_THROWS_AS(hc.check(bad), std::invalid_argument);
        }
        // check() rejects overlapping tail_set and tail_clear.
        {
            placement::Decisions bad;
            bad.admit = {ref(0, 0)};
            bad.release = {ref(0, 1), ref(0, 2)};
            bad.tail_set = {ref(0, 0)};
            bad.tail_clear = {ref(0, 0)};
            CHECK_THROWS_AS(hc.check(bad), std::invalid_argument);
        }

        // Valid apply: admit (0,0) as resident, release (0,1) to lingering and (0,2) unread to freed,
        // with madvise_cold_prefill = true advising only the 2 released transients (not admitted (0,0)).
        const std::uint64_t cold_before = hc.pool().madvise_cold_calls();
        {
            placement::Decisions d;
            d.admit = {ref(0, 0)};
            d.release = {ref(0, 1), ref(0, 2)};
            d.tail_set = {ref(0, 0)};
            d.madvise_cold_prefill = true;
            hc.apply(d);
        }
        CHECK(hc.state(t0) == State::resident);
        CHECK((hc.flags(t0) & HostCache::tail) != 0);
        CHECK(hc.state(t1) == State::free);
        CHECK(hc.find(0, 1) == t1);  // lingering
        CHECK(hc.state(t_unread) == State::free);
        CHECK_FALSE(hc.find(0, 2).has_value());  // unread transient freed unmapped
        CHECK(hc.pool().madvise_cold_calls() == cold_before + 2);

        // Verify kHasAccess survived check/apply: (0,0) as non-tail duplicate is still protected by recency window.
        hc.set_hot(0, 0, true);
        hc.tail_clear(0, 0);
        CHECK(hc.gc_duplicates({}, /*current_step=*/50, /*recency_window=*/64) == 0);
        CHECK(hc.find(0, 0) == t0);
        hc.set_hot(0, 0, false);
        hc.tail_set(0, 0);

        // check() rejects host_evict of a Tail Duplicate.
        {
            placement::Decisions bad;
            bad.host_evict = {ref(0, 0)};
            CHECK_THROWS_AS(hc.check(bad), std::invalid_argument);
        }

        // touch() turns lingering (0,1) back into transient, and stream_head() turns it into a stream slot.
        hc.touch(t1);
        CHECK(hc.state(t1) == State::transient);
        hc.stream_head(t1);
        CHECK(hc.state(t1) == State::transient);
        CHECK_FALSE(hc.find(0, 1).has_value());
        const std::array<HostSlot, 1> sh_arr{t1};
        hc.end_stream(sh_arr, true);
        CHECK(hc.state(t1) == State::free);

        // Prefetch normal load, prefetch refusal, and cancel + commit_loads.
        // Release (0,3) to lingering so we also test lingering no-read prefetch reuse and demotion lingering reuse.
        const HostSlot t3 = f.leased(0, 3);
        const HostSlot t4 = f.leased(0, 4);
        {
            placement::Decisions d;
            d.release = {ref(0, 3), ref(0, 4)};
            hc.apply(d);
        }
        // Demotion reuses (0,4)'s own unpinned lingering slot.
        const HostSlot dem4 = must(hc.lease_for_demotion(0, 4));
        CHECK(dem4 == t4);
        hc.commit_demotion(dem4, true);
        CHECK(hc.state(dem4) == State::resident);

        // Now class 0 has 2 residents (0,0), (0,4), 1 lingering (0,3), 2 freed (t1, t_unread) -> 3 free >= floor+1=2.
        // Prefetch (0,3) (lingering no-read), (0,5) (Reader load), (0,6) (Reader refuses), and (0,7) (floor hit).
        f.reads.refuse(1);  // Refuses (0,5) -> fails immediately; (0,6) then gets slot & submits!
        {
            placement::Decisions d;
            d.prefetch = {
                {placement::kFirstPrefetchId + 0, 0, 3},
                {placement::kFirstPrefetchId + 1, 0, 5},
                {placement::kFirstPrefetchId + 2, 0, 6},
                {placement::kFirstPrefetchId + 3, 0, 7},
            };
            hc.apply(d);
        }
        // (0,5) was refused (warning emitted, failed Result queued); (0,6) submitted; (0,7) rejected (floor=1).
        REQUIRE(f.warnings.size() == 1);
        CHECK(f.warnings[0].code == "host_load_failed");
        const HostSlot s6 = must(hc.find(0, 6));
        CHECK(hc.state(s6) == State::loading);
        // Demand join on a loading prefetch raises its priority to demand.
        hc.demand(s6);
        REQUIRE(!f.reads.raised().empty());
        CHECK(f.reads.raised().back().second == reader::Priority::demand);

        f.reads.complete(f.reads.last());
        const auto results = hc.commit_loads();
        REQUIRE(results.size() == 4);
        auto find_res = [&](std::uint32_t id) {
            const auto it = std::find_if(results.begin(), results.end(), [id](const auto& r) { return r.id == id; });
            REQUIRE(it != results.end());
            return *it;
        };
        CHECK(find_res(placement::kFirstPrefetchId + 0).status == placement::Result::Status::done);
        CHECK(find_res(placement::kFirstPrefetchId + 1).status == placement::Result::Status::failed);
        CHECK(find_res(placement::kFirstPrefetchId + 2).status == placement::Result::Status::done);
        CHECK(find_res(placement::kFirstPrefetchId + 3).status == placement::Result::Status::cancelled);
        CHECK(hc.state(t3) == State::resident);
        CHECK(hc.state(s6) == State::resident);
        CHECK(hc.resident_digest().count == 4);
    }

    TEST_CASE("HostCache apply executes host_evict for resident, tail_clear + host_evict, and pinned resident") {
        // Class 0 has 4 slots, floor 1 (3 residents + 1 Reserve slot).
        Fixture f({4, 2, 2}, {1, 1, 1});
        HostCache& hc = f.c();

        auto make_res = [&](int expert) -> HostSlot {
            const HostSlot s = must(hc.lease_for_demotion(0, expert));
            hc.commit_demotion(s, true);
            return s;
        };
        const HostSlot s0 = make_res(0);  // normal resident
        const HostSlot s1 = make_res(1);  // Tail Duplicate
        const HostSlot s2 = make_res(2);  // pinned resident
        hc.set_hot(0, 1, true);
        hc.tail_set(0, 1);
        hc.pin(s2);

        // Hold the 4th (never_used) slot so only evicted slots appear in freed.
        const HostSlot held_reserve = must(hc.stream_slot(0));
        CHECK_FALSE(hc.stream_slot(0).has_value());

        // 1. Evict normal resident (0,0).
        {
            placement::Decisions d;
            d.host_evict = {ref(0, 0)};
            hc.apply(d);
        }
        CHECK_FALSE(hc.find(0, 0).has_value());
        CHECK(hc.state(s0) == State::free);
        CHECK(hc.resident_digest().count == 2);

        // 2. Evict Tail Duplicate (0,1) alongside tail_clear in the same Decisions.
        {
            placement::Decisions d;
            d.tail_clear = {ref(0, 1)};
            d.host_evict = {ref(0, 1)};
            hc.apply(d);
        }
        CHECK_FALSE(hc.find(0, 1).has_value());
        CHECK(hc.state(s1) == State::free);
        CHECK((hc.flags(s1) & HostCache::tail) == 0);
        CHECK(hc.resident_digest().count == 1);

        // 3. Evict pinned resident (0,2): becomes free|pinned and stays un-reusable until unpin().
        {
            placement::Decisions d;
            d.host_evict = {ref(0, 2)};
            hc.apply(d);
        }
        CHECK_FALSE(hc.find(0, 2).has_value());
        CHECK(hc.state(s2) == State::free);
        CHECK((hc.flags(s2) & HostCache::pinned) != 0);
        CHECK(hc.resident_digest().count == 0);

        const HostSlot u0 = must(hc.stream_slot(0));
        const HostSlot u1 = must(hc.stream_slot(0));
        CHECK(u0 == s0);
        CHECK(u1 == s1);
        CHECK_FALSE(hc.stream_slot(0).has_value());  // s2 still pinned

        hc.unpin(s2);
        const HostSlot u2 = must(hc.stream_slot(0));
        CHECK(u2 == s2);

        const std::array<HostSlot, 4> cleanup{held_reserve, u0, u1, u2};
        hc.end_stream(cleanup, false);
    }

    TEST_CASE("HostCache background start_fill, caller order, demand join, cancel, and wait_fill") {
        // Class 0: 5 slots (floor 1 -> 4 fill slots), class 1: 3 slots (floor 1 -> 2 fill slots).
        Fixture f({5, 3, 2}, {1, 1, 1});
        HostCache& hc = f.c();
        f.reads.set_lanes(2);

        // Expert-major order across layers 0 and 1, plus a duplicate expert and an overflow load.
        const std::vector<placement::Prefetch> loads = {
            {placement::kFirstPrefetchId + 0, 0, 0},
            {placement::kFirstPrefetchId + 1, 1, 0},
            {placement::kFirstPrefetchId + 2, 0, 1},
            {placement::kFirstPrefetchId + 3, 1, 1},
            {placement::kFirstPrefetchId + 4, 0, 2},
            {placement::kFirstPrefetchId + 5, 0, 3},
            {placement::kFirstPrefetchId + 6, 0, 0},  // duplicate expert -> cancelled
            {placement::kFirstPrefetchId + 7, 1, 2},  // class 1 full above floor -> cancelled
        };

        std::atomic<bool> done_called{false};
        HostCacheLoadReport report{};
        hc.start_fill(loads, [&](const HostCacheLoadReport& r) {
            report = r;
            done_called.store(true, std::memory_order_release);
        });

        // Second start_fill throws std::logic_error.
        CHECK_THROWS_AS(hc.start_fill({}, {}), std::logic_error);

        // Fill thread submits at most lanes=2 reads in caller order: (0,0) and (1,0).
        f.reads.wait_submitted(2);
        {
            const auto subs = f.reads.submitted();
            REQUIRE(subs.size() >= 2);
            CHECK(subs[0].range.offset == f.recs[0].offset);
            CHECK(subs[1].range.offset == f.recs[kExperts].offset);
            CHECK(subs[0].cls == reader::ByteClass::fill);
            CHECK(subs[0].priority == reader::Priority::prefetch);
            CHECK(f.reads.max_fill_open() <= 2);
        }

        // Demand join on an unsubmitted fill slot (0,2): submitted immediately at Priority::demand!
        const HostSlot s02 = must(hc.find(0, 2));
        CHECK(hc.state(s02) == State::loading);
        hc.demand(s02);
        {
            const auto subs = f.reads.submitted();
            const auto it = std::find_if(
                subs.begin(), subs.end(), [&](const auto& s) { return s.range.offset == f.recs[2].offset; });
            REQUIRE(it != subs.end());
            CHECK(it->priority == reader::Priority::demand);
            CHECK(it->cls == reader::ByteClass::demand);
        }

        // Cancel an unsubmitted fill load (0,3) via Decisions::cancel.
        {
            placement::Decisions d;
            d.cancel = {placement::kFirstPrefetchId + 5};
            hc.apply(d);
        }

        // Complete all reads via completer threads and wait_fill().
        f.reads.start_completer(1337);
        hc.wait_fill();
        f.reads.stop_completer();

        CHECK(done_called.load(std::memory_order_acquire));
        CHECK(report.experts == 5);  // 6 assigned - 1 cancelled = 5 done
        CHECK(report.failed == 1);
        CHECK(report.bytes > 0);
        CHECK(f.reads.max_fill_open() <= 2);

        const auto results = hc.commit_loads();
        CHECK(results.size() == loads.size());
        CHECK(hc.resident_digest().count == 5);
        CHECK_FALSE(hc.find(0, 3).has_value());
    }

    TEST_CASE("HostCache destructor cleanly cancels in-flight fill without deadlock or race") {
        Fixture f({6, 2, 2}, {1, 1, 1});
        HostCache& hc = f.c();
        f.reads.set_lanes(2);

        const std::vector<placement::Prefetch> loads = {
            {placement::kFirstPrefetchId + 0, 0, 0},
            {placement::kFirstPrefetchId + 1, 0, 1},
            {placement::kFirstPrefetchId + 2, 0, 2},
            {placement::kFirstPrefetchId + 3, 0, 3},
            {placement::kFirstPrefetchId + 4, 0, 4},
        };

        std::atomic<bool> done_called{false};
        HostCacheLoadReport report{};
        hc.start_fill(loads, [&](const HostCacheLoadReport& r) {
            report = r;
            done_called.store(true, std::memory_order_release);
        });
        f.reads.wait_submitted(2);

        // Destroy cache while 2 fill reads are in flight and 3 are unsubmitted; Fixture::~Fixture settles open reads.
        // We verify done runs with unfinished loads counted failed before destruction completes.
        std::atomic<bool> gone{false};
        std::thread settler([&] {
            while (!gone.load()) {
                f.reads.settle();
                std::this_thread::yield();
            }
        });
        f.cache.reset();
        gone.store(true);
        settler.join();

        CHECK(done_called.load(std::memory_order_acquire));
        CHECK(report.experts == 0);
        CHECK(report.failed == 5);
    }

    TEST_CASE("HostCache fill demand-join during held submit and refused fill submit") {
        Fixture f({5, 2, 2}, {1, 1, 1});
        HostCache& hc = f.c();
        f.reads.set_lanes(1);

        // Hold the first fill slot's submit (slot index 1 = floor 1 in class 0) to test kRaiseReq handoff.
        std::byte* const slot1_ptr = hc.pool().data() + f.b.classes[0].slot_bytes;
        f.reads.hold(slot1_ptr);

        const std::vector<placement::Prefetch> loads = {
            {placement::kFirstPrefetchId + 0, 0, 0},
            {placement::kFirstPrefetchId + 1, 0, 1},
        };
        HostCacheLoadReport report{};
        hc.start_fill(loads, [&](const HostCacheLoadReport& r) { report = r; });

        // Wait until fill thread is inside submit() for (0,0), then demand(s0) queues kRaiseReq.
        f.reads.wait_held();
        const HostSlot s0 = must(hc.find(0, 0));
        hc.demand(s0);
        // Refuse the second fill submit (0,1).
        f.reads.refuse(1);
        f.reads.release();

        // Complete (0,0); fill thread must have raised its ticket right after submit() returned.
        f.reads.wait_submitted(1);
        f.reads.start_completer(99);
        hc.wait_fill();
        f.reads.stop_completer();

        REQUIRE(!f.reads.raised().empty());
        CHECK(f.reads.raised()[0].second == reader::Priority::demand);
        CHECK(report.experts == 1);
        CHECK(report.failed == 1);

        const auto results = hc.commit_loads();
        REQUIRE(results.size() == 2);
        REQUIRE(f.warnings.size() == 1);
        CHECK(f.warnings[0].code == "host_load_failed");
        CHECK(hc.state(s0) == State::resident);
        CHECK_FALSE(hc.find(0, 1).has_value());
    }

    TEST_CASE(
        "HostCache wait_fill(on_progress) fires on calling thread as fill_finished advances and not when stalled") {
        Fixture f({6, 2, 2}, {1, 1, 1});
        HostCache& hc = f.c();
        f.reads.set_lanes(1);

        const std::vector<placement::Prefetch> loads = {
            {placement::kFirstPrefetchId + 0, 0, 0},
            {placement::kFirstPrefetchId + 1, 0, 1},
            {placement::kFirstPrefetchId + 2, 0, 2},
        };
        hc.start_fill(loads, {});
        f.reads.wait_submitted(1);

        const std::thread::id caller_tid = std::this_thread::get_id();
        std::atomic<int> marks{0};
        std::atomic<bool> wrong_thread{false};
        std::mutex gate_m;
        std::condition_variable gate_cv;
        bool in_first_callback = false;
        bool release_first_callback = false;

        std::thread driver([&] {
            // Hold stalled briefly before completing any read: no progress mark may fire.
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            CHECK(marks.load(std::memory_order_acquire) == 0);

            // Complete read 0; wait until wait_fill() enters on_progress for it.
            f.reads.complete(f.reads.submitted()[0].ticket);
            {
                std::unique_lock lock(gate_m);
                REQUIRE(gate_cv.wait_for(lock, std::chrono::seconds(5), [&] { return in_first_callback; }));
            }

            // While wait_fill() is blocked inside on_progress(), fill_thread must NOT be blocked by shared->m:
            // read 1 gets submitted and completed concurrently while on_progress() is still running.
            f.reads.wait_submitted(2);
            f.reads.complete(f.reads.submitted()[1].ticket);
            f.reads.wait_submitted(3);

            {
                const std::lock_guard lock(gate_m);
                release_first_callback = true;
            }
            gate_cv.notify_all();

            // Complete read 2 to finish fill.
            f.reads.complete(f.reads.submitted()[2].ticket);
        });

        hc.wait_fill([&] {
            if (std::this_thread::get_id() != caller_tid) {
                wrong_thread.store(true, std::memory_order_release);
            }
            const int n = marks.fetch_add(1, std::memory_order_acq_rel) + 1;
            if (n == 1) {
                std::unique_lock lock(gate_m);
                in_first_callback = true;
                gate_cv.notify_all();
                REQUIRE(gate_cv.wait_for(lock, std::chrono::seconds(5), [&] { return release_first_callback; }));
            }
        });
        driver.join();

        CHECK_FALSE(wrong_thread.load(std::memory_order_acquire));
        // At least 2 marks: read 0 fired mark 1; read 1 + read 2 advanced fill_finished at least once more.
        CHECK(marks.load(std::memory_order_acquire) >= 2);
        CHECK(hc.resident_digest().count == 3);
    }
}

TEST_SUITE("device") {
    TEST_CASE("ThpPinnedPool 256 MiB THP collapse before hipHostRegister and 120x MXFP4 H2D streaming") {
        Device dev(0);
        Stream& stream = dev.transfer_stream();

        ThpPoolConfig cfg;
        cfg.bytes = 256ULL << 20;  // 256 MiB
        cfg.collapse_chunk_bytes = 1ULL << 30;
        cfg.register_with_hip = true;
        cfg.require_full_thp = true;
        cfg.touch_threads = 8;

        ThpPinnedPool pool(cfg);
        REQUIRE(pool.data() != nullptr);
        CHECK(pool.bytes() == (256ULL << 20));
        CHECK(reinterpret_cast<std::uintptr_t>(pool.data()) % detail::kHugePageSize == 0);
        CHECK(pool.hip_registered());
        CHECK(pool.collapse_chunks_ok() >= 1);
        CHECK(pool.collapse_chunks_failed() == 0);

        // Confirm MADV_COLLAPSE achieved >= 95% AnonHugePages strictly before hipHostRegister,
        // and remained >= 95% after hipHostRegister.
        CHECK(pool.pre_register_anon_huge_bytes() >= (pool.bytes() * 95) / 100);
        const ThpPoolStats stats = pool.verify_anon_huge_pages();
        CHECK(stats.mapped_bytes == pool.bytes());
        CHECK(stats.collapse_chunks_failed == 0);
        CHECK(stats.anon_huge_bytes >= (stats.mapped_bytes * 95) / 100);

        // Populate distinct expert slots across the 256 MiB THP pool.
        const std::size_t num_slots = pool.bytes() / kMxfp4ExpertBytes;
        REQUIRE(num_slots >= 10);
        for (std::size_t s = 0; s < num_slots; ++s) {
            std::byte* const slot_ptr = pool.data() + s * kMxfp4ExpertBytes;
            const auto fill_byte = static_cast<unsigned char>((s * 37 + 11) & 0xFF);
            std::memset(slot_ptr, fill_byte, kMxfp4ExpertBytes);
            // Stamp distinct boundary markers at start, mid, and end of each expert slot.
            slot_ptr[0] = static_cast<std::byte>(0xA0 ^ s);
            slot_ptr[kMxfp4ExpertBytes / 2] = static_cast<std::byte>(0x50 ^ s);
            slot_ptr[kMxfp4ExpertBytes - 1] = static_cast<std::byte>(0xF0 ^ s);
        }

        Tensor dev_buf = create_device_tensor(Shape{kMxfp4ExpertBytes}, DataType::U8, dev);

        // Warm up transfer stream and KFD mapping before timing.
        for (int w = 0; w < 3; ++w) {
            const std::span<const std::byte> src{pool.data() + (w % num_slots) * kMxfp4ExpertBytes, kMxfp4ExpertBytes};
            copy_to_device(stream, src, dev_buf, 0);
        }
        stream.synchronize();

        // Stream 120 consecutive 18,800,640 B H2D copies and check for zero > 10 ms (and > 500 ms) stalls.
        constexpr int kCopies = 120;
        Event start(dev);
        Event end(dev);
        int stalls_gt_10ms = 0;
        int stalls_gt_500ms = 0;
        float max_ms = 0.0f;

        for (int i = 0; i < kCopies; ++i) {
            const std::size_t slot_idx = static_cast<std::size_t>(i) % num_slots;
            const std::span<const std::byte> src{pool.data() + slot_idx * kMxfp4ExpertBytes, kMxfp4ExpertBytes};
            start.record(stream);
            copy_to_device(stream, src, dev_buf, 0);
            end.record(stream);
            end.synchronize();
            const float ms = Event::elapsed_ms(start, end);
            max_ms = std::max(max_ms, ms);
            if (ms > 10.0f) {
                ++stalls_gt_10ms;
            }
            if (ms > 500.0f) {
                ++stalls_gt_500ms;
            }
        }
        INFO("max single 18,800,640 B H2D copy latency (ms): " << max_ms);
        CHECK(stalls_gt_10ms == 0);
        CHECK(stalls_gt_500ms == 0);

        // Byte-exact D2H round-trip check of the last streamed expert slot.
        const std::size_t last_slot = static_cast<std::size_t>(kCopies - 1) % num_slots;
        const std::byte* const expected = pool.data() + last_slot * kMxfp4ExpertBytes;
        std::vector<std::byte> roundtrip(kMxfp4ExpertBytes, std::byte{0});
        copy_to_host(stream, dev_buf, roundtrip, true);
        CHECK(std::memcmp(roundtrip.data(), expected, kMxfp4ExpertBytes) == 0);
    }

    TEST_CASE("HostCache with register_with_hip = true backs D2H demotion round-trip over THP pool") {
        Device dev(0);
        Stream& stream = dev.transfer_stream();

        FakeReads reads;
        placement::HostBudget b;
        b.classes = {{kMxfp4ExpertBytes, 15, 2}};  // 15 * 18,800,640 B = 282,009,600 B -> 270 MiB THP pool
        b.record_class.assign(16, 0);
        std::vector<FileRange> recs;
        recs.reserve(16);
        for (std::uint32_t e = 0; e < 16; ++e) {
            recs.push_back({static_cast<std::uint32_t>(reader::Pack::host), e * kMxfp4ExpertBytes, kMxfp4ExpertBytes});
        }
        HostCacheConfig cfg;
        cfg.layers = 1;
        cfg.experts = 16;
        cfg.register_with_hip = true;
        cfg.require_full_thp = true;

        HostCache hc(b, recs, reads, cfg);
        CHECK(hc.pool().hip_registered());
        CHECK(hc.pool().bytes() >= (256ULL << 20));
        CHECK(hc.pool().pre_register_anon_huge_bytes() >= (hc.pool().bytes() * 95) / 100);
        const ThpPoolStats stats = hc.pool().verify_anon_huge_pages();
        CHECK(stats.collapse_chunks_failed == 0);
        CHECK(stats.anon_huge_bytes >= (stats.mapped_bytes * 95) / 100);

        // Upload a known pattern to GPU, then D2H-demote it directly into a pinned HostSlot.
        std::vector<std::byte> src_pattern(kMxfp4ExpertBytes);
        for (std::size_t i = 0; i < src_pattern.size(); ++i) {
            src_pattern[i] = static_cast<std::byte>((i * 13 + 7) & 0xFF);
        }
        Tensor dev_buf = create_device_tensor(Shape{kMxfp4ExpertBytes}, DataType::U8, dev);
        copy_to_device(stream, src_pattern, dev_buf, 0);
        stream.synchronize();

        const HostSlot dem_slot = must(hc.lease_for_demotion(0, 3));
        CHECK(hc.state(dem_slot) == State::loading);
        copy_to_host(stream, dev_buf, std::span<std::byte>{dem_slot.data, kMxfp4ExpertBytes}, true);
        hc.commit_demotion(dem_slot, true);

        CHECK(hc.state(dem_slot) == State::resident);
        CHECK(hc.landed(dem_slot).load(std::memory_order_acquire));
        CHECK(std::memcmp(dem_slot.data, src_pattern.data(), kMxfp4ExpertBytes) == 0);
        CHECK(reads.submitted().empty());

        // Exercise madvise_cold via stream slots on consecutive 18,800,640 B MXFP4 slots and verify
        // >= 95% AnonHugePages is preserved on the hipHostRegister'd pool (zero split_huge_pmd).
        const HostSlot st0 = must(hc.stream_slot(0));
        const HostSlot st1 = must(hc.stream_slot(0));
        const std::array<HostSlot, 2> stream_slots{st0, st1};
        hc.end_stream(stream_slots, true);
        CHECK(hc.pool().madvise_cold_calls() == 2);
        CHECK(hc.pool().madvise_cold_bytes() >= 2 * (14ULL << 20));
        const ThpPoolStats post_cold = hc.pool().verify_anon_huge_pages();
        CHECK(post_cold.collapse_chunks_failed == 0);
        CHECK(post_cold.anon_huge_bytes >= (post_cold.mapped_bytes * 95) / 100);
    }
}

}  // namespace amiom::hostcache
