// SPDX-License-Identifier: Apache-2.0

// Pure-host tests for src/dense/cpu_mask.hpp: CPU lists, name_and_pin, task_ids, ScopedCallerCpus,
// and move_other_threads.

#include <doctest/doctest.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <fstream>
#include <functional>
#include <latch>
#include <map>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "dense/cpu_mask.hpp"

namespace detail = amiom::dense::detail;

namespace {

struct ThreadInfo {
    pid_t tid;
    std::string name;
    std::vector<int> cpus;  // its sched_getaffinity mask, ascending
};

// Every thread of this process, from /proc/self/task; a thread that exits while it is read is left out.
std::vector<ThreadInfo> list_threads() {
    std::vector<ThreadInfo> threads;
    for (const pid_t tid : detail::task_ids()) {
        ThreadInfo info{tid, {}, {}};
        std::ifstream comm("/proc/self/task/" + std::to_string(tid) + "/comm");
        if (!std::getline(comm, info.name)) {
            continue;  // the thread exited
        }
        cpu_set_t set;
        if (sched_getaffinity(tid, sizeof set, &set) != 0) {
            if (errno == ESRCH) {
                continue;
            }
            throw std::system_error(errno, std::generic_category(), "sched_getaffinity: tid " + std::to_string(tid));
        }
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &set)) {
                info.cpus.push_back(cpu);
            }
        }
        threads.push_back(std::move(info));
    }
    return threads;
}

std::vector<int> cpus_of(const cpu_set_t& set) {
    std::vector<int> cpus;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &set)) {
            cpus.push_back(cpu);
        }
    }
    return cpus;
}

std::vector<int> caller_cpus() {
    cpu_set_t set;
    REQUIRE(sched_getaffinity(0, sizeof set, &set) == 0);
    return cpus_of(set);
}

// Threads that run `setup` and then block until destroyed.
class BlockedThreads {
public:
    BlockedThreads(int n, const std::function<void(int)>& setup) : started_(n) {
        for (int i = 0; i < n; ++i) {
            threads_.emplace_back([this, i, setup] {
                setup(i);
                started_.count_down();
                release_.wait();
            });
        }
        started_.wait();
    }
    ~BlockedThreads() {
        release_.count_down();
        for (auto& t : threads_) {
            t.join();
        }
    }
    BlockedThreads(const BlockedThreads&) = delete;
    BlockedThreads& operator=(const BlockedThreads&) = delete;

private:
    std::latch started_;
    std::latch release_{1};
    std::vector<std::thread> threads_;
};

const ThreadInfo* find_by_name(const std::vector<ThreadInfo>& threads, const std::string& name) {
    const auto it = std::find_if(threads.begin(), threads.end(), [&](const ThreadInfo& t) { return t.name == name; });
    return it == threads.end() ? nullptr : &*it;
}

std::map<pid_t, std::vector<int>> masks_by_tid() {
    std::map<pid_t, std::vector<int>> masks;
    for (auto& t : list_threads()) {
        masks[t.tid] = std::move(t.cpus);
    }
    return masks;
}

// Every thread but the caller has mask `cpus`; failures name the offender.
void check_others_have(const std::vector<int>& cpus) {
    for (const auto& t : list_threads()) {
        if (t.tid != gettid()) {
            INFO("tid ", t.tid, " name ", t.name);
            CHECK(t.cpus == cpus);
        }
    }
}

// Afterwards, puts every other thread back on the caller's mask.
struct RestoreOthers {
    ~RestoreOthers() { amiom::dense::move_other_threads(caller_cpus()); }
};

}  // namespace

TEST_CASE("cpu_set_from: the mask of a CPU list, duplicates allowed") {
    const std::vector<int> cpus{0, 3, 3, CPU_SETSIZE - 1};
    const cpu_set_t set = detail::cpu_set_from(cpus, false);
    CHECK(CPU_COUNT(&set) == 3);
    CHECK(CPU_ISSET(0, &set));
    CHECK(CPU_ISSET(3, &set));
    CHECK(CPU_ISSET(CPU_SETSIZE - 1, &set));
}

TEST_CASE("cpu_set_from: entries out of range throw invalid_argument") {
    CHECK_THROWS_AS(detail::cpu_set_from(std::vector<int>{-1}, true), std::invalid_argument);
    CHECK_THROWS_AS(detail::cpu_set_from(std::vector<int>{2, CPU_SETSIZE}, true), std::invalid_argument);
}

TEST_CASE("cpu_set_from: an empty list throws unless allowed") {
    CHECK_THROWS_AS(detail::cpu_set_from({}, false), std::invalid_argument);
    const cpu_set_t set = detail::cpu_set_from({}, true);
    CHECK(CPU_COUNT(&set) == 0);
}

TEST_CASE("name_and_pin: sets thread name and CPU affinity, skipping out-of-range CPUs") {
    const std::vector<int> mine = caller_cpus();
    REQUIRE(mine.size() >= 2);

    std::latch release{1};
    std::thread pinned([&] { release.wait(); });
    const std::vector<int> target{-1, mine.back(), CPU_SETSIZE};
    detail::name_and_pin(pinned, "amiom-pin-test", target);

    std::thread unpinned([&] { release.wait(); });
    detail::name_and_pin(unpinned, "amiom-keep-mask", {});

    const auto threads = list_threads();
    const auto* t_pinned = find_by_name(threads, "amiom-pin-test");
    REQUIRE(t_pinned != nullptr);
    CHECK(t_pinned->cpus == std::vector<int>{mine.back()});

    const auto* t_unpinned = find_by_name(threads, "amiom-keep-mask");
    REQUIRE(t_unpinned != nullptr);
    CHECK(t_unpinned->cpus == mine);

    release.count_down();
    pinned.join();
    unpinned.join();
}

TEST_CASE("task_ids and list_threads return the helper threads with their names and masks") {
    const std::vector<int> mine = caller_cpus();
    REQUIRE(mine.size() >= 3);
    // Helper i: the name "helper<i>" and a mask of the first i + 1 CPUs of the process's mask.
    BlockedThreads helpers(3, [&](int i) {
        pthread_setname_np(pthread_self(), ("helper" + std::to_string(i)).c_str());
        const std::vector<int> cpus(mine.begin(), mine.begin() + i + 1);
        const cpu_set_t set = detail::cpu_set_from(cpus, false);
        pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    });

    const auto tids = detail::task_ids();
    CHECK(std::is_sorted(tids.begin(), tids.end()));
    CHECK(std::find(tids.begin(), tids.end(), gettid()) != tids.end());

    const auto threads = list_threads();
    for (int i = 0; i < 3; ++i) {
        const auto* t = find_by_name(threads, "helper" + std::to_string(i));
        REQUIRE(t != nullptr);
        CHECK(t->cpus == std::vector<int>(mine.begin(), mine.begin() + i + 1));
    }
    const auto self =
        std::find_if(threads.begin(), threads.end(), [](const ThreadInfo& t) { return t.tid == gettid(); });
    REQUIRE(self != threads.end());
    CHECK(self->cpus == mine);
}

TEST_CASE("move_other_threads gives every other thread the list's mask and leaves the caller's") {
    RestoreOthers restore;
    const std::vector<int> mine = caller_cpus();
    const std::vector<int> s{mine.back()};
    BlockedThreads helpers(8, [](int) {});

    amiom::dense::move_other_threads(s);

    check_others_have(s);
    CHECK(caller_cpus() == mine);
}

TEST_CASE("move_other_threads covers threads started during the call") {
    RestoreOthers restore;
    const std::vector<int> s{caller_cpus().back()};
    std::atomic<bool> stop{false};
    std::latch churning(1);
    std::thread churn([&] {
        churning.count_down();
        while (!stop.load()) {
            std::thread([] {}).join();
        }
    });
    churning.wait();

    CHECK_NOTHROW(amiom::dense::move_other_threads(s));
    check_others_have(s);

    stop.store(true);
    churn.join();
}

TEST_CASE("move_other_threads: an empty list, -1 and CPU_SETSIZE throw and change no mask") {
    const std::vector<int> mine = caller_cpus();
    REQUIRE(mine.size() >= 3);
    BlockedThreads helpers(3, [&](int i) {
        const cpu_set_t set = detail::cpu_set_from(std::vector<int>{mine[static_cast<std::size_t>(i)]}, false);
        pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    });
    const auto before = masks_by_tid();

    CHECK_THROWS_AS(amiom::dense::move_other_threads({}), std::invalid_argument);
    CHECK_THROWS_AS(amiom::dense::move_other_threads(std::vector<int>{-1}), std::invalid_argument);
    CHECK_THROWS_AS(amiom::dense::move_other_threads(std::vector<int>{0, CPU_SETSIZE}), std::invalid_argument);

    CHECK(masks_by_tid() == before);
}

TEST_CASE("ScopedCallerCpus sets the caller's mask for its scope and restores it") {
    const std::vector<int> mine = caller_cpus();
    const std::vector<int> inner{mine.front()};
    {
        const detail::ScopedCallerCpus scope(inner);
        CHECK(caller_cpus() == inner);
    }
    CHECK(caller_cpus() == mine);
}

TEST_CASE("ScopedCallerCpus restores the caller's mask after a throw") {
    const std::vector<int> mine = caller_cpus();
    CHECK_THROWS_AS(
        [&] {
            const detail::ScopedCallerCpus scope(std::vector<int>{mine.front()});
            throw std::runtime_error("open failed");
        }(),
        std::runtime_error);
    CHECK(caller_cpus() == mine);
}

TEST_CASE("ScopedCallerCpus: an empty list leaves the caller's mask") {
    const std::vector<int> mine = caller_cpus();
    const std::vector<int> narrow{mine.back()};
    const detail::ScopedCallerCpus outer(narrow);
    {
        const detail::ScopedCallerCpus scope({});
        CHECK(caller_cpus() == narrow);
    }
    CHECK(caller_cpus() == narrow);
}

TEST_CASE("ScopedCallerCpus: -1 and CPU_SETSIZE throw and leave the caller's mask") {
    const std::vector<int> mine = caller_cpus();
    CHECK_THROWS_AS(detail::ScopedCallerCpus(std::vector<int>{-1}), std::invalid_argument);
    CHECK_THROWS_AS(detail::ScopedCallerCpus(std::vector<int>{0, CPU_SETSIZE}), std::invalid_argument);
    CHECK(caller_cpus() == mine);
}

TEST_CASE("parse_cpu_list parses empty, single, comma, and range CPU lists and rejects invalid inputs") {
    CHECK(amiom::dense::parse_cpu_list("").empty());
    CHECK(amiom::dense::parse_cpu_list(" \t\r\n ").empty());
    CHECK(amiom::dense::parse_cpu_list("3") == std::vector<int>{3});
    CHECK(amiom::dense::parse_cpu_list(" 0,2-4,7 ") == std::vector<int>{0, 2, 3, 4, 7});
    CHECK(amiom::dense::parse_cpu_list("5-5") == std::vector<int>{5});

    CHECK_THROWS_AS(amiom::dense::parse_cpu_list("4-2"), std::invalid_argument);
    CHECK_THROWS_AS(amiom::dense::parse_cpu_list("-1"), std::invalid_argument);
    CHECK_THROWS_AS(amiom::dense::parse_cpu_list("0,"), std::invalid_argument);
    CHECK_THROWS_AS(amiom::dense::parse_cpu_list("abc"), std::invalid_argument);
    CHECK_THROWS_AS(amiom::dense::parse_cpu_list(std::to_string(CPU_SETSIZE)), std::invalid_argument);
}
