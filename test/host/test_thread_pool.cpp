// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>
#include <pthread.h>
#include <sched.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "alloc_hook.hpp"
#include "amiom/host/thread_pool.hpp"
#include "temp_dir.hpp"

using amiom::host::ccx_spread_cpus;
using amiom::host::parse_cpu_list;
using amiom::host::ThreadPool;
using amiom::host::ThreadPoolOptions;
using amiom::host::detail::ccx_spread_cpus_from_sysfs;
using Phase = amiom::host::ThreadPool::Phase;

namespace {

std::vector<int> allowed_cpus() {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    REQUIRE(sched_getaffinity(0, sizeof mask, &mask) == 0);
    std::vector<int> out;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &mask)) {
            out.push_back(c);
        }
    }
    REQUIRE_FALSE(out.empty());
    return out;
}

std::vector<int> last_cpus(std::size_t n) {
    auto cpus = allowed_cpus();
    if (cpus.size() > n) {
        cpus.erase(cpus.begin(), cpus.end() - static_cast<std::ptrdiff_t>(n));
    }
    return cpus;
}

void write_sysfs_file(const std::filesystem::path& path, const std::string& content) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream f(path);
    REQUIRE(f.good());
    f << content << '\n';
}

void build_zen2_sysfs(const std::filesystem::path& cpu_dir) {
    // Models Threadripper PRO 3945WX: 4 CCX x 3 physical cores (0..11) + SMT siblings (12..23).
    const std::array<std::string, 4> l3_lists = {"0-2,12-14", "3-5,15-17", "6-8,18-20", "9-11,21-23"};
    for (int core = 0; core < 12; ++core) {
        const int smt = core + 12;
        const std::string& l3 = l3_lists[static_cast<std::size_t>(core / 3)];
        const std::string sib = std::to_string(core) + "," + std::to_string(smt);
        for (const int logical : {core, smt}) {
            const auto base = cpu_dir / ("cpu" + std::to_string(logical));
            write_sysfs_file(base / "cache/index3/shared_cpu_list", l3);
            write_sysfs_file(base / "topology/thread_siblings_list", sib);
        }
    }
}

}  // namespace

TEST_SUITE("pool") {
    TEST_CASE("parse_cpu_list reads Linux cpulists") {
        CHECK(parse_cpu_list("0-3,8,10-11") == std::vector<int>{0, 1, 2, 3, 8, 10, 11});
        CHECK(parse_cpu_list("1-15,17") == std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17});
        CHECK(parse_cpu_list(" 5\n") == std::vector<int>{5});
        CHECK(parse_cpu_list("").empty());
        for (const char* bad : {"1,,2", "a", "3-1", "1-", "-1", "1-2-3", "2,", "0-2147483647", "2-150000000", "1024"}) {
            CAPTURE(bad);
            CHECK_THROWS_AS((void)parse_cpu_list(bad), std::invalid_argument);
        }
    }

    TEST_CASE("ccx_spread_cpus_from_sysfs spreads round-robin across L3/CCX groups and excludes decode_reserve") {
        const amiom::test::TempDir tmp;
        build_zen2_sysfs(tmp.root());

        std::vector<int> all_24;
        all_24.reserve(24);
        for (int c = 0; c < 24; ++c) {
            all_24.push_back(c);
        }

        const auto full = ccx_spread_cpus_from_sysfs(tmp.root(), all_24, 0);
        CHECK(full == std::vector<int>{0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11});

        const auto reserve2 = ccx_spread_cpus_from_sysfs(tmp.root(), all_24, 2);
        CHECK(reserve2 == std::vector<int>{0, 3, 6, 9, 1, 4, 7, 10, 2, 5});

        const auto reserve4 = ccx_spread_cpus_from_sysfs(tmp.root(), all_24, 4);
        CHECK(reserve4 == std::vector<int>{0, 3, 6, 9, 1, 4, 7, 10});

        // Reserve >= physical cores clamps to 1 core instead of returning empty.
        const auto reserve_huge = ccx_spread_cpus_from_sysfs(tmp.root(), all_24, 100);
        CHECK(reserve_huge == std::vector<int>{0});

        // Affinity subset containing only SMT siblings still deduplicates and spreads across CCXes.
        const std::vector<int> subset = {12, 13, 15, 18, 21, 22};
        const auto sub_spread = ccx_spread_cpus_from_sysfs(tmp.root(), subset, 1);
        CHECK(sub_spread == std::vector<int>{12, 15, 18, 21, 13});

        // override_order preserves caller order and trims decode_reserve trailing entries.
        const std::vector<int> custom = {9, 6, 3, 0, 10, 7};
        CHECK(ccx_spread_cpus_from_sysfs(tmp.root(), all_24, 2, custom) == std::vector<int>{9, 6, 3, 0});
        CHECK(ccx_spread_cpus_from_sysfs(tmp.root(), all_24, 0, custom) == custom);

        // Error validation on decode_reserve and override_order.
        CHECK_THROWS_AS((void)ccx_spread_cpus_from_sysfs(tmp.root(), all_24, -1), std::invalid_argument);
        const std::vector<int> dup = {0, 3, 0};
        CHECK_THROWS_AS((void)ccx_spread_cpus_from_sysfs(tmp.root(), all_24, 0, dup), std::invalid_argument);
        const std::vector<int> outside = {0, 99};
        CHECK_THROWS_AS((void)ccx_spread_cpus_from_sysfs(tmp.root(), all_24, 0, outside), std::invalid_argument);
    }

    TEST_CASE("ccx_spread_cpus_from_sysfs falls back cleanly when index3 sysfs is absent") {
        const amiom::test::TempDir tmp;
        const std::vector<int> cpus = {2, 0, 3, 1};
        CHECK(ccx_spread_cpus_from_sysfs(tmp.root(), cpus, 1) == std::vector<int>{0, 1, 2});
    }

    TEST_CASE("ccx_spread_cpus on live host spreads physical cores and reserves decode_reserve") {
        const auto all_phys = ccx_spread_cpus(0);
        REQUIRE_FALSE(all_phys.empty());
        const auto def_cpus = ccx_spread_cpus();
        if (all_phys.size() > 2) {
            CHECK(def_cpus.size() == all_phys.size() - 2);
            for (std::size_t i = 0; i < def_cpus.size(); ++i) {
                CHECK(def_cpus[i] == all_phys[i]);
            }
        }
        // On Threadripper PRO 3945WX (12 physical cores, 4 CCX x 3 cores) with full affinity,
        // verify the exact round-robin order {0,3,6,9,1,4,7,10,2,5,8,11}.
        if (all_phys.size() == 12 && allowed_cpus().size() == 24) {
            CHECK(all_phys == std::vector<int>{0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11});
            CHECK(def_cpus == std::vector<int>{0, 3, 6, 9, 1, 4, 7, 10, 2, 5});
        }
        CHECK_THROWS_AS((void)ccx_spread_cpus(-1), std::invalid_argument);
    }

    TEST_CASE("construction refuses an empty, duplicate or disallowed CPU") {
        CHECK_THROWS_AS(ThreadPool(ThreadPoolOptions{}), std::invalid_argument);
        const int cpu = allowed_cpus().front();
        CHECK_THROWS_AS(ThreadPool(ThreadPoolOptions{{cpu, cpu}}), std::invalid_argument);
        CHECK_THROWS_AS(ThreadPool(ThreadPoolOptions{{-1}}), std::invalid_argument);
        CHECK_THROWS_AS(ThreadPool(ThreadPoolOptions{{CPU_SETSIZE}}), std::invalid_argument);
        const auto allowed = allowed_cpus();
        int outside = 0;
        while (std::set<int>(allowed.begin(), allowed.end()).contains(outside)) {
            ++outside;
        }
        CHECK_THROWS_AS(ThreadPool(ThreadPoolOptions{{allowed.front(), outside}}), std::invalid_argument);
    }

    TEST_CASE("workers run pinned to their CPUs") {
        const auto cpus = last_cpus(4);
        ThreadPool pool(ThreadPoolOptions{cpus});
        REQUIRE(pool.size() == static_cast<int>(cpus.size()));
        for (int w = 0; w < pool.size(); ++w) {
            CHECK(pool.cpu_of(w) == cpus[static_cast<std::size_t>(w)]);
        }
        std::vector<std::atomic<int>> wrong(cpus.size());
        std::vector<std::atomic<int>> seen(cpus.size());
        for (int round = 0; round < 20; ++round) {
            pool.run(64, [&](std::size_t, int worker) {
                const auto w = static_cast<std::size_t>(worker);
                seen[w].fetch_add(1);
                if (sched_getcpu() != pool.cpu_of(worker)) {
                    wrong[w].fetch_add(1);
                }
            });
        }
        int total = 0;
        for (std::size_t w = 0; w < cpus.size(); ++w) {
            CAPTURE(w);
            CHECK(wrong[w].load() == 0);
            total += seen[w].load();
        }
        CHECK(total == 20 * 64);
    }

    TEST_CASE("unpinned workers share the given CPUs mask and run every task once") {
        const auto cpus = last_cpus(3);
        ThreadPool pool(ThreadPoolOptions{.cpus = cpus, .unpinned = 5});
        REQUIRE(pool.size() == 5);
        for (int w = 0; w < pool.size(); ++w) {
            CHECK(pool.cpu_of(w) == -1);
        }
        std::vector<std::atomic<int>> wrong(5);
        std::vector<std::atomic<int>> calls(1000);
        pool.run(calls.size(), [&](std::size_t task, int worker) {
            calls[task].fetch_add(1);
            cpu_set_t mask;
            CPU_ZERO(&mask);
            pthread_getaffinity_np(pthread_self(), sizeof mask, &mask);
            bool same = CPU_COUNT(&mask) == static_cast<int>(cpus.size());
            for (const int cpu : cpus) {
                same = same && CPU_ISSET(cpu, &mask);
            }
            if (!same) {
                wrong[static_cast<std::size_t>(worker)].fetch_add(1);
            }
        });
        for (std::size_t t = 0; t < calls.size(); ++t) {
            CHECK(calls[t].load() == 1);
        }
        for (const auto& w : wrong) {
            CHECK(w.load() == 0);
        }
        CHECK_THROWS_AS(ThreadPool(ThreadPoolOptions{.cpus = cpus, .unpinned = -1}), std::invalid_argument);
    }

    TEST_CASE("every task runs exactly once, also with jitter and after workers block") {
        const auto cpus = last_cpus(4);
        for (const int jitter : {0, 50}) {
            CAPTURE(jitter);
            ThreadPool pool(ThreadPoolOptions{cpus, 100, jitter});
            for (const std::size_t n : {std::size_t{1}, std::size_t{3}, std::size_t{7}, std::size_t{129}}) {
                CAPTURE(n);
                std::vector<std::atomic<int>> calls(n);
                pool.run(n, [&](std::size_t task, int) { calls[task].fetch_add(1); });
                for (std::size_t t = 0; t < n; ++t) {
                    CHECK(calls[t].load() == 1);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        }
    }

    TEST_CASE("run with 0 tasks returns at once") {
        ThreadPool pool(ThreadPoolOptions{last_cpus(2)});
        int calls = 0;
        const auto start = std::chrono::steady_clock::now();
        pool.run(0, [&](std::size_t, int) { ++calls; });
        CHECK(calls == 0);
        CHECK(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(10));
    }

    TEST_CASE("start/wait enforces multi-phase barrier ordering with jitter and sleeping workers") {
        const auto cpus = last_cpus(4);
        for (const int jitter : {0, 30}) {
            CAPTURE(jitter);
            ThreadPool pool(ThreadPoolOptions{cpus, 100, jitter});
            for (std::size_t n_phases = 1; n_phases <= ThreadPool::kMaxPhases; ++n_phases) {
                CAPTURE(n_phases);
                const std::array<std::size_t, 4> sizes{7, 1, 0, 33};
                std::array<std::vector<std::atomic<int>>, 4> calls;
                std::array<std::atomic<int>, 4> ended{};
                std::atomic<int> early{0};
                std::array<std::function<void(std::size_t, int)>, 4> fns;
                std::array<Phase, 4> phases{};
                for (std::size_t p = 0; p < n_phases; ++p) {
                    calls[p] = std::vector<std::atomic<int>>(sizes[p]);
                    fns[p] = [&, p](std::size_t task, int) {
                        for (std::size_t q = 0; q < p; ++q) {
                            if (ended[q].load() != static_cast<int>(sizes[q])) {
                                early.fetch_add(1);
                            }
                        }
                        calls[p][task].fetch_add(1);
                        ended[p].fetch_add(1);
                    };
                    phases[p] = Phase::of(sizes[p], fns[p]);
                }
                pool.start(std::span(phases).first(n_phases));
                CHECK(pool.busy());
                pool.wait();
                CHECK_FALSE(pool.busy());
                CHECK(early.load() == 0);
                for (std::size_t p = 0; p < n_phases; ++p) {
                    for (std::size_t t = 0; t < sizes[p]; ++t) {
                        CHECK(calls[p][t].load() == 1);
                    }
                }
                std::this_thread::sleep_for(std::chrono::microseconds(300));
            }
        }
    }

    TEST_CASE("wait returns only after the last task has ended and records JobTimes") {
        ThreadPool pool(ThreadPoolOptions{last_cpus(3)});
        for (int round = 0; round < 3; ++round) {
            std::atomic<bool> last_ended{false};
            auto slow = [&](std::size_t task, int) {
                if (task == 4) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(15));
                    last_ended.store(true);
                }
            };
            const Phase phase = Phase::of(5, slow);
            pool.start(std::span(&phase, 1));
            pool.wait();
            CHECK(last_ended.load());
            const auto t = pool.last_job();
            CHECK(t.start <= t.first_task);
            CHECK(t.done - t.first_task >= std::chrono::milliseconds(15));
        }
    }

    TEST_CASE("start/wait error handling and zero-allocation guarantee") {
        ThreadPool pool(ThreadPoolOptions{last_cpus(4)});
        std::atomic<bool> release{false};
        auto block = [&](std::size_t, int) {
            while (!release.load()) {
                std::this_thread::yield();
            }
        };
        const Phase block_phase = Phase::of(1, block);
        pool.start(std::span(&block_phase, 1));
        CHECK_THROWS_AS(pool.start(std::span(&block_phase, 1)), std::logic_error);
        release.store(true);
        pool.wait();

        const std::array<Phase, ThreadPool::kMaxPhases + 1> many{};
        CHECK_THROWS_AS(pool.start(many), std::invalid_argument);
        const std::array<Phase, 1> huge{Phase{0xFFFF'FFFFU, nullptr, nullptr}};
        CHECK_THROWS_AS(pool.start(huge), std::invalid_argument);
        const std::array<Phase, 2> halves{Phase{0x8000'0000U, nullptr, nullptr}, Phase{0x7FFF'FFFFU, nullptr, nullptr}};
        CHECK_THROWS_AS(pool.start(halves), std::invalid_argument);

        std::atomic<int> calls{0};
        auto fn = [&](std::size_t, int) { calls.fetch_add(1); };
        const std::array<Phase, 3> phases{Phase::of(10, fn), Phase::of(3, fn), Phase::of(20, fn)};
        pool.start(phases);
        pool.wait();
        amiom::test::start_counting_allocations();
        for (int i = 0; i < 100; ++i) {
            pool.start(phases);
            pool.wait();
        }
        CHECK(amiom::test::stop_counting_allocations() == 0);
        CHECK(calls.load() == 101 * 33);
    }

    TEST_CASE("destructor waits for a job in flight") {
        std::atomic<int> ended{0};
        auto slow = [&](std::size_t, int) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            ended.fetch_add(1);
        };
        {
            ThreadPool pool(ThreadPoolOptions{last_cpus(2)});
            const Phase phase = Phase::of(4, slow);
            pool.start(std::span(&phase, 1));
        }
        CHECK(ended.load() == 4);
    }
}
