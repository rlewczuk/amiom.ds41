// SPDX-License-Identifier: Apache-2.0

// Pure-host CPU lists, masks, thread affinity and /proc/self/task.

#pragma once

#include <sched.h>
#include <sys/types.h>

#include <span>
#include <string_view>
#include <thread>
#include <vector>

namespace amiom::dense {

// Parses a Linux CPU list ("0,2-4,7") into logical CPU numbers, validating range [0, CPU_SETSIZE).
// Throws std::invalid_argument on malformed input, descending range, or out-of-range CPU.
std::vector<int> parse_cpu_list(std::string_view list);

// Sets the CPU mask of every thread of the process except the caller.
void move_other_threads(std::span<const int> cpus);

namespace detail {

// The mask of a CPU list. Throws std::invalid_argument for an entry < 0 or >= CPU_SETSIZE,
// and for an empty list unless allow_empty. Duplicates are allowed.
cpu_set_t cpu_set_from(std::span<const int> cpus, bool allow_empty);

// Names a just-started thread (15 characters or fewer) and pins it to cpus, best effort and silent: an entry out of
// range is skipped, an empty list keeps the mask, and errors (a narrower cpuset, a thread that already exited) are
// ignored. Called from the creating thread, not inside the thread, so both hold once the call that starts it returns
// (prompt_cache/thread_detail.hpp has the same for amiom_prompt_cache, which cannot link this).
void name_and_pin(std::thread& t, const char* name, std::span<const int> cpus) noexcept;

// The thread ids in /proc/self/task, ascending.
std::vector<pid_t> task_ids();

// Sets the calling thread's mask to a CPU list for its lifetime, then restores the saved one.
// An empty list changes nothing. Throws like cpu_set_from (before any change), or
// std::system_error when the kernel rejects the mask.
class ScopedCallerCpus {
public:
    explicit ScopedCallerCpus(std::span<const int> cpus);
    ~ScopedCallerCpus();

    ScopedCallerCpus(const ScopedCallerCpus&) = delete;
    ScopedCallerCpus& operator=(const ScopedCallerCpus&) = delete;

private:
    bool active_ = false;
    cpu_set_t saved_;
};

}  // namespace detail

}  // namespace amiom::dense
