// SPDX-License-Identifier: Apache-2.0

#pragma once

// Thread CPU time bounds and build-speed scaling factor for host tests.

#include <cstdlib>
#include <ctime>

namespace amiom::test {

#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define AMIOM_TEST_TIME_SANITIZED 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define AMIOM_TEST_TIME_SANITIZED 1
#endif

// 20 under ASan or TSan or at -O0, 50 under a test wrapper (valgrind), 1 otherwise.
inline double time_scale() {
#if defined(AMIOM_TEST_TIME_SANITIZED) || !defined(__OPTIMIZE__)
    return 20.0;
#else
    const char* wrapper = std::getenv("AMIOM_TEST_WRAPPER");
    return wrapper != nullptr && *wrapper != '\0' ? 50.0 : 1.0;
#endif
}

// This thread's CPU time in seconds (CLOCK_THREAD_CPUTIME_ID).
inline double thread_cpu_seconds() {
    timespec t{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return static_cast<double>(t.tv_sec) + static_cast<double>(t.tv_nsec) * 1e-9;
}

// This thread's CPU time since construction.
struct CpuTimer {
    double start = thread_cpu_seconds();
    double seconds() const { return thread_cpu_seconds() - start; }
    double ms() const { return seconds() * 1000.0; }
};

}  // namespace amiom::test
