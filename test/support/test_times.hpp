// SPDX-License-Identifier: Apache-2.0

#pragma once

// Per-case timing and disk-write doctest reporter:
// - While AMIOM_TEST_TIMES names a file, appends "<seconds>\t<ctest name>\t<case>".
// - While AMIOM_TEST_WRITES names a file, appends "<write_bytes>\t<ctest name>\t<case>".
// The ctest name comes from AMIOM_TEST_NAME (set by cmake/amiom-test-guard.sh).
// Include this once per executable, in the file that implements doctest's main.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace amiom::test {

struct TestTimes : doctest::IReporter {
    explicit TestTimes(const doctest::ContextOptions&) {}

    void test_case_start(const doctest::TestCaseData& in) override {
        current_ = &in;
        if (!writes_path_.empty()) {
            written_at_start_ = written();
        }
    }

    void test_case_end(const doctest::CurrentTestCaseStats& in) override {
        if (current_ == nullptr) {
            return;
        }
        if (!writes_path_.empty()) {
            const std::int64_t bytes = std::max<std::int64_t>(0, written() - written_at_start_);
            append(writes_path_, std::to_string(bytes));
        }
        if (!path_.empty()) {
            char seconds[32];
            std::snprintf(seconds, sizeof seconds, "%.3f", in.seconds);
            append(path_, seconds);
        }
    }

    void report_query(const doctest::QueryData&) override {}
    void test_run_start() override {}
    void test_run_end(const doctest::TestRunStats&) override {}
    void test_case_reenter(const doctest::TestCaseData&) override {}
    void test_case_exception(const doctest::TestCaseException&) override {}
    void subcase_start(const doctest::SubcaseSignature&) override {}
    void subcase_end() override {}
    void log_assert(const doctest::AssertData&) override {}
    void log_message(const doctest::MessageData&) override {}
    void test_case_skipped(const doctest::TestCaseData&) override {}

private:
    static std::string env(const char* name) {
        const char* value = std::getenv(name);
        return value != nullptr ? value : "";
    }

    // write_bytes of /proc/self/io: bytes this process dirtied in the page cache.
    static std::int64_t written() {
        std::int64_t bytes = 0;
        if (std::FILE* io = std::fopen("/proc/self/io", "r")) {
            char key[64];
            long long value = 0;
            while (std::fscanf(io, "%63s %lld", key, &value) == 2) {
                if (std::string(key) == "write_bytes:") {
                    bytes = value;
                }
            }
            std::fclose(io);
        }
        return bytes;
    }

    void append(const std::string& path, const std::string& value) const {
        if (std::FILE* file = std::fopen(path.c_str(), "a")) {
            std::fprintf(file, "%s\t%s\t%s\n", value.c_str(), name_.c_str(), current_->m_name);
            std::fclose(file);
        }
    }

    std::string path_ = env("AMIOM_TEST_TIMES");
    std::string writes_path_ = env("AMIOM_TEST_WRITES");
    std::string name_ = env("AMIOM_TEST_NAME");
    const doctest::TestCaseData* current_ = nullptr;
    std::int64_t written_at_start_ = 0;
};

}  // namespace amiom::test

REGISTER_LISTENER("amiom_test_times", 1, amiom::test::TestTimes);
