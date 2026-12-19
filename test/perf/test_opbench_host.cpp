// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "opbench_cli.hpp"

using amiom::perf::parse_args;

TEST_CASE("parse_args handles defaults, flags, globs, and AMIOM_OPBENCH_ARGS") {
    SUBCASE("empty args") {
        const std::vector<std::string> cli;
        const auto parsed = parse_args(cli);
        CHECK(parsed.ok());
        CHECK_FALSE(parsed.help);
        CHECK_FALSE(parsed.list);
        CHECK_FALSE(parsed.reps.has_value());
        CHECK(parsed.globs.empty());
    }

    SUBCASE("--help and -h") {
        CHECK(parse_args(std::vector<std::string>{"--help"}).help);
        CHECK(parse_args(std::vector<std::string>{"-h"}).help);
        CHECK(parse_args(std::vector<std::string>{"--list", "--help"}).help);
    }

    SUBCASE("--list, --reps, and positional globs") {
        const std::vector<std::string> cli{"--list", "--reps", "7", "add/*", "matmul/*f16*"};
        const auto parsed = parse_args(cli);
        REQUIRE(parsed.ok());
        CHECK(parsed.list);
        REQUIRE(parsed.reps.has_value());
        CHECK(*parsed.reps == 7);
        CHECK(parsed.globs == std::vector<std::string>{"add/*", "matmul/*f16*"});
    }

    SUBCASE("AMIOM_OPBENCH_ARGS is whitespace-split and appended after argv") {
        const std::vector<std::string> cli{"--reps", "5", "add/*"};
        const auto parsed = parse_args(cli, "  --list\t--reps 3   matmul/*f16*  ");
        REQUIRE(parsed.ok());
        CHECK(parsed.list);
        REQUIRE(parsed.reps.has_value());
        CHECK(*parsed.reps == 3);
        CHECK(parsed.globs == std::vector<std::string>{"add/*", "matmul/*f16*"});
    }

    SUBCASE("invalid --reps fails with error") {
        CHECK_FALSE(parse_args(std::vector<std::string>{"--reps"}).ok());
        CHECK_FALSE(parse_args(std::vector<std::string>{"--reps", "0"}).ok());
        CHECK_FALSE(parse_args(std::vector<std::string>{"--reps", "-3"}).ok());
        CHECK_FALSE(parse_args(std::vector<std::string>{"--reps", "10abc"}).ok());
        CHECK_FALSE(parse_args(std::vector<std::string>{"--reps", "abc"}).ok());
        CHECK_FALSE(parse_args(std::vector<std::string>{"--reps", "99999999999999"}).ok());
    }

    SUBCASE("unknown option fails with error") {
        const auto parsed = parse_args(std::vector<std::string>{"--bogus"});
        CHECK_FALSE(parsed.ok());
        CHECK(parsed.error.find("--bogus") != std::string::npos);
    }
}

TEST_CASE("find_duplicate_name detects repeated bench names") {
    const std::vector<std::string> unique{"add/f32-1m", "add/bf16-1m", "matmul/f16-512x512x512"};
    CHECK_FALSE(amiom::perf::find_duplicate_name(unique).has_value());

    const std::vector<std::string> dup{"add/f32-1m", "matmul/f16-512x512x512", "add/f32-1m"};
    const auto found = amiom::perf::find_duplicate_name(dup);
    REQUIRE(found.has_value());
    CHECK(*found == "add/f32-1m");
}

TEST_CASE("select_benches filters by fnmatch globs and rejects unmatched globs") {
    const std::vector<std::string> names{
        "add/f32-1m",
        "add/f16-16m",
        "matmul/f32-32x1024x1024",
        "matmul/f16-512x512x512",
    };

    SUBCASE("empty globs selects all in table order") {
        const auto sel = amiom::perf::select_benches(names, {});
        REQUIRE(sel.ok());
        CHECK(sel.indices == std::vector<std::size_t>{0, 1, 2, 3});
    }

    SUBCASE("single and multiple globs deduplicate and preserve table order") {
        const std::vector<std::string> globs{"matmul/*f16*", "add/*"};
        const auto sel = amiom::perf::select_benches(names, globs);
        REQUIRE(sel.ok());
        CHECK(sel.indices == std::vector<std::size_t>{0, 1, 3});
    }

    SUBCASE("unmatched glob returns error naming the glob") {
        const std::vector<std::string> globs{"add/*", "no_match/*"};
        const auto sel = amiom::perf::select_benches(names, globs);
        CHECK_FALSE(sel.ok());
        CHECK(sel.error.find("no_match/*") != std::string::npos);
    }
}

TEST_CASE("summarize_samples computes median, min, GB/s, and TFLOP/s") {
    // 5 unsorted samples: sorted -> {100, 150, 200, 250, 400}, min = 100 us, median = 200 us.
    // 200 us = 2e-4 s.
    // bytes = 12e6 -> 12e6 / 2e-4 = 60e9 B/s = 60.0 GB/s.
    // flops = 2e9 -> 2e9 / 2e-4 = 10e12 FLOP/s = 10.0 TFLOP/s.
    const auto summary = amiom::perf::summarize_samples({250.0, 100.0, 400.0, 200.0, 150.0}, 12e6, 2e9);
    CHECK(summary.min_us == doctest::Approx(100.0));
    CHECK(summary.median_us == doctest::Approx(200.0));
    CHECK(summary.gb_per_s == doctest::Approx(60.0));
    CHECK(summary.tflops == doctest::Approx(10.0));

    SUBCASE("zero bytes or flops leaves corresponding throughput at 0") {
        const auto mem_only = amiom::perf::summarize_samples({50.0, 100.0, 150.0}, 10e6, 0.0);
        CHECK(mem_only.gb_per_s == doctest::Approx(100.0));
        CHECK(mem_only.tflops == doctest::Approx(0.0));
    }

    SUBCASE("empty samples throws") {
        CHECK_THROWS_AS((void)amiom::perf::summarize_samples({}, 10e6, 0.0), std::invalid_argument);
    }
}

TEST_CASE("format_machine_state parses /proc/loadavg and /proc/pressure/io with safe fallback") {
    const char* loadavg = "0.42 0.35 0.28 1/512 12345\n";
    const char* pressure =
        "some avg10=0.00 avg60=0.10 avg300=0.05 total=100\n"
        "full avg10=0.00 avg60=1.25 avg300=0.50 total=200\n";
    CHECK(amiom::perf::format_machine_state(loadavg, pressure) == "1-min load 0.42, io full avg60 1.25");

    SUBCASE("missing or malformed inputs fall back safely") {
        CHECK(amiom::perf::format_machine_state("", "") == "1-min load n/a, io full avg60 n/a");
        CHECK(
            amiom::perf::format_machine_state("1.50 1.00", "some avg10=0.00\n") ==
            "1-min load 1.50, io full avg60 n/a");
    }
}
