// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <string>

#include "amiom/amiom.hpp"
#include "temp_dir.hpp"
#include "time_bound.hpp"

TEST_CASE("amiom::build_info reports project version and ROCm version") {
    const amiom::BuildInfo info = amiom::build_info();
    REQUIRE(info.version != nullptr);
    REQUIRE(info.git_commit != nullptr);
    REQUIRE(info.rocm_version != nullptr);
    CHECK(std::string(info.version) == "0.0.1");
    CHECK(!std::string(info.git_commit).empty());
    CHECK(!std::string(info.rocm_version).empty());
}

TEST_CASE("TempDir creates, writes, and cleans up on destruction") {
    std::filesystem::path created_dir;
    {
        const amiom::test::TempDir dir;
        created_dir = dir.root();
        REQUIRE(std::filesystem::exists(created_dir));
        const auto file_path = dir.write("hello.txt", "amiom");
        REQUIRE(std::filesystem::exists(file_path));

        std::ifstream in(file_path);
        std::string content;
        std::getline(in, content);
        CHECK(content == "amiom");
    }
    CHECK(!std::filesystem::exists(created_dir));
}

TEST_CASE("CpuTimer measures non-negative thread CPU time and time_scale is positive") {
    const amiom::test::CpuTimer timer;
    volatile int sum = 0;
    for (int i = 0; i < 10000; ++i) {
        sum += i;
    }
    CHECK(sum > 0);
    CHECK(timer.seconds() >= 0.0);
    CHECK(timer.ms() >= 0.0);
    CHECK(amiom::test::time_scale() >= 1.0);
}
