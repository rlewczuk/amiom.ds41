// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <limits>
#include <stdexcept>
#include <string>

#include "amiom/error.hpp"
#include "amiom/tensor.hpp"

TEST_CASE("HipError stores hipError_t code and formats name and description") {
    const amiom::HipError err(hipErrorInvalidValue, "bad argument");
    CHECK(err.code() == hipErrorInvalidValue);

    const std::string msg(err.what());
    CHECK(msg.find("hipErrorInvalidValue") != std::string::npos);
    CHECK(msg.find("bad argument") != std::string::npos);
}

TEST_CASE("HipError with source location includes expression, file, and line") {
    const amiom::HipError err(hipErrorOutOfMemory, "hipMalloc(&ptr, n)", "buffer.cpp", 42);
    CHECK(err.code() == hipErrorOutOfMemory);

    const std::string msg(err.what());
    CHECK(msg.find("hipErrorOutOfMemory") != std::string::npos);
    CHECK(msg.find("hipMalloc(&ptr, n)") != std::string::npos);
    CHECK(msg.find("buffer.cpp:42") != std::string::npos);
}

TEST_CASE("AMIOM_HIP_CHECK succeeds on hipSuccess and throws HipError on failure") {
    int calls = 0;
    auto ok = [&]() -> hipError_t {
        ++calls;
        return hipSuccess;
    };
    CHECK_NOTHROW([&]() { AMIOM_HIP_CHECK(ok()); }());
    CHECK(calls == 1);

    auto fail = [&]() -> hipError_t {
        ++calls;
        return hipErrorInvalidDevice;
    };
    try {
        AMIOM_HIP_CHECK(fail());
        FAIL("expected amiom::HipError");
    } catch (const amiom::HipError& e) {
        CHECK(e.code() == hipErrorInvalidDevice);
        const std::string msg(e.what());
        CHECK(msg.find("hipErrorInvalidDevice") != std::string::npos);
        CHECK(msg.find("fail()") != std::string::npos);
    }
    CHECK(calls == 2);
}

TEST_CASE("Host view range validation checks alignment, bounds, and overflow") {
    CHECK(amiom::detail::validate_view_range(0, 0, 64, 4, 64) == 0);
    CHECK(amiom::detail::validate_view_range(16, 16, 32, 4, 64) == 32);
    CHECK(amiom::detail::validate_view_range(64, 0, 0, 4, 64) == 64);

    // Misaligned absolute offset.
    CHECK_THROWS_AS((void)amiom::detail::validate_view_range(0, 2, 16, 4, 64), std::invalid_argument);
    CHECK_THROWS_AS((void)amiom::detail::validate_view_range(2, 0, 16, 4, 64), std::invalid_argument);

    // Out-of-bounds offset or length.
    CHECK_THROWS_AS((void)amiom::detail::validate_view_range(0, 68, 0, 4, 64), std::invalid_argument);
    CHECK_THROWS_AS((void)amiom::detail::validate_view_range(0, 32, 36, 4, 64), std::invalid_argument);

    // Addition overflow.
    constexpr auto kMax = std::numeric_limits<std::size_t>::max();
    CHECK_THROWS_AS((void)amiom::detail::validate_view_range(kMax, 4, 4, 4, kMax), std::invalid_argument);
    CHECK_THROWS_AS((void)amiom::detail::validate_view_range(0, 16, kMax, 4, kMax), std::invalid_argument);
}

TEST_CASE("Host transfer range validation checks bounds and overflow") {
    CHECK_NOTHROW(amiom::detail::validate_transfer_range(64, 0, 64));
    CHECK_NOTHROW(amiom::detail::validate_transfer_range(32, 32, 64));
    CHECK_NOTHROW(amiom::detail::validate_transfer_range(0, 64, 64));

    CHECK_THROWS_AS(amiom::detail::validate_transfer_range(65, 0, 64), std::invalid_argument);
    CHECK_THROWS_AS(amiom::detail::validate_transfer_range(33, 32, 64), std::invalid_argument);
    CHECK_THROWS_AS(amiom::detail::validate_transfer_range(0, 65, 64), std::invalid_argument);

    constexpr auto kMax = std::numeric_limits<std::size_t>::max();
    CHECK_THROWS_AS(amiom::detail::validate_transfer_range(kMax, 1, kMax), std::invalid_argument);
}
