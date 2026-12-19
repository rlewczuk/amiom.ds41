// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>
#include <hip/hip_runtime.h>

#include <string>

TEST_CASE("single GPU smoke test reports at least one gfx1201 device") {
    int count = 0;
    const hipError_t err = hipGetDeviceCount(&count);
    REQUIRE(err == hipSuccess);
    REQUIRE(count >= 1);

    hipDeviceProp_t prop{};
    REQUIRE(hipGetDeviceProperties(&prop, 0) == hipSuccess);
    const std::string arch(prop.gcnArchName);
    CHECK(arch.find("gfx1201") != std::string::npos);
}
