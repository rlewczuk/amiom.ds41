// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>
#include <hip/hip_runtime.h>

#include <string>

TEST_CASE("multi-GPU smoke test reports exactly two gfx1201 devices") {
    int count = 0;
    const hipError_t err = hipGetDeviceCount(&count);
    REQUIRE(err == hipSuccess);
    REQUIRE(count == 2);

    for (int dev = 0; dev < 2; ++dev) {
        hipDeviceProp_t prop{};
        REQUIRE(hipGetDeviceProperties(&prop, dev) == hipSuccess);
        const std::string arch(prop.gcnArchName);
        CHECK(arch.find("gfx1201") != std::string::npos);
    }
}
