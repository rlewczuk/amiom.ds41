// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <stdexcept>
#include <string>

#include "amiom/host/cpu_features.hpp"

using amiom::host::cpu_features;
using amiom::host::CpuFeatures;
using amiom::host::detect_cpu_features;
using amiom::host::missing_avx2_feature;
using amiom::host::require_avx2_features;
using amiom::host::ScopedCpuFeatures;

namespace {

CpuFeatures zen2_features() {
    CpuFeatures f;
    f.avx2 = true;
    f.fma = true;
    f.f16c = true;
    return f;
}

}  // namespace

TEST_SUITE("cpu_features") {
    TEST_CASE("detect_cpu_features reports Zen-2 AVX2+FMA+F16C without AVX-512 or AVX-VNNI") {
        const CpuFeatures f = detect_cpu_features();
        CHECK(f.avx2);
        CHECK(f.fma);
        CHECK(f.f16c);
        CHECK_FALSE(f.avx_vnni);
        CHECK_FALSE(f.avx512f);
        CHECK_FALSE(f.avx512bw);
        CHECK_FALSE(f.avx512dq);
        CHECK_FALSE(f.avx512vl);
        CHECK_FALSE(f.avx512vnni);
        CHECK_FALSE(f.avx512vpopcntdq);
        CHECK_FALSE(f.avx512bf16);
        CHECK(missing_avx2_feature(f) == nullptr);
        CHECK_NOTHROW(require_avx2_features("cpu_features_test"));
    }

    TEST_CASE("missing_avx2_feature requires only AVX2, FMA, and F16C") {
        const CpuFeatures zen2 = zen2_features();
        CHECK(missing_avx2_feature(zen2) == nullptr);

        CpuFeatures no_avx2 = zen2;
        no_avx2.avx2 = false;
        CHECK(std::string(missing_avx2_feature(no_avx2)) == "AVX2");

        CpuFeatures no_fma = zen2;
        no_fma.fma = false;
        CHECK(std::string(missing_avx2_feature(no_fma)) == "FMA");

        CpuFeatures no_f16c = zen2;
        no_f16c.f16c = false;
        CHECK(std::string(missing_avx2_feature(no_f16c)) == "F16C");
    }

    TEST_CASE("ScopedCpuFeatures overrides cpu_features and restores on destruction") {
        const CpuFeatures orig = cpu_features();
        {
            CpuFeatures no_fma = zen2_features();
            no_fma.fma = false;
            const ScopedCpuFeatures guard(no_fma);
            CHECK_FALSE(cpu_features().fma);
            CHECK(cpu_features().avx2);
            CHECK(cpu_features().f16c);

            bool threw = false;
            try {
                require_avx2_features("MXFP4");
            } catch (const std::runtime_error& e) {
                threw = true;
                const std::string msg = e.what();
                CHECK(msg.find("MXFP4") != std::string::npos);
                CHECK(msg.find("FMA") != std::string::npos);
            }
            CHECK(threw);

            // Nested override restores outer override, not real hardware.
            CpuFeatures no_f16c = zen2_features();
            no_f16c.f16c = false;
            {
                const ScopedCpuFeatures inner(no_f16c);
                CHECK(cpu_features().fma);
                CHECK_FALSE(cpu_features().f16c);
                CHECK_THROWS_AS(require_avx2_features("IQ3_XXS"), std::runtime_error);
            }
            CHECK_FALSE(cpu_features().fma);
            CHECK(cpu_features().f16c);
        }
        CHECK(cpu_features().avx2 == orig.avx2);
        CHECK(cpu_features().fma == orig.fma);
        CHECK(cpu_features().f16c == orig.f16c);
    }

    TEST_CASE("require_avx2_features succeeds when AVX-512 and AVX-VNNI are all false") {
        const ScopedCpuFeatures guard(zen2_features());
        CHECK_NOTHROW(require_avx2_features("MXFP4"));
    }
}
