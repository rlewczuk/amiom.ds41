// SPDX-License-Identifier: Apache-2.0

#include "amiom/host/cpu_features.hpp"

#include <cpuid.h>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace amiom::host {

namespace {

const CpuFeatures* fake_features = nullptr;

std::uint64_t xgetbv0() noexcept {
    std::uint32_t lo = 0;
    std::uint32_t hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (static_cast<std::uint64_t>(hi) << 32) | lo;
}

bool bit(unsigned reg, int n) noexcept { return ((reg >> n) & 1U) != 0; }

}  // namespace

CpuFeatures detect_cpu_features() noexcept {
    CpuFeatures f;
    unsigned a = 0;
    unsigned b = 0;
    unsigned c = 0;
    unsigned d = 0;
    if (__get_cpuid(1, &a, &b, &c, &d) == 0) {
        return f;
    }
    const bool osxsave = bit(c, 27);
    const bool avx = bit(c, 28);
    const std::uint64_t xcr0 = osxsave ? xgetbv0() : 0;
    const bool ymm_saved = (xcr0 & 0x6U) == 0x6U;    // SSE and AVX state
    const bool zmm_saved = (xcr0 & 0xe6U) == 0xe6U;  // plus opmask, ZMM_Hi256, Hi16_ZMM
    const bool fma = bit(c, 12);
    const bool f16c = bit(c, 29);

    unsigned a7 = 0;
    unsigned b7 = 0;
    unsigned c7 = 0;
    unsigned d7 = 0;
    if (__get_cpuid_count(7, 0, &a7, &b7, &c7, &d7) == 0) {
        return f;
    }
    unsigned a71 = 0;
    unsigned b71 = 0;
    unsigned c71 = 0;
    unsigned d71 = 0;
    const bool leaf71 = a7 >= 1 && __get_cpuid_count(7, 1, &a71, &b71, &c71, &d71) != 0;
    if (avx && ymm_saved) {
        f.avx2 = bit(b7, 5);
        f.fma = fma;
        f.f16c = f16c;
        f.avx_vnni = leaf71 && bit(a71, 4);
    }
    if (zmm_saved) {
        f.avx512f = bit(b7, 16);
        f.avx512dq = bit(b7, 17);
        f.avx512bw = bit(b7, 30);
        f.avx512vl = bit(b7, 31);
        f.avx512vnni = bit(c7, 11);
        f.avx512vpopcntdq = bit(c7, 14);
        f.avx512bf16 = leaf71 && bit(a71, 5);
    }
    return f;
}

CpuFeatures cpu_features() noexcept { return fake_features != nullptr ? *fake_features : detect_cpu_features(); }

const char* missing_avx2_feature(const CpuFeatures& f) noexcept {
    const std::array<std::pair<bool, const char*>, 3> needed = {{
        {f.avx2, "AVX2"},
        {f.fma, "FMA"},
        {f.f16c, "F16C"},
    }};
    for (const auto& [present, name] : needed) {
        if (!present) {
            return name;
        }
    }
    return nullptr;
}

void require_avx2_features(const char* who) {
    if (const char* missing = missing_avx2_feature(cpu_features())) {
        throw std::runtime_error(
            std::string(who) + ": the CPU lacks " + missing +
            ", which the Zen-2 AVX2 host MoE kernels are compiled for");
    }
}

ScopedCpuFeatures::ScopedCpuFeatures(const CpuFeatures& fake) noexcept : previous_(fake_features), fake_(fake) {
    fake_features = &fake_;
}

ScopedCpuFeatures::~ScopedCpuFeatures() noexcept { fake_features = previous_; }

}  // namespace amiom::host
