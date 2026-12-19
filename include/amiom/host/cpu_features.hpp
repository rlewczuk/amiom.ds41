// SPDX-License-Identifier: Apache-2.0

#pragma once

// Runtime CPU feature detection for amiom_host_moe via CPUID + XGETBV.
// Built at the baseline (no ISA flags) so checks throw std::runtime_error
// instead of raising SIGILL on unsupported CPUs.

namespace amiom::host {

struct CpuFeatures {
    bool avx2 = false;
    bool fma = false;
    bool f16c = false;
    bool avx_vnni = false;
    bool avx512f = false;
    bool avx512bw = false;
    bool avx512dq = false;
    bool avx512vl = false;
    bool avx512vnni = false;
    bool avx512vpopcntdq = false;
    bool avx512bf16 = false;
};

// Probes the running CPU via CPUID and XGETBV (requiring OS XCR0 ymm_saved = 0x6).
[[nodiscard]] CpuFeatures detect_cpu_features() noexcept;

// Returns the active ScopedCpuFeatures override if present, else detect_cpu_features().
[[nodiscard]] CpuFeatures cpu_features() noexcept;

// Returns the name of the first required Zen-2 feature f lacks ("AVX2", "FMA", or "F16C"),
// or nullptr if all required features are present. Never requires AVX-512 or AVX-VNNI.
[[nodiscard]] const char* missing_avx2_feature(const CpuFeatures& f) noexcept;

// Throws std::runtime_error naming `who` and the missing feature when cpu_features()
// lacks AVX2, FMA, or F16C.
void require_avx2_features(const char* who);

// Test-only RAII override for cpu_features(). Not thread-safe.
class ScopedCpuFeatures {
public:
    explicit ScopedCpuFeatures(const CpuFeatures& fake) noexcept;
    ~ScopedCpuFeatures() noexcept;
    ScopedCpuFeatures(const ScopedCpuFeatures&) = delete;
    ScopedCpuFeatures& operator=(const ScopedCpuFeatures&) = delete;

private:
    const CpuFeatures* previous_;
    CpuFeatures fake_;
};

}  // namespace amiom::host
