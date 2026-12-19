// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <bit>
#include <cstdint>
#include <type_traits>

namespace amiom {

// Pure-host IEEE-754 binary16 brain-float (BF16) scalar value.
// Trivially copyable 2-byte storage with zero HIP/ROCm or TTNN dependencies.
struct BFloat16 {
    std::uint16_t bits = 0;

    // Rounds IEEE-754 float to BF16 using round-to-nearest-even; preserves quiet NaNs
    // (preventing the rounding carry from turning a NaN payload into infinity).
    [[nodiscard]] static constexpr BFloat16 from_float_rne(float v) noexcept {
        const auto u = std::bit_cast<std::uint32_t>(v);
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
            return BFloat16{static_cast<std::uint16_t>((u >> 16) | 0x0040u)};
        }
        return BFloat16{static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16)};
    }

    [[nodiscard]] constexpr float to_float() const noexcept {
        return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }

    constexpr bool operator==(const BFloat16&) const noexcept = default;
};

static_assert(std::is_trivially_copyable_v<BFloat16>);
static_assert(sizeof(BFloat16) == 2 && alignof(BFloat16) == 2);

}  // namespace amiom
