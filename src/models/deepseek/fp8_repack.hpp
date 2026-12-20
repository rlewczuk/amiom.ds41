// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace amiom::model::detail {

struct Fp8RepackResult {
    bool exact = false;
    std::size_t n = 0;
    std::size_t k = 0;
    std::size_t scale_rows = 0;  // ceil(n / 32)
    std::size_t scale_cols = 0;  // k / 32
    std::vector<std::uint8_t> codes;
    std::vector<std::uint8_t> scales;
};

// Attempts lossless BF16 [N, K] -> F8_E4M3 [N, K] + UE8M0 [ceil(N/32), K/32] (32x32 tiles, UE8M0 <= 246).
// Returns exact=true iff K % 32 == 0 and every element round-trips bitwise back to src_bf16 (-0 == +0).
[[nodiscard]] Fp8RepackResult repack_bf16_to_fp8(
    std::span<const std::uint16_t> src_bf16, std::size_t n, std::size_t k, std::size_t max_threads = 0);

}  // namespace amiom::model::detail
