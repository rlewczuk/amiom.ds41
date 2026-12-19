// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace amiom {

class GgufSet;
enum class Matrix : std::uint8_t;

// Maximum UE8M0 scale byte safe for RDNA4 / FP32-safe scaling without overflow or NaN.
inline constexpr std::uint8_t kMaxSafeUe8m0 = 246;
inline constexpr std::uint8_t kUe8m0Nan = 255;

struct Ue8m0ScanResult {
    std::uint64_t total_scales = 0;
    std::uint64_t violations = 0;
    std::uint64_t nan_count = 0;
    std::uint8_t max_scale = 0;
    std::uint64_t first_bad_index = 0;
    std::uint8_t first_bad_scale = 0;

    [[nodiscard]] bool ok() const noexcept { return violations == 0; }
};

[[nodiscard]] Ue8m0ScanResult scan_ue8m0_scales(
    std::span<const std::uint8_t> scales, std::uint8_t max_safe = kMaxSafeUe8m0) noexcept;

// Scans byte 0 of each 17-byte block_mxfp4 block. Throws std::invalid_argument if bytes.size() % 17 != 0.
[[nodiscard]] Ue8m0ScanResult scan_mxfp4_blocks_ue8m0(
    std::span<const std::byte> bytes, std::uint8_t max_safe = kMaxSafeUe8m0);

// Scans bytes 256..263 of each 264-byte native Engram row. Throws std::invalid_argument if bytes.size() % 264 != 0.
[[nodiscard]] Ue8m0ScanResult scan_engram_rows_ue8m0(
    std::span<const std::byte> bytes, std::uint8_t max_safe = kMaxSafeUe8m0);

// Reads an MXFP4 expert slice from `set` and validates all UE8M0 scales <= max_safe.
// Throws LoadError if the tensor is not MXFP4 or any scale exceeds max_safe.
Ue8m0ScanResult validate_mxfp4_tensor_ue8m0(
    const GgufSet& set, int layer, Matrix matrix, int expert, std::uint8_t max_safe = kMaxSafeUe8m0);

}  // namespace amiom
