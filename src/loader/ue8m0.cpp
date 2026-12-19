// SPDX-License-Identifier: Apache-2.0

#include "amiom/loader/ue8m0.hpp"

#include <stdexcept>
#include <string>

#include "amiom/loader/error.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/loader/io.hpp"

namespace amiom {

namespace {

constexpr std::size_t kMxfp4BlockBytes = 17;
constexpr std::size_t kEngramRowBytes = 264;
constexpr std::size_t kEngramScalesOffset = 256;
constexpr std::size_t kEngramScalesCount = 8;

void record_scale(Ue8m0ScanResult& out, std::uint64_t idx, std::uint8_t s, std::uint8_t max_safe) noexcept {
    ++out.total_scales;
    if (s > out.max_scale) {
        out.max_scale = s;
    }
    if (s == kUe8m0Nan) {
        ++out.nan_count;
    }
    if (s > max_safe) {
        if (out.violations == 0) {
            out.first_bad_index = idx;
            out.first_bad_scale = s;
        }
        ++out.violations;
    }
}

}  // namespace

Ue8m0ScanResult scan_ue8m0_scales(std::span<const std::uint8_t> scales, std::uint8_t max_safe) noexcept {
    Ue8m0ScanResult out{};
    for (std::size_t i = 0; i < scales.size(); ++i) {
        record_scale(out, static_cast<std::uint64_t>(i), scales[i], max_safe);
    }
    return out;
}

Ue8m0ScanResult scan_mxfp4_blocks_ue8m0(std::span<const std::byte> bytes, std::uint8_t max_safe) {
    if (bytes.size() % kMxfp4BlockBytes != 0) {
        throw std::invalid_argument(
            "scan_mxfp4_blocks_ue8m0: byte length " + std::to_string(bytes.size()) + " is not a multiple of 17");
    }
    Ue8m0ScanResult out{};
    const std::size_t blocks = bytes.size() / kMxfp4BlockBytes;
    for (std::size_t b = 0; b < blocks; ++b) {
        const auto s = static_cast<std::uint8_t>(bytes[b * kMxfp4BlockBytes]);
        record_scale(out, static_cast<std::uint64_t>(b), s, max_safe);
    }
    return out;
}

Ue8m0ScanResult scan_engram_rows_ue8m0(std::span<const std::byte> bytes, std::uint8_t max_safe) {
    if (bytes.size() % kEngramRowBytes != 0) {
        throw std::invalid_argument(
            "scan_engram_rows_ue8m0: byte length " + std::to_string(bytes.size()) + " is not a multiple of 264");
    }
    Ue8m0ScanResult out{};
    const std::size_t rows = bytes.size() / kEngramRowBytes;
    std::uint64_t idx = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t base = r * kEngramRowBytes + kEngramScalesOffset;
        for (std::size_t k = 0; k < kEngramScalesCount; ++k) {
            const auto s = static_cast<std::uint8_t>(bytes[base + k]);
            record_scale(out, idx++, s, max_safe);
        }
    }
    return out;
}

Ue8m0ScanResult validate_mxfp4_tensor_ue8m0(
    const GgufSet& set, int layer, Matrix matrix, int expert, std::uint8_t max_safe) {
    const gguf::Type type = set.expert_type(layer, matrix);
    if (type != gguf::Type::MXFP4) {
        throw LoadError(
            set.metadata().path(),
            "layer " + std::to_string(layer) + " expert " + std::to_string(expert) + " is " +
                std::string(gguf::type_name(type)) + ", expected MXFP4 for UE8M0 validation");
    }
    const FileRange slice = set.expert_slice(layer, matrix, expert);
    io::AlignedBuffer buf;
    const auto bytes = set.read(slice, buf);
    const Ue8m0ScanResult res = scan_mxfp4_blocks_ue8m0(bytes, max_safe);
    if (!res.ok()) {
        throw LoadError(
            set.shard_paths()[slice.file],
            "MXFP4 UE8M0 scale " + std::to_string(res.first_bad_scale) + " exceeds " + std::to_string(max_safe) +
                " at block " + std::to_string(res.first_bad_index) + " (layer " + std::to_string(layer) + ", expert " +
                std::to_string(expert) + ", " + std::to_string(res.violations) + " violations)");
    }
    return res;
}

}  // namespace amiom
