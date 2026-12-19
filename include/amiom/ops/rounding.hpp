// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

enum class RoundingMode : std::uint8_t {
    Fp8E8m0,
    Fp4E8m0,
    Fp4E4m3,
};

struct QuantizedActivations {
    Tensor codes;
    Tensor scales;
};

inline constexpr std::size_t kSwaKvFp8RowBytes = 528;
inline constexpr std::size_t kIndexKFp4RowBytes = 68;
inline constexpr std::size_t kCompressedKvFp4RowBytes = 288;

[[nodiscard]] constexpr std::size_t default_block_size(RoundingMode mode) noexcept {
    switch (mode) {
        case RoundingMode::Fp8E8m0: return 32u;
        case RoundingMode::Fp4E8m0: return 32u;
        case RoundingMode::Fp4E4m3: return 16u;
    }
    return 0u;
}

[[nodiscard]] Tensor round_activations(
    const Tensor& x, RoundingMode mode, std::size_t block_size, Stream* stream = nullptr);

void round_activations(
    const Tensor& x, RoundingMode mode, std::size_t block_size, Tensor& out, Stream* stream = nullptr);

[[nodiscard]] QuantizedActivations quantize_activations(
    const Tensor& x, RoundingMode mode, std::size_t block_size, Stream* stream = nullptr);

void quantize_activations(
    const Tensor& x,
    RoundingMode mode,
    std::size_t block_size,
    Tensor& codes_out,
    Tensor& scales_out,
    Stream* stream = nullptr);

[[nodiscard]] Tensor pack_swa_kv_rows(const Tensor& x, Stream* stream = nullptr);
void pack_swa_kv_rows(const Tensor& x, Tensor& out, Stream* stream = nullptr);

[[nodiscard]] Tensor pack_index_k_rows(const Tensor& x, Stream* stream = nullptr);
void pack_index_k_rows(const Tensor& x, Tensor& out, Stream* stream = nullptr);

[[nodiscard]] Tensor pack_compressed_kv_rows(const Tensor& x, Stream* stream = nullptr);
void pack_compressed_kv_rows(const Tensor& x, Tensor& out, Stream* stream = nullptr);

}  // namespace amiom::ops
