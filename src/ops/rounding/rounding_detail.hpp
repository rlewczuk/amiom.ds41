// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/rounding.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::uint32_t kRoundingBlockThreads = 256u;
inline constexpr std::uint32_t kMaxRoundingGridX = 65535u;

enum class CompactKvKind : std::uint8_t {
    SwaKvFp8,
    IndexKFp4,
    CompressedKvFp4,
};

struct CompactKvLayout {
    std::size_t in_cols = 0;
    std::size_t out_row_bytes = 0;
    std::size_t code_bytes = 0;
    std::size_t scale_bytes = 0;
    std::size_t block_size = 0;
    RoundingMode mode = RoundingMode::Fp8E8m0;
};

[[nodiscard]] constexpr CompactKvLayout compact_kv_layout(CompactKvKind kind) noexcept {
    switch (kind) {
        case CompactKvKind::SwaKvFp8:
            return CompactKvLayout{
                .in_cols = 512u,
                .out_row_bytes = kSwaKvFp8RowBytes,
                .code_bytes = 512u,
                .scale_bytes = 16u,
                .block_size = 32u,
                .mode = RoundingMode::Fp8E8m0,
            };
        case CompactKvKind::IndexKFp4:
            return CompactKvLayout{
                .in_cols = 128u,
                .out_row_bytes = kIndexKFp4RowBytes,
                .code_bytes = 64u,
                .scale_bytes = 4u,
                .block_size = 32u,
                .mode = RoundingMode::Fp4E8m0,
            };
        case CompactKvKind::CompressedKvFp4:
            return CompactKvLayout{
                .in_cols = 512u,
                .out_row_bytes = kCompressedKvFp4RowBytes,
                .code_bytes = 256u,
                .scale_bytes = 32u,
                .block_size = 16u,
                .mode = RoundingMode::Fp4E4m3,
            };
    }
    return CompactKvLayout{};
}

struct RoundingLaunchConfig {
    std::uint32_t grid_x = 0;
    std::uint32_t block_x = 0;
    bool use_fast_dpp = false;

    [[nodiscard]] bool operator==(const RoundingLaunchConfig&) const = default;
};

struct RoundingTensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
    const Shape* shape = nullptr;
    DataType dtype = DataType::BF16;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

struct QuantizedOutputSpec {
    Shape codes_shape;
    DataType codes_dtype = DataType::U8;
    Shape scales_shape;
    DataType scales_dtype = DataType::U8;
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t total_blocks = 0;
};

[[nodiscard]] RoundingLaunchConfig compute_rounding_launch_config(std::size_t total_blocks, std::size_t block_size);

[[nodiscard]] QuantizedOutputSpec validate_round_inputs(
    const RoundingTensorMeta& x,
    RoundingMode mode,
    std::size_t block_size,
    const RoundingTensorMeta* out,
    const void* stream_device);

[[nodiscard]] QuantizedOutputSpec validate_quantize_inputs(
    const RoundingTensorMeta& x,
    RoundingMode mode,
    std::size_t block_size,
    const RoundingTensorMeta* codes_out,
    const RoundingTensorMeta* scales_out,
    const void* stream_device);

[[nodiscard]] std::size_t validate_pack_kv_inputs(
    const RoundingTensorMeta& x, CompactKvKind kind, const RoundingTensorMeta* out, const void* stream_device);

void launch_round_activations_kernel(
    const void* x,
    void* out,
    std::size_t total_blocks,
    std::size_t block_size,
    RoundingMode mode,
    RoundingLaunchConfig config,
    hipStream_t stream);

void launch_quantize_activations_kernel(
    const void* x,
    void* codes_out,
    void* scales_out,
    std::size_t total_blocks,
    std::size_t block_size,
    RoundingMode mode,
    RoundingLaunchConfig config,
    hipStream_t stream);

void launch_pack_kv_rows_kernel(
    const void* x, void* out, std::size_t rows, CompactKvKind kind, RoundingLaunchConfig config, hipStream_t stream);

}  // namespace amiom::ops::detail
