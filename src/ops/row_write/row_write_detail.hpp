// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/row_write.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::uint32_t kRowWriteWaveSize = 32u;
inline constexpr std::uint32_t kRowWriteMaxBlockThreads = 256u;
inline constexpr std::uint32_t kMaxRowWriteGridX = 65535u;
inline constexpr std::uint32_t kMaxRowWriteGridY = 65535u;

enum class RowWritePath : std::uint8_t {
    Vec16,
    Vec4,
    Byte1,
};

[[nodiscard]] constexpr std::size_t row_write_unit_bytes(RowWritePath path) noexcept {
    switch (path) {
        case RowWritePath::Vec16: return 16u;
        case RowWritePath::Vec4: return 4u;
        case RowWritePath::Byte1: return 1u;
    }
    return 1u;
}

struct RowWriteLaunchConfig {
    std::uint32_t grid_x = 0;
    std::uint32_t grid_y = 0;
    std::uint32_t block_x = 0;

    [[nodiscard]] bool operator==(const RowWriteLaunchConfig&) const = default;
};

struct RowWriteTensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
    std::uintptr_t data_addr = 0;
    const Shape* shape = nullptr;
    DataType dtype = DataType::U8;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

struct RowWritePlan {
    Shape dst_shape;
    std::size_t src_rows = 0;
    std::size_t dst_rows = 0;
    std::size_t row_bytes = 0;
    std::size_t units_per_row = 0;
    RowWritePath path = RowWritePath::Byte1;
    RowWriteLaunchConfig launch{};
    bool is_noop = false;
};

[[nodiscard]] RowWritePath select_row_write_path(
    std::size_t row_bytes, std::uintptr_t src_addr, std::uintptr_t dst_addr) noexcept;

[[nodiscard]] RowWriteLaunchConfig compute_row_write_launch_config(
    std::size_t src_rows, std::size_t dst_rows, std::size_t units_per_row) noexcept;

[[nodiscard]] RowWritePlan validate_row_write_inputs(
    const RowWriteTensorMeta& src,
    const RowWriteTensorMeta& row_ids,
    const RowWriteTensorMeta* dst,
    std::size_t alloc_dst_rows,
    std::int64_t row_offset,
    const void* stream_device);

void launch_row_write_kernel(
    const void* src,
    const std::int32_t* row_ids,
    void* dst,
    std::size_t src_rows,
    std::size_t dst_rows,
    std::size_t units_per_row,
    std::uint64_t row_offset,
    RowWritePath path,
    RowWriteLaunchConfig config,
    hipStream_t stream);

}  // namespace amiom::ops::detail
