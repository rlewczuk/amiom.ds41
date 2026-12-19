// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/row_write.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ops/row_write/row_write_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace detail {

namespace {

constexpr const char* kOpName = "amiom::ops::row_write";

[[nodiscard]] bool ranges_overlap(const RowWriteTensorMeta& lhs, const RowWriteTensorMeta& rhs) noexcept {
    if (lhs.buffer == nullptr || lhs.buffer != rhs.buffer) {
        return false;
    }
    if (lhs.byte_size == 0u || rhs.byte_size == 0u) {
        return false;
    }
    if (lhs.byte_offset < rhs.byte_offset) {
        return lhs.byte_size > rhs.byte_offset - lhs.byte_offset;
    }
    return rhs.byte_size > lhs.byte_offset - rhs.byte_offset;
}

void validate_initialized_row_major(const RowWriteTensorMeta& meta, const char* tensor_name) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(std::string(kOpName) + ": " + tensor_name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string(kOpName) + ": " + tensor_name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
}

[[nodiscard]] std::size_t compute_row_bytes(const Shape& shape, const DTypeInfo& info) {
    const auto dims = shape.dims();
    for (std::size_t i = 1u; i < dims.size(); ++i) {
        if (dims[i] == 0u) {
            return 0u;
        }
    }

    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    std::size_t trailing_elems = 1u;
    for (std::size_t i = 1u; i < dims.size(); ++i) {
        if (trailing_elems > kMax / dims[i]) {
            throw std::overflow_error(
                std::string(kOpName) + ": row element count overflow for shape " + shape.to_string());
        }
        trailing_elems *= dims[i];
    }

    if (trailing_elems > kMax / info.block_bytes) {
        throw std::overflow_error(
            std::string(kOpName) + ": row byte size overflow for dtype " + std::string(info.name) + " and shape " +
            shape.to_string());
    }
    return trailing_elems * info.block_bytes;
}

}  // namespace

RowWritePath select_row_write_path(std::size_t row_bytes, std::uintptr_t src_addr, std::uintptr_t dst_addr) noexcept {
    if (row_bytes == 0u) {
        return RowWritePath::Byte1;
    }
    if ((row_bytes % 16u) == 0u && (src_addr % 16u) == 0u && (dst_addr % 16u) == 0u) {
        return RowWritePath::Vec16;
    }
    if ((row_bytes % 4u) == 0u && (src_addr % 4u) == 0u && (dst_addr % 4u) == 0u) {
        return RowWritePath::Vec4;
    }
    return RowWritePath::Byte1;
}

RowWriteLaunchConfig compute_row_write_launch_config(
    std::size_t src_rows, std::size_t dst_rows, std::size_t units_per_row) noexcept {
    if (src_rows == 0u || dst_rows == 0u || units_per_row == 0u) {
        return RowWriteLaunchConfig{0u, 0u, 0u};
    }

    const std::size_t capped_units = (units_per_row > static_cast<std::size_t>(kRowWriteMaxBlockThreads))
                                         ? static_cast<std::size_t>(kRowWriteMaxBlockThreads)
                                         : units_per_row;
    const std::uint32_t block_x = static_cast<std::uint32_t>(
        ((capped_units + static_cast<std::size_t>(kRowWriteWaveSize) - 1u) /
         static_cast<std::size_t>(kRowWriteWaveSize)) *
        static_cast<std::size_t>(kRowWriteWaveSize));

    const std::size_t needed_x = (units_per_row - 1u) / static_cast<std::size_t>(block_x) + 1u;
    const std::uint32_t grid_x = (needed_x > static_cast<std::size_t>(kMaxRowWriteGridX))
                                     ? kMaxRowWriteGridX
                                     : static_cast<std::uint32_t>(needed_x);
    const std::uint32_t grid_y = (src_rows > static_cast<std::size_t>(kMaxRowWriteGridY))
                                     ? kMaxRowWriteGridY
                                     : static_cast<std::uint32_t>(src_rows);
    return RowWriteLaunchConfig{grid_x, grid_y, block_x};
}

RowWritePlan validate_row_write_inputs(
    const RowWriteTensorMeta& src,
    const RowWriteTensorMeta& row_ids,
    const RowWriteTensorMeta* dst,
    std::size_t alloc_dst_rows,
    std::int64_t row_offset,
    const void* stream_device) {
    validate_initialized_row_major(src, "src");
    validate_initialized_row_major(row_ids, "row_ids");

    const DTypeInfo& src_info = dtype_info(src.dtype);
    if (src_info.is_quantized) {
        throw std::invalid_argument(
            std::string(kOpName) + ": quantized dtype " + std::string(src_info.name) + " is not supported");
    }
    if ((src.byte_offset % src_info.alignment) != 0u) {
        throw std::invalid_argument(
            std::string(kOpName) + ": src byte_offset " + std::to_string(src.byte_offset) + " is not aligned to " +
            std::to_string(src_info.alignment) + " bytes for dtype " + std::string(src_info.name));
    }

    if (row_ids.dtype != DataType::I32) {
        throw std::invalid_argument(
            std::string(kOpName) + ": row_ids must have dtype I32, got " + std::string(dtype_name(row_ids.dtype)));
    }
    const std::size_t i32_align = dtype_info(DataType::I32).alignment;
    if ((row_ids.byte_offset % i32_align) != 0u) {
        throw std::invalid_argument(
            std::string(kOpName) + ": row_ids byte_offset " + std::to_string(row_ids.byte_offset) +
            " is not 4-byte aligned for I32");
    }

    if (src.shape->rank() < 2u) {
        throw std::invalid_argument(
            std::string(kOpName) + ": src must have rank >= 2, got shape " + src.shape->to_string());
    }
    if (row_ids.shape->rank() != 1u) {
        throw std::invalid_argument(
            std::string(kOpName) + ": row_ids must have rank 1, got shape " + row_ids.shape->to_string());
    }

    const std::size_t src_rows = (*src.shape)[0];
    if ((*row_ids.shape)[0] != src_rows) {
        throw std::invalid_argument(
            std::string(kOpName) + ": row_ids length " + std::to_string((*row_ids.shape)[0]) +
            " does not match src rows " + std::to_string(src_rows));
    }

    if (row_offset < 0) {
        throw std::invalid_argument(
            std::string(kOpName) + ": row_offset must be non-negative, got " + std::to_string(row_offset));
    }

    if (row_ids.device != src.device) {
        throw std::invalid_argument(std::string(kOpName) + ": row_ids must reside on the same device as src");
    }
    if (stream_device != nullptr && stream_device != src.device) {
        throw std::invalid_argument(std::string(kOpName) + ": stream must belong to the same device as src");
    }

    const std::size_t row_bytes = compute_row_bytes(*src.shape, src_info);

    std::size_t dst_rows = alloc_dst_rows;
    std::uintptr_t dst_addr = 0u;
    Shape dst_shape;

    if (dst != nullptr) {
        validate_initialized_row_major(*dst, "dst");
        if (dst->dtype != src.dtype) {
            throw std::invalid_argument(
                std::string(kOpName) + ": dtype mismatch between src (" + std::string(src_info.name) + ") and dst (" +
                std::string(dtype_name(dst->dtype)) + ")");
        }
        if ((dst->byte_offset % src_info.alignment) != 0u) {
            throw std::invalid_argument(
                std::string(kOpName) + ": dst byte_offset " + std::to_string(dst->byte_offset) + " is not aligned to " +
                std::to_string(src_info.alignment) + " bytes for dtype " + std::string(src_info.name));
        }
        if (dst->shape->rank() != src.shape->rank()) {
            throw std::invalid_argument(
                std::string(kOpName) + ": rank mismatch between src " + src.shape->to_string() + " and dst " +
                dst->shape->to_string());
        }
        for (std::size_t i = 1u; i < src.shape->rank(); ++i) {
            if ((*dst->shape)[i] != (*src.shape)[i]) {
                throw std::invalid_argument(
                    std::string(kOpName) + ": trailing dimension mismatch between src " + src.shape->to_string() +
                    " and dst " + dst->shape->to_string());
            }
        }
        if (dst->device != src.device) {
            throw std::invalid_argument(std::string(kOpName) + ": dst must reside on the same device as src");
        }
        if (ranges_overlap(src, *dst)) {
            throw std::invalid_argument(std::string(kOpName) + ": src must not alias dst");
        }
        if (ranges_overlap(row_ids, *dst)) {
            throw std::invalid_argument(std::string(kOpName) + ": row_ids must not alias dst");
        }

        dst_rows = (*dst->shape)[0];
        dst_shape = *dst->shape;
        dst_addr = dst->data_addr;
    } else {
        if (dst_rows > 0u && row_bytes > std::numeric_limits<std::size_t>::max() / dst_rows) {
            throw std::overflow_error(std::string(kOpName) + ": destination byte size overflow");
        }
        const auto src_dims = src.shape->dims();
        std::vector<std::size_t> dst_dims(src_dims.begin(), src_dims.end());
        dst_dims[0] = dst_rows;
        dst_shape = Shape(std::move(dst_dims));
    }

    const RowWritePath path = select_row_write_path(row_bytes, src.data_addr, dst_addr);
    const std::size_t units_per_row = row_bytes / row_write_unit_bytes(path);
    const RowWriteLaunchConfig launch = compute_row_write_launch_config(src_rows, dst_rows, units_per_row);
    const bool is_noop = (src_rows == 0u || dst_rows == 0u || row_bytes == 0u);

    return RowWritePlan{
        .dst_shape = std::move(dst_shape),
        .src_rows = src_rows,
        .dst_rows = dst_rows,
        .row_bytes = row_bytes,
        .units_per_row = units_per_row,
        .path = path,
        .launch = launch,
        .is_noop = is_noop,
    };
}

}  // namespace detail

namespace {

[[nodiscard]] detail::RowWriteTensorMeta extract_meta(const Tensor& tensor) noexcept {
    const auto& buf = tensor.buffer();
    const bool has_buf = static_cast<bool>(buf);
    return detail::RowWriteTensorMeta{
        .has_buffer = has_buf,
        .buffer = buf.get(),
        .byte_offset = tensor.byte_offset(),
        .byte_size = tensor.byte_size(),
        .data_addr = reinterpret_cast<std::uintptr_t>(tensor.data()),
        .shape = &tensor.shape(),
        .dtype = tensor.dtype(),
        .layout = tensor.layout(),
        .device = has_buf ? static_cast<const void*>(&tensor.device()) : nullptr,
    };
}

}  // namespace

Tensor row_write(
    const Tensor& src, const Tensor& row_ids, std::size_t dst_rows, std::int64_t row_offset, Stream* stream) {
    const detail::RowWriteTensorMeta src_meta = extract_meta(src);
    const detail::RowWriteTensorMeta ids_meta = extract_meta(row_ids);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    const detail::RowWritePlan plan =
        detail::validate_row_write_inputs(src_meta, ids_meta, nullptr, dst_rows, row_offset, stream_device);

    Stream& target_stream = (stream != nullptr) ? *stream : src.device().compute_stream();
    Tensor dst = zeros(plan.dst_shape, src.dtype(), src.device(), &target_stream, StorageLayout::RowMajor);
    if (plan.is_noop) {
        return dst;
    }

    const detail::RowWritePath path = detail::select_row_write_path(
        plan.row_bytes, reinterpret_cast<std::uintptr_t>(src.data()), reinterpret_cast<std::uintptr_t>(dst.data()));
    const std::size_t units_per_row = plan.row_bytes / detail::row_write_unit_bytes(path);
    const detail::RowWriteLaunchConfig launch =
        detail::compute_row_write_launch_config(plan.src_rows, plan.dst_rows, units_per_row);

    amiom::detail::ScopedDevice guard(src.device().ordinal());
    detail::launch_row_write_kernel(
        src.data(),
        row_ids.data_as<std::int32_t>(),
        dst.data(),
        plan.src_rows,
        plan.dst_rows,
        units_per_row,
        static_cast<std::uint64_t>(row_offset),
        path,
        launch,
        target_stream.raw());
    return dst;
}

void row_write(const Tensor& src, const Tensor& row_ids, Tensor& dst, std::int64_t row_offset, Stream* stream) {
    const detail::RowWriteTensorMeta src_meta = extract_meta(src);
    const detail::RowWriteTensorMeta ids_meta = extract_meta(row_ids);
    const detail::RowWriteTensorMeta dst_meta = extract_meta(dst);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    const detail::RowWritePlan plan =
        detail::validate_row_write_inputs(src_meta, ids_meta, &dst_meta, 0u, row_offset, stream_device);
    if (plan.is_noop) {
        return;
    }

    Stream& target_stream = (stream != nullptr) ? *stream : src.device().compute_stream();
    amiom::detail::ScopedDevice guard(src.device().ordinal());
    detail::launch_row_write_kernel(
        src.data(),
        row_ids.data_as<std::int32_t>(),
        dst.data(),
        plan.src_rows,
        plan.dst_rows,
        plan.units_per_row,
        static_cast<std::uint64_t>(row_offset),
        plan.path,
        plan.launch,
        target_stream.raw());
}

}  // namespace amiom::ops
