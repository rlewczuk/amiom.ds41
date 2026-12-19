// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/stream_mean.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#include "ops/stream_mean/stream_mean_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace detail {

namespace {

constexpr const char* kStreamMeanOpName = "amiom::ops::stream_mean";
constexpr const char* kStreamExpandOpName = "amiom::ops::stream_expand";

[[nodiscard]] bool is_bf16_or_f32(DataType dtype) noexcept { return dtype == DataType::BF16 || dtype == DataType::F32; }

[[nodiscard]] bool ranges_overlap(const StreamMeanTensorMeta& lhs, const StreamMeanTensorMeta& rhs) noexcept {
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

void validate_initialized_row_major(const StreamMeanTensorMeta& meta, const char* op_name, const char* tensor_name) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(std::string(op_name) + ": " + tensor_name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + tensor_name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
}

void validate_alignment(const StreamMeanTensorMeta& meta, const char* op_name, const char* tensor_name) {
    const DTypeInfo& info = dtype_info(meta.dtype);
    if ((meta.byte_offset % info.alignment) != 0u) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + tensor_name + " byte_offset " + std::to_string(meta.byte_offset) +
            " is not aligned to " + std::to_string(info.alignment) + " bytes for dtype " + std::string(info.name));
    }
}

}  // namespace

StreamMeanPath select_stream_mean_path(
    DataType out_dtype,
    std::size_t dim,
    std::size_t out_cols,
    std::size_t out_col_offset,
    std::uintptr_t streams_addr,
    std::uintptr_t out_addr) noexcept {
    if (dim == 0u || !is_bf16_or_f32(out_dtype)) {
        return StreamMeanPath::Scalar;
    }
    const std::size_t vec_width = (out_dtype == DataType::BF16) ? 8u : 4u;
    if ((dim % vec_width) == 0u && (out_cols % vec_width) == 0u && (out_col_offset % vec_width) == 0u &&
        (streams_addr % 16u) == 0u && (out_addr % 16u) == 0u) {
        return StreamMeanPath::Vec;
    }
    return StreamMeanPath::Scalar;
}

StreamMeanPath select_stream_expand_path(
    DataType embed_dtype, std::size_t dim, std::uintptr_t embed_addr, std::uintptr_t out_addr) noexcept {
    if (dim == 0u || !is_bf16_or_f32(embed_dtype)) {
        return StreamMeanPath::Scalar;
    }
    const std::size_t vec_width = (embed_dtype == DataType::BF16) ? 8u : 4u;
    if ((dim % vec_width) == 0u && (embed_addr % 16u) == 0u && (out_addr % 16u) == 0u) {
        return StreamMeanPath::Vec;
    }
    return StreamMeanPath::Scalar;
}

StreamMeanLaunchConfig compute_stream_launch_config(std::size_t rows, std::size_t units_per_row) noexcept {
    if (rows == 0u || units_per_row == 0u) {
        return StreamMeanLaunchConfig{0u, 0u, 0u};
    }

    const std::size_t capped_units = (units_per_row > static_cast<std::size_t>(kStreamMaxBlockThreads))
                                         ? static_cast<std::size_t>(kStreamMaxBlockThreads)
                                         : units_per_row;
    const std::uint32_t block_x = static_cast<std::uint32_t>(
        ((capped_units + static_cast<std::size_t>(kStreamWaveSize) - 1u) / static_cast<std::size_t>(kStreamWaveSize)) *
        static_cast<std::size_t>(kStreamWaveSize));

    const std::size_t needed_x = (units_per_row - 1u) / static_cast<std::size_t>(block_x) + 1u;
    const std::uint32_t grid_x =
        (needed_x > static_cast<std::size_t>(kMaxStreamGridX)) ? kMaxStreamGridX : static_cast<std::uint32_t>(needed_x);
    const std::uint32_t grid_y =
        (rows > static_cast<std::size_t>(kMaxStreamGridY)) ? kMaxStreamGridY : static_cast<std::uint32_t>(rows);
    return StreamMeanLaunchConfig{grid_x, grid_y, block_x};
}

StreamMeanPlan validate_stream_mean_inputs(
    const StreamMeanTensorMeta& streams,
    const StreamMeanTensorMeta* out,
    DataType alloc_out_dtype,
    std::size_t out_col_offset,
    bool allow_strided_out,
    const void* stream_device) {
    validate_initialized_row_major(streams, kStreamMeanOpName, "streams");
    if (streams.dtype != DataType::F32) {
        throw std::invalid_argument(
            std::string(kStreamMeanOpName) + ": streams must have dtype F32, got " +
            std::string(dtype_name(streams.dtype)));
    }
    validate_alignment(streams, kStreamMeanOpName, "streams");

    if (streams.shape->rank() != 3u) {
        throw std::invalid_argument(
            std::string(kStreamMeanOpName) + ": streams must have rank 3 [R, 4, D], got shape " +
            streams.shape->to_string());
    }
    const std::size_t rows = (*streams.shape)[0];
    const std::size_t num_streams = (*streams.shape)[1];
    const std::size_t dim = (*streams.shape)[2];
    if (num_streams != kStreamCount) {
        throw std::invalid_argument(
            std::string(kStreamMeanOpName) + ": streams dim[1] must be 4, got shape " + streams.shape->to_string());
    }
    if (dim == 0u) {
        throw std::invalid_argument(
            std::string(kStreamMeanOpName) + ": streams dim[2] (D) must be positive, got shape " +
            streams.shape->to_string());
    }
    if (stream_device != nullptr && stream_device != streams.device) {
        throw std::invalid_argument(
            std::string(kStreamMeanOpName) + ": stream must belong to the same device as streams");
    }

    Shape out_shape;
    DataType out_dtype = alloc_out_dtype;
    std::size_t out_cols = dim;
    std::uintptr_t out_addr = 0u;

    if (out != nullptr) {
        validate_initialized_row_major(*out, kStreamMeanOpName, "out");
        if (!is_bf16_or_f32(out->dtype)) {
            throw std::invalid_argument(
                std::string(kStreamMeanOpName) + ": out must have dtype BF16 or F32, got " +
                std::string(dtype_name(out->dtype)));
        }
        validate_alignment(*out, kStreamMeanOpName, "out");
        if (out->device != streams.device) {
            throw std::invalid_argument(
                std::string(kStreamMeanOpName) + ": out must reside on the same device as streams");
        }
        if (out->shape->rank() != 2u) {
            throw std::invalid_argument(
                std::string(kStreamMeanOpName) + ": out must have rank 2, got shape " + out->shape->to_string());
        }
        if ((*out->shape)[0] != rows) {
            throw std::invalid_argument(
                std::string(kStreamMeanOpName) + ": out rows " + std::to_string((*out->shape)[0]) +
                " does not match streams rows " + std::to_string(rows));
        }

        out_cols = (*out->shape)[1];
        if (!allow_strided_out) {
            if (out_col_offset != 0u || out_cols != dim) {
                throw std::invalid_argument(
                    std::string(kStreamMeanOpName) + ": contiguous out must have shape [" + std::to_string(rows) +
                    ", " + std::to_string(dim) + "], got " + out->shape->to_string());
            }
        } else {
            if (out_col_offset > out_cols || dim > out_cols - out_col_offset) {
                throw std::invalid_argument(
                    std::string(kStreamMeanOpName) + ": slice [" + std::to_string(out_col_offset) + ", +" +
                    std::to_string(dim) + ") exceeds out columns " + std::to_string(out_cols));
            }
        }
        if (ranges_overlap(streams, *out)) {
            throw std::invalid_argument(std::string(kStreamMeanOpName) + ": streams must not alias out");
        }

        out_shape = *out->shape;
        out_dtype = out->dtype;
        out_addr = out->data_addr;
    } else {
        if (!is_bf16_or_f32(alloc_out_dtype)) {
            throw std::invalid_argument(
                std::string(kStreamMeanOpName) + ": out_dtype must be BF16 or F32, got " +
                std::string(dtype_name(alloc_out_dtype)));
        }
        if (out_col_offset != 0u) {
            throw std::invalid_argument(
                std::string(kStreamMeanOpName) + ": allocating overload requires out_col_offset == 0");
        }
        out_shape = Shape{rows, dim};
        (void)byte_size(out_dtype, out_shape);
    }

    const StreamMeanPath path =
        select_stream_mean_path(out_dtype, dim, out_cols, out_col_offset, streams.data_addr, out_addr);
    const std::size_t units_per_row = dim / stream_mean_unit_elems(path, out_dtype);
    const StreamMeanLaunchConfig launch = compute_stream_launch_config(rows, units_per_row);
    const bool is_noop = (rows == 0u);
    const bool use_nontemporal = (rows == 1u);

    return StreamMeanPlan{
        .out_shape = std::move(out_shape),
        .out_dtype = out_dtype,
        .rows = rows,
        .dim = dim,
        .out_cols = out_cols,
        .out_col_offset = out_col_offset,
        .path = path,
        .units_per_row = units_per_row,
        .launch = launch,
        .use_nontemporal = use_nontemporal,
        .is_noop = is_noop,
    };
}

StreamExpandPlan validate_stream_expand_inputs(
    const StreamMeanTensorMeta& embed, const StreamMeanTensorMeta* out, const void* stream_device) {
    validate_initialized_row_major(embed, kStreamExpandOpName, "embed");
    if (!is_bf16_or_f32(embed.dtype)) {
        throw std::invalid_argument(
            std::string(kStreamExpandOpName) + ": embed must have dtype BF16 or F32, got " +
            std::string(dtype_name(embed.dtype)));
    }
    validate_alignment(embed, kStreamExpandOpName, "embed");

    if (embed.shape->rank() != 2u) {
        throw std::invalid_argument(
            std::string(kStreamExpandOpName) + ": embed must have rank 2 [R, D], got shape " +
            embed.shape->to_string());
    }
    const std::size_t rows = (*embed.shape)[0];
    const std::size_t dim = (*embed.shape)[1];
    if (dim == 0u) {
        throw std::invalid_argument(
            std::string(kStreamExpandOpName) + ": embed dim[1] (D) must be positive, got shape " +
            embed.shape->to_string());
    }
    if (stream_device != nullptr && stream_device != embed.device) {
        throw std::invalid_argument(
            std::string(kStreamExpandOpName) + ": stream must belong to the same device as embed");
    }

    Shape out_shape;
    std::uintptr_t out_addr = 0u;
    if (out != nullptr) {
        validate_initialized_row_major(*out, kStreamExpandOpName, "out");
        if (out->dtype != DataType::F32) {
            throw std::invalid_argument(
                std::string(kStreamExpandOpName) + ": out must have dtype F32, got " +
                std::string(dtype_name(out->dtype)));
        }
        validate_alignment(*out, kStreamExpandOpName, "out");
        if (out->device != embed.device) {
            throw std::invalid_argument(
                std::string(kStreamExpandOpName) + ": out must reside on the same device as embed");
        }
        if (out->shape->rank() != 3u || (*out->shape)[0] != rows || (*out->shape)[1] != kStreamCount ||
            (*out->shape)[2] != dim) {
            throw std::invalid_argument(
                std::string(kStreamExpandOpName) + ": out must have shape [" + std::to_string(rows) + ", 4, " +
                std::to_string(dim) + "], got " + out->shape->to_string());
        }
        if (ranges_overlap(embed, *out)) {
            throw std::invalid_argument(std::string(kStreamExpandOpName) + ": embed must not alias out");
        }
        out_shape = *out->shape;
        out_addr = out->data_addr;
    } else {
        out_shape = Shape{rows, kStreamCount, dim};
        (void)byte_size(DataType::F32, out_shape);
    }

    const StreamMeanPath path = select_stream_expand_path(embed.dtype, dim, embed.data_addr, out_addr);
    const std::size_t units_per_row = dim / stream_mean_unit_elems(path, embed.dtype);
    const StreamMeanLaunchConfig launch = compute_stream_launch_config(rows, units_per_row);
    const bool is_noop = (rows == 0u);
    const bool use_nontemporal = (rows == 1u);

    return StreamExpandPlan{
        .out_shape = std::move(out_shape),
        .embed_dtype = embed.dtype,
        .rows = rows,
        .dim = dim,
        .path = path,
        .units_per_row = units_per_row,
        .launch = launch,
        .use_nontemporal = use_nontemporal,
        .is_noop = is_noop,
    };
}

}  // namespace detail

namespace {

[[nodiscard]] detail::StreamMeanTensorMeta extract_meta(const Tensor& tensor) noexcept {
    const auto& buf = tensor.buffer();
    const bool has_buf = static_cast<bool>(buf);
    return detail::StreamMeanTensorMeta{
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

void run_stream_mean_prealloc(
    const Tensor& streams, Tensor& out, std::size_t out_col_offset, bool allow_strided_out, Stream* stream) {
    const detail::StreamMeanTensorMeta streams_meta = extract_meta(streams);
    const detail::StreamMeanTensorMeta out_meta = extract_meta(out);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    const detail::StreamMeanPlan plan = detail::validate_stream_mean_inputs(
        streams_meta, &out_meta, out_meta.dtype, out_col_offset, allow_strided_out, stream_device);
    if (plan.is_noop) {
        return;
    }

    Stream& target_stream = (stream != nullptr) ? *stream : streams.device().compute_stream();
    amiom::detail::ScopedDevice guard(streams.device().ordinal());
    detail::launch_stream_mean_kernel(
        streams.data_as<float>(),
        out.data(),
        plan.out_dtype,
        plan.rows,
        plan.dim,
        plan.out_cols,
        plan.out_col_offset,
        plan.path,
        plan.use_nontemporal,
        plan.launch,
        target_stream.raw());
}

}  // namespace

Tensor stream_mean(const Tensor& streams, DataType out_dtype, Stream* stream) {
    const detail::StreamMeanTensorMeta streams_meta = extract_meta(streams);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    const detail::StreamMeanPlan plan =
        detail::validate_stream_mean_inputs(streams_meta, nullptr, out_dtype, 0u, false, stream_device);

    Tensor out = create_device_tensor(plan.out_shape, plan.out_dtype, streams.device(), StorageLayout::RowMajor);
    if (plan.is_noop) {
        return out;
    }

    const detail::StreamMeanPath path = detail::select_stream_mean_path(
        plan.out_dtype,
        plan.dim,
        plan.out_cols,
        0u,
        reinterpret_cast<std::uintptr_t>(streams.data()),
        reinterpret_cast<std::uintptr_t>(out.data()));
    const std::size_t units_per_row = plan.dim / detail::stream_mean_unit_elems(path, plan.out_dtype);
    const detail::StreamMeanLaunchConfig launch = detail::compute_stream_launch_config(plan.rows, units_per_row);

    Stream& target_stream = (stream != nullptr) ? *stream : streams.device().compute_stream();
    amiom::detail::ScopedDevice guard(streams.device().ordinal());
    detail::launch_stream_mean_kernel(
        streams.data_as<float>(),
        out.data(),
        plan.out_dtype,
        plan.rows,
        plan.dim,
        plan.out_cols,
        0u,
        path,
        plan.use_nontemporal,
        launch,
        target_stream.raw());
    return out;
}

void stream_mean(const Tensor& streams, Tensor& out, Stream* stream) {
    run_stream_mean_prealloc(streams, out, 0u, false, stream);
}

void stream_mean(const Tensor& streams, Tensor& out, std::size_t out_col_offset, Stream* stream) {
    run_stream_mean_prealloc(streams, out, out_col_offset, true, stream);
}

Tensor stream_expand(const Tensor& embed, Stream* stream) {
    const detail::StreamMeanTensorMeta embed_meta = extract_meta(embed);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    const detail::StreamExpandPlan plan = detail::validate_stream_expand_inputs(embed_meta, nullptr, stream_device);

    Tensor out = create_device_tensor(plan.out_shape, DataType::F32, embed.device(), StorageLayout::RowMajor);
    if (plan.is_noop) {
        return out;
    }

    const detail::StreamMeanPath path = detail::select_stream_expand_path(
        plan.embed_dtype,
        plan.dim,
        reinterpret_cast<std::uintptr_t>(embed.data()),
        reinterpret_cast<std::uintptr_t>(out.data()));
    const std::size_t units_per_row = plan.dim / detail::stream_mean_unit_elems(path, plan.embed_dtype);
    const detail::StreamMeanLaunchConfig launch = detail::compute_stream_launch_config(plan.rows, units_per_row);

    Stream& target_stream = (stream != nullptr) ? *stream : embed.device().compute_stream();
    amiom::detail::ScopedDevice guard(embed.device().ordinal());
    detail::launch_stream_expand_kernel(
        embed.data(),
        out.data_as<float>(),
        plan.embed_dtype,
        plan.rows,
        plan.dim,
        path,
        plan.use_nontemporal,
        launch,
        target_stream.raw());
    return out;
}

void stream_expand(const Tensor& embed, Tensor& out, Stream* stream) {
    const detail::StreamMeanTensorMeta embed_meta = extract_meta(embed);
    const detail::StreamMeanTensorMeta out_meta = extract_meta(out);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    const detail::StreamExpandPlan plan = detail::validate_stream_expand_inputs(embed_meta, &out_meta, stream_device);
    if (plan.is_noop) {
        return;
    }

    Stream& target_stream = (stream != nullptr) ? *stream : embed.device().compute_stream();
    amiom::detail::ScopedDevice guard(embed.device().ordinal());
    detail::launch_stream_expand_kernel(
        embed.data(),
        out.data_as<float>(),
        plan.embed_dtype,
        plan.rows,
        plan.dim,
        plan.path,
        plan.use_nontemporal,
        plan.launch,
        target_stream.raw());
}

}  // namespace amiom::ops
