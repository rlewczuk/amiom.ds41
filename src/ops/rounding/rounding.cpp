// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/rounding.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "ops/rounding/rounding_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace detail {

namespace {

[[nodiscard]] bool is_valid_rounding_mode(RoundingMode mode) noexcept {
    return mode == RoundingMode::Fp8E8m0 || mode == RoundingMode::Fp4E8m0 || mode == RoundingMode::Fp4E4m3;
}

[[nodiscard]] bool is_fp4_mode(RoundingMode mode) noexcept {
    return mode == RoundingMode::Fp4E8m0 || mode == RoundingMode::Fp4E4m3;
}

[[nodiscard]] bool ranges_overlap(const RoundingTensorMeta& lhs, const RoundingTensorMeta& rhs) noexcept {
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

[[nodiscard]] bool is_exact_same_view(const RoundingTensorMeta& lhs, const RoundingTensorMeta& rhs) noexcept {
    return lhs.buffer != nullptr && lhs.buffer == rhs.buffer && lhs.byte_offset == rhs.byte_offset &&
           lhs.byte_size == rhs.byte_size;
}

void validate_initialized_row_major(const RoundingTensorMeta& meta, const char* op_name, const char* tensor_name) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(std::string(op_name) + ": " + tensor_name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + tensor_name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
}

[[nodiscard]] QuantizedOutputSpec validate_base_activation_input(
    const RoundingTensorMeta& x,
    RoundingMode mode,
    std::size_t block_size,
    const void* stream_device,
    const char* op_name) {
    validate_initialized_row_major(x, op_name, "x");

    if (!is_valid_rounding_mode(mode)) {
        throw std::invalid_argument(std::string(op_name) + ": unknown RoundingMode");
    }
    if (x.dtype != DataType::BF16) {
        throw std::invalid_argument(
            std::string(op_name) + ": x must have dtype BF16, got " + std::string(dtype_name(x.dtype)));
    }
    if ((x.byte_offset & 1u) != 0u) {
        throw std::invalid_argument(std::string(op_name) + ": x byte_offset must be 2-byte aligned for BF16");
    }
    if (x.shape->rank() < 1u) {
        throw std::invalid_argument(
            std::string(op_name) + ": x must have rank >= 1, got shape " + x.shape->to_string());
    }
    if (block_size == 0u) {
        throw std::invalid_argument(std::string(op_name) + ": block_size must be positive");
    }
    if (is_fp4_mode(mode) && (block_size & 1u) != 0u) {
        throw std::invalid_argument(std::string(op_name) + ": block_size must be even for FP4 rounding modes");
    }

    const auto dims = x.shape->dims();
    const std::size_t cols = dims.back();
    if (cols == 0u) {
        throw std::invalid_argument(
            std::string(op_name) + ": last dimension must be positive, got shape " + x.shape->to_string());
    }
    if (cols % block_size != 0u) {
        throw std::invalid_argument(
            std::string(op_name) + ": last dimension " + std::to_string(cols) + " is not divisible by block_size " +
            std::to_string(block_size));
    }
    if (stream_device != nullptr && stream_device != x.device) {
        throw std::invalid_argument(std::string(op_name) + ": stream must belong to the same device as x");
    }

    std::size_t rows = 1u;
    for (std::size_t i = 0; i + 1u < dims.size(); ++i) {
        rows *= dims[i];
    }

    std::vector<std::size_t> codes_dims(dims.begin(), dims.end());
    std::vector<std::size_t> scales_dims(dims.begin(), dims.end());
    codes_dims.back() = is_fp4_mode(mode) ? (cols / 2u) : cols;
    scales_dims.back() = cols / block_size;

    const DataType codes_dtype = (mode == RoundingMode::Fp8E8m0) ? DataType::F8_E4M3 : DataType::U8;
    const DataType scales_dtype = (mode == RoundingMode::Fp4E4m3) ? DataType::F8_E4M3 : DataType::U8;

    return QuantizedOutputSpec{
        .codes_shape = Shape(std::move(codes_dims)),
        .codes_dtype = codes_dtype,
        .scales_shape = Shape(std::move(scales_dims)),
        .scales_dtype = scales_dtype,
        .rows = rows,
        .cols = cols,
        .total_blocks = rows * (cols / block_size),
    };
}

[[nodiscard]] const char* compact_kv_op_name(CompactKvKind kind) noexcept {
    switch (kind) {
        case CompactKvKind::SwaKvFp8: return "amiom::ops::pack_swa_kv_rows";
        case CompactKvKind::IndexKFp4: return "amiom::ops::pack_index_k_rows";
        case CompactKvKind::CompressedKvFp4: return "amiom::ops::pack_compressed_kv_rows";
    }
    return "amiom::ops::pack_kv_rows";
}

}  // namespace

RoundingLaunchConfig compute_rounding_launch_config(std::size_t total_blocks, std::size_t block_size) {
    if (block_size == 0u) {
        throw std::invalid_argument("amiom::ops::rounding: block_size must be positive");
    }
    if (total_blocks == 0u) {
        return RoundingLaunchConfig{0u, 0u, false};
    }

    const bool use_fast_dpp = (block_size == 32u || block_size == 16u);
    const std::size_t blocks_per_cta =
        use_fast_dpp ? (static_cast<std::size_t>(kRoundingBlockThreads) / block_size) : kRoundingBlockThreads;
    const std::size_t needed_ctas = (total_blocks - 1u) / blocks_per_cta + 1u;
    const std::uint32_t grid_x = (needed_ctas > static_cast<std::size_t>(kMaxRoundingGridX))
                                     ? kMaxRoundingGridX
                                     : static_cast<std::uint32_t>(needed_ctas);
    return RoundingLaunchConfig{grid_x, kRoundingBlockThreads, use_fast_dpp};
}

QuantizedOutputSpec validate_round_inputs(
    const RoundingTensorMeta& x,
    RoundingMode mode,
    std::size_t block_size,
    const RoundingTensorMeta* out,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::round_activations";
    const QuantizedOutputSpec spec = validate_base_activation_input(x, mode, block_size, stream_device, kOp);

    if (out != nullptr) {
        validate_initialized_row_major(*out, kOp, "out");
        if (out->dtype != DataType::BF16) {
            throw std::invalid_argument(
                std::string(kOp) + ": out must have dtype BF16, got " + std::string(dtype_name(out->dtype)));
        }
        if ((out->byte_offset & 1u) != 0u) {
            throw std::invalid_argument(std::string(kOp) + ": out byte_offset must be 2-byte aligned for BF16");
        }
        if (*out->shape != *x.shape) {
            throw std::invalid_argument(
                std::string(kOp) + ": shape mismatch between x " + x.shape->to_string() + " and out " +
                out->shape->to_string());
        }
        if (out->device != x.device) {
            throw std::invalid_argument(std::string(kOp) + ": out must reside on the same device as x");
        }
        if (ranges_overlap(*out, x) && !is_exact_same_view(*out, x)) {
            throw std::invalid_argument(std::string(kOp) + ": out must not partially alias x");
        }
    }

    return spec;
}

QuantizedOutputSpec validate_quantize_inputs(
    const RoundingTensorMeta& x,
    RoundingMode mode,
    std::size_t block_size,
    const RoundingTensorMeta* codes_out,
    const RoundingTensorMeta* scales_out,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::quantize_activations";
    const QuantizedOutputSpec spec = validate_base_activation_input(x, mode, block_size, stream_device, kOp);

    if ((codes_out == nullptr) != (scales_out == nullptr)) {
        throw std::invalid_argument(std::string(kOp) + ": codes_out and scales_out must both be provided or both null");
    }

    if (codes_out != nullptr) {
        validate_initialized_row_major(*codes_out, kOp, "codes_out");
        validate_initialized_row_major(*scales_out, kOp, "scales_out");

        if (codes_out->dtype != spec.codes_dtype) {
            throw std::invalid_argument(
                std::string(kOp) + ": codes_out dtype mismatch (expected " + std::string(dtype_name(spec.codes_dtype)) +
                ", got " + std::string(dtype_name(codes_out->dtype)) + ")");
        }
        if (scales_out->dtype != spec.scales_dtype) {
            throw std::invalid_argument(
                std::string(kOp) + ": scales_out dtype mismatch (expected " +
                std::string(dtype_name(spec.scales_dtype)) + ", got " + std::string(dtype_name(scales_out->dtype)) +
                ")");
        }
        if (*codes_out->shape != spec.codes_shape) {
            throw std::invalid_argument(
                std::string(kOp) + ": codes_out shape mismatch (expected " + spec.codes_shape.to_string() + ", got " +
                codes_out->shape->to_string() + ")");
        }
        if (*scales_out->shape != spec.scales_shape) {
            throw std::invalid_argument(
                std::string(kOp) + ": scales_out shape mismatch (expected " + spec.scales_shape.to_string() + ", got " +
                scales_out->shape->to_string() + ")");
        }
        if (codes_out->device != x.device) {
            throw std::invalid_argument(std::string(kOp) + ": codes_out must reside on the same device as x");
        }
        if (scales_out->device != x.device) {
            throw std::invalid_argument(std::string(kOp) + ": scales_out must reside on the same device as x");
        }
        if (ranges_overlap(*codes_out, x)) {
            throw std::invalid_argument(std::string(kOp) + ": codes_out must not alias x");
        }
        if (ranges_overlap(*scales_out, x)) {
            throw std::invalid_argument(std::string(kOp) + ": scales_out must not alias x");
        }
        if (ranges_overlap(*codes_out, *scales_out)) {
            throw std::invalid_argument(std::string(kOp) + ": codes_out must not alias scales_out");
        }
    }

    return spec;
}

std::size_t validate_pack_kv_inputs(
    const RoundingTensorMeta& x, CompactKvKind kind, const RoundingTensorMeta* out, const void* stream_device) {
    const CompactKvLayout layout = compact_kv_layout(kind);
    const char* op_name = compact_kv_op_name(kind);
    if (layout.in_cols == 0u) {
        throw std::invalid_argument(std::string(op_name) + ": unknown CompactKvKind");
    }

    validate_initialized_row_major(x, op_name, "x");
    if (x.dtype != DataType::BF16) {
        throw std::invalid_argument(
            std::string(op_name) + ": x must have dtype BF16, got " + std::string(dtype_name(x.dtype)));
    }
    if ((x.byte_offset & 1u) != 0u) {
        throw std::invalid_argument(std::string(op_name) + ": x byte_offset must be 2-byte aligned for BF16");
    }
    if (x.shape->rank() != 2u) {
        throw std::invalid_argument(std::string(op_name) + ": x must be rank-2, got shape " + x.shape->to_string());
    }
    const std::size_t rows = (*x.shape)[0];
    const std::size_t cols = (*x.shape)[1];
    if (cols != layout.in_cols) {
        throw std::invalid_argument(
            std::string(op_name) + ": x width must be " + std::to_string(layout.in_cols) + ", got " +
            std::to_string(cols));
    }
    if (stream_device != nullptr && stream_device != x.device) {
        throw std::invalid_argument(std::string(op_name) + ": stream must belong to the same device as x");
    }

    if (out != nullptr) {
        validate_initialized_row_major(*out, op_name, "out");
        if (out->dtype != DataType::U8) {
            throw std::invalid_argument(
                std::string(op_name) + ": out must have dtype U8, got " + std::string(dtype_name(out->dtype)));
        }
        if ((out->byte_offset & 3u) != 0u) {
            throw std::invalid_argument(std::string(op_name) + ": out byte_offset must be 4-byte aligned");
        }
        if (out->shape->rank() != 2u) {
            throw std::invalid_argument(
                std::string(op_name) + ": out must be rank-2, got shape " + out->shape->to_string());
        }
        const Shape expected_out{rows, layout.out_row_bytes};
        if (*out->shape != expected_out) {
            throw std::invalid_argument(
                std::string(op_name) + ": out shape mismatch (expected " + expected_out.to_string() + ", got " +
                out->shape->to_string() + ")");
        }
        if (out->device != x.device) {
            throw std::invalid_argument(std::string(op_name) + ": out must reside on the same device as x");
        }
        if (ranges_overlap(*out, x)) {
            throw std::invalid_argument(std::string(op_name) + ": out must not alias x");
        }
    }

    return rows;
}

}  // namespace detail

namespace {

[[nodiscard]] detail::RoundingTensorMeta extract_meta(const Tensor& tensor) noexcept {
    const auto& buf = tensor.buffer();
    const bool has_buf = static_cast<bool>(buf);
    return detail::RoundingTensorMeta{
        .has_buffer = has_buf,
        .buffer = buf.get(),
        .byte_offset = tensor.byte_offset(),
        .byte_size = tensor.byte_size(),
        .shape = &tensor.shape(),
        .dtype = tensor.dtype(),
        .layout = tensor.layout(),
        .device = has_buf ? static_cast<const void*>(&tensor.device()) : nullptr,
    };
}

[[nodiscard]] Tensor pack_kv_rows_alloc(const Tensor& x, detail::CompactKvKind kind, Stream* stream) {
    const detail::RoundingTensorMeta x_meta = extract_meta(x);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    const std::size_t rows = detail::validate_pack_kv_inputs(x_meta, kind, nullptr, stream_device);
    const detail::CompactKvLayout layout = detail::compact_kv_layout(kind);

    Tensor out = create_device_tensor(Shape{rows, layout.out_row_bytes}, DataType::U8, x.device(), x.layout());
    if (rows == 0u) {
        return out;
    }

    const std::size_t total_blocks = rows * (layout.in_cols / layout.block_size);
    const detail::RoundingLaunchConfig config = detail::compute_rounding_launch_config(total_blocks, layout.block_size);
    Stream& target_stream = (stream != nullptr) ? *stream : x.device().compute_stream();
    amiom::detail::ScopedDevice guard(x.device().ordinal());
    detail::launch_pack_kv_rows_kernel(x.data(), out.data(), rows, kind, config, target_stream.raw());
    return out;
}

void pack_kv_rows_prealloc(const Tensor& x, Tensor& out, detail::CompactKvKind kind, Stream* stream) {
    const detail::RoundingTensorMeta x_meta = extract_meta(x);
    const detail::RoundingTensorMeta out_meta = extract_meta(out);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    const std::size_t rows = detail::validate_pack_kv_inputs(x_meta, kind, &out_meta, stream_device);
    if (rows == 0u) {
        return;
    }

    const detail::CompactKvLayout layout = detail::compact_kv_layout(kind);
    const std::size_t total_blocks = rows * (layout.in_cols / layout.block_size);
    const detail::RoundingLaunchConfig config = detail::compute_rounding_launch_config(total_blocks, layout.block_size);
    Stream& target_stream = (stream != nullptr) ? *stream : x.device().compute_stream();
    amiom::detail::ScopedDevice guard(x.device().ordinal());
    detail::launch_pack_kv_rows_kernel(x.data(), out.data(), rows, kind, config, target_stream.raw());
}

}  // namespace

Tensor round_activations(const Tensor& x, RoundingMode mode, std::size_t block_size, Stream* stream) {
    const detail::RoundingTensorMeta x_meta = extract_meta(x);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    const detail::QuantizedOutputSpec spec =
        detail::validate_round_inputs(x_meta, mode, block_size, nullptr, stream_device);

    Tensor out = create_device_tensor(x.shape(), DataType::BF16, x.device(), x.layout());
    if (spec.total_blocks == 0u) {
        return out;
    }

    const detail::RoundingLaunchConfig config = detail::compute_rounding_launch_config(spec.total_blocks, block_size);
    Stream& target_stream = (stream != nullptr) ? *stream : x.device().compute_stream();
    amiom::detail::ScopedDevice guard(x.device().ordinal());
    detail::launch_round_activations_kernel(
        x.data(), out.data(), spec.total_blocks, block_size, mode, config, target_stream.raw());
    return out;
}

void round_activations(const Tensor& x, RoundingMode mode, std::size_t block_size, Tensor& out, Stream* stream) {
    const detail::RoundingTensorMeta x_meta = extract_meta(x);
    const detail::RoundingTensorMeta out_meta = extract_meta(out);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    const detail::QuantizedOutputSpec spec =
        detail::validate_round_inputs(x_meta, mode, block_size, &out_meta, stream_device);
    if (spec.total_blocks == 0u) {
        return;
    }

    const detail::RoundingLaunchConfig config = detail::compute_rounding_launch_config(spec.total_blocks, block_size);
    Stream& target_stream = (stream != nullptr) ? *stream : x.device().compute_stream();
    amiom::detail::ScopedDevice guard(x.device().ordinal());
    detail::launch_round_activations_kernel(
        x.data(), out.data(), spec.total_blocks, block_size, mode, config, target_stream.raw());
}

QuantizedActivations quantize_activations(const Tensor& x, RoundingMode mode, std::size_t block_size, Stream* stream) {
    const detail::RoundingTensorMeta x_meta = extract_meta(x);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    const detail::QuantizedOutputSpec spec =
        detail::validate_quantize_inputs(x_meta, mode, block_size, nullptr, nullptr, stream_device);

    QuantizedActivations result{
        .codes = create_device_tensor(spec.codes_shape, spec.codes_dtype, x.device(), x.layout()),
        .scales = create_device_tensor(spec.scales_shape, spec.scales_dtype, x.device(), x.layout()),
    };
    if (spec.total_blocks == 0u) {
        return result;
    }

    const detail::RoundingLaunchConfig config = detail::compute_rounding_launch_config(spec.total_blocks, block_size);
    Stream& target_stream = (stream != nullptr) ? *stream : x.device().compute_stream();
    amiom::detail::ScopedDevice guard(x.device().ordinal());
    detail::launch_quantize_activations_kernel(
        x.data(),
        result.codes.data(),
        result.scales.data(),
        spec.total_blocks,
        block_size,
        mode,
        config,
        target_stream.raw());
    return result;
}

void quantize_activations(
    const Tensor& x, RoundingMode mode, std::size_t block_size, Tensor& codes_out, Tensor& scales_out, Stream* stream) {
    const detail::RoundingTensorMeta x_meta = extract_meta(x);
    const detail::RoundingTensorMeta codes_meta = extract_meta(codes_out);
    const detail::RoundingTensorMeta scales_meta = extract_meta(scales_out);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    const detail::QuantizedOutputSpec spec =
        detail::validate_quantize_inputs(x_meta, mode, block_size, &codes_meta, &scales_meta, stream_device);
    if (spec.total_blocks == 0u) {
        return;
    }

    const detail::RoundingLaunchConfig config = detail::compute_rounding_launch_config(spec.total_blocks, block_size);
    Stream& target_stream = (stream != nullptr) ? *stream : x.device().compute_stream();
    amiom::detail::ScopedDevice guard(x.device().ordinal());
    detail::launch_quantize_activations_kernel(
        x.data(),
        codes_out.data(),
        scales_out.data(),
        spec.total_blocks,
        block_size,
        mode,
        config,
        target_stream.raw());
}

Tensor pack_swa_kv_rows(const Tensor& x, Stream* stream) {
    return pack_kv_rows_alloc(x, detail::CompactKvKind::SwaKvFp8, stream);
}

void pack_swa_kv_rows(const Tensor& x, Tensor& out, Stream* stream) {
    pack_kv_rows_prealloc(x, out, detail::CompactKvKind::SwaKvFp8, stream);
}

Tensor pack_index_k_rows(const Tensor& x, Stream* stream) {
    return pack_kv_rows_alloc(x, detail::CompactKvKind::IndexKFp4, stream);
}

void pack_index_k_rows(const Tensor& x, Tensor& out, Stream* stream) {
    pack_kv_rows_prealloc(x, out, detail::CompactKvKind::IndexKFp4, stream);
}

Tensor pack_compressed_kv_rows(const Tensor& x, Stream* stream) {
    return pack_kv_rows_alloc(x, detail::CompactKvKind::CompressedKvFp4, stream);
}

void pack_compressed_kv_rows(const Tensor& x, Tensor& out, Stream* stream) {
    pack_kv_rows_prealloc(x, out, detail::CompactKvKind::CompressedKvFp4, stream);
}

}  // namespace amiom::ops
