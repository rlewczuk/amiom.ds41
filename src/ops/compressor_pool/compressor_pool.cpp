// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/compressor_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "ops/compressor_pool/compressor_pool_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace detail {

namespace {

[[nodiscard]] bool ranges_overlap(const CompressorPoolTensorMeta& lhs, const CompressorPoolTensorMeta& rhs) noexcept {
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

void validate_single_tensor_meta(const CompressorPoolTensorMeta& meta, const char* op_name, const char* arg_name) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(std::string(op_name) + ": " + arg_name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
}

void require_dtype(const CompressorPoolTensorMeta& meta, DataType expected, const char* op_name, const char* arg_name) {
    if (meta.dtype != expected) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have dtype " + std::string(dtype_name(expected)) +
            ", got " + std::string(dtype_name(meta.dtype)));
    }
}

void require_out_dtype(DataType dtype, const char* op_name, const char* arg_name) {
    if (dtype != DataType::BF16 && dtype != DataType::F32) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have dtype BF16 or F32, got " +
            std::string(dtype_name(dtype)));
    }
}

void require_same_device(
    const CompressorPoolTensorMeta& meta, const void* ref_device, const char* op_name, const char* arg_name) {
    if (meta.device != ref_device) {
        throw std::invalid_argument(std::string(op_name) + ": " + arg_name + " must reside on the same device");
    }
}

void require_stream_device(const void* stream_device, const void* ref_device, const char* op_name) {
    if (stream_device != nullptr && stream_device != ref_device) {
        throw std::invalid_argument(std::string(op_name) + ": stream must belong to the same device as inputs");
    }
}

void require_shape(
    const CompressorPoolTensorMeta& meta, const Shape& expected, const char* op_name, const char* arg_name) {
    if (*meta.shape != expected) {
        throw std::invalid_argument(
            std::string(op_name) + ": shape mismatch for " + arg_name + " " + meta.shape->to_string() + " (expected " +
            expected.to_string() + ")");
    }
}

void require_no_overlap(
    const CompressorPoolTensorMeta& lhs,
    const CompressorPoolTensorMeta& rhs,
    const char* op_name,
    const char* lhs_name,
    const char* rhs_name) {
    if (ranges_overlap(lhs, rhs)) {
        throw std::invalid_argument(std::string(op_name) + ": " + lhs_name + " must not alias " + rhs_name);
    }
}

[[nodiscard]] std::uint32_t capped_grid_dim(std::size_t count, std::uint32_t divisor) noexcept {
    const std::size_t blocks = (count - 1u) / static_cast<std::size_t>(divisor) + 1u;
    return (blocks > static_cast<std::size_t>(kMaxCompressorGridDim)) ? kMaxCompressorGridDim
                                                                      : static_cast<std::uint32_t>(blocks);
}

}  // namespace

CompressorPoolDims validate_compressor_pool_inputs(
    const CompressorPoolTensorMeta& kv,
    const CompressorPoolTensorMeta& score,
    const CompressorPoolTensorMeta& state,
    const CompressorPoolTensorMeta& partner_batch_row,
    const CompressorPoolTensorMeta& partner_state_slot,
    const CompressorPoolTensorMeta& write_state_slot,
    const CompressorPoolTensorMeta* out,
    DataType out_dtype,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::compressor_pool";
    validate_single_tensor_meta(kv, kOp, "kv");
    validate_single_tensor_meta(score, kOp, "score");
    validate_single_tensor_meta(state, kOp, "state");
    validate_single_tensor_meta(partner_batch_row, kOp, "partner_batch_row");
    validate_single_tensor_meta(partner_state_slot, kOp, "partner_state_slot");
    validate_single_tensor_meta(write_state_slot, kOp, "write_state_slot");
    if (out != nullptr) {
        validate_single_tensor_meta(*out, kOp, "out");
    }

    require_dtype(kv, DataType::F32, kOp, "kv");
    require_dtype(score, DataType::F32, kOp, "score");
    require_dtype(state, DataType::F32, kOp, "state");
    require_dtype(partner_batch_row, DataType::I32, kOp, "partner_batch_row");
    require_dtype(partner_state_slot, DataType::I32, kOp, "partner_state_slot");
    require_dtype(write_state_slot, DataType::I32, kOp, "write_state_slot");
    require_out_dtype(out_dtype, kOp, "out_dtype");

    require_same_device(score, kv.device, kOp, "score");
    require_same_device(state, kv.device, kOp, "state");
    require_same_device(partner_batch_row, kv.device, kOp, "partner_batch_row");
    require_same_device(partner_state_slot, kv.device, kOp, "partner_state_slot");
    require_same_device(write_state_slot, kv.device, kOp, "write_state_slot");

    if (kv.shape->rank() != 2u) {
        throw std::invalid_argument(std::string(kOp) + ": kv must have rank 2 ([R, D]), got " + kv.shape->to_string());
    }
    const std::size_t rows = (*kv.shape)[0];
    const std::size_t dim = (*kv.shape)[1];
    if (dim == 0u) {
        throw std::invalid_argument(std::string(kOp) + ": kv channel dim D must be >= 1");
    }
    if (dim > std::numeric_limits<std::size_t>::max() / 2u) {
        throw std::invalid_argument(std::string(kOp) + ": state width 2 * D overflows size_t");
    }

    require_shape(score, *kv.shape, kOp, "score");

    if (state.shape->rank() != 2u) {
        throw std::invalid_argument(
            std::string(kOp) + ": state must have rank 2 ([S, 2 * D]), got " + state.shape->to_string());
    }
    const std::size_t state_slots = (*state.shape)[0];
    if (state_slots == 0u) {
        throw std::invalid_argument(std::string(kOp) + ": state slot count S must be >= 1");
    }
    if ((*state.shape)[1] != 2u * dim) {
        throw std::invalid_argument(
            std::string(kOp) + ": state width must be 2 * D (" + std::to_string(2u * dim) + "), got " +
            state.shape->to_string());
    }

    const Shape idx_shape{rows};
    require_shape(partner_batch_row, idx_shape, kOp, "partner_batch_row");
    require_shape(partner_state_slot, idx_shape, kOp, "partner_state_slot");
    require_shape(write_state_slot, idx_shape, kOp, "write_state_slot");

    require_no_overlap(state, kv, kOp, "state", "kv");
    require_no_overlap(state, score, kOp, "state", "score");
    require_no_overlap(state, partner_batch_row, kOp, "state", "partner_batch_row");
    require_no_overlap(state, partner_state_slot, kOp, "state", "partner_state_slot");
    require_no_overlap(state, write_state_slot, kOp, "state", "write_state_slot");

    if (out != nullptr) {
        require_out_dtype(out->dtype, kOp, "out");
        if (out->dtype != out_dtype) {
            throw std::invalid_argument(
                std::string(kOp) + ": out dtype " + std::string(dtype_name(out->dtype)) +
                " does not match requested out_dtype " + std::string(dtype_name(out_dtype)));
        }
        require_same_device(*out, kv.device, kOp, "out");
        require_shape(*out, *kv.shape, kOp, "out");
        require_no_overlap(*out, kv, kOp, "out", "kv");
        require_no_overlap(*out, score, kOp, "out", "score");
        require_no_overlap(*out, state, kOp, "out", "state");
        require_no_overlap(*out, partner_batch_row, kOp, "out", "partner_batch_row");
        require_no_overlap(*out, partner_state_slot, kOp, "out", "partner_state_slot");
        require_no_overlap(*out, write_state_slot, kOp, "out", "write_state_slot");
    }

    require_stream_device(stream_device, kv.device, kOp);
    return CompressorPoolDims{.rows = rows, .dim = dim, .state_slots = state_slots};
}

CompressorPoolLaunchConfig compute_compressor_pool_launch_config(std::size_t rows, std::size_t dim, bool vectorized) {
    if (rows == 0u || dim == 0u) {
        return CompressorPoolLaunchConfig{0u, 0u, 0u, false};
    }
    const bool use_vec = vectorized && (dim % 4u == 0u);
    const std::uint32_t block_x = use_vec ? kCompressorVecBlockSize : kCompressorScalarBlockSize;
    const std::size_t work_items = use_vec ? (dim / 4u) : dim;
    const std::uint32_t grid_x = capped_grid_dim(work_items, block_x);
    const std::uint32_t grid_y = (rows > static_cast<std::size_t>(kMaxCompressorGridDim))
                                     ? kMaxCompressorGridDim
                                     : static_cast<std::uint32_t>(rows);
    return CompressorPoolLaunchConfig{
        .grid_x = grid_x,
        .grid_y = grid_y,
        .block_x = block_x,
        .vectorized = use_vec,
    };
}

}  // namespace detail

namespace {

[[nodiscard]] detail::CompressorPoolTensorMeta extract_meta(const Tensor& tensor) noexcept {
    const auto& buf = tensor.buffer();
    const bool has_buf = static_cast<bool>(buf);
    return detail::CompressorPoolTensorMeta{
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

[[nodiscard]] const void* stream_device_ptr(const Stream* stream) noexcept {
    return (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
}

[[nodiscard]] bool is_ptr_aligned(const void* ptr, std::size_t alignment) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) & (alignment - 1u)) == 0u;
}

void dispatch_compressor_pool(
    const Tensor& kv,
    const Tensor& score,
    Tensor& state,
    const Tensor& partner_batch_row,
    const Tensor& partner_state_slot,
    const Tensor& write_state_slot,
    Tensor& out,
    const detail::CompressorPoolDims& dims,
    Stream* stream) {
    if (dims.rows == 0u) {
        return;
    }

    const bool inputs_and_state_aligned16 =
        is_ptr_aligned(kv.data(), 16u) && is_ptr_aligned(score.data(), 16u) && is_ptr_aligned(state.data(), 16u);
    const std::size_t out_align = (out.dtype() == DataType::BF16) ? 8u : 16u;
    const bool pool_aligned = inputs_and_state_aligned16 && is_ptr_aligned(out.data(), out_align);

    const detail::CompressorPoolLaunchConfig pool_cfg =
        detail::compute_compressor_pool_launch_config(dims.rows, dims.dim, pool_aligned);
    const detail::CompressorPoolLaunchConfig state_cfg =
        detail::compute_compressor_pool_launch_config(dims.rows, dims.dim, inputs_and_state_aligned16);

    Stream& target_stream = (stream != nullptr) ? *stream : kv.device().compute_stream();
    amiom::detail::ScopedDevice guard(kv.device().ordinal());

    // Phase 1: Partner gather + 2-way F32 softmax pool.
    detail::launch_compressor_pool_kernel(
        kv.data_as<const float>(),
        score.data_as<const float>(),
        state.data_as<const float>(),
        partner_batch_row.data_as<const std::int32_t>(),
        partner_state_slot.data_as<const std::int32_t>(),
        out.data(),
        out.dtype(),
        dims.rows,
        dims.dim,
        dims.state_slots,
        pool_cfg,
        target_stream.raw());

    // Phase 2: Read-before-write carry state update strictly after Phase 1 on the same stream.
    detail::launch_compressor_state_update_kernel(
        kv.data_as<const float>(),
        score.data_as<const float>(),
        write_state_slot.data_as<const std::int32_t>(),
        state.data_as<float>(),
        dims.rows,
        dims.dim,
        dims.state_slots,
        state_cfg,
        target_stream.raw());
}

}  // namespace

Tensor compressor_pool(
    const Tensor& kv,
    const Tensor& score,
    Tensor& state,
    const Tensor& partner_batch_row,
    const Tensor& partner_state_slot,
    const Tensor& write_state_slot,
    DataType out_dtype,
    Stream* stream) {
    const detail::CompressorPoolTensorMeta kv_meta = extract_meta(kv);
    const detail::CompressorPoolTensorMeta score_meta = extract_meta(score);
    const detail::CompressorPoolTensorMeta state_meta = extract_meta(state);
    const detail::CompressorPoolTensorMeta pbr_meta = extract_meta(partner_batch_row);
    const detail::CompressorPoolTensorMeta pss_meta = extract_meta(partner_state_slot);
    const detail::CompressorPoolTensorMeta wss_meta = extract_meta(write_state_slot);

    const detail::CompressorPoolDims dims = detail::validate_compressor_pool_inputs(
        kv_meta, score_meta, state_meta, pbr_meta, pss_meta, wss_meta, nullptr, out_dtype, stream_device_ptr(stream));

    Tensor out = create_device_tensor(kv.shape(), out_dtype, kv.device(), StorageLayout::RowMajor);
    dispatch_compressor_pool(
        kv, score, state, partner_batch_row, partner_state_slot, write_state_slot, out, dims, stream);
    return out;
}

void compressor_pool(
    const Tensor& kv,
    const Tensor& score,
    Tensor& state,
    const Tensor& partner_batch_row,
    const Tensor& partner_state_slot,
    const Tensor& write_state_slot,
    Tensor& out,
    Stream* stream) {
    const detail::CompressorPoolTensorMeta kv_meta = extract_meta(kv);
    const detail::CompressorPoolTensorMeta score_meta = extract_meta(score);
    const detail::CompressorPoolTensorMeta state_meta = extract_meta(state);
    const detail::CompressorPoolTensorMeta pbr_meta = extract_meta(partner_batch_row);
    const detail::CompressorPoolTensorMeta pss_meta = extract_meta(partner_state_slot);
    const detail::CompressorPoolTensorMeta wss_meta = extract_meta(write_state_slot);
    const detail::CompressorPoolTensorMeta out_meta = extract_meta(out);

    const detail::CompressorPoolDims dims = detail::validate_compressor_pool_inputs(
        kv_meta,
        score_meta,
        state_meta,
        pbr_meta,
        pss_meta,
        wss_meta,
        &out_meta,
        out.dtype(),
        stream_device_ptr(stream));

    dispatch_compressor_pool(
        kv, score, state, partner_batch_row, partner_state_slot, write_state_slot, out, dims, stream);
}

}  // namespace amiom::ops
