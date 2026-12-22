// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/rope.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "ops/rope/rope_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace detail {

namespace {

[[nodiscard]] bool ranges_overlap(const RopeTensorMeta& lhs, const RopeTensorMeta& rhs) noexcept {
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

[[nodiscard]] bool is_exact_same_range(const RopeTensorMeta& lhs, const RopeTensorMeta& rhs) noexcept {
    return lhs.buffer != nullptr && lhs.buffer == rhs.buffer && lhs.byte_offset == rhs.byte_offset &&
           lhs.byte_size == rhs.byte_size;
}

void validate_single_tensor_meta(const RopeTensorMeta& meta, const char* op_name, const char* arg_name) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(std::string(op_name) + ": " + arg_name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
}

void require_same_device(
    const RopeTensorMeta& meta, const void* ref_device, const char* op_name, const char* arg_name) {
    if (meta.device != ref_device) {
        throw std::invalid_argument(std::string(op_name) + ": " + arg_name + " must reside on the same device");
    }
}

void require_no_overlap(
    const RopeTensorMeta& out,
    const RopeTensorMeta& other,
    const char* op_name,
    const char* out_name,
    const char* other_name) {
    if (ranges_overlap(out, other)) {
        throw std::invalid_argument(std::string(op_name) + ": " + out_name + " must not alias " + other_name);
    }
}

[[nodiscard]] std::uint32_t capped_grid_dim(std::size_t count, std::uint32_t divisor) noexcept {
    const std::size_t blocks = (count - 1u) / static_cast<std::size_t>(divisor) + 1u;
    return (blocks > static_cast<std::size_t>(kMaxRopeGridDim)) ? kMaxRopeGridDim : static_cast<std::uint32_t>(blocks);
}

}  // namespace

void validate_rope_config(const RopeTableConfig& cfg) {
    constexpr const char* kOp = "amiom::ops::build_rope_cos_sin";
    if (cfg.rope_dim < 2u || (cfg.rope_dim % 2u) != 0u) {
        throw std::invalid_argument(
            std::string(kOp) + ": rope_dim must be even and >= 2, got " + std::to_string(cfg.rope_dim));
    }
    if (!std::isfinite(cfg.base) || cfg.base <= 0.0) {
        throw std::invalid_argument(std::string(kOp) + ": base must be finite and > 0");
    }
    if (!std::isfinite(cfg.factor) || cfg.factor <= 0.0) {
        throw std::invalid_argument(std::string(kOp) + ": factor must be finite and > 0");
    }
    if (cfg.original_seq_len > 0u) {
        if (cfg.base <= 1.0) {
            throw std::invalid_argument(std::string(kOp) + ": YaRN requires base > 1.0");
        }
        if (!std::isfinite(cfg.beta_fast) || cfg.beta_fast <= 0.0) {
            throw std::invalid_argument(std::string(kOp) + ": YaRN requires finite beta_fast > 0");
        }
        if (!std::isfinite(cfg.beta_slow) || cfg.beta_slow <= 0.0) {
            throw std::invalid_argument(std::string(kOp) + ": YaRN requires finite beta_slow > 0");
        }
    }
}

RopeDims validate_rope_inputs(
    const RopeTensorMeta& x,
    const RopeTensorMeta& cos_sin,
    const RopeTensorMeta& positions,
    const RopeTensorMeta* out,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::rope";
    validate_single_tensor_meta(x, kOp, "x");
    validate_single_tensor_meta(cos_sin, kOp, "cos_sin");
    validate_single_tensor_meta(positions, kOp, "positions");
    if (out != nullptr) {
        validate_single_tensor_meta(*out, kOp, "out");
    }

    if (x.dtype != DataType::BF16 && x.dtype != DataType::F32) {
        throw std::invalid_argument(
            std::string(kOp) + ": x must have dtype BF16 or F32, got " + std::string(dtype_name(x.dtype)));
    }
    if (cos_sin.dtype != DataType::F32) {
        throw std::invalid_argument(
            std::string(kOp) + ": cos_sin must have dtype F32, got " + std::string(dtype_name(cos_sin.dtype)));
    }
    if (positions.dtype != DataType::I32) {
        throw std::invalid_argument(
            std::string(kOp) + ": positions must have dtype I32, got " + std::string(dtype_name(positions.dtype)));
    }

    require_same_device(cos_sin, x.device, kOp, "cos_sin");
    require_same_device(positions, x.device, kOp, "positions");

    const std::size_t x_rank = x.shape->rank();
    if (x_rank != 2u && x_rank != 3u) {
        throw std::invalid_argument(
            std::string(kOp) + ": x must have rank 2 ([R, D]) or 3 ([R, H, D]), got " + x.shape->to_string());
    }
    const std::size_t rows = (*x.shape)[0];
    const std::size_t heads = (x_rank == 3u) ? (*x.shape)[1] : 1u;
    const std::size_t head_dim = (x_rank == 3u) ? (*x.shape)[2] : (*x.shape)[1];
    if (x_rank == 3u && heads == 0u) {
        throw std::invalid_argument(
            std::string(kOp) + ": rank-3 x head count H must be >= 1, got " + x.shape->to_string());
    }

    if (cos_sin.shape->rank() != 2u) {
        throw std::invalid_argument(
            std::string(kOp) + ": cos_sin must have rank 2 ([max_pos, rope_dim]), got " + cos_sin.shape->to_string());
    }
    const std::size_t max_pos = (*cos_sin.shape)[0];
    const std::size_t rope_dim = (*cos_sin.shape)[1];
    if (rope_dim < 2u || (rope_dim % 2u) != 0u) {
        throw std::invalid_argument(
            std::string(kOp) + ": cos_sin rope_dim must be even and >= 2, got " + std::to_string(rope_dim));
    }
    if (head_dim < rope_dim) {
        throw std::invalid_argument(
            std::string(kOp) + ": x head_dim (" + std::to_string(head_dim) + ") must be >= rope_dim (" +
            std::to_string(rope_dim) + ")");
    }

    const Shape expected_pos{rows};
    if (*positions.shape != expected_pos) {
        throw std::invalid_argument(
            std::string(kOp) + ": positions shape mismatch " + positions.shape->to_string() + " (expected " +
            expected_pos.to_string() + ")");
    }

    bool in_place = false;
    if (out != nullptr) {
        if (out->dtype != x.dtype) {
            throw std::invalid_argument(
                std::string(kOp) + ": out dtype (" + std::string(dtype_name(out->dtype)) + ") must match x dtype (" +
                std::string(dtype_name(x.dtype)) + ")");
        }
        require_same_device(*out, x.device, kOp, "out");
        if (*out->shape != *x.shape) {
            throw std::invalid_argument(
                std::string(kOp) + ": out shape mismatch " + out->shape->to_string() + " (expected " +
                x.shape->to_string() + ")");
        }
        require_no_overlap(*out, cos_sin, kOp, "out", "cos_sin");
        require_no_overlap(*out, positions, kOp, "out", "positions");
        in_place = is_exact_same_range(*out, x);
        if (ranges_overlap(*out, x) && !in_place) {
            throw std::invalid_argument(
                std::string(kOp) + ": out may only alias x when pointing to the exact same tensor range");
        }
    }

    if (stream_device != nullptr && stream_device != x.device) {
        throw std::invalid_argument(std::string(kOp) + ": stream must belong to the same device as inputs");
    }

    return RopeDims{
        .rows = rows,
        .heads = heads,
        .head_dim = head_dim,
        .rope_dim = rope_dim,
        .max_pos = max_pos,
        .in_place = in_place,
    };
}

RopeLaunchConfig compute_rope_launch_config(std::size_t rows, std::size_t heads) {
    if (rows == 0u || heads == 0u) {
        return RopeLaunchConfig{0u, 0u, 0u, 0u, false};
    }
    const bool decode_nt = (rows == 1u);
    const std::uint32_t heads_per_block =
        decode_nt ? 1u : static_cast<std::uint32_t>(std::min<std::size_t>(heads, kRopeMaxHeadsPerBlock));
    const std::uint32_t grid_x = capped_grid_dim(heads, heads_per_block);
    const std::uint32_t grid_y =
        (rows > static_cast<std::size_t>(kMaxRopeGridDim)) ? kMaxRopeGridDim : static_cast<std::uint32_t>(rows);
    return RopeLaunchConfig{
        .grid_x = grid_x,
        .grid_y = grid_y,
        .block_x = heads_per_block * kRopeWaveSize,
        .heads_per_block = heads_per_block,
        .decode_nt = decode_nt,
    };
}

}  // namespace detail

namespace {

[[nodiscard]] detail::RopeTensorMeta extract_meta(const Tensor& tensor) noexcept {
    const auto& buf = tensor.buffer();
    const bool has_buf = static_cast<bool>(buf);
    return detail::RopeTensorMeta{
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

void dispatch_rope(
    const Tensor& x,
    const Tensor& cos_sin,
    const Tensor& positions,
    Tensor& out,
    const detail::RopeDims& dims,
    bool inverse,
    Stream* stream) {
    if (dims.rows == 0u) {
        return;
    }
    const detail::RopeLaunchConfig config = detail::compute_rope_launch_config(dims.rows, dims.heads);
    Stream& target_stream = (stream != nullptr) ? *stream : x.device().compute_stream();
    amiom::detail::ScopedDevice guard(x.device().ordinal());
    detail::launch_rope_kernel(
        x.data(),
        cos_sin.data_as<const float>(),
        positions.data_as<const std::int32_t>(),
        out.data(),
        x.dtype(),
        dims,
        inverse,
        config,
        target_stream.raw());
}

}  // namespace

void fill_rope_cos_sin_host(
    std::size_t start_pos, std::size_t end_pos, const RopeTableConfig& cfg, std::span<float> out) {
    detail::validate_rope_config(cfg);
    if (end_pos < start_pos) {
        throw std::invalid_argument(
            "amiom::ops::fill_rope_cos_sin_host: end_pos (" + std::to_string(end_pos) + ") must be >= start_pos (" +
            std::to_string(start_pos) + ")");
    }
    const std::size_t rows = end_pos - start_pos;
    if (rows > std::numeric_limits<std::size_t>::max() / cfg.rope_dim) {
        throw std::invalid_argument("amiom::ops::fill_rope_cos_sin_host: table size overflows size_t");
    }
    if (out.size() != rows * cfg.rope_dim) {
        throw std::invalid_argument(
            "amiom::ops::fill_rope_cos_sin_host: output size (" + std::to_string(out.size()) +
            ") != " + std::to_string(rows * cfg.rope_dim));
    }

    const std::size_t half = cfg.rope_dim / 2u;
    const double dim_d = static_cast<double>(cfg.rope_dim);
    double yarn_low = 0.0;
    double yarn_high = 0.0;
    if (cfg.original_seq_len > 0u) {
        constexpr double kTwoPi = 2.0 * std::numbers::pi;
        const double log_base = std::log(cfg.base);
        const double orig_d = static_cast<double>(cfg.original_seq_len);
        const auto corrected_dim = [&](double rot) {
            return dim_d * std::log(orig_d / (rot * kTwoPi)) / (2.0 * log_base);
        };
        yarn_low = std::max(std::floor(corrected_dim(cfg.beta_fast)), 0.0);
        yarn_high = std::min(std::ceil(corrected_dim(cfg.beta_slow)), static_cast<double>(cfg.rope_dim - 1u));
    }

    const double yarn_denom = std::max(yarn_high - yarn_low, 1e-3);
    for (std::size_t i = 0; i < half; ++i) {
        double freq = 1.0 / std::pow(cfg.base, static_cast<double>(2u * i) / dim_d);
        if (cfg.original_seq_len > 0u) {
            const double ramp = std::clamp((static_cast<double>(i) - yarn_low) / yarn_denom, 0.0, 1.0);
            const double smooth = 1.0 - ramp;
            freq = (freq / cfg.factor) * (1.0 - smooth) + freq * smooth;
        }
        for (std::size_t r = 0; r < rows; ++r) {
            const double pos = static_cast<double>(start_pos + r);
            const double angle = pos * freq;
            float* row_out = out.data() + r * cfg.rope_dim;
            row_out[i] = static_cast<float>(std::cos(angle));
            row_out[half + i] = static_cast<float>(std::sin(angle));
        }
    }
}

std::vector<float> build_rope_cos_sin_host(std::size_t start_pos, std::size_t end_pos, const RopeTableConfig& cfg) {
    detail::validate_rope_config(cfg);
    if (end_pos < start_pos) {
        throw std::invalid_argument(
            "amiom::ops::build_rope_cos_sin_host: end_pos (" + std::to_string(end_pos) + ") must be >= start_pos (" +
            std::to_string(start_pos) + ")");
    }
    const std::size_t rows = end_pos - start_pos;
    if (rows == 0u) {
        return {};
    }
    if (rows > std::numeric_limits<std::size_t>::max() / cfg.rope_dim) {
        throw std::invalid_argument("amiom::ops::build_rope_cos_sin_host: table size overflows size_t");
    }
    std::vector<float> table(rows * cfg.rope_dim);
    fill_rope_cos_sin_host(start_pos, end_pos, cfg, std::span<float>{table.data(), table.size()});
    return table;
}

Tensor build_rope_cos_sin(std::size_t max_pos, const RopeTableConfig& cfg, Device& device, Stream* stream) {
    if (stream != nullptr && &stream->device() != &device) {
        throw std::invalid_argument("amiom::ops::build_rope_cos_sin: stream must belong to the target device");
    }
    const std::vector<float> host_table = build_rope_cos_sin_host(0u, max_pos, cfg);
    return Tensor::from_vector<float>(
        host_table, Shape{max_pos, cfg.rope_dim}, DataType::F32, device, stream, StorageLayout::RowMajor);
}

Tensor rope(const Tensor& x, const Tensor& cos_sin, const Tensor& positions, bool inverse, Stream* stream) {
    const detail::RopeTensorMeta x_meta = extract_meta(x);
    const detail::RopeTensorMeta cs_meta = extract_meta(cos_sin);
    const detail::RopeTensorMeta pos_meta = extract_meta(positions);
    const detail::RopeDims dims =
        detail::validate_rope_inputs(x_meta, cs_meta, pos_meta, nullptr, stream_device_ptr(stream));

    Tensor out = create_device_tensor(x.shape(), x.dtype(), x.device(), StorageLayout::RowMajor);
    dispatch_rope(x, cos_sin, positions, out, dims, inverse, stream);
    return out;
}

void rope(const Tensor& x, const Tensor& cos_sin, const Tensor& positions, Tensor& out, bool inverse, Stream* stream) {
    const detail::RopeTensorMeta x_meta = extract_meta(x);
    const detail::RopeTensorMeta cs_meta = extract_meta(cos_sin);
    const detail::RopeTensorMeta pos_meta = extract_meta(positions);
    const detail::RopeTensorMeta out_meta = extract_meta(out);
    const detail::RopeDims dims =
        detail::validate_rope_inputs(x_meta, cs_meta, pos_meta, &out_meta, stream_device_ptr(stream));
    dispatch_rope(x, cos_sin, positions, out, dims, inverse, stream);
}

}  // namespace amiom::ops
