// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/mhc.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "ops/mhc/mhc_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace {

[[nodiscard]] Shape make_shape_with_leading(
    const Shape& src, std::size_t src_trailing_rank, std::initializer_list<std::size_t> new_trailing) {
    const std::size_t leading_rank = src.rank() - src_trailing_rank;
    std::vector<std::size_t> dims;
    dims.reserve(leading_rank + new_trailing.size());
    for (std::size_t i = 0; i < leading_rank; ++i) {
        dims.push_back(src[i]);
    }
    for (const std::size_t d : new_trailing) {
        dims.push_back(d);
    }
    return Shape(std::move(dims));
}

}  // namespace

namespace detail {

namespace {

[[nodiscard]] bool ranges_overlap(const MhcTensorMeta& lhs, const MhcTensorMeta& rhs) noexcept {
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

[[nodiscard]] bool is_exact_same_range(const MhcTensorMeta& lhs, const MhcTensorMeta& rhs) noexcept {
    return lhs.buffer != nullptr && lhs.buffer == rhs.buffer && lhs.byte_offset == rhs.byte_offset &&
           lhs.byte_size == rhs.byte_size;
}

void validate_single_tensor_meta(const MhcTensorMeta& meta, const char* op_name, const char* arg_name) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(std::string(op_name) + ": " + arg_name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
}

void require_f32(const MhcTensorMeta& meta, const char* op_name, const char* arg_name) {
    if (meta.dtype != DataType::F32) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have dtype F32, got " +
            std::string(dtype_name(meta.dtype)));
    }
}

void require_same_device(const MhcTensorMeta& meta, const void* ref_device, const char* op_name, const char* arg_name) {
    if (meta.device != ref_device) {
        throw std::invalid_argument(std::string(op_name) + ": " + arg_name + " must reside on the same device");
    }
}

void require_stream_device(const void* stream_device, const void* ref_device, const char* op_name) {
    if (stream_device != nullptr && stream_device != ref_device) {
        throw std::invalid_argument(std::string(op_name) + ": stream must belong to the same device as inputs");
    }
}

[[nodiscard]] std::size_t compute_leading_rows(const Shape& shape, std::size_t trailing_rank, const char* op_name) {
    const std::size_t leading_rank = shape.rank() - trailing_rank;
    for (std::size_t i = 0; i < leading_rank; ++i) {
        if (shape[i] == 0u) {
            return 0u;
        }
    }
    std::size_t rows = 1u;
    for (std::size_t i = 0; i < leading_rank; ++i) {
        const std::size_t dim = shape[i];
        if (rows > std::numeric_limits<std::size_t>::max() / dim) {
            throw std::invalid_argument(
                std::string(op_name) + ": leading dimensions overflow row count for shape " + shape.to_string());
        }
        rows *= dim;
    }
    return rows;
}

void require_shape(const MhcTensorMeta& meta, const Shape& expected, const char* op_name, const char* arg_name) {
    if (*meta.shape != expected) {
        throw std::invalid_argument(
            std::string(op_name) + ": shape mismatch for " + arg_name + " " + meta.shape->to_string() + " (expected " +
            expected.to_string() + ")");
    }
}

void require_no_overlap(
    const MhcTensorMeta& out,
    const MhcTensorMeta& other,
    const char* op_name,
    const char* out_name,
    const char* other_name) {
    if (ranges_overlap(out, other)) {
        throw std::invalid_argument(std::string(op_name) + ": " + out_name + " must not alias " + other_name);
    }
}

[[nodiscard]] std::uint32_t capped_grid_dim(std::size_t count, std::uint32_t divisor) noexcept {
    const std::size_t blocks = (count - 1u) / static_cast<std::size_t>(divisor) + 1u;
    return (blocks > static_cast<std::size_t>(kMaxMhcGridDim)) ? kMaxMhcGridDim : static_cast<std::uint32_t>(blocks);
}

[[nodiscard]] HcStreamLaunchConfig compute_stream_launch_config(std::size_t rows, std::size_t dim, bool vectorized) {
    if (rows == 0u || dim == 0u) {
        return HcStreamLaunchConfig{0u, 0u, 0u, false};
    }
    const bool use_vec = vectorized && (dim % 4u == 0u);
    const std::size_t work_items = use_vec ? (dim / 4u) : dim;
    const std::uint32_t grid_x = capped_grid_dim(work_items, kMhcBlockSize);
    const std::uint32_t grid_y =
        (rows > static_cast<std::size_t>(kMaxMhcGridDim)) ? kMaxMhcGridDim : static_cast<std::uint32_t>(rows);
    return HcStreamLaunchConfig{
        .grid_x = grid_x,
        .grid_y = grid_y,
        .block_x = kMhcBlockSize,
        .vectorized = use_vec,
    };
}

}  // namespace

HcMixesDims validate_hc_mixes_inputs(
    const MhcTensorMeta& streams,
    const MhcTensorMeta& fn,
    const MhcTensorMeta* out,
    float norm_eps,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::hc_mixes";
    validate_single_tensor_meta(streams, kOp, "streams");
    validate_single_tensor_meta(fn, kOp, "fn");
    if (out != nullptr) {
        validate_single_tensor_meta(*out, kOp, "out");
    }

    require_f32(streams, kOp, "streams");
    require_f32(fn, kOp, "fn");
    require_same_device(fn, streams.device, kOp, "fn");

    if (!std::isfinite(norm_eps) || norm_eps < 0.0f) {
        throw std::invalid_argument(std::string(kOp) + ": norm_eps must be finite and >= 0");
    }

    if (streams.shape->rank() < 2u) {
        throw std::invalid_argument(
            std::string(kOp) + ": streams must have rank >= 2 ([..., 4, D]), got " + streams.shape->to_string());
    }
    const std::size_t rank = streams.shape->rank();
    if ((*streams.shape)[rank - 2u] != kHcMult) {
        throw std::invalid_argument(
            std::string(kOp) + ": streams second-to-last dim must be 4, got " + streams.shape->to_string());
    }
    const std::size_t dim = (*streams.shape)[rank - 1u];
    if (dim == 0u) {
        throw std::invalid_argument(std::string(kOp) + ": streams last dim D must be >= 1");
    }
    if (dim > std::numeric_limits<std::size_t>::max() / kHcMult) {
        throw std::invalid_argument(std::string(kOp) + ": flattened width 4 * D overflows size_t");
    }
    const std::size_t flat_k = kHcMult * dim;
    require_shape(fn, Shape{kHcMixDim, flat_k}, kOp, "fn");

    const std::size_t rows = compute_leading_rows(*streams.shape, 2u, kOp);

    if (out != nullptr) {
        require_f32(*out, kOp, "out");
        require_same_device(*out, streams.device, kOp, "out");
        const Shape expected_out = make_shape_with_leading(*streams.shape, 2u, {kHcMixDim});
        require_shape(*out, expected_out, kOp, "out");
        require_no_overlap(*out, streams, kOp, "out", "streams");
        require_no_overlap(*out, fn, kOp, "out", "fn");
    }

    require_stream_device(stream_device, streams.device, kOp);
    return HcMixesDims{.rows = rows, .dim = dim};
}

HcSplitDims validate_hc_split_sinkhorn_inputs(
    const MhcTensorMeta& mixes,
    const MhcTensorMeta& hc_scale,
    const MhcTensorMeta& hc_base,
    const MhcTensorMeta* pre_out,
    const MhcTensorMeta* post_out,
    const MhcTensorMeta* comb_out,
    int sinkhorn_iters,
    float eps,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::hc_split_sinkhorn";
    validate_single_tensor_meta(mixes, kOp, "mixes");
    validate_single_tensor_meta(hc_scale, kOp, "hc_scale");
    validate_single_tensor_meta(hc_base, kOp, "hc_base");

    const bool any_out = (pre_out != nullptr) || (post_out != nullptr) || (comb_out != nullptr);
    const bool all_out = (pre_out != nullptr) && (post_out != nullptr) && (comb_out != nullptr);
    if (any_out && !all_out) {
        throw std::invalid_argument(
            std::string(kOp) + ": pre_out, post_out, and comb_out must either all be provided or all be null");
    }
    if (all_out) {
        validate_single_tensor_meta(*pre_out, kOp, "pre_out");
        validate_single_tensor_meta(*post_out, kOp, "post_out");
        validate_single_tensor_meta(*comb_out, kOp, "comb_out");
    }

    require_f32(mixes, kOp, "mixes");
    require_f32(hc_scale, kOp, "hc_scale");
    require_f32(hc_base, kOp, "hc_base");
    require_same_device(hc_scale, mixes.device, kOp, "hc_scale");
    require_same_device(hc_base, mixes.device, kOp, "hc_base");

    if (sinkhorn_iters < 1) {
        throw std::invalid_argument(std::string(kOp) + ": sinkhorn_iters must be >= 1");
    }
    if (!std::isfinite(eps) || eps < 0.0f) {
        throw std::invalid_argument(std::string(kOp) + ": eps must be finite and >= 0");
    }

    if (mixes.shape->rank() < 1u) {
        throw std::invalid_argument(
            std::string(kOp) + ": mixes must have rank >= 1 ([..., 24]), got " + mixes.shape->to_string());
    }
    if ((*mixes.shape)[mixes.shape->rank() - 1u] != kHcMixDim) {
        throw std::invalid_argument(std::string(kOp) + ": mixes last dim must be 24, got " + mixes.shape->to_string());
    }
    require_shape(hc_scale, Shape{kHcScaleDim}, kOp, "hc_scale");
    require_shape(hc_base, Shape{kHcMixDim}, kOp, "hc_base");

    const std::size_t rows = compute_leading_rows(*mixes.shape, 1u, kOp);

    if (all_out) {
        require_f32(*pre_out, kOp, "pre_out");
        require_f32(*post_out, kOp, "post_out");
        require_f32(*comb_out, kOp, "comb_out");
        require_same_device(*pre_out, mixes.device, kOp, "pre_out");
        require_same_device(*post_out, mixes.device, kOp, "post_out");
        require_same_device(*comb_out, mixes.device, kOp, "comb_out");

        const Shape expected_pre = make_shape_with_leading(*mixes.shape, 1u, {kHcMult});
        const Shape expected_comb = make_shape_with_leading(*mixes.shape, 1u, {kHcMult, kHcMult});
        require_shape(*pre_out, expected_pre, kOp, "pre_out");
        require_shape(*post_out, expected_pre, kOp, "post_out");
        require_shape(*comb_out, expected_comb, kOp, "comb_out");

        require_no_overlap(*pre_out, mixes, kOp, "pre_out", "mixes");
        require_no_overlap(*pre_out, hc_scale, kOp, "pre_out", "hc_scale");
        require_no_overlap(*pre_out, hc_base, kOp, "pre_out", "hc_base");
        require_no_overlap(*post_out, mixes, kOp, "post_out", "mixes");
        require_no_overlap(*post_out, hc_scale, kOp, "post_out", "hc_scale");
        require_no_overlap(*post_out, hc_base, kOp, "post_out", "hc_base");
        require_no_overlap(*comb_out, mixes, kOp, "comb_out", "mixes");
        require_no_overlap(*comb_out, hc_scale, kOp, "comb_out", "hc_scale");
        require_no_overlap(*comb_out, hc_base, kOp, "comb_out", "hc_base");
        require_no_overlap(*pre_out, *post_out, kOp, "pre_out", "post_out");
        require_no_overlap(*pre_out, *comb_out, kOp, "pre_out", "comb_out");
        require_no_overlap(*post_out, *comb_out, kOp, "post_out", "comb_out");
    }

    require_stream_device(stream_device, mixes.device, kOp);
    return HcSplitDims{.rows = rows};
}

HcPreDims validate_hc_pre_inputs(
    const MhcTensorMeta& streams, const MhcTensorMeta& pre, const MhcTensorMeta* out, const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::hc_pre";
    validate_single_tensor_meta(streams, kOp, "streams");
    validate_single_tensor_meta(pre, kOp, "pre");
    if (out != nullptr) {
        validate_single_tensor_meta(*out, kOp, "out");
    }

    require_f32(streams, kOp, "streams");
    require_f32(pre, kOp, "pre");
    require_same_device(pre, streams.device, kOp, "pre");

    if (streams.shape->rank() < 2u) {
        throw std::invalid_argument(
            std::string(kOp) + ": streams must have rank >= 2 ([..., 4, D]), got " + streams.shape->to_string());
    }
    const std::size_t rank = streams.shape->rank();
    if ((*streams.shape)[rank - 2u] != kHcMult) {
        throw std::invalid_argument(
            std::string(kOp) + ": streams second-to-last dim must be 4, got " + streams.shape->to_string());
    }
    const std::size_t dim = (*streams.shape)[rank - 1u];
    const Shape expected_pre = make_shape_with_leading(*streams.shape, 2u, {kHcMult});
    require_shape(pre, expected_pre, kOp, "pre");

    const std::size_t rows = compute_leading_rows(*streams.shape, 2u, kOp);

    if (out != nullptr) {
        require_f32(*out, kOp, "out");
        require_same_device(*out, streams.device, kOp, "out");
        const Shape expected_out = make_shape_with_leading(*streams.shape, 2u, {dim});
        require_shape(*out, expected_out, kOp, "out");
        require_no_overlap(*out, streams, kOp, "out", "streams");
        require_no_overlap(*out, pre, kOp, "out", "pre");
    }

    require_stream_device(stream_device, streams.device, kOp);
    return HcPreDims{.rows = rows, .dim = dim};
}

HcPostDims validate_hc_post_inputs(
    const MhcTensorMeta& x,
    const MhcTensorMeta& residual,
    const MhcTensorMeta& post,
    const MhcTensorMeta& comb,
    const MhcTensorMeta* out,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::hc_post";
    validate_single_tensor_meta(x, kOp, "x");
    validate_single_tensor_meta(residual, kOp, "residual");
    validate_single_tensor_meta(post, kOp, "post");
    validate_single_tensor_meta(comb, kOp, "comb");
    if (out != nullptr) {
        validate_single_tensor_meta(*out, kOp, "out");
    }

    if (x.dtype != DataType::F32 && x.dtype != DataType::BF16) {
        throw std::invalid_argument(
            std::string(kOp) + ": x must have dtype F32 or BF16, got " + std::string(dtype_name(x.dtype)));
    }
    require_f32(residual, kOp, "residual");
    require_f32(post, kOp, "post");
    require_f32(comb, kOp, "comb");
    require_same_device(residual, x.device, kOp, "residual");
    require_same_device(post, x.device, kOp, "post");
    require_same_device(comb, x.device, kOp, "comb");

    if (x.shape->rank() < 1u) {
        throw std::invalid_argument(
            std::string(kOp) + ": x must have rank >= 1 ([..., D]), got " + x.shape->to_string());
    }
    const std::size_t dim = (*x.shape)[x.shape->rank() - 1u];
    const Shape expected_res = make_shape_with_leading(*x.shape, 1u, {kHcMult, dim});
    const Shape expected_post = make_shape_with_leading(*x.shape, 1u, {kHcMult});
    const Shape expected_comb = make_shape_with_leading(*x.shape, 1u, {kHcMult, kHcMult});
    require_shape(residual, expected_res, kOp, "residual");
    require_shape(post, expected_post, kOp, "post");
    require_shape(comb, expected_comb, kOp, "comb");

    const std::size_t rows = compute_leading_rows(*x.shape, 1u, kOp);

    if (out != nullptr) {
        require_f32(*out, kOp, "out");
        require_same_device(*out, x.device, kOp, "out");
        require_shape(*out, expected_res, kOp, "out");
        require_no_overlap(*out, x, kOp, "out", "x");
        require_no_overlap(*out, post, kOp, "out", "post");
        require_no_overlap(*out, comb, kOp, "out", "comb");
        if (ranges_overlap(*out, residual) && !is_exact_same_range(*out, residual)) {
            throw std::invalid_argument(
                std::string(kOp) + ": out may only alias residual when pointing to the exact same tensor range");
        }
    }

    require_stream_device(stream_device, x.device, kOp);
    return HcPostDims{.rows = rows, .dim = dim};
}

HcMixesLaunchConfig compute_hc_mixes_launch_config(std::size_t rows, std::size_t dim) {
    if (rows == 0u || dim == 0u) {
        return HcMixesLaunchConfig{0u, 0u, 0u, false, false};
    }
    if (rows < kMhcPrefillRowThreshold) {
        return HcMixesLaunchConfig{
            .grid_x = static_cast<std::uint32_t>(kHcMixDim),
            .grid_y = static_cast<std::uint32_t>(rows),
            .block_x = kMhcBlockSize,
            .use_prefill = false,
            .use_nontemporal_fn = (rows == 1u),
        };
    }
    const std::uint32_t grid_x =
        (rows > static_cast<std::size_t>(kMaxMhcGridDim)) ? kMaxMhcGridDim : static_cast<std::uint32_t>(rows);
    return HcMixesLaunchConfig{
        .grid_x = grid_x,
        .grid_y = 1u,
        .block_x = kMhcBlockSize,
        .use_prefill = true,
        .use_nontemporal_fn = false,
    };
}

HcSinkhornLaunchConfig compute_hc_sinkhorn_launch_config(std::size_t rows) {
    if (rows == 0u) {
        return HcSinkhornLaunchConfig{0u, 0u};
    }
    return HcSinkhornLaunchConfig{
        .grid_x = capped_grid_dim(rows, kMhcSinkhornRowsPerBlock),
        .block_x = kMhcBlockSize,
    };
}

HcStreamLaunchConfig compute_hc_pre_launch_config(std::size_t rows, std::size_t dim, bool vectorized) {
    return compute_stream_launch_config(rows, dim, vectorized);
}

HcStreamLaunchConfig compute_hc_post_launch_config(std::size_t rows, std::size_t dim, bool vectorized) {
    return compute_stream_launch_config(rows, dim, vectorized);
}

}  // namespace detail

namespace {

[[nodiscard]] detail::MhcTensorMeta extract_meta(const Tensor& tensor) noexcept {
    const auto& buf = tensor.buffer();
    const bool has_buf = static_cast<bool>(buf);
    return detail::MhcTensorMeta{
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

void dispatch_hc_mixes(
    const Tensor& streams, const Tensor& fn, Tensor& out, detail::HcMixesDims dims, float norm_eps, Stream* stream) {
    if (dims.rows == 0u) {
        return;
    }
    const detail::HcMixesLaunchConfig config = detail::compute_hc_mixes_launch_config(dims.rows, dims.dim);
    Stream& target_stream = (stream != nullptr) ? *stream : streams.device().compute_stream();
    amiom::detail::ScopedDevice guard(streams.device().ordinal());
    detail::launch_hc_mixes_kernel(
        streams.data_as<const float>(),
        fn.data_as<const float>(),
        out.data_as<float>(),
        dims.rows,
        dims.dim,
        norm_eps,
        config,
        target_stream.raw());
}

void dispatch_hc_split_sinkhorn(
    const Tensor& mixes,
    const Tensor& hc_scale,
    const Tensor& hc_base,
    Tensor& pre_out,
    Tensor& post_out,
    Tensor& comb_out,
    detail::HcSplitDims dims,
    int sinkhorn_iters,
    float eps,
    Stream* stream) {
    if (dims.rows == 0u) {
        return;
    }
    const detail::HcSinkhornLaunchConfig config = detail::compute_hc_sinkhorn_launch_config(dims.rows);
    Stream& target_stream = (stream != nullptr) ? *stream : mixes.device().compute_stream();
    amiom::detail::ScopedDevice guard(mixes.device().ordinal());
    detail::launch_hc_split_sinkhorn_kernel(
        mixes.data_as<const float>(),
        hc_scale.data_as<const float>(),
        hc_base.data_as<const float>(),
        pre_out.data_as<float>(),
        post_out.data_as<float>(),
        comb_out.data_as<float>(),
        dims.rows,
        sinkhorn_iters,
        eps,
        config,
        target_stream.raw());
}

void dispatch_hc_pre(const Tensor& streams, const Tensor& pre, Tensor& out, detail::HcPreDims dims, Stream* stream) {
    if (dims.rows == 0u || dims.dim == 0u) {
        return;
    }
    const bool aligned = is_ptr_aligned(streams.data(), 16u) && is_ptr_aligned(out.data(), 16u);
    const detail::HcStreamLaunchConfig config = detail::compute_hc_pre_launch_config(dims.rows, dims.dim, aligned);
    Stream& target_stream = (stream != nullptr) ? *stream : streams.device().compute_stream();
    amiom::detail::ScopedDevice guard(streams.device().ordinal());
    detail::launch_hc_pre_kernel(
        streams.data_as<const float>(),
        pre.data_as<const float>(),
        out.data_as<float>(),
        dims.rows,
        dims.dim,
        config,
        target_stream.raw());
}

void dispatch_hc_post(
    const Tensor& x,
    const Tensor& residual,
    const Tensor& post,
    const Tensor& comb,
    Tensor& out,
    detail::HcPostDims dims,
    Stream* stream) {
    if (dims.rows == 0u || dims.dim == 0u) {
        return;
    }
    const std::size_t x_align = (x.dtype() == DataType::BF16) ? 8u : 16u;
    const bool aligned =
        is_ptr_aligned(x.data(), x_align) && is_ptr_aligned(residual.data(), 16u) && is_ptr_aligned(out.data(), 16u);
    const detail::HcStreamLaunchConfig config = detail::compute_hc_post_launch_config(dims.rows, dims.dim, aligned);
    Stream& target_stream = (stream != nullptr) ? *stream : x.device().compute_stream();
    amiom::detail::ScopedDevice guard(x.device().ordinal());
    detail::launch_hc_post_kernel(
        x.data(),
        x.dtype(),
        residual.data_as<const float>(),
        post.data_as<const float>(),
        comb.data_as<const float>(),
        out.data_as<float>(),
        dims.rows,
        dims.dim,
        config,
        target_stream.raw());
}

}  // namespace

Tensor hc_mixes(const Tensor& streams, const Tensor& fn, float norm_eps, Stream* stream) {
    const detail::MhcTensorMeta streams_meta = extract_meta(streams);
    const detail::MhcTensorMeta fn_meta = extract_meta(fn);
    const detail::HcMixesDims dims =
        detail::validate_hc_mixes_inputs(streams_meta, fn_meta, nullptr, norm_eps, stream_device_ptr(stream));

    Tensor out = create_device_tensor(
        make_shape_with_leading(streams.shape(), 2u, {kHcMixDim}),
        DataType::F32,
        streams.device(),
        StorageLayout::RowMajor);
    dispatch_hc_mixes(streams, fn, out, dims, norm_eps, stream);
    return out;
}

void hc_mixes(const Tensor& streams, const Tensor& fn, Tensor& out, float norm_eps, Stream* stream) {
    const detail::MhcTensorMeta streams_meta = extract_meta(streams);
    const detail::MhcTensorMeta fn_meta = extract_meta(fn);
    const detail::MhcTensorMeta out_meta = extract_meta(out);
    const detail::HcMixesDims dims =
        detail::validate_hc_mixes_inputs(streams_meta, fn_meta, &out_meta, norm_eps, stream_device_ptr(stream));
    dispatch_hc_mixes(streams, fn, out, dims, norm_eps, stream);
}

HcSplitOutputs hc_split_sinkhorn(
    const Tensor& mixes, const Tensor& hc_scale, const Tensor& hc_base, int sinkhorn_iters, float eps, Stream* stream) {
    const detail::MhcTensorMeta mixes_meta = extract_meta(mixes);
    const detail::MhcTensorMeta scale_meta = extract_meta(hc_scale);
    const detail::MhcTensorMeta base_meta = extract_meta(hc_base);
    const detail::HcSplitDims dims = detail::validate_hc_split_sinkhorn_inputs(
        mixes_meta, scale_meta, base_meta, nullptr, nullptr, nullptr, sinkhorn_iters, eps, stream_device_ptr(stream));

    Device& device = mixes.device();
    const Shape pre_shape = make_shape_with_leading(mixes.shape(), 1u, {kHcMult});
    const Shape comb_shape = make_shape_with_leading(mixes.shape(), 1u, {kHcMult, kHcMult});
    HcSplitOutputs outputs{
        .pre = create_device_tensor(pre_shape, DataType::F32, device, StorageLayout::RowMajor),
        .post = create_device_tensor(pre_shape, DataType::F32, device, StorageLayout::RowMajor),
        .comb = create_device_tensor(comb_shape, DataType::F32, device, StorageLayout::RowMajor),
    };
    dispatch_hc_split_sinkhorn(
        mixes, hc_scale, hc_base, outputs.pre, outputs.post, outputs.comb, dims, sinkhorn_iters, eps, stream);
    return outputs;
}

void hc_split_sinkhorn(
    const Tensor& mixes,
    const Tensor& hc_scale,
    const Tensor& hc_base,
    Tensor& pre_out,
    Tensor& post_out,
    Tensor& comb_out,
    int sinkhorn_iters,
    float eps,
    Stream* stream) {
    const detail::MhcTensorMeta mixes_meta = extract_meta(mixes);
    const detail::MhcTensorMeta scale_meta = extract_meta(hc_scale);
    const detail::MhcTensorMeta base_meta = extract_meta(hc_base);
    const detail::MhcTensorMeta pre_meta = extract_meta(pre_out);
    const detail::MhcTensorMeta post_meta = extract_meta(post_out);
    const detail::MhcTensorMeta comb_meta = extract_meta(comb_out);
    const detail::HcSplitDims dims = detail::validate_hc_split_sinkhorn_inputs(
        mixes_meta,
        scale_meta,
        base_meta,
        &pre_meta,
        &post_meta,
        &comb_meta,
        sinkhorn_iters,
        eps,
        stream_device_ptr(stream));
    dispatch_hc_split_sinkhorn(
        mixes, hc_scale, hc_base, pre_out, post_out, comb_out, dims, sinkhorn_iters, eps, stream);
}

Tensor hc_pre(const Tensor& streams, const Tensor& pre, Stream* stream) {
    const detail::MhcTensorMeta streams_meta = extract_meta(streams);
    const detail::MhcTensorMeta pre_meta = extract_meta(pre);
    const detail::HcPreDims dims =
        detail::validate_hc_pre_inputs(streams_meta, pre_meta, nullptr, stream_device_ptr(stream));

    Tensor out = create_device_tensor(
        make_shape_with_leading(streams.shape(), 2u, {dims.dim}),
        DataType::F32,
        streams.device(),
        StorageLayout::RowMajor);
    dispatch_hc_pre(streams, pre, out, dims, stream);
    return out;
}

void hc_pre(const Tensor& streams, const Tensor& pre, Tensor& out, Stream* stream) {
    const detail::MhcTensorMeta streams_meta = extract_meta(streams);
    const detail::MhcTensorMeta pre_meta = extract_meta(pre);
    const detail::MhcTensorMeta out_meta = extract_meta(out);
    const detail::HcPreDims dims =
        detail::validate_hc_pre_inputs(streams_meta, pre_meta, &out_meta, stream_device_ptr(stream));
    dispatch_hc_pre(streams, pre, out, dims, stream);
}

Tensor hc_post(const Tensor& x, const Tensor& residual, const Tensor& post, const Tensor& comb, Stream* stream) {
    const detail::MhcTensorMeta x_meta = extract_meta(x);
    const detail::MhcTensorMeta res_meta = extract_meta(residual);
    const detail::MhcTensorMeta post_meta = extract_meta(post);
    const detail::MhcTensorMeta comb_meta = extract_meta(comb);
    const detail::HcPostDims dims =
        detail::validate_hc_post_inputs(x_meta, res_meta, post_meta, comb_meta, nullptr, stream_device_ptr(stream));

    Tensor out = create_device_tensor(residual.shape(), DataType::F32, x.device(), StorageLayout::RowMajor);
    dispatch_hc_post(x, residual, post, comb, out, dims, stream);
    return out;
}

void hc_post(
    const Tensor& x, const Tensor& residual, const Tensor& post, const Tensor& comb, Tensor& out, Stream* stream) {
    const detail::MhcTensorMeta x_meta = extract_meta(x);
    const detail::MhcTensorMeta res_meta = extract_meta(residual);
    const detail::MhcTensorMeta post_meta = extract_meta(post);
    const detail::MhcTensorMeta comb_meta = extract_meta(comb);
    const detail::MhcTensorMeta out_meta = extract_meta(out);
    const detail::HcPostDims dims =
        detail::validate_hc_post_inputs(x_meta, res_meta, post_meta, comb_meta, &out_meta, stream_device_ptr(stream));
    dispatch_hc_post(x, residual, post, comb, out, dims, stream);
}

}  // namespace amiom::ops
