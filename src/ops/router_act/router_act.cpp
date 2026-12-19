// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/router_act.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "ops/router_act/router_act_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace detail {

namespace {

[[nodiscard]] bool ranges_overlap(const RouterTensorMeta& lhs, const RouterTensorMeta& rhs) noexcept {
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

void validate_single_tensor_meta(const RouterTensorMeta& meta, const char* op_name, const char* arg_name) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(std::string(op_name) + ": " + arg_name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
}

void require_dtype(const RouterTensorMeta& meta, DataType expected, const char* op_name, const char* arg_name) {
    if (meta.dtype != expected) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have dtype " + std::string(dtype_name(expected)) +
            ", got " + std::string(dtype_name(meta.dtype)));
    }
}

void require_f32_or_bf16(const RouterTensorMeta& meta, const char* op_name, const char* arg_name) {
    if (meta.dtype != DataType::F32 && meta.dtype != DataType::BF16) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have dtype F32 or BF16, got " +
            std::string(dtype_name(meta.dtype)));
    }
}

void require_mask_dtype(const RouterTensorMeta& meta, const char* op_name) {
    if (meta.dtype != DataType::I32 && meta.dtype != DataType::U8 && meta.dtype != DataType::BOOL) {
        throw std::invalid_argument(
            std::string(op_name) + ": image_mask must have dtype I32, U8, or BOOL, got " +
            std::string(dtype_name(meta.dtype)));
    }
}

void require_same_device(
    const RouterTensorMeta& meta, const void* ref_device, const char* op_name, const char* arg_name) {
    if (meta.device != ref_device) {
        throw std::invalid_argument(std::string(op_name) + ": " + arg_name + " must reside on the same device");
    }
}

void require_stream_device(const void* stream_device, const void* ref_device, const char* op_name) {
    if (stream_device != nullptr && stream_device != ref_device) {
        throw std::invalid_argument(std::string(op_name) + ": stream must belong to the same device as inputs");
    }
}

void require_shape(const RouterTensorMeta& meta, const Shape& expected, const char* op_name, const char* arg_name) {
    if (*meta.shape != expected) {
        throw std::invalid_argument(
            std::string(op_name) + ": shape mismatch for " + arg_name + " " + meta.shape->to_string() + " (expected " +
            expected.to_string() + ")");
    }
}

void require_no_overlap(
    const RouterTensorMeta& out,
    const RouterTensorMeta& other,
    const char* op_name,
    const char* out_name,
    const char* other_name) {
    if (ranges_overlap(out, other)) {
        throw std::invalid_argument(std::string(op_name) + ": " + out_name + " must not alias " + other_name);
    }
}

void validate_common_params(const RouterValidationParams& params, std::size_t experts, const char* op_name) {
    if (experts < 1u || experts > kRouterMaxExperts) {
        throw std::invalid_argument(
            std::string(op_name) + ": expert count E must be in [1, " + std::to_string(kRouterMaxExperts) + "], got " +
            std::to_string(experts));
    }
    if (params.top_k < 1 || params.top_k > kRouterMaxTopK || static_cast<std::size_t>(params.top_k) > experts) {
        throw std::invalid_argument(
            std::string(op_name) + ": top_k must be in [1, min(" + std::to_string(kRouterMaxTopK) + ", E)], got " +
            std::to_string(params.top_k) + " for E=" + std::to_string(experts));
    }
    if (!std::isfinite(params.route_scale) || params.route_scale <= 0.0f) {
        throw std::invalid_argument(std::string(op_name) + ": route_scale must be finite and > 0");
    }
    if (!std::isfinite(params.gate_temp) || params.gate_temp <= 0.0f) {
        throw std::invalid_argument(std::string(op_name) + ": gate_temp must be finite and > 0");
    }
    if (!std::isfinite(params.norm_eps) || params.norm_eps < 0.0f) {
        throw std::invalid_argument(std::string(op_name) + ": norm_eps must be finite and >= 0");
    }
}

void validate_optional_vl_pair(
    const RouterTensorMeta* bias_vl,
    const RouterTensorMeta* image_mask,
    std::size_t rows,
    std::size_t experts,
    const void* ref_device,
    const char* op_name) {
    if ((bias_vl != nullptr) != (image_mask != nullptr)) {
        throw std::invalid_argument(
            std::string(op_name) + ": bias_vl and image_mask must either both be provided or both be null");
    }
    if (bias_vl != nullptr) {
        validate_single_tensor_meta(*bias_vl, op_name, "bias_vl");
        validate_single_tensor_meta(*image_mask, op_name, "image_mask");
        require_dtype(*bias_vl, DataType::F32, op_name, "bias_vl");
        require_mask_dtype(*image_mask, op_name);
        require_same_device(*bias_vl, ref_device, op_name, "bias_vl");
        require_same_device(*image_mask, ref_device, op_name, "image_mask");
        require_shape(*bias_vl, Shape{experts}, op_name, "bias_vl");
        require_shape(*image_mask, Shape{rows}, op_name, "image_mask");
    }
}

void validate_optional_outputs(
    const RouterTensorMeta* picks,
    const RouterTensorMeta* weights,
    std::size_t rows,
    std::int32_t top_k,
    const void* ref_device,
    const char* op_name) {
    if ((picks != nullptr) != (weights != nullptr)) {
        throw std::invalid_argument(
            std::string(op_name) + ": picks and weights must either both be provided or both be null");
    }
    if (picks != nullptr) {
        validate_single_tensor_meta(*picks, op_name, "picks");
        validate_single_tensor_meta(*weights, op_name, "weights");
        require_dtype(*picks, DataType::I32, op_name, "picks");
        require_dtype(*weights, DataType::F32, op_name, "weights");
        require_same_device(*picks, ref_device, op_name, "picks");
        require_same_device(*weights, ref_device, op_name, "weights");
        const Shape expected_out{rows, static_cast<std::size_t>(top_k)};
        require_shape(*picks, expected_out, op_name, "picks");
        require_shape(*weights, expected_out, op_name, "weights");
        require_no_overlap(*picks, *weights, op_name, "picks", "weights");
    }
}

[[nodiscard]] std::uint32_t owners_per_lane(std::size_t experts) noexcept {
    if (experts <= 128u) {
        return 4u;
    }
    if (experts <= 256u) {
        return 8u;
    }
    if (experts <= 384u) {
        return 12u;
    }
    return 16u;
}

}  // namespace

RouterActDims validate_router_act_inputs(
    const RouterTensorMeta& x,
    const RouterTensorMeta& w_gate,
    const RouterTensorMeta& bias,
    const RouterValidationParams& params,
    const RouterTensorMeta* norm_weight,
    const RouterTensorMeta* bias_vl,
    const RouterTensorMeta* image_mask,
    const RouterTensorMeta* picks,
    const RouterTensorMeta* weights,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::router_act";
    validate_single_tensor_meta(x, kOp, "x");
    validate_single_tensor_meta(w_gate, kOp, "w_gate");
    validate_single_tensor_meta(bias, kOp, "bias");

    require_f32_or_bf16(x, kOp, "x");
    require_f32_or_bf16(w_gate, kOp, "w_gate");
    require_dtype(bias, DataType::F32, kOp, "bias");
    require_same_device(w_gate, x.device, kOp, "w_gate");
    require_same_device(bias, x.device, kOp, "bias");

    if (x.shape->rank() != 2u) {
        throw std::invalid_argument(std::string(kOp) + ": x must have rank 2 ([R, D]), got " + x.shape->to_string());
    }
    if (w_gate.shape->rank() != 2u) {
        throw std::invalid_argument(
            std::string(kOp) + ": w_gate must have rank 2 ([E, D]), got " + w_gate.shape->to_string());
    }
    const std::size_t rows = (*x.shape)[0];
    const std::size_t dim = (*x.shape)[1];
    const std::size_t experts = (*w_gate.shape)[0];
    if (dim == 0u) {
        throw std::invalid_argument(std::string(kOp) + ": x dim D must be >= 1");
    }
    if ((*w_gate.shape)[1] != dim) {
        throw std::invalid_argument(
            std::string(kOp) + ": w_gate dim mismatch " + w_gate.shape->to_string() +
            " (expected D=" + std::to_string(dim) + ")");
    }

    validate_common_params(params, experts, kOp);
    require_shape(bias, Shape{experts}, kOp, "bias");

    if (norm_weight != nullptr) {
        validate_single_tensor_meta(*norm_weight, kOp, "norm_weight");
        require_f32_or_bf16(*norm_weight, kOp, "norm_weight");
        require_same_device(*norm_weight, x.device, kOp, "norm_weight");
        require_shape(*norm_weight, Shape{dim}, kOp, "norm_weight");
    }

    validate_optional_vl_pair(bias_vl, image_mask, rows, experts, x.device, kOp);
    validate_optional_outputs(picks, weights, rows, params.top_k, x.device, kOp);

    if (picks != nullptr) {
        require_no_overlap(*picks, x, kOp, "picks", "x");
        require_no_overlap(*picks, w_gate, kOp, "picks", "w_gate");
        require_no_overlap(*picks, bias, kOp, "picks", "bias");
        require_no_overlap(*weights, x, kOp, "weights", "x");
        require_no_overlap(*weights, w_gate, kOp, "weights", "w_gate");
        require_no_overlap(*weights, bias, kOp, "weights", "bias");
        if (norm_weight != nullptr) {
            require_no_overlap(*picks, *norm_weight, kOp, "picks", "norm_weight");
            require_no_overlap(*weights, *norm_weight, kOp, "weights", "norm_weight");
        }
        if (bias_vl != nullptr) {
            require_no_overlap(*picks, *bias_vl, kOp, "picks", "bias_vl");
            require_no_overlap(*picks, *image_mask, kOp, "picks", "image_mask");
            require_no_overlap(*weights, *bias_vl, kOp, "weights", "bias_vl");
            require_no_overlap(*weights, *image_mask, kOp, "weights", "image_mask");
        }
    }

    require_stream_device(stream_device, x.device, kOp);
    return RouterActDims{.rows = rows, .experts = experts, .dim = dim, .top_k = params.top_k};
}

RouterSelectDims validate_router_select_inputs(
    const RouterTensorMeta& logits,
    const RouterTensorMeta& bias,
    const RouterValidationParams& params,
    const RouterTensorMeta* norm_weight,
    const RouterTensorMeta* bias_vl,
    const RouterTensorMeta* image_mask,
    const RouterTensorMeta* picks,
    const RouterTensorMeta* weights,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::router_select";
    if (norm_weight != nullptr) {
        throw std::invalid_argument(std::string(kOp) + ": norm_weight must be null for router_select");
    }

    validate_single_tensor_meta(logits, kOp, "logits");
    validate_single_tensor_meta(bias, kOp, "bias");
    require_dtype(logits, DataType::F32, kOp, "logits");
    require_dtype(bias, DataType::F32, kOp, "bias");
    require_same_device(bias, logits.device, kOp, "bias");

    if (logits.shape->rank() != 2u) {
        throw std::invalid_argument(
            std::string(kOp) + ": logits must have rank 2 ([R, E]), got " + logits.shape->to_string());
    }
    const std::size_t rows = (*logits.shape)[0];
    const std::size_t experts = (*logits.shape)[1];

    validate_common_params(params, experts, kOp);
    require_shape(bias, Shape{experts}, kOp, "bias");

    validate_optional_vl_pair(bias_vl, image_mask, rows, experts, logits.device, kOp);
    validate_optional_outputs(picks, weights, rows, params.top_k, logits.device, kOp);

    if (picks != nullptr) {
        require_no_overlap(*picks, logits, kOp, "picks", "logits");
        require_no_overlap(*picks, bias, kOp, "picks", "bias");
        require_no_overlap(*weights, logits, kOp, "weights", "logits");
        require_no_overlap(*weights, bias, kOp, "weights", "bias");
        if (bias_vl != nullptr) {
            require_no_overlap(*picks, *bias_vl, kOp, "picks", "bias_vl");
            require_no_overlap(*picks, *image_mask, kOp, "picks", "image_mask");
            require_no_overlap(*weights, *bias_vl, kOp, "weights", "bias_vl");
            require_no_overlap(*weights, *image_mask, kOp, "weights", "image_mask");
        }
    }

    require_stream_device(stream_device, logits.device, kOp);
    return RouterSelectDims{.rows = rows, .experts = experts, .top_k = params.top_k};
}

RouterActLaunchConfig compute_router_act_launch_config(std::size_t rows, std::size_t experts, std::size_t dim) {
    if (rows == 0u || experts == 0u || dim == 0u) {
        return RouterActLaunchConfig{0u, 0u, 0u, false};
    }
    const std::uint32_t grid_x =
        (rows > static_cast<std::size_t>(kRouterMaxGridDim)) ? kRouterMaxGridDim : static_cast<std::uint32_t>(rows);
    return RouterActLaunchConfig{
        .grid_x = grid_x,
        .block_x = kRouterActBlockSize,
        .own = owners_per_lane(experts),
        .use_nontemporal_w = (rows == 1u),
    };
}

RouterSelectLaunchConfig compute_router_select_launch_config(std::size_t rows, std::size_t experts) {
    if (rows == 0u || experts == 0u) {
        return RouterSelectLaunchConfig{0u, 0u, 0u};
    }
    const std::size_t blocks = (rows - 1u) / static_cast<std::size_t>(kRouterSelectRowsPerBlock) + 1u;
    const std::uint32_t grid_x =
        (blocks > static_cast<std::size_t>(kRouterMaxGridDim)) ? kRouterMaxGridDim : static_cast<std::uint32_t>(blocks);
    return RouterSelectLaunchConfig{
        .grid_x = grid_x,
        .block_x = kRouterSelectBlockSize,
        .own = owners_per_lane(experts),
    };
}

}  // namespace detail

namespace {

[[nodiscard]] detail::RouterTensorMeta extract_meta(const Tensor& tensor) noexcept {
    const auto& buf = tensor.buffer();
    const bool has_buf = static_cast<bool>(buf);
    return detail::RouterTensorMeta{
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

[[nodiscard]] detail::RouterValidationParams extract_params(const RouterActParams& params) noexcept {
    return detail::RouterValidationParams{
        .top_k = params.top_k,
        .route_scale = params.route_scale,
        .gate_temp = params.gate_temp,
        .norm_eps = params.norm_eps,
        .norm_topk_prob = params.norm_topk_prob,
    };
}

[[nodiscard]] const void* stream_device_ptr(const Stream* stream) noexcept {
    return (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
}

void dispatch_router_act(
    const Tensor& x,
    const Tensor& w_gate,
    const Tensor& bias,
    Tensor& picks,
    Tensor& weights,
    const detail::RouterActDims& dims,
    const RouterActParams& params,
    Stream* stream) {
    if (dims.rows == 0u) {
        return;
    }
    const detail::RouterActLaunchConfig config =
        detail::compute_router_act_launch_config(dims.rows, dims.experts, dims.dim);
    Stream& target_stream = (stream != nullptr) ? *stream : x.device().compute_stream();
    amiom::detail::ScopedDevice guard(x.device().ordinal());
    detail::launch_router_act_kernel(
        x.data(),
        x.dtype(),
        w_gate.data(),
        w_gate.dtype(),
        bias.data_as<const float>(),
        (params.norm_weight != nullptr) ? params.norm_weight->data() : nullptr,
        (params.norm_weight != nullptr) ? params.norm_weight->dtype() : DataType::F32,
        (params.bias_vl != nullptr) ? params.bias_vl->data_as<const float>() : nullptr,
        (params.image_mask != nullptr) ? params.image_mask->data() : nullptr,
        (params.image_mask != nullptr) ? params.image_mask->dtype() : DataType::U8,
        picks.data_as<std::int32_t>(),
        weights.data_as<float>(),
        dims.rows,
        dims.experts,
        dims.dim,
        dims.top_k,
        params.route_scale,
        params.gate_temp,
        params.norm_eps,
        params.norm_topk_prob,
        config,
        target_stream.raw());
}

void dispatch_router_select(
    const Tensor& logits,
    const Tensor& bias,
    Tensor& picks,
    Tensor& weights,
    const detail::RouterSelectDims& dims,
    const RouterActParams& params,
    Stream* stream) {
    if (dims.rows == 0u) {
        return;
    }
    const detail::RouterSelectLaunchConfig config =
        detail::compute_router_select_launch_config(dims.rows, dims.experts);
    Stream& target_stream = (stream != nullptr) ? *stream : logits.device().compute_stream();
    amiom::detail::ScopedDevice guard(logits.device().ordinal());
    detail::launch_router_select_kernel(
        logits.data_as<const float>(),
        bias.data_as<const float>(),
        (params.bias_vl != nullptr) ? params.bias_vl->data_as<const float>() : nullptr,
        (params.image_mask != nullptr) ? params.image_mask->data() : nullptr,
        (params.image_mask != nullptr) ? params.image_mask->dtype() : DataType::U8,
        picks.data_as<std::int32_t>(),
        weights.data_as<float>(),
        dims.rows,
        dims.experts,
        dims.top_k,
        params.route_scale,
        params.gate_temp,
        params.norm_topk_prob,
        config,
        target_stream.raw());
}

}  // namespace

RouterActResult router_act(
    const Tensor& x, const Tensor& w_gate, const Tensor& bias, const RouterActParams& params, Stream* stream) {
    const detail::RouterTensorMeta x_meta = extract_meta(x);
    const detail::RouterTensorMeta w_meta = extract_meta(w_gate);
    const detail::RouterTensorMeta b_meta = extract_meta(bias);
    const detail::RouterTensorMeta nw_meta =
        (params.norm_weight != nullptr) ? extract_meta(*params.norm_weight) : detail::RouterTensorMeta{};
    const detail::RouterTensorMeta bvl_meta =
        (params.bias_vl != nullptr) ? extract_meta(*params.bias_vl) : detail::RouterTensorMeta{};
    const detail::RouterTensorMeta mask_meta =
        (params.image_mask != nullptr) ? extract_meta(*params.image_mask) : detail::RouterTensorMeta{};

    const detail::RouterActDims dims = detail::validate_router_act_inputs(
        x_meta,
        w_meta,
        b_meta,
        extract_params(params),
        (params.norm_weight != nullptr) ? &nw_meta : nullptr,
        (params.bias_vl != nullptr) ? &bvl_meta : nullptr,
        (params.image_mask != nullptr) ? &mask_meta : nullptr,
        nullptr,
        nullptr,
        stream_device_ptr(stream));

    const Shape out_shape{dims.rows, static_cast<std::size_t>(dims.top_k)};
    RouterActResult result{
        .picks = create_device_tensor(out_shape, DataType::I32, x.device(), StorageLayout::RowMajor),
        .weights = create_device_tensor(out_shape, DataType::F32, x.device(), StorageLayout::RowMajor),
    };
    dispatch_router_act(x, w_gate, bias, result.picks, result.weights, dims, params, stream);
    return result;
}

void router_act(
    const Tensor& x,
    const Tensor& w_gate,
    const Tensor& bias,
    Tensor& picks,
    Tensor& weights,
    const RouterActParams& params,
    Stream* stream) {
    const detail::RouterTensorMeta x_meta = extract_meta(x);
    const detail::RouterTensorMeta w_meta = extract_meta(w_gate);
    const detail::RouterTensorMeta b_meta = extract_meta(bias);
    const detail::RouterTensorMeta nw_meta =
        (params.norm_weight != nullptr) ? extract_meta(*params.norm_weight) : detail::RouterTensorMeta{};
    const detail::RouterTensorMeta bvl_meta =
        (params.bias_vl != nullptr) ? extract_meta(*params.bias_vl) : detail::RouterTensorMeta{};
    const detail::RouterTensorMeta mask_meta =
        (params.image_mask != nullptr) ? extract_meta(*params.image_mask) : detail::RouterTensorMeta{};
    const detail::RouterTensorMeta picks_meta = extract_meta(picks);
    const detail::RouterTensorMeta weights_meta = extract_meta(weights);

    const detail::RouterActDims dims = detail::validate_router_act_inputs(
        x_meta,
        w_meta,
        b_meta,
        extract_params(params),
        (params.norm_weight != nullptr) ? &nw_meta : nullptr,
        (params.bias_vl != nullptr) ? &bvl_meta : nullptr,
        (params.image_mask != nullptr) ? &mask_meta : nullptr,
        &picks_meta,
        &weights_meta,
        stream_device_ptr(stream));
    dispatch_router_act(x, w_gate, bias, picks, weights, dims, params, stream);
}

RouterActResult router_select(const Tensor& logits, const Tensor& bias, const RouterActParams& params, Stream* stream) {
    const detail::RouterTensorMeta logits_meta = extract_meta(logits);
    const detail::RouterTensorMeta b_meta = extract_meta(bias);
    const detail::RouterTensorMeta nw_meta =
        (params.norm_weight != nullptr) ? extract_meta(*params.norm_weight) : detail::RouterTensorMeta{};
    const detail::RouterTensorMeta bvl_meta =
        (params.bias_vl != nullptr) ? extract_meta(*params.bias_vl) : detail::RouterTensorMeta{};
    const detail::RouterTensorMeta mask_meta =
        (params.image_mask != nullptr) ? extract_meta(*params.image_mask) : detail::RouterTensorMeta{};

    const detail::RouterSelectDims dims = detail::validate_router_select_inputs(
        logits_meta,
        b_meta,
        extract_params(params),
        (params.norm_weight != nullptr) ? &nw_meta : nullptr,
        (params.bias_vl != nullptr) ? &bvl_meta : nullptr,
        (params.image_mask != nullptr) ? &mask_meta : nullptr,
        nullptr,
        nullptr,
        stream_device_ptr(stream));

    const Shape out_shape{dims.rows, static_cast<std::size_t>(dims.top_k)};
    RouterActResult result{
        .picks = create_device_tensor(out_shape, DataType::I32, logits.device(), StorageLayout::RowMajor),
        .weights = create_device_tensor(out_shape, DataType::F32, logits.device(), StorageLayout::RowMajor),
    };
    dispatch_router_select(logits, bias, result.picks, result.weights, dims, params, stream);
    return result;
}

void router_select(
    const Tensor& logits,
    const Tensor& bias,
    Tensor& picks,
    Tensor& weights,
    const RouterActParams& params,
    Stream* stream) {
    const detail::RouterTensorMeta logits_meta = extract_meta(logits);
    const detail::RouterTensorMeta b_meta = extract_meta(bias);
    const detail::RouterTensorMeta nw_meta =
        (params.norm_weight != nullptr) ? extract_meta(*params.norm_weight) : detail::RouterTensorMeta{};
    const detail::RouterTensorMeta bvl_meta =
        (params.bias_vl != nullptr) ? extract_meta(*params.bias_vl) : detail::RouterTensorMeta{};
    const detail::RouterTensorMeta mask_meta =
        (params.image_mask != nullptr) ? extract_meta(*params.image_mask) : detail::RouterTensorMeta{};
    const detail::RouterTensorMeta picks_meta = extract_meta(picks);
    const detail::RouterTensorMeta weights_meta = extract_meta(weights);

    const detail::RouterSelectDims dims = detail::validate_router_select_inputs(
        logits_meta,
        b_meta,
        extract_params(params),
        (params.norm_weight != nullptr) ? &nw_meta : nullptr,
        (params.bias_vl != nullptr) ? &bvl_meta : nullptr,
        (params.image_mask != nullptr) ? &mask_meta : nullptr,
        &picks_meta,
        &weights_meta,
        stream_device_ptr(stream));
    dispatch_router_select(logits, bias, picks, weights, dims, params, stream);
}

}  // namespace amiom::ops
