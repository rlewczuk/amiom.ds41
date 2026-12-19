// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/matmul.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "ops/linear/linear_detail.hpp"
#include "ops/matmul/matmul_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace detail {

namespace {

[[nodiscard]] bool is_supported_matmul_dtype(DataType dt) noexcept {
    return dt == DataType::F32 || dt == DataType::BF16 || dt == DataType::F16;
}

[[nodiscard]] bool ranges_overlap(const MatmulTensorMeta& lhs, const MatmulTensorMeta& rhs) noexcept {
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

void validate_single_tensor_meta(const MatmulTensorMeta& meta, const char* name) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(std::string("amiom::ops::matmul: ") + name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string("amiom::ops::matmul: ") + name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
    if (meta.shape->rank() != 2u) {
        throw std::invalid_argument(
            std::string("amiom::ops::matmul: ") + name + " must be rank-2, got shape " + meta.shape->to_string());
    }
}

[[nodiscard]] std::uint32_t capped_grid_dim(std::size_t extent, std::uint32_t block_dim) noexcept {
    const std::size_t blocks = (extent - 1u) / static_cast<std::size_t>(block_dim) + 1u;
    return (blocks > static_cast<std::size_t>(kMaxMatmulGridDim)) ? kMaxMatmulGridDim
                                                                  : static_cast<std::uint32_t>(blocks);
}

}  // namespace

MatmulLaunchConfig compute_matmul_launch_config(
    std::size_t m, std::size_t n, std::uint32_t block_x, std::uint32_t block_y) {
    if (block_x == 0u || block_y == 0u) {
        throw std::invalid_argument("amiom::ops::matmul: block dimensions must be non-zero");
    }
    if (m == 0u || n == 0u) {
        return MatmulLaunchConfig{0u, 0u, 0u, 0u};
    }
    return MatmulLaunchConfig{
        .grid_x = capped_grid_dim(n, block_x),
        .grid_y = capped_grid_dim(m, block_y),
        .block_x = block_x,
        .block_y = block_y,
    };
}

void validate_matmul_inputs(
    const MatmulTensorMeta& a, const MatmulTensorMeta& b, const MatmulTensorMeta* out, const void* stream_device) {
    validate_single_tensor_meta(a, "a");
    validate_single_tensor_meta(b, "b");
    if (out != nullptr) {
        validate_single_tensor_meta(*out, "out");
    }

    if (!is_supported_matmul_dtype(a.dtype)) {
        throw std::invalid_argument(
            "amiom::ops::matmul: unsupported dtype " + std::string(dtype_name(a.dtype)) +
            " (expected F32, BF16, or F16)");
    }
    if (a.dtype != b.dtype) {
        throw std::invalid_argument(
            "amiom::ops::matmul: dtype mismatch between a (" + std::string(dtype_name(a.dtype)) + ") and b (" +
            std::string(dtype_name(b.dtype)) + ")");
    }
    if (a.device != b.device) {
        throw std::invalid_argument("amiom::ops::matmul: a and b must reside on the same device");
    }

    const std::size_t m = (*a.shape)[0];
    const std::size_t k_a = (*a.shape)[1];
    const std::size_t k_b = (*b.shape)[0];
    const std::size_t n = (*b.shape)[1];
    if (k_a != k_b) {
        throw std::invalid_argument(
            "amiom::ops::matmul: inner dimension mismatch between a " + a.shape->to_string() + " and b " +
            b.shape->to_string());
    }

    if (out != nullptr) {
        if (out->dtype != a.dtype) {
            throw std::invalid_argument(
                "amiom::ops::matmul: dtype mismatch between inputs (" + std::string(dtype_name(a.dtype)) +
                ") and out (" + std::string(dtype_name(out->dtype)) + ")");
        }
        if (out->device != a.device) {
            throw std::invalid_argument("amiom::ops::matmul: out must reside on the same device as inputs");
        }
        const Shape expected_out{m, n};
        if (*out->shape != expected_out) {
            throw std::invalid_argument(
                "amiom::ops::matmul: shape mismatch for out " + out->shape->to_string() + " (expected " +
                expected_out.to_string() + ")");
        }
        if (ranges_overlap(*out, a)) {
            throw std::invalid_argument("amiom::ops::matmul: out must not alias a");
        }
        if (ranges_overlap(*out, b)) {
            throw std::invalid_argument("amiom::ops::matmul: out must not alias b");
        }
    }

    if (stream_device != nullptr && stream_device != a.device) {
        throw std::invalid_argument("amiom::ops::matmul: stream must belong to the same device as inputs");
    }
}

}  // namespace detail

namespace {

[[nodiscard]] detail::MatmulTensorMeta extract_meta(const Tensor& tensor) noexcept {
    const auto& buf = tensor.buffer();
    const bool has_buf = static_cast<bool>(buf);
    return detail::MatmulTensorMeta{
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

}  // namespace

Tensor matmul(const Tensor& a, const Tensor& b, Stream* stream) {
    const detail::MatmulTensorMeta a_meta = extract_meta(a);
    const detail::MatmulTensorMeta b_meta = extract_meta(b);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    detail::validate_matmul_inputs(a_meta, b_meta, nullptr, stream_device);

    const std::size_t m = a.shape()[0];
    const std::size_t k = a.shape()[1];
    const std::size_t n = b.shape()[1];
    Tensor out = create_device_tensor(Shape{m, n}, a.dtype(), a.device(), a.layout());
    if (m == 0u || n == 0u) {
        return out;
    }

    Stream& target_stream = (stream != nullptr) ? *stream : a.device().compute_stream();
    amiom::detail::ScopedDevice guard(a.device().ordinal());
    detail::execute_dense_gemm(
        a.device(),
        a.data(),
        b.data(),
        out.data(),
        m,
        n,
        k,
        1u,
        k,
        0u,
        n,
        0u,
        n,
        0u,
        false,
        a.dtype(),
        nullptr,
        0u,
        target_stream.raw());
    return out;
}

void matmul(const Tensor& a, const Tensor& b, Tensor& out, Stream* stream) {
    const detail::MatmulTensorMeta a_meta = extract_meta(a);
    const detail::MatmulTensorMeta b_meta = extract_meta(b);
    const detail::MatmulTensorMeta out_meta = extract_meta(out);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    detail::validate_matmul_inputs(a_meta, b_meta, &out_meta, stream_device);

    const std::size_t m = a.shape()[0];
    const std::size_t k = a.shape()[1];
    const std::size_t n = b.shape()[1];
    if (m == 0u || n == 0u) {
        return;
    }

    Stream& target_stream = (stream != nullptr) ? *stream : a.device().compute_stream();
    amiom::detail::ScopedDevice guard(a.device().ordinal());
    detail::execute_dense_gemm(
        a.device(),
        a.data(),
        b.data(),
        out.data(),
        m,
        n,
        k,
        1u,
        k,
        0u,
        n,
        0u,
        n,
        0u,
        false,
        a.dtype(),
        nullptr,
        0u,
        target_stream.raw());
}

}  // namespace amiom::ops
