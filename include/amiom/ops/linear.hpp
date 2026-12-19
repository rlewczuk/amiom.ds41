// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "amiom/dtype.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

enum class GroupedLayout : std::uint8_t { GroupFirst, RowFirst };

[[nodiscard]] std::size_t linear_workspace_bytes(std::size_t m, std::size_t n, std::size_t k, DataType dtype);

[[nodiscard]] Tensor linear(const Tensor& a, const Tensor& w, Stream* stream = nullptr, Tensor* workspace = nullptr);

void linear(const Tensor& a, const Tensor& w, Tensor& out, Stream* stream = nullptr, Tensor* workspace = nullptr);

[[nodiscard]] Tensor linear_fp8(
    const Tensor& a,
    const Tensor& a_scale,
    const Tensor& w,
    const Tensor& w_scale,
    DataType out_dtype = DataType::BF16,
    Stream* stream = nullptr);

void linear_fp8(
    const Tensor& a,
    const Tensor& a_scale,
    const Tensor& w,
    const Tensor& w_scale,
    Tensor& out,
    Stream* stream = nullptr);

[[nodiscard]] Tensor grouped_linear(
    const Tensor& a,
    const Tensor& w,
    GroupedLayout layout = GroupedLayout::GroupFirst,
    Stream* stream = nullptr,
    Tensor* workspace = nullptr);

void grouped_linear(
    const Tensor& a,
    const Tensor& w,
    Tensor& out,
    GroupedLayout layout = GroupedLayout::GroupFirst,
    Stream* stream = nullptr,
    Tensor* workspace = nullptr);

}  // namespace amiom::ops
