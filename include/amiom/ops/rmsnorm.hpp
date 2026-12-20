// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "amiom/dtype.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

constexpr float kDefaultRmsNormEps = 1e-20f;

[[nodiscard]] Tensor rmsnorm(
    const Tensor& x, const Tensor& weight, float eps = kDefaultRmsNormEps, Stream* stream = nullptr);

[[nodiscard]] Tensor rmsnorm(
    const Tensor& x,
    const Tensor& weight,
    DataType out_dtype,
    float eps = kDefaultRmsNormEps,
    Stream* stream = nullptr);

void rmsnorm(
    const Tensor& x, const Tensor& weight, Tensor& out, float eps = kDefaultRmsNormEps, Stream* stream = nullptr);

}  // namespace amiom::ops
