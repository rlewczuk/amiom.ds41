// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

[[nodiscard]] Tensor matmul(const Tensor& a, const Tensor& b, Stream* stream = nullptr);

void matmul(const Tensor& a, const Tensor& b, Tensor& out, Stream* stream = nullptr);

}  // namespace amiom::ops
