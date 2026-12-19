// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

// Allocating overload: logits [..., V] (F32/BF16, rank >= 2, 1 <= V <= INT32_MAX) -> out [...] (I32).
[[nodiscard]] Tensor argmax(const Tensor& logits, Stream* stream = nullptr);

// Graph-safe preallocated overload: writes deterministic lowest-ID argmax into out [...] (I32).
void argmax(const Tensor& logits, Tensor& out, Stream* stream = nullptr);

}  // namespace amiom::ops
