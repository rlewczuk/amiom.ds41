// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

inline constexpr float kDefaultSwiGluLimit = 10.0f;

// Separate gate [..., I] and up [..., I] -> [..., I].
[[nodiscard]] Tensor silu_glu(
    const Tensor& gate,
    const Tensor& up,
    float limit = kDefaultSwiGluLimit,
    const Tensor* row_weights = nullptr,
    Stream* stream = nullptr);

void silu_glu(
    const Tensor& gate,
    const Tensor& up,
    Tensor& out,
    float limit = kDefaultSwiGluLimit,
    const Tensor* row_weights = nullptr,
    Stream* stream = nullptr);

// Concatenated gate_up [..., 2*I] (first I = gate, second I = up) -> [..., I].
[[nodiscard]] Tensor silu_glu_concat(
    const Tensor& gate_up,
    float limit = kDefaultSwiGluLimit,
    const Tensor* row_weights = nullptr,
    Stream* stream = nullptr);

void silu_glu_concat(
    const Tensor& gate_up,
    Tensor& out,
    float limit = kDefaultSwiGluLimit,
    const Tensor* row_weights = nullptr,
    Stream* stream = nullptr);

}  // namespace amiom::ops
