// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

inline constexpr float kEngramAddDefaultEps = 1e-20f;
inline constexpr float kEngramAddDefaultGateEps = 1e-6f;

struct EngramAddParams {
    float eps = kEngramAddDefaultEps;
    float gate_eps = kEngramAddDefaultGateEps;
};

[[nodiscard]] Tensor engram_add(
    const Tensor& streams,
    const Tensor& kv,
    const Tensor& q_weight,
    const Tensor& k_weight,
    const Tensor* image_mask = nullptr,
    EngramAddParams params = {},
    Stream* stream = nullptr);

void engram_add(
    const Tensor& streams,
    const Tensor& kv,
    const Tensor& q_weight,
    const Tensor& k_weight,
    Tensor& out,
    const Tensor* image_mask = nullptr,
    EngramAddParams params = {},
    Stream* stream = nullptr);

}  // namespace amiom::ops
