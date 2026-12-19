// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

struct RouterActResult {
    Tensor picks;
    Tensor weights;
};

struct RouterActParams {
    std::int32_t top_k = 6;
    float route_scale = 1.5f;
    float gate_temp = 1.0f;
    float norm_eps = 1e-20f;
    bool norm_topk_prob = true;
    const Tensor* norm_weight = nullptr;  // optional [D] F32/BF16 (router_act only)
    const Tensor* bias_vl = nullptr;      // optional [E] F32 (paired with image_mask)
    const Tensor* image_mask = nullptr;   // optional [R] I32/U8/BOOL
};

// Fused: optional inline F32 RMSNorm + F32 gate GEMV + activation + biased top-k + weight norm
[[nodiscard]] RouterActResult router_act(
    const Tensor& x,
    const Tensor& w_gate,
    const Tensor& bias,
    const RouterActParams& params = {},
    Stream* stream = nullptr);

void router_act(
    const Tensor& x,
    const Tensor& w_gate,
    const Tensor& bias,
    Tensor& picks,
    Tensor& weights,
    const RouterActParams& params = {},
    Stream* stream = nullptr);

// Precomputed logits [R, E] F32 -> activation + biased top-k + weight norm
[[nodiscard]] RouterActResult router_select(
    const Tensor& logits, const Tensor& bias, const RouterActParams& params = {}, Stream* stream = nullptr);

void router_select(
    const Tensor& logits,
    const Tensor& bias,
    Tensor& picks,
    Tensor& weights,
    const RouterActParams& params = {},
    Stream* stream = nullptr);

}  // namespace amiom::ops
