// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

inline constexpr std::size_t kHcMult = 4u;
inline constexpr std::size_t kHcMixDim = 24u;
inline constexpr float kHcDefaultNormEps = 1e-20f;
inline constexpr float kHcDefaultSinkhornEps = 1e-6f;
inline constexpr int kHcDefaultSinkhornIters = 20;

struct HcSplitOutputs {
    Tensor pre;
    Tensor post;
    Tensor comb;
};

[[nodiscard]] Tensor hc_mixes(
    const Tensor& streams, const Tensor& fn, float norm_eps = kHcDefaultNormEps, Stream* stream = nullptr);

void hc_mixes(
    const Tensor& streams, const Tensor& fn, Tensor& out, float norm_eps = kHcDefaultNormEps, Stream* stream = nullptr);

[[nodiscard]] HcSplitOutputs hc_split_sinkhorn(
    const Tensor& mixes,
    const Tensor& hc_scale,
    const Tensor& hc_base,
    int sinkhorn_iters = kHcDefaultSinkhornIters,
    float eps = kHcDefaultSinkhornEps,
    Stream* stream = nullptr);

void hc_split_sinkhorn(
    const Tensor& mixes,
    const Tensor& hc_scale,
    const Tensor& hc_base,
    Tensor& pre_out,
    Tensor& post_out,
    Tensor& comb_out,
    int sinkhorn_iters = kHcDefaultSinkhornIters,
    float eps = kHcDefaultSinkhornEps,
    Stream* stream = nullptr);

[[nodiscard]] Tensor hc_pre(const Tensor& streams, const Tensor& pre, Stream* stream = nullptr);

void hc_pre(const Tensor& streams, const Tensor& pre, Tensor& out, Stream* stream = nullptr);

[[nodiscard]] Tensor hc_post(
    const Tensor& x, const Tensor& residual, const Tensor& post, const Tensor& comb, Stream* stream = nullptr);

void hc_post(
    const Tensor& x,
    const Tensor& residual,
    const Tensor& post,
    const Tensor& comb,
    Tensor& out,
    Stream* stream = nullptr);

}  // namespace amiom::ops
