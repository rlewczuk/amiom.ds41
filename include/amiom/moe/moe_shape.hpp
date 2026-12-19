// SPDX-License-Identifier: Apache-2.0

// The Model's MoE shape: what the shared expert machinery and Host Forms take from the Model.

#pragma once

namespace amiom::moe {

struct MoeShape {
    int layers, experts, k;  // DeepSeek 40, 384, 6
    int dim, inter;          // 5,120, 2,304
    float swiglu_limit;      // 10 (DeepSeek's clamp; > 0)
};

}  // namespace amiom::moe
