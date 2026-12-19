// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>

namespace amiom::dense {

struct Sampling {  // temperature 0: greedy; top_k 0: off
    float temperature = 1.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 0;
};

struct TokenCount {  // a generated id and how often it was sampled, count >= 1
    int32_t id, count;
};

// Presence and frequency penalties: a row has one iff presence != 0 || frequency != 0. Each listed id's logit is
// lowered by frequency * count + presence before the mask's draw.
struct Penalties {
    float presence = 0, frequency = 0;        // each in [-2, 2]
    std::span<const TokenCount> counts = {};  // ascending by id, each id once; valid during sample
};

struct RowSample {  // one row of the last step to sample
    int row;        // 0 .. rows-1 of that step; after a prefill chunk (> 32 rows) only rows-1
    Sampling sampling;
    int64_t position;  // the sampled token's position: the draw's key with sampling.seed
    // Vocab bits (id i allowed iff bit i % 64 of word i / 64), empty = unconstrained; valid during sample.
    // A masked row reads its logits back and is sampled (or argmaxed) on the host.
    std::span<const uint64_t> allowed = {};
    // A penalized row reads its logits back and is sampled on the host, greedy or not.
    Penalties penalties = {};
};

}  // namespace amiom::dense
