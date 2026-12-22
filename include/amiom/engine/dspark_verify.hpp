// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "amiom/dense/sampling_types.hpp"

// Exact point-mass sample-and-match verifier (q = δ_draft) over the host target sampler.
namespace amiom::engine {

struct VerifyInput {
    std::int32_t anchor_token = 0;  // carried for interface symmetry; row 0 is the target draw after the anchor
    std::span<const std::int32_t> draft_tokens = {};  // k >= 0 (k == 0: DSpark-off single-row decode)
    std::span<const float> target_logits = {};        // (1 + k) * vocab_size
    std::size_t vocab_size = 0;
    dense::Sampling sampling = {};
    std::int64_t abs_emitted_pos = 0;  // absolute position of row 0
    // Empty: every row unconstrained. Otherwise 1 + k entries; an empty entry leaves that row unconstrained and a
    // non-empty entry has ⌈vocab_size / 64⌉ words.
    std::span<const std::span<const std::uint64_t>> row_masks = {};
    std::span<const std::int32_t> stop_tokens = {};
    std::int32_t remaining_max_tokens = 0;
};

struct VerifyOutcome {
    std::vector<std::int32_t> emitted_tokens;
    std::int32_t accepted_inputs = 0;  // 1 + accepted_drafts when remaining_max_tokens > 0
    std::int32_t accepted_drafts = 0;
    bool stop_hit = false;
};

// One target-distribution draw at `position` on `logits`, with `allowed` as in dense::sample_logits, in
// dense::kTargetSamplingDomain.
std::int32_t sample_target_row(
    std::span<const float> logits,
    const dense::Sampling& sampling,
    std::int64_t position,
    std::span<const std::uint64_t> allowed = {});

// Point-mass verification: rows 0..k are sampled in order at abs_emitted_pos + i in kTargetSamplingDomain; row i's
// draw is emitted and stops on a stop token, remaining_max_tokens, or the first row whose draw differs from
// draft_tokens[i]. Rejected suffix rows are never sampled and consume zero RNG positions.
// std::invalid_argument for vocab_size == 0, a target_logits size that is not (1 + k) * vocab_size, or a row_masks
// size/word-count mismatch (checked before the remaining_max_tokens <= 0 early return).
VerifyOutcome verify_sample_and_match(const VerifyInput& input);

}  // namespace amiom::engine
