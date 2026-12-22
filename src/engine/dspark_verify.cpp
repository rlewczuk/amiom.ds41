// SPDX-License-Identifier: Apache-2.0

#include "amiom/engine/dspark_verify.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "dense/sampling.hpp"

namespace amiom::engine {

namespace {

bool contains(std::span<const std::int32_t> values, std::int32_t value) {
    return std::find(values.begin(), values.end(), value) != values.end();
}

}  // namespace

std::int32_t sample_target_row(
    std::span<const float> logits,
    const dense::Sampling& sampling,
    std::int64_t position,
    std::span<const std::uint64_t> allowed) {
    return dense::sample_logits(logits, sampling, position, allowed, dense::Penalties{}, dense::kTargetSamplingDomain);
}

VerifyOutcome verify_sample_and_match(const VerifyInput& in) {
    if (in.vocab_size == 0) {
        throw std::invalid_argument("dspark_verify: vocab_size must be > 0");
    }
    if (in.draft_tokens.size() == std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("dspark_verify: too many draft tokens");
    }
    const std::size_t rows = in.draft_tokens.size() + 1;
    if (in.target_logits.size() % in.vocab_size != 0 || in.target_logits.size() / in.vocab_size != rows) {
        throw std::invalid_argument(
            "dspark_verify: target_logits has " + std::to_string(in.target_logits.size()) + " values for " +
            std::to_string(rows) + " rows of " + std::to_string(in.vocab_size));
    }
    if (!in.row_masks.empty() && in.row_masks.size() != rows) {
        throw std::invalid_argument(
            "dspark_verify: row_masks has " + std::to_string(in.row_masks.size()) + " entries for " +
            std::to_string(rows) + " rows");
    }
    const std::size_t mask_words = (in.vocab_size - 1) / 64 + 1;
    for (std::size_t i = 0; i < in.row_masks.size(); ++i) {
        const std::span<const std::uint64_t> mask = in.row_masks[i];
        if (!mask.empty() && mask.size() != mask_words) {
            throw std::invalid_argument(
                "dspark_verify: row mask " + std::to_string(i) + " has " + std::to_string(mask.size()) + " words for " +
                std::to_string(in.vocab_size) + " ids");
        }
    }

    VerifyOutcome out;
    if (in.remaining_max_tokens <= 0) {
        return out;
    }
    out.accepted_inputs = 1;
    out.accepted_drafts = 0;
    out.emitted_tokens.reserve(rows);
    const std::size_t k = in.draft_tokens.size();
    for (std::size_t i = 0; i < rows; ++i) {
        const std::span<const float> row_logits = in.target_logits.subspan(i * in.vocab_size, in.vocab_size);
        const std::span<const std::uint64_t> row_mask =
            in.row_masks.empty() ? std::span<const std::uint64_t>{} : in.row_masks[i];
        const std::int32_t tok =
            sample_target_row(row_logits, in.sampling, in.abs_emitted_pos + static_cast<std::int64_t>(i), row_mask);
        out.emitted_tokens.push_back(tok);
        if (contains(in.stop_tokens, tok)) {
            out.stop_hit = true;
            break;
        }
        if (static_cast<std::int32_t>(out.emitted_tokens.size()) == in.remaining_max_tokens) {
            break;
        }
        if (i < k && in.draft_tokens[i] == tok) {
            ++out.accepted_inputs;
            ++out.accepted_drafts;
            continue;
        }
        break;
    }
    return out;
}

}  // namespace amiom::engine
