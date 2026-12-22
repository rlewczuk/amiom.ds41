// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "amiom/grammar/grammar.hpp"

// Non-blocking Output Constraint / GBNF grammar draft trimming and commit coordination (pure host).
namespace amiom::engine {

struct DsparkGrammarTrimResult {
    std::size_t kept_drafts = 0;
    bool trimmed_by_reject = false;
    bool trimmed_by_stop = false;
    std::vector<std::vector<std::uint64_t>> row_masks;

    // One span per row mask (1 + kept_drafts entries) for VerifyInput::row_masks. The result must outlive the spans.
    std::vector<std::span<const std::uint64_t>> row_mask_spans() const {
        std::vector<std::span<const std::uint64_t>> spans;
        spans.reserve(row_masks.size());
        for (const std::vector<std::uint64_t>& row : row_masks) {
            spans.emplace_back(row);
        }
        return spans;
    }
};

// Fills out_bits with the row mask for matcher on vocab: matcher.mask(out_bits), then every vocab.end_ids() bit is
// set iff matcher.accepting() (cleared otherwise). std::invalid_argument unless out_bits.size() == vocab.words().
void build_grammar_row_mask(
    const grammar::Matcher& matcher, const grammar::Vocabulary& vocab, std::span<std::uint64_t> out_bits);

// Advances a copy of committed_matcher over draft_tokens and returns the row masks for the kept drafts: row 0 is
// committed_matcher's state, row i + 1 is the state after the i-th kept draft. Never mutates committed_matcher and
// never trims on Matcher::accepting(). A draft token outside the vocabulary throws std::out_of_range. A draft token
// in stop_tokens or vocab.end_ids() sets trimmed_by_stop and ends the scan without a post-stop row; the first token
// that spec.accept() refuses sets trimmed_by_reject and ends the scan without a post-reject row.
DsparkGrammarTrimResult trim_drafts_nonblocking(
    const grammar::Matcher& committed_matcher,
    const grammar::Vocabulary& vocab,
    std::span<const std::int32_t> draft_tokens,
    std::span<const std::int32_t> stop_tokens = {});

// Advances committed_matcher over emitted_tokens. On an id in end_ids, requires accepting() (else std::logic_error)
// and returns without calling Matcher::accept(end_id), ignoring later ids. Every other id calls
// Matcher::accept(id) and throws std::logic_error if refused; out-of-vocabulary ids propagate std::out_of_range.
void commit_verified_tokens(
    grammar::Matcher& committed_matcher,
    std::span<const std::int32_t> emitted_tokens,
    std::span<const std::int32_t> end_ids);

}  // namespace amiom::engine
