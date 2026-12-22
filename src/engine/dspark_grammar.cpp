// SPDX-License-Identifier: Apache-2.0

#include "amiom/engine/dspark_grammar.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace amiom::engine {

namespace {

bool contains(std::span<const std::int32_t> values, std::int32_t value) {
    return std::find(values.begin(), values.end(), value) != values.end();
}

}  // namespace

void build_grammar_row_mask(
    const grammar::Matcher& matcher, const grammar::Vocabulary& vocab, std::span<std::uint64_t> out_bits) {
    if (out_bits.size() != vocab.words()) {
        throw std::invalid_argument(
            "dspark_grammar: mask has " + std::to_string(out_bits.size()) + " words, expected " +
            std::to_string(vocab.words()));
    }
    matcher.mask(out_bits);
    const bool accepting = matcher.accepting();
    for (const std::int32_t id : vocab.end_ids()) {
        const std::size_t word = static_cast<std::size_t>(id) / 64;
        const std::uint64_t bit = std::uint64_t{1} << (id % 64);
        if (accepting) {
            out_bits[word] |= bit;
        } else {
            out_bits[word] &= ~bit;
        }
    }
}

DsparkGrammarTrimResult trim_drafts_nonblocking(
    const grammar::Matcher& committed_matcher,
    const grammar::Vocabulary& vocab,
    std::span<const std::int32_t> draft_tokens,
    std::span<const std::int32_t> stop_tokens) {
    grammar::Matcher spec = committed_matcher;
    DsparkGrammarTrimResult out;
    out.row_masks.reserve(1 + draft_tokens.size());
    out.row_masks.emplace_back(vocab.words(), 0);
    build_grammar_row_mask(spec, vocab, out.row_masks.back());
    for (const std::int32_t tok : draft_tokens) {
        if (tok < 0 || static_cast<std::size_t>(tok) >= vocab.size()) {
            throw std::out_of_range("dspark_grammar: draft token " + std::to_string(tok) + " outside the vocabulary");
        }
        if (contains(stop_tokens, tok) || contains(vocab.end_ids(), tok)) {
            out.trimmed_by_stop = true;
            break;
        }
        if (!spec.accept(tok)) {
            out.trimmed_by_reject = true;
            break;
        }
        ++out.kept_drafts;
        out.row_masks.emplace_back(vocab.words(), 0);
        build_grammar_row_mask(spec, vocab, out.row_masks.back());
    }
    return out;
}

void commit_verified_tokens(
    grammar::Matcher& committed_matcher,
    std::span<const std::int32_t> emitted_tokens,
    std::span<const std::int32_t> end_ids) {
    for (const std::int32_t tok : emitted_tokens) {
        if (contains(end_ids, tok)) {
            if (!committed_matcher.accepting()) {
                throw std::logic_error(
                    "dspark_grammar: end token " + std::to_string(tok) + " committed before the grammar accepts");
            }
            return;
        }
        if (!committed_matcher.accept(tok)) {
            throw std::logic_error(
                "dspark_grammar: token " + std::to_string(tok) + " committed but refused by the grammar");
        }
    }
}

}  // namespace amiom::engine
