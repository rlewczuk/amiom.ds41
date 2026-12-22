// SPDX-License-Identifier: Apache-2.0

// Pure-host non-blocking Output Constraint / GBNF grammar draft trimming and verification commit: mask word/end-bit
// rules, strict reject/stop trimming without mutating the committed matcher, and commit advancement/errors.

#include <doctest/doctest.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "amiom/chat/format.hpp"
#include "amiom/chat/output_constraint.hpp"
#include "amiom/dense/sampling_types.hpp"
#include "amiom/engine/dspark_grammar.hpp"
#include "amiom/engine/dspark_verify.hpp"
#include "amiom/grammar/grammar.hpp"
#include "grammar/vocab.hpp"

namespace {

namespace tg = amiom::test::grammar;
using amiom::chat::ConstraintTool;
using amiom::chat::ordered_json;
using amiom::chat::OutputConstraint;
using amiom::dense::Sampling;
using amiom::engine::build_grammar_row_mask;
using amiom::engine::commit_verified_tokens;
using amiom::engine::DsparkGrammarTrimResult;
using amiom::engine::trim_drafts_nonblocking;
using amiom::engine::verify_sample_and_match;
using amiom::engine::VerifyInput;
using amiom::engine::VerifyOutcome;
using amiom::grammar::Grammar;
using amiom::grammar::Matcher;
using amiom::grammar::Token;
using amiom::grammar::Vocabulary;

std::int32_t special_id_with(const std::vector<Token>& tokens, std::string_view needle) {
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i].special && tokens[i].bytes.find(needle) != std::string::npos) {
            return static_cast<std::int32_t>(i);
        }
    }
    throw std::invalid_argument("no such special token");
}

bool bit_set(std::span<const std::uint64_t> mask, std::int32_t id) {
    return ((mask[static_cast<std::size_t>(id) / 64] >> (id % 64)) & 1ULL) != 0;
}

Matcher compiled(const std::string& text, const Vocabulary& vocab) {
    return Matcher(amiom::grammar::compile(text, vocab));
}

std::vector<std::uint64_t> row_mask(const Matcher& matcher, const Vocabulary& vocab) {
    std::vector<std::uint64_t> bits(vocab.words(), 0);
    build_grammar_row_mask(matcher, vocab, bits);
    return bits;
}

std::string special_text_with(const std::vector<Token>& tokens, std::string_view needle) {
    return tokens[static_cast<std::size_t>(special_id_with(tokens, needle))].bytes;
}

bool contains_id(std::span<const std::int32_t> ids, std::int32_t id) {
    return std::find(ids.begin(), ids.end(), id) != ids.end();
}

std::uint64_t splitmix64(std::uint64_t x) {
    std::uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Low logits far below the planned-token bias, so min_p keeps only the biased candidate(s).
std::vector<float> base_logits(std::int64_t abs_pos, std::size_t vocab) {
    std::vector<float> row(vocab);
    for (std::size_t i = 0; i < vocab; ++i) {
        const std::uint64_t h = splitmix64(
            static_cast<std::uint64_t>(abs_pos) * 0x9E3779B97F4A7C15ULL ^
            (0xBF58476D1CE4E5B9ULL * static_cast<std::uint64_t>(i + 1)));
        row[i] = -1.0f - static_cast<float>(h % 2000) / 1000.0f;
    }
    return row;
}

struct PlannedSequence {
    std::vector<std::int32_t> tokens;          // output tokens followed by EOS
    std::vector<std::size_t> rival_positions;  // free-text tokens with a near-tied alternative
};

// Encodes accepted output text into tokens of `tokens`; pieces in free_text positions get rival logits in parity runs.
class SequenceBuilder {
public:
    SequenceBuilder(const std::vector<Token>& tokens, std::int32_t rival_id) : tokens_(tokens), rival_id_(rival_id) {}

    void append(const std::string& text, bool free_text = false) {
        const std::vector<tg::Piece> pieces = split_pieces(text);
        for (const tg::Piece& piece : pieces) {
            const std::vector<std::int32_t> ids = tg::encode(tokens_, std::vector<tg::Piece>{piece});
            for (const std::int32_t id : ids) {
                append_id(id, free_text);
            }
        }
    }

    PlannedSequence finish(std::int32_t eos) {
        plan_.tokens.push_back(eos);
        return std::move(plan_);
    }

private:
    std::vector<tg::Piece> split_pieces(const std::string& text) const {
        std::vector<tg::Piece> pieces;
        std::string run;
        std::size_t i = 0;
        while (i < text.size()) {
            const std::string* hit = nullptr;
            for (const Token& token : tokens_) {
                if (!token.special || token.bytes.size() > text.size() - i ||
                    text.compare(i, token.bytes.size(), token.bytes) != 0) {
                    continue;
                }
                if (hit == nullptr || token.bytes.size() > hit->size()) {
                    hit = &token.bytes;
                }
            }
            if (hit == nullptr) {
                run.push_back(text[i++]);
                continue;
            }
            if (!run.empty()) {
                pieces.push_back(tg::Piece{std::move(run), false});
                run.clear();
            }
            pieces.push_back(tg::Piece{*hit, true});
            i += hit->size();
        }
        if (!run.empty()) {
            pieces.push_back(tg::Piece{std::move(run), false});
        }
        return pieces;
    }

    void append_id(std::int32_t id, bool free_text) {
        const std::size_t index = plan_.tokens.size();
        plan_.tokens.push_back(id);
        const Token& token = tokens_[static_cast<std::size_t>(id)];
        if (free_text && !token.special && token.bytes.size() == 1 && id != rival_id_ &&
            std::isalpha(static_cast<unsigned char>(token.bytes[0])) != 0) {
            plan_.rival_positions.push_back(index);
        }
    }

    const std::vector<Token>& tokens_;
    std::int32_t rival_id_;
    PlannedSequence plan_;
};

bool is_rival_position(const PlannedSequence& plan, std::size_t index) {
    return std::find(plan.rival_positions.begin(), plan.rival_positions.end(), index) != plan.rival_positions.end();
}

std::vector<float> window_logits(
    const PlannedSequence& plan, std::int64_t window_start, int rows, std::int32_t rival_id, std::size_t vocab_size) {
    std::vector<float> all;
    all.reserve(static_cast<std::size_t>(rows) * vocab_size);
    for (int row_index = 0; row_index < rows; ++row_index) {
        const std::int64_t abs_pos = window_start + row_index;
        std::vector<float> row = base_logits(abs_pos, vocab_size);
        const std::size_t planned_index =
            std::min(static_cast<std::size_t>(std::max<std::int64_t>(abs_pos, 0)), plan.tokens.size() - 1);
        const std::int32_t planned = plan.tokens[planned_index];
        row[static_cast<std::size_t>(planned)] = 12.0f;
        if (abs_pos >= 0 && static_cast<std::size_t>(abs_pos) < plan.tokens.size() &&
            is_rival_position(plan, static_cast<std::size_t>(abs_pos)) && planned != rival_id) {
            row[static_cast<std::size_t>(rival_id)] = 11.9f;
        }
        all.insert(all.end(), row.begin(), row.end());
    }
    return all;
}

void validate_plan(const Grammar& grammar, const Vocabulary& vocab, const PlannedSequence& plan) {
    REQUIRE(plan.tokens.size() >= 2);
    REQUIRE(contains_id(vocab.end_ids(), plan.tokens.back()));
    Matcher matcher(grammar);
    for (std::size_t i = 0; i + 1 < plan.tokens.size(); ++i) {
        REQUIRE(matcher.accept(plan.tokens[i]));
    }
    CHECK(matcher.accepting());
}

Matcher state_at(const Grammar& grammar, const PlannedSequence& plan, std::size_t count) {
    Matcher matcher(grammar);
    for (std::size_t i = 0; i < count; ++i) {
        if (!matcher.accept(plan.tokens[i])) {
            throw std::logic_error("planned sequence rejected at token " + std::to_string(i));
        }
    }
    return matcher;
}

std::vector<std::int32_t> run_dspark_off(
    const Grammar& grammar,
    const Vocabulary& vocab,
    const PlannedSequence& plan,
    std::int32_t rival_id,
    const Sampling& sampling) {
    Matcher committed(grammar);
    Matcher replay(grammar);
    std::vector<std::int32_t> emitted;
    const int max_tokens = static_cast<int>(plan.tokens.size()) + 16;
    std::int64_t pos = 0;
    while (static_cast<int>(emitted.size()) < max_tokens) {
        const std::vector<float> logits = window_logits(plan, pos, 1, rival_id, vocab.size());
        std::vector<std::uint64_t> row(vocab.words(), 0);
        build_grammar_row_mask(committed, vocab, row);
        const std::vector<std::span<const std::uint64_t>> masks{std::span<const std::uint64_t>(row)};
        VerifyInput input;
        input.draft_tokens = {};
        input.target_logits = logits;
        input.vocab_size = vocab.size();
        input.sampling = sampling;
        input.abs_emitted_pos = pos;
        input.row_masks = masks;
        input.stop_tokens = vocab.end_ids();
        input.remaining_max_tokens = max_tokens;
        const VerifyOutcome outcome = verify_sample_and_match(input);
        REQUIRE(outcome.emitted_tokens.size() == 1);
        CHECK(outcome.accepted_inputs == 1);
        CHECK(outcome.accepted_drafts == 0);
        for (const std::int32_t tok : outcome.emitted_tokens) {
            emitted.push_back(tok);
            if (contains_id(vocab.end_ids(), tok)) {
                CHECK(replay.accepting());
            } else {
                REQUIRE(replay.accept(tok));
            }
        }
        commit_verified_tokens(committed, outcome.emitted_tokens, vocab.end_ids());
        CHECK(row_mask(committed, vocab) == row_mask(replay, vocab));
        ++pos;
        if (outcome.stop_hit) {
            break;
        }
    }
    return emitted;
}

struct OnStats {
    bool saw_reject = false;
    bool saw_stop = false;
    bool saw_multi = false;
};

struct ParityRun {
    std::vector<std::int32_t> tokens;
    OnStats stats;
};

ParityRun run_dspark_on(
    const Grammar& grammar,
    const Vocabulary& vocab,
    const PlannedSequence& plan,
    std::int32_t rival_id,
    const Sampling& sampling,
    bool perturb_drafts) {
    Matcher committed(grammar);
    Matcher replay(grammar);
    ParityRun run;
    const std::size_t last = plan.tokens.size() - 1;
    const int max_tokens = static_cast<int>(plan.tokens.size()) + 16;
    std::int64_t pos = 0;
    int window_index = 0;
    while (static_cast<int>(run.tokens.size()) < max_tokens) {
        // Draft block from the planned sequence; some windows perturb a draft to exercise reject/stop/partial paths.
        std::vector<std::int32_t> drafts(5);
        for (int d = 0; d < 5; ++d) {
            const std::size_t index = std::min(static_cast<std::size_t>(pos + d), last);
            drafts[static_cast<std::size_t>(d)] = plan.tokens[index];
        }
        if (perturb_drafts && pos + 5 <= static_cast<std::int64_t>(last)) {
            const int mode = window_index % 4;
            if (mode == 1) {
                Matcher probe = committed;
                if (probe.accept(drafts[0]) && probe.accept(drafts[1]) && probe.accept(drafts[2])) {
                    const std::vector<std::uint64_t> allowed = row_mask(probe, vocab);
                    for (std::int32_t id = 0; id < static_cast<std::int32_t>(vocab.size()); ++id) {
                        if (contains_id(vocab.end_ids(), id) || bit_set(allowed, id)) {
                            continue;
                        }
                        drafts[3] = id;
                        break;
                    }
                }
            } else if (mode == 2) {
                Matcher probe = committed;
                if (probe.accept(drafts[0]) && probe.accept(drafts[1])) {
                    drafts[2] = plan.tokens.back();
                }
            } else if (mode == 3) {
                Matcher probe = committed;
                if (probe.accept(drafts[0]) && probe.accept(drafts[1])) {
                    const std::vector<std::uint64_t> allowed = row_mask(probe, vocab);
                    for (std::int32_t id = 0; id < static_cast<std::int32_t>(vocab.size()); ++id) {
                        if (id == drafts[2] || contains_id(vocab.end_ids(), id) || !bit_set(allowed, id)) {
                            continue;
                        }
                        drafts[2] = id;
                        break;
                    }
                }
            }
        }

        const DsparkGrammarTrimResult trim =
            trim_drafts_nonblocking(committed, vocab, std::span<const std::int32_t>(drafts));
        CHECK(trim.kept_drafts <= drafts.size());
        CHECK(trim.row_masks.size() == 1 + trim.kept_drafts);
        CHECK(static_cast<int>(trim.trimmed_by_reject) + static_cast<int>(trim.trimmed_by_stop) <= 1);
        run.stats.saw_reject = run.stats.saw_reject || trim.trimmed_by_reject;
        run.stats.saw_stop = run.stats.saw_stop || trim.trimmed_by_stop;

        const std::vector<std::uint64_t> committed_before = row_mask(committed, vocab);
        CHECK(trim.row_masks[0] == committed_before);
        {
            Matcher state = committed;
            for (std::size_t r = 0; r < trim.row_masks.size(); ++r) {
                CHECK(trim.row_masks[r] == row_mask(state, vocab));
                if (r < trim.kept_drafts) {
                    REQUIRE(drafts[r] >= 0);
                    REQUIRE(state.accept(drafts[r]));
                }
            }
        }
        const std::vector<std::span<const std::uint64_t>> spans = trim.row_mask_spans();
        REQUIRE(spans.size() == trim.row_masks.size());
        for (std::size_t r = 0; r < spans.size(); ++r) {
            CHECK(std::equal(spans[r].begin(), spans[r].end(), trim.row_masks[r].begin(), trim.row_masks[r].end()));
        }
        CHECK(row_mask(committed, vocab) == committed_before);

        const std::vector<std::int32_t> kept(
            drafts.begin(), drafts.begin() + static_cast<std::ptrdiff_t>(trim.kept_drafts));
        const int kept_rows = static_cast<int>(trim.kept_drafts) + 1;
        const std::vector<float> logits = window_logits(plan, pos, kept_rows, rival_id, vocab.size());
        VerifyInput input;
        input.draft_tokens = kept;
        input.target_logits = logits;
        input.vocab_size = vocab.size();
        input.sampling = sampling;
        input.abs_emitted_pos = pos;
        input.row_masks = spans;
        input.stop_tokens = vocab.end_ids();
        input.remaining_max_tokens = max_tokens;
        const VerifyOutcome outcome = verify_sample_and_match(input);
        REQUIRE_FALSE(outcome.emitted_tokens.empty());
        CHECK(outcome.accepted_inputs == static_cast<std::int32_t>(outcome.emitted_tokens.size()));
        CHECK(outcome.accepted_drafts == outcome.accepted_inputs - 1);
        run.stats.saw_multi = run.stats.saw_multi || outcome.accepted_drafts >= 1;

        for (const std::int32_t tok : outcome.emitted_tokens) {
            run.tokens.push_back(tok);
            if (contains_id(vocab.end_ids(), tok)) {
                CHECK(replay.accepting());
            } else {
                REQUIRE(replay.accept(tok));
            }
        }
        commit_verified_tokens(committed, outcome.emitted_tokens, vocab.end_ids());
        CHECK(row_mask(committed, vocab) == row_mask(replay, vocab));
        pos += static_cast<std::int64_t>(outcome.emitted_tokens.size());
        ++window_index;
        if (outcome.stop_hit) {
            break;
        }
    }
    return run;
}

struct OracleCase {
    std::string name;
    OutputConstraint constraint;
    std::string output;
    bool accept = false;
};

OutputConstraint constraint_of(const ordered_json& j) {
    OutputConstraint constraint;
    constraint.reasoning = j.at("reasoning").get<bool>();
    if (!j.at("json").is_null()) {
        constraint.json = j["json"];
    }
    const std::string calls = j.at("calls").get<std::string>();
    constraint.calls = calls == "required"   ? OutputConstraint::Calls::required
                       : calls == "optional" ? OutputConstraint::Calls::optional
                                             : OutputConstraint::Calls::none;
    for (const auto& tool : j.at("tools")) {
        constraint.tools.push_back(ConstraintTool{tool.at("name").get<std::string>(), tool.at("parameters")});
    }
    if (!j.at("first_tool").is_null()) {
        constraint.first_tool = j.at("first_tool").get<std::string>();
    }
    constraint.single_invoke = j.at("single_invoke").get<bool>();
    return constraint;
}

std::vector<OracleCase> load_grammar_cases() {
    std::ifstream in(std::string(AMIOM_SOURCE_DIR) + "/test/data/chat/deepseek/grammar_cases.jsonl");
    if (!in) {
        throw std::runtime_error("cannot open grammar_cases.jsonl");
    }
    std::vector<OracleCase> cases;
    for (std::string line; std::getline(in, line);) {
        if (line.empty()) {
            continue;
        }
        const ordered_json j = ordered_json::parse(line);
        cases.push_back(
            OracleCase{
                j.at("name").get<std::string>(),
                constraint_of(j.at("constraint")),
                j.at("output").get<std::string>(),
                j.at("accept").get<bool>(),
            });
    }
    return cases;
}

std::size_t token_index_at_byte(
    const std::vector<Token>& tokens, const PlannedSequence& plan, std::size_t byte_offset) {
    std::size_t offset = 0;
    for (std::size_t i = 0; i + 1 < plan.tokens.size(); ++i) {
        const std::string& bytes = tokens[static_cast<std::size_t>(plan.tokens[i])].bytes;
        if (byte_offset < offset + bytes.size()) {
            return i;
        }
        offset += bytes.size();
    }
    throw std::out_of_range("byte offset outside planned output");
}

DsparkGrammarTrimResult trim_at(
    const Grammar& grammar,
    const Vocabulary& vocab,
    const PlannedSequence& plan,
    std::size_t start,
    std::span<const std::int32_t> stop_tokens = {}) {
    const Matcher committed = state_at(grammar, plan, start);
    const std::size_t end = std::min(plan.tokens.size(), start + 5);
    const std::vector<std::int32_t> drafts(
        plan.tokens.begin() + static_cast<std::ptrdiff_t>(start),
        plan.tokens.begin() + static_cast<std::ptrdiff_t>(end));
    return trim_drafts_nonblocking(committed, vocab, std::span<const std::int32_t>(drafts), stop_tokens);
}

const std::vector<Sampling>& parity_settings() {
    static const std::vector<Sampling> settings{
        Sampling{.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 1, .min_p = 0.0f},
        Sampling{.temperature = 0.85f, .top_p = 0.92f, .top_k = 12, .seed = 5, .min_p = 0.05f},
    };
    return settings;
}

}  // namespace

TEST_CASE("host_dspark_grammar: build_grammar_row_mask validates words and sets end bits iff accepting") {
    std::vector<Token> tokens = tg::hand_tokens();
    const std::int32_t eos = tg::hand_eos;
    const std::int32_t think = special_id_with(tokens, "think");
    const Vocabulary vocab(std::move(tokens), {eos, think});
    Matcher matcher = compiled("root ::= \"abc\"", vocab);
    const std::size_t words = vocab.words();

    std::vector<std::uint64_t> short_bits(words - 1, 0);
    CHECK_THROWS_AS(
        build_grammar_row_mask(matcher, vocab, std::span<std::uint64_t>(short_bits)), std::invalid_argument);
    CHECK_THROWS_AS(build_grammar_row_mask(matcher, vocab, std::span<std::uint64_t>{}), std::invalid_argument);
    std::vector<std::uint64_t> long_bits(words + 1, 0);
    CHECK_THROWS_AS(build_grammar_row_mask(matcher, vocab, std::span<std::uint64_t>(long_bits)), std::invalid_argument);

    std::vector<std::uint64_t> bits(words, ~std::uint64_t{0});
    build_grammar_row_mask(matcher, vocab, bits);
    CHECK_FALSE(bit_set(bits, eos));
    CHECK_FALSE(bit_set(bits, think));

    std::vector<std::uint64_t> direct(words, 0);
    matcher.mask(direct);
    for (std::int32_t id = 0; id < static_cast<std::int32_t>(vocab.size()); ++id) {
        if (id == eos || id == think) {
            continue;
        }
        CHECK(bit_set(bits, id) == bit_set(direct, id));
    }

    REQUIRE(matcher.accept(static_cast<std::int32_t>('a')));
    REQUIRE(matcher.accept(static_cast<std::int32_t>('b')));
    REQUIRE(matcher.accept(static_cast<std::int32_t>('c')));
    REQUIRE(matcher.accepting());
    build_grammar_row_mask(matcher, vocab, bits);
    CHECK(bit_set(bits, eos));
    CHECK(bit_set(bits, think));

    // Matcher::mask itself never sets end ids; the row mask adds them only when accepting.
    matcher.mask(direct);
    CHECK_FALSE(bit_set(direct, eos));
    CHECK_FALSE(bit_set(direct, think));
}

TEST_CASE("host_dspark_grammar: trim drafts trims on reject and stop without mutating committed matcher") {
    std::vector<Token> tokens = tg::hand_tokens();
    const Vocabulary vocab(std::move(tokens), {tg::hand_eos});
    const std::int32_t a = 'a', b = 'b', c = 'c', d = 'd';
    Matcher committed = compiled("root ::= \"abc\"", vocab);
    REQUIRE(committed.accept(a));
    const auto committed_before = row_mask(committed, vocab);

    // Empty drafts: one row, no trim.
    const DsparkGrammarTrimResult empty = trim_drafts_nonblocking(committed, vocab, std::span<const std::int32_t>{});
    CHECK(empty.kept_drafts == 0);
    CHECK_FALSE(empty.trimmed_by_reject);
    CHECK_FALSE(empty.trimmed_by_stop);
    REQUIRE(empty.row_masks.size() == 1);
    CHECK(empty.row_masks[0] == committed_before);
    CHECK(empty.row_mask_spans().size() == 1);

    // First rejected draft: strict trim at d, rows for the kept prefix + rejecting row only.
    const std::vector<std::int32_t> reject_drafts{b, c, d};
    const DsparkGrammarTrimResult rejected =
        trim_drafts_nonblocking(committed, vocab, std::span<const std::int32_t>(reject_drafts));
    CHECK(rejected.kept_drafts == 2);
    CHECK(rejected.trimmed_by_reject);
    CHECK_FALSE(rejected.trimmed_by_stop);
    REQUIRE(rejected.row_masks.size() == 3);
    CHECK(rejected.row_mask_spans().size() == 3);
    CHECK(rejected.row_masks[0] == committed_before);
    CHECK(bit_set(rejected.row_masks[0], b));
    CHECK(bit_set(rejected.row_masks[1], c));
    CHECK_FALSE(bit_set(rejected.row_masks[1], d));
    CHECK_FALSE(bit_set(rejected.row_masks[1], tg::hand_eos));
    CHECK(bit_set(rejected.row_masks[2], tg::hand_eos));
    // Later draft tokens after the first reject are not visited.
    const std::vector<std::int32_t> reject_then_oob{b, d, -5};
    const DsparkGrammarTrimResult early =
        trim_drafts_nonblocking(committed, vocab, std::span<const std::int32_t>(reject_then_oob));
    CHECK(early.kept_drafts == 1);
    CHECK(early.trimmed_by_reject);
    CHECK_FALSE(early.trimmed_by_stop);

    // Range validation precedes stop/reject trimming.
    const std::vector<std::int32_t> negative{-1};
    CHECK_THROWS_AS(
        trim_drafts_nonblocking(committed, vocab, std::span<const std::int32_t>(negative)), std::out_of_range);
    const std::vector<std::int32_t> too_large{static_cast<std::int32_t>(vocab.size())};
    CHECK_THROWS_AS(
        trim_drafts_nonblocking(committed, vocab, std::span<const std::int32_t>(too_large)), std::out_of_range);

    // Non-end stop token: no post-stop row, and the preceding row still permits the stop token.
    const std::vector<std::int32_t> stop_tokens{c};
    const std::vector<std::int32_t> stop_drafts{b, c, c};
    const DsparkGrammarTrimResult stopped = trim_drafts_nonblocking(
        committed, vocab, std::span<const std::int32_t>(stop_drafts), std::span<const std::int32_t>(stop_tokens));
    CHECK(stopped.kept_drafts == 1);
    CHECK(stopped.trimmed_by_stop);
    CHECK_FALSE(stopped.trimmed_by_reject);
    REQUIRE(stopped.row_masks.size() == 2);
    CHECK(bit_set(stopped.row_masks[1], c));

    // A stop token that the grammar would reject still trims by stop, not reject.
    const std::vector<std::int32_t> stop_d{d};
    const std::vector<std::int32_t> stop_drafts_d{b, d};
    const DsparkGrammarTrimResult stopped_over_reject = trim_drafts_nonblocking(
        committed, vocab, std::span<const std::int32_t>(stop_drafts_d), std::span<const std::int32_t>(stop_d));
    CHECK(stopped_over_reject.kept_drafts == 1);
    CHECK(stopped_over_reject.trimmed_by_stop);
    CHECK_FALSE(stopped_over_reject.trimmed_by_reject);
    CHECK(stopped_over_reject.row_masks.size() == 2);

    // End ids stop even before accepting, with no post-stop row.
    Matcher fresh = compiled("root ::= \"abc\"", vocab);
    const std::vector<std::int32_t> end_only{tg::hand_eos};
    const DsparkGrammarTrimResult end_at_start =
        trim_drafts_nonblocking(fresh, vocab, std::span<const std::int32_t>(end_only));
    CHECK(end_at_start.kept_drafts == 0);
    CHECK(end_at_start.trimmed_by_stop);
    CHECK_FALSE(end_at_start.trimmed_by_reject);
    CHECK(end_at_start.row_masks.size() == 1);

    const std::vector<std::int32_t> end_after_prefix{a, b, c, tg::hand_eos};
    const DsparkGrammarTrimResult end_stopped =
        trim_drafts_nonblocking(fresh, vocab, std::span<const std::int32_t>(end_after_prefix));
    CHECK(end_stopped.kept_drafts == 3);
    CHECK(end_stopped.trimmed_by_stop);
    CHECK_FALSE(end_stopped.trimmed_by_reject);
    REQUIRE(end_stopped.row_masks.size() == 4);
    CHECK_FALSE(bit_set(end_stopped.row_masks[2], tg::hand_eos));
    CHECK(bit_set(end_stopped.row_masks[3], tg::hand_eos));

    // Committed matcher is untouched by every trim call.
    CHECK(row_mask(committed, vocab) == committed_before);
    CHECK_FALSE(committed.accepting());
}

TEST_CASE("host_dspark_grammar: commit_verified_tokens advances non-end tokens and stops at end ids") {
    std::vector<Token> tokens = tg::hand_tokens();
    const Vocabulary vocab(std::move(tokens), {tg::hand_eos});
    const std::int32_t a = 'a', b = 'b', c = 'c', x = 'x';

    Matcher matcher = compiled("root ::= \"abc\"", vocab);
    // Non-end tokens advance, including a token that could be a stop token.
    const std::vector<std::int32_t> first{a, b};
    commit_verified_tokens(matcher, std::span<const std::int32_t>(first), vocab.end_ids());
    CHECK_FALSE(matcher.accepting());
    // End id stops cleanly without accept(end_id), and later ids are ignored even out of range.
    const std::vector<std::int32_t> tail{c, tg::hand_eos, -12345, 999999};
    CHECK_NOTHROW(commit_verified_tokens(matcher, std::span<const std::int32_t>(tail), vocab.end_ids()));
    CHECK(matcher.accepting());

    Matcher premature = compiled("root ::= \"abc\"", vocab);
    const std::vector<std::int32_t> only_end{tg::hand_eos};
    CHECK_THROWS_AS(
        commit_verified_tokens(premature, std::span<const std::int32_t>(only_end), vocab.end_ids()), std::logic_error);

    Matcher refused = compiled("root ::= \"abc\"", vocab);
    const std::vector<std::int32_t> bad{a, x};
    CHECK_THROWS_AS(
        commit_verified_tokens(refused, std::span<const std::int32_t>(bad), vocab.end_ids()), std::logic_error);

    Matcher out_of_range = compiled("root ::= \"abc\"", vocab);
    const std::vector<std::int32_t> negative{-1};
    CHECK_THROWS_AS(
        commit_verified_tokens(out_of_range, std::span<const std::int32_t>(negative), vocab.end_ids()),
        std::out_of_range);
    const std::vector<std::int32_t> too_large{static_cast<std::int32_t>(vocab.size())};
    CHECK_THROWS_AS(
        commit_verified_tokens(out_of_range, std::span<const std::int32_t>(too_large), vocab.end_ids()),
        std::out_of_range);
}

TEST_CASE("host_dspark_grammar: real DSML boundaries keep multi-token drafts and trim strictly") {
    std::vector<Token> tokens = tg::hand_tokens();
    const Vocabulary vocab(tokens, {tg::hand_eos});
    const auto cases = load_grammar_cases();
    const OracleCase* dsml_case = nullptr;
    for (const OracleCase& c : cases) {
        if (c.name == "chat_content_and_block") {
            dsml_case = &c;
            break;
        }
    }
    REQUIRE(dsml_case != nullptr);
    const Grammar grammar = amiom::grammar::compile(amiom::chat::output_grammar(dsml_case->constraint), vocab);
    const std::int32_t rival_id = tg::id_of(tokens, "z", false);
    SequenceBuilder builder(tokens, rival_id);
    builder.append(dsml_case->output);
    const PlannedSequence plan = builder.finish(tg::hand_eos);
    validate_plan(grammar, vocab, plan);

    const std::size_t last = plan.tokens.size() - 1;
    Matcher committed(grammar);
    int accepting_multi = 0;
    int nonaccepting_multi = 0;
    for (std::size_t p = 0; p < last; ++p) {
        const std::vector<std::uint64_t> before = row_mask(committed, vocab);
        const std::size_t window_end = std::min(plan.tokens.size(), p + 5);
        const std::vector<std::int32_t> window(
            plan.tokens.begin() + static_cast<std::ptrdiff_t>(p),
            plan.tokens.begin() + static_cast<std::ptrdiff_t>(window_end));
        const DsparkGrammarTrimResult trim =
            trim_drafts_nonblocking(committed, vocab, std::span<const std::int32_t>(window));
        CHECK(trim.kept_drafts == std::min<std::size_t>(5, last - p));
        CHECK(trim.trimmed_by_stop == (p + 5 > last));
        CHECK_FALSE(trim.trimmed_by_reject);
        CHECK(trim.row_masks.size() == 1 + trim.kept_drafts);
        Matcher state = committed;
        for (std::size_t r = 0; r < trim.row_masks.size(); ++r) {
            CHECK(trim.row_masks[r] == row_mask(state, vocab));
            if (r < trim.kept_drafts) {
                REQUIRE(state.accept(window[r]));
            }
        }
        CHECK(row_mask(committed, vocab) == before);
        if (committed.accepting() && trim.kept_drafts > 1) {
            ++accepting_multi;
        }
        if (!committed.accepting() && trim.kept_drafts > 1) {
            ++nonaccepting_multi;
        }
        REQUIRE(committed.accept(plan.tokens[p]));
    }
    CHECK(committed.accepting());
    CHECK(accepting_multi >= 1);
    CHECK(nonaccepting_multi >= 1);

    // Multi-token drafts cross each DSML boundary: calls open, invoke name, typed argument and calls close.
    const std::string D = special_text_with(tokens, "DSML");
    struct Marker {
        std::string label;
        std::string text;
    };
    const std::vector<Marker> markers{
        {"open", "<" + D + " calls>"},
        {"invoke-name", D + " invoke name=\"get_weather\">"},
        {"typed-argument", D + " parameter name=\"city\" string=\"true\">Paris</" + D + " parameter>"},
        {"close", "</" + D + " calls>"},
    };
    for (const Marker& marker : markers) {
        CAPTURE(marker.label);
        const std::size_t byte_offset = dsml_case->output.find(marker.text);
        REQUIRE(byte_offset != std::string::npos);
        const std::size_t index = token_index_at_byte(tokens, plan, byte_offset);
        const std::size_t start = index > 0 ? index - 1 : index;
        const DsparkGrammarTrimResult trim = trim_at(grammar, vocab, plan, start);
        const std::size_t expected = std::min<std::size_t>(5, last - start);
        CHECK(trim.kept_drafts == expected);
        CHECK(trim.kept_drafts > 1);
        CHECK(trim.row_masks.size() == 1 + trim.kept_drafts);
    }

    // Strict first-reject trimming at a structural state, with later draft tokens unvisited.
    std::size_t p_reject = 0;
    bool found_structural = false;
    Matcher cursor(grammar);
    for (std::size_t p = 0; p + 5 <= last; ++p) {
        if (!cursor.accepting()) {
            p_reject = p;
            found_structural = true;
            break;
        }
        REQUIRE(cursor.accept(plan.tokens[p]));
    }
    REQUIRE(found_structural);
    const Matcher base_state = state_at(grammar, plan, p_reject);
    const std::vector<std::uint64_t> base_mask = row_mask(base_state, vocab);
    Matcher probe = base_state;
    REQUIRE(probe.accept(plan.tokens[p_reject]));
    REQUIRE(probe.accept(plan.tokens[p_reject + 1]));
    REQUIRE(probe.accept(plan.tokens[p_reject + 2]));
    const std::vector<std::uint64_t> allowed = row_mask(probe, vocab);
    std::int32_t rejected = -1;
    for (std::int32_t id = 0; id < static_cast<std::int32_t>(vocab.size()); ++id) {
        if (!contains_id(vocab.end_ids(), id) && !bit_set(allowed, id)) {
            rejected = id;
            break;
        }
    }
    REQUIRE(rejected >= 0);
    std::vector<std::int32_t> reject_drafts(
        plan.tokens.begin() + static_cast<std::ptrdiff_t>(p_reject),
        plan.tokens.begin() + static_cast<std::ptrdiff_t>(p_reject + 5));
    reject_drafts[3] = rejected;
    reject_drafts[4] = -999;
    const DsparkGrammarTrimResult rej =
        trim_drafts_nonblocking(base_state, vocab, std::span<const std::int32_t>(reject_drafts));
    CHECK(rej.kept_drafts == 3);
    CHECK(rej.trimmed_by_reject);
    CHECK_FALSE(rej.trimmed_by_stop);
    CHECK(rej.row_masks.size() == 4);
    {
        Matcher state = base_state;
        for (std::size_t r = 0; r < rej.row_masks.size(); ++r) {
            CHECK(rej.row_masks[r] == row_mask(state, vocab));
            if (r < rej.kept_drafts) {
                REQUIRE(state.accept(reject_drafts[r]));
            }
        }
    }
    CHECK(row_mask(base_state, vocab) == base_mask);

    // End id stops trimming even when not accepting, with no post-stop row and later tokens unvisited.
    const std::vector<std::int32_t> eos_draft{
        plan.tokens[p_reject], plan.tokens[p_reject + 1], plan.tokens.back(), -999};
    const DsparkGrammarTrimResult eos_stop =
        trim_drafts_nonblocking(base_state, vocab, std::span<const std::int32_t>(eos_draft));
    CHECK(eos_stop.kept_drafts == 2);
    CHECK(eos_stop.trimmed_by_stop);
    CHECK_FALSE(eos_stop.trimmed_by_reject);
    CHECK(eos_stop.row_masks.size() == 3);

    // Non-end stop token in accepting free text stops without a post-stop row; the preceding row permits it.
    const Matcher initial(grammar);
    CHECK(initial.accepting());
    const std::vector<std::uint64_t> initial_mask = row_mask(initial, vocab);
    const std::vector<std::int32_t> stop_window{plan.tokens[0], plan.tokens[1], plan.tokens[2]};
    REQUIRE_FALSE(contains_id(vocab.end_ids(), stop_window[2]));
    const std::vector<std::int32_t> stop_tokens{stop_window[2]};
    const DsparkGrammarTrimResult non_end_stop = trim_drafts_nonblocking(
        initial, vocab, std::span<const std::int32_t>(stop_window), std::span<const std::int32_t>(stop_tokens));
    CHECK(non_end_stop.kept_drafts == 2);
    CHECK(non_end_stop.trimmed_by_stop);
    CHECK_FALSE(non_end_stop.trimmed_by_reject);
    CHECK(non_end_stop.row_masks.size() == 3);
    CHECK(bit_set(non_end_stop.row_masks[2], stop_window[2]));
    CHECK(row_mask(initial, vocab) == initial_mask);
}

TEST_CASE("host_dspark_grammar: jsonl DSML and JSON-schema grammars match DSpark-off") {
    std::vector<Token> tokens = tg::hand_tokens();
    const Vocabulary vocab(tokens, {tg::hand_eos});
    const std::int32_t rival_id = tg::id_of(tokens, "z", false);
    const auto cases = load_grammar_cases();
    int accepted_cases = 0;
    OnStats total;
    for (const OracleCase& c : cases) {
        CAPTURE(c.name);
        const Grammar grammar = amiom::grammar::compile(amiom::chat::output_grammar(c.constraint), vocab);
        if (!c.accept) {
            continue;
        }
        ++accepted_cases;
        SequenceBuilder builder(tokens, rival_id);
        builder.append(c.output);
        const PlannedSequence plan = builder.finish(tg::hand_eos);
        validate_plan(grammar, vocab, plan);
        for (const Sampling& sampling : parity_settings()) {
            CAPTURE(sampling.temperature);
            const std::vector<std::int32_t> off = run_dspark_off(grammar, vocab, plan, rival_id, sampling);
            const ParityRun on = run_dspark_on(grammar, vocab, plan, rival_id, sampling, true);
            CHECK(on.tokens == off);
            CHECK(off == plan.tokens);
            CHECK(on.tokens.back() == tg::hand_eos);
            total.saw_reject = total.saw_reject || on.stats.saw_reject;
            total.saw_stop = total.saw_stop || on.stats.saw_stop;
            total.saw_multi = total.saw_multi || on.stats.saw_multi;
        }
    }
    CHECK(accepted_cases >= 16);
    CHECK(total.saw_reject);
    CHECK(total.saw_stop);
    CHECK(total.saw_multi);
}

TEST_CASE("host_dspark_grammar: byte_tokens vocabulary parity under DSML and JSON constraints") {
    std::vector<Token> tokens = tg::byte_tokens();
    const Vocabulary vocab(tokens, {tg::byte_eos});
    const std::int32_t rival_id = tg::id_of(tokens, "z", false);
    const auto cases = load_grammar_cases();
    const std::vector<std::string> wanted{"chat_content_and_block", "json_chat", "thinking_content_only"};
    int checked = 0;
    for (const std::string& name : wanted) {
        CAPTURE(name);
        const OracleCase* found = nullptr;
        for (const OracleCase& c : cases) {
            if (c.name == name) {
                found = &c;
                break;
            }
        }
        REQUIRE(found != nullptr);
        REQUIRE(found->accept);
        const Grammar grammar = amiom::grammar::compile(amiom::chat::output_grammar(found->constraint), vocab);
        SequenceBuilder builder(tokens, rival_id);
        builder.append(found->output);
        const PlannedSequence plan = builder.finish(tg::byte_eos);
        validate_plan(grammar, vocab, plan);
        for (const Sampling& sampling : parity_settings()) {
            CAPTURE(sampling.temperature);
            const std::vector<std::int32_t> off = run_dspark_off(grammar, vocab, plan, rival_id, sampling);
            const ParityRun on = run_dspark_on(grammar, vocab, plan, rival_id, sampling, true);
            CHECK(on.tokens == off);
            CHECK(off == plan.tokens);
        }
        ++checked;
    }
    CHECK(checked == 3);
}

TEST_CASE("host_dspark_grammar: near-tied free-text rival tokens keep stochastic parity") {
    std::vector<Token> tokens = tg::hand_tokens();
    const Vocabulary vocab(tokens, {tg::hand_eos});
    const std::int32_t rival_id = tg::id_of(tokens, "z", false);
    const std::string D = special_text_with(tokens, "DSML");
    const Sampling greedy = parity_settings()[0];
    const Sampling stochastic = parity_settings()[1];

    // DSML tool call with free-text content and a string argument.
    OutputConstraint dsml;
    dsml.calls = OutputConstraint::Calls::optional;
    dsml.tools.push_back(
        ConstraintTool{"f", ordered_json::parse(R"({"type":"object","properties":{"x":{"type":"string"}}})")});
    {
        const Grammar grammar = amiom::grammar::compile(amiom::chat::output_grammar(dsml), vocab);
        SequenceBuilder builder(tokens, rival_id);
        builder.append("Checking", true);
        builder.append(
            ".\n\n<" + D + " calls>\n<" + D + " invoke name=\"f\">\n<" + D +
            " parameter name=\"x\" string=\"true\">ok</" + D + " parameter>\n</" + D + " invoke>\n</" + D + " calls>");
        const PlannedSequence plan = builder.finish(tg::hand_eos);
        validate_plan(grammar, vocab, plan);
        CHECK(plan.rival_positions.size() >= 6);

        const std::vector<std::int32_t> greedy_off = run_dspark_off(grammar, vocab, plan, rival_id, greedy);
        const ParityRun greedy_on = run_dspark_on(grammar, vocab, plan, rival_id, greedy, true);
        CHECK(greedy_off == plan.tokens);
        CHECK(greedy_on.tokens == greedy_off);

        const std::vector<std::int32_t> stoch_off = run_dspark_off(grammar, vocab, plan, rival_id, stochastic);
        const ParityRun stoch_on = run_dspark_on(grammar, vocab, plan, rival_id, stochastic, true);
        CHECK(stoch_on.tokens == stoch_off);
        CHECK(stoch_off.size() == plan.tokens.size());
        CHECK(stoch_off.back() == tg::hand_eos);
        CHECK(stoch_off != plan.tokens);
    }

    // JSON-schema content with a free-text string value.
    const auto cases = load_grammar_cases();
    const OracleCase* json_case = nullptr;
    for (const OracleCase& c : cases) {
        if (c.name == "json_chat") {
            json_case = &c;
            break;
        }
    }
    REQUIRE(json_case != nullptr);
    {
        const Grammar grammar = amiom::grammar::compile(amiom::chat::output_grammar(json_case->constraint), vocab);
        SequenceBuilder builder(tokens, rival_id);
        builder.append("{\"answer\": \"", false);
        builder.append("checking", true);
        builder.append("\", \"confidence\": 0.9}", false);
        const PlannedSequence plan = builder.finish(tg::hand_eos);
        validate_plan(grammar, vocab, plan);
        CHECK(plan.rival_positions.size() >= 6);

        const std::vector<std::int32_t> greedy_off = run_dspark_off(grammar, vocab, plan, rival_id, greedy);
        const ParityRun greedy_on = run_dspark_on(grammar, vocab, plan, rival_id, greedy, true);
        CHECK(greedy_off == plan.tokens);
        CHECK(greedy_on.tokens == greedy_off);

        const std::vector<std::int32_t> stoch_off = run_dspark_off(grammar, vocab, plan, rival_id, stochastic);
        const ParityRun stoch_on = run_dspark_on(grammar, vocab, plan, rival_id, stochastic, true);
        CHECK(stoch_on.tokens == stoch_off);
        CHECK(stoch_off.size() == plan.tokens.size());
        CHECK(stoch_off.back() == tg::hand_eos);
        CHECK(stoch_off != plan.tokens);
    }
}
