// SPDX-License-Identifier: Apache-2.0

// 1-GPU synthetic Backbone + DsparkDrafter + DsparkRingPool integration for non-blocking Output Constraint draft
// trimming: DSpark-on vs DSpark-off bit-identical sequences under a real DSML tool-call grammar, multi-token
// Accepted Length > 1 across accepting free text and every tool-call boundary, and ring rollback invariants.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "amiom/bf16.hpp"
#include "amiom/chat/format.hpp"
#include "amiom/chat/output_constraint.hpp"
#include "amiom/dense/sampling_types.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/engine/dspark_grammar.hpp"
#include "amiom/engine/dspark_verify.hpp"
#include "amiom/grammar/grammar.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/dspark_drafter.hpp"
#include "amiom/model/dspark_ring.hpp"
#include "amiom/model/dspark_weights.hpp"
#include "amiom/model/layer_table.hpp"
#include "amiom/model/step_state.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"
#include "support/synthetic_dspark_device.hpp"
#include "support/synthetic_dspark_fixture.hpp"

namespace {

using namespace amiom::test::models;
using amiom::BFloat16;
using amiom::DataType;
using amiom::Device;
using amiom::Shape;
using amiom::Tensor;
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
using amiom::model::Backbone;
using amiom::model::BackboneStepBuffers;
using amiom::model::BackboneStepConfig;
using amiom::model::DsparkDraftConfig;
using amiom::model::DsparkDrafter;
using amiom::model::DsparkDraftRequest;
using amiom::model::DsparkDraftResult;
using amiom::model::DsparkKvMode;
using amiom::model::DsparkRingConfig;
using amiom::model::DsparkRingPool;
using amiom::model::DsparkRingScratch;
using amiom::model::HeadOutputs;
using amiom::model::LayerTable;

std::string dsml_text() {
    return std::string(
        "\xEF\xBD\x9C"
        "DSML"
        "\xEF\xBD\x9C");
}

// 64-token vocabulary: EOS id 0, DSML id 1, fused DSML boundary tokens and the literal single bytes of the planned
// output, padded with unused single-byte tokens.
std::vector<Token> make_dsml_tokens() {
    std::vector<Token> tokens;
    tokens.push_back({"<EOS>", true});
    tokens.push_back({dsml_text(), true});
    for (const char* fused :
         {" calls",
          ">\n",
          "</",
          " invoke name=\"",
          " parameter name=\"",
          "\" string=\"",
          "true",
          "\n\n",
          " parameter>\n",
          " invoke>\n",
          "ok"}) {
        tokens.push_back({fused, false});
    }
    const std::string singles = "Hi.<>\"fx@";
    for (const char c : singles) {
        tokens.push_back({std::string(1, c), false});
    }
    for (int c = 0x21; c <= 0x7E && tokens.size() < 64; ++c) {
        const char ch = static_cast<char>(c);
        if (singles.find(ch) != std::string::npos) {
            continue;
        }
        tokens.push_back({std::string(1, ch), false});
    }
    if (tokens.size() != 64) {
        throw std::logic_error("device grammar vocabulary is not 64 tokens");
    }
    return tokens;
}

std::vector<std::int32_t> encode_output(const std::vector<Token>& tokens, const std::string& text) {
    std::vector<std::int32_t> ids;
    std::size_t at = 0;
    while (at < text.size()) {
        std::int32_t best = -1;
        std::size_t best_len = 0;
        bool best_special = false;
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            const Token& token = tokens[i];
            if (token.bytes.empty() || token.bytes.size() > text.size() - at ||
                text.compare(at, token.bytes.size(), token.bytes) != 0) {
                continue;
            }
            if (token.special) {
                if (token.bytes.size() > best_len) {
                    best = static_cast<std::int32_t>(i);
                    best_len = token.bytes.size();
                    best_special = true;
                }
            } else if (!best_special && token.bytes.size() > best_len) {
                best = static_cast<std::int32_t>(i);
                best_len = token.bytes.size();
            }
        }
        if (best < 0) {
            throw std::invalid_argument("device grammar output not encodable");
        }
        ids.push_back(best);
        at += best_len;
    }
    return ids;
}

std::string planned_output() {
    const std::string D = dsml_text();
    return "Hi.\n\n<" + D + " calls>\n<" + D + " invoke name=\"f\">\n<" + D +
           " parameter name=\"x\" string=\"true\">ok</" + D + " parameter>\n</" + D + " invoke>\n</" + D + " calls>";
}

bool bit_set(std::span<const std::uint64_t> mask, std::int32_t id) {
    return ((mask[static_cast<std::size_t>(id) / 64] >> (id % 64)) & 1ULL) != 0;
}

std::vector<std::uint64_t> row_mask(const Matcher& matcher, const Vocabulary& vocab) {
    std::vector<std::uint64_t> bits(vocab.words(), 0);
    build_grammar_row_mask(matcher, vocab, bits);
    return bits;
}

bool contains_id(std::span<const std::int32_t> ids, std::int32_t id) {
    return std::find(ids.begin(), ids.end(), id) != ids.end();
}

Matcher state_at(const Grammar& grammar, const std::vector<std::int32_t>& tokens, std::size_t count) {
    Matcher matcher(grammar);
    for (std::size_t i = 0; i < count; ++i) {
        if (!matcher.accept(tokens[i])) {
            throw std::logic_error("planned token rejected at " + std::to_string(i));
        }
    }
    return matcher;
}

std::size_t token_index_at_byte(
    const std::vector<Token>& tokens, const std::vector<std::int32_t>& planned, std::size_t byte_offset) {
    std::size_t offset = 0;
    for (std::size_t i = 0; i + 1 < planned.size(); ++i) {
        const std::string& bytes = tokens[static_cast<std::size_t>(planned[i])].bytes;
        if (byte_offset < offset + bytes.size()) {
            return i;
        }
        offset += bytes.size();
    }
    throw std::out_of_range("byte offset outside planned output");
}

void add_planned_bias(
    std::vector<float>& logits,
    const std::vector<std::int32_t>& planned,
    std::size_t step,
    std::size_t rows,
    std::size_t vocab) {
    for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t index = std::min(step + r, planned.size() - 1);
        logits[r * vocab + static_cast<std::size_t>(planned[index])] += 100.0f;
    }
}

std::vector<std::int32_t> run_device_off(
    const Grammar& grammar,
    const Vocabulary& vocab,
    const std::vector<std::int32_t>& planned,
    Backbone& backbone,
    BackboneStepBuffers& bufs,
    Device& dev,
    const amiom::model::BackboneWeights& weights,
    Tensor& out_buf,
    std::int32_t anchor,
    std::int64_t prompt_len,
    const Sampling& sampling) {
    Matcher committed(grammar);
    std::vector<std::int32_t> emitted;
    std::int32_t prev = anchor;
    std::int64_t pos = prompt_len;
    const int max_tokens = static_cast<int>(planned.size()) + 8;
    while (static_cast<int>(emitted.size()) < max_tokens) {
        const std::size_t step = emitted.size();
        std::vector<float> logits = lm_head_logits(backbone, bufs, dev, weights, out_buf, {{pos, prev}});
        add_planned_bias(logits, planned, step, 1, vocab.size());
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
        CHECK(outcome.accepted_drafts == 0);
        emitted.push_back(outcome.emitted_tokens[0]);
        commit_verified_tokens(committed, outcome.emitted_tokens, vocab.end_ids());
        prev = outcome.emitted_tokens[0];
        ++pos;
        if (outcome.stop_hit) {
            break;
        }
    }
    return emitted;
}

struct WindowRecord {
    std::size_t start = 0;
    std::size_t emitted = 0;
    std::size_t kept = 0;
    bool accepting = false;
};

struct DeviceOnStats {
    bool saw_rollback = false;
    bool saw_multi = false;
};

std::vector<std::int32_t> run_device_on_drafter(
    const Grammar& grammar,
    const Vocabulary& vocab,
    const std::vector<std::int32_t>& planned,
    Device& dev,
    const amiom::test::models::SyntheticDsparkFixture& fx,
    Backbone& backbone,
    BackboneStepBuffers& bufs,
    Tensor& out_buf,
    DsparkDrafter& drafter,
    DsparkRingScratch& scratch,
    DsparkRingPool& rings,
    std::int32_t anchor,
    std::int64_t prompt_len,
    const Sampling& sampling,
    DeviceOnStats* stats) {
    const std::size_t dim = static_cast<std::size_t>(fx.dspark.config.dim);
    const std::int32_t window_size = fx.dspark.config.window_size;
    Matcher committed(grammar);
    Matcher replay(grammar);
    std::vector<std::int32_t> emitted;
    std::int32_t prev = anchor;
    std::int64_t pos = prompt_len;
    const int max_tokens = static_cast<int>(planned.size()) + 8;
    bool checked_rollback_bytes = false;
    while (static_cast<int>(emitted.size()) < max_tokens) {
        const std::size_t step = emitted.size();
        const auto cursor_before = rings.cursor(0);
        CHECK(cursor_before.committed_pos == pos);
        const DsparkDraftResult draft = drafter.draft_block(rings, bufs, {0, prev, pos});
        std::vector<std::int32_t> draft_tokens(draft.tokens.begin(), draft.tokens.end());
        const DsparkGrammarTrimResult trim =
            trim_drafts_nonblocking(committed, vocab, std::span<const std::int32_t>(draft_tokens));
        CHECK(trim.kept_drafts <= draft_tokens.size());
        CHECK(trim.row_masks.size() == 1 + trim.kept_drafts);
        CHECK(static_cast<int>(trim.trimmed_by_reject) + static_cast<int>(trim.trimmed_by_stop) <= 1);
        const std::vector<std::uint64_t> before_mask = row_mask(committed, vocab);
        CHECK(trim.row_masks[0] == before_mask);
        {
            Matcher state = committed;
            for (std::size_t r = 0; r < trim.row_masks.size(); ++r) {
                CHECK(trim.row_masks[r] == row_mask(state, vocab));
                if (r < trim.kept_drafts) {
                    REQUIRE(state.accept(draft_tokens[r]));
                }
            }
        }
        CHECK(row_mask(committed, vocab) == before_mask);

        const int kept = static_cast<int>(trim.kept_drafts);
        const int rows = kept + 1;
        std::vector<std::pair<std::int64_t, std::int32_t>> lm_rows;
        lm_rows.reserve(static_cast<std::size_t>(rows));
        lm_rows.push_back({pos, prev});
        for (int i = 1; i < rows; ++i) {
            lm_rows.push_back({pos + i, draft_tokens[static_cast<std::size_t>(i - 1)]});
        }
        std::vector<float> logits = lm_head_logits(backbone, bufs, dev, fx.backbone, out_buf, lm_rows);
        add_planned_bias(logits, planned, step, static_cast<std::size_t>(rows), vocab.size());
        const std::vector<std::int32_t> kept_drafts(draft_tokens.begin(), draft_tokens.begin() + kept);
        const std::vector<std::span<const std::uint64_t>> spans = trim.row_mask_spans();
        REQUIRE(spans.size() == static_cast<std::size_t>(rows));
        VerifyInput input;
        input.draft_tokens = kept_drafts;
        input.target_logits = logits;
        input.vocab_size = vocab.size();
        input.sampling = sampling;
        input.abs_emitted_pos = pos;
        input.row_masks = spans;
        input.stop_tokens = vocab.end_ids();
        input.remaining_max_tokens = max_tokens;
        const VerifyOutcome outcome = verify_sample_and_match(input);
        const std::size_t m = outcome.emitted_tokens.size();
        REQUIRE(m >= 1);
        REQUIRE(m <= static_cast<std::size_t>(rows));
        CHECK(outcome.accepted_inputs == static_cast<std::int32_t>(m));
        CHECK(outcome.accepted_drafts == outcome.accepted_inputs - 1);
        if (stats != nullptr) {
            stats->saw_multi = stats->saw_multi || outcome.accepted_drafts >= 1;
            stats->saw_rollback = stats->saw_rollback || m < static_cast<std::size_t>(rows);
        }

        std::vector<std::int32_t> tap_tokens(static_cast<std::size_t>(rows));
        for (int i = 0; i < rows; ++i) {
            tap_tokens[static_cast<std::size_t>(i)] =
                static_cast<std::size_t>(i) < m ? outcome.emitted_tokens[static_cast<std::size_t>(i)]
                                                : (i == 0 ? prev : draft_tokens[static_cast<std::size_t>(i - 1)]);
        }
        write_ring_window(rings, fx.dspark, scratch, dev, dim, pos, std::span<const std::int32_t>(tap_tokens));
        if (m < static_cast<std::size_t>(rows)) {
            if (!checked_rollback_bytes) {
                const auto after_write = snapshot_rings(rings);
                rings.rollback_to_accepted(0, pos + static_cast<std::int64_t>(m));
                const auto after_rollback = snapshot_rings(rings);
                for (int stage = 0; stage < 3; ++stage) {
                    CHECK(
                        after_rollback[static_cast<std::size_t>(stage)] ==
                        after_write[static_cast<std::size_t>(stage)]);
                }
                checked_rollback_bytes = true;
            } else {
                rings.rollback_to_accepted(0, pos + static_cast<std::int64_t>(m));
            }
        }
        const auto cursor_after = rings.cursor(0);
        CHECK(cursor_after.committed_pos == pos + static_cast<std::int64_t>(m));
        CHECK(
            cursor_after.valid_len ==
            std::min<std::int32_t>(window_size, cursor_before.valid_len + static_cast<std::int32_t>(m)));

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
        prev = outcome.emitted_tokens.back();
        pos += static_cast<std::int64_t>(m);
        if (outcome.stop_hit) {
            break;
        }
    }
    return emitted;
}

std::vector<std::int32_t> run_device_on_planned(
    const Grammar& grammar,
    const Vocabulary& vocab,
    const std::vector<std::int32_t>& planned,
    Device& dev,
    const amiom::test::models::SyntheticDsparkFixture& fx,
    Backbone& backbone,
    BackboneStepBuffers& bufs,
    Tensor& out_buf,
    DsparkRingScratch& scratch,
    DsparkRingPool& rings,
    std::int32_t anchor,
    std::int64_t prompt_len,
    const Sampling& sampling,
    std::vector<WindowRecord>& records) {
    const std::size_t dim = static_cast<std::size_t>(fx.dspark.config.dim);
    const std::int32_t window_size = fx.dspark.config.window_size;
    const std::size_t last = planned.size() - 1;
    Matcher committed(grammar);
    Matcher replay(grammar);
    std::vector<std::int32_t> emitted;
    std::int32_t prev = anchor;
    std::int64_t pos = prompt_len;
    const int max_tokens = static_cast<int>(planned.size()) + 8;
    while (static_cast<int>(emitted.size()) < max_tokens) {
        const std::size_t step = emitted.size();
        const bool start_accepting = committed.accepting();
        const auto cursor_before = rings.cursor(0);
        CHECK(cursor_before.committed_pos == pos);
        std::vector<std::int32_t> drafts(5);
        for (int d = 0; d < 5; ++d) {
            const std::size_t index = std::min(step + static_cast<std::size_t>(d), last);
            drafts[static_cast<std::size_t>(d)] = planned[index];
        }
        const DsparkGrammarTrimResult trim =
            trim_drafts_nonblocking(committed, vocab, std::span<const std::int32_t>(drafts));
        CHECK(trim.kept_drafts <= drafts.size());
        CHECK(trim.row_masks.size() == 1 + trim.kept_drafts);
        CHECK_FALSE(trim.trimmed_by_reject);
        const std::vector<std::uint64_t> before_mask = row_mask(committed, vocab);
        CHECK(trim.row_masks[0] == before_mask);
        {
            Matcher state = committed;
            for (std::size_t r = 0; r < trim.row_masks.size(); ++r) {
                CHECK(trim.row_masks[r] == row_mask(state, vocab));
                if (r < trim.kept_drafts) {
                    REQUIRE(state.accept(drafts[r]));
                }
            }
        }
        CHECK(row_mask(committed, vocab) == before_mask);

        const int kept = static_cast<int>(trim.kept_drafts);
        const int rows = kept + 1;
        std::vector<std::pair<std::int64_t, std::int32_t>> lm_rows;
        lm_rows.reserve(static_cast<std::size_t>(rows));
        lm_rows.push_back({pos, prev});
        for (int i = 1; i < rows; ++i) {
            lm_rows.push_back({pos + i, drafts[static_cast<std::size_t>(i - 1)]});
        }
        std::vector<float> logits = lm_head_logits(backbone, bufs, dev, fx.backbone, out_buf, lm_rows);
        add_planned_bias(logits, planned, step, static_cast<std::size_t>(rows), vocab.size());
        const std::vector<std::int32_t> kept_drafts(drafts.begin(), drafts.begin() + kept);
        const std::vector<std::span<const std::uint64_t>> spans = trim.row_mask_spans();
        REQUIRE(spans.size() == static_cast<std::size_t>(rows));
        VerifyInput input;
        input.draft_tokens = kept_drafts;
        input.target_logits = logits;
        input.vocab_size = vocab.size();
        input.sampling = sampling;
        input.abs_emitted_pos = pos;
        input.row_masks = spans;
        input.stop_tokens = vocab.end_ids();
        input.remaining_max_tokens = max_tokens;
        const VerifyOutcome outcome = verify_sample_and_match(input);
        const std::size_t m = outcome.emitted_tokens.size();
        REQUIRE(m == static_cast<std::size_t>(rows));
        CHECK(outcome.accepted_inputs == static_cast<std::int32_t>(m));
        CHECK(outcome.accepted_drafts == kept);
        REQUIRE(
            std::equal(
                outcome.emitted_tokens.begin(),
                outcome.emitted_tokens.end(),
                planned.begin() + static_cast<std::ptrdiff_t>(step)));
        if (kept > 0) {
            CHECK(outcome.accepted_drafts >= 1);
        }
        records.push_back(WindowRecord{step, m, static_cast<std::size_t>(kept), start_accepting});

        std::vector<std::int32_t> tap_tokens(outcome.emitted_tokens.begin(), outcome.emitted_tokens.end());
        write_ring_window(rings, fx.dspark, scratch, dev, dim, pos, std::span<const std::int32_t>(tap_tokens));
        CHECK(rings.cursor(0).committed_pos == pos + static_cast<std::int64_t>(m));
        CHECK(
            rings.cursor(0).valid_len ==
            std::min<std::int32_t>(window_size, cursor_before.valid_len + static_cast<std::int32_t>(m)));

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
        prev = outcome.emitted_tokens.back();
        pos += static_cast<std::int64_t>(m);
        if (outcome.stop_hit) {
            break;
        }
    }
    return emitted;
}

}  // namespace

TEST_CASE("device_dspark_grammar: 1-GPU DSML parity and multi-token boundary acceptance") {
    using namespace amiom::test::models;
    Device dev(0);
    auto fx = make_synthetic_dspark_fixture(dev);
    const amiom::model::DsparkConfig& dcfg = fx.dspark.config;
    const auto dim = static_cast<std::size_t>(dcfg.dim);
    const auto vocab_size = static_cast<std::size_t>(dcfg.vocab_size);
    REQUIRE(vocab_size == 64);

    const std::vector<Token> tokens = make_dsml_tokens();
    const Vocabulary vocab(tokens, {0});
    OutputConstraint constraint;
    constraint.calls = OutputConstraint::Calls::optional;
    constraint.tools.push_back(
        ConstraintTool{"f", ordered_json::parse(R"({"type":"object","properties":{"x":{"type":"string"}}})")});
    const Grammar grammar = amiom::grammar::compile(amiom::chat::output_grammar(constraint), vocab);
    const std::string output = planned_output();
    std::vector<std::int32_t> planned = encode_output(tokens, output);
    planned.push_back(0);  // EOS
    REQUIRE(planned.size() > 20);
    {
        Matcher check(grammar);
        for (std::size_t i = 0; i + 1 < planned.size(); ++i) {
            REQUIRE(check.accept(planned[i]));
        }
        REQUIRE(check.accepting());
    }

    Backbone backbone(fx.backbone);
    const LayerTable table = LayerTable::build(fx.backbone.args, 128, 32, 1);
    const BackboneStepConfig step_cfg{20u, 20u, 16u, 65536u, 4ULL << 20, amiom::ops::P2pTransport::Auto};
    BackboneStepBuffers bufs = BackboneStepBuffers::allocate(fx.backbone, table, step_cfg);
    Tensor out_buf = amiom::create_device_tensor(Shape{8u, vocab_size}, DataType::BF16, dev);
    DsparkDraftConfig draft_cfg;
    draft_cfg.batch_buckets = {1};
    draft_cfg.enable_graphs = false;
    DsparkDrafter drafter(fx.dspark, fx.backbone.embed, backbone, {&dev}, draft_cfg);
    DsparkRingScratch scratch = DsparkRingScratch::allocate({&dev}, 16u, dcfg, DsparkKvMode::Bf16Debug);

    constexpr std::int64_t kPromptLen = 6;
    std::vector<std::int32_t> prompt_tokens(static_cast<std::size_t>(kPromptLen));
    for (std::int64_t i = 0; i < kPromptLen; ++i) {
        prompt_tokens[static_cast<std::size_t>(i)] = 22 + static_cast<std::int32_t>(i);
    }
    const std::int32_t anchor = prompt_tokens.back();

    const std::vector<Sampling> settings{
        Sampling{.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 1, .min_p = 0.0f},
        Sampling{.temperature = 0.85f, .top_p = 0.92f, .top_k = 12, .seed = 5, .min_p = 0.05f},
    };

    for (const Sampling& sampling : settings) {
        CAPTURE(sampling.temperature);
        const std::vector<std::int32_t> off = run_device_off(
            grammar, vocab, planned, backbone, bufs, dev, fx.backbone, out_buf, anchor, kPromptLen, sampling);
        CHECK(off == planned);
        CHECK(off.back() == 0);

        DsparkRingConfig ring_cfg{
            .world_size = 1,
            .max_sessions = 1,
            .window_size = dcfg.window_size,
            .block_size = dcfg.block_size,
            .mode = DsparkKvMode::Bf16Debug,
        };

        // Natural drafter loop: DSpark-on parity, partial/zero acceptance rollback and ring cursor invariants.
        {
            DsparkRingPool rings(dcfg, {&dev}, ring_cfg);
            write_ring_window(rings, fx.dspark, scratch, dev, dim, 0, std::span<const std::int32_t>(prompt_tokens));
            CHECK(rings.cursor(0).committed_pos == kPromptLen);
            CHECK(rings.cursor(0).valid_len == static_cast<std::int32_t>(kPromptLen));
            DeviceOnStats stats;
            const std::vector<std::int32_t> on = run_device_on_drafter(
                grammar,
                vocab,
                planned,
                dev,
                fx,
                backbone,
                bufs,
                out_buf,
                drafter,
                scratch,
                rings,
                anchor,
                kPromptLen,
                sampling,
                &stats);
            CHECK(on == off);
            CHECK(stats.saw_rollback);
            CHECK(rings.cursor(0).committed_pos == kPromptLen + static_cast<std::int64_t>(off.size()));
        }

        // Deterministic planned-slice windows: multi-token acceptance and clean overwrite of rejected slots.
        std::vector<WindowRecord> records;
        {
            DsparkRingPool rings(dcfg, {&dev}, ring_cfg);
            write_ring_window(rings, fx.dspark, scratch, dev, dim, 0, std::span<const std::int32_t>(prompt_tokens));
            const std::vector<std::int32_t> on = run_device_on_planned(
                grammar,
                vocab,
                planned,
                dev,
                fx,
                backbone,
                bufs,
                out_buf,
                scratch,
                rings,
                anchor,
                kPromptLen,
                sampling,
                records);
            CHECK(on == off);
            CHECK(rings.cursor(0).committed_pos == kPromptLen + static_cast<std::int64_t>(off.size()));
        }
        bool accepting_multi = false;
        bool boundary_multi = false;
        for (const WindowRecord& record : records) {
            CHECK(record.emitted == record.kept + 1);
            if (record.accepting && record.kept > 1) {
                accepting_multi = true;
            }
            if (!record.accepting && record.kept > 1) {
                boundary_multi = true;
            }
        }
        CHECK(accepting_multi);
        CHECK(boundary_multi);
    }

    // Explicit boundary windows starting before each marker: multi-token Accepted Length > 1 across every boundary.
    const std::vector<std::pair<std::string, std::string>> markers{
        {"open", "<" + dsml_text() + " calls>"},
        {"invoke-name", dsml_text() + " invoke name=\"f\">"},
        {"typed-argument", dsml_text() + " parameter name=\"x\" string=\"true\">ok</" + dsml_text() + " parameter>"},
        {"close", "</" + dsml_text() + " calls>"},
    };
    const Sampling boundary_sampling = settings[0];
    const std::size_t last = planned.size() - 1;
    for (const auto& [label, marker] : markers) {
        CAPTURE(label);
        const std::size_t byte_offset = output.find(marker);
        REQUIRE(byte_offset != std::string::npos);
        const std::size_t index = token_index_at_byte(tokens, planned, byte_offset);
        const std::size_t start = index > 0 ? index - 1 : index;
        const Matcher committed = state_at(grammar, planned, start);
        const std::vector<std::uint64_t> committed_before = row_mask(committed, vocab);
        const std::size_t end = std::min(planned.size(), start + 5);
        const std::vector<std::int32_t> drafts(
            planned.begin() + static_cast<std::ptrdiff_t>(start), planned.begin() + static_cast<std::ptrdiff_t>(end));
        const DsparkGrammarTrimResult trim =
            trim_drafts_nonblocking(committed, vocab, std::span<const std::int32_t>(drafts));
        const std::size_t expected_kept = std::min<std::size_t>(5, last - start);
        CHECK(trim.kept_drafts == expected_kept);
        CHECK(trim.kept_drafts > 1);
        CHECK(trim.row_masks.size() == 1 + trim.kept_drafts);
        CHECK(row_mask(committed, vocab) == committed_before);
        {
            Matcher state = committed;
            for (std::size_t r = 0; r < trim.row_masks.size(); ++r) {
                CHECK(trim.row_masks[r] == row_mask(state, vocab));
                if (r < trim.kept_drafts) {
                    REQUIRE(state.accept(drafts[r]));
                }
            }
        }
        const int kept = static_cast<int>(trim.kept_drafts);
        const int rows = kept + 1;
        const std::int64_t pos = kPromptLen + static_cast<std::int64_t>(start);
        std::vector<std::pair<std::int64_t, std::int32_t>> lm_rows;
        lm_rows.reserve(static_cast<std::size_t>(rows));
        lm_rows.push_back({pos, start > 0 ? planned[start - 1] : anchor});
        for (int i = 1; i < rows; ++i) {
            lm_rows.push_back({pos + i, drafts[static_cast<std::size_t>(i - 1)]});
        }
        std::vector<float> logits = lm_head_logits(backbone, bufs, dev, fx.backbone, out_buf, lm_rows);
        add_planned_bias(logits, planned, start, static_cast<std::size_t>(rows), vocab_size);
        const std::vector<std::int32_t> kept_drafts(drafts.begin(), drafts.begin() + kept);
        const std::vector<std::span<const std::uint64_t>> spans = trim.row_mask_spans();
        VerifyInput input;
        input.draft_tokens = kept_drafts;
        input.target_logits = logits;
        input.vocab_size = vocab_size;
        input.sampling = boundary_sampling;
        input.abs_emitted_pos = pos;
        input.row_masks = spans;
        input.stop_tokens = vocab.end_ids();
        input.remaining_max_tokens = 64;
        const VerifyOutcome outcome = verify_sample_and_match(input);
        REQUIRE(outcome.emitted_tokens.size() == static_cast<std::size_t>(rows));
        CHECK(outcome.accepted_drafts >= 1);
        REQUIRE(
            std::equal(
                outcome.emitted_tokens.begin(),
                outcome.emitted_tokens.end(),
                planned.begin() + static_cast<std::ptrdiff_t>(start)));
        Matcher after = committed;
        commit_verified_tokens(after, outcome.emitted_tokens, vocab.end_ids());
        const std::size_t consumed = start + outcome.emitted_tokens.size() -
                                     (contains_id(vocab.end_ids(), outcome.emitted_tokens.back()) ? 1u : 0u);
        CHECK(row_mask(after, vocab) == row_mask(state_at(grammar, planned, consumed), vocab));
    }
}
