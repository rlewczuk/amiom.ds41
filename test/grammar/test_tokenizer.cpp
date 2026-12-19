// SPDX-License-Identifier: Apache-2.0

// Cross-library grammar + tokenizer + loader seam (host_grammar_tokenizer):
// - Unconditionally tests GgufWriter -> gguf::Reader -> Tokenizer -> grammar::Vocabulary -> compile + Matcher::mask
//   == brute_mask across all 6 grammar states and DSML openers on a synthetic DeepSeek-like vocabulary (never skips).
// - When AMIOM_MODEL is set in the environment, additionally runs the full 129,280-token real GGUF header check.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "amiom/grammar/grammar.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/tokenizer.hpp"
#include "check.hpp"
#include "gguf_writer.hpp"
#include "grammars.hpp"
#include "temp_dir.hpp"
#include "tokenizer/unicode.h"

using amiom::grammar::compile;
using amiom::grammar::Grammar;
using amiom::grammar::Matcher;
using amiom::grammar::Token;
using amiom::grammar::Vocabulary;
namespace tg = amiom::test::grammar;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::string gpt2_encode(std::string_view raw) {
    std::string out;
    for (const char c : raw) {
        out += amiom::tokenizer_detail::unicode_byte_to_utf8(static_cast<std::uint8_t>(c));
    }
    return out;
}

struct LoadedVocab {
    amiom::Tokenizer tok;
    std::vector<Token> tokens;
    double build_ms = 0;
    Vocabulary vocab;
};

LoadedVocab build_vocab(amiom::Tokenizer tok) {
    std::vector<Token> tokens;
    tokens.reserve(tok.vocab_size());
    for (std::int32_t id = 0; id < static_cast<std::int32_t>(tok.vocab_size()); ++id) {
        tokens.push_back({tok.token_bytes(id), tok.is_added(id)});
    }
    const auto start = Clock::now();
    Vocabulary vocab(tokens, {tok.eos()});
    const double build_ms = ms_since(start);
    return LoadedVocab{std::move(tok), std::move(tokens), build_ms, std::move(vocab)};
}

// Synthetic DeepSeek-like GGUF vocabulary: all 256 GPT-2 byte tokens, multi-byte DSML/chat pieces ("\n\n", ".\n\n",
// " calls", ">\n"), and added special tokens (BOS, EOS, </think>, ｜DSML｜).
LoadedVocab load_synthetic() {
    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;

    // 0: BOS, 1: EOS (matching DeepSeek ids)
    tokens.emplace_back("<｜begin▁of▁sentence｜>");
    types.push_back(3);
    tokens.emplace_back("<｜end▁of▁sentence｜>");
    types.push_back(3);

    // 2..257: all 256 byte tokens in GPT-2 byte-unicode encoding
    for (int b = 0; b < 256; ++b) {
        tokens.push_back(amiom::tokenizer_detail::unicode_byte_to_utf8(static_cast<std::uint8_t>(b)));
        types.push_back(1);
    }

    // Multi-byte pieces exercising byte/merged tokens in DSML openers and JSON strings
    const std::vector<std::string> pieces = {
        "\n\n",
        ".\n\n",
        " calls",
        ">\n",
        "Done",
        "Hello",
        "city",
    };
    for (const std::string& p : pieces) {
        tokens.push_back(gpt2_encode(p));
        types.push_back(1);
    }

    // Added USER_DEFINED special tokens used by reasoning_dsml_grammar
    for (const char* sp : {"<think>", "</think>", "｜DSML｜"}) {
        tokens.emplace_back(sp);
        types.push_back(4);
    }

    const amiom::test::TempDir dir;
    const auto path = dir.root() / "synthetic-deepseek-tokenizer.gguf";
    amiom::test::GgufWriter w;
    w.add_string("tokenizer.ggml.model", "gpt2");
    w.add_string("tokenizer.ggml.pre", "joyai-llm");
    w.add_array_string("tokenizer.ggml.tokens", tokens);
    w.add_array_i32("tokenizer.ggml.token_type", types);
    w.add_array_string("tokenizer.ggml.merges", std::vector<std::string>{});
    w.add_u32("tokenizer.ggml.bos_token_id", 0);
    w.add_u32("tokenizer.ggml.eos_token_id", 1);
    w.write(path);

    const amiom::gguf::Reader reader(path);
    return build_vocab(amiom::Tokenizer(reader));
}

const LoadedVocab& synthetic() {
    static const LoadedVocab v = load_synthetic();
    return v;
}

bool accept_all(Matcher& m, const std::vector<std::int32_t>& ids) {
    for (const std::int32_t id : ids) {
        if (!m.accept(id)) {
            return false;
        }
    }
    return true;
}

struct DsmlIds {
    std::int32_t think_end = -1;
    std::int32_t dsml = -1;
    std::int32_t nn = -1;
    std::int32_t lt = -1;
    std::int32_t calls = -1;
    std::int32_t gt_nl = -1;
    std::int32_t dot_nn = -1;
};

DsmlIds resolve_dsml_ids(const LoadedVocab& v) {
    const auto find_exact = [&](std::string_view bytes, bool special) -> std::int32_t {
        for (std::size_t i = 0; i < v.tokens.size(); ++i) {
            if (v.tokens[i].special == special && v.tokens[i].bytes == bytes) {
                return static_cast<std::int32_t>(i);
            }
        }
        return -1;
    };
    return DsmlIds{
        .think_end = find_exact("</think>", true),
        .dsml = find_exact("｜DSML｜", true),
        .nn = find_exact("\n\n", false),
        .lt = find_exact("<", false),
        .calls = find_exact(" calls", false),
        .gt_nl = find_exact(">\n", false),
        .dot_nn = find_exact(".\n\n", false),
    };
}

struct State {
    std::string name;
    Matcher matcher;
};

std::vector<State> build_six_states(const LoadedVocab& v, const DsmlIds& ids) {
    const Grammar dsml_g = compile(tg::reasoning_dsml_grammar, v.vocab);
    const Grammar json_g = compile(tg::json_grammar, v.vocab);
    std::vector<State> out;
    Matcher free(dsml_g);
    REQUIRE(free.accept(ids.think_end));
    REQUIRE(accept_all(free, v.tok.encode_plain("Hello, the weather")));
    out.push_back({"free text (fast path)", free});
    Matcher str(json_g);
    REQUIRE(accept_all(str, v.tok.encode_plain("{\"city\": \"Par")));
    out.push_back({"inside a JSON string", str});
    Matcher opener(dsml_g);
    REQUIRE(accept_all(opener, {ids.think_end, ids.nn, ids.lt}));
    out.push_back({"after < before ｜DSML｜", opener});
    Matcher after(opener);
    REQUIRE(after.accept(ids.dsml));
    out.push_back({"after ｜DSML｜ (forced ` calls>\\n`)", after});
    out.push_back({"JSON start", Matcher(json_g)});
    out.push_back({"start of .+ (fast path)", Matcher(compile("root ::= .+", v.vocab))});
    return out;
}

void check_dsml_openers(const LoadedVocab& v, const DsmlIds& ids) {
    const Grammar g = compile(tg::reasoning_dsml_grammar, v.vocab);
    std::vector<std::int32_t> with_dot = {ids.think_end};
    for (const std::int32_t id : v.tok.encode_plain("Done")) {
        with_dot.push_back(id);
    }
    for (const std::int32_t id : {ids.dot_nn, ids.lt, ids.dsml, ids.calls, ids.gt_nl}) {
        with_dot.push_back(id);
    }
    for (const auto& seq :
         {std::vector<std::int32_t>{ids.think_end, ids.nn, ids.lt, ids.dsml, ids.calls, ids.gt_nl}, with_dot}) {
        Matcher m(g);
        for (std::size_t i = 0; i < seq.size(); ++i) {
            CAPTURE(i);
            CHECK(tg::has(tg::mask_of(m, v.vocab), seq[i]));
            REQUIRE(m.accept(seq[i]));
        }
        CHECK(!m.accepting());  // inside the calls block
        CHECK(tg::has(tg::mask_of(m, v.vocab), ids.lt));
    }
}

void check_six_states_exact(const LoadedVocab& v, const DsmlIds& ids) {
    for (const State& s : build_six_states(v, ids)) {
        CAPTURE(s.name);
        const auto bits = tg::mask_of(s.matcher, v.vocab);
        CHECK(bits == tg::brute_mask(s.matcher, v.vocab));
        MESSAGE(s.name << ": " << tg::count(bits) << " ids allowed");
    }
}

}  // namespace

TEST_SUITE("tokenizer") {
    TEST_CASE("synthetic: GgufWriter -> gguf::Reader -> Tokenizer -> Vocabulary -> DSML openers and 6 states") {
        const LoadedVocab& v = synthetic();
        CHECK(v.vocab.size() == 268);
        CHECK(std::ranges::equal(v.vocab.end_ids(), std::vector<std::int32_t>{1}));
        std::size_t special = 0;
        for (const Token& t : v.tokens) {
            special += t.special ? 1 : 0;
        }
        CHECK(special == 5);

        const DsmlIds ids = resolve_dsml_ids(v);
        REQUIRE(ids.think_end >= 0);
        REQUIRE(ids.dsml >= 0);
        REQUIRE(ids.nn >= 0);
        REQUIRE(ids.lt >= 0);
        REQUIRE(ids.calls >= 0);
        REQUIRE(ids.gt_nl >= 0);
        REQUIRE(ids.dot_nn >= 0);

        check_dsml_openers(v, ids);
        check_six_states_exact(v, ids);
    }

    TEST_CASE("real model: 129,280-token GGUF Vocabulary, DSML openers, and 6 states when AMIOM_MODEL is set") {
        const char* env = std::getenv("AMIOM_MODEL");  // NOLINT(concurrency-mt-unsafe): test read-only
        if (env == nullptr || *env == '\0') {
            MESSAGE("AMIOM_MODEL not set; synthetic tokenizer coverage ran above");
            return;
        }
        const std::filesystem::path model_path(env);
        REQUIRE_MESSAGE(std::filesystem::exists(model_path), "AMIOM_MODEL does not exist: ", model_path.string());

        const amiom::gguf::Reader shard(model_path);
        const LoadedVocab r = build_vocab(amiom::Tokenizer(shard));
        CHECK(r.vocab.size() == 129'280);
        CHECK(r.vocab.words() == 2'020);
        CHECK(std::ranges::equal(r.vocab.end_ids(), std::vector<std::int32_t>{1}));

        const DsmlIds ids = resolve_dsml_ids(r);
        REQUIRE(ids.think_end >= 0);
        REQUIRE(ids.dsml >= 0);
        REQUIRE(ids.nn >= 0);
        REQUIRE(ids.lt >= 0);
        REQUIRE(ids.calls >= 0);
        REQUIRE(ids.gt_nl >= 0);
        REQUIRE(ids.dot_nn >= 0);

        check_dsml_openers(r, ids);
        check_six_states_exact(r, ids);

        MESSAGE("Vocabulary build: " << r.build_ms << " ms");
        const std::string& largest =
            tg::json_grammar.size() > tg::reasoning_dsml_grammar.size() ? tg::json_grammar : tg::reasoning_dsml_grammar;
        constexpr int reps = 5;
        auto start = Clock::now();
        for (int i = 0; i < reps; ++i) {
            (void)compile(largest, r.vocab);
        }
        MESSAGE(
            "compile of the largest test grammar (" << largest.size() << " bytes): " << ms_since(start) / reps
                                                    << " ms");
    }
}
