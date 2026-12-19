// SPDX-License-Identifier: Apache-2.0

// amiom::Tokenizer: construction, encode, encode_plain, decode, streaming Decoder,
// invalid UTF-8 rejection, and concurrent multi-thread encoding on synthetic GGUF vocabularies.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "amiom/tokenizer.hpp"
#include "cases.hpp"
#include "tiny_gguf.hpp"
#include "tokenizer/unicode.h"

namespace {

using amiom::TokenId;
using amiom::test::tokenizer::cases;
using amiom::test::tokenizer::escape;
using amiom::test::tokenizer::tiny_vocab;
namespace tiny = amiom::test::tokenizer::tiny;

const std::vector<std::string> invalid_utf8 = {
    "\x80",
    "abc\xc3",
    "\xc0\xaf",
    "\xe0\x80\xaf",
    "\xed\xa0\x80",
    "\xf4\x90\x80\x80",
    "\xf8\x88\x80\x80\x80",
    "ok \xff ok",
};

bool valid_utf8(std::string_view s) {
    try {
        for (std::size_t offset = 0; offset < s.size();) {
            amiom::tokenizer_detail::unicode_cpt_from_utf8(s, offset);
        }
        return true;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

std::string stream(const amiom::Tokenizer& t, const std::vector<TokenId>& ids, bool& ok) {
    amiom::Tokenizer::Decoder d(t);
    std::string out;
    ok = true;
    for (const TokenId id : ids) {
        const std::string piece = d.push(id);
        auto copy = d;
        const std::string rest = copy.flush();
        ok = ok && valid_utf8(piece) && (rest.empty() || rest == "\xEF\xBF\xBD");
        out += piece;
    }
    const std::string rest = d.flush();
    ok = ok && valid_utf8(rest);
    return out + rest;
}

std::vector<TokenId> bytes(std::string_view s) {
    std::vector<TokenId> ids;
    for (const char c : s) {
        ids.push_back(tiny::byte(static_cast<unsigned char>(c)));
    }
    return ids;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("tokenizer: join_start follows the pre-tokenizer") {
        CHECK(tiny_vocab().tokenizer().join_start("12345") == 3);
    }

    TEST_CASE("tokenizer: only gpt2 with the joyai-llm pre-tokenizer is accepted") {
        auto g = tiny_vocab();
        CHECK_NOTHROW(g.tokenizer());
        g.values["tokenizer.ggml.pre"] = std::string("deepseek-v3");
        CHECK_THROWS_WITH_AS(
            g.tokenizer(), doctest::Contains("only gpt2 with joyai-llm is supported"), std::runtime_error);
        g = tiny_vocab();
        g.values["tokenizer.ggml.model"] = std::string("llama");
        CHECK_THROWS_AS(g.tokenizer(), std::runtime_error);
        g = tiny_vocab();
        g.values.erase("tokenizer.ggml.merges");
        CHECK_THROWS_AS(g.tokenizer(), std::runtime_error);
    }

    TEST_CASE("tokenizer: inconsistent tables are refused") {
        auto types = std::get<std::vector<std::int32_t>>(tiny_vocab().values["tokenizer.ggml.token_type"]);
        auto g = tiny_vocab();
        types.pop_back();
        g.values["tokenizer.ggml.token_type"] = types;
        CHECK_THROWS_AS(g.tokenizer(), std::runtime_error);
        for (const char* merge : {"ab", "a  b", "x y", "a b"}) {
            CAPTURE(merge);
            g = tiny_vocab();
            auto merges = std::get<std::vector<std::string>>(g.values["tokenizer.ggml.merges"]);
            merges.emplace_back(merge);
            g.values["tokenizer.ggml.merges"] = merges;
            CHECK_THROWS_AS(g.tokenizer(), std::runtime_error);
        }
        g = tiny_vocab();
        g.values["tokenizer.ggml.eos_token_id"] = std::uint32_t{tiny::size};
        CHECK_THROWS_AS(g.tokenizer(), std::runtime_error);
    }

    TEST_CASE("tokenizer: a tiny vocabulary encodes by hand") {
        const auto t = tiny_vocab().tokenizer();
        CHECK(t.vocab_size() == tiny::size);
        CHECK(t.bos() == tiny::bos);
        CHECK(t.eos() == tiny::eos);
        CHECK(t.is_added(tiny::think));
        CHECK(t.is_added(tiny::bos));
        CHECK_FALSE(t.is_added(tiny::abc));
        CHECK(t.find("Ġthe") == tiny::space_the);
        CHECK_FALSE(t.find("the").has_value());
        CHECK(t.token_text(tiny::byte(' ')) == "Ġ");
        CHECK_THROWS_AS(t.token_text(tiny::size), std::out_of_range);

        CHECK(
            t.encode("abc ab<think> the x</s>") == std::vector<TokenId>{
                                                       tiny::abc,
                                                       tiny::byte(' '),
                                                       tiny::ab,
                                                       tiny::think,
                                                       tiny::space_the,
                                                       tiny::byte(' '),
                                                       tiny::byte('x'),
                                                       tiny::eos});
        CHECK(t.encode("<s><s>") == std::vector<TokenId>{tiny::bos, tiny::bos});
        CHECK(t.encode("<s") == std::vector<TokenId>{tiny::byte('<'), tiny::byte('s')});
        CHECK(t.encode("").empty());
        CHECK(t.encode("\xc3\xa9") == std::vector<TokenId>{0xc3, 0xa9});
    }

    TEST_CASE("tokenizer: invalid UTF-8 makes encode and encode_plain throw") {
        const auto t = tiny_vocab().tokenizer();
        for (const auto& bad : invalid_utf8) {
            CAPTURE(escape(bad));
            CHECK_THROWS_AS(t.encode(bad), std::invalid_argument);
            CHECK_THROWS_AS(t.encode_plain(bad), std::invalid_argument);
        }
    }

    TEST_CASE("tokenizer: token types of a tiny vocabulary") {
        using Type = amiom::Tokenizer::TokenType;
        const auto t = tiny_vocab().tokenizer();
        for (TokenId id = 0; id <= tiny::space_the; ++id) {
            CAPTURE(id);
            CHECK(t.token_type(id) == Type::normal);
            CHECK_FALSE(t.is_added(id));
        }
        CHECK(t.token_type(tiny::bos) == Type::control);
        CHECK(t.token_type(tiny::eos) == Type::control);
        CHECK(t.token_type(tiny::think) == Type::user_defined);
        for (const TokenId id : {tiny::bos, tiny::eos, tiny::think}) {
            CHECK(t.is_added(id));
        }
        CHECK_THROWS_AS(t.token_type(tiny::size), std::out_of_range);
        CHECK_THROWS_AS(t.token_type(-1), std::out_of_range);
    }

    TEST_CASE("tokenizer: encode_plain matches no added token") {
        const auto t = tiny_vocab().tokenizer();
        CHECK(
            t.encode_plain("abc<think> the</s>") == std::vector<TokenId>{
                                                        tiny::abc,
                                                        tiny::byte('<'),
                                                        tiny::byte('t'),
                                                        tiny::byte('h'),
                                                        tiny::byte('i'),
                                                        tiny::byte('n'),
                                                        tiny::byte('k'),
                                                        tiny::byte('>'),
                                                        tiny::space_the,
                                                        tiny::byte('<'),
                                                        tiny::byte('/'),
                                                        tiny::byte('s'),
                                                        tiny::byte('>')});
        CHECK(t.encode_plain("<s>") == bytes("<s>"));
        for (const char* text : {"abc ab the x", "", "\xc3\xa9 he", "<s"}) {
            CAPTURE(text);
            CHECK(t.encode_plain(text) == t.encode(text));
        }
    }

    TEST_CASE("decode: byte tokens decode lossily as Python's bytes.decode('utf-8', 'replace')") {
        const auto t = tiny_vocab().tokenizer();
        const std::string fffd = "\xEF\xBF\xBD";
        const std::vector<std::pair<std::string, std::string>> decode_cases = {
            {"a\xe2\x82\xac"
             "b",
             "a\xe2\x82\xac"
             "b"},
            {"\xe2\x82"
             "a",
             fffd + "a"},
            {"\xf0\x9f\x98", fffd},
            {"\xed\xa0\x80", fffd + fffd + fffd},
            {"\xed\x9f\xbf", "\xed\x9f\xbf"},
            {"\xc0\xaf", fffd + fffd},
            {"\xc2", fffd},
            {"\xf4\x90\x80\x80", fffd + fffd + fffd + fffd},
            {"\xf4\x8f\xbf\xbf", "\xf4\x8f\xbf\xbf"},
            {"\x80\x80", fffd + fffd},
            {"\xe0\x80\x80", fffd + fffd + fffd},
            {"\xe0\xa0\x80", "\xe0\xa0\x80"},
            {"\xf0\x80\x80\x80", fffd + fffd + fffd + fffd},
            {"\xf0\x9f\x98\x80", "\xf0\x9f\x98\x80"},
            {"\xf1\x80"
             "x",
             fffd + "x"},
            {"\xff\xfe", fffd + fffd},
            {"\xf5\x80", fffd + fffd},
            {"\xe2\x82\xe2\x82\xac", fffd + "\xe2\x82\xac"},
        };
        for (const auto& [in, expected] : decode_cases) {
            CAPTURE(escape(in));
            CHECK(t.decode(bytes(in)) == expected);
            bool ok = false;
            CHECK(stream(t, bytes(in), ok) == expected);
            CHECK(ok);
        }
    }

    TEST_CASE("decode: added tokens are their text, normal tokens their bytes") {
        const auto t = tiny_vocab().tokenizer();
        CHECK(t.token_bytes(tiny::byte(' ')) == " ");
        CHECK(t.token_bytes(tiny::space_the) == " the");
        CHECK(t.token_bytes(tiny::think) == "<think>");
        const std::vector<TokenId> ids = {tiny::bos, tiny::abc, tiny::space_the, tiny::think, tiny::eos};
        CHECK(t.decode(ids) == "<s>abc the<think></s>");
        CHECK(t.decode(t.encode("x <think>abc the")) == "x <think>abc the");
        CHECK(t.decode(std::vector<TokenId>{}).empty());
    }

    TEST_CASE("decode: the Decoder holds back an incomplete character only") {
        const auto t = tiny_vocab().tokenizer();
        amiom::Tokenizer::Decoder d(t);
        CHECK(d.push(tiny::byte('a')) == "a");
        CHECK(d.push(0xf0).empty());
        CHECK(d.push(0x9f).empty());
        CHECK(d.push(0x98).empty());
        CHECK(d.push(0x80) == "\xf0\x9f\x98\x80");
        CHECK(d.push(0xe2).empty());
        CHECK(
            d.push(tiny::byte('b')) ==
            "\xEF\xBF\xBD"
            "b");
        CHECK(d.push(0xe2).empty());
        CHECK(d.flush() == "\xEF\xBF\xBD");
        CHECK(d.flush().empty());
    }

    TEST_CASE("decode: an ID outside the vocabulary throws") {
        const auto t = tiny_vocab().tokenizer();
        amiom::Tokenizer::Decoder d(t);
        for (const TokenId bad : {-1, tiny::size}) {
            CAPTURE(bad);
            CHECK_THROWS_AS(t.decode(std::vector<TokenId>{tiny::abc, bad}), std::out_of_range);
            CHECK_THROWS_AS(d.push(bad), std::out_of_range);
            CHECK_THROWS_AS(t.token_bytes(bad), std::out_of_range);
            CHECK_THROWS_AS(t.is_added(bad), std::out_of_range);
        }
    }

    TEST_CASE("concurrency: 8 threads share one Tokenizer and agree on encode/decode round-trip") {
        const auto t = tiny_vocab().tokenizer();
        const auto& all = cases().encode;
        const std::size_t sample = std::min<std::size_t>(all.size(), 500);
        std::vector<std::vector<TokenId>> single;
        single.reserve(sample);
        for (std::size_t i = 0; i < sample; ++i) {
            single.push_back(t.encode(all[i].text));
        }
        std::vector<std::size_t> mismatches(8);
        std::vector<std::thread> threads;
        threads.reserve(mismatches.size());
        for (std::size_t k = 0; k < mismatches.size(); ++k) {
            threads.emplace_back([&, k] {
                for (std::size_t i = 0; i < sample; ++i) {
                    const auto ids = t.encode(all[i].text);
                    if (ids != single[i] || t.decode(ids) != all[i].text) {
                        ++mismatches[k];
                    }
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        CHECK(mismatches == std::vector<std::size_t>(8, 0));
    }
}
