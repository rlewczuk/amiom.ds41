// SPDX-License-Identifier: Apache-2.0

#pragma once

// A GGUF v3 writer for tokenizer headers (no tensors), and a tiny byte-level
// vocabulary written with it, for host tests that need no model file.

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "amiom/loader/gguf.hpp"
#include "amiom/tokenizer.hpp"
#include "gguf_writer.hpp"
#include "temp_dir.hpp"
#include "tokenizer/unicode.h"

namespace amiom::test::tokenizer {

class TinyGguf {
public:
    using Value = std::variant<std::string, std::uint32_t, std::vector<std::string>, std::vector<std::int32_t>>;

    std::map<std::string, Value> values;

    // Writes the header under amiom::test::TempDir, reads it back, and cleans up.
    amiom::gguf::Reader read() const {
        const TempDir dir;
        const auto path = dir.root() / "tokenizer.gguf";
        GgufWriter w;
        for (const auto& [key, value] : values) {
            if (const auto* s = std::get_if<std::string>(&value)) {
                w.add_string(key, *s);
            } else if (const auto* u = std::get_if<std::uint32_t>(&value)) {
                w.add_u32(key, *u);
            } else if (const auto* ss = std::get_if<std::vector<std::string>>(&value)) {
                w.add_array_string(key, *ss);
            } else {
                const auto& is = std::get<std::vector<std::int32_t>>(value);
                w.add_array_i32(key, is);
            }
        }
        w.write(path);
        return amiom::gguf::Reader(path);
    }

    amiom::Tokenizer tokenizer() const { return amiom::Tokenizer(read()); }
};

// IDs 0-255: the GPT-2 byte tokens in byte order. Then "ab", "abc", "Ġt",
// "he", "Ġthe"; then the added tokens <s> (BOS, CONTROL), </s> (EOS, CONTROL) and
// <think> (USER_DEFINED).
namespace tiny {
inline constexpr TokenId ab = 256;
inline constexpr TokenId abc = 257;
inline constexpr TokenId space_t = 258;
inline constexpr TokenId he = 259;
inline constexpr TokenId space_the = 260;
inline constexpr TokenId bos = 261;
inline constexpr TokenId eos = 262;
inline constexpr TokenId think = 263;
inline constexpr TokenId size = 264;
inline TokenId byte(unsigned char b) { return b; }
}  // namespace tiny

inline TinyGguf tiny_vocab() {
    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    for (int b = 0; b < 256; ++b) {
        tokens.push_back(amiom::tokenizer_detail::unicode_byte_to_utf8(static_cast<std::uint8_t>(b)));
        types.push_back(1);
    }
    for (const char* t : {"ab", "abc", "Ġt", "he", "Ġthe"}) {
        tokens.emplace_back(t);
        types.push_back(1);
    }
    for (const auto& [t, type] : {std::pair{"<s>", 3}, {"</s>", 3}, {"<think>", 4}}) {
        tokens.emplace_back(t);
        types.push_back(type);
    }
    TinyGguf g;
    g.values["tokenizer.ggml.model"] = std::string("gpt2");
    g.values["tokenizer.ggml.pre"] = std::string("joyai-llm");
    g.values["tokenizer.ggml.tokens"] = tokens;
    g.values["tokenizer.ggml.token_type"] = types;
    g.values["tokenizer.ggml.merges"] = std::vector<std::string>{"a b", "ab c", "Ġ t", "h e", "Ġt he"};
    g.values["tokenizer.ggml.bos_token_id"] = std::uint32_t{tiny::bos};
    g.values["tokenizer.ggml.eos_token_id"] = std::uint32_t{tiny::eos};
    return g;
}

}  // namespace amiom::test::tokenizer
