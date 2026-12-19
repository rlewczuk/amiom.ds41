// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <utility>
#include <vector>

#include "amiom/chat/output_constraint.hpp"
#include "amiom/grammar/grammar.hpp"
#include "amiom/protocol/request.hpp"

// The output grammars' test side: a format's output grammar text compiled by amiom_grammar on a ByteCodec-shaped
// test vocabulary (test/grammar/vocab.hpp), and outputs fed to it item by item.
namespace amiom::test::chat {

// OutputConstraint shapes: clang's -Wmissing-designated-field-initializers (in -Wextra) refuses designated
// initializers that leave fields out, so the tests build constraints with these and set further members.
inline amiom::chat::OutputConstraint json_content(amiom::chat::ordered_json schema) {
    amiom::chat::OutputConstraint c;
    c.json = std::move(schema);
    return c;
}
inline amiom::chat::OutputConstraint with_calls(
    amiom::chat::OutputConstraint::Calls calls, std::vector<amiom::chat::ConstraintTool> tools = {}) {
    amiom::chat::OutputConstraint c;
    c.calls = calls;
    c.tools = std::move(tools);
    return c;
}
inline amiom::chat::OutputConstraint with_reasoning(amiom::chat::OutputConstraint c) {
    c.reasoning = true;
    return c;
}

// The oracles' constraint JSON: reasoning, json, calls none|optional|required, tools [{name, parameters}],
// first_tool, single_invoke.
amiom::chat::OutputConstraint constraint_of(const amiom::chat::ordered_json& j);

// DeepSeek's ByteCodec-shaped test vocabulary (test/grammar/vocab.hpp byte_tokens, EOS byte_eos), the default below.
const amiom::grammar::Vocabulary& byte_vocabulary();

// The compiled grammar on the vocabulary. A GrammarError fails the test case, naming the offset and the text.
amiom::grammar::Matcher matcher_for_text(
    const std::string& grammar, const amiom::grammar::Vocabulary& vocabulary = byte_vocabulary());
amiom::grammar::Matcher matcher_for(
    std::string (*output_grammar)(const amiom::chat::OutputConstraint&),
    const amiom::chat::OutputConstraint& constraint,
    const amiom::grammar::Vocabulary& vocabulary = byte_vocabulary());

// "" when the parts are accepted item by item and the matcher ends accepting; else which item was refused, or
// "not accepting".
std::string refusal(amiom::grammar::Matcher m, const amiom::protocol::Parts& output);

}  // namespace amiom::test::chat
