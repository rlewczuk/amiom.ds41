// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

#include "chat/grammar_check.hpp"
#include "amiom/chat/output_constraint.hpp"
#include "amiom/grammar/grammar.hpp"

// DeepSeek's output grammars on the neutral test side (chat/grammar_check.hpp).
namespace amiom::test::chat {

// The compiled DeepSeek grammar of the constraint. A GrammarError fails the test case, naming the offset and the text.
amiom::grammar::Matcher matcher_for(const amiom::chat::OutputConstraint& constraint);

// "" when the output (split on encoding.py's specials, cases.hpp `split`) is accepted item by item and ends
// accepting; else which item was refused, or "not accepting".
std::string refusal(amiom::grammar::Matcher m, const std::string& output);
inline bool accepts(const amiom::chat::OutputConstraint& c, const std::string& output) {
    return refusal(matcher_for(c), output).empty();
}

}  // namespace amiom::test::chat
