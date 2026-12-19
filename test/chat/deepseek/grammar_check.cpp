// SPDX-License-Identifier: Apache-2.0

#include "grammar_check.hpp"

#include "cases.hpp"
#include "amiom/chat/format.hpp"

namespace amiom::test::chat {

amiom::grammar::Matcher matcher_for(const amiom::chat::OutputConstraint& constraint) {
    return matcher_for(&amiom::chat::output_grammar, constraint);
}

std::string refusal(amiom::grammar::Matcher m, const std::string& output) {
    return refusal(std::move(m), split(output));
}

}  // namespace amiom::test::chat
