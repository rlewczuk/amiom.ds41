// SPDX-License-Identifier: Apache-2.0

#include "parser_stream.hpp"

#include "amiom/chat/output_parser.hpp"

namespace amiom::test::chat {

Run run(
    const amiom::chat::ParserOptions& options, const std::vector<amiom::protocol::TokenEvent>& tokens, bool length) {
    amiom::chat::OutputParser parser(options);
    return run(parser, tokens, length);
}

}  // namespace amiom::test::chat
