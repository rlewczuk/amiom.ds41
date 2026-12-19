// SPDX-License-Identifier: Apache-2.0

// DeepSeek's five tests/ pairs (committed unchanged in test/data/chat/deepseek/encoding/) through the port.

#include <doctest/doctest.h>

#include <string>

#include "cases.hpp"
#include "chat/deepseek/encode.hpp"

namespace {

using namespace amiom::test::chat;

}  // namespace

// The suites stand outside the anonymous namespace: cppcheck 2.13 fails to parse a TEST_SUITE inside one.
TEST_SUITE("golden") {
    TEST_CASE("DeepSeek's test pairs") {
        const std::string dir = AMIOM_SOURCE_DIR "/test/data/chat/deepseek/encoding/";
        for (int n = 1; n <= 5; ++n) {
            CAPTURE(n);
            const auto input =
                amiom::chat::ordered_json::parse(read_file(dir + "test_input_" + std::to_string(n) + ".json"));
            const Case c = load_case(input);
            const auto parts =
                amiom::chat::deepseek::detail::encode_messages(c.messages, c.mode, c.effort, c.drop_thinking);
            check_case(parts, read_file(dir + "test_output_" + std::to_string(n) + ".txt"));
        }
    }
}
