// SPDX-License-Identifier: Apache-2.0

// DeepSeek's format defaults and deepseek-recipe tool texts.

#include <doctest/doctest.h>

#include <optional>
#include <string>

#include "amiom/chat/format.hpp"

// The suites stand outside the anonymous namespace: cppcheck 2.13 fails to parse a TEST_SUITE inside one.
TEST_SUITE("deepseek_format") {
    TEST_CASE("defaults: the server's built-in sampling values, no top_k") {
        const amiom::chat::FormatDefaults& d = amiom::chat::defaults();
        CHECK(d.thinking.temperature == 1.0);
        CHECK(d.thinking.top_p == 0.95);
        CHECK(d.thinking.top_k == std::nullopt);
        CHECK(d.thinking.presence_penalty == 0.0);
        CHECK(d.chat.temperature == 1.0);
        CHECK(d.chat.top_p == 1.0);
        CHECK(d.chat.top_k == std::nullopt);
        CHECK(d.chat.presence_penalty == 0.0);
    }

    TEST_CASE("tool: a custom apply_patch gets deepseek-recipe's texts, every other tool stays as given") {
        using amiom::chat::ordered_json;
        const ordered_json patch{{"name", "apply_patch"}, {"parameters", {{"type", "object"}}}};
        const ordered_json custom = amiom::chat::tool(patch, true);
        CHECK(custom.at("name") == "apply_patch");
        CHECK(custom.at("description").get<std::string>().starts_with("Use the `apply_patch` tool to edit files.\n"));
        CHECK(custom.at("parameters").at("additionalProperties") == false);
        CHECK(amiom::chat::tool(patch, false) == patch);
        const ordered_json other{{"name", "shell"}, {"description", "d"}};
        CHECK(amiom::chat::tool(other, true) == other);
    }

    TEST_CASE("render rejects raw <｜deepseek_image｜> in text fields but allows image blocks") {
        using namespace amiom::chat;
        {
            Chat c;
            c.messages.push_back({Role::user, {Block{Block::Kind::text, "bad <｜deepseek_image｜> text"}}});
            CHECK_THROWS_AS(render(c), RenderError);
        }
        {
            Chat c;
            c.messages.push_back({Role::user, {Block{Block::Kind::text, "hi"}}});
            Message a{Role::assistant, {Block{Block::Kind::text, "ok"}}};
            a.reasoning = "think <｜deepseek_image｜> here";
            c.messages.push_back(std::move(a));
            CHECK_THROWS_AS(render(c), RenderError);
        }
        {
            Chat c;
            c.messages.push_back({Role::user, {Block{Block::Kind::image, {}}}});
            const Rendered r = render(c);
            CHECK(!std::get<amiom::protocol::Parts>(r.prompt).parts.empty());
        }
    }
}
