// SPDX-License-Identifier: Apache-2.0

// Comprehensive 1214 prompt/tool/DSML protocol-gate, additive Protocol 6 telemetry,
// and device-run exit-code supervision regression suite (host_server_1214_parity, LABEL host).

#include <doctest/doctest.h>

#include <sys/stat.h>

#include <chrono>
#include <fstream>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "amiom/chat/chat.hpp"
#include "amiom/chat/format.hpp"
#include "amiom/chat/output_parser.hpp"
#include "amiom/protocol/event.hpp"
#include "e2e_helpers.hpp"
#include "fake_scripts.hpp"
#include "run_fixture.hpp"
#include "sse.hpp"
#include "temp_dir.hpp"

namespace {

using namespace std::chrono_literals;
using amiom::test::TempDir;
using amiom::test::server::call;
using amiom::test::server::cat;
using amiom::test::server::check_error;
using amiom::test::server::close_calls;
using amiom::test::server::DSML;
using amiom::test::server::EOS;
using amiom::test::server::InProcess;
using amiom::test::server::open_calls;
using amiom::test::server::parse_sse;
using amiom::test::server::request;
using amiom::test::server::roundtrip;
using amiom::test::server::script;
using amiom::test::server::wait_healthy;
using nlohmann::json;

json ascii_byte_or_utf8_tokens(std::string_view s) {
    json out = json::array();
    std::size_t i = 0;
    while (i < s.size()) {
        const auto b = static_cast<unsigned char>(s[i]);
        std::size_t len = 1;
        if ((b & 0xE0) == 0xC0) {
            len = 2;
        } else if ((b & 0xF0) == 0xE0) {
            len = 3;
        } else if ((b & 0xF8) == 0xF0) {
            len = 4;
        }
        out.push_back(std::string(s.substr(i, len)));
        i += len;
    }
    return out;
}

std::string join_prompt_text(const json& prompt_parts) {
    std::string out;
    for (const auto& p : prompt_parts) {
        if (p.is_string()) {
            out += p.get<std::string>();
        } else if (p.is_object() && p.contains("special")) {
            out += p["special"].get<std::string>();
        }
    }
    return out;
}

std::string write_executable(const TempDir& dir, const std::string& name, const std::string& body) {
    const std::string p = dir.path(name);
    std::ofstream out(p);
    out << body;
    out.close();
    REQUIRE(::chmod(p.c_str(), 0755) == 0);
    return p;
}

}  // namespace

TEST_SUITE("1214_parity") {
    TEST_CASE("byte-boundary UTF-8 and DSML/think splitting in streaming and non-streaming") {
        // Part A: raw 1-byte UTF-8 + DSML/<think>/</think> splitting directly at OutputParser + wire::dump seam.
        {
            using namespace amiom::chat;
            using amiom::protocol::TokenEvent;
            auto raw_bytes = [](std::string_view s) {
                std::vector<TokenEvent> out;
                for (char c : s) {
                    out.push_back(TokenEvent{"", 1, std::string(1, c), 0.0, false});
                }
                return out;
            };
            std::vector<TokenEvent> stream;
            auto append = [&](const std::vector<TokenEvent>& v) { stream.insert(stream.end(), v.begin(), v.end()); };
            append(raw_bytes("思考🚀"));
            stream.push_back(TokenEvent{"", 2, "</think>", 0.0, true});
            append(raw_bytes("你好世界🌍\n\n<"));
            stream.push_back(TokenEvent{"", 3, "｜DSML｜", 0.0, true});
            append(raw_bytes(" calls>\n<"));
            stream.push_back(TokenEvent{"", 3, "｜DSML｜", 0.0, true});
            append(raw_bytes(" invoke name=\"search\">\n<"));
            stream.push_back(TokenEvent{"", 3, "｜DSML｜", 0.0, true});
            append(raw_bytes(" parameter name=\"query\" string=\"true\">北京🎉</"));
            stream.push_back(TokenEvent{"", 3, "｜DSML｜", 0.0, true});
            append(raw_bytes(" parameter>\n</"));
            stream.push_back(TokenEvent{"", 3, "｜DSML｜", 0.0, true});
            append(raw_bytes(" invoke>\n</"));
            stream.push_back(TokenEvent{"", 3, "｜DSML｜", 0.0, true});
            append(raw_bytes(" calls>"));
            stream.push_back(TokenEvent{"", 4, "<｜end▁of▁sentence｜>", 0.0, true});

            OutputParser parser({{Start::Kind::reasoning, {}}});
            std::string reasoning, content, args;
            for (const auto& t : stream) {
                std::vector<OutputEvent> step;
                parser.push(t, step);
                for (const auto& ev : step) {
                    if (const auto* d = std::get_if<ReasoningDelta>(&ev)) {
                        CHECK(
                            json(d->text).dump(-1, ' ', false, json::error_handler_t::replace).find("\xEF\xBF\xBD") ==
                            std::string::npos);
                        reasoning += d->text;
                    } else if (const auto* d = std::get_if<ContentDelta>(&ev)) {
                        CHECK(
                            json(d->text).dump(-1, ' ', false, json::error_handler_t::replace).find("\xEF\xBF\xBD") ==
                            std::string::npos);
                        content += d->text;
                    } else if (const auto* d = std::get_if<ArgsDelta>(&ev)) {
                        CHECK(
                            json(d->text).dump(-1, ' ', false, json::error_handler_t::replace).find("\xEF\xBF\xBD") ==
                            std::string::npos);
                        args += d->text;
                    }
                }
            }
            std::vector<OutputEvent> tail;
            parser.finish(false, tail);
            CHECK(reasoning == "思考🚀");
            CHECK(content == "你好世界🌍");
            CHECK(json::parse(args) == json{{"query", "北京🎉"}});
        }

        // Part B: end-to-end streaming SSE and non-streaming HTTP with 1-char UTF-8 + 1-byte DSML splits.
        const json think_end = {{"special", "</think>"}};
        const json tokens = cat(
            {ascii_byte_or_utf8_tokens("思考🚀"),
             json::array({think_end}),
             ascii_byte_or_utf8_tokens("你好世界🌍"),
             ascii_byte_or_utf8_tokens("\n\n<"),
             json::array({DSML}),
             ascii_byte_or_utf8_tokens(" calls>\n<"),
             json::array({DSML}),
             ascii_byte_or_utf8_tokens(" invoke name=\"search\">\n<"),
             json::array({DSML}),
             ascii_byte_or_utf8_tokens(" parameter name=\"query\" string=\"true\">"),
             ascii_byte_or_utf8_tokens("北京🎉"),
             ascii_byte_or_utf8_tokens("</"),
             json::array({DSML}),
             ascii_byte_or_utf8_tokens(" parameter>\n</"),
             json::array({DSML}),
             ascii_byte_or_utf8_tokens(" invoke>\n</"),
             json::array({DSML}),
             ascii_byte_or_utf8_tokens(" calls>"),
             json::array({EOS})});

        InProcess s({}, {script({{"rules", {{{"tokens", tokens}}}}})}, /*transcript=*/false);
        wait_healthy(s.port());

        const json tools = json::array(
            {{{"type", "function"},
              {"function",
               {{"name", "search"},
                {"parameters",
                 {{"type", "object"}, {"properties", {{"query", {{"type", "string"}}}}}, {"required", {"query"}}}}}}}});

        // Non-streaming
        {
            const json req = {
                {"model", "deepseek-v4.1-flash"},
                {"messages", {{{"role", "user"}, {"content", "go"}}}},
                {"tools", tools},
                {"stream", false}};
            const auto r = roundtrip(s.port(), request("POST", "/v1/chat/completions", req.dump()));
            REQUIRE(r.status == 200);
            CHECK(r.body.find("\xEF\xBF\xBD") == std::string::npos);
            const json j = json::parse(r.body);
            const json& msg = j.at("choices").at(0).at("message");
            CHECK(msg.at("reasoning_content") == "思考🚀");
            CHECK(msg.at("content") == "你好世界🌍");
            REQUIRE(msg.at("tool_calls").size() == 1);
            CHECK(msg.at("tool_calls").at(0).at("function").at("name") == "search");
            CHECK(
                json::parse(msg.at("tool_calls").at(0).at("function").at("arguments").get<std::string>()) ==
                json{{"query", "北京🎉"}});
        }

        // Streaming SSE
        {
            const json req = {
                {"model", "deepseek-v4.1-flash"},
                {"messages", {{{"role", "user"}, {"content", "go"}}}},
                {"tools", tools},
                {"stream", true}};
            const auto r = roundtrip(s.port(), request("POST", "/v1/chat/completions", req.dump()));
            REQUIRE(r.status == 200);
            CHECK(r.body.find("\xEF\xBF\xBD") == std::string::npos);
            const auto sse = parse_sse(r.body);
            REQUIRE(sse.problem.empty());
            std::string reasoning, content, args;
            for (const std::string& d : sse.data()) {
                if (d == "[DONE]") {
                    break;
                }
                const json c = json::parse(d);
                if (c.at("choices").empty()) {
                    continue;
                }
                const json& delta = c.at("choices").at(0).at("delta");
                if (delta.contains("reasoning_content") && delta["reasoning_content"].is_string()) {
                    reasoning += delta["reasoning_content"].get<std::string>();
                }
                if (delta.contains("content") && delta["content"].is_string()) {
                    content += delta["content"].get<std::string>();
                }
                if (delta.contains("tool_calls")) {
                    for (const auto& tc : delta["tool_calls"]) {
                        if (tc.contains("function") && tc["function"].contains("arguments")) {
                            args += tc["function"]["arguments"].get<std::string>();
                        }
                    }
                }
            }
            CHECK(reasoning == "思考🚀");
            CHECK(content == "你好世界🌍");
            CHECK(json::parse(args) == json{{"query", "北京🎉"}});
        }
    }

    TEST_CASE("literal control/role/DSML markers stay plain text and raw image placeholder returns HTTP 400") {
        InProcess s({}, {script({{"rules", {{{"tokens", json::array({"ok", EOS})}}}}})});
        wait_healthy(s.port());

        const std::string literal_markers =
            "code: <｜User｜> <｜Assistant｜> <｜System｜> <｜begin▁of▁sentence｜> "
            "<｜end▁of▁sentence｜> <think> </think> <｜DSML｜ calls>";

        // Literal markers inside user message and tool result remain plain text parts (never special).
        {
            const json req = {
                {"model", "deepseek-v4.1-flash"},
                {"messages",
                 {{{"role", "user"}, {"content", literal_markers}},
                  {{"role", "assistant"},
                   {"content", ""},
                   {"tool_calls",
                    {{{"id", "c1"}, {"type", "function"}, {"function", {{"name", "run"}, {"arguments", "{}"}}}}}}},
                  {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", literal_markers}}}}};
            const auto r = roundtrip(s.port(), request("POST", "/v1/chat/completions", req.dump()));
            REQUIRE(r.status == 200);
            const auto gens = s.sent("generate");
            REQUIRE(!gens.empty());
            const json& parts = gens.back().at("parts");
            int plain_hits = 0;
            for (const auto& part : parts) {
                if (part.is_string() && part.get<std::string>().find(literal_markers) != std::string::npos) {
                    ++plain_hits;
                }
            }
            CHECK(plain_hits == 2);
        }

        // Raw <｜deepseek_image｜> in Chat Completions text/reasoning/tool_result -> HTTP 400 invalid_value.
        {
            const json req = {
                {"model", "deepseek-v4.1-flash"},
                {"messages", {{{"role", "user"}, {"content", "see <｜deepseek_image｜> now"}}}}};
            check_error(
                roundtrip(s.port(), request("POST", "/v1/chat/completions", req.dump())),
                400,
                "invalid_request_error",
                "invalid_value",
                "messages[0].content");
        }
        {
            const json req = {
                {"model", "deepseek-v4.1-flash"},
                {"messages",
                 {{{"role", "user"}, {"content", "hi"}},
                  {{"role", "assistant"}, {"content", "ok"}, {"reasoning_content", "bad <｜deepseek_image｜>"}},
                  {{"role", "user"}, {"content", "next"}}}}};
            check_error(
                roundtrip(s.port(), request("POST", "/v1/chat/completions", req.dump())),
                400,
                "invalid_request_error",
                "invalid_value",
                "messages[1].reasoning");
        }
        // Raw <｜deepseek_image｜> in Responses -> HTTP 400 invalid_value (param mapped to "input").
        {
            const json req = {{"model", "deepseek-v4.1-flash"}, {"input", "pic <｜deepseek_image｜>"}};
            check_error(
                roundtrip(s.port(), request("POST", "/v1/responses", req.dump())),
                400,
                "invalid_request_error",
                "invalid_value",
                "input");
        }
    }

    TEST_CASE(
        "thinking effort mapping, integer 1..100, chat omission, prefix:true, mid-thread system, empty reasoning") {
        InProcess s({}, {script({{"rules", {{{"tokens", json::array({{{"special", "</think>"}}, "done", EOS})}}}}})});
        wait_healthy(s.port());

        struct Row {
            json effort;
            std::optional<int> expected;
        };
        const std::vector<Row> rows{
            {"minimal", 50},
            {"low", 50},
            {"medium", 75},
            {"high", 75},
            {"xhigh", 75},
            {"max", 100},
            {"ultra", 100},
            {1, 1},
            {42, 42},
            {100, 100},
            {"none", std::nullopt},
        };
        for (const auto& row : rows) {
            CAPTURE(row.effort);
            const json req = {
                {"model", "deepseek-v4.1-flash"},
                {"messages", {{{"role", "user"}, {"content", "hi"}}}},
                {"reasoning_effort", row.effort}};
            const auto r = roundtrip(s.port(), request("POST", "/v1/chat/completions", req.dump()));
            REQUIRE(r.status == 200);
            const std::string prompt = join_prompt_text(s.sent("generate").back().at("parts"));
            if (row.expected) {
                CHECK(prompt.find("Reasoning Effort: " + std::to_string(*row.expected) + " ") != std::string::npos);
            } else {
                CHECK(prompt.find("Reasoning Effort:") == std::string::npos);
            }
        }

        // Assistant prefix:true (open prefix) vs closed assistant turn, plus mid-thread system instruction.
        {
            const json req = {
                {"model", "deepseek-v4.1-flash"},
                {"thinking", {{"type", "disabled"}}},
                {"messages",
                 {{{"role", "user"}, {"content", "u1"}},
                  {{"role", "system"}, {"content", "mid-system"}},
                  {{"role", "assistant"}, {"content", "partial "}, {"prefix", true}}}}};
            const auto r = roundtrip(s.port(), request("POST", "/v1/chat/completions", req.dump()));
            REQUIRE(r.status == 200);
            const std::string prompt = join_prompt_text(s.sent("generate").back().at("parts"));
            CHECK(prompt.find("<｜System｜>mid-system") != std::string::npos);
            CHECK(prompt.ends_with("partial "));
        }

        // Empty reasoning round-trip in /v1/responses (<think></think>...).
        {
            const json req = {{"model", "deepseek-v4.1-flash"}, {"input", "hello"}, {"reasoning", {{"effort", 60}}}};
            const auto r = roundtrip(s.port(), request("POST", "/v1/responses", req.dump()));
            REQUIRE(r.status == 200);
            const json resp = json::parse(r.body);
            CHECK(resp.at("reasoning").at("effort") == 60);
            REQUIRE(resp.at("output").size() >= 2);
            CHECK(resp.at("output").at(0).at("type") == "reasoning");
            CHECK(resp.at("output").at(0).at("content").empty());
            CHECK(resp.at("output").at(1).at("type") == "message");
            // Feed back empty reasoning item + message item + next user turn with a tool declared
            // so drop_thinking is false and the empty reasoning turn renders <think></think>....
            json next_input = json::array();
            next_input.push_back({{"role", "user"}, {"content", "hello"}});
            for (const auto& item : resp.at("output")) {
                next_input.push_back(item);
            }
            next_input.push_back({{"role", "user"}, {"content", "follow-up"}});
            const json req2 = {
                {"model", "deepseek-v4.1-flash"},
                {"tools",
                 json::array(
                     {{{"type", "function"},
                       {"name", "noop"},
                       {"parameters", {{"type", "object"}, {"properties", json::object()}}}}})},
                {"input", next_input}};
            const auto r2 = roundtrip(s.port(), request("POST", "/v1/responses", req2.dump()));
            REQUIRE(r2.status == 200);
            const std::string prompt2 = join_prompt_text(s.sent("generate").back().at("parts"));
            CHECK(prompt2.find("<think></think>done<｜end▁of▁sentence｜>") != std::string::npos);
        }
    }

    TEST_CASE("reverse tool-result re-ordering, duplicate tool names, nested JSON, non-ASCII, and length truncation") {
        // Test 1: reverse tool-result completion re-ordered to original call order, duplicate tool names with distinct
        // IDs, nested JSON strings, and non-ASCII arguments.
        {
            InProcess s({}, {script({{"rules", {{{"tokens", json::array({"final", EOS})}}}}})});
            wait_healthy(s.port());
            const json req = {
                {"model", "deepseek-v4.1-flash"},
                {"thinking", {{"type", "disabled"}}},
                {"messages",
                 {{{"role", "user"}, {"content", "run two"}},
                  {{"role", "assistant"},
                   {"content", ""},
                   {"tool_calls",
                    {{{"id", "call_first"},
                      {"type", "function"},
                      {"function", {{"name", "lookup"}, {"arguments", R"({"q":"東京","meta":"{\"k\":1}"})"}}}},
                     {{"id", "call_second"},
                      {"type", "function"},
                      {"function", {{"name", "lookup"}, {"arguments", R"({"q":"パリ","meta":"{\"k\":2}"})"}}}}}}},
                  // Results arrive in REVERSE order: call_second before call_first.
                  {{"role", "tool"}, {"tool_call_id", "call_second"}, {"content", "RESULT_SECOND"}},
                  {{"role", "tool"}, {"tool_call_id", "call_first"}, {"content", "RESULT_FIRST"}}}}};
            const auto r = roundtrip(s.port(), request("POST", "/v1/chat/completions", req.dump()));
            REQUIRE(r.status == 200);
            const std::string prompt = join_prompt_text(s.sent("generate").back().at("parts"));
            const auto p1 = prompt.find("<tool_result>RESULT_FIRST</tool_result>");
            const auto p2 = prompt.find("<tool_result>RESULT_SECOND</tool_result>");
            REQUIRE(p1 != std::string::npos);
            REQUIRE(p2 != std::string::npos);
            CHECK(p1 < p2);
            CHECK(prompt.find("東京") != std::string::npos);
            CHECK(prompt.find("パリ") != std::string::npos);
        }

        // Test 2: uncommitted tool call truncated by length is omitted in Chat Completions and marked incomplete in
        // Responses.
        {
            const json truncated = cat(
                {json::array({{{"special", "</think>"}}}),
                 open_calls(),
                 json::array(
                     {"<",
                      DSML,
                      " invoke name=\"lookup\">\n<",
                      DSML,
                      " parameter name=\"q\" string=\"true\">",
                      "part1",
                      "part2",
                      "part3"})});
            InProcess s(
                {},
                {script({{"rules", {{{"tokens", truncated}}}}})},
                /*transcript=*/false);
            wait_healthy(s.port());
            const json tools = json::array(
                {{{"type", "function"},
                  {"function",
                   {{"name", "lookup"},
                    {"parameters", {{"type", "object"}, {"properties", {{"q", {{"type", "string"}}}}}}}}}}});
            // Chat Completions: omits uncommitted call, finish_reason == "length".
            {
                const json req = {
                    {"model", "deepseek-v4.1-flash"},
                    {"messages", {{{"role", "user"}, {"content", "go"}}}},
                    {"tools", tools},
                    {"max_tokens", 8}};
                const auto r = roundtrip(s.port(), request("POST", "/v1/chat/completions", req.dump()));
                REQUIRE(r.status == 200);
                const json j = json::parse(r.body);
                CHECK(j.at("choices").at(0).at("finish_reason") == "length");
                const json& msg = j.at("choices").at(0).at("message");
                CHECK((!msg.contains("tool_calls") || msg["tool_calls"].is_null() || msg["tool_calls"].empty()));
            }
            // Responses: marks uncommitted function_call item status == "incomplete".
            {
                const json req = {
                    {"model", "deepseek-v4.1-flash"},
                    {"input", "go"},
                    {"tools",
                     {{{"type", "function"},
                       {"name", "lookup"},
                       {"parameters", {{"type", "object"}, {"properties", {{"q", {{"type", "string"}}}}}}}}}},
                    {"max_output_tokens", 8}};
                const auto r = roundtrip(s.port(), request("POST", "/v1/responses", req.dump()));
                REQUIRE(r.status == 200);
                const json j = json::parse(r.body);
                CHECK(j.at("status") == "incomplete");
                bool found_incomplete_call = false;
                for (const auto& item : j.at("output")) {
                    if (item.value("type", "") == "function_call") {
                        CHECK(item.at("status") == "incomplete");
                        found_incomplete_call = true;
                    }
                }
                CHECK(found_incomplete_call);
            }
        }
    }

    TEST_CASE("post-restore parity in both chat and thinking modes with zero render_mismatch") {
        const json reply_chat =
            cat({json::array({"ans1"}), open_calls(), call("lookup", "q", "v1"), close_calls(), {EOS}});
        const json reply_think = cat(
            {json::array({"plan", {{"special", "</think>"}}, "ans2"}),
             open_calls(),
             call("lookup", "q", "v2"),
             close_calls(),
             {EOS}});
        InProcess s(
            {"log.cache=all"},
            {"prompt_cache.host.mib=64",
             script(
                 {{"rules",
                   {{{"when", {{"contains", "res1"}}},
                     {"prompt_tokens", 40},
                     {"cache", {{"matched_tokens", 25}, {"cached_tokens", 25}, {"tier", "host"}, {"restore_ms", 1.0}}},
                     {"tokens", json::array({"ok1", EOS})}},
                    {{"when", {{"contains", "turn 1 chat"}}}, {"tokens", reply_chat}},
                    {{"when", {{"contains", "res2"}}},
                     {"prompt_tokens", 50},
                     {"cache", {{"matched_tokens", 30}, {"cached_tokens", 30}, {"tier", "host"}, {"restore_ms", 1.0}}},
                     {"tokens", json::array({"plan2", {{"special", "</think>"}}, "ok2", EOS})}},
                    {{"when", {{"contains", "turn 1 think"}}}, {"tokens", reply_think}}}}})},
            /*transcript=*/false);
        wait_healthy(s.port());

        const json tools = json::array(
            {{{"type", "function"},
              {"function",
               {{"name", "lookup"},
                {"parameters", {{"type", "object"}, {"properties", {{"q", {{"type", "string"}}}}}}}}}}});

        // Chat mode: turn 1 -> turn 2 bound to same cache entry.
        {
            const json req1 = {
                {"model", "deepseek-v4.1-flash"},
                {"thinking", {{"type", "disabled"}}},
                {"tools", tools},
                {"messages", {{{"role", "user"}, {"content", "turn 1 chat"}}}}};
            const auto r1 = roundtrip(
                s.port(), request("POST", "/v1/chat/completions", req1.dump(), "X-Ttiom-Cache-Entry: chat-conv\r\n"));
            REQUIRE(r1.status == 200);
            const json j1 = json::parse(r1.body);
            const json& m1 = j1.at("choices").at(0).at("message");
            REQUIRE(m1.at("tool_calls").size() == 1);
            const std::string cid = m1.at("tool_calls").at(0).at("id").get<std::string>();

            const json req2 = {
                {"model", "deepseek-v4.1-flash"},
                {"thinking", {{"type", "disabled"}}},
                {"tools", tools},
                {"messages",
                 {{{"role", "user"}, {"content", "turn 1 chat"}},
                  {{"role", "assistant"}, {"content", m1.at("content")}, {"tool_calls", m1.at("tool_calls")}},
                  {{"role", "tool"}, {"tool_call_id", cid}, {"content", "res1"}}}}};
            const auto r2 = roundtrip(
                s.port(), request("POST", "/v1/chat/completions", req2.dump(), "X-Ttiom-Cache-Entry: chat-conv\r\n"));
            REQUIRE(r2.status == 200);
            const json j2 = json::parse(r2.body);
            CHECK(j2.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>() > 0);
        }

        // Thinking mode: turn 1 -> turn 2 bound to same cache entry.
        {
            const json req1 = {
                {"model", "deepseek-v4.1-flash"},
                {"reasoning_effort", "high"},
                {"tools", tools},
                {"messages", {{{"role", "user"}, {"content", "turn 1 think"}}}}};
            const auto r1 = roundtrip(
                s.port(), request("POST", "/v1/chat/completions", req1.dump(), "X-Ttiom-Cache-Entry: think-conv\r\n"));
            REQUIRE(r1.status == 200);
            const json j1 = json::parse(r1.body);
            const json& m1 = j1.at("choices").at(0).at("message");
            REQUIRE(m1.at("tool_calls").size() == 1);
            const std::string cid = m1.at("tool_calls").at(0).at("id").get<std::string>();

            const json req2 = {
                {"model", "deepseek-v4.1-flash"},
                {"reasoning_effort", "high"},
                {"tools", tools},
                {"messages",
                 {{{"role", "user"}, {"content", "turn 1 think"}},
                  {{"role", "assistant"},
                   {"content", m1.at("content")},
                   {"reasoning_content", m1.at("reasoning_content")},
                   {"tool_calls", m1.at("tool_calls")}},
                  {{"role", "tool"}, {"tool_call_id", cid}, {"content", "res2"}}}}};
            const auto r2 = roundtrip(
                s.port(), request("POST", "/v1/chat/completions", req2.dump(), "X-Ttiom-Cache-Entry: think-conv\r\n"));
            REQUIRE(r2.status == 200);
            const json j2 = json::parse(r2.body);
            CHECK(j2.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>() > 0);
        }

        CHECK(s.logs("render_mismatch").empty());
    }

    TEST_CASE("additive Protocol 6 fields pass through /v1/ttiom/cache with zero engine_bad_line or engine_desync") {
        TempDir dir;
        // Pure bash fake engine emitting additive Protocol 6 fields on ready, diag, final.stats, and cache.stats.
        const std::string eng = write_executable(
            dir,
            "additive_engine.sh",
            R"SH(#!/usr/bin/env bash
set -euo pipefail
echo '{"type":"config","t":0.0,"protocol":6,"version":"0.1.0","build":"test","config":{"step_timeout_ms":120000,"input.max_line_bytes":16777216},"source":{},"hardware":{}}' >&2
echo '{"type":"ready","t":0.01,"protocol":6,"startup_ms":10,"kv_mib":128,"cache_slots":4,"vocab":1000,"model":"deepseek-v4.1-flash","sessions":16,"context_length":1048576,"prompt_cache":{"host_mib":1024,"ssd_mib":4096},"dspark":{"enabled":true},"prefill_coalescer":{"enabled":true}}' >&2
echo '{"type":"diag","t":0.02,"dspark":{"host_cpu_picks":12,"host_pcie_picks":4,"loaned_picks":2},"ssd_expert_bytes":0,"engram_nvme_bytes":4096}' >&2
while IFS= read -r line; do
    req_type=$(printf '%s\n' "$line" | sed -n 's/.*"type"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
    req_id=$(printf '%s\n' "$line" | sed -n 's/.*"id"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
    if [[ "$req_type" == "generate" ]]; then
        echo "{\"type\":\"token\",\"id\":\"$req_id\",\"token\":1,\"text\":\"hello\",\"ms\":0.1}"
        echo "{\"type\":\"final\",\"id\":\"$req_id\",\"finish_reason\":\"stop\",\"prompt_tokens\":10,\"completion_tokens\":1,\"cached_tokens\":0,\"timings\":{\"queue_ms\":1,\"prefill_ms\":2,\"decode_ms\":3},\"stats\":{\"dspark\":{\"host_cpu_picks\":3,\"host_pcie_picks\":1,\"loaned_picks\":1},\"ssd_expert_bytes\":0,\"engram_nvme_bytes\":8192}}"
    elif [[ "$req_type" == "count" ]]; then
        echo "{\"type\":\"final\",\"id\":\"$req_id\",\"finish_reason\":\"done\",\"prompt_tokens\":10,\"cached_tokens\":0}"
    elif [[ "$req_type" == "cache.stats" ]]; then
        echo "{\"type\":\"final\",\"id\":\"$req_id\",\"finish_reason\":\"done\",\"result\":{\"entries\":[],\"host_mib\":1024,\"ssd_tier\":{\"staging_mib\":256,\"spill_bytes\":1024},\"prefill_coalescer\":{\"batches\":5},\"dspark\":{\"host_cpu_picks\":12,\"host_pcie_picks\":4,\"loaned_picks\":2},\"ssd_expert_bytes\":0,\"engram_nvme_bytes\":8192}}"
    fi
done
)SH");

        InProcess s(
            {"engine.command=[\"" + eng + "\"]", "log.engine=all"},
            {},
            /*transcript=*/false,
            amiom::server::Level::debug);
        wait_healthy(s.port());

        // Chat completion consumes additive final.stats cleanly.
        {
            const json req = {
                {"model", "deepseek-v4.1-flash"},
                {"thinking", {{"type", "disabled"}}},
                {"messages", {{{"role", "user"}, {"content", "ping"}}}}};
            const auto r = roundtrip(s.port(), request("POST", "/v1/chat/completions", req.dump()));
            REQUIRE(r.status == 200);
            CHECK(json::parse(r.body).at("choices").at(0).at("message").at("content") == "hello");
        }

        // GET /v1/ttiom/cache passes through additive stats verbatim.
        {
            const auto r = roundtrip(s.port(), "GET /v1/ttiom/cache HTTP/1.1\r\nHost: x\r\n\r\n");
            REQUIRE(r.status == 200);
            const json j = json::parse(r.body);
            CHECK(j.at("object") == "ttiom.cache");
            CHECK(j.at("dspark").at("host_cpu_picks") == 12);
            CHECK(j.at("dspark").at("host_pcie_picks") == 4);
            CHECK(j.at("dspark").at("loaned_picks") == 2);
            CHECK(j.at("ssd_expert_bytes") == 0);
            CHECK(j.at("engram_nvme_bytes") == 8192);
            CHECK(j.at("ssd_tier").at("staging_mib") == 256);
            CHECK(j.at("prefill_coalescer").at("batches") == 5);
        }

        CHECK(s.logs("engine_bad_line").empty());
        CHECK(s.logs("engine_desync").empty());
    }

    TEST_CASE("device-run exit 75 restarts transiently while exit 64/126/127 before config is fatal") {
        TempDir dir;
        // Exit 75 once (lock busy), then exec amiom-fake-engine on retry -> /health reaches 200 OK.
        {
            const std::string stamp = dir.path("busy_once");
            const std::string wrapper = write_executable(
                dir,
                "exit75_then_ok.sh",
                "#!/usr/bin/env bash\n"
                "if [ ! -f \"" +
                    stamp +
                    "\" ]; then\n"
                    "  touch \"" +
                    stamp +
                    "\"\n"
                    "  exit 75\n"
                    "fi\n"
                    "exec \"" +
                    std::string(AMIOM_FAKE_ENGINE_BIN) + "\" \"$@\"\n");
            InProcess s({"engine.command=[\"" + wrapper + "\"]"}, {}, /*transcript=*/false);
            wait_healthy(s.port());
            CHECK(!s.logs("engine_ready").empty());
        }

        // Exit 64, 126, 127 before config -> fatal exit 1.
        for (const int code : {64, 126, 127}) {
            CAPTURE(code);
            const std::string wrapper = write_executable(
                dir,
                "exit_" + std::to_string(code) + ".sh",
                "#!/usr/bin/env bash\nexit " + std::to_string(code) + "\n");
            InProcess s({"engine.command=[\"" + wrapper + "\"]"}, {}, /*transcript=*/false);
            const auto [exit_code, _] = s.wait_exit(5s);
            CHECK(exit_code == 1);
        }
    }
}
