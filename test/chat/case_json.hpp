// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <vector>

#include "amiom/chat/chat.hpp"

// The chat tests' case files: whole files, JSONL lines, and OpenAI messages as the neutral chat's Messages.
namespace amiom::test::chat {

std::string read_file(const std::string& path);
std::vector<std::string> read_lines(const std::string& path);  // one per "\n"-ended line, without it

// OpenAI messages (or an object with "messages"): role, content (a string or text and image blocks),
// reasoning_content, tool_calls (arguments kept as their JSON text), tool_call_id, and the per-message tools,
// response_format and task; unknown keys ignored.
std::vector<amiom::chat::Message> load_messages(const amiom::chat::ordered_json& j);

}  // namespace amiom::test::chat
