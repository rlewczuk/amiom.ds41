# SPDX-License-Identifier: Apache-2.0

# The chat side of the OpenAI-compatible server: chat rendering, parts, output grammar, DSML parser, and
# cause rules for DeepSeek-V4.1-Flash. Host only, linking nothing but amiom_protocol and nlohmann json.
add_library(amiom_chat STATIC
        cache_cause.cpp
        client_json.cpp
        grammar_writer.cpp
        grammar_writer.hpp
        json_schema_grammar.cpp
        json_schema_grammar.hpp
        output_grammar.cpp
        output_grammar.hpp
        parts.cpp
        parts.hpp
        python_json.cpp
        python_json.hpp
        deepseek/cause_rules.cpp
        deepseek/cause_rules.hpp
        deepseek/encode.hpp
        deepseek/format.cpp
        deepseek/format.hpp
        deepseek/output_grammar.cpp
        deepseek/output_parser.cpp
        deepseek/template.cpp
        ${PROJECT_SOURCE_DIR}/include/amiom/chat/cache_cause.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/chat/chat.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/chat/client_json.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/chat/format.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/chat/output_constraint.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/chat/output_parser.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/chat/start.hpp
)

target_include_directories(amiom_chat
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(amiom_chat
    PUBLIC
        amiom_protocol
        nlohmann_json::nlohmann_json
)
