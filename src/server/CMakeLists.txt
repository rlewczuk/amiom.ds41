# SPDX-License-Identifier: Apache-2.0

# The OpenAI-compatible server's library: host only, outside libamiom and amiom_engine, linking amiom_protocol,
# amiom_chat, amiom_build_info_lib, nlohmann json, OpenSSL and zlib and never libamiom, amiom_engine, or HIP/ROCm.
# Headers sit next to the sources, included as "server/<name>.hpp".
add_library(amiom_server STATIC
        cache_api.cpp
        cache_api.hpp
        cache_identity.cpp
        cache_identity.hpp
        cache_log.cpp
        cache_log.hpp
        chat_completions.cpp
        chat_completions.hpp
        command_line.cpp
        command_line.hpp
        config.cpp
        config.hpp
        engine_child.cpp
        engine_child.hpp
        generation.cpp
        generation.hpp
        held_response.cpp
        held_response.hpp
        http_error.cpp
        http_error.hpp
        http_parser.cpp
        http_parser.hpp
        http_server.cpp
        http_server.hpp
        http_settings.cpp
        http_settings.hpp
        json_fence.cpp
        json_fence.hpp
        log.cpp
        log.hpp
        models_api.cpp
        models_api.hpp
        request.hpp
        response.cpp
        response.hpp
        responses_api.cpp
        responses_api.hpp
        responses_codec.cpp
        responses_codec.hpp
        responses_compact.cpp
        responses_compact.hpp
        responses_render.cpp
        responses_render.hpp
        responses_request.cpp
        responses_request.hpp
        router.cpp
        router.hpp
        run.cpp
        run.hpp
        scheduler.cpp
        scheduler.hpp
        supervisor.cpp
        supervisor.hpp
        tls.cpp
        tls.hpp
        transport.cpp
        transport.hpp
        wire_json.cpp
        wire_json.hpp
)

target_include_directories(amiom_server
    PUBLIC
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(amiom_server
    PUBLIC
        amiom_protocol
        amiom_chat
        amiom_build_info_lib
        Threads::Threads
        nlohmann_json::nlohmann_json
        OpenSSL::SSL
        OpenSSL::Crypto
        ZLIB::ZLIB
)
