# SPDX-License-Identifier: Apache-2.0

# Engine JSONL protocol 6 (docs/ENGINE-JSONL.md) as C++ types, parsing and serialization:
# host only, shared by the engine and build/amiom-server, linking nothing but nlohmann json.
add_library(amiom_protocol STATIC
        codes.cpp
        event.cpp
        line_splitter.cpp
        request.cpp
        stop.cpp
        ${PROJECT_SOURCE_DIR}/include/amiom/protocol/event.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/protocol/line_splitter.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/protocol/request.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/protocol/version.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/protocol/stop.hpp
)

target_include_directories(amiom_protocol
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(amiom_protocol
    PUBLIC
        nlohmann_json::nlohmann_json
)
