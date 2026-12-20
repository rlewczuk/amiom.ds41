# SPDX-License-Identifier: Apache-2.0

# The Prompt Cache's in-process store: keys, Cache Blocks, Restore Points, Entries, lookup and the
# host pool, and the SSD Tier's files. Host only, C++ standard library, POSIX file calls,
# Threads::Threads and third_party/xxhash only.
add_library(amiom_prompt_cache STATIC
        compact_codec.cpp
        key.cpp
        key_detail.hpp
        retention.cpp
        ssd.cpp
        ssd_format.cpp
        ssd_format.hpp
        store.cpp
        thread_detail.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/prompt_cache/compact_codec.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/prompt_cache/key.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/prompt_cache/retention.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/prompt_cache/ssd.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/prompt_cache/store.hpp
)

target_include_directories(amiom_prompt_cache
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(amiom_prompt_cache
    PRIVATE
        Threads::Threads
)

# xxhash.h, included by key.cpp and ssd_format.cpp only; SYSTEM hides its warnings.
target_include_directories(amiom_prompt_cache SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/xxhash)
