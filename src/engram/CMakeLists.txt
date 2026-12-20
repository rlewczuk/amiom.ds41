# SPDX-License-Identifier: Apache-2.0

# Pure-host Engram n-gram hashing, row reading, and E4M3/GGML row dequantization.
# Outside libamiom, zero HIP/ROCm/TTNN dependencies.
add_library(amiom_engram STATIC
    dequant.cpp
    gguf_tables.hpp
    hasher.cpp
    lookup.cpp
    policy.cpp
    row_reader.cpp
    testing_lookup.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/bf16.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engram/lookup.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engram/policy.hpp
)

target_include_directories(amiom_engram
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(amiom_engram
    PUBLIC
        amiom_loader
        amiom_dense_host
    PRIVATE
        Threads::Threads
)

# Device-aware asynchronous NVMe Engram streamer, RowCache, and direct-syscall io_uring reader.
# Keeps amiom_engram strictly HIP-free while wiring HIP pinned staging and Device/Stream/Event sync here.
add_library(amiom_engram_stream STATIC
    io_uring_reader.cpp
    io_uring_reader.hpp
    row_cache.cpp
    row_cache.hpp
    streamer.cpp
    streamer.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engram/streamer.hpp
)

target_include_directories(amiom_engram_stream
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(amiom_engram_stream
    PUBLIC
        libamiom
        amiom_engram
        amiom_loader
    PRIVATE
        Threads::Threads
)
