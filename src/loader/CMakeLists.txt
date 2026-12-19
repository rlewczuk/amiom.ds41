# SPDX-License-Identifier: Apache-2.0

# GGUF v3 header parser, O_DIRECT reader, pieced XXH3-128 checksum, QuantFormatRegistry,
# UE8M0 scanner, and DSpark MTP inspection. Pure host, outside libamiom, zero HIP/ROCm deps.
add_library(amiom_loader STATIC
    checksum.cpp
    gguf.cpp
    gguf_set.cpp
    io.cpp
    mtp.cpp
    quant_format.cpp
    ue8m0.cpp
    ${PROJECT_SOURCE_DIR}/include/amiom/loader/checksum.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/loader/error.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/loader/gguf.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/loader/gguf_set.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/loader/io.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/loader/mtp.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/loader/quant_format.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/loader/ue8m0.hpp
)

target_include_directories(amiom_loader
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(amiom_loader
    PUBLIC
        amiom_types
    PRIVATE
        Threads::Threads
)

# xxhash.h, included by checksum.cpp only; SYSTEM hides its warnings.
target_include_directories(amiom_loader SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/xxhash)
