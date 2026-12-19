# SPDX-License-Identifier: Apache-2.0

# Byte-level BPE tokenizer and JoyAI (DeepSeek) pre-tokenizer. Pure host, zero HIP/ROCm deps.
add_library(amiom_tokenizer STATIC
    bpe.cpp
    bpe.hpp
    tokenizer.cpp
    unicode.cpp
    unicode.h
    unicode-data.cpp
    unicode-data.h
    unicode-overrides.inc
    utf8.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/tokenizer.hpp
)

target_include_directories(amiom_tokenizer
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(amiom_tokenizer
    PUBLIC
        amiom_loader
)
