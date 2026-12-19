# SPDX-License-Identifier: Apache-2.0

add_executable(test_tokenizer
    cases.hpp
    test_split.cpp
    test_tokenizer.cpp
    tiny_gguf.hpp
)

# The splitter tests reach split_joyai behind the public header (src/tokenizer/unicode.h).
target_include_directories(test_tokenizer
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_tokenizer
    PRIVATE
        amiom_test_main
        amiom_tokenizer
)

target_compile_definitions(test_tokenizer
    PRIVATE
        AMIOM_TOKENIZER_CASES="${PROJECT_SOURCE_DIR}/test/data/tokenizer/cases.jsonl"
)

amiom_add_test(NAME host_tokenizer COMMAND test_tokenizer --test-suite=host LABEL host)
