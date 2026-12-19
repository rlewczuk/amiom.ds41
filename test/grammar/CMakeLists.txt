# SPDX-License-Identifier: Apache-2.0

# amiom_grammar's tests. Host only, linking nothing outside the standard library, Threads, and doctest.
add_executable(test_grammar
        check.hpp
        grammars.hpp
        test_ambiguity.cpp
        test_compile.cpp
        test_language.cpp
        test_mask.cpp
        test_threads.cpp
        test_time_bound.cpp
        test_utf8.cpp
        test_vocabulary.cpp
        vocab.hpp
)

target_link_libraries(test_grammar
    PRIVATE
        amiom_test_main
        amiom_grammar
        Threads::Threads
)

amiom_add_test(NAME host_grammar COMMAND test_grammar LABEL host)
set_tests_properties(host_grammar PROPERTIES RUN_SERIAL TRUE)  # alone under ctest -j: wall-clock bounds

# Cross-library grammar + tokenizer + loader seam (kept separate so test_grammar stays decoupled).
add_executable(test_grammar_tokenizer
    check.hpp
    grammars.hpp
    test_tokenizer.cpp
)

target_include_directories(test_grammar_tokenizer
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_grammar_tokenizer
    PRIVATE
        amiom_test_main
        amiom_grammar
        amiom_tokenizer
        amiom_loader
)

amiom_add_test(NAME host_grammar_tokenizer COMMAND test_grammar_tokenizer LABEL host)
