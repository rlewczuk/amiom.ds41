# SPDX-License-Identifier: Apache-2.0

# The constrained-decoding grammar engine: host only, C++ standard library only, linking nothing.
add_library(amiom_grammar STATIC
        compile.cpp
        impl.hpp
        matcher.cpp
        parse.cpp
        parse.hpp
        utf8.hpp
        vocabulary.cpp
        ${PROJECT_SOURCE_DIR}/include/amiom/grammar/grammar.hpp
)

target_include_directories(amiom_grammar
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
