# SPDX-License-Identifier: Apache-2.0

add_executable(test_engram
    test_gguf_engram.cpp
    test_lookup_host.cpp
    ${PROJECT_SOURCE_DIR}/test/support/alloc_hook.cpp
)

target_include_directories(test_engram
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
)

target_link_libraries(test_engram
    PRIVATE
        amiom_test_main
        amiom_engram
)

amiom_add_test(NAME host_engram COMMAND test_engram LABEL host)
