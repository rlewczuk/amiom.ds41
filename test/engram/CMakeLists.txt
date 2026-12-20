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

add_executable(test_engram_stream
    test_engram_stream.cpp
)

target_include_directories(test_engram_stream
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
)

target_link_libraries(test_engram_stream
    PRIVATE
        amiom_test_main
        amiom_engram_stream
)

amiom_add_test(NAME host_engram_stream COMMAND test_engram_stream --test-suite=host LABEL host)
amiom_add_test(NAME device_engram_stream COMMAND test_engram_stream --test-suite=device LABEL device GPUS 1)
