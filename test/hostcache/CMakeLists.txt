# SPDX-License-Identifier: Apache-2.0

add_executable(test_host_cache
    test_host_cache.cpp
)

target_include_directories(test_host_cache
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_host_cache
    PRIVATE
        amiom_test_main
        amiom_hostcache
        libamiom
)

target_compile_definitions(test_host_cache
    PRIVATE
        AMIOM_TEST_TIMEOUT_FACTOR=${AMIOM_TEST_TIMEOUT_FACTOR}
)

amiom_add_test(NAME host_host_cache COMMAND test_host_cache --test-suite=host LABEL host)
amiom_add_test(NAME device_thp_host_cache COMMAND test_host_cache --test-suite=device LABEL device GPUS 1)
