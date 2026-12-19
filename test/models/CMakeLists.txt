# SPDX-License-Identifier: Apache-2.0

add_executable(test_models_deepseek
    test_models_deepseek.cpp
)

target_include_directories(test_models_deepseek
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
)

target_link_libraries(test_models_deepseek
    PRIVATE
        amiom_test_main
        amiom_deepseek_host
)

amiom_add_test(NAME host_models_deepseek COMMAND test_models_deepseek LABEL host)
