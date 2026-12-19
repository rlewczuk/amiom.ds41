# SPDX-License-Identifier: Apache-2.0

add_executable(test_loader
    test_checksum.cpp
    test_gguf.cpp
    test_gguf_set.cpp
    test_io.cpp
    test_mtp_ue8m0.cpp
    test_quant_format.cpp
)

target_link_libraries(test_loader
    PRIVATE
        amiom_test_main
        amiom_loader
)

amiom_add_test(NAME host_loader COMMAND test_loader LABEL host)

add_executable(test_model_loader_open
    test_model_loader_open.cpp
)

target_include_directories(test_model_loader_open
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_model_loader_open
    PRIVATE
        amiom_test_main
        amiom_loader
        amiom_tokenizer
        amiom_engram
        amiom_deepseek_host
)

amiom_add_test(NAME model_loader_open COMMAND test_model_loader_open LABEL model NEEDS AMIOM_MODEL)
