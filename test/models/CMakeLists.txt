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

add_executable(test_weight_loader
    test_weight_loader.cpp
)

target_include_directories(test_weight_loader
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
)

target_link_libraries(test_weight_loader
    PRIVATE
        amiom_test_main
        amiom_deepseek_model
)

amiom_add_test(NAME host_weight_loader COMMAND test_weight_loader --test-suite=host LABEL host)
amiom_add_test(NAME device_weight_loader COMMAND test_weight_loader --test-suite=device LABEL device GPUS 1)
# Manual 4-GPU real-model check on gpu4:
#   scripts/device-run --all-gpus --ram --timeout 900 -- env AMIOM_MODEL=<path> [AMIOM_ENGRAM_FILE=<path>] \
#     build/test/models/test_weight_loader --test-suite=model
amiom_add_test(
    NAME model_weight_loader_4gpu
    COMMAND test_weight_loader --test-suite=model
    LABEL model
    GPUS 4
    LOCKS ram
    NEEDS AMIOM_MODEL
)

add_executable(test_kv_cache
    test_kv_cache.cpp
)

target_include_directories(test_kv_cache
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
)

target_link_libraries(test_kv_cache
    PRIVATE
        amiom_test_main
        amiom_deepseek_model
)

amiom_add_test(NAME host_kv_cache COMMAND test_kv_cache --test-suite=host LABEL host)
amiom_add_test(NAME device_kv_cache COMMAND test_kv_cache --test-suite=device LABEL device GPUS 1)

add_executable(test_forward_stack
    test_forward_stack.cpp
)

target_include_directories(test_forward_stack
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
)

target_link_libraries(test_forward_stack
    PRIVATE
        amiom_test_main
        amiom_deepseek_model
)

amiom_add_test(NAME host_forward_stack COMMAND test_forward_stack --test-suite=host LABEL host)
amiom_add_test(NAME device_forward_stack COMMAND test_forward_stack --test-suite=device LABEL device GPUS 1)

add_executable(test_ced_prefill
    test_ced_prefill.cpp
)

target_include_directories(test_ced_prefill
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
)

target_link_libraries(test_ced_prefill
    PRIVATE
        amiom_test_main
        amiom_deepseek_model
)

amiom_add_test(NAME host_ced_prefill COMMAND test_ced_prefill --test-suite=host LABEL host)
amiom_add_test(NAME device_ced_prefill COMMAND test_ced_prefill --test-suite=device LABEL device GPUS 1)

add_executable(test_graph_runner
    test_graph_runner.cpp
)

target_include_directories(test_graph_runner
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
)

target_link_libraries(test_graph_runner
    PRIVATE
        amiom_test_main
        amiom_deepseek_model
)

amiom_add_test(NAME host_graph_runner COMMAND test_graph_runner --test-suite=host LABEL host)
amiom_add_test(NAME device_graph_runner COMMAND test_graph_runner --test-suite=device LABEL device GPUS 1)
