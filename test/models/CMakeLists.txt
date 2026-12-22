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

add_executable(test_dspark_loader_ring
    test_dspark_loader_ring.cpp
)

target_include_directories(test_dspark_loader_ring
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
)

target_link_libraries(test_dspark_loader_ring
    PRIVATE
        amiom_test_main
        amiom_deepseek_model
)

amiom_add_test(NAME host_dspark_loader_ring COMMAND test_dspark_loader_ring --test-suite=host LABEL host)
amiom_add_test(NAME device_dspark_loader_ring COMMAND test_dspark_loader_ring --test-suite=device LABEL device GPUS 1)
# Manual 4-GPU staged 1214 model check on gpu4 (embedded + standalone dspark BF16/Q8_0):
#   scripts/device-run --all-gpus --ram --timeout 3600 -- env \
#     AMIOM_MODEL=/v/data1/amiom/models/deepseek-v4.1-flash-1214-mxfp4/deepseek-v4.1-flash-1214-mxfp4-00001-of-00003.gguf \
#     build/test/models/test_dspark_loader_ring --test-suite=model
amiom_add_test(
    NAME model_dspark_loader_4gpu
    COMMAND test_dspark_loader_ring --test-suite=model
    LABEL model
    GPUS 4
    LOCKS ram
    NEEDS AMIOM_MODEL
)

add_executable(test_dspark_forward
    test_dspark_forward.cpp
)

target_include_directories(test_dspark_forward
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(test_dspark_forward
    PRIVATE
        amiom_test_main
        amiom_deepseek_model
)

add_executable(test_dspark_verify_device
    test_dspark_verify_device.cpp
)

target_include_directories(test_dspark_verify_device
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(test_dspark_verify_device
    PRIVATE
        amiom_test_main
        amiom_deepseek_model
        amiom_engine
)

amiom_add_test(NAME device_dspark_verify COMMAND test_dspark_verify_device LABEL device GPUS 1)

add_executable(test_dspark_grammar_device
    test_dspark_grammar_device.cpp
)

target_include_directories(test_dspark_grammar_device
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(test_dspark_grammar_device
    PRIVATE
        amiom_test_main
        amiom_deepseek_model
        amiom_engine
        amiom_chat
        amiom_grammar
)

amiom_add_test(NAME device_dspark_grammar COMMAND test_dspark_grammar_device LABEL device GPUS 1)

amiom_add_test(NAME host_dspark_forward COMMAND test_dspark_forward --test-suite=host LABEL host)
amiom_add_test(NAME device_dspark_forward COMMAND test_dspark_forward --test-suite=device LABEL device GPUS 1)
# Manual 4-GPU 1214 DSpark golden parity check on gpu4 (embedded + standalone BF16/Q8_0):
#   scripts/device-run --all-gpus --ram --timeout 3600 -- env \
#     AMIOM_MODEL=/v/data1/amiom/models/deepseek-v4.1-flash-1214-mxfp4/deepseek-v4.1-flash-1214-mxfp4-00001-of-00003.gguf \
#     AMIOM_DATA_DIR=/v/data1/amiom \
#     build/test/models/test_dspark_forward --test-suite=model
amiom_add_test(
    NAME model_dspark_golden_1214
    COMMAND test_dspark_forward --test-suite=model
    LABEL model
    GPUS 4
    LOCKS ram
    NEEDS AMIOM_MODEL AMIOM_DATA_DIR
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
        amiom_placement
)

amiom_add_test(NAME host_ced_prefill COMMAND test_ced_prefill --test-suite=host LABEL host)
amiom_add_test(NAME device_ced_prefill COMMAND test_ced_prefill --test-suite=device LABEL device GPUS 1)

add_executable(test_graph_runner
    test_graph_runner.cpp
    support/ds41_args.hpp
    support/synthetic_40l_fixture.hpp
)

target_include_directories(test_graph_runner
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(test_graph_runner
    PRIVATE
        amiom_test_main
        amiom_deepseek_model
        amiom_placement
)

amiom_add_test(NAME host_graph_runner COMMAND test_graph_runner --test-suite=host LABEL host)
amiom_add_test(NAME device_graph_runner COMMAND test_graph_runner --test-suite=device LABEL device GPUS 1)

add_executable(test_ref_dump
    test_ref_dump.cpp
)

target_include_directories(test_ref_dump
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
)

target_link_libraries(test_ref_dump
    PRIVATE
        amiom_test_main
        amiom_deepseek_model
)

amiom_add_test(NAME host_ref_dump COMMAND test_ref_dump --test-suite=host LABEL host)
amiom_add_test(NAME device_ref_dump COMMAND test_ref_dump --test-suite=device LABEL device GPUS 1)

add_executable(test_small_1017
    test_small_1017.cpp
)

target_include_directories(test_small_1017
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
)

target_link_libraries(test_small_1017
    PRIVATE
        amiom_test_main
        amiom_deepseek_model
)

amiom_add_test(
    NAME device_model_small_1017
    COMMAND test_small_1017 --test-suite=device
    LABEL device
    GPUS 1
    NEEDS AMIOM_DATA_DIR
)

add_executable(test_restore_e2e
    test_restore_e2e.cpp
    support/ds41_args.hpp
    support/synthetic_40l_fixture.hpp
)

target_include_directories(test_restore_e2e
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(test_restore_e2e
    PRIVATE
        amiom_test_main
        amiom_engine_device
        amiom_prompt_cache
)

amiom_add_test(NAME host_restore_e2e COMMAND test_restore_e2e --test-suite=host LABEL host)
amiom_add_test(NAME device_restore_e2e COMMAND test_restore_e2e --test-suite=device LABEL device GPUS 1)

add_executable(test_multi_session_4gpu
    test_multi_session_4gpu.cpp
    support/ds41_args.hpp
    support/synthetic_40l_fixture.hpp
)

target_include_directories(test_multi_session_4gpu
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(test_multi_session_4gpu
    PRIVATE
        amiom_test_main
        amiom_engine_device
        amiom_prompt_cache
)

# Manual 4-GPU check on gpu4 (real DS4.1 KvCache envelopes, synthetic TP4 Backbone):
#   scripts/device-run --all-gpus --ram --timeout 900 -- build/test/models/test_multi_session_4gpu --test-suite=model
amiom_add_test(
    NAME model_multi_session_4gpu
    COMMAND test_multi_session_4gpu --test-suite=model
    LABEL model
    GPUS 4
    LOCKS ram
)

add_executable(test_golden_1214
    test_golden_1214.cpp
)

target_include_directories(test_golden_1214
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
)

target_link_libraries(test_golden_1214
    PRIVATE
        amiom_test_main
        amiom_deepseek_model
)

# Manual 4-GPU 40-layer DeepSeek-V4.1-Flash-1214 golden, CED, Graph, and UD-IQ3_XXS smoke gate on gpu4:
#   scripts/device-run --all-gpus --ram --timeout 3600 -- env \
#     AMIOM_MODEL=/v/data1/amiom/models/deepseek-v4.1-flash-1214-mxfp4/deepseek-v4.1-flash-1214-mxfp4-00001-of-00003.gguf \
#     AMIOM_DATA_DIR=/v/data1/amiom \
#     ctest --test-dir build -R '^model_golden_1214$' --output-on-failure -V
amiom_add_test(
    NAME model_golden_1214
    COMMAND test_golden_1214 --test-suite=model
    LABEL model
    GPUS 4
    LOCKS ram
    NEEDS AMIOM_MODEL AMIOM_DATA_DIR
)
