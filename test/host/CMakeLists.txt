# SPDX-License-Identifier: Apache-2.0

add_executable(test_host_moe
    ${PROJECT_SOURCE_DIR}/test/support/alloc_hook.cpp
    ggml/ref_dequant.c
    ggml/ref_dequant.h
    ggml/ref_dequant_i.c
    ggml/ref_dequant_i.h
    ggml/ref_dequant_k.c
    ggml/ref_dequant_k.h
    ggml/ref_dequant_legacy.c
    ggml/ref_dequant_legacy.h
    test_cpu_features.cpp
    test_determinism.cpp
    test_hostform.cpp
    test_mxfp4.cpp
    test_quant_registry.cpp
    test_thread_pool.cpp
    test_ud_quants.cpp
)

# Baseline reference dequantizers use src/host/ggml's ggml-common.h and ggml-shim.h without ISA flags.
set_source_files_properties(
    ggml/ref_dequant.c
    ggml/ref_dequant_i.c
    ggml/ref_dequant_k.c
    ggml/ref_dequant_legacy.c
    PROPERTIES INCLUDE_DIRECTORIES ${PROJECT_SOURCE_DIR}/src/host/ggml
)

target_include_directories(test_host_moe
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_host_moe
    PRIVATE
        amiom_test_main
        amiom_host_moe
)

get_property(amiom_host_isa_sources GLOBAL PROPERTY amiom_host_isa_sources)
list(JOIN amiom_host_isa_sources "|" amiom_host_isa_sources_joined)

amiom_add_test(NAME host_isa_static_init
    COMMAND ${CMAKE_COMMAND}
        -DNM=${CMAKE_NM}
        "-DOBJECTS=$<TARGET_OBJECTS:amiom_host_moe>"
        "-DSOURCES=${amiom_host_isa_sources_joined}"
        -P ${PROJECT_SOURCE_DIR}/cmake/check-no-static-init.cmake
    LABEL host)

amiom_add_test(NAME host_isa_no_avx512
    COMMAND ${CMAKE_COMMAND}
        -DOBJDUMP=${CMAKE_OBJDUMP}
        "-DFILES=$<TARGET_FILE:amiom_host_moe>|$<TARGET_FILE:test_host_moe>"
        -P ${PROJECT_SOURCE_DIR}/cmake/check-no-avx512.cmake
    LABEL host)

amiom_add_test(NAME host_moe_cpu_features
    COMMAND test_host_moe --test-suite=cpu_features
    LABEL host)

amiom_add_test(NAME host_moe_pool
    COMMAND test_host_moe --test-suite=pool
    LABEL host)
set_tests_properties(host_moe_pool PROPERTIES RUN_SERIAL TRUE)

amiom_add_test(NAME host_moe_quant_registry
    COMMAND test_host_moe --test-suite=quant_registry
    LABEL host)

amiom_add_test(NAME host_moe_mxfp4
    COMMAND test_host_moe --test-suite=mxfp4
    LABEL host)

amiom_add_test(NAME host_moe_ud_quants
    COMMAND test_host_moe --test-suite=ud_quants
    LABEL host)

amiom_add_test(NAME host_moe_hostform
    COMMAND test_host_moe --test-suite=hostform
    LABEL host)
set_tests_properties(host_moe_hostform PROPERTIES RUN_SERIAL TRUE)

amiom_add_test(NAME host_moe_determinism
    COMMAND test_host_moe --test-suite=determinism
    LABEL host)
set_tests_properties(host_moe_determinism PROPERTIES RUN_SERIAL TRUE)
