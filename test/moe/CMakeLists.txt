# SPDX-License-Identifier: Apache-2.0

add_executable(test_hybrid_dispatch
    test_hybrid_dispatch.cpp
)

target_include_directories(test_hybrid_dispatch
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
        ${PROJECT_SOURCE_DIR}/test/placement
        ${PROJECT_SOURCE_DIR}/test/models
        ${PROJECT_SOURCE_DIR}/test/models/support
)

target_link_libraries(test_hybrid_dispatch
    PRIVATE
        amiom_test_main
        amiom_moe
        amiom_cache
        amiom_hostcache
        amiom_host_moe
        amiom_placement
        amiom_deepseek_model
        amiom_engine
        libamiom
)

target_compile_definitions(test_hybrid_dispatch
    PRIVATE
        AMIOM_TEST_TIMEOUT_FACTOR=${AMIOM_TEST_TIMEOUT_FACTOR}
        AMIOM_SHIPPED_PROFILE="${PROJECT_SOURCE_DIR}/data/usage-profile/usage-profile.shipped"
)

amiom_add_test(NAME host_hybrid_dispatch COMMAND test_hybrid_dispatch --test-suite=host LABEL host)
amiom_add_test(NAME device_hybrid_dispatch COMMAND test_hybrid_dispatch --test-suite=device LABEL device GPUS 1)

amiom_add_test(
    NAME model_hybrid_dispatch_4gpu
    COMMAND test_hybrid_dispatch --test-suite=model
    LABEL model
    GPUS 4
    LOCKS ram
    NEEDS AMIOM_MODEL
)
amiom_add_test(NAME device_loan_focus COMMAND test_hybrid_dispatch --test-suite=loan_focus LABEL device GPUS 2)

amiom_add_test(
    NAME model_loan_logit_parity_4gpu
    COMMAND test_hybrid_dispatch --test-suite=loan
    LABEL model
    GPUS 4
    LOCKS ram
    NEEDS AMIOM_MODEL
)
