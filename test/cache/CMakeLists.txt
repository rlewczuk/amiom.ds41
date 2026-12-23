# SPDX-License-Identifier: Apache-2.0

add_executable(test_expert_cache
    test_expert_cache.cpp
)

target_include_directories(test_expert_cache
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_expert_cache
    PRIVATE
        amiom_test_main
        amiom_cache
        amiom_placement
        libamiom
)

target_compile_definitions(test_expert_cache
    PRIVATE
        AMIOM_TEST_TIMEOUT_FACTOR=${AMIOM_TEST_TIMEOUT_FACTOR}
)

amiom_add_test(NAME host_expert_cache COMMAND test_expert_cache --test-suite=host LABEL host)
amiom_add_test(NAME device_expert_cache COMMAND test_expert_cache --test-suite=device LABEL device GPUS 1)
amiom_add_test(NAME device_expert_cache_multigpu COMMAND test_expert_cache --test-suite=device_multigpu LABEL device GPUS 2)

# The warm-start Placement on one GPU (WARM-START): pins into VRAM, expert-major start_fill, Demand Read join.
add_executable(test_warm_start_device test_warm_start_device.cpp)
target_include_directories(test_warm_start_device PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_warm_start_device
    PRIVATE
        amiom_test_main
        amiom_cache
        amiom_placement
        libamiom
)
target_compile_definitions(test_warm_start_device
    PRIVATE
        AMIOM_SHIPPED_PROFILE="${PROJECT_SOURCE_DIR}/data/usage-profile/usage-profile.shipped"
)
amiom_add_test(NAME device_warm_start COMMAND test_warm_start_device --test-suite=device LABEL device GPUS 1)

add_executable(test_vram_loan
    test_vram_loan.cpp
)

target_include_directories(test_vram_loan
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
        ${PROJECT_SOURCE_DIR}/test/placement
        ${PROJECT_SOURCE_DIR}/test/models
        ${PROJECT_SOURCE_DIR}/test/models/support
)

target_link_libraries(test_vram_loan
    PRIVATE
        amiom_test_main
        amiom_cache
        libamiom
)

target_compile_definitions(test_vram_loan
    PRIVATE
        AMIOM_TEST_TIMEOUT_FACTOR=${AMIOM_TEST_TIMEOUT_FACTOR}
)

amiom_add_test(NAME host_vram_loan COMMAND test_vram_loan --test-suite=host LABEL host)
amiom_add_test(NAME device_vram_loan COMMAND test_vram_loan --test-suite=device LABEL device GPUS 1)
