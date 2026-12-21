# SPDX-License-Identifier: Apache-2.0

# The Placement sweep's replay, shared by its tests (host only, free of libamiom).
add_library(amiom_placement_sweep STATIC
        sweep.cpp
        sweep.hpp
        host_emu.cpp
        host_emu.hpp
        reader_emu.cpp
        reader_emu.hpp
)
target_include_directories(amiom_placement_sweep PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(amiom_placement_sweep PUBLIC amiom_placement)

add_executable(test_placement
        placement_test.hpp
        test_config.cpp
        test_host_classes.cpp
        test_policy_perf.cpp
        test_strata_policy.cpp
        test_sweep.cpp
        test_three_tier.cpp
        test_tiered_policy.cpp
        test_tiered_properties.cpp
        test_trace.cpp
        test_usage_profile.cpp
)

target_link_libraries(test_placement
    PRIVATE
        amiom_test_main
        amiom_placement
        amiom_placement_sweep
)

target_compile_definitions(test_placement
    PRIVATE
        AMIOM_PROJECT_VERSION="${PROJECT_VERSION}"
        AMIOM_SHIPPED_PROFILE="${PROJECT_SOURCE_DIR}/data/usage-profile/usage-profile.shipped"
        AMIOM_TEST_TIMEOUT_FACTOR=${AMIOM_TEST_TIMEOUT_FACTOR}
)

# xxhash.h for the heat digests; SYSTEM hides its warnings.
target_include_directories(test_placement SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/xxhash)

# The property checks compare heats as tiered does: float, no fused multiply-add.
set_source_files_properties(test_tiered_properties.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)

amiom_add_test(NAME host_placement COMMAND test_placement --test-suite-exclude=perf,sweep,properties LABEL host)
amiom_add_test(NAME host_placement_properties COMMAND test_placement --test-suite=properties LABEL host)
# The 50 µs bound is checked only in a release build without sanitizers, with factor 1.
amiom_add_test(NAME host_placement_perf COMMAND test_placement --test-suite=perf LABEL host)
set_tests_properties(host_placement_perf PROPERTIES RUN_SERIAL TRUE)  # alone under ctest -j: its bound
amiom_add_test(NAME host_placement_sweep COMMAND test_placement --test-suite=sweep LABEL host)

# The warm start: massive pins, EP4 placement, the marginal-utility allocator, the expert-major fill, the 80/20 refresh.
add_executable(test_warm_start placement_test.hpp test_warm_start.cpp)
target_link_libraries(test_warm_start PRIVATE amiom_test_main amiom_placement)
target_compile_definitions(test_warm_start
    PRIVATE
        AMIOM_SHIPPED_PROFILE="${PROJECT_SOURCE_DIR}/data/usage-profile/usage-profile.shipped"
)
amiom_add_test(NAME host_warm_start COMMAND test_warm_start LABEL host)

# LIVE-POLICY: HysteresisPolicy (hysteresis/colibri/lru), prefill isolation, Host GC and loaned slots.
add_executable(test_live_policy placement_test.hpp test_live_policy.cpp)
target_link_libraries(test_live_policy
    PRIVATE
        amiom_test_main
        amiom_placement
        amiom_placement_sweep
)
target_compile_definitions(test_live_policy
    PRIVATE
        AMIOM_PROJECT_VERSION="${PROJECT_VERSION}"
)
target_compile_options(test_live_policy PRIVATE -ffp-contract=off)
amiom_add_test(NAME host_live_policy COMMAND test_live_policy LABEL host)
