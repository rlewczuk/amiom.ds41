# SPDX-License-Identifier: Apache-2.0

# The Placement Policy, Usage Profile and routing trace:
# host only, outside libamiom, linking nothing but nlohmann_json.
add_library(amiom_placement STATIC
        config.cpp
        host_classes.cpp
        usage_profile.cpp
        trace.cpp
        hot_tier.cpp
        hot_tier.hpp
        strata_policy.cpp
        static_policy.cpp
        tiered_policy.cpp
        hysteresis_policy.cpp
        initial_placement.cpp
        initial_placement.hpp
        warm_start.cpp
        ${PROJECT_SOURCE_DIR}/include/amiom/placement/config.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/placement/policy.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/placement/usage_profile.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/placement/trace.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/placement/strata_policy.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/placement/tiered_policy.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/placement/hysteresis_policy.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/placement/massive_experts.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/placement/warm_start.hpp
)

target_include_directories(amiom_placement
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(amiom_placement
    PUBLIC
        nlohmann_json::nlohmann_json
)

# No fused multiply-add: the float32 heat matches the oracle bit for bit.
target_compile_options(amiom_placement PRIVATE -ffp-contract=off)

# The routing trace header's writer: amiom <version> placement.policy=<name>.
target_compile_definitions(amiom_placement PRIVATE AMIOM_PROJECT_VERSION="${PROJECT_VERSION}")
