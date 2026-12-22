# SPDX-License-Identifier: Apache-2.0

# Online cost-model hybrid Cold Expert dispatcher (HYBRID-DISPATCH).
add_library(amiom_moe STATIC
    cost_model.cpp
    layer_plan.cpp
    moe_internal.hpp
    prefill_h2d.cpp
    hybrid_dispatch.cpp
    ${PROJECT_SOURCE_DIR}/include/amiom/moe/cost_model.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/moe/hybrid_dispatch.hpp
)

target_include_directories(amiom_moe
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(amiom_moe
    PUBLIC
        libamiom
        amiom_placement
        amiom_hostcache
        amiom_cache
        amiom_host_moe
        amiom_deepseek_model
    PRIVATE
        Threads::Threads
)
