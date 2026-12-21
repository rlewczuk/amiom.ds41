# SPDX-License-Identifier: Apache-2.0

add_library(amiom_cache STATIC
    expert_cache.cpp
    expert_cache.hpp
    loaned_slot_pool.cpp
    loaned_slot_pool.hpp
    promotion_pipeline.cpp
    promotion_pipeline.hpp
    residency.cpp
    residency.hpp
    vram_loan.cpp
    vram_loan.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/cache/expert_cache.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/cache/loaned_slot_pool.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/cache/vram_loan.hpp
)

target_include_directories(amiom_cache
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(amiom_cache
    PUBLIC
        libamiom
        amiom_hostcache
        amiom_placement
        amiom_reader
        amiom_deepseek_model
    PRIVATE
        Threads::Threads
)
