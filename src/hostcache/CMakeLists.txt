# SPDX-License-Identifier: Apache-2.0

add_library(amiom_hostcache STATIC
    host_cache.cpp
    host_cache.hpp
    thp_pool.cpp
    thp_pool.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/hostcache/host_cache.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/hostcache/thp_pool.hpp
)

target_include_directories(amiom_hostcache
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(amiom_hostcache
    PUBLIC
        amiom_placement
        amiom_reader
        amiom_loader
    PRIVATE
        Threads::Threads
        hip::host
)
