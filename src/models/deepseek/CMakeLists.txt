# SPDX-License-Identifier: Apache-2.0

# Pure-host DeepSeek-V4.1-Flash metadata, LayerTable, SkipLayout, Format1Policy, KvReach,
# and ISTA Engram table parser. Zero amiom/engine/* or HIP/ROCm/TTNN dependencies.
add_library(amiom_deepseek_host STATIC
    constants.cpp
    constants.hpp
    dense/layer_table.cpp
    dense/layer_table.hpp
    dense/model_args.cpp
    dense/model_args.hpp
    engram/ista_tables.cpp
    engram/ista_tables.hpp
    fake_kv.cpp
    kv_constants.hpp
    kv_policy.cpp
    kv_policy.hpp
    kv_reach.cpp
    kv_reach.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/model/kv_reach.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/model/layer_table.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/model/model_args.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/moe/moe_shape.hpp
)

target_include_directories(amiom_deepseek_host
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(amiom_deepseek_host
    PUBLIC
        amiom_loader
        amiom_engram
        amiom_dense_host
    PRIVATE
        nlohmann_json::nlohmann_json
)

# Device-aware DeepSeek-V4.1-Flash model components (weight loader, sharder, FP8 repacker, KV cache).
# Keeps amiom_deepseek_host strictly HIP-free.
add_library(amiom_deepseek_model STATIC
    fp8_repack.cpp
    fp8_repack.hpp
    kv_cache.cpp
    kv_cache.hpp
    weights.cpp
    weights.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/model/kv_cache.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/model/weights.hpp
)

target_include_directories(amiom_deepseek_model
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(amiom_deepseek_model
    PUBLIC
        libamiom
        amiom_loader
        amiom_deepseek_host
    PRIVATE
        Threads::Threads
)
