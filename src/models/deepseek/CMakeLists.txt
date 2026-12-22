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

# Device-aware DeepSeek-V4.1-Flash model components (weight loader, sharder, FP8 repacker, KV cache, forward stack).
# Keeps amiom_deepseek_host strictly HIP-free.
add_library(amiom_deepseek_model STATIC
    backbone.cpp
    backbone.hpp
    ced_prefill.cpp
    ced_prefill.hpp
    cold_expert_baseline.cpp
    cold_expert_baseline.hpp
    dspark/drafter.cpp
    dspark/drafter.hpp
    dspark/ring.cpp
    dspark/ring.hpp
    dspark/weights.cpp
    dspark/weights.hpp
    fp8_repack.cpp
    fp8_repack.hpp
    graph_capture_guard.hpp
    graph_runner.cpp
    graph_runner.hpp
    kv_cache.cpp
    kv_cache.hpp
    kv_io.cpp
    layer_exec.cpp
    layer_exec.hpp
    pinned_buffer.hpp
    weights.cpp
    weights.hpp
    weights_detail.cpp
    weights_detail.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/model/backbone.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/model/ced_prefill.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/model/cold_expert_hook.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/model/dspark_drafter.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/model/dspark_ring.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/model/dspark_weights.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/model/graph_runner.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/model/kv_cache.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/model/kv_io.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/model/step_state.hpp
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
        amiom_engram_stream
        amiom_loader
        amiom_deepseek_host
        amiom_prompt_cache
    PRIVATE
        Threads::Threads
)
