# SPDX-License-Identifier: Apache-2.0

# Pure-host amiom_engine static library: zero libamiom, HIP/ROCm, TTNN, or Python dependencies.
add_library(amiom_engine STATIC
    backend.cpp
    cache_break.cpp
    cache_break.hpp
    cache_commands.cpp
    cache_commands.hpp
    cache_dump.cpp
    cache_dump.hpp
    cache_lookup.cpp
    cache_lookup.hpp
    cache_reads.cpp
    cache_reads.hpp
    codec.cpp
    config.cpp
    dspark_gating.cpp
    dspark_grammar.cpp
    dspark_verify.cpp
    engine.cpp
    events.cpp
    events.hpp
    fake_backend.cpp
    foreign_output.cpp
    foreign_output.hpp
    generate.cpp
    hardware_defaults.cpp
    memory_ledger.cpp
    memory_ledger.hpp
    multi_session_scheduler.cpp
    multi_session_scheduler.hpp
    prefill_coalescer.cpp
    prefill_coalescer.hpp
    prompt_cache.cpp
    prompt_cache.hpp
    prompt_check.cpp
    prompt_check.hpp
    rebar_diag.cpp
    rebar_diag.hpp
    render_check.cpp
    render_check.hpp
    request.hpp
    scheduler.cpp
    scheduler.hpp
    score.cpp
    score.hpp
    smart_points.cpp
    vram_estimate.cpp
    vram_estimate.hpp
    watchdog.cpp
    ${PROJECT_SOURCE_DIR}/src/models/deepseek/model.cpp
    ${PROJECT_SOURCE_DIR}/src/models/deepseek/model.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engine/backend.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engine/codec.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engine/config.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engine/dspark_gating.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engine/dspark_grammar.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engine/dspark_verify.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engine/engine.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engine/fake_backend.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engine/hardware_defaults.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engine/multi_session_scheduler.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engine/prefill_coalescer.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engine/reports.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engine/smart_points.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engine/watchdog.hpp
)

target_include_directories(amiom_engine
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(amiom_engine
    PUBLIC
        amiom_build_info_lib
        amiom_protocol
        amiom_grammar
        amiom_prompt_cache
        amiom_placement
        amiom_dense_host
        amiom_tokenizer
        amiom_loader
        amiom_reader
        amiom_engram
        amiom_deepseek_host
        nlohmann_json::nlohmann_json
        Threads::Threads
)

function(_amiom_assert_hip_free root_target)
    set(_queue "${root_target}")
    set(_visited "")
    while(_queue)
        list(POP_FRONT _queue _cur)
        if(_cur IN_LIST _visited)
            continue()
        endif()
        list(APPEND _visited "${_cur}")
        foreach(_prop LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
            if(TARGET "${_cur}")
                get_target_property(_libs "${_cur}" "${_prop}")
            else()
                set(_libs "")
            endif()
            if(_libs)
                foreach(_lib IN LISTS _libs)
                    string(REGEX REPLACE "^\\$<LINK_ONLY:(.*)>$" "\\1" _clean "${_lib}")
                    if(_clean MATCHES "(^libamiom$|^hip::|^roc::|^ttnn|amiom_deepseek_model|amiom_engram_stream|amiom_engine_device)")
                        message(FATAL_ERROR
                            "${root_target} must remain strictly HIP-free, but transitively links '${_clean}' via '${_cur}'")
                    endif()
                    if(TARGET "${_clean}" AND NOT _clean IN_LIST _visited)
                        list(APPEND _queue "${_clean}")
                    endif()
                endforeach()
            endif()
        endforeach()
    endwhile()
endfunction()
_amiom_assert_hip_free(amiom_engine)

# Pure-host make_device_backend() stub for HIP-free host engine tests.
add_library(amiom_engine_no_device STATIC
    no_device_backend.cpp
)

target_include_directories(amiom_engine_no_device
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(amiom_engine_no_device
    PUBLIC
        amiom_engine
)
_amiom_assert_hip_free(amiom_engine_no_device)

# Device-aware continuous-batching runner and DeviceBackend linking amiom_engine + amiom_deepseek_model.
# Kept separate from amiom_engine so amiom_engine remains strictly HIP-free.
add_library(amiom_engine_device STATIC
    device_backend.cpp
    device_prompt_cache.cpp
    dspark_runner.cpp
    multi_session_runner.cpp
    multi_session_runner.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engine/device_backend.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engine/device_prompt_cache.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engine/dspark_runner.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/engine/multi_session_runner.hpp
)

target_include_directories(amiom_engine_device
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(amiom_engine_device
    PUBLIC
        amiom_engine
        amiom_deepseek_model
        amiom_moe
        amiom_cache
        amiom_hostcache
        amiom_host_moe
)
