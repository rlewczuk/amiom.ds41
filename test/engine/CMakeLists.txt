# SPDX-License-Identifier: Apache-2.0

# Pure-host amiom_engine test executable: links zero libamiom, HIP/ROCm, TTNN, or Python libraries.
add_executable(test_engine
    test_breakdown.cpp
    test_cache_dump.cpp
    test_cache_lookup.cpp
    test_codec.cpp
    test_config.cpp
    test_engine_batch_host.cpp
    test_engine_cache_break.cpp
    test_engine_cache_commands.cpp
    test_engine_cache_restore.cpp
    test_engine_cache_ssd.cpp
    test_engine_grammar.cpp
    test_engine_kv.cpp
    test_engine_process.cpp
    test_engine_prompt_cache.cpp
    test_engine_protocol.cpp
    test_engine_render_check.cpp
    test_engine_requests.cpp
    test_engine_score.cpp
    test_engine_sessions.cpp
    test_fake_backend.cpp
    test_foreign_output.cpp
    test_memory_ledger.cpp
    test_rebar_diag.cpp
    test_scheduler.cpp
    test_watchdog.cpp
    support/batch_run.hpp
    support/byte_codec.hpp
    support/engine_harness.hpp
    support/forward_backend.hpp
    support/forwarding.hpp
    support/grammar.hpp
    support/model_run.hpp
    support/passage.hpp
    support/patch.hpp
    support/poll.hpp
    support/strict.hpp
    support/thread_masks.hpp
)

target_include_directories(test_engine
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/dense
        ${PROJECT_SOURCE_DIR}/test/loader
)

target_link_libraries(test_engine
    PRIVATE
        amiom_test_main
        amiom_engine
        amiom_engine_no_device
        amiom_grammar
        amiom_prompt_cache
)

target_compile_definitions(test_engine
    PRIVATE
        AMIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
        AMIOM_VERSION="${PROJECT_VERSION}"
        AMIOM_BIN="$<TARGET_FILE:amiom>"
        AMIOM_TEST_TIMEOUT_FACTOR=${AMIOM_TEST_TIMEOUT_FACTOR}
)
add_dependencies(test_engine amiom)

amiom_add_test(NAME host_engine_breakdown COMMAND test_engine --test-suite=breakdown LABEL host)
amiom_add_test(NAME host_engine_config COMMAND test_engine --test-suite=config LABEL host)
amiom_add_test(NAME host_engine_seam COMMAND test_engine --test-suite=seam LABEL host)
amiom_add_test(NAME host_engine_watchdog COMMAND test_engine --test-suite=watchdog LABEL host)
amiom_add_test(NAME host_engine_requests COMMAND test_engine --test-suite=requests LABEL host)
amiom_add_test(NAME host_engine_protocol COMMAND test_engine --test-suite=protocol LABEL host)
amiom_add_test(NAME host_engine_grammar COMMAND test_engine --test-suite=grammar LABEL host)
amiom_add_test(NAME host_engine_score COMMAND test_engine --test-suite=score LABEL host)
amiom_add_test(NAME host_engine_kv COMMAND test_engine --test-suite=kv LABEL host)
amiom_add_test(NAME host_engine_prompt_cache COMMAND test_engine --test-suite=prompt_cache LABEL host)
amiom_add_test(NAME host_engine_cache_commands COMMAND test_engine --test-suite=cache_commands LABEL host)
amiom_add_test(NAME host_engine_cache_restore COMMAND test_engine --test-suite=cache_restore LABEL host)
amiom_add_test(NAME host_engine_cache_ssd COMMAND test_engine --test-suite=cache_ssd LABEL host)
amiom_add_test(NAME host_engine_cache_break COMMAND test_engine --test-suite=cache_break LABEL host)
amiom_add_test(NAME host_engine_render_check COMMAND test_engine --test-suite=render_check LABEL host)
amiom_add_test(NAME host_engine_cache_dump COMMAND test_engine --test-suite=cache_dump LABEL host)
amiom_add_test(NAME host_engine_memory COMMAND test_engine --test-suite=memory LABEL host)
amiom_add_test(NAME host_engine_rebar_diag COMMAND test_engine --test-suite=rebar_diag LABEL host)
amiom_add_test(NAME host_engine_sessions COMMAND test_engine --test-suite=sessions LABEL host)
amiom_add_test(NAME host_engine_batch COMMAND test_engine --test-suite=batch LABEL host)
amiom_add_test(NAME host_engine_process COMMAND test_engine --test-suite=process LABEL host)
# Alone under ctest -j: wall-clock bounds (exit within 2-3 s, cancel within 100-150 ms).
set_tests_properties(host_engine_process host_engine_protocol host_engine_requests PROPERTIES RUN_SERIAL TRUE)

# The engine reads only its own GGUF model flags/env vars.
amiom_add_test(NAME host_engine_grep COMMAND sh -c "! grep -rE '(TTIOM|AMIOM)_(CHECKPOINT|ISTA)_DIR' app src include"
               WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} LABEL host)

# Pure-host MultiSessionScheduler test executable: links only amiom_engine (proves HIP-free isolation).
add_executable(test_multi_session_sched_host test_multi_session_sched.cpp)
target_link_libraries(test_multi_session_sched_host
    PRIVATE
        amiom_test_main
        amiom_engine
)
amiom_add_test(NAME host_multi_session_sched
               COMMAND test_multi_session_sched_host --test-suite=host
               LABEL host)

# Pure-host smart points, DAG, exactness guard, and visual-span key test executable (strictly HIP-free).
add_executable(test_smart_points_and_keys test_smart_points_and_keys.cpp)
target_include_directories(test_smart_points_and_keys
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(test_smart_points_and_keys
    PRIVATE
        amiom_test_main
        amiom_engine
        amiom_prompt_cache
        amiom_deepseek_host
)
amiom_add_test(NAME host_smart_points_and_keys
               COMMAND test_smart_points_and_keys
               LABEL host)

# Pure-host PrefillCoalescer test executable: links only amiom_engine + amiom_prompt_cache (proves HIP-free isolation).
add_executable(test_prefill_coalescing_host test_prefill_coalescing.cpp)
target_include_directories(test_prefill_coalescing_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(test_prefill_coalescing_host
    PRIVATE
        amiom_test_main
        amiom_engine
        amiom_prompt_cache
)
amiom_add_test(NAME host_prefill_coalescing
               COMMAND test_prefill_coalescing_host --test-suite=host
               LABEL host)

# 1-GPU device test executable for MultiSessionRunner (links amiom_engine_device).
add_executable(test_multi_session_sched_device
    test_multi_session_sched.cpp
    support/synthetic_6l_fixture.hpp
)
target_compile_definitions(test_multi_session_sched_device PRIVATE AMIOM_WITH_DEVICE_RUNNER)
target_link_libraries(test_multi_session_sched_device
    PRIVATE
        amiom_test_main
        amiom_engine_device
)
amiom_add_test(NAME device_multi_session_sched
               COMMAND test_multi_session_sched_device --test-suite=device
               LABEL device GPUS 1)

# 1-GPU device test executable for PrefillCoalescer + MultiSessionRunner (links amiom_engine_device).
add_executable(test_prefill_coalescing_device
    test_prefill_coalescing.cpp
    support/synthetic_6l_fixture.hpp
)
target_include_directories(test_prefill_coalescing_device
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
target_compile_definitions(test_prefill_coalescing_device PRIVATE AMIOM_WITH_DEVICE_RUNNER)
target_link_libraries(test_prefill_coalescing_device
    PRIVATE
        amiom_test_main
        amiom_engine_device
        amiom_prompt_cache
)
amiom_add_test(NAME device_prefill_coalescing
               COMMAND test_prefill_coalescing_device --test-suite=device
               LABEL device GPUS 1)

# Pure-host exclusive 4x R9700 / 247 GiB memory ledger (WARM-START): links only amiom_engine (HIP-free).
add_executable(test_memory_ledger_amd test_memory_ledger_amd.cpp)
target_include_directories(test_memory_ledger_amd PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_memory_ledger_amd
    PRIVATE
        amiom_test_main
        amiom_engine
)
target_compile_definitions(test_memory_ledger_amd PRIVATE AMIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
amiom_add_test(NAME host_memory_ledger_amd COMMAND test_memory_ledger_amd --test-suite=memory_amd LABEL host)

# Pure-host non-blocking grammar draft trimming and commit (HIP-free).
add_executable(test_dspark_grammar_host test_dspark_grammar_host.cpp)
target_include_directories(test_dspark_grammar_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test
)
target_link_libraries(test_dspark_grammar_host
    PRIVATE
        amiom_test_main
        amiom_engine
        amiom_chat
        amiom_grammar
)
target_compile_definitions(test_dspark_grammar_host PRIVATE AMIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
amiom_add_test(NAME host_dspark_grammar COMMAND test_dspark_grammar_host LABEL host)

# Pure-host exact sample-and-match verifier (links only amiom_test_main + amiom_engine; HIP-free).
add_executable(test_dspark_verify_host test_dspark_verify_host.cpp)
target_include_directories(test_dspark_verify_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(test_dspark_verify_host
    PRIVATE
        amiom_test_main
        amiom_engine
)
amiom_add_test(NAME host_dspark_verify COMMAND test_dspark_verify_host LABEL host)

# Pure-host adaptive ragged-depth / concurrency gate (links only amiom_test_main + amiom_engine; HIP-free).
add_executable(test_dspark_gating_host test_dspark_gating.cpp)
target_link_libraries(test_dspark_gating_host
    PRIVATE
        amiom_test_main
        amiom_engine
)
amiom_add_test(NAME host_dspark_gating COMMAND test_dspark_gating_host --test-suite=host LABEL host)

# 1-GPU DsparkEngineRunner adaptive-gating integration (links amiom_engine_device + prompt cache/grammar).
add_executable(test_dspark_gating_device
    test_dspark_gating.cpp
)
target_compile_definitions(test_dspark_gating_device PRIVATE AMIOM_WITH_DEVICE_RUNNER)
target_include_directories(test_dspark_gating_device
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
        ${PROJECT_SOURCE_DIR}/test/models
        ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(test_dspark_gating_device
    PRIVATE
        amiom_test_main
        amiom_engine_device
        amiom_prompt_cache
        amiom_chat
        amiom_grammar
)
amiom_add_test(NAME device_dspark_gating COMMAND test_dspark_gating_device --test-suite=device LABEL device GPUS 1)

# 1-GPU DeviceBackend end-to-end test (links amiom_engine_device).
add_executable(test_device_backend test_device_backend.cpp)
target_include_directories(test_device_backend
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/loader
        ${PROJECT_SOURCE_DIR}/test/support
)
target_link_libraries(test_device_backend
    PRIVATE
        amiom_test_main
        amiom_engine_device
)
target_compile_definitions(test_device_backend PRIVATE AMIOM_BIN="$<TARGET_FILE:amiom>")
add_dependencies(test_device_backend amiom)
amiom_add_test(NAME device_engine_backend COMMAND test_device_backend --test-suite=device LABEL device GPUS 1)

# 4-GPU full-model DeviceBackend & build/amiom test against staged 1214 MXFP4 + --engram-file.
# Run: scripts/device-run --all-gpus --ram -- ctest --test-dir build -R '^model_engine_4gpu$' --output-on-failure
add_executable(test_engine_model_4gpu test_engine_model_4gpu.cpp)
target_include_directories(test_engine_model_4gpu
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
)
target_link_libraries(test_engine_model_4gpu
    PRIVATE
        amiom_test_main
        amiom_engine_device
)
target_compile_definitions(test_engine_model_4gpu PRIVATE AMIOM_BIN="$<TARGET_FILE:amiom>")
add_dependencies(test_engine_model_4gpu amiom)
amiom_add_test(NAME model_engine_4gpu
               COMMAND test_engine_model_4gpu --test-suite=model
               LABEL model GPUS 4 LOCKS ram
               NEEDS AMIOM_MODEL AMIOM_DATA_DIR)

# 4-GPU full-model quality, CED exactness, DSpark parity, and dual-model shared-engram acceptance test.
# Run: scripts/device-run --all-gpus --ram -- ctest --test-dir build -R '^model_quality_acceptance$' --output-on-failure
add_executable(test_model_quality_acceptance test_model_quality_acceptance.cpp)
target_include_directories(test_model_quality_acceptance
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
)
target_link_libraries(test_model_quality_acceptance
    PRIVATE
        amiom_test_main
        amiom_engine_device
)
target_compile_definitions(test_model_quality_acceptance PRIVATE AMIOM_BIN="$<TARGET_FILE:amiom>")
add_dependencies(test_model_quality_acceptance amiom)
amiom_add_test(NAME model_quality_acceptance
               COMMAND test_model_quality_acceptance --test-suite=model
               LABEL model GPUS 4 LOCKS ram
               NEEDS AMIOM_MODEL AMIOM_DATA_DIR)

# 4-GPU full-model 4x1M / 8x500K / 16x250K multi-session capacity, cap-16 queueing, and zero-stall soak test.
# Run: scripts/device-run --all-gpus --ram --timeout 5400 -- ctest --test-dir build -R '^model_multi_session_1214$' --output-on-failure
add_executable(test_model_multi_session_1214 test_model_multi_session_1214.cpp)
target_include_directories(test_model_multi_session_1214
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
)
target_link_libraries(test_model_multi_session_1214
    PRIVATE
        amiom_test_main
        amiom_engine_device
)
target_compile_definitions(test_model_multi_session_1214 PRIVATE AMIOM_BIN="$<TARGET_FILE:amiom>")
add_dependencies(test_model_multi_session_1214 amiom)
amiom_add_test(NAME model_multi_session_1214
               COMMAND test_model_multi_session_1214 --test-suite=model
               LABEL model GPUS 4 LOCKS ram
               NEEDS AMIOM_MODEL)

# 4-GPU full-model Prompt Cache, async SSD Tier spillover, restart, even/odd parity, and 4-way coalescing soak test.
# Run: scripts/device-run --all-gpus --ram --timeout 5400 -- ctest --test-dir build -R '^long_prompt_cache_soak_1214$' --output-on-failure
add_executable(test_long_prompt_cache_soak_1214 test_long_prompt_cache_soak_1214.cpp)
target_include_directories(test_long_prompt_cache_soak_1214
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
)
target_link_libraries(test_long_prompt_cache_soak_1214
    PRIVATE
        amiom_test_main
        amiom_engine_device
)
target_compile_definitions(test_long_prompt_cache_soak_1214 PRIVATE AMIOM_BIN="$<TARGET_FILE:amiom>")
add_dependencies(test_long_prompt_cache_soak_1214 amiom)
amiom_add_test(NAME long_prompt_cache_soak_1214
               COMMAND test_long_prompt_cache_soak_1214 --test-suite=long
               LABEL long GPUS 4 LOCKS ram
               NEEDS AMIOM_MODEL)
