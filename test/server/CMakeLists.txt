# SPDX-License-Identifier: Apache-2.0

# The scripted fake engine: build/test/server/amiom-fake-engine, on amiom_protocol only.
add_executable(amiom_fake_engine
        fake_engine/config.cpp
        fake_engine/config.hpp
        fake_engine/main.cpp
        fake_engine/model.cpp
        fake_engine/model.hpp
        fake_engine/script.cpp
        fake_engine/script.hpp
)
set_target_properties(amiom_fake_engine PROPERTIES OUTPUT_NAME amiom-fake-engine)
target_compile_definitions(amiom_fake_engine PRIVATE AMIOM_PROJECT_VERSION="${PROJECT_VERSION}")
target_link_libraries(amiom_fake_engine PRIVATE amiom_protocol nlohmann_json::nlohmann_json Threads::Threads)

# The server's tests, one executable shared by every server suite.
add_executable(test_server
        constrained_helpers.hpp
        e2e_helpers.hpp
        fake_engine_command.hpp
        fake_scripts.hpp
        handler_probe.hpp
        http_fixture.hpp
        json_schema_check.cpp
        json_schema_check.hpp
        responses_keys.hpp
        run_fixture.hpp
        scheduler_route.hpp
        server_render.hpp
        spec_keys.hpp
        sse.hpp
        test_cache.cpp
        test_cache_api.cpp
        test_cache_api_e2e.cpp
        test_cache_break.cpp
        test_cache_break_e2e.cpp
        test_chat_completions.cpp
        test_client.cpp
        test_client.hpp
        test_command_line.cpp
        test_config.cpp
        test_constrained_e2e.cpp
        test_fake_engine.cpp
        test_generation.cpp
        test_http_binary.cpp
        test_http_connections.cpp
        test_http_framing.cpp
        test_http_limits.cpp
        test_http_logs.cpp
        test_http_server.cpp
        test_http_writers.cpp
        test_json_schema_check.cpp
        test_log.cpp
        test_model_identity_e2e.cpp
        test_render_check.cpp
        test_responses.cpp
        test_responses_compact.cpp
        test_run.cpp
        test_scheduler.cpp
        test_supervisor.cpp
        test_tls.cpp
        tls_cert.cpp
        tls_cert.hpp
)

# Parent death (test_supervisor.cpp): a process with a Supervisor that the test can SIGKILL.
add_executable(amiom_supervisor_parent supervisor_parent.cpp)
target_link_libraries(amiom_supervisor_parent PRIVATE amiom_server)
# Child setup (test_supervisor.cpp): records the child's /proc status just before it execs the fake.
add_executable(amiom_exec_status exec_status.cpp)

# The process cases run build/amiom-server through test/support/subprocess.hpp (from amiom_test_main).
add_dependencies(test_server amiom amiom-server amiom_fake_engine amiom_supervisor_parent amiom_exec_status)
target_compile_definitions(test_server
    PRIVATE
        AMIOM_BIN="$<TARGET_FILE:amiom>"
        AMIOM_SERVER_BIN="$<TARGET_FILE:amiom-server>"
        AMIOM_FAKE_ENGINE_BIN="$<TARGET_FILE:amiom_fake_engine>"
        AMIOM_SUPERVISOR_PARENT_BIN="$<TARGET_FILE:amiom_supervisor_parent>"
        AMIOM_EXEC_STATUS_BIN="$<TARGET_FILE:amiom_exec_status>"
        AMIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
        AMIOM_PROJECT_VERSION="${PROJECT_VERSION}"
)

target_link_libraries(test_server
    PRIVATE
        amiom_test_main
        amiom_server
        amiom_protocol
        amiom_grammar
)

amiom_add_test(NAME host_server_config COMMAND test_server --test-suite=config LABEL host)
amiom_add_test(NAME host_server_http COMMAND test_server --test-suite=http LABEL host)
amiom_add_test(NAME host_fake_engine COMMAND test_server --test-suite=fake_engine LABEL host)
amiom_add_test(NAME host_server_tls COMMAND test_server --test-suite=tls LABEL host)
amiom_add_test(NAME host_server_supervisor COMMAND test_server --test-suite=supervisor LABEL host)
amiom_add_test(NAME host_server_scheduler COMMAND test_server --test-suite=scheduler LABEL host)
amiom_add_test(NAME host_server_run COMMAND test_server --test-suite=run LABEL host)
amiom_add_test(NAME host_server_generation COMMAND test_server --test-suite=generation LABEL host)
amiom_add_test(NAME host_server_chat_completions COMMAND test_server --test-suite=chat_completions LABEL host)
amiom_add_test(NAME host_server_chat_completions_e2e COMMAND test_server --test-suite=chat_completions_e2e LABEL host)
amiom_add_test(NAME host_server_responses COMMAND test_server --test-suite=responses LABEL host)
amiom_add_test(NAME host_server_responses_e2e COMMAND test_server --test-suite=responses_e2e LABEL host)
amiom_add_test(NAME host_server_responses_compact COMMAND test_server --test-suite=responses_compact LABEL host)
amiom_add_test(NAME host_server_cache_break COMMAND test_server --test-suite=cache_break LABEL host)
amiom_add_test(NAME host_server_cache_break_e2e COMMAND test_server --test-suite=cache_break_e2e LABEL host)
amiom_add_test(NAME host_server_render_check COMMAND test_server --test-suite=render_check,render_check_e2e LABEL host)
amiom_add_test(NAME host_server_cache COMMAND test_server --test-suite=cache_identity,cache_e2e LABEL host)
amiom_add_test(NAME host_server_cache_api COMMAND test_server --test-suite=cache_api LABEL host)
amiom_add_test(NAME host_server_cache_api_e2e COMMAND test_server --test-suite=cache_api_e2e LABEL host)
amiom_add_test(NAME host_server_model_identity_e2e COMMAND test_server --test-suite=model_identity_e2e LABEL host)
amiom_add_test(NAME host_server_constrained_e2e COMMAND test_server --test-suite=constrained_e2e,json_schema_check
        LABEL host)

# 1214 prompt/tool/DSML protocol-gate & additive Protocol 6 telemetry regression suite (host-only, HIP-free).
add_executable(host_server_1214_parity
        test_1214_parity.cpp
        test_client.cpp
        test_client.hpp
)
add_dependencies(host_server_1214_parity amiom_fake_engine)
target_compile_definitions(host_server_1214_parity
    PRIVATE
        AMIOM_FAKE_ENGINE_BIN="$<TARGET_FILE:amiom_fake_engine>"
)
target_link_libraries(host_server_1214_parity
    PRIVATE
        amiom_test_main
        amiom_server
        amiom_protocol
        amiom_chat
        amiom_grammar
)
amiom_add_test(NAME host_server_1214_parity COMMAND host_server_1214_parity LABEL host)

# Zero-HIP / zero-libamiom / zero-Python linkage & PATH-stripped runtime serving audit.
amiom_add_test(NAME host_server_runtime_audit
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/test_runtime_audit.sh
                $<TARGET_FILE:amiom-server>
                $<TARGET_FILE:test_server>
                $<TARGET_FILE:amiom>
                "$<TARGET_PROPERTY:amiom_server,LINK_LIBRARIES>"
                ${PROJECT_SOURCE_DIR}
        LABEL host)

# 1-GPU HTTP & OpenSSL TLS E2E test supervising real build/amiom (HIP-free test binary).
add_executable(device_server_e2e
        test_device_server_e2e.cpp
        test_client.cpp
        test_client.hpp
        tls_cert.cpp
        tls_cert.hpp
)
add_dependencies(device_server_e2e amiom amiom-server)
target_include_directories(device_server_e2e PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(device_server_e2e
    PRIVATE
        AMIOM_BIN="$<TARGET_FILE:amiom>"
        AMIOM_SERVER_BIN="$<TARGET_FILE:amiom-server>"
)
target_link_libraries(device_server_e2e
    PRIVATE
        amiom_test_main
        amiom_tokenizer
        nlohmann_json::nlohmann_json
        OpenSSL::SSL
        OpenSSL::Crypto
        Threads::Threads
)
amiom_add_test(NAME device_server_e2e COMMAND device_server_e2e LABEL device GPUS 1)

# 4-GPU full-model HTTP & OpenSSL TLS E2E test against staged 1214 MXFP4 + --engram-file (HIP-free test binary).
# Run: scripts/device-run --all-gpus --ram -- ctest --test-dir build -R '^model_server_4gpu$' --output-on-failure
add_executable(model_server_4gpu
        test_model_server_4gpu.cpp
        test_client.cpp
        test_client.hpp
        tls_cert.cpp
        tls_cert.hpp
)
add_dependencies(model_server_4gpu amiom amiom-server)
target_compile_definitions(model_server_4gpu
    PRIVATE
        AMIOM_BIN="$<TARGET_FILE:amiom>"
        AMIOM_SERVER_BIN="$<TARGET_FILE:amiom-server>"
)
target_link_libraries(model_server_4gpu
    PRIVATE
        amiom_test_main
        nlohmann_json::nlohmann_json
        OpenSSL::SSL
        OpenSSL::Crypto
        Threads::Threads
)
amiom_add_test(NAME model_server_4gpu
               COMMAND model_server_4gpu --test-suite=model
               LABEL model GPUS 4 LOCKS ram
               NEEDS AMIOM_MODEL)

# Their timing bounds go through slack(), which sanitizer builds (AMIOM_TEST_TIMEOUT_FACTOR 3) must widen too.
set_property(TEST
        host_server_1214_parity
        host_server_config
        host_server_http
        host_fake_engine
        host_server_tls
        host_server_supervisor
        host_server_scheduler
        host_server_run
        host_server_generation
        host_server_chat_completions
        host_server_chat_completions_e2e
        host_server_responses
        host_server_responses_e2e
        host_server_responses_compact
        host_server_cache_break
        host_server_cache_break_e2e
        host_server_render_check
        host_server_cache
        host_server_cache_api
        host_server_cache_api_e2e
        host_server_model_identity_e2e
        host_server_constrained_e2e
        APPEND PROPERTY ENVIRONMENT "AMIOM_TEST_TIMEOUT_FACTOR=${AMIOM_TEST_TIMEOUT_FACTOR}")
