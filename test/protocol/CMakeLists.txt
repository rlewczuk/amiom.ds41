# SPDX-License-Identifier: Apache-2.0

# amiom_protocol's tests. They read docs/ENGINE-JSONL.md and test/data/protocol/ from the
# source tree and write nothing.
add_executable(test_protocol
        protocol_test.hpp
        test_codes.cpp
        test_doc_lines.cpp
        test_event.cpp
        test_golden.cpp
        test_line_splitter.cpp
        test_never_throws.cpp
        test_request.cpp
        test_stop.cpp
)

target_link_libraries(test_protocol
    PRIVATE
        amiom_test_main
        amiom_protocol
)

target_compile_definitions(test_protocol
    PRIVATE
        AMIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)

amiom_add_test(NAME host_protocol COMMAND test_protocol LABEL host)

# Protocol 6 conformance scenarios against build/amiom --fake-backend and amiom-fake-engine.
# Each suite's scenarios run concurrently (~7 s each, ~14 s total). Writes nothing.
add_executable(test_conformance
        conformance/driver.cpp
        conformance/driver.hpp
        conformance/test_conformance.cpp
)
target_link_libraries(test_conformance
    PRIVATE
        amiom_test_main
        amiom_protocol
)
add_dependencies(test_conformance amiom amiom_fake_engine)
target_compile_definitions(test_conformance
    PRIVATE
        AMIOM_BIN="$<TARGET_FILE:amiom>"
        AMIOM_FAKE_ENGINE_BIN="$<TARGET_FILE:amiom_fake_engine>"
        AMIOM_TEST_TIMEOUT_FACTOR=${AMIOM_TEST_TIMEOUT_FACTOR}
)
amiom_add_test(NAME host_protocol_conformance COMMAND test_conformance LABEL host)
# The driver's timing bounds are multiplied by this factor, which sanitizer builds raise.
set_property(TEST host_protocol_conformance APPEND PROPERTY ENVIRONMENT
        "AMIOM_TEST_TIMEOUT_FACTOR=${AMIOM_TEST_TIMEOUT_FACTOR}")
