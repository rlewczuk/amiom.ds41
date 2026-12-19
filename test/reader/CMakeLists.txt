# SPDX-License-Identifier: Apache-2.0

add_executable(test_reader
    reader_test.hpp
    test_calibration.cpp
    test_choice.cpp
    test_disks.cpp
    test_reader.cpp
    test_replicas.cpp
)

target_include_directories(test_reader
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_reader
    PRIVATE
        amiom_test_main
        amiom_reader
)

target_compile_definitions(test_reader
    PRIVATE
        AMIOM_TEST_TIMEOUT_FACTOR=${AMIOM_TEST_TIMEOUT_FACTOR}
)

amiom_add_test(NAME host_reader COMMAND test_reader LABEL host)
