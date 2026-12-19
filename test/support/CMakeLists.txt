# SPDX-License-Identifier: Apache-2.0

# doctest's main with per-case timing and disk-write reporters (test_times.hpp),
# CPU time bounds (time_bound.hpp), and per-case TempDir (temp_dir.hpp).
add_library(amiom_test_main STATIC
    main.cpp
    subprocess.hpp
    test_times.hpp
    time_bound.hpp
    temp_dir.hpp
)

target_include_directories(amiom_test_main
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(amiom_test_main
    PUBLIC
        doctest::doctest
        nlohmann_json::nlohmann_json
)
