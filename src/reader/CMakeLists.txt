# SPDX-License-Identifier: Apache-2.0

# O_DIRECT disk-pool reader, drive calibration, replica discovery, and sysfs disk mapping.
# Pure host, outside libamiom, zero HIP/ROCm deps.
add_library(amiom_reader STATIC
    calibration.cpp
    calibration.hpp
    choice.cpp
    choice.hpp
    disks.cpp
    disks.hpp
    reader.cpp
    replica_check.hpp
    replicas.cpp
    ${PROJECT_SOURCE_DIR}/include/amiom/reader/reader.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/reader/replicas.hpp
)

target_include_directories(amiom_reader
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(amiom_reader
    PUBLIC
        amiom_loader
        amiom_placement
    PRIVATE
        nlohmann_json::nlohmann_json
        Threads::Threads
)
