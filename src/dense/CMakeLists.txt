# SPDX-License-Identifier: Apache-2.0

# Pure-host dense utilities (routing, sampling, step validation, CPU affinity) and perf::Breakdown:
# host only, outside libamiom, zero HIP/ROCm/TTNN dependencies.
add_library(amiom_dense_host STATIC
        routing.cpp
        routing.hpp
        sampling.cpp
        sampling.hpp
        step_checks.cpp
        step_checks.hpp
        cpu_mask.cpp
        cpu_mask.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/dense/step.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/dense/sampling_types.hpp
        ${PROJECT_SOURCE_DIR}/include/amiom/perf/breakdown.hpp
)

target_include_directories(amiom_dense_host
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(amiom_dense_host
    PRIVATE
        Threads::Threads
)
