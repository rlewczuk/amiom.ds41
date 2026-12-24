# SPDX-License-Identifier: Apache-2.0

# Pure-host dense utility and perf::Breakdown tests (HIP-free, zero libamiom dependency).

add_executable(test_dense_routing test_dense_ffn_route_host.cpp)
target_include_directories(test_dense_routing PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_dense_routing PRIVATE amiom_dense_host amiom_test_main)
amiom_add_test(NAME host_dense_routing COMMAND test_dense_routing LABEL host)

add_executable(test_dense_sampling test_dense_head_sampling_host.cpp)
target_include_directories(test_dense_sampling PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_dense_sampling PRIVATE amiom_dense_host amiom_test_main)
amiom_add_test(NAME host_dense_sampling COMMAND test_dense_sampling --test-suite-exclude=long LABEL host)
# Full-vocabulary (129,280 × 10,000 draws × 9 settings) chi-square statistical checks (~200 CPU-s; >40 min under
# Valgrind). Fast default chi-square coverage remains in host_dense_sampling.
# Run: ctest --test-dir build -R '^long_dense_sampling_chi_square$' --output-on-failure
amiom_add_test(NAME long_dense_sampling_chi_square COMMAND test_dense_sampling --test-suite=long LABEL long)

add_executable(test_dense_step_checks test_dense_step_checks_host.cpp)
target_include_directories(test_dense_step_checks PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_dense_step_checks PRIVATE amiom_dense_host amiom_test_main)
amiom_add_test(NAME host_dense_step_checks COMMAND test_dense_step_checks LABEL host)

add_executable(test_dense_cpu_mask test_dense_cpu_mask_host.cpp)
target_include_directories(test_dense_cpu_mask PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_dense_cpu_mask PRIVATE amiom_dense_host amiom_test_main)
amiom_add_test(NAME host_dense_cpu_mask COMMAND test_dense_cpu_mask LABEL host)
