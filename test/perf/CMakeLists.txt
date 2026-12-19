# SPDX-License-Identifier: Apache-2.0

add_executable(test_opbench_host test_opbench_host.cpp)
target_link_libraries(test_opbench_host PRIVATE amiom_test_main)
amiom_add_test(NAME host_opbench_cli COMMAND test_opbench_host LABEL host)

add_executable(opbench opbench.cpp)
target_link_libraries(opbench PRIVATE libamiom)

# Kept out of quickcheck (LABEL model) so default runs stay fast; opt-in via:
#   scripts/device-run --gpus 1 -- ctest --test-dir build -R '^opbench$' -V
amiom_add_test(NAME opbench COMMAND opbench LABEL model GPUS 1 TIMEOUT 300)

# Verify --list never touches HIP on every quickcheck.
amiom_add_test(NAME host_opbench_list COMMAND opbench --list LABEL host)
set_property(TEST host_opbench_list APPEND PROPERTY ENVIRONMENT_MODIFICATION
             "HIP_VISIBLE_DEVICES=set:" "ROCR_VISIBLE_DEVICES=set:")
