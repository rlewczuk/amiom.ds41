# SPDX-License-Identifier: Apache-2.0

add_executable(test_op_add test_add.cpp)
target_include_directories(test_op_add PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_add PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_add COMMAND test_op_add --test-suite=host LABEL host)
amiom_add_test(NAME device_op_add COMMAND test_op_add --test-suite=device LABEL device GPUS 1)

add_executable(test_op_matmul test_matmul.cpp)
target_include_directories(test_op_matmul PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_matmul PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_matmul COMMAND test_op_matmul --test-suite=host LABEL host)
amiom_add_test(NAME device_op_matmul COMMAND test_op_matmul --test-suite=device LABEL device GPUS 1)
