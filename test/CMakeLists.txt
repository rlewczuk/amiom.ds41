# SPDX-License-Identifier: Apache-2.0

add_executable(test_smoke_host test_smoke_host.cpp)
target_link_libraries(test_smoke_host PRIVATE libamiom amiom_test_main)
amiom_add_test(NAME test_smoke_host COMMAND test_smoke_host LABEL host)

add_executable(test_smoke_device test_smoke_device.cpp)
target_link_libraries(test_smoke_device PRIVATE libamiom amiom_test_main)
amiom_add_test(NAME test_smoke_device COMMAND test_smoke_device LABEL device GPUS 1)

add_executable(test_smoke_multigpu test_smoke_multigpu.cpp)
target_link_libraries(test_smoke_multigpu PRIVATE libamiom amiom_test_main)
amiom_add_test(NAME test_smoke_multigpu COMMAND test_smoke_multigpu LABEL device GPUS 2)
