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

add_executable(test_types shim/test_types.cpp)
target_link_libraries(test_types PRIVATE libamiom amiom_test_main)
amiom_add_test(NAME test_types COMMAND test_types LABEL host)

add_executable(test_runtime_host shim/test_runtime_host.cpp)
target_link_libraries(test_runtime_host PRIVATE libamiom amiom_test_main)
amiom_add_test(NAME test_runtime_host COMMAND test_runtime_host LABEL host)

add_executable(test_runtime_device shim/test_runtime_device.cpp)
target_link_libraries(test_runtime_device PRIVATE libamiom amiom_test_main)
amiom_add_test(NAME test_runtime_device COMMAND test_runtime_device LABEL device GPUS 1)

add_executable(test_runtime_multigpu shim/test_runtime_multigpu.cpp)
target_link_libraries(test_runtime_multigpu PRIVATE libamiom amiom_test_main)
amiom_add_test(NAME test_runtime_multigpu COMMAND test_runtime_multigpu LABEL device GPUS 2)

add_subdirectory(cache)
add_subdirectory(chat)
add_subdirectory(dense)
add_subdirectory(engine)
add_subdirectory(engram)
add_subdirectory(grammar)
add_subdirectory(host)
add_subdirectory(hostcache)
add_subdirectory(loader)
add_subdirectory(models)
add_subdirectory(ops)
add_subdirectory(perf)
add_subdirectory(placement)
add_subdirectory(prompt_cache)
add_subdirectory(server)
add_subdirectory(protocol)
add_subdirectory(reader)
add_subdirectory(scripts)
add_subdirectory(tokenizer)
