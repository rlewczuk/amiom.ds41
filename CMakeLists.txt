# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.22)

if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
    set(CMAKE_HIP_ARCHITECTURES "gfx1201" CACHE STRING "AMD GPU target architectures")
endif()

project(amiom
    VERSION 0.0.1
    DESCRIPTION "Inference engine for DeepSeek-V4.1-Flash on AMD RDNA4 GPUs"
    LANGUAGES CXX C
)

# Host sanitizer linker flags (e.g. -fsanitize=address,undefined) and CMAKE_LINKER_TYPE=MOLD
# break amdclang++'s CMakeTestHIPCompiler try-compile (duplicate libclang_rt symbols / unsupported
# HIP linker type). Strip them only during enable_language(HIP) so host-only ASan/TSan presets and
# configure_build's mold linker configure cleanly.
set(_amiom_saved_exe_linker_flags "${CMAKE_EXE_LINKER_FLAGS}")
set(_amiom_saved_linker_type "${CMAKE_LINKER_TYPE}")
string(REGEX REPLACE "-fsanitize=[^ ]+" "" CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS}")
set(CMAKE_LINKER_TYPE "")
enable_language(HIP)
# AOT HIP objects embed fatbins and only need libamdhip64 (hip::host) at link time,
# so keep CXX as the preferred linker language for targets linking libamiom. This lets
# mold (CMAKE_LINKER_TYPE=MOLD) and host ASan/TSan presets link cleanly with GCC.
set(CMAKE_HIP_LINKER_PREFERENCE 10)
set(CMAKE_HIP_LINKER_PREFERENCE_PROPAGATES 0)
set(CMAKE_EXE_LINKER_FLAGS "${_amiom_saved_exe_linker_flags}")
set(CMAKE_LINKER_TYPE "${_amiom_saved_linker_type}")
unset(_amiom_saved_exe_linker_flags)
unset(_amiom_saved_linker_type)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
    list(APPEND CMAKE_PREFIX_PATH "$ENV{ROCM_PATH}")
endif()
list(APPEND CMAKE_PREFIX_PATH "/opt/rocm")

include(${PROJECT_SOURCE_DIR}/cmake/AmiomOptions.cmake)
include(${PROJECT_SOURCE_DIR}/cmake/AmiomOps.cmake)
include(${PROJECT_SOURCE_DIR}/cmake/AmiomTest.cmake)

find_package(hip CONFIG REQUIRED)
find_package(hipblaslt CONFIG REQUIRED)
find_package(rocblas CONFIG REQUIRED)
find_package(nlohmann_json 3.11 CONFIG REQUIRED)
find_package(Threads REQUIRED)
find_package(OpenSSL 3.0 REQUIRED)
find_package(ZLIB REQUIRED)

set(_amiom_build_info_cpp "${CMAKE_BINARY_DIR}/generated/build_info.cpp")
set_source_files_properties("${_amiom_build_info_cpp}" PROPERTIES GENERATED TRUE)

add_custom_target(amiom_build_info ALL
    COMMAND ${CMAKE_COMMAND}
        -DSOURCE_DIR=${PROJECT_SOURCE_DIR}
        -DOUT=${_amiom_build_info_cpp}
        -DVERSION=${PROJECT_VERSION}
        -P ${PROJECT_SOURCE_DIR}/cmake/AmiomBuildInfo.cmake
    BYPRODUCTS "${_amiom_build_info_cpp}"
    COMMENT "Recording the build info"
    VERBATIM
)

add_library(amiom_build_info_lib STATIC
    include/amiom/amiom.hpp
    src/amiom.cpp
    "${_amiom_build_info_cpp}"
)

add_dependencies(amiom_build_info_lib amiom_build_info)

target_include_directories(amiom_build_info_lib
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)

add_library(amiom_types STATIC
    include/amiom/dtype.hpp
    include/amiom/shape.hpp
    src/shim/dtype.cpp
    src/shim/shape.cpp
)

target_include_directories(amiom_types
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)

add_subdirectory(src/loader)

add_library(libamiom STATIC
    include/amiom/buffer.hpp
    include/amiom/device.hpp
    include/amiom/error.hpp
    include/amiom/event.hpp
    include/amiom/graph.hpp
    include/amiom/layout.hpp
    include/amiom/ops/add.hpp
    include/amiom/ops/linear.hpp
    include/amiom/ops/matmul.hpp
    include/amiom/ops/moe_ggml_quants.hpp
    include/amiom/stream.hpp
    include/amiom/tensor.hpp
    src/shim/buffer.cpp
    src/shim/device.cpp
    src/shim/error.cpp
    src/shim/event.cpp
    src/shim/graph.cpp
    src/shim/stream.cpp
    src/shim/tensor.cpp
)

set_target_properties(libamiom PROPERTIES
    OUTPUT_NAME amiom
)

target_include_directories(libamiom
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(libamiom
    PUBLIC
        amiom_build_info_lib
        amiom_types
        amiom_loader
        hip::host
        roc::hipblaslt
        roc::rocblas
        nlohmann_json::nlohmann_json
)

add_subdirectory(src/tokenizer)
add_subdirectory(src/placement)
add_subdirectory(src/reader)
add_subdirectory(src/host)
add_subdirectory(src/hostcache)
add_subdirectory(src/prompt_cache)
add_subdirectory(src/dense)
add_subdirectory(src/engram)
add_subdirectory(src/models/deepseek)
add_subdirectory(src/cache)
add_subdirectory(src/moe)
add_subdirectory(src/ops)
add_subdirectory(src/protocol)
add_subdirectory(src/grammar)
add_subdirectory(src/chat)
add_subdirectory(src/engine)
add_subdirectory(src/server)

add_executable(amiom app/main.cpp)

target_include_directories(amiom
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(amiom
    PRIVATE
        amiom_engine
        amiom_engine_device
        Threads::Threads
)

add_executable(amiom-server app/server_main.cpp)
target_link_libraries(amiom-server PRIVATE amiom_server)

include(CTest)
if(BUILD_TESTING)
    find_package(doctest CONFIG QUIET)
    if(NOT doctest_FOUND)
        message(FATAL_ERROR
            "doctest was not found. On Ubuntu, install it with:\n"
            "  sudo apt update && sudo apt install doctest-dev\n"
            "Then rerun CMake."
        )
    endif()

    add_subdirectory(test/support)
    add_subdirectory(test)
endif()
