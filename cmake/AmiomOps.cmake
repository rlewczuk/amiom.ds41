# SPDX-License-Identifier: Apache-2.0
#
# amiom_add_op(): register a custom op's host C++ and AOT HIP kernel sources
# into libamiom.
#
#   amiom_add_op(<name>
#     [SOURCES <host-cpp-or-hpp-files...>]
#     [KERNELS <hip-files...>])
#
# - Resolves relative paths against CMAKE_CURRENT_SOURCE_DIR.
# - Marks KERNELS with LANGUAGE HIP so CMake compiles them AOT for
#   CMAKE_HIP_ARCHITECTURES (e.g. gfx1201).
# - Applies -Wall -Wextra per source file so both host and device sources get
#   project warnings cleanly.

include_guard(GLOBAL)

function(amiom_add_op name)
    if("${name}" STREQUAL "")
        message(FATAL_ERROR "amiom_add_op: op name is missing")
    endif()

    cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "SOURCES;KERNELS")
    set(where "amiom_add_op(${name})")

    if(arg_UNPARSED_ARGUMENTS)
        list(JOIN arg_UNPARSED_ARGUMENTS " " unexpected)
        message(FATAL_ERROR "${where}: unexpected arguments: ${unexpected}")
    endif()
    foreach(keyword IN LISTS arg_KEYWORDS_MISSING_VALUES)
        message(FATAL_ERROR "${where}: ${keyword} has no value")
    endforeach()
    if(NOT arg_SOURCES AND NOT arg_KERNELS)
        message(FATAL_ERROR "${where}: at least one of SOURCES or KERNELS is required")
    endif()

    set(resolved_sources)
    foreach(src IN LISTS arg_SOURCES)
        if(IS_ABSOLUTE "${src}")
            list(APPEND resolved_sources "${src}")
        else()
            list(APPEND resolved_sources "${CMAKE_CURRENT_SOURCE_DIR}/${src}")
        endif()
    endforeach()

    set(resolved_kernels)
    foreach(kern IN LISTS arg_KERNELS)
        if(IS_ABSOLUTE "${kern}")
            list(APPEND resolved_kernels "${kern}")
        else()
            list(APPEND resolved_kernels "${CMAKE_CURRENT_SOURCE_DIR}/${kern}")
        endif()
    endforeach()

    if(resolved_kernels)
        if(NOT CMAKE_HIP_ARCHITECTURES)
            message(FATAL_ERROR "${where}: CMAKE_HIP_ARCHITECTURES must be set for AOT HIP compilation")
        endif()
        set_property(SOURCE ${resolved_kernels} TARGET_DIRECTORY libamiom PROPERTY LANGUAGE HIP)
    endif()

    set(all_op_files ${resolved_sources} ${resolved_kernels})
    set_property(SOURCE ${all_op_files} TARGET_DIRECTORY libamiom APPEND PROPERTY COMPILE_OPTIONS -Wall -Wextra)
    target_sources(libamiom PRIVATE ${all_op_files})
endfunction()
