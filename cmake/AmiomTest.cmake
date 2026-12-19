# SPDX-License-Identifier: Apache-2.0
#
# amiom_add_test(): how every test in amiom.ds41 is registered.
#
#   amiom_add_test(NAME <n> COMMAND <cmd> [args...] LABEL host|device|model|long
#                  [GPUS <1..4>] [TIMEOUT <s>] [LOCKS ram] [NEEDS AMIOM_<X> ...]
#                  [WORKING_DIRECTORY <dir>])
#
# - Every test runs through cmake/amiom-test-guard.sh, which skips it (exit 77,
#   SKIP_RETURN_CODE) when a NEEDS variable is empty, AMIOM_GPUS_HELD < GPUS, or
#   ram is missing from AMIOM_LOCKS_HELD/TTIOM_LOCKS_HELD. In a build configured
#   with AMIOM_TEST_TAKE_LOCKS=ON, the guard re-execs through scripts/device-run
#   to take the missing locks.
# - LABEL device implies GPUS 1 when GPUS is omitted. GPUS accepts 1..4.
# - TIMEOUT defaults to 180 s (host, device), 5400 s (long), or 10800 s (model),
#   multiplied by AMIOM_TEST_TIMEOUT_FACTOR. With AMIOM_TEST_TAKE_LOCKS=ON, tests
#   that require GPUs or LOCKS get 660 s extra ctest TIMEOUT (300 s lock wait +
#   300 s second lock wait + 30 s kill grace + 30 s slack) so device-run stops the
#   test before ctest kills it.
# - When COMMAND starts with a non-imported executable target of this project,
#   the guard receives --wrap (prepending AMIOM_TEST_WRAPPER when set) and runs
#   $<TARGET_FILE:<target>>.

include_guard(GLOBAL)
include(${CMAKE_CURRENT_LIST_DIR}/AmiomOptions.cmake)

function(amiom_add_test)
    cmake_parse_arguments(PARSE_ARGV 0 arg "" "NAME;LABEL;GPUS;TIMEOUT;WORKING_DIRECTORY" "COMMAND;LOCKS;NEEDS")
    set(where "amiom_add_test(${arg_NAME})")
    if(arg_UNPARSED_ARGUMENTS)
        list(JOIN arg_UNPARSED_ARGUMENTS " " unexpected)
        message(FATAL_ERROR "${where}: unexpected arguments: ${unexpected}")
    endif()
    foreach(keyword IN LISTS arg_KEYWORDS_MISSING_VALUES)
        message(FATAL_ERROR "${where}: ${keyword} has no value")
    endforeach()
    foreach(keyword NAME COMMAND)
        if("${arg_${keyword}}" STREQUAL "")
            message(FATAL_ERROR "${where}: ${keyword} is missing")
        endif()
    endforeach()
    if("${arg_LABEL}" STREQUAL "")
        message(FATAL_ERROR "${where}: LABEL is missing; use one of host, device, model, long")
    endif()
    _amiom_require_one_of("${where}" LABEL "${arg_LABEL}" host device model long)

    set(guard_args --name ${arg_NAME})
    get_property(path_options GLOBAL PROPERTY _amiom_path_options)
    foreach(option IN LISTS arg_NEEDS)
        _amiom_require_one_of("${where}" NEEDS "${option}" ${path_options})
        list(APPEND guard_args --needs ${option})
    endforeach()

    set(gpus 0)
    if(NOT "${arg_GPUS}" STREQUAL "")
        if(NOT arg_GPUS MATCHES "^[1-4]$")
            message(FATAL_ERROR "${where}: GPUS ${arg_GPUS} must be an integer from 1 to 4")
        endif()
        if(arg_LABEL STREQUAL "host")
            message(FATAL_ERROR "${where}: LABEL host cannot request GPUS")
        endif()
        set(gpus ${arg_GPUS})
    elseif(arg_LABEL STREQUAL "device")
        set(gpus 1)
    endif()
    if(gpus GREATER 0)
        list(APPEND guard_args --gpus ${gpus})
    endif()

    foreach(lock IN LISTS arg_LOCKS)
        _amiom_require_one_of("${where}" LOCKS "${lock}" ram)
    endforeach()
    if("ram" IN_LIST arg_LOCKS)
        list(APPEND guard_args --lock ram)
    endif()

    set(timeout_host 180)
    set(timeout_device 180)
    set(timeout_model 10800)
    set(timeout_long 5400)
    set(timeout ${timeout_${arg_LABEL}})
    if(NOT "${arg_TIMEOUT}" STREQUAL "")
        if(NOT arg_TIMEOUT MATCHES "^[1-9][0-9]*$")
            message(FATAL_ERROR "${where}: TIMEOUT ${arg_TIMEOUT} is not a positive integer")
        endif()
        set(timeout ${arg_TIMEOUT})
    endif()
    math(EXPR timeout "${timeout} * ${AMIOM_TEST_TIMEOUT_FACTOR}")
    list(APPEND guard_args --timeout ${timeout})

    set(needs_locks FALSE)
    if(gpus GREATER 0 OR NOT "${arg_LOCKS}" STREQUAL "")
        set(needs_locks TRUE)
    endif()
    if(AMIOM_TEST_TAKE_LOCKS AND needs_locks)
        list(APPEND guard_args --take-locks)
        math(EXPR timeout "${timeout} + 660")
    endif()

    set(command ${arg_COMMAND})
    list(POP_FRONT command program)
    if(TARGET ${program})
        get_target_property(type ${program} TYPE)
        if(type STREQUAL "EXECUTABLE")
            get_target_property(imported ${program} IMPORTED)
            if(NOT imported)
                list(APPEND guard_args --wrap)
            endif()
            set(program $<TARGET_FILE:${program}>)
        endif()
    endif()

    set(directory)
    if(NOT "${arg_WORKING_DIRECTORY}" STREQUAL "")
        set(directory WORKING_DIRECTORY ${arg_WORKING_DIRECTORY})
    endif()
    add_test(NAME ${arg_NAME}
        COMMAND ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/amiom-test-guard.sh ${guard_args} -- ${program} ${command}
        ${directory})
    set_tests_properties(${arg_NAME} PROPERTIES LABELS ${arg_LABEL} TIMEOUT ${timeout} SKIP_RETURN_CODE 77)

    set(environment)
    foreach(option IN LISTS path_options)
        if(NOT "${${option}}" STREQUAL "")
            list(APPEND environment "${option}=set:${${option}}")
        endif()
    endforeach()
    if(NOT "${environment}" STREQUAL "")
        set_property(TEST ${arg_NAME} PROPERTY ENVIRONMENT_MODIFICATION ${environment})
    endif()
endfunction()

function(_amiom_require_one_of where keyword value)
    if(NOT value IN_LIST ARGN)
        list(JOIN ARGN ", " allowed)
        message(FATAL_ERROR "${where}: ${keyword} ${value} is not one of ${allowed}")
    endif()
endfunction()

# Per-checkout temp directory name under TTIOM_TMP_DIR and TTIOM_TEST_TMP_DIR, matching
# scripts/lib/machine.sh and scripts/clean-tmp.
function(amiom_checkout_name source_dir out_var)
    file(REAL_PATH "${source_dir}" _amiom_source_real)
    if(_amiom_source_real MATCHES "^.*/(\\.cswtmp/[^/]+|\\.cswd/work)/(.+)$")
        string(REPLACE "/" "--" _amiom_checkout_name "${CMAKE_MATCH_2}")
    else()
        cmake_path(GET _amiom_source_real FILENAME _amiom_checkout_name)
    endif()
    set(${out_var} "${_amiom_checkout_name}" PARENT_SCOPE)
endfunction()
