# SPDX-License-Identifier: Apache-2.0
#
# cmake -DOBJDUMP=<objdump> -DFILES=<file1|file2|...> -P check-no-avx512.cmake
#
# Disassembles each binary/archive in FILES with objdump -d --no-show-raw-insn and fails
# if any disassembled instruction line uses zmm registers, AVX-512VL upper registers
# (xmm16-xmm31, ymm16-ymm31), AVX-512 opmask registers (k0-k7), AVX-512 instructions
# (vdpbf16ps, vpopcnt*, k-mask ops, EVEX), or AVX-VNNI instructions
# (vpdpbusd/vpdpwssd/...). Symbol headers and trailing '# ...' comments are stripped so
# function names containing "avx512" or "k0" never cause false positives.

foreach(var OBJDUMP FILES)
    if("${${var}}" STREQUAL "")
        message(FATAL_ERROR "${var} is not set")
    endif()
endforeach()

find_program(AWK_EXECUTABLE NAMES awk gawk mawk)
if(NOT AWK_EXECUTABLE)
    message(FATAL_ERROR "awk not found")
endif()

string(REPLACE "|" ";" FILES "${FILES}")
set(bad_lines "")
set(files_checked 0)
set(insns_checked 0)

set(awk_script [=[
/^[ \t]*[0-9a-fA-F]+:[ \t]+/ {
    insn = $0
    sub(/^[ \t]*[0-9a-fA-F]+:[ \t]+/, "", insn)
    sub(/#.*$/, "", insn)
    insns++
    if (insn ~ /%zmm[0-9]+/ ||
        insn ~ /%[xy]mm(1[6-9]|2[0-9]|3[01])([^0-9a-zA-Z_]|$)/ ||
        insn ~ /%k[0-7]([^0-9a-zA-Z_]|$)/ ||
        insn ~ /\{k[0-7]\}/ ||
        insn ~ /(^|[ \t])(vdpbf16ps|vpopcnt[bwdq]|vpdp(busd|busds|wssd|wssds|bsud|bsuds|buud|buuds|bssd|bssds)|k(mov|not|and|andn|or|xor|xnor|add|shiftl|shiftr|test|ortest|unpck)[bwdq]|vpternlog[dq]|(vcompress|vexpand)(ps|pd|b|w|d|q)|evexprefix)([ \t]|$)/) {
        if (bad < 20) {
            printf "BAD: %s\n", insn
        }
        bad++
    }
}
END {
    printf "COUNT: %d %d\n", insns, bad
}
]=])

foreach(f IN LISTS FILES)
    if(NOT EXISTS "${f}")
        message(FATAL_ERROR "file not found: ${f}")
    endif()
    execute_process(
        COMMAND "${OBJDUMP}" -d --no-show-raw-insn "${f}"
        COMMAND "${AWK_EXECUTABLE}" "${awk_script}"
        OUTPUT_VARIABLE out
        RESULTS_VARIABLE rcs
    )
    list(GET rcs 0 rc0)
    list(GET rcs 1 rc1)
    if(NOT rc0 EQUAL 0)
        message(FATAL_ERROR "${OBJDUMP} -d --no-show-raw-insn ${f} failed (${rc0})")
    endif()
    if(NOT rc1 EQUAL 0)
        message(FATAL_ERROR "awk failed on ${f} (${rc1})")
    endif()
    math(EXPR files_checked "${files_checked} + 1")

    string(REPLACE "\n" ";" lines "${out}")
    foreach(line IN LISTS lines)
        if(line MATCHES "^BAD: (.*)$")
            list(APPEND bad_lines "${f}: ${CMAKE_MATCH_1}")
        elseif(line MATCHES "^COUNT: ([0-9]+) ([0-9]+)$")
            math(EXPR insns_checked "${insns_checked} + ${CMAKE_MATCH_1}")
        endif()
    endforeach()
endforeach()

if(bad_lines)
    list(JOIN bad_lines "\n  " bad_text)
    message(FATAL_ERROR "Forbidden AVX-512 / AVX-VNNI instruction(s) found:\n  ${bad_text}")
endif()
if(insns_checked EQUAL 0)
    message(FATAL_ERROR "No disassembled instructions checked across ${files_checked} file(s)")
endif()
message(STATUS "${files_checked} file(s), ${insns_checked} instruction(s) checked: zero AVX-512/AVX-VNNI")
