#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# The command of every test that amiom_add_test() registers. Its command line is
# private to cmake/AmiomTest.cmake:
#
#   amiom-test-guard.sh --name TEST --timeout S [--wrap] [--take-locks]
#                       [--gpus N] [--needs VAR]... [--lock ram]... -- CMD [ARGS...]
#
# Skips the test (exit 77, SKIP_RETURN_CODE) when a --needs variable is empty,
# AMIOM_GPUS_HELD < N, or a --lock is missing from AMIOM_LOCKS_HELD / TTIOM_LOCKS_HELD.
# With --take-locks (AMIOM_TEST_TAKE_LOCKS=ON), missing locks are acquired by re-execing
# through scripts/device-run (--gpus N or --all-gpus, --ram, --timeout S,
# --wait ${AMIOM_TEST_LOCK_WAIT:-300}).
#
# Exports AMIOM_TEST_NAME=TEST and, with --wrap, prepends AMIOM_TEST_WRAPPER (split into
# words) to CMD. When AMIOM_TEST_WRITES names a file, runs CMD as a child and appends
# "<write_bytes>\tTEST\t-" from /proc/$$/io while propagating exit status and signals.

set -u

orig_args=("$@")
name= timeout= wrap= take_locks= gpus=0 needs=() locks=()
while [ $# -gt 0 ]; do
    case $1 in
        --name) name=$2; shift 2 ;;
        --timeout) timeout=$2; shift 2 ;;
        --wrap) wrap=1; shift ;;
        --take-locks) take_locks=1; shift ;;
        --gpus) gpus=$2; shift 2 ;;
        --needs) needs+=("$2"); shift 2 ;;
        --lock) locks+=("$2"); shift 2 ;;
        --) shift; break ;;
        *) echo "amiom-test-guard: unknown argument '$1'" >&2; exit 64 ;;
    esac
done
[ $# -gt 0 ] || { echo "amiom-test-guard: no command" >&2; exit 64; }
[[ $gpus =~ ^[0-4]$ ]] || { echo "amiom-test-guard: --gpus must be 0..4, got '$gpus'" >&2; exit 64; }

for var in "${needs[@]}"; do
    if [ -z "${!var:-}" ]; then
        echo "SKIP: $name needs $var"
        exit 77
    fi
done

held_raw=${AMIOM_LOCKS_HELD:-${TTIOM_LOCKS_HELD:-}}
IFS=$', \t' read -ra held <<< "$held_raw"
held_padded=" ${held[*]} "

held_gpus=0
if [ -n "${AMIOM_GPUS_HELD:-}" ] && [[ $AMIOM_GPUS_HELD =~ ^[0-4]$ ]]; then
    held_gpus=$AMIOM_GPUS_HELD
else
    for i in 0 1 2 3; do
        [[ $held_padded == *" gpu$i "* ]] && held_gpus=$((held_gpus + 1))
    done
fi

need_gpus=0
[ "$gpus" -gt "$held_gpus" ] && need_gpus=1

need_ram=0
for lock in "${locks[@]}"; do
    if [[ $held_padded != *" $lock "* ]]; then
        need_ram=1
    fi
done

if [ "$need_gpus" -ne 0 ] || [ "$need_ram" -ne 0 ]; then
    if [ -n "$take_locks" ]; then
        take=()
        if [ "$gpus" -eq 4 ]; then
            take+=(--all-gpus)
        elif [ "$gpus" -gt 0 ]; then
            take+=(--gpus "$gpus")
        fi
        for lock in "${locks[@]}"; do
            take+=("--$lock")
        done
        exec "$(dirname "$(realpath "$0")")/../scripts/device-run" "${take[@]}" \
            --timeout "$timeout" --wait "${AMIOM_TEST_LOCK_WAIT:-300}" -- "$0" "${orig_args[@]}"
    fi
    if [ "$need_gpus" -ne 0 ]; then
        echo "SKIP: $name needs $gpus GPU(s) (AMIOM_GPUS_HELD=$held_gpus); run it through scripts/device-run --gpus $gpus"
    else
        echo "SKIP: $name needs the ram lock; run it through scripts/device-run --ram"
    fi
    exit 77
fi

export AMIOM_TEST_NAME=$name
cmd=("$@")
if [ -n "$wrap" ] && [ -n "${AMIOM_TEST_WRAPPER:-}" ]; then
    read -ra wrapper <<< "$AMIOM_TEST_WRAPPER"
    cmd=("${wrapper[@]}" "$@")
fi

[ -n "${AMIOM_TEST_WRITES:-}" ] || exec "${cmd[@]}"

written() {
    local field value
    while read -r field value; do
        [ "$field" != write_bytes: ] || { echo "$value"; return; }
    done < /proc/$$/io
    echo 0
}

child=
trap '[ -z "$child" ] || kill -TERM "$child" 2>/dev/null' TERM
trap '[ -z "$child" ] || kill -INT "$child" 2>/dev/null' INT

before=$(written)
(trap - INT QUIT; exec "${cmd[@]}") <&0 &
child=$!
while :; do
    wait "$child"; status=$?
    kill -0 "$child" 2>/dev/null || break
done
child=
bytes=$(($(written) - before))
[ "$bytes" -ge 0 ] || bytes=0

printf '%s\t%s\t-\n' "$bytes" "$name" >> "$AMIOM_TEST_WRITES"

# Propagate fatal signals the same way exec would show them to ctest.
signal=$((status - 128))
if [ "$signal" -ge 1 ] && [ "$signal" -le 64 ] && [[ ! " 17 18 19 20 21 22 23 28 " =~ " $signal " ]]; then
    trap - "$signal" 2>/dev/null
    kill -s "$signal" $$ 2>/dev/null
fi
exit "$status"
