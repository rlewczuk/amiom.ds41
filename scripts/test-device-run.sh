#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Standalone host-runnable shell test suite for amiom.ds41 base scripts:
# scripts/device-run, scripts/check-style, scripts/clean-tmp, and scripts/test-writes.
# Uses isolated temporary directories and never touches production locks or temp dirs.

set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "$(realpath "$0")")" && pwd)
REPO_TOP=$(dirname "$SCRIPT_DIR")
DEVICE_RUN="$SCRIPT_DIR/device-run"

TMP_ROOT=$(mktemp -d "${TMPDIR:-/tmp}/amiom-script-test.XXXXXX")
trap 'chmod -R u+w "$TMP_ROOT" 2>/dev/null; rm -rf "$TMP_ROOT"' EXIT

PASS=0
FAIL=0

pass() { PASS=$((PASS + 1)); echo "PASS: $1"; }
fail() { FAIL=$((FAIL + 1)); echo "FAIL: $1: $2" >&2; }

assert_eq() {
    local name=$1 got=$2 want=$3
    if [ "$got" = "$want" ]; then
        pass "$name"
    else
        fail "$name" "got '$got', want '$want'"
    fi
}

# Helper: run device-run with an isolated lock dir and fast virtual second (200 ms).
new_lock_dir() {
    mktemp -d "$TMP_ROOT/locks.XXXXXX"
}

run_dr() {
    local ldir=$1; shift
    env -u AMIOM_GPUS_HELD -u AMIOM_LOCKS_HELD -u TTIOM_LOCKS_HELD \
        -u ROCR_VISIBLE_DEVICES -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES -u TTIOM_TMP_DIR \
        TTIOM_LOCK_DIR="$ldir" AMIOM_DEVICE_RUN_SECOND_MS=200 TTIOM_KILL_GRACE=2 \
        "$DEVICE_RUN" "$@"
}

# --- 1. Usage errors (64) and missing command (127, no lock taken) ---
test_usage_and_missing_cmd() {
    local ldir st
    ldir=$(new_lock_dir)

    run_dr "$ldir" --gpus 0 -- true >/dev/null 2>&1; st=$?
    assert_eq "gpus 0 exits 64" "$st" "64"

    run_dr "$ldir" --gpus 5 -- true >/dev/null 2>&1; st=$?
    assert_eq "gpus 5 exits 64" "$st" "64"

    run_dr "$ldir" true >/dev/null 2>&1; st=$?
    assert_eq "missing -- exits 64" "$st" "64"

    run_dr "$ldir" --gpus 1 -- >/dev/null 2>&1; st=$?
    assert_eq "no command exits 64" "$st" "64"

    # Hold all 4 locks; missing command must still exit 127 immediately without waiting.
    (
        exec 20>"$ldir/gpu0.lock" 21>"$ldir/gpu1.lock" 22>"$ldir/gpu2.lock" 23>"$ldir/gpu3.lock"
        flock -n 20 && flock -n 21 && flock -n 22 && flock -n 23
        run_dr "$ldir" --gpus 1 --wait 1 -- __nonexistent_cmd_amiom_test__ >/dev/null 2>&1
        exit $?
    ); st=$?
    assert_eq "missing cmd exits 127 without taking locks" "$st" "127"
}

# --- 2. Two concurrent --gpus 1 jobs run in parallel on distinct GPU indices ---
test_two_parallel_single_gpu() {
    local ldir out1 out2 ready1 ready2 go
    ldir=$(new_lock_dir)
    out1="$TMP_ROOT/p1.out"
    out2="$TMP_ROOT/p2.out"
    ready1="$TMP_ROOT/p1.ready"
    ready2="$TMP_ROOT/p2.ready"
    go="$TMP_ROOT/p.go"

    # Both jobs signal ready and wait for a shared barrier, proving true overlap.
    run_dr "$ldir" --gpus 1 -- bash -c '
        printf "%s|%s|%s|%s|%s\n" "$ROCR_VISIBLE_DEVICES" "${HIP_VISIBLE_DEVICES-__UNSET__}" "$AMIOM_GPUS_HELD" "$AMIOM_LOCKS_HELD" "$TTIOM_LOCKS_HELD" > "'"$out1"'"
        touch "'"$ready1"'"
        for _ in $(seq 1 100); do [ -f "'"$go"'" ] && break; sleep 0.05; done
    ' 2>/dev/null &
    local pid1=$!

    run_dr "$ldir" --gpus 1 -- bash -c '
        printf "%s|%s|%s|%s|%s\n" "$ROCR_VISIBLE_DEVICES" "${HIP_VISIBLE_DEVICES-__UNSET__}" "$AMIOM_GPUS_HELD" "$AMIOM_LOCKS_HELD" "$TTIOM_LOCKS_HELD" > "'"$out2"'"
        touch "'"$ready2"'"
        for _ in $(seq 1 100); do [ -f "'"$go"'" ] && break; sleep 0.05; done
    ' 2>/dev/null &
    local pid2=$!

    local i=0
    while [ ! -f "$ready1" ] || [ ! -f "$ready2" ]; do
        sleep 0.05
        i=$((i + 1))
        if [ "$i" -gt 100 ]; then break; fi
    done
    local both_ready=0
    [ -f "$ready1" ] && [ -f "$ready2" ] && both_ready=1
    touch "$go"
    wait "$pid1" "$pid2"

    assert_eq "two --gpus 1 jobs overlap in parallel" "$both_ready" "1"

    local r1 h1 g1 l1 t1 r2 h2 g2 l2 t2
    IFS='|' read -r r1 h1 g1 l1 t1 < "$out1"
    IFS='|' read -r r2 h2 g2 l2 t2 < "$out2"
    assert_eq "job1 HIP_VISIBLE_DEVICES unset" "$h1" "__UNSET__"
    assert_eq "job2 HIP_VISIBLE_DEVICES unset" "$h2" "__UNSET__"
    assert_eq "job1 ROCR matches lock slot" "gpu$r1" "$l1"
    assert_eq "job2 ROCR matches lock slot" "gpu$r2" "$l2"
    assert_eq "job1 AMIOM_GPUS_HELD=1" "$g1" "1"
    assert_eq "job1 AMIOM_LOCKS_HELD==TTIOM_LOCKS_HELD" "$l1" "$t1"
    if [ -n "$r1" ] && [ -n "$r2" ] && [ "$r1" != "$r2" ]; then
        pass "two --gpus 1 jobs get distinct GPU indices ($r1 vs $r2)"
    else
        fail "two --gpus 1 jobs get distinct GPU indices" "got '$r1' and '$r2'"
    fi
}

# --- 3. Five concurrent --gpus 1 jobs cap active concurrency at 4, busy waiter exits 75 ---
test_five_jobs_cap_and_busy_75() {
    local ldir active_dir go pids=() i
    ldir=$(new_lock_dir)
    active_dir="$TMP_ROOT/five_active"
    mkdir -p "$active_dir"
    go="$TMP_ROOT/five.go"

    # Launch 4 holders that stay active until $go exists.
    for i in 1 2 3 4; do
        run_dr "$ldir" --gpus 1 -- bash -c '
            touch "'"$active_dir"'/'"$i"'"
            for _ in $(seq 1 100); do [ -f "'"$go"'" ] && break; sleep 0.05; done
            rm -f "'"$active_dir"'/'"$i"'"
        ' 2>/dev/null &
        pids+=($!)
    done

    # Wait until all 4 are active.
    for _ in $(seq 1 100); do
        [ "$(ls -1 "$active_dir" | wc -l)" -eq 4 ] && break
        sleep 0.05
    done
    assert_eq "4 concurrent --gpus 1 jobs active" "$(ls -1 "$active_dir" | wc -l)" "4"

    # 5th job with short --wait 1 (200ms) must exit 75 and never become active.
    local st5
    run_dr "$ldir" --gpus 1 --wait 1 -- bash -c 'touch "'"$active_dir"'/5"' 2>/dev/null; st5=$?
    assert_eq "5th --gpus 1 waiter exits 75 when pool full" "$st5" "75"
    assert_eq "5th job did not run while 4 active" "$([ -f "$active_dir/5" ] && echo 1 || echo 0)" "0"

    # Now launch a 5th job with enough wait, then release the 4 holders; max active must stay <= 4.
    run_dr "$ldir" --gpus 1 --wait 20 -- bash -c '
        touch "'"$active_dir"'/5"
        sleep 0.1
        rm -f "'"$active_dir"'/5"
    ' 2>/dev/null &
    local pid5=$!
    sleep 0.15
    assert_eq "5th job blocked while 4 active" "$([ -f "$active_dir/5" ] && echo 1 || echo 0)" "0"

    touch "$go"
    wait "${pids[@]}" "$pid5"
    assert_eq "5th job completed after slot freed" "$?" "0"
}

# --- 4. --all-gpus acquires 0,1,2,3 exclusively against concurrent --gpus 1 without deadlock ---
test_all_gpus_exclusive() {
    local ldir log pids=() i
    ldir=$(new_lock_dir)
    log="$TMP_ROOT/all_gpus.log"

    # Start two --gpus 1 jobs, then --all-gpus, then two more --gpus 1 jobs.
    for i in 1 2; do
        run_dr "$ldir" --gpus 1 --wait 30 -- bash -c '
            echo "START g1_'"$i"' $ROCR_VISIBLE_DEVICES" >> "'"$log"'"
            sleep 0.25
            echo "END g1_'"$i"' $ROCR_VISIBLE_DEVICES" >> "'"$log"'"
        ' 2>/dev/null &
        pids+=($!)
    done

    sleep 0.05
    local all_env="$TMP_ROOT/all_gpus.env"
    run_dr "$ldir" --all-gpus --wait 30 -- bash -c '
        printf "%s|%s|%s|%s\n" "$ROCR_VISIBLE_DEVICES" "${HIP_VISIBLE_DEVICES-__UNSET__}" "$AMIOM_GPUS_HELD" "$AMIOM_LOCKS_HELD" > "'"$all_env"'"
        echo "START all $ROCR_VISIBLE_DEVICES" >> "'"$log"'"
        sleep 0.25
        echo "END all $ROCR_VISIBLE_DEVICES" >> "'"$log"'"
    ' 2>/dev/null &
    pids+=($!)

    sleep 0.05
    for i in 3 4; do
        run_dr "$ldir" --gpus 1 --wait 30 -- bash -c '
            echo "START g1_'"$i"' $ROCR_VISIBLE_DEVICES" >> "'"$log"'"
            sleep 0.15
            echo "END g1_'"$i"' $ROCR_VISIBLE_DEVICES" >> "'"$log"'"
        ' 2>/dev/null &
        pids+=($!)
    done

    local rc=0
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    assert_eq "--all-gpus + --gpus 1 all complete without deadlock" "$rc" "0"

    local r h g l
    IFS='|' read -r r h g l < "$all_env"
    assert_eq "--all-gpus ROCR_VISIBLE_DEVICES" "$r" "0,1,2,3"
    assert_eq "--all-gpus HIP_VISIBLE_DEVICES unset" "$h" "__UNSET__"
    assert_eq "--all-gpus AMIOM_GPUS_HELD" "$g" "4"
    assert_eq "--all-gpus AMIOM_LOCKS_HELD" "$l" "gpu0,gpu1,gpu2,gpu3"

    # Verify --all-gpus never overlapped with any g1 job.
    local overlap
    overlap=$(awk '
        $1 == "START" && $2 == "all" { in_all = 1; if (active > 0) bad = 1 }
        $1 == "END"   && $2 == "all" { in_all = 0 }
        $1 == "START" && $2 != "all" { active++; if (in_all) bad = 1 }
        $1 == "END"   && $2 != "all" { active-- }
        END { print bad + 0 }
    ' "$log")
    assert_eq "--all-gpus ran exclusively (no overlap with --gpus 1)" "$overlap" "0"
}

# --- 5. Concurrent --gpus 2 disjoint pairs & --gpus 2 + --all-gpus serialize without deadlock ---
test_gpus_2_disjoint_and_all_gpus() {
    local ldir out1 out2 ready1 ready2 go
    ldir=$(new_lock_dir)
    out1="$TMP_ROOT/g2_1.out"
    out2="$TMP_ROOT/g2_2.out"
    ready1="$TMP_ROOT/g2_1.ready"
    ready2="$TMP_ROOT/g2_2.ready"
    go="$TMP_ROOT/g2.go"

    run_dr "$ldir" --gpus 2 --wait 30 -- bash -c '
        echo "$ROCR_VISIBLE_DEVICES|$AMIOM_GPUS_HELD" > "'"$out1"'"
        touch "'"$ready1"'"
        for _ in $(seq 1 100); do [ -f "'"$go"'" ] && break; sleep 0.05; done
    ' 2>/dev/null &
    local p1=$!

    run_dr "$ldir" --gpus 2 --wait 30 -- bash -c '
        echo "$ROCR_VISIBLE_DEVICES|$AMIOM_GPUS_HELD" > "'"$out2"'"
        touch "'"$ready2"'"
        for _ in $(seq 1 100); do [ -f "'"$go"'" ] && break; sleep 0.05; done
    ' 2>/dev/null &
    local p2=$!

    for _ in $(seq 1 100); do
        [ -f "$ready1" ] && [ -f "$ready2" ] && break
        sleep 0.05
    done
    local both=0
    [ -f "$ready1" ] && [ -f "$ready2" ] && both=1
    touch "$go"
    wait "$p1" "$p2"

    assert_eq "two --gpus 2 jobs overlap in parallel" "$both" "1"

    local v1 g1 v2 g2
    IFS='|' read -r v1 g1 < "$out1"
    IFS='|' read -r v2 g2 < "$out2"
    assert_eq "--gpus 2 job1 AMIOM_GPUS_HELD=2" "$g1" "2"
    assert_eq "--gpus 2 job2 AMIOM_GPUS_HELD=2" "$g2" "2"
    local sorted_all
    sorted_all=$(printf '%s,%s\n' "$v1" "$v2" | tr ',' '\n' | sort -n | paste -sd,)
    assert_eq "two --gpus 2 jobs partition 0,1,2,3 disjointly" "$sorted_all" "0,1,2,3"

    # Now --gpus 2 + --all-gpus serialize without deadlock.
    local log="$TMP_ROOT/g2_all.log"
    run_dr "$ldir" --gpus 2 --wait 30 -- bash -c '
        echo "START g2" >> "'"$log"'"
        sleep 0.2
        echo "END g2" >> "'"$log"'"
    ' 2>/dev/null &
    local pa=$!
    sleep 0.05
    run_dr "$ldir" --all-gpus --wait 30 -- bash -c '
        echo "START all" >> "'"$log"'"
        sleep 0.2
        echo "END all" >> "'"$log"'"
    ' 2>/dev/null &
    local pb=$!
    local rc=0
    wait "$pa" || rc=1
    wait "$pb" || rc=1
    assert_eq "--gpus 2 + --all-gpus complete without deadlock" "$rc" "0"
    local overlap
    overlap=$(awk '
        $1 == "START" { active++; if (active > 1) bad = 1 }
        $1 == "END"   { active-- }
        END { print bad + 0 }
    ' "$log")
    assert_eq "--gpus 2 + --all-gpus serialize exclusively" "$overlap" "0"
}

# --- 6. Nested re-entrancy & lock-order / widening errors (64) ---
test_reentrancy_and_lock_order() {
    local ldir out st
    ldir=$(new_lock_dir)

    # Nested --gpus 1 inside --gpus 2 inherits locks and preserves env.
    out=$(run_dr "$ldir" --gpus 2 --ram -- bash -c '
        outer="$ROCR_VISIBLE_DEVICES|${HIP_VISIBLE_DEVICES-__UNSET__}|$AMIOM_GPUS_HELD|$AMIOM_LOCKS_HELD"
        inner=$("'"$DEVICE_RUN"'" --gpus 1 --ram -- bash -c '\''printf "%s|%s|%s|%s" "$ROCR_VISIBLE_DEVICES" "${HIP_VISIBLE_DEVICES-__UNSET__}" "$AMIOM_GPUS_HELD" "$AMIOM_LOCKS_HELD"'\'')
        printf "%s==%s\n" "$outer" "$inner"
    ' 2>/dev/null)
    local left=${out%%==*} right=${out#*==}
    assert_eq "nested device-run inherits GPU+RAM locks and preserves env" "$right" "$left"
    assert_eq "nested device-run keeps HIP_VISIBLE_DEVICES unset" "$left" "0,1|__UNSET__|2|gpu0,gpu1,ram"

    # Re-entrant call preserves explicit caller HIP_VISIBLE_DEVICES sub-scoping.
    out=$(run_dr "$ldir" --gpus 2 -- bash -c '
        HIP_VISIBLE_DEVICES=1 "'"$DEVICE_RUN"'" --gpus 1 -- bash -c '\''printf "%s|%s" "$ROCR_VISIBLE_DEVICES" "${HIP_VISIBLE_DEVICES-__UNSET__}"'\''
    ' 2>/dev/null)
    assert_eq "re-entrant device-run preserves caller HIP_VISIBLE_DEVICES" "$out" "0,1|1"

    # Requesting --gpus 1 while holding ram (without GPU) must exit 64.
    run_dr "$ldir" --ram -- "$DEVICE_RUN" --gpus 1 -- true >/dev/null 2>&1; st=$?
    assert_eq "requesting --gpus 1 while holding ram exits 64" "$st" "64"

    # Requesting --gpus 2 while holding 1 GPU must exit 64.
    run_dr "$ldir" --gpus 1 -- "$DEVICE_RUN" --gpus 2 -- true >/dev/null 2>&1; st=$?
    assert_eq "widening from 1 GPU to 2 GPUs exits 64" "$st" "64"
}

# --- 6b. Non-zero GPU slots export ROCR_VISIBLE_DEVICES and unset HIP/CUDA_VISIBLE_DEVICES ---
test_nonzero_slots_and_env_scrubbing() {
    local ldir out
    ldir=$(new_lock_dir)

    # Hold gpu0.lock -> --gpus 1 acquires slot 1, --gpus 2 acquires slots 1,2.
    out=$(
        exec 20>"$ldir/gpu0.lock"
        flock -n 20
        g1=$(run_dr "$ldir" --gpus 1 -- bash -c \
            'printf "%s|%s|%s|%s" "$ROCR_VISIBLE_DEVICES" "${HIP_VISIBLE_DEVICES-__UNSET__}" "${CUDA_VISIBLE_DEVICES-__UNSET__}" "$AMIOM_LOCKS_HELD"' 2>/dev/null)
        g2=$(run_dr "$ldir" --gpus 2 -- bash -c \
            'printf "%s|%s|%s|%s" "$ROCR_VISIBLE_DEVICES" "${HIP_VISIBLE_DEVICES-__UNSET__}" "${CUDA_VISIBLE_DEVICES-__UNSET__}" "$AMIOM_LOCKS_HELD"' 2>/dev/null)
        printf '%s==%s\n' "$g1" "$g2"
    )
    assert_eq "gpu0 held: --gpus 1 gets ROCR=1 with HIP/CUDA unset" "${out%%==*}" "1|__UNSET__|__UNSET__|gpu1"
    assert_eq "gpu0 held: --gpus 2 gets ROCR=1,2 with HIP/CUDA unset" "${out#*==}" "1,2|__UNSET__|__UNSET__|gpu1,gpu2"

    # Hold gpu0.lock and gpu2.lock -> --gpus 2 acquires slots 1,3; pre-set caller HIP/CUDA vars cleared.
    out=$(
        exec 20>"$ldir/gpu0.lock" 22>"$ldir/gpu2.lock"
        flock -n 20 && flock -n 22
        env -u AMIOM_GPUS_HELD -u AMIOM_LOCKS_HELD -u TTIOM_LOCKS_HELD -u TTIOM_TMP_DIR \
            TTIOM_LOCK_DIR="$ldir" AMIOM_DEVICE_RUN_SECOND_MS=200 TTIOM_KILL_GRACE=2 \
            ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0,2 CUDA_VISIBLE_DEVICES=2,3 \
            "$DEVICE_RUN" --gpus 2 -- bash -c \
            'printf "%s|%s|%s|%s" "$ROCR_VISIBLE_DEVICES" "${HIP_VISIBLE_DEVICES-__UNSET__}" "${CUDA_VISIBLE_DEVICES-__UNSET__}" "$AMIOM_LOCKS_HELD"' 2>/dev/null
    )
    assert_eq "gpu0+gpu2 held: --gpus 2 gets ROCR=1,3 and scrubs caller HIP/CUDA vars" "$out" "1,3|__UNSET__|__UNSET__|gpu1,gpu3"
}

# --- 7. Timeout (124 SIGTERM, 137 SIGKILL), real-second timeout, and no leaked lock FDs ---
test_timeouts_and_fd_cleanup() {
    local ldir st
    ldir=$(new_lock_dir)

    # SIGTERM path -> 124
    run_dr "$ldir" --gpus 1 --timeout 1 -- sleep 30 >/dev/null 2>&1; st=$?
    assert_eq "timeout SIGTERM exits 124" "$st" "124"

    # SIGKILL fallback (job ignores SIGTERM) -> 137
    run_dr "$ldir" --gpus 1 --timeout 1 -- bash -c 'trap "" TERM; sleep 30' >/dev/null 2>&1; st=$?
    assert_eq "timeout SIGKILL fallback exits 137" "$st" "137"

    # Real-second (1000 ms) timeout sanity check
    env -u AMIOM_GPUS_HELD -u AMIOM_LOCKS_HELD -u TTIOM_LOCKS_HELD \
        TTIOM_LOCK_DIR="$ldir" AMIOM_DEVICE_RUN_SECOND_MS=1000 \
        "$DEVICE_RUN" --gpus 1 --timeout 1 -- sleep 30 >/dev/null 2>&1; st=$?
    assert_eq "real-second timeout exits 124" "$st" "124"

    # Verify all 4 GPU locks and ram.lock are immediately free (no leaked FDs to grandchild).
    run_dr "$ldir" --gpus 1 -- bash -c 'sleep 2 </dev/null >/dev/null 2>&1 &' >/dev/null 2>&1
    local all_free=1
    for i in 0 1 2 3; do
        flock -n "$ldir/gpu${i}.lock" true || all_free=0
    done
    flock -n "$ldir/ram.lock" true || all_free=0
    assert_eq "locks immediately free after exit (no leaked FDs)" "$all_free" "1"
}

# --- 8. Signals to device-run (128+N) ---
test_signals() {
    local ldir st
    ldir=$(new_lock_dir)

    # SIGTERM while job running -> 143 (128+15)
    local ready="$TMP_ROOT/sig.ready"
    run_dr "$ldir" --gpus 1 --timeout 30 -- bash -c 'touch "'"$ready"'"; sleep 30' 2>/dev/null &
    local pid=$!
    for _ in $(seq 1 100); do [ -f "$ready" ] && break; sleep 0.05; done
    kill -TERM "$pid"
    wait "$pid"; st=$?
    assert_eq "SIGTERM to device-run exits 143" "$st" "143"

    # SIGTERM while waiting for busy locks -> 143 and job never runs
    local ran="$TMP_ROOT/sig_wait.ran"
    (
        exec 20>"$ldir/gpu0.lock" 21>"$ldir/gpu1.lock" 22>"$ldir/gpu2.lock" 23>"$ldir/gpu3.lock"
        flock -n 20 && flock -n 21 && flock -n 22 && flock -n 23
        run_dr "$ldir" --gpus 1 --wait 30 -- bash -c 'touch "'"$ran"'"' 2>/dev/null &
        local wp=$!
        sleep 0.2
        kill -TERM "$wp"
        wait "$wp"
        exit $?
    ); st=$?
    assert_eq "SIGTERM while waiting for lock exits 143" "$st" "143"
    assert_eq "job did not run after SIGTERM during wait" "$([ -f "$ran" ] && echo 1 || echo 0)" "0"
}

test_usage_and_missing_cmd
test_two_parallel_single_gpu
test_five_jobs_cap_and_busy_75
test_all_gpus_exclusive
test_gpus_2_disjoint_and_all_gpus
test_reentrancy_and_lock_order
test_nonzero_slots_and_env_scrubbing
test_timeouts_and_fd_cleanup
test_signals

# --- 9. scripts/check-style (git & git-less, clean/violation/--fix, .hip) ---
test_check_style() {
    local cs="$SCRIPT_DIR/check-style" st
    "$cs" --bad-arg >/dev/null 2>&1; st=$?
    assert_eq "check-style bad arg exits 64" "$st" "64"

    # Git-less fake Mirror
    local mirror="$TMP_ROOT/cs_mirror"
    mkdir -p "$mirror/scripts" "$mirror/src" "$mirror/third_party"
    cp "$cs" "$mirror/scripts/check-style"
    cp "$REPO_TOP/.clang-format" "$mirror/.clang-format"

    # Clean empty tree
    "$mirror/scripts/check-style" >/dev/null 2>&1; st=$?
    assert_eq "check-style git-less clean tree exits 0" "$st" "0"

    # Bad formatting in .cpp and .hip; third_party ignored
    printf 'int   foo(int   x){return x+1;}\n' > "$mirror/src/a.cpp"
    printf '__global__ void   k(float*  p){p[0]=1.0f;}\n' > "$mirror/src/k.hip"
    printf 'int   ignored(int   x){return x;}\n' > "$mirror/third_party/ig.cpp"

    "$mirror/scripts/check-style" >/dev/null 2>&1; st=$?
    assert_eq "check-style git-less violation exits 1" "$st" "1"

    "$mirror/scripts/check-style" --fix >/dev/null 2>&1; st=$?
    assert_eq "check-style git-less --fix exits 0" "$st" "0"

    "$mirror/scripts/check-style" >/dev/null 2>&1; st=$?
    assert_eq "check-style git-less clean after --fix exits 0" "$st" "0"

    # Git checkout
    local repo="$TMP_ROOT/cs_git"
    mkdir -p "$repo/scripts" "$repo/src"
    cp "$cs" "$repo/scripts/check-style"
    cp "$REPO_TOP/.clang-format" "$repo/.clang-format"
    git -C "$repo" init -q
    git -C "$repo" config user.email test@example.com
    git -C "$repo" config user.name Test
    printf 'int   bar(int   y){return y;}\n' > "$repo/src/b.hip"
    git -C "$repo" add .clang-format scripts/check-style src/b.hip
    git -C "$repo" commit -q -m init

    "$repo/scripts/check-style" >/dev/null 2>&1; st=$?
    assert_eq "check-style git violation exits 1" "$st" "1"

    "$repo/scripts/check-style" --fix >/dev/null 2>&1; st=$?
    assert_eq "check-style git --fix exits 0" "$st" "0"

    "$repo/scripts/check-style" >/dev/null 2>&1; st=$?
    assert_eq "check-style git clean after --fix exits 0" "$st" "0"
}

# --- 10. scripts/clean-tmp (Worktree/Mirror removal, main refused 64, in-use 75) ---
test_clean_tmp() {
    local ct="$SCRIPT_DIR/clean-tmp" st
    "$ct" extra_arg >/dev/null 2>&1; st=$?
    assert_eq "clean-tmp bad arg exits 64" "$st" "64"

    local tmp_base="$TMP_ROOT/ct_tmp" test_tmp_base="$TMP_ROOT/ct_test_tmp"
    mkdir -p "$tmp_base" "$test_tmp_base"

    # Main git checkout must be refused (64)
    local main_repo="$TMP_ROOT/ct_main"
    mkdir -p "$main_repo/scripts"
    cp "$ct" "$main_repo/scripts/clean-tmp"
    git -C "$main_repo" init -q
    git -C "$main_repo" config user.email test@example.com
    git -C "$main_repo" config user.name Test
    git -C "$main_repo" add scripts/clean-tmp
    git -C "$main_repo" commit -q -m init
    mkdir -p "$tmp_base/ct_main" "$test_tmp_base/ct_main"

    TTIOM_TMP_DIR="$tmp_base" TTIOM_TEST_TMP_DIR="$test_tmp_base" \
        "$main_repo/scripts/clean-tmp" >/dev/null 2>&1; st=$?
    assert_eq "clean-tmp refuses main checkout (64)" "$st" "64"
    assert_eq "clean-tmp main dir untouched" "$([ -d "$tmp_base/ct_main" ] && echo 1 || echo 0)" "1"

    # Git worktree: removes both temp dirs including 0555 read-only subdir
    local wt="$TMP_ROOT/.cswd/work/ISSUE1/repo1"
    mkdir -p "$(dirname "$wt")"
    git -C "$main_repo" worktree add -q -b wt1 "$wt"
    local wt_name="ISSUE1--repo1"
    mkdir -p "$tmp_base/$wt_name/ro" "$test_tmp_base/$wt_name"
    touch "$tmp_base/$wt_name/ro/f" "$test_tmp_base/$wt_name/g"
    chmod 0555 "$tmp_base/$wt_name/ro"

    TTIOM_TMP_DIR="$tmp_base" TTIOM_TEST_TMP_DIR="$test_tmp_base" \
        "$wt/scripts/clean-tmp" >/dev/null 2>&1; st=$?
    assert_eq "clean-tmp removes worktree temp dirs (0)" "$st" "0"
    assert_eq "clean-tmp removed TTIOM_TMP_DIR entry" "$([ -e "$tmp_base/$wt_name" ] && echo 1 || echo 0)" "0"
    assert_eq "clean-tmp removed TTIOM_TEST_TMP_DIR entry" "$([ -e "$test_tmp_base/$wt_name" ] && echo 1 || echo 0)" "0"

    # Git-less Mirror: removes both temp dirs, and refuses when in use (75)
    local mirror="$TMP_ROOT/.cswtmp/proj/ISSUE2/repo2"
    mkdir -p "$mirror/scripts"
    cp "$ct" "$mirror/scripts/clean-tmp"
    local m_name="ISSUE2--repo2"
    mkdir -p "$tmp_base/$m_name" "$test_tmp_base/$m_name"

    # Hold cwd inside $tmp_base/$m_name to trigger 75
    ( cd "$tmp_base/$m_name" && sleep 30 ) &
    local holder=$!
    sleep 0.1
    TTIOM_TMP_DIR="$tmp_base" TTIOM_TEST_TMP_DIR="$test_tmp_base" \
        "$mirror/scripts/clean-tmp" >/dev/null 2>&1; st=$?
    kill "$holder" 2>/dev/null; wait "$holder" 2>/dev/null || true
    assert_eq "clean-tmp refuses in-use dir (75)" "$st" "75"
    assert_eq "clean-tmp in-use dir untouched" "$([ -d "$tmp_base/$m_name" ] && echo 1 || echo 0)" "1"

    # Now free -> removes cleanly
    TTIOM_TMP_DIR="$tmp_base" TTIOM_TEST_TMP_DIR="$test_tmp_base" \
        "$mirror/scripts/clean-tmp" >/dev/null 2>&1; st=$?
    assert_eq "clean-tmp removes mirror temp dirs when free (0)" "$st" "0"
    assert_eq "clean-tmp removed mirror TTIOM_TMP_DIR entry" "$([ -e "$tmp_base/$m_name" ] && echo 1 || echo 0)" "0"
    assert_eq "clean-tmp removed mirror TTIOM_TEST_TMP_DIR entry" "$([ -e "$test_tmp_base/$m_name" ] && echo 1 || echo 0)" "0"
}

# --- 11. scripts/test-writes ---
test_writes_script() {
    local tw="$SCRIPT_DIR/test-writes" st out err
    "$tw" >/dev/null 2>&1; st=$?
    assert_eq "test-writes no args exits 64" "$st" "64"

    err=$("$tw" --bogus "$TMP_ROOT/empty.tsv" 2>&1 >/dev/null); st=$?
    assert_eq "test-writes --bogus exits 64" "$st" "64"
    assert_eq "test-writes --bogus prints usage to stderr" "$(printf '%s\n' "$err" | grep -c '^usage:')" "1"

    err=$("$tw" --no-budget 2>&1 >/dev/null); st=$?
    assert_eq "test-writes --no-budget missing FILE exits 64" "$st" "64"
    assert_eq "test-writes --no-budget missing FILE prints usage to stderr" "$(printf '%s\n' "$err" | grep -c '^usage:')" "1"

    err=$("$tw" "$TMP_ROOT/empty.tsv" extra 2>&1 >/dev/null); st=$?
    assert_eq "test-writes extra arg exits 64" "$st" "64"
    assert_eq "test-writes extra arg prints usage to stderr" "$(printf '%s\n' "$err" | grep -c '^usage:')" "1"

    local empty="$TMP_ROOT/empty.tsv"
    : > "$empty"
    out=$("$tw" "$empty"); st=$?
    assert_eq "test-writes empty file exits 0" "$st" "0"

    local tsv="$TMP_ROOT/writes.tsv"
    printf '%d\t%s\t%s\n' \
        $((10 << 20)) "test_a" "case_10m" \
        $((70 << 20)) "test_b" "case_70m" \
        $((1100 << 20)) "test_c" "-" \
        $((2100 << 20)) "test_gen" "fixture (generated)" \
        > "$tsv"
    out=$("$tw" "$tsv"); st=$?
    assert_eq "test-writes valid TSV exits 0" "$st" "0"
    assert_eq "test-writes flags case > 8 MiB" "$(printf '%s\n' "$out" | grep -c 'case_10m')" "1"
    assert_eq "test-writes flags case > 64 MiB opt-in limit" "$(printf '%s\n' "$out" | grep -c 'OVER THE 64 MiB OPT-IN LIMIT')" "1"
    assert_eq "test-writes flags run > 1024 MiB OVER BUDGET" "$(printf '%s\n' "$out" | grep -c 'budget 1024 MiB): OVER BUDGET')" "1"
    assert_eq "test-writes flags generated > 2048 MiB OVER BUDGET" "$(printf '%s\n' "$out" | grep -c 'budget 2048 MiB per cold run): OVER BUDGET')" "1"

    out=$("$tw" --no-budget "$tsv"); st=$?
    assert_eq "test-writes --no-budget exits 0" "$st" "0"
    assert_eq "test-writes --no-budget prints case > 8 MiB" "$(printf '%s\n' "$out" | grep -c 'case_10m')" "1"
    assert_eq "test-writes --no-budget prints case > 64 MiB" "$(printf '%s\n' "$out" | grep -c 'case_70m')" "1"
    assert_eq "test-writes --no-budget prints largest entry" "$(printf '%s\n' "$out" | grep -c 'test_c')" "1"
    assert_eq "test-writes --no-budget prints generated total without budget" "$(printf '%s\n' "$out" | grep -cx 'test-writes: generated inputs written: 2100.0 MiB')" "1"
    assert_eq "test-writes --no-budget prints run total without budget" "$(printf '%s\n' "$out" | grep -cx 'test-writes: the tests wrote 1180.0 MiB (disk 1180.0 + tmpfs 0.0)')" "1"
    assert_eq "test-writes --no-budget omits OVER THE 64 MiB OPT-IN LIMIT" "$(printf '%s\n' "$out" | grep -c 'OVER THE 64 MiB OPT-IN LIMIT')" "0"
    assert_eq "test-writes --no-budget omits OVER BUDGET" "$(printf '%s\n' "$out" | grep -c 'OVER BUDGET')" "0"
}

test_check_style
test_clean_tmp
test_writes_script

echo "Summary: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
