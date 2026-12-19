#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Host test suite for scripts/profile-summary: offline CSV aggregation,
# sorting, formatting, error handling, and live-mode wrapper behavior
# (via a fake rocprofv3 shim on PATH).

set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "$(realpath "$0")")" && pwd)
REPO_TOP=$(cd "$SCRIPT_DIR/../.." && pwd)
PROFILE_SUMMARY="$REPO_TOP/scripts/profile-summary"

TMP_ROOT=$(mktemp -d "${TMPDIR:-/tmp}/amiom-profile-summary-test.XXXXXX")
trap 'rm -rf "$TMP_ROOT"' EXIT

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

assert_ne() {
    local name=$1 got=$2 not_want=$3
    if [ "$got" != "$not_want" ]; then
        pass "$name"
    else
        fail "$name" "unexpectedly got '$got'"
    fi
}

assert_contains() {
    local name=$1 haystack=$2 needle=$3
    if [[ "$haystack" == *"$needle"* ]]; then
        pass "$name"
    else
        fail "$name" "expected output to contain '$needle', got:\n$haystack"
    fi
}

# Collapse runs of spaces to single space and trim leading/trailing space.
norm_line() {
    awk '{$1=$1; print}'
}

# Create fixture CSV matching rocprofv3 --kernel-trace --output-format csv schema.
# Put smaller-total kernel first to verify descending total_us sort.
FIXTURE_CSV="$TMP_ROOT/sample_kernel_trace.csv"
cat > "$FIXTURE_CSV" <<'EOF'
"Kind","Agent_Id","Queue_Id","Stream_Id","Thread_Id","Dispatch_Id","Kernel_Id","Kernel_Name","Correlation_Id","Start_Timestamp","End_Timestamp","LDS_Block_Size","Scratch_Size","VGPR_Count","Accum_VGPR_Count","SGPR_Count","Workgroup_Size_X","Workgroup_Size_Y","Workgroup_Size_Z","Grid_Size_X","Grid_Size_Y","Grid_Size_Z"
"KERNEL_DISPATCH","Agent 1",1,1,100,1,5,"__amd_rocclr_fillBufferUnAligned",1,100,10100,0,0,8,0,128,256,1,1,8192,1,1
"KERNEL_DISPATCH","Agent 1",1,1,100,2,5,"__amd_rocclr_fillBufferUnAligned",2,200,20200,0,0,8,0,128,256,1,1,8192,1,1
"KERNEL_DISPATCH","Agent 1",1,1,100,3,5,"__amd_rocclr_fillBufferUnAligned",3,300,10300,0,0,8,0,128,256,1,1,8192,1,1
"KERNEL_DISPATCH","Agent 1",1,1,100,4,21,"amiom::ops::detail::(anonymous namespace)::add_f32_kernel(float const*, float const*, float*, unsigned long)",4,1000,21000,0,0,16,0,128,256,1,1,1048576,1,1
"KERNEL_DISPATCH","Agent 1",1,1,100,5,21,"amiom::ops::detail::(anonymous namespace)::add_f32_kernel(float const*, float const*, float*, unsigned long)",5,30000,70000,0,0,16,0,128,256,1,1,1048576,1,1
EOF

# --- 1. --help ---
out=$("$PROFILE_SUMMARY" --help 2>&1); st=$?
assert_eq "--help exits 0" "$st" "0"
assert_contains "--help mentions Usage" "$out" "Usage"

# --- 2. Offline CSV parsing, aggregation, sorting ---
out=$("$PROFILE_SUMMARY" "$FIXTURE_CSV" 2>&1); st=$?
assert_eq "offline fixture exits 0" "$st" "0"

line1=$(printf '%s\n' "$out" | sed -n '1p' | norm_line)
line2=$(printf '%s\n' "$out" | sed -n '2p' | norm_line)
line3=$(printf '%s\n' "$out" | sed -n '3p' | norm_line)
line_count=$(printf '%s\n' "$out" | wc -l)

assert_eq "offline output has 3 lines" "$line_count" "3"
assert_eq "header columns" "$line1" "kernel calls total_us mean_us min_us max_us pct"
assert_eq "top row (add_f32_kernel, sorted desc)" "$line2" \
    "amiom::ops::detail::(anonymous namespace)::add_f32_kernel(float const*, float const*, float*, unsigned long) 2 60.00 30.00 20.00 40.00 60.0%"
assert_eq "second row (fillBufferUnAligned)" "$line3" \
    "__amd_rocclr_fillBufferUnAligned 3 40.00 13.33 10.00 20.00 40.0%"

# --- 3. Header-only (zero rows) CSV ---
HEADER_ONLY_CSV="$TMP_ROOT/header_only.csv"
head -n 1 "$FIXTURE_CSV" > "$HEADER_ONLY_CSV"
out=$("$PROFILE_SUMMARY" "$HEADER_ONLY_CSV" 2>&1); st=$?
assert_eq "header-only CSV exits 0" "$st" "0"
assert_eq "header-only CSV prints header" "$(printf '%s\n' "$out" | sed -n '1p' | norm_line)" \
    "kernel calls total_us mean_us min_us max_us pct"
assert_eq "header-only CSV has 1 line" "$(printf '%s\n' "$out" | wc -l)" "1"

# --- 4. Invalid inputs and CLI errors ---
"$PROFILE_SUMMARY" >/dev/null 2>&1; st=$?
assert_ne "no args exits non-zero" "$st" "0"

"$PROFILE_SUMMARY" --bogus >/dev/null 2>&1; st=$?
assert_ne "unknown flag exits non-zero" "$st" "0"

"$PROFILE_SUMMARY" "$TMP_ROOT/does_not_exist.csv" >/dev/null 2>&1; st=$?
assert_ne "missing CSV exits non-zero" "$st" "0"

EMPTY_CSV="$TMP_ROOT/empty.csv"
: > "$EMPTY_CSV"
"$PROFILE_SUMMARY" "$EMPTY_CSV" >/dev/null 2>&1; st=$?
assert_ne "empty file exits non-zero" "$st" "0"

BAD_COLS_CSV="$TMP_ROOT/bad_cols.csv"
printf 'foo,bar\n1,2\n' > "$BAD_COLS_CSV"
"$PROFILE_SUMMARY" "$BAD_COLS_CSV" >/dev/null 2>&1; st=$?
assert_ne "missing required columns exits non-zero" "$st" "0"

"$PROFILE_SUMMARY" --out >/dev/null 2>&1; st=$?
assert_ne "--out without value exits non-zero" "$st" "0"

"$PROFILE_SUMMARY" -- >/dev/null 2>&1; st=$?
assert_ne "-- without command exits non-zero" "$st" "0"

# --- 5. Live mode with fake rocprofv3 on PATH ---
FAKE_BIN="$TMP_ROOT/fake_bin"
mkdir -p "$FAKE_BIN"
cat > "$FAKE_BIN/rocprofv3" <<EOF
#!/usr/bin/env bash
set -euo pipefail
out_dir=""
while [ \$# -gt 0 ]; do
    case "\$1" in
        -d|--output-directory) out_dir="\$2"; shift 2 ;;
        --) shift; break ;;
        *) shift ;;
    esac
done
mkdir -p "\$out_dir/testhost"
mkdir -p .rocprofv3
cp "$FIXTURE_CSV" "\$out_dir/testhost/999_kernel_trace.csv"
"\$@"
EOF
chmod +x "$FAKE_BIN/rocprofv3"

# 5a. Live mode without --out: cleans up temp dir under TMPDIR and empty .rocprofv3 in CWD
LIVE_TMP="$TMP_ROOT/live_tmp"
LIVE_CWD="$TMP_ROOT/live_cwd"
mkdir -p "$LIVE_TMP" "$LIVE_CWD"
out=$(cd "$LIVE_CWD" && PATH="$FAKE_BIN:$PATH" TTIOM_TMP_DIR="" TMPDIR="$LIVE_TMP" "$PROFILE_SUMMARY" -- true 2>&1); st=$?
assert_eq "live mode without --out exits 0" "$st" "0"
assert_contains "live mode prints add_f32_kernel" "$out" "add_f32_kernel"
leftover=$(find "$LIVE_TMP" -mindepth 1 | wc -l)
assert_eq "live mode without --out leaves no temp files" "$leftover" "0"
cwd_leftover=$(find "$LIVE_CWD" -mindepth 1 | wc -l)
assert_eq "live mode leaves no stray .rocprofv3 in CWD" "$cwd_leftover" "0"

# 5b. Live mode with --out: keeps output CSV
LIVE_OUT="$TMP_ROOT/live_out"
out=$(PATH="$FAKE_BIN:$PATH" "$PROFILE_SUMMARY" --out "$LIVE_OUT" -- true 2>&1); st=$?
assert_eq "live mode with --out exits 0" "$st" "0"
assert_contains "live mode with --out prints add_f32_kernel" "$out" "add_f32_kernel"
if [ -f "$LIVE_OUT/testhost/999_kernel_trace.csv" ]; then
    pass "live mode with --out preserves trace CSV"
else
    fail "live mode with --out preserves trace CSV" "missing $LIVE_OUT/testhost/999_kernel_trace.csv"
fi

# 5c. Live mode propagates child exit code
PATH="$FAKE_BIN:$PATH" TTIOM_TMP_DIR="" TMPDIR="$LIVE_TMP" "$PROFILE_SUMMARY" -- bash -c 'exit 42' >/dev/null 2>&1; st=$?
assert_eq "live mode propagates child exit 42" "$st" "42"
leftover=$(find "$LIVE_TMP" -mindepth 1 | wc -l)
assert_eq "live mode cleans up temp dir on child failure" "$leftover" "0"

echo "=== Summary: $PASS passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
