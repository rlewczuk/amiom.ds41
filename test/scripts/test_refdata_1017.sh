#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Host test for scripts/stage-refdata-1017 and staged 1017 reference data.
#
#   test/scripts/test_refdata_1017.sh             verify $AMIOM_DATA_DIR (writes 0 B)
#   test/scripts/test_refdata_1017.sh --selftest  offline synthetic unit tests

set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "$(realpath "$0")")" && pwd)
REPO_TOP=$(cd "$SCRIPT_DIR/../.." && pwd)
STAGE_SCRIPT="$REPO_TOP/scripts/stage-refdata-1017"

TMP_ROOT=""

cleanup_selftest() {
    if [ -n "$TMP_ROOT" ] && [ -e "$TMP_ROOT" ]; then
        chmod -R u+w "$TMP_ROOT" 2>/dev/null || true
        rm -rf "$TMP_ROOT"
    fi
}

run_selftest() {
    TMP_ROOT=$(mktemp -d "${TMPDIR:-/tmp}/amiom-refdata-1017-test.XXXXXX")
    trap cleanup_selftest EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    local tmp_root="$TMP_ROOT"

    local pass_count=0 fail_count=0

    pass() { pass_count=$((pass_count + 1)); echo "PASS: $1"; }
    fail() { fail_count=$((fail_count + 1)); echo "FAIL: $1: $2" >&2; }

    assert_eq() {
        local name=$1 got=$2 want=$3
        if [ "$got" = "$want" ]; then
            pass "$name"
        else
            fail "$name" "got '$got', want '$want'"
        fi
    }

    assert_contains() {
        local name=$1 haystack=$2 needle=$3
        if [[ "$haystack" == *"$needle"* ]]; then
            pass "$name"
        else
            fail "$name" "expected output to contain '$needle', got: $haystack"
        fi
    }

    # Build a valid synthetic staged tree matching the 1017 layout & permissions.
    make_valid_staged_tree() {
        local dst=$1
        mkdir -p \
            "$dst/refdata/kernels/rounding" \
            "$dst/refdata/kernels/gemm" \
            "$dst/refdata/kernels/sparse_attn" \
            "$dst/refdata/kernels/sinkhorn" \
            "$dst/refdata/model/small/noengram/checkpoint" \
            "$dst/refdata/model/small/noengram/r0" \
            "$dst/refdata/model/small/noengram/r1" \
            "$dst/refdata/model/small/engram/checkpoint" \
            "$dst/refdata/model/small/engram/r0" \
            "$dst/refdata/model/small/engram/r1" \
            "$dst/calibration"

        printf '# Refdata README\n' > "$dst/refdata/README.md"
        local k
        for k in rounding gemm sparse_attn sinkhorn; do
            printf '{"set":"kernels/%s"}\n' "$k" > "$dst/refdata/kernels/$k/manifest.json"
            printf 'dummy-%s\n' "$k" > "$dst/refdata/kernels/$k/case0.safetensors"
        done
        local m
        for m in noengram engram; do
            printf '{"set":"model/small/%s"}\n' "$m" > "$dst/refdata/model/small/$m/manifest.json"
            printf 'ckpt-%s\n' "$m" > "$dst/refdata/model/small/$m/checkpoint/weights.safetensors"
            printf 'r0-%s\n' "$m" > "$dst/refdata/model/small/$m/r0/top.safetensors"
            printf 'r1-%s\n' "$m" > "$dst/refdata/model/small/$m/r1/top.safetensors"
        done
        (
            cd "$dst/refdata"
            find README.md kernels model/small -type f | LC_ALL=C sort | xargs sha256sum > SHA256SUMS.1017
        )

        printf '{"tokens":100}\n' > "$dst/calibration/calibration.json"
        printf '{"id":0}\n' > "$dst/calibration/documents.jsonl"
        printf '\x01\x00\x00\x00' > "$dst/calibration/ids.u32"
        (
            cd "$dst/calibration"
            sha256sum calibration.json documents.jsonl ids.u32 > SHA256SUMS
        )

        # Lock down staged files (0444) and staged set dirs (0555), keeping container dirs 0755.
        chmod 0444 "$dst/refdata/README.md" "$dst/refdata/SHA256SUMS.1017"
        for k in rounding gemm sparse_attn sinkhorn; do
            find "$dst/refdata/kernels/$k" -type f -exec chmod 0444 {} +
            find "$dst/refdata/kernels/$k" -type d -exec chmod 0555 {} +
        done
        for m in noengram engram; do
            find "$dst/refdata/model/small/$m" -type f -exec chmod 0444 {} +
            find "$dst/refdata/model/small/$m" -type d -exec chmod 0555 {} +
        done
        find "$dst/calibration" -type f -exec chmod 0444 {} +
        find "$dst/calibration" -type d -exec chmod 0555 {} +
    }

    clone_tree() {
        local src=$1 dst=$2
        cp -a "$src" "$dst"
    }

    local good="$tmp_root/good"
    make_valid_staged_tree "$good"

    # 1. --help and bad CLI flags
    local out st
    out=$("$STAGE_SCRIPT" --help 2>&1); st=$?
    assert_eq "--help exits 0" "$st" "0"
    assert_contains "--help mentions Usage" "$out" "Usage"

    "$STAGE_SCRIPT" >/dev/null 2>&1; st=$?
    assert_eq "no args exits 64" "$st" "64"

    "$STAGE_SCRIPT" --bogus "$good" >/dev/null 2>&1; st=$?
    assert_eq "unknown flag exits 64" "$st" "64"

    "$STAGE_SCRIPT" --verify-only --jobs 0 "$good" >/dev/null 2>&1; st=$?
    assert_eq "--jobs 0 exits 64" "$st" "64"

    "$STAGE_SCRIPT" --fast "$good" >/dev/null 2>&1; st=$?
    assert_eq "--fast without --verify-only exits 64" "$st" "64"

    "$STAGE_SCRIPT" --verify-only --force "$good" >/dev/null 2>&1; st=$?
    assert_eq "--force with --verify-only exits 64" "$st" "64"

    "$STAGE_SCRIPT" --verify-only "$tmp_root/nonexistent" >/dev/null 2>&1; st=$?
    assert_eq "missing target dir exits 1" "$st" "1"

    # 2. Valid tree passes --verify-only, is idempotent, and passes --fast and --jobs 4
    local snap_before snap_after
    snap_before=$(find "$good" -printf '%P %m %s %T@\n' | LC_ALL=C sort)

    out=$("$STAGE_SCRIPT" --verify-only "$good" 2>&1); st=$?
    assert_eq "valid tree passes --verify-only" "$st" "0"

    out=$("$STAGE_SCRIPT" --verify-only "$good" 2>&1); st=$?
    assert_eq "re-running --verify-only is idempotent" "$st" "0"

    snap_after=$(find "$good" -printf '%P %m %s %T@\n' | LC_ALL=C sort)
    assert_eq "--verify-only mutates 0 bytes/metadata" "$snap_after" "$snap_before"

    out=$("$STAGE_SCRIPT" --verify-only --jobs 4 "$good" 2>&1); st=$?
    assert_eq "valid tree passes --verify-only --jobs 4" "$st" "0"

    out=$("$STAGE_SCRIPT" --verify-only --fast "$good" 2>&1); st=$?
    assert_eq "valid tree passes --verify-only --fast" "$st" "0"

    out=$(cd "$tmp_root" && "$STAGE_SCRIPT" --verify-only "good" 2>&1); st=$?
    assert_eq "relative <target_dir> passes --verify-only" "$st" "0"

    # 3. Unrelated sibling *.tmp (e.g. GOLDEN-TEACHER-1214 model/real-1214.tmp) must NOT fail 1017 verify
    local sibling_tmp="$tmp_root/sibling_tmp"
    clone_tree "$good" "$sibling_tmp"
    mkdir -p "$sibling_tmp/refdata/model/real-1214.tmp"
    out=$("$STAGE_SCRIPT" --verify-only "$sibling_tmp" 2>&1); st=$?
    assert_eq "unrelated sibling model/real-1214.tmp does not fail verify" "$st" "0"

    # 4. Missing required set
    local missing_set="$tmp_root/missing_set"
    clone_tree "$good" "$missing_set"
    chmod -R u+w "$missing_set/refdata/kernels/sinkhorn"
    rm -rf "$missing_set/refdata/kernels/sinkhorn"
    "$STAGE_SCRIPT" --verify-only "$missing_set" >/dev/null 2>&1; st=$?
    assert_eq "missing required kernel set exits 1" "$st" "1"

    # 5. Missing manifest.json (even if removed from SHA256SUMS.1017)
    local missing_manifest="$tmp_root/missing_manifest"
    clone_tree "$good" "$missing_manifest"
    chmod u+w "$missing_manifest/refdata/kernels/gemm" "$missing_manifest/refdata/SHA256SUMS.1017"
    rm -f "$missing_manifest/refdata/kernels/gemm/manifest.json"
    grep -v 'kernels/gemm/manifest.json' "$missing_manifest/refdata/SHA256SUMS.1017" > "$missing_manifest/refdata/SHA256SUMS.1017.new"
    mv "$missing_manifest/refdata/SHA256SUMS.1017.new" "$missing_manifest/refdata/SHA256SUMS.1017"
    chmod 0444 "$missing_manifest/refdata/SHA256SUMS.1017"
    chmod 0555 "$missing_manifest/refdata/kernels/gemm"
    "$STAGE_SCRIPT" --verify-only "$missing_manifest" >/dev/null 2>&1; st=$?
    assert_eq "missing manifest.json exits 1" "$st" "1"

    # 6. Corrupted file checksum (refdata and calibration)
    local bad_hash="$tmp_root/bad_hash"
    clone_tree "$good" "$bad_hash"
    chmod u+w "$bad_hash/refdata/kernels/rounding/case0.safetensors"
    printf 'corrupted\n' > "$bad_hash/refdata/kernels/rounding/case0.safetensors"
    chmod 0444 "$bad_hash/refdata/kernels/rounding/case0.safetensors"
    "$STAGE_SCRIPT" --verify-only "$bad_hash" >/dev/null 2>&1; st=$?
    assert_eq "corrupted refdata file checksum exits 1" "$st" "1"

    local bad_cal_hash="$tmp_root/bad_cal_hash"
    clone_tree "$good" "$bad_cal_hash"
    chmod u+w "$bad_cal_hash/calibration/ids.u32"
    printf '\xff\xff\xff\xff' > "$bad_cal_hash/calibration/ids.u32"
    chmod 0444 "$bad_cal_hash/calibration/ids.u32"
    "$STAGE_SCRIPT" --verify-only "$bad_cal_hash" >/dev/null 2>&1; st=$?
    assert_eq "corrupted calibration file checksum exits 1" "$st" "1"

    # 7. Corrupted SHA256SUMS line
    local bad_sums_line="$tmp_root/bad_sums_line"
    clone_tree "$good" "$bad_sums_line"
    chmod u+w "$bad_sums_line/refdata/SHA256SUMS.1017"
    printf 'not-a-valid-sha256-line\n' >> "$bad_sums_line/refdata/SHA256SUMS.1017"
    chmod 0444 "$bad_sums_line/refdata/SHA256SUMS.1017"
    "$STAGE_SCRIPT" --verify-only "$bad_sums_line" >/dev/null 2>&1; st=$?
    assert_eq "malformed SHA256SUMS.1017 line exits 1" "$st" "1"

    # 8. Leftover *.tmp in 1017-owned path
    local leftover_tmp="$tmp_root/leftover_tmp"
    clone_tree "$good" "$leftover_tmp"
    mkdir -p "$leftover_tmp/refdata/kernels/gemm.tmp"
    "$STAGE_SCRIPT" --verify-only "$leftover_tmp" >/dev/null 2>&1; st=$?
    assert_eq "leftover kernels/gemm.tmp exits 1" "$st" "1"

    local leftover_cal_tmp="$tmp_root/leftover_cal_tmp"
    clone_tree "$good" "$leftover_cal_tmp"
    mkdir -p "$leftover_cal_tmp/calibration.tmp"
    "$STAGE_SCRIPT" --verify-only "$leftover_cal_tmp" >/dev/null 2>&1; st=$?
    assert_eq "leftover calibration.tmp exits 1" "$st" "1"

    # 9. Writable permissions (0644 file / 0755 dir)
    local writable_file="$tmp_root/writable_file"
    clone_tree "$good" "$writable_file"
    chmod 0644 "$writable_file/refdata/kernels/rounding/case0.safetensors"
    "$STAGE_SCRIPT" --verify-only "$writable_file" >/dev/null 2>&1; st=$?
    assert_eq "writable file (0644) exits 1" "$st" "1"

    local writable_dir="$tmp_root/writable_dir"
    clone_tree "$good" "$writable_dir"
    chmod 0755 "$writable_dir/refdata/model/small/engram/r0"
    "$STAGE_SCRIPT" --verify-only "$writable_dir" >/dev/null 2>&1; st=$?
    assert_eq "writable set subdir (0755) exits 1" "$st" "1"

    local writable_cal="$tmp_root/writable_cal"
    clone_tree "$good" "$writable_cal"
    chmod 0755 "$writable_cal/calibration"
    "$STAGE_SCRIPT" --verify-only "$writable_cal" >/dev/null 2>&1; st=$?
    assert_eq "writable calibration dir (0755) exits 1" "$st" "1"

    # 10. Unlisted extra file (refdata and calibration)
    local extra_ref="$tmp_root/extra_ref"
    clone_tree "$good" "$extra_ref"
    chmod u+w "$extra_ref/refdata/kernels/rounding"
    printf 'stray\n' > "$extra_ref/refdata/kernels/rounding/unlisted.safetensors"
    chmod 0444 "$extra_ref/refdata/kernels/rounding/unlisted.safetensors"
    chmod 0555 "$extra_ref/refdata/kernels/rounding"
    "$STAGE_SCRIPT" --verify-only "$extra_ref" >/dev/null 2>&1; st=$?
    assert_eq "unlisted extra file in refdata exits 1" "$st" "1"

    local extra_cal="$tmp_root/extra_cal"
    clone_tree "$good" "$extra_cal"
    chmod u+w "$extra_cal/calibration"
    printf 'stray\n' > "$extra_cal/calibration/compare.json"
    chmod 0444 "$extra_cal/calibration/compare.json"
    chmod 0555 "$extra_cal/calibration"
    "$STAGE_SCRIPT" --verify-only "$extra_cal" >/dev/null 2>&1; st=$?
    assert_eq "unlisted extra file in calibration exits 1" "$st" "1"

    # --- Step 2: Atomic staging mode from synthetic local source ---
    # Build a synthetic source mimicking beha:/v/data1/ttiom (0555/0444 sets, extra
    # model/real/, calibration/sources/, calibration/compare.json, NO calibration/SHA256SUMS).
    local src_root="$tmp_root/fake_beha"
    mkdir -p \
        "$src_root/refdata/kernels/rounding" \
        "$src_root/refdata/kernels/gemm" \
        "$src_root/refdata/kernels/sparse_attn" \
        "$src_root/refdata/kernels/sinkhorn" \
        "$src_root/refdata/model/small/noengram/checkpoint" \
        "$src_root/refdata/model/small/noengram/r0" \
        "$src_root/refdata/model/small/noengram/r1" \
        "$src_root/refdata/model/small/engram/checkpoint" \
        "$src_root/refdata/model/small/engram/r0" \
        "$src_root/refdata/model/small/engram/r1" \
        "$src_root/refdata/model/real/s1/prefill" \
        "$src_root/calibration/sources"

    printf '# Source Refdata README\n' > "$src_root/refdata/README.md"
    local k m
    for k in rounding gemm sparse_attn sinkhorn; do
        printf '{"set":"kernels/%s"}\n' "$k" > "$src_root/refdata/kernels/$k/manifest.json"
        printf 'src-%s\n' "$k" > "$src_root/refdata/kernels/$k/case0.safetensors"
    done
    for m in noengram engram; do
        printf '{"set":"model/small/%s"}\n' "$m" > "$src_root/refdata/model/small/$m/manifest.json"
        printf 'src-ckpt-%s\n' "$m" > "$src_root/refdata/model/small/$m/checkpoint/weights.safetensors"
        printf 'src-r0-%s\n' "$m" > "$src_root/refdata/model/small/$m/r0/top.safetensors"
        printf 'src-r1-%s\n' "$m" > "$src_root/refdata/model/small/$m/r1/top.safetensors"
    done
    printf 'huge-real-model-file\n' > "$src_root/refdata/model/real/s1/prefill/L00.safetensors"
    (
        cd "$src_root/refdata"
        find README.md kernels model -type f | LC_ALL=C sort | xargs sha256sum > SHA256SUMS
    )

    printf '{"tokens":200}\n' > "$src_root/calibration/calibration.json"
    printf '{"id":42}\n' > "$src_root/calibration/documents.jsonl"
    printf '\x07\x00\x00\x00' > "$src_root/calibration/ids.u32"
    printf '{"ignored":true}\n' > "$src_root/calibration/compare.json"
    printf 'raw-download\n' > "$src_root/calibration/sources/raw.txt"

    # Match beha read-only permissions on source sets.
    chmod 0444 "$src_root/refdata/README.md" "$src_root/refdata/SHA256SUMS"
    for k in rounding gemm sparse_attn sinkhorn; do
        find "$src_root/refdata/kernels/$k" -type f -exec chmod 0444 {} +
        find "$src_root/refdata/kernels/$k" -type d -exec chmod 0555 {} +
    done
    for m in noengram engram; do
        find "$src_root/refdata/model/small/$m" -type f -exec chmod 0444 {} +
        find "$src_root/refdata/model/small/$m" -type d -exec chmod 0555 {} +
    done
    find "$src_root/calibration" -type f -exec chmod 0444 {} +
    find "$src_root/calibration" -type d -exec chmod 0555 {} +

    # 11. Stage from local read-only source into fresh target dir
    local staged="$tmp_root/staged"
    out=$("$STAGE_SCRIPT" --source "$src_root" --jobs 4 "$staged" 2>&1); st=$?
    assert_eq "staging from local source exits 0" "$st" "0"

    out=$("$STAGE_SCRIPT" --verify-only "$staged" 2>&1); st=$?
    assert_eq "staged tree passes --verify-only" "$st" "0"

    # Excluded source items must not exist in target
    assert_eq "model/real excluded from staged tree" "$([ -e "$staged/refdata/model/real" ] && echo yes || echo no)" "no"
    assert_eq "calibration/sources excluded from staged tree" "$([ -e "$staged/calibration/sources" ] && echo yes || echo no)" "no"
    assert_eq "calibration/compare.json excluded from staged tree" "$([ -e "$staged/calibration/compare.json" ] && echo yes || echo no)" "no"

    # Filtered SHA256SUMS.1017 must match filtered source SHA256SUMS byte-for-byte
    local expected_sums_diff
    expected_sums_diff=$(diff -u \
        <(grep -E '^[0-9a-f]{64}  (README\.md|kernels/(rounding|gemm|sparse_attn|sinkhorn)/|model/small/(noengram|engram)/)' "$src_root/refdata/SHA256SUMS") \
        "$staged/refdata/SHA256SUMS.1017" 2>&1)
    assert_eq "SHA256SUMS.1017 matches filtered source SHA256SUMS" "$expected_sums_diff" ""

    # Generated calibration/SHA256SUMS must match source hashes
    local expected_cal_diff
    expected_cal_diff=$(diff -u \
        <(cd "$src_root/calibration" && sha256sum calibration.json documents.jsonl ids.u32) \
        "$staged/calibration/SHA256SUMS" 2>&1)
    assert_eq "calibration/SHA256SUMS matches source hashes" "$expected_cal_diff" ""

    # Container directories stay writable (0755) for sibling epics
    local ref_mode
    ref_mode=$(stat -c '%a' "$staged/refdata")
    assert_eq "refdata container dir stays 755" "$ref_mode" "755"

    # 12. Idempotent re-run on read-only target does not mutate files or mtimes
    local staged_before staged_after
    staged_before=$(find "$staged" -printf '%P %m %s %T@\n' | LC_ALL=C sort)
    out=$("$STAGE_SCRIPT" --source "$src_root" --bwlimit 100000 "$staged" 2>&1); st=$?
    assert_eq "idempotent re-run on read-only target exits 0" "$st" "0"
    staged_after=$(find "$staged" -printf '%P %m %s %T@\n' | LC_ALL=C sort)
    assert_eq "idempotent re-run mutates 0 files/metadata" "$staged_after" "$staged_before"

    # 13. --force re-stages over read-only target cleanly with zero leftover *.tmp
    out=$("$STAGE_SCRIPT" --source "$src_root" --force "$staged" 2>&1); st=$?
    assert_eq "--force re-stage over read-only target exits 0" "$st" "0"
    out=$("$STAGE_SCRIPT" --verify-only "$staged" 2>&1); st=$?
    assert_eq "post---force tree passes --verify-only" "$st" "0"

    # 14. Staging recovers from pre-existing stale read-only *.tmp directory
    mkdir -p "$staged/refdata/kernels/gemm.tmp"
    printf 'stale\n' > "$staged/refdata/kernels/gemm.tmp/old.bin"
    chmod 0444 "$staged/refdata/kernels/gemm.tmp/old.bin"
    chmod 0555 "$staged/refdata/kernels/gemm.tmp"
    out=$("$STAGE_SCRIPT" --source "$src_root" "$staged" 2>&1); st=$?
    assert_eq "staging cleans stale read-only *.tmp and succeeds" "$st" "0"
    out=$("$STAGE_SCRIPT" --verify-only "$staged" 2>&1); st=$?
    assert_eq "post-stale-tmp recovery passes --verify-only" "$st" "0"

    # 14b. Staging and --verify-only with a relative <target_dir>
    out=$(cd "$tmp_root" && "$STAGE_SCRIPT" --source "$src_root" --jobs 4 "rel_staged" 2>&1); st=$?
    assert_eq "staging into relative <target_dir> exits 0" "$st" "0"
    out=$(cd "$tmp_root" && "$STAGE_SCRIPT" --verify-only "rel_staged" 2>&1); st=$?
    assert_eq "--verify-only on relative staged <target_dir> exits 0" "$st" "0"

    # 14c. SIGTERM during staging terminates promptly with exit 143 and cleans *.tmp
    local term_shim="$tmp_root/term_shim"
    local term_dst="$tmp_root/term_dst"
    local term_calls="$tmp_root/term_calls"
    local term_log="$tmp_root/term_log"
    mkdir -p "$term_shim"
    cat > "$term_shim/rsync" <<EOF
#!/usr/bin/env bash
echo call >> "$term_calls"
kill -TERM "\$PPID"
exit 0
EOF
    chmod +x "$term_shim/rsync"
    PATH="$term_shim:$PATH" "$STAGE_SCRIPT" --source "$src_root" "$term_dst" >"$term_log" 2>&1; st=$?
    assert_eq "SIGTERM during staging exits 143" "$st" "143"
    local term_tmps
    term_tmps=$(find "$term_dst" -name '*.tmp' 2>/dev/null || true)
    assert_eq "SIGTERM during staging leaves no *.tmp entries" "$term_tmps" ""
    local term_call_count
    term_call_count=$(wc -l < "$term_calls")
    assert_eq "SIGTERM during staging stops after first rsync" "$term_call_count" "1"
    local term_out
    term_out=$(cat "$term_log")
    assert_eq "SIGTERM during staging emits no spurious verification failure" \
        "$([[ "$term_out" == *"FAIL:"* ]] && echo bad || echo ok)" "ok"

    # 14d. Stale *.tmp symlink does not mutate target file permissions on cleanup
    local ro_sentinel="$tmp_root/ro_sentinel"
    printf 'immutable\n' > "$ro_sentinel"
    chmod 0444 "$ro_sentinel"
    ln -s "$ro_sentinel" "$staged/refdata/README.md.tmp"
    out=$("$STAGE_SCRIPT" --source "$src_root" "$staged" 2>&1); st=$?
    assert_eq "staging removes stale *.tmp symlink and exits 0" "$st" "0"
    assert_eq "stale *.tmp symlink removed" "$([ -L "$staged/refdata/README.md.tmp" ] && echo yes || echo no)" "no"
    assert_eq "stale *.tmp symlink cleanup preserves target 0444 mode" "$(stat -c '%a' "$ro_sentinel")" "444"

    # 14e. Staging checksum mismatch fails, cleans up *.tmp, and does not publish corrupted set
    local bad_src="$tmp_root/bad_src"
    clone_tree "$src_root" "$bad_src"
    chmod u+w "$bad_src/refdata/kernels/gemm/case0.safetensors"
    printf 'corrupted-source\n' > "$bad_src/refdata/kernels/gemm/case0.safetensors"
    chmod 0444 "$bad_src/refdata/kernels/gemm/case0.safetensors"
    local bad_staged="$tmp_root/bad_staged"
    "$STAGE_SCRIPT" --source "$bad_src" "$bad_staged" >/dev/null 2>&1; st=$?
    assert_eq "staging corrupted source exits 1" "$st" "1"
    local bad_staged_tmps
    bad_staged_tmps=$(find "$bad_staged" -name '*.tmp' 2>/dev/null || true)
    assert_eq "failed staging cleans up all *.tmp entries" "$bad_staged_tmps" ""
    assert_eq "failed staging does not publish corrupted set" \
        "$([ -e "$bad_staged/refdata/kernels/gemm" ] && echo yes || echo no)" "no"

    # 15. Default AMIOM_DATA_DIR invocation of test_refdata_1017.sh
    AMIOM_DATA_DIR="" bash "$0" >/dev/null 2>&1; st=$?
    assert_eq "default mode skips with exit 77 when AMIOM_DATA_DIR is empty" "$st" "77"

    AMIOM_DATA_DIR="$good" bash "$0" >/dev/null 2>&1; st=$?
    assert_eq "default mode passes on valid AMIOM_DATA_DIR" "$st" "0"

    AMIOM_DATA_DIR="$missing_set" bash "$0" >/dev/null 2>&1; st=$?
    assert_eq "default mode fails on missing-set AMIOM_DATA_DIR" "$st" "1"

    AMIOM_DATA_DIR="$bad_hash" bash "$0" >/dev/null 2>&1; st=$?
    assert_eq "default mode fails on corrupted-checksum AMIOM_DATA_DIR" "$st" "1"

    echo "=== Selftest summary: $pass_count passed, $fail_count failed ==="
    [ "$fail_count" -eq 0 ]
}

case "${1:-}" in
    --selftest)
        [ $# -eq 1 ] || { echo "usage: $0 [--selftest]" >&2; exit 64; }
        run_selftest
        ;;
    "")
        if [ -z "${AMIOM_DATA_DIR:-}" ]; then
            echo "SKIP: AMIOM_DATA_DIR is unset"
            exit 77
        fi
        exec "$STAGE_SCRIPT" --verify-only "$AMIOM_DATA_DIR"
        ;;
    *)
        echo "usage: $0 [--selftest]" >&2
        exit 64
        ;;
esac
