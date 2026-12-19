# SPDX-License-Identifier: Apache-2.0
#
# Sourced by scripts/quickcheck and scripts/fullcheck: finds the checkout, loads
# the machine values, sets TMPDIR, and provides the build helpers, load1, and
# io_full60. GPU/RAM locks and timeouts are scripts/device-run's.
# Sets: top (this checkout), main (the main checkout, or top outside git),
# checkout_name, _amiom_in_git.

die() { echo "${0##*/}: $*" >&2; exit 64; }

_amiom_script_top=$(dirname "$(dirname "$(dirname "$(realpath "${BASH_SOURCE[0]:-$0}")")")")
_amiom_in_git=0
top=$_amiom_script_top
main=$_amiom_script_top
if [ -e "$_amiom_script_top/.git" ] &&
    _amiom_git_top=$(git -C "$_amiom_script_top" rev-parse --show-toplevel 2>/dev/null) &&
    [ "$_amiom_git_top" = "$_amiom_script_top" ] &&
    _amiom_git_common=$(git -C "$_amiom_script_top" rev-parse --path-format=absolute --git-common-dir 2>/dev/null); then
    _amiom_in_git=1
    top=$_amiom_git_top
    main=$(dirname "$_amiom_git_common")
fi
case $top in
    */.cswtmp/*/*) _amiom_rel=${top#*/.cswtmp/*/}; checkout_name=${_amiom_rel//\//--} ;;
    */.cswd/work/*) _amiom_rel=${top#*/.cswd/work/}; checkout_name=${_amiom_rel//\//--} ;;
    *) checkout_name=${top##*/} ;;
esac
unset _amiom_script_top _amiom_git_top _amiom_git_common _amiom_rel

# Machine values: the environment wins over the machine env file.
env_file=${TTIOM_ENV:-$main/.cswd/machine.env}
if [ -f "$env_file" ]; then
    saved_env=$(export -p)
    set -a
    # shellcheck source=/dev/null
    . "$env_file"
    set +a
    eval "$saved_env" 2>/dev/null
fi

# Temp files of the tests and tools go to this checkout's own directory under TTIOM_TMP_DIR
# when it is set, which scripts/clean-tmp removes.
if [ -n "${TTIOM_TMP_DIR:-}" ]; then
    mkdir -p "$TTIOM_TMP_DIR/$checkout_name" 2>/dev/null || die "cannot create the temp directory $TTIOM_TMP_DIR/$checkout_name (TTIOM_TMP_DIR)"
    export TMPDIR=$TTIOM_TMP_DIR/$checkout_name
fi

# log_step LOG NAME [CMD...]: a step's header line in LOG, for reading the order and times.
log_step() {
    local log=$1 name=$2; shift 2
    echo "== $(date +%T) $name:$(printf ' %q' "$@")" >> "$log"
}

# configure_build BUILD_DIR LOG [CMAKE_ARGS...]: configure from the default preset on
# first use, then build. ccache's settings are in the launcher, not the environment, so they
# live in the build dir and a plain `cmake --build` compiles as the scripts do.
# base_dir=$main and hash_dir=false share the cache across Worktrees; max_size=$TTIOM_CCACHE_SIZE
# when set, so the shared cache keeps the objects other Worktrees built. Links with mold when
# ${TTIOM_MOLD-$(command -v mold)} names one ("" disables mold). Builds with
# --parallel ${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}.
configure_build() {
    local build=$1 log=$2; shift 2
    local launcher= mold=${TTIOM_MOLD-$(command -v mold)}
    if command -v ccache >/dev/null; then
        launcher="ccache;base_dir=$main;hash_dir=false"
        [ -n "${TTIOM_CCACHE_SIZE:-}" ] && launcher+=";max_size=$TTIOM_CCACHE_SIZE"
    fi
    if [ ! -f "$build/CMakeCache.txt" ]; then
        local cmd=(cmake -S "$top" --preset default -B "$build")
        [ -n "$launcher" ] && cmd+=(-DCMAKE_CXX_COMPILER_LAUNCHER="$launcher")
        [ -n "$mold" ] && cmd+=(-DCMAKE_LINKER_TYPE=MOLD)
        cmd+=("$@")
        log_step "$log" configure "${cmd[@]}"
        "${cmd[@]}" >> "$log" 2>&1 || return 1
    else
        local changes=() cached
        cached=$(sed -n 's/^CMAKE_CXX_COMPILER_LAUNCHER:[^=]*=//p' "$build/CMakeCache.txt")
        [[ -n $launcher && $cached == ccache* && $cached != "$launcher" ]] &&
            changes+=(-DCMAKE_CXX_COMPILER_LAUNCHER="$launcher")
        [[ -n $mold ]] && ! grep -q '^CMAKE_LINKER_TYPE:[^=]*=.' "$build/CMakeCache.txt" &&
            changes+=(-DCMAKE_LINKER_TYPE=MOLD)
        grep -q '^CMAKE_BUILD_TYPE:[^=]*=$' "$build/CMakeCache.txt" &&
            changes+=(-DCMAKE_BUILD_TYPE=RelWithDebInfo)
        if [ ${#changes[@]} -gt 0 ]; then
            local cmd=(cmake -S "$top" -B "$build" "${changes[@]}")
            log_step "$log" reconfigure "${cmd[@]}"
            "${cmd[@]}" >> "$log" 2>&1 || return 1
        fi
    fi
    local jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}
    log_step "$log" build cmake --build "$build" --parallel "$jobs"
    cmake --build "$build" --parallel "$jobs" >> "$log" 2>&1
}

# load1: the 1-minute load, the first field of ${TTIOM_LOADAVG:-/proc/loadavg} (the
# variable is a test hook), or "?" when it cannot be read. Never fails.
load1() {
    local l=
    { read -r l _ < "${TTIOM_LOADAVG:-/proc/loadavg}"; } 2>/dev/null
    [[ $l =~ ^[0-9]+(\.[0-9]+)?$ ]] || l='?'
    echo "$l"
}

# io_full60: the I/O pressure, the avg60 field of the `full` line of
# ${TTIOM_PRESSURE_IO:-/proc/pressure/io} (the variable is a test hook): the percentage of
# the last minute in which every non-idle task waited on I/O. "?" when it cannot be read
# (no PSI in the kernel). Never fails.
io_full60() {
    local kind rest v=
    {
        while read -r kind rest; do
            [ "$kind" = full ] || continue
            [[ " $rest " =~ \ avg60=([^ ]*)\  ]] && v=${BASH_REMATCH[1]}
            break
        done < "${TTIOM_PRESSURE_IO:-/proc/pressure/io}"
    } 2>/dev/null
    [[ $v =~ ^[0-9]+(\.[0-9]+)?$ ]] || v='?'
    echo "$v"
}
