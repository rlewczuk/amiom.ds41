# Debugging, tracing and profiling

How to diagnose crashes, memory errors, races, wrong kernel outputs, GPU faults, and slow code on `gpu3`/`gpu4`. For diagnosis methodology (reproduce first, then hypothesize and instrument), use skill `diagnosing-bugs`.

## Setup & lock rules

Every command that opens an AMD GPU on `gpu3`/`gpu4` **must** run under `scripts/device-run` (via `cswremote` from the workspace root):

```sh
DEV="scripts/device-run --gpus 1 --timeout 450 --"   # prefix for single-GPU commands
```

Use `--gpus 2` (or `--all-gpus`) for multi-GPU runs. `cswremote` sources `~/.cswtmp/remote-run/env.sh` automatically, setting `TTIOM_LOCK_DIR`, `TTIOM_TMP_DIR`, and `TTIOM_TEST_TMP_DIR`.

## Which tool

| Symptom | First | Then |
|---|---|---|
| Host crash, exception, abort | `gdb` backtrace / `coredumpctl` | `scripts/fullcheck asan` |
| Memory error or leak | `scripts/fullcheck asan` | `scripts/fullcheck memcheck` (Valgrind) |
| Data race, flaky threads | `scripts/fullcheck tsan` | |
| Slow host code | `perf` + flame graph | `strace -f -c` for syscall overhead |
| Wrong numbers from a `.hip` kernel | `debug` preset + `rocgdb` | device `printf` in `.hip` kernel |
| GPU fault, illegal access, or hang | `AMD_LOG_LEVEL=3` / `HIP_TRACE_API=1` | `rocgdb` on `debug` preset |
| Slow GPU kernel | `scripts/profile-summary` (`rocprofv3`) | `opbench` (`docs/PERF.md`) |

## Host tools

### `gdb` and `coredumpctl`

- Crash backtrace:
  ```sh
  $DEV gdb -q -batch -iex 'set debuginfod enabled off' -ex run -ex bt --args build/test/ops/test_op_add
  ```
  (Omit `$DEV` for host-only tests such as `build/test/test_types`.)
- Inspecting saved cores: `coredumpctl list`, then `coredumpctl debug <pid> --debugger-arguments="-batch -ex bt"`.
- Hung process: `gdb -p <pid> -batch -ex 'thread apply all bt'`.
- Read the stack from the top down to the first frame in `src/`, `include/`, or `test/`; frames in `libamdhip64` or `libhsa-runtime64` are ROCm runtime internals.

### Sanitizers (`asan` and `tsan`)

- Run via `scripts/fullcheck asan` (host ASan + UBSan) or `scripts/fullcheck tsan` (host TSan), or build standalone with `cmake --preset asan && cmake --build --preset asan` (into `build-asan/`) or `cmake --preset tsan && cmake --build --preset tsan` (into `build-tsan/`).
- GPU-side ROCm ASan is not installed on `gpu4`; the `asan` and `tsan` presets instrument host C++ only while keeping AOT HIP kernels compiled cleanly.
- **ASan/UBSan:** `LSAN_OPTIONS=suppressions=scripts/sanitizers/lsan.supp UBSAN_OPTIONS=print_stacktrace=1`. `-fno-sanitize-recover=all` makes every UBSan error fatal.
- **TSan:** `TSAN_OPTIONS="suppressions=scripts/sanitizers/tsan.supp halt_on_error=0"`. The `tsan` preset sets `AMIOM_TEST_TIMEOUT_FACTOR=3`.
- **Suppressions:** `scripts/sanitizers/{lsan,tsan,valgrind}.supp` suppress confirmed third-party/ROCm runtime noise only (`libhsa-runtime64.so`, `libamdhip64.so`), each with a one-line comment. Never suppress reports in `amiom` code.

### Valgrind (`memcheck`)

- `scripts/fullcheck memcheck` runs all `host` tests (`-LE 'model|long'`) under Valgrind with `AMIOM_TEST_TIMEOUT_FACTOR=20` and writes `build-fullcheck/memcheck/valgrind.<pid>.log`.
- Directly on one host binary:
  ```sh
  valgrind --tool=memcheck --leak-check=full --errors-for-leak-kinds=definite \
    --track-origins=yes --suppressions=scripts/sanitizers/valgrind.supp build/test/test_types
  ```
- Read `ERROR SUMMARY` at the end of each log; for uninitialized reads, follow `Uninitialised value was created by`.

### `perf`, `strace`, and static analysis

- **CPU profiling:**
  ```sh
  perf record -g --call-graph dwarf -o perf.data build/test/test_types
  perf report -i perf.data --stdio --no-children | head -60
  ```
  Flame graph (when `inferno` is installed):
  ```sh
  perf script -i perf.data | sed 's/(anonymous namespace)/anon/g' | inferno-collapse-perf | inferno-flamegraph > flame.svg
  ```
- **Syscall tracing:** `strace -f -c <program>` (counts and times) or `strace -f -e trace=openat <program>` (files opened).
- **Static analysis:** `scripts/fullcheck static` runs `cppcheck` and `run-clang-tidy-20` on `src/`, `include/`, and `test/` using `build/compile_commands.json`.

## ROCm / HIP device tools

### `debug` preset and `rocgdb`

Configure and build with the `debug` preset (`-O0 -g -ggdb` host, `-g -O0` for `gfx1201` device kernels, output in `build-debug/`):

```sh
cmake --preset debug && cmake --build --preset debug
```

Batch `rocgdb` verification on host and `gfx1201` device kernel frames (verified on `gpu4`):

```sh
# Break on a host op entry point
$DEV rocgdb -batch -ex 'break amiom::ops::add' -ex 'run' -ex 'bt 3' build-debug/test/ops/test_op_add

# Break inside a gfx1201 device kernel (set pending so breakpoints resolve on code-object load)
$DEV rocgdb -batch \
  -ex 'set breakpoint pending on' \
  -ex 'break add_f32_kernel' \
  -ex 'run' \
  -ex 'info threads' \
  -ex 'bt 3' \
  build-debug/test/ops/test_op_add
```

For interactive stepping, omit `-batch` and `-ex ...` (still under `$DEV`). `info threads` shows active `AMDGPU Wave` entries; switch waves with `thread <id>` and inspect device arguments/locals with `print`.

### Device `printf` in `.hip` kernels

HIP supports `printf(...)` directly inside `__global__` and `__device__` functions (`#include <cstdio>` is not required in `.hip` device code, though `<stdio.h>` can be included for host clarity):

```cpp
if (blockIdx.x == 0 && threadIdx.x == 0) {
    printf("idx=%zu a=%f b=%f\n", idx, a[idx], b[idx]);
}
```

- Always guard `printf` by thread/block indices so output does not overflow the device printf ring buffer.
- Device `printf` output is flushed when the stream or device synchronizes (`stream.synchronize()` or `hipDeviceSynchronize()`). Remove temporary `printf` calls before committing.

### HIP / ROCm runtime tracing (`HIP_TRACE_API`, `AMD_LOG_LEVEL`)

- Trace every HIP API call (useful for diagnosing unexpected `hipError*`, stream mismatches, or graph-capture failures):
  ```sh
  HIP_TRACE_API=1 $DEV build/test/ops/test_op_add
  ```
- Verbose ROCclr / HSA runtime diagnostics (levels `1`–`4`; `3` shows dispatches, memory copies, and errors):
  ```sh
  AMD_LOG_LEVEL=3 $DEV build/test/ops/test_op_add
  ```

### Kernel timing (`scripts/profile-summary` / `rocprofv3`)

Profile GPU kernel durations using `scripts/profile-summary`, which wraps `rocprofv3 --kernel-trace --output-format csv`:

```sh
$DEV scripts/profile-summary -- build/test/perf/opbench --reps 5 '*add*'
```

Pass `--out <dir>` to keep the raw CSV traces, or summarize an existing trace offline without a GPU lock (`scripts/profile-summary <kernel_trace.csv>`). See `docs/PERF.md` for column definitions and interpretation.
