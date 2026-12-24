# Testing: running tests, GPU locking, duration rules, disk writes, temp files and manual checks

## Running tests

`amiom.ds41` is pure C++20/HIP with doctest executables and shell script tests (there is no Python/`uv` test suite). Every test has exactly one CTest label:

- `host`: no GPU, under ~16 GiB RAM, no model files;
- `device`: opens one or more AMD GPUs; fixture-sized;
- `model`: full-model tests or microbenchmarks (`opbench`) excluded from `quickcheck`;
- `long`: any other opt-in test too long for the default set.

`host` and `device` (single-GPU) are the default set run by `scripts/quickcheck`. Multi-GPU `device` tests (`GPUS 2..4`) skip cleanly with exit `77` under `quickcheck`'s `--gpus 1` and run in `scripts/fullcheck full` (or explicitly via `scripts/device-run --gpus 2`).

- `scripts/quickcheck`: runs `scripts/check-style`, configures `build/` from the `default` preset on first use, builds, runs `host` tests in parallel (`ctest -j ${AMIOM_QUICKCHECK_JOBS:-4}`), and runs `device` tests sequentially under `scripts/device-run --gpus 1`. Target: under 10 minutes (600 s). Full log: `build/quickcheck.log`.
- `scripts/fullcheck`: manual slow checks (`static`, `asan`, `tsan`, `memcheck`, `full`).

Plain CTest (after building; test presets `host`, `device`, `model`, `long` in `CMakePresets.json` select the same labels, e.g. `ctest --preset host`):

```sh
ctest --test-dir build -L host
scripts/device-run --gpus 1 -- ctest --test-dir build -L device
scripts/device-run --gpus 2 -- ctest --test-dir build -R 'multigpu'
scripts/device-run --gpus 1 -- ctest --test-dir build -R '^opbench$' -V
ctest --test-dir build -L long
```

## Registration & locking

### `amiom_add_test()` and `cmake/amiom-test-guard.sh`

Every test is registered with `amiom_add_test()` (`cmake/AmiomTest.cmake`):

```cmake
amiom_add_test(NAME <n> COMMAND <cmd> [args...] LABEL host|device|model|long
               [GPUS <1..4>] [TIMEOUT <s>] [LOCKS ram] [NEEDS AMIOM_<X> ...]
               [WORKING_DIRECTORY <dir>])
```

- `LABEL device` defaults to `GPUS 1`; `LABEL host` cannot request `GPUS`.
- `TIMEOUT` defaults to `180` s (`host`, `device`), `5400` s (`long`), or `10800` s (`model`), multiplied by `AMIOM_TEST_TIMEOUT_FACTOR`.
- Every test runs through `cmake/amiom-test-guard.sh` with `SKIP_RETURN_CODE 77`:
  - Skips (exit `77`) if any `NEEDS` path option (`AMIOM_MODEL`, `AMIOM_DATA_DIR`, `AMIOM_LOCK_DIR`) is empty, if `AMIOM_GPUS_HELD < GPUS`, or if `ram` is missing from `AMIOM_LOCKS_HELD` / `TTIOM_LOCKS_HELD`.
  - When configured with `-DAMIOM_TEST_TAKE_LOCKS=ON` (used by `scripts/fullcheck full`), the guard re-execs through `scripts/device-run` to acquire missing GPU/RAM locks (waiting up to `${AMIOM_TEST_LOCK_WAIT:-300}` s) and adds `660` s to CTest's `TIMEOUT` so `device-run` enforces the timeout before CTest kills it.
  - Exports `AMIOM_TEST_NAME=<name>`. For non-imported project executable targets, prepends `AMIOM_TEST_WRAPPER` when set (used by `fullcheck memcheck` for Valgrind). When `AMIOM_TEST_WRITES` is set, appends `<write_bytes>\t<name>\t-` from `/proc/$$/io`.

### `scripts/device-run`

Never open an AMD GPU on `gpu3`/`gpu4` except through `scripts/device-run`:

```sh
scripts/device-run [--gpus N | --all-gpus] [--ram] [--timeout S] [--wait S] -- CMD [ARGS...]
```

- **4-GPU pool & lock order:** Acquires `N` free slots (`1..4`) from `$TTIOM_LOCK_DIR/gpu0.lock`..`gpu3.lock` and optionally `ram.lock` strictly in ascending order: `gpu0` → `gpu1` → `gpu2` → `gpu3` → `ram`. `--gpus 1..3` never holds partial locks across waits; `--all-gpus` acquires `gpu0..gpu3` in ascending order without starvation or deadlock.
- **Environment exported to the job:** `ROCR_VISIBLE_DEVICES` (with `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` unset on GPU acquisition so HIP does not double-filter non-zero GPU indices), `AMIOM_GPUS_HELD` (`0..4`), `AMIOM_LOCKS_HELD`, and `TTIOM_LOCKS_HELD`.
- **Re-entrancy:** Nested `device-run` calls inherit already-held locks when sufficient. Widening a GPU allocation (e.g., requesting 2 GPUs while holding 1) or taking GPU locks while holding `ram.lock` fails immediately with exit `64`.
- **Timeouts & exit codes:** Default `--timeout` is `3600` s (`SIGTERM` to the job's process group, then `SIGKILL` after `$TTIOM_KILL_GRACE`, default `30` s); default `--wait` is `$TTIOM_DEVICE_WAIT`, else `600` s. Exit codes: job status, `124` timeout, `137` `SIGKILL` needed, `128+N` signal to `device-run`, `64` usage/env/lock-order error, `75` locks busy for `--wait` s (touch Claim and retry), `127` command not found.

## Test duration

Default tests (`host`, `device`) stay fast so `scripts/quickcheck` finishes under 10 minutes while agents share `gpu3`/`gpu4`.

**Quiet machine (`gpu3`/`gpu4`):** both
- 1-minute load average under the physical core count (`12` cores on Ryzen Threadripper PRO 3945WX), and
- idle disks: `/proc/pressure/io` `full avg60 < 5` read before the run.

Every recorded time is given with its load and I/O pressure.

| Time per test case | Rule |
|---|---|
| ≤ 10 s | the norm |
| 10 s – 22.5 min | make faster where possible; otherwise stays in the default set only with a one-line reason at its registration or in the test and within the budgets, else opt-in |
| > 22.5 min | opt-in only (`long` or `model`), with its run command in a comment at its registration |

Budgets of the default set (on a quiet machine):
- one CTest entry ≤ 90 s;
- `quickcheck` `host` phase ≤ 225 s (entries run in parallel);
- `quickcheck` `device` phase ≤ 300 s;
- total `quickcheck` (style + build + host + device, excluding lock wait) < 600 s;
- one `device-run` GPU job ≤ 22.5 min (preferably under 7.5 min).

**Measuring:** `scripts/quickcheck` sets `AMIOM_TEST_TIMES=build/quickcheck-times.tsv` (recorded by `test/support/test_times.hpp` as `<seconds>\t<ctest name>\t<case>`) and lists any case over 10 s on a pass. Per-entry logs are `build/quickcheck-host.log` and `build/quickcheck-device.log`.

**Opt-in coverage & slow-test triage:**
- A test moved to `long` or `model` leaves a fast default test covering its crucial path/invariants (e.g., `opbench` is `LABEL model`, while `host_opbench_cli` and `host_opbench_list` run in `quickcheck`).
- Every caught regression gets a regression test in the default set when it can be fast.
- A test exceeding its threshold without a recorded reason is fixed in the current Issue if in scope, otherwise captured at once under key `test:slow:<ctest name>[/<case>]` or `test:slow:label:<label>` (`F0` if it breaks the 600 s `quickcheck` limit, a `TIMEOUT`, or the 22.5 min hold limit; else `F1`). Under load, still make a slow test faster when coverage is preserved; only keep a loaded-only overrun with a one-line reason recording both quiet and loaded times.

## Test disk writes

`gpu3` and `gpu4` have no swap and share `/v/data1` and `/dev/shm`. Default tests keep disk and tmpfs writes small.

| Scope | Budget |
|---|---|
| Default test case | ≤ 8 MiB norm; 8–64 MiB only with a one-line reason in the test; > 64 MiB must be opt-in (`long`/`model`) |
| Full `quickcheck` run (disk + tmpfs) | ≤ 1,024 MiB |
| Generated inputs (cold run) | ≤ 2 GiB |

**Measuring:** `scripts/quickcheck` sets `AMIOM_TEST_WRITES=build/quickcheck-writes.tsv` (recorded per case by `test/support/test_times.hpp` and per entry by `cmake/amiom-test-guard.sh` via `/proc/<pid>/io` `write_bytes`) and runs `scripts/test-writes build/quickcheck-writes.tsv` on a pass. `scripts/fullcheck` writes `build-fullcheck/<step>-writes.tsv` and appends a report-only summary via `scripts/test-writes --no-budget` (omitting quickcheck budget markers for sanitizer and opt-in `model`/`long` runs) to each step's log. For standalone runs, set `AMIOM_TEST_WRITES=<file>` and run `scripts/test-writes [--no-budget] <file>`.

Violations outside the current Issue's scope are captured under key `test:writes:<ctest name>[/<case>]` or `test:writes:run` (`F0` if a single case breaks the 1,024 MiB run budget, else `F1`).

## Test temp files

Every checkout isolates its temp files by checkout name (`<Issue ID>--<repo>` in Worktrees and Mirrors, `/` flattened to `--`, matching `amiom_checkout_name()` and `scripts/lib/machine.sh`):

- `TTIOM_TMP_DIR` (`/v/data1/tmp` on `gpu3`/`gpu4`): `scripts/lib/machine.sh` and `scripts/device-run` create `$TTIOM_TMP_DIR/<checkout_name>` and export it as `TMPDIR`. C++ tests use `amiom::test::TempDir` (`test/support/temp_dir.hpp`), which creates and removes a per-case directory under `$TMPDIR`.
- `TTIOM_TEST_TMP_DIR` (`/dev/shm/ttiom-tests`, tmpfs): fast scratch directory for tests that need tmpfs.
- **Cleanup:** Run `scripts/clean-tmp` inside the remote Mirror before removing it (`cswremote -C .cswd/work/<Issue ID>/amiom.ds41 run --no-sync <host> 'scripts/clean-tmp'`). `clean-tmp` removes only the current checkout's directories, refuses the main checkout, and exits `75` without killing anything if any process still has an open file, cwd, or mapping inside them.

## Manual slow checks (`scripts/fullcheck`)

Run `scripts/fullcheck [STEP...]` (`--list` shows steps) before releases, after concurrency/memory-ownership changes, or when `plan.md` requests them. Each step builds under `build-fullcheck/<step>/` (`static` reuses `build/`) and logs to `build-fullcheck/<step>.log`.

| Step | What it runs | Notes |
|---|---|---|
| `static` | `cppcheck` + `run-clang-tidy-20` on `src/`, `include/`, `test/` | Uses `build/compile_commands.json`; warnings are errors |
| `asan` | Host ASan + UBSan (`-fno-sanitize-recover=all`) on `host` + single-GPU `device` tests (`-LE 'model\|long'`) | Host-only; GPU-side ROCm ASan is not installed on `gpu4`. Uses `scripts/sanitizers/lsan.supp` |
| `tsan` | Host TSan (`AMIOM_TEST_TIMEOUT_FACTOR=3`) on `host` + single-GPU `device` tests (`-LE 'model\|long'`) | Uses `scripts/sanitizers/tsan.supp` (`halt_on_error=0`) |
| `memcheck` | Valgrind memcheck (`--leak-check=full --track-origins=yes`, `AMIOM_TEST_TIMEOUT_FACTOR=20`) on `host` tests (`-LE 'model\|long'`) | Runs via `AMIOM_TEST_WRAPPER`; logs `build-fullcheck/memcheck/valgrind.<pid>.log`; uses `scripts/sanitizers/valgrind.supp` |
| `full` | All tests including `model`, `long`, `opbench`, and `GPUS 2` multi-GPU tests (`-DAMIOM_TEST_TAKE_LOCKS=ON`) | Each test acquires its own GPU/RAM locks via `amiom-test-guard.sh`; writes `build-fullcheck/full.junit.xml` |

**Suppressions (`scripts/sanitizers/{lsan,tsan,valgrind}.supp`):** Add entries only for third-party/ROCm runtime noise (e.g., `libhsa-runtime64.so` init leaks or uninstrumented ROCm runtime threads) with a one-line comment explaining why. Never suppress reports in `amiom` code. For false positives in `static`, use `// NOLINT(check-name) -- <reason>`.
