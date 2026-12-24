# amiom.ds41: agent instructions

`amiom.ds41` is the DeepSeek-V4.1-Flash C++20/HIP inference engine for AMD RDNA4 GPUs (`gfx1201`), structured in parallel with `src/ttiom.ds41`. `README.md` is for humans; this file is for agents, alongside the workspace-level `AGENTS.md` at the project root.

## Never

- Never run `claude` or any other agent CLI from the shell. Use your harness's sub-agents.
- Never open an AMD GPU on `gpu3`/`gpu4` except through `scripts/device-run --gpus N` (or `--all-gpus`): it manages the 4-GPU lock pool (`gpu0`..`gpu3`), GPU visibility (exporting `ROCR_VISIBLE_DEVICES` and unsetting `HIP_VISIBLE_DEVICES`/`CUDA_VISIBLE_DEVICES` to avoid double-filtering), and timeouts.

## Layout

- `include/amiom/`: public C++20 headers (`namespace amiom::`: `amiom.hpp`, `device.hpp`, `stream.hpp`, `event.hpp`, `graph.hpp`, `buffer.hpp`, `tensor.hpp`, `dtype.hpp`, `layout.hpp`, `shape.hpp`, `error.hpp`); `include/amiom/ops/`: public custom-op headers (`namespace amiom::ops`, e.g. `add.hpp`, `matmul.hpp`).
- `src/`: `libamiom` static library (`src/amiom.cpp`, `src/shim/` for the HIP runtime shim, `src/ops/<name>/` for custom ops with `<name>.cpp`, `<name>_detail.hpp`, `kernels/<name>.hip`, and `CMakeLists.txt` registered via `amiom_add_op()`).
- `cmake/`: `AmiomOptions.cmake` (path and test cache options), `AmiomOps.cmake` (`amiom_add_op()`), `AmiomTest.cmake` (`amiom_add_test()`, `amiom_checkout_name()`), `amiom-test-guard.sh` (CTest lock/needs/wrapper/writes guard), `AmiomBuildInfo.cmake`.
- `CMakePresets.json`: configure/build presets (`default`, `debug`, `asan`, `tsan`) and test presets (`host`, `device`, `model`, `long`).
- `test/`: C++20/HIP doctest executables and shell script tests (`test/shim/`, `test/ops/`, `test/perf/` including `opbench`, `test/scripts/`, `test/support/`).
- `scripts/`: `quickcheck`, `fullcheck`, `device-run`, `profile-summary`, `check-style`, `clean-tmp`, `test-writes`, `test-device-run.sh`, `lib/machine.sh`, and `sanitizers/{lsan,tsan,valgrind}.supp`.
- `docs/` and `GLOSSARY.md`: reference docs listed under `## Docs`.
- Work is tracked as CSW Issues in the workspace root's `.cswd/` (never run `git` inside `.cswd/`); the workflows are in `.csw/docs/WORKFLOWS.md`.

## Environment

- **Remote development (`remote-run`):** `amiom.ds41` is built, tested, and run remotely on **`gpu3`** or **`gpu4`** via `/home/rlew/projects/ttiom/.csw/bin/cswremote` (see workspace root `AGENTS.md` and `.cswd/machine.md`). Mirrors live at `~/.cswtmp/ttiom/<Issue ID>/amiom.ds41` without `.git`; run git commands locally in `.cswd/work/<Issue ID>/amiom.ds41`.
- Machine values on `gpu3`/`gpu4` live in `~/.cswtmp/remote-run/env.sh`, sourced automatically by `cswremote` (environment wins over `$main/.cswd/machine.env`).
- Hardware (`gpu3`, `gpu4`): 4× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB VRAM each, 128 GiB total), Ryzen Threadripper PRO 3945WX (12c/24t), 247 GiB RAM (no swap), `/v/data1` (7.3 TB NVMe), `/dev/shm` (124 GiB tmpfs), ROCm 10.2 / HIP 7.17 (`amdclang++`, `hipcc`, `rocprofv3`, `rocgdb`, `hipBLASLt`, `rocBLAS`).
- **Environment variables & CMake path options:**
  - Machine/temp (`TTIOM_*`): `TTIOM_LOCK_DIR`, `TTIOM_TMP_DIR` (`/v/data1/tmp`, `TMPDIR=$TTIOM_TMP_DIR/<checkout_name>`), `TTIOM_TEST_TMP_DIR` (`/dev/shm/ttiom-tests`), `TTIOM_DEVICE_WAIT` (default `600` s), `TTIOM_KILL_GRACE` (default `30` s), `TTIOM_CCACHE_SIZE`, `TTIOM_MOLD`, `TTIOM_LOCKS_HELD`.
  - Test/bench (`AMIOM_*`): `AMIOM_GPUS_HELD`, `AMIOM_LOCKS_HELD`, `AMIOM_TEST_NAME`, `AMIOM_TEST_TIMES`, `AMIOM_TEST_WRITES`, `AMIOM_TEST_WRAPPER`, `AMIOM_TEST_LOCK_WAIT`, `AMIOM_QUICKCHECK_JOBS`, `AMIOM_OPBENCH_ARGS`.
  - CMake cache options (`cmake/AmiomOptions.cmake`, set via `-D` or preset): `AMIOM_MODEL`, `AMIOM_DATA_DIR`, `AMIOM_LOCK_DIR`, `AMIOM_TEST_TIMEOUT_FACTOR`, `AMIOM_TEST_TAKE_LOCKS`.
- Production and test stack is pure C++20/HIP + shell scripts; there is no Python/`uv` test suite in `amiom.ds41`.

## Build, Test, and Profile

- **Labels:** every CTest test has one: `host` (no GPU, < ~16 GiB RAM, no model files), `device` (opens GPU(s), fixture-sized), `model` (full model or `opbench`), or `long` (opt-in). Register tests with `amiom_add_test()` (`cmake/AmiomTest.cmake`).
- **Budgets** (full rules: `docs/TESTING_MANUAL.md`):
  - Quiet machine on `gpu3`/`gpu4`: 1-min load `< 12` physical cores and `/proc/pressure/io` `full avg60 < 5`.
  - Duration: test case ≤ 10 s (else one-line reason or opt-in), CTest entry ≤ 90 s, `host` phase ≤ 225 s, `device` phase ≤ 300 s, `quickcheck` < 600 s. Times recorded in `build/quickcheck-times.tsv`.
  - Disk writes: default test case ≤ 8 MiB (8–64 MiB only with reason; > 64 MiB opt-in), `quickcheck` run ≤ 1,024 MiB, generated inputs ≤ 2 GiB. Writes recorded in `build/quickcheck-writes.tsv` (`scripts/test-writes`).
- **Quickcheck** (under 600 s; runs `check-style`, configures/builds `build/` from `default` preset with `ccache` + `mold`, runs `host` in parallel and `device` under `--gpus 1`):
  ```sh
  /home/rlew/projects/ttiom/.csw/bin/cswremote -C .cswd/work/<Issue ID>/amiom.ds41 run gpu4 'scripts/quickcheck'
  ```
- **Focused tests** (one per TDD cycle, never the whole Quickcheck):
  - CTest subset: `scripts/quickcheck -R '<ctest regex>'`
  - Single doctest case (GPU): `cmake --build build && scripts/device-run --gpus 1 --timeout 450 -- build/test/<exe> --test-case='<name>'`
  - Multi-GPU tests: `cmake --build build && scripts/device-run --gpus 2 --timeout 450 -- ctest --test-dir build -R 'multigpu' --output-on-failure`
  - Script self-test (host): `scripts/test-device-run.sh`
- **GPU jobs:** wrap with `scripts/device-run --gpus N [--ram] [--timeout S] [--wait S] -- <cmd>` (or `--all-gpus`). Lock ordering is strictly `gpu0` → `gpu1` → `gpu2` → `gpu3` → `ram`. Exit `75` means locks stayed busy for `--wait` s (touch Claim and retry).
- **Manual slow checks:** `scripts/fullcheck [static|asan|tsan|memcheck|full]` (`docs/TESTING_MANUAL.md` § Manual slow checks).
- **Benchmarks & profiling** (`docs/PERF.md`):
  - Microbenchmarks: `scripts/device-run --gpus 1 -- build/test/perf/opbench` (`--list` is host-safe).
  - Kernel profiling: `scripts/device-run --gpus 1 -- scripts/profile-summary -- build/test/perf/opbench --reps 5 '*add*'`
- **Debug build (`rocgdb`):** `cmake --preset debug && cmake --build --preset debug` (`build-debug/`; see `docs/DEBUGGING.md`).
- **Style:** `scripts/check-style` (`--fix` to rewrite `*.{cpp,cc,hpp,h,hip}`).
- **Cleanup:** before `cswctl cleanup <Issue ID>`, clean remote temp files and delete the remote Mirror:
  ```sh
  /home/rlew/projects/ttiom/.csw/bin/cswremote -C .cswd/work/<Issue ID>/amiom.ds41 run --no-sync gpu4 'scripts/clean-tmp'
  /home/rlew/projects/ttiom/.csw/bin/cswremote -C .cswd/work/<Issue ID> clean gpu4
  ```

## Conventions

- C++20, HIP 20, and CMake; follow `.clang-format`.
- Test through public interfaces at agreed seams, with expected values from an independent source (skill `tdd`).
- Keep host logic separable from GPU calls so validation and launch-config math are testable under `LABEL host` without taking a GPU lock.

## Planning

- Every custom HIP device op (a device operation with its own `.hip` kernels registered via `amiom_add_op()`, `docs/architecture.md` § Custom op pattern) is an Issue of its own, named `OP-<NAME>`. It delivers `include/amiom/ops/<name>.hpp`, `src/ops/<name>/`, `amiom::ops::<name>`, and host + device + graph-replay tests in `test/ops/`.
- A Worker that finds it needs a custom op no Issue plans captures `OP-<NAME>` under its nearest Epic (`.csw/docs/workflows/capture-issue.md`) and does not write the op in its own Issue.

## Documentation

- Keep docs essential: the main components, key decisions, invariants, and conventions an agent cannot quickly get from the code.
- Never add changelog-style text, per-symbol API dumps that duplicate headers, or sections that only describe what a change did. Update the docs a change makes wrong.
- Comment only what the code cannot say (why, invariants, units); most code should explain itself.
- Canonical terms live in `GLOSSARY.md`.

## Docs

- `GLOSSARY.md`: canonical vocabulary and `_Avoid_` terms for `amiom.ds41` hardware, `TP4`, `QuantFormat`, `CED`, `DSpark`, expert placement, `Prompt Cache`, runtime, tensors, custom ops, and GPU locking.
- `docs/architecture.md`: repository layout, AOT `gfx1201` HIP build, `amiom::` shim & TTNN conceptual map, settled `TP4` multi-GPU model, `QuantRegistry`, hybrid CPU/GPU execution, compact KV + exact `CED`, bucketed `Graph` capture boundaries, and `amiom_add_op` custom-op authoring guide.
- `docs/TESTING_MANUAL.md`: CTest labels, `amiom_add_test()`, `cmake/amiom-test-guard.sh`, `scripts/device-run` GPU pool locking, duration & disk-write budgets, quiet-machine thresholds for `gpu3`/`gpu4`, temp-file hygiene, and `scripts/fullcheck` steps.
- `docs/DEBUGGING.md`: host and ROCm/HIP device debugging (`gdb`, sanitizers, Valgrind, `perf`, `debug` preset + `rocgdb`, device `printf`, `HIP_TRACE_API`/`AMD_LOG_LEVEL`, `scripts/profile-summary`).
- `docs/PERF.md`: quiet-machine rules, ReBAR diagnostics, DS4.1 `opbench` baseline table, `gpu4` end-to-end throughput summary, `scripts/profile-summary` recipes, and pointer to workspace root `docs/amd/AMIOM_PERF.md`.
- `docs/engine.md`: `build/amiom` CLI, Protocol 6 JSONL request/score/generation behavior, Prompt Cache device path, configuration keys, 4× R9700 + `247 GiB` Memory Ledger, startup/shutdown order, and `Reproducible Mode`.
- `docs/ENGINE-JSONL.md`: Protocol 6 JSONL wire specification (stdin requests, stdout token/final/busy events, stderr diagnostics, warnings, error codes, grammars, and exit codes).
- `docs/SERVER.md`: `build/amiom-server` CLI, configuration keys, `scripts/device-run --all-gpus --ram` supervision configs (`configs/`), wire endpoints, and `1214` prompt/tool/DSML parity rules.
- `docs/EXPERT-PLACEMENT.md`: exclusive `Expert Cache` + THP-pinned `Host Cache`, marginal-utility warm start + 79 massive pins + `80/20` refresh, `hysteresis` `Placement Policy` + prefill scan isolation, `vram_loan`, online minimax hybrid Zen-2 AVX2/PCIe dispatcher, and `512 KiB` promotion pacing.
- `docs/PROMPT-CACHE.md`: 1× TP-dedup rank-0 `Cache Block`s and compact `Restore Point`s, smart head/pre-answer/fork points, `Prefill Coalescer`, 6-tier GDSF retention + `8 MiB`-staged SSD spill, `ExactnessGuard`, Engram re-seeding, `CED` `full_from` protection, and bit-31 visual-span key hooks.
- `docs/HOST_SETUP.md`: end-to-end Linux host provisioning guide (BIOS/ReBAR, ROCm SDK variant, THP/CMA/sysctl, `RLIMIT_MEMLOCK` sizing formula, packages, debug/profile tools, groups, temp/lock dirs, and verification).
- `docs/adr/017-amd-ds41.md`: settled `017-AMD-DS41` architectural decisions (`TP4`, `QuantRegistry`, compact KV + `CED`, exclusive placement + `hysteresis`, hybrid dispatch, 1× `Prompt Cache`, `DSpark`, `Graph` vs AQL).
