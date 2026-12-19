# amiom.ds41: agent instructions

`amiom.ds41` is the DeepSeek-V4.1-Flash C++20/HIP inference engine for AMD RDNA4 GPUs (`gfx1201`), structured after `src/ttiom.ds41` so both engines can be developed in parallel. `README.md` is for humans; this file is for agents, alongside the workspace-level `AGENTS.md` at the project root.

## Never

- Never run `claude` or any other agent CLI from the shell. Use your harness's sub-agents.
- Never open an AMD GPU on `gpu3`/`gpu4` except through `scripts/device-run --gpus N` (or `--all-gpus`): it manages the 4-GPU lock pool (`gpu0`..`gpu3`), `ROCR_VISIBLE_DEVICES`/`HIP_VISIBLE_DEVICES`, and timeouts.

## Layout

- `scripts/`:
  - `lib/machine.sh` — checkout/worktree detection, machine env loading, `TMPDIR` setup, `configure_build`, `load1`, `io_full60`.
  - `device-run` — 4-GPU pool + RAM locking, timeout, process-group kill, and re-entrancy.
  - `check-style` — `clang-format-20` on `*.{cpp,cc,hpp,h,hip}` (`--fix` rewrites files).
  - `clean-tmp` — safe per-checkout temp cleanup under `TTIOM_TMP_DIR` and `TTIOM_TEST_TMP_DIR`.
  - `test-writes` — disk-write TSV budget reporter.
  - `test-device-run.sh` — standalone host-runnable shell test suite for the base scripts.
- Work is tracked as CSW Issues in the workspace root's `.cswd/` (never run `git` inside `.cswd/`); the workflows are in `.csw/docs/WORKFLOWS.md`.

## Environment

- **Remote development (`remote-run`):** `amiom.ds41` is built, tested, and run remotely on **`gpu3`** or **`gpu4`** via `/home/rlew/projects/ttiom/.csw/bin/cswremote` (see workspace root `AGENTS.md` and `.cswd/machine.md`). Mirrors live at `~/.cswtmp/ttiom/<Issue ID>/amiom.ds41` without `.git`; run git commands locally in `.cswd/work/<Issue ID>/amiom.ds41`.
- Machine values on `gpu3`/`gpu4` live in `~/.cswtmp/remote-run/env.sh`, sourced automatically by `cswremote` (environment wins over `$main/.cswd/machine.env`).
- Hardware (`gpu3`, `gpu4`): 4× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB VRAM each, 128 GiB total), Ryzen Threadripper PRO 3945WX (12c/24t), 247 GiB RAM (no swap), `/v/data1` (7.3 TB NVMe), `/dev/shm` (124 GiB tmpfs), ROCm 10.2 / HIP 7.17 (`amdclang++`, `hipcc`, `rocprofv3`, `rocgdb`, `hipBLASLt`, `rocBLAS`, `RCCL`).
- Temp files: `TTIOM_TMP_DIR` (`/v/data1/tmp`) is the large-disk temp directory (`TMPDIR=$TTIOM_TMP_DIR/<checkout_name>`); `TTIOM_TEST_TMP_DIR` (`/dev/shm/ttiom-tests`, tmpfs) holds fast test scratch. `scripts/clean-tmp` removes both for a Worktree or Mirror.
- Production stack is C++20/HIP only; there is no Python/`uv` tooling in `amiom.ds41`.

## GPU Locking and Commands

- **GPU jobs:** run via `cswremote` on `gpu3` or `gpu4` wrapping `scripts/device-run --gpus N [--ram] [--timeout S] [--wait S] -- <cmd>` (or `--all-gpus` for all 4 GPUs). Lock ordering is strictly `gpu0` → `gpu1` → `gpu2` → `gpu3` → `ram`. Exit `75` means locks stayed busy for `--wait` s (touch your Claim and retry).
- **Script self-test:**
  ```sh
  /home/rlew/projects/ttiom/.csw/bin/cswremote -C .cswd/work/<Issue ID>/amiom.ds41 run gpu4 'scripts/test-device-run.sh'
  ```
- **Style:** `scripts/check-style` (`--fix` to rewrite).
- **Cleanup:** before `cswctl cleanup <Issue ID>`, clean remote temp files and delete the remote Mirror:
  ```sh
  /home/rlew/projects/ttiom/.csw/bin/cswremote -C .cswd/work/<Issue ID>/amiom.ds41 run --no-sync gpu4 'scripts/clean-tmp'
  /home/rlew/projects/ttiom/.csw/bin/cswremote -C .cswd/work/<Issue ID> clean gpu4
  ```

## Conventions

- C++20, HIP, and CMake; follow `.clang-format` (copied from `src/ttiom.ds41/.clang-format`).
- Test through public interfaces at agreed seams, with expected values from an independent source (skill `tdd`).
- Keep host logic separable from GPU calls so most behaviour is testable on the host without taking a GPU lock.
