# Performance tools

Measuring and profiling `amiom.ds41` GPU ops on `gpu3`/`gpu4`.

## Rules

- **Build preset:** Always measure with the `default` preset (`RelWithDebInfo`, `build/`). Never benchmark `debug`, `asan`, or `tsan` builds.
- **Quiet machine (`gpu3`/`gpu4`):** Record performance numbers only when 1-minute load is under `12` (physical cores on Ryzen Threadripper PRO 3945WX) and `/proc/pressure/io` `full avg60 < 5`. `opbench` prints both values at start and end.
- **GPU locking:** Every GPU benchmark or live profile runs under `scripts/device-run --gpus 1` (via `cswremote` on `gpu3` or `gpu4`).

## Resizable BAR (ReBAR)

Multi-GPU 4× R9700 hosts (`gpu3`, `gpu4`) are expected to have **Resizable BAR / Above 4G Decoding** enabled in BIOS so all 4 GPUs expose their full 32 GiB BAR0 (`hipDeviceAttributeIsLargeBar == 1`, `hipDeviceCanAccessPeer == 1` across all 12 pairs).

- With ReBAR enabled, `P2pTransport::Auto` selects `PeerVramUncached` (`8–22%` faster pipelined decode all-reduce than `CoherentShm`) and `amiom::copy_peer` uses `hipMemcpyPeerAsync` (`27.6 GB/s` unidir, `53.8 GB/s` full-duplex bidir).
- If ReBAR is disabled on any GPU in a multi-GPU run (or P2P falls back from `PeerVramUncached`), `DeviceBackend` degrades automatically to `CoherentShm` / host-staged peer copies and emits a one-time `rebar_disabled` startup warning alongside the `{"rebar": ...}` diagnostic event.
- Verified `gpu4`/`gpu3` hardware state, pipelined all-reduce A/B, P2P throughput, 4-stream H2D/D2H parity, and host CPU-load measurements live in `docs/amd/exp/rebar/REPORT.md` (workspace root).

## `opbench`

`build/test/perf/opbench` microbenchmarks `amiom::ops::` kernels as zero-alloc `amiom::Graph` replays timed with `amiom::Event` pairs.

### CLI & usage

```sh
# List all benches (name, default reps, bytes/FLOPs) — never opens a HIP device
build/test/perf/opbench --list
build/test/perf/opbench --list 'add/*'

# Show usage
build/test/perf/opbench --help

# Run all benches on 1 GPU
scripts/device-run --gpus 1 -- build/test/perf/opbench

# Filter by fnmatch glob(s) and override calls per graph replay
scripts/device-run --gpus 1 -- build/test/perf/opbench --reps 10 'matmul/*f16*'

# Run via CTest (registered as LABEL model GPUS 1 TIMEOUT 300)
scripts/device-run --gpus 1 -- ctest --test-dir build -R '^opbench$' -V
```

- **`AMIOM_OPBENCH_ARGS`:** Extra arguments (whitespace-split) appended after `argv`, useful when invoking through CTest (e.g. `AMIOM_OPBENCH_ARGS='--reps 5 add/*'`).
- **Host-safe `--list`:** Verified on every `scripts/quickcheck` by `host_opbench_list` with empty `HIP_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES`.
- **Exit codes:** `0` success, `1` runtime error, `2` usage error or glob matching no bench.

### Timing method & output columns

For each selected bench, `opbench`:
1. Preallocates zero-initialized input and output tensors on `Device(0)`.
2. Runs 2 warmup calls on `compute_stream()` and synchronizes.
3. Captures `reps` back-to-back calls into an `amiom::Graph`.
4. Replays the graph 6 times, timing each replay with `Event::record()` / `Event::elapsed_ms()`, discarding replay 0, and dividing each of the remaining 5 samples by `reps`.

Output columns:
- **`<name>`:** Bench identifier (`<op>/<dtype>-<shape>`).
- **`<median> us/call (min <min>)`:** Median and minimum per-call GPU time in microseconds across the 5 timed replays.
- **`GB/s`:** Effective memory bandwidth (`bytes / (median_us * 1e3)`) for memory-bound ops (`add`, counting 3× tensor bytes: 2 reads + 1 write).
- **`TFLOP/s`:** Effective compute throughput (`flops / (median_us * 1e6)`) for compute-bound ops (`matmul`, counting `2 * M * N * K` FLOPs).

## `scripts/profile-summary`

`scripts/profile-summary` aggregates `rocprofv3 --kernel-trace` CSV output into a per-kernel timing table sorted by `total_us` descending.

```sh
# Live capture (requires GPU lock; temporary CSV dir under $TMPDIR is cleaned up on exit)
scripts/device-run --gpus 1 -- scripts/profile-summary -- build/test/perf/opbench --reps 5 '*add*'

# Live capture keeping raw rocprofv3 CSVs in <dir>
scripts/device-run --gpus 1 -- scripts/profile-summary --out "$TMPDIR/prof" -- build/test/perf/opbench --reps 5 '*add*'

# Offline summary of an existing kernel-trace CSV (no GPU lock needed)
scripts/profile-summary "$TMPDIR/prof"/*_kernel_trace.csv
```

Output columns:
- **`kernel`:** Demangled HIP kernel symbol name from `rocprofv3`.
- **`calls`:** Total kernel dispatches across the traced run.
- **`total_us`**, **`mean_us`**, **`min_us`**, **`max_us`:** Kernel GPU execution time in microseconds.
- **`pct`:** Share of total GPU kernel time across all kernels in the trace.

## Reference baseline (`gpu4`)

Recorded on **2026-12-19** on **`gpu4`** (`AMD Radeon AI PRO R9700 (gfx1201)`), `default` (`RelWithDebInfo`) preset, quiet machine (`1-min load 0.13 -> 0.28`, `io full avg60 0.00 -> 0.00`, from `016-AMIOM-SHIM/OPBENCH/v-001.md`):

| Bench | Median (µs/call) | Min (µs/call) | Throughput |
|---|---:|---:|---:|
| `add/f32-1m` | 10.21 | 10.08 | 1232.9 GB/s |
| `add/f32-16m` | 330.75 | 330.72 | 608.7 GB/s |
| `add/bf16-1m` | 8.42 | 8.39 | 747.1 GB/s |
| `add/bf16-16m` | 166.52 | 166.51 | 604.5 GB/s |
| `add/f16-1m` | 8.45 | 8.42 | 744.8 GB/s |
| `add/f16-16m` | 166.50 | 166.48 | 604.6 GB/s |
| `matmul/f32-32x1024x1024` | 150.45 | 150.17 | 0.446 TFLOP/s |
| `matmul/f32-512x512x512` | 212.77 | 211.51 | 1.262 TFLOP/s |
| `matmul/bf16-32x1024x1024` | 154.89 | 154.07 | 0.433 TFLOP/s |
| `matmul/bf16-512x512x512` | 215.68 | 214.83 | 1.245 TFLOP/s |
| `matmul/f16-32x1024x1024` | 153.61 | 152.52 | 0.437 TFLOP/s |
| `matmul/f16-512x512x512` | 212.98 | 212.32 | 1.260 TFLOP/s |

*(Note: `1m` `add` fits in RDNA4 Infinity Cache; `16m` `add` measures sustained GDDR6 bandwidth; `matmul` here is the naive baseline kernel prior to WMMA/hipBLASLt optimization.)*

To recapture on a quiet `gpu3` or `gpu4` host:

```sh
cswremote -C .cswd/work/<Issue ID>/amiom.ds41 run gpu4 \
  "cmake --build build && scripts/device-run --gpus 1 -- build/test/perf/opbench"
```
