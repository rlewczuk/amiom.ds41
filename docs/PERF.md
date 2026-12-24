# Performance tools & baselines

Measuring, profiling, and verifying `amiom.ds41` GPU ops and end-to-end DeepSeek-V4.1-Flash performance on `gpu3`/`gpu4`. For the full technical performance record across all experiments (`bench-topo`, `rebar`, `avx2-moe`, `kernel-tuning`, `placement`, `dspark`, `perf-sweep`), comparator tables (`llama.cpp`, `Radiance`), `EXP-AQL-CHAIN` resolution, and host/OS tuning recommendations, see workspace root `docs/amd/AMIOM_PERF.md`.

## Rules

- **Build preset:** Always measure with the `default` preset (`RelWithDebInfo`, `build/`). Never benchmark `debug`, `asan`, or `tsan` builds.
- **Quiet machine (`gpu3`/`gpu4`):** Record performance numbers only when 1-minute load is under `12` (physical cores on Ryzen Threadripper PRO 3945WX) and `/proc/pressure/io` `full avg60 < 5`. `opbench` prints both values at start and end.
- **GPU locking:** Every GPU benchmark or live profile runs under `scripts/device-run --gpus 1` (single-card ops) or `scripts/device-run --all-gpus --ram` (4-GPU engine/server).

## Resizable BAR (ReBAR)

Multi-GPU 4× R9700 hosts (`gpu3`, `gpu4`) are expected to have **Resizable BAR / Above 4G Decoding** enabled in BIOS so all 4 GPUs expose their full `32 GiB` BAR0 (`hipDeviceAttributeIsLargeBar == 1`, `hipDeviceCanAccessPeer == 1` across all 12 pairs).

- With ReBAR enabled, `P2pTransport::Auto` selects `PeerVramUncached` (`8–22%` faster pipelined decode all-reduce than `CoherentShm`: `9.1–11.9 µs` at `10 KiB`) and `amiom::copy_peer` uses `hipMemcpyPeerAsync` (`27.6 GB/s` unidir, `53.8 GB/s` full-duplex bidir).
- If ReBAR is disabled on any GPU in a multi-GPU run, `DeviceBackend` degrades automatically to `CoherentShm` / host-staged peer copies and emits a one-time `rebar_disabled` startup warning alongside the `{"rebar": ...}` diagnostic event.

## `opbench`

`build/test/perf/opbench` microbenchmarks `amiom::ops::` kernels as zero-alloc `amiom::Graph` replays timed with `amiom::Event` pairs (2 warmups + 6 replays discarding replay 0 → median and min per call).

```sh
# List all benches (host-safe, never opens a GPU)
build/test/perf/opbench --list
build/test/perf/opbench --list 'moe_mxfp4/*'

# Run all benches on 1 GPU
scripts/device-run --gpus 1 -- build/test/perf/opbench

# Filter by fnmatch glob(s) and override reps per graph replay
scripts/device-run --gpus 1 -- build/test/perf/opbench --reps 10 'sparse_attn/*'

# Run via CTest (LABEL model GPUS 1 TIMEOUT 300)
scripts/device-run --gpus 1 -- ctest --test-dir build -R '^opbench$' -V
```

- `AMIOM_OPBENCH_ARGS` appends extra arguments when invoked through CTest. Exit codes: `0` success, `1` runtime error, `2` usage/no-match.

### DS4.1 `opbench` baseline (`gpu4`, `gfx1201`)

Recorded on quiet **`gpu4`** (`AMD Radeon AI PRO R9700`, ROCm `10.2.0`, `default` preset, `load1 1.45 -> 1.45`, `io full avg60 1.31 -> 1.27`, source `docs/amd/exp/kernel-tuning/data/opbench_baseline.txt`):

| Bench | Median (µs/call) | Min (µs/call) | Throughput |
|---|---:|---:|---:|
| `indexer_score/fp4-1x65536` | 17.80 | 17.75 | 265.6 GB/s |
| `indexer_score/fp4-512x4096` | 279.06 | 274.46 | 61.563 TFLOP/s |
| `indexer_score/bf16-1x65536` | 16.35 | 16.31 | 1042.8 GB/s |
| `moe_mxfp4/gemv-1x2304x5120` | 34.04 | 33.98 | 184.5 GB/s |
| `moe_mxfp4/gemv-1x5120x2304` | 32.73 | 32.59 | 191.9 GB/s |
| `moe_mxfp4/wmma-300x2304x5120` | 163.57 | 162.77 | 43.270 TFLOP/s |
| `moe_mxfp4/wmma-300x5120x2304` | 139.45 | 139.04 | 50.754 TFLOP/s |
| `moe_mxfp4/moe-1-e384-k6` | 498.77 | 497.47 | 226.2 GB/s |
| `moe_ggml/gemv-1-iq3_xxs-2304x5120` | 27.46 | 27.44 | 165.0 GB/s |
| `moe_ggml/wmma-64-iq3_xxs-2304x5120` | 95.62 | 95.37 | 15.791 TFLOP/s |
| `moe_ggml/gemv-1-q3_k-2304x5120` | 20.87 | 20.70 | 243.6 GB/s |
| `moe_ggml/wmma-64-q3_k-2304x5120` | 114.99 | 114.55 | 13.131 TFLOP/s |
| `moe_ggml/gemv-1-iq2_s-2304x5120` | 27.64 | 27.56 | 137.2 GB/s |
| `moe_ggml/gemv-1-q8_0-2304x5120` | 33.77 | 33.66 | 371.6 GB/s |
| `moe_ggml/gemv-1-q6_k-2304x5120` | 25.42 | 25.33 | 381.2 GB/s |
| `moe_ggml/moe-1-mixed-ud-iq3-xxs` | 413.85 | 413.53 | 175.1 GB/s |
| `sparse_attn/fp4-dec-h16-k640` | 23.51 | 23.46 | 9.2 GB/s |
| `sparse_attn/fp4-dec-h64-k640` | 28.84 | 28.80 | 10.9 GB/s |
| `sparse_attn/bf16-pre64-h64-k640` | 234.36 | 233.54 | 22.908 TFLOP/s |
| `sparse_attn/fp4-pre64-h16-k640` | 115.33 | 115.08 | 11.637 TFLOP/s |
| `sparse_attn/dual-dec-h16-k640` | 23.97 | 23.89 | 10.3 GB/s |
| `sparse_attn/dual-pre64-h64-k640` | 255.08 | 253.96 | 21.047 TFLOP/s |

*(Post-`EXP-KERNEL-TUNING` optimizations — min-only `R4D_WAVES(n)`, separate-TU Wave64 decode GEMV, 1-pass `sparse_attn` prefill, fused last-arriver decode Split-K, and zero-spill `BM=64` MXFP4 WMMA — are detailed in workspace root `docs/amd/AMIOM_PERF.md` § 2.)*

## End-to-end `gpu4` throughput summary (`56757c0`)

Measured on quiet **`gpu4`** (4× R9700, `210 W`, ReBAR ON, `TP4`, native `1214` `MXFP4` + FP8 `--engram-file`, `0 B` SSD expert reads; source `docs/amd/exp/perf-sweep/REPORT.md`):

| Workload (`1214` `MXFP4`, `TP4`) | `gpu4` Median | `gpu3` Parity | Notes |
|---|---:|---:|---|
| Decode `C1` (`drafter=off` / `embedded`) | `11.87` / `14.96 tok/s` | `12.40 tok/s` (`off`) | `+26%` embedded DSpark |
| Decode `C8` (`drafter=off` / shipped profile) | `8.64` / `11.5 tok/s` | `8.90 tok/s` | Shortfall vs `80 tok/s` floor (`018-AMD-DS41-PERF`) |
| Cold prefill `16K` / `64K` (exact CED `keep=2560`) | `355.5` / `356.0 tok/s` | `356.0` / `359.0 tok/s` | `prefill.layer_skip=true`; opt-in `keep=140`: `516–571 tok/s` |
| Warm `Prompt Cache` restore `16K` / `64K` | `262.1 ms` (`193×`) / `83.1 ms` (`2,315×`) | — | `99.99%` cached tokens from Host Tier |
| `build/amiom-server` HTTP `C8` / `C16` (`2K+64`) | `8.2` / `8.4 tok/s` e2e | `8.3` / `8.5 tok/s` | 100% HTTP 200 |
| Multi-session `4×1M` / `8×500K` / `16×250K` | `5.3` / `3.4` / `2.9 tok/s` (`gpu3`) | `gpu3` | `0 B` SSD expert reads, `100%` THP |

## `scripts/profile-summary`

`scripts/profile-summary` aggregates `rocprofv3 --kernel-trace` CSV output into a per-kernel timing table (`kernel`, `calls`, `total_us`, `mean_us`, `min_us`, `max_us`, `pct`) sorted by `total_us` descending.

```sh
# Single-GPU op microbenchmark profile (temp CSV dir cleaned on exit)
scripts/device-run --gpus 1 -- scripts/profile-summary -- build/test/perf/opbench --reps 5 'moe_mxfp4/*'

# Keep raw rocprofv3 CSVs for dispatch-gap or AMDHSA analysis
scripts/device-run --gpus 1 -- scripts/profile-summary --out "$TMPDIR/prof" -- build/test/perf/opbench --reps 5 'sparse_attn/*'

# Full 4-GPU engine decode trace
scripts/device-run --all-gpus --ram --timeout 1350 -- scripts/profile-summary --out "$TMPDIR/prof_4gpu" -- build/amiom --model "$AMIOM_MODEL" --engram-file "$AMIOM_ENGRAM_FILE" --drafter off

# Offline summary of an existing kernel-trace CSV (no GPU lock needed)
scripts/profile-summary "$TMPDIR/prof"/*_kernel_trace.csv
```
