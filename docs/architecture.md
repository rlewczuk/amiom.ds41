# Architecture

`amiom.ds41` is a pure C++20/HIP inference engine for DeepSeek-V4.1-Flash on 4× AMD RDNA4 (`gfx1201`, Radeon AI PRO R9700) GPUs. This document covers the repository layout, AOT HIP build, `amiom::` runtime shim, settled `TP4` multi-GPU model, `QuantFormat` registry, hybrid CPU/GPU execution, compact KV + exact `CED`, bucketed `Graph` capture boundaries, and the `amiom_add_op` custom-op pattern. Canonical terms live in `GLOSSARY.md`; settled architectural decisions live in `docs/adr/017-amd-ds41.md`.

## Repository layout

```text
app/
  main.cpp                  build/amiom CLI, Protocol 6 JSONL engine loop, signals, exit codes
  server_main.cpp           build/amiom-server pure-host HTTP/TLS server entry point
configs/                    Reference amiom-server configs (device-run, prod, https)
include/amiom/              Public C++20 headers (namespace amiom::)
  ops/                      21 custom HIP op headers (namespace amiom::ops)
  cache/                    ExpertCache, VramLoanManager, LoanedSlotPool
  chat/                     DeepSeek 1214 chat template, DSML output parser, GBNF constraints
  dense/                    Sampling types and step contracts
  engine/                   DeviceBackend, DevicePromptCache, PrefillCoalescer, SmartPoints,
                            Dspark{Runner,Gating,Verify,Grammar}, MultiSession{Runner,Scheduler}
  engram/                   EngramStreamer, RowCache, lookup & policy
  grammar/                  GBNF grammar compiler and token matcher
  host/                     QuantRegistry, HostForm, Zen-2 AVX2 CPU feature detection & ThreadPool
  hostcache/                ThpPinnedPool, HostCache
  loader/                   GgufSet, QuantFormat, UE8M0, MTP & checksum helpers
  model/                    Backbone, CedPrefill, KvCache, KvIo, GraphRunner, DSpark{Weights,Ring,Drafter}
  moe/                      Online CostModel, HybridDispatch
  placement/                Policy (Hysteresis, Colibri, Tiered, Strata, LRU, Static), WarmStart, UsageProfile
  prompt_cache/             Key (bit-31 visual-span hook), CompactCodec, GdsfRetentionPolicy, Store, SsdTier
  protocol/                 Protocol 6 JSONL wire types
  reader/                   O_DIRECT shard reader & Replicas
src/
  amiom.cpp                 Build info and library entry point
  shim/                     HIP runtime shim (Device, Stream, Event, Graph, DeviceBuffer, Tensor,
                            DataType, Shape, Error, ScopedDevice)
  ops/<name>/               21 AOT gfx1201 custom ops (registered via amiom_add_op()):
                            add, argmax, compressor_pool, engram_add, index_candidates,
                            indexer_score, linear, matmul, mhc, moe_ggml_quants, moe_mxfp4,
                            p2p_ar, rmsnorm, rope, rounding, router_act, row_write,
                            silu_glu, sparse_attn, stream_mean, topk
  {cache,chat,dense,engine,engram,grammar,host,hostcache,loader,models/deepseek,moe,
   placement,prompt_cache,protocol,reader,server,tokenizer}/
cmake/                      AmiomOptions, AmiomOps, AmiomTest, amiom-test-guard.sh, AmiomBuildInfo
scripts/                    device-run, quickcheck, fullcheck, profile-summary, check-style,
                            clean-tmp, test-writes, lib/machine.sh, sanitizers/
test/                       CTest suites (host, device, model, long) and perf/opbench
CMakePresets.json           Build presets (default, debug, asan, tsan) and test presets
```

`build/amiom-server` (`amiom_server`) is strictly pure-host C++20: it never links `libamiom`, `amiom_engine`, HIP/ROCm, or `libpython*`, supervising `build/amiom` over Protocol 6 JSONL stdio (`docs/SERVER.md`).

## Build & AOT HIP compilation

- **Standards and toolchain:** C++20, HIP 20, C11, Ninja generator, `CMAKE_EXPORT_COMPILE_COMMANDS=ON`. All `.hip` kernels compile AOT for `CMAKE_HIP_ARCHITECTURES=gfx1201` (embedded fatbins; zero runtime JIT). Decode GEMV kernels that benefit from Wave64 (`MXFP4`, `IQ3_XXS`, `IQ2_S`) compile in separate `-mwavefrontsize64` translation units because `gfx1201` WMMA builtins require Wave32.
- **Compiler invariants (`gfx1201`):** Never compile with `-mcumode`; use min-only `amdgpu_waves_per_eu(n)` (never equal `(n, n)` max caps, which trigger LLVM VGPR-allocation padding up to `248 VGPRs`); keep prefill WMMA/attention LDS `≤ 32,768 B` for 2 CTAs/CU; restrict `__builtin_nontemporal_load` to decode GEMV only.
- **Linker & presets (`CMakePresets.json`):** `CMakeLists.txt` keeps C++ as preferred linker language (`mold` + `ccache`). Presets: `default` (`build/`, `RelWithDebInfo`), `debug` (`build-debug/`, `-O0 -g`, `rocgdb`), `asan` (`build-asan/`), `tsan` (`build-tsan/`).

## `amiom::` shim & TTNN conceptual map

`amiom::` mirrors `ttiom.ds41`'s engine abstractions over flat RDNA4 VRAM without Tenstorrent-specific concepts (`TILE_LAYOUT`, `L1`/`DRAM`, `CoreRangeSet`, `CQ0`/`CQ1`):

| `ttiom.ds41` (TTNN / TT-Metal) | `amiom.ds41` (`amiom::`) | Notes |
|---|---|---|
| `MeshDevice` | `Device` | One per GPU ordinal; 4 instances coexist in one process (`TP4`) |
| `CQ0` (compute), `CQ1` (transfer) | `Device::compute_stream()`, `Device::transfer_stream()` | Non-blocking `Stream` wrappers (`hipStreamNonBlocking`) |
| `MeshEvent` | `Event` | Cross-stream fences (`record()`, `wait()`) and GPU timing |
| Metal Trace | `Graph` | Bucketed zero-alloc `hipGraph_t` capture/replay |
| `Tensor` + `Buffer` + views | `Tensor` + `DeviceBuffer` + `Tensor::view()` | `std::shared_ptr<DeviceBuffer>`, alignment/bounds-checked views |
| `MemoryConfig` / tilized layout | `StorageLayout` (`RowMajor`, `OpaquePacked`) | Flat GDDR6 VRAM; raw GGML blocks stored directly |
| Coded Form / Host Pack | `DataType` (12 native + 22 GGML) + `QuantRegistry` | Direct unmodified GGUF execution on GPU and CPU |

## Settled `TP4` multi-GPU model & ReBAR

- **No global singleton:** Four `amiom::Device` handles (`device.ids=[0,1,2,3]`) coexist in one process; every HIP call scopes the active ordinal via `amiom::detail::ScopedDevice`.
- **Bounded custom P2P All-Reduce (`amiom::ops::p2p_allreduce`, zero RCCL):** Dense layers and attention heads are `TP4`-sharded across the 4 R9700 cards (`2.56 TB/s` aggregate VRAM BW) and synchronized via custom BF16 all-reduce (fused with mHC/RMSNorm in `p2p_allreduce_mhc_rmsnorm`), using `s_wait_storecnt 0` + `SCOPE_SYS` release/acquire atomics and exact FP32-ordered reduction:
  - **`PeerVramUncached` (default with ReBAR ON):** When `Device::is_large_bar()` (`32 GiB` BAR0) and `hipDeviceCanAccessPeer == 1` across all 12 pairs, `P2pTransport::Auto` allocates `hipDeviceMallocUncached` peer buffers (`9.1–11.9 µs` pipelined `10 KiB` AR, `8–22%` faster than `CoherentShm`).
  - **`CoherentShm` fallback:** If ReBAR is inactive (`256 MiB` BAR0), `P2pTransport::Auto` falls back automatically to zero-copy `hipHostMallocCoherent | hipHostMallocMapped` and emits a one-time `rebar_disabled` startup warning alongside the `{"rebar": ...}` diagnostic event.
- **Peer copies (`copy_peer`):** Uses `hipMemcpyPeerAsync` (`27.6 GB/s` unidir, `53.8 GB/s` full-duplex bidir with ReBAR) or host-staged fallback if P2P is unavailable.

## `DataType` & `QuantFormat` registry (`QuantRegistry`)

`include/amiom/dtype.hpp` defines 12 RDNA4 scalar types (`F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`..`BOOL`) and 22 GGML block-quantized formats (`Q4_0`..`Q8_K`, `IQ1_S`..`IQ4_XS`, `MXFP4`).

`QuantRegistry` (`include/amiom/loader/quant_format.hpp`, `include/amiom/host/quant_registry.hpp`) binds each supported quant type (`MXFP4`, `IQ3_XXS`, `Q3_K`, `IQ2_S`, `IQ2_XXS`, `IQ2_XS`, `IQ3_S`, `Q8_0`, `Q6_K`) to its block geometry, Zen-2 AVX2 host kernel (`src/host/`), and RDNA4 HIP kernel (`src/ops/moe_mxfp4/`, `src/ops/moe_ggml_quants/`). Per-`(layer, matrix)` GGUF metadata selects kernels automatically, running native `1214` `MXFP4` and unmodified 7-quant `UD-IQ3_XXS` checkpoints directly without offline conversion.

## Hybrid CPU/GPU execution & expert placement

- **Exclusive residency:** `Routed Expert`s (`40 × 384 = 15,360`) are partitioned exclusively across `EP4` GPU `Expert Cache` (`~80–85 GiB` usable across 4 cards) and a THP-pinned `Host Cache` (`mmap` + `MADV_HUGEPAGE` + `MADV_COLLAPSE` before `hipHostRegister`), eliminating KFD compaction stalls and achieving zero steady-state SSD expert reads on `MXFP4` (`docs/EXPERT-PLACEMENT.md`).
- **Online minimax hybrid dispatch (`HybridColdExpertHook`):** Cold picks split dynamically between `8` CCX-spread Zen-2 AVX2 worker threads (`{0,3,6,9,1,4,7,10}`, reserving 1 core/CCX `{2,5,8,11}` for GPU/H2D/Engram drivers) and 4-stream PCIe H2D to GPU, while background `Promotion`s pace in `512 KiB` chunks behind `PromotionPacingGate`.
- **Async NVMe `Engram`:** `EngramStreamer` (`src/engram/`) streams `264 B` rows via `O_DIRECT` `io_uring` (`QD=64–128`) behind a `RowCache`, issuing urgent Layer-1 reads ahead of Layer-14 reads and rolling back `SessionHasherState` on rejected DSpark drafts.

## Compact KV, exact `CED`, 1× `Prompt Cache` & `DSpark`

- **Compact KV (`kv_format` 2):** Global + Indexer KV packs to `890 B/tok` (FP4 values + FP8/E8M0 scales) plus `528 B/tok` FP8 SWA rings across 40 layers, replicated `4×` across TP ranks (`~3.44–3.64 GiB/card` for `4×1M`, `8×500K`, `16×250K`).
- **Exact `CED` (`PSK-L20`):** When `prefill.layer_skip=true`, layers `0–19` + layer-20 Global/Index KV run on all prompt rows while layers `20` (attn/MoE/SWA)–`39` run only on the last `prefill.keep_tokens` rows (`2,560` exact receptive-field cone; `140` opt-in), respecting `PrefillInputs::full_from_positions` so planned `Restore Point`s are never skipped.
- **1× TP-dedup `Prompt Cache`:** `KvIo` captures `512`-token `Cache Block`s (`455,680 B`) and compact `Restore Point`s (`≤ 7,081,032 B`) once from rank 0 and broadcasts to all ranks on restore behind `Event` fences (`docs/PROMPT-CACHE.md`).
- **3-stage `DSpark` (`mtp.0..2`):** Embedded `MXFP4` default (`2.26 GiB`/rank) with `PSK-DS` 128-row priming, exact sample-and-match verification, non-blocking DSML/GBNF grammar trim, and Dinkelbach gating capped at `dspark.draft_max_lanes=6`.

## Zero-copy views & bucketed `Graph` capture boundaries

- **Zero-copy `Tensor::view()`:** Shares `std::shared_ptr<DeviceBuffer>` with checked alignment (`abs_offset % dtype_info(dtype).alignment == 0`) and bounds; zero allocation or copy.
- **Bucketed zero-alloc `amiom::Graph` replay (`src/models/deepseek/graph_runner.cpp`):**
  - Decode shapes are captured once per bucket (`hipStreamCaptureModeThreadLocal`) over preallocated input, scratch, and output `Tensor`s using only preallocated `out` op overloads (zero `hipMalloc`/`hipFree` or host sync inside capture).
  - **Capture boundary invariant:** Asynchronous host I/O (`EngramStreamer` NVMe reads, `HostCache` / PCIe H2D cold-expert dispatch, `KvIo` Prompt Cache transfers, and `Promotion` uploads) **never executes inside a captured `Graph`**. It runs on host / `transfer_stream()` outside graphs behind explicit `amiom::Event` fences, with device-side live row counts and `GraphCaptureGuard` enforcing zero allocations during capture.

## Custom op pattern (`amiom_add_op`)

Every custom device op lives in `src/ops/<name>/` with public header `include/amiom/ops/<name>.hpp` (`namespace amiom::ops`):

1. **Overloads:** Allocating (`[[nodiscard]] Tensor <name>(..., Stream* = nullptr)`) and preallocated Graph-safe (`void <name>(..., Tensor& out, Stream* = nullptr)`), defaulting to `compute_stream()`.
2. **Files:** `<name>_detail.hpp` (pure host-testable validation and launch-config math), `<name>.cpp` (validation + `ScopedDevice` + launch), `kernels/<name>.hip` (AOT `gfx1201` kernels + `AMIOM_HIP_CHECK(hipGetLastError())`), and `CMakeLists.txt` calling `amiom_add_op(<name> SOURCES ... KERNELS ...)`.
3. **Tests (`test/ops/test_<name>.cpp`):** Registered as `host_op_<name>` (`LABEL host`) and `device_op_<name>` (`LABEL device GPUS 1` or `2`/`4`) testing numerical parity against an independent reference, non-zero-offset `Tensor::view()`, and zero-alloc `Graph` capture/replay.
