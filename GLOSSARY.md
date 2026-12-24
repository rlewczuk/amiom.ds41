# amiom

`amiom.ds41` is the DeepSeek-V4.1-Flash C++20/HIP inference engine for AMD RDNA4 (`gfx1201`) GPUs.

## Language

### Hardware & Execution

**amiom**:
The AMD RDNA4 inference engine (`build/amiom`), its HTTP server (`build/amiom-server`), and its C++20/HIP runtime shim (`libamiom`, namespace `amiom::`), structured in parallel with `ttiom.ds41`.
_Avoid_: hip-ttiom, rocm-engine

**RDNA4 (`gfx1201`)**:
The target AMD GPU architecture (AMD Radeon AI PRO R9700, 32 GiB VRAM per card, 4 cards per host on `gpu3` and `gpu4`). All `.hip` kernels are compiled AOT for `gfx1201`.
_Avoid_: CDNA, MI-series, generic ROCm

**TP4 Multi-GPU**:
The settled 4-GPU tensor-parallel execution model for DeepSeek-V4.1-Flash inside one process (`device.ids=[0,1,2,3]`), synchronizing ranks with bounded custom P2P All-Reduce (`amiom::ops::p2p_allreduce` over `PeerVramUncached` with ReBAR or `CoherentShm` fallback) and zero RCCL. Point-to-point peer copies between `Device` instances still use `copy_peer()`.
_Avoid_: Pipeline-Parallel Multi-GPU (superseded for DS4.1), multi-process MPI, RCCL mesh

**GPU Lock Slot**:
One of the four per-host lock files (`gpu0.lock`..`gpu3.lock` under `$TTIOM_LOCK_DIR`) managed by `scripts/device-run --gpus N` / `--all-gpus` in ascending order (`gpu0` → `gpu1` → `gpu2` → `gpu3` → `ram`) to isolate concurrent GPU jobs via `ROCR_VISIBLE_DEVICES` (unsetting `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` to avoid double-filtering).
_Avoid_: device lock (singular; Tenstorrent hosts have one card)

### Runtime & Synchronization

**Device**:
An `amiom::Device` handle owning one HIP device ordinal, its `compute_stream()` and `transfer_stream()`, allocation byte counter, peer-access cache, ReBAR (`is_large_bar()`) query, and lazily initialized `hipBLASLt` and `rocBLAS` handles. Non-copyable and non-movable; multiple `Device` instances coexist in one process.
_Avoid_: MeshDevice, global context, singleton device

**Stream**:
An `amiom::Stream` RAII wrapper around a non-blocking `hipStream_t` bound to a specific `Device`. Each `Device` provides a default `compute_stream()` (kernels) and `transfer_stream()` (host↔device and peer copies).
_Avoid_: command queue, CQ0, CQ1

**Event**:
An `amiom::Event` RAII wrapper around `hipEvent_t` bound to a `Device`, used for cross-stream synchronization (`record()`, `wait()`, `synchronize()`) and GPU-side elapsed timing (`Event::elapsed_ms()`).
_Avoid_: MeshEvent, fence (alone)

**Graph**:
An `amiom::Graph` RAII wrapper around `hipGraph_t` and `hipGraphExec_t` bound to a `Device`. Records a sequence of stream operations once (`begin_capture()` / `end_capture()`) and replays them with minimal host overhead (`replay()`), requiring preallocated output buffers and zero device allocations during capture.
_Avoid_: Metal trace, Trace

**`copy_peer`**:
`amiom::copy_peer(src, dst, stream)`, which copies tensor bytes between two `Device` instances using `hipMemcpyPeerAsync` after enabling peer access (`Device::enable_peer_access()`), falling back to a host-staged copy when P2P is unavailable, or `hipMemcpyDeviceToDevice` when source and destination share a `Device`.
_Avoid_: all-reduce, RCCL send/recv

### Memory, Tensors & Quantization

**DeviceBuffer**:
An `amiom::DeviceBuffer` RAII allocation (`hipMalloc` / `hipFree`) owned through `std::shared_ptr<DeviceBuffer>`, bound to its allocating `Device`, and tracked in `Device::allocated_bytes()`.
_Avoid_: raw device pointer, DRAM buffer, L1 buffer

**Tensor**:
An `amiom::Tensor` lightweight value view over a shared `DeviceBuffer`, carrying `byte_offset`, `Shape`, `DataType`, `StorageLayout`, and owning `Device*`. `Tensor::view()` creates a zero-copy sub-view sharing the same `DeviceBuffer` after checking alignment and bounds.
_Avoid_: HostTensor (CPU-side array), tilized tensor

**StorageLayout**:
`amiom::StorageLayout`, describing how a `Tensor`'s bytes are arranged in device memory:
- `RowMajor`: contiguous row-major elements (or contiguous GGML blocks along the innermost dimension).
- `OpaquePacked`: kernel-specific packed weight layout (such as preshuffled or library-packed weights) that generic elementwise ops reject.
_Avoid_: `TILE_LAYOUT`, `ROW_MAJOR_LAYOUT`, `MemoryConfig`

**DataType**:
`amiom::DataType`, covering 12 RDNA4 native scalar types (`F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `BOOL`) and 22 GGML/GGUF block-quantized formats (`Q4_0`..`Q8_K`, `IQ1_S`..`IQ4_XS`, `MXFP4`). Block-quantized tensors are stored as raw GGML blocks on device for fused dequantization kernels.
_Avoid_: Coded Form, Native Form, BFP8_b

**QuantFormat** (`QuantRegistry`):
The per-tensor GGML quantization descriptor and registry (`include/amiom/loader/quant_format.hpp`, `include/amiom/host/quant_registry.hpp`) that binds each supported GGML dtype (`MXFP4`, `IQ3_XXS`, `Q3_K`, `IQ2_S`, `IQ2_XXS`, `IQ2_XS`, `IQ3_S`, `Q8_0`, `Q6_K`) to its block geometry, Zen-2 AVX2 host kernel, and RDNA4 HIP device kernel so mixed-quant checkpoints (`UD-IQ3_XXS`) run unmodified without offline repacking.
_Avoid_: hardcoded quant switch, Coded Pack

### Model, CED & DSpark

**Backbone**:
All DeepSeek-V4.1-Flash model weights except `Engram`, the `Drafter`, and any vision tower: 40 layers (20 SWA + 20 Global/DSA sparse attention, 4-stream mHC residual, shared expert, and 384 `Routed Expert`s per layer).
_Avoid_: base model (ambiguous with GGUF file)

**Engram**:
The model's hashed n-gram lookup tables (`264 B/row`, layers 1 and 14), streamed asynchronously from local NVMe via `O_DIRECT` `io_uring` (`EngramStreamer`) with an in-RAM `RowCache` and strictly separated from expert I/O accounting.
_Avoid_: PLE, n-gram embedding

**CED** (Context-Edge Decoding / Layer-20 Prefill Skip):
Exact prefill pruning (`PSK-L20`, `prefill.layer_skip=true`) that executes layers `0–19` plus layer-20 Global KV / Indexer-K stores across all prompt rows and executes layers `20` (attention/MoE/SWA) through `39` only on the last `prefill.keep_tokens` rows (`2,560` exact receptive-field cone, `140` opt-in aggressive mode), protecting planned `Restore Point`s via `full_from_positions`.
_Avoid_: layer dropping, approximate prefill

**`PSK-L20`**:
The exact Layer-20 prefill-skip boundary of `CED`, matching the `1 + 19 × 127 = 2,414`-row SWA receptive field (rounded to `2,560` rows) for bit-exact final-token logits in `Reproducible Mode`.
_Avoid_: partial prefill

**`PSK-DS`**:
DSpark prefill priming that runs the `Drafter` context pass only over the last `128` prompt rows' layer-`37..39` taps (`mean` of 4 mHC streams), populating its SWA ring before the first speculative step.
_Avoid_: full drafter prefill

**Drafter** (`DSpark`):
DeepSeek-V4.1-Flash's 3-stage (`mtp.0..2`, 128 experts top-3, `block_size=5`, `128`-row Compact FP8 SWA ring) speculative-decoding module (`--drafter embedded|off|<gguf>`), verified with exact sample-and-match and non-blocking DSML/GBNF grammar trim.
_Avoid_: draft model (alone), speculative head

**Accepted Length**:
Mean number of target-verified tokens committed per speculative decode step (`1` guaranteed bonus token plus `0..block_size` accepted draft tokens).
_Avoid_: draft length, hit rate

**Dinkelbach Gating**:
Adaptive speculative-decoding gating (`include/amiom/engine/dspark_gating.hpp`) that solves `S_i > λ* · row_ms` using calibrated `(confidence, top2_margin)` acceptance probabilities, empirical `(modeled_base_ms, modeled_row_ms)` step costs, and the hard concurrency cap `dspark.draft_max_lanes` (`6`) to block-skip speculation cleanly above break-even concurrency.
_Avoid_: static speculation, fixed-k drafting

### Expert Placement & Streaming

**Routed Expert**:
One of the 384 per-layer MoE experts (`dim=5120`, `inter=2304`, gate+up+down) from which the router picks top-6 per token.
_Avoid_: dynamic expert

**Shared Expert**:
The dense per-layer expert evaluated for every token and permanently resident in VRAM.

**Hot Expert**:
A `Routed Expert` currently held in GPU VRAM (`Expert Cache`), computed directly on RDNA4.
_Avoid_: cached expert, VRAM expert

**Cold Expert**:
A `Routed Expert` not in VRAM, dispatched via `HybridColdExpertHook` either to Zen-2 AVX2 CPU workers or streamed asynchronously over PCIe H2D to GPU from `Host Cache`.
_Avoid_: CPU expert

**Offline Expert**:
A `Cold Expert` whose `Host Variant` is not resident in `Host Cache` and must be read from NVMe before execution (zero in steady state under 4× R9700 + `247 GiB` exclusive residency).
_Avoid_: SSD expert, streamed expert

**Expert Cache**:
The per-GPU VRAM pool reserved for `Hot Expert`s (`EP4`-partitioned across the 4 R9700 cards). Residency changes only at a `Commit` between steps.

**Host Cache**:
The THP-pinned (`mmap` + `MADV_HUGEPAGE` + `MADV_COLLAPSE` before `hipHostRegister`) host RAM pool holding `Host Variant`s exclusively with `Expert Cache` under the `Memory Ledger` cap.

**Host Form**:
The per-`(layer, matrix)` GGML quantization layout of a run's `Host Variant`s, inferred directly from `model` (lossless `MXFP4`) or an optional `host_model` overlay GGUF via `QuantRegistry`.
_Avoid_: Host Pack, Coded Pack

**Promotion** / **Eviction**:
A `Cold Expert` moving from `Host Cache` into `Expert Cache` (chunked at `512 KiB` behind `PromotionPacingGate`), and a `Hot Expert` leaving `Expert Cache` (with zero-SSD D2H demotion when no host copy exists).

**Placement Policy**:
The pure policy (`include/amiom/placement/policy.hpp`; default `hysteresis` `2.2 / 4.5` in `HysteresisPolicy`, plus `colibri`, `tiered`, `strata`, `lru`, `static`) deciding `Promotion`, `Eviction`, host admission, and prefill scan isolation (`V4_RAM_PROMPT_COLD`).

**Usage Profile**:
Saved per-expert routing heat counts (`usage-profile.shipped` + learned counts refreshed `80%` recent / `20%` historical) used for marginal-utility warm start and `expert_major` cold `Fill`.
_Avoid_: heat profile

**`vram_loan`**:
Dynamic borrowing of idle prefill-scratch / KV VRAM slack as temporary decode expert slots (`vram_loan.hysteresis=1.35`, `vram_loan.min_gain=1.5`), yielded cleanly before long prefill; default `off` (`vram_loan.enabled=false`) for short-turn serving.
_Avoid_: dynamic VRAM cache

**Stream Slot**:
A bounded `Reserve` slot in `Host Cache` used during prefill scan isolation (`V4_RAM_PROMPT_COLD`, prompts `≥ 48` tokens) to stream offline experts without displacing decode residents, releasing pages with `MADV_COLD`.

**Duplicate** / **Tail Duplicate**:
A `Host Cache` copy of an expert already `Hot` in VRAM (reclaimed first by exclusive-tier GC), and the protected `Duplicate` of each layer's next eviction victim (`tail_keep=1`) kept so eviction never turns an expert `Offline`.

### Serving & Prompt Cache

**Session** / **Request** / **Conversation**:
A `Session` is one active or parked KV set (`sessions + prompt_cache.device.sessions <= 32`); a `Request` is one API/engine call running in one `Session`; a `Conversation` spans multiple `Request`s bound to a `Cache Entry`.
_Avoid_: slot (for Session), job (for Request)

**Output Constraint**:
A compiled GBNF grammar (`amiom_grammar`, `amiom_chat`) masking logits for DSML tool calls and/or JSON schema output, integrated with DSpark via non-blocking grammar trim.
_Avoid_: guided decoding, structured output

**Prompt Cache**:
The multi-tier store (`device`, `host`, `ssd`) of earlier `Request`s' KV (`kv_format` 2 compact codec) so later matching prefixes skip prefill.
_Avoid_: KV cache (the live KV of a Session), prefix cache

**Cache Entry**:
One named or anonymous saved KV lineage in the `Prompt Cache`, holding its token head, turn history, and `Restore Point`s under GDSF multi-tier retention.
_Avoid_: slot, snapshot

**Tier**:
Where `Prompt Cache` objects reside: `device` (parked GPU `Session`s), `host` (RAM store), or `ssd` (async write-behind files with `8 MiB` staging and `min_free_pct=5%` guard).
_Avoid_: VRAM/RAM level

**Cache Block**:
An immutable `512`-token slice of replicated Global + Indexer KV (`455,680 B`), captured 1× from rank 0 and keyed by its XXH3-128 prefix `Chain` (with bit 31 reserved for visual-span keys).
_Avoid_: page, chunk, block (alone)

**Restore Point**:
A resumable position `R` holding the compact state `Cache Block`s do not store (`≤ 7,081,032 B`: 40-layer SWA rings `[R-127, R)`, odd-`R` compressor carry, tail rows, Engram look-back, and optional 128-row DSpark taps), planned at smart head/pre-answer/fork boundaries and protected from `CED` skip via `full_from_positions`.
_Avoid_: checkpoint, snapshot

**Prefill Coalescer**:
`amiom::engine::PrefillCoalescer`, which detects concurrent inflight requests sharing `≥ 512` prefix tokens, designates one leader to prefill and publish `Cache Block`s + a `Restore Point`, and attaches followers via a pinned `Hold` without redundant prefill.
_Avoid_: prefix batcher

**KvIo**:
`amiom::model::KvIo`, the device adapter of the `KvTransfer` seam: captures one `Session`'s `Cache Block`s and compact `Restore Point`s 1× from rank 0 and broadcasts them onto all ranks behind `Event` fences.
_Avoid_: KV dump, per-rank capture

**DevicePromptCache**:
`amiom::engine::DevicePromptCache`, the multi-`Session` device engine's `Prompt Cache` controller over `Store`, `KvTransfer`, `SsdTier`, `PrefillCoalescer`, and `ExactnessGuard`.
_Avoid_: PromptCache (the host/fake `kv_format` 1 driver)

### Quality & Operations

**Teacher** / **Reproducible Mode**:
`Teacher` is the original checkpoint's reference outputs (`teacher-1214`) used for KL/top-1 verification; `Reproducible Mode` (`reproducible=true`) freezes placement (`static`), sampling (greedy, seed 0), and reductions for bit-exact repeatability.

**Custom Op (`amiom_add_op`)**:
A device operation with its own `.hip` kernels registered into `libamiom` via `amiom_add_op()` (`cmake/AmiomOps.cmake`), living under `src/ops/<name>/` with a public header `include/amiom/ops/<name>.hpp` in `namespace amiom::ops`. Each custom op provides allocating and preallocated (`out`) overloads and has its own `OP-<NAME>` Issue and tests in `test/ops/`.
_Avoid_: TTNN op, embedded kernel
