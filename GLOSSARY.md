# amiom

`amiom.ds41` is the DeepSeek-V4.1-Flash C++20/HIP inference engine for AMD RDNA4 (`gfx1201`) GPUs.

## Language

### Hardware & Execution

**amiom**:
The AMD RDNA4 inference engine and its C++20/HIP runtime shim (`libamiom`, namespace `amiom::`), structured in parallel with `ttiom.ds41`.
_Avoid_: hip-ttiom, rocm-engine

**RDNA4 (`gfx1201`)**:
The target AMD GPU architecture (AMD Radeon AI PRO R9700, 32 GiB VRAM per card, 4 cards per host on `gpu3` and `gpu4`). All `.hip` kernels are compiled AOT for `gfx1201`.
_Avoid_: CDNA, MI-series, generic ROCm

**Pipeline-Parallel Multi-GPU**:
Running multiple `amiom::Device` instances inside one process (one per GPU ordinal, up to 4 GPUs per host), transferring activations between stages via `copy_peer()` without RCCL or a global device singleton.
_Avoid_: tensor-parallel (alone), multi-process MPI, RCCL mesh

**GPU Lock Slot**:
One of the four per-host lock files (`gpu0.lock`..`gpu3.lock` under `$TTIOM_LOCK_DIR`) managed by `scripts/device-run --gpus N` / `--all-gpus` in ascending order (`gpu0` → `gpu1` → `gpu2` → `gpu3` → `ram`) to isolate concurrent GPU jobs via `ROCR_VISIBLE_DEVICES` (unsetting `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` to avoid double-filtering).
_Avoid_: device lock (singular; Tenstorrent hosts have one card)

### Runtime & Synchronization

**Device**:
An `amiom::Device` handle owning one HIP device ordinal, its `compute_stream()` and `transfer_stream()`, allocation byte counter, peer-access cache, and lazily initialized `hipBLASLt` and `rocBLAS` handles. Non-copyable and non-movable; multiple `Device` instances coexist in one process.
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

### Memory & Tensors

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

### Prompt Cache (device path)

**KvIo**:
`amiom::model::KvIo`, the device adapter of the `KvTransfer` seam: captures one Session's Cache Blocks and compact Restore Points 1x from rank 0 and restores them onto every rank behind Event fences (`docs/engine.md` § Prompt Cache, Device path).
_Avoid_: KV dump, per-rank capture

**DevicePromptCache**:
`amiom::engine::DevicePromptCache`, the multi-Session device engine's Prompt Cache controller over a `Store`, a `KvTransfer`, the SSD Tier and the `PrefillCoalescer`: lookup and restore with Engram re-seed, CED `full_from` planning, capture and commit, coalesced prefix publish/attach, DSpark tap persistence.
_Avoid_: PromptCache (the host engine's `kv_format` 1 driver)

### Operations & Build

**Custom Op (`amiom_add_op`)**:
A device operation with its own `.hip` kernels registered into `libamiom` via `amiom_add_op()` (`cmake/AmiomOps.cmake`), living under `src/ops/<name>/` with a public header `include/amiom/ops/<name>.hpp` in `namespace amiom::ops`. Each custom op provides allocating and preallocated (`out`) overloads and has its own `OP-<NAME>` Issue and tests in `test/ops/`.
_Avoid_: TTNN op, embedded kernel
