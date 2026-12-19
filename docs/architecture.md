# Architecture

`amiom.ds41` is a C++20/HIP inference engine for DeepSeek-V4.1-Flash on AMD RDNA4 (`gfx1201`) GPUs. This document covers the repository layout, AOT HIP build, `amiom::` runtime shim, multi-GPU model, `DataType`/GGML storage, zero-copy views and `Graph` replay invariants, and the `amiom_add_op` custom-op pattern.

## Repository layout

```text
include/amiom/          Public C++20 headers (namespace amiom::)
  ops/                  Public custom-op headers (namespace amiom::ops)
src/
  amiom.cpp             Build info and library entry point
  shim/                 HIP runtime shim implementation (Device, Stream, Event, Graph,
                        DeviceBuffer, Tensor, DataType, Shape, Error, ScopedDevice)
  ops/<name>/           Custom ops: <name>.cpp, <name>_detail.hpp, kernels/<name>.hip, CMakeLists.txt
cmake/
  AmiomOptions.cmake    Path and test cache options (AMIOM_MODEL, AMIOM_DATA_DIR, AMIOM_LOCK_DIR, ...)
  AmiomOps.cmake        amiom_add_op() for AOT HIP kernels + host sources
  AmiomTest.cmake       amiom_add_test() and amiom_checkout_name()
  amiom-test-guard.sh   CTest wrapper for NEEDS, GPU/RAM locks, AMIOM_TEST_WRAPPER, write accounting
  AmiomBuildInfo.cmake  Generates build/generated/build_info.cpp (version, git commit, ROCm version)
scripts/
  device-run            4-GPU lock pool + RAM lock, timeout, process-group kill
  quickcheck            Style + build + host + single-GPU device tests (< 600 s)
  fullcheck             Manual slow checks (static, asan, tsan, memcheck, full)
  profile-summary       rocprofv3 --kernel-trace live/offline kernel timing summarizer
  check-style           clang-format-20 on *.{cpp,cc,hpp,h,hip}
  clean-tmp             Safe per-checkout temp cleanup
  test-writes           Disk-write TSV budget reporter
  lib/machine.sh        Checkout detection, machine env, TMPDIR, configure_build, load1, io_full60
  sanitizers/           lsan.supp, tsan.supp, valgrind.supp
test/
  shim/                 Host, single-GPU, and multi-GPU shim tests
  ops/                  Custom-op host + device + graph-replay tests
  perf/                 opbench microbenchmark and CLI host tests
  scripts/              Shell tests for scripts (e.g. host_profile_summary)
  support/              amiom_test_main, temp_dir.hpp, test_times.hpp, time_bound.hpp
CMakePresets.json       Configure/build presets (default, debug, asan, tsan);
                        test presets (host, device, model, long)
```

## Build & AOT HIP compilation

- **Standards and toolchain:** C++20, HIP 20, C11, Ninja generator, `CMAKE_EXPORT_COMPILE_COMMANDS=ON`. All `.hip` kernels are compiled AOT for `CMAKE_HIP_ARCHITECTURES=gfx1201` (embedded fatbins; no runtime JIT compilation).
- **Library target:** `libamiom` (static library, output `libamiom.a`) links `hip::host`, `roc::hipblaslt`, `roc::rocblas`, and `nlohmann_json::nlohmann_json`.
- **Linker & caching:** `CMakeLists.txt` keeps C++ as the preferred linker language (`CMAKE_HIP_LINKER_PREFERENCE=10`, `CMAKE_HIP_LINKER_PREFERENCE_PROPAGATES=0`) so `scripts/lib/machine.sh`'s `configure_build()` can link with `mold` and host-only ASan/TSan presets link cleanly with GCC while AOT HIP objects embed fatbins. `configure_build()` configures `ccache` (`base_dir=$main`, `hash_dir=false`, optional `max_size=$TTIOM_CCACHE_SIZE`) in `CMAKE_CXX_COMPILER_LAUNCHER` so cache settings persist across plain `cmake --build`.
- **Presets (`CMakePresets.json`):**
  - `default` (`build/`): `RelWithDebInfo`, `gfx1201`, `BUILD_TESTING=ON`.
  - `debug` (`build-debug/`): `Debug`, `-O0 -g -ggdb` (host) and `-g -O0` (HIP `gfx1201`), ready for `rocgdb`.
  - `asan` (`build-asan/`): `RelWithDebInfo` with host `-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all`.
  - `tsan` (`build-tsan/`): `RelWithDebInfo` with host `-fsanitize=thread -fno-omit-frame-pointer` and `AMIOM_TEST_TIMEOUT_FACTOR=3`.
  - Test presets: `host`, `device`, `model`, `long`.

## `amiom::` shim & TTNN conceptual map

`amiom::` provides the minimal HIP runtime abstraction needed to mirror `ttiom.ds41`'s engine structure without Tenstorrent-specific hardware concepts:

| `ttiom.ds41` (TTNN / TT-Metal) | `amiom.ds41` (`amiom::`) | Notes |
|---|---|---|
| `MeshDevice` | `Device` | One per GPU ordinal; multiple instances coexist in one process |
| `CQ0` (compute), `CQ1` (transfer) | `Device::compute_stream()`, `Device::transfer_stream()` | Non-blocking `Stream` wrappers (`hipStreamNonBlocking`) |
| `MeshEvent` | `Event` | `record()`, `wait()`, `synchronize()`, `Event::elapsed_ms()` |
| Metal Trace | `Graph` | `begin_capture()`, `end_capture()`, `replay()`, `release()` |
| `Tensor` + `Buffer` + views | `Tensor` + `DeviceBuffer` + `Tensor::view()` | `std::shared_ptr<DeviceBuffer>` ownership, zero-copy views |
| `MemoryConfig` / tilized layout | `StorageLayout` (`RowMajor`, `OpaquePacked`) | Flat VRAM; no tile-grid or memory-tier config |
| `DataType` + Coded Form | `DataType` (12 native + 22 GGML block types) | Raw GGML blocks stored directly in VRAM |

**Explicit omissions:**
- No `TILE_LAYOUT` or 32×32 tile padding: RDNA4 operates directly on row-major tensors or kernel-specific `OpaquePacked` buffers.
- No `L1`/`DRAM` memory tiers or `CoreRangeSet`: HIP exposes flat HBM/GDDR VRAM per GPU.
- No RCCL or collective communication: multi-GPU execution is pipeline-parallel via point-to-point `copy_peer()`.

## Multi-GPU pipeline-parallel model

- **No global singleton:** Multiple `amiom::Device` objects (e.g., `Device(0)`, `Device(1)`, up to 4 per host) live concurrently in a single process. `Device::device_count()` queries the visible HIP devices.
- **Per-object device affinity:** Every `Stream`, `Event`, `Graph`, `DeviceBuffer`, and `Tensor` stores its owning `Device*`. Every HIP API call inside the shim and ops scopes the active HIP device via `amiom::detail::ScopedDevice` (`src/shim/scoped_device.hpp`), restoring the previous ordinal on exit so interleaved calls across devices never corrupt thread-local HIP device state.
- **Peer transfers (`copy_peer`):** `Device::enable_peer_access(peer)` queries `hipDeviceCanAccessPeer`, enables peer access once, and caches the result per peer ordinal. `copy_peer(src, dst, stream)` validates matching byte sizes and stream affinity, then dispatches:
  1. Same device: `hipMemcpyAsync(..., hipMemcpyDeviceToDevice, ...)`.
  2. Different devices with peer access enabled in either direction: `hipMemcpyPeerAsync`.
  3. P2P unavailable: host-staged fallback (`copy_to_host` → staging buffer → `copy_to_device`), synchronized on the transfer streams.

## `DataType` & GGML block storage

`include/amiom/dtype.hpp` defines 34 `DataType` values:
- **12 RDNA4 native scalar types:** `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `BOOL` (`block_elements = 1`, `is_quantized = false`).
- **22 GGML/GGUF block-quantized formats:** `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `MXFP4` (`is_quantized = true`, carrying each format's exact `block_elements`, `block_bytes`, and `alignment`).

`dtype_info(dt)` returns the `DTypeInfo` table entry (`name`, `block_elements`, `block_bytes`, `alignment`, `is_quantized`, `is_floating`), and `byte_size(dt, shape)` validates that the innermost dimension is divisible by `block_elements` and computes exact storage bytes with overflow checks. Quantized weights are uploaded as raw GGML blocks so fused dequant+matmul kernels read them directly without host-side expansion.

## Zero-copy views & zero-alloc `Graph` replay

- **Zero-copy `Tensor::view()`:** `Tensor` holds a `std::shared_ptr<DeviceBuffer>` and a `byte_offset`. Calling `tensor.view(rel_offset, shape, dtype, layout)` computes the absolute byte offset, checks overflow, alignment (`abs_offset % dtype_info(dtype).alignment == 0`), and bounds against `buffer->size_bytes()`, and returns a new `Tensor` sharing the same `DeviceBuffer` with zero device allocation or copies.
- **Zero-alloc `Graph` replay invariant:**
  - `Graph::begin_capture(stream)` starts `hipStreamCaptureModeThreadLocal` capture on `stream`; `Graph::end_capture(stream)` finishes capture and instantiates `hipGraphExec_t`; `Graph::replay(stream)` launches the instantiated graph; `Graph::release()` tears down any active capture, executable, and graph.
  - All input, scratch, and output `Tensor` buffers **must be preallocated before `begin_capture()`**. Ops invoked inside a captured region must use their preallocated `out` overload and perform no `hipMalloc`/`hipFree` or host synchronization during capture.
  - Because pointers are baked into the captured graph, callers mutate input tensor contents in place between replays and read outputs from the same preallocated buffers.

## Custom op pattern (`amiom_add_op`)

Every custom device op lives in its own directory and follows the pattern established by `add` and `matmul`:

1. **Public header (`include/amiom/ops/<name>.hpp`):**
   - Declares functions in `namespace amiom::ops`.
   - Provides two overloads:
     - Allocating: `[[nodiscard]] Tensor <name>(..., Stream* stream = nullptr);`
     - Preallocated (Graph-capture safe): `void <name>(..., Tensor& out, Stream* stream = nullptr);`
   - When `stream == nullptr`, defaults to the input device's `compute_stream()`.
2. **Implementation (`src/ops/<name>/`):**
   - `<name>_detail.hpp`: Pure host-testable metadata structs, input validation, and launch-config math (no HIP device calls), plus the `launch_<name>_kernel(...)` declaration.
   - `<name>.cpp`: Validates inputs (layout, dtype, shape, device affinity, aliasing if forbidden as in `matmul`), sets `amiom::detail::ScopedDevice`, and calls `launch_<name>_kernel(...)` (or uses `device.hipblaslt_handle()` / `device.rocblas_handle()`, which are lazily created per `Device` via `std::call_once`).
   - `kernels/<name>.hip`: `__global__` device kernels and the `launch_<name>_kernel(...)` wrapper checking `AMIOM_HIP_CHECK(hipGetLastError())`.
   - `CMakeLists.txt`: Registers host sources and AOT HIP kernels into `libamiom`:
     ```cmake
     amiom_add_op(<name>
         SOURCES <name>.cpp <name>_detail.hpp
         KERNELS kernels/<name>.hip
     )
     ```
     and is added to `src/ops/CMakeLists.txt`. `amiom_add_op()` sets `LANGUAGE HIP` on `KERNELS`, requires `CMAKE_HIP_ARCHITECTURES`, and applies `-Wall -Wextra`.
3. **Tests (`test/ops/test_<name>.cpp`, `test/ops/CMakeLists.txt`):**
   - Executable `test_op_<name>` registered as two CTest entries:
     - `host_op_<name>` (`--test-suite=host`, `LABEL host`): tests validation, error messages, and launch-config math without opening a GPU.
     - `device_op_<name>` (`--test-suite=device`, `LABEL device GPUS 1`): tests numerical correctness across supported dtypes (e.g., `F32`, `BF16`, `F16`), non-zero-offset `Tensor::view()` inputs/outputs, and zero-alloc `Graph` capture + repeated replay (checking `Device::allocated_bytes()` does not increase during capture/replay).
