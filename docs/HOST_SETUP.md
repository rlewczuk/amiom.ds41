# Host Setup Guide (`amiom.ds41`)

End-to-end provisioning guide from a fresh Linux installation to a host ready to build, test, profile, and serve DeepSeek-V4.1-Flash (`build/amiom` and `build/amiom-server`) on AMD RDNA4 (`gfx1201`) GPUs.

Reference hardware numbers throughout this guide are grounded in the project's `gpu3`/`gpu4` hosts:
- **CPU:** AMD Ryzen Threadripper PRO 3945WX (12 physical cores / 24 threads, Zen 2, AVX2)
- **RAM:** 247.29 GiB (`259,300,388 KiB` `MemTotal`), no swap (`SwapTotal = 0`), Linux 7.0 CMA (`CmaFree ≈ 25.9 GiB`)
- **GPUs:** 4× AMD Radeon AI PRO R9700 (`gfx1201`, RDNA4, 32 GiB VRAM each = 128 GiB total, `125 GiB` usable)
- **Storage:** `/v/data1` (7.3 TB NVMe), `/dev/shm` (124 GiB tmpfs)
- **OS / Kernel:** Ubuntu 26.04.1 LTS, Linux `7.0.0-48-generic`

Where a host differs in RAM, VRAM, GPU count, or swap, use the sizing formulas in § 4 and § 5.

---

## 1. Hardware & BIOS / UEFI Settings

Configure these firmware settings before installing the OS or running multi-GPU workloads:

1. **Above 4G Decoding: Enabled** — required to map 64-bit PCIe BARs for multi-GPU systems above the 4 GiB MMIO hole.
2. **Resizable BAR (ReBAR) / Smart Access Memory: Enabled** — exposes the full 32 GiB VRAM aperture (`BAR 0: current size: 32GB`) on every R9700. Without ReBAR, BAR0 falls back to 256 MiB, severing direct large-BAR P2P/DMA transfers and degrading `hipHostRegister` + expert promotion throughput.
3. **PCIe Link Width & Speed:** Seat all GPUs in CPU-attached `x16` slots (Gen4 x16 on sWRX8/Zen 2, Gen5 x16 on Gen5-capable platforms; each R9700 is capable of `32 GT/s × 16`). Verify none trained down to `x8` or Gen3.
4. **IOMMU & PCIe ACS (Access Control Services):**
   - Keep IOMMU enabled (`iommu=pt` if you see IOMMU translation overhead on non-passthrough kernels).
   - Disable PCIe ACS on GPU root ports/switches where BIOS permits (`ACSCtl: SrcValid- ReqRedir- CmpltRedir- UpstreamFwd-` on the GPU endpoints) so RCCL / HIP peer-to-peer DMA bypasses the root complex.
5. **Memory & NUMA:** Populate all memory channels symmetrically (8-channel DDR4 on sWRX8). Keep NPS (NUMA Nodes Per Socket) at `NPS1` unless pinning processes per NUMA node.

Verify PCIe link and ReBAR after boot:
```sh
for d in $(lspci -D -d 1002: | awk '/VGA|Display/{print $1}'); do
  echo "=== $d ==="
  sudo lspci -vv -s "$d" | grep -E 'LnkCap:|LnkSta:|Physical Resizable BAR|BAR 0:|Region 0:|ACSCtl'
done
```
Expected per R9700: `Width x16`, `BAR 0: current size: 32GB` (`Region 0: ... [size=32G]`), and `ACSCtl` bits disabled (`-`).

---

## 2. AMD GPU Driver & Full ROCm SDK

`amiom.ds41` targets **`gfx1201`** (RDNA4) with AOT HIP compilation and requires the **full ROCm SDK** (not runtime-only):

- **Kernel driver:** `amdgpu-dkms` + `amdgpu-dkms-firmware` matching your kernel (on `gpu3`/`gpu4`: `amdgpu-dkms` for Linux 7.0).
- **ROCm SDK variant:** Full ROCm 10.2 / HIP 7.17 developer SDK for `gfx1201` (`amdclang++`, `hipcc`, `hipBLASLt`, `rocBLAS`, `RCCL`, `rocgdb`, `rocprofv3`, `amd-smi`/`rocm-smi`), corresponding to the `amdrocm-core-sdk10.2-gfx1201`, `amdrocm-blas-dev10.2`, `amdrocm-ccl-dev10.2`, `amdrocm-debugger10.2`, `amdrocm-developer-tools10.2`, and `amdrocm-amdsmi10.2` packages under `/opt/rocm`.

Follow AMD's official installation guide for your Linux distribution rather than copying repository URLs here:
- <https://rocm.docs.amd.com/projects/install-on-linux/en/latest/>

Reboot after installing `amdgpu-dkms` and the ROCm SDK so the kernel module loads cleanly.

---

## 3. User Groups & Device Permissions

Add the build/runtime user (`rlew` on `gpu3`/`gpu4`) to the `video` and `render` groups so `/dev/kfd` and `/dev/dri/renderD*` are accessible without root:

```sh
sudo usermod -aG video,render "$USER"
```

Log out and back in (or start a fresh SSH session) so group membership takes effect.

---

## 4. Kernel, THP, CMA, and `sysctl` Settings

### Transparent Huge Pages (THP)

`amiom`'s `ThpPinnedPool` maps `HostCache` with `MADV_HUGEPAGE` + `MADV_COLLAPSE` before `hipHostRegister`, cutting host page-table overhead from `~380 MiB` (4 KiB pages) to `< 1 MiB` (2 MiB pages). Keep THP in `madvise` mode (not `never` and not `always`):

```sh
cat /sys/kernel/mm/transparent_hugepage/enabled   # expected: always [madvise] never
cat /sys/kernel/mm/transparent_hugepage/defrag    # expected: always defer defer+madvise [madvise] never
```

If your distro sets `never`, set `transparent_hugepage=madvise` in `GRUB_CMDLINE_LINUX_DEFAULT` (`/etc/default/grub`), run `sudo update-grub`, and reboot.

### Linux 7.0 CMA Awareness (`CmaFree`)

Linux 7.0 reports a large `CmaFree` pool (`~25.9 GiB` on `gpu3`/`gpu4`, even with `CmaTotal: 0 kB`). The kernel includes `CmaFree` in `MemAvailable`, **but `GFP_KERNEL` allocations (KFD/SVM DMA tables, page tables, slab) cannot use CMA pages**. If userspace pins nearly all of `MemAvailable`, non-CMA free RAM (`MemFree - CmaFree`) drops below the kernel `min` watermark and triggers a KFD OOM deadlock panic.

`amiom` defends against this in `resolve_cap("auto")` by reserving `max(32 GiB, CmaFree + 8 GiB)` from `MemAvailable` and accounting for `kfd_svm_dma_tables = cards × host_bytes / 256` (`~2.9 GiB` on 4 GPUs). Keep `RLIMIT_MEMLOCK` sized with the same margin (§ 5) so no manual `--set memory.cap_mib=...` or competing process can exhaust non-CMA RAM.

### `sysctl` Variables

Create `/etc/sysctl.d/90-amiom.conf`:

```ini
# Allow large VMA counts for HIP/KFD mappings, tests, and multi-session buffers.
vm.max_map_count = 1048576

# Keep default overcommit (0) and low swappiness when swap is present.
vm.overcommit_memory = 0
vm.swappiness = 10

# Allow non-root `perf` profiling (optional; 1 allows user-space + kernel sampling for CAP_PERFMON/admin).
kernel.perf_event_paranoid = 1
```

Apply without rebooting:
```sh
sudo sysctl --system
```

---

## 5. `RLIMIT_MEMLOCK` Sizing (`/etc/security/limits.d/90-memlock.conf`)

`HostCache` pins its THP region via `hipHostRegister` (subject to `RLIMIT_MEMLOCK`). Setting `memlock` too close to `MemTotal` (or `unlimited`) risks starving the kernel when `SwapTotal = 0` or `CmaFree` is large.

### Sizing Formula

Given idle host values from `/proc/meminfo` (`MemTotal`, `CmaFree`, `SwapTotal`):

$$\text{OS\_Reserve} = \max\bigl(32\text{ GiB},\; \text{CmaFree} + 8\text{ GiB}\bigr)$$
$$\text{memlock\_limit} = \bigl\lfloor (\text{MemTotal} - \text{OS\_Reserve}) / 4\text{ GiB} \bigr\rfloor \times 4\text{ GiB}$$

- **Reference host (`gpu3`/`gpu4`):** `MemTotal = 247.29 GiB`, `CmaFree = 25.89 GiB`, `SwapTotal = 0` → `OS_Reserve = 33.89 GiB` → `247.29 - 33.89 = 213.4 GiB` → **`208 GiB` (`218103808` KiB)** leaves `~39 GiB` total (`≥ 16 GiB` non-CMA) free for OS, KFD DMA tables, and transient allocations.
- **Diverging RAM / GPU / Swap hosts:**
  - **Exclusive 4× R9700 (`125 GiB` usable VRAM) minimums:**
    - `1214` MXFP4 (`268.95 GiB` routed experts) + DSpark (`84.94 GiB` VRAM expert cache): needs `~186.5 GiB` `HostCache` + `~21 GiB` other ledger rows = **`~207.5 GiB` cap** → requires **≥ 247 GiB RAM** (`memlock = 208 GiB`). With DSpark off (`92.33 GiB` VRAM expert cache), `~200 GiB` cap suffices.
    - `UD-IQ3_XXS` (`208.95 GiB` routed experts) + DSpark: needs `~126.5 GiB` `HostCache` + `~20 GiB` other rows = **`~146.5 GiB` cap** → runs comfortably on **192 GiB RAM** (`memlock = 156 GiB`).
  - **More VRAM or more GPUs (e.g., 8× 32 GiB = `250 GiB` usable VRAM):** `HostCache` ceiling shrinks to `max(0, routed_expert_bytes - vram_expert_cache) + reserve_floor + 2 GiB`, while `kfd_svm_dma_tables` scales as `cards × host_bytes / 256`.
  - **Hosts with swap (`SwapTotal > 0`):** `hipHostRegister` / `mlock` pages are non-swappable, so still size `memlock_limit` from physical `MemTotal` (never `MemTotal + SwapTotal`).

Install `/etc/security/limits.d/90-memlock.conf` (substitute your username and KiB value; `208 GiB = 218103808 KiB`):

```sh
sudo tee /etc/security/limits.d/90-memlock.conf <<'EOF'
  rlew  soft  memlock  218103808
  rlew  hard  memlock  218103808
EOF
```

Verify in a **fresh** login shell:
```sh
ssh localhost 'bash -lc "ulimit -l"'   # expected: 218103808
```

---

## 6. Build, Runtime, Test, and Debug/Profiling Packages

Install the required Debian/Ubuntu packages:

```sh
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake ninja-build mold ccache \
  clang-format-20 clang-tidy-20 cppcheck \
  doctest-dev nlohmann-json3-dev \
  rsync util-linux coreutils jq python3 \
  gdb valgrind linux-tools-common "linux-tools-$(uname -r)"
```

Package roles:
- **Build & link:** `cmake` (≥ 3.28), `ninja-build`, `mold` (fast linker), `ccache` (30 GiB cache).
- **Style & static analysis:** `clang-format-20`, `clang-tidy-20`, `cppcheck` (`scripts/check-style`, `scripts/fullcheck static`).
- **C++ test/JSON headers:** `doctest-dev`, `nlohmann-json3-dev`.
- **Harness & locking:** `util-linux` (`flock`), `coreutils` (`timeout`), `rsync` (`cswremote` mirroring).
- **Debugging & profiling:** `gdb`, `valgrind`, `perf` (`linux-tools-*`), plus ROCm's `rocgdb`, `rocprofv3`, and `amd-smi` / `rocm-smi` (from § 2).

---

## 7. Storage, Lock/Temp Directories, and Remote Environment

Create persistent NVMe directories for GPU locks, temporary build/run files, and `ccache`, plus the tmpfs test scratch directory:

```sh
sudo mkdir -p /v/data1/locks /v/data1/tmp /v/data1/ccache /v/data1/amiom/models
sudo chown -R "$USER:$USER" /v/data1/locks /v/data1/tmp /v/data1/ccache /v/data1/amiom
mkdir -p /dev/shm/ttiom-tests
```

If using `cswremote` (remote development workflow), create `~/.cswtmp/remote-run/env.sh`:

```sh
mkdir -p ~/.cswtmp/remote-run
cat > ~/.cswtmp/remote-run/env.sh <<'EOF'
export ROCM_PATH=/opt/rocm
export HIP_PATH=/opt/rocm
case ":${PATH}:" in *:/opt/rocm/bin:*) ;; *) export PATH="/opt/rocm/bin:$PATH" ;; esac
case ":${CMAKE_PREFIX_PATH:-}:" in *:/opt/rocm:*) ;; *) export CMAKE_PREFIX_PATH="/opt/rocm${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}" ;; esac

export TTIOM_LOCK_DIR=/v/data1/locks
export TTIOM_TMP_DIR=/v/data1/tmp
export TTIOM_TEST_TMP_DIR=/dev/shm/ttiom-tests

export CCACHE_DIR=/v/data1/ccache
export CCACHE_MAXSIZE=30G
export TTIOM_CCACHE_SIZE=30G
EOF
```

> **Note:** Keep `TTIOM_LOCK_DIR` separate from `~/.cswtmp/remote-run/locks` so `cswremote --lock` never deadlocks `scripts/device-run`.

---

## 8. Post-Setup Verification

Run these checks in a fresh login shell to confirm the host is ready:

```sh
# 1. Groups, ulimit -l, THP, and CMA headroom
id | grep -E '\bvideo\b' && id | grep -E '\brender\b'
ulimit -l                                         # 218103808 on 247 GiB host
cat /sys/kernel/mm/transparent_hugepage/enabled   # [madvise]
grep -E 'MemTotal|MemAvailable|SwapTotal|CmaFree' /proc/meminfo

# 2. ROCm GPUs and compilers
amd-smi list || rocm-smi --showproductname
hipcc --version
rocprofv3 --version

# 3. Build and run Quickcheck inside an amiom.ds41 checkout
scripts/quickcheck
```

`scripts/quickcheck` should complete in under 600 s with zero style violations and all `host` and `device` tests passing.
