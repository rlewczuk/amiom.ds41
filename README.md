# amiom (`amiom.ds41`)

`amiom` is a C++20/HIP inference engine for **DeepSeek-V4.1-Flash** (`DeepSeek-V4.1-Flash-1214`) on **AMD RDNA4 (`gfx1201`) GPUs** (targeted at 4× AMD Radeon AI PRO R9700 32 GiB cards).

DeepSeek-V4.1-Flash's 15,360 Routed Experts (`268.95 GiB` in lossless MXFP4) do not fit in 128 GiB of VRAM alone. `amiom` runs 4-way tensor parallelism (`TP4`) across all four GPUs and partitions Routed Experts across an exclusive two-tier memory hierarchy:

- **GPU `Expert Cache`** (`EP4` across all 4 GPUs) holds Hot Experts plus 79 permanently pinned heavy-tail experts.
- **THP-pinned `Host Cache`** in system RAM holds Cold Experts in lossless MXFP4, dispatched concurrently across AVX2 CPU workers and PCIe H2D by an online minimax hybrid scheduler—achieving zero steady-state SSD expert reads on 247 GiB+ hosts.
- **Compact KV cache** (`890 B/tok`, up to 1M context), **embedded DSpark speculative drafter** (`mtp.0..2`), and a **1× TP-deduplicated Prompt Cache** (`device`, `host`, and optional `ssd` tiers).

The project builds two executables:

- `build/amiom` — the GPU inference engine: requests as JSON lines on stdin, tokens and results on stdout, diagnostics on stderr (`docs/ENGINE-JSONL.md`).
- `build/amiom-server` — a pure-host HTTP/1.1 and HTTPS (TLS 1.2+) server that supervises `build/amiom` and exposes OpenAI-compatible APIs (`docs/SERVER.md`).

Canonical terminology is defined in [`GLOSSARY.md`](GLOSSARY.md).

---

## System Requirements

### Software

- **OS:** Linux (developed and tested on Ubuntu 24.04 / 26.04 LTS).
- **AMD GPU driver & full ROCm developer SDK** for `gfx1201` (ROCm 10.2 / HIP 7.17: `amdgpu-dkms`, `amdgpu-dkms-firmware`, `amdclang++`, `hipcc`, `hipBLASLt`, `rocBLAS`, `RCCL`, `amd-smi`/`rocm-smi`). Runtime-only installs are not sufficient. Follow AMD's official installation guide for your distribution:
  - <https://rocm.docs.amd.com/projects/install-on-linux/en/latest/>
  - Reboot after installing the kernel driver and ROCm SDK.
- **Build & runtime dependencies:** CMake ≥ 3.22 (3.28+ recommended), Ninja, a C++20 compiler, `nlohmann-json` (≥ 3.11), OpenSSL (≥ 3.0), `zlib`, `doctest` (for tests), and optionally `mold` and `ccache`.

  On Ubuntu / Debian:
  ```sh
  sudo apt-get update
  sudo apt-get install -y \
    build-essential cmake ninja-build mold ccache \
    nlohmann-json3-dev libssl-dev zlib1g-dev doctest-dev \
    util-linux coreutils
  ```
- **Model download & conversion (offline, CPU-only):** [uv](https://docs.astral.sh/uv/) and the Hugging Face CLI (`hf`). The C++/HIP engine and server have zero Python dependencies.

### Hardware & System Settings

Reference target hardware:
- **GPUs:** 4× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB VRAM each = 128 GiB total), seated in CPU-attached PCIe `x16` slots.
- **RAM:** **≥ 256 GiB (247 GiB usable)** for full lossless `1214` MXFP4 + embedded DSpark with zero steady-state SSD expert reads.
- **CPU:** Multi-core x86-64 CPU with AVX2 (e.g., AMD Threadripper PRO), with memory channels populated symmetrically.
- **Storage:** Fast NVMe SSD for the converted GGUF model, Engram tables, and optional SSD Prompt Cache (plan ~1 TB+ during download and conversion; the raw safetensors checkpoint can be removed afterward).

Before running multi-GPU inference, configure the following BIOS and OS settings (see [`docs/HOST_SETUP.md`](docs/HOST_SETUP.md) for the complete provisioning guide):

1. **BIOS / UEFI:**
   - **Above 4G Decoding:** Enabled.
   - **Resizable BAR (ReBAR) / Smart Access Memory:** Enabled. This exposes the full 32 GiB VRAM BAR0 aperture on every GPU for direct P2P all-reduce and fast DMA/H2D transfers. Without ReBAR, BAR0 falls back to 256 MiB and `amiom` degrades to slower host-staged transfers with a startup warning.
   - **PCIe ACS (Access Control Services):** Disabled on GPU root ports/switches where BIOS permits, allowing direct GPU-to-GPU DMA.

   Verify PCIe link width and ReBAR after boot:
   ```sh
   for d in $(lspci -D -d 1002: | awk '/VGA|Display/{print $1}'); do
     echo "=== $d ==="
     sudo lspci -vv -s "$d" | grep -E 'LnkCap:|LnkSta:|BAR 0:|Region 0:|ACSCtl'
   done
   ```
   Expected per R9700: `Width x16` and `BAR 0: current size: 32GB` (`[size=32G]`).

2. **GPU device permissions:** Add your user to the `video` and `render` groups and start a fresh login session:
   ```sh
   sudo usermod -aG video,render "$USER"
   ```

3. **Transparent Huge Pages (THP):** Keep THP in `madvise` mode so `HostCache` can pre-collapse 2 MiB pages before `hipHostRegister`:
   ```sh
   cat /sys/kernel/mm/transparent_hugepage/enabled   # expected: always [madvise] never
   ```
   If it reports `[never]`, add `transparent_hugepage=madvise` to `GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub`, run `sudo update-grub`, and reboot.

4. **`sysctl` virtual memory limit:** Increase `vm.max_map_count` for HIP/KFD mappings:
   ```sh
   sudo tee /etc/sysctl.d/90-amiom.conf <<'EOF'
   vm.max_map_count = 1048576
   vm.overcommit_memory = 0
   vm.swappiness = 10
   EOF
   sudo sysctl --system
   ```

5. **Locked-memory limit (`RLIMIT_MEMLOCK`):** `HostCache` pins its host memory pool via `hipHostRegister`, which is bounded by `ulimit -l`. The default distro limit of a few MiB will cause startup to fail.

   Do **not** set `memlock` to `unlimited` on swapless hosts or kernels with a large `CmaFree` pool (such as Linux 7.0), as starving non-CMA kernel memory can trigger KFD OOM deadlocks. Size it from `/proc/meminfo`:
   ```text
   OS_Reserve    = max(32 GiB, CmaFree + 8 GiB)
   memlock_limit = floor((MemTotal - OS_Reserve) / 4 GiB) * 4 GiB
   ```
   - On a 247 GiB host (`CmaFree ≈ 26 GiB`): **`208 GiB` (`218103808` KiB)**.

   Configure `/etc/security/limits.d/90-memlock.conf` (replace `<user>` and the KiB value for your host):
   ```sh
   sudo tee /etc/security/limits.d/90-memlock.conf <<'EOF'
   <user>  soft  memlock  218103808
   <user>  hard  memlock  218103808
   EOF
   ```
   Log out and back in, then verify with `ulimit -l`.

---

## Building

Ensure ROCm is in your environment (by default CMake searches `$ROCM_PATH` and `/opt/rocm` and targets `gfx1201`):

```sh
cmake --preset default
cmake --build --preset default --target amiom amiom-server
```

This produces `build/amiom` and `build/amiom-server` using the `RelWithDebInfo` Ninja preset.

To run the host-only unit tests (no GPU required):
```sh
cmake --build --preset default
ctest --preset host
```

---

## Downloading and Converting the Model

`amiom` loads portable GGUF v3 shards converted from the DeepSeek-V4.1-Flash safetensors checkpoint using the bundled offline, CPU-only converter in `python/convert/`.

1. **Download the checkpoint** from Hugging Face:
   ```sh
   hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir <checkpoint-dir>
   ```

2. **Convert to portable GGUF v3** with `amiom-convert`:
   ```sh
   # Keep the Python virtualenv outside the repository checkout
   export UV_PROJECT_ENVIRONMENT=/tmp/amiom-convert-venv

   uv run --project python/convert amiom-convert build \
     --checkpoint-dir <checkpoint-dir> \
     --output <model-dir>/deepseek-v4.1-flash-1214.gguf \
     --jobs 8
   ```
   - By default, `--engram-mode embed` and `--include-mtp` are enabled, producing a self-contained sharded GGUF set with lossless `BF16` dense weights, `MXFP4` Routed Experts, embedded `mtp.0..2` DSpark drafter weights, and Engram tables.
   - To emit the Engram tables into a separate standalone file, run once with `--engram-mode standalone` and build the main GGUF with `--engram-mode none`, then pass `--engram-file` at runtime.
   - Builds are **resumable**: re-running the same command continues after an interruption; pass `--restart` to wipe partial outputs and start fresh.

3. **Verify the converted shards** (recommended):
   ```sh
   uv run --project python/convert amiom-convert verify \
     <model-dir>/deepseek-v4.1-flash-1214-00001-of-*.gguf
   ```

4. **Optional: Calibrate the SSD reader** (recommended if Cold Experts spill to SSD or when using `reader.replica_dirs`; run on an idle machine, ~80 s per drive):
   ```sh
   build/amiom --calibrate-reader --model <model-dir>/deepseek-v4.1-flash-1214-00001-of-*.gguf
   ```

---

## Running the Engine

Both `build/amiom` and `build/amiom-server` accept `--config FILE` (a JSON object where dotted prefixes are nested objects) and repeatable `--set KEY=VALUE` flags (which override the config file). Use `--print-config` on either binary to inspect the fully resolved configuration without opening GPUs or sockets.

### Running the HTTP/HTTPS Server (`build/amiom-server`)

Export the path to any shard of your converted model (and standalone Engram file, if used):

```sh
export AMIOM_MODEL=<model-dir>/deepseek-v4.1-flash-1214-00001-of-*.gguf
# Optional, only if Engram tables were built standalone:
# export AMIOM_ENGRAM_FILE=<model-dir>/deepseek-v4.1-flash-1214-engram-fp8.gguf
```

Start the server on a dedicated host using the reference config in `configs/amiom-server.prod.json` (adjust `engine.set` or override keys via `--set`):

```sh
build/amiom-server \
  --config configs/amiom-server.prod.json \
  --set 'engine.set=["device.ids=[0,1,2,3]","drafter=embedded","prefill.keep_tokens=2560","sessions=4","context_length=262144","prompt_cache.host.mib=4096"]'
```

- **Shared multi-user / multi-job hosts:** Use `configs/amiom-server.device-run.json`, which launches `build/amiom` under `scripts/device-run --all-gpus --ram` to coordinate the host's GPU lock pool (`gpu0`..`gpu3`) and timeouts.
- **HTTPS with API keys:** Start from `configs/amiom-server.https.json`, setting `listen.https`, `tls.cert`, `tls.key`, and `auth.keys_file` (one bearer key per line).
- **Testing without GPUs or model files:** Pass `--set 'engine.command=["build/amiom","--fake-backend"]'` to exercise clients against the server without hardware.

Verify readiness and send a test request:

```sh
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Hello"}]}'
```

### Running the Engine Directly (`build/amiom`)

`build/amiom` reads Protocol 6 JSONL requests from stdin and writes token/result JSON lines to stdout:

```sh
build/amiom \
  --model "$AMIOM_MODEL" \
  --set 'device.ids=[0,1,2,3]' \
  --set drafter=embedded \
  --set context_length=131072 \
  < requests.jsonl
```

### Key Configuration Options

Engine keys (passed via `build/amiom --set K=V`, `--config`, or `amiom-server`'s `engine.set`):

| Key | Default | Description |
|:--|:--|:--|
| `model` | `$AMIOM_MODEL` | Path to a `.gguf` file or any shard of a `split.*` shard set (`--model`). |
| `engram_file` | `$AMIOM_ENGRAM_FILE` | Optional standalone Engram GGUF file (`--engram-file`). |
| `device.ids` | `[0, 1, 2, 3]` | AMD GPU ordinals to open (`[0,1,2,3]` for 4× R9700 `TP4`). |
| `drafter` | `"embedded"` | DSpark speculative drafter: `"embedded"`, `"off"`, or standalone GGUF path (`--drafter`). Auto-disables if VRAM is tight on high-context layouts. |
| `sessions` | `1` | Concurrent active requests (`1..16`). |
| `context_length` | `131072` | Tokens per session (up to `1048576`). |
| `memory.cap_mib` | `"auto"` | Host RAM cap in MiB (`"auto"` reserves headroom for OS and `CmaFree`). |
| `prompt_cache.host.mib` | `"auto"` | RAM budget for the Prompt Cache host tier (`0` disables Prompt Cache). |
| `prompt_cache.ssd.dirs` | `[]` | Optional SSD directories and size limits for the Prompt Cache SSD tier. |
| `prefill.keep_tokens` | `2560` | Exact CED prefill tail (`--prefill-keep-tokens`); `140` enables opt-in aggressive pruning. |
| `reproducible` | `false` | Deterministic greedy mode (freezes caches and forces seed 0). |

Full key references: [`docs/engine.md`](docs/engine.md) and [`docs/SERVER.md`](docs/SERVER.md).

---

## Available API Interfaces

### HTTP / HTTPS API (`build/amiom-server`)

`amiom-server` serves the model as `deepseek-v4.1-flash` (customizable via `model.id` and `model.aliases`) over HTTP/1.1 and OpenSSL TLS 1.2+:

| Endpoint | Description |
|:--|:--|
| `POST /v1/chat/completions` | OpenAI Chat Completions (streaming SSE and non-streaming JSON). Supports `reasoning_effort` (`none`, `minimal`/`low`/`medium`/`high`/`xhigh`/`max`/`ultra`, or integer `1..100`), `thinking`, `prefix: true`, DSML tool calls, GBNF `response_format` (`json_object`/`json_schema`) and tool constraints, and prompt-cache token usage fields (`prompt_cache_hit_tokens` / `prompt_cache_miss_tokens`). |
| `POST /v1/responses` | Stateless Responses API supporting both OpenAI and Open Responses SSE dialects (`responses.dialect`), `reasoning.effort`, `reasoning.encrypted_content` round-trips, `function_call`/`custom_tool_call`, and `text.format`. |
| `POST /v1/responses/compact` | Context compaction endpoint for Responses clients. |
| `POST /v1/responses/input_tokens` | Counts input tokens and reports cached prefix tokens without running generation. |
| `GET /v1/models`, `GET /v1/models/{id}` | Lists or inspects the served model ID and configured aliases. |
| `GET /health` | Unauthenticated readiness and queue status (`ready`, `starting`, `restarting`). |
| `GET /v1/ttiom/cache` | Inspects Prompt Cache tiers and telemetry (`prompt_cache.api=true`). |
| `GET`, `PUT`, `DELETE /v1/ttiom/cache/{entry}` | Reads, forks/updates TTL, or deletes a named Cache Entry (conversations bind via `X-Ttiom-Cache-Entry`, `x-session-id`, or `prompt_cache_key`). |

Authentication is disabled by default; when `auth.keys` or `auth.keys_file` is configured, all endpoints except `/health` require `Authorization: Bearer <key>`.

### Engine Stdio Protocol (`build/amiom`)

For direct programmatic integration without HTTP, `build/amiom` exposes **Protocol 6 JSONL** over stdin/stdout (with structured diagnostics on stderr), supporting `generate`, `score` (teacher-forced log-probabilities), `count`, and `cache.*` commands. See [`docs/ENGINE-JSONL.md`](docs/ENGINE-JSONL.md).

---

## Configuring Harnesses

`amiom-server` is wire-compatible with OpenAI Chat Completions and Responses clients. For local deployments (`127.0.0.1`), clients generally do **not** need custom timeout overrides: the server sends HTTP headers promptly and emits SSE keep-alives every `stream.keepalive_s` (15 s default) during queue waits and long prefills.

Examples below assume `amiom-server` is listening on `http://127.0.0.1:8080` and (if auth is enabled) your key is exported as `AMIOM_API_KEY`.

### opencode

Add a provider entry to `~/.config/opencode/opencode.json`:

```json
{
  "compaction": {
    "background": false
  },
  "provider": {
    "amiom": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "amiom",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "{env:AMIOM_API_KEY}",
        "setCacheKey": true
      },
      "models": {
        "deepseek-v4.1-flash": {
          "reasoning": true,
          "tool_call": true,
          "limit": {
            "context": 262144,
            "output": 32768
          }
        }
      }
    }
  }
}
```

- `"setCacheKey": true` sends `prompt_cache_key` alongside opencode's session headers so multi-turn conversations and forks hit `amiom`'s Prompt Cache.
- `"compaction": {"background": false}` avoids speculative background summary decodes that contend with interactive turns and shift the active Cache Entry.
- Set `limit.context` to match your server's `context_length`.

### omp

Add the provider to `~/.omp/agent/models.yml` (Chat Completions mode):

```yaml
providers:
  amiom:
    baseUrl: http://127.0.0.1:8080/v1
    apiKey: AMIOM_API_KEY
    api: openai-completions
    models:
      - id: deepseek-v4.1-flash
        reasoning: true
        input: [text]
        contextWindow: 262144
        maxTokens: 32768
        compat:
          supportsPromptCacheKey: true
          promptCacheSessionHeader: x-session-id
```

In `~/.omp/agent/config.yml`, disable speculative background compaction (and optionally disable omp's built-in `llama.cpp` probe on port `8080`):

```yaml
compaction:
  asyncEnabled: false
disabledProviders:
  - llama.cpp
```

- **Responses API or non-local host (LAN/VPN/DNS):** If using `api: openai-responses` or connecting to a non-local hostname where long prefills may exceed omp's 300 s non-local timeout, add `streamFirstEventTimeoutMs: 1800000` and `streamIdleTimeoutMs: 1800000` to `compat` (or set `PI_STREAM_FIRST_EVENT_TIMEOUT_MS=1800000` and `PI_STREAM_IDLE_TIMEOUT_MS=1800000`).

### OpenAI Python SDK

The default SDK timeouts work out of the box (SSE keep-alives and non-streaming whitespace keep-alives reset the read timer):

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key=os.environ.get("AMIOM_API_KEY", "none"),
)

# Streaming Chat Completions (with reasoning + usage)
stream = client.chat.completions.create(
    model="deepseek-v4.1-flash",
    messages=[{"role": "user", "content": "Name three prime numbers."}],
    reasoning_effort="high",
    stream=True,
    stream_options={"include_usage": True},
)
for chunk in stream:
    if chunk.choices:
        delta = chunk.choices[0].delta
        print(getattr(delta, "reasoning_content", None) or delta.content or "", end="")
    elif chunk.usage:
        print("\n", chunk.usage)

# Responses API
response = client.responses.create(
    model="deepseek-v4.1-flash",
    input="Name three prime numbers.",
    reasoning={"effort": "low"},
)
print(response.output_text, response.usage)
```

---

## Benchmarks

All numbers below were measured on a quiet workstation with **4× AMD Radeon AI PRO R9700** (`gfx1201`, 210 W cap, ReBAR enabled, `TP4`), **AMD Ryzen Threadripper PRO 3945WX** (12c/24t), **247 GiB RAM**, NVMe SSD, and ROCm 10.2 / HIP 7.17 (`default` `RelWithDebInfo` build), running lossless **DeepSeek-V4.1-Flash-1214 (`MXFP4`)** with compact `890 B/tok` KV cache. Every run recorded **`0 B` steady-state SSD expert reads** (`100%` THP-pinned `Host Cache`; only Engram lookups touch NVMe).

### Decode Throughput (`~550`-token prompts, 64 decode tokens)

| Concurrency | Mode | Aggregate Decode (`tok/s`) | Per-Session (`tok/s`) | VRAM Hit | Notes |
|:--|:--|---:|---:|---:|:--|
| `C1` | `drafter=off` | `11.87` | `11.87` | `38.1%` | `12.40 tok/s` on second test host |
| `C1` | `drafter=embedded` | **`14.96`** | **`14.96`** | `35.0%` | `+26%` from embedded DSpark |
| `C2` | `drafter=off` / `embedded` | `9.87` / `8.97` | `4.94` / `4.48` | `39.8%` / `37.3%` | DSpark gates conservatively on low confidence |
| `C4` | `drafter=off` / `embedded` | `8.83` / `8.32` | `2.21` / `2.08` | `40.2%` / `36.8%` | — |
| `C8` | `drafter=off` / `embedded` | `8.64` / `8.41` | `1.08` / `1.05` | `40.2%` / `36.6%` | DSpark auto-skips above break-even concurrency |
| `C8` | `drafter=off` + shipped profile | **`11.5`** | **`1.44`** | **`73.7%`** | `+29%` vs cold profile (`placement.profile.shipped`) |
| `C16` | `drafter=off` | `8.87` | `0.55` | `40.2%` | — |
| `4×1M` / `8×500K` / `16×250K` | Multi-session max-context | `5.3` / `3.4` / `2.9` | `1.33` / `0.43` / `0.18` | `31.2–32.9%` | `memory.cap_mib=218000`, `prompt_cache.host.mib=512` |

End-to-end HTTP serving via `build/amiom-server` (`/v1/chat/completions`, 2K prompt + 64 decode tokens, 100% HTTP 200) sustains `4.2` (`C1`), `5.4` (`C4`), `8.2` (`C8`), and `8.4 tok/s` (`C16`) end-to-end.

### Prefill & Prompt Cache Restore (`C1`)

| Mode | Prompt Length | Cold Prefill (`tok/s`) | Cold TTFT | Warm Cache Restore TTFT | Restore Speedup |
|:--|---:|---:|---:|---:|---:|
| Default (`prefill.layer_skip=false`) | `2K` (`2,439`) | `172.4` | `14.1 s` | — | — |
| Default (`prefill.layer_skip=false`) | `16K` (`17,891`) | `228.9` | `78.6 s` | — | — |
| Exact CED (`layer_skip=true`, `keep=2560`) | `16K` (`17,891`) | **`355.5`** | `51.2 s` | **`262.1 ms`** | **`193×`** |
| Exact CED (`layer_skip=true`, `keep=2560`) | `64K` (`70,192`) | **`356.0`** | `197.2 s` | **`83.1 ms`** | **`2,315×`** |
| Exact CED (`layer_skip=true`, `keep=2560`) | `128K` (`130,023`) | **`361.9`** | `165.4 s` | — | — |
| Opt-in CED (`layer_skip=true`, `keep=140`) | `16K` / `64K` | **`515.9` / `571.0`** | `34.7 s` (`16K`) | — | — |

### Accuracy (vs. Full-Precision `teacher-1214` Reference)

| Check | Positions | KL Divergence | Top-1 Confident Agreement | Perplexity (Engine vs. Teacher) |
|:--|---:|---:|---:|:--|
| `~5K` context (compact KV) | `4,995` | `0.01980` | `99.81%` | `3.1388` vs. `3.1178` |
| `≥256K` long-context tail (compact KV) | `1,024` | `0.00512` | `99.79%` | `1.2756` vs. `1.2682` |
| Exact CED (`keep=2560`) vs. full prefill | `3,072` | `0.0` | `100.0%` | Bit-identical in `reproducible=true` |
| Prompt Cache restore (`device`/`host`/`ssd`) | even & odd | `0.0` | `100.0%` | `0.0` max logit diff |
| Embedded DSpark (`mtp.0..2`) | greedy & stochastic | `0.0` | `100.0%` | Bit-identical parity (incl. GBNF tool calls) |

### Comparison with `llama.cpp`

Measured on the same 4× R9700 (`gpu4`, 210 W, ReBAR enabled) workstation against upstream `llama.cpp` (`llama-bench`, commit **`53e4a1aa6`**, `Release`, `GGML_HIP=ON`, `gfx1201`). Note that the existing `llama.cpp` run used the smaller Unsloth `UD-IQ3_XXS` 7-shard GGUF (`F16` KV, `FA=1`, `-sm layer` with 16 MoE layers on GPU + 24 MoE layers & Engram on CPU, `-t 10`), whereas `amiom` ran full lossless `1214` `MXFP4`. Cells marked `—` were not measured.

| Metric | `amiom` (`1214` `MXFP4`, `TP4`) | `llama.cpp` (`53e4a1aa6`, `UD-IQ3_XXS`, `-sm layer`) |
|:--|:--|:--|
| Decode `C1` (`drafter=off`) | `11.87 tok/s` | `11.67 ± 0.20 tok/s` (`tg64`) |
| Decode `C1` (`drafter=embedded`) | **`14.96 tok/s`** | — *(no drafter)* |
| Decode `C2` / `C4` / `C8` / `C16` (agg) | `9.87` / `8.83` / `8.64` (`11.5` w/ profile) / `8.87 tok/s` | — *(not measured; `llama-bench` C1 only)* |
| Cold prefill `512` tok | — *(not measured)* | `165.6 tok/s` |
| Cold prefill `2K` tok | `172.4 tok/s` (`172.7` w/ CED) | **`242.7 tok/s`** |
| Cold prefill `8K` tok | — *(not measured)* | `229.4 tok/s` |
| Cold prefill `16K` / `64K` / `128K` tok | `228.9` (`16K` default) / **`355.5`–`361.9`** (exact CED) / **`515.9`–`571.0`** (`keep=140`) | — *(not measured)* |
| Warm Prompt Cache restore (`16K` / `64K`) | **`262.1 ms`** (`193×`) / **`83.1 ms`** (`2,315×`) | — *(not measured)* |
| Accuracy vs. `teacher-1214` (`~5K` / `≥256K`) | `KL 0.0198` / `0.0051` | — *(not measured)* |

### Discussion

- **Accuracy and memory residency:** Lossless `MXFP4` with compact `890 B/tok` KV stays well under `0.02` KL across both short and 256K+ contexts, with exact `0.0` KL on CED `keep=2560`, Prompt Cache restores, and DSpark speculative decoding. All active multi-session envelopes up to `4×1M`, `8×500K`, and `16×250K` run with `0 B` SSD expert reads.
- **Comparison with `llama.cpp`:** Even while running lossless `MXFP4` (`268.95 GiB` routed experts vs. `UD-IQ3_XXS`'s smaller weights), `amiom` matches `llama.cpp` `53e4a1aa6` on `C1` decode with `drafter=off` (`11.87` vs. `11.67 tok/s`) and pulls ahead by `+28%` with embedded DSpark (`14.96 tok/s`). On short `2K` cold prefill, `llama.cpp` is faster (`242.7` vs. `172.4 tok/s`) because `amiom`'s prefill cold-expert H2D transfers are not yet overlapped; on longer contexts (`16K+`), `amiom`'s exact CED (`356 tok/s`) and Host-Tier Prompt Cache (`< 300 ms` restore) surpass `llama.cpp`'s `8K` rate (`229.4 tok/s`).
- **Practical speedups today:** Enable `drafter=embedded` for interactive `C1` workloads (`+26%` on general code prompts, and higher on structured/constrained tool-call outputs), enable `prefill.layer_skip=true` for long prompts (`+55%` cold prefill with exact `keep=2560`, or up to `571 tok/s` with opt-in `keep=140`), and pass `--set placement.profile.shipped=data/usage-profile/usage-profile.shipped` to warm-start multi-session VRAM placement (`+29%` at `C8`). For multi-turn agents, Prompt Cache Host-Tier restores cut `16K`/`64K` TTFT from minutes to `< 300 ms`.
- **Current bottlenecks:** Multi-session decode scaling (`C4–C16`) and cold prefill throughput are currently limited by per-layer cold-expert host synchronization, under-utilized CPU hybrid dispatch (`2–3%` share in full-engine runs), and a single-CU decode router kernel. These are the primary optimization targets for upcoming releases.

---

## Documentation

- **Setup & operations:** [`docs/HOST_SETUP.md`](docs/HOST_SETUP.md), [`docs/SERVER.md`](docs/SERVER.md), [`docs/engine.md`](docs/engine.md), [`docs/ENGINE-JSONL.md`](docs/ENGINE-JSONL.md)
- **Architecture & internals:** [`docs/architecture.md`](docs/architecture.md), [`docs/EXPERT-PLACEMENT.md`](docs/EXPERT-PLACEMENT.md), [`docs/PROMPT-CACHE.md`](docs/PROMPT-CACHE.md), [`GLOSSARY.md`](GLOSSARY.md)
- **Testing, debugging & performance:** [`docs/TESTING_MANUAL.md`](docs/TESTING_MANUAL.md), [`docs/DEBUGGING.md`](docs/DEBUGGING.md), [`docs/PERF.md`](docs/PERF.md)

---

## Contributions

Because this codebase is mostly AI-generated, **we accept issue reports only—please do not open pull requests**.

If you run into a bug, crash, accuracy mismatch, or performance problem, please open an issue with enough detail to reproduce it:

- Hardware and software environment (GPU model/count, RAM, Linux kernel, ROCm version, ReBAR status, `ulimit -l`).
- Model setup (embedded vs. standalone Engram, drafter mode, etc.).
- Exact command line and the output of `--print-config`.
- Minimal reproduction steps or request payload (JSONL / `curl`), along with the relevant stderr or server JSONL log lines.
