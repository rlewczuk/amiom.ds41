# amiom-convert

Offline, CPU-only Python converter and staging verifier for `DeepSeek-V4.1-Flash-1214` portable GGUF v3 artifacts.
This sub-project is completely independent of the C++/HIP build (`CMakeLists.txt` and `scripts/quickcheck` have zero Python dependencies) and requires no PyTorch or ROCm packages.

## Running on `gpu4` / `gpu3`

Always point `UV_PROJECT_ENVIRONMENT` outside the repository / Mirror so `.venv/` is never created inside the checkout (where `scripts/check-style` scans for `*.h` files):

```sh
export UV_PROJECT_ENVIRONMENT="${TTIOM_TMP_DIR:-/v/data1/tmp}/amiom-convert-venv"
uv run --project python/convert amiom-convert --help
uv run --project python/convert pytest python/convert/tests/
```

## Subcommands

- `amiom-convert build`: Resumable, parallel safetensors → portable GGUF v3 conversion (`--engram-mode {embed,standalone,none}`, `--include-mtp` / `--no-mtp`, `--split-max-size`, `--jobs`, `--restart`).
  - Dense `F8_E4M3 × 32×32 F8_E8M0` weights are folded bit-exactly into `BF16` (`-0 → +0`, hard error on non-finite or non-exact BF16 mantissa).
  - Strict `UE8M0 ≤ 246` (and `≠ 0xFF`) and FP8 NaN validation across all FP8 dense, `MXFP4` Routed Expert, `mtp.0..2` DSpark, and Engram tensors.
  - Stacked `MXFP4` Routed Experts (`blk.L.ffn_{gate,up,down}_exps.weight`, `[K, N, 384]`, `-0` nibble `0x8 → 0x0`).
  - Zero vision tensors (`vision.*`, `aligner.*`, `image_{start,end,newline}`, `{layers,mtp}.L.ffn.gate.bias_vl` stripped; unknown tensors rejected).
- `amiom-convert verify`: Validates GGUF v3 headers, `general.alignment == 4096`, `split.*` shards, required metadata/tensors, `UE8M0 ≤ 246`, zero vision tensors, optional `--checkpoint-dir` numerical verification against source safetensors, and optional `--dspark-ref` cross-check against standalone Unsloth DSpark GGUF.
- `amiom-convert stage-check`: Verifies staged model directories on `gpu4` (`--profile full`) or `gpu3` (`--profile runtime`), read-only permissions (`0444`/`0555`), zero leftover temp/journal files, `SHA256SUMS` integrity (`--verify-sha256`), cross-host hash equality (`--compare-sums`), and free disk headroom (`--min-free-gib`).

## Embedded `mtp.0..2` DSpark Schema

When `--include-mtp` is enabled (the default), all `78` DSpark tensors from `1214` are embedded under the `mtp.` prefix to avoid colliding with backbone `blk.0..39` and `output_norm.weight`, matching standalone `dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf` shapes and dtypes:

- Per stage `s ∈ {0, 1, 2}` (`24 × 3 = 72` tensors):
  - `mtp.s.ffn_{gate,up,down}_exps.weight` (`MXFP4`, `[5120, 2304, 128]` / `[2304, 5120, 128]`)
  - `mtp.s.attn_{q_a,q_b,kv,output_a,output_b}.weight`, `mtp.s.ffn_{gate,up,down}_shexp.weight` (`BF16`)
  - `mtp.s.attn_{norm,q_a_norm,kv_a_norm,sinks}.weight`, `mtp.s.ffn_norm.weight`, `mtp.s.exp_probs_b.bias`, `mtp.s.ffn_gate_inp.weight`, `mtp.s.hc_{attn,ffn}_{base,fn,scale}.weight` (`F32`)
- Global (`6` tensors):
  - `mtp.enc.output_norm.weight` (`F32`, `[5120]`) ← `mtp.0.main_norm.weight`
  - `mtp.fc.weight` (`BF16`, `[15360, 5120]`) ← `mtp.0.main_proj.{weight,scale}`
  - `mtp.conf_proj.weight` (`F32`, `[5376, 1]`) ← `mtp.2.confidence_head.proj.weight`
  - `mtp.markov_w1.weight` (`BF16`, `[256, 129280]`) ← `mtp.2.markov_head.embed.weight`
  - `mtp.markov_w2.weight` (`BF16`, `[256, 129280]`) ← `mtp.2.markov_head.head.weight`
  - `mtp.output_norm.weight` (`F32`, `[5120]`) ← `mtp.2.norm.weight`

Metadata KVs: `deepseek41.dspark.{present,block_count,block_size,noise_token_id,target_layers,markov_rank,expert_count,expert_used_count,has_confidence_head,sample_from_anchor,hyper_connection.single_pass}` plus `deepseek41.dspark_target_layer_ids`.
