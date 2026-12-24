# Expert placement & hybrid streaming

How `amiom.ds41` partitions DeepSeek-V4.1-Flash's `15,360` `Routed Expert`s (`40` layers × `384` experts, top-6/token) across 4× AMD Radeon AI PRO R9700 VRAM (`128 GiB` total) and `247 GiB` host RAM, how experts move between tiers, and how `Cold Expert`s dispatch across Zen-2 AVX2 CPU workers and PCIe H2D. Canonical terms live in `GLOSSARY.md`; config keys live in `docs/engine.md`; full ablation numbers live in workspace root `docs/amd/AMIOM_PERF.md` § 4.

## 1. Exclusive two-tier residency (`Expert Cache` + THP-pinned `Host Cache`)

- **Exclusive residency invariant:** On 4× R9700 + `247 GiB` RAM, the combined `EP4` GPU `Expert Cache` (`~80–85 GiB` usable across 4 cards) and THP-pinned `Host Cache` hold all `15,360` experts simultaneously (`268.95 GiB` lossless `MXFP4`, `208.89 GiB` 7-quant `UD-IQ3_XXS`), yielding **`0 B` steady-state SSD expert reads** (`PlacementTelemetry::ssd_expert_bytes == 0`). `Engram` NVMe traffic (`EngramStreamer::nvme_bytes_read`) is strictly separated.
- **THP before `hipHostRegister` (`src/hostcache/thp_pool.cpp`):** `Host Cache` allocates via `mmap` + `madvise(MADV_HUGEPAGE)` + `MADV_COLLAPSE` (`100%` `AnonHugePages`) **before** calling `hipHostRegister`. Pre-collapsing cuts `hipHostRegister` startup time `2.6–2.7×` and prevents `2–11 s` KFD/khugepaged compaction stalls during multi-minute serving.
- **Startup allocation order:** `DeviceBackend` loads `BackboneWeights`, `KvCache`, `EngramStreamer`, and `DsparkWeights` *before* allocating and pinning `Host Cache`, so DSpark's `7.94–8.51 GB` staging transient never stacks atop the pinned pool.
- **Zero-SSD D2H demotion & exclusive-tier GC:** Replacing a VRAM victim that lacks a `Host Cache` copy signals `Promotion::demote_victim_d2h` (`placement.hysteresis.d2h_demote_unique_victim=true`) so evicted experts demote over PCIe D2H instead of turning `Offline`. Non-tail `Duplicate`s of `Hot Expert`s are reclaimed first on `Commit` and under host pressure (`placement.hysteresis.exclusive_gc=true`), while `placement.tiered.tail_keep=1` preserves one `Tail Duplicate` per layer.

## 2. Warm start, 79 massive pins & `80/20` `Usage Profile` refresh

- **Marginal-utility warm start (`src/placement/warm_start.cpp`):** Per-layer VRAM slot counts are allocated by marginal routing-mass gain from the `Usage Profile` rather than uniformly across layers, then partitioned `EP4` across the 4 cards.
- **79 massive V4.1 pins (`include/amiom/placement/massive_experts.hpp`):** The 79 heavy-tail DeepSeek-V4.1-Flash `(layer, expert)` pairs are pinned permanently in VRAM so long multi-tenant runs never evict them.
- **`expert_major` cold `Fill`:** Cold `Host Cache` fill loads in `expert_major` rank order (populating every layer's hottest experts first with `< 0.5%` NVMe bandwidth delta vs `layer_major`).
- **`80/20` `Usage Profile` refresh (`src/placement/usage_profile.cpp`):** Learned routing counts blend `80%` recent / `20%` historical counts and save atomically on request boundaries and clean shutdown (unless `placement.profile.read_only` or `placement.profile.shipped_only` is set).

## 3. `Placement Policy` (`hysteresis`) & prefill scan isolation

- **Scan-resistant default — `HysteresisPolicy` (`src/placement/hysteresis_policy.cpp`):**
  - Permanent VRAM slot admission requires strict `cand > victim · 2.2 + 4.5` (`placement.hysteresis.{hysteresis,min_gain}`, `strict_demotion=true` — never demote ties), with heat decayed by `0.9` every `256` tokens and `64`-token recency immunity (`recency_protect_tokens=64`).
  - `EXP-PLACEMENT` confirmed `hysteresis` (`2.2/4.5`) yields the lowest promotion churn and tightest p95/p99 tails vs `colibri`, `tiered`, and `lru`.
- **Prefill scan isolation (`V4_RAM_PROMPT_COLD`):**
  - Prefill-only steps with prompt reach `≥ 48` tokens (`prefill.short_prompt_bypass_tokens=48`) bypass heat/recency updates and VRAM/host admission, streaming any offline misses through bounded `Stream Slot`s and releasing pages with `MADV_COLD` so long prompts cannot thrash concurrent decode working sets.
  - Short prompts (`< 48` tokens) bypass isolation and update heat/admission normally.
- **Lossless-only invariant:** While `placement.hysteresis.lossless_only=true` (the default), lossy router bias (`placement.route_prior`) and tail skip (`placement.route_tail_skip`) are rejected at config parse time.

## 4. Dynamic `vram_loan` (default `off`)

`VramLoanManager` (`include/amiom/cache/vram_loan.hpp`) can borrow idle prefill-scratch / KV VRAM slack as temporary decode expert slots (`vram_loan.hysteresis=1.35`, `vram_loan.min_gain=1.5`), yielding cleanly before long prefills with zero OOMs, zero `Graph` invalidations, and bit-identical GPU parity.

Because short-turn interleaved workloads pay `~287–322 ms/turn` acquire/yield overhead and dispatch loaned hits outside the captured decode graph (`+12.6–16.0%` net decode wall time in `EXP-PLACEMENT` Suite 4), **`vram_loan.enabled` defaults to `false`**. Enable only for long uninterrupted decode runs (`≥ 512` tokens between prefills).

## 5. Online minimax hybrid Zen-2 AVX2 / PCIe dispatcher & `512 KiB` pacing

- **Thread pinning (`src/host/thread_pool.cpp`):** On 12-core Zen 2 (4 CCX × 3 cores), `ccx_spread_cpus(decode_reserve=4)` pins `8` AVX2 worker threads to `{0,3,6,9,1,4,7,10}` and reserves 1 physical core per CCX (`{2,5,8,11}`) for 4-GPU HIP/H2D and NVMe `Engram` driver threads so spinning AVX2 workers never preempt PCIe transfers.
- **Online minimax split (`include/amiom/moe/{cost_model,hybrid_dispatch}.hpp`):** `HybridColdExpertHook` (`hybrid.mode="hybrid"`) tracks per-format AVX2 and 4-stream PCIe H2D costs with an outlier-robust EMA and splits each layer's cold misses to minimize `max(T_cpu, T_pcie)`:
  - On `MXFP4`, concurrent 8-thread AVX2 (`BF16 LUT + a_perm`, stack `a_perm` for `m < 16`) + 4-GPU H2D lifts combined DDR4 bandwidth `+64%` (`101.2 GB/s`) and cuts step time `12–41%` vs static `all_cpu` or `all_pcie`.
  - On `UD-IQ3_XXS`, GPU H2D beats Zen-2 AVX2 across all `m ≥ 1`, so `hybrid.h2d_saturation_queue_us=500.0` routes cold picks to PCIe (`all_pcie` in the `"quantized"` hardware row) and spills to CPU (`ggml_vec_dot` for `m < 32`, `q8k_tiled_avx2` for `m ≥ 32`) only under H2D saturation.
  - Under `Reproducible Mode` / `deterministic_exec`, per-row expert contributions reduce in ascending expert ID in `F32` for bit-identical parity.
- **`512 KiB` `Promotion` pacing (`cache.promotion_chunk_kib=512`):** Background `Promotion` uploads chunk at `512 KiB` (`98.5%` of bulk H2D efficiency) behind `PromotionPacingGate`, preempting between chunks (`~8 µs` granularity) whenever an active cold-expert fetch arrives (`< 0.017 ms` p99 stall).
