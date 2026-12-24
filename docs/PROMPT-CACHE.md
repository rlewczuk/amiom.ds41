# Prompt Cache (`DevicePromptCache` & `KvIo`)

How `amiom.ds41` captures, stores, coalesces, evicts, and restores multi-session DeepSeek-V4.1-Flash prefix KV across `device`, `host`, and `ssd` `Tier`s without duplicating storage across `TP4` ranks. Canonical terms live in `GLOSSARY.md`; engine configuration keys (`prompt_cache.*`) live in `docs/engine.md`; HTTP endpoints (`/v1/ttiom/cache`) and cache break logs live in `docs/SERVER.md`.

## 1. 1× TP-dedup `Cache Block`s & compact `Restore Point`s

Because Global KV and Indexer-K pools are replicated identically across all 4 `TP4` ranks, `KvIo` (`include/amiom/model/kv_io.hpp`, `src/models/deepseek/kv_io.cpp`) captures each object **once from rank 0** (`4×` less host RAM and SSD I/O) and broadcasts it to all 4 ranks on restore through preallocated pinned staging buffers behind `amiom::Event` fences:

| Object (`kv_format` 2, `compact_codec.hpp`) | Exact Size | Contents |
|---|---:|---|
| `Cache Block` (`512` tokens) | **`455,680 B`** | `512` positions of compact FP4/FP8 Global + Indexer KV (`890 B/tok`), immutable, keyed by XXH3-128 prefix `Chain` |
| `Restore Point` (position `R`) | **`≤ 7,081,032 B`** | 40-layer FP8 SWA rings `[R-127, R)` in position order, ratio-2 compressor carry (at odd `R`), tail rows `[⌊R/512⌋·512, R)`, `Engram` look-back state, and optional 128-row `DSpark` layer-`37..39` taps |

- **Capture & restore synchronization:** Rank 0 captures on `transfer_stream()` after `compute_stream()` finishes queued work. Restore broadcasts on every rank's `transfer_stream()`, fences every rank's `compute_stream()` on an `Event`, resets the compressor carry at even `R`, and calls `KvCache::on_restored(session, R, true)`.
- **`Engram` re-seeding:** `DevicePromptCache::lookup_and_restore` restores the `Restore Point`'s look-back into `EngramStreamer::restore_session_state` before returning, guaranteeing bit-identical n-gram hashes on the next step (`0.0` max logit diff across even and odd `R` on `device`, `host`, and `ssd` tiers).
- **DSpark tap persistence:** Restoring a `Restore Point` carrying 128-row `DSpark` taps primes the drafter ring directly without backbone recompute (`29.6×` faster TTFT with identical `Accepted Length` in `EXP-DSPARK` Suite 2B).

## 2. Smart `Restore Point`s, `CED` `full_from` protection & `ExactnessGuard`

- **Smart point planning (`include/amiom/engine/smart_points.hpp`):** For prompts `≥ prompt_cache.min_tokens` (`1024`), `plan_smart_points` places `Restore Point`s at:
  1. **Head anchor:** end of leading `header`/`system`/`tools`/`tool_schema` segments.
  2. **Pre-answer / message boundary:** start of the last message ending at or before `history_end` (surviving `<think>` stripping) plus pre-token join point `Q` for `parts` prompts.
  3. **Learned fork points (`ForkLearner`):** positions where concurrent or multi-turn requests diverge (`fork_promote_hits=1`, LRU up to `1024` entries), protected in the `below[]` DAG.
- **`CED` `full_from` protection:** `DevicePromptCache::plan_ced_full_from` passes every planned `Restore Point` past `R` (clamped to `prefill_m_align = 32`) into `PrefillInputs::full_from_positions`, ensuring `CED` (`PSK-L20`) never skips the SWA cone required by a planned point.
- **`ExactnessGuard` & clean fallback:** `ExactnessGuard::validate_resume` verifies contiguous `Cache Block` coverage (`has_contiguous_blocks`), alignment (`is_m_aligned`), payload sizes, token IDs, and `Engram` look-back **before the first device write**. Any corrupt, missing, timed-out, or misaligned object triggers a clean prefix miss (`R = 0`, warning `prompt_cache_restore_fallback`), never a failed request or partial GPU state.

## 3. Leader-follower `Prefill Coalescer`

`PrefillCoalescer` (`include/amiom/engine/prefill_coalescer.hpp`) eliminates duplicate prefill when concurrent inflight requests share `≥ 512` prefix tokens (`min_shared_tokens = 512`, aligned to `512`-token blocks):

- The first arriving request becomes the **leader**, prefills to `P_shared = ⌊shared / 512⌋ · 512`, and publishes the `Cache Block`s + `Restore Point` pinned under a `prompt_cache::Hold`.
- Concurrent **followers** park until `poll_attach` / `wait_attach` returns `ready`, restore from the pinned `Hold`, and prefill only their unique suffix.
- If a leader cancels or fails mid-prefill, the next follower is promoted to leader (`promoted_to_leader`) from `already_published_tokens` or falls back cleanly to standalone prefill (`fallback_standalone`).

## 4. Multi-tier GDSF retention & `8 MiB`-staged `ssd` `Tier` spill

- **6-tier GDSF reclamation (`GdsfRetentionPolicy`, `include/amiom/prompt_cache/retention.hpp`):** Eviction obeys a strict 6-rank order (`0` evicted first, never inverted by GDSF scores): `0: expired` → `1: unrestored_frontier` → `2: short_restore_point` → `3: covered_intermediate` → `4: reused_deep_conversation` (`≥ 4,096` tokens) → `5: explicit_ttl`. Within a rank, GDSF scores weigh recompute cost per token and apply `ssd_offloaded_cost_factor = 0.05` on the `host` `Tier` when an object is already persisted on `ssd`.
- **`ssd` `Tier` spillover (`include/amiom/prompt_cache/ssd.hpp`):**
  - A single throttled writer thread (`prompt_cache.ssd.write_mib_s=256`) spills evicted/background objects atomically (temp file + rename) with bounded **`≤ 8 MiB` staging** (`peak_staging_bytes <= 8,388,608 B`).
  - Each configured directory respects `min(max_gib, free_space - min_free_pct)` (`prompt_cache.ssd.min_free_pct=5%`), rechecked every `10 s` and on `ENOSPC`.
  - When `prompt_cache.ssd.persist=true`, objects survive engine restarts and restore with bit-exact parity (`0.0` KL / `0.0` max logit diff).

## 5. Reserved bit-31 visual-span key hook

`include/amiom/prompt_cache/key.hpp` reserves bit 31 (`kVisualSpanBit = 0x80000000u`) of `int32_t` sequence elements for future multimodal visual-span hashes (`make_visual_span_key`, `is_visual_span_key`, `visual_span_payload`). Text token IDs occupy `[0, vocab_size)` with bit 31 clear (`validate_text_token`), allowing mixed text + visual-span prefixes to flow through `Chain`, `Store`, `PrefillCoalescer`, and `SsdTier` without key-space collisions or on-disk format changes.
