// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <vector>

#include "amiom/engram/streamer.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/model/kv_reach.hpp"
#include "amiom/model/layer_table.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/model/step_state.hpp"
#include "amiom/tensor.hpp"

namespace amiom::model {

using SkipLayout = amiom::models::deepseek::SkipLayout;
using EngramStreamer = amiom::engram::EngramStreamer;
using amiom::models::deepseek::skip_layout;

inline constexpr std::uint32_t kMinPrefillKeepTokens = 128u;
inline constexpr std::uint32_t kDefaultPrefillKeepTokens = 2560u;
inline constexpr std::uint32_t kDefaultCedSweepTokens = 8192u;
inline constexpr std::uint32_t kDefaultDsparkTapRows = 128u;

// Sentinel for HeadOutputs::logit_start_row in run_ced_prefill: resolves to
// prompt_len - logit_row_count on the final chunk regardless of CED keep mode.
inline constexpr std::uint32_t kLogitStartFromTail = std::numeric_limits<std::uint32_t>::max();

struct CedConfig {
    std::uint32_t prefill_keep_tokens = kDefaultPrefillKeepTokens;  // default bit-exact cone; opt-in >= 128 (e.g. 140)
    bool enable_ced = true;
    std::uint32_t sweep_tokens = kDefaultCedSweepTokens;    // BENCH-TOPO cold prefill sweep size
    std::uint32_t dspark_tap_rows = kDefaultDsparkTapRows;  // PSK-DS L37-39 tail rows
};

struct CedChunk {
    std::int64_t row_begin = 0;  // prompt-relative start row
    std::uint32_t row_count = 0;
    bool skip_upper_layers = false;   // true: L0-19 + L20 kv_only_for_ced; skip L20 attn/MoE/SWA & L21-39
    std::uint32_t tap_start_row = 0;  // chunk-local start row for L37-39 capture
    std::uint32_t tap_row_count = 0;  // 0 unless overlapping final dspark_tap_rows
    std::uint32_t tap_dst_row = 0;    // destination row offset inside [min(T, 128), 3*dim]
    bool run_head = false;            // true on final chunk only
};

struct CedChunkPlan {
    std::int64_t prompt_len = 0;
    std::int64_t exact_tail_rows = 0;  // 1 + (n_layers - skip_source) * (window_size - 1)
    std::int64_t kv_reach_lag = 0;     // exact_tail_rows - window_size when enabled, else 0
    std::int64_t skipped_rows = 0;
    std::vector<CedChunk> chunks;
};

struct CedStats {
    std::int64_t total_rows = 0;
    std::int64_t skipped_rows = 0;
    std::int64_t full_rows = 0;
    std::uint32_t tap_rows_captured = 0;
    std::uint32_t chunks_skipped = 0;
    std::uint32_t chunks_full = 0;
    double skip_phase_ms = 0.0;
    double tail_phase_ms = 0.0;
};

struct PrefillInputs {
    std::uint64_t step_id_base = 0;
    std::span<const std::int32_t> token_ids{};
    std::int64_t start_pos = 0;
    std::uint32_t chunk_tokens = 2048;
    std::span<const std::int64_t> full_from_positions{};
    const DebugTapHook* debug = nullptr;
};

[[nodiscard]] std::int64_t ced_exact_tail_rows(const ModelArgs& args, const SkipLayout& layout);
[[nodiscard]] std::int64_t ced_kv_reach_lag(const ModelArgs& args, const SkipLayout& layout, const CedConfig& cfg);
[[nodiscard]] CedChunkPlan plan_ced_prefill(
    std::int64_t prompt_len,
    std::uint32_t chunk_tokens,
    std::span<const std::int64_t> full_from_positions,
    const CedConfig& cfg,
    const ModelArgs& args,
    const SkipLayout& layout);

// Custom per-chunk execution callback (e.g. GRAPH-RUNNER replaying captured amiom::Graphs).
// run_ced_prefill updates KvCache::on_step_fed and optional KvReach::fed after each chunk, so
// custom_chunk_exec must not double-feed them.
using ChunkExecutorFn = std::function<void(const CedChunk&, const TapCaptureConfig&)>;

// Runs a planned CED prefill across chunks using Backbone's piecewise segments (or custom_chunk_exec).
// HeadOutputs::logit_start_row is interpreted prompt-relative on the final chunk (or kLogitStartFromTail
// to resolve to prompt_len - logit_row_count).
void run_ced_prefill(
    Backbone& backbone,
    BackboneStepBuffers& bufs,
    KvCache& kv,
    engram::EngramStreamer* engram,
    ColdExpertHook& cold_hook,
    KvReach* kv_reach,
    int session_id,
    const PrefillInputs& inputs,
    const HeadOutputs& head_out,
    const CedConfig& cfg,
    Tensor* dspark_taps_out = nullptr,
    CedStats* stats_out = nullptr,
    const ChunkExecutorFn* custom_chunk_exec = nullptr);

void run_ced_prefill(
    Backbone& backbone,
    BackboneStepBuffers& bufs,
    KvCache& kv,
    engram::EngramStreamer& engram,
    ColdExpertHook& cold_hook,
    KvReach* kv_reach,
    int session_id,
    const PrefillInputs& inputs,
    const HeadOutputs& head_out,
    const CedConfig& cfg,
    Tensor* dspark_taps_out = nullptr,
    CedStats* stats_out = nullptr,
    const ChunkExecutorFn* custom_chunk_exec = nullptr);

}  // namespace amiom::model
