// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/event.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/model/layer_table.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/model/step_state.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/ops/p2p_ar.hpp"
#include "amiom/tensor.hpp"

namespace amiom::model::detail {

inline constexpr int kL37TapFirstLayer = 37;
inline constexpr int kL37TapLastLayer = 39;
inline constexpr std::size_t kL37TapCount = 3;
inline constexpr std::size_t kDefaultIndexTopk = 512;
inline constexpr std::size_t kDefaultCandidateBlockSize = 8;
inline constexpr std::size_t kDefaultCandidateTopkBlocks = 2048;

enum class ArMode : std::uint8_t {
    None,
    FusedDecode,
    PlainDecode,
    TiledPrefill,
};

struct LayerArScheduleEntry {
    int layer = 0;
    ArMode entry_ar = ArMode::None;      // incoming FFN AR before layer L
    ArMode post_attn_ar = ArMode::None;  // post-attention AR inside layer L
    bool has_engram = false;
};

struct DecodeArSchedule {
    std::vector<LayerArScheduleEntry> layers;
    ArMode head_ar = ArMode::None;  // incoming FFN AR before final head
    int fused_count = 0;
    int plain_count = 0;
};

struct ArRowSlice {
    std::size_t row_offset = 0;
    std::size_t row_count = 0;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
};

struct LayerSegmentPlan {
    int layer = 0;
    bool kv_only_for_ced = false;
    bool runs_incoming_ar_and_norm = true;
    bool runs_engram = false;
    bool captures_l37_39_tap = false;
    std::size_t tap_col_offset = 0;
    bool runs_swa_write = true;
    bool runs_compressor = false;
    bool runs_global_kv_write = false;
    bool runs_index_k_write = false;
    bool runs_indexer = false;
    bool runs_candidates_compute = false;
    bool runs_candidates_apply = false;
    bool runs_attention = true;
    bool runs_post_attn_ar = true;
    bool runs_router = true;
    bool runs_routing_and_cold = true;
    bool runs_segment_b = true;
};

struct LocalHotRemapResult {
    std::vector<std::vector<std::int32_t>> local_hot_ids;  // [world_size][bucket_rows * top_k]
    std::vector<std::int32_t> unique_cold_experts;         // sorted ascending unique Cold Expert IDs
};

struct IndexerTile {
    std::size_t row_start = 0;
    std::size_t row_count = 0;
    std::int32_t session_id = 0;
};

struct SwaRingCopySpan {
    std::int64_t src_row = 0;
    std::int64_t dst_row = 0;
    std::int64_t row_count = 0;
};

struct HostStepMetadata {
    int active_rows = 0;
    int bucket_rows = 0;
    int window_size = 0;
    bool use_chunk_ring = false;
    std::vector<std::int32_t> positions;          // [R], -1 for pad
    std::vector<std::int32_t> group_pos2;         // [R], p - (p % 2) for live, -1 for pad
    std::vector<std::int32_t> swa_write_rows;     // [R], -1 for pad
    std::vector<std::int32_t> comp_write_rows1;   // [R], session*stride1 + p, -1 for pad
    std::vector<std::int32_t> comp_write_rows2;   // [R], session*stride2 + p/2 on odd p, else -1
    std::vector<std::int32_t> partner_batch_row;  // [R], even partner row in batch or -1
    // [R], compressor_carry_slot(s, even partner) when an odd row reads a carry slot, else -1.
    std::vector<std::int32_t> partner_state_slot;
    // [R], compressor_carry_slot(s, p) for an even row saving carry, else -1. Prefill chunks save only the trailing
    // even row per Session (in-batch partners clear their slot); decode Verify Windows save every even row.
    std::vector<std::int32_t> write_state_slot;
    std::vector<std::int32_t> window_idxs;  // [R * window_size], -1 for masked/pad
    std::vector<std::int32_t> k_len1;       // [R], ratio-1 visible compressed count (0 for pad)
    std::vector<std::int32_t> k_len2;       // [R], ratio-2 visible compressed count (0 for pad)
    std::vector<std::int32_t> k_start1;     // [R], session * stride1
    std::vector<std::int32_t> k_start2;     // [R], session * stride2
    std::size_t max_compress_cols1 = 0;
    std::size_t max_compress_cols2 = 0;
    std::vector<IndexerTile> indexer_tiles;
    std::vector<std::int32_t> session_ids;            // [active_rows] normalized session IDs
    std::vector<SwaRingCopySpan> swa_copy_in_spans;   // session_ring -> chunk_ring before write_swa_kv
    std::vector<SwaRingCopySpan> swa_copy_out_spans;  // chunk_ring -> session_ring after write_swa_kv
    int prompt_tokens = 0;                            // prefill end position of live rows; 0 = unset/decode
};

// Pure-host planning & validation seams (tested by host_forward_stack without GPU locks):

[[nodiscard]] bool ar_payload_fits_bytes(std::size_t rows, std::size_t dim, std::size_t max_bytes) noexcept;

[[nodiscard]] LayerArScheduleEntry select_layer_ar_modes(
    const ModelArgs& args,
    int layer,
    int world_size,
    std::size_t rows,
    std::size_t decode_ar_max_bytes = 65536,
    bool debug_active = false);

[[nodiscard]] ArMode select_head_ar_mode(
    const ModelArgs& args, int world_size, std::size_t rows, std::size_t decode_ar_max_bytes = 65536);

[[nodiscard]] DecodeArSchedule plan_decode_ar_schedule(
    const ModelArgs& args,
    int world_size,
    std::size_t rows,
    std::size_t decode_ar_max_bytes = 65536,
    bool debug_active = false);

[[nodiscard]] std::vector<ArRowSlice> plan_p2p_ar_slices(
    std::size_t rows, std::size_t dim, std::size_t max_payload_bytes);

[[nodiscard]] LayerSegmentPlan plan_layer_segments(
    const LayerTable& table, int layer, bool kv_only_for_ced = false, bool has_tap_config = false);

[[nodiscard]] LocalHotRemapResult remap_local_hot_and_find_cold(
    const ExpertSlotTable& slots,
    int layer,
    int active_rows,
    int bucket_rows,
    int top_k,
    std::span<const std::int32_t> picks_host);

void remap_local_hot_into(
    const ExpertSlotTable& slots,
    int layer,
    int active_rows,
    int bucket_rows,
    int top_k,
    std::span<const std::int32_t> picks_host,
    std::span<std::span<std::int32_t>> local_hot_ids_out,
    std::vector<std::int32_t>& unique_cold_out);

[[nodiscard]] HostStepMetadata build_host_step_metadata(
    const LayerTable& table, const StepInputs& inputs, std::size_t indexer_tile_rows = 16);

[[nodiscard]] std::size_t tap_col_offset_for_layer(int layer, std::size_t dim);

void validate_tap_capture_config(
    const TapCaptureConfig& taps, std::size_t bucket_rows, std::size_t dim, const Device* rank0_device = nullptr);

[[nodiscard]] std::vector<std::int32_t> merge_sharded_argmax_host(
    std::span<const std::int32_t> vocab_offsets,
    std::span<const std::vector<std::int32_t>> local_ids_per_rank,
    std::span<const std::vector<float>> local_scores_per_rank);

// Internal per-rank state backing BackboneStepBuffers and Backbone::Impl:
struct RankStepBuffers {
    Device* device = nullptr;
    int rank = 0;

    // Step inputs & metadata (device-resident, updated in run_embed_and_engram_start)
    Tensor embed_bf16;          // [max_rows, D] BF16
    Tensor positions;           // [max_rows] I32
    Tensor group_pos2;          // [max_rows] I32
    Tensor swa_write_rows;      // [max_rows] I32
    Tensor comp_write_rows1;    // [max_rows] I32
    Tensor comp_write_rows2;    // [max_rows] I32
    Tensor partner_batch_row;   // [max_rows] I32
    Tensor partner_state_slot;  // [max_rows] I32
    Tensor write_state_slot;    // [max_rows] I32
    Tensor window_idxs;         // [max_rows, W] I32
    Tensor k_len1;              // [max_rows] I32
    Tensor k_len2;              // [max_rows] I32
    Tensor k_start1;            // [max_rows] I32
    Tensor k_start2;            // [max_rows] I32
    Tensor active_tokens_dev;   // [1] I32

    // Streams & mHC mixes (deterministic ping-pong: entry writes streams_a, post-attn writes streams_b)
    Tensor streams_a;      // [max_rows, 4, D] F32
    Tensor streams_b;      // [max_rows, 4, D] F32
    Tensor hc_mixes;       // [max_rows, 24] F32
    Tensor attn_pre;       // [max_rows, 4] F32
    Tensor attn_post;      // [max_rows, 4] F32
    Tensor attn_comb;      // [max_rows, 4, 4] F32
    Tensor prev_ffn_pre;   // [max_rows, 4] F32
    Tensor prev_ffn_post;  // [max_rows, 4] F32
    Tensor prev_ffn_comb;  // [max_rows, 4, 4] F32
    Tensor hc_pre_f32;     // [max_rows, D] F32

    // Attention activations & workspaces
    Tensor attn_x;             // [max_rows, D] BF16
    Tensor attn_x_rounded;     // [max_rows, D] BF16 (FP8-rounded for wq_a & wkv)
    Tensor attn_x_f32_expand;  // [max_rows, 4, D] F32 (ratio-2 BF16->F32 widening scratch)
    Tensor attn_x_f32;         // [max_rows, D] F32 (ratio-2 compressor input)
    Tensor qr_raw;             // [max_rows, q_lora_rank] BF16
    Tensor qr;                 // [max_rows, q_lora_rank] BF16
    Tensor qr_rounded;         // [max_rows, q_lora_rank] BF16
    Tensor q_flat;             // [max_rows, n_heads_local * head_dim] BF16
    Tensor wkv_raw;            // [max_rows, head_dim] BF16
    Tensor win_kv;             // [max_rows, head_dim] BF16
    Tensor comp_kv_f32;        // [max_rows, head_dim] F32
    Tensor comp_score_f32;     // [max_rows, head_dim] F32
    Tensor comp_pooled_bf16;   // [max_rows, head_dim] BF16
    Tensor latent;             // [max_rows, head_dim] BF16
    Tensor latent_roped;       // [max_rows, head_dim] BF16
    Tensor idx_k_raw;          // [max_rows, index_head_dim] BF16
    Tensor idx_k;              // [max_rows, index_head_dim] BF16
    Tensor idx_q_flat;         // [max_rows, index_n_heads * index_head_dim] BF16
    Tensor idx_w;              // [max_rows, index_n_heads] BF16
    Tensor indexer_scores;     // [indexer_tile_rows, max_comp_cols] F32 (tiled, zero [M, 32, T])
    Tensor indexer_block_max;  // [indexer_tile_rows, max_cand_blocks] F32
    Tensor candidate_mask;     // [max_rows, max_cand_mask_words] U32
    Tensor comp_idxs;          // [max_rows, index_topk] I32
    Tensor topk_idxs_dual;     // [max_rows, W + index_topk] I32
    Tensor topk_scratch;       // [topk_scratch_bytes] U8
    Tensor sparse_attn_ws;     // [sparse_attn_ws_bytes] U8
    Tensor attn_o_3d;          // [max_rows, n_heads_local, head_dim] BF16
    Tensor attn_oa_3d;         // [max_rows, o_groups_local, o_lora_rank] BF16
    Tensor attn_partial;       // [max_rows, D] BF16
    Tensor ar_buf;             // [max_rows, D] BF16 (plain/tiled AR destination)

    // Engram buffers (allocated only if model has engram layers)
    Tensor engram_rows_pad;  // [max_rows, engram_in] BF16
    Tensor engram_kv;        // [max_rows, (hc_mult + 1) * D] BF16

    // FFN, router, shared expert, MoE, and Cold Expert buffers
    Tensor ffn_x;           // [max_rows, D] BF16
    Tensor router_picks;    // [max_rows, top_k] I32
    Tensor router_weights;  // [max_rows, top_k] F32
    Tensor local_hot_ids;   // [max_rows, top_k] I32
    Tensor cold_out_rank0;  // [max_rows, D] BF16 (allocated on every rank; per-rank cold output)
    Tensor shared_gate;     // [max_rows, shared_inter_local] BF16
    Tensor shared_up;       // [max_rows, shared_inter_local] BF16
    Tensor shared_h;        // [max_rows, shared_inter_local] BF16
    Tensor shared_out;      // [max_rows, D] BF16
    Tensor routed_out;      // [max_rows, D] BF16
    Tensor ffn_partial;     // [max_rows, D] BF16

    // FP8 activation quantization scratch (sized to max dense linear K across all FP8 layers)
    Tensor act_fp8_codes;   // [max_rows * max_fp8_k] F8_E4M3 (viewed as [R, K])
    Tensor act_fp8_scales;  // [max_rows * (max_fp8_k / 32)] U8 (viewed as [R, K / 32])

    // Head / LM head buffers
    Tensor final_norm;         // [max_rows, D] BF16
    Tensor logits_local;       // [max_logit_rows, vocab_local] BF16
    Tensor argmax_local_ids;   // [max_logit_rows] I32
    Tensor logits_peer_stage;  // [max_logit_rows, vocab_local] BF16 (rank 0, WS=4 only)

    // Workspaces
    Tensor linear_ws;  // [linear_ws_bytes] U8
    Tensor moe_ws;     // [moe_ws_bytes] U8
    KvCacheScratch kv_scratch;

    // Cross-stream sync events
    std::unique_ptr<Event> meta_ready_event;
    std::unique_ptr<Event> step_done_event;
    std::unique_ptr<Event> routing_ready_event;
    std::unique_ptr<Event> hot_ids_ready_event;
    std::unique_ptr<Event> hot_ids_consumed_event;
    std::unique_ptr<Event> peer_ready_event;
    std::unique_ptr<Event> head_ready_event;

    std::size_t total_vram_bytes = 0;
};

}  // namespace amiom::model::detail

namespace amiom::model {

struct BackboneStepBuffers::State {
    int world_size = 1;
    BackboneStepConfig config{};
    LayerTable layer_table;
    std::size_t max_comp_cols = 0;
    std::size_t max_cand_blocks = 0;
    std::size_t max_cand_mask_words = 0;
    std::size_t index_n_heads = 32;
    std::size_t index_head_dim = 128;
    std::size_t index_topk = detail::kDefaultIndexTopk;
    std::size_t candidate_block_size = detail::kDefaultCandidateBlockSize;
    std::size_t candidate_topk_blocks = detail::kDefaultCandidateTopkBlocks;
    std::size_t engram_in_dim = 0;

    std::vector<detail::RankStepBuffers> ranks;
    std::unique_ptr<ops::P2pArContext> decode_ar_ctx;
    std::unique_ptr<ops::P2pArContext> prefill_ar_ctx;

    // Persistent host staging vectors (zero heap allocs during steady-state steps)
    detail::HostStepMetadata host_meta;
    std::array<std::int32_t, 1> active_tokens_host{0};
    std::vector<std::uint16_t> embed_host_bf16;
    std::vector<float> identity_pre_mix_host;
    std::vector<std::int32_t> picks_host;
    std::vector<float> weights_host;
    std::vector<std::vector<std::int32_t>> local_hot_ids_host;
    bool step_started = false;
    bool hot_ids_uploaded = false;
    bool hot_ids_consumed = false;
    bool cold_per_rank = false;  // current hook writes every rank's cold buffer (selected by segment B key)
};

}  // namespace amiom::model

namespace amiom::model::detail {

struct BackboneImpl {
    const BackboneWeights* weights = nullptr;
    std::size_t max_rope_positions = 0;
    std::size_t index_n_heads = 32;
    std::size_t index_topk = detail::kDefaultIndexTopk;
    std::size_t candidate_block_size = detail::kDefaultCandidateBlockSize;
    std::size_t candidate_topk_blocks = detail::kDefaultCandidateTopkBlocks;

    // Per-rank precomputed RoPE tables and F32-upcast ratio-2 compressor weights.
    struct RankRuntime {
        Tensor rope_window;      // [max_rope_positions, rope_head_dim] F32 (theta=10k, no YaRN)
        Tensor rope_compressed;  // [max_rope_positions, rope_head_dim] F32 (theta=160k, YaRN)
        // Indexed by layer [n_layers]; populated only for ratio-2 KV sources (L2, L8, L14).
        std::vector<Tensor> comp_wkv_f32;
        std::vector<Tensor> comp_wgate_f32;
    };
    std::vector<RankRuntime> ranks;
    mutable std::atomic<std::uint64_t> lm_head_forward_calls{0};
};

struct BackboneAccess {
    [[nodiscard]] static const BackboneImpl& impl(const Backbone& backbone) noexcept { return *backbone.impl_; }
};

void exec_head_segment_compute(
    const BackboneImpl& impl,
    BackboneStepBuffers::State& st,
    std::uint32_t logit_start_row,
    std::uint32_t logit_row_count,
    bool compute_argmax,
    const DebugTapHook* debug = nullptr);

struct HeadEpilogueScratch {
    std::span<std::span<std::int32_t>> argmax_local_ids;     // optional [world_size][>= M] pinned staging
    std::span<std::span<std::uint16_t>> argmax_scalar_bf16;  // optional [world_size][>= 1] pinned staging
};

void exec_head_segment_epilogue(
    const BackboneImpl& impl,
    BackboneStepBuffers::State& st,
    const HeadOutputs& out,
    const DebugTapHook* debug = nullptr,
    const HeadEpilogueScratch* pinned_scratch = nullptr);

}  // namespace amiom::model::detail
