// SPDX-License-Identifier: Apache-2.0

#include "engine/vram_estimate.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_set>

#include "amiom/loader/mtp.hpp"
#include "amiom/model/layer_table.hpp"

namespace amiom::engine {

namespace {

constexpr std::uint64_t kMiB = 1ULL << 20;
constexpr std::size_t kScratchAlign = 256u;
constexpr std::size_t kMxfp4BlockElems = 32u;
constexpr std::size_t kDecodeMaxM = 16u;
constexpr std::size_t kGroupedWmmaBm = 64u;
constexpr std::size_t kGroupedTileBytes = 16u;
constexpr std::size_t kKvSliceAlignment = 16u;
constexpr std::size_t kCompactSwaRowBytes = 528u;
constexpr std::size_t kCompactCompressedKvRowBytes = 288u;
constexpr std::size_t kCompactIndexKRowBytes = 68u;
constexpr std::size_t kCastTileRows = 64u;
constexpr std::size_t kDefaultIndexTopk = 2048u;
constexpr std::size_t kDefaultCandidateBlockSize = 128u;
constexpr std::size_t kLinearWorkspaceBytes = 32ULL << 20;  // hipBLASLt workspace in StepBuffers / DsparkRingScratch
constexpr std::uint64_t kP2pArPerCtxBytes = 74ULL << 20;    // UncachedDeviceBuffer P2P AR inboxes per context (4 cards)

[[nodiscard]] std::uint64_t align_up(std::uint64_t n, std::uint64_t align) noexcept {
    if (n == 0u || align <= 1u) {
        return n;
    }
    const std::uint64_t rem = n % align;
    return rem == 0u ? n : (n + (align - rem));
}

[[nodiscard]] std::uint64_t alloc_slice(std::uint64_t& cursor, std::uint64_t bytes) noexcept {
    const std::uint64_t off = cursor;
    cursor += align_up(bytes, kScratchAlign);
    return off;
}

[[nodiscard]] bool is_ggml_quant(gguf::Type type) noexcept { return gguf::traits(type).block_elems > 1u; }

[[nodiscard]] std::uint64_t gguf_matrix_bytes(gguf::Type type, std::uint64_t rows, std::uint64_t cols) noexcept {
    const gguf::TypeTraits tr = gguf::traits(type);
    if (tr.block_elems == 0u) {
        return 0;
    }
    const std::uint64_t blocks_per_row = (cols + tr.block_elems - 1u) / tr.block_elems;
    return rows * blocks_per_row * tr.block_bytes;
}

// Per-rank byte size of a dense matrix uploaded via load_col_parallel_matrix / load_row_parallel_matrix /
// load_replicated_dense_matrix, reflecting BF16 upcast and FP8 repack rules.
[[nodiscard]] std::uint64_t dense_matrix_rank_bytes(
    gguf::Type type,
    std::uint64_t rows_local,
    std::uint64_t cols_local,
    bool row_parallel,
    bool expect_fp8_repack) noexcept {
    if (expect_fp8_repack && type == gguf::Type::BF16) {
        // FP8 codes (1 B/elem) + block scales (1 B per 32 elems).
        return rows_local * cols_local + (rows_local * cols_local + 31u) / 32u;
    }
    const gguf::TypeTraits tr = gguf::traits(type);
    const bool keep_ggml = (tr.block_elems > 1u) && (!row_parallel || (cols_local % tr.block_elems == 0u));
    if (keep_ggml) {
        return gguf_matrix_bytes(type, rows_local, cols_local);
    }
    return rows_local * cols_local * 2u;  // BF16
}

[[nodiscard]] std::uint64_t ggml_grouped_scratch_bytes(
    std::size_t max_rows, std::size_t n, std::size_t num_experts, bool include_fused_gate_up) noexcept {
    if (max_rows == 0u || n == 0u || num_experts == 0u) {
        return 0;
    }
    const std::size_t max_small = std::min(num_experts, max_rows);
    const std::size_t max_wmma = std::min(max_rows / (kDecodeMaxM + 1u), num_experts + max_rows / kGroupedWmmaBm);
    std::uint64_t cursor = 0;
    (void)alloc_slice(cursor, 2u * sizeof(std::uint32_t));
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(max_small) * kGroupedTileBytes);
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(max_wmma) * kGroupedTileBytes);
    if (include_fused_gate_up && max_wmma > 0u) {
        const std::uint64_t f32_bytes = static_cast<std::uint64_t>(max_rows) * n * sizeof(float);
        (void)alloc_slice(cursor, f32_bytes);
        (void)alloc_slice(cursor, f32_bytes);
    }
    return cursor;
}

[[nodiscard]] std::size_t resolve_index_n_heads_host(
    const GgufSet& main_gguf, const models::deepseek::ModelArgs& args) noexcept {
    const auto& meta = main_gguf.metadata();
    if (const auto info = meta.value_info("deepseek41.attention.indexer.head_count"); info && !info->array) {
        if (info->type == gguf::ValueType::UINT32) {
            return static_cast<std::size_t>(meta.get<std::uint32_t>("deepseek41.attention.indexer.head_count"));
        }
        if (info->type == gguf::ValueType::INT32) {
            return static_cast<std::size_t>(meta.get<std::int32_t>("deepseek41.attention.indexer.head_count"));
        }
    }
    if (!args.index_source_layers.empty()) {
        const std::string proj_name =
            "blk." + std::to_string(args.index_source_layers.front()) + ".indexer.proj.weight";
        if (const auto st = main_gguf.find(proj_name); st && st->info && st->info->ne.size() == 2u) {
            return static_cast<std::size_t>(st->info->ne[1]);
        }
    }
    return 32u;
}

[[nodiscard]] std::size_t resolve_engram_in_dim(
    const GgufSet& main_gguf, const models::deepseek::ModelArgs& args) noexcept {
    std::size_t engram_in = 0u;
    for (int l : args.engram_layer_ids) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto st = main_gguf.find(p + "engram_wkv.weight");
        if (!st) {
            st = main_gguf.find(p + "engram_kv.weight");
        }
        if (st && st->info && st->info->ne.size() == 2u) {
            engram_in = std::max(engram_in, static_cast<std::size_t>(st->info->ne[0]));
        }
    }
    return engram_in;
}

// Per-card BackboneStepBuffers allocation sum matching backbone.cpp BackboneStepBuffers::allocate().
[[nodiscard]] std::uint64_t estimate_step_buffers_per_card(
    const models::deepseek::ModelArgs& args,
    std::uint32_t cards,
    std::size_t max_comp_cols,
    std::size_t R,
    std::size_t R_logit,
    bool has_non_mxfp4_experts,
    std::size_t engram_in_dim,
    std::size_t index_n_heads) noexcept {
    const std::uint64_t ws = std::max<std::uint64_t>(cards, 1u);
    const std::uint64_t D = static_cast<std::uint64_t>(args.dim);
    const std::uint64_t HD = static_cast<std::uint64_t>(args.head_dim);
    const std::uint64_t Q = static_cast<std::uint64_t>(args.q_lora_rank);
    const std::uint64_t W = static_cast<std::uint64_t>(args.window_size);
    const std::uint64_t top_k = static_cast<std::uint64_t>(args.n_activated_experts);
    const std::uint64_t hc_mult = static_cast<std::uint64_t>(args.hc_mult > 0 ? args.hc_mult : 4);
    const std::uint64_t inter_full = static_cast<std::uint64_t>(args.moe_inter_dim);
    const std::uint64_t n_heads_local = static_cast<std::uint64_t>(args.n_heads) / ws;
    const std::uint64_t o_groups_local = static_cast<std::uint64_t>(args.o_groups) / ws;
    const std::uint64_t o_lora_rank = static_cast<std::uint64_t>(args.o_lora_rank);
    const std::uint64_t shared_inter_local = inter_full / ws;
    const std::uint64_t vocab_local = static_cast<std::uint64_t>(args.vocab_size) / ws;
    const std::uint64_t idx_head_dim = static_cast<std::uint64_t>(args.index_head_dim);
    const std::uint64_t index_topk =
        args.index_topk > 0 ? static_cast<std::uint64_t>(args.index_topk) : kDefaultIndexTopk;
    const std::uint64_t cand_blk = args.candidate_block_size > 0 ? static_cast<std::uint64_t>(args.candidate_block_size)
                                                                 : kDefaultCandidateBlockSize;
    const std::uint64_t max_cand_blocks = (max_comp_cols + cand_blk - 1u) / cand_blk;
    const std::uint64_t max_cand_mask_words = (max_cand_blocks + 31u) / 32u;
    const std::uint64_t tile_r = std::min<std::uint64_t>(R, 64u);
    const std::uint64_t max_fp8_k = std::max<std::uint64_t>(
        {32u, D, Q, o_groups_local * o_lora_rank, shared_inter_local, static_cast<std::uint64_t>(engram_in_dim)});

    std::uint64_t total = 0;
    // Indices & metadata.
    total += R * D * 2u;                      // embed_bf16
    total += 12u * R * 4u + R * W * 4u + 4u;  // positions, write rows, window_idxs, k_len/start, active_tokens
    // mHC streams & mixes.
    total += 2u * R * hc_mult * D * 4u;  // streams_a, streams_b
    total += R * (24u + 4u * hc_mult + 2u * hc_mult * hc_mult) * 4u;
    total += R * D * 4u;  // hc_pre_f32
    // Attention & indexer activations.
    total += 2u * R * D * 2u + R * hc_mult * D * 4u + R * D * 4u;  // attn_x, rounded, f32_expand, f32
    total += 3u * R * Q * 2u;                                      // qr_raw, qr, qr_rounded
    total += R * n_heads_local * HD * 2u;                          // q_flat
    total += 5u * R * HD * 2u + 2u * R * HD * 4u;                  // wkv/win/pooled/latent/roped + comp_kv/score
    total += 2u * R * idx_head_dim * 2u;                           // idx_k_raw, idx_k
    total += R * index_n_heads * idx_head_dim * 2u + R * index_n_heads * 2u;
    total += tile_r * max_comp_cols * 4u + tile_r * max_cand_blocks * 4u;
    total += R * (max_cand_mask_words + index_topk + W + index_topk) * 4u;
    total += R * n_heads_local * HD * 2u + R * o_groups_local * o_lora_rank * 2u + 2u * R * D * 2u;
    if (engram_in_dim > 0u) {
        total += R * engram_in_dim * 2u + R * (hc_mult + 1u) * D * 2u;
    }
    // FFN / MoE activations.
    total += R * D * 2u + 2u * R * top_k * 4u + R * top_k * 4u + R * D * 2u;
    total += 3u * R * shared_inter_local * 2u + 3u * R * D * 2u;
    const std::uint64_t R_act = std::max<std::uint64_t>(R, R_logit);
    total += R_act * max_fp8_k + R_act * (max_fp8_k / 32u);
    // Final norm & logits (worst-case rank 0 includes logits_peer_stage when cards == 4).
    total += R * D * 2u + R_logit * vocab_local * 2u + R_logit * 4u;
    if (cards == 4u) {
        total += R_logit * vocab_local * 2u;
    }
    // Workspaces: linear_ws (32 MiB for full-sized GEMMs, scaled down for tiny fixtures), sparse/topk, kv_scratch, moe.
    const std::uint64_t linear_ws = (D >= 1024u) ? kLinearWorkspaceBytes : (4ULL << 20);
    const std::uint64_t sparse_topk_ws = (D >= 1024u) ? (2ULL << 20) : (256ULL << 10);
    const std::uint64_t kv_scratch = R * (kCompactSwaRowBytes + kCompactCompressedKvRowBytes + kCompactIndexKRowBytes);
    const std::size_t pool_est = std::max<std::size_t>(1u, static_cast<std::size_t>(args.n_routed_experts) / ws);
    const std::uint64_t moe_ws = has_non_mxfp4_experts
                                     ? estimate_moe_ggml_workspace_bytes(R, top_k, D, inter_full, pool_est)
                                     : estimate_moe_mxfp4_workspace_bytes(R, top_k, D, inter_full, pool_est);
    total += linear_ws + sparse_topk_ws + kv_scratch + moe_ws;
    return total;
}

}  // namespace

std::uint64_t estimate_moe_mxfp4_workspace_bytes(
    std::size_t max_tokens, std::size_t top_k, std::size_t dim, std::size_t inter_dim, std::size_t num_experts) {
    if (max_tokens == 0u || top_k == 0u || dim == 0u || inter_dim == 0u || num_experts == 0u) {
        return 0;
    }
    const std::size_t max_picks = max_tokens * top_k;
    const std::size_t max_small = std::min(num_experts, max_picks);
    const std::size_t max_wmma = std::min(max_picks / (kDecodeMaxM + 1u), num_experts + max_picks / kGroupedWmmaBm);

    const std::size_t dim_blocks = dim / kMxfp4BlockElems;
    const std::size_t inter_blocks = inter_dim / kMxfp4BlockElems;
    const std::size_t max_act_cols = std::max(dim, inter_dim);
    const std::size_t max_act_blocks = std::max(dim_blocks, inter_blocks);

    const std::uint64_t gate_bytes =
        align_up(static_cast<std::uint64_t>(max_picks) * inter_dim * sizeof(float), kScratchAlign);
    const std::uint64_t y2_bytes = align_up(static_cast<std::uint64_t>(max_picks) * dim * sizeof(float), kScratchAlign);
    const std::uint64_t stage_bytes = std::max(2u * gate_bytes, y2_bytes);

    std::uint64_t cursor = 0;
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(num_experts) * sizeof(std::uint32_t));
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(num_experts + 1u) * sizeof(std::int32_t));
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(num_experts) * sizeof(std::uint32_t));
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(max_picks) * sizeof(std::uint32_t));
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(max_picks) * sizeof(std::int32_t));
    (void)alloc_slice(cursor, 2u * sizeof(std::uint32_t));
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(max_small) * kGroupedTileBytes);
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(max_wmma) * kGroupedTileBytes);
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(max_tokens) * dim);
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(max_tokens) * dim_blocks);
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(max_picks) * max_act_cols);
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(max_picks) * max_act_blocks);
    (void)alloc_slice(cursor, stage_bytes);
    return cursor;
}

std::uint64_t estimate_moe_ggml_workspace_bytes(
    std::size_t max_tokens,
    std::size_t top_k,
    std::size_t dim,
    std::size_t inter_dim,
    std::size_t num_experts,
    bool fused_gate_up) {
    if (max_tokens == 0u || top_k == 0u || dim == 0u || inter_dim == 0u || num_experts == 0u) {
        return 0;
    }
    const std::size_t max_picks = max_tokens * top_k;
    const std::uint64_t ws1 = ggml_grouped_scratch_bytes(max_picks, inter_dim, num_experts, fused_gate_up);
    const std::uint64_t ws2 = ggml_grouped_scratch_bytes(max_picks, dim, num_experts, false);
    const std::uint64_t sub_ws = std::max(ws1, ws2);

    const std::uint64_t gate_bytes =
        align_up(static_cast<std::uint64_t>(max_picks) * inter_dim * sizeof(float), kScratchAlign);
    const std::uint64_t gate_up_bytes = fused_gate_up ? 0u : (2u * gate_bytes);
    const std::uint64_t y2_bytes = align_up(static_cast<std::uint64_t>(max_picks) * dim * sizeof(float), kScratchAlign);
    const std::uint64_t stage_bytes = std::max(gate_up_bytes, y2_bytes);

    std::uint64_t cursor = 0;
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(num_experts) * sizeof(std::uint32_t));
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(num_experts + 1u) * sizeof(std::int32_t));
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(num_experts) * sizeof(std::uint32_t));
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(max_picks) * sizeof(std::uint32_t));
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(max_picks) * sizeof(std::int32_t));
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(max_picks) * sizeof(float));
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(max_picks) * dim * sizeof(std::uint16_t));
    (void)alloc_slice(cursor, static_cast<std::uint64_t>(max_picks) * inter_dim * sizeof(std::uint16_t));
    (void)alloc_slice(cursor, stage_bytes);
    (void)alloc_slice(cursor, sub_ws);
    return cursor;
}

std::uint64_t estimate_active_kv_vram_bytes(
    const models::deepseek::ModelArgs& args,
    std::uint32_t cards,
    int total_kv_sets,
    std::int64_t context_length,
    int chunk_tokens,
    bool compact_kv) {
    if (cards == 0u || args.n_layers <= 0 || total_kv_sets <= 0 || context_length <= 0 || chunk_tokens <= 0) {
        return 0;
    }
    const models::deepseek::LayerTable table =
        models::deepseek::LayerTable::build(args, context_length, chunk_tokens, total_kv_sets);
    const std::uint64_t head_dim = static_cast<std::uint64_t>(args.head_dim);
    const std::uint64_t index_head_dim = static_cast<std::uint64_t>(args.index_head_dim);

    const std::uint64_t swa_row_bytes = compact_kv ? kCompactSwaRowBytes : (head_dim * 2u);
    const std::uint64_t comp_row_bytes = compact_kv ? kCompactCompressedKvRowBytes : (head_dim * 2u);
    const std::uint64_t idx_row_bytes = compact_kv ? kCompactIndexKRowBytes : (index_head_dim * 2u);
    const std::uint64_t comp_state_bytes = 2u * head_dim * sizeof(float);

    const std::uint64_t swa_rows_per_layer = static_cast<std::uint64_t>(table.chunk_ring_offset() + table.ring_slots());
    const std::uint64_t swa_layer_bytes = swa_rows_per_layer * swa_row_bytes;
    std::uint64_t swa_slab = 0;
    for (int l = 0; l < args.n_layers; ++l) {
        swa_slab = align_up(swa_slab, kKvSliceAlignment) + swa_layer_bytes;
    }

    std::uint64_t comp_slab = 0;
    std::uint64_t idx_slab = 0;
    std::uint64_t state_slab = 0;
    const std::uint64_t state_slice_bytes = static_cast<std::uint64_t>(table.state_slots()) * comp_state_bytes;
    for (const models::deepseek::KvGroup& g : table.groups()) {
        if (g.ratio <= 0) {
            continue;
        }
        const std::uint64_t rows = static_cast<std::uint64_t>(g.compressed_rows);
        comp_slab = align_up(comp_slab, kKvSliceAlignment) + rows * comp_row_bytes;
        idx_slab = align_up(idx_slab, kKvSliceAlignment) + rows * idx_row_bytes;
        if (g.ratio == 2) {
            state_slab = align_up(state_slab, kKvSliceAlignment) + state_slice_bytes;
        }
    }

    const std::uint64_t per_card = align_up(swa_slab + comp_slab + idx_slab + state_slab, 2ULL << 20);
    return static_cast<std::uint64_t>(cards) * per_card;
}

std::uint64_t estimate_dense_shared_vram_bytes(
    const GgufSet& main_gguf,
    const models::deepseek::ModelArgs& args,
    std::uint32_t cards,
    std::int64_t context_length,
    int chunk_tokens,
    bool enable_fp8_repack) {
    if (cards == 0u || args.n_layers <= 0) {
        return 0;
    }
    const std::uint64_t ws = cards;
    const std::uint64_t dim = static_cast<std::uint64_t>(args.dim);
    const std::uint64_t q_lora = static_cast<std::uint64_t>(args.q_lora_rank);
    const std::uint64_t head_dim = static_cast<std::uint64_t>(args.head_dim);
    const std::uint64_t n_heads_local = static_cast<std::uint64_t>(args.n_heads) / ws;
    const std::uint64_t o_groups_local = static_cast<std::uint64_t>(args.o_groups) / ws;
    const std::uint64_t o_lora = static_cast<std::uint64_t>(args.o_lora_rank);
    const std::uint64_t wo_a_group_in = static_cast<std::uint64_t>(args.n_heads / args.o_groups) * head_dim;
    const std::uint64_t wo_b_k_local = o_groups_local * o_lora;
    const std::uint64_t shared_inter_local = static_cast<std::uint64_t>(args.moe_inter_dim) / ws;
    const std::uint64_t vocab_local = static_cast<std::uint64_t>(args.vocab_size) / ws;
    const std::uint64_t hc_mult = static_cast<std::uint64_t>(args.hc_mult > 0 ? args.hc_mult : 4);
    const std::uint64_t hc_mix_dim = hc_mult * (hc_mult + 2u);
    const std::uint64_t hc_flat_k = hc_mult * dim;
    const std::uint64_t idx_head_dim = static_cast<std::uint64_t>(args.index_head_dim);
    const std::uint64_t idx_heads = resolve_index_n_heads_host(main_gguf, args);
    const std::uint64_t n_experts = static_cast<std::uint64_t>(args.n_routed_experts);

    bool has_ggml_dense = false;
    const auto tensor_type = [&](std::string_view name, gguf::Type fallback) noexcept {
        if (const auto st = main_gguf.find(name); st && st->info) {
            if (is_ggml_quant(st->info->type)) {
                has_ggml_dense = true;
            }
            return st->info->type;
        }
        return fallback;
    };

    std::uint64_t weights_per_card = 0;
    // Output norm + TP-sharded LM head (allow_fp8_repack = false).
    weights_per_card += dim * 4u;
    weights_per_card +=
        dense_matrix_rank_bytes(tensor_type("output.weight", gguf::Type::BF16), vocab_local, dim, false, false);

    const std::unordered_set<int> kv_sources(args.kv_source_layers.begin(), args.kv_source_layers.end());
    const std::unordered_set<int> idx_sources(args.index_source_layers.begin(), args.index_source_layers.end());
    const std::unordered_set<int> engram_layers(args.engram_layer_ids.begin(), args.engram_layer_ids.end());

    for (int l = 0; l < args.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        // Replicated F32 norms + sharded attn_sink.
        weights_per_card += (dim + q_lora + head_dim + dim + n_heads_local) * 4u;
        // Replicated BF16 wq_a, wkv + sharded BF16 wo_a.
        weights_per_card += (q_lora * dim + head_dim * dim + o_groups_local * o_lora * wo_a_group_in) * 2u;
        // TP-sharded wq_b (stays BF16 on 1214 MXFP4) and wo_b (FP8-repacked on 1214 MXFP4).
        weights_per_card += dense_matrix_rank_bytes(
            tensor_type(p + "attn_q_b.weight", gguf::Type::BF16), n_heads_local * head_dim, q_lora, false, false);
        weights_per_card += dense_matrix_rank_bytes(
            tensor_type(p + "attn_output_b.weight", gguf::Type::BF16), dim, wo_b_k_local, true, enable_fp8_repack);

        if (kv_sources.contains(l)) {
            weights_per_card += (head_dim + idx_head_dim) * 4u;  // comp_norm, idx_k_norm
            weights_per_card += (head_dim * dim + idx_head_dim * head_dim) * 2u;
            if (static_cast<std::size_t>(l) < args.compress_ratios.size() &&
                args.compress_ratios[static_cast<std::size_t>(l)] > 1) {
                weights_per_card += head_dim * dim * 2u;  // comp_wgate
            }
        }
        if (idx_sources.contains(l)) {
            weights_per_card += (idx_heads * idx_head_dim * q_lora + idx_heads * dim) * 2u;
        }
        // mHC weights (replicated F32).
        weights_per_card += 2u * (hc_mix_dim * hc_flat_k + hc_mix_dim + 3u) * 4u;
        // Engram projections.
        if (engram_layers.contains(l)) {
            auto wkv_st = main_gguf.find(p + "engram_wkv.weight");
            if (!wkv_st) {
                wkv_st = main_gguf.find(p + "engram_kv.weight");
            }
            const std::uint64_t engram_in =
                (wkv_st && wkv_st->info && wkv_st->info->ne.size() == 2u) ? wkv_st->info->ne[0] : 6144u;
            const gguf::Type wkv_type = (wkv_st && wkv_st->info) ? wkv_st->info->type : gguf::Type::BF16;
            weights_per_card +=
                dense_matrix_rank_bytes(wkv_type, (hc_mult + 1u) * dim, engram_in, false, enable_fp8_repack);
            const gguf::Type q_type = tensor_type(p + "engram_q.weight", gguf::Type::F32);
            const gguf::Type k_type = tensor_type(p + "engram_k.weight", gguf::Type::F32);
            weights_per_card += hc_mult * dim * (q_type == gguf::Type::F32 ? 4u : 2u);
            weights_per_card += hc_mult * dim * (k_type == gguf::Type::F32 ? 4u : 2u);
        }
        // Router + shared experts.
        const gguf::Type gate_type = tensor_type(p + "ffn_gate_inp.weight", gguf::Type::BF16);
        weights_per_card += n_experts * dim * (gate_type == gguf::Type::F32 ? 4u : 2u);
        weights_per_card += n_experts * 4u;
        weights_per_card += dense_matrix_rank_bytes(
            tensor_type(p + "ffn_gate_shexp.weight", gguf::Type::BF16),
            shared_inter_local,
            dim,
            false,
            enable_fp8_repack);
        weights_per_card += dense_matrix_rank_bytes(
            tensor_type(p + "ffn_up_shexp.weight", gguf::Type::BF16),
            shared_inter_local,
            dim,
            false,
            enable_fp8_repack);
        weights_per_card += dense_matrix_rank_bytes(
            tensor_type(p + "ffn_down_shexp.weight", gguf::Type::BF16),
            dim,
            shared_inter_local,
            true,
            enable_fp8_repack);
    }

    // HIP allocator granularity across ~700 per-layer DeviceBuffers (~8% measured on BF16/FP8 1214 MXFP4;
    // ~11-12% measured on mixed GGML-quantized UD-IQ3_XXS due to heterogeneous quant slab sizes).
    const std::uint64_t gran_pct = has_ggml_dense ? 12u : 8u;
    const std::uint64_t weights_with_granularity = weights_per_card + (weights_per_card * gran_pct) / 100u;

    // Backbone runtime tables: RoPE window + compressed + ratio-2 compressor F32 copies.
    std::uint64_t backbone_per_card = 2u * static_cast<std::uint64_t>(std::max<std::int64_t>(context_length, 1)) *
                                      static_cast<std::uint64_t>(std::max(args.rope_head_dim, 0)) * sizeof(float);
    for (int l : args.kv_source_layers) {
        if (l >= 0 && static_cast<std::size_t>(l) < args.compress_ratios.size() &&
            args.compress_ratios[static_cast<std::size_t>(l)] > 1) {
            backbone_per_card += 2u * head_dim * dim * sizeof(float);
        }
    }

    // EngramStreamer staging: 4 x max(chunk_tokens, 64) x engram_in_dim x 2 B per card.
    std::uint64_t engram_per_card = 0;
    if (!args.engram_layer_ids.empty()) {
        const std::size_t engram_in = resolve_engram_in_dim(main_gguf, args);
        const std::uint64_t rows = static_cast<std::uint64_t>(std::max(chunk_tokens, 64));
        engram_per_card = 4u * rows * (engram_in > 0u ? engram_in : 6144u) * sizeof(std::uint16_t);
    }

    const std::uint64_t per_card = align_up(weights_with_granularity + backbone_per_card + engram_per_card, kMiB);
    return ws * per_card;
}

std::uint64_t estimate_drafter_vram_bytes(
    const DsparkGatingConfig& dspark_cfg,
    const GgufSet& main_gguf,
    const gguf::Reader* standalone_reader,
    const models::deepseek::ModelArgs& args,
    std::uint32_t cards,
    int total_kv_sets,
    bool compact_kv,
    int decode_max_rows,
    bool /*enable_fp8_repack*/) {
    if (cards == 0u || dspark_cfg.mode == DsparkMode::Off) {
        return 0;
    }
    const bool is_standalone = (dspark_cfg.mode == DsparkMode::Standalone);
    if (is_standalone && standalone_reader == nullptr) {
        return 0;
    }

    const MtpMetadata meta = is_standalone ? inspect_mtp(*standalone_reader) : inspect_mtp(main_gguf);
    if (!meta.present || meta.num_stages == 0u) {
        return 0;
    }

    const auto find_info = [&](std::string_view name) -> const gguf::TensorInfo* {
        if (is_standalone) {
            return standalone_reader->find(name);
        }
        if (const auto st = main_gguf.find(name); st && st->info) {
            return st->info;
        }
        return nullptr;
    };
    const auto tensor_type = [&](std::string_view name, gguf::Type fallback) noexcept {
        if (const auto* info = find_info(name); info != nullptr) {
            return info->type;
        }
        return fallback;
    };

    const std::uint64_t ws = cards;
    const std::uint64_t dim = static_cast<std::uint64_t>(args.dim);
    const std::uint64_t q_lora = static_cast<std::uint64_t>(args.q_lora_rank);
    const std::uint64_t head_dim = static_cast<std::uint64_t>(args.head_dim);
    const std::uint64_t n_heads_local = static_cast<std::uint64_t>(args.n_heads) / ws;
    const std::uint64_t o_groups_local = static_cast<std::uint64_t>(args.o_groups) / ws;
    const std::uint64_t o_lora = static_cast<std::uint64_t>(args.o_lora_rank);
    const std::uint64_t wo_a_group_in = static_cast<std::uint64_t>(args.n_heads / args.o_groups) * head_dim;
    const std::uint64_t wo_b_k_local = o_groups_local * o_lora;
    const std::uint64_t shared_inter_local = static_cast<std::uint64_t>(args.moe_inter_dim) / ws;
    const std::uint64_t vocab = static_cast<std::uint64_t>(args.vocab_size);
    const std::uint64_t vocab_local = vocab / ws;
    const std::uint64_t markov_rank = static_cast<std::uint64_t>(meta.markov_rank);
    const std::uint64_t experts = static_cast<std::uint64_t>(meta.expert_count);
    const std::uint64_t hc_mult = 4u;
    const std::uint64_t hc_mix_dim = hc_mult * (hc_mult + 2u);
    const std::uint64_t hc_flat_k = hc_mult * dim;

    const std::string gp = is_standalone ? "dflash." : "mtp.";
    std::uint64_t weights_per_card = 0;
    // Global tensors: main_proj (BF16), main_norm (F32), output_norm (F32), conf_proj (F32),
    // markov_w1 (replicated BF16), markov_w2 (col-parallel).
    weights_per_card += dim * (3u * dim) * 2u;
    weights_per_card += (2u * dim + dim + markov_rank) * 4u;
    weights_per_card += vocab * markov_rank * 2u;
    weights_per_card += dense_matrix_rank_bytes(
        tensor_type(gp + "markov_w2.weight", gguf::Type::BF16), vocab_local, markov_rank, false, false);

    // Per-stage dense/attn/shared + EP-sharded routed experts.
    for (std::uint32_t s = 0; s < meta.num_stages; ++s) {
        std::string sp =
            (s < meta.stages.size() && !meta.stages[s].tensor_prefix.empty())
                ? meta.stages[s].tensor_prefix
                : (is_standalone ? ("blk." + std::to_string(s) + ".") : ("mtp." + std::to_string(s) + "."));
        if (!sp.empty() && sp.back() != '.') {
            sp.push_back('.');
        }
        weights_per_card += (dim + q_lora + head_dim + n_heads_local + dim + experts * dim + experts) * 4u;
        weights_per_card += 2u * (hc_mix_dim * hc_flat_k + hc_mix_dim + 3u) * 4u;
        // Replicated BF16 wq_a, wkv + sharded BF16 wo_a.
        weights_per_card += (q_lora * dim + head_dim * dim + o_groups_local * o_lora * wo_a_group_in) * 2u;
        // TP-sharded wq_b, wo_b, shared_w1/w3/w2.
        weights_per_card += dense_matrix_rank_bytes(
            tensor_type(sp + "attn_q_b.weight", gguf::Type::BF16), n_heads_local * head_dim, q_lora, false, false);
        weights_per_card += dense_matrix_rank_bytes(
            tensor_type(sp + "attn_output_b.weight", gguf::Type::BF16), dim, wo_b_k_local, true, false);
        weights_per_card += dense_matrix_rank_bytes(
            tensor_type(sp + "ffn_gate_shexp.weight", gguf::Type::BF16), shared_inter_local, dim, false, false);
        weights_per_card += dense_matrix_rank_bytes(
            tensor_type(sp + "ffn_up_shexp.weight", gguf::Type::BF16), shared_inter_local, dim, false, false);
        weights_per_card += dense_matrix_rank_bytes(
            tensor_type(sp + "ffn_down_shexp.weight", gguf::Type::BF16), dim, shared_inter_local, true, false);

        // EP-sharded routed experts (100% resident across cards).
        const std::array<std::string_view, 3> exp_names = {
            "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
        for (const std::string_view en : exp_names) {
            if (const auto* info = find_info(sp + std::string(en)); info != nullptr) {
                weights_per_card += info->size / ws;
            }
        }
    }
    weights_per_card += (weights_per_card * 2u) / 100u;  // HIP allocator granularity (~1.5% measured)

    // DsparkRingPool + DsparkRingScratch + worst-case rank-0 taps.
    const std::uint64_t ring_row_bytes = compact_kv ? kCompactSwaRowBytes : (head_dim * 2u);
    const std::uint64_t ring_cap =
        static_cast<std::uint64_t>(args.window_size) + static_cast<std::uint64_t>(meta.block_size);
    const std::uint64_t ring_pool_bytes = static_cast<std::uint64_t>(meta.num_stages) *
                                          static_cast<std::uint64_t>(std::max(total_kv_sets, 1)) * ring_cap *
                                          ring_row_bytes;
    const std::uint64_t max_ring_rows = static_cast<std::uint64_t>(std::max(128, decode_max_rows));
    const std::uint64_t ring_scratch_bytes =
        max_ring_rows * (3u * dim * 2u + 2u * dim * 2u + 3u * head_dim * 2u + kCompactSwaRowBytes +
                         static_cast<std::uint64_t>(args.rope_head_dim) * 4u + 8u) +
        ((dim >= 1024u) ? kLinearWorkspaceBytes : (4ULL << 20));
    const std::uint64_t r0_taps_bytes =
        (128u + static_cast<std::uint64_t>(std::max(decode_max_rows, 1))) * 3u * dim * 2u;

    // DsparkDrafter scratch + logits + uncached P2P AR (worst-case rank 0: ~176 MiB measured on 1214 TP4).
    const std::uint64_t drafter_rows = 16u * static_cast<std::uint64_t>(std::max<std::uint32_t>(meta.block_size, 5u));
    const std::uint64_t drafter_bufs =
        drafter_rows * (12u * dim * 2u + 2u * hc_mult * dim * 4u + vocab_local * 2u * (cards == 4u ? 2u : 1u)) +
        ((dim >= 1024u) ? (kLinearWorkspaceBytes + (32ULL << 20)) : (8ULL << 20)) +
        ((cards == 4u) ? (34ULL << 20) : 0u);  // uncached P2P AR + HIP granularity

    const std::uint64_t per_card =
        align_up(weights_per_card + ring_pool_bytes + ring_scratch_bytes + r0_taps_bytes + drafter_bufs, 64ULL << 10);
    return ws * per_card;
}

std::uint64_t estimate_graphs_per_card_bytes(
    const models::deepseek::ModelArgs& args,
    std::uint32_t cards,
    std::int64_t context_length,
    int total_kv_sets,
    int chunk_tokens,
    int decode_max_rows,
    bool has_non_mxfp4_experts,
    std::uint64_t max_expert_slot_bytes,
    bool drafter_on,
    std::size_t engram_in_dim) {
    if (cards == 0u || args.n_layers <= 0 || chunk_tokens <= 0 || decode_max_rows <= 0) {
        return 0;
    }
    const models::deepseek::LayerTable table = models::deepseek::LayerTable::build(
        args, std::max<std::int64_t>(context_length, 1), chunk_tokens, std::max(total_kv_sets, 1));
    std::size_t max_comp_cols = 1u;
    for (const models::deepseek::KvGroup& g : table.groups()) {
        if (g.ratio > 0 && g.stride > 0) {
            max_comp_cols = std::max(max_comp_cols, static_cast<std::size_t>(g.stride));
        }
    }
    const std::size_t idx_heads = 32u;
    const std::size_t R_pre = static_cast<std::size_t>(chunk_tokens);
    const std::size_t R_dec = static_cast<std::size_t>(decode_max_rows);

    const std::uint64_t dec_bufs = estimate_step_buffers_per_card(
        args, cards, max_comp_cols, R_dec, R_dec, has_non_mxfp4_experts, engram_in_dim, idx_heads);
    const std::uint64_t pre_bufs = estimate_step_buffers_per_card(
        args, cards, max_comp_cols, R_pre, 1u, has_non_mxfp4_experts, engram_in_dim, idx_heads);
    const std::uint64_t p2p_ar = (cards == 4u) ? (2u * kP2pArPerCtxBytes) : 0u;
    const std::uint64_t graph_granularity = std::min<std::uint64_t>(116ULL << 20, (dec_bufs + pre_bufs) / 8u);

    // HybridColdExpertHook: DoubleBufferedPrefillH2d (2 stages at R_pre) + DecodeRank (2 staging slots at R_dec).
    const std::uint64_t D = static_cast<std::uint64_t>(args.dim);
    const std::uint64_t top_k = static_cast<std::uint64_t>(args.n_activated_experts);
    const std::uint64_t inter = static_cast<std::uint64_t>(args.moe_inter_dim);
    const std::uint64_t cast_rows_pre = std::min<std::uint64_t>(R_pre, kCastTileRows);
    const std::uint64_t cast_rows_dec = std::min<std::uint64_t>(R_dec, kCastTileRows);
    const std::uint64_t hook_moe_ws_pre = has_non_mxfp4_experts
                                              ? estimate_moe_ggml_workspace_bytes(R_pre, top_k, D, inter, 1u)
                                              : estimate_moe_mxfp4_workspace_bytes(R_pre, top_k, D, inter, 1u);
    const std::uint64_t hook_moe_ws_dec = has_non_mxfp4_experts
                                              ? estimate_moe_ggml_workspace_bytes(R_dec, top_k, D, inter, 2u)
                                              : estimate_moe_mxfp4_workspace_bytes(R_dec, top_k, D, inter, 2u);
    const std::uint64_t hook_raw = 2u * (R_pre + R_dec) * D * sizeof(float) +                  // prefill + decode accum
                                   (cast_rows_pre + cast_rows_dec) * 4u * D * sizeof(float) +  // cast_expand
                                   hook_moe_ws_pre + hook_moe_ws_dec +                         // prefill/decode scratch
                                   4u * max_expert_slot_bytes +                                // 2 prefill + 2 decode
                                   (2u * R_pre + R_dec) * top_k * (sizeof(std::int32_t) + sizeof(float));
    const std::uint64_t hook_granularity = std::min<std::uint64_t>(10ULL << 20, hook_raw / 10u);

    const std::uint64_t multi_session_extra = (!drafter_on && D >= 1024u) ? (12ULL << 20) : 0u;
    // Mixed GGML-quant ExpertSlotTable pools incur higher HIP allocator rounding than uniform MXFP4 pools.
    const std::uint64_t ggml_pool_granularity = (has_non_mxfp4_experts && D >= 1024u) ? (40ULL << 20) : 0u;
    return align_up(
        dec_bufs + pre_bufs + p2p_ar + graph_granularity + hook_raw + hook_granularity + multi_session_extra +
            ggml_pool_granularity,
        kMiB);
}

VramModel estimate_vram_model(const VramEstimateInputs& in) {
    VramModel vm{};
    vm.cards = in.cards;
    vm.card_usable = kR9700PhysicalVramBytes;
    vm.dense_shared = estimate_dense_shared_vram_bytes(
        in.main_gguf, in.args, in.cards, in.context_length, in.chunk_tokens, in.enable_fp8_repack);
    vm.drafter = estimate_drafter_vram_bytes(
        in.dspark_cfg,
        in.main_gguf,
        in.standalone_drafter,
        in.args,
        in.cards,
        in.total_kv_sets,
        in.compact_kv,
        in.decode_max_rows,
        in.enable_fp8_repack);
    vm.active_kv = estimate_active_kv_vram_bytes(
        in.args, in.cards, in.total_kv_sets, in.context_length, in.chunk_tokens, in.compact_kv);
    const std::size_t engram_in_dim = resolve_engram_in_dim(in.main_gguf, in.args);
    vm.graphs_per_card = estimate_graphs_per_card_bytes(
        in.args,
        in.cards,
        in.context_length,
        in.total_kv_sets,
        in.chunk_tokens,
        in.decode_max_rows,
        in.has_non_mxfp4_experts,
        in.max_expert_slot_bytes,
        vm.drafter > 0,
        engram_in_dim);
    vm.runtime_per_card = kVramRuntimePerCardBytes;
    return vm;
}

}  // namespace amiom::engine
