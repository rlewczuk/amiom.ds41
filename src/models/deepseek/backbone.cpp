// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/backbone.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/error.hpp"
#include "amiom/ops/argmax.hpp"
#include "amiom/ops/linear.hpp"
#include "amiom/ops/mhc.hpp"
#include "amiom/ops/moe_ggml_quants.hpp"
#include "amiom/ops/moe_mxfp4.hpp"
#include "amiom/ops/rmsnorm.hpp"
#include "amiom/ops/rope.hpp"
#include "amiom/ops/sparse_attn.hpp"
#include "amiom/ops/stream_mean.hpp"
#include "amiom/ops/topk.hpp"
#include "models/deepseek/layer_exec.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::model::detail {

namespace {

[[nodiscard]] bool is_engram_layer(const ModelArgs& args, int layer) noexcept {
    return std::find(args.engram_layer_ids.begin(), args.engram_layer_ids.end(), layer) != args.engram_layer_ids.end();
}

[[nodiscard]] std::int64_t find_ratio_stride(const LayerTable& table, int ratio) noexcept {
    for (const KvGroup& g : table.groups()) {
        if (g.ratio == ratio) {
            return g.stride;
        }
    }
    return 0;
}

[[nodiscard]] std::vector<SwaRingCopySpan> plan_swa_ring_copies(
    std::int64_t q_begin,
    std::int64_t q_end,
    std::int64_t src_base,
    std::int64_t src_slots,
    std::int64_t dst_base,
    std::int64_t dst_slots) {
    std::vector<SwaRingCopySpan> spans;
    std::int64_t q = q_begin;
    while (q < q_end) {
        const std::int64_t src_slot = q % src_slots;
        const std::int64_t dst_slot = q % dst_slots;
        const std::int64_t run = std::min({q_end - q, src_slots - src_slot, dst_slots - dst_slot});
        spans.push_back(
            SwaRingCopySpan{
                .src_row = src_base + src_slot,
                .dst_row = dst_base + dst_slot,
                .row_count = run,
            });
        q += run;
    }
    return spans;
}

}  // namespace

bool ar_payload_fits_bytes(std::size_t rows, std::size_t dim, std::size_t max_bytes) noexcept {
    if (rows == 0u) {
        return true;
    }
    if (dim == 0u || dim > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t)) {
        return false;
    }
    const std::size_t row_bytes = dim * sizeof(std::uint16_t);
    return rows <= max_bytes / row_bytes && rows * row_bytes <= max_bytes;
}

LayerArScheduleEntry select_layer_ar_modes(
    const ModelArgs& args,
    int layer,
    int world_size,
    std::size_t rows,
    std::size_t decode_ar_max_bytes,
    bool debug_active) {
    if (world_size != 1 && world_size != 4) {
        throw std::invalid_argument(
            "select_layer_ar_modes: world_size must be 1 or 4, got " + std::to_string(world_size));
    }
    if (args.n_layers <= 0 || args.dim <= 0) {
        throw std::invalid_argument("select_layer_ar_modes: ModelArgs n_layers and dim must be positive");
    }
    if (layer < 0 || layer >= args.n_layers) {
        throw std::out_of_range(
            "select_layer_ar_modes: layer " + std::to_string(layer) + " outside [0, " + std::to_string(args.n_layers) +
            ")");
    }
    if (decode_ar_max_bytes == 0u) {
        throw std::invalid_argument("select_layer_ar_modes: decode_ar_max_bytes must be positive");
    }

    const bool fits_decode = ar_payload_fits_bytes(rows, static_cast<std::size_t>(args.dim), decode_ar_max_bytes);
    const bool engram = is_engram_layer(args, layer);
    ArMode entry = ArMode::None;
    ArMode post_attn = ArMode::None;

    if (world_size == 4) {
        if (layer > 0) {
            if (!fits_decode) {
                entry = ArMode::TiledPrefill;
            } else if (engram || debug_active) {
                entry = ArMode::PlainDecode;
            } else {
                entry = ArMode::FusedDecode;
            }
        }
        if (!fits_decode) {
            post_attn = ArMode::TiledPrefill;
        } else if (debug_active) {
            post_attn = ArMode::PlainDecode;
        } else {
            post_attn = ArMode::FusedDecode;
        }
    }

    return LayerArScheduleEntry{
        .layer = layer,
        .entry_ar = entry,
        .post_attn_ar = post_attn,
        .has_engram = engram,
    };
}

ArMode select_head_ar_mode(const ModelArgs& args, int world_size, std::size_t rows, std::size_t decode_ar_max_bytes) {
    if (world_size != 1 && world_size != 4) {
        throw std::invalid_argument(
            "select_head_ar_mode: world_size must be 1 or 4, got " + std::to_string(world_size));
    }
    if (args.n_layers <= 0 || args.dim <= 0) {
        throw std::invalid_argument("select_head_ar_mode: ModelArgs n_layers and dim must be positive");
    }
    if (decode_ar_max_bytes == 0u) {
        throw std::invalid_argument("select_head_ar_mode: decode_ar_max_bytes must be positive");
    }
    if (world_size != 4) {
        return ArMode::None;
    }
    const bool fits_decode = ar_payload_fits_bytes(rows, static_cast<std::size_t>(args.dim), decode_ar_max_bytes);
    return fits_decode ? ArMode::PlainDecode : ArMode::TiledPrefill;
}

DecodeArSchedule plan_decode_ar_schedule(
    const ModelArgs& args, int world_size, std::size_t rows, std::size_t decode_ar_max_bytes, bool debug_active) {
    if (world_size != 1 && world_size != 4) {
        throw std::invalid_argument(
            "plan_decode_ar_schedule: world_size must be 1 or 4, got " + std::to_string(world_size));
    }
    if (args.n_layers <= 0 || args.dim <= 0) {
        throw std::invalid_argument("plan_decode_ar_schedule: ModelArgs n_layers and dim must be positive");
    }
    if (decode_ar_max_bytes == 0u) {
        throw std::invalid_argument("plan_decode_ar_schedule: decode_ar_max_bytes must be positive");
    }

    DecodeArSchedule sched;
    sched.layers.reserve(static_cast<std::size_t>(args.n_layers));

    auto record_mode = [&](ArMode mode) {
        if (mode == ArMode::FusedDecode) {
            ++sched.fused_count;
        } else if (mode == ArMode::PlainDecode) {
            ++sched.plain_count;
        }
    };

    for (int layer = 0; layer < args.n_layers; ++layer) {
        const LayerArScheduleEntry entry =
            select_layer_ar_modes(args, layer, world_size, rows, decode_ar_max_bytes, debug_active);
        record_mode(entry.entry_ar);
        record_mode(entry.post_attn_ar);
        sched.layers.push_back(entry);
    }

    sched.head_ar = select_head_ar_mode(args, world_size, rows, decode_ar_max_bytes);
    record_mode(sched.head_ar);
    return sched;
}

std::vector<ArRowSlice> plan_p2p_ar_slices(std::size_t rows, std::size_t dim, std::size_t max_payload_bytes) {
    if (dim == 0u) {
        throw std::invalid_argument("plan_p2p_ar_slices: dim must be positive");
    }
    const std::size_t row_bytes = dim * sizeof(std::uint16_t);
    if (max_payload_bytes < row_bytes) {
        throw std::invalid_argument(
            "plan_p2p_ar_slices: max_payload_bytes (" + std::to_string(max_payload_bytes) +
            ") is smaller than one BF16 row (" + std::to_string(row_bytes) + " B)");
    }
    if (rows == 0u) {
        return {};
    }

    const std::size_t max_rows_per_slice = max_payload_bytes / row_bytes;
    std::vector<ArRowSlice> slices;
    slices.reserve((rows + max_rows_per_slice - 1u) / max_rows_per_slice);

    std::size_t row_off = 0u;
    while (row_off < rows) {
        const std::size_t count = std::min(max_rows_per_slice, rows - row_off);
        slices.push_back(
            ArRowSlice{
                .row_offset = row_off,
                .row_count = count,
                .byte_offset = row_off * row_bytes,
                .byte_size = count * row_bytes,
            });
        row_off += count;
    }
    return slices;
}

LayerSegmentPlan plan_layer_segments(const LayerTable& table, int layer, bool kv_only_for_ced, bool has_tap_config) {
    if (layer < 0 || layer >= table.num_layers()) {
        throw std::out_of_range(
            "plan_layer_segments: layer " + std::to_string(layer) + " outside [0, " +
            std::to_string(table.num_layers()) + ")");
    }

    const ModelArgs& args = table.args();
    const auto& info = table[layer];
    if (kv_only_for_ced && layer != args.candidate_source_layer) {
        throw std::invalid_argument(
            "plan_layer_segments: kv_only_for_ced is only valid on candidate_source_layer (" +
            std::to_string(args.candidate_source_layer) + "), got layer " + std::to_string(layer));
    }

    const bool has_engram = is_engram_layer(args, layer);
    const bool in_tap_range = (layer >= kL37TapFirstLayer && layer <= kL37TapLastLayer);
    const bool capture_tap = has_tap_config && in_tap_range;
    const std::size_t tap_col_off =
        capture_tap ? tap_col_offset_for_layer(layer, static_cast<std::size_t>(args.dim)) : 0u;

    if (kv_only_for_ced) {
        return LayerSegmentPlan{
            .layer = layer,
            .kv_only_for_ced = true,
            .runs_incoming_ar_and_norm = true,
            .runs_engram = has_engram,
            .captures_l37_39_tap = capture_tap,
            .tap_col_offset = tap_col_off,
            .runs_swa_write = false,
            .runs_compressor = info.owns_kv,
            .runs_global_kv_write = info.owns_kv,
            .runs_index_k_write = info.owns_kv,
            .runs_indexer = false,
            .runs_candidates_compute = false,
            .runs_candidates_apply = false,
            .runs_attention = false,
            .runs_post_attn_ar = false,
            .runs_router = false,
            .runs_routing_and_cold = false,
            .runs_segment_b = false,
        };
    }

    return LayerSegmentPlan{
        .layer = layer,
        .kv_only_for_ced = false,
        .runs_incoming_ar_and_norm = true,
        .runs_engram = has_engram,
        .captures_l37_39_tap = capture_tap,
        .tap_col_offset = tap_col_off,
        .runs_swa_write = true,
        .runs_compressor = info.owns_kv,
        .runs_global_kv_write = info.owns_kv,
        .runs_index_k_write = info.owns_kv,
        .runs_indexer = info.computes_topk,
        .runs_candidates_compute = (info.candidates == models::deepseek::Candidates::computes),
        .runs_candidates_apply = (info.candidates == models::deepseek::Candidates::applies),
        .runs_attention = true,
        .runs_post_attn_ar = true,
        .runs_router = true,
        .runs_routing_and_cold = true,
        .runs_segment_b = true,
    };
}

void remap_local_hot_into(
    const ExpertSlotTable& slots,
    int layer,
    int active_rows,
    int bucket_rows,
    int top_k,
    std::span<const std::int32_t> picks_host,
    std::span<std::span<std::int32_t>> local_hot_ids_out,
    std::vector<std::int32_t>& unique_cold_out) {
    if (slots.world_size != 1 && slots.world_size != 4) {
        throw std::invalid_argument("remap_local_hot_into: unsupported world_size " + std::to_string(slots.world_size));
    }
    if (layer < 0 || layer >= slots.num_layers) {
        throw std::out_of_range(
            "remap_local_hot_into: layer " + std::to_string(layer) + " outside [0, " +
            std::to_string(slots.num_layers) + ")");
    }
    if (active_rows < 0 || bucket_rows < active_rows || top_k < 1) {
        throw std::invalid_argument(
            "remap_local_hot_into: invalid active_rows/bucket_rows/top_k (" + std::to_string(active_rows) + "/" +
            std::to_string(bucket_rows) + "/" + std::to_string(top_k) + ")");
    }
    const std::size_t total_entries = static_cast<std::size_t>(bucket_rows) * static_cast<std::size_t>(top_k);
    if (picks_host.size() < total_entries) {
        throw std::invalid_argument("remap_local_hot_into: picks_host smaller than bucket_rows * top_k");
    }
    if (local_hot_ids_out.size() != static_cast<std::size_t>(slots.world_size)) {
        throw std::invalid_argument("remap_local_hot_into: local_hot_ids_out size must equal world_size");
    }
    for (int r = 0; r < slots.world_size; ++r) {
        auto out = local_hot_ids_out[static_cast<std::size_t>(r)];
        if (out.size() < total_entries) {
            throw std::invalid_argument("remap_local_hot_into: rank output span smaller than bucket_rows * top_k");
        }
        std::fill_n(out.data(), total_entries, -1);
    }

    unique_cold_out.clear();
    const std::size_t live_entries = static_cast<std::size_t>(active_rows) * static_cast<std::size_t>(top_k);
    for (std::size_t idx = 0u; idx < live_entries; ++idx) {
        const std::int32_t eid = picks_host[idx];
        if (eid < 0) {
            continue;
        }
        const ExpertSlot slot = slots.lookup(layer, eid);
        if (slot.rank >= 0) {
            if (slot.rank >= slots.world_size) {
                throw std::out_of_range("remap_local_hot_into: ExpertSlot rank out of range");
            }
            local_hot_ids_out[static_cast<std::size_t>(slot.rank)][idx] = slot.slot;
        } else {
            unique_cold_out.push_back(eid);
        }
    }

    std::sort(unique_cold_out.begin(), unique_cold_out.end());
    unique_cold_out.erase(std::unique(unique_cold_out.begin(), unique_cold_out.end()), unique_cold_out.end());
}

LocalHotRemapResult remap_local_hot_and_find_cold(
    const ExpertSlotTable& slots,
    int layer,
    int active_rows,
    int bucket_rows,
    int top_k,
    std::span<const std::int32_t> picks_host) {
    LocalHotRemapResult res;
    if (slots.world_size != 1 && slots.world_size != 4) {
        throw std::invalid_argument(
            "remap_local_hot_and_find_cold: unsupported world_size " + std::to_string(slots.world_size));
    }
    if (bucket_rows < 0 || top_k < 1) {
        throw std::invalid_argument("remap_local_hot_and_find_cold: invalid bucket_rows or top_k");
    }
    const std::size_t total_entries = static_cast<std::size_t>(bucket_rows) * static_cast<std::size_t>(top_k);
    res.local_hot_ids.resize(static_cast<std::size_t>(slots.world_size));
    std::vector<std::span<std::int32_t>> spans(static_cast<std::size_t>(slots.world_size));
    for (int r = 0; r < slots.world_size; ++r) {
        res.local_hot_ids[static_cast<std::size_t>(r)].assign(total_entries, -1);
        spans[static_cast<std::size_t>(r)] = res.local_hot_ids[static_cast<std::size_t>(r)];
    }
    remap_local_hot_into(slots, layer, active_rows, bucket_rows, top_k, picks_host, spans, res.unique_cold_experts);
    return res;
}

HostStepMetadata build_host_step_metadata(
    const LayerTable& table, const StepInputs& inputs, std::size_t indexer_tile_rows) {
    const int active_rows = static_cast<int>(inputs.token_ids.size());
    if (active_rows <= 0) {
        throw std::invalid_argument("build_host_step_metadata: token_ids must be non-empty");
    }
    const int bucket_rows = (inputs.bucket_rows == 0) ? active_rows : inputs.bucket_rows;
    if (bucket_rows < active_rows) {
        throw std::invalid_argument(
            "build_host_step_metadata: bucket_rows (" + std::to_string(bucket_rows) + ") < active_rows (" +
            std::to_string(active_rows) + ")");
    }
    if (indexer_tile_rows == 0u) {
        throw std::invalid_argument("build_host_step_metadata: indexer_tile_rows must be positive");
    }
    if (!inputs.session_ids.empty() && static_cast<int>(inputs.session_ids.size()) != active_rows) {
        throw std::invalid_argument("build_host_step_metadata: session_ids size must match token_ids size");
    }
    if (!inputs.positions.empty() && static_cast<int>(inputs.positions.size()) != active_rows) {
        throw std::invalid_argument("build_host_step_metadata: positions size must match token_ids size");
    }

    const int window = table.args().window_size;
    const int max_sessions = table.sessions();
    const std::int64_t stride1 = find_ratio_stride(table, 1);
    const std::int64_t stride2 = find_ratio_stride(table, 2);
    const std::size_t R = static_cast<std::size_t>(bucket_rows);

    HostStepMetadata m;
    m.active_rows = active_rows;
    m.bucket_rows = bucket_rows;
    m.window_size = window;
    m.prompt_tokens = inputs.prompt_tokens;
    m.positions.assign(R, -1);
    m.group_pos2.assign(R, -1);
    m.swa_write_rows.assign(R, -1);
    m.comp_write_rows1.assign(R, -1);
    m.comp_write_rows2.assign(R, -1);
    m.partner_batch_row.assign(R, -1);
    m.partner_state_slot.assign(R, -1);
    m.write_state_slot.assign(R, -1);
    m.window_idxs.assign(R * static_cast<std::size_t>(window), -1);
    m.k_len1.assign(R, 0);
    m.k_len2.assign(R, 0);
    m.k_start1.assign(R, 0);
    m.k_start2.assign(R, 0);
    m.session_ids.resize(static_cast<std::size_t>(active_rows), 0);

    bool all_same_session = true;
    std::int32_t first_session = 0;
    std::vector<int> session_row_totals(static_cast<std::size_t>(max_sessions), 0);
    int max_rows_per_session = 0;
    for (int i = 0; i < active_rows; ++i) {
        const std::int32_t s = inputs.session_ids.empty() ? 0 : inputs.session_ids[static_cast<std::size_t>(i)];
        if (s < 0 || s >= max_sessions) {
            throw std::invalid_argument(
                "build_host_step_metadata: session_id " + std::to_string(s) + " outside [0, " +
                std::to_string(max_sessions) + ")");
        }
        m.session_ids[static_cast<std::size_t>(i)] = s;
        max_rows_per_session = std::max(max_rows_per_session, ++session_row_totals[static_cast<std::size_t>(s)]);
        if (i == 0) {
            first_session = s;
        } else if (s != first_session) {
            all_same_session = false;
        }
    }

    const bool use_chunk_ring = (max_sessions > 1) && (max_rows_per_session > 32);
    if (use_chunk_ring && !all_same_session) {
        throw std::invalid_argument(
            "build_host_step_metadata: multi-session chunk step (>32 rows) must belong to a single session");
    }
    m.use_chunk_ring = use_chunk_ring;
    // Prefill chunks commit every row, so only the trailing even row per Session needs its carry saved; clearing the
    // write slot of every in-batch partner keeps one writer per carry slot even for chunks far larger than the 32-slot
    // carry ring. Decode Verify Windows keep every even write for partial-acceptance rollback and enforce distinct
    // carry slots within the batch.
    const bool prefill_batch = inputs.prompt_tokens > 0 || use_chunk_ring;
    std::vector<std::uint32_t> decode_slots(prefill_batch ? 0u : static_cast<std::size_t>(max_sessions), 0u);

    std::vector<int> last_even_row(static_cast<std::size_t>(max_sessions), -1);
    std::vector<std::int64_t> last_even_pos(static_cast<std::size_t>(max_sessions), -1);
    std::vector<int> rows_per_session(static_cast<std::size_t>(max_sessions), 0);
    std::int64_t min_pos = std::numeric_limits<std::int64_t>::max();
    std::int64_t max_pos = -1;

    for (int i = 0; i < active_rows; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        const std::int32_t s = m.session_ids[iu];
        const auto su = static_cast<std::size_t>(s);
        const std::int64_t p = inputs.positions.empty() ? (inputs.start_pos + i) : inputs.positions[iu];
        if (p < 0 || p >= table.context_length()) {
            throw std::invalid_argument(
                "build_host_step_metadata: position " + std::to_string(p) + " outside [0, " +
                std::to_string(table.context_length()) + ")");
        }
        min_pos = std::min(min_pos, p);
        max_pos = std::max(max_pos, p);

        ++rows_per_session[su];
        const std::int64_t ring_slots = use_chunk_ring ? table.ring_slots() : table.session_ring_slots();
        const std::int64_t ring_base = use_chunk_ring ? table.chunk_ring_offset() : table.session_ring_offset(s);
        if (rows_per_session[su] + window - 1 > ring_slots) {
            throw std::invalid_argument(
                "build_host_step_metadata: session " + std::to_string(s) + " rows overrun SWA ring of " +
                std::to_string(ring_slots) + " slots");
        }

        m.positions[iu] = static_cast<std::int32_t>(p);
        m.swa_write_rows[iu] = static_cast<std::int32_t>(ring_base + (p % ring_slots));

        const std::int64_t win_first = std::max<std::int64_t>(0, p - window + 1);
        std::int32_t* wdst = m.window_idxs.data() + iu * static_cast<std::size_t>(window);
        std::size_t k = 0u;
        for (std::int64_t q = win_first; q <= p; ++q, ++k) {
            wdst[k] = static_cast<std::int32_t>(ring_base + (q % ring_slots));
        }

        // Ratio-1 compressed KV & Index K (L20)
        if (stride1 > 0) {
            m.comp_write_rows1[iu] = static_cast<std::int32_t>(static_cast<std::int64_t>(s) * stride1 + p);
            m.k_start1[iu] = static_cast<std::int32_t>(static_cast<std::int64_t>(s) * stride1);
            const std::int64_t len1 = std::min<std::int64_t>(p + 1, stride1);
            m.k_len1[iu] = static_cast<std::int32_t>(len1);
            m.max_compress_cols1 = std::max(m.max_compress_cols1, static_cast<std::size_t>(len1));
        }

        // Ratio-2 compressed KV & Index K (L2, L8, L14)
        if (stride2 > 0) {
            m.k_start2[iu] = static_cast<std::int32_t>(static_cast<std::int64_t>(s) * stride2);
            const std::int64_t len2 = std::min<std::int64_t>((p + 1) / 2, stride2);
            m.k_len2[iu] = static_cast<std::int32_t>(len2);
            m.max_compress_cols2 = std::max(m.max_compress_cols2, static_cast<std::size_t>(len2));

            if ((p % 2) == 0) {
                if (!prefill_batch) {
                    const auto rel =
                        static_cast<std::uint32_t>((p / 2) % models::deepseek::kCompressorCarrySlotsPerSession);
                    const std::uint32_t bit = std::uint32_t{1u} << rel;
                    if ((decode_slots[su] & bit) != 0u) {
                        throw std::invalid_argument(
                            "build_host_step_metadata: session " + std::to_string(s) +
                            " decode batch collides on ratio-2 carry slot " + std::to_string(rel));
                    }
                    decode_slots[su] |= bit;
                }
                m.write_state_slot[iu] = static_cast<std::int32_t>(models::deepseek::compressor_carry_slot(s, p));
                last_even_row[su] = i;
                last_even_pos[su] = p;
            } else {
                if (last_even_row[su] >= 0 && last_even_pos[su] == p - 1) {
                    m.partner_batch_row[iu] = last_even_row[su];
                    m.partner_state_slot[iu] = -1;
                    if (prefill_batch) {
                        m.write_state_slot[static_cast<std::size_t>(last_even_row[su])] = -1;
                    }
                    last_even_row[su] = -1;
                    last_even_pos[su] = -1;
                } else {
                    m.partner_batch_row[iu] = -1;
                    m.partner_state_slot[iu] =
                        static_cast<std::int32_t>(models::deepseek::compressor_carry_slot(s, p - 1));
                }
                m.comp_write_rows2[iu] = static_cast<std::int32_t>(static_cast<std::int64_t>(s) * stride2 + (p / 2));
                m.group_pos2[iu] = static_cast<std::int32_t>(p - 1);
            }
        }
    }

    if (use_chunk_ring) {
        const std::int64_t sess_base = table.session_ring_offset(first_session);
        const std::int64_t sess_slots = table.session_ring_slots();
        const std::int64_t chunk_base = table.chunk_ring_offset();
        const std::int64_t chunk_slots = table.ring_slots();
        const std::int64_t in_begin = std::max<std::int64_t>(0, min_pos - (window - 1));
        m.swa_copy_in_spans = plan_swa_ring_copies(in_begin, min_pos, sess_base, sess_slots, chunk_base, chunk_slots);
        const std::int64_t end_pos = max_pos + 1;
        const std::int64_t out_begin = std::max<std::int64_t>(0, end_pos - window);
        m.swa_copy_out_spans = plan_swa_ring_copies(out_begin, end_pos, chunk_base, chunk_slots, sess_base, sess_slots);
    }

    // Partition [0, bucket_rows) into homogeneous-session tiles of at most indexer_tile_rows rows.
    std::size_t row = 0u;
    while (row < R) {
        const std::int32_t tile_sess = (row < static_cast<std::size_t>(active_rows)) ? m.session_ids[row] : 0;
        std::size_t count = 1u;
        while (row + count < R && count < indexer_tile_rows) {
            const std::int32_t next_sess =
                (row + count < static_cast<std::size_t>(active_rows)) ? m.session_ids[row + count] : 0;
            if (next_sess != tile_sess) {
                break;
            }
            ++count;
        }
        m.indexer_tiles.push_back(
            IndexerTile{
                .row_start = row,
                .row_count = count,
                .session_id = tile_sess,
            });
        row += count;
    }

    return m;
}

std::size_t tap_col_offset_for_layer(int layer, std::size_t dim) {
    if (layer < kL37TapFirstLayer || layer > kL37TapLastLayer) {
        throw std::invalid_argument("tap_col_offset_for_layer: layer " + std::to_string(layer) + " outside [37, 39]");
    }
    if (dim == 0u) {
        throw std::invalid_argument("tap_col_offset_for_layer: dim must be positive");
    }
    return static_cast<std::size_t>(layer - kL37TapFirstLayer) * dim;
}

void validate_tap_capture_config(
    const TapCaptureConfig& taps, std::size_t bucket_rows, std::size_t dim, const Device* rank0_device) {
    if (taps.l37_39_taps == nullptr) {
        if (taps.tap_row_count > 0u) {
            throw std::invalid_argument("TapCaptureConfig: tap_row_count > 0 requires non-null l37_39_taps");
        }
        return;
    }
    if (taps.tap_row_count == 0u) {
        return;
    }
    if (dim == 0u) {
        throw std::invalid_argument("TapCaptureConfig: dim must be positive");
    }
    const std::size_t start = static_cast<std::size_t>(taps.tap_start_row);
    const std::size_t count = static_cast<std::size_t>(taps.tap_row_count);
    const std::size_t dst = static_cast<std::size_t>(taps.tap_dst_row);
    if (start > bucket_rows || count > bucket_rows - start) {
        throw std::invalid_argument(
            "TapCaptureConfig: source row range [" + std::to_string(start) + ", " + std::to_string(start + count) +
            ") exceeds bucket_rows (" + std::to_string(bucket_rows) + ")");
    }
    const Tensor& out = *taps.l37_39_taps;
    if (!out.buffer()) {
        throw std::invalid_argument("TapCaptureConfig: l37_39_taps tensor must be initialized");
    }
    if (out.layout() != StorageLayout::RowMajor || out.dtype() != DataType::BF16) {
        throw std::invalid_argument("TapCaptureConfig: l37_39_taps must be RowMajor BF16");
    }
    if (out.shape().rank() != 2u || out.shape()[1] != kL37TapCount * dim) {
        throw std::invalid_argument(
            "TapCaptureConfig: l37_39_taps shape " + out.shape().to_string() + " must be [R_tap, " +
            std::to_string(kL37TapCount * dim) + "]");
    }
    const std::size_t r_tap = out.shape()[0];
    if (dst > r_tap || count > r_tap - dst) {
        throw std::invalid_argument(
            "TapCaptureConfig: destination row range [" + std::to_string(dst) + ", " + std::to_string(dst + count) +
            ") exceeds l37_39_taps rows (" + std::to_string(r_tap) + ")");
    }
    if (rank0_device != nullptr && &out.device() != rank0_device) {
        throw std::invalid_argument("TapCaptureConfig: l37_39_taps must reside on rank 0 device");
    }
}

std::vector<std::int32_t> merge_sharded_argmax_host(
    std::span<const std::int32_t> vocab_offsets,
    std::span<const std::vector<std::int32_t>> local_ids_per_rank,
    std::span<const std::vector<float>> local_scores_per_rank) {
    const std::size_t ws = vocab_offsets.size();
    if (ws == 0u || local_ids_per_rank.size() != ws || local_scores_per_rank.size() != ws) {
        throw std::invalid_argument("merge_sharded_argmax_host: rank count mismatch or empty");
    }
    const std::size_t rows = local_ids_per_rank[0].size();
    for (std::size_t r = 0u; r < ws; ++r) {
        if (local_ids_per_rank[r].size() != rows || local_scores_per_rank[r].size() != rows) {
            throw std::invalid_argument("merge_sharded_argmax_host: per-rank row count mismatch");
        }
    }

    std::vector<std::int32_t> merged(rows, 0);
    for (std::size_t m = 0u; m < rows; ++m) {
        std::int32_t best_id = vocab_offsets[0] + local_ids_per_rank[0][m];
        float best_score = local_scores_per_rank[0][m];
        for (std::size_t r = 1u; r < ws; ++r) {
            const std::int32_t cand_id = vocab_offsets[r] + local_ids_per_rank[r][m];
            const float cand_score = local_scores_per_rank[r][m];
            const bool best_nan = std::isnan(best_score);
            const bool cand_nan = std::isnan(cand_score);
            if ((best_nan && !cand_nan) || (!cand_nan && cand_score > best_score) ||
                ((cand_score == best_score || (best_nan && cand_nan)) && cand_id < best_id)) {
                best_score = cand_score;
                best_id = cand_id;
            }
        }
        merged[m] = best_id;
    }
    return merged;
}

}  // namespace amiom::model::detail

namespace amiom::model {

namespace {

[[nodiscard]] Tensor upcast_bf16_to_f32_once(const Tensor& w, Device& dev) {
    if (!w.buffer()) {
        return {};
    }
    if (w.dtype() == DataType::F32) {
        return w;
    }
    if (w.dtype() != DataType::BF16 || w.shape().rank() != 2u) {
        throw std::invalid_argument(
            "Backbone: ratio-2 compressor weight must be 2D BF16 or F32, got " + std::string(dtype_name(w.dtype())) +
            " " + w.shape().to_string());
    }
    const std::size_t rows = w.shape()[0];
    const std::size_t cols = w.shape()[1];
    Tensor expand_4d = create_device_tensor(Shape{rows, 4u, cols}, DataType::F32, dev);
    Tensor out_f32 = create_device_tensor(Shape{rows, cols}, DataType::F32, dev);
    Stream& stream = dev.compute_stream();
    ops::stream_expand(w, expand_4d, &stream);
    ops::stream_mean(expand_4d, out_f32, &stream);
    stream.synchronize();
    return out_f32;
}

[[nodiscard]] std::size_t dense_quant_ws_if_needed(const DenseMatrixWeight& w, std::size_t max_rows) {
    if (w.empty() || w.kind != DenseMatrixWeight::Kind::GgmlQuant) {
        return 0u;
    }
    return ops::quant_gemm_workspace_bytes(w.dtype(), max_rows, w.shape()[0], w.shape()[1]);
}

[[nodiscard]] std::size_t sum_rank_vram(const detail::RankStepBuffers& rb) noexcept {
    auto sz = [](const Tensor& t) noexcept -> std::size_t { return t.buffer() ? t.byte_size() : 0u; };
    return sz(rb.embed_bf16) + sz(rb.positions) + sz(rb.group_pos2) + sz(rb.swa_write_rows) + sz(rb.comp_write_rows1) +
           sz(rb.comp_write_rows2) + sz(rb.partner_batch_row) + sz(rb.partner_state_slot) + sz(rb.write_state_slot) +
           sz(rb.window_idxs) + sz(rb.k_len1) + sz(rb.k_len2) + sz(rb.k_start1) + sz(rb.k_start2) +
           sz(rb.active_tokens_dev) + sz(rb.streams_a) + sz(rb.streams_b) + sz(rb.hc_mixes) + sz(rb.attn_pre) +
           sz(rb.attn_post) + sz(rb.attn_comb) + sz(rb.prev_ffn_pre) + sz(rb.prev_ffn_post) + sz(rb.prev_ffn_comb) +
           sz(rb.hc_pre_f32) + sz(rb.attn_x) + sz(rb.attn_x_rounded) + sz(rb.attn_x_f32_expand) + sz(rb.attn_x_f32) +
           sz(rb.qr_raw) + sz(rb.qr) + sz(rb.qr_rounded) + sz(rb.q_flat) + sz(rb.wkv_raw) + sz(rb.win_kv) +
           sz(rb.comp_kv_f32) + sz(rb.comp_score_f32) + sz(rb.comp_pooled_bf16) + sz(rb.latent) + sz(rb.latent_roped) +
           sz(rb.idx_k_raw) + sz(rb.idx_k) + sz(rb.idx_q_flat) + sz(rb.idx_w) + sz(rb.indexer_scores) +
           sz(rb.indexer_block_max) + sz(rb.candidate_mask) + sz(rb.comp_idxs) + sz(rb.topk_idxs_dual) +
           sz(rb.topk_scratch) + sz(rb.sparse_attn_ws) + sz(rb.attn_o_3d) + sz(rb.attn_oa_3d) + sz(rb.attn_partial) +
           sz(rb.ar_buf) + sz(rb.engram_rows_pad) + sz(rb.engram_kv) + sz(rb.ffn_x) + sz(rb.router_picks) +
           sz(rb.router_weights) + sz(rb.local_hot_ids) + sz(rb.cold_out_rank0) + sz(rb.shared_gate) +
           sz(rb.shared_up) + sz(rb.shared_h) + sz(rb.shared_out) + sz(rb.routed_out) + sz(rb.ffn_partial) +
           sz(rb.act_fp8_codes) + sz(rb.act_fp8_scales) + sz(rb.final_norm) + sz(rb.logits_local) +
           sz(rb.argmax_local_ids) + sz(rb.logits_peer_stage) + sz(rb.linear_ws) + sz(rb.moe_ws) +
           sz(rb.kv_scratch.swa_packed) + sz(rb.kv_scratch.compressed_packed) + sz(rb.kv_scratch.index_k_packed);
}

}  // namespace

BackboneStepBuffers::BackboneStepBuffers() = default;
BackboneStepBuffers::~BackboneStepBuffers() = default;
BackboneStepBuffers::BackboneStepBuffers(BackboneStepBuffers&&) noexcept = default;
BackboneStepBuffers& BackboneStepBuffers::operator=(BackboneStepBuffers&&) noexcept = default;

BackboneStepBuffers BackboneStepBuffers::allocate(
    const BackboneWeights& weights, const LayerTable& layer_table, const BackboneStepConfig& cfg) {
    if (weights.world_size != 1 && weights.world_size != 4) {
        throw std::invalid_argument(
            "BackboneStepBuffers::allocate: world_size must be 1 or 4, got " + std::to_string(weights.world_size));
    }
    if (weights.ranks.size() != static_cast<std::size_t>(weights.world_size)) {
        throw std::invalid_argument("BackboneStepBuffers::allocate: weights.ranks.size() != world_size");
    }
    if (cfg.max_rows == 0u || cfg.max_logit_rows == 0u || cfg.indexer_tile_rows == 0u) {
        throw std::invalid_argument(
            "BackboneStepBuffers::allocate: max_rows, max_logit_rows, and indexer_tile_rows must be positive");
    }

    const ModelArgs& args = weights.args;
    if (args.n_layers <= 0 || args.dim <= 0 || args.head_dim <= 0 || args.window_size <= 0 ||
        args.n_activated_experts <= 0) {
        throw std::invalid_argument("BackboneStepBuffers::allocate: invalid ModelArgs dimensions");
    }
    if (args.compress_ratios.size() < static_cast<std::size_t>(args.n_layers)) {
        throw std::invalid_argument(
            "BackboneStepBuffers::allocate: ModelArgs::compress_ratios has fewer entries than n_layers");
    }
    for (int r = 0; r < weights.world_size; ++r) {
        const RankWeights& rw = weights.ranks[static_cast<std::size_t>(r)];
        if (rw.layers.size() != static_cast<std::size_t>(args.n_layers)) {
            throw std::invalid_argument(
                "BackboneStepBuffers::allocate: weights.ranks[" + std::to_string(r) + "].layers.size() (" +
                std::to_string(rw.layers.size()) + ") != n_layers (" + std::to_string(args.n_layers) + ")");
        }
    }

    auto st = std::make_unique<State>();
    st->world_size = weights.world_size;
    st->config = cfg;
    st->layer_table = layer_table;
    st->index_n_heads =
        (weights.ranks[0].index_n_heads > 0) ? static_cast<std::size_t>(weights.ranks[0].index_n_heads) : 32u;
    st->index_head_dim = static_cast<std::size_t>(args.index_head_dim);
    st->index_topk = (args.index_topk > 0) ? static_cast<std::size_t>(args.index_topk) : detail::kDefaultIndexTopk;
    st->candidate_block_size = (args.candidate_block_size > 0) ? static_cast<std::size_t>(args.candidate_block_size)
                                                               : detail::kDefaultCandidateBlockSize;
    st->candidate_topk_blocks = (args.candidate_topk_blocks > 0) ? static_cast<std::size_t>(args.candidate_topk_blocks)
                                                                 : detail::kDefaultCandidateTopkBlocks;

    std::size_t max_comp_cols = 1u;
    for (const KvGroup& g : layer_table.groups()) {
        if (g.ratio > 0 && g.stride > 0) {
            max_comp_cols = std::max(max_comp_cols, static_cast<std::size_t>(g.stride));
        }
    }
    st->max_comp_cols = max_comp_cols;
    st->max_cand_blocks = (max_comp_cols + st->candidate_block_size - 1u) / st->candidate_block_size;
    st->max_cand_mask_words = (st->max_cand_blocks + 31u) / 32u;

    for (const LayerWeights& lw : weights.ranks[0].layers) {
        if (lw.has_engram && !lw.engram_wkv.empty()) {
            st->engram_in_dim = std::max(st->engram_in_dim, lw.engram_wkv.shape()[1]);
        }
    }

    const std::size_t R = cfg.max_rows;
    const std::size_t R_logit = cfg.max_logit_rows;
    const std::size_t tile_r = std::min(R, cfg.indexer_tile_rows);
    const auto D = static_cast<std::size_t>(args.dim);
    const auto HD = static_cast<std::size_t>(args.head_dim);
    const auto Q = static_cast<std::size_t>(args.q_lora_rank);
    const auto W = static_cast<std::size_t>(args.window_size);
    const auto top_k = static_cast<std::size_t>(args.n_activated_experts);
    const auto hc_mult = static_cast<std::size_t>(args.hc_mult > 0 ? args.hc_mult : 4);
    const auto inter_full = static_cast<std::size_t>(args.moe_inter_dim);

    std::vector<Device*> devices;
    devices.reserve(static_cast<std::size_t>(weights.world_size));
    st->ranks.resize(static_cast<std::size_t>(weights.world_size));

    for (int r = 0; r < weights.world_size; ++r) {
        const RankWeights& rw = weights.ranks[static_cast<std::size_t>(r)];
        if (rw.device == nullptr) {
            throw std::invalid_argument("BackboneStepBuffers::allocate: null Device* at rank " + std::to_string(r));
        }
        Device& dev = *rw.device;
        devices.push_back(&dev);

        const LayerWeights& l0 = rw.layers[0];
        const std::size_t n_heads_local = l0.attn_sink.shape()[0];
        const std::size_t o_groups_local = l0.attn_wo_a.shape()[0];
        const std::size_t o_lora_rank = l0.attn_wo_a.shape()[1];
        const std::size_t shared_inter_local = l0.shared_w1.shape()[0];
        const auto vocab_local = static_cast<std::size_t>(rw.vocab_local);
        const std::size_t max_fp8_k =
            std::max<std::size_t>({32u, D, Q, o_groups_local * o_lora_rank, shared_inter_local, st->engram_in_dim});

        std::size_t linear_ws_bytes = 16u;
        auto bump_lin_ws = [&](std::size_t m, std::size_t n, std::size_t k, DataType dt) {
            linear_ws_bytes = std::max(linear_ws_bytes, ops::linear_workspace_bytes(m, n, k, dt));
        };
        bump_lin_ws(R, Q, D, DataType::BF16);
        bump_lin_ws(R, n_heads_local * HD, Q, DataType::BF16);
        bump_lin_ws(R, HD, D, DataType::BF16);
        bump_lin_ws(R, HD, D, DataType::F32);
        bump_lin_ws(R, st->index_head_dim, HD, DataType::BF16);
        bump_lin_ws(R, st->index_n_heads * st->index_head_dim, Q, DataType::BF16);
        bump_lin_ws(R, st->index_n_heads, D, DataType::BF16);
        bump_lin_ws(R, o_lora_rank, (n_heads_local * HD) / o_groups_local, DataType::BF16);
        bump_lin_ws(R, D, o_groups_local * o_lora_rank, DataType::BF16);
        bump_lin_ws(R, shared_inter_local, D, DataType::BF16);
        bump_lin_ws(R, D, shared_inter_local, DataType::BF16);
        bump_lin_ws(R_logit, vocab_local, D, DataType::BF16);
        if (st->engram_in_dim > 0u) {
            bump_lin_ws(R, (hc_mult + 1u) * D, st->engram_in_dim, DataType::BF16);
        }

        std::size_t moe_ws_bytes = 16u;
        moe_ws_bytes = std::max(moe_ws_bytes, dense_quant_ws_if_needed(rw.output_weight, R_logit));
        for (int l = 0; l < args.n_layers; ++l) {
            const LayerWeights& lw = rw.layers[static_cast<std::size_t>(l)];
            moe_ws_bytes = std::max(moe_ws_bytes, dense_quant_ws_if_needed(lw.attn_wq_b, R));
            moe_ws_bytes = std::max(moe_ws_bytes, dense_quant_ws_if_needed(lw.attn_wo_b, R));
            moe_ws_bytes = std::max(moe_ws_bytes, dense_quant_ws_if_needed(lw.shared_w1, R));
            moe_ws_bytes = std::max(moe_ws_bytes, dense_quant_ws_if_needed(lw.shared_w3, R));
            moe_ws_bytes = std::max(moe_ws_bytes, dense_quant_ws_if_needed(lw.shared_w2, R));
            if (lw.has_engram) {
                moe_ws_bytes = std::max(moe_ws_bytes, dense_quant_ws_if_needed(lw.engram_wkv, R));
            }
            if (static_cast<std::size_t>(r) < weights.expert_slots.pools.size() &&
                static_cast<std::size_t>(l) < weights.expert_slots.pools[static_cast<std::size_t>(r)].size()) {
                const auto& pool = weights.expert_slots.pools[static_cast<std::size_t>(r)][static_cast<std::size_t>(l)];
                if (!pool.expert_ids.empty()) {
                    const LayerExpertFormat& fmt = weights.expert_slots.layer_formats[static_cast<std::size_t>(l)];
                    const bool all_mxfp4 = (fmt.matrix_dtypes[0] == DataType::MXFP4) &&
                                           (fmt.matrix_dtypes[1] == DataType::MXFP4) &&
                                           (fmt.matrix_dtypes[2] == DataType::MXFP4);
                    const std::size_t ws =
                        all_mxfp4 ? ops::moe_mxfp4_workspace_bytes(R, top_k, D, inter_full, pool.expert_ids.size())
                                  : ops::moe_ggml_workspace_bytes(
                                        fmt.matrix_dtypes[0],
                                        fmt.matrix_dtypes[1],
                                        fmt.matrix_dtypes[2],
                                        R,
                                        top_k,
                                        D,
                                        inter_full,
                                        pool.expert_ids.size());
                    moe_ws_bytes = std::max(moe_ws_bytes, ws);
                }
            }
        }

        std::size_t sparse_ws_bytes = 16u;
        const std::size_t max_split_q = std::min<std::size_t>(R, 16u);
        for (std::size_t q_rows = 1u; q_rows <= max_split_q; ++q_rows) {
            sparse_ws_bytes = std::max(sparse_ws_bytes, ops::sparse_attn_workspace_bytes(1u, q_rows, W, n_heads_local));
            sparse_ws_bytes = std::max(
                sparse_ws_bytes, ops::sparse_attn_workspace_bytes(1u, q_rows, W + st->index_topk, n_heads_local));
        }
        sparse_ws_bytes =
            std::max(sparse_ws_bytes, ops::sparse_attn_workspace_bytes(1u, R, W + st->index_topk, n_heads_local));
        const std::size_t topk_ws_bytes = std::max<std::size_t>(
            {16u,
             ops::index_topk_scratch_bytes(1u, max_comp_cols, st->index_topk),
             ops::index_topk_scratch_bytes(tile_r, max_comp_cols, st->index_topk)});

        detail::RankStepBuffers& rb = st->ranks[static_cast<std::size_t>(r)];
        rb.device = &dev;
        rb.rank = r;

        rb.embed_bf16 = create_device_tensor(Shape{R, D}, DataType::BF16, dev);
        rb.positions = create_device_tensor(Shape{R}, DataType::I32, dev);
        rb.group_pos2 = create_device_tensor(Shape{R}, DataType::I32, dev);
        rb.swa_write_rows = create_device_tensor(Shape{R}, DataType::I32, dev);
        rb.comp_write_rows1 = create_device_tensor(Shape{R}, DataType::I32, dev);
        rb.comp_write_rows2 = create_device_tensor(Shape{R}, DataType::I32, dev);
        rb.partner_batch_row = create_device_tensor(Shape{R}, DataType::I32, dev);
        rb.partner_state_slot = create_device_tensor(Shape{R}, DataType::I32, dev);
        rb.write_state_slot = create_device_tensor(Shape{R}, DataType::I32, dev);
        rb.window_idxs = create_device_tensor(Shape{R, W}, DataType::I32, dev);
        rb.k_len1 = create_device_tensor(Shape{R}, DataType::I32, dev);
        rb.k_len2 = create_device_tensor(Shape{R}, DataType::I32, dev);
        rb.k_start1 = create_device_tensor(Shape{R}, DataType::I32, dev);
        rb.k_start2 = create_device_tensor(Shape{R}, DataType::I32, dev);
        rb.active_tokens_dev = create_device_tensor(Shape{1u}, DataType::I32, dev);

        rb.streams_a = create_device_tensor(Shape{R, hc_mult, D}, DataType::F32, dev);
        rb.streams_b = create_device_tensor(Shape{R, hc_mult, D}, DataType::F32, dev);
        rb.hc_mixes = create_device_tensor(Shape{R, 24u}, DataType::F32, dev);
        rb.attn_pre = create_device_tensor(Shape{R, hc_mult}, DataType::F32, dev);
        rb.attn_post = create_device_tensor(Shape{R, hc_mult}, DataType::F32, dev);
        rb.attn_comb = create_device_tensor(Shape{R, hc_mult, hc_mult}, DataType::F32, dev);
        rb.prev_ffn_pre = create_device_tensor(Shape{R, hc_mult}, DataType::F32, dev);
        rb.prev_ffn_post = create_device_tensor(Shape{R, hc_mult}, DataType::F32, dev);
        rb.prev_ffn_comb = create_device_tensor(Shape{R, hc_mult, hc_mult}, DataType::F32, dev);
        rb.hc_pre_f32 = create_device_tensor(Shape{R, D}, DataType::F32, dev);

        rb.attn_x = create_device_tensor(Shape{R, D}, DataType::BF16, dev);
        rb.attn_x_rounded = create_device_tensor(Shape{R, D}, DataType::BF16, dev);
        rb.attn_x_f32_expand = create_device_tensor(Shape{R, hc_mult, D}, DataType::F32, dev);
        rb.attn_x_f32 = create_device_tensor(Shape{R, D}, DataType::F32, dev);
        rb.qr_raw = create_device_tensor(Shape{R, Q}, DataType::BF16, dev);
        rb.qr = create_device_tensor(Shape{R, Q}, DataType::BF16, dev);
        rb.qr_rounded = create_device_tensor(Shape{R, Q}, DataType::BF16, dev);
        rb.q_flat = create_device_tensor(Shape{R, n_heads_local * HD}, DataType::BF16, dev);
        rb.wkv_raw = create_device_tensor(Shape{R, HD}, DataType::BF16, dev);
        rb.win_kv = create_device_tensor(Shape{R, HD}, DataType::BF16, dev);
        rb.comp_kv_f32 = create_device_tensor(Shape{R, HD}, DataType::F32, dev);
        rb.comp_score_f32 = create_device_tensor(Shape{R, HD}, DataType::F32, dev);
        rb.comp_pooled_bf16 = zeros(Shape{R, HD}, DataType::BF16, dev);
        rb.latent = create_device_tensor(Shape{R, HD}, DataType::BF16, dev);
        rb.latent_roped = create_device_tensor(Shape{R, HD}, DataType::BF16, dev);
        rb.idx_k_raw = create_device_tensor(Shape{R, st->index_head_dim}, DataType::BF16, dev);
        rb.idx_k = create_device_tensor(Shape{R, st->index_head_dim}, DataType::BF16, dev);
        rb.idx_q_flat = create_device_tensor(Shape{R, st->index_n_heads * st->index_head_dim}, DataType::BF16, dev);
        rb.idx_w = create_device_tensor(Shape{R, st->index_n_heads}, DataType::BF16, dev);
        rb.indexer_scores = create_device_tensor(Shape{tile_r, max_comp_cols}, DataType::F32, dev);
        rb.indexer_block_max = create_device_tensor(Shape{tile_r, st->max_cand_blocks}, DataType::F32, dev);
        rb.candidate_mask = zeros(Shape{R, st->max_cand_mask_words}, DataType::U32, dev);
        rb.comp_idxs = zeros(Shape{R, st->index_topk}, DataType::I32, dev);
        rb.topk_idxs_dual = zeros(Shape{R, W + st->index_topk}, DataType::I32, dev);
        rb.topk_scratch = create_device_tensor(Shape{topk_ws_bytes}, DataType::U8, dev);
        rb.sparse_attn_ws = create_device_tensor(Shape{sparse_ws_bytes}, DataType::U8, dev);
        rb.attn_o_3d = create_device_tensor(Shape{R, n_heads_local, HD}, DataType::BF16, dev);
        rb.attn_oa_3d = create_device_tensor(Shape{R, o_groups_local, o_lora_rank}, DataType::BF16, dev);
        rb.attn_partial = create_device_tensor(Shape{R, D}, DataType::BF16, dev);
        rb.ar_buf = create_device_tensor(Shape{R, D}, DataType::BF16, dev);

        if (st->engram_in_dim > 0u) {
            rb.engram_rows_pad = zeros(Shape{R, st->engram_in_dim}, DataType::BF16, dev);
            rb.engram_kv = create_device_tensor(Shape{R, (hc_mult + 1u) * D}, DataType::BF16, dev);
        }

        rb.ffn_x = create_device_tensor(Shape{R, D}, DataType::BF16, dev);
        rb.router_picks = create_device_tensor(Shape{R, top_k}, DataType::I32, dev);
        rb.router_weights = create_device_tensor(Shape{R, top_k}, DataType::F32, dev);
        rb.local_hot_ids = create_device_tensor(Shape{R, top_k}, DataType::I32, dev);
        rb.cold_out_rank0 = zeros(Shape{R, D}, DataType::BF16, dev);
        rb.shared_gate = create_device_tensor(Shape{R, shared_inter_local}, DataType::BF16, dev);
        rb.shared_up = create_device_tensor(Shape{R, shared_inter_local}, DataType::BF16, dev);
        rb.shared_h = create_device_tensor(Shape{R, shared_inter_local}, DataType::BF16, dev);
        rb.shared_out = create_device_tensor(Shape{R, D}, DataType::BF16, dev);
        rb.routed_out = create_device_tensor(Shape{R, D}, DataType::BF16, dev);
        rb.ffn_partial = create_device_tensor(Shape{R, D}, DataType::BF16, dev);

        const std::size_t R_act = std::max(R, R_logit);
        rb.act_fp8_codes = create_device_tensor(Shape{R_act * max_fp8_k}, DataType::F8_E4M3, dev);
        rb.act_fp8_scales = create_device_tensor(Shape{R_act * (max_fp8_k / 32u)}, DataType::U8, dev);

        rb.final_norm = create_device_tensor(Shape{R, D}, DataType::BF16, dev);
        rb.logits_local = create_device_tensor(Shape{R_logit, vocab_local}, DataType::BF16, dev);
        rb.argmax_local_ids = create_device_tensor(Shape{R_logit}, DataType::I32, dev);
        if (r == 0 && weights.world_size == 4) {
            rb.logits_peer_stage = create_device_tensor(Shape{R_logit, vocab_local}, DataType::BF16, dev);
        }

        rb.linear_ws = create_device_tensor(Shape{linear_ws_bytes}, DataType::U8, dev);
        rb.moe_ws = create_device_tensor(Shape{moe_ws_bytes}, DataType::U8, dev);
        rb.kv_scratch = KvCacheScratch::allocate(dev, R, KvMode::CompactFp4Fp8);

        rb.meta_ready_event = std::make_unique<Event>(dev, false);
        rb.step_done_event = std::make_unique<Event>(dev, false);
        rb.routing_ready_event = std::make_unique<Event>(dev, false);
        rb.hot_ids_ready_event = std::make_unique<Event>(dev, false);
        rb.hot_ids_consumed_event = std::make_unique<Event>(dev, false);
        rb.peer_ready_event = std::make_unique<Event>(dev, false);
        rb.head_ready_event = std::make_unique<Event>(dev, false);

        rb.total_vram_bytes = sum_rank_vram(rb);
        dev.compute_stream().synchronize();
    }

    if (weights.world_size == 4) {
        st->decode_ar_ctx = std::make_unique<ops::P2pArContext>(
            devices,
            ops::P2pArConfig{
                .max_payload_bytes = cfg.decode_ar_max_bytes,
                .transport = cfg.p2p_transport,
            });
        st->prefill_ar_ctx = std::make_unique<ops::P2pArContext>(
            devices,
            ops::P2pArConfig{
                .max_payload_bytes = cfg.prefill_ar_max_bytes,
                .transport = cfg.p2p_transport,
            });
    }

    st->embed_host_bf16.assign(R * D, 0u);
    st->identity_pre_mix_host.assign(R * hc_mult, 0.0f);
    for (std::size_t row = 0u; row < R; ++row) {
        st->identity_pre_mix_host[row * hc_mult] = 1.0f;
    }
    st->picks_host.assign(R * top_k, -1);
    st->weights_host.assign(R * top_k, 0.0f);
    st->local_hot_ids_host.resize(static_cast<std::size_t>(weights.world_size));
    for (int r = 0; r < weights.world_size; ++r) {
        st->local_hot_ids_host[static_cast<std::size_t>(r)].assign(R * top_k, -1);
    }

    BackboneStepBuffers out;
    out.state = std::move(st);
    return out;
}

BackboneStepBuffers BackboneStepBuffers::allocate(
    const BackboneWeights& weights, const KvCache& kv_cache, const BackboneStepConfig& cfg) {
    return allocate(weights, kv_cache.layer_table(), cfg);
}

int BackboneStepBuffers::world_size() const noexcept { return state ? state->world_size : 0; }
std::size_t BackboneStepBuffers::max_rows() const noexcept { return state ? state->config.max_rows : 0; }
std::size_t BackboneStepBuffers::max_logit_rows() const noexcept { return state ? state->config.max_logit_rows : 0; }
std::size_t BackboneStepBuffers::indexer_tile_rows() const noexcept {
    return state ? state->config.indexer_tile_rows : 0;
}
int BackboneStepBuffers::active_rows() const noexcept { return state ? state->host_meta.active_rows : 0; }
int BackboneStepBuffers::bucket_rows() const noexcept { return state ? state->host_meta.bucket_rows : 0; }
const LayerTable& BackboneStepBuffers::layer_table() const {
    if (!state) {
        throw std::logic_error("BackboneStepBuffers is uninitialized");
    }
    return state->layer_table;
}
std::size_t BackboneStepBuffers::total_vram_bytes(int rank) const {
    if (!state || rank < 0 || static_cast<std::size_t>(rank) >= state->ranks.size()) {
        throw std::out_of_range("BackboneStepBuffers::total_vram_bytes: rank out of range");
    }
    return state->ranks[static_cast<std::size_t>(rank)].total_vram_bytes;
}

std::optional<ops::P2pTransport> BackboneStepBuffers::active_p2p_transport() const noexcept {
    if (!state || !state->decode_ar_ctx) {
        return std::nullopt;
    }
    return state->decode_ar_ctx->active_transport();
}

Tensor BackboneStepBuffers::streams_device(int rank) const {
    if (!state || rank < 0 || static_cast<std::size_t>(rank) >= state->ranks.size()) {
        throw std::out_of_range("BackboneStepBuffers::streams_device: rank out of range");
    }
    const auto R = static_cast<std::size_t>(state->host_meta.bucket_rows);
    const auto& rb = state->ranks[static_cast<std::size_t>(rank)];
    const std::size_t hc = rb.streams_a.shape()[1];
    const std::size_t D = rb.streams_a.shape()[2];
    return rb.streams_a.view(0u, Shape{R, hc, D}, DataType::F32);
}

Tensor BackboneStepBuffers::final_norm_device(int rank) const {
    if (!state || rank < 0 || static_cast<std::size_t>(rank) >= state->ranks.size()) {
        throw std::out_of_range("BackboneStepBuffers::final_norm_device: rank out of range");
    }
    const auto R = static_cast<std::size_t>(state->host_meta.bucket_rows);
    const auto& rb = state->ranks[static_cast<std::size_t>(rank)];
    const std::size_t D = rb.final_norm.shape()[1];
    return rb.final_norm.view(0u, Shape{R, D}, DataType::BF16);
}

Backbone::Backbone(const BackboneWeights& weights, std::size_t max_rope_positions) :
    impl_(std::make_unique<detail::BackboneImpl>()) {
    if (weights.world_size != 1 && weights.world_size != 4) {
        throw std::invalid_argument("Backbone: world_size must be 1 or 4, got " + std::to_string(weights.world_size));
    }
    if (weights.ranks.size() != static_cast<std::size_t>(weights.world_size)) {
        throw std::invalid_argument("Backbone: weights.ranks.size() != world_size");
    }
    if (weights.args.n_layers <= 0 || weights.args.dim <= 0 || weights.args.rope_head_dim <= 0) {
        throw std::invalid_argument("Backbone: invalid ModelArgs");
    }
    if (max_rope_positions == 0u) {
        throw std::invalid_argument("Backbone: max_rope_positions must be positive");
    }

    const ModelArgs& args = weights.args;
    if (args.compress_ratios.size() < static_cast<std::size_t>(args.n_layers)) {
        throw std::invalid_argument("Backbone: ModelArgs::compress_ratios has fewer entries than n_layers");
    }
    for (int r = 0; r < weights.world_size; ++r) {
        const RankWeights& rw = weights.ranks[static_cast<std::size_t>(r)];
        if (rw.layers.size() != static_cast<std::size_t>(args.n_layers)) {
            throw std::invalid_argument(
                "Backbone: weights.ranks[" + std::to_string(r) + "].layers.size() (" +
                std::to_string(rw.layers.size()) + ") != n_layers (" + std::to_string(args.n_layers) + ")");
        }
    }
    impl_->weights = &weights;
    impl_->max_rope_positions = max_rope_positions;
    impl_->index_n_heads =
        (weights.ranks[0].index_n_heads > 0) ? static_cast<std::size_t>(weights.ranks[0].index_n_heads) : 32u;
    impl_->index_topk = (args.index_topk > 0) ? static_cast<std::size_t>(args.index_topk) : detail::kDefaultIndexTopk;
    impl_->candidate_block_size = (args.candidate_block_size > 0) ? static_cast<std::size_t>(args.candidate_block_size)
                                                                  : detail::kDefaultCandidateBlockSize;
    impl_->candidate_topk_blocks = (args.candidate_topk_blocks > 0)
                                       ? static_cast<std::size_t>(args.candidate_topk_blocks)
                                       : detail::kDefaultCandidateTopkBlocks;

    const ops::RopeTableConfig win_cfg{
        .rope_dim = static_cast<std::size_t>(args.rope_head_dim),
        .base = args.rope_theta,
        .original_seq_len = 0u,
        .factor = 1.0,
        .beta_fast = args.beta_fast,
        .beta_slow = args.beta_slow,
    };
    const ops::RopeTableConfig comp_cfg{
        .rope_dim = static_cast<std::size_t>(args.rope_head_dim),
        .base = args.compress_rope_theta,
        .original_seq_len = static_cast<std::size_t>(args.original_seq_len),
        .factor = args.rope_factor,
        .beta_fast = args.beta_fast,
        .beta_slow = args.beta_slow,
    };

    impl_->ranks.resize(static_cast<std::size_t>(weights.world_size));
    for (int r = 0; r < weights.world_size; ++r) {
        const RankWeights& rw = weights.ranks[static_cast<std::size_t>(r)];
        if (rw.device == nullptr) {
            throw std::invalid_argument("Backbone: null Device* at rank " + std::to_string(r));
        }
        Device& dev = *rw.device;
        auto& rt = impl_->ranks[static_cast<std::size_t>(r)];
        rt.rope_window = ops::build_rope_cos_sin(max_rope_positions, win_cfg, dev);
        rt.rope_compressed = ops::build_rope_cos_sin(max_rope_positions, comp_cfg, dev);
        rt.comp_wkv_f32.resize(static_cast<std::size_t>(args.n_layers));
        rt.comp_wgate_f32.resize(static_cast<std::size_t>(args.n_layers));

        for (int l : args.kv_source_layers) {
            if (l >= 0 && l < args.n_layers && args.compress_ratios[static_cast<std::size_t>(l)] > 1) {
                const LayerWeights& lw = rw.layers[static_cast<std::size_t>(l)];
                rt.comp_wkv_f32[static_cast<std::size_t>(l)] = upcast_bf16_to_f32_once(lw.comp_wkv, dev);
                rt.comp_wgate_f32[static_cast<std::size_t>(l)] = upcast_bf16_to_f32_once(lw.comp_wgate, dev);
            }
        }
        dev.compute_stream().synchronize();
    }
}

Backbone::~Backbone() = default;
Backbone::Backbone(Backbone&&) noexcept = default;
Backbone& Backbone::operator=(Backbone&&) noexcept = default;

const BackboneWeights& Backbone::weights() const noexcept { return *impl_->weights; }
const ModelArgs& Backbone::args() const noexcept { return impl_->weights->args; }
int Backbone::world_size() const noexcept { return impl_->weights->world_size; }
std::size_t Backbone::max_rope_positions() const noexcept { return impl_->max_rope_positions; }

void Backbone::run_embed_and_engram_start(
    BackboneStepBuffers& bufs,
    engram::EngramStreamer* engram,
    const StepInputs& inputs,
    const DebugTapHook* debug) const {
    if (!bufs.state) {
        throw std::invalid_argument("Backbone::run_embed_and_engram_start: bufs is uninitialized");
    }
    BackboneStepBuffers::State& st = *bufs.state;
    const BackboneWeights& bw = *impl_->weights;
    if (st.world_size != bw.world_size) {
        throw std::invalid_argument("Backbone::run_embed_and_engram_start: world_size mismatch");
    }
    const bool allow_debug_engram = (debug != nullptr) && static_cast<bool>(debug->on_point_mut);
    if (engram == nullptr && !bw.args.engram_layer_ids.empty() && !allow_debug_engram) {
        throw std::invalid_argument(
            "Backbone::run_embed_and_engram_start: non-null EngramStreamer required when engram_layer_ids is "
            "non-empty");
    }

    if (st.step_started) {
        for (auto& rb : st.ranks) {
            rb.meta_ready_event->synchronize();
        }
    }

    st.host_meta = detail::build_host_step_metadata(st.layer_table, inputs, st.config.indexer_tile_rows);
    const auto R = static_cast<std::size_t>(st.host_meta.bucket_rows);
    const auto active = static_cast<std::size_t>(st.host_meta.active_rows);
    if (R > st.config.max_rows) {
        throw std::invalid_argument(
            "Backbone::run_embed_and_engram_start: bucket_rows (" + std::to_string(R) + ") exceeds max_rows (" +
            std::to_string(st.config.max_rows) + ")");
    }
    for (std::size_t i = 0u; i < active; ++i) {
        if (static_cast<std::size_t>(st.host_meta.positions[i]) >= impl_->max_rope_positions) {
            throw std::out_of_range(
                "Backbone::run_embed_and_engram_start: position " + std::to_string(st.host_meta.positions[i]) +
                " >= max_rope_positions (" + std::to_string(impl_->max_rope_positions) + ")");
        }
    }

    const auto D = static_cast<std::size_t>(bw.args.dim);
    const auto W = static_cast<std::size_t>(bw.args.window_size);
    const auto hc_mult = static_cast<std::size_t>(bw.args.hc_mult > 0 ? bw.args.hc_mult : 4);

    // Host CPU gather from TokenEmbedding -> zero-pad inactive rows -> async upload to all ranks.
    bw.embed.gather_bf16(inputs.token_ids, std::span<std::uint16_t>{st.embed_host_bf16.data(), active * D});
    if (R > active) {
        std::fill_n(st.embed_host_bf16.data() + active * D, (R - active) * D, static_cast<std::uint16_t>(0u));
    }

    st.active_tokens_host[0] = st.host_meta.active_rows;

    for (int r = 0; r < bw.world_size; ++r) {
        detail::RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
        Stream& xfer = rb.device->transfer_stream();
        Stream& comp = rb.device->compute_stream();

        // Fence transfer_stream behind prior compute_stream work so step N+1 metadata H2D
        // (e.g. active_tokens_dev, prev_ffn_pre) cannot overwrite buffers still read by step N.
        if (st.step_started) {
            rb.step_done_event->record(comp);
            rb.step_done_event->wait(xfer);
        }

        Tensor embed_v = rb.embed_bf16.view(0u, Shape{R, D}, DataType::BF16);
        Tensor pos_v = rb.positions.view(0u, Shape{R}, DataType::I32);
        Tensor gpos2_v = rb.group_pos2.view(0u, Shape{R}, DataType::I32);
        Tensor swa_w_v = rb.swa_write_rows.view(0u, Shape{R}, DataType::I32);
        Tensor comp1_v = rb.comp_write_rows1.view(0u, Shape{R}, DataType::I32);
        Tensor comp2_v = rb.comp_write_rows2.view(0u, Shape{R}, DataType::I32);
        Tensor pbr_v = rb.partner_batch_row.view(0u, Shape{R}, DataType::I32);
        Tensor pss_v = rb.partner_state_slot.view(0u, Shape{R}, DataType::I32);
        Tensor wss_v = rb.write_state_slot.view(0u, Shape{R}, DataType::I32);
        Tensor win_v = rb.window_idxs.view(0u, Shape{R, W}, DataType::I32);
        Tensor klen1_v = rb.k_len1.view(0u, Shape{R}, DataType::I32);
        Tensor klen2_v = rb.k_len2.view(0u, Shape{R}, DataType::I32);
        Tensor kstart1_v = rb.k_start1.view(0u, Shape{R}, DataType::I32);
        Tensor kstart2_v = rb.k_start2.view(0u, Shape{R}, DataType::I32);
        Tensor pre_mix_v = rb.prev_ffn_pre.view(0u, Shape{R, hc_mult}, DataType::F32);

        copy_to_device(xfer, std::as_bytes(std::span<const std::uint16_t>{st.embed_host_bf16.data(), R * D}), embed_v);
        copy_to_device(xfer, std::as_bytes(std::span<const std::int32_t>{st.host_meta.positions}), pos_v);
        copy_to_device(xfer, std::as_bytes(std::span<const std::int32_t>{st.host_meta.group_pos2}), gpos2_v);
        copy_to_device(xfer, std::as_bytes(std::span<const std::int32_t>{st.host_meta.swa_write_rows}), swa_w_v);
        copy_to_device(xfer, std::as_bytes(std::span<const std::int32_t>{st.host_meta.comp_write_rows1}), comp1_v);
        copy_to_device(xfer, std::as_bytes(std::span<const std::int32_t>{st.host_meta.comp_write_rows2}), comp2_v);
        copy_to_device(xfer, std::as_bytes(std::span<const std::int32_t>{st.host_meta.partner_batch_row}), pbr_v);
        copy_to_device(xfer, std::as_bytes(std::span<const std::int32_t>{st.host_meta.partner_state_slot}), pss_v);
        copy_to_device(xfer, std::as_bytes(std::span<const std::int32_t>{st.host_meta.write_state_slot}), wss_v);
        copy_to_device(xfer, std::as_bytes(std::span<const std::int32_t>{st.host_meta.window_idxs}), win_v);
        copy_to_device(xfer, std::as_bytes(std::span<const std::int32_t>{st.host_meta.k_len1}), klen1_v);
        copy_to_device(xfer, std::as_bytes(std::span<const std::int32_t>{st.host_meta.k_len2}), klen2_v);
        copy_to_device(xfer, std::as_bytes(std::span<const std::int32_t>{st.host_meta.k_start1}), kstart1_v);
        copy_to_device(xfer, std::as_bytes(std::span<const std::int32_t>{st.host_meta.k_start2}), kstart2_v);
        copy_to_device(xfer, std::as_bytes(std::span<const std::int32_t>{st.active_tokens_host}), rb.active_tokens_dev);
        copy_to_device(
            xfer, std::as_bytes(std::span<const float>{st.identity_pre_mix_host.data(), R * hc_mult}), pre_mix_v);

        rb.meta_ready_event->record(xfer);
        rb.meta_ready_event->wait(comp);

        Tensor streams_a_v = rb.streams_a.view(0u, Shape{R, hc_mult, D}, DataType::F32);
        ops::stream_expand(embed_v, streams_a_v, &comp);
    }

    if (engram != nullptr && !bw.args.engram_layer_ids.empty()) {
        engram->begin_step(inputs.step_id, st.host_meta.session_ids, inputs.token_ids);
    }

    st.step_started = true;
}
void Backbone::run_embed_and_engram_start(
    BackboneStepBuffers& b, engram::EngramStreamer& e, const StepInputs& i, const DebugTapHook* debug) const {
    run_embed_and_engram_start(b, &e, i, debug);
}
void Backbone::run_layer_segment_a(
    int layer,
    BackboneStepBuffers& bufs,
    KvCache& kv_cache,
    engram::EngramStreamer* engram,
    const TapCaptureConfig& taps,
    bool kv_only_for_ced,
    const DebugTapHook* debug) const {
    if (!bufs.state || !bufs.state->step_started) {
        throw std::logic_error("Backbone::run_layer_segment_a: run_embed_and_engram_start must be called first");
    }
    detail::exec_layer_segment_a(*impl_, layer, *bufs.state, kv_cache, engram, taps, kv_only_for_ced, debug);
}
void Backbone::run_layer_segment_a(
    int layer,
    BackboneStepBuffers& b,
    KvCache& kv,
    engram::EngramStreamer& e,
    const TapCaptureConfig& taps,
    bool kv_only_for_ced,
    const DebugTapHook* debug) const {
    run_layer_segment_a(layer, b, kv, &e, taps, kv_only_for_ced, debug);
}
void Backbone::run_layer_routing_and_cold(
    int layer, BackboneStepBuffers& bufs, ColdExpertHook& hook, const DebugTapHook* debug) const {
    if (!bufs.state || !bufs.state->step_started) {
        throw std::logic_error("Backbone::run_layer_routing_and_cold: run_embed_and_engram_start must be called first");
    }
    detail::exec_layer_routing_and_cold(*impl_, layer, *bufs.state, hook, debug);
}
void Backbone::run_layer_segment_b(int layer, BackboneStepBuffers& bufs, const DebugTapHook* debug) const {
    if (!bufs.state || !bufs.state->step_started) {
        throw std::logic_error("Backbone::run_layer_segment_b: run_embed_and_engram_start must be called first");
    }
    detail::exec_layer_segment_b(*impl_, layer, *bufs.state, debug);
}
namespace detail {

void exec_head_segment_compute(
    const BackboneImpl& impl,
    BackboneStepBuffers::State& st,
    std::uint32_t logit_start_row,
    std::uint32_t logit_row_count,
    bool compute_argmax,
    const DebugTapHook* debug) {
    const BackboneWeights& bw = *impl.weights;
    const ModelArgs& args = bw.args;
    const int ws = bw.world_size;
    const auto R = static_cast<std::size_t>(st.host_meta.bucket_rows);
    const auto D = static_cast<std::size_t>(args.dim);
    const auto hc_mult = static_cast<std::size_t>(args.hc_mult > 0 ? args.hc_mult : 4);
    const float norm_eps = static_cast<float>(args.norm_eps);

    const ArMode head_ar = select_head_ar_mode(args, ws, R, st.config.decode_ar_max_bytes);
    if (head_ar != ArMode::None) {
        run_p2p_ar_all_ranks(
            st,
            ws,
            R,
            D,
            [](const RankStepBuffers& rb) -> const Tensor& { return rb.ffn_partial; },
            [](RankStepBuffers& rb) -> Tensor& { return rb.ar_buf; });
    }

    const int last_layer = args.n_layers - 1;
    fire_replicated_debug_tap(debug, last_layer, "ffn.out", st, ws, [&](int r) {
        const auto& rb = st.ranks[static_cast<std::size_t>(r)];
        return (ws == 4 ? rb.ar_buf : rb.ffn_partial).view(0u, Shape{R, D}, DataType::BF16);
    });

    for (int r = 0; r < ws; ++r) {
        RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
        Stream& comp = rb.device->compute_stream();
        Tensor ffn_red_v = (ws == 4 ? rb.ar_buf : rb.ffn_partial).view(0u, Shape{R, D}, DataType::BF16);
        Tensor streams_b_v = rb.streams_b.view(0u, Shape{R, hc_mult, D}, DataType::F32);
        Tensor post_v = rb.prev_ffn_post.view(0u, Shape{R, hc_mult}, DataType::F32);
        Tensor comb_v = rb.prev_ffn_comb.view(0u, Shape{R, hc_mult, hc_mult}, DataType::F32);
        Tensor streams_a_v = rb.streams_a.view(0u, Shape{R, hc_mult, D}, DataType::F32);
        ops::hc_post(ffn_red_v, streams_b_v, post_v, comb_v, streams_a_v, &comp);
    }
    fire_replicated_debug_tap(debug, last_layer, "out", st, ws, [&](int r) {
        return st.ranks[static_cast<std::size_t>(r)].streams_a.view(0u, Shape{R, hc_mult, D}, DataType::F32);
    });

    for (int r = 0; r < ws; ++r) {
        RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
        Stream& comp = rb.device->compute_stream();
        Tensor streams_a_v = rb.streams_a.view(0u, Shape{R, hc_mult, D}, DataType::F32);
        Tensor pre_v = rb.prev_ffn_pre.view(0u, Shape{R, hc_mult}, DataType::F32);
        Tensor hc_pre_v = rb.hc_pre_f32.view(0u, Shape{R, D}, DataType::F32);
        ops::hc_pre(streams_a_v, pre_v, hc_pre_v, &comp);
    }
    fire_replicated_debug_tap(debug, -1, "final.x", st, ws, [&](int r) {
        return st.ranks[static_cast<std::size_t>(r)].hc_pre_f32.view(0u, Shape{R, D}, DataType::F32);
    });

    for (int r = 0; r < ws; ++r) {
        const RankWeights& rw = bw.ranks[static_cast<std::size_t>(r)];
        RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
        Stream& comp = rb.device->compute_stream();
        Tensor hc_pre_v = rb.hc_pre_f32.view(0u, Shape{R, D}, DataType::F32);
        Tensor final_norm_v = rb.final_norm.view(0u, Shape{R, D}, DataType::BF16);
        ops::rmsnorm(hc_pre_v, rw.output_norm, final_norm_v, norm_eps, &comp);
    }
    fire_replicated_debug_tap(debug, -1, "final.norm", st, ws, [&](int r) {
        return st.ranks[static_cast<std::size_t>(r)].final_norm.view(0u, Shape{R, D}, DataType::BF16);
    });

    if (logit_row_count == 0u) {
        return;
    }

    const std::size_t start = static_cast<std::size_t>(logit_start_row);
    const std::size_t count = static_cast<std::size_t>(logit_row_count);
    if (start > R || count > R - start) {
        throw std::invalid_argument(
            "Backbone::run_head_segment: logit row range [" + std::to_string(start) + ", " +
            std::to_string(start + count) + ") exceeds bucket_rows (" + std::to_string(R) + ")");
    }
    if (count > st.config.max_logit_rows) {
        throw std::invalid_argument(
            "Backbone::run_head_segment: row count (" + std::to_string(count) + ") exceeds max_logit_rows (" +
            std::to_string(st.config.max_logit_rows) + ")");
    }

    const std::size_t byte_off = start * D * sizeof(std::uint16_t);
    for (int r = 0; r < ws; ++r) {
        const RankWeights& rw = bw.ranks[static_cast<std::size_t>(r)];
        RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
        Stream& comp = rb.device->compute_stream();
        const auto vloc = static_cast<std::size_t>(rw.vocab_local);

        Tensor normed_slice = rb.final_norm.view(byte_off, Shape{count, D}, DataType::BF16);
        Tensor logits_v = rb.logits_local.view(0u, Shape{count, vloc}, DataType::BF16);
        run_dense_linear_op(normed_slice, normed_slice, rw.output_weight, logits_v, rb, comp);
        if (compute_argmax) {
            Tensor argmax_v = rb.argmax_local_ids.view(0u, Shape{count}, DataType::I32);
            ops::argmax(logits_v, argmax_v, &comp);
        }
    }
}

void exec_head_segment_epilogue(
    const BackboneImpl& impl,
    BackboneStepBuffers::State& st,
    const HeadOutputs& out,
    const DebugTapHook* debug,
    const HeadEpilogueScratch* pinned_scratch) {
    if (out.logit_row_count == 0u) {
        if (out.argmax_ids_host != nullptr) {
            out.argmax_ids_host->clear();
        }
        return;
    }

    const BackboneWeights& bw = *impl.weights;
    const int ws = bw.world_size;
    const auto V = static_cast<std::size_t>(bw.args.vocab_size);
    const std::size_t M = static_cast<std::size_t>(out.logit_row_count);

    if (out.logits_rank0 != nullptr) {
        Tensor& dst = *out.logits_rank0;
        if (!dst.buffer() || dst.layout() != StorageLayout::RowMajor || dst.dtype() != DataType::BF16 ||
            dst.shape() != Shape{M, V} || &dst.device() != st.ranks[0].device) {
            throw std::invalid_argument(
                "Backbone::run_head_segment: logits_rank0 must be RowMajor BF16 [M, vocab_size] on rank 0");
        }
        RankStepBuffers& rb0 = st.ranks[0];
        Stream& comp0 = rb0.device->compute_stream();
        if (ws == 1) {
            amiom::detail::ScopedDevice guard(rb0.device->ordinal());
            AMIOM_HIP_CHECK(hipMemcpyAsync(
                dst.data(),
                rb0.logits_local.data(),
                M * V * sizeof(std::uint16_t),
                hipMemcpyDeviceToDevice,
                comp0.raw()));
        } else {
            const std::size_t dst_pitch = V * sizeof(std::uint16_t);
            for (int r = 0; r < ws; ++r) {
                const RankWeights& rw = bw.ranks[static_cast<std::size_t>(r)];
                RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
                const auto vloc = static_cast<std::size_t>(rw.vocab_local);
                const auto voff = static_cast<std::size_t>(rw.vocab_offset);
                const std::size_t row_bytes = vloc * sizeof(std::uint16_t);
                const std::byte* src_ptr = nullptr;

                if (r == 0) {
                    src_ptr = rb0.logits_local.data();
                } else {
                    rb.peer_ready_event->record(rb.device->compute_stream());
                    rb.peer_ready_event->wait(comp0);
                    Tensor src_v = rb.logits_local.view(0u, Shape{M, vloc}, DataType::BF16);
                    Tensor stage_v = rb0.logits_peer_stage.view(0u, Shape{M, vloc}, DataType::BF16);
                    copy_peer(src_v, stage_v, comp0);
                    src_ptr = stage_v.data();
                }

                amiom::detail::ScopedDevice guard(rb0.device->ordinal());
                AMIOM_HIP_CHECK(hipMemcpy2DAsync(
                    dst.data() + voff * sizeof(std::uint16_t),
                    dst_pitch,
                    src_ptr,
                    row_bytes,
                    row_bytes,
                    M,
                    hipMemcpyDeviceToDevice,
                    comp0.raw()));
            }
        }
    }

    if (out.argmax_ids_host != nullptr) {
        const bool use_pinned_ids =
            pinned_scratch != nullptr && pinned_scratch->argmax_local_ids.size() == static_cast<std::size_t>(ws);
        const bool use_pinned_scalar =
            pinned_scratch != nullptr && pinned_scratch->argmax_scalar_bf16.size() == static_cast<std::size_t>(ws);

        if (ws == 1) {
            RankStepBuffers& rb0 = st.ranks[0];
            Stream& comp0 = rb0.device->compute_stream();
            Stream& xfer0 = rb0.device->transfer_stream();
            Tensor argmax0_v = rb0.argmax_local_ids.view(0u, Shape{M}, DataType::I32);
            rb0.head_ready_event->record(comp0);
            rb0.head_ready_event->wait(xfer0);
            if (use_pinned_ids) {
                const std::span<std::int32_t> dst = pinned_scratch->argmax_local_ids[0].subspan(0u, M);
                copy_to_host(xfer0, argmax0_v, std::as_writable_bytes(dst), true);
                out.argmax_ids_host->assign(dst.begin(), dst.end());
            } else {
                out.argmax_ids_host->resize(M);
                copy_to_host(
                    xfer0, argmax0_v, std::as_writable_bytes(std::span<std::int32_t>{*out.argmax_ids_host}), true);
            }
        } else {
            std::vector<std::int32_t> vocab_offsets(static_cast<std::size_t>(ws), 0);
            std::vector<std::vector<std::int32_t>> local_ids(static_cast<std::size_t>(ws));
            std::vector<std::vector<float>> local_scores(static_cast<std::size_t>(ws));

            for (int r = 0; r < ws; ++r) {
                const auto ru = static_cast<std::size_t>(r);
                const RankWeights& rw = bw.ranks[ru];
                RankStepBuffers& rb = st.ranks[ru];
                Stream& comp = rb.device->compute_stream();
                Stream& xfer = rb.device->transfer_stream();
                const auto vloc = static_cast<std::size_t>(rw.vocab_local);
                vocab_offsets[ru] = rw.vocab_offset;

                rb.head_ready_event->record(comp);
                rb.head_ready_event->wait(xfer);

                Tensor argmax_v = rb.argmax_local_ids.view(0u, Shape{M}, DataType::I32);
                if (use_pinned_ids) {
                    const std::span<std::int32_t> dst = pinned_scratch->argmax_local_ids[ru].subspan(0u, M);
                    copy_to_host(xfer, argmax_v, std::as_writable_bytes(dst), true);
                    local_ids[ru].assign(dst.begin(), dst.end());
                } else {
                    local_ids[ru].resize(M);
                    copy_to_host(xfer, argmax_v, std::as_writable_bytes(std::span<std::int32_t>{local_ids[ru]}), true);
                }

                local_scores[ru].resize(M);
                for (std::size_t m = 0u; m < M; ++m) {
                    const auto lid = static_cast<std::size_t>(local_ids[ru][m]);
                    const std::size_t elem_off = (m * vloc + lid) * sizeof(std::uint16_t);
                    Tensor scalar_v = rb.logits_local.view(elem_off, Shape{1u}, DataType::BF16);
                    std::uint16_t bits = 0u;
                    if (use_pinned_scalar) {
                        const std::span<std::uint16_t> dst = pinned_scratch->argmax_scalar_bf16[ru].subspan(0u, 1u);
                        copy_to_host(xfer, scalar_v, std::as_writable_bytes(dst), true);
                        bits = dst[0];
                    } else {
                        copy_to_host(xfer, scalar_v, std::as_writable_bytes(std::span<std::uint16_t>{&bits, 1u}), true);
                    }
                    local_scores[ru][m] = BFloat16{bits}.to_float();
                }
            }
            *out.argmax_ids_host = merge_sharded_argmax_host(vocab_offsets, local_ids, local_scores);
        }
    }

    if (out.logits_rank0 != nullptr) {
        fire_debug_tap(debug, -1, "logits", *out.logits_rank0);
    }
}

}  // namespace detail

void Backbone::run_head_segment(BackboneStepBuffers& bufs, const HeadOutputs& out, const DebugTapHook* debug) const {
    if (!bufs.state || !bufs.state->step_started) {
        throw std::logic_error("Backbone::run_head_segment: run_embed_and_engram_start must be called first");
    }
    const bool do_argmax = out.compute_argmax || (out.argmax_ids_host != nullptr);
    detail::exec_head_segment_compute(*impl_, *bufs.state, out.logit_start_row, out.logit_row_count, do_argmax, debug);
    detail::exec_head_segment_epilogue(*impl_, *bufs.state, out, debug);
}

void Backbone::forward_step(
    BackboneStepBuffers& bufs,
    KvCache& kv_cache,
    engram::EngramStreamer* engram,
    ColdExpertHook& hook,
    const StepInputs& inputs,
    const HeadOutputs& out,
    const TapCaptureConfig& taps,
    const DebugTapHook* debug) const {
    run_embed_and_engram_start(bufs, engram, inputs, debug);
    const int n_layers = impl_->weights->args.n_layers;
    for (int l = 0; l < n_layers; ++l) {
        run_layer_segment_a(l, bufs, kv_cache, engram, taps, false, debug);
        run_layer_routing_and_cold(l, bufs, hook, debug);
        run_layer_segment_b(l, bufs, debug);
    }
    run_head_segment(bufs, out, debug);

    if (inputs.update_kv_reach) {
        const auto& sids = bufs.state->host_meta.session_ids;
        const int max_s = kv_cache.layer_table().sessions();
        std::vector<std::int64_t> counts(static_cast<std::size_t>(max_s), 0);
        for (std::int32_t s : sids) {
            ++counts[static_cast<std::size_t>(s)];
        }
        for (int s = 0; s < max_s; ++s) {
            if (counts[static_cast<std::size_t>(s)] > 0) {
                kv_cache.on_step_fed(s, counts[static_cast<std::size_t>(s)], inputs.skipped_for_ced);
            }
        }
    }
}

void Backbone::forward_step(
    BackboneStepBuffers& b,
    KvCache& kv,
    engram::EngramStreamer& e,
    ColdExpertHook& h,
    const StepInputs& i,
    const HeadOutputs& o,
    const TapCaptureConfig& t,
    const DebugTapHook* d) const {
    forward_step(b, kv, &e, h, i, o, t, d);
}

void Backbone::lm_head_forward(
    std::span<const Tensor> normed_hidden_per_rank, const HeadOutputs& out, BackboneStepBuffers& bufs) const {
    impl_->lm_head_forward_calls.fetch_add(1u, std::memory_order_relaxed);
    if (!bufs.state) {
        throw std::invalid_argument("Backbone::lm_head_forward: bufs is uninitialized");
    }
    BackboneStepBuffers::State& st = *bufs.state;
    const BackboneWeights& bw = *impl_->weights;
    const int ws = bw.world_size;
    if (normed_hidden_per_rank.size() != static_cast<std::size_t>(ws)) {
        throw std::invalid_argument(
            "Backbone::lm_head_forward: normed_hidden_per_rank size (" + std::to_string(normed_hidden_per_rank.size()) +
            ") != world_size (" + std::to_string(ws) + ")");
    }

    const auto D = static_cast<std::size_t>(bw.args.dim);
    const Tensor& h0 = normed_hidden_per_rank[0];
    if (!h0.buffer() || h0.layout() != StorageLayout::RowMajor || h0.dtype() != DataType::BF16 ||
        h0.shape().rank() != 2u || h0.shape()[1] != D || &h0.device() != st.ranks[0].device) {
        throw std::invalid_argument("Backbone::lm_head_forward: invalid normed_hidden tensor at rank 0");
    }
    const std::size_t M = h0.shape()[0];
    if (M > st.config.max_logit_rows) {
        throw std::invalid_argument(
            "Backbone::lm_head_forward: row count (" + std::to_string(M) + ") exceeds max_logit_rows (" +
            std::to_string(st.config.max_logit_rows) + ")");
    }
    for (int r = 1; r < ws; ++r) {
        const Tensor& h = normed_hidden_per_rank[static_cast<std::size_t>(r)];
        if (!h.buffer() || h.layout() != StorageLayout::RowMajor || h.dtype() != DataType::BF16 ||
            h.shape() != Shape{M, D} || &h.device() != st.ranks[static_cast<std::size_t>(r)].device) {
            throw std::invalid_argument(
                "Backbone::lm_head_forward: invalid normed_hidden tensor at rank " + std::to_string(r));
        }
    }

    if (M == 0u) {
        if (out.argmax_ids_host != nullptr) {
            out.argmax_ids_host->clear();
        }
        return;
    }

    const bool do_argmax = out.compute_argmax || (out.argmax_ids_host != nullptr);
    for (int r = 0; r < ws; ++r) {
        const RankWeights& rw = bw.ranks[static_cast<std::size_t>(r)];
        detail::RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
        Stream& comp = rb.device->compute_stream();
        const auto vloc = static_cast<std::size_t>(rw.vocab_local);

        Tensor logits_v = rb.logits_local.view(0u, Shape{M, vloc}, DataType::BF16);
        detail::run_dense_linear_op(
            normed_hidden_per_rank[static_cast<std::size_t>(r)],
            normed_hidden_per_rank[static_cast<std::size_t>(r)],
            rw.output_weight,
            logits_v,
            rb,
            comp);
        if (do_argmax) {
            Tensor argmax_v = rb.argmax_local_ids.view(0u, Shape{M}, DataType::I32);
            ops::argmax(logits_v, argmax_v, &comp);
        }
    }

    HeadOutputs epilogue_out = out;
    epilogue_out.logit_row_count = static_cast<std::uint32_t>(M);
    detail::exec_head_segment_epilogue(*impl_, st, epilogue_out, nullptr, nullptr);
}

}  // namespace amiom::model
