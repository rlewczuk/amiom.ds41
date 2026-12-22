// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/ced_prefill.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace amiom::model::detail {

HeadOutputs resolve_final_chunk_head_outputs(
    const HeadOutputs& head_out,
    const CedChunk& final_chunk,
    std::int64_t prompt_len,
    std::size_t max_logit_rows,
    std::size_t vocab_size,
    const Device* rank0_device) {
    if (head_out.logit_row_count == 0u) {
        HeadOutputs out = head_out;
        out.logit_start_row = 0u;
        return out;
    }

    const auto count = static_cast<std::int64_t>(head_out.logit_row_count);
    if (count > prompt_len) {
        throw std::invalid_argument(
            "run_ced_prefill: HeadOutputs::logit_row_count (" + std::to_string(count) + ") exceeds prompt_len (" +
            std::to_string(prompt_len) + ")");
    }
    const std::int64_t prompt_start = (head_out.logit_start_row == kLogitStartFromTail)
                                          ? (prompt_len - count)
                                          : static_cast<std::int64_t>(head_out.logit_start_row);
    if (prompt_start < final_chunk.row_begin || prompt_start > prompt_len - count) {
        throw std::invalid_argument(
            "run_ced_prefill: HeadOutputs logit range [" + std::to_string(prompt_start) + ", " +
            std::to_string(prompt_start + count) + ") must lie within final chunk [" +
            std::to_string(final_chunk.row_begin) + ", " + std::to_string(prompt_len) + ")");
    }
    if (static_cast<std::size_t>(count) > max_logit_rows) {
        throw std::invalid_argument(
            "run_ced_prefill: HeadOutputs::logit_row_count (" + std::to_string(count) + ") exceeds max_logit_rows (" +
            std::to_string(max_logit_rows) + ")");
    }
    if (head_out.logits_rank0 != nullptr) {
        const Tensor& dst = *head_out.logits_rank0;
        const Shape expected_shape{static_cast<std::size_t>(count), vocab_size};
        if (!dst.buffer() || dst.layout() != StorageLayout::RowMajor || dst.dtype() != DataType::BF16 ||
            dst.shape() != expected_shape || (rank0_device != nullptr && &dst.device() != rank0_device)) {
            throw std::invalid_argument(
                "run_ced_prefill: HeadOutputs::logits_rank0 must be RowMajor BF16 " + expected_shape.to_string() +
                " on rank 0");
        }
    }

    HeadOutputs resolved = head_out;
    resolved.logit_start_row = static_cast<std::uint32_t>(prompt_start - final_chunk.row_begin);
    return resolved;
}

}  // namespace amiom::model::detail

namespace amiom::model {

namespace {

constexpr std::size_t kDsparkTapLayerCount = 3u;

struct RowSpan {
    std::int64_t begin = 0;
    std::int64_t end = 0;
    bool skip = false;
};

void validate_dspark_taps_out(
    const Tensor* taps_out,
    std::int64_t prompt_len,
    const CedConfig& cfg,
    const ModelArgs& args,
    const Device* rank0_device) {
    if (taps_out == nullptr) {
        return;
    }
    if (cfg.dspark_tap_rows == 0u) {
        throw std::invalid_argument("run_ced_prefill: dspark_taps_out requires cfg.dspark_tap_rows > 0");
    }
    const auto expected_rows =
        static_cast<std::size_t>(std::min<std::int64_t>(prompt_len, static_cast<std::int64_t>(cfg.dspark_tap_rows)));
    const std::size_t expected_cols = kDsparkTapLayerCount * static_cast<std::size_t>(args.dim);
    const Shape expected_shape{expected_rows, expected_cols};
    if (!taps_out->buffer() || taps_out->layout() != StorageLayout::RowMajor || taps_out->dtype() != DataType::BF16 ||
        taps_out->shape() != expected_shape || (rank0_device != nullptr && &taps_out->device() != rank0_device)) {
        throw std::invalid_argument(
            "run_ced_prefill: dspark_taps_out must be RowMajor BF16 " + expected_shape.to_string() + " on rank 0");
    }
}

}  // namespace

std::int64_t ced_exact_tail_rows(const ModelArgs& args, const SkipLayout& layout) {
    if (args.n_layers <= 0) {
        throw std::invalid_argument(
            "ced_exact_tail_rows: ModelArgs::n_layers must be positive, got " + std::to_string(args.n_layers));
    }
    if (args.window_size <= 1) {
        throw std::invalid_argument(
            "ced_exact_tail_rows: ModelArgs::window_size must be > 1, got " + std::to_string(args.window_size));
    }
    if (layout.source < 0 || layout.source >= args.n_layers) {
        throw std::invalid_argument(
            "ced_exact_tail_rows: SkipLayout::source (" + std::to_string(layout.source) + ") outside [0, " +
            std::to_string(args.n_layers) + ")");
    }
    return 1 + (std::int64_t{args.n_layers} - std::int64_t{layout.source}) * (std::int64_t{args.window_size} - 1);
}

std::int64_t ced_kv_reach_lag(const ModelArgs& args, const SkipLayout& layout, const CedConfig& cfg) {
    const std::int64_t exact_tail = ced_exact_tail_rows(args, layout);
    if (!cfg.enable_ced) {
        return 0;
    }
    return std::max<std::int64_t>(0, exact_tail - std::int64_t{args.window_size});
}

CedChunkPlan plan_ced_prefill(
    std::int64_t prompt_len,
    std::uint32_t chunk_tokens,
    std::span<const std::int64_t> full_from_positions,
    const CedConfig& cfg,
    const ModelArgs& args,
    const SkipLayout& layout) {
    if (prompt_len <= 0) {
        throw std::invalid_argument("plan_ced_prefill: prompt_len must be positive, got " + std::to_string(prompt_len));
    }
    if (chunk_tokens == 0u) {
        throw std::invalid_argument("plan_ced_prefill: chunk_tokens must be positive");
    }
    if (cfg.prefill_keep_tokens < kMinPrefillKeepTokens) {
        throw std::invalid_argument(
            "plan_ced_prefill: prefill_keep_tokens (" + std::to_string(cfg.prefill_keep_tokens) +
            ") must be >= " + std::to_string(kMinPrefillKeepTokens));
    }
    if (cfg.sweep_tokens == 0u) {
        throw std::invalid_argument("plan_ced_prefill: sweep_tokens must be positive");
    }
    if (cfg.enable_ced && cfg.dspark_tap_rows > cfg.prefill_keep_tokens) {
        throw std::invalid_argument(
            "plan_ced_prefill: dspark_tap_rows (" + std::to_string(cfg.dspark_tap_rows) +
            ") exceeds prefill_keep_tokens (" + std::to_string(cfg.prefill_keep_tokens) + ")");
    }

    const std::int64_t exact_tail = ced_exact_tail_rows(args, layout);
    const std::int64_t lag = ced_kv_reach_lag(args, layout, cfg);

    std::vector<std::int64_t> restore_points;
    restore_points.reserve(full_from_positions.size());
    for (const std::int64_t r : full_from_positions) {
        if (r <= 0 || r > prompt_len) {
            throw std::invalid_argument(
                "plan_ced_prefill: full_from_positions entry " + std::to_string(r) + " outside (0, " +
                std::to_string(prompt_len) + "]");
        }
        restore_points.push_back(r);
    }
    std::sort(restore_points.begin(), restore_points.end());
    restore_points.erase(std::unique(restore_points.begin(), restore_points.end()), restore_points.end());

    const auto keep = static_cast<std::int64_t>(cfg.prefill_keep_tokens);
    std::vector<RowSpan> raw_spans;

    if (!cfg.enable_ced || prompt_len <= keep) {
        raw_spans.push_back(RowSpan{.begin = 0, .end = prompt_len, .skip = false});
    } else {
        std::vector<RowSpan> full_intervals;
        full_intervals.reserve(restore_points.size() + 1u);
        for (const std::int64_t r : restore_points) {
            full_intervals.push_back(RowSpan{.begin = std::max<std::int64_t>(0, r - keep), .end = r, .skip = false});
        }
        full_intervals.push_back(
            RowSpan{.begin = std::max<std::int64_t>(0, prompt_len - keep), .end = prompt_len, .skip = false});

        std::sort(full_intervals.begin(), full_intervals.end(), [](const RowSpan& a, const RowSpan& b) {
            return (a.begin != b.begin) ? (a.begin < b.begin) : (a.end < b.end);
        });

        std::vector<RowSpan> merged;
        merged.reserve(full_intervals.size());
        for (const RowSpan& iv : full_intervals) {
            if (merged.empty() || iv.begin > merged.back().end) {
                merged.push_back(iv);
            } else {
                merged.back().end = std::max(merged.back().end, iv.end);
            }
        }

        std::int64_t cursor = 0;
        for (const RowSpan& iv : merged) {
            if (cursor < iv.begin) {
                raw_spans.push_back(RowSpan{.begin = cursor, .end = iv.begin, .skip = true});
            }
            raw_spans.push_back(iv);
            cursor = iv.end;
        }
    }

    // Split full spans at every requested Restore Point R so R ends a chunk cleanly.
    std::vector<RowSpan> spans;
    spans.reserve(raw_spans.size() + restore_points.size());
    for (const RowSpan& sp : raw_spans) {
        if (sp.skip || restore_points.empty()) {
            spans.push_back(sp);
            continue;
        }
        std::int64_t cur = sp.begin;
        for (const std::int64_t r : restore_points) {
            if (r > cur && r < sp.end) {
                spans.push_back(RowSpan{.begin = cur, .end = r, .skip = false});
                cur = r;
            }
        }
        spans.push_back(RowSpan{.begin = cur, .end = sp.end, .skip = false});
    }

    CedChunkPlan plan;
    plan.prompt_len = prompt_len;
    plan.exact_tail_rows = exact_tail;
    plan.kv_reach_lag = lag;

    const std::int64_t tap_window_begin =
        (cfg.dspark_tap_rows > 0u)
            ? std::max<std::int64_t>(0, prompt_len - static_cast<std::int64_t>(cfg.dspark_tap_rows))
            : prompt_len;

    for (const RowSpan& sp : spans) {
        std::int64_t pos = sp.begin;
        while (pos < sp.end) {
            const auto count = static_cast<std::uint32_t>(
                std::min<std::int64_t>(sp.end - pos, static_cast<std::int64_t>(chunk_tokens)));
            CedChunk chunk{
                .row_begin = pos,
                .row_count = count,
                .skip_upper_layers = sp.skip,
            };

            if (cfg.dspark_tap_rows > 0u) {
                const std::int64_t ov_begin = std::max(pos, tap_window_begin);
                const std::int64_t ov_end = std::min(pos + static_cast<std::int64_t>(count), prompt_len);
                if (ov_begin < ov_end) {
                    chunk.tap_start_row = static_cast<std::uint32_t>(ov_begin - pos);
                    chunk.tap_row_count = static_cast<std::uint32_t>(ov_end - ov_begin);
                    chunk.tap_dst_row = static_cast<std::uint32_t>(ov_begin - tap_window_begin);
                }
            }

            if (chunk.skip_upper_layers) {
                plan.skipped_rows += chunk.row_count;
            }
            plan.chunks.push_back(chunk);
            pos += chunk.row_count;
        }
    }

    plan.chunks.back().run_head = true;
    return plan;
}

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
    Tensor* dspark_taps_out,
    CedStats* stats_out,
    const ChunkExecutorFn* custom_chunk_exec) {
    if (inputs.token_ids.empty()) {
        throw std::invalid_argument("run_ced_prefill: token_ids must be non-empty");
    }
    if (inputs.start_pos < 0) {
        throw std::invalid_argument(
            "run_ced_prefill: start_pos must be non-negative, got " + std::to_string(inputs.start_pos));
    }

    const auto prompt_len = static_cast<std::int64_t>(inputs.token_ids.size());
    const LayerTable& table = kv.layer_table();
    if (prompt_len > table.context_length() || inputs.start_pos > table.context_length() - prompt_len) {
        throw std::invalid_argument(
            "run_ced_prefill: start_pos=" + std::to_string(inputs.start_pos) +
            ", prompt_len=" + std::to_string(prompt_len) + " exceeds KvCache context_length (" +
            std::to_string(table.context_length()) + ")");
    }
    if (static_cast<std::size_t>(inputs.start_pos + prompt_len) > backbone.max_rope_positions()) {
        throw std::out_of_range(
            "run_ced_prefill: end position " + std::to_string(inputs.start_pos + prompt_len) +
            " exceeds Backbone::max_rope_positions (" + std::to_string(backbone.max_rope_positions()) + ")");
    }
    if (session_id < 0 || session_id >= table.sessions()) {
        throw std::invalid_argument(
            "run_ced_prefill: session_id " + std::to_string(session_id) + " outside [0, " +
            std::to_string(table.sessions()) + ")");
    }
    if (kv_reach != nullptr) {
        (void)kv_reach->position(session_id);
    }
    if (!bufs.state || bufs.world_size() != backbone.world_size() || bufs.max_rows() == 0u) {
        throw std::invalid_argument("run_ced_prefill: BackboneStepBuffers must be initialized for Backbone world_size");
    }
    const LayerTable& bufs_table = bufs.layer_table();
    if (bufs_table.sessions() != table.sessions() || bufs_table.context_length() != table.context_length() ||
        bufs_table.ring_slots() != table.ring_slots()) {
        throw std::invalid_argument(
            "run_ced_prefill: BackboneStepBuffers::layer_table() does not match KvCache::layer_table() "
            "(sessions/context_length/ring_slots)");
    }
    const ModelArgs& args = backbone.args();
    const bool allow_debug_engram = (inputs.debug != nullptr) && static_cast<bool>(inputs.debug->on_point_mut);
    if (engram == nullptr && !args.engram_layer_ids.empty() && !allow_debug_engram) {
        throw std::invalid_argument(
            "run_ced_prefill: non-null EngramStreamer required when engram_layer_ids is non-empty");
    }
    if (custom_chunk_exec != nullptr && !(*custom_chunk_exec)) {
        throw std::invalid_argument("run_ced_prefill: custom_chunk_exec must be non-empty when provided");
    }

    const SkipLayout layout = skip_layout(args);
    const CedChunkPlan plan =
        plan_ced_prefill(prompt_len, inputs.chunk_tokens, inputs.full_from_positions, cfg, args, layout);

    std::uint32_t max_chunk_rows = 0u;
    for (const CedChunk& chunk : plan.chunks) {
        if (static_cast<std::size_t>(chunk.row_count) > bufs.max_rows()) {
            throw std::invalid_argument(
                "run_ced_prefill: chunk row_count (" + std::to_string(chunk.row_count) +
                ") exceeds BackboneStepBuffers::max_rows (" + std::to_string(bufs.max_rows()) + ")");
        }
        const std::int64_t chunk_ring_slots =
            (table.sessions() > 1 && chunk.row_count <= 32u) ? table.session_ring_slots() : table.ring_slots();
        if (static_cast<std::int64_t>(chunk.row_count) + static_cast<std::int64_t>(args.window_size) - 1 >
            chunk_ring_slots) {
            throw std::invalid_argument(
                "run_ced_prefill: chunk row_count (" + std::to_string(chunk.row_count) + ") + window_size - 1 (" +
                std::to_string(args.window_size - 1) + ") exceeds SWA ring_slots (" + std::to_string(chunk_ring_slots) +
                ")");
        }
        max_chunk_rows = std::max(max_chunk_rows, chunk.row_count);
    }

    const BackboneWeights& weights = backbone.weights();
    const Device* rank0_device = weights.ranks[0].device;
    validate_dspark_taps_out(dspark_taps_out, prompt_len, cfg, args, rank0_device);

    const HeadOutputs final_head_out = detail::resolve_final_chunk_head_outputs(
        head_out,
        plan.chunks.back(),
        prompt_len,
        bufs.max_logit_rows(),
        static_cast<std::size_t>(args.vocab_size),
        rank0_device);

    std::vector<std::int32_t> session_ids_buf(max_chunk_rows, static_cast<std::int32_t>(session_id));

    CedStats stats{};
    stats.total_rows = prompt_len;

    for (std::size_t ci = 0u; ci < plan.chunks.size(); ++ci) {
        const CedChunk& chunk = plan.chunks[ci];
        TapCaptureConfig tap_cfg{};
        if (dspark_taps_out != nullptr && chunk.tap_row_count > 0u) {
            tap_cfg.l37_39_taps = dspark_taps_out;
            tap_cfg.tap_start_row = chunk.tap_start_row;
            tap_cfg.tap_row_count = chunk.tap_row_count;
            tap_cfg.tap_dst_row = chunk.tap_dst_row;
        }

        const auto t0 = std::chrono::steady_clock::now();
        if (custom_chunk_exec != nullptr) {
            (*custom_chunk_exec)(chunk, tap_cfg);
        } else {
            const StepInputs step_in{
                .step_id = inputs.step_id_base + static_cast<std::uint64_t>(ci),
                .bucket_rows = static_cast<int>(chunk.row_count),
                .token_ids = inputs.token_ids.subspan(static_cast<std::size_t>(chunk.row_begin), chunk.row_count),
                .session_ids = std::span<const std::int32_t>{session_ids_buf.data(), chunk.row_count},
                .positions = {},
                .start_pos = inputs.start_pos + chunk.row_begin,
                .update_kv_reach = false,
                .skipped_for_ced = chunk.skip_upper_layers,
                .prompt_tokens = static_cast<std::int32_t>(
                    inputs.start_pos + chunk.row_begin + static_cast<std::int64_t>(chunk.row_count)),
            };

            backbone.run_embed_and_engram_start(bufs, engram, step_in, inputs.debug);
            for (int l = 0; l < layout.source; ++l) {
                backbone.run_layer_segment_a(l, bufs, kv, engram, {}, false, inputs.debug);
                backbone.run_layer_routing_and_cold(l, bufs, cold_hook, inputs.debug);
                backbone.run_layer_segment_b(l, bufs, inputs.debug);
            }

            if (chunk.skip_upper_layers) {
                backbone.run_layer_segment_a(layout.source, bufs, kv, engram, {}, true, inputs.debug);
            } else {
                for (int l = layout.source; l < args.n_layers; ++l) {
                    backbone.run_layer_segment_a(l, bufs, kv, engram, tap_cfg, false, inputs.debug);
                    backbone.run_layer_routing_and_cold(l, bufs, cold_hook, inputs.debug);
                    backbone.run_layer_segment_b(l, bufs, inputs.debug);
                }
                if (chunk.run_head) {
                    backbone.run_head_segment(bufs, final_head_out, inputs.debug);
                }
            }

            // Synchronize compute streams before the next chunk's transfer_stream uploads new step
            // metadata into BackboneStepBuffers, and to record accurate per-phase GPU wall time.
            for (int r = 0; r < weights.world_size; ++r) {
                weights.ranks[static_cast<std::size_t>(r)].device->compute_stream().synchronize();
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        kv.on_step_fed(session_id, static_cast<std::int64_t>(chunk.row_count), chunk.skip_upper_layers);
        if (kv_reach != nullptr) {
            kv_reach->fed(session_id, static_cast<std::int64_t>(chunk.row_count), chunk.skip_upper_layers);
        }

        if (chunk.skip_upper_layers) {
            stats.skipped_rows += chunk.row_count;
            ++stats.chunks_skipped;
            stats.skip_phase_ms += elapsed_ms;
        } else {
            stats.full_rows += chunk.row_count;
            ++stats.chunks_full;
            stats.tail_phase_ms += elapsed_ms;
        }
        if (dspark_taps_out != nullptr) {
            stats.tap_rows_captured += chunk.tap_row_count;
        }
    }

    if (stats_out != nullptr) {
        *stats_out = stats;
    }
}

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
    Tensor* dspark_taps_out,
    CedStats* stats_out,
    const ChunkExecutorFn* custom_chunk_exec) {
    run_ced_prefill(
        backbone,
        bufs,
        kv,
        &engram,
        cold_hook,
        kv_reach,
        session_id,
        inputs,
        head_out,
        cfg,
        dspark_taps_out,
        stats_out,
        custom_chunk_exec);
}

}  // namespace amiom::model
