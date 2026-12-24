// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/layer_exec.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include "amiom/error.hpp"
#include "amiom/ops/add.hpp"
#include "amiom/ops/engram_add.hpp"
#include "amiom/ops/index_candidates.hpp"
#include "amiom/ops/indexer_score.hpp"
#include "amiom/ops/linear.hpp"
#include "amiom/ops/mhc.hpp"
#include "amiom/ops/moe_ggml_quants.hpp"
#include "amiom/ops/moe_mxfp4.hpp"
#include "amiom/ops/p2p_ar.hpp"
#include "amiom/ops/rmsnorm.hpp"
#include "amiom/ops/rope.hpp"
#include "amiom/ops/rounding.hpp"
#include "amiom/ops/router_act.hpp"
#include "amiom/ops/silu_glu.hpp"
#include "amiom/ops/sparse_attn.hpp"
#include "amiom/ops/stream_mean.hpp"
#include "amiom/ops/topk.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::model::detail {

namespace {

[[nodiscard]] const Tensor& rope_table_for_layer(const BackboneImpl::RankRuntime& rt, int compress_ratio) noexcept {
    return (compress_ratio > 0) ? rt.rope_compressed : rt.rope_window;
}

void copy_swa_ring_spans(
    const Tensor& swa_ring, std::size_t row_bytes, std::span<const SwaRingCopySpan> spans, Device& dev, Stream& comp) {
    if (spans.empty()) {
        return;
    }
    amiom::detail::ScopedDevice guard(dev.ordinal());
    for (const SwaRingCopySpan& s : spans) {
        const std::byte* src_ptr = swa_ring.data() + static_cast<std::size_t>(s.src_row) * row_bytes;
        std::byte* dst_ptr = swa_ring.data() + static_cast<std::size_t>(s.dst_row) * row_bytes;
        const std::size_t bytes = static_cast<std::size_t>(s.row_count) * row_bytes;
        AMIOM_HIP_CHECK(hipMemcpyAsync(dst_ptr, src_ptr, bytes, hipMemcpyDeviceToDevice, comp.raw()));
    }
}

// In CompactFp4Fp8, kv_cache.write_* fuses activation rounding into packing, whereas golden taps
// capture the post-quant rounded BF16 values. Round rank 0 into a dead scratch view for on_point
// so read-only taps never mutate the buffer passed to kv_cache.write_* (zero observer effect).
template <typename TensorAtRankFn>
void fire_kv_debug_tap(
    const DebugTapHook* debug,
    int layer,
    std::string_view point,
    KvMode kv_mode,
    ops::RoundingMode round_mode,
    std::size_t round_block,
    BackboneStepBuffers::State& st,
    int ws,
    const Tensor& scratch_rank0,
    TensorAtRankFn&& tensor_at_rank) {
    if (debug == nullptr || !debug->active()) {
        return;
    }
    if (kv_mode != KvMode::CompactFp4Fp8) {
        fire_replicated_debug_tap(debug, layer, point, st, ws, std::forward<TensorAtRankFn>(tensor_at_rank));
        return;
    }
    if (debug->on_point) {
        RankStepBuffers& rb0 = st.ranks[0];
        Stream& comp0 = rb0.device->compute_stream();
        Tensor t0 = tensor_at_rank(0);
        Tensor rounded = scratch_rank0;
        ops::round_activations(t0, round_mode, round_block, rounded, &comp0);
        debug->on_point(layer, point, rounded);
    }
    if (debug->on_point_mut) {
        const DebugTapHook mut_only{.on_point = {}, .on_point_mut = debug->on_point_mut};
        fire_replicated_debug_tap(&mut_only, layer, point, st, ws, std::forward<TensorAtRankFn>(tensor_at_rank));
    }
}

void exec_kv_source_compressor_and_writes(
    const BackboneImpl& impl,
    int layer,
    const models::deepseek::LayerInfo& info,
    BackboneStepBuffers::State& st,
    KvCache& kv_cache,
    const DebugTapHook* debug) {
    const BackboneWeights& bw = *impl.weights;
    const ModelArgs& args = bw.args;
    const int ws = bw.world_size;

    const auto R = static_cast<std::size_t>(st.host_meta.bucket_rows);
    const auto D = static_cast<std::size_t>(args.dim);
    const auto HD = static_cast<std::size_t>(args.head_dim);
    const auto ID = static_cast<std::size_t>(args.index_head_dim);
    const auto hc_mult = static_cast<std::size_t>(args.hc_mult > 0 ? args.hc_mult : 4);
    const float norm_eps = static_cast<float>(args.norm_eps);

    for (int rank = 0; rank < ws; ++rank) {
        const LayerWeights& lw = bw.ranks[static_cast<std::size_t>(rank)].layers[static_cast<std::size_t>(layer)];
        const auto& rt = impl.ranks[static_cast<std::size_t>(rank)];
        RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(rank)];
        Stream& comp = rb.device->compute_stream();

        Tensor attn_x_v = rb.attn_x.view(0u, Shape{R, D}, DataType::BF16);
        Tensor latent_v = rb.latent.view(0u, Shape{R, HD}, DataType::BF16);

        if (info.compress_ratio == 1) {
            Tensor comp_raw_v = rb.comp_pooled_bf16.view(0u, Shape{R, HD}, DataType::BF16);
            ops::linear(attn_x_v, lw.comp_wkv, comp_raw_v, &comp, &rb.linear_ws);
            ops::rmsnorm(comp_raw_v, lw.comp_norm, latent_v, norm_eps, &comp);
        } else {
            // Ratio-2 compressor runs in F32 (ref/model.py): widen BF16 attn_x -> F32 via stream_expand + stream_mean.
            Tensor exp_v = rb.attn_x_f32_expand.view(0u, Shape{R, hc_mult, D}, DataType::F32);
            Tensor attn_x_f32_v = rb.attn_x_f32.view(0u, Shape{R, D}, DataType::F32);
            Tensor comp_kv_v = rb.comp_kv_f32.view(0u, Shape{R, HD}, DataType::F32);
            Tensor comp_score_v = rb.comp_score_f32.view(0u, Shape{R, HD}, DataType::F32);
            Tensor comp_pooled_v = rb.comp_pooled_bf16.view(0u, Shape{R, HD}, DataType::BF16);
            Tensor pbr_v = rb.partner_batch_row.view(0u, Shape{R}, DataType::I32);
            Tensor pss_v = rb.partner_state_slot.view(0u, Shape{R}, DataType::I32);
            Tensor wss_v = rb.write_state_slot.view(0u, Shape{R}, DataType::I32);

            ops::stream_expand(attn_x_v, exp_v, &comp);
            ops::stream_mean(exp_v, attn_x_f32_v, &comp);
            ops::linear(
                attn_x_f32_v, rt.comp_wkv_f32[static_cast<std::size_t>(layer)], comp_kv_v, &comp, &rb.linear_ws);
            ops::linear(
                attn_x_f32_v, rt.comp_wgate_f32[static_cast<std::size_t>(layer)], comp_score_v, &comp, &rb.linear_ws);
            kv_cache.pool_compressor(rank, layer, comp_kv_v, comp_score_v, pbr_v, pss_v, wss_v, comp_pooled_v, &comp);
            ops::rmsnorm(comp_pooled_v, lw.comp_norm, latent_v, norm_eps, &comp);
        }
    }
    fire_replicated_debug_tap(debug, layer, "attn.latent", st, ws, [&](int r) {
        return st.ranks[static_cast<std::size_t>(r)].latent.view(0u, Shape{R, HD}, DataType::BF16);
    });

    // Indexer-K uses un-roped latent -> wk -> k_norm -> RoPE -> pack+write to index_k.
    for (int rank = 0; rank < ws; ++rank) {
        const LayerWeights& lw = bw.ranks[static_cast<std::size_t>(rank)].layers[static_cast<std::size_t>(layer)];
        const auto& rt = impl.ranks[static_cast<std::size_t>(rank)];
        RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(rank)];
        Stream& comp = rb.device->compute_stream();

        Tensor latent_v = rb.latent.view(0u, Shape{R, HD}, DataType::BF16);
        Tensor idx_k_raw_v = rb.idx_k_raw.view(0u, Shape{R, ID}, DataType::BF16);
        Tensor idx_k_v = rb.idx_k.view(0u, Shape{R, ID}, DataType::BF16);
        Tensor rope_pos_v = (info.compress_ratio == 1 ? rb.positions : rb.group_pos2).view(0u, Shape{R}, DataType::I32);

        ops::linear(latent_v, lw.idx_wk, idx_k_raw_v, &comp, &rb.linear_ws);
        ops::rmsnorm(idx_k_raw_v, lw.idx_k_norm, idx_k_v, norm_eps, &comp);
        ops::rope(idx_k_v, rt.rope_compressed, rope_pos_v, idx_k_v, false, &comp);
    }
    fire_kv_debug_tap(
        debug,
        layer,
        "indexer.k",
        kv_cache.mode(),
        ops::RoundingMode::Fp4E8m0,
        32u,
        st,
        ws,
        st.ranks[0].idx_k_raw.view(0u, Shape{R, ID}, DataType::BF16),
        [&](int r) { return st.ranks[static_cast<std::size_t>(r)].idx_k.view(0u, Shape{R, ID}, DataType::BF16); });

    // Write Indexer-K and compute RoPE(latent) for Global compressed KV.
    for (int rank = 0; rank < ws; ++rank) {
        const auto& rt = impl.ranks[static_cast<std::size_t>(rank)];
        RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(rank)];
        Stream& comp = rb.device->compute_stream();

        Tensor idx_k_v = rb.idx_k.view(0u, Shape{R, ID}, DataType::BF16);
        Tensor latent_v = rb.latent.view(0u, Shape{R, HD}, DataType::BF16);
        Tensor latent_roped_v = rb.latent_roped.view(0u, Shape{R, HD}, DataType::BF16);
        Tensor rope_pos_v = (info.compress_ratio == 1 ? rb.positions : rb.group_pos2).view(0u, Shape{R}, DataType::I32);
        Tensor comp_write_rows_v =
            (info.compress_ratio == 1 ? rb.comp_write_rows1 : rb.comp_write_rows2).view(0u, Shape{R}, DataType::I32);

        kv_cache.write_index_k(rank, layer, idx_k_v, comp_write_rows_v, 0, rb.kv_scratch, &comp);
        ops::rope(latent_v, rt.rope_compressed, rope_pos_v, latent_roped_v, false, &comp);
    }
    fire_kv_debug_tap(
        debug,
        layer,
        "attn.compress_kv",
        kv_cache.mode(),
        ops::RoundingMode::Fp4E4m3,
        16u,
        st,
        ws,
        st.ranks[0].wkv_raw.view(0u, Shape{R, HD}, DataType::BF16),
        [&](int r) {
            return st.ranks[static_cast<std::size_t>(r)].latent_roped.view(0u, Shape{R, HD}, DataType::BF16);
        });

    for (int rank = 0; rank < ws; ++rank) {
        RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(rank)];
        Stream& comp = rb.device->compute_stream();
        Tensor latent_roped_v = rb.latent_roped.view(0u, Shape{R, HD}, DataType::BF16);
        Tensor comp_write_rows_v =
            (info.compress_ratio == 1 ? rb.comp_write_rows1 : rb.comp_write_rows2).view(0u, Shape{R}, DataType::I32);
        kv_cache.write_compressed_kv(rank, layer, latent_roped_v, comp_write_rows_v, 0, rb.kv_scratch, &comp);
    }
}

void exec_engram_compute(
    const BackboneImpl& impl, int layer, BackboneStepBuffers::State& st, const DebugTapHook* debug) {
    const BackboneWeights& bw = *impl.weights;
    const ModelArgs& args = bw.args;
    const int ws = bw.world_size;

    const auto R = static_cast<std::size_t>(st.host_meta.bucket_rows);
    const auto D = static_cast<std::size_t>(args.dim);
    const auto hc_mult = static_cast<std::size_t>(args.hc_mult > 0 ? args.hc_mult : 4);
    const float norm_eps = static_cast<float>(args.norm_eps);

    const std::size_t engram_in_dim = bw.ranks[0].layers[static_cast<std::size_t>(layer)].engram_wkv.shape()[1];
    fire_replicated_debug_tap(debug, layer, "engram.rows", st, ws, [&](int r) {
        return st.ranks[static_cast<std::size_t>(r)].engram_rows_pad.view(0u, Shape{R, engram_in_dim}, DataType::BF16);
    });

    for (int rank = 0; rank < ws; ++rank) {
        const LayerWeights& lw = bw.ranks[static_cast<std::size_t>(rank)].layers[static_cast<std::size_t>(layer)];
        RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(rank)];
        Stream& comp = rb.device->compute_stream();
        const std::size_t engram_in = lw.engram_wkv.shape()[1];

        Tensor rows_for_wkv = rb.engram_rows_pad.view(0u, Shape{R, engram_in}, DataType::BF16);
        Tensor engram_kv_v = rb.engram_kv.view(0u, Shape{R, (hc_mult + 1u) * D}, DataType::BF16);
        if (lw.engram_wkv.kind == DenseMatrixWeight::Kind::Bf16) {
            if (bw.emulate_fp8_activations) {
                ops::round_activations(rows_for_wkv, ops::RoundingMode::Fp8E8m0, 32u, rows_for_wkv, &comp);
            }
            ops::linear(rows_for_wkv, lw.engram_wkv.raw, engram_kv_v, &comp, &rb.linear_ws);
        } else {
            run_dense_linear_op(rows_for_wkv, rows_for_wkv, lw.engram_wkv, engram_kv_v, rb, comp);
        }
    }

    fire_replicated_debug_tap(debug, layer, "engram.kv", st, ws, [&](int r) {
        return st.ranks[static_cast<std::size_t>(r)].engram_kv.view(0u, Shape{R, (hc_mult + 1u) * D}, DataType::BF16);
    });

    for (int rank = 0; rank < ws; ++rank) {
        const LayerWeights& lw = bw.ranks[static_cast<std::size_t>(rank)].layers[static_cast<std::size_t>(layer)];
        RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(rank)];
        Stream& comp = rb.device->compute_stream();

        Tensor streams_a_v = rb.streams_a.view(0u, Shape{R, hc_mult, D}, DataType::F32);
        Tensor engram_kv_v = rb.engram_kv.view(0u, Shape{R, (hc_mult + 1u) * D}, DataType::BF16);
        ops::engram_add(
            streams_a_v,
            engram_kv_v,
            lw.engram_q_weight,
            lw.engram_k_weight,
            streams_a_v,
            nullptr,
            ops::EngramAddParams{.eps = norm_eps},
            &comp);
    }
}

}  // namespace

void fire_debug_tap(const DebugTapHook* debug, int layer, std::string_view point, Tensor& t) {
    if (debug == nullptr) {
        return;
    }
    if (debug->on_point) {
        debug->on_point(layer, point, t);
    }
    if (debug->on_point_mut) {
        debug->on_point_mut(layer, point, t);
    }
}

void run_dense_linear_op(
    const Tensor& a_unrounded,
    const Tensor& a_bf16,
    const DenseMatrixWeight& w,
    Tensor& out,
    Tensor& act_fp8_codes,
    Tensor& act_fp8_scales,
    Tensor& moe_ws,
    Tensor& linear_ws,
    Stream& stream) {
    if (w.kind == DenseMatrixWeight::Kind::Fp8) {
        const std::size_t rows = a_unrounded.shape()[0];
        const std::size_t k = a_unrounded.shape()[1];
        Tensor codes = act_fp8_codes.view(0u, Shape{rows, k}, DataType::F8_E4M3);
        Tensor scales = act_fp8_scales.view(0u, Shape{rows, k / 32u}, DataType::U8);
        ops::quantize_activations(a_unrounded, ops::RoundingMode::Fp8E8m0, 32u, codes, scales, &stream);
        ops::linear_fp8(codes, scales, w.fp8.codes, w.fp8.scales, out, &stream);
    } else if (w.kind == DenseMatrixWeight::Kind::GgmlQuant) {
        ops::quant_gemm(a_unrounded, w.raw, out, &moe_ws, &stream);
    } else {
        ops::linear(a_bf16, w.raw, out, &stream, &linear_ws);
    }
}

void run_dense_linear_op(
    const Tensor& a_unrounded,
    const Tensor& a_bf16,
    const DenseMatrixWeight& w,
    Tensor& out,
    RankStepBuffers& rb,
    Stream& stream) {
    run_dense_linear_op(
        a_unrounded, a_bf16, w, out, rb.act_fp8_codes, rb.act_fp8_scales, rb.moe_ws, rb.linear_ws, stream);
}

void run_p2p_ar_all_ranks(
    BackboneStepBuffers::State& st,
    int world_size,
    std::size_t rows,
    std::size_t dim,
    const Tensor& (*src_fn)(const RankStepBuffers&),
    Tensor& (*dst_fn)(RankStepBuffers&)) {
    if (world_size != 4 || rows == 0u) {
        return;
    }
    if (ar_payload_fits_bytes(rows, dim, st.config.decode_ar_max_bytes)) {
        for (int r = 0; r < world_size; ++r) {
            RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
            Tensor src_v = src_fn(rb).view(0u, Shape{rows, dim}, DataType::BF16);
            Tensor dst_v = dst_fn(rb).view(0u, Shape{rows, dim}, DataType::BF16);
            ops::p2p_allreduce(*st.decode_ar_ctx, r, src_v, dst_v, &rb.device->compute_stream());
        }
        return;
    }

    const std::vector<ArRowSlice> slices = plan_p2p_ar_slices(rows, dim, st.config.prefill_ar_max_bytes);
    for (const ArRowSlice& s : slices) {
        for (int r = 0; r < world_size; ++r) {
            RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
            Tensor src_v = src_fn(rb).view(s.byte_offset, Shape{s.row_count, dim}, DataType::BF16);
            Tensor dst_v = dst_fn(rb).view(s.byte_offset, Shape{s.row_count, dim}, DataType::BF16);
            ops::p2p_allreduce(*st.prefill_ar_ctx, r, src_v, dst_v, &rb.device->compute_stream());
        }
    }
}

void exec_layer_segment_a_pre_engram(
    const BackboneImpl& impl,
    int layer,
    BackboneStepBuffers::State& st,
    bool kv_only_for_ced,
    const DebugTapHook* debug) {
    const BackboneWeights& bw = *impl.weights;
    const ModelArgs& args = bw.args;
    const int ws = bw.world_size;
    (void)plan_layer_segments(st.layer_table, layer, kv_only_for_ced, false);

    const auto R = static_cast<std::size_t>(st.host_meta.bucket_rows);
    const auto D = static_cast<std::size_t>(args.dim);
    const auto hc_mult = static_cast<std::size_t>(args.hc_mult > 0 ? args.hc_mult : 4);
    const bool debug_active = (debug != nullptr) && debug->active();
    const LayerArScheduleEntry ar_plan =
        select_layer_ar_modes(args, layer, ws, R, st.config.decode_ar_max_bytes, debug_active);

    if (layer > 0) {
        if (ar_plan.entry_ar != ArMode::None) {
            run_p2p_ar_all_ranks(
                st,
                ws,
                R,
                D,
                [](const RankStepBuffers& rb) -> const Tensor& { return rb.ffn_partial; },
                [](RankStepBuffers& rb) -> Tensor& { return rb.ar_buf; });
        }
        fire_replicated_debug_tap(debug, layer - 1, "ffn.out", st, ws, [&](int r) {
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
        fire_replicated_debug_tap(debug, layer - 1, "out", st, ws, [&](int r) {
            return st.ranks[static_cast<std::size_t>(r)].streams_a.view(0u, Shape{R, hc_mult, D}, DataType::F32);
        });
    }

    fire_replicated_debug_tap(debug, layer, "engram.in", st, ws, [&](int r) {
        return st.ranks[static_cast<std::size_t>(r)].streams_a.view(0u, Shape{R, hc_mult, D}, DataType::F32);
    });
}

void stage_engram_rows_external(
    const BackboneImpl& impl,
    int layer,
    BackboneStepBuffers::State& st,
    engram::EngramStreamer& engram,
    bool zero_pad_rows) {
    const BackboneWeights& bw = *impl.weights;
    const int ws = bw.world_size;
    const auto R = static_cast<std::size_t>(st.host_meta.bucket_rows);
    const auto active = static_cast<std::size_t>(st.host_meta.active_rows);

    for (int rank = 0; rank < ws; ++rank) {
        const LayerWeights& lw = bw.ranks[static_cast<std::size_t>(rank)].layers[static_cast<std::size_t>(layer)];
        RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(rank)];
        Stream& comp = rb.device->compute_stream();
        const std::size_t engram_in = lw.engram_wkv.shape()[1];

        engram.wait_layer_on_compute(rank, layer, comp);
        Tensor live_rows = engram.layer_rows_device(rank, layer);
        Tensor pad_v = rb.engram_rows_pad.view(0u, Shape{R, engram_in}, DataType::BF16);
        amiom::detail::ScopedDevice guard(rb.device->ordinal());
        AMIOM_HIP_CHECK(
            hipMemcpyAsync(pad_v.data(), live_rows.data(), live_rows.byte_size(), hipMemcpyDeviceToDevice, comp.raw()));
        if (R > active && zero_pad_rows) {
            AMIOM_HIP_CHECK(hipMemsetAsync(
                pad_v.data() + live_rows.byte_size(), 0, pad_v.byte_size() - live_rows.byte_size(), comp.raw()));
        }
    }
}

void exec_layer_segment_a_body(
    const BackboneImpl& impl,
    int layer,
    BackboneStepBuffers::State& st,
    KvCache& kv_cache,
    const TapCaptureConfig& taps,
    bool kv_only_for_ced,
    bool skip_pre_engram,
    std::optional<std::size_t> comp_cols_override,
    const DebugTapHook* debug) {
    const BackboneWeights& bw = *impl.weights;
    const ModelArgs& args = bw.args;
    const int ws = bw.world_size;
    const LayerTable& table = st.layer_table;
    const bool has_tap_config = (taps.l37_39_taps != nullptr && taps.tap_row_count > 0u);
    const LayerSegmentPlan plan = plan_layer_segments(table, layer, kv_only_for_ced, has_tap_config);

    const auto R = static_cast<std::size_t>(st.host_meta.bucket_rows);
    const auto D = static_cast<std::size_t>(args.dim);
    const auto HD = static_cast<std::size_t>(args.head_dim);
    const auto Q = static_cast<std::size_t>(args.q_lora_rank);
    const auto W = static_cast<std::size_t>(args.window_size);
    const auto hc_mult = static_cast<std::size_t>(args.hc_mult > 0 ? args.hc_mult : 4);
    const auto top_k = static_cast<std::size_t>(args.n_activated_experts);
    const float norm_eps = static_cast<float>(args.norm_eps);
    const float hc_eps = static_cast<float>(args.hc_eps);
    const int sinkhorn_iters = args.hc_sinkhorn_iters > 0 ? args.hc_sinkhorn_iters : 20;
    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const float idx_weight_scale = 1.0f / std::sqrt(static_cast<float>(st.index_n_heads * st.index_head_dim));
    const auto& info = table[layer];
    const bool debug_active = (debug != nullptr) && debug->active();
    const LayerArScheduleEntry ar_plan =
        select_layer_ar_modes(args, layer, ws, R, st.config.decode_ar_max_bytes, debug_active);
    const bool has_engram =
        (plan.runs_engram || ar_plan.has_engram) && bw.ranks[0].layers[static_cast<std::size_t>(layer)].has_engram;

    // -------------------------------------------------------------------------
    // 1. Incoming FFN AR (L > 0) + hc_post + optional Engram + hc_pre + attn_norm
    // -------------------------------------------------------------------------
    if (!skip_pre_engram && layer > 0 && ar_plan.entry_ar == ArMode::FusedDecode) {
        for (int r = 0; r < ws; ++r) {
            const LayerWeights& lw = bw.ranks[static_cast<std::size_t>(r)].layers[static_cast<std::size_t>(layer)];
            RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
            Stream& comp = rb.device->compute_stream();

            Tensor ffn_part_v = rb.ffn_partial.view(0u, Shape{R, D}, DataType::BF16);
            Tensor streams_b_v = rb.streams_b.view(0u, Shape{R, hc_mult, D}, DataType::F32);
            Tensor post_v = rb.prev_ffn_post.view(0u, Shape{R, hc_mult}, DataType::F32);
            Tensor comb_v = rb.prev_ffn_comb.view(0u, Shape{R, hc_mult, hc_mult}, DataType::F32);
            Tensor pre_v = rb.prev_ffn_pre.view(0u, Shape{R, hc_mult}, DataType::F32);
            Tensor streams_a_v = rb.streams_a.view(0u, Shape{R, hc_mult, D}, DataType::F32);
            Tensor attn_x_v = rb.attn_x.view(0u, Shape{R, D}, DataType::BF16);

            ops::p2p_allreduce_mhc_rmsnorm(
                *st.decode_ar_ctx,
                r,
                ffn_part_v,
                streams_b_v,
                post_v,
                comb_v,
                pre_v,
                lw.attn_norm,
                streams_a_v,
                attn_x_v,
                norm_eps,
                &comp);
        }
    } else {
        if (!skip_pre_engram && layer > 0) {
            if (ar_plan.entry_ar != ArMode::None) {
                run_p2p_ar_all_ranks(
                    st,
                    ws,
                    R,
                    D,
                    [](const RankStepBuffers& rb) -> const Tensor& { return rb.ffn_partial; },
                    [](RankStepBuffers& rb) -> Tensor& { return rb.ar_buf; });
            }
            fire_replicated_debug_tap(debug, layer - 1, "ffn.out", st, ws, [&](int r) {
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
            fire_replicated_debug_tap(debug, layer - 1, "out", st, ws, [&](int r) {
                return st.ranks[static_cast<std::size_t>(r)].streams_a.view(0u, Shape{R, hc_mult, D}, DataType::F32);
            });
        }

        if (has_engram) {
            exec_engram_compute(impl, layer, st, debug);
        }
        fire_replicated_debug_tap(debug, layer, "in", st, ws, [&](int r) {
            return st.ranks[static_cast<std::size_t>(r)].streams_a.view(0u, Shape{R, hc_mult, D}, DataType::F32);
        });
        fire_replicated_debug_tap(debug, layer, "attn.pre_mix", st, ws, [&](int r) {
            return st.ranks[static_cast<std::size_t>(r)].prev_ffn_pre.view(0u, Shape{R, hc_mult}, DataType::F32);
        });
        for (int r = 0; r < ws; ++r) {
            const LayerWeights& lw = bw.ranks[static_cast<std::size_t>(r)].layers[static_cast<std::size_t>(layer)];
            RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
            Stream& comp = rb.device->compute_stream();

            Tensor streams_a_v = rb.streams_a.view(0u, Shape{R, hc_mult, D}, DataType::F32);
            Tensor pre_v = rb.prev_ffn_pre.view(0u, Shape{R, hc_mult}, DataType::F32);
            Tensor hc_pre_v = rb.hc_pre_f32.view(0u, Shape{R, D}, DataType::F32);
            Tensor attn_x_v = rb.attn_x.view(0u, Shape{R, D}, DataType::BF16);
            ops::hc_pre(streams_a_v, pre_v, hc_pre_v, &comp);
            ops::rmsnorm(hc_pre_v, lw.attn_norm, attn_x_v, norm_eps, &comp);
        }
        fire_replicated_debug_tap(debug, layer, "attn.x", st, ws, [&](int r) {
            return st.ranks[static_cast<std::size_t>(r)].attn_x.view(0u, Shape{R, D}, DataType::BF16);
        });
    }

    // -------------------------------------------------------------------------
    // 2. L37-39 OP-STREAM-MEAN taps (rank 0)
    // -------------------------------------------------------------------------
    if (plan.captures_l37_39_tap) {
        validate_tap_capture_config(taps, R, D, st.ranks[0].device);
        if (taps.l37_39_taps == nullptr) {
            throw std::invalid_argument("layer_exec: l37_39_taps must be non-null when captures_l37_39_tap is set");
        }
        RankStepBuffers& rb0 = st.ranks[0];
        Stream& comp0 = rb0.device->compute_stream();
        const std::size_t col_off = plan.tap_col_offset;
        const std::size_t src_byte_off = static_cast<std::size_t>(taps.tap_start_row) * hc_mult * D * sizeof(float);
        const std::size_t dst_byte_off =
            static_cast<std::size_t>(taps.tap_dst_row) * (kL37TapCount * D) * sizeof(std::uint16_t);
        Tensor src_slice = rb0.streams_a.view(
            src_byte_off, Shape{static_cast<std::size_t>(taps.tap_row_count), hc_mult, D}, DataType::F32);
        Tensor dst_slice = taps.l37_39_taps->view(
            dst_byte_off, Shape{static_cast<std::size_t>(taps.tap_row_count), kL37TapCount * D}, DataType::BF16);
        ops::stream_mean(src_slice, dst_slice, col_off, &comp0);
    }

    // -------------------------------------------------------------------------
    // 3. L20 kv_only_for_ced early exit (compressor + Global KV + Indexer-K only)
    // -------------------------------------------------------------------------
    if (plan.kv_only_for_ced) {
        if (plan.runs_compressor) {
            exec_kv_source_compressor_and_writes(impl, layer, info, st, kv_cache, debug);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 4. Full Attention per rank
    // -------------------------------------------------------------------------
    const ops::KvEncoding swa_enc =
        (kv_cache.mode() == KvMode::CompactFp4Fp8) ? ops::KvEncoding::Fp8E8m0 : ops::KvEncoding::Bf16;
    const ops::KvEncoding glob_enc =
        (kv_cache.mode() == KvMode::CompactFp4Fp8) ? ops::KvEncoding::Fp4E4m3 : ops::KvEncoding::Bf16;

    // 4a1. Attention mHC mixes + wq_a -> q_norm
    for (int r = 0; r < ws; ++r) {
        const LayerWeights& lw = bw.ranks[static_cast<std::size_t>(r)].layers[static_cast<std::size_t>(layer)];
        RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
        Stream& comp = rb.device->compute_stream();

        Tensor streams_a_v = rb.streams_a.view(0u, Shape{R, hc_mult, D}, DataType::F32);
        Tensor hc_mixes_v = rb.hc_mixes.view(0u, Shape{R, 24u}, DataType::F32);
        Tensor attn_pre_v = rb.attn_pre.view(0u, Shape{R, hc_mult}, DataType::F32);
        Tensor attn_post_v = rb.attn_post.view(0u, Shape{R, hc_mult}, DataType::F32);
        Tensor attn_comb_v = rb.attn_comb.view(0u, Shape{R, hc_mult, hc_mult}, DataType::F32);

        ops::hc_mixes(streams_a_v, lw.hc_attn_fn, hc_mixes_v, norm_eps, &comp);
        ops::hc_split_sinkhorn(
            hc_mixes_v,
            lw.hc_attn_scale,
            lw.hc_attn_base,
            attn_pre_v,
            attn_post_v,
            attn_comb_v,
            sinkhorn_iters,
            hc_eps,
            &comp);

        Tensor attn_x_v = rb.attn_x.view(0u, Shape{R, D}, DataType::BF16);
        Tensor attn_x_for_linear = attn_x_v;
        if (bw.emulate_fp8_activations) {
            Tensor attn_x_rnd_v = rb.attn_x_rounded.view(0u, Shape{R, D}, DataType::BF16);
            ops::round_activations(attn_x_v, ops::RoundingMode::Fp8E8m0, 32u, attn_x_rnd_v, &comp);
            attn_x_for_linear = attn_x_rnd_v;
        }

        Tensor qr_raw_v = rb.qr_raw.view(0u, Shape{R, Q}, DataType::BF16);
        Tensor qr_v = rb.qr.view(0u, Shape{R, Q}, DataType::BF16);
        ops::linear(attn_x_for_linear, lw.attn_wq_a, qr_raw_v, &comp, &rb.linear_ws);
        ops::rmsnorm(qr_raw_v, lw.attn_q_a_norm, qr_v, norm_eps, &comp);
    }
    fire_replicated_debug_tap(debug, layer, "attn.qr", st, ws, [&](int r) {
        return st.ranks[static_cast<std::size_t>(r)].qr.view(0u, Shape{R, Q}, DataType::BF16);
    });

    // 4a2. wq_b -> RoPE(Q) and wkv -> kv_a_norm -> RoPE(win_kv)
    for (int r = 0; r < ws; ++r) {
        const LayerWeights& lw = bw.ranks[static_cast<std::size_t>(r)].layers[static_cast<std::size_t>(layer)];
        const auto& rt = impl.ranks[static_cast<std::size_t>(r)];
        RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
        Stream& comp = rb.device->compute_stream();

        const std::size_t n_heads_local = lw.attn_sink.shape()[0];
        const Tensor& rope_tbl = rope_table_for_layer(rt, info.compress_ratio);
        Tensor qr_v = rb.qr.view(0u, Shape{R, Q}, DataType::BF16);
        Tensor qr_rnd_v = rb.qr_rounded.view(0u, Shape{R, Q}, DataType::BF16);
        Tensor q_flat_v = rb.q_flat.view(0u, Shape{R, n_heads_local * HD}, DataType::BF16);
        Tensor q_3d_v = rb.q_flat.view(0u, Shape{R, n_heads_local, HD}, DataType::BF16);
        Tensor pos_v = rb.positions.view(0u, Shape{R}, DataType::I32);

        const bool need_qr_rnd =
            bw.emulate_fp8_activations && (lw.attn_wq_b.kind == DenseMatrixWeight::Kind::Bf16 || plan.runs_indexer);
        if (need_qr_rnd) {
            ops::round_activations(qr_v, ops::RoundingMode::Fp8E8m0, 32u, qr_rnd_v, &comp);
        }
        run_dense_linear_op(qr_v, need_qr_rnd ? qr_rnd_v : qr_v, lw.attn_wq_b, q_flat_v, rb, comp);
        ops::rope(q_3d_v, rope_tbl, pos_v, q_3d_v, false, &comp);
        if (r == 0) {
            fire_debug_tap(debug, layer, "attn.q", q_3d_v);
        }

        Tensor attn_x_for_wkv = bw.emulate_fp8_activations ? rb.attn_x_rounded.view(0u, Shape{R, D}, DataType::BF16)
                                                           : rb.attn_x.view(0u, Shape{R, D}, DataType::BF16);
        Tensor wkv_raw_v = rb.wkv_raw.view(0u, Shape{R, HD}, DataType::BF16);
        Tensor win_kv_v = rb.win_kv.view(0u, Shape{R, HD}, DataType::BF16);
        ops::linear(attn_x_for_wkv, lw.attn_wkv, wkv_raw_v, &comp, &rb.linear_ws);
        ops::rmsnorm(wkv_raw_v, lw.attn_kv_a_norm, win_kv_v, norm_eps, &comp);
        ops::rope(win_kv_v, rope_tbl, pos_v, win_kv_v, false, &comp);
    }
    fire_kv_debug_tap(
        debug,
        layer,
        "attn.kv",
        kv_cache.mode(),
        ops::RoundingMode::Fp8E8m0,
        32u,
        st,
        ws,
        st.ranks[0].wkv_raw.view(0u, Shape{R, HD}, DataType::BF16),
        [&](int r) { return st.ranks[static_cast<std::size_t>(r)].win_kv.view(0u, Shape{R, HD}, DataType::BF16); });

    // 4b. SWA ring copy-in / pack+scatter / copy-out
    for (int r = 0; r < ws; ++r) {
        RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
        Stream& comp = rb.device->compute_stream();
        Tensor win_kv_v = rb.win_kv.view(0u, Shape{R, HD}, DataType::BF16);
        Tensor swa_write_v = rb.swa_write_rows.view(0u, Shape{R}, DataType::I32);
        Tensor swa_ring = kv_cache.swa_ring(r, layer);
        if (st.host_meta.use_chunk_ring) {
            copy_swa_ring_spans(swa_ring, kv_cache.swa_row_bytes(), st.host_meta.swa_copy_in_spans, *rb.device, comp);
        }
        kv_cache.write_swa_kv(r, layer, win_kv_v, swa_write_v, 0, rb.kv_scratch, &comp);
        if (st.host_meta.use_chunk_ring) {
            copy_swa_ring_spans(swa_ring, kv_cache.swa_row_bytes(), st.host_meta.swa_copy_out_spans, *rb.device, comp);
        }
    }

    // 4c. Compressed KV / Indexer-K writes and tiled Indexer + Candidate blocks + Top-K
    if (info.compress_ratio > 0) {
        if (plan.runs_compressor) {
            exec_kv_source_compressor_and_writes(impl, layer, info, st, kv_cache, debug);
        }

        if (plan.runs_indexer) {
            for (int r = 0; r < ws; ++r) {
                const LayerWeights& lw = bw.ranks[static_cast<std::size_t>(r)].layers[static_cast<std::size_t>(layer)];
                const auto& rt = impl.ranks[static_cast<std::size_t>(r)];
                RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
                Stream& comp = rb.device->compute_stream();

                Tensor attn_x_v = rb.attn_x.view(0u, Shape{R, D}, DataType::BF16);
                Tensor qr_for_idx = bw.emulate_fp8_activations ? rb.qr_rounded.view(0u, Shape{R, Q}, DataType::BF16)
                                                               : rb.qr.view(0u, Shape{R, Q}, DataType::BF16);
                Tensor pos_v = rb.positions.view(0u, Shape{R}, DataType::I32);
                Tensor win_idxs_v = rb.window_idxs.view(0u, Shape{R, W}, DataType::I32);
                Tensor comp_idxs_v = rb.comp_idxs.view(0u, Shape{R, st.index_topk}, DataType::I32);
                Tensor dual_idxs_v = rb.topk_idxs_dual.view(0u, Shape{R, W + st.index_topk}, DataType::I32);

                const std::size_t raw_max_comp_cols =
                    (info.compress_ratio == 1) ? st.host_meta.max_compress_cols1 : st.host_meta.max_compress_cols2;
                const std::size_t max_comp_cols =
                    comp_cols_override.has_value() ? *comp_cols_override : raw_max_comp_cols;

                if (max_comp_cols == 0u) {
                    amiom::detail::ScopedDevice guard(rb.device->ordinal());
                    AMIOM_HIP_CHECK(hipMemsetAsync(comp_idxs_v.data(), 0xFF, comp_idxs_v.byte_size(), comp.raw()));
                } else {
                    const std::size_t idx_h = st.index_n_heads;
                    const std::size_t idx_d = st.index_head_dim;
                    Tensor idx_q_flat_v = rb.idx_q_flat.view(0u, Shape{R, idx_h * idx_d}, DataType::BF16);
                    Tensor idx_q_3d_v = rb.idx_q_flat.view(0u, Shape{R, idx_h, idx_d}, DataType::BF16);
                    Tensor idx_w_v = rb.idx_w.view(0u, Shape{R, idx_h}, DataType::BF16);

                    ops::linear(qr_for_idx, lw.idx_wq_b, idx_q_flat_v, &comp, &rb.linear_ws);
                    ops::rope(idx_q_3d_v, rt.rope_compressed, pos_v, idx_q_3d_v, false, &comp);
                    if (bw.emulate_fp8_activations) {
                        ops::round_activations(idx_q_3d_v, ops::RoundingMode::Fp4E8m0, 32u, idx_q_3d_v, &comp);
                    }
                    ops::linear(attn_x_v, lw.idx_weights_proj, idx_w_v, &comp, &rb.linear_ws);

                    Tensor index_k_pool = kv_cache.index_k(r, info.kv_source);
                    const std::size_t swa_rows = kv_cache.swa_ring(r, layer).shape()[0];
                    const std::int64_t group_stride = table.groups()[static_cast<std::size_t>(info.kv_group)].stride;
                    const Tensor& k_len_all = (info.compress_ratio == 1) ? rb.k_len1 : rb.k_len2;
                    const Tensor& k_start_all = (info.compress_ratio == 1) ? rb.k_start1 : rb.k_start2;

                    const std::size_t blk_sz = st.candidate_block_size;
                    const std::size_t num_blocks = (max_comp_cols + blk_sz - 1u) / blk_sz;
                    const std::size_t mask_words = (num_blocks + 31u) / 32u;

                    for (const IndexerTile& tile : st.host_meta.indexer_tiles) {
                        const std::size_t r0 = tile.row_start;
                        const std::size_t tr = tile.row_count;

                        Tensor q_tile = idx_q_3d_v.view(
                            r0 * idx_h * idx_d * sizeof(std::uint16_t), Shape{tr, idx_h, idx_d}, DataType::BF16);
                        Tensor w_tile =
                            idx_w_v.view(r0 * idx_h * sizeof(std::uint16_t), Shape{tr, idx_h}, DataType::BF16);
                        Tensor k_len_tile = k_len_all.view(r0 * sizeof(std::int32_t), Shape{tr}, DataType::I32);
                        Tensor k_start_tile = k_start_all.view(r0 * sizeof(std::int32_t), Shape{tr}, DataType::I32);
                        Tensor scores_tile = rb.indexer_scores.view(0u, Shape{tr, max_comp_cols}, DataType::F32);
                        Tensor cidxs_tile = comp_idxs_v.view(
                            r0 * st.index_topk * sizeof(std::int32_t), Shape{tr, st.index_topk}, DataType::I32);

                        const auto win_off = static_cast<std::int32_t>(
                            swa_rows +
                            static_cast<std::size_t>(tile.session_id) * static_cast<std::size_t>(group_stride));
                        const std::size_t topk_ws_need =
                            ops::index_topk_scratch_bytes(tr, max_comp_cols, st.index_topk);
                        Tensor* topk_ws_ptr = (topk_ws_need > 0u) ? &rb.topk_scratch : nullptr;

                        Tensor bmax_tile;
                        Tensor cmask_tile;
                        ops::IndexerScoreOptions score_opts{
                            .weight_scale = idx_weight_scale,
                            .compress_ratio = static_cast<std::size_t>(info.compress_ratio),
                            .block_size = blk_sz,
                            .k_len = &k_len_tile,
                            .k_start = &k_start_tile,
                        };
                        ops::TopkOptions topk_opts{
                            .window_offset = win_off,
                            .block_size = blk_sz,
                            .compress_lens = &k_len_tile,
                        };
                        if (plan.runs_candidates_compute || plan.runs_candidates_apply) {
                            cmask_tile = rb.candidate_mask.view(
                                r0 * mask_words * sizeof(std::uint32_t), Shape{tr, mask_words}, DataType::U32);
                        }
                        if (plan.runs_candidates_compute) {
                            bmax_tile = rb.indexer_block_max.view(0u, Shape{tr, num_blocks}, DataType::F32);
                            score_opts.block_max_out = &bmax_tile;
                        } else if (plan.runs_candidates_apply) {
                            score_opts.candidate_mask = &cmask_tile;
                            topk_opts.candidate_mask = &cmask_tile;
                        }

                        ops::indexer_score(q_tile, w_tile, index_k_pool, scores_tile, score_opts, &comp);
                        if (r == 0) {
                            fire_debug_tap(debug, layer, "indexer.score", scores_tile);
                        }
                        if (plan.runs_candidates_compute) {
                            ops::select_candidate_blocks(
                                bmax_tile,
                                k_len_tile,
                                cmask_tile,
                                ops::IndexCandidateOptions{
                                    .block_size = blk_sz,
                                    .topk_blocks = st.candidate_topk_blocks,
                                    .scores_are_block_max = true,
                                },
                                &comp);
                        }
                        ops::index_topk(scores_tile, cidxs_tile, topk_opts, topk_ws_ptr, &comp);
                    }
                }

                // Assemble topk_idxs_dual [R, W + index_topk] via Graph-capturable D2D 2D copies.
                const std::size_t dst_pitch = (W + st.index_topk) * sizeof(std::int32_t);
                const std::size_t win_row_bytes = W * sizeof(std::int32_t);
                const std::size_t comp_row_bytes = st.index_topk * sizeof(std::int32_t);
                amiom::detail::ScopedDevice guard(rb.device->ordinal());
                AMIOM_HIP_CHECK(hipMemcpy2DAsync(
                    dual_idxs_v.data(),
                    dst_pitch,
                    win_idxs_v.data(),
                    win_row_bytes,
                    win_row_bytes,
                    R,
                    hipMemcpyDeviceToDevice,
                    comp.raw()));
                AMIOM_HIP_CHECK(hipMemcpy2DAsync(
                    dual_idxs_v.data() + win_row_bytes,
                    dst_pitch,
                    comp_idxs_v.data(),
                    comp_row_bytes,
                    comp_row_bytes,
                    R,
                    hipMemcpyDeviceToDevice,
                    comp.raw()));
            }
            if (plan.runs_candidates_compute) {
                const std::size_t raw_max_comp_cols =
                    (info.compress_ratio == 1) ? st.host_meta.max_compress_cols1 : st.host_meta.max_compress_cols2;
                const std::size_t max_comp_cols =
                    comp_cols_override.has_value() ? *comp_cols_override : raw_max_comp_cols;
                if (max_comp_cols > 0u) {
                    const std::size_t blk_sz = st.candidate_block_size;
                    const std::size_t num_blocks = (max_comp_cols + blk_sz - 1u) / blk_sz;
                    const std::size_t mask_words = (num_blocks + 31u) / 32u;
                    fire_replicated_debug_tap(debug, layer, "indexer.candidates", st, ws, [&](int r) {
                        return st.ranks[static_cast<std::size_t>(r)].candidate_mask.view(
                            0u, Shape{R, mask_words}, DataType::U32);
                    });
                }
            }
        }
    }

    // 4d. DebugTapHook attn.topk (with safe scratch copy on L0-1 when mutator active) + Sparse Attention + Output proj
    const bool mut_win_topk =
        (info.compress_ratio == 0) && (debug != nullptr) && static_cast<bool>(debug->on_point_mut);
    if (mut_win_topk) {
        for (int r = 0; r < ws; ++r) {
            RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
            Stream& comp = rb.device->compute_stream();
            Tensor win_idxs_v = rb.window_idxs.view(0u, Shape{R, W}, DataType::I32);
            Tensor mut_idxs_v = rb.topk_idxs_dual.view(0u, Shape{R, W}, DataType::I32);
            amiom::detail::ScopedDevice guard(rb.device->ordinal());
            AMIOM_HIP_CHECK(hipMemcpyAsync(
                mut_idxs_v.data(), win_idxs_v.data(), win_idxs_v.byte_size(), hipMemcpyDeviceToDevice, comp.raw()));
        }
    }
    if (info.compress_ratio == 0) {
        fire_replicated_debug_tap(debug, layer, "attn.topk", st, ws, [&](int r) {
            const auto& rb = st.ranks[static_cast<std::size_t>(r)];
            return (mut_win_topk ? rb.topk_idxs_dual : rb.window_idxs).view(0u, Shape{R, W}, DataType::I32);
        });
    } else {
        fire_replicated_debug_tap(debug, layer, "attn.topk", st, ws, [&](int r) {
            return st.ranks[static_cast<std::size_t>(r)].topk_idxs_dual.view(
                0u, Shape{R, W + st.index_topk}, DataType::I32);
        });
    }

    for (int r = 0; r < ws; ++r) {
        const LayerWeights& lw = bw.ranks[static_cast<std::size_t>(r)].layers[static_cast<std::size_t>(layer)];
        const auto& rt = impl.ranks[static_cast<std::size_t>(r)];
        RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
        Stream& comp = rb.device->compute_stream();

        const std::size_t n_heads_local = lw.attn_sink.shape()[0];
        const std::size_t o_groups_local = lw.attn_wo_a.shape()[0];
        const std::size_t o_lora_rank = lw.attn_wo_a.shape()[1];
        const std::size_t wo_a_group_in = lw.attn_wo_a.shape()[2];
        const Tensor& rope_tbl = rope_table_for_layer(rt, info.compress_ratio);
        Tensor q_3d_v = rb.q_flat.view(0u, Shape{R, n_heads_local, HD}, DataType::BF16);
        Tensor pos_v = rb.positions.view(0u, Shape{R}, DataType::I32);
        Tensor attn_o_3d_v = rb.attn_o_3d.view(0u, Shape{R, n_heads_local, HD}, DataType::BF16);
        Tensor swa_ring = kv_cache.swa_ring(r, layer);

        if (info.compress_ratio == 0) {
            Tensor win_idxs_v =
                (mut_win_topk ? rb.topk_idxs_dual : rb.window_idxs).view(0u, Shape{R, W}, DataType::I32);
            ops::sparse_attn(
                q_3d_v,
                swa_ring,
                lw.attn_sink,
                win_idxs_v,
                attn_o_3d_v,
                swa_enc,
                softmax_scale,
                &rb.sparse_attn_ws,
                &comp);
        } else {
            Tensor glob_kv = kv_cache.compressed_kv(r, info.kv_group);
            Tensor dual_idxs_v = rb.topk_idxs_dual.view(0u, Shape{R, W + st.index_topk}, DataType::I32);
            ops::sparse_attn_dual(
                q_3d_v,
                swa_ring,
                glob_kv,
                lw.attn_sink,
                dual_idxs_v,
                swa_ring.shape()[0],
                attn_o_3d_v,
                swa_enc,
                glob_enc,
                softmax_scale,
                &rb.sparse_attn_ws,
                &comp);
        }

        // 4e. Inverse RoPE -> FP8 rounding -> wo_a (strictly BF16 grouped_linear) -> wo_b -> attn_partial
        ops::rope(attn_o_3d_v, rope_tbl, pos_v, attn_o_3d_v, true, &comp);
        if (r == 0) {
            fire_debug_tap(debug, layer, "attn.o", attn_o_3d_v);
        }

        Tensor attn_o_grp_v = rb.attn_o_3d.view(0u, Shape{R, o_groups_local, wo_a_group_in}, DataType::BF16);
        if (bw.emulate_fp8_activations) {
            ops::round_activations(attn_o_grp_v, ops::RoundingMode::Fp8E8m0, 32u, attn_o_grp_v, &comp);
        }

        Tensor attn_oa_3d_v = rb.attn_oa_3d.view(0u, Shape{R, o_groups_local, o_lora_rank}, DataType::BF16);
        ops::grouped_linear(
            attn_o_grp_v, lw.attn_wo_a, attn_oa_3d_v, ops::GroupedLayout::RowFirst, &comp, &rb.linear_ws);
        if (r == 0) {
            fire_debug_tap(debug, layer, "attn.o_a", attn_oa_3d_v);
        }

        Tensor attn_oa_2d_v = rb.attn_oa_3d.view(0u, Shape{R, o_groups_local * o_lora_rank}, DataType::BF16);
        Tensor attn_partial_v = rb.attn_partial.view(0u, Shape{R, D}, DataType::BF16);
        if (bw.emulate_fp8_activations && lw.attn_wo_b.kind == DenseMatrixWeight::Kind::Bf16) {
            ops::round_activations(attn_oa_2d_v, ops::RoundingMode::Fp8E8m0, 32u, attn_oa_2d_v, &comp);
        }
        run_dense_linear_op(attn_oa_2d_v, attn_oa_2d_v, lw.attn_wo_b, attn_partial_v, rb, comp);
    }

    // -------------------------------------------------------------------------
    // 5. Post-Attention AR + mHC + ffn_norm + FFN mixes + Router
    // -------------------------------------------------------------------------
    if (ar_plan.post_attn_ar == ArMode::FusedDecode) {
        for (int r = 0; r < ws; ++r) {
            const LayerWeights& lw = bw.ranks[static_cast<std::size_t>(r)].layers[static_cast<std::size_t>(layer)];
            RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
            Stream& comp = rb.device->compute_stream();

            Tensor attn_part_v = rb.attn_partial.view(0u, Shape{R, D}, DataType::BF16);
            Tensor streams_a_v = rb.streams_a.view(0u, Shape{R, hc_mult, D}, DataType::F32);
            Tensor post_v = rb.attn_post.view(0u, Shape{R, hc_mult}, DataType::F32);
            Tensor comb_v = rb.attn_comb.view(0u, Shape{R, hc_mult, hc_mult}, DataType::F32);
            Tensor pre_v = rb.attn_pre.view(0u, Shape{R, hc_mult}, DataType::F32);
            Tensor streams_b_v = rb.streams_b.view(0u, Shape{R, hc_mult, D}, DataType::F32);
            Tensor ffn_x_v = rb.ffn_x.view(0u, Shape{R, D}, DataType::BF16);

            ops::p2p_allreduce_mhc_rmsnorm(
                *st.decode_ar_ctx,
                r,
                attn_part_v,
                streams_a_v,
                post_v,
                comb_v,
                pre_v,
                lw.ffn_norm,
                streams_b_v,
                ffn_x_v,
                norm_eps,
                &comp);
        }
    } else {
        if (ar_plan.post_attn_ar != ArMode::None) {
            run_p2p_ar_all_ranks(
                st,
                ws,
                R,
                D,
                [](const RankStepBuffers& rb) -> const Tensor& { return rb.attn_partial; },
                [](RankStepBuffers& rb) -> Tensor& { return rb.ar_buf; });
        }
        fire_replicated_debug_tap(debug, layer, "attn.out", st, ws, [&](int r) {
            const auto& rb = st.ranks[static_cast<std::size_t>(r)];
            return (ws == 4 ? rb.ar_buf : rb.attn_partial).view(0u, Shape{R, D}, DataType::BF16);
        });
        for (int r = 0; r < ws; ++r) {
            RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
            Stream& comp = rb.device->compute_stream();
            Tensor attn_red_v = (ws == 4 ? rb.ar_buf : rb.attn_partial).view(0u, Shape{R, D}, DataType::BF16);
            Tensor streams_a_v = rb.streams_a.view(0u, Shape{R, hc_mult, D}, DataType::F32);
            Tensor post_v = rb.attn_post.view(0u, Shape{R, hc_mult}, DataType::F32);
            Tensor comb_v = rb.attn_comb.view(0u, Shape{R, hc_mult, hc_mult}, DataType::F32);
            Tensor streams_b_v = rb.streams_b.view(0u, Shape{R, hc_mult, D}, DataType::F32);
            ops::hc_post(attn_red_v, streams_a_v, post_v, comb_v, streams_b_v, &comp);
        }
        fire_replicated_debug_tap(debug, layer, "attn.stream", st, ws, [&](int r) {
            return st.ranks[static_cast<std::size_t>(r)].streams_b.view(0u, Shape{R, hc_mult, D}, DataType::F32);
        });
        for (int r = 0; r < ws; ++r) {
            const LayerWeights& lw = bw.ranks[static_cast<std::size_t>(r)].layers[static_cast<std::size_t>(layer)];
            RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
            Stream& comp = rb.device->compute_stream();
            Tensor streams_b_v = rb.streams_b.view(0u, Shape{R, hc_mult, D}, DataType::F32);
            Tensor pre_v = rb.attn_pre.view(0u, Shape{R, hc_mult}, DataType::F32);
            Tensor hc_pre_v = rb.hc_pre_f32.view(0u, Shape{R, D}, DataType::F32);
            Tensor ffn_x_v = rb.ffn_x.view(0u, Shape{R, D}, DataType::BF16);
            ops::hc_pre(streams_b_v, pre_v, hc_pre_v, &comp);
            ops::rmsnorm(hc_pre_v, lw.ffn_norm, ffn_x_v, norm_eps, &comp);
        }
        fire_replicated_debug_tap(debug, layer, "ffn.x", st, ws, [&](int r) {
            return st.ranks[static_cast<std::size_t>(r)].ffn_x.view(0u, Shape{R, D}, DataType::BF16);
        });
    }

    // FFN mHC mixes (saved for next layer entry / head) + Router top-k
    for (int r = 0; r < ws; ++r) {
        const LayerWeights& lw = bw.ranks[static_cast<std::size_t>(r)].layers[static_cast<std::size_t>(layer)];
        RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
        Stream& comp = rb.device->compute_stream();

        Tensor streams_b_v = rb.streams_b.view(0u, Shape{R, hc_mult, D}, DataType::F32);
        Tensor hc_mixes_v = rb.hc_mixes.view(0u, Shape{R, 24u}, DataType::F32);
        Tensor ffn_pre_v = rb.prev_ffn_pre.view(0u, Shape{R, hc_mult}, DataType::F32);
        Tensor ffn_post_v = rb.prev_ffn_post.view(0u, Shape{R, hc_mult}, DataType::F32);
        Tensor ffn_comb_v = rb.prev_ffn_comb.view(0u, Shape{R, hc_mult, hc_mult}, DataType::F32);

        ops::hc_mixes(streams_b_v, lw.hc_ffn_fn, hc_mixes_v, norm_eps, &comp);
        ops::hc_split_sinkhorn(
            hc_mixes_v,
            lw.hc_ffn_scale,
            lw.hc_ffn_base,
            ffn_pre_v,
            ffn_post_v,
            ffn_comb_v,
            sinkhorn_iters,
            hc_eps,
            &comp);

        Tensor ffn_x_v = rb.ffn_x.view(0u, Shape{R, D}, DataType::BF16);
        Tensor picks_v = rb.router_picks.view(0u, Shape{R, top_k}, DataType::I32);
        Tensor weights_v = rb.router_weights.view(0u, Shape{R, top_k}, DataType::F32);
        ops::router_act(
            ffn_x_v,
            lw.ffn_gate_weight,
            lw.ffn_gate_bias,
            picks_v,
            weights_v,
            ops::RouterActParams{
                .top_k = args.n_activated_experts,
                .route_scale = static_cast<float>(args.route_scale),
                .gate_temp = 1.0f,
                .norm_eps = norm_eps,
                .norm_topk_prob = true,
            },
            &comp);
    }
    fire_replicated_debug_tap(debug, layer, "router.picks", st, ws, [&](int r) {
        return st.ranks[static_cast<std::size_t>(r)].router_picks.view(0u, Shape{R, top_k}, DataType::I32);
    });
    fire_replicated_debug_tap(debug, layer, "router.weights", st, ws, [&](int r) {
        return st.ranks[static_cast<std::size_t>(r)].router_weights.view(0u, Shape{R, top_k}, DataType::F32);
    });
}

void exec_layer_segment_a(
    const BackboneImpl& impl,
    int layer,
    BackboneStepBuffers::State& st,
    KvCache& kv_cache,
    engram::EngramStreamer* engram,
    const TapCaptureConfig& taps,
    bool kv_only_for_ced,
    const DebugTapHook* debug) {
    const BackboneWeights& bw = *impl.weights;
    const LayerSegmentPlan plan = plan_layer_segments(
        st.layer_table, layer, kv_only_for_ced, taps.l37_39_taps != nullptr && taps.tap_row_count > 0u);
    const bool has_engram = plan.runs_engram && bw.ranks[0].layers[static_cast<std::size_t>(layer)].has_engram;
    if (has_engram) {
        const bool allow_debug_engram = (debug != nullptr) && static_cast<bool>(debug->on_point_mut);
        if (engram == nullptr && !allow_debug_engram) {
            throw std::invalid_argument(
                "Backbone::run_layer_segment_a: non-null EngramStreamer required on Engram layer " +
                std::to_string(layer));
        }
        exec_layer_segment_a_pre_engram(impl, layer, st, kv_only_for_ced, debug);
        if (engram != nullptr) {
            stage_engram_rows_external(impl, layer, st, *engram, true);
        }
        exec_layer_segment_a_body(impl, layer, st, kv_cache, taps, kv_only_for_ced, true, std::nullopt, debug);
    } else {
        exec_layer_segment_a_body(impl, layer, st, kv_cache, taps, kv_only_for_ced, false, std::nullopt, debug);
    }
}

void fill_cold_expert_dispatch_request(
    ColdExpertDispatchRequest& req,
    int layer,
    int active_rows,
    int bucket_rows,
    int prompt_tokens,
    int top_k,
    std::size_t dim,
    BackboneStepBuffers::State& st,
    int world_size,
    Stream& compute_stream_rank0,
    std::span<const std::int32_t> picks,
    std::span<const float> weights,
    std::span<std::span<std::int32_t>> local_hot) {
    const auto R = static_cast<std::size_t>(bucket_rows);
    const auto D = dim;
    for (int r = 0; r < world_size; ++r) {
        const std::size_t ru = static_cast<std::size_t>(r);
        req.ffn_x_views[ru] = st.ranks[ru].ffn_x.view(0u, Shape{R, D}, DataType::BF16);
        req.cold_out_views[ru] = st.ranks[ru].cold_out_rank0.view(0u, Shape{R, D}, DataType::BF16);
    }
    const bool is_prefill = bucket_rows > 32 || prompt_tokens > 0;
    req.args = ColdExpertDispatchArgs{
        .layer = layer,
        .active_rows = active_rows,
        .bucket_rows = bucket_rows,
        .top_k = top_k,
        .picks_host = picks,
        .weights_host = weights,
        .ffn_x_device = &req.ffn_x_views[0],
        .local_hot_ids_host_out = local_hot,
        .cold_out_rank0 = &req.cold_out_views[0],
        .compute_stream_rank0 = &compute_stream_rank0,
        .ffn_x_per_rank = std::span<const Tensor>{req.ffn_x_views.data(), static_cast<std::size_t>(world_size)},
        .cold_out_per_rank = std::span<Tensor>{req.cold_out_views.data(), static_cast<std::size_t>(world_size)},
        .phase = is_prefill ? placement::Phase::prefill : placement::Phase::decode,
        .prompt_tokens = is_prefill ? (prompt_tokens > 0 ? prompt_tokens : active_rows) : 0,
    };
}

void exec_layer_routing_and_cold(
    const BackboneImpl& impl,
    int layer,
    BackboneStepBuffers::State& st,
    ColdExpertHook& hook,
    const DebugTapHook* debug) {
    (void)debug;
    const BackboneWeights& bw = *impl.weights;
    const ModelArgs& args = bw.args;
    const int ws = bw.world_size;
    if (layer < 0 || layer >= args.n_layers) {
        throw std::out_of_range("Backbone::run_layer_routing_and_cold: layer out of range");
    }

    const auto R = static_cast<std::size_t>(st.host_meta.bucket_rows);
    const auto D = static_cast<std::size_t>(args.dim);
    const auto top_k = static_cast<std::size_t>(args.n_activated_experts);

    if (st.hot_ids_uploaded) {
        for (int r = 0; r < ws; ++r) {
            st.ranks[static_cast<std::size_t>(r)].hot_ids_ready_event->synchronize();
        }
    }

    // Event-fenced D2H of router picks/weights (48 B/row at top_k=6) on rank 0 transfer_stream.
    RankStepBuffers& rb0 = st.ranks[0];
    Stream& comp0 = rb0.device->compute_stream();
    Stream& xfer0 = rb0.device->transfer_stream();
    Tensor picks0_v = rb0.router_picks.view(0u, Shape{R, top_k}, DataType::I32);
    Tensor weights0_v = rb0.router_weights.view(0u, Shape{R, top_k}, DataType::F32);

    rb0.routing_ready_event->record(comp0);
    rb0.routing_ready_event->wait(xfer0);
    copy_to_host(
        xfer0, picks0_v, std::as_writable_bytes(std::span<std::int32_t>{st.picks_host.data(), R * top_k}), false);
    copy_to_host(xfer0, weights0_v, std::as_writable_bytes(std::span<float>{st.weights_host.data(), R * top_k}), true);

    std::array<std::span<std::int32_t>, 4> hot_spans{};
    for (int r = 0; r < ws; ++r) {
        hot_spans[static_cast<std::size_t>(r)] =
            std::span<std::int32_t>{st.local_hot_ids_host[static_cast<std::size_t>(r)].data(), R * top_k};
    }

    st.cold_per_rank = hook.writes_per_rank_cold();
    ColdExpertDispatchRequest cold_req;
    fill_cold_expert_dispatch_request(
        cold_req,
        layer,
        st.host_meta.active_rows,
        st.host_meta.bucket_rows,
        st.host_meta.prompt_tokens,
        args.n_activated_experts,
        D,
        st,
        ws,
        comp0,
        std::span<const std::int32_t>{st.picks_host.data(), R * top_k},
        std::span<const float>{st.weights_host.data(), R * top_k},
        std::span<std::span<std::int32_t>>{hot_spans.data(), static_cast<std::size_t>(ws)});
    hook.dispatch(cold_req.args);

    // Async H2D of per-rank local_hot_ids behind Event fences.
    for (int r = 0; r < ws; ++r) {
        RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
        Stream& xfer = rb.device->transfer_stream();
        Stream& comp = rb.device->compute_stream();
        if (st.hot_ids_consumed) {
            rb.hot_ids_consumed_event->wait(xfer);
        }
        Tensor local_hot_v = rb.local_hot_ids.view(0u, Shape{R, top_k}, DataType::I32);
        copy_to_device(
            xfer,
            std::as_bytes(
                std::span<const std::int32_t>{st.local_hot_ids_host[static_cast<std::size_t>(r)].data(), R * top_k}),
            local_hot_v);
        rb.hot_ids_ready_event->record(xfer);
        rb.hot_ids_ready_event->wait(comp);
    }
    st.hot_ids_uploaded = true;
}

void exec_layer_segment_b_graph(
    const BackboneImpl& impl, int layer, BackboneStepBuffers::State& st, bool cold_present, const DebugTapHook* debug) {
    const BackboneWeights& bw = *impl.weights;
    const ModelArgs& args = bw.args;
    const int ws = bw.world_size;
    if (layer < 0 || layer >= args.n_layers) {
        throw std::out_of_range("Backbone::run_layer_segment_b: layer out of range");
    }

    const auto R = static_cast<std::size_t>(st.host_meta.bucket_rows);
    const auto D = static_cast<std::size_t>(args.dim);
    const auto top_k = static_cast<std::size_t>(args.n_activated_experts);
    const float swiglu_limit = static_cast<float>(args.swiglu_limit);

    for (int r = 0; r < ws; ++r) {
        const LayerWeights& lw = bw.ranks[static_cast<std::size_t>(r)].layers[static_cast<std::size_t>(layer)];
        RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
        Stream& comp = rb.device->compute_stream();
        const std::size_t shared_inter_local = lw.shared_w1.shape()[0];

        Tensor ffn_x_v = rb.ffn_x.view(0u, Shape{R, D}, DataType::BF16);
        Tensor shared_gate_v = rb.shared_gate.view(0u, Shape{R, shared_inter_local}, DataType::BF16);
        Tensor shared_up_v = rb.shared_up.view(0u, Shape{R, shared_inter_local}, DataType::BF16);
        Tensor shared_h_v = rb.shared_h.view(0u, Shape{R, shared_inter_local}, DataType::BF16);
        Tensor shared_out_v = rb.shared_out.view(0u, Shape{R, D}, DataType::BF16);

        // 1. Shared Expert (w1/w3 -> clamped F32 silu_glu -> w2)
        const bool need_ffn_x_rnd =
            bw.emulate_fp8_activations && ((lw.shared_w1.kind == DenseMatrixWeight::Kind::Bf16) ||
                                           (lw.shared_w3.kind == DenseMatrixWeight::Kind::Bf16));
        Tensor ffn_x_rnd_v = rb.attn_x_rounded.view(0u, Shape{R, D}, DataType::BF16);
        if (need_ffn_x_rnd) {
            ops::round_activations(ffn_x_v, ops::RoundingMode::Fp8E8m0, 32u, ffn_x_rnd_v, &comp);
        }
        run_dense_linear_op(ffn_x_v, need_ffn_x_rnd ? ffn_x_rnd_v : ffn_x_v, lw.shared_w1, shared_gate_v, rb, comp);
        run_dense_linear_op(ffn_x_v, need_ffn_x_rnd ? ffn_x_rnd_v : ffn_x_v, lw.shared_w3, shared_up_v, rb, comp);
        ops::silu_glu(shared_gate_v, shared_up_v, shared_h_v, swiglu_limit, nullptr, &comp);
        if (bw.emulate_fp8_activations && lw.shared_w2.kind == DenseMatrixWeight::Kind::Bf16) {
            ops::round_activations(shared_h_v, ops::RoundingMode::Fp8E8m0, 32u, shared_h_v, &comp);
        }
        run_dense_linear_op(shared_h_v, shared_h_v, lw.shared_w2, shared_out_v, rb, comp);
        if (r == 0) {
            fire_debug_tap(debug, layer, "shared.out", shared_out_v);
        }

        // 2. Local Hot Routed Experts (guard E_local == 0 -> zero routed_out)
        Tensor routed_out_v = rb.routed_out.view(0u, Shape{R, D}, DataType::BF16);
        const bool has_pool =
            (static_cast<std::size_t>(r) < bw.expert_slots.pools.size()) &&
            (static_cast<std::size_t>(layer) < bw.expert_slots.pools[static_cast<std::size_t>(r)].size()) &&
            !bw.expert_slots.pools[static_cast<std::size_t>(r)][static_cast<std::size_t>(layer)].expert_ids.empty();
        if (!has_pool) {
            amiom::detail::ScopedDevice guard(rb.device->ordinal());
            AMIOM_HIP_CHECK(hipMemsetAsync(routed_out_v.data(), 0, routed_out_v.byte_size(), comp.raw()));
        } else {
            const auto& pool = bw.expert_slots.pools[static_cast<std::size_t>(r)][static_cast<std::size_t>(layer)];
            const LayerExpertFormat& fmt = bw.expert_slots.layer_formats[static_cast<std::size_t>(layer)];
            const bool all_mxfp4 = (fmt.matrix_dtypes[0] == DataType::MXFP4) &&
                                   (fmt.matrix_dtypes[1] == DataType::MXFP4) &&
                                   (fmt.matrix_dtypes[2] == DataType::MXFP4);
            Tensor local_hot_v = rb.local_hot_ids.view(0u, Shape{R, top_k}, DataType::I32);
            Tensor weights_v = rb.router_weights.view(0u, Shape{R, top_k}, DataType::F32);
            if (all_mxfp4) {
                ops::moe_mxfp4(
                    ffn_x_v,
                    pool.w1,
                    pool.w3,
                    pool.w2,
                    local_hot_v,
                    weights_v,
                    routed_out_v,
                    rb.moe_ws,
                    ops::MoeMxfp4Params{
                        .swiglu_limit = swiglu_limit,
                        .num_experts = pool.expert_ids.size(),
                        .active_tokens = &rb.active_tokens_dev,
                    },
                    &comp);
            } else {
                ops::moe_ggml(
                    ffn_x_v,
                    pool.w1,
                    pool.w3,
                    pool.w2,
                    local_hot_v,
                    weights_v,
                    routed_out_v,
                    rb.moe_ws,
                    ops::MoeGgmlParams{
                        .swiglu_limit = swiglu_limit,
                        .num_experts = pool.expert_ids.size(),
                        .active_tokens = &rb.active_tokens_dev,
                    },
                    &comp);
            }
        }

        // 3. Add Cold Expert contribution: each rank's buffer when the hook writes per rank, else rank 0 only.
        if (cold_present && (st.cold_per_rank || r == 0)) {
            Tensor cold_out_v = rb.cold_out_rank0.view(0u, Shape{R, D}, DataType::BF16);
            ops::add(routed_out_v, cold_out_v, routed_out_v, &comp);
        }
        if (r == 0) {
            fire_debug_tap(debug, layer, "routed.out", routed_out_v);
        }

        // 4. ffn_partial = shared_out + routed_out (post-AR ffn.out is tapped at next layer entry / head)
        Tensor ffn_partial_v = rb.ffn_partial.view(0u, Shape{R, D}, DataType::BF16);
        ops::add(shared_out_v, routed_out_v, ffn_partial_v, &comp);
    }
}

void exec_layer_segment_b(
    const BackboneImpl& impl, int layer, BackboneStepBuffers::State& st, const DebugTapHook* debug) {
    exec_layer_segment_b_graph(impl, layer, st, true, debug);
    for (int r = 0; r < impl.weights->world_size; ++r) {
        RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
        rb.hot_ids_consumed_event->record(rb.device->compute_stream());
    }
    st.hot_ids_consumed = true;
}

}  // namespace amiom::model::detail
