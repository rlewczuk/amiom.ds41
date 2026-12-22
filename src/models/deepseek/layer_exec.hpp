// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <optional>

#include "amiom/engram/streamer.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/model/step_state.hpp"
#include "models/deepseek/backbone.hpp"

namespace amiom::model::detail {

void run_dense_linear_op(
    const Tensor& a_unrounded,
    const Tensor& a_bf16,
    const DenseMatrixWeight& w,
    Tensor& out,
    RankStepBuffers& rb,
    Stream& stream);

void run_dense_linear_op(
    const Tensor& a_unrounded,
    const Tensor& a_bf16,
    const DenseMatrixWeight& w,
    Tensor& out,
    Tensor& act_fp8_codes,
    Tensor& act_fp8_scales,
    Tensor& moe_ws,
    Tensor& linear_ws,
    Stream& stream);

void run_p2p_ar_all_ranks(
    BackboneStepBuffers::State& st,
    int world_size,
    std::size_t rows,
    std::size_t dim,
    const Tensor& (*src_fn)(const RankStepBuffers&),
    Tensor& (*dst_fn)(RankStepBuffers&));

void fire_debug_tap(const DebugTapHook* debug, int layer, std::string_view point, Tensor& t);

template <typename TensorAtRankFn>
void fire_replicated_debug_tap(
    const DebugTapHook* debug,
    int layer,
    std::string_view point,
    BackboneStepBuffers::State& st,
    int ws,
    TensorAtRankFn&& tensor_at_rank) {
    if (debug == nullptr || !debug->active()) {
        return;
    }
    Tensor t0 = tensor_at_rank(0);
    fire_debug_tap(debug, layer, point, t0);
    if (ws == 4 && debug->on_point_mut) {
        RankStepBuffers& rb0 = st.ranks[0];
        Stream& comp0 = rb0.device->compute_stream();
        rb0.peer_ready_event->record(comp0);
        for (int r = 1; r < ws; ++r) {
            RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
            Stream& comp = rb.device->compute_stream();
            rb0.peer_ready_event->wait(comp);
            Tensor tr = tensor_at_rank(r);
            copy_peer(t0, tr, comp);
            rb.peer_ready_event->record(comp);
            rb.peer_ready_event->wait(comp0);
        }
    }
}

void exec_layer_segment_a_pre_engram(
    const BackboneImpl& impl,
    int layer,
    BackboneStepBuffers::State& st,
    bool kv_only_for_ced,
    const DebugTapHook* debug = nullptr);

void stage_engram_rows_external(
    const BackboneImpl& impl,
    int layer,
    BackboneStepBuffers::State& st,
    engram::EngramStreamer& engram,
    bool zero_pad_rows = true);

void exec_layer_segment_a_body(
    const BackboneImpl& impl,
    int layer,
    BackboneStepBuffers::State& st,
    KvCache& kv_cache,
    const TapCaptureConfig& taps,
    bool kv_only_for_ced,
    bool skip_pre_engram,
    std::optional<std::size_t> comp_cols_override = std::nullopt,
    const DebugTapHook* debug = nullptr);

void exec_layer_segment_a(
    const BackboneImpl& impl,
    int layer,
    BackboneStepBuffers::State& st,
    KvCache& kv_cache,
    engram::EngramStreamer* engram,
    const TapCaptureConfig& taps,
    bool kv_only_for_ced,
    const DebugTapHook* debug);

// Per-rank cold-hook dispatch request: owns the rank ffn_x / cold_out Tensor views and the
// ColdExpertDispatchArgs that reference them (both Backbone and GraphRunner paths use this).
// The args spans point into this object's member arrays, so the request is filled in place and
// must not be copied or moved (returning it by value would dangle without guaranteed elision).
struct ColdExpertDispatchRequest {
    std::array<Tensor, 4> ffn_x_views{};
    std::array<Tensor, 4> cold_out_views{};
    ColdExpertDispatchArgs args{};

    ColdExpertDispatchRequest() = default;
    ColdExpertDispatchRequest(const ColdExpertDispatchRequest&) = delete;
    ColdExpertDispatchRequest& operator=(const ColdExpertDispatchRequest&) = delete;
    ColdExpertDispatchRequest(ColdExpertDispatchRequest&&) = delete;
    ColdExpertDispatchRequest& operator=(ColdExpertDispatchRequest&&) = delete;
};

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
    std::span<std::span<std::int32_t>> local_hot);

void exec_layer_routing_and_cold(
    const BackboneImpl& impl,
    int layer,
    BackboneStepBuffers::State& st,
    ColdExpertHook& hook,
    const DebugTapHook* debug);

void exec_layer_segment_b_graph(
    const BackboneImpl& impl,
    int layer,
    BackboneStepBuffers::State& st,
    bool cold_present,
    const DebugTapHook* debug = nullptr);

void exec_layer_segment_b(
    const BackboneImpl& impl, int layer, BackboneStepBuffers::State& st, const DebugTapHook* debug);

}  // namespace amiom::model::detail
