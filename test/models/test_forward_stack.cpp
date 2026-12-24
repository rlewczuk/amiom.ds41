// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/layer_table.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/model/step_state.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/ops/moe_ggml_quants.hpp"
#include "amiom/ops/moe_mxfp4.hpp"
#include "gguf_writer.hpp"
#include "models/deepseek/backbone.hpp"
#include "models/deepseek/cold_expert_baseline.hpp"
#include "temp_dir.hpp"

namespace {

using amiom::model::ColdExpertDispatchArgs;
using amiom::model::ColdExpertHook;
using amiom::model::ExpertSlot;
using amiom::model::ExpertSlotTable;
using amiom::model::LayerTable;
using amiom::model::ModelArgs;
using amiom::model::StepInputs;
using amiom::model::TapCaptureConfig;
using amiom::model::detail::ar_payload_fits_bytes;
using amiom::model::detail::ArMode;
using amiom::model::detail::ArRowSlice;
using amiom::model::detail::build_host_step_metadata;
using amiom::model::detail::DecodeArSchedule;
using amiom::model::detail::HostStepMetadata;
using amiom::model::detail::LayerSegmentPlan;
using amiom::model::detail::LocalHotRemapResult;
using amiom::model::detail::merge_sharded_argmax_host;
using amiom::model::detail::plan_decode_ar_schedule;
using amiom::model::detail::plan_layer_segments;
using amiom::model::detail::plan_p2p_ar_slices;
using amiom::model::detail::remap_local_hot_and_find_cold;
using amiom::model::detail::select_head_ar_mode;
using amiom::model::detail::select_layer_ar_modes;
using amiom::model::detail::tap_col_offset_for_layer;
using amiom::model::detail::validate_tap_capture_config;

inline constexpr std::string_view kDs41ConfigJson = R"json(
{
    "vocab_size": 129280,
    "dim": 5120,
    "moe_inter_dim": 2304,
    "n_layers": 40,
    "n_mtp_layers": 3,
    "dspark_block_size": 5,
    "dspark_noise_token_id": 128799,
    "dspark_target_layer_ids": [37, 38, 39],
    "dspark_markov_rank": 256,
    "dspark_n_routed_experts": 128,
    "dspark_n_activated_experts": 3,
    "n_heads": 64,
    "n_routed_experts": 384,
    "n_shared_experts": 1,
    "n_activated_experts": 6,
    "score_func": "sqrtsoftplus",
    "route_scale": 1.5,
    "swiglu_limit": 10.0,
    "q_lora_rank": 1280,
    "head_dim": 512,
    "rope_head_dim": 64,
    "norm_eps": 1e-20,
    "o_groups": 8,
    "o_lora_rank": 1024,
    "window_size": 128,
    "kv_source_layers": [2, 8, 14, 20],
    "index_source_layers": [2, 8, 14, 20, 24, 28, 32, 36],
    "original_seq_len": 65536,
    "rope_theta": 10000,
    "rope_factor": 16,
    "beta_fast": 32,
    "beta_slow": 1,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 512,
    "candidate_source_layer": 20,
    "candidate_topk_blocks": 2048,
    "candidate_block_size": 8,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-06,
    "engram_layer_ids": [1, 14],
    "engram_vocab_size": 16000000,
    "engram_num_embeddings": [384006168, 384016682],
    "engram_max_ngram_size": 4,
    "engram_pad_id": 2,
    "engram_compressed_vocab_size": 99092,
    "compress_rope_theta": 160000,
    "compress_ratios": [0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]
}
)json";

ModelArgs make_ds41_args() { return ModelArgs::parse(kDs41ConfigJson); }

class RecordingColdExpertHook final : public ColdExpertHook {
public:
    explicit RecordingColdExpertHook(const ExpertSlotTable& slots) : slots_(slots) {}

    void dispatch(const ColdExpertDispatchArgs& args) override {
        ++calls;
        last_layer = args.layer;
        last_active_rows = args.active_rows;
        last_bucket_rows = args.bucket_rows;
        last_top_k = args.top_k;
        amiom::model::detail::remap_local_hot_into(
            slots_,
            args.layer,
            args.active_rows,
            args.bucket_rows,
            args.top_k,
            args.picks_host,
            args.local_hot_ids_host_out,
            last_cold_experts);
    }

    int calls = 0;
    int last_layer = -1;
    int last_active_rows = -1;
    int last_bucket_rows = -1;
    int last_top_k = -1;
    std::vector<std::int32_t> last_cold_experts;

private:
    const ExpertSlotTable& slots_;
};

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("piecewise segment plan covers all 40 DS4.1 layers and L20 kv_only_for_ced") {
        const ModelArgs args = make_ds41_args();
        const LayerTable table = LayerTable::build(args, 4096, 256, 1);

        // L0: window-only, no Engram, no compressor
        const LayerSegmentPlan p0 = plan_layer_segments(table, 0, false, true);
        CHECK(!p0.runs_engram);
        CHECK(!p0.runs_compressor);
        CHECK(!p0.runs_indexer);
        CHECK(p0.runs_swa_write);
        CHECK(p0.runs_attention);
        CHECK(p0.runs_router);
        CHECK(p0.runs_segment_b);
        CHECK(!p0.captures_l37_39_tap);

        // L1 and L14: Engram layers; L14 is also a ratio-2 KV/index source
        const LayerSegmentPlan p1 = plan_layer_segments(table, 1, false, true);
        CHECK(p1.runs_engram);
        CHECK(!p1.runs_compressor);
        const LayerSegmentPlan p14 = plan_layer_segments(table, 14, false, true);
        CHECK(p14.runs_engram);
        CHECK(p14.runs_compressor);
        CHECK(p14.runs_global_kv_write);
        CHECK(p14.runs_index_k_write);
        CHECK(p14.runs_indexer);

        // L20 full mode: KV source + index source + candidate compute
        const LayerSegmentPlan p20_full = plan_layer_segments(table, 20, false, true);
        CHECK(p20_full.runs_compressor);
        CHECK(p20_full.runs_global_kv_write);
        CHECK(p20_full.runs_index_k_write);
        CHECK(p20_full.runs_indexer);
        CHECK(p20_full.runs_candidates_compute);
        CHECK(!p20_full.runs_candidates_apply);
        CHECK(p20_full.runs_attention);
        CHECK(p20_full.runs_swa_write);
        CHECK(p20_full.runs_router);

        // L20 kv_only_for_ced = true: ONLY incoming norm + compressor + Global KV + Indexer-K
        const LayerSegmentPlan p20_ced = plan_layer_segments(table, 20, true, true);
        CHECK(p20_ced.kv_only_for_ced);
        CHECK(p20_ced.runs_incoming_ar_and_norm);
        CHECK(p20_ced.runs_compressor);
        CHECK(p20_ced.runs_global_kv_write);
        CHECK(p20_ced.runs_index_k_write);
        CHECK(!p20_ced.runs_swa_write);
        CHECK(!p20_ced.runs_indexer);
        CHECK(!p20_ced.runs_attention);
        CHECK(!p20_ced.runs_post_attn_ar);
        CHECK(!p20_ced.runs_router);
        CHECK(!p20_ced.runs_routing_and_cold);
        CHECK(!p20_ced.runs_segment_b);

        // kv_only_for_ced rejected on non-candidate-source layers
        CHECK_THROWS_AS((void)plan_layer_segments(table, 0, true, false), std::invalid_argument);
        CHECK_THROWS_AS((void)plan_layer_segments(table, 14, true, false), std::invalid_argument);
        CHECK_THROWS_AS((void)plan_layer_segments(table, 21, true, false), std::invalid_argument);
        CHECK_THROWS_AS((void)plan_layer_segments(table, 39, true, false), std::invalid_argument);

        // L24 applies candidates; L37-39 capture taps with (L - 37) * dim column offsets
        const LayerSegmentPlan p24 = plan_layer_segments(table, 24, false, true);
        CHECK(p24.runs_indexer);
        CHECK(p24.runs_candidates_apply);

        for (int L = 37; L <= 39; ++L) {
            const LayerSegmentPlan p = plan_layer_segments(table, L, false, true);
            CHECK(p.captures_l37_39_tap);
            CHECK(p.tap_col_offset == static_cast<std::size_t>(L - 37) * static_cast<std::size_t>(args.dim));
        }
    }

    TEST_CASE("decode AR schedule selects fused vs plain ARs at TP4 and disables ARs at WS=1") {
        const ModelArgs args = make_ds41_args();

        // TP4 decode (R = 6 -> 6 * 5120 * 2 = 61,440 B <= 65,536 B):
        // 40 post-attn ARs + 37 non-Engram layer entries = 77 fused; L1, L14, head = 3 plain (80 total).
        const DecodeArSchedule dec4 = plan_decode_ar_schedule(args, 4, 6, 65536, false);
        REQUIRE(dec4.layers.size() == 40u);
        CHECK(dec4.layers[0].entry_ar == ArMode::None);
        CHECK(dec4.layers[1].entry_ar == ArMode::PlainDecode);
        CHECK(dec4.layers[1].has_engram);
        CHECK(dec4.layers[2].entry_ar == ArMode::FusedDecode);
        CHECK(dec4.layers[14].entry_ar == ArMode::PlainDecode);
        CHECK(dec4.layers[14].has_engram);
        CHECK(dec4.layers[15].entry_ar == ArMode::FusedDecode);
        CHECK(dec4.layers[39].post_attn_ar == ArMode::FusedDecode);
        CHECK(dec4.head_ar == ArMode::PlainDecode);
        CHECK(dec4.fused_count == 77);
        CHECK(dec4.plain_count == 3);
        CHECK(dec4.fused_count + dec4.plain_count == 80);

        // Debug tap active unfuses decode ARs so intermediate points are observable
        const DecodeArSchedule dec4_dbg = plan_decode_ar_schedule(args, 4, 4, 65536, true);
        CHECK(dec4_dbg.fused_count == 0);
        CHECK(dec4_dbg.plain_count == 80);

        // Prefill R = 7 -> 7 * 5120 * 2 = 71,680 B > 65,536 B -> TiledPrefill everywhere
        const DecodeArSchedule pre4 = plan_decode_ar_schedule(args, 4, 7, 65536, false);
        CHECK(pre4.fused_count == 0);
        CHECK(pre4.layers[0].entry_ar == ArMode::None);
        CHECK(pre4.layers[0].post_attn_ar == ArMode::TiledPrefill);
        CHECK(pre4.layers[1].entry_ar == ArMode::TiledPrefill);
        CHECK(pre4.head_ar == ArMode::TiledPrefill);

        // WS = 1: zero P2P all-reduces
        const DecodeArSchedule ws1 = plan_decode_ar_schedule(args, 1, 4, 65536, false);
        CHECK(ws1.fused_count == 0);
        CHECK(ws1.plain_count == 0);
        CHECK(ws1.head_ar == ArMode::None);
        CHECK(ws1.layers[1].entry_ar == ArMode::None);
        CHECK(ws1.layers[0].post_attn_ar == ArMode::None);

        // Invalid world_size rejected
        CHECK_THROWS_AS((void)plan_decode_ar_schedule(args, 2, 1), std::invalid_argument);

        // Shared per-layer / head AR selector agrees with plan_decode_ar_schedule and guards overflow
        for (int l = 0; l < args.n_layers; ++l) {
            const auto entry = select_layer_ar_modes(args, l, 4, 6, 65536, false);
            CHECK(entry.entry_ar == dec4.layers[static_cast<std::size_t>(l)].entry_ar);
            CHECK(entry.post_attn_ar == dec4.layers[static_cast<std::size_t>(l)].post_attn_ar);
            CHECK(entry.has_engram == dec4.layers[static_cast<std::size_t>(l)].has_engram);
        }
        CHECK(select_head_ar_mode(args, 4, 6, 65536) == ArMode::PlainDecode);
        CHECK(select_head_ar_mode(args, 4, 7, 65536) == ArMode::TiledPrefill);
        CHECK(select_head_ar_mode(args, 1, 6, 65536) == ArMode::None);
        CHECK(!ar_payload_fits_bytes(std::numeric_limits<std::size_t>::max(), 5120u, 65536u));
        CHECK(ar_payload_fits_bytes(6u, 5120u, 65536u));
        CHECK(!ar_payload_fits_bytes(7u, 5120u, 65536u));
    }

    TEST_CASE("TP4 whole-expert local-hot remapping maps local slots and masks non-local, cold, and pad rows") {
        ExpertSlotTable slots;
        slots.num_layers = 2;
        slots.num_experts = 8;
        slots.world_size = 4;
        slots.map.assign(16, ExpertSlot{.rank = -1, .slot = -1});

        // Layer 1 placement:
        // E0 -> rank 0, slot 0; E1 -> rank 1, slot 3; E2 -> rank 2, slot 1;
        // E3 -> rank 3, slot 2; E4 -> rank 0, slot 1; E5, E6, E7 -> Cold (rank = -1)
        auto set_slot = [&](int layer, int expert, std::int8_t rank, std::int32_t slot) {
            slots.map
                [static_cast<std::size_t>(layer) * static_cast<std::size_t>(slots.num_experts) +
                 static_cast<std::size_t>(expert)] = ExpertSlot{rank, slot};
        };
        set_slot(1, 0, 0, 0);
        set_slot(1, 1, 1, 3);
        set_slot(1, 2, 2, 1);
        set_slot(1, 3, 3, 2);
        set_slot(1, 4, 0, 1);

        // bucket_rows = 3, active_rows = 2 (row 2 is padded with stale picks), top_k = 4
        const std::vector<std::int32_t> picks = {
            0,
            6,
            1,
            4,  // row 0 (live): rank0(slot0), cold(6), rank1(slot3), rank0(slot1)
            5,
            2,
            3,
            6,  // row 1 (live): cold(5), rank2(slot1), rank3(slot2), cold(6)
            0,
            7,
            1,
            2,  // row 2 (pad): must be masked to -1 on all ranks and NOT trigger cold(7)!
        };

        const LocalHotRemapResult res = remap_local_hot_and_find_cold(slots, 1, 2, 3, 4, picks);
        REQUIRE(res.local_hot_ids.size() == 4u);

        // Rank 0 sees E0->0, E4->1 on row 0; all -1 on rows 1 & 2
        CHECK(res.local_hot_ids[0] == std::vector<std::int32_t>{0, -1, -1, 1, -1, -1, -1, -1, -1, -1, -1, -1});
        // Rank 1 sees E1->3 on row 0
        CHECK(res.local_hot_ids[1] == std::vector<std::int32_t>{-1, -1, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1});
        // Rank 2 sees E2->1 on row 1
        CHECK(res.local_hot_ids[2] == std::vector<std::int32_t>{-1, -1, -1, -1, -1, 1, -1, -1, -1, -1, -1, -1});
        // Rank 3 sees E3->2 on row 1
        CHECK(res.local_hot_ids[3] == std::vector<std::int32_t>{-1, -1, -1, -1, -1, -1, 2, -1, -1, -1, -1, -1});

        // Unique Cold Experts from live rows only, sorted ascending: {5, 6} (not 7 from pad row)
        CHECK(res.unique_cold_experts == std::vector<std::int32_t>{5, 6});

        // ColdExpertHook dispatch invocation seam on pure host
        RecordingColdExpertHook hook(slots);
        std::array<std::vector<std::int32_t>, 4> rank_bufs;
        std::array<std::span<std::int32_t>, 4> rank_spans;
        for (int r = 0; r < 4; ++r) {
            rank_bufs[r].assign(12, 99);
            rank_spans[r] = rank_bufs[r];
        }
        const std::vector<float> weights(12, 0.25f);
        hook.dispatch(
            ColdExpertDispatchArgs{
                .layer = 1,
                .active_rows = 2,
                .bucket_rows = 3,
                .top_k = 4,
                .picks_host = picks,
                .weights_host = weights,
                .ffn_x_device = nullptr,
                .local_hot_ids_host_out = rank_spans,
                .cold_out_rank0 = nullptr,
            });
        CHECK(hook.calls == 1);
        CHECK(hook.last_layer == 1);
        CHECK(hook.last_active_rows == 2);
        CHECK(hook.last_cold_experts == std::vector<std::int32_t>{5, 6});
        CHECK(rank_bufs[0] == res.local_hot_ids[0]);
        CHECK(rank_bufs[3] == res.local_hot_ids[3]);
    }

    TEST_CASE("TapCaptureConfig validates bounds and computes (L - 37) * dim offsets") {
        CHECK(tap_col_offset_for_layer(37, 5120) == 0u);
        CHECK(tap_col_offset_for_layer(38, 5120) == 5120u);
        CHECK(tap_col_offset_for_layer(39, 5120) == 10240u);
        CHECK_THROWS_AS((void)tap_col_offset_for_layer(36, 5120), std::invalid_argument);
        CHECK_THROWS_AS((void)tap_col_offset_for_layer(40, 5120), std::invalid_argument);

        // Disabled config (null tensor, 0 count) is always valid
        CHECK_NOTHROW(validate_tap_capture_config(TapCaptureConfig{}, 16, 5120));

        // Non-zero count with null tensor throws
        CHECK_THROWS_AS(
            validate_tap_capture_config(
                TapCaptureConfig{.l37_39_taps = nullptr, .tap_start_row = 0, .tap_row_count = 4, .tap_dst_row = 0},
                16,
                5120),
            std::invalid_argument);

        // Row slice exceeding bucket_rows throws even before tensor dereference
        amiom::Tensor empty_tensor;
        CHECK_THROWS_AS(
            validate_tap_capture_config(
                TapCaptureConfig{
                    .l37_39_taps = &empty_tensor, .tap_start_row = 12, .tap_row_count = 8, .tap_dst_row = 0},
                16,
                5120),
            std::invalid_argument);
    }

    TEST_CASE("tiled prefill P2P-AR row-slice planner partitions R > 6 within 4 MiB payload bound") {
        constexpr std::size_t kDim = 5120;
        constexpr std::size_t kPrefillMaxBytes = 4ULL << 20;  // 4,194,304 B -> 409 rows/slice (4,188,160 B)

        // R = 2048 prefill chunk -> 6 slices: 5 x 409 + 1 x 3 = 2048
        const std::vector<ArRowSlice> slices = plan_p2p_ar_slices(2048, kDim, kPrefillMaxBytes);
        REQUIRE(slices.size() == 6u);

        std::size_t covered_rows = 0;
        std::size_t expected_byte_off = 0;
        for (const ArRowSlice& s : slices) {
            CHECK(s.row_offset == covered_rows);
            CHECK(s.row_count > 0u);
            CHECK(s.byte_offset == expected_byte_off);
            CHECK(s.byte_size == s.row_count * kDim * sizeof(std::uint16_t));
            CHECK(s.byte_size <= kPrefillMaxBytes);
            covered_rows += s.row_count;
            expected_byte_off += s.byte_size;
        }
        CHECK(covered_rows == 2048u);
        CHECK(slices[0].row_count == 409u);
        CHECK(slices.back().row_count == 3u);

        // R = 7 still works with 1 slice inside 4 MiB
        const std::vector<ArRowSlice> small_prefill = plan_p2p_ar_slices(7, kDim, kPrefillMaxBytes);
        REQUIRE(small_prefill.size() == 1u);
        CHECK(small_prefill[0].row_count == 7u);
        CHECK(small_prefill[0].byte_size == 7u * kDim * 2u);

        // Payload bound smaller than 1 BF16 row rejected
        CHECK_THROWS_AS((void)plan_p2p_ar_slices(8, kDim, kDim * 2u - 1u), std::invalid_argument);
    }

    TEST_CASE("HostStepMetadata builds SWA ring slots, ratio-2 compressor partners/carry, and pad-row sentinels") {
        const ModelArgs args = make_ds41_args();
        const LayerTable table = LayerTable::build(args, 512, 64, 1);

        // Prefill 5 live tokens (pos 0..4) in bucket_rows = 8 (3 pad rows)
        const std::array<std::int32_t, 5> tokens{10, 20, 30, 40, 50};
        const StepInputs inputs{
            .step_id = 1,
            .bucket_rows = 8,
            .token_ids = tokens,
            .start_pos = 0,
            .prompt_tokens = 5,
        };
        const HostStepMetadata m = build_host_step_metadata(table, inputs, 4);
        CHECK(m.active_rows == 5);
        CHECK(m.bucket_rows == 8);
        CHECK(m.prompt_tokens == 5);
        CHECK(m.max_compress_cols1 == 5u);
        CHECK(m.max_compress_cols2 == 2u);  // (4 + 1) / 2 == 2 completed pairs: (0,1), (2,3)

        // Pad rows have -1 sentinels everywhere and k_len = 0
        for (int r = 5; r < 8; ++r) {
            CHECK(m.positions[r] == -1);
            CHECK(m.group_pos2[r] == -1);
            CHECK(m.swa_write_rows[r] == -1);
            CHECK(m.comp_write_rows1[r] == -1);
            CHECK(m.comp_write_rows2[r] == -1);
            CHECK(m.partner_batch_row[r] == -1);
            CHECK(m.partner_state_slot[r] == -1);
            CHECK(m.write_state_slot[r] == -1);
            CHECK(m.k_len1[r] == 0);
            CHECK(m.k_len2[r] == 0);
        }

        // Ratio-2 pairing: (0,1)->comp 0, (2,3)->comp 1, trailing even 4 -> carry slot 2. Prefill batches only save
        // the trailing even carry; even rows paired in-batch clear their write slot to avoid duplicate slots.
        CHECK(m.partner_batch_row[0] == -1);
        CHECK(m.write_state_slot[0] == -1);
        CHECK(m.comp_write_rows2[0] == -1);

        CHECK(m.partner_batch_row[1] == 0);
        CHECK(m.partner_state_slot[1] == -1);
        CHECK(m.write_state_slot[1] == -1);
        CHECK(m.comp_write_rows2[1] == 0);
        CHECK(m.group_pos2[1] == 0);

        CHECK(m.write_state_slot[2] == -1);
        CHECK(m.partner_batch_row[3] == 2);
        CHECK(m.partner_state_slot[3] == -1);
        CHECK(m.write_state_slot[3] == -1);
        CHECK(m.comp_write_rows2[3] == 1);
        CHECK(m.group_pos2[3] == 2);

        CHECK(m.partner_batch_row[4] == -1);
        CHECK(m.write_state_slot[4] == 2);
        CHECK(m.comp_write_rows2[4] == -1);

        // Next decode step at pos = 5 (odd): reads the even partner carry slot 2 -> writes comp row 2
        const std::array<std::int32_t, 1> dec_tok{60};
        const HostStepMetadata dec = build_host_step_metadata(
            table, StepInputs{.step_id = 2, .bucket_rows = 1, .token_ids = dec_tok, .start_pos = 5}, 4);
        CHECK(dec.prompt_tokens == 0);
        CHECK(dec.partner_batch_row[0] == -1);
        CHECK(dec.partner_state_slot[0] == 2);
        CHECK(dec.write_state_slot[0] == -1);
        CHECK(dec.comp_write_rows2[0] == 2);
        CHECK(dec.group_pos2[0] == 4);
        CHECK(dec.k_len2[0] == 3);
        CHECK(dec.k_len1[0] == 6);
        CHECK(!dec.use_chunk_ring);
        CHECK(dec.swa_copy_in_spans.empty());
        CHECK(dec.swa_copy_out_spans.empty());

        // Multi-session chunk step (>32 rows) plans SWA ring copy-in and copy-out with wrap-around
        const LayerTable multi_table = LayerTable::build(args, 512, 64, 2);
        // session 1: session_ring_offset(1) = 160, session_ring_slots = 160;
        // chunk_ring_offset() = 320, chunk_ring_slots = 192.
        // 60 rows starting at pos = 150 -> end_pos = 210:
        // copy-in: [23, 150) (127 rows); copy-out: [82, 210) (128 rows, wraps both 160 and 192 -> 3 spans).
        const std::vector<std::int32_t> chunk_toks(60, 1);
        const std::vector<std::int32_t> chunk_sess(60, 1);
        const HostStepMetadata chunk_meta = build_host_step_metadata(
            multi_table,
            StepInputs{
                .step_id = 3, .bucket_rows = 60, .token_ids = chunk_toks, .session_ids = chunk_sess, .start_pos = 150},
            16);
        CHECK(chunk_meta.use_chunk_ring);
        REQUIRE(chunk_meta.swa_copy_in_spans.size() == 1u);
        CHECK(chunk_meta.swa_copy_in_spans[0].src_row == 160 + 23);
        CHECK(chunk_meta.swa_copy_in_spans[0].dst_row == 320 + 23);
        CHECK(chunk_meta.swa_copy_in_spans[0].row_count == 127);

        REQUIRE(chunk_meta.swa_copy_out_spans.size() == 3u);
        CHECK(chunk_meta.swa_copy_out_spans[0].src_row == 320 + 82);
        CHECK(chunk_meta.swa_copy_out_spans[0].dst_row == 160 + 82);
        CHECK(chunk_meta.swa_copy_out_spans[0].row_count == 78);
        CHECK(chunk_meta.swa_copy_out_spans[1].src_row == 320 + 160);
        CHECK(chunk_meta.swa_copy_out_spans[1].dst_row == 160 + 0);
        CHECK(chunk_meta.swa_copy_out_spans[1].row_count == 32);
        CHECK(chunk_meta.swa_copy_out_spans[2].src_row == 320 + 0);
        CHECK(chunk_meta.swa_copy_out_spans[2].dst_row == 160 + 32);
        CHECK(chunk_meta.swa_copy_out_spans[2].row_count == 18);

        // Multi-session >32-row decode batch (16 sessions x 3 rows = 48 rows, each session <= 32 rows)
        // uses per-session SWA rings rather than the single-session chunk ring.
        const LayerTable table16 = LayerTable::build(args, 512, 64, 16);
        std::vector<std::int32_t> batch48_toks(48, 7);
        std::vector<std::int32_t> batch48_sess(48, 0);
        std::vector<std::int64_t> batch48_pos(48, 0);
        for (int s = 0; s < 16; ++s) {
            for (int r = 0; r < 3; ++r) {
                const auto idx = static_cast<std::size_t>(s) * 3u + static_cast<std::size_t>(r);
                batch48_sess[idx] = s;
                batch48_pos[idx] = 10 + s + r;
            }
        }
        const HostStepMetadata meta48 = build_host_step_metadata(
            table16,
            StepInputs{
                .step_id = 4,
                .bucket_rows = 48,
                .token_ids = batch48_toks,
                .session_ids = batch48_sess,
                .positions = batch48_pos,
            },
            16);
        CHECK(!meta48.use_chunk_ring);
        CHECK(meta48.swa_copy_in_spans.empty());
        CHECK(meta48.swa_copy_out_spans.empty());
        for (int s = 0; s < 16; ++s) {
            const auto idx = static_cast<std::size_t>(s) * 3u;
            const std::int64_t expected_slot =
                table16.session_ring_offset(s) + ((10 + s) % table16.session_ring_slots());
            CHECK(meta48.swa_write_rows[idx] == expected_slot);
        }

        // Mixed batch where one session exceeds 32 rows alongside another session still throws.
        std::vector<std::int32_t> mixed_bad_toks(34, 1);
        std::vector<std::int32_t> mixed_bad_sess(34, 0);
        std::vector<std::int64_t> mixed_bad_pos(34, 0);
        for (int i = 0; i < 33; ++i) {
            mixed_bad_sess[static_cast<std::size_t>(i)] = 0;
            mixed_bad_pos[static_cast<std::size_t>(i)] = i;
        }
        mixed_bad_sess[33] = 1;
        mixed_bad_pos[33] = 0;
        CHECK_THROWS_AS(
            (void)build_host_step_metadata(
                table16,
                StepInputs{
                    .step_id = 5,
                    .bucket_rows = 48,
                    .token_ids = mixed_bad_toks,
                    .session_ids = mixed_bad_sess,
                    .positions = mixed_bad_pos,
                },
                16),
            std::invalid_argument);
    }

    TEST_CASE("HostStepMetadata saves only trailing carry on long prefill chunks and all evens on decode windows") {
        using amiom::models::deepseek::compressor_carry_slot;
        const ModelArgs args = make_ds41_args();
        const LayerTable table = LayerTable::build(args, 512, 129, 2);

        // 129-row odd prefill chunk: >64 rows previously mapped multiple even positions to the same carry slot.
        std::vector<std::int32_t> toks(129, 7);
        std::vector<std::int32_t> sess(129, 1);
        const HostStepMetadata chunk = build_host_step_metadata(
            table,
            StepInputs{
                .step_id = 1,
                .bucket_rows = 129,
                .token_ids = toks,
                .session_ids = sess,
                .start_pos = 0,
                .prompt_tokens = 129,
            },
            16);
        REQUIRE(chunk.use_chunk_ring);
        for (int i = 0; i < 128; ++i) {
            CHECK(chunk.write_state_slot[static_cast<std::size_t>(i)] == -1);
            CHECK(chunk.partner_state_slot[static_cast<std::size_t>(i)] == -1);
        }
        CHECK(chunk.write_state_slot[128] == compressor_carry_slot(1, 128));
        for (int i = 1; i < 128; i += 2) {
            CHECK(chunk.partner_batch_row[static_cast<std::size_t>(i)] == i - 1);
        }

        // Decode Verify Window: every even row keeps its carry slot even when its odd partner is in-batch, so a
        // partial commit can resume from any accepted even partner.
        std::vector<std::int32_t> dec_toks(4, 3);
        std::vector<std::int32_t> dec_sess(4, 0);
        std::vector<std::int64_t> dec_pos{9, 10, 11, 12};
        const HostStepMetadata dec = build_host_step_metadata(
            table,
            StepInputs{
                .step_id = 2,
                .bucket_rows = 4,
                .token_ids = dec_toks,
                .session_ids = dec_sess,
                .positions = dec_pos,
            },
            16);
        CHECK(dec.partner_batch_row[0] == -1);
        CHECK(dec.partner_state_slot[0] == compressor_carry_slot(0, 8));
        CHECK(dec.write_state_slot[0] == -1);
        CHECK(dec.write_state_slot[1] == compressor_carry_slot(0, 10));
        CHECK(dec.partner_batch_row[2] == 1);
        CHECK(dec.partner_state_slot[2] == -1);
        CHECK(dec.write_state_slot[2] == -1);
        CHECK(dec.write_state_slot[3] == compressor_carry_slot(0, 12));

        // A decode batch with colliding even positions (>64-row span in one Session) is rejected rather than raced.
        const LayerTable single = LayerTable::build(args, 512, 64, 1);
        std::vector<std::int32_t> wide(65, 1);
        CHECK_THROWS_AS(
            (void)build_host_step_metadata(
                single, StepInputs{.step_id = 3, .bucket_rows = 65, .token_ids = wide, .start_pos = 0}, 4),
            std::invalid_argument);
    }

    TEST_CASE("merge_sharded_argmax_host picks max score and breaks ties to lowest global vocab ID") {
        const std::array<std::int32_t, 4> offsets{0, 32320, 64640, 96960};
        const std::vector<std::vector<std::int32_t>> local_ids = {
            {10, 5, 100},
            {20, 5, 200},
            {30, 5, 300},
            {40, 5, 400},
        };
        const std::vector<std::vector<float>> local_scores = {
            {1.0f, 3.5f, 2.0f},
            {4.0f, 3.5f, 2.0f},
            {2.5f, 3.5f, 5.0f},
            {3.9f, 3.5f, 5.0f},
        };
        const std::vector<std::int32_t> merged = merge_sharded_argmax_host(offsets, local_ids, local_scores);
        CHECK(merged == std::vector<std::int32_t>{32320 + 20, 5, 64640 + 300});
    }

    TEST_CASE("cold_expert baseline config rejects out-of-range staging slots and bad params") {
        using amiom::model::BaselineColdExpertConfig;
        using amiom::model::detail::validate_baseline_cold_expert_config;

        CHECK_NOTHROW(
            validate_baseline_cold_expert_config(BaselineColdExpertConfig{.staging_slots = 1, .max_rows = 8}));
        CHECK_NOTHROW(
            validate_baseline_cold_expert_config(BaselineColdExpertConfig{.staging_slots = 8, .max_rows = 8}));
        CHECK_THROWS_AS(
            validate_baseline_cold_expert_config(BaselineColdExpertConfig{.staging_slots = 0, .max_rows = 8}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            validate_baseline_cold_expert_config(BaselineColdExpertConfig{.staging_slots = 9, .max_rows = 8}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            validate_baseline_cold_expert_config(BaselineColdExpertConfig{.staging_slots = 2, .max_rows = 0}),
            std::invalid_argument);
    }
}

namespace {

std::vector<std::byte> make_finite_mxfp4_payload(std::size_t rows, std::size_t cols, std::size_t experts, int seed) {
    const std::size_t blocks_per_row = cols / 32u;
    const std::size_t total_blocks = experts * rows * blocks_per_row;
    std::vector<std::byte> buf(total_blocks * 17u);
    for (std::size_t b = 0u; b < total_blocks; ++b) {
        std::byte* p = buf.data() + b * 17u;
        // UE8M0 = 122 -> 2^-5 = 0.03125 (strictly finite, well-scaled)
        p[0] = static_cast<std::byte>(122u + ((b + static_cast<std::size_t>(seed)) % 3u));
        for (std::size_t i = 0u; i < 16u; ++i) {
            const std::uint8_t lo =
                static_cast<std::uint8_t>((b * 7u + i * 3u + static_cast<std::size_t>(seed)) & 0x0Fu);
            const std::uint8_t hi =
                static_cast<std::uint8_t>((b * 11u + i * 5u + static_cast<std::size_t>(seed) + 1u) & 0x0Fu);
            p[1u + i] = static_cast<std::byte>((hi << 4u) | lo);
        }
    }
    return buf;
}

std::vector<std::byte> make_finite_q3k_payload(std::size_t rows, std::size_t cols, std::size_t experts, int seed) {
    // block_q3_K: hmask[32], qs[64], scales[12], fp16 d[2] = 110 bytes per 256 elements.
    const std::size_t blocks_per_row = cols / 256u;
    const std::size_t total_blocks = experts * rows * blocks_per_row;
    std::vector<std::byte> buf(total_blocks * 110u);
    for (std::size_t b = 0u; b < total_blocks; ++b) {
        std::byte* p = buf.data() + b * 110u;
        for (std::size_t i = 0u; i < 108u; ++i) {
            p[i] = static_cast<std::byte>((b * 29u + i * 13u + static_cast<std::size_t>(seed)) & 0xFFu);
        }
        // Small positive IEEE FP16 scale d = 2^-7 = 0.0078125 (0x2000)
        const std::uint16_t d_fp16 = 0x2000u;
        std::memcpy(p + 108u, &d_fp16, sizeof(d_fp16));
    }
    return buf;
}

void run_cold_expert_parity_test(amiom::gguf::Type gguf_type, amiom::DataType dt) {
    constexpr std::size_t kDim = 256;
    constexpr std::size_t kInter = 256;
    constexpr int kExperts = 4;
    constexpr int kTopK = 2;
    constexpr int kActiveRows = 3;
    constexpr int kBucketRows = 4;

    amiom::test::TempDir tmp;
    const std::filesystem::path gguf_path = tmp.root() / "experts.gguf";

    auto make_payload = [&](std::size_t r, std::size_t c, int seed) {
        return (gguf_type == amiom::gguf::Type::MXFP4) ? make_finite_mxfp4_payload(r, c, kExperts, seed)
                                                       : make_finite_q3k_payload(r, c, kExperts, seed);
    };
    const auto gate_bytes = make_payload(kInter, kDim, 1);
    const auto up_bytes = make_payload(kInter, kDim, 2);
    const auto down_bytes = make_payload(kDim, kInter, 3);

    amiom::test::GgufWriter writer;
    writer.add_string("general.architecture", "deepseek41");
    writer.add_u32("deepseek41.block_count", 1);
    writer.add_u32("deepseek41.expert_count", kExperts);
    writer.add_u32("deepseek41.embedding_length", kDim);
    writer.add_u32("deepseek41.expert_feed_forward_length", kInter);
    writer.add_tensor("blk.0.ffn_gate_exps.weight", gguf_type, {kDim, kInter, kExperts}, gate_bytes);
    writer.add_tensor("blk.0.ffn_up_exps.weight", gguf_type, {kDim, kInter, kExperts}, up_bytes);
    writer.add_tensor("blk.0.ffn_down_exps.weight", gguf_type, {kInter, kDim, kExperts}, down_bytes);
    writer.write(gguf_path);

    const amiom::GgufSet gguf(gguf_path);
    amiom::Device dev(0);

    ModelArgs args;
    args.n_layers = 1;
    args.dim = static_cast<int>(kDim);
    args.moe_inter_dim = static_cast<int>(kInter);
    args.n_routed_experts = kExperts;
    args.n_activated_experts = kTopK;
    args.swiglu_limit = 10.0;

    // All-Cold ExpertSlotTable so all 4 experts must stream on-demand through a 2-slot staging buffer
    // (forcing 2 staging batches to test multi-batch accumulation!).
    ExpertSlotTable slots;
    slots.num_layers = 1;
    slots.num_experts = kExperts;
    slots.world_size = 1;
    slots.layer_formats.push_back(
        amiom::model::LayerExpertFormat{
            .matrix_dtypes = {dt, dt, dt},
            .matrix_slice_bytes =
                {gate_bytes.size() / kExperts, up_bytes.size() / kExperts, down_bytes.size() / kExperts},
        });
    slots.map.assign(kExperts, ExpertSlot{.rank = -1, .slot = -1});

    amiom::model::BaselineColdExpertHook hook(
        &gguf,
        slots,
        args,
        &dev,
        amiom::model::BaselineColdExpertConfig{
            .staging_slots = 2,
            .max_rows = kBucketRows,
            .swiglu_limit = 10.0f,
        });

    // Verify zero host RAM mirror: host_read_buf_bytes is at most one expert matrix slice (plus O_DIRECT alignment),
    // far smaller than the total GGUF expert bytes across all 4 experts x 3 matrices.
    const std::size_t total_gguf_expert_bytes = gate_bytes.size() + up_bytes.size() + down_bytes.size();
    CHECK(hook.stats().host_read_buf_bytes < total_gguf_expert_bytes / 2u);
    CHECK(hook.stats().staging_vram_bytes > 0u);

    // Deterministic input x [kBucketRows, kDim] BF16, picks [kBucketRows, kTopK], weights [kBucketRows, kTopK]
    std::vector<std::uint16_t> x_host(kBucketRows * kDim);
    for (std::size_t i = 0u; i < x_host.size(); ++i) {
        const float v = std::sin(static_cast<float>(i) * 0.037f) * 0.5f;
        x_host[i] = amiom::BFloat16::from_float_rne(v).bits;
    }
    const std::vector<std::int32_t> picks_host = {
        0,
        3,  // row 0 (live): batch 0 (E0) + batch 1 (E3)
        1,
        2,  // row 1 (live): batch 0 (E1) + batch 1 (E2)
        2,
        0,  // row 2 (live): batch 1 (E2) + batch 0 (E0)
        3,
        1,  // row 3 (pad): must be skipped!
    };
    const std::vector<float> weights_host = {
        0.6f,
        0.4f,
        0.3f,
        0.7f,
        0.5f,
        0.5f,
        1.0f,
        1.0f,
    };

    amiom::Tensor x_dev =
        amiom::Tensor::from_vector<std::uint16_t>(x_host, amiom::Shape{kBucketRows, kDim}, amiom::DataType::BF16, dev);
    amiom::Tensor cold_out = amiom::zeros(amiom::Shape{kBucketRows, kDim}, amiom::DataType::BF16, dev);

    std::vector<std::int32_t> local_hot_rank0(
        static_cast<std::size_t>(kBucketRows) * static_cast<std::size_t>(kTopK), 99);
    std::array<std::span<std::int32_t>, 1> hot_spans{local_hot_rank0};

    hook.dispatch(
        ColdExpertDispatchArgs{
            .layer = 0,
            .active_rows = kActiveRows,
            .bucket_rows = kBucketRows,
            .top_k = kTopK,
            .picks_host = picks_host,
            .weights_host = weights_host,
            .ffn_x_device = &x_dev,
            .local_hot_ids_host_out = hot_spans,
            .cold_out_rank0 = &cold_out,
        });
    dev.compute_stream().synchronize();

    // All local_hot_ids must be -1 since every expert is Cold
    for (std::int32_t id : local_hot_rank0) {
        CHECK(id == -1);
    }
    CHECK(hook.stats().dispatches == 1u);
    CHECK(hook.stats().cold_expert_loads == 4u);

    // Independent all-hot GPU reference execution
    amiom::Tensor w1_all =
        amiom::Tensor::from_vector<std::byte>(gate_bytes, amiom::Shape{kExperts, kInter, kDim}, dt, dev);
    amiom::Tensor w3_all =
        amiom::Tensor::from_vector<std::byte>(up_bytes, amiom::Shape{kExperts, kInter, kDim}, dt, dev);
    amiom::Tensor w2_all =
        amiom::Tensor::from_vector<std::byte>(down_bytes, amiom::Shape{kExperts, kDim, kInter}, dt, dev);
    amiom::Tensor picks_dev = amiom::Tensor::from_vector<std::int32_t>(
        picks_host, amiom::Shape{kBucketRows, kTopK}, amiom::DataType::I32, dev);
    amiom::Tensor weights_dev =
        amiom::Tensor::from_vector<float>(weights_host, amiom::Shape{kBucketRows, kTopK}, amiom::DataType::F32, dev);
    const std::array<std::int32_t, 1> active_tok{kActiveRows};
    amiom::Tensor active_dev =
        amiom::Tensor::from_vector<std::int32_t>(active_tok, amiom::Shape{1}, amiom::DataType::I32, dev);

    amiom::Tensor ref_out = (dt == amiom::DataType::MXFP4) ? amiom::ops::moe_mxfp4(
                                                                 x_dev,
                                                                 w1_all,
                                                                 w3_all,
                                                                 w2_all,
                                                                 picks_dev,
                                                                 weights_dev,
                                                                 {.swiglu_limit = 10.0f, .active_tokens = &active_dev})
                                                           : amiom::ops::moe_ggml(
                                                                 x_dev,
                                                                 w1_all,
                                                                 w3_all,
                                                                 w2_all,
                                                                 picks_dev,
                                                                 weights_dev,
                                                                 {.swiglu_limit = 10.0f, .active_tokens = &active_dev});
    dev.compute_stream().synchronize();

    const std::vector<std::uint16_t> got = cold_out.to_vector<std::uint16_t>();
    const std::vector<std::uint16_t> ref = ref_out.to_vector<std::uint16_t>();
    REQUIRE(got.size() == ref.size());

    float max_abs_diff = 0.0f;
    float max_abs_val = 0.0f;
    for (std::size_t r = 0u; r < static_cast<std::size_t>(kActiveRows); ++r) {
        for (std::size_t c = 0u; c < kDim; ++c) {
            const float gv = amiom::BFloat16{got[r * kDim + c]}.to_float();
            const float rv = amiom::BFloat16{ref[r * kDim + c]}.to_float();
            REQUIRE(std::isfinite(gv));
            REQUIRE(std::isfinite(rv));
            max_abs_diff = std::max(max_abs_diff, std::fabs(gv - rv));
            max_abs_val = std::max(max_abs_val, std::fabs(rv));
        }
    }
    CHECK(max_abs_val > 1e-4f);
    CHECK(max_abs_diff <= 1e-3f);
}

ModelArgs make_synthetic_40l_args() {
    ModelArgs args;
    args.vocab_size = 256;
    args.dim = 512;
    args.n_layers = 40;
    args.head_dim = 512;
    args.index_head_dim = 128;
    args.window_size = 128;
    args.compress_ratios.assign(40, 1);
    args.compress_ratios[0] = 0;
    args.compress_ratios[1] = 0;
    for (int l = 2; l < 20; ++l) {
        args.compress_ratios[static_cast<std::size_t>(l)] = 2;
    }
    args.kv_source_layers = {2, 8, 14, 20};
    args.index_source_layers = {2, 8, 14, 20, 24, 28, 32, 36};
    args.candidate_source_layer = 20;
    args.n_activated_experts = 2;
    args.route_scale = 1.5;
    args.n_routed_experts = 4;
    args.moe_inter_dim = 256;
    args.swiglu_limit = 10.0;
    args.engram_layer_ids = {};
    args.norm_eps = 1e-20;
    args.hc_eps = 1e-6;
    args.hc_mult = 4;
    args.hc_sinkhorn_iters = 20;
    args.n_heads = 8;
    args.q_lora_rank = 128;
    args.rope_head_dim = 64;
    args.o_groups = 2;
    args.o_lora_rank = 128;
    args.original_seq_len = 65536;
    args.rope_theta = 10000.0;
    args.compress_rope_theta = 160000.0;
    args.rope_factor = 16.0;
    args.beta_fast = 32.0;
    args.beta_slow = 1.0;
    return args;
}

amiom::Tensor make_det_bf16_tensor(amiom::Shape shape, float scale, int seed, amiom::Device& dev) {
    const std::size_t n = shape.numel();
    std::vector<std::uint16_t> host(n);
    for (std::size_t i = 0u; i < n; ++i) {
        const std::uint32_t h = static_cast<std::uint32_t>(
            (i * 2654435761ULL) ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(seed)) * 2246822519ULL));
        const float v = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * scale;
        host[i] = amiom::BFloat16::from_float_rne(v).bits;
    }
    return amiom::Tensor::from_vector<std::uint16_t>(host, std::move(shape), amiom::DataType::BF16, dev);
}

amiom::Tensor make_det_f32_tensor(amiom::Shape shape, float val, amiom::Device& dev) {
    std::vector<float> host(shape.numel(), val);
    return amiom::Tensor::from_vector<float>(host, std::move(shape), amiom::DataType::F32, dev);
}

amiom::model::DenseMatrixWeight make_bf16_dense(amiom::Shape shape, float scale, int seed, amiom::Device& dev) {
    amiom::model::DenseMatrixWeight w;
    w.kind = amiom::model::DenseMatrixWeight::Kind::Bf16;
    w.raw = make_det_bf16_tensor(std::move(shape), scale, seed, dev);
    return w;
}

// Builds a compact in-memory 40-layer DS4.1 BackboneWeights (zero disk writes, ~190 MiB VRAM).
// Reuses shared layer weight tensors across layers with distinct per-layer norm/router/mHC seeds
// to keep construction under 0.2 s while exercising all 40 layers, all KV/index/candidate sources,
// and L37-39 taps.
amiom::model::BackboneWeights make_synthetic_40l_weights(amiom::Device& dev) {
    const ModelArgs args = make_synthetic_40l_args();
    const auto D = static_cast<std::size_t>(args.dim);
    const auto I = static_cast<std::size_t>(args.moe_inter_dim);
    const auto H = static_cast<std::size_t>(args.n_heads);
    const auto HD = static_cast<std::size_t>(args.head_dim);
    const auto Q = static_cast<std::size_t>(args.q_lora_rank);
    const auto OG = static_cast<std::size_t>(args.o_groups);
    const auto OL = static_cast<std::size_t>(args.o_lora_rank);
    const auto E = static_cast<std::size_t>(args.n_routed_experts);
    constexpr std::size_t kIdxH = 32;
    const auto ID = static_cast<std::size_t>(args.index_head_dim);

    amiom::model::BackboneWeights bw;
    bw.args = args;
    bw.world_size = 1;

    // Host TokenEmbedding [vocab_size, dim] BF16
    std::vector<std::byte> emb_raw(static_cast<std::size_t>(args.vocab_size) * D * sizeof(std::uint16_t));
    auto* emb_u16 = reinterpret_cast<std::uint16_t*>(emb_raw.data());
    for (std::size_t t = 0u; t < static_cast<std::size_t>(args.vocab_size); ++t) {
        for (std::size_t d = 0u; d < D; ++d) {
            const float v = std::sin(static_cast<float>(t * 17u + d) * 0.05f) * 0.25f;
            emb_u16[t * D + d] = amiom::BFloat16::from_float_rne(v).bits;
        }
    }
    bw.embed = amiom::model::TokenEmbedding::from_raw(amiom::gguf::Type::BF16, args.vocab_size, D, std::move(emb_raw));

    // Shared small dense weights (reused across layers to keep test fast & memory light)
    const amiom::Tensor norm_d = make_det_f32_tensor(amiom::Shape{D}, 1.0f, dev);
    const amiom::Tensor norm_q = make_det_f32_tensor(amiom::Shape{Q}, 1.0f, dev);
    const amiom::Tensor norm_hd = make_det_f32_tensor(amiom::Shape{HD}, 1.0f, dev);
    const amiom::Tensor norm_idx = make_det_f32_tensor(amiom::Shape{ID}, 1.0f, dev);
    const amiom::Tensor sink_h = make_det_f32_tensor(amiom::Shape{H}, 0.0f, dev);
    const amiom::Tensor hc_fn = make_det_f32_tensor(amiom::Shape{24u, 4u * D}, 0.002f, dev);
    const amiom::Tensor hc_base = make_det_f32_tensor(amiom::Shape{24u}, 0.0f, dev);
    const amiom::Tensor hc_scale = make_det_f32_tensor(amiom::Shape{3u}, 0.1f, dev);

    const amiom::Tensor wq_a = make_det_bf16_tensor(amiom::Shape{Q, D}, 0.02f, 10, dev);
    const amiom::model::DenseMatrixWeight wq_b = make_bf16_dense(amiom::Shape{H * HD, Q}, 0.02f, 11, dev);
    const amiom::Tensor wkv = make_det_bf16_tensor(amiom::Shape{HD, D}, 0.02f, 12, dev);
    const amiom::Tensor wo_a = make_det_bf16_tensor(amiom::Shape{OG, OL, (H * HD) / OG}, 0.02f, 13, dev);
    const amiom::model::DenseMatrixWeight wo_b = make_bf16_dense(amiom::Shape{D, OG * OL}, 0.02f, 14, dev);
    const amiom::Tensor comp_wkv = make_det_bf16_tensor(amiom::Shape{HD, D}, 0.02f, 15, dev);
    const amiom::Tensor comp_wgate = make_det_bf16_tensor(amiom::Shape{HD, D}, 0.02f, 16, dev);
    const amiom::Tensor idx_wk = make_det_bf16_tensor(amiom::Shape{ID, HD}, 0.02f, 17, dev);
    const amiom::Tensor idx_wq_b = make_det_bf16_tensor(amiom::Shape{kIdxH * ID, Q}, 0.02f, 18, dev);
    const amiom::Tensor idx_wproj = make_det_bf16_tensor(amiom::Shape{kIdxH, D}, 0.02f, 19, dev);
    const amiom::Tensor gate_w = make_det_bf16_tensor(amiom::Shape{E, D}, 0.05f, 20, dev);
    const amiom::Tensor gate_b = make_det_f32_tensor(amiom::Shape{E}, 0.0f, dev);
    const amiom::model::DenseMatrixWeight sh_w1 = make_bf16_dense(amiom::Shape{I, D}, 0.02f, 21, dev);
    const amiom::model::DenseMatrixWeight sh_w3 = make_bf16_dense(amiom::Shape{I, D}, 0.02f, 22, dev);
    const amiom::model::DenseMatrixWeight sh_w2 = make_bf16_dense(amiom::Shape{D, I}, 0.02f, 23, dev);

    const auto exp_w1_bytes = make_finite_mxfp4_payload(I, D, E, 31);
    const auto exp_w3_bytes = make_finite_mxfp4_payload(I, D, E, 32);
    const auto exp_w2_bytes = make_finite_mxfp4_payload(D, I, E, 33);
    const amiom::Tensor exp_w1 =
        amiom::Tensor::from_vector<std::byte>(exp_w1_bytes, amiom::Shape{E, I, D}, amiom::DataType::MXFP4, dev);
    const amiom::Tensor exp_w3 =
        amiom::Tensor::from_vector<std::byte>(exp_w3_bytes, amiom::Shape{E, I, D}, amiom::DataType::MXFP4, dev);
    const amiom::Tensor exp_w2 =
        amiom::Tensor::from_vector<std::byte>(exp_w2_bytes, amiom::Shape{E, D, I}, amiom::DataType::MXFP4, dev);

    amiom::model::RankWeights rw;
    rw.rank = 0;
    rw.device = &dev;
    rw.vocab_offset = 0;
    rw.vocab_local = args.vocab_size;
    rw.index_n_heads = static_cast<int>(kIdxH);
    rw.output_norm = norm_d;
    rw.output_weight = make_bf16_dense(amiom::Shape{static_cast<std::size_t>(args.vocab_size), D}, 0.05f, 99, dev);
    rw.layers.resize(static_cast<std::size_t>(args.n_layers));

    auto is_in = [](const std::vector<int>& vec, int l) { return std::find(vec.begin(), vec.end(), l) != vec.end(); };

    for (int l = 0; l < args.n_layers; ++l) {
        auto& lw = rw.layers[static_cast<std::size_t>(l)];
        lw.attn_norm = norm_d;
        lw.attn_q_a_norm = norm_q;
        lw.attn_kv_a_norm = norm_hd;
        lw.ffn_norm = norm_d;
        lw.attn_sink = sink_h;
        lw.attn_wq_a = wq_a;
        lw.attn_wq_b = wq_b;
        lw.attn_wkv = wkv;
        lw.attn_wo_a = wo_a;
        lw.attn_wo_b = wo_b;
        if (is_in(args.kv_source_layers, l)) {
            lw.comp_norm = norm_hd;
            lw.comp_wkv = comp_wkv;
            if (args.compress_ratios[static_cast<std::size_t>(l)] > 1) {
                lw.comp_wgate = comp_wgate;
            }
            lw.idx_wk = idx_wk;
            lw.idx_k_norm = norm_idx;
        }
        if (is_in(args.index_source_layers, l)) {
            lw.idx_wq_b = idx_wq_b;
            lw.idx_weights_proj = idx_wproj;
        }
        lw.hc_attn_fn = hc_fn;
        lw.hc_attn_base = hc_base;
        lw.hc_attn_scale = hc_scale;
        lw.hc_ffn_fn = hc_fn;
        lw.hc_ffn_base = hc_base;
        lw.hc_ffn_scale = hc_scale;
        lw.has_engram = false;
        lw.ffn_gate_weight = gate_w;
        lw.ffn_gate_bias = gate_b;
        lw.shared_w1 = sh_w1;
        lw.shared_w3 = sh_w3;
        lw.shared_w2 = sh_w2;
    }
    bw.ranks.push_back(std::move(rw));

    // All experts Hot on rank 0
    bw.expert_slots.num_layers = args.n_layers;
    bw.expert_slots.num_experts = args.n_routed_experts;
    bw.expert_slots.world_size = 1;
    bw.expert_slots.layer_formats.assign(
        static_cast<std::size_t>(args.n_layers),
        amiom::model::LayerExpertFormat{
            .matrix_dtypes = {amiom::DataType::MXFP4, amiom::DataType::MXFP4, amiom::DataType::MXFP4},
            .matrix_slice_bytes = {exp_w1_bytes.size() / E, exp_w3_bytes.size() / E, exp_w2_bytes.size() / E},
        });
    bw.expert_slots.map.resize(
        static_cast<std::size_t>(args.n_layers) * static_cast<std::size_t>(args.n_routed_experts));
    bw.expert_slots.pools.resize(1);
    bw.expert_slots.pools[0].resize(static_cast<std::size_t>(args.n_layers));
    for (int l = 0; l < args.n_layers; ++l) {
        auto& pool = bw.expert_slots.pools[0][static_cast<std::size_t>(l)];
        pool.w1 = exp_w1;
        pool.w3 = exp_w3;
        pool.w2 = exp_w2;
        pool.expert_ids = {0, 1, 2, 3};
        for (int e = 0; e < args.n_routed_experts; ++e) {
            bw.expert_slots.map
                [static_cast<std::size_t>(l) * static_cast<std::size_t>(args.n_routed_experts) +
                 static_cast<std::size_t>(e)] = ExpertSlot{.rank = 0, .slot = e};
        }
    }
    return bw;
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("cold_expert BaselineColdExpertHook matches all-hot GPU execution for MXFP4 and Q3_K") {
        run_cold_expert_parity_test(amiom::gguf::Type::MXFP4, amiom::DataType::MXFP4);
        run_cold_expert_parity_test(amiom::gguf::Type::Q3_K, amiom::DataType::Q3_K);
    }

    TEST_CASE("embed_and_buffers Backbone construction, buffer allocation, and run_embed_and_engram_start") {
        amiom::Device dev(0);
        const amiom::model::BackboneWeights bw = make_synthetic_40l_weights(dev);
        const amiom::model::KvCache kv(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 256,
                .chunk_tokens = 64,
                .mode = amiom::model::KvMode::CompactFp4Fp8,
            });

        amiom::model::Backbone backbone(bw, 512);
        CHECK(backbone.world_size() == 1);
        CHECK(backbone.max_rope_positions() == 512u);

        amiom::model::BackboneStepBuffers bufs = amiom::model::BackboneStepBuffers::allocate(
            bw, kv, amiom::model::BackboneStepConfig{.max_rows = 8, .max_logit_rows = 8, .indexer_tile_rows = 4});
        CHECK(bufs.world_size() == 1);
        CHECK(bufs.max_rows() == 8u);
        CHECK(bufs.total_vram_bytes(0) > 0u);

        const std::array<std::int32_t, 3> toks{5, 17, 42};
        backbone.run_embed_and_engram_start(
            bufs, nullptr, StepInputs{.step_id = 1, .bucket_rows = 4, .token_ids = toks, .start_pos = 0});
        dev.compute_stream().synchronize();

        CHECK(bufs.active_rows() == 3);
        CHECK(bufs.bucket_rows() == 4);

        // Verify streams_device(0) [4, 4, D] F32 replicates host TokenEmbedding across all 4 streams
        // for live rows 0..2 and zeros pad row 3.
        const std::vector<float> streams = bufs.streams_device(0).to_vector<float>();
        const auto D = static_cast<std::size_t>(bw.args.dim);
        REQUIRE(streams.size() == std::size_t{4} * 4u * D);

        std::vector<std::uint16_t> expected_bf16(3u * D);
        bw.embed.gather_bf16(toks, expected_bf16);
        for (std::size_t r = 0u; r < 3u; ++r) {
            for (std::size_t s = 0u; s < 4u; ++s) {
                for (std::size_t d = 0u; d < D; ++d) {
                    const float got = streams[(r * 4u + s) * D + d];
                    const float exp = amiom::BFloat16{expected_bf16[r * D + d]}.to_float();
                    CHECK(got == doctest::Approx(exp));
                }
            }
        }
        // Pad row 3 is strictly zero
        for (std::size_t s = 0u; s < 4u; ++s) {
            for (std::size_t d = 0u; d < D; ++d) {
                CHECK(streams[(std::size_t{3} * 4u + s) * D + d] == 0.0f);
            }
        }
    }

    TEST_CASE(
        "layer_segments piecewise Segment A, routing/cold, Segment B, L20 CED kv_only, L37-39 taps, DebugTapHook") {
        amiom::Device dev(0);
        const amiom::model::BackboneWeights bw = make_synthetic_40l_weights(dev);
        const auto D = static_cast<std::size_t>(bw.args.dim);
        amiom::model::KvCache kv(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 256,
                .chunk_tokens = 64,
                .mode = amiom::model::KvMode::CompactFp4Fp8,
            });

        amiom::model::Backbone backbone(bw, 512);
        amiom::model::BackboneStepBuffers bufs = amiom::model::BackboneStepBuffers::allocate(
            bw, kv, amiom::model::BackboneStepConfig{.max_rows = 8, .max_logit_rows = 8, .indexer_tile_rows = 2});
        amiom::model::BaselineColdExpertHook hook(
            nullptr,
            bw.expert_slots,
            bw.args,
            &dev,
            amiom::model::BaselineColdExpertConfig{.staging_slots = 2, .max_rows = 8});

        // 1. Single-token step at pos = 0 (exercises max_compress_cols == 0 on ratio-2 layers L2..19!)
        const std::array<std::int32_t, 1> tok0{7};
        backbone.run_embed_and_engram_start(
            bufs, nullptr, StepInputs{.step_id = 1, .bucket_rows = 1, .token_ids = tok0, .start_pos = 0});
        for (int l = 0; l < bw.args.n_layers; ++l) {
            backbone.run_layer_segment_a(l, bufs, kv, nullptr);
            backbone.run_layer_routing_and_cold(l, bufs, hook);
            backbone.run_layer_segment_b(l, bufs);
        }
        dev.compute_stream().synchronize();

        // 2. Multi-row step continuing at pos = 1..3 (odd pos 1 reads carry state from pos 0!)
        //    Capture L37-39 taps on rows [1, 3) into tap_dst_row = 1 of [4, 3*D] BF16,
        //    and record L37-39 streams via DebugTapHook to verify max |delta| == 0 in BF16!
        const std::array<std::int32_t, 3> toks1{11, 22, 33};
        amiom::Tensor taps_dev = amiom::zeros(amiom::Shape{4u, 3u * D}, amiom::DataType::BF16, dev);
        const TapCaptureConfig tap_cfg{
            .l37_39_taps = &taps_dev,
            .tap_start_row = 1u,
            .tap_row_count = 2u,
            .tap_dst_row = 1u,
        };

        std::array<std::vector<float>, 3> captured_streams;
        int debug_fire_count = 0;
        amiom::model::DebugTapHook debug_hook{
            .on_point =
                [&](int layer, std::string_view point, const amiom::Tensor& t) {
                    ++debug_fire_count;
                    if (point == "in" && layer >= 37 && layer <= 39) {
                        captured_streams[static_cast<std::size_t>(layer - 37)] = t.to_vector<float>();
                    }
                },
        };

        backbone.run_embed_and_engram_start(
            bufs, nullptr, StepInputs{.step_id = 2, .bucket_rows = 4, .token_ids = toks1, .start_pos = 1});
        for (int l = 0; l < bw.args.n_layers; ++l) {
            backbone.run_layer_segment_a(l, bufs, kv, nullptr, tap_cfg, false, &debug_hook);
            backbone.run_layer_routing_and_cold(l, bufs, hook, &debug_hook);
            backbone.run_layer_segment_b(l, bufs, &debug_hook);
        }
        dev.compute_stream().synchronize();
        CHECK(debug_fire_count > 40);

        const std::vector<std::uint16_t> taps_got = taps_dev.to_vector<std::uint16_t>();
        for (int li = 0; li < 3; ++li) {
            REQUIRE(!captured_streams[static_cast<std::size_t>(li)].empty());
            const auto& st_vec = captured_streams[static_cast<std::size_t>(li)];
            for (std::size_t k = 0u; k < 2u; ++k) {
                const std::size_t src_row = 1u + k;
                const std::size_t dst_row = 1u + k;
                for (std::size_t d = 0u; d < D; ++d) {
                    const float mean =
                        0.25f * (st_vec[(src_row * 4u + 0u) * D + d] + st_vec[(src_row * 4u + 1u) * D + d] +
                                 st_vec[(src_row * 4u + 2u) * D + d] + st_vec[(src_row * 4u + 3u) * D + d]);
                    REQUIRE(std::isfinite(mean));
                    const std::uint16_t exp_bits = amiom::BFloat16::from_float_rne(mean).bits;
                    const std::uint16_t got_bits = taps_got[dst_row * (3u * D) + static_cast<std::size_t>(li) * D + d];
                    CHECK(got_bits == exp_bits);
                }
            }
        }

        // 3. L20 kv_only_for_ced = true throws on non-L20, and on fresh zeroed KV writes L20 Global KV and Indexer-K
        //    bit-identically to full L20 execution while leaving L20 SWA ring strictly zeroed.
        CHECK_THROWS_AS(backbone.run_layer_segment_a(19, bufs, kv, nullptr, {}, true), std::invalid_argument);

        amiom::model::KvCache kv_full(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 256,
                .chunk_tokens = 64,
                .mode = amiom::model::KvMode::CompactFp4Fp8,
            });
        amiom::model::KvCache kv_ced(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 256,
                .chunk_tokens = 64,
                .mode = amiom::model::KvMode::CompactFp4Fp8,
            });

        const std::array<std::int32_t, 2> ced_toks{15, 29};
        backbone.run_embed_and_engram_start(
            bufs, nullptr, StepInputs{.step_id = 3, .bucket_rows = 2, .token_ids = ced_toks, .start_pos = 0});
        for (int l = 0; l < 20; ++l) {
            backbone.run_layer_segment_a(l, bufs, kv_full, nullptr);
            backbone.run_layer_routing_and_cold(l, bufs, hook);
            backbone.run_layer_segment_b(l, bufs);
        }

        // Run L20 kv_only_for_ced = true on fresh kv_ced, then full L20 on kv_full using the identical L19->L20 inputs.
        backbone.run_layer_segment_a(20, bufs, kv_ced, nullptr, {}, true);
        backbone.run_layer_segment_a(20, bufs, kv_full, nullptr, {}, false);
        dev.compute_stream().synchronize();

        const int group20 = kv_full.layer_table()[20].kv_group;
        const std::vector<std::uint8_t> ced_glob = kv_ced.compressed_kv(0, group20).to_vector<std::uint8_t>();
        const std::vector<std::uint8_t> full_glob = kv_full.compressed_kv(0, group20).to_vector<std::uint8_t>();
        const std::vector<std::uint8_t> ced_idxk = kv_ced.index_k(0, 20).to_vector<std::uint8_t>();
        const std::vector<std::uint8_t> full_idxk = kv_full.index_k(0, 20).to_vector<std::uint8_t>();
        const std::vector<std::uint8_t> ced_swa = kv_ced.swa_ring(0, 20).to_vector<std::uint8_t>();
        const std::vector<std::uint8_t> full_swa = kv_full.swa_ring(0, 20).to_vector<std::uint8_t>();

        auto any_nonzero = [](const std::vector<std::uint8_t>& v) {
            return std::any_of(v.begin(), v.end(), [](std::uint8_t b) { return b != 0u; });
        };
        CHECK(any_nonzero(ced_glob));
        CHECK(ced_glob == full_glob);
        CHECK(any_nonzero(ced_idxk));
        CHECK(ced_idxk == full_idxk);
        CHECK(!any_nonzero(ced_swa));
        CHECK(any_nonzero(full_swa));
    }

    TEST_CASE("head_and_forward forward_step, run_head_segment, and standalone lm_head_forward match identically") {
        amiom::Device dev(0);
        const amiom::model::BackboneWeights bw = make_synthetic_40l_weights(dev);
        const auto D = static_cast<std::size_t>(bw.args.dim);
        const auto V = static_cast<std::size_t>(bw.args.vocab_size);
        amiom::model::KvCache kv(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 256,
                .chunk_tokens = 64,
                .mode = amiom::model::KvMode::CompactFp4Fp8,
            });

        amiom::model::Backbone backbone(bw, 512);
        amiom::model::BackboneStepBuffers bufs = amiom::model::BackboneStepBuffers::allocate(
            bw, kv, amiom::model::BackboneStepConfig{.max_rows = 8, .max_logit_rows = 4, .indexer_tile_rows = 4});
        amiom::model::BaselineColdExpertHook hook(
            nullptr,
            bw.expert_slots,
            bw.args,
            &dev,
            amiom::model::BaselineColdExpertConfig{.staging_slots = 2, .max_rows = 8});

        const std::array<std::int32_t, 4> toks{3, 14, 15, 92};
        amiom::Tensor logits_head = amiom::zeros(amiom::Shape{2u, V}, amiom::DataType::BF16, dev);
        std::vector<std::int32_t> argmax_head;

        backbone.forward_step(
            bufs,
            kv,
            nullptr,
            hook,
            StepInputs{.step_id = 1, .bucket_rows = 4, .token_ids = toks, .start_pos = 0, .update_kv_reach = true},
            amiom::model::HeadOutputs{
                .logit_start_row = 2u,
                .logit_row_count = 2u,
                .argmax_ids_host = &argmax_head,
                .logits_rank0 = &logits_head,
                .compute_argmax = true,
            });
        dev.compute_stream().synchronize();

        CHECK(kv.session_position(0) == 4);
        REQUIRE(argmax_head.size() == 2u);

        // Standalone lm_head_forward on the same final_norm slice must match identically
        amiom::Tensor final_norm = bufs.final_norm_device(0);
        amiom::Tensor normed_slice =
            final_norm.view(2u * D * sizeof(std::uint16_t), amiom::Shape{2u, D}, amiom::DataType::BF16);
        std::array<amiom::Tensor, 1> per_rank{normed_slice};
        amiom::Tensor logits_standalone = amiom::zeros(amiom::Shape{2u, V}, amiom::DataType::BF16, dev);
        std::vector<std::int32_t> argmax_standalone;

        backbone.lm_head_forward(
            per_rank,
            amiom::model::HeadOutputs{
                .logit_start_row = 0u,
                .logit_row_count = 2u,
                .argmax_ids_host = &argmax_standalone,
                .logits_rank0 = &logits_standalone,
                .compute_argmax = true,
            },
            bufs);
        dev.compute_stream().synchronize();

        const std::vector<std::uint16_t> got_head = logits_head.to_vector<std::uint16_t>();
        const std::vector<std::uint16_t> got_standalone = logits_standalone.to_vector<std::uint16_t>();
        CHECK(got_head == got_standalone);
        CHECK(argmax_head == argmax_standalone);

        // Verify argmax_head matches independent host argmax over got_head
        REQUIRE(argmax_head.size() >= 2u);
        for (std::size_t r = 0u; r < 2u && r < argmax_head.size(); ++r) {
            std::int32_t best_id = 0;
            float best_val = -std::numeric_limits<float>::infinity();
            for (std::size_t v = 0u; v < V; ++v) {
                const float val = amiom::BFloat16{got_head[r * V + v]}.to_float();
                REQUIRE(std::isfinite(val));
                if (val > best_val) {
                    best_val = val;
                    best_id = static_cast<std::int32_t>(v);
                }
            }
            CHECK(argmax_head[r] == best_id);
        }
    }

    TEST_CASE(
        "full_40l_acceptance CompactFp4Fp8 and Bf16Debug, zero alloc growth, DebugTapHook invariance, E_local=0") {
        amiom::Device dev(0);
        amiom::model::BackboneWeights bw = make_synthetic_40l_weights(dev);
        const auto V = static_cast<std::size_t>(bw.args.vocab_size);
        amiom::model::Backbone backbone(bw, 512);

        // Verify both KvMode::CompactFp4Fp8 and KvMode::Bf16Debug on all 40 layers with prefill + decode
        for (const amiom::model::KvMode mode : {amiom::model::KvMode::CompactFp4Fp8, amiom::model::KvMode::Bf16Debug}) {
            amiom::model::KvCache kv(
                bw.args,
                {&dev},
                amiom::model::KvCacheConfig{
                    .world_size = 1,
                    .max_sessions = 1,
                    .context_length = 256,
                    .chunk_tokens = 64,
                    .mode = mode,
                });
            amiom::model::BackboneStepBuffers bufs = amiom::model::BackboneStepBuffers::allocate(
                bw,
                kv,
                amiom::model::BackboneStepConfig{
                    .max_rows = 8,
                    .max_logit_rows = 4,
                    .indexer_tile_rows = 4,
                });
            amiom::model::BaselineColdExpertHook hook(
                nullptr,
                bw.expert_slots,
                bw.args,
                &dev,
                amiom::model::BaselineColdExpertConfig{.staging_slots = 2, .max_rows = 8});

            // Prefill 6 tokens (bucket_rows = 8, 2 pad rows) -> triggers tiled indexer (tiles of 4)
            const std::array<std::int32_t, 6> prompt{1, 2, 3, 4, 5, 6};
            amiom::Tensor logits_a = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
            std::vector<std::int32_t> argmax_a;

            // Warmup step (initializes hipBLASLt/rocBLAS handles & plans once)
            backbone.forward_step(
                bufs,
                kv,
                nullptr,
                hook,
                StepInputs{.step_id = 1, .bucket_rows = 8, .token_ids = prompt, .start_pos = 0},
                amiom::model::HeadOutputs{
                    .logit_start_row = 5u,
                    .logit_row_count = 1u,
                    .argmax_ids_host = &argmax_a,
                    .logits_rank0 = &logits_a,
                    .compute_argmax = true,
                });
            dev.compute_stream().synchronize();

            const std::vector<std::uint16_t> vec_no_debug = logits_a.to_vector<std::uint16_t>();
            REQUIRE(argmax_a.size() == 1u);
            for (std::uint16_t bits : vec_no_debug) {
                CHECK(std::isfinite(amiom::BFloat16{bits}.to_float()));
            }

            // Re-run the exact same step with a read-only DebugTapHook on a fresh KV reset:
            // outputs must be bit-for-bit identical (DebugTapHook must not alter outputs!).
            kv.reset_session(0);
            dev.compute_stream().synchronize();

            int observed_points = 0;
            bool saw_final_norm = false;
            bool saw_logits = false;
            amiom::model::DebugTapHook debug_hook{
                .on_point =
                    [&](int layer, std::string_view point, const amiom::Tensor&) {
                        ++observed_points;
                        if (layer == -1 && point == "final.norm") {
                            saw_final_norm = true;
                        }
                        if (layer == -1 && point == "logits") {
                            saw_logits = true;
                        }
                    },
            };
            amiom::Tensor logits_b = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
            std::vector<std::int32_t> argmax_b;

            backbone.forward_step(
                bufs,
                kv,
                nullptr,
                hook,
                StepInputs{.step_id = 2, .bucket_rows = 8, .token_ids = prompt, .start_pos = 0},
                amiom::model::HeadOutputs{
                    .logit_start_row = 5u,
                    .logit_row_count = 1u,
                    .argmax_ids_host = &argmax_b,
                    .logits_rank0 = &logits_b,
                    .compute_argmax = true,
                },
                TapCaptureConfig{},
                &debug_hook);
            dev.compute_stream().synchronize();

            CHECK(observed_points > 200);
            CHECK(saw_final_norm);
            CHECK(saw_logits);
            CHECK(logits_b.to_vector<std::uint16_t>() == vec_no_debug);
            CHECK(argmax_b == argmax_a);

            // Repeated decode steps (pos = 6, 7): verify ZERO Device::allocated_bytes() growth
            // across run_layer_segment_a, run_layer_segment_b, and run_head_segment!
            REQUIRE(!argmax_a.empty());
            if (argmax_a.empty()) {
                return;
            }
            const std::array<std::int32_t, 1> dec6{argmax_a[0]};
            backbone.run_embed_and_engram_start(
                bufs, nullptr, StepInputs{.step_id = 3, .bucket_rows = 1, .token_ids = dec6, .start_pos = 6});
            dev.compute_stream().synchronize();

            const std::size_t bytes_before = dev.allocated_bytes();
            for (int rep = 0; rep < 2; ++rep) {
                for (int l = 0; l < bw.args.n_layers; ++l) {
                    backbone.run_layer_segment_a(l, bufs, kv, nullptr);
                    CHECK(dev.allocated_bytes() == bytes_before);
                    backbone.run_layer_routing_and_cold(l, bufs, hook);
                    backbone.run_layer_segment_b(l, bufs);
                    CHECK(dev.allocated_bytes() == bytes_before);
                }
                backbone.run_head_segment(
                    bufs,
                    amiom::model::HeadOutputs{
                        .logit_start_row = 0u,
                        .logit_row_count = 1u,
                        .argmax_ids_host = &argmax_b,
                        .logits_rank0 = &logits_b,
                        .compute_argmax = true,
                    });
                CHECK(dev.allocated_bytes() == bytes_before);
            }
            dev.compute_stream().synchronize();
            CHECK(dev.allocated_bytes() == bytes_before);
        }

        // Verify E_local == 0 guard on a layer with empty Hot Expert pool (no cold experts picked via no-op hook)
        bw.expert_slots.pools[0][0].expert_ids.clear();
        amiom::model::KvCache kv_empty(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 128,
                .chunk_tokens = 64,
                .mode = amiom::model::KvMode::CompactFp4Fp8,
            });
        amiom::model::BackboneStepBuffers bufs_empty = amiom::model::BackboneStepBuffers::allocate(
            bw, kv_empty, amiom::model::BackboneStepConfig{.max_rows = 4, .max_logit_rows = 4, .indexer_tile_rows = 2});
        struct NoOpZeroColdHook final : public ColdExpertHook {
            void dispatch(const ColdExpertDispatchArgs& a) override {
                for (auto span : a.local_hot_ids_host_out) {
                    std::fill(span.begin(), span.end(), -1);
                }
            }
        } noop_hook;
        const std::array<std::int32_t, 2> toks2{9, 10};
        backbone.run_embed_and_engram_start(
            bufs_empty, nullptr, StepInputs{.step_id = 1, .bucket_rows = 2, .token_ids = toks2, .start_pos = 0});
        backbone.run_layer_segment_a(0, bufs_empty, kv_empty, nullptr);
        backbone.run_layer_routing_and_cold(0, bufs_empty, noop_hook);
        CHECK_NOTHROW(backbone.run_layer_segment_b(0, bufs_empty));
        dev.compute_stream().synchronize();
    }

    // Disk writes (~61 MiB): ROCm libamd_comgr fatbin/JIT temp files in $TMPDIR on first hipBLASLt/rocBLAS init.
    TEST_CASE("multi_session_chunk_swa_ring prefill (>32 rows) and decode match single-session bit-for-bit") {
        amiom::Device dev(0);
        const amiom::model::BackboneWeights bw = make_synthetic_40l_weights(dev);
        const auto V = static_cast<std::size_t>(bw.args.vocab_size);
        amiom::model::Backbone backbone(bw, 512);

        std::vector<std::int32_t> seq_a_chunk(36);
        for (std::size_t i = 0u; i < seq_a_chunk.size(); ++i) {
            seq_a_chunk[i] = static_cast<std::int32_t>((i * 7u + 3u) % V);
        }
        const std::array<std::int32_t, 1> seq_a_dec{41};

        const std::array<std::int32_t, 4> seq_b_small{19, 23, 29, 31};
        std::vector<std::int32_t> seq_b_chunk(36);
        for (std::size_t i = 0u; i < seq_b_chunk.size(); ++i) {
            seq_b_chunk[i] = static_cast<std::int32_t>((i * 11u + 53u) % V);
        }
        const std::array<std::int32_t, 1> seq_b_dec{77};

        // 1. Single-session reference (max_sessions = 1)
        amiom::model::KvCache kv_single(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 256,
                .chunk_tokens = 64,
                .mode = amiom::model::KvMode::CompactFp4Fp8,
            });
        amiom::model::BackboneStepBuffers bufs_single = amiom::model::BackboneStepBuffers::allocate(
            bw,
            kv_single,
            amiom::model::BackboneStepConfig{.max_rows = 40, .max_logit_rows = 4, .indexer_tile_rows = 16});
        amiom::model::BaselineColdExpertHook hook(
            nullptr,
            bw.expert_slots,
            bw.args,
            &dev,
            amiom::model::BaselineColdExpertConfig{.staging_slots = 2, .max_rows = 40});

        amiom::Tensor ref_a_logits = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
        amiom::Tensor ref_b_chunk_logits = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
        amiom::Tensor ref_b_dec_logits = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);

        backbone.forward_step(
            bufs_single,
            kv_single,
            nullptr,
            hook,
            StepInputs{.step_id = 1, .bucket_rows = 36, .token_ids = seq_a_chunk, .start_pos = 0},
            amiom::model::HeadOutputs{});
        backbone.forward_step(
            bufs_single,
            kv_single,
            nullptr,
            hook,
            StepInputs{.step_id = 2, .bucket_rows = 1, .token_ids = seq_a_dec, .start_pos = 36},
            amiom::model::HeadOutputs{
                .logit_start_row = 0u,
                .logit_row_count = 1u,
                .logits_rank0 = &ref_a_logits,
                .compute_argmax = false,
            });
        dev.compute_stream().synchronize();
        const std::vector<std::uint16_t> ref_a_vec = ref_a_logits.to_vector<std::uint16_t>();

        kv_single.reset_session(0);
        dev.compute_stream().synchronize();
        backbone.forward_step(
            bufs_single,
            kv_single,
            nullptr,
            hook,
            StepInputs{.step_id = 3, .bucket_rows = 4, .token_ids = seq_b_small, .start_pos = 0},
            amiom::model::HeadOutputs{});
        backbone.forward_step(
            bufs_single,
            kv_single,
            nullptr,
            hook,
            StepInputs{.step_id = 4, .bucket_rows = 36, .token_ids = seq_b_chunk, .start_pos = 4},
            amiom::model::HeadOutputs{
                .logit_start_row = 35u,
                .logit_row_count = 1u,
                .logits_rank0 = &ref_b_chunk_logits,
                .compute_argmax = false,
            });
        backbone.forward_step(
            bufs_single,
            kv_single,
            nullptr,
            hook,
            StepInputs{.step_id = 5, .bucket_rows = 1, .token_ids = seq_b_dec, .start_pos = 40},
            amiom::model::HeadOutputs{
                .logit_start_row = 0u,
                .logit_row_count = 1u,
                .logits_rank0 = &ref_b_dec_logits,
                .compute_argmax = false,
            });
        dev.compute_stream().synchronize();
        const std::vector<std::uint16_t> ref_b_chunk_vec = ref_b_chunk_logits.to_vector<std::uint16_t>();
        const std::vector<std::uint16_t> ref_b_dec_vec = ref_b_dec_logits.to_vector<std::uint16_t>();

        // 2. Multi-session interleaved (max_sessions = 2)
        amiom::model::KvCache kv_multi(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 2,
                .context_length = 256,
                .chunk_tokens = 64,
                .mode = amiom::model::KvMode::CompactFp4Fp8,
            });
        amiom::model::BackboneStepBuffers bufs_multi = amiom::model::BackboneStepBuffers::allocate(
            bw,
            kv_multi,
            amiom::model::BackboneStepConfig{.max_rows = 40, .max_logit_rows = 4, .indexer_tile_rows = 16});

        const std::vector<std::int32_t> s0_36(36, 0);
        const std::array<std::int32_t, 1> s0_1{0};
        const std::array<std::int32_t, 4> s1_4{1, 1, 1, 1};
        const std::vector<std::int32_t> s1_36(36, 1);
        const std::array<std::int32_t, 1> s1_1{1};

        amiom::Tensor multi_a_logits = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
        amiom::Tensor multi_b_chunk_logits = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
        amiom::Tensor multi_b_dec_logits = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);

        // Session 0 prefill chunk (> 32 rows -> chunk ring + copy-out to session 0 ring)
        backbone.forward_step(
            bufs_multi,
            kv_multi,
            nullptr,
            hook,
            StepInputs{
                .step_id = 10, .bucket_rows = 36, .token_ids = seq_a_chunk, .session_ids = s0_36, .start_pos = 0},
            amiom::model::HeadOutputs{});

        // Session 1 small step (writes directly to session 1 ring), then chunk step (> 32 rows -> copy-in from
        // session 1 ring, overwrites shared chunk ring, copy-out to session 1 ring)
        backbone.forward_step(
            bufs_multi,
            kv_multi,
            nullptr,
            hook,
            StepInputs{.step_id = 11, .bucket_rows = 4, .token_ids = seq_b_small, .session_ids = s1_4, .start_pos = 0},
            amiom::model::HeadOutputs{});
        backbone.forward_step(
            bufs_multi,
            kv_multi,
            nullptr,
            hook,
            StepInputs{
                .step_id = 12, .bucket_rows = 36, .token_ids = seq_b_chunk, .session_ids = s1_36, .start_pos = 4},
            amiom::model::HeadOutputs{
                .logit_start_row = 35u,
                .logit_row_count = 1u,
                .logits_rank0 = &multi_b_chunk_logits,
                .compute_argmax = false,
            });

        // Decode session 0 (reads session 0 ring) and session 1 (reads session 1 ring)
        backbone.forward_step(
            bufs_multi,
            kv_multi,
            nullptr,
            hook,
            StepInputs{.step_id = 13, .bucket_rows = 1, .token_ids = seq_a_dec, .session_ids = s0_1, .start_pos = 36},
            amiom::model::HeadOutputs{
                .logit_start_row = 0u,
                .logit_row_count = 1u,
                .logits_rank0 = &multi_a_logits,
                .compute_argmax = false,
            });
        backbone.forward_step(
            bufs_multi,
            kv_multi,
            nullptr,
            hook,
            StepInputs{.step_id = 14, .bucket_rows = 1, .token_ids = seq_b_dec, .session_ids = s1_1, .start_pos = 40},
            amiom::model::HeadOutputs{
                .logit_start_row = 0u,
                .logit_row_count = 1u,
                .logits_rank0 = &multi_b_dec_logits,
                .compute_argmax = false,
            });
        dev.compute_stream().synchronize();

        CHECK(multi_b_chunk_logits.to_vector<std::uint16_t>() == ref_b_chunk_vec);
        CHECK(multi_a_logits.to_vector<std::uint16_t>() == ref_a_vec);
        CHECK(multi_b_dec_logits.to_vector<std::uint16_t>() == ref_b_dec_vec);
    }

    TEST_CASE("back_to_back_unsynchronized_forward_step large_to_small preserves row35 and row0 logits bit-for-bit") {
        amiom::Device dev(0);
        const amiom::model::BackboneWeights bw = make_synthetic_40l_weights(dev);
        const auto V = static_cast<std::size_t>(bw.args.vocab_size);
        amiom::model::Backbone backbone(bw, 512);

        std::vector<std::int32_t> chunk_toks(36);
        for (std::size_t i = 0u; i < chunk_toks.size(); ++i) {
            chunk_toks[i] = static_cast<std::int32_t>((i * 11u + 53u) % V);
        }
        const std::array<std::int32_t, 1> dec_tok{77};

        amiom::model::KvCache kv(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 256,
                .chunk_tokens = 64,
                .mode = amiom::model::KvMode::CompactFp4Fp8,
            });
        amiom::model::BackboneStepBuffers bufs = amiom::model::BackboneStepBuffers::allocate(
            bw, kv, amiom::model::BackboneStepConfig{.max_rows = 40, .max_logit_rows = 4, .indexer_tile_rows = 16});
        amiom::model::BaselineColdExpertHook hook(
            nullptr,
            bw.expert_slots,
            bw.args,
            &dev,
            amiom::model::BaselineColdExpertConfig{.staging_slots = 2, .max_rows = 40});

        amiom::Tensor chunk_logits = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
        amiom::Tensor dec_logits = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);

        // Synchronized reference logits for row 35, row 0, and following 1-row decode step.
        backbone.forward_step(
            bufs,
            kv,
            nullptr,
            hook,
            StepInputs{.step_id = 1, .bucket_rows = 36, .token_ids = chunk_toks, .start_pos = 0},
            amiom::model::HeadOutputs{
                .logit_start_row = 35u,
                .logit_row_count = 1u,
                .logits_rank0 = &chunk_logits,
                .compute_argmax = false,
            });
        dev.compute_stream().synchronize();
        const std::vector<std::uint16_t> ref_row35_vec = chunk_logits.to_vector<std::uint16_t>();

        backbone.forward_step(
            bufs,
            kv,
            nullptr,
            hook,
            StepInputs{.step_id = 2, .bucket_rows = 1, .token_ids = dec_tok, .start_pos = 36},
            amiom::model::HeadOutputs{
                .logit_start_row = 0u,
                .logit_row_count = 1u,
                .logits_rank0 = &dec_logits,
                .compute_argmax = false,
            });
        dev.compute_stream().synchronize();
        const std::vector<std::uint16_t> ref_dec_vec = dec_logits.to_vector<std::uint16_t>();

        kv.reset_session(0);
        dev.compute_stream().synchronize();
        backbone.forward_step(
            bufs,
            kv,
            nullptr,
            hook,
            StepInputs{.step_id = 3, .bucket_rows = 36, .token_ids = chunk_toks, .start_pos = 0},
            amiom::model::HeadOutputs{
                .logit_start_row = 0u,
                .logit_row_count = 1u,
                .logits_rank0 = &chunk_logits,
                .compute_argmax = false,
            });
        dev.compute_stream().synchronize();
        const std::vector<std::uint16_t> ref_row0_vec = chunk_logits.to_vector<std::uint16_t>();

        // Repeated back-to-back unsynchronized 36-row -> 1-row step pairs on shared BackboneStepBuffers.
        // Without a compute_stream -> transfer_stream fence in run_embed_and_engram_start, the 1-row step's
        // metadata H2D overwrites active_tokens_dev (36 -> 1) and prev_ffn_pre[0] before layer-39 MoE / head finish.
        std::uint64_t step_id = 10u;
        for (int iter = 0; iter < 24; ++iter) {
            const bool check_row35 = (iter % 2 == 0);
            const std::uint32_t target_row = check_row35 ? 35u : 0u;

            kv.reset_session(0);
            dev.compute_stream().synchronize();

            backbone.forward_step(
                bufs,
                kv,
                nullptr,
                hook,
                StepInputs{.step_id = step_id++, .bucket_rows = 36, .token_ids = chunk_toks, .start_pos = 0},
                amiom::model::HeadOutputs{
                    .logit_start_row = target_row,
                    .logit_row_count = 1u,
                    .logits_rank0 = &chunk_logits,
                    .compute_argmax = false,
                });
            backbone.forward_step(
                bufs,
                kv,
                nullptr,
                hook,
                StepInputs{.step_id = step_id++, .bucket_rows = 1, .token_ids = dec_tok, .start_pos = 36},
                amiom::model::HeadOutputs{
                    .logit_start_row = 0u,
                    .logit_row_count = 1u,
                    .logits_rank0 = &dec_logits,
                    .compute_argmax = false,
                });
            dev.compute_stream().synchronize();

            const auto& expected_chunk = check_row35 ? ref_row35_vec : ref_row0_vec;
            REQUIRE_MESSAGE(
                chunk_logits.to_vector<std::uint16_t>() == expected_chunk, "iter=", iter, " target_row=", target_row);
            REQUIRE_MESSAGE(dec_logits.to_vector<std::uint16_t>() == ref_dec_vec, "iter=", iter);
        }
    }

    TEST_CASE(
        "debug_tap_points fires post-AR ffn.out, out, attn.pre_mix, attn.topk in RefDump order and supports mut") {
        amiom::Device dev(0);
        const amiom::model::BackboneWeights bw = make_synthetic_40l_weights(dev);
        const auto D = static_cast<std::size_t>(bw.args.dim);
        const auto W = static_cast<std::size_t>(bw.args.window_size);
        const auto V = static_cast<std::size_t>(bw.args.vocab_size);
        amiom::model::KvCache kv(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 256,
                .chunk_tokens = 64,
                .mode = amiom::model::KvMode::CompactFp4Fp8,
            });
        amiom::model::Backbone backbone(bw, 512);
        amiom::model::BackboneStepBuffers bufs = amiom::model::BackboneStepBuffers::allocate(
            bw, kv, amiom::model::BackboneStepConfig{.max_rows = 4, .max_logit_rows = 4, .indexer_tile_rows = 4});
        amiom::model::BaselineColdExpertHook hook(
            nullptr,
            bw.expert_slots,
            bw.args,
            &dev,
            amiom::model::BaselineColdExpertConfig{.staging_slots = 2, .max_rows = 4});

        const std::array<std::int32_t, 2> toks{7, 13};
        amiom::Tensor logits_base = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
        std::vector<std::pair<int, std::string>> events;
        std::array<int, 40> ffn_out_seen{};
        std::array<int, 40> out_seen{};
        std::array<int, 40> pre_mix_seen{};
        std::array<int, 40> topk_seen{};
        bool saw_ffn_out_in_seg_b = false;

        amiom::model::DebugTapHook seg_b_only_hook{
            .on_point =
                [&](int, std::string_view point, const amiom::Tensor&) {
                    if (point == "ffn.out") {
                        saw_ffn_out_in_seg_b = true;
                    }
                },
        };
        amiom::model::DebugTapHook full_hook{
            .on_point =
                [&](int layer, std::string_view point, const amiom::Tensor& t) {
                    events.emplace_back(layer, std::string(point));
                    if (layer >= 0 && layer < 40) {
                        if (point == "ffn.out") {
                            ++ffn_out_seen[static_cast<std::size_t>(layer)];
                            CHECK(t.shape() == amiom::Shape{2u, D});
                            CHECK(t.dtype() == amiom::DataType::BF16);
                        } else if (point == "out") {
                            ++out_seen[static_cast<std::size_t>(layer)];
                            CHECK(t.shape() == amiom::Shape{2u, 4u, D});
                            CHECK(t.dtype() == amiom::DataType::F32);
                        } else if (point == "attn.pre_mix") {
                            ++pre_mix_seen[static_cast<std::size_t>(layer)];
                            CHECK(t.shape() == amiom::Shape{2u, 4u});
                            CHECK(t.dtype() == amiom::DataType::F32);
                        } else if (point == "attn.topk") {
                            ++topk_seen[static_cast<std::size_t>(layer)];
                            const std::size_t expected_cols = (layer < 2) ? W : (W + 512u);
                            CHECK(t.shape() == amiom::Shape{2u, expected_cols});
                            CHECK(t.dtype() == amiom::DataType::I32);
                        }
                    }
                },
        };

        backbone.run_embed_and_engram_start(
            bufs, nullptr, StepInputs{.step_id = 1, .bucket_rows = 2, .token_ids = toks, .start_pos = 0});
        for (int l = 0; l < bw.args.n_layers; ++l) {
            backbone.run_layer_segment_a(l, bufs, kv, nullptr, {}, false, &full_hook);
            backbone.run_layer_routing_and_cold(l, bufs, hook, &full_hook);
            backbone.run_layer_segment_b(l, bufs, &seg_b_only_hook);
        }
        backbone.run_head_segment(
            bufs,
            amiom::model::HeadOutputs{
                .logit_start_row = 1u,
                .logit_row_count = 1u,
                .logits_rank0 = &logits_base,
                .compute_argmax = false,
            },
            &full_hook);
        dev.compute_stream().synchronize();

        CHECK(!saw_ffn_out_in_seg_b);
        for (int l = 0; l < 40; ++l) {
            CHECK(ffn_out_seen[static_cast<std::size_t>(l)] == 1);
            CHECK(out_seen[static_cast<std::size_t>(l)] == 1);
            CHECK(pre_mix_seen[static_cast<std::size_t>(l)] == 1);
            CHECK(topk_seen[static_cast<std::size_t>(l)] == 1);
        }

        // Verify order at layer 0 -> layer 1 boundary and layer 39 -> head boundary
        auto find_event = [&](int layer, std::string_view pt) -> std::size_t {
            for (std::size_t i = 0u; i < events.size(); ++i) {
                if (events[i].first == layer && events[i].second == pt) {
                    return i;
                }
            }
            return events.size();
        };
        const std::size_t l0_ffn_out = find_event(0, "ffn.out");
        const std::size_t l0_out = find_event(0, "out");
        const std::size_t l1_in = find_event(1, "in");
        const std::size_t l1_pre_mix = find_event(1, "attn.pre_mix");
        const std::size_t l1_attn_x = find_event(1, "attn.x");
        CHECK(l0_ffn_out < l0_out);
        CHECK(l0_out < l1_in);
        CHECK(l1_in < l1_pre_mix);
        CHECK(l1_pre_mix < l1_attn_x);

        const std::size_t l39_ffn_out = find_event(39, "ffn.out");
        const std::size_t l39_out = find_event(39, "out");
        const std::size_t final_x = find_event(-1, "final.x");
        CHECK(l39_ffn_out < l39_out);
        CHECK(l39_out < final_x);

        // Verify on_point_mut on L0 attn.topk does NOT corrupt window_idxs for L1, and zeroing L39 ffn.out
        // changes final logits.
        kv.reset_session(0);
        dev.compute_stream().synchronize();
        std::vector<std::int32_t> l1_topk_after_l0_mut;
        amiom::Tensor logits_mut = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
        amiom::model::DebugTapHook mut_hook{
            .on_point =
                [&](int layer, std::string_view point, const amiom::Tensor& t) {
                    if (layer == 1 && point == "attn.topk") {
                        l1_topk_after_l0_mut = t.to_vector<std::int32_t>();
                    }
                },
            .on_point_mut =
                [&](int layer, std::string_view point, amiom::Tensor& t) {
                    if (layer == 0 && point == "attn.topk") {
                        const std::vector<std::int32_t> masked(t.numel(), -1);
                        amiom::copy_to_device(
                            t.device().compute_stream(), std::as_bytes(std::span<const std::int32_t>{masked}), t);
                        t.device().compute_stream().synchronize();
                    } else if (layer == 39 && point == "ffn.out") {
                        const std::vector<std::uint16_t> zeros_u16(t.numel(), 0u);
                        amiom::copy_to_device(
                            t.device().compute_stream(), std::as_bytes(std::span<const std::uint16_t>{zeros_u16}), t);
                        t.device().compute_stream().synchronize();
                    }
                },
        };
        backbone.forward_step(
            bufs,
            kv,
            nullptr,
            hook,
            StepInputs{.step_id = 2, .bucket_rows = 2, .token_ids = toks, .start_pos = 0},
            amiom::model::HeadOutputs{
                .logit_start_row = 1u,
                .logit_row_count = 1u,
                .logits_rank0 = &logits_mut,
                .compute_argmax = false,
            },
            TapCaptureConfig{},
            &mut_hook);
        dev.compute_stream().synchronize();
        REQUIRE(l1_topk_after_l0_mut.size() == 2u * W);
        CHECK(l1_topk_after_l0_mut[0] == 0);
        CHECK(l1_topk_after_l0_mut[W] == 0);
        CHECK(l1_topk_after_l0_mut[W + 1u] == 1);
        CHECK(logits_mut.to_vector<std::uint16_t>() != logits_base.to_vector<std::uint16_t>());
    }

    TEST_CASE("validation_guards nullable EngramStreamer, weights bounds, empty lm_head tensor, FP8 logit sizing") {
        amiom::Device dev(0);
        amiom::model::BackboneWeights bw = make_synthetic_40l_weights(dev);
        const auto D = static_cast<std::size_t>(bw.args.dim);
        const auto V = static_cast<std::size_t>(bw.args.vocab_size);
        amiom::model::KvCache kv(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 128,
                .chunk_tokens = 64,
                .mode = amiom::model::KvMode::CompactFp4Fp8,
            });

        // R1-8: short layers or compress_ratios rejected in both BackboneStepBuffers::allocate and Backbone::Backbone
        {
            amiom::model::BackboneWeights bad_layers = bw;
            bad_layers.ranks[0].layers.pop_back();
            CHECK_THROWS_AS((void)amiom::model::BackboneStepBuffers::allocate(bad_layers, kv), std::invalid_argument);
            CHECK_THROWS_AS((void)amiom::model::Backbone(bad_layers, 128), std::invalid_argument);

            amiom::model::BackboneWeights bad_ratios = bw;
            bad_ratios.args.compress_ratios.resize(10);
            CHECK_THROWS_AS((void)amiom::model::BackboneStepBuffers::allocate(bad_ratios, kv), std::invalid_argument);
            CHECK_THROWS_AS((void)amiom::model::Backbone(bad_ratios, 128), std::invalid_argument);
        }

        // R1-7: passing engram == nullptr when engram_layer_ids is non-empty throws std::invalid_argument
        {
            amiom::model::BackboneWeights bw_eng = bw;
            bw_eng.args.engram_layer_ids = {1};
            bw_eng.ranks[0].layers[1].has_engram = true;
            amiom::model::KvCache kv_eng(
                bw_eng.args,
                {&dev},
                amiom::model::KvCacheConfig{
                    .world_size = 1,
                    .max_sessions = 1,
                    .context_length = 128,
                    .chunk_tokens = 64,
                    .mode = amiom::model::KvMode::CompactFp4Fp8,
                });
            amiom::model::Backbone bb_eng(bw_eng, 128);
            amiom::model::BackboneStepBuffers bufs_eng = amiom::model::BackboneStepBuffers::allocate(
                bw_eng,
                kv_eng,
                amiom::model::BackboneStepConfig{.max_rows = 4, .max_logit_rows = 4, .indexer_tile_rows = 4});
            const std::array<std::int32_t, 1> tok{3};
            CHECK_THROWS_AS(
                bb_eng.run_embed_and_engram_start(
                    bufs_eng, nullptr, StepInputs{.step_id = 1, .bucket_rows = 1, .token_ids = tok, .start_pos = 0}),
                std::invalid_argument);

            // Also verify exec_layer_segment_a directly throws when engram == nullptr on an active Engram layer
            // (simulate step started via non-engram Backbone sharing same bufs).
            amiom::model::Backbone bb_noeng(bw, 128);
            bb_noeng.run_embed_and_engram_start(
                bufs_eng, nullptr, StepInputs{.step_id = 1, .bucket_rows = 1, .token_ids = tok, .start_pos = 0});
            CHECK_THROWS_AS(bb_eng.run_layer_segment_a(1, bufs_eng, kv_eng, nullptr), std::invalid_argument);
        }

        // R1-8: empty tensor in lm_head_forward throws std::invalid_argument (never dereferences empty shape()[0])
        //       and FP8 output_weight succeeds when max_logit_rows > max_rows.
        {
            amiom::model::BackboneWeights bw_fp8 = bw;
            bw_fp8.ranks[0].output_weight.kind = amiom::model::DenseMatrixWeight::Kind::Fp8;
            bw_fp8.ranks[0].output_weight.raw = amiom::Tensor{};
            bw_fp8.ranks[0].output_weight.fp8.codes = amiom::zeros(amiom::Shape{V, D}, amiom::DataType::F8_E4M3, dev);
            bw_fp8.ranks[0].output_weight.fp8.scales =
                amiom::zeros(amiom::Shape{V / 32u, D / 32u}, amiom::DataType::U8, dev);

            amiom::model::Backbone bb_fp8(bw_fp8, 128);
            amiom::model::BackboneStepBuffers bufs_fp8 = amiom::model::BackboneStepBuffers::allocate(
                bw_fp8,
                kv,
                amiom::model::BackboneStepConfig{.max_rows = 2, .max_logit_rows = 6, .indexer_tile_rows = 2});

            const std::array<amiom::Tensor, 1> empty_in{amiom::Tensor{}};
            CHECK_THROWS_AS(
                bb_fp8.lm_head_forward(empty_in, amiom::model::HeadOutputs{}, bufs_fp8), std::invalid_argument);

            const amiom::Tensor hidden_6 = make_det_bf16_tensor(amiom::Shape{6u, D}, 0.05f, 77, dev);
            const std::array<amiom::Tensor, 1> fp8_in{hidden_6};
            amiom::Tensor logits_6 = amiom::zeros(amiom::Shape{6u, V}, amiom::DataType::BF16, dev);
            CHECK_NOTHROW(bb_fp8.lm_head_forward(
                fp8_in,
                amiom::model::HeadOutputs{
                    .logit_start_row = 0u,
                    .logit_row_count = 6u,
                    .logits_rank0 = &logits_6,
                    .compute_argmax = false,
                },
                bufs_fp8));
            dev.compute_stream().synchronize();
        }
    }
}
