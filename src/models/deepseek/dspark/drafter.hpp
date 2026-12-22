// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "amiom/model/dspark_drafter.hpp"
#include "amiom/model/dspark_weights.hpp"
#include "amiom/tensor.hpp"

namespace amiom::model::detail {

struct DsparkBatchPlan {
    int active_sessions = 0;
    int bucket_sessions = 0;
    int active_rows = 0;
    int bucket_rows = 0;
    int pad_row_start = 0;
    int pad_row_count = 0;
    bool poison_active = false;
};

struct DsparkRouterPermutation {
    // new_id -> original expert id; local experts occupy [0, E_local) in pool slot order.
    std::vector<std::int32_t> new_to_original;
    // original expert id -> new_id (row_write row_ids: src original row -> dst new slot).
    std::vector<std::int32_t> original_to_new;
};

struct DsparkTop2Result {
    std::int32_t top1_id = 0;
    float top1_value = 0.0f;
    std::int32_t top2_id = 0;
    float top2_value = 0.0f;
    float margin = 0.0f;
};

struct DsparkArgmaxResult {
    std::int32_t id = 0;
    float value = 0.0f;
};

void validate_dspark_draft_config(const DsparkDraftConfig& cfg);

void validate_dspark_draft_batch(
    const DsparkDraftConfig& cfg,
    const DsparkConfig& dspark_cfg,
    int embed_vocab_size,
    std::span<const DsparkDraftRequest> requests,
    std::span<const DsparkDraftResult> results_out);

[[nodiscard]] int select_dspark_bucket(const DsparkDraftConfig& cfg, int session_count);

[[nodiscard]] DsparkBatchPlan plan_dspark_batch(
    const DsparkDraftConfig& cfg, int session_count, int block_size, bool poison_enabled);

// [bucket_sessions, 5] row-major token ids: [anchor, noise x 4] for live sessions, noise_token_id for pad rows.
[[nodiscard]] std::vector<std::int32_t> build_dspark_token_rows(
    const DsparkConfig& dspark_cfg, std::span<const DsparkDraftRequest> requests, const DsparkBatchPlan& plan);

// Row-major positions: identity row index 0..R-1 for live rows, -1 for poisoned pad rows.
[[nodiscard]] std::vector<std::int32_t> build_dspark_position_rows(const DsparkBatchPlan& plan);

// Row-major [bucket_rows, rope_head_dim] F32 cos/sin table for each row's absolute position
// [anchor_pos + j], indexed by identity row positions; zero for pad rows.
[[nodiscard]] std::vector<float> build_dspark_rope_rows(
    std::span<const DsparkDraftRequest> requests, const DsparkBatchPlan& plan, int rope_head_dim);

// Row-major [bucket_rows, window_size + block_size] I32 topk_idxs: each live session repeats its
// build_dspark_draft_topk_idxs row for all 5 draft rows; pad rows are all -1.
[[nodiscard]] std::vector<std::int32_t> build_dspark_topk_rows(
    std::span<const DsparkSessionCursor> cursors,
    int active_sessions,
    int bucket_sessions,
    int window_size,
    int block_size);

[[nodiscard]] DsparkRouterPermutation build_dspark_router_permutation(
    int expert_count, std::span<const std::int32_t> local_expert_ids);

[[nodiscard]] DsparkTop2Result merge_sharded_top2_host(
    std::span<const std::int32_t> rank_vocab_offsets,
    std::span<const std::array<std::int32_t, 2>> local_top2_ids,
    std::span<const std::array<float, 2>> local_top2_values);

[[nodiscard]] DsparkArgmaxResult merge_sharded_argmax_f32_host(
    std::span<const std::int32_t> rank_vocab_offsets,
    std::span<const std::int32_t> local_ids,
    std::span<const float> local_values);

}  // namespace amiom::model::detail
