// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/dspark/drafter.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/error.hpp"
#include "amiom/event.hpp"
#include "amiom/graph.hpp"
#include "amiom/model/graph_runner.hpp"
#include "amiom/ops/add.hpp"
#include "amiom/ops/argmax.hpp"
#include "amiom/ops/linear.hpp"
#include "amiom/ops/mhc.hpp"
#include "amiom/ops/moe_ggml_quants.hpp"
#include "amiom/ops/moe_mxfp4.hpp"
#include "amiom/ops/p2p_ar.hpp"
#include "amiom/ops/rmsnorm.hpp"
#include "amiom/ops/rope.hpp"
#include "amiom/ops/rounding.hpp"
#include "amiom/ops/router_act.hpp"
#include "amiom/ops/row_write.hpp"
#include "amiom/ops/silu_glu.hpp"
#include "amiom/ops/sparse_attn.hpp"
#include "amiom/ops/stream_mean.hpp"
#include "amiom/ops/topk.hpp"
#include "models/deepseek/backbone.hpp"
#include "models/deepseek/dspark/weights.hpp"
#include "models/deepseek/graph_capture_guard.hpp"
#include "models/deepseek/graph_runner.hpp"
#include "models/deepseek/layer_exec.hpp"
#include "models/deepseek/pinned_buffer.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::model::detail {

namespace {

constexpr const char* kPrefix = "DsparkDrafter: ";

void validate_ascending_buckets(const std::vector<std::int32_t>& buckets) {
    if (buckets.empty()) {
        throw std::invalid_argument(std::string(kPrefix) + "batch_buckets must be non-empty");
    }
    for (std::size_t i = 0; i < buckets.size(); ++i) {
        const std::int32_t b = buckets[i];
        if (b <= 0) {
            throw std::invalid_argument(
                std::string(kPrefix) + "batch_buckets[" + std::to_string(i) + "] must be positive, got " +
                std::to_string(b));
        }
        if (i > 0 && b <= buckets[i - 1]) {
            throw std::invalid_argument(
                std::string(kPrefix) + "batch_buckets must be strictly ascending (" + std::to_string(buckets[i - 1]) +
                " followed by " + std::to_string(b) + ")");
        }
    }
}

[[nodiscard]] std::int64_t checked_row_count(int sessions, int block_size) {
    if (sessions < 0) {
        throw std::invalid_argument(std::string(kPrefix) + "session count must be >= 0");
    }
    if (block_size <= 0) {
        throw std::invalid_argument(std::string(kPrefix) + "block_size must be positive");
    }
    const auto rows = static_cast<std::int64_t>(sessions) * static_cast<std::int64_t>(block_size);
    if (rows > static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(std::string(kPrefix) + "row count overflow");
    }
    return rows;
}

void fill_dspark_token_rows(
    const DsparkConfig& dspark_cfg,
    std::span<const DsparkDraftRequest> requests,
    const DsparkBatchPlan& plan,
    std::span<std::int32_t> out) {
    if (plan.bucket_sessions < std::max(plan.active_sessions, 0) ||
        plan.bucket_rows != plan.bucket_sessions * dspark_cfg.block_size) {
        throw std::invalid_argument(std::string(kPrefix) + "invalid DsparkBatchPlan");
    }
    if (static_cast<int>(requests.size()) != plan.active_sessions) {
        throw std::invalid_argument(std::string(kPrefix) + "requests size does not match plan active_sessions");
    }
    if (out.size() != static_cast<std::size_t>(std::max(plan.bucket_rows, 0))) {
        throw std::invalid_argument(std::string(kPrefix) + "token row output size mismatch");
    }
    const int block = dspark_cfg.block_size;
    std::fill(out.begin(), out.end(), dspark_cfg.noise_token_id);
    for (int s = 0; s < plan.active_sessions; ++s) {
        const std::size_t base = static_cast<std::size_t>(s) * static_cast<std::size_t>(block);
        out[base] = requests[static_cast<std::size_t>(s)].anchor_token;
    }
}

void fill_dspark_position_rows(const DsparkBatchPlan& plan, std::span<std::int32_t> out) {
    if (plan.active_rows < 0 || plan.bucket_rows < plan.active_rows || plan.pad_row_start != plan.active_rows ||
        plan.pad_row_count != plan.bucket_rows - plan.active_rows) {
        throw std::invalid_argument(std::string(kPrefix) + "invalid DsparkBatchPlan");
    }
    if (out.size() != static_cast<std::size_t>(plan.bucket_rows)) {
        throw std::invalid_argument(std::string(kPrefix) + "position row output size mismatch");
    }
    std::fill(out.begin(), out.end(), -1);
    for (int r = 0; r < plan.active_rows; ++r) {
        out[static_cast<std::size_t>(r)] = r;
    }
}

void fill_dspark_rope_rows(
    std::span<const DsparkDraftRequest> requests,
    const DsparkBatchPlan& plan,
    int rope_head_dim,
    std::span<float> out) {
    if (rope_head_dim <= 0 || (rope_head_dim % 2) != 0) {
        throw std::invalid_argument(std::string(kPrefix) + "rope_head_dim must be even and positive");
    }
    if (requests.size() != static_cast<std::size_t>(plan.active_sessions)) {
        throw std::invalid_argument(std::string(kPrefix) + "requests size does not match plan active_sessions");
    }
    const int block = DsparkDraftResult::kBlockSize;
    if (plan.bucket_rows != plan.bucket_sessions * block || plan.active_rows != plan.active_sessions * block) {
        throw std::invalid_argument(std::string(kPrefix) + "plan rows are not block_size * sessions");
    }
    const auto rope_dim = static_cast<std::size_t>(rope_head_dim);
    if (out.size() != static_cast<std::size_t>(plan.bucket_rows) * rope_dim) {
        throw std::invalid_argument(std::string(kPrefix) + "rope row output size mismatch");
    }
    const ops::RopeTableConfig table_cfg = ops::RopeTableConfig::window();
    if (static_cast<int>(table_cfg.rope_dim) != rope_head_dim) {
        throw std::logic_error(std::string(kPrefix) + "RoPE table size mismatch");
    }
    std::fill(out.begin(), out.end(), 0.0f);
    for (int s = 0; s < plan.active_sessions; ++s) {
        const DsparkDraftRequest& req = requests[static_cast<std::size_t>(s)];
        if (req.anchor_pos < 0) {
            throw std::invalid_argument(std::string(kPrefix) + "anchor_pos must be >= 0");
        }
        const auto start = static_cast<std::size_t>(req.anchor_pos);
        const std::size_t dst_off = static_cast<std::size_t>(s) * static_cast<std::size_t>(block) * rope_dim;
        ops::fill_rope_cos_sin_host(
            start,
            start + static_cast<std::size_t>(block),
            table_cfg,
            out.subspan(dst_off, static_cast<std::size_t>(block) * rope_dim));
    }
}

void fill_dspark_topk_rows(
    std::span<const DsparkSessionCursor> cursors,
    int active_sessions,
    int bucket_sessions,
    int window_size,
    int block_size,
    std::span<std::int32_t> out) {
    if (active_sessions < 0 || bucket_sessions < active_sessions) {
        throw std::invalid_argument(std::string(kPrefix) + "invalid active/bucket sessions");
    }
    if (window_size <= 0 || block_size <= 0) {
        throw std::invalid_argument(std::string(kPrefix) + "window_size and block_size must be positive");
    }
    if (static_cast<int>(cursors.size()) != active_sessions) {
        throw std::invalid_argument(std::string(kPrefix) + "cursors size does not match active_sessions");
    }
    const std::size_t width = static_cast<std::size_t>(window_size) + static_cast<std::size_t>(block_size);
    const std::size_t bucket_rows = static_cast<std::size_t>(bucket_sessions) * static_cast<std::size_t>(block_size);
    if (out.size() != bucket_rows * width) {
        throw std::invalid_argument(std::string(kPrefix) + "topk row output size mismatch");
    }
    // Pad rows always carry the -1 sentinel so they attend to zeroed KV regardless of NaN poisoning.
    std::fill(out.begin(), out.end(), -1);
    for (int s = 0; s < active_sessions; ++s) {
        const std::size_t first_row = static_cast<std::size_t>(s) * static_cast<std::size_t>(block_size);
        std::span<std::int32_t> row = out.subspan(first_row * width, width);
        build_dspark_draft_topk_idxs(cursors[static_cast<std::size_t>(s)], window_size, block_size, row);
        for (int j = 1; j < block_size; ++j) {
            const std::size_t dst_row = first_row + static_cast<std::size_t>(j);
            std::copy(row.begin(), row.end(), out.begin() + static_cast<std::ptrdiff_t>(dst_row * width));
        }
    }
}

}  // namespace

void validate_dspark_draft_config(const DsparkDraftConfig& cfg) {
    validate_ascending_buckets(cfg.batch_buckets);
    if (!std::isfinite(cfg.confidence_temperature) || cfg.confidence_temperature <= 0.0f) {
        throw std::invalid_argument(std::string(kPrefix) + "confidence_temperature must be finite and > 0");
    }
}

void validate_dspark_draft_batch(
    const DsparkDraftConfig& cfg,
    const DsparkConfig& dspark_cfg,
    int embed_vocab_size,
    std::span<const DsparkDraftRequest> requests,
    std::span<const DsparkDraftResult> results_out) {
    validate_dspark_draft_config(cfg);
    if (dspark_cfg.block_size != DsparkDraftResult::kBlockSize) {
        throw std::invalid_argument(
            std::string(kPrefix) + "DSpark block_size must be " + std::to_string(DsparkDraftResult::kBlockSize) +
            ", got " + std::to_string(dspark_cfg.block_size));
    }
    if (dspark_cfg.noise_token_id < 0 || (embed_vocab_size > 0 && dspark_cfg.noise_token_id >= embed_vocab_size)) {
        throw std::invalid_argument(
            std::string(kPrefix) + "noise_token_id=" + std::to_string(dspark_cfg.noise_token_id) +
            " is out of embedding vocab range [0, " + std::to_string(embed_vocab_size) + ")");
    }
    if (requests.empty()) {
        throw std::invalid_argument(std::string(kPrefix) + "requests must be non-empty");
    }
    if (requests.size() != results_out.size()) {
        throw std::invalid_argument(
            std::string(kPrefix) + "results_out size (" + std::to_string(results_out.size()) +
            ") must match requests size (" + std::to_string(requests.size()) + ")");
    }
    const auto max_bucket = static_cast<std::size_t>(cfg.batch_buckets.back());
    if (requests.size() > max_bucket) {
        throw std::invalid_argument(
            std::string(kPrefix) + "requests size (" + std::to_string(requests.size()) +
            ") exceeds max batch bucket (" + std::to_string(max_bucket) + ")");
    }
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const DsparkDraftRequest& req = requests[i];
        if (req.session_id < 0) {
            throw std::invalid_argument(
                std::string(kPrefix) + "requests[" + std::to_string(i) + "].session_id must be >= 0");
        }
        if (req.anchor_token < 0 ||
            (embed_vocab_size > 0 && req.anchor_token >= static_cast<std::int32_t>(embed_vocab_size))) {
            throw std::invalid_argument(
                std::string(kPrefix) + "requests[" + std::to_string(i) + "].anchor_token (" +
                std::to_string(req.anchor_token) + ") is out of embedding vocab range [0, " +
                std::to_string(embed_vocab_size) + ")");
        }
        if (req.anchor_pos < 0) {
            throw std::invalid_argument(
                std::string(kPrefix) + "requests[" + std::to_string(i) + "].anchor_pos must be >= 0");
        }
    }
}

int select_dspark_bucket(const DsparkDraftConfig& cfg, int session_count) {
    validate_dspark_draft_config(cfg);
    if (session_count <= 0) {
        throw std::invalid_argument(
            std::string(kPrefix) + "session_count must be positive, got " + std::to_string(session_count));
    }
    const auto it = std::lower_bound(cfg.batch_buckets.begin(), cfg.batch_buckets.end(), session_count);
    if (it == cfg.batch_buckets.end()) {
        throw std::invalid_argument(
            std::string(kPrefix) + "session_count (" + std::to_string(session_count) + ") exceeds max bucket (" +
            std::to_string(cfg.batch_buckets.back()) + ")");
    }
    return *it;
}

DsparkBatchPlan plan_dspark_batch(
    const DsparkDraftConfig& cfg, int session_count, int block_size, bool poison_enabled) {
    const int bucket_sessions = select_dspark_bucket(cfg, session_count);
    const int active_rows = static_cast<int>(checked_row_count(session_count, block_size));
    const int bucket_rows = static_cast<int>(checked_row_count(bucket_sessions, block_size));
    const int pad_rows = bucket_rows - active_rows;
    return DsparkBatchPlan{
        .active_sessions = session_count,
        .bucket_sessions = bucket_sessions,
        .active_rows = active_rows,
        .bucket_rows = bucket_rows,
        .pad_row_start = active_rows,
        .pad_row_count = pad_rows,
        .poison_active = poison_enabled && (pad_rows > 0),
    };
}

std::vector<std::int32_t> build_dspark_token_rows(
    const DsparkConfig& dspark_cfg, std::span<const DsparkDraftRequest> requests, const DsparkBatchPlan& plan) {
    const auto rows = static_cast<std::size_t>(std::max(plan.bucket_rows, 0));
    std::vector<std::int32_t> out(rows);
    fill_dspark_token_rows(dspark_cfg, requests, plan, std::span<std::int32_t>{out.data(), out.size()});
    return out;
}

std::vector<std::int32_t> build_dspark_position_rows(const DsparkBatchPlan& plan) {
    const auto rows = static_cast<std::size_t>(std::max(plan.bucket_rows, 0));
    std::vector<std::int32_t> out(rows);
    fill_dspark_position_rows(plan, std::span<std::int32_t>{out.data(), out.size()});
    return out;
}

std::vector<float> build_dspark_rope_rows(
    std::span<const DsparkDraftRequest> requests, const DsparkBatchPlan& plan, int rope_head_dim) {
    const std::size_t rows = static_cast<std::size_t>(std::max(plan.bucket_rows, 0));
    const std::size_t rope_dim = static_cast<std::size_t>(std::max(rope_head_dim, 0));
    std::vector<float> out(rows * rope_dim);
    fill_dspark_rope_rows(requests, plan, rope_head_dim, std::span<float>{out.data(), out.size()});
    return out;
}

std::vector<std::int32_t> build_dspark_topk_rows(
    std::span<const DsparkSessionCursor> cursors,
    int active_sessions,
    int bucket_sessions,
    int window_size,
    int block_size) {
    const std::size_t rows = bucket_sessions > 0 && block_size > 0
                                 ? static_cast<std::size_t>(bucket_sessions) * static_cast<std::size_t>(block_size)
                                 : 0u;
    const std::size_t width =
        window_size > 0 && block_size > 0 ? static_cast<std::size_t>(window_size + block_size) : 0u;
    std::vector<std::int32_t> out(rows * width);
    fill_dspark_topk_rows(
        cursors,
        active_sessions,
        bucket_sessions,
        window_size,
        block_size,
        std::span<std::int32_t>{out.data(), out.size()});
    return out;
}

DsparkRouterPermutation build_dspark_router_permutation(
    int expert_count, std::span<const std::int32_t> local_expert_ids) {
    if (expert_count <= 0) {
        throw std::invalid_argument(std::string(kPrefix) + "expert_count must be positive");
    }
    if (static_cast<int>(local_expert_ids.size()) > expert_count) {
        throw std::invalid_argument(std::string(kPrefix) + "local_expert_ids larger than expert_count");
    }
    std::vector<bool> used(static_cast<std::size_t>(expert_count), false);
    std::vector<std::int32_t> new_to_original;
    new_to_original.reserve(static_cast<std::size_t>(expert_count));
    for (std::size_t i = 0; i < local_expert_ids.size(); ++i) {
        const std::int32_t e = local_expert_ids[i];
        if (e < 0 || e >= expert_count) {
            throw std::out_of_range(
                std::string(kPrefix) + "local_expert_ids[" + std::to_string(i) + "]=" + std::to_string(e) +
                " out of range [0, " + std::to_string(expert_count) + ")");
        }
        if (used[static_cast<std::size_t>(e)]) {
            throw std::invalid_argument(std::string(kPrefix) + "duplicate local expert id " + std::to_string(e));
        }
        used[static_cast<std::size_t>(e)] = true;
        new_to_original.push_back(e);
    }
    for (int e = 0; e < expert_count; ++e) {
        if (!used[static_cast<std::size_t>(e)]) {
            new_to_original.push_back(e);
        }
    }
    if (new_to_original.size() != static_cast<std::size_t>(expert_count)) {
        throw std::logic_error(std::string(kPrefix) + "router permutation size mismatch");
    }
    std::vector<std::int32_t> original_to_new(static_cast<std::size_t>(expert_count), -1);
    for (std::size_t new_id = 0; new_id < new_to_original.size(); ++new_id) {
        original_to_new[static_cast<std::size_t>(new_to_original[new_id])] = static_cast<std::int32_t>(new_id);
    }
    return DsparkRouterPermutation{
        .new_to_original = std::move(new_to_original),
        .original_to_new = std::move(original_to_new),
    };
}

DsparkTop2Result merge_sharded_top2_host(
    std::span<const std::int32_t> rank_vocab_offsets,
    std::span<const std::array<std::int32_t, 2>> local_top2_ids,
    std::span<const std::array<float, 2>> local_top2_values) {
    if (rank_vocab_offsets.empty() || rank_vocab_offsets.size() != local_top2_ids.size() ||
        rank_vocab_offsets.size() != local_top2_values.size()) {
        throw std::invalid_argument(std::string(kPrefix) + "merge_sharded_top2_host: size mismatch");
    }
    struct Candidate {
        std::int32_t id;
        float value;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(rank_vocab_offsets.size() * 2u);
    for (std::size_t r = 0; r < rank_vocab_offsets.size(); ++r) {
        for (std::size_t j = 0; j < 2u; ++j) {
            const std::int32_t local_id = local_top2_ids[r][j];
            const float value = local_top2_values[r][j];
            if (local_id < 0) {
                continue;
            }
            if (!std::isfinite(value)) {
                continue;
            }
            const std::int64_t global_id = static_cast<std::int64_t>(rank_vocab_offsets[r]) + local_id;
            if (global_id > std::numeric_limits<std::int32_t>::max()) {
                throw std::overflow_error(std::string(kPrefix) + "global token id overflow");
            }
            candidates.push_back(Candidate{static_cast<std::int32_t>(global_id), value});
        }
    }
    if (candidates.size() < 2u) {
        throw std::invalid_argument(std::string(kPrefix) + "merge_sharded_top2_host: fewer than two finite picks");
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        if (a.value != b.value) {
            return a.value > b.value;
        }
        return a.id < b.id;
    });
    // Drop duplicate global ids (possible only if a caller passes overlapping offsets).
    std::vector<Candidate> unique;
    unique.reserve(2u);
    for (const Candidate& c : candidates) {
        const bool dup = std::any_of(unique.begin(), unique.end(), [&](const Candidate& u) { return u.id == c.id; });
        if (!dup) {
            unique.push_back(c);
            if (unique.size() == 2u) {
                break;
            }
        }
    }
    if (unique.size() < 2u) {
        throw std::invalid_argument(std::string(kPrefix) + "merge_sharded_top2_host: fewer than two distinct picks");
    }
    return DsparkTop2Result{
        .top1_id = unique[0].id,
        .top1_value = unique[0].value,
        .top2_id = unique[1].id,
        .top2_value = unique[1].value,
        .margin = unique[0].value - unique[1].value,
    };
}

DsparkArgmaxResult merge_sharded_argmax_f32_host(
    std::span<const std::int32_t> rank_vocab_offsets,
    std::span<const std::int32_t> local_ids,
    std::span<const float> local_values) {
    if (rank_vocab_offsets.empty() || rank_vocab_offsets.size() != local_ids.size() ||
        rank_vocab_offsets.size() != local_values.size()) {
        throw std::invalid_argument(std::string(kPrefix) + "merge_sharded_argmax_f32_host: size mismatch");
    }
    bool have = false;
    DsparkArgmaxResult best{};
    for (std::size_t r = 0; r < rank_vocab_offsets.size(); ++r) {
        const std::int32_t local_id = local_ids[r];
        const float value = local_values[r];
        if (local_id < 0 || !std::isfinite(value)) {
            continue;
        }
        const std::int64_t global_id = static_cast<std::int64_t>(rank_vocab_offsets[r]) + local_id;
        if (global_id > std::numeric_limits<std::int32_t>::max()) {
            throw std::overflow_error(std::string(kPrefix) + "global token id overflow");
        }
        const auto gid = static_cast<std::int32_t>(global_id);
        if (!have || value > best.value || (value == best.value && gid < best.id)) {
            best = DsparkArgmaxResult{.id = gid, .value = value};
            have = true;
        }
    }
    if (!have) {
        throw std::invalid_argument(std::string(kPrefix) + "merge_sharded_argmax_f32_host: no finite pick");
    }
    return best;
}

}  // namespace amiom::model::detail

namespace amiom::model {

namespace {

constexpr const char* kDrafterPrefix = "DsparkDrafter: ";
constexpr float kMoeSwiGluLimit = 10.0f;

[[nodiscard]] std::size_t checked_size(std::size_t a, std::size_t b, const char* what) {
    if (a != 0u && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(kDrafterPrefix) + "size overflow in " + what);
    }
    return a * b;
}

struct DsparkGraphKey {
    int bucket_sessions = 0;
    DsparkKvMode mode = DsparkKvMode::CompactFp8;
    const void* bufs_state = nullptr;

    [[nodiscard]] bool operator==(const DsparkGraphKey&) const noexcept = default;
};

struct DsparkGraphKeyHash {
    [[nodiscard]] std::size_t operator()(const DsparkGraphKey& k) const noexcept {
        std::size_t h = static_cast<std::size_t>(k.bucket_sessions);
        h ^=
            static_cast<std::size_t>(static_cast<std::uint8_t>(k.mode)) + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u);
        h ^= reinterpret_cast<std::uintptr_t>(k.bufs_state) + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u);
        return h;
    }
};

}  // namespace

struct DsparkDrafter::Impl {
    struct RankState {
        Device* device = nullptr;
        int rank = 0;

        // Permuted router tables (EP4 local-slot map).
        std::vector<Tensor> router_gate;
        std::vector<Tensor> router_bias;

        // Metadata inputs.
        Tensor embed_bf16;        // [max_rows, D] BF16
        Tensor positions;         // [max_rows] I32
        Tensor cos_sin;           // [max_rows, rope_dim] F32
        Tensor topk_idxs;         // [max_rows, W + block] I32
        Tensor active_tokens;     // [1] I32
        Tensor collapse_row_ids;  // [max_rows] I32
        Tensor identity_pre;      // [max_rows, 4] F32

        // Ring staging and draft KV.
        Tensor swa_staging_fp8;   // [num_stages, max_bucket, W, 528] U8
        Tensor swa_staging_bf16;  // [num_stages, max_bucket, W, HD] BF16
        Tensor draft_kv_packed;   // [max_rows, 528] U8

        // Forward scratch.
        Tensor streams_a;           // [max_rows, 4, D] F32
        Tensor streams_b;           // [max_rows, 4, D] F32
        Tensor hc_mixes;            // [max_rows, 24] F32
        Tensor attn_pre;            // [max_rows, 4] F32
        Tensor attn_post;           // [max_rows, 4] F32
        Tensor attn_comb;           // [max_rows, 4, 4] F32
        Tensor ffn_pre;             // [max_rows, 4] F32
        Tensor ffn_post;            // [max_rows, 4] F32
        Tensor ffn_comb;            // [max_rows, 4, 4] F32
        Tensor hc_pre_f32;          // [max_rows, D] F32
        Tensor attn_x;              // [max_rows, D] BF16
        Tensor attn_x_rounded;      // [max_rows, D] BF16
        Tensor qr_raw;              // [max_rows, Q] BF16
        Tensor qr;                  // [max_rows, Q] BF16
        Tensor qr_rounded;          // [max_rows, Q] BF16
        Tensor q_flat;              // [max_rows, H_local * HD] BF16
        Tensor wkv_raw;             // [max_rows, HD] BF16
        Tensor win_kv;              // [max_rows, HD] BF16
        Tensor attn_o;              // [max_rows, H_local, HD] BF16
        Tensor attn_oa;             // [max_rows, o_groups_local, o_lora] BF16
        Tensor attn_partial;        // [max_rows, D] BF16
        Tensor ar_buf;              // [max_rows, D] BF16
        Tensor ffn_x;               // [max_rows, D] BF16
        Tensor router_picks;        // [max_rows, top_k] I32
        Tensor router_weights;      // [max_rows, top_k] F32
        Tensor shared_gate;         // [max_rows, inter_local] BF16
        Tensor shared_up;           // [max_rows, inter_local] BF16
        Tensor shared_h;            // [max_rows, inter_local] BF16
        Tensor shared_out;          // [max_rows, D] BF16
        Tensor routed_out;          // [max_rows, D] BF16
        Tensor ffn_partial;         // [max_rows, D] BF16
        Tensor h_pre_norm_session;  // [max_rows, D] F32
        Tensor h_pre_norm_step;     // [max_rows, D] F32
        Tensor normed_hidden;       // [max_rows, D] BF16

        // Workspaces.
        Tensor linear_ws;
        Tensor moe_ws;
        Tensor act_fp8_codes;
        Tensor act_fp8_scales;
        Tensor sparse_ws;
        Tensor topk_ws;

        // Markov / confidence.
        Tensor markov_w2_f32;    // [vocab_local, markov_rank] F32 when Bf16 kind
        Tensor w1_bf16;          // [max_bucket, markov_rank] BF16
        Tensor w1_f32_expand;    // [max_bucket, 4, markov_rank] F32
        Tensor w1_f32;           // [max_bucket, markov_rank] F32
        Tensor base_f32_expand;  // [max_bucket, 4, vocab_local] F32
        Tensor base_f32;         // [max_bucket, vocab_local] F32
        Tensor markov_corr;      // [max_bucket, vocab_local] F32
        Tensor markov_logits;    // [max_bucket, vocab_local] F32
        Tensor top2_ids;         // [max_bucket, 2] I32
        Tensor top2_vals;        // [max_bucket, 2] F32
        Tensor conf_a;           // [max_bucket, 1] F32
        Tensor conf_b;           // [max_bucket, 1] F32
        Tensor conf_logits;      // [max_bucket, 1] F32

        std::unique_ptr<Event> meta_ready_event;
        std::unique_ptr<Event> meta_done_event;
        std::unique_ptr<Event> step_done_event;
        std::unique_ptr<Event> d2h_ready_event;

        std::size_t total_bytes = 0;
    };

    const DsparkWeights* weights = nullptr;
    const TokenEmbedding* embed = nullptr;
    Backbone* backbone = nullptr;
    std::vector<Device*> devices;
    DsparkDraftConfig cfg{};
    DsparkConfig dcfg{};

    int ws = 0;
    int max_bucket = 0;
    int max_rows = 0;
    std::size_t block = 5;
    std::size_t window = 128;
    std::size_t rope_dim = 64;
    std::size_t dim = 0;
    std::size_t head_dim = 0;
    std::size_t q_lora = 0;
    std::size_t o_groups_local = 0;
    std::size_t o_lora = 0;
    std::size_t group_in = 0;
    std::size_t n_heads_local = 0;
    std::size_t inter_local = 0;
    std::size_t expert_inter = 0;
    std::size_t vocab_size = 0;
    std::size_t vocab_local = 0;
    std::size_t markov_rank = 0;
    std::size_t top_k = 0;
    std::size_t expert_count = 0;
    std::size_t expert_local = 0;

    std::unique_ptr<ops::P2pArContext> p2p_ctx;
    std::vector<std::unique_ptr<RankState>> ranks;
    std::unordered_map<DsparkGraphKey, std::vector<Graph>, DsparkGraphKeyHash> graphs;

    ~Impl() {
        for (int r = 0; r < ws; ++r) {
            if (r < static_cast<int>(ranks.size()) && ranks[static_cast<std::size_t>(r)] &&
                ranks[static_cast<std::size_t>(r)]->device != nullptr) {
                try {
                    ranks[static_cast<std::size_t>(r)]->device->compute_stream().synchronize();
                    ranks[static_cast<std::size_t>(r)]->device->transfer_stream().synchronize();
                } catch (...) {  // NOLINT(bugprone-empty-catch) -- noexcept destructor cleanup
                }
            }
        }
        for (auto& [key, per_rank] : graphs) {
            (void)key;
            for (Graph& g : per_rank) {
                g.release();
            }
        }
        graphs.clear();
    }

    // Host-pinned staging.
    PinnedBuffer<std::uint16_t> pinned_embed;
    PinnedBuffer<std::int32_t> pinned_positions;
    PinnedBuffer<float> pinned_cos_sin;
    PinnedBuffer<std::int32_t> pinned_topk_idxs;
    PinnedBuffer<std::int32_t> pinned_active_tokens;
    PinnedBuffer<std::int32_t> pinned_collapse_row_ids;
    PinnedBuffer<std::uint16_t> pinned_poison_bf16;
    PinnedBuffer<std::uint32_t> pinned_poison_f32_bits;
    PinnedBuffer<std::int32_t> pinned_poison_i32;
    std::vector<PinnedBuffer<std::int32_t>> pinned_top2_ids;
    std::vector<PinnedBuffer<float>> pinned_top2_vals;
    PinnedBuffer<float> pinned_conf;

    // Persistent host vectors (no per-call heap reallocation).
    std::vector<std::int32_t> token_ids_host;
    std::vector<std::int32_t> prev_tok_host;
    std::vector<std::int32_t> collapse_row_ids_host;
    std::vector<DsparkSessionCursor> cursors_host;
    std::vector<std::int32_t> merge_offsets;
    std::vector<std::array<std::int32_t, 2>> merge_ids;
    std::vector<std::array<float, 2>> merge_vals;
    std::vector<Tensor> lm_inputs;

    bool meta_in_flight = false;
    bool step_in_flight = false;

    void init(
        const DsparkWeights& w,
        const TokenEmbedding& e,
        Backbone& bb,
        std::vector<Device*> devs,
        const DsparkDraftConfig& c);

    void validate_rings(const DsparkRingPool& rings, std::span<const DsparkDraftRequest> requests) const;
    void validate_backbone_bufs(const BackboneStepBuffers& bufs, std::size_t min_rows) const;
    void validate_static_geometry() const;

    void wait_meta_idle() {
        if (!meta_in_flight) {
            return;
        }
        for (auto& rs : ranks) {
            rs->meta_done_event->synchronize();
        }
        meta_in_flight = false;
    }

    void poison_pad_rows_on_transfer(RankState& rs, Stream& xfer, std::size_t active_rows, std::size_t bucket_rows);

    void exec_forward(
        BackboneStepBuffers& bufs, int bucket_sessions, DsparkKvMode mode, const DsparkDebugTapHook* debug);

    void dispatch_forward_graphs(BackboneStepBuffers& bufs, int bucket_sessions, DsparkKvMode mode);

    void exec_markov(
        BackboneStepBuffers& bufs,
        int active_sessions,
        int bucket_sessions,
        std::span<const DsparkDraftRequest> requests,
        std::span<DsparkDraftResult> results_out,
        const DsparkDebugTapHook* debug);

    void draft_batch_impl(
        DsparkRingPool& rings,
        BackboneStepBuffers& backbone_bufs,
        std::span<const DsparkDraftRequest> requests,
        std::span<DsparkDraftResult> results_out,
        const DsparkDebugTapHook* debug);
};

namespace {

void fire_debug_tensor(const DsparkDebugTapHook* debug, std::string_view point, Device& dev, const Tensor& t) {
    if (debug == nullptr || !debug->on_point) {
        return;
    }
    dev.compute_stream().synchronize();
    debug->on_point(point, t);
}

}  // namespace

void DsparkDrafter::Impl::init(
    const DsparkWeights& w,
    const TokenEmbedding& e,
    Backbone& bb,
    std::vector<Device*> devs,
    const DsparkDraftConfig& c) {
    detail::validate_dspark_draft_config(c);
    cfg = c;
    weights = &w;
    embed = &e;
    backbone = &bb;
    devices = std::move(devs);
    dcfg = w.config;

    ws = static_cast<int>(devices.size());
    if (ws != 1 && ws != 4) {
        throw std::invalid_argument(
            std::string(kDrafterPrefix) + "unsupported world_size=" + std::to_string(ws) + " (expected 1 or 4)");
    }
    if (w.world_size != ws || w.ranks.size() != static_cast<std::size_t>(ws)) {
        throw std::invalid_argument(
            std::string(kDrafterPrefix) + "weights.world_size/ranks do not match devices.size()=" + std::to_string(ws));
    }
    for (int r = 0; r < ws; ++r) {
        if (devices[static_cast<std::size_t>(r)] == nullptr) {
            throw std::invalid_argument(
                std::string(kDrafterPrefix) + "devices[" + std::to_string(r) + "] must be non-null");
        }
        for (int q = r + 1; q < ws; ++q) {
            if (devices[static_cast<std::size_t>(r)] == devices[static_cast<std::size_t>(q)]) {
                throw std::invalid_argument(
                    std::string(kDrafterPrefix) + "duplicate Device* at ranks " + std::to_string(r) + " and " +
                    std::to_string(q));
            }
        }
    }
    if (bb.world_size() != ws) {
        throw std::invalid_argument(
            std::string(kDrafterPrefix) + "Backbone world_size (" + std::to_string(bb.world_size()) +
            ") does not match devices.size() (" + std::to_string(ws) + ")");
    }
    if (dcfg.num_stages != 3) {
        throw std::invalid_argument(std::string(kDrafterPrefix) + "DSpark requires num_stages == 3");
    }
    if (dcfg.block_size != DsparkDraftResult::kBlockSize) {
        throw std::invalid_argument(std::string(kDrafterPrefix) + "DSpark requires block_size == 5");
    }
    if (dcfg.window_size <= 0) {
        throw std::invalid_argument(std::string(kDrafterPrefix) + "window_size must be positive");
    }
    if (dcfg.head_dim != 512 || dcfg.rope_head_dim != 64) {
        throw std::invalid_argument(std::string(kDrafterPrefix) + "DSpark requires head_dim=512 and rope_head_dim=64");
    }
    if (dcfg.expert_count <= 0 || dcfg.expert_count % ws != 0) {
        throw std::invalid_argument(std::string(kDrafterPrefix) + "expert_count must be positive and divisible by ws");
    }
    if (dcfg.expert_used_count <= 0 || dcfg.expert_used_count > dcfg.expert_count) {
        throw std::invalid_argument(std::string(kDrafterPrefix) + "expert_used_count out of range");
    }
    if (dcfg.vocab_size <= 0) {
        throw std::invalid_argument(std::string(kDrafterPrefix) + "vocab_size must be positive");
    }
    if (e.dim() != static_cast<std::size_t>(dcfg.dim) || e.vocab_size() != dcfg.vocab_size) {
        throw std::invalid_argument(
            std::string(kDrafterPrefix) + "TokenEmbedding geometry (" + std::to_string(e.vocab_size()) + "x" +
            std::to_string(e.dim()) + ") does not match DSpark config (" + std::to_string(dcfg.vocab_size) + "x" +
            std::to_string(dcfg.dim) + ")");
    }
    const ModelArgs& bargs = bb.args();
    if (bargs.dim != dcfg.dim || bargs.vocab_size != dcfg.vocab_size) {
        throw std::invalid_argument(std::string(kDrafterPrefix) + "Backbone dim/vocab_size does not match DSpark");
    }

    const detail::DsparkGeometry geom = detail::compute_dspark_geometry(dcfg, ws);
    block = static_cast<std::size_t>(dcfg.block_size);
    window = static_cast<std::size_t>(dcfg.window_size);
    rope_dim = static_cast<std::size_t>(dcfg.rope_head_dim);
    dim = static_cast<std::size_t>(dcfg.dim);
    head_dim = static_cast<std::size_t>(dcfg.head_dim);
    q_lora = static_cast<std::size_t>(dcfg.q_lora_rank);
    o_groups_local = geom.tp.o_groups_local;
    o_lora = static_cast<std::size_t>(dcfg.o_lora_rank);
    n_heads_local = geom.tp.n_heads_local;
    inter_local = geom.tp.shared_inter_local;
    expert_inter = static_cast<std::size_t>(dcfg.moe_inter_dim);
    vocab_size = static_cast<std::size_t>(dcfg.vocab_size);
    vocab_local = geom.tp.vocab_local;
    markov_rank = static_cast<std::size_t>(dcfg.markov_rank);
    top_k = static_cast<std::size_t>(dcfg.expert_used_count);
    expert_count = static_cast<std::size_t>(dcfg.expert_count);
    expert_local = expert_count / static_cast<std::size_t>(ws);
    group_in = geom.tp.wo_a_group_in;
    if (dcfg.dim <= 0 || dcfg.q_lora_rank <= 0 || dcfg.o_groups <= 0 || dcfg.o_lora_rank <= 0 || dcfg.n_heads <= 0 ||
        dcfg.moe_inter_dim <= 0 || dcfg.markov_rank <= 0) {
        throw std::invalid_argument(std::string(kDrafterPrefix) + "invalid DSpark geometry");
    }
    if (vocab_local < 2u) {
        throw std::invalid_argument(std::string(kDrafterPrefix) + "vocab_local must be >= 2 for top-2 margins");
    }
    validate_static_geometry();

    max_bucket = cfg.batch_buckets.back();
    max_rows = static_cast<int>(detail::checked_row_count(max_bucket, static_cast<int>(block)));

    // Warm lazy hipBLASLt / rocBLAS handles before any graph capture.
    for (int r = 0; r < ws; ++r) {
        (void)devices[static_cast<std::size_t>(r)]->hipblaslt_handle();
        (void)devices[static_cast<std::size_t>(r)]->rocblas_handle();
        for (int q = 0; q < ws; ++q) {
            if (r != q) {
                (void)devices[static_cast<std::size_t>(r)]->enable_peer_access(*devices[static_cast<std::size_t>(q)]);
            }
        }
    }
    if (ws == 4) {
        const std::size_t max_payload =
            checked_size(static_cast<std::size_t>(max_rows), dim * sizeof(std::uint16_t), "p2p ar payload");
        p2p_ctx = std::make_unique<ops::P2pArContext>(
            devices, ops::P2pArConfig{.max_payload_bytes = std::max<std::size_t>(max_payload, 64u)});
    }

    const int ord0 = devices[0]->ordinal();
    const std::size_t padded_rows = checked_size(static_cast<std::size_t>(max_rows), dim, "embed rows");
    pinned_embed = PinnedBuffer<std::uint16_t>(ord0, padded_rows);
    pinned_positions = PinnedBuffer<std::int32_t>(ord0, static_cast<std::size_t>(max_rows));
    pinned_cos_sin =
        PinnedBuffer<float>(ord0, checked_size(static_cast<std::size_t>(max_rows), rope_dim, "cos_sin rows"));
    pinned_topk_idxs =
        PinnedBuffer<std::int32_t>(ord0, checked_size(static_cast<std::size_t>(max_rows), window + block, "topk rows"));
    pinned_active_tokens = PinnedBuffer<std::int32_t>(ord0, 1u);
    pinned_collapse_row_ids = PinnedBuffer<std::int32_t>(ord0, static_cast<std::size_t>(max_rows));

    std::size_t max_bf16_cols =
        std::max<std::size_t>({dim, head_dim, q_lora, inter_local, o_groups_local * o_lora, n_heads_local * head_dim});
    for (int r = 0; r < ws; ++r) {
        const auto& sw0 = w.ranks[static_cast<std::size_t>(r)].stages[0];
        if (sw0.shared_w1.shape().rank() == 2u && sw0.shared_w1.shape()[0] > max_bf16_cols) {
            max_bf16_cols = sw0.shared_w1.shape()[0];
        }
    }
    const std::size_t max_f32_cols = std::max<std::size_t>(4u * dim, dim);
    const std::size_t pad_rows_max = static_cast<std::size_t>(max_rows);
    pinned_poison_bf16 = PinnedBuffer<std::uint16_t>(ord0, checked_size(pad_rows_max, max_bf16_cols, "poison bf16"));
    std::fill_n(pinned_poison_bf16.data(), pinned_poison_bf16.size(), detail::kPoisonBf16Bits);
    pinned_poison_f32_bits = PinnedBuffer<std::uint32_t>(ord0, checked_size(pad_rows_max, max_f32_cols, "poison f32"));
    std::fill_n(pinned_poison_f32_bits.data(), pinned_poison_f32_bits.size(), detail::kPoisonF32Bits);
    pinned_poison_i32 =
        PinnedBuffer<std::int32_t>(ord0, checked_size(pad_rows_max, std::max(top_k, std::size_t{8u}), "poison i32"));
    std::fill_n(pinned_poison_i32.data(), pinned_poison_i32.size(), detail::kPoisonIdSentinel);

    pinned_top2_ids.clear();
    pinned_top2_vals.clear();
    pinned_top2_ids.reserve(static_cast<std::size_t>(ws));
    pinned_top2_vals.reserve(static_cast<std::size_t>(ws));
    for (int r = 0; r < ws; ++r) {
        pinned_top2_ids.emplace_back(ord0, checked_size(static_cast<std::size_t>(max_bucket), 2u, "top2 ids"));
        pinned_top2_vals.emplace_back(ord0, checked_size(static_cast<std::size_t>(max_bucket), 2u, "top2 vals"));
    }
    pinned_conf = PinnedBuffer<float>(ord0, static_cast<std::size_t>(max_bucket));

    token_ids_host.assign(static_cast<std::size_t>(max_rows), 0);
    prev_tok_host.assign(static_cast<std::size_t>(max_bucket), 0);
    collapse_row_ids_host.assign(static_cast<std::size_t>(max_rows), 0);
    cursors_host.resize(static_cast<std::size_t>(max_bucket));
    merge_offsets.resize(static_cast<std::size_t>(ws));
    merge_ids.resize(static_cast<std::size_t>(ws));
    merge_vals.resize(static_cast<std::size_t>(ws));
    lm_inputs.resize(static_cast<std::size_t>(ws));
    for (int r = 0; r < ws; ++r) {
        merge_offsets[static_cast<std::size_t>(r)] = static_cast<std::int32_t>(r * static_cast<int>(vocab_local));
    }

    // Per-rank preallocated scratch tensors.
    ranks.clear();
    ranks.reserve(static_cast<std::size_t>(ws));
    for (int r = 0; r < ws; ++r) {
        Device& dev = *devices[static_cast<std::size_t>(r)];
        const auto& rw = w.ranks[static_cast<std::size_t>(r)];
        const auto& rpools = w.experts.pools[static_cast<std::size_t>(r)];

        auto rs = std::make_unique<RankState>();
        rs->device = &dev;
        rs->rank = r;
        auto alloc = [&](Shape shape, DataType dt) {
            Tensor t = create_device_tensor(std::move(shape), dt, dev);
            rs->total_bytes += t.byte_size();
            return t;
        };

        // Permuted router gate/bias per stage via row_write at construction.
        const auto perm = detail::build_dspark_router_permutation(
            dcfg.expert_count,
            rpools.empty() ? std::span<const std::int32_t>{} : std::span<const std::int32_t>{rpools[0].expert_ids});
        std::vector<std::int32_t> inv = perm.original_to_new;
        Tensor router_row_ids =
            Tensor::from_vector<std::int32_t>(inv, Shape{expert_count}, DataType::I32, dev, &dev.compute_stream());
        rs->router_gate.reserve(3u);
        rs->router_bias.reserve(3u);
        for (int s = 0; s < dcfg.num_stages; ++s) {
            const auto& sw = rw.stages[static_cast<std::size_t>(s)];
            Tensor gate = alloc(Shape{expert_count, dim}, DataType::F32);
            Tensor bias = alloc(Shape{expert_count}, DataType::F32);
            ops::row_write(sw.ffn_gate_weight, router_row_ids, gate, 0, &dev.compute_stream());
            Tensor bias_src = sw.ffn_gate_bias.view(0u, Shape{expert_count, 1u}, DataType::F32);
            Tensor bias_dst = bias.view(0u, Shape{expert_count, 1u}, DataType::F32);
            ops::row_write(bias_src, router_row_ids, bias_dst, 0, &dev.compute_stream());
            rs->router_gate.push_back(std::move(gate));
            rs->router_bias.push_back(std::move(bias));
        }

        rs->embed_bf16 = alloc(Shape{static_cast<std::size_t>(max_rows), dim}, DataType::BF16);
        rs->positions = alloc(Shape{static_cast<std::size_t>(max_rows)}, DataType::I32);
        rs->cos_sin = alloc(Shape{static_cast<std::size_t>(max_rows), rope_dim}, DataType::F32);
        rs->topk_idxs = alloc(Shape{static_cast<std::size_t>(max_rows), window + block}, DataType::I32);
        rs->active_tokens = alloc(Shape{1u}, DataType::I32);
        rs->collapse_row_ids = alloc(Shape{static_cast<std::size_t>(max_rows)}, DataType::I32);
        {
            std::vector<float> identity(static_cast<std::size_t>(max_rows) * 4u, 0.0f);
            for (int row = 0; row < max_rows; ++row) {
                identity[static_cast<std::size_t>(row) * 4u] = 1.0f;
            }
            rs->identity_pre =
                Tensor::from_vector<float>(identity, Shape{static_cast<std::size_t>(max_rows), 4u}, DataType::F32, dev);
            rs->total_bytes += rs->identity_pre.byte_size();
        }

        rs->swa_staging_fp8 = alloc(
            Shape{
                static_cast<std::size_t>(dcfg.num_stages),
                static_cast<std::size_t>(max_bucket),
                window,
                ops::kSwaKvFp8RowBytes},
            DataType::U8);
        rs->swa_staging_bf16 = alloc(
            Shape{static_cast<std::size_t>(dcfg.num_stages), static_cast<std::size_t>(max_bucket), window, head_dim},
            DataType::BF16);
        rs->draft_kv_packed = alloc(Shape{static_cast<std::size_t>(max_rows), ops::kSwaKvFp8RowBytes}, DataType::U8);

        rs->streams_a = alloc(Shape{static_cast<std::size_t>(max_rows), 4u, dim}, DataType::F32);
        rs->streams_b = alloc(Shape{static_cast<std::size_t>(max_rows), 4u, dim}, DataType::F32);
        rs->hc_mixes = alloc(Shape{static_cast<std::size_t>(max_rows), 24u}, DataType::F32);
        rs->attn_pre = alloc(Shape{static_cast<std::size_t>(max_rows), 4u}, DataType::F32);
        rs->attn_post = alloc(Shape{static_cast<std::size_t>(max_rows), 4u}, DataType::F32);
        rs->attn_comb = alloc(Shape{static_cast<std::size_t>(max_rows), 4u, 4u}, DataType::F32);
        rs->ffn_pre = alloc(Shape{static_cast<std::size_t>(max_rows), 4u}, DataType::F32);
        rs->ffn_post = alloc(Shape{static_cast<std::size_t>(max_rows), 4u}, DataType::F32);
        rs->ffn_comb = alloc(Shape{static_cast<std::size_t>(max_rows), 4u, 4u}, DataType::F32);
        rs->hc_pre_f32 = alloc(Shape{static_cast<std::size_t>(max_rows), dim}, DataType::F32);
        rs->attn_x = alloc(Shape{static_cast<std::size_t>(max_rows), dim}, DataType::BF16);
        rs->attn_x_rounded = alloc(Shape{static_cast<std::size_t>(max_rows), dim}, DataType::BF16);
        rs->qr_raw = alloc(Shape{static_cast<std::size_t>(max_rows), q_lora}, DataType::BF16);
        rs->qr = alloc(Shape{static_cast<std::size_t>(max_rows), q_lora}, DataType::BF16);
        rs->qr_rounded = alloc(Shape{static_cast<std::size_t>(max_rows), q_lora}, DataType::BF16);
        rs->q_flat = alloc(Shape{static_cast<std::size_t>(max_rows), n_heads_local * head_dim}, DataType::BF16);
        rs->wkv_raw = alloc(Shape{static_cast<std::size_t>(max_rows), head_dim}, DataType::BF16);
        rs->win_kv = alloc(Shape{static_cast<std::size_t>(max_rows), head_dim}, DataType::BF16);
        rs->attn_o = alloc(Shape{static_cast<std::size_t>(max_rows), n_heads_local, head_dim}, DataType::BF16);
        rs->attn_oa = alloc(Shape{static_cast<std::size_t>(max_rows), o_groups_local, o_lora}, DataType::BF16);
        rs->attn_partial = alloc(Shape{static_cast<std::size_t>(max_rows), dim}, DataType::BF16);
        rs->ar_buf = alloc(Shape{static_cast<std::size_t>(max_rows), dim}, DataType::BF16);
        rs->ffn_x = alloc(Shape{static_cast<std::size_t>(max_rows), dim}, DataType::BF16);
        rs->router_picks = alloc(Shape{static_cast<std::size_t>(max_rows), top_k}, DataType::I32);
        rs->router_weights = alloc(Shape{static_cast<std::size_t>(max_rows), top_k}, DataType::F32);
        rs->shared_gate = alloc(Shape{static_cast<std::size_t>(max_rows), inter_local}, DataType::BF16);
        rs->shared_up = alloc(Shape{static_cast<std::size_t>(max_rows), inter_local}, DataType::BF16);
        rs->shared_h = alloc(Shape{static_cast<std::size_t>(max_rows), inter_local}, DataType::BF16);
        rs->shared_out = alloc(Shape{static_cast<std::size_t>(max_rows), dim}, DataType::BF16);
        rs->routed_out = alloc(Shape{static_cast<std::size_t>(max_rows), dim}, DataType::BF16);
        rs->ffn_partial = alloc(Shape{static_cast<std::size_t>(max_rows), dim}, DataType::BF16);
        rs->h_pre_norm_session = alloc(Shape{static_cast<std::size_t>(max_rows), dim}, DataType::F32);
        rs->h_pre_norm_step = alloc(Shape{static_cast<std::size_t>(max_rows), dim}, DataType::F32);
        rs->normed_hidden = alloc(Shape{static_cast<std::size_t>(max_rows), dim}, DataType::BF16);

        // Workspaces sized for every op used on this rank.
        std::size_t linear_ws_bytes = 16u;
        auto bump_linear = [&](std::size_t m, std::size_t n, std::size_t k, DataType dt) {
            linear_ws_bytes = std::max(linear_ws_bytes, ops::linear_workspace_bytes(m, n, k, dt));
        };
        const auto max_rows_sz = static_cast<std::size_t>(max_rows);
        const auto max_bucket_sz = static_cast<std::size_t>(max_bucket);
        bump_linear(max_rows_sz, q_lora, dim, DataType::BF16);
        bump_linear(max_rows_sz, n_heads_local * head_dim, q_lora, DataType::BF16);
        bump_linear(max_rows_sz, head_dim, dim, DataType::BF16);
        bump_linear(max_rows_sz, o_lora, group_in, DataType::BF16);
        bump_linear(max_rows_sz, dim, o_groups_local * o_lora, DataType::BF16);
        bump_linear(max_rows_sz, inter_local, dim, DataType::BF16);
        bump_linear(max_rows_sz, dim, inter_local, DataType::BF16);
        bump_linear(max_bucket_sz, vocab_local, markov_rank, DataType::F32);
        bump_linear(max_bucket_sz, 1u, dim, DataType::F32);
        bump_linear(max_bucket_sz, 1u, markov_rank, DataType::F32);
        rs->linear_ws = alloc(Shape{linear_ws_bytes}, DataType::U8);

        std::size_t moe_ws_bytes = 16u;
        for (int s = 0; s < dcfg.num_stages; ++s) {
            const auto& fmt = w.experts.stage_formats[static_cast<std::size_t>(s)];
            const bool all_mxfp4 = fmt.matrix_dtypes[0] == DataType::MXFP4 && fmt.matrix_dtypes[1] == DataType::MXFP4 &&
                                   fmt.matrix_dtypes[2] == DataType::MXFP4;
            if (all_mxfp4) {
                moe_ws_bytes = std::max(
                    moe_ws_bytes, ops::moe_mxfp4_workspace_bytes(max_rows_sz, top_k, dim, expert_inter, expert_local));
            } else {
                moe_ws_bytes = std::max(
                    moe_ws_bytes,
                    ops::moe_ggml_workspace_bytes(
                        fmt.matrix_dtypes[0],
                        fmt.matrix_dtypes[1],
                        fmt.matrix_dtypes[2],
                        max_rows_sz,
                        top_k,
                        dim,
                        expert_inter,
                        expert_local));
            }
            const auto& sw = rw.stages[static_cast<std::size_t>(s)];
            auto bump_quant = [&](const DenseMatrixWeight& mw, std::size_t m, std::size_t n, std::size_t k) {
                if (mw.kind == DenseMatrixWeight::Kind::GgmlQuant) {
                    moe_ws_bytes = std::max(moe_ws_bytes, ops::quant_gemm_workspace_bytes(mw.dtype(), m, n, k));
                }
            };
            bump_quant(sw.wq_b, max_rows_sz, n_heads_local * head_dim, q_lora);
            bump_quant(sw.wo_b, max_rows_sz, dim, o_groups_local * o_lora);
            bump_quant(sw.shared_w1, max_rows_sz, inter_local, dim);
            bump_quant(sw.shared_w3, max_rows_sz, inter_local, dim);
            bump_quant(sw.shared_w2, max_rows_sz, dim, inter_local);
        }
        if (rw.markov_w2_shard.kind == DenseMatrixWeight::Kind::GgmlQuant) {
            moe_ws_bytes = std::max(
                moe_ws_bytes,
                ops::quant_gemm_workspace_bytes(rw.markov_w2_shard.dtype(), max_bucket_sz, vocab_local, markov_rank));
        }
        rs->moe_ws = alloc(Shape{moe_ws_bytes}, DataType::U8);

        std::size_t max_fp8_k =
            std::max<std::size_t>({32u, dim, q_lora, o_groups_local * o_lora, inter_local, markov_rank});
        rs->act_fp8_codes = alloc(Shape{checked_size(max_rows_sz, max_fp8_k, "fp8 codes")}, DataType::F8_E4M3);
        rs->act_fp8_scales = alloc(Shape{checked_size(max_rows_sz, max_fp8_k / 32u, "fp8 scales")}, DataType::U8);

        std::size_t sparse_ws_bytes = 16u;
        for (std::int32_t b : cfg.batch_buckets) {
            sparse_ws_bytes = std::max(
                sparse_ws_bytes,
                ops::sparse_attn_workspace_bytes(static_cast<std::size_t>(b), block, window + block, n_heads_local));
        }
        rs->sparse_ws = alloc(Shape{sparse_ws_bytes}, DataType::U8);

        const std::size_t topk_ws_bytes =
            std::max<std::size_t>(16u, ops::index_topk_scratch_bytes(max_bucket_sz, vocab_local, 2u));
        rs->topk_ws = alloc(Shape{topk_ws_bytes}, DataType::U8);

        if (rw.markov_w2_shard.kind == DenseMatrixWeight::Kind::Bf16) {
            const std::vector<std::uint16_t> raw = rw.markov_w2_shard.raw.to_vector<std::uint16_t>();
            std::vector<float> f32(raw.size());
            for (std::size_t i = 0; i < raw.size(); ++i) {
                f32[i] = BFloat16{raw[i]}.to_float();
            }
            rs->markov_w2_f32 = Tensor::from_vector<float>(f32, Shape{vocab_local, markov_rank}, DataType::F32, dev);
            rs->total_bytes += rs->markov_w2_f32.byte_size();
        }
        rs->w1_bf16 = alloc(Shape{max_bucket_sz, markov_rank}, DataType::BF16);
        rs->w1_f32_expand = alloc(Shape{max_bucket_sz, 4u, markov_rank}, DataType::F32);
        rs->w1_f32 = alloc(Shape{max_bucket_sz, markov_rank}, DataType::F32);
        rs->base_f32_expand = alloc(Shape{max_bucket_sz, 4u, vocab_local}, DataType::F32);
        rs->base_f32 = alloc(Shape{max_bucket_sz, vocab_local}, DataType::F32);
        rs->markov_corr = alloc(Shape{max_bucket_sz, vocab_local}, DataType::F32);
        rs->markov_logits = alloc(Shape{max_bucket_sz, vocab_local}, DataType::F32);
        rs->top2_ids = alloc(Shape{max_bucket_sz, 2u}, DataType::I32);
        rs->top2_vals = alloc(Shape{max_bucket_sz, 2u}, DataType::F32);
        rs->conf_a = alloc(Shape{max_bucket_sz, 1u}, DataType::F32);
        rs->conf_b = alloc(Shape{max_bucket_sz, 1u}, DataType::F32);
        rs->conf_logits = alloc(Shape{max_bucket_sz, 1u}, DataType::F32);

        rs->meta_ready_event = std::make_unique<Event>(dev, false);
        rs->meta_done_event = std::make_unique<Event>(dev, false);
        rs->step_done_event = std::make_unique<Event>(dev, false);
        rs->d2h_ready_event = std::make_unique<Event>(dev, false);
        dev.compute_stream().synchronize();
        ranks.push_back(std::move(rs));
    }
    for (int r = 0; r < ws; ++r) {
        devices[static_cast<std::size_t>(r)]->compute_stream().synchronize();
        devices[static_cast<std::size_t>(r)]->transfer_stream().synchronize();
    }
}

void DsparkDrafter::Impl::validate_static_geometry() const {
    const auto& w = *weights;
    if (w.experts.stage_formats.size() != static_cast<std::size_t>(w.config.num_stages)) {
        throw std::invalid_argument(std::string(kDrafterPrefix) + "expert stage_formats size mismatch");
    }
    for (int r = 0; r < ws; ++r) {
        const auto& rw = w.ranks[static_cast<std::size_t>(r)];
        if (rw.main_proj.dtype() != DataType::BF16 || rw.main_proj.shape() != Shape{dim, 3u * dim}) {
            throw std::invalid_argument(std::string(kDrafterPrefix) + "rank main_proj shape/dtype mismatch");
        }
        if (rw.output_norm.shape() != Shape{dim} || rw.output_norm.dtype() != DataType::F32) {
            throw std::invalid_argument(std::string(kDrafterPrefix) + "rank output_norm shape/dtype mismatch");
        }
        if (rw.conf_proj.shape() != Shape{1u, dim + markov_rank} || rw.conf_proj.dtype() != DataType::F32) {
            throw std::invalid_argument(std::string(kDrafterPrefix) + "rank conf_proj shape/dtype mismatch");
        }
        if (rw.markov_w1.shape() != Shape{vocab_size, markov_rank} || rw.markov_w1.dtype() != DataType::BF16) {
            throw std::invalid_argument(std::string(kDrafterPrefix) + "rank markov_w1 shape/dtype mismatch");
        }
        if (rw.markov_w2_shard.empty() || rw.markov_w2_shard.shape() != Shape{vocab_local, markov_rank}) {
            throw std::invalid_argument(std::string(kDrafterPrefix) + "rank markov_w2_shard shape mismatch");
        }
        if (rw.markov_w2_shard.kind != DenseMatrixWeight::Kind::Bf16 &&
            rw.markov_w2_shard.kind != DenseMatrixWeight::Kind::GgmlQuant) {
            throw std::invalid_argument(std::string(kDrafterPrefix) + "rank markov_w2_shard kind unsupported");
        }
        if (rw.markov_w2_shard.device() != devices[static_cast<std::size_t>(r)]) {
            throw std::invalid_argument(std::string(kDrafterPrefix) + "rank markov_w2_shard device mismatch");
        }
        if (r >= static_cast<int>(backbone->weights().ranks.size())) {
            throw std::invalid_argument(std::string(kDrafterPrefix) + "Backbone weights missing rank");
        }
        const auto& bb_rw = backbone->weights().ranks[static_cast<std::size_t>(r)];
        if (bb_rw.vocab_local != static_cast<std::int32_t>(vocab_local) ||
            bb_rw.output_weight.shape() != Shape{vocab_local, dim}) {
            throw std::invalid_argument(std::string(kDrafterPrefix) + "Backbone output head shape/vocab mismatch");
        }
        if (rw.stages.size() != static_cast<std::size_t>(w.config.num_stages)) {
            throw std::invalid_argument(std::string(kDrafterPrefix) + "rank stages size mismatch");
        }
        if (w.experts.pools.size() != static_cast<std::size_t>(ws) ||
            w.experts.pools[static_cast<std::size_t>(r)].size() != static_cast<std::size_t>(w.config.num_stages)) {
            throw std::invalid_argument(std::string(kDrafterPrefix) + "expert pool geometry mismatch");
        }
        for (int s = 0; s < w.config.num_stages; ++s) {
            const auto& sw = rw.stages[static_cast<std::size_t>(s)];
            if (sw.wq_a.kind != DenseMatrixWeight::Kind::Bf16 || sw.wq_a.shape() != Shape{q_lora, dim}) {
                throw std::invalid_argument(std::string(kDrafterPrefix) + "stage wq_a shape/dtype mismatch");
            }
            if (sw.wq_b.empty() || sw.wq_b.shape() != Shape{n_heads_local * head_dim, q_lora}) {
                throw std::invalid_argument(std::string(kDrafterPrefix) + "stage wq_b shape mismatch");
            }
            if (sw.wkv.kind != DenseMatrixWeight::Kind::Bf16 || sw.wkv.shape() != Shape{head_dim, dim}) {
                throw std::invalid_argument(std::string(kDrafterPrefix) + "stage wkv shape/dtype mismatch");
            }
            if (sw.wo_a.kind != DenseMatrixWeight::Kind::Bf16 ||
                sw.wo_a.shape() != Shape{o_groups_local, o_lora, group_in}) {
                throw std::invalid_argument(std::string(kDrafterPrefix) + "stage wo_a shape/dtype mismatch");
            }
            if (sw.wo_b.empty() || sw.wo_b.shape() != Shape{dim, o_groups_local * o_lora}) {
                throw std::invalid_argument(std::string(kDrafterPrefix) + "stage wo_b shape mismatch");
            }
            if (sw.attn_sink.shape() != Shape{n_heads_local} || sw.attn_sink.dtype() != DataType::F32) {
                throw std::invalid_argument(std::string(kDrafterPrefix) + "stage attn_sink shape/dtype mismatch");
            }
            if (sw.ffn_gate_weight.shape() != Shape{expert_count, dim} ||
                sw.ffn_gate_bias.shape() != Shape{expert_count}) {
                throw std::invalid_argument(std::string(kDrafterPrefix) + "stage router table shape mismatch");
            }
            if (sw.shared_w1.empty() || sw.shared_w1.shape() != Shape{inter_local, dim} ||
                sw.shared_w3.shape() != Shape{inter_local, dim} || sw.shared_w2.shape() != Shape{dim, inter_local}) {
                throw std::invalid_argument(std::string(kDrafterPrefix) + "stage shared expert shape mismatch");
            }
            const auto& pool = w.experts.pools[static_cast<std::size_t>(r)][static_cast<std::size_t>(s)];
            if (pool.expert_ids.size() != expert_local) {
                throw std::invalid_argument(std::string(kDrafterPrefix) + "expert pool local count mismatch");
            }
            if (pool.expert_ids != w.experts.pools[static_cast<std::size_t>(r)][0].expert_ids) {
                throw std::invalid_argument(std::string(kDrafterPrefix) + "expert pool per-stage expert_ids mismatch");
            }
            if (pool.w1.shape() != Shape{expert_local, expert_inter, dim} ||
                pool.w3.shape() != Shape{expert_local, expert_inter, dim} ||
                pool.w2.shape() != Shape{expert_local, dim, expert_inter}) {
                throw std::invalid_argument(std::string(kDrafterPrefix) + "expert pool tensor shape mismatch");
            }
        }
    }
}

void DsparkDrafter::Impl::validate_rings(
    const DsparkRingPool& rings, std::span<const DsparkDraftRequest> requests) const {
    const auto& rcfg = rings.config();
    if (rcfg.world_size != ws) {
        throw std::invalid_argument(std::string(kDrafterPrefix) + "ring world_size does not match drafter");
    }
    if (rcfg.window_size != static_cast<int>(window) || rcfg.block_size != static_cast<int>(block)) {
        throw std::invalid_argument(std::string(kDrafterPrefix) + "ring window/block does not match drafter");
    }
    if (rings.mode() != DsparkKvMode::CompactFp8 && rings.mode() != DsparkKvMode::Bf16Debug) {
        throw std::invalid_argument(std::string(kDrafterPrefix) + "unknown ring KV mode");
    }
    for (const auto& req : requests) {
        (void)rings.cursor(req.session_id);  // validates session range
    }
}

void DsparkDrafter::Impl::validate_backbone_bufs(const BackboneStepBuffers& bufs, std::size_t min_rows) const {
    if (!bufs.state) {
        throw std::invalid_argument(std::string(kDrafterPrefix) + "BackboneStepBuffers is uninitialized");
    }
    if (bufs.world_size() != ws) {
        throw std::invalid_argument(std::string(kDrafterPrefix) + "BackboneStepBuffers world_size mismatch");
    }
    if (bufs.max_rows() < min_rows) {
        throw std::invalid_argument(
            std::string(kDrafterPrefix) + "BackboneStepBuffers max_rows (" + std::to_string(bufs.max_rows()) +
            ") must be >= 5*max(batch_buckets)=" + std::to_string(min_rows));
    }
    if (bufs.max_logit_rows() < min_rows) {
        throw std::invalid_argument(
            std::string(kDrafterPrefix) + "BackboneStepBuffers max_logit_rows (" +
            std::to_string(bufs.max_logit_rows()) + ") must be >= 5*max(batch_buckets)=" + std::to_string(min_rows));
    }
    const auto& st = *bufs.state;
    if (st.ranks.size() != static_cast<std::size_t>(ws)) {
        throw std::invalid_argument(std::string(kDrafterPrefix) + "BackboneStepBuffers ranks size mismatch");
    }
    for (int r = 0; r < ws; ++r) {
        const auto& rb = st.ranks[static_cast<std::size_t>(r)];
        if (rb.device != devices[static_cast<std::size_t>(r)]) {
            throw std::invalid_argument(std::string(kDrafterPrefix) + "BackboneStepBuffers rank device mismatch");
        }
        if (!rb.logits_local.buffer() || rb.logits_local.dtype() != DataType::BF16 ||
            rb.logits_local.shape().rank() != 2u || rb.logits_local.shape()[1] != vocab_local) {
            throw std::invalid_argument(
                std::string(kDrafterPrefix) + "BackboneStepBuffers logits_local shape mismatch");
        }
    }
}

void DsparkDrafter::Impl::poison_pad_rows_on_transfer(
    RankState& rs, Stream& xfer, std::size_t active_rows, std::size_t bucket_rows) {
    const std::size_t pad_rows = bucket_rows - active_rows;
    if (pad_rows == 0u) {
        return;
    }
    auto poison_f32 = [&](Tensor& t, std::size_t cols) {
        const std::size_t elems = pad_rows * cols;
        const std::size_t dst_off = active_rows * cols * sizeof(float);
        copy_to_device(xfer, pinned_poison_f32_bits.bytes(elems), t, dst_off);
    };
    auto poison_bf16 = [&](Tensor& t, std::size_t cols) {
        const std::size_t elems = pad_rows * cols;
        const std::size_t dst_off = active_rows * cols * sizeof(std::uint16_t);
        copy_to_device(xfer, pinned_poison_bf16.bytes(elems), t, dst_off);
    };
    poison_f32(rs.streams_a, 4u * dim);
    poison_f32(rs.streams_b, 4u * dim);
    poison_f32(rs.hc_mixes, 24u);
    poison_f32(rs.hc_pre_f32, dim);
    poison_f32(rs.h_pre_norm_session, dim);
    poison_f32(rs.h_pre_norm_step, dim);
    poison_bf16(rs.attn_x, dim);
    poison_bf16(rs.attn_x_rounded, dim);
    poison_bf16(rs.qr_raw, q_lora);
    poison_bf16(rs.qr, q_lora);
    poison_bf16(rs.qr_rounded, q_lora);
    poison_bf16(rs.q_flat, n_heads_local * head_dim);
    poison_bf16(rs.wkv_raw, head_dim);
    poison_bf16(rs.win_kv, head_dim);
    poison_bf16(rs.attn_o, n_heads_local * head_dim);
    poison_bf16(rs.attn_oa, o_groups_local * o_lora);
    poison_bf16(rs.attn_partial, dim);
    poison_bf16(rs.ar_buf, dim);
    poison_bf16(rs.ffn_x, dim);
    poison_bf16(rs.shared_gate, inter_local);
    poison_bf16(rs.shared_up, inter_local);
    poison_bf16(rs.shared_h, inter_local);
    poison_bf16(rs.shared_out, dim);
    poison_bf16(rs.routed_out, dim);
    poison_bf16(rs.ffn_partial, dim);
    poison_bf16(rs.normed_hidden, dim);
    const std::size_t pick_elems = pad_rows * top_k;
    copy_to_device(
        xfer, pinned_poison_i32.bytes(pick_elems), rs.router_picks, active_rows * top_k * sizeof(std::int32_t));
}

void DsparkDrafter::Impl::exec_forward(
    BackboneStepBuffers& bufs, int bucket_sessions, DsparkKvMode mode, const DsparkDebugTapHook* debug) {
    BackboneStepBuffers::State& st = *bufs.state;
    const auto R = checked_size(static_cast<std::size_t>(bucket_sessions), block, "bucket rows");
    const auto B = static_cast<std::size_t>(bucket_sessions);
    const auto swa_enc = (mode == DsparkKvMode::CompactFp8) ? ops::KvEncoding::Fp8E8m0 : ops::KvEncoding::Bf16;
    const float eps = dcfg.rms_norm_eps;
    const float softmax_scale = ops::kSparseAttnDefaultScale;

    for (int r = 0; r < ws; ++r) {
        RankState& rs = *ranks[static_cast<std::size_t>(r)];
        Stream& comp = rs.device->compute_stream();
        Tensor embed_v = rs.embed_bf16.view(0u, Shape{R, dim}, DataType::BF16);
        Tensor streams_v = rs.streams_a.view(0u, Shape{R, 4u, dim}, DataType::F32);
        ops::stream_expand(embed_v, streams_v, &comp);
    }

    for (int s = 0; s < dcfg.num_stages; ++s) {
        const auto su = static_cast<std::size_t>(s);
        if (s == 0) {
            for (int r = 0; r < ws; ++r) {
                RankState& rs = *ranks[static_cast<std::size_t>(r)];
                Stream& comp = rs.device->compute_stream();
                const auto& sw = weights->ranks[static_cast<std::size_t>(r)].stages[su];
                Tensor streams_in = rs.streams_a.view(0u, Shape{R, 4u, dim}, DataType::F32);
                Tensor pre_in = rs.identity_pre.view(0u, Shape{R, 4u}, DataType::F32);
                Tensor hc_pre_v = rs.hc_pre_f32.view(0u, Shape{R, dim}, DataType::F32);
                Tensor attn_x_v = rs.attn_x.view(0u, Shape{R, dim}, DataType::BF16);
                ops::hc_pre(streams_in, pre_in, hc_pre_v, &comp);
                ops::rmsnorm(hc_pre_v, sw.attn_norm, attn_x_v, eps, &comp);
            }
        }

        // Attention mixes, wq_a, q_norm.
        for (int r = 0; r < ws; ++r) {
            RankState& rs = *ranks[static_cast<std::size_t>(r)];
            Stream& comp = rs.device->compute_stream();
            const auto& sw = weights->ranks[static_cast<std::size_t>(r)].stages[su];
            Tensor streams_in = rs.streams_a.view(0u, Shape{R, 4u, dim}, DataType::F32);
            Tensor mixes_v = rs.hc_mixes.view(0u, Shape{R, 24u}, DataType::F32);
            Tensor attn_pre_v = rs.attn_pre.view(0u, Shape{R, 4u}, DataType::F32);
            Tensor attn_post_v = rs.attn_post.view(0u, Shape{R, 4u}, DataType::F32);
            Tensor attn_comb_v = rs.attn_comb.view(0u, Shape{R, 4u, 4u}, DataType::F32);
            Tensor attn_x_v = rs.attn_x.view(0u, Shape{R, dim}, DataType::BF16);
            Tensor attn_x_rnd_v = rs.attn_x_rounded.view(0u, Shape{R, dim}, DataType::BF16);
            Tensor qr_raw_v = rs.qr_raw.view(0u, Shape{R, q_lora}, DataType::BF16);
            Tensor qr_v = rs.qr.view(0u, Shape{R, q_lora}, DataType::BF16);

            ops::hc_mixes(streams_in, sw.hc_attn_fn, mixes_v, eps, &comp);
            ops::hc_split_sinkhorn(
                mixes_v,
                sw.hc_attn_scale,
                sw.hc_attn_base,
                attn_pre_v,
                attn_post_v,
                attn_comb_v,
                ops::kHcDefaultSinkhornIters,
                ops::kHcDefaultSinkhornEps,
                &comp);
            ops::round_activations(attn_x_v, ops::RoundingMode::Fp8E8m0, 32u, attn_x_rnd_v, &comp);
            ops::linear(attn_x_rnd_v, sw.wq_a.raw, qr_raw_v, &comp, &rs.linear_ws);
            ops::rmsnorm(qr_raw_v, sw.q_norm, qr_v, eps, &comp);
        }

        // wq_b + q RoPE, wkv + kv_norm + kv RoPE, pack draft KV.
        for (int r = 0; r < ws; ++r) {
            RankState& rs = *ranks[static_cast<std::size_t>(r)];
            Stream& comp = rs.device->compute_stream();
            const auto& sw = weights->ranks[static_cast<std::size_t>(r)].stages[su];
            Tensor attn_x_rnd_v = rs.attn_x_rounded.view(0u, Shape{R, dim}, DataType::BF16);
            Tensor qr_v = rs.qr.view(0u, Shape{R, q_lora}, DataType::BF16);
            Tensor qr_rnd_v = rs.qr_rounded.view(0u, Shape{R, q_lora}, DataType::BF16);
            Tensor q_flat_v = rs.q_flat.view(0u, Shape{R, n_heads_local * head_dim}, DataType::BF16);
            Tensor q_3d_v = rs.q_flat.view(0u, Shape{R, n_heads_local, head_dim}, DataType::BF16);
            Tensor pos_v = rs.positions.view(0u, Shape{R}, DataType::I32);
            Tensor cos_sin_v = rs.cos_sin.view(0u, Shape{R, rope_dim}, DataType::F32);

            if (sw.wq_b.kind == DenseMatrixWeight::Kind::Bf16) {
                ops::round_activations(qr_v, ops::RoundingMode::Fp8E8m0, 32u, qr_rnd_v, &comp);
            }
            detail::run_dense_linear_op(
                qr_v,
                sw.wq_b.kind == DenseMatrixWeight::Kind::Bf16 ? qr_rnd_v : qr_v,
                sw.wq_b,
                q_flat_v,
                rs.act_fp8_codes,
                rs.act_fp8_scales,
                rs.moe_ws,
                rs.linear_ws,
                comp);
            ops::rope(q_3d_v, cos_sin_v, pos_v, q_3d_v, false, &comp);

            Tensor wkv_raw_v = rs.wkv_raw.view(0u, Shape{R, head_dim}, DataType::BF16);
            Tensor win_kv_v = rs.win_kv.view(0u, Shape{R, head_dim}, DataType::BF16);
            ops::linear(attn_x_rnd_v, sw.wkv.raw, wkv_raw_v, &comp, &rs.linear_ws);
            ops::rmsnorm(wkv_raw_v, sw.kv_norm, win_kv_v, eps, &comp);
            ops::rope(win_kv_v, cos_sin_v, pos_v, win_kv_v, false, &comp);
            if (mode == DsparkKvMode::CompactFp8) {
                Tensor packed_v = rs.draft_kv_packed.view(0u, Shape{R, ops::kSwaKvFp8RowBytes}, DataType::U8);
                ops::pack_swa_kv_rows(win_kv_v, packed_v, &comp);
            }
        }

        // Bidirectional sparse_attn_dual over 128 context + 5 draft KV.
        for (int r = 0; r < ws; ++r) {
            RankState& rs = *ranks[static_cast<std::size_t>(r)];
            Stream& comp = rs.device->compute_stream();
            const auto& sw = weights->ranks[static_cast<std::size_t>(r)].stages[su];
            Tensor q4 = rs.q_flat.view(0u, Shape{B, block, n_heads_local, head_dim}, DataType::BF16);
            Tensor topk4 = rs.topk_idxs.view(0u, Shape{B, block, window + block}, DataType::I32);
            Tensor out4 = rs.attn_o.view(0u, Shape{B, block, n_heads_local, head_dim}, DataType::BF16);
            Tensor swa_v;
            if (mode == DsparkKvMode::CompactFp8) {
                const std::size_t stage_off =
                    su * static_cast<std::size_t>(max_bucket) * window * ops::kSwaKvFp8RowBytes;
                swa_v = rs.swa_staging_fp8.view(stage_off, Shape{B, window, ops::kSwaKvFp8RowBytes}, DataType::U8);
            } else {
                const std::size_t stage_off =
                    su * static_cast<std::size_t>(max_bucket) * window * head_dim * sizeof(std::uint16_t);
                swa_v = rs.swa_staging_bf16.view(stage_off, Shape{B, window, head_dim}, DataType::BF16);
            }
            Tensor draft_v = (mode == DsparkKvMode::CompactFp8)
                                 ? rs.draft_kv_packed.view(0u, Shape{B, block, ops::kSwaKvFp8RowBytes}, DataType::U8)
                                 : rs.win_kv.view(0u, Shape{B, block, head_dim}, DataType::BF16);
            ops::sparse_attn_dual(
                q4,
                swa_v,
                draft_v,
                sw.attn_sink,
                topk4,
                window,
                out4,
                swa_enc,
                swa_enc,
                softmax_scale,
                &rs.sparse_ws,
                &comp);
        }

        // Inverse RoPE, wo_a, wo_b.
        for (int r = 0; r < ws; ++r) {
            RankState& rs = *ranks[static_cast<std::size_t>(r)];
            Stream& comp = rs.device->compute_stream();
            const auto& sw = weights->ranks[static_cast<std::size_t>(r)].stages[su];
            Tensor pos_v = rs.positions.view(0u, Shape{R}, DataType::I32);
            Tensor cos_sin_v = rs.cos_sin.view(0u, Shape{R, rope_dim}, DataType::F32);
            Tensor attn_o3 = rs.attn_o.view(0u, Shape{R, n_heads_local, head_dim}, DataType::BF16);
            ops::rope(attn_o3, cos_sin_v, pos_v, attn_o3, true, &comp);
            Tensor attn_grp = rs.attn_o.view(0u, Shape{R, o_groups_local, group_in}, DataType::BF16);
            ops::round_activations(attn_grp, ops::RoundingMode::Fp8E8m0, 32u, attn_grp, &comp);
            Tensor oa = rs.attn_oa.view(0u, Shape{R, o_groups_local, o_lora}, DataType::BF16);
            ops::grouped_linear(attn_grp, sw.wo_a.raw, oa, ops::GroupedLayout::RowFirst, &comp, &rs.linear_ws);
            Tensor oa2d = rs.attn_oa.view(0u, Shape{R, o_groups_local * o_lora}, DataType::BF16);
            if (sw.wo_b.kind == DenseMatrixWeight::Kind::Bf16) {
                ops::round_activations(oa2d, ops::RoundingMode::Fp8E8m0, 32u, oa2d, &comp);
            }
            Tensor attn_partial_v = rs.attn_partial.view(0u, Shape{R, dim}, DataType::BF16);
            detail::run_dense_linear_op(
                oa2d,
                oa2d,
                sw.wo_b,
                attn_partial_v,
                rs.act_fp8_codes,
                rs.act_fp8_scales,
                rs.moe_ws,
                rs.linear_ws,
                comp);
        }

        // Post-attention AR + hc_post + hc_pre + ffn_norm.
        if (ws == 4) {
            for (int r = 0; r < ws; ++r) {
                RankState& rs = *ranks[static_cast<std::size_t>(r)];
                Stream& comp = rs.device->compute_stream();
                const auto& sw = weights->ranks[static_cast<std::size_t>(r)].stages[su];
                Tensor attn_partial_v = rs.attn_partial.view(0u, Shape{R, dim}, DataType::BF16);
                Tensor streams_in = rs.streams_a.view(0u, Shape{R, 4u, dim}, DataType::F32);
                Tensor attn_post_v = rs.attn_post.view(0u, Shape{R, 4u}, DataType::F32);
                Tensor attn_comb_v = rs.attn_comb.view(0u, Shape{R, 4u, 4u}, DataType::F32);
                Tensor attn_pre_v = rs.attn_pre.view(0u, Shape{R, 4u}, DataType::F32);
                Tensor streams_out = rs.streams_b.view(0u, Shape{R, 4u, dim}, DataType::F32);
                Tensor ffn_x_v = rs.ffn_x.view(0u, Shape{R, dim}, DataType::BF16);
                ops::p2p_allreduce_mhc_rmsnorm(
                    *p2p_ctx,
                    r,
                    attn_partial_v,
                    streams_in,
                    attn_post_v,
                    attn_comb_v,
                    attn_pre_v,
                    sw.ffn_norm,
                    streams_out,
                    ffn_x_v,
                    eps,
                    &comp);
            }
        } else {
            for (int r = 0; r < ws; ++r) {
                RankState& rs = *ranks[static_cast<std::size_t>(r)];
                Stream& comp = rs.device->compute_stream();
                const auto& sw = weights->ranks[static_cast<std::size_t>(r)].stages[su];
                Tensor attn_partial_v = rs.attn_partial.view(0u, Shape{R, dim}, DataType::BF16);
                Tensor streams_in = rs.streams_a.view(0u, Shape{R, 4u, dim}, DataType::F32);
                Tensor attn_post_v = rs.attn_post.view(0u, Shape{R, 4u}, DataType::F32);
                Tensor attn_comb_v = rs.attn_comb.view(0u, Shape{R, 4u, 4u}, DataType::F32);
                Tensor attn_pre_v = rs.attn_pre.view(0u, Shape{R, 4u}, DataType::F32);
                Tensor streams_b_v = rs.streams_b.view(0u, Shape{R, 4u, dim}, DataType::F32);
                Tensor hc_pre_v = rs.hc_pre_f32.view(0u, Shape{R, dim}, DataType::F32);
                Tensor ffn_x_v = rs.ffn_x.view(0u, Shape{R, dim}, DataType::BF16);
                ops::hc_post(attn_partial_v, streams_in, attn_post_v, attn_comb_v, streams_b_v, &comp);
                ops::hc_pre(streams_b_v, attn_pre_v, hc_pre_v, &comp);
                ops::rmsnorm(hc_pre_v, sw.ffn_norm, ffn_x_v, eps, &comp);
            }
        }

        // FFN mixes + router + shared/routed experts.
        for (int r = 0; r < ws; ++r) {
            RankState& rs = *ranks[static_cast<std::size_t>(r)];
            Stream& comp = rs.device->compute_stream();
            const auto& sw = weights->ranks[static_cast<std::size_t>(r)].stages[su];
            Tensor streams_post = rs.streams_b.view(0u, Shape{R, 4u, dim}, DataType::F32);
            Tensor mixes_v = rs.hc_mixes.view(0u, Shape{R, 24u}, DataType::F32);
            Tensor ffn_pre_v = rs.ffn_pre.view(0u, Shape{R, 4u}, DataType::F32);
            Tensor ffn_post_v = rs.ffn_post.view(0u, Shape{R, 4u}, DataType::F32);
            Tensor ffn_comb_v = rs.ffn_comb.view(0u, Shape{R, 4u, 4u}, DataType::F32);
            Tensor ffn_x_v = rs.ffn_x.view(0u, Shape{R, dim}, DataType::BF16);
            Tensor picks_v = rs.router_picks.view(0u, Shape{R, top_k}, DataType::I32);
            Tensor weights_v = rs.router_weights.view(0u, Shape{R, top_k}, DataType::F32);
            ops::hc_mixes(streams_post, sw.hc_ffn_fn, mixes_v, eps, &comp);
            ops::hc_split_sinkhorn(
                mixes_v,
                sw.hc_ffn_scale,
                sw.hc_ffn_base,
                ffn_pre_v,
                ffn_post_v,
                ffn_comb_v,
                ops::kHcDefaultSinkhornIters,
                ops::kHcDefaultSinkhornEps,
                &comp);
            ops::router_act(
                ffn_x_v,
                rs.router_gate[su],
                rs.router_bias[su],
                picks_v,
                weights_v,
                ops::RouterActParams{
                    .top_k = dcfg.expert_used_count,
                    .route_scale = dcfg.route_scale,
                    .gate_temp = 1.0f,
                    .norm_eps = eps,
                    .norm_topk_prob = true,
                },
                &comp);

            Tensor shared_gate_v = rs.shared_gate.view(0u, Shape{R, inter_local}, DataType::BF16);
            Tensor shared_up_v = rs.shared_up.view(0u, Shape{R, inter_local}, DataType::BF16);
            Tensor shared_h_v = rs.shared_h.view(0u, Shape{R, inter_local}, DataType::BF16);
            Tensor shared_out_v = rs.shared_out.view(0u, Shape{R, dim}, DataType::BF16);
            const bool need_rnd = sw.shared_w1.kind == DenseMatrixWeight::Kind::Bf16 ||
                                  sw.shared_w3.kind == DenseMatrixWeight::Kind::Bf16;
            Tensor ffn_x_rnd = rs.attn_x_rounded.view(0u, Shape{R, dim}, DataType::BF16);
            if (need_rnd) {
                ops::round_activations(ffn_x_v, ops::RoundingMode::Fp8E8m0, 32u, ffn_x_rnd, &comp);
            }
            Tensor ffn_x_in = need_rnd ? ffn_x_rnd : ffn_x_v;
            auto shared_linear = [&](const Tensor& a_unrounded,
                                     const Tensor& a_bf16,
                                     const DenseMatrixWeight& mw,
                                     Tensor& out) {
                detail::run_dense_linear_op(
                    a_unrounded, a_bf16, mw, out, rs.act_fp8_codes, rs.act_fp8_scales, rs.moe_ws, rs.linear_ws, comp);
            };
            shared_linear(ffn_x_v, ffn_x_in, sw.shared_w1, shared_gate_v);
            shared_linear(ffn_x_v, ffn_x_in, sw.shared_w3, shared_up_v);
            ops::silu_glu(shared_gate_v, shared_up_v, shared_h_v, kMoeSwiGluLimit, nullptr, &comp);
            if (sw.shared_w2.kind == DenseMatrixWeight::Kind::Bf16) {
                ops::round_activations(shared_h_v, ops::RoundingMode::Fp8E8m0, 32u, shared_h_v, &comp);
            }
            shared_linear(shared_h_v, shared_h_v, sw.shared_w2, shared_out_v);

            Tensor routed_out_v = rs.routed_out.view(0u, Shape{R, dim}, DataType::BF16);
            const auto& pool = weights->experts.pools[static_cast<std::size_t>(r)][su];
            if (pool.expert_ids.empty()) {
                amiom::detail::ScopedDevice guard(rs.device->ordinal());
                AMIOM_HIP_CHECK(hipMemsetAsync(routed_out_v.data(), 0, routed_out_v.byte_size(), comp.raw()));
            } else {
                const auto& fmt = weights->experts.stage_formats[su];
                const bool all_mxfp4 = fmt.matrix_dtypes[0] == DataType::MXFP4 &&
                                       fmt.matrix_dtypes[1] == DataType::MXFP4 &&
                                       fmt.matrix_dtypes[2] == DataType::MXFP4;
                if (all_mxfp4) {
                    ops::moe_mxfp4(
                        ffn_x_v,
                        pool.w1,
                        pool.w3,
                        pool.w2,
                        picks_v,
                        weights_v,
                        routed_out_v,
                        rs.moe_ws,
                        ops::MoeMxfp4Params{
                            .swiglu_limit = kMoeSwiGluLimit,
                            .num_experts = pool.expert_ids.size(),
                            .active_tokens = &rs.active_tokens,
                        },
                        &comp);
                } else {
                    ops::moe_ggml(
                        ffn_x_v,
                        pool.w1,
                        pool.w3,
                        pool.w2,
                        picks_v,
                        weights_v,
                        routed_out_v,
                        rs.moe_ws,
                        ops::MoeGgmlParams{
                            .swiglu_limit = kMoeSwiGluLimit,
                            .num_experts = pool.expert_ids.size(),
                            .active_tokens = &rs.active_tokens,
                        },
                        &comp);
                }
            }
            Tensor ffn_partial_v = rs.ffn_partial.view(0u, Shape{R, dim}, DataType::BF16);
            ops::add(shared_out_v, routed_out_v, ffn_partial_v, &comp);
        }

        // Stage transition or final collapse input.
        if (s + 1 < dcfg.num_stages) {
            const auto next_su = su + 1u;
            if (ws == 4) {
                for (int r = 0; r < ws; ++r) {
                    RankState& rs = *ranks[static_cast<std::size_t>(r)];
                    Stream& comp = rs.device->compute_stream();
                    const auto& sw_next = weights->ranks[static_cast<std::size_t>(r)].stages[next_su];
                    Tensor ffn_partial_v = rs.ffn_partial.view(0u, Shape{R, dim}, DataType::BF16);
                    Tensor streams_post = rs.streams_b.view(0u, Shape{R, 4u, dim}, DataType::F32);
                    Tensor ffn_post_v = rs.ffn_post.view(0u, Shape{R, 4u}, DataType::F32);
                    Tensor ffn_comb_v = rs.ffn_comb.view(0u, Shape{R, 4u, 4u}, DataType::F32);
                    Tensor ffn_pre_v = rs.ffn_pre.view(0u, Shape{R, 4u}, DataType::F32);
                    Tensor streams_next = rs.streams_a.view(0u, Shape{R, 4u, dim}, DataType::F32);
                    Tensor attn_x_next = rs.attn_x.view(0u, Shape{R, dim}, DataType::BF16);
                    ops::p2p_allreduce_mhc_rmsnorm(
                        *p2p_ctx,
                        r,
                        ffn_partial_v,
                        streams_post,
                        ffn_post_v,
                        ffn_comb_v,
                        ffn_pre_v,
                        sw_next.attn_norm,
                        streams_next,
                        attn_x_next,
                        eps,
                        &comp);
                }
            } else {
                for (int r = 0; r < ws; ++r) {
                    RankState& rs = *ranks[static_cast<std::size_t>(r)];
                    Stream& comp = rs.device->compute_stream();
                    const auto& sw_next = weights->ranks[static_cast<std::size_t>(r)].stages[next_su];
                    Tensor ffn_partial_v = rs.ffn_partial.view(0u, Shape{R, dim}, DataType::BF16);
                    Tensor streams_post = rs.streams_b.view(0u, Shape{R, 4u, dim}, DataType::F32);
                    Tensor ffn_post_v = rs.ffn_post.view(0u, Shape{R, 4u}, DataType::F32);
                    Tensor ffn_comb_v = rs.ffn_comb.view(0u, Shape{R, 4u, 4u}, DataType::F32);
                    Tensor ffn_pre_v = rs.ffn_pre.view(0u, Shape{R, 4u}, DataType::F32);
                    Tensor streams_next = rs.streams_a.view(0u, Shape{R, 4u, dim}, DataType::F32);
                    Tensor hc_pre_v = rs.hc_pre_f32.view(0u, Shape{R, dim}, DataType::F32);
                    Tensor attn_x_next = rs.attn_x.view(0u, Shape{R, dim}, DataType::BF16);
                    ops::hc_post(ffn_partial_v, streams_post, ffn_post_v, ffn_comb_v, streams_next, &comp);
                    ops::hc_pre(streams_next, ffn_pre_v, hc_pre_v, &comp);
                    ops::rmsnorm(hc_pre_v, sw_next.attn_norm, attn_x_next, eps, &comp);
                }
            }
            if (debug != nullptr && debug->on_point) {
                RankState& rs0 = *ranks[0];
                const std::string point = "stage." + std::to_string(s) + ".out";
                Tensor out_streams = rs0.streams_a.view(0u, Shape{R, 4u, dim}, DataType::F32);
                fire_debug_tensor(debug, point, *rs0.device, out_streams);
            }
        } else {
            // mtp.2 final: plain AR + hc_post + hc_pre(final_streams, ffn_pre) = h_pre_norm (F32).
            for (int r = 0; r < ws; ++r) {
                if (ws == 4) {
                    RankState& rs = *ranks[static_cast<std::size_t>(r)];
                    Stream& comp = rs.device->compute_stream();
                    Tensor ffn_partial_v = rs.ffn_partial.view(0u, Shape{R, dim}, DataType::BF16);
                    Tensor ar_v = rs.ar_buf.view(0u, Shape{R, dim}, DataType::BF16);
                    ops::p2p_allreduce(*p2p_ctx, r, ffn_partial_v, ar_v, &comp);
                }
            }
            for (int r = 0; r < ws; ++r) {
                RankState& rs = *ranks[static_cast<std::size_t>(r)];
                Stream& comp = rs.device->compute_stream();
                Tensor ffn_red = (ws == 4) ? rs.ar_buf.view(0u, Shape{R, dim}, DataType::BF16)
                                           : rs.ffn_partial.view(0u, Shape{R, dim}, DataType::BF16);
                Tensor streams_post = rs.streams_b.view(0u, Shape{R, 4u, dim}, DataType::F32);
                Tensor ffn_post_v = rs.ffn_post.view(0u, Shape{R, 4u}, DataType::F32);
                Tensor ffn_comb_v = rs.ffn_comb.view(0u, Shape{R, 4u, 4u}, DataType::F32);
                Tensor streams_final = rs.streams_a.view(0u, Shape{R, 4u, dim}, DataType::F32);
                ops::hc_post(ffn_red, streams_post, ffn_post_v, ffn_comb_v, streams_final, &comp);
            }
            if (debug != nullptr && debug->on_point) {
                RankState& rs0 = *ranks[0];
                Tensor out_streams = rs0.streams_a.view(0u, Shape{R, 4u, dim}, DataType::F32);
                fire_debug_tensor(debug, "stage.2.out", *rs0.device, out_streams);
            }
            for (int r = 0; r < ws; ++r) {
                RankState& rs = *ranks[static_cast<std::size_t>(r)];
                Stream& comp = rs.device->compute_stream();
                Tensor streams_final = rs.streams_a.view(0u, Shape{R, 4u, dim}, DataType::F32);
                Tensor ffn_pre_v = rs.ffn_pre.view(0u, Shape{R, 4u}, DataType::F32);
                Tensor h_pre_v = rs.h_pre_norm_session.view(0u, Shape{R, dim}, DataType::F32);
                ops::hc_pre(streams_final, ffn_pre_v, h_pre_v, &comp);
            }
        }
    }

    // Collapse permutation session-major -> step-major, output_norm, single LM head.
    for (int r = 0; r < ws; ++r) {
        RankState& rs = *ranks[static_cast<std::size_t>(r)];
        Stream& comp = rs.device->compute_stream();
        Tensor src = rs.h_pre_norm_session.view(0u, Shape{R, dim}, DataType::F32);
        Tensor ids = rs.collapse_row_ids.view(0u, Shape{R}, DataType::I32);
        Tensor dst = rs.h_pre_norm_step.view(0u, Shape{R, dim}, DataType::F32);
        ops::row_write(src, ids, dst, 0, &comp);
    }
    if (debug != nullptr && debug->on_point) {
        RankState& rs0 = *ranks[0];
        Tensor hp = rs0.h_pre_norm_step.view(0u, Shape{block, B, dim}, DataType::F32);
        fire_debug_tensor(debug, "h_pre_norm", *rs0.device, hp);
    }
    for (int r = 0; r < ws; ++r) {
        RankState& rs = *ranks[static_cast<std::size_t>(r)];
        Stream& comp = rs.device->compute_stream();
        Tensor hp = rs.h_pre_norm_step.view(0u, Shape{R, dim}, DataType::F32);
        Tensor nh = rs.normed_hidden.view(0u, Shape{R, dim}, DataType::BF16);
        ops::rmsnorm(hp, weights->ranks[static_cast<std::size_t>(r)].output_norm, nh, eps, &comp);
        lm_inputs[static_cast<std::size_t>(r)] = nh;
    }
    if (debug != nullptr && debug->on_point) {
        RankState& rs0 = *ranks[0];
        Tensor nh0 = rs0.normed_hidden.view(0u, Shape{R, dim}, DataType::BF16);
        fire_debug_tensor(debug, "lm_head", *rs0.device, nh0);
    }
    HeadOutputs head_out{};
    head_out.logit_start_row = 0u;
    head_out.logit_row_count = 0u;
    head_out.argmax_ids_host = nullptr;
    head_out.logits_rank0 = nullptr;
    head_out.compute_argmax = false;
    backbone->lm_head_forward(std::span<const Tensor>{lm_inputs.data(), static_cast<std::size_t>(ws)}, head_out, bufs);
    if (debug != nullptr && debug->on_point) {
        for (int r = 0; r < ws; ++r) {
            RankState& rs = *ranks[static_cast<std::size_t>(r)];
            const Tensor& logits_local = st.ranks[static_cast<std::size_t>(r)].logits_local;
            Tensor tap = logits_local.view(0u, Shape{block, B, vocab_local}, DataType::BF16);
            const std::string point = "base_logits.r" + std::to_string(r);
            fire_debug_tensor(debug, point, *rs.device, tap);
        }
    }
}

void DsparkDrafter::Impl::dispatch_forward_graphs(BackboneStepBuffers& bufs, int bucket_sessions, DsparkKvMode mode) {
    const DsparkGraphKey key{bucket_sessions, mode, static_cast<const void*>(bufs.state.get())};
    auto it = graphs.find(key);
    if (it == graphs.end()) {
        std::vector<Graph> per_rank;
        per_rank.reserve(static_cast<std::size_t>(ws));
        for (int r = 0; r < ws; ++r) {
            per_rank.emplace_back(*ranks[static_cast<std::size_t>(r)]->device);
        }
        GraphCaptureAbortGuard guard{.graphs = &per_rank, .committed = false};
        for (int r = 0; r < ws; ++r) {
            per_rank[static_cast<std::size_t>(r)].begin_capture(
                ranks[static_cast<std::size_t>(r)]->device->compute_stream());
        }
        exec_forward(bufs, bucket_sessions, mode, nullptr);
        for (int r = 0; r < ws; ++r) {
            per_rank[static_cast<std::size_t>(r)].end_capture(
                ranks[static_cast<std::size_t>(r)]->device->compute_stream());
        }
        guard.committed = true;
        it = graphs.emplace(key, std::move(per_rank)).first;
    }
    for (int r = 0; r < ws; ++r) {
        it->second[static_cast<std::size_t>(r)].replay(ranks[static_cast<std::size_t>(r)]->device->compute_stream());
    }
}

void DsparkDrafter::Impl::exec_markov(
    BackboneStepBuffers& bufs,
    int active_sessions,
    int bucket_sessions,
    std::span<const DsparkDraftRequest> requests,
    std::span<DsparkDraftResult> results_out,
    const DsparkDebugTapHook* debug) {
    BackboneStepBuffers::State& st = *bufs.state;
    const auto B = static_cast<std::size_t>(active_sessions);
    const auto Bb = static_cast<std::size_t>(bucket_sessions);

    for (std::size_t b = 0; b < Bb; ++b) {
        prev_tok_host[b] = (b < B) ? requests[b].anchor_token : 0;
    }

    for (std::size_t step = 0; step < block; ++step) {
        // 1. Gather w1 rows from device markov_w1 via D2D row-view copies.
        for (int r = 0; r < ws; ++r) {
            RankState& rs = *ranks[static_cast<std::size_t>(r)];
            Stream& comp = rs.device->compute_stream();
            const Tensor& markov_w1 = weights->ranks[static_cast<std::size_t>(r)].markov_w1;
            for (std::size_t b = 0; b < Bb; ++b) {
                const auto tok = static_cast<std::size_t>(prev_tok_host[b]);
                Tensor src =
                    markov_w1.view(tok * markov_rank * sizeof(std::uint16_t), Shape{markov_rank}, DataType::BF16);
                Tensor dst =
                    rs.w1_bf16.view(b * markov_rank * sizeof(std::uint16_t), Shape{markov_rank}, DataType::BF16);
                copy_peer(src, dst, comp);
            }
        }

        // 2. Widen w1 and base logits, compute correction and Markov logits per rank.
        for (int r = 0; r < ws; ++r) {
            RankState& rs = *ranks[static_cast<std::size_t>(r)];
            Stream& comp = rs.device->compute_stream();
            const auto& rw = weights->ranks[static_cast<std::size_t>(r)];
            const Tensor& logits_local = st.ranks[static_cast<std::size_t>(r)].logits_local;

            Tensor w1_bf16_v = rs.w1_bf16.view(0u, Shape{Bb, markov_rank}, DataType::BF16);
            Tensor w1_exp = rs.w1_f32_expand.view(0u, Shape{Bb, 4u, markov_rank}, DataType::F32);
            Tensor w1_f32_v = rs.w1_f32.view(0u, Shape{Bb, markov_rank}, DataType::F32);
            ops::stream_expand(w1_bf16_v, w1_exp, &comp);
            ops::stream_mean(w1_exp, w1_f32_v, &comp);

            const std::size_t base_row_off = step * Bb * vocab_local * sizeof(std::uint16_t);
            Tensor base_slice = logits_local.view(base_row_off, Shape{Bb, vocab_local}, DataType::BF16);
            Tensor base_exp = rs.base_f32_expand.view(0u, Shape{Bb, 4u, vocab_local}, DataType::F32);
            Tensor base_f32_v = rs.base_f32.view(0u, Shape{Bb, vocab_local}, DataType::F32);
            ops::stream_expand(base_slice, base_exp, &comp);
            ops::stream_mean(base_exp, base_f32_v, &comp);

            Tensor corr_v = rs.markov_corr.view(0u, Shape{Bb, vocab_local}, DataType::F32);
            if (rw.markov_w2_shard.kind == DenseMatrixWeight::Kind::Bf16) {
                Tensor w2_f32 = rs.markov_w2_f32.view(0u, Shape{vocab_local, markov_rank}, DataType::F32);
                ops::linear(w1_f32_v, w2_f32, corr_v, &comp, &rs.linear_ws);
            } else {
                ops::quant_gemm(w1_bf16_v, rw.markov_w2_shard.raw, corr_v, &rs.moe_ws, &comp);
            }
            Tensor markov_v = rs.markov_logits.view(0u, Shape{Bb, vocab_local}, DataType::F32);
            ops::add(base_f32_v, corr_v, markov_v, &comp);

            if (debug != nullptr && debug->on_point) {
                const std::string point = "markov.logits.step" + std::to_string(step) + ".r" + std::to_string(r);
                fire_debug_tensor(debug, point, *rs.device, markov_v);
            }
        }

        // 3. Confidence logits on rank 0 (pre-output_norm hidden + w1).
        {
            RankState& rs = *ranks[0];
            Stream& comp = rs.device->compute_stream();
            const auto& rw = weights->ranks[0];
            const std::size_t hp_off = step * Bb * dim * sizeof(float);
            Tensor h_step = rs.h_pre_norm_step.view(hp_off, Shape{Bb, dim}, DataType::F32);
            Tensor conf_first = rw.conf_proj.view(0u, Shape{1u, dim}, DataType::F32);
            Tensor conf_second = rw.conf_proj.view(dim * sizeof(float), Shape{1u, markov_rank}, DataType::F32);
            Tensor w1_f32_v = rs.w1_f32.view(0u, Shape{Bb, markov_rank}, DataType::F32);
            Tensor ca = rs.conf_a.view(0u, Shape{Bb, 1u}, DataType::F32);
            Tensor cb = rs.conf_b.view(0u, Shape{Bb, 1u}, DataType::F32);
            Tensor cc = rs.conf_logits.view(0u, Shape{Bb, 1u}, DataType::F32);
            ops::linear(h_step, conf_first, ca, &comp, &rs.linear_ws);
            ops::linear(w1_f32_v, conf_second, cb, &comp, &rs.linear_ws);
            ops::add(ca, cb, cc, &comp);
            if (debug != nullptr && debug->on_point) {
                Tensor tap = rs.conf_logits.view(0u, Shape{Bb}, DataType::F32);
                const std::string point = "conf.logits.step" + std::to_string(step);
                fire_debug_tensor(debug, point, *rs.device, tap);
            }
            Stream& xfer = rs.device->transfer_stream();
            rs.d2h_ready_event->record(comp);
            rs.d2h_ready_event->wait(xfer);
            copy_to_host(
                xfer,
                rs.conf_logits.view(0u, Shape{Bb}, DataType::F32),
                std::as_writable_bytes(std::span<float>{pinned_conf.data(), Bb}),
                true);
            for (std::size_t b = 0; b < B; ++b) {
                results_out[b].conf_logits[step] = pinned_conf.data()[b];
            }
        }

        // 4. Local top-2 extraction per rank and Event-fenced D2H of ids + F32 values.
        for (int r = 0; r < ws; ++r) {
            RankState& rs = *ranks[static_cast<std::size_t>(r)];
            Stream& comp = rs.device->compute_stream();
            Stream& xfer = rs.device->transfer_stream();
            Tensor markov_v = rs.markov_logits.view(0u, Shape{Bb, vocab_local}, DataType::F32);
            Tensor ids_v = rs.top2_ids.view(0u, Shape{Bb, 2u}, DataType::I32);
            ops::index_topk(markov_v, ids_v, ops::TopkOptions{}, &rs.topk_ws, &comp);

            rs.d2h_ready_event->record(comp);
            rs.d2h_ready_event->wait(xfer);
            copy_to_host(
                xfer,
                ids_v,
                std::as_writable_bytes(
                    std::span<std::int32_t>{pinned_top2_ids[static_cast<std::size_t>(r)].data(), Bb * 2u}),
                true);

            // Gather the selected scalar F32 values into contiguous [Bb, 2] on compute, then one D2H.
            for (std::size_t b = 0; b < B; ++b) {
                for (std::size_t j = 0; j < 2u; ++j) {
                    const std::int32_t lid = pinned_top2_ids[static_cast<std::size_t>(r)].data()[b * 2u + j];
                    if (lid < 0 || static_cast<std::size_t>(lid) >= vocab_local) {
                        throw std::runtime_error(
                            std::string(kDrafterPrefix) + "index_topk returned out-of-range local id " +
                            std::to_string(lid));
                    }
                    Tensor src = rs.markov_logits.view(
                        (b * vocab_local + static_cast<std::size_t>(lid)) * sizeof(float), Shape{1u}, DataType::F32);
                    Tensor dst = rs.top2_vals.view((b * 2u + j) * sizeof(float), Shape{1u}, DataType::F32);
                    copy_peer(src, dst, comp);
                }
            }
            rs.d2h_ready_event->record(comp);
            rs.d2h_ready_event->wait(xfer);
            copy_to_host(
                xfer,
                rs.top2_vals.view(0u, Shape{Bb * 2u}, DataType::F32),
                std::as_writable_bytes(std::span<float>{pinned_top2_vals[static_cast<std::size_t>(r)].data(), Bb * 2u}),
                true);
        }

        // 5. Host 4-rank top-2/argmax merge (lowest-ID tie-break), update prev_tok.
        for (std::size_t b = 0; b < B; ++b) {
            for (int r = 0; r < ws; ++r) {
                const auto ru = static_cast<std::size_t>(r);
                merge_ids[ru] = {
                    pinned_top2_ids[ru].data()[b * 2u + 0u],
                    pinned_top2_ids[ru].data()[b * 2u + 1u],
                };
                merge_vals[ru] = {
                    pinned_top2_vals[ru].data()[b * 2u + 0u],
                    pinned_top2_vals[ru].data()[b * 2u + 1u],
                };
            }
            const detail::DsparkTop2Result top2 = detail::merge_sharded_top2_host(merge_offsets, merge_ids, merge_vals);
            results_out[b].tokens[step] = top2.top1_id;
            results_out[b].top2_margins[step] = top2.margin;
            prev_tok_host[b] = top2.top1_id;
        }
    }
}

void DsparkDrafter::Impl::draft_batch_impl(
    DsparkRingPool& rings,
    BackboneStepBuffers& backbone_bufs,
    std::span<const DsparkDraftRequest> requests,
    std::span<DsparkDraftResult> results_out,
    const DsparkDebugTapHook* debug) {
    detail::validate_dspark_draft_batch(cfg, dcfg, embed->vocab_size(), requests, results_out);
    const detail::DsparkBatchPlan plan =
        detail::plan_dspark_batch(cfg, static_cast<int>(requests.size()), dcfg.block_size, cfg.poison_pad_rows);
    validate_rings(rings, requests);
    validate_backbone_bufs(backbone_bufs, static_cast<std::size_t>(plan.bucket_rows));

    const auto B = static_cast<std::size_t>(plan.active_sessions);
    const auto Bb = static_cast<std::size_t>(plan.bucket_sessions);
    const auto R = static_cast<std::size_t>(plan.bucket_rows);
    const auto active_rows = static_cast<std::size_t>(plan.active_rows);
    const auto mode = rings.mode();

    // Host staging must be idle before this call rewrites the pinned buffers.
    wait_meta_idle();

    // Build host staging payloads in persistent buffers.
    detail::fill_dspark_token_rows(dcfg, requests, plan, std::span<std::int32_t>{token_ids_host.data(), R});
    embed->gather_bf16(
        std::span<const std::int32_t>{token_ids_host.data(), active_rows},
        std::span<std::uint16_t>{pinned_embed.data(), active_rows * dim});
    if (R > active_rows) {
        const std::size_t fill = plan.poison_active ? static_cast<std::size_t>(detail::kPoisonBf16Bits) : 0u;
        std::fill_n(pinned_embed.data() + active_rows * dim, (R - active_rows) * dim, static_cast<std::uint16_t>(fill));
    }

    detail::fill_dspark_position_rows(plan, std::span<std::int32_t>{pinned_positions.data(), R});
    detail::fill_dspark_rope_rows(
        requests, plan, static_cast<int>(rope_dim), std::span<float>{pinned_cos_sin.data(), R * rope_dim});

    for (std::size_t b = 0; b < B; ++b) {
        cursors_host[b] = rings.cursor(requests[b].session_id);
    }
    detail::fill_dspark_topk_rows(
        std::span<const DsparkSessionCursor>{cursors_host.data(), B},
        plan.active_sessions,
        plan.bucket_sessions,
        dcfg.window_size,
        dcfg.block_size,
        std::span<std::int32_t>{pinned_topk_idxs.data(), R * (window + block)});

    for (std::size_t i = 0; i < R; ++i) {
        const std::size_t b = i / block;
        const std::size_t j = i % block;
        collapse_row_ids_host[i] = static_cast<std::int32_t>(j * Bb + b);
    }
    std::copy(
        collapse_row_ids_host.begin(),
        collapse_row_ids_host.begin() + static_cast<std::ptrdiff_t>(R),
        pinned_collapse_row_ids.data());

    pinned_active_tokens.data()[0] = static_cast<std::int32_t>(active_rows);

    // H2D metadata + optional pad poison on transfer stream, fenced to compute stream.
    for (int r = 0; r < ws; ++r) {
        RankState& rs = *ranks[static_cast<std::size_t>(r)];
        Stream& xfer = rs.device->transfer_stream();
        Stream& comp = rs.device->compute_stream();
        if (step_in_flight) {
            rs.step_done_event->wait(xfer);
        }
        Tensor embed_dst = rs.embed_bf16.view(0u, Shape{R, dim}, DataType::BF16);
        Tensor pos_dst = rs.positions.view(0u, Shape{R}, DataType::I32);
        Tensor cs_dst = rs.cos_sin.view(0u, Shape{R, rope_dim}, DataType::F32);
        Tensor topk_dst = rs.topk_idxs.view(0u, Shape{R, window + block}, DataType::I32);
        Tensor collapse_dst = rs.collapse_row_ids.view(0u, Shape{R}, DataType::I32);
        copy_to_device(xfer, pinned_embed.bytes(R * dim), embed_dst);
        copy_to_device(xfer, pinned_positions.bytes(R), pos_dst);
        copy_to_device(xfer, pinned_cos_sin.bytes(R * rope_dim), cs_dst);
        copy_to_device(xfer, pinned_topk_idxs.bytes(R * (window + block)), topk_dst);
        copy_to_device(xfer, pinned_collapse_row_ids.bytes(R), collapse_dst);
        copy_to_device(xfer, pinned_active_tokens.bytes(1u), rs.active_tokens);
        if (plan.poison_active) {
            poison_pad_rows_on_transfer(rs, xfer, active_rows, R);
        }
        rs.meta_ready_event->record(xfer);
        rs.meta_done_event->record(xfer);
        rs.meta_ready_event->wait(comp);
    }
    meta_in_flight = true;

    // Ring -> batch staging D2D copies on compute stream before forward/replay.
    for (int r = 0; r < ws; ++r) {
        RankState& rs = *ranks[static_cast<std::size_t>(r)];
        Stream& comp = rs.device->compute_stream();
        for (int s = 0; s < dcfg.num_stages; ++s) {
            for (std::size_t b = 0; b < B; ++b) {
                const Tensor session_view = rings.session_ring_view(r, s, requests[b].session_id);
                const DataType ring_dt = session_view.dtype();
                const std::size_t row_width = session_view.shape()[1];
                const std::size_t row_bytes = row_width * dtype_info(ring_dt).block_bytes;
                const Tensor src = session_view.view(0u, Shape{window, row_width}, ring_dt);
                const std::size_t stage_base =
                    static_cast<std::size_t>(s) * static_cast<std::size_t>(max_bucket) * window * row_bytes;
                Tensor dst;
                if (mode == DsparkKvMode::CompactFp8) {
                    dst = rs.swa_staging_fp8.view(
                        stage_base + b * window * row_bytes, Shape{window, row_width}, DataType::U8);
                } else {
                    dst = rs.swa_staging_bf16.view(
                        stage_base + b * window * row_bytes, Shape{window, row_width}, DataType::BF16);
                }
                copy_peer(src, dst, comp);
            }
        }
    }

    const bool use_graphs = cfg.enable_graphs && !(debug != nullptr && debug->on_point);
    if (use_graphs) {
        dispatch_forward_graphs(backbone_bufs, plan.bucket_sessions, mode);
    } else {
        exec_forward(backbone_bufs, plan.bucket_sessions, mode, debug);
    }
    exec_markov(backbone_bufs, plan.active_sessions, plan.bucket_sessions, requests, results_out, debug);

    for (int r = 0; r < ws; ++r) {
        RankState& rs = *ranks[static_cast<std::size_t>(r)];
        rs.step_done_event->record(rs.device->compute_stream());
    }
    step_in_flight = true;
}

DsparkDrafter::DsparkDrafter(
    const DsparkWeights& weights,
    const TokenEmbedding& embed,
    Backbone& backbone,
    std::vector<Device*> devices,
    const DsparkDraftConfig& cfg) :
    impl_(std::make_unique<Impl>()) {
    impl_->init(weights, embed, backbone, std::move(devices), cfg);
}

DsparkDrafter::~DsparkDrafter() = default;
DsparkDrafter::DsparkDrafter(DsparkDrafter&&) noexcept = default;
DsparkDrafter& DsparkDrafter::operator=(DsparkDrafter&&) noexcept = default;

void DsparkDrafter::draft_batch(
    DsparkRingPool& rings,
    BackboneStepBuffers& backbone_bufs,
    std::span<const DsparkDraftRequest> requests,
    std::span<DsparkDraftResult> results_out,
    const DsparkDebugTapHook* debug) {
    if (!impl_) {
        throw std::logic_error("DsparkDrafter::draft_batch: moved-from drafter");
    }
    impl_->draft_batch_impl(rings, backbone_bufs, requests, results_out, debug);
}

DsparkDraftResult DsparkDrafter::draft_block(
    DsparkRingPool& rings,
    BackboneStepBuffers& backbone_bufs,
    const DsparkDraftRequest& req,
    const DsparkDebugTapHook* debug) {
    std::array<DsparkDraftRequest, 1> reqs{req};
    std::array<DsparkDraftResult, 1> results{};
    draft_batch(
        rings,
        backbone_bufs,
        std::span<const DsparkDraftRequest>{reqs.data(), 1u},
        std::span<DsparkDraftResult>{results.data(), 1u},
        debug);
    return results[0];
}

std::size_t DsparkDrafter::workspace_bytes(int rank) const {
    if (!impl_) {
        throw std::logic_error("DsparkDrafter::workspace_bytes: moved-from drafter");
    }
    if (rank < 0 || rank >= static_cast<int>(impl_->ranks.size())) {
        throw std::out_of_range("DsparkDrafter::workspace_bytes: rank out of range");
    }
    return impl_->ranks[static_cast<std::size_t>(rank)]->total_bytes;
}

int DsparkDrafter::world_size() const { return impl_ ? impl_->ws : 0; }

const DsparkDraftConfig& DsparkDrafter::config() const {
    if (!impl_) {
        throw std::logic_error("DsparkDrafter::config: moved-from drafter");
    }
    return impl_->cfg;
}

}  // namespace amiom::model
