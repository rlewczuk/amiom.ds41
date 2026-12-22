// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "amiom/model/graph_runner.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/model/layer_table.hpp"
#include "amiom/model/step_state.hpp"
#include "models/deepseek/backbone.hpp"

namespace amiom::model::detail {

inline constexpr std::uint16_t kPoisonBf16Bits = 0x7FC1u;
inline constexpr std::uint32_t kPoisonF32Bits = 0x7FA00001u;
inline constexpr std::int32_t kSkipRowSentinel = -1;
inline constexpr std::int32_t kPoisonIdSentinel = std::numeric_limits<std::int32_t>::min();
inline constexpr std::size_t kMinCompColsBucket = 256u;

struct StepMetadataStagingView {
    std::span<std::int32_t> active_tokens;       // [>= 1]
    std::span<std::int32_t> positions;           // [>= R]
    std::span<std::int32_t> group_pos2;          // [>= R]
    std::span<std::int32_t> swa_write_rows;      // [>= R]
    std::span<std::int32_t> comp_write_rows1;    // [>= R]
    std::span<std::int32_t> comp_write_rows2;    // [>= R]
    std::span<std::int32_t> partner_batch_row;   // [>= R]
    std::span<std::int32_t> partner_state_slot;  // [>= R]
    std::span<std::int32_t> write_state_slot;    // [>= R]
    std::span<std::int32_t> window_idxs;         // [>= R * W]
    std::span<std::int32_t> k_len1;              // [>= R]
    std::span<std::int32_t> k_len2;              // [>= R]
    std::span<std::int32_t> k_start1;            // [>= R]
    std::span<std::int32_t> k_start2;            // [>= R]
    std::span<float> identity_pre_mix;           // [>= R * hc_mult]
};

struct PadRowPoisonPlan {
    int live_rows = 0;
    int bucket_rows = 0;
    int pad_start_row = 0;
    int pad_row_count = 0;
    bool active = false;
};

struct EmbedExpandKey {
    int bucket_rows = 0;
    bool operator==(const EmbedExpandKey&) const noexcept = default;
};

struct SegmentAPreEngramKey {
    int layer = 0;
    int bucket_rows = 0;
    bool kv_only_for_ced = false;
    bool operator==(const SegmentAPreEngramKey&) const noexcept = default;
};

struct SegmentABodyKey {
    int layer = 0;
    int bucket_rows = 0;
    KvMode kv_mode = KvMode::CompactFp4Fp8;
    const void* swa_data = nullptr;
    const void* comp_data = nullptr;
    const void* index_k_data = nullptr;
    bool kv_only_for_ced = false;
    bool tap_enabled = false;
    const void* tap_dst_data = nullptr;
    std::uint32_t tap_start_row = 0;
    std::uint32_t tap_row_count = 0;
    std::uint32_t tap_dst_row = 0;
    std::size_t comp_cols_bucket = 0;
    bool use_chunk_ring = false;
    std::uint64_t swa_copy_sig = 0;
    std::uint64_t indexer_tiles_sig = 0;
    bool operator==(const SegmentABodyKey&) const noexcept = default;
};

struct SegmentBKey {
    int layer = 0;
    int bucket_rows = 0;
    bool cold_present = false;
    bool cold_per_rank = false;
    bool operator==(const SegmentBKey&) const noexcept = default;
};

struct SegmentHKey {
    int bucket_rows = 0;
    std::uint32_t logit_start_row = 0;
    std::uint32_t logit_row_count = 0;
    bool compute_argmax = true;
    bool operator==(const SegmentHKey&) const noexcept = default;
};

struct EmbedExpandKeyHash {
    [[nodiscard]] std::size_t operator()(const EmbedExpandKey& k) const noexcept;
};
struct SegmentAPreEngramKeyHash {
    [[nodiscard]] std::size_t operator()(const SegmentAPreEngramKey& k) const noexcept;
};
struct SegmentABodyKeyHash {
    [[nodiscard]] std::size_t operator()(const SegmentABodyKey& k) const noexcept;
};
struct SegmentBKeyHash {
    [[nodiscard]] std::size_t operator()(const SegmentBKey& k) const noexcept;
};
struct SegmentHKeyHash {
    [[nodiscard]] std::size_t operator()(const SegmentHKey& k) const noexcept;
};

// Pure-host planning, validation, metadata packing, and sentinel seams (all called by GraphRunner).
void validate_bucket_config(const GraphBucketConfig& cfg);

[[nodiscard]] int select_bucket(std::span<const std::int32_t> buckets, int live_rows);

[[nodiscard]] std::size_t bucket_comp_cols(
    std::size_t raw_max_cols, std::size_t max_cap, std::size_t min_bucket = kMinCompColsBucket);

[[nodiscard]] HostStepMetadata pack_step_metadata_into(
    const LayerTable& table,
    const StepInputs& inputs,
    int bucket_rows,
    std::size_t hc_mult,
    std::size_t indexer_tile_rows,
    bool poison_pad_rows,
    const StepMetadataStagingView& out);

[[nodiscard]] bool detect_cold_present(
    int active_rows,
    int top_k,
    std::span<const std::int32_t> picks_host,
    std::span<const std::span<const std::int32_t>> local_hot_ids_per_rank);

[[nodiscard]] PadRowPoisonPlan plan_pad_row_poison(int live_rows, int bucket_rows, bool poison_enabled);

[[nodiscard]] std::uint64_t hash_swa_copy_spans(
    std::span<const SwaRingCopySpan> copy_in, std::span<const SwaRingCopySpan> copy_out) noexcept;

[[nodiscard]] std::uint64_t hash_indexer_tiles(std::span<const IndexerTile> tiles) noexcept;

}  // namespace amiom::model::detail
