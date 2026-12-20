// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/graph_runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "amiom/error.hpp"
#include "amiom/event.hpp"
#include "amiom/graph.hpp"
#include "amiom/ops/stream_mean.hpp"
#include "models/deepseek/backbone.hpp"
#include "models/deepseek/ced_prefill.hpp"
#include "models/deepseek/layer_exec.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::model::detail {

namespace {

inline void hash_combine(std::size_t& seed, std::uint64_t val) noexcept {
    val += 0x9e3779b97f4a7c15ULL;
    val = (val ^ (val >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    val = (val ^ (val >> 27u)) * 0x94d049bb133111ebULL;
    val = val ^ (val >> 31u);
    seed ^= static_cast<std::size_t>(val) + 0x9e3779b97f4a7c15ULL + (seed << 6u) + (seed >> 2u);
}

void validate_ascending_positive_buckets(std::span<const std::int32_t> buckets, const char* name) {
    if (buckets.empty()) {
        throw std::invalid_argument(std::string("GraphRunner: ") + name + " must be non-empty");
    }
    std::int32_t prev = 0;
    for (std::size_t i = 0u; i < buckets.size(); ++i) {
        const std::int32_t b = buckets[i];
        if (b <= 0) {
            throw std::invalid_argument(
                std::string("GraphRunner: ") + name + "[" + std::to_string(i) + "] must be positive, got " +
                std::to_string(b));
        }
        if (i > 0u && b <= prev) {
            throw std::invalid_argument(
                std::string("GraphRunner: ") + name + " must be strictly ascending (" + std::to_string(prev) +
                " followed by " + std::to_string(b) + ")");
        }
        prev = b;
    }
}

}  // namespace

std::size_t EmbedExpandKeyHash::operator()(const EmbedExpandKey& k) const noexcept {
    std::size_t h = 0u;
    hash_combine(h, static_cast<std::uint64_t>(k.bucket_rows));
    return h;
}

std::size_t SegmentAPreEngramKeyHash::operator()(const SegmentAPreEngramKey& k) const noexcept {
    std::size_t h = 0u;
    hash_combine(h, static_cast<std::uint64_t>(k.layer));
    hash_combine(h, static_cast<std::uint64_t>(k.bucket_rows));
    hash_combine(h, k.kv_only_for_ced ? 1ULL : 0ULL);
    return h;
}

std::size_t SegmentABodyKeyHash::operator()(const SegmentABodyKey& k) const noexcept {
    std::size_t h = 0u;
    hash_combine(h, static_cast<std::uint64_t>(k.layer));
    hash_combine(h, static_cast<std::uint64_t>(k.bucket_rows));
    hash_combine(h, static_cast<std::uint64_t>(k.kv_mode));
    hash_combine(h, reinterpret_cast<std::uintptr_t>(k.swa_data));
    hash_combine(h, reinterpret_cast<std::uintptr_t>(k.comp_data));
    hash_combine(h, reinterpret_cast<std::uintptr_t>(k.index_k_data));
    hash_combine(h, k.kv_only_for_ced ? 1ULL : 0ULL);
    hash_combine(h, k.tap_enabled ? 1ULL : 0ULL);
    hash_combine(h, reinterpret_cast<std::uintptr_t>(k.tap_dst_data));
    hash_combine(h, static_cast<std::uint64_t>(k.tap_start_row));
    hash_combine(h, static_cast<std::uint64_t>(k.tap_row_count));
    hash_combine(h, static_cast<std::uint64_t>(k.tap_dst_row));
    hash_combine(h, static_cast<std::uint64_t>(k.comp_cols_bucket));
    hash_combine(h, k.use_chunk_ring ? 1ULL : 0ULL);
    hash_combine(h, k.swa_copy_sig);
    hash_combine(h, k.indexer_tiles_sig);
    return h;
}

std::size_t SegmentBKeyHash::operator()(const SegmentBKey& k) const noexcept {
    std::size_t h = 0u;
    hash_combine(h, static_cast<std::uint64_t>(k.layer));
    hash_combine(h, static_cast<std::uint64_t>(k.bucket_rows));
    hash_combine(h, k.cold_present ? 1ULL : 0ULL);
    return h;
}

std::size_t SegmentHKeyHash::operator()(const SegmentHKey& k) const noexcept {
    std::size_t h = 0u;
    hash_combine(h, static_cast<std::uint64_t>(k.bucket_rows));
    hash_combine(h, static_cast<std::uint64_t>(k.logit_start_row));
    hash_combine(h, static_cast<std::uint64_t>(k.logit_row_count));
    hash_combine(h, k.compute_argmax ? 1ULL : 0ULL);
    return h;
}

void validate_bucket_config(const GraphBucketConfig& cfg) {
    validate_ascending_positive_buckets(cfg.decode_buckets, "decode_buckets");
    validate_ascending_positive_buckets(cfg.prefill_buckets, "prefill_buckets");
    if (cfg.indexer_tile_rows == 0u) {
        throw std::invalid_argument("GraphRunner: indexer_tile_rows must be positive");
    }
    if (cfg.decode_ar_max_bytes == 0u || cfg.prefill_ar_max_bytes == 0u) {
        throw std::invalid_argument("GraphRunner: decode_ar_max_bytes and prefill_ar_max_bytes must be positive");
    }
}

int select_bucket(std::span<const std::int32_t> buckets, int live_rows) {
    validate_ascending_positive_buckets(buckets, "buckets");
    if (live_rows <= 0) {
        throw std::invalid_argument("select_bucket: live_rows must be positive, got " + std::to_string(live_rows));
    }
    const auto it = std::lower_bound(buckets.begin(), buckets.end(), static_cast<std::int32_t>(live_rows));
    if (it == buckets.end()) {
        throw std::invalid_argument(
            "select_bucket: live_rows (" + std::to_string(live_rows) + ") exceeds max bucket (" +
            std::to_string(buckets.back()) + ")");
    }
    return static_cast<int>(*it);
}

std::size_t bucket_comp_cols(std::size_t raw_max_cols, std::size_t max_cap, std::size_t min_bucket) {
    if (raw_max_cols == 0u) {
        return 0u;
    }
    if (max_cap == 0u) {
        throw std::invalid_argument("bucket_comp_cols: max_cap must be positive when raw_max_cols > 0");
    }
    if (min_bucket == 0u) {
        throw std::invalid_argument("bucket_comp_cols: min_bucket must be positive");
    }
    const std::size_t target = std::max(raw_max_cols, min_bucket);
    if (target >= max_cap) {
        return max_cap;
    }
    const std::size_t ceil_pow2 = std::bit_ceil(target);
    return std::min(max_cap, ceil_pow2);
}

HostStepMetadata pack_step_metadata_into(
    const LayerTable& table,
    const StepInputs& inputs,
    int bucket_rows,
    std::size_t hc_mult,
    std::size_t indexer_tile_rows,
    bool poison_pad_rows,
    const StepMetadataStagingView& out) {
    if (hc_mult == 0u) {
        throw std::invalid_argument("pack_step_metadata_into: hc_mult must be positive");
    }

    StepInputs adjusted = inputs;
    adjusted.bucket_rows = bucket_rows;
    HostStepMetadata hm = build_host_step_metadata(table, adjusted, indexer_tile_rows);

    const auto R = static_cast<std::size_t>(hm.bucket_rows);
    const auto active = static_cast<std::size_t>(hm.active_rows);
    const auto W = static_cast<std::size_t>(hm.window_size);
    if (out.active_tokens.empty() || out.positions.size() < R || out.group_pos2.size() < R ||
        out.swa_write_rows.size() < R || out.comp_write_rows1.size() < R || out.comp_write_rows2.size() < R ||
        out.partner_batch_row.size() < R || out.partner_state_slot.size() < R || out.write_state_slot.size() < R ||
        out.window_idxs.size() < R * W || out.k_len1.size() < R || out.k_len2.size() < R || out.k_start1.size() < R ||
        out.k_start2.size() < R || out.identity_pre_mix.size() < R * hc_mult) {
        throw std::invalid_argument("pack_step_metadata_into: staging span too small for bucket_rows");
    }

    auto copy_into = [](const std::vector<std::int32_t>& src, std::span<std::int32_t> dst) {
        if (!src.empty()) {
            std::memcpy(dst.data(), src.data(), src.size() * sizeof(std::int32_t));
        }
    };

    out.active_tokens[0] = hm.active_rows;
    copy_into(hm.positions, out.positions);
    copy_into(hm.group_pos2, out.group_pos2);
    copy_into(hm.swa_write_rows, out.swa_write_rows);
    copy_into(hm.comp_write_rows1, out.comp_write_rows1);
    copy_into(hm.comp_write_rows2, out.comp_write_rows2);
    copy_into(hm.partner_batch_row, out.partner_batch_row);
    copy_into(hm.partner_state_slot, out.partner_state_slot);
    copy_into(hm.write_state_slot, out.write_state_slot);
    copy_into(hm.window_idxs, out.window_idxs);
    copy_into(hm.k_len1, out.k_len1);
    copy_into(hm.k_len2, out.k_len2);
    copy_into(hm.k_start1, out.k_start1);
    copy_into(hm.k_start2, out.k_start2);

    const PadRowPoisonPlan poison_plan = plan_pad_row_poison(hm.active_rows, hm.bucket_rows, poison_pad_rows);
    const float poison_f32_val = std::bit_cast<float>(kPoisonF32Bits);
    for (std::size_t row = 0u; row < R; ++row) {
        float* dst = out.identity_pre_mix.data() + row * hc_mult;
        if (row < active || !poison_plan.active) {
            std::fill_n(dst, hc_mult, 0.0f);
            dst[0] = 1.0f;
        } else {
            std::fill_n(dst, hc_mult, poison_f32_val);
        }
    }
    return hm;
}

bool detect_cold_present(
    int active_rows,
    int top_k,
    std::span<const std::int32_t> picks_host,
    std::span<const std::span<const std::int32_t>> local_hot_ids_per_rank) {
    if (active_rows < 0 || top_k <= 0) {
        throw std::invalid_argument("detect_cold_present: invalid active_rows or top_k");
    }
    if (local_hot_ids_per_rank.empty()) {
        throw std::invalid_argument("detect_cold_present: local_hot_ids_per_rank must be non-empty");
    }
    const std::size_t live_entries = static_cast<std::size_t>(active_rows) * static_cast<std::size_t>(top_k);
    if (picks_host.size() < live_entries) {
        throw std::invalid_argument("detect_cold_present: picks_host smaller than active_rows * top_k");
    }
    for (const auto& s : local_hot_ids_per_rank) {
        if (s.size() < live_entries) {
            throw std::invalid_argument("detect_cold_present: local_hot_ids span smaller than active_rows * top_k");
        }
    }

    for (std::size_t idx = 0u; idx < live_entries; ++idx) {
        if (picks_host[idx] < 0) {
            continue;
        }
        bool handled_hot = false;
        for (const auto& rank_hot : local_hot_ids_per_rank) {
            if (rank_hot[idx] >= 0) {
                handled_hot = true;
                break;
            }
        }
        if (!handled_hot) {
            return true;
        }
    }
    return false;
}

PadRowPoisonPlan plan_pad_row_poison(int live_rows, int bucket_rows, bool poison_enabled) {
    if (live_rows < 0 || bucket_rows < live_rows) {
        throw std::invalid_argument(
            "plan_pad_row_poison: invalid live_rows/bucket_rows (" + std::to_string(live_rows) + "/" +
            std::to_string(bucket_rows) + ")");
    }
    const int pad_rows = bucket_rows - live_rows;
    return PadRowPoisonPlan{
        .live_rows = live_rows,
        .bucket_rows = bucket_rows,
        .pad_start_row = live_rows,
        .pad_row_count = pad_rows,
        .active = poison_enabled && (pad_rows > 0),
    };
}

std::uint64_t hash_swa_copy_spans(
    std::span<const SwaRingCopySpan> copy_in, std::span<const SwaRingCopySpan> copy_out) noexcept {
    std::size_t h = 0u;
    hash_combine(h, static_cast<std::uint64_t>(copy_in.size()));
    for (const SwaRingCopySpan& s : copy_in) {
        hash_combine(h, static_cast<std::uint64_t>(s.src_row));
        hash_combine(h, static_cast<std::uint64_t>(s.dst_row));
        hash_combine(h, static_cast<std::uint64_t>(s.row_count));
    }
    hash_combine(h, static_cast<std::uint64_t>(copy_out.size()));
    for (const SwaRingCopySpan& s : copy_out) {
        hash_combine(h, static_cast<std::uint64_t>(s.src_row));
        hash_combine(h, static_cast<std::uint64_t>(s.dst_row));
        hash_combine(h, static_cast<std::uint64_t>(s.row_count));
    }
    return static_cast<std::uint64_t>(h);
}

std::uint64_t hash_indexer_tiles(std::span<const IndexerTile> tiles) noexcept {
    std::size_t h = 0u;
    hash_combine(h, static_cast<std::uint64_t>(tiles.size()));
    for (const IndexerTile& t : tiles) {
        hash_combine(h, static_cast<std::uint64_t>(t.row_start));
        hash_combine(h, static_cast<std::uint64_t>(t.row_count));
        hash_combine(h, static_cast<std::uint64_t>(t.session_id));
    }
    return static_cast<std::uint64_t>(h);
}

}  // namespace amiom::model::detail

namespace amiom::model {

namespace {

template <typename T>
class PinnedBuffer {
public:
    PinnedBuffer() = default;
    PinnedBuffer(int device_ordinal, std::size_t count) : device_ordinal_(device_ordinal), count_(count) {
        if (count_ == 0u) {
            return;
        }
        amiom::detail::ScopedDevice guard(device_ordinal_);
        void* raw = nullptr;
        AMIOM_HIP_CHECK(hipHostMalloc(&raw, count_ * sizeof(T), hipHostMallocPortable));
        data_ = static_cast<T*>(raw);
    }

    ~PinnedBuffer() noexcept { reset(); }

    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    PinnedBuffer(PinnedBuffer&& other) noexcept :
        device_ordinal_(other.device_ordinal_), data_(other.data_), count_(other.count_) {
        other.data_ = nullptr;
        other.count_ = 0u;
    }

    PinnedBuffer& operator=(PinnedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            device_ordinal_ = other.device_ordinal_;
            data_ = other.data_;
            count_ = other.count_;
            other.data_ = nullptr;
            other.count_ = 0u;
        }
        return *this;
    }

    void reset() noexcept {
        if (data_ != nullptr) {
            amiom::detail::ScopedDeviceNoThrow guard(device_ordinal_);
            (void)hipHostFree(data_);
            data_ = nullptr;
            count_ = 0u;
        }
    }

    [[nodiscard]] T* data() noexcept { return data_; }
    [[nodiscard]] const T* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return count_; }
    [[nodiscard]] std::span<T> span(std::size_t n) noexcept { return {data_, n}; }
    [[nodiscard]] std::span<const T> span(std::size_t n) const noexcept { return {data_, n}; }
    [[nodiscard]] std::span<const std::byte> bytes(std::size_t n) const noexcept {
        return std::as_bytes(std::span<const T>{data_, n});
    }
    [[nodiscard]] std::span<std::byte> writable_bytes(std::size_t n) noexcept {
        return std::as_writable_bytes(std::span<T>{data_, n});
    }

private:
    int device_ordinal_ = 0;
    T* data_ = nullptr;
    std::size_t count_ = 0u;
};

struct GraphCache {
    std::unordered_map<detail::EmbedExpandKey, std::vector<Graph>, detail::EmbedExpandKeyHash> embed;
    std::unordered_map<detail::SegmentAPreEngramKey, std::vector<Graph>, detail::SegmentAPreEngramKeyHash> seg_a_pre;
    std::unordered_map<detail::SegmentABodyKey, std::vector<Graph>, detail::SegmentABodyKeyHash> seg_a_body;
    std::unordered_map<detail::SegmentBKey, std::vector<Graph>, detail::SegmentBKeyHash> seg_b;
    std::unordered_map<detail::SegmentHKey, std::vector<Graph>, detail::SegmentHKeyHash> seg_h;

    void clear_and_release() noexcept {
        auto release_map = [](auto& m) noexcept {
            for (auto& [k, vec] : m) {
                (void)k;
                for (Graph& g : vec) {
                    g.release();
                }
            }
            m.clear();
        };
        release_map(embed);
        release_map(seg_a_pre);
        release_map(seg_a_body);
        release_map(seg_b);
        release_map(seg_h);
    }

    [[nodiscard]] std::size_t count() const noexcept {
        return embed.size() + seg_a_pre.size() + seg_a_body.size() + seg_b.size() + seg_h.size();
    }
};

struct RankBufferEvents {
    std::unique_ptr<Event> step_done;
    std::unique_ptr<Event> hot_ids_consumed;
    std::unique_ptr<Event> engram_poison_ready;
    bool has_pending_step = false;
    bool has_pending_hot_ids = false;
};

struct PinnedStaging {
    PinnedBuffer<std::uint16_t> embed_bf16;
    PinnedBuffer<std::int32_t> active_tokens;
    PinnedBuffer<std::int32_t> positions;
    PinnedBuffer<std::int32_t> group_pos2;
    PinnedBuffer<std::int32_t> swa_write_rows;
    PinnedBuffer<std::int32_t> comp_write_rows1;
    PinnedBuffer<std::int32_t> comp_write_rows2;
    PinnedBuffer<std::int32_t> partner_batch_row;
    PinnedBuffer<std::int32_t> partner_state_slot;
    PinnedBuffer<std::int32_t> write_state_slot;
    PinnedBuffer<std::int32_t> window_idxs;
    PinnedBuffer<std::int32_t> k_len1;
    PinnedBuffer<std::int32_t> k_len2;
    PinnedBuffer<std::int32_t> k_start1;
    PinnedBuffer<std::int32_t> k_start2;
    PinnedBuffer<float> identity_pre_mix;
    PinnedBuffer<std::int32_t> picks;
    PinnedBuffer<float> weights;
    std::vector<PinnedBuffer<std::int32_t>> local_hot_ids;
    std::vector<PinnedBuffer<std::int32_t>> argmax_local_ids;
    std::vector<PinnedBuffer<std::uint16_t>> argmax_scalar_bf16;

    // Optional pad-row poison payloads (allocated only when poison_pad_rows == true)
    PinnedBuffer<std::uint16_t> poison_bf16;
    PinnedBuffer<std::uint32_t> poison_f32_bits;
    PinnedBuffer<std::int32_t> poison_picks_i32;

    std::vector<std::unique_ptr<Event>> meta_done_events;
    std::vector<std::unique_ptr<Event>> hot_ids_done_events;
    bool meta_in_flight = false;
    bool hot_ids_in_flight = false;
};

void validate_kv_matches_table(const KvCache& kv, const LayerTable& expected, const char* caller) {
    const LayerTable& actual = kv.layer_table();
    if (actual.sessions() != expected.sessions() || actual.context_length() != expected.context_length() ||
        actual.ring_slots() != expected.ring_slots()) {
        throw std::invalid_argument(
            std::string(caller) +
            ": KvCache::layer_table() does not match GraphRunner LayerTable "
            "(sessions/context_length/ring_slots)");
    }
}

}  // namespace

PrefillScratchLease::PrefillScratchLease(
    std::vector<PrefillTailSpan> tail_spans,
    std::vector<std::size_t> decode_bytes_per_rank,
    std::function<void()> on_release,
    std::function<void()> on_reacquire) :
    tail_spans_(std::move(tail_spans)),
    decode_bytes_(std::move(decode_bytes_per_rank)),
    on_release_(std::move(on_release)),
    on_reacquire_(std::move(on_reacquire)) {
    if (!tail_spans_.empty() && !decode_bytes_.empty() && tail_spans_.size() != decode_bytes_.size()) {
        throw std::invalid_argument("PrefillScratchLease: tail_spans and decode_bytes_per_rank size mismatch");
    }
}

const PrefillTailSpan& PrefillScratchLease::tail_span(int rank) const {
    if (rank < 0 || static_cast<std::size_t>(rank) >= tail_spans_.size()) {
        throw std::out_of_range("PrefillScratchLease::tail_span: rank out of range");
    }
    return tail_spans_[static_cast<std::size_t>(rank)];
}

std::size_t PrefillScratchLease::tail_bytes(int rank) const { return tail_span(rank).size_bytes; }

std::size_t PrefillScratchLease::total_tail_bytes() const noexcept {
    std::size_t sum = 0u;
    for (const PrefillTailSpan& s : tail_spans_) {
        sum += s.size_bytes;
    }
    return sum;
}

std::size_t PrefillScratchLease::allocated_tail_bytes(int rank) const {
    const std::size_t bytes = tail_bytes(rank);
    return is_owned() ? bytes : 0u;
}

std::size_t PrefillScratchLease::total_allocated_tail_bytes() const noexcept {
    return is_owned() ? total_tail_bytes() : 0u;
}

std::size_t PrefillScratchLease::decode_bytes(int rank) const {
    if (rank < 0 || static_cast<std::size_t>(rank) >= decode_bytes_.size()) {
        throw std::out_of_range("PrefillScratchLease::decode_bytes: rank out of range");
    }
    return decode_bytes_[static_cast<std::size_t>(rank)];
}

std::size_t PrefillScratchLease::total_decode_bytes() const noexcept {
    return std::accumulate(decode_bytes_.begin(), decode_bytes_.end(), std::size_t{0u});
}

std::size_t PrefillScratchLease::total_allocated_bytes() const noexcept {
    return total_decode_bytes() + total_allocated_tail_bytes();
}

void PrefillScratchLease::release_prefill_scratch() {
    if (state_ == PrefillScratchState::Released) {
        return;
    }
    if (on_release_) {
        on_release_();
    }
    state_ = PrefillScratchState::Released;
}

void PrefillScratchLease::reacquire_prefill_scratch() {
    if (state_ == PrefillScratchState::Owned) {
        return;
    }
    if (on_reacquire_) {
        on_reacquire_();
    }
    state_ = PrefillScratchState::Owned;
}

std::shared_ptr<DeviceBuffer> PrefillScratchLease::allocate_loan_buffer(int rank) const {
    if (state_ != PrefillScratchState::Released) {
        throw std::logic_error("PrefillScratchLease::allocate_loan_buffer: lease must be Released");
    }
    const PrefillTailSpan& span = tail_span(rank);
    if (span.device == nullptr || span.size_bytes == 0u) {
        throw std::invalid_argument(
            "PrefillScratchLease::allocate_loan_buffer: rank " + std::to_string(rank) +
            " has null device or zero tail bytes");
    }
    return DeviceBuffer::allocate(*span.device, span.size_bytes);
}

void PrefillScratchLease::update_tail_bytes(int rank, std::size_t size_bytes) {
    if (rank < 0 || static_cast<std::size_t>(rank) >= tail_spans_.size()) {
        throw std::out_of_range("PrefillScratchLease::update_tail_bytes: rank out of range");
    }
    tail_spans_[static_cast<std::size_t>(rank)].size_bytes = size_bytes;
}

struct GraphRunner::Impl {
    Backbone* backbone = nullptr;
    LayerTable layer_table;
    GraphBucketConfig cfg{};
    BackboneStepConfig decode_step_cfg{};
    BackboneStepConfig prefill_step_cfg{};

    BackboneStepBuffers decode_bufs;
    std::optional<BackboneStepBuffers> prefill_bufs;

    GraphCache decode_graphs;
    GraphCache prefill_graphs;
    std::vector<RankBufferEvents> decode_events;
    std::vector<RankBufferEvents> prefill_events;
    PinnedStaging pinned;

    PrefillScratchLease lease;
    GraphRunnerStats stats{};

    Impl(Backbone& bb, const LayerTable& table, const GraphBucketConfig& config) :
        backbone(&bb), layer_table(table), cfg(config) {
        detail::validate_bucket_config(cfg);

        const BackboneWeights& bw = bb.weights();
        const ModelArgs& args = bw.args;
        const int ws = bw.world_size;

        // Warm up lazy hipBLASLt / rocBLAS handles on every rank before measuring buffers or capturing Graphs.
        for (int r = 0; r < ws; ++r) {
            Device* dev = bw.ranks[static_cast<std::size_t>(r)].device;
            if (dev == nullptr) {
                throw std::invalid_argument("GraphRunner: null Device* at rank " + std::to_string(r));
            }
            (void)dev->hipblaslt_handle();
            (void)dev->rocblas_handle();
        }

        const auto max_dec = static_cast<std::size_t>(cfg.decode_buckets.back());
        const auto max_pre = static_cast<std::size_t>(cfg.prefill_buckets.back());
        const std::size_t dec_logit_rows = (cfg.max_decode_logit_rows > 0u) ? cfg.max_decode_logit_rows : max_dec;
        const std::size_t pre_logit_rows = (cfg.max_prefill_logit_rows > 0u)
                                               ? std::min(cfg.max_prefill_logit_rows, max_pre)
                                               : std::min<std::size_t>(64u, max_pre);

        decode_step_cfg = BackboneStepConfig{
            .max_rows = max_dec,
            .max_logit_rows = std::max<std::size_t>(1u, dec_logit_rows),
            .indexer_tile_rows = cfg.indexer_tile_rows,
            .decode_ar_max_bytes = cfg.decode_ar_max_bytes,
            .prefill_ar_max_bytes = cfg.prefill_ar_max_bytes,
            .p2p_transport = cfg.p2p_transport,
        };
        prefill_step_cfg = BackboneStepConfig{
            .max_rows = max_pre,
            .max_logit_rows = std::max<std::size_t>(1u, pre_logit_rows),
            .indexer_tile_rows = cfg.indexer_tile_rows,
            .decode_ar_max_bytes = cfg.decode_ar_max_bytes,
            .prefill_ar_max_bytes = cfg.prefill_ar_max_bytes,
            .p2p_transport = cfg.p2p_transport,
        };

        // 1. Allocate permanent decode buffers and measure exact Device::allocated_bytes() delta.
        std::vector<std::size_t> before(static_cast<std::size_t>(ws), 0u);
        for (int r = 0; r < ws; ++r) {
            before[static_cast<std::size_t>(r)] = bw.ranks[static_cast<std::size_t>(r)].device->allocated_bytes();
        }
        decode_bufs = BackboneStepBuffers::allocate(bw, layer_table, decode_step_cfg);
        std::vector<std::size_t> decode_vram_per_rank(static_cast<std::size_t>(ws), 0u);
        for (int r = 0; r < ws; ++r) {
            const std::size_t after = bw.ranks[static_cast<std::size_t>(r)].device->allocated_bytes();
            decode_vram_per_rank[static_cast<std::size_t>(r)] = after - before[static_cast<std::size_t>(r)];
        }

        // 2. Allocate releasable prefill buffers and measure exact Device::allocated_bytes() delta.
        for (int r = 0; r < ws; ++r) {
            before[static_cast<std::size_t>(r)] = bw.ranks[static_cast<std::size_t>(r)].device->allocated_bytes();
        }
        prefill_bufs = BackboneStepBuffers::allocate(bw, layer_table, prefill_step_cfg);
        std::vector<PrefillTailSpan> tail_spans;
        tail_spans.reserve(static_cast<std::size_t>(ws));
        for (int r = 0; r < ws; ++r) {
            Device* dev = bw.ranks[static_cast<std::size_t>(r)].device;
            const std::size_t after = dev->allocated_bytes();
            const std::size_t delta = after - before[static_cast<std::size_t>(r)];
            tail_spans.push_back(PrefillTailSpan{.rank = r, .device = dev, .size_bytes = delta});
        }

        // 3. Allocate per-rank Event fences (decode, prefill, and host-pinned reuse fences).
        decode_events.resize(static_cast<std::size_t>(ws));
        prefill_events.resize(static_cast<std::size_t>(ws));
        pinned.meta_done_events.resize(static_cast<std::size_t>(ws));
        pinned.hot_ids_done_events.resize(static_cast<std::size_t>(ws));
        for (int r = 0; r < ws; ++r) {
            Device& dev = *bw.ranks[static_cast<std::size_t>(r)].device;
            decode_events[static_cast<std::size_t>(r)].step_done = std::make_unique<Event>(dev, false);
            decode_events[static_cast<std::size_t>(r)].hot_ids_consumed = std::make_unique<Event>(dev, false);
            decode_events[static_cast<std::size_t>(r)].engram_poison_ready = std::make_unique<Event>(dev, false);
            prefill_events[static_cast<std::size_t>(r)].step_done = std::make_unique<Event>(dev, false);
            prefill_events[static_cast<std::size_t>(r)].hot_ids_consumed = std::make_unique<Event>(dev, false);
            prefill_events[static_cast<std::size_t>(r)].engram_poison_ready = std::make_unique<Event>(dev, false);
            pinned.meta_done_events[static_cast<std::size_t>(r)] = std::make_unique<Event>(dev, false);
            pinned.hot_ids_done_events[static_cast<std::size_t>(r)] = std::make_unique<Event>(dev, false);
        }

        // 4. Allocate RAII host-pinned staging buffers (zero device allocation, zero per-step heap allocs).
        const int ord0 = bw.ranks[0].device->ordinal();
        const std::size_t max_rows = std::max(max_dec, max_pre);
        const std::size_t max_logit_rows = std::max(decode_step_cfg.max_logit_rows, prefill_step_cfg.max_logit_rows);
        const auto D = static_cast<std::size_t>(args.dim);
        const auto HD = static_cast<std::size_t>(args.head_dim);
        const auto W = static_cast<std::size_t>(args.window_size);
        const auto hc_mult = static_cast<std::size_t>(args.hc_mult > 0 ? args.hc_mult : 4);
        const auto top_k = static_cast<std::size_t>(args.n_activated_experts);

        pinned.embed_bf16 = PinnedBuffer<std::uint16_t>(ord0, max_rows * D);
        pinned.active_tokens = PinnedBuffer<std::int32_t>(ord0, 1u);
        pinned.positions = PinnedBuffer<std::int32_t>(ord0, max_rows);
        pinned.group_pos2 = PinnedBuffer<std::int32_t>(ord0, max_rows);
        pinned.swa_write_rows = PinnedBuffer<std::int32_t>(ord0, max_rows);
        pinned.comp_write_rows1 = PinnedBuffer<std::int32_t>(ord0, max_rows);
        pinned.comp_write_rows2 = PinnedBuffer<std::int32_t>(ord0, max_rows);
        pinned.partner_batch_row = PinnedBuffer<std::int32_t>(ord0, max_rows);
        pinned.partner_state_slot = PinnedBuffer<std::int32_t>(ord0, max_rows);
        pinned.write_state_slot = PinnedBuffer<std::int32_t>(ord0, max_rows);
        pinned.window_idxs = PinnedBuffer<std::int32_t>(ord0, max_rows * W);
        pinned.k_len1 = PinnedBuffer<std::int32_t>(ord0, max_rows);
        pinned.k_len2 = PinnedBuffer<std::int32_t>(ord0, max_rows);
        pinned.k_start1 = PinnedBuffer<std::int32_t>(ord0, max_rows);
        pinned.k_start2 = PinnedBuffer<std::int32_t>(ord0, max_rows);
        pinned.identity_pre_mix = PinnedBuffer<float>(ord0, max_rows * hc_mult);
        pinned.picks = PinnedBuffer<std::int32_t>(ord0, max_rows * top_k);
        pinned.weights = PinnedBuffer<float>(ord0, max_rows * top_k);
        pinned.local_hot_ids.reserve(static_cast<std::size_t>(ws));
        pinned.argmax_local_ids.reserve(static_cast<std::size_t>(ws));
        pinned.argmax_scalar_bf16.reserve(static_cast<std::size_t>(ws));
        for (int r = 0; r < ws; ++r) {
            pinned.local_hot_ids.emplace_back(ord0, max_rows * top_k);
            pinned.argmax_local_ids.emplace_back(ord0, max_logit_rows);
            pinned.argmax_scalar_bf16.emplace_back(ord0, 1u);
        }

        if (cfg.poison_pad_rows) {
            const std::size_t engram_in = decode_bufs.state->engram_in_dim;
            const std::size_t max_bf16_cols = std::max({D, HD, engram_in});
            pinned.poison_bf16 = PinnedBuffer<std::uint16_t>(ord0, max_rows * max_bf16_cols);
            std::fill_n(pinned.poison_bf16.data(), pinned.poison_bf16.size(), detail::kPoisonBf16Bits);
            const std::size_t max_f32_cols = std::max(hc_mult * D, HD);
            pinned.poison_f32_bits = PinnedBuffer<std::uint32_t>(ord0, max_rows * max_f32_cols);
            std::fill_n(pinned.poison_f32_bits.data(), pinned.poison_f32_bits.size(), detail::kPoisonF32Bits);
            pinned.poison_picks_i32 = PinnedBuffer<std::int32_t>(ord0, max_rows * top_k);
            std::fill_n(pinned.poison_picks_i32.data(), pinned.poison_picks_i32.size(), detail::kPoisonIdSentinel);
        }

        // 5. Bind PrefillScratchLease callbacks to stable `this` (Impl lives on heap inside unique_ptr).
        lease = PrefillScratchLease(
            std::move(tail_spans),
            std::move(decode_vram_per_rank),
            [this]() { release_prefill_impl(); },
            [this]() { reacquire_prefill_impl(); });
    }

    ~Impl() {
        sync_all_streams_nothrow();
        prefill_graphs.clear_and_release();
        decode_graphs.clear_and_release();
    }

    void sync_all_streams() const {
        const BackboneWeights& bw = backbone->weights();
        for (int r = 0; r < bw.world_size; ++r) {
            Device& dev = *bw.ranks[static_cast<std::size_t>(r)].device;
            dev.compute_stream().synchronize();
            dev.transfer_stream().synchronize();
        }
    }

    void sync_all_streams_nothrow() const noexcept {
        if (backbone == nullptr) {
            return;
        }
        const BackboneWeights& bw = backbone->weights();
        for (int r = 0; r < bw.world_size; ++r) {
            Device* dev = bw.ranks[static_cast<std::size_t>(r)].device;
            if (dev != nullptr) {
                try {
                    dev->compute_stream().synchronize();
                    dev->transfer_stream().synchronize();
                } catch (...) {
                }
            }
        }
    }

    void release_prefill_impl() {
        sync_all_streams();
        prefill_graphs.clear_and_release();
        prefill_bufs.reset();
        for (auto& ev : prefill_events) {
            ev.has_pending_step = false;
            ev.has_pending_hot_ids = false;
        }
        ++stats.prefill_scratch_releases;
    }

    void reacquire_prefill_impl() {
        const BackboneWeights& bw = backbone->weights();
        const int ws = bw.world_size;
        prefill_graphs.clear_and_release();

        std::vector<std::size_t> before(static_cast<std::size_t>(ws), 0u);
        for (int r = 0; r < ws; ++r) {
            before[static_cast<std::size_t>(r)] = bw.ranks[static_cast<std::size_t>(r)].device->allocated_bytes();
        }
        prefill_bufs = BackboneStepBuffers::allocate(bw, layer_table, prefill_step_cfg);
        for (int r = 0; r < ws; ++r) {
            const std::size_t after = bw.ranks[static_cast<std::size_t>(r)].device->allocated_bytes();
            const std::size_t delta = after - before[static_cast<std::size_t>(r)];
            lease.update_tail_bytes(r, delta);
            prefill_events[static_cast<std::size_t>(r)].has_pending_step = false;
            prefill_events[static_cast<std::size_t>(r)].has_pending_hot_ids = false;
        }
        ++stats.prefill_scratch_reacquires;
    }

    void wait_pinned_meta_idle() {
        if (!pinned.meta_in_flight) {
            return;
        }
        for (auto& ev : pinned.meta_done_events) {
            ev->synchronize();
        }
        pinned.meta_in_flight = false;
    }

    void wait_pinned_hot_ids_idle() {
        if (!pinned.hot_ids_in_flight) {
            return;
        }
        for (auto& ev : pinned.hot_ids_done_events) {
            ev->synchronize();
        }
        pinned.hot_ids_in_flight = false;
    }

    void poison_pad_rows_on_transfer(
        detail::RankStepBuffers& rb,
        Stream& xfer,
        std::size_t active,
        std::size_t R,
        std::size_t D,
        std::size_t HD,
        std::size_t hc_mult,
        std::size_t top_k,
        std::size_t engram_in_dim,
        int rank) {
        const std::size_t pad_rows = R - active;
        if (pad_rows == 0u) {
            return;
        }
        auto poison_f32 = [&](Tensor& t, std::size_t cols) {
            if (!t.buffer()) {
                return;
            }
            const std::size_t elems = pad_rows * cols;
            const std::size_t dst_off = active * cols * sizeof(float);
            copy_to_device(xfer, pinned.poison_f32_bits.bytes(elems), t, dst_off);
        };
        auto poison_bf16 = [&](Tensor& t, std::size_t cols) {
            if (!t.buffer()) {
                return;
            }
            const std::size_t elems = pad_rows * cols;
            const std::size_t dst_off = active * cols * sizeof(std::uint16_t);
            copy_to_device(xfer, pinned.poison_bf16.bytes(elems), t, dst_off);
        };

        poison_f32(rb.streams_a, hc_mult * D);
        poison_f32(rb.streams_b, hc_mult * D);
        poison_f32(rb.hc_pre_f32, D);
        poison_f32(rb.comp_kv_f32, HD);
        poison_f32(rb.comp_score_f32, HD);

        poison_bf16(rb.attn_x, D);
        poison_bf16(rb.ffn_x, D);
        poison_bf16(rb.win_kv, HD);
        poison_bf16(rb.latent, HD);
        poison_bf16(rb.comp_pooled_bf16, HD);
        poison_bf16(rb.attn_partial, D);
        poison_bf16(rb.shared_out, D);
        poison_bf16(rb.routed_out, D);
        poison_bf16(rb.ffn_partial, D);
        poison_bf16(rb.final_norm, D);
        if (rank == 0) {
            poison_bf16(rb.cold_out_rank0, D);
        }
        if (engram_in_dim > 0u) {
            poison_bf16(rb.engram_rows_pad, engram_in_dim);
        }

        const std::size_t pick_elems = pad_rows * top_k;
        copy_to_device(
            xfer, pinned.poison_picks_i32.bytes(pick_elems), rb.router_picks, active * top_k * sizeof(std::int32_t));
    }

    void run_routing_and_cold_external(
        const detail::BackboneImpl& bb_impl,
        int layer,
        BackboneStepBuffers::State& st,
        std::vector<RankBufferEvents>& buf_events,
        ColdExpertHook& hook,
        bool& cold_present_out) {
        const BackboneWeights& bw = *bb_impl.weights;
        const ModelArgs& args = bw.args;
        const int ws = bw.world_size;
        const auto R = static_cast<std::size_t>(st.host_meta.bucket_rows);
        const auto D = static_cast<std::size_t>(args.dim);
        const auto top_k = static_cast<std::size_t>(args.n_activated_experts);
        const std::size_t total_entries = R * top_k;

        // Ensure prior layer's H2D from pinned.local_hot_ids has finished before CPU overwrites it.
        wait_pinned_hot_ids_idle();

        // Event-fenced D2H of router picks/weights on rank 0 transfer_stream into host-pinned staging.
        detail::RankStepBuffers& rb0 = st.ranks[0];
        Stream& comp0 = rb0.device->compute_stream();
        Stream& xfer0 = rb0.device->transfer_stream();
        Tensor picks0_v = rb0.router_picks.view(0u, Shape{R, top_k}, DataType::I32);
        Tensor weights0_v = rb0.router_weights.view(0u, Shape{R, top_k}, DataType::F32);

        rb0.routing_ready_event->record(comp0);
        rb0.routing_ready_event->wait(xfer0);
        copy_to_host(xfer0, picks0_v, pinned.picks.writable_bytes(total_entries), false);
        copy_to_host(xfer0, weights0_v, pinned.weights.writable_bytes(total_entries), true);

        std::array<std::span<std::int32_t>, 4> hot_spans{};
        std::array<std::span<const std::int32_t>, 4> hot_const_spans{};
        for (int r = 0; r < ws; ++r) {
            hot_spans[static_cast<std::size_t>(r)] =
                pinned.local_hot_ids[static_cast<std::size_t>(r)].span(total_entries);
        }

        Tensor ffn_x0_v = rb0.ffn_x.view(0u, Shape{R, D}, DataType::BF16);
        Tensor cold_out0_v = rb0.cold_out_rank0.view(0u, Shape{R, D}, DataType::BF16);

        hook.dispatch(
            ColdExpertDispatchArgs{
                .layer = layer,
                .active_rows = st.host_meta.active_rows,
                .bucket_rows = st.host_meta.bucket_rows,
                .top_k = args.n_activated_experts,
                .picks_host = pinned.picks.span(total_entries),
                .weights_host = pinned.weights.span(total_entries),
                .ffn_x_device = &ffn_x0_v,
                .local_hot_ids_host_out =
                    std::span<std::span<std::int32_t>>{hot_spans.data(), static_cast<std::size_t>(ws)},
                .cold_out_rank0 = &cold_out0_v,
                .compute_stream_rank0 = &comp0,
            });

        for (int r = 0; r < ws; ++r) {
            hot_const_spans[static_cast<std::size_t>(r)] =
                pinned.local_hot_ids[static_cast<std::size_t>(r)].span(total_entries);
        }
        cold_present_out = detail::detect_cold_present(
            st.host_meta.active_rows,
            args.n_activated_experts,
            pinned.picks.span(total_entries),
            std::span<const std::span<const std::int32_t>>{hot_const_spans.data(), static_cast<std::size_t>(ws)});

        // Async H2D of per-rank local_hot_ids on transfer_stream behind Event fences.
        for (int r = 0; r < ws; ++r) {
            detail::RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
            Stream& xfer = rb.device->transfer_stream();
            Stream& comp = rb.device->compute_stream();
            if (buf_events[static_cast<std::size_t>(r)].has_pending_hot_ids) {
                buf_events[static_cast<std::size_t>(r)].hot_ids_consumed->wait(xfer);
            }
            Tensor local_hot_v = rb.local_hot_ids.view(0u, Shape{R, top_k}, DataType::I32);
            copy_to_device(xfer, pinned.local_hot_ids[static_cast<std::size_t>(r)].bytes(total_entries), local_hot_v);
            rb.hot_ids_ready_event->record(xfer);
            pinned.hot_ids_done_events[static_cast<std::size_t>(r)]->record(xfer);
            rb.hot_ids_ready_event->wait(comp);
        }
        pinned.hot_ids_in_flight = true;
        st.hot_ids_uploaded = true;
    }

    template <typename CacheMap, typename Key, typename CaptureFn>
    void dispatch_segment(bool use_graphs_now, bool is_prefill, CacheMap& cache, const Key& key, CaptureFn&& fn) {
        if (!use_graphs_now) {
            fn();
            ++stats.eager_segment_runs;
            return;
        }

        const BackboneWeights& bw = backbone->weights();
        const int ws = bw.world_size;

        auto it = cache.find(key);
        if (it == cache.end()) {
            // Guard against unbounded cache growth when dynamic multi-session chunk-ring spans vary.
            if constexpr (std::is_same_v<Key, detail::SegmentABodyKey>) {
                constexpr std::size_t kMaxChunkRingCacheEntries = 2048u;
                if (key.use_chunk_ring && cache.size() >= kMaxChunkRingCacheEntries) {
                    sync_all_streams();
                    for (auto cit = cache.begin(); cit != cache.end();) {
                        if (cit->first.use_chunk_ring) {
                            for (Graph& g : cit->second) {
                                g.release();
                            }
                            cit = cache.erase(cit);
                        } else {
                            ++cit;
                        }
                    }
                }
            }

            std::vector<Graph> per_rank;
            per_rank.reserve(static_cast<std::size_t>(ws));
            for (int r = 0; r < ws; ++r) {
                per_rank.emplace_back(*bw.ranks[static_cast<std::size_t>(r)].device);
            }

            struct CaptureAbortGuard {
                std::vector<Graph>* graphs = nullptr;
                bool committed = false;
                ~CaptureAbortGuard() noexcept {
                    if (!committed && graphs != nullptr) {
                        for (Graph& g : *graphs) {
                            g.release();
                        }
                    }
                }
            };

            CaptureAbortGuard guard{.graphs = &per_rank, .committed = false};
            for (int r = 0; r < ws; ++r) {
                Device& dev = *bw.ranks[static_cast<std::size_t>(r)].device;
                per_rank[static_cast<std::size_t>(r)].begin_capture(dev.compute_stream());
            }
            fn();
            for (int r = 0; r < ws; ++r) {
                Device& dev = *bw.ranks[static_cast<std::size_t>(r)].device;
                per_rank[static_cast<std::size_t>(r)].end_capture(dev.compute_stream());
            }
            guard.committed = true;

            auto [ins_it, inserted] = cache.emplace(key, std::move(per_rank));
            (void)inserted;
            it = ins_it;
            if (is_prefill) {
                ++stats.prefill_graph_captures;
            } else {
                ++stats.decode_graph_captures;
            }
        }

        for (int r = 0; r < ws; ++r) {
            Device& dev = *bw.ranks[static_cast<std::size_t>(r)].device;
            it->second[static_cast<std::size_t>(r)].replay(dev.compute_stream());
        }
        if (is_prefill) {
            ++stats.prefill_graph_replays;
        } else {
            ++stats.decode_graph_replays;
        }
    }

    void execute_bucketed_step(
        bool is_prefill,
        BackboneStepBuffers& bufs,
        GraphCache& graphs,
        std::vector<RankBufferEvents>& buf_events,
        std::span<const std::int32_t> buckets,
        KvCache& kv_cache,
        engram::EngramStreamer* engram,
        ColdExpertHook& cold_hook,
        const StepInputs& inputs,
        const HeadOutputs& head_out,
        const TapCaptureConfig& taps,
        const DebugTapHook* debug,
        bool skip_upper_layers,
        bool run_head,
        bool update_kv_reach) {
        const detail::BackboneImpl& bb_impl = detail::BackboneAccess::impl(*backbone);
        const BackboneWeights& bw = *bb_impl.weights;
        const ModelArgs& args = bw.args;
        const int ws = bw.world_size;

        validate_kv_matches_table(
            kv_cache, layer_table, is_prefill ? "GraphRunner::run_prefill" : "GraphRunner::run_step");

        const int active_rows = static_cast<int>(inputs.token_ids.size());
        if (active_rows <= 0) {
            throw std::invalid_argument("GraphRunner: token_ids must be non-empty");
        }
        if (inputs.bucket_rows < 0) {
            throw std::invalid_argument(
                "GraphRunner: inputs.bucket_rows must be >= 0, got " + std::to_string(inputs.bucket_rows));
        }
        const int req_rows = (inputs.bucket_rows > 0) ? inputs.bucket_rows : active_rows;
        if (req_rows < active_rows) {
            throw std::invalid_argument("GraphRunner: inputs.bucket_rows < active_rows");
        }
        const int bucket_rows = detail::select_bucket(buckets, req_rows);
        if (static_cast<std::size_t>(bucket_rows) > bufs.max_rows()) {
            throw std::invalid_argument("GraphRunner: selected bucket exceeds preallocated buffer max_rows");
        }
        const bool allow_debug_engram = (debug != nullptr) && static_cast<bool>(debug->on_point_mut);
        if (engram == nullptr && !args.engram_layer_ids.empty() && !allow_debug_engram) {
            throw std::invalid_argument(
                "GraphRunner: non-null EngramStreamer required when engram_layer_ids is non-empty");
        }

        const auto R = static_cast<std::size_t>(bucket_rows);
        const auto active = static_cast<std::size_t>(active_rows);
        const auto D = static_cast<std::size_t>(args.dim);
        const auto HD = static_cast<std::size_t>(args.head_dim);
        const auto W = static_cast<std::size_t>(args.window_size);
        const auto hc_mult = static_cast<std::size_t>(args.hc_mult > 0 ? args.hc_mult : 4);
        const auto top_k = static_cast<std::size_t>(args.n_activated_experts);

        detail::validate_tap_capture_config(taps, R, D, bw.ranks[0].device);
        const bool has_tap_config = (taps.l37_39_taps != nullptr && taps.tap_row_count > 0u);
        if (has_tap_config) {
            if (static_cast<std::size_t>(taps.tap_start_row) + static_cast<std::size_t>(taps.tap_row_count) > active) {
                throw std::invalid_argument("GraphRunner: TapCaptureConfig range exceeds active_rows");
            }
        }
        if (run_head && !skip_upper_layers && head_out.logit_row_count > 0u) {
            if (static_cast<std::size_t>(head_out.logit_row_count) > bufs.max_logit_rows()) {
                throw std::invalid_argument(
                    "GraphRunner: HeadOutputs logit_row_count (" + std::to_string(head_out.logit_row_count) +
                    ") exceeds max_logit_rows (" + std::to_string(bufs.max_logit_rows()) + ")");
            }
            if (static_cast<std::size_t>(head_out.logit_start_row) +
                    static_cast<std::size_t>(head_out.logit_row_count) >
                active) {
                throw std::invalid_argument("GraphRunner: HeadOutputs logit range exceeds active_rows");
            }
        }

        BackboneStepBuffers::State& st = *bufs.state;
        const detail::PadRowPoisonPlan poison_plan =
            detail::plan_pad_row_poison(active_rows, bucket_rows, cfg.poison_pad_rows);

        // Wait until previous step's transfer_stream finished reading host-pinned staging.
        wait_pinned_meta_idle();

        const detail::StepMetadataStagingView staging_view{
            .active_tokens = pinned.active_tokens.span(1u),
            .positions = pinned.positions.span(R),
            .group_pos2 = pinned.group_pos2.span(R),
            .swa_write_rows = pinned.swa_write_rows.span(R),
            .comp_write_rows1 = pinned.comp_write_rows1.span(R),
            .comp_write_rows2 = pinned.comp_write_rows2.span(R),
            .partner_batch_row = pinned.partner_batch_row.span(R),
            .partner_state_slot = pinned.partner_state_slot.span(R),
            .write_state_slot = pinned.write_state_slot.span(R),
            .window_idxs = pinned.window_idxs.span(R * W),
            .k_len1 = pinned.k_len1.span(R),
            .k_len2 = pinned.k_len2.span(R),
            .k_start1 = pinned.k_start1.span(R),
            .k_start2 = pinned.k_start2.span(R),
            .identity_pre_mix = pinned.identity_pre_mix.span(R * hc_mult),
        };
        st.host_meta = detail::pack_step_metadata_into(
            st.layer_table,
            inputs,
            bucket_rows,
            hc_mult,
            st.config.indexer_tile_rows,
            cfg.poison_pad_rows,
            staging_view);
        for (std::size_t i = 0u; i < active; ++i) {
            if (static_cast<std::size_t>(st.host_meta.positions[i]) >= bb_impl.max_rope_positions) {
                throw std::out_of_range(
                    "GraphRunner: position " + std::to_string(st.host_meta.positions[i]) + " >= max_rope_positions (" +
                    std::to_string(bb_impl.max_rope_positions) + ")");
            }
        }

        // Pack host-pinned embeddings (pad rows poisoned when poison_plan.active).
        bw.embed.gather_bf16(inputs.token_ids, pinned.embed_bf16.span(active * D));
        if (R > active) {
            const std::uint16_t pad_fill =
                poison_plan.active ? detail::kPoisonBf16Bits : static_cast<std::uint16_t>(0u);
            std::fill_n(pinned.embed_bf16.data() + active * D, (R - active) * D, pad_fill);
        }

        // Launch async Engram prefetch overlapping step-entry H2D and Layer 0 compute.
        if (engram != nullptr && !args.engram_layer_ids.empty()) {
            engram->begin_step(inputs.step_id, st.host_meta.session_ids, inputs.token_ids);
        }

        // Upload host-pinned embeddings + step metadata on transfer_stream() behind step_done_event fence.
        for (int r = 0; r < ws; ++r) {
            detail::RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
            Stream& xfer = rb.device->transfer_stream();
            Stream& comp = rb.device->compute_stream();
            if (buf_events[static_cast<std::size_t>(r)].has_pending_step) {
                buf_events[static_cast<std::size_t>(r)].step_done->wait(xfer);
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

            copy_to_device(xfer, pinned.embed_bf16.bytes(R * D), embed_v);
            copy_to_device(xfer, pinned.positions.bytes(R), pos_v);
            copy_to_device(xfer, pinned.group_pos2.bytes(R), gpos2_v);
            copy_to_device(xfer, pinned.swa_write_rows.bytes(R), swa_w_v);
            copy_to_device(xfer, pinned.comp_write_rows1.bytes(R), comp1_v);
            copy_to_device(xfer, pinned.comp_write_rows2.bytes(R), comp2_v);
            copy_to_device(xfer, pinned.partner_batch_row.bytes(R), pbr_v);
            copy_to_device(xfer, pinned.partner_state_slot.bytes(R), pss_v);
            copy_to_device(xfer, pinned.write_state_slot.bytes(R), wss_v);
            copy_to_device(xfer, pinned.window_idxs.bytes(R * W), win_v);
            copy_to_device(xfer, pinned.k_len1.bytes(R), klen1_v);
            copy_to_device(xfer, pinned.k_len2.bytes(R), klen2_v);
            copy_to_device(xfer, pinned.k_start1.bytes(R), kstart1_v);
            copy_to_device(xfer, pinned.k_start2.bytes(R), kstart2_v);
            copy_to_device(xfer, pinned.active_tokens.bytes(1u), rb.active_tokens_dev);
            copy_to_device(xfer, pinned.identity_pre_mix.bytes(R * hc_mult), pre_mix_v);

            if (poison_plan.active) {
                poison_pad_rows_on_transfer(rb, xfer, active, R, D, HD, hc_mult, top_k, st.engram_in_dim, r);
            }

            rb.meta_ready_event->record(xfer);
            pinned.meta_done_events[static_cast<std::size_t>(r)]->record(xfer);
            rb.meta_ready_event->wait(comp);
        }
        pinned.meta_in_flight = true;
        st.step_started = true;

        const bool use_graphs_now = cfg.enable_graphs && !(debug != nullptr && debug->active());

        // Step-entry stream_expand (embed_bf16 -> streams_a).
        dispatch_segment(
            use_graphs_now, is_prefill, graphs.embed, detail::EmbedExpandKey{.bucket_rows = bucket_rows}, [&]() {
                for (int r = 0; r < ws; ++r) {
                    detail::RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
                    Stream& comp = rb.device->compute_stream();
                    Tensor embed_v = rb.embed_bf16.view(0u, Shape{R, D}, DataType::BF16);
                    Tensor streams_a_v = rb.streams_a.view(0u, Shape{R, hc_mult, D}, DataType::F32);
                    ops::stream_expand(embed_v, streams_a_v, &comp);
                }
            });

        // Layer loop (full 0..n_layers-1, or CED skip 0..source-1 + source kv_only_for_ced).
        const int skip_source = skip_upper_layers ? skip_layout(args).source : -1;
        const int last_layer = skip_upper_layers ? skip_source : (args.n_layers - 1);
        const std::uint64_t swa_copy_sig =
            st.host_meta.use_chunk_ring
                ? detail::hash_swa_copy_spans(st.host_meta.swa_copy_in_spans, st.host_meta.swa_copy_out_spans)
                : 0u;
        const std::uint64_t idx_tiles_sig = detail::hash_indexer_tiles(st.host_meta.indexer_tiles);

        bool seen_engram_layer = false;
        for (int l = 0; l <= last_layer; ++l) {
            const bool kv_only_here = skip_upper_layers && (l == skip_source);
            const detail::LayerSegmentPlan seg_plan =
                detail::plan_layer_segments(st.layer_table, l, kv_only_here, has_tap_config);
            const bool has_engram = seg_plan.runs_engram && bw.ranks[0].layers[static_cast<std::size_t>(l)].has_engram;
            const auto& info = st.layer_table[l];

            std::optional<std::size_t> comp_cols_opt = std::nullopt;
            std::size_t comp_cols_key = 0u;
            if (!kv_only_here && info.compress_ratio > 0 && seg_plan.runs_indexer) {
                const std::size_t raw_cols =
                    (info.compress_ratio == 1) ? st.host_meta.max_compress_cols1 : st.host_meta.max_compress_cols2;
                const auto group_stride =
                    static_cast<std::size_t>(st.layer_table.groups()[static_cast<std::size_t>(info.kv_group)].stride);
                const std::size_t cap = std::min(st.max_comp_cols, group_stride);
                comp_cols_key = detail::bucket_comp_cols(raw_cols, cap);
                comp_cols_opt = comp_cols_key;
            }

            if (has_engram) {
                dispatch_segment(
                    use_graphs_now,
                    is_prefill,
                    graphs.seg_a_pre,
                    detail::SegmentAPreEngramKey{
                        .layer = l,
                        .bucket_rows = bucket_rows,
                        .kv_only_for_ced = kv_only_here,
                    },
                    [&]() { detail::exec_layer_segment_a_pre_engram(bb_impl, l, st, kv_only_here, debug); });

                // External Engram Event wait + D2D copy into address-stable rb.engram_rows_pad (outside capture).
                // Step entry already poisoned rb.engram_rows_pad; only re-poison on subsequent Engram layers (or
                // differing engram_in width), fenced on hot_ids_consumed so transfer_stream never races compute_stream.
                if (poison_plan.active && st.engram_in_dim > 0u) {
                    const std::size_t engram_in = bw.ranks[0].layers[static_cast<std::size_t>(l)].engram_wkv.shape()[1];
                    if (seen_engram_layer || engram_in != st.engram_in_dim) {
                        for (int r = 0; r < ws; ++r) {
                            detail::RankStepBuffers& rb = st.ranks[static_cast<std::size_t>(r)];
                            Stream& xfer = rb.device->transfer_stream();
                            Stream& comp = rb.device->compute_stream();
                            if (buf_events[static_cast<std::size_t>(r)].has_pending_hot_ids) {
                                buf_events[static_cast<std::size_t>(r)].hot_ids_consumed->wait(xfer);
                            }
                            copy_to_device(
                                xfer,
                                pinned.poison_bf16.bytes((R - active) * engram_in),
                                rb.engram_rows_pad,
                                active * engram_in * sizeof(std::uint16_t));
                            buf_events[static_cast<std::size_t>(r)].engram_poison_ready->record(xfer);
                            buf_events[static_cast<std::size_t>(r)].engram_poison_ready->wait(comp);
                        }
                    }
                }
                seen_engram_layer = true;
                if (engram != nullptr) {
                    detail::stage_engram_rows_external(bb_impl, l, st, *engram, !poison_plan.active);
                }
            }

            const void* swa_ptr = kv_cache.swa_ring(0, l).data();
            const void* comp_ptr =
                (info.compress_ratio > 0) ? kv_cache.compressed_kv(0, info.kv_group).data() : nullptr;
            const void* idx_k_ptr = (info.compress_ratio > 0) ? kv_cache.index_k(0, info.kv_source).data() : nullptr;
            const bool tap_on_layer = seg_plan.captures_l37_39_tap;
            const detail::SegmentABodyKey body_key{
                .layer = l,
                .bucket_rows = bucket_rows,
                .kv_mode = kv_cache.mode(),
                .swa_data = swa_ptr,
                .comp_data = comp_ptr,
                .index_k_data = idx_k_ptr,
                .kv_only_for_ced = kv_only_here,
                .tap_enabled = tap_on_layer,
                .tap_dst_data = tap_on_layer ? static_cast<const void*>(taps.l37_39_taps->data()) : nullptr,
                .tap_start_row = tap_on_layer ? taps.tap_start_row : 0u,
                .tap_row_count = tap_on_layer ? taps.tap_row_count : 0u,
                .tap_dst_row = tap_on_layer ? taps.tap_dst_row : 0u,
                .comp_cols_bucket = comp_cols_key,
                .use_chunk_ring = st.host_meta.use_chunk_ring,
                .swa_copy_sig = swa_copy_sig,
                .indexer_tiles_sig = (comp_cols_key > 0u) ? idx_tiles_sig : 0u,
            };

            dispatch_segment(use_graphs_now, is_prefill, graphs.seg_a_body, body_key, [&]() {
                detail::exec_layer_segment_a_body(
                    bb_impl, l, st, kv_cache, taps, kv_only_here, has_engram, comp_cols_opt, debug);
            });

            if (kv_only_here) {
                break;
            }

            // External Event-fenced host routing + ColdExpertHook dispatch (strictly outside capture).
            bool cold_present = false;
            run_routing_and_cold_external(bb_impl, l, st, buf_events, cold_hook, cold_present);

            // Segment B (keyed on layer, bucket_rows, cold_present).
            dispatch_segment(
                use_graphs_now,
                is_prefill,
                graphs.seg_b,
                detail::SegmentBKey{
                    .layer = l,
                    .bucket_rows = bucket_rows,
                    .cold_present = cold_present,
                },
                [&]() { detail::exec_layer_segment_b_graph(bb_impl, l, st, cold_present, debug); });

            for (int r = 0; r < ws; ++r) {
                Stream& comp = st.ranks[static_cast<std::size_t>(r)].device->compute_stream();
                buf_events[static_cast<std::size_t>(r)].hot_ids_consumed->record(comp);
                buf_events[static_cast<std::size_t>(r)].has_pending_hot_ids = true;
            }
        }

        // Segment H (pure-GPU compute captured; logits_rank0 / argmax D2H epilogue external).
        if (run_head && !skip_upper_layers) {
            const bool do_argmax = head_out.compute_argmax || (head_out.argmax_ids_host != nullptr);
            dispatch_segment(
                use_graphs_now,
                is_prefill,
                graphs.seg_h,
                detail::SegmentHKey{
                    .bucket_rows = bucket_rows,
                    .logit_start_row = head_out.logit_start_row,
                    .logit_row_count = head_out.logit_row_count,
                    .compute_argmax = do_argmax,
                },
                [&]() {
                    detail::exec_head_segment_compute(
                        bb_impl, st, head_out.logit_start_row, head_out.logit_row_count, do_argmax, debug);
                });
            std::array<std::span<std::int32_t>, 4> pinned_argmax_ids{};
            std::array<std::span<std::uint16_t>, 4> pinned_argmax_scalars{};
            for (int r = 0; r < ws; ++r) {
                const auto ru = static_cast<std::size_t>(r);
                pinned_argmax_ids[ru] = pinned.argmax_local_ids[ru].span(pinned.argmax_local_ids[ru].size());
                pinned_argmax_scalars[ru] = pinned.argmax_scalar_bf16[ru].span(pinned.argmax_scalar_bf16[ru].size());
            }
            const detail::HeadEpilogueScratch epilogue_scratch{
                .argmax_local_ids = {pinned_argmax_ids.data(), static_cast<std::size_t>(ws)},
                .argmax_scalar_bf16 = {pinned_argmax_scalars.data(), static_cast<std::size_t>(ws)},
            };
            detail::exec_head_segment_epilogue(bb_impl, st, head_out, debug, &epilogue_scratch);
        }

        for (int r = 0; r < ws; ++r) {
            Stream& comp = st.ranks[static_cast<std::size_t>(r)].device->compute_stream();
            buf_events[static_cast<std::size_t>(r)].step_done->record(comp);
            buf_events[static_cast<std::size_t>(r)].has_pending_step = true;
        }

        if (update_kv_reach) {
            const auto& sids = st.host_meta.session_ids;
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

        if (is_prefill) {
            ++stats.prefill_chunks;
        } else {
            ++stats.decode_steps;
        }
    }
};

GraphRunner::GraphRunner(Backbone& backbone, const LayerTable& layer_table, const GraphBucketConfig& cfg) :
    impl_(std::make_unique<Impl>(backbone, layer_table, cfg)) {}

GraphRunner::GraphRunner(Backbone& backbone, const KvCache& kv_cache, const GraphBucketConfig& cfg) :
    GraphRunner(backbone, kv_cache.layer_table(), cfg) {}

GraphRunner::~GraphRunner() = default;
GraphRunner::GraphRunner(GraphRunner&&) noexcept = default;
GraphRunner& GraphRunner::operator=(GraphRunner&&) noexcept = default;

void GraphRunner::run_step(
    KvCache& kv_cache,
    engram::EngramStreamer* engram,
    ColdExpertHook& cold_hook,
    const StepInputs& inputs,
    const HeadOutputs& head_out,
    const TapCaptureConfig& taps,
    const DebugTapHook* debug) {
    impl_->execute_bucketed_step(
        false,
        impl_->decode_bufs,
        impl_->decode_graphs,
        impl_->decode_events,
        impl_->cfg.decode_buckets,
        kv_cache,
        engram,
        cold_hook,
        inputs,
        head_out,
        taps,
        debug,
        false,
        true,
        inputs.update_kv_reach);
}

void GraphRunner::run_step(
    KvCache& kv_cache,
    engram::EngramStreamer& engram,
    ColdExpertHook& cold_hook,
    const StepInputs& inputs,
    const HeadOutputs& head_out,
    const TapCaptureConfig& taps,
    const DebugTapHook* debug) {
    run_step(kv_cache, &engram, cold_hook, inputs, head_out, taps, debug);
}

void GraphRunner::run_prefill(
    KvCache& kv_cache,
    engram::EngramStreamer* engram,
    ColdExpertHook& cold_hook,
    KvReach* kv_reach,
    int session_id,
    const PrefillInputs& inputs,
    const HeadOutputs& head_out,
    const CedConfig& ced_cfg,
    Tensor* dspark_taps_out,
    CedStats* stats_out) {
    if (!impl_->lease.is_owned() || !impl_->prefill_bufs.has_value()) {
        throw std::logic_error(
            "GraphRunner::run_prefill: PrefillScratchLease is Released; call reacquire_prefill_scratch() first");
    }

    const auto prompt_len = static_cast<std::int64_t>(inputs.token_ids.size());
    const BackboneWeights& bw = impl_->backbone->weights();
    const auto vocab_size = static_cast<std::size_t>(bw.args.vocab_size);
    const Device* rank0_dev = bw.ranks[0].device;
    std::vector<std::int32_t> session_ids_buf(impl_->prefill_bufs->max_rows(), static_cast<std::int32_t>(session_id));
    std::uint64_t chunk_idx = 0u;

    const ChunkExecutorFn chunk_exec = [&](const CedChunk& chunk, const TapCaptureConfig& tap_cfg) {
        HeadOutputs chunk_head{};
        if (chunk.run_head && !chunk.skip_upper_layers) {
            chunk_head = detail::resolve_final_chunk_head_outputs(
                head_out, chunk, prompt_len, impl_->prefill_bufs->max_logit_rows(), vocab_size, rank0_dev);
        }
        const StepInputs step_in{
            .step_id = inputs.step_id_base + chunk_idx,
            .bucket_rows = 0,  // auto-select smallest prefill bucket >= chunk.row_count
            .token_ids = inputs.token_ids.subspan(static_cast<std::size_t>(chunk.row_begin), chunk.row_count),
            .session_ids = std::span<const std::int32_t>{session_ids_buf.data(), chunk.row_count},
            .positions = {},
            .start_pos = inputs.start_pos + chunk.row_begin,
            .update_kv_reach = false,
            .skipped_for_ced = chunk.skip_upper_layers,
        };
        ++chunk_idx;

        impl_->execute_bucketed_step(
            true,
            *impl_->prefill_bufs,
            impl_->prefill_graphs,
            impl_->prefill_events,
            impl_->cfg.prefill_buckets,
            kv_cache,
            engram,
            cold_hook,
            step_in,
            chunk_head,
            tap_cfg,
            inputs.debug,
            chunk.skip_upper_layers,
            chunk.run_head,
            false);
    };

    run_ced_prefill(
        *impl_->backbone,
        *impl_->prefill_bufs,
        kv_cache,
        engram,
        cold_hook,
        kv_reach,
        session_id,
        inputs,
        head_out,
        ced_cfg,
        dspark_taps_out,
        stats_out,
        &chunk_exec);
}

void GraphRunner::run_prefill(
    KvCache& kv_cache,
    engram::EngramStreamer& engram,
    ColdExpertHook& cold_hook,
    KvReach* kv_reach,
    int session_id,
    const PrefillInputs& inputs,
    const HeadOutputs& head_out,
    const CedConfig& ced_cfg,
    Tensor* dspark_taps_out,
    CedStats* stats_out) {
    run_prefill(
        kv_cache, &engram, cold_hook, kv_reach, session_id, inputs, head_out, ced_cfg, dspark_taps_out, stats_out);
}

PrefillScratchLease& GraphRunner::prefill_scratch_lease() noexcept { return impl_->lease; }
const PrefillScratchLease& GraphRunner::prefill_scratch_lease() const noexcept { return impl_->lease; }
const GraphBucketConfig& GraphRunner::config() const noexcept { return impl_->cfg; }
const GraphRunnerStats& GraphRunner::stats() const noexcept { return impl_->stats; }
std::size_t GraphRunner::decode_graph_count() const noexcept { return impl_->decode_graphs.count(); }
std::size_t GraphRunner::prefill_graph_count() const noexcept { return impl_->prefill_graphs.count(); }

std::size_t GraphRunner::decode_vram_bytes(int rank) const { return impl_->lease.decode_bytes(rank); }

std::size_t GraphRunner::prefill_vram_bytes(int rank) const { return impl_->lease.allocated_tail_bytes(rank); }

const BackboneStepBuffers& GraphRunner::decode_buffers() const noexcept { return impl_->decode_bufs; }
const BackboneStepBuffers* GraphRunner::prefill_buffers() const noexcept {
    return impl_->prefill_bufs.has_value() ? &(*impl_->prefill_bufs) : nullptr;
}

}  // namespace amiom::model
