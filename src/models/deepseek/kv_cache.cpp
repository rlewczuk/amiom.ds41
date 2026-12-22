// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/kv_cache.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "amiom/ops/compressor_pool.hpp"
#include "amiom/ops/rounding.hpp"
#include "amiom/ops/row_write.hpp"

namespace amiom::model {

static_assert(detail::kCompactSwaRowBytes == ops::kSwaKvFp8RowBytes);
static_assert(detail::kCompactCompressedKvRowBytes == ops::kCompressedKvFp4RowBytes);
static_assert(detail::kCompactIndexKRowBytes == ops::kIndexKFp4RowBytes);

namespace {

[[nodiscard]] bool is_valid_kv_mode(KvMode mode) noexcept {
    return mode == KvMode::CompactFp4Fp8 || mode == KvMode::Bf16Debug;
}

[[nodiscard]] std::size_t checked_mul(std::size_t a, std::size_t b, const char* what) {
    if (a != 0u && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string("KvCache: byte size overflow computing ") + what);
    }
    return a * b;
}

[[nodiscard]] std::size_t checked_add(std::size_t a, std::size_t b, const char* what) {
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw std::overflow_error(std::string("KvCache: byte size overflow computing ") + what);
    }
    return a + b;
}

[[nodiscard]] std::size_t checked_align_up(std::size_t value, std::size_t align, const char* what) {
    const std::size_t rem = value % align;
    if (rem == 0u) {
        return value;
    }
    return checked_add(value, align - rem, what);
}

[[nodiscard]] std::size_t validate_bf16_input(
    const Tensor& input, std::size_t expected_cols, const Device& dev, const char* op_name) {
    if (!input.buffer()) {
        throw std::invalid_argument(std::string(op_name) + ": input tensor must be initialized");
    }
    if (input.layout() != StorageLayout::RowMajor) {
        throw std::invalid_argument(std::string(op_name) + ": input tensor must have RowMajor layout");
    }
    if (input.dtype() != DataType::BF16) {
        throw std::invalid_argument(
            std::string(op_name) + ": input tensor must have dtype BF16, got " +
            std::string(dtype_name(input.dtype())));
    }
    if (input.shape().rank() != 2u || input.shape()[1] != expected_cols) {
        throw std::invalid_argument(
            std::string(op_name) + ": input shape " + input.shape().to_string() + " must be [rows, " +
            std::to_string(expected_cols) + "]");
    }
    if (&input.device() != &dev) {
        throw std::invalid_argument(std::string(op_name) + ": input tensor must reside on the target rank's device");
    }
    return input.shape()[0];
}

[[nodiscard]] Tensor slice_compact_scratch(
    const Tensor& scratch_buf, std::size_t rows, std::size_t row_bytes, const Device& dev, const char* op_name) {
    if (!scratch_buf.buffer()) {
        throw std::invalid_argument(
            std::string(op_name) + ": KvCacheScratch packed buffer must be allocated for CompactFp4Fp8");
    }
    if (scratch_buf.layout() != StorageLayout::RowMajor || scratch_buf.dtype() != DataType::U8) {
        throw std::invalid_argument(std::string(op_name) + ": KvCacheScratch packed buffer must be RowMajor U8");
    }
    if (scratch_buf.shape().rank() != 2u || scratch_buf.shape()[1] != row_bytes) {
        throw std::invalid_argument(
            std::string(op_name) + ": KvCacheScratch packed buffer width must be " + std::to_string(row_bytes) +
            ", got shape " + scratch_buf.shape().to_string());
    }
    if (&scratch_buf.device() != &dev) {
        throw std::invalid_argument(
            std::string(op_name) + ": KvCacheScratch packed buffer must reside on the target rank's device");
    }
    if (rows > scratch_buf.shape()[0]) {
        throw std::invalid_argument(
            std::string(op_name) + ": batch rows (" + std::to_string(rows) + ") exceed KvCacheScratch capacity (" +
            std::to_string(scratch_buf.shape()[0]) + ")");
    }
    return scratch_buf.view(0u, Shape{rows, row_bytes}, DataType::U8, StorageLayout::RowMajor);
}

}  // namespace

namespace detail {

void validate_kv_cache_config(const ModelArgs& args, std::span<Device* const> devices, const KvCacheConfig& cfg) {
    if (cfg.world_size != 1 && cfg.world_size != 4) {
        throw std::invalid_argument("KvCacheConfig: world_size must be 1 or 4, got " + std::to_string(cfg.world_size));
    }
    if (cfg.max_sessions < 1 || cfg.max_sessions > kMaxKvCacheSessions) {
        throw std::invalid_argument(
            "KvCacheConfig: max_sessions " + std::to_string(cfg.max_sessions) + " is outside [1, " +
            std::to_string(kMaxKvCacheSessions) + "]");
    }
    if (cfg.context_length <= 0) {
        throw std::invalid_argument(
            "KvCacheConfig: context_length must be positive, got " + std::to_string(cfg.context_length));
    }
    if (cfg.chunk_tokens <= 0) {
        throw std::invalid_argument(
            "KvCacheConfig: chunk_tokens must be positive, got " + std::to_string(cfg.chunk_tokens));
    }
    if (!is_valid_kv_mode(cfg.mode)) {
        throw std::invalid_argument("KvCacheConfig: invalid KvMode");
    }
    if (devices.size() != static_cast<std::size_t>(cfg.world_size)) {
        throw std::invalid_argument(
            "KvCacheConfig: devices.size() (" + std::to_string(devices.size()) + ") must match world_size (" +
            std::to_string(cfg.world_size) + ")");
    }
    for (std::size_t i = 0; i < devices.size(); ++i) {
        if (devices[i] == nullptr) {
            throw std::invalid_argument("KvCacheConfig: devices[" + std::to_string(i) + "] is null");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (devices[i] == devices[j]) {
                throw std::invalid_argument("KvCacheConfig: duplicate Device* in devices");
            }
        }
    }

    if (args.n_layers <= 0) {
        throw std::invalid_argument("KvCache: ModelArgs::n_layers must be positive");
    }
    if (args.dim <= 0) {
        throw std::invalid_argument("KvCache: ModelArgs::dim must be positive");
    }
    if (args.head_dim <= 0) {
        throw std::invalid_argument("KvCache: ModelArgs::head_dim must be positive");
    }
    if (args.index_head_dim <= 0) {
        throw std::invalid_argument("KvCache: ModelArgs::index_head_dim must be positive");
    }
    if (args.window_size <= 1) {
        throw std::invalid_argument("KvCache: ModelArgs::window_size must be > 1");
    }
    if (args.compress_ratios.size() < static_cast<std::size_t>(args.n_layers)) {
        throw std::invalid_argument("KvCache: ModelArgs::compress_ratios has fewer entries than n_layers");
    }
    if (cfg.mode == KvMode::CompactFp4Fp8) {
        if (static_cast<std::size_t>(args.head_dim) != kCompactHeadDim) {
            throw std::invalid_argument(
                "KvCache: CompactFp4Fp8 requires head_dim == " + std::to_string(kCompactHeadDim) + ", got " +
                std::to_string(args.head_dim));
        }
        if (static_cast<std::size_t>(args.index_head_dim) != kCompactIndexHeadDim) {
            throw std::invalid_argument(
                "KvCache: CompactFp4Fp8 requires index_head_dim == " + std::to_string(kCompactIndexHeadDim) + ", got " +
                std::to_string(args.index_head_dim));
        }
    }
}

std::int64_t compute_kv_reach_lag(const ModelArgs& args) {
    try {
        const models::deepseek::SkipLayout skip = models::deepseek::skip_layout(args);
        const std::int64_t exact_tail =
            1 + (std::int64_t{args.n_layers} - skip.source) * (std::int64_t{args.window_size} - 1);
        return std::max<std::int64_t>(0, exact_tail - std::int64_t{args.window_size});
    } catch (const std::invalid_argument&) {
        return 0;
    }
}

KvCachePlan plan_kv_cache_layout(const ModelArgs& args, std::span<Device* const> devices, const KvCacheConfig& cfg) {
    validate_kv_cache_config(args, devices, cfg);

    KvCachePlan plan;
    plan.config = cfg;
    plan.layer_table = LayerTable::build(args, cfg.context_length, cfg.chunk_tokens, cfg.max_sessions);
    plan.kv_reach_lag = compute_kv_reach_lag(args);

    const std::size_t head_dim = static_cast<std::size_t>(args.head_dim);
    const std::size_t index_head_dim = static_cast<std::size_t>(args.index_head_dim);
    const bool is_compact = (cfg.mode == KvMode::CompactFp4Fp8);

    plan.kv_format = is_compact ? 2u : 1u;
    plan.swa_row_bytes =
        is_compact ? kCompactSwaRowBytes : checked_mul(head_dim, sizeof(std::uint16_t), "swa_row_bytes");
    plan.compressed_kv_row_bytes = is_compact ? kCompactCompressedKvRowBytes
                                              : checked_mul(head_dim, sizeof(std::uint16_t), "compressed_row_bytes");
    plan.index_k_row_bytes =
        is_compact ? kCompactIndexKRowBytes : checked_mul(index_head_dim, sizeof(std::uint16_t), "index_k_row_bytes");
    plan.compressor_state_bytes = checked_mul(2u * head_dim, sizeof(float), "compressor_state_bytes");

    const DataType kv_dtype = is_compact ? DataType::U8 : DataType::BF16;
    const std::size_t swa_cols = is_compact ? kCompactSwaRowBytes : head_dim;
    const std::size_t compressed_cols = is_compact ? kCompactCompressedKvRowBytes : head_dim;
    const std::size_t index_k_cols = is_compact ? kCompactIndexKRowBytes : index_head_dim;

    // Amortized Global+Index bytes/token and RestorePointLayout contract.
    std::size_t cache_block_bytes = 0;
    double bytes_per_tok = 0.0;
    for (const KvGroup& g : plan.layer_table.groups()) {
        if (g.ratio <= 0) {
            continue;
        }
        const std::size_t combined_row_bytes =
            checked_add(plan.compressed_kv_row_bytes, plan.index_k_row_bytes, "combined_row_bytes");
        bytes_per_tok += static_cast<double>(combined_row_bytes) / static_cast<double>(g.ratio);
        const std::size_t block_rows = static_cast<std::size_t>(kRestoreCacheBlockTokens / g.ratio);
        cache_block_bytes = checked_add(
            cache_block_bytes, checked_mul(block_rows, combined_row_bytes, "cache_block_bytes"), "cache_block_bytes");
    }
    plan.bytes_per_token_global_index = bytes_per_tok;

    const std::size_t dspark_tap_bytes = checked_mul(
        checked_mul(
            static_cast<std::size_t>(kRestoreDsparkTapRows),
            static_cast<std::size_t>(kRestoreDsparkTapLayers),
            "dspark_tap_rows"),
        checked_mul(static_cast<std::size_t>(args.dim), sizeof(std::uint16_t), "dspark_tap_row_bytes"),
        "dspark_tap_bytes");

    plan.restore_point_layout = RestorePointLayout{
        .kv_format = plan.kv_format,
        .cache_block_tokens = kRestoreCacheBlockTokens,
        .cache_block_bytes = cache_block_bytes,
        .swa_restore_layers = args.n_layers,
        .swa_ring_positions = args.window_size - 1,
        .swa_row_bytes = plan.swa_row_bytes,
        .compressor_carry_bytes = plan.compressor_state_bytes,
        .engram_history_tokens = kRestoreEngramHistoryTokens,
        .dspark_tap_rows = kRestoreDsparkTapRows,
        .dspark_tap_bytes = dspark_tap_bytes,
    };

    // 1. SWA ring slices (one per layer, 16-byte aligned).
    const std::size_t swa_rows_per_layer =
        static_cast<std::size_t>(plan.layer_table.chunk_ring_offset() + plan.layer_table.ring_slots());
    const std::size_t swa_layer_bytes = checked_mul(swa_rows_per_layer, plan.swa_row_bytes, "swa_layer_bytes");
    plan.swa_slices.reserve(static_cast<std::size_t>(args.n_layers));
    std::size_t swa_offset = 0;
    for (int layer = 0; layer < args.n_layers; ++layer) {
        swa_offset = checked_align_up(swa_offset, kKvSliceAlignment, "swa_offset");
        plan.swa_slices.push_back(
            KvPoolSliceSpec{
                .byte_offset = swa_offset,
                .rows = swa_rows_per_layer,
                .cols = swa_cols,
                .byte_size = swa_layer_bytes,
                .dtype = kv_dtype,
            });
        swa_offset = checked_add(swa_offset, swa_layer_bytes, "swa_slab_bytes");
    }
    plan.swa_slab_bytes = swa_offset;

    // 2. Compressed KV, Index K, and ratio-2 compressor state slices (all 16-byte aligned).
    const auto groups = plan.layer_table.groups();
    plan.compressed_slices.resize(groups.size());
    plan.kv_source_to_group.assign(static_cast<std::size_t>(args.n_layers), -1);
    plan.kv_source_to_index_slot.assign(static_cast<std::size_t>(args.n_layers), -1);
    plan.kv_source_to_comp_slot.assign(static_cast<std::size_t>(args.n_layers), -1);

    std::size_t compressed_offset = 0;
    std::size_t index_k_offset = 0;
    std::size_t comp_state_offset = 0;
    const std::size_t state_slots = static_cast<std::size_t>(plan.layer_table.state_slots());
    const std::size_t comp_state_slice_bytes =
        checked_mul(state_slots, plan.compressor_state_bytes, "comp_state_slice_bytes");

    for (std::size_t g_idx = 0; g_idx < groups.size(); ++g_idx) {
        const KvGroup& g = groups[g_idx];
        if (g.ratio <= 0) {
            continue;
        }
        const std::size_t src_idx = static_cast<std::size_t>(g.source);
        const std::size_t rows = static_cast<std::size_t>(g.compressed_rows);
        plan.kv_source_to_group[src_idx] = static_cast<int>(g_idx);

        // Compressed KV slice for kv_group g_idx.
        compressed_offset = checked_align_up(compressed_offset, kKvSliceAlignment, "compressed_offset");
        const std::size_t comp_bytes = checked_mul(rows, plan.compressed_kv_row_bytes, "compressed_slice_bytes");
        plan.compressed_slices[g_idx] = KvPoolSliceSpec{
            .byte_offset = compressed_offset,
            .rows = rows,
            .cols = compressed_cols,
            .byte_size = comp_bytes,
            .dtype = kv_dtype,
        };
        compressed_offset = checked_add(compressed_offset, comp_bytes, "compressed_slab_bytes");

        // Index K slice for kv_source g.source (aligned to 16 bytes across sources even when 68 * rows % 16 != 0).
        index_k_offset = checked_align_up(index_k_offset, kKvSliceAlignment, "index_k_offset");
        const std::size_t idx_bytes = checked_mul(rows, plan.index_k_row_bytes, "index_k_slice_bytes");
        plan.kv_source_to_index_slot[src_idx] = static_cast<int>(plan.index_k_slices.size());
        plan.index_k_slices.push_back(
            KvPoolSliceSpec{
                .byte_offset = index_k_offset,
                .rows = rows,
                .cols = index_k_cols,
                .byte_size = idx_bytes,
                .dtype = kv_dtype,
            });
        index_k_offset = checked_add(index_k_offset, idx_bytes, "index_k_slab_bytes");

        // Ratio-2 compressor carry state slice.
        if (g.ratio == 2) {
            comp_state_offset = checked_align_up(comp_state_offset, kKvSliceAlignment, "comp_state_offset");
            plan.kv_source_to_comp_slot[src_idx] = static_cast<int>(plan.compressor_state_slices.size());
            plan.compressor_state_slices.push_back(
                KvPoolSliceSpec{
                    .byte_offset = comp_state_offset,
                    .rows = state_slots,
                    .cols = 2u * head_dim,
                    .byte_size = comp_state_slice_bytes,
                    .dtype = DataType::F32,
                });
            comp_state_offset = checked_add(comp_state_offset, comp_state_slice_bytes, "compressor_state_slab_bytes");
        }
    }

    plan.compressed_slab_bytes = compressed_offset;
    plan.index_k_slab_bytes = index_k_offset;
    plan.compressor_state_slab_bytes = comp_state_offset;
    return plan;
}

std::vector<float> make_compressor_reset_slots(std::size_t head_dim, std::size_t slot_count) {
    if (head_dim == 0u) {
        throw std::invalid_argument("KvCache: make_compressor_reset_slots requires head_dim > 0");
    }
    const std::size_t stride = checked_mul(2u, head_dim, "compressor_slot_stride");
    const std::size_t total = checked_mul(slot_count, stride, "compressor_reset_slots");
    std::vector<float> out(total, 0.0f);
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (std::size_t s = 0; s < slot_count; ++s) {
        float* score_dst = out.data() + s * stride + head_dim;
        std::fill_n(score_dst, head_dim, neg_inf);
    }
    return out;
}

}  // namespace detail

KvCacheScratch KvCacheScratch::allocate(Device& dev, std::size_t max_rows, KvMode mode) {
    if (max_rows == 0u) {
        throw std::invalid_argument("KvCacheScratch::allocate: max_rows must be positive");
    }
    if (!is_valid_kv_mode(mode)) {
        throw std::invalid_argument("KvCacheScratch::allocate: invalid KvMode");
    }
    KvCacheScratch scratch;
    if (mode == KvMode::CompactFp4Fp8) {
        scratch.swa_packed = create_device_tensor(Shape{max_rows, detail::kCompactSwaRowBytes}, DataType::U8, dev);
        scratch.compressed_packed =
            create_device_tensor(Shape{max_rows, detail::kCompactCompressedKvRowBytes}, DataType::U8, dev);
        scratch.index_k_packed =
            create_device_tensor(Shape{max_rows, detail::kCompactIndexKRowBytes}, DataType::U8, dev);
    }
    return scratch;
}

KvCache::KvCache(const ModelArgs& args, std::vector<Device*> devices, const KvCacheConfig& cfg) : kv_reach_(1, 160, 0) {
    detail::KvCachePlan plan = detail::plan_kv_cache_layout(args, devices, cfg);

    config_ = plan.config;
    kv_format_ = plan.kv_format;
    layer_table_ = std::move(plan.layer_table);
    restore_point_layout_ = plan.restore_point_layout;
    kv_reach_ = KvReach(cfg.max_sessions, layer_table_.ring_slots(), plan.kv_reach_lag);
    devices_ = std::move(devices);

    swa_row_bytes_ = plan.swa_row_bytes;
    compressed_kv_row_bytes_ = plan.compressed_kv_row_bytes;
    index_k_row_bytes_ = plan.index_k_row_bytes;
    compressor_state_bytes_ = plan.compressor_state_bytes;
    bytes_per_token_global_index_ = plan.bytes_per_token_global_index;

    const auto copy_slices = [](const std::vector<detail::KvPoolSliceSpec>& src) {
        std::vector<PoolSlice> dst;
        dst.reserve(src.size());
        for (const auto& s : src) {
            dst.push_back(
                PoolSlice{
                    .byte_offset = s.byte_offset,
                    .rows = s.rows,
                    .cols = s.cols,
                    .byte_size = s.byte_size,
                    .dtype = s.dtype,
                });
        }
        return dst;
    };

    swa_slices_ = copy_slices(plan.swa_slices);
    compressed_slices_ = copy_slices(plan.compressed_slices);
    index_k_slices_ = copy_slices(plan.index_k_slices);
    compressor_state_slices_ = copy_slices(plan.compressor_state_slices);
    kv_source_to_group_ = std::move(plan.kv_source_to_group);
    kv_source_to_index_slot_ = std::move(plan.kv_source_to_index_slot);
    kv_source_to_comp_slot_ = std::move(plan.kv_source_to_comp_slot);

    const std::size_t head_dim = static_cast<std::size_t>(args.head_dim);
    reset_pair_host_ = detail::make_compressor_reset_slots(
        head_dim, static_cast<std::size_t>(models::deepseek::kCompressorCarrySlotsPerSession));

    std::vector<float> init_all_slots;
    if (!compressor_state_slices_.empty()) {
        init_all_slots =
            detail::make_compressor_reset_slots(head_dim, static_cast<std::size_t>(layer_table_.state_slots()));
    }

    rank_pools_.resize(devices_.size());
    for (std::size_t r = 0; r < devices_.size(); ++r) {
        Device& dev = *devices_[r];
        Stream& stream = dev.compute_stream();
        RankPools& pools = rank_pools_[r];

        if (plan.swa_slab_bytes > 0u) {
            pools.swa_slab = zeros(Shape{plan.swa_slab_bytes}, DataType::U8, dev, &stream);
        }
        if (plan.compressed_slab_bytes > 0u) {
            pools.compressed_slab = zeros(Shape{plan.compressed_slab_bytes}, DataType::U8, dev, &stream);
        }
        if (plan.index_k_slab_bytes > 0u) {
            pools.index_k_slab = zeros(Shape{plan.index_k_slab_bytes}, DataType::U8, dev, &stream);
        }
        if (plan.compressor_state_slab_bytes > 0u) {
            pools.compressor_state_slab =
                create_device_tensor(Shape{plan.compressor_state_slab_bytes}, DataType::U8, dev);
            const auto init_bytes = std::as_bytes(std::span<const float>{init_all_slots});
            for (const PoolSlice& slice : compressor_state_slices_) {
                Tensor st =
                    pools.compressor_state_slab.view(slice.byte_offset, Shape{slice.rows, slice.cols}, DataType::F32);
                copy_to_device(stream, init_bytes, st, 0u);
            }
        }
    }
    for (Device* dev : devices_) {
        dev->compute_stream().synchronize();
    }
}

std::uint32_t KvCache::kv_format() const { return kv_format_; }
KvMode KvCache::mode() const { return config_.mode; }
double KvCache::bytes_per_token_global_index() const { return bytes_per_token_global_index_; }
std::size_t KvCache::swa_row_bytes() const { return swa_row_bytes_; }
std::size_t KvCache::compressed_kv_row_bytes() const { return compressed_kv_row_bytes_; }
std::size_t KvCache::index_k_row_bytes() const { return index_k_row_bytes_; }
std::size_t KvCache::compressor_state_bytes() const { return compressor_state_bytes_; }
const LayerTable& KvCache::layer_table() const { return layer_table_; }
const RestorePointLayout& KvCache::restore_point_layout() const { return restore_point_layout_; }

std::size_t KvCache::total_vram_bytes(int rank) const {
    check_rank(rank);
    const RankPools& pools = rank_pools_[static_cast<std::size_t>(rank)];
    return pools.swa_slab.byte_size() + pools.compressed_slab.byte_size() + pools.index_k_slab.byte_size() +
           pools.compressor_state_slab.byte_size();
}

Tensor KvCache::swa_ring(int rank, int layer) const {
    check_rank(rank);
    if (layer < 0 || static_cast<std::size_t>(layer) >= swa_slices_.size()) {
        throw std::invalid_argument(
            "KvCache::swa_ring: layer " + std::to_string(layer) + " outside [0, " + std::to_string(swa_slices_.size()) +
            ")");
    }
    const PoolSlice& s = swa_slices_[static_cast<std::size_t>(layer)];
    return rank_pools_[static_cast<std::size_t>(rank)].swa_slab.view(
        s.byte_offset, Shape{s.rows, s.cols}, s.dtype, StorageLayout::RowMajor);
}

Tensor KvCache::compressed_kv(int rank, int kv_group) const {
    check_rank(rank);
    if (kv_group < 0 || static_cast<std::size_t>(kv_group) >= compressed_slices_.size()) {
        throw std::invalid_argument(
            "KvCache::compressed_kv: kv_group " + std::to_string(kv_group) + " outside [0, " +
            std::to_string(compressed_slices_.size()) + ")");
    }
    const PoolSlice& s = compressed_slices_[static_cast<std::size_t>(kv_group)];
    if (s.byte_size == 0u) {
        throw std::invalid_argument(
            "KvCache::compressed_kv: kv_group " + std::to_string(kv_group) + " is window-only (no compressed KV)");
    }
    return rank_pools_[static_cast<std::size_t>(rank)].compressed_slab.view(
        s.byte_offset, Shape{s.rows, s.cols}, s.dtype, StorageLayout::RowMajor);
}

Tensor KvCache::index_k(int rank, int kv_source) const {
    check_rank(rank);
    if (kv_source < 0 || static_cast<std::size_t>(kv_source) >= kv_source_to_index_slot_.size()) {
        throw std::invalid_argument(
            "KvCache::index_k: kv_source " + std::to_string(kv_source) + " outside [0, " +
            std::to_string(kv_source_to_index_slot_.size()) + ")");
    }
    const int slot = kv_source_to_index_slot_[static_cast<std::size_t>(kv_source)];
    if (slot < 0) {
        throw std::invalid_argument(
            "KvCache::index_k: layer " + std::to_string(kv_source) + " is not a KV source layer");
    }
    const PoolSlice& s = index_k_slices_[static_cast<std::size_t>(slot)];
    return rank_pools_[static_cast<std::size_t>(rank)].index_k_slab.view(
        s.byte_offset, Shape{s.rows, s.cols}, s.dtype, StorageLayout::RowMajor);
}

Tensor KvCache::compressor_state(int rank, int kv_source) const {
    check_rank(rank);
    if (kv_source < 0 || static_cast<std::size_t>(kv_source) >= kv_source_to_comp_slot_.size()) {
        throw std::invalid_argument(
            "KvCache::compressor_state: kv_source " + std::to_string(kv_source) + " outside [0, " +
            std::to_string(kv_source_to_comp_slot_.size()) + ")");
    }
    const int slot = kv_source_to_comp_slot_[static_cast<std::size_t>(kv_source)];
    if (slot < 0) {
        throw std::invalid_argument(
            "KvCache::compressor_state: layer " + std::to_string(kv_source) + " is not a ratio-2 KV source layer");
    }
    const PoolSlice& s = compressor_state_slices_[static_cast<std::size_t>(slot)];
    return rank_pools_[static_cast<std::size_t>(rank)].compressor_state_slab.view(
        s.byte_offset, Shape{s.rows, s.cols}, s.dtype, StorageLayout::RowMajor);
}

void KvCache::write_swa_kv(
    int rank,
    int layer,
    const Tensor& bf16_kv,
    const Tensor& row_ids,
    std::int64_t row_offset,
    KvCacheScratch& scratch,
    Stream* stream) {
    Tensor dst = swa_ring(rank, layer);
    check_stream_device(rank, stream, "KvCache::write_swa_kv");
    const Device& dev = *devices_[static_cast<std::size_t>(rank)];
    const std::size_t rows = validate_bf16_input(
        bf16_kv, static_cast<std::size_t>(layer_table_.args().head_dim), dev, "KvCache::write_swa_kv");

    if (config_.mode == KvMode::CompactFp4Fp8) {
        Tensor packed =
            slice_compact_scratch(scratch.swa_packed, rows, detail::kCompactSwaRowBytes, dev, "KvCache::write_swa_kv");
        ops::pack_swa_kv_rows(bf16_kv, packed, stream);
        ops::row_write(packed, row_ids, dst, row_offset, stream);
    } else {
        ops::row_write(bf16_kv, row_ids, dst, row_offset, stream);
    }
}

void KvCache::write_compressed_kv(
    int rank,
    int kv_source,
    const Tensor& bf16_latent,
    const Tensor& row_ids,
    std::int64_t row_offset,
    KvCacheScratch& scratch,
    Stream* stream) {
    check_rank(rank);
    if (kv_source < 0 || static_cast<std::size_t>(kv_source) >= kv_source_to_group_.size()) {
        throw std::invalid_argument(
            "KvCache::write_compressed_kv: kv_source " + std::to_string(kv_source) + " outside [0, " +
            std::to_string(kv_source_to_group_.size()) + ")");
    }
    const int kv_group = kv_source_to_group_[static_cast<std::size_t>(kv_source)];
    if (kv_group < 0) {
        throw std::invalid_argument(
            "KvCache::write_compressed_kv: layer " + std::to_string(kv_source) + " is not a KV source layer");
    }
    Tensor dst = compressed_kv(rank, kv_group);
    check_stream_device(rank, stream, "KvCache::write_compressed_kv");
    const Device& dev = *devices_[static_cast<std::size_t>(rank)];
    const std::size_t rows = validate_bf16_input(
        bf16_latent, static_cast<std::size_t>(layer_table_.args().head_dim), dev, "KvCache::write_compressed_kv");

    if (config_.mode == KvMode::CompactFp4Fp8) {
        Tensor packed = slice_compact_scratch(
            scratch.compressed_packed, rows, detail::kCompactCompressedKvRowBytes, dev, "KvCache::write_compressed_kv");
        ops::pack_compressed_kv_rows(bf16_latent, packed, stream);
        ops::row_write(packed, row_ids, dst, row_offset, stream);
    } else {
        ops::row_write(bf16_latent, row_ids, dst, row_offset, stream);
    }
}

void KvCache::write_index_k(
    int rank,
    int kv_source,
    const Tensor& bf16_key,
    const Tensor& row_ids,
    std::int64_t row_offset,
    KvCacheScratch& scratch,
    Stream* stream) {
    Tensor dst = index_k(rank, kv_source);
    check_stream_device(rank, stream, "KvCache::write_index_k");
    const Device& dev = *devices_[static_cast<std::size_t>(rank)];
    const std::size_t rows = validate_bf16_input(
        bf16_key, static_cast<std::size_t>(layer_table_.args().index_head_dim), dev, "KvCache::write_index_k");

    if (config_.mode == KvMode::CompactFp4Fp8) {
        Tensor packed = slice_compact_scratch(
            scratch.index_k_packed, rows, detail::kCompactIndexKRowBytes, dev, "KvCache::write_index_k");
        ops::pack_index_k_rows(bf16_key, packed, stream);
        ops::row_write(packed, row_ids, dst, row_offset, stream);
    } else {
        ops::row_write(bf16_key, row_ids, dst, row_offset, stream);
    }
}

void KvCache::pool_compressor(
    int rank,
    int kv_source,
    const Tensor& kv_f32,
    const Tensor& score_f32,
    const Tensor& partner_batch_row,
    const Tensor& partner_state_slot,
    const Tensor& write_state_slot,
    Tensor& pooled_out,
    Stream* stream) {
    Tensor state = compressor_state(rank, kv_source);
    check_stream_device(rank, stream, "KvCache::pool_compressor");
    ops::compressor_pool(
        kv_f32, score_f32, state, partner_batch_row, partner_state_slot, write_state_slot, pooled_out, stream);
}

void KvCache::reset_session(int session, Stream* stream) {
    if (session < 0 || session >= config_.max_sessions) {
        throw std::invalid_argument(
            "KvCache::reset_session: session " + std::to_string(session) + " outside [0, " +
            std::to_string(config_.max_sessions) + ")");
    }
    if (stream != nullptr) {
        const Device* stream_dev = &stream->device();
        const bool belongs = std::any_of(devices_.begin(), devices_.end(), [&](Device* d) { return d == stream_dev; });
        if (!belongs) {
            throw std::invalid_argument("KvCache::reset_session: stream does not belong to any rank in KvCache");
        }
    }

    kv_reach_.reset(session);
    if (compressor_state_slices_.empty()) {
        return;
    }

    const auto pair_bytes = std::as_bytes(std::span<const float>{reset_pair_host_});
    const std::size_t dst_byte_offset =
        static_cast<std::size_t>(session * models::deepseek::kCompressorCarrySlotsPerSession) * compressor_state_bytes_;

    for (std::size_t r = 0; r < devices_.size(); ++r) {
        Stream& target_stream =
            (stream != nullptr && &stream->device() == devices_[r]) ? *stream : devices_[r]->compute_stream();
        RankPools& pools = rank_pools_[r];
        for (const PoolSlice& s : compressor_state_slices_) {
            Tensor st = pools.compressor_state_slab.view(s.byte_offset, Shape{s.rows, s.cols}, DataType::F32);
            copy_to_device(target_stream, pair_bytes, st, dst_byte_offset);
        }
    }
}

void KvCache::on_step_fed(int session, std::int64_t rows, bool skipped) { kv_reach_.fed(session, rows, skipped); }
void KvCache::on_restored(int session, std::int64_t pos, bool with_point) {
    kv_reach_.restored(session, pos, with_point);
}
std::int64_t KvCache::session_position(int session) const { return kv_reach_.position(session); }
std::int64_t KvCache::point_reach(int session) const { return kv_reach_.point_reach(session); }
std::uint32_t KvCache::ring_source(int session, std::int64_t pos) const { return kv_reach_.source(session, pos); }

void KvCache::check_rank(int rank) const {
    if (rank < 0 || static_cast<std::size_t>(rank) >= rank_pools_.size()) {
        throw std::invalid_argument(
            "KvCache: rank " + std::to_string(rank) + " outside [0, " + std::to_string(rank_pools_.size()) + ")");
    }
}

void KvCache::check_stream_device(int rank, const Stream* stream, const char* op_name) const {
    if (stream != nullptr && &stream->device() != devices_[static_cast<std::size_t>(rank)]) {
        throw std::invalid_argument(
            std::string(op_name) + ": stream must belong to rank " + std::to_string(rank) + "'s device");
    }
}

}  // namespace amiom::model
