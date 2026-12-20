// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "amiom/dtype.hpp"
#include "amiom/model/kv_cache.hpp"

namespace amiom::model::detail {

inline constexpr int kMaxKvCacheSessions = 16;
inline constexpr std::size_t kKvSliceAlignment = 16u;
inline constexpr std::size_t kCompactSwaRowBytes = 528u;
inline constexpr std::size_t kCompactCompressedKvRowBytes = 288u;
inline constexpr std::size_t kCompactIndexKRowBytes = 68u;
inline constexpr std::size_t kCompactHeadDim = 512u;
inline constexpr std::size_t kCompactIndexHeadDim = 128u;
inline constexpr std::int64_t kRestoreCacheBlockTokens = 512;
inline constexpr std::int32_t kRestoreEngramHistoryTokens = 3;
inline constexpr std::int32_t kRestoreDsparkTapRows = 128;
inline constexpr std::int32_t kRestoreDsparkTapLayers = 3;

struct KvPoolSliceSpec {
    std::size_t byte_offset = 0;
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t byte_size = 0;
    DataType dtype = DataType::U8;
};

struct KvCachePlan {
    KvCacheConfig config{};
    std::uint32_t kv_format = 2;
    LayerTable layer_table;
    RestorePointLayout restore_point_layout{};
    std::int64_t kv_reach_lag = 0;

    std::size_t swa_row_bytes = 0;
    std::size_t compressed_kv_row_bytes = 0;
    std::size_t index_k_row_bytes = 0;
    std::size_t compressor_state_bytes = 0;
    double bytes_per_token_global_index = 0.0;

    std::vector<KvPoolSliceSpec> swa_slices;
    std::size_t swa_slab_bytes = 0;

    std::vector<KvPoolSliceSpec> compressed_slices;
    std::size_t compressed_slab_bytes = 0;

    std::vector<KvPoolSliceSpec> index_k_slices;
    std::size_t index_k_slab_bytes = 0;

    std::vector<KvPoolSliceSpec> compressor_state_slices;
    std::size_t compressor_state_slab_bytes = 0;

    std::vector<int> kv_source_to_group;
    std::vector<int> kv_source_to_index_slot;
    std::vector<int> kv_source_to_comp_slot;

    [[nodiscard]] std::size_t total_vram_bytes_per_rank() const noexcept {
        return swa_slab_bytes + compressed_slab_bytes + index_k_slab_bytes + compressor_state_slab_bytes;
    }
};

void validate_kv_cache_config(const ModelArgs& args, std::span<Device* const> devices, const KvCacheConfig& cfg);

[[nodiscard]] std::int64_t compute_kv_reach_lag(const ModelArgs& args);

[[nodiscard]] KvCachePlan plan_kv_cache_layout(
    const ModelArgs& args, std::span<Device* const> devices, const KvCacheConfig& cfg);

[[nodiscard]] std::vector<float> make_compressor_reset_slots(std::size_t head_dim, std::size_t slot_count);

}  // namespace amiom::model::detail
