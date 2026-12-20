// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/model/kv_reach.hpp"
#include "amiom/model/layer_table.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::model {

using ModelArgs = amiom::models::deepseek::ModelArgs;
using LayerTable = amiom::models::deepseek::LayerTable;
using KvGroup = amiom::models::deepseek::KvGroup;
using KvReach = amiom::models::deepseek::KvReach;

enum class KvMode : std::uint8_t { CompactFp4Fp8, Bf16Debug };

struct KvCacheConfig {
    int world_size = 4;               // {1, 4}; must match devices.size()
    int max_sessions = 1;             // 1..16 (4x1M, 8x500K, 16x250K envelopes)
    std::int64_t context_length = 0;  // per-Session max context positions (> 0)
    int chunk_tokens = 2048;          // chunk ring sizing forwarded to LayerTable::build
    KvMode mode = KvMode::CompactFp4Fp8;
};

struct RestorePointLayout {
    std::uint32_t kv_format = 2;                // 2 = CompactFp4Fp8, 1 = Bf16Debug
    std::int64_t cache_block_tokens = 512;      // Global+Index Cache Block span
    std::size_t cache_block_bytes = 0;          // <= 512 * 890 B = 455,680 B in CompactFp4Fp8
    std::int32_t swa_restore_layers = 40;       // L0..39 SWA ring persisted in Restore Point (Q1)
    std::int32_t swa_ring_positions = 127;      // window - 1 positions per layer
    std::size_t swa_row_bytes = 528;            // 528 B (CompactFp4Fp8) or 1024 B (Bf16Debug)
    std::size_t compressor_carry_bytes = 4096;  // per ratio-2 source {2, 8, 14} (odd positions)
    std::int32_t engram_history_tokens = 3;     // Engram look-back token IDs (kHistory = 3)
    std::int32_t dspark_tap_rows = 128;         // L37..39 4-stream mean tail rows (PSK-DS)
    std::size_t dspark_tap_bytes = 0;           // 128 * 3 * dim * 2 B (3.75 MiB at dim=5120)
};

struct KvCacheScratch {
    Tensor swa_packed;
    Tensor compressed_packed;
    Tensor index_k_packed;  // U8 [max_rows, 528|288|68]

    [[nodiscard]] static KvCacheScratch allocate(Device& dev, std::size_t max_rows, KvMode mode);
};

class KvCache {
public:
    KvCache(const ModelArgs& args, std::vector<Device*> devices, const KvCacheConfig& cfg);

    KvCache(const KvCache&) = delete;
    KvCache& operator=(const KvCache&) = delete;
    KvCache(KvCache&&) = default;
    KvCache& operator=(KvCache&&) = default;
    ~KvCache() = default;

    [[nodiscard]] std::uint32_t kv_format() const;  // 2 (Compact) or 1 (Bf16Debug)
    [[nodiscard]] KvMode mode() const;
    [[nodiscard]] double bytes_per_token_global_index() const;  // <= 890.0 in CompactFp4Fp8
    [[nodiscard]] std::size_t swa_row_bytes() const;            // 528 or 1024
    [[nodiscard]] std::size_t compressed_kv_row_bytes() const;  // 288 or 1024
    [[nodiscard]] std::size_t index_k_row_bytes() const;        // 68 or 256
    [[nodiscard]] std::size_t compressor_state_bytes() const;   // 4096 (1024 x F32)
    [[nodiscard]] const LayerTable& layer_table() const;
    [[nodiscard]] const RestorePointLayout& restore_point_layout() const;
    [[nodiscard]] std::size_t total_vram_bytes(int rank) const;

    // Per-rank replicated pool views (RowMajor, zero-copy Tensor::view())
    [[nodiscard]] Tensor swa_ring(int rank, int layer) const;
    [[nodiscard]] Tensor compressed_kv(int rank, int kv_group) const;
    [[nodiscard]] Tensor index_k(int rank, int kv_source) const;
    [[nodiscard]] Tensor compressor_state(int rank, int kv_source) const;  // [2*max_sessions, 1024] F32

    // Graph-safe preallocated pack+scatter & ratio-2 compressor pool (zero allocations)
    void write_swa_kv(
        int rank,
        int layer,
        const Tensor& bf16_kv,
        const Tensor& row_ids,
        std::int64_t row_offset,
        KvCacheScratch& scratch,
        Stream* stream = nullptr);
    void write_compressed_kv(
        int rank,
        int kv_source,
        const Tensor& bf16_latent,
        const Tensor& row_ids,
        std::int64_t row_offset,
        KvCacheScratch& scratch,
        Stream* stream = nullptr);
    void write_index_k(
        int rank,
        int kv_source,
        const Tensor& bf16_key,
        const Tensor& row_ids,
        std::int64_t row_offset,
        KvCacheScratch& scratch,
        Stream* stream = nullptr);
    void pool_compressor(
        int rank,
        int kv_source,
        const Tensor& kv_f32,
        const Tensor& score_f32,
        const Tensor& partner_batch_row,
        const Tensor& partner_state_slot,
        const Tensor& write_state_slot,
        Tensor& pooled_out,
        Stream* stream = nullptr);

    // Per-Session KvReach & carry lifecycle
    void reset_session(int session, Stream* stream = nullptr);
    void on_step_fed(int session, std::int64_t rows, bool skipped);
    void on_restored(int session, std::int64_t pos, bool with_point);
    [[nodiscard]] std::int64_t session_position(int session) const;
    [[nodiscard]] std::int64_t point_reach(int session) const;
    [[nodiscard]] std::uint32_t ring_source(int session, std::int64_t pos) const;

private:
    struct PoolSlice {
        std::size_t byte_offset = 0;
        std::size_t rows = 0;
        std::size_t cols = 0;
        std::size_t byte_size = 0;
        DataType dtype = DataType::U8;
    };

    struct RankPools {
        Tensor swa_slab;
        Tensor compressed_slab;
        Tensor index_k_slab;
        Tensor compressor_state_slab;
    };

    void check_rank(int rank) const;
    void check_stream_device(int rank, const Stream* stream, const char* op_name) const;

    KvCacheConfig config_{};
    std::uint32_t kv_format_ = 2;
    LayerTable layer_table_;
    RestorePointLayout restore_point_layout_{};
    KvReach kv_reach_;
    std::vector<Device*> devices_;

    std::size_t swa_row_bytes_ = 0;
    std::size_t compressed_kv_row_bytes_ = 0;
    std::size_t index_k_row_bytes_ = 0;
    std::size_t compressor_state_bytes_ = 0;
    double bytes_per_token_global_index_ = 0.0;

    std::vector<PoolSlice> swa_slices_;
    std::vector<PoolSlice> compressed_slices_;
    std::vector<PoolSlice> index_k_slices_;
    std::vector<PoolSlice> compressor_state_slices_;
    std::vector<int> kv_source_to_group_;
    std::vector<int> kv_source_to_index_slot_;
    std::vector<int> kv_source_to_comp_slot_;

    std::vector<RankPools> rank_pools_;
    // Persistent 2-slot (0.0f, -inf) carry reset buffer to keep async H2D transfers safe in reset_session.
    std::vector<float> reset_pair_host_;
};

}  // namespace amiom::model
