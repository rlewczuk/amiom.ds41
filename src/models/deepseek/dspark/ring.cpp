// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/dspark/ring.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "amiom/event.hpp"
#include "amiom/loader/quant_format.hpp"
#include "amiom/ops/linear.hpp"
#include "amiom/ops/rmsnorm.hpp"
#include "amiom/ops/rope.hpp"
#include "amiom/ops/rounding.hpp"
#include "amiom/ops/row_write.hpp"

namespace amiom::model {

namespace {

[[nodiscard]] std::int64_t floor_mod(std::int64_t value, std::int64_t mod) noexcept {
    std::int64_t r = value % mod;
    if (r < 0) {
        r += mod;
    }
    return r;
}

}  // namespace

void build_dspark_draft_topk_idxs(
    DsparkSessionCursor cursor, int window_size, int block_size, std::span<std::int32_t> out_133) {
    if (window_size <= 0 || block_size <= 0) {
        throw std::invalid_argument("build_dspark_draft_topk_idxs: window_size and block_size must be > 0");
    }
    const std::size_t w = static_cast<std::size_t>(window_size);
    const std::size_t b = static_cast<std::size_t>(block_size);
    if (out_133.size() != w + b) {
        throw std::invalid_argument(
            "build_dspark_draft_topk_idxs: output span size " + std::to_string(out_133.size()) +
            " != " + std::to_string(w + b));
    }
    const int window = window_size;
    const std::int64_t valid_len =
        std::clamp<std::int64_t>(static_cast<std::int64_t>(cursor.valid_len), 0, static_cast<std::int64_t>(window));
    for (int c = 0; c < window; ++c) {
        const std::int64_t age = floor_mod(cursor.committed_pos - 1 - static_cast<std::int64_t>(c), window);
        out_133[static_cast<std::size_t>(c)] = (age < valid_len) ? c : -1;
    }
    for (int j = 0; j < block_size; ++j) {
        out_133[w + static_cast<std::size_t>(j)] = window + j;
    }
}

namespace detail {

void validate_dspark_ring_config(
    const DsparkConfig& dspark_cfg, std::span<Device* const> devices, const DsparkRingConfig& ring_cfg) {
    if (ring_cfg.world_size != 1 && ring_cfg.world_size != 4) {
        throw std::invalid_argument(
            "DsparkRingPool: unsupported world_size=" + std::to_string(ring_cfg.world_size) + " (expected 1 or 4)");
    }
    if (devices.size() != static_cast<std::size_t>(ring_cfg.world_size)) {
        throw std::invalid_argument(
            "DsparkRingPool: devices.size()=" + std::to_string(devices.size()) +
            " does not match world_size=" + std::to_string(ring_cfg.world_size));
    }
    for (std::size_t i = 0; i < devices.size(); ++i) {
        if (devices[i] == nullptr) {
            throw std::invalid_argument("DsparkRingPool: devices[" + std::to_string(i) + "] must be non-null");
        }
        for (std::size_t j = i + 1; j < devices.size(); ++j) {
            if (devices[i] == devices[j]) {
                throw std::invalid_argument(
                    "DsparkRingPool: duplicate Device* at ranks " + std::to_string(i) + " and " + std::to_string(j));
            }
        }
    }
    if (ring_cfg.max_sessions < 1) {
        throw std::invalid_argument("DsparkRingPool: max_sessions must be >= 1");
    }
    if (dspark_cfg.num_stages != 3) {
        throw std::invalid_argument(
            "DsparkRingPool: DSpark requires num_stages == 3, got " + std::to_string(dspark_cfg.num_stages));
    }
    if (ring_cfg.window_size <= 0 || ring_cfg.window_size != dspark_cfg.window_size) {
        throw std::invalid_argument(
            "DsparkRingPool: window_size=" + std::to_string(ring_cfg.window_size) +
            " must be positive and match DsparkConfig.window_size=" + std::to_string(dspark_cfg.window_size));
    }
    if (ring_cfg.block_size <= 0 || ring_cfg.block_size != dspark_cfg.block_size) {
        throw std::invalid_argument(
            "DsparkRingPool: block_size=" + std::to_string(ring_cfg.block_size) +
            " must be positive and match DsparkConfig.block_size=" + std::to_string(dspark_cfg.block_size));
    }
    if (dspark_cfg.dim <= 0) {
        throw std::invalid_argument("DsparkRingPool: DsparkConfig.dim must be > 0");
    }
    if (dspark_cfg.head_dim != 512) {
        throw std::invalid_argument(
            "DsparkRingPool: DSpark requires head_dim == 512, got " + std::to_string(dspark_cfg.head_dim));
    }
    if (dspark_cfg.rope_head_dim != 64) {
        throw std::invalid_argument(
            "DsparkRingPool: DSpark window RoPE requires rope_head_dim == 64, got " +
            std::to_string(dspark_cfg.rope_head_dim));
    }
    if (ring_cfg.mode != DsparkKvMode::CompactFp8 && ring_cfg.mode != DsparkKvMode::Bf16Debug) {
        throw std::invalid_argument("DsparkRingPool: unknown DsparkKvMode");
    }
}

DsparkSessionCursor advance_cursor(
    const DsparkSessionCursor& old_cursor, std::int64_t start_pos, std::int32_t row_count, int window_size) {
    if (window_size <= 0) {
        throw std::invalid_argument("advance_cursor: window_size must be > 0");
    }
    if (row_count <= 0) {
        throw std::invalid_argument("advance_cursor: row_count must be > 0");
    }
    if (start_pos < 0 || old_cursor.committed_pos < 0 || old_cursor.valid_len < 0) {
        throw std::invalid_argument("advance_cursor: positions and valid_len must be >= 0");
    }
    const std::int64_t w = window_size;
    const std::int64_t rows = row_count;
    const std::int64_t old_valid = std::min<std::int64_t>(old_cursor.valid_len, w);
    std::int64_t new_committed = start_pos + rows;
    std::int64_t new_valid = 0;
    if (old_valid > 0 && start_pos == old_cursor.committed_pos) {
        new_valid = std::min(w, old_valid + rows);
    } else if (old_valid > 0 && start_pos < old_cursor.committed_pos) {
        const std::int64_t old_start = std::max<std::int64_t>(0, old_cursor.committed_pos - old_valid);
        if (start_pos >= old_start) {
            // Overlapping re-projection: keep the union end of the old valid suffix and the new rows.
            new_committed = std::max(old_cursor.committed_pos, new_committed);
            new_valid = std::min(w, std::max<std::int64_t>(0, new_committed - old_start));
        } else {
            new_valid = std::min(w, rows);
        }
    } else {
        new_valid = std::min(w, rows);
    }
    return DsparkSessionCursor{new_committed, static_cast<std::int32_t>(new_valid)};
}

DsparkSessionCursor rollback_cursor(const DsparkSessionCursor& cursor, std::int64_t new_committed_pos) {
    if (cursor.committed_pos < 0 || cursor.valid_len < 0) {
        throw std::invalid_argument("rollback_cursor: cursor positions and valid_len must be >= 0");
    }
    if (new_committed_pos < 0 || new_committed_pos > cursor.committed_pos) {
        throw std::invalid_argument(
            "rollback_cursor: new_committed_pos=" + std::to_string(new_committed_pos) +
            " must be in [0, committed_pos=" + std::to_string(cursor.committed_pos) + "]");
    }
    const std::int64_t dropped = cursor.committed_pos - new_committed_pos;
    std::int64_t valid = static_cast<std::int64_t>(cursor.valid_len) - dropped;
    valid = std::max<std::int64_t>(0, valid);
    valid = std::min<std::int64_t>(valid, std::min<std::int64_t>(cursor.valid_len, new_committed_pos));
    return DsparkSessionCursor{new_committed_pos, static_cast<std::int32_t>(valid)};
}

DsparkSessionCursor invalidate_cursor(const DsparkSessionCursor& cursor) {
    if (cursor.committed_pos < 0 || cursor.valid_len < 0) {
        throw std::invalid_argument("invalidate_cursor: cursor positions and valid_len must be >= 0");
    }
    return DsparkSessionCursor{cursor.committed_pos, 0};
}

}  // namespace detail

namespace {

using detail::advance_cursor;
using detail::invalidate_cursor;
using detail::rollback_cursor;

constexpr const char* kRingPrefix = "DsparkRingPool: ";

[[nodiscard]] std::size_t checked_mul(std::size_t a, std::size_t b, const char* what) {
    if (a != 0u && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(kRingPrefix) + "size overflow in " + what);
    }
    return a * b;
}

void require_ring_tensor(const Tensor& t, const Shape& shape, DataType dtype, const Device* dev, const char* name) {
    if (!t.buffer()) {
        throw std::invalid_argument(std::string(kRingPrefix) + name + " must be initialized");
    }
    if (t.layout() != StorageLayout::RowMajor) {
        throw std::invalid_argument(std::string(kRingPrefix) + name + " must have RowMajor layout");
    }
    if (t.shape() != shape || t.dtype() != dtype) {
        throw std::invalid_argument(
            std::string(kRingPrefix) + name + " shape/dtype mismatch: got " + t.shape().to_string() + " " +
            std::string(dtype_name(t.dtype())));
    }
    if (&t.device() != dev) {
        throw std::invalid_argument(std::string(kRingPrefix) + name + " must reside on its rank's Device");
    }
}

[[nodiscard]] int find_stream_rank(const std::vector<Device*>& devices, const Stream* stream) {
    if (stream == nullptr) {
        return -1;
    }
    for (std::size_t r = 0; r < devices.size(); ++r) {
        if (devices[r] == &stream->device()) {
            return static_cast<int>(r);
        }
    }
    throw std::invalid_argument(std::string(kRingPrefix) + "stream must belong to one of the ring's devices");
}

}  // namespace

struct DsparkRingScratch::Impl {
    struct RankScratch {
        Tensor taps;           // BF16 [max_rows, 3 * dim]
        Tensor main_proj_out;  // BF16 [max_rows, dim]
        Tensor main_x;         // BF16 [max_rows, dim]
        Tensor kv_raw;         // BF16 [max_rows, head_dim]
        Tensor kv_norm_out;    // BF16 [max_rows, head_dim]
        Tensor kv_roped;       // BF16 [max_rows, head_dim]
        Tensor kv_packed;      // U8 [max_rows, 528] in CompactFp8; empty in Bf16Debug
        Tensor cos_sin;        // F32 [max_rows, rope_head_dim]
        Tensor positions;      // I32 [max_rows] = {0, 1, ..., max_rows - 1}
        Tensor row_ids;        // I32 [max_rows] ring slot ids
        Tensor linear_ws;      // U8 [linear_workspace_bytes(max_rows, dim, 3 * dim, BF16)] or empty
    };

    std::vector<RankScratch> ranks;
    std::size_t max_rows = 0;
    DsparkConfig dspark_config{};
    DsparkKvMode mode = DsparkKvMode::CompactFp8;
};

namespace detail {

struct DsparkRingScratchAccess {
    [[nodiscard]] static bool has(const DsparkRingScratch& scratch) noexcept {
        return static_cast<bool>(scratch.impl_);
    }
    [[nodiscard]] static DsparkRingScratch::Impl& get(DsparkRingScratch& scratch) { return *scratch.impl_; }
    [[nodiscard]] static const DsparkRingScratch::Impl& get(const DsparkRingScratch& scratch) { return *scratch.impl_; }
    static void reset(DsparkRingScratch& scratch, std::unique_ptr<DsparkRingScratch::Impl> impl) {
        scratch.impl_ = std::move(impl);
    }
};

}  // namespace detail

using detail::DsparkRingScratchAccess;

DsparkRingScratch::DsparkRingScratch() = default;
DsparkRingScratch::~DsparkRingScratch() = default;
DsparkRingScratch::DsparkRingScratch(DsparkRingScratch&&) noexcept = default;
DsparkRingScratch& DsparkRingScratch::operator=(DsparkRingScratch&&) noexcept = default;

struct DsparkRingPool::Impl {
    DsparkConfig dspark_cfg{};
    DsparkRingConfig ring_cfg{};
    std::vector<Device*> devices;
    int num_stages = 0;
    int capacity = 0;
    DsparkKvMode mode = DsparkKvMode::CompactFp8;
    std::size_t row_width = 0;
    DataType row_dtype = DataType::U8;
    std::vector<std::vector<Tensor>> rings;                    // [world_size][num_stages]
    std::vector<DsparkSessionCursor> cursors;                  // [max_sessions]
    std::unique_ptr<Event> taps_ready_event;                   // rank-0 active stream -> peer transfer streams
    std::vector<std::unique_ptr<Event>> transfer_done_events;  // rank r broadcast copy on transfer stream done
    std::vector<std::unique_ptr<Event>> compute_done_events;   // rank r compute ops on rank stream done
    std::vector<std::unique_ptr<Event>> metadata_done_events;  // rank r metadata H2D copies on rank stream done
    std::vector<bool> transfer_recorded;
    std::vector<bool> compute_recorded;
    std::vector<bool> metadata_recorded;
    std::vector<std::int32_t> slot_ids_host;
    std::vector<float> cos_sin_host;

    ~Impl() {
        for (std::size_t r = 0; r < metadata_recorded.size(); ++r) {
            if (r < metadata_done_events.size() && metadata_recorded[r] && metadata_done_events[r]) {
                try {
                    metadata_done_events[r]->synchronize();
                } catch (...) {  // NOLINT(bugprone-empty-catch) -- noexcept destructor cleanup
                }
            }
        }
    }

    [[nodiscard]] Tensor session_view(int rank, int stage, int session) const {
        check_rank(rank);
        check_stage(stage);
        check_session(session);
        const Tensor& ring = rings[static_cast<std::size_t>(rank)][static_cast<std::size_t>(stage)];
        const std::size_t row_bytes = checked_mul(row_width, dtype_info(row_dtype).block_bytes, "ring row bytes");
        const std::size_t offset = checked_mul(
            checked_mul(static_cast<std::size_t>(session), static_cast<std::size_t>(capacity), "session offset"),
            row_bytes,
            "session offset");
        return ring.view(offset, Shape{static_cast<std::size_t>(capacity), row_width}, row_dtype);
    }

    void check_rank(int rank) const {
        if (rank < 0 || rank >= ring_cfg.world_size) {
            throw std::out_of_range(std::string(kRingPrefix) + "rank out of range");
        }
    }

    void check_stage(int stage) const {
        if (stage < 0 || stage >= num_stages) {
            throw std::out_of_range(std::string(kRingPrefix) + "stage out of range");
        }
    }

    void check_session(int session) const {
        if (session < 0 || session >= ring_cfg.max_sessions) {
            throw std::out_of_range(std::string(kRingPrefix) + "session out of range");
        }
    }

    void validate_weights(const DsparkWeights& weights) const {
        if (weights.world_size != ring_cfg.world_size ||
            weights.ranks.size() != static_cast<std::size_t>(ring_cfg.world_size)) {
            throw std::invalid_argument(std::string(kRingPrefix) + "weights world_size does not match ring");
        }
        if (weights.config.num_stages != dspark_cfg.num_stages || weights.config.window_size != ring_cfg.window_size ||
            weights.config.block_size != ring_cfg.block_size || weights.config.dim != dspark_cfg.dim ||
            weights.config.head_dim != dspark_cfg.head_dim ||
            weights.config.rope_head_dim != dspark_cfg.rope_head_dim) {
            throw std::invalid_argument(std::string(kRingPrefix) + "weights DsparkConfig does not match ring");
        }
        const auto dim = static_cast<std::size_t>(dspark_cfg.dim);
        const auto head_dim = static_cast<std::size_t>(dspark_cfg.head_dim);
        for (int r = 0; r < ring_cfg.world_size; ++r) {
            const auto& rw = weights.ranks[static_cast<std::size_t>(r)];
            require_ring_tensor(
                rw.main_proj,
                Shape{dim, 3u * dim},
                DataType::BF16,
                devices[static_cast<std::size_t>(r)],
                "weights.main_proj");
            require_ring_tensor(
                rw.main_norm, Shape{dim}, DataType::F32, devices[static_cast<std::size_t>(r)], "weights.main_norm");
            for (int s = 0; s < num_stages; ++s) {
                const auto& sw = rw.stages[static_cast<std::size_t>(s)];
                if (sw.wkv.kind != DenseMatrixWeight::Kind::Bf16 || sw.wkv.dtype() != DataType::BF16 ||
                    sw.wkv.shape() != Shape{head_dim, dim}) {
                    throw std::invalid_argument(
                        std::string(kRingPrefix) + "stage wkv must be BF16 [" + std::to_string(head_dim) + ", " +
                        std::to_string(dim) + "]");
                }
                if (sw.wkv.device() != devices[static_cast<std::size_t>(r)]) {
                    throw std::invalid_argument(std::string(kRingPrefix) + "stage wkv device mismatch");
                }
                require_ring_tensor(
                    sw.kv_norm,
                    Shape{head_dim},
                    DataType::F32,
                    devices[static_cast<std::size_t>(r)],
                    "weights.stage.kv_norm");
            }
        }
    }

    void validate_scratch(const DsparkRingScratch& scratch) const {
        if (!DsparkRingScratchAccess::has(scratch)) {
            throw std::invalid_argument(std::string(kRingPrefix) + "scratch must be allocated");
        }
        const auto& si = DsparkRingScratchAccess::get(scratch);
        if (si.ranks.size() != static_cast<std::size_t>(ring_cfg.world_size) || si.max_rows == 0u) {
            throw std::invalid_argument(std::string(kRingPrefix) + "scratch world_size or max_rows mismatch");
        }
        if (si.mode != mode || si.dspark_config.num_stages != dspark_cfg.num_stages ||
            si.dspark_config.dim != dspark_cfg.dim || si.dspark_config.head_dim != dspark_cfg.head_dim ||
            si.dspark_config.rope_head_dim != dspark_cfg.rope_head_dim) {
            throw std::invalid_argument(std::string(kRingPrefix) + "scratch config/mode does not match ring");
        }
        const auto dim = static_cast<std::size_t>(dspark_cfg.dim);
        const auto head_dim = static_cast<std::size_t>(dspark_cfg.head_dim);
        const auto rope_dim = static_cast<std::size_t>(dspark_cfg.rope_head_dim);
        const auto max_rows = si.max_rows;
        const std::size_t ws_bytes = ops::linear_workspace_bytes(max_rows, dim, 3u * dim, DataType::BF16);
        for (int r = 0; r < ring_cfg.world_size; ++r) {
            const auto& rs = si.ranks[static_cast<std::size_t>(r)];
            Device* dev = devices[static_cast<std::size_t>(r)];
            require_ring_tensor(rs.taps, Shape{max_rows, 3u * dim}, DataType::BF16, dev, "scratch.taps");
            require_ring_tensor(rs.main_proj_out, Shape{max_rows, dim}, DataType::BF16, dev, "scratch.main_proj_out");
            require_ring_tensor(rs.main_x, Shape{max_rows, dim}, DataType::BF16, dev, "scratch.main_x");
            require_ring_tensor(rs.kv_raw, Shape{max_rows, head_dim}, DataType::BF16, dev, "scratch.kv_raw");
            require_ring_tensor(rs.kv_norm_out, Shape{max_rows, head_dim}, DataType::BF16, dev, "scratch.kv_norm_out");
            require_ring_tensor(rs.kv_roped, Shape{max_rows, head_dim}, DataType::BF16, dev, "scratch.kv_roped");
            if (mode == DsparkKvMode::CompactFp8) {
                require_ring_tensor(
                    rs.kv_packed, Shape{max_rows, ops::kSwaKvFp8RowBytes}, DataType::U8, dev, "scratch.kv_packed");
            }
            require_ring_tensor(rs.cos_sin, Shape{max_rows, rope_dim}, DataType::F32, dev, "scratch.cos_sin");
            require_ring_tensor(rs.positions, Shape{max_rows}, DataType::I32, dev, "scratch.positions");
            require_ring_tensor(rs.row_ids, Shape{max_rows}, DataType::I32, dev, "scratch.row_ids");
            if (ws_bytes > 0u) {
                require_ring_tensor(rs.linear_ws, Shape{ws_bytes}, DataType::U8, dev, "scratch.linear_ws");
            }
        }
    }

    void update(
        const DsparkWeights& weights,
        std::span<const DsparkContextUpdate> updates,
        const Tensor& taps_rank0,
        DsparkRingScratch& scratch,
        Stream* stream) {
        validate_weights(weights);
        validate_scratch(scratch);
        auto& sc = DsparkRingScratchAccess::get(scratch);

        const auto dim = static_cast<std::size_t>(dspark_cfg.dim);
        const auto head_dim = static_cast<std::size_t>(dspark_cfg.head_dim);
        const auto rope_dim = static_cast<std::size_t>(dspark_cfg.rope_head_dim);
        const int window = ring_cfg.window_size;
        const int ws = ring_cfg.world_size;

        if (!taps_rank0.buffer()) {
            throw std::invalid_argument(std::string(kRingPrefix) + "taps tensor must be initialized");
        }
        if (taps_rank0.layout() != StorageLayout::RowMajor || taps_rank0.dtype() != DataType::BF16 ||
            taps_rank0.shape().rank() != 2u || taps_rank0.shape()[1] != 3u * dim) {
            throw std::invalid_argument(
                std::string(kRingPrefix) + "taps must be RowMajor BF16 [R, " + std::to_string(3u * dim) + "]");
        }
        if (&taps_rank0.device() != devices[0]) {
            throw std::invalid_argument(std::string(kRingPrefix) + "taps must reside on rank 0's Device");
        }
        const std::size_t tap_rows = taps_rank0.shape()[0];

        std::size_t total_rows = 0;
        for (const auto& u : updates) {
            check_session(u.session_id);
            if (u.row_count <= 0 || u.row_count > window) {
                throw std::invalid_argument(std::string(kRingPrefix) + "update row_count must be in [1, window_size]");
            }
            if (u.start_pos < 0 || u.tap_row_offset < 0 || static_cast<std::size_t>(u.tap_row_offset) > tap_rows ||
                static_cast<std::size_t>(u.row_count) > tap_rows - static_cast<std::size_t>(u.tap_row_offset)) {
                throw std::invalid_argument(std::string(kRingPrefix) + "update row range is out of bounds");
            }
            total_rows += static_cast<std::size_t>(u.row_count);
            if (total_rows > sc.max_rows) {
                throw std::invalid_argument(
                    std::string(kRingPrefix) + "batched row_count " + std::to_string(total_rows) +
                    " exceeds scratch max_rows " + std::to_string(sc.max_rows));
            }
        }
        if (updates.empty()) {
            return;
        }

        const int stream_rank = find_stream_rank(devices, stream);
        auto rank_stream = [&](int r) -> Stream& {
            if (r == stream_rank) {
                return *stream;
            }
            return devices[static_cast<std::size_t>(r)]->compute_stream();
        };

        // Host staging buffers persist in the pool; wait for any previous H2D copies to read them first.
        for (int r = 0; r < ws; ++r) {
            const auto ru = static_cast<std::size_t>(r);
            if (metadata_recorded[ru]) {
                metadata_done_events[ru]->synchronize();
                metadata_recorded[ru] = false;
            }
        }

        // Build host slot ids and one window-RoPE table per contiguous update range.
        const std::size_t cos_sin_elems = checked_mul(total_rows, rope_dim, "cos_sin host");
        if (slot_ids_host.size() != total_rows) {
            slot_ids_host.resize(total_rows);
        }
        if (cos_sin_host.size() != cos_sin_elems) {
            cos_sin_host.resize(cos_sin_elems);
        }
        {
            std::size_t row = 0;
            for (const auto& u : updates) {
                const auto count = static_cast<std::size_t>(u.row_count);
                const auto start = static_cast<std::size_t>(u.start_pos);
                const std::vector<float> table =
                    ops::build_rope_cos_sin_host(start, start + count, ops::RopeTableConfig::window());
                if (table.size() != checked_mul(count, rope_dim, "cos_sin table")) {
                    throw std::logic_error(std::string(kRingPrefix) + "RoPE table size mismatch");
                }
                std::memcpy(cos_sin_host.data() + row * rope_dim, table.data(), table.size() * sizeof(float));
                for (std::size_t j = 0; j < count; ++j) {
                    slot_ids_host[row + j] = static_cast<std::int32_t>((start + j) % static_cast<std::size_t>(window));
                }
                row += count;
            }
        }

        // Order this call's streams after the previous call's work before reusing scratch buffers.
        for (int r = 0; r < ws; ++r) {
            const auto ru = static_cast<std::size_t>(r);
            if (compute_recorded[ru]) {
                compute_done_events[ru]->wait(rank_stream(r));
            }
        }
        // Peer broadcast transfers read rank-0 taps; finish them before overwriting the source.
        for (int r = 1; r < ws; ++r) {
            const auto ru = static_cast<std::size_t>(r);
            if (transfer_recorded[ru]) {
                transfer_done_events[ru]->wait(rank_stream(0));
            }
        }

        // Gather rank-0 input rows into scratch.taps.
        const std::size_t row_elems_3d = 3u * dim;
        const std::size_t tap_row_bytes = checked_mul(row_elems_3d, sizeof(std::uint16_t), "tap row bytes");
        std::size_t cumulative = 0;
        for (const auto& u : updates) {
            const std::size_t dst_row = cumulative;
            const std::size_t src_row = static_cast<std::size_t>(u.tap_row_offset);
            const auto count = static_cast<std::size_t>(u.row_count);
            Tensor src_view = taps_rank0.view(src_row * tap_row_bytes, Shape{count, row_elems_3d}, DataType::BF16);
            Tensor dst_view =
                sc.ranks[0].taps.view(dst_row * tap_row_bytes, Shape{count, row_elems_3d}, DataType::BF16);
            copy_peer(src_view, dst_view, rank_stream(0));
            cumulative += count;
        }

        if (ws > 1) {
            taps_ready_event->record(rank_stream(0));
            for (int r = 1; r < ws; ++r) {
                const auto ru = static_cast<std::size_t>(r);
                Device* dev = devices[ru];
                Stream& xfer = dev->transfer_stream();
                if (compute_recorded[ru]) {
                    compute_done_events[ru]->wait(xfer);
                }
                taps_ready_event->wait(xfer);
                Tensor src_view = sc.ranks[0].taps.view(0u, Shape{total_rows, row_elems_3d}, DataType::BF16);
                Tensor dst_view = sc.ranks[ru].taps.view(0u, Shape{total_rows, row_elems_3d}, DataType::BF16);
                copy_peer(src_view, dst_view, xfer);
                transfer_done_events[ru]->record(xfer);
                transfer_recorded[ru] = true;
                transfer_done_events[ru]->wait(rank_stream(r));
            }
        }

        for (int r = 0; r < ws; ++r) {
            const auto ru = static_cast<std::size_t>(r);
            Stream& s = rank_stream(r);
            auto& rs = sc.ranks[ru];
            const auto bytes_cs = std::as_bytes(std::span<const float>{cos_sin_host.data(), total_rows * rope_dim});
            copy_to_device(s, bytes_cs, rs.cos_sin, 0u);
            const auto bytes_ids = std::as_bytes(std::span<const std::int32_t>{slot_ids_host.data(), total_rows});
            copy_to_device(s, bytes_ids, rs.row_ids, 0u);
            metadata_done_events[ru]->record(s);
            metadata_recorded[ru] = true;

            const auto& rw = weights.ranks[ru];
            Tensor taps_view = rs.taps.view(0u, Shape{total_rows, row_elems_3d}, DataType::BF16);
            Tensor main_proj_out = rs.main_proj_out.view(0u, Shape{total_rows, dim}, DataType::BF16);
            Tensor main_x = rs.main_x.view(0u, Shape{total_rows, dim}, DataType::BF16);
            Tensor positions_view = rs.positions.view(0u, Shape{total_rows}, DataType::I32);
            Tensor cos_sin_view = rs.cos_sin.view(0u, Shape{total_rows, rope_dim}, DataType::F32);
            Tensor row_ids_view = rs.row_ids.view(0u, Shape{total_rows}, DataType::I32);
            Tensor* ws_ptr = rs.linear_ws.buffer() ? &rs.linear_ws : nullptr;

            ops::linear(taps_view, rw.main_proj, main_proj_out, &s, ws_ptr);
            ops::rmsnorm(main_proj_out, rw.main_norm, main_x, dspark_cfg.rms_norm_eps, &s);

            for (int stage = 0; stage < num_stages; ++stage) {
                const auto& sw = rw.stages[static_cast<std::size_t>(stage)];
                Tensor kv_raw = rs.kv_raw.view(0u, Shape{total_rows, head_dim}, DataType::BF16);
                Tensor kv_norm_out = rs.kv_norm_out.view(0u, Shape{total_rows, head_dim}, DataType::BF16);
                Tensor kv_roped = rs.kv_roped.view(0u, Shape{total_rows, head_dim}, DataType::BF16);

                ops::linear(main_x, sw.wkv.raw, kv_raw, &s, ws_ptr);
                ops::rmsnorm(kv_raw, sw.kv_norm, kv_norm_out, dspark_cfg.rms_norm_eps, &s);
                ops::rope(kv_norm_out, cos_sin_view, positions_view, kv_roped, false, &s);

                Tensor payload = kv_roped;
                std::size_t payload_width = head_dim;
                std::size_t payload_row_bytes = checked_mul(head_dim, sizeof(std::uint16_t), "bf16 kv row bytes");
                if (mode == DsparkKvMode::CompactFp8) {
                    Tensor packed = rs.kv_packed.view(0u, Shape{total_rows, ops::kSwaKvFp8RowBytes}, DataType::U8);
                    ops::pack_swa_kv_rows(kv_roped, packed, &s);
                    payload = packed;
                    payload_width = ops::kSwaKvFp8RowBytes;
                    payload_row_bytes = ops::kSwaKvFp8RowBytes;
                }

                std::size_t row_offset = 0;
                for (const auto& u : updates) {
                    const auto count = static_cast<std::size_t>(u.row_count);
                    Tensor payload_u =
                        payload.view(row_offset * payload_row_bytes, Shape{count, payload_width}, payload.dtype());
                    Tensor ids_u = row_ids_view.view(row_offset * sizeof(std::int32_t), Shape{count}, DataType::I32);
                    Tensor ring_u = session_view(r, stage, u.session_id);
                    ops::row_write(payload_u, ids_u, ring_u, 0, &s);
                    ops::row_write(payload_u, ids_u, ring_u, window, &s);
                    row_offset += count;
                }
            }
            compute_done_events[ru]->record(s);
            compute_recorded[ru] = true;
        }

        for (const auto& u : updates) {
            auto& cursor = cursors[static_cast<std::size_t>(u.session_id)];
            cursor = advance_cursor(cursor, u.start_pos, u.row_count, window);
        }
    }
};

DsparkRingScratch DsparkRingScratch::allocate(
    std::vector<Device*> devices, std::size_t max_rows, const DsparkConfig& cfg, DsparkKvMode mode) {
    const DsparkRingConfig ring_cfg{
        .world_size = static_cast<int>(devices.size()),
        .max_sessions = 1,
        .window_size = cfg.window_size,
        .block_size = cfg.block_size,
        .mode = mode,
    };
    detail::validate_dspark_ring_config(cfg, std::span<Device* const>{devices.data(), devices.size()}, ring_cfg);
    if (max_rows == 0u) {
        throw std::invalid_argument(std::string(kRingPrefix) + "max_rows must be > 0");
    }
    const auto dim = static_cast<std::size_t>(cfg.dim);
    const auto head_dim = static_cast<std::size_t>(cfg.head_dim);
    const auto rope_dim = static_cast<std::size_t>(cfg.rope_head_dim);
    const std::size_t ws_bytes = ops::linear_workspace_bytes(max_rows, dim, 3u * dim, DataType::BF16);

    DsparkRingScratch scratch;
    DsparkRingScratchAccess::reset(scratch, std::make_unique<DsparkRingScratch::Impl>());
    auto& si = DsparkRingScratchAccess::get(scratch);
    si.max_rows = max_rows;
    si.dspark_config = cfg;
    si.mode = mode;
    si.ranks.resize(devices.size());
    std::vector<std::int32_t> positions(max_rows);
    for (std::size_t i = 0; i < max_rows; ++i) {
        positions[i] = static_cast<std::int32_t>(i);
    }
    for (std::size_t r = 0; r < devices.size(); ++r) {
        Device& dev = *devices[r];
        auto& rs = si.ranks[r];
        rs.taps = create_device_tensor(Shape{max_rows, 3u * dim}, DataType::BF16, dev);
        rs.main_proj_out = create_device_tensor(Shape{max_rows, dim}, DataType::BF16, dev);
        rs.main_x = create_device_tensor(Shape{max_rows, dim}, DataType::BF16, dev);
        rs.kv_raw = create_device_tensor(Shape{max_rows, head_dim}, DataType::BF16, dev);
        rs.kv_norm_out = create_device_tensor(Shape{max_rows, head_dim}, DataType::BF16, dev);
        rs.kv_roped = create_device_tensor(Shape{max_rows, head_dim}, DataType::BF16, dev);
        if (mode == DsparkKvMode::CompactFp8) {
            rs.kv_packed = create_device_tensor(Shape{max_rows, ops::kSwaKvFp8RowBytes}, DataType::U8, dev);
        }
        rs.cos_sin = create_device_tensor(Shape{max_rows, rope_dim}, DataType::F32, dev);
        rs.positions = create_device_tensor(Shape{max_rows}, DataType::I32, dev);
        rs.row_ids = create_device_tensor(Shape{max_rows}, DataType::I32, dev);
        if (ws_bytes > 0u) {
            rs.linear_ws = create_device_tensor(Shape{ws_bytes}, DataType::U8, dev);
        }
        Stream& comp = dev.compute_stream();
        copy_to_device(comp, std::as_bytes(std::span<const std::int32_t>{positions}), rs.positions, 0u);
        comp.synchronize();
    }
    return scratch;
}

DsparkRingPool::DsparkRingPool(
    const DsparkConfig& dspark_cfg, std::vector<Device*> devices, const DsparkRingConfig& ring_cfg) {
    detail::validate_dspark_ring_config(dspark_cfg, std::span<Device* const>{devices.data(), devices.size()}, ring_cfg);
    impl_ = std::make_unique<Impl>();
    impl_->dspark_cfg = dspark_cfg;
    impl_->ring_cfg = ring_cfg;
    impl_->devices = std::move(devices);
    impl_->num_stages = dspark_cfg.num_stages;
    impl_->capacity = 2 * ring_cfg.window_size;
    impl_->mode = ring_cfg.mode;
    impl_->row_dtype = (ring_cfg.mode == DsparkKvMode::CompactFp8) ? DataType::U8 : DataType::BF16;
    impl_->row_width = (ring_cfg.mode == DsparkKvMode::CompactFp8) ? ops::kSwaKvFp8RowBytes
                                                                   : static_cast<std::size_t>(dspark_cfg.head_dim);

    const auto ws = static_cast<std::size_t>(ring_cfg.world_size);
    for (std::size_t i = 0; i < ws; ++i) {
        for (std::size_t j = 0; j < ws; ++j) {
            if (i != j) {
                (void)impl_->devices[i]->enable_peer_access(*impl_->devices[j]);
            }
        }
    }

    impl_->rings.resize(ws);
    for (std::size_t r = 0; r < ws; ++r) {
        impl_->rings[r].resize(static_cast<std::size_t>(impl_->num_stages));
        for (int s = 0; s < impl_->num_stages; ++s) {
            impl_->rings[r][static_cast<std::size_t>(s)] = zeros(
                Shape{
                    static_cast<std::size_t>(ring_cfg.max_sessions) * static_cast<std::size_t>(impl_->capacity),
                    impl_->row_width},
                impl_->row_dtype,
                *impl_->devices[r],
                &impl_->devices[r]->compute_stream());
        }
        // Order the async zeroing before any caller-supplied stream writes to the ring.
        impl_->devices[r]->compute_stream().synchronize();
    }
    impl_->cursors.assign(static_cast<std::size_t>(ring_cfg.max_sessions), DsparkSessionCursor{});
    impl_->taps_ready_event = std::make_unique<Event>(*impl_->devices[0], false);
    impl_->transfer_done_events.reserve(ws);
    impl_->compute_done_events.reserve(ws);
    impl_->metadata_done_events.reserve(ws);
    for (std::size_t r = 0; r < ws; ++r) {
        impl_->transfer_done_events.push_back(std::make_unique<Event>(*impl_->devices[r], false));
        impl_->compute_done_events.push_back(std::make_unique<Event>(*impl_->devices[r], false));
        impl_->metadata_done_events.push_back(std::make_unique<Event>(*impl_->devices[r], false));
    }
    impl_->transfer_recorded.assign(ws, false);
    impl_->compute_recorded.assign(ws, false);
    impl_->metadata_recorded.assign(ws, false);
}

DsparkRingPool::~DsparkRingPool() = default;
DsparkRingPool::DsparkRingPool(DsparkRingPool&&) noexcept = default;
DsparkRingPool& DsparkRingPool::operator=(DsparkRingPool&&) noexcept = default;

void DsparkRingPool::update_context_from_taps(
    const DsparkWeights& weights,
    int session,
    std::int64_t start_pos,
    const Tensor& l37_39_taps_rank0,
    DsparkRingScratch& scratch,
    Stream* stream) {
    if (l37_39_taps_rank0.shape().rank() != 2u || l37_39_taps_rank0.shape()[0] == 0u ||
        l37_39_taps_rank0.shape()[0] > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(std::string(kRingPrefix) + "taps must be a non-empty rank-2 tensor");
    }
    const DsparkContextUpdate update{
        .session_id = session,
        .start_pos = start_pos,
        .tap_row_offset = 0,
        .row_count = static_cast<std::int32_t>(l37_39_taps_rank0.shape()[0]),
    };
    update_context_batch(
        weights, std::span<const DsparkContextUpdate>{&update, 1u}, l37_39_taps_rank0, scratch, stream);
}

void DsparkRingPool::update_context_batch(
    const DsparkWeights& weights,
    std::span<const DsparkContextUpdate> updates,
    const Tensor& l37_39_taps_rank0,
    DsparkRingScratch& scratch,
    Stream* stream) {
    impl_->update(weights, updates, l37_39_taps_rank0, scratch, stream);
}

void DsparkRingPool::prime_prompt_tail_128(
    const DsparkWeights& weights,
    int session,
    std::int64_t prompt_len,
    const Tensor& tail_taps_rank0,
    DsparkRingScratch& scratch,
    Stream* stream) {
    impl_->check_session(session);
    if (prompt_len < 0) {
        throw std::invalid_argument(std::string(kRingPrefix) + "prompt_len must be >= 0");
    }
    impl_->validate_weights(weights);
    impl_->validate_scratch(scratch);
    const auto dim = static_cast<std::size_t>(impl_->dspark_cfg.dim);
    const auto n = static_cast<std::size_t>(std::min<std::int64_t>(prompt_len, impl_->ring_cfg.window_size));
    if (n > DsparkRingScratchAccess::get(scratch).max_rows) {
        throw std::invalid_argument(std::string(kRingPrefix) + "prime rows exceed scratch max_rows");
    }
    const bool initialized = static_cast<bool>(tail_taps_rank0.buffer());
    if (tail_taps_rank0.layout() != StorageLayout::RowMajor || tail_taps_rank0.dtype() != DataType::BF16 ||
        tail_taps_rank0.shape().rank() != 2u || tail_taps_rank0.shape()[0] != n ||
        tail_taps_rank0.shape()[1] != 3u * dim || (n > 0u && !initialized)) {
        throw std::invalid_argument(
            std::string(kRingPrefix) + "prime_prompt_tail_128 expects RowMajor BF16 [" + std::to_string(n) + ", " +
            std::to_string(3u * dim) + "]");
    }
    if (initialized && &tail_taps_rank0.device() != impl_->devices[0]) {
        throw std::invalid_argument(std::string(kRingPrefix) + "prime taps must reside on rank 0's Device");
    }
    if (n == 0u) {
        impl_->cursors[static_cast<std::size_t>(session)] = DsparkSessionCursor{};
        return;
    }
    (void)find_stream_rank(impl_->devices, stream);
    impl_->cursors[static_cast<std::size_t>(session)] = DsparkSessionCursor{};
    const DsparkContextUpdate update{
        .session_id = session,
        .start_pos = prompt_len - static_cast<std::int64_t>(n),
        .tap_row_offset = 0,
        .row_count = static_cast<std::int32_t>(n),
    };
    impl_->update(weights, std::span<const DsparkContextUpdate>{&update, 1u}, tail_taps_rank0, scratch, stream);
}

void DsparkRingPool::restore_from_prompt_cache_taps(
    const DsparkWeights& weights,
    int session,
    std::int64_t restored_pos,
    const Tensor& cached_taps_rank0,
    DsparkRingScratch& scratch,
    Stream* stream) {
    impl_->check_session(session);
    if (restored_pos < 0) {
        throw std::invalid_argument(std::string(kRingPrefix) + "restored_pos must be >= 0");
    }
    impl_->validate_weights(weights);
    impl_->validate_scratch(scratch);
    const auto dim = static_cast<std::size_t>(impl_->dspark_cfg.dim);
    constexpr std::size_t kPromptCacheTapRows = 128u;
    if (!cached_taps_rank0.buffer() || cached_taps_rank0.layout() != StorageLayout::RowMajor ||
        cached_taps_rank0.dtype() != DataType::BF16 || cached_taps_rank0.shape().rank() != 2u ||
        cached_taps_rank0.shape()[0] != kPromptCacheTapRows || cached_taps_rank0.shape()[1] != 3u * dim) {
        throw std::invalid_argument(
            std::string(kRingPrefix) + "restore_from_prompt_cache_taps expects the exact 128-row RowMajor BF16 [" +
            std::to_string(kPromptCacheTapRows) + ", " + std::to_string(3u * dim) + "] slot");
    }
    if (&cached_taps_rank0.device() != impl_->devices[0]) {
        throw std::invalid_argument(std::string(kRingPrefix) + "cached taps must reside on rank 0's Device");
    }
    const auto n = static_cast<std::size_t>(std::min<std::int64_t>(restored_pos, impl_->ring_cfg.window_size));
    if (n > DsparkRingScratchAccess::get(scratch).max_rows) {
        throw std::invalid_argument(std::string(kRingPrefix) + "restore rows exceed scratch max_rows");
    }
    if (n == 0u) {
        impl_->cursors[static_cast<std::size_t>(session)] = DsparkSessionCursor{};
        return;
    }
    (void)find_stream_rank(impl_->devices, stream);
    impl_->cursors[static_cast<std::size_t>(session)] = DsparkSessionCursor{};
    const Tensor first_n = cached_taps_rank0.view(0u, Shape{n, 3u * dim}, DataType::BF16);
    const DsparkContextUpdate update{
        .session_id = session,
        .start_pos = restored_pos - static_cast<std::int64_t>(n),
        .tap_row_offset = 0,
        .row_count = static_cast<std::int32_t>(n),
    };
    impl_->update(weights, std::span<const DsparkContextUpdate>{&update, 1u}, first_n, scratch, stream);
}

void DsparkRingPool::rollback_to_accepted(int session, std::int64_t new_committed_pos) {
    impl_->check_session(session);
    impl_->cursors[static_cast<std::size_t>(session)] =
        rollback_cursor(impl_->cursors[static_cast<std::size_t>(session)], new_committed_pos);
}

void DsparkRingPool::invalidate_on_skip(int session) {
    impl_->check_session(session);
    impl_->cursors[static_cast<std::size_t>(session)] =
        invalidate_cursor(impl_->cursors[static_cast<std::size_t>(session)]);
}

void DsparkRingPool::reset_session(int session) {
    impl_->check_session(session);
    impl_->cursors[static_cast<std::size_t>(session)] = DsparkSessionCursor{};
}

void DsparkRingPool::build_draft_topk_idxs(int session, std::span<std::int32_t> out_133) const {
    impl_->check_session(session);
    build_dspark_draft_topk_idxs(
        impl_->cursors[static_cast<std::size_t>(session)],
        impl_->ring_cfg.window_size,
        impl_->ring_cfg.block_size,
        out_133);
}

Tensor DsparkRingPool::stage_ring(int rank, int stage) const {
    impl_->check_rank(rank);
    impl_->check_stage(stage);
    return impl_->rings[static_cast<std::size_t>(rank)][static_cast<std::size_t>(stage)];
}

Tensor DsparkRingPool::session_ring_view(int rank, int stage, int session) const {
    return impl_->session_view(rank, stage, session);
}

DsparkSessionCursor DsparkRingPool::cursor(int session) const {
    impl_->check_session(session);
    return impl_->cursors[static_cast<std::size_t>(session)];
}

std::size_t DsparkRingPool::total_vram_bytes(int rank) const {
    impl_->check_rank(rank);
    std::size_t total = 0;
    for (const auto& ring : impl_->rings[static_cast<std::size_t>(rank)]) {
        total += ring.byte_size();
    }
    return total;
}

DsparkKvMode DsparkRingPool::mode() const { return impl_->mode; }

const DsparkRingConfig& DsparkRingPool::config() const { return impl_->ring_cfg; }

}  // namespace amiom::model
