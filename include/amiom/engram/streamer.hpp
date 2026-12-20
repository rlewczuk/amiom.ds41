// SPDX-License-Identifier: Apache-2.0

// Asynchronous NVMe Engram streaming subsystem:
//   - IoUringReader: direct Linux <linux/io_uring.h> O_DIRECT reader with pread fallback (zero liburing)
//   - RowCache: bounded 4-way set-associative raw-row cache with Count-Min Sketch admission & pinning
//   - EngramStreamer: background worker with L1-before-L14 priority credits, row & 4 KiB page dedup,
//     multi-generation host-pinned staging, and per-layer async H2D Event synchronization.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/device.hpp"
#include "amiom/engram/policy.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::engram {

class IoUringReader;

namespace detail {
struct StreamerAccess;
[[nodiscard]] std::unique_ptr<IoUringReader> make_pread_fallback_reader(std::uint32_t queue_depth);
}  // namespace detail

struct EngramStreamConfig {
    std::uint32_t queue_depth = 128;           // io_uring QD (target 64..128)
    std::uint32_t l1_priority_credits = 96;    // reserved credits keeping L1 ahead of L14
    std::size_t row_cache_bytes = 8ULL << 30;  // ~8 GiB bounded host RowCache
    int num_staging_generations = 2;           // >= 2 rotating pinned+device staging rings
    bool use_o_direct = true;                  // aligned O_DIRECT with buffered fallback
    std::size_t max_rows = 2048;               // preallocated [max_rows, 6144] BF16 capacity
};

struct RowCacheStats {
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t evictions = 0;
    std::uint64_t admissions = 0;
    std::uint64_t rejected_admissions = 0;
    std::size_t entries = 0;
    std::size_t capacity_entries = 0;
    std::size_t bytes_used = 0;
};

class RowCache {
public:
    RowCache(std::size_t budget_bytes, std::size_t max_row_bytes);
    ~RowCache();
    RowCache(const RowCache&) = delete;
    RowCache& operator=(const RowCache&) = delete;

    // 4-way set-associative lookup; pins entry on hit until unpin().
    bool lookup_and_pin(
        std::uint8_t table_idx, std::uint32_t row_id, std::span<std::byte> out_raw, std::uint64_t& pin_handle);
    void unpin(std::uint64_t pin_handle);
    // Count-Min Sketch admission; never evicts a pinned way.
    bool insert(std::uint8_t table_idx, std::uint32_t row_id, std::span<const std::byte> raw);
    [[nodiscard]] RowCacheStats stats() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

struct IoReadReq {
    int fd = -1;
    std::uint64_t offset = 0;
    std::size_t length = 0;
    void* dst = nullptr;
    std::uint64_t tag = 0;
};

struct IoReadCqe {
    std::uint64_t tag = 0;
    std::int32_t res = 0;
};

class IoUringReader {
public:
    explicit IoUringReader(std::uint32_t queue_depth = 128);
    ~IoUringReader();
    IoUringReader(const IoUringReader&) = delete;
    IoUringReader& operator=(const IoUringReader&) = delete;

    std::size_t submit_and_wait(std::span<const IoReadReq> reqs, std::span<IoReadCqe> cqes);
    [[nodiscard]] bool using_io_uring() const;  // false on ENOSYS/EPERM pread fallback
    [[nodiscard]] std::uint32_t queue_depth() const;

private:
    friend std::unique_ptr<IoUringReader> detail::make_pread_fallback_reader(std::uint32_t queue_depth);
    struct State;
    explicit IoUringReader(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

struct SessionHasherState {
    std::int64_t next_pos = 0;
    std::array<std::int32_t, kHistory> tail{};
    std::uint8_t tail_len = 0;
};

struct EngramStreamStats {
    std::uint64_t steps = 0;
    std::uint64_t row_lookups = 0;
    std::uint64_t unique_rows = 0;
    std::uint64_t pages_requested = 0;
    std::uint64_t pages_deduped = 0;
    std::uint64_t nvme_bytes_read = 0;
    std::uint64_t l1_submitted_before_l14 = 0;
    bool io_uring_active = false;
    RowCacheStats cache{};
    std::array<double, kEngramLayers> last_read_ms{};
    std::array<double, kEngramLayers> last_h2d_ms{};
};

// Single-caller asynchronous NVMe Engram streamer: all public methods (including stats())
// assume a single external caller thread synchronized internally with the background worker.
class EngramStreamer {
public:
    EngramStreamer(
        const GgufSet& gguf,
        const HashPolicy& policy,
        std::vector<Device*> devices,
        const EngramStreamConfig& cfg = {});
    ~EngramStreamer();
    EngramStreamer(const EngramStreamer&) = delete;
    EngramStreamer& operator=(const EngramStreamer&) = delete;

    // Async step start: hash -> row & 4 KiB page dedup -> L1 priority I/O before L14 ->
    // decode [R, 6144] BF16 into rotating pinned staging -> async H2D + per-layer Event.
    void begin_step(
        std::uint64_t step_id,
        std::span<const std::int32_t> session_ids,
        std::span<const std::int32_t> token_ids,
        std::span<const int> ranks = {});
    // Synchronizes rank's compute_stream on layer's H2D Event without waiting for other layers.
    // When compute_stream is devices[rank]->compute_stream(), EngramStreamer records a GPU Event
    // before reusing this generation so transfer_stream() waits for prior compute reads without
    // CPU stalling (outside Graph capture). Callers passing a non-default custom Stream must
    // ensure its reads finish before reusing step_id % num_staging_generations.
    void wait_layer_on_compute(int rank, int layer, Stream& compute_stream);
    // Address-stable per-generation [R_step, 6144] BF16 RowMajor view on devices[rank].
    [[nodiscard]] Tensor layer_rows_device(int rank, int layer) const;

    // Host-side wait & view (usable in pure host-only mode with devices = {} as well as GPU mode).
    void wait_layer_host(int layer);
    [[nodiscard]] std::span<const BFloat16> layer_rows_host(int layer) const;

    // SessionHashers state for Restore Points & speculative rollback.
    void reset_session(int session);
    void seed_session(int session, std::int64_t pos, std::span<const std::int32_t> tail);
    [[nodiscard]] SessionHasherState save_session_state(int session) const;
    void restore_session_state(int session, const SessionHasherState& state);
    [[nodiscard]] const EngramStreamStats& stats() const;

private:
    friend struct detail::StreamerAccess;
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace amiom::engram
