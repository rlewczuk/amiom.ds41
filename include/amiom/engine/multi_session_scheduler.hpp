// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "amiom/engine/backend.hpp"
#include "amiom/engine/prefill_coalescer.hpp"

namespace amiom::engine {

inline constexpr std::int32_t kMaxActiveSessions = 16;
inline constexpr std::int32_t kMaxDraftLength = 5;

inline constexpr std::uint64_t kGlobalIndexBytesPerToken = 890ULL;
inline constexpr std::uint64_t kSwaBytesPerSession = 43ULL * 128ULL * 528ULL;               // 2,906,112 B (2.77 MiB)
inline constexpr std::uint64_t kDsparkTapBytesPerSession = 128ULL * 3ULL * 5120ULL * 2ULL;  // 3,932,160 B (3.75 MiB)
inline constexpr std::uint64_t kActiveKvBudgetBytes = (355ULL * (1ULL << 30)) / 100ULL;     // 3.55 GiB
inline constexpr std::uint64_t kTotalKv3xBudgetBytes = (1065ULL * (1ULL << 30)) / 100ULL;   // 10.65 GiB

struct KvEnvelope {
    std::int32_t max_sessions = kMaxActiveSessions;  // hard cap 1..16
    std::int64_t max_context_per_session = 0;        // e.g. 1'000'000 (C4), 500'000 (C8), 250'000 (C16)
    std::uint64_t active_kv_bytes = 0;               // Global+Index (890 B/tok) + SWA + DSpark taps
    std::uint64_t total_kv_3x_bytes = 0;             // active + 2x parked Prompt Cache budget
    [[nodiscard]] bool fits_budget() const;          // active <= 3.55 GiB && total_3x <= 10.65 GiB
};

[[nodiscard]] KvEnvelope compute_kv_envelope(std::int32_t max_sessions, std::int64_t max_context_per_session);

[[nodiscard]] std::int32_t select_graph_bucket(std::span<const std::int32_t> buckets, std::int32_t live_rows);

struct SessionKvBounds {
    std::int32_t session = -1;
    std::int64_t kv_start = 0;  // per-Session base row offset in KV pool
    std::int64_t kv_len = 0;    // current live token count [0, max_context]
    std::int64_t max_context = 0;
};

using DraftLengthFn = std::function<std::int32_t(std::int32_t session, std::int32_t active_decoders)>;

struct ScheduledDecodeRow {
    std::int32_t session = -1;
    PartKind kind = PartKind::decode;
    std::int32_t rows = 1;  // 1 decode, 1+draft_len Verify Window, or <=16 Score Window
    SessionKvBounds bounds{};
};

struct ScheduledStep {
    bool is_chunk = false;
    std::int32_t chunk_session = -1;
    std::int64_t chunk_first = 0;
    std::int64_t chunk_rows = 0;
    std::int64_t full_from = 0;
    std::int32_t bucket_rows = 0;  // decode: {1,2,4,8,16,24,32,48}; prefill: {2048,4096}
    SessionKvBounds chunk_bounds{};
    std::vector<ScheduledDecodeRow> decode_rows{};
    std::int32_t live_rows = 0;
    std::int32_t active_decoders = 0;  // decode-ready Sessions at step decision time
};

struct MultiSessionSchedulerConfig {
    std::int32_t max_sessions = kMaxActiveSessions;  // hard cap 1..16
    std::int64_t max_context_per_session = 250000;
    std::int64_t prefill_chunk_tokens = 2048;
    std::int64_t max_prefill_chunk_tokens = 4096;
    std::vector<std::int32_t> decode_buckets = {1, 2, 4, 8, 16, 24, 32, 48};
    std::vector<std::int32_t> prefill_buckets = {2048, 4096};
    bool reproducible_mode = false;
};

struct CoalescedAdmission {
    std::int32_t session = -1;
    CoalesceDecision decision{};
};

struct CoalescedWake {
    std::int32_t session = -1;
    std::uint64_t request_id = 0;
    CoalesceAttach attach{};
};

class MultiSessionScheduler {
public:
    explicit MultiSessionScheduler(const MultiSessionSchedulerConfig& cfg);
    ~MultiSessionScheduler();

    MultiSessionScheduler(const MultiSessionScheduler&) = delete;
    MultiSessionScheduler& operator=(const MultiSessionScheduler&) = delete;
    MultiSessionScheduler(MultiSessionScheduler&&) noexcept;
    MultiSessionScheduler& operator=(MultiSessionScheduler&&) noexcept;

    [[nodiscard]] const MultiSessionSchedulerConfig& config() const noexcept;
    [[nodiscard]] std::int64_t kv_stride() const noexcept;
    // cppcheck-suppress returnByReference
    [[nodiscard]] KvEnvelope envelope() const;
    [[nodiscard]] std::optional<std::int32_t> admit(
        std::uint64_t request_id,
        std::int64_t prompt_tokens,
        std::int64_t restored_pos = 0,
        std::optional<std::int64_t> cut_boundary = std::nullopt);
    void release(std::int32_t session);
    void advance_restored(std::int32_t session, std::int64_t restored_pos);
    void set_waiting(std::int32_t session, bool waiting);  // PREFILL-COALESCING follower pause
    void set_cut_boundary(std::int32_t session, std::optional<std::int64_t> boundary);
    void set_prefill_coalescer(PrefillCoalescer* coalescer);
    [[nodiscard]] std::optional<CoalescedAdmission> admit_with_coalescing(
        std::uint64_t request_id,
        std::span<const std::int32_t> tokens,
        std::int64_t restored_pos = 0,
        std::optional<std::int64_t> cut_boundary = std::nullopt);
    [[nodiscard]] std::vector<CoalescedWake> poll_coalesced_followers();
    void set_ragged_draft_hook(DraftLengthFn fn);  // DSPARK-MTP ragged Draft Length (0..5)
    [[nodiscard]] std::int32_t active_session_count() const;
    [[nodiscard]] std::int32_t active_decoder_count() const;
    [[nodiscard]] bool is_ready_decoder(std::int32_t session) const;  // false for inactive/out-of-range sessions
    [[nodiscard]] bool next_step_is_chunk() const;                    // peek the next step kind without stepping
    [[nodiscard]] SessionKvBounds session_bounds(std::int32_t session) const;
    [[nodiscard]] ScheduledStep next_step();
    void complete_step(const ScheduledStep& step, std::span<const std::int32_t> accepted_rows = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace amiom::engine
