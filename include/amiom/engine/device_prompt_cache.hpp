// SPDX-License-Identifier: Apache-2.0

// The device-path Prompt Cache controller of a multi-Session engine: lookup and restore through a KvTransfer (KvIo on
// the GPUs), smart-point planning for CED's full_from, capture and commit, SSD fetch with clean fallback, coalesced
// prefill publish/attach, Engram re-seeding, DSpark tap persistence, and the cache_break / render_mismatch callbacks.
// Lives in amiom_engine_device so amiom_engine and amiom_prompt_cache stay HIP-free. Single caller thread.

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "amiom/engine/multi_session_scheduler.hpp"
#include "amiom/engine/prefill_coalescer.hpp"
#include "amiom/engine/smart_points.hpp"
#include "amiom/engram/streamer.hpp"
#include "amiom/model/kv_io.hpp"
#include "amiom/prompt_cache/ssd.hpp"
#include "amiom/prompt_cache/store.hpp"
#include "amiom/tensor.hpp"

namespace amiom::engine {

struct DevicePromptCacheConfig {
    SmartPointConfig smart{};
    std::int64_t break_tokens = 0;  // cache_break fires when a prompt drops more of its reference than this
    double ssd_timeout_s = 30.0;    // an SSD fetch still running after this is cancelled: a prefix miss
    std::function<void(std::string_view code, std::string_view message)> warn{};
};

struct RestoreOutcome {
    std::int64_t restored_tokens = 0;  // R: the Session holds the KV of prompt[0, R)
    std::int32_t blocks = 0;           // Cache Blocks restored
    bool point = false;
    prompt_cache::Tier tier = prompt_cache::Tier::host;  // ssd when any object came from the SSD Tier
    bool fell_back = false;                              // a fetch or restore failed: a clean prefix miss
};

struct CaptureOutcome {
    std::string entry;
    std::vector<std::int64_t> points;  // the Restore Points committed by this call, ascending
    std::int32_t blocks = 0;           // Cache Blocks committed by this call (with capture_due's)
    bool committed = false;
};

struct CacheBreakInfo {
    int session = -1;
    std::string entry;
    std::int64_t reference_tokens = 0;
    std::int64_t divergence = 0;  // the first prompt index that differs from the reference
    std::int64_t dropped_tokens = 0;
};

struct RenderMismatchInfo {
    std::string entry;
    std::int64_t history_end = 0;  // H
    std::int64_t divergence = 0;   // D
};

class DevicePromptCache {
public:
    DevicePromptCache(
        prompt_cache::Store& store,
        model::KvTransfer& kv,
        PrefillCoalescer& coalescer,
        DevicePromptCacheConfig cfg = {});
    ~DevicePromptCache();
    DevicePromptCache(const DevicePromptCache&) = delete;
    DevicePromptCache& operator=(const DevicePromptCache&) = delete;

    void set_ssd_tier(prompt_cache::SsdTier* ssd);
    void set_engram(engram::EngramStreamer* engram);  // re-seeded on restore; read on capture
    void set_scheduler(MultiSessionScheduler* scheduler);

    // Restores the deepest stored prefix of `prompt` (Blocks, then the Restore Point) onto `session`, re-seeds its
    // Engram look-back and reloads its bound DSpark taps. A failed SSD fetch or restore is a clean prefix miss (R = 0,
    // a warning, no throw). `entry`: the reference Entry for cache_break (default: the Session's last commit).
    RestoreOutcome lookup_and_restore(
        int session,
        std::span<const std::int32_t> prompt,
        std::span<const prompt_cache::Segment> segments = {},
        std::optional<std::string> entry = std::nullopt);

    // The Restore Point positions planned for the Session's prompt past its restored R (smart points, then the
    // prompt end), each clamped to the prefill M alignment: CED's full_from_positions and the prefill's cut
    // boundaries. Uses the prompt and segments of the last lookup_and_restore or attach_follower.
    std::vector<std::int64_t> plan_ced_full_from(int session, std::int64_t prompt_len);

    // Captures a planned Restore Point when the Session stands at one (call after each prefill chunk); true if it did.
    bool capture_due(int session);

    // Captures the Restore Point at the Session's position (a prompt_end, or generation_end with a completion) and
    // the missing Cache Blocks, and commits them with the points captured by capture_due in one Turn.
    // tokens = prompt + completion; the Session must have been fed exactly those tokens.
    CaptureOutcome capture_and_commit(
        int session,
        std::span<const std::int32_t> prompt,
        std::span<const std::int32_t> completion = {},
        std::span<const prompt_cache::Segment> segments = {},
        std::string id = {});

    // Coalesced prefill (PrefillCoalescer): the leader publishes its prefix [0, boundary) at its boundary; a
    // follower restores it from the attach's Hold.
    prompt_cache::Hold publish_prefix(int session, std::span<const std::int32_t> prompt, std::int64_t boundary);
    // Restores the attach's Hold onto `session`; `prompt` (and `segments`) are the follower's own, recorded for
    // plan_ced_full_from and capture_due.
    RestoreOutcome attach_follower(
        int session,
        const CoalesceAttach& attach,
        std::span<const std::int32_t> prompt,
        std::span<const prompt_cache::Segment> segments = {});

    // The render check: fires on_render_mismatch when `render` differs from the Entry's head past H.
    bool check_render(std::string_view entry, std::int64_t history_end, std::span<const std::int32_t> render);

    [[nodiscard]] prompt_cache::Stats store_stats() const;
    [[nodiscard]] std::optional<prompt_cache::SsdStats> ssd_stats() const;
    [[nodiscard]] std::vector<prompt_cache::EntryInfo> entries() const;
    [[nodiscard]] std::optional<prompt_cache::EntryInfo> entry(std::string_view id) const;
    [[nodiscard]] CoalesceStats coalescer_stats() const;
    [[nodiscard]] std::int64_t fallbacks() const;  // prefix misses forced by a failed fetch or restore

    void on_cache_break(std::function<void(const CacheBreakInfo&)> fn);
    void on_render_mismatch(std::function<void(const RenderMismatchInfo&)> fn);

    // DSPARK-MTP: the Session's 128-row BF16 tap buffer, read on capture and populated on restore.
    void bind_dspark_taps(int session, Tensor* taps);
    [[nodiscard]] Tensor* dspark_taps(int session) const;
    // Forgets the Session's planning, pending captures and tap binding (the KV reset is the runner's).
    void reset_session(int session);

    // Forwarded from the MultiSessionScheduler (0 / no-op without one).
    [[nodiscard]] std::int32_t active_decoders() const;
    void set_ragged_step_hook(DraftLengthFn fn);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace amiom::engine
