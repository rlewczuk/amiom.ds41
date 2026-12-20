// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>

#include "amiom/prompt_cache/store.hpp"

namespace amiom::engine {

struct CoalesceConfig {
    bool enabled = true;
    std::int64_t min_shared_tokens = 512;  // >= 512, multiple of block_tokens
    std::int32_t block_tokens = 512;
};

enum class CoalesceRole : std::uint8_t { standalone, leader, follower };

struct CoalesceDecision {
    CoalesceRole role = CoalesceRole::standalone;
    std::uint64_t group_id = 0;
    std::int64_t shared_prefix_tokens = 0;      // P_shared = floor(shared / 512) * 512
    std::int64_t already_published_tokens = 0;  // non-zero if promoted from cancelled leader
};

enum class AttachState : std::uint8_t { waiting, ready, promoted_to_leader, fallback_standalone };

struct CoalesceAttach {
    AttachState state = AttachState::waiting;
    std::int64_t attach_position = 0;          // P_shared on ready; already_published on promotion
    std::shared_ptr<prompt_cache::Hold> hold;  // pins published Cache Blocks + Restore Point
};

struct CoalesceStats {
    std::uint64_t groups_formed = 0, followers_coalesced = 0, tokens_saved = 0;
    std::uint64_t leader_promotions = 0, follower_cancels = 0, leader_cancels = 0, active_holds = 0;
};

class PrefillCoalescer {
public:
    explicit PrefillCoalescer(CoalesceConfig cfg = {});
    ~PrefillCoalescer();

    PrefillCoalescer(const PrefillCoalescer&) = delete;
    PrefillCoalescer& operator=(const PrefillCoalescer&) = delete;
    PrefillCoalescer(PrefillCoalescer&&) = delete;
    PrefillCoalescer& operator=(PrefillCoalescer&&) = delete;

    [[nodiscard]] const CoalesceConfig& config() const noexcept;
    [[nodiscard]] CoalesceDecision register_inflight(
        std::uint64_t request_id, std::span<const std::int32_t> tokens, std::int64_t restored_pos = 0);
    [[nodiscard]] std::optional<std::int64_t> leader_target_boundary(std::uint64_t leader_id) const;
    void on_leader_progress(std::uint64_t leader_id, std::int64_t published_tokens, prompt_cache::Hold hold);
    void complete_leader(std::uint64_t leader_id);
    [[nodiscard]] CoalesceAttach poll_attach(std::uint64_t request_id);
    [[nodiscard]] CoalesceAttach wait_attach(std::uint64_t request_id);  // blocking barrier for multi-thread callers
    void ack_attach(std::uint64_t follower_id);
    void cancel(std::uint64_t request_id);
    void fail_leader(std::uint64_t leader_id);
    [[nodiscard]] CoalesceStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace amiom::engine
