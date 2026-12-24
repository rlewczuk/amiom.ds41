// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "amiom/engine/prefill_coalescer.hpp"
#include "amiom/prompt_cache/key.hpp"

namespace amiom::engine {

struct PrefillCoalescer::Impl {
    using HoldPtr = std::shared_ptr<prompt_cache::Hold>;

    struct LeaderEntry {
        std::uint64_t request_id = 0;
        std::uint64_t group_id = 0;
        bool group_formed = false;
        std::uint64_t reg_seq = 0;
        std::int64_t restored_pos = 0;
        std::int64_t published_tokens = 0;
        HoldPtr latest_hold;
        std::vector<std::int32_t> tokens;
        std::vector<prompt_cache::Key> block_keys;
        std::vector<std::uint64_t> waiting_followers;
    };

    struct FollowerEntry {
        std::uint64_t request_id = 0;
        std::uint64_t leader_id = 0;
        std::uint64_t group_id = 0;
        std::uint64_t reg_seq = 0;
        std::int64_t shared_prefix = 0;
        std::int64_t restored_pos = 0;
        AttachState state = AttachState::waiting;
        std::int64_t attach_position = 0;
        HoldPtr hold;
        std::vector<std::int32_t> tokens;
        std::vector<prompt_cache::Key> block_keys;
    };

    CoalesceConfig cfg;
    std::size_t min_blocks = 1;

    mutable std::mutex mu;
    std::condition_variable cv;
    std::uint64_t next_group_id = 1;
    std::uint64_t next_reg_seq = 1;
    std::unordered_map<std::uint64_t, LeaderEntry> leaders;
    std::unordered_map<std::uint64_t, FollowerEntry> followers;
    std::unordered_map<prompt_cache::Key, std::vector<std::uint64_t>, prompt_cache::KeyHash> first_block_index;
    CoalesceStats counters{};

    explicit Impl(const CoalesceConfig& config);

    void index_leader_locked(const LeaderEntry& l);
    void unindex_leader_locked(const LeaderEntry& l);
    void release_attach_locked(std::uint64_t request_id, std::vector<HoldPtr>& released_holds);
    void handle_leader_departure_locked(std::uint64_t leader_id, bool is_failure, std::vector<HoldPtr>& released_holds);
};

}  // namespace amiom::engine
