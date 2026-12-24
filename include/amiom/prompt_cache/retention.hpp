// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>

#include "amiom/prompt_cache/store.hpp"

// The Prompt Cache's retention (006-CACHE/RETENTION): sliding TTLs with per-Entry overrides, the orphan rule,
// min_tokens, which Restore Points an Entry keeps, and the ranks every Tier evicts by.
namespace amiom::prompt_cache {

struct RetentionConfig {
    double ttl_s = 3 * 86400;        // prompt_cache.ttl: sliding, from Entry::last_used
    double orphan_ttl_s = 600;       // prompt_cache.orphan_ttl
    std::int32_t min_tokens = 1024;  // prompt_cache.min_tokens: shorter prompts are read, not stored
    std::int32_t segment_turns = 4;  // segment points kept for the last N turns
};

// Lower is evicted first. An object ranks as its most demanding ref; with no ref, unreferenced until drop_at.
enum Rank : std::uint8_t { expired = 0, unreferenced = 1, old_segment = 2, kept = 3, explicit_ttl = 4 };

class RetentionPolicy final : public Policy {
public:
    using Warn = std::function<void(std::string_view code, std::string_view message)>;
    explicit RetentionPolicy(RetentionConfig, Warn warn = {});

    bool stores(std::int32_t prompt_tokens) const override;
    double expires_at(const Entry&) const override;
    double drop_at(const ObjectFacts&) const override;
    int rank(const ObjectFacts&, double now) const override;
    bool worth_persisting(const ObjectFacts&, double now) const override;
    // Warns prompt_cache_evict_explicit for each explicit-TTL Entry naming it, at most once per Entry per 60 s.
    void evicting(const ObjectFacts&, int rank, Tier, double now) const override;

private:
    int ref_rank(const Ref&, double now) const;

    RetentionConfig cfg_;
    Warn warn_;
    mutable std::unordered_map<std::string, double> warned_;  // Entry id → last warning; the Store serialises calls
};

// Strict 6-tier reclamation order (evicted 0 → 5, never inverted by GDSF scoring).
enum class ReclamationRank : std::uint8_t {
    expired = 0,
    unrestored_frontier = 1,
    short_restore_point = 2,
    covered_intermediate = 3,
    reused_deep_conversation = 4,
    explicit_ttl = 5,
};

struct GdsfConfig {
    RetentionConfig base{};  // ttl_s=3d, orphan_ttl_s=600, min_tokens=1024, segment_turns=4
    std::int32_t deep_conversation_tokens = 4096;
    double ssd_offloaded_cost_factor = 0.05;  // host-eviction cost multiplier when already on ssd Tier
    double recompute_cost_per_token = 1.0;    // base recompute cost weight
};

class GdsfRetentionPolicy final : public Policy {
public:
    using Warn = std::function<void(std::string_view code, std::string_view message)>;
    explicit GdsfRetentionPolicy(GdsfConfig cfg = {}, Warn warn = {});

    bool stores(std::int32_t prompt_tokens) const override;
    double expires_at(const Entry&) const override;
    double drop_at(const ObjectFacts&) const override;
    int rank(const ObjectFacts&, double now) const override;
    double score(const ObjectFacts&, Tier, double inflation_clock, double now) const override;
    void on_evicted(Tier, double score) override;
    bool worth_persisting(const ObjectFacts&, double now) const override;
    // Warns prompt_cache_evict_explicit for each explicit-TTL Entry naming it, at most once per Entry per 60 s.
    void evicting(const ObjectFacts&, int rank, Tier, double now) const override;

    double inflation_clock(Tier) const;

private:
    int ref_rank(const ObjectFacts&, const Ref&, bool shared_across_entries, double now) const;

    GdsfConfig cfg_;
    Warn warn_;
    std::array<std::atomic<double>, 2> inflation_clock_{0.0, 0.0};
    mutable std::unordered_map<std::string, double> warned_;  // Entry id → last warning; the Store serialises calls
};

}  // namespace amiom::prompt_cache
