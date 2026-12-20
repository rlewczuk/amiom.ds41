// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "amiom/prompt_cache/key.hpp"
#include "amiom/prompt_cache/store.hpp"

namespace amiom::models::deepseek {
class Format1Policy;
}

namespace amiom::engine::detail {
struct CacheMatch;
struct PlannedPoint;
}  // namespace amiom::engine::detail

namespace amiom::engine {

struct SmartPointConfig {
    std::int32_t prefix_min_tokens = 1024;
    std::int32_t prefill_m_align = 32;  // even, >= 2, divides block_tokens (512); 32 = kChunkGranule
    std::int32_t block_tokens = 512;
    std::uint32_t fork_promote_hits = 1;
    std::size_t max_learned_forks = 1024;
    bool strict_exactness = true;
};

struct ExactnessCheck {
    bool ok = true;
    bool hole_detected = false;
    bool m_align_clamped = false;
    std::int64_t original_R = 0;
    std::int64_t safe_R = 0;
};

class ForkLearner {
public:
    explicit ForkLearner(const SmartPointConfig& cfg = {});

    void record_divergence(
        const prompt_cache::Chain& prefix, std::int32_t matched_tokens, std::int32_t reference_kv_tokens);

    [[nodiscard]] std::vector<std::int32_t> learned_positions(
        const prompt_cache::Chain& prompt, std::int32_t start_pos) const;

    [[nodiscard]] std::size_t size() const;

private:
    struct Entry {
        prompt_cache::Key key;
        std::int32_t position = 0;
        std::uint32_t hits = 0;
    };

    SmartPointConfig cfg_;
    mutable std::mutex mu_;
    std::list<Entry> lru_;
    std::unordered_map<prompt_cache::Key, std::list<Entry>::iterator, prompt_cache::KeyHash> index_;
};

class ExactnessGuard {
public:
    static bool is_valid_align(std::int32_t prefill_m_align, std::int32_t block_tokens = 512) noexcept;
    static bool is_m_aligned(std::int64_t R, std::int32_t prefill_m_align) noexcept;
    static std::int64_t align_capture_end(
        std::int64_t at, std::int64_t proposed_end, std::int64_t target_R, const SmartPointConfig& cfg);
    static bool has_contiguous_blocks(
        const prompt_cache::Hold& hold, std::int64_t covered, std::int64_t R, std::int32_t block_tokens = 512);
    static ExactnessCheck validate_resume(
        const detail::CacheMatch& match, const models::deepseek::Format1Policy& policy, const SmartPointConfig& cfg);
};

std::vector<detail::PlannedPoint> plan_smart_points(
    std::span<const prompt_cache::Segment> segments,
    std::optional<std::int64_t> history_end,
    std::int64_t prompt_tokens,
    std::int64_t start_R,
    const ForkLearner& forks,
    const prompt_cache::Chain& prompt_chain,
    const SmartPointConfig& cfg);

}  // namespace amiom::engine
