// SPDX-License-Identifier: Apache-2.0

#include "amiom/engine/smart_points.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "engine/cache_lookup.hpp"
#include "engine/scheduler.hpp"
#include "models/deepseek/kv_policy.hpp"

namespace amiom::engine {

namespace {

int smart_kind_priority(detail::PointKind k) {
    switch (k) {
        case detail::PointKind::mark: return 0;
        case detail::PointKind::fork: return 1;
        case detail::PointKind::head: return 2;
        case detail::PointKind::pre_answer: return 3;
        case detail::PointKind::prompt_end: return 4;
        case detail::PointKind::segment: return 5;
        case detail::PointKind::generation_end: return 6;
        case detail::PointKind::render: return 7;
    }
    return 8;
}

std::int64_t scan_contiguous_blocks(
    const prompt_cache::Hold& hold, std::int64_t covered, std::int64_t R, std::int32_t block_tokens) {
    const std::int64_t B = block_tokens;
    const std::int64_t total_blocks = R / B;
    const std::int64_t first_needed = covered / B;
    if (first_needed >= total_blocks) {
        return total_blocks;
    }
    std::int64_t expect_idx = first_needed;
    for (const prompt_cache::ObjectRef& o : hold.objects()) {
        if (o.kind != prompt_cache::ObjectKind::block) {
            continue;
        }
        if (o.tiers == 0) {
            return expect_idx;
        }
        const std::int64_t want_pos = (expect_idx + 1) * B;
        if (o.position < want_pos) {
            continue;
        }
        if (o.position != want_pos) {
            return expect_idx;
        }
        ++expect_idx;
        if (expect_idx == total_blocks) {
            return total_blocks;
        }
    }
    return expect_idx;
}

}  // namespace

ForkLearner::ForkLearner(const SmartPointConfig& cfg) : cfg_(cfg) {}

void ForkLearner::record_divergence(
    const prompt_cache::Chain& prefix, std::int32_t matched_tokens, std::int32_t reference_kv_tokens) {
    if (cfg_.max_learned_forks == 0 || matched_tokens <= 0 || matched_tokens < cfg_.prefix_min_tokens ||
        matched_tokens >= reference_kv_tokens || matched_tokens > prefix.size()) {
        return;
    }
    const prompt_cache::Key key = prefix.at(matched_tokens);
    const std::lock_guard lock(mu_);
    if (const auto it = index_.find(key); it != index_.end()) {
        auto node = it->second;
        if (node->hits < std::numeric_limits<std::uint32_t>::max()) {
            ++node->hits;
        }
        lru_.splice(lru_.begin(), lru_, node);
        return;
    }
    while (lru_.size() >= cfg_.max_learned_forks) {
        index_.erase(lru_.back().key);
        lru_.pop_back();
    }
    lru_.push_front(Entry{.key = key, .position = matched_tokens, .hits = 1});
    index_.emplace(key, lru_.begin());
}

std::vector<std::int32_t> ForkLearner::learned_positions(
    const prompt_cache::Chain& prompt, std::int32_t start_pos) const {
    const std::int32_t limit = prompt.size();
    std::vector<std::pair<std::int32_t, prompt_cache::Key>> candidates;
    {
        const std::lock_guard lock(mu_);
        candidates.reserve(lru_.size());
        for (const Entry& e : lru_) {
            if (e.hits >= cfg_.fork_promote_hits && e.position > start_pos && e.position <= limit &&
                e.position >= cfg_.prefix_min_tokens) {
                candidates.emplace_back(e.position, e.key);
            }
        }
    }
    std::vector<std::int32_t> out;
    for (const auto& [pos, key] : candidates) {
        if (prompt.at(pos) == key) {
            out.push_back(pos);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::size_t ForkLearner::size() const {
    const std::lock_guard lock(mu_);
    return index_.size();
}

bool ExactnessGuard::is_valid_align(std::int32_t prefill_m_align, std::int32_t block_tokens) noexcept {
    return block_tokens > 0 && prefill_m_align >= 2 && (prefill_m_align % 2 == 0) &&
           (block_tokens % prefill_m_align == 0);
}

bool ExactnessGuard::is_m_aligned(std::int64_t R, std::int32_t prefill_m_align) noexcept {
    return prefill_m_align > 0 && R >= 0 && (R % prefill_m_align == 0);
}

std::int64_t ExactnessGuard::align_capture_end(
    std::int64_t at, std::int64_t proposed_end, std::int64_t target_R, const SmartPointConfig& cfg) {
    if (!cfg.strict_exactness) {
        return proposed_end;
    }
    if (!is_valid_align(cfg.prefill_m_align, cfg.block_tokens)) {
        throw std::invalid_argument(
            "ExactnessGuard: invalid prefill_m_align " + std::to_string(cfg.prefill_m_align) + " for block_tokens " +
            std::to_string(cfg.block_tokens));
    }
    if (proposed_end <= at) {
        return proposed_end;
    }
    std::int64_t end = proposed_end;
    if (target_R > at && target_R < end) {
        end = target_R;
    }
    const std::int64_t M = cfg.prefill_m_align;
    if (end % M == 0) {
        return end;
    }
    const std::int64_t aligned = (end / M) * M;
    return aligned > at ? aligned : end;
}

bool ExactnessGuard::has_contiguous_blocks(
    const prompt_cache::Hold& hold, std::int64_t covered, std::int64_t R, std::int32_t block_tokens) {
    if (block_tokens <= 0 || R < 0 || covered < 0) {
        return false;
    }
    return scan_contiguous_blocks(hold, covered, R, block_tokens) == R / block_tokens;
}

ExactnessCheck ExactnessGuard::validate_resume(
    const detail::CacheMatch& match, const models::deepseek::Format1Policy& policy, const SmartPointConfig& cfg) {
    ExactnessCheck out;
    out.original_R = match.cached_tokens;
    out.safe_R = match.cached_tokens;

    if (cfg.strict_exactness && !is_valid_align(cfg.prefill_m_align, cfg.block_tokens)) {
        out.ok = false;
        out.safe_R = 0;
        return out;
    }
    if (match.cached_tokens <= 0 || match.source == detail::MatchSource::none) {
        out.ok = true;
        out.safe_R = 0;
        return out;
    }

    const std::int64_t R = match.cached_tokens;
    if (match.source == detail::MatchSource::rows || match.source == detail::MatchSource::snapshot) {
        if (cfg.block_tokens <= 0) {
            out.ok = false;
            out.hole_detected = true;
            out.safe_R = 0;
            return out;
        }
        const std::int64_t contiguous =
            scan_contiguous_blocks(match.upload.hold, match.upload.from, R, cfg.block_tokens);
        if (contiguous < R / cfg.block_tokens) {
            out.ok = false;
            out.hole_detected = true;
            out.safe_R = contiguous * cfg.block_tokens;
            if (cfg.strict_exactness && !is_m_aligned(out.safe_R, cfg.prefill_m_align)) {
                out.safe_R = (out.safe_R / cfg.prefill_m_align) * cfg.prefill_m_align;
                out.m_align_clamped = true;
            }
            return out;
        }
    }

    if (cfg.strict_exactness) {
        if (!is_m_aligned(R, cfg.prefill_m_align) || !policy.readable(R, R)) {
            std::int64_t clamped = (R / cfg.prefill_m_align) * cfg.prefill_m_align;
            while (clamped > 0 && !policy.readable(clamped, clamped)) {
                clamped -= cfg.prefill_m_align;
            }
            out.ok = false;
            out.m_align_clamped = true;
            out.safe_R = clamped;
            return out;
        }
    } else if (!policy.readable(R, R)) {
        out.ok = false;
        out.safe_R = 0;
        return out;
    }

    out.ok = true;
    out.safe_R = R;
    return out;
}

std::vector<detail::PlannedPoint> plan_smart_points(
    std::span<const prompt_cache::Segment> segments,
    std::optional<std::int64_t> history_end,
    std::int64_t prompt_tokens,
    std::int64_t start_R,
    const ForkLearner& forks,
    const prompt_cache::Chain& prompt_chain,
    const SmartPointConfig& cfg) {
    std::vector<detail::PlannedPoint> points;
    if (prompt_tokens < cfg.prefix_min_tokens) {
        return points;
    }

    const auto add_point = [&](std::int64_t pos, detail::PointKind kind) {
        if (pos > start_R && pos <= prompt_tokens) {
            points.push_back({.position = pos, .kind = kind});
        }
    };

    // 1. Head: end of leading header/system/tools/tool_schema run (when >= 1 non-header segment exists).
    bool lead_other = false;
    std::optional<std::int64_t> head_pos;
    for (const prompt_cache::Segment& s : segments) {
        if (s.kind != "header" && s.kind != "system" && s.kind != "tools" && s.kind != "tool_schema") {
            break;
        }
        lead_other = lead_other || s.kind != "header";
        if (lead_other) {
            head_pos = s.end;
        }
    }
    if (head_pos) {
        add_point(*head_pos, detail::PointKind::head);
    }

    // 2. Pre-answer: immediately before <think>/reasoning/answer spans and at history_end.
    const auto is_answer_seg = [](std::string_view k) {
        return k == "reasoning" || k == "generated" || k == "generation_prompt";
    };
    for (std::size_t i = 0; i < segments.size(); ++i) {
        const prompt_cache::Segment& s = segments[i];
        if (!is_answer_seg(s.kind)) {
            continue;
        }
        const bool prev_is_reasoning = i > 0 && segments[i - 1].kind == "reasoning";
        const bool prev_is_generated = i > 0 && segments[i - 1].kind == "generated";
        const bool want_begin = (s.kind == "generation_prompt" && i > 0 && !is_answer_seg(segments[i - 1].kind)) ||
                                (s.kind == "reasoning" && !prev_is_reasoning) ||
                                (s.kind == "generated" && !prev_is_reasoning && !prev_is_generated);
        if (want_begin) {
            add_point(s.begin, detail::PointKind::pre_answer);
        }
    }
    if (history_end) {
        add_point(*history_end, detail::PointKind::pre_answer);
    }

    // 3. Learned forks matching this prompt past start_R.
    for (const std::int32_t pos : forks.learned_positions(prompt_chain, static_cast<std::int32_t>(start_R))) {
        add_point(pos, detail::PointKind::fork);
    }

    std::sort(points.begin(), points.end(), [](const detail::PlannedPoint& a, const detail::PlannedPoint& b) {
        return a.position != b.position ? a.position < b.position
                                        : smart_kind_priority(a.kind) < smart_kind_priority(b.kind);
    });
    std::vector<detail::PlannedPoint> dedup;
    dedup.reserve(points.size());
    for (const detail::PlannedPoint& p : points) {
        if (dedup.empty() || dedup.back().position != p.position) {
            dedup.push_back(p);
        }
    }
    return dedup;
}

}  // namespace amiom::engine
