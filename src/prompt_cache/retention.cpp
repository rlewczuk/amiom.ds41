// SPDX-License-Identifier: Apache-2.0

#include "amiom/prompt_cache/retention.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <string>
#include <utility>

namespace amiom::prompt_cache {

namespace {

constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double warn_interval_s = 60;

std::string_view kind_name(const Ref& r) {
    if (!r.point) {
        return "block";
    }
    switch (r.point->kind) {
        case PointKind::segment: return "segment";
        case PointKind::mark: return "mark";
        case PointKind::prompt_end: return "prompt_end";
        case PointKind::generation_end: return "generation_end";
        case PointKind::render: return "render";
        case PointKind::head: return "head";
        case PointKind::pre_answer: return "pre_answer";
        case PointKind::fork: return "fork";
    }
    return "point";
}

bool is_smart_hub_kind(PointKind k) {
    return k == PointKind::head || k == PointKind::pre_answer || k == PointKind::fork;
}

double entry_expires_at(const Entry& e, double default_ttl_s) {
    switch (e.ttl.mode) {
        case Ttl::never: return inf;
        case Ttl::fixed: return e.last_used + e.ttl.seconds;
        case Ttl::inherit: break;
    }
    return e.last_used + default_ttl_s;
}

double object_drop_at(const ObjectFacts& f, double orphan_ttl_s) {
    if (f.dag_protected || std::isnan(f.unreferenced_since)) {
        return inf;  // protected or referenced: std::max would carry the NaN
    }
    return std::max(f.unreferenced_since, f.last_used) + orphan_ttl_s;
}

bool is_superseded_prompt_end(const Ref& r) {
    const Entry& e = *r.entry;
    const auto turns = static_cast<std::int32_t>(e.turns.size());
    if (!r.point || r.point->kind != PointKind::prompt_end || r.point->turn < 0 || r.point->turn >= turns) {
        return false;
    }
    const std::int32_t t = r.point->turn;
    const std::int32_t generation_end = e.turns[static_cast<std::size_t>(t)].generation_end;
    for (std::int32_t u = t + 1; u < turns; ++u) {
        if (e.turns[static_cast<std::size_t>(u)].matched >= generation_end) {
            return true;  // superseded: a later Request matched through the turn's generation
        }
    }
    return false;
}

bool is_old_segment(const Ref& r, std::int32_t segment_turns) {
    const Entry& e = *r.entry;
    const auto turns = static_cast<std::int32_t>(e.turns.size());
    if (!r.point || r.point->turn < 0 || r.point->turn >= turns) {
        return false;
    }
    return (r.point->kind == PointKind::segment || r.point->kind == PointKind::render) &&
           r.point->turn < turns - segment_turns;
}

template <class IsExplicitFn>
void emit_explicit_warnings(
    const ObjectFacts& f,
    Tier tier,
    double now,
    const RetentionPolicy::Warn& warn,
    std::unordered_map<std::string, double>& warned,
    IsExplicitFn&& is_explicit) {
    if (!warn) {
        return;
    }
    if (warned.size() > 64) {
        std::erase_if(warned, [&](const auto& w) { return now - w.second >= warn_interval_s; });
    }
    for (const Ref& r : f.refs) {
        if (!is_explicit(r)) {
            continue;
        }
        const auto [it, fresh] = warned.try_emplace(r.entry->id, now);
        if (!fresh) {
            if (now - it->second < warn_interval_s) {
                continue;  // also a second ref of the same Entry in this call
            }
            it->second = now;
        }
        warn(
            "prompt_cache_evict_explicit",
            "evicting " + std::string(kind_name(r)) + " at " + std::to_string(f.object.position) + " of Entry " +
                r.entry->id + " (explicit TTL) from " + (tier == Tier::host ? "host" : "ssd"));
    }
}

}  // namespace

// ---- RetentionPolicy ----

RetentionPolicy::RetentionPolicy(RetentionConfig cfg, Warn warn) : cfg_(cfg), warn_(std::move(warn)) {}

bool RetentionPolicy::stores(std::int32_t prompt_tokens) const { return prompt_tokens >= cfg_.min_tokens; }

double RetentionPolicy::expires_at(const Entry& e) const { return entry_expires_at(e, cfg_.ttl_s); }

double RetentionPolicy::drop_at(const ObjectFacts& f) const { return object_drop_at(f, cfg_.orphan_ttl_s); }

// The first row of spec.md's table that matches the ref.
int RetentionPolicy::ref_rank(const Ref& r, double now) const {
    const Entry& e = *r.entry;
    if (now >= expires_at(e)) {
        return expired;
    }
    if (is_superseded_prompt_end(r)) {
        return unreferenced;
    }
    if (is_old_segment(r, cfg_.segment_turns)) {
        return old_segment;
    }
    return e.ttl.mode == Ttl::inherit ? kept : explicit_ttl;
}

int RetentionPolicy::rank(const ObjectFacts& f, double now) const {
    int out = expired;
    if (f.refs.empty()) {
        out = now >= drop_at(f) ? expired : unreferenced;
    } else {
        for (const Ref& r : f.refs) {
            out = std::max(out, ref_rank(r, now));
        }
    }
    if (f.dag_protected) {
        out = std::max(out, static_cast<int>(kept));
    }
    return out;
}

bool RetentionPolicy::worth_persisting(const ObjectFacts& f, double now) const {
    return rank(f, now) > Rank::old_segment;
}

void RetentionPolicy::evicting(const ObjectFacts& f, int rank, Tier tier, double now) const {
    if (rank != explicit_ttl) {
        return;
    }
    emit_explicit_warnings(
        f, tier, now, warn_, warned_, [&](const Ref& r) { return ref_rank(r, now) == explicit_ttl; });
}

// ---- GdsfRetentionPolicy ----

GdsfRetentionPolicy::GdsfRetentionPolicy(GdsfConfig cfg, Warn warn) : cfg_(cfg), warn_(std::move(warn)) {}

bool GdsfRetentionPolicy::stores(std::int32_t prompt_tokens) const { return prompt_tokens >= cfg_.base.min_tokens; }

double GdsfRetentionPolicy::expires_at(const Entry& e) const { return entry_expires_at(e, cfg_.base.ttl_s); }

double GdsfRetentionPolicy::drop_at(const ObjectFacts& f) const { return object_drop_at(f, cfg_.base.orphan_ttl_s); }

int GdsfRetentionPolicy::ref_rank(const ObjectFacts& f, const Ref& r, bool shared_across_entries, double now) const {
    const Entry& e = *r.entry;
    if (now >= expires_at(e)) {
        return static_cast<int>(ReclamationRank::expired);
    }
    if (is_superseded_prompt_end(r)) {
        return static_cast<int>(ReclamationRank::unrestored_frontier);
    }
    if (is_old_segment(r, cfg_.base.segment_turns) && !f.dag_protected) {
        return static_cast<int>(ReclamationRank::short_restore_point);
    }
    if (e.ttl.mode != Ttl::inherit) {
        return static_cast<int>(ReclamationRank::explicit_ttl);
    }
    if (f.dag_protected || shared_across_entries || (r.point && is_smart_hub_kind(r.point->kind))) {
        return static_cast<int>(ReclamationRank::reused_deep_conversation);
    }

    std::int32_t max_point_pos = 0;
    for (const PointRef& p : e.points) {
        if (p.position > max_point_pos) {
            max_point_pos = p.position;
        }
    }
    const bool has_deeper_point = f.object.position < max_point_pos;
    const bool is_deep = f.object.position >= cfg_.deep_conversation_tokens;

    if (r.point) {
        if (!has_deeper_point && f.restored_count == 0) {
            return static_cast<int>(ReclamationRank::unrestored_frontier);
        }
        if (!is_deep) {
            return static_cast<int>(ReclamationRank::short_restore_point);
        }
        if (has_deeper_point) {
            return static_cast<int>(ReclamationRank::covered_intermediate);
        }
        return static_cast<int>(ReclamationRank::reused_deep_conversation);
    }

    if (f.restored_count > 0 || is_deep) {
        return static_cast<int>(ReclamationRank::reused_deep_conversation);
    }
    return static_cast<int>(ReclamationRank::covered_intermediate);
}

int GdsfRetentionPolicy::rank(const ObjectFacts& f, double now) const {
    int out = static_cast<int>(ReclamationRank::expired);
    if (f.refs.empty()) {
        out = now >= drop_at(f) ? static_cast<int>(ReclamationRank::expired)
                                : static_cast<int>(ReclamationRank::unrestored_frontier);
    } else {
        const Entry* first_live = nullptr;
        bool shared = false;
        for (const Ref& r : f.refs) {
            if (r.entry && now < expires_at(*r.entry)) {
                if (!first_live) {
                    first_live = r.entry;
                } else if (r.entry != first_live) {
                    shared = true;
                    break;
                }
            }
        }
        for (const Ref& r : f.refs) {
            out = std::max(out, ref_rank(f, r, shared, now));
        }
    }
    if (f.dag_protected) {
        out = std::max(out, static_cast<int>(ReclamationRank::reused_deep_conversation));
    }
    return out;
}

double GdsfRetentionPolicy::score(const ObjectFacts& f, Tier tier, double inflation_clock, double) const {
    const double freq = static_cast<double>(std::max<std::uint64_t>(1, f.use_count));
    const double size_bytes = static_cast<double>(std::max<std::uint64_t>(4096, f.object.bytes));
    double cost = static_cast<double>(std::max<std::int32_t>(1, f.object.position)) * cfg_.recompute_cost_per_token;
    if (tier == Tier::host && (f.object.tiers & tier_bit(Tier::ssd)) != 0) {
        cost *= cfg_.ssd_offloaded_cost_factor;
    }
    return inflation_clock + (freq * cost) / size_bytes;
}

void GdsfRetentionPolicy::on_evicted(Tier tier, double score) {
    const auto idx = static_cast<std::size_t>(tier);
    if (idx >= inflation_clock_.size() || !std::isfinite(score)) {
        return;
    }
    double cur = inflation_clock_[idx].load(std::memory_order_relaxed);
    while (score > cur && !inflation_clock_[idx].compare_exchange_weak(
                              cur, score, std::memory_order_relaxed, std::memory_order_relaxed)) {
    }
}

bool GdsfRetentionPolicy::worth_persisting(const ObjectFacts& f, double now) const {
    if (f.dag_protected) {
        return true;
    }
    for (const Ref& r : f.refs) {
        if (!r.entry || now >= expires_at(*r.entry)) {
            continue;
        }
        if (is_superseded_prompt_end(r) || is_old_segment(r, cfg_.base.segment_turns)) {
            continue;
        }
        return true;
    }
    return false;
}

void GdsfRetentionPolicy::evicting(const ObjectFacts& f, int rank, Tier tier, double now) const {
    if (rank != static_cast<int>(ReclamationRank::explicit_ttl)) {
        return;
    }
    emit_explicit_warnings(f, tier, now, warn_, warned_, [&](const Ref& r) {
        return ref_rank(f, r, false, now) == static_cast<int>(ReclamationRank::explicit_ttl);
    });
}

double GdsfRetentionPolicy::inflation_clock(Tier tier) const {
    const auto idx = static_cast<std::size_t>(tier);
    return idx < inflation_clock_.size() ? inflation_clock_[idx].load(std::memory_order_relaxed) : 0.0;
}

}  // namespace amiom::prompt_cache
