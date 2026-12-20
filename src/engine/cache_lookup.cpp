// SPDX-License-Identifier: Apache-2.0

#include "engine/cache_lookup.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace amiom::engine::detail {

namespace pc = amiom::prompt_cache;

namespace {

std::int64_t common_prefix(std::span<const std::int32_t> a, std::span<const std::int32_t> b) {
    const auto n = std::min(a.size(), b.size());
    std::size_t i = 0;
    while (i < n && a[i] == b[i]) {
        ++i;
    }
    return static_cast<std::int64_t>(i);
}

pc::LookupOptions peek(std::int64_t max_position, std::int64_t covered) {
    return {
        .max_position = static_cast<std::int32_t>(max_position),
        .covered = static_cast<std::int32_t>(covered),
        .touch = false,
        .hold = false};
}

// The Entries naming an object, with their tokens.
std::vector<pc::EntryInfo> referring(const pc::Store& store, pc::ObjectKind kind, pc::Key key) {
    std::vector<pc::EntryInfo> out;
    for (const std::string& id : store.referrers(kind, key)) {
        if (auto e = store.entry(id)) {
            out.push_back(std::move(*e));
        }
    }
    return out;
}

pc::Match peek_stored(
    pc::Store& store,
    const pc::Chain& c,
    std::int64_t max_position,
    std::int64_t covered,
    const models::deepseek::Format1Policy& policy,
    const SmartPointConfig* smart_cfg) {
    std::int64_t limit = max_position;
    while (limit >= 1) {
        pc::Match hit = store.lookup(c, peek(limit, covered));
        if (hit.cached_tokens <= 0 || !smart_cfg || !smart_cfg->strict_exactness) {
            return hit;
        }
        const std::int64_t R = hit.cached_tokens;
        if (ExactnessGuard::is_m_aligned(R, smart_cfg->prefill_m_align) && policy.readable(R, R)) {
            return hit;
        }
        const std::int64_t next_limit = (R / smart_cfg->prefill_m_align) * smart_cfg->prefill_m_align;
        if (next_limit >= limit || next_limit <= 0) {
            return {};
        }
        limit = next_limit;
    }
    return {};
}

}  // namespace

CacheMatch lookup(
    std::span<const std::int32_t> prompt,
    pc::Store& store,
    const models::deepseek::Format1Policy& policy,
    std::span<const Resident> residents,
    LookupMode mode,
    std::optional<std::string_view> entry,
    std::int64_t max_R,
    const SmartPointConfig* smart_cfg) {
    CacheMatch m;
    const auto n = static_cast<std::int64_t>(prompt.size());
    const std::size_t sessions = residents.size();
    m.prompt_tokens = n;
    m.shared.assign(sessions, 0);
    m.in_place.assign(sessions, {});
    m.best.assign(sessions, {});
    if (n == 0) {
        return m;
    }
    if (smart_cfg && smart_cfg->strict_exactness &&
        !ExactnessGuard::is_valid_align(smart_cfg->prefill_m_align, smart_cfg->block_tokens)) {
        if (mode == LookupMode::admission) {
            m.session = choose_session(m, residents);
        }
        return m;
    }
    const std::int64_t last = n - 1;  // R is never n: at least one row is prefilled
    const std::int64_t align = policy.row_align();
    const std::int64_t stored_max = max_R < 0 ? last : std::min(last, max_R);  // the stored objects' limit
    const std::int64_t B = store.block_tokens();
    const pc::Chain c(store.ns(), prompt);
    const pc::Match alone = peek_stored(store, c, stored_max, 0, policy, smart_cfg);
    m.blocks = alone.blocks;
    std::vector<std::int64_t> live(sessions, 0);  // the in-place part of I_s: rules (a) and (b)
    std::int64_t idle_shared = 0, deepest = alone.cached_tokens;
    const bool strict_m = smart_cfg != nullptr && smart_cfg->strict_exactness;
    const std::int32_t m_align = strict_m ? smart_cfg->prefill_m_align : 1;
    for (std::size_t s = 0; s < sessions; ++s) {
        const Resident& r = residents[s];
        const std::int64_t ms = common_prefix(prompt, r.ids());
        m.shared[s] = ms;
        if (r.busy) {
            continue;
        }
        idle_shared = std::max(idle_shared, ms);
        const std::int64_t e = ms / align * align, cap = std::min(ms, last);
        SessionPlan I;
        if (ms == r.position && r.position >= 1 && r.position <= last && r.reach <= r.position &&
            (!strict_m || ExactnessGuard::is_m_aligned(r.position, m_align))) {
            I = {.R = r.position, .source = MatchSource::in_place};  // (a) exact continuation
        }
        // (b) the deepest cut of the live ring the policy finds readable, at cap or one below (or M-aligned).
        std::int64_t cut = 0;
        if (strict_m) {
            const std::int64_t aligned_cap = (cap / m_align) * m_align;
            if (policy.readable(aligned_cap, r.position)) {
                cut = aligned_cap;
            }
        } else if (policy.readable(cap, r.position)) {
            cut = cap;
        } else if (policy.readable(cap - 1, r.position)) {
            cut = cap - 1;
        }
        if (cut >= 1 && cut >= r.reach && cut > I.R) {
            I = {.R = cut, .source = MatchSource::in_place};
        }
        live[s] = I.R;
        if (std::min(cap, stored_max) >= 1) {  // (c) a stored point within the resident rows
            const pc::Match snap = peek_stored(store, c, std::min(cap, stored_max), e, policy, smart_cfg);
            if (snap.cached_tokens > I.R) {
                I = {.R = snap.cached_tokens, .source = MatchSource::snapshot};
            }
        }
        m.in_place[s] = I;
        SessionPlan U = I;  // ties: the plan with less upload
        // At e = 0 it is `alone`'s lookup.
        const std::int64_t u =
            e > 0 ? peek_stored(store, c, stored_max, e, policy, smart_cfg).cached_tokens : alone.cached_tokens;
        if (u > I.R) {
            U = {.R = u, .source = MatchSource::rows};
        }
        m.best[s] = U;
        deepest = std::max(deepest, U.R);
    }
    const auto matched = [&](std::int64_t R) {
        return std::min(last, std::max({static_cast<std::int64_t>(m.blocks) * B, idle_shared, R}));
    };
    if (mode == LookupMode::count) {
        m.cached_tokens = deepest;
        m.matched_tokens = matched(deepest);
        return m;
    }

    m.session = choose_session(m, residents);
    m.matched_tokens = matched(0);
    if (m.session < 0) {
        return m;
    }
    const auto s = static_cast<std::size_t>(m.session);
    const std::int64_t ms = m.shared[s], e = ms / align * align, cap = std::min(ms, last);
    const SessionPlan plan = m.best[s];
    std::int64_t R = live[s];
    MatchSource source = R > 0 ? MatchSource::in_place : MatchSource::none;
    bool stored_accepted = false;
    if (plan.source == MatchSource::snapshot || plan.source == MatchSource::rows) {
        // Probe and hold without touching; eviction since the peeks may have lowered it. A held object only on SSD is
        // loaded before the restore (PromptCache::load). Always validate zero-hole pinning (and M-align if smart_cfg
        // active), then record a single touching lookup once a candidate is accepted.
        const SmartPointConfig hole_only{.block_tokens = static_cast<std::int32_t>(B), .strict_exactness = false};
        const SmartPointConfig& guard_cfg = smart_cfg ? *smart_cfg : hole_only;
        std::int64_t hold_limit = std::min(plan.source == MatchSource::snapshot ? cap : last, stored_max);
        while (hold_limit > R) {
            pc::Match held = store.lookup(
                c,
                {.max_position = static_cast<std::int32_t>(hold_limit),
                 .covered = static_cast<std::int32_t>(e),
                 .touch = false,
                 .hold = true});
            if (held.cached_tokens <= R) {
                break;
            }
            const std::int64_t cand_R = held.cached_tokens;
            const MatchSource cand_src = cand_R <= ms ? MatchSource::snapshot : MatchSource::rows;
            CacheMatch probe;
            probe.cached_tokens = cand_R;
            probe.source = cand_src;
            probe.upload = {.from = cand_src == MatchSource::rows ? e : cand_R, .hold = std::move(held.hold)};
            const ExactnessCheck chk = ExactnessGuard::validate_resume(probe, policy, guard_cfg);
            if (chk.ok) {
                R = cand_R;
                source = cand_src;
                m.upload = std::move(probe.upload);
                (void)store.lookup(
                    c,
                    {.max_position = static_cast<std::int32_t>(cand_R),
                     .covered = static_cast<std::int32_t>(e),
                     .touch = true,
                     .hold = false});
                stored_accepted = true;
                break;
            }
            if (chk.safe_R <= R || chk.safe_R >= hold_limit) {
                break;
            }
            hold_limit = chk.safe_R;
        }
    }
    if (!stored_accepted) {
        // The touch of the used prefix: no point deeper than R. Store::lookup counts only a touching lookup in its
        // stats, so a miss (R = 0) still makes this call, and its leading Blocks are touched too.
        (void)store.lookup(
            c, {.max_position = static_cast<std::int32_t>(R), .covered = 0, .touch = true, .hold = false});
    }
    m.cached_tokens = R;
    m.source = source;
    m.matched_tokens = matched(R);
    if (source == MatchSource::in_place) {
        m.point = {.live = true, .position = R};
        m.tier = protocol::Tier::device;
    } else if (source != MatchSource::none) {
        m.point = {.live = false, .position = R, .key = c.at(static_cast<std::int32_t>(R))};
        m.tier = protocol::Tier::host;
        for (const pc::EntryInfo& info : referring(store, pc::ObjectKind::point, m.point.key)) {
            const auto& points = info.entry.points;
            const auto it =
                std::find_if(points.begin(), points.end(), [&](const pc::PointRef& p) { return p.position == R; });
            if (it != points.end()) {
                m.point.kind = it->kind;
                break;
            }
        }
    }

    // The reference: the named Entry; else the most recently used Entry holding T's deepest matched object.
    std::optional<pc::EntryInfo> ref;
    if (entry) {
        ref = store.entry(*entry);
    }
    if (!ref) {
        const std::int64_t point = std::max<std::int64_t>(alone.cached_tokens, source == MatchSource::in_place ? 0 : R);
        const std::int64_t block = static_cast<std::int64_t>(m.blocks) * B;
        std::vector<pc::EntryInfo> holders;
        if (point > 0 && point >= block) {
            holders = referring(store, pc::ObjectKind::point, c.at(static_cast<std::int32_t>(point)));
        } else if (block > 0) {
            holders = referring(store, pc::ObjectKind::block, c.at(static_cast<std::int32_t>(block)));
        }
        for (pc::EntryInfo& h : holders) {
            if (!ref || h.entry.last_used > ref->entry.last_used) {
                ref = std::move(h);
            }
        }
    }
    if (ref) {
        m.reference = Reference{.entry = ref->entry.id, .common = common_prefix(prompt, ref->entry.tokens)};
    }
    return m;
}

std::int32_t choose_session(const CacheMatch& m, std::span<const Resident> residents) {
    std::int32_t best = -1;
    for (std::size_t s = 0; s < residents.size(); ++s) {
        const std::int64_t I = s < m.in_place.size() ? m.in_place[s].R : 0;
        if (!residents[s].busy && I > 0 && (best < 0 || I > m.in_place[static_cast<std::size_t>(best)].R)) {
            best = static_cast<std::int32_t>(s);
        }
    }
    if (best >= 0) {
        return best;
    }
    for (std::size_t s = 0; s < residents.size(); ++s) {
        if (!residents[s].busy &&
            (best < 0 || residents[s].last_used < residents[static_cast<std::size_t>(best)].last_used)) {
            best = static_cast<std::int32_t>(s);
        }
    }
    return best;
}

}  // namespace amiom::engine::detail
