// SPDX-License-Identifier: Apache-2.0

#include "engine/prefill_coalescer.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace amiom::engine {

namespace {

std::vector<prompt_cache::Key> compute_block_keys(
    std::span<const std::int32_t> tokens, std::int32_t block_tokens, std::int64_t aligned_len) {
    const prompt_cache::Chain chain(prompt_cache::Key{}, tokens.first(static_cast<std::size_t>(aligned_len)));
    const std::size_t n_blocks = static_cast<std::size_t>(aligned_len / block_tokens);
    std::vector<prompt_cache::Key> keys;
    keys.reserve(n_blocks);
    for (std::size_t i = 0; i < n_blocks; ++i) {
        keys.push_back(chain.at(static_cast<std::int32_t>((i + 1) * static_cast<std::size_t>(block_tokens))));
    }
    return keys;
}

std::int64_t matched_prefix_tokens(
    std::span<const std::int32_t> a_tokens,
    std::span<const prompt_cache::Key> a_keys,
    std::span<const std::int32_t> b_tokens,
    std::span<const prompt_cache::Key> b_keys,
    std::int32_t block_tokens) {
    const std::size_t limit = std::min(a_keys.size(), b_keys.size());
    const auto B = static_cast<std::size_t>(block_tokens);
    std::size_t matched = 0;
    for (std::size_t i = 0; i < limit; ++i) {
        if (a_keys[i] != b_keys[i]) {
            break;
        }
        const std::size_t off = i * B;
        if (!std::equal(
                a_tokens.begin() + static_cast<std::ptrdiff_t>(off),
                a_tokens.begin() + static_cast<std::ptrdiff_t>(off + B),
                b_tokens.begin() + static_cast<std::ptrdiff_t>(off))) {
            break;
        }
        ++matched;
    }
    return static_cast<std::int64_t>(matched) * block_tokens;
}

}  // namespace

PrefillCoalescer::Impl::Impl(const CoalesceConfig& config) : cfg(config) {
    if (cfg.block_tokens <= 0) {
        throw std::invalid_argument(
            "PrefillCoalescer: block_tokens must be positive, got " + std::to_string(cfg.block_tokens));
    }
    if (cfg.min_shared_tokens < 512 || (cfg.min_shared_tokens % cfg.block_tokens) != 0) {
        throw std::invalid_argument(
            "PrefillCoalescer: min_shared_tokens (" + std::to_string(cfg.min_shared_tokens) +
            ") must be >= 512 and a multiple of block_tokens (" + std::to_string(cfg.block_tokens) + ")");
    }
    min_blocks = static_cast<std::size_t>(cfg.min_shared_tokens / cfg.block_tokens);
}

void PrefillCoalescer::Impl::index_leader_locked(const LeaderEntry& l) {
    if (l.block_keys.size() < min_blocks) {
        return;
    }
    first_block_index[l.block_keys[min_blocks - 1]].push_back(l.request_id);
}

void PrefillCoalescer::Impl::unindex_leader_locked(const LeaderEntry& l) {
    if (l.block_keys.size() < min_blocks) {
        return;
    }
    const auto it = first_block_index.find(l.block_keys[min_blocks - 1]);
    if (it == first_block_index.end()) {
        return;
    }
    std::erase(it->second, l.request_id);
    if (it->second.empty()) {
        first_block_index.erase(it);
    }
}

void PrefillCoalescer::Impl::release_attach_locked(std::uint64_t request_id, std::vector<HoldPtr>& released_holds) {
    const auto it = followers.find(request_id);
    if (it == followers.end()) {
        return;
    }
    if (it->second.hold) {
        released_holds.push_back(std::move(it->second.hold));
    }
    followers.erase(it);
}

void PrefillCoalescer::Impl::handle_leader_departure_locked(
    std::uint64_t leader_id, bool is_failure, std::vector<HoldPtr>& released_holds) {
    const auto lit = leaders.find(leader_id);
    if (lit == leaders.end()) {
        return;
    }
    LeaderEntry old_leader = std::move(lit->second);
    unindex_leader_locked(old_leader);
    leaders.erase(lit);

    // Clear any lingering promotion attach record for this leader so no Hold leaks.
    release_attach_locked(leader_id, released_holds);

    std::vector<FollowerEntry*> waiting;
    waiting.reserve(old_leader.waiting_followers.size());
    for (const std::uint64_t fid : old_leader.waiting_followers) {
        if (const auto fit = followers.find(fid); fit != followers.end() && fit->second.state == AttachState::waiting) {
            waiting.push_back(&fit->second);
        }
    }

    if (waiting.empty()) {
        if (old_leader.latest_hold) {
            released_holds.push_back(std::move(old_leader.latest_hold));
        }
        return;
    }

    const std::int64_t reusable_published =
        (old_leader.published_tokens > 0 && old_leader.latest_hold != nullptr) ? old_leader.published_tokens : 0;

    // On failure with zero reusable published progress and only a lone waiting follower, fall back cleanly
    // instead of creating a degenerate solo promotion with nothing to share.
    if (is_failure && reusable_published == 0 && waiting.size() == 1u) {
        FollowerEntry& f = *waiting.front();
        f.state = AttachState::fallback_standalone;
        f.attach_position = 0;
        f.leader_id = 0;
        if (f.hold) {
            released_holds.push_back(std::move(f.hold));
        }
        if (old_leader.latest_hold) {
            released_holds.push_back(std::move(old_leader.latest_hold));
        }
        return;
    }

    // Promote the waiting follower with the largest shared_prefix (tie-break: earliest registration).
    auto best_it = std::max_element(waiting.begin(), waiting.end(), [](const FollowerEntry* a, const FollowerEntry* b) {
        if (a->shared_prefix != b->shared_prefix) {
            return a->shared_prefix < b->shared_prefix;
        }
        return a->reg_seq > b->reg_seq;
    });
    FollowerEntry& promoted = **best_it;
    const HoldPtr pub_hold = reusable_published > 0 ? old_leader.latest_hold : nullptr;

    promoted.state = AttachState::promoted_to_leader;
    if (reusable_published > promoted.restored_pos) {
        promoted.attach_position = reusable_published;
        promoted.hold = pub_hold;
    } else {
        promoted.attach_position = 0;
        promoted.hold.reset();
    }
    promoted.leader_id = 0;
    ++counters.leader_promotions;

    LeaderEntry next_leader;
    next_leader.request_id = promoted.request_id;
    next_leader.group_id = old_leader.group_id;
    next_leader.group_formed = true;
    next_leader.reg_seq = promoted.reg_seq;
    next_leader.restored_pos = std::max(promoted.restored_pos, reusable_published);
    next_leader.published_tokens = reusable_published;
    next_leader.tokens = promoted.tokens;
    next_leader.block_keys = promoted.block_keys;

    for (FollowerEntry* f : waiting) {
        if (f->request_id == promoted.request_id) {
            continue;
        }
        if (f->shared_prefix > next_leader.restored_pos) {
            f->leader_id = promoted.request_id;
            f->group_id = next_leader.group_id;
            next_leader.waiting_followers.push_back(f->request_id);
        } else {
            f->state = AttachState::fallback_standalone;
            f->attach_position = 0;
            f->leader_id = 0;
            if (f->hold) {
                released_holds.push_back(std::move(f->hold));
            }
        }
    }
    if (!next_leader.waiting_followers.empty() && pub_hold != nullptr) {
        next_leader.latest_hold = pub_hold;
    }
    if (old_leader.latest_hold) {
        released_holds.push_back(std::move(old_leader.latest_hold));
    }

    const auto [ins_it, inserted] = leaders.emplace(next_leader.request_id, std::move(next_leader));
    if (inserted) {
        index_leader_locked(ins_it->second);
    }
}

PrefillCoalescer::PrefillCoalescer(CoalesceConfig cfg) : impl_(std::make_unique<Impl>(cfg)) {}

PrefillCoalescer::~PrefillCoalescer() = default;

const CoalesceConfig& PrefillCoalescer::config() const noexcept { return impl_->cfg; }

CoalesceDecision PrefillCoalescer::register_inflight(
    std::uint64_t request_id, std::span<const std::int32_t> tokens, std::int64_t restored_pos) {
    if (restored_pos < 0) {
        throw std::invalid_argument(
            "PrefillCoalescer::register_inflight: restored_pos must be non-negative, got " +
            std::to_string(restored_pos));
    }
    if (!impl_->cfg.enabled) {
        return CoalesceDecision{.role = CoalesceRole::standalone};
    }

    const std::int32_t B = impl_->cfg.block_tokens;
    const std::int64_t aligned_len = (static_cast<std::int64_t>(tokens.size()) / B) * B;
    if (aligned_len < impl_->cfg.min_shared_tokens || restored_pos >= aligned_len) {
        return CoalesceDecision{.role = CoalesceRole::standalone};
    }

    // Hash 512-token blocks outside the mutex.
    std::vector<prompt_cache::Key> block_keys = compute_block_keys(tokens, B, aligned_len);
    const prompt_cache::Key first_key = block_keys[impl_->min_blocks - 1];

    const std::lock_guard lock(impl_->mu);
    if (impl_->leaders.contains(request_id) || impl_->followers.contains(request_id)) {
        throw std::invalid_argument(
            "PrefillCoalescer::register_inflight: request_id " + std::to_string(request_id) + " is already active");
    }

    Impl::LeaderEntry* best_leader = nullptr;
    std::int64_t best_shared = 0;
    if (const auto idx_it = impl_->first_block_index.find(first_key); idx_it != impl_->first_block_index.end()) {
        for (const std::uint64_t lid : idx_it->second) {
            const auto lit = impl_->leaders.find(lid);
            if (lit == impl_->leaders.end()) {
                continue;
            }
            Impl::LeaderEntry& cand = lit->second;
            const std::int64_t p_shared = matched_prefix_tokens(tokens, block_keys, cand.tokens, cand.block_keys, B);
            if (p_shared < impl_->cfg.min_shared_tokens || p_shared <= restored_pos) {
                continue;
            }
            const bool can_wait = p_shared > cand.published_tokens && p_shared > cand.restored_pos;
            const bool can_attach_now = p_shared == cand.published_tokens && cand.latest_hold != nullptr;
            if (!can_wait && !can_attach_now) {
                continue;
            }
            if (!best_leader || p_shared > best_shared ||
                (p_shared == best_shared && cand.reg_seq < best_leader->reg_seq)) {
                best_leader = &cand;
                best_shared = p_shared;
            }
        }
    }

    if (best_leader != nullptr) {
        if (!best_leader->group_formed) {
            best_leader->group_formed = true;
            ++impl_->counters.groups_formed;
        }
        const bool immediate = best_shared == best_leader->published_tokens && best_leader->latest_hold != nullptr;
        Impl::FollowerEntry f;
        f.request_id = request_id;
        f.leader_id = best_leader->request_id;
        f.group_id = best_leader->group_id;
        f.reg_seq = impl_->next_reg_seq++;
        f.shared_prefix = best_shared;
        f.restored_pos = restored_pos;
        f.tokens.assign(tokens.begin(), tokens.end());
        f.block_keys = std::move(block_keys);
        if (immediate) {
            f.state = AttachState::ready;
            f.attach_position = best_shared;
            f.hold = best_leader->latest_hold;
            impl_->counters.tokens_saved += static_cast<std::uint64_t>(best_shared - restored_pos);
        } else {
            f.state = AttachState::waiting;
            best_leader->waiting_followers.push_back(request_id);
        }
        impl_->followers.emplace(request_id, std::move(f));
        ++impl_->counters.followers_coalesced;
        return CoalesceDecision{
            .role = CoalesceRole::follower,
            .group_id = best_leader->group_id,
            .shared_prefix_tokens = best_shared,
            .already_published_tokens = 0,
        };
    }

    Impl::LeaderEntry l;
    l.request_id = request_id;
    l.group_id = impl_->next_group_id++;
    l.group_formed = false;
    l.reg_seq = impl_->next_reg_seq++;
    l.restored_pos = restored_pos;
    l.published_tokens = 0;
    l.tokens.assign(tokens.begin(), tokens.end());
    l.block_keys = std::move(block_keys);
    const std::uint64_t gid = l.group_id;
    const auto [ins_it, inserted] = impl_->leaders.emplace(request_id, std::move(l));
    if (inserted) {
        impl_->index_leader_locked(ins_it->second);
    }
    return CoalesceDecision{
        .role = CoalesceRole::leader,
        .group_id = gid,
        .shared_prefix_tokens = 0,
        .already_published_tokens = 0,
    };
}

std::optional<std::int64_t> PrefillCoalescer::leader_target_boundary(std::uint64_t leader_id) const {
    const std::lock_guard lock(impl_->mu);
    const auto lit = impl_->leaders.find(leader_id);
    if (lit == impl_->leaders.end()) {
        return std::nullopt;
    }
    const Impl::LeaderEntry& l = lit->second;
    std::int64_t min_boundary = std::numeric_limits<std::int64_t>::max();
    for (const std::uint64_t fid : l.waiting_followers) {
        const auto fit = impl_->followers.find(fid);
        if (fit == impl_->followers.end() || fit->second.state != AttachState::waiting) {
            continue;
        }
        if (fit->second.shared_prefix > l.published_tokens && fit->second.shared_prefix < min_boundary) {
            min_boundary = fit->second.shared_prefix;
        }
    }
    if (min_boundary == std::numeric_limits<std::int64_t>::max()) {
        return std::nullopt;
    }
    return min_boundary;
}

void PrefillCoalescer::on_leader_progress(
    std::uint64_t leader_id, std::int64_t published_tokens, prompt_cache::Hold hold) {
    Impl::HoldPtr hold_ptr = hold.empty() ? nullptr : std::make_shared<prompt_cache::Hold>(std::move(hold));
    std::vector<Impl::HoldPtr> released_holds;
    bool notify = false;
    {
        const std::lock_guard lock(impl_->mu);
        const auto lit = impl_->leaders.find(leader_id);
        if (lit == impl_->leaders.end() || published_tokens <= lit->second.published_tokens) {
            return;
        }
        Impl::LeaderEntry& l = lit->second;
        l.published_tokens = published_tokens;
        if (l.latest_hold) {
            released_holds.push_back(std::move(l.latest_hold));
        }

        std::vector<std::uint64_t> still_waiting;
        still_waiting.reserve(l.waiting_followers.size());
        for (const std::uint64_t fid : l.waiting_followers) {
            const auto fit = impl_->followers.find(fid);
            if (fit == impl_->followers.end() || fit->second.state != AttachState::waiting) {
                continue;
            }
            Impl::FollowerEntry& f = fit->second;
            if (f.shared_prefix == published_tokens) {
                if (hold_ptr != nullptr) {
                    f.state = AttachState::ready;
                    f.attach_position = published_tokens;
                    f.hold = hold_ptr;
                    impl_->counters.tokens_saved += static_cast<std::uint64_t>(f.shared_prefix - f.restored_pos);
                } else {
                    f.state = AttachState::fallback_standalone;
                    f.attach_position = 0;
                    f.hold.reset();
                }
                f.leader_id = 0;
                notify = true;
            } else if (f.shared_prefix < published_tokens) {
                // Leader moved past this follower's boundary without publishing at it: wake safely.
                f.state = AttachState::fallback_standalone;
                f.attach_position = 0;
                f.hold.reset();
                f.leader_id = 0;
                notify = true;
            } else {
                still_waiting.push_back(fid);
            }
        }
        l.waiting_followers = std::move(still_waiting);
        // Retain leader recovery Hold only while at least one follower is still waiting.
        if (!l.waiting_followers.empty() && hold_ptr != nullptr) {
            l.latest_hold = hold_ptr;
        }
    }
    if (notify) {
        impl_->cv.notify_all();
    }
}

void PrefillCoalescer::complete_leader(std::uint64_t leader_id) {
    std::vector<Impl::HoldPtr> released_holds;
    bool notify = false;
    {
        const std::lock_guard lock(impl_->mu);
        const auto lit = impl_->leaders.find(leader_id);
        if (lit == impl_->leaders.end()) {
            impl_->release_attach_locked(leader_id, released_holds);
            return;
        }
        Impl::LeaderEntry l = std::move(lit->second);
        impl_->unindex_leader_locked(l);
        impl_->leaders.erase(lit);
        if (l.latest_hold) {
            released_holds.push_back(std::move(l.latest_hold));
        }
        impl_->release_attach_locked(leader_id, released_holds);

        for (const std::uint64_t fid : l.waiting_followers) {
            const auto fit = impl_->followers.find(fid);
            if (fit == impl_->followers.end() || fit->second.state != AttachState::waiting) {
                continue;
            }
            fit->second.state = AttachState::fallback_standalone;
            fit->second.attach_position = 0;
            fit->second.leader_id = 0;
            if (fit->second.hold) {
                released_holds.push_back(std::move(fit->second.hold));
            }
            notify = true;
        }
    }
    if (notify) {
        impl_->cv.notify_all();
    }
}

CoalesceAttach PrefillCoalescer::poll_attach(std::uint64_t request_id) {
    const std::lock_guard lock(impl_->mu);
    const auto fit = impl_->followers.find(request_id);
    if (fit == impl_->followers.end()) {
        return CoalesceAttach{.state = AttachState::fallback_standalone};
    }
    return CoalesceAttach{
        .state = fit->second.state,
        .attach_position = fit->second.attach_position,
        .hold = fit->second.hold,
    };
}

CoalesceAttach PrefillCoalescer::wait_attach(std::uint64_t request_id) {
    std::unique_lock lock(impl_->mu);
    impl_->cv.wait(lock, [&] {
        const auto fit = impl_->followers.find(request_id);
        return fit == impl_->followers.end() || fit->second.state != AttachState::waiting;
    });
    const auto fit = impl_->followers.find(request_id);
    if (fit == impl_->followers.end()) {
        return CoalesceAttach{.state = AttachState::fallback_standalone};
    }
    return CoalesceAttach{
        .state = fit->second.state,
        .attach_position = fit->second.attach_position,
        .hold = fit->second.hold,
    };
}

void PrefillCoalescer::ack_attach(std::uint64_t follower_id) {
    std::vector<Impl::HoldPtr> released_holds;
    {
        const std::lock_guard lock(impl_->mu);
        const auto fit = impl_->followers.find(follower_id);
        if (fit == impl_->followers.end() || fit->second.state == AttachState::waiting) {
            return;
        }
        if (fit->second.hold) {
            released_holds.push_back(std::move(fit->second.hold));
        }
        impl_->followers.erase(fit);
    }
}

void PrefillCoalescer::cancel(std::uint64_t request_id) {
    std::vector<Impl::HoldPtr> released_holds;
    bool notify = false;
    {
        const std::lock_guard lock(impl_->mu);
        if (impl_->leaders.contains(request_id)) {
            ++impl_->counters.leader_cancels;
            impl_->handle_leader_departure_locked(request_id, /*is_failure=*/false, released_holds);
            notify = true;
        } else if (const auto fit = impl_->followers.find(request_id); fit != impl_->followers.end()) {
            ++impl_->counters.follower_cancels;
            const std::uint64_t lid = fit->second.leader_id;
            if (fit->second.state == AttachState::waiting && lid != 0) {
                if (const auto lit = impl_->leaders.find(lid); lit != impl_->leaders.end()) {
                    std::erase(lit->second.waiting_followers, request_id);
                    if (lit->second.waiting_followers.empty() && lit->second.latest_hold) {
                        released_holds.push_back(std::move(lit->second.latest_hold));
                    }
                }
            }
            if (fit->second.hold) {
                released_holds.push_back(std::move(fit->second.hold));
            }
            impl_->followers.erase(fit);
            notify = true;
        }
    }
    if (notify) {
        impl_->cv.notify_all();
    }
}

void PrefillCoalescer::fail_leader(std::uint64_t leader_id) {
    std::vector<Impl::HoldPtr> released_holds;
    bool notify = false;
    {
        const std::lock_guard lock(impl_->mu);
        if (impl_->leaders.contains(leader_id)) {
            impl_->handle_leader_departure_locked(leader_id, /*is_failure=*/true, released_holds);
            notify = true;
        } else {
            impl_->release_attach_locked(leader_id, released_holds);
        }
    }
    if (notify) {
        impl_->cv.notify_all();
    }
}

CoalesceStats PrefillCoalescer::stats() const {
    const std::lock_guard lock(impl_->mu);
    CoalesceStats s = impl_->counters;
    std::uint64_t holds = 0;
    for (const auto& [id, l] : impl_->leaders) {
        if (l.latest_hold != nullptr) {
            ++holds;
        }
    }
    for (const auto& [id, f] : impl_->followers) {
        if (f.hold != nullptr) {
            ++holds;
        }
    }
    s.active_holds = holds;
    return s;
}

}  // namespace amiom::engine
