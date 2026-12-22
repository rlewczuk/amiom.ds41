// SPDX-License-Identifier: Apache-2.0

#include "engine/multi_session_scheduler.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "amiom/model/layer_table.hpp"

namespace amiom::engine {

namespace {

void validate_ascending_buckets(std::span<const std::int32_t> buckets, const char* name) {
    if (buckets.empty()) {
        throw std::invalid_argument(std::string("MultiSessionScheduler: ") + name + " must be non-empty");
    }
    std::int32_t prev = 0;
    for (std::size_t i = 0; i < buckets.size(); ++i) {
        const std::int32_t b = buckets[i];
        if (b <= 0) {
            throw std::invalid_argument(
                std::string("MultiSessionScheduler: ") + name + "[" + std::to_string(i) + "] must be positive, got " +
                std::to_string(b));
        }
        if (i > 0 && b <= prev) {
            throw std::invalid_argument(
                std::string("MultiSessionScheduler: ") + name + " must be strictly ascending (" + std::to_string(prev) +
                " followed by " + std::to_string(b) + ")");
        }
        prev = b;
    }
}

[[nodiscard]] std::int64_t compute_kv_stride(std::int32_t max_sessions, std::int64_t max_context_per_session) {
    if (max_sessions == 1) {
        return max_context_per_session;
    }
    const std::int64_t align = models::deepseek::kStrideRows;
    if (max_context_per_session > std::numeric_limits<std::int64_t>::max() - (align - 1)) {
        throw std::invalid_argument("MultiSessionScheduler: max_context_per_session overflows KV stride alignment");
    }
    const std::int64_t stride = ((max_context_per_session + align - 1) / align) * align;
    if (stride > std::numeric_limits<std::int64_t>::max() / max_sessions) {
        throw std::invalid_argument("MultiSessionScheduler: max_sessions * kv_stride overflows int64");
    }
    return stride;
}

}  // namespace

bool KvEnvelope::fits_budget() const {
    return max_sessions >= 1 && max_sessions <= kMaxActiveSessions && max_context_per_session > 0 &&
           active_kv_bytes <= kActiveKvBudgetBytes && total_kv_3x_bytes <= kTotalKv3xBudgetBytes;
}

KvEnvelope compute_kv_envelope(std::int32_t max_sessions, std::int64_t max_context_per_session) {
    KvEnvelope env;
    env.max_sessions = max_sessions;
    env.max_context_per_session = max_context_per_session;
    if (max_sessions <= 0 || max_context_per_session <= 0) {
        return env;
    }

    const unsigned __int128 s = static_cast<unsigned __int128>(max_sessions);
    const unsigned __int128 ctx = static_cast<unsigned __int128>(max_context_per_session);
    const unsigned __int128 global_index = s * ctx * static_cast<unsigned __int128>(kGlobalIndexBytesPerToken);
    const unsigned __int128 per_session_fixed =
        static_cast<unsigned __int128>(kSwaBytesPerSession) + static_cast<unsigned __int128>(kDsparkTapBytesPerSession);
    const unsigned __int128 active = global_index + s * per_session_fixed;
    const unsigned __int128 total_3x = active * 3u;
    const unsigned __int128 max_u64 = static_cast<unsigned __int128>(std::numeric_limits<std::uint64_t>::max());

    env.active_kv_bytes =
        active > max_u64 ? std::numeric_limits<std::uint64_t>::max() : static_cast<std::uint64_t>(active);
    env.total_kv_3x_bytes =
        total_3x > max_u64 ? std::numeric_limits<std::uint64_t>::max() : static_cast<std::uint64_t>(total_3x);
    return env;
}

std::int32_t select_graph_bucket(std::span<const std::int32_t> buckets, std::int32_t live_rows) {
    validate_ascending_buckets(buckets, "buckets");
    if (live_rows <= 0) {
        throw std::invalid_argument(
            "select_graph_bucket: live_rows must be positive, got " + std::to_string(live_rows));
    }
    const auto it = std::lower_bound(buckets.begin(), buckets.end(), live_rows);
    if (it == buckets.end()) {
        throw std::invalid_argument(
            "select_graph_bucket: live_rows (" + std::to_string(live_rows) + ") exceeds max bucket (" +
            std::to_string(buckets.back()) + ")");
    }
    return *it;
}

MultiSessionScheduler::Impl::Impl(const MultiSessionSchedulerConfig& config) : cfg(config) {
    if (cfg.max_sessions < 1 || cfg.max_sessions > kMaxActiveSessions) {
        throw std::invalid_argument(
            "MultiSessionScheduler: max_sessions " + std::to_string(cfg.max_sessions) + " is outside [1, " +
            std::to_string(kMaxActiveSessions) + "]");
    }
    if (cfg.max_context_per_session <= 0) {
        throw std::invalid_argument(
            "MultiSessionScheduler: max_context_per_session must be positive, got " +
            std::to_string(cfg.max_context_per_session));
    }
    if (cfg.prefill_chunk_tokens <= 0) {
        throw std::invalid_argument(
            "MultiSessionScheduler: prefill_chunk_tokens must be positive, got " +
            std::to_string(cfg.prefill_chunk_tokens));
    }
    if (cfg.max_prefill_chunk_tokens < cfg.prefill_chunk_tokens) {
        throw std::invalid_argument(
            "MultiSessionScheduler: max_prefill_chunk_tokens (" + std::to_string(cfg.max_prefill_chunk_tokens) +
            ") < prefill_chunk_tokens (" + std::to_string(cfg.prefill_chunk_tokens) + ")");
    }
    validate_ascending_buckets(cfg.decode_buckets, "decode_buckets");
    validate_ascending_buckets(cfg.prefill_buckets, "prefill_buckets");
    if (cfg.max_prefill_chunk_tokens > cfg.prefill_buckets.back()) {
        throw std::invalid_argument(
            "MultiSessionScheduler: max_prefill_chunk_tokens (" + std::to_string(cfg.max_prefill_chunk_tokens) +
            ") exceeds max prefill_bucket (" + std::to_string(cfg.prefill_buckets.back()) + ")");
    }

    envelope = compute_kv_envelope(cfg.max_sessions, cfg.max_context_per_session);
    kv_stride = compute_kv_stride(cfg.max_sessions, cfg.max_context_per_session);
    chooser = detail::StepChooser(
        detail::ChunkRule{
            .chunk = cfg.max_prefill_chunk_tokens,
            .shared = cfg.prefill_chunk_tokens,
            .always_shared = cfg.reproducible_mode,
            .sweep = 0,
        },
        static_cast<std::size_t>(cfg.decode_buckets.back()));
    slots.resize(static_cast<std::size_t>(cfg.max_sessions));
    used.assign(static_cast<std::size_t>(cfg.max_sessions), false);
}

MultiSessionScheduler::Impl::SessionSlot& MultiSessionScheduler::Impl::active_slot(
    std::int32_t session, const char* caller) {
    if (session < 0 || session >= cfg.max_sessions) {
        throw std::invalid_argument(
            std::string(caller) + ": session " + std::to_string(session) + " outside [0, " +
            std::to_string(cfg.max_sessions) + ")");
    }
    SessionSlot& slot = slots[static_cast<std::size_t>(session)];
    if (!slot.active) {
        throw std::invalid_argument(std::string(caller) + ": session " + std::to_string(session) + " is not active");
    }
    return slot;
}

const MultiSessionScheduler::Impl::SessionSlot& MultiSessionScheduler::Impl::active_slot(
    std::int32_t session, const char* caller) const {
    if (session < 0 || session >= cfg.max_sessions) {
        throw std::invalid_argument(
            std::string(caller) + ": session " + std::to_string(session) + " outside [0, " +
            std::to_string(cfg.max_sessions) + ")");
    }
    const SessionSlot& slot = slots[static_cast<std::size_t>(session)];
    if (!slot.active) {
        throw std::invalid_argument(std::string(caller) + ": session " + std::to_string(session) + " is not active");
    }
    return slot;
}

bool MultiSessionScheduler::Impl::is_ready_decoder(const SessionSlot& slot) const noexcept {
    return slot.active && !slot.waiting && slot.fed >= slot.prompt_tokens && slot.fed < cfg.max_context_per_session;
}

std::int64_t MultiSessionScheduler::Impl::prefill_end_limit(const SessionSlot& slot) const {
    std::int64_t end_limit = slot.prompt_tokens;
    if (slot.cut_boundary && *slot.cut_boundary > slot.fed) {
        end_limit = std::min(end_limit, *slot.cut_boundary);
    }
    if (coalescer != nullptr) {
        if (const auto target = coalescer->leader_target_boundary(slot.request_id); target && *target > slot.fed) {
            end_limit = std::min(end_limit, *target);
        }
    }
    return end_limit;
}

SessionKvBounds MultiSessionScheduler::Impl::bounds_for(std::int32_t session, const SessionSlot& slot) const noexcept {
    return SessionKvBounds{
        .session = session,
        .kv_start = static_cast<std::int64_t>(session) * kv_stride,
        .kv_len = slot.fed,
        .max_context = cfg.max_context_per_session,
    };
}

MultiSessionScheduler::MultiSessionScheduler(const MultiSessionSchedulerConfig& cfg) :
    impl_(std::make_unique<Impl>(cfg)) {}

MultiSessionScheduler::~MultiSessionScheduler() = default;
MultiSessionScheduler::MultiSessionScheduler(MultiSessionScheduler&&) noexcept = default;
MultiSessionScheduler& MultiSessionScheduler::operator=(MultiSessionScheduler&&) noexcept = default;

const MultiSessionSchedulerConfig& MultiSessionScheduler::config() const noexcept { return impl_->cfg; }
std::int64_t MultiSessionScheduler::kv_stride() const noexcept { return impl_->kv_stride; }
KvEnvelope MultiSessionScheduler::envelope() const { return impl_->envelope; }

std::optional<std::int32_t> MultiSessionScheduler::admit(
    std::uint64_t request_id,
    std::int64_t prompt_tokens,
    std::int64_t restored_pos,
    std::optional<std::int64_t> cut_boundary) {
    if (prompt_tokens <= 0) {
        throw std::invalid_argument(
            "MultiSessionScheduler::admit: prompt_tokens must be positive, got " + std::to_string(prompt_tokens));
    }
    if (restored_pos < 0 || restored_pos > prompt_tokens) {
        throw std::invalid_argument(
            "MultiSessionScheduler::admit: restored_pos (" + std::to_string(restored_pos) + ") outside [0, " +
            std::to_string(prompt_tokens) + "]");
    }
    if (cut_boundary && *cut_boundary <= 0) {
        throw std::invalid_argument(
            "MultiSessionScheduler::admit: cut_boundary must be positive, got " + std::to_string(*cut_boundary));
    }
    if (prompt_tokens > impl_->cfg.max_context_per_session) {
        return std::nullopt;
    }
    const std::int32_t session = detail::lowest_free(impl_->used);
    if (session < 0) {
        return std::nullopt;
    }

    const auto su = static_cast<std::size_t>(session);
    impl_->used[su] = true;
    impl_->slots[su] = Impl::SessionSlot{
        .active = true,
        .request_id = request_id,
        .admission = impl_->next_admission++,
        .prompt_tokens = prompt_tokens,
        .fed = restored_pos,
        .cut_boundary = cut_boundary,
        .waiting = false,
        .coalesce_registered = false,
        .coalesce_woken = false,
        .coalesce_role = CoalesceRole::standalone,
        .ready_since = impl_->step_counter,
    };
    ++impl_->active_count;
    return session;
}

void MultiSessionScheduler::release(std::int32_t session) {
    Impl::SessionSlot& slot = impl_->active_slot(session, "MultiSessionScheduler::release");
    const std::uint64_t rid = slot.request_id;
    const bool was_reg = slot.coalesce_registered;
    slot = Impl::SessionSlot{};
    impl_->used[static_cast<std::size_t>(session)] = false;
    --impl_->active_count;
    if (impl_->coalescer != nullptr && was_reg) {
        impl_->coalescer->cancel(rid);
    }
}

void MultiSessionScheduler::advance_restored(std::int32_t session, std::int64_t restored_pos) {
    Impl::SessionSlot& slot = impl_->active_slot(session, "MultiSessionScheduler::advance_restored");
    if (restored_pos < slot.fed || restored_pos > slot.prompt_tokens) {
        throw std::invalid_argument(
            "MultiSessionScheduler::advance_restored: restored_pos (" + std::to_string(restored_pos) + ") outside [" +
            std::to_string(slot.fed) + ", " + std::to_string(slot.prompt_tokens) + "]");
    }
    slot.fed = restored_pos;
    slot.ready_since = impl_->step_counter;
    if (slot.cut_boundary && slot.fed >= *slot.cut_boundary) {
        slot.cut_boundary.reset();
    }
}

void MultiSessionScheduler::set_waiting(std::int32_t session, bool waiting) {
    impl_->active_slot(session, "MultiSessionScheduler::set_waiting").waiting = waiting;
}

void MultiSessionScheduler::set_cut_boundary(std::int32_t session, std::optional<std::int64_t> boundary) {
    if (boundary && *boundary <= 0) {
        throw std::invalid_argument(
            "MultiSessionScheduler::set_cut_boundary: boundary must be positive, got " + std::to_string(*boundary));
    }
    impl_->active_slot(session, "MultiSessionScheduler::set_cut_boundary").cut_boundary = boundary;
}

void MultiSessionScheduler::set_prefill_coalescer(PrefillCoalescer* coalescer) { impl_->coalescer = coalescer; }

std::optional<CoalescedAdmission> MultiSessionScheduler::admit_with_coalescing(
    std::uint64_t request_id,
    std::span<const std::int32_t> tokens,
    std::int64_t restored_pos,
    std::optional<std::int64_t> cut_boundary) {
    const std::optional<std::int32_t> session =
        admit(request_id, static_cast<std::int64_t>(tokens.size()), restored_pos, cut_boundary);
    if (!session) {
        return std::nullopt;
    }
    if (impl_->coalescer == nullptr) {
        return CoalescedAdmission{
            .session = *session,
            .decision = CoalesceDecision{.role = CoalesceRole::standalone},
        };
    }

    CoalesceDecision dec;
    try {
        dec = impl_->coalescer->register_inflight(request_id, tokens, restored_pos);
    } catch (...) {
        release(*session);
        throw;
    }

    Impl::SessionSlot& slot = impl_->slots[static_cast<std::size_t>(*session)];
    slot.coalesce_registered = dec.role != CoalesceRole::standalone;
    slot.coalesce_role = dec.role;
    if (dec.role == CoalesceRole::follower) {
        slot.waiting = true;
    }
    return CoalescedAdmission{.session = *session, .decision = dec};
}

std::vector<CoalescedWake> MultiSessionScheduler::poll_coalesced_followers() {
    std::vector<CoalescedWake> woken;
    if (impl_->coalescer == nullptr) {
        return woken;
    }
    for (std::int32_t s = 0; s < impl_->cfg.max_sessions; ++s) {
        Impl::SessionSlot& slot = impl_->slots[static_cast<std::size_t>(s)];
        if (!slot.active || !slot.waiting || slot.coalesce_woken || slot.coalesce_role != CoalesceRole::follower) {
            continue;
        }
        CoalesceAttach att = impl_->coalescer->poll_attach(slot.request_id);
        if (att.state == AttachState::waiting) {
            continue;
        }
        slot.coalesce_woken = true;
        if (att.state == AttachState::promoted_to_leader) {
            slot.coalesce_role = CoalesceRole::leader;
        } else if (att.state == AttachState::fallback_standalone) {
            slot.coalesce_role = CoalesceRole::standalone;
            slot.waiting = false;
        }
        woken.push_back(
            CoalescedWake{
                .session = s,
                .request_id = slot.request_id,
                .attach = std::move(att),
            });
    }
    return woken;
}

void MultiSessionScheduler::set_ragged_draft_hook(DraftLengthFn fn) { impl_->draft_hook = std::move(fn); }

std::int32_t MultiSessionScheduler::active_session_count() const { return impl_->active_count; }

std::int32_t MultiSessionScheduler::active_decoder_count() const {
    std::int32_t count = 0;
    for (const Impl::SessionSlot& slot : impl_->slots) {
        if (impl_->is_ready_decoder(slot)) {
            ++count;
        }
    }
    return count;
}

bool MultiSessionScheduler::is_ready_decoder(std::int32_t session) const {
    if (session < 0 || session >= impl_->cfg.max_sessions) {
        return false;
    }
    return impl_->is_ready_decoder(impl_->slots[static_cast<std::size_t>(session)]);
}

bool MultiSessionScheduler::next_step_is_chunk() const {
    bool any_ready = false;
    bool any_prefilling = false;
    for (const Impl::SessionSlot& slot : impl_->slots) {
        if (!slot.active || slot.waiting || slot.fed >= impl_->cfg.max_context_per_session) {
            continue;
        }
        if (slot.fed < slot.prompt_tokens) {
            if (impl_->prefill_end_limit(slot) > slot.fed) {
                any_prefilling = true;
            }
        } else {
            any_ready = true;
        }
    }
    return impl_->chooser.will_choose_chunk(any_ready, any_prefilling);
}

SessionKvBounds MultiSessionScheduler::session_bounds(std::int32_t session) const {
    const Impl::SessionSlot& slot = impl_->active_slot(session, "MultiSessionScheduler::session_bounds");
    return impl_->bounds_for(session, slot);
}

ScheduledStep MultiSessionScheduler::next_step() {
    ScheduledStep out;
    const std::int32_t ready_decoders = active_decoder_count();
    out.active_decoders = ready_decoders;

    std::vector<detail::Lane> lanes;
    std::vector<std::int32_t> lane_sessions;
    lanes.reserve(static_cast<std::size_t>(impl_->cfg.max_sessions));
    lane_sessions.reserve(static_cast<std::size_t>(impl_->cfg.max_sessions));

    const std::int32_t max_decode_bucket = impl_->cfg.decode_buckets.back();
    for (std::int32_t s = 0; s < impl_->cfg.max_sessions; ++s) {
        const Impl::SessionSlot& slot = impl_->slots[static_cast<std::size_t>(s)];
        if (!slot.active || slot.waiting || slot.fed >= impl_->cfg.max_context_per_session) {
            continue;
        }
        detail::Lane lane{.admission = slot.admission};
        if (slot.fed < slot.prompt_tokens) {
            lane.chunk = impl_->prefill_end_limit(slot) - slot.fed;
        } else {
            std::int32_t draft_len = 0;
            if (impl_->draft_hook) {
                draft_len = impl_->draft_hook(s, ready_decoders);
                if (draft_len < 0 || draft_len > kMaxDraftLength) {
                    throw std::invalid_argument(
                        "MultiSessionScheduler::next_step: DraftLengthFn returned " + std::to_string(draft_len) +
                        " outside [0, " + std::to_string(kMaxDraftLength) + "]");
                }
            }
            const std::int64_t remaining_ctx = impl_->cfg.max_context_per_session - slot.fed;
            const std::int64_t rows = std::min<std::int64_t>(
                {static_cast<std::int64_t>(1 + draft_len),
                 remaining_ctx,
                 static_cast<std::int64_t>(max_decode_bucket)});
            lane.part = detail::ReadyPart{
                .kind = PartKind::decode,
                .rows = static_cast<std::size_t>(rows),
                .since = slot.ready_since,
            };
        }
        lanes.push_back(lane);
        lane_sessions.push_back(s);
    }

    const detail::StepChoice choice = impl_->chooser.next(lanes);
    if (choice.empty()) {
        return out;
    }

    if (choice.chunk) {
        const std::size_t idx = *choice.chunk;
        const std::int32_t s = lane_sessions[idx];
        const Impl::SessionSlot& slot = impl_->slots[static_cast<std::size_t>(s)];
        out.is_chunk = true;
        out.chunk_session = s;
        out.chunk_first = slot.fed;
        out.chunk_rows = choice.rows;
        out.full_from = 0;
        out.chunk_bounds = impl_->bounds_for(s, slot);
        out.live_rows = static_cast<std::int32_t>(choice.rows);
        out.bucket_rows = select_graph_bucket(impl_->cfg.prefill_buckets, out.live_rows);
        return out;
    }

    out.is_chunk = false;
    out.decode_rows.reserve(choice.parts.size());
    std::int32_t total_rows = 0;
    for (const std::size_t idx : choice.parts) {
        const std::int32_t s = lane_sessions[idx];
        const Impl::SessionSlot& slot = impl_->slots[static_cast<std::size_t>(s)];
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access) -- chosen parts always carry a ReadyPart
        const detail::ReadyPart& part = *lanes[idx].part;
        const auto rows = static_cast<std::int32_t>(part.rows);
        out.decode_rows.push_back(
            ScheduledDecodeRow{
                .session = s,
                .kind = part.kind,
                .rows = rows,
                .bounds = impl_->bounds_for(s, slot),
            });
        total_rows += rows;
    }
    out.live_rows = total_rows;
    out.bucket_rows = select_graph_bucket(impl_->cfg.decode_buckets, total_rows);
    return out;
}

void MultiSessionScheduler::complete_step(const ScheduledStep& step, std::span<const std::int32_t> accepted_rows) {
    if (step.live_rows < 0) {
        throw std::invalid_argument(
            "MultiSessionScheduler::complete_step: step.live_rows must be non-negative, got " +
            std::to_string(step.live_rows));
    }
    if (step.live_rows == 0) {
        if (!step.decode_rows.empty()) {
            throw std::invalid_argument("MultiSessionScheduler::complete_step: empty step must not have decode_rows");
        }
        if (!accepted_rows.empty()) {
            throw std::invalid_argument(
                "MultiSessionScheduler::complete_step: accepted_rows must be empty for empty step");
        }
        return;
    }

    if (step.is_chunk) {
        Impl::SessionSlot& slot = impl_->active_slot(step.chunk_session, "MultiSessionScheduler::complete_step");
        if (step.chunk_rows <= 0 || step.chunk_first != slot.fed) {
            throw std::invalid_argument(
                "MultiSessionScheduler::complete_step: chunk step does not match session state");
        }
        std::int64_t fed_rows = step.chunk_rows;
        if (!accepted_rows.empty()) {
            if (accepted_rows.size() != 1u || accepted_rows[0] <= 0 || accepted_rows[0] > step.chunk_rows) {
                throw std::invalid_argument("MultiSessionScheduler::complete_step: invalid chunk accepted_rows");
            }
            fed_rows = accepted_rows[0];
        }
        if (slot.fed > slot.prompt_tokens || fed_rows > slot.prompt_tokens - slot.fed ||
            slot.fed > impl_->cfg.max_context_per_session || fed_rows > impl_->cfg.max_context_per_session - slot.fed) {
            throw std::invalid_argument("MultiSessionScheduler::complete_step: chunk exceeds prompt or context bounds");
        }
        ++impl_->step_counter;
        slot.fed += fed_rows;
        slot.ready_since = impl_->step_counter;
        if (slot.cut_boundary && slot.fed >= *slot.cut_boundary) {
            slot.cut_boundary.reset();
        }
        return;
    }

    if (step.decode_rows.empty()) {
        throw std::invalid_argument("MultiSessionScheduler::complete_step: non-chunk step has no decode_rows");
    }
    if (!accepted_rows.empty() && accepted_rows.size() != step.decode_rows.size()) {
        throw std::invalid_argument(
            "MultiSessionScheduler::complete_step: accepted_rows size (" + std::to_string(accepted_rows.size()) +
            ") != decode_rows size (" + std::to_string(step.decode_rows.size()) + ")");
    }

    std::vector<bool> seen(static_cast<std::size_t>(impl_->cfg.max_sessions), false);
    std::vector<std::int32_t> advance(step.decode_rows.size(), 0);
    for (std::size_t i = 0; i < step.decode_rows.size(); ++i) {
        const ScheduledDecodeRow& row = step.decode_rows[i];
        const Impl::SessionSlot& slot = impl_->active_slot(row.session, "MultiSessionScheduler::complete_step");
        if (seen[static_cast<std::size_t>(row.session)]) {
            throw std::invalid_argument(
                "MultiSessionScheduler::complete_step: duplicate session " + std::to_string(row.session) +
                " in decode_rows");
        }
        seen[static_cast<std::size_t>(row.session)] = true;
        if (row.rows <= 0 || row.bounds.kv_len != slot.fed) {
            throw std::invalid_argument(
                "MultiSessionScheduler::complete_step: decode row does not match session state");
        }
        const std::int32_t acc = accepted_rows.empty() ? row.rows : accepted_rows[i];
        if (acc < 1 || acc > row.rows) {
            throw std::invalid_argument(
                "MultiSessionScheduler::complete_step: accepted_rows[" + std::to_string(i) + "] (" +
                std::to_string(acc) + ") outside [1, " + std::to_string(row.rows) + "]");
        }
        if (slot.fed > impl_->cfg.max_context_per_session || acc > impl_->cfg.max_context_per_session - slot.fed) {
            throw std::invalid_argument(
                "MultiSessionScheduler::complete_step: accepted rows exceed max_context_per_session");
        }
        advance[i] = acc;
    }

    ++impl_->step_counter;
    for (std::size_t i = 0; i < step.decode_rows.size(); ++i) {
        Impl::SessionSlot& slot = impl_->slots[static_cast<std::size_t>(step.decode_rows[i].session)];
        slot.fed += advance[i];
        slot.ready_since = impl_->step_counter;
    }
}

}  // namespace amiom::engine
