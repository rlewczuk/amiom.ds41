// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "amiom/engine/multi_session_scheduler.hpp"
#include "engine/scheduler.hpp"

namespace amiom::engine {

struct MultiSessionScheduler::Impl {
    struct SessionSlot {
        bool active = false;
        std::uint64_t request_id = 0;
        std::uint64_t admission = 0;
        std::int64_t prompt_tokens = 0;
        std::int64_t fed = 0;
        std::optional<std::int64_t> cut_boundary{};
        bool waiting = false;
        bool coalesce_registered = false;
        bool coalesce_woken = false;
        CoalesceRole coalesce_role = CoalesceRole::standalone;
        std::uint64_t ready_since = 0;
    };

    MultiSessionSchedulerConfig cfg{};
    KvEnvelope envelope{};
    std::int64_t kv_stride = 0;
    detail::StepChooser chooser;
    std::vector<SessionSlot> slots;
    std::vector<bool> used;
    DraftLengthFn draft_hook{};
    PrefillCoalescer* coalescer = nullptr;
    std::uint64_t next_admission = 0;
    std::uint64_t step_counter = 0;
    std::int32_t active_count = 0;

    explicit Impl(const MultiSessionSchedulerConfig& config);

    [[nodiscard]] SessionSlot& active_slot(std::int32_t session, const char* caller);
    [[nodiscard]] const SessionSlot& active_slot(std::int32_t session, const char* caller) const;
    [[nodiscard]] bool is_ready_decoder(const SessionSlot& slot) const noexcept;
    [[nodiscard]] std::int64_t prefill_end_limit(const SessionSlot& slot) const;
    [[nodiscard]] SessionKvBounds bounds_for(std::int32_t session, const SessionSlot& slot) const noexcept;
};

}  // namespace amiom::engine
