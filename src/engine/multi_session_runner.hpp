// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "amiom/engine/multi_session_runner.hpp"

namespace amiom::engine {

struct MultiSessionRunner::Impl {
    MultiSessionScheduler* scheduler = nullptr;
    model::GraphRunner* graph_runner = nullptr;
    model::KvCache* kv_cache = nullptr;
    std::int64_t table_stride1 = 0;
    std::size_t vocab_size = 0;
    std::size_t max_decode_logit_rows = 0;
    std::size_t max_prefill_logit_rows = 0;
    Tensor logits_buf;  // preallocated rank-0 BF16 [max_logit_rows, vocab_size]
    PackedStepBounds packed{};
    std::vector<bool> seen_sessions;
    std::uint64_t next_step_id = 1;
    std::uint64_t executed_steps = 0;

    Impl(MultiSessionScheduler& sched, model::GraphRunner& runner, model::KvCache& kv);
};

}  // namespace amiom::engine
