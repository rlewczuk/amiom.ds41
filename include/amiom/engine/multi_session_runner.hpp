// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "amiom/engine/multi_session_scheduler.hpp"
#include "amiom/engram/streamer.hpp"
#include "amiom/model/ced_prefill.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/graph_runner.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::engine {

struct PackedStepBounds {
    bool is_chunk = false;
    std::int32_t live_rows = 0;
    std::int32_t bucket_rows = 0;
    std::vector<std::int32_t> session_ids;  // [bucket_rows], -1 for padded rows [live_rows, bucket_rows)
    std::vector<std::int64_t> positions;    // [bucket_rows], -1 for padded rows
    std::vector<std::int32_t> row_ids;      // [bucket_rows], ratio-1 KV pool write row, -1 for padded rows
    std::vector<std::int64_t> kv_start;     // [bucket_rows], per-Session ratio-1 kv_start, 0 for padded rows
    std::vector<std::int64_t> kv_len;       // [bucket_rows], per-Session post-row compress_len, 0 for padded rows
};

struct SessionLogitSlice {
    std::int32_t session = -1;
    std::int32_t logit_row_offset = 0;
    std::int32_t logit_row_count = 0;
};

struct StepExecutionResult {
    bool is_chunk = false;
    std::int32_t live_rows = 0;
    std::int32_t bucket_rows = 0;
    Tensor logits_rank0{};  // zero-copy view into preallocated rank-0 BF16 [logit_rows, vocab_size] buffer
    std::vector<SessionLogitSlice> session_slices{};
    std::vector<std::int32_t> argmax_ids{};
};

struct ExecuteStepOptions {
    engram::EngramStreamer* engram = nullptr;
    bool compute_argmax = true;
    bool project_chunk_last_logit = true;
    bool complete_scheduler = true;
    std::span<const std::int32_t> accepted_rows{};
    model::CedConfig ced_cfg = {.enable_ced = false};
    model::TapCaptureConfig taps{};
    Tensor* prefill_taps_out = nullptr;  // optional [min(chunk_rows, dspark_tap_rows), 3*dim] tail capture
};

// Device-aware continuous-batching runner wiring MultiSessionScheduler onto GraphRunner + KvCache.
// Lives in static library amiom_engine_device so amiom_engine stays strictly HIP-free.
class MultiSessionRunner {
public:
    MultiSessionRunner(MultiSessionScheduler& scheduler, model::GraphRunner& graph_runner, model::KvCache& kv_cache);
    ~MultiSessionRunner();

    MultiSessionRunner(const MultiSessionRunner&) = delete;
    MultiSessionRunner& operator=(const MultiSessionRunner&) = delete;
    MultiSessionRunner(MultiSessionRunner&&) noexcept;
    MultiSessionRunner& operator=(MultiSessionRunner&&) noexcept;

    // Validates Session bounds, KV ranges, bucket capacity, and PrefillScratchLease (for chunks),
    // and packs per-row positions, row_ids, and per-Session kv_start/kv_len with -1 pad sentinels
    // into preallocated host staging before any GPU dispatch.
    void pack_and_validate_step(const ScheduledStep& step, std::span<const std::int32_t> token_ids);

    // Executes one ScheduledStep via GraphRunner::run_step() or GraphRunner::run_prefill(),
    // updating KvCache::on_step_fed() (without double-feeding on run_prefill()) and optionally
    // completing the step on MultiSessionScheduler, with zero per-step Device::allocated_bytes() growth.
    [[nodiscard]] StepExecutionResult execute_step(
        const ScheduledStep& step,
        std::span<const std::int32_t> token_ids,
        model::ColdExpertHook& cold_hook,
        const ExecuteStepOptions& opts = {});

    // Commits a step executed with complete_scheduler = false, advancing KvCache::on_step_fed()
    // (on decode steps) and MultiSessionScheduler::complete_step() by exact accepted_rows.
    void commit_step(const ScheduledStep& step, std::span<const std::int32_t> accepted_rows = {});

    void reset_session(std::int32_t session, Stream* stream = nullptr);

    [[nodiscard]] const PackedStepBounds& last_packed_bounds() const noexcept;
    [[nodiscard]] std::uint64_t executed_steps() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace amiom::engine
