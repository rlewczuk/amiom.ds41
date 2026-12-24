// SPDX-License-Identifier: Apache-2.0

#include "engine/multi_session_runner.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace amiom::engine {

namespace {

std::int64_t find_ratio1_stride(const model::LayerTable& table, std::int64_t fallback) noexcept {
    for (const model::KvGroup& g : table.groups()) {
        if (g.ratio == 1 && g.stride > 0) {
            return g.stride;
        }
    }
    return fallback;
}

void validate_accepted_rows_for_step(const ScheduledStep& step, std::span<const std::int32_t> accepted_rows) {
    if (accepted_rows.empty()) {
        return;
    }
    if (step.is_chunk) {
        if (accepted_rows.size() != 1u || accepted_rows[0] <= 0 || accepted_rows[0] != step.chunk_rows) {
            throw std::invalid_argument(
                "MultiSessionRunner: chunk accepted_rows must be empty or equal to {step.chunk_rows}");
        }
        return;
    }
    if (accepted_rows.size() != step.decode_rows.size()) {
        throw std::invalid_argument(
            "MultiSessionRunner: accepted_rows size (" + std::to_string(accepted_rows.size()) +
            ") != decode_rows size (" + std::to_string(step.decode_rows.size()) + ")");
    }
    for (std::size_t i = 0; i < step.decode_rows.size(); ++i) {
        if (accepted_rows[i] < 1 || accepted_rows[i] > step.decode_rows[i].rows) {
            throw std::invalid_argument(
                "MultiSessionRunner: accepted_rows[" + std::to_string(i) + "] (" + std::to_string(accepted_rows[i]) +
                ") outside [1, " + std::to_string(step.decode_rows[i].rows) + "]");
        }
    }
}

}  // namespace

MultiSessionRunner::Impl::Impl(MultiSessionScheduler& sched, model::GraphRunner& runner, model::KvCache& kv) :
    scheduler(&sched), graph_runner(&runner), kv_cache(&kv) {
    const model::LayerTable& kv_table = kv.layer_table();
    const model::LayerTable& gr_table = runner.decode_buffers().layer_table();
    const MultiSessionSchedulerConfig& scfg = sched.config();

    if (scfg.max_sessions > kv_table.sessions()) {
        throw std::invalid_argument(
            "MultiSessionRunner: scheduler max_sessions (" + std::to_string(scfg.max_sessions) +
            ") exceeds KvCache sessions (" + std::to_string(kv_table.sessions()) + ")");
    }
    if (scfg.max_context_per_session > kv_table.context_length()) {
        throw std::invalid_argument(
            "MultiSessionRunner: scheduler max_context_per_session (" + std::to_string(scfg.max_context_per_session) +
            ") exceeds KvCache context_length (" + std::to_string(kv_table.context_length()) + ")");
    }
    if (gr_table.sessions() != kv_table.sessions() || gr_table.context_length() != kv_table.context_length()) {
        throw std::invalid_argument("MultiSessionRunner: GraphRunner and KvCache LayerTables do not match");
    }
    if (static_cast<std::size_t>(scfg.decode_buckets.back()) > runner.decode_buffers().max_rows()) {
        throw std::invalid_argument(
            "MultiSessionRunner: scheduler max decode bucket (" + std::to_string(scfg.decode_buckets.back()) +
            ") exceeds GraphRunner decode max_rows (" + std::to_string(runner.decode_buffers().max_rows()) + ")");
    }
    if (scfg.prefill_buckets.back() > runner.config().prefill_buckets.back()) {
        throw std::invalid_argument(
            "MultiSessionRunner: scheduler max prefill bucket (" + std::to_string(scfg.prefill_buckets.back()) +
            ") exceeds GraphRunner max prefill bucket (" + std::to_string(runner.config().prefill_buckets.back()) +
            ")");
    }

    table_stride1 = find_ratio1_stride(kv_table, sched.kv_stride());
    vocab_size = static_cast<std::size_t>(kv_table.args().vocab_size);
    max_decode_logit_rows = runner.decode_buffers().max_logit_rows();
    max_prefill_logit_rows =
        runner.prefill_buffers() != nullptr ? runner.prefill_buffers()->max_logit_rows() : std::size_t{1u};

    const std::size_t max_logit_rows = std::max(max_decode_logit_rows, max_prefill_logit_rows);
    const Tensor swa0 = kv.swa_ring(0, 0);
    Device& rank0_dev = swa0.device();
    logits_buf = create_device_tensor(Shape{max_logit_rows, vocab_size}, DataType::BF16, rank0_dev);

    const std::size_t reserve_rows = std::max(
        static_cast<std::size_t>(scfg.decode_buckets.back()),
        static_cast<std::size_t>(runner.config().prefill_buckets.back()));
    packed.session_ids.reserve(reserve_rows);
    packed.positions.reserve(reserve_rows);
    packed.row_ids.reserve(reserve_rows);
    packed.kv_start.reserve(reserve_rows);
    packed.kv_len.reserve(reserve_rows);
    seen_sessions.assign(static_cast<std::size_t>(kv_table.sessions()), false);
}

MultiSessionRunner::MultiSessionRunner(
    MultiSessionScheduler& scheduler, model::GraphRunner& graph_runner, model::KvCache& kv_cache) :
    impl_(std::make_unique<Impl>(scheduler, graph_runner, kv_cache)) {}

MultiSessionRunner::~MultiSessionRunner() = default;
MultiSessionRunner::MultiSessionRunner(MultiSessionRunner&&) noexcept = default;
MultiSessionRunner& MultiSessionRunner::operator=(MultiSessionRunner&&) noexcept = default;

void MultiSessionRunner::pack_and_validate_step(const ScheduledStep& step, std::span<const std::int32_t> token_ids) {
    if (step.live_rows <= 0) {
        throw std::invalid_argument(
            "MultiSessionRunner::pack_and_validate_step: step.live_rows must be positive, got " +
            std::to_string(step.live_rows));
    }
    if (step.bucket_rows < step.live_rows) {
        throw std::invalid_argument(
            "MultiSessionRunner::pack_and_validate_step: bucket_rows (" + std::to_string(step.bucket_rows) +
            ") < live_rows (" + std::to_string(step.live_rows) + ")");
    }
    if (token_ids.size() != static_cast<std::size_t>(step.live_rows)) {
        throw std::invalid_argument(
            "MultiSessionRunner::pack_and_validate_step: token_ids size (" + std::to_string(token_ids.size()) +
            ") != step.live_rows (" + std::to_string(step.live_rows) + ")");
    }

    const MultiSessionSchedulerConfig& scfg = impl_->scheduler->config();
    const model::LayerTable& table = impl_->kv_cache->layer_table();
    const std::int64_t sched_stride = impl_->scheduler->kv_stride();
    const std::int64_t phys_stride = impl_->table_stride1;

    if (step.is_chunk) {
        if (!impl_->graph_runner->prefill_scratch_lease().is_owned()) {
            throw std::logic_error(
                "MultiSessionRunner: PrefillScratchLease is Released; call reacquire_prefill_scratch() before prefill");
        }
        if (step.chunk_session < 0 || step.chunk_session >= scfg.max_sessions) {
            throw std::invalid_argument(
                "MultiSessionRunner: chunk_session " + std::to_string(step.chunk_session) + " outside [0, " +
                std::to_string(scfg.max_sessions) + ")");
        }
        if (step.chunk_rows != step.live_rows || step.chunk_first < 0) {
            throw std::invalid_argument("MultiSessionRunner: invalid chunk_first or chunk_rows");
        }
        const std::int32_t max_prefill_bucket = impl_->graph_runner->config().prefill_buckets.back();
        if (step.chunk_rows > max_prefill_bucket) {
            throw std::invalid_argument("MultiSessionRunner: chunk_rows exceeds GraphRunner max prefill bucket");
        }
        if (step.bucket_rows > max_prefill_bucket) {
            throw std::invalid_argument("MultiSessionRunner: chunk bucket_rows exceeds GraphRunner max prefill bucket");
        }
        const SessionKvBounds live_bounds = impl_->scheduler->session_bounds(step.chunk_session);
        if (step.chunk_bounds.session != step.chunk_session) {
            throw std::invalid_argument("MultiSessionRunner: chunk_bounds.session mismatch");
        }
        const std::int64_t expected_sched_start = static_cast<std::int64_t>(step.chunk_session) * sched_stride;
        if (step.chunk_bounds.kv_start != expected_sched_start || step.chunk_bounds.kv_start != live_bounds.kv_start) {
            throw std::invalid_argument("MultiSessionRunner: chunk_bounds.kv_start out of session range");
        }
        if (step.chunk_bounds.kv_len != step.chunk_first || step.chunk_first != live_bounds.kv_len) {
            throw std::invalid_argument("MultiSessionRunner: chunk step does not match live scheduler kv_len");
        }
        if (step.chunk_bounds.max_context <= 0 || step.chunk_bounds.max_context > scfg.max_context_per_session ||
            step.chunk_bounds.max_context != live_bounds.max_context) {
            throw std::invalid_argument("MultiSessionRunner: chunk_bounds.max_context exceeds scheduler capacity");
        }
        if (step.chunk_first > step.chunk_bounds.max_context ||
            step.chunk_rows > step.chunk_bounds.max_context - step.chunk_first) {
            throw std::invalid_argument("MultiSessionRunner: chunk exceeds per-Session max_context");
        }

        const auto bucket = static_cast<std::size_t>(step.bucket_rows);
        const auto live = static_cast<std::size_t>(step.live_rows);
        const std::int64_t phys_start = static_cast<std::int64_t>(step.chunk_session) * phys_stride;

        impl_->packed.is_chunk = true;
        impl_->packed.live_rows = step.live_rows;
        impl_->packed.bucket_rows = step.bucket_rows;
        impl_->packed.session_ids.assign(bucket, -1);
        impl_->packed.positions.assign(bucket, -1);
        impl_->packed.row_ids.assign(bucket, -1);
        impl_->packed.kv_start.assign(bucket, 0);
        impl_->packed.kv_len.assign(bucket, 0);

        for (std::size_t i = 0; i < live; ++i) {
            const std::int64_t pos = step.chunk_first + static_cast<std::int64_t>(i);
            impl_->packed.session_ids[i] = step.chunk_session;
            impl_->packed.positions[i] = pos;
            impl_->packed.row_ids[i] = static_cast<std::int32_t>(phys_start + pos);
            impl_->packed.kv_start[i] = phys_start;
            impl_->packed.kv_len[i] = pos + 1;
        }
        return;
    }

    if (step.decode_rows.empty()) {
        throw std::invalid_argument("MultiSessionRunner: non-chunk step must have non-empty decode_rows");
    }
    if (static_cast<std::size_t>(step.bucket_rows) > impl_->graph_runner->decode_buffers().max_rows()) {
        throw std::invalid_argument(
            "MultiSessionRunner: bucket_rows (" + std::to_string(step.bucket_rows) +
            ") exceeds GraphRunner decode max_rows");
    }

    std::fill(impl_->seen_sessions.begin(), impl_->seen_sessions.end(), false);
    std::int64_t sum_rows = 0;
    for (const ScheduledDecodeRow& row : step.decode_rows) {
        if (row.session < 0 || row.session >= scfg.max_sessions) {
            throw std::invalid_argument(
                "MultiSessionRunner: decode row session " + std::to_string(row.session) + " outside [0, " +
                std::to_string(scfg.max_sessions) + ")");
        }
        if (impl_->seen_sessions[static_cast<std::size_t>(row.session)]) {
            throw std::invalid_argument(
                "MultiSessionRunner: duplicate session " + std::to_string(row.session) + " in decode_rows");
        }
        impl_->seen_sessions[static_cast<std::size_t>(row.session)] = true;
        if (row.rows <= 0) {
            throw std::invalid_argument("MultiSessionRunner: decode row count must be positive");
        }
        if (table.sessions() > 1 && row.rows > 32) {
            throw std::invalid_argument(
                "MultiSessionRunner: per-Session rows (" + std::to_string(row.rows) +
                ") exceed multi-session SWA ring limit (32)");
        }
        const SessionKvBounds live_bounds = impl_->scheduler->session_bounds(row.session);
        if (row.bounds.session != row.session) {
            throw std::invalid_argument("MultiSessionRunner: decode row bounds.session mismatch");
        }
        const std::int64_t expected_sched_start = static_cast<std::int64_t>(row.session) * sched_stride;
        if (row.bounds.kv_start != expected_sched_start || row.bounds.kv_start != live_bounds.kv_start) {
            throw std::invalid_argument("MultiSessionRunner: decode row kv_start out of session range");
        }
        if (row.bounds.kv_len < 0 || row.bounds.kv_len != live_bounds.kv_len) {
            throw std::invalid_argument("MultiSessionRunner: decode row kv_len does not match live scheduler state");
        }
        if (row.bounds.max_context <= 0 || row.bounds.max_context > scfg.max_context_per_session ||
            row.bounds.max_context != live_bounds.max_context) {
            throw std::invalid_argument("MultiSessionRunner: decode row bounds.max_context exceeds scheduler capacity");
        }
        if (row.bounds.kv_len > row.bounds.max_context || row.rows > row.bounds.max_context - row.bounds.kv_len) {
            throw std::invalid_argument("MultiSessionRunner: decode row kv_len + rows exceeds per-Session max_context");
        }
        sum_rows += row.rows;
    }
    if (sum_rows != static_cast<std::int64_t>(step.live_rows)) {
        throw std::invalid_argument(
            "MultiSessionRunner: sum of decode_rows (" + std::to_string(sum_rows) + ") != step.live_rows (" +
            std::to_string(step.live_rows) + ")");
    }

    const auto bucket = static_cast<std::size_t>(step.bucket_rows);
    impl_->packed.is_chunk = false;
    impl_->packed.live_rows = step.live_rows;
    impl_->packed.bucket_rows = step.bucket_rows;
    impl_->packed.session_ids.assign(bucket, -1);
    impl_->packed.positions.assign(bucket, -1);
    impl_->packed.row_ids.assign(bucket, -1);
    impl_->packed.kv_start.assign(bucket, 0);
    impl_->packed.kv_len.assign(bucket, 0);

    std::size_t out_idx = 0;
    for (const ScheduledDecodeRow& row : step.decode_rows) {
        const std::int64_t phys_start = static_cast<std::int64_t>(row.session) * phys_stride;
        for (std::int32_t r = 0; r < row.rows; ++r) {
            const std::int64_t pos = row.bounds.kv_len + static_cast<std::int64_t>(r);
            impl_->packed.session_ids[out_idx] = row.session;
            impl_->packed.positions[out_idx] = pos;
            impl_->packed.row_ids[out_idx] = static_cast<std::int32_t>(phys_start + pos);
            impl_->packed.kv_start[out_idx] = phys_start;
            impl_->packed.kv_len[out_idx] = pos + 1;
            ++out_idx;
        }
    }
}

StepExecutionResult MultiSessionRunner::execute_step(
    const ScheduledStep& step,
    std::span<const std::int32_t> token_ids,
    model::ColdExpertHook& cold_hook,
    const ExecuteStepOptions& opts) {
    if (opts.complete_scheduler) {
        validate_accepted_rows_for_step(step, opts.accepted_rows);
    }
    if (step.is_chunk) {
        if (opts.project_chunk_last_logit && impl_->max_prefill_logit_rows < 1u) {
            throw std::invalid_argument("MultiSessionRunner: GraphRunner prefill max_logit_rows < 1");
        }
    } else if (step.live_rows > 0 && static_cast<std::size_t>(step.live_rows) > impl_->max_decode_logit_rows) {
        throw std::invalid_argument(
            "MultiSessionRunner: live_rows (" + std::to_string(step.live_rows) +
            ") exceeds GraphRunner max_decode_logit_rows (" + std::to_string(impl_->max_decode_logit_rows) + ")");
    }

    pack_and_validate_step(step, token_ids);

    StepExecutionResult res;
    res.is_chunk = step.is_chunk;
    res.live_rows = step.live_rows;
    res.bucket_rows = step.bucket_rows;

    if (step.is_chunk) {
        model::HeadOutputs head_out{};
        if (opts.project_chunk_last_logit) {
            res.logits_rank0 =
                impl_->logits_buf.view(0u, Shape{1u, impl_->vocab_size}, DataType::BF16, StorageLayout::RowMajor);
            res.session_slices.push_back(
                SessionLogitSlice{.session = step.chunk_session, .logit_row_offset = 0, .logit_row_count = 1});
            head_out.logit_start_row = model::kLogitStartFromTail;
            head_out.logit_row_count = 1u;
            head_out.logits_rank0 = &res.logits_rank0;
            head_out.argmax_ids_host = opts.compute_argmax ? &res.argmax_ids : nullptr;
            head_out.compute_argmax = opts.compute_argmax;
        }

        const model::PrefillInputs prefill_in{
            .step_id_base = impl_->next_step_id,
            .token_ids = token_ids,
            .start_pos = step.chunk_first,
            .chunk_tokens = static_cast<std::uint32_t>(step.chunk_rows),
            .full_from_positions = {},
            .debug = nullptr,
        };
        model::CedStats ced_stats{};
        // GraphRunner::run_prefill delegates to run_ced_prefill, which calls KvCache::on_step_fed().
        impl_->graph_runner->run_prefill(
            *impl_->kv_cache,
            opts.engram,
            cold_hook,
            nullptr,
            step.chunk_session,
            prefill_in,
            head_out,
            opts.ced_cfg,
            opts.prefill_taps_out,
            &ced_stats);
        const std::uint64_t consumed_chunks =
            std::max<std::uint64_t>(1u, static_cast<std::uint64_t>(ced_stats.chunks_skipped) + ced_stats.chunks_full);
        impl_->next_step_id += consumed_chunks;
        ++impl_->executed_steps;

        if (opts.complete_scheduler) {
            impl_->scheduler->complete_step(step, opts.accepted_rows);
        }
        return res;
    }

    const Shape decode_logits_shape{static_cast<std::size_t>(step.live_rows), impl_->vocab_size};
    res.logits_rank0 = impl_->logits_buf.view(0u, decode_logits_shape, DataType::BF16, StorageLayout::RowMajor);
    res.session_slices.reserve(step.decode_rows.size());
    std::int32_t offset = 0;
    for (const ScheduledDecodeRow& row : step.decode_rows) {
        res.session_slices.push_back(
            SessionLogitSlice{.session = row.session, .logit_row_offset = offset, .logit_row_count = row.rows});
        offset += row.rows;
    }

    const model::HeadOutputs head_out{
        .logit_start_row = 0u,
        .logit_row_count = static_cast<std::uint32_t>(step.live_rows),
        .argmax_ids_host = opts.compute_argmax ? &res.argmax_ids : nullptr,
        .logits_rank0 = &res.logits_rank0,
        .compute_argmax = opts.compute_argmax,
    };
    const model::StepInputs step_in{
        .step_id = impl_->next_step_id,
        .bucket_rows = step.bucket_rows,
        .token_ids = token_ids,
        .session_ids =
            std::span<const std::int32_t>{impl_->packed.session_ids.data(), static_cast<std::size_t>(step.live_rows)},
        .positions =
            std::span<const std::int64_t>{impl_->packed.positions.data(), static_cast<std::size_t>(step.live_rows)},
        .start_pos = 0,
        .update_kv_reach = false,
        .skipped_for_ced = false,
    };

    impl_->graph_runner->run_step(*impl_->kv_cache, opts.engram, cold_hook, step_in, head_out, opts.taps);
    ++impl_->next_step_id;
    ++impl_->executed_steps;

    if (opts.complete_scheduler) {
        commit_step(step, opts.accepted_rows);
    }
    return res;
}

void MultiSessionRunner::commit_step(const ScheduledStep& step, std::span<const std::int32_t> accepted_rows) {
    if (step.live_rows < 0) {
        throw std::invalid_argument(
            "MultiSessionRunner::commit_step: step.live_rows must be non-negative, got " +
            std::to_string(step.live_rows));
    }
    if (step.live_rows == 0) {
        if (!step.decode_rows.empty()) {
            throw std::invalid_argument("MultiSessionRunner::commit_step: empty step must not have decode_rows");
        }
        if (!accepted_rows.empty()) {
            throw std::invalid_argument("MultiSessionRunner::commit_step: accepted_rows must be empty for empty step");
        }
        return;
    }
    validate_accepted_rows_for_step(step, accepted_rows);
    impl_->scheduler->complete_step(step, accepted_rows);
    if (!step.is_chunk) {
        for (std::size_t i = 0; i < step.decode_rows.size(); ++i) {
            const std::int32_t acc = accepted_rows.empty() ? step.decode_rows[i].rows : accepted_rows[i];
            impl_->kv_cache->on_step_fed(step.decode_rows[i].session, acc, false);
        }
    }
}

void MultiSessionRunner::reset_session(std::int32_t session, Stream* stream) {
    const std::int32_t max_sessions = impl_->scheduler->config().max_sessions;
    if (session < 0 || session >= max_sessions) {
        throw std::invalid_argument(
            "MultiSessionRunner::reset_session: session " + std::to_string(session) + " outside [0, " +
            std::to_string(max_sessions) + ")");
    }
    impl_->kv_cache->reset_session(session, stream);
}

const PackedStepBounds& MultiSessionRunner::last_packed_bounds() const noexcept { return impl_->packed; }

std::uint64_t MultiSessionRunner::executed_steps() const noexcept { return impl_->executed_steps; }

}  // namespace amiom::engine
