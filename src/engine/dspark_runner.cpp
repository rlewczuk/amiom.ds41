// SPDX-License-Identifier: Apache-2.0

#include "amiom/engine/dspark_runner.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/engine/dspark_grammar.hpp"
#include "amiom/engine/dspark_verify.hpp"
#include "amiom/engram/streamer.hpp"

namespace amiom::engine {

namespace {

constexpr const char* kPrefix = "DsparkEngineRunner: ";
constexpr std::size_t kPromptCacheTapRows = 128u;

bool is_greedy_sampling(const dense::Sampling& sampling) noexcept {
    return sampling.temperature < dense::kGreedyTemperatureEps || sampling.top_k == 1;
}

void append_unique(std::vector<std::int32_t>& dst, std::span<const std::int32_t> ids) {
    for (const std::int32_t id : ids) {
        if (std::find(dst.begin(), dst.end(), id) == dst.end()) {
            dst.push_back(id);
        }
    }
}

engram::SessionHasherState advance_session_hasher_state(
    engram::SessionHasherState state, std::span<const std::int32_t> tokens) noexcept {
    for (const std::int32_t tok : tokens) {
        if (state.tail_len < static_cast<std::uint8_t>(engram::kHistory)) {
            state.tail[state.tail_len++] = tok;
        } else {
            for (std::size_t h = 0; h + 1 < static_cast<std::size_t>(engram::kHistory); ++h) {
                state.tail[h] = state.tail[h + 1];
            }
            state.tail[engram::kHistory - 1] = tok;
        }
        ++state.next_pos;
    }
    return state;
}

}  // namespace

struct DsparkEngineRunner::Impl {
    struct Session {
        bool attached = false;
        DsparkSessionConfig config{};
        std::vector<std::int32_t> effective_stop{};
        std::unique_ptr<grammar::Matcher> matcher{};
        std::int32_t pending_token = -1;  // next token to feed at scheduler kv_len
        std::int32_t emitted_count = 0;
        bool stop_hit = false;
        std::vector<std::int32_t> prepared_drafts{};
        DsparkGrammarTrimResult prepared_trim{};
    };

    Impl(
        DsparkGatingConfig cfg,
        MultiSessionScheduler& sched,
        MultiSessionRunner& run,
        model::ColdExpertHook& hook,
        const model::DsparkWeights& w,
        model::DsparkRingPool& ring_pool,
        model::DsparkRingScratch& scratch,
        model::DsparkDrafter& draft,
        model::BackboneStepBuffers& bufs,
        Device& dev,
        DevicePromptCache* cache,
        engram::EngramStreamer* streamer) :
        gate(std::move(cfg)),
        scheduler(sched),
        runner(run),
        cold_hook(hook),
        weights(w),
        rings(ring_pool),
        ring_scratch(scratch),
        drafter(draft),
        backbone_bufs(bufs),
        rank0_device(dev),
        prompt_cache(cache),
        engram(streamer),
        max_sessions(sched.config().max_sessions),
        vocab_size(static_cast<std::size_t>(w.config.vocab_size)),
        dim(static_cast<std::size_t>(w.config.dim)) {
        if (w.config.vocab_size <= 0 || w.config.dim <= 0) {
            throw std::invalid_argument(std::string(kPrefix) + "invalid DSpark weights geometry");
        }
        if (rings.config().max_sessions < max_sessions) {
            throw std::invalid_argument(
                std::string(kPrefix) + "DsparkRingPool max_sessions (" + std::to_string(rings.config().max_sessions) +
                ") < scheduler max_sessions (" + std::to_string(max_sessions) + ")");
        }
        if (drafter.config().batch_buckets.empty() || drafter.config().batch_buckets.back() < max_sessions) {
            throw std::invalid_argument(
                std::string(kPrefix) + "DsparkDrafter batch_buckets.back() must be >= scheduler max_sessions");
        }
        max_bucket = std::max(gate.config().decode_buckets.back(), scheduler.config().decode_buckets.back());
        decode_taps =
            create_device_tensor(Shape{static_cast<std::size_t>(max_bucket), 3u * dim}, DataType::BF16, rank0_device);
        if (prompt_cache != nullptr) {
            prompt_taps = zeros(
                Shape{static_cast<std::size_t>(max_sessions) * kPromptCacheTapRows, 3u * dim},
                DataType::BF16,
                rank0_device);
            prompt_tap_slots.reserve(static_cast<std::size_t>(max_sessions));
            const std::size_t slot_bytes = kPromptCacheTapRows * 3u * dim * sizeof(std::uint16_t);
            for (int s = 0; s < max_sessions; ++s) {
                prompt_tap_slots.push_back(prompt_taps.view(
                    static_cast<std::size_t>(s) * slot_bytes, Shape{kPromptCacheTapRows, 3u * dim}, DataType::BF16));
            }
        }
        sessions.resize(static_cast<std::size_t>(max_sessions));
        draft_requests.reserve(static_cast<std::size_t>(max_sessions));
        draft_results.reserve(static_cast<std::size_t>(max_sessions));
        signals.reserve(static_cast<std::size_t>(max_sessions));
        accepted_by_decision.reserve(static_cast<std::size_t>(max_sessions));
        saved_engram_states.reserve(static_cast<std::size_t>(max_sessions));
        step_tokens.reserve(static_cast<std::size_t>(max_bucket));
        logits_bits.resize(static_cast<std::size_t>(max_bucket) * vocab_size);
        lane_logits.resize(static_cast<std::size_t>(kDsparkMaxDraftLen + 1) * vocab_size);
        scheduler.set_ragged_draft_hook(gate.make_scheduler_hook());
    }

    ~Impl() { scheduler.set_ragged_draft_hook(DraftLengthFn{}); }

    Session& require_session(std::int32_t session, const char* caller) {
        if (session < 0 || session >= max_sessions) {
            throw std::invalid_argument(
                std::string(kPrefix) + caller + ": session " + std::to_string(session) + " outside [0, " +
                std::to_string(max_sessions) + ")");
        }
        auto& slot = sessions[static_cast<std::size_t>(session)];
        if (!slot.has_value() || !slot->attached) {
            throw std::invalid_argument(
                std::string(kPrefix) + caller + ": session " + std::to_string(session) + " is not attached");
        }
        return *slot;
    }

    std::optional<std::size_t> find_decision(const DsparkBatchPlan& plan, std::int32_t session) const noexcept {
        for (std::size_t i = 0; i < plan.decisions.size(); ++i) {
            if (plan.decisions[i].session == session) {
                return i;
            }
        }
        return std::nullopt;
    }

    DsparkSessionStepOutput make_chunk_output(std::int32_t session) const {
        DsparkSessionStepOutput out;
        out.session = session;
        out.telemetry.session = session;
        out.telemetry.lambda_star = gate.lambda_star();
        return out;
    }

    DsparkSessionStepOutput run_chunk_step(const ScheduledStep& step) {
        Session& st = require_session(step.chunk_session, "run_next_step");
        const auto prompt_len = static_cast<std::int64_t>(st.config.prompt_tokens.size());
        if (step.chunk_first < 0 || step.chunk_rows <= 0 || step.chunk_first > prompt_len ||
            step.chunk_rows > prompt_len - step.chunk_first) {
            throw std::logic_error(std::string(kPrefix) + "chunk step exceeds the session's prompt tokens");
        }
        const auto tokens =
            std::span<const std::int32_t>(st.config.prompt_tokens)
                .subspan(static_cast<std::size_t>(step.chunk_first), static_cast<std::size_t>(step.chunk_rows));
        const model::DsparkSessionCursor ring_cursor = rings.cursor(step.chunk_session);
        const bool extend_ring = ring_cursor.valid_len > 0 && ring_cursor.committed_pos == step.chunk_first;
        Tensor chunk_taps{};
        std::size_t chunk_tap_rows = 0;
        ExecuteStepOptions opts;
        opts.engram = engram;
        opts.compute_argmax = false;
        opts.project_chunk_last_logit = true;
        opts.complete_scheduler = true;
        if (extend_ring) {
            if (!prefill_taps.buffer()) {
                throw std::logic_error(std::string(kPrefix) + "partial Prompt Cache restore has no prefill tap buffer");
            }
            chunk_tap_rows = static_cast<std::size_t>(std::min<std::int64_t>(step.chunk_rows, kPromptCacheTapRows));
            chunk_taps = prefill_taps.view(0u, Shape{chunk_tap_rows, 3u * dim}, DataType::BF16);
            opts.prefill_taps_out = &chunk_taps;
        }
        const StepExecutionResult exec = runner.execute_step(step, tokens, cold_hook, opts);
        if (extend_ring) {
            const model::DsparkContextUpdate update{
                .session_id = step.chunk_session,
                .start_pos = step.chunk_first + step.chunk_rows - static_cast<std::int64_t>(chunk_tap_rows),
                .tap_row_offset = 0,
                .row_count = static_cast<std::int32_t>(chunk_tap_rows),
            };
            rings.update_context_batch(
                weights, std::span<const model::DsparkContextUpdate>{&update, 1u}, chunk_taps, ring_scratch);
        }

        DsparkSessionStepOutput out = make_chunk_output(step.chunk_session);
        out.telemetry.active_decoders = step.active_decoders;
        if (step.chunk_first + step.chunk_rows != prompt_len) {
            return out;
        }
        if (!exec.logits_rank0.buffer() || exec.logits_rank0.numel() != vocab_size) {
            throw std::logic_error(std::string(kPrefix) + "final prefill chunk did not project its logit row");
        }
        std::vector<std::uint16_t> one_bits(vocab_size);
        copy_to_host(
            rank0_device.compute_stream(),
            exec.logits_rank0,
            0,
            std::as_writable_bytes(std::span<std::uint16_t>{one_bits}),
            true);
        for (std::size_t i = 0; i < vocab_size; ++i) {
            lane_logits[i] = BFloat16{one_bits[i]}.to_float();
        }
        const std::int32_t remaining = st.config.max_new_tokens - st.emitted_count;
        if (remaining <= 0) {
            throw std::logic_error(std::string(kPrefix) + "final chunk reached for a finished session");
        }
        std::vector<std::uint64_t> mask_storage;
        std::vector<std::span<const std::uint64_t>> mask_spans;
        if (st.matcher && st.config.vocabulary.has_value()) {
            mask_storage.assign(st.config.vocabulary->words(), 0);
            build_grammar_row_mask(*st.matcher, *st.config.vocabulary, mask_storage);
            mask_spans.emplace_back(mask_storage);
        }
        VerifyInput input;
        input.draft_tokens = {};
        input.target_logits = std::span<const float>{lane_logits.data(), vocab_size};
        input.vocab_size = vocab_size;
        input.sampling = st.config.sampling;
        input.abs_emitted_pos = prompt_len;
        input.row_masks = mask_spans;
        input.stop_tokens = st.effective_stop;
        input.remaining_max_tokens = remaining;
        VerifyOutcome outcome = verify_sample_and_match(input);
        if (outcome.emitted_tokens.empty()) {
            throw std::logic_error(std::string(kPrefix) + "final prefill chunk emitted no token");
        }
        if (st.matcher && st.config.vocabulary.has_value()) {
            commit_verified_tokens(*st.matcher, outcome.emitted_tokens, st.config.vocabulary->end_ids());
        }
        st.emitted_count += static_cast<std::int32_t>(outcome.emitted_tokens.size());
        st.pending_token = outcome.emitted_tokens.back();
        st.stop_hit = outcome.stop_hit;

        out.accepted_tokens = static_cast<std::int32_t>(outcome.emitted_tokens.size());
        out.accepted_drafts = std::max<std::int32_t>(0, out.accepted_tokens - 1);
        out.emitted_tokens = std::move(outcome.emitted_tokens);
        out.stop_hit = outcome.stop_hit;
        out.telemetry.accepted_tokens = out.accepted_tokens;
        out.telemetry.accepted_drafts = out.accepted_drafts;
        out.telemetry.gate_reason = GateReason::Enabled;
        return out;
    }

    DsparkRunnerStepResult run_decode_step(const ScheduledStep& step, const DsparkBatchPlan& plan) {
        const std::size_t lane_count = step.decode_rows.size();
        std::vector<DsparkGateDecision> lane_decisions;
        lane_decisions.reserve(lane_count);
        for (const ScheduledDecodeRow& row : step.decode_rows) {
            const std::optional<std::size_t> found = find_decision(plan, row.session);
            if (!found) {
                throw std::logic_error(
                    std::string(kPrefix) + "decode session " + std::to_string(row.session) +
                    " is missing from the gate plan");
            }
            lane_decisions.push_back(plan.decisions[*found]);
        }
        DsparkBatchPlan observed = plan;
        observed.total_live_rows = step.live_rows;
        for (DsparkGateDecision& decision : observed.decisions) {
            std::int32_t actual_d = 0;
            for (const ScheduledDecodeRow& row : step.decode_rows) {
                if (row.session == decision.session) {
                    actual_d = std::max(0, row.rows - 1);
                    break;
                }
            }
            decision.draft_len = std::min(decision.draft_len, actual_d);
        }

        step_tokens.clear();
        for (std::size_t i = 0; i < lane_count; ++i) {
            const ScheduledDecodeRow& row = step.decode_rows[i];
            Session& st = require_session(row.session, "run_next_step");
            if (st.pending_token < 0) {
                throw std::logic_error(
                    std::string(kPrefix) + "session " + std::to_string(row.session) + " has no pending token");
            }
            const std::int32_t d = row.rows - 1;
            if (d < 0 || d > lane_decisions[i].draft_len || static_cast<std::size_t>(d) > st.prepared_drafts.size()) {
                throw std::logic_error(
                    std::string(kPrefix) + "Verify Window rows exceed planned drafts for session " +
                    std::to_string(row.session));
            }
            step_tokens.push_back(st.pending_token);
            for (std::int32_t k = 0; k < d; ++k) {
                step_tokens.push_back(st.prepared_drafts[static_cast<std::size_t>(k)]);
            }
        }

        ExecuteStepOptions opts;
        opts.engram = engram;
        opts.compute_argmax = false;
        opts.complete_scheduler = false;
        if (!plan.block_skip_all) {
            opts.taps = model::TapCaptureConfig{
                .l37_39_taps = &decode_taps,
                .tap_start_row = 0u,
                .tap_row_count = static_cast<std::uint32_t>(step.live_rows),
                .tap_dst_row = 0u,
            };
        }
        if (engram != nullptr) {
            saved_engram_states.clear();
            for (const ScheduledDecodeRow& row : step.decode_rows) {
                saved_engram_states.push_back(engram->save_session_state(row.session));
            }
        }
        const StepExecutionResult exec = runner.execute_step(step, step_tokens, cold_hook, opts);
        const std::size_t live_vocab = static_cast<std::size_t>(step.live_rows) * vocab_size;
        if (!exec.logits_rank0.buffer() || exec.logits_rank0.numel() != live_vocab) {
            throw std::logic_error(std::string(kPrefix) + "decode step logits shape mismatch");
        }
        copy_to_host(
            rank0_device.compute_stream(),
            exec.logits_rank0,
            0,
            std::as_writable_bytes(std::span<std::uint16_t>{logits_bits.data(), live_vocab}),
            true);

        std::vector<std::int32_t> accepted_rows;
        accepted_rows.reserve(lane_count);
        std::vector<DsparkSessionStepOutput> outputs;
        outputs.reserve(lane_count);
        mask_spans.clear();
        for (std::size_t i = 0; i < lane_count; ++i) {
            const ScheduledDecodeRow& row = step.decode_rows[i];
            Session& st = require_session(row.session, "run_next_step");
            const std::int32_t d = row.rows - 1;
            if (exec.session_slices.size() != lane_count || exec.session_slices[i].session != row.session ||
                exec.session_slices[i].logit_row_count != row.rows) {
                throw std::logic_error(std::string(kPrefix) + "decode session slices do not match decode rows");
            }
            const std::size_t logit_offset = static_cast<std::size_t>(exec.session_slices[i].logit_row_offset);
            const std::size_t rows = static_cast<std::size_t>(row.rows);
            for (std::size_t r = 0; r < rows; ++r) {
                const std::size_t src_row = logit_offset + r;
                const std::uint16_t* src = logits_bits.data() + src_row * vocab_size;
                float* dst = lane_logits.data() + r * vocab_size;
                for (std::size_t v = 0; v < vocab_size; ++v) {
                    dst[v] = BFloat16{src[v]}.to_float();
                }
            }
            mask_spans.clear();
            if (st.matcher) {
                if (st.prepared_trim.row_masks.size() < std::size_t{1} + static_cast<std::size_t>(d)) {
                    throw std::logic_error(std::string(kPrefix) + "grammar row masks shorter than Verify Window");
                }
                for (std::int32_t r = 0; r <= d; ++r) {
                    mask_spans.emplace_back(st.prepared_trim.row_masks[static_cast<std::size_t>(r)]);
                }
            }
            const std::int32_t remaining = st.config.max_new_tokens - st.emitted_count;
            if (remaining <= 0) {
                throw std::logic_error(
                    std::string(kPrefix) + "finished session " + std::to_string(row.session) +
                    " must be released before the next decode step");
            }
            VerifyInput input;
            input.anchor_token = st.pending_token;
            input.draft_tokens = std::span<const std::int32_t>{st.prepared_drafts.data(), static_cast<std::size_t>(d)};
            input.target_logits =
                std::span<const float>{lane_logits.data(), static_cast<std::size_t>(row.rows) * vocab_size};
            input.vocab_size = vocab_size;
            input.sampling = st.config.sampling;
            input.abs_emitted_pos = row.bounds.kv_len + 1;
            input.row_masks = mask_spans;
            input.stop_tokens = st.effective_stop;
            input.remaining_max_tokens = remaining;
            VerifyOutcome outcome = verify_sample_and_match(input);
            if (outcome.emitted_tokens.empty() || outcome.accepted_inputs < 1 || outcome.accepted_inputs > row.rows) {
                throw std::logic_error(std::string(kPrefix) + "verify outcome outside Verify Window");
            }
            if (st.matcher) {
                commit_verified_tokens(*st.matcher, outcome.emitted_tokens, st.config.vocabulary->end_ids());
            }
            st.emitted_count += static_cast<std::int32_t>(outcome.emitted_tokens.size());
            st.pending_token = outcome.emitted_tokens.back();
            st.stop_hit = outcome.stop_hit;

            accepted_rows.push_back(outcome.accepted_inputs);
            DsparkSessionStepOutput out;
            out.session = row.session;
            out.draft_len = d;
            out.accepted_tokens = static_cast<std::int32_t>(outcome.emitted_tokens.size());
            out.accepted_drafts = std::max<std::int32_t>(0, out.accepted_tokens - 1);
            out.emitted_tokens = std::move(outcome.emitted_tokens);
            out.stop_hit = outcome.stop_hit;
            out.block_skipped = plan.block_skip_all || lane_decisions[i].block_skip;
            out.telemetry.session = row.session;
            outputs.push_back(std::move(out));
        }

        if (!plan.block_skip_all) {
            std::vector<model::DsparkContextUpdate> updates;
            updates.reserve(lane_count);
            std::int32_t tap_offset = 0;
            for (const ScheduledDecodeRow& row : step.decode_rows) {
                updates.push_back(
                    model::DsparkContextUpdate{
                        .session_id = row.session,
                        .start_pos = row.bounds.kv_len,
                        .tap_row_offset = tap_offset,
                        .row_count = row.rows,
                    });
                tap_offset += row.rows;
            }
            rings.update_context_batch(weights, updates, decode_taps, ring_scratch);
            for (std::size_t i = 0; i < lane_count; ++i) {
                const ScheduledDecodeRow& row = step.decode_rows[i];
                rings.rollback_to_accepted(row.session, row.bounds.kv_len + accepted_rows[i]);
            }
        } else {
            for (const DsparkGateDecision& decision : plan.decisions) {
                rings.invalidate_on_skip(decision.session);
            }
        }
        if (engram != nullptr) {
            std::size_t token_offset = 0;
            for (std::size_t i = 0; i < lane_count; ++i) {
                const ScheduledDecodeRow& row = step.decode_rows[i];
                if (accepted_rows[i] < row.rows) {
                    const auto accepted_tokens = std::span<const std::int32_t>{
                        step_tokens.data() + token_offset, static_cast<std::size_t>(accepted_rows[i])};
                    const engram::SessionHasherState rolled_back =
                        advance_session_hasher_state(saved_engram_states[i], accepted_tokens);
                    engram->restore_session_state(row.session, rolled_back);
                }
                token_offset += static_cast<std::size_t>(row.rows);
            }
        }
        runner.commit_step(step, accepted_rows);

        accepted_by_decision.assign(plan.decisions.size(), 0);
        for (std::size_t i = 0; i < lane_count; ++i) {
            const std::optional<std::size_t> found = find_decision(plan, step.decode_rows[i].session);
            if (found) {
                accepted_by_decision[*found] = accepted_rows[i];
            }
        }
        gate.observe_step(observed, std::span<const std::int32_t>{accepted_by_decision}, step.active_decoders);
        const std::span<const DsparkStepTelemetry> lane_telemetry = gate.last_step_telemetry();
        for (DsparkSessionStepOutput& out : outputs) {
            for (const DsparkStepTelemetry& t : lane_telemetry) {
                if (t.session == out.session) {
                    out.telemetry = t;
                    out.accepted_drafts = t.accepted_drafts;
                    break;
                }
            }
        }
        DsparkRunnerStepResult result;
        result.step = step;
        result.sessions = std::move(outputs);
        result.batch_telemetry = gate.batch_telemetry();
        return result;
    }

    DsparkAdaptiveGate gate;
    MultiSessionScheduler& scheduler;
    MultiSessionRunner& runner;
    model::ColdExpertHook& cold_hook;
    const model::DsparkWeights& weights;
    model::DsparkRingPool& rings;
    model::DsparkRingScratch& ring_scratch;
    model::DsparkDrafter& drafter;
    model::BackboneStepBuffers& backbone_bufs;
    Device& rank0_device;
    DevicePromptCache* prompt_cache;
    engram::EngramStreamer* engram;
    std::int32_t max_sessions = 0;
    std::size_t vocab_size = 0;
    std::size_t dim = 0;
    std::int32_t max_bucket = 0;
    Tensor decode_taps{};
    Tensor prompt_taps{};
    Tensor prefill_taps{};
    std::vector<Tensor> prompt_tap_slots{};
    std::vector<std::optional<Session>> sessions;
    std::vector<model::DsparkDraftRequest> draft_requests{};
    std::vector<model::DsparkDraftResult> draft_results{};
    std::vector<DsparkDraftSignal> signals{};
    std::vector<std::int32_t> accepted_by_decision{};
    std::vector<engram::SessionHasherState> saved_engram_states{};
    std::vector<std::int32_t> step_tokens{};
    std::vector<std::uint16_t> logits_bits{};
    std::vector<float> lane_logits{};
    std::vector<std::span<const std::uint64_t>> mask_spans{};
    std::uint64_t drafter_calls = 0;
};

DsparkEngineRunner::DsparkEngineRunner(
    DsparkGatingConfig cfg,
    MultiSessionScheduler& scheduler,
    MultiSessionRunner& runner,
    model::ColdExpertHook& cold_hook,
    const model::DsparkWeights& weights,
    model::DsparkRingPool& rings,
    model::DsparkRingScratch& ring_scratch,
    model::DsparkDrafter& drafter,
    model::BackboneStepBuffers& backbone_bufs,
    Device& rank0_device,
    DevicePromptCache* prompt_cache,
    engram::EngramStreamer* engram) :
    impl_(
        std::make_unique<Impl>(
            std::move(cfg),
            scheduler,
            runner,
            cold_hook,
            weights,
            rings,
            ring_scratch,
            drafter,
            backbone_bufs,
            rank0_device,
            prompt_cache,
            engram)) {}

DsparkEngineRunner::~DsparkEngineRunner() = default;
DsparkEngineRunner::DsparkEngineRunner(DsparkEngineRunner&&) noexcept = default;
DsparkEngineRunner& DsparkEngineRunner::operator=(DsparkEngineRunner&&) noexcept = default;

void DsparkEngineRunner::attach_session(std::int32_t session, DsparkSessionConfig cfg) {
    Impl& m = *impl_;
    if (session < 0 || session >= m.max_sessions) {
        throw std::invalid_argument(
            std::string(kPrefix) + "attach_session: session " + std::to_string(session) + " outside [0, " +
            std::to_string(m.max_sessions) + ")");
    }
    const auto& existing = m.sessions[static_cast<std::size_t>(session)];
    if (existing.has_value() && existing->attached) {
        throw std::invalid_argument(
            std::string(kPrefix) + "attach_session: session " + std::to_string(session) + " already attached");
    }
    if (cfg.prompt_tokens.empty()) {
        throw std::invalid_argument(std::string(kPrefix) + "attach_session: prompt_tokens must be non-empty");
    }
    if (cfg.max_new_tokens <= 0) {
        throw std::invalid_argument(std::string(kPrefix) + "attach_session: max_new_tokens must be > 0");
    }
    if (cfg.vocabulary.has_value() != cfg.grammar.has_value()) {
        throw std::invalid_argument(
            std::string(kPrefix) + "attach_session: vocabulary and grammar must be provided together");
    }
    Impl::Session st;
    st.attached = true;
    st.effective_stop = cfg.stop_tokens;
    if (cfg.vocabulary.has_value() && cfg.grammar.has_value()) {
        append_unique(st.effective_stop, cfg.vocabulary->end_ids());
        st.matcher = std::make_unique<grammar::Matcher>(*cfg.grammar);
    }
    st.config = std::move(cfg);
    m.sessions[static_cast<std::size_t>(session)] = std::move(st);
    if (m.prompt_cache != nullptr) {
        m.prompt_cache->bind_dspark_taps(session, &m.prompt_tap_slots[static_cast<std::size_t>(session)]);
    }
}

void DsparkEngineRunner::release_session(std::int32_t session) {
    Impl& m = *impl_;
    m.require_session(session, "release_session");
    m.rings.reset_session(session);
    if (m.prompt_cache != nullptr) {
        m.prompt_cache->reset_session(session);
        m.prompt_cache->bind_dspark_taps(session, nullptr);
    }
    bool scheduler_active = false;
    try {
        (void)m.scheduler.session_bounds(session);
        scheduler_active = true;
    } catch (const std::invalid_argument&) {
        scheduler_active = false;
    }
    if (scheduler_active) {
        m.scheduler.release(session);
    }
    m.runner.reset_session(session);
    m.gate.reset_session(session);
    m.sessions[static_cast<std::size_t>(session)].reset();
}

void DsparkEngineRunner::on_prompt_prefill_complete(
    std::int32_t session, std::span<const std::int32_t> prompt_tokens, const Tensor& l37_39_taps_dev) {
    Impl& m = *impl_;
    Impl::Session& st = m.require_session(session, "on_prompt_prefill_complete");
    if (prompt_tokens.size() != st.config.prompt_tokens.size()) {
        throw std::invalid_argument(
            std::string(kPrefix) + "on_prompt_prefill_complete: prompt_tokens size does not match attached prompt");
    }
    m.rings.prime_prompt_tail_128(
        m.weights, session, static_cast<std::int64_t>(prompt_tokens.size()), l37_39_taps_dev, m.ring_scratch);
    if (m.prompt_cache != nullptr) {
        const std::size_t rows = l37_39_taps_dev.shape()[0];
        Tensor dst =
            m.prompt_tap_slots[static_cast<std::size_t>(session)].view(0u, Shape{rows, 3u * m.dim}, DataType::BF16);
        copy_peer(l37_39_taps_dev, dst, m.rank0_device.compute_stream());
    }
    m.rank0_device.compute_stream().synchronize();
}

void DsparkEngineRunner::on_prompt_cache_restored(
    std::int32_t session, std::int64_t restored_pos, const Tensor& dspark_taps_dev) {
    Impl& m = *impl_;
    Impl::Session& st = m.require_session(session, "on_prompt_cache_restored");
    m.rings.restore_from_prompt_cache_taps(m.weights, session, restored_pos, dspark_taps_dev, m.ring_scratch);
    const auto prompt_len = static_cast<std::int64_t>(st.config.prompt_tokens.size());
    if (restored_pos > 0 && restored_pos < prompt_len && !m.prefill_taps.buffer()) {
        m.prefill_taps = create_device_tensor(Shape{kPromptCacheTapRows, 3u * m.dim}, DataType::BF16, m.rank0_device);
    }
}

DsparkRunnerStepResult DsparkEngineRunner::run_next_step() {
    Impl& m = *impl_;
    for (std::optional<Impl::Session>& slot : m.sessions) {
        if (slot) {
            slot->prepared_drafts.clear();
            slot->prepared_trim = DsparkGrammarTrimResult{};
        }
    }

    const bool next_is_chunk = m.scheduler.next_step_is_chunk();
    const std::int32_t active_decoders_now = m.scheduler.active_decoder_count();
    DsparkBatchPlan prepared_plan;
    bool have_plan = false;
    if (active_decoders_now > 0) {
        std::vector<std::int32_t> ready_sessions;
        ready_sessions.reserve(static_cast<std::size_t>(m.max_sessions));
        for (std::int32_t s = 0; s < m.max_sessions; ++s) {
            const std::optional<Impl::Session>& slot = m.sessions[static_cast<std::size_t>(s)];
            if (!slot || !slot->attached || !m.scheduler.is_ready_decoder(s)) {
                continue;
            }
            const SessionKvBounds bounds = m.scheduler.session_bounds(s);
            const auto prompt_len = static_cast<std::int64_t>(slot->config.prompt_tokens.size());
            if (bounds.kv_len < prompt_len) {
                continue;
            }
            if (slot->stop_hit || slot->emitted_count >= slot->config.max_new_tokens) {
                throw std::logic_error(
                    std::string(kPrefix) + "finished session " + std::to_string(s) +
                    " must be released before the next run_next_step");
            }
            ready_sessions.push_back(s);
        }

        if (!next_is_chunk) {
            const bool gate_blocked =
                m.gate.config().mode == DsparkMode::Off || active_decoders_now > m.gate.config().draft_max_lanes;
            m.draft_requests.clear();
            if (!gate_blocked) {
                for (const std::int32_t s : ready_sessions) {
                    const auto& slot = m.sessions[static_cast<std::size_t>(s)];
                    if (!slot.has_value()) {
                        continue;
                    }
                    const Impl::Session& st = *slot;
                    if (st.pending_token < 0 || m.rings.cursor(s).valid_len <= 0) {
                        continue;
                    }
                    const SessionKvBounds bounds = m.scheduler.session_bounds(s);
                    m.draft_requests.push_back(
                        model::DsparkDraftRequest{
                            .session_id = s,
                            .anchor_token = st.pending_token,
                            .anchor_pos = bounds.kv_len,
                        });
                }
            }
            if (!m.draft_requests.empty()) {
                m.draft_results.resize(m.draft_requests.size());
                m.drafter.draft_batch(
                    m.rings,
                    m.backbone_bufs,
                    std::span<const model::DsparkDraftRequest>{m.draft_requests},
                    std::span<model::DsparkDraftResult>{m.draft_results});
                ++m.drafter_calls;
            }

            m.signals.clear();
            for (const std::int32_t s : ready_sessions) {
                auto& slot = m.sessions[static_cast<std::size_t>(s)];
                if (!slot.has_value()) {
                    continue;
                }
                Impl::Session& st = *slot;
                DsparkDraftSignal sig;
                sig.session = s;
                sig.ring_primed = m.rings.cursor(s).valid_len > 0;
                sig.greedy = is_greedy_sampling(st.config.sampling);
                std::optional<std::size_t> request_idx;
                for (std::size_t r = 0; r < m.draft_requests.size(); ++r) {
                    if (m.draft_requests[r].session_id == s) {
                        request_idx = r;
                        break;
                    }
                }
                if (request_idx) {
                    const model::DsparkDraftResult& result = m.draft_results[*request_idx];
                    if (st.matcher && st.config.vocabulary.has_value()) {
                        st.prepared_trim = trim_drafts_nonblocking(
                            *st.matcher,
                            *st.config.vocabulary,
                            std::span<const std::int32_t>{result.tokens.data(), result.tokens.size()},
                            st.config.stop_tokens);
                        const std::size_t kept = st.prepared_trim.kept_drafts;
                        st.prepared_drafts.assign(
                            result.tokens.begin(), result.tokens.begin() + static_cast<std::ptrdiff_t>(kept));
                        sig.max_available_drafts = static_cast<std::int32_t>(kept);
                        sig.grammar_trimmed =
                            kept == 0 && (st.prepared_trim.trimmed_by_reject || st.prepared_trim.trimmed_by_stop);
                    } else {
                        st.prepared_drafts.assign(result.tokens.begin(), result.tokens.end());
                        st.prepared_trim = DsparkGrammarTrimResult{};
                        sig.max_available_drafts = kDsparkMaxDraftLen;
                        sig.grammar_trimmed = false;
                    }
                    sig.conf_logits = result.conf_logits;
                    sig.top2_margins = result.top2_margins;
                } else {
                    st.prepared_drafts.clear();
                    if (st.matcher && st.config.vocabulary.has_value()) {
                        st.prepared_trim = trim_drafts_nonblocking(
                            *st.matcher, *st.config.vocabulary, std::span<const std::int32_t>{}, st.config.stop_tokens);
                    } else {
                        st.prepared_trim = DsparkGrammarTrimResult{};
                    }
                    sig.max_available_drafts = 0;
                    sig.grammar_trimmed = false;
                }
                m.signals.push_back(sig);
            }
            prepared_plan = m.gate.plan_batch(std::span<const DsparkDraftSignal>{m.signals}, active_decoders_now);
            have_plan = true;
        }
    }

    const ScheduledStep step = m.scheduler.next_step();
    DsparkRunnerStepResult result;
    result.step = step;
    result.batch_telemetry.session = -1;
    result.batch_telemetry.active_decoders = step.active_decoders;
    result.batch_telemetry.lambda_star = m.gate.lambda_star();
    if (step.live_rows == 0) {
        return result;
    }
    if (step.is_chunk) {
        DsparkSessionStepOutput out = m.run_chunk_step(step);
        result.batch_telemetry.gate_reason = GateReason::Enabled;
        result.sessions.push_back(std::move(out));
        return result;
    }
    if (!have_plan) {
        throw std::logic_error(std::string(kPrefix) + "decode step scheduled without a gate plan");
    }
    return m.run_decode_step(step, prepared_plan);
}

const DsparkAdaptiveGate& DsparkEngineRunner::gate() const noexcept { return impl_->gate; }

std::uint64_t DsparkEngineRunner::drafter_invocations() const noexcept { return impl_->drafter_calls; }

}  // namespace amiom::engine
