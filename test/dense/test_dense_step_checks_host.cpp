// SPDX-License-Identifier: Apache-2.0

// Pure-host unit tests for dense step validation / sweep chunking (src/dense/step_checks.hpp) and
// perf::Breakdown / LatencyHistogram / Totals / SegmentTimes (include/amiom/perf/breakdown.hpp).

#include <doctest/doctest.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "amiom/dense/step.hpp"
#include "amiom/perf/breakdown.hpp"
#include "dense/step_checks.hpp"

using amiom::dense::advance_positions;
using amiom::dense::check_step;
using amiom::dense::Config;
using amiom::dense::kMaxSessions;
using amiom::dense::Logits;
using amiom::dense::Mode;
using amiom::dense::restarted_sessions;
using amiom::dense::Step;
using amiom::dense::step_shape;
using amiom::dense::sweep_chunks;
using amiom::dense::sweep_rows;
using amiom::dense::SweepChunk;

namespace perf = amiom::perf;

namespace {

constexpr int kVocab = 1000;

Config base_config() {
    return Config{
        .context_length = 4096,
        .chunk_tokens = 64,
        .sessions = 4,
        .sweep_tokens = 192,
        .layer_skip = false,
    };
}

std::int64_t g_fake_ns = 0;

perf::Breakdown::Clock::time_point fake_now() {
    return perf::Breakdown::Clock::time_point{std::chrono::nanoseconds{g_fake_ns}};
}

}  // namespace

TEST_SUITE("step_checks") {
    TEST_CASE("step_shape and sweep_rows") {
        CHECK(step_shape(1, 2048) == 32);
        CHECK(step_shape(16, 2048) == 32);
        CHECK(step_shape(32, 2048) == 32);
        CHECK(step_shape(33, 2048) == 2048);
        CHECK(step_shape(4096, 2048) == 2048);

        CHECK(sweep_rows(Config{.chunk_tokens = 512, .sweep_tokens = 0}) == 512);
        CHECK(sweep_rows(Config{.chunk_tokens = 512, .sweep_tokens = 2048}) == 2048);
    }

    TEST_CASE("restarted_sessions: uniform and per-row") {
        const std::vector<std::int32_t> toks{1, 2, 3, 4};

        CHECK(
            restarted_sessions(Step{.mode = Mode::Prefill, .tokens = toks, .start_pos = 0, .logits = Logits::None}) ==
            std::vector<int>{0});
        CHECK(restarted_sessions(Step{.mode = Mode::Prefill, .tokens = toks, .start_pos = 5, .logits = Logits::None})
                  .empty());

        const std::vector<std::int32_t> sessions{3, 3, 1, 2};
        const std::vector<std::int64_t> positions{0, 1, 7, 0};
        const std::vector<Mode> modes{Mode::Prefill, Mode::Prefill, Mode::Decode, Mode::Decode};
        const Step multi{
            .mode = Mode::Prefill,
            .tokens = toks,
            .start_pos = 0,
            .logits = Logits::None,
            .sessions = sessions,
            .positions = positions,
            .modes = modes,
        };
        CHECK(restarted_sessions(multi) == std::vector<int>{3, 2});
    }

    TEST_CASE("advance_positions: uniform and per-row") {
        std::vector<std::int64_t> pos{10, 20, 30, 40};
        const std::vector<std::int32_t> toks{1, 2, 3};
        advance_positions(Step{.mode = Mode::Prefill, .tokens = toks, .start_pos = 10, .logits = Logits::None}, pos);
        CHECK(pos == std::vector<std::int64_t>{13, 20, 30, 40});

        const std::vector<std::int32_t> sessions{2, 2, 0};
        const std::vector<std::int64_t> row_pos{0, 1, 13};
        const std::vector<Mode> modes{Mode::Prefill, Mode::Prefill, Mode::Decode};
        advance_positions(
            Step{
                .mode = Mode::Prefill,
                .tokens = toks,
                .start_pos = 0,
                .logits = Logits::None,
                .sessions = sessions,
                .positions = row_pos,
                .modes = modes,
            },
            pos);
        CHECK(pos == std::vector<std::int64_t>{14, 20, 2, 40});
    }

    TEST_CASE("sweep_chunks: cuts uniform and per-row steps and rejects R < 1") {
        std::vector<std::int32_t> toks(70);
        for (std::size_t i = 0; i < toks.size(); ++i) {
            toks[i] = static_cast<std::int32_t>(i + 1);
        }
        const Step uniform{.mode = Mode::Prefill, .tokens = toks, .start_pos = 100, .logits = Logits::Last};
        CHECK_THROWS_AS(sweep_chunks(uniform, 0), std::invalid_argument);
        CHECK_THROWS_AS(sweep_chunks(uniform, -4), std::invalid_argument);

        const std::vector<SweepChunk> chunks = sweep_chunks(uniform, 32);
        REQUIRE(chunks.size() == 3);
        CHECK(chunks[0].first_row == 0);
        CHECK(chunks[0].rows == 32);
        CHECK(chunks[0].step.start_pos == 100);
        CHECK(chunks[0].step.logits == Logits::None);
        CHECK(chunks[0].step.tokens.front() == 1);
        CHECK(chunks[0].step.tokens.back() == 32);

        CHECK(chunks[1].first_row == 32);
        CHECK(chunks[1].rows == 32);
        CHECK(chunks[1].step.start_pos == 132);
        CHECK(chunks[1].step.logits == Logits::None);
        CHECK(chunks[1].step.tokens.front() == 33);

        CHECK(chunks[2].first_row == 64);
        CHECK(chunks[2].rows == 6);
        CHECK(chunks[2].step.start_pos == 164);
        CHECK(chunks[2].step.logits == Logits::Last);
        CHECK(chunks[2].step.tokens.size() == 6);
        CHECK(chunks[2].step.tokens.back() == 70);

        // Per-row spans slice alongside tokens.
        const std::vector<std::int32_t> sessions(70, 2);
        std::vector<std::int64_t> row_pos(70);
        for (std::size_t i = 0; i < 70; ++i) {
            row_pos[i] = 50 + static_cast<std::int64_t>(i);
        }
        const std::vector<Mode> modes(70, Mode::Prefill);
        std::vector<std::uint8_t> lrows(70, 0);
        lrows[69] = 1;
        const Step per_row{
            .mode = Mode::Prefill,
            .tokens = toks,
            .start_pos = 50,
            .logits = Logits::All,
            .sessions = sessions,
            .positions = row_pos,
            .modes = modes,
            .logit_rows = lrows,
        };
        const std::vector<SweepChunk> pchunks = sweep_chunks(per_row, 35);
        REQUIRE(pchunks.size() == 2);
        CHECK(pchunks[0].step.start_pos == 50);
        CHECK(pchunks[0].step.logits == Logits::None);
        CHECK(pchunks[0].step.sessions.size() == 35);
        CHECK(pchunks[0].step.positions.back() == 84);
        CHECK(pchunks[1].step.start_pos == 85);
        CHECK(pchunks[1].step.logits == Logits::All);
        CHECK(pchunks[1].step.logit_rows.size() == 35);
        CHECK(pchunks[1].step.logit_rows.back() == 1);
    }

    TEST_CASE("check_step: uniform steps, bounds, and config checks") {
        Config cfg = base_config();
        cfg.sessions = 1;

        const std::vector<std::int32_t> one{7};
        CHECK(
            check_step(
                Step{.mode = Mode::Decode, .tokens = one, .start_pos = 5, .logits = Logits::Last}, 5, cfg, kVocab) ==
            32);
        CHECK(
            check_step(
                Step{.mode = Mode::Decode, .tokens = one, .start_pos = 0, .logits = Logits::None}, 5, cfg, kVocab) ==
            32);

        const std::vector<std::int32_t> sixteen(16, 4);
        CHECK(
            check_step(
                Step{.mode = Mode::Score, .tokens = sixteen, .start_pos = 5, .logits = Logits::All}, 5, cfg, kVocab) ==
            32);

        const std::vector<std::int32_t> sweep(192, 9);
        CHECK(
            check_step(
                Step{.mode = Mode::Prefill, .tokens = sweep, .start_pos = 0, .logits = Logits::Last}, 0, cfg, kVocab) ==
            64);

        // Invalid uniform cases.
        CHECK_THROWS_AS(
            check_step(
                Step{.mode = Mode::Decode, .tokens = {}, .start_pos = 0, .logits = Logits::None}, 0, cfg, kVocab),
            std::invalid_argument);
        const std::vector<std::int32_t> two{1, 2};
        CHECK_THROWS_AS(
            check_step(
                Step{.mode = Mode::Decode, .tokens = two, .start_pos = 0, .logits = Logits::None}, 0, cfg, kVocab),
            std::invalid_argument);
        const std::vector<std::int32_t> seventeen(17, 1);
        CHECK_THROWS_AS(
            check_step(
                Step{.mode = Mode::Score, .tokens = seventeen, .start_pos = 0, .logits = Logits::None}, 0, cfg, kVocab),
            std::invalid_argument);
        const std::vector<std::int32_t> too_many(193, 1);
        CHECK_THROWS_AS(
            check_step(
                Step{.mode = Mode::Prefill, .tokens = too_many, .start_pos = 0, .logits = Logits::None},
                0,
                cfg,
                kVocab),
            std::invalid_argument);
        CHECK_THROWS_AS(
            check_step(
                Step{.mode = Mode::Decode, .tokens = one, .start_pos = 4, .logits = Logits::None}, 5, cfg, kVocab),
            std::invalid_argument);
        CHECK_THROWS_AS(
            check_step(
                Step{.mode = Mode::Decode, .tokens = one, .start_pos = 4096, .logits = Logits::None},
                4096,
                cfg,
                kVocab),
            std::invalid_argument);
        const std::vector<std::int32_t> bad_lo{-1};
        const std::vector<std::int32_t> bad_hi{kVocab};
        CHECK_THROWS_AS(
            check_step(
                Step{.mode = Mode::Decode, .tokens = bad_lo, .start_pos = 0, .logits = Logits::None}, 0, cfg, kVocab),
            std::invalid_argument);
        CHECK_THROWS_AS(
            check_step(
                Step{.mode = Mode::Decode, .tokens = bad_hi, .start_pos = 0, .logits = Logits::None}, 0, cfg, kVocab),
            std::invalid_argument);
        const std::vector<std::int32_t> chunk(33, 1);
        CHECK_THROWS_AS(
            check_step(
                Step{.mode = Mode::Prefill, .tokens = chunk, .start_pos = 0, .logits = Logits::All}, 0, cfg, kVocab),
            std::invalid_argument);

        // Session count / positions span mismatch.
        Config bad_cfg = cfg;
        bad_cfg.sessions = 0;
        CHECK_THROWS_AS(
            check_step(
                Step{.mode = Mode::Decode, .tokens = one, .start_pos = 0, .logits = Logits::None}, {}, bad_cfg, kVocab),
            std::invalid_argument);
        bad_cfg.sessions = kMaxSessions + 1;
        const std::vector<std::int64_t> many_pos(static_cast<std::size_t>(kMaxSessions + 1), 0);
        CHECK_THROWS_AS(
            check_step(
                Step{.mode = Mode::Decode, .tokens = one, .start_pos = 0, .logits = Logits::None},
                many_pos,
                bad_cfg,
                kVocab),
            std::invalid_argument);
        const std::vector<std::int64_t> two_pos{0, 0};
        CHECK_THROWS_AS(
            check_step(
                Step{.mode = Mode::Decode, .tokens = one, .start_pos = 0, .logits = Logits::None},
                two_pos,
                cfg,
                kVocab),
            std::invalid_argument);
    }

    TEST_CASE("check_step: per-row rules 1-7") {
        const Config cfg = base_config();
        const std::vector<std::int64_t> pos{10, 20, 0, 5};

        // Valid mixed 32-row step: session 0 Decode, session 1 Score (2), session 2 Prefill (2, restart at 0).
        const std::vector<std::int32_t> toks{1, 2, 3, 4, 5};
        const std::vector<std::int32_t> sessions{0, 1, 1, 2, 2};
        const std::vector<std::int64_t> row_pos{10, 20, 21, 0, 1};
        const std::vector<Mode> modes{Mode::Decode, Mode::Score, Mode::Score, Mode::Prefill, Mode::Prefill};
        const std::vector<std::uint8_t> lrows{1, 1, 1, 0, 1};
        const Step valid{
            .mode = Mode::Decode,
            .tokens = toks,
            .start_pos = 10,
            .logits = Logits::All,
            .sessions = sessions,
            .positions = row_pos,
            .modes = modes,
            .logit_rows = lrows,
        };
        CHECK(check_step(valid, pos, cfg, kVocab) == 32);

        SUBCASE("rule 1: mismatched per-row lengths and bad logit_rows") {
            Step s = valid;
            s.sessions = std::span<const std::int32_t>(sessions).subspan(0, 4);
            CHECK_THROWS_AS(check_step(s, pos, cfg, kVocab), std::invalid_argument);

            s = valid;
            s.logit_rows = std::span<const std::uint8_t>(lrows).subspan(0, 3);
            CHECK_THROWS_AS(check_step(s, pos, cfg, kVocab), std::invalid_argument);

            const std::vector<std::uint8_t> bad_lr{0, 2, 0, 0, 0};
            s = valid;
            s.logit_rows = bad_lr;
            CHECK_THROWS_AS(check_step(s, pos, cfg, kVocab), std::invalid_argument);
        }

        SUBCASE("rule 2: session out of range") {
            std::vector<std::int32_t> bad_s = sessions;
            bad_s[0] = -1;
            Step s = valid;
            s.sessions = bad_s;
            CHECK_THROWS_AS(check_step(s, pos, cfg, kVocab), std::invalid_argument);

            bad_s[0] = 4;
            CHECK_THROWS_AS(check_step(s, pos, cfg, kVocab), std::invalid_argument);
        }

        SUBCASE("rule 3: bad start, non-contiguous session, non-consecutive position") {
            std::vector<std::int64_t> bad_p = row_pos;
            bad_p[0] = 9;
            Step s = valid;
            s.positions = bad_p;
            s.start_pos = 9;
            CHECK_THROWS_AS(check_step(s, pos, cfg, kVocab), std::invalid_argument);

            const std::vector<std::int32_t> non_contig{0, 1, 0, 2, 2};
            const std::vector<std::int64_t> nc_pos{10, 20, 11, 0, 1};
            s = valid;
            s.sessions = non_contig;
            s.positions = nc_pos;
            CHECK_THROWS_AS(check_step(s, pos, cfg, kVocab), std::invalid_argument);

            bad_p = row_pos;
            bad_p[2] = 22;  // skipped 21
            s = valid;
            s.positions = bad_p;
            CHECK_THROWS_AS(check_step(s, pos, cfg, kVocab), std::invalid_argument);
        }

        SUBCASE("rule 4: mixed mode in a session, decode > 1, score > 16, multi-session prefill > 32") {
            std::vector<Mode> bad_m = modes;
            bad_m[2] = Mode::Prefill;
            Step s = valid;
            s.modes = bad_m;
            CHECK_THROWS_AS(check_step(s, pos, cfg, kVocab), std::invalid_argument);

            const std::vector<std::int32_t> dtoks{1, 2};
            const std::vector<std::int32_t> dsess{0, 0};
            const std::vector<std::int64_t> dpos{10, 11};
            const std::vector<Mode> dmodes{Mode::Decode, Mode::Decode};
            CHECK_THROWS_AS(
                check_step(
                    Step{
                        .mode = Mode::Decode,
                        .tokens = dtoks,
                        .start_pos = 10,
                        .logits = Logits::None,
                        .sessions = dsess,
                        .positions = dpos,
                        .modes = dmodes,
                    },
                    pos,
                    cfg,
                    kVocab),
                std::invalid_argument);

            const std::vector<std::int32_t> stoks(17, 1);
            const std::vector<std::int32_t> ssess(17, 0);
            std::vector<std::int64_t> spos(17);
            for (int i = 0; i < 17; ++i) {
                spos[static_cast<std::size_t>(i)] = 10 + i;
            }
            const std::vector<Mode> smodes(17, Mode::Score);
            CHECK_THROWS_AS(
                check_step(
                    Step{
                        .mode = Mode::Score,
                        .tokens = stoks,
                        .start_pos = 10,
                        .logits = Logits::None,
                        .sessions = ssess,
                        .positions = spos,
                        .modes = smodes,
                    },
                    pos,
                    cfg,
                    kVocab),
                std::invalid_argument);
        }

        SUBCASE("rule 5: > 32 rows requires a single session") {
            const std::vector<std::int32_t> big_t(33, 1);
            std::vector<std::int32_t> big_s(33, 0);
            big_s[32] = 1;
            std::vector<std::int64_t> big_p(33);
            for (int i = 0; i < 32; ++i) {
                big_p[static_cast<std::size_t>(i)] = 10 + i;
            }
            big_p[32] = 20;
            std::vector<Mode> big_m(33, Mode::Prefill);
            big_m[32] = Mode::Decode;
            CHECK_THROWS_AS(
                check_step(
                    Step{
                        .mode = Mode::Prefill,
                        .tokens = big_t,
                        .start_pos = 10,
                        .logits = Logits::None,
                        .sessions = big_s,
                        .positions = big_p,
                        .modes = big_m,
                    },
                    pos,
                    cfg,
                    kVocab),
                std::invalid_argument);
        }

        SUBCASE("rule 6: position past context_length") {
            std::vector<std::int64_t> at_end = pos;
            at_end[0] = 4096;
            std::vector<std::int64_t> bad_p = row_pos;
            bad_p[0] = 4096;
            Step s = valid;
            s.positions = bad_p;
            s.start_pos = 4096;
            CHECK_THROWS_AS(check_step(s, at_end, cfg, kVocab), std::invalid_argument);
        }

        SUBCASE("rule 7: logit_rows, Logits::Last, start_pos and mode consistency") {
            Step s = valid;
            s.logits = Logits::None;
            CHECK_THROWS_AS(check_step(s, pos, cfg, kVocab), std::invalid_argument);

            s = valid;
            s.logit_rows = {};
            s.logits = Logits::Last;
            CHECK_THROWS_AS(check_step(s, pos, cfg, kVocab), std::invalid_argument);

            s = valid;
            s.start_pos = 0;
            CHECK_THROWS_AS(check_step(s, pos, cfg, kVocab), std::invalid_argument);

            s = valid;
            s.mode = Mode::Prefill;
            CHECK_THROWS_AS(check_step(s, pos, cfg, kVocab), std::invalid_argument);
        }
    }

    TEST_CASE("check_step: full_from and Config::layer_skip") {
        Config cfg = base_config();
        cfg.sessions = 1;
        cfg.layer_skip = true;
        const std::vector<std::int32_t> chunk(64, 1);

        CHECK(
            check_step(
                Step{.mode = Mode::Prefill, .tokens = chunk, .start_pos = 0, .logits = Logits::None, .full_from = 64},
                0,
                cfg,
                kVocab) == 64);

        // Partial full_from rejected.
        CHECK_THROWS_AS(
            check_step(
                Step{.mode = Mode::Prefill, .tokens = chunk, .start_pos = 0, .logits = Logits::None, .full_from = 32},
                0,
                cfg,
                kVocab),
            std::invalid_argument);

        // layer_skip disabled.
        Config no_skip = cfg;
        no_skip.layer_skip = false;
        CHECK_THROWS_AS(
            check_step(
                Step{.mode = Mode::Prefill, .tokens = chunk, .start_pos = 0, .logits = Logits::None, .full_from = 64},
                0,
                no_skip,
                kVocab),
            std::invalid_argument);

        // Non-None logits rejected.
        CHECK_THROWS_AS(
            check_step(
                Step{.mode = Mode::Prefill, .tokens = chunk, .start_pos = 0, .logits = Logits::Last, .full_from = 64},
                0,
                cfg,
                kVocab),
            std::invalid_argument);

        // R == 32 (not a chunk step) rejected.
        const std::vector<std::int32_t> small(32, 1);
        CHECK_THROWS_AS(
            check_step(
                Step{.mode = Mode::Prefill, .tokens = small, .start_pos = 0, .logits = Logits::None, .full_from = 32},
                0,
                cfg,
                kVocab),
            std::invalid_argument);

        // Prefill Sweep (rows > chunk_tokens) rejected.
        const std::vector<std::int32_t> sweep(128, 1);
        CHECK_THROWS_AS(
            check_step(
                Step{.mode = Mode::Prefill, .tokens = sweep, .start_pos = 0, .logits = Logits::None, .full_from = 128},
                0,
                cfg,
                kVocab),
            std::invalid_argument);

        // Non-Prefill rows rejected (via per-row Score mode).
        const std::vector<std::int32_t> score_t(16, 1);
        CHECK_THROWS_AS(
            check_step(
                Step{.mode = Mode::Score, .tokens = score_t, .start_pos = 0, .logits = Logits::None, .full_from = 16},
                0,
                cfg,
                kVocab),
            std::invalid_argument);
    }
}

TEST_SUITE("perf_breakdown") {
    TEST_CASE("LatencyHistogram: empty, bounds, inner bin p50, + and -") {
        perf::LatencyHistogram empty;
        CHECK(empty.count() == 0);
        CHECK_FALSE(empty.p50().has_value());

        perf::LatencyHistogram lo;
        lo.add(0.0);
        lo.add(-1.0);
        lo.add(std::numeric_limits<double>::quiet_NaN());
        CHECK(lo.count() == 3);
        REQUIRE(lo.p50().has_value());
        CHECK(lo.p50().value_or(-1.0) == doctest::Approx(perf::LatencyHistogram::kMinMs));

        perf::LatencyHistogram hi;
        hi.add(perf::LatencyHistogram::kMaxMs);
        hi.add(1e9);
        CHECK(hi.count() == 2);
        REQUIRE(hi.p50().has_value());
        CHECK(hi.p50().value_or(-1.0) == doctest::Approx(perf::LatencyHistogram::kMaxMs));

        perf::LatencyHistogram a;
        for (int i = 0; i < 5; ++i) {
            a.add(4.0);
        }
        REQUIRE(a.p50().has_value());
        // Within 2^(1/64) (~1.1%) of 4.0 ms.
        CHECK(a.p50().value_or(-1.0) == doctest::Approx(4.0).epsilon(0.012));

        perf::LatencyHistogram b;
        for (int i = 0; i < 6; ++i) {
            b.add(16.0);
        }
        const perf::LatencyHistogram sum = a + b;
        CHECK(sum.count() == 11);
        REQUIRE(sum.p50().has_value());
        // Rank 6 of 11 falls in the 16.0 ms bin.
        CHECK(sum.p50().value_or(-1.0) == doctest::Approx(16.0).epsilon(0.012));

        const perf::LatencyHistogram diff = sum - b;
        CHECK(diff.count() == 5);
        REQUIRE(diff.p50().has_value());
        CHECK(diff.p50().value_or(-1.0) == doctest::Approx(4.0).epsilon(0.012));
    }

    TEST_CASE("Breakdown: exclusive Scope nesting, untimed mode, Totals + and -") {
        g_fake_ns = 1'000'000;  // 1 ms
        perf::Breakdown bd(perf::Breakdown::Options{.timed = true, .now = &fake_now});

        {
            const perf::Scope outer(&bd, perf::Part::cold);
            g_fake_ns += 5'000'000;  // +5 ms to cold
            {
                const perf::Scope inner(&bd, perf::Part::routing);
                g_fake_ns += 3'000'000;  // +3 ms to routing (cold paused)
            }
            g_fake_ns += 2'000'000;  // +2 ms to cold
        }
        g_fake_ns += 10'000'000;  // uncharged outside any scope
        bd.add(perf::Part::sampling, 1.5);

        CHECK(bd.totals()[perf::Part::cold] == doctest::Approx(7.0));
        CHECK(bd.totals()[perf::Part::routing] == doctest::Approx(3.0));
        CHECK(bd.totals()[perf::Part::sampling] == doctest::Approx(1.5));
        CHECK(bd.totals().sum_ms() == doctest::Approx(11.5));

        const perf::Totals before = bd.totals();
        bd.step();
        perf::count_writes(&bd, perf::Write::l2, 4);
        perf::count_readback(&bd);
        perf::count_replay(&bd);
        perf::count_stall(&bd, 2.5);
        perf::count_demand_read(&bd, 4096, 1.0, 3.0, true);
        perf::count_demand_offline(&bd, 8192);
        perf::count_stream(
            &bd,
            perf::Breakdown::StreamLayer{
                .reads = 2, .bytes = 16384, .offline_bytes = 16384, .joins = 1, .stall_ms = 0.5, .span_ms = 4.0});

        const perf::Totals delta = bd.totals() - before;
        CHECK(delta.steps == 1);
        CHECK(delta.writes == 4);
        CHECK(delta.class_writes[static_cast<std::size_t>(perf::Write::l2)] == 4);
        CHECK(delta.readbacks == 1);
        CHECK(delta.replays == 1);
        CHECK(delta.stall_ms == doctest::Approx(2.5));
        CHECK(delta.demand_reads == 1);
        CHECK(delta.demand_bytes == 4096);
        CHECK(delta.demand_queue_ms == doctest::Approx(1.0));
        CHECK(delta.demand_read_ms == doctest::Approx(3.0));
        CHECK(delta.demand_ms.count() == 1);
        CHECK(delta.demand_ms_uploading.count() == 1);
        CHECK(delta.demand_offline_bytes == 8192);
        CHECK(delta.stream_reads == 2);
        CHECK(delta.stream_bytes == 16384);
        CHECK(delta.stream_joins == 1);
        CHECK(delta.stream_stall_ms == doctest::Approx(0.5));
        CHECK(delta.stream_span_ms == doctest::Approx(4.0));

        const perf::Totals rebuilt = before + delta;
        CHECK(rebuilt.steps == bd.totals().steps);
        CHECK(rebuilt.writes == bd.totals().writes);
        CHECK(rebuilt.demand_bytes == bd.totals().demand_bytes);
        CHECK(rebuilt.sum_ms() == doctest::Approx(bd.totals().sum_ms()));

        // Untimed mode skips scope/add ms while preserving counts.
        perf::Breakdown untimed(perf::Breakdown::Options{.timed = false, .now = &fake_now});
        {
            const perf::Scope s(&untimed, perf::Part::dispatch);
            g_fake_ns += 5'000'000;
        }
        untimed.add(perf::Part::dispatch, 4.0);
        untimed.step();
        CHECK(untimed.totals().sum_ms() == 0.0);
        CHECK(untimed.totals().steps == 1);

        // Null-safe helpers are no-ops.
        {
            const perf::Scope s(nullptr, perf::Part::cold);
        }
        perf::count_writes(nullptr, perf::Write::p, 1);
        perf::count_readback(nullptr);
        perf::count_replay(nullptr);
        perf::count_stall(nullptr, 1.0);
        perf::count_demand_read(nullptr, 1, 1.0, 1.0);
        perf::count_demand_offline(nullptr, 1);
        perf::count_stream(nullptr, {});
        perf::landed(nullptr, 0);
        perf::mark(nullptr, 0, perf::Event::picks);
    }

    TEST_CASE("Breakdown: sync_segments, layer_events and SegmentTimes") {
        CHECK_THROWS_AS(
            perf::Breakdown(perf::Breakdown::Options{.sync_segments = true, .layers = 0}), std::invalid_argument);
        CHECK_THROWS_AS(
            perf::Breakdown(perf::Breakdown::Options{.layer_events = true, .layers = 0}), std::invalid_argument);

        g_fake_ns = 10'000'000;
        perf::Breakdown bd(
            perf::Breakdown::Options{
                .timed = true,
                .sync_segments = true,
                .layer_events = true,
                .layers = 2,
                .now = &fake_now,
            });
        CHECK_THROWS_AS(bd.segments(), std::logic_error);

        bd.step();
        bd.add_segment(perf::Part::device_a, 0, 1.25);
        bd.add_segment(perf::Part::device_a, 0, 0.75);  // sweep sum
        bd.add_segment(perf::Part::device_b, 1, 2.5);
        bd.add_segment(perf::Part::device_h, 0, 0.5);
        CHECK_THROWS_AS(bd.add_segment(perf::Part::cold, 0, 1.0), std::invalid_argument);

        perf::landed(&bd, 0);
        g_fake_ns += 1'500'000;
        perf::mark(&bd, 0, perf::Event::picks);
        g_fake_ns += 500'000;
        perf::mark(&bd, 0, perf::Event::split, fake_now());

        const std::vector<perf::SegmentTimes> segs = bd.take_segments();
        REQUIRE(segs.size() == 1);
        CHECK(segs[0].a_ms[0] == doctest::Approx(2.0));
        CHECK(std::isnan(segs[0].a_ms[1]));
        CHECK(std::isnan(segs[0].b_ms[0]));
        CHECK(segs[0].b_ms[1] == doctest::Approx(2.5));
        CHECK(segs[0].h_ms == doctest::Approx(0.5));
        CHECK(segs[0].events[0][static_cast<std::size_t>(perf::Event::picks)] == doctest::Approx(1.5f));
        CHECK(segs[0].events[0][static_cast<std::size_t>(perf::Event::split)] == doctest::Approx(2.0f));
        CHECK(std::isnan(segs[0].events[0][static_cast<std::size_t>(perf::Event::pool_done)]));
        CHECK(bd.take_segments().empty());
    }
}
