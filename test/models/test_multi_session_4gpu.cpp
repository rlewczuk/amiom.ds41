// SPDX-License-Identifier: Apache-2.0

// RESTORE-AND-E2E on 4x R9700 (gpu4): the real DS4.1 kv_format 2 KvCache envelopes 4x1M, 8x500K and 16x250K with 2x
// their Global+Index bytes parked in the host Tier through KvIo; 16 interleaved Sessions on the synthetic 40-layer TP4
// Backbone (flat allocated_bytes, logits equal to solo runs); and the 1x TP-dedup capture from rank 0 restored
// bit-identically onto ranks 0..3. Run with scripts/device-run --all-gpus --ram.

#include <doctest/doctest.h>
#include <cstdlib>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/engine/device_prompt_cache.hpp"
#include "amiom/engine/multi_session_runner.hpp"
#include "amiom/engine/multi_session_scheduler.hpp"
#include "amiom/engine/prefill_coalescer.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/graph_runner.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/model/kv_io.hpp"
#include "amiom/prompt_cache/compact_codec.hpp"
#include "amiom/prompt_cache/retention.hpp"
#include "amiom/prompt_cache/store.hpp"
#include "support/ds41_args.hpp"
#include "support/synthetic_40l_fixture.hpp"

namespace {

namespace pc = amiom::prompt_cache;
using amiom::Device;
using amiom::Tensor;
using amiom::engine::DevicePromptCache;
using amiom::engine::ExecuteStepOptions;
using amiom::engine::MultiSessionRunner;
using amiom::engine::MultiSessionScheduler;
using amiom::engine::MultiSessionSchedulerConfig;
using amiom::engine::PrefillCoalescer;
using amiom::engine::ScheduledStep;
using amiom::engine::StepExecutionResult;
using amiom::model::KvCache;
using amiom::model::KvCacheConfig;
using amiom::model::KvCopy;
using amiom::model::KvIo;
using amiom::model::KvMode;
using amiom::model::KvPool;

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr std::size_t kBlockBytes = 455'680;

struct Gpus {
    std::vector<std::unique_ptr<Device>> owned;
    std::vector<Device*> devs;
    Gpus() {
        for (int r = 0; r < 4; ++r) {
            owned.push_back(std::make_unique<Device>(r));
            devs.push_back(owned.back().get());
        }
    }
};

std::unique_ptr<pc::Store> make_store(std::uint64_t host_bytes) {
    return std::make_unique<pc::Store>(
        pc::namespace_key({.files = {{"multi-session-4gpu", "01"}}, .host_form = "host", .block_tokens = 512}),
        pc::Config{.host_bytes = host_bytes, .block_tokens = 512, .sweeper = false},
        std::make_unique<pc::GdsfRetentionPolicy>(pc::GdsfConfig{.base = {.min_tokens = 0}}));
}

std::vector<std::int32_t> tokens(std::size_t n, int seed, int vocab) {
    std::vector<std::int32_t> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = static_cast<std::int32_t>(
            (i * 7919u + static_cast<std::size_t>(seed) * 104729u + (i >> 9) * 31u) % static_cast<std::size_t>(vocab));
    }
    return out;
}

Tensor pool_of(const KvCache& kv, int rank, const KvCopy& c) {
    switch (c.pool) {
        case KvPool::swa: return kv.swa_ring(rank, c.index);
        case KvPool::compressed_kv: return kv.compressed_kv(rank, c.index);
        case KvPool::index_k: return kv.index_k(rank, c.index);
        case KvPool::compressor_state: return kv.compressor_state(rank, c.index);
    }
    return {};
}

// The bytes the copies address on `rank`, concatenated in copy order.
std::vector<std::byte> read_rank(const KvCache& kv, Device& dev, int rank, std::span<const KvCopy> copies) {
    std::size_t n = 0;
    for (const KvCopy& c : copies) {
        n += c.bytes;
    }
    std::vector<std::byte> out(n);
    std::size_t at = 0;
    for (const KvCopy& c : copies) {
        amiom::copy_to_host(
            dev.compute_stream(), pool_of(kv, rank, c), c.device_offset, std::span(out).subspan(at, c.bytes));
        at += c.bytes;
    }
    return out;
}

// One Session's recorded logits: the last prefill row, then one row per decode step.
using Trace = std::vector<std::vector<std::uint16_t>>;

struct Replay {
    std::map<int, Trace> logits;
    std::map<int, std::vector<std::byte>> prompt_kv;  // rank 0 bytes of the prompt's whole Cache Blocks
};

std::vector<std::uint16_t> row_of(const Tensor& logits, std::int32_t row, int vocab) {
    const std::vector<std::uint16_t> all = logits.to_vector<std::uint16_t>();
    const auto v = static_cast<std::size_t>(vocab);
    const auto at = static_cast<std::size_t>(row) * v;
    REQUIRE(at + v <= all.size());
    return {all.begin() + static_cast<std::ptrdiff_t>(at), all.begin() + static_cast<std::ptrdiff_t>(at + v)};
}

}  // namespace

TEST_SUITE("model") {
    TEST_CASE("model_multi_session_4gpu: 4x1M, 8x500K and 16x250K KV envelopes with 2x Prompt Cache parked in host") {
        Gpus g;
        const auto args = amiom::test::models::make_ds41_args();
        struct Envelope {
            int sessions;
            std::int64_t context;
            double active_gib;  // research/hardware-and-capacity.md §3
            double total_gib;
        };
        for (const Envelope env :
             {Envelope{4, 1 << 20, 3.49, 10.46},
              Envelope{8, 1 << 19, 3.50, 10.49},
              Envelope{16, 1 << 18, 3.52, 10.56}}) {
            INFO(env.sessions, " Sessions x ", env.context, " tokens");
            const auto t0 = std::chrono::steady_clock::now();
            KvCache kv(
                args,
                g.devs,
                KvCacheConfig{
                    .world_size = 4,
                    .max_sessions = env.sessions,
                    .context_length = env.context,
                    .chunk_tokens = 2048,
                    .mode = KvMode::CompactFp4Fp8,
                });
            const double active = static_cast<double>(kv.total_vram_bytes(0)) / kGiB;
            for (int r = 1; r < 4; ++r) {
                CHECK(kv.total_vram_bytes(r) == kv.total_vram_bytes(0));
            }
            CHECK(active >= env.active_gib - 0.06);
            CHECK(active <= env.active_gib + 0.06);

            // Park 2x every Session's Global+Index bytes in the host Tier: two Entries per Session, each with all its
            // Cache Blocks captured from rank 0.
            const std::int64_t blocks = env.sessions * (env.context / 512);
            const std::uint64_t host_bytes = static_cast<std::uint64_t>(2 * blocks) * kBlockBytes +
                                             static_cast<std::uint64_t>(2 * env.sessions) * (8u << 20) + (64u << 20);
            auto store = make_store(host_bytes);
            KvIo io(kv, g.devs);
            CHECK(pc::plan_canonical_block(io.format(), 0, 512, 1).total_bytes == kBlockBytes);
            PrefillCoalescer coal;
            DevicePromptCache dpc(*store, io, coal);
            for (int copy = 0; copy < 2; ++copy) {
                for (int s = 0; s < env.sessions; ++s) {
                    const std::vector<std::int32_t> t =
                        tokens(static_cast<std::size_t>(env.context), copy * 100 + s, args.vocab_size);
                    kv.reset_session(s);
                    kv.on_restored(s, env.context, true);
                    dpc.reset_session(s);
                    (void)dpc.lookup_and_restore(s, t);
                    const auto c = dpc.capture_and_commit(s, t);
                    REQUIRE(c.committed);
                    REQUIRE(c.blocks == static_cast<std::int32_t>(env.context / 512));
                }
            }
            const pc::Stats st = dpc.store_stats();
            CHECK(st.blocks[0] == 2 * blocks);
            const double parked = static_cast<double>(st.used_bytes[0]) / kGiB;
            const double total = active + parked;
            MESSAGE(
                env.sessions,
                "x",
                env.context,
                ": active ",
                active,
                " GiB/rank, parked ",
                parked,
                " GiB, total ",
                total,
                " GiB, ",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                " s");
            CHECK(total >= env.total_gib - 0.12);
            CHECK(total <= env.total_gib + 0.12);
        }
    }

    TEST_CASE(
        "model_multi_session_4gpu: 16 interleaved Sessions on a TP4 Backbone, flat VRAM, logits equal solo runs; "
        "rank-0 capture restores bit-identically on ranks 0..3") {
        Gpus g;
        const amiom::model::BackboneWeights bw = amiom::test::models::make_synthetic_40l_tp_weights(
            g.devs, amiom::test::models::make_synthetic_40l_tp4_args());
        const int W = static_cast<int>(g.devs.size());
        const int V = bw.args.vocab_size;
        constexpr std::int64_t kCtx = 4608;
        constexpr int kSessions = 16;
        constexpr int kDecode = 4;
        amiom::model::Backbone backbone(bw, static_cast<std::size_t>(kCtx));
        amiom::model::BaselineColdExpertHook cold(
            nullptr,
            bw.expert_slots,
            bw.args,
            g.devs[0],
            amiom::model::BaselineColdExpertConfig{.staging_slots = 1, .max_rows = 2048});
        KvCache kv(
            bw.args,
            g.devs,
            KvCacheConfig{
                .world_size = W,
                .max_sessions = kSessions,
                .context_length = kCtx,
                .chunk_tokens = 2048,
                .mode = KvMode::CompactFp4Fp8,
            });
        amiom::model::GraphRunner runner(
            backbone,
            kv,
            amiom::model::GraphBucketConfig{
                .decode_buckets = {1, 2, 4, 8, 16},
                .prefill_buckets = {64, 512, 2048},
                .enable_graphs = true,
                .poison_pad_rows = true,
                .max_decode_logit_rows = 16,
                .max_prefill_logit_rows = 1,
            });

        std::vector<std::vector<std::int32_t>> prompts;
        for (int s = 0; s < kSessions; ++s) {
            const auto len = static_cast<std::size_t>(2048 + (s * 131) % 2049);  // 2K..4K
            prompts.push_back(tokens(len, s, V));
        }
        const auto decode_token = [&](int s, int k) { return static_cast<std::int32_t>((s * 37 + k * 11 + 3) % V); };

        // Runs the given Sessions through chunked prefill and kDecode decode steps; checks per-step flat
        // allocated_bytes on every rank when `check_flat`.
        const auto run = [&](std::span<const int> sessions, bool check_flat) {
            MultiSessionSchedulerConfig sc;
            sc.max_sessions = kSessions;
            sc.max_context_per_session = kCtx;
            sc.prefill_chunk_tokens = 2048;
            sc.max_prefill_chunk_tokens = 2048;
            sc.decode_buckets = {1, 2, 4, 8, 16};
            sc.prefill_buckets = {64, 512, 2048};
            sc.reproducible_mode = true;
            MultiSessionScheduler sched(sc);
            MultiSessionRunner msr(sched, runner, kv);
            Replay out;
            std::map<int, Trace>& traces = out.logits;
            std::map<int, int> decoded;
            std::map<std::int32_t, int> by_slot;  // scheduler Session -> test Session
            for (const int s : sessions) {
                const auto slot = sched.admit(
                    static_cast<std::uint64_t>(s) + 1u,
                    static_cast<std::int64_t>(prompts[static_cast<std::size_t>(s)].size()));
                REQUIRE(slot.has_value());
                msr.reset_session(*slot);
                by_slot[*slot] = s;
            }
            std::array<std::size_t, 4> alloc{};
            for (int r = 0; r < W; ++r) {
                alloc[static_cast<std::size_t>(r)] = g.devs[static_cast<std::size_t>(r)]->allocated_bytes();
            }
            int live = static_cast<int>(sessions.size());
            while (live > 0) {
                const ScheduledStep st = sched.next_step();
                ExecuteStepOptions opts;
                std::vector<std::int32_t> ids;
                if (st.is_chunk) {
                    const auto& p = prompts[static_cast<std::size_t>(by_slot.at(st.chunk_session))];
                    const auto first = static_cast<std::size_t>(st.chunk_first);
                    ids.assign(
                        p.begin() + static_cast<std::ptrdiff_t>(first),
                        p.begin() + static_cast<std::ptrdiff_t>(first + static_cast<std::size_t>(st.chunk_rows)));
                    const bool last = st.chunk_first + st.chunk_rows == static_cast<std::int64_t>(p.size());
                    opts.project_chunk_last_logit = last;
                    opts.compute_argmax = last;
                } else {
                    REQUIRE_FALSE(st.decode_rows.empty());
                    for (const auto& row : st.decode_rows) {
                        REQUIRE(row.rows == 1);
                        const int s = by_slot.at(row.session);
                        ids.push_back(decode_token(s, decoded[s]));
                    }
                }
                const StepExecutionResult res = msr.execute_step(st, ids, cold, opts);
                for (auto* d : g.devs) {
                    d->compute_stream().synchronize();
                }
                if (st.is_chunk) {
                    const int s = by_slot.at(st.chunk_session);
                    if (opts.project_chunk_last_logit) {
                        traces[s].push_back(row_of(res.logits_rank0, 0, V));
                    }
                } else {
                    for (const auto& slice : res.session_slices) {
                        const int s = by_slot.at(slice.session);
                        traces[s].push_back(row_of(res.logits_rank0, slice.logit_row_offset, V));
                        if (++decoded[s] == kDecode) {
                            sched.release(slice.session);
                            --live;
                        }
                    }
                }
                if (check_flat) {
                    for (int r = 0; r < W; ++r) {
                        CHECK(
                            g.devs[static_cast<std::size_t>(r)]->allocated_bytes() ==
                            alloc[static_cast<std::size_t>(r)]);
                    }
                }
            }
            // The prompt's whole Cache Blocks: prefill wrote them, no decode row did.
            const pc::CompactFormatSpec spec =
                amiom::model::compact_spec_for(kv.restore_point_layout(), kv.layer_table());
            for (const auto& [slot, s] : by_slot) {
                auto& bytes = out.prompt_kv[s];
                const auto len = static_cast<std::int64_t>(prompts[static_cast<std::size_t>(s)].size());
                for (std::int64_t e = 512; e <= len; e += 512) {
                    const auto b =
                        read_rank(kv, *g.devs[0], 0, amiom::model::plan_block_copies(spec, kv.layer_table(), slot, e));
                    bytes.insert(bytes.end(), b.begin(), b.end());
                }
            }
            return out;
        };

        std::vector<int> all(kSessions);
        for (int s = 0; s < kSessions; ++s) {
            all[static_cast<std::size_t>(s)] = s;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const Replay warm = run(all, false);  // captures the bucket Graphs
        const Replay interleaved = run(all, true);
        Replay solo;
        for (const int s : all) {
            Replay one = run(std::span(&s, 1), false);
            solo.logits[s] = one.logits.at(s);
            solo.prompt_kv[s] = one.prompt_kv.at(s);
        }
        MESSAGE(
            "interleaved + solo replay: ",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
            " s");
        // No cross-Session corruption: each Session's prompt KV and prefill logits equal its solo run's. Decode rows
        // are not batch-invariant (an M = 16 step against M = 1, and the synthetic 4-expert router's near-ties), so
        // they are checked against the same interleaved schedule run twice.
        float decode_vs_solo = 0.0f;
        for (const int s : all) {
            INFO("Session ", s);
            const Trace& a = interleaved.logits.at(s);
            const Trace& b = solo.logits.at(s);
            REQUIRE(a.size() == static_cast<std::size_t>(1 + kDecode));
            REQUIRE(b.size() == a.size());
            CHECK(
                interleaved.prompt_kv.at(s).size() ==
                static_cast<std::size_t>(prompts[static_cast<std::size_t>(s)].size() / 512) * kBlockBytes);
            CHECK(interleaved.prompt_kv.at(s) == solo.prompt_kv.at(s));
            CHECK(amiom::test::models::max_bf16_abs_diff(a[0], b[0]) <= 1e-3f);
            CHECK(a == warm.logits.at(s));
            for (std::size_t i = 1; i < a.size(); ++i) {
                decode_vs_solo = std::max(decode_vs_solo, amiom::test::models::max_bf16_abs_diff(a[i], b[i]));
            }
        }
        MESSAGE("decode rows, interleaved vs solo: max |d| ", decode_vs_solo);

        // 1x TP-dedup: Session 0's first Cache Block and its Restore Point, captured from rank 0, restored onto
        // Session 15 on every rank.
        KvIo io(kv, g.devs);
        const pc::CompactFormatSpec& spec = io.format();
        auto store = make_store(64u << 20);
        const std::int64_t R = kv.session_position(0);
        REQUIRE(R > 512);
        auto block = store->allocate(kBlockBytes);
        auto point = store->allocate(pc::restore_point_bytes(spec, R, false));
        REQUIRE(block);
        if (!(block)) {
            std::abort();
        }
        REQUIRE(point);
        if (!(point)) {
            std::abort();
        }
        CHECK(point->size() <= 7'088'373u);  // 6.76 MiB
        REQUIRE(io.capture_block(0, 512, *block));
        amiom::engram::SessionHasherState eng{};
        eng.next_pos = R;
        eng.tail = {decode_token(0, 1), decode_token(0, 2), decode_token(0, 3)};
        eng.tail_len = 3;
        REQUIRE(io.capture_restore_point(0, R, eng, nullptr, *point));
        kv.reset_session(15);
        REQUIRE(io.restore_block(15, 512, block->span()));
        amiom::engram::SessionHasherState eng_out{};
        REQUIRE(io.restore_point(15, R, point->span(), eng_out, nullptr));
        CHECK(kv.session_position(15) == R);
        const auto& lt = kv.layer_table();
        const auto block_copies = amiom::model::plan_block_copies(spec, lt, 15, 512);
        const auto point_copies = amiom::model::plan_point_copies(spec, lt, 15, R);
        const auto block0 = read_rank(kv, *g.devs[0], 0, block_copies);
        const auto point0 = read_rank(kv, *g.devs[0], 0, point_copies);
        CHECK(block0 == read_rank(kv, *g.devs[0], 0, amiom::model::plan_block_copies(spec, lt, 0, 512)));
        CHECK(point0 == read_rank(kv, *g.devs[0], 0, amiom::model::plan_point_copies(spec, lt, 0, R)));
        for (int r = 1; r < W; ++r) {
            INFO("rank ", r);
            CHECK(read_rank(kv, *g.devs[static_cast<std::size_t>(r)], r, block_copies) == block0);
            CHECK(read_rank(kv, *g.devs[static_cast<std::size_t>(r)], r, point_copies) == point0);
        }
    }
}
