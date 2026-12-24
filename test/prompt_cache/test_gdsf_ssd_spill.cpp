// SPDX-License-Identifier: Apache-2.0

// Offload-aware GDSF tiered reclamation, 8 MiB bounded async SSD spillover, and restart persistence.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "amiom/prompt_cache/compact_codec.hpp"
#include "amiom/prompt_cache/retention.hpp"
#include "amiom/prompt_cache/ssd.hpp"
#include "amiom/prompt_cache/store.hpp"
#include "prompt_cache/ssd_format.hpp"
#include "ssd_support.hpp"

using namespace amiom::prompt_cache;
using namespace amiom::prompt_cache::test;

namespace {

class ScoreSpyPolicy final : public Policy {
public:
    double score(const ObjectFacts& f, Tier, double inflation_clock, double) const override {
        return inflation_clock + static_cast<double>(f.use_count) * 10.0;
    }
    void on_evicted(Tier t, double s) override { evicted.emplace_back(t, s); }
    bool worth_persisting(const ObjectFacts& f, double) const override { return f.use_count >= 1; }

    std::vector<std::pair<Tier, double>> evicted;
};

}  // namespace

TEST_CASE(
    "store tracks use_count, restored_count, GDSF score ordering, inflation clock, and Entry reuse/DAG metadata") {
    Clock clock;
    auto policy = std::make_unique<ScoreSpyPolicy>();
    const ScoreSpyPolicy* spy = policy.get();
    Store store(test_ns(), config(clock, 16 * charge), std::move(policy));

    const Chain ca(test_ns(), ids(16, 1));
    const Chain cb(test_ns(), ids(16, 100));
    store.commit(turn_of(store, ca, {.id = "a", .points = {{.position = 16, .kind = PointKind::generation_end}}}));
    store.commit(turn_of(store, cb, {.id = "b", .points = {{.position = 16, .kind = PointKind::generation_end}}}));

    // Fresh objects start with use_count == 1, restored_count == 0.
    {
        const auto pt_a0 = store.object(ObjectKind::point, ca.at(16));
        REQUIRE(pt_a0.has_value());
        if (!(pt_a0)) {
            std::abort();
        }
        CHECK(pt_a0->use_count == 1);
        CHECK(pt_a0->restored_count == 0);
        CHECK(pt_a0->persistable);
        CHECK(pt_a0->score == doctest::Approx(10.0));
    }

    // Dry lookup does not bump counters; touching lookup bumps use_count and restored_count.
    (void)store.lookup(ca, {.max_position = 16, .touch = false, .hold = false});
    CHECK(amiom::prompt_cache::test::must_opt(store.object(ObjectKind::point, ca.at(16))).use_count == 1);
    CHECK(amiom::prompt_cache::test::must_opt(store.object(ObjectKind::point, ca.at(16))).restored_count == 0);

    const Match hit = store.lookup(ca, {.max_position = 16, .touch = true, .hold = false});
    REQUIRE(hit.cached_tokens == 16);
    {
        const auto blk_a = store.object(ObjectKind::block, ca.at(8));
        const auto pt_a = store.object(ObjectKind::point, ca.at(16));
        REQUIRE(blk_a.has_value());
        if (!(blk_a)) {
            std::abort();
        }
        REQUIRE(pt_a.has_value());
        if (!(pt_a)) {
            std::abort();
        }
        CHECK(blk_a->use_count == 2);
        CHECK(blk_a->restored_count == 1);
        CHECK(pt_a->use_count == 2);
        CHECK(pt_a->restored_count == 1);
        CHECK(pt_a->score == doctest::Approx(20.0));
    }

    // b has lower score (10.0) than a (20.0), so b objects come first in eviction order.
    {
        const auto ordered = store.objects(Tier::host);
        REQUIRE(ordered.size() == 6);
        CHECK(ordered.front().score == doctest::Approx(10.0));
        CHECK(ordered.back().score == doctest::Approx(20.0));
    }

    // Evicting one object advances the host inflation clock and notifies on_evicted.
    store.set_host_capacity(5 * charge);
    REQUIRE(spy->evicted.size() == 1);
    CHECK(spy->evicted[0].first == Tier::host);
    CHECK(spy->evicted[0].second == doctest::Approx(10.0));

    // A newly inserted object inherits the raised inflation clock L=10.0.
    const Chain cc(test_ns(), ids(8, 200));
    store.set_host_capacity(16 * charge);
    store.commit(turn_of(store, cc, {.id = "c"}));
    const auto blk_c = store.object(ObjectKind::block, cc.at(8));
    REQUIRE(blk_c.has_value());
    if (!(blk_c)) {
        std::abort();
    }
    CHECK(blk_c->score == doctest::Approx(20.0));  // L=10.0 + 1 * 10.0

    // Entry info exports object_reuse for reused objects, and restore_entry + insert_lower restores them.
    const auto ei = store.entry("a");
    REQUIRE(ei.has_value());
    if (!(ei)) {
        std::abort();
    }
    CHECK_FALSE(ei->entry.object_reuse.empty());

    Store restored(test_ns(), config(clock, 16 * charge));
    restored.restore_entry(ei->entry);
    restored.insert_lower(Tier::ssd, ObjectKind::point, ca.at(16), 16, payload, clock.t);
    const auto restored_pt = restored.object(ObjectKind::point, ca.at(16));
    REQUIRE(restored_pt.has_value());
    if (!(restored_pt)) {
        std::abort();
    }
    CHECK(restored_pt->use_count == 2);
    CHECK(restored_pt->restored_count == 1);
}

TEST_CASE(
    "GdsfRetentionPolicy enforces strict 6-rank reclamation, DAG protection, and rate-limited explicit-TTL warnings") {
    constexpr std::int32_t kBlock = 512;
    const Key ns =
        namespace_key({.files = {{"m", "00"}}, .host_form = "compact", .kv_format = 2, .block_tokens = kBlock});
    Clock clock;
    Warnings warnings;

    GdsfConfig gcfg;
    gcfg.base.ttl_s = 3600.0;
    gcfg.base.orphan_ttl_s = 600.0;
    gcfg.base.min_tokens = 1024;
    gcfg.base.segment_turns = 2;
    gcfg.deep_conversation_tokens = 4096;

    auto policy = std::make_unique<GdsfRetentionPolicy>(gcfg, warnings.fn());
    const GdsfRetentionPolicy* policy_ptr = policy.get();
    Store store(
        ns,
        {.host_bytes = 64ULL * 1024 * 1024, .block_tokens = kBlock, .now = clock.fn(), .sweeper = false},
        std::move(policy));

    CHECK_FALSE(store.stores(1023));
    CHECK(store.stores(1024));

    auto make_obj = [&](ObjectKind kind, std::int32_t pos, std::uint64_t bytes = 4096) {
        auto buf = store.allocate(bytes);
        REQUIRE(buf.has_value());
        return NewObject{.kind = kind, .position = pos, .payload = std::move(*buf)};
    };

    // Rank 0 (expired): fixed TTL 10s, later we advance clock by +20s.
    const Chain c_exp(ns, ids(1024, 10000));
    {
        Turn t{.id = "rank0-expired", .chain = &c_exp, .history_end = 1024, .prompt_tokens = 1024, .kv_tokens = 1024};
        t.ttl = {.mode = Ttl::fixed, .seconds = 10.0};
        t.points = {{.position = 1024, .kind = PointKind::generation_end}};
        t.objects.push_back(make_obj(ObjectKind::point, 1024));
        REQUIRE(store.commit(std::move(t)).id == "rank0-expired");
    }

    // Rank 1 (unrestored_frontier): frontier generation_end@2048 with restored_count == 0,
    // plus an intermediate block@512 strictly below @2048 (Rank 3: covered_intermediate).
    const Chain c_r1_r3(ns, ids(2048, 20000));
    {
        Turn t{.id = "rank1-and-3", .chain = &c_r1_r3, .history_end = 2048, .prompt_tokens = 2048, .kv_tokens = 2048};
        t.points = {{.position = 2048, .kind = PointKind::generation_end}};
        t.objects.push_back(make_obj(ObjectKind::block, 512));
        t.objects.push_back(make_obj(ObjectKind::point, 2048));
        REQUIRE(store.commit(std::move(t)).id == "rank1-and-3");
    }

    // Rank 2 (short_restore_point): restored frontier@1536 (< 4096).
    const Chain c_r2(ns, ids(1536, 30000));
    {
        Turn t{.id = "rank2-short", .chain = &c_r2, .history_end = 1536, .prompt_tokens = 1536, .kv_tokens = 1536};
        t.points = {{.position = 1536, .kind = PointKind::generation_end}};
        t.objects.push_back(make_obj(ObjectKind::block, 512));
        t.objects.push_back(make_obj(ObjectKind::block, 1024));
        t.objects.push_back(make_obj(ObjectKind::block, 1536));
        t.objects.push_back(make_obj(ObjectKind::point, 1536));
        REQUIRE(store.commit(std::move(t)).id == "rank2-short");
        REQUIRE(store.lookup(c_r2, {.max_position = 1536, .touch = true, .hold = false}).cached_tokens == 1536);
    }

    // Rank 3 (covered_intermediate point) + Rank 4 (reused deep conversation frontier):
    // mark@4096 is strictly below deeper active generation_end@5120 on the same Entry.
    const Chain c_deep(ns, ids(5120, 40000));
    {
        Turn t{.id = "deep-conv", .chain = &c_deep, .history_end = 5120, .prompt_tokens = 5120, .kv_tokens = 5120};
        t.points = {
            {.position = 4096, .kind = PointKind::mark},
            {.position = 5120, .kind = PointKind::generation_end},
        };
        for (std::int32_t p = kBlock; p <= 5120; p += kBlock) {
            t.objects.push_back(make_obj(ObjectKind::block, p));
        }
        t.objects.push_back(make_obj(ObjectKind::point, 4096));
        t.objects.push_back(make_obj(ObjectKind::point, 5120));
        REQUIRE(store.commit(std::move(t)).id == "deep-conv");
        REQUIRE(store.lookup(c_deep, {.max_position = 5120, .touch = true, .hold = false}).cached_tokens == 5120);
    }

    // Rank 4 (below[] DAG-protected fork point): fork@1024 with live descendant generation_end@2048.
    const auto fork_prefix = ids(1024, 50000);
    const Chain c_fork_a(ns, concat(fork_prefix, ids(1024, 55000)));
    const Chain c_fork_b(ns, concat(fork_prefix, ids(1024, 58000)));
    {
        Turn ta{.id = "fork-parent", .chain = &c_fork_a, .history_end = 2048, .prompt_tokens = 2048, .kv_tokens = 2048};
        ta.points = {
            {.position = 1024, .kind = PointKind::fork},
            {.position = 2048, .kind = PointKind::generation_end},
        };
        ta.objects.push_back(make_obj(ObjectKind::point, 1024));
        ta.objects.push_back(make_obj(ObjectKind::point, 2048));
        REQUIRE(store.commit(std::move(ta)).id == "fork-parent");

        Turn tb{
            .id = "fork-child",
            .parent = "fork-parent",
            .chain = &c_fork_b,
            .history_end = 2048,
            .prompt_tokens = 2048,
            .kv_tokens = 2048};
        tb.points = {{.position = 2048, .kind = PointKind::generation_end}};
        tb.objects.push_back(make_obj(ObjectKind::point, 2048));
        REQUIRE(store.commit(std::move(tb)).id == "fork-child");
    }
    REQUIRE(store.is_dag_protected(c_fork_a.at(1024)));

    // Rank 5 (explicit_ttl): never-expiring Entry with 3 objects so we can test 1/60s warning rate limit.
    const Chain c_r5(ns, ids(1536, 60000));
    {
        Turn t{.id = "rank5-explicit", .chain = &c_r5, .history_end = 1536, .prompt_tokens = 1536, .kv_tokens = 1536};
        t.ttl = {.mode = Ttl::never};
        t.points = {{.position = 1536, .kind = PointKind::generation_end}};
        t.objects.push_back(make_obj(ObjectKind::block, 512));
        t.objects.push_back(make_obj(ObjectKind::block, 1024));
        t.objects.push_back(make_obj(ObjectKind::block, 1536));
        t.objects.push_back(make_obj(ObjectKind::point, 1536));
        REQUIRE(store.commit(std::move(t)).id == "rank5-explicit");
    }

    // Advance clock past rank0-expired's 10s TTL (without calling sweep(), so rank0 is evicted via host pressure).
    clock.t += 20.0;

    // Verify exact individual rank assignments before eviction.
    CHECK(
        amiom::prompt_cache::test::must_opt(store.object(ObjectKind::point, c_exp.at(1024))).rank ==
        static_cast<int>(ReclamationRank::expired));
    CHECK(
        amiom::prompt_cache::test::must_opt(store.object(ObjectKind::point, c_r1_r3.at(2048))).rank ==
        static_cast<int>(ReclamationRank::unrestored_frontier));
    CHECK(
        amiom::prompt_cache::test::must_opt(store.object(ObjectKind::point, c_r2.at(1536))).rank ==
        static_cast<int>(ReclamationRank::short_restore_point));
    CHECK(
        amiom::prompt_cache::test::must_opt(store.object(ObjectKind::block, c_r1_r3.at(512))).rank ==
        static_cast<int>(ReclamationRank::covered_intermediate));
    CHECK(
        amiom::prompt_cache::test::must_opt(store.object(ObjectKind::point, c_deep.at(4096))).rank ==
        static_cast<int>(ReclamationRank::covered_intermediate));
    CHECK(
        amiom::prompt_cache::test::must_opt(store.object(ObjectKind::point, c_deep.at(5120))).rank ==
        static_cast<int>(ReclamationRank::reused_deep_conversation));
    CHECK(
        amiom::prompt_cache::test::must_opt(store.object(ObjectKind::point, c_fork_a.at(1024))).rank ==
        static_cast<int>(ReclamationRank::reused_deep_conversation));
    CHECK(
        amiom::prompt_cache::test::must_opt(store.object(ObjectKind::point, c_r5.at(1536))).rank ==
        static_cast<int>(ReclamationRank::explicit_ttl));

    // Record exact eviction order via TierHooks while draining host capacity.
    struct EvictRecorder final : TierHooks {
        const GdsfRetentionPolicy* pol;
        const Clock* clk;
        std::vector<std::tuple<ObjectKind, Key, int, bool>> evicted;
        EvictRecorder(const GdsfRetentionPolicy* p, const Clock* c) : pol(p), clk(c) {}
        void stored(const ObjectFacts&, const Payload&) override {}
        bool evicting_host(const ObjectFacts& f, const Payload&) override {
            evicted.emplace_back(f.object.kind, f.object.key, pol->rank(f, clk->t.load()), f.dag_protected);
            return false;
        }
        void dropped(const ObjectRef&) override {}
        void entry_changed(const Entry&) override {}
        void entry_removed(std::string_view) override {}
    };
    EvictRecorder rec(policy_ptr, &clock);
    store.set_hooks(&rec);

    const std::size_t total_objs = store.objects(Tier::host).size();
    REQUIRE(total_objs >= 20);
    // Evict everything except the final rank-5 object first, then advance clock +61s and evict the final object.
    store.set_host_capacity(4096);
    CHECK(warnings.count("prompt_cache_evict_explicit") == 1);  // 2 rank-5 objects evicted within 60s -> 1 warning
    clock.t += 61.0;
    store.set_host_capacity(0);
    CHECK(warnings.count("prompt_cache_evict_explicit") == 2);  // after 60s -> 2nd warning
    store.set_hooks(nullptr);

    REQUIRE(rec.evicted.size() == total_objs);
    int prev_rank = -1;
    std::array<int, 6> seen_ranks{};
    std::size_t fork_idx = rec.evicted.size();
    std::size_t last_below_rank4 = 0;
    for (std::size_t i = 0; i < rec.evicted.size(); ++i) {
        const auto& [kind, key, r, prot] = rec.evicted[i];
        CHECK(r >= prev_rank);  // zero rank inversions
        REQUIRE(r >= 0);
        REQUIRE(r <= 5);
        ++seen_ranks[static_cast<std::size_t>(r)];
        prev_rank = r;
        if (r < static_cast<int>(ReclamationRank::reused_deep_conversation)) {
            last_below_rank4 = i;
        }
        if (kind == ObjectKind::point && key == c_fork_a.at(1024)) {
            fork_idx = i;
        }
    }
    for (int r = 0; r < 6; ++r) {
        CAPTURE(r);
        CHECK(seen_ranks[static_cast<std::size_t>(r)] > 0);
    }
    CHECK(fork_idx > last_below_rank4);

    const Stats st = store.stats();
    REQUIRE(st.evictions_by_rank.size() == 6);
    for (std::size_t r = 0; r < 6; ++r) {
        CAPTURE(r);
        CHECK(st.evictions_by_rank[r] == seen_ranks[r]);
    }
}

TEST_CASE("GdsfRetentionPolicy secondary rank branches and score-before-dag_protected host ordering") {
    constexpr std::int32_t kBlock = 512;
    const Key ns =
        namespace_key({.files = {{"m", "00"}}, .host_form = "compact", .kv_format = 2, .block_tokens = kBlock});
    Clock clock;

    GdsfConfig gcfg;
    gcfg.base.ttl_s = 3600.0;
    gcfg.base.orphan_ttl_s = 600.0;
    gcfg.base.min_tokens = 1024;
    gcfg.base.segment_turns = 2;
    gcfg.deep_conversation_tokens = 4096;
    gcfg.ssd_offloaded_cost_factor = 0.05;
    gcfg.recompute_cost_per_token = 1.0;

    Store store(
        ns,
        {.host_bytes = 64ULL * 1024 * 1024, .block_tokens = kBlock, .now = clock.fn(), .sweeper = false},
        std::make_unique<GdsfRetentionPolicy>(gcfg));

    auto make_obj = [&](ObjectKind kind, std::int32_t pos, std::uint64_t bytes = 4096) {
        auto buf = store.allocate(bytes);
        REQUIRE(buf.has_value());
        return NewObject{.kind = kind, .position = pos, .payload = std::move(*buf)};
    };

    // 1. Unreferenced object: unrestored_frontier (1) before drop_at, expired (0) at/after drop_at.
    const Chain c_orphan(ns, ids(1024, 1000));
    {
        Turn t{.id = "orphan-owner", .chain = &c_orphan, .history_end = 1024, .prompt_tokens = 1024, .kv_tokens = 1024};
        t.points = {{.position = kBlock, .kind = PointKind::generation_end}};
        t.objects.push_back(make_obj(ObjectKind::block, kBlock));
        t.objects.push_back(make_obj(ObjectKind::point, kBlock));
        REQUIRE(store.commit(std::move(t)).id == "orphan-owner");

        Match hold_match = store.lookup(c_orphan, {.max_position = kBlock, .touch = false, .hold = true});
        REQUIRE_FALSE(hold_match.hold.empty());
        REQUIRE(store.remove("orphan-owner") == Status::ok);
        // Release the Hold after Entry removal: block stays unreferenced until drop_at.
        hold_match = {};

        CHECK(
            amiom::prompt_cache::test::must_opt(store.object(ObjectKind::block, c_orphan.at(kBlock))).rank ==
            static_cast<int>(ReclamationRank::unrestored_frontier));
        clock.t += gcfg.base.orphan_ttl_s - 1.0;
        CHECK(
            amiom::prompt_cache::test::must_opt(store.object(ObjectKind::block, c_orphan.at(kBlock))).rank ==
            static_cast<int>(ReclamationRank::unrestored_frontier));
        clock.t += 2.0;
        CHECK(
            amiom::prompt_cache::test::must_opt(store.object(ObjectKind::block, c_orphan.at(kBlock))).rank ==
            static_cast<int>(ReclamationRank::expired));
    }

    // 2. Superseded prompt_end -> unrestored_frontier (1), and old segment/render (turn < turns - segment_turns) ->
    //    short_restore_point (2), even on an explicit-TTL Entry.
    const auto base_toks = ids(1536, 5000);
    const auto t1_toks = concat(base_toks, ids(512, 8000));
    const Chain c_t0(ns, base_toks);
    const Chain c_t1(ns, t1_toks);
    const Chain c_t2(ns, concat(t1_toks, ids(512, 9000)));
    {
        Turn t0{.id = "multi-turn", .chain = &c_t0, .history_end = 1024, .prompt_tokens = 1024, .kv_tokens = 1536};
        t0.ttl = {.mode = Ttl::never};
        t0.points = {
            {.position = 512, .kind = PointKind::segment},
            {.position = 768, .kind = PointKind::render},
            {.position = 1024, .kind = PointKind::prompt_end},
        };
        t0.objects.push_back(make_obj(ObjectKind::point, 512));
        t0.objects.push_back(make_obj(ObjectKind::point, 768));
        t0.objects.push_back(make_obj(ObjectKind::point, 1024));
        REQUIRE(store.commit(std::move(t0)).id == "multi-turn");

        // Before superseding/aging: all three are explicit_ttl (5).
        CHECK(
            amiom::prompt_cache::test::must_opt(store.object(ObjectKind::point, c_t0.at(512))).rank ==
            static_cast<int>(ReclamationRank::explicit_ttl));
        CHECK(
            amiom::prompt_cache::test::must_opt(store.object(ObjectKind::point, c_t0.at(768))).rank ==
            static_cast<int>(ReclamationRank::explicit_ttl));
        CHECK(
            amiom::prompt_cache::test::must_opt(store.object(ObjectKind::point, c_t0.at(1024))).rank ==
            static_cast<int>(ReclamationRank::explicit_ttl));

        // Turn 1 matches through turn 0's generation_end (1536): prompt_end@1024 is superseded -> rank 1.
        Turn t1{.id = "multi-turn", .chain = &c_t1, .history_end = 2048, .prompt_tokens = 2048, .kv_tokens = 2048};
        t1.points = {{.position = 2048, .kind = PointKind::generation_end}};
        t1.objects.push_back(make_obj(ObjectKind::point, 2048));
        REQUIRE(store.commit(std::move(t1)).id == "multi-turn");
        CHECK(
            amiom::prompt_cache::test::must_opt(store.object(ObjectKind::point, c_t0.at(1024))).rank ==
            static_cast<int>(ReclamationRank::unrestored_frontier));
        // segment_turns == 2 and turns.size() == 2 -> turn 0 is NOT old yet (0 < 0 is false).
        CHECK(
            amiom::prompt_cache::test::must_opt(store.object(ObjectKind::point, c_t0.at(512))).rank ==
            static_cast<int>(ReclamationRank::explicit_ttl));

        // Turn 2 makes turns.size() == 3 -> turn 0 < 3 - 2 = 1: old segment & render drop to short_restore_point (2).
        Turn t2{.id = "multi-turn", .chain = &c_t2, .history_end = 2560, .prompt_tokens = 2560, .kv_tokens = 2560};
        t2.points = {{.position = 2560, .kind = PointKind::generation_end}};
        t2.objects.push_back(make_obj(ObjectKind::point, 2560));
        REQUIRE(store.commit(std::move(t2)).id == "multi-turn");
        CHECK(
            amiom::prompt_cache::test::must_opt(store.object(ObjectKind::point, c_t0.at(512))).rank ==
            static_cast<int>(ReclamationRank::short_restore_point));
        CHECK(
            amiom::prompt_cache::test::must_opt(store.object(ObjectKind::point, c_t0.at(768))).rank ==
            static_cast<int>(ReclamationRank::short_restore_point));
    }

    // 3. Multi-Entry shared block without PointKind::fork -> reused_deep_conversation (4) while both Entries live,
    //    dropping back to covered_intermediate (3) once the second Entry expires.
    const auto shared_blk_prefix = ids(kBlock, 20000);
    const Chain c_share_a(ns, concat(shared_blk_prefix, ids(kBlock, 21000)));
    const Chain c_share_b(ns, concat(shared_blk_prefix, ids(kBlock, 22000)));
    {
        Turn ta{.id = "share-a", .chain = &c_share_a, .history_end = 1024, .prompt_tokens = 1024, .kv_tokens = 1024};
        ta.objects.push_back(make_obj(ObjectKind::block, kBlock));
        REQUIRE(store.commit(std::move(ta)).id == "share-a");
        CHECK(
            amiom::prompt_cache::test::must_opt(store.object(ObjectKind::block, c_share_a.at(kBlock))).rank ==
            static_cast<int>(ReclamationRank::covered_intermediate));

        Turn tb{.id = "share-b", .chain = &c_share_b, .history_end = 1024, .prompt_tokens = 1024, .kv_tokens = 1024};
        REQUIRE(store.commit(std::move(tb)).id == "share-b");
        CHECK(
            amiom::prompt_cache::test::must_opt(store.object(ObjectKind::block, c_share_a.at(kBlock))).rank ==
            static_cast<int>(ReclamationRank::reused_deep_conversation));

        // Refresh share-a later than share-b so share-b expires while share-a remains live.
        clock.t += 100.0;
        Turn ta2{.id = "share-a", .chain = &c_share_a, .history_end = 1024, .prompt_tokens = 1024, .kv_tokens = 1024};
        REQUIRE(store.commit(std::move(ta2)).id == "share-a");
        clock.t += gcfg.base.ttl_s - 50.0;
        CHECK(
            amiom::prompt_cache::test::must_opt(store.object(ObjectKind::block, c_share_a.at(kBlock))).rank ==
            static_cast<int>(ReclamationRank::covered_intermediate));
    }

    // 4. Within ReclamationRank::reused_deep_conversation (4), an SSD-backed dag_protected point sorts and evicts
    //    from host ahead of a host-only rank-4 object with higher GDSF score.
    Store rank4_store(
        ns,
        {.host_bytes = 64ULL * 1024 * 1024, .block_tokens = kBlock, .now = clock.fn(), .sweeper = false},
        std::make_unique<GdsfRetentionPolicy>(gcfg));
    const auto fp = ids(1024, 30000);
    const Chain c_fp(ns, concat(fp, ids(1024, 31000)));
    const Chain c_fc(ns, concat(fp, ids(1024, 32000)));
    const Chain c_host_deep(ns, ids(4096, 40000));
    {
        auto alloc4k = [&](ObjectKind k, std::int32_t pos) {
            auto b = rank4_store.allocate(4096);
            REQUIRE(b.has_value());
            if (!(b)) {
                std::abort();
            }
            return NewObject{.kind = k, .position = pos, .payload = std::move(*b)};
        };
        Turn ta{.id = "fp", .chain = &c_fp, .history_end = 2048, .prompt_tokens = 2048, .kv_tokens = 2048};
        ta.points = {
            {.position = 1024, .kind = PointKind::fork}, {.position = 2048, .kind = PointKind::generation_end}};
        ta.objects.push_back(alloc4k(ObjectKind::point, 1024));
        ta.objects.push_back(alloc4k(ObjectKind::point, 2048));
        REQUIRE(rank4_store.commit(std::move(ta)).id == "fp");

        Turn tb{
            .id = "fc", .parent = "fp", .chain = &c_fc, .history_end = 2048, .prompt_tokens = 2048, .kv_tokens = 2048};
        tb.points = {{.position = 2048, .kind = PointKind::generation_end}};
        tb.objects.push_back(alloc4k(ObjectKind::point, 2048));
        REQUIRE(rank4_store.commit(std::move(tb)).id == "fc");

        // Host-only deep block at position 4096: Rank 4, not dag_protected, score = 4096/4096 = 1.0.
        Turn td{
            .id = "deep-only", .chain = &c_host_deep, .history_end = 4096, .prompt_tokens = 4096, .kv_tokens = 4096};
        td.objects.push_back(alloc4k(ObjectKind::block, 4096));
        REQUIRE(rank4_store.commit(std::move(td)).id == "deep-only");

        REQUIRE(rank4_store.is_dag_protected(c_fp.at(1024)));
        // Mark the dag_protected fork point as already persisted on Tier::ssd -> host score = 1024 * 0.05 / 4096.
        REQUIRE(rank4_store.mark(Tier::ssd, ObjectKind::point, c_fp.at(1024), true) == Status::ok);

        const auto ordered = rank4_store.objects(Tier::host);
        std::size_t fork_pos = ordered.size();
        std::size_t deep_pos = ordered.size();
        for (std::size_t i = 0; i < ordered.size(); ++i) {
            if (ordered[i].object.kind == ObjectKind::point && ordered[i].object.key == c_fp.at(1024)) {
                fork_pos = i;
            }
            if (ordered[i].object.kind == ObjectKind::block && ordered[i].object.key == c_host_deep.at(4096)) {
                deep_pos = i;
            }
        }
        REQUIRE(fork_pos < ordered.size());
        REQUIRE(deep_pos < ordered.size());
        if (fork_pos >= ordered.size() || deep_pos >= ordered.size()) {
            return;
        }
        CHECK(ordered[fork_pos].rank == static_cast<int>(ReclamationRank::reused_deep_conversation));
        CHECK(ordered[deep_pos].rank == static_cast<int>(ReclamationRank::reused_deep_conversation));
        CHECK(ordered[fork_pos].score < ordered[deep_pos].score);
        CHECK(fork_pos < deep_pos);  // SSD-backed dag_protected point offloads from host ahead of host-only block
    }
}

TEST_CASE("GdsfRetentionPolicy offload-aware GDSF scores SSD-backed copies lower, respects freq/size, and advances L") {
    constexpr std::int32_t kBlock = 512;
    const Key ns =
        namespace_key({.files = {{"m", "00"}}, .host_form = "compact", .kv_format = 2, .block_tokens = kBlock});
    Clock clock;
    GdsfConfig gcfg;
    gcfg.base.min_tokens = 1024;
    gcfg.deep_conversation_tokens = 4096;
    gcfg.ssd_offloaded_cost_factor = 0.05;
    gcfg.recompute_cost_per_token = 1.0;

    auto policy = std::make_unique<GdsfRetentionPolicy>(gcfg);
    const GdsfRetentionPolicy* policy_ptr = policy.get();
    Store store(
        ns,
        {.host_bytes = 64ULL * 1024 * 1024, .block_tokens = kBlock, .now = clock.fn(), .sweeper = false},
        std::move(policy));

    auto commit_single_block = [&](const std::string& id, const Chain& c, std::uint64_t bytes) {
        Turn t{.id = id, .chain = &c, .history_end = 1024, .prompt_tokens = 1024, .kv_tokens = 1024};
        t.ttl = {.mode = Ttl::never};  // pin all objects in Rank 5 so GDSF score decides order
        auto buf = store.allocate(bytes);
        REQUIRE(buf.has_value());
        t.objects.push_back({.kind = ObjectKind::block, .position = kBlock, .payload = std::move(*buf)});
        REQUIRE(store.commit(std::move(t)).id == id);
    };

    // 1. SSD-backed host copy evicts before equivalent host-only copy.
    const Chain c_ssd(ns, ids(1024, 1000));
    const Chain c_host(ns, ids(1024, 2000));
    commit_single_block("ssd-copy", c_ssd, 8192);
    commit_single_block("host-only", c_host, 8192);
    REQUIRE(store.mark(Tier::ssd, ObjectKind::block, c_ssd.at(kBlock), true) == Status::ok);

    // Worked-out scores: cost = 512 * 1.0 = 512; size = 8192; freq = 1; L = 0.
    // host-only: 512 / 8192 = 0.0625; ssd-backed on host: 512 * 0.05 / 8192 = 0.003125.
    {
        const auto host_order = store.objects(Tier::host);
        REQUIRE(host_order.size() == 2);
        CHECK(host_order[0].object.key == c_ssd.at(kBlock));
        CHECK(host_order[0].score == doctest::Approx(512.0 * 0.05 / 8192.0));
        CHECK(host_order[1].object.key == c_host.at(kBlock));
        CHECK(host_order[1].score == doctest::Approx(512.0 / 8192.0));
        // On Tier::ssd, ssd_offloaded_cost_factor does NOT apply.
        const auto ssd_order = store.objects(Tier::ssd);
        REQUIRE(ssd_order.size() == 1);
        CHECK(ssd_order[0].score == doctest::Approx(512.0 / 8192.0));
    }

    // 2. Frequency and size ordering at equal cost:
    //    - c_big (freq=1, 65536 B): score = 512 / 65536 = 0.0078125
    //    - c_host (freq=1, 8192 B): score = 512 / 8192 = 0.0625
    //    - c_hot (freq=4, 8192 B): score = 4 * 512 / 8192 = 0.25
    const Chain c_big(ns, ids(1024, 3000));
    const Chain c_hot(ns, ids(1024, 4000));
    commit_single_block("big", c_big, 65536);
    commit_single_block("hot", c_hot, 8192);
    for (int i = 0; i < 3; ++i) {
        (void)store.lookup(c_hot, {.max_position = kBlock, .touch = true, .hold = false});
    }
    {
        const auto order = store.objects(Tier::host);
        REQUIRE(order.size() == 4);
        CHECK(order[0].object.key == c_ssd.at(kBlock));   // 0.003125
        CHECK(order[1].object.key == c_big.at(kBlock));   // 0.0078125
        CHECK(order[2].object.key == c_host.at(kBlock));  // 0.0625
        CHECK(order[3].object.key == c_hot.at(kBlock));   // 0.25
    }

    // 3. Monotonic inflation clock L prevents starvation of newly inserted objects.
    // Evict c_ssd (8192 B), c_big (65536 B), and c_host (8192 B), leaving only c_hot (8192 B, score 0.25).
    // Wait: first evict c_ssd + c_big (leaving 16384 B: c_host + c_hot).
    store.set_host_capacity(16384);
    CHECK(in_host(store, ObjectKind::block, c_host.at(kBlock)));
    CHECK(in_host(store, ObjectKind::block, c_hot.at(kBlock)));
    CHECK_FALSE(in_host(store, ObjectKind::block, c_ssd.at(kBlock)));
    CHECK_FALSE(in_host(store, ObjectKind::block, c_big.at(kBlock)));
    const double l1 = policy_ptr->inflation_clock(Tier::host);
    CHECK(l1 == doctest::Approx(512.0 / 65536.0));

    // Evict c_host -> L advances monotonically to 0.0625.
    store.set_host_capacity(8192);
    CHECK_FALSE(in_host(store, ObjectKind::block, c_host.at(kBlock)));
    CHECK(in_host(store, ObjectKind::block, c_hot.at(kBlock)));
    const double l2 = policy_ptr->inflation_clock(Tier::host);
    CHECK(l2 > l1);
    CHECK(l2 == doctest::Approx(512.0 / 8192.0));

    // Add a stale freq=2 object at L=0.0625 (score = 0.0625 + 0.125 = 0.1875), then evict it (L -> 0.1875),
    // then insert a brand-new freq=1 object (8192 B): its score is 0.1875 + 0.0625 = 0.25,
    // and after one more eviction at L=0.25 a fresh object beats an older unaccessed freq=4 object!
    store.set_host_capacity(64ULL * 1024 * 1024);
    const Chain c_mid(ns, ids(1024, 5000));
    commit_single_block("mid", c_mid, 8192);
    (void)store.lookup(c_mid, {.max_position = kBlock, .touch = true, .hold = false});
    // Now c_mid has score 0.0625 + 2*0.0625 = 0.1875; c_hot has stale score 0.0 + 4*0.0625 = 0.25.
    store.set_host_capacity(8192);  // evicts c_mid -> L = 0.1875
    const double l3 = policy_ptr->inflation_clock(Tier::host);
    CHECK(l3 == doctest::Approx(3.0 * 512.0 / 8192.0));

    store.set_host_capacity(64ULL * 1024 * 1024);
    const Chain c_fresh(ns, ids(1024, 6000));
    // Give c_fresh size 4096 B so its delta is 512/4096 = 0.125 -> total score 0.1875 + 0.125 = 0.3125 > c_hot (0.25).
    commit_single_block("fresh", c_fresh, 4096);
    {
        const auto order = store.objects(Tier::host);
        REQUIRE(order.size() == 2);
        CHECK(order[0].object.key == c_hot.at(kBlock));    // stale 0.25 evicts first
        CHECK(order[1].object.key == c_fresh.at(kBlock));  // fresh 0.3125 survives
    }

    // 4. Concurrent reads of inflation_clock() during host evictions are race-free and monotonic.
    {
        std::atomic<bool> stop_reader{false};
        std::atomic<bool> monotonic_ok{true};
        std::thread clock_reader([&] {
            double prev = policy_ptr->inflation_clock(Tier::host);
            while (!stop_reader.load(std::memory_order_relaxed)) {
                const double cur = policy_ptr->inflation_clock(Tier::host);
                if (!std::isfinite(cur) || cur < prev) {
                    monotonic_ok.store(false, std::memory_order_relaxed);
                }
                prev = cur;
            }
        });
        for (int i = 0; i < 16; ++i) {
            store.set_host_capacity(64ULL * 1024 * 1024);
            const Chain ci(ns, ids(1024, 70000 + i * 2000));
            commit_single_block("conc-" + std::to_string(i), ci, 4096);
            store.set_host_capacity(0);
        }
        stop_reader.store(true, std::memory_order_relaxed);
        clock_reader.join();
        CHECK(monotonic_ok.load());
        CHECK(policy_ptr->inflation_clock(Tier::host) > l3);
    }
}

TEST_CASE("SsdTier enforces 8 MiB bounded async spill staging and cleanly spills kv_format=2 payloads") {
    constexpr std::int32_t kBlock = 512;
    const CompactFormatSpec spec = compact_format_spec_v2();
    const std::uint64_t kBlockBytes = plan_canonical_block(spec, 0, kBlock).total_bytes;
    REQUIRE(kBlockBytes == 455680);
    const std::uint64_t kCompactPointBytes = restore_point_bytes(spec, kBlock, false);
    const std::uint64_t kDsparkPointBytes = restore_point_bytes(spec, 1024, true);
    REQUIRE(kCompactPointBytes <= 3ULL * 1024 * 1024);
    REQUIRE(kDsparkPointBytes <= 7ULL * 1024 * 1024);

    // Default max_staging_bytes is 8 MiB.
    CHECK(SsdConfig{}.max_staging_bytes == 8ULL * 1024 * 1024);

    const Key ns =
        namespace_key({.files = {{"m", "00"}}, .host_form = "compact", .kv_format = 2, .block_tokens = kBlock});

    SUBCASE("burst host eviction under throttled writer caps staging at 8 MiB without blocking or leaking host pool") {
        TempDir tmp;
        Clock clock;
        Warnings warnings;
        GdsfConfig gcfg;
        gcfg.base.min_tokens = 1024;
        Store store(
            ns,
            {.host_bytes = 24ULL * 1024 * 1024, .block_tokens = kBlock, .now = clock.fn(), .sweeper = false},
            std::make_unique<GdsfRetentionPolicy>(gcfg));

        SsdConfig scfg;
        scfg.dirs.push_back({.path = tmp.path, .max_bytes = 64ULL * 1024 * 1024});
        scfg.write_bytes_per_s = 1024.0;  // 1 KiB/s -> 8 KiB trigger file stalls writer for ~8s
        scfg.tick_s = 0.01;
        scfg.space = [](const fs::path&) { return FsSpace{.avail = 1ULL << 40, .total = 2ULL << 40}; };
        scfg.warn = warnings.fn();
        scfg.now = clock.fn();
        REQUIRE(scfg.max_staging_bytes == 8ULL * 1024 * 1024);

        PreadReader reader;
        auto tier = std::make_unique<SsdTier>(store, scfg, reader);

        // Write one tiny 4 KiB trigger block so the writer enters throttle sleep.
        const Chain c_trig(ns, ids(1024, 1));
        {
            Turn t{.id = "trig", .chain = &c_trig, .history_end = 1024, .prompt_tokens = 1024, .kv_tokens = 1024};
            auto b = store.allocate(4096);
            REQUIRE(b.has_value());
            if (!(b)) {
                std::abort();
            }
            t.objects.push_back({.kind = ObjectKind::block, .position = kBlock, .payload = std::move(*b)});
            store.commit(std::move(t));
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (tier->stats().writes < 1 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        REQUIRE(tier->stats().writes >= 1);

        // Commit 22 x 455,680 B blocks (charge 458,752 B each -> 18 fit in 8 MiB = 8,257,536 B; 4 overflow).
        constexpr std::uint64_t kBlockCharge = 458752;
        std::vector<Chain> chains;
        for (int i = 0; i < 22; ++i) {
            chains.emplace_back(ns, ids(1024, 10000 + i * 2000));
            Turn t{
                .id = "blk-" + std::to_string(i),
                .chain = &chains.back(),
                .history_end = 1024,
                .prompt_tokens = 1024,
                .kv_tokens = 1024};
            auto b = store.allocate(kBlockBytes);
            REQUIRE(b.has_value());
            if (!(b)) {
                std::abort();
            }
            CHECK(b->charge() == kBlockCharge);
            t.objects.push_back({.kind = ObjectKind::block, .position = kBlock, .payload = std::move(*b)});
            store.commit(std::move(t));
        }

        // Force burst host eviction while the writer is stalled; must not block!
        const auto t0 = std::chrono::steady_clock::now();
        store.set_host_capacity(0);
        const double evict_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(evict_ms < 500.0);

        const SsdStats st = tier->stats();
        CHECK(st.peak_staging_bytes <= 8ULL * 1024 * 1024);
        CHECK(st.staging_bytes <= 8ULL * 1024 * 1024);
        CHECK(st.staging_bytes == 18 * kBlockCharge);
        CHECK(st.skipped_staging_full == 4);
        CHECK(warnings.count("prompt_cache_ssd_staging_full") == 1);
        // Host pool holds ONLY the 18 staged buffers; the 4 declined buffers were released immediately.
        CHECK(store.stats().used_bytes[0] == 18 * kBlockCharge);

        // Rate limit resets after 60s.
        clock.t += 61.0;
        store.set_host_capacity(24ULL * 1024 * 1024);
        const Chain c_extra(ns, ids(1024, 90000));
        {
            Turn t{.id = "extra", .chain = &c_extra, .history_end = 1024, .prompt_tokens = 1024, .kv_tokens = 1024};
            auto b = store.allocate(kBlockBytes);
            REQUIRE(b.has_value());
            if (!(b)) {
                std::abort();
            }
            t.objects.push_back({.kind = ObjectKind::block, .position = kBlock, .payload = std::move(*b)});
            store.commit(std::move(t));
        }
        store.set_host_capacity(0);
        CHECK(tier->stats().skipped_staging_full == 5);
        CHECK(warnings.count("prompt_cache_ssd_staging_full") == 2);
        CHECK(tier->stats().peak_staging_bytes <= 8ULL * 1024 * 1024);

        // Stopping SsdTier drops unstaged/staged payloads cleanly: zero leaked host pool bytes.
        tier.reset();
        CHECK(store.stats().used_bytes[0] == 0);
    }

    SUBCASE("6.75 MiB DSpark-tap compact Restore Point fits individually inside 8 MiB staging; a second overflows") {
        TempDir tmp;
        Clock clock;
        Warnings warnings;
        GdsfConfig gcfg;
        gcfg.base.min_tokens = 1024;
        Store store(
            ns,
            {.host_bytes = 24ULL * 1024 * 1024, .block_tokens = kBlock, .now = clock.fn(), .sweeper = false},
            std::make_unique<GdsfRetentionPolicy>(gcfg));

        SsdConfig scfg;
        scfg.dirs.push_back({.path = tmp.path, .max_bytes = 64ULL * 1024 * 1024});
        scfg.write_bytes_per_s = 1024.0;
        scfg.tick_s = 0.01;
        scfg.space = [](const fs::path&) { return FsSpace{.avail = 1ULL << 40, .total = 2ULL << 40}; };
        scfg.warn = warnings.fn();
        scfg.now = clock.fn();

        PreadReader reader;
        auto tier = std::make_unique<SsdTier>(store, scfg, reader);

        // Tiny trigger write to enter throttle sleep without writing 6.75 MiB to disk.
        const Chain c_trig(ns, ids(1024, 1));
        {
            Turn t{.id = "trig", .chain = &c_trig, .history_end = 1024, .prompt_tokens = 1024, .kv_tokens = 1024};
            auto b = store.allocate(4096);
            REQUIRE(b.has_value());
            if (!(b)) {
                std::abort();
            }
            t.objects.push_back({.kind = ObjectKind::block, .position = kBlock, .payload = std::move(*b)});
            store.commit(std::move(t));
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (tier->stats().writes < 1 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        REQUIRE(tier->stats().writes >= 1);

        const Chain cp1(ns, ids(1024, 10000));
        const Chain cp2(ns, ids(1024, 20000));
        std::uint64_t pt_charge = 0;
        const std::array<std::pair<std::string, const Chain*>, 2> pts = {{{"p1", &cp1}, {"p2", &cp2}}};
        for (const auto& [id, c] : pts) {
            Turn t{.id = id, .chain = c, .history_end = 1024, .prompt_tokens = 1024, .kv_tokens = 1024};
            t.points = {{.position = 1024, .kind = PointKind::generation_end}};
            auto b = store.allocate(kDsparkPointBytes);
            REQUIRE(b.has_value());
            if (!(b)) {
                std::abort();
            }
            pt_charge = b->charge();
            t.objects.push_back({.kind = ObjectKind::point, .position = 1024, .payload = std::move(*b)});
            store.commit(std::move(t));
        }
        REQUIRE(pt_charge <= 8ULL * 1024 * 1024);
        REQUIRE(2 * pt_charge > 8ULL * 1024 * 1024);

        store.set_host_capacity(0);
        const SsdStats st = tier->stats();
        CHECK(st.staging_bytes == pt_charge);
        CHECK(st.peak_staging_bytes == pt_charge);
        CHECK(st.peak_staging_bytes <= 8ULL * 1024 * 1024);
        CHECK(st.skipped_staging_full == 1);
        CHECK(store.stats().used_bytes[0] == pt_charge);

        tier.reset();
        CHECK(store.stats().used_bytes[0] == 0);
    }

    SUBCASE(
        "individual kv_format=2 Cache Block (455,680 B) and compact Restore Point (2.56 MiB) spill and fetch cleanly") {
        TempDir tmp;
        Clock clock;
        Warnings warnings;
        GdsfConfig gcfg;
        gcfg.base.min_tokens = 1024;
        Store store(
            ns,
            {.host_bytes = 16ULL * 1024 * 1024, .block_tokens = kBlock, .now = clock.fn(), .sweeper = false},
            std::make_unique<GdsfRetentionPolicy>(gcfg));

        SsdConfig scfg;
        scfg.dirs.push_back({.path = tmp.path, .max_bytes = 32ULL * 1024 * 1024});
        scfg.write_bytes_per_s = 1e12;
        scfg.tick_s = 0.01;
        scfg.space = [](const fs::path&) { return FsSpace{.avail = 1ULL << 40, .total = 2ULL << 40}; };
        scfg.warn = warnings.fn();
        scfg.now = clock.fn();

        PreadReader reader;
        auto tier = std::make_unique<SsdTier>(store, scfg, reader);

        const Chain c(ns, ids(1024, 500));
        Turn t{.id = "spill-ok", .chain = &c, .history_end = 1024, .prompt_tokens = 1024, .kv_tokens = 1024};
        t.points = {{.position = kBlock, .kind = PointKind::generation_end}};
        auto blk_buf = store.allocate(kBlockBytes);
        auto pt_buf = store.allocate(kCompactPointBytes);
        REQUIRE(blk_buf.has_value());
        if (!(blk_buf)) {
            std::abort();
        }
        REQUIRE(pt_buf.has_value());
        if (!(pt_buf)) {
            std::abort();
        }
        for (std::size_t i = 0; i < blk_buf->span().size(); ++i) {
            blk_buf->span()[i] = static_cast<std::byte>((i * 13 + 7) & 0xff);
        }
        for (std::size_t i = 0; i < pt_buf->span().size(); ++i) {
            pt_buf->span()[i] = static_cast<std::byte>((i * 29 + 3) & 0xff);
        }
        const std::vector<std::byte> want_blk(blk_buf->span().begin(), blk_buf->span().end());
        const std::vector<std::byte> want_pt(pt_buf->span().begin(), pt_buf->span().end());
        t.objects.push_back({.kind = ObjectKind::block, .position = kBlock, .payload = std::move(*blk_buf)});
        t.objects.push_back({.kind = ObjectKind::point, .position = kBlock, .payload = std::move(*pt_buf)});
        store.commit(std::move(t));

        // Evict from host immediately; generation_end (rank 1 unrestored_frontier) must spill cleanly!
        store.set_host_capacity(0);
        tier->wait_idle();

        const SsdStats st = tier->stats();
        CHECK(st.staging_bytes == 0);
        CHECK(st.peak_staging_bytes <= 8ULL * 1024 * 1024);
        CHECK(st.skipped_staging_full == 0);
        CHECK(store.stats().used_bytes[0] == 0);
        CHECK(
            amiom::prompt_cache::test::must_opt(store.object(ObjectKind::block, c.at(kBlock))).object.tiers ==
            tier_bit(Tier::ssd));
        CHECK(
            amiom::prompt_cache::test::must_opt(store.object(ObjectKind::point, c.at(kBlock))).object.tiers ==
            tier_bit(Tier::ssd));

        store.set_host_capacity(16ULL * 1024 * 1024);
        Match m = store.lookup(c, {.max_position = kBlock});
        REQUIRE(m.tier == Tier::ssd);
        REQUIRE(m.hold.objects().size() == 2);
        Fetched fetched;
        tier->fetch(m.hold, fetched.fn());
        REQUIRE(fetched.done);
        CHECK(fetched.result.failed.empty());
        CHECK(fetched.result.loaded.size() == 2);
        CHECK(std::equal(want_blk.begin(), want_blk.end(), m.hold.objects()[0].host->span().begin()));
        CHECK(std::equal(want_pt.begin(), want_pt.end(), m.hold.objects()[1].host->span().begin()));
        CHECK(warnings.size() == 0);
    }
}

TEST_CASE("SsdTier respects min_free_pct with foreign-first and GDSF SSD eviction, and throttles write_bytes_per_s") {
    constexpr std::int32_t kBlock = 512;
    const Key ns =
        namespace_key({.files = {{"m", "00"}}, .host_form = "compact", .kv_format = 2, .block_tokens = kBlock});

    SUBCASE(
        "min_free_pct deletes foreign namespaces first, evicts own ssd objects in GDSF+rank order, and skips when "
        "full") {
        TempDir tmp;
        Clock clock;
        Warnings warnings;
        const fs::path foreign_dir = tmp.path / std::string(32, 'a') / "blocks";
        fs::create_directories(foreign_dir);
        const std::string fdata(std::size_t{16} * 1024, 'x');
        std::ofstream(foreign_dir / "f1") << fdata;
        std::ofstream(foreign_dir / "f2") << fdata;

        GdsfConfig gcfg;
        gcfg.base.min_tokens = 1024;
        Store store(
            ns,
            {.host_bytes = 16ULL * 1024 * 1024, .block_tokens = kBlock, .now = clock.fn(), .sweeper = false},
            std::make_unique<GdsfRetentionPolicy>(gcfg));

        constexpr std::uint64_t kFsTotal = 160ULL * 1024;
        std::atomic<bool> force_full{false};
        SsdConfig scfg;
        scfg.dirs.push_back({.path = tmp.path, .max_bytes = 1024ULL * 1024});
        scfg.write_bytes_per_s = 1e12;
        scfg.min_free_pct = 10.0;  // 16 KiB margin -> max 144 KiB on disk
        scfg.limit_refresh_s = 0;
        scfg.tick_s = 0.01;
        scfg.warn = warnings.fn();
        scfg.now = clock.fn();
        scfg.space = [&](const fs::path& p) {
            if (force_full.load()) {
                // 512 KiB avail on 10 MiB disk -> 1 MiB margin > used + avail -> limit == 0.
                return FsSpace{.avail = 512ULL * 1024, .total = 10ULL * 1024 * 1024};
            }
            std::uint64_t on_disk = 0;
            std::error_code ec;
            for (const auto& entry : fs::recursive_directory_iterator(p, ec)) {
                std::error_code ec2;
                if (entry.is_regular_file(ec2) && entry.path().extension() != ".ent") {
                    on_disk += entry.file_size(ec2);
                }
            }
            return FsSpace{.avail = kFsTotal > on_disk ? kFsTotal - on_disk : 0, .total = kFsTotal};
        };

        PreadReader reader;
        auto tier = std::make_unique<SsdTier>(store, scfg, reader);
        CHECK(tier->stats().dirs[0].foreign == 32 * 1024);
        CHECK(tier->stats().dirs[0].limit == 144 * 1024);

        // Each object file: 4 KiB header + 28 KiB payload = 32 KiB on disk.
        // 144 KiB limit fits 4 own 32 KiB files (128 KiB) once foreign 32 KiB is deleted!
        constexpr std::uint64_t kPay = 28ULL * 1024;
        auto commit_blk = [&](const std::string& id, const Chain& c, Ttl ttl) {
            Turn t{.id = id, .chain = &c, .history_end = 1024, .prompt_tokens = 1024, .kv_tokens = 1024, .ttl = ttl};
            auto b = store.allocate(kPay);
            REQUIRE(b.has_value());
            if (!(b)) {
                std::abort();
            }
            t.objects.push_back({.kind = ObjectKind::block, .position = kBlock, .payload = std::move(*b)});
            store.commit(std::move(t));
            tier->wait_idle();
        };

        const Chain c_explicit(ns, ids(1024, 1000));
        const Chain c_hot(ns, ids(1024, 2000));
        const Chain c_cold1(ns, ids(1024, 3000));
        const Chain c_cold2(ns, ids(1024, 4000));
        const Chain c_new(ns, ids(1024, 5000));

        commit_blk("explicit", c_explicit, {.mode = Ttl::never});  // Rank 5
        commit_blk("hot", c_hot, {.mode = Ttl::inherit});          // will be touched (freq=5)
        for (int i = 0; i < 4; ++i) {
            (void)store.lookup(c_hot, {.max_position = kBlock, .touch = true, .hold = false});
        }
        commit_blk("cold1", c_cold1, {.mode = Ttl::inherit});  // Rank 3, freq=1 (lowest GDSF)
        commit_blk("cold2", c_cold2, {.mode = Ttl::inherit});  // Rank 3, freq=1 -> deletes first foreign file
        CHECK(files_under(foreign_dir).size() == 1);
        CHECK(tier->stats().dirs[0].used + tier->stats().dirs[0].foreign <= 144 * 1024);

        // Fifth 32 KiB file exceeds 144 KiB: deletes remaining foreign file FIRST, then evicts cold1/cold2 before
        // hot/explicit!
        commit_blk("new", c_new, {.mode = Ttl::inherit});
        CHECK(files_under(foreign_dir).empty());
        CHECK(tier->stats().dirs[0].used <= 144 * 1024);
        CHECK(
            (amiom::prompt_cache::test::must_opt(store.object(ObjectKind::block, c_explicit.at(kBlock))).object.tiers &
             tier_bit(Tier::ssd)) != 0);
        CHECK(
            (amiom::prompt_cache::test::must_opt(store.object(ObjectKind::block, c_hot.at(kBlock))).object.tiers &
             tier_bit(Tier::ssd)) != 0);
        const bool cold1_on_ssd =
            (amiom::prompt_cache::test::must_opt(store.object(ObjectKind::block, c_cold1.at(kBlock))).object.tiers &
             tier_bit(Tier::ssd)) != 0;
        const bool cold2_on_ssd =
            (amiom::prompt_cache::test::must_opt(store.object(ObjectKind::block, c_cold2.at(kBlock))).object.tiers &
             tier_bit(Tier::ssd)) != 0;
        CHECK_FALSE((cold1_on_ssd && cold2_on_ssd));  // at least one cold block was evicted

        // Now force avail below min_free_pct (limit == 0): new write must be skipped without breaching min_free_pct.
        force_full.store(true);
        const Chain c_skip(ns, ids(1024, 6000));
        commit_blk("skip", c_skip, {.mode = Ttl::inherit});
        CHECK(tier->stats().skipped_full >= 1);
        CHECK(
            (amiom::prompt_cache::test::must_opt(store.object(ObjectKind::block, c_skip.at(kBlock))).object.tiers &
             tier_bit(Tier::ssd)) == 0);
    }

    SUBCASE("steady-state writes are throttled to write_bytes_per_s") {
        TempDir tmp;
        Clock clock;
        Warnings warnings;
        GdsfConfig gcfg;
        gcfg.base.min_tokens = 1024;
        Store store(
            ns,
            {.host_bytes = 8ULL * 1024 * 1024, .block_tokens = kBlock, .now = clock.fn(), .sweeper = false},
            std::make_unique<GdsfRetentionPolicy>(gcfg));

        SsdConfig scfg;
        scfg.dirs.push_back({.path = tmp.path, .max_bytes = 8ULL * 1024 * 1024});
        scfg.write_bytes_per_s = 512.0 * 1024.0;  // 512 KiB/s
        scfg.tick_s = 0.005;
        scfg.space = [](const fs::path&) { return FsSpace{.avail = 1ULL << 40, .total = 2ULL << 40}; };
        scfg.warn = warnings.fn();
        scfg.now = clock.fn();

        PreadReader reader;
        auto tier = std::make_unique<SsdTier>(store, scfg, reader);

        const Chain c(ns, ids(4 * kBlock, 7000));
        Turn t{
            .id = "throttled",
            .chain = &c,
            .history_end = 4 * kBlock,
            .prompt_tokens = 4 * kBlock,
            .kv_tokens = 4 * kBlock};
        for (int i = 1; i <= 4; ++i) {
            auto b = store.allocate(std::size_t{28} * 1024);  // 4 KiB header + 28 KiB payload = 32 KiB file
            REQUIRE(b.has_value());
            if (!(b)) {
                std::abort();
            }
            t.objects.push_back({.kind = ObjectKind::block, .position = i * kBlock, .payload = std::move(*b)});
        }
        const auto t0 = std::chrono::steady_clock::now();
        store.commit(std::move(t));
        tier->wait_idle();
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        // 3 inter-block throttle gaps of 32 KiB at 512 KiB/s = 0.1875 s.
        CHECK(elapsed >= 0.15);
        CHECK(elapsed < 3.0);
        CHECK(tier->stats().dirs[0].objects == 4);
    }
}

TEST_CASE(
    "restart persistence preserves kv_format=2 payloads, extended PointKinds, below[] DAG, reuse counts, and rejects "
    "corruption") {
    constexpr std::int32_t kBlock = 512;
    const CompactFormatSpec spec = compact_format_spec_v2();
    const std::uint64_t kBlockBytes = plan_canonical_block(spec, 0, kBlock).total_bytes;
    const std::uint64_t kCompactPointBytes = restore_point_bytes(spec, 1024, false);
    REQUIRE(kBlockBytes == 455680);

    // 1. Direct ssd_format entry_format_version=2 codec & corruption checks (0 B disk).
    CHECK(ssd::format_version == 1);
    CHECK(ssd::entry_format_version == 2);
    {
        Entry e;
        e.id = "fmt-v2";
        e.group = "g";
        e.tokens = {1, 2, 3, 4};
        e.prompt_tokens = 4;
        e.kv_tokens = 4;
        e.created = 100.0;
        e.last_used = 120.0;
        e.points = {
            {.position = 1, .kind = PointKind::head, .turn = 0},
            {.position = 2, .kind = PointKind::pre_answer, .turn = 0},
            {.position = 3, .kind = PointKind::fork, .turn = 0},
        };
        e.below_links = {
            {.parent = {.lo = 11, .hi = 22},
             .child = {.lo = 33, .hi = 44},
             .parent_position = 1,
             .child_position = 3,
             .parent_kind = PointKind::head},
        };
        e.object_reuse = {
            {.kind = ObjectKind::block, .key = {.lo = 55, .hi = 66}, .use_count = 7, .restored_count = 3},
            {.kind = ObjectKind::point, .key = {.lo = 77, .hi = 88}, .use_count = 5, .restored_count = 2},
        };
        const std::vector<std::byte> enc = ssd::encode_entry(e);
        const auto dec = ssd::decode_entry(enc);
        REQUIRE(dec.has_value());
        if (!(dec)) {
            std::abort();
        }
        CHECK(dec->below_links == e.below_links);
        CHECK(dec->object_reuse == e.object_reuse);

        // Corrupt checksum / body byte -> rejected.
        std::vector<std::byte> bad = enc;
        bad[bad.size() / 2] ^= std::byte{0x01};
        CHECK_FALSE(ssd::decode_entry(bad).has_value());

        // Truncated -> rejected.
        CHECK_FALSE(ssd::decode_entry(std::span<const std::byte>(enc).first(enc.size() - 5)).has_value());
    }

    // 2. Full restart persistence with kv_format=2 payloads, head/pre_answer/fork, below[] DAG, and reuse counts.
    TempDir tmp;
    Clock clock;
    Warnings warnings;
    const Key ns =
        namespace_key({.files = {{"m", "00"}}, .host_form = "compact", .kv_format = 2, .block_tokens = kBlock});
    const auto shared_prefix = ids(1024, 100);
    const Chain c_parent(ns, shared_prefix);
    const Chain c_child(ns, concat(shared_prefix, ids(512, 9000)));

    std::vector<std::byte> want_blk1, want_blk2, want_fork_pt;
    const Key head_key = c_parent.at(512);
    const Key pre_answer_key = c_parent.at(768);
    const Key fork_key = c_parent.at(1024);
    const Key child_key = c_child.at(1536);

    {
        GdsfConfig gcfg;
        gcfg.base.min_tokens = 1024;
        Store store(
            ns,
            {.host_bytes = 32ULL * 1024 * 1024, .block_tokens = kBlock, .now = clock.fn(), .sweeper = false},
            std::make_unique<GdsfRetentionPolicy>(gcfg));

        SsdConfig scfg;
        scfg.dirs.push_back({.path = tmp.path, .max_bytes = 64ULL * 1024 * 1024});
        scfg.persist = true;
        scfg.write_bytes_per_s = 1e12;
        scfg.tick_s = 0.01;
        scfg.space = [](const fs::path&) { return FsSpace{.avail = 1ULL << 40, .total = 2ULL << 40}; };
        scfg.warn = warnings.fn();
        scfg.now = clock.fn();

        PreadReader reader;
        SsdTier tier(store, scfg, reader);

        // Build valid compact_codec Restore Point payload at position 1024 (with_dspark_taps = false).
        const std::size_t swa_bytes = static_cast<std::size_t>(spec.swa_layers) *
                                      static_cast<std::size_t>(spec.swa_positions) *
                                      static_cast<std::size_t>(spec.swa_row_bytes);
        std::vector<std::byte> swa(swa_bytes);
        for (std::size_t i = 0; i < swa.size(); ++i) {
            swa[i] = static_cast<std::byte>((i * 37 + 11) & 0xff);
        }
        auto fork_buf = store.allocate(kCompactPointBytes);
        REQUIRE(fork_buf.has_value());
        if (!(fork_buf)) {
            std::abort();
        }
        CompactRestorePointView pt_view;
        pt_view.kv_format = 2;
        pt_view.position = 1024;
        pt_view.swa = swa;
        pt_view.engram = {.next_pos = 1024, .tail = {1121, 1122, 1123}, .tail_len = 3};
        encode_restore_point(spec, pt_view, fork_buf->span());
        want_fork_pt.assign(fork_buf->span().begin(), fork_buf->span().end());

        auto b1 = store.allocate(kBlockBytes);
        auto b2 = store.allocate(kBlockBytes);
        auto head_buf = store.allocate(4096);
        auto pa_buf = store.allocate(4096);
        REQUIRE(b1.has_value());
        if (!(b1)) {
            std::abort();
        }
        REQUIRE(b2.has_value());
        if (!(b2)) {
            std::abort();
        }
        REQUIRE(head_buf.has_value());
        if (!(head_buf)) {
            std::abort();
        }
        REQUIRE(pa_buf.has_value());
        if (!(pa_buf)) {
            std::abort();
        }
        for (std::size_t i = 0; i < kBlockBytes; ++i) {
            b1->span()[i] = static_cast<std::byte>((i * 17 + 1) & 0xff);
            b2->span()[i] = static_cast<std::byte>((i * 23 + 2) & 0xff);
        }
        want_blk1.assign(b1->span().begin(), b1->span().end());
        want_blk2.assign(b2->span().begin(), b2->span().end());

        Turn tp{.id = "parent", .chain = &c_parent, .history_end = 1024, .prompt_tokens = 1024, .kv_tokens = 1024};
        tp.points = {
            {.position = 512, .kind = PointKind::head},
            {.position = 768, .kind = PointKind::pre_answer},
            {.position = 1024, .kind = PointKind::fork},
        };
        tp.objects.push_back({.kind = ObjectKind::block, .position = 512, .payload = std::move(*b1)});
        tp.objects.push_back({.kind = ObjectKind::block, .position = 1024, .payload = std::move(*b2)});
        tp.objects.push_back({.kind = ObjectKind::point, .position = 512, .payload = std::move(*head_buf)});
        tp.objects.push_back({.kind = ObjectKind::point, .position = 768, .payload = std::move(*pa_buf)});
        tp.objects.push_back({.kind = ObjectKind::point, .position = 1024, .payload = std::move(*fork_buf)});
        REQUIRE(store.commit(std::move(tp)).id == "parent");

        // Child entry shares prefix WITHOUT setting Turn::parent, proving persisted below[] DAG links survive restart.
        auto child_buf = store.allocate(4096);
        REQUIRE(child_buf.has_value());
        if (!(child_buf)) {
            std::abort();
        }
        Turn tc{.id = "child", .chain = &c_child, .history_end = 1536, .prompt_tokens = 1536, .kv_tokens = 1536};
        tc.points = {{.position = 1536, .kind = PointKind::generation_end}};
        tc.objects.push_back({.kind = ObjectKind::point, .position = 1536, .payload = std::move(*child_buf)});
        REQUIRE(store.commit(std::move(tc)).id == "child");

        // Touch lookups twice so reuse counts are bumped (use_count == 3, restored_count == 2).
        for (int i = 0; i < 2; ++i) {
            const Match m = store.lookup(c_parent, {.max_position = 1024, .touch = true, .hold = false});
            REQUIRE(m.cached_tokens == 1024);
        }
        REQUIRE(store.is_dag_protected(head_key));
        REQUIRE(store.is_dag_protected(pre_answer_key));
        REQUIRE(store.is_dag_protected(fork_key));

        tier.flush();
        CHECK(warnings.size() == 0);
    }

    // Recreate Store + SsdTier (persist = true) and verify everything survived restart.
    {
        GdsfConfig gcfg;
        gcfg.base.min_tokens = 1024;
        Store store(
            ns,
            {.host_bytes = 32ULL * 1024 * 1024, .block_tokens = kBlock, .now = clock.fn(), .sweeper = false},
            std::make_unique<GdsfRetentionPolicy>(gcfg));

        SsdConfig scfg;
        scfg.dirs.push_back({.path = tmp.path, .max_bytes = 64ULL * 1024 * 1024});
        scfg.persist = true;
        scfg.write_bytes_per_s = 1e12;
        scfg.tick_s = 0.01;
        scfg.space = [](const fs::path&) { return FsSpace{.avail = 1ULL << 40, .total = 2ULL << 40}; };
        scfg.warn = warnings.fn();
        scfg.now = clock.fn();

        PreadReader reader;
        SsdTier tier(store, scfg, reader);

        const auto ep = store.entry("parent");
        REQUIRE(ep.has_value());
        if (!(ep)) {
            std::abort();
        }
        REQUIRE(ep->entry.points.size() == 3);
        CHECK(ep->entry.points[0].kind == PointKind::head);
        CHECK(ep->entry.points[1].kind == PointKind::pre_answer);
        CHECK(ep->entry.points[2].kind == PointKind::fork);

        // Intact below[] DAG protection across restart (even before any fetch/attach sets has_ids).
        CHECK(store.is_dag_protected(head_key));
        CHECK(store.is_dag_protected(pre_answer_key));
        CHECK(store.is_dag_protected(fork_key));
        const auto fork_dag = store.point_dag(fork_key);
        REQUIRE(fork_dag.has_value());
        if (!(fork_dag)) {
            std::abort();
        }
        CHECK(fork_dag->dag_protected);
        CHECK(std::find(fork_dag->below.begin(), fork_dag->below.end(), child_key) != fork_dag->below.end());

        // Intact reuse counts across restart.
        const auto blk1_meta = store.object(ObjectKind::block, c_parent.at(512));
        const auto fork_meta = store.object(ObjectKind::point, fork_key);
        REQUIRE(blk1_meta.has_value());
        if (!(blk1_meta)) {
            std::abort();
        }
        REQUIRE(fork_meta.has_value());
        if (!(fork_meta)) {
            std::abort();
        }
        CHECK(blk1_meta->use_count == 3);
        CHECK(blk1_meta->restored_count == 2);
        CHECK(fork_meta->use_count == 3);
        CHECK(fork_meta->restored_count == 2);

        // Bit-identical fetch of kv_format=2 blocks and compact Restore Point.
        Match m = store.lookup(c_parent, {.max_position = 1024});
        REQUIRE(m.tier == Tier::ssd);
        REQUIRE(m.cached_tokens == 1024);
        REQUIRE(m.hold.objects().size() == 3);
        Fetched fetched;
        tier.fetch(m.hold, fetched.fn());
        REQUIRE(fetched.done);
        CHECK(fetched.result.failed.empty());
        CHECK(fetched.result.loaded.size() == 3);
        CHECK(std::equal(want_blk1.begin(), want_blk1.end(), m.hold.objects()[0].host->span().begin()));
        CHECK(std::equal(want_blk2.begin(), want_blk2.end(), m.hold.objects()[1].host->span().begin()));
        CHECK(std::equal(want_fork_pt.begin(), want_fork_pt.end(), m.hold.objects()[2].host->span().begin()));

        const auto decoded_pt = decode_restore_point(spec, m.hold.objects()[2].host->span());
        REQUIRE(decoded_pt.has_value());
        if (!(decoded_pt)) {
            std::abort();
        }
        CHECK(decoded_pt->position == 1024);
        CHECK(decoded_pt->engram.next_pos == 1024);
        CHECK(decoded_pt->engram.tail_len == 3);
    }

    // 3. Corruption rejection of .ent, .blk, and .pt files on restart/fetch.
    const auto flip_byte = [](const fs::path& p, std::size_t off) {
        std::fstream io(p, std::ios::binary | std::ios::in | std::ios::out);
        REQUIRE(io.good());
        io.seekg(static_cast<std::streamoff>(off));
        char c = 0;
        io.read(&c, 1);
        c ^= 0x5a;
        io.seekp(static_cast<std::streamoff>(off));
        io.write(&c, 1);
        io.flush();
    };
    const fs::path base = tmp.path / ns.hex();
    const fs::path child_ent = base / "entries" / ssd::entry_name("child");
    const fs::path blk1_path =
        base / "blocks" /
        ssd::object_name(
            {.kind = ObjectKind::block, .key = c_parent.at(512), .position = 512, .payload_bytes = kBlockBytes});
    const fs::path pt_path =
        base / "points" /
        ssd::object_name(
            {.kind = ObjectKind::point, .key = fork_key, .position = 1024, .payload_bytes = kCompactPointBytes});
    REQUIRE(fs::exists(child_ent));
    REQUIRE(fs::exists(blk1_path));
    REQUIRE(fs::exists(pt_path));
    flip_byte(child_ent, 16);
    flip_byte(blk1_path, 4096 + 128);  // payload byte -> checksum mismatch
    flip_byte(pt_path, 4096 + 128);    // payload byte -> checksum mismatch

    {
        Warnings cw;
        GdsfConfig gcfg;
        gcfg.base.min_tokens = 1024;
        Store store(
            ns,
            {.host_bytes = 32ULL * 1024 * 1024, .block_tokens = kBlock, .now = clock.fn(), .sweeper = false},
            std::make_unique<GdsfRetentionPolicy>(gcfg));

        SsdConfig scfg;
        scfg.dirs.push_back({.path = tmp.path, .max_bytes = 64ULL * 1024 * 1024});
        scfg.persist = true;
        scfg.write_bytes_per_s = 1e12;
        scfg.tick_s = 0.01;
        scfg.space = [](const fs::path&) { return FsSpace{.avail = 1ULL << 40, .total = 2ULL << 40}; };
        scfg.warn = cw.fn();
        scfg.now = clock.fn();

        PreadReader reader;
        SsdTier tier(store, scfg, reader);

        // Corrupt child .ent was rejected & removed; intact parent .ent loaded.
        CHECK(cw.count("prompt_cache_entry_corrupt") == 1);
        CHECK_FALSE(store.entry("child").has_value());
        CHECK(store.entry("parent").has_value());
        CHECK_FALSE(fs::exists(child_ent));

        // Corrupt .blk and .pt are rejected during fetch with FetchFailure::corrupt and deleted.
        Match m = store.lookup(c_parent, {.max_position = 1024});
        REQUIRE(m.hold.objects().size() == 3);
        Fetched fetched;
        tier.fetch(m.hold, fetched.fn());
        REQUIRE(fetched.done);
        CHECK(fetched.result.loaded == std::vector<std::size_t>{1});  // blk2 intact
        REQUIRE(fetched.result.failed.size() == 2);                   // blk1 and fork_pt corrupt
        for (const auto& [idx, cause] : fetched.result.failed) {
            CHECK(cause == FetchFailure::corrupt);
        }
        CHECK(tier.stats().corrupt == 2);
        CHECK_FALSE(fs::exists(blk1_path));
        CHECK_FALSE(fs::exists(pt_path));
    }
}

TEST_CASE("SsdTier::flush() does not resurrect removed Entries or clobber concurrent Entry updates") {
    constexpr std::int32_t kBlock = 8;
    constexpr int kRounds = 4;
    constexpr int kPerRound = 12;
    const Key ns =
        namespace_key({.files = {{"m", "00"}}, .host_form = "compact", .kv_format = 2, .block_tokens = kBlock});
    TempDir tmp;
    Clock clock;
    Warnings warnings;

    std::vector<std::string> removed_ids;
    std::vector<std::pair<std::string, double>> kept_expected_ttl;
    {
        GdsfConfig gcfg;
        gcfg.base.min_tokens = kBlock;
        Store store(
            ns,
            {.host_bytes = 4ULL * 1024 * 1024, .block_tokens = kBlock, .now = clock.fn(), .sweeper = false},
            std::make_unique<GdsfRetentionPolicy>(gcfg));

        SsdConfig scfg;
        scfg.dirs.push_back({.path = tmp.path, .max_bytes = 16ULL * 1024 * 1024});
        scfg.persist = true;
        scfg.write_bytes_per_s = 1e12;
        scfg.tick_s = 0.005;
        scfg.space = [](const fs::path&) { return FsSpace{.avail = 1ULL << 40, .total = 2ULL << 40}; };
        scfg.warn = warnings.fn();
        scfg.now = clock.fn();

        PreadReader reader;
        SsdTier tier(store, scfg, reader);

        for (int r = 0; r < kRounds; ++r) {
            std::vector<std::string> round_ids;
            for (int i = 0; i < kPerRound; ++i) {
                const std::string id = "r" + std::to_string(r) + "-e" + std::to_string(i);
                const Chain c(ns, ids(32, 100000 + r * 10000 + i * 100));
                Turn t{.id = id, .chain = &c, .history_end = 32, .prompt_tokens = 32, .kv_tokens = 32};
                // i % 3 == 1 gets a short TTL so sweep() removes it concurrently; others get a long TTL.
                t.ttl = {.mode = Ttl::fixed, .seconds = (i % 3 == 1) ? 10.0 : 5000.0};
                REQUIRE(store.commit(std::move(t)).id == id);
                round_ids.push_back(id);
            }
            tier.flush();

            std::atomic<bool> stop_flush{false};
            std::thread flusher([&] {
                while (!stop_flush.load(std::memory_order_relaxed)) {
                    tier.flush();
                }
            });

            clock.t += 20.0;
            store.sweep();
            const double final_ttl = 6000.0 + static_cast<double>(r);
            for (int i = 0; i < kPerRound; ++i) {
                const std::string& id = round_ids[static_cast<std::size_t>(i)];
                if (i % 3 == 0) {
                    REQUIRE(store.remove(id) == Status::ok);
                    removed_ids.push_back(id);
                } else if (i % 3 == 1) {
                    removed_ids.push_back(id);
                } else {
                    REQUIRE(store.set_ttl(id, {.mode = Ttl::fixed, .seconds = final_ttl}) == Status::ok);
                    kept_expected_ttl.emplace_back(id, final_ttl);
                }
            }
            stop_flush.store(true, std::memory_order_relaxed);
            flusher.join();
            tier.wait_idle();
        }
    }

    // Restart with persist = true: no removed Entry may be resurrected, and every surviving Entry must have its
    // latest updated TTL on disk.
    GdsfConfig gcfg;
    gcfg.base.min_tokens = kBlock;
    Store restored(
        ns,
        {.host_bytes = 4ULL * 1024 * 1024, .block_tokens = kBlock, .now = clock.fn(), .sweeper = false},
        std::make_unique<GdsfRetentionPolicy>(gcfg));

    SsdConfig scfg;
    scfg.dirs.push_back({.path = tmp.path, .max_bytes = 16ULL * 1024 * 1024});
    scfg.persist = true;
    scfg.write_bytes_per_s = 1e12;
    scfg.tick_s = 0.01;
    scfg.space = [](const fs::path&) { return FsSpace{.avail = 1ULL << 40, .total = 2ULL << 40}; };
    scfg.warn = warnings.fn();
    scfg.now = clock.fn();

    PreadReader reader;
    SsdTier tier(restored, scfg, reader);

    const fs::path ent_dir = tmp.path / ns.hex() / "entries";
    for (const std::string& id : removed_ids) {
        CAPTURE(id);
        CHECK_FALSE(restored.entry(id).has_value());
        CHECK_FALSE(fs::exists(ent_dir / ssd::entry_name(id)));
    }
    for (const auto& [id, want_ttl] : kept_expected_ttl) {
        CAPTURE(id);
        const auto ei = restored.entry(id);
        REQUIRE(ei.has_value());
        if (!(ei)) {
            std::abort();
        }
        CHECK(ei->entry.ttl.mode == Ttl::fixed);
        CHECK(ei->entry.ttl.seconds == doctest::Approx(want_ttl));
    }
    CHECK(warnings.size() == 0);
}
