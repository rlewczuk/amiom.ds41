// SPDX-License-Identifier: Apache-2.0

#include <map>
#include <random>
#include <stdexcept>

#include "amiom/prompt_cache/retention.hpp"
#include "support.hpp"

using namespace amiom::prompt_cache;
using namespace amiom::prompt_cache::test;

namespace {

struct Recorder : TierHooks {
    std::vector<ObjectRef> evicted, drops;
    std::vector<std::string> removed;
    int stored_count = 0, changed = 0;
    void stored(const ObjectFacts&, const Payload&) override { ++stored_count; }
    bool evicting_host(const ObjectFacts& f, const Payload&) override {
        evicted.push_back(f.object);
        evicted.back().host.reset();  // keeping the Payload would keep its bytes charged
        return false;
    }
    void dropped(const ObjectRef& o) override { drops.push_back(o); }
    void entry_changed(const Entry&) override { ++changed; }
    void entry_removed(std::string_view id) override { removed.emplace_back(id); }
};

bool same(const ObjectRef& a, const ObjectRef& b) { return a.kind == b.kind && a.key == b.key; }

}  // namespace

TEST_CASE("hold: a held object is never evicted; allocate fails while held and live Buffers fill the pool") {
    Clock clock;
    Store s(test_ns(), config(clock, 10 * charge));
    const Chain c(test_ns(), ids(40));
    save(s, c, "a", {32});  // 5 Blocks and a point
    std::optional<Match> m = s.lookup(c, {.max_position = 32});
    REQUIRE(m->cached_tokens == 32);
    REQUIRE(m->hold.objects().size() == 5);  // Blocks 1..4 and the point: Block 5 is free
    std::vector<Buffer> live;
    live.reserve(5);
    for (int i = 0; i < 5; ++i) {
        live.push_back(buffer(s));  // the last one evicts Block 5
    }
    CHECK_FALSE(s.object(ObjectKind::block, c.at(40)));
    CHECK_FALSE(s.allocate(1).has_value());
    CHECK(s.stats().used_bytes[0] == 10 * charge);

    s.set_host_capacity(2 * charge);
    CHECK(s.objects(Tier::host).size() == 5);  // nothing held went
    s.set_host_capacity(10 * charge);
    CHECK_FALSE(s.allocate(1).has_value());

    m.reset();
    CHECK(s.allocate(1).has_value());
    CHECK(s.stats().used_bytes[0] <= 10 * charge);
    CHECK(s.objects(Tier::host).size() == 4);
}

TEST_CASE("eviction: a pool of 40 objects filled with 200 over 5 chains evicts LRU, deeper first") {
    Clock clock;
    const std::uint64_t capacity = 40 * charge;
    Store s(test_ns(), config(clock, capacity));
    Recorder hooks;
    s.set_hooks(&hooks);
    std::vector<Chain> chains;
    chains.reserve(5);
    for (int i = 0; i < 5; ++i) {
        chains.emplace_back(test_ns(), ids(4 * 72, 100000 * (i + 1)));
    }
    std::mt19937 rng(7);
    std::int64_t evictions = 0;
    std::uint64_t evicted_bytes = 0;

    const auto checked_allocate = [&] {
        std::vector<ObjectSummary> before = s.objects(Tier::host);
        for (ObjectSummary& o : before) {
            o.object.host.reset();  // a kept Payload would keep its bytes
        }
        // The listing is the eviction order: ascending last_used, then deeper first, a point before its Block.
        for (std::size_t i = 1; i < before.size(); ++i) {
            const auto &a = before[i - 1], &b = before[i];
            const bool ordered = a.last_used < b.last_used ||
                                 (a.last_used == b.last_used &&
                                  (a.object.position > b.object.position ||
                                   (a.object.position == b.object.position && a.object.kind == ObjectKind::point)));
            REQUIRE(ordered);
        }
        hooks.evicted.clear();
        Buffer b = buffer(s);
        REQUIRE(hooks.evicted.size() <= before.size());
        for (std::size_t i = 0; i < hooks.evicted.size(); ++i) {
            REQUIRE(same(hooks.evicted[i], before[i].object));
        }
        evictions += static_cast<std::int64_t>(hooks.evicted.size());
        for (const ObjectRef& o : hooks.evicted) {
            evicted_bytes += o.bytes;
        }
        REQUIRE(s.stats().used_bytes[0] <= capacity);
        return b;
    };

    int objects = 0;
    for (int round = 0; round < 4; ++round) {
        for (int i = 0; i < 5; ++i) {
            clock.t += 1;
            const Chain& c = chains[static_cast<std::size_t>(i)];
            const std::int32_t kv = (round + 1) * 72;
            Turn t{.id = "c" + std::to_string(i), .chain = &c, .prompt_tokens = kv, .kv_tokens = kv};
            for (std::int32_t p = kv - 72 + B; p <= kv; p += B) {
                t.objects.push_back({.kind = ObjectKind::block, .position = p, .payload = checked_allocate()});
            }
            t.points.push_back({.position = kv - 3, .kind = PointKind::prompt_end});
            t.objects.push_back({.kind = ObjectKind::point, .position = kv - 3, .payload = checked_allocate()});
            objects += static_cast<int>(t.objects.size());
            s.commit(std::move(t));
            REQUIRE(s.stats().used_bytes[0] <= capacity);
            clock.t += 1;
            s.lookup(chains[rng() % 5], {.hold = false});
        }
    }
    CHECK(objects == 200);
    CHECK(s.objects(Tier::host).size() <= 40);
    CHECK(s.stats().evictions == evictions);
    CHECK(s.stats().evicted_bytes == evicted_bytes);
    CHECK(evictions >= 160);
    CHECK(s.stats().evictions_by_rank == std::vector<std::int64_t>{evictions});
    // Every evicted object left the index (no lower Tier took it), and its points left their Entries.
    CHECK(hooks.drops.size() == static_cast<std::size_t>(evictions));
    for (const EntryInfo& e : s.entries()) {
        for (const auto& [tiers, bytes] : e.point_tiers) {
            CHECK(tiers == tier_bit(Tier::host));
        }
    }
    CHECK(hooks.stored_count == 200);
}

TEST_CASE("publish_pinned: atomically pins below min_tokens, survives pressure, and evicts once Hold drops") {
    Clock clock;
    const std::int32_t block_toks = 512;
    const Key ns = namespace_key({.files = {{"m", "01"}}, .host_form = "test", .block_tokens = block_toks});
    // Pool holds exactly 4 objects (4 * charge): 2 pinned (block@512 + point@512) + 2 headroom.
    Store s(
        ns,
        Config{.host_bytes = 4 * charge, .block_tokens = block_toks, .now = clock.fn(), .sweeper = false},
        std::make_unique<RetentionPolicy>(RetentionConfig{.min_tokens = 1024}));
    Recorder hooks;
    s.set_hooks(&hooks);

    const Chain c(ns, ids(1024, 1));
    // Validation rejects off-boundary, zero, or out-of-range positions.
    CHECK_THROWS_AS((void)s.publish_pinned(c, 0, {}), std::invalid_argument);
    CHECK_THROWS_AS((void)s.publish_pinned(c, 256, {}), std::invalid_argument);
    CHECK_THROWS_AS((void)s.publish_pinned(c, 1536, {}), std::invalid_argument);

    // Publish P_shared = 512 (< min_tokens = 1024): succeeds without polluting entries().
    std::vector<NewObject> objs;
    objs.push_back({.kind = ObjectKind::block, .position = 512, .payload = buffer(s)});
    objs.push_back({.kind = ObjectKind::point, .position = 512, .payload = buffer(s)});
    std::optional<Hold> hold = s.publish_pinned(c, 512, std::move(objs));
    REQUIRE_FALSE(hold->empty());
    REQUIRE(hold->objects().size() == 2u);
    CHECK(hold->objects()[0].kind == ObjectKind::block);
    CHECK(hold->objects()[0].position == 512);
    CHECK(hold->objects()[0].host != nullptr);
    CHECK(hold->tokens(0).size() == 512u);
    CHECK(hold->objects()[1].kind == ObjectKind::point);
    CHECK(hold->objects()[1].position == 512);
    CHECK(hold->objects()[1].host != nullptr);
    CHECK(hold->tokens(1).empty());
    CHECK(s.entries().empty());
    CHECK(hooks.stored_count == 2);
    REQUIRE(s.object(ObjectKind::block, c.at(512)).has_value());
    CHECK(amiom::prompt_cache::test::must_opt(s.object(ObjectKind::block, c.at(512))).pinned);
    REQUIRE(s.object(ObjectKind::point, c.at(512)).has_value());
    CHECK(amiom::prompt_cache::test::must_opt(s.object(ObjectKind::point, c.at(512))).pinned);

    // Unrelated allocations/commits fill the remaining 2 slots and try to force eviction:
    // pinned block@512 and point@512 stay resident and untouched.
    const Chain other(ns, ids(1024, 90000));
    clock.t += 1;
    std::vector<Buffer> live;
    live.push_back(buffer(s));
    live.push_back(buffer(s));
    CHECK_FALSE(s.allocate(1).has_value());  // all 4 slots occupied (2 pinned + 2 live)
    live.clear();

    // Commit an unrelated 1024-token entry with 1 block + 1 point (2 slots), then push 2 more allocations.
    {
        Turn t{.id = "other", .chain = &other, .prompt_tokens = 1024, .kv_tokens = 1024};
        t.objects.push_back({.kind = ObjectKind::block, .position = 512, .payload = buffer(s)});
        t.points.push_back({.position = 512, .kind = PointKind::prompt_end});
        t.objects.push_back({.kind = ObjectKind::point, .position = 512, .payload = buffer(s)});
        s.commit(std::move(t));
    }
    clock.t += 1;
    live.push_back(buffer(s));
    live.push_back(buffer(s));
    // Unrelated entry's objects were evicted, while pinned objects remain resident in host.
    CHECK(in_host(s, ObjectKind::block, c.at(512)));
    CHECK(in_host(s, ObjectKind::point, c.at(512)));
    CHECK_FALSE(in_host(s, ObjectKind::block, other.at(512)));
    CHECK_FALSE(in_host(s, ObjectKind::point, other.at(512)));

    // Release Hold: objects unpin and become immediately evictable.
    hold.reset();
    REQUIRE(s.object(ObjectKind::block, c.at(512)).has_value());
    CHECK_FALSE(amiom::prompt_cache::test::must_opt(s.object(ObjectKind::block, c.at(512))).pinned);
    REQUIRE(s.object(ObjectKind::point, c.at(512)).has_value());
    CHECK_FALSE(amiom::prompt_cache::test::must_opt(s.object(ObjectKind::point, c.at(512))).pinned);

    live.push_back(buffer(s));
    live.push_back(buffer(s));
    CHECK_FALSE(in_host(s, ObjectKind::block, c.at(512)));
    CHECK_FALSE(in_host(s, ObjectKind::point, c.at(512)));
}

TEST_CASE("publish_pinned: reuses already-stored prefix blocks and pins full range [B..position]") {
    Clock clock;
    Store s(test_ns(), config(clock, 16 * charge));
    const Chain c(test_ns(), ids(32, 10));

    // Publish first block at position B=8.
    std::vector<NewObject> first;
    first.push_back({.kind = ObjectKind::block, .position = B, .payload = buffer(s)});
    first.push_back({.kind = ObjectKind::point, .position = B, .payload = buffer(s)});
    Hold h1 = s.publish_pinned(c, B, std::move(first));
    REQUIRE(h1.objects().size() == 2u);

    // Publish at position 2*B=16 passing only missing block@16 and point@16; block@8 is reused.
    std::vector<NewObject> second;
    second.push_back({.kind = ObjectKind::block, .position = 2 * B, .payload = buffer(s)});
    second.push_back({.kind = ObjectKind::point, .position = 2 * B, .payload = buffer(s)});
    Hold h2 = s.publish_pinned(c, 2 * B, std::move(second));
    REQUIRE(h2.objects().size() == 3u);
    CHECK(h2.objects()[0].kind == ObjectKind::block);
    CHECK(h2.objects()[0].position == B);
    CHECK(std::ranges::equal(h2.tokens(0), c.tokens().subspan(0, B)));
    CHECK(h2.objects()[1].kind == ObjectKind::block);
    CHECK(h2.objects()[1].position == 2 * B);
    CHECK(std::ranges::equal(h2.tokens(1), c.tokens().subspan(B, B)));
    CHECK(h2.objects()[2].kind == ObjectKind::point);
    CHECK(h2.objects()[2].position == 2 * B);
    CHECK(h2.tokens(2).empty());

    // Dropping h1 leaves block@8 still pinned by h2.
    h1 = Hold{};
    REQUIRE(s.object(ObjectKind::block, c.at(B)).has_value());
    CHECK(amiom::prompt_cache::test::must_opt(s.object(ObjectKind::block, c.at(B))).pinned);
    h2 = Hold{};
    CHECK_FALSE(amiom::prompt_cache::test::must_opt(s.object(ObjectKind::block, c.at(B))).pinned);
}

TEST_CASE("publish_pinned: rejects SSD-only records without host payload and leaves zero orphans on incomplete chain") {
    Clock clock;
    Store s(test_ns(), config(clock, 16 * charge));
    Recorder hooks;
    s.set_hooks(&hooks);

    const Chain c(test_ns(), ids(32, 200));
    // Insert an SSD-only block@B with no host payload.
    s.insert_lower(Tier::ssd, ObjectKind::block, c.at(B), B, 1, clock.t);
    REQUIRE(s.object(ObjectKind::block, c.at(B)).has_value());
    CHECK(amiom::prompt_cache::test::must_opt(s.object(ObjectKind::block, c.at(B))).object.host == nullptr);

    // Passing only point@B must fail (SSD-only block has no host payload) and must not insert point@B.
    {
        std::vector<NewObject> objs;
        objs.push_back({.kind = ObjectKind::point, .position = B, .payload = buffer(s)});
        const Hold h = s.publish_pinned(c, B, std::move(objs));
        CHECK(h.empty());
        CHECK_FALSE(s.object(ObjectKind::point, c.at(B)).has_value());
        CHECK(hooks.stored_count == 0);
    }

    // Supplying a host payload for the SSD-only block@B alongside point@B upgrades it and succeeds.
    {
        std::vector<NewObject> objs;
        objs.push_back({.kind = ObjectKind::block, .position = B, .payload = buffer(s)});
        objs.push_back({.kind = ObjectKind::point, .position = B, .payload = buffer(s)});
        const Hold h = s.publish_pinned(c, B, std::move(objs));
        REQUIRE_FALSE(h.empty());
        REQUIRE(h.objects().size() == 2u);
        CHECK(h.objects()[0].host != nullptr);
        CHECK(h.objects()[1].host != nullptr);
        CHECK(in_host(s, ObjectKind::block, c.at(B)));
        CHECK(in_host(s, ObjectKind::point, c.at(B)));
    }

    // Missing earlier block@B on a fresh chain must fail without leaving unpinned orphan objects.
    const int stored_before = hooks.stored_count;
    const Chain c2(test_ns(), ids(32, 400));
    {
        std::vector<NewObject> objs;
        objs.push_back({.kind = ObjectKind::block, .position = 2 * B, .payload = buffer(s)});
        objs.push_back({.kind = ObjectKind::point, .position = 2 * B, .payload = buffer(s)});
        const Hold h = s.publish_pinned(c2, 2 * B, std::move(objs));
        CHECK(h.empty());
        CHECK_FALSE(s.object(ObjectKind::block, c2.at(2 * B)).has_value());
        CHECK_FALSE(s.object(ObjectKind::point, c2.at(2 * B)).has_value());
        CHECK(hooks.stored_count == stored_before);
    }
}
