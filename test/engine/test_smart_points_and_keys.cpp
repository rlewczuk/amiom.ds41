// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>
#include <cstdlib>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "amiom/engine/fake_backend.hpp"
#include "amiom/engine/smart_points.hpp"
#include "amiom/prompt_cache/key.hpp"
#include "amiom/prompt_cache/retention.hpp"
#include "amiom/prompt_cache/store.hpp"
#include "engine/cache_lookup.hpp"
#include "engine/prompt_cache.hpp"
#include "engine/request.hpp"
#include "engine/scheduler.hpp"
#include "models/deepseek/kv_policy.hpp"
#include "prompt_cache/ssd_format.hpp"
#include "support/byte_codec.hpp"
#include "support/engine_harness.hpp"

namespace {

namespace pc = amiom::prompt_cache;

pc::Key test_ns() {
    return pc::namespace_key(
        {.files = {{"weights.gguf", "deadbeef"}}, .host_form = "compact", .kv_format = 2, .block_tokens = 512});
}

pc::Buffer make_buf(pc::Store& store, std::uint64_t bytes, std::uint8_t fill) {
    auto buf = store.allocate(bytes);
    REQUIRE(buf.has_value());
    if (!(buf)) {
        std::abort();
    }
    for (std::byte& b : buf->span()) {
        b = static_cast<std::byte>(fill);
    }
    return std::move(*buf);
}

}  // namespace

TEST_SUITE_BEGIN("smart_points_and_keys");

TEST_CASE("bit-31 visual-span key helpers and text token validation") {
    constexpr std::int32_t kDs41Vocab = 129280;

    static_assert(pc::kVisualSpanBit == 0x80000000u);
    static_assert(pc::kMaxTextTokenId == 0x7fffffff);
    static_assert(!pc::is_visual_span_key(0));
    static_assert(!pc::is_visual_span_key(kDs41Vocab - 1));
    static_assert(!pc::is_visual_span_key(pc::kMaxTextTokenId));
    static_assert(pc::is_visual_span_key(pc::make_visual_span_key(0u)));
    static_assert(pc::is_visual_span_key(pc::make_visual_span_key(0x12345678u)));
    static_assert(pc::visual_span_payload(pc::make_visual_span_key(0x12345678u)) == 0x12345678u);
    static_assert(pc::visual_span_payload(pc::make_visual_span_key(0x92345678u)) == 0x12345678u);

    const std::vector<std::uint32_t> hashes = {
        0u, 1u, 42u, 129279u, 129280u, 0x00abcdefu, 0x7fffffffu, 0x80000000u, 0xdeadbeefu, 0xffffffffu};
    for (const std::uint32_t h : hashes) {
        const std::int32_t key = pc::make_visual_span_key(h);
        CHECK(pc::is_visual_span_key(key));
        CHECK(pc::visual_span_payload(key) == (h & 0x7fffffffu));
        CHECK_FALSE(pc::validate_text_token(key, kDs41Vocab));
        CHECK_FALSE(pc::validate_text_token(key));
    }

    for (std::int32_t id = 0; id < kDs41Vocab; ++id) {
        CHECK_FALSE(pc::is_visual_span_key(id));
        CHECK(pc::validate_text_token(id, kDs41Vocab));
    }

    CHECK_FALSE(pc::validate_text_token(-1, kDs41Vocab));
    CHECK_FALSE(pc::validate_text_token(std::numeric_limits<std::int32_t>::min(), kDs41Vocab));
    CHECK_FALSE(pc::validate_text_token(kDs41Vocab, kDs41Vocab));
    CHECK_FALSE(pc::validate_text_token(kDs41Vocab + 1, kDs41Vocab));
    CHECK_FALSE(pc::validate_text_token(pc::kMaxTextTokenId, kDs41Vocab));
    CHECK_FALSE(pc::validate_text_token(0, 0));
    CHECK_FALSE(pc::validate_text_token(0, -10));
    CHECK(pc::validate_text_token(pc::kMaxTextTokenId - 1));
    CHECK_FALSE(pc::validate_text_token(pc::kMaxTextTokenId));
}

TEST_CASE("mixed text and visual-span sequences round-trip through Chain and Store without collision") {
    const pc::Key ns = test_ns();
    constexpr std::int32_t kBlock = 512;
    constexpr std::int32_t kLen = 1024;

    std::vector<std::int32_t> text_only(kLen);
    std::vector<std::int32_t> mixed(kLen);
    for (std::int32_t i = 0; i < kLen; ++i) {
        text_only[static_cast<std::size_t>(i)] = (i * 17 + 5) % 129280;
        mixed[static_cast<std::size_t>(i)] = text_only[static_cast<std::size_t>(i)];
    }
    // Replace tokens inside the first block and second block with visual-span keys having identical lower 31 bits.
    mixed[10] = pc::make_visual_span_key(static_cast<std::uint32_t>(text_only[10]));
    mixed[11] = pc::make_visual_span_key(static_cast<std::uint32_t>(text_only[11]));
    mixed[600] = pc::make_visual_span_key(static_cast<std::uint32_t>(text_only[600]));

    const pc::Chain text_chain(ns, text_only);
    const pc::Chain mixed_chain(ns, mixed);

    CHECK(text_chain.at(10) == mixed_chain.at(10));
    CHECK(text_chain.at(11) != mixed_chain.at(11));
    CHECK(text_chain.at(kBlock) != mixed_chain.at(kBlock));
    CHECK(text_chain.at(kLen) != mixed_chain.at(kLen));

    pc::Store store(ns, {.host_bytes = 64ULL * 1024 * 1024, .block_tokens = kBlock, .sweeper = false});
    CHECK(store.block_tokens() == kBlock);

    auto commit_seq = [&](const std::string& id, const pc::Chain& chain, std::uint8_t tag) {
        pc::Turn t;
        t.id = id;
        t.chain = &chain;
        t.history_end = kLen;
        t.prompt_tokens = kLen;
        t.kv_tokens = kLen;
        t.points.push_back({.position = kLen, .kind = pc::PointKind::prompt_end});
        t.objects.push_back({.kind = pc::ObjectKind::block, .position = kBlock, .payload = make_buf(store, 4096, tag)});
        t.objects.push_back({.kind = pc::ObjectKind::block, .position = kLen, .payload = make_buf(store, 4096, tag)});
        t.objects.push_back({.kind = pc::ObjectKind::point, .position = kLen, .payload = make_buf(store, 4096, tag)});
        const pc::Committed done = store.commit(std::move(t));
        REQUIRE(done.id == id);
    };

    commit_seq("text-only", text_chain, 0x11);
    commit_seq("mixed-visual", mixed_chain, 0x22);

    const pc::Match text_hit = store.lookup(text_chain, {.max_position = kLen});
    REQUIRE(text_hit.cached_tokens == kLen);
    REQUIRE(text_hit.blocks == 2);
    REQUIRE(text_hit.hold.objects().size() == 3);
    CHECK(text_hit.hold.objects()[0].host->span()[0] == std::byte{0x11});
    CHECK(text_hit.hold.objects()[2].host->span()[0] == std::byte{0x11});

    const pc::Match mixed_hit = store.lookup(mixed_chain, {.max_position = kLen});
    REQUIRE(mixed_hit.cached_tokens == kLen);
    REQUIRE(mixed_hit.blocks == 2);
    REQUIRE(mixed_hit.hold.objects().size() == 3);
    CHECK(mixed_hit.hold.objects()[0].host->span()[0] == std::byte{0x22});
    CHECK(mixed_hit.hold.objects()[2].host->span()[0] == std::byte{0x22});
    CHECK(mixed_hit.hold.tokens(0)[10] == mixed[10]);
    CHECK(pc::is_visual_span_key(mixed_hit.hold.tokens(0)[10]));
}

TEST_CASE("PointKind smart values preserve ordinals and round-trip through ssd_format") {
    CHECK(static_cast<std::uint8_t>(pc::PointKind::segment) == 0);
    CHECK(static_cast<std::uint8_t>(pc::PointKind::mark) == 1);
    CHECK(static_cast<std::uint8_t>(pc::PointKind::prompt_end) == 2);
    CHECK(static_cast<std::uint8_t>(pc::PointKind::generation_end) == 3);
    CHECK(static_cast<std::uint8_t>(pc::PointKind::render) == 4);
    CHECK(static_cast<std::uint8_t>(pc::PointKind::head) == 5);
    CHECK(static_cast<std::uint8_t>(pc::PointKind::pre_answer) == 6);
    CHECK(static_cast<std::uint8_t>(pc::PointKind::fork) == 7);

    pc::Entry e;
    e.id = "smart-entry";
    e.group = "g1";
    e.tokens = {10, 20, 30, 40, 50, 60, 70, 80};
    e.prompt_tokens = 6;
    e.kv_tokens = 8;
    e.created = 100.0;
    e.last_used = 120.0;
    e.turns.push_back({.prompt_end = 5, .prompt_tokens = 6, .generation_end = 8, .matched = -1});
    e.points = {
        {.position = 1, .kind = pc::PointKind::segment, .turn = 0},
        {.position = 2, .kind = pc::PointKind::mark, .turn = 0},
        {.position = 3, .kind = pc::PointKind::prompt_end, .turn = 0},
        {.position = 4, .kind = pc::PointKind::generation_end, .turn = 0},
        {.position = 5, .kind = pc::PointKind::render, .turn = 0},
        {.position = 6, .kind = pc::PointKind::head, .turn = 0},
        {.position = 7, .kind = pc::PointKind::pre_answer, .turn = 0},
        {.position = 8, .kind = pc::PointKind::fork, .turn = 0},
    };

    const std::vector<std::byte> bytes = pc::ssd::encode_entry(e);
    const auto decoded = pc::ssd::decode_entry(bytes);
    REQUIRE(decoded.has_value());
    if (!(decoded)) {
        std::abort();
    }
    REQUIRE(decoded->points.size() == e.points.size());
    for (std::size_t i = 0; i < e.points.size(); ++i) {
        CHECK(decoded->points[i].position == e.points[i].position);
        CHECK(decoded->points[i].kind == e.points[i].kind);
        CHECK(decoded->points[i].turn == e.points[i].turn);
    }

    // Corrupt a point kind to 8 (out of range) and re-sign? Instead encode a bogus cast and ensure decode rejects it.
    pc::Entry bad = e;
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange) -- intentional out-of-range enum test
    bad.points = {{.position = 1, .kind = static_cast<pc::PointKind>(8), .turn = 0}};
    const std::vector<std::byte> bad_bytes = pc::ssd::encode_entry(bad);
    CHECK_FALSE(pc::ssd::decode_entry(bad_bytes).has_value());
}

TEST_CASE("RestorePointDag protects smart ancestors under host pressure until descendants are removed or expire") {
    const pc::Key ns = test_ns();
    double now_s = 1000.0;

    struct SpyPolicy final : pc::Policy {
        pc::RetentionPolicy inner;
        mutable std::vector<std::pair<pc::Key, std::pair<std::uint32_t, bool>>> seen;

        explicit SpyPolicy(pc::RetentionConfig cfg) : inner(cfg) {}
        bool stores(std::int32_t n) const override { return inner.stores(n); }
        double expires_at(const pc::Entry& e) const override { return inner.expires_at(e); }
        double drop_at(const pc::ObjectFacts& f) const override { return inner.drop_at(f); }
        int rank(const pc::ObjectFacts& f, double t) const override {
            seen.push_back({f.object.key, {f.below_count, f.dag_protected}});
            return inner.rank(f, t);
        }
    };

    auto spy = std::make_unique<SpyPolicy>(pc::RetentionConfig{.ttl_s = 3600.0, .min_tokens = 1024});
    const SpyPolicy* spy_ptr = spy.get();

    // Capacity fits 3 x 8 KiB = 24 KiB cleanly; a 4th 8 KiB allocation forces host eviction.
    constexpr std::uint64_t kObjBytes = 8192;
    pc::Store store(
        ns,
        {.host_bytes = 3 * kObjBytes, .block_tokens = 512, .now = [&] { return now_s; }, .sweeper = false},
        std::move(spy));

    // Shared 1024-token prefix, then branch A (1536 tokens) and branch B (1600 tokens).
    std::vector<std::int32_t> tok_a(1536);
    std::vector<std::int32_t> tok_b(1600);
    for (std::int32_t i = 0; i < 1024; ++i) {
        tok_a[static_cast<std::size_t>(i)] = 100 + i;
        tok_b[static_cast<std::size_t>(i)] = 100 + i;
    }
    for (std::int32_t i = 1024; i < 1536; ++i) {
        tok_a[static_cast<std::size_t>(i)] = 5000 + i;
    }
    for (std::int32_t i = 1024; i < 1600; ++i) {
        tok_b[static_cast<std::size_t>(i)] = 9000 + i;
    }
    const pc::Chain chain_a(ns, tok_a);
    const pc::Chain chain_b(ns, tok_b);
    const pc::Key head_key = chain_a.at(1024);
    const pc::Key desc_a_key = chain_a.at(1536);
    const pc::Key desc_b_key = chain_b.at(1600);

    // Commit entry A at t=1000 with head@1024 and generation_end@1536 (last_used = 1000).
    {
        pc::Turn t;
        t.id = "entry-a";
        t.chain = &chain_a;
        t.history_end = 1500;
        t.prompt_tokens = 1500;
        t.kv_tokens = 1536;
        t.points = {
            {.position = 1024, .kind = pc::PointKind::head},
            {.position = 1536, .kind = pc::PointKind::generation_end},
        };
        t.objects.push_back(
            {.kind = pc::ObjectKind::point, .position = 1024, .payload = make_buf(store, kObjBytes, 0x01)});
        t.objects.push_back(
            {.kind = pc::ObjectKind::point, .position = 1536, .payload = make_buf(store, kObjBytes, 0x02)});
        REQUIRE(store.commit(std::move(t)).id == "entry-a");
    }

    // Commit entry B at t=1010 diverging after head@1024 with generation_end@1600 (last_used = 1010, newer than head).
    now_s = 1010.0;
    {
        pc::Turn t;
        t.id = "entry-b";
        t.parent = "entry-a";
        t.chain = &chain_b;
        t.history_end = 1550;
        t.prompt_tokens = 1550;
        t.kv_tokens = 1600;
        t.ttl = {.mode = pc::Ttl::fixed, .seconds = 100.0};
        t.points = {{.position = 1600, .kind = pc::PointKind::generation_end}};
        t.objects.push_back(
            {.kind = pc::ObjectKind::point, .position = 1600, .payload = make_buf(store, kObjBytes, 0x03)});
        REQUIRE(store.commit(std::move(t)).id == "entry-b");
    }

    const auto head_dag = store.point_dag(head_key);
    REQUIRE(head_dag.has_value());
    if (!(head_dag)) {
        std::abort();
    }
    CHECK(head_dag->key == head_key);
    CHECK(head_dag->position == 1024);
    CHECK(head_dag->kind == pc::PointKind::head);
    CHECK_FALSE(head_dag->parent.has_value());
    CHECK(head_dag->below.size() == 2);
    CHECK(head_dag->descendant_count == 2);
    CHECK(head_dag->dag_protected);
    CHECK(store.is_dag_protected(head_key));

    const auto desc_a_dag = store.point_dag(desc_a_key);
    REQUIRE(desc_a_dag.has_value());
    if (!(desc_a_dag)) {
        std::abort();
    }
    REQUIRE(desc_a_dag->parent.has_value());
    CHECK(desc_a_dag->parent.has_value());
    if (desc_a_dag->parent.has_value()) {
        CHECK(*desc_a_dag->parent == head_key);
    }
    CHECK(desc_a_dag->below.empty());
    CHECK_FALSE(desc_a_dag->dag_protected);

    const auto desc_b_dag = store.point_dag(desc_b_key);
    REQUIRE(desc_b_dag.has_value());
    if (!(desc_b_dag)) {
        std::abort();
    }
    REQUIRE(desc_b_dag->parent.has_value());
    CHECK(desc_b_dag->parent.has_value());
    if (desc_b_dag->parent.has_value()) {
        CHECK(*desc_b_dag->parent == head_key);
    }
    CHECK_FALSE(desc_b_dag->dag_protected);

    // Inspect eviction order: desc_a (unprotected kept) must come BEFORE head (dag_protected kept),
    // even though head has the same/older last_used! Scope releases Payload refs before pressure allocation.
    {
        spy_ptr->seen.clear();
        const auto objs = store.objects(pc::Tier::host);
        REQUIRE(objs.size() == 3);
        CHECK(objs[0].object.key == desc_a_key);
        CHECK(objs[1].object.key == head_key);
        CHECK(objs[2].object.key == desc_b_key);  // explicit_ttl rank 4
    }

    bool saw_head_facts = false;
    for (const auto& [k, info] : spy_ptr->seen) {
        if (k == head_key) {
            CHECK(info.first >= 1);
            CHECK(info.second);
            saw_head_facts = true;
        }
    }
    CHECK(saw_head_facts);

    // Force host pressure: allocating a new 8 KiB buffer must evict unprotected desc_a, NOT head!
    now_s = 1020.0;
    auto extra = store.allocate(kObjBytes);
    REQUIRE(extra.has_value());
    CHECK_FALSE(store.object(pc::ObjectKind::point, desc_a_key).has_value());
    CHECK(store.object(pc::ObjectKind::point, head_key).has_value());
    CHECK(store.is_dag_protected(head_key));
    extra.reset();

    // Advance past entry-b's TTL (1010 + 100 = 1110): head immediately has 0 live descendants -> unprotected.
    now_s = 1200.0;
    CHECK_FALSE(store.is_dag_protected(head_key));
    const auto head_after = store.point_dag(head_key);
    REQUIRE(head_after.has_value());
    if (!(head_after)) {
        std::abort();
    }
    CHECK(head_after->descendant_count == 0);
    CHECK(head_after->below.empty());
    CHECK_FALSE(head_after->dag_protected);

    // Advance past orphan_ttl_s (1110 + 600 = 1710) and sweep: desc_b is dropped; head is now the sole point.
    now_s = 1800.0;
    store.sweep();
    {
        const auto after_sweep = store.objects(pc::Tier::host);
        REQUIRE(after_sweep.size() == 1);
        CHECK(after_sweep[0].object.key == head_key);
    }

    // Fill host capacity to verify head can now be evicted.
    auto b1 = store.allocate(kObjBytes);
    auto b2 = store.allocate(kObjBytes);
    auto b3 = store.allocate(kObjBytes);
    REQUIRE(b1.has_value());
    REQUIRE(b2.has_value());
    REQUIRE(b3.has_value());
    CHECK_FALSE(store.object(pc::ObjectKind::point, head_key).has_value());
}

TEST_CASE("RestorePointDag tracks fork lineage and unprotects when descendant entry is removed") {
    const pc::Key ns = test_ns();
    double now_s = 2000.0;
    constexpr std::uint64_t kObjBytes = 8192;
    pc::Store store(
        ns,
        {.host_bytes = 4 * kObjBytes, .block_tokens = 512, .now = [&] { return now_s; }, .sweeper = false},
        std::make_unique<pc::RetentionPolicy>(pc::RetentionConfig{.ttl_s = 3600.0, .min_tokens = 1024}));

    std::vector<std::int32_t> base_toks(1536);
    for (std::int32_t i = 0; i < 1536; ++i) {
        base_toks[static_cast<std::size_t>(i)] = 10 + i;
    }
    const pc::Chain base_chain(ns, base_toks);
    const pc::Key fork_key = base_chain.at(1024);

    {
        pc::Turn t;
        t.id = "base";
        t.chain = &base_chain;
        t.history_end = 1024;
        t.prompt_tokens = 1024;
        t.kv_tokens = 1024;
        t.points = {{.position = 1024, .kind = pc::PointKind::fork}};
        t.objects.push_back(
            {.kind = pc::ObjectKind::point, .position = 1024, .payload = make_buf(store, kObjBytes, 0x10)});
        REQUIRE(store.commit(std::move(t)).id == "base");
    }

    CHECK_FALSE(store.is_dag_protected(fork_key));

    REQUIRE(store.fork("child", "base", {.mode = pc::Ttl::inherit}) == pc::Status::ok);
    now_s = 2010.0;
    {
        pc::Turn t;
        t.id = "child";
        t.chain = &base_chain;
        t.history_end = 1500;
        t.prompt_tokens = 1500;
        t.kv_tokens = 1536;
        t.points = {{.position = 1536, .kind = pc::PointKind::generation_end}};
        t.objects.push_back(
            {.kind = pc::ObjectKind::point, .position = 1536, .payload = make_buf(store, kObjBytes, 0x20)});
        REQUIRE(store.commit(std::move(t)).id == "child");
    }

    const pc::Key child_key = base_chain.at(1536);
    CHECK(store.is_dag_protected(fork_key));
    const auto dag = store.point_dag(fork_key);
    REQUIRE(dag.has_value());
    if (!(dag)) {
        std::abort();
    }
    CHECK(dag->kind == pc::PointKind::fork);
    REQUIRE(dag->below.size() == 1);
    CHECK(dag->below[0] == child_key);
    CHECK(dag->descendant_count == 1);

    // Removing the child entry drops child_key and unprotects fork_key.
    REQUIRE(store.remove("child") == pc::Status::ok);
    CHECK_FALSE(store.is_dag_protected(fork_key));
    const auto dag_after = store.point_dag(fork_key);
    REQUIRE(dag_after.has_value());
    if (!(dag_after)) {
        std::abort();
    }
    CHECK(dag_after->below.empty());
    CHECK(dag_after->descendant_count == 0);
}

TEST_CASE("RestorePointDag handles SSD-only boundary links, multi-ref PointKind priority, and batched drops") {
    const pc::Key ns = test_ns();
    double now_s = 3000.0;
    constexpr std::uint64_t kObjBytes = 8192;
    pc::Store store(
        ns,
        {.host_bytes = 8 * kObjBytes, .block_tokens = 512, .now = [&] { return now_s; }, .sweeper = false},
        std::make_unique<pc::RetentionPolicy>(pc::RetentionConfig{.ttl_s = 3600.0, .min_tokens = 1024}));

    std::vector<std::int32_t> toks(2048);
    for (std::int32_t i = 0; i < 2048; ++i) {
        toks[static_cast<std::size_t>(i)] = 100 + i;
    }
    const pc::Chain chain(ns, toks);
    const pc::Key key512 = chain.at(512);
    const pc::Key key1024 = chain.at(1024);
    const pc::Key key1536 = chain.at(1536);
    const pc::Key key2048 = chain.at(2048);

    // Restore two entries naming point@1024: entry1 (prompt_end) first, entry2 (head) second.
    {
        pc::Entry e1;
        e1.id = "entry1";
        e1.tokens.assign(toks.begin(), toks.begin() + 1024);
        e1.prompt_tokens = 1024;
        e1.kv_tokens = 1024;
        e1.created = e1.last_used = now_s;
        e1.points = {{.position = 1024, .kind = pc::PointKind::prompt_end, .turn = 0}};
        store.restore_entry(std::move(e1));

        pc::Entry e2;
        e2.id = "entry2";
        e2.tokens.assign(toks.begin(), toks.begin() + 1024);
        e2.prompt_tokens = 1024;
        e2.kv_tokens = 1024;
        e2.created = e2.last_used = now_s;
        e2.points = {{.position = 1024, .kind = pc::PointKind::head, .turn = 0}};
        store.restore_entry(std::move(e2));
    }

    // Restore point@1024 on SSD only (has_ids == false). Multi-ref scan must record head priority past entry1.
    store.insert_lower(pc::Tier::ssd, pc::ObjectKind::point, key1024, 1024, kObjBytes, now_s);

    // Independent entry3 shares prefix [0..1024) without naming point@1024 or having a parent;
    // exact block-boundary matching (position == base && key == boundary) must link point@1536 under point@1024.
    {
        pc::Turn t;
        t.id = "entry3";
        t.chain = &chain;
        t.history_end = 1536;
        t.prompt_tokens = 1536;
        t.kv_tokens = 1536;
        t.points = {{.position = 1536, .kind = pc::PointKind::generation_end}};
        t.objects.push_back(
            {.kind = pc::ObjectKind::point, .position = 1536, .payload = make_buf(store, kObjBytes, 0x31)});
        REQUIRE(store.commit(std::move(t)).id == "entry3");
    }

    {
        const auto dag = store.point_dag(key1024);
        REQUIRE(dag.has_value());
        if (!(dag)) {
            std::abort();
        }
        CHECK(dag->kind == pc::PointKind::head);
        REQUIRE(dag->below.size() == 1);
        CHECK(dag->below[0] == key1536);
        CHECK(dag->descendant_count == 1);
        CHECK(dag->dag_protected);
        CHECK(store.is_dag_protected(key1024));
    }

    // Removing entry2 leaves only entry1 (prompt_end ref), but record_point_kind preserved head priority on the record.
    REQUIRE(store.remove("entry2") == pc::Status::ok);
    {
        const auto dag = store.point_dag(key1024);
        REQUIRE(dag.has_value());
        if (!(dag)) {
            std::abort();
        }
        CHECK(dag->kind == pc::PointKind::head);
        CHECK(dag->descendant_count == 1);
        CHECK(dag->dag_protected);
        CHECK(store.is_dag_protected(key1024));
    }

    // Add a multi-point descendant entry4 (parent = entry3) with head@512, fork@1536, gen@2048 to exercise
    // multi-level ancestor LCP matching, single-pass point_dag() descendant summation, and batched drops.
    {
        pc::Turn t;
        t.id = "entry4";
        t.parent = "entry3";
        t.chain = &chain;
        t.history_end = 2000;
        t.prompt_tokens = 2000;
        t.kv_tokens = 2048;
        t.points = {
            {.position = 512, .kind = pc::PointKind::head},
            {.position = 2048, .kind = pc::PointKind::generation_end},
        };
        t.objects.push_back(
            {.kind = pc::ObjectKind::point, .position = 512, .payload = make_buf(store, kObjBytes, 0x41)});
        t.objects.push_back(
            {.kind = pc::ObjectKind::point, .position = 2048, .payload = make_buf(store, kObjBytes, 0x42)});
        REQUIRE(store.commit(std::move(t)).id == "entry4");
    }

    {
        const auto dag512 = store.point_dag(key512);
        REQUIRE(dag512.has_value());
        if (!(dag512)) {
            std::abort();
        }
        REQUIRE(dag512->below.size() == 1);
        CHECK(dag512->below[0] == key1024);
        CHECK(dag512->descendant_count == 3);  // 1024, 1536, 2048
        CHECK(dag512->dag_protected);

        const auto dag1024 = store.point_dag(key1024);
        REQUIRE(dag1024.has_value());
        if (!(dag1024)) {
            std::abort();
        }
        REQUIRE(dag1024->below.size() == 1);
        CHECK(dag1024->below[0] == key1536);
        CHECK(dag1024->descendant_count == 2);  // 1536, 2048
        CHECK(dag1024->dag_protected);
    }

    // Removing entry4 drops multiple sole points (512, 2048) in a single batched rebuild; entry3's 1536 remains.
    REQUIRE(store.remove("entry4") == pc::Status::ok);
    CHECK_FALSE(store.point_dag(key512).has_value());
    CHECK_FALSE(store.point_dag(key2048).has_value());
    {
        const auto dag1024 = store.point_dag(key1024);
        REQUIRE(dag1024.has_value());
        if (!(dag1024)) {
            std::abort();
        }
        REQUIRE(dag1024->below.size() == 1);
        CHECK(dag1024->below[0] == key1536);
        CHECK(dag1024->descendant_count == 1);
        CHECK(dag1024->dag_protected);
    }

    // Removing entry3 drops 1536 and unprotects 1024.
    REQUIRE(store.remove("entry3") == pc::Status::ok);
    {
        const auto dag1024 = store.point_dag(key1024);
        REQUIRE(dag1024.has_value());
        if (!(dag1024)) {
            std::abort();
        }
        CHECK(dag1024->below.empty());
        CHECK(dag1024->descendant_count == 0);
        CHECK_FALSE(dag1024->dag_protected);
    }
}

TEST_CASE("ForkLearner discovers divergences, enforces promotion hits and 1024-entry LRU capacity") {
    using amiom::engine::ForkLearner;
    using amiom::engine::SmartPointConfig;

    const pc::Key ns = test_ns();
    const SmartPointConfig defaults{};
    CHECK(defaults.prefix_min_tokens == 1024);
    CHECK(defaults.prefill_m_align == 32);
    CHECK(defaults.block_tokens == 512);
    CHECK(defaults.fork_promote_hits == 1);
    CHECK(defaults.max_learned_forks == 1024);
    CHECK(defaults.strict_exactness);

    std::vector<std::int32_t> tokens(2048);
    for (std::int32_t i = 0; i < 2048; ++i) {
        tokens[static_cast<std::size_t>(i)] = 100 + i;
    }
    const pc::Chain chain(ns, tokens);

    // Out-of-range divergences are ignored (< 1024 or >= reference_kv_tokens).
    {
        ForkLearner learner(defaults);
        learner.record_divergence(chain, 1023, 2000);
        learner.record_divergence(chain, 2000, 2000);
        learner.record_divergence(chain, 2048, 2000);
        CHECK(learner.size() == 0);

        learner.record_divergence(chain, 1024, 2000);
        learner.record_divergence(chain, 1536, 2000);
        CHECK(learner.size() == 2);
        CHECK(learner.learned_positions(chain, 0) == std::vector<std::int32_t>{1024, 1536});
        CHECK(learner.learned_positions(chain, 1024) == std::vector<std::int32_t>{1536});

        // A prompt with different tokens at index 1000 must not match either learned fork.
        std::vector<std::int32_t> other = tokens;
        other[1000] = 99999;
        const pc::Chain other_chain(ns, other);
        CHECK(learner.learned_positions(other_chain, 0).empty());
    }

    // Promotion threshold > 1 requires repeated hits before scheduling.
    {
        SmartPointConfig cfg = defaults;
        cfg.fork_promote_hits = 2;
        ForkLearner learner(cfg);
        learner.record_divergence(chain, 1280, 2000);
        CHECK(learner.size() == 1);
        CHECK(learner.learned_positions(chain, 0).empty());
        learner.record_divergence(chain, 1280, 2000);
        CHECK(learner.size() == 1);
        CHECK(learner.learned_positions(chain, 0) == std::vector<std::int32_t>{1280});
    }

    // LRU eviction at max_learned_forks = 1024.
    {
        ForkLearner learner(defaults);
        std::vector<std::int32_t> base(1100, 7);
        std::vector<std::int32_t> t0 = base;
        t0[0] = 10000;
        const pc::Chain c0(ns, t0);
        std::vector<std::int32_t> t1 = base;
        t1[0] = 10001;
        const pc::Chain c1(ns, t1);

        learner.record_divergence(c0, 1024, 1100);
        learner.record_divergence(c1, 1024, 1100);
        for (std::int32_t k = 2; k < 1024; ++k) {
            base[0] = 10000 + k;
            const pc::Chain ck(ns, base);
            learner.record_divergence(ck, 1024, 1100);
        }
        REQUIRE(learner.size() == 1024);

        // Touch c0 so c1 becomes the LRU victim.
        learner.record_divergence(c0, 1024, 1100);
        base[0] = 20000;
        const pc::Chain c_extra(ns, base);
        learner.record_divergence(c_extra, 1024, 1100);

        CHECK(learner.size() == 1024);
        CHECK(learner.learned_positions(c0, 0) == std::vector<std::int32_t>{1024});
        CHECK(learner.learned_positions(c1, 0).empty());
        CHECK(learner.learned_positions(c_extra, 0) == std::vector<std::int32_t>{1024});
    }
}

TEST_CASE("ExactnessGuard enforces alignment, capture boundaries, and zero-hole validation") {
    using amiom::engine::ExactnessCheck;
    using amiom::engine::ExactnessGuard;
    using amiom::engine::SmartPointConfig;
    using amiom::engine::detail::CacheMatch;
    using amiom::engine::detail::MatchSource;
    using amiom::models::deepseek::compact_device_layout;
    using amiom::models::deepseek::Format1Policy;

    CHECK(ExactnessGuard::is_valid_align(32, 512));
    CHECK(ExactnessGuard::is_valid_align(2, 512));
    CHECK(ExactnessGuard::is_valid_align(64, 512));
    CHECK(ExactnessGuard::is_valid_align(512, 512));
    CHECK_FALSE(ExactnessGuard::is_valid_align(0, 512));
    CHECK_FALSE(ExactnessGuard::is_valid_align(-32, 512));
    CHECK_FALSE(ExactnessGuard::is_valid_align(1, 512));
    CHECK_FALSE(ExactnessGuard::is_valid_align(3, 512));
    CHECK_FALSE(ExactnessGuard::is_valid_align(48, 512));
    CHECK_FALSE(ExactnessGuard::is_valid_align(1024, 512));
    CHECK_FALSE(ExactnessGuard::is_valid_align(32, 0));

    CHECK(ExactnessGuard::is_m_aligned(0, 32));
    CHECK(ExactnessGuard::is_m_aligned(32, 32));
    CHECK(ExactnessGuard::is_m_aligned(1024, 32));
    CHECK_FALSE(ExactnessGuard::is_m_aligned(1, 32));
    CHECK_FALSE(ExactnessGuard::is_m_aligned(1030, 32));
    CHECK_FALSE(ExactnessGuard::is_m_aligned(-32, 32));

    const SmartPointConfig cfg{};
    // Aligned chunk stays aligned.
    CHECK(ExactnessGuard::align_capture_end(0, 2048, 2048, cfg) == 2048);
    // Unaligned target splits into an M-aligned chunk first, then the sub-M residual.
    CHECK(ExactnessGuard::align_capture_end(0, 2048, 1500, cfg) == 1472);
    CHECK(ExactnessGuard::align_capture_end(1472, 2048, 1500, cfg) == 1500);
    // Invalid alignment throws under strict_exactness.
    SmartPointConfig bad_cfg = cfg;
    bad_cfg.prefill_m_align = 48;
    CHECK_THROWS_AS(ExactnessGuard::align_capture_end(0, 2048, 1500, bad_cfg), std::invalid_argument);
    bad_cfg.strict_exactness = false;
    CHECK(ExactnessGuard::align_capture_end(0, 2048, 1500, bad_cfg) == 2048);

    // Zero-hole pinning and resume clamping with compact_device_layout (kv_format = 2).
    const Format1Policy policy(compact_device_layout());
    const pc::Key ns = test_ns();
    pc::Store store(ns, {.host_bytes = 64ULL * 1024 * 1024, .block_tokens = 512, .sweeper = false});
    std::vector<std::int32_t> toks(1600);
    for (std::int32_t i = 0; i < 1600; ++i) {
        toks[static_cast<std::size_t>(i)] = 10 + i;
    }
    const pc::Chain chain(ns, toks);

    {
        pc::Turn t;
        t.id = "full";
        t.chain = &chain;
        t.history_end = 1536;
        t.prompt_tokens = 1536;
        t.kv_tokens = 1550;
        t.points = {
            {.position = 1536, .kind = pc::PointKind::head},
            {.position = 1550, .kind = pc::PointKind::generation_end},
        };
        for (std::int32_t p : {512, 1024, 1536}) {
            t.objects.push_back({.kind = pc::ObjectKind::block, .position = p, .payload = make_buf(store, 4096, 0xaa)});
        }
        t.objects.push_back({.kind = pc::ObjectKind::point, .position = 1536, .payload = make_buf(store, 4096, 0xbb)});
        t.objects.push_back({.kind = pc::ObjectKind::point, .position = 1550, .payload = make_buf(store, 4096, 0xcc)});
        REQUIRE(store.commit(std::move(t)).id == "full");
    }

    // Contiguous M-aligned hold at 1536 passes.
    {
        pc::Match hit = store.lookup(chain, {.max_position = 1536});
        REQUIRE(hit.cached_tokens == 1536);
        CHECK(ExactnessGuard::has_contiguous_blocks(hit.hold, 0, 1536, 512));
        CacheMatch cm;
        cm.cached_tokens = 1536;
        cm.source = MatchSource::rows;
        cm.upload = {.from = 0, .hold = std::move(hit.hold)};
        const ExactnessCheck res = ExactnessGuard::validate_resume(cm, policy, cfg);
        CHECK(res.ok);
        CHECK_FALSE(res.hole_detected);
        CHECK_FALSE(res.m_align_clamped);
        CHECK(res.original_R == 1536);
        CHECK(res.safe_R == 1536);

        // Invalid alignment returns ok=false, safe_R=0 without throwing.
        SmartPointConfig invalid = cfg;
        invalid.prefill_m_align = 3;
        const ExactnessCheck inv_res = ExactnessGuard::validate_resume(cm, policy, invalid);
        CHECK_FALSE(inv_res.ok);
        CHECK(inv_res.safe_R == 0);
    }

    // Unaligned candidate at 1550 clamps down to 1536 (deepest M-aligned readable position).
    {
        pc::Match hit = store.lookup(chain, {.max_position = 1550});
        REQUIRE(hit.cached_tokens == 1550);
        CHECK(ExactnessGuard::has_contiguous_blocks(hit.hold, 0, 1550, 512));
        CacheMatch cm;
        cm.cached_tokens = 1550;
        cm.source = MatchSource::rows;
        cm.upload = {.from = 0, .hold = std::move(hit.hold)};
        const ExactnessCheck res = ExactnessGuard::validate_resume(cm, policy, cfg);
        CHECK_FALSE(res.ok);
        CHECK_FALSE(res.hole_detected);
        CHECK(res.m_align_clamped);
        CHECK(res.original_R == 1550);
        CHECK(res.safe_R == 1536);
    }

    // Missing intermediate block (hold only pins block@512, missing block@1024 for R=1536) is rejected.
    {
        pc::Match partial = store.lookup(chain, {.max_position = 1536, .covered = 1024});
        REQUIRE(partial.cached_tokens == 1536);
        // Only block@1536 is in partial.hold, so claiming covered=0 exposes a hole at block@512.
        CHECK_FALSE(ExactnessGuard::has_contiguous_blocks(partial.hold, 0, 1536, 512));
        CacheMatch cm;
        cm.cached_tokens = 1536;
        cm.source = MatchSource::rows;
        cm.upload = {.from = 0, .hold = std::move(partial.hold)};
        const ExactnessCheck res = ExactnessGuard::validate_resume(cm, policy, cfg);
        CHECK_FALSE(res.ok);
        CHECK(res.hole_detected);
        CHECK(res.safe_R == 0);
    }
}

TEST_CASE("plan_smart_points gates on prefix_min_tokens and schedules head, pre_answer, and fork targets") {
    using amiom::engine::ForkLearner;
    using amiom::engine::plan_smart_points;
    using amiom::engine::SmartPointConfig;
    using amiom::engine::detail::PlannedPoint;
    using amiom::engine::detail::PointKind;

    const pc::Key ns = test_ns();
    const SmartPointConfig cfg{};

    std::vector<std::int32_t> short_toks(1023, 5);
    const pc::Chain short_chain(ns, short_toks);
    const std::vector<pc::Segment> short_segs = {
        {.begin = 0, .end = 512, .message = -1, .kind = "system", .tool = ""},
        {.begin = 512, .end = 1023, .message = 0, .kind = "user", .tool = ""},
    };
    ForkLearner forks(cfg);
    CHECK(plan_smart_points(short_segs, 1023, 1023, 0, forks, short_chain, cfg).empty());

    std::vector<std::int32_t> toks(2048);
    for (std::int32_t i = 0; i < 2048; ++i) {
        toks[static_cast<std::size_t>(i)] = 40 + i;
    }
    const pc::Chain chain(ns, toks);
    forks.record_divergence(chain, 1536, 2048);

    const std::vector<pc::Segment> segs = {
        {.begin = 0, .end = 16, .message = -1, .kind = "header", .tool = ""},
        {.begin = 16, .end = 700, .message = -1, .kind = "system", .tool = ""},
        {.begin = 700, .end = 1152, .message = -1, .kind = "tool_schema", .tool = "search"},
        {.begin = 1152, .end = 1920, .message = 0, .kind = "user", .tool = ""},
        {.begin = 1920, .end = 1952, .message = 1, .kind = "generation_prompt", .tool = ""},
    };

    const auto planned = plan_smart_points(segs, 1952, 1952, 0, forks, chain, cfg);
    const std::vector<PlannedPoint> expected = {
        {.position = 1152, .kind = PointKind::head},
        {.position = 1536, .kind = PointKind::fork},
        {.position = 1920, .kind = PointKind::pre_answer},
        {.position = 1952, .kind = PointKind::pre_answer},
    };
    CHECK(planned == expected);
}

TEST_CASE("scheduler enforces prefill_m_align capture boundaries and smart-point exact capture") {
    using amiom::engine::detail::CacheTargets;
    using amiom::engine::detail::PlannedPoint;
    using amiom::engine::detail::PointKind;
    using amiom::engine::detail::prompt_plan;
    using amiom::models::deepseek::compact_device_layout;
    using amiom::models::deepseek::Format1Policy;

    const Format1Policy policy(compact_device_layout());
    CacheTargets t;
    t.on = true;
    t.policy = &policy;
    t.start = 0;
    t.head = 1152;
    t.forks = {1280};
    t.pre_answers = {1500};
    t.marks = {1500};
    t.prefill_m_align = 32;
    t.block_tokens = 512;

    // mark@1500 forces an exact cut at 1500; with prefill_m_align = 32, chunk 0 stops at 1472 (32-aligned),
    // chunk 1 runs the 28-token residual [1472, 1500), and chunk 2 finishes [1500, 1600) -> [1500, 1600) is 100 rows
    // ending at 1600 (32-aligned).
    const auto plan = prompt_plan(1600, 2048, 2048, 1, 0, false, t);
    REQUIRE(plan.size() == 3);
    CHECK(plan[0].first == 0);
    CHECK(plan[0].rows == 1472);
    CHECK(plan[1].first == 1472);
    CHECK(plan[1].rows == 28);
    CHECK(plan[2].first == 1500);
    CHECK(plan[2].rows == 100);

    // head@1152 and fork@1280 are only 128 tokens apart (< segment_gap=1024), yet both are emitted!
    CHECK(plan[0].points == std::vector<PlannedPoint>{{1152, PointKind::head}, {1280, PointKind::fork}});
    // At 1500, mark outranks pre_answer.
    CHECK(plan[1].points == std::vector<PlannedPoint>{{1500, PointKind::mark}});
}

TEST_CASE("cache_lookup enforces M-alignment clamping, zero-hole fallback, and invalid alignment rejection") {
    using amiom::engine::SmartPointConfig;
    using amiom::engine::detail::CacheMatch;
    using amiom::engine::detail::lookup;
    using amiom::engine::detail::LookupMode;
    using amiom::engine::detail::Resident;
    using amiom::models::deepseek::compact_device_layout;
    using amiom::models::deepseek::Format1Policy;

    const Format1Policy policy(compact_device_layout());
    const pc::Key ns = test_ns();
    double now_s = 100.0;
    pc::Store store(
        ns, {.host_bytes = 64ULL * 1024 * 1024, .block_tokens = 512, .now = [&] { return now_s; }, .sweeper = false});

    std::vector<std::int32_t> toks(1600);
    for (std::int32_t i = 0; i < 1600; ++i) {
        toks[static_cast<std::size_t>(i)] = 20 + i;
    }
    const pc::Chain chain(ns, toks);

    {
        pc::Turn t;
        t.id = "aligned-and-unaligned";
        t.chain = &chain;
        t.history_end = 1536;
        t.prompt_tokens = 1536;
        t.kv_tokens = 1550;
        t.points = {
            {.position = 512, .kind = pc::PointKind::head},
            {.position = 1024, .kind = pc::PointKind::fork},
            {.position = 1030, .kind = pc::PointKind::prompt_end},
            {.position = 1536, .kind = pc::PointKind::generation_end},
        };
        for (std::int32_t p : {512, 1024, 1536}) {
            t.objects.push_back({.kind = pc::ObjectKind::block, .position = p, .payload = make_buf(store, 4096, 0x01)});
        }
        for (std::int32_t p : {512, 1024, 1030, 1536}) {
            t.objects.push_back({.kind = pc::ObjectKind::point, .position = p, .payload = make_buf(store, 4096, 0x02)});
        }
        REQUIRE(store.commit(std::move(t)).id == "aligned-and-unaligned");
    }

    const std::vector<Resident> idle(1);
    const SmartPointConfig cfg{};

    // With prompt truncated to 1200 tokens, deepest stored point is 1030 (unaligned); strict lookup clamps to 1024.
    // Retries must not double-count Store::stats() or bump last_used on the rejected unaligned point.
    {
        now_s = 200.0;
        const auto p1200 = std::span<const std::int32_t>(toks).first(1200);
        const CacheMatch m = lookup(p1200, store, policy, idle, LookupMode::admission, std::nullopt, -1, &cfg);
        CHECK(m.cached_tokens == 1024);
        CHECK(amiom::engine::ExactnessGuard::has_contiguous_blocks(m.upload.hold, m.upload.from, 1024, 512));

        const pc::Stats st = store.stats();
        CHECK(st.lookups == 1);
        CHECK(st.hits == 1);
        CHECK(st.cached_tokens == 1024);
        CHECK(st.matched_tokens == 1024);
        const auto p1024 = store.object(pc::ObjectKind::point, chain.at(1024));
        const auto p1030 = store.object(pc::ObjectKind::point, chain.at(1030));
        REQUIRE(p1024.has_value());
        if (!(p1024)) {
            std::abort();
        }
        REQUIRE(p1030.has_value());
        if (!(p1030)) {
            std::abort();
        }
        CHECK(p1024->last_used == doctest::Approx(200.0));
        CHECK(p1030->last_used == doctest::Approx(100.0));
    }

    // When only an unaligned point exists, strict lookup misses cleanly with zero hits and untouched LRU state.
    {
        double miss_now = 50.0;
        pc::Store unaligned_store(
            ns,
            {.host_bytes = 64ULL * 1024 * 1024,
             .block_tokens = 512,
             .now = [&] { return miss_now; },
             .sweeper = false});
        pc::Turn t;
        t.id = "only-unaligned";
        t.chain = &chain;
        t.history_end = 1030;
        t.prompt_tokens = 1030;
        t.kv_tokens = 1030;
        t.points = {{.position = 1030, .kind = pc::PointKind::prompt_end}};
        for (std::int32_t p : {512, 1024}) {
            t.objects.push_back(
                {.kind = pc::ObjectKind::block, .position = p, .payload = make_buf(unaligned_store, 4096, 0x01)});
        }
        t.objects.push_back(
            {.kind = pc::ObjectKind::point, .position = 1030, .payload = make_buf(unaligned_store, 4096, 0x02)});
        REQUIRE(unaligned_store.commit(std::move(t)).id == "only-unaligned");

        miss_now = 90.0;
        const auto p1200 = std::span<const std::int32_t>(toks).first(1200);
        const CacheMatch m =
            lookup(p1200, unaligned_store, policy, idle, LookupMode::admission, std::nullopt, -1, &cfg);
        CHECK(m.cached_tokens == 0);
        CHECK(m.source == amiom::engine::detail::MatchSource::none);
        const pc::Stats st = unaligned_store.stats();
        CHECK(st.lookups == 1);
        CHECK(st.hits == 0);
        CHECK(st.cached_tokens == 0);
        const auto p1030 = unaligned_store.object(pc::ObjectKind::point, chain.at(1030));
        REQUIRE(p1030.has_value());
        if (!(p1030)) {
            std::abort();
        }
        CHECK(p1030->last_used == doctest::Approx(50.0));
    }

    // Discard intermediate Cache Block at 1024 -> lookup must reject 1536 and fall back to hole-free 512!
    REQUIRE(store.discard(pc::ObjectKind::block, chain.at(1024)) == pc::Status::ok);
    {
        const CacheMatch m = lookup(toks, store, policy, idle, LookupMode::admission, std::nullopt, -1, &cfg);
        CHECK(m.cached_tokens == 512);
        CHECK(amiom::engine::ExactnessGuard::has_contiguous_blocks(m.upload.hold, m.upload.from, 512, 512));
    }

    // Invalid alignment (48 does not divide 512) rejects stored resume safely.
    {
        SmartPointConfig bad = cfg;
        bad.prefill_m_align = 48;
        const CacheMatch m = lookup(toks, store, policy, idle, LookupMode::admission, std::nullopt, -1, &bad);
        CHECK(m.cached_tokens == 0);
    }
}

TEST_CASE("Engine enforces prefix_min_tokens=1024 while allowing short prompts to hit stored prefixes") {
    using amiom::test::engine::EngineHarness;
    using nlohmann::json;

    const auto make_tokens = [](std::size_t n, std::size_t salt = 0) {
        std::vector<std::int32_t> ids(n);
        for (std::size_t i = 0; i < n; ++i) {
            ids[i] = 35 + static_cast<std::int32_t>((i * 7 + salt * 31) % 200);
        }
        return ids;
    };
    const auto final_of = [](const std::vector<json>& lines, const std::string& id) -> json {
        for (const json& l : lines) {
            if (l.at("type") == "final" && l.at("id") == id) {
                return l;
            }
        }
        return json{};
    };

    EngineHarness h({"fake.eos_after=-1"});
    h.start();
    REQUIRE(h.err().wait_for([](const std::vector<json>& l) {
        return std::any_of(l.begin(), l.end(), [](const json& e) { return e.at("type") == "ready"; });
    }));

    // 1..1023-token prompts stay read-only and commit 0 blocks/points.
    for (const std::size_t len : {std::size_t{1}, std::size_t{512}, std::size_t{1023}}) {
        const std::string id = "short_" + std::to_string(len);
        h.send(json{{"type", "generate"}, {"id", id}, {"tokens", make_tokens(len)}, {"max_tokens", 2}});
        REQUIRE(h.out().wait_for([&](const std::vector<json>& l) { return !final_of(l, id).empty(); }));
        const json f = final_of(h.out().lines(), id);
        if (f.contains("cache")) {
            CHECK_FALSE(f.at("cache").contains("entry"));
            CHECK(f.at("cache").at("stored_tokens").get<std::int64_t>() == 0);
        }
    }
    REQUIRE(h.engine().prompt_cache());
    CHECK(h.engine().prompt_cache()->stats().entries == 0);
    CHECK(h.engine().prompt_cache()->stats().blocks[0] == 0);
    CHECK(h.engine().prompt_cache()->stats().points[0] == 0);
    CHECK_FALSE(h.engine().prompt_cache()->stores(1023));
    CHECK(h.engine().prompt_cache()->stores(1024));

    // A 1536-token prompt (distinct from the short prompts above) stores normally with a mark at 512.
    const auto long_prompt = make_tokens(1536, 7);
    h.send(
        json{
            {"type", "generate"},
            {"id", "long_1536"},
            {"tokens", long_prompt},
            {"max_tokens", 2},
            {"cache", {{"marks", {512}}, {"history_end", 1536}}},
        });
    REQUIRE(h.out().wait_for([&](const std::vector<json>& l) { return !final_of(l, "long_1536").empty(); }));
    const json f_long = final_of(h.out().lines(), "long_1536");
    REQUIRE(f_long.contains("cache"));
    CHECK(f_long.at("cache").at("stored_tokens").get<std::int64_t>() >= 1536);

    // Flush Session 0's live KV with a short unrelated prompt (< 1024, so nothing is committed to Store).
    h.send(json{{"type", "generate"}, {"id", "flush_s0"}, {"tokens", make_tokens(64, 99)}, {"max_tokens", 2}});
    REQUIRE(h.out().wait_for([&](const std::vector<json>& l) { return !final_of(l, "flush_s0").empty(); }));

    // A short 700-token prompt sharing the prefix still hits the stored point at 512 while committing nothing new.
    const std::vector<std::int32_t> short_hit(long_prompt.begin(), long_prompt.begin() + 700);
    const std::int64_t entries_before = h.engine().prompt_cache()->stats().entries;
    h.send(json{{"type", "generate"}, {"id", "short_hit"}, {"tokens", short_hit}, {"max_tokens", 2}});
    REQUIRE(h.out().wait_for([&](const std::vector<json>& l) { return !final_of(l, "short_hit").empty(); }));
    const json f_hit = final_of(h.out().lines(), "short_hit");
    CHECK(f_hit.at("cached_tokens").get<std::int64_t>() == 512);
    if (f_hit.contains("cache")) {
        CHECK_FALSE(f_hit.at("cache").contains("entry"));
        CHECK(f_hit.at("cache").at("stored_tokens").get<std::int64_t>() == 0);
    }
    CHECK(h.engine().prompt_cache()->stats().entries == entries_before);

    h.close();
    CHECK(h.join() == 0);
}

TEST_CASE("Engine captures head, pre_answer (surviving think stripping), and learned fork points with below[] DAG") {
    using amiom::test::engine::EngineHarness;
    using nlohmann::json;

    const auto final_of = [](const std::vector<json>& lines, const std::string& id) -> json {
        for (const json& l : lines) {
            if (l.at("type") == "final" && l.at("id") == id) {
                return l;
            }
        }
        return json{};
    };
    const auto make_tokens = [](std::size_t n, std::size_t salt) {
        std::vector<std::int32_t> ids(n);
        for (std::size_t i = 0; i < n; ++i) {
            ids[i] = 35 + static_cast<std::int32_t>((i * 13 + salt * 37) % 200);
        }
        return ids;
    };

    // 1. Head + pre_answer + <think> stripping end-to-end.
    {
        EngineHarness h({"fake.eos_after=-1"});
        h.start();
        REQUIRE(h.err().wait_for([](const std::vector<json>& l) {
            return std::any_of(l.begin(), l.end(), [](const json& e) { return e.at("type") == "ready"; });
        }));

        // Turn 1: header(0..16) + system(16..640) + tools(640..1152) + user(1152..1408) + generation_prompt(1408..1440)
        // Note: 1440 - 1152 = 288 < segment_gap (1024), verifying both head@1152 and pre_answer@1440 bypass
        // segment_gap.
        std::vector<std::int32_t> t1 = make_tokens(1440, 1);
        const json t1_segs = {
            {{"end", 16}, {"kind", "header"}},
            {{"end", 640}, {"kind", "system"}},
            {{"end", 1152}, {"kind", "tool_schema"}, {"tool", "calc"}},
            {{"end", 1408}, {"kind", "user"}, {"message", 0}},
            {{"end", 1440}, {"kind", "generation_prompt"}},
        };
        // Generate 200 tokens (> 127 SWA ring width) so live ring cannot cut back to 1152 or 1440 in-place.
        h.send(
            json{
                {"type", "generate"},
                {"id", "turn1"},
                {"tokens", t1},
                {"max_tokens", 200},
                {"cache", {{"entry", "conv1"}, {"history_end", 1440}, {"segments", t1_segs}}},
            });
        REQUIRE(h.out().wait_for([&](const std::vector<json>& l) { return !final_of(l, "turn1").empty(); }));

        const auto entry1 = h.engine().prompt_cache()->entry("conv1");
        REQUIRE(entry1.has_value());
        if (!(entry1)) {
            std::abort();
        }
        bool has_head = false;
        bool has_pre_answer = false;
        for (const pc::PointRef& pr : entry1->entry.points) {
            if (pr.position == 1152 && pr.kind == pc::PointKind::head) {
                has_head = true;
            }
            if (pr.position == 1440 && pr.kind == pc::PointKind::pre_answer) {
                has_pre_answer = true;
            }
        }
        CHECK(has_head);
        CHECK(has_pre_answer);

        // Flush Session 0 with a short unrelated prompt so restore must come from Store, not live Session 0.
        h.send(json{{"type", "generate"}, {"id", "flush_t1"}, {"tokens", make_tokens(64, 91)}, {"max_tokens", 2}});
        REQUIRE(h.out().wait_for([&](const std::vector<json>& l) { return !final_of(l, "flush_t1").empty(); }));

        // Turn 2a: simulated follow-up with <think>...</think> stripped right at position 1440!
        // Shares exact prefix [0..1440), followed by stripped answer + user follow-up (different from Turn 1's tokens).
        std::vector<std::int32_t> t2_stripped(t1.begin(), t1.end());
        const auto stripped_tail = make_tokens(300, 2);
        t2_stripped.insert(t2_stripped.end(), stripped_tail.begin(), stripped_tail.end());
        h.send(
            json{
                {"type", "generate"},
                {"id", "turn2_stripped"},
                {"tokens", t2_stripped},
                {"max_tokens", 4},
            });
        REQUIRE(h.out().wait_for([&](const std::vector<json>& l) { return !final_of(l, "turn2_stripped").empty(); }));
        const json f2_stripped = final_of(h.out().lines(), "turn2_stripped");
        CHECK(f2_stripped.at("cached_tokens").get<std::int64_t>() == 1440);

        // Flush Session 0 again so Turn 2b must restore from stored head@1152.
        h.send(json{{"type", "generate"}, {"id", "flush_t2"}, {"tokens", make_tokens(64, 92)}, {"max_tokens", 2}});
        REQUIRE(h.out().wait_for([&](const std::vector<json>& l) { return !final_of(l, "flush_t2").empty(); }));

        // Turn 2b: distinct user turn sharing ONLY header+system+tools [0..1152).
        std::vector<std::int32_t> t2_other_user(t1.begin(), t1.begin() + 1152);
        const auto other_user_tail = make_tokens(400, 3);
        t2_other_user.insert(t2_other_user.end(), other_user_tail.begin(), other_user_tail.end());
        h.send(
            json{
                {"type", "generate"},
                {"id", "turn2_other_user"},
                {"tokens", t2_other_user},
                {"max_tokens", 4},
            });
        REQUIRE(h.out().wait_for([&](const std::vector<json>& l) { return !final_of(l, "turn2_other_user").empty(); }));
        const json f2_other = final_of(h.out().lines(), "turn2_other_user");
        CHECK(f2_other.at("cached_tokens").get<std::int64_t>() == 1152);

        h.close();
        CHECK(h.join() == 0);
    }

    // 2. ForkLearner divergence -> PointKind::fork capture -> below[] DAG -> reuse on 3rd turn.
    {
        EngineHarness h({"fake.eos_after=-1"});
        h.start();
        REQUIRE(h.err().wait_for([](const std::vector<json>& l) {
            return std::any_of(l.begin(), l.end(), [](const json& e) { return e.at("type") == "ready"; });
        }));

        const auto shared_prefix = make_tokens(1280, 5);
        auto make_branch = [&](std::size_t salt) {
            std::vector<std::int32_t> p = shared_prefix;
            const auto tail = make_tokens(520, salt);
            p.insert(p.end(), tail.begin(), tail.end());
            return p;
        };

        // Branch A: establishes reference entry (1800 prompt + 4 gen -> kv_tokens ~ 1803, no marks/segments at 1280).
        const auto branch_a = make_branch(10);
        h.send(
            json{
                {"type", "generate"},
                {"id", "branch_a"},
                {"tokens", branch_a},
                {"max_tokens", 4},
                {"cache", {{"entry", "entry_a"}}},
            });
        REQUIRE(h.out().wait_for([&](const std::vector<json>& l) { return !final_of(l, "branch_a").empty(); }));

        // Flush Session 0 so Branch B starts cold (R = 0) and captures fork@1280 via targets().forks + after_call().
        h.send(json{{"type", "generate"}, {"id", "flush_a"}, {"tokens", make_tokens(64, 90)}, {"max_tokens", 2}});
        REQUIRE(h.out().wait_for([&](const std::vector<json>& l) { return !final_of(l, "flush_a").empty(); }));

        // Branch B: diverges from entry_a at 1280; admit() learns fork@1280; targets() schedules PointKind::fork@1280.
        const auto branch_b = make_branch(20);
        h.send(
            json{
                {"type", "generate"},
                {"id", "branch_b"},
                {"tokens", branch_b},
                {"max_tokens", 4},
                {"cache", {{"entry", "entry_b"}}},
            });
        REQUIRE(h.out().wait_for([&](const std::vector<json>& l) { return !final_of(l, "branch_b").empty(); }));

        const pc::Store& store = *h.engine().prompt_cache();
        const pc::Chain chain_b(store.ns(), branch_b);
        const pc::Key fork_key = chain_b.at(1280);
        const auto fork_dag = store.point_dag(fork_key);
        REQUIRE(fork_dag.has_value());
        if (!(fork_dag)) {
            std::abort();
        }
        CHECK(fork_dag->kind == pc::PointKind::fork);
        CHECK(fork_dag->position == 1280);
        CHECK(fork_dag->below.size() >= 1);
        CHECK(fork_dag->descendant_count >= 1);
        CHECK(fork_dag->dag_protected);

        // Flush Session 0 so Branch C must restore strictly from the stored learned fork@1280.
        h.send(json{{"type", "generate"}, {"id", "flush_b"}, {"tokens", make_tokens(64, 93)}, {"max_tokens", 2}});
        REQUIRE(h.out().wait_for([&](const std::vector<json>& l) { return !final_of(l, "flush_b").empty(); }));

        // Branch C: diverges at 1280 and immediately restores from the learned fork point at 1280!
        const auto branch_c = make_branch(30);
        h.send(json{{"type", "generate"}, {"id", "branch_c"}, {"tokens", branch_c}, {"max_tokens", 4}});
        REQUIRE(h.out().wait_for([&](const std::vector<json>& l) { return !final_of(l, "branch_c").empty(); }));
        const json f_c = final_of(h.out().lines(), "branch_c");
        CHECK(f_c.at("cached_tokens").get<std::int64_t>() == 1280);

        h.close();
        CHECK(h.join() == 0);
    }
}

TEST_CASE("PromptCache Options::smart_points enforces M-align in admit/targets and end() records truncation forks") {
    using amiom::engine::FakeBackend;
    using amiom::engine::SmartPointConfig;
    using amiom::engine::detail::CacheMatch;
    using amiom::engine::detail::CacheTargets;
    using amiom::engine::detail::PromptCache;
    using amiom::engine::detail::Request;

    struct Quiet final : amiom::engine::Notices {
        void warning(std::string_view, std::string_view) override {}
        void cache_loaded(double, std::uint32_t, std::uint32_t) override {}
        void host_cache_loaded(const amiom::HostCacheLoadReport&) override {}
        void diag(const nlohmann::json&) override {}
        void memory_ledger(const nlohmann::json&) override {}
    };

    Quiet quiet;
    const auto cfg = amiom::test::engine::fake_config({"fake.eos_after=-1"});
    FakeBackend backend(cfg, quiet);
    REQUIRE(backend.kv_policy() != nullptr);
    const auto& policy = *backend.kv_policy();
    const amiom::engine::ByteCodec codec(amiom::test::engine::deepseek_fake());

    PromptCache::Options opts;
    opts.host_bytes = 64ULL * 1024 * 1024;
    opts.ns = test_ns();
    opts.retention.min_tokens = 16;  // overridden by smart_points->prefix_min_tokens = 1024
    opts.sessions = 1;
    opts.smart_points = SmartPointConfig{};
    PromptCache cache(std::move(opts), policy);

    CHECK_FALSE(cache.store()->stores(1023));
    CHECK(cache.store()->stores(1024));

    std::vector<std::int32_t> base(1600);
    for (std::size_t i = 0; i < base.size(); ++i) {
        base[i] = 35 + static_cast<std::int32_t>((i * 11 + 3) % 200);
    }

    // 1. Options::smart_points forwards strict_exactness to admit() -> clamps 1030 to 1024 with single-touch stats.
    {
        const pc::Chain chain(cache.ns(), base);
        pc::Turn t;
        t.id = "seed-unaligned";
        t.chain = &chain;
        t.history_end = 1030;
        t.prompt_tokens = 1030;
        t.kv_tokens = 1030;
        t.points = {
            {.position = 1024, .kind = pc::PointKind::head},
            {.position = 1030, .kind = pc::PointKind::prompt_end},
        };
        for (std::int32_t p : {512, 1024}) {
            t.objects.push_back(
                {.kind = pc::ObjectKind::block, .position = p, .payload = make_buf(*cache.store(), 4096, 0x11)});
        }
        for (std::int32_t p : {1024, 1030}) {
            t.objects.push_back(
                {.kind = pc::ObjectKind::point, .position = p, .payload = make_buf(*cache.store(), 4096, 0x22)});
        }
        REQUIRE(cache.store()->commit(std::move(t)).id == "seed-unaligned");

        Request req;
        req.id = "admit-strict";
        const auto p1200 = std::span<const std::int32_t>(base).first(1200);
        const CacheMatch m = cache.admit(p1200, req, backend);
        CHECK(m.cached_tokens == 1024);
        const pc::Stats st = cache.store()->stats();
        CHECK(st.lookups == 1);
        CHECK(st.hits == 1);
        CHECK(st.cached_tokens == 1024);
    }

    // 2. Options::smart_points forwards prefill_m_align & block_tokens to targets() and enforces prefix_min_tokens.
    const std::vector<std::int32_t> short_prompt(base.begin(), base.begin() + 1023);
    {
        Request req;
        req.id = "short-req";
        req.prompt = amiom::protocol::Tokens{short_prompt};
        const CacheTargets t = cache.targets(0, req, codec, backend, short_prompt, 0);
        CHECK_FALSE(t.on);
    }

    std::vector<std::int32_t> prompt1(base.begin(), base.begin() + 1440);
    Request req1;
    req1.id = "turn-1";
    req1.prompt = amiom::protocol::Tokens{prompt1};
    amiom::protocol::GenerateCache gc;
    gc.entry = "same_entry";
    gc.history_end = 1440;
    gc.segments = {
        {.end = 16, .kind = "header"},
        {.end = 1152, .kind = "system"},
        {.end = 1408, .message = 0, .kind = "user"},
        {.end = 1440, .kind = "generation_prompt"},
    };
    req1.cache = std::move(gc);
    const CacheTargets t1 = cache.targets(0, req1, codec, backend, prompt1, 0);
    CHECK(t1.on);
    CHECK(t1.prefill_m_align == 32);
    CHECK(t1.block_tokens == 512);
    CHECK(t1.head == 1152);
    CHECK(std::find(t1.pre_answers.begin(), t1.pre_answers.end(), 1440) != t1.pre_answers.end());

    const std::vector<std::int32_t> comp1 = {40, 41, 42, 43};
    backend.reset(0);
    backend.prefill(0, prompt1, 0);
    backend.prefill(0, comp1, 0);
    const PromptCache::End end1 = cache.end(0, req1, backend, comp1);
    REQUIRE(end1.cache.entry == "same_entry");
    CHECK(end1.cache.dropped_tokens == 0);
    CHECK(cache.fork_learner().size() == 0);

    // 3. Same-entry divergence committing dropped_tokens > 0 records the fork position inside PromptCache::end()
    //    (without calling admit() on turn 2).
    std::vector<std::int32_t> prompt2(prompt1.begin(), prompt1.begin() + 1280);
    for (std::size_t i = 0; i < 200; ++i) {
        prompt2.push_back(35 + static_cast<std::int32_t>((i * 19 + 77) % 200));
    }
    Request req2;
    req2.id = "turn-2-trunc";
    req2.prompt = amiom::protocol::Tokens{prompt2};
    req2.cache = amiom::protocol::GenerateCache{.entry = "same_entry", .history_end = 1480};

    const CacheTargets t2_before = cache.targets(0, req2, codec, backend, prompt2, 0);
    CHECK(t2_before.on);
    CHECK(t2_before.forks.empty());

    const std::vector<std::int32_t> comp2 = {50, 51};
    backend.reset(0);
    backend.prefill(0, prompt2, 0);
    backend.prefill(0, comp2, 0);
    const PromptCache::End end2 = cache.end(0, req2, backend, comp2);
    REQUIRE(end2.cache.entry == "same_entry");
    CHECK(end2.cache.dropped_tokens == 164);  // 1444 - 1280

    const pc::Chain chain2(cache.ns(), prompt2);
    CHECK(cache.fork_learner().learned_positions(chain2, 0) == std::vector<std::int32_t>{1280});

    const CacheTargets t2_after = cache.targets(0, req2, codec, backend, prompt2, 0);
    CHECK(t2_after.forks == std::vector<std::int64_t>{1280});
}

TEST_CASE("Store lazy point_dag preserves exact DAG state across fork, overwrite, remove, and 1,000 forks") {
    const pc::Key ns = test_ns();
    constexpr std::int32_t kBlock = 512;
    pc::Store store(ns, {.host_bytes = 64ULL * 1024 * 1024, .block_tokens = kBlock, .sweeper = false});

    std::vector<std::int32_t> tok_root(1024);
    for (std::int32_t i = 0; i < 1024; ++i) {
        tok_root[static_cast<std::size_t>(i)] = 100 + i;
    }
    std::vector<std::int32_t> tok_a = tok_root;
    tok_a.resize(1536);
    for (std::int32_t i = 1024; i < 1536; ++i) {
        tok_a[static_cast<std::size_t>(i)] = 5000 + i;
    }
    std::vector<std::int32_t> tok_b = tok_root;
    tok_b.resize(1600);
    for (std::int32_t i = 1024; i < 1600; ++i) {
        tok_b[static_cast<std::size_t>(i)] = 9000 + i;
    }

    const pc::Chain chain_root(ns, tok_root);
    const pc::Chain chain_a(ns, tok_a);
    const pc::Chain chain_b(ns, tok_b);
    const pc::Key head_key = chain_root.at(1024);
    const pc::Key desc_a_key = chain_a.at(1536);
    const pc::Key desc_b_key = chain_b.at(1600);

    {
        pc::Turn t;
        t.id = "root";
        t.chain = &chain_root;
        t.history_end = 1024;
        t.prompt_tokens = 1024;
        t.kv_tokens = 1024;
        t.points = {{.position = 1024, .kind = pc::PointKind::head}};
        t.objects.push_back({.kind = pc::ObjectKind::block, .position = 512, .payload = make_buf(store, 4096, 0x01)});
        t.objects.push_back({.kind = pc::ObjectKind::block, .position = 1024, .payload = make_buf(store, 4096, 0x02)});
        t.objects.push_back({.kind = pc::ObjectKind::point, .position = 1024, .payload = make_buf(store, 4096, 0x03)});
        REQUIRE(store.commit(std::move(t)).id == "root");
    }
    {
        pc::Turn t;
        t.id = "branch-a";
        t.parent = "root";
        t.chain = &chain_a;
        t.history_end = 1536;
        t.prompt_tokens = 1536;
        t.kv_tokens = 1536;
        t.points = {
            {.position = 1024, .kind = pc::PointKind::head},
            {.position = 1536, .kind = pc::PointKind::generation_end},
        };
        t.objects.push_back({.kind = pc::ObjectKind::block, .position = 1536, .payload = make_buf(store, 4096, 0x04)});
        t.objects.push_back({.kind = pc::ObjectKind::point, .position = 1536, .payload = make_buf(store, 4096, 0x05)});
        REQUIRE(store.commit(std::move(t)).id == "branch-a");
    }
    {
        pc::Turn t;
        t.id = "branch-b";
        t.parent = "root";
        t.chain = &chain_b;
        t.history_end = 1600;
        t.prompt_tokens = 1600;
        t.kv_tokens = 1600;
        t.points = {
            {.position = 1024, .kind = pc::PointKind::head},
            {.position = 1600, .kind = pc::PointKind::generation_end},
        };
        t.objects.push_back({.kind = pc::ObjectKind::point, .position = 1600, .payload = make_buf(store, 4096, 0x06)});
        REQUIRE(store.commit(std::move(t)).id == "branch-b");
    }

    // Initial DAG: head -> {desc_a, desc_b}.
    {
        const auto node = store.point_dag(head_key);
        REQUIRE(node.has_value());
        if (!(node)) {
            std::abort();
        }
        CHECK(node->descendant_count == 2);
        CHECK(node->dag_protected);
        CHECK(node->below == std::vector<pc::Key>{desc_a_key, desc_b_key});
        CHECK(store.is_dag_protected(head_key));
    }

    // Fresh fork preserves DAG state without dirtying it.
    REQUIRE(store.fork("fork-a", "branch-a", {}) == pc::Status::ok);
    {
        const auto node = store.point_dag(head_key);
        REQUIRE(node.has_value());
        if (!(node)) {
            std::abort();
        }
        CHECK(node->descendant_count == 2);
        CHECK(node->dag_protected);
        CHECK(node->below == std::vector<pc::Key>{desc_a_key, desc_b_key});
        const auto info = store.entry("fork-a");
        REQUIRE(info.has_value());
        if (!(info)) {
            std::abort();
        }
        REQUIRE(info->entry.below_links.size() == 2);
        CHECK(info->entry.below_links[0].parent == head_key);
        CHECK(info->entry.below_links[0].child == desc_a_key);
        CHECK(info->entry.below_links[1].parent == head_key);
        CHECK(info->entry.below_links[1].child == desc_b_key);
    }

    // Overwriting an existing entry via fork updates DAG live descendants.
    REQUIRE(store.fork("branch-b", "branch-a", {}) == pc::Status::ok);
    {
        const auto node = store.point_dag(head_key);
        REQUIRE(node.has_value());
        if (!(node)) {
            std::abort();
        }
        CHECK(node->descendant_count == 1);
        CHECK(node->dag_protected);
        CHECK(node->below == std::vector<pc::Key>{desc_a_key});
    }

    // Removing all entries referencing desc_a drops desc_a and unprotects head.
    REQUIRE(store.remove("branch-a") == pc::Status::ok);
    REQUIRE(store.remove("fork-a") == pc::Status::ok);
    REQUIRE(store.remove("branch-b") == pc::Status::ok);
    {
        const auto node = store.point_dag(head_key);
        REQUIRE(node.has_value());
        if (!(node)) {
            std::abort();
        }
        CHECK(node->descendant_count == 0);
        CHECK_FALSE(node->dag_protected);
        CHECK(node->below.empty());
        CHECK_FALSE(store.is_dag_protected(head_key));
    }

    // 1,000 forks of an entry with two points: fork, remove, entry_summaries, and DAG queries stay exact.
    std::vector<std::int32_t> tok_scale(1104);
    for (std::int32_t i = 0; i < 1104; ++i) {
        tok_scale[static_cast<std::size_t>(i)] = 20000 + i;
    }
    const pc::Chain chain_scale(ns, tok_scale);
    const pc::Key scale_head = chain_scale.at(1024);
    const pc::Key scale_end = chain_scale.at(1104);
    {
        pc::Turn t;
        t.id = "scale-base";
        t.group = "g-scale";
        t.chain = &chain_scale;
        t.history_end = 1100;
        t.prompt_tokens = 1100;
        t.kv_tokens = 1104;
        t.points = {
            {.position = 1024, .kind = pc::PointKind::head},
            {.position = 1104, .kind = pc::PointKind::generation_end},
        };
        t.objects.push_back({.kind = pc::ObjectKind::block, .position = 512, .payload = make_buf(store, 4096, 0x10)});
        t.objects.push_back({.kind = pc::ObjectKind::block, .position = 1024, .payload = make_buf(store, 4096, 0x11)});
        t.objects.push_back({.kind = pc::ObjectKind::point, .position = 1024, .payload = make_buf(store, 4096, 0x12)});
        t.objects.push_back({.kind = pc::ObjectKind::point, .position = 1104, .payload = make_buf(store, 4096, 0x13)});
        REQUIRE(store.commit(std::move(t)).id == "scale-base");
    }
    for (int k = 0; k < 1000; ++k) {
        REQUIRE(store.fork("sf" + std::to_string(k), "scale-base", {}) == pc::Status::ok);
    }
    REQUIRE(store.remove("sf0") == pc::Status::ok);
    REQUIRE(store.fork("sf1000", "scale-base", {}) == pc::Status::ok);

    const auto scale_node = store.point_dag(scale_head);
    REQUIRE(scale_node.has_value());
    if (!(scale_node)) {
        std::abort();
    }
    CHECK(scale_node->descendant_count == 1);
    CHECK(scale_node->dag_protected);
    CHECK(scale_node->below == std::vector<pc::Key>{scale_end});

    const std::vector<pc::EntrySummary> summaries = store.entry_summaries();
    const std::vector<pc::EntryInfo> infos = store.entries();
    REQUIRE(summaries.size() == 1002);  // root + scale-base + 1,000 forks
    REQUIRE(infos.size() == summaries.size());
    for (std::size_t i = 0; i < summaries.size(); ++i) {
        CHECK(summaries[i].id == infos[i].entry.id);
        CHECK(summaries[i].group == infos[i].entry.group);
        CHECK(summaries[i].head_tokens == infos[i].head_tokens);
        CHECK(summaries[i].created == infos[i].entry.created);
        CHECK(summaries[i].last_used == infos[i].entry.last_used);
        CHECK(summaries[i].expires_at == infos[i].expires_at);
    }
}

TEST_SUITE_END();
