// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>
#include <cstdlib>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "amiom/engine/config.hpp"
#include "amiom/engine/fake_backend.hpp"
#include "amiom/engine/multi_session_scheduler.hpp"
#include "amiom/engine/prefill_coalescer.hpp"
#include "amiom/engine/smart_points.hpp"
#include "amiom/prompt_cache/key.hpp"
#include "amiom/prompt_cache/store.hpp"
#include "engine/prompt_cache.hpp"

namespace {

using amiom::engine::AttachState;
using amiom::engine::CoalesceAttach;
using amiom::engine::CoalesceConfig;
using amiom::engine::CoalesceDecision;
using amiom::engine::CoalesceRole;
using amiom::engine::CoalesceStats;
using amiom::engine::PrefillCoalescer;
using amiom::prompt_cache::Chain;
using amiom::prompt_cache::Config;
using amiom::prompt_cache::Hold;
using amiom::prompt_cache::Key;
using amiom::prompt_cache::NewObject;
using amiom::prompt_cache::ObjectKind;
using amiom::prompt_cache::Store;

struct QuietNotices final : amiom::engine::Notices {
    void warning(std::string_view, std::string_view) override {}
    void cache_loaded(double, std::uint32_t, std::uint32_t) override {}
    void host_cache_loaded(const amiom::HostCacheLoadReport&) override {}
    void diag(const nlohmann::json&) override {}
    void memory_ledger(const nlohmann::json&) override {}
};

Key make_test_ns() {
    return amiom::prompt_cache::namespace_key(
        {.files = {{"coalesce-test", "01"}}, .host_form = "host", .block_tokens = 512});
}

std::vector<std::int32_t> make_tokens(std::size_t n, std::int32_t base = 10) {
    std::vector<std::int32_t> out(n);
    std::iota(out.begin(), out.end(), base);
    return out;
}

std::vector<std::int32_t> make_with_shared_prefix(
    std::span<const std::int32_t> prefix, std::size_t shared, std::size_t total, std::int32_t suffix_base) {
    REQUIRE(shared <= prefix.size());
    REQUIRE(shared <= total);
    std::vector<std::int32_t> out(total);
    std::copy_n(prefix.begin(), shared, out.begin());
    for (std::size_t i = shared; i < total; ++i) {
        out[i] = suffix_base + static_cast<std::int32_t>(i - shared);
    }
    return out;
}

Hold publish_test_hold(Store& store, std::span<const std::int32_t> tokens, std::int32_t pos) {
    const Chain chain(store.ns(), tokens.first(static_cast<std::size_t>(pos)));
    std::vector<NewObject> objs;
    for (std::int32_t p = 512; p <= pos; p += 512) {
        if (const auto existing = store.object(ObjectKind::block, chain.at(p));
            !existing ||
            (existing->object.tiers & amiom::prompt_cache::tier_bit(amiom::prompt_cache::Tier::host)) == 0) {
            auto buf = store.allocate(64);
            REQUIRE(buf.has_value());
            if (!(buf)) {
                std::abort();
            }
            objs.push_back({.kind = ObjectKind::block, .position = p, .payload = std::move(*buf)});
        }
    }
    if (const auto existing = store.object(ObjectKind::point, chain.at(pos));
        !existing || (existing->object.tiers & amiom::prompt_cache::tier_bit(amiom::prompt_cache::Tier::host)) == 0) {
        auto buf = store.allocate(64);
        REQUIRE(buf.has_value());
        if (!(buf)) {
            std::abort();
        }
        objs.push_back({.kind = ObjectKind::point, .position = pos, .payload = std::move(*buf)});
    }
    Hold h = store.publish_pinned(chain, pos, std::move(objs));
    REQUIRE_FALSE(h.empty());
    return h;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("PrefillCoalescer validates CoalesceConfig and honors enabled=false") {
        CHECK_THROWS_AS((void)PrefillCoalescer(CoalesceConfig{.block_tokens = 0}), std::invalid_argument);
        CHECK_THROWS_AS((void)PrefillCoalescer(CoalesceConfig{.min_shared_tokens = 256}), std::invalid_argument);
        CHECK_THROWS_AS((void)PrefillCoalescer(CoalesceConfig{.min_shared_tokens = 768}), std::invalid_argument);

        PrefillCoalescer disabled(CoalesceConfig{.enabled = false});
        const auto prompt = make_tokens(1024);
        const CoalesceDecision d0 = disabled.register_inflight(1, prompt);
        const CoalesceDecision d1 = disabled.register_inflight(2, prompt);
        CHECK(d0.role == CoalesceRole::standalone);
        CHECK(d1.role == CoalesceRole::standalone);
        CHECK(disabled.stats().groups_formed == 0);
        CHECK(disabled.stats().followers_coalesced == 0);
    }

    TEST_CASE("PrefillCoalescer enforces 512-token threshold, alignment, and restored_pos gating") {
        PrefillCoalescer coal;
        Store store(make_test_ns(), Config{.host_bytes = 1u << 20, .block_tokens = 512, .sweeper = false});

        // Short prompt (< 512 tokens) is standalone.
        const auto short_toks = make_tokens(511);
        const CoalesceDecision d_short = coal.register_inflight(1, short_toks);
        CHECK(d_short.role == CoalesceRole::standalone);
        CHECK(d_short.group_id == 0);

        // Leader with 2048 tokens.
        const auto base = make_tokens(2048, 100);
        const CoalesceDecision d_lead = coal.register_inflight(10, base);
        CHECK(d_lead.role == CoalesceRole::leader);
        CHECK(d_lead.group_id != 0);
        CHECK(d_lead.shared_prefix_tokens == 0);
        CHECK(coal.stats().groups_formed == 0);

        // Sharing 511 tokens (< 512) does NOT coalesce.
        const auto overlap_511 = make_with_shared_prefix(base, 511, 1024, 50000);
        const CoalesceDecision d_511 = coal.register_inflight(11, overlap_511);
        CHECK(d_511.role == CoalesceRole::leader);
        CHECK(d_511.group_id != d_lead.group_id);
        CHECK(coal.stats().groups_formed == 0);
        CHECK(coal.stats().followers_coalesced == 0);

        // Sharing 1023 tokens coalesces at floor(1023 / 512) * 512 = 512.
        const auto overlap_1023 = make_with_shared_prefix(base, 1023, 1500, 60000);
        const CoalesceDecision d_1023 = coal.register_inflight(12, overlap_1023);
        CHECK(d_1023.role == CoalesceRole::follower);
        CHECK(d_1023.group_id == d_lead.group_id);
        CHECK(d_1023.shared_prefix_tokens == 512);
        CHECK(coal.stats().groups_formed == 1);
        CHECK(coal.stats().followers_coalesced == 1);

        // restored_pos >= P_shared (512 >= 512) ignores already-restored prefix and does NOT coalesce.
        const CoalesceDecision d_restored_eq = coal.register_inflight(13, overlap_1023, /*restored_pos=*/512);
        CHECK(d_restored_eq.role == CoalesceRole::leader);
        CHECK(d_restored_eq.group_id != d_lead.group_id);

        // restored_pos = 512 with 1024 shared tokens coalesces at P_shared = 1024 and saves 512 tokens.
        const auto overlap_1024 = make_with_shared_prefix(base, 1024, 1536, 70000);
        const CoalesceDecision d_1024 = coal.register_inflight(14, overlap_1024, /*restored_pos=*/512);
        CHECK(d_1024.role == CoalesceRole::follower);
        CHECK(d_1024.group_id == d_lead.group_id);
        CHECK(d_1024.shared_prefix_tokens == 1024);

        CHECK(coal.leader_target_boundary(10) == std::optional<std::int64_t>{512});
        coal.on_leader_progress(10, 512, publish_test_hold(store, base, 512));
        const CoalesceAttach a12 = coal.poll_attach(12);
        CHECK(a12.state == AttachState::ready);
        CHECK(a12.attach_position == 512);
        REQUIRE(a12.hold != nullptr);
        CHECK(coal.stats().tokens_saved == 512);
        CHECK(coal.poll_attach(14).state == AttachState::waiting);
        CHECK(coal.leader_target_boundary(10) == std::optional<std::int64_t>{1024});

        coal.on_leader_progress(10, 1024, publish_test_hold(store, base, 1024));
        const CoalesceAttach a14 = coal.poll_attach(14);
        CHECK(a14.state == AttachState::ready);
        CHECK(a14.attach_position == 1024);
        REQUIRE(a14.hold != nullptr);
        CHECK(coal.stats().tokens_saved == 1024);  // 512 + (1024 - 512)
        CHECK_FALSE(coal.leader_target_boundary(10).has_value());

        coal.ack_attach(12);
        coal.ack_attach(14);
        CHECK(coal.stats().active_holds == 0);
        coal.complete_leader(10);
        coal.complete_leader(11);
        coal.complete_leader(13);
    }

    TEST_CASE("PrefillCoalescer wakes staggered followers (1024 and 2048) in boundary order") {
        PrefillCoalescer coal;
        Store store(make_test_ns(), Config{.host_bytes = 1u << 20, .block_tokens = 512, .sweeper = false});

        const auto base = make_tokens(4096, 1000);
        const auto f_2048 = make_with_shared_prefix(base, 2048, 2560, 80000);
        const auto f_1024 = make_with_shared_prefix(base, 1024, 2048, 90000);

        const CoalesceDecision lead = coal.register_inflight(1, base);
        REQUIRE(lead.role == CoalesceRole::leader);

        // Register 2048 follower first, then 1024 follower: target boundary must still be 1024.
        const CoalesceDecision d2 = coal.register_inflight(2, f_2048);
        const CoalesceDecision d3 = coal.register_inflight(3, f_1024);
        CHECK(d2.role == CoalesceRole::follower);
        CHECK(d2.shared_prefix_tokens == 2048);
        CHECK(d3.role == CoalesceRole::follower);
        CHECK(d3.shared_prefix_tokens == 1024);
        CHECK(coal.leader_target_boundary(1) == std::optional<std::int64_t>{1024});

        coal.on_leader_progress(1, 1024, publish_test_hold(store, base, 1024));
        CHECK(coal.poll_attach(3).state == AttachState::ready);
        CHECK(coal.poll_attach(3).attach_position == 1024);
        CHECK(coal.poll_attach(2).state == AttachState::waiting);
        CHECK(coal.leader_target_boundary(1) == std::optional<std::int64_t>{2048});
        coal.ack_attach(3);
        // Leader retains recovery hold while follower 2 is still waiting.
        CHECK(coal.stats().active_holds == 1);

        coal.on_leader_progress(1, 2048, publish_test_hold(store, base, 2048));
        CHECK(coal.poll_attach(2).state == AttachState::ready);
        CHECK(coal.poll_attach(2).attach_position == 2048);
        CHECK_FALSE(coal.leader_target_boundary(1).has_value());
        coal.ack_attach(2);
        // No waiting followers remain -> leader recovery hold already released before complete_leader().
        CHECK(coal.stats().active_holds == 0);
        CHECK(coal.stats().tokens_saved == 1024 + 2048);
        coal.complete_leader(1);
    }

    TEST_CASE("PrefillCoalescer handles follower cancel, leader cancel promotion, and fail_leader cleanly") {
        Store store(make_test_ns(), Config{.host_bytes = 1u << 20, .block_tokens = 512, .sweeper = false});
        const auto base = make_tokens(4096, 2000);

        SUBCASE("follower cancel recomputes target boundary without disturbing leader or peers") {
            PrefillCoalescer coal;
            REQUIRE(coal.register_inflight(1, base).role == CoalesceRole::leader);
            REQUIRE(
                coal.register_inflight(2, make_with_shared_prefix(base, 1024, 1600, 30000)).role ==
                CoalesceRole::follower);
            REQUIRE(
                coal.register_inflight(3, make_with_shared_prefix(base, 2048, 2600, 40000)).role ==
                CoalesceRole::follower);
            CHECK(coal.leader_target_boundary(1) == std::optional<std::int64_t>{1024});

            coal.cancel(2);
            coal.cancel(2);  // idempotent
            CHECK(coal.stats().follower_cancels == 1);
            CHECK(coal.leader_target_boundary(1) == std::optional<std::int64_t>{2048});

            coal.on_leader_progress(1, 2048, publish_test_hold(store, base, 2048));
            const CoalesceAttach a3 = coal.poll_attach(3);
            CHECK(a3.state == AttachState::ready);
            CHECK(a3.attach_position == 2048);
            coal.ack_attach(3);
            coal.complete_leader(1);
            coal.complete_leader(1);  // idempotent
            CHECK(coal.stats().active_holds == 0);
        }

        SUBCASE("leader cancel mid-prefill promotes longest-prefix earliest follower and re-homes peers") {
            PrefillCoalescer coal;
            REQUIRE(coal.register_inflight(100, base).role == CoalesceRole::leader);
            // F1: 2048 (earliest); F2: 3072 (longest, earlier tie-break); F3: 3072 (later tie-break)
            REQUIRE(
                coal.register_inflight(101, make_with_shared_prefix(base, 2048, 2500, 50000)).role ==
                CoalesceRole::follower);
            REQUIRE(
                coal.register_inflight(102, make_with_shared_prefix(base, 3072, 3500, 60000)).role ==
                CoalesceRole::follower);
            REQUIRE(
                coal.register_inflight(103, make_with_shared_prefix(base, 3072, 3600, 70000)).role ==
                CoalesceRole::follower);

            // Leader publishes 1024 before cancelling (none of the followers are ready yet, so hold is retained).
            coal.on_leader_progress(100, 1024, publish_test_hold(store, base, 1024));
            CHECK(coal.stats().active_holds == 1);

            coal.cancel(100);
            CHECK(coal.stats().leader_cancels == 1);
            CHECK(coal.stats().leader_promotions == 1);

            // F2 (102) is promoted at already_published_tokens = 1024 with pinned Hold.
            const CoalesceAttach a102 = coal.poll_attach(102);
            CHECK(a102.state == AttachState::promoted_to_leader);
            CHECK(a102.attach_position == 1024);
            REQUIRE(a102.hold != nullptr);
            CHECK(a102.hold->objects().size() == 3u);  // blocks 512, 1024 + point 1024

            // F1 (101) and F3 (103) stay waiting, re-homed onto F2 (102).
            CHECK(coal.poll_attach(101).state == AttachState::waiting);
            CHECK(coal.poll_attach(103).state == AttachState::waiting);
            CHECK(coal.leader_target_boundary(102) == std::optional<std::int64_t>{2048});

            // F2 acks its promotion hold, continues prefill, publishes 2048 then 3072.
            coal.ack_attach(102);
            coal.on_leader_progress(102, 2048, publish_test_hold(store, base, 2048));
            CHECK(coal.poll_attach(101).state == AttachState::ready);
            CHECK(coal.poll_attach(101).attach_position == 2048);
            CHECK(coal.poll_attach(103).state == AttachState::waiting);
            CHECK(coal.leader_target_boundary(102) == std::optional<std::int64_t>{3072});
            coal.ack_attach(101);

            coal.on_leader_progress(102, 3072, publish_test_hold(store, base, 3072));
            CHECK(coal.poll_attach(103).state == AttachState::ready);
            CHECK(coal.poll_attach(103).attach_position == 3072);
            coal.ack_attach(103);
            coal.complete_leader(102);
            CHECK(coal.stats().active_holds == 0);
            CHECK(coal.stats().tokens_saved == 2048 + 3072);
        }

        SUBCASE("fail_leader falls back to standalone when lone follower has 0 published tokens") {
            PrefillCoalescer coal;
            REQUIRE(coal.register_inflight(200, base).role == CoalesceRole::leader);
            REQUIRE(
                coal.register_inflight(201, make_with_shared_prefix(base, 2048, 2500, 80000)).role ==
                CoalesceRole::follower);

            coal.fail_leader(200);
            const CoalesceAttach a201 = coal.poll_attach(201);
            CHECK(a201.state == AttachState::fallback_standalone);
            CHECK(a201.attach_position == 0);
            CHECK(a201.hold == nullptr);
            coal.ack_attach(201);
            CHECK(coal.stats().active_holds == 0);
            CHECK(coal.stats().leader_promotions == 0);
        }

        SUBCASE("fail_leader promotes when >= 2 followers wait, and complete_leader wakes skipped followers") {
            PrefillCoalescer coal;
            REQUIRE(coal.register_inflight(300, base).role == CoalesceRole::leader);
            REQUIRE(
                coal.register_inflight(301, make_with_shared_prefix(base, 1024, 1500, 81000)).role ==
                CoalesceRole::follower);
            REQUIRE(
                coal.register_inflight(302, make_with_shared_prefix(base, 2048, 2500, 82000)).role ==
                CoalesceRole::follower);

            // 2 waiting followers -> promote 302 (longest prefix), re-home 301.
            coal.fail_leader(300);
            CHECK(coal.stats().leader_promotions == 1);
            CHECK(coal.poll_attach(302).state == AttachState::promoted_to_leader);
            CHECK(coal.poll_attach(302).attach_position == 0);
            CHECK(coal.poll_attach(301).state == AttachState::waiting);
            coal.ack_attach(302);

            // Promoted leader completes without publishing 1024 -> 301 falls back cleanly.
            coal.complete_leader(302);
            CHECK(coal.poll_attach(301).state == AttachState::fallback_standalone);
            coal.ack_attach(301);
            CHECK(coal.stats().active_holds == 0);
        }

        SUBCASE("late follower after recovery hold dropped gets attach_position 0 on cancel and fallback on fail") {
            // Path 1 of R1-1: L wakes F1 at 1024 (dropping latest_hold), then late F2 (P_shared=2048) joins.
            {
                PrefillCoalescer coal;
                REQUIRE(coal.register_inflight(400, base).role == CoalesceRole::leader);
                REQUIRE(
                    coal.register_inflight(401, make_with_shared_prefix(base, 1024, 1500, 83000)).role ==
                    CoalesceRole::follower);

                coal.on_leader_progress(400, 1024, publish_test_hold(store, base, 1024));
                CHECK(coal.poll_attach(401).state == AttachState::ready);
                coal.ack_attach(401);
                CHECK(coal.stats().active_holds == 0);  // leader recovery hold was dropped

                // Late follower F2 joins while L continues prefilling [1024, 4096).
                const CoalesceDecision d402 =
                    coal.register_inflight(402, make_with_shared_prefix(base, 2048, 2500, 84000));
                REQUIRE(d402.role == CoalesceRole::follower);
                CHECK(d402.shared_prefix_tokens == 2048);

                coal.cancel(400);
                const CoalesceAttach a402 = coal.poll_attach(402);
                CHECK(a402.state == AttachState::promoted_to_leader);
                CHECK(a402.attach_position == 0);
                CHECK(a402.hold == nullptr);
                coal.ack_attach(402);
                coal.complete_leader(402);
                CHECK(coal.stats().active_holds == 0);
            }
            {
                PrefillCoalescer coal;
                REQUIRE(coal.register_inflight(410, base).role == CoalesceRole::leader);
                REQUIRE(
                    coal.register_inflight(411, make_with_shared_prefix(base, 1024, 1500, 83100)).role ==
                    CoalesceRole::follower);

                coal.on_leader_progress(410, 1024, publish_test_hold(store, base, 1024));
                coal.ack_attach(411);
                REQUIRE(
                    coal.register_inflight(412, make_with_shared_prefix(base, 2048, 2500, 84100)).role ==
                    CoalesceRole::follower);

                // fail_leader with lone waiting follower and no reusable hold must fall back cleanly.
                coal.fail_leader(410);
                const CoalesceAttach a412 = coal.poll_attach(412);
                CHECK(a412.state == AttachState::fallback_standalone);
                CHECK(a412.attach_position == 0);
                CHECK(a412.hold == nullptr);
                coal.ack_attach(412);
                CHECK(coal.stats().active_holds == 0);
            }
        }

        SUBCASE("empty Hold progress does not hand out attach_position > 0 with null Hold on departure") {
            // Path 2 of R1-1: on_leader_progress with empty Hold{} leaves latest_hold null.
            {
                PrefillCoalescer coal;
                REQUIRE(coal.register_inflight(420, base).role == CoalesceRole::leader);
                REQUIRE(
                    coal.register_inflight(421, make_with_shared_prefix(base, 2048, 2500, 85000)).role ==
                    CoalesceRole::follower);

                coal.on_leader_progress(420, 1024, Hold{});
                coal.cancel(420);
                const CoalesceAttach a421 = coal.poll_attach(421);
                CHECK(a421.state == AttachState::promoted_to_leader);
                CHECK(a421.attach_position == 0);
                CHECK(a421.hold == nullptr);
                coal.ack_attach(421);
                coal.complete_leader(421);
                CHECK(coal.stats().active_holds == 0);
            }
            {
                PrefillCoalescer coal;
                REQUIRE(coal.register_inflight(430, base).role == CoalesceRole::leader);
                REQUIRE(
                    coal.register_inflight(431, make_with_shared_prefix(base, 2048, 2500, 85100)).role ==
                    CoalesceRole::follower);

                coal.on_leader_progress(430, 1024, Hold{});
                coal.fail_leader(430);
                const CoalesceAttach a431 = coal.poll_attach(431);
                CHECK(a431.state == AttachState::fallback_standalone);
                CHECK(a431.attach_position == 0);
                CHECK(a431.hold == nullptr);
                coal.ack_attach(431);
                CHECK(coal.stats().active_holds == 0);
            }
        }

        SUBCASE("promotion does not rewind a follower already restored past published_tokens") {
            // Path 3 of R1-1: F1 restored_pos = 1024, P_shared = 2048; L publishes 512 then cancels.
            PrefillCoalescer coal;
            REQUIRE(coal.register_inflight(440, base, /*restored_pos=*/0).role == CoalesceRole::leader);
            REQUIRE(
                coal.register_inflight(441, make_with_shared_prefix(base, 2048, 2500, 86000), /*restored_pos=*/1024)
                    .role == CoalesceRole::follower);

            coal.on_leader_progress(440, 512, publish_test_hold(store, base, 512));
            coal.cancel(440);

            const CoalesceAttach a441 = coal.poll_attach(441);
            CHECK(a441.state == AttachState::promoted_to_leader);
            CHECK(a441.attach_position == 0);
            CHECK(a441.hold == nullptr);
            coal.ack_attach(441);
            coal.complete_leader(441);
            CHECK(coal.stats().active_holds == 0);
        }

        SUBCASE("promotion falls back followers whose shared_prefix <= promoted leader restored_pos") {
            // R1-2: L (restored=0) cancels with F1 (restored=1536, P_shared=2048),
            // F2 (restored=0, P_shared=1024 <= 1536), and F3 (restored=0, P_shared=2048 > 1536).
            PrefillCoalescer coal;
            REQUIRE(coal.register_inflight(450, base, /*restored_pos=*/0).role == CoalesceRole::leader);
            REQUIRE(
                coal.register_inflight(451, make_with_shared_prefix(base, 2048, 2500, 87000), /*restored_pos=*/1536)
                    .role == CoalesceRole::follower);
            REQUIRE(
                coal.register_inflight(452, make_with_shared_prefix(base, 1024, 1500, 88000), /*restored_pos=*/0)
                    .role == CoalesceRole::follower);
            REQUIRE(
                coal.register_inflight(453, make_with_shared_prefix(base, 2048, 2600, 89000), /*restored_pos=*/0)
                    .role == CoalesceRole::follower);

            coal.cancel(450);

            // F1 (451) is promoted (largest P_shared=2048, earliest reg_seq).
            const CoalesceAttach a451 = coal.poll_attach(451);
            CHECK(a451.state == AttachState::promoted_to_leader);
            CHECK(a451.attach_position == 0);
            CHECK(a451.hold == nullptr);

            // F2 (452) has shared_prefix 1024 <= F1.restored_pos 1536 -> immediate fallback_standalone.
            const CoalesceAttach a452 = coal.poll_attach(452);
            CHECK(a452.state == AttachState::fallback_standalone);
            CHECK(a452.attach_position == 0);
            CHECK(a452.hold == nullptr);

            // F3 (453) has shared_prefix 2048 > F1.restored_pos 1536 -> stays re-homed on F1.
            CHECK(coal.poll_attach(453).state == AttachState::waiting);
            CHECK(coal.leader_target_boundary(451) == std::optional<std::int64_t>{2048});

            coal.ack_attach(451);
            coal.ack_attach(452);
            coal.on_leader_progress(451, 2048, publish_test_hold(store, base, 2048));
            CHECK(coal.poll_attach(453).state == AttachState::ready);
            CHECK(coal.poll_attach(453).attach_position == 2048);
            coal.ack_attach(453);
            coal.complete_leader(451);
            CHECK(coal.stats().active_holds == 0);
        }
    }

    TEST_CASE("PrefillCoalescer multi-threaded wait_attach / publish / cancel stress is deadlock- and leak-free") {
        PrefillCoalescer coal;
        Store store(make_test_ns(), Config{.host_bytes = 64u << 20, .block_tokens = 512, .sweeper = false});
        const auto base = make_tokens(2048, 5000);

        constexpr int kRounds = 60;
        constexpr int kThreads = 6;
        std::atomic<std::uint64_t> next_id{1};

        for (int round = 0; round < kRounds; ++round) {
            std::vector<std::thread> workers;
            workers.reserve(kThreads);
            std::atomic<int> ready_count{0};
            std::atomic<int> fallback_count{0};
            std::atomic<int> promoted_count{0};

            for (int t = 0; t < kThreads; ++t) {
                workers.emplace_back([&, t, round] {
                    const std::uint64_t rid = next_id.fetch_add(1, std::memory_order_relaxed);
                    const std::size_t shared = (t % 2 == 0) ? 1024u : 2048u;
                    const auto prompt = make_with_shared_prefix(
                        base, shared, 2048 + static_cast<std::size_t>(t * 17), 90000 + t * 1000);
                    const CoalesceDecision dec = coal.register_inflight(rid, prompt);

                    auto run_as_leader = [&](std::uint64_t id, std::int64_t start_pos) {
                        const int mode = (round + t) % 5;
                        if (mode == 0) {
                            coal.cancel(id);
                            return;
                        }
                        if (mode == 1) {
                            if (start_pos < 1024) {
                                coal.on_leader_progress(id, 1024, publish_test_hold(store, base, 1024));
                            }
                            coal.cancel(id);
                            return;
                        }
                        if (mode == 2) {
                            coal.fail_leader(id);
                            return;
                        }
                        while (const auto boundary = coal.leader_target_boundary(id)) {
                            if (*boundary <= start_pos) {
                                break;
                            }
                            coal.on_leader_progress(
                                id, *boundary, publish_test_hold(store, base, static_cast<std::int32_t>(*boundary)));
                        }
                        coal.complete_leader(id);
                    };

                    if (dec.role == CoalesceRole::leader) {
                        std::this_thread::yield();
                        run_as_leader(rid, 0);
                    } else if (dec.role == CoalesceRole::follower) {
                        // Occasionally cancel this follower from a helper thread while blocked in wait_attach().
                        std::thread canceller;
                        if ((round + t) % 7 == 0) {
                            canceller = std::thread([&coal, rid] {
                                std::this_thread::yield();
                                coal.cancel(rid);
                            });
                        }
                        const CoalesceAttach att = coal.wait_attach(rid);
                        if (canceller.joinable()) {
                            canceller.join();
                        }
                        if (att.attach_position > 0) {
                            CHECK(att.hold != nullptr);
                        }
                        if (att.state == AttachState::ready) {
                            CHECK(att.attach_position > 0);
                            CHECK(att.hold != nullptr);
                            ready_count.fetch_add(1, std::memory_order_relaxed);
                            coal.ack_attach(rid);
                        } else if (att.state == AttachState::promoted_to_leader) {
                            promoted_count.fetch_add(1, std::memory_order_relaxed);
                            coal.ack_attach(rid);
                            run_as_leader(rid, att.attach_position);
                        } else {
                            CHECK(att.state == AttachState::fallback_standalone);
                            CHECK(att.attach_position == 0);
                            CHECK(att.hold == nullptr);
                            fallback_count.fetch_add(1, std::memory_order_relaxed);
                            coal.ack_attach(rid);
                        }
                    }
                });
            }
            for (std::thread& th : workers) {
                th.join();
            }
            CHECK(coal.stats().active_holds == 0);
        }

        const CoalesceStats st = coal.stats();
        CHECK(st.active_holds == 0);
        CHECK(st.groups_formed > 0);
        CHECK(st.followers_coalesced > 0);
    }

    TEST_CASE(
        "MultiSessionScheduler + PromptCache + FakeBackend: 4 concurrent requests prefill shared prefix once "
        "with bit-identical outputs") {
        auto make_backend = [](QuietNotices& notices) {
            amiom::engine::Config cfg(amiom::engine::ConfigOptions{.fake = true});
            cfg.apply_set("sessions=4");
            cfg.apply_set("context_length=8192");
            cfg.apply_set("prefill.chunk_tokens=1024");
            cfg.apply_set("fake.kv_logits=true");
            cfg.apply_set("fake.salt=4242");
            cfg.apply_set("fake.eos_after=16");
            cfg.finish();
            return std::make_unique<amiom::engine::FakeBackend>(cfg, notices);
        };

        // 4 concurrent requests sharing P_shared = 2048 tokens + distinct 128-token suffixes.
        constexpr std::int64_t kShared = 2048;
        constexpr std::int64_t kSuffix = 128;
        constexpr std::int64_t kPromptLen = kShared + kSuffix;
        constexpr int kDecodeTokens = 6;
        const auto shared_prefix = make_tokens(kShared, 10);
        std::vector<std::vector<std::int32_t>> prompts(4);
        for (int i = 0; i < 4; ++i) {
            prompts[static_cast<std::size_t>(i)] =
                make_with_shared_prefix(shared_prefix, kShared, kPromptLen, 3 + ((i + 1) * 37) % 200);
            for (std::size_t j = 0; j < prompts[static_cast<std::size_t>(i)].size(); ++j) {
                prompts[static_cast<std::size_t>(i)][j] = 3 + (prompts[static_cast<std::size_t>(i)][j] % 250);
            }
        }
        // Keep shared prefix identical across all 4 prompts after modulo normalization.
        for (int i = 1; i < 4; ++i) {
            std::copy_n(prompts[0].begin(), kShared, prompts[static_cast<std::size_t>(i)].begin());
        }

        // Uncoalesced reference run.
        std::vector<std::vector<std::int32_t>> ref_outputs(4);
        {
            QuietNotices notices;
            auto backend = make_backend(notices);
            for (int i = 0; i < 4; ++i) {
                backend->reset(i);
                const auto& p = prompts[static_cast<std::size_t>(i)];
                for (std::size_t at = 0; at < p.size(); at += 1024) {
                    const std::size_t take = std::min<std::size_t>(1024, p.size() - at);
                    backend->prefill(i, std::span<const std::int32_t>(p).subspan(at, take), 0);
                }
                backend->end_prompt(i, true, kPromptLen);
                std::int32_t tok = 0;
                const amiom::engine::SampleRow sr0{.session = i, .sampling = {.temperature = 0.0f}, .step = 0};
                backend->sample(std::span(&sr0, 1), std::span(&tok, 1));
                ref_outputs[static_cast<std::size_t>(i)].push_back(tok);
                for (int step = 1; step < kDecodeTokens; ++step) {
                    const amiom::engine::Part part{
                        .session = i, .kind = amiom::engine::PartKind::decode, .ids = std::span(&tok, 1), .logits = {}};
                    backend->window(std::span(&part, 1));
                    const amiom::engine::SampleRow sr{
                        .session = i, .sampling = {.temperature = 0.0f}, .step = static_cast<std::uint64_t>(step)};
                    backend->sample(std::span(&sr, 1), std::span(&tok, 1));
                    ref_outputs[static_cast<std::size_t>(i)].push_back(tok);
                }
            }
        }

        // Coalesced run via MultiSessionScheduler + PrefillCoalescer + PromptCache.
        QuietNotices notices;
        auto backend = make_backend(notices);
        const amiom::engine::ModelInfo info = backend->info();
        amiom::engine::detail::PromptCache cache(
            amiom::engine::detail::PromptCache::Options{
                .host_bytes = 64u << 20,
                .ns = amiom::engine::detail::prompt_cache_ns(info.kv_identity, "", backend->kv_policy()->format()),
                .sessions = 4,
                .restore_ids = info.restore_ids,
                .smart_points = amiom::engine::SmartPointConfig{},
            },
            *backend->kv_policy());
        PrefillCoalescer coal;

        amiom::engine::MultiSessionSchedulerConfig scfg;
        scfg.max_sessions = 4;
        scfg.max_context_per_session = 8192;
        scfg.prefill_chunk_tokens = 1024;
        scfg.max_prefill_chunk_tokens = 2048;
        scfg.prefill_buckets = {1024, 2048};
        scfg.reproducible_mode = true;
        amiom::engine::MultiSessionScheduler sched(scfg);
        sched.set_prefill_coalescer(&coal);

        std::vector<std::int32_t> sessions(4, -1);
        std::vector<std::uint64_t> req_ids = {1001, 1002, 1003, 1004};
        for (int i = 0; i < 4; ++i) {
            const auto adm =
                sched.admit_with_coalescing(req_ids[static_cast<std::size_t>(i)], prompts[static_cast<std::size_t>(i)]);
            REQUIRE(adm.has_value());
            if (!(adm)) {
                std::abort();
            }
            sessions[static_cast<std::size_t>(i)] = adm->session;
            backend->reset(adm->session);
            if (i == 0) {
                CHECK(adm->decision.role == CoalesceRole::leader);
            } else {
                CHECK(adm->decision.role == CoalesceRole::follower);
                CHECK(adm->decision.shared_prefix_tokens == kShared);
            }
        }

        std::vector<std::vector<std::int32_t>> coal_outputs(4);
        std::vector<std::int32_t> last_tok(4, 0);
        std::vector<bool> prompt_done(4, false);
        std::uint64_t admission_seq = 1;

        while (true) {
            const amiom::engine::ScheduledStep step = sched.next_step();
            if (step.live_rows == 0) {
                break;
            }
            if (step.is_chunk) {
                const std::int32_t s = step.chunk_session;
                const auto idx = static_cast<std::size_t>(s);
                const auto ids =
                    std::span<const std::int32_t>(prompts[idx])
                        .subspan(static_cast<std::size_t>(step.chunk_first), static_cast<std::size_t>(step.chunk_rows));
                backend->prefill(s, ids, 0);
                sched.complete_step(step);
                const std::int64_t pos = backend->position(s);

                // Publish shared prefix if leader reached its target boundary.
                if (const auto target = coal.leader_target_boundary(req_ids[idx]); target && pos >= *target) {
                    Hold h = cache.publish_shared_prefix(*backend, s, prompts[idx], *target);
                    REQUIRE_FALSE(h.empty());
                    coal.on_leader_progress(req_ids[idx], *target, std::move(h));

                    // Wake followers and restore their KV from pinned Hold.
                    for (const auto& wake : sched.poll_coalesced_followers()) {
                        REQUIRE(wake.attach.state == AttachState::ready);
                        REQUIRE(wake.attach.attach_position == kShared);
                        const auto widx = static_cast<std::size_t>(wake.session);
                        REQUIRE(cache.restore_from_hold(
                            *backend, wake.session, prompts[widx], wake.attach, admission_seq++));
                        sched.advance_restored(wake.session, wake.attach.attach_position);
                        coal.ack_attach(wake.request_id);
                        sched.set_waiting(wake.session, false);
                    }
                }
                if (pos == kPromptLen) {
                    backend->end_prompt(s, true, kPromptLen);
                    coal.complete_leader(req_ids[idx]);
                    prompt_done[idx] = true;
                    std::int32_t tok = 0;
                    const amiom::engine::SampleRow sr{.session = s, .sampling = {.temperature = 0.0f}, .step = 0};
                    backend->sample(std::span(&sr, 1), std::span(&tok, 1));
                    coal_outputs[idx].push_back(tok);
                    last_tok[idx] = tok;
                }
            } else {
                std::vector<amiom::engine::Part> parts;
                std::vector<amiom::engine::SampleRow> srows;
                for (const auto& dr : step.decode_rows) {
                    const auto idx = static_cast<std::size_t>(dr.session);
                    parts.push_back(
                        {.session = dr.session,
                         .kind = amiom::engine::PartKind::decode,
                         .ids = std::span(&last_tok[idx], 1),
                         .logits = {}});
                    srows.push_back(
                        {.session = dr.session,
                         .sampling = {.temperature = 0.0f},
                         .step = static_cast<std::uint64_t>(coal_outputs[idx].size())});
                }
                backend->window(parts);
                std::vector<std::int32_t> sampled(srows.size(), 0);
                backend->sample(srows, sampled);
                sched.complete_step(step);
                for (std::size_t k = 0; k < step.decode_rows.size(); ++k) {
                    const std::int32_t s = step.decode_rows[k].session;
                    const auto idx = static_cast<std::size_t>(s);
                    last_tok[idx] = sampled[k];
                    coal_outputs[idx].push_back(sampled[k]);
                    if (static_cast<int>(coal_outputs[idx].size()) >= kDecodeTokens) {
                        sched.release(s);
                    }
                }
            }
        }

        // Verify [0, P_shared) was prefilled exactly once: leader started at 0 and ran 2176 tokens;
        // 3 followers started at 2048 and ran only 128 suffix tokens each.
        const amiom::engine::FakeRecord rec = backend->record();
        std::vector<std::size_t> prefilled_tokens(4, 0);
        for (const auto& ch : rec.chunks) {
            prefilled_tokens[static_cast<std::size_t>(ch.session)] += ch.length;
        }
        int prefills_from_zero = 0;
        int suffix_only_prefills = 0;
        for (const auto& pf : rec.prefills) {
            if (pf.start == 0) {
                ++prefills_from_zero;
                CHECK(prefilled_tokens[static_cast<std::size_t>(pf.session)] == static_cast<std::size_t>(kPromptLen));
            } else {
                ++suffix_only_prefills;
                CHECK(pf.start == kShared);
                CHECK(prefilled_tokens[static_cast<std::size_t>(pf.session)] == static_cast<std::size_t>(kSuffix));
            }
        }
        CHECK(prefills_from_zero == 1);
        CHECK(suffix_only_prefills == 3);

        const CoalesceStats st = coal.stats();
        CHECK(st.groups_formed == 1);
        CHECK(st.followers_coalesced == 3);
        CHECK(st.tokens_saved == static_cast<std::uint64_t>(3 * kShared));
        CHECK(st.active_holds == 0);

        // Bit-identical outputs across all 4 requests.
        for (int i = 0; i < 4; ++i) {
            CHECK(coal_outputs[static_cast<std::size_t>(i)] == ref_outputs[static_cast<std::size_t>(i)]);
        }
    }

    TEST_CASE("PromptCache + PrefillCoalescer Hold pinning prevents eviction under tight host_bytes pressure") {
        QuietNotices notices;
        amiom::engine::Config cfg(amiom::engine::ConfigOptions{.fake = true});
        cfg.apply_set("sessions=3");
        cfg.apply_set("context_length=4096");
        cfg.apply_set("fake.kv_logits=true");
        cfg.finish();
        amiom::engine::FakeBackend backend(cfg, notices);
        const auto* pol = backend.kv_policy();
        REQUIRE(pol != nullptr);

        // Compute exact charged size of 2 blocks (512, 1024) + 1 point (1024), plus room for 2 extra 4 KiB pages.
        auto page_up = [](std::uint64_t b) { return ((std::max<std::uint64_t>(b, 1) + 4095) / 4096) * 4096; };
        const std::uint64_t blk_charge = page_up(pol->rows_bytes(0, 512));
        const std::uint64_t pt_charge = page_up(pol->point_bytes(1024));
        const std::uint64_t tight_bytes = 2 * blk_charge + pt_charge + 2 * blk_charge;

        const amiom::engine::ModelInfo info = backend.info();
        amiom::engine::detail::PromptCache cache(
            amiom::engine::detail::PromptCache::Options{
                .host_bytes = tight_bytes,
                .ns = amiom::engine::detail::prompt_cache_ns(info.kv_identity, "", pol->format()),
                .sessions = 3,
                .restore_ids = info.restore_ids,
                .smart_points = amiom::engine::SmartPointConfig{},
            },
            *pol);
        PrefillCoalescer coal;

        auto prompt0 = make_tokens(1100, 10);
        for (std::int32_t& x : prompt0) {
            x = 3 + (x % 250);
        }
        auto prompt1 = make_with_shared_prefix(prompt0, 1024, 1100, 100);
        auto prompt2 = make_with_shared_prefix(prompt0, 1024, 1100, 150);

        REQUIRE(coal.register_inflight(1, prompt0).role == CoalesceRole::leader);
        REQUIRE(coal.register_inflight(2, prompt1).role == CoalesceRole::follower);
        REQUIRE(coal.register_inflight(3, prompt2).role == CoalesceRole::follower);

        backend.reset(0);
        backend.prefill(0, std::span<const std::int32_t>(prompt0).first(1024), 0);
        Hold h = cache.publish_shared_prefix(backend, 0, prompt0, 1024);
        REQUIRE_FALSE(h.empty());
        coal.on_leader_progress(1, 1024, std::move(h));
        CHECK(coal.stats().active_holds == 2);

        const Chain chain(cache.ns(), std::span<const std::int32_t>(prompt0).first(1024));
        const auto in_host = [&](ObjectKind k, Key key) {
            const auto o = cache.store()->object(k, key);
            return o && (o->object.tiers & amiom::prompt_cache::tier_bit(amiom::prompt_cache::Tier::host)) != 0;
        };

        // Flood the Store with unrelated commits to trigger eviction pressure.
        for (int wave = 0; wave < 4; ++wave) {
            auto unrelated = make_tokens(1024, 3 + wave * 31);
            for (std::int32_t& x : unrelated) {
                x = 3 + ((x + wave * 13) % 250);
            }
            const Chain uc(cache.ns(), unrelated);
            amiom::prompt_cache::Turn t{
                .id = "noise-" + std::to_string(wave), .chain = &uc, .prompt_tokens = 1024, .kv_tokens = 1024};
            auto b0 = cache.store()->allocate(pol->rows_bytes(0, 512));
            REQUIRE(b0.has_value());
            if (!(b0)) {
                std::abort();
            }
            t.objects.push_back({.kind = ObjectKind::block, .position = 512, .payload = std::move(*b0)});
            auto b1 = cache.store()->allocate(pol->rows_bytes(512, 1024));
            REQUIRE(b1.has_value());
            if (!(b1)) {
                std::abort();
            }
            t.objects.push_back({.kind = ObjectKind::block, .position = 1024, .payload = std::move(*b1)});
            cache.store()->commit(std::move(t));
        }
        CHECK(cache.store()->stats().evictions > 0);
        // Pinned blocks + point at 1024 survived every eviction wave.
        CHECK(in_host(ObjectKind::block, chain.at(512)));
        CHECK(in_host(ObjectKind::block, chain.at(1024)));
        CHECK(in_host(ObjectKind::point, chain.at(1024)));

        // Follower 2 attaches, restores, acks, and drops its local Hold; follower 3 still holds a pin.
        {
            const CoalesceAttach a2 = coal.poll_attach(2);
            REQUIRE(a2.state == AttachState::ready);
            backend.reset(1);
            REQUIRE(cache.restore_from_hold(backend, 1, prompt1, a2, 1));
            coal.ack_attach(2);
        }
        CHECK(coal.stats().active_holds == 1);
        const auto obj_p1024 = cache.store()->object(ObjectKind::point, chain.at(1024));
        REQUIRE(obj_p1024.has_value());
        if (!obj_p1024) {
            std::abort();
        }
        CHECK(obj_p1024->pinned);

        // Follower 3 cancels -> last Hold drops, active_holds == 0, objects unpin and become evictable.
        coal.cancel(3);
        CHECK(coal.stats().active_holds == 0);
        const auto obj_b512 = cache.store()->object(ObjectKind::block, chain.at(512));
        const auto obj_b1024 = cache.store()->object(ObjectKind::block, chain.at(1024));
        const auto obj_p1024_b = cache.store()->object(ObjectKind::point, chain.at(1024));
        REQUIRE(obj_b512.has_value());
        REQUIRE(obj_b1024.has_value());
        REQUIRE(obj_p1024_b.has_value());
        if (!obj_b512 || !obj_b1024 || !obj_p1024_b) {
            std::abort();
        }
        CHECK_FALSE(obj_b512->pinned);
        CHECK_FALSE(obj_b1024->pinned);
        CHECK_FALSE(obj_p1024_b->pinned);

        // Allocating tight_bytes worth of buffers now evicts the previously pinned blocks + point.
        std::vector<amiom::prompt_cache::Buffer> pressure;
        for (int k = 0; k < 4; ++k) {
            if (auto b = cache.store()->allocate(pol->rows_bytes(0, 512))) {
                pressure.push_back(std::move(*b));
            }
        }
        CHECK_FALSE(in_host(ObjectKind::point, chain.at(1024)));
        coal.complete_leader(1);
    }

    TEST_CASE(
        "MultiSessionScheduler + PromptCache: mid-prefill leader cancel promotes follower reusing published "
        "blocks with bit-identical outputs") {
        auto make_backend = [](QuietNotices& notices) {
            amiom::engine::Config cfg(amiom::engine::ConfigOptions{.fake = true});
            cfg.apply_set("sessions=4");
            cfg.apply_set("context_length=8192");
            cfg.apply_set("prefill.chunk_tokens=1024");
            cfg.apply_set("fake.kv_logits=true");
            cfg.apply_set("fake.salt=7777");
            cfg.apply_set("fake.eos_after=16");
            cfg.finish();
            return std::make_unique<amiom::engine::FakeBackend>(cfg, notices);
        };

        constexpr std::int64_t kMid = 1024;
        constexpr std::int64_t kShared = 2048;
        constexpr std::int64_t kSuffix = 128;
        constexpr std::int64_t kPromptLen = kShared + kSuffix;
        constexpr int kDecodeTokens = 4;

        std::vector<std::vector<std::int32_t>> prompts(4);
        prompts[0] = make_tokens(kPromptLen, 10);
        for (std::int32_t& x : prompts[0]) {
            x = 3 + (x % 250);
        }
        for (int i = 1; i < 4; ++i) {
            prompts[static_cast<std::size_t>(i)] =
                make_with_shared_prefix(prompts[0], kShared, kPromptLen, 3 + ((i * 53) % 200));
            for (std::size_t j = kShared; j < kPromptLen; ++j) {
                prompts[static_cast<std::size_t>(i)][j] = 3 + (prompts[static_cast<std::size_t>(i)][j] % 250);
            }
        }

        // Uncoalesced baseline for requests 1..3.
        std::vector<std::vector<std::int32_t>> ref_outputs(4);
        {
            QuietNotices notices;
            auto backend = make_backend(notices);
            for (int i = 1; i < 4; ++i) {
                backend->reset(i);
                const auto& p = prompts[static_cast<std::size_t>(i)];
                for (std::size_t at = 0; at < p.size(); at += 1024) {
                    backend->prefill(
                        i, std::span<const std::int32_t>(p).subspan(at, std::min<std::size_t>(1024, p.size() - at)), 0);
                }
                backend->end_prompt(i, true, kPromptLen);
                std::int32_t tok = 0;
                const amiom::engine::SampleRow sr0{.session = i, .sampling = {.temperature = 0.0f}, .step = 0};
                backend->sample(std::span(&sr0, 1), std::span(&tok, 1));
                ref_outputs[static_cast<std::size_t>(i)].push_back(tok);
                for (int step = 1; step < kDecodeTokens; ++step) {
                    const amiom::engine::Part part{
                        .session = i, .kind = amiom::engine::PartKind::decode, .ids = std::span(&tok, 1), .logits = {}};
                    backend->window(std::span(&part, 1));
                    const amiom::engine::SampleRow sr{
                        .session = i, .sampling = {.temperature = 0.0f}, .step = static_cast<std::uint64_t>(step)};
                    backend->sample(std::span(&sr, 1), std::span(&tok, 1));
                    ref_outputs[static_cast<std::size_t>(i)].push_back(tok);
                }
            }
        }

        // Live leader-cancel mid-prefill at kMid = 1024: follower 1 is promoted starting at 1024.
        QuietNotices notices;
        auto backend = make_backend(notices);
        const amiom::engine::ModelInfo info = backend->info();
        amiom::engine::detail::PromptCache cache(
            amiom::engine::detail::PromptCache::Options{
                .host_bytes = 64u << 20,
                .ns = amiom::engine::detail::prompt_cache_ns(info.kv_identity, "", backend->kv_policy()->format()),
                .sessions = 4,
                .restore_ids = info.restore_ids,
                .smart_points = amiom::engine::SmartPointConfig{},
            },
            *backend->kv_policy());
        PrefillCoalescer coal;

        amiom::engine::MultiSessionSchedulerConfig scfg;
        scfg.max_sessions = 4;
        scfg.max_context_per_session = 8192;
        scfg.prefill_chunk_tokens = 1024;
        scfg.max_prefill_chunk_tokens = 1024;
        scfg.prefill_buckets = {1024, 2048};
        scfg.reproducible_mode = true;
        amiom::engine::MultiSessionScheduler sched(scfg);
        sched.set_prefill_coalescer(&coal);

        const std::vector<std::uint64_t> req_ids = {2001, 2002, 2003, 2004};
        for (int i = 0; i < 4; ++i) {
            const auto adm =
                sched.admit_with_coalescing(req_ids[static_cast<std::size_t>(i)], prompts[static_cast<std::size_t>(i)]);
            REQUIRE(adm.has_value());
            if (!(adm)) {
                std::abort();
            }
            REQUIRE(adm->session == i);
            backend->reset(i);
        }

        std::vector<std::vector<std::int32_t>> outputs(4);
        std::vector<std::int32_t> last_tok(4, 0);
        std::uint64_t admission_seq = 1;
        bool leader_cancelled = false;

        auto drain_wakes = [&] {
            for (const auto& wake : sched.poll_coalesced_followers()) {
                const auto widx = static_cast<std::size_t>(wake.session);
                if (wake.attach.state == AttachState::ready || wake.attach.state == AttachState::promoted_to_leader) {
                    if (wake.attach.attach_position > 0) {
                        REQUIRE(cache.restore_from_hold(
                            *backend, wake.session, prompts[widx], wake.attach, admission_seq++));
                        sched.advance_restored(wake.session, wake.attach.attach_position);
                    }
                    coal.ack_attach(wake.request_id);
                    sched.set_waiting(wake.session, false);
                } else {
                    coal.ack_attach(wake.request_id);
                }
            }
        };

        while (true) {
            const amiom::engine::ScheduledStep step = sched.next_step();
            if (step.live_rows == 0) {
                break;
            }
            if (step.is_chunk) {
                const std::int32_t s = step.chunk_session;
                const auto idx = static_cast<std::size_t>(s);
                const auto ids =
                    std::span<const std::int32_t>(prompts[idx])
                        .subspan(static_cast<std::size_t>(step.chunk_first), static_cast<std::size_t>(step.chunk_rows));
                backend->prefill(s, ids, 0);
                sched.complete_step(step);
                const std::int64_t pos = backend->position(s);

                // Cancel original leader 0 right after publishing [0, 1024).
                if (s == 0 && !leader_cancelled && pos == kMid) {
                    Hold mid_hold = cache.publish_shared_prefix(*backend, 0, prompts[0], kMid);
                    REQUIRE_FALSE(mid_hold.empty());
                    coal.on_leader_progress(req_ids[0], kMid, std::move(mid_hold));
                    backend->end_prompt(0, false, kPromptLen);
                    sched.release(0);  // triggers coal.cancel(req_ids[0]) and promotes session 1!
                    leader_cancelled = true;
                    drain_wakes();
                    continue;
                }

                if (const auto target = coal.leader_target_boundary(req_ids[idx]); target && pos >= *target) {
                    Hold h = cache.publish_shared_prefix(*backend, s, prompts[idx], *target);
                    REQUIRE_FALSE(h.empty());
                    coal.on_leader_progress(req_ids[idx], *target, std::move(h));
                    drain_wakes();
                }

                if (pos == kPromptLen) {
                    backend->end_prompt(s, true, kPromptLen);
                    coal.complete_leader(req_ids[idx]);
                    std::int32_t tok = 0;
                    const amiom::engine::SampleRow sr{.session = s, .sampling = {.temperature = 0.0f}, .step = 0};
                    backend->sample(std::span(&sr, 1), std::span(&tok, 1));
                    outputs[idx].push_back(tok);
                    last_tok[idx] = tok;
                }
            } else {
                std::vector<amiom::engine::Part> parts;
                std::vector<amiom::engine::SampleRow> srows;
                for (const auto& dr : step.decode_rows) {
                    const auto idx = static_cast<std::size_t>(dr.session);
                    parts.push_back(
                        {.session = dr.session,
                         .kind = amiom::engine::PartKind::decode,
                         .ids = std::span(&last_tok[idx], 1),
                         .logits = {}});
                    srows.push_back(
                        {.session = dr.session,
                         .sampling = {.temperature = 0.0f},
                         .step = static_cast<std::uint64_t>(outputs[idx].size())});
                }
                backend->window(parts);
                std::vector<std::int32_t> sampled(srows.size(), 0);
                backend->sample(srows, sampled);
                sched.complete_step(step);
                for (std::size_t k = 0; k < step.decode_rows.size(); ++k) {
                    const std::int32_t s = step.decode_rows[k].session;
                    const auto idx = static_cast<std::size_t>(s);
                    last_tok[idx] = sampled[k];
                    outputs[idx].push_back(sampled[k]);
                    if (static_cast<int>(outputs[idx].size()) >= kDecodeTokens) {
                        sched.release(s);
                    }
                }
            }
        }

        CHECK(leader_cancelled);
        const CoalesceStats st = coal.stats();
        CHECK(st.leader_cancels == 1);
        CHECK(st.leader_promotions == 1);
        CHECK(st.active_holds == 0);

        // Verify session 1 resumed from already_published_tokens = 1024 (never re-prefilled [0, 1024))
        // and sessions 2 & 3 started at 2048.
        const amiom::engine::FakeRecord rec = backend->record();
        std::vector<std::size_t> prefilled_tokens(4, 0);
        for (const auto& ch : rec.chunks) {
            prefilled_tokens[static_cast<std::size_t>(ch.session)] += ch.length;
        }
        for (const auto& pf : rec.prefills) {
            if (pf.session == 0) {
                CHECK_FALSE(pf.completed);
                CHECK(pf.start == 0);
                CHECK(prefilled_tokens[0] == static_cast<std::size_t>(kMid));
            } else if (pf.session == 1) {
                CHECK(pf.completed);
                CHECK(pf.start == kMid);
                CHECK(prefilled_tokens[1] == static_cast<std::size_t>(kPromptLen - kMid));
            } else {
                CHECK(pf.completed);
                CHECK(pf.start == kShared);
                CHECK(prefilled_tokens[static_cast<std::size_t>(pf.session)] == static_cast<std::size_t>(kSuffix));
            }
        }

        // Bit-identical outputs for all 3 surviving requests.
        for (int i = 1; i < 4; ++i) {
            CHECK(outputs[static_cast<std::size_t>(i)] == ref_outputs[static_cast<std::size_t>(i)]);
        }
    }

    TEST_CASE("PromptCache::publish_shared_prefix recovers from self-eviction under tight host_bytes") {
        QuietNotices notices;
        amiom::engine::Config cfg(amiom::engine::ConfigOptions{.fake = true});
        cfg.apply_set("sessions=2");
        cfg.apply_set("context_length=4096");
        cfg.apply_set("fake.kv_logits=true");
        cfg.finish();
        amiom::engine::FakeBackend backend(cfg, notices);
        const auto* pol = backend.kv_policy();
        REQUIRE(pol != nullptr);

        auto page_up = [](std::uint64_t b) { return ((std::max<std::uint64_t>(b, 1) + 4095) / 4096) * 4096; };
        const std::uint64_t blk_charge = page_up(pol->rows_bytes(0, 512));
        const std::uint64_t pt_charge = page_up(pol->point_bytes(1024));
        // Exact capacity for block@512 + block@1024 + point@1024 (zero spare room).
        const std::uint64_t exact_bytes = 2 * blk_charge + pt_charge;

        const amiom::engine::ModelInfo info = backend.info();
        amiom::engine::detail::PromptCache cache(
            amiom::engine::detail::PromptCache::Options{
                .host_bytes = exact_bytes,
                .ns = amiom::engine::detail::prompt_cache_ns(info.kv_identity, "", pol->format()),
                .sessions = 2,
                .restore_ids = info.restore_ids,
                .smart_points = amiom::engine::SmartPointConfig{},
            },
            *pol);

        auto prompt = make_tokens(1100, 10);
        for (std::int32_t& x : prompt) {
            x = 3 + (x % 250);
        }
        backend.reset(0);
        backend.prefill(0, std::span<const std::int32_t>(prompt).first(1024), 0);

        // Pre-populate store with unpinned block@512 (oldest, first eviction victim) plus newer filler blocks
        // filling the remaining exact_bytes capacity.
        const Chain chain(cache.ns(), std::span<const std::int32_t>(prompt).first(1024));
        {
            auto b0 = cache.store()->allocate(pol->rows_bytes(0, 512));
            REQUIRE(b0.has_value());
            if (!(b0)) {
                std::abort();
            }
            backend.read_rows(0, 0, 512, b0->span());
            amiom::prompt_cache::Turn t0{
                .id = "seed-prefix", .chain = &chain, .prompt_tokens = 1024, .kv_tokens = 1024};
            t0.objects.push_back({.kind = ObjectKind::block, .position = 512, .payload = std::move(*b0)});
            cache.store()->commit(std::move(t0));
        }
        {
            auto noise = make_tokens(1024, 99);
            for (std::int32_t& x : noise) {
                x = 3 + (x % 250);
            }
            const Chain nc(cache.ns(), noise);
            amiom::prompt_cache::Turn tn{.id = "filler", .chain = &nc, .prompt_tokens = 1024, .kv_tokens = 1024};
            auto nb0 = cache.store()->allocate(pol->rows_bytes(0, 512));
            REQUIRE(nb0.has_value());
            if (!(nb0)) {
                std::abort();
            }
            tn.objects.push_back({.kind = ObjectKind::block, .position = 512, .payload = std::move(*nb0)});
            auto np = cache.store()->allocate(pol->point_bytes(1024));
            REQUIRE(np.has_value());
            if (!(np)) {
                std::abort();
            }
            tn.points.push_back({.position = 1024, .kind = amiom::prompt_cache::PointKind::prompt_end});
            tn.objects.push_back({.kind = ObjectKind::point, .position = 1024, .payload = std::move(*np)});
            cache.store()->commit(std::move(tn));
        }
        REQUIRE(cache.store()->object(ObjectKind::block, chain.at(512)).has_value());
        {
            const auto obj_b512_c = cache.store()->object(ObjectKind::block, chain.at(512));
            REQUIRE(obj_b512_c.has_value());
            if (!obj_b512_c) {
                std::abort();
            }
            REQUIRE_FALSE(obj_b512_c->pinned);
        }

        // Publishing 1024 must survive self-eviction of the old unpinned block@512 and return a full host Hold.
        Hold h = cache.publish_shared_prefix(backend, 0, prompt, 1024);
        REQUIRE_FALSE(h.empty());
        REQUIRE(h.objects().size() == 3u);
        for (const auto& o : h.objects()) {
            CHECK(o.host != nullptr);
        }

        backend.reset(1);
        const CoalesceAttach att{
            .state = AttachState::ready,
            .attach_position = 1024,
            .hold = std::make_shared<Hold>(std::move(h)),
        };
        CHECK(cache.restore_from_hold(backend, 1, prompt, att, 1));
    }

    TEST_CASE("PromptCache::restore_from_hold rejects malformed Hold block with position < kBlock without throwing") {
        QuietNotices notices;
        amiom::engine::Config cfg(amiom::engine::ConfigOptions{.fake = true});
        cfg.apply_set("sessions=2");
        cfg.apply_set("context_length=4096");
        cfg.finish();
        amiom::engine::FakeBackend backend(cfg, notices);
        const auto* pol = backend.kv_policy();
        REQUIRE(pol != nullptr);

        const amiom::engine::ModelInfo info = backend.info();
        amiom::engine::detail::PromptCache cache(
            amiom::engine::detail::PromptCache::Options{
                .host_bytes = 16u << 20,
                .ns = amiom::engine::detail::prompt_cache_ns(info.kv_identity, "", pol->format()),
                .sessions = 2,
                .restore_ids = info.restore_ids,
            },
            *pol);

        // Build a Hold from a 256-token-block Store at position 512 (carries block@256 < 512 alongside block@512).
        const Key bad_ns = amiom::prompt_cache::namespace_key(
            {.files = {{"bad-block", "01"}}, .host_form = "host", .block_tokens = 256});
        Store bad_store(bad_ns, Config{.host_bytes = 16u << 20, .block_tokens = 256, .sweeper = false});
        const auto prompt = make_tokens(600, 10);
        const Chain bad_chain(bad_ns, std::span<const std::int32_t>(prompt).first(512));
        std::vector<NewObject> objs;
        auto b256 = bad_store.allocate(64);
        REQUIRE(b256.has_value());
        if (!(b256)) {
            std::abort();
        }
        objs.push_back({.kind = ObjectKind::block, .position = 256, .payload = std::move(*b256)});
        auto b512 = bad_store.allocate(pol->rows_bytes(0, 512));
        REQUIRE(b512.has_value());
        if (!(b512)) {
            std::abort();
        }
        objs.push_back({.kind = ObjectKind::block, .position = 512, .payload = std::move(*b512)});
        auto p512 = bad_store.allocate(pol->point_bytes(512));
        REQUIRE(p512.has_value());
        if (!(p512)) {
            std::abort();
        }
        objs.push_back({.kind = ObjectKind::point, .position = 512, .payload = std::move(*p512)});
        Hold bad_hold = bad_store.publish_pinned(bad_chain, 512, std::move(objs));
        REQUIRE_FALSE(bad_hold.empty());

        const CoalesceAttach att{
            .state = AttachState::ready,
            .attach_position = 512,
            .hold = std::make_shared<Hold>(std::move(bad_hold)),
        };
        backend.reset(1);
        bool ok = true;
        CHECK_NOTHROW(ok = cache.restore_from_hold(backend, 1, prompt, att, 1));
        CHECK_FALSE(ok);
    }

    TEST_CASE("MultiSessionScheduler dynamically cuts leader chunks to PrefillCoalescer target boundaries") {
        Store store(make_test_ns(), Config{.host_bytes = 1u << 20, .block_tokens = 512, .sweeper = false});
        PrefillCoalescer coal;

        amiom::engine::MultiSessionSchedulerConfig scfg;
        scfg.max_sessions = 4;
        scfg.max_context_per_session = 4096;
        scfg.prefill_chunk_tokens = 2048;
        scfg.max_prefill_chunk_tokens = 2048;
        scfg.prefill_buckets = {512, 1024, 1536, 2048};
        scfg.reproducible_mode = true;
        amiom::engine::MultiSessionScheduler sched(scfg);
        sched.set_prefill_coalescer(&coal);

        const auto base = make_tokens(3072, 100);
        const auto f_2048 = make_with_shared_prefix(base, 2048, 2560, 50000);
        const auto f_1024 = make_with_shared_prefix(base, 1024, 2048, 60000);
        const auto f_2560 = make_with_shared_prefix(base, 2560, 2800, 70000);

        const auto adm_l = sched.admit_with_coalescing(1, base);
        REQUIRE(adm_l.has_value());
        if (!(adm_l)) {
            std::abort();
        }
        REQUIRE(adm_l->decision.role == CoalesceRole::leader);

        // Without followers, full 2048-token chunk is scheduled.
        const auto step_no_followers = sched.next_step();
        CHECK(step_no_followers.is_chunk);
        CHECK(step_no_followers.chunk_first == 0);
        CHECK(step_no_followers.chunk_rows == 2048);

        // Admit staggered followers at 2048 and 1024 -> leader chunk shortens to 1024.
        const auto adm_f2 = sched.admit_with_coalescing(2, f_2048);
        const auto adm_f1 = sched.admit_with_coalescing(3, f_1024);
        REQUIRE(adm_f2.has_value());
        if (!(adm_f2)) {
            std::abort();
        }
        REQUIRE(adm_f1.has_value());
        if (!(adm_f1)) {
            std::abort();
        }
        REQUIRE(adm_f2->decision.shared_prefix_tokens == 2048);
        REQUIRE(adm_f1->decision.shared_prefix_tokens == 1024);

        const auto step1 = sched.next_step();
        CHECK(step1.is_chunk);
        CHECK(step1.chunk_session == adm_l->session);
        CHECK(step1.chunk_first == 0);
        CHECK(step1.chunk_rows == 1024);

        // Complete [0, 1024) and notify coalescer WITHOUT any manual scheduler sync call:
        // next_step() must still cut at follower 2's 2048 boundary (1024 rows, not 2048).
        sched.complete_step(step1);
        coal.on_leader_progress(1, 1024, publish_test_hold(store, base, 1024));
        const auto wakes = sched.poll_coalesced_followers();
        REQUIRE(wakes.size() == 1u);
        CHECK(wakes[0].request_id == 3);
        coal.ack_attach(3);

        const auto step2 = sched.next_step();
        CHECK(step2.is_chunk);
        CHECK(step2.chunk_session == adm_l->session);
        CHECK(step2.chunk_first == 1024);
        CHECK(step2.chunk_rows == 1024);

        // Releasing follower 2 removes the 2048 boundary -> leader resumes full 2048-token chunk [1024, 3072).
        sched.release(adm_f2->session);
        const auto step_after_release = sched.next_step();
        CHECK(step_after_release.is_chunk);
        CHECK(step_after_release.chunk_first == 1024);
        CHECK(step_after_release.chunk_rows == 2048);

        // Direct coalescer register/cancel and user set_cut_boundary compose cleanly via min().
        const CoalesceDecision d4 = coal.register_inflight(4, f_2560);
        REQUIRE(d4.role == CoalesceRole::follower);
        REQUIRE(d4.shared_prefix_tokens == 2560);
        CHECK(sched.next_step().chunk_rows == 1536);

        sched.set_cut_boundary(adm_l->session, 1536);
        CHECK(sched.next_step().chunk_rows == 512);

        sched.set_cut_boundary(adm_l->session, std::nullopt);
        CHECK(sched.next_step().chunk_rows == 1536);

        coal.cancel(4);
        CHECK(sched.next_step().chunk_rows == 2048);
        CHECK(coal.stats().active_holds == 0);
    }
}

#ifdef AMIOM_WITH_DEVICE_RUNNER

#include <chrono>

#include "amiom/device.hpp"
#include "amiom/engine/multi_session_runner.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/graph_runner.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/model/layer_table.hpp"
#include "support/synthetic_6l_fixture.hpp"

namespace {

using amiom::engine::ExecuteStepOptions;
using amiom::engine::MultiSessionRunner;
using amiom::engine::MultiSessionScheduler;
using amiom::engine::MultiSessionSchedulerConfig;
using amiom::engine::ScheduledStep;
using amiom::engine::StepExecutionResult;
using amiom::model::Backbone;
using amiom::model::BackboneWeights;
using amiom::model::BaselineColdExpertConfig;
using amiom::model::BaselineColdExpertHook;
using amiom::model::GraphBucketConfig;
using amiom::model::GraphRunner;
using amiom::model::KvCache;
using amiom::model::KvCacheConfig;
using amiom::model::KvMode;
using amiom::test::engine::extract_row_logits_bf16;
using amiom::test::engine::make_synthetic_6l_weights;
using amiom::test::engine::max_bf16_abs_diff;

// Test-local device-to-device Session KV prefix copy over [0, prefix_tokens): copies SWA session rings,
// Global compressed KV, Index K, and ratio-2 compressor carry state via amiom::copy_peer(), then marks
// dst_s restored on KvCache. Avoids RESTORE-AND-E2E KvIo dependency while verifying live GPU coalescing.
void copy_session_kv_prefix(KvCache& kv, int src_s, int dst_s, std::int64_t prefix_tokens, amiom::Stream& stream) {
    const auto& lt = kv.layer_table();
    const auto& args = lt.args();

    // 1. All n_layers SWA session rings.
    const auto swa_slots = static_cast<std::size_t>(lt.session_ring_slots());
    const std::size_t swa_row_bytes = kv.swa_row_bytes();
    const auto src_swa_off = static_cast<std::size_t>(lt.session_ring_offset(src_s)) * swa_row_bytes;
    const auto dst_swa_off = static_cast<std::size_t>(lt.session_ring_offset(dst_s)) * swa_row_bytes;
    for (int l = 0; l < args.n_layers; ++l) {
        const amiom::Tensor ring = kv.swa_ring(0, l);
        const amiom::Shape view_shape{swa_slots, ring.shape()[1]};
        const amiom::Tensor src_v = ring.view(src_swa_off, view_shape, ring.dtype());
        amiom::Tensor dst_v = ring.view(dst_swa_off, view_shape, ring.dtype());
        amiom::copy_peer(src_v, dst_v, stream);
    }

    // 2. Per-KvGroup compressed KV, Index K, and ratio-2 compressor carry state.
    const auto groups = lt.groups();
    for (std::size_t g_idx = 0; g_idx < groups.size(); ++g_idx) {
        const auto& g = groups[g_idx];
        if (g.ratio <= 0) {
            continue;
        }
        const auto rows = static_cast<std::size_t>(prefix_tokens / g.ratio);
        REQUIRE(rows > 0u);

        const amiom::Tensor ckv = kv.compressed_kv(0, static_cast<int>(g_idx));
        const std::size_t ckv_row_bytes = kv.compressed_kv_row_bytes();
        const auto src_ckv_off = static_cast<std::size_t>(src_s * g.stride) * ckv_row_bytes;
        const auto dst_ckv_off = static_cast<std::size_t>(dst_s * g.stride) * ckv_row_bytes;
        const amiom::Shape ckv_shape{rows, ckv.shape()[1]};
        const amiom::Tensor src_ckv = ckv.view(src_ckv_off, ckv_shape, ckv.dtype());
        amiom::Tensor dst_ckv = ckv.view(dst_ckv_off, ckv_shape, ckv.dtype());
        amiom::copy_peer(src_ckv, dst_ckv, stream);

        const amiom::Tensor ik = kv.index_k(0, g.source);
        const std::size_t ik_row_bytes = kv.index_k_row_bytes();
        const auto src_ik_off = static_cast<std::size_t>(src_s * g.stride) * ik_row_bytes;
        const auto dst_ik_off = static_cast<std::size_t>(dst_s * g.stride) * ik_row_bytes;
        const amiom::Shape ik_shape{rows, ik.shape()[1]};
        const amiom::Tensor src_ik = ik.view(src_ik_off, ik_shape, ik.dtype());
        amiom::Tensor dst_ik = ik.view(dst_ik_off, ik_shape, ik.dtype());
        amiom::copy_peer(src_ik, dst_ik, stream);

        if (g.ratio == 2) {
            const amiom::Tensor cst = kv.compressor_state(0, g.source);
            const std::size_t cst_row_bytes = kv.compressor_state_bytes();
            const auto src_cst_off =
                static_cast<std::size_t>(amiom::models::deepseek::compressor_carry_slot(src_s, 0)) * cst_row_bytes;
            const auto dst_cst_off =
                static_cast<std::size_t>(amiom::models::deepseek::compressor_carry_slot(dst_s, 0)) * cst_row_bytes;
            const amiom::Shape cst_shape{
                static_cast<std::size_t>(amiom::models::deepseek::kCompressorCarrySlotsPerSession), cst.shape()[1]};
            const amiom::Tensor src_cst = cst.view(src_cst_off, cst_shape, cst.dtype());
            amiom::Tensor dst_cst = cst.view(dst_cst_off, cst_shape, cst.dtype());
            amiom::copy_peer(src_cst, dst_cst, stream);
        }
    }

    kv.on_restored(dst_s, prefix_tokens, /*with_point=*/true);
}

}  // namespace

TEST_SUITE("device") {
    // Note: first HIP device init in a process triggers ~61 MiB one-time ROCm COMGR fatbin extraction in $TMPDIR
    // (0 B written by the test itself; within the 8-64 MiB per-case band).
    // Disk writes (~61 MiB): ROCm libamd_comgr fatbin/JIT temp files in $TMPDIR on first hipBLASLt/rocBLAS init.
    TEST_CASE(
        "device_prefill_coalescing: >= 1.8x wall-time speedup, exact BF16 logit parity, and live leader-cancel "
        "recovery") {
        amiom::Device dev(0);
        const BackboneWeights bw = make_synthetic_6l_weights(dev);
        Backbone backbone(bw, /*max_rope_positions=*/4608);
        BaselineColdExpertHook cold_hook(
            nullptr, bw.expert_slots, bw.args, &dev, BaselineColdExpertConfig{.staging_slots = 1, .max_rows = 2048});

        KvCache kv(
            bw.args,
            {&dev},
            KvCacheConfig{
                .world_size = 1,
                .max_sessions = 4,
                .context_length = 4608,
                .chunk_tokens = 2048,
                .mode = KvMode::CompactFp4Fp8,
            });
        GraphRunner graph_runner(
            backbone,
            kv,
            GraphBucketConfig{
                .decode_buckets = {1, 2, 4},
                .prefill_buckets = {64, 2048},
                .enable_graphs = true,
                .poison_pad_rows = true,
                .max_decode_logit_rows = 4,
                .max_prefill_logit_rows = 1,
            });

        constexpr std::int64_t kShared = 4096;
        constexpr std::int64_t kSuffix = 64;
        constexpr std::int64_t kPromptLen = kShared + kSuffix;

        std::vector<std::vector<std::int32_t>> prompts(4, std::vector<std::int32_t>(kPromptLen));
        for (std::int64_t i = 0; i < kShared; ++i) {
            const std::int32_t tok = static_cast<std::int32_t>((i * 17 + 5) % bw.args.vocab_size);
            for (int r = 0; r < 4; ++r) {
                prompts[static_cast<std::size_t>(r)][static_cast<std::size_t>(i)] = tok;
            }
        }
        for (int r = 0; r < 4; ++r) {
            for (std::int64_t i = kShared; i < kPromptLen; ++i) {
                prompts[static_cast<std::size_t>(r)][static_cast<std::size_t>(i)] = static_cast<std::int32_t>(
                    (static_cast<std::size_t>(r + 1) * 31u + (i - kShared) * 13u + 7u) % bw.args.vocab_size);
            }
        }

        auto make_sched_cfg = [] {
            MultiSessionSchedulerConfig sc;
            sc.max_sessions = 4;
            sc.max_context_per_session = 4608;
            sc.prefill_chunk_tokens = 2048;
            sc.max_prefill_chunk_tokens = 2048;
            sc.decode_buckets = {1, 2, 4};
            sc.prefill_buckets = {64, 2048};
            sc.reproducible_mode = true;
            return sc;
        };

        // Warmup both prefill buckets (2048 and 64) before timing so ROCm/hipBLASLt init does not skew speedup.
        {
            MultiSessionScheduler warm_sched(make_sched_cfg());
            MultiSessionRunner warm_runner(warm_sched, graph_runner, kv);
            warm_runner.reset_session(0);
            REQUIRE(warm_sched.admit(1, 2048 + 64, 0).has_value());
            while (true) {
                const ScheduledStep st = warm_sched.next_step();
                if (!st.is_chunk) {
                    break;
                }
                const auto toks =
                    std::span<const std::int32_t>(prompts[0])
                        .subspan(static_cast<std::size_t>(st.chunk_first), static_cast<std::size_t>(st.chunk_rows));
                (void)warm_runner.execute_step(st, toks, cold_hook);
            }
            dev.compute_stream().synchronize();
        }

        // 1. Uncoalesced baseline: 4 concurrent identical-prefix requests prefill [0, 4160) independently.
        std::vector<std::vector<std::uint16_t>> uncoalesced_logits(4);
        double uncoalesced_ms = 0.0;
        {
            MultiSessionScheduler sched(make_sched_cfg());
            MultiSessionRunner runner(sched, graph_runner, kv);
            for (int r = 0; r < 4; ++r) {
                runner.reset_session(r);
                const auto s = sched.admit(static_cast<std::uint64_t>(r) + 1u, kPromptLen, 0);
                REQUIRE(s.has_value());
                REQUIRE(*s == r);
            }
            dev.compute_stream().synchronize();
            const auto t0 = std::chrono::steady_clock::now();
            while (true) {
                const ScheduledStep st = sched.next_step();
                if (!st.is_chunk) {
                    break;
                }
                const std::int32_t s = st.chunk_session;
                const auto toks =
                    std::span<const std::int32_t>(prompts[static_cast<std::size_t>(s)])
                        .subspan(static_cast<std::size_t>(st.chunk_first), static_cast<std::size_t>(st.chunk_rows));
                const bool is_last_chunk = (st.chunk_first + st.chunk_rows == kPromptLen);
                ExecuteStepOptions opts;
                opts.project_chunk_last_logit = is_last_chunk;
                opts.compute_argmax = is_last_chunk;
                const StepExecutionResult res = runner.execute_step(st, toks, cold_hook, opts);
                if (is_last_chunk) {
                    uncoalesced_logits[static_cast<std::size_t>(s)] =
                        extract_row_logits_bf16(res.logits_rank0, 0, bw.args.vocab_size);
                    sched.set_waiting(s, true);
                }
            }
            dev.compute_stream().synchronize();
            uncoalesced_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }

        // 2. Coalesced run: leader prefills [0, 4096) once, D2D-copies to followers 1..3, all 4 run [4096, 4160).
        std::vector<std::vector<std::uint16_t>> coalesced_logits(4);
        double coalesced_ms = 0.0;
        {
            Store store(make_test_ns(), Config{.host_bytes = 1u << 20, .block_tokens = 512, .sweeper = false});
            PrefillCoalescer coal;
            MultiSessionScheduler sched(make_sched_cfg());
            sched.set_prefill_coalescer(&coal);
            MultiSessionRunner runner(sched, graph_runner, kv);
            const std::vector<std::uint64_t> req_ids = {101, 102, 103, 104};

            for (int r = 0; r < 4; ++r) {
                runner.reset_session(r);
                const auto adm = sched.admit_with_coalescing(
                    req_ids[static_cast<std::size_t>(r)], prompts[static_cast<std::size_t>(r)]);
                REQUIRE(adm.has_value());
                if (!(adm)) {
                    std::abort();
                }
                REQUIRE(adm->session == r);
                if (r == 0) {
                    CHECK(adm->decision.role == CoalesceRole::leader);
                } else {
                    CHECK(adm->decision.role == CoalesceRole::follower);
                    CHECK(adm->decision.shared_prefix_tokens == kShared);
                }
            }

            dev.compute_stream().synchronize();
            const auto t0 = std::chrono::steady_clock::now();
            while (true) {
                const ScheduledStep st = sched.next_step();
                if (!st.is_chunk) {
                    break;
                }
                const std::int32_t s = st.chunk_session;
                const auto idx = static_cast<std::size_t>(s);
                const auto toks =
                    std::span<const std::int32_t>(prompts[idx])
                        .subspan(static_cast<std::size_t>(st.chunk_first), static_cast<std::size_t>(st.chunk_rows));
                const bool is_last_chunk = (st.chunk_first + st.chunk_rows == kPromptLen);
                ExecuteStepOptions opts;
                opts.project_chunk_last_logit = is_last_chunk;
                opts.compute_argmax = is_last_chunk;
                const StepExecutionResult res = runner.execute_step(st, toks, cold_hook, opts);

                const std::int64_t pos = kv.session_position(s);
                if (const auto target = coal.leader_target_boundary(req_ids[idx]); target && pos >= *target) {
                    Hold h = publish_test_hold(store, prompts[idx], static_cast<std::int32_t>(*target));
                    coal.on_leader_progress(req_ids[idx], *target, std::move(h));
                    for (const auto& wake : sched.poll_coalesced_followers()) {
                        REQUIRE(wake.attach.state == AttachState::ready);
                        REQUIRE(wake.attach.attach_position == kShared);
                        copy_session_kv_prefix(kv, s, wake.session, wake.attach.attach_position, dev.compute_stream());
                        sched.advance_restored(wake.session, wake.attach.attach_position);
                        coal.ack_attach(wake.request_id);
                        sched.set_waiting(wake.session, false);
                    }
                }
                if (is_last_chunk) {
                    coal.complete_leader(req_ids[idx]);
                    coalesced_logits[idx] = extract_row_logits_bf16(res.logits_rank0, 0, bw.args.vocab_size);
                    sched.set_waiting(s, true);
                }
            }
            dev.compute_stream().synchronize();
            coalesced_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            CHECK(coal.stats().groups_formed == 1);
            CHECK(coal.stats().followers_coalesced == 3);
            CHECK(coal.stats().tokens_saved == static_cast<std::uint64_t>(3 * kShared));
            CHECK(coal.stats().active_holds == 0);
        }

        const double speedup = uncoalesced_ms / std::max(coalesced_ms, 1e-6);
        INFO("uncoalesced_ms=", uncoalesced_ms, " coalesced_ms=", coalesced_ms, " speedup=", speedup);
        CHECK(speedup >= 1.8);
        for (int r = 0; r < 4; ++r) {
            CHECK(
                max_bf16_abs_diff(
                    coalesced_logits[static_cast<std::size_t>(r)], uncoalesced_logits[static_cast<std::size_t>(r)]) ==
                0.0f);
        }

        // 3. Live mid-prefill leader cancellation at 2048: follower 1 is promoted, inherits [0, 2048),
        // finishes [2048, 4096), wakes followers 2 & 3, and all 3 surviving requests match uncoalesced logits exactly.
        std::vector<std::vector<std::uint16_t>> cancel_logits(4);
        {
            Store store(make_test_ns(), Config{.host_bytes = 1u << 20, .block_tokens = 512, .sweeper = false});
            PrefillCoalescer coal;
            MultiSessionScheduler sched(make_sched_cfg());
            sched.set_prefill_coalescer(&coal);
            MultiSessionRunner runner(sched, graph_runner, kv);
            const std::vector<std::uint64_t> req_ids = {201, 202, 203, 204};

            for (int r = 0; r < 4; ++r) {
                runner.reset_session(r);
                const auto adm = sched.admit_with_coalescing(
                    req_ids[static_cast<std::size_t>(r)], prompts[static_cast<std::size_t>(r)]);
                REQUIRE(adm.has_value());
                if (!(adm)) {
                    std::abort();
                }
                REQUIRE(adm->session == r);
            }

            bool leader_cancelled = false;
            while (true) {
                const ScheduledStep st = sched.next_step();
                if (!st.is_chunk) {
                    break;
                }
                const std::int32_t s = st.chunk_session;
                const auto idx = static_cast<std::size_t>(s);
                const auto toks =
                    std::span<const std::int32_t>(prompts[idx])
                        .subspan(static_cast<std::size_t>(st.chunk_first), static_cast<std::size_t>(st.chunk_rows));
                const bool is_last_chunk = (st.chunk_first + st.chunk_rows == kPromptLen);
                ExecuteStepOptions opts;
                opts.project_chunk_last_logit = is_last_chunk;
                opts.compute_argmax = is_last_chunk;
                const StepExecutionResult res = runner.execute_step(st, toks, cold_hook, opts);

                const std::int64_t pos = kv.session_position(s);
                if (s == 0 && !leader_cancelled && pos == 2048) {
                    Hold mid = publish_test_hold(store, prompts[0], 2048);
                    coal.on_leader_progress(req_ids[0], 2048, std::move(mid));
                    sched.release(0);  // cancels leader 0, promoting follower 1 at already_published_tokens = 2048
                    leader_cancelled = true;
                    for (const auto& wake : sched.poll_coalesced_followers()) {
                        REQUIRE(wake.attach.state == AttachState::promoted_to_leader);
                        REQUIRE(wake.attach.attach_position == 2048);
                        REQUIRE(wake.session == 1);
                        copy_session_kv_prefix(kv, 0, wake.session, 2048, dev.compute_stream());
                        sched.advance_restored(wake.session, 2048);
                        coal.ack_attach(wake.request_id);
                        sched.set_waiting(wake.session, false);
                    }
                    continue;
                }

                if (const auto target = coal.leader_target_boundary(req_ids[idx]); target && pos >= *target) {
                    Hold h = publish_test_hold(store, prompts[idx], static_cast<std::int32_t>(*target));
                    coal.on_leader_progress(req_ids[idx], *target, std::move(h));
                    for (const auto& wake : sched.poll_coalesced_followers()) {
                        REQUIRE(wake.attach.state == AttachState::ready);
                        REQUIRE(wake.attach.attach_position == kShared);
                        copy_session_kv_prefix(kv, s, wake.session, kShared, dev.compute_stream());
                        sched.advance_restored(wake.session, kShared);
                        coal.ack_attach(wake.request_id);
                        sched.set_waiting(wake.session, false);
                    }
                }
                if (is_last_chunk) {
                    coal.complete_leader(req_ids[idx]);
                    cancel_logits[idx] = extract_row_logits_bf16(res.logits_rank0, 0, bw.args.vocab_size);
                    sched.set_waiting(s, true);
                }
            }
            dev.compute_stream().synchronize();

            CHECK(leader_cancelled);
            CHECK(coal.stats().leader_cancels == 1);
            CHECK(coal.stats().leader_promotions == 1);
            CHECK(coal.stats().active_holds == 0);
            for (int r = 1; r < 4; ++r) {
                CHECK(
                    max_bf16_abs_diff(
                        cancel_logits[static_cast<std::size_t>(r)], uncoalesced_logits[static_cast<std::size_t>(r)]) ==
                    0.0f);
            }
        }
    }
}

#endif  // AMIOM_WITH_DEVICE_RUNNER
