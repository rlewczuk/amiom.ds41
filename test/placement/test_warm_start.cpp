// SPDX-License-Identifier: Apache-2.0

// The warm start (017-AMD-DS41/PLACEMENT-AND-STREAMING/WARM-START): the 80 massive V4.1 pins, 4-card (EP4) placement
// and swaps, the marginal-utility slot allocator, the pins' eviction exemption, the expert-major Fill and the 80/20
// Usage Profile refresh. Expected figures are computed here independently of the code under test.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "placement_test.hpp"
#include "amiom/placement/massive_experts.hpp"
#include "amiom/placement/strata_policy.hpp"
#include "amiom/placement/tiered_policy.hpp"
#include "amiom/placement/usage_profile.hpp"
#include "amiom/placement/warm_start.hpp"

namespace fs = std::filesystem;
using namespace amiom::placement;
using namespace amiom::test::placement;

namespace {

constexpr std::uint64_t kMxfp4Slot = 18'800'640;        // 3 × 5120 × 2304 × 17/32 B
constexpr std::uint64_t kR9700Usable = 33'554'432'000;  // 31.25 GiB
// split_vram's card_expert_cache for 4 R9700s (test_memory_ledger_amd checks it): the Drafter is already out of it.
constexpr std::uint64_t kCardExpertCache = 22'801'198'784;

UsageProfile shipped() {
    return UsageProfile::load(
        {.shipped = AMIOM_SHIPPED_PROFILE, .learned = scratch_dir() / "warm-shipped.learned", .shipped_only = true});
}

// A shipped-only profile of the given geometry and counts (layer-major).
UsageProfile profile_of(
    const std::string& name,
    std::vector<std::uint64_t> counts,
    std::uint32_t layers = 40,
    std::uint32_t experts = 384) {
    ProfileFile f;
    f.layers = layers;
    f.experts = experts;
    f.counts = std::move(counts);
    const fs::path path = scratch_dir() / ("warm-" + name + ".profile");
    write_file(path, f.bytes());
    return UsageProfile::load({.shipped = path, .learned = path.string() + ".learned", .shipped_only = true});
}

Budgets cards_of(std::size_t n, std::uint64_t cache_bytes, std::uint64_t slot = kMxfp4Slot) {
    Budgets b{.layers = kDims.layers, .experts = kDims.experts, .picks = kDims.picks};
    for (std::size_t c = 0; c < n; ++c) {
        b.cards.push_back({cache_bytes, std::vector<std::uint64_t>(kDims.layers, slot)});
    }
    return b;
}

std::size_t loads_of(const Placement& p) {
    std::size_t n = 0;
    for (const CardPlacement& c : p.cards) {
        n += c.loads.size();
    }
    return n;
}

// The expected critical-path ms saved, from the raw counts: per layer, the top `slots[l]` counts over the layer sum.
double saved_by_hand(const UsageProfile& p, const std::vector<std::uint16_t>& slots) {
    double total = 0;
    for (std::uint16_t l = 0; l < p.layers(); ++l) {
        std::vector<std::uint64_t> c(p.counts(l).begin(), p.counts(l).end());
        std::sort(c.rbegin(), c.rend());
        const double sum = std::accumulate(
            c.begin(), c.end(), 0.0, [](double a, std::uint64_t b) { return a + static_cast<double>(b); });
        double top = 0;
        for (std::size_t j = 0; j < slots[l]; ++j) {
            top += static_cast<double>(c[j]);
        }
        total += sum > 0 ? top / sum : 0.0;
    }
    return total;
}

std::uint64_t bytes_of(const std::vector<std::uint16_t>& slots, std::uint64_t slot) {
    return std::accumulate(slots.begin(), slots.end(), std::uint64_t{0}) * slot;
}

// Results for every load of a placement, done except the listed ids.
std::vector<Result> done_all(const Placement& p, const std::set<std::uint32_t>& failed = {}) {
    std::vector<Result> out;
    for (const CardPlacement& c : p.cards) {
        for (const Promotion& load : c.loads) {
            out.push_back(
                {load.id, failed.count(load.id) != 0 ? Result::Status::failed : Result::Status::done, 0, 0, 0, 0});
        }
    }
    return out;
}

// A decode step of `layer`: `tokens` tokens all picking `expert` once (padded with -1), run on the CPU.
struct Step {
    std::vector<Expert> experts;
    std::vector<float> weights;
    std::vector<std::uint8_t> on_device;
    std::uint32_t tokens;
    std::uint16_t layer;
    Step(std::uint16_t l, Expert e, std::uint32_t t) : tokens(t), layer(l) {
        experts.assign(std::size_t{t} * kDims.picks, -1);
        for (std::size_t i = 0; i < t; ++i) {
            experts[i * kDims.picks] = e;
        }
        weights.assign(experts.size(), 0.1f);
        on_device.assign(experts.size(), 0);
    }
    LayerStep view() const { return {1, Phase::decode, 0, tokens, layer, experts, weights, on_device}; }
};

}  // namespace

TEST_SUITE("warm_start") {
    TEST_CASE("kV41MassiveExperts holds the 80 K_MASSIVE pairs, sorted, and the geometry guard") {
        CHECK(kV41MassiveExperts.size() == 80);
        CHECK(kV41MassiveExperts.front() == ExpertRef{0, 79});
        CHECK(kV41MassiveExperts.back() == ExpertRef{39, 382});
        // Hand-copied from expert_heat.rs:61-142.
        for (const ExpertRef r : std::vector<ExpertRef>{
                 {1, 382},
                 {8, 237},
                 {16, 3},
                 {26, 157},
                 {26, 170},
                 {31, 370},
                 {36, 7},
                 {37, 290},
                 {38, 383},
                 {39, 4},
                 {39, 139},
                 {39, 366},
                 {39, 375},
                 {39, 378}}) {
            CAPTURE(r.layer);
            CAPTURE(r.expert);
            CHECK(is_v41_massive_expert(40, 384, r.layer, r.expert));
            CHECK_FALSE(is_v41_massive_expert(40, 256, r.layer, r.expert));
            CHECK_FALSE(is_v41_massive_expert(43, 384, r.layer, r.expert));
        }
        CHECK_FALSE(is_v41_massive_expert(40, 384, 0, 80));
        CHECK_FALSE(is_v41_massive_expert(40, 384, 3, 79));
        CHECK_FALSE(is_v41_massive_expert(40, 384, 39, 383));
        std::size_t total = 0, by_lookup = 0;
        for (std::uint16_t l = 0; l < 40; ++l) {
            total += v41_massive_in_layer(40, 384, l);
            for (Expert e = 0; e < 384; ++e) {
                by_lookup += is_v41_massive_expert(40, 384, l, e) ? 1 : 0;
            }
        }
        CHECK(total == 80);
        CHECK(by_lookup == 80);
        CHECK(v41_massive_in_layer(40, 384, 39) == 34);
        CHECK(v41_massive_in_layer(40, 384, 38) == 8);
        CHECK(v41_massive_in_layer(40, 256, 39) == 0);
        static_assert(is_v41_massive_expert(40, 384, 39, 382));
    }

    TEST_CASE("budgets of other than 1 or 4 cards are refused by every policy and the allocator") {
        const UsageProfile p = shipped();
        for (const std::size_t n : {std::size_t{0}, std::size_t{2}, std::size_t{3}, std::size_t{5}}) {
            CAPTURE(n);
            const Budgets b = cards_of(n, kR9700Usable);
            StrataPolicy strata;
            StaticPolicy fixed;
            TieredPolicy tiered;
            CHECK_THROWS_AS(strata.initial(b, p), std::invalid_argument);
            CHECK_THROWS_AS(fixed.initial(b, p), std::invalid_argument);
            CHECK_THROWS_AS(tiered.initial(b, p), std::invalid_argument);
            CHECK_THROWS_AS(strata.initial(b, p, WarmStartConfig{}), std::invalid_argument);
            CHECK_THROWS_AS(allocate_marginal_utility_slots(b, p, {}), std::invalid_argument);
        }
    }

    TEST_CASE("4 equal cards: equal per-card slot counts, balanced heat, global ids, owned cards") {
        const UsageProfile p = shipped();
        for (const bool warm : {false, true}) {
            CAPTURE(warm);
            StrataPolicy strata;
            const Budgets b = cards_of(4, kR9700Usable);
            const Placement out = warm ? strata.initial(b, p, WarmStartConfig{}) : strata.initial(b, p);
            REQUIRE(out.cards.size() == 4);
            std::vector<std::uint32_t> ids;
            std::vector<double> heat(4, 0.0);
            std::set<std::pair<std::uint16_t, Expert>> seen;
            for (std::size_t c = 0; c < 4; ++c) {
                for (const Promotion& load : out.cards[c].loads) {
                    CHECK(load.card == c);
                    CHECK(load.replaces == -1);
                    ids.push_back(load.id);
                    heat[c] += strata.heat()[std::size_t{load.layer} * 384 + static_cast<std::size_t>(load.expert)];
                    CHECK(seen.insert({load.layer, load.expert}).second);  // one card owns each expert
                }
            }
            std::sort(ids.begin(), ids.end());
            std::vector<std::uint32_t> want(ids.size());
            std::iota(want.begin(), want.end(), 1U);
            CHECK(ids == want);
            for (std::uint16_t l = 0; l < 40; ++l) {
                std::uint16_t lo = 0xFFFF, hi = 0;
                for (std::size_t c = 0; c < 4; ++c) {
                    lo = std::min(lo, out.cards[c].slots[l]);
                    hi = std::max(hi, out.cards[c].slots[l]);
                }
                CHECK(hi - lo <= (warm ? 1 : 0));
            }
            const double mx = *std::max_element(heat.begin(), heat.end());
            const double mn = *std::min_element(heat.begin(), heat.end());
            CAPTURE(mx / mn);
            CHECK(mn > 0);
            CHECK(mx / mn < 1.10);
        }
    }

    TEST_CASE("4 cards: a swap's Promotion takes the victim's card, an empty slot the lowest card with one") {
        // Layer 0: experts 0..3 counted 400, 300, 200, 100; 2 slots per card and layer, one spare, so card c holds
        // expert c. Expert 10 then runs on the CPU until it beats expert 3, the coldest (heat 51.2).
        std::vector<std::uint64_t> counts(std::size_t{40} * 384, 0);
        counts[0] = 400;
        counts[1] = 300;
        counts[2] = 200;
        counts[3] = 100;
        const UsageProfile p = profile_of("swap4", counts);
        const Budgets b = cards_of(4, std::uint64_t{80} * 20'000'000, 20'000'000);
        for (const bool fail : {false, true}) {
            CAPTURE(fail);
            StrataPolicy strata;
            const Placement out = strata.initial(b, p);
            for (std::size_t c = 0; c < 4; ++c) {
                CHECK(out.cards[c].slots[0] == 2);
                CHECK(out.cards[c].spare[0] == 1);
            }
            std::set<std::uint32_t> failed;
            for (const Promotion& load : out.cards[2].loads) {
                if (fail && load.layer == 0) {
                    REQUIRE(load.expert == 2);
                    failed.insert(load.id);
                }
            }
            const std::vector<Result> results = done_all(out, failed);
            const Step step(0, 10, 100);
            strata.observe(step.view());
            const Decisions d = strata.tick({.phase = Phase::decode, .tokens = 1, .results = results, .hints = {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].expert == 10);
            CHECK(d.promote[0].id == loads_of(out) + 1);
            if (fail) {
                CHECK(d.promote[0].replaces == -1);
                CHECK(d.promote[0].card == 2);
            } else {
                CHECK(d.promote[0].replaces == 3);
                CHECK(d.promote[0].card == 3);
            }
        }
    }

    TEST_CASE("the marginal-utility allocator beats uniform on the shipped profile, within floors and cache") {
        const UsageProfile p = shipped();
        const Budgets b = cards_of(4, kCardExpertCache);
        const SlotAllocation a = allocate_marginal_utility_slots(b, p, {});
        const SlotAllocation u = allocate_marginal_utility_slots(b, p, {.uniform_slots = true});
        const std::uint64_t pool = 4 * kCardExpertCache;
        for (const SlotAllocation* s : {&a, &u}) {
            REQUIRE(s->slots.size() == 40);
            REQUIRE(s->card_slots.size() == 4);
            CHECK(bytes_of(s->slots, kMxfp4Slot) <= pool);
            for (std::uint16_t l = 0; l < 40; ++l) {
                CAPTURE(l);
                const std::uint16_t floor = static_cast<std::uint16_t>(6 + 4 + v41_massive_in_layer(40, 384, l));
                CHECK(s->floors[l] == floor);
                CHECK(s->slots[l] >= floor);
                CHECK(s->slots[l] <= 384);
                std::uint16_t sum = 0, lo = 0xFFFF, hi = 0;
                for (std::size_t c = 0; c < 4; ++c) {
                    sum = static_cast<std::uint16_t>(sum + s->card_slots[c][l]);
                    lo = std::min(lo, s->card_slots[c][l]);
                    hi = std::max(hi, s->card_slots[c][l]);
                }
                CHECK(sum == s->slots[l]);
                CHECK(hi - lo <= 1);
            }
            for (std::size_t c = 0; c < 4; ++c) {  // every card stays inside its Expert Cache, nothing more taken off
                CHECK(bytes_of(s->card_slots[c], kMxfp4Slot) <= kCardExpertCache);
                CHECK(bytes_of(s->card_slots[c], kMxfp4Slot) + 40 * kMxfp4Slot > kCardExpertCache);
            }
        }
        const double saved_a = saved_by_hand(p, a.slots), saved_u = saved_by_hand(p, u.slots);
        const double bytes_a = static_cast<double>(bytes_of(a.slots, kMxfp4Slot));
        const double bytes_u = static_cast<double>(bytes_of(u.slots, kMxfp4Slot));
        CAPTURE(saved_a);
        CAPTURE(saved_u);
        CHECK(bytes_a <= bytes_u);
        CHECK(saved_a / bytes_a > saved_u / bytes_u);
        CHECK(saved_a > saved_u);
        CHECK(expected_ms_saved(p, a.slots, {}) == doctest::Approx(saved_a).epsilon(1e-12));
        // Uniform: the same count in every layer (layer 39's floor is far below it), ±1.
        const auto [umin, umax] = std::minmax_element(u.slots.begin(), u.slots.end());
        CHECK(*umax - *umin <= 1);
    }

    TEST_CASE("the marginal-utility allocator on a hand-built case, its fallbacks and its errors") {
        // 2 layers × 4 experts, 1 pick, 1-byte slots, 5 bytes, no spare, no reserve: floors 1 + 1, then L1 (0.30),
        // L0 (0.20, ties to the lower layer), L1 (0.20).
        const UsageProfile p = profile_of("hand", {70, 20, 5, 5, 40, 30, 20, 10}, 2, 4);
        Budgets b{.layers = 2, .experts = 4, .picks = 1, .cards = {{5, {1, 1}}}};
        const WarmStartConfig plain{.keep_spare = false};
        SlotAllocation a = allocate_marginal_utility_slots(b, p, plain);
        CHECK(a.slots == std::vector<std::uint16_t>{2, 3});
        CHECK(a.floors == std::vector<std::uint16_t>{1, 1});
        // A miss in layer 0 costing 5 ms: L0 (1.00), L1 (0.30), L0 (0.25 beats 0.20).
        WarmStartConfig weighted = plain;
        weighted.expected_miss_ms = {5.0, 1.0};
        CHECK(allocate_marginal_utility_slots(b, p, weighted).slots == std::vector<std::uint16_t>{3, 2});
        // Uniform and a profile without counts: the layer with the fewest slots next.
        WarmStartConfig uni = plain;
        uni.uniform_slots = true;
        CHECK(allocate_marginal_utility_slots(b, p, uni).slots == std::vector<std::uint16_t>{3, 2});
        const UsageProfile zero = profile_of("zero", {0, 0, 0, 0, 0, 0, 0, 0}, 2, 4);
        CHECK(allocate_marginal_utility_slots(b, zero, plain).slots == std::vector<std::uint16_t>{3, 2});
        // Never more slots than experts.
        b.cards[0].cache_bytes = 100;
        CHECK(allocate_marginal_utility_slots(b, p, plain).slots == std::vector<std::uint16_t>{4, 4});
        // Errors: floors that do not fit, miss times of the wrong shape or sign, unequal slot bytes.
        b.cards[0].cache_bytes = 1;
        CHECK_THROWS_AS(allocate_marginal_utility_slots(b, p, plain), std::invalid_argument);
        b.cards[0].cache_bytes = 5;
        WarmStartConfig bad = plain;
        bad.expected_miss_ms = {1.0};
        CHECK_THROWS_AS(allocate_marginal_utility_slots(b, p, bad), std::invalid_argument);
        bad.expected_miss_ms = {1.0, -1.0};
        CHECK_THROWS_AS(allocate_marginal_utility_slots(b, p, bad), std::invalid_argument);
        bad.expected_miss_ms = {1.0, std::nan("")};
        CHECK_THROWS_AS(allocate_marginal_utility_slots(b, p, bad), std::invalid_argument);
        Budgets four = cards_of(4, kR9700Usable);
        four.cards[3].slot_bytes[7] += 4096;
        CHECK_THROWS_AS(allocate_marginal_utility_slots(four, shipped(), {}), std::invalid_argument);
    }

    TEST_CASE("the warm start loads all 80 pins first, striped over the cards") {
        const UsageProfile p = shipped();
        for (const std::size_t n : {std::size_t{1}, std::size_t{4}}) {
            CAPTURE(n);
            StrataPolicy strata;
            const Placement out = strata.initial(cards_of(n, kR9700Usable), p, WarmStartConfig{});
            std::map<std::uint16_t, std::vector<std::size_t>> per_card;  // layer -> pins per card
            std::size_t pins = 0;
            for (std::size_t c = 0; c < n; ++c) {
                for (const Promotion& load : out.cards[c].loads) {
                    if (is_v41_massive_expert(40, 384, load.layer, load.expert)) {
                        ++pins;
                        per_card[load.layer].resize(n, 0);
                        ++per_card[load.layer][c];
                    }
                }
            }
            CHECK(pins == 80);
            for (const auto& [layer, counts] : per_card) {
                CAPTURE(layer);
                const auto [lo, hi] = std::minmax_element(counts.begin(), counts.end());
                CHECK(*hi - *lo <= 1);
            }
            // Without pins, a cold massive expert is not loaded: layer 39 holds fewer of them.
            StrataPolicy plain;
            const Placement off = plain.initial(cards_of(n, kR9700Usable), p, WarmStartConfig{.pin_massive = false});
            std::size_t off_pins = 0;
            for (const CardPlacement& c : off.cards) {
                for (const Promotion& load : c.loads) {
                    off_pins += is_v41_massive_expert(40, 384, load.layer, load.expert) ? 1 : 0;
                }
            }
            CHECK(off_pins <= pins);
        }
        // StaticPolicy: no spare, the pins loaded.
        StaticPolicy fixed;
        const Placement f = fixed.initial(cards_of(4, kR9700Usable), p, WarmStartConfig{});
        std::size_t pins = 0;
        for (const CardPlacement& c : f.cards) {
            CHECK(std::all_of(c.spare.begin(), c.spare.end(), [](std::uint8_t s) { return s == 0; }));
            for (const Promotion& load : c.loads) {
                pins += is_v41_massive_expert(40, 384, load.layer, load.expert) ? 1 : 0;
            }
        }
        CHECK(pins == 80);
        // A 40 x 256 profile pins nothing.
        StrataPolicy other;
        Budgets b256 = cards_of(1, kR9700Usable);
        b256.experts = 256;
        const UsageProfile p256 = profile_of("p256", std::vector<std::uint64_t>(std::size_t{40} * 256, 1), 40, 256);
        const SlotAllocation a = allocate_marginal_utility_slots(b256, p256, {});
        CHECK(a.floors == std::vector<std::uint16_t>(40, 7));
        CHECK_NOTHROW(other.initial(b256, p256, WarmStartConfig{}));
    }

    TEST_CASE("a pinned expert is never a swap's victim, even when it is the coldest Hot Expert") {
        // Every massive expert counts 0, every other expert 1000 - e: the pins are the coldest Hot Experts. A tight
        // cache leaves layer 39 its floor plus a few slots; Cold experts then keep winning swaps there.
        std::vector<std::uint64_t> counts(std::size_t{40} * 384);
        for (std::uint16_t l = 0; l < 40; ++l) {
            for (Expert e = 0; e < 384; ++e) {
                counts[std::size_t{l} * 384 + static_cast<std::size_t>(e)] =
                    is_v41_massive_expert(40, 384, l, e) ? 0 : static_cast<std::uint64_t>(1000 - e);
            }
        }
        const UsageProfile p = profile_of("pins-cold", counts);
        for (const std::size_t n : {std::size_t{1}, std::size_t{4}}) {
            for (const bool tiered : {false, true}) {
                CAPTURE(n);
                CAPTURE(tiered);
                std::unique_ptr<Policy> policy;
                if (tiered) {
                    policy = std::make_unique<TieredPolicy>();
                } else {
                    policy = std::make_unique<StrataPolicy>();
                }
                const std::uint64_t cache = n == 1 ? 15'000'000'000 : 6'000'000'000;
                const Placement out = policy->initial(cards_of(n, cache), p, WarmStartConfig{});
                std::set<Expert> hot39;
                std::size_t pins = 0;
                for (const CardPlacement& c : out.cards) {
                    for (const Promotion& load : c.loads) {
                        pins += is_v41_massive_expert(40, 384, load.layer, load.expert) ? 1 : 0;
                        if (load.layer == 39) {
                            hot39.insert(load.expert);
                        }
                    }
                }
                REQUIRE(pins == 80);
                std::vector<Result> results = done_all(out);
                std::size_t swaps = 0;
                Expert next = 383;
                for (int t = 0; t < 60; ++t) {
                    while (hot39.count(next) != 0 || is_v41_massive_expert(40, 384, 39, next)) {
                        --next;
                    }
                    // Growing hits, so each candidate beats the Hot Experts swapped in before it.
                    const Step step(39, next, static_cast<std::uint32_t>(20.0 * std::pow(1.1, t)) + 1);
                    policy->observe(step.view());
                    const Decisions d =
                        policy->tick({.phase = Phase::decode, .tokens = 1, .results = results, .hints = {}});
                    results.clear();
                    for (const Promotion& s : d.promote) {
                        CHECK_FALSE(is_v41_massive_expert(40, 384, s.layer, s.replaces));
                        CHECK(s.card < n);
                        ++swaps;
                        hot39.erase(s.replaces);
                        hot39.insert(s.expert);
                        results.push_back({s.id, Result::Status::done, 0, 0, 0, 0});
                    }
                    --next;
                }
                CHECK(swaps >= 20);
                for (const ExpertRef& r : kV41MassiveExperts) {
                    if (r.layer == 39) {
                        CHECK(hot39.count(r.expert) == 1);
                    }
                }
            }
        }
    }

    TEST_CASE("expert_major_fill_order: rank outer, layer inner, class room, skip and errors") {
        // 3 layers × 4 experts. Ranks: L0 0,1,2,3; L1 3,2,1,0; L2 0,1 (tie: lower), 2, 3.
        const std::vector<float> heat{4, 3, 2, 1, 1, 2, 3, 4, 2, 2, 1, 0};
        HostBudget host{.classes = {{4096, 100, 0}}, .record_class = std::vector<std::uint8_t>(12, 0)};
        const auto pairs = [](const std::vector<Prefetch>& v) {
            std::vector<std::pair<int, int>> out;
            for (std::size_t i = 0; i < v.size(); ++i) {
                CHECK(v[i].id == kFirstPrefetchId + i);
                out.emplace_back(v[i].layer, v[i].expert);
            }
            return out;
        };
        using V = std::vector<std::pair<int, int>>;
        CHECK(
            pairs(expert_major_fill_order(host, heat, {}, 3, 4)) ==
            V{{0, 0}, {1, 3}, {2, 0}, {0, 1}, {1, 2}, {2, 1}, {0, 2}, {1, 1}, {2, 2}, {0, 3}, {1, 0}, {2, 3}});
        // Room: slots 5 less a floor of 1.
        host.classes[0] = {4096, 5, 1};
        CHECK(pairs(expert_major_fill_order(host, heat, {}, 3, 4)) == V{{0, 0}, {1, 3}, {2, 0}, {0, 1}});
        // Layer 1 in its own class of 1 slot: only its hottest; the other class goes on.
        host.classes = {{4096, 100, 0}, {8192, 1, 0}};
        std::fill(host.record_class.begin() + 4, host.record_class.begin() + 8, 1);
        CHECK(
            pairs(expert_major_fill_order(host, heat, {}, 3, 4)) ==
            V{{0, 0}, {1, 3}, {2, 0}, {0, 1}, {2, 1}, {0, 2}, {2, 2}, {0, 3}, {2, 3}});
        // Skip: the Hot Experts (0, 0) and (2, 0).
        std::vector<std::uint8_t> skip(12, 0);
        skip[0] = 1;
        skip[8] = 1;
        host.classes = {{4096, 3, 0}, {8192, 1, 0}};
        CHECK(pairs(expert_major_fill_order(host, heat, skip, 3, 4)) == V{{1, 3}, {0, 1}, {2, 1}, {0, 2}});
        // Errors as host_loads, and nothing without classes.
        CHECK_THROWS_AS(expert_major_fill_order(host, std::vector<float>(11, 0), {}, 3, 4), std::invalid_argument);
        CHECK_THROWS_AS(
            expert_major_fill_order(host, heat, std::vector<std::uint8_t>(5, 0), 3, 4), std::invalid_argument);
        CHECK_THROWS_AS(expert_major_fill_order(host, heat, {}, 3, 0), std::invalid_argument);
        CHECK_THROWS_AS(expert_major_fill_order(host, heat, {}, 2, 4), std::invalid_argument);
        host.record_class[3] = 2;
        CHECK_THROWS_AS(expert_major_fill_order(host, heat, {}, 3, 4), std::invalid_argument);
        CHECK(expert_major_fill_order(HostBudget{}, heat, {}, 3, 4).empty());
    }

    TEST_CASE("the warm start's Host Cache fill is expert-major") {
        const UsageProfile p = shipped();
        Budgets b = cards_of(1, kR9700Usable);
        b.host = host_classes(
            std::uint64_t{40} * 1024 * 1024 * 1024,
            std::vector<std::uint64_t>(std::size_t{40} * 384, kMxfp4Slot),
            4,
            p);
        StrataPolicy strata;
        const Placement s = strata.initial(b, p, WarmStartConfig{});
        CHECK(s.host_loads == expert_major_fill_order(b.host, strata.heat(), {}, 40, 384));
        REQUIRE(s.host_loads.size() > 40);
        for (std::size_t i = 0; i < 40; ++i) {  // the first round: every layer's hottest, ascending layers
            CHECK(s.host_loads[i].layer == i);
        }
        StaticPolicy fixed;
        const Placement f = fixed.initial(b, p, WarmStartConfig{});
        std::vector<std::uint8_t> hot(std::size_t{40} * 384, 0);
        for (const Promotion& load : f.cards[0].loads) {
            hot[std::size_t{load.layer} * 384 + static_cast<std::size_t>(load.expert)] = 1;
        }
        CHECK(f.host_loads == expert_major_fill_order(b.host, fixed.heat(), hot, 40, 384));
        TieredPolicy tiered;
        const Placement t = tiered.initial(b, p, WarmStartConfig{});
        for (const Prefetch& load : t.host_loads) {  // the pins never take a Host slot
            CHECK_FALSE(is_v41_massive_expert(40, 384, load.layer, load.expert));
        }
    }

    TEST_CASE("refresh_80_20 blends recent and historical counts per layer") {
        // Layer 0: recent 80, 20, 0, 0 (R = 100), historical 10, 10, 10, 70 (H = 100). Layer 1: no recent counts.
        // Layer 2: no historical counts.
        const std::vector<std::uint64_t> hist{10, 10, 10, 70, 5, 6, 7, 8, 0, 0, 0, 0};
        const std::vector<std::uint64_t> rec{80, 20, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4};
        const auto counts = [](const UsageProfile& p) {
            std::vector<std::uint64_t> out;
            for (std::uint16_t l = 0; l < p.layers(); ++l) {
                out.insert(out.end(), p.counts(l).begin(), p.counts(l).end());
            }
            return out;
        };
        UsageProfile h = profile_of("hist", hist, 3, 4);
        const UsageProfile r = profile_of("recent", rec, 3, 4);
        h.refresh_80_20(r);  // the prior: a quarter of R, 25, so 2.5, 2.5, 2.5, 17.5 rounded half up
        CHECK(counts(h) == std::vector<std::uint64_t>{83, 23, 3, 18, 5, 6, 7, 8, 1, 2, 3, 4});
        UsageProfile half = profile_of("hist-half", hist, 3, 4);
        half.refresh_80_20(r, 0.5f);  // the prior: R itself
        CHECK(counts(half) == std::vector<std::uint64_t>{90, 30, 10, 70, 5, 6, 7, 8, 1, 2, 3, 4});
        // Recent ≈ 80 % of the blend within rounding (≤ 1 count per expert).
        const std::vector<std::uint64_t> c = counts(h);
        CHECK(std::abs(static_cast<double>(c[0] + c[1] + c[2] + c[3]) - 125.0) <= 4.0);
        // Large counts: no overflow, exact in the expected figures.
        constexpr std::uint64_t k59 = std::uint64_t{1} << 59;
        UsageProfile big = profile_of("big-hist", {std::uint64_t{3} * 4 * k59, std::uint64_t{4} * k59, 0, 0}, 1, 4);
        big.refresh_80_20(profile_of("big-recent", {8 * k59, 8 * k59, 0, 0}, 1, 4));
        CHECK(counts(big) == std::vector<std::uint64_t>{8 * k59 + 3 * k59, 8 * k59 + k59, 0, 0});
        // Saturation instead of wrap-around.
        constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
        UsageProfile sat = profile_of("sat-hist", {kMax, 0, 0, 0}, 1, 4);
        sat.refresh_80_20(profile_of("sat-recent", {kMax, 0, 0, 0}, 1, 4), 0.01f);
        CHECK(counts(sat)[0] == kMax);
        // Errors.
        for (const float w : {0.0f, -0.1f, 1.1f, std::nanf("")}) {
            CAPTURE(w);
            CHECK_THROWS_AS(h.refresh_80_20(r, w), std::invalid_argument);
        }
        CHECK_THROWS_AS(
            h.refresh_80_20(profile_of("other", std::vector<std::uint64_t>(8, 1), 2, 4)), std::invalid_argument);
        CHECK_THROWS_AS(
            h.refresh_80_20(profile_of("other2", std::vector<std::uint64_t>(15, 1), 3, 5)), std::invalid_argument);
    }

    TEST_CASE("refresh_80_20 round-trips through the atomic TTIOM-UP save") {
        const fs::path dir = scratch_dir() / "refresh";
        fs::create_directories(dir);
        ProfileFile zeros;  // a shipped file of zeros: counts() is the learned counts alone
        zeros.layers = 2;
        zeros.experts = 4;
        write_file(dir / "shipped", zeros.bytes());
        ProfileFile learned = zeros;
        learned.counts = {10, 10, 10, 70, 1, 2, 3, 4};
        write_file(dir / "learned", learned.bytes());
        const ProfileOptions options{.shipped = dir / "shipped", .learned = dir / "learned"};
        UsageProfile h = UsageProfile::load(options);
        h.refresh_80_20(profile_of("rt-recent", {80, 20, 0, 0, 0, 0, 0, 0}, 2, 4));
        REQUIRE(h.save());
        CHECK_FALSE(fs::exists(dir / "learned.tmp"));
        const std::vector<std::uint8_t> bytes = read_file(dir / "learned");
        REQUIRE(bytes.size() == 128 + 8 * 8);
        CHECK(std::string(bytes.begin(), bytes.begin() + 8) == "TTIOM-UP");
        CHECK(bytes[8] == 1);
        CHECK(bytes[9] == 0);
        const UsageProfile back = UsageProfile::load(options);
        CHECK(
            std::vector<std::uint64_t>(back.counts(0).begin(), back.counts(0).end()) ==
            std::vector<std::uint64_t>{83, 23, 3, 18});
        CHECK(
            std::vector<std::uint64_t>(back.counts(1).begin(), back.counts(1).end()) ==
            std::vector<std::uint64_t>{1, 2, 3, 4});
    }

    TEST_CASE("refresh_80_20 survives save and reload with a non-zero shipped profile, cycle after cycle") {
        const fs::path dir = scratch_dir() / "refresh-shipped";
        fs::create_directories(dir);
        ProfileFile shipped_file;
        shipped_file.layers = 2;
        shipped_file.experts = 4;
        shipped_file.counts = {5, 5, 5, 5, 1, 1, 1, 1};
        write_file(dir / "shipped", shipped_file.bytes());
        ProfileFile learned = shipped_file;
        learned.source = "learned";
        learned.counts = {5, 5, 5, 65, 0, 1, 2, 3};  // counts(): 10, 10, 10, 70 and 1, 2, 3, 4
        write_file(dir / "learned", learned.bytes());
        const ProfileOptions options{.shipped = dir / "shipped", .learned = dir / "learned"};
        const auto row = [](const UsageProfile& u, std::uint16_t l) {
            return std::vector<std::uint64_t>(u.counts(l).begin(), u.counts(l).end());
        };
        UsageProfile h = UsageProfile::load(options);
        REQUIRE(row(h, 0) == std::vector<std::uint64_t>{10, 10, 10, 70});
        h.refresh_80_20(profile_of("rts-recent", {80, 20, 0, 0, 0, 0, 0, 0}, 2, 4));
        const std::vector<std::uint64_t> blend0{83, 23, 3, 18}, blend1{1, 2, 3, 4};
        CHECK(row(h, 0) == blend0);
        CHECK(row(h, 1) == blend1);
        for (int cycle = 0; cycle < 3; ++cycle) {  // the shipped counts are never added on top again
            CAPTURE(cycle);
            REQUIRE(h.save());
            h = UsageProfile::load(options);
            CHECK(row(h, 0) == blend0);
            CHECK(row(h, 1) == blend1);
        }
        // Counting after the reload adds to the blend, and that survives a restart too.
        h.count(Step(0, 3, 1).view());
        REQUIRE(h.save());
        CHECK(row(UsageProfile::load(options), 0) == std::vector<std::uint64_t>{83, 23, 3, 19});
    }
}
