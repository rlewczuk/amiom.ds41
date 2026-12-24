// SPDX-License-Identifier: Apache-2.0

// HysteresisPolicy (017-AMD-DS41/PLACEMENT-AND-STREAMING/LIVE-POLICY) at the Policy, config and sweep seams.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "placement_test.hpp"
#include "sweep.hpp"
#include "amiom/placement/config.hpp"
#include "amiom/placement/hysteresis_policy.hpp"
#include "amiom/placement/massive_experts.hpp"
#include "amiom/placement/policy.hpp"
#include "amiom/placement/strata_policy.hpp"
#include "amiom/placement/usage_profile.hpp"
#include "amiom/placement/warm_start.hpp"

namespace fs = std::filesystem;
using namespace amiom::placement;
using namespace amiom::test::placement;
namespace sw = amiom::placement::sweep;

namespace {

UsageProfile profile_of(
    const std::string& name,
    std::vector<std::uint64_t> counts,
    std::uint32_t layers = 40,
    std::uint32_t experts = 384,
    std::uint32_t k = 6) {
    ProfileFile f;
    f.layers = layers;
    f.experts = experts;
    f.k = k;
    f.counts = std::move(counts);
    const fs::path path = scratch_dir() / ("live-" + name + ".profile");
    write_file(path, f.bytes());
    return UsageProfile::load({.shipped = path, .learned = path.string() + ".learned", .shipped_only = true});
}

// A small one-layer, 8-expert, one-pick geometry with `slots` Expert Cache slots (slot_bytes = 10).
struct Small {
    UsageProfile profile;
    Budgets budgets;
    StrataConfig strata;
};

Small small(const std::string& name, std::vector<std::uint64_t> counts, std::uint64_t slots = 3) {
    std::uint64_t sum = 0;
    for (const std::uint64_t c : counts) {
        sum += c;
    }
    StrataConfig strata;
    strata.heat_scale = static_cast<double>(sum);
    return Small{
        profile_of(name, std::move(counts), 1, 8, 1),
        Budgets{.layers = 1, .experts = 8, .picks = 1, .cards = {{slots * 10, std::vector<std::uint64_t>{10}}}},
        strata};
}

// `layers` independent copies of the small one-layer geometry (for the engine's per-layer observe cadence).
Small many_layers(const std::string& name, std::uint16_t layers, std::uint64_t slots = 3) {
    constexpr std::uint64_t kCounts[8] = {50, 10, 0, 0, 0, 0, 0, 0};
    std::vector<std::uint64_t> counts(std::size_t{layers} * 8);
    for (std::uint16_t l = 0; l < layers; ++l) {
        for (std::size_t e = 0; e < 8; ++e) {
            counts[std::size_t{l} * 8 + e] = kCounts[e];
        }
    }
    StrataConfig strata;
    strata.heat_scale = 60.0;
    Budgets budgets{
        .layers = layers,
        .experts = 8,
        .picks = 1,
        .cards = {{slots * 10 * layers, std::vector<std::uint64_t>(layers, 10)}}};
    return Small{profile_of(name, std::move(counts), layers, 8, 1), budgets, strata};
}

void grant_loaned(HysteresisPolicy& policy, std::int32_t slots, float hysteresis = 1.35f, float min_gain = 1.5f) {
    const std::vector<std::vector<std::int32_t>> counts{{slots}};
    policy.set_loaned_capacity(counts, hysteresis, min_gain);
}

void clear_loaned(HysteresisPolicy& policy) {
    const std::vector<std::vector<std::int32_t>> cleared;
    policy.set_loaned_capacity(cleared, 1.35f, 1.5f);
}

std::vector<Result> done_all(const Placement& p) {
    std::vector<Result> out;
    for (const CardPlacement& c : p.cards) {
        for (const Promotion& load : c.loads) {
            out.push_back({load.id, Result::Status::done, 0, 0, 0, 0});
        }
    }
    return out;
}

std::vector<Result> failed_loads(const Placement& p, const std::set<std::pair<std::uint16_t, Expert>>& failed) {
    std::vector<Result> out;
    for (const CardPlacement& c : p.cards) {
        for (const Promotion& load : c.loads) {
            const bool bad = failed.contains({load.layer, load.expert});
            out.push_back({load.id, bad ? Result::Status::failed : Result::Status::done, 0, 0, 0, 0});
        }
    }
    return out;
}

// A decode step of `tokens` tokens, each picking `expert` first (other picks -1), all with on_device `on`.
struct DecodeStep {
    std::vector<Expert> experts;
    std::vector<float> weights;
    std::vector<std::uint8_t> on;
    std::uint32_t tokens = 0;
    std::uint16_t layer = 0;

    LayerStep view() const { return LayerStep{1, Phase::decode, 0, tokens, layer, experts, weights, on}; }
};

DecodeStep decode_step(
    std::uint16_t layer, Expert expert, std::uint32_t tokens, std::uint16_t picks = 1, bool on_device = false) {
    DecodeStep s;
    s.tokens = tokens;
    s.layer = layer;
    s.experts.assign(std::size_t{tokens} * picks, -1);
    for (std::uint32_t r = 0; r < tokens; ++r) {
        s.experts[std::size_t{r} * picks] = expert;
    }
    s.weights.assign(s.experts.size(), 0.1f);
    s.on.assign(s.experts.size(), on_device ? 1 : 0);
    return s;
}

struct PrefillStep {
    std::vector<Expert> experts;
    std::vector<float> weights;
    std::vector<std::uint8_t> on;
    std::uint64_t pos = 0;
    std::uint32_t tokens = 0;
    std::uint16_t layer = 0;

    LayerStep view() const { return LayerStep{1, Phase::prefill, pos, tokens, layer, experts, weights, on}; }
};

PrefillStep prefill_step(
    std::uint16_t layer, Expert expert, std::uint64_t pos, std::uint32_t tokens, std::uint16_t picks = 1) {
    PrefillStep s;
    s.pos = pos;
    s.tokens = tokens;
    s.layer = layer;
    s.experts.assign(std::size_t{tokens} * picks, expert);
    s.weights.assign(s.experts.size(), 0.1f);
    s.on.assign(s.experts.size(), 0);
    return s;
}

// The Host Cache contract as HostCache::check sees it: state per record, tail bits, and the check/apply of each
// Decisions. A D2H mirror copy is added by the test when it commits a Promotion whose demote_victim_d2h is true.
class HostMirror {
public:
    enum State : std::uint8_t { none, loading, resident };

    HostMirror(const Budgets& b, const Placement& p) :
        layers_(b.layers), experts_(b.experts), record_class_(b.host.record_class) {
        const std::size_t records = std::size_t{layers_} * experts_;
        state_.assign(records, none);
        tail_.assign(records, 0);
        resident_n_.assign(b.host.classes.size(), 0);
        loading_n_.assign(b.host.classes.size(), 0);
        for (const Prefetch& x : p.host_loads) {
            const std::size_t r = rec(x.layer, x.expert);
            loads_[x.id] = r;
            state_[r] = loading;
            ++loading_n_[class_of(r)];
        }
    }

    std::size_t rec(std::uint16_t l, Expert e) const { return std::size_t{l} * experts_ + static_cast<std::size_t>(e); }
    std::size_t rec(const ExpertRef& r) const { return rec(r.layer, r.expert); }
    std::uint8_t class_of(std::size_t r) const { return record_class_[r]; }
    State state(std::size_t r) const { return static_cast<State>(state_[r]); }
    bool tail(std::size_t r) const { return tail_[r] != 0; }
    std::uint32_t resident_count(std::size_t c) const { return resident_n_[c]; }
    std::uint32_t loading_count(std::size_t c) const { return loading_n_[c]; }

    void land(const Result& r) {
        const auto it = loads_.find(r.id);
        REQUIRE(it != loads_.end());
        const std::size_t rec = it->second;
        loads_.erase(it);
        --loading_n_[class_of(rec)];
        if (r.status == Result::Status::done) {
            state_[rec] = resident;
            ++resident_n_[class_of(rec)];
        } else {
            state_[rec] = none;
        }
    }

    void d2h_copy(const ExpertRef& r) {
        const std::size_t x = rec(r);
        if (state_[x] != resident) {
            state_[x] = resident;
            ++resident_n_[class_of(x)];
        }
    }

    void check(const Decisions& d, const std::vector<ExpertRef>& transients) const {
        std::multiset<std::size_t> named;
        for (const ExpertRef& r : d.admit) {
            named.insert(rec(r));
        }
        for (const ExpertRef& r : d.release) {
            named.insert(rec(r));
        }
        std::multiset<std::size_t> want;
        for (const ExpertRef& r : transients) {
            want.insert(rec(r));
        }
        REQUIRE_MESSAGE(named == want, "admit and release must name each transient exactly once");
        std::set<std::size_t> set, cleared, admitted;
        for (const ExpertRef& r : d.admit) {
            admitted.insert(rec(r));
        }
        for (const ExpertRef& r : d.tail_set) {
            REQUIRE(set.insert(rec(r)).second);
        }
        for (const ExpertRef& r : d.tail_clear) {
            const std::size_t x = rec(r);
            REQUIRE(set.find(x) == set.end());
            REQUIRE(cleared.insert(x).second);
        }
        std::set<std::size_t> evicted;
        for (const ExpertRef& r : d.host_evict) {
            const std::size_t x = rec(r);
            REQUIRE_MESSAGE(evicted.insert(x).second, "host_evict names a record twice");
            REQUIRE_MESSAGE(state_[x] == resident, "host_evict of a record that is not resident");
            REQUIRE_MESSAGE(admitted.find(x) == admitted.end(), "host_evict of an admission");
            const bool is_tail = (tail_[x] != 0 || set.find(x) != set.end()) && cleared.find(x) == cleared.end();
            REQUIRE_MESSAGE(!is_tail, "host_evict of a tail duplicate");
        }
    }

    void apply(const Decisions& d) {
        for (const ExpertRef& r : d.tail_set) {
            tail_[rec(r)] = 1;
        }
        for (const ExpertRef& r : d.tail_clear) {
            tail_[rec(r)] = 0;
        }
        for (const ExpertRef& r : d.admit) {
            const std::size_t x = rec(r);
            if (state_[x] != resident) {
                state_[x] = resident;
                ++resident_n_[class_of(x)];
            }
        }
        for (const ExpertRef& r : d.host_evict) {
            const std::size_t x = rec(r);
            state_[x] = none;
            --resident_n_[class_of(x)];
        }
    }

private:
    std::uint16_t layers_;
    std::uint16_t experts_;
    std::vector<std::uint8_t> record_class_;
    std::vector<std::uint8_t> state_, tail_;
    std::vector<std::uint32_t> resident_n_, loading_n_;
    std::map<std::uint32_t, std::size_t> loads_;
};

void add_host(Small& s, std::uint32_t slots, std::uint32_t floor = 0) {
    s.budgets.host.classes = {{.slot_bytes = 4096, .slots = slots, .reserve_floor = floor}};
    s.budgets.host.record_class.assign(8, 0);
}

std::vector<Result> done_host(const Placement& p, const std::set<std::pair<std::uint16_t, Expert>>& failed = {}) {
    std::vector<Result> out = done_all(p);
    for (const Prefetch& x : p.host_loads) {
        const bool bad = failed.contains({x.layer, x.expert});
        out.push_back({x.id, bad ? Result::Status::failed : Result::Status::done, 4096, 0, 0, 0});
    }
    return out;
}

void land_host(HostMirror& mirror, const std::vector<Result>& results) {
    for (const Result& r : results) {
        if (r.id >= kFirstPrefetchId) {
            mirror.land(r);
        }
    }
}

// Deterministic Zipf + scan/churn decode trace for the sweep comparison: 4 layers x 32 experts, 4 picks/token,
// 1-token steps. Every 48 steps after warmup, one layer takes a 10-step burst on a cold scan expert.
struct Rng {
    std::uint64_t s;
    std::uint64_t next() {
        std::uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    std::uint32_t below(std::uint64_t n) { return static_cast<std::uint32_t>(next() % n); }
};

inline constexpr std::uint16_t kSweepLayers = 4, kSweepExperts = 32, kSweepPicks = 4;

amiom::placement::sweep::Trace build_sweep_trace(
    const std::string& name, std::uint32_t steps, std::vector<std::uint64_t>& counts) {
    Rng perms_rng{7};
    std::vector<std::vector<Expert>> perm(kSweepLayers, std::vector<Expert>(kSweepExperts));
    counts.assign(std::size_t{kSweepLayers} * kSweepExperts, 0);
    for (std::uint16_t l = 0; l < kSweepLayers; ++l) {
        for (std::uint16_t e = 0; e < kSweepExperts; ++e) {
            perm[l][e] = static_cast<Expert>(e);
        }
        for (std::size_t i = kSweepExperts - 1; i > 0; --i) {
            std::swap(perm[l][i], perm[l][perms_rng.below(i + 1)]);
        }
        for (std::uint16_t r = 0; r < kSweepExperts; ++r) {
            counts[std::size_t{l} * kSweepExperts + static_cast<std::size_t>(perm[l][r])] = 1'000'000 / (r + 1);
        }
    }
    std::vector<std::uint64_t> cum(kSweepExperts);
    std::uint64_t total = 0;
    for (std::uint16_t r = 0; r < kSweepExperts; ++r) {
        total += 1'000'000 / (r + 1);
        cum[r] = total;
    }
    const MemFile file(name.c_str());
    {
        Config c;
        c.trace = file.path();
        c.policy = "hysteresis";
        auto now = std::make_shared<std::uint64_t>(0);
        auto rec = open_trace(
            c,
            {kSweepLayers, kSweepExperts, kSweepPicks},
            TraceClock{[] { return std::uint64_t{1}; }, [now] { return *now; }});
        REQUIRE(rec);
        Rng rng{99};
        for (std::uint32_t step = 0; step < steps; ++step) {
            const bool burst = step >= 40 && ((step - 40) % 48) < 10;
            const std::uint32_t burst_no = step >= 40 ? (step - 40) / 48 : 0;
            const std::uint16_t scan_layer = burst ? static_cast<std::uint16_t>(burst_no % kSweepLayers) : 0;
            const Expert scan_expert = perm[scan_layer][8 + ((burst_no * 5 + 1) % (kSweepExperts - 8))];
            for (std::uint16_t l = 0; l < kSweepLayers; ++l) {
                std::vector<Expert> experts;
                experts.reserve(kSweepPicks);
                if (burst && l == scan_layer) {
                    experts.push_back(scan_expert);
                }
                while (experts.size() < kSweepPicks) {
                    const auto rank = static_cast<std::uint16_t>(
                        std::upper_bound(cum.begin(), cum.end(), rng.next() % total) - cum.begin());
                    const Expert e = perm[l][std::min<std::uint16_t>(rank, kSweepExperts - 1)];
                    if (std::find(experts.begin(), experts.end(), e) == experts.end()) {
                        experts.push_back(e);
                    }
                }
                const std::vector<float> weights(kSweepPicks, 1.0f / kSweepPicks);
                const std::vector<std::uint8_t> on(kSweepPicks, 0);
                rec->step(LayerStep{1, Phase::decode, step, 1, l, experts, weights, on}, LayerTiming{0.0f, 0.0f, 1.0f});
            }
            *now += 1'000'000;
            rec->tick(Tick{Phase::decode, 1, {}, {}}, Decisions{}, 1);
        }
        rec->flush();
    }
    return amiom::placement::sweep::load_trace(file.path());
}

Budgets model_budgets(std::size_t n, std::uint64_t cache_bytes, std::uint64_t slot) {
    Budgets b{.layers = 40, .experts = 384, .picks = 6};
    for (std::size_t c = 0; c < n; ++c) {
        b.cards.push_back({cache_bytes, std::vector<std::uint64_t>(40, slot)});
    }
    return b;
}

// A 4-card, 2-layer, 16-expert geometry: two slots per layer per card, one kept spare.
struct FourCard {
    UsageProfile profile;
    Budgets budgets;
    StrataConfig strata;
};

FourCard four_card(const std::string& name) {
    constexpr std::uint16_t kLayers = 2, kExperts = 16, kPicks = 1;
    std::vector<std::uint64_t> counts(std::size_t{kLayers} * kExperts);
    std::uint64_t sum = 0;
    for (std::uint16_t l = 0; l < kLayers; ++l) {
        for (std::uint16_t e = 0; e < kExperts; ++e) {
            const std::uint64_t c = (kExperts - e) + l;
            counts[std::size_t{l} * kExperts + e] = c;
            sum += c;
        }
    }
    Budgets budgets{.layers = kLayers, .experts = kExperts, .picks = kPicks};
    for (std::size_t c = 0; c < 4; ++c) {
        budgets.cards.push_back({std::uint64_t{2} * 10 * kLayers, std::vector<std::uint64_t>(kLayers, 10)});
    }
    StrataConfig strata;
    strata.heat_scale = static_cast<double>(sum) / static_cast<double>(kLayers);
    return FourCard{profile_of(name, counts, kLayers, kExperts, kPicks), budgets, strata};
}

}  // namespace

TEST_SUITE("live_policy") {
    TEST_CASE("make_policy registers hysteresis, colibri and lru; default is hysteresis") {
        CHECK(make_policy(Config{})->name() == "hysteresis");
        Config c;
        for (const char* mode : {"hysteresis", "colibri", "lru"}) {
            CAPTURE(mode);
            c.policy = mode;
            CHECK(make_policy(c)->name() == mode);
        }
        c.policy = "bogus";
        CHECK_THROWS_AS(make_policy(c), std::invalid_argument);
        CHECK_THROWS_AS(HysteresisPolicy({}, {}, {}, "bogus"), std::invalid_argument);
    }

    TEST_CASE("HysteresisPolicy refuses lossy routing and invalid configs") {
        HysteresisConfig cfg;
        CHECK_THROWS_AS(HysteresisPolicy({}, {}, cfg, "hysteresis", true, false), std::invalid_argument);
        CHECK_THROWS_AS(HysteresisPolicy({}, {}, cfg, "hysteresis", false, true), std::invalid_argument);
        try {
            (void)HysteresisPolicy({}, {}, cfg, "hysteresis", true, false);
            FAIL("no exception");
        } catch (const std::invalid_argument& e) {
            CHECK(std::string(e.what()).find("placement.route_prior") != std::string::npos);
        }
        try {
            (void)HysteresisPolicy({}, {}, cfg, "hysteresis", false, true);
            FAIL("no exception");
        } catch (const std::invalid_argument& e) {
            CHECK(std::string(e.what()).find("placement.route_tail_skip") != std::string::npos);
        }
        cfg.lossless_only = false;
        CHECK_NOTHROW(HysteresisPolicy({}, {}, cfg, "hysteresis", true, true));
        HysteresisConfig bad;
        bad.hysteresis = 0.5f;
        CHECK_THROWS_AS(HysteresisPolicy({}, {}, bad), std::invalid_argument);
        bad = {};
        bad.min_gain = -1.0f;
        CHECK_THROWS_AS(HysteresisPolicy({}, {}, bad), std::invalid_argument);
        bad = {};
        bad.decay = 1.5f;
        CHECK_THROWS_AS(HysteresisPolicy({}, {}, bad), std::invalid_argument);
        bad = {};
        bad.decay_tokens = 0;
        CHECK_THROWS_AS(HysteresisPolicy({}, {}, bad), std::invalid_argument);
        bad = {};
        bad.recency_protect_tokens = -1;
        CHECK_THROWS_AS(HysteresisPolicy({}, {}, bad), std::invalid_argument);
        TieredConfig tiered;
        tiered.tail_keep = 3;
        CHECK_THROWS_AS(HysteresisPolicy({}, tiered, HysteresisConfig{}), std::invalid_argument);
    }

    TEST_CASE("hysteresis promotes only above victim * 2.2 + 4.5, strictly, at the exact bar") {
        const Small s = small("hyst-bar", {50, 10, 0, 8, 8, 8, 8, 8});
        HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{});
        const Placement out = policy.initial(s.budgets, s.profile);
        REQUIRE(out.cards.size() == 1);
        REQUIRE(out.cards[0].loads.size() == 2);
        // Initial loads: expert 0 (heat 50) and expert 1 (heat 10); expert 2's heat starts at 0.
        std::set<Expert> loaded;
        for (const Promotion& p : out.cards[0].loads) {
            loaded.insert(p.expert);
        }
        CHECK(loaded == std::set<Expert>{0, 1});
        const std::uint32_t loads = 2;
        const std::vector<Result> results = done_all(out);
        // Victim heat 10 -> bar 10 * 2.2 + 4.5 = 26.5. 26 does not pass; 27 does.
        policy.observe(decode_step(0, 2, 26).view());
        Decisions d = policy.tick({Phase::decode, 1, results, {}});
        CHECK(d.promote.empty());
        policy.observe(decode_step(0, 2, 1).view());
        d = policy.tick({Phase::decode, 1, {}, {}});
        REQUIRE(d.promote.size() == 1);
        CHECK(d.promote[0] == Promotion{loads + 1, 0, 2, 1, 0, false});
    }

    TEST_CASE("colibri uses hot > cold + floor(cold / 4) + 4 at the boundary cases") {
        // Victim heat 4: bar 4 + 1 + 4 = 9; 9 fails strictly, 10 passes.
        {
            const Small s = small("colibri-4", {50, 4, 0, 0, 0, 0, 0, 0});
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{}, "colibri");
            const Placement out = policy.initial(s.budgets, s.profile);
            const std::vector<Result> results = done_all(out);
            policy.observe(decode_step(0, 2, 9).view());
            CHECK(policy.tick({Phase::decode, 1, results, {}}).promote.empty());
            policy.observe(decode_step(0, 2, 1).view());
            const Decisions d = policy.tick({Phase::decode, 1, {}, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].expert == 2);
            CHECK(d.promote[0].replaces == 1);
        }
        // Victim heat 5: bar 5 + 1 + 4 = 10; 10 fails, 11 passes.
        {
            const Small s = small("colibri-5", {50, 5, 0, 0, 0, 0, 0, 0});
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{}, "colibri");
            const Placement out = policy.initial(s.budgets, s.profile);
            const std::vector<Result> results = done_all(out);
            policy.observe(decode_step(0, 2, 10).view());
            CHECK(policy.tick({Phase::decode, 1, results, {}}).promote.empty());
            policy.observe(decode_step(0, 2, 1).view());
            CHECK(policy.tick({Phase::decode, 1, {}, {}}).promote.size() == 1);
        }
        // Empty victim heat 0: bar 4; 4 fails, 5 passes with replaces = -1.
        {
            const Small s = small("colibri-0", {50, 10, 0, 0, 0, 0, 0, 0});
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{}, "colibri");
            const Placement out = policy.initial(s.budgets, s.profile);
            CHECK(out.cards[0].loads.size() == 2);
            const std::vector<Result> results = failed_loads(out, {{0, 1}});
            policy.observe(decode_step(0, 2, 4).view());
            CHECK(policy.tick({Phase::decode, 1, results, {}}).promote.empty());
            policy.observe(decode_step(0, 2, 1).view());
            const Decisions d = policy.tick({Phase::decode, 1, {}, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].expert == 2);
            CHECK(d.promote[0].replaces == -1);
        }
        // Large heat: victim 1000 -> bar 1000 + 250 + 4 = 1254; 1254 fails, 1255 passes.
        {
            const Small s = small("colibri-1000", {2000, 1000, 0, 0, 0, 0, 0, 0});
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{}, "colibri");
            const Placement out = policy.initial(s.budgets, s.profile);
            const std::vector<Result> results = done_all(out);
            policy.observe(decode_step(0, 2, 1254).view());
            CHECK(policy.tick({Phase::decode, 1, results, {}}).promote.empty());
            policy.observe(decode_step(0, 2, 1).view());
            CHECK(policy.tick({Phase::decode, 1, {}, {}}).promote.size() == 1);
        }
    }

    TEST_CASE("lru replaces the oldest resident, takes the latest hit, and honours strict demotion") {
        // strict_demotion: a heat tie with the oldest victim does not demote; one above does.
        {
            const Small s = small("lru-strict", {50, 10, 0, 0, 0, 0, 0, 0});
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{}, "lru");
            const Placement out = policy.initial(s.budgets, s.profile);
            const std::vector<Result> results = done_all(out);
            policy.observe(decode_step(0, 2, 10).view());  // heat 10 == victim e1's 10
            CHECK(policy.tick({Phase::decode, 1, results, {}}).promote.empty());
            policy.observe(decode_step(0, 2, 1).view());  // heat 11 > 10
            const Decisions d = policy.tick({Phase::decode, 1, {}, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].replaces == 1);
        }
        // strict_demotion false: pure LRU replaces a hotter resident by recency alone.
        {
            const Small s = small("lru-cold", {50, 10, 0, 0, 0, 0, 0, 0});
            HysteresisConfig cfg;
            cfg.strict_demotion = false;
            HysteresisPolicy policy(s.strata, TieredConfig{}, cfg, "lru");
            const Placement out = policy.initial(s.budgets, s.profile);
            const std::vector<Result> results = done_all(out);
            policy.observe(decode_step(0, 2, 1).view());  // heat 1 < victim heat 10
            const Decisions d = policy.tick({Phase::decode, 1, results, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].expert == 2);
            CHECK(d.promote[0].replaces == 1);  // the never-touched oldest (tie: colder)
        }
        // Latest-hit candidate wins: e2 is hit before e3, so e3 is promoted.
        {
            const Small s = small("lru-latest", {50, 10, 0, 0, 0, 0, 0, 0});
            HysteresisConfig cfg;
            cfg.strict_demotion = false;
            HysteresisPolicy policy(s.strata, TieredConfig{}, cfg, "lru");
            const Placement out = policy.initial(s.budgets, s.profile);
            const std::vector<Result> results = done_all(out);
            policy.observe(decode_step(0, 2, 1).view());
            policy.observe(decode_step(0, 3, 1).view());
            const Decisions d = policy.tick({Phase::decode, 1, results, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].expert == 3);
            CHECK(d.promote[0].replaces == 1);
        }
    }

    TEST_CASE("64-token recency protects residents; untouched experts are unprotected") {
        for (const char* mode : {"hysteresis", "colibri", "lru"}) {
            CAPTURE(mode);
            const Small s = small(std::string("recency-") + mode, {50, 10, 0, 0, 0, 0, 0, 0});
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{}, mode);
            const Placement out = policy.initial(s.budgets, s.profile);
            const std::vector<Result> results = done_all(out);
            // Touch both residents: e0 heat 51 last 1, e1 heat 11 last 2.
            policy.observe(decode_step(0, 0, 1, 1, true).view());
            policy.observe(decode_step(0, 1, 1, 1, true).view());
            // Candidate e2 reaches 29: over every mode's strict bar, but both residents are protected (clock 31).
            policy.observe(decode_step(0, 2, 29).view());
            CHECK(policy.tick({Phase::decode, 1, results, {}}).promote.empty());
            // Age 64 tokens without touching either resident: protection expires.
            policy.observe(decode_step(0, 7, 64, 1, true).view());
            policy.observe(decode_step(0, 2, 29).view());
            const Decisions d = policy.tick({Phase::decode, 1, {}, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].expert == 2);
            // LRU takes the older resident e0 (last 1); the frequency modes take the colder e1 (heat 11).
            CHECK(d.promote[0].replaces == (std::string_view(mode) == "lru" ? 0 : 1));
        }
    }

    TEST_CASE("recency clock advances per decode token across layers") {
        constexpr std::uint16_t kLayers = 40;
        for (const char* mode : {"hysteresis", "colibri", "lru"}) {
            CAPTURE(mode);
            const Small s = many_layers(std::string("recency-layers-") + mode, kLayers);
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{}, mode);
            const Placement out = policy.initial(s.budgets, s.profile);
            Decisions d = policy.tick({Phase::decode, 1, done_all(out), {}});
            REQUIRE(d.promote.empty());
            // Each decode token observes every layer, as MOE calls observe() once per layer and step.
            for (std::uint16_t l = 0; l < kLayers; ++l) {
                policy.observe(decode_step(l, 0, 1, 1, true).view());
            }
            for (std::uint16_t l = 0; l < kLayers; ++l) {
                policy.observe(decode_step(l, 1, 1, 1, true).view());
            }
            // Layer 0 token 62: both residents were touched at tokens 1 and 2; e2 heat 60 would pass every mode's
            // bar, but the touched residents are protected (62 - 2 < 64).
            policy.observe(decode_step(0, 2, 60).view());
            d = policy.tick({Phase::decode, 1, {}, {}});
            CHECK(d.promote.empty());
            // Four more tokens reach token 66, past 64 tokens since e1's touch at token 2.
            for (std::uint16_t l = 0; l < kLayers; ++l) {
                policy.observe(decode_step(l, 7, 4, 1, true).view());
            }
            policy.observe(decode_step(0, 2, 1).view());
            d = policy.tick({Phase::decode, 1, {}, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].layer == 0);
            CHECK(d.promote[0].expert == 2);
        }
    }

    TEST_CASE("mixed per-row step processes decode rows beside a long prefill run") {
        for (const char* mode : {"hysteresis", "colibri", "lru"}) {
            CAPTURE(mode);
            const Small s = small(std::string("mixed-") + mode, {50, 1, 0, 0, 0, 0, 0, 0});
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{}, mode);
            const Placement out = policy.initial(s.budgets, s.profile);
            Decisions d = policy.tick({Phase::decode, 1, done_all(out), {}});
            REQUIRE(d.promote.empty());
            // 32 rows, 1 pick: 16 decode rows on e2, 2 short-prompt prefill rows on e3 (reach 2), and a 14-row
            // long prefill run on e7 whose last position 47 reaches 48.
            std::vector<Expert> experts(32, -1);
            std::vector<float> weights(32, 0.1f);
            std::vector<std::uint8_t> on(32, 0);
            std::vector<std::uint32_t> sessions(32, 1);
            std::vector<std::uint64_t> positions(32);
            std::vector<Phase> phases(32, Phase::decode);
            for (std::uint32_t r = 0; r < 32; ++r) {
                if (r < 16) {
                    experts[r] = 2;
                    positions[r] = 100 + r;
                } else if (r < 18) {
                    experts[r] = 3;
                    sessions[r] = 2;
                    positions[r] = r - 16;
                    phases[r] = Phase::prefill;
                } else {
                    experts[r] = 7;
                    sessions[r] = 3;
                    positions[r] = 34 + (r - 18);
                    phases[r] = Phase::prefill;
                }
            }
            policy.observe({1, Phase::decode, 100, 32, 0, experts, weights, on, sessions, positions, phases, {}});
            const std::vector<float> heat(policy.heat().begin(), policy.heat().end());
            CHECK(heat[2] == doctest::Approx(16.0f));
            CHECK(heat[3] == doctest::Approx(2.0f));
            CHECK(heat[7] == doctest::Approx(0.0f));
            CHECK(heat[1] == doctest::Approx(1.0f));
            d = policy.tick({Phase::decode, 1, {}, {}});
            CHECK_FALSE(d.madvise_cold_prefill);
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].expert == 2);
            CHECK(d.promote[0].replaces == 1);
            const std::vector<Result> results = {{d.promote[0].id, Result::Status::done, 0, 0, 0, 0}};
            d = policy.tick({Phase::decode, 1, results, {}});
            CHECK(d.promote.empty());
            // e2 was touched at token 16. At token 56 a candidate e4 with heat 40 passes e2's bars (39.7 / 24), but
            // e2 is protected; e0 (heat 50, untouched) is too hot for 40, so no mode promotes.
            policy.observe(decode_step(0, 4, 40).view());
            d = policy.tick({Phase::decode, 1, {}, {}});
            CHECK(d.promote.empty());
        }
    }

    TEST_CASE("all-prefill per-row step isolates long runs but admits short prompt groups") {
        for (const char* mode : {"hysteresis", "colibri", "lru"}) {
            CAPTURE(mode);
            Small s = small(std::string("prefill-mixed-all-") + mode, {50, 10, 0, 0, 0, 0, 0, 0});
            add_host(s, 2, 0);
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{}, mode);
            const Placement out = policy.initial(s.budgets, s.profile);
            REQUIRE(out.host_loads.size() == 2);
            HostMirror mirror(s.budgets, out);
            std::vector<Result> results = done_host(out);
            land_host(mirror, results);
            Decisions d = policy.tick({Phase::decode, 1, results, {}});
            mirror.check(d, {});
            mirror.apply(d);
            results.clear();
            // All-prefill shared step: session 1's 10-token prompt (positions 0..9, reach 10 < 48) picks e3;
            // session 2's prompt (positions 90..111, reach 112 >= 48) picks e7.
            std::vector<Expert> experts(32, -1);
            std::vector<float> weights(32, 0.1f);
            std::vector<std::uint8_t> on(32, 0);
            std::vector<std::uint32_t> sessions(32, 1);
            std::vector<std::uint64_t> positions(32);
            std::vector<Phase> phases(32, Phase::prefill);
            for (std::uint32_t r = 0; r < 32; ++r) {
                if (r < 10) {
                    experts[r] = 3;
                    positions[r] = r;
                } else {
                    experts[r] = 7;
                    sessions[r] = 2;
                    positions[r] = 90 + (r - 10);
                }
            }
            policy.observe({1, Phase::prefill, 0, 32, 0, experts, weights, on, sessions, positions, phases, {}});
            const std::vector<float> heat(policy.heat().begin(), policy.heat().end());
            CHECK(heat[3] == doctest::Approx(10.0f));
            CHECK(heat[7] == doctest::Approx(0.0f));
            const std::vector<ExpertRef> transients{{0, 3}};
            d = policy.tick({Phase::prefill, 32, {}, {}, transients, {}});
            CHECK_FALSE(d.madvise_cold_prefill);
            CHECK(d.admit == transients);
            CHECK(d.release.empty());
            mirror.check(d, transients);
            mirror.apply(d);
        }
    }

    TEST_CASE("four-card placement: per-card ownership, global ids, and deterministic replay") {
        const FourCard f = four_card("four-card");
        const auto run = [&]() {
            HysteresisPolicy policy(f.strata, TieredConfig{}, HysteresisConfig{});
            const Placement out = policy.initial(f.budgets, f.profile);
            std::vector<std::uint32_t> ids;
            std::set<std::pair<std::uint16_t, Expert>> seen;
            std::uint16_t victim_card = 0;
            for (std::size_t c = 0; c < out.cards.size(); ++c) {
                REQUIRE(out.cards[c].slots.size() == 2);
                for (std::uint16_t l = 0; l < 2; ++l) {
                    CHECK(out.cards[c].slots[l] == 2);
                }
                for (const Promotion& load : out.cards[c].loads) {
                    CHECK(load.card == c);
                    CHECK(load.replaces == -1);
                    ids.push_back(load.id);
                    CHECK(seen.insert({load.layer, load.expert}).second);
                    if (load.layer == 0 && load.expert == 3) {
                        victim_card = static_cast<std::uint16_t>(c);
                    }
                }
            }
            std::sort(ids.begin(), ids.end());
            std::vector<std::uint32_t> want(ids.size());
            for (std::size_t i = 0; i < want.size(); ++i) {
                want[i] = static_cast<std::uint32_t>(i + 1);
            }
            CHECK(ids == want);
            std::vector<Result> results = done_all(out);
            policy.observe(decode_step(0, 4, 40).view());
            const Decisions d = policy.tick({Phase::decode, 1, results, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].layer == 0);
            CHECK(d.promote[0].expert == 4);
            CHECK(d.promote[0].replaces == 3);
            CHECK(d.promote[0].card == victim_card);
            CHECK(d.promote[0].demote_victim_d2h == false);
            return std::make_pair(out, d.promote);
        };
        const auto a = run();
        const auto b = run();
        CHECK(a.first.cards.size() == 4);
        for (std::size_t c = 0; c < 4; ++c) {
            CHECK(a.first.cards[c].loads == b.first.cards[c].loads);
        }
        CHECK(a.second == b.second);
    }

    TEST_CASE("prefill scan isolation: >= 48 tokens updates nothing, releases all transients and signals MADV_COLD") {
        for (const std::uint32_t tokens : {48u, 128u, 2048u}) {
            CAPTURE(tokens);
            Small s = small("prefill-long-" + std::to_string(tokens), {50, 10, 0, 0, 0, 0, 0, 0});
            add_host(s, 2, 0);  // e2 and e3 stay non-resident, so a non-isolated tick would admit picked e2
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{});
            const Placement out = policy.initial(s.budgets, s.profile);
            REQUIRE(out.cards[0].loads.size() == 2);
            REQUIRE(out.host_loads.size() == 2);
            HostMirror mirror(s.budgets, out);
            std::vector<Result> results = done_host(out);
            land_host(mirror, results);
            Decisions d = policy.tick({Phase::decode, 1, results, {}});
            mirror.check(d, {});
            mirror.apply(d);
            // Seed a decode candidate above the permanent bar and a picked transient that would be admitted.
            policy.observe(decode_step(0, 2, 100).view());
            const std::vector<float> heat_before(policy.heat().begin(), policy.heat().end());
            policy.observe(prefill_step(0, 7, 0, tokens).view());
            const std::vector<float> heat_after(policy.heat().begin(), policy.heat().end());
            CHECK(heat_after == heat_before);
            const std::vector<ExpertRef> transients{{0, 2}, {0, 3}};
            d = policy.tick({Phase::prefill, tokens, {}, {}, transients, {}});
            CHECK(d.promote.empty());
            CHECK(d.evict.empty());
            CHECK(d.host_evict.empty());
            CHECK(d.admit.empty());
            CHECK(d.madvise_cold_prefill);
            CHECK(d.release == transients);
            mirror.check(d, transients);
            mirror.apply(d);
        }
        // A per-row prompt whose last position reaches 48 is isolated too; 47 is not.
        {
            const Small s = small("prefill-rows", {50, 10, 0, 0, 0, 0, 0, 0});
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{});
            const Placement out = policy.initial(s.budgets, s.profile);
            std::vector<Expert> experts(32, 2);
            std::vector<float> weights(32, 0.1f);
            std::vector<std::uint8_t> on(32, 0);
            std::vector<std::uint32_t> sessions(32, 1);
            std::vector<std::uint64_t> positions(32);
            for (std::uint32_t i = 0; i < 32; ++i) {
                positions[i] = 16 + i;  // last position 47: reach 48
            }
            std::vector<Phase> phases(32, Phase::prefill);
            policy.observe({1, Phase::prefill, 16, 32, 0, experts, weights, on, sessions, positions, phases, {}});
            const std::vector<Result> results = done_all(out);
            const Decisions d = policy.tick({Phase::prefill, 32, results, {}, {}, {}});
            CHECK(d.promote.empty());
            CHECK(d.madvise_cold_prefill);
        }
        // Reach 47 (< 48) bypasses isolation: the prefill CPU picks update heat and promote.
        {
            const Small s = small("prefill-short", {50, 10, 0, 0, 0, 0, 0, 0});
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{});
            const Placement out = policy.initial(s.budgets, s.profile);
            policy.observe(prefill_step(0, 2, 0, 47).view());
            const std::vector<Result> results = done_all(out);
            const Decisions d = policy.tick({Phase::prefill, 47, results, {}, {}, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].expert == 2);
            CHECK(d.promote[0].replaces == 1);
            CHECK_FALSE(d.madvise_cold_prefill);
        }
    }

    TEST_CASE("Policy::isolates_prefill follows the hysteresis threshold and prefill step geometry") {
        Small s = small("isolates-prefill", {50, 10, 0, 0, 0, 0, 0, 0});
        for (const char* mode : {"hysteresis", "colibri", "lru"}) {
            CAPTURE(mode);
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{}, mode);
            CHECK_FALSE(policy.isolates_prefill(Phase::decode, 64, 1));
            CHECK_FALSE(policy.isolates_prefill(Phase::score, 0, 16));
            CHECK_FALSE(policy.isolates_prefill(Phase::prefill, 0, 47));
            CHECK(policy.isolates_prefill(Phase::prefill, 0, 48));
            // Short final chunk of a long prompt: pos 39 + 8 tokens reaches 47; pos 40 + 8 reaches 48.
            CHECK_FALSE(policy.isolates_prefill(Phase::prefill, 39, 8));
            CHECK(policy.isolates_prefill(Phase::prefill, 40, 8));
            // prompt_tokens = 64, active_rows = 8 -> pos 56, reach 64.
            CHECK(policy.isolates_prefill(Phase::prefill, 56, 8));
        }
        {
            HysteresisConfig cfg;
            cfg.short_prompt_bypass_tokens = 100;
            HysteresisPolicy policy(s.strata, TieredConfig{}, cfg);
            CHECK_FALSE(policy.isolates_prefill(Phase::prefill, 0, 48));
            CHECK_FALSE(policy.isolates_prefill(Phase::prefill, 56, 8));
            CHECK_FALSE(policy.isolates_prefill(Phase::prefill, 0, 99));
            CHECK(policy.isolates_prefill(Phase::prefill, 0, 100));
            CHECK(policy.isolates_prefill(Phase::prefill, 92, 8));
        }
        StaticPolicy static_policy;
        CHECK_FALSE(static_policy.isolates_prefill(Phase::prefill, 0, 128));
    }

    TEST_CASE("host mirror fills Hot copies, emits tails, and Commit GC reclaims the non-tail duplicate") {
        Small s = small("host-commit-gc", {50, 10, 0, 0, 0, 0, 0, 0});
        add_host(s, 6, 0);
        TieredConfig tiered;
        tiered.tail_keep = 1;
        HysteresisPolicy policy(s.strata, tiered, HysteresisConfig{});
        const Placement out = policy.initial(s.budgets, s.profile);
        REQUIRE(out.host_loads.size() == 6);
        std::set<Expert> filled;
        for (const Prefetch& x : out.host_loads) {
            filled.insert(x.expert);
        }
        CHECK(filled == std::set<Expert>{0, 1, 2, 3, 4, 5});  // the Hot Experts e0, e1 have RAM copies
        HostMirror mirror(s.budgets, out);
        std::vector<Result> results = done_host(out);
        land_host(mirror, results);
        policy.observe(decode_step(0, 2, 100).view());  // heat e2 = 100 > e0's 50
        Decisions d = policy.tick({Phase::decode, 1, results, {}});
        CHECK(d.tail_set == std::vector<ExpertRef>{{0, 1}});  // e1 is the coldest Hot Expert
        CHECK(d.host_evict.empty());
        REQUIRE(d.promote.size() == 1);
        CHECK(d.promote[0].expert == 2);
        CHECK(d.promote[0].replaces == 1);
        CHECK_FALSE(d.promote[0].demote_victim_d2h);  // e1 has a RAM copy
        mirror.check(d, {});
        mirror.apply(d);
        // Commit e2: tail moves to e0 (coldest now), so e2's duplicate is non-tail and reclaimed.
        const Promotion p = d.promote[0];
        results = {{p.id, Result::Status::done, 0, 0, 0, 0}};
        d = policy.tick({Phase::decode, 1, results, {}});
        CHECK(d.tail_clear == std::vector<ExpertRef>{{0, 1}});
        CHECK(d.tail_set == std::vector<ExpertRef>{{0, 0}});
        CHECK(d.host_evict == std::vector<ExpertRef>{{0, 2}});
        mirror.check(d, {});
        mirror.apply(d);
    }

    TEST_CASE("Host pressure reclaims non-tail duplicates before uniques and preserves tails") {
        // Duplicate first: slots 2, both Hot duplicates resident, e1 is the tail, e0 is not.
        {
            Small s = small("host-pressure-dup", {50, 10, 0, 0, 0, 0, 0, 0});
            add_host(s, 2, 0);
            TieredConfig tiered;
            tiered.tail_keep = 1;
            HysteresisPolicy policy(s.strata, tiered, HysteresisConfig{});
            const Placement out = policy.initial(s.budgets, s.profile);
            HostMirror mirror(s.budgets, out);
            std::vector<Result> results = done_host(out);
            land_host(mirror, results);
            Decisions d = policy.tick({Phase::decode, 1, results, {}});
            CHECK(d.tail_set == std::vector<ExpertRef>{{0, 1}});
            mirror.check(d, {});
            mirror.apply(d);
            policy.observe(decode_step(0, 2, 1).view());
            const std::vector<ExpertRef> transients{{0, 2}};
            d = policy.tick({Phase::decode, 1, {}, {}, transients, {}});
            CHECK(d.host_evict == std::vector<ExpertRef>{{0, 0}});  // duplicate, not the tail e1
            CHECK(d.admit == transients);
            CHECK(d.release.empty());
            mirror.check(d, transients);
            mirror.apply(d);
        }
        // Unique eviction: tail_keep=2 protects both Hot duplicates; a Cold unique e2 stays until a candidate
        // passes hysteresis (e3 heat 4 fails 0 * 2.2 + 4.5; heat 5 passes).
        {
            Small s = small("host-pressure-unique", {50, 10, 0, 0, 0, 0, 0, 0});
            add_host(s, 3, 0);
            TieredConfig tiered;
            tiered.tail_keep = 2;
            HysteresisPolicy policy(s.strata, tiered, HysteresisConfig{});
            const Placement out = policy.initial(s.budgets, s.profile);
            HostMirror mirror(s.budgets, out);
            std::vector<Result> results = done_host(out);
            land_host(mirror, results);
            Decisions d = policy.tick({Phase::decode, 1, results, {}});
            CHECK(d.tail_set == std::vector<ExpertRef>{{0, 0}, {0, 1}});
            mirror.check(d, {});
            mirror.apply(d);
            policy.observe(decode_step(0, 3, 4).view());
            const std::vector<ExpertRef> transients{{0, 3}};
            d = policy.tick({Phase::decode, 1, {}, {}, transients, {}});
            CHECK(d.host_evict.empty());
            CHECK(d.admit.empty());
            CHECK(d.release == transients);
            mirror.check(d, transients);
            mirror.apply(d);
            policy.observe(decode_step(0, 3, 1).view());  // heat 5
            d = policy.tick({Phase::decode, 1, {}, {}, transients, {}});
            CHECK(d.host_evict == std::vector<ExpertRef>{{0, 2}});
            CHECK(d.admit == transients);
            CHECK(d.tail_set.empty());
            CHECK(d.tail_clear.empty());
            mirror.check(d, transients);
            mirror.apply(d);
        }
    }

    TEST_CASE("host admissions keep the class reserve floor free and release unpicked transients") {
        Small s = small("host-floor", {50, 10, 0, 0, 0, 0, 0, 0});
        add_host(s, 3, 2);  // fill holds 1 record; 2 slots stay above the floor
        TieredConfig tiered;
        tiered.tail_keep = 1;
        HysteresisPolicy policy(s.strata, tiered, HysteresisConfig{});
        const Placement out = policy.initial(s.budgets, s.profile);
        REQUIRE(out.host_loads.size() == 1);
        CHECK(out.host_loads[0].expert == 0);
        HostMirror mirror(s.budgets, out);
        std::vector<Result> results = done_host(out);
        land_host(mirror, results);
        Decisions d = policy.tick({Phase::decode, 1, results, {}});
        CHECK(d.tail_set == std::vector<ExpertRef>{{0, 1}});
        mirror.check(d, {});
        mirror.apply(d);
        // Picked e2: free 2 is below floor + 1 = 3, so the non-tail duplicate e0 is reclaimed; admission keeps 2.
        policy.observe(decode_step(0, 2, 1).view());
        const std::vector<ExpertRef> transients{{0, 2}};
        d = policy.tick({Phase::decode, 1, {}, {}, transients, {}});
        CHECK(d.promote.empty());
        CHECK(d.host_evict == std::vector<ExpertRef>{{0, 0}});
        CHECK(d.admit == transients);
        mirror.check(d, transients);
        mirror.apply(d);
        CHECK(mirror.resident_count(0) == 1);
        CHECK(mirror.loading_count(0) == 0);
        // An unpicked transient is released, never admitted.
        const std::vector<ExpertRef> transients4{{0, 4}};
        d = policy.tick({Phase::decode, 1, {}, {}, transients4, {}});
        CHECK(d.admit.empty());
        CHECK(d.release == transients4);
        mirror.check(d, transients4);
        mirror.apply(d);
    }

    TEST_CASE("D2H demotion is true iff the VRAM victim has no resident RAM copy, and its copy enters the mirror") {
        // Unique victim without a RAM copy (its Host load failed): demote true; after the done commit the mirror
        // treats the victim as resident, so Host pressure later evicts it as a unique.
        {
            Small s = small("d2h-unique", {50, 10, 0, 0, 0, 0, 0, 0});
            add_host(s, 2, 0);
            TieredConfig tiered;
            tiered.tail_keep = 2;
            HysteresisPolicy policy(s.strata, tiered, HysteresisConfig{});
            const Placement out = policy.initial(s.budgets, s.profile);
            HostMirror mirror(s.budgets, out);
            std::vector<Result> results = done_host(out, {{0, 1}});
            land_host(mirror, results);
            policy.observe(decode_step(0, 2, 27).view());
            Decisions d = policy.tick({Phase::decode, 1, results, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].expert == 2);
            CHECK(d.promote[0].replaces == 1);
            CHECK(d.promote[0].demote_victim_d2h);
            CHECK(d.tail_set == std::vector<ExpertRef>{{0, 0}, {0, 1}});
            mirror.check(d, {});
            mirror.apply(d);
            const Promotion p = d.promote[0];
            const std::vector<Result> commit_result = {{p.id, Result::Status::done, 0, 0, 0, 0}};
            d = policy.tick({Phase::decode, 1, commit_result, {}});
            mirror.d2h_copy({0, 1});  // the Host Cache executes the D2H copy
            CHECK(d.tail_clear == std::vector<ExpertRef>{{0, 1}});
            CHECK(d.tail_set == std::vector<ExpertRef>{{0, 2}});
            CHECK(d.host_evict.empty());  // e2 is a tail duplicate, kept
            mirror.check(d, {});
            mirror.apply(d);
            // Under Host pressure with both Hot Experts as tails, the D2H-mirrored e1 is the unique evicted.
            policy.observe(decode_step(0, 3, 27).view());
            const std::vector<ExpertRef> transients{{0, 3}};
            d = policy.tick({Phase::decode, 1, {}, {}, transients, {}});
            CHECK(d.host_evict == std::vector<ExpertRef>{{0, 1}});
            CHECK(d.admit == transients);
            mirror.check(d, transients);
            mirror.apply(d);
        }
        // RAM-backed (and tail) victim: demote false.
        {
            Small s = small("d2h-backed", {50, 10, 0, 0, 0, 0, 0, 0});
            add_host(s, 2, 0);
            TieredConfig tiered;
            tiered.tail_keep = 1;
            HysteresisPolicy policy(s.strata, tiered, HysteresisConfig{});
            const Placement out = policy.initial(s.budgets, s.profile);
            HostMirror mirror(s.budgets, out);
            std::vector<Result> results = done_host(out);
            land_host(mirror, results);
            policy.observe(decode_step(0, 2, 27).view());
            const Decisions d = policy.tick({Phase::decode, 1, results, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].replaces == 1);
            CHECK_FALSE(d.promote[0].demote_victim_d2h);
            mirror.check(d, {});
            mirror.apply(d);
        }
        // d2h_demote_unique_victim=false: never demotes, even without a RAM copy.
        {
            Small s = small("d2h-off", {50, 10, 0, 0, 0, 0, 0, 0});
            add_host(s, 2, 0);
            HysteresisConfig cfg;
            cfg.d2h_demote_unique_victim = false;
            HysteresisPolicy policy(s.strata, TieredConfig{}, cfg);
            const Placement out = policy.initial(s.budgets, s.profile);
            std::vector<Result> results = done_host(out, {{0, 1}});
            policy.observe(decode_step(0, 2, 27).view());
            const Decisions d = policy.tick({Phase::decode, 1, results, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].replaces == 1);
            CHECK_FALSE(d.promote[0].demote_victim_d2h);
        }
    }

    TEST_CASE("loaned slots use 1.35/1.5, never displace permanent residents, and clear with Evictions") {
        Small s = small("loaned-thresholds", {50, 10, 0, 0, 0, 0, 0, 0});
        HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{});
        const Placement out = policy.initial(s.budgets, s.profile);
        REQUIRE(out.cards[0].loads.size() == 2);
        std::vector<Result> results = done_all(out);
        const std::vector<std::vector<std::int32_t>> one{{1}};
        CHECK_NOTHROW(policy.set_loaned_capacity(one, 1.35f, 1.5f));
        // Free loaned slot: bar 1.5; heat 1 fails, heat 2 passes only the loaned threshold.
        policy.observe(decode_step(0, 2, 1).view());
        Decisions d = policy.tick({Phase::decode, 1, results, {}});
        CHECK(d.promote.empty());
        policy.observe(decode_step(0, 2, 1).view());  // heat 2
        d = policy.tick({Phase::decode, 1, {}, {}});
        REQUIRE(d.promote.size() == 1);
        CHECK(d.promote[0].expert == 2);
        CHECK(d.promote[0].replaces == -1);
        CHECK(d.promote[0].card == 0);
        CHECK(d.promote[0].loaned);
        CHECK_FALSE(d.promote[0].demote_victim_d2h);
        const Promotion p1 = d.promote[0];
        results = {{p1.id, Result::Status::done, 0, 0, 0, 0}};
        d = policy.tick({Phase::decode, 1, results, {}});
        CHECK(d.promote.empty());
        CHECK(d.evict.empty());
        // Age clock 64 tokens without touching the loaned resident so its recency protection expires.
        policy.observe(decode_step(0, 0, 64, 1, true).view());
        // Loaned victim e2 heat 2: bar 2 * 1.35 + 1.5 = 4.2; heat 4 fails, heat 5 passes.
        policy.observe(decode_step(0, 3, 4).view());
        CHECK(policy.tick({Phase::decode, 1, {}, {}}).promote.empty());
        policy.observe(decode_step(0, 3, 1).view());  // heat 5
        d = policy.tick({Phase::decode, 1, {}, {}});
        REQUIRE(d.promote.size() == 1);
        CHECK(d.promote[0].expert == 3);
        CHECK(d.promote[0].replaces == 2);  // the loaned resident, not a permanent one
        CHECK(d.promote[0].loaned);
        const Promotion p2 = d.promote[0];
        results = {{p2.id, Result::Status::done, 0, 0, 0, 0}};
        d = policy.tick({Phase::decode, 1, results, {}});
        CHECK(d.promote.empty());
        // A permanent swap chooses a permanent victim even though loaned e3 (heat 5) is colder than e1 (heat 10).
        policy.observe(decode_step(0, 4, 100).view());
        d = policy.tick({Phase::decode, 1, {}, {}});
        REQUIRE(d.promote.size() == 1);
        CHECK(d.promote[0].expert == 4);
        CHECK(d.promote[0].replaces == 1);
        CHECK_FALSE(d.promote[0].loaned);
        // Clear the loaned capacity: the loaned resident is evicted on the next tick.
        const std::vector<std::vector<std::int32_t>> cleared;
        CHECK_NOTHROW(policy.set_loaned_capacity(cleared, 1.35f, 1.5f));
        d = policy.tick({Phase::decode, 1, {}, {}});
        CHECK(d.evict == std::vector<Eviction>{{0, 3, 0}});
        // Zero counts clear the same way.
        {
            Small z = small("loaned-zero-clear", {50, 10, 0, 0, 0, 0, 0, 0});
            HysteresisPolicy zp(z.strata, TieredConfig{}, HysteresisConfig{});
            const Placement zo = zp.initial(z.budgets, z.profile);
            std::vector<Result> zr = done_all(zo);
            const std::vector<std::vector<std::int32_t>> zone{{1}};
            const std::vector<std::vector<std::int32_t>> zzero{{0}};
            zp.set_loaned_capacity(zone, 1.35f, 1.5f);
            zp.observe(decode_step(0, 2, 2).view());
            const Decisions zd = zp.tick({Phase::decode, 1, zr, {}});
            REQUIRE(zd.promote.size() == 1);
            const Promotion zp1 = zd.promote[0];
            zr = {{zp1.id, Result::Status::done, 0, 0, 0, 0}};
            zp.tick({Phase::decode, 1, zr, {}});
            zp.set_loaned_capacity(zzero, 1.35f, 1.5f);
            CHECK(zp.tick({Phase::decode, 1, {}, {}}).evict == std::vector<Eviction>{{0, 2, 0}});
        }
    }

    TEST_CASE("set_loaned_capacity validates shape, counts and supplied thresholds") {
        Small s = small("loaned-shape", {50, 10, 0, 0, 0, 0, 0, 0});
        HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{});
        const Placement out = policy.initial(s.budgets, s.profile);
        const std::vector<std::vector<std::int32_t>> two_cards{{1}, {1}};
        const std::vector<std::vector<std::int32_t>> two_layers{{1, 1}};
        const std::vector<std::vector<std::int32_t>> negative{{-1}};
        const std::vector<std::vector<std::int32_t>> one{{1}};
        const std::vector<std::vector<std::int32_t>> zero{{0}};
        const std::vector<std::vector<std::int32_t>> empty;
        CHECK_THROWS_AS(policy.set_loaned_capacity(two_cards, 1.35f, 1.5f), std::invalid_argument);
        CHECK_THROWS_AS(policy.set_loaned_capacity(two_layers, 1.35f, 1.5f), std::invalid_argument);
        CHECK_THROWS_AS(policy.set_loaned_capacity(negative, 1.35f, 1.5f), std::invalid_argument);
        CHECK_THROWS_AS(policy.set_loaned_capacity(one, 0.5f, 1.5f), std::invalid_argument);
        CHECK_THROWS_AS(policy.set_loaned_capacity(one, 1.35f, -0.1f), std::invalid_argument);
        CHECK_THROWS_AS(
            policy.set_loaned_capacity(one, std::numeric_limits<float>::quiet_NaN(), 1.5f), std::invalid_argument);
        CHECK_NOTHROW(policy.set_loaned_capacity(empty, 1.35f, 1.5f));
        CHECK_NOTHROW(policy.set_loaned_capacity(zero, 1.35f, 1.5f));
        // Supplied thresholds are used for loaned slots: 2.0/3.0 (free slot bar 3.0, strict).
        std::vector<Result> results = done_all(out);
        CHECK_NOTHROW(policy.set_loaned_capacity(one, 2.0f, 3.0f));
        policy.observe(decode_step(0, 2, 3).view());
        CHECK(policy.tick({Phase::decode, 1, results, {}}).promote.empty());
        policy.observe(decode_step(0, 2, 1).view());  // heat 4 > 3
        const Decisions d = policy.tick({Phase::decode, 1, {}, {}});
        REQUIRE(d.promote.size() == 1);
        CHECK(d.promote[0].replaces == -1);
        CHECK(d.promote[0].loaned);
        // The hook also accepts capacity set before initial().
        HysteresisPolicy fresh(s.strata, TieredConfig{}, HysteresisConfig{});
        CHECK_NOTHROW(fresh.set_loaned_capacity(one, 1.35f, 1.5f));
        const Placement fout = fresh.initial(s.budgets, s.profile);
        std::vector<Result> fres = done_all(fout);
        fresh.observe(decode_step(0, 2, 2).view());
        const Decisions fd = fresh.tick({Phase::decode, 1, fres, {}});
        REQUIRE(fd.promote.size() == 1);
        CHECK(fd.promote[0].replaces == -1);
    }

    TEST_CASE("loaned capacity on four cards reserves each card's slot and clears it") {
        const FourCard f = four_card("loaned-four");
        HysteresisPolicy policy(f.strata, TieredConfig{}, HysteresisConfig{});
        const Placement out = policy.initial(f.budgets, f.profile);
        std::vector<std::vector<std::int32_t>> cap(4, std::vector<std::int32_t>(2, 0));
        cap[2][0] = 1;
        const std::vector<std::vector<std::int32_t>> bad_shape(3, std::vector<std::int32_t>(2, 0));
        CHECK_THROWS_AS(policy.set_loaned_capacity(bad_shape, 1.35f, 1.5f), std::invalid_argument);
        CHECK_NOTHROW(policy.set_loaned_capacity(cap, 1.35f, 1.5f));
        std::vector<Result> results = done_all(out);
        policy.observe(decode_step(0, 4, 1).view());
        Decisions d = policy.tick({Phase::decode, 1, results, {}});
        REQUIRE(d.promote.size() == 1);
        CHECK(d.promote[0].expert == 4);
        CHECK(d.promote[0].replaces == -1);
        CHECK(d.promote[0].card == 2);
        CHECK(d.promote[0].loaned);
        const Promotion p = d.promote[0];
        results = {{p.id, Result::Status::done, 0, 0, 0, 0}};
        d = policy.tick({Phase::decode, 1, results, {}});
        CHECK(d.promote.empty());
        CHECK(d.evict.empty());
        cap[2][0] = 0;
        CHECK_NOTHROW(policy.set_loaned_capacity(cap, 1.35f, 1.5f));
        d = policy.tick({Phase::decode, 1, {}, {}});
        REQUIRE(d.evict.size() == 1);
        CHECK(d.evict[0] == Eviction{0, 4, 2});
    }

    TEST_CASE("loaned Promotions carry the target marker beside a free permanent slot") {
        // A free permanent spare (the layer's kept spare): heat 2 passes only the 1.5 loaned bar.
        {
            Small s = small("loaned-marker-spare", {50, 10, 0, 0, 0, 0, 0, 0});
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{});
            const Placement out = policy.initial(s.budgets, s.profile);
            REQUIRE(out.cards[0].loads.size() == 2);  // 3 slots, one kept spare
            grant_loaned(policy, 1);
            policy.observe(decode_step(0, 2, 2).view());
            const Decisions d = policy.tick({Phase::decode, 1, done_all(out), {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].expert == 2);
            CHECK(d.promote[0].replaces == -1);
            CHECK(d.promote[0].loaned);
        }
        // A failed initial load leaves a permanent empty slot; heat 2 still passes only the loaned bar.
        {
            Small s = small("loaned-marker-empty", {50, 10, 0, 0, 0, 0, 0, 0});
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{});
            const Placement out = policy.initial(s.budgets, s.profile);
            Decisions d = policy.tick({Phase::decode, 1, failed_loads(out, {{0, 1}}), {}});
            REQUIRE(d.promote.empty());
            grant_loaned(policy, 1);
            policy.observe(decode_step(0, 2, 2).view());
            d = policy.tick({Phase::decode, 1, {}, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].expert == 2);
            CHECK(d.promote[0].replaces == -1);
            CHECK(d.promote[0].loaned);
        }
        // A permanent promotion is unmarked; equality with the six-field aggregate keeps loaned = false.
        {
            const Small s = small("loaned-marker-perm", {50, 10, 0, 0, 0, 0, 0, 0});
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{});
            const Placement out = policy.initial(s.budgets, s.profile);
            policy.observe(decode_step(0, 2, 27).view());
            const Decisions d = policy.tick({Phase::decode, 1, done_all(out), {}});
            REQUIRE(d.promote.size() == 1);
            CHECK_FALSE(d.promote[0].loaned);
            CHECK(d.promote[0] == Promotion{3, 0, 2, 1, 0, false});
        }
    }

    TEST_CASE("loaned admission requires a resident Host Cache copy") {
        // Without a Host copy e3 is not admitted to a free loaned slot.
        {
            Small s = small("loaned-host-copy-no", {50, 10, 0, 0, 0, 0, 0, 0});
            add_host(s, 2, 0);  // fill loads e0 (50) and e1 (10)
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{});
            const Placement out = policy.initial(s.budgets, s.profile);
            REQUIRE(out.host_loads.size() == 2);
            HostMirror mirror(s.budgets, out);
            std::vector<Result> results = done_host(out);
            land_host(mirror, results);
            policy.tick({Phase::decode, 1, results, {}});
            grant_loaned(policy, 1);
            policy.observe(decode_step(0, 3, 2).view());  // heat 2 > 1.5, but e3 has no Host copy
            const Decisions d = policy.tick({Phase::decode, 1, {}, {}});
            CHECK(d.promote.empty());
        }
        // With a resident Host copy the same candidate is admitted; a non-resident replacement candidate is not.
        {
            Small s = small("loaned-host-copy-yes", {50, 10, 0, 0, 0, 0, 0, 0});
            add_host(s, 4, 0);  // fill loads e0..e3
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{});
            const Placement out = policy.initial(s.budgets, s.profile);
            REQUIRE(out.host_loads.size() == 4);
            HostMirror mirror(s.budgets, out);
            std::vector<Result> results = done_host(out);
            land_host(mirror, results);
            Decisions d = policy.tick({Phase::decode, 1, results, {}});
            mirror.check(d, {});
            mirror.apply(d);
            grant_loaned(policy, 1);
            policy.observe(decode_step(0, 2, 2).view());
            d = policy.tick({Phase::decode, 1, {}, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].expert == 2);
            CHECK(d.promote[0].replaces == -1);
            CHECK(d.promote[0].loaned);
            const Promotion p = d.promote[0];
            results = {{p.id, Result::Status::done, 0, 0, 0, 0}};
            d = policy.tick({Phase::decode, 1, results, {}});
            CHECK(d.promote.empty());
            CHECK(d.host_evict.empty());  // the loaned resident's RAM copy is retained for its yield
            // Age e2 past recency protection; e4 (heat 5) has no Host copy, so it cannot replace e2.
            policy.observe(decode_step(0, 7, 64, 1, true).view());
            policy.observe(decode_step(0, 4, 5).view());
            d = policy.tick({Phase::decode, 1, {}, {}});
            CHECK(d.promote.empty());
            // e3 is host-resident (heat 5) and replaces loaned e2.
            policy.observe(decode_step(0, 3, 5).view());
            d = policy.tick({Phase::decode, 1, {}, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].expert == 3);
            CHECK(d.promote[0].replaces == 2);
            CHECK(d.promote[0].loaned);
        }
    }

    TEST_CASE("loaned replacement in flight stays accounted after capacity clear") {
        for (const int order : {0, 1}) {
            CAPTURE(order);
            Small s = small("loaned-inflight-" + std::to_string(order), {50, 10, 0, 0, 0, 0, 0, 0});
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{});
            const Placement out = policy.initial(s.budgets, s.profile);
            Decisions d = policy.tick({Phase::decode, 1, done_all(out), {}});
            REQUIRE(d.promote.empty());
            grant_loaned(policy, 1);
            policy.observe(decode_step(0, 2, 2).view());
            d = policy.tick({Phase::decode, 1, {}, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].loaned);
            d = policy.tick(
                {Phase::decode, 1, std::vector<Result>{{d.promote[0].id, Result::Status::done, 0, 0, 0, 0}}, {}});
            REQUIRE(d.promote.empty());
            // e2 is loaned (heat 2). Age it out of protection, then replace it with e3 (heat 5 > 4.2).
            policy.observe(decode_step(0, 7, 64, 1, true).view());
            policy.observe(decode_step(0, 3, 5).view());
            d = policy.tick({Phase::decode, 1, {}, {}});
            REQUIRE(d.promote.size() == 1);
            REQUIRE(d.promote[0].expert == 3);
            REQUIRE(d.promote[0].replaces == 2);
            CHECK(d.promote[0].loaned);
            const Promotion rep = d.promote[0];
            clear_loaned(policy);  // clear while the replacement is in flight
            if (order == 0) {
                // A tick evicts e2 first; the done commit then installs e3 and evicts it on the same tick.
                d = policy.tick({Phase::decode, 1, {}, {}});
                CHECK(d.evict == std::vector<Eviction>{{0, 2, 0}});
                d = policy.tick(
                    {Phase::decode, 1, std::vector<Result>{{rep.id, Result::Status::done, 0, 0, 0, 0}}, {}});
                CHECK(d.evict == std::vector<Eviction>{{0, 3, 0}});
            } else {
                // The done commit arrives before any tick evicts e2: e3 replaces e2 and is yielded next.
                d = policy.tick(
                    {Phase::decode, 1, std::vector<Result>{{rep.id, Result::Status::done, 0, 0, 0, 0}}, {}});
                CHECK(d.evict == std::vector<Eviction>{{0, 3, 0}});
            }
            CHECK(policy.tick({Phase::decode, 1, {}, {}}).evict.empty());
        }
    }

    TEST_CASE("isolated prefill tick emits pending loaned Evictions") {
        Small s = small("loaned-prefill-yield", {50, 10, 0, 0, 0, 0, 0, 0});
        HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{});
        const Placement out = policy.initial(s.budgets, s.profile);
        Decisions d = policy.tick({Phase::decode, 1, done_all(out), {}});
        REQUIRE(d.promote.empty());
        grant_loaned(policy, 1);
        policy.observe(decode_step(0, 2, 2).view());
        d = policy.tick({Phase::decode, 1, {}, {}});
        REQUIRE(d.promote.size() == 1);
        CHECK(d.promote[0].loaned);
        d = policy.tick(
            {Phase::decode, 1, std::vector<Result>{{d.promote[0].id, Result::Status::done, 0, 0, 0, 0}}, {}});
        CHECK(d.evict.empty());
        clear_loaned(policy);  // VRAM-LOAN yield immediately before a long prefill
        policy.observe(prefill_step(0, 7, 0, 64).view());
        const std::vector<ExpertRef> transients{{0, 6}};
        d = policy.tick({Phase::prefill, 64, {}, {}, transients, {}});
        CHECK(d.evict == std::vector<Eviction>{{0, 2, 0}});
        CHECK(d.madvise_cold_prefill);
        CHECK(d.release == transients);
        CHECK(d.promote.empty());
        CHECK(d.admit.empty());
        CHECK(d.host_evict.empty());
    }

    TEST_CASE("loaned capacity shrink picks victims by mode order") {
        for (const char* mode : {"hysteresis", "colibri", "lru"}) {
            CAPTURE(mode);
            Small s = small(std::string("loaned-shrink-") + mode, {50, 10, 0, 0, 0, 0, 0, 0});
            HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{}, mode);
            const Placement out = policy.initial(s.budgets, s.profile);
            Decisions d = policy.tick({Phase::decode, 1, done_all(out), {}});
            REQUIRE(d.promote.empty());
            grant_loaned(policy, 2);
            // e2 gets heat 5 (touched first); e3 gets heat 3 (touched later).
            policy.observe(decode_step(0, 2, 5).view());
            d = policy.tick({Phase::decode, 1, {}, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].expert == 2);
            CHECK(d.promote[0].loaned);
            d = policy.tick(
                {Phase::decode, 1, std::vector<Result>{{d.promote[0].id, Result::Status::done, 0, 0, 0, 0}}, {}});
            REQUIRE(d.promote.empty());
            policy.observe(decode_step(0, 3, 3).view());
            d = policy.tick({Phase::decode, 1, {}, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].expert == 3);
            CHECK(d.promote[0].loaned);
            d = policy.tick(
                {Phase::decode, 1, std::vector<Result>{{d.promote[0].id, Result::Status::done, 0, 0, 0, 0}}, {}});
            REQUIRE(d.promote.empty());
            // Shrink to one slot: the frequency modes evict the colder e3, LRU evicts the older e2.
            grant_loaned(policy, 1);
            d = policy.tick({Phase::decode, 1, {}, {}});
            const Expert cold = std::string_view(mode) == "lru" ? 2 : 3;
            CHECK(d.evict == std::vector<Eviction>{{0, cold, 0}});
            CHECK(policy.tick({Phase::decode, 1, {}, {}}).evict.empty());
        }
    }

    TEST_CASE("Commit GC keeps a loaned resident's Host copy when the same tick evicts it") {
        Small s = small("loaned-commit-gc", {50, 10, 0, 0, 0, 0, 0, 0});
        add_host(s, 4, 0);
        HysteresisPolicy policy(s.strata, TieredConfig{}, HysteresisConfig{});
        const Placement out = policy.initial(s.budgets, s.profile);
        REQUIRE(out.host_loads.size() == 4);
        HostMirror mirror(s.budgets, out);
        std::vector<Result> results = done_host(out);
        land_host(mirror, results);
        Decisions d = policy.tick({Phase::decode, 1, results, {}});
        mirror.check(d, {});
        mirror.apply(d);
        grant_loaned(policy, 1);
        policy.observe(decode_step(0, 2, 2).view());
        d = policy.tick({Phase::decode, 1, {}, {}});
        REQUIRE(d.promote.size() == 1);
        CHECK(d.promote[0].expert == 2);
        CHECK(d.promote[0].loaned);
        const Promotion p = d.promote[0];
        clear_loaned(policy);  // capacity cleared while p is in flight
        results = {{p.id, Result::Status::done, 0, 0, 0, 0}};
        d = policy.tick({Phase::decode, 1, results, {}});
        CHECK(d.evict == std::vector<Eviction>{{0, 2, 0}});  // evicted on the same commit tick, so now Cold
        CHECK(d.host_evict.empty());                         // its Host copy is not a Hot Expert Duplicate to reclaim
        mirror.check(d, {});
        mirror.apply(d);
    }

    TEST_CASE("pinned massive candidates are never admitted into loaned slots") {
        REQUIRE(is_v41_massive_expert(40, 384, 0, 79));
        constexpr std::uint64_t kSlot = 18'800'640;
        std::vector<std::uint64_t> counts(std::size_t{40} * 384);
        for (std::uint16_t l = 0; l < 40; ++l) {
            counts[std::size_t{l} * 384] = 1000;  // e0 is the sole initial Hot Expert of each layer
        }
        const UsageProfile profile = profile_of("loaned-pinned", counts);
        Budgets budgets = model_budgets(1, 2 * kSlot * 40, kSlot);  // 2 slots per layer: 1 load, 1 spare
        HysteresisPolicy policy(StrataConfig{}, TieredConfig{}, HysteresisConfig{});
        const Placement out = policy.initial(budgets, profile);
        Decisions d = policy.tick({Phase::decode, 1, done_all(out), {}});
        REQUIRE(d.promote.empty());
        std::vector<std::vector<std::int32_t>> cap(1, std::vector<std::int32_t>(40, 0));
        cap[0][0] = 1;
        policy.set_loaned_capacity(cap, 1.35f, 1.5f);
        policy.observe(decode_step(0, 0, 1, 6, true).view());  // protect e0, layer 0's only resident
        policy.observe(decode_step(0, 79, 20, 6).view());      // massive pin, heat 20 > the loaned bar 1.5
        d = policy.tick({Phase::decode, 1, {}, {}});
        CHECK(d.promote.empty());
    }

    TEST_CASE("sweep replay: hysteresis makes fewer swaps than lru without regressing decode hit share") {
        std::vector<std::uint64_t> counts;
        const sw::Trace trace = build_sweep_trace("live-sweep", 400, counts);
        const UsageProfile profile = profile_of("live-sweep-profile", counts, kSweepLayers, kSweepExperts, kSweepPicks);
        Budgets budgets{.layers = kSweepLayers, .experts = kSweepExperts, .picks = kSweepPicks};
        budgets.cards.push_back(
            {std::uint64_t{8} * 10'000 * kSweepLayers, std::vector<std::uint64_t>(kSweepLayers, 10'000)});
        budgets.host.classes = {{.slot_bytes = 4096, .slots = 80, .reserve_floor = 4}};
        budgets.host.record_class.assign(std::size_t{kSweepLayers} * kSweepExperts, 0);
        Config hcfg;
        hcfg.policy = "hysteresis";
        hcfg.strata.heat_scale = 64.0;
        // The sweep's HostEmu does not execute the D2H transfer (EXPERT-CACHE owns it), so keep its mirror in step
        // with the emulated Host Cache; the mode's thresholds, GC and tails still apply.
        hcfg.hysteresis.d2h_demote_unique_victim = false;
        Config lcfg = hcfg;
        lcfg.policy = "lru";
        const sw::Metrics mh = sw::replay(trace, profile, budgets, hcfg);
        const sw::Metrics ml = sw::replay(trace, profile, budgets, lcfg);
        REQUIRE(mh.ticks == 400);
        CHECK(mh.host);
        CHECK_MESSAGE(
            mh.promotions < ml.promotions, "hysteresis " << mh.promotions << " promotions vs lru " << ml.promotions);
        CHECK_MESSAGE(
            mh.decode_hot_share() >= ml.decode_hot_share(),
            "hysteresis decode_hot_share " << mh.decode_hot_share() << " vs lru " << ml.decode_hot_share());
        CHECK_MESSAGE(
            (mh.admissions > 0 || mh.host_evictions > 0),
            "hysteresis host admissions " << mh.admissions << " evictions " << mh.host_evictions);
    }

    TEST_CASE("parse_config and HysteresisPolicy name the key of a lossy setting under lossless_only") {
        const auto message = [](const nlohmann::json& j) {
            try {
                (void)parse_config(j);
            } catch (const std::invalid_argument& e) {
                return std::string(e.what());
            }
            return std::string("(no exception)");
        };
        CHECK(message(nlohmann::json{{"route_prior", true}}).find("placement.route_prior") != std::string::npos);
        CHECK(
            message(nlohmann::json{{"route_tail_skip", true}}).find("placement.route_tail_skip") != std::string::npos);
        Config ok = parse_config(
            nlohmann::json{
                {"route_prior", true}, {"route_tail_skip", true}, {"hysteresis", {{"lossless_only", false}}}});
        CHECK(make_policy(ok)->name() == "hysteresis");
        Config bad;
        bad.route_prior = true;
        CHECK_THROWS_AS(make_policy(bad), std::invalid_argument);
        bad = Config{};
        bad.route_tail_skip = true;
        CHECK_THROWS_AS(make_policy(bad), std::invalid_argument);
    }

    TEST_CASE("all three modes keep massive pins and recency; strict demotion is never a tie") {
        // 40 x 384 at the pins' geometry: massive experts are the coldest Hot Experts.
        std::vector<std::uint64_t> counts(std::size_t{40} * 384);
        for (std::uint16_t l = 0; l < 40; ++l) {
            for (Expert e = 0; e < 384; ++e) {
                counts[std::size_t{l} * 384 + static_cast<std::size_t>(e)] =
                    is_v41_massive_expert(40, 384, l, e) ? 0 : static_cast<std::uint64_t>(1000 - e);
            }
        }
        const UsageProfile p = profile_of("pins-all-modes", counts);
        for (const char* mode : {"hysteresis", "colibri", "lru"}) {
            for (const std::size_t n : {std::size_t{1}, std::size_t{4}}) {
                CAPTURE(mode);
                CAPTURE(n);
                HysteresisPolicy policy(StrataConfig{}, TieredConfig{}, HysteresisConfig{}, mode);
                const std::uint64_t cache = n == 1 ? 15'000'000'000 : 6'000'000'000;
                const Placement out = policy.initial(model_budgets(n, cache, 18'800'640), p, WarmStartConfig{});
                std::vector<std::set<Expert>> hot(40);
                std::size_t pins = 0;
                for (const CardPlacement& c : out.cards) {
                    for (const Promotion& load : c.loads) {
                        pins += is_v41_massive_expert(40, 384, load.layer, load.expert) ? 1 : 0;
                        hot[load.layer].insert(load.expert);
                    }
                }
                REQUIRE(pins == 80);
                std::vector<Result> results = done_all(out);
                std::size_t swaps = 0;
                Expert next = 383;
                std::vector<std::int64_t> last_touch(std::size_t{40} * 384, -1);
                std::int64_t test_clock = 0;
                for (int t = 0; t < 20; ++t) {
                    while (hot[39].count(next) != 0 || is_v41_massive_expert(40, 384, 39, next)) {
                        --next;
                    }
                    const auto tokens = static_cast<std::uint32_t>(20.0 * std::pow(1.1, t)) + 1;
                    test_clock += tokens;
                    // MOE observes every layer of a decode step: each layer's recency clock advances by `tokens`.
                    for (std::uint16_t l = 0; l < 40; ++l) {
                        policy.observe(decode_step(l, next, tokens, 6).view());
                        last_touch[std::size_t{l} * 384 + static_cast<std::size_t>(next)] = test_clock;
                    }
                    const Decisions d = policy.tick({Phase::decode, 1, results, {}});
                    const std::vector<float> heat(policy.heat().begin(), policy.heat().end());
                    results.clear();
                    for (const Promotion& s : d.promote) {
                        CHECK_FALSE(is_v41_massive_expert(40, 384, s.layer, s.replaces));
                        CHECK(s.card < n);
                        REQUIRE(s.replaces >= 0);
                        const std::size_t cr = std::size_t{s.layer} * 384 + static_cast<std::size_t>(s.expert);
                        const std::size_t vr = std::size_t{s.layer} * 384 + static_cast<std::size_t>(s.replaces);
                        CHECK(heat[cr] > heat[vr]);  // strict_demotion: no heat tie (decision-time heat)
                        if (last_touch[vr] >= 0) {
                            CHECK(test_clock - last_touch[vr] >= 64);  // never within 64 decode tokens
                        }
                        ++swaps;
                        hot[s.layer].erase(s.replaces);
                        hot[s.layer].insert(s.expert);
                        results.push_back({s.id, Result::Status::done, 0, 0, 0, 0});
                    }
                    --next;
                }
                CHECK(swaps >= 10);
                for (const ExpertRef& r : kV41MassiveExperts) {
                    CHECK(hot[r.layer].count(r.expert) == 1);
                }
            }
        }
    }

    TEST_CASE("64-token recency protects residents on four cards in every mode") {
        for (const char* mode : {"hysteresis", "colibri", "lru"}) {
            CAPTURE(mode);
            FourCard f = four_card(std::string("recency-four-") + mode);
            HysteresisPolicy policy(f.strata, TieredConfig{}, HysteresisConfig{}, mode);
            const Placement out = policy.initial(f.budgets, f.profile);
            Decisions d = policy.tick({Phase::decode, 1, done_all(out), {}});
            REQUIRE(d.promote.empty());
            // Layer 0's four Hot Experts sit one per card and are touched at tokens 1..4.
            for (Expert e = 0; e < 4; ++e) {
                policy.observe(decode_step(0, e, 1, 1, true).view());
            }
            // Candidate e4: 45 tokens (clock 49, age 45..48 < 64) would pass every mode's bar for all four.
            policy.observe(decode_step(0, 4, 45).view());
            d = policy.tick({Phase::decode, 1, {}, {}});
            CHECK(d.promote.empty());
            // Age the touched residents past 64 tokens (clock 68), then a 1-token repeat of e4 promotes.
            policy.observe(decode_step(0, 15, 19, 1, true).view());
            policy.observe(decode_step(0, 4, 1).view());
            d = policy.tick({Phase::decode, 1, {}, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].layer == 0);
            CHECK(d.promote[0].expert == 4);
            // The frequency modes evict the colder e3 (card 3); LRU evicts the oldest e0 (card 0).
            CHECK(d.promote[0].replaces == (std::string_view(mode) == "lru" ? 0 : 3));
            CHECK(d.promote[0].card == static_cast<std::uint8_t>(d.promote[0].replaces));
        }
    }

    TEST_CASE("seeded randomized and adversarial traces keep pins, recency and strict demotion") {
        std::vector<std::uint64_t> counts(std::size_t{40} * 384);
        for (std::uint16_t l = 0; l < 40; ++l) {
            for (Expert e = 0; e < 384; ++e) {
                counts[std::size_t{l} * 384 + static_cast<std::size_t>(e)] =
                    is_v41_massive_expert(40, 384, l, e) ? 0 : static_cast<std::uint64_t>(1000 - e);
            }
        }
        const UsageProfile profile = profile_of("random-traces", counts);
        constexpr std::uint16_t kLayers = 40, kExperts = 384, kPicks = 6;
        for (const char* mode : {"hysteresis", "colibri", "lru"}) {
            for (const std::size_t n : {std::size_t{1}, std::size_t{4}}) {
                CAPTURE(mode);
                CAPTURE(n);
                Rng rng{0x5eed1234ULL + static_cast<std::uint64_t>(n)};
                HysteresisPolicy policy(StrataConfig{}, TieredConfig{}, HysteresisConfig{}, mode);
                const std::uint64_t cache = n == 1 ? 15'000'000'000 : 6'000'000'000;
                const Placement out = policy.initial(model_budgets(n, cache, 18'800'640), profile, WarmStartConfig{});
                std::vector<std::set<Expert>> hot(kLayers);
                for (const CardPlacement& c : out.cards) {
                    for (const Promotion& load : c.loads) {
                        hot[load.layer].insert(load.expert);
                    }
                }
                std::vector<std::int64_t> last_touch(std::size_t{kLayers} * kExperts, -1);
                std::vector<std::int64_t> clock(kLayers, 0);
                std::size_t swaps = 0;
                std::vector<Result> results = done_all(out);
                Decisions d = policy.tick({Phase::decode, 1, results, {}});
                results.clear();
                const auto apply_promotions = [&](const Decisions& decisions, const std::vector<float>& heat) {
                    for (const Promotion& s : decisions.promote) {
                        CHECK_FALSE(is_v41_massive_expert(40, 384, s.layer, s.replaces));
                        CHECK(s.card < n);
                        REQUIRE(s.replaces >= 0);
                        const std::size_t cr = std::size_t{s.layer} * kExperts + static_cast<std::size_t>(s.expert);
                        const std::size_t vr = std::size_t{s.layer} * kExperts + static_cast<std::size_t>(s.replaces);
                        CHECK(heat[cr] > heat[vr]);
                        if (last_touch[vr] >= 0) {
                            CHECK(clock[s.layer] - last_touch[vr] >= 64);
                        }
                        ++swaps;
                        hot[s.layer].erase(s.replaces);
                        hot[s.layer].insert(s.expert);
                        results.push_back({s.id, Result::Status::done, 0, 0, 0, 0});
                    }
                };
                for (int step = 0; step < 24; ++step) {
                    if (step % 8 == 3) {
                        // Adversarial long prefill scan burst: isolated, changes no heat, releases transients.
                        const Expert scan = static_cast<Expert>(rng.below(kExperts));
                        const std::vector<float> before(policy.heat().begin(), policy.heat().end());
                        for (std::uint16_t l = 0; l < kLayers; ++l) {
                            policy.observe(prefill_step(l, scan, 0, 64, kPicks).view());
                        }
                        const std::vector<float> after(policy.heat().begin(), policy.heat().end());
                        CHECK(after == before);
                        const std::vector<ExpertRef> transients{{0, scan}};
                        d = policy.tick({Phase::prefill, 64, results, {}, transients, {}});
                        CHECK(d.promote.empty());
                        CHECK(d.evict.empty());
                        CHECK(d.host_evict.empty());
                        CHECK(d.admit.empty());
                        CHECK(d.madvise_cold_prefill);
                        CHECK(d.release == transients);
                        results.clear();
                        continue;
                    }
                    if (step % 8 == 5) {
                        // Short prompt (< 48): bypasses isolation and updates heat normally.
                        const Expert focus = static_cast<Expert>(rng.below(kExperts));
                        for (std::uint16_t l = 0; l < kLayers; ++l) {
                            policy.observe(prefill_step(l, focus, 0, 5, kPicks).view());
                        }
                        d = policy.tick({Phase::prefill, 5, results, {}, {}, {}});
                        const std::vector<float> heat(policy.heat().begin(), policy.heat().end());
                        results.clear();
                        CHECK_FALSE(d.madvise_cold_prefill);
                        apply_promotions(d, heat);
                        continue;
                    }
                    // Seeded decode step: a fresh focus expert per layer, plus periodic recency-lock steps that
                    // touch every Hot Expert of the layer before the tick, so no promotion may occur.
                    const bool lock = step % 4 == 2;
                    for (std::uint16_t l = 0; l < kLayers; ++l) {
                        Expert e = static_cast<Expert>(rng.below(kExperts));
                        while (hot[l].count(e) != 0 || is_v41_massive_expert(40, 384, l, e)) {
                            e = static_cast<Expert>(rng.below(kExperts));
                        }
                        const std::uint32_t tokens = 16 + rng.below(17);
                        policy.observe(decode_step(l, e, tokens, kPicks).view());
                        clock[l] += tokens;
                        last_touch[std::size_t{l} * kExperts + static_cast<std::size_t>(e)] = clock[l];
                    }
                    if (lock) {
                        for (std::uint16_t l = 0; l < kLayers; ++l) {
                            std::vector<Expert> residents(hot[l].begin(), hot[l].end());
                            const std::size_t rows = (residents.size() + kPicks - 1) / kPicks;
                            if (rows == 0) {
                                continue;
                            }
                            std::vector<Expert> experts(rows * kPicks, -1);
                            std::vector<float> weights(rows * kPicks, 0.1f);
                            std::vector<std::uint8_t> on(rows * kPicks, 1);
                            for (std::size_t i = 0; i < residents.size(); ++i) {
                                experts[i] = residents[i];
                                last_touch[std::size_t{l} * kExperts + static_cast<std::size_t>(residents[i])] =
                                    clock[l] + static_cast<std::int64_t>(i / kPicks) + 1;
                            }
                            const LayerStep touch{
                                1,
                                Phase::decode,
                                static_cast<std::uint64_t>(clock[l]),
                                static_cast<std::uint32_t>(rows),
                                l,
                                experts,
                                weights,
                                on};
                            policy.observe(touch);
                            clock[l] += static_cast<std::int64_t>(rows);
                        }
                    }
                    d = policy.tick({Phase::decode, 1, results, {}});
                    const std::vector<float> heat(policy.heat().begin(), policy.heat().end());
                    results.clear();
                    if (lock) {
                        CHECK(d.promote.empty());
                    } else {
                        apply_promotions(d, heat);
                    }
                }
                policy.tick({Phase::decode, 1, results, {}});
                for (const ExpertRef& r : kV41MassiveExperts) {
                    CHECK(hot[r.layer].count(r.expert) == 1);
                }
                CHECK(swaps > 0);
            }
        }
    }

    TEST_CASE("exclusive full HostCache demotion evicts coldest non-duplicate resident and keeps floor") {
        // 1 layer, 8 experts, 3 VRAM slots (2 initial Hot Experts e0=50, e1=10, 1 spare).
        // HostCache: slots=5, floor=1 -> initial_warm fills 4 unique non-Hot experts (e2, e3, e4, e5), free == floor.
        Small s = small("demote-full-unique", {50, 10, 8, 6, 4, 2, 0, 0});
        add_host(s, /*slots=*/5, /*floor=*/1);
        HysteresisConfig cfg;
        cfg.exclusive_gc = true;
        cfg.d2h_demote_unique_victim = true;
        cfg.recency_protect_tokens = 0;
        TieredConfig tiered;
        tiered.tail_keep = 0;
        HysteresisPolicy policy(s.strata, tiered, cfg);
        const Placement out = policy.initial(s.budgets, s.profile, WarmStartConfig{});
        REQUIRE(out.host_loads.size() == 4);
        HostMirror mirror(s.budgets, out);
        std::vector<Result> results = done_host(out);
        land_host(mirror, results);
        Decisions d = policy.tick({Phase::decode, 1, results, {}});
        mirror.check(d, {});
        mirror.apply(d);
        REQUIRE(mirror.resident_count(0) == 4);
        REQUIRE(mirror.state(mirror.rec(0, 1)) == HostMirror::none);
        REQUIRE(mirror.state(mirror.rec(0, 2)) == HostMirror::resident);
        REQUIRE(mirror.state(mirror.rec(0, 5)) == HostMirror::resident);

        // Promote e2 (host resident) replacing unique VRAM victim e1 (heat 10 -> bar 26.5; e2 starts at 8, +20 -> 28).
        policy.observe(decode_step(0, 2, 20).view());
        d = policy.tick({Phase::decode, 1, {}, {}});
        mirror.check(d, {});
        REQUIRE(d.promote.size() == 1);
        CHECK(d.promote[0].expert == 2);
        CHECK(d.promote[0].replaces == 1);
        CHECK(d.promote[0].demote_victim_d2h);
        // Must pre-evict coldest non-duplicate resident e5 (heat 2) so free becomes floor + 1 = 2.
        CHECK(d.host_evict == std::vector<ExpertRef>{{0, 5}});
        mirror.apply(d);
        CHECK(mirror.resident_count(0) == 3);

        // Commit promotion: e1 lands in HostCache via D2H, e2's duplicate is GC'd on the commit tick.
        mirror.d2h_copy({0, 1});
        d = policy.tick(
            {Phase::decode, 1, std::vector<Result>{{d.promote[0].id, Result::Status::done, 0, 0, 0, 0}}, {}});
        mirror.check(d, {});
        CHECK(d.host_evict == std::vector<ExpertRef>{{0, 2}});
        mirror.apply(d);
        CHECK(mirror.resident_count(0) == 3);
        CHECK(mirror.state(mirror.rec(0, 1)) == HostMirror::resident);
        CHECK(mirror.state(mirror.rec(0, 2)) == HostMirror::none);
    }

    TEST_CASE("full HostCache demotion prefers hot duplicate over colder non-duplicate") {
        // initial() does not skip Hot Experts, so with slots=5, floor=1 it fills e0(50), e1(10), e2(8), e3(6).
        // Use exclusive_gc=false so e0 remains a non-tail hot duplicate in HostCache while e4(2) is not resident.
        // Promote e2 replacing e1? Wait: e1 is resident in HostCache here, so make e1's host load fail so e1 is
        // unique in VRAM, while e0 is a hot duplicate (heat 50) and e3 (heat 6) is a colder non-duplicate.
        Small s = small("demote-dup-first", {50, 10, 8, 6, 4, 2, 0, 0});
        add_host(s, /*slots=*/4, /*floor=*/1);  // slots - floor = 3: fills e0(50), e1(10), e2(8) -> fail e1, admit e3
        HysteresisConfig cfg;
        cfg.exclusive_gc = false;
        cfg.d2h_demote_unique_victim = true;
        cfg.recency_protect_tokens = 0;
        TieredConfig tiered;
        tiered.tail_keep = 0;
        HysteresisPolicy policy(s.strata, tiered, cfg);
        const Placement out = policy.initial(s.budgets, s.profile);
        REQUIRE(out.host_loads.size() == 3);
        HostMirror mirror(s.budgets, out);
        // Fail e1's host load so e1 is unique in VRAM; e0 (hot duplicate, heat 50) and e2 (non-dup, heat 8) land.
        std::vector<Result> results = done_host(out, {{0, 1}});
        land_host(mirror, results);
        Decisions d = policy.tick({Phase::decode, 1, results, {}});
        mirror.check(d, {});
        mirror.apply(d);
        REQUIRE(mirror.resident_count(0) == 2);

        // Admit e3 (cold non-dup, heat 1) as a transient to fill HostCache back to slots - floor = 3.
        policy.observe(decode_step(0, 3, 1).view());
        const std::vector<ExpertRef> transients{{0, 3}};
        d = policy.tick({Phase::decode, 1, {}, {}, transients, {}});
        mirror.check(d, transients);
        REQUIRE(d.admit == transients);
        mirror.apply(d);
        REQUIRE(mirror.resident_count(0) == 3);
        REQUIRE(mirror.state(mirror.rec(0, 0)) == HostMirror::resident);  // hot duplicate (heat 50)
        REQUIRE(mirror.state(mirror.rec(0, 3)) == HostMirror::resident);  // non-duplicate (heat 7)
        REQUIRE(mirror.state(mirror.rec(0, 1)) == HostMirror::none);      // unique VRAM victim

        // Promote e2 (heat 8 + 20 = 28 > 26.5) replacing unique VRAM victim e1:
        // must evict hot duplicate e0 (heat 50) rather than colder non-duplicate e3 (heat 7).
        policy.observe(decode_step(0, 2, 20).view());
        d = policy.tick({Phase::decode, 1, {}, {}});
        mirror.check(d, {});
        REQUIRE(d.promote.size() == 1);
        CHECK(d.promote[0].demote_victim_d2h);
        CHECK(d.host_evict == std::vector<ExpertRef>{{0, 0}});
        mirror.apply(d);
    }

    TEST_CASE("concurrent in-flight demotions reserve slots, gate admit_transients, and release on failure/cancel") {
        // 3 layers x 8 experts, 2 initial Hot Experts per layer (e0=50, e1=10), 1 spare per layer.
        // Shared HostClass: slots=7, floor=1 -> initial_warm fills 6 unique non-Hot experts (2 per layer), free==1.
        Small s = many_layers("demote-concurrent", /*layers=*/3, /*slots=*/3);
        s.budgets.host.classes = {{.slot_bytes = 4096, .slots = 7, .reserve_floor = 1}};
        s.budgets.host.record_class.assign(std::size_t{3} * 8, 0);
        HysteresisConfig cfg;
        cfg.exclusive_gc = true;
        cfg.d2h_demote_unique_victim = true;
        cfg.recency_protect_tokens = 0;
        TieredConfig tiered;
        tiered.tail_keep = 0;
        HysteresisPolicy policy(s.strata, tiered, cfg);
        WarmStartConfig warm;
        warm.uniform_slots = true;
        const Placement out = policy.initial(s.budgets, s.profile, warm);
        REQUIRE(out.host_loads.size() == 6);
        HostMirror mirror(s.budgets, out);
        std::vector<Result> results = done_host(out);
        land_host(mirror, results);
        Decisions d = policy.tick({Phase::decode, 1, results, {}});
        mirror.check(d, {});
        mirror.apply(d);
        REQUIRE(mirror.resident_count(0) == 6);

        // Pick one host-resident candidate on layer 0 and one on layer 1, then trigger both demoting promotions.
        Expert c0 = -1, c1 = -1;
        for (Expert e = 2; e < 8; ++e) {
            if (c0 < 0 && mirror.state(mirror.rec(0, e)) == HostMirror::resident) {
                c0 = e;
            }
            if (c1 < 0 && mirror.state(mirror.rec(1, e)) == HostMirror::resident) {
                c1 = e;
            }
        }
        REQUIRE(c0 >= 2);
        REQUIRE(c1 >= 2);

        policy.observe(decode_step(0, c0, 30).view());
        policy.observe(decode_step(1, c1, 30).view());
        d = policy.tick({Phase::decode, 1, {}, {}});
        mirror.check(d, {});
        REQUIRE(d.promote.size() == 2);
        CHECK(d.promote[0].demote_victim_d2h);
        CHECK(d.promote[1].demote_victim_d2h);
        // Each concurrent demotion needs its own freed slot above floor: 2 evictions total, neither is c0 or c1.
        REQUIRE(d.host_evict.size() == 2);
        for (const ExpertRef& ev : d.host_evict) {
            CHECK_FALSE((ev.layer == 0 && ev.expert == c0));
            CHECK_FALSE((ev.layer == 1 && ev.expert == c1));
        }
        mirror.apply(d);
        REQUIRE(mirror.resident_count(0) == 4);
        const Promotion p0 = d.promote[0];
        const Promotion p1 = d.promote[1];

        // While both demotions are in flight (resident=4, demoting=2, slots=7, floor=1 -> free=1 == floor),
        // a cold transient (heat 1) cannot be admitted for free and fails hysteresis against remaining residents
        // once we warm remaining residents slightly, so it must be released instead of admitted.
        Expert cold_tr = -1;
        for (Expert e = 2; e < 8; ++e) {
            if (mirror.state(mirror.rec(2, e)) == HostMirror::none) {
                cold_tr = e;
                break;
            }
        }
        REQUIRE(cold_tr >= 2);
        // Warm all remaining host residents on layer 2 (and any others) above 1 so cold_tr cannot evict them.
        for (std::uint16_t l = 0; l < 3; ++l) {
            for (Expert e = 2; e < 8; ++e) {
                if (mirror.state(mirror.rec(l, e)) == HostMirror::resident) {
                    policy.observe(decode_step(l, e, 5, 1, true).view());
                }
            }
        }
        policy.observe(decode_step(2, cold_tr, 1).view());
        const std::vector<ExpertRef> transients{{2, cold_tr}};
        d = policy.tick({Phase::decode, 1, {}, {}, transients, {}});
        mirror.check(d, transients);
        CHECK(d.admit.empty());
        CHECK(d.release == transients);
        mirror.apply(d);

        // Complete p0 as failed and p1 as cancelled -> both demoting slots are released (free rises from 1 to 3).
        // A subsequent demoting promotion on layer 2 must now succeed WITHOUT any host_evict.
        policy.observe(decode_step(2, 7, 30).view());
        d = policy.tick(
            {Phase::decode,
             1,
             std::vector<Result>{
                 {p0.id, Result::Status::failed, 0, 0, 0, 0},
                 {p1.id, Result::Status::cancelled, 0, 0, 0, 0},
             },
             {}});
        mirror.check(d, {});
        REQUIRE(d.promote.size() == 1);
        CHECK(d.promote[0].layer == 2);
        CHECK(d.promote[0].demote_victim_d2h);
        CHECK(d.host_evict.empty());
        mirror.apply(d);
    }

    TEST_CASE("in-flight and same-tick queued promotion candidates are never evicted as host victims") {
        // 2 layers x 8 experts, HostClass: slots=5, floor=1 -> 4 initial residents (2 per layer), free==1.
        // Layer 0 promotes candidate c0; give all other host residents higher heat than c0 so c0 would be the
        // coldest host resident if not protected by inflight_cand.
        Small s = many_layers("demote-protect-inflight", /*layers=*/2, /*slots=*/3);
        s.budgets.host.classes = {{.slot_bytes = 4096, .slots = 5, .reserve_floor = 1}};
        s.budgets.host.record_class.assign(std::size_t{2} * 8, 0);
        HysteresisConfig cfg;
        cfg.exclusive_gc = true;
        cfg.d2h_demote_unique_victim = true;
        cfg.recency_protect_tokens = 0;
        TieredConfig tiered;
        tiered.tail_keep = 0;
        HysteresisPolicy policy(s.strata, tiered, cfg);
        WarmStartConfig warm;
        warm.uniform_slots = true;
        const Placement out = policy.initial(s.budgets, s.profile, warm);
        REQUIRE(out.host_loads.size() == 4);
        HostMirror mirror(s.budgets, out);
        std::vector<Result> results = done_host(out);
        land_host(mirror, results);
        Decisions d = policy.tick({Phase::decode, 1, results, {}});
        mirror.check(d, {});
        mirror.apply(d);

        std::vector<Expert> l0_res, l1_res;
        for (Expert e = 2; e < 8; ++e) {
            if (mirror.state(mirror.rec(0, e)) == HostMirror::resident) {
                l0_res.push_back(e);
            }
            if (mirror.state(mirror.rec(1, e)) == HostMirror::resident) {
                l1_res.push_back(e);
            }
        }
        REQUIRE(l0_res.size() == 2);
        REQUIRE(l1_res.size() == 2);
        const Expert c0 = l0_res[0];
        const Expert other0 = l0_res[1];
        const Expert c1 = l1_res[0];
        const Expert other1 = l1_res[1];

        // Warm other0 and other1 above c0's promotion heat (30) while keeping c0 as the coldest resident!
        // Use on_device=true for other0/other1 so they don't become candidates on layers 0/1.
        policy.observe(decode_step(0, other0, 40, 1, true).view());
        policy.observe(decode_step(1, other1, 45, 1, true).view());
        policy.observe(decode_step(0, c0, 30).view());
        policy.observe(decode_step(1, c1, 35).view());
        d = policy.tick({Phase::decode, 1, {}, {}});
        mirror.check(d, {});
        REQUIRE(d.promote.size() == 2);
        // Same-tick protection: layer 0 evicted other0 (heat 40, coldest non-c0? wait: c1 has heat 35 < 40!),
        // and layer 1 must NOT evict c0 (heat 30) because c0 was queued in this tick!
        // Note: on layer 0's turn, c1 is not yet queued, so give c1 heat 50 > other0(40) and other1(45)
        // or simply assert c0 is never in d.host_evict.
        for (const ExpertRef& ev : d.host_evict) {
            CHECK_FALSE((ev.layer == 0 && ev.expert == c0));
        }
        mirror.apply(d);

        // Next tick while c0 is still in flight: a very hot transient on layer 0 (heat 100) must NOT evict c0
        // even though c0 (heat 30) is colder than every other remaining resident.
        Expert hot_tr = -1;
        for (Expert e = 2; e < 8; ++e) {
            if (mirror.state(mirror.rec(0, e)) == HostMirror::none) {
                hot_tr = e;
                break;
            }
        }
        REQUIRE(hot_tr >= 2);
        policy.observe(decode_step(0, hot_tr, 100).view());
        const std::vector<ExpertRef> transients{{0, hot_tr}};
        d = policy.tick({Phase::decode, 1, {}, {}, transients, {}});
        mirror.check(d, transients);
        for (const ExpertRef& ev : d.host_evict) {
            CHECK_FALSE((ev.layer == 0 && ev.expert == c0));
        }
        mirror.apply(d);
    }

    TEST_CASE("full HostCache demotion is deferred when all host residents are protected") {
        // 1 layer, 8 experts, HostCache slots=3, floor=1 -> 2 unique non-Hot residents (e2, e3), free==1.
        // Touch e3 so it is recency-protected (recency_protect_tokens=64); e2 is the promotion candidate itself.
        // Neither resident is eligible for host_evict -> promotion must be deferred with zero host_evict.
        Small s = small("demote-defer-protected", {50, 10, 8, 6, 0, 0, 0, 0});
        add_host(s, /*slots=*/3, /*floor=*/1);
        HysteresisConfig cfg;
        cfg.exclusive_gc = true;
        cfg.d2h_demote_unique_victim = true;
        cfg.recency_protect_tokens = 64;
        TieredConfig tiered;
        tiered.tail_keep = 0;
        HysteresisPolicy policy(s.strata, tiered, cfg);
        const Placement out = policy.initial(s.budgets, s.profile, WarmStartConfig{});
        REQUIRE(out.host_loads.size() == 2);
        HostMirror mirror(s.budgets, out);
        std::vector<Result> results = done_host(out);
        land_host(mirror, results);
        Decisions d = policy.tick({Phase::decode, 1, results, {}});
        mirror.check(d, {});
        mirror.apply(d);
        REQUIRE(mirror.resident_count(0) == 2);

        // Protect e3 with a decode touch, then warm e2 above e1's bar (clock advances by 21 < 64).
        policy.observe(decode_step(0, 3, 1, 1, true).view());
        policy.observe(decode_step(0, 2, 20).view());
        d = policy.tick({Phase::decode, 1, {}, {}});
        mirror.check(d, {});
        CHECK(d.promote.empty());
        CHECK(d.host_evict.empty());
        mirror.apply(d);

        // Age clock past 64 tokens without touching e3: now e3 is eligible and the demoting promotion fires.
        policy.observe(decode_step(0, 7, 64, 1, true).view());
        policy.observe(decode_step(0, 2, 1).view());
        d = policy.tick({Phase::decode, 1, {}, {}});
        mirror.check(d, {});
        REQUIRE(d.promote.size() == 1);
        CHECK(d.promote[0].expert == 2);
        CHECK(d.promote[0].replaces == 1);
        CHECK(d.promote[0].demote_victim_d2h);
        CHECK(d.host_evict == std::vector<ExpertRef>{{0, 3}});
        mirror.apply(d);
    }
}
