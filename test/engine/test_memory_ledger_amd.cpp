// SPDX-License-Identifier: Apache-2.0

// The exclusive 4x R9700 / 247 GiB memory ledger (017-AMD-DS41/PLACEMENT-AND-STREAMING/WARM-START): the THP Host
// Cache's 2 MiB page tables, the VRAM split beside the host one, the exclusive-residency fit of MXFP4 and UD-IQ3_XXS
// (research/hardware-and-capacity.md § 3), and the fail-fast LedgerFailures. Expected figures are computed here from
// the research's constants, not read back from the code under test.

#include <doctest/doctest.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "amiom/placement/massive_experts.hpp"
#include "amiom/placement/usage_profile.hpp"
#include "amiom/placement/warm_start.hpp"
#include "engine/memory_ledger.hpp"
#include "models/deepseek/model.hpp"

using namespace amiom::engine;
using amiom::placement::UsageProfile;

namespace {

constexpr std::uint64_t kGiB = 1ULL << 30;
constexpr std::uint64_t kMiB = 1ULL << 20;
constexpr std::uint64_t kPage = 2 * kMiB;  // the THP huge page
constexpr std::uint64_t kExperts = 40 * 384;

constexpr std::uint64_t kR9700Usable = 33'554'432'000;  // 31.25 GiB of each card's 32 GiB
constexpr std::uint64_t kRam = 247 * kGiB;              // gpu3/gpu4 OS RAM, no swap
constexpr std::uint64_t kOs = 20 * kGiB;                // § 3: OS and agents
constexpr std::uint64_t kIoScratch = 6 * kGiB;          // § 3: I/O and CPU scratch outside the ledger
constexpr std::uint64_t kCap = 208 * kGiB;              // memory.cap_mib for the exclusive split

// Slot bytes per (layer, expert): MXFP4 3 x 6,266,880 B (docs/formats.md); UD-IQ3_XXS its 208.89 GiB of Routed
// Experts over 15,360 records, rounded up to 4 KiB.
constexpr std::uint64_t kMxfp4Slot = 18'800'640;
constexpr std::uint64_t kIq3Slot = 14'606'336;
constexpr std::uint64_t kMxfp4Routed = kExperts * kMxfp4Slot;  // 268.95 GiB
constexpr std::uint64_t kIq3Routed = kExperts * kIq3Slot;      // 208.95 GiB

const UsageProfile& shipped() {
    static const UsageProfile p = [] {
        const std::filesystem::path path =
            std::filesystem::path(AMIOM_SOURCE_DIR) / "data/usage-profile/usage-profile.shipped";
        return UsageProfile::load(
            {.shipped = path,
             .learned = "/nonexistent/usage-profile.learned",
             .read_only = true,
             .shipped_only = true});
    }();
    return p;
}

// The exclusive host split: 3 KV sets (1 active Session + 2 parked) at 16K, an ~8 GiB Engram RowCache allowance and
// the ~7 GiB parked Prompt Cache host Tier.
LedgerInputs amd_host(std::uint64_t slot, std::uint64_t cap = kCap) {
    LedgerModel model = amiom::models::deepseek::ledger();
    model.engram_allowance = 8 * kGiB;
    return LedgerInputs{
        .cap = cap,
        .cap_source = CapSource::set,
        .sessions = 3,
        .context_length = 16'384,
        .chunk_tokens = 2'048,
        .promotion_staging_bytes = 16'711'680,
        .layers = 40,
        .experts = 384,
        .model = model,
        .slot_bytes = std::vector<std::uint64_t>(kExperts, slot),
        .reserve_floor = 17,
        .copies_feed_promotions = true,
        .prompt_cache_bytes = 7 * kGiB};
}

std::map<std::string, std::uint64_t> by_name(const std::vector<LedgerEntry>& entries) {
    std::map<std::string, std::uint64_t> m;
    for (const LedgerEntry& e : entries) {
        m[e.name] = e.bytes;
    }
    return m;
}

std::uint64_t others(const MemoryLedger& l) {
    std::uint64_t sum = 0;
    for (const LedgerEntry& e : l.entries) {
        sum += e.name == "page_tables" ? 0 : e.bytes;
    }
    return sum;
}

// The Expert Cache's per-layer floors (picks + spares + the massive pins) on 4 R9700s, in MXFP4 slot bytes.
std::uint64_t mxfp4_floor_bytes() {
    amiom::placement::Budgets b{.layers = 40, .experts = 384, .picks = 6};
    for (int c = 0; c < 4; ++c) {
        b.cards.push_back({kR9700Usable, std::vector<std::uint64_t>(40, kMxfp4Slot)});
    }
    const auto a = amiom::placement::allocate_marginal_utility_slots(b, shipped(), {});
    std::uint64_t slots = 0;
    for (std::uint16_t l = 0; l < 40; ++l) {
        std::uint16_t pins = 0;
        for (const auto& p : amiom::placement::kV41MassiveExperts) {
            pins += p.layer == l ? 1 : 0;
        }
        CHECK(a.floors[l] >= 6 + pins);
        slots += a.floors[l];
    }
    return slots * kMxfp4Slot;
}

}  // namespace

TEST_SUITE("memory_amd") {
    TEST_CASE("THP page tables: 8 B per 2 MiB page (1/262,144), the Host Cache in whole 2 MiB pages") {
        const LedgerInputs base = amd_host(kMxfp4Slot);
        const std::uint64_t rest_base = kCap - others(split_memory(base, shipped()));
        CHECK(thp_cap_for(0) == 0);
        CHECK(thp_cap_for(1) == kPage + 8);  // one page and its 8 B
        CHECK(thp_cap_for(262'144 * kPage) == 262'144 * kPage + kPage);
        CHECK(thp_cap_for(kPage + 1) == 2 * kPage + 16);
        SUBCASE("at the 208 GiB cap") {
            const MemoryLedger l = split_memory(base, shipped());
            const std::uint64_t host = static_cast<std::uint64_t>(
                (static_cast<unsigned __int128>(rest_base) * 262'144 / 262'145) / kPage * kPage);
            CHECK(l.host.bytes == host);
            CHECK(l.host.bytes % kPage == 0);
            CHECK(by_name(l.entries).at("page_tables") == rest_base - host);
            CHECK(by_name(l.entries).at("page_tables") < host / 262'144 + kPage);
            CHECK(by_name(l.entries).at("page_tables") < 3 * kMiB);  // 4 KiB pages would take ~380 MiB
        }
        SUBCASE("a cap leaving exactly 190 GiB plus its page tables") {
            const std::uint64_t host = 190 * kGiB;
            const LedgerInputs in = amd_host(kMxfp4Slot, kCap - rest_base + host + host / 262'144);
            const MemoryLedger l = split_memory(in, shipped());
            CHECK(l.host.bytes == host);
            CHECK(by_name(l.entries).at("page_tables") == host / 262'144);  // 760 KiB
            CHECK(by_name(l.entries).at("page_tables") == 778'240);
        }
    }

    TEST_CASE("VRAM: 4x R9700 = 125 GiB, fixed rows, an ~81-85 GiB Expert Cache") {
        const VramModel m = amiom::models::deepseek::vram_ledger();
        const VramLedger v = split_vram({.model = m, .floor_bytes = mxfp4_floor_bytes()});
        CHECK(v.usable == 125 * kGiB);
        const std::vector<std::pair<std::string, std::uint64_t>> want = {
            {"dense_shared", 9'840'000'000},
            {"drafter", 7'940'000'000},             // ~7.4 GiB DSpark mtp.0..2
            {"active_kv", 3'758'096'384},           // 3.5 GiB
            {"graphs_prefill_staging", 16 * kGiB},  // 4 GiB per card
            {"runtime", 4 * kGiB},
        };
        REQUIRE(v.entries.size() == want.size());
        for (std::size_t i = 0; i < want.size(); ++i) {
            CAPTURE(i);
            CHECK(v.entries[i].name == want[i].first);
            CHECK(v.entries[i].bytes == want[i].second);
            CHECK(v.entries[i].kind == "vram");
        }
        CHECK(v.expert_cache == 91'204'795'136);  // 125 GiB - 43,012,932,864 B: 84.94 GiB
        CHECK(v.expert_cache >= 81 * kGiB);
        CHECK(v.expert_cache <= 85 * kGiB);
        CHECK(v.card_expert_cache == 91'204'795'136 / 4);
        // The Drafter's row is not Expert Cache: the whole pool and the row together stay within the usable VRAM.
        CHECK(v.expert_cache + 7'940'000'000 <= v.usable);
    }

    TEST_CASE("the Drafter is reserved once: split_vram's card Expert Cache is the allocator's card budget") {
        const VramLedger v =
            split_vram({.model = amiom::models::deepseek::vram_ledger(), .floor_bytes = mxfp4_floor_bytes()});
        amiom::placement::Budgets b{.layers = 40, .experts = 384, .picks = 6};
        for (int c = 0; c < 4; ++c) {
            b.cards.push_back({v.card_expert_cache, std::vector<std::uint64_t>(40, kMxfp4Slot)});
        }
        const auto a = amiom::placement::allocate_marginal_utility_slots(b, shipped(), {});
        std::uint64_t slots_bytes = 0;
        for (std::size_t c = 0; c < 4; ++c) {
            std::uint64_t card = 0;
            for (const std::uint16_t n : a.card_slots[c]) {
                card += std::uint64_t{n} * kMxfp4Slot;
            }
            CAPTURE(c);
            CHECK(card <= v.card_expert_cache);
            slots_bytes += card;
        }
        std::uint64_t fixed = 0;
        for (const LedgerEntry& e : v.entries) {
            fixed += e.bytes;  // the Drafter's row among them, once
        }
        // The slots and the fixed rows (the Drafter once) fit the 125 GiB, and the slots use the Expert Cache up to
        // the striping's waste (under 4 slots per layer), so nothing takes the Drafter off a second time.
        CHECK(slots_bytes + fixed <= v.usable);
        CHECK(slots_bytes + 4 * 40 * kMxfp4Slot > v.expert_cache);
        CHECK(4 * 40 * kMxfp4Slot < by_name(v.entries).at("drafter"));
    }

    TEST_CASE("MXFP4: exclusive 247 GiB + 125 GiB fit, no full-host mirror") {
        const MemoryLedger host = split_memory(amd_host(kMxfp4Slot), shipped());
        const VramLedger vram = split_vram({.model = amiom::models::deepseek::vram_ledger()});
        CHECK(host.host.bytes >= 185 * kGiB);
        CHECK(host.host.bytes <= 190 * kGiB);
        REQUIRE(host.host.classes.size() == 1);
        CHECK(host.region == std::uint64_t{host.host.classes[0].slots} * kMxfp4Slot);
        CHECK(host.region <= host.host.bytes);
        // The Expert Cache and the Host Cache's region hold every Routed Expert once.
        CHECK(vram.expert_cache + host.region >= kMxfp4Routed);
        CHECK_NOTHROW(check_exclusive_residency(vram, host, kMxfp4Routed));
        // The cap, the OS and § 3's ~6 GiB of I/O and CPU scratch outside the ledger fit the RAM with ~10-15 GiB to
        // spare.
        CHECK(kCap + kOs + kIoScratch + 10 * kGiB <= kRam);
        CHECK(kCap + kOs + kIoScratch + 15 * kGiB >= kRam);
        // Coexistence: the Engram RowCache, the parked Prompt Cache (with the active VRAM KV, 3x = ~10.5 GiB).
        const auto e = by_name(host.entries);
        CHECK(e.at("engram_allowance") == 8 * kGiB);
        CHECK(e.at("prompt_cache_host") == 7 * kGiB);
        CHECK(e.at("prompt_cache_host") + by_name(vram.entries).at("active_kv") == 10 * kGiB + kGiB / 2);
        CHECK(e.at("rocm_runtime_sysmem") == kGiB);
        CHECK(e.at("rocm_runtime_libraries") == 81'000'000);
    }

    TEST_CASE("UD-IQ3_XXS: the same split leaves +60 GiB beyond the Routed Experts") {
        const VramLedger vram = split_vram({.model = amiom::models::deepseek::vram_ledger()});
        const MemoryLedger mx = split_memory(amd_host(kMxfp4Slot), shipped());
        const MemoryLedger iq = split_memory(amd_host(kIq3Slot), shipped());
        CHECK(iq.host.bytes == mx.host.bytes);
        CHECK_NOTHROW(check_exclusive_residency(vram, iq, kIq3Routed));
        const std::uint64_t headroom = vram.expert_cache + iq.host.bytes - kIq3Routed;
        CHECK(headroom >= 60 * kGiB);
        CHECK(kMxfp4Routed - kIq3Routed == 60 * kGiB);
    }

    TEST_CASE("fail fast") {
        const VramModel m = amiom::models::deepseek::vram_ledger();
        SUBCASE("fixed VRAM rows above the usable VRAM") {
            VramModel one = m;
            one.cards = 1;
            one.dense_shared = 20 * kGiB;  // 20 GiB + Drafter + KV + 4 + 1 GiB > 31.25 GiB
            try {
                (void)split_vram({.model = one});
                FAIL("no LedgerFailure");
            } catch (const LedgerFailure& f) {
                const std::string s = f.what();
                CHECK(s.starts_with("memory: vram 33554432000 B (1 cards): "));
                CHECK(s.find("more than the VRAM") != std::string::npos);
            }
        }
        SUBCASE("an Expert Cache below its per-layer floors (pins included)") {
            try {
                (void)split_vram({.model = m, .floor_bytes = 91'204'795'137});
                FAIL("no LedgerFailure");
            } catch (const LedgerFailure& f) {
                const std::string s = f.what();
                CHECK(s.starts_with("memory: vram 134217728000 B (4 cards): "));
                CHECK(s.find("91204795136 B") != std::string::npos);
                CHECK(s.find("91204795137 B") != std::string::npos);
                CHECK(s.find("massive pins") != std::string::npos);
            }
            CHECK_NOTHROW(split_vram({.model = m, .floor_bytes = 91'204'795'136}));
        }
        SUBCASE("a Host Cache below the reserve floors") {
            const std::uint64_t rest = 100 * kMiB;  // below 17 x 18,800,640 B = 304.8 MiB
            const std::uint64_t cap = others(split_memory(amd_host(kMxfp4Slot), shipped())) + rest;
            try {
                (void)split_memory(amd_host(kMxfp4Slot, cap), shipped());
                FAIL("no LedgerFailure");
            } catch (const LedgerFailure& f) {
                const std::string s = f.what();
                CHECK(s.find("reserve floors") != std::string::npos);
                CHECK(s.find(std::to_string(17 * kMxfp4Slot) + " B") != std::string::npos);
            }
        }
        SUBCASE("exclusive residency counts the Host Cache's region without its reserve floors") {
            const VramLedger vram = split_vram({.model = m});
            const MemoryLedger host = split_memory(amd_host(kMxfp4Slot, 150 * kGiB), shipped());
            REQUIRE_FALSE(host.host.classes.empty());
            std::uint64_t reserve = 0;
            for (const auto& c : host.host.classes) {
                reserve += std::uint64_t{c.reserve_floor} * c.slot_bytes;
            }
            REQUIRE(reserve > 0);
            const std::uint64_t resident = vram.expert_cache + host.region - reserve;
            CHECK_NOTHROW(check_exclusive_residency(vram, host, resident));
            CHECK_THROWS_AS(check_exclusive_residency(vram, host, resident + 1), LedgerFailure);
        }
        SUBCASE("exclusive residency short of the Routed Experts") {
            const VramLedger vram = split_vram({.model = m});
            const MemoryLedger host = split_memory(amd_host(kMxfp4Slot, 150 * kGiB), shipped());
            try {
                check_exclusive_residency(vram, host, kMxfp4Routed);
                FAIL("no LedgerFailure");
            } catch (const LedgerFailure& f) {
                const std::string s = f.what();
                CHECK(s.starts_with("memory: cap " + std::to_string(150 * kGiB) + " B (set): "));
                CHECK(s.find(std::to_string(kMxfp4Routed) + " B") != std::string::npos);
                CHECK(s.find("exclusive residency") != std::string::npos);
                CHECK(f.ledger.region == host.region);
            }
        }
    }

    TEST_CASE("exclusive HostCache ceiling, KFD DMA tables, anonymous Engram, and Prompt Cache auto-cap") {
        const auto ceil_2m = [](std::uint64_t b) { return (b + kPage - 1) / kPage * kPage; };
        const auto make_exclusive =
            [&](std::uint64_t slot, std::uint64_t routed, std::uint64_t vram_ec, std::uint64_t cap = kCap) {
                LedgerInputs in = amd_host(slot, cap);
                in.prompt_cache_bytes = 0;
                in.cards = 4;
                in.register_with_hip = true;
                in.engram_heap_cache = true;
                in.routed_expert_bytes = routed;
                in.vram_expert_cache = vram_ec;
                return in;
            };

        const VramModel vm_on = amiom::models::deepseek::vram_ledger();
        const VramLedger vram_on = split_vram({.model = vm_on});
        VramModel vm_off = vm_on;
        vm_off.drafter = 0;
        const VramLedger vram_off = split_vram({.model = vm_off});

        SUBCASE("1214 MXFP4 with DSpark: ceiling ~186.3 GiB, KFD DMA ~2.9 GiB, Prompt Cache 7 GiB") {
            const LedgerInputs in = make_exclusive(kMxfp4Slot, kMxfp4Routed, vram_on.expert_cache);
            const MemoryLedger without = split_memory(in, shipped());
            const std::uint64_t want_host = ceil_2m((kMxfp4Routed - vram_on.expert_cache) + 17 * kMxfp4Slot + 2 * kGiB);
            CHECK(without.host.bytes == want_host);
            CHECK(without.host.bytes % kPage == 0);
            CHECK(by_name(without.entries).at("kfd_svm_dma_tables") == 4 * want_host / 256);
            CHECK(without.entries[0].name == "engram_allowance");
            CHECK(without.entries[0].kind == "anonymous");
            CHECK(without.anonymous() >= without.region + 8 * kGiB);
            CHECK_NOTHROW(check_exclusive_residency(vram_on, without, kMxfp4Routed));

            const auto [with_pc, pc] = resolve_prompt_cache(std::nullopt, in, shipped(), without, vm_on.active_kv);
            CHECK(pc.bytes == 2 * vm_on.active_kv);  // 7 GiB
            CHECK(pc.source == PromptCacheSource::slack);
            CHECK(with_pc.host.bytes == want_host);
            CHECK_NOTHROW(check_exclusive_residency(vram_on, with_pc, kMxfp4Routed));
        }

        SUBCASE("1214 MXFP4 without DSpark: ceiling ~178.9 GiB, surplus cap stays free") {
            const LedgerInputs in = make_exclusive(kMxfp4Slot, kMxfp4Routed, vram_off.expert_cache);
            const MemoryLedger without = split_memory(in, shipped());
            const std::uint64_t want_host =
                ceil_2m((kMxfp4Routed - vram_off.expert_cache) + 17 * kMxfp4Slot + 2 * kGiB);
            CHECK(without.host.bytes == want_host);
            CHECK(without.host.bytes < 180 * kGiB);
            const auto [with_pc, pc] = resolve_prompt_cache(std::nullopt, in, shipped(), without, vm_off.active_kv);
            CHECK(pc.bytes == 7 * kGiB);
            CHECK(pc.source == PromptCacheSource::slack);
            CHECK(with_pc.host.bytes == want_host);
        }

        SUBCASE("UD-IQ3_XXS with DSpark: ceiling ~126.2 GiB, Prompt Cache capped at 7 GiB leaving ~61 GiB free") {
            const LedgerInputs in = make_exclusive(kIq3Slot, kIq3Routed, vram_on.expert_cache);
            const MemoryLedger without = split_memory(in, shipped());
            const std::uint64_t want_host = ceil_2m((kIq3Routed - vram_on.expert_cache) + 17 * kIq3Slot + 2 * kGiB);
            CHECK(without.host.bytes == want_host);
            CHECK(without.host.bytes < 127 * kGiB);
            CHECK(by_name(without.entries).at("kfd_svm_dma_tables") == 4 * want_host / 256);
            CHECK_NOTHROW(check_exclusive_residency(vram_on, without, kIq3Routed));

            const auto [with_pc, pc] = resolve_prompt_cache(std::nullopt, in, shipped(), without, vm_on.active_kv);
            CHECK(pc.bytes == 7 * kGiB);
            CHECK(pc.source == PromptCacheSource::slack);
            CHECK(with_pc.host.bytes == want_host);
            std::uint64_t used = with_pc.host.bytes;
            for (const auto& e : with_pc.entries) {
                used += e.bytes;
            }
            CHECK(kCap - used >= 60 * kGiB);
        }

        SUBCASE("tight cap falls back to 1 GiB Prompt Cache from host_cache") {
            const LedgerInputs in = make_exclusive(kMxfp4Slot, kMxfp4Routed, vram_on.expert_cache, 200 * kGiB);
            const MemoryLedger without = split_memory(in, shipped());
            const auto [with_pc, pc] = resolve_prompt_cache(std::nullopt, in, shipped(), without, vm_on.active_kv);
            CHECK(pc.bytes == kGiB);
            CHECK(pc.source == PromptCacheSource::host_cache);
            CHECK(by_name(with_pc.entries).at("prompt_cache_host") == kGiB);
        }
    }
}
