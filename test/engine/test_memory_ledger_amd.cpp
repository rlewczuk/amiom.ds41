// SPDX-License-Identifier: Apache-2.0

// The exclusive 4x R9700 / 247 GiB memory ledger (017-AMD-DS41/PLACEMENT-AND-STREAMING/WARM-START): the THP Host
// Cache's 2 MiB page tables, the VRAM split beside the host one, the exclusive-residency fit of MXFP4 and UD-IQ3_XXS
// (research/hardware-and-capacity.md § 3), and the fail-fast LedgerFailures. Expected figures are computed here from
// the research's constants, not read back from the code under test.

#include <doctest/doctest.h>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "amiom/engine/dspark_gating.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/placement/massive_experts.hpp"
#include "amiom/placement/usage_profile.hpp"
#include "amiom/placement/warm_start.hpp"
#include "engine/memory_ledger.hpp"
#include "engine/vram_estimate.hpp"
#include "gguf_writer.hpp"
#include "models/deepseek/model.hpp"
#include "temp_dir.hpp"

using namespace amiom::engine;
using amiom::placement::UsageProfile;

namespace {

constexpr std::uint64_t kGiB = 1ULL << 30;
constexpr std::uint64_t kMiB = 1ULL << 20;
constexpr std::uint64_t kPage = 2 * kMiB;  // the THP huge page
constexpr std::uint64_t kExperts = std::uint64_t{40} * 384;

constexpr std::uint64_t kR9700Usable = 32'624ULL * kMiB;  // 32,624 MiB physical VRAM per R9700 card
constexpr std::uint64_t kRam = 247 * kGiB;                // gpu3/gpu4 OS RAM, no swap
constexpr std::uint64_t kOs = 20 * kGiB;                  // § 3: OS and agents
constexpr std::uint64_t kIoScratch = 6 * kGiB;            // § 3: I/O and CPU scratch outside the ledger
constexpr std::uint64_t kCap = 208 * kGiB;                // memory.cap_mib for the exclusive split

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

    TEST_CASE("VRAM: 4x R9700 = 130,496 MiB, fixed rows, an ~87.59 GiB Expert Cache") {
        const VramModel m = amiom::models::deepseek::vram_ledger();
        const VramLedger v = split_vram({.model = m, .floor_bytes = mxfp4_floor_bytes()});
        CHECK(v.usable == 4 * 32'624ULL * kMiB);
        const std::vector<std::pair<std::string, std::uint64_t>> want = {
            {"dense_shared", 4 * 4'004ULL * kMiB},            // 16,016 MiB measured 1214 MXFP4 dense/shared
            {"drafter", 4 * 2'408ULL * kMiB},                 // 9,632 MiB measured BF16/embedded DSpark
            {"active_kv", 4 * 156ULL * kMiB},                 // 624 MiB measured S=1, C=131K compact KV
            {"graphs_prefill_staging", 4 * 2'250ULL * kMiB},  // 2,250 MiB/card GraphRunner + HybridColdExpertHook
            {"runtime", 4 * 1'384ULL * kMiB},                 // 232 HIP + 128 granularity + 1,024 free headroom
        };
        REQUIRE(v.entries.size() == want.size());
        for (std::size_t i = 0; i < want.size(); ++i) {
            CAPTURE(i);
            CHECK(v.entries[i].name == want[i].first);
            CHECK(v.entries[i].bytes == want[i].second);
            CHECK(v.entries[i].kind == "vram");
        }
        CHECK(v.expert_cache == 4 * 22'422ULL * kMiB);  // 94,044,684,288 B: 87.59 GiB
        CHECK(v.expert_cache >= 87 * kGiB);
        CHECK(v.expert_cache <= 88 * kGiB);
        CHECK(v.card_expert_cache == 22'422ULL * kMiB);
        // The Drafter's row is not Expert Cache: the whole pool and the row together stay within the usable VRAM.
        CHECK(v.expert_cache + 4 * 2'408ULL * kMiB <= v.usable);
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
        CHECK(slots_bytes + 4ULL * 40 * kMxfp4Slot > v.expert_cache);
        CHECK(4ULL * 40 * kMxfp4Slot < by_name(v.entries).at("drafter"));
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
        // Coexistence: the Engram RowCache, the parked Prompt Cache, and the active VRAM KV.
        const auto e = by_name(host.entries);
        CHECK(e.at("engram_allowance") == 8 * kGiB);
        CHECK(e.at("prompt_cache_host") == 7 * kGiB);
        CHECK(by_name(vram.entries).at("active_kv") == 4 * 156ULL * kMiB);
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
            one.dense_shared = 20 * kGiB;  // 20 GiB + Drafter + KV + graphs + runtime > 32,624 MiB
            try {
                (void)split_vram({.model = one});
                FAIL("no LedgerFailure");
            } catch (const LedgerFailure& f) {
                const std::string s = f.what();
                CHECK(s.starts_with("memory: vram " + std::to_string(kR9700Usable) + " B (1 cards): "));
                CHECK(s.find("more than the VRAM") != std::string::npos);
            }
        }
        SUBCASE("an Expert Cache below its per-layer floors (pins included)") {
            constexpr std::uint64_t kDefaultExpertCache = 4 * 22'422ULL * kMiB;
            try {
                (void)split_vram({.model = m, .floor_bytes = kDefaultExpertCache + 1});
                FAIL("no LedgerFailure");
            } catch (const LedgerFailure& f) {
                const std::string s = f.what();
                CHECK(s.starts_with("memory: vram " + std::to_string(4 * kR9700Usable) + " B (4 cards): "));
                CHECK(s.find(std::to_string(kDefaultExpertCache) + " B") != std::string::npos);
                CHECK(s.find(std::to_string(kDefaultExpertCache + 1) + " B") != std::string::npos);
                CHECK(s.find("massive pins") != std::string::npos);
            }
            CHECK_NOTHROW(split_vram({.model = m, .floor_bytes = kDefaultExpertCache}));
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

        SUBCASE("1214 MXFP4 with DSpark: ceiling ~185.5 GiB, KFD DMA ~2.9 GiB, Prompt Cache 2x active_kv") {
            const LedgerInputs in = make_exclusive(kMxfp4Slot, kMxfp4Routed, vram_on.expert_cache);
            const MemoryLedger without = split_memory(in, shipped());
            const std::uint64_t want_host =
                ceil_2m((kMxfp4Routed - vram_on.expert_cache) + 17 * kMxfp4Slot + 4ULL * 40 * kMxfp4Slot + kGiB);
            CHECK(without.host.bytes == want_host);
            CHECK(without.host.bytes % kPage == 0);
            CHECK(by_name(without.entries).at("kfd_svm_dma_tables") == 4 * want_host / 256);
            CHECK(without.entries[0].name == "engram_allowance");
            CHECK(without.entries[0].kind == "anonymous");
            CHECK(without.anonymous() >= without.region + 8 * kGiB);
            CHECK_NOTHROW(check_exclusive_residency(vram_on, without, kMxfp4Routed));

            const auto [with_pc, pc] = resolve_prompt_cache(std::nullopt, in, shipped(), without, vm_on.active_kv);
            CHECK(pc.bytes == 2 * vm_on.active_kv);
            CHECK(pc.source == PromptCacheSource::slack);
            CHECK(with_pc.host.bytes == want_host);
            CHECK_NOTHROW(check_exclusive_residency(vram_on, with_pc, kMxfp4Routed));
        }

        SUBCASE("1214 MXFP4 without DSpark: ceiling ~176.1 GiB, surplus cap stays free") {
            const LedgerInputs in = make_exclusive(kMxfp4Slot, kMxfp4Routed, vram_off.expert_cache);
            const MemoryLedger without = split_memory(in, shipped());
            const std::uint64_t want_host =
                ceil_2m((kMxfp4Routed - vram_off.expert_cache) + 17 * kMxfp4Slot + 4ULL * 40 * kMxfp4Slot + kGiB);
            CHECK(without.host.bytes == want_host);
            CHECK(without.host.bytes < 179 * kGiB);
            const auto [with_pc, pc] = resolve_prompt_cache(std::nullopt, in, shipped(), without, vm_off.active_kv);
            CHECK(pc.bytes == 2 * vm_off.active_kv);
            CHECK(pc.source == PromptCacheSource::slack);
            CHECK(with_pc.host.bytes == want_host);
        }

        SUBCASE("UD-IQ3_XXS with DSpark: ceiling ~124.8 GiB, Prompt Cache 2x active_kv") {
            const LedgerInputs in = make_exclusive(kIq3Slot, kIq3Routed, vram_on.expert_cache);
            const MemoryLedger without = split_memory(in, shipped());
            const std::uint64_t want_host =
                ceil_2m((kIq3Routed - vram_on.expert_cache) + 17 * kIq3Slot + 4ULL * 40 * kIq3Slot + kGiB);
            CHECK(without.host.bytes == want_host);
            CHECK(without.host.bytes < 126 * kGiB);
            CHECK(by_name(without.entries).at("kfd_svm_dma_tables") == 4 * want_host / 256);
            CHECK_NOTHROW(check_exclusive_residency(vram_on, without, kIq3Routed));

            const auto [with_pc, pc] = resolve_prompt_cache(std::nullopt, in, shipped(), without, vm_on.active_kv);
            CHECK(pc.bytes == 2 * vm_on.active_kv);
            CHECK(pc.source == PromptCacheSource::slack);
            CHECK(with_pc.host.bytes == want_host);
            std::uint64_t used = with_pc.host.bytes;
            for (const auto& e : with_pc.entries) {
                used += e.bytes;
            }
            CHECK(kCap - used >= 60 * kGiB);
        }

        SUBCASE("tight cap falls back to 1 GiB Prompt Cache from host_cache") {
            const LedgerInputs in = make_exclusive(kMxfp4Slot, kMxfp4Routed, vram_on.expert_cache, 198 * kGiB);
            const MemoryLedger without = split_memory(in, shipped());
            const auto [with_pc, pc] = resolve_prompt_cache(std::nullopt, in, shipped(), without, vm_on.active_kv);
            CHECK(pc.bytes == kGiB);
            CHECK(pc.source == PromptCacheSource::host_cache);
            CHECK(by_name(with_pc.entries).at("prompt_cache_host") == kGiB);
        }
    }

    TEST_CASE("vram_estimate: workspace formulas, 4x replicated KV, and graphs_per_card") {
        // Pure-host workspace sizes at full 1214 geometry (R=48 decode, R=2048 prefill, num_experts=1).
        const std::uint64_t mxfp4_dec = estimate_moe_mxfp4_workspace_bytes(48, 6, 5120, 2304, 1);
        const std::uint64_t mxfp4_pre = estimate_moe_mxfp4_workspace_bytes(2048, 6, 5120, 2304, 1);
        const std::uint64_t ggml_dec = estimate_moe_ggml_workspace_bytes(48, 6, 5120, 2304, 1);
        const std::uint64_t ggml_pre = estimate_moe_ggml_workspace_bytes(2048, 6, 5120, 2304, 1);
        CHECK(mxfp4_dec >= 7 * kMiB);
        CHECK(mxfp4_dec <= 8 * kMiB);
        CHECK(mxfp4_pre >= 312 * kMiB);
        CHECK(mxfp4_pre <= 313 * kMiB);
        CHECK(ggml_dec >= 14 * kMiB);
        CHECK(ggml_dec <= 16 * kMiB);
        CHECK(ggml_pre >= 630 * kMiB);
        CHECK(ggml_pre <= 631 * kMiB);

        // Full 1214 ModelArgs for KV and graphs estimation.
        amiom::models::deepseek::ModelArgs a1214{};
        a1214.dim = 5120;
        a1214.n_layers = 40;
        a1214.n_heads = 64;
        a1214.head_dim = 512;
        a1214.q_lora_rank = 1536;
        a1214.o_groups = 16;
        a1214.o_lora_rank = 256;
        a1214.window_size = 128;
        a1214.index_head_dim = 128;
        a1214.index_topk = 2048;
        a1214.candidate_block_size = 128;
        a1214.candidate_topk_blocks = 64;
        a1214.n_routed_experts = 384;
        a1214.n_activated_experts = 6;
        a1214.moe_inter_dim = 2304;
        a1214.vocab_size = 129280;
        a1214.hc_mult = 4;
        a1214.rope_head_dim = 64;
        a1214.engram_layer_ids = {1, 15};
        a1214.compress_ratios.assign(40, 0);
        // 1214 KV layout: 3 ratio-2 sources + 1 ratio-1 source (4 compressed/index groups, 850 B/tok compact).
        for (int l = 1; l < 10; ++l) {
            a1214.compress_ratios[static_cast<std::size_t>(l)] = 2;
        }
        for (int l = 10; l < 19; ++l) {
            a1214.compress_ratios[static_cast<std::size_t>(l)] = 2;
        }
        for (int l = 19; l < 28; ++l) {
            a1214.compress_ratios[static_cast<std::size_t>(l)] = 2;
        }
        for (int l = 28; l < 40; ++l) {
            a1214.compress_ratios[static_cast<std::size_t>(l)] = 1;
        }
        a1214.kv_source_layers = {1, 10, 19, 28};
        a1214.index_source_layers = {1, 10, 19, 28};

        // 4x replicated compact KV: S=1, C=131K -> ~156 MiB/card (624 MiB total).
        const std::uint64_t kv_1x131k = estimate_active_kv_vram_bytes(a1214, 4, 1, 131'072, 2048, true);
        CHECK(kv_1x131k >= 4 * 154ULL * kMiB);
        CHECK(kv_1x131k <= 4 * 160ULL * kMiB);

        // Multi-session 4M-token replicated KV: 4x1M, 8x500K, 16x250K -> ~13.4-14.3 GiB total.
        const std::uint64_t kv_4x1m = estimate_active_kv_vram_bytes(a1214, 4, 4, 1'048'576, 2048, true);
        const std::uint64_t kv_8x500k = estimate_active_kv_vram_bytes(a1214, 4, 8, 524'288, 2048, true);
        const std::uint64_t kv_16x250k = estimate_active_kv_vram_bytes(a1214, 4, 16, 262'144, 2048, true);
        CHECK(kv_4x1m >= 13 * kGiB);
        CHECK(kv_4x1m <= 15 * kGiB);
        CHECK(kv_8x500k >= 13 * kGiB);
        CHECK(kv_8x500k <= 15 * kGiB);
        CHECK(kv_16x250k >= 13 * kGiB);
        CHECK(kv_16x250k <= 15 * kGiB);

        // graphs_per_card: MXFP4 (~2,315 MiB/card) vs UD-IQ3_XXS (~2,988 MiB/card, +673 MiB/card).
        const std::uint64_t g_mxfp4 =
            estimate_graphs_per_card_bytes(a1214, 4, 131'072, 1, 2048, 48, false, kMxfp4Slot, true, 6144);
        const std::uint64_t g_iq3 =
            estimate_graphs_per_card_bytes(a1214, 4, 131'072, 1, 2048, 48, true, kIq3Slot, true, 6144);
        CHECK(g_mxfp4 >= 2'200ULL * kMiB);
        CHECK(g_mxfp4 <= 2'350ULL * kMiB);
        CHECK(g_iq3 >= 2'900ULL * kMiB);
        CHECK(g_iq3 <= 3'050ULL * kMiB);
        CHECK(g_iq3 - g_mxfp4 >= 600ULL * kMiB);
        CHECK(g_iq3 - g_mxfp4 <= 720ULL * kMiB);

        // Multi-session 4x1M exclusive residency: 1214 MXFP4 + DSpark fails fast under 206.5 GiB auto cap,
        // while 1214 MXFP4 + drafter off and UD-IQ3_XXS + DSpark both fit cleanly.
        const std::uint64_t auto_cap = 206ULL * kGiB + 512ULL * kMiB;
        const auto make_4x1m_host = [&](std::uint64_t slot, std::uint64_t routed, std::uint64_t vram_ec) {
            LedgerInputs in = amd_host(slot, auto_cap);
            in.sessions = 4;
            in.context_length = 1'048'576;
            in.prompt_cache_bytes = 0;
            in.cards = 4;
            in.register_with_hip = true;
            in.engram_heap_cache = true;
            in.routed_expert_bytes = routed;
            in.vram_expert_cache = vram_ec;
            return in;
        };

        VramModel vm_mxfp4_on = amiom::models::deepseek::vram_ledger();
        vm_mxfp4_on.active_kv = kv_4x1m;
        const VramLedger vl_mxfp4_on = split_vram({.model = vm_mxfp4_on});
        const MemoryLedger hl_mxfp4_on =
            split_memory(make_4x1m_host(kMxfp4Slot, kMxfp4Routed, vl_mxfp4_on.expert_cache), shipped());
        CHECK_THROWS_AS(check_exclusive_residency(vl_mxfp4_on, hl_mxfp4_on, kMxfp4Routed), LedgerFailure);

        VramModel vm_mxfp4_off = vm_mxfp4_on;
        vm_mxfp4_off.drafter = 0;
        const VramLedger vl_mxfp4_off = split_vram({.model = vm_mxfp4_off});
        const MemoryLedger hl_mxfp4_off =
            split_memory(make_4x1m_host(kMxfp4Slot, kMxfp4Routed, vl_mxfp4_off.expert_cache), shipped());
        CHECK_NOTHROW(check_exclusive_residency(vl_mxfp4_off, hl_mxfp4_off, kMxfp4Routed));

        VramModel vm_iq3_on = vm_mxfp4_on;
        vm_iq3_on.graphs_per_card = g_iq3;
        const VramLedger vl_iq3_on = split_vram({.model = vm_iq3_on});
        const MemoryLedger hl_iq3_on =
            split_memory(make_4x1m_host(kIq3Slot, kIq3Routed, vl_iq3_on.expert_cache), shipped());
        CHECK_NOTHROW(check_exclusive_residency(vl_iq3_on, hl_iq3_on, kIq3Routed));
    }

    // Disk writes (~8.4 MiB): writes 4 synthetic GGUF variants (off, embedded, standalone BF16/Q8_0) into TempDir.
    TEST_CASE("vram_estimate: synthetic GGUF end-to-end across off, embedded, standalone BF16, and standalone Q8_0") {
        using amiom::gguf::Type;
        amiom::test::TempDir tmp;

        constexpr std::size_t kVocab = 256;
        constexpr std::size_t kDim = 64;
        constexpr std::size_t kLayers = 2;
        constexpr std::size_t kHeads = 4;
        constexpr std::size_t kHeadDim = 512;
        constexpr std::size_t kQLora = 32;
        constexpr std::size_t kOGroups = 4;
        constexpr std::size_t kOLora = 32;
        constexpr std::size_t kGroupIn = (kHeads / kOGroups) * kHeadDim;
        constexpr std::size_t kIdxHeads = 32;
        constexpr std::size_t kIdxHeadDim = 128;
        constexpr std::size_t kExperts = 4;
        constexpr std::size_t kInter = 128;
        constexpr std::size_t kHcMult = 4;
        constexpr std::size_t kHcMix = kHcMult * (kHcMult + 2u);
        constexpr std::size_t kMarkovRank = 32;

        auto zero_bytes = [](Type t, std::size_t ne0, std::size_t ne1 = 1, std::size_t ne2 = 1) {
            const auto tr = amiom::gguf::traits(t);
            const std::size_t row_bytes = (ne0 / tr.block_elems) * tr.block_bytes;
            return std::vector<std::byte>(row_bytes * ne1 * ne2, std::byte{0});
        };

        auto add_dspark_tensors = [&](amiom::test::GgufWriter& w, bool standalone, Type wtype) {
            const std::string p = standalone ? "dflash." : "mtp.";
            if (standalone) {
                w.add_string("general.architecture", "dflash");
                w.add_u32("dflash.block_count", 3);
                w.add_u32("dflash.block_size", 5);
                w.add_u32("dflash.noise_token_id", 0);
                w.add_u32("dflash.markov_rank", static_cast<std::uint32_t>(kMarkovRank));
                w.add_u32("dflash.expert_count", static_cast<std::uint32_t>(kExperts));
                w.add_u32("dflash.expert_used_count", 2);
                const std::array<std::int32_t, 3> targets{37, 38, 39};
                w.add_array_i32("dflash.target_layer_ids", targets);
            } else {
                w.add_u32("deepseek41.mtp.block_count", 3);
                w.add_u32("deepseek41.mtp.block_size", 5);
                w.add_u32("deepseek41.mtp.noise_token_id", 0);
                w.add_u32("deepseek41.mtp.markov_rank", static_cast<std::uint32_t>(kMarkovRank));
                w.add_u32("deepseek41.mtp.expert_count", static_cast<std::uint32_t>(kExperts));
                w.add_u32("deepseek41.mtp.expert_used_count", 2);
            }
            w.add_tensor(p + "fc.weight", Type::BF16, {3 * kDim, kDim}, zero_bytes(Type::BF16, 3 * kDim, kDim));
            w.add_tensor(p + "enc_output_norm.weight", Type::F32, {kDim}, zero_bytes(Type::F32, kDim));
            w.add_tensor(p + "output_norm.weight", Type::F32, {kDim}, zero_bytes(Type::F32, kDim));
            w.add_tensor(
                p + "confidence_head.weight",
                Type::F32,
                {kDim + kMarkovRank, 1},
                zero_bytes(Type::F32, kDim + kMarkovRank, 1));
            w.add_tensor(
                p + "markov_w1.weight", Type::BF16, {kMarkovRank, kVocab}, zero_bytes(Type::BF16, kMarkovRank, kVocab));
            w.add_tensor(p + "markov_w2.weight", wtype, {kMarkovRank, kVocab}, zero_bytes(wtype, kMarkovRank, kVocab));
            for (int s = 0; s < 3; ++s) {
                const std::string sp =
                    standalone ? ("blk." + std::to_string(s) + ".") : ("mtp." + std::to_string(s) + ".");
                w.add_tensor(sp + "attn_norm.weight", Type::F32, {kDim}, zero_bytes(Type::F32, kDim));
                w.add_tensor(sp + "attn_q_a_norm.weight", Type::F32, {kQLora}, zero_bytes(Type::F32, kQLora));
                w.add_tensor(sp + "attn_kv_a_norm.weight", Type::F32, {kHeadDim}, zero_bytes(Type::F32, kHeadDim));
                w.add_tensor(sp + "attn_sinks.weight", Type::F32, {kHeads}, zero_bytes(Type::F32, kHeads));
                w.add_tensor(sp + "attn_q_a.weight", Type::BF16, {kDim, kQLora}, zero_bytes(Type::BF16, kDim, kQLora));
                w.add_tensor(
                    sp + "attn_q_b.weight",
                    wtype,
                    {kQLora, kHeads * kHeadDim},
                    zero_bytes(wtype, kQLora, kHeads * kHeadDim));
                w.add_tensor(
                    sp + "attn_kv.weight", Type::BF16, {kDim, kHeadDim}, zero_bytes(Type::BF16, kDim, kHeadDim));
                w.add_tensor(
                    sp + "attn_output_a.weight",
                    Type::BF16,
                    {kGroupIn, kOLora, kOGroups},
                    zero_bytes(Type::BF16, kGroupIn, kOLora, kOGroups));
                w.add_tensor(
                    sp + "attn_output_b.weight",
                    wtype,
                    {kOGroups * kOLora, kDim},
                    zero_bytes(wtype, kOGroups * kOLora, kDim));
                w.add_tensor(sp + "ffn_norm.weight", Type::F32, {kDim}, zero_bytes(Type::F32, kDim));
                w.add_tensor(
                    sp + "ffn_gate_inp.weight", Type::F32, {kDim, kExperts}, zero_bytes(Type::F32, kDim, kExperts));
                w.add_tensor(sp + "exp_probs_b.bias", Type::F32, {kExperts}, zero_bytes(Type::F32, kExperts));
                w.add_tensor(sp + "ffn_gate_shexp.weight", wtype, {kDim, kInter}, zero_bytes(wtype, kDim, kInter));
                w.add_tensor(sp + "ffn_up_shexp.weight", wtype, {kDim, kInter}, zero_bytes(wtype, kDim, kInter));
                w.add_tensor(sp + "ffn_down_shexp.weight", wtype, {kInter, kDim}, zero_bytes(wtype, kInter, kDim));
                w.add_tensor(
                    sp + "hc_attn_fn.weight",
                    Type::F32,
                    {kHcMult * kDim, kHcMix},
                    zero_bytes(Type::F32, kHcMult * kDim, kHcMix));
                w.add_tensor(sp + "hc_attn_base.weight", Type::F32, {kHcMix}, zero_bytes(Type::F32, kHcMix));
                w.add_tensor(sp + "hc_attn_scale.weight", Type::F32, {3}, zero_bytes(Type::F32, 3));
                w.add_tensor(
                    sp + "hc_ffn_fn.weight",
                    Type::F32,
                    {kHcMult * kDim, kHcMix},
                    zero_bytes(Type::F32, kHcMult * kDim, kHcMix));
                w.add_tensor(sp + "hc_ffn_base.weight", Type::F32, {kHcMix}, zero_bytes(Type::F32, kHcMix));
                w.add_tensor(sp + "hc_ffn_scale.weight", Type::F32, {3}, zero_bytes(Type::F32, 3));
                w.add_tensor(
                    sp + "ffn_gate_exps.weight",
                    wtype,
                    {kDim, kInter, kExperts},
                    zero_bytes(wtype, kDim, kInter, kExperts));
                w.add_tensor(
                    sp + "ffn_up_exps.weight",
                    wtype,
                    {kDim, kInter, kExperts},
                    zero_bytes(wtype, kDim, kInter, kExperts));
                w.add_tensor(
                    sp + "ffn_down_exps.weight",
                    wtype,
                    {kInter, kDim, kExperts},
                    zero_bytes(wtype, kInter, kDim, kExperts));
            }
        };

        auto write_main = [&](const std::filesystem::path& path, Type exp_type, bool with_embedded) {
            amiom::test::GgufWriter w;
            w.add_string("general.architecture", "deepseek41");
            w.add_u32("deepseek41.vocab_size", static_cast<std::uint32_t>(kVocab));
            w.add_u32("deepseek41.embedding_length", static_cast<std::uint32_t>(kDim));
            w.add_u32("deepseek41.block_count", static_cast<std::uint32_t>(kLayers));
            w.add_u32("deepseek41.attention.head_count", static_cast<std::uint32_t>(kHeads));
            w.add_u32("deepseek41.attention.key_length", static_cast<std::uint32_t>(kHeadDim));
            w.add_u32("deepseek41.attention.q_lora_rank", static_cast<std::uint32_t>(kQLora));
            w.add_u32("deepseek41.attention.output_group_count", static_cast<std::uint32_t>(kOGroups));
            w.add_u32("deepseek41.attention.output_lora_rank", static_cast<std::uint32_t>(kOLora));
            w.add_u32("deepseek41.attention.sliding_window", 128);
            w.add_u32("deepseek41.attention.indexer.head_count", static_cast<std::uint32_t>(kIdxHeads));
            w.add_u32("deepseek41.attention.indexer.key_length", static_cast<std::uint32_t>(kIdxHeadDim));
            const std::array<std::int32_t, 2> ratios{0, 2};
            w.add_array_i32("deepseek41.attention.compress_ratios", ratios);
            const std::array<std::int32_t, 1> src_ids{1};
            w.add_array_i32("deepseek41.kv_source_layer_ids", src_ids);
            w.add_array_i32("deepseek41.index_source_layer_ids", src_ids);
            w.add_u32("deepseek41.attention.candidate_source_layer_id", 1);
            w.add_u32("deepseek41.expert_count", static_cast<std::uint32_t>(kExperts));
            w.add_u32("deepseek41.expert_used_count", 2);
            w.add_f32("deepseek41.expert_weights_scale", 1.5f);
            w.add_u32("deepseek41.expert_feed_forward_length", static_cast<std::uint32_t>(kInter));
            const std::array<float, 2> clamps{10.0f, 10.0f};
            w.add_array_f32("deepseek41.swiglu_clamp_shexp", clamps);
            w.add_array_i32("deepseek41.engram.layer_ids", {});
            w.add_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-20f);
            w.add_f32("deepseek41.hyper_connection.epsilon", 1e-6f);
            w.add_u32("deepseek41.hyper_connection.count", static_cast<std::uint32_t>(kHcMult));
            w.add_u32("deepseek41.hyper_connection.sinkhorn_iterations", 20);
            w.add_u32("deepseek41.rope.dimension_count", 64);
            w.add_u32("deepseek41.rope.scaling.original_context_length", 65536);
            w.add_f32("deepseek41.rope.freq_base", 10000.0f);
            w.add_f32("deepseek41.attention.compress_rope_freq_base", 160000.0f);
            w.add_f32("deepseek41.rope.scaling.factor", 16.0f);
            w.add_f32("deepseek41.rope.scaling.yarn_beta_fast", 32.0f);
            w.add_f32("deepseek41.rope.scaling.yarn_beta_slow", 1.0f);

            w.add_tensor("token_embd.weight", Type::BF16, {kDim, kVocab}, zero_bytes(Type::BF16, kDim, kVocab));
            w.add_tensor("output_norm.weight", Type::F32, {kDim}, zero_bytes(Type::F32, kDim));
            w.add_tensor("output.weight", Type::BF16, {kDim, kVocab}, zero_bytes(Type::BF16, kDim, kVocab));
            for (std::size_t l = 0; l < kLayers; ++l) {
                const std::string p = "blk." + std::to_string(l) + ".";
                w.add_tensor(p + "attn_norm.weight", Type::F32, {kDim}, zero_bytes(Type::F32, kDim));
                w.add_tensor(p + "attn_q_a_norm.weight", Type::F32, {kQLora}, zero_bytes(Type::F32, kQLora));
                w.add_tensor(p + "attn_kv_a_norm.weight", Type::F32, {kHeadDim}, zero_bytes(Type::F32, kHeadDim));
                w.add_tensor(p + "ffn_norm.weight", Type::F32, {kDim}, zero_bytes(Type::F32, kDim));
                w.add_tensor(p + "attn_sinks.weight", Type::F32, {kHeads}, zero_bytes(Type::F32, kHeads));
                w.add_tensor(p + "attn_q_a.weight", Type::BF16, {kDim, kQLora}, zero_bytes(Type::BF16, kDim, kQLora));
                w.add_tensor(
                    p + "attn_q_b.weight",
                    Type::BF16,
                    {kQLora, kHeads * kHeadDim},
                    zero_bytes(Type::BF16, kQLora, kHeads * kHeadDim));
                w.add_tensor(
                    p + "attn_kv.weight", Type::BF16, {kDim, kHeadDim}, zero_bytes(Type::BF16, kDim, kHeadDim));
                w.add_tensor(
                    p + "attn_output_a.weight",
                    Type::BF16,
                    {kGroupIn, kOLora, kOGroups},
                    zero_bytes(Type::BF16, kGroupIn, kOLora, kOGroups));
                w.add_tensor(
                    p + "attn_output_b.weight",
                    Type::BF16,
                    {kOGroups * kOLora, kDim},
                    zero_bytes(Type::BF16, kOGroups * kOLora, kDim));
                if (l == 1) {
                    w.add_tensor(
                        p + "attn_compressor_norm.weight", Type::F32, {kHeadDim}, zero_bytes(Type::F32, kHeadDim));
                    w.add_tensor(
                        p + "attn_compressor_kv.weight",
                        Type::BF16,
                        {kDim, kHeadDim},
                        zero_bytes(Type::BF16, kDim, kHeadDim));
                    w.add_tensor(
                        p + "attn_compressor_gate.weight",
                        Type::BF16,
                        {kDim, kHeadDim},
                        zero_bytes(Type::BF16, kDim, kHeadDim));
                    w.add_tensor(
                        p + "indexer.attn_k.weight",
                        Type::BF16,
                        {kHeadDim, kIdxHeadDim},
                        zero_bytes(Type::BF16, kHeadDim, kIdxHeadDim));
                    w.add_tensor(
                        p + "indexer.k_norm.weight", Type::F32, {kIdxHeadDim}, zero_bytes(Type::F32, kIdxHeadDim));
                    w.add_tensor(
                        p + "indexer.attn_q_b.weight",
                        Type::BF16,
                        {kQLora, kIdxHeads * kIdxHeadDim},
                        zero_bytes(Type::BF16, kQLora, kIdxHeads * kIdxHeadDim));
                    w.add_tensor(
                        p + "indexer.proj.weight",
                        Type::BF16,
                        {kDim, kIdxHeads},
                        zero_bytes(Type::BF16, kDim, kIdxHeads));
                }
                w.add_tensor(
                    p + "hc_attn_fn.weight",
                    Type::F32,
                    {kHcMult * kDim, kHcMix},
                    zero_bytes(Type::F32, kHcMult * kDim, kHcMix));
                w.add_tensor(p + "hc_attn_base.weight", Type::F32, {kHcMix}, zero_bytes(Type::F32, kHcMix));
                w.add_tensor(p + "hc_attn_scale.weight", Type::F32, {3}, zero_bytes(Type::F32, 3));
                w.add_tensor(
                    p + "hc_ffn_fn.weight",
                    Type::F32,
                    {kHcMult * kDim, kHcMix},
                    zero_bytes(Type::F32, kHcMult * kDim, kHcMix));
                w.add_tensor(p + "hc_ffn_base.weight", Type::F32, {kHcMix}, zero_bytes(Type::F32, kHcMix));
                w.add_tensor(p + "hc_ffn_scale.weight", Type::F32, {3}, zero_bytes(Type::F32, 3));
                w.add_tensor(
                    p + "ffn_gate_inp.weight", Type::BF16, {kDim, kExperts}, zero_bytes(Type::BF16, kDim, kExperts));
                w.add_tensor(p + "exp_probs_b.bias", Type::F32, {kExperts}, zero_bytes(Type::F32, kExperts));
                w.add_tensor(
                    p + "ffn_gate_shexp.weight", Type::BF16, {kDim, kInter}, zero_bytes(Type::BF16, kDim, kInter));
                w.add_tensor(
                    p + "ffn_up_shexp.weight", Type::BF16, {kDim, kInter}, zero_bytes(Type::BF16, kDim, kInter));
                w.add_tensor(
                    p + "ffn_down_shexp.weight", Type::BF16, {kInter, kDim}, zero_bytes(Type::BF16, kInter, kDim));
                w.add_tensor(
                    p + "ffn_gate_exps.weight",
                    exp_type,
                    {kDim, kInter, kExperts},
                    zero_bytes(exp_type, kDim, kInter, kExperts));
                w.add_tensor(
                    p + "ffn_up_exps.weight",
                    exp_type,
                    {kDim, kInter, kExperts},
                    zero_bytes(exp_type, kDim, kInter, kExperts));
                w.add_tensor(
                    p + "ffn_down_exps.weight",
                    exp_type,
                    {kInter, kDim, kExperts},
                    zero_bytes(exp_type, kInter, kDim, kExperts));
            }
            if (with_embedded) {
                add_dspark_tensors(w, false, Type::BF16);
            }
            w.write(path);
        };

        const std::filesystem::path main_emb_path = tmp.path("main_emb.gguf");
        const std::filesystem::path main_no_emb_path = tmp.path("main_no_emb.gguf");
        const std::filesystem::path dspark_bf16_path = tmp.path("dspark_bf16.gguf");
        const std::filesystem::path dspark_q8_path = tmp.path("dspark_q8.gguf");
        write_main(main_emb_path, Type::MXFP4, true);
        write_main(main_no_emb_path, Type::Q8_0, false);
        {
            amiom::test::GgufWriter w;
            add_dspark_tensors(w, true, Type::BF16);
            w.write(dspark_bf16_path);
        }
        {
            amiom::test::GgufWriter w;
            add_dspark_tensors(w, true, Type::Q8_0);
            w.write(dspark_q8_path);
        }

        const amiom::GgufSet set_emb(main_emb_path);
        const amiom::GgufSet set_q8(main_no_emb_path);
        const amiom::gguf::Reader r_bf16(dspark_bf16_path);
        const amiom::gguf::Reader r_q8(dspark_q8_path);
        const amiom::models::deepseek::ModelArgs args =
            amiom::models::deepseek::ModelArgs::from_gguf(set_emb.metadata());

        DsparkGatingConfig cfg_off{.mode = DsparkMode::Off};
        DsparkGatingConfig cfg_emb{.mode = DsparkMode::Embedded};
        DsparkGatingConfig cfg_sa{.mode = DsparkMode::Standalone, .drafter_path = dspark_bf16_path.string()};

        const VramModel vm_off = estimate_vram_model(
            {.main_gguf = set_emb,
             .args = args,
             .dspark_cfg = cfg_off,
             .cards = 4,
             .total_kv_sets = 1,
             .context_length = 4096,
             .chunk_tokens = 256,
             .decode_max_rows = 48,
             .has_non_mxfp4_experts = false,
             .max_expert_slot_bytes = 65536});
        const VramModel vm_emb = estimate_vram_model(
            {.main_gguf = set_emb,
             .args = args,
             .dspark_cfg = cfg_emb,
             .cards = 4,
             .total_kv_sets = 1,
             .context_length = 4096,
             .chunk_tokens = 256,
             .decode_max_rows = 48,
             .has_non_mxfp4_experts = false,
             .max_expert_slot_bytes = 65536});
        const VramModel vm_emb_absent = estimate_vram_model(
            {.main_gguf = set_q8,
             .args = args,
             .dspark_cfg = cfg_emb,
             .cards = 4,
             .total_kv_sets = 1,
             .context_length = 4096,
             .chunk_tokens = 256,
             .decode_max_rows = 48,
             .has_non_mxfp4_experts = true,
             .max_expert_slot_bytes = 65536});
        const VramModel vm_sa_bf16 = estimate_vram_model(
            {.main_gguf = set_q8,
             .standalone_drafter = &r_bf16,
             .args = args,
             .dspark_cfg = cfg_sa,
             .cards = 4,
             .total_kv_sets = 1,
             .context_length = 4096,
             .chunk_tokens = 256,
             .decode_max_rows = 48,
             .has_non_mxfp4_experts = true,
             .max_expert_slot_bytes = 65536});
        const VramModel vm_sa_q8 = estimate_vram_model(
            {.main_gguf = set_q8,
             .standalone_drafter = &r_q8,
             .args = args,
             .dspark_cfg = cfg_sa,
             .cards = 4,
             .total_kv_sets = 1,
             .context_length = 4096,
             .chunk_tokens = 256,
             .decode_max_rows = 48,
             .has_non_mxfp4_experts = true,
             .max_expert_slot_bytes = 65536});

        CHECK(vm_off.card_usable == kR9700PhysicalVramBytes);
        CHECK(vm_off.runtime_per_card == kVramRuntimePerCardBytes);
        CHECK(vm_off.dense_shared > 0);
        CHECK(vm_off.active_kv > 0);
        CHECK(vm_off.drafter == 0);
        CHECK(vm_emb_absent.drafter == 0);
        CHECK(vm_emb.drafter > 0);
        CHECK(vm_emb.drafter == vm_sa_bf16.drafter);
        CHECK(vm_sa_q8.drafter > 0);
        CHECK(vm_sa_q8.drafter < vm_sa_bf16.drafter);
        CHECK(vm_sa_bf16.graphs_per_card >= vm_emb.graphs_per_card);
        CHECK_NOTHROW(split_vram({.model = vm_sa_bf16}));
    }

    TEST_CASE("apply_cache_budget: auto, narrowed 4-card 1214 ctx=131072, zero budget, and overflow safety") {
        const auto ceil_2m = [](std::uint64_t b) { return (b + kPage - 1) / kPage * kPage; };
        const VramModel vm_on = amiom::models::deepseek::vram_ledger();
        const VramLedger vram_on = split_vram({.model = vm_on});
        VramModel vm_off = vm_on;
        vm_off.drafter = 0;
        const VramLedger vram_off = split_vram({.model = vm_off});

        SUBCASE("auto (nullopt) leaves VramLedger unchanged") {
            const VramLedger eff = apply_cache_budget(vram_off, vm_off.cards, std::nullopt);
            CHECK(eff.usable == vram_off.usable);
            CHECK(eff.expert_cache == vram_off.expert_cache);
            CHECK(eff.card_expert_cache == vram_off.card_expert_cache);
            REQUIRE(eff.entries.size() == vram_off.entries.size());
            for (std::size_t i = 0; i < vram_off.entries.size(); ++i) {
                CHECK(eff.entries[i].name == vram_off.entries[i].name);
                CHECK(eff.entries[i].bytes == vram_off.entries[i].bytes);
                CHECK(eff.entries[i].kind == vram_off.entries[i].kind);
            }
        }

        SUBCASE(
            "narrowed cache.budget_mib on 4-card 1214 MXFP4 at ctx=131072 expands host_ledger for exclusive "
            "residency") {
            const std::uint64_t pinned_mib = vram_on.card_expert_cache >> 20;
            const VramLedger eff = apply_cache_budget(vram_off, vm_off.cards, pinned_mib);
            CHECK(eff.usable == vram_off.usable);
            CHECK(eff.entries.size() == vram_off.entries.size());
            CHECK(eff.card_expert_cache == pinned_mib * kMiB);
            CHECK(eff.expert_cache == 4 * pinned_mib * kMiB);
            CHECK(eff.expert_cache < vram_off.expert_cache);

            auto make_ctx131k = [&](std::uint64_t vram_ec) {
                LedgerInputs in = amd_host(kMxfp4Slot, kCap);
                in.sessions = 1;
                in.context_length = 131'072;
                in.prompt_cache_bytes = 0;
                in.cards = 4;
                in.register_with_hip = true;
                in.engram_heap_cache = true;
                in.routed_expert_bytes = kMxfp4Routed;
                in.vram_expert_cache = vram_ec;
                return in;
            };

            const auto zero_scratch = [](int) -> std::uint64_t { return 0; };

            // Sizing with effective budget expands host_ledger to cover displaced VRAM bytes.
            LedgerInputs in_eff = make_ctx131k(eff.expert_cache);
            const MemoryLedger swept_eff = resolve_sweep(std::nullopt, in_eff, zero_scratch, shipped(), true);
            in_eff.sweep_tokens = swept_eff.sweep_tokens;
            const auto [hl_eff, pc_eff] =
                resolve_prompt_cache(std::nullopt, in_eff, shipped(), swept_eff, vm_off.active_kv);
            const std::uint64_t want_host =
                ceil_2m((kMxfp4Routed - eff.expert_cache) + 17 * kMxfp4Slot + 4ULL * 40 * kMxfp4Slot + kGiB);
            CHECK(hl_eff.host.bytes == want_host);
            CHECK(pc_eff.bytes == 2 * vm_off.active_kv);
            CHECK_NOTHROW(check_exclusive_residency(eff, hl_eff, kMxfp4Routed));

            // An unexpanded host_ledger (sized with unoverridden vram_off.expert_cache) fails exclusive residency.
            LedgerInputs in_unexpanded = make_ctx131k(vram_off.expert_cache);
            const MemoryLedger swept_unexpanded =
                resolve_sweep(std::nullopt, in_unexpanded, zero_scratch, shipped(), true);
            in_unexpanded.sweep_tokens = swept_unexpanded.sweep_tokens;
            const auto [hl_unexpanded, pc_unexpanded] =
                resolve_prompt_cache(std::nullopt, in_unexpanded, shipped(), swept_unexpanded, vm_off.active_kv);
            (void)pc_unexpanded;
            CHECK(hl_unexpanded.host.bytes < hl_eff.host.bytes);
            CHECK_THROWS_AS(check_exclusive_residency(eff, hl_unexpanded, kMxfp4Routed), LedgerFailure);
        }

        SUBCASE(
            "cache.budget_mib=0 on 4-card 1214 at 208 GiB cap fails exclusive residency reporting 0 B Expert Cache") {
            const VramLedger eff = apply_cache_budget(vram_off, vm_off.cards, 0);
            CHECK(eff.card_expert_cache == 0);
            CHECK(eff.expert_cache == 0);
            LedgerInputs in = amd_host(kMxfp4Slot, kCap);
            in.sessions = 1;
            in.context_length = 131'072;
            in.prompt_cache_bytes = 0;
            in.cards = 4;
            in.register_with_hip = true;
            in.engram_heap_cache = true;
            in.routed_expert_bytes = kMxfp4Routed;
            in.vram_expert_cache = eff.expert_cache;
            const MemoryLedger hl = split_memory(in, shipped());
            try {
                check_exclusive_residency(eff, hl, kMxfp4Routed);
                FAIL("expected LedgerFailure for cache.budget_mib=0 on 4-card 1214");
            } catch (const LedgerFailure& f) {
                const std::string s = f.what();
                CHECK(s.find("Expert Cache's 0 B") != std::string::npos);
                CHECK(s.find("exclusive residency") != std::string::npos);
            }
        }

        SUBCASE("cards == 0 and large cache.budget_mib saturate without overflow") {
            const VramLedger zero_cards = apply_cache_budget(vram_off, 0, 1024);
            CHECK(zero_cards.expert_cache == 0);
            CHECK(zero_cards.card_expert_cache == 0);

            constexpr std::uint64_t kHugeMiB = std::numeric_limits<std::uint64_t>::max();
            const VramLedger huge = apply_cache_budget(vram_off, 4, kHugeMiB);
            CHECK(huge.card_expert_cache == std::numeric_limits<std::uint64_t>::max());
            CHECK(huge.expert_cache == std::numeric_limits<std::uint64_t>::max());

            // check_exclusive_residency must not wrap uint64_t when expert_cache is UINT64_MAX.
            const MemoryLedger hl = split_memory(amd_host(kMxfp4Slot, kCap), shipped());
            CHECK_NOTHROW(check_exclusive_residency(huge, hl, kMxfp4Routed));
        }
    }

    TEST_CASE("resolve_sweep skips SSD sweep when exclusive VRAM + Host Cache holds all routed experts") {
        LedgerInputs in = amd_host(kMxfp4Slot);
        in.context_length = 1'048'576;
        in.routed_expert_bytes = kMxfp4Routed;
        in.vram_expert_cache = 87 * kGiB;
        in.prompt_cache_bytes = 0;
        const MemoryLedger l = resolve_sweep(
            std::nullopt,
            in,
            [](int rows) { return static_cast<std::uint64_t>(rows) * 40'000; },
            shipped(),
            /*sweeps_run=*/true);
        CHECK(l.sweep_tokens == in.chunk_tokens);
        CHECK(by_name(l.entries).at("prefill_sweep") == 0);
    }

    TEST_CASE("split_memory ceiling leaves room for per-layer VRAM promotion spares (zero offline experts)") {
        LedgerInputs in = amd_host(kMxfp4Slot, 218'000ULL * kMiB);
        in.cards = 4;
        in.register_with_hip = true;
        in.routed_expert_bytes = kMxfp4Routed;
        in.vram_expert_cache = 83'500'204'032ULL;  // 4x1M VRAM expert cache (4,440 slots - 160 spares = 4,280 hot)
        in.prompt_cache_bytes = 0;
        const MemoryLedger l = split_memory(in, shipped());
        REQUIRE(l.host.classes.size() == 1);
        const std::uint64_t host_usable = l.host.classes[0].slots - l.host.classes[0].reserve_floor;
        const std::uint64_t vram_total_slots = in.vram_expert_cache / kMxfp4Slot;
        const std::uint64_t vram_spares = std::uint64_t{in.cards} * in.layers;
        const std::uint64_t vram_hot_slots = vram_total_slots - vram_spares;
        CHECK(vram_hot_slots + host_usable >= kExperts);
    }

    TEST_CASE("plan_exclusive_ledgers: 4x1M/8x500K/16x250K auto-defaults and default-only drafter fallback") {
        // Full 1214 ModelArgs for 4-card VRAM estimation.
        amiom::models::deepseek::ModelArgs a1214{};
        a1214.dim = 5120;
        a1214.n_layers = 40;
        a1214.n_heads = 64;
        a1214.head_dim = 512;
        a1214.q_lora_rank = 1536;
        a1214.o_groups = 16;
        a1214.o_lora_rank = 256;
        a1214.window_size = 128;
        a1214.index_head_dim = 128;
        a1214.index_topk = 2048;
        a1214.candidate_block_size = 128;
        a1214.candidate_topk_blocks = 64;
        a1214.n_routed_experts = 384;
        a1214.n_activated_experts = 6;
        a1214.moe_inter_dim = 2304;
        a1214.vocab_size = 129280;
        a1214.hc_mult = 4;
        a1214.rope_head_dim = 64;
        a1214.engram_layer_ids = {1, 15};
        a1214.compress_ratios.assign(40, 0);
        for (int l = 1; l < 28; ++l) {
            a1214.compress_ratios[static_cast<std::size_t>(l)] = 2;
        }
        for (int l = 28; l < 40; ++l) {
            a1214.compress_ratios[static_cast<std::size_t>(l)] = 1;
        }
        a1214.kv_source_layers = {1, 10, 19, 28};
        a1214.index_source_layers = {1, 10, 19, 28};

        // gpu3/gpu4 idle limits: MemTotal=247 GiB, MemAvailable=240 GiB, CmaFree=26 GiB, RLIMIT_MEMLOCK=208 GiB.
        const MemoryLimits limits{
            .rlimit_memlock_soft = 208 * kGiB, .mem_available = 240 * kGiB, .cma_free = 26 * kGiB};
        const auto [auto_cap, auto_src] = resolve_cap(std::nullopt, limits);
        const std::uint64_t non_cma_budget = resolve_non_cma_limit(limits);

        auto make_plan_inputs = [&](int sessions,
                                    std::int64_t ctx,
                                    std::uint64_t slot,
                                    std::uint64_t routed,
                                    bool has_non_mxfp4,
                                    bool drafter_is_default) {
            VramModel vm_on = amiom::models::deepseek::vram_ledger();
            // Account for RoPE table growth at 250K/500K/1M context (~512 MiB/card at 1M, proportional to ctx).
            const std::uint64_t extra_rope = ctx > 131'072 ? 4ULL * static_cast<std::uint64_t>(ctx - 131'072) * 512 : 0;
            vm_on.dense_shared += extra_rope;
            vm_on.active_kv = estimate_active_kv_vram_bytes(a1214, 4, sessions, ctx, 2048, true);
            vm_on.graphs_per_card =
                estimate_graphs_per_card_bytes(a1214, 4, ctx, sessions, 2048, 48, has_non_mxfp4, slot, true, 6144);
            VramModel vm_off = vm_on;
            vm_off.drafter = 0;

            LedgerInputs lin = amd_host(slot, auto_cap);
            lin.cap_source = auto_src;
            lin.sessions = sessions;
            lin.context_length = ctx;
            lin.prompt_cache_bytes = 0;
            lin.cards = 4;
            lin.register_with_hip = true;
            lin.engram_heap_cache = true;
            lin.rlimit_memlock_soft = limits.rlimit_memlock_soft;
            lin.non_cma_budget = non_cma_budget;

            ExclusiveLedgerPlanInputs pin;
            pin.vram_model = vm_on;
            if (drafter_is_default) {
                pin.vram_model_drafter_off = vm_off;
            }
            pin.host_inputs = std::move(lin);
            pin.prompt_cache_enabled = true;
            pin.check_exclusive = true;
            pin.routed_expert_bytes = routed;
            pin.drafter_is_default = drafter_is_default;
            return pin;
        };

        const std::uint64_t mxfp4_spares =
            vram_promotion_spare_bytes(4, 40, std::vector<std::uint64_t>(kExperts, kMxfp4Slot));
        const std::uint64_t iq3_spares =
            vram_promotion_spare_bytes(4, 40, std::vector<std::uint64_t>(kExperts, kIq3Slot));

        struct Envelope {
            const char* name;
            int sessions;
            std::int64_t ctx;
        };
        for (const Envelope& env :
             {Envelope{"4x1m", 4, 1'048'576}, Envelope{"8x500k", 8, 524'288}, Envelope{"16x250k", 16, 262'144}}) {
            CAPTURE(env.name);
            // Default drafter=embedded auto-disables with diagnostic notice and satisfies exclusive residency.
            const ExclusiveLedgerPlan plan = plan_exclusive_ledgers(
                make_plan_inputs(env.sessions, env.ctx, kMxfp4Slot, kMxfp4Routed, false, true), shipped());
            CHECK(plan.drafter_auto_disabled);
            CHECK_FALSE(plan.drafter_notice.empty());
            CHECK(by_name(plan.vram.entries).at("drafter") == 0);
            CHECK_NOTHROW(check_exclusive_residency(plan.vram, plan.host, kMxfp4Routed, mxfp4_spares));
            REQUIRE(plan.host.host.classes.size() == 1);
            const std::uint64_t vram_hot_slots = (plan.vram.expert_cache / kMxfp4Slot) - (4ULL * 40);
            const std::uint64_t host_usable = plan.host.host.classes[0].slots - plan.host.host.classes[0].reserve_floor;
            CHECK(vram_hot_slots + host_usable >= kExperts);
            CHECK(plan.host.region <= limits.rlimit_memlock_soft);
            const auto hm = by_name(plan.host.entries);
            const std::uint64_t non_cma_used = plan.host.host.bytes + hm.at("kfd_svm_dma_tables") +
                                               hm.at("page_tables") + hm.at("rocm_runtime_sysmem") +
                                               hm.at("page_cache_slab");
            CHECK(limits.mem_available - limits.cma_free - non_cma_used >= 16 * kGiB);

            // Explicit --drafter embedded fails fast with actionable LedgerFailure and populated VRAM ledger.
            try {
                (void)plan_exclusive_ledgers(
                    make_plan_inputs(env.sessions, env.ctx, kMxfp4Slot, kMxfp4Routed, false, false), shipped());
                FAIL("expected LedgerFailure for explicit --drafter embedded");
            } catch (const LedgerFailure& f) {
                const std::string s = f.what();
                CHECK(s.find("exclusive residency") != std::string::npos);
                CHECK(s.find("--drafter off") != std::string::npos);
                const std::size_t first_cap = s.find("memory.cap_mib");
                CHECK(first_cap != std::string::npos);
                CHECK(s.find("memory.cap_mib", first_cap + 1) == std::string::npos);
                CHECK_FALSE(f.vram.entries.empty());
                CHECK(f.vram.usable > 0);
                CHECK(f.vram.expert_cache > 0);
                CHECK(by_name(f.vram.entries).at("drafter") > 0);
            }
        }

        // Low host RAM failing split_memory after split_vram succeeds still attaches populated VRAM ledger.
        {
            ExclusiveLedgerPlanInputs low_ram = make_plan_inputs(4, 1'048'576, kMxfp4Slot, kMxfp4Routed, false, false);
            low_ram.host_inputs.cap = 1 * kGiB;
            try {
                (void)plan_exclusive_ledgers(low_ram, shipped());
                FAIL("expected LedgerFailure for low host cap");
            } catch (const LedgerFailure& f) {
                CHECK_FALSE(f.ledger.entries.empty());
                CHECK_FALSE(f.vram.entries.empty());
                CHECK(f.vram.usable > 0);
                const std::string s = f.what();
                CHECK(s.find("--drafter off") != std::string::npos);
                const std::size_t first_cap = s.find("memory.cap_mib");
                CHECK(first_cap != std::string::npos);
                CHECK(s.find("memory.cap_mib", first_cap + 1) == std::string::npos);
            }
        }

        // 1x131K MXFP4 and 4x1M UD-IQ3_XXS both keep default drafter=embedded enabled.
        const ExclusiveLedgerPlan p_1x131k =
            plan_exclusive_ledgers(make_plan_inputs(1, 131'072, kMxfp4Slot, kMxfp4Routed, false, true), shipped());
        CHECK_FALSE(p_1x131k.drafter_auto_disabled);
        CHECK(p_1x131k.drafter_notice.empty());
        CHECK(by_name(p_1x131k.vram.entries).at("drafter") > 0);
        CHECK_NOTHROW(check_exclusive_residency(p_1x131k.vram, p_1x131k.host, kMxfp4Routed, mxfp4_spares));

        const ExclusiveLedgerPlan p_iq3 =
            plan_exclusive_ledgers(make_plan_inputs(4, 1'048'576, kIq3Slot, kIq3Routed, true, true), shipped());
        CHECK_FALSE(p_iq3.drafter_auto_disabled);
        CHECK(by_name(p_iq3.vram.entries).at("drafter") > 0);
        CHECK_NOTHROW(check_exclusive_residency(p_iq3.vram, p_iq3.host, kIq3Routed, iq3_spares));

        // Non-quiet host boundary cases (MemAvailable ≈ 229-232 GiB): raw VRAM + host fits, but subtracting
        // 4 * 40 * kMxfp4Slot VRAM promotion spares either fails check_exclusive_residency, triggers default-only
        // drafter auto-disable, or causes resolve_prompt_cache("auto") to shed prompt_cache_host to 0 B.
        auto with_limits = [&](ExclusiveLedgerPlanInputs pin, const MemoryLimits& lim) {
            const auto [c, s] = resolve_cap(std::nullopt, lim);
            pin.host_inputs.cap = c;
            pin.host_inputs.cap_source = s;
            pin.host_inputs.rlimit_memlock_soft = lim.rlimit_memlock_soft;
            pin.host_inputs.non_cma_budget = resolve_non_cma_limit(lim);
            return pin;
        };

        SUBCASE("non-quiet 16x250k (MemAvailable=231 GiB, CmaFree=23 GiB): spares push effective residency short") {
            const MemoryLimits tight{
                .rlimit_memlock_soft = 208 * kGiB, .mem_available = 231 * kGiB, .cma_free = 23 * kGiB};
            ExclusiveLedgerPlanInputs pin =
                with_limits(make_plan_inputs(16, 262'144, kMxfp4Slot, kMxfp4Routed, false, false), tight);
            pin.vram_model.drafter = 0;  // drafter already off; mirrors live gpu3 16x250k observation
            const VramLedger vram = split_vram({.model = pin.vram_model});
            LedgerInputs lin = pin.host_inputs;
            lin.routed_expert_bytes = kMxfp4Routed;
            lin.vram_expert_cache = vram.expert_cache;
            const MemoryLedger host = split_memory(lin, shipped());

            // Raw check would have passed, hiding offline experts; spare-adjusted check fails fast.
            REQUIRE_NOTHROW(check_exclusive_residency(vram, host, kMxfp4Routed));
            try {
                check_exclusive_residency(vram, host, kMxfp4Routed, mxfp4_spares);
                FAIL("expected LedgerFailure when VRAM promotion spares leave effective capacity below routed");
            } catch (const LedgerFailure& f) {
                const std::string s = f.what();
                CHECK(s.find("VRAM promotion spares") != std::string::npos);
                CHECK(s.find("exclusive residency") != std::string::npos);
            }
            CHECK_THROWS_AS((void)plan_exclusive_ledgers(pin, shipped()), LedgerFailure);
        }

        SUBCASE("1x131k (MemAvailable=229 GiB, CmaFree=26 GiB): spares trigger default-only drafter auto-disable") {
            const MemoryLimits tight{
                .rlimit_memlock_soft = 208 * kGiB, .mem_available = 229 * kGiB, .cma_free = 26 * kGiB};
            const ExclusiveLedgerPlanInputs pin_default =
                with_limits(make_plan_inputs(1, 131'072, kMxfp4Slot, kMxfp4Routed, false, true), tight);
            const VramLedger vram_on = split_vram({.model = pin_default.vram_model});
            LedgerInputs lin_on = pin_default.host_inputs;
            lin_on.routed_expert_bytes = kMxfp4Routed;
            lin_on.vram_expert_cache = vram_on.expert_cache;
            const MemoryLedger host_on = split_memory(lin_on, shipped());
            REQUIRE_NOTHROW(check_exclusive_residency(vram_on, host_on, kMxfp4Routed));
            REQUIRE_THROWS_AS(check_exclusive_residency(vram_on, host_on, kMxfp4Routed, mxfp4_spares), LedgerFailure);

            const ExclusiveLedgerPlan plan = plan_exclusive_ledgers(pin_default, shipped());
            CHECK(plan.drafter_auto_disabled);
            CHECK_FALSE(plan.drafter_notice.empty());
            CHECK(by_name(plan.vram.entries).at("drafter") == 0);
            CHECK_NOTHROW(check_exclusive_residency(plan.vram, plan.host, kMxfp4Routed, mxfp4_spares));

            const ExclusiveLedgerPlanInputs pin_explicit =
                with_limits(make_plan_inputs(1, 131'072, kMxfp4Slot, kMxfp4Routed, false, false), tight);
            try {
                (void)plan_exclusive_ledgers(pin_explicit, shipped());
                FAIL("expected LedgerFailure for explicit --drafter embedded");
            } catch (const LedgerFailure& f) {
                const std::string s = f.what();
                CHECK(s.find("VRAM promotion spares") != std::string::npos);
                CHECK(s.find("--drafter off") != std::string::npos);
            }
        }

        SUBCASE("16x250k (MemAvailable=230 GiB, CmaFree=16 GiB): auto prompt cache sheds to 0 B for spares") {
            const MemoryLimits tight{
                .rlimit_memlock_soft = 208 * kGiB, .mem_available = 230 * kGiB, .cma_free = 16 * kGiB};
            const ExclusiveLedgerPlanInputs pin =
                with_limits(make_plan_inputs(16, 262'144, kMxfp4Slot, kMxfp4Routed, false, true), tight);
            const ExclusiveLedgerPlan plan = plan_exclusive_ledgers(pin, shipped());
            CHECK(plan.drafter_auto_disabled);
            CHECK(plan.prompt_cache.bytes == 0);
            CHECK_FALSE(by_name(plan.host.entries).contains("prompt_cache_host"));
            CHECK_NOTHROW(check_exclusive_residency(plan.vram, plan.host, kMxfp4Routed, mxfp4_spares));
            REQUIRE(plan.host.host.classes.size() == 1);
            const std::uint64_t vram_hot_slots = (plan.vram.expert_cache / kMxfp4Slot) - (4ULL * 40);
            const std::uint64_t host_usable = plan.host.host.classes[0].slots - plan.host.host.classes[0].reserve_floor;
            CHECK(vram_hot_slots + host_usable >= kExperts);

            // Confirm keeping a 1 GiB prompt cache would pass raw residency but violate effective residency.
            LedgerInputs with_1g_in = pin.host_inputs;
            with_1g_in.routed_expert_bytes = kMxfp4Routed;
            with_1g_in.vram_expert_cache = plan.vram.expert_cache;
            with_1g_in.prompt_cache_bytes = kGiB;
            const MemoryLedger with_1g = split_memory(with_1g_in, shipped());
            CHECK_NOTHROW(check_exclusive_residency(plan.vram, with_1g, kMxfp4Routed));
            CHECK_THROWS_AS(check_exclusive_residency(plan.vram, with_1g, kMxfp4Routed, mxfp4_spares), LedgerFailure);
        }
    }
}
