// SPDX-License-Identifier: Apache-2.0
//
// The host memory ledger (docs/architecture.md § 10.8). The Model's measured constants come in LedgerInputs::model
// (DeepSeek's in src/models/deepseek/model.cpp); the others' sources are
// .cswd/issues/005-SSD-STREAMING/RSS-BASELINE/findings.md § Ledger table (not committed).

#include "memory_ledger.hpp"

#include <sys/resource.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

#include "amiom/placement/usage_profile.hpp"

namespace amiom::engine {

namespace {

// § Ledger table, "auto"'s sweep (decision 25): the Acceptance cell's prompt.
constexpr int kAutoSweep = 32'768;
// "Per-Session host state": ≈ 470 kB per Session (its per-token bytes are the Model's).
constexpr std::uint64_t kSessionBytes = 470'000;
// The ROCm/HIP runtime's host allowances: pinned sysmem (hipHostMalloc staging, KFD queues) and the mapped libraries
// (libamdhip64, rocBLAS/hipBLASLt code objects). Measured rows belong to SERVING-AND-EVAL.
constexpr std::uint64_t kRocmRuntimeSysmem = 1ULL << 30;
constexpr std::uint64_t kRocmRuntimeLibraries = 81'000'000;
// "Kernel: slab for page cache": 0.16 GB at a 1 GB Engram allowance (A2's cgroup kernel memory).
constexpr std::uint64_t kPageCacheSlab = 160'000'000;
// "glibc malloc arena slack": the margin (an estimate; 0.08 GB measured locked, up to 0.62 GB).
constexpr std::uint64_t kMallocSlack = 550'000'000;
// "Host Cache metadata": ≤ 64 B per (layer, expert) (design estimate).
constexpr std::uint64_t kMetadataPerExpert = 64;
constexpr std::uint64_t kGiB = 1ULL << 30;

std::string bytes_text(std::uint64_t b) { return std::to_string(b) + " B"; }

}  // namespace

std::uint64_t thp_cap_for(std::uint64_t host_bytes) {
    const std::uint64_t pages = (host_bytes + kThpPage - 1) / kThpPage * kThpPage;
    return pages + (pages + kThpPageTableUnits - 1) / kThpPageTableUnits;
}

const char* prompt_cache_source_name(PromptCacheSource s) {
    switch (s) {
        case PromptCacheSource::set: return "set";
        case PromptCacheSource::slack: return "slack";
        case PromptCacheSource::host_cache: return "host_cache";
    }
    return "?";
}

const char* cap_source_name(CapSource s) {
    switch (s) {
        case CapSource::rlimit_memlock: return "rlimit_memlock";
        case CapSource::mem_available: return "mem_available";
        case CapSource::set: return "set";
    }
    return "?";
}

MemoryLimits parse_meminfo_limits(std::istream& f) {
    MemoryLimits out{};
    bool have_available = false;
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            std::istringstream in(line.substr(13));
            std::uint64_t kb = 0;
            if (in >> kb) {
                out.mem_available = kb * 1024;
                have_available = true;
            }
        } else if (line.rfind("CmaFree:", 0) == 0) {
            std::istringstream in(line.substr(8));
            std::uint64_t kb = 0;
            if (in >> kb) {
                out.cma_free = kb * 1024;
            }
        }
    }
    if (!have_available) {
        throw std::runtime_error("cannot read MemAvailable from /proc/meminfo");
    }
    return out;
}

MemoryLimits read_memory_limits() {
    rlimit rl{};
    if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0) {
        throw std::runtime_error("getrlimit(RLIMIT_MEMLOCK) failed");
    }
    std::ifstream f("/proc/meminfo");
    MemoryLimits out = parse_meminfo_limits(f);
    out.rlimit_memlock_soft =
        rl.rlim_cur == RLIM_INFINITY ? std::numeric_limits<std::uint64_t>::max() : std::uint64_t{rl.rlim_cur};
    return out;
}

std::pair<std::uint64_t, CapSource> resolve_cap(std::optional<std::uint64_t> cap_mib, const MemoryLimits& limits) {
    if (cap_mib) {
        return {*cap_mib << 20, CapSource::set};
    }
    constexpr std::uint64_t kTotalOsReserve = 24 * kGiB;
    const std::uint64_t available = limits.mem_available > kTotalOsReserve ? limits.mem_available - kTotalOsReserve : 0;
    return {available, CapSource::mem_available};
}

std::uint64_t resolve_non_cma_limit(const MemoryLimits& limits) {
    constexpr std::uint64_t kNonCmaOsReserve = 16 * kGiB;
    const std::uint64_t reserve = limits.cma_free <= std::numeric_limits<std::uint64_t>::max() - kNonCmaOsReserve
                                      ? limits.cma_free + kNonCmaOsReserve
                                      : std::numeric_limits<std::uint64_t>::max();
    return limits.mem_available > reserve ? limits.mem_available - reserve : 0;
}

std::uint64_t MemoryLedger::anonymous() const {
    std::uint64_t sum = region;
    for (const LedgerEntry& e : entries) {
        sum += e.kind == "anonymous" ? e.bytes : 0;
    }
    return sum;
}

nlohmann::json MemoryLedger::event() const {
    nlohmann::json entries_json = nlohmann::json::array();
    for (const LedgerEntry& e : entries) {
        entries_json.push_back({{"name", e.name}, {"bytes", e.bytes}, {"kind", e.kind}});
    }
    nlohmann::json classes = nlohmann::json::array();
    for (const placement::HostClass& c : host.classes) {
        classes.push_back({{"slot_bytes", c.slot_bytes}, {"slots", c.slots}, {"reserve_floor", c.reserve_floor}});
    }
    return {
        {"cap", cap},
        {"cap_source", cap_source_name(cap_source)},
        {"entries", std::move(entries_json)},
        {"host_cache", {{"bytes", host.bytes}, {"region", region}, {"classes", std::move(classes)}}},
        {"anonymous", anonymous()},
        {"sweep_tokens", sweep_tokens}};
}

MemoryLedger split_memory(const LedgerInputs& in, const placement::UsageProfile& profile) {
    MemoryLedger l;
    l.cap = in.cap;
    l.cap_source = in.cap_source;
    const auto S = static_cast<std::uint64_t>(in.sessions);
    const auto C = static_cast<std::uint64_t>(in.context_length);
    const auto R = static_cast<std::uint64_t>(in.chunk_tokens);
    const auto sweep = static_cast<std::uint64_t>(std::max(in.sweep_tokens, 0));
    l.sweep_tokens = std::max(in.sweep_tokens, in.chunk_tokens);
    l.entries = {
        {"engram_allowance", in.model.engram_allowance, in.engram_heap_cache ? "anonymous" : "page_cache"},
        {"fixed_buffers", in.model.fixed_buffers, "anonymous"},
        {"prefill_window", in.model.prefill_per_row * R, "anonymous"},
        {"prefill_sweep", sweep > R ? (sweep - R) * (in.model.sweep_per_row + in.sweep_row_scratch) : 0, "anonymous"},
        {"promotion_staging", in.promotion_staging_bytes, "anonymous"},
        {"startup_transient", 0, "anonymous"},  // freed before the Host Cache region is mapped (§ 10.3 decision 7)
        {"session_state", kSessionBytes * S + in.model.session_token_bytes * S * C, "anonymous"},
        {"prompt_cache_host", in.prompt_cache_bytes, "anonymous"},
        {"rocm_runtime_sysmem", kRocmRuntimeSysmem, "hugetlb"},
        {"rocm_runtime_libraries", kRocmRuntimeLibraries, "page_cache"},
        {"page_tables", 0, "kernel"},
        {"kfd_svm_dma_tables", 0, "kernel"},
        {"page_cache_slab", kPageCacheSlab, "kernel"},
        {"malloc_slack", kMallocSlack, "anonymous"},
        {"host_cache_metadata", std::uint64_t{in.layers} * in.experts * kMetadataPerExpert, "anonymous"},
        {"host_form_scratch", in.host_form_scratch, "anonymous"},
    };
    if (in.prompt_cache_bytes == 0) {
        std::erase_if(l.entries, [](const LedgerEntry& e) { return e.name == "prompt_cache_host"; });
    }
    std::uint64_t others = 0;
    for (const LedgerEntry& e : l.entries) {
        others += e.bytes;
    }
    const std::string head = "memory: cap " + bytes_text(in.cap) + " (" + cap_source_name(in.cap_source) + "): ";
    const std::string remedy = "; raise memory.cap_mib or RLIMIT_MEMLOCK";
    if (others > in.cap) {
        throw LedgerFailure(
            head + "the entries but the Host Cache need " + bytes_text(others) + ", more than the cap" + remedy, l);
    }
    std::vector<std::uint64_t> sizes(in.slot_bytes.begin(), in.slot_bytes.end());
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    std::uint64_t floors = 0;
    for (const std::uint64_t b : sizes) {
        floors += std::uint64_t{in.reserve_floor} * b;
    }
    // The Host Cache is THP-backed (MADV_HUGEPAGE + MADV_COLLAPSE, THP-HOST-CACHE): its page tables take 8 B per
    // 2 MiB huge page (1/262,144), and when registered with HIP each card's KFD/SVM DMA tables take host_bytes / 256.
    const std::uint64_t rest = in.cap - others;
    const std::uint64_t kfd_num = (in.register_with_hip && in.cards > 0) ? std::uint64_t{in.cards} : 0;
    const std::uint64_t denom = kThpPageTableUnits + 1 + kfd_num * (kThpPageTableUnits / 256);
    std::uint64_t host = static_cast<std::uint64_t>(
        (static_cast<unsigned __int128>(rest) * kThpPageTableUnits / denom) / kThpPage * kThpPage);
    bool capped = false;
    if (in.register_with_hip && in.rlimit_memlock_soft < std::numeric_limits<std::uint64_t>::max()) {
        const std::uint64_t memlock_host = in.rlimit_memlock_soft / kThpPage * kThpPage;
        if (host > memlock_host) {
            host = memlock_host;
            capped = true;
        }
    }
    if (in.non_cma_budget < std::numeric_limits<std::uint64_t>::max()) {
        const std::uint64_t non_cma_fixed = kRocmRuntimeSysmem + kPageCacheSlab;
        const std::uint64_t non_cma_rest = in.non_cma_budget > non_cma_fixed ? in.non_cma_budget - non_cma_fixed : 0;
        const std::uint64_t non_cma_host = static_cast<std::uint64_t>(
            (static_cast<unsigned __int128>(non_cma_rest) * kThpPageTableUnits / denom) / kThpPage * kThpPage);
        if (host > non_cma_host) {
            host = non_cma_host;
            capped = true;
        }
    }
    if (in.routed_expert_bytes > 0) {
        const std::uint64_t needed =
            in.routed_expert_bytes > in.vram_expert_cache ? in.routed_expert_bytes - in.vram_expert_cache : 0;
        const std::uint64_t spare_bytes = vram_promotion_spare_bytes(in.cards, in.layers, in.slot_bytes);
        // Account for per-layer per-card VRAM promotion spares (keep_spare = true) plus striping slack.
        const std::uint64_t spare_with_slack = spare_bytes <= std::numeric_limits<std::uint64_t>::max() - kGiB
                                                   ? spare_bytes + kGiB
                                                   : std::numeric_limits<std::uint64_t>::max();
        const std::uint64_t spare_slack = std::max<std::uint64_t>(2 * kGiB, spare_with_slack);
        const std::uint64_t raw_ceiling = needed + floors + spare_slack;
        const std::uint64_t ceiling = (raw_ceiling + kThpPage - 1) / kThpPage * kThpPage;
        if (host > ceiling) {
            host = ceiling;
            capped = true;
        }
    }
    auto page_tables =
        std::find_if(l.entries.begin(), l.entries.end(), [](const LedgerEntry& e) { return e.name == "page_tables"; });
    auto kfd_dma = std::find_if(
        l.entries.begin(), l.entries.end(), [](const LedgerEntry& e) { return e.name == "kfd_svm_dma_tables"; });
    kfd_dma->bytes = host * kfd_num / 256;
    page_tables->bytes = capped ? host / kThpPageTableUnits : (rest - host - kfd_dma->bytes);
    l.host.bytes = host;
    if (in.slot_bytes.empty()) {
        return l;
    }
    if (host < floors) {
        const std::uint64_t floor_pages = (floors + kThpPage - 1) / kThpPage * kThpPage;
        const std::uint64_t needed_cap = others + thp_cap_for(floors) + floor_pages * kfd_num / 256;
        throw LedgerFailure(
            head + "the Host Cache of " + bytes_text(host) + " is below the reserve floors' " + bytes_text(floors) +
                " (" + std::to_string(in.reserve_floor) + " slots of each of " + std::to_string(sizes.size()) +
                " classes); the other entries take " + bytes_text(others + page_tables->bytes + kfd_dma->bytes) +
                ", so the cap needs " + bytes_text(needed_cap) + remedy,
            l);
    }
    l.host = placement::host_classes(host, in.slot_bytes, in.reserve_floor, profile);
    l.host.copies_feed_promotions = in.copies_feed_promotions;
    for (const placement::HostClass& c : l.host.classes) {
        l.region += std::uint64_t{c.slots} * c.slot_bytes;
    }
    return l;
}

VramLedger split_vram(const VramLedgerInputs& in) {
    const VramModel& m = in.model;
    VramLedger l;
    l.usable = std::uint64_t{m.cards} * m.card_usable;
    l.entries = {
        {"dense_shared", m.dense_shared, "vram"},
        {"drafter", m.drafter, "vram"},
        {"active_kv", m.active_kv, "vram"},
        {"graphs_prefill_staging", std::uint64_t{m.cards} * m.graphs_per_card, "vram"},
        {"runtime", std::uint64_t{m.cards} * m.runtime_per_card, "vram"},
    };
    std::uint64_t fixed = 0;
    for (const LedgerEntry& e : l.entries) {
        fixed += e.bytes;
    }
    const std::string head = "memory: vram " + bytes_text(l.usable) + " (" + std::to_string(m.cards) + " cards): ";
    if (fixed > l.usable) {
        throw LedgerFailure(
            head + "dense, Drafter, active KV, graphs and runtime need " + bytes_text(fixed) + ", more than the VRAM",
            MemoryLedger{});
    }
    l.expert_cache = l.usable - fixed;
    l.card_expert_cache = m.cards == 0 ? 0 : l.expert_cache / m.cards;
    if (l.expert_cache < in.floor_bytes) {
        throw LedgerFailure(
            head + "the Expert Cache of " + bytes_text(l.expert_cache) + " is below its per-layer floors' " +
                bytes_text(in.floor_bytes) + " (picks, spares and the massive pins); the fixed rows take " +
                bytes_text(fixed),
            MemoryLedger{});
    }
    return l;
}

VramLedger apply_cache_budget(
    const VramLedger& vram, std::uint32_t cards, std::optional<std::uint64_t> cache_budget_mib) {
    if (!cache_budget_mib) {
        return vram;
    }
    VramLedger out = vram;
    if (cards == 0) {
        out.card_expert_cache = 0;
        out.expert_cache = 0;
        return out;
    }
    constexpr std::uint64_t kMaxMiB = std::numeric_limits<std::uint64_t>::max() >> 20;
    const std::uint64_t card_bytes =
        *cache_budget_mib > kMaxMiB ? std::numeric_limits<std::uint64_t>::max() : (*cache_budget_mib << 20);
    const unsigned __int128 total = static_cast<unsigned __int128>(card_bytes) * cards;
    out.card_expert_cache = card_bytes;
    out.expert_cache = total > std::numeric_limits<std::uint64_t>::max() ? std::numeric_limits<std::uint64_t>::max()
                                                                         : static_cast<std::uint64_t>(total);
    return out;
}

namespace {

std::uint64_t resident_host_bytes(const MemoryLedger& host) {
    // The reserve-floor slots never hold a resident Host Variant (the Fill stops each class at slots − reserve_floor).
    std::uint64_t host_bytes = host.host.classes.empty() ? host.host.bytes : 0;
    for (const placement::HostClass& c : host.host.classes) {
        host_bytes += std::uint64_t{c.slots - std::min(c.slots, c.reserve_floor)} * c.slot_bytes;
    }
    return host_bytes;
}

std::uint64_t effective_vram_expert_cache(std::uint64_t vram_expert_cache, std::uint64_t spare_bytes) {
    return vram_expert_cache > spare_bytes ? vram_expert_cache - spare_bytes : 0;
}

}  // namespace

std::uint64_t vram_promotion_spare_bytes(
    std::uint32_t cards, std::uint16_t layers, const std::vector<std::uint64_t>& slot_bytes) {
    if (cards == 0 || layers == 0 || slot_bytes.empty()) {
        return 0;
    }
    const std::uint64_t max_slot = *std::max_element(slot_bytes.begin(), slot_bytes.end());
    const unsigned __int128 total = static_cast<unsigned __int128>(cards) * layers * max_slot;
    return total > std::numeric_limits<std::uint64_t>::max() ? std::numeric_limits<std::uint64_t>::max()
                                                             : static_cast<std::uint64_t>(total);
}

void check_exclusive_residency(
    const VramLedger& vram,
    const MemoryLedger& host,
    std::uint64_t routed_expert_bytes,
    std::uint64_t vram_spare_bytes) {
    const std::uint64_t effective_vram = effective_vram_expert_cache(vram.expert_cache, vram_spare_bytes);
    const std::uint64_t host_bytes = resident_host_bytes(host);
    if (static_cast<unsigned __int128>(effective_vram) + host_bytes < routed_expert_bytes) {
        std::string vram_detail = bytes_text(effective_vram);
        if (vram_spare_bytes > 0) {
            vram_detail += " (" + bytes_text(vram.expert_cache) + " minus " + bytes_text(vram_spare_bytes) +
                           " VRAM promotion spares)";
        }
        throw LedgerFailure(
            "memory: cap " + bytes_text(host.cap) + " (" + cap_source_name(host.cap_source) + "): the Expert Cache's " +
                vram_detail + " and the Host Cache's " + bytes_text(host_bytes) +
                " fall short of the Routed Experts' " + bytes_text(routed_expert_bytes) + " for exclusive residency" +
                "; raise memory.cap_mib or RLIMIT_MEMLOCK",
            host,
            vram);
    }
}

namespace {

bool every_record_resident(const MemoryLedger& l, const LedgerInputs& in) {
    std::uint64_t resident = 0;
    std::uint64_t resident_bytes = 0;
    for (const placement::HostClass& c : l.host.classes) {
        const std::uint64_t usable = c.slots - std::min(c.slots, c.reserve_floor);
        resident += usable;
        resident_bytes += usable * c.slot_bytes;
    }
    if (l.host.classes.empty() || resident >= std::uint64_t{in.layers} * in.experts) {
        return true;
    }
    if (in.routed_expert_bytes == 0) {
        return false;
    }
    const std::uint64_t effective_vram = effective_vram_expert_cache(
        in.vram_expert_cache, vram_promotion_spare_bytes(in.cards, in.layers, in.slot_bytes));
    return static_cast<unsigned __int128>(effective_vram) + resident_bytes >= in.routed_expert_bytes;
}

}  // namespace

MemoryLedger resolve_sweep(
    std::optional<int> set,
    LedgerInputs in,
    const std::function<std::uint64_t(int)>& scratch_bytes,
    const placement::UsageProfile& profile,
    bool sweeps_run) {
    const int R = in.chunk_tokens;
    const auto split_at = [&](int sweep) {
        in.sweep_tokens = sweep;
        in.host_form_scratch = scratch_bytes(std::max(R, sweep));
        return split_memory(in, profile);
    };
    if (set) {
        return split_at(*set);
    }
    MemoryLedger without = split_at(R);
    const auto context = static_cast<int>(std::min<std::int64_t>(in.context_length, kAutoSweep));
    const int sweep = context / R * R;
    // A sweep runs at the chunk shape, which a 32-row chunk does not have (LayerStack::open).
    if (!sweeps_run || R <= 32 || sweep <= R || every_record_resident(without, in)) {
        return without;
    }
    try {
        return split_at(sweep);
    } catch (const LedgerFailure&) {
        return without;  // a cap that starts without sweeps still starts
    }
}

PromptCacheLedger resolve_prompt_cache(
    std::optional<std::uint64_t> mib,
    LedgerInputs in,
    const placement::UsageProfile& profile,
    const MemoryLedger& without,
    std::uint64_t active_kv_bytes) {
    constexpr std::uint64_t kMiB = 1ULL << 20;
    PromptCacheHost host;
    if (mib) {
        host = {.bytes = *mib * kMiB, .source = PromptCacheSource::set};
    } else {
        // At a cap without slack each GiB costs ≈ 57 MXFP4 Host Cache records (docs/adr/006-cache.md).
        constexpr std::uint64_t kPromptCacheFallback = kGiB;
        const std::uint64_t pc_cap =
            active_kv_bytes > 0 ? 2 * active_kv_bytes : std::numeric_limits<std::uint64_t>::max();
        const std::uint64_t min_slack = std::min(kPromptCacheFallback, pc_cap);
        std::uint64_t total_used = without.host.bytes;
        for (const LedgerEntry& e : without.entries) {
            total_used += e.bytes;
        }
        const std::uint64_t cap_slack = without.cap > total_used ? without.cap - total_used : 0;
        const std::uint64_t host_slack = without.host.bytes - std::min(without.region, without.host.bytes);
        const std::uint64_t usable_slack = cap_slack + (host_slack > kGiB ? host_slack - kGiB : 0);
        if (usable_slack >= min_slack) {
            host = {.bytes = std::min(usable_slack, pc_cap) / kMiB * kMiB, .source = PromptCacheSource::slack};
        } else {
            host = {.bytes = min_slack, .source = PromptCacheSource::host_cache};
        }
    }
    in.prompt_cache_bytes = host.bytes;
    if (mib) {
        return {.ledger = split_memory(in, profile), .host = host};
    }
    const std::uint64_t effective_vram = effective_vram_expert_cache(
        in.vram_expert_cache, vram_promotion_spare_bytes(in.cards, in.layers, in.slot_bytes));
    const auto exclusive_fits = [&](const MemoryLedger& l) {
        return static_cast<unsigned __int128>(effective_vram) + resident_host_bytes(l) >= in.routed_expert_bytes;
    };
    try {
        MemoryLedger with_pc = split_memory(in, profile);
        if (in.routed_expert_bytes > 0 && exclusive_fits(without) && !exclusive_fits(with_pc)) {
            return {.ledger = without, .host = {.bytes = 0, .source = host.source}};
        }
        return {.ledger = std::move(with_pc), .host = host};
    } catch (const LedgerFailure&) {
        // As resolve_sweep's: a cap that starts without the entry still starts, with the Prompt Cache off.
        return {.ledger = without, .host = {.bytes = 0, .source = host.source}};
    }
}

ExclusiveLedgerPlan plan_exclusive_ledgers(
    const ExclusiveLedgerPlanInputs& in, const placement::UsageProfile& profile) {
    const auto scratch =
        in.scratch_bytes ? in.scratch_bytes : std::function<std::uint64_t(int)>([](int) { return std::uint64_t{0}; });
    const auto try_plan = [&](const VramModel& vm) {
        VramLedger vram = apply_cache_budget(
            split_vram({.model = vm, .floor_bytes = in.vram_floor_bytes}), vm.cards, in.cache_budget_mib);
        try {
            LedgerInputs lin = in.host_inputs;
            lin.cards = vm.cards;
            lin.routed_expert_bytes = in.check_exclusive ? in.routed_expert_bytes : 0;
            lin.vram_expert_cache = in.check_exclusive ? vram.expert_cache : 0;

            MemoryLedger host = resolve_sweep(in.set_sweep_tokens, lin, scratch, profile, in.sweeps_run);
            lin.sweep_tokens = host.sweep_tokens;
            lin.host_form_scratch = scratch(host.sweep_tokens);

            PromptCacheHost pc{};
            if (in.prompt_cache_enabled) {
                const std::uint64_t tp_dedup_active_kv = vm.cards > 0 ? (vm.active_kv / vm.cards) : vm.active_kv;
                const PromptCacheLedger pcl =
                    resolve_prompt_cache(in.prompt_cache_host_mib, lin, profile, host, tp_dedup_active_kv);
                host = pcl.ledger;
                pc = pcl.host;
            }
            if (in.check_exclusive && in.routed_expert_bytes > 0) {
                const std::uint64_t spare_bytes = vram_promotion_spare_bytes(lin.cards, lin.layers, lin.slot_bytes);
                check_exclusive_residency(vram, host, in.routed_expert_bytes, spare_bytes);
            }
            return ExclusiveLedgerPlan{.vram = std::move(vram), .host = std::move(host), .prompt_cache = pc};
        } catch (LedgerFailure& f) {
            if (f.vram.entries.empty()) {
                f.vram = std::move(vram);
            }
            throw;
        }
    };

    try {
        return try_plan(in.vram_model);
    } catch (const LedgerFailure& primary) {
        if (in.drafter_is_default && in.vram_model_drafter_off.has_value() && in.vram_model.drafter > 0) {
            try {
                ExclusiveLedgerPlan fallback = try_plan(*in.vram_model_drafter_off);
                fallback.drafter_auto_disabled = true;
                const std::uint64_t reclaimed_mib = in.vram_model.drafter >> 20;
                fallback.drafter_notice =
                    "default embedded drafter auto-disabled to satisfy exclusive residency (reclaimed " +
                    std::to_string(reclaimed_mib) + " MiB VRAM; pass --drafter embedded to require it)";
                return fallback;
            } catch (const LedgerFailure& fallback_err) {
                (void)fallback_err;  // Fall through and report the primary failure.
            }
        }
        if (!in.drafter_is_default && in.vram_model.drafter > 0) {
            std::string msg = primary.what();
            if (msg.find("--drafter off") == std::string::npos) {
                if (msg.find("memory.cap_mib") != std::string::npos) {
                    msg += "; or try --drafter off";
                } else {
                    msg += "; try --drafter off, or raise memory.cap_mib or RLIMIT_MEMLOCK";
                }
            }
            throw LedgerFailure(msg, primary.ledger, primary.vram);
        }
        throw;
    }
}

}  // namespace amiom::engine
