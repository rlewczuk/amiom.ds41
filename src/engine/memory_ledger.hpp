// SPDX-License-Identifier: Apache-2.0

// The host memory ledger (docs/architecture.md § 10.8): the one cap, split once at startup into fixed entries and
// the Host Cache, whose classes placement::host_classes gives. Pure but for read_memory_limits.

#pragma once

#include <cstdint>
#include <functional>
#include <istream>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "amiom/engine/config.hpp"
#include "amiom/placement/policy.hpp"

namespace amiom::engine {

struct LedgerModel {  // the memory ledger's measured constants (docs/architecture.md § 10.8), in bytes
    std::uint64_t engram_allowance = 1'000'000'000;  // the Engram File's page-cache allowance
    std::uint64_t fixed_buffers = 1'760'305'696;     // the dense and scratch buffers
    std::uint64_t prefill_per_row = 170'514;         // the prefill window's buffers per chunk row
    std::uint64_t sweep_per_row = 76'485;            // a sweep's buffers per row past the chunk
    std::uint64_t session_token_bytes = 239;         // per Session and context token
};

enum class CapSource : std::uint8_t { rlimit_memlock, mem_available, set };

// MemoryLimits and read_memory_limits: amiom/engine/config.hpp (the config's hardware row reads them too).
// Pure /proc/meminfo parser (populates mem_available and cma_free, leaving rlimit_memlock_soft = 0).
MemoryLimits parse_meminfo_limits(std::istream&);

// memory.cap_mib: set (nullopt = "auto") gives cap_mib · 2^20; "auto" reserves 24 GiB from MemAvailable
// (max(0, MemAvailable − 24 GiB), CapSource::mem_available), leaving RLIMIT_MEMLOCK and non-CMA bounds to pinned
// HostCache in split_memory.
std::pair<std::uint64_t, CapSource> resolve_cap(std::optional<std::uint64_t> cap_mib, const MemoryLimits&);
// Non-CMA RAM budget for pinned HostCache + kernel/hugetlb rows: max(0, MemAvailable − CmaFree − 16 GiB).
std::uint64_t resolve_non_cma_limit(const MemoryLimits&);

struct LedgerInputs {  // all plain numbers; the last three keep their defaults until HOST-CUTOVER
    std::uint64_t cap;
    CapSource cap_source;
    int sessions;                 // S
    std::int64_t context_length;  // C
    int chunk_tokens;             // R
    std::uint64_t promotion_staging_bytes;
    std::uint16_t layers, experts;            // the Coded Pack's expert.layers, .count
    LedgerModel model{};                      // DeepSeek's measured constants
    std::vector<std::uint64_t> slot_bytes{};  // per (layer, expert), layer-major; empty: no classes
    std::uint64_t host_form_scratch = 0;      // HostForm::scratch_bytes(max(R, sweep_tokens))
    int sweep_tokens = 0;                     // prefill.sweep_tokens resolved; <= R: no sweep
    // The Host Form's kernel scratch a row that the prefill-window slope holds at R (IQ2_XS 21,912 B; MXFP4 0, whose
    // scratch is in host_form_scratch): the prefill-sweep entry counts it for the sweep's rows past R.
    std::uint64_t sweep_row_scratch = 0;
    std::uint32_t reserve_floor = 0;        // reader lanes + CPU workers
    bool copies_feed_promotions = false;    // HostForm::copies_feed_promotions(); into MemoryLedger::host
    std::uint64_t prompt_cache_bytes = 0;   // the Prompt Cache's host Tier; 0: no entry
    std::uint32_t cards = 0;                // HIP GPU count; with register_with_hip sizes kfd_svm_dma_tables
    bool register_with_hip = false;         // HostCache registered via hipHostRegister (KFD/SVM DMA tables)
    bool engram_heap_cache = false;         // EngramStreamer heap RowCache: engram_allowance kind is "anonymous"
    std::uint64_t routed_expert_bytes = 0;  // >0: exclusive residency ceiling on HostCache
    std::uint64_t vram_expert_cache = 0;    // VRAM Expert Cache bytes subtracted from routed_expert_bytes
    std::uint64_t rlimit_memlock_soft = std::numeric_limits<std::uint64_t>::max();  // pinned HostCache ceiling
    std::uint64_t non_cma_budget = std::numeric_limits<std::uint64_t>::max();       // non-CMA RAM budget under auto
};

struct LedgerEntry {
    std::string name;
    std::uint64_t bytes;
    std::string kind;  // anonymous, page_cache, hugetlb or kernel
};

struct MemoryLedger {
    std::uint64_t cap = 0;
    CapSource cap_source = CapSource::set;
    std::vector<LedgerEntry> entries;  // every § 10.8 row but the Host Cache, in the table's order
    placement::HostBudget host;        // host.bytes = the Host Cache entry
    std::uint64_t region = 0;          // Σ slots · slot_bytes; 0 without classes
    int sweep_tokens = 0;              // max(R, the inputs' sweep_tokens): prefill.sweep_tokens as split
    std::uint64_t anonymous() const;   // Σ anonymous entries + region: the figure to compare with VmHWM
    nlohmann::json event() const;      // the memory_ledger event's fields, without type and t
};

// The THP Host Cache's page size and its page tables' share: 8 B per 2 MiB page, 1/262,144 of the Host Cache.
inline constexpr std::uint64_t kThpPage = 2ULL << 20;
inline constexpr std::uint64_t kThpPageTableUnits = 262'144;
// The rest of the cap (after the other entries) that split_memory needs for a Host Cache of at least `host_bytes`:
// host_bytes rounded up to 2 MiB, plus its page tables.
std::uint64_t thp_cap_for(std::uint64_t host_bytes);

struct VramLedger {
    std::uint64_t usable = 0;             // cards x card_usable
    std::vector<LedgerEntry> entries;     // the fixed rows, kind "vram", in VramModel's order
    std::uint64_t expert_cache = 0;       // the remainder: the Expert Cache pool across the cards
    std::uint64_t card_expert_cache = 0;  // expert_cache / cards: placement::CardBudget::cache_bytes as is
};

// The ledger that failed (no classes) and the startup message, which starts "memory: cap <cap> B (<source>): ".
struct LedgerFailure : std::runtime_error {
    LedgerFailure(const std::string& message, MemoryLedger l, VramLedger v = {}) :
        std::runtime_error(message), ledger(std::move(l)), vram(std::move(v)) {}
    MemoryLedger ledger;
    VramLedger vram{};
};

// Throws LedgerFailure when the other entries exceed the cap, or the Host Cache is below Σ reserve_floor ·
// slot_bytes over the classes.
MemoryLedger split_memory(const LedgerInputs&, const placement::UsageProfile&);

// prefill.sweep_tokens at step memory (docs/architecture.md decision 25). A set value (`set`) is split as it is, its
// failure LedgerFailure. "auto" (nullopt): split at sweep_tokens = R; if a record of the Host Form stays outside the
// Host Cache and sweeps can run (`sweeps_run`: not Reproducible Mode at sessions > 1; R over 32), split again at 32,768
// rounded down to a multiple of R and at most context_length; that split failing, or every record resident, keeps R and
// the first split. `scratch_bytes(rows)` is HostForm::scratch_bytes; `in`'s host_form_scratch and sweep_tokens are
// overwritten.
MemoryLedger resolve_sweep(
    std::optional<int> set,
    LedgerInputs in,
    const std::function<std::uint64_t(int)>& scratch_bytes,
    const placement::UsageProfile&,
    bool sweeps_run);

// The Prompt Cache's host Tier (docs/architecture.md § 10.8): its bytes and where they came from.
enum class PromptCacheSource : std::uint8_t { set, slack, host_cache };
const char* prompt_cache_source_name(PromptCacheSource);
struct PromptCacheHost {
    std::uint64_t bytes = 0;
    PromptCacheSource source = PromptCacheSource::set;
};
struct PromptCacheLedger {
    MemoryLedger ledger;
    PromptCacheHost host;
};

// prompt_cache.host.mib at step memory, after resolve_sweep (`in` with its sweep and scratch, `without` its split): a
// set N (`mib`) is N MiB, `set`, its failed split LedgerFailure; "auto" (nullopt) takes available slack (unused cap
// plus Host Cache slack less 1 GiB), capped at 2 × active_kv_bytes when active_kv_bytes > 0, floored to MiB, `slack`,
// when at least the fallback; else the fallback (min(1 GiB, 2 × active_kv_bytes)), `host_cache`. Then split with it;
// under "auto" a split that fails keeps `without` with bytes 0 (the Prompt Cache off for the run).
PromptCacheLedger resolve_prompt_cache(
    std::optional<std::uint64_t> mib,
    LedgerInputs in,
    const placement::UsageProfile&,
    const MemoryLedger& without,
    std::uint64_t active_kv_bytes = 0);

const char* cap_source_name(CapSource);

// The VRAM ledger (017-AMD-DS41/SERVING-AND-EVAL/UD-IQ3-VRAM-OOM), beside the host one: the cards' physical VRAM split
// once at startup into fixed rows and the Expert Cache, the remainder. Defaults match measured 4x R9700 (32,624 MiB
// physical per card) 1214 MXFP4 (S=1, C=131K, chunk=2048, BF16/embedded DSpark); DeviceBackend overrides them per run
// via vram_estimate.hpp:
struct VramModel {
    std::uint32_t cards = 4;                               // R9700s, EP4 inside TP4
    std::uint64_t card_usable = 32'624ULL << 20;           // 32,624 MiB (34,208,743,424 B) physical R9700 VRAM
    std::uint64_t dense_shared = 4ULL * (4'004ULL << 20);  // 16,016 MiB: dense/shared + backbone + engram staging
    std::uint64_t drafter = 4ULL * (2'408ULL << 20);       // 9,632 MiB: BF16/embedded DSpark (worst-rank r0 x 4)
    std::uint64_t active_kv = 4ULL * (156ULL << 20);       // 624 MiB: S=1, C=131K compact KV (4x replicated)
    std::uint64_t graphs_per_card = 2'250ULL << 20;        // GraphRunner + HybridColdExpertHook (MXFP4, chunk=2048)
    std::uint64_t runtime_per_card = 1'384ULL << 20;       // 232 HIP baseline + 128 granularity + 1,024 headroom
};
struct VramLedgerInputs {
    VramModel model{};
    std::uint64_t floor_bytes = 0;  // the Expert Cache's per-layer floors (picks + spares + pins) x slot bytes
};
// Throws LedgerFailure (its ledger empty) when the fixed rows exceed the usable VRAM or the remainder is below
// floor_bytes; the message starts "memory: vram <usable> B (<cards> cards): ".
VramLedger split_vram(const VramLedgerInputs&);
// Returns a copy of `vram` with card_expert_cache and expert_cache overridden from cache.budget_mib when set
// (saturating against uint64_t overflow; 0 when cards == 0), leaving usable and entries intact.
VramLedger apply_cache_budget(const VramLedger&, std::uint32_t cards, std::optional<std::uint64_t> cache_budget_mib);
// Returns the VRAM bytes reserved for per-card, per-layer promotion spares (keep_spare = true):
// cards * layers * max(slot_bytes), saturating on overflow (0 when slot_bytes is empty).
std::uint64_t vram_promotion_spare_bytes(
    std::uint32_t cards, std::uint16_t layers, const std::vector<std::uint64_t>& slot_bytes);
// Exclusive residency (no full-host mirror): the Expert Cache (minus vram_spare_bytes, clamped to 0) and the Host
// Cache's resident slots, Σ (slots − reserve_floor) · slot_bytes over its classes (its bytes without classes),
// together hold every Routed Expert once. Throws LedgerFailure (carrying `host`) when they fall short of
// routed_expert_bytes; the message starts as split_memory's.
void check_exclusive_residency(
    const VramLedger&, const MemoryLedger& host, std::uint64_t routed_expert_bytes, std::uint64_t vram_spare_bytes = 0);

struct ExclusiveLedgerPlanInputs {
    VramModel vram_model{};
    std::optional<VramModel> vram_model_drafter_off{};  // supplied when drafter is default_value and Embedded
    std::uint64_t vram_floor_bytes = 0;
    std::optional<std::uint64_t> cache_budget_mib{};
    LedgerInputs host_inputs{};
    std::optional<int> set_sweep_tokens{};
    std::function<std::uint64_t(int)> scratch_bytes{};
    bool sweeps_run = true;
    bool prompt_cache_enabled = true;
    std::optional<std::uint64_t> prompt_cache_host_mib{};
    bool check_exclusive = false;
    std::uint64_t routed_expert_bytes = 0;
    bool drafter_is_default = false;
};

struct ExclusiveLedgerPlan {
    VramLedger vram;
    MemoryLedger host;
    PromptCacheHost prompt_cache{};
    bool drafter_auto_disabled = false;
    std::string drafter_notice;
};

// Plans VRAM + host ledgers (split_vram, apply_cache_budget, resolve_sweep, resolve_prompt_cache, and
// check_exclusive_residency when check_exclusive is set). When drafter_is_default and vram_model_drafter_off is
// supplied, a LedgerFailure with drafter enabled retries with vram_model_drafter_off and sets drafter_auto_disabled
// and drafter_notice on success; explicit drafter settings rethrow LedgerFailure with actionable remediation.
ExclusiveLedgerPlan plan_exclusive_ledgers(const ExclusiveLedgerPlanInputs&, const placement::UsageProfile&);

}  // namespace amiom::engine
