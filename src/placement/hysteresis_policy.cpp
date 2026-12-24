// SPDX-License-Identifier: Apache-2.0
//
// HysteresisPolicy (017-AMD-DS41/PLACEMENT-AND-STREAMING/LIVE-POLICY): the live scan-resistant placement policy.

#include "amiom/placement/hysteresis_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "initial_placement.hpp"
#include "amiom/placement/massive_experts.hpp"
#include "amiom/placement/usage_profile.hpp"
#include "amiom/placement/warm_start.hpp"

namespace amiom::placement {

namespace {

constexpr std::uint8_t kNoCard = 0xFF;

bool valid_mode(std::string_view mode) { return mode == "hysteresis" || mode == "colibri" || mode == "lru"; }

[[noreturn]] void bad_config(const char* name, const char* why) {
    throw std::invalid_argument(std::string("HysteresisPolicy: ") + name + " " + why);
}

void validate_config(const HysteresisConfig& c, const TieredConfig& tiered) {
    if (!(c.hysteresis >= 1.0f && std::isfinite(c.hysteresis) && c.hysteresis < 1e30f)) {
        bad_config("hysteresis", "must be at least 1");
    }
    if (!(c.min_gain >= 0.0f && std::isfinite(c.min_gain) && c.min_gain < 1e30f)) {
        bad_config("min_gain", "must be non-negative");
    }
    if (!(c.loaned_hysteresis >= 1.0f && std::isfinite(c.loaned_hysteresis) && c.loaned_hysteresis < 1e30f)) {
        bad_config("loaned_hysteresis", "must be at least 1");
    }
    if (!(c.loaned_min_gain >= 0.0f && std::isfinite(c.loaned_min_gain) && c.loaned_min_gain < 1e30f)) {
        bad_config("loaned_min_gain", "must be non-negative");
    }
    if (!(c.decay > 0.0f && c.decay <= 1.0f && std::isfinite(c.decay))) {
        bad_config("decay", "must be in (0, 1]");
    }
    if (c.decay_tokens < 1) {
        bad_config("decay_tokens", "must be at least 1");
    }
    if (c.recency_protect_tokens < 0) {
        bad_config("recency_protect_tokens", "must be non-negative");
    }
    if (c.short_prompt_bypass_tokens < 0) {
        bad_config("short_prompt_bypass_tokens", "must be non-negative");
    }
    if (tiered.tail_keep > 2) {
        bad_config("tail_keep", "must be at most 2");
    }
}

}  // namespace

struct HysteresisPolicy::Impl {
    enum class Rule : std::uint8_t { hysteresis, colibri, lru };

    static constexpr std::uint32_t kNoRecord = std::numeric_limits<std::uint32_t>::max();
    static constexpr std::uint32_t kNoPos = std::numeric_limits<std::uint32_t>::max();
    enum HostState : std::uint8_t { host_none, host_loading, host_resident };
    enum Mark : std::uint8_t { mark_transient = 1, mark_admitted = 2, mark_evicted = 4 };

    struct HostClassState {
        std::uint32_t slots = 0, floor = 0;
        std::uint64_t slot_bytes = 0;
        std::uint32_t resident = 0, loading = 0, demoting = 0;
        std::vector<std::uint32_t> members;
    };
    struct Pending {
        std::uint16_t layer = 0;
        Expert expert = -1;
        Expert replaces = -1;
        bool load = false;
        bool demote = false;
        bool loaned = false;
        std::uint8_t card = 0;
    };
    struct InFlight {
        std::uint32_t id = 0;
        std::uint16_t layer = 0;
        Expert candidate = -1;
        Expert victim = -1;
    };
    struct Victim {
        Expert expert = -1;  // -1: an empty slot
        std::uint8_t card = 0;
        float heat = 0.0f;
    };

    StrataConfig strata;
    TieredConfig tiered;
    HysteresisConfig cfg;
    Rule rule = Rule::hysteresis;
    bool started = false;

    std::uint16_t layers = 0, experts = 0, picks = 0;
    std::size_t cards = 1;

    std::vector<float> heat;                      // layer-major
    std::vector<std::uint8_t> pinned;             // layer-major: massive pins
    std::vector<std::uint8_t> hot;                // layer-major: 1 = Hot Expert
    std::vector<std::vector<Expert>> hot_list;    // per layer
    std::vector<std::uint8_t> card;               // per (layer, expert): owning card, else kNoCard
    std::vector<std::uint8_t> spare;              // per layer: some card keeps a spare
    std::vector<std::uint8_t> card_spare;         // [layer * cards + card]
    std::vector<std::uint16_t> empty;             // per layer
    std::vector<std::uint16_t> card_empty;        // [layer * cards + card]
    std::vector<std::uint16_t> loads_left;        // initial loads without a Result, per layer
    std::vector<std::uint8_t> pending;            // one swap in flight per layer
    std::vector<std::vector<Expert>> candidates;  // per layer, this tick's CPU picks
    std::vector<std::uint32_t> chunk_picks;       // observe() prefill scratch
    std::vector<std::uint8_t> chunk_on_cpu;
    std::vector<std::int64_t> last_decode;  // per (layer, expert): last decode/score token, -1 never
    std::vector<std::int64_t> clock;        // per layer: decode/score tokens observed
    std::unordered_map<std::uint32_t, Pending> promotions;
    std::vector<InFlight> inflight;
    std::uint64_t counter = 0;  // tokens since the last decay
    std::uint32_t next_id = 1;
    bool isolated_prefill = false;  // a prefill-only step whose runs all reach short_prompt_bypass_tokens

    // Host tier mirror (empty classes: every Host Variant resident, no Host decisions).
    std::vector<HostClassState> classes;
    std::vector<std::uint8_t> host_record_class;
    std::vector<std::uint8_t> host_state;
    std::vector<std::uint8_t> host_tail;
    std::vector<std::uint32_t> host_pos;
    std::vector<std::uint32_t> host_id_record;  // by Prefetch id - kFirstPrefetchId
    std::vector<std::vector<Expert>> layer_tails;
    std::vector<std::uint8_t> marks;
    std::vector<std::uint32_t> marked;
    std::vector<std::uint8_t> picked;
    std::vector<std::uint32_t> picked_list;
    std::vector<std::uint32_t> commit_gc;
    std::vector<std::uint32_t> deferred_gc;
    std::vector<std::uint8_t> inflight_cand;

    // Loaned capacity (VRAM-LOAN): [card][layer] slot counts, residents, and reserved free-slot promotions.
    std::vector<std::vector<std::int32_t>> loaned_slots;
    std::vector<std::vector<std::int32_t>> loaned_used;
    std::vector<std::vector<std::int32_t>> loaned_inflight;
    std::vector<std::uint8_t> loaned_resident;
    std::vector<std::uint8_t> loaned_evict_pending;
    float loaned_h = 1.35f;
    float loaned_g = 1.5f;
    bool pending_loaned = false;
    std::vector<std::vector<std::int32_t>> pending_loaned_counts;
    float pending_loaned_h = 1.35f;
    float pending_loaned_g = 1.5f;

    std::size_t index(std::uint16_t l, Expert e) const {
        return std::size_t{l} * experts + static_cast<std::size_t>(e);
    }
    bool has_host() const { return !classes.empty(); }
    std::uint16_t rec_layer(std::uint32_t r) const { return static_cast<std::uint16_t>(r / experts); }
    Expert rec_expert(std::uint32_t r) const { return static_cast<Expert>(r % experts); }
    bool is_pinned_rec(std::uint32_t r) const { return is_pinned(rec_layer(r), rec_expert(r)); }
    bool protected_rec(std::uint32_t r) const { return protected_recency(rec_layer(r), rec_expert(r)); }
    std::uint8_t class_of(std::uint32_t r) const { return host_record_class[r]; }
    void mark_rec(std::uint32_t r, std::uint8_t bit) {
        if (marks[r] == 0) {
            marked.push_back(r);
        }
        marks[r] |= bit;
    }
    void clear_marks() {
        for (const std::uint32_t r : marked) {
            marks[r] = 0;
        }
        marked.clear();
    }
    void mark_picked(std::uint32_t r) {
        if (picked[r] == 0) {
            picked[r] = 1;
            picked_list.push_back(r);
        }
    }
    void clear_picked() {
        for (const std::uint32_t r : picked_list) {
            picked[r] = 0;
        }
        picked_list.clear();
    }
    void add_member(std::uint32_t r) {
        HostClassState& c = classes[class_of(r)];
        host_pos[r] = static_cast<std::uint32_t>(c.members.size());
        c.members.push_back(r);
    }
    void remove_member(std::uint32_t r) {
        HostClassState& c = classes[class_of(r)];
        const std::uint32_t at = host_pos[r];
        if (at == kNoPos || at >= c.members.size()) {
            return;
        }
        const std::uint32_t last = c.members.back();
        c.members.pop_back();
        if (at < c.members.size()) {
            c.members[at] = last;
            host_pos[last] = at;
        }
        host_pos[r] = kNoPos;
    }
    void make_resident(std::uint32_t r) {
        HostClassState& c = classes[class_of(r)];
        if (host_state[r] == host_resident) {
            return;
        }
        if (host_state[r] == host_loading) {
            --c.loading;
        }
        host_state[r] = host_resident;
        ++c.resident;
        add_member(r);
    }
    void finish_load(std::uint32_t r, bool done) {
        if (host_state[r] != host_loading) {
            return;
        }
        HostClassState& c = classes[class_of(r)];
        --c.loading;
        host_state[r] = host_none;
        if (done) {
            host_state[r] = host_resident;
            ++c.resident;
            add_member(r);
        }
    }
    void start_host_fill(const std::vector<Prefetch>& loads) {
        if (!has_host()) {
            return;
        }
        host_id_record.assign(loads.size(), kNoRecord);
        for (const Prefetch& p : loads) {
            if (p.id < kFirstPrefetchId || p.id - kFirstPrefetchId >= loads.size()) {
                throw std::invalid_argument("HysteresisPolicy: Host fill id out of range");
            }
            const std::uint32_t r = static_cast<std::uint32_t>(index(p.layer, p.expert));
            host_id_record[p.id - kFirstPrefetchId] = r;
            if (host_state[r] != host_none) {
                throw std::invalid_argument("HysteresisPolicy: repeated Host fill record");
            }
            host_state[r] = host_loading;
            ++classes[class_of(r)].loading;
        }
    }
    void finish_host_result(const Result& res) {
        const std::uint64_t i = res.id - kFirstPrefetchId;
        if (i >= host_id_record.size() || host_id_record[i] == kNoRecord) {
            throw std::logic_error("HysteresisPolicy: unknown or repeated Result id " + std::to_string(res.id));
        }
        const std::uint32_t r = host_id_record[i];
        host_id_record[i] = kNoRecord;
        finish_load(r, res.status == Result::Status::done);
    }
    bool is_pinned(std::uint16_t l, Expert e) const {
        return pinned[index(l, e)] != 0 || is_v41_massive_expert(layers, experts, l, e);
    }
    bool protected_recency(std::uint16_t l, Expert e) const {
        const std::int64_t last = last_decode[index(l, e)];
        return last >= 0 && cfg.recency_protect_tokens > 0 && clock[l] - last < cfg.recency_protect_tokens;
    }
    bool card_spare_of(std::uint16_t l, std::uint8_t c) const {
        return c < cards && card_spare[std::size_t{l} * cards + c] != 0;
    }

    bool host_copy_resident(std::uint32_t r) const { return !has_host() || host_state[r] == host_resident; }
    bool colder_record(std::uint32_t a, std::uint32_t b) const {
        if (rule == Rule::lru) {
            const std::int64_t la = last_decode[a], lb = last_decode[b];
            if (la != lb) {
                return la < lb;
            }
        }
        if (heat[a] != heat[b]) {
            return heat[a] < heat[b];
        }
        return a < b;
    }
    bool better_candidate_record(std::uint32_t a, std::uint32_t b) const {
        if (rule == Rule::lru) {
            const std::int64_t la = last_decode[a], lb = last_decode[b];
            if (la != lb) {
                return la > lb;
            }
        }
        if (heat[a] != heat[b]) {
            return heat[a] > heat[b];
        }
        return a < b;
    }
    template <typename Container, typename RecordOf, typename Eligible>
    std::uint32_t pick_coldest(const Container& items, RecordOf record_of, Eligible eligible) const {
        std::uint32_t best = kNoRecord;
        for (const auto& item : items) {
            const std::uint32_t r = record_of(item);
            if (r == kNoRecord || !eligible(r)) {
                continue;
            }
            if (best == kNoRecord || colder_record(r, best)) {
                best = r;
            }
        }
        return best;
    }

    // Whether a candidate's heat passes the mode's threshold against a victim's heat.
    bool passes(double cand, double victim_heat, bool loaned) const {
        const bool strict = cfg.strict_demotion;
        if (rule == Rule::lru && !loaned) {
            return strict ? cand > victim_heat : true;
        }
        const double h = loaned ? loaned_h : cfg.hysteresis;
        const double g = loaned ? loaned_g : cfg.min_gain;
        double bar = 0.0;
        if (loaned || rule == Rule::hysteresis) {
            bar = victim_heat * h + g;
        } else {
            bar = victim_heat + std::floor(victim_heat / 4.0) + 4.0;
        }
        if (strict) {
            return cand > bar && cand > victim_heat;
        }
        return cand >= bar && cand >= victim_heat;
    }

    void reset(const Budgets& budgets, const UsageProfile& profile, const WarmStartConfig* warm, Placement& out) {
        detail::InitialPlacement p = detail::place_for(budgets, profile, strata.heat_scale, true, warm);
        layers = budgets.layers;
        experts = budgets.experts;
        picks = budgets.picks;
        cards = p.cards.size();
        heat = std::move(p.heat);
        pinned = std::move(p.pinned);
        for (std::uint16_t l = 0; l < layers; ++l) {
            for (std::uint16_t e = 0; e < experts; ++e) {
                if (is_v41_massive_expert(layers, experts, l, static_cast<Expert>(e))) {
                    pinned[index(l, static_cast<Expert>(e))] = 1;
                }
            }
        }
        card.assign(heat.size(), kNoCard);
        hot.assign(heat.size(), 0);
        hot_list.assign(layers, {});
        spare.assign(layers, 0);
        card_spare.assign(std::size_t{layers} * cards, 0);
        for (std::size_t c = 0; c < cards; ++c) {
            for (std::size_t l = 0; l < layers; ++l) {
                card_spare[l * cards + c] = p.cards[c].spare[l];
                spare[l] |= p.cards[c].spare[l];
            }
        }
        empty.assign(layers, 0);
        card_empty.assign(std::size_t{layers} * cards, 0);
        loads_left.assign(layers, 0);
        pending.assign(layers, 0);
        candidates.assign(layers, {});
        chunk_picks.assign(experts, 0);
        chunk_on_cpu.assign(experts, 0);
        last_decode.assign(heat.size(), -1);
        clock.assign(layers, 0);
        promotions.clear();
        std::size_t loads = 0;
        for (const CardPlacement& cp : p.cards) {
            for (const Promotion& load : cp.loads) {
                promotions[load.id] = {load.layer, load.expert, -1, true, false, false, load.card};
                card[index(load.layer, load.expert)] = load.card;
                ++loads_left[load.layer];
            }
            loads += cp.loads.size();
        }
        inflight.clear();
        counter = 0;
        next_id = static_cast<std::uint32_t>(loads) + 1;
        isolated_prefill = false;

        classes.clear();
        host_record_class.clear();
        const std::size_t records = heat.size();
        host_state.assign(records, host_none);
        host_tail.assign(records, 0);
        host_pos.assign(records, kNoPos);
        host_id_record.clear();
        layer_tails.assign(layers, {});
        marks.assign(records, 0);
        marked.clear();
        picked.assign(records, 0);
        picked_list.clear();
        commit_gc.clear();
        deferred_gc.clear();
        inflight_cand.assign(records, 0);
        if (!budgets.host.classes.empty()) {
            if (budgets.host.record_class.size() != records) {
                throw std::invalid_argument(
                    "HysteresisPolicy: " + std::to_string(budgets.host.record_class.size()) + " record classes for " +
                    std::to_string(records) + " records");
            }
            host_record_class = budgets.host.record_class;
            classes.resize(budgets.host.classes.size());
            for (std::size_t c = 0; c < budgets.host.classes.size(); ++c) {
                classes[c].slots = budgets.host.classes[c].slots;
                classes[c].floor = budgets.host.classes[c].reserve_floor;
                classes[c].slot_bytes = budgets.host.classes[c].slot_bytes;
            }
            for (const std::uint8_t c : host_record_class) {
                if (c >= classes.size()) {
                    throw std::invalid_argument("HysteresisPolicy: a record class out of range");
                }
            }
        }
        loaned_slots.assign(cards, std::vector<std::int32_t>(layers, 0));
        loaned_used.assign(cards, std::vector<std::int32_t>(layers, 0));
        loaned_inflight.assign(cards, std::vector<std::int32_t>(layers, 0));
        loaned_resident.assign(records, 0);
        loaned_evict_pending.assign(records, 0);
        loaned_h = cfg.loaned_hysteresis;
        loaned_g = cfg.loaned_min_gain;
        if (pending_loaned) {
            std::vector<std::vector<std::int32_t>> counts = std::move(pending_loaned_counts);
            const float h = pending_loaned_h, g = pending_loaned_g;
            pending_loaned = false;
            pending_loaned_counts.clear();
            apply_loaned_capacity(std::span<const std::vector<std::int32_t>>(counts), h, g);
        }
        out.cards = std::move(p.cards);
    }

    void observe(const LayerStep& step) {
        detail::check_step("HysteresisPolicy", step, layers, experts, picks);
        if (step.on_device.size() != step.experts.size()) {
            throw std::invalid_argument("HysteresisPolicy: on_device needs one flag per pick");
        }
        if (!step.tiers.empty() && step.tiers.size() != step.experts.size()) {
            throw std::invalid_argument("HysteresisPolicy: tiers needs one entry per pick, or none");
        }
        if (step.sessions.empty() && step.positions.empty() && step.phases.empty()) {
            if (step.phase == Phase::prefill &&
                step.pos + step.tokens >= static_cast<std::uint64_t>(cfg.short_prompt_bypass_tokens)) {
                isolated_prefill = true;
                return;
            }
            observe_run(step.layer, step.phase, step.experts, step.on_device, step.tokens);
            return;
        }
        const std::size_t rows = step.tokens;
        if (step.phases.size() != rows || step.sessions.size() != rows || step.positions.size() != rows ||
            (rows > 0 && step.experts.size() % rows != 0)) {
            throw std::invalid_argument("HysteresisPolicy: the per-row spans need one entry per token");
        }
        const std::size_t k = rows == 0 ? 0 : step.experts.size() / rows;
        bool prefill_only = rows > 0;
        bool long_prefill = false;
        bool short_prefill = false;
        for (std::size_t a = 0; a < rows;) {
            std::size_t b = a + 1;
            if (step.phases[a] == Phase::prefill) {
                while (b < rows && step.phases[b] == Phase::prefill && step.sessions[b] == step.sessions[a]) {
                    ++b;
                }
                if (step.positions[b - 1] + 1 >= static_cast<std::uint64_t>(cfg.short_prompt_bypass_tokens)) {
                    long_prefill = true;
                } else {
                    short_prefill = true;
                }
            } else {
                prefill_only = false;
            }
            a = b;
        }
        // A prefill-only step (Chunk Step, Prefill Sweep) whose runs all reach short_prompt_bypass_tokens is
        // isolated as a whole; a mixed step or an all-prefill step with a short prompt group skips only its long
        // prefill runs and still updates decode/score rows and short-prompt runs.
        if (prefill_only && long_prefill && !short_prefill) {
            isolated_prefill = true;
            return;
        }
        for (std::size_t a = 0; a < rows;) {
            std::size_t b = a + 1;
            if (step.phases[a] == Phase::prefill) {
                while (b < rows && step.phases[b] == Phase::prefill && step.sessions[b] == step.sessions[a]) {
                    ++b;
                }
                if (step.positions[b - 1] + 1 >= static_cast<std::uint64_t>(cfg.short_prompt_bypass_tokens)) {
                    a = b;
                    continue;
                }
            }
            observe_run(
                step.layer,
                step.phases[a],
                step.experts.subspan(a * k, (b - a) * k),
                step.on_device.subspan(a * k, (b - a) * k),
                static_cast<std::uint32_t>(b - a));
            a = b;
        }
    }

    void observe_run(
        std::uint16_t layer,
        Phase phase,
        std::span<const Expert> experts_in,
        std::span<const std::uint8_t> on_device,
        std::uint32_t rows) {
        const std::size_t row_base = std::size_t{layer} * experts;
        std::vector<Expert>& hits = candidates[layer];
        if (phase == Phase::prefill) {
            std::fill(chunk_picks.begin(), chunk_picks.end(), 0);
            std::fill(chunk_on_cpu.begin(), chunk_on_cpu.end(), 0);
            for (std::size_t i = 0; i < experts_in.size(); ++i) {
                const Expert e = experts_in[i];
                if (e >= 0) {
                    ++chunk_picks[static_cast<std::size_t>(e)];
                    chunk_on_cpu[static_cast<std::size_t>(e)] |= on_device[i] == 0 ? 1 : 0;
                }
            }
            for (std::size_t e = 0; e < experts; ++e) {
                if (chunk_picks[e] > 0) {
                    heat[row_base + e] += static_cast<float>(chunk_picks[e]);
                    mark_picked(static_cast<std::uint32_t>(row_base + e));
                    if (chunk_on_cpu[e] != 0) {
                        hits.push_back(static_cast<Expert>(e));
                    }
                }
            }
            return;
        }
        const std::size_t k = rows == 0 ? 0 : experts_in.size() / rows;
        for (std::uint32_t r = 0; r < rows; ++r) {
            const std::int64_t now = ++clock[layer];
            for (std::size_t j = 0; j < k; ++j) {
                const Expert e = experts_in[std::size_t{r} * k + j];
                if (e < 0) {
                    continue;
                }
                const std::size_t id = row_base + static_cast<std::size_t>(e);
                heat[id] += 1.0f;
                last_decode[id] = now;
                mark_picked(static_cast<std::uint32_t>(id));
                if (on_device[std::size_t{r} * k + j] == 0) {
                    hits.push_back(e);
                }
            }
        }
    }

    int choose_candidate(std::uint16_t l, bool loaned) const {
        std::uint32_t best = kNoRecord;
        const std::size_t base = std::size_t{l} * experts;
        for (const Expert e : candidates[l]) {
            if (e < 0 || e >= static_cast<Expert>(experts)) {
                continue;
            }
            const std::uint32_t r = static_cast<std::uint32_t>(base + static_cast<std::size_t>(e));
            if (hot[r] != 0) {
                continue;
            }
            if (loaned && (is_pinned(l, e) || !host_copy_resident(r))) {
                continue;
            }
            if (best == kNoRecord || better_candidate_record(r, best)) {
                best = r;
            }
        }
        return best == kNoRecord ? -1 : static_cast<int>(best - base);
    }

    bool choose_victim(std::uint16_t l, Victim& victim) const {
        if (empty[l] > 0) {
            for (std::size_t c = 0; c < cards; ++c) {
                if (card_empty[std::size_t{l} * cards + c] > 0) {
                    victim = {-1, static_cast<std::uint8_t>(c), 0.0f};
                    return true;
                }
            }
        }
        const std::uint32_t base = static_cast<std::uint32_t>(std::size_t{l} * experts);
        const std::uint32_t best = pick_coldest(
            hot_list[l],
            [&](Expert e) {
                return e < 0 || e >= static_cast<Expert>(experts) ? kNoRecord : base + static_cast<std::uint32_t>(e);
            },
            [&](std::uint32_t r) {
                if (loaned_resident[r] != 0 || is_pinned_rec(r) || protected_rec(r)) {
                    return false;
                }
                return card_spare_of(l, card[r]);
            });
        if (best == kNoRecord) {
            return false;
        }
        victim = {rec_expert(best), card[best], heat[best]};
        return true;
    }

    std::int64_t free_host_slots(const HostClassState& cls) const {
        return static_cast<std::int64_t>(cls.slots) - cls.resident - cls.loading - cls.demoting;
    }

    bool will_demote(std::uint16_t l, const Victim& victim) const {
        return cfg.d2h_demote_unique_victim && victim.expert >= 0 && has_host() &&
               host_state[index(l, victim.expert)] != host_resident;
    }

    bool prepare_demotion(std::uint16_t l, Expert candidate, const Victim& victim, Decisions& out) {
        if (!will_demote(l, victim)) {
            return true;
        }
        const std::uint32_t vrec = static_cast<std::uint32_t>(index(l, victim.expert));
        const std::uint8_t ci = class_of(vrec);
        HostClassState& cls = classes[ci];
        const std::int64_t free = free_host_slots(cls);
        if (free >= static_cast<std::int64_t>(cls.floor) + 1) {
            return true;
        }
        if (free < static_cast<std::int64_t>(cls.floor)) {
            return false;
        }
        const std::uint32_t cand_rec = static_cast<std::uint32_t>(index(l, candidate));
        int host_victim = find_host_victim(ci, cand_rec, true);
        if (host_victim < 0) {
            host_victim = find_host_victim(ci, cand_rec, false);
        }
        if (host_victim < 0) {
            return false;
        }
        const auto hr = static_cast<std::uint32_t>(host_victim);
        out.host_evict.push_back({rec_layer(hr), rec_expert(hr)});
        host_state[hr] = host_none;
        --cls.resident;
        remove_member(hr);
        mark_rec(hr, mark_evicted);
        return true;
    }

    Promotion promote(std::uint16_t l, Expert candidate, const Victim& victim, bool loaned) {
        const std::uint32_t id = next_id++;
        const bool demote = will_demote(l, victim);
        Promotion p{id, l, candidate, victim.expert, victim.card, demote, loaned};
        promotions[id] = {l, candidate, victim.expert, false, demote, loaned, victim.card};
        pending[l] = 1;
        ++inflight_cand[index(l, candidate)];
        if (demote) {
            ++classes[class_of(static_cast<std::uint32_t>(index(l, victim.expert)))].demoting;
        }
        if (loaned && victim.expert < 0 && victim.card < cards) {
            ++loaned_inflight[victim.card][l];
        }
        inflight.push_back({id, l, candidate, victim.expert});
        return p;
    }

    void apply_promotion(const Result& r) {
        const auto it = promotions.find(r.id);
        if (it == promotions.end()) {
            throw std::logic_error("HysteresisPolicy: unknown or repeated Result id " + std::to_string(r.id));
        }
        const Pending p = it->second;
        promotions.erase(it);
        const std::size_t row = std::size_t{p.layer} * experts;
        const bool done = r.status == Result::Status::done;
        if (p.load) {
            --loads_left[p.layer];
            if (done) {
                hot[row + static_cast<std::size_t>(p.expert)] = 1;
                hot_list[p.layer].push_back(p.expert);
                return;
            }
            ++empty[p.layer];
            ++card_empty[std::size_t{p.layer} * cards + p.card];
            card[row + static_cast<std::size_t>(p.expert)] = kNoCard;
            return;
        }
        pending[p.layer] = 0;
        inflight.erase(std::find_if(inflight.begin(), inflight.end(), [&](const InFlight& f) { return f.id == r.id; }));
        const std::uint32_t cand_rec = static_cast<std::uint32_t>(row + static_cast<std::size_t>(p.expert));
        if (inflight_cand[cand_rec] > 0) {
            --inflight_cand[cand_rec];
        }
        if (p.demote && p.replaces >= 0 && has_host()) {
            const std::uint32_t vrec = static_cast<std::uint32_t>(row + static_cast<std::size_t>(p.replaces));
            HostClassState& cls = classes[class_of(vrec)];
            if (cls.demoting > 0) {
                --cls.demoting;
            }
        }
        if (!done) {
            if (p.loaned && p.replaces < 0 && p.card < cards && loaned_inflight[p.card][p.layer] > 0) {
                --loaned_inflight[p.card][p.layer];
            }
            return;
        }
        std::vector<Expert>& hl = hot_list[p.layer];
        if (p.loaned) {
            if (p.replaces >= 0) {
                const std::size_t vrec = row + static_cast<std::size_t>(p.replaces);
                hot[vrec] = 0;
                card[vrec] = kNoCard;
                loaned_resident[vrec] = 0;
                loaned_evict_pending[vrec] = 0;
                hot[cand_rec] = 1;
                card[cand_rec] = p.card;
                loaned_resident[cand_rec] = 1;
                if (const auto hit = std::find(hl.begin(), hl.end(), p.replaces); hit != hl.end()) {
                    *hit = p.expert;
                } else {
                    hl.push_back(p.expert);
                }
            } else {
                if (p.card < cards && loaned_inflight[p.card][p.layer] > 0) {
                    --loaned_inflight[p.card][p.layer];
                }
                hot[cand_rec] = 1;
                card[cand_rec] = p.card;
                loaned_resident[cand_rec] = 1;
                hl.push_back(p.expert);
            }
            reconcile_loaned();
        } else {
            hot[row + static_cast<std::size_t>(p.expert)] = 1;
            card[row + static_cast<std::size_t>(p.expert)] = p.card;
            if (p.replaces >= 0) {
                hot[row + static_cast<std::size_t>(p.replaces)] = 0;
                card[row + static_cast<std::size_t>(p.replaces)] = kNoCard;
                if (const auto hit = std::find(hl.begin(), hl.end(), p.replaces); hit != hl.end()) {
                    *hit = p.expert;
                } else {
                    hl.push_back(p.expert);
                }
            } else {
                --empty[p.layer];
                --card_empty[std::size_t{p.layer} * cards + p.card];
                hl.push_back(p.expert);
            }
        }
        if (has_host()) {
            if (p.replaces >= 0 && p.demote) {
                make_resident(static_cast<std::uint32_t>(row + static_cast<std::size_t>(p.replaces)));
            }
            if (cfg.exclusive_gc) {
                commit_gc.push_back(cand_rec);
            }
        }
    }

    void update_tails(Decisions& out) {
        if (!has_host()) {
            return;
        }
        const std::size_t keep = tiered.tail_keep;
        for (std::uint16_t l = 0; l < layers; ++l) {
            std::vector<Expert> next;
            if (keep > 0) {
                for (const Expert e : hot_list[l]) {
                    if (!is_pinned(l, e)) {
                        next.push_back(e);
                    }
                }
                std::sort(next.begin(), next.end(), [&](Expert a, Expert b) {
                    const float ha = heat[index(l, a)];
                    const float hb = heat[index(l, b)];
                    return ha != hb ? ha < hb : a < b;
                });
                if (next.size() > keep) {
                    next.resize(keep);
                }
                std::sort(next.begin(), next.end());
            }
            const std::vector<Expert>& prev = layer_tails[l];
            for (const Expert e : next) {
                if (!std::binary_search(prev.begin(), prev.end(), e)) {
                    host_tail[index(l, e)] = 1;
                    out.tail_set.push_back({l, e});
                }
            }
            for (const Expert e : prev) {
                if (!std::binary_search(next.begin(), next.end(), e)) {
                    host_tail[index(l, e)] = 0;
                    out.tail_clear.push_back({l, e});
                }
            }
            layer_tails[l] = std::move(next);
        }
    }

    void process_gc(Decisions& out) {
        if (!has_host()) {
            commit_gc.clear();
            deferred_gc.clear();
            return;
        }
        std::vector<std::uint32_t> all;
        all.swap(commit_gc);
        all.insert(all.end(), deferred_gc.begin(), deferred_gc.end());
        deferred_gc.clear();
        for (const std::uint32_t r : all) {
            if (host_state[r] != host_resident || hot[r] == 0 || loaned_resident[r] != 0 || host_tail[r] != 0 ||
                is_pinned_rec(r) || (marks[r] & mark_evicted) != 0) {
                continue;
            }
            out.host_evict.push_back({rec_layer(r), rec_expert(r)});
            host_state[r] = host_none;
            --classes[class_of(r)].resident;
            remove_member(r);
            mark_rec(r, mark_evicted);
        }
    }

    int find_host_victim(std::uint8_t ci, std::uint32_t cand, bool hot_duplicate) const {
        const std::uint32_t best = pick_coldest(
            classes[ci].members,
            [](std::uint32_t v) { return v; },
            [&](std::uint32_t v) {
                if (v == cand || host_state[v] != host_resident || (hot[v] != 0) != hot_duplicate ||
                    (hot_duplicate && loaned_resident[v] != 0) || host_tail[v] != 0 || is_pinned_rec(v) ||
                    protected_rec(v) || marks[v] != 0 || inflight_cand[v] != 0) {
                    return false;
                }
                return true;
            });
        return best == kNoRecord ? -1 : static_cast<int>(best);
    }

    void admit_transients(const Tick& tick, Decisions& out) {
        if (!has_host()) {
            out.release.assign(tick.transients.begin(), tick.transients.end());
            return;
        }
        std::vector<std::uint32_t> cands;
        for (const ExpertRef& t : tick.transients) {
            const std::uint32_t r = static_cast<std::uint32_t>(index(t.layer, t.expert));
            if (picked[r] != 0 && host_state[r] == host_none && (marks[r] & (mark_admitted | mark_evicted)) == 0) {
                cands.push_back(r);
            }
        }
        std::sort(cands.begin(), cands.end(), [&](std::uint32_t a, std::uint32_t b) {
            return heat[a] != heat[b] ? heat[a] > heat[b] : a < b;
        });
        for (const std::uint32_t r : cands) {
            const std::uint8_t ci = class_of(r);
            HostClassState& cls = classes[ci];
            bool admit = false;
            for (;;) {
                const std::int64_t free = free_host_slots(cls);
                if (free >= static_cast<std::int64_t>(cls.floor) + 1) {
                    admit = true;
                    break;
                }
                int victim = -1;
                if (cfg.exclusive_gc) {
                    victim = find_host_victim(ci, r, true);
                }
                if (victim < 0) {
                    const int u = find_host_victim(ci, r, false);
                    if (u >= 0 && passes(static_cast<double>(heat[r]), static_cast<double>(heat[u]), false)) {
                        victim = u;
                    }
                }
                if (victim < 0) {
                    break;
                }
                const auto vr = static_cast<std::uint32_t>(victim);
                out.host_evict.push_back({rec_layer(vr), rec_expert(vr)});
                host_state[vr] = host_none;
                --cls.resident;
                remove_member(vr);
                mark_rec(vr, mark_evicted);
            }
            if (admit) {
                host_state[r] = host_resident;
                ++cls.resident;
                add_member(r);
                mark_rec(r, mark_admitted);
                out.admit.push_back({rec_layer(r), rec_expert(r)});
            }
        }
        for (const ExpertRef& t : tick.transients) {
            const std::uint32_t r = static_cast<std::uint32_t>(index(t.layer, t.expert));
            if ((marks[r] & mark_admitted) == 0) {
                out.release.push_back(t);
            }
        }
    }

    void apply_loaned_capacity(std::span<const std::vector<std::int32_t>> counts, float h, float g) {
        std::vector<std::vector<std::int32_t>> next(cards, std::vector<std::int32_t>(layers, 0));
        if (!counts.empty()) {
            if (counts.size() != cards) {
                throw std::invalid_argument("HysteresisPolicy: loaned slots for another number of cards");
            }
            for (std::size_t c = 0; c < cards; ++c) {
                if (counts[c].size() != layers) {
                    throw std::invalid_argument("HysteresisPolicy: loaned slots for another number of layers");
                }
                for (std::uint16_t l = 0; l < layers; ++l) {
                    if (counts[c][l] < 0) {
                        throw std::invalid_argument("HysteresisPolicy: negative loaned slot count");
                    }
                    next[c][l] = counts[c][l];
                }
            }
        }
        loaned_slots = std::move(next);
        loaned_h = h;
        loaned_g = g;
        reconcile_loaned();
    }

    void reconcile_loaned() {
        if (loaned_slots.empty()) {
            return;
        }
        for (std::size_t c = 0; c < cards; ++c) {
            for (std::uint16_t l = 0; l < layers; ++l) {
                std::vector<std::uint32_t> residents;
                for (const Expert e : hot_list[l]) {
                    if (e < 0 || e >= static_cast<Expert>(experts)) {
                        continue;
                    }
                    const std::uint32_t id = static_cast<std::uint32_t>(index(l, e));
                    if (loaned_resident[id] != 0 && card[id] == static_cast<std::uint8_t>(c)) {
                        residents.push_back(id);
                        loaned_evict_pending[id] = 0;
                    }
                }
                loaned_used[c][l] = static_cast<std::int32_t>(residents.size());
                std::int32_t excess = loaned_used[c][l] - loaned_slots[c][l];
                if (excess <= 0) {
                    continue;
                }
                // Loaned capacity revocation is a forced yield: excess residents are evicted next tick even
                // while recency-protected, but pinned experts are never victims and LRU keeps the oldest order.
                std::sort(residents.begin(), residents.end(), [&](std::uint32_t a, std::uint32_t b) {
                    return colder_record(a, b);
                });
                for (const std::uint32_t id : residents) {
                    if (excess <= 0) {
                        break;
                    }
                    if (is_pinned_rec(id)) {
                        continue;
                    }
                    loaned_evict_pending[id] = 1;
                    --excess;
                }
            }
        }
    }

    bool choose_loaned_victim(std::uint16_t l, Victim& victim) const {
        const std::uint32_t base = static_cast<std::uint32_t>(std::size_t{l} * experts);
        const std::uint32_t best = pick_coldest(
            hot_list[l],
            [&](Expert e) {
                return e < 0 || e >= static_cast<Expert>(experts) ? kNoRecord : base + static_cast<std::uint32_t>(e);
            },
            [&](std::uint32_t r) {
                if (loaned_resident[r] == 0 || loaned_evict_pending[r] != 0) {
                    return false;
                }
                if (is_pinned_rec(r) || protected_rec(r)) {
                    return false;
                }
                return card[r] < cards;
            });
        if (best == kNoRecord) {
            return false;
        }
        victim = {rec_expert(best), card[best], heat[best]};
        return true;
    }

    void process_loaned_evictions(Decisions& out) {
        std::vector<std::uint32_t> pending;
        for (std::size_t r = 0; r < loaned_evict_pending.size(); ++r) {
            if (loaned_evict_pending[r] == 0) {
                continue;
            }
            const auto rec = static_cast<std::uint32_t>(r);
            if (loaned_resident[rec] == 0 || hot[rec] == 0 || is_pinned_rec(rec)) {
                loaned_evict_pending[rec] = 0;
                continue;
            }
            pending.push_back(rec);
        }
        std::sort(pending.begin(), pending.end(), [&](std::uint32_t a, std::uint32_t b) {
            const auto ka = std::tuple{rec_layer(a), rec_expert(a), card[a]};
            const auto kb = std::tuple{rec_layer(b), rec_expert(b), card[b]};
            return ka < kb;
        });
        for (const std::uint32_t r : pending) {
            const std::uint16_t l = rec_layer(r);
            const Expert e = rec_expert(r);
            const std::uint8_t c = card[r];
            hot[r] = 0;
            card[r] = kNoCard;
            loaned_resident[r] = 0;
            loaned_evict_pending[r] = 0;
            std::erase(hot_list[l], e);
            if (c < cards && loaned_used[c][l] > 0) {
                --loaned_used[c][l];
            }
            out.evict.push_back({l, e, c < cards ? c : std::uint8_t{0}});
        }
    }
};

HysteresisPolicy::HysteresisPolicy(
    const StrataConfig& strata,
    const TieredConfig& tiered,
    const HysteresisConfig& hysteresis,
    std::string_view mode,
    bool route_prior,
    bool route_tail_skip) :
    m_(std::make_unique<Impl>()), mode_(mode) {
    if (!valid_mode(mode)) {
        throw std::invalid_argument("HysteresisPolicy: unknown mode " + std::string(mode));
    }
    validate_config(hysteresis, tiered);
    if (hysteresis.lossless_only) {
        if (route_prior) {
            throw std::invalid_argument(
                "placement.route_prior: lossy routing is refused while placement.hysteresis.lossless_only is true");
        }
        if (route_tail_skip) {
            throw std::invalid_argument(
                "placement.route_tail_skip: lossy routing is refused while placement.hysteresis.lossless_only is true");
        }
    }
    m_->strata = strata;
    m_->tiered = tiered;
    m_->cfg = hysteresis;
    m_->rule = mode == "colibri" ? Impl::Rule::colibri : (mode == "lru" ? Impl::Rule::lru : Impl::Rule::hysteresis);
}

HysteresisPolicy::~HysteresisPolicy() = default;

std::string_view HysteresisPolicy::name() const { return mode_; }

std::span<const float> HysteresisPolicy::heat() const { return m_->heat; }

Placement HysteresisPolicy::initial(const Budgets& budgets, const UsageProfile& profile) {
    Placement out;
    m_->reset(budgets, profile, nullptr, out);
    out.host_loads = host_loads(budgets.host, m_->heat, {}, budgets.experts);
    m_->start_host_fill(out.host_loads);
    m_->started = true;
    return out;
}

Placement HysteresisPolicy::initial_warm(
    const Budgets& budgets, const UsageProfile& profile, const WarmStartConfig& warm) {
    Placement out;
    m_->reset(budgets, profile, &warm, out);
    std::vector<std::uint8_t> skip;
    if (m_->cfg.exclusive_gc) {
        skip.assign(std::size_t{budgets.layers} * budgets.experts, 0);
        for (const CardPlacement& cp : out.cards) {
            for (const Promotion& load : cp.loads) {
                skip[std::size_t{load.layer} * budgets.experts + static_cast<std::size_t>(load.expert)] = 1;
            }
        }
    }
    out.host_loads = expert_major_fill_order(budgets.host, m_->heat, skip, budgets.layers, budgets.experts);
    m_->start_host_fill(out.host_loads);
    m_->started = true;
    return out;
}

void HysteresisPolicy::observe(const LayerStep& step) {
    if (!m_->started) {
        throw std::logic_error("HysteresisPolicy: observe() before initial()");
    }
    m_->observe(step);
}

bool HysteresisPolicy::isolates_prefill(Phase phase, std::uint64_t pos, std::uint32_t tokens) const {
    return phase == Phase::prefill && pos + tokens >= static_cast<std::uint64_t>(m_->cfg.short_prompt_bypass_tokens);
}

Decisions HysteresisPolicy::tick(const Tick& tick) {
    if (!m_->started) {
        throw std::logic_error("HysteresisPolicy: tick() before initial()");
    }
    Impl& m = *m_;
    for (const ExpertRef& t : tick.transients) {
        if (t.layer >= m.layers || t.expert < 0 || t.expert >= static_cast<Expert>(m.experts)) {
            m.clear_marks();
            throw std::invalid_argument(
                "HysteresisPolicy: transient (" + std::to_string(t.layer) + ", " + std::to_string(t.expert) +
                ") out of range");
        }
        const auto r = static_cast<std::uint32_t>(m.index(t.layer, t.expert));
        if ((m.marks[r] & Impl::mark_transient) != 0) {
            m.clear_marks();
            throw std::invalid_argument(
                "HysteresisPolicy: transient (" + std::to_string(t.layer) + ", " + std::to_string(t.expert) +
                ") repeated");
        }
        m.mark_rec(r, Impl::mark_transient);
    }
    try {
        for (const Result& r : tick.results) {
            if (r.id < kFirstPrefetchId) {
                m.apply_promotion(r);
            } else {
                m.finish_host_result(r);
            }
        }
    } catch (...) {
        m.clear_marks();
        throw;
    }
    Decisions out;
    // Loaned residents are the explicitly yielded slots (VRAM-LOAN), so their pending Evictions survive an
    // isolated prefill tick that protects decode residents.
    m.process_loaned_evictions(out);
    if (m.isolated_prefill) {
        if (!m.commit_gc.empty()) {
            m.deferred_gc.insert(m.deferred_gc.end(), m.commit_gc.begin(), m.commit_gc.end());
            m.commit_gc.clear();
        }
        out.release.assign(tick.transients.begin(), tick.transients.end());
        out.madvise_cold_prefill = true;
        for (std::vector<Expert>& layer_hits : m.candidates) {
            layer_hits.clear();
        }
        m.clear_picked();
        m.clear_marks();
        m.isolated_prefill = false;
        return out;
    }
    m.counter += tick.tokens;
    if (m.counter >= static_cast<std::uint64_t>(m.cfg.decay_tokens)) {
        m.counter = 0;
        for (float& h : m.heat) {
            h *= m.cfg.decay;
        }
    }
    if (m.has_host()) {
        m.update_tails(out);
        m.process_gc(out);
    }
    m.admit_transients(tick, out);
    for (std::uint16_t l = 0; l < m.layers; ++l) {
        if (m.candidates[l].empty()) {
            continue;
        }
        if (m.pending[l] != 0 || m.loads_left[l] > 0 ||
            m.inflight.size() >= static_cast<std::size_t>(m.strata.max_inflight)) {
            m.candidates[l].clear();
            continue;
        }
        const int best = m.choose_candidate(l, false);
        if (best < 0) {
            m.candidates[l].clear();
            continue;
        }
        const double cand = static_cast<double>(m.heat[m.index(l, static_cast<Expert>(best))]);
        bool decided = false;
        if (m.spare[l] != 0) {
            Impl::Victim victim;
            if (m.choose_victim(l, victim) && m.passes(cand, static_cast<double>(victim.heat), false) &&
                m.prepare_demotion(l, static_cast<Expert>(best), victim, out)) {
                out.promote.push_back(m.promote(l, static_cast<Expert>(best), victim, false));
                decided = true;
            }
        }
        if (!decided) {
            const int loan_best = m.choose_candidate(l, true);
            if (loan_best >= 0) {
                const double loan_cand = static_cast<double>(m.heat[m.index(l, static_cast<Expert>(loan_best))]);
                int free_card = -1;
                for (std::size_t c = 0; c < m.cards; ++c) {
                    if (m.loaned_slots[c][l] - m.loaned_used[c][l] - m.loaned_inflight[c][l] > 0) {
                        free_card = static_cast<int>(c);
                        break;
                    }
                }
                Impl::Victim victim;
                bool have = false;
                if (free_card >= 0) {
                    victim = {-1, static_cast<std::uint8_t>(free_card), 0.0f};
                    have = true;
                } else {
                    have = m.choose_loaned_victim(l, victim);
                }
                if (have && m.passes(loan_cand, static_cast<double>(victim.heat), true)) {
                    out.promote.push_back(m.promote(l, static_cast<Expert>(loan_best), victim, true));
                }
            }
        }
        m.candidates[l].clear();
    }
    m.clear_picked();
    m.clear_marks();
    return out;
}

void HysteresisPolicy::set_loaned_capacity(
    std::span<const std::vector<std::int32_t>> slots_per_card_layer, float hysteresis, float min_gain) {
    Impl& m = *m_;
    bool any_positive = false;
    for (const std::vector<std::int32_t>& row : slots_per_card_layer) {
        for (const std::int32_t v : row) {
            if (v < 0) {
                throw std::invalid_argument("HysteresisPolicy: negative loaned slot count");
            }
            any_positive = any_positive || v > 0;
        }
    }
    const bool clearing = slots_per_card_layer.empty() || !any_positive;
    if (!clearing) {
        if (!(hysteresis >= 1.0f && std::isfinite(hysteresis) && hysteresis < 1e30f)) {
            bad_config("loaned hysteresis", "must be at least 1");
        }
        if (!(min_gain >= 0.0f && std::isfinite(min_gain) && min_gain < 1e30f)) {
            bad_config("loaned min_gain", "must be non-negative");
        }
    } else {
        hysteresis = m.cfg.loaned_hysteresis;
        min_gain = m.cfg.loaned_min_gain;
    }
    if (!m.started) {
        m.pending_loaned_counts.assign(slots_per_card_layer.begin(), slots_per_card_layer.end());
        m.pending_loaned_h = hysteresis;
        m.pending_loaned_g = min_gain;
        m.pending_loaned = true;
        return;
    }
    if (!slots_per_card_layer.empty()) {
        if (slots_per_card_layer.size() != m.cards) {
            throw std::invalid_argument("HysteresisPolicy: loaned slots for another number of cards");
        }
        for (const std::vector<std::int32_t>& row : slots_per_card_layer) {
            if (row.size() != m.layers) {
                throw std::invalid_argument("HysteresisPolicy: loaned slots for another number of layers");
            }
        }
    }
    m.apply_loaned_capacity(slots_per_card_layer, hysteresis, min_gain);
}

}  // namespace amiom::placement
