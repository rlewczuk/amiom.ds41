// SPDX-License-Identifier: Apache-2.0

// The warm start of the Placement Policy (017-AMD-DS41/PLACEMENT-AND-STREAMING/WARM-START): marginal-utility
// per-layer Expert Cache slot counts on 1 or 4 cards (EP4 inside TP4), the 80 massive V4.1 pins, and the expert-major
// Host Cache Fill. Policy::initial(budgets, profile, WarmStartConfig) runs it; the 2-argument initial() stays the
// legacy start (no pins, Strata's slot arithmetic, rank-order Fill).

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "amiom/placement/policy.hpp"

namespace amiom::placement {

class UsageProfile;

struct WarmStartConfig {
    bool pin_massive = true;     // pin kV41MassiveExperts (only at the 40 x 384 geometry)
    bool uniform_slots = false;  // equal slot counts per layer instead of the marginal-utility allocation
    bool keep_spare = true;      // one free slot per card and layer for swaps (StaticPolicy never keeps one)
    std::vector<double> expected_miss_ms{};  // per layer: the critical-path ms a miss costs; empty: 1.0 each
};

struct SlotAllocation {
    std::vector<std::uint16_t> slots;                    // per layer, all cards, the spares included
    std::vector<std::uint16_t> floors;                   // per layer: min(experts, picks + spares + pins)
    std::vector<std::vector<std::uint16_t>> card_slots;  // [card][layer]: slot j of layer l lives on (l + j) % cards
};

// Greedy per-layer slot counts (Abyss glm_fast_path.cu:1750-1935): from each layer's floor, the next slot goes to the
// layer of the highest share[l][j] · expected_miss_ms[l] / slot_bytes[l], where share[l] is the layer's profile counts
// sorted descending over their sum and j the layer's slot count (ties to the lower layer), while slot j's card,
// (l + j) % cards, has room in its cache_bytes. cache_bytes is the card's Expert Cache as the VRAM ledger splits it
// (engine::split_vram's card_expert_cache), the Drafter's (DSpark) VRAM already left out: VramModel::drafter is the
// Drafter reserve's one owner, and the allocator takes nothing more off. uniform_slots, or a profile
// with no counts at all: the same floors, then each next slot to the layer with the fewest (the lowest on ties) while
// it fits. std::invalid_argument
// when the cards are not 1 or 4, their slot bytes differ, the profile's dimensions differ from the budgets',
// expected_miss_ms is neither empty nor one non-negative finite value per layer, or the floors do not fit.
SlotAllocation allocate_marginal_utility_slots(const Budgets&, const UsageProfile&, const WarmStartConfig&);

// The expected critical-path ms saved per profile-weighted token by `slots` per layer: Σ_l Σ_{j < slots[l]} share[l][j]
// · miss_ms[l] (miss_ms empty: 1.0), with share as above.
double expected_ms_saved(const UsageProfile&, std::span<const std::uint16_t> slots, std::span<const double> miss_ms);

// colibri's expert-major cold Fill (src.ref/colibri/c/tier.h): each layer ranked by heat, hottest first (ties to the
// lower expert); then rank r = 0..experts-1 outer, layer l = 0..layers-1 inner, every (l, rank r) that `skip` does not
// mark and whose class still has room below slots − reserve_floor, with ids first_id, first_id + 1, …. So every layer
// receives its hottest Host Variants before any layer fills its cold tail. Empty when budget.classes is.
// std::invalid_argument as host_loads, or when heat is not layers · experts long.
std::vector<Prefetch> expert_major_fill_order(
    const HostBudget& budget,
    std::span<const float> heat,
    std::span<const std::uint8_t> skip,
    std::uint16_t layers,
    std::uint16_t experts,
    std::uint32_t first_id = kFirstPrefetchId);

}  // namespace amiom::placement
