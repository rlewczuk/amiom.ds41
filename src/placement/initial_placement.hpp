// SPDX-License-Identifier: Apache-2.0

// Strata's initial placement, shared by StrataPolicy, StaticPolicy and TieredPolicy (through HotTier), on 1 or 4
// cards, with the warm start's slot counts and massive pins as options.

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "amiom/placement/policy.hpp"
#include "amiom/placement/warm_start.hpp"

namespace amiom::placement::detail {

struct InitialPlacement {
    std::vector<CardPlacement> cards;  // in Budgets::cards' order; ids from 1 across all cards, in load order
    std::vector<float> heat;           // the profile scaled to heat_scale per layer, layer-major
    std::vector<std::uint8_t> pinned;  // per (layer, expert), layer-major: 1 = a pinned massive expert (loaded)
};

struct PlaceOptions {
    bool keep_spare = true;
    // [card][layer] slot counts (the warm start's); empty: Strata's arithmetic on each card's own budget.
    std::span<const std::vector<std::uint16_t>> card_slots{};
    bool pin_massive = false;  // load kV41MassiveExperts first (only at the 40 x 384 geometry)
};

// Every layer's experts in profile rank (pins first with pin_massive), assigned in that order round-robin
// card = rank % cards, skipping cards whose slots (less the spare) are full. Throws std::invalid_argument when the
// budgets have other than 1 or 4 cards, their dimensions (layers, experts, per-layer slot bytes) differ from the
// profile's, card_slots has the wrong shape, or a layer's slots cannot hold its pins.
InitialPlacement place(const Budgets&, const UsageProfile&, double heat_scale, const PlaceOptions&);

// The policies' start: with `warm`, allocate_marginal_utility_slots' card slots and its pins (keep_spare only when
// both ask for it); without, place() with Strata's arithmetic and no pins.
InitialPlacement place_for(
    const Budgets&, const UsageProfile&, double heat_scale, bool keep_spare, const WarmStartConfig* warm);

// Throws std::invalid_argument naming `who` unless the step's layer, experts and pick count fit the budgets.
void check_step(const char* who, const LayerStep&, std::uint16_t layers, std::uint16_t experts, std::uint16_t picks);

}  // namespace amiom::placement::detail
