// SPDX-License-Identifier: Apache-2.0

// The 80 massive DeepSeek-V4.1-Flash (layer, expert) pairs that the warm start pins in the Expert Cache
// (017-AMD-DS41/PLACEMENT-AND-STREAMING/WARM-START): the K_MASSIVE table of
// src.ref/deepseek-v4.1-flash-r9700-affinity/crates/aff-placement/src/expert_heat.rs:61-142, which mirrors
// static_placement.hip:40-58 (kMassive[74] + kMassiveTail[5] + (39, 382)), sorted by (layer, expert).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "amiom/placement/policy.hpp"

namespace amiom::placement {

inline constexpr std::array<ExpertRef, 80> kV41MassiveExperts{{
    {0, 79},   {1, 382},  {2, 222},  {8, 237},  {10, 102}, {14, 199}, {15, 355}, {16, 3},   {17, 311}, {18, 350},
    {19, 370}, {20, 180}, {21, 320}, {22, 121}, {23, 268}, {24, 339}, {25, 244}, {26, 157}, {26, 170}, {27, 223},
    {28, 7},   {29, 243}, {30, 50},  {31, 280}, {31, 370}, {33, 332}, {34, 344}, {35, 316}, {35, 364}, {36, 7},
    {36, 53},  {36, 335}, {36, 370}, {37, 123}, {37, 127}, {37, 224}, {37, 288}, {37, 290}, {38, 67},  {38, 100},
    {38, 121}, {38, 173}, {38, 222}, {38, 239}, {38, 250}, {38, 383}, {39, 4},   {39, 7},   {39, 12},  {39, 13},
    {39, 33},  {39, 62},  {39, 82},  {39, 83},  {39, 87},  {39, 92},  {39, 103}, {39, 105}, {39, 118}, {39, 119},
    {39, 139}, {39, 178}, {39, 180}, {39, 182}, {39, 188}, {39, 190}, {39, 229}, {39, 269}, {39, 307}, {39, 312},
    {39, 318}, {39, 331}, {39, 350}, {39, 351}, {39, 356}, {39, 359}, {39, 366}, {39, 375}, {39, 378}, {39, 382},
}};

namespace detail {
constexpr bool massive_less(const ExpertRef& a, std::uint16_t layer, Expert expert) {
    return a.layer != layer ? a.layer < layer : a.expert < expert;
}
constexpr bool massive_sorted() {
    for (std::size_t i = 1; i < kV41MassiveExperts.size(); ++i) {
        if (!massive_less(kV41MassiveExperts[i - 1], kV41MassiveExperts[i].layer, kV41MassiveExperts[i].expert)) {
            return false;
        }
    }
    return true;
}
}  // namespace detail

static_assert(detail::massive_sorted(), "kV41MassiveExperts must be sorted and unique");

// Whether (layer, expert) is one of kV41MassiveExperts; always false unless the geometry is V4.1's 40 x 384.
constexpr bool is_v41_massive_expert(std::uint16_t layers, std::uint16_t experts, std::uint16_t layer, Expert expert) {
    if (layers != 40 || experts != 384) {
        return false;
    }
    std::size_t lo = 0, hi = kV41MassiveExperts.size();  // binary search for the first entry not below
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (detail::massive_less(kV41MassiveExperts[mid], layer, expert)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo < kV41MassiveExperts.size() && kV41MassiveExperts[lo] == ExpertRef{layer, expert};
}

// The number of kV41MassiveExperts in `layer` at V4.1's geometry, else 0.
constexpr std::uint16_t v41_massive_in_layer(std::uint16_t layers, std::uint16_t experts, std::uint16_t layer) {
    if (layers != 40 || experts != 384) {
        return 0;
    }
    std::uint16_t n = 0;
    for (const ExpertRef& r : kV41MassiveExperts) {
        n += r.layer == layer ? 1 : 0;
    }
    return n;
}

}  // namespace amiom::placement
