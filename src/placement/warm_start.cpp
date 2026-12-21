// SPDX-License-Identifier: Apache-2.0
//
// The warm start's free functions (warm_start.hpp): the marginal-utility slot allocator after Abyss
// (src.ref/Abyss/src/core/glm_fast_path.cu:1750-1935) and colibri's expert-major cold Fill (src.ref/colibri/c/tier.h).

#include "amiom/placement/warm_start.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "amiom/placement/massive_experts.hpp"
#include "amiom/placement/usage_profile.hpp"

namespace amiom::placement {

namespace {

// Per layer: the profile counts sorted descending over the layer's sum; all zeros for a layer without counts.
std::vector<std::vector<double>> layer_shares(const UsageProfile& profile) {
    std::vector<std::vector<double>> out(profile.layers());
    for (std::uint16_t l = 0; l < profile.layers(); ++l) {
        const std::span<const std::uint64_t> counts = profile.counts(l);
        std::vector<std::uint64_t> sorted(counts.begin(), counts.end());
        std::sort(sorted.begin(), sorted.end(), std::greater<>());
        double sum = 0;
        for (const std::uint64_t c : sorted) {
            sum += static_cast<double>(c);
        }
        out[l].resize(sorted.size(), 0.0);
        if (sum > 0) {
            for (std::size_t j = 0; j < sorted.size(); ++j) {
                out[l][j] = static_cast<double>(sorted[j]) / sum;
            }
        }
    }
    return out;
}

double miss_of(std::span<const double> miss_ms, std::size_t l) { return miss_ms.empty() ? 1.0 : miss_ms[l]; }

}  // namespace

SlotAllocation allocate_marginal_utility_slots(
    const Budgets& budgets, const UsageProfile& profile, const WarmStartConfig& config) {
    const std::size_t n = budgets.cards.size();
    if (n != 1 && n != 4) {
        throw std::invalid_argument("warm start: budgets for " + std::to_string(n) + " cards, the policies run 1 or 4");
    }
    const std::uint16_t layers = budgets.layers;
    const std::uint16_t experts = budgets.experts;
    if (profile.layers() != layers || profile.experts() != experts) {
        throw std::invalid_argument(
            "warm start: budgets for " + std::to_string(layers) + " x " + std::to_string(experts) +
            " experts, the profile has " + std::to_string(profile.layers()) + " x " +
            std::to_string(profile.experts()));
    }
    const std::vector<std::uint64_t>& bytes = budgets.cards[0].slot_bytes;
    for (const CardBudget& c : budgets.cards) {
        if (c.slot_bytes.size() != layers || c.slot_bytes != bytes) {
            throw std::invalid_argument("warm start: every card needs the same slot bytes, one per layer");
        }
    }
    if (!config.expected_miss_ms.empty()) {
        if (config.expected_miss_ms.size() != layers) {
            throw std::invalid_argument(
                "warm start: " + std::to_string(config.expected_miss_ms.size()) + " expected miss times for " +
                std::to_string(layers) + " layers");
        }
        for (const double ms : config.expected_miss_ms) {
            if (!std::isfinite(ms) || ms < 0) {
                throw std::invalid_argument("warm start: an expected miss time is negative or not finite");
            }
        }
    }
    // Each card's room: its whole Expert Cache (the VRAM ledger has already left the Drafter out of it).
    std::vector<std::uint64_t> room(n), used(n, 0);
    for (std::size_t c = 0; c < n; ++c) {
        room[c] = budgets.cards[c].cache_bytes;
    }

    SlotAllocation out;
    out.slots.assign(layers, 0);
    out.floors.assign(layers, 0);
    const auto card_of = [&](std::size_t l, std::size_t j) { return (l + j) % n; };
    const auto fits = [&](std::size_t l) {
        return out.slots[l] < experts && used[card_of(l, out.slots[l])] + bytes[l] <= room[card_of(l, out.slots[l])];
    };
    const auto add = [&](std::size_t l) {
        used[card_of(l, out.slots[l])] += bytes[l];
        ++out.slots[l];
    };
    const std::uint32_t spares = config.keep_spare ? static_cast<std::uint32_t>(n) : 0;
    for (std::uint16_t l = 0; l < layers; ++l) {
        const std::uint32_t pins = config.pin_massive ? v41_massive_in_layer(layers, experts, l) : 0;
        out.floors[l] = static_cast<std::uint16_t>(std::min<std::uint32_t>(experts, budgets.picks + spares + pins));
        while (out.slots[l] < out.floors[l]) {
            if (!fits(l)) {
                throw std::invalid_argument(
                    "warm start: the per-layer floors do not fit the Expert Cache (layer " + std::to_string(l) +
                    " needs " + std::to_string(out.floors[l]) + " slots)");
            }
            add(l);
        }
    }

    const std::vector<std::vector<double>> share = layer_shares(profile);
    bool any = false;
    for (const std::vector<double>& s : share) {
        any = any || (!s.empty() && s[0] > 0);
    }
    if (config.uniform_slots || !any) {
        for (;;) {  // the next slot to the layer with the fewest, the lowest layer on ties
            int pick = -1;
            for (std::uint16_t l = 0; l < layers; ++l) {
                if (fits(l) && (pick < 0 || out.slots[l] < out.slots[static_cast<std::size_t>(pick)])) {
                    pick = l;
                }
            }
            if (pick < 0) {
                break;
            }
            add(static_cast<std::size_t>(pick));
        }
    } else {
        using Entry = std::tuple<double, int>;  // (gain, -layer): the highest gain, then the lowest layer
        std::priority_queue<Entry> heap;
        const auto gain = [&](std::size_t l) {
            return share[l][out.slots[l]] * miss_of(config.expected_miss_ms, l) / static_cast<double>(bytes[l]);
        };
        for (std::uint16_t l = 0; l < layers; ++l) {
            if (bytes[l] > 0 && out.slots[l] < experts) {
                heap.emplace(gain(l), -static_cast<int>(l));
            }
        }
        while (!heap.empty()) {
            const std::size_t l = static_cast<std::size_t>(-std::get<1>(heap.top()));
            heap.pop();
            if (!fits(l)) {
                continue;  // its next card is full for good: the layer is done
            }
            add(l);
            if (out.slots[l] < experts) {
                heap.emplace(gain(l), -static_cast<int>(l));
            }
        }
    }
    out.card_slots.assign(n, std::vector<std::uint16_t>(layers, 0));
    for (std::uint16_t l = 0; l < layers; ++l) {
        for (std::size_t j = 0; j < out.slots[l]; ++j) {
            ++out.card_slots[card_of(l, j)][l];
        }
    }
    return out;
}

Placement Policy::initial_warm(const Budgets&, const UsageProfile&, const WarmStartConfig&) {
    throw std::logic_error("placement: policy " + std::string(name()) + " has no warm start");
}

double expected_ms_saved(
    const UsageProfile& profile, std::span<const std::uint16_t> slots, std::span<const double> miss_ms) {
    if (slots.size() != profile.layers() || (!miss_ms.empty() && miss_ms.size() != profile.layers())) {
        throw std::invalid_argument("expected_ms_saved: one slot count (and miss time) per layer");
    }
    const std::vector<std::vector<double>> share = layer_shares(profile);
    double total = 0;
    for (std::size_t l = 0; l < slots.size(); ++l) {
        double covered = 0;
        for (std::size_t j = 0; j < slots[l] && j < share[l].size(); ++j) {
            covered += share[l][j];
        }
        total += covered * miss_of(miss_ms, l);
    }
    return total;
}

std::vector<Prefetch> expert_major_fill_order(
    const HostBudget& budget,
    std::span<const float> heat,
    std::span<const std::uint8_t> skip,
    std::uint16_t layers,
    std::uint16_t experts,
    std::uint32_t first_id) {
    std::vector<Prefetch> out;
    if (budget.classes.empty()) {
        return out;
    }
    const std::size_t records = budget.record_class.size();
    if (heat.size() != records || (!skip.empty() && skip.size() != records) || experts == 0 ||
        records != std::size_t{layers} * experts) {
        throw std::invalid_argument(
            "expert_major_fill_order: " + std::to_string(heat.size()) + " heat values and " +
            std::to_string(skip.size()) + " skip marks for " + std::to_string(records) + " records of " +
            std::to_string(layers) + " x " + std::to_string(experts) + " experts");
    }
    for (std::size_t i = 0; i < records; ++i) {
        if (budget.record_class[i] >= budget.classes.size()) {
            throw std::invalid_argument(
                "expert_major_fill_order: record " + std::to_string(i) + " of class " +
                std::to_string(budget.record_class[i]) + " out of range");
        }
    }
    std::vector<std::uint32_t> left(budget.classes.size());
    for (std::size_t c = 0; c < left.size(); ++c) {
        const HostClass& k = budget.classes[c];
        left[c] = k.slots > k.reserve_floor ? k.slots - k.reserve_floor : 0;
    }
    // Per layer, its experts hottest first, ties to the lower expert.
    std::vector<std::vector<Expert>> rank(layers, std::vector<Expert>(experts));
    for (std::size_t l = 0; l < layers; ++l) {
        std::iota(rank[l].begin(), rank[l].end(), Expert{0});
        const float* h = heat.data() + l * experts;
        std::stable_sort(rank[l].begin(), rank[l].end(), [&](Expert a, Expert b) { return h[a] > h[b]; });
    }
    for (std::size_t r = 0; r < experts; ++r) {
        for (std::size_t l = 0; l < layers; ++l) {
            const std::size_t i = l * experts + static_cast<std::size_t>(rank[l][r]);
            const std::uint8_t c = budget.record_class[i];
            if ((!skip.empty() && skip[i] != 0) || left[c] == 0) {
                continue;
            }
            --left[c];
            out.push_back(
                {.id = first_id + static_cast<std::uint32_t>(out.size()),
                 .layer = static_cast<std::uint16_t>(l),
                 .expert = rank[l][r]});
        }
    }
    return out;
}

}  // namespace amiom::placement
