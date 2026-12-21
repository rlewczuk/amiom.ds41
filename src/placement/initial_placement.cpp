// SPDX-License-Identifier: Apache-2.0
//
// The initial placement of Strata's place_experts (MIT; THIRD_PARTY_NOTICES.md § Strata, strata_policy.cpp names the
// commit): slots L4452-4483, fill L4501-4507, spare L4508-4517, heat L4532-4538. The ttiom additions: the load order;
// the amiom ones (017-AMD-DS41/PLACEMENT-AND-STREAMING/WARM-START): 4 cards (EP4), given slot counts and pins.

#include "initial_placement.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

#include "amiom/placement/massive_experts.hpp"
#include "amiom/placement/usage_profile.hpp"

namespace amiom::placement::detail {

namespace {

// L4452-4483: an equal share of every layer's experts, then whole leftover slots, lowest layer first.
std::vector<int> strata_slots(const CardBudget& budgets, std::size_t layers, int n_exp) {
    const double budget = static_cast<double>(budgets.cache_bytes);
    double want = 0;
    for (const std::uint64_t b : budgets.slot_bytes) {
        want += static_cast<double>(b) * n_exp;
    }
    const double frac = want > 0 ? std::min(1.0, std::max(0.0, budget) / want) : 0.0;
    std::vector<int> slots(layers);
    for (std::size_t l = 0; l < layers; ++l) {
        const double unit = static_cast<double>(budgets.slot_bytes[l]);
        slots[l] = std::min(n_exp, static_cast<int>(std::floor(frac * n_exp)));
        while (slots[l] > 0 && unit * slots[l] > budget) {  // never more than fits
            --slots[l];
        }
    }
    double used = 0;
    for (std::size_t l = 0; l < layers; ++l) {
        used += static_cast<double>(budgets.slot_bytes[l]) * slots[l];
    }
    for (std::size_t l = 0; l < layers; ++l) {
        const double unit = static_cast<double>(budgets.slot_bytes[l]);
        while (slots[l] < n_exp && used + unit <= budget) {
            ++slots[l];
            used += unit;
        }
    }
    return slots;
}

}  // namespace

InitialPlacement place(const Budgets& all, const UsageProfile& profile, double heat_scale, const PlaceOptions& opt) {
    const std::size_t n = all.cards.size();
    if (n != 1 && n != 4) {
        throw std::invalid_argument("placement: budgets for " + std::to_string(n) + " cards, the policies run 1 or 4");
    }
    const std::size_t layers = profile.layers();
    const int n_exp = profile.experts();
    if (all.layers != layers || all.experts != n_exp) {
        throw std::invalid_argument(
            "placement: budgets for " + std::to_string(all.layers) + " x " + std::to_string(all.experts) +
            " experts, the profile has " + std::to_string(layers) + " x " + std::to_string(n_exp));
    }
    for (const CardBudget& card : all.cards) {
        if (card.slot_bytes.size() != layers) {
            throw std::invalid_argument(
                "placement: budgets for " + std::to_string(card.slot_bytes.size()) + " layers, the profile has " +
                std::to_string(layers));
        }
    }
    std::vector<std::vector<int>> slots(n);
    if (opt.card_slots.empty()) {
        for (std::size_t c = 0; c < n; ++c) {
            slots[c] = strata_slots(all.cards[c], layers, n_exp);
        }
        for (std::size_t l = 0; n > 1 && l < layers; ++l) {  // no layer holds more than all its experts
            for (;;) {
                int total = 0;
                std::size_t most = 0;
                for (std::size_t c = 0; c < n; ++c) {
                    total += slots[c][l];
                    most = slots[c][l] >= slots[most][l] ? c : most;
                }
                if (total <= n_exp) {
                    break;
                }
                --slots[most][l];
            }
        }
    } else {
        if (opt.card_slots.size() != n) {
            throw std::invalid_argument("placement: slot counts for another number of cards");
        }
        for (std::size_t c = 0; c < n; ++c) {
            if (opt.card_slots[c].size() != layers) {
                throw std::invalid_argument("placement: slot counts for another number of layers");
            }
            slots[c].assign(opt.card_slots[c].begin(), opt.card_slots[c].end());
        }
    }

    InitialPlacement out;
    out.cards.resize(n);
    out.heat.resize(layers * static_cast<std::size_t>(n_exp));
    out.pinned.assign(out.heat.size(), 0);
    struct Load {
        float heat;
        std::uint16_t layer;
        Expert expert;
        std::uint8_t card;
    };
    std::vector<Load> loads;
    std::vector<int> cap(n);
    for (std::size_t l = 0; l < layers; ++l) {
        const std::span<const std::uint64_t> counts = profile.counts(static_cast<std::uint16_t>(l));
        double sum = 0;  // L4532-4538: the profile as the starting heat, scaled to heat_scale a layer
        for (const std::uint64_t c : counts) {
            sum += static_cast<double>(c);
        }
        const double scale = sum > 0 ? heat_scale / sum : 0.0;
        float* heat = out.heat.data() + l * static_cast<std::size_t>(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            heat[e] = static_cast<float>(static_cast<double>(counts[e]) * scale);
        }
        // L4501-4517: the most-counted experts first (stable: lower ids on ties); one slot kept spare
        // by a layer with experts on both sides.
        std::vector<int> order(static_cast<std::size_t>(n_exp));
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return counts[a] > counts[b]; });
        const auto is_pin = [&](int e) {
            return opt.pin_massive &&
                   is_v41_massive_expert(
                       all.layers, all.experts, static_cast<std::uint16_t>(l), static_cast<Expert>(e));
        };
        const std::size_t pins =
            static_cast<std::size_t>(std::stable_partition(order.begin(), order.end(), is_pin) - order.begin());
        int total = 0;
        for (std::size_t c = 0; c < n; ++c) {
            total += slots[c][l];
        }
        int room = 0;
        for (std::size_t c = 0; c < n; ++c) {
            const bool spare = opt.keep_spare && slots[c][l] >= 2 && total < n_exp;
            out.cards[c].slots.push_back(static_cast<std::uint16_t>(slots[c][l]));
            out.cards[c].spare.push_back(spare ? 1 : 0);
            cap[c] = slots[c][l] - (spare ? 1 : 0);
            room += cap[c];
        }
        if (static_cast<std::size_t>(room) < pins) {
            throw std::invalid_argument(
                "placement: layer " + std::to_string(l) + " has room for " + std::to_string(room) +
                " experts, below its " + std::to_string(pins) + " pins");
        }
        const int fill = std::min(room, n_exp);
        for (int i = 0; i < fill; ++i) {
            std::size_t c = static_cast<std::size_t>(i) % n;  // round-robin in rank order, skipping full cards
            while (cap[c] == 0) {
                c = (c + 1) % n;
            }
            --cap[c];
            const int e = order[static_cast<std::size_t>(i)];
            if (static_cast<std::size_t>(i) < pins) {
                out.pinned[l * static_cast<std::size_t>(n_exp) + static_cast<std::size_t>(e)] = 1;
            }
            loads.push_back(
                {heat[e], static_cast<std::uint16_t>(l), static_cast<Expert>(e), static_cast<std::uint8_t>(c)});
        }
    }
    // ttiom: Strata places at load time; here the hottest load first, ties by layer, then expert.
    std::sort(loads.begin(), loads.end(), [](const Load& a, const Load& b) {
        if (a.heat != b.heat) {
            return a.heat > b.heat;
        }
        return a.layer != b.layer ? a.layer < b.layer : a.expert < b.expert;
    });
    std::uint32_t id = 1;
    for (const Load& load : loads) {
        out.cards[load.card].loads.push_back({id++, load.layer, load.expert, -1, load.card});
    }
    return out;
}

InitialPlacement place_for(
    const Budgets& budgets,
    const UsageProfile& profile,
    double heat_scale,
    bool keep_spare,
    const WarmStartConfig* warm) {
    if (warm == nullptr) {
        return place(budgets, profile, heat_scale, {.keep_spare = keep_spare});
    }
    WarmStartConfig config = *warm;
    config.keep_spare = keep_spare && warm->keep_spare;
    const SlotAllocation a = allocate_marginal_utility_slots(budgets, profile, config);
    return place(
        budgets,
        profile,
        heat_scale,
        {.keep_spare = config.keep_spare, .card_slots = a.card_slots, .pin_massive = config.pin_massive});
}

void check_step(
    const char* who, const LayerStep& step, std::uint16_t layers, std::uint16_t experts, std::uint16_t picks) {
    if (step.layer >= layers) {
        throw std::invalid_argument(std::string(who) + ": layer " + std::to_string(step.layer) + " out of range");
    }
    if (step.experts.size() != std::size_t{step.tokens} * picks) {
        throw std::invalid_argument(
            std::string(who) + ": " + std::to_string(step.experts.size()) + " picks for " +
            std::to_string(step.tokens) + " tokens of " + std::to_string(picks));
    }
    for (const Expert e : step.experts) {
        if (e >= experts) {
            throw std::invalid_argument(std::string(who) + ": expert " + std::to_string(e) + " out of range");
        }
    }
}

}  // namespace amiom::placement::detail
