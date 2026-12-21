// SPDX-License-Identifier: Apache-2.0

#include <stdexcept>
#include <string>

#include "initial_placement.hpp"
#include "amiom/placement/strata_policy.hpp"
#include "amiom/placement/warm_start.hpp"

namespace amiom::placement {

StaticPolicy::StaticPolicy(const StrataConfig& config) : config_(config) {}

Placement StaticPolicy::initial(const Budgets& budgets, const UsageProfile& profile) {
    return start(budgets, profile, nullptr);
}

Placement StaticPolicy::initial_warm(const Budgets& budgets, const UsageProfile& profile, const WarmStartConfig& warm) {
    return start(budgets, profile, &warm);
}

Placement StaticPolicy::start(const Budgets& budgets, const UsageProfile& profile, const WarmStartConfig* warm) {
    detail::InitialPlacement p = detail::place_for(budgets, profile, config_.heat_scale, false, warm);
    layers_ = budgets.layers;
    experts_ = budgets.experts;
    picks_ = budgets.picks;
    heat_ = std::move(p.heat);
    // The Host Cache holds the rank over the experts that are not Hot (all three tiers stay frozen).
    std::vector<std::uint8_t> hot(heat_.size(), 0);
    std::size_t loads = 0;
    for (const CardPlacement& c : p.cards) {
        for (const Promotion& load : c.loads) {
            hot[std::size_t{load.layer} * experts_ + static_cast<std::size_t>(load.expert)] = 1;
        }
        loads += c.loads.size();
    }
    Placement out{
        .cards = std::move(p.cards),
        .host_loads = warm == nullptr ? host_loads(budgets.host, heat_, hot, experts_)
                                      : expert_major_fill_order(budgets.host, heat_, hot, budgets.layers, experts_)};
    outstanding_.assign(loads, 1);
    host_outstanding_.assign(out.host_loads.size(), 1);
    started_ = true;
    return out;
}

void StaticPolicy::observe(const LayerStep& step) {
    if (!started_) {
        throw std::logic_error("StaticPolicy: observe() before initial()");
    }
    detail::check_step("StaticPolicy", step, layers_, experts_, picks_);
}

Decisions StaticPolicy::tick(const Tick& tick) {
    if (!started_) {
        throw std::logic_error("StaticPolicy: tick() before initial()");
    }
    for (const Result& r : tick.results) {
        const bool host = r.id >= kFirstPrefetchId;
        std::vector<std::uint8_t>& open = host ? host_outstanding_ : outstanding_;
        const std::uint64_t i = host ? r.id - kFirstPrefetchId : std::uint64_t{r.id} - 1;
        if (r.id == 0 || i >= open.size() || open[i] == 0) {
            throw std::logic_error("StaticPolicy: unknown or repeated Result id " + std::to_string(r.id));
        }
        open[i] = 0;
    }
    Decisions out;
    out.release.assign(tick.transients.begin(), tick.transients.end());
    return out;
}

}  // namespace amiom::placement
