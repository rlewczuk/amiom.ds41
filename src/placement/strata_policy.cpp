// SPDX-License-Identifier: Apache-2.0
//
// A port of Strata's DeepSeek-V4.1 Expert Cache policy (MIT; THIRD_PARTY_NOTICES.md
// § Strata): https://github.com/Niko1221/Strata at commit
// 46c152a1310f77cd2f0ce2c7cd213962df14fe83, src/dsv41/ds4_model.cu:
// - the constants, L1108-1114;
// - the initial placement of place_experts (initial_placement.cpp): slots L4452-4483,
//   fill L4501-4507, spare L4508-4517, heat L4532-4538;
// - the Expert Cache part of cache_tick_swaps, L7000-7107;
// - the heat updates of the decode lane L7264-7281, the windows L10196-10204
//   and the chunked prompt L8176-8184.
// The ttiom additions (002-ENGINE/POLICY/spec.md § StrataPolicy): the load order,
// initial loads gating a layer's swaps, and empty slots as victims of heat 0.
// test/placement/strata_oracle.py transcribes the same lines.

#include "amiom/placement/strata_policy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

#include "hot_tier.hpp"
#include "amiom/placement/hysteresis_policy.hpp"
#include "amiom/placement/tiered_policy.hpp"
#include "amiom/placement/usage_profile.hpp"
#include "amiom/placement/warm_start.hpp"

namespace amiom::placement {

StrataPolicy::StrataPolicy(const StrataConfig& config) : tier_(std::make_unique<detail::HotTier>(config)) {}

StrataPolicy::~StrataPolicy() = default;

Placement StrataPolicy::initial(const Budgets& budgets, const UsageProfile& profile) {
    return start(budgets, profile, nullptr);
}

Placement StrataPolicy::initial_warm(const Budgets& budgets, const UsageProfile& profile, const WarmStartConfig& warm) {
    return start(budgets, profile, &warm);
}

Placement StrataPolicy::start(const Budgets& budgets, const UsageProfile& profile, const WarmStartConfig* warm) {
    Placement out{.cards = tier_->initial(budgets, profile, warm)};
    // The rank over every expert, Hot ones included, so a demoted Hot Expert keeps its RAM copy; the warm start fills
    // it expert-major.
    out.host_loads = warm == nullptr
                         ? host_loads(budgets.host, tier_->heat(), {}, budgets.experts)
                         : expert_major_fill_order(budgets.host, tier_->heat(), {}, budgets.layers, budgets.experts);
    host_outstanding_.assign(out.host_loads.size(), 1);
    started_ = true;
    return out;
}

std::span<const float> StrataPolicy::heat() const { return tier_->heat(); }

void StrataPolicy::observe(const LayerStep& step) {
    if (!started_) {
        throw std::logic_error("StrataPolicy: observe() before initial()");
    }
    tier_->observe("StrataPolicy", step);
}

Decisions StrataPolicy::tick(const Tick& tick) {
    if (!started_) {
        throw std::logic_error("StrataPolicy: tick() before initial()");
    }
    for (const Result& r : tick.results) {
        if (r.id < kFirstPrefetchId) {
            (void)tier_->apply("StrataPolicy", r);
            continue;
        }
        // A Host Cache load: never admits, evicts or prefetches, so nothing follows.
        const std::uint64_t i = r.id - kFirstPrefetchId;
        if (i >= host_outstanding_.size() || host_outstanding_[i] == 0) {
            throw std::logic_error("StrataPolicy: unknown or repeated Result id " + std::to_string(r.id));
        }
        host_outstanding_[i] = 0;
    }
    (void)tier_->decay(tick.tokens);
    Decisions out;
    out.release.assign(tick.transients.begin(), tick.transients.end());
    for (std::uint16_t l = 0; l < tier_->layers(); ++l) {  // L7086-7107: ascending layers, under max_inflight
        if (const auto swap = tier_->eligible(l); swap && !tier_->inflight_full()) {
            out.promote.push_back(tier_->promote(*swap));
        }
    }
    return out;
}

std::unique_ptr<Policy> make_policy(const Config& config) {
    if (config.policy == "tiered") {
        return std::make_unique<TieredPolicy>(config.strata, config.tiered);
    }
    if (config.policy == "static") {
        return std::make_unique<StaticPolicy>(config.strata);
    }
    if (config.policy == "strata") {
        return std::make_unique<StrataPolicy>(config.strata);
    }
    if (config.policy == "hysteresis" || config.policy == "colibri" || config.policy == "lru") {
        return std::make_unique<HysteresisPolicy>(
            config.strata, config.tiered, config.hysteresis, config.policy, config.route_prior, config.route_tail_skip);
    }
    throw std::invalid_argument("placement: unknown policy " + config.policy);
}

}  // namespace amiom::placement
