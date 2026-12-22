// SPDX-License-Identifier: Apache-2.0

// HysteresisPolicy (017-AMD-DS41/PLACEMENT-AND-STREAMING/LIVE-POLICY): the live scan-resistant placement policy,
// parameterized by "hysteresis" (decayed-frequency admission), "colibri" (the widened integer-margin preset) and
// pure "lru". It keeps its own multi-card Expert Cache and Host Cache mirror, sharing WARM-START's initial placement
// and fill helpers.

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "amiom/placement/config.hpp"
#include "amiom/placement/policy.hpp"

namespace amiom::placement {

class HysteresisPolicy final : public Policy {
public:
    explicit HysteresisPolicy(
        const StrataConfig& strata = {},
        const TieredConfig& tiered = {},
        const HysteresisConfig& hysteresis = {},
        std::string_view mode = "hysteresis",
        bool route_prior = false,
        bool route_tail_skip = false);
    ~HysteresisPolicy() override;
    std::string_view name() const override;
    using Policy::initial;
    Placement initial(const Budgets&, const UsageProfile&) override;
    void observe(const LayerStep&) override;
    bool isolates_prefill(Phase phase, std::uint64_t pos, std::uint32_t tokens) const override;
    Decisions tick(const Tick&) override;
    std::span<const float> heat() const override;
    void set_loaned_capacity(
        std::span<const std::vector<std::int32_t>> slots_per_card_layer, float hysteresis, float min_gain) override;

protected:
    Placement initial_warm(const Budgets&, const UsageProfile&, const WarmStartConfig&) override;

private:
    struct Impl;
    std::unique_ptr<Impl> m_;
    std::string mode_;
};

}  // namespace amiom::placement
