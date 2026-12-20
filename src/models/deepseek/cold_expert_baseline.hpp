// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

#include "amiom/model/cold_expert_hook.hpp"

namespace amiom::model::detail {

inline constexpr int kMinBaselineStagingSlots = 1;
inline constexpr int kMaxBaselineStagingSlots = 8;

void validate_baseline_cold_expert_config(const BaselineColdExpertConfig& cfg);

}  // namespace amiom::model::detail
