// SPDX-License-Identifier: Apache-2.0

#include "amiom/moe/cost_model.hpp"

#include <algorithm>
#include <cmath>

namespace amiom::moe {

CostFilter::CostFilter(std::uint8_t shift_up, std::uint8_t shift_down) noexcept :
    shift_up_(std::clamp<std::uint8_t>(shift_up, 1, kMaxPending)),
    shift_down_(std::clamp<std::uint8_t>(shift_down, 1, kMaxPending)) {}

void CostFilter::reset(double initial) noexcept {
    value_ = (std::isfinite(initial) && initial > 0.0) ? initial : 0.0;
    pending_count_ = 0;
    pending_sign_ = 0;
}

double CostFilter::observe(double us) noexcept {
    if (!std::isfinite(us) || !(us > 0.0)) {
        return value_;
    }
    if (!(value_ > 0.0)) {
        value_ = us;
        pending_count_ = 0;
        pending_sign_ = 0;
        return value_;
    }
    const double hi = value_ * kDeadBandRatio;
    const double lo = value_ / kDeadBandRatio;
    const std::int8_t sign = us > hi ? std::int8_t{1} : (us < lo ? std::int8_t{-1} : std::int8_t{0});
    if (sign == 0) {
        pending_count_ = 0;
        pending_sign_ = 0;
        value_ = 0.9 * value_ + 0.1 * us;
        return value_;
    }
    if (sign != pending_sign_) {
        pending_sign_ = sign;
        pending_count_ = 0;
    }
    if (pending_count_ < kMaxPending) {
        pending_[static_cast<std::size_t>(pending_count_++)] = us;
    }
    const std::uint8_t needed = sign > 0 ? shift_up_ : shift_down_;
    if (pending_count_ >= needed) {
        std::sort(pending_.begin(), pending_.begin() + pending_count_);
        const std::size_t mid = static_cast<std::size_t>(pending_count_) / 2u;
        value_ = (pending_count_ & 1u) != 0u ? pending_[mid]
                                             : pending_[mid - 1u] + 0.5 * (pending_[mid] - pending_[mid - 1u]);
        pending_count_ = 0;
        pending_sign_ = 0;
    }
    return value_;
}

CostModelSeeds CostModelSeeds::gpu4() {
    CostModelSeeds s;
    s.h2d_4gpu_gbps = 61.7;
    return s;
}

CostModelSeeds CostModelSeeds::gpu3() {
    CostModelSeeds s;
    s.h2d_4gpu_gbps = 70.2;
    return s;
}

}  // namespace amiom::moe
