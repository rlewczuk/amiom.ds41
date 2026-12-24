// SPDX-License-Identifier: Apache-2.0

// Pure-host report PODs shared between amiom_engine and future GPU/host-cache components
// without coupling engine headers to hostcache/ or moe/ device headers.

#pragma once

#include <cstdint>
#include <optional>

#include "amiom/placement/policy.hpp"

namespace amiom {

// The Host Cache fill's end, emitted as the host_cache_loaded event.
struct HostCacheLoadReport {
    double ms;              // from start_fill to the call of done
    std::uint32_t experts;  // assigned loads done
    std::uint32_t failed;   // assigned loads failed or cancelled
    std::uint64_t bytes;    // of the done ones, whoever submitted them
    std::optional<std::uint32_t> collapse_chunks_failed{};
    std::optional<std::uint64_t> thp_mapped_bytes{};
    std::optional<std::uint64_t> anon_huge_bytes{};
};

// A Promotion's Result as MoE saw it: engine debug diag payload.
struct PromotionReport {
    std::uint32_t id;
    std::uint16_t layer;
    placement::Expert expert;
    bool copy;       // a landed Host copy existed at its tick
    bool from_host;  // MoE passed that copy to the Expert Cache
    placement::Result::Status status;
    bool duplicate;  // the expert's Host slot's duplicate flag after set_hot; false without a slot
};

}  // namespace amiom
