// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>

namespace amiom::engine {

enum class RebarP2pTransport : std::uint8_t {
    none,
    coherent_shm,
    peer_vram_uncached,
};

struct RebarStartupReport {
    nlohmann::json diag;
    std::optional<std::string> warning_message;
};

[[nodiscard]] RebarStartupReport build_rebar_startup_report(
    int world_size, std::span<const bool> large_bar_flags, RebarP2pTransport active_transport);

}  // namespace amiom::engine
