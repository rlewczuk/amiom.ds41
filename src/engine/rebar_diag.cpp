// SPDX-License-Identifier: Apache-2.0

#include "engine/rebar_diag.hpp"

#include <algorithm>
#include <string>
#include <string_view>

namespace amiom::engine {

namespace {

[[nodiscard]] std::string_view transport_name(RebarP2pTransport transport) noexcept {
    switch (transport) {
        case RebarP2pTransport::none: return "none";
        case RebarP2pTransport::coherent_shm: return "coherent_shm";
        case RebarP2pTransport::peer_vram_uncached: return "peer_vram_uncached";
    }
    return "none";
}

}  // namespace

RebarStartupReport build_rebar_startup_report(
    int world_size, std::span<const bool> large_bar_flags, RebarP2pTransport active_transport) {
    const bool all_large_bar = !large_bar_flags.empty() &&
                               std::all_of(large_bar_flags.begin(), large_bar_flags.end(), [](bool v) { return v; });

    nlohmann::json flags_json = nlohmann::json::array();
    for (const bool flag : large_bar_flags) {
        flags_json.push_back(flag);
    }

    const std::string_view transport_str = transport_name(active_transport);

    RebarStartupReport report;
    report.diag = nlohmann::json{
        {"rebar",
         {{"world_size", world_size},
          {"all_large_bar", all_large_bar},
          {"large_bar", std::move(flags_json)},
          {"p2p_transport", transport_str}}}};

    if (world_size > 1 && (!all_large_bar || active_transport != RebarP2pTransport::peer_vram_uncached)) {
        report.warning_message =
            "Resizable BAR (Large BAR) or direct P2P is inactive (p2p_transport=" + std::string(transport_str) +
            "); enable Resizable BAR / Above 4G Decoding in BIOS for full-duplex P2P and PeerVramUncached all-reduce";
    }

    return report;
}

}  // namespace amiom::engine
