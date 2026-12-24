// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>
#include <cstdlib>

#include <array>
#include <nlohmann/json.hpp>
#include <string>

#include "engine/rebar_diag.hpp"

namespace {

using amiom::engine::build_rebar_startup_report;
using amiom::engine::RebarP2pTransport;
using nlohmann::json;

}  // namespace

TEST_SUITE("rebar_diag") {
    TEST_CASE("4-GPU all ReBAR ON with PeerVramUncached emits diag and no warning") {
        const std::array<bool, 4> flags{true, true, true, true};
        const auto report = build_rebar_startup_report(4, flags, RebarP2pTransport::peer_vram_uncached);

        REQUIRE(report.diag.contains("rebar"));
        const json& rebar = report.diag.at("rebar");
        CHECK(rebar.at("world_size") == 4);
        CHECK(rebar.at("all_large_bar") == true);
        CHECK(rebar.at("large_bar") == json::array({true, true, true, true}));
        CHECK(rebar.at("p2p_transport") == "peer_vram_uncached");
        CHECK_FALSE(report.warning_message.has_value());
    }

    TEST_CASE("4-GPU all ReBAR OFF with CoherentShm emits BIOS ReBAR warning") {
        const std::array<bool, 4> flags{false, false, false, false};
        const auto report = build_rebar_startup_report(4, flags, RebarP2pTransport::coherent_shm);

        const json& rebar = report.diag.at("rebar");
        CHECK(rebar.at("world_size") == 4);
        CHECK(rebar.at("all_large_bar") == false);
        CHECK(rebar.at("large_bar") == json::array({false, false, false, false}));
        CHECK(rebar.at("p2p_transport") == "coherent_shm");
        REQUIRE(report.warning_message.has_value());
        if (!(report.warning_message)) {
            std::abort();
        }
        CHECK(report.warning_message->find('\n') == std::string::npos);
        CHECK(report.warning_message->find("Resizable BAR") != std::string::npos);
        CHECK(report.warning_message->find("BIOS") != std::string::npos);
    }

    TEST_CASE("4-GPU partial ReBAR OFF with CoherentShm emits BIOS ReBAR warning") {
        const std::array<bool, 4> flags{true, false, true, true};
        const auto report = build_rebar_startup_report(4, flags, RebarP2pTransport::coherent_shm);

        const json& rebar = report.diag.at("rebar");
        CHECK(rebar.at("world_size") == 4);
        CHECK(rebar.at("all_large_bar") == false);
        CHECK(rebar.at("large_bar") == json::array({true, false, true, true}));
        CHECK(rebar.at("p2p_transport") == "coherent_shm");
        REQUIRE(report.warning_message.has_value());
        if (!(report.warning_message)) {
            std::abort();
        }
        CHECK(report.warning_message->find('\n') == std::string::npos);
        CHECK(report.warning_message->find("Resizable BAR") != std::string::npos);
    }

    TEST_CASE("4-GPU all ReBAR ON but CoherentShm fallback emits warning") {
        const std::array<bool, 4> flags{true, true, true, true};
        const auto report = build_rebar_startup_report(4, flags, RebarP2pTransport::coherent_shm);

        const json& rebar = report.diag.at("rebar");
        CHECK(rebar.at("world_size") == 4);
        CHECK(rebar.at("all_large_bar") == true);
        CHECK(rebar.at("p2p_transport") == "coherent_shm");
        REQUIRE(report.warning_message.has_value());
        if (!(report.warning_message)) {
            std::abort();
        }
        CHECK(report.warning_message->find('\n') == std::string::npos);
        CHECK(report.warning_message->find("PeerVramUncached") != std::string::npos);
    }

    TEST_CASE("1-GPU emits diag with none transport and no multi-GPU warning") {
        const std::array<bool, 1> on_flags{true};
        const auto on_report = build_rebar_startup_report(1, on_flags, RebarP2pTransport::none);
        CHECK(on_report.diag.at("rebar").at("world_size") == 1);
        CHECK(on_report.diag.at("rebar").at("all_large_bar") == true);
        CHECK(on_report.diag.at("rebar").at("large_bar") == json::array({true}));
        CHECK(on_report.diag.at("rebar").at("p2p_transport") == "none");
        CHECK_FALSE(on_report.warning_message.has_value());

        const std::array<bool, 1> off_flags{false};
        const auto off_report = build_rebar_startup_report(1, off_flags, RebarP2pTransport::none);
        CHECK(off_report.diag.at("rebar").at("world_size") == 1);
        CHECK(off_report.diag.at("rebar").at("all_large_bar") == false);
        CHECK(off_report.diag.at("rebar").at("large_bar") == json::array({false}));
        CHECK(off_report.diag.at("rebar").at("p2p_transport") == "none");
        CHECK_FALSE(off_report.warning_message.has_value());
    }
}
