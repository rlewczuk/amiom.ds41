// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

#include <nlohmann/json.hpp>

namespace amiom::test::server {

// The --set value that makes build/amiom-server run the fake engine. Tests start build/amiom only with
// --fake-backend.
inline std::string fake_engine_command() {
    return "engine.command=" + nlohmann::json::array({AMIOM_FAKE_ENGINE_BIN, "--fake-backend"}).dump();
}

}  // namespace amiom::test::server
