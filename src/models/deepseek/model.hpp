// SPDX-License-Identifier: Apache-2.0

// DeepSeek-V4.1-Flash pure-host engine factory helpers (omitting device open_recipe()).

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "amiom/engine/codec.hpp"
#include "amiom/engine/config.hpp"
#include "amiom/engine/hardware_defaults.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "engine/memory_ledger.hpp"
#include "models/deepseek/constants.hpp"

namespace amiom::engram {
class HashPolicy;
}

namespace amiom::models::deepseek {

class Format1Policy;
class FakeFormat1Policy;
class KvReach;

const std::vector<engine::HardwareRow>& hardware_rows();
engine::LedgerModel ledger();
// The VRAM ledger's constants for 4x R9700 (engine/memory_ledger.hpp VramModel).
engine::VramModel vram_ledger();
std::unique_ptr<engine::Codec> open_codec(const GgufSet& gguf);
std::vector<std::int32_t> end_ids(const engine::Codec& codec);
const engine::FakeCodec& fake_codec();
std::unique_ptr<amiom::engram::HashPolicy> engram_policy(const GgufSet& gguf);
std::unique_ptr<Format1Policy> kv_policy();
std::unique_ptr<KvReach> reach_rule(const engine::Config& config, std::int32_t sets, std::int64_t layer_skip_tail);
std::unique_ptr<FakeFormat1Policy> fake_kv_policy();

}  // namespace amiom::models::deepseek
