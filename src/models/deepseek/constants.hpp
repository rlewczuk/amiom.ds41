// SPDX-License-Identifier: Apache-2.0

// Pure-host DeepSeek-V4.1-Flash-1214 model constants, KV source layout, and MoeShape helpers.

#pragma once

#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

#include "amiom/moe/moe_shape.hpp"

namespace amiom {
class GgufSet;
}  // namespace amiom

namespace amiom::models::deepseek {

struct ModelArgs;

struct ModelConstants {
    int layers;
    int experts;
    int k;
    int restore_ids;
};

inline constexpr std::string_view kModelId = "deepseek";
inline constexpr std::string_view kServedName = "deepseek-v4.1-flash";
inline constexpr std::string_view kManifestName = "DeepSeek-V4.1-Flash-1214";
inline constexpr std::int64_t kMaxContext = 1'048'576;
inline constexpr std::int64_t kChunkGranule = 32;
inline constexpr std::int64_t kChunkGranuleAbove = 256;
inline constexpr ModelConstants kConstants{.layers = 40, .experts = 384, .k = 6, .restore_ids = 3};

struct KvSources {
    std::vector<std::pair<int, int>> sources;  // (layer, ratio) in layer order
    int ring_layers, ring_positions;           // the window ring
};

const KvSources& kv_sources();

// DeepSeek's MoeShape: layers, experts and k from constants, which args' n_layers, n_routed_experts
// and n_activated_experts must equal (std::invalid_argument naming the key and both numbers);
// dim, moe_inter_dim and swiglu_limit from args.
moe::MoeShape moe_shape_of(const ModelArgs& args, const ModelConstants& constants = kConstants);
moe::MoeShape moe_shape(const GgufSet& gguf);

}  // namespace amiom::models::deepseek
