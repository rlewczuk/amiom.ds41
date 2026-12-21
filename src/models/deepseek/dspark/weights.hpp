// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/loader/mtp.hpp"
#include "amiom/model/dspark_weights.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/model/weights.hpp"
#include "models/deepseek/weights.hpp"

namespace amiom::model::detail {

struct DsparkGeometry {
    Tp4Geometry tp;
    int world_size = 1;
    std::size_t markov_rank = 0;
    Shape markov_w2_local;  // {vocab_local, markov_rank}
    std::size_t hc_mult = 4;
    std::size_t hc_mix_dim = 0;
    std::size_t hc_flat_k = 0;
};

void validate_dspark_load_config(std::span<Device* const> devices, const DsparkLoadConfig& cfg);

[[nodiscard]] DsparkConfig resolve_dspark_config(
    const MtpMetadata& meta, const ModelArgs& backbone_args, const DsparkLoadConfig& cfg);

[[nodiscard]] DsparkGeometry compute_dspark_geometry(const DsparkConfig& cfg, int world_size);

[[nodiscard]] DsparkExpertPool plan_dspark_expert_pool(
    const DsparkConfig& cfg, int world_size, std::span<const LayerExpertFormat> stage_formats);

}  // namespace amiom::model::detail
