// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/constants.hpp"

#include <format>
#include <stdexcept>
#include <string_view>

#include "amiom/loader/gguf_set.hpp"
#include "models/deepseek/dense/model_args.hpp"
#include "models/deepseek/kv_constants.hpp"

namespace amiom::models::deepseek {

const KvSources& kv_sources() {
    static const KvSources kv{
        .sources = {{2, 2}, {8, 2}, {14, 2}, {20, 1}},
        .ring_layers = kConstants.layers,
        .ring_positions = kv_io::kRingPositions};
    return kv;
}

moe::MoeShape moe_shape_of(const ModelArgs& args, const ModelConstants& constants) {
    const auto check = [](std::string_view key, int pack, int fixed) {
        if (pack != fixed) {
            throw std::invalid_argument(
                std::format("deepseek: the model config's {} is {}, the Model's {}", key, pack, fixed));
        }
    };
    check("n_layers", args.n_layers, constants.layers);
    check("n_routed_experts", args.n_routed_experts, constants.experts);
    check("n_activated_experts", args.n_activated_experts, constants.k);
    return moe::MoeShape{
        .layers = constants.layers,
        .experts = constants.experts,
        .k = constants.k,
        .dim = args.dim,
        .inter = args.moe_inter_dim,
        .swiglu_limit = static_cast<float>(args.swiglu_limit)};
}

moe::MoeShape moe_shape(const GgufSet& gguf) { return moe_shape_of(ModelArgs::from_gguf(gguf.metadata()), kConstants); }

}  // namespace amiom::models::deepseek
