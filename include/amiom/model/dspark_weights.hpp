// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/loader/mtp.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/tensor.hpp"

namespace amiom::model {

struct DsparkLoadConfig {
    int world_size = 4;
    bool enable_fp8_repack = true;
};

struct DsparkConfig {
    int num_stages = 3;
    int block_size = 5;
    int noise_token_id = 0;
    int markov_rank = 256;
    int expert_count = 128;
    int expert_used_count = 3;
    int dim = 5120;
    int n_heads = 64;
    int head_dim = 512;
    int q_lora_rank = 1280;
    int o_groups = 8;
    int o_lora_rank = 1024;
    int rope_head_dim = 64;
    int moe_inter_dim = 2304;
    int window_size = 128;
    int vocab_size = 129280;
    float route_scale = 1.5f;
    float rms_norm_eps = 1e-20f;
    std::array<int, 3> target_layer_ids = {37, 38, 39};
};

struct DsparkStageWeights {
    DenseMatrixWeight wq_a, wq_b, wkv, wo_a, wo_b;                                         // wo_a strictly BF16
    DenseMatrixWeight shared_w1, shared_w3, shared_w2;                                     // TP4-sharded
    Tensor attn_norm, q_norm, kv_norm, attn_sink, ffn_norm;                                // F32; attn_sink [16]/rank
    Tensor hc_attn_fn, hc_attn_base, hc_attn_scale, hc_ffn_fn, hc_ffn_base, hc_ffn_scale;  // F32
    Tensor ffn_gate_weight, ffn_gate_bias;
};

struct DsparkExpertPool {
    int num_stages = 3;
    int num_experts = 128;
    int world_size = 1;
    std::vector<LayerExpertFormat> stage_formats;  // [num_stages]
    struct RankStagePool {
        Tensor w1, w3, w2;
        std::vector<std::int32_t> expert_ids;
    };
    std::vector<std::vector<RankStagePool>> pools;  // [world_size][num_stages], 100% resident

    [[nodiscard]] int owner_rank(int stage, int expert) const;
    [[nodiscard]] std::int32_t local_slot(int stage, int expert) const;
    [[nodiscard]] std::size_t resident_bytes(int rank) const;
};

struct DsparkRankWeights {
    Tensor main_proj, main_norm, output_norm, conf_proj,
        markov_w1;                      // main_proj BF16 [5120,15360]; conf_proj F32 [1,5376]
    DenseMatrixWeight markov_w2_shard;  // vocab-sharded [32320,256]/rank at TP4
    std::array<DsparkStageWeights, 3> stages;
};

struct DsparkWeights {
    DsparkConfig config;
    MtpMetadata meta;
    int world_size = 1;
    std::vector<DsparkRankWeights> ranks;
    DsparkExpertPool experts;
    Fp8RepackStats fp8_repack_stats;

    [[nodiscard]] std::size_t total_vram_bytes(int rank) const;
};

// Loads embedded mtp.0..2 DSpark weights from a multi-shard/single-file DeepSeek-V4.1-Flash GGUF.
[[nodiscard]] DsparkWeights load_dspark_weights(
    const GgufSet& gguf,
    const ModelArgs& backbone_args,
    std::vector<Device*> devices,
    const DsparkLoadConfig& cfg = {});

// Loads standalone --drafter dflash GGUF weights from a single-file gguf::Reader.
[[nodiscard]] DsparkWeights load_dspark_weights(
    const gguf::Reader& drafter_gguf,
    const ModelArgs& backbone_args,
    std::vector<Device*> devices,
    const DsparkLoadConfig& cfg = {});

}  // namespace amiom::model
