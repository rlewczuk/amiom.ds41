// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string_view>
#include <vector>

namespace amiom::gguf {
class Reader;
}  // namespace amiom::gguf

namespace amiom::models::deepseek {

// The inference/config.json keys for DeepSeek-V4.1-Flash.
struct ModelArgs {
    int vocab_size = 0;
    int dim = 0;
    int n_layers = 0;
    int head_dim = 0;
    int index_head_dim = 0;
    int window_size = 0;
    std::vector<int> compress_ratios;  // n_layers entries; the MTP layers' entries are dropped
    std::vector<int> kv_source_layers;
    std::vector<int> index_source_layers;
    int candidate_source_layer = -1;
    int n_activated_experts = 0;  // k
    double route_scale = 0;
    int n_routed_experts = 0;
    int moe_inter_dim = 0;
    double swiglu_limit = 0;
    std::vector<int> engram_layer_ids;
    double norm_eps = 0;
    double hc_eps = 0;
    int hc_mult = 0;
    int hc_sinkhorn_iters = 0;
    int n_heads = 0;
    int q_lora_rank = 0;
    int rope_head_dim = 0;
    int o_groups = 0;
    int o_lora_rank = 0;
    int original_seq_len = 0;
    double rope_theta = 0, compress_rope_theta = 0, rope_factor = 0, beta_fast = 0, beta_slow = 0;
    int index_topk = 512;
    int candidate_topk_blocks = 2048;
    int candidate_block_size = 8;

    // A missing key, or one of the wrong type: std::invalid_argument naming it.
    static ModelArgs parse(std::string_view json);
    // Reads all 31 deepseek41.* metadata keys from shard 0's GGUF header, falling back to
    // tokenizer.ggml.tokens array length when deepseek41.vocab_size is omitted and accepting
    // upstream llama.cpp/Unsloth key spellings (attention.kv_source_layers, ple.layers, etc.).
    static ModelArgs from_gguf(const gguf::Reader& reader);
};

}  // namespace amiom::models::deepseek
