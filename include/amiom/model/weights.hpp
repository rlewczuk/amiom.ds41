// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"

namespace amiom::model {

using ModelArgs = amiom::models::deepseek::ModelArgs;

struct WeightLoadConfig {
    int world_size = 4;                                  // {1, 4}; must match devices.size()
    std::optional<std::filesystem::path> engram_file{};  // optional external --engram-file
    std::size_t vram_expert_budget_bytes = 0;            // per-rank Hot Expert cap (0 = auto fit)
    bool enable_fp8_repack = true;                       // lossless BF16 -> F8_E4M3 + UE8M0 (32x32)
    // When true, allocate empty RankLayerPools sized by expert_pool_slots ([world_size][n_layers])
    // without uploading experts so ExpertCache::start_initial_load() owns initial Placement.
    bool skip_expert_upload = false;
    std::vector<std::vector<std::uint16_t>> expert_pool_slots{};
};

struct Fp8Weight {
    Tensor codes;   // DataType::F8_E4M3 [N, K], StorageLayout::RowMajor
    Tensor scales;  // DataType::U8      [ceil(N/32), ceil(K/32)], UE8M0 <= 246
};

struct Fp8RepackStats {
    std::size_t attempted_matrices = 0;
    std::size_t repacked_matrices = 0;
    std::size_t fallback_matrices = 0;
    std::size_t bytes_saved = 0;
};

struct DenseMatrixWeight {
    enum class Kind : std::uint8_t { Bf16, Fp8, GgmlQuant };

    Kind kind = Kind::Bf16;
    Tensor raw;     // populated for Bf16 or GgmlQuant (Q8_0/Q6_K via QuantFormatRegistry)
    Fp8Weight fp8;  // populated for Fp8

    [[nodiscard]] bool empty() const noexcept;
    [[nodiscard]] DataType dtype() const;
    [[nodiscard]] const Shape& shape() const;
    [[nodiscard]] Device* device() const;
    [[nodiscard]] std::size_t byte_size() const noexcept;
};

struct LayerWeights {
    // Layer norms (replicated F32)
    Tensor attn_norm;       // [D]
    Tensor attn_q_a_norm;   // [q_lora_rank]
    Tensor attn_kv_a_norm;  // [head_dim]
    Tensor ffn_norm;        // [D]

    // Attention
    Tensor attn_sink;             // [n_heads / WS] F32
    Tensor attn_wq_a;             // [q_lora_rank, D] BF16 (replicated)
    DenseMatrixWeight attn_wq_b;  // [n_heads * head_dim / WS, q_lora_rank] Fp8/Bf16/GgmlQuant
    Tensor attn_wkv;              // [head_dim, D] BF16 (replicated)
    Tensor attn_wo_a;             // [o_groups / WS, o_lora_rank, group_in] strictly BF16
    DenseMatrixWeight attn_wo_b;  // [D, o_groups * o_lora_rank / WS] Fp8/Bf16/GgmlQuant

    // Compressor (present on kv_source_layers; comp_wgate only when compress_ratios[L] > 1)
    Tensor comp_norm;   // [head_dim] F32
    Tensor comp_wkv;    // [head_dim, D] BF16
    Tensor comp_wgate;  // [head_dim, D] BF16

    // Indexer (idx_wk/idx_k_norm on kv_source_layers; idx_wq_b/idx_weights_proj on index_source_layers)
    Tensor idx_wk;            // [index_head_dim, head_dim] BF16
    Tensor idx_k_norm;        // [index_head_dim] F32
    Tensor idx_wq_b;          // [index_n_heads * index_head_dim, q_lora_rank] BF16
    Tensor idx_weights_proj;  // [index_n_heads, D] BF16

    // 4-stream mHC (replicated F32)
    Tensor hc_attn_fn;     // [hc_mix_dim, hc_mult * D]
    Tensor hc_attn_base;   // [hc_mix_dim]
    Tensor hc_attn_scale;  // [3]
    Tensor hc_ffn_fn;      // [hc_mix_dim, hc_mult * D]
    Tensor hc_ffn_base;    // [hc_mix_dim]
    Tensor hc_ffn_scale;   // [3]

    // Engram projection/gating (present on engram_layer_ids; bulk tables stay on NVMe/host)
    bool has_engram = false;
    DenseMatrixWeight engram_wkv;  // [(hc_mult + 1) * D, engram_in] Fp8/Bf16/GgmlQuant
    Tensor engram_q_weight;        // [hc_mult, D] BF16 or F32
    Tensor engram_k_weight;        // [hc_mult, D] BF16 or F32

    // Router (replicated)
    Tensor ffn_gate_weight;  // [n_routed_experts, D] BF16 or F32
    Tensor ffn_gate_bias;    // [n_routed_experts] F32

    // Shared Expert (TP4-sharded)
    DenseMatrixWeight shared_w1;  // [moe_inter_dim / WS, D] Fp8/Bf16/GgmlQuant
    DenseMatrixWeight shared_w3;  // [moe_inter_dim / WS, D] Fp8/Bf16/GgmlQuant
    DenseMatrixWeight shared_w2;  // [D, moe_inter_dim / WS] Fp8/Bf16/GgmlQuant
};

struct RankWeights {
    int rank = 0;
    Device* device = nullptr;
    std::int32_t vocab_offset = 0;
    std::int32_t vocab_local = 0;
    int index_n_heads = 0;
    Tensor output_norm;                // [D] F32 (replicated)
    DenseMatrixWeight output_weight;   // [vocab_local, D] Bf16 or GgmlQuant (col-sharded)
    std::vector<LayerWeights> layers;  // [n_layers]
};

struct ExpertSlot {
    std::int8_t rank = -1;
    std::int32_t slot = -1;
};  // rank < 0 -> Cold Expert

struct LayerExpertFormat {
    std::array<DataType, 3> matrix_dtypes{DataType::MXFP4, DataType::MXFP4, DataType::MXFP4};  // {gate, up, down}
    std::array<std::size_t, 3> matrix_slice_bytes{0, 0, 0};  // per-expert bytes via QuantFormatDescriptor
};

struct ExpertSlotTable {
    int num_layers = 0;
    int num_experts = 0;
    int world_size = 1;
    std::vector<LayerExpertFormat> layer_formats;  // [num_layers]
    std::vector<ExpertSlot> map;                   // [num_layers * num_experts]

    // Per-rank, per-layer contiguous Hot Expert tensors: w1/w3 [E_local, I, D], w2 [E_local, D, I]
    struct RankLayerPool {
        Tensor w1;
        Tensor w3;
        Tensor w2;
        std::vector<std::int32_t> expert_ids;
    };
    std::vector<std::vector<RankLayerPool>> pools;  // [world_size][num_layers]

    [[nodiscard]] ExpertSlot lookup(int layer, int expert) const;
    [[nodiscard]] std::size_t resident_bytes(int rank) const;
};

class TokenEmbedding {
public:
    TokenEmbedding() = default;

    [[nodiscard]] static TokenEmbedding from_raw(
        gguf::Type type, std::int32_t vocab_size, std::size_t dim, std::vector<std::byte> raw_bytes);

    // Host CPU gather from token_embd.weight (BF16 or host-dequantized Q6_K/Q8_0/F16/F32) -> [R, dim] BF16.
    // Throws std::out_of_range on any token_id < 0 or >= vocab_size().
    void gather_bf16(std::span<const std::int32_t> token_ids, std::span<std::uint16_t> out_bf16) const;

    [[nodiscard]] std::int32_t vocab_size() const noexcept { return vocab_size_; }
    [[nodiscard]] std::size_t dim() const noexcept { return dim_; }
    [[nodiscard]] gguf::Type source_type() const noexcept { return type_; }
    [[nodiscard]] std::size_t host_bytes() const noexcept { return raw_.size(); }
    [[nodiscard]] bool empty() const noexcept { return raw_.empty(); }

private:
    gguf::Type type_ = gguf::Type::BF16;
    std::int32_t vocab_size_ = 0;
    std::size_t dim_ = 0;
    std::size_t row_bytes_ = 0;
    std::vector<std::byte> raw_;
};

struct BackboneWeights {
    ModelArgs args;
    int world_size = 1;
    bool external_engram = false;
    bool emulate_fp8_activations =
        true;                         // true for native BF16/FP8 dense weights; false for GGML-quantized dense weights
    TokenEmbedding embed;             // host-only; saves 5.3 GB VRAM
    std::vector<RankWeights> ranks;   // [world_size] TP4-sharded dense/attn/shared/head weights
    ExpertSlotTable expert_slots;     // EP4 whole-expert local ownership + Placement descriptors
    Fp8RepackStats fp8_repack_stats;  // repacked vs BF16-fallback matrix counts & bytes saved
};

[[nodiscard]] BackboneWeights load_backbone_weights(
    const GgufSet& gguf, std::vector<Device*> devices, const WeightLoadConfig& cfg = {});

}  // namespace amiom::model
