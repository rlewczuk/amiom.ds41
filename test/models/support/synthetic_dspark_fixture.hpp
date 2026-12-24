// SPDX-License-Identifier: Apache-2.0

// Tiny synthetic DSpark fixture (dim 64, 4 Q heads, 4 MXFP4 routed experts, vocab 64, block 5) for
// device_dspark_forward: DsparkWeights + head-only BackboneWeights + TokenEmbedding.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <utility>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/model/dspark_weights.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"

namespace amiom::test::models {

using amiom::model::BackboneWeights;
using amiom::model::DenseMatrixWeight;
using amiom::model::DsparkConfig;
using amiom::model::DsparkWeights;
using amiom::model::LayerExpertFormat;
using amiom::model::LayerWeights;
using amiom::model::RankWeights;
using amiom::model::TokenEmbedding;
using amiom::models::deepseek::ModelArgs;

// Use the installed hipBLASLt Tensile library instead of letting the first M > 16 BF16 GEMM
// compile/unpack into $TMPDIR (~58 MiB transient write, over the default test write budget).
inline void configure_synthetic_hipblaslt_library_path() {
    const char* current = std::getenv("HIPBLASLT_TENSILE_LIBPATH");
    if (current != nullptr && current[0] != '\0') {
        return;
    }
    constexpr const char* kLibraryDir = "/opt/rocm/lib/hipblaslt/library";
    if (std::filesystem::is_directory(kLibraryDir)) {
        (void)setenv("HIPBLASLT_TENSILE_LIBPATH", kLibraryDir, 0);
    }
}

inline DsparkConfig make_synthetic_dspark_config() {
    DsparkConfig cfg;
    cfg.num_stages = 3;
    cfg.block_size = 5;
    cfg.noise_token_id = 1;
    cfg.markov_rank = 64;
    cfg.expert_count = 4;
    cfg.expert_used_count = 3;
    cfg.dim = 64;
    cfg.n_heads = 4;
    cfg.head_dim = 512;
    cfg.q_lora_rank = 64;
    cfg.o_groups = 2;
    cfg.o_lora_rank = 32;
    cfg.rope_head_dim = 64;
    cfg.moe_inter_dim = 64;
    cfg.window_size = 128;
    cfg.vocab_size = 64;
    cfg.route_scale = 1.5f;
    cfg.rms_norm_eps = 1e-20f;
    cfg.target_layer_ids = {37, 38, 39};
    return cfg;
}

inline ModelArgs make_synthetic_dspark_backbone_args() {
    ModelArgs args;
    args.vocab_size = 64;
    args.dim = 64;
    args.n_layers = 1;
    args.head_dim = 512;
    args.index_head_dim = 0;
    args.window_size = 128;
    args.compress_ratios = {0};
    args.kv_source_layers = {};
    args.index_source_layers = {};
    args.candidate_source_layer = -1;
    args.n_activated_experts = 3;
    args.route_scale = 1.5;
    args.n_routed_experts = 4;
    args.moe_inter_dim = 64;
    args.swiglu_limit = 10.0;
    args.engram_layer_ids = {};
    args.norm_eps = 1e-20;
    args.hc_eps = 1e-6;
    args.hc_mult = 4;
    args.hc_sinkhorn_iters = 20;
    args.n_heads = 4;
    args.q_lora_rank = 64;
    args.rope_head_dim = 64;
    args.o_groups = 2;
    args.o_lora_rank = 32;
    args.original_seq_len = 0;
    args.rope_theta = 10000.0;
    args.compress_rope_theta = 160000.0;
    args.rope_factor = 16.0;
    args.beta_fast = 32.0;
    args.beta_slow = 1.0;
    return args;
}

inline std::vector<float> det_dspark_floats(std::size_t n, float scale, std::uint32_t seed) {
    std::vector<float> out(n);
    for (std::size_t i = 0u; i < n; ++i) {
        const std::uint32_t h = static_cast<std::uint32_t>(i * 2654435761u) ^ (seed * 2246822519u);
        out[i] = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * scale;
    }
    return out;
}

inline std::vector<float> det_dspark_positive(std::size_t n, float scale, float offset, std::uint32_t seed) {
    std::vector<float> out = det_dspark_floats(n, scale, seed);
    for (float& v : out) {
        v += offset;
    }
    return out;
}

inline Tensor make_dspark_bf16_tensor(Shape shape, float scale, std::uint32_t seed, Device& dev) {
    const auto f = det_dspark_floats(shape.numel(), scale, seed);
    std::vector<std::uint16_t> bits(f.size());
    for (std::size_t i = 0u; i < f.size(); ++i) {
        bits[i] = BFloat16::from_float_rne(f[i]).bits;
    }
    return Tensor::from_vector<std::uint16_t>(bits, std::move(shape), DataType::BF16, dev);
}

inline Tensor make_dspark_f32_tensor(Shape shape, float scale, std::uint32_t seed, Device& dev) {
    const auto f = det_dspark_floats(shape.numel(), scale, seed);
    return Tensor::from_vector<float>(f, std::move(shape), DataType::F32, dev);
}

inline Tensor make_dspark_const_f32(Shape shape, float value, Device& dev) {
    std::vector<float> f(shape.numel(), value);
    return Tensor::from_vector<float>(f, std::move(shape), DataType::F32, dev);
}

inline DenseMatrixWeight make_dspark_bf16_dense(Shape shape, float scale, std::uint32_t seed, Device& dev) {
    DenseMatrixWeight w;
    w.kind = DenseMatrixWeight::Kind::Bf16;
    w.raw = make_dspark_bf16_tensor(std::move(shape), scale, seed, dev);
    return w;
}

inline Tensor make_dspark_mxfp4_tensor(Shape shape, std::uint32_t seed, Device& dev) {
    if (shape.numel() % 32u != 0u) {
        throw std::invalid_argument("make_dspark_mxfp4_tensor: numel must be divisible by 32");
    }
    const std::size_t blocks = shape.numel() / 32u;
    std::vector<std::byte> bytes(blocks * 17u);
    for (std::size_t b = 0u; b < blocks; ++b) {
        std::byte* p = bytes.data() + b * 17u;
        const std::uint8_t scale = static_cast<std::uint8_t>(120u + ((b + seed) % 3u));
        p[0] = static_cast<std::byte>(scale);
        for (std::size_t i = 0u; i < 16u; ++i) {
            const std::uint32_t h =
                static_cast<std::uint32_t>(b * 37ULL + i * 11ULL + static_cast<std::uint64_t>(seed) * 101ULL);
            const std::uint8_t lo = static_cast<std::uint8_t>((h ^ (h >> 5u)) & 0x0Fu);
            const std::uint8_t hi = static_cast<std::uint8_t>(((h >> 3u) ^ (h >> 8u)) & 0x0Fu);
            p[1u + i] = static_cast<std::byte>(static_cast<std::uint8_t>((hi << 4u) | lo));
        }
    }
    return Tensor::from_vector<std::byte>(bytes, std::move(shape), DataType::MXFP4, dev);
}

inline TokenEmbedding make_synthetic_dspark_embed(std::int32_t vocab, std::size_t dim, Device* dev_tag) {
    (void)dev_tag;
    const std::size_t n = static_cast<std::size_t>(vocab) * dim;
    std::vector<std::byte> raw(n * sizeof(std::uint16_t));
    auto* dst = reinterpret_cast<std::uint16_t*>(raw.data());
    const auto vals = det_dspark_floats(n, 0.2f, 7u);
    for (std::size_t i = 0u; i < n; ++i) {
        dst[i] = BFloat16::from_float_rne(vals[i]).bits;
    }
    return TokenEmbedding::from_raw(gguf::Type::BF16, vocab, dim, std::move(raw));
}

struct SyntheticDsparkFixture {
    DsparkWeights dspark;
    BackboneWeights backbone;
};

inline SyntheticDsparkFixture make_synthetic_dspark_fixture(Device& dev) {
    configure_synthetic_hipblaslt_library_path();
    const DsparkConfig cfg = make_synthetic_dspark_config();
    const auto D = static_cast<std::size_t>(cfg.dim);
    const auto Q = static_cast<std::size_t>(cfg.q_lora_rank);
    const auto HD = static_cast<std::size_t>(cfg.head_dim);
    const auto H = static_cast<std::size_t>(cfg.n_heads);
    const auto OG = static_cast<std::size_t>(cfg.o_groups);
    const auto OL = static_cast<std::size_t>(cfg.o_lora_rank);
    const auto inter = static_cast<std::size_t>(cfg.moe_inter_dim);
    const auto E = static_cast<std::size_t>(cfg.expert_count);
    const auto V = static_cast<std::size_t>(cfg.vocab_size);
    const auto MR = static_cast<std::size_t>(cfg.markov_rank);
    const auto group_in = (H * HD) / OG;

    SyntheticDsparkFixture fx;

    // DsparkWeights (world_size = 1).
    DsparkWeights& dw = fx.dspark;
    dw.config = cfg;
    dw.world_size = 1;
    dw.ranks.resize(1);
    auto& rw = dw.ranks[0];
    rw.main_proj = make_dspark_bf16_tensor(Shape{D, 3u * D}, 0.02f, 1u, dev);
    rw.main_norm = make_dspark_const_f32(Shape{D}, 1.0f, dev);
    rw.output_norm = make_dspark_const_f32(Shape{D}, 1.0f, dev);
    rw.conf_proj = make_dspark_f32_tensor(Shape{1u, D + MR}, 0.05f, 2u, dev);
    rw.markov_w1 = make_dspark_bf16_tensor(Shape{V, MR}, 0.05f, 3u, dev);
    rw.markov_w2_shard = make_dspark_bf16_dense(Shape{V, MR}, 0.05f, 4u, dev);

    auto& stages = rw.stages;
    for (std::size_t s = 0u; s < stages.size(); ++s) {
        auto& sw = stages[s];
        const std::uint32_t base = static_cast<std::uint32_t>(100u + s * 20u);
        sw.attn_norm = make_dspark_const_f32(Shape{D}, 1.0f, dev);
        sw.q_norm = make_dspark_const_f32(Shape{Q}, 1.0f, dev);
        sw.kv_norm = make_dspark_const_f32(Shape{HD}, 1.0f, dev);
        sw.attn_sink = make_dspark_f32_tensor(Shape{H}, 0.2f, base + 1u, dev);
        sw.ffn_norm = make_dspark_const_f32(Shape{D}, 1.0f, dev);
        sw.hc_attn_fn = make_dspark_f32_tensor(Shape{24u, 4u * D}, 0.01f, base + 2u, dev);
        sw.hc_attn_base = make_dspark_f32_tensor(Shape{24u}, 0.01f, base + 3u, dev);
        sw.hc_attn_scale = make_dspark_f32_tensor(Shape{3u}, 0.1f, base + 4u, dev);
        sw.hc_ffn_fn = make_dspark_f32_tensor(Shape{24u, 4u * D}, 0.01f, base + 5u, dev);
        sw.hc_ffn_base = make_dspark_f32_tensor(Shape{24u}, 0.01f, base + 6u, dev);
        sw.hc_ffn_scale = make_dspark_f32_tensor(Shape{3u}, 0.1f, base + 7u, dev);
        sw.ffn_gate_weight = make_dspark_f32_tensor(Shape{E, D}, 0.1f, base + 8u, dev);
        sw.ffn_gate_bias = make_dspark_f32_tensor(Shape{E}, 0.05f, base + 9u, dev);

        sw.wq_a = make_dspark_bf16_dense(Shape{Q, D}, 0.04f, base + 10u, dev);
        sw.wq_b = make_dspark_bf16_dense(Shape{H * HD, Q}, 0.04f, base + 11u, dev);
        sw.wkv = make_dspark_bf16_dense(Shape{HD, D}, 0.04f, base + 12u, dev);
        sw.wo_a = make_dspark_bf16_dense(Shape{OG, OL, group_in}, 0.04f, base + 13u, dev);
        sw.wo_b = make_dspark_bf16_dense(Shape{D, OG * OL}, 0.04f, base + 14u, dev);
        sw.shared_w1 = make_dspark_bf16_dense(Shape{inter, D}, 0.04f, base + 15u, dev);
        sw.shared_w3 = make_dspark_bf16_dense(Shape{inter, D}, 0.04f, base + 16u, dev);
        sw.shared_w2 = make_dspark_bf16_dense(Shape{D, inter}, 0.04f, base + 17u, dev);
    }

    // Experts: 3 stages x 4 local MXFP4 experts.
    dw.experts.num_stages = cfg.num_stages;
    dw.experts.num_experts = cfg.expert_count;
    dw.experts.world_size = 1;
    dw.experts.stage_formats.resize(3u);
    dw.experts.pools.resize(1u);
    dw.experts.pools[0].resize(3u);
    const std::size_t w1_slice = inter * (D / 32u) * 17u;
    const std::size_t w2_slice = D * (inter / 32u) * 17u;
    for (std::size_t s = 0u; s < 3u; ++s) {
        dw.experts.stage_formats[s] = LayerExpertFormat{
            .matrix_dtypes = {DataType::MXFP4, DataType::MXFP4, DataType::MXFP4},
            .matrix_slice_bytes = {w1_slice, w1_slice, w2_slice},
        };
        auto& pool = dw.experts.pools[0][s];
        pool.expert_ids = {0, 1, 2, 3};
        pool.w1 = make_dspark_mxfp4_tensor(Shape{E, inter, D}, 20u + static_cast<std::uint32_t>(s), dev);
        pool.w3 = make_dspark_mxfp4_tensor(Shape{E, inter, D}, 30u + static_cast<std::uint32_t>(s), dev);
        pool.w2 = make_dspark_mxfp4_tensor(Shape{E, D, inter}, 40u + static_cast<std::uint32_t>(s), dev);
    }

    // Minimal head-only BackboneWeights (1 placeholder layer for buffer allocation shapes).
    BackboneWeights& bw = fx.backbone;
    bw.args = make_synthetic_dspark_backbone_args();
    bw.world_size = 1;
    bw.embed = make_synthetic_dspark_embed(cfg.vocab_size, D, &dev);
    bw.ranks.resize(1u);
    RankWeights& brw = bw.ranks[0];
    brw.rank = 0;
    brw.device = &dev;
    brw.vocab_offset = 0;
    brw.vocab_local = cfg.vocab_size;
    brw.index_n_heads = 0;
    brw.output_norm = make_dspark_const_f32(Shape{D}, 1.0f, dev);
    brw.output_weight = make_dspark_bf16_dense(Shape{V, D}, 0.5f, 77u, dev);
    brw.layers.resize(1u);
    LayerWeights& lw = brw.layers[0];
    lw.attn_sink = make_dspark_const_f32(Shape{H}, 0.0f, dev);
    lw.attn_wo_a = create_device_tensor(Shape{OG, OL, group_in}, DataType::BF16, dev);
    lw.attn_wq_b.kind = DenseMatrixWeight::Kind::Bf16;
    lw.attn_wq_b.raw = create_device_tensor(Shape{H * HD, Q}, DataType::BF16, dev);
    lw.attn_wo_b.kind = DenseMatrixWeight::Kind::Bf16;
    lw.attn_wo_b.raw = create_device_tensor(Shape{D, OG * OL}, DataType::BF16, dev);
    lw.shared_w1.kind = DenseMatrixWeight::Kind::Bf16;
    lw.shared_w1.raw = create_device_tensor(Shape{inter, D}, DataType::BF16, dev);
    lw.shared_w3.kind = DenseMatrixWeight::Kind::Bf16;
    lw.shared_w3.raw = create_device_tensor(Shape{inter, D}, DataType::BF16, dev);
    lw.shared_w2.kind = DenseMatrixWeight::Kind::Bf16;
    lw.shared_w2.raw = create_device_tensor(Shape{D, inter}, DataType::BF16, dev);
    dev.compute_stream().synchronize();
    return fx;
}

inline Tensor make_synthetic_dspark_taps(Device& dev, std::size_t rows, std::size_t dim, std::uint32_t seed = 5u) {
    return make_dspark_bf16_tensor(Shape{rows, 3u * dim}, 0.2f, seed, dev);
}

}  // namespace amiom::test::models
