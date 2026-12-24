// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"

// Shared synthetic 6-layer BackboneWeights device test fixture for MultiSessionRunner tests.
// Include only under #ifdef AMIOM_WITH_DEVICE_RUNNER so pure-host targets remain HIP-free.
namespace amiom::test::engine {

inline amiom::model::ModelArgs make_synthetic_6l_args() {
    amiom::model::ModelArgs args;
    args.vocab_size = 256;
    args.dim = 512;
    args.n_layers = 6;
    args.head_dim = 512;
    args.index_head_dim = 128;
    args.window_size = 128;
    // L0: ratio-0 SWA; L1-2: ratio-2 compressor+indexer; L3-5: ratio-1 candidates(L3)+indexer(L3,L4)
    args.compress_ratios = {0, 2, 2, 1, 1, 1};
    args.kv_source_layers = {1, 3};
    args.index_source_layers = {1, 3, 4};
    args.candidate_source_layer = 3;
    args.n_activated_experts = 2;
    args.route_scale = 1.5;
    args.n_routed_experts = 4;
    args.moe_inter_dim = 256;
    args.swiglu_limit = 10.0;
    args.engram_layer_ids = {};
    args.norm_eps = 1e-20;
    args.hc_eps = 1e-6;
    args.hc_mult = 4;
    args.hc_sinkhorn_iters = 20;
    args.n_heads = 8;
    args.q_lora_rank = 128;
    args.rope_head_dim = 64;
    args.o_groups = 2;
    args.o_lora_rank = 128;
    args.original_seq_len = 65536;
    args.rope_theta = 10000.0;
    args.compress_rope_theta = 160000.0;
    args.rope_factor = 16.0;
    args.beta_fast = 32.0;
    args.beta_slow = 1.0;
    return args;
}

inline std::vector<std::byte> make_finite_mxfp4_payload(
    std::size_t rows, std::size_t cols, std::size_t experts, int seed) {
    const std::size_t blocks_per_row = cols / 32u;
    const std::size_t total_blocks = experts * rows * blocks_per_row;
    std::vector<std::byte> buf(total_blocks * 17u);
    for (std::size_t b = 0u; b < total_blocks; ++b) {
        std::byte* p = buf.data() + b * 17u;
        p[0] = static_cast<std::byte>(122u + ((b + static_cast<std::size_t>(seed)) % 3u));
        for (std::size_t i = 0u; i < 16u; ++i) {
            const std::uint8_t lo =
                static_cast<std::uint8_t>((b * 7u + i * 3u + static_cast<std::size_t>(seed)) & 0x0Fu);
            const std::uint8_t hi =
                static_cast<std::uint8_t>((b * 11u + i * 5u + static_cast<std::size_t>(seed) + 1u) & 0x0Fu);
            p[1u + i] = static_cast<std::byte>((hi << 4u) | lo);
        }
    }
    return buf;
}

inline amiom::Tensor make_det_bf16_tensor(amiom::Shape shape, float scale, int seed, amiom::Device& dev) {
    const std::size_t n = shape.numel();
    std::vector<std::uint16_t> host(n);
    for (std::size_t i = 0u; i < n; ++i) {
        const std::uint32_t h = static_cast<std::uint32_t>(
            (i * 2654435761ULL) ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(seed)) * 2246822519ULL));
        const float v = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * scale;
        host[i] = amiom::BFloat16::from_float_rne(v).bits;
    }
    return amiom::Tensor::from_vector<std::uint16_t>(host, std::move(shape), amiom::DataType::BF16, dev);
}

inline amiom::Tensor make_det_f32_tensor(amiom::Shape shape, float val, amiom::Device& dev) {
    std::vector<float> host(shape.numel(), val);
    return amiom::Tensor::from_vector<float>(host, std::move(shape), amiom::DataType::F32, dev);
}

inline amiom::model::DenseMatrixWeight make_bf16_dense(amiom::Shape shape, float scale, int seed, amiom::Device& dev) {
    amiom::model::DenseMatrixWeight w;
    w.kind = amiom::model::DenseMatrixWeight::Kind::Bf16;
    w.raw = make_det_bf16_tensor(std::move(shape), scale, seed, dev);
    return w;
}

inline amiom::model::BackboneWeights make_synthetic_6l_weights(amiom::Device& dev) {
    const amiom::model::ModelArgs args = make_synthetic_6l_args();
    const auto D = static_cast<std::size_t>(args.dim);
    const auto I = static_cast<std::size_t>(args.moe_inter_dim);
    const auto H = static_cast<std::size_t>(args.n_heads);
    const auto HD = static_cast<std::size_t>(args.head_dim);
    const auto Q = static_cast<std::size_t>(args.q_lora_rank);
    const auto OG = static_cast<std::size_t>(args.o_groups);
    const auto OL = static_cast<std::size_t>(args.o_lora_rank);
    const auto E = static_cast<std::size_t>(args.n_routed_experts);
    constexpr std::size_t kIdxH = 32;
    const auto ID = static_cast<std::size_t>(args.index_head_dim);

    amiom::model::BackboneWeights bw;
    bw.args = args;
    bw.world_size = 1;

    std::vector<std::byte> emb_raw(static_cast<std::size_t>(args.vocab_size) * D * sizeof(std::uint16_t));
    auto* emb_u16 = reinterpret_cast<std::uint16_t*>(emb_raw.data());
    for (std::size_t t = 0u; t < static_cast<std::size_t>(args.vocab_size); ++t) {
        for (std::size_t d = 0u; d < D; ++d) {
            const float v = std::sin(static_cast<float>(t * 17u + d) * 0.05f) * 0.25f;
            emb_u16[t * D + d] = amiom::BFloat16::from_float_rne(v).bits;
        }
    }
    bw.embed = amiom::model::TokenEmbedding::from_raw(amiom::gguf::Type::BF16, args.vocab_size, D, std::move(emb_raw));

    const amiom::Tensor norm_d = make_det_f32_tensor(amiom::Shape{D}, 1.0f, dev);
    const amiom::Tensor norm_q = make_det_f32_tensor(amiom::Shape{Q}, 1.0f, dev);
    const amiom::Tensor norm_hd = make_det_f32_tensor(amiom::Shape{HD}, 1.0f, dev);
    const amiom::Tensor norm_idx = make_det_f32_tensor(amiom::Shape{ID}, 1.0f, dev);
    const amiom::Tensor sink_h = make_det_f32_tensor(amiom::Shape{H}, 0.0f, dev);
    const amiom::Tensor hc_fn = make_det_f32_tensor(amiom::Shape{24u, 4u * D}, 0.002f, dev);
    const amiom::Tensor hc_base = make_det_f32_tensor(amiom::Shape{24u}, 0.0f, dev);
    const amiom::Tensor hc_scale = make_det_f32_tensor(amiom::Shape{3u}, 0.1f, dev);

    const amiom::Tensor wq_a = make_det_bf16_tensor(amiom::Shape{Q, D}, 0.02f, 10, dev);
    const amiom::model::DenseMatrixWeight wq_b = make_bf16_dense(amiom::Shape{H * HD, Q}, 0.02f, 11, dev);
    const amiom::Tensor wkv = make_det_bf16_tensor(amiom::Shape{HD, D}, 0.02f, 12, dev);
    const amiom::Tensor wo_a = make_det_bf16_tensor(amiom::Shape{OG, OL, (H * HD) / OG}, 0.02f, 13, dev);
    const amiom::model::DenseMatrixWeight wo_b = make_bf16_dense(amiom::Shape{D, OG * OL}, 0.02f, 14, dev);
    const amiom::Tensor comp_wkv = make_det_bf16_tensor(amiom::Shape{HD, D}, 0.02f, 15, dev);
    const amiom::Tensor comp_wgate = make_det_bf16_tensor(amiom::Shape{HD, D}, 0.02f, 16, dev);
    const amiom::Tensor idx_wk = make_det_bf16_tensor(amiom::Shape{ID, HD}, 0.02f, 17, dev);
    const amiom::Tensor idx_wq_b = make_det_bf16_tensor(amiom::Shape{kIdxH * ID, Q}, 0.02f, 18, dev);
    const amiom::Tensor idx_wproj = make_det_bf16_tensor(amiom::Shape{kIdxH, D}, 0.02f, 19, dev);
    const amiom::Tensor gate_w = make_det_bf16_tensor(amiom::Shape{E, D}, 0.05f, 20, dev);
    const amiom::Tensor gate_b = make_det_f32_tensor(amiom::Shape{E}, 0.0f, dev);
    const amiom::model::DenseMatrixWeight sh_w1 = make_bf16_dense(amiom::Shape{I, D}, 0.02f, 21, dev);
    const amiom::model::DenseMatrixWeight sh_w3 = make_bf16_dense(amiom::Shape{I, D}, 0.02f, 22, dev);
    const amiom::model::DenseMatrixWeight sh_w2 = make_bf16_dense(amiom::Shape{D, I}, 0.02f, 23, dev);

    const auto exp_w1_bytes = make_finite_mxfp4_payload(I, D, E, 31);
    const auto exp_w3_bytes = make_finite_mxfp4_payload(I, D, E, 32);
    const auto exp_w2_bytes = make_finite_mxfp4_payload(D, I, E, 33);
    const amiom::Tensor exp_w1 =
        amiom::Tensor::from_vector<std::byte>(exp_w1_bytes, amiom::Shape{E, I, D}, amiom::DataType::MXFP4, dev);
    const amiom::Tensor exp_w3 =
        amiom::Tensor::from_vector<std::byte>(exp_w3_bytes, amiom::Shape{E, I, D}, amiom::DataType::MXFP4, dev);
    const amiom::Tensor exp_w2 =
        amiom::Tensor::from_vector<std::byte>(exp_w2_bytes, amiom::Shape{E, D, I}, amiom::DataType::MXFP4, dev);

    amiom::model::RankWeights rw;
    rw.rank = 0;
    rw.device = &dev;
    rw.vocab_offset = 0;
    rw.vocab_local = args.vocab_size;
    rw.index_n_heads = static_cast<int>(kIdxH);
    rw.output_norm = norm_d;
    rw.output_weight = make_bf16_dense(amiom::Shape{static_cast<std::size_t>(args.vocab_size), D}, 0.05f, 99, dev);
    rw.layers.resize(static_cast<std::size_t>(args.n_layers));

    auto is_in = [](const std::vector<int>& vec, int l) { return std::find(vec.begin(), vec.end(), l) != vec.end(); };

    for (int l = 0; l < args.n_layers; ++l) {
        auto& lw = rw.layers[static_cast<std::size_t>(l)];
        lw.attn_norm = norm_d;
        lw.attn_q_a_norm = norm_q;
        lw.attn_kv_a_norm = norm_hd;
        lw.ffn_norm = norm_d;
        lw.attn_sink = sink_h;
        lw.attn_wq_a = wq_a;
        lw.attn_wq_b = wq_b;
        lw.attn_wkv = wkv;
        lw.attn_wo_a = wo_a;
        lw.attn_wo_b = wo_b;
        if (is_in(args.kv_source_layers, l)) {
            lw.comp_norm = norm_hd;
            lw.comp_wkv = comp_wkv;
            if (args.compress_ratios[static_cast<std::size_t>(l)] > 1) {
                lw.comp_wgate = comp_wgate;
            }
            lw.idx_wk = idx_wk;
            lw.idx_k_norm = norm_idx;
        }
        if (is_in(args.index_source_layers, l)) {
            lw.idx_wq_b = idx_wq_b;
            lw.idx_weights_proj = idx_wproj;
        }
        lw.hc_attn_fn = hc_fn;
        lw.hc_attn_base = hc_base;
        lw.hc_attn_scale = hc_scale;
        lw.hc_ffn_fn = hc_fn;
        lw.hc_ffn_base = hc_base;
        lw.hc_ffn_scale = hc_scale;
        lw.has_engram = false;
        lw.ffn_gate_weight = gate_w;
        lw.ffn_gate_bias = gate_b;
        lw.shared_w1 = sh_w1;
        lw.shared_w3 = sh_w3;
        lw.shared_w2 = sh_w2;
    }
    bw.ranks.push_back(std::move(rw));

    bw.expert_slots.num_layers = args.n_layers;
    bw.expert_slots.num_experts = args.n_routed_experts;
    bw.expert_slots.world_size = 1;
    bw.expert_slots.layer_formats.assign(
        static_cast<std::size_t>(args.n_layers),
        amiom::model::LayerExpertFormat{
            .matrix_dtypes = {amiom::DataType::MXFP4, amiom::DataType::MXFP4, amiom::DataType::MXFP4},
            .matrix_slice_bytes = {exp_w1_bytes.size() / E, exp_w3_bytes.size() / E, exp_w2_bytes.size() / E},
        });
    bw.expert_slots.map.resize(
        static_cast<std::size_t>(args.n_layers) * static_cast<std::size_t>(args.n_routed_experts));
    bw.expert_slots.pools.resize(1);
    bw.expert_slots.pools[0].resize(static_cast<std::size_t>(args.n_layers));
    for (int l = 0; l < args.n_layers; ++l) {
        auto& pool = bw.expert_slots.pools[0][static_cast<std::size_t>(l)];
        pool.w1 = exp_w1;
        pool.w3 = exp_w3;
        pool.w2 = exp_w2;
        pool.expert_ids = {0, 1, 2, 3};
        for (int e = 0; e < args.n_routed_experts; ++e) {
            bw.expert_slots.map
                [static_cast<std::size_t>(l) * static_cast<std::size_t>(args.n_routed_experts) +
                 static_cast<std::size_t>(e)] = amiom::model::ExpertSlot{.rank = 0, .slot = e};
        }
    }
    return bw;
}

inline std::vector<std::uint16_t> extract_row_logits_bf16(
    const amiom::Tensor& logits_rank0, std::int32_t row, int vocab) {
    const std::vector<std::uint16_t> all = logits_rank0.to_vector<std::uint16_t>();
    const auto v = static_cast<std::size_t>(vocab);
    const auto off = static_cast<std::size_t>(row) * v;
    REQUIRE(off + v <= all.size());
    return std::vector<std::uint16_t>(
        all.begin() + static_cast<std::ptrdiff_t>(off), all.begin() + static_cast<std::ptrdiff_t>(off + v));
}

inline float max_bf16_abs_diff(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b) {
    REQUIRE(a.size() == b.size());
    float max_diff = 0.0f;
    for (std::size_t i = 0u; i < a.size(); ++i) {
        const float va = amiom::BFloat16{a[i]}.to_float();
        const float vb = amiom::BFloat16{b[i]}.to_float();
        REQUIRE(std::isfinite(va));
        REQUIRE(std::isfinite(vb));
        max_diff = std::max(max_diff, std::fabs(va - vb));
    }
    return max_diff;
}

}  // namespace amiom::test::engine
