// SPDX-License-Identifier: Apache-2.0

// The synthetic 40-layer DS4.1 Backbone (dim 512, vocab 256, KV sources {2, 8, 14, 20}, 4 Hot experts), shared by
// test_graph_runner and test_restore_e2e, with an Engram variant ({1, 14}, tables in a TempDir GGUF).

#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/engram/policy.hpp"
#include "amiom/engram/streamer.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/tensor.hpp"
#include "gguf_writer.hpp"
#include "temp_dir.hpp"

namespace amiom::test::models {

using ModelArgs = amiom::models::deepseek::ModelArgs;

inline ModelArgs make_synthetic_40l_args() {
    ModelArgs args;
    args.vocab_size = 256;
    args.dim = 512;
    args.n_layers = 40;
    args.head_dim = 512;
    args.index_head_dim = 128;
    args.window_size = 128;
    args.compress_ratios.assign(40, 1);
    args.compress_ratios[0] = 0;
    args.compress_ratios[1] = 0;
    for (int l = 2; l < 20; ++l) {
        args.compress_ratios[static_cast<std::size_t>(l)] = 2;
    }
    args.kv_source_layers = {2, 8, 14, 20};
    args.index_source_layers = {2, 8, 14, 20, 24, 28, 32, 36};
    args.candidate_source_layer = 20;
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

// The synthetic 40-layer Backbone sharded over devs (world_size 1 or 4) as the TP4 geometry lays it out: heads,
// wo_a groups, wo_b columns, shared-expert rows and vocab split by rank; the routed experts EP-split (E / world per
// rank); the rest replicated. World size 1 builds the single-GPU fixture.
inline amiom::model::BackboneWeights make_synthetic_40l_tp_weights(
    std::span<amiom::Device* const> devs, const ModelArgs& args) {
    const auto W = devs.size();
    const auto D = static_cast<std::size_t>(args.dim);
    const auto I = static_cast<std::size_t>(args.moe_inter_dim);
    const auto H = static_cast<std::size_t>(args.n_heads);
    const auto HD = static_cast<std::size_t>(args.head_dim);
    const auto Q = static_cast<std::size_t>(args.q_lora_rank);
    const auto OG = static_cast<std::size_t>(args.o_groups);
    const auto OL = static_cast<std::size_t>(args.o_lora_rank);
    const auto E = static_cast<std::size_t>(args.n_routed_experts);
    const auto V = static_cast<std::size_t>(args.vocab_size);
    constexpr std::size_t kIdxH = 32;
    const auto ID = static_cast<std::size_t>(args.index_head_dim);
    REQUIRE((W == 1u || W == 4u));
    REQUIRE(H % W == 0u);
    REQUIRE(OG % W == 0u);
    REQUIRE(I % W == 0u);
    REQUIRE(V % W == 0u);
    REQUIRE(E % W == 0u);
    const std::size_t HL = H / W, OGL = OG / W, IL = I / W, VL = V / W, EL = E / W;

    amiom::model::BackboneWeights bw;
    bw.args = args;
    bw.world_size = static_cast<int>(W);

    std::vector<std::byte> emb_raw(V * D * sizeof(std::uint16_t));
    auto* emb_u16 = reinterpret_cast<std::uint16_t*>(emb_raw.data());
    for (std::size_t t = 0u; t < V; ++t) {
        for (std::size_t d = 0u; d < D; ++d) {
            const float v = std::sin(static_cast<float>(t * 17u + d) * 0.05f) * 0.25f;
            emb_u16[t * D + d] = amiom::BFloat16::from_float_rne(v).bits;
        }
    }
    bw.embed = amiom::model::TokenEmbedding::from_raw(amiom::gguf::Type::BF16, args.vocab_size, D, std::move(emb_raw));

    const auto exp_w1_bytes = make_finite_mxfp4_payload(I, D, E, 31);
    const auto exp_w3_bytes = make_finite_mxfp4_payload(I, D, E, 32);
    const auto exp_w2_bytes = make_finite_mxfp4_payload(D, I, E, 33);
    const std::size_t w1_slice = exp_w1_bytes.size() / E, w3_slice = exp_w3_bytes.size() / E,
                      w2_slice = exp_w2_bytes.size() / E;
    const auto experts_of = [&](const std::vector<std::byte>& all, std::size_t slice, std::size_t r) {
        const auto first = static_cast<std::ptrdiff_t>(r * EL * slice);
        return std::vector<std::byte>(
            all.begin() + first, all.begin() + first + static_cast<std::ptrdiff_t>(EL * slice));
    };
    const auto is_in = [](const std::vector<int>& vec, int l) {
        return std::find(vec.begin(), vec.end(), l) != vec.end();
    };

    bw.expert_slots.num_layers = args.n_layers;
    bw.expert_slots.num_experts = args.n_routed_experts;
    bw.expert_slots.world_size = static_cast<int>(W);
    bw.expert_slots.layer_formats.assign(
        static_cast<std::size_t>(args.n_layers),
        amiom::model::LayerExpertFormat{
            .matrix_dtypes = {amiom::DataType::MXFP4, amiom::DataType::MXFP4, amiom::DataType::MXFP4},
            .matrix_slice_bytes = {w1_slice, w3_slice, w2_slice},
        });
    bw.expert_slots.map.resize(
        static_cast<std::size_t>(args.n_layers) * static_cast<std::size_t>(args.n_routed_experts));
    bw.expert_slots.pools.resize(W);

    for (std::size_t r = 0; r < W; ++r) {
        amiom::Device& dev = *devs[r];
        const int s = static_cast<int>(r) * 1000;  // rank-local shards get their own values
        const amiom::Tensor norm_d = make_det_f32_tensor(amiom::Shape{D}, 1.0f, dev);
        const amiom::Tensor norm_q = make_det_f32_tensor(amiom::Shape{Q}, 1.0f, dev);
        const amiom::Tensor norm_hd = make_det_f32_tensor(amiom::Shape{HD}, 1.0f, dev);
        const amiom::Tensor norm_idx = make_det_f32_tensor(amiom::Shape{ID}, 1.0f, dev);
        const amiom::Tensor sink_h = make_det_f32_tensor(amiom::Shape{HL}, 0.0f, dev);
        const amiom::Tensor hc_fn = make_det_f32_tensor(amiom::Shape{24u, 4u * D}, 0.002f, dev);
        const amiom::Tensor hc_base = make_det_f32_tensor(amiom::Shape{24u}, 0.0f, dev);
        const amiom::Tensor hc_scale = make_det_f32_tensor(amiom::Shape{3u}, 0.1f, dev);

        const amiom::Tensor wq_a = make_det_bf16_tensor(amiom::Shape{Q, D}, 0.02f, 10, dev);
        const amiom::model::DenseMatrixWeight wq_b = make_bf16_dense(amiom::Shape{HL * HD, Q}, 0.02f, 11 + s, dev);
        const amiom::Tensor wkv = make_det_bf16_tensor(amiom::Shape{HD, D}, 0.02f, 12, dev);
        const amiom::Tensor wo_a = make_det_bf16_tensor(amiom::Shape{OGL, OL, (H * HD) / OG}, 0.02f, 13 + s, dev);
        const amiom::model::DenseMatrixWeight wo_b = make_bf16_dense(amiom::Shape{D, OGL * OL}, 0.02f, 14 + s, dev);
        const amiom::Tensor comp_wkv = make_det_bf16_tensor(amiom::Shape{HD, D}, 0.02f, 15, dev);
        const amiom::Tensor comp_wgate = make_det_bf16_tensor(amiom::Shape{HD, D}, 0.02f, 16, dev);
        const amiom::Tensor idx_wk = make_det_bf16_tensor(amiom::Shape{ID, HD}, 0.02f, 17, dev);
        const amiom::Tensor idx_wq_b = make_det_bf16_tensor(amiom::Shape{kIdxH * ID, Q}, 0.02f, 18, dev);
        const amiom::Tensor idx_wproj = make_det_bf16_tensor(amiom::Shape{kIdxH, D}, 0.02f, 19, dev);
        const amiom::Tensor gate_w = make_det_bf16_tensor(amiom::Shape{E, D}, 0.05f, 20, dev);
        const amiom::Tensor gate_b = make_det_f32_tensor(amiom::Shape{E}, 0.0f, dev);
        const amiom::model::DenseMatrixWeight sh_w1 = make_bf16_dense(amiom::Shape{IL, D}, 0.02f, 21 + s, dev);
        const amiom::model::DenseMatrixWeight sh_w3 = make_bf16_dense(amiom::Shape{IL, D}, 0.02f, 22 + s, dev);
        const amiom::model::DenseMatrixWeight sh_w2 = make_bf16_dense(amiom::Shape{D, IL}, 0.02f, 23 + s, dev);
        const amiom::Tensor exp_w1 = amiom::Tensor::from_vector<std::byte>(
            experts_of(exp_w1_bytes, w1_slice, r), amiom::Shape{EL, I, D}, amiom::DataType::MXFP4, dev);
        const amiom::Tensor exp_w3 = amiom::Tensor::from_vector<std::byte>(
            experts_of(exp_w3_bytes, w3_slice, r), amiom::Shape{EL, I, D}, amiom::DataType::MXFP4, dev);
        const amiom::Tensor exp_w2 = amiom::Tensor::from_vector<std::byte>(
            experts_of(exp_w2_bytes, w2_slice, r), amiom::Shape{EL, D, I}, amiom::DataType::MXFP4, dev);

        amiom::model::RankWeights rw;
        rw.rank = static_cast<int>(r);
        rw.device = &dev;
        rw.vocab_offset = static_cast<std::int32_t>(r * VL);
        rw.vocab_local = static_cast<std::int32_t>(VL);
        rw.index_n_heads = static_cast<int>(kIdxH);
        rw.output_norm = norm_d;
        rw.output_weight = make_bf16_dense(amiom::Shape{VL, D}, 0.05f, 99 + s, dev);
        rw.layers.resize(static_cast<std::size_t>(args.n_layers));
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

        bw.expert_slots.pools[r].resize(static_cast<std::size_t>(args.n_layers));
        for (int l = 0; l < args.n_layers; ++l) {
            auto& pool = bw.expert_slots.pools[r][static_cast<std::size_t>(l)];
            pool.w1 = exp_w1;
            pool.w3 = exp_w3;
            pool.w2 = exp_w2;
            for (std::size_t k = 0; k < EL; ++k) {
                const auto e = static_cast<int>(r * EL + k);
                pool.expert_ids.push_back(e);
                bw.expert_slots.map
                    [static_cast<std::size_t>(l) * static_cast<std::size_t>(args.n_routed_experts) +
                     static_cast<std::size_t>(e)] =
                    amiom::model::ExpertSlot{.rank = static_cast<std::int8_t>(r), .slot = static_cast<int>(k)};
            }
        }
    }
    return bw;
}

inline amiom::model::BackboneWeights make_synthetic_40l_weights(amiom::Device& dev) {
    amiom::Device* const one[] = {&dev};
    return make_synthetic_40l_tp_weights(one, make_synthetic_40l_args());
}

// TP4 variant of the synthetic args: 32 heads (8 per rank), 8 wo_a groups (2 per rank), shared expert 1024 (256 per
// rank), as the single-GPU fixture has per GPU.
inline ModelArgs make_synthetic_40l_tp4_args() {
    ModelArgs args = make_synthetic_40l_args();
    args.n_heads = 32;
    args.o_groups = 8;
    args.moe_inter_dim = 1024;
    return args;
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

inline float max_f32_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    float max_diff = 0.0f;
    for (std::size_t i = 0u; i < a.size(); ++i) {
        // Carry state uses -inf in unused score slots; identical -inf matches cleanly.
        if (std::isinf(a[i]) && std::isinf(b[i]) && (std::signbit(a[i]) == std::signbit(b[i]))) {
            continue;
        }
        REQUIRE(!std::isnan(a[i]));
        REQUIRE(!std::isnan(b[i]));
        REQUIRE(std::isfinite(a[i]));
        REQUIRE(std::isfinite(b[i]));
        max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
    }
    return max_diff;
}

template <class T>
inline std::vector<std::byte> to_raw_bytes(std::span<const T> values) {
    std::vector<std::byte> out(values.size() * sizeof(T));
    if (!out.empty()) {
        std::memcpy(out.data(), values.data(), out.size());
    }
    return out;
}

inline std::vector<std::byte> make_engram_i8_table(int layer, std::uint64_t rows) {
    std::vector<std::byte> bytes(rows * amiom::engram::kRowBytes);
    for (std::uint64_t r = 0u; r < rows; ++r) {
        std::byte* row = bytes.data() + r * amiom::engram::kRowBytes;
        for (std::uint64_t c = 0u; c < amiom::engram::kRowBytes; ++c) {
            if (c < 256u) {
                const std::uint64_t mix = r * 37u + c * 13u + static_cast<std::uint64_t>(layer) * 7u;
                auto v = static_cast<std::uint8_t>(mix & 0x7Eu);
                if (((r + c) & 1u) != 0u) {
                    v |= 0x80u;
                }
                row[c] = static_cast<std::byte>(v);
            } else {
                row[c] = static_cast<std::byte>(120u + ((r + c + static_cast<std::uint64_t>(layer)) % 10u));
            }
        }
    }
    return bytes;
}

struct Synthetic40lEngram {
    std::unique_ptr<amiom::test::TempDir> dir;
    std::unique_ptr<amiom::GgufSet> gguf;
    std::unique_ptr<amiom::engram::HashPolicy> policy;
    amiom::model::BackboneWeights weights;
};

// The synthetic 40-layer Backbone with Engram on layers {1, 14}: the Engram tables (64 rows each, ~0.1 MiB) go to a
// TempDir GGUF the HashPolicy and EngramStreamer open.
inline Synthetic40lEngram make_synthetic_40l_engram(amiom::Device& dev) {
    constexpr std::array<int, 2> kLayers{1, 14};
    constexpr std::uint32_t kRows = 64u;
    Synthetic40lEngram fx;
    fx.dir = std::make_unique<amiom::test::TempDir>();
    fx.weights = make_synthetic_40l_weights(dev);
    ModelArgs& args = fx.weights.args;
    args.engram_layer_ids = {kLayers[0], kLayers[1]};

    amiom::test::GgufWriter w;
    w.set_alignment(4096);
    w.add_string("general.architecture", "deepseek41");
    w.add_u32("deepseek41.block_count", static_cast<std::uint32_t>(args.n_layers));
    // GgufSet checks the stacked expert tensors against these; the Backbone's experts are all Hot (in VRAM), so the
    // file only carries 32x32 single-expert placeholders.
    w.add_u32("deepseek41.expert_count", 1u);
    w.add_u32("deepseek41.embedding_length", 32u);
    w.add_u32("deepseek41.expert_feed_forward_length", 32u);
    std::vector<std::int32_t> token_map(static_cast<std::size_t>(args.vocab_size));
    for (int i = 0; i < args.vocab_size; ++i) {
        token_map[static_cast<std::size_t>(i)] = i * 3 + 1;
    }
    std::vector<std::int64_t> primes(std::size_t{2} * amiom::engram::kColumns);
    std::vector<std::int64_t> offsets(std::size_t{2} * amiom::engram::kColumns);
    std::vector<std::int64_t> mults(std::size_t{2} * amiom::engram::kMultipliers);
    for (std::size_t t = 0u; t < 2u; ++t) {
        for (int c = 0; c < amiom::engram::kColumns; ++c) {
            const std::int64_t p = std::max<std::int64_t>(2, kRows / 2 - (c % 5));
            primes[t * amiom::engram::kColumns + static_cast<std::size_t>(c)] = p;
            offsets[t * amiom::engram::kColumns + static_cast<std::size_t>(c)] =
                std::min<std::int64_t>(c % 7, std::max<std::int64_t>(0, kRows - p));
        }
        for (int m = 0; m < amiom::engram::kMultipliers; ++m) {
            mults[t * amiom::engram::kMultipliers + static_cast<std::size_t>(m)] =
                1000003LL * (m + 1) + static_cast<std::int64_t>(t) * 97LL;
        }
    }
    w.add_bool("deepseek41.engram.present", true);
    w.add_i32_array("deepseek41.engram.layer_ids", std::vector<std::int32_t>{kLayers[0], kLayers[1]});
    w.add_i32_array(
        "deepseek41.engram.num_embeddings",
        std::vector<std::int32_t>{static_cast<std::int32_t>(kRows), static_cast<std::int32_t>(kRows)});
    w.add_u32("deepseek41.engram_head_dim", 256);
    w.add_u32("deepseek41.engram_n_heads", 8);
    w.add_u32("deepseek41.engram_max_ngram_size", 4);
    w.add_u32("deepseek41.engram_pad_token_id", 2);
    w.add_tensor(
        "engram_token_map.weight",
        amiom::gguf::Type::I32,
        {static_cast<std::uint64_t>(args.vocab_size)},
        to_raw_bytes<std::int32_t>(token_map));
    w.add_tensor(
        "engram_primes.weight",
        amiom::gguf::Type::I64,
        {static_cast<std::uint64_t>(amiom::engram::kColumns), 2u},
        to_raw_bytes<std::int64_t>(primes));
    w.add_tensor(
        "engram_offsets.weight",
        amiom::gguf::Type::I64,
        {static_cast<std::uint64_t>(amiom::engram::kColumns), 2u},
        to_raw_bytes<std::int64_t>(offsets));
    w.add_tensor(
        "engram_multipliers.weight",
        amiom::gguf::Type::I64,
        {static_cast<std::uint64_t>(amiom::engram::kMultipliers), 2u},
        to_raw_bytes<std::int64_t>(mults));
    for (const int l : kLayers) {
        w.add_tensor(
            "blk." + std::to_string(l) + ".engram_embed.weight",
            amiom::gguf::Type::I8,
            {amiom::engram::kRowBytes, kRows},
            make_engram_i8_table(l, kRows));
    }
    const std::vector<std::byte> placeholder = make_finite_mxfp4_payload(32u, 32u, 1u, 1);
    for (int l = 0; l < args.n_layers; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        for (const char* m : {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"}) {
            w.add_tensor(pfx + m + ".weight", amiom::gguf::Type::MXFP4, {32u, 32u, 1u}, placeholder);
        }
    }
    const std::filesystem::path path = fx.dir->path("engram_40l.gguf");
    w.write(path);
    fx.gguf = std::make_unique<amiom::GgufSet>(path);
    fx.policy = amiom::engram::HashPolicy::open(*fx.gguf);

    const auto D = static_cast<std::size_t>(args.dim);
    constexpr auto kEngramIn = static_cast<std::size_t>(amiom::engram::kTokenValues);
    const amiom::model::DenseMatrixWeight eng_wkv = make_bf16_dense(amiom::Shape{5u * D, kEngramIn}, 0.01f, 64, dev);
    const amiom::Tensor eng_q = make_det_bf16_tensor(amiom::Shape{4u, D}, 0.05f, 65, dev);
    const amiom::Tensor eng_k = make_det_bf16_tensor(amiom::Shape{4u, D}, 0.05f, 66, dev);
    for (const int l : kLayers) {
        auto& lw = fx.weights.ranks[0].layers[static_cast<std::size_t>(l)];
        lw.has_engram = true;
        lw.engram_wkv = eng_wkv;
        lw.engram_q_weight = eng_q;
        lw.engram_k_weight = eng_k;
    }
    return fx;
}

}  // namespace amiom::test::models
