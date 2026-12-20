// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/engram/policy.hpp"
#include "amiom/engram/streamer.hpp"
#include "amiom/graph.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/ced_prefill.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/graph_runner.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/model/kv_reach.hpp"
#include "amiom/model/layer_table.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/model/step_state.hpp"
#include "amiom/model/weights.hpp"
#include "gguf_writer.hpp"
#include "models/deepseek/graph_runner.hpp"
#include "temp_dir.hpp"

namespace {

using amiom::model::GraphBucketConfig;
using amiom::model::KvMode;
using amiom::model::LayerTable;
using amiom::model::ModelArgs;
using amiom::model::PrefillScratchLease;
using amiom::model::PrefillScratchState;
using amiom::model::PrefillTailSpan;
using amiom::model::StepInputs;
using amiom::model::detail::bucket_comp_cols;
using amiom::model::detail::detect_cold_present;
using amiom::model::detail::EmbedExpandKey;
using amiom::model::detail::EmbedExpandKeyHash;
using amiom::model::detail::hash_indexer_tiles;
using amiom::model::detail::hash_swa_copy_spans;
using amiom::model::detail::HostStepMetadata;
using amiom::model::detail::IndexerTile;
using amiom::model::detail::kPoisonBf16Bits;
using amiom::model::detail::kPoisonF32Bits;
using amiom::model::detail::kPoisonIdSentinel;
using amiom::model::detail::kSkipRowSentinel;
using amiom::model::detail::pack_step_metadata_into;
using amiom::model::detail::PadRowPoisonPlan;
using amiom::model::detail::plan_pad_row_poison;
using amiom::model::detail::remap_local_hot_into;
using amiom::model::detail::SegmentABodyKey;
using amiom::model::detail::SegmentABodyKeyHash;
using amiom::model::detail::SegmentAPreEngramKey;
using amiom::model::detail::SegmentAPreEngramKeyHash;
using amiom::model::detail::SegmentBKey;
using amiom::model::detail::SegmentBKeyHash;
using amiom::model::detail::SegmentHKey;
using amiom::model::detail::SegmentHKeyHash;
using amiom::model::detail::select_bucket;
using amiom::model::detail::StepMetadataStagingView;
using amiom::model::detail::SwaRingCopySpan;
using amiom::model::detail::validate_bucket_config;

template <typename T>
concept HasPublicUpdateTailBytes = requires(T& lease) { lease.update_tail_bytes(0, std::size_t{0}); };

static_assert(!std::is_copy_constructible_v<PrefillScratchLease>);
static_assert(!std::is_copy_assignable_v<PrefillScratchLease>);
static_assert(std::is_move_constructible_v<PrefillScratchLease>);
static_assert(std::is_move_assignable_v<PrefillScratchLease>);
static_assert(!HasPublicUpdateTailBytes<PrefillScratchLease>);

inline constexpr std::string_view kDs41ConfigJson = R"json(
{
    "vocab_size": 129280,
    "dim": 5120,
    "moe_inter_dim": 2304,
    "n_layers": 40,
    "n_mtp_layers": 3,
    "dspark_block_size": 5,
    "dspark_noise_token_id": 128799,
    "dspark_target_layer_ids": [37, 38, 39],
    "dspark_markov_rank": 256,
    "dspark_n_routed_experts": 128,
    "dspark_n_activated_experts": 3,
    "n_heads": 64,
    "n_routed_experts": 384,
    "n_shared_experts": 1,
    "n_activated_experts": 6,
    "score_func": "sqrtsoftplus",
    "route_scale": 1.5,
    "swiglu_limit": 10.0,
    "q_lora_rank": 1280,
    "head_dim": 512,
    "rope_head_dim": 64,
    "norm_eps": 1e-20,
    "o_groups": 8,
    "o_lora_rank": 1024,
    "window_size": 128,
    "kv_source_layers": [2, 8, 14, 20],
    "index_source_layers": [2, 8, 14, 20, 24, 28, 32, 36],
    "original_seq_len": 65536,
    "rope_theta": 10000,
    "rope_factor": 16,
    "beta_fast": 32,
    "beta_slow": 1,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 512,
    "candidate_source_layer": 20,
    "candidate_topk_blocks": 2048,
    "candidate_block_size": 8,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-06,
    "engram_layer_ids": [1, 14],
    "engram_vocab_size": 16000000,
    "engram_num_embeddings": [384006168, 384016682],
    "engram_max_ngram_size": 4,
    "engram_pad_id": 2,
    "engram_compressed_vocab_size": 99092,
    "compress_rope_theta": 160000,
    "compress_ratios": [0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]
}
)json";

ModelArgs make_ds41_args() { return ModelArgs::parse(kDs41ConfigJson); }

ModelArgs make_synthetic_40l_args() {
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

std::vector<std::byte> make_finite_mxfp4_payload(std::size_t rows, std::size_t cols, std::size_t experts, int seed) {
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

amiom::Tensor make_det_bf16_tensor(amiom::Shape shape, float scale, int seed, amiom::Device& dev) {
    const std::size_t n = shape.numel();
    std::vector<std::uint16_t> host(n);
    for (std::size_t i = 0u; i < n; ++i) {
        const std::uint32_t h =
            static_cast<std::uint32_t>((i * 2654435761u) ^ (static_cast<std::uint32_t>(seed) * 2246822519u));
        const float v = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * scale;
        host[i] = amiom::BFloat16::from_float_rne(v).bits;
    }
    return amiom::Tensor::from_vector<std::uint16_t>(host, std::move(shape), amiom::DataType::BF16, dev);
}

amiom::Tensor make_det_f32_tensor(amiom::Shape shape, float val, amiom::Device& dev) {
    std::vector<float> host(shape.numel(), val);
    return amiom::Tensor::from_vector<float>(host, std::move(shape), amiom::DataType::F32, dev);
}

amiom::model::DenseMatrixWeight make_bf16_dense(amiom::Shape shape, float scale, int seed, amiom::Device& dev) {
    amiom::model::DenseMatrixWeight w;
    w.kind = amiom::model::DenseMatrixWeight::Kind::Bf16;
    w.raw = make_det_bf16_tensor(std::move(shape), scale, seed, dev);
    return w;
}

amiom::model::BackboneWeights make_synthetic_40l_weights(amiom::Device& dev) {
    const ModelArgs args = make_synthetic_40l_args();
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
    bw.expert_slots.map.resize(static_cast<std::size_t>(args.n_layers * args.n_routed_experts));
    bw.expert_slots.pools.resize(1);
    bw.expert_slots.pools[0].resize(static_cast<std::size_t>(args.n_layers));
    for (int l = 0; l < args.n_layers; ++l) {
        auto& pool = bw.expert_slots.pools[0][static_cast<std::size_t>(l)];
        pool.w1 = exp_w1;
        pool.w3 = exp_w3;
        pool.w2 = exp_w2;
        pool.expert_ids = {0, 1, 2, 3};
        for (int e = 0; e < args.n_routed_experts; ++e) {
            bw.expert_slots.map[static_cast<std::size_t>(l * args.n_routed_experts + e)] =
                amiom::model::ExpertSlot{.rank = 0, .slot = e};
        }
    }
    return bw;
}

float max_bf16_abs_diff(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b) {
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

float max_f32_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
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
std::vector<std::byte> to_raw_bytes(std::span<const T> values) {
    std::vector<std::byte> out(values.size() * sizeof(T));
    if (!out.empty()) {
        std::memcpy(out.data(), values.data(), out.size());
    }
    return out;
}

std::vector<std::byte> make_engram_i8_table(int layer, std::uint64_t rows) {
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

struct EngramColdFixture {
    std::unique_ptr<amiom::test::TempDir> dir;
    std::unique_ptr<amiom::GgufSet> gguf;
    std::unique_ptr<amiom::engram::HashPolicy> policy;
    amiom::model::BackboneWeights weights;
};

// Builds a compact 4-layer DS4.1 fixture with Engram layers {1, 3}, ratio-2 KV source L2,
// ratio-1 KV/candidate source L3, Hot experts {0, 1}, and Cold experts {2, 3} stored in a
// ~1.8 MiB TempDir GGUF (well within the 8 MiB write budget).
EngramColdFixture make_engram_cold_fixture(amiom::Device& dev) {
    EngramColdFixture fx;
    fx.dir = std::make_unique<amiom::test::TempDir>();

    ModelArgs args;
    args.vocab_size = 64;
    args.dim = 256;
    args.n_layers = 5;
    args.head_dim = 512;
    args.index_head_dim = 128;
    args.window_size = 128;
    args.compress_ratios = {0, 0, 2, 1, 1};
    args.kv_source_layers = {2, 3};
    args.index_source_layers = {2, 3, 4};
    args.candidate_source_layer = 3;
    args.n_activated_experts = 2;
    args.route_scale = 1.5;
    args.n_routed_experts = 4;
    args.moe_inter_dim = 256;
    args.swiglu_limit = 10.0;
    args.engram_layer_ids = {1, 3};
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
    constexpr std::size_t kEngramIn = static_cast<std::size_t>(amiom::engram::kTokenValues);
    constexpr std::uint32_t kEngramRows0 = 64u;
    constexpr std::uint32_t kEngramRows1 = 64u;

    // Write compact GGUF containing both Engram tables (L1, L3) and MXFP4 routed experts (L0..3).
    amiom::test::GgufWriter w;
    w.set_alignment(4096);
    w.add_string("general.architecture", "deepseek41");
    w.add_u32("deepseek41.block_count", static_cast<std::uint32_t>(args.n_layers));
    w.add_u32("deepseek41.expert_count", static_cast<std::uint32_t>(args.n_routed_experts));
    w.add_u32("deepseek41.embedding_length", static_cast<std::uint32_t>(args.dim));
    w.add_u32("deepseek41.expert_feed_forward_length", static_cast<std::uint32_t>(args.moe_inter_dim));

    std::vector<std::int32_t> token_map(static_cast<std::size_t>(args.vocab_size));
    for (int i = 0; i < args.vocab_size; ++i) {
        token_map[static_cast<std::size_t>(i)] = i * 3 + 1;
    }
    std::vector<std::int64_t> primes(2u * amiom::engram::kColumns);
    std::vector<std::int64_t> offsets(2u * amiom::engram::kColumns);
    std::vector<std::int64_t> mults(2u * amiom::engram::kMultipliers);
    for (std::size_t t = 0u; t < 2u; ++t) {
        const std::int64_t rows = (t == 0u) ? kEngramRows0 : kEngramRows1;
        for (int c = 0; c < amiom::engram::kColumns; ++c) {
            const std::int64_t p = std::max<std::int64_t>(2, rows / 2 - (c % 5));
            const std::int64_t off = std::min<std::int64_t>(c % 7, std::max<std::int64_t>(0, rows - p));
            primes[t * amiom::engram::kColumns + static_cast<std::size_t>(c)] = p;
            offsets[t * amiom::engram::kColumns + static_cast<std::size_t>(c)] = off;
        }
        for (int m = 0; m < amiom::engram::kMultipliers; ++m) {
            mults[t * amiom::engram::kMultipliers + static_cast<std::size_t>(m)] =
                1000003LL * (m + 1) + static_cast<std::int64_t>(t) * 97LL;
        }
    }
    w.add_bool("deepseek41.engram.present", true);
    w.add_i32_array("deepseek41.engram.layer_ids", std::vector<std::int32_t>{1, 3});
    w.add_i32_array(
        "deepseek41.engram.num_embeddings",
        std::vector<std::int32_t>{static_cast<std::int32_t>(kEngramRows0), static_cast<std::int32_t>(kEngramRows1)});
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
    w.add_tensor(
        "blk.1.engram_embed.weight",
        amiom::gguf::Type::I8,
        {amiom::engram::kRowBytes, kEngramRows0},
        make_engram_i8_table(1, kEngramRows0));
    w.add_tensor(
        "blk.3.engram_embed.weight",
        amiom::gguf::Type::I8,
        {amiom::engram::kRowBytes, kEngramRows1},
        make_engram_i8_table(3, kEngramRows1));

    const auto exp_w1_all = make_finite_mxfp4_payload(I, D, E, 41);
    const auto exp_w3_all = make_finite_mxfp4_payload(I, D, E, 42);
    const auto exp_w2_all = make_finite_mxfp4_payload(D, I, E, 43);
    for (int l = 0; l < args.n_layers; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        w.add_tensor(pfx + "ffn_gate_exps.weight", amiom::gguf::Type::MXFP4, {D, I, E}, exp_w1_all);
        w.add_tensor(pfx + "ffn_up_exps.weight", amiom::gguf::Type::MXFP4, {D, I, E}, exp_w3_all);
        w.add_tensor(pfx + "ffn_down_exps.weight", amiom::gguf::Type::MXFP4, {I, D, E}, exp_w2_all);
    }
    const std::filesystem::path gguf_path = fx.dir->path("engram_cold.gguf");
    w.write(gguf_path);
    fx.gguf = std::make_unique<amiom::GgufSet>(gguf_path);
    fx.policy = amiom::engram::HashPolicy::open(*fx.gguf);

    // Populate BackboneWeights with Hot experts {0, 1} on GPU and Cold experts {2, 3} in GGUF.
    // Bias router strongly toward expert 2 (Cold) and expert 0 (Hot) so both paths execute every step.
    amiom::model::BackboneWeights bw;
    bw.args = args;
    bw.world_size = 1;

    std::vector<std::byte> emb_raw(static_cast<std::size_t>(args.vocab_size) * D * sizeof(std::uint16_t));
    auto* emb_u16 = reinterpret_cast<std::uint16_t*>(emb_raw.data());
    for (std::size_t t = 0u; t < static_cast<std::size_t>(args.vocab_size); ++t) {
        for (std::size_t d = 0u; d < D; ++d) {
            const float v = std::sin(static_cast<float>(t * 19u + d) * 0.07f) * 0.25f;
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
    const amiom::Tensor wq_a = make_det_bf16_tensor(amiom::Shape{Q, D}, 0.02f, 50, dev);
    const amiom::model::DenseMatrixWeight wq_b = make_bf16_dense(amiom::Shape{H * HD, Q}, 0.02f, 51, dev);
    const amiom::Tensor wkv = make_det_bf16_tensor(amiom::Shape{HD, D}, 0.02f, 52, dev);
    const amiom::Tensor wo_a = make_det_bf16_tensor(amiom::Shape{OG, OL, (H * HD) / OG}, 0.02f, 53, dev);
    const amiom::model::DenseMatrixWeight wo_b = make_bf16_dense(amiom::Shape{D, OG * OL}, 0.02f, 54, dev);
    const amiom::Tensor comp_wkv = make_det_bf16_tensor(amiom::Shape{HD, D}, 0.02f, 55, dev);
    const amiom::Tensor comp_wgate = make_det_bf16_tensor(amiom::Shape{HD, D}, 0.02f, 56, dev);
    const amiom::Tensor idx_wk = make_det_bf16_tensor(amiom::Shape{ID, HD}, 0.02f, 57, dev);
    const amiom::Tensor idx_wq_b = make_det_bf16_tensor(amiom::Shape{kIdxH * ID, Q}, 0.02f, 58, dev);
    const amiom::Tensor idx_wproj = make_det_bf16_tensor(amiom::Shape{kIdxH, D}, 0.02f, 59, dev);
    const amiom::Tensor gate_w = make_det_bf16_tensor(amiom::Shape{E, D}, 0.05f, 60, dev);
    const std::vector<float> gate_b_host{2.5f, -1.0f, 3.0f, -1.0f};  // favors expert 0 (Hot) & expert 2 (Cold)
    const amiom::Tensor gate_b =
        amiom::Tensor::from_vector<float>(gate_b_host, amiom::Shape{E}, amiom::DataType::F32, dev);
    const amiom::model::DenseMatrixWeight sh_w1 = make_bf16_dense(amiom::Shape{I, D}, 0.02f, 61, dev);
    const amiom::model::DenseMatrixWeight sh_w3 = make_bf16_dense(amiom::Shape{I, D}, 0.02f, 62, dev);
    const amiom::model::DenseMatrixWeight sh_w2 = make_bf16_dense(amiom::Shape{D, I}, 0.02f, 63, dev);
    const amiom::model::DenseMatrixWeight eng_wkv = make_bf16_dense(amiom::Shape{5u * D, kEngramIn}, 0.01f, 64, dev);
    const amiom::Tensor eng_q = make_det_bf16_tensor(amiom::Shape{4u, D}, 0.05f, 65, dev);
    const amiom::Tensor eng_k = make_det_bf16_tensor(amiom::Shape{4u, D}, 0.05f, 66, dev);

    const std::size_t w1_slice = exp_w1_all.size() / E;
    const std::size_t w3_slice = exp_w3_all.size() / E;
    const std::size_t w2_slice = exp_w2_all.size() / E;
    std::vector<std::byte> hot_w1(exp_w1_all.begin(), exp_w1_all.begin() + static_cast<std::ptrdiff_t>(2u * w1_slice));
    std::vector<std::byte> hot_w3(exp_w3_all.begin(), exp_w3_all.begin() + static_cast<std::ptrdiff_t>(2u * w3_slice));
    std::vector<std::byte> hot_w2(exp_w2_all.begin(), exp_w2_all.begin() + static_cast<std::ptrdiff_t>(2u * w2_slice));
    const amiom::Tensor exp_w1_hot =
        amiom::Tensor::from_vector<std::byte>(hot_w1, amiom::Shape{2u, I, D}, amiom::DataType::MXFP4, dev);
    const amiom::Tensor exp_w3_hot =
        amiom::Tensor::from_vector<std::byte>(hot_w3, amiom::Shape{2u, I, D}, amiom::DataType::MXFP4, dev);
    const amiom::Tensor exp_w2_hot =
        amiom::Tensor::from_vector<std::byte>(hot_w2, amiom::Shape{2u, D, I}, amiom::DataType::MXFP4, dev);

    amiom::model::RankWeights rw;
    rw.rank = 0;
    rw.device = &dev;
    rw.vocab_offset = 0;
    rw.vocab_local = args.vocab_size;
    rw.index_n_heads = static_cast<int>(kIdxH);
    rw.output_norm = norm_d;
    rw.output_weight = make_bf16_dense(amiom::Shape{static_cast<std::size_t>(args.vocab_size), D}, 0.05f, 67, dev);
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
        if (l == 2 || l == 3) {
            lw.comp_norm = norm_hd;
            lw.comp_wkv = comp_wkv;
            if (l == 2) {
                lw.comp_wgate = comp_wgate;
            }
            lw.idx_wk = idx_wk;
            lw.idx_k_norm = norm_idx;
        }
        if (l == 2 || l == 3 || l == 4) {
            lw.idx_wq_b = idx_wq_b;
            lw.idx_weights_proj = idx_wproj;
        }
        lw.hc_attn_fn = hc_fn;
        lw.hc_attn_base = hc_base;
        lw.hc_attn_scale = hc_scale;
        lw.hc_ffn_fn = hc_fn;
        lw.hc_ffn_base = hc_base;
        lw.hc_ffn_scale = hc_scale;
        if (l == 1 || l == 3) {
            lw.has_engram = true;
            lw.engram_wkv = eng_wkv;
            lw.engram_q_weight = eng_q;
            lw.engram_k_weight = eng_k;
        }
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
            .matrix_slice_bytes = {w1_slice, w3_slice, w2_slice},
        });
    bw.expert_slots.map.resize(static_cast<std::size_t>(args.n_layers * args.n_routed_experts));
    bw.expert_slots.pools.resize(1);
    bw.expert_slots.pools[0].resize(static_cast<std::size_t>(args.n_layers));
    for (int l = 0; l < args.n_layers; ++l) {
        auto& pool = bw.expert_slots.pools[0][static_cast<std::size_t>(l)];
        pool.w1 = exp_w1_hot;
        pool.w3 = exp_w3_hot;
        pool.w2 = exp_w2_hot;
        pool.expert_ids = {0, 1};
        bw.expert_slots.map[static_cast<std::size_t>(l * args.n_routed_experts + 0)] =
            amiom::model::ExpertSlot{.rank = 0, .slot = 0};
        bw.expert_slots.map[static_cast<std::size_t>(l * args.n_routed_experts + 1)] =
            amiom::model::ExpertSlot{.rank = 0, .slot = 1};
        bw.expert_slots.map[static_cast<std::size_t>(l * args.n_routed_experts + 2)] =
            amiom::model::ExpertSlot{.rank = -1, .slot = -1};
        bw.expert_slots.map[static_cast<std::size_t>(l * args.n_routed_experts + 3)] =
            amiom::model::ExpertSlot{.rank = -1, .slot = -1};
    }
    fx.weights = std::move(bw);
    return fx;
}

class CaptureCheckingColdHook final : public amiom::model::ColdExpertHook {
public:
    CaptureCheckingColdHook(amiom::model::ColdExpertHook& inner, amiom::Device& dev) : inner_(inner), dev_(dev) {}

    void dispatch(const amiom::model::ColdExpertDispatchArgs& args) override {
        ++dispatch_calls;
        if (amiom::Graph::is_capturing(dev_.compute_stream())) {
            ++saw_capturing_compute_stream;
        }
        if (amiom::Graph::is_capturing(dev_.transfer_stream())) {
            ++saw_capturing_transfer_stream;
        }
        inner_.dispatch(args);
    }

    int dispatch_calls = 0;
    int saw_capturing_compute_stream = 0;
    int saw_capturing_transfer_stream = 0;

private:
    amiom::model::ColdExpertHook& inner_;
    amiom::Device& dev_;
};

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("bucket_config_and_selection defaults, smallest bucket >= live_rows, and invalid rejection") {
        const GraphBucketConfig def{};
        CHECK(def.decode_buckets == std::vector<std::int32_t>{1, 2, 4, 8, 16, 24, 32, 48});
        CHECK(def.prefill_buckets == std::vector<std::int32_t>{64, 128, 256, 512, 1024, 2048, 4096});
        CHECK(def.enable_graphs == true);
        CHECK(def.poison_pad_rows == false);
        CHECK_NOTHROW(validate_bucket_config(def));

        // Exact & partial bucket picks
        CHECK(select_bucket(def.decode_buckets, 1) == 1);
        CHECK(select_bucket(def.decode_buckets, 2) == 2);
        CHECK(select_bucket(def.decode_buckets, 3) == 4);
        CHECK(select_bucket(def.decode_buckets, 5) == 8);
        CHECK(select_bucket(def.decode_buckets, 17) == 24);
        CHECK(select_bucket(def.decode_buckets, 33) == 48);
        CHECK(select_bucket(def.decode_buckets, 48) == 48);

        CHECK(select_bucket(def.prefill_buckets, 1) == 64);
        CHECK(select_bucket(def.prefill_buckets, 64) == 64);
        CHECK(select_bucket(def.prefill_buckets, 65) == 128);
        CHECK(select_bucket(def.prefill_buckets, 2049) == 4096);

        // Out-of-range live_rows rejected
        CHECK_THROWS_AS((void)select_bucket(def.decode_buckets, 0), std::invalid_argument);
        CHECK_THROWS_AS((void)select_bucket(def.decode_buckets, -3), std::invalid_argument);
        CHECK_THROWS_AS((void)select_bucket(def.decode_buckets, 49), std::invalid_argument);
        CHECK_THROWS_AS((void)select_bucket(def.prefill_buckets, 4097), std::invalid_argument);

        // Empty / non-positive / unsorted / duplicate configs rejected
        {
            GraphBucketConfig bad = def;
            bad.decode_buckets.clear();
            CHECK_THROWS_AS(validate_bucket_config(bad), std::invalid_argument);
        }
        {
            GraphBucketConfig bad = def;
            bad.prefill_buckets.clear();
            CHECK_THROWS_AS(validate_bucket_config(bad), std::invalid_argument);
        }
        {
            GraphBucketConfig bad = def;
            bad.decode_buckets = {0, 2, 4};
            CHECK_THROWS_AS(validate_bucket_config(bad), std::invalid_argument);
        }
        {
            GraphBucketConfig bad = def;
            bad.decode_buckets = {1, 4, 2};
            CHECK_THROWS_AS(validate_bucket_config(bad), std::invalid_argument);
        }
        {
            GraphBucketConfig bad = def;
            bad.prefill_buckets = {64, 64, 128};
            CHECK_THROWS_AS(validate_bucket_config(bad), std::invalid_argument);
        }
        {
            const std::array<std::int32_t, 0> empty{};
            CHECK_THROWS_AS((void)select_bucket(empty, 1), std::invalid_argument);
            const std::array<std::int32_t, 3> unsorted{1, 8, 4};
            CHECK_THROWS_AS((void)select_bucket(unsorted, 2), std::invalid_argument);
        }
    }

    TEST_CASE("step_metadata_and_swa_sentinels packs live rows and -1/0 sentinels on pad rows") {
        const ModelArgs args = make_ds41_args();
        const LayerTable table = LayerTable::build(args, 4096, 256, 1);

        const std::array<std::int32_t, 3> toks{10, 20, 30};
        const std::array<std::int64_t, 3> pos{4, 5, 6};
        const StepInputs inputs{
            .step_id = 7,
            .bucket_rows = 8,
            .token_ids = toks,
            .positions = pos,
        };

        constexpr std::size_t kR = 8u;
        constexpr std::size_t kW = 128u;
        constexpr std::size_t kHc = 4u;
        std::array<std::int32_t, 1> active_tokens{-99};
        std::vector<std::int32_t> positions(kR, 999);
        std::vector<std::int32_t> group_pos2(kR, 999);
        std::vector<std::int32_t> swa_write_rows(kR, 999);
        std::vector<std::int32_t> comp_write_rows1(kR, 999);
        std::vector<std::int32_t> comp_write_rows2(kR, 999);
        std::vector<std::int32_t> partner_batch_row(kR, 999);
        std::vector<std::int32_t> partner_state_slot(kR, 999);
        std::vector<std::int32_t> write_state_slot(kR, 999);
        std::vector<std::int32_t> window_idxs(kR * kW, 999);
        std::vector<std::int32_t> k_len1(kR, 999);
        std::vector<std::int32_t> k_len2(kR, 999);
        std::vector<std::int32_t> k_start1(kR, 999);
        std::vector<std::int32_t> k_start2(kR, 999);
        std::vector<float> identity_pre_mix(kR * kHc, 999.0f);

        const StepMetadataStagingView view{
            .active_tokens = active_tokens,
            .positions = positions,
            .group_pos2 = group_pos2,
            .swa_write_rows = swa_write_rows,
            .comp_write_rows1 = comp_write_rows1,
            .comp_write_rows2 = comp_write_rows2,
            .partner_batch_row = partner_batch_row,
            .partner_state_slot = partner_state_slot,
            .write_state_slot = write_state_slot,
            .window_idxs = window_idxs,
            .k_len1 = k_len1,
            .k_len2 = k_len2,
            .k_start1 = k_start1,
            .k_start2 = k_start2,
            .identity_pre_mix = identity_pre_mix,
        };

        const HostStepMetadata meta = pack_step_metadata_into(table, inputs, 8, kHc, 4, true, view);
        CHECK(meta.active_rows == 3);
        CHECK(meta.bucket_rows == 8);
        CHECK(active_tokens[0] == 3);

        // Live rows [0, 3)
        for (std::size_t i = 0u; i < 3u; ++i) {
            const std::int64_t p = pos[i];
            CHECK(positions[i] == static_cast<std::int32_t>(p));
            CHECK(swa_write_rows[i] == static_cast<std::int32_t>(p % table.session_ring_slots()));
            CHECK(k_len1[i] == static_cast<std::int32_t>(p + 1));
            CHECK(k_len2[i] == static_cast<std::int32_t>((p + 1) / 2));
            CHECK(identity_pre_mix[i * kHc + 0u] == 1.0f);
            for (std::size_t s = 1u; s < kHc; ++s) {
                CHECK(identity_pre_mix[i * kHc + s] == 0.0f);
            }

            // Window indices for pos p: [0..p] valid, [p+1..128) = -1
            for (std::size_t k = 0u; k < kW; ++k) {
                const std::int32_t got = window_idxs[i * kW + k];
                if (static_cast<std::int64_t>(k) <= p) {
                    CHECK(got == static_cast<std::int32_t>(k));
                } else {
                    CHECK(got == kSkipRowSentinel);
                }
            }
        }

        // Padded rows [3, 8) carry strict -1 / 0 sentinels across all metadata arrays and poisoned pre-mix
        for (std::size_t i = 3u; i < kR; ++i) {
            CHECK(positions[i] == kSkipRowSentinel);
            CHECK(group_pos2[i] == kSkipRowSentinel);
            CHECK(swa_write_rows[i] == kSkipRowSentinel);
            CHECK(k_len1[i] == 0);
            CHECK(k_len2[i] == 0);
            CHECK(comp_write_rows1[i] == kSkipRowSentinel);
            CHECK(comp_write_rows2[i] == kSkipRowSentinel);
            CHECK(partner_batch_row[i] == kSkipRowSentinel);
            CHECK(partner_state_slot[i] == kSkipRowSentinel);
            CHECK(write_state_slot[i] == kSkipRowSentinel);
            for (std::size_t k = 0u; k < kW; ++k) {
                CHECK(window_idxs[i * kW + k] == kSkipRowSentinel);
            }
            for (std::size_t s = 0u; s < kHc; ++s) {
                CHECK(std::bit_cast<std::uint32_t>(identity_pre_mix[i * kHc + s]) == kPoisonF32Bits);
            }
        }

        // Production local_hot_ids packing via remap_local_hot_into puts -1 on every padded row and cold pick.
        amiom::model::ExpertSlotTable slots;
        slots.num_layers = 1;
        slots.num_experts = 4;
        slots.world_size = 4;
        slots.map = {
            amiom::model::ExpertSlot{.rank = 0, .slot = 0},    // expert 0 -> rank 0 slot 0
            amiom::model::ExpertSlot{.rank = 2, .slot = 3},    // expert 1 -> rank 2 slot 3
            amiom::model::ExpertSlot{.rank = -1, .slot = -1},  // expert 2 -> cold
            amiom::model::ExpertSlot{.rank = 3, .slot = 1},    // expert 3 -> rank 3 slot 1
        };
        constexpr int kTopK = 2;
        std::vector<std::int32_t> picks(kR * kTopK, 0);
        // Live rows: (0, 1), (3, 2 [cold]), (1, 0); padded rows carry poison picks that must become -1.
        picks[0] = 0;
        picks[1] = 1;
        picks[2] = 3;
        picks[3] = 2;
        picks[4] = 1;
        picks[5] = 0;
        for (std::size_t i = 3u * kTopK; i < kR * kTopK; ++i) {
            picks[i] = 0;  // valid hot ID on padded row — must still be masked to -1
        }
        std::array<std::vector<std::int32_t>, 4> hot_vecs;
        std::array<std::span<std::int32_t>, 4> hot_spans{};
        for (std::size_t r = 0u; r < 4u; ++r) {
            hot_vecs[r].assign(kR * kTopK, 77);
            hot_spans[r] = hot_vecs[r];
        }
        std::vector<std::int32_t> unique_cold;
        remap_local_hot_into(slots, 0, 3, static_cast<int>(kR), kTopK, picks, hot_spans, unique_cold);
        CHECK(unique_cold == std::vector<std::int32_t>{2});
        CHECK(hot_vecs[0][0] == 0);
        CHECK(hot_vecs[2][1] == 3);
        CHECK(hot_vecs[3][2] == 1);
        CHECK(hot_vecs[0][3] == kSkipRowSentinel);
        CHECK(hot_vecs[1][3] == kSkipRowSentinel);
        CHECK(hot_vecs[2][3] == kSkipRowSentinel);
        CHECK(hot_vecs[3][3] == kSkipRowSentinel);
        for (std::size_t r = 0u; r < 4u; ++r) {
            for (std::size_t i = 3u * kTopK; i < kR * kTopK; ++i) {
                CHECK(hot_vecs[r][i] == kSkipRowSentinel);
            }
        }

        // SWA ring wrap-around through production pack_step_metadata_into (sessions=2 -> session_ring_slots=160,
        // session 1 base = 160; pos 162 wraps q in [35..159, 0..2] onto slots [195..319, 160..162]).
        const LayerTable multi_sess = LayerTable::build(args, 4096, 256, 2);
        const std::array<std::int32_t, 2> wrap_toks{11, 22};
        const std::array<std::int32_t, 2> wrap_sids{1, 1};
        const std::array<std::int64_t, 2> wrap_pos{1, 162};
        const StepInputs wrap_in{
            .step_id = 8,
            .bucket_rows = 4,
            .token_ids = wrap_toks,
            .session_ids = wrap_sids,
            .positions = wrap_pos,
        };
        const HostStepMetadata wrap_meta = pack_step_metadata_into(multi_sess, wrap_in, 4, kHc, 4, false, view);
        CHECK(wrap_meta.active_rows == 2);
        CHECK(active_tokens[0] == 2);
        const std::int32_t base1 = static_cast<std::int32_t>(multi_sess.session_ring_offset(1));
        const std::int32_t ring_slots = multi_sess.session_ring_slots();
        CHECK(base1 == 160);
        CHECK(ring_slots == 160);
        // Row 0 (pos=1): q in {0, 1} -> slots {160, 161, -1, ...}
        CHECK(window_idxs[0] == 160);
        CHECK(window_idxs[1] == 161);
        CHECK(window_idxs[2] == kSkipRowSentinel);
        // Row 1 (pos=162): q in [35..162] -> last 4 entries are q=159,160,161,162 -> slots 319,160,161,162
        CHECK(window_idxs[kW + 0u] == base1 + 35);
        CHECK(window_idxs[kW + 124u] == base1 + 159);
        CHECK(window_idxs[kW + 125u] == base1 + 0);
        CHECK(window_idxs[kW + 126u] == base1 + 1);
        CHECK(window_idxs[kW + 127u] == base1 + 2);
        // Rows 2..3 padded -> all -1, and non-poisoned identity_pre_mix = [1, 0, 0, 0]
        for (std::size_t row = 2u; row < 4u; ++row) {
            for (std::size_t k = 0u; k < kW; ++k) {
                CHECK(window_idxs[row * kW + k] == kSkipRowSentinel);
            }
            CHECK(identity_pre_mix[row * kHc + 0u] == 1.0f);
            CHECK(identity_pre_mix[row * kHc + 1u] == 0.0f);
        }
    }

    TEST_CASE("comp_cols_bucketing, cold_present detection, poison plan, and capture keys") {
        // Power-of-2 comp_cols bucketing
        CHECK(bucket_comp_cols(0, 4096) == 0u);
        CHECK(bucket_comp_cols(1, 4096) == 256u);
        CHECK(bucket_comp_cols(255, 4096) == 256u);
        CHECK(bucket_comp_cols(256, 4096) == 256u);
        CHECK(bucket_comp_cols(257, 4096) == 512u);
        CHECK(bucket_comp_cols(1024, 4096) == 1024u);
        CHECK(bucket_comp_cols(3000, 4096) == 4096u);
        CHECK(bucket_comp_cols(100, 128) == 128u);  // capped by max_cap
        CHECK_THROWS_AS((void)bucket_comp_cols(10, 0), std::invalid_argument);

        // Cold expert presence detection ignores padded rows
        const std::array<std::int32_t, 8> picks{0, 1, 2, 3, 99, 99, 99, 99};  // R_b=4, top_k=2, live=2
        const std::array<std::int32_t, 8> r0_all_hot{0, -1, 1, -1, -1, -1, -1, -1};
        const std::array<std::int32_t, 8> r1_all_hot{-1, 0, -1, 1, -1, -1, -1, -1};
        const std::array<std::span<const std::int32_t>, 2> spans_hot{r0_all_hot, r1_all_hot};
        CHECK(!detect_cold_present(2, 2, picks, spans_hot));

        std::array<std::int32_t, 8> r1_with_cold = r1_all_hot;
        r1_with_cold[3] = -1;  // pick 3 on live row 1 is not on any rank -> cold!
        const std::array<std::span<const std::int32_t>, 2> spans_cold{r0_all_hot, r1_with_cold};
        CHECK(detect_cold_present(2, 2, picks, spans_cold));

        // Pad-row poison plan & constants
        CHECK(kPoisonBf16Bits == 0x7FC1u);
        CHECK(kPoisonF32Bits == 0x7FA00001u);
        CHECK(kPoisonIdSentinel == std::numeric_limits<std::int32_t>::min());

        const PadRowPoisonPlan p_active = plan_pad_row_poison(3, 8, true);
        CHECK(p_active.active);
        CHECK(p_active.pad_start_row == 3);
        CHECK(p_active.pad_row_count == 5);
        CHECK(!plan_pad_row_poison(4, 4, true).active);
        CHECK(!plan_pad_row_poison(3, 8, false).active);

        // Capture key equality & hashing discriminate every axis
        const SegmentABodyKey k1{
            .layer = 14,
            .bucket_rows = 4,
            .kv_mode = KvMode::CompactFp4Fp8,
            .comp_cols_bucket = 256,
        };
        SegmentABodyKey k2 = k1;
        CHECK(k1 == k2);
        CHECK(SegmentABodyKeyHash{}(k1) == SegmentABodyKeyHash{}(k2));
        k2.kv_mode = KvMode::Bf16Debug;
        CHECK_FALSE(k1 == k2);

        const SegmentBKey sb1{.layer = 5, .bucket_rows = 8, .cold_present = false};
        const SegmentBKey sb2{.layer = 5, .bucket_rows = 8, .cold_present = true};
        CHECK_FALSE(sb1 == sb2);
        CHECK(SegmentBKeyHash{}(sb1) != SegmentBKeyHash{}(sb2));

        const SegmentHKey sh1{.bucket_rows = 8, .logit_start_row = 0, .logit_row_count = 3, .compute_argmax = true};
        const SegmentHKey sh2{.bucket_rows = 8, .logit_start_row = 2, .logit_row_count = 1, .compute_argmax = true};
        CHECK_FALSE(sh1 == sh2);
        CHECK(SegmentHKeyHash{}(sh1) != SegmentHKeyHash{}(sh2));

        CHECK(
            EmbedExpandKeyHash{}(EmbedExpandKey{.bucket_rows = 4}) !=
            EmbedExpandKeyHash{}(EmbedExpandKey{.bucket_rows = 8}));
        CHECK(
            SegmentAPreEngramKeyHash{}(SegmentAPreEngramKey{.layer = 1, .bucket_rows = 4}) !=
            SegmentAPreEngramKeyHash{}(SegmentAPreEngramKey{.layer = 14, .bucket_rows = 4}));

        const std::array<SwaRingCopySpan, 1> sp1{SwaRingCopySpan{.src_row = 0, .dst_row = 128, .row_count = 64}};
        const std::array<SwaRingCopySpan, 1> sp2{SwaRingCopySpan{.src_row = 1, .dst_row = 128, .row_count = 64}};
        CHECK(hash_swa_copy_spans(sp1, {}) != hash_swa_copy_spans(sp2, {}));

        const std::array<IndexerTile, 1> t1{IndexerTile{.row_start = 0, .row_count = 4, .session_id = 0}};
        const std::array<IndexerTile, 1> t2{IndexerTile{.row_start = 0, .row_count = 4, .session_id = 1}};
        CHECK(hash_indexer_tiles(t1) != hash_indexer_tiles(t2));
    }

    TEST_CASE("prefill_scratch_lease state transitions, decode availability, and buffer budget accounting") {
        int release_calls = 0;
        int reacquire_calls = 0;
        const std::vector<PrefillTailSpan> spans{
            PrefillTailSpan{.rank = 0, .device = nullptr, .size_bytes = 512ULL << 20},
            PrefillTailSpan{.rank = 1, .device = nullptr, .size_bytes = 512ULL << 20},
            PrefillTailSpan{.rank = 2, .device = nullptr, .size_bytes = 512ULL << 20},
            PrefillTailSpan{.rank = 3, .device = nullptr, .size_bytes = 512ULL << 20},
        };
        const std::vector<std::size_t> decode_bytes{
            64ULL << 20,
            64ULL << 20,
            64ULL << 20,
            64ULL << 20,
        };

        PrefillScratchLease lease(spans, decode_bytes, [&]() { ++release_calls; }, [&]() { ++reacquire_calls; });

        CHECK(lease.world_size() == 4);
        CHECK(lease.state() == PrefillScratchState::Owned);
        CHECK(lease.is_owned());
        CHECK(!lease.is_released());
        CHECK(lease.tail_bytes(0) == (512ULL << 20));
        CHECK(lease.total_tail_bytes() == (2048ULL << 20));
        CHECK(lease.decode_bytes(0) == (64ULL << 20));
        CHECK(lease.total_decode_bytes() == (256ULL << 20));
        CHECK_THROWS_AS((void)lease.tail_span(-1), std::out_of_range);
        CHECK_THROWS_AS((void)lease.tail_span(4), std::out_of_range);
        // allocate_loan_buffer rejected while Owned
        CHECK_THROWS_AS((void)lease.allocate_loan_buffer(0), std::logic_error);

        // Budget accounting on PrefillScratchLease while Owned separates decode from prefill tail
        CHECK(lease.allocated_tail_bytes(0) == (512ULL << 20));
        CHECK(lease.total_allocated_tail_bytes() == (2048ULL << 20));
        CHECK(lease.total_allocated_bytes() == ((256ULL + 2048ULL) << 20));

        // Owned -> Released (idempotent on second call)
        lease.release_prefill_scratch();
        CHECK(release_calls == 1);
        CHECK(lease.state() == PrefillScratchState::Released);
        CHECK(lease.is_released());
        CHECK(!lease.is_owned());
        // Decode budget preserved while prefill tail is released
        CHECK(lease.total_decode_bytes() == (256ULL << 20));
        CHECK(lease.total_tail_bytes() == (2048ULL << 20));
        CHECK(lease.allocated_tail_bytes(0) == 0u);
        CHECK(lease.total_allocated_tail_bytes() == 0u);
        CHECK(lease.total_allocated_bytes() == (256ULL << 20));

        lease.release_prefill_scratch();
        CHECK(release_calls == 1);  // idempotent

        // allocate_loan_buffer on null-device host-only lease throws invalid_argument
        CHECK_THROWS_AS((void)lease.allocate_loan_buffer(0), std::invalid_argument);

        // Released -> Owned (idempotent on second call)
        lease.reacquire_prefill_scratch();
        CHECK(reacquire_calls == 1);
        CHECK(lease.state() == PrefillScratchState::Owned);
        CHECK(lease.is_owned());
        CHECK(lease.allocated_tail_bytes(0) == (512ULL << 20));
        CHECK(lease.total_allocated_tail_bytes() == (2048ULL << 20));
        CHECK(lease.total_allocated_bytes() == ((256ULL + 2048ULL) << 20));
        lease.reacquire_prefill_scratch();
        CHECK(reacquire_calls == 1);  // idempotent
    }
}

TEST_SUITE("device") {
    TEST_CASE("eager_step_and_prefill matches Backbone directly with pinned staging and pad-row poisoning") {
        amiom::Device dev(0);
        const amiom::model::BackboneWeights bw = make_synthetic_40l_weights(dev);
        const auto D = static_cast<std::size_t>(bw.args.dim);
        const auto V = static_cast<std::size_t>(bw.args.vocab_size);

        amiom::model::KvCache kv_ref(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 256,
                .chunk_tokens = 32,
                .mode = KvMode::CompactFp4Fp8,
            });
        amiom::model::KvCache kv_run(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 256,
                .chunk_tokens = 32,
                .mode = KvMode::CompactFp4Fp8,
            });

        amiom::model::Backbone backbone(bw, 256);
        amiom::model::BaselineColdExpertHook cold_hook(
            nullptr,
            bw.expert_slots,
            bw.args,
            &dev,
            amiom::model::BaselineColdExpertConfig{.staging_slots = 2, .max_rows = 32});

        // Reference Backbone execution (10-token prefill + 3-token decode step)
        amiom::model::BackboneStepBuffers ref_bufs = amiom::model::BackboneStepBuffers::allocate(
            bw, kv_ref, amiom::model::BackboneStepConfig{.max_rows = 32, .max_logit_rows = 8, .indexer_tile_rows = 4});
        const std::array<std::int32_t, 10> prefill_toks{3, 7, 11, 19, 23, 29, 31, 37, 41, 43};
        amiom::Tensor ref_prefill_logits = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
        amiom::Tensor ref_prefill_taps = amiom::zeros(amiom::Shape{10u, 3u * D}, amiom::DataType::BF16, dev);
        std::vector<std::int32_t> ref_prefill_argmax;
        amiom::model::run_ced_prefill(
            backbone,
            ref_bufs,
            kv_ref,
            nullptr,
            cold_hook,
            nullptr,
            0,
            amiom::model::PrefillInputs{
                .step_id_base = 1,
                .token_ids = prefill_toks,
                .start_pos = 0,
                .chunk_tokens = 16,
            },
            amiom::model::HeadOutputs{
                .logit_start_row = amiom::model::kLogitStartFromTail,
                .logit_row_count = 1u,
                .argmax_ids_host = &ref_prefill_argmax,
                .logits_rank0 = &ref_prefill_logits,
                .compute_argmax = true,
            },
            amiom::model::CedConfig{.enable_ced = false, .dspark_tap_rows = 128},
            &ref_prefill_taps);

        const std::array<std::int32_t, 3> dec_toks{53, 59, 61};
        amiom::Tensor ref_dec_logits = amiom::zeros(amiom::Shape{3u, V}, amiom::DataType::BF16, dev);
        std::vector<std::int32_t> ref_dec_argmax;
        backbone.forward_step(
            ref_bufs,
            kv_ref,
            nullptr,
            cold_hook,
            StepInputs{
                .step_id = 20,
                .bucket_rows = 3,
                .token_ids = dec_toks,
                .start_pos = 10,
                .update_kv_reach = true,
            },
            amiom::model::HeadOutputs{
                .logit_start_row = 0u,
                .logit_row_count = 3u,
                .argmax_ids_host = &ref_dec_argmax,
                .logits_rank0 = &ref_dec_logits,
                .compute_argmax = true,
            });
        dev.compute_stream().synchronize();

        // GraphRunner in eager mode (enable_graphs = false, poison_pad_rows = true)
        const GraphBucketConfig cfg{
            .decode_buckets = {1, 4, 8},
            .prefill_buckets = {16, 32},
            .enable_graphs = false,
            .poison_pad_rows = true,
            .indexer_tile_rows = 4,
        };
        amiom::model::GraphRunner runner(backbone, kv_run, cfg);
        CHECK(runner.decode_vram_bytes(0) > 0u);
        CHECK(runner.prefill_vram_bytes(0) > 0u);
        CHECK(runner.prefill_scratch_lease().is_owned());
        CHECK(runner.decode_graph_count() == 0u);
        CHECK(runner.prefill_graph_count() == 0u);

        amiom::Tensor run_prefill_logits = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
        amiom::Tensor run_prefill_taps = amiom::zeros(amiom::Shape{10u, 3u * D}, amiom::DataType::BF16, dev);
        std::vector<std::int32_t> run_prefill_argmax;
        runner.run_prefill(
            kv_run,
            nullptr,
            cold_hook,
            nullptr,
            0,
            amiom::model::PrefillInputs{
                .step_id_base = 1,
                .token_ids = prefill_toks,
                .start_pos = 0,
                .chunk_tokens = 16,
            },
            amiom::model::HeadOutputs{
                .logit_start_row = amiom::model::kLogitStartFromTail,
                .logit_row_count = 1u,
                .argmax_ids_host = &run_prefill_argmax,
                .logits_rank0 = &run_prefill_logits,
                .compute_argmax = true,
            },
            amiom::model::CedConfig{.enable_ced = false, .dspark_tap_rows = 128},
            &run_prefill_taps);

        amiom::Tensor run_dec_logits = amiom::zeros(amiom::Shape{3u, V}, amiom::DataType::BF16, dev);
        std::vector<std::int32_t> run_dec_argmax;
        runner.run_step(
            kv_run,
            nullptr,
            cold_hook,
            StepInputs{
                .step_id = 20,
                .bucket_rows = 0,  // auto-select bucket 4 for 3 live rows
                .token_ids = dec_toks,
                .start_pos = 10,
                .update_kv_reach = true,
            },
            amiom::model::HeadOutputs{
                .logit_start_row = 0u,
                .logit_row_count = 3u,
                .argmax_ids_host = &run_dec_argmax,
                .logits_rank0 = &run_dec_logits,
                .compute_argmax = true,
            });
        dev.compute_stream().synchronize();

        CHECK(runner.decode_graph_count() == 0u);
        CHECK(runner.prefill_graph_count() == 0u);
        CHECK(runner.stats().prefill_chunks == 1u);
        CHECK(runner.stats().decode_steps == 1u);
        CHECK(run_prefill_argmax == ref_prefill_argmax);
        CHECK(run_dec_argmax == ref_dec_argmax);
        CHECK(
            max_bf16_abs_diff(
                run_prefill_logits.to_vector<std::uint16_t>(), ref_prefill_logits.to_vector<std::uint16_t>()) <= 1e-3f);
        CHECK(
            max_bf16_abs_diff(
                run_prefill_taps.to_vector<std::uint16_t>(), ref_prefill_taps.to_vector<std::uint16_t>()) <= 1e-3f);
        CHECK(
            max_bf16_abs_diff(run_dec_logits.to_vector<std::uint16_t>(), ref_dec_logits.to_vector<std::uint16_t>()) <=
            1e-3f);

        // DebugTapHook eager pass-through works cleanly
        int tap_hits = 0;
        amiom::model::DebugTapHook dbg{
            .on_point = [&](int, std::string_view, const amiom::Tensor&) { ++tap_hits; },
        };
        const std::array<std::int32_t, 1> tok_dbg{71};
        runner.run_step(
            kv_run,
            nullptr,
            cold_hook,
            StepInputs{.step_id = 21, .bucket_rows = 0, .token_ids = tok_dbg, .start_pos = 13},
            amiom::model::HeadOutputs{.logit_row_count = 0u, .compute_argmax = false},
            {},
            &dbg);
        dev.compute_stream().synchronize();
        CHECK(tap_hits > 0);
    }

    TEST_CASE("zero_alloc_capture_and_replay across decode and prefill buckets with 0 B allocation growth") {
        amiom::Device dev(0);
        const amiom::model::BackboneWeights bw = make_synthetic_40l_weights(dev);
        const auto V = static_cast<std::size_t>(bw.args.vocab_size);

        amiom::model::KvCache kv(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 256,
                .chunk_tokens = 32,
                .mode = KvMode::CompactFp4Fp8,
            });
        amiom::model::Backbone backbone(bw, 256);
        amiom::model::BaselineColdExpertHook cold_hook(
            nullptr,
            bw.expert_slots,
            bw.args,
            &dev,
            amiom::model::BaselineColdExpertConfig{.staging_slots = 2, .max_rows = 32});

        const GraphBucketConfig cfg{
            .decode_buckets = {1, 4, 8},
            .prefill_buckets = {16, 32},
            .enable_graphs = true,
            .poison_pad_rows = false,
            .indexer_tile_rows = 4,
        };
        amiom::model::GraphRunner runner(backbone, kv, cfg);

        amiom::Tensor prefill_logits = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
        amiom::Tensor decode_logits = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
        std::vector<std::int32_t> argmax_ids;
        argmax_ids.reserve(8);

        const std::size_t alloc_before = dev.allocated_bytes();

        // 1. Prefill bucket capture + 10 repeated replays (zero allocation growth, zero recapture after first capture)
        const std::array<std::int32_t, 12> prefill_toks{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        std::uint64_t prefill_caps_after_warmup = 0u;
        for (int rep = 0; rep < 11; ++rep) {
            kv.reset_session(0);
            runner.run_prefill(
                kv,
                nullptr,
                cold_hook,
                nullptr,
                0,
                amiom::model::PrefillInputs{
                    .step_id_base = static_cast<std::uint64_t>(100 + rep * 10),
                    .token_ids = prefill_toks,
                    .start_pos = 0,
                    .chunk_tokens = 16,
                },
                amiom::model::HeadOutputs{
                    .logit_start_row = amiom::model::kLogitStartFromTail,
                    .logit_row_count = 1u,
                    .argmax_ids_host = &argmax_ids,
                    .logits_rank0 = &prefill_logits,
                    .compute_argmax = true,
                },
                amiom::model::CedConfig{.enable_ced = false, .dspark_tap_rows = 128});
            dev.compute_stream().synchronize();
            CHECK(dev.allocated_bytes() == alloc_before);
            REQUIRE(argmax_ids.size() == 1u);
            if (rep == 0) {
                CHECK(runner.prefill_graph_count() > 0u);
                prefill_caps_after_warmup = runner.stats().prefill_graph_captures;
                CHECK(prefill_caps_after_warmup > 0u);
            } else {
                CHECK(runner.stats().prefill_graph_captures == prefill_caps_after_warmup);
            }
        }
        CHECK(runner.stats().prefill_graph_replays >= 11u * prefill_caps_after_warmup);

        // 2. Decode bucket capture + 12 repeated replays advancing pos 12..23 (all share comp_cols=256)
        std::uint64_t decode_caps_after_warmup = 0u;
        for (int step = 0; step < 12; ++step) {
            const std::array<std::int32_t, 1> tok{static_cast<std::int32_t>((step * 13 + 5) % bw.args.vocab_size)};
            runner.run_step(
                kv,
                nullptr,
                cold_hook,
                StepInputs{
                    .step_id = static_cast<std::uint64_t>(500 + step),
                    .bucket_rows = 0,
                    .token_ids = tok,
                    .start_pos = 12 + step,
                    .update_kv_reach = true,
                },
                amiom::model::HeadOutputs{
                    .logit_start_row = 0u,
                    .logit_row_count = 1u,
                    .argmax_ids_host = &argmax_ids,
                    .logits_rank0 = &decode_logits,
                    .compute_argmax = true,
                });
            dev.compute_stream().synchronize();
            CHECK(dev.allocated_bytes() == alloc_before);
            REQUIRE(argmax_ids.size() == 1u);
            if (step == 0) {
                CHECK(runner.decode_graph_count() > 0u);
                decode_caps_after_warmup = runner.stats().decode_graph_captures;
                CHECK(decode_caps_after_warmup > 0u);
            } else {
                CHECK(runner.stats().decode_graph_captures == decode_caps_after_warmup);
            }
        }
        CHECK(runner.stats().decode_graph_replays >= 12u * decode_caps_after_warmup);
        CHECK(dev.allocated_bytes() == alloc_before);
    }

    TEST_CASE(
        "pad_row_poisoning_parity Graph-on vs Graph-off across partial buckets, KV pools, compressor carry, and L37-39 "
        "taps") {
        amiom::Device dev(0);
        const amiom::model::BackboneWeights bw = make_synthetic_40l_weights(dev);
        const auto D = static_cast<std::size_t>(bw.args.dim);
        const auto V = static_cast<std::size_t>(bw.args.vocab_size);
        amiom::model::Backbone backbone(bw, 256);
        amiom::model::BaselineColdExpertHook cold_hook(
            nullptr,
            bw.expert_slots,
            bw.args,
            &dev,
            amiom::model::BaselineColdExpertConfig{.staging_slots = 2, .max_rows = 32});

        for (const KvMode kv_mode : {KvMode::CompactFp4Fp8, KvMode::Bf16Debug}) {
            const amiom::model::KvCacheConfig kv_cfg{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 256,
                .chunk_tokens = 32,
                .mode = kv_mode,
            };
            amiom::model::KvCache kv_graph(bw.args, {&dev}, kv_cfg);
            amiom::model::KvCache kv_eager(bw.args, {&dev}, kv_cfg);
            amiom::model::KvCache kv_clean(bw.args, {&dev}, kv_cfg);

            const GraphBucketConfig cfg_graph{
                .decode_buckets = {1, 4, 8},
                .prefill_buckets = {16, 32},
                .enable_graphs = true,
                .poison_pad_rows = true,
                .indexer_tile_rows = 4,
            };
            const GraphBucketConfig cfg_eager{
                .decode_buckets = {1, 4, 8},
                .prefill_buckets = {16, 32},
                .enable_graphs = false,
                .poison_pad_rows = true,
                .indexer_tile_rows = 4,
            };
            const GraphBucketConfig cfg_clean{
                .decode_buckets = {1, 4, 8},
                .prefill_buckets = {16, 32},
                .enable_graphs = false,
                .poison_pad_rows = false,
                .indexer_tile_rows = 4,
            };

            amiom::model::GraphRunner runner_graph(backbone, kv_graph, cfg_graph);
            amiom::model::GraphRunner runner_eager(backbone, kv_eager, cfg_eager);
            amiom::model::GraphRunner runner_clean(backbone, kv_clean, cfg_clean);

            // 1. Partial prefill bucket (10 live rows in bucket 16, with L37-39 taps).
            const std::array<std::int32_t, 10> pf_toks{2, 5, 9, 14, 18, 22, 27, 33, 39, 44};
            auto run_pf = [&](amiom::model::GraphRunner& r, amiom::model::KvCache& kv) {
                amiom::Tensor logits = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
                amiom::Tensor taps = amiom::zeros(amiom::Shape{10u, 3u * D}, amiom::DataType::BF16, dev);
                std::vector<std::int32_t> argmax;
                r.run_prefill(
                    kv,
                    nullptr,
                    cold_hook,
                    nullptr,
                    0,
                    amiom::model::PrefillInputs{
                        .step_id_base = 1,
                        .token_ids = pf_toks,
                        .start_pos = 0,
                        .chunk_tokens = 16,
                    },
                    amiom::model::HeadOutputs{
                        .logit_start_row = amiom::model::kLogitStartFromTail,
                        .logit_row_count = 1u,
                        .argmax_ids_host = &argmax,
                        .logits_rank0 = &logits,
                        .compute_argmax = true,
                    },
                    amiom::model::CedConfig{.enable_ced = false, .dspark_tap_rows = 128},
                    &taps);
                dev.compute_stream().synchronize();
                return std::tuple{logits.to_vector<std::uint16_t>(), taps.to_vector<std::uint16_t>(), argmax};
            };

            const auto [pf_g_log, pf_g_tap, pf_g_arg] = run_pf(runner_graph, kv_graph);
            const auto [pf_e_log, pf_e_tap, pf_e_arg] = run_pf(runner_eager, kv_eager);
            const auto [pf_c_log, pf_c_tap, pf_c_arg] = run_pf(runner_clean, kv_clean);

            CHECK(pf_g_arg == pf_e_arg);
            CHECK(pf_g_arg == pf_c_arg);
            CHECK(max_bf16_abs_diff(pf_g_log, pf_e_log) <= 1e-4f);
            CHECK(max_bf16_abs_diff(pf_g_log, pf_c_log) <= 1e-4f);
            CHECK(max_bf16_abs_diff(pf_g_tap, pf_e_tap) <= 1e-4f);
            CHECK(max_bf16_abs_diff(pf_g_tap, pf_c_tap) <= 1e-4f);

            // 2. Partial decode buckets: live_rows in {1, 3, 5} inside buckets {1, 4, 8} (plus explicit
            //    live_rows = 1 inside bucket 4!), straddling even/odd positions so ratio-2 carry is exercised!
            struct DecodeStepSpec {
                int live_rows;
                int forced_bucket;
                std::vector<std::int32_t> toks;
            };
            const std::vector<DecodeStepSpec> steps{
                {.live_rows = 1, .forced_bucket = 4, .toks = {51}},
                {.live_rows = 3, .forced_bucket = 0, .toks = {52, 53, 54}},
                {.live_rows = 5, .forced_bucket = 0, .toks = {55, 56, 57, 58, 59}},
                {.live_rows = 1, .forced_bucket = 0, .toks = {60}},
                {.live_rows = 3, .forced_bucket = 0, .toks = {61, 62, 63}},
            };

            std::int64_t pos = 10;
            std::uint64_t sid = 100u;
            for (const auto& s : steps) {
                auto run_dec = [&](amiom::model::GraphRunner& r, amiom::model::KvCache& kv) {
                    const auto lr = static_cast<std::size_t>(s.live_rows);
                    amiom::Tensor logits = amiom::zeros(amiom::Shape{lr, V}, amiom::DataType::BF16, dev);
                    amiom::Tensor taps = amiom::zeros(amiom::Shape{lr, 3u * D}, amiom::DataType::BF16, dev);
                    std::vector<std::int32_t> argmax;
                    r.run_step(
                        kv,
                        nullptr,
                        cold_hook,
                        StepInputs{
                            .step_id = sid,
                            .bucket_rows = s.forced_bucket,
                            .token_ids = s.toks,
                            .start_pos = pos,
                            .update_kv_reach = true,
                        },
                        amiom::model::HeadOutputs{
                            .logit_start_row = 0u,
                            .logit_row_count = static_cast<std::uint32_t>(lr),
                            .argmax_ids_host = &argmax,
                            .logits_rank0 = &logits,
                            .compute_argmax = true,
                        },
                        amiom::model::TapCaptureConfig{
                            .l37_39_taps = &taps,
                            .tap_start_row = 0u,
                            .tap_row_count = static_cast<std::uint32_t>(lr),
                            .tap_dst_row = 0u,
                        });
                    dev.compute_stream().synchronize();
                    return std::tuple{logits.to_vector<std::uint16_t>(), taps.to_vector<std::uint16_t>(), argmax};
                };

                const auto [g_log, g_tap, g_arg] = run_dec(runner_graph, kv_graph);
                const auto [e_log, e_tap, e_arg] = run_dec(runner_eager, kv_eager);
                const auto [c_log, c_tap, c_arg] = run_dec(runner_clean, kv_clean);

                CHECK(g_arg == e_arg);
                CHECK(g_arg == c_arg);
                CHECK(max_bf16_abs_diff(g_log, e_log) <= 1e-4f);
                CHECK(max_bf16_abs_diff(g_log, c_log) <= 1e-4f);
                CHECK(max_bf16_abs_diff(g_tap, e_tap) <= 1e-4f);
                CHECK(max_bf16_abs_diff(g_tap, c_tap) <= 1e-4f);

                pos += s.live_rows;
                ++sid;
            }

            // 3. Verify zero pad-row leakage in SWA ring, Global compressed KV, Indexer-K, and ratio-2 carry state.
            for (const int swa_l : {0, 1, 2, 20, 39}) {
                if (kv_mode == KvMode::CompactFp4Fp8) {
                    CHECK(
                        kv_graph.swa_ring(0, swa_l).to_vector<std::uint8_t>() ==
                        kv_eager.swa_ring(0, swa_l).to_vector<std::uint8_t>());
                    CHECK(
                        kv_graph.swa_ring(0, swa_l).to_vector<std::uint8_t>() ==
                        kv_clean.swa_ring(0, swa_l).to_vector<std::uint8_t>());
                } else {
                    CHECK(
                        max_bf16_abs_diff(
                            kv_graph.swa_ring(0, swa_l).to_vector<std::uint16_t>(),
                            kv_eager.swa_ring(0, swa_l).to_vector<std::uint16_t>()) <= 1e-4f);
                }
            }
            for (int g = 0; g < static_cast<int>(kv_graph.layer_table().groups().size()); ++g) {
                if (kv_graph.layer_table().groups()[static_cast<std::size_t>(g)].ratio == 0) {
                    continue;
                }
                if (kv_mode == KvMode::CompactFp4Fp8) {
                    CHECK(
                        kv_graph.compressed_kv(0, g).to_vector<std::uint8_t>() ==
                        kv_eager.compressed_kv(0, g).to_vector<std::uint8_t>());
                    CHECK(
                        kv_graph.compressed_kv(0, g).to_vector<std::uint8_t>() ==
                        kv_clean.compressed_kv(0, g).to_vector<std::uint8_t>());
                } else {
                    CHECK(
                        max_bf16_abs_diff(
                            kv_graph.compressed_kv(0, g).to_vector<std::uint16_t>(),
                            kv_eager.compressed_kv(0, g).to_vector<std::uint16_t>()) <= 1e-4f);
                }
            }
            for (const int kv_src : {2, 8, 14, 20}) {
                if (kv_mode == KvMode::CompactFp4Fp8) {
                    CHECK(
                        kv_graph.index_k(0, kv_src).to_vector<std::uint8_t>() ==
                        kv_eager.index_k(0, kv_src).to_vector<std::uint8_t>());
                } else {
                    CHECK(
                        max_bf16_abs_diff(
                            kv_graph.index_k(0, kv_src).to_vector<std::uint16_t>(),
                            kv_eager.index_k(0, kv_src).to_vector<std::uint16_t>()) <= 1e-4f);
                }
            }
            // Final pos = 23 (even pos 22 left trailing carry in slot 0 for ratio-2 sources {2, 8, 14}!)
            for (const int carry_src : {2, 8, 14}) {
                const auto carry_g = kv_graph.compressor_state(0, carry_src).to_vector<float>();
                const auto carry_e = kv_eager.compressor_state(0, carry_src).to_vector<float>();
                const auto carry_c = kv_clean.compressor_state(0, carry_src).to_vector<float>();
                CHECK(max_f32_abs_diff(carry_g, carry_e) <= 1e-4f);
                CHECK(max_f32_abs_diff(carry_g, carry_c) <= 1e-4f);
            }
        }
    }

    TEST_CASE("external_engram_and_cold_expert_event_fences run strictly outside capture with parity and 0 B alloc") {
        amiom::Device dev(0);
        EngramColdFixture fx = make_engram_cold_fixture(dev);
        const auto V = static_cast<std::size_t>(fx.weights.args.vocab_size);
        amiom::model::Backbone backbone(fx.weights, 128);

        const amiom::model::KvCacheConfig kv_cfg{
            .world_size = 1,
            .max_sessions = 1,
            .context_length = 128,
            .chunk_tokens = 16,
            .mode = KvMode::CompactFp4Fp8,
        };
        amiom::model::KvCache kv_graph(fx.weights.args, {&dev}, kv_cfg);
        amiom::model::KvCache kv_eager(fx.weights.args, {&dev}, kv_cfg);

        amiom::engram::EngramStreamConfig eng_cfg{
            .queue_depth = 32,
            .l1_priority_credits = 24,
            .row_cache_bytes = 2ULL << 20,
            .num_staging_generations = 2,
            .use_o_direct = false,
            .max_rows = 16,
        };
        amiom::engram::EngramStreamer engram_graph(*fx.gguf, *fx.policy, {&dev}, eng_cfg);
        amiom::engram::EngramStreamer engram_eager(*fx.gguf, *fx.policy, {&dev}, eng_cfg);

        amiom::model::BaselineColdExpertHook base_cold_graph(
            fx.gguf.get(),
            fx.weights.expert_slots,
            fx.weights.args,
            &dev,
            amiom::model::BaselineColdExpertConfig{.staging_slots = 2, .max_rows = 16});
        amiom::model::BaselineColdExpertHook base_cold_eager(
            fx.gguf.get(),
            fx.weights.expert_slots,
            fx.weights.args,
            &dev,
            amiom::model::BaselineColdExpertConfig{.staging_slots = 2, .max_rows = 16});
        CaptureCheckingColdHook cold_graph(base_cold_graph, dev);
        CaptureCheckingColdHook cold_eager(base_cold_eager, dev);

        amiom::model::GraphRunner runner_graph(
            backbone,
            kv_graph,
            GraphBucketConfig{
                .decode_buckets = {1, 4, 8},
                .prefill_buckets = {8, 16},
                .enable_graphs = true,
                .poison_pad_rows = true,
                .indexer_tile_rows = 4,
            });
        amiom::model::GraphRunner runner_eager(
            backbone,
            kv_eager,
            GraphBucketConfig{
                .decode_buckets = {1, 4, 8},
                .prefill_buckets = {8, 16},
                .enable_graphs = false,
                .poison_pad_rows = true,
                .indexer_tile_rows = 4,
            });

        amiom::Tensor logits_g = amiom::zeros(amiom::Shape{3u, V}, amiom::DataType::BF16, dev);
        amiom::Tensor logits_e = amiom::zeros(amiom::Shape{3u, V}, amiom::DataType::BF16, dev);
        std::vector<std::int32_t> argmax_g;
        std::vector<std::int32_t> argmax_e;
        const std::size_t alloc_before = dev.allocated_bytes();

        // Run 6 multi-token partial-bucket steps (rotates EngramStreamer's 2 staging generations 3x!).
        std::int64_t pos = 0;
        for (int step = 0; step < 6; ++step) {
            const std::array<std::int32_t, 3> toks{
                static_cast<std::int32_t>((step * 5 + 1) % fx.weights.args.vocab_size),
                static_cast<std::int32_t>((step * 5 + 2) % fx.weights.args.vocab_size),
                static_cast<std::int32_t>((step * 5 + 3) % fx.weights.args.vocab_size),
            };
            const StepInputs in{
                .step_id = static_cast<std::uint64_t>(step + 1),
                .bucket_rows = 0,  // live_rows = 3 -> bucket 4 (1 poisoned pad row)
                .token_ids = toks,
                .start_pos = pos,
                .update_kv_reach = true,
            };
            runner_graph.run_step(
                kv_graph,
                engram_graph,
                cold_graph,
                in,
                amiom::model::HeadOutputs{
                    .logit_start_row = 0u,
                    .logit_row_count = 3u,
                    .argmax_ids_host = &argmax_g,
                    .logits_rank0 = &logits_g,
                    .compute_argmax = true,
                });
            runner_eager.run_step(
                kv_eager,
                engram_eager,
                cold_eager,
                in,
                amiom::model::HeadOutputs{
                    .logit_start_row = 0u,
                    .logit_row_count = 3u,
                    .argmax_ids_host = &argmax_e,
                    .logits_rank0 = &logits_e,
                    .compute_argmax = true,
                });
            dev.compute_stream().synchronize();

            CHECK(dev.allocated_bytes() == alloc_before);
            CHECK(argmax_g == argmax_e);
            CHECK(max_bf16_abs_diff(logits_g.to_vector<std::uint16_t>(), logits_e.to_vector<std::uint16_t>()) <= 1e-4f);
            pos += 3;
        }

        CHECK(cold_graph.dispatch_calls == 6 * 5);
        CHECK(cold_graph.saw_capturing_compute_stream == 0);
        CHECK(cold_graph.saw_capturing_transfer_stream == 0);
        CHECK(base_cold_graph.stats().cold_expert_loads > 0u);
        CHECK(engram_graph.stats().steps == 6u);
        CHECK(runner_graph.decode_graph_count() > 0u);
        CHECK(dev.allocated_bytes() == alloc_before);
    }

    TEST_CASE("prefill_scratch_lease_device_lifecycle release drops VRAM, keeps decode valid, and reacquires cleanly") {
        amiom::Device dev(0);
        const amiom::model::BackboneWeights bw = make_synthetic_40l_weights(dev);
        const auto V = static_cast<std::size_t>(bw.args.vocab_size);
        amiom::model::Backbone backbone(bw, 256);
        amiom::model::BaselineColdExpertHook cold_hook(
            nullptr,
            bw.expert_slots,
            bw.args,
            &dev,
            amiom::model::BaselineColdExpertConfig{.staging_slots = 2, .max_rows = 32});

        const amiom::model::KvCacheConfig kv_cfg{
            .world_size = 1,
            .max_sessions = 1,
            .context_length = 256,
            .chunk_tokens = 32,
            .mode = KvMode::CompactFp4Fp8,
        };
        amiom::model::KvCache kv_run(bw.args, {&dev}, kv_cfg);
        amiom::model::KvCache kv_ref(bw.args, {&dev}, kv_cfg);

        amiom::model::GraphRunner runner(
            backbone,
            kv_run,
            GraphBucketConfig{
                .decode_buckets = {1, 4},
                .prefill_buckets = {16, 32},
                .enable_graphs = true,
                .poison_pad_rows = true,
                .indexer_tile_rows = 4,
            });
        amiom::model::GraphRunner ref_eager(
            backbone,
            kv_ref,
            GraphBucketConfig{
                .decode_buckets = {1, 4},
                .prefill_buckets = {16, 32},
                .enable_graphs = false,
                .poison_pad_rows = false,
                .indexer_tile_rows = 4,
            });

        PrefillScratchLease& lease = runner.prefill_scratch_lease();
        REQUIRE(lease.is_owned());
        const std::size_t tail_bytes = lease.tail_bytes(0);
        CHECK(tail_bytes > 0u);
        CHECK(lease.tail_span(0).device == &dev);
        CHECK(runner.prefill_vram_bytes(0) == tail_bytes);
        CHECK(runner.decode_vram_bytes(0) > 0u);

        amiom::Tensor prefill_logits = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
        amiom::Tensor dec_logits = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
        amiom::Tensor ref_logits = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
        std::vector<std::int32_t> argmax_run;
        std::vector<std::int32_t> argmax_ref;

        // 1. Warm up prefill + decode graphs while Owned.
        const std::array<std::int32_t, 12> pf_toks{4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48};
        runner.run_prefill(
            kv_run,
            nullptr,
            cold_hook,
            nullptr,
            0,
            amiom::model::PrefillInputs{
                .step_id_base = 1,
                .token_ids = pf_toks,
                .start_pos = 0,
                .chunk_tokens = 16,
            },
            amiom::model::HeadOutputs{
                .logit_start_row = amiom::model::kLogitStartFromTail,
                .logit_row_count = 1u,
                .argmax_ids_host = &argmax_run,
                .logits_rank0 = &prefill_logits,
                .compute_argmax = true,
            },
            amiom::model::CedConfig{.enable_ced = false, .dspark_tap_rows = 128});
        ref_eager.run_prefill(
            kv_ref,
            nullptr,
            cold_hook,
            nullptr,
            0,
            amiom::model::PrefillInputs{
                .step_id_base = 1,
                .token_ids = pf_toks,
                .start_pos = 0,
                .chunk_tokens = 16,
            },
            amiom::model::HeadOutputs{
                .logit_start_row = amiom::model::kLogitStartFromTail,
                .logit_row_count = 1u,
                .argmax_ids_host = &argmax_ref,
                .logits_rank0 = &ref_logits,
                .compute_argmax = true,
            },
            amiom::model::CedConfig{.enable_ced = false, .dspark_tap_rows = 128});
        dev.compute_stream().synchronize();
        const auto prefill_baseline_logits = prefill_logits.to_vector<std::uint16_t>();
        const auto prefill_baseline_argmax = argmax_run;

        const std::array<std::int32_t, 1> d0{50};
        runner.run_step(
            kv_run,
            nullptr,
            cold_hook,
            StepInputs{.step_id = 10, .bucket_rows = 0, .token_ids = d0, .start_pos = 12, .update_kv_reach = true},
            amiom::model::HeadOutputs{
                .logit_start_row = 0u,
                .logit_row_count = 1u,
                .argmax_ids_host = &argmax_run,
                .logits_rank0 = &dec_logits,
                .compute_argmax = true,
            });
        ref_eager.run_step(
            kv_ref,
            nullptr,
            cold_hook,
            StepInputs{.step_id = 10, .bucket_rows = 0, .token_ids = d0, .start_pos = 12, .update_kv_reach = true},
            amiom::model::HeadOutputs{
                .logit_start_row = 0u,
                .logit_row_count = 1u,
                .argmax_ids_host = &argmax_ref,
                .logits_rank0 = &ref_logits,
                .compute_argmax = true,
            });
        dev.compute_stream().synchronize();

        const std::size_t alloc_owned = dev.allocated_bytes();
        const std::size_t decode_graphs_before = runner.decode_graph_count();
        const std::uint64_t decode_caps_before = runner.stats().decode_graph_captures;
        CHECK(decode_graphs_before > 0u);
        CHECK(runner.prefill_graph_count() > 0u);

        // 2. Release prefill scratch: VRAM drops by exact tail_bytes, prefill graphs cleared, decode graphs intact.
        lease.release_prefill_scratch();
        CHECK(lease.is_released());
        CHECK(runner.prefill_buffers() == nullptr);
        CHECK(runner.prefill_vram_bytes(0) == 0u);
        CHECK(runner.prefill_graph_count() == 0u);
        CHECK(runner.decode_graph_count() == decode_graphs_before);
        const std::size_t alloc_released = dev.allocated_bytes();
        CHECK(alloc_owned - alloc_released == tail_bytes);

        // run_prefill rejected while Released.
        CHECK_THROWS_AS(
            runner.run_prefill(
                kv_run,
                nullptr,
                cold_hook,
                nullptr,
                0,
                amiom::model::PrefillInputs{
                    .step_id_base = 20, .token_ids = pf_toks, .start_pos = 0, .chunk_tokens = 16},
                amiom::model::HeadOutputs{.logit_row_count = 0u, .compute_argmax = false}),
            std::logic_error);

        // VRAM-LOAN buffer carving contract: allocate_loan_buffer(0) works while Released.
        {
            auto loan_buf = lease.allocate_loan_buffer(0);
            REQUIRE(loan_buf != nullptr);
            CHECK(loan_buf->size_bytes() == tail_bytes);
            CHECK(&loan_buf->device() == &dev);
            CHECK(dev.allocated_bytes() == alloc_owned);
        }
        CHECK(dev.allocated_bytes() == alloc_released);

        // 3. Continue decode Graph replays while Released: 0 B alloc growth, 0 recaptures, exact parity.
        const std::uint64_t replays_before_rel = runner.stats().decode_graph_replays;
        for (int s = 0; s < 5; ++s) {
            const std::array<std::int32_t, 1> dt{static_cast<std::int32_t>(55 + s)};
            const StepInputs in{
                .step_id = static_cast<std::uint64_t>(30 + s),
                .bucket_rows = 0,
                .token_ids = dt,
                .start_pos = 13 + s,
                .update_kv_reach = true,
            };
            runner.run_step(
                kv_run,
                nullptr,
                cold_hook,
                in,
                amiom::model::HeadOutputs{
                    .logit_start_row = 0u,
                    .logit_row_count = 1u,
                    .argmax_ids_host = &argmax_run,
                    .logits_rank0 = &dec_logits,
                    .compute_argmax = true,
                });
            ref_eager.run_step(
                kv_ref,
                nullptr,
                cold_hook,
                in,
                amiom::model::HeadOutputs{
                    .logit_start_row = 0u,
                    .logit_row_count = 1u,
                    .argmax_ids_host = &argmax_ref,
                    .logits_rank0 = &ref_logits,
                    .compute_argmax = true,
                });
            dev.compute_stream().synchronize();
            CHECK(dev.allocated_bytes() == alloc_released);
            CHECK(runner.stats().decode_graph_captures == decode_caps_before);
            CHECK(argmax_run == argmax_ref);
            CHECK(
                max_bf16_abs_diff(dec_logits.to_vector<std::uint16_t>(), ref_logits.to_vector<std::uint16_t>()) <=
                1e-4f);
        }
        CHECK(runner.stats().decode_graph_replays > replays_before_rel);

        // 4. Reacquire prefill scratch: restores VRAM, cleanly recaptures prefill graphs with matching outputs.
        lease.reacquire_prefill_scratch();
        CHECK(lease.is_owned());
        CHECK(runner.prefill_buffers() != nullptr);
        CHECK(dev.allocated_bytes() == alloc_owned);
        CHECK(runner.prefill_graph_count() == 0u);  // marked for clean recapture on next prefill

        kv_run.reset_session(0);
        runner.run_prefill(
            kv_run,
            nullptr,
            cold_hook,
            nullptr,
            0,
            amiom::model::PrefillInputs{
                .step_id_base = 100,
                .token_ids = pf_toks,
                .start_pos = 0,
                .chunk_tokens = 16,
            },
            amiom::model::HeadOutputs{
                .logit_start_row = amiom::model::kLogitStartFromTail,
                .logit_row_count = 1u,
                .argmax_ids_host = &argmax_run,
                .logits_rank0 = &prefill_logits,
                .compute_argmax = true,
            },
            amiom::model::CedConfig{.enable_ced = false, .dspark_tap_rows = 128});
        dev.compute_stream().synchronize();

        CHECK(dev.allocated_bytes() == alloc_owned);
        CHECK(runner.prefill_graph_count() > 0u);
        CHECK(argmax_run == prefill_baseline_argmax);
        CHECK(max_bf16_abs_diff(prefill_logits.to_vector<std::uint16_t>(), prefill_baseline_logits) <= 1e-4f);
    }

    TEST_CASE("upfront_validation_rejects_invalid_inputs_before_kv_mutation") {
        amiom::Device dev(0);
        const amiom::model::BackboneWeights bw = make_synthetic_40l_weights(dev);
        amiom::model::Backbone backbone(bw, 128);
        amiom::model::KvCache kv(
            bw.args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 128,
                .chunk_tokens = 16,
                .mode = KvMode::CompactFp4Fp8,
            });
        amiom::model::BaselineColdExpertHook cold_hook(
            nullptr,
            bw.expert_slots,
            bw.args,
            &dev,
            amiom::model::BaselineColdExpertConfig{.staging_slots = 2, .max_rows = 16});

        amiom::model::GraphRunner runner(
            backbone,
            kv,
            GraphBucketConfig{
                .decode_buckets = {1, 4},
                .prefill_buckets = {16},
                .enable_graphs = false,
                .poison_pad_rows = true,
                .max_decode_logit_rows = 1,
                .indexer_tile_rows = 4,
            });

        const std::array<std::int32_t, 2> toks{5, 9};
        const auto pos_before = kv.session_position(0);
        CHECK(pos_before == 0);

        // 1. Negative bucket_rows must throw invalid_argument (not silently auto-select) without mutating KV.
        CHECK_THROWS_AS(
            runner.run_step(
                kv,
                nullptr,
                cold_hook,
                StepInputs{.step_id = 1, .bucket_rows = -4, .token_ids = toks, .start_pos = 0, .update_kv_reach = true},
                amiom::model::HeadOutputs{.logit_row_count = 0u, .compute_argmax = false}),
            std::invalid_argument);
        CHECK(kv.session_position(0) == pos_before);

        // 2. Null l37_39_taps with tap_row_count > 0 must throw invalid_argument without mutating KV.
        CHECK_THROWS_AS(
            runner.run_step(
                kv,
                nullptr,
                cold_hook,
                StepInputs{.step_id = 2, .bucket_rows = 0, .token_ids = toks, .start_pos = 0, .update_kv_reach = true},
                amiom::model::HeadOutputs{.logit_row_count = 0u, .compute_argmax = false},
                amiom::model::TapCaptureConfig{.l37_39_taps = nullptr, .tap_start_row = 0u, .tap_row_count = 1u}),
            std::invalid_argument);
        CHECK(kv.session_position(0) == pos_before);

        // 3. HeadOutputs::logit_row_count > max_logit_rows must throw upfront before layers run or KV mutates.
        const std::vector<std::uint8_t> swa_l0_before = kv.swa_ring(0, 0).to_vector<std::uint8_t>();
        CHECK_THROWS_AS(
            runner.run_step(
                kv,
                nullptr,
                cold_hook,
                StepInputs{.step_id = 3, .bucket_rows = 0, .token_ids = toks, .start_pos = 0, .update_kv_reach = true},
                amiom::model::HeadOutputs{.logit_start_row = 0u, .logit_row_count = 2u, .compute_argmax = false}),
            std::invalid_argument);
        dev.compute_stream().synchronize();
        CHECK(kv.session_position(0) == pos_before);
        CHECK(kv.swa_ring(0, 0).to_vector<std::uint8_t>() == swa_l0_before);
    }

    TEST_CASE("multi_chunk_ced_prefill_capture_and_replay exercises skip chunks, transitions, taps, and 0 B alloc") {
        amiom::Device dev(0);
        const amiom::model::BackboneWeights bw = make_synthetic_40l_weights(dev);
        const auto D = static_cast<std::size_t>(bw.args.dim);
        const auto V = static_cast<std::size_t>(bw.args.vocab_size);
        amiom::model::Backbone backbone(bw, 256);
        amiom::model::BaselineColdExpertHook cold_hook(
            nullptr,
            bw.expert_slots,
            bw.args,
            &dev,
            amiom::model::BaselineColdExpertConfig{.staging_slots = 2, .max_rows = 32});

        const amiom::model::KvCacheConfig kv_cfg{
            .world_size = 1,
            .max_sessions = 1,
            .context_length = 256,
            .chunk_tokens = 16,
            .mode = KvMode::CompactFp4Fp8,
        };
        amiom::model::KvCache kv_graph(bw.args, {&dev}, kv_cfg);
        amiom::model::KvCache kv_eager(bw.args, {&dev}, kv_cfg);

        const amiom::model::CedConfig ced_cfg{
            .prefill_keep_tokens = 128,
            .enable_ced = true,
            .dspark_tap_rows = 16,
        };
        const std::int64_t lag = amiom::model::ced_kv_reach_lag(bw.args, amiom::model::skip_layout(bw.args), ced_cfg);
        amiom::model::KvReach reach_graph(1, kv_graph.layer_table().ring_slots(), lag);
        amiom::model::KvReach reach_eager(1, kv_eager.layer_table().ring_slots(), lag);

        amiom::model::GraphRunner runner_graph(
            backbone,
            kv_graph,
            GraphBucketConfig{
                .decode_buckets = {1, 4},
                .prefill_buckets = {8, 16},
                .enable_graphs = true,
                .poison_pad_rows = true,
                .indexer_tile_rows = 4,
            });
        amiom::model::GraphRunner runner_eager(
            backbone,
            kv_eager,
            GraphBucketConfig{
                .decode_buckets = {1, 4},
                .prefill_buckets = {8, 16},
                .enable_graphs = false,
                .poison_pad_rows = true,
                .indexer_tile_rows = 4,
            });

        // 150 tokens with prefill_keep_tokens = 128 and chunk_tokens = 16:
        //   - skipped chunks: [0, 16) (bucket 16) + [16, 22) (partial bucket 8, 2 poisoned pad rows)
        //   - full chunks:    [22, 38)..[134, 150) (8 chunks of bucket 16; final chunk captures 16 taps + head)
        std::vector<std::int32_t> prompt_toks(150u);
        for (std::size_t i = 0u; i < prompt_toks.size(); ++i) {
            prompt_toks[i] = static_cast<std::int32_t>((i * 17u + 3u) % static_cast<std::size_t>(bw.args.vocab_size));
        }

        amiom::Tensor logits_g = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
        amiom::Tensor logits_e = amiom::zeros(amiom::Shape{1u, V}, amiom::DataType::BF16, dev);
        amiom::Tensor taps_g = amiom::zeros(amiom::Shape{16u, 3u * D}, amiom::DataType::BF16, dev);
        amiom::Tensor taps_e = amiom::zeros(amiom::Shape{16u, 3u * D}, amiom::DataType::BF16, dev);
        std::vector<std::int32_t> argmax_g;
        std::vector<std::int32_t> argmax_e;
        amiom::model::CedStats stats_g{};
        amiom::model::CedStats stats_e{};

        const std::size_t alloc_before = dev.allocated_bytes();

        runner_graph.run_prefill(
            kv_graph,
            nullptr,
            cold_hook,
            &reach_graph,
            0,
            amiom::model::PrefillInputs{
                .step_id_base = 1,
                .token_ids = prompt_toks,
                .start_pos = 0,
                .chunk_tokens = 16,
            },
            amiom::model::HeadOutputs{
                .logit_start_row = amiom::model::kLogitStartFromTail,
                .logit_row_count = 1u,
                .argmax_ids_host = &argmax_g,
                .logits_rank0 = &logits_g,
                .compute_argmax = true,
            },
            ced_cfg,
            &taps_g,
            &stats_g);
        runner_eager.run_prefill(
            kv_eager,
            nullptr,
            cold_hook,
            &reach_eager,
            0,
            amiom::model::PrefillInputs{
                .step_id_base = 1,
                .token_ids = prompt_toks,
                .start_pos = 0,
                .chunk_tokens = 16,
            },
            amiom::model::HeadOutputs{
                .logit_start_row = amiom::model::kLogitStartFromTail,
                .logit_row_count = 1u,
                .argmax_ids_host = &argmax_e,
                .logits_rank0 = &logits_e,
                .compute_argmax = true,
            },
            ced_cfg,
            &taps_e,
            &stats_e);
        dev.compute_stream().synchronize();

        CHECK(dev.allocated_bytes() == alloc_before);
        CHECK(stats_g.chunks_skipped == 2u);
        CHECK(stats_g.chunks_full == 8u);
        CHECK(stats_g.skipped_rows == 22);
        CHECK(stats_g.full_rows == 128);
        CHECK(stats_g.tap_rows_captured == 16u);
        CHECK(stats_g.chunks_skipped == stats_e.chunks_skipped);
        CHECK(stats_g.chunks_full == stats_e.chunks_full);
        CHECK(reach_graph.position(0) == 150);
        CHECK(reach_graph.point_reach(0) == reach_eager.point_reach(0));
        CHECK(argmax_g == argmax_e);
        const auto first_logits_g = logits_g.to_vector<std::uint16_t>();
        const auto first_taps_g = taps_g.to_vector<std::uint16_t>();
        CHECK(max_bf16_abs_diff(first_logits_g, logits_e.to_vector<std::uint16_t>()) <= 1e-4f);
        CHECK(max_bf16_abs_diff(first_taps_g, taps_e.to_vector<std::uint16_t>()) <= 1e-4f);

        // Second multi-chunk CED prefill must replay all captured skip + full graphs with 0 B alloc and 0 recaptures.
        const std::uint64_t caps_after_first = runner_graph.stats().prefill_graph_captures;
        const std::uint64_t replays_after_first = runner_graph.stats().prefill_graph_replays;
        CHECK(caps_after_first > 0u);

        kv_graph.reset_session(0);
        reach_graph.reset(0);
        kv_eager.reset_session(0);
        reach_eager.reset(0);
        runner_graph.run_prefill(
            kv_graph,
            nullptr,
            cold_hook,
            &reach_graph,
            0,
            amiom::model::PrefillInputs{
                .step_id_base = 100,
                .token_ids = prompt_toks,
                .start_pos = 0,
                .chunk_tokens = 16,
            },
            amiom::model::HeadOutputs{
                .logit_start_row = amiom::model::kLogitStartFromTail,
                .logit_row_count = 1u,
                .argmax_ids_host = &argmax_g,
                .logits_rank0 = &logits_g,
                .compute_argmax = true,
            },
            ced_cfg,
            &taps_g,
            &stats_g);
        runner_eager.run_prefill(
            kv_eager,
            nullptr,
            cold_hook,
            &reach_eager,
            0,
            amiom::model::PrefillInputs{
                .step_id_base = 100,
                .token_ids = prompt_toks,
                .start_pos = 0,
                .chunk_tokens = 16,
            },
            amiom::model::HeadOutputs{
                .logit_start_row = amiom::model::kLogitStartFromTail,
                .logit_row_count = 1u,
                .argmax_ids_host = &argmax_e,
                .logits_rank0 = &logits_e,
                .compute_argmax = true,
            },
            ced_cfg,
            &taps_e,
            &stats_e);
        dev.compute_stream().synchronize();

        CHECK(dev.allocated_bytes() == alloc_before);
        CHECK(runner_graph.stats().prefill_graph_captures == caps_after_first);
        CHECK(runner_graph.stats().prefill_graph_replays > replays_after_first);
        CHECK(argmax_g == argmax_e);
        CHECK(max_bf16_abs_diff(logits_g.to_vector<std::uint16_t>(), logits_e.to_vector<std::uint16_t>()) <= 1e-4f);
        CHECK(max_bf16_abs_diff(taps_g.to_vector<std::uint16_t>(), taps_e.to_vector<std::uint16_t>()) <= 1e-4f);
    }
}
