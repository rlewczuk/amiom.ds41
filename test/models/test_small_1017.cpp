// SPDX-License-Identifier: Apache-2.0

// Single-GPU 1017 small synthetic regression test (device_model_small_1017).
// Adapts the 5-layer small checkpoint (head_dim=128, H_idx=16, D_idx=64) in memory via a
// test-only prefix-zero-pad weight adapter into DS4.1 geometry (head_dim=512, H_idx=32, D_idx=128)
// and verifies Chain, PerLayer, and GraphRunner parity on noengram (and engram) {r0, r1}.

#include <doctest/doctest.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/graph_runner.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/model/layer_table.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/model/step_state.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"
#include "ref_dump.hpp"
#include "shim/scoped_device.hpp"

namespace {

namespace fs = std::filesystem;
using amiom::copy_to_device;
using amiom::create_device_tensor;
using amiom::DataType;
using amiom::Device;
using amiom::Shape;
using amiom::Stream;
using amiom::Tensor;
using amiom::model::Backbone;
using amiom::model::BackboneStepBuffers;
using amiom::model::BackboneStepConfig;
using amiom::model::BackboneWeights;
using amiom::model::ColdExpertDispatchArgs;
using amiom::model::ColdExpertHook;
using amiom::model::DebugTapHook;
using amiom::model::DenseMatrixWeight;
using amiom::model::ExpertSlot;
using amiom::model::GraphBucketConfig;
using amiom::model::GraphRunner;
using amiom::model::HeadOutputs;
using amiom::model::KvCache;
using amiom::model::KvCacheConfig;
using amiom::model::KvCacheScratch;
using amiom::model::KvMode;
using amiom::model::LayerExpertFormat;
using amiom::model::LayerWeights;
using amiom::model::ModelArgs;
using amiom::model::RankWeights;
using amiom::model::StepInputs;
using amiom::model::TokenEmbedding;
using amiom::test::bf16_to_float;
using amiom::test::bf16_to_float_vec;
using amiom::test::CompareMode;
using amiom::test::float_to_bf16_rne;
using amiom::test::load_ids_json;
using amiom::test::max_abs;
using amiom::test::PointComparison;
using amiom::test::PromptIds;
using amiom::test::RefCompareDriver;
using amiom::test::RefDump;

constexpr std::size_t kSmallOrigHeadDim = 128;
constexpr std::size_t kPaddedHeadDim = 512;
constexpr std::size_t kHeadDimPadPrefix = kPaddedHeadDim - kSmallOrigHeadDim;  // 384

constexpr std::size_t kSmallOrigIdxHeads = 16;
constexpr std::size_t kPaddedIdxHeads = 32;
constexpr std::size_t kSmallOrigIdxDim = 64;
constexpr std::size_t kPaddedIdxDim = 128;
constexpr std::size_t kIdxDimPadPrefix = kPaddedIdxDim - kSmallOrigIdxDim;  // 64

[[nodiscard]] fs::path require_data_dir() {
    const char* env = std::getenv("AMIOM_DATA_DIR");
    if (env == nullptr || env[0] == '\0') {
        throw std::runtime_error("AMIOM_DATA_DIR must be set to run device_model_small_1017");
    }
    return fs::path(env);
}

[[nodiscard]] float fp8_e4m3_to_float(std::uint8_t b) noexcept {
    const bool neg = (b & 0x80u) != 0u;
    const unsigned exp = (b >> 3u) & 0x0Fu;
    const unsigned mant = b & 0x07u;
    float val = 0.0f;
    if (exp == 0u) {
        val = std::ldexp(static_cast<float>(mant), -9);
    } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    }
    return neg ? -val : val;
}

[[nodiscard]] float ue8m0_to_float(std::uint8_t s) noexcept { return std::ldexp(1.0f, static_cast<int>(s) - 127); }

[[nodiscard]] std::uint16_t canonical_bf16(float v) noexcept {
    std::uint16_t bits = float_to_bf16_rne(v);
    if (bits == 0x8000u) {
        bits = 0u;
    }
    return bits;
}

[[nodiscard]] std::vector<std::uint16_t> fold_fp8_to_bf16(
    std::span<const std::uint8_t> w, std::span<const std::uint8_t> s, std::size_t rows, std::size_t cols) {
    const std::size_t s_cols = (cols + 31u) / 32u;
    std::vector<std::uint16_t> out(rows * cols);
    for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t sr = r / 32u;
        for (std::size_t c = 0; c < cols; ++c) {
            const float v = fp8_e4m3_to_float(w[r * cols + c]) * ue8m0_to_float(s[sr * s_cols + (c / 32u)]);
            out[r * cols + c] = canonical_bf16(v);
        }
    }
    return out;
}

// Pack one expert matrix [N, K/2] E2M1 + [N, K/32] UE8M0 into GGML block_mxfp4 (17 B/32).
// Matches python/convert/src/amiom_convert/pack.py::pack_mxfp4_slice bit-for-bit.
[[nodiscard]] std::vector<std::byte> pack_mxfp4_slice(
    std::span<const std::int8_t> w_i8, std::span<const std::uint8_t> s_u8, std::size_t n_rows, std::size_t half_k) {
    const std::size_t nb = half_k / 16u;
    std::vector<std::byte> out(n_rows * nb * 17u);
    for (std::size_t r = 0; r < n_rows; ++r) {
        for (std::size_t b = 0; b < nb; ++b) {
            std::array<std::uint8_t, 32> elems{};
            for (std::size_t j = 0; j < 16u; ++j) {
                const auto byte = static_cast<std::uint8_t>(w_i8[r * half_k + b * 16u + j]);
                std::uint8_t lo = byte & 0x0Fu;
                std::uint8_t hi = (byte >> 4u) & 0x0Fu;
                if (lo == 0x8u) {
                    lo = 0u;
                }
                if (hi == 0x8u) {
                    hi = 0u;
                }
                elems[2u * j] = lo;
                elems[2u * j + 1u] = hi;
            }
            const std::size_t dst_off = (r * nb + b) * 17u;
            out[dst_off] = static_cast<std::byte>(s_u8[r * nb + b]);
            for (std::size_t i = 0; i < 16u; ++i) {
                const auto packed = static_cast<std::uint8_t>(elems[i] | (elems[i + 16u] << 4u));
                out[dst_off + 1u + i] = static_cast<std::byte>(packed);
            }
        }
    }
    return out;
}

class ShardedCheckpoint {
public:
    explicit ShardedCheckpoint(const fs::path& dir) : dir_(dir) {
        std::ifstream f(dir / "model.safetensors.index.json");
        if (!f.good()) {
            throw std::runtime_error((dir / "model.safetensors.index.json").string() + ": cannot open");
        }
        nlohmann::json idx;
        f >> idx;
        std::vector<fs::path> shard_paths;
        std::map<std::string, std::size_t> file_to_idx;
        for (const auto& [tname, fname_json] : idx.at("weight_map").items()) {
            const std::string fname = fname_json.get<std::string>();
            auto [it, inserted] = file_to_idx.emplace(fname, shard_paths.size());
            if (inserted) {
                shard_paths.push_back(dir / fname);
            }
            tensor_to_shard_.emplace(tname, it->second);
        }
        shards_ = RefDump::open_all(shard_paths, 4u);
    }

    [[nodiscard]] const RefDump& shard_of(const std::string& name) const {
        const auto it = tensor_to_shard_.find(name);
        if (it == tensor_to_shard_.end()) {
            throw std::out_of_range(dir_.string() + ": checkpoint missing tensor " + name);
        }
        return shards_[it->second];
    }

    [[nodiscard]] bool has(const std::string& name) const noexcept {
        return tensor_to_shard_.find(name) != tensor_to_shard_.end();
    }

    [[nodiscard]] std::vector<std::uint16_t> read_dense_bf16(const std::string& base) const {
        const std::string wname = base + ".weight";
        const RefDump& sd = shard_of(wname);
        if (sd.dtype(wname) == "BF16") {
            auto s = sd.data<std::uint16_t>(wname);
            return std::vector<std::uint16_t>(s.begin(), s.end());
        }
        const std::string sname = base + ".scale";
        const auto& sh = sd.shape(wname);
        return fold_fp8_to_bf16(
            sd.data<std::uint8_t>(wname),
            shard_of(sname).data<std::uint8_t>(sname),
            static_cast<std::size_t>(sh[0]),
            static_cast<std::size_t>(sh[1]));
    }

    [[nodiscard]] std::vector<float> read_norm_f32(const std::string& name) const {
        const RefDump& sd = shard_of(name);
        if (sd.dtype(name) == "F32") {
            auto s = sd.data<float>(name);
            return std::vector<float>(s.begin(), s.end());
        }
        return bf16_to_float_vec(sd.data<std::uint16_t>(name));
    }

private:
    fs::path dir_;
    std::vector<RefDump> shards_;
    std::map<std::string, std::size_t> tensor_to_shard_;
};

[[nodiscard]] Tensor upload_bf16(Device& dev, Shape shape, std::span<const std::uint16_t> data) {
    return Tensor::from_vector<std::uint16_t>(data, std::move(shape), DataType::BF16, dev, &dev.compute_stream());
}

[[nodiscard]] Tensor upload_f32(Device& dev, Shape shape, std::span<const float> data) {
    return Tensor::from_vector<float>(data, std::move(shape), DataType::F32, dev, &dev.compute_stream());
}

[[nodiscard]] DenseMatrixWeight make_bf16_weight(Device& dev, Shape shape, std::span<const std::uint16_t> data) {
    DenseMatrixWeight w;
    w.kind = DenseMatrixWeight::Kind::Bf16;
    w.raw = upload_bf16(dev, std::move(shape), data);
    return w;
}

struct SmallModelFixture {
    ModelArgs orig_args;
    BackboneWeights weights;
    std::unique_ptr<ShardedCheckpoint> ckpt;  // kept alive for zero-write engram embed gather
};

[[nodiscard]] SmallModelFixture load_small_1017_adapted(const fs::path& cfg_dir, Device& dev) {
    std::ifstream mf(cfg_dir / "manifest.json");
    if (!mf.good()) {
        throw std::runtime_error((cfg_dir / "manifest.json").string() + ": cannot open");
    }
    nlohmann::json manifest;
    mf >> manifest;
    const ModelArgs orig = ModelArgs::parse(manifest.at("config").dump());

    ModelArgs adapted = orig;
    adapted.head_dim = static_cast<int>(kPaddedHeadDim);
    adapted.index_head_dim = static_cast<int>(kPaddedIdxDim);

    auto ckpt = std::make_unique<ShardedCheckpoint>(cfg_dir / "checkpoint");

    BackboneWeights bw;
    bw.args = adapted;
    bw.world_size = 1;
    bw.external_engram = false;

    const auto D = static_cast<std::size_t>(orig.dim);
    const auto V = static_cast<std::size_t>(orig.vocab_size);
    const auto Q = static_cast<std::size_t>(orig.q_lora_rank);
    const auto H = static_cast<std::size_t>(orig.n_heads);
    const auto OG = static_cast<std::size_t>(orig.o_groups);
    const auto OR = static_cast<std::size_t>(orig.o_lora_rank);
    const auto E = static_cast<std::size_t>(orig.n_routed_experts);
    const auto I = static_cast<std::size_t>(orig.moe_inter_dim);
    const auto heads_per_group = H / OG;

    // Host TokenEmbedding [vocab_size, dim] BF16.
    {
        const RefDump& sd = ckpt->shard_of("embed.weight");
        auto raw_b = sd.raw_bytes("embed.weight");
        std::vector<std::byte> embed_copy(raw_b.begin(), raw_b.end());
        bw.embed = TokenEmbedding::from_raw(amiom::gguf::Type::BF16, orig.vocab_size, D, std::move(embed_copy));
    }

    RankWeights rw;
    rw.rank = 0;
    rw.device = &dev;
    rw.vocab_offset = 0;
    rw.vocab_local = orig.vocab_size;
    rw.index_n_heads = static_cast<int>(kPaddedIdxHeads);
    rw.output_norm = upload_f32(dev, Shape{D}, ckpt->read_norm_f32("norm.weight"));
    {
        auto head_bf16 = ckpt->read_dense_bf16("head");
        rw.output_weight = make_bf16_weight(dev, Shape{V, D}, head_bf16);
    }
    rw.layers.resize(static_cast<std::size_t>(orig.n_layers));

    bw.expert_slots.num_layers = orig.n_layers;
    bw.expert_slots.num_experts = orig.n_routed_experts;
    bw.expert_slots.world_size = 1;
    bw.expert_slots.layer_formats.resize(static_cast<std::size_t>(orig.n_layers));
    bw.expert_slots.map.resize(
        static_cast<std::size_t>(orig.n_layers) * static_cast<std::size_t>(orig.n_routed_experts));
    bw.expert_slots.pools.resize(1u);
    bw.expert_slots.pools[0].resize(static_cast<std::size_t>(orig.n_layers));

    for (int l = 0; l < orig.n_layers; ++l) {
        const std::string lp = "layers." + std::to_string(l) + ".";
        LayerWeights& lw = rw.layers[static_cast<std::size_t>(l)];

        // Norms
        lw.attn_norm = upload_f32(dev, Shape{D}, ckpt->read_norm_f32(lp + "attn_norm.weight"));
        lw.attn_q_a_norm = upload_f32(dev, Shape{Q}, ckpt->read_norm_f32(lp + "attn.q_norm.weight"));
        lw.ffn_norm = upload_f32(dev, Shape{D}, ckpt->read_norm_f32(lp + "ffn_norm.weight"));

        // kv_norm: prefix-zero-pad [0..383] = 0, [384..511] = orig * 0.5f so rmsnorm matches D=128.
        {
            const std::vector<float> orig_kvn = ckpt->read_norm_f32(lp + "attn.kv_norm.weight");
            std::vector<float> pad_kvn(kPaddedHeadDim, 0.0f);
            for (std::size_t i = 0; i < kSmallOrigHeadDim; ++i) {
                pad_kvn[kHeadDimPadPrefix + i] = orig_kvn[i] * 0.5f;
            }
            lw.attn_kv_a_norm = upload_f32(dev, Shape{kPaddedHeadDim}, pad_kvn);
        }

        // attn_sink [H] F32
        {
            const std::string k = lp + "attn.attn_sink";
            lw.attn_sink = upload_f32(dev, Shape{H}, ckpt->shard_of(k).data<float>(k));
        }

        // attn_wq_a [Q, D] BF16
        lw.attn_wq_a = upload_bf16(dev, Shape{Q, D}, ckpt->read_dense_bf16(lp + "attn.wq_a"));

        // attn_wq_b [H * 512, Q] BF16: prefix-zero-pad per head and scale real tail by 2.0f
        // (absorbs softmax_scale ratio sqrt(512 / 128) = 2.0 exact in BF16).
        {
            const std::vector<std::uint16_t> orig_wqb = ckpt->read_dense_bf16(lp + "attn.wq_b");
            std::vector<std::uint16_t> pad_wqb(H * kPaddedHeadDim * Q, 0u);
            for (std::size_t h = 0; h < H; ++h) {
                for (std::size_t d = 0; d < kSmallOrigHeadDim; ++d) {
                    const std::size_t src_row = h * kSmallOrigHeadDim + d;
                    const std::size_t dst_row = h * kPaddedHeadDim + kHeadDimPadPrefix + d;
                    for (std::size_t c = 0; c < Q; ++c) {
                        pad_wqb[dst_row * Q + c] = canonical_bf16(bf16_to_float(orig_wqb[src_row * Q + c]) * 2.0f);
                    }
                }
            }
            lw.attn_wq_b = make_bf16_weight(dev, Shape{H * kPaddedHeadDim, Q}, pad_wqb);
        }

        // attn_wkv [512, D] BF16: prefix-zero-pad rows [0..383] = 0, [384..511] = orig.
        {
            const std::vector<std::uint16_t> orig_wkv = ckpt->read_dense_bf16(lp + "attn.wkv");
            std::vector<std::uint16_t> pad_wkv(kPaddedHeadDim * D, 0u);
            std::memcpy(
                pad_wkv.data() + kHeadDimPadPrefix * D, orig_wkv.data(), kSmallOrigHeadDim * D * sizeof(std::uint16_t));
            lw.attn_wkv = upload_bf16(dev, Shape{kPaddedHeadDim, D}, pad_wkv);
        }

        // attn_wo_a [OG, OR, heads_per_group * 512] BF16: prefix-zero-pad each sub-head inside group_in.
        {
            const std::vector<std::uint16_t> orig_woa = ckpt->read_dense_bf16(lp + "attn.wo_a");
            const std::size_t orig_in = heads_per_group * kSmallOrigHeadDim;
            const std::size_t pad_in = heads_per_group * kPaddedHeadDim;
            std::vector<std::uint16_t> pad_woa(OG * OR * pad_in, 0u);
            for (std::size_t g = 0; g < OG; ++g) {
                for (std::size_t r = 0; r < OR; ++r) {
                    const std::size_t src_row = (g * OR + r) * orig_in;
                    const std::size_t dst_row = (g * OR + r) * pad_in;
                    for (std::size_t s = 0; s < heads_per_group; ++s) {
                        std::memcpy(
                            pad_woa.data() + dst_row + s * kPaddedHeadDim + kHeadDimPadPrefix,
                            orig_woa.data() + src_row + s * kSmallOrigHeadDim,
                            kSmallOrigHeadDim * sizeof(std::uint16_t));
                    }
                }
            }
            lw.attn_wo_a = upload_bf16(dev, Shape{OG, OR, pad_in}, pad_woa);
        }

        // attn_wo_b [D, OG * OR] BF16
        lw.attn_wo_b = make_bf16_weight(dev, Shape{D, OG * OR}, ckpt->read_dense_bf16(lp + "attn.wo_b"));

        // Compressor & Indexer-K on KV source layers
        const bool is_kv_source =
            std::find(orig.kv_source_layers.begin(), orig.kv_source_layers.end(), l) != orig.kv_source_layers.end();
        if (is_kv_source) {
            const std::vector<float> orig_cn = ckpt->read_norm_f32(lp + "attn.compressor.norm.weight");
            std::vector<float> pad_cn(kPaddedHeadDim, 0.0f);
            for (std::size_t i = 0; i < kSmallOrigHeadDim; ++i) {
                pad_cn[kHeadDimPadPrefix + i] = orig_cn[i] * 0.5f;
            }
            lw.comp_norm = upload_f32(dev, Shape{kPaddedHeadDim}, pad_cn);

            auto pad_comp_mat = [&](const std::string& base) {
                const std::vector<std::uint16_t> orig_m = ckpt->read_dense_bf16(base);
                std::vector<std::uint16_t> pad_m(kPaddedHeadDim * D, 0u);
                std::memcpy(
                    pad_m.data() + kHeadDimPadPrefix * D, orig_m.data(), kSmallOrigHeadDim * D * sizeof(std::uint16_t));
                return upload_bf16(dev, Shape{kPaddedHeadDim, D}, pad_m);
            };
            lw.comp_wkv = pad_comp_mat(lp + "attn.compressor.wkv");
            if (orig.compress_ratios[static_cast<std::size_t>(l)] > 1) {
                lw.comp_wgate = pad_comp_mat(lp + "attn.compressor.wgate");
            }

            // idx_wk: [64, 128] -> [128, 512] BF16
            {
                const std::vector<std::uint16_t> orig_wk = ckpt->read_dense_bf16(lp + "attn.indexer.wk");
                std::vector<std::uint16_t> pad_wk(kPaddedIdxDim * kPaddedHeadDim, 0u);
                for (std::size_t r = 0; r < kSmallOrigIdxDim; ++r) {
                    std::memcpy(
                        pad_wk.data() + (kIdxDimPadPrefix + r) * kPaddedHeadDim + kHeadDimPadPrefix,
                        orig_wk.data() + r * kSmallOrigHeadDim,
                        kSmallOrigHeadDim * sizeof(std::uint16_t));
                }
                lw.idx_wk = upload_bf16(dev, Shape{kPaddedIdxDim, kPaddedHeadDim}, pad_wk);
            }

            // idx_k_norm: [64] -> [128] F32 scaled by sqrt(0.5) so rmsnorm matches D=64.
            {
                const std::vector<float> orig_kn = ckpt->read_norm_f32(lp + "attn.indexer.k_norm.weight");
                const float inv_sqrt2 = std::sqrt(0.5f);
                std::vector<float> pad_kn(kPaddedIdxDim, 0.0f);
                for (std::size_t i = 0; i < kSmallOrigIdxDim; ++i) {
                    pad_kn[kIdxDimPadPrefix + i] = orig_kn[i] * inv_sqrt2;
                }
                lw.idx_k_norm = upload_f32(dev, Shape{kPaddedIdxDim}, pad_kn);
            }
        }

        // Indexer-Q & weights_proj on index source layers
        const bool is_idx_source = std::find(orig.index_source_layers.begin(), orig.index_source_layers.end(), l) !=
                                   orig.index_source_layers.end();
        if (is_idx_source) {
            // idx_wq_b: [16 * 64, Q] -> [32 * 128, Q] BF16
            {
                const std::vector<std::uint16_t> orig_iqb = ckpt->read_dense_bf16(lp + "attn.indexer.wq_b");
                std::vector<std::uint16_t> pad_iqb(kPaddedIdxHeads * kPaddedIdxDim * Q, 0u);
                for (std::size_t h = 0; h < kSmallOrigIdxHeads; ++h) {
                    for (std::size_t d = 0; d < kSmallOrigIdxDim; ++d) {
                        const std::size_t src_row = h * kSmallOrigIdxDim + d;
                        const std::size_t dst_row = h * kPaddedIdxDim + kIdxDimPadPrefix + d;
                        std::memcpy(
                            pad_iqb.data() + dst_row * Q, orig_iqb.data() + src_row * Q, Q * sizeof(std::uint16_t));
                    }
                }
                lw.idx_wq_b = upload_bf16(dev, Shape{kPaddedIdxHeads * kPaddedIdxDim, Q}, pad_iqb);
            }

            // idx_weights_proj: [16, D] -> [32, D] BF16, rows 0..15 scaled by 2.0f
            // (absorbs sqrt((32*128)/(16*64)) = 2.0 exact in BF16).
            {
                const std::vector<std::uint16_t> orig_wp = ckpt->read_dense_bf16(lp + "attn.indexer.weights_proj");
                std::vector<std::uint16_t> pad_wp(kPaddedIdxHeads * D, 0u);
                for (std::size_t i = 0; i < kSmallOrigIdxHeads * D; ++i) {
                    pad_wp[i] = canonical_bf16(bf16_to_float(orig_wp[i]) * 2.0f);
                }
                lw.idx_weights_proj = upload_bf16(dev, Shape{kPaddedIdxHeads, D}, pad_wp);
            }
        }

        // mHC weights
        const auto hc_m = static_cast<std::size_t>(orig.hc_mult);
        const std::size_t hc_mix_dim = (2u + hc_m) * hc_m;
        auto load_f32_tensor = [&](const std::string& key, Shape sh) {
            return upload_f32(dev, std::move(sh), ckpt->shard_of(key).data<float>(key));
        };
        lw.hc_attn_fn = load_f32_tensor(lp + "hc_attn_fn", Shape{hc_mix_dim, hc_m * D});
        lw.hc_attn_base = load_f32_tensor(lp + "hc_attn_base", Shape{hc_mix_dim});
        lw.hc_attn_scale = load_f32_tensor(lp + "hc_attn_scale", Shape{3u});
        lw.hc_ffn_fn = load_f32_tensor(lp + "hc_ffn_fn", Shape{hc_mix_dim, hc_m * D});
        lw.hc_ffn_base = load_f32_tensor(lp + "hc_ffn_base", Shape{hc_mix_dim});
        lw.hc_ffn_scale = load_f32_tensor(lp + "hc_ffn_scale", Shape{3u});

        // Engram weights (if present on this layer)
        const bool is_engram =
            std::find(orig.engram_layer_ids.begin(), orig.engram_layer_ids.end(), l) != orig.engram_layer_ids.end();
        if (is_engram) {
            lw.has_engram = true;
            const std::string wkv_name = lp + "engram.wkv.weight";
            const auto& wkv_sh = ckpt->shard_of(wkv_name).shape(wkv_name);
            lw.engram_wkv = make_bf16_weight(
                dev,
                Shape{static_cast<std::size_t>(wkv_sh[0]), static_cast<std::size_t>(wkv_sh[1])},
                ckpt->read_dense_bf16(lp + "engram.wkv"));
            lw.engram_q_weight = upload_bf16(
                dev,
                Shape{hc_m, D},
                ckpt->shard_of(lp + "engram.q_weight").data<std::uint16_t>(lp + "engram.q_weight"));
            lw.engram_k_weight = upload_bf16(
                dev,
                Shape{hc_m, D},
                ckpt->shard_of(lp + "engram.k_weight").data<std::uint16_t>(lp + "engram.k_weight"));
        }

        // Router & Shared Expert
        lw.ffn_gate_weight = upload_bf16(dev, Shape{E, D}, ckpt->read_dense_bf16(lp + "ffn.gate"));
        lw.ffn_gate_bias = load_f32_tensor(lp + "ffn.gate.bias", Shape{E});
        lw.shared_w1 = make_bf16_weight(dev, Shape{I, D}, ckpt->read_dense_bf16(lp + "ffn.shared_experts.w1"));
        lw.shared_w3 = make_bf16_weight(dev, Shape{I, D}, ckpt->read_dense_bf16(lp + "ffn.shared_experts.w3"));
        lw.shared_w2 = make_bf16_weight(dev, Shape{D, I}, ckpt->read_dense_bf16(lp + "ffn.shared_experts.w2"));

        // Routed Experts (all 8 packed to GGML MXFP4 on rank 0)
        const std::size_t w13_slice = (D / 32u) * 17u * I;
        const std::size_t w2_slice = (I / 32u) * 17u * D;
        std::vector<std::byte> w1_all(E * w13_slice);
        std::vector<std::byte> w3_all(E * w13_slice);
        std::vector<std::byte> w2_all(E * w2_slice);
        auto& pool = bw.expert_slots.pools[0][static_cast<std::size_t>(l)];
        pool.expert_ids.reserve(E);
        for (std::size_t e = 0; e < E; ++e) {
            const std::string ep = lp + "ffn.experts." + std::to_string(e) + ".";
            auto pack_one = [&](const std::string& mat, std::size_t n_rows, std::size_t k_cols) {
                const std::string wn = ep + mat + ".weight";
                const std::string sn = ep + mat + ".scale";
                return pack_mxfp4_slice(
                    ckpt->shard_of(wn).data<std::int8_t>(wn),
                    ckpt->shard_of(sn).data<std::uint8_t>(sn),
                    n_rows,
                    k_cols / 2u);
            };
            const auto p1 = pack_one("w1", I, D);
            const auto p3 = pack_one("w3", I, D);
            const auto p2 = pack_one("w2", D, I);
            std::memcpy(w1_all.data() + e * w13_slice, p1.data(), w13_slice);
            std::memcpy(w3_all.data() + e * w13_slice, p3.data(), w13_slice);
            std::memcpy(w2_all.data() + e * w2_slice, p2.data(), w2_slice);
            pool.expert_ids.push_back(static_cast<std::int32_t>(e));
            bw.expert_slots.map[static_cast<std::size_t>(l) * E + e] =
                ExpertSlot{.rank = 0, .slot = static_cast<std::int32_t>(e)};
        }
        pool.w1 = create_device_tensor(Shape{E, I, D}, DataType::MXFP4, dev);
        pool.w3 = create_device_tensor(Shape{E, I, D}, DataType::MXFP4, dev);
        pool.w2 = create_device_tensor(Shape{E, D, I}, DataType::MXFP4, dev);
        copy_to_device(dev.compute_stream(), w1_all, pool.w1);
        copy_to_device(dev.compute_stream(), w3_all, pool.w3);
        copy_to_device(dev.compute_stream(), w2_all, pool.w2);

        bw.expert_slots.layer_formats[static_cast<std::size_t>(l)] = LayerExpertFormat{
            .matrix_dtypes = {DataType::MXFP4, DataType::MXFP4, DataType::MXFP4},
            .matrix_slice_bytes = {w13_slice, w13_slice, w2_slice},
        };
    }

    dev.compute_stream().synchronize();
    bw.ranks.push_back(std::move(rw));
    return SmallModelFixture{.orig_args = orig, .weights = std::move(bw), .ckpt = std::move(ckpt)};
}

// Zero-allocation all-hot ColdExpertHook for WS=1 small_1017 where all 8 experts are VRAM-resident.
class AllHotExpertHook final : public ColdExpertHook {
public:
    void dispatch(const ColdExpertDispatchArgs& args) override {
        const auto active = static_cast<std::size_t>(args.active_rows);
        const auto bucket = static_cast<std::size_t>(args.bucket_rows);
        const auto k = static_cast<std::size_t>(args.top_k);
        auto out0 = args.local_hot_ids_host_out[0];
        for (std::size_t r = 0; r < active; ++r) {
            for (std::size_t j = 0; j < k; ++j) {
                out0[r * k + j] = args.picks_host[r * k + j];
            }
        }
        for (std::size_t r = active; r < bucket; ++r) {
            for (std::size_t j = 0; j < k; ++j) {
                out0[r * k + j] = -1;
            }
        }
        if (args.cold_out_rank0 != nullptr) {
            Device& dev = args.cold_out_rank0->device();
            Stream& comp = (args.compute_stream_rank0 != nullptr) ? *args.compute_stream_rank0 : dev.compute_stream();
            amiom::detail::ScopedDevice guard(dev.ordinal());
            AMIOM_HIP_CHECK(
                hipMemsetAsync(args.cold_out_rank0->data(), 0, args.cold_out_rank0->byte_size(), comp.raw()));
        }
    }
};

// Unpad tail slice [prefix..prefix+orig_dim) from [N, pad_dim] and optionally multiply by scale.
[[nodiscard]] std::vector<float> unpad_last_dim(
    std::span<const float> src, std::size_t pad_dim, std::size_t orig_dim, float scale = 1.0f) {
    const std::size_t prefix = pad_dim - orig_dim;
    const std::size_t n = src.size() / pad_dim;
    std::vector<float> out(n * orig_dim);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t d = 0; d < orig_dim; ++d) {
            out[i * orig_dim + d] = src[i * pad_dim + prefix + d] * scale;
        }
    }
    return out;
}

[[nodiscard]] std::vector<float> pad_last_dim(
    std::span<const float> src, std::size_t orig_dim, std::size_t pad_dim, float scale = 1.0f) {
    const std::size_t prefix = pad_dim - orig_dim;
    const std::size_t n = src.size() / orig_dim;
    std::vector<float> out(n * pad_dim, 0.0f);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t d = 0; d < orig_dim; ++d) {
            out[i * pad_dim + prefix + d] = src[i * orig_dim + d] * scale;
        }
    }
    return out;
}

// Gather engram.rows [active_rows, 24, 64] BF16 from checkpoint using RefDump's engram.hash.
[[nodiscard]] std::vector<std::uint16_t> gather_engram_rows_from_checkpoint(
    const SmallModelFixture& fx, const RefDump& dump, int layer, std::size_t active_rows) {
    const auto hashes = dump.data<std::int64_t>("engram.hash");
    const auto& hsh = dump.shape("engram.hash");
    const auto slots = static_cast<std::size_t>(hsh[1]);  // 24
    const std::string lp = "layers." + std::to_string(layer) + ".engram.embed.";
    const auto emb_w = fx.ckpt->shard_of(lp + "weight").data<std::uint8_t>(lp + "weight");
    const auto emb_s = fx.ckpt->shard_of(lp + "scale").data<std::uint8_t>(lp + "scale");
    const auto head_dim = static_cast<std::size_t>(fx.ckpt->shard_of(lp + "weight").shape(lp + "weight")[1]);  // 64
    const std::size_t s_cols = head_dim / 32u;

    std::vector<std::uint16_t> out(active_rows * slots * head_dim);
    for (std::size_t r = 0; r < active_rows; ++r) {
        for (std::size_t h = 0; h < slots; ++h) {
            const auto idx = static_cast<std::size_t>(hashes[r * slots + h]);
            for (std::size_t d = 0; d < head_dim; ++d) {
                const float v =
                    fp8_e4m3_to_float(emb_w[idx * head_dim + d]) * ue8m0_to_float(emb_s[idx * s_cols + (d / 32u)]);
                out[(r * slots + h) * head_dim + d] = canonical_bf16(v);
            }
        }
    }
    return out;
}

struct LoadedStepDumps {
    std::vector<RefDump> layers;
    RefDump top;
};

[[nodiscard]] LoadedStepDumps open_step_dumps(const fs::path& step_dir, int n_layers) {
    std::vector<fs::path> paths;
    paths.reserve(static_cast<std::size_t>(n_layers) + 1u);
    for (int l = 0; l < n_layers; ++l) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "L%02d.safetensors", l);
        paths.push_back(step_dir / std::string(buf));
    }
    paths.push_back(step_dir / "top.safetensors");
    auto all = RefDump::open_all(paths, 4u);
    RefDump top = std::move(all.back());
    all.pop_back();
    return LoadedStepDumps{.layers = std::move(all), .top = std::move(top)};
}

void run_small_prompt_mode(
    const SmallModelFixture& fx, const Backbone& bb, Device& dev, const fs::path& prompt_dir, CompareMode mode) {
    const PromptIds ids = load_ids_json(prompt_dir / "ids.json");
    REQUIRE(ids.prompt.size() == 300u);
    REQUIRE(ids.decode.size() >= 8u);

    KvCache kv(
        fx.weights.args,
        {&dev},
        KvCacheConfig{
            .world_size = 1,
            .max_sessions = 1,
            .context_length = 512,
            .chunk_tokens = 320,
            .mode = KvMode::CompactFp4Fp8,
        });
    BackboneStepBuffers bufs = BackboneStepBuffers::allocate(
        fx.weights,
        kv,
        BackboneStepConfig{
            .max_rows = 320,
            .max_logit_rows = 300,
            .indexer_tile_rows = 16,
        });
    std::vector<KvCacheScratch> kv_scratches;
    kv_scratches.push_back(KvCacheScratch::allocate(dev, 320u, KvMode::CompactFp4Fp8));
    AllHotExpertHook hot_hook;

    Tensor logits_dev =
        create_device_tensor(Shape{300u, static_cast<std::size_t>(fx.weights.args.vocab_size)}, DataType::BF16, dev);

    auto pad_ckv = [](const std::vector<float>& v) { return pad_last_dim(v, kSmallOrigHeadDim, kPaddedHeadDim, 1.0f); };
    auto pad_ik = [](const std::vector<float>& v) { return pad_last_dim(v, kSmallOrigIdxDim, kPaddedIdxDim, 1.0f); };
    const auto W = static_cast<std::size_t>(fx.orig_args.window_size);
    const std::string mode_str = (mode == CompareMode::Chain) ? "Chain" : "PerLayer";

    auto run_one_step = [&](const fs::path& step_dir,
                            std::uint64_t step_id,
                            std::span<const std::int32_t> toks,
                            std::int64_t start_pos,
                            bool is_decode,
                            std::size_t step_idx) {
        const LoadedStepDumps dumps = open_step_dumps(step_dir, fx.orig_args.n_layers);
        std::vector<const RefDump*> layer_ptrs;
        layer_ptrs.reserve(dumps.layers.size());
        for (const auto& d : dumps.layers) {
            layer_ptrs.push_back(&d);
        }

        std::size_t float_points_checked = 0u;
        RefCompareDriver driver;
        driver.mode = mode;
        RefCompareDriver::StepContext sc{};
        sc.layer_dumps = std::move(layer_ptrs);
        sc.top_dump = &dumps.top;
        sc.active_rows = toks.size();
        sc.step_start_pos = start_pos;
        sc.golden_window_cols = W;
        sc.golden_window_offset = static_cast<std::int32_t>(is_decode ? W : ids.prompt.size());
        sc.amiom_window_cols = W;
        sc.amiom_window_ring_slots = static_cast<std::size_t>(kv.layer_table().ring_slots());
        sc.amiom_window_ring_base = kv.layer_table().chunk_ring_offset();
        sc.amiom_index_topk = static_cast<std::size_t>(fx.orig_args.index_topk);
        sc.candidate_block_size = static_cast<std::size_t>(fx.orig_args.candidate_block_size);
        sc.amiom_window_offset_for_layer = [&](int l) {
            return static_cast<std::int32_t>(kv.swa_ring(0, l).shape()[0]);
        };
        sc.index_source_for_layer = [&](int l) { return kv.layer_table()[l].index_source; };
        sc.compress_ratio_for_layer = [&](int l) { return fx.orig_args.compress_ratios[static_cast<std::size_t>(l)]; };
        sc.is_engram_layer = [&](int l) {
            const auto& eids = fx.orig_args.engram_layer_ids;
            return std::find(eids.begin(), eids.end(), l) != eids.end();
        };
        sc.skip_observe = [](int /*layer*/, std::string_view point) { return point == "engram.rows"; };
        sc.transform_actual_float = [](int /*layer*/, std::string_view point, const std::vector<float>& actual) {
            if (point == "attn.q") {
                return unpad_last_dim(actual, kPaddedHeadDim, kSmallOrigHeadDim, 0.5f);
            }
            if (point == "attn.kv" || point == "attn.latent" || point == "attn.compress_kv" || point == "attn.o") {
                return unpad_last_dim(actual, kPaddedHeadDim, kSmallOrigHeadDim, 1.0f);
            }
            if (point == "indexer.k") {
                return unpad_last_dim(actual, kPaddedIdxDim, kSmallOrigIdxDim, 1.0f);
            }
            return actual;
        };
        sc.transform_golden_inject = [](int /*layer*/, std::string_view point, const std::vector<float>& golden) {
            if (point == "attn.q") {
                return pad_last_dim(golden, kSmallOrigHeadDim, kPaddedHeadDim, 2.0f);
            }
            if (point == "attn.kv" || point == "attn.latent" || point == "attn.compress_kv" || point == "attn.o") {
                return pad_last_dim(golden, kSmallOrigHeadDim, kPaddedHeadDim, 1.0f);
            }
            if (point == "indexer.k") {
                return pad_last_dim(golden, kSmallOrigIdxDim, kPaddedIdxDim, 1.0f);
            }
            return golden;
        };
        sc.custom_inject = [&](int layer, std::string_view point, Tensor& t) {
            if (point != "engram.rows") {
                return false;
            }
            const RefDump& dump = dumps.layers[static_cast<std::size_t>(layer)];
            const std::vector<std::uint16_t> gathered =
                gather_engram_rows_from_checkpoint(fx, dump, layer, toks.size());
            if (dump.has("engram.rows")) {
                const auto g_bf16 = dump.data<std::uint16_t>("engram.rows");
                REQUIRE(gathered.size() == g_bf16.size());
                const double diff = max_abs(bf16_to_float_vec(gathered), bf16_to_float_vec(g_bf16));
                INFO("L" << layer << " engram.rows checkpoint gather vs golden max_abs=" << diff);
                CHECK(diff == 0.0);
            }
            Stream& comp = t.device().compute_stream();
            Tensor slice = t.view(0u, Shape{gathered.size()}, DataType::BF16);
            copy_to_device(comp, std::as_bytes(std::span<const std::uint16_t>{gathered}), slice);
            comp.synchronize();
            return true;
        };
        sc.on_comparison = [&](const PointComparison& pc) {
            const std::string step_label = is_decode ? ("decode " + std::to_string(step_idx)) : std::string("prefill");
            if (pc.is_set) {
                if (mode == CompareMode::Chain) {
                    INFO(
                        step_label << " mode=" << mode_str << " L" << pc.layer << "." << pc.point
                                   << " untied=" << pc.set_untied << " worst_gap=" << pc.set_max_gap);
                    CHECK(pc.set_untied == 0u);
                }
                return;
            }
            ++float_points_checked;
            // Approved bounds (checked independently per step, zero pooling):
            // - Chain: <= 5e-3 on all points except ffn.out <= 3e-2 (OP-MOE-MXFP4 F32 SwiGLU fusion)
            // - PerLayer prefill (300 rows): out <= 8.8e-2, other points <= 1e-1
            // - PerLayer decode (1-row FP4/FP8): out <= 1.2e-1, other points <= 1.5e-1
            const double limit = (mode == CompareMode::Chain) ? ((pc.point == "ffn.out") ? 3e-2 : 5e-3)
                                                              : (is_decode ? ((pc.point == "out") ? 1.2e-1 : 1.5e-1)
                                                                           : ((pc.point == "out") ? 8.8e-2 : 1e-1));
            INFO(
                step_label << " mode=" << mode_str << " L" << pc.layer << "." << pc.point << " rel_l2=" << pc.rel_l2_val
                           << " limit=" << limit);
            CHECK(std::isfinite(pc.rel_l2_val));
            CHECK(pc.rel_l2_val <= limit);
        };
        driver.begin_step(std::move(sc));
        const DebugTapHook hook = driver.make_hook();

        Tensor logits_slice = logits_dev.view(
            0u, Shape{toks.size(), static_cast<std::size_t>(fx.weights.args.vocab_size)}, DataType::BF16);
        const StepInputs step_in{
            .step_id = step_id,
            .bucket_rows = static_cast<int>(toks.size()),
            .token_ids = toks,
            .session_ids = {},
            .positions = {},
            .start_pos = start_pos,
            .update_kv_reach = true,
            .skipped_for_ced = false,
            .prompt_tokens = is_decode ? 0 : static_cast<int>(toks.size()),
        };
        const HeadOutputs head_out{
            .logit_start_row = 0u,
            .logit_row_count = static_cast<std::uint32_t>(toks.size()),
            .argmax_ids_host = nullptr,
            .logits_rank0 = &logits_slice,
            .compute_argmax = false,
        };

        bb.run_embed_and_engram_start(bufs, nullptr, step_in, &hook);
        for (int l = 0; l < fx.orig_args.n_layers; ++l) {
            bb.run_layer_segment_a(l, bufs, kv, nullptr, {}, false, &hook);
            bb.run_layer_routing_and_cold(l, bufs, hot_hook, &hook);
            bb.run_layer_segment_b(l, bufs, &hook);
            if (mode == CompareMode::PerLayer &&
                std::find(fx.orig_args.kv_source_layers.begin(), fx.orig_args.kv_source_layers.end(), l) !=
                    fx.orig_args.kv_source_layers.end()) {
                RefCompareDriver::inject_per_layer_kv_caches(
                    l,
                    dumps.layers[static_cast<std::size_t>(l)],
                    kv,
                    1,
                    kv_scratches,
                    pad_ckv,
                    pad_ik,
                    is_decode ? std::optional<std::int64_t>(start_pos) : std::nullopt);
            }
        }
        bb.run_head_segment(bufs, head_out, &hook);
        kv.on_step_fed(0, static_cast<std::int64_t>(toks.size()), false);
        dev.compute_stream().synchronize();

        CHECK(float_points_checked > 0u);
    };

    // Prefill (300 tokens)
    run_one_step(prompt_dir / "prefill", 0u, ids.prompt, 0, false, 0u);

    // 8 decode steps feeding golden ids.decode[0..7]
    for (std::size_t kk = 0; kk < 8u; ++kk) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%02zu", kk);
        const std::array<std::int32_t, 1> tok{ids.decode[kk]};
        run_one_step(
            prompt_dir / "decode" / buf, 1u + kk, tok, static_cast<std::int64_t>(ids.prompt.size() + kk), true, kk);
    }
}

void run_small_graph_parity(const SmallModelFixture& fx, Backbone& bb, Device& dev, const fs::path& prompt_dir) {
    const PromptIds ids = load_ids_json(prompt_dir / "ids.json");
    REQUIRE(ids.prompt.size() == 300u);
    REQUIRE(ids.decode.size() >= 8u);
    const auto V = static_cast<std::size_t>(fx.weights.args.vocab_size);

    auto run_graph_mode = [&](bool enable_graphs) {
        KvCache kv(
            fx.weights.args,
            {&dev},
            KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 512,
                .chunk_tokens = 320,
                .mode = KvMode::CompactFp4Fp8,
            });
        GraphRunner runner(
            bb,
            kv,
            GraphBucketConfig{
                .decode_buckets = {4},
                .prefill_buckets = {320},
                .enable_graphs = enable_graphs,
                .poison_pad_rows = enable_graphs,
                .max_decode_logit_rows = 4,
                .max_prefill_logit_rows = 1,
                .indexer_tile_rows = 16,
            });
        AllHotExpertHook hot_hook;
        Tensor last_logit = create_device_tensor(Shape{1u, V}, DataType::BF16, dev);
        std::vector<std::int32_t> argmax_out;
        argmax_out.reserve(4u);

        const std::size_t alloc_before = dev.allocated_bytes();

        // Prefill 300 in bucket 320 (20 poisoned pad rows when enable_graphs=true)
        runner.run_prefill(
            kv,
            nullptr,
            hot_hook,
            nullptr,
            0,
            amiom::model::PrefillInputs{
                .step_id_base = 0u,
                .token_ids = ids.prompt,
                .start_pos = 0,
                .chunk_tokens = 320u,
            },
            HeadOutputs{
                .logit_start_row = 299u,
                .logit_row_count = 1u,
                .argmax_ids_host = &argmax_out,
                .logits_rank0 = &last_logit,
                .compute_argmax = true,
            },
            amiom::model::CedConfig{.enable_ced = false});
        if (enable_graphs) {
            CHECK(dev.allocated_bytes() == alloc_before);
            CHECK(runner.stats().prefill_graph_captures > 0u);
        }

        std::vector<std::vector<float>> step_logits;
        std::vector<std::int32_t> step_argmax;
        step_logits.push_back(RefCompareDriver::download_tensor_as_float(last_logit, 1u));
        REQUIRE(argmax_out.size() == 1u);
        step_argmax.push_back(argmax_out[0]);

        // 8 decode steps (1 live row in bucket 4 -> 3 poisoned pad rows)
        std::uint64_t decode_caps_after_first = 0u;
        for (std::size_t kk = 0; kk < 8u; ++kk) {
            const std::array<std::int32_t, 1> tok{ids.decode[kk]};
            runner.run_step(
                kv,
                nullptr,
                hot_hook,
                StepInputs{
                    .step_id = 1u + kk,
                    .bucket_rows = 4,
                    .token_ids = tok,
                    .start_pos = static_cast<std::int64_t>(ids.prompt.size() + kk),
                    .update_kv_reach = true,
                },
                HeadOutputs{
                    .logit_start_row = 0u,
                    .logit_row_count = 1u,
                    .argmax_ids_host = &argmax_out,
                    .logits_rank0 = &last_logit,
                    .compute_argmax = true,
                });
            if (enable_graphs) {
                CHECK(dev.allocated_bytes() == alloc_before);
                if (kk == 0u) {
                    decode_caps_after_first = runner.stats().decode_graph_captures;
                    CHECK(decode_caps_after_first > 0u);
                } else {
                    CHECK(runner.stats().decode_graph_captures == decode_caps_after_first);
                }
            }
            step_logits.push_back(RefCompareDriver::download_tensor_as_float(last_logit, 1u));
            REQUIRE(argmax_out.size() == 1u);
            step_argmax.push_back(argmax_out[0]);
        }
        if (enable_graphs) {
            CHECK(runner.stats().decode_graph_captures > 0u);
            CHECK(runner.stats().decode_graph_replays > 0u);
        }
        return std::make_pair(std::move(step_logits), std::move(step_argmax));
    };

    const auto [eager_logits, eager_argmax] = run_graph_mode(false);
    const auto [graph_logits, graph_argmax] = run_graph_mode(true);
    REQUIRE(eager_logits.size() == graph_logits.size());
    for (std::size_t s = 0; s < eager_logits.size(); ++s) {
        const double diff = max_abs(graph_logits[s], eager_logits[s]);
        INFO("Graph vs Eager step " << s << " max_abs=" << diff);
        CHECK(diff <= 1e-3);
        CHECK(graph_argmax[s] == eager_argmax[s]);
    }
}

}  // namespace

TEST_SUITE("device") {
    // Disk writes: 0 B written by test; ~61.1 MiB one-time ROCm/hipBLASLt Tensile .co unpack on first process dispatch.
    TEST_CASE("small_1017 noengram r0 and r1 Chain, PerLayer, and GraphRunner parity") {
        const fs::path base = require_data_dir() / "refdata/model/small/noengram";
        Device dev(0);
        SmallModelFixture fx = load_small_1017_adapted(base, dev);
        Backbone bb(fx.weights, 512u);

        for (const char* prompt : {"r0", "r1"}) {
            const fs::path pdir = base / prompt;
            run_small_prompt_mode(fx, bb, dev, pdir, CompareMode::Chain);
            run_small_prompt_mode(fx, bb, dev, pdir, CompareMode::PerLayer);
        }

        run_small_graph_parity(fx, bb, dev, base / "r0");
    }

    // Disk writes: 0 B written by test; ~61.1 MiB one-time ROCm/hipBLASLt Tensile .co unpack on first process dispatch.
    TEST_CASE("small_1017 engram r0 and r1 Chain and PerLayer") {
        const fs::path base = require_data_dir() / "refdata/model/small/engram";
        Device dev(0);
        SmallModelFixture fx = load_small_1017_adapted(base, dev);
        Backbone bb(fx.weights, 512u);

        for (const char* prompt : {"r0", "r1"}) {
            const fs::path pdir = base / prompt;
            run_small_prompt_mode(fx, bb, dev, pdir, CompareMode::Chain);
            run_small_prompt_mode(fx, bb, dev, pdir, CompareMode::PerLayer);
        }
    }
}
