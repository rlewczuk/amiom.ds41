// SPDX-License-Identifier: Apache-2.0

// Pure-host DeepSeek-V4.1-Flash tests: ModelArgs (parse + from_gguf + fallbacks + error paths),
// LayerTable (1 and 4+ sessions), skip_layout, Format1Policy, FakeFormat1Policy, KvReach,
// ista_hash_tables, constants, and moe_shape_of.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "amiom/loader/gguf.hpp"
#include "gguf_writer.hpp"
#include "models/deepseek/constants.hpp"
#include "models/deepseek/dense/layer_table.hpp"
#include "models/deepseek/dense/model_args.hpp"
#include "models/deepseek/engram/ista_tables.hpp"
#include "models/deepseek/kv_constants.hpp"
#include "models/deepseek/kv_policy.hpp"
#include "models/deepseek/kv_reach.hpp"
#include "temp_dir.hpp"

namespace deepseek = amiom::models::deepseek;
using amiom::gguf::Reader;
using amiom::gguf::Type;
using amiom::test::GgufWriter;
using amiom::test::TempDir;
using deepseek::FakeCell;
using deepseek::FakeFormat1Policy;
using deepseek::Format1Policy;
using deepseek::KvReach;
using deepseek::LayerTable;
using deepseek::ModelArgs;

namespace {

// Literal DeepSeek-V4.1-Flash inference/config.json.
inline constexpr std::string_view kModelConfigJson = R"json(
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

GgufWriter make_ds41_gguf(bool omit_vocab = false, bool unsloth_keys = false) {
    const ModelArgs a = ModelArgs::parse(kModelConfigJson);
    GgufWriter w;
    w.add_string("general.architecture", "deepseek41");
    if (!omit_vocab) {
        w.add_u32("deepseek41.vocab_size", static_cast<std::uint32_t>(a.vocab_size));
    } else {
        std::vector<std::string> tokens(128, "x");
        w.add_array_string("tokenizer.ggml.tokens", tokens);
    }
    w.add_u32("deepseek41.embedding_length", static_cast<std::uint32_t>(a.dim));
    w.add_u32("deepseek41.block_count", static_cast<std::uint32_t>(a.n_layers));
    w.add_u32("deepseek41.attention.key_length", static_cast<std::uint32_t>(a.head_dim));
    w.add_u32("deepseek41.attention.indexer.key_length", static_cast<std::uint32_t>(a.index_head_dim));
    w.add_u32("deepseek41.attention.sliding_window", static_cast<std::uint32_t>(a.window_size));

    std::vector<std::int32_t> ratios(a.compress_ratios.begin(), a.compress_ratios.end());
    ratios.insert(ratios.end(), {0, 0, 0});  // 43 entries as in upstream GGUF
    w.add_array_i32("deepseek41.attention.compress_ratios", ratios);

    if (unsloth_keys) {
        w.add_array_u32("deepseek41.attention.kv_source_layers", std::vector<std::uint32_t>{2, 8, 14, 20});
        w.add_array_u32(
            "deepseek41.attention.indexer.source_layers", std::vector<std::uint32_t>{2, 8, 14, 20, 24, 28, 32, 36});
        w.add_i32("deepseek41.attention.indexer.candidate_source_layer", a.candidate_source_layer);
        w.add_array_u32("deepseek41.ple.layers", std::vector<std::uint32_t>{1, 14});
    } else {
        w.add_array_i32("deepseek41.kv_source_layer_ids", std::vector<std::int32_t>{2, 8, 14, 20});
        w.add_array_i32("deepseek41.index_source_layer_ids", std::vector<std::int32_t>{2, 8, 14, 20, 24, 28, 32, 36});
        w.add_u32(
            "deepseek41.attention.candidate_source_layer_id", static_cast<std::uint32_t>(a.candidate_source_layer));
        w.add_array_i32("deepseek41.engram.layer_ids", std::vector<std::int32_t>{1, 14});
    }

    w.add_u32("deepseek41.expert_used_count", static_cast<std::uint32_t>(a.n_activated_experts));
    w.add_f32("deepseek41.expert_weights_scale", static_cast<float>(a.route_scale));
    w.add_u32("deepseek41.expert_count", static_cast<std::uint32_t>(a.n_routed_experts));
    w.add_u32("deepseek41.expert_feed_forward_length", static_cast<std::uint32_t>(a.moe_inter_dim));
    w.add_array_f32("deepseek41.swiglu_clamp_shexp", std::vector<float>(40, static_cast<float>(a.swiglu_limit)));
    w.add_f32("deepseek41.attention.layer_norm_rms_epsilon", static_cast<float>(a.norm_eps));
    w.add_f32("deepseek41.hyper_connection.epsilon", static_cast<float>(a.hc_eps));
    w.add_u32("deepseek41.hyper_connection.count", static_cast<std::uint32_t>(a.hc_mult));
    w.add_u32("deepseek41.hyper_connection.sinkhorn_iterations", static_cast<std::uint32_t>(a.hc_sinkhorn_iters));
    w.add_u32("deepseek41.attention.head_count", static_cast<std::uint32_t>(a.n_heads));
    w.add_u32("deepseek41.attention.q_lora_rank", static_cast<std::uint32_t>(a.q_lora_rank));
    w.add_u32("deepseek41.rope.dimension_count", static_cast<std::uint32_t>(a.rope_head_dim));
    w.add_u32("deepseek41.attention.output_group_count", static_cast<std::uint32_t>(a.o_groups));
    w.add_u32("deepseek41.attention.output_lora_rank", static_cast<std::uint32_t>(a.o_lora_rank));
    w.add_u32("deepseek41.rope.scaling.original_context_length", static_cast<std::uint32_t>(a.original_seq_len));
    w.add_f32("deepseek41.rope.freq_base", static_cast<float>(a.rope_theta));
    w.add_f32("deepseek41.attention.compress_rope_freq_base", static_cast<float>(a.compress_rope_theta));
    w.add_f32("deepseek41.rope.scaling.factor", static_cast<float>(a.rope_factor));
    w.add_f32("deepseek41.rope.scaling.yarn_beta_fast", static_cast<float>(a.beta_fast));
    w.add_f32("deepseek41.rope.scaling.yarn_beta_slow", static_cast<float>(a.beta_slow));
    return w;
}

template <class T>
std::vector<std::byte> to_bytes(std::span<const T> values) {
    std::vector<std::byte> out(values.size() * sizeof(T));
    if (!out.empty()) {
        std::memcpy(out.data(), values.data(), out.size());
    }
    return out;
}

std::uint64_t tag(std::uint64_t kind, std::uint64_t layer) { return (kind << 32) | layer; }

constexpr std::uint32_t kOwn = deepseek::KvRingSel::own;
constexpr std::uint32_t kChunk = deepseek::KvRingSel::chunk;
constexpr std::int64_t kS = 2176;
constexpr std::int64_t kLag = 2286;

bool kv_readable(const KvReach& r, std::int32_t s, std::int64_t R) {
    try {
        (void)r.source(s, R);
    } catch (const std::invalid_argument&) {
        return false;
    }
    return true;
}

void check_reach(const KvReach& r, std::int32_t s, std::int64_t reach) {
    CHECK(r.point_reach(s) == reach);
    const std::int64_t first = reach % 2 == 0 ? reach : reach + 1;
    if (first <= r.position(s)) {
        CHECK(kv_readable(r, s, first));
    } else {
        CHECK(kv_readable(r, s, r.position(s)) == (reach <= r.position(s)));
    }
    const std::int64_t below = reach % 2 == 0 ? reach - 2 : reach - 1;
    if (below >= 0) {
        CHECK_FALSE(kv_readable(r, s, below));
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("deepseek: constants, kv_sources, and moe_shape_of") {
        CHECK(deepseek::kModelId == "deepseek");
        CHECK(deepseek::kServedName == "deepseek-v4.1-flash");
        CHECK(deepseek::kManifestName == "DeepSeek-V4.1-Flash-1214");
        CHECK(deepseek::kMaxContext == 1'048'576);
        CHECK(deepseek::kConstants.layers == 40);
        CHECK(deepseek::kConstants.experts == 384);
        CHECK(deepseek::kConstants.k == 6);
        CHECK(deepseek::kConstants.restore_ids == 3);

        const auto& kv = deepseek::kv_sources();
        CHECK(kv.sources == std::vector<std::pair<int, int>>{{2, 2}, {8, 2}, {14, 2}, {20, 1}});
        CHECK(kv.ring_layers == 40);
        CHECK(kv.ring_positions == 127);

        const ModelArgs args = ModelArgs::parse(kModelConfigJson);
        const amiom::moe::MoeShape shape = deepseek::moe_shape_of(args);
        CHECK(shape.layers == 40);
        CHECK(shape.experts == 384);
        CHECK(shape.k == 6);
        CHECK(shape.dim == 5120);
        CHECK(shape.inter == 2304);
        CHECK(shape.swiglu_limit == 10.0F);

        ModelArgs bad = args;
        bad.n_routed_experts = 256;
        CHECK_THROWS_WITH_AS(
            (void)deepseek::moe_shape_of(bad), doctest::Contains("n_routed_experts"), std::invalid_argument);
        bad = args;
        bad.n_layers = 43;
        CHECK_THROWS_WITH_AS((void)deepseek::moe_shape_of(bad), doctest::Contains("n_layers"), std::invalid_argument);
        bad = args;
        bad.n_activated_experts = 8;
        CHECK_THROWS_WITH_AS(
            (void)deepseek::moe_shape_of(bad), doctest::Contains("n_activated_experts"), std::invalid_argument);
    }

    TEST_CASE("deepseek: ModelArgs::parse and ModelArgs::from_gguf all 31 keys, fallbacks, and error paths") {
        const ModelArgs json_args = ModelArgs::parse(kModelConfigJson);
        CHECK(json_args.vocab_size == 129280);
        CHECK(json_args.dim == 5120);
        CHECK(json_args.n_layers == 40);
        CHECK(json_args.compress_ratios.size() == 40);
        CHECK(json_args.engram_layer_ids == std::vector<int>{1, 14});
        CHECK(json_args.index_topk == 512);
        CHECK(json_args.candidate_topk_blocks == 2048);
        CHECK(json_args.candidate_block_size == 8);

        CHECK_THROWS_AS((void)ModelArgs::parse("not json"), std::invalid_argument);
        CHECK_THROWS_AS((void)ModelArgs::parse("[]"), std::invalid_argument);
        CHECK_THROWS_AS((void)ModelArgs::parse(R"({"dim": 5120})"), std::invalid_argument);

        const TempDir dir;
        const auto p_full = dir.root() / "ds41-full.gguf";
        make_ds41_gguf(false, false).write(p_full);
        const ModelArgs gguf_args = ModelArgs::from_gguf(Reader(p_full));
        CHECK(gguf_args.vocab_size == json_args.vocab_size);
        CHECK(gguf_args.dim == json_args.dim);
        CHECK(gguf_args.n_layers == json_args.n_layers);
        CHECK(gguf_args.head_dim == json_args.head_dim);
        CHECK(gguf_args.index_head_dim == json_args.index_head_dim);
        CHECK(gguf_args.window_size == json_args.window_size);
        CHECK(gguf_args.compress_ratios == json_args.compress_ratios);
        CHECK(gguf_args.kv_source_layers == json_args.kv_source_layers);
        CHECK(gguf_args.index_source_layers == json_args.index_source_layers);
        CHECK(gguf_args.candidate_source_layer == json_args.candidate_source_layer);
        CHECK(gguf_args.n_activated_experts == json_args.n_activated_experts);
        CHECK(gguf_args.route_scale == doctest::Approx(json_args.route_scale));
        CHECK(gguf_args.n_routed_experts == json_args.n_routed_experts);
        CHECK(gguf_args.moe_inter_dim == json_args.moe_inter_dim);
        CHECK(gguf_args.swiglu_limit == doctest::Approx(json_args.swiglu_limit));
        CHECK(gguf_args.engram_layer_ids == json_args.engram_layer_ids);
        CHECK(gguf_args.norm_eps == doctest::Approx(json_args.norm_eps));
        CHECK(gguf_args.hc_eps == doctest::Approx(json_args.hc_eps));
        CHECK(gguf_args.hc_mult == json_args.hc_mult);
        CHECK(gguf_args.hc_sinkhorn_iters == json_args.hc_sinkhorn_iters);
        CHECK(gguf_args.n_heads == json_args.n_heads);
        CHECK(gguf_args.q_lora_rank == json_args.q_lora_rank);
        CHECK(gguf_args.rope_head_dim == json_args.rope_head_dim);
        CHECK(gguf_args.o_groups == json_args.o_groups);
        CHECK(gguf_args.o_lora_rank == json_args.o_lora_rank);
        CHECK(gguf_args.original_seq_len == json_args.original_seq_len);
        CHECK(gguf_args.rope_theta == doctest::Approx(json_args.rope_theta));
        CHECK(gguf_args.compress_rope_theta == doctest::Approx(json_args.compress_rope_theta));
        CHECK(gguf_args.rope_factor == doctest::Approx(json_args.rope_factor));
        CHECK(gguf_args.beta_fast == doctest::Approx(json_args.beta_fast));
        CHECK(gguf_args.beta_slow == doctest::Approx(json_args.beta_slow));

        // Upstream Unsloth schema: omits deepseek41.vocab_size (uses tokenizer.ggml.tokens count)
        // and uses attention.kv_source_layers / attention.indexer.source_layers / ple.layers.
        const auto p_unsloth = dir.root() / "ds41-unsloth.gguf";
        make_ds41_gguf(true, true).write(p_unsloth);
        const ModelArgs u_args = ModelArgs::from_gguf(Reader(p_unsloth));
        CHECK(u_args.vocab_size == 128);
        CHECK(u_args.kv_source_layers == json_args.kv_source_layers);
        CHECK(u_args.index_source_layers == json_args.index_source_layers);
        CHECK(u_args.candidate_source_layer == 20);
        CHECK(u_args.engram_layer_ids == std::vector<int>{1, 14});
        CHECK(u_args.index_topk == 512);
        CHECK(u_args.candidate_topk_blocks == 2048);
        CHECK(u_args.candidate_block_size == 8);

        // Explicit optional indexer/candidate keys in GGUF override defaults.
        {
            const auto p_custom = dir.root() / "ds41-custom-idx.gguf";
            GgufWriter wc = make_ds41_gguf(false, false);
            wc.add_u32("deepseek41.attention.indexer.top_k", 64u);
            wc.add_u32("deepseek41.attention.candidate_topk_blocks", 16u);
            wc.add_u32("deepseek41.attention.candidate_block_size", 4u);
            wc.write(p_custom);
            const ModelArgs c_args = ModelArgs::from_gguf(Reader(p_custom));
            CHECK(c_args.index_topk == 64);
            CHECK(c_args.candidate_topk_blocks == 16);
            CHECK(c_args.candidate_block_size == 4);
        }

        // Error paths: block_count == 0, non-uniform swiglu_clamp_shexp.
        {
            const auto p_zero = dir.root() / "zero-layers.gguf";
            GgufWriter w;
            w.add_u32("deepseek41.block_count", 0);
            w.write(p_zero);
            CHECK_THROWS_AS((void)ModelArgs::from_gguf(Reader(p_zero)), std::invalid_argument);
        }
        {
            const auto p_nonunif = dir.root() / "nonunif-swiglu.gguf";
            GgufWriter w;
            w.add_u32("deepseek41.block_count", 2);
            w.add_u32("deepseek41.vocab_size", 10);
            w.add_u32("deepseek41.embedding_length", 64);
            w.add_u32("deepseek41.attention.key_length", 64);
            w.add_u32("deepseek41.attention.indexer.key_length", 32);
            w.add_u32("deepseek41.attention.sliding_window", 128);
            w.add_array_i32("deepseek41.attention.compress_ratios", std::vector<std::int32_t>{0, 0});
            w.add_array_i32("deepseek41.kv_source_layer_ids", std::vector<std::int32_t>{});
            w.add_array_i32("deepseek41.index_source_layer_ids", std::vector<std::int32_t>{});
            w.add_u32("deepseek41.attention.candidate_source_layer_id", 0);
            w.add_u32("deepseek41.expert_used_count", 2);
            w.add_f32("deepseek41.expert_weights_scale", 1.0F);
            w.add_u32("deepseek41.expert_count", 4);
            w.add_u32("deepseek41.expert_feed_forward_length", 64);
            w.add_array_f32("deepseek41.swiglu_clamp_shexp", std::vector<float>{10.0F, 9.0F});
            w.write(p_nonunif);
            CHECK_THROWS_WITH_AS(
                (void)ModelArgs::from_gguf(Reader(p_nonunif)), doctest::Contains("uniform"), std::invalid_argument);
        }
    }

    TEST_CASE("deepseek: LayerTable::build (1 and 4+ sessions) and skip_layout (S=20, T=2414)") {
        const ModelArgs args = ModelArgs::parse(kModelConfigJson);

        const auto skip = deepseek::skip_layout(args);
        CHECK(skip.source == 20);
        CHECK(skip.tail == 2414);

        ModelArgs no_r1 = args;
        std::fill(no_r1.compress_ratios.begin(), no_r1.compress_ratios.end(), 2);
        CHECK_THROWS_WITH_AS(
            (void)deepseek::skip_layout(no_r1), doctest::Contains("prefill.layer_skip needs"), std::invalid_argument);

        const LayerTable t1 = LayerTable::build(args, 131'072, 2048, 1);
        CHECK(t1.num_layers() == 40);
        CHECK(t1.sessions() == 1);
        CHECK(t1.ring_slots() == 2176);
        CHECK(t1.session_ring_slots() == 2176);
        CHECK(t1.chunk_ring_offset() == 0);
        CHECK(t1.session_ring_offset(0) == 0);
        CHECK(t1.groups().size() == 5);  // window-only (0,1) + sources 2, 8, 14, 20
        CHECK(t1[20].owns_kv);
        CHECK(t1[20].candidates == deepseek::Candidates::computes);
        CHECK(t1[24].candidates == deepseek::Candidates::applies);
        CHECK(t1.index_key_rows(2) == 65'536);
        CHECK(t1.index_key_rows(20) == 131'072);
        CHECK(t1.tile_copy_rows(20) == 131'104);
        CHECK_THROWS_AS((void)t1.index_key_rows(0), std::invalid_argument);

        const LayerTable t4 = LayerTable::build(args, 131'072, 2048, 4);
        CHECK(t4.sessions() == 4);
        CHECK(t4.session_ring_slots() == 160);
        CHECK(t4.chunk_ring_offset() == 640);
        CHECK(t4.session_ring_offset(3) == 480);
        CHECK(t4.state_slots() == 32 * 4);
        CHECK(t4.index_key_rows(20) == 4 * 131'072);
        CHECK_THROWS_AS((void)t4.session_ring_offset(4), std::invalid_argument);
        CHECK_THROWS_AS((void)LayerTable::build(args, 131'072, 2048, 0), std::invalid_argument);
    }

    TEST_CASE("deepseek: Format1Policy, FakeFormat1Policy, and slice_rows") {
        const Format1Policy p(deepseek::device_layout());
        CHECK(p.format() == 1);
        CHECK(p.row_align() == 2);
        CHECK(p.rows_bytes(0, 512) == 1'638'400);
        CHECK(p.rows_bytes(0, 7) == 20'480);
        CHECK(p.point_bytes(0) == 5'201'920);
        CHECK(p.point_bytes(4096) == 5'201'920);
        CHECK(p.point_bytes(4097) == 5'214'208);
        CHECK(p.readable(4096, 4097));
        CHECK(p.readable(4097, 4097));
        CHECK_FALSE(p.readable(4095, 4097));

        const FakeFormat1Policy f;
        CHECK(f.rows_bytes(0, 5) == 16 * (3 * 2 * 2 + 2 * 5));
        CHECK(f.point_bytes(4097) == 16 * (40 * 127 + 3));
        const std::vector<FakeCell> rows = f.row_cells(2, 5);
        REQUIRE(rows.size() == 3 * 2 + 2 * 3);
        CHECK(rows[0].tag == tag(1, 2));
        CHECK(rows[0].position == 3);
        CHECK(rows[6].tag == tag(1, 20));
        CHECK(rows[6].position == 2);
        const std::vector<FakeCell> point = f.point_cells(5);
        REQUIRE(point.size() == 40 * 127 + 3);
        CHECK(point[std::size_t{40} * 127].tag == tag(4, 2));
        CHECK(point[40 * 127 + 2].tag == tag(4, 14));

        deepseek::KvLayout l;
        l.sources = {
            deepseek::KvSource{.layer = 2, .ratio = 2, .kv_row_bytes = 4, .key_row_bytes = 2},
            deepseek::KvSource{.layer = 20, .ratio = 1, .kv_row_bytes = 3, .key_row_bytes = 1}};
        const Format1Policy small(l);
        const auto make_rows = [&](std::int64_t first, std::int64_t end) {
            std::vector<std::byte> out;
            for (std::size_t k = 0; k < l.sources.size(); ++k) {
                const auto& s = l.sources[k];
                for (const std::uint32_t kind : {0u, 1u}) {
                    for (std::int64_t j = first / s.ratio; j < end / s.ratio; ++j) {
                        for (std::uint32_t b = 0; b < (kind == 0 ? s.kv_row_bytes : s.key_row_bytes); ++b) {
                            out.push_back(
                                static_cast<std::byte>(
                                    static_cast<std::uint64_t>(k) * 64u + static_cast<std::uint64_t>(kind) * 32u +
                                    static_cast<std::uint64_t>(j)));
                        }
                    }
                }
            }
            return out;
        };
        const auto all = make_rows(4, 21);
        CHECK(small.slice_rows(4, 21, 10, all) == make_rows(10, 21));
        CHECK_THROWS_AS((void)small.slice_rows(4, 21, 3, all), std::invalid_argument);
    }

    TEST_CASE("deepseek: compact_device_layout (kv_format = 2) and constants") {
        CHECK(deepseek::kv_io::kCompactKvRowBytes == 288);
        CHECK(deepseek::kv_io::kCompactKeyRowBytes == 68);
        CHECK(deepseek::kv_io::kCompactSwaRowBytes == 528);
        CHECK(deepseek::kv_io::kDsparkTapRows == 128);
        CHECK(deepseek::kv_io::kDsparkTapLayers == 3);
        CHECK(deepseek::kv_io::kDsparkTapDim == 5120);
        CHECK(deepseek::kv_io::kDsparkTapBytes == 3'932'160);

        const deepseek::KvLayout compact = deepseek::compact_device_layout();
        CHECK(compact.format == 2);
        REQUIRE(compact.sources.size() == 4);
        CHECK(compact.sources[0].layer == 2);
        CHECK(compact.sources[0].ratio == 2);
        CHECK(compact.sources[0].kv_row_bytes == 288);
        CHECK(compact.sources[0].key_row_bytes == 68);
        CHECK(compact.sources[1].layer == 8);
        CHECK(compact.sources[1].ratio == 2);
        CHECK(compact.sources[1].kv_row_bytes == 288);
        CHECK(compact.sources[1].key_row_bytes == 68);
        CHECK(compact.sources[2].layer == 14);
        CHECK(compact.sources[2].ratio == 2);
        CHECK(compact.sources[2].kv_row_bytes == 288);
        CHECK(compact.sources[2].key_row_bytes == 68);
        CHECK(compact.sources[3].layer == 20);
        CHECK(compact.sources[3].ratio == 1);
        CHECK(compact.sources[3].kv_row_bytes == 288);
        CHECK(compact.sources[3].key_row_bytes == 68);
        CHECK(compact.ring_layers == 40);
        CHECK(compact.ring_positions == 127);
        CHECK(compact.ring_row_bytes == 528);
        CHECK(compact.state_bytes == 4096);

        const Format1Policy p2(compact);
        CHECK(p2.format() == 2);
        CHECK(p2.rows_bytes(0, 512) == 455'680);
        CHECK(p2.rows_bytes(0, 512) * 4 == 1'822'720);
        CHECK(p2.rows_bytes(0, 511) == 454'256);
        CHECK(p2.point_bytes(0) == 2'682'240);
        CHECK(p2.point_bytes(512) == 2'682'240);
        CHECK(p2.point_bytes(511) == 2'694'528);

        // Existing device_layout() remains kv_format = 1.
        const Format1Policy p1(deepseek::device_layout());
        CHECK(p1.format() == 1);
        CHECK(p1.rows_bytes(0, 512) == 1'638'400);
    }

    TEST_CASE("deepseek: KvReach rules 1-5 and refusals") {
        KvReach r1(1, kS, 0);
        r1.fed(0, 2048, false);
        check_reach(r1, 0, 0);
        r1.fed(0, 2048, false);
        check_reach(r1, 0, 4096 - 2049);
        CHECK(r1.source(0, 2048) == kOwn);
        r1.restored(0, 3000, true);
        check_reach(r1, 0, 3000);
        r1.reset(0);
        check_reach(r1, 0, 0);

        KvReach r4(4, kS, 0);
        r4.fed(0, 2048, false);
        check_reach(r4, 0, 0);
        CHECK(r4.source(0, 0) == kChunk);
        CHECK(r4.source(0, 2048) == kOwn);
        r4.fed(1, 2048, false);
        check_reach(r4, 0, 2047);
        check_reach(r4, 1, 0);

        KvReach skip(1, kS, kLag);
        skip.fed(0, 2048, true);
        skip.fed(0, 2048, true);
        check_reach(skip, 0, 4096 + 2413);
        CHECK_FALSE(kv_readable(skip, 0, 4096));
        skip.fed(0, 2048, false);
        skip.fed(0, 2048, false);
        CHECK(kv_readable(skip, 0, 4096 + 2414));
        CHECK_FALSE(kv_readable(skip, 0, 4096 + 2412));
        CHECK_THROWS_AS((void)skip.source(1, 0), std::invalid_argument);
    }

    TEST_CASE("deepseek: ista_hash_tables reads synthetic ISTA shard 1 tables") {
        const TempDir dir;
        const auto path = dir.root() / "ista-shard1.gguf";
        const std::vector<std::int32_t> token_map{0, 1, 2, 3, 4, 5, 6, 7};
        std::vector<std::int64_t> primes(48, 11);
        std::vector<std::int64_t> offsets(48, 0);
        for (int t = 0; t < 2; ++t) {
            for (int c = 0; c < 24; ++c) {
                offsets[t * 24 + c] = static_cast<std::int64_t>(c) * 11;
            }
        }
        const std::vector<std::int64_t> mults{3, 5, 7, 11, 13, 17, 19, 23};

        GgufWriter w;
        w.add_array_i32("deepseek41.engram.layer_ids", std::vector<std::int32_t>{1, 14});
        w.add_array_i32("deepseek41.engram.num_embeddings", std::vector<std::int32_t>{300, 400});
        w.add_u32("deepseek41.engram_pad_token_id", 2);
        w.add_tensor("engram_token_map.weight", Type::I32, {8}, to_bytes<std::int32_t>(token_map));
        w.add_tensor("engram_primes.weight", Type::I64, {24, 2}, to_bytes<std::int64_t>(primes));
        w.add_tensor("engram_offsets.weight", Type::I64, {24, 2}, to_bytes<std::int64_t>(offsets));
        w.add_tensor("engram_multipliers.weight", Type::I64, {4, 2}, to_bytes<std::int64_t>(mults));
        w.write(path);

        const auto tables = deepseek::engram::ista_hash_tables(Reader(path));
        CHECK(tables.token_map == token_map);
        CHECK(tables.pad_id == 2);
        CHECK(tables.tables[0].layer == 1);
        CHECK(tables.tables[0].rows == 300);
        CHECK(tables.tables[1].layer == 14);
        CHECK(tables.tables[1].rows == 400);
        CHECK(tables.tables[1].multipliers[3] == 23);
    }
}
