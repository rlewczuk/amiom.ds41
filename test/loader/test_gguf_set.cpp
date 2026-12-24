// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "amiom/loader/error.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "gguf_writer.hpp"
#include "temp_dir.hpp"

namespace fs = std::filesystem;
using amiom::GgufSet;
using amiom::GgufSetOptions;
using amiom::LoadError;
using amiom::Matrix;
using amiom::gguf::Type;
using amiom::test::GgufWriter;
using amiom::test::TempDir;

namespace {

struct MiniModelSpec {
    std::uint32_t layers = 2;
    std::uint32_t experts = 3;
    std::uint32_t hidden = 256;
    std::uint32_t intermediate = 256;
    Type gate_type = Type::MXFP4;
    Type up_type = Type::MXFP4;
    Type down_type = Type::MXFP4;
    std::uint32_t alignment = 4096;
    bool emit_alignment = true;
};

void add_arch_metadata(GgufWriter& w, const MiniModelSpec& spec, const std::string& arch = "deepseek41") {
    if (spec.emit_alignment) {
        w.set_alignment(spec.alignment);
    }
    w.add_string("general.architecture", arch);
    w.add_u32("deepseek41.block_count", spec.layers);
    w.add_u32("deepseek41.expert_count", spec.experts);
    w.add_u32("deepseek41.embedding_length", spec.hidden);
    w.add_u32("deepseek41.expert_feed_forward_length", spec.intermediate);
}

fs::path write_single(const fs::path& path, const MiniModelSpec& spec, bool with_split_one = false) {
    GgufWriter w;
    add_arch_metadata(w, spec);
    if (with_split_one) {
        w.add_u16("split.no", 0);
        w.add_u16("split.count", 1);
    }
    w.add_tensor("token_embd.weight", Type::BF16, {spec.hidden, 8});
    w.add_tensor("blk.0.attn_norm.weight", Type::F32, {spec.hidden});
    w.add_tensor("blk.1.engram_embed.weight", Type::I8, {264, 4});
    for (std::uint32_t l = 0; l < spec.layers; ++l) {
        const auto pfx = "blk." + std::to_string(l) + ".";
        w.add_tensor(pfx + "ffn_gate_exps.weight", spec.gate_type, {spec.hidden, spec.intermediate, spec.experts});
        w.add_tensor(pfx + "ffn_up_exps.weight", spec.up_type, {spec.hidden, spec.intermediate, spec.experts});
        w.add_tensor(pfx + "ffn_down_exps.weight", spec.down_type, {spec.intermediate, spec.hidden, spec.experts});
    }
    w.write(path);
    return path;
}

std::vector<fs::path> write_sharded(const fs::path& dir, const std::string& prefix, const MiniModelSpec& spec) {
    const std::uint16_t count = 3;
    const std::int32_t total_tensors = static_cast<std::int32_t>(4 + 3 * spec.layers);
    std::vector<fs::path> paths;
    paths.reserve(count);
    for (std::uint16_t s = 0; s < count; ++s) {
        paths.push_back(dir / std::format("{}-{:05d}-of-{:05d}.gguf", prefix, s + 1, count));
    }

    // Shard 0: metadata + dense/embedding + layer 0 gate/up
    {
        GgufWriter w;
        add_arch_metadata(w, spec);
        w.add_array_i32("deepseek41.engram.layer_ids", std::vector<std::int32_t>{1, 14});
        w.add_array_i32("deepseek41.engram.num_embeddings", std::vector<std::int32_t>{4, 6});
        w.add_u16("split.no", 0);
        w.add_u16("split.count", count);
        w.add_i32("split.tensors.count", total_tensors);
        w.add_tensor("token_embd.weight", Type::BF16, {spec.hidden, 8});
        w.add_tensor("blk.0.attn_norm.weight", Type::F32, {spec.hidden});
        w.add_tensor("blk.0.ffn_gate_exps.weight", spec.gate_type, {spec.hidden, spec.intermediate, spec.experts});
        w.add_tensor("blk.0.ffn_up_exps.weight", spec.up_type, {spec.hidden, spec.intermediate, spec.experts});
        w.write(paths[0]);
    }
    // Shard 1: remaining expert tensors
    {
        GgufWriter w;
        if (spec.emit_alignment) {
            w.set_alignment(spec.alignment);
        }
        w.add_u16("split.no", 1);
        w.add_u16("split.count", count);
        w.add_i32("split.tensors.count", total_tensors);
        w.add_tensor("blk.0.ffn_down_exps.weight", spec.down_type, {spec.intermediate, spec.hidden, spec.experts});
        for (std::uint32_t l = 1; l < spec.layers; ++l) {
            const auto pfx = "blk." + std::to_string(l) + ".";
            w.add_tensor(pfx + "ffn_gate_exps.weight", spec.gate_type, {spec.hidden, spec.intermediate, spec.experts});
            w.add_tensor(pfx + "ffn_up_exps.weight", spec.up_type, {spec.hidden, spec.intermediate, spec.experts});
            w.add_tensor(pfx + "ffn_down_exps.weight", spec.down_type, {spec.intermediate, spec.hidden, spec.experts});
        }
        w.write(paths[1]);
    }
    // Shard 2: Engram tables only
    {
        GgufWriter w;
        if (spec.emit_alignment) {
            w.set_alignment(spec.alignment);
        }
        w.add_u16("split.no", 2);
        w.add_u16("split.count", count);
        w.add_i32("split.tensors.count", total_tensors);
        w.add_tensor("blk.1.engram_embed.weight", Type::I8, {264, 4});
        w.add_tensor("blk.14.engram_embed.weight", Type::I8, {264, 6});
        w.write(paths[2]);
    }
    return paths;
}

template <class Fn>
void check_load_error(Fn&& fn, std::string_view needle) {
    try {
        fn();
        FAIL("expected LoadError containing '" << needle << "'");
    } catch (const LoadError& e) {
        const std::string what = e.what();
        CHECK_MESSAGE(what.find(needle) != std::string::npos, "'" << needle << "' not in: " << what);
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("gguf_set: opens single-file GGUF without split keys and with split.count == 1") {
        const TempDir dir;
        const MiniModelSpec spec{};
        for (bool with_split_one : {false, true}) {
            CAPTURE(with_split_one);
            const fs::path p =
                write_single(dir.root() / (with_split_one ? "split1.gguf" : "single.gguf"), spec, with_split_one);
            const GgufSet set(p);
            CHECK(set.shard_count() == 1);
            CHECK(set.declared_shard_count() == 1);
            CHECK_FALSE(set.omitted_final_shard());
            CHECK_FALSE(set.has_engram_file());
            REQUIRE(set.shard_paths().size() == 1);
            CHECK(set.shard_paths()[0] == p);
            CHECK(set.metadata().get<std::string>("general.architecture") == "deepseek41");
            CHECK(set.layers() == 2);
            CHECK(set.experts() == 3);
            CHECK(set.hidden_size() == 256);
            CHECK(set.intermediate_size() == 256);
            CHECK(set.find("token_embd.weight").has_value());
            CHECK(set.find("blk.0.attn_norm.weight").has_value());
            CHECK(set.find("blk.1.engram_embed.weight").has_value());
            CHECK_FALSE(set.find("no.such.tensor").has_value());
        }
    }

    TEST_CASE("gguf_set: opens multi-shard split.* set from any shard path and locates tensors across shards") {
        const TempDir dir;
        const MiniModelSpec spec{
            .layers = 2,
            .experts = 3,
            .hidden = 256,
            .intermediate = 256,
            .gate_type = Type::MXFP4,
            .up_type = Type::Q4_K,
            .down_type = Type::IQ2_XS,
        };
        const auto paths = write_sharded(dir.root(), "ds41-test", spec);

        for (std::uint32_t start = 0; start < 3; ++start) {
            CAPTURE(start);
            const GgufSet set(paths[start]);
            CHECK(set.shard_count() == 3);
            CHECK(set.declared_shard_count() == 3);
            CHECK_FALSE(set.omitted_final_shard());
            REQUIRE(set.shard_paths().size() == 3);
            for (std::uint32_t s = 0; s < 3; ++s) {
                CHECK(set.shard_paths()[s] == paths[s]);
                CHECK(set.shard_header(s).path() == paths[s]);
                CHECK(set.reader(s).path() == paths[s]);
            }
            CHECK_THROWS_AS(set.shard_header(3), std::out_of_range);
            CHECK_THROWS_AS(set.reader(3), std::out_of_range);

            const auto embd = set.find("token_embd.weight");
            REQUIRE(embd.has_value());
            CHECK(embd->shard == 0);
            const auto down0 = set.find("blk.0.ffn_down_exps.weight");
            REQUIRE(down0.has_value());
            CHECK(down0->shard == 1);
            const auto engram = set.find("blk.1.engram_embed.weight");
            REQUIRE(engram.has_value());
            CHECK(engram->shard == 2);

            CHECK(set.expert_type(0, Matrix::gate) == Type::MXFP4);
            CHECK(set.expert_type(0, Matrix::up) == Type::Q4_K);
            CHECK(set.expert_type(0, Matrix::down) == Type::IQ2_XS);
            CHECK(set.expert_descriptor(0, Matrix::gate).block_bytes == 17);
            CHECK(set.expert_descriptor(0, Matrix::up).block_bytes == 144);
            CHECK(set.expert_descriptor(0, Matrix::down).block_bytes == 74);

            const auto gate_info = set.find("blk.0.ffn_gate_exps.weight");
            REQUIRE(gate_info.has_value());
            const auto s0 = set.expert_slice(0, Matrix::gate, 0);
            const auto s2 = set.expert_slice(0, Matrix::gate, 2);
            CHECK(s0.file == 0);
            CHECK(s0.offset == gate_info->info->offset);
            CHECK(s0.size == 34816);
            CHECK(s2.file == 0);
            CHECK(s2.offset == gate_info->info->offset + 2ULL * 34816ULL);
            CHECK(s2.size == 34816);

            const auto up_s1 = set.expert_slice(0, Matrix::up, 1);
            CHECK(up_s1.size == 36864);
            const auto down_s1 = set.expert_slice(0, Matrix::down, 1);
            CHECK(down_s1.file == 1);
            CHECK(down_s1.size == 18944);

            amiom::io::AlignedBuffer buf;
            const auto bytes = set.read(down_s1, buf);
            CHECK(bytes.size() == 18944);

            const auto tables = set.engram_tables();
            CHECK(tables[0].layer == 1);
            CHECK(tables[0].rows == 4);
            CHECK(tables[0].type == Type::I8);
            CHECK(tables[0].row_bytes == 264);
            CHECK_FALSE(tables[0].external);
            CHECK(tables[1].layer == 14);
            CHECK(tables[1].rows == 6);
            CHECK(tables[1].row_bytes == 264);

            CHECK_THROWS_AS(set.expert_slice(-1, Matrix::gate, 0), std::out_of_range);
            CHECK_THROWS_AS(set.expert_slice(2, Matrix::gate, 0), std::out_of_range);
            CHECK_THROWS_AS(set.expert_slice(0, Matrix::gate, -1), std::out_of_range);
            CHECK_THROWS_AS(set.expert_slice(0, Matrix::gate, 3), std::out_of_range);
        }

        GgufSet orig(paths[0]);
        const GgufSet moved(std::move(orig));
        const auto moved_found = moved.find("blk.0.ffn_down_exps.weight");
        REQUIRE(moved_found.has_value());
        CHECK(moved_found->shard == 1);
        CHECK(moved_found->info == moved.shard_header(1).find("blk.0.ffn_down_exps.weight"));
    }

    TEST_CASE("gguf_set: heterogeneous 7-quant UD-IQ3_XXS expert_quant_histogram") {
        const TempDir dir;
        const fs::path p = dir.root() / "ud-iq3-xxs.gguf";
        // 3 layers => 9 expert tensors covering all 7 UD-IQ3_XXS quant types.
        const std::vector<Type> types{
            Type::MXFP4,
            Type::IQ3_XXS,
            Type::Q3_K,
            Type::IQ2_S,
            Type::IQ2_XXS,
            Type::IQ2_XS,
            Type::IQ3_S,
            Type::MXFP4,
            Type::Q3_K,
        };
        GgufWriter w;
        add_arch_metadata(w, {.layers = 3, .experts = 2, .hidden = 256, .intermediate = 256});
        for (std::uint32_t l = 0; l < 3; ++l) {
            const auto pfx = "blk." + std::to_string(l) + ".";
            w.add_tensor(pfx + "ffn_gate_exps.weight", types[3 * l + 0], {256, 256, 2});
            w.add_tensor(pfx + "ffn_up_exps.weight", types[3 * l + 1], {256, 256, 2});
            w.add_tensor(pfx + "ffn_down_exps.weight", types[3 * l + 2], {256, 256, 2});
        }
        w.write(p);

        const GgufSet set(p);
        const auto hist = set.expert_quant_histogram();
        const std::vector<std::pair<Type, std::uint32_t>> expected{
            {Type::Q3_K, 2},
            {Type::IQ2_XXS, 1},
            {Type::IQ2_XS, 1},
            {Type::IQ3_XXS, 1},
            {Type::IQ3_S, 1},
            {Type::IQ2_S, 1},
            {Type::MXFP4, 2},
        };
        CHECK(hist == expected);
        CHECK(set.expert_descriptor(0, Matrix::gate).gguf_type == Type::MXFP4);
        CHECK(set.expert_descriptor(1, Matrix::up).gguf_type == Type::IQ2_XXS);
        CHECK(set.expert_descriptor(2, Matrix::gate).gguf_type == Type::IQ3_S);
    }

    TEST_CASE("gguf_set: external --engram-file and omitted Engram-only final shard") {
        const TempDir dir;
        const MiniModelSpec spec{};

        SUBCASE("succeeds when final Engram-only shard is removed and external native I8 --engram-file is supplied") {
            const auto paths = write_sharded(dir.root() / "omit_native", "m", spec);
            fs::remove(paths[2]);

            // Strict open without --engram-file must fail.
            check_load_error([&] { GgufSet{paths[0]}; }, paths[2].filename().string());

            const fs::path ext = dir.root() / "ext_native.gguf";
            {
                GgufWriter w;
                w.set_alignment(4096);
                w.add_tensor("blk.1.engram_embed.weight", Type::I8, {264, 4});
                w.add_tensor("blk.14.engram_embed.weight", Type::I8, {264, 6});
                w.write(ext);
            }
            const GgufSet set(paths[0], GgufSetOptions{.engram_file = ext});
            CHECK(set.omitted_final_shard());
            CHECK(set.declared_shard_count() == 3);
            CHECK(set.shard_count() == 2);
            CHECK(set.has_engram_file());
            REQUIRE(set.engram_shard_paths().size() == 1);
            CHECK(set.engram_shard_paths()[0] == ext);

            const auto tables = set.engram_tables();
            CHECK(tables[0].layer == 1);
            CHECK(tables[0].rows == 4);
            CHECK(tables[0].type == Type::I8);
            CHECK(tables[0].row_bytes == 264);
            CHECK(tables[0].external);
            CHECK(tables[0].path == ext);
            CHECK(tables[1].layer == 14);
            CHECK(tables[1].rows == 6);
            CHECK(tables[1].type == Type::I8);
            CHECK(tables[1].row_bytes == 264);
            CHECK(tables[1].external);
        }

        SUBCASE("external GGML Q6_K, IQ4_NL, and Q8_0 --engram-file (per-layer and combined --ple)") {
            const auto paths = write_sharded(dir.root() / "omit_ggml", "m", spec);
            fs::remove(paths[2]);

            for (const auto [type, expected_rb] : std::vector<std::pair<Type, std::uint64_t>>{
                     {Type::Q6_K, 210}, {Type::IQ4_NL, 144}, {Type::Q8_0, 272}}) {
                CAPTURE(amiom::gguf::type_name(type));
                const fs::path ext = dir.root() / ("ext_" + std::string(amiom::gguf::type_name(type)) + ".gguf_file");
                GgufWriter w;
                w.add_u16("split.no", 0);
                w.add_u16("split.count", 1);
                w.add_i32("split.tensors.count", 999);  // as Unsloth .gguf_file
                w.add_tensor("per_layer_token_embd.weight", type, {256, 10});
                w.write(ext);

                const GgufSet set(paths[0], GgufSetOptions{.engram_file = ext});
                const auto tables = set.engram_tables();
                CHECK(tables[0].layer == 1);
                CHECK(tables[0].rows == 4);
                CHECK(tables[0].type == type);
                CHECK(tables[0].row_bytes == expected_rb);
                CHECK(tables[0].external);
                CHECK(tables[1].layer == 14);
                CHECK(tables[1].rows == 6);
                CHECK(tables[1].type == type);
                CHECK(tables[1].row_bytes == expected_rb);
                CHECK(tables[1].offset == tables[0].offset + 4 * expected_rb);
            }
        }

        SUBCASE("fails with LoadError if a non-final shard is missing even with --engram-file") {
            const auto paths = write_sharded(dir.root() / "omit_nonfinal", "m", spec);
            fs::remove(paths[1]);
            const fs::path ext = dir.root() / "ext_nf.gguf";
            {
                GgufWriter w;
                w.add_tensor("blk.1.engram_embed.weight", Type::I8, {264, 4});
                w.add_tensor("blk.14.engram_embed.weight", Type::I8, {264, 6});
                w.write(ext);
            }
            check_load_error(
                [&] { GgufSet(paths[0], GgufSetOptions{.engram_file = ext}); }, paths[1].filename().string());
        }

        SUBCASE("fails with LoadError if the omitted final shard held a routed-expert tensor") {
            const fs::path sdir = dir.root() / "omit_expert";
            const fs::path p0 = sdir / "m-00001-of-00002.gguf";
            const fs::path p1 = sdir / "m-00002-of-00002.gguf";
            {
                GgufWriter w;
                add_arch_metadata(w, {.layers = 1, .experts = 2, .hidden = 64, .intermediate = 64});
                w.add_u16("split.no", 0);
                w.add_u16("split.count", 2);
                w.add_i32("split.tensors.count", 4);
                w.add_tensor("token_embd.weight", Type::BF16, {64, 4});
                w.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {64, 64, 2});
                w.add_tensor("blk.0.ffn_up_exps.weight", Type::MXFP4, {64, 64, 2});
                w.write(p0);
            }
            (void)p1;  // omitted!
            check_load_error(
                [&] { GgufSet(p0, GgufSetOptions{.allow_missing_engram_shard = true}); }, "blk.0.ffn_down_exps.weight");
        }
    }

    TEST_CASE("gguf_set: rejects invalid headers, shards, duplicates, and shapes with LoadError") {
        const TempDir dir;
        const fs::path& base = dir.root();
        const MiniModelSpec spec{};

        SUBCASE("wrong general.architecture") {
            const fs::path p = base / "bad_arch.gguf";
            GgufWriter w;
            add_arch_metadata(w, spec, "llama");
            w.write(p);
            check_load_error([&] { GgufSet{p}; }, "general.architecture");
        }

        SUBCASE("mismatched split.count") {
            const auto paths = write_sharded(base / "bad_count", "m", spec);
            GgufWriter w;
            w.set_alignment(4096);
            w.add_u16("split.no", 2);
            w.add_u16("split.count", 4);
            w.add_i32("split.tensors.count", 10);
            w.add_tensor("blk.1.engram_embed.weight", Type::I8, {264, 4});
            w.add_tensor("blk.14.engram_embed.weight", Type::I8, {264, 6});
            w.write(paths[2]);
            check_load_error([&] { GgufSet{paths[0]}; }, "split.count");
        }

        SUBCASE("mismatched split.no") {
            const auto paths = write_sharded(base / "bad_no", "m", spec);
            GgufWriter w;
            w.set_alignment(4096);
            w.add_u16("split.no", 5);
            w.add_u16("split.count", 3);
            w.add_i32("split.tensors.count", 10);
            w.add_tensor("blk.1.engram_embed.weight", Type::I8, {264, 4});
            w.add_tensor("blk.14.engram_embed.weight", Type::I8, {264, 6});
            w.write(paths[2]);
            check_load_error([&] { GgufSet{paths[0]}; }, "split.no");
        }

        SUBCASE("duplicate tensor across shards") {
            const fs::path sdir = base / "dup";
            const fs::path p0 = sdir / "m-00001-of-00002.gguf";
            const fs::path p1 = sdir / "m-00002-of-00002.gguf";
            GgufWriter w0;
            add_arch_metadata(w0, {.layers = 1, .experts = 2, .hidden = 64, .intermediate = 64});
            w0.add_u16("split.no", 0);
            w0.add_u16("split.count", 2);
            w0.add_i32("split.tensors.count", 4);
            w0.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {64, 64, 2});
            w0.add_tensor("blk.0.ffn_up_exps.weight", Type::MXFP4, {64, 64, 2});
            w0.write(p0);
            GgufWriter w1;
            w1.add_u16("split.no", 1);
            w1.add_u16("split.count", 2);
            w1.add_i32("split.tensors.count", 4);
            w1.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {64, 64, 2});
            w1.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {64, 64, 2});
            w1.write(p1);
            check_load_error([&] { GgufSet{p0}; }, "duplicate tensor");
        }

        SUBCASE("general.architecture on shard > 0") {
            const auto paths = write_sharded(base / "arch_s1", "m", spec);
            GgufWriter w;
            w.set_alignment(4096);
            w.add_u16("split.no", 2);
            w.add_u16("split.count", 3);
            w.add_i32("split.tensors.count", 10);
            w.add_string("general.architecture", "deepseek41");
            w.add_tensor("blk.1.engram_embed.weight", Type::I8, {264, 4});
            w.add_tensor("blk.14.engram_embed.weight", Type::I8, {264, 6});
            w.write(paths[2]);
            check_load_error([&] { GgufSet{paths[0]}; }, "shard 0");
        }

        SUBCASE("wrong stacked expert tensor ne shape") {
            const fs::path p = base / "bad_ne.gguf";
            GgufWriter w;
            add_arch_metadata(w, {.layers = 1, .experts = 2, .hidden = 64, .intermediate = 32});
            w.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {64, 32, 2});
            w.add_tensor("blk.0.ffn_up_exps.weight", Type::MXFP4, {64, 32, 2});
            w.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {64, 32, 2});
            w.write(p);
            check_load_error([&] { GgufSet{p}; }, "blk.0.ffn_down_exps.weight");
        }

        SUBCASE("engram_tables rejects uint64 overflow in ple.head_vocab_sizes and uint32 > INT_MAX in layer_ids") {
            const auto write_ple = [&](const fs::path& p,
                                       const std::vector<std::uint32_t>& layer_ids,
                                       const std::vector<std::uint64_t>& head_vocab) {
                GgufWriter w;
                add_arch_metadata(w, {.layers = 1, .experts = 2, .hidden = 64, .intermediate = 64});
                w.add_array_u32("deepseek41.ple.layers", layer_ids);
                w.add_array_u64("deepseek41.ple.head_vocab_sizes", head_vocab);
                w.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {64, 64, 2});
                w.add_tensor("blk.0.ffn_up_exps.weight", Type::MXFP4, {64, 64, 2});
                w.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {64, 64, 2});
                w.add_tensor("per_layer_token_embd.weight", Type::Q6_K, {256, 10});
                w.write(p);
            };

            // Individual table sum wraps modulo 2^64 to 4, so rows[0] + rows[1] == 10 == info.ne[1].
            const fs::path p_wrap_sum = base / "ple_wrap_sum.gguf";
            write_ple(p_wrap_sum, {1, 14}, {std::numeric_limits<std::uint64_t>::max() - 1, 6, 3, 3});
            const GgufSet s_wrap_sum(p_wrap_sum);
            check_load_error([&] { (void)s_wrap_sum.engram_tables(); }, "overflow");

            // Total rows[0] + rows[1] wraps modulo 2^64 to 10 == info.ne[1].
            const fs::path p_wrap_total = base / "ple_wrap_total.gguf";
            const std::uint64_t half_wrap = (std::uint64_t{1} << 63) + 5;
            write_ple(p_wrap_total, {1, 14}, {half_wrap, half_wrap});
            const GgufSet s_wrap_total(p_wrap_total);
            check_load_error([&] { (void)s_wrap_total.engram_tables(); }, "per_layer_token_embd.weight");

            // UINT32 layer ID exceeding INT_MAX must throw LoadError rather than narrowing to negative int.
            const fs::path p_narrow = base / "ple_u32_narrow.gguf";
            write_ple(p_narrow, {0x80000000U, 14}, {4, 6});
            const GgufSet s_narrow(p_narrow);
            check_load_error([&] { (void)s_narrow.engram_tables(); }, "INT_MAX");
        }
    }

    TEST_CASE("gguf_set: validate_overlay passes with mixed quant types and rejects dimension mismatches") {
        const TempDir dir;
        const MiniModelSpec main_spec{
            .layers = 2,
            .experts = 3,
            .hidden = 256,
            .intermediate = 256,
            .gate_type = Type::MXFP4,
            .up_type = Type::MXFP4,
            .down_type = Type::MXFP4,
        };
        const GgufSet main_set(write_single(dir.root() / "main.gguf", main_spec));

        const MiniModelSpec ok_spec{
            .layers = 2,
            .experts = 3,
            .hidden = 256,
            .intermediate = 256,
            .gate_type = Type::IQ2_XS,
            .up_type = Type::Q4_K,
            .down_type = Type::Q8_0,
            .alignment = 32,
            .emit_alignment = false,
        };
        const GgufSet ok_overlay(write_single(dir.root() / "ok_overlay.gguf", ok_spec));
        CHECK_NOTHROW(ok_overlay.validate_overlay(main_set));

        MiniModelSpec bad_layers = ok_spec;
        bad_layers.layers = 1;
        const GgufSet bad_layers_set(write_single(dir.root() / "bad_layers.gguf", bad_layers));
        check_load_error([&] { bad_layers_set.validate_overlay(main_set); }, "block_count");

        MiniModelSpec bad_experts = ok_spec;
        bad_experts.experts = 4;
        const GgufSet bad_experts_set(write_single(dir.root() / "bad_experts.gguf", bad_experts));
        check_load_error([&] { bad_experts_set.validate_overlay(main_set); }, "expert_count");

        MiniModelSpec bad_hidden = ok_spec;
        bad_hidden.hidden = 512;
        const GgufSet bad_hidden_set(write_single(dir.root() / "bad_hidden.gguf", bad_hidden));
        check_load_error([&] { bad_hidden_set.validate_overlay(main_set); }, "embedding_length");

        MiniModelSpec bad_inter = ok_spec;
        bad_inter.intermediate = 512;
        const GgufSet bad_inter_set(write_single(dir.root() / "bad_inter.gguf", bad_inter));
        check_load_error([&] { bad_inter_set.validate_overlay(main_set); }, "expert_feed_forward_length");
    }
}
