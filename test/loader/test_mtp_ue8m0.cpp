// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "amiom/loader/error.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/loader/mtp.hpp"
#include "amiom/loader/ue8m0.hpp"
#include "gguf_writer.hpp"
#include "temp_dir.hpp"

using amiom::GgufSet;
using amiom::LoadError;
using amiom::Matrix;
using amiom::gguf::Reader;
using amiom::gguf::Type;
using amiom::test::GgufWriter;
using amiom::test::TempDir;

namespace {

void write_minimal_backbone(GgufWriter& w, std::uint32_t layers = 2) {
    w.set_alignment(4096);
    w.add_string("general.architecture", "deepseek41");
    w.add_u32("deepseek41.block_count", layers);
    w.add_u32("deepseek41.expert_count", 2);
    w.add_u32("deepseek41.embedding_length", 64);
    w.add_u32("deepseek41.expert_feed_forward_length", 64);
    for (std::uint32_t l = 0; l < layers; ++l) {
        const auto pfx = "blk." + std::to_string(l) + ".";
        w.add_tensor(pfx + "ffn_gate_exps.weight", Type::MXFP4, {64, 64, 2});
        w.add_tensor(pfx + "ffn_up_exps.weight", Type::MXFP4, {64, 64, 2});
        w.add_tensor(pfx + "ffn_down_exps.weight", Type::MXFP4, {64, 64, 2});
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("mtp: detects embedded 3-stage mtp.0..2 metadata in synthetic portable GGUF") {
        const TempDir dir;
        const auto path = dir.root() / "embedded-mtp.gguf";
        GgufWriter w;
        write_minimal_backbone(w, 2);
        w.add_u32("deepseek41.dspark.block_size", 5);
        w.add_u32("deepseek41.dspark.noise_token_id", 128799);
        w.add_u32("deepseek41.dspark.markov_rank", 256);
        w.add_u32("deepseek41.dspark.expert_count", 128);
        w.add_u32("deepseek41.dspark.expert_used_count", 3);
        w.add_array_i32("deepseek41.dspark.target_layers", std::vector<std::int32_t>{37, 38, 39});
        for (int s = 0; s < 3; ++s) {
            const auto pfx = "mtp." + std::to_string(s) + ".";
            w.add_tensor(pfx + "ffn_gate_exps.weight", Type::MXFP4, {64, 32, 4});
            w.add_tensor(pfx + "ffn_up_exps.weight", Type::MXFP4, {64, 32, 4});
            w.add_tensor(pfx + "ffn_down_exps.weight", Type::MXFP4, {32, 64, 4});
            w.add_tensor(pfx + "attn_norm.weight", Type::F32, {64});
        }
        w.add_tensor("mtp.enc.output_norm.weight", Type::F32, {64});
        w.add_tensor("mtp.fc.weight", Type::BF16, {192, 64});
        w.add_tensor("mtp.conf_proj.weight", Type::F32, {64, 1});
        w.add_tensor("mtp.markov_w1.weight", Type::BF16, {32, 64});
        w.add_tensor("mtp.markov_w2.weight", Type::BF16, {32, 64});
        w.add_tensor("mtp.output_norm.weight", Type::F32, {64});
        w.write(path);

        const GgufSet set(path);
        const auto mtp = amiom::inspect_mtp(set);
        CHECK(mtp.present);
        CHECK_FALSE(mtp.standalone);
        CHECK(mtp.num_stages == 3);
        CHECK(mtp.block_size == 5);
        CHECK(mtp.noise_token_id == 128799);
        CHECK(mtp.markov_rank == 256);
        CHECK(mtp.target_layer_ids == std::vector<int>{37, 38, 39});
        CHECK(mtp.has_enc_output_norm);
        CHECK(mtp.has_fc);
        CHECK(mtp.has_confidence_head);
        CHECK(mtp.has_markov_w1);
        CHECK(mtp.has_markov_w2);
        CHECK(mtp.has_output_norm);
        REQUIRE(mtp.stages.size() == 3);
        for (std::uint32_t s = 0; s < 3; ++s) {
            CHECK(mtp.stages[s].stage == s);
            CHECK(mtp.stages[s].tensor_prefix == "mtp." + std::to_string(s) + ".");
            CHECK(mtp.stages[s].expert_count == 4);
            CHECK(mtp.stages[s].expert_used_count == 3);
            CHECK(mtp.stages[s].gate_type == Type::MXFP4);
            CHECK(mtp.stages[s].up_type == Type::MXFP4);
            CHECK(mtp.stages[s].down_type == Type::MXFP4);
            CHECK(mtp.stages[s].tensor_count == 4);
        }
    }

    TEST_CASE("mtp: detects standalone dflash --drafter GGUF without 40 backbone layers") {
        const TempDir dir;
        const auto path = dir.root() / "dspark-standalone.gguf";
        GgufWriter w;
        w.add_string("general.architecture", "dflash");
        w.add_u32("dflash.block_count", 3);
        w.add_u32("dflash.block_size", 5);
        w.add_u32("dflash.expert_count", 128);
        w.add_u32("dflash.expert_used_count", 3);
        w.add_u32("tokenizer.ggml.mask_token_id", 128799);
        w.add_array_i32("dflash.target_layers", std::vector<std::int32_t>{37, 38, 39});
        for (int s = 0; s < 3; ++s) {
            const auto pfx = "blk." + std::to_string(s) + ".";
            w.add_tensor(pfx + "ffn_gate_exps.weight", Type::MXFP4, {64, 32, 128});
            w.add_tensor(pfx + "ffn_up_exps.weight", Type::MXFP4, {64, 32, 128});
            w.add_tensor(pfx + "ffn_down_exps.weight", Type::MXFP4, {32, 64, 128});
        }
        w.add_tensor("enc.output_norm.weight", Type::F32, {64});
        w.add_tensor("fc.weight", Type::BF16, {192, 64});
        w.add_tensor("conf_proj.weight", Type::F32, {64, 1});
        w.add_tensor("markov_w1.weight", Type::BF16, {256, 32});
        w.add_tensor("markov_w2.weight", Type::BF16, {256, 32});
        w.add_tensor("output_norm.weight", Type::F32, {64});
        w.write(path);

        const Reader reader(path);
        const auto mtp = amiom::inspect_mtp(reader);
        CHECK(mtp.present);
        CHECK(mtp.standalone);
        CHECK(mtp.num_stages == 3);
        CHECK(mtp.block_size == 5);
        CHECK(mtp.noise_token_id == 128799);
        CHECK(mtp.markov_rank == 256);
        CHECK(mtp.target_layer_ids == std::vector<int>{37, 38, 39});
        CHECK(mtp.has_enc_output_norm);
        CHECK(mtp.has_fc);
        CHECK(mtp.has_confidence_head);
        CHECK(mtp.has_markov_w1);
        CHECK(mtp.has_markov_w2);
        CHECK(mtp.has_output_norm);
        REQUIRE(mtp.stages.size() == 3);
        CHECK(mtp.stages[0].expert_count == 128);
        CHECK(mtp.stages[0].gate_type == Type::MXFP4);
    }

    TEST_CASE("mtp: returns present == false when MTP stage tensors are absent even if dspark KVs exist") {
        const TempDir dir;
        const auto path = dir.root() / "backbone-only.gguf";
        GgufWriter w;
        write_minimal_backbone(w, 2);
        w.add_array_u32("deepseek41.dspark.target_layers", std::vector<std::uint32_t>{37, 38, 39});
        w.write(path);

        const GgufSet set(path);
        const auto mtp = amiom::inspect_mtp(set);
        CHECK_FALSE(mtp.present);
        CHECK(mtp.num_stages == 0);
        CHECK(mtp.stages.empty());
        CHECK(mtp.target_layer_ids == std::vector<int>{37, 38, 39});
    }

    TEST_CASE("mtp: detects embedded blk.<base+s>.* fallback stages stored after deepseek41.block_count") {
        const TempDir dir;
        const auto path = dir.root() / "embedded-blk-fallback.gguf";
        GgufWriter w;
        write_minimal_backbone(w, 2);  // backbone layers blk.0.*, blk.1.*
        w.add_u32("deepseek41.dspark.expert_used_count", 3);
        w.add_array_i32("deepseek41.dspark.target_layers", std::vector<std::int32_t>{37, 38, 39});
        for (int s = 0; s < 3; ++s) {
            const auto pfx = "blk." + std::to_string(2 + s) + ".";
            w.add_tensor(pfx + "ffn_gate_exps.weight", Type::MXFP4, {64, 32, 4});
            w.add_tensor(pfx + "ffn_up_exps.weight", Type::MXFP4, {64, 32, 4});
            w.add_tensor(pfx + "ffn_down_exps.weight", Type::MXFP4, {32, 64, 4});
        }
        w.write(path);

        const GgufSet set(path);
        const auto mtp = amiom::inspect_mtp(set);
        CHECK(mtp.present);
        CHECK_FALSE(mtp.standalone);
        CHECK(mtp.num_stages == 3);
        CHECK(mtp.target_layer_ids == std::vector<int>{37, 38, 39});
        REQUIRE(mtp.stages.size() == 3);
        for (std::uint32_t s = 0; s < 3; ++s) {
            CHECK(mtp.stages[s].stage == s);
            CHECK(mtp.stages[s].tensor_prefix == "blk." + std::to_string(2 + s) + ".");
            CHECK(mtp.stages[s].expert_count == 4);
            CHECK(mtp.stages[s].expert_used_count == 3);
            CHECK(mtp.stages[s].gate_type == Type::MXFP4);
            CHECK(mtp.stages[s].up_type == Type::MXFP4);
            CHECK(mtp.stages[s].down_type == Type::MXFP4);
            CHECK(mtp.stages[s].tensor_count == 3);
        }
    }

    TEST_CASE("ue8m0: scan_ue8m0_scales, scan_mxfp4_blocks_ue8m0, and scan_engram_rows_ue8m0") {
        const std::vector<std::uint8_t> ok_scales{0, 127, 200, amiom::kMaxSafeUe8m0};
        const auto ok_res = amiom::scan_ue8m0_scales(ok_scales);
        CHECK(ok_res.ok());
        CHECK(ok_res.total_scales == 4);
        CHECK(ok_res.violations == 0);
        CHECK(ok_res.nan_count == 0);
        CHECK(ok_res.max_scale == 246);

        const std::vector<std::uint8_t> bad_scales{120, 247, 130, 255};
        const auto bad_res = amiom::scan_ue8m0_scales(bad_scales);
        CHECK_FALSE(bad_res.ok());
        CHECK(bad_res.total_scales == 4);
        CHECK(bad_res.violations == 2);
        CHECK(bad_res.nan_count == 1);
        CHECK(bad_res.max_scale == 255);
        CHECK(bad_res.first_bad_index == 1);
        CHECK(bad_res.first_bad_scale == 247);

        // MXFP4 blocks: 17 B each, byte 0 is the scale.
        std::vector<std::byte> mxfp4(
            std::size_t{3} * 17, std::byte{0xFF});  // nibbles 0xFF must not trigger scale violations
        mxfp4[0] = std::byte{127};
        mxfp4[17] = std::byte{246};
        mxfp4[34] = std::byte{100};
        CHECK(amiom::scan_mxfp4_blocks_ue8m0(mxfp4).ok());
        mxfp4[34] = std::byte{247};
        const auto mxfp4_bad = amiom::scan_mxfp4_blocks_ue8m0(mxfp4);
        CHECK_FALSE(mxfp4_bad.ok());
        CHECK(mxfp4_bad.first_bad_index == 2);
        CHECK(mxfp4_bad.first_bad_scale == 247);
        CHECK_THROWS_AS((void)amiom::scan_mxfp4_blocks_ue8m0(std::span(mxfp4).first(18)), std::invalid_argument);

        // Native Engram rows: 264 B each, bytes 256..263 are the 8 scales.
        std::vector<std::byte> engram(std::size_t{2} * 264, std::byte{0xFF});
        for (std::size_t r = 0; r < 2; ++r) {
            for (std::size_t k = 0; k < 8; ++k) {
                engram[r * 264 + 256 + k] = std::byte{246};
            }
        }
        CHECK(amiom::scan_engram_rows_ue8m0(engram).ok());
        engram[264 + 256 + 5] = std::byte{255};
        const auto eng_bad = amiom::scan_engram_rows_ue8m0(engram);
        CHECK_FALSE(eng_bad.ok());
        CHECK(eng_bad.total_scales == 16);
        CHECK(eng_bad.violations == 1);
        CHECK(eng_bad.nan_count == 1);
        CHECK(eng_bad.first_bad_index == 13);
        CHECK(eng_bad.first_bad_scale == 255);
        CHECK_THROWS_AS((void)amiom::scan_engram_rows_ue8m0(std::span(engram).first(100)), std::invalid_argument);
    }

    TEST_CASE("ue8m0: validate_mxfp4_tensor_ue8m0 passes <= 246 and throws LoadError on 247 or 255") {
        const TempDir dir;
        const auto path = dir.root() / "ue8m0-tensor.gguf";
        // 1 layer, 2 experts, hidden=64, inter=32 => gate slice = 32 * (64/32 * 17) = 1088 B per expert.
        constexpr std::size_t kSliceBytes = std::size_t{32} * 2 * 17;
        std::vector<std::byte> gate_payload(2 * kSliceBytes, std::byte{0});
        // Expert 0: all scales 246 (safe).
        for (std::size_t b = 0; b < kSliceBytes / 17; ++b) {
            gate_payload[b * 17] = std::byte{246};
        }
        // Expert 1: block 3 has scale 247 (violation).
        for (std::size_t b = 0; b < kSliceBytes / 17; ++b) {
            gate_payload[kSliceBytes + b * 17] = std::byte{127};
        }
        gate_payload[kSliceBytes + std::size_t{3} * 17] = std::byte{247};

        GgufWriter w;
        w.set_alignment(4096);
        w.add_string("general.architecture", "deepseek41");
        w.add_u32("deepseek41.block_count", 1);
        w.add_u32("deepseek41.expert_count", 2);
        w.add_u32("deepseek41.embedding_length", 64);
        w.add_u32("deepseek41.expert_feed_forward_length", 32);
        w.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {64, 32, 2}, gate_payload);
        w.add_tensor("blk.0.ffn_up_exps.weight", Type::Q8_0, {64, 32, 2});
        w.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {32, 64, 2});
        w.write(path);

        const GgufSet set(path);
        const auto ok = amiom::validate_mxfp4_tensor_ue8m0(set, 0, Matrix::gate, 0);
        CHECK(ok.ok());
        CHECK(ok.max_scale == 246);
        CHECK_THROWS_AS(amiom::validate_mxfp4_tensor_ue8m0(set, 0, Matrix::gate, 1), LoadError);
        // Non-MXFP4 tensor rejected.
        CHECK_THROWS_AS(amiom::validate_mxfp4_tensor_ue8m0(set, 0, Matrix::up, 0), LoadError);
    }
}
