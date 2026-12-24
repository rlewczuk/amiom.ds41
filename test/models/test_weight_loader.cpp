// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/device.hpp"
#include "amiom/loader/error.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/loader/ue8m0.hpp"
#include "amiom/model/weights.hpp"
#include "gguf_writer.hpp"
#include "models/deepseek/fp8_repack.hpp"
#include "models/deepseek/weights.hpp"
#include "temp_dir.hpp"

using amiom::Device;
using amiom::model::DenseMatrixWeight;
using amiom::model::ExpertSlotTable;
using amiom::model::WeightLoadConfig;

namespace {

// Aligned dummy storage to form distinct, non-null Device* addresses without opening a GPU.
struct DummyDeviceSlots {
    alignas(Device) std::array<std::byte, sizeof(Device)> s0{};
    alignas(Device) std::array<std::byte, sizeof(Device)> s1{};
    alignas(Device) std::array<std::byte, sizeof(Device)> s2{};
    alignas(Device) std::array<std::byte, sizeof(Device)> s3{};

    Device* ptr(int idx) noexcept {
        switch (idx) {
            case 0: return reinterpret_cast<Device*>(s0.data());
            case 1: return reinterpret_cast<Device*>(s1.data());
            case 2: return reinterpret_cast<Device*>(s2.data());
            default: return reinterpret_cast<Device*>(s3.data());
        }
    }
};

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("WeightLoadConfig rejects unsupported world_size, count mismatch, null, and duplicate devices") {
        DummyDeviceSlots slots;
        Device* d0 = slots.ptr(0);
        Device* d1 = slots.ptr(1);
        Device* d2 = slots.ptr(2);
        Device* d3 = slots.ptr(3);

        // Valid configurations (world_size 1 and 4)
        CHECK_NOTHROW(amiom::model::detail::validate_weight_load_config({&d0, 1}, WeightLoadConfig{.world_size = 1}));
        std::array<Device*, 4> four{d0, d1, d2, d3};
        CHECK_NOTHROW(amiom::model::detail::validate_weight_load_config(four, WeightLoadConfig{.world_size = 4}));

        // Unsupported world_size values (0, -1, 2, 3, 8)
        CHECK_THROWS_AS(
            amiom::model::detail::validate_weight_load_config({}, WeightLoadConfig{.world_size = 0}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            amiom::model::detail::validate_weight_load_config({}, WeightLoadConfig{.world_size = -1}),
            std::invalid_argument);
        std::array<Device*, 2> two{d0, d1};
        CHECK_THROWS_AS(
            amiom::model::detail::validate_weight_load_config(two, WeightLoadConfig{.world_size = 2}),
            std::invalid_argument);
        std::array<Device*, 3> three{d0, d1, d2};
        CHECK_THROWS_AS(
            amiom::model::detail::validate_weight_load_config(three, WeightLoadConfig{.world_size = 3}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            amiom::model::detail::validate_weight_load_config(four, WeightLoadConfig{.world_size = 8}),
            std::invalid_argument);

        // Device count mismatch
        CHECK_THROWS_AS(
            amiom::model::detail::validate_weight_load_config({}, WeightLoadConfig{.world_size = 1}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            amiom::model::detail::validate_weight_load_config(four, WeightLoadConfig{.world_size = 1}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            amiom::model::detail::validate_weight_load_config({&d0, 1}, WeightLoadConfig{.world_size = 4}),
            std::invalid_argument);

        // Null Device*
        Device* null_dev = nullptr;
        CHECK_THROWS_AS(
            amiom::model::detail::validate_weight_load_config({&null_dev, 1}, WeightLoadConfig{.world_size = 1}),
            std::invalid_argument);
        std::array<Device*, 4> with_null{d0, d1, nullptr, d3};
        CHECK_THROWS_AS(
            amiom::model::detail::validate_weight_load_config(with_null, WeightLoadConfig{.world_size = 4}),
            std::invalid_argument);

        // Duplicate Device*
        std::array<Device*, 4> dup_dev{d0, d1, d0, d3};
        CHECK_THROWS_AS(
            amiom::model::detail::validate_weight_load_config(dup_dev, WeightLoadConfig{.world_size = 4}),
            std::invalid_argument);
    }

    TEST_CASE("DenseMatrixWeight default state and ExpertSlotTable bounds checking") {
        DenseMatrixWeight w;
        CHECK(w.empty());
        CHECK(w.device() == nullptr);
        CHECK(w.byte_size() == 0);

        ExpertSlotTable table;
        CHECK_THROWS_AS((void)table.lookup(0, 0), std::out_of_range);
        CHECK_THROWS_AS((void)table.resident_bytes(0), std::out_of_range);
    }

    TEST_CASE("fp8_repack losslessly round-trips exact 32x32 E4M3 x UE8M0 tiles including -0/+0 and edge scales") {
        // Independent OCP E4M3FN and UE8M0 forward decoders for test oracle.
        auto ref_e4m3 = [](std::uint8_t c) -> float {
            if ((c & 0x7Fu) == 0x7Fu) {
                return std::numeric_limits<float>::quiet_NaN();
            }
            const int sign = (c & 0x80u) != 0u ? -1 : 1;
            const int exp = static_cast<int>((c >> 3) & 0x0Fu);
            const int mant = static_cast<int>(c & 0x07u);
            const float mag = (exp == 0) ? std::ldexp(static_cast<float>(mant), -9)
                                         : std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
            return sign < 0 ? -mag : mag;
        };
        auto ref_ue8m0 = [](std::uint8_t s) -> float { return std::ldexp(1.0f, static_cast<int>(s) - 127); };
        auto bf16_eq_zero = [](std::uint16_t a, std::uint16_t b) -> bool {
            if (a == b) {
                return true;
            }
            return ((a & 0x7FFFu) == 0u) && ((b & 0x7FFFu) == 0u);
        };

        // Non-multiple-of-32 N = 50, K = 64 -> 2x2 tiles with varied scales: 0, 127, 246, and all-zero tile.
        constexpr std::size_t kN = 50;
        constexpr std::size_t kK = 64;
        constexpr std::array<std::uint8_t, 4> kTileScales{0, 127, 246, 127};
        std::vector<std::uint16_t> src(kN * kK, 0u);
        for (std::size_t r = 0; r < kN; ++r) {
            for (std::size_t c = 0; c < kK; ++c) {
                const std::size_t tile = (r / 32) * 2 + (c / 32);
                if (tile == 3) {
                    // Mix +0.0 and -0.0 in the all-zero tile.
                    src[r * kK + c] = ((r + c) % 2 == 0) ? 0x0000u : 0x8000u;
                    continue;
                }
                // Cycle through all valid non-NaN E4M3 codes (0..126 and 128..254).
                const std::uint8_t mag_code = static_cast<std::uint8_t>((r * 37 + c * 13) % 127);
                const std::uint8_t code = static_cast<std::uint8_t>((((r ^ c) & 1u) << 7) | mag_code);
                const float val = ref_e4m3(code) * ref_ue8m0(kTileScales[tile]);
                src[r * kK + c] = amiom::BFloat16::from_float_rne(val).bits;
            }
        }

        const auto res = amiom::model::detail::repack_bf16_to_fp8(src, kN, kK, 1);
        REQUIRE(res.exact);
        CHECK(res.n == kN);
        CHECK(res.k == kK);
        CHECK(res.scale_rows == 2);
        CHECK(res.scale_cols == 2);
        REQUIRE(res.codes.size() == kN * kK);
        REQUIRE(res.scales.size() == 4);
        for (std::uint8_t s : res.scales) {
            CHECK(s <= amiom::kMaxSafeUe8m0);
        }
        for (std::size_t r = 0; r < kN; ++r) {
            for (std::size_t c = 0; c < kK; ++c) {
                const std::size_t tile = (r / 32) * 2 + (c / 32);
                const float recon = ref_e4m3(res.codes[r * kK + c]) * ref_ue8m0(res.scales[tile]);
                const std::uint16_t recon_bf16 = amiom::BFloat16::from_float_rne(recon).bits;
                CHECK(bf16_eq_zero(recon_bf16, src[r * kK + c]));
            }
        }
    }

    TEST_CASE("fp8_repack falls back cleanly on non-exact, UE8M0 > 246, NaN/Inf, bad K, and wide range") {
        constexpr std::size_t kTileElems = std::size_t{32} * std::size_t{32};
        // 1. Non-exact mantissa (1 + 1/128 needs 7 mantissa bits)
        std::vector<std::uint16_t> non_exact(kTileElems, amiom::BFloat16::from_float_rne(1.0f).bits);
        non_exact[7] = amiom::BFloat16::from_float_rne(1.0f + 1.0f / 128.0f).bits;
        const auto r_non_exact = amiom::model::detail::repack_bf16_to_fp8(non_exact, 32, 32, 1);
        CHECK_FALSE(r_non_exact.exact);
        CHECK(r_non_exact.codes.empty());
        CHECK(r_non_exact.scales.empty());

        // 2. Requires UE8M0 = 247 > kMaxSafeUe8m0 (246): 448 * 2^(247-127) = 448 * 2^120
        std::vector<std::uint16_t> huge(kTileElems, 0u);
        huge[0] = amiom::BFloat16::from_float_rne(std::ldexp(448.0f, 247 - 127)).bits;
        CHECK_FALSE(amiom::model::detail::repack_bf16_to_fp8(huge, 32, 32, 1).exact);

        // 3. NaN and Inf
        std::vector<std::uint16_t> with_nan(kTileElems, 0u);
        with_nan[0] = 0x7FC0u;
        CHECK_FALSE(amiom::model::detail::repack_bf16_to_fp8(with_nan, 32, 32, 1).exact);

        std::vector<std::uint16_t> with_inf(kTileElems, 0u);
        with_inf[0] = 0x7F80u;
        CHECK_FALSE(amiom::model::detail::repack_bf16_to_fp8(with_inf, 32, 32, 1).exact);

        // 4. K not divisible by 32
        std::vector<std::uint16_t> bad_k(std::size_t{32} * std::size_t{48}, 0u);
        CHECK_FALSE(amiom::model::detail::repack_bf16_to_fp8(bad_k, 32, 48, 1).exact);

        // 5. Dynamic range within one 32x32 tile exceeds E4M3 (448.0 and 2^-10 together)
        std::vector<std::uint16_t> wide(kTileElems, 0u);
        wide[0] = amiom::BFloat16::from_float_rne(448.0f).bits;
        wide[1] = amiom::BFloat16::from_float_rne(std::ldexp(1.0f, -10)).bits;
        CHECK_FALSE(amiom::model::detail::repack_bf16_to_fp8(wide, 32, 32, 1).exact);
    }

    TEST_CASE("fp8_repack multi-threaded path matches single-threaded output exactly") {
        constexpr std::size_t kN = 1024;
        constexpr std::size_t kK = 1024;
        std::vector<std::uint16_t> src(kN * kK, 0u);
        for (std::size_t r = 0; r < kN; ++r) {
            const float scale = std::ldexp(1.0f, static_cast<int>((r / 32) % 9) - 4);
            for (std::size_t c = 0; c < kK; ++c) {
                const int q = static_cast<int>((r + c) % 15) - 7;
                src[r * kK + c] = amiom::BFloat16::from_float_rne(static_cast<float>(q) * scale).bits;
            }
        }
        const auto single = amiom::model::detail::repack_bf16_to_fp8(src, kN, kK, 1);
        const auto multi = amiom::model::detail::repack_bf16_to_fp8(src, kN, kK, 4);
        REQUIRE(single.exact);
        REQUIRE(multi.exact);
        CHECK(multi.codes == single.codes);
        CHECK(multi.scales == single.scales);
    }

    TEST_CASE("TP4 sharding geometry matches DS4.1 locked dimensions for world_size 1 and 4") {
        amiom::model::ModelArgs args;
        args.vocab_size = 129280;
        args.dim = 5120;
        args.n_layers = 40;
        args.head_dim = 512;
        args.n_heads = 64;
        args.q_lora_rank = 1280;
        args.o_groups = 8;
        args.o_lora_rank = 1024;
        args.moe_inter_dim = 2304;
        args.n_routed_experts = 384;
        args.hc_mult = 4;

        const auto g4 = amiom::model::detail::compute_tp4_geometry(args, 4);
        CHECK(g4.world_size == 4);
        CHECK(g4.dim == 5120);
        CHECK(g4.n_heads_local == 16);
        CHECK(g4.wq_b_rows_local == 8192);
        CHECK(g4.attn_sink_local == 16);
        CHECK(g4.o_groups_local == 2);
        CHECK(g4.wo_a_group_in == 4096);
        CHECK(g4.o_lora_rank == 1024);
        CHECK(g4.wo_b_k_local == 2048);
        CHECK(g4.shared_inter_local == 576);
        CHECK(g4.vocab_local == 32320);

        const auto g1 = amiom::model::detail::compute_tp4_geometry(args, 1);
        CHECK(g1.world_size == 1);
        CHECK(g1.n_heads_local == 64);
        CHECK(g1.wq_b_rows_local == 32768);
        CHECK(g1.attn_sink_local == 64);
        CHECK(g1.o_groups_local == 8);
        CHECK(g1.wo_b_k_local == 8192);
        CHECK(g1.shared_inter_local == 2304);
        CHECK(g1.vocab_local == 129280);

        // Non-divisible vocab_size rejected for world_size=4
        auto bad_args = args;
        bad_args.vocab_size = 129281;
        CHECK_THROWS_AS((void)amiom::model::detail::compute_tp4_geometry(bad_args, 4), std::invalid_argument);
    }

    TEST_CASE("EP4 whole-expert slot planner enforces budgets, unique ownership, and Cold Expert fallback") {
        using amiom::DataType;
        using amiom::model::LayerExpertFormat;
        // 4 layers, 8 experts/layer, 4 ranks; heterogeneous per-layer expert byte sizes.
        std::vector<LayerExpertFormat> fmts{
            {{DataType::MXFP4, DataType::MXFP4, DataType::MXFP4}, {1000, 1000, 1000}},
            {{DataType::IQ3_XXS, DataType::IQ3_XXS, DataType::Q3_K}, {600, 600, 700}},
            {{DataType::IQ2_S, DataType::IQ2_XXS, DataType::IQ2_XS}, {500, 400, 450}},
            {{DataType::IQ3_S, DataType::MXFP4, DataType::Q3_K}, {700, 1000, 700}},
        };

        // 1. Tight budget: 4000 B/rank -> fits partial experts across all 4 layers, excess marked Cold (-1).
        const std::array<std::size_t, 4> budgets{4000, 4000, 4000, 4000};
        const auto tbl = amiom::model::detail::plan_expert_slots(4, 8, 4, fmts, budgets);
        CHECK(tbl.num_layers == 4);
        CHECK(tbl.num_experts == 8);
        CHECK(tbl.world_size == 4);

        int hot_count = 0;
        int cold_count = 0;
        for (int l = 0; l < 4; ++l) {
            int layer_hot = 0;
            for (int e = 0; e < 8; ++e) {
                const auto slot = tbl.lookup(l, e);
                if (slot.rank >= 0) {
                    REQUIRE(slot.rank < 4);
                    REQUIRE(slot.slot >= 0);
                    const auto& ids =
                        tbl.pools[static_cast<std::size_t>(slot.rank)][static_cast<std::size_t>(l)].expert_ids;
                    REQUIRE(static_cast<std::size_t>(slot.slot) < ids.size());
                    CHECK(ids[static_cast<std::size_t>(slot.slot)] == e);
                    ++hot_count;
                    ++layer_hot;
                } else {
                    CHECK(slot.rank == -1);
                    CHECK(slot.slot == -1);
                    ++cold_count;
                }
            }
            CHECK(layer_hot > 0);
        }
        CHECK(hot_count > 0);
        CHECK(cold_count > 0);
        for (int r = 0; r < 4; ++r) {
            CHECK(tbl.resident_bytes(r) <= budgets[static_cast<std::size_t>(r)]);
        }

        // 2. Zero budget -> all experts Cold
        const std::array<std::size_t, 4> zero_budgets{0, 0, 0, 0};
        const auto cold_tbl = amiom::model::detail::plan_expert_slots(4, 8, 4, fmts, zero_budgets);
        for (int r = 0; r < 4; ++r) {
            CHECK(cold_tbl.resident_bytes(r) == 0);
        }
        for (int l = 0; l < 4; ++l) {
            for (int e = 0; e < 8; ++e) {
                CHECK(cold_tbl.lookup(l, e).rank == -1);
            }
        }
    }

    TEST_CASE("slice_row_parallel_bytes slices BF16 and Q8_0 columns accurately across ranks") {
        // 3 rows x 64 cols of Q8_0 (2 blocks/row, 34 B/block -> 68 B/row).
        constexpr std::size_t kRows = 3;
        constexpr std::size_t kCols = 64;
        constexpr std::size_t kRowBytes = 68;
        std::vector<std::byte> full(kRows * kRowBytes);
        for (std::size_t i = 0; i < full.size(); ++i) {
            full[i] = static_cast<std::byte>((i * 29u + 7u) & 0xFFu);
        }
        const auto left =
            amiom::model::detail::slice_row_parallel_bytes(amiom::gguf::Type::Q8_0, full, kRows, kCols, 0, 32);
        const auto right =
            amiom::model::detail::slice_row_parallel_bytes(amiom::gguf::Type::Q8_0, full, kRows, kCols, 32, 32);
        REQUIRE(left.size() == kRows * 34);
        REQUIRE(right.size() == kRows * 34);
        for (std::size_t r = 0; r < kRows; ++r) {
            for (std::size_t b = 0; b < 34; ++b) {
                CHECK(left[r * 34 + b] == full[r * kRowBytes + b]);
                CHECK(right[r * 34 + b] == full[r * kRowBytes + 34 + b]);
            }
        }
        // Misaligned block slice rejected
        CHECK_THROWS_AS(
            (void)amiom::model::detail::slice_row_parallel_bytes(amiom::gguf::Type::Q8_0, full, kRows, kCols, 16, 32),
            std::invalid_argument);
    }

    TEST_CASE("TokenEmbedding::gather_bf16 works on BF16 and Q6_K host fixtures and rejects OOB token IDs") {
        // 1. BF16 fixture: vocab=4, dim=8
        constexpr std::int32_t kVocab = 4;
        constexpr std::size_t kDim = 8;
        std::vector<std::uint16_t> bf16_table(static_cast<std::size_t>(kVocab) * kDim);
        for (std::size_t i = 0; i < bf16_table.size(); ++i) {
            bf16_table[i] = amiom::BFloat16::from_float_rne(static_cast<float>(i) * 0.25f - 2.0f).bits;
        }
        std::vector<std::byte> bf16_bytes(bf16_table.size() * sizeof(std::uint16_t));
        std::memcpy(bf16_bytes.data(), bf16_table.data(), bf16_bytes.size());

        const auto emb_bf16 = amiom::model::TokenEmbedding::from_raw(amiom::gguf::Type::BF16, kVocab, kDim, bf16_bytes);
        CHECK(emb_bf16.vocab_size() == kVocab);
        CHECK(emb_bf16.dim() == kDim);

        const std::array<std::int32_t, 3> ids{3, 0, 2};
        std::vector<std::uint16_t> out(ids.size() * kDim, 0u);
        emb_bf16.gather_bf16(ids, out);
        for (std::size_t row = 0; row < ids.size(); ++row) {
            const auto tid = static_cast<std::size_t>(ids[row]);
            for (std::size_t c = 0; c < kDim; ++c) {
                CHECK(out[row * kDim + c] == bf16_table[tid * kDim + c]);
            }
        }

        // OOB token IDs throw std::out_of_range
        const std::array<std::int32_t, 1> neg_id{-1};
        const std::array<std::int32_t, 1> high_id{kVocab};
        std::vector<std::uint16_t> one_row(kDim, 0u);
        CHECK_THROWS_AS(emb_bf16.gather_bf16(neg_id, one_row), std::out_of_range);
        CHECK_THROWS_AS(emb_bf16.gather_bf16(high_id, one_row), std::out_of_range);

        // 2. Q6_K fixture: vocab=2, dim=512 (2 super-blocks/row, 210 B/block -> 420 B/row).
        // Construct exact known Q6_K super-blocks: d = 0.5 (fp16 0x3800), sc[j] = 2 (row 0) / -3 (row 1),
        // q = 35 - 32 = +3 (ql low nibble = 3, qh = 0 -> q1 = 3 - 32 = -29; set ql low=3, qh=0b10 -> 35-32=+3).
        constexpr std::int32_t kQ6Vocab = 2;
        constexpr std::size_t kQ6Dim = 512;
        constexpr std::size_t kQ6BlockBytes = 210;
        std::vector<std::byte> q6_raw(static_cast<std::size_t>(kQ6Vocab) * 2 * kQ6BlockBytes, std::byte{0});
        auto fill_q6_block = [](std::byte* blk, std::int8_t scale, std::uint8_t q6_val, std::uint16_t d_fp16) {
            // Set all 256 elements to identical 6-bit value q6_val (0..63 -> signed q6_val - 32).
            const std::uint8_t lo = static_cast<std::uint8_t>(q6_val & 0x0Fu);
            const std::uint8_t hi = static_cast<std::uint8_t>((q6_val >> 4) & 0x03u);
            const std::uint8_t ql_byte = static_cast<std::uint8_t>(lo | (lo << 4));
            const std::uint8_t qh_byte = static_cast<std::uint8_t>(hi | (hi << 2) | (hi << 4) | (hi << 6));
            std::memset(blk, ql_byte, 128);
            std::memset(blk + 128, qh_byte, 64);
            std::memset(blk + 192, static_cast<unsigned char>(scale), 16);
            std::memcpy(blk + 208, &d_fp16, sizeof(d_fp16));
        };
        // fp16 0.5 = 0x3800; row 0 block 0: 0.5 * 2 * (35-32) = +3.0; row 0 block 1: 0.5 * 4 * (33-32) = +2.0
        // row 1 block 0: 0.5 * (-3) * (34-32) = -3.0; row 1 block 1: 0.5 * 1 * (30-32) = -1.0
        fill_q6_block(q6_raw.data() + 0 * kQ6BlockBytes, 2, 35, 0x3800u);
        fill_q6_block(q6_raw.data() + 1 * kQ6BlockBytes, 4, 33, 0x3800u);
        fill_q6_block(q6_raw.data() + 2 * kQ6BlockBytes, -3, 34, 0x3800u);
        fill_q6_block(q6_raw.data() + 3 * kQ6BlockBytes, 1, 30, 0x3800u);

        const auto emb_q6 = amiom::model::TokenEmbedding::from_raw(amiom::gguf::Type::Q6_K, kQ6Vocab, kQ6Dim, q6_raw);
        const std::array<std::int32_t, 2> q6_ids{1, 0};
        std::vector<std::uint16_t> q6_out(q6_ids.size() * kQ6Dim, 0u);
        emb_q6.gather_bf16(q6_ids, q6_out);
        for (std::size_t c = 0; c < 256; ++c) {
            CHECK(amiom::BFloat16{q6_out[c]}.to_float() == doctest::Approx(-3.0f));
            CHECK(amiom::BFloat16{q6_out[256 + c]}.to_float() == doctest::Approx(-1.0f));
            CHECK(amiom::BFloat16{q6_out[kQ6Dim + c]}.to_float() == doctest::Approx(3.0f));
            CHECK(amiom::BFloat16{q6_out[kQ6Dim + 256 + c]}.to_float() == doctest::Approx(2.0f));
        }
    }
}

namespace {

using amiom::gguf::Type;
using amiom::test::GgufWriter;
using amiom::test::TempDir;

// Builds a compact DS4.1-shaped synthetic GGUF (3 layers, dim=256, inter=256, 4 experts, ~2-3.5 MiB)
// suitable for fast single-GPU device tests within the <= 8 MiB disk-write budget.
struct SyntheticModelSpec {
    bool unsloth_style = false;            // Q8_0/Q6_K dense, engram_kv/engram_gate, 7 expert quants
    bool embed_engram = true;              // include engram_embed / per_layer_token_embd in main file
    bool non_exact_wq_b = false;           // inject non-exact BF16 in blk.0.attn_q_b to trigger FP8 fallback
    bool corrupt_mxfp4_scale = false;      // set UE8M0 = 247 on blk.0 gate expert 0
    bool unsupported_quant = false;        // use Q4_0 (no GPU kernel) on blk.0 shared gate
    bool split_omit_engram_shard = false;  // mark split.count=2, split.no=0 without shard 2
};

std::vector<std::byte> make_exact_bf16_payload(std::size_t elems, float value = 0.5f) {
    std::vector<std::byte> buf(elems * 2u);
    const std::uint16_t bits = amiom::BFloat16::from_float_rne(value).bits;
    for (std::size_t i = 0; i < elems; ++i) {
        std::memcpy(buf.data() + i * 2u, &bits, 2u);
    }
    return buf;
}

std::vector<std::byte> make_f32_payload(std::size_t elems, float value = 1.0f) {
    std::vector<std::byte> buf(elems * 4u);
    for (std::size_t i = 0; i < elems; ++i) {
        std::memcpy(buf.data() + i * 4u, &value, 4u);
    }
    return buf;
}

std::vector<std::byte> make_q8_0_payload(std::size_t elems, std::uint16_t d_fp16, std::int8_t q_val) {
    const std::size_t n_blocks = elems / 32u;
    std::vector<std::byte> buf(n_blocks * 34u, std::byte{0});
    for (std::size_t b = 0; b < n_blocks; ++b) {
        std::byte* blk = buf.data() + b * 34u;
        std::memcpy(blk, &d_fp16, 2u);
        std::memset(blk + 2u, static_cast<unsigned char>(q_val), 32u);
    }
    return buf;
}

std::vector<std::byte> make_mxfp4_payload(std::size_t elems, std::uint8_t ue8m0_scale = 127u) {
    const std::size_t n_blocks = elems / 32u;
    std::vector<std::byte> buf(n_blocks * 17u, std::byte{0});
    for (std::size_t b = 0; b < n_blocks; ++b) {
        buf[b * 17u] = static_cast<std::byte>(ue8m0_scale);
        buf[b * 17u + 1u] = static_cast<std::byte>(0x21u);
    }
    return buf;
}

std::filesystem::path write_synthetic_engram_gguf(const std::filesystem::path& path, bool native_fp8) {
    GgufWriter w;
    w.add_string("general.architecture", "deepseek41");
    w.add_string("general.type", "engram");
    const std::array<std::int32_t, 2> engram_layers{1, 2};
    const std::array<std::int32_t, 2> engram_rows{8, 8};
    w.add_array_i32("deepseek41.engram.layer_ids", engram_layers);
    w.add_array_i32("deepseek41.engram.num_embeddings", engram_rows);
    if (native_fp8) {
        w.add_tensor(
            "blk.1.engram_embed.weight",
            Type::I8,
            {264, 8},
            std::vector<std::byte>(std::size_t{264} * 8u, std::byte{0}));
        w.add_tensor(
            "blk.2.engram_embed.weight",
            Type::I8,
            {264, 8},
            std::vector<std::byte>(std::size_t{264} * 8u, std::byte{0}));
    } else {
        w.add_tensor(
            "per_layer_token_embd.weight",
            Type::Q6_K,
            {256, 16},
            std::vector<std::byte>(std::size_t{210} * 16u, std::byte{0}));
    }
    w.write(path);
    return path;
}

std::filesystem::path write_synthetic_model_gguf(const std::filesystem::path& path, const SyntheticModelSpec& spec) {
    constexpr std::size_t kVocab = 32;
    constexpr std::size_t kDim = 256;
    constexpr std::size_t kLayers = 3;
    constexpr std::size_t kHeads = 4;
    constexpr std::size_t kHeadDim = 32;
    constexpr std::size_t kQLora = 64;
    constexpr std::size_t kOGroups = 4;
    constexpr std::size_t kOLora = 32;
    constexpr std::size_t kGroupIn = (kHeads / kOGroups) * kHeadDim;  // 32
    constexpr std::size_t kIdxHeads = 4;
    constexpr std::size_t kIdxHeadDim = 32;
    constexpr std::size_t kExperts = 4;
    constexpr std::size_t kInter = 256;
    constexpr std::size_t kHcMult = 4;
    constexpr std::size_t kHcMix = kHcMult * (kHcMult + 2u);  // 24
    constexpr std::size_t kEngramIn = 256;

    GgufWriter w;
    w.add_string("general.architecture", "deepseek41");
    w.add_u32("deepseek41.vocab_size", static_cast<std::uint32_t>(kVocab));
    w.add_u32("deepseek41.embedding_length", static_cast<std::uint32_t>(kDim));
    w.add_u32("deepseek41.block_count", static_cast<std::uint32_t>(kLayers));
    w.add_u32("deepseek41.attention.head_count", static_cast<std::uint32_t>(kHeads));
    w.add_u32("deepseek41.attention.key_length", static_cast<std::uint32_t>(kHeadDim));
    w.add_u32("deepseek41.attention.q_lora_rank", static_cast<std::uint32_t>(kQLora));
    w.add_u32("deepseek41.attention.output_group_count", static_cast<std::uint32_t>(kOGroups));
    w.add_u32("deepseek41.attention.output_lora_rank", static_cast<std::uint32_t>(kOLora));
    w.add_u32("deepseek41.attention.sliding_window", 128);
    w.add_u32("deepseek41.attention.indexer.head_count", static_cast<std::uint32_t>(kIdxHeads));
    w.add_u32("deepseek41.attention.indexer.key_length", static_cast<std::uint32_t>(kIdxHeadDim));
    const std::array<std::int32_t, 3> ratios{0, 0, 2};
    w.add_array_i32("deepseek41.attention.compress_ratios", ratios);
    const std::array<std::int32_t, 1> kv_sources{2};
    const std::array<std::int32_t, 1> idx_sources{2};
    if (spec.unsloth_style) {
        w.add_array_i32("deepseek41.attention.kv_source_layers", kv_sources);
        w.add_array_i32("deepseek41.attention.indexer.source_layers", idx_sources);
        w.add_i32("deepseek41.attention.indexer.candidate_source_layer", 2);
    } else {
        w.add_array_i32("deepseek41.kv_source_layer_ids", kv_sources);
        w.add_array_i32("deepseek41.index_source_layer_ids", idx_sources);
        w.add_u32("deepseek41.attention.candidate_source_layer_id", 2);
    }
    w.add_u32("deepseek41.expert_count", static_cast<std::uint32_t>(kExperts));
    w.add_u32("deepseek41.expert_used_count", 2);
    w.add_f32("deepseek41.expert_weights_scale", 1.5f);
    w.add_u32("deepseek41.expert_feed_forward_length", static_cast<std::uint32_t>(kInter));
    const std::array<float, 3> clamps{10.0f, 10.0f, 10.0f};
    w.add_array_f32("deepseek41.swiglu_clamp_shexp", clamps);
    const std::array<std::int32_t, 2> engram_layers{1, 2};
    const std::array<std::int32_t, 2> engram_rows{8, 8};
    w.add_array_i32(spec.unsloth_style ? "deepseek41.ple.layers" : "deepseek41.engram.layer_ids", engram_layers);
    w.add_array_i32("deepseek41.engram.num_embeddings", engram_rows);
    w.add_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-20f);
    w.add_f32("deepseek41.hyper_connection.epsilon", 1e-6f);
    w.add_u32("deepseek41.hyper_connection.count", static_cast<std::uint32_t>(kHcMult));
    w.add_u32("deepseek41.hyper_connection.sinkhorn_iterations", 20);
    w.add_u32("deepseek41.rope.dimension_count", 16);
    w.add_u32("deepseek41.rope.scaling.original_context_length", 65536);
    w.add_f32("deepseek41.rope.freq_base", 10000.0f);
    w.add_f32("deepseek41.attention.compress_rope_freq_base", 160000.0f);
    w.add_f32("deepseek41.rope.scaling.factor", 16.0f);
    w.add_f32("deepseek41.rope.scaling.yarn_beta_fast", 32.0f);
    w.add_f32("deepseek41.rope.scaling.yarn_beta_slow", 1.0f);

    std::int32_t tensor_count = 0;
    auto add_bf16_or_q8 = [&](const std::string& name, std::vector<std::uint64_t> ne, float bf16_val = 0.5f) {
        std::size_t elems = 1;
        for (std::uint64_t d : ne) {
            elems *= d;
        }
        if (spec.unsloth_style) {
            // fp16 0.25 = 0x3400, q = 2 -> dequantized = 0.5
            w.add_tensor(name, Type::Q8_0, std::move(ne), make_q8_0_payload(elems, 0x3400u, 2));
        } else {
            w.add_tensor(name, Type::BF16, std::move(ne), make_exact_bf16_payload(elems, bf16_val));
        }
        ++tensor_count;
    };

    // Global tensors
    if (spec.unsloth_style) {
        w.add_tensor(
            "token_embd.weight", Type::Q6_K, {kDim, kVocab}, std::vector<std::byte>(kVocab * 210u, std::byte{0}));
    } else {
        w.add_tensor("token_embd.weight", Type::BF16, {kDim, kVocab}, make_exact_bf16_payload(kDim * kVocab, 1.25f));
    }
    ++tensor_count;
    w.add_tensor("output_norm.weight", Type::F32, {kDim}, make_f32_payload(kDim, 1.0f));
    ++tensor_count;
    add_bf16_or_q8("output.weight", {kDim, kVocab});

    // All 7 UD-IQ3_XXS routed-expert quant types distributed across 3 layers x 3 matrices = 9 tensors.
    const std::array<std::array<Type, 3>, 3> unsloth_exp_types{{
        {Type::MXFP4, Type::IQ3_XXS, Type::Q3_K},
        {Type::IQ2_S, Type::IQ2_XXS, Type::IQ2_XS},
        {Type::IQ3_S, Type::MXFP4, Type::Q3_K},
    }};

    for (std::uint32_t l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        w.add_tensor(p + "attn_norm.weight", Type::F32, {kDim}, make_f32_payload(kDim, 1.0f));
        w.add_tensor(p + "attn_q_a_norm.weight", Type::F32, {kQLora}, make_f32_payload(kQLora, 1.0f));
        w.add_tensor(p + "attn_kv_a_norm.weight", Type::F32, {kHeadDim}, make_f32_payload(kHeadDim, 1.0f));
        w.add_tensor(p + "ffn_norm.weight", Type::F32, {kDim}, make_f32_payload(kDim, 1.0f));
        w.add_tensor(p + "attn_sinks.weight", Type::F32, {kHeads}, make_f32_payload(kHeads, 0.25f));
        tensor_count += 5;

        add_bf16_or_q8(p + "attn_q_a.weight", {kDim, kQLora});
        if (!spec.unsloth_style && spec.non_exact_wq_b && l == 0) {
            auto bad = make_exact_bf16_payload(kQLora * kHeads * kHeadDim, 0.5f);
            const std::uint16_t non_exact = amiom::BFloat16::from_float_rne(1.0f + 1.0f / 128.0f).bits;
            std::memcpy(bad.data(), &non_exact, 2u);
            w.add_tensor(p + "attn_q_b.weight", Type::BF16, {kQLora, kHeads * kHeadDim}, std::move(bad));
            ++tensor_count;
        } else {
            add_bf16_or_q8(p + "attn_q_b.weight", {kQLora, kHeads * kHeadDim});
        }
        add_bf16_or_q8(p + "attn_kv.weight", {kDim, kHeadDim});
        if (spec.unsloth_style) {
            // 2-D ne = [group_in, o_groups * o_lora] in Q8_0 (0.5 * 3 = 1.5 -> fp16 0x3800 * 3 = 1.5)
            w.add_tensor(
                p + "attn_output_a.weight",
                Type::Q8_0,
                {kGroupIn, kOGroups * kOLora},
                make_q8_0_payload(kGroupIn * kOGroups * kOLora, 0x3800u, 3));
            ++tensor_count;
        } else {
            // 3-D ne = [group_in, o_lora, o_groups] in BF16
            w.add_tensor(
                p + "attn_output_a.weight",
                Type::BF16,
                {kGroupIn, kOLora, kOGroups},
                make_exact_bf16_payload(kGroupIn * kOLora * kOGroups, 0.75f));
            ++tensor_count;
        }
        add_bf16_or_q8(p + "attn_output_b.weight", {kOGroups * kOLora, kDim});

        if (l == 2) {
            w.add_tensor(p + "attn_compressor_norm.weight", Type::F32, {kHeadDim}, make_f32_payload(kHeadDim, 1.0f));
            add_bf16_or_q8(p + "attn_compressor_kv.weight", {kDim, kHeadDim});
            add_bf16_or_q8(p + "attn_compressor_gate.weight", {kDim, kHeadDim});
            add_bf16_or_q8(p + "indexer.attn_k.weight", {kHeadDim, kIdxHeadDim});
            w.add_tensor(p + "indexer.k_norm.weight", Type::F32, {kIdxHeadDim}, make_f32_payload(kIdxHeadDim, 1.0f));
            add_bf16_or_q8(p + "indexer.attn_q_b.weight", {kQLora, kIdxHeads * kIdxHeadDim});
            add_bf16_or_q8(p + "indexer.proj.weight", {kDim, kIdxHeads});
            tensor_count += 2;
        }

        w.add_tensor(
            p + "hc_attn_fn.weight",
            Type::F32,
            {kHcMult * kDim, kHcMix},
            make_f32_payload(kHcMult * kDim * kHcMix, 0.1f));
        w.add_tensor(p + "hc_attn_base.weight", Type::F32, {kHcMix}, make_f32_payload(kHcMix, 0.2f));
        w.add_tensor(p + "hc_attn_scale.weight", Type::F32, {3}, make_f32_payload(3, 0.3f));
        w.add_tensor(
            p + "hc_ffn_fn.weight",
            Type::F32,
            {kHcMult * kDim, kHcMix},
            make_f32_payload(kHcMult * kDim * kHcMix, 0.1f));
        w.add_tensor(p + "hc_ffn_base.weight", Type::F32, {kHcMix}, make_f32_payload(kHcMix, 0.2f));
        w.add_tensor(p + "hc_ffn_scale.weight", Type::F32, {3}, make_f32_payload(3, 0.3f));
        tensor_count += 6;

        if (l == 1 || l == 2) {
            if (spec.unsloth_style) {
                const std::size_t q6_blocks = (kEngramIn / 256u) * (kHcMult + 1u) * kDim;
                w.add_tensor(
                    p + "engram_kv.weight",
                    Type::Q6_K,
                    {kEngramIn, (kHcMult + 1u) * kDim},
                    std::vector<std::byte>(q6_blocks * 210u, std::byte{0}));
                w.add_tensor(
                    p + "engram_gate.weight", Type::F32, {kDim, kHcMult}, make_f32_payload(kDim * kHcMult, 2.5f));
                tensor_count += 2;
            } else {
                w.add_tensor(
                    p + "engram_wkv.weight",
                    Type::BF16,
                    {kEngramIn, (kHcMult + 1u) * kDim},
                    make_exact_bf16_payload(kEngramIn * (kHcMult + 1u) * kDim, 0.5f));
                w.add_tensor(
                    p + "engram_q.weight", Type::BF16, {kDim, kHcMult}, make_exact_bf16_payload(kDim * kHcMult, 0.5f));
                w.add_tensor(
                    p + "engram_k.weight", Type::BF16, {kDim, kHcMult}, make_exact_bf16_payload(kDim * kHcMult, 1.0f));
                tensor_count += 3;
            }
        }

        if (spec.unsloth_style) {
            w.add_tensor(
                p + "ffn_gate_inp.weight", Type::F32, {kDim, kExperts}, make_f32_payload(kDim * kExperts, 0.25f));
        } else {
            w.add_tensor(
                p + "ffn_gate_inp.weight",
                Type::BF16,
                {kDim, kExperts},
                make_exact_bf16_payload(kDim * kExperts, 0.25f));
        }
        w.add_tensor(p + "exp_probs_b.bias", Type::F32, {kExperts}, make_f32_payload(kExperts, 0.0f));
        tensor_count += 2;

        if (spec.unsupported_quant && l == 0) {
            const std::size_t q4_blocks = (kDim / 32u) * kInter;
            w.add_tensor(
                p + "ffn_gate_shexp.weight",
                Type::Q4_0,
                {kDim, kInter},
                std::vector<std::byte>(q4_blocks * 18u, std::byte{0}));
            ++tensor_count;
        } else {
            add_bf16_or_q8(p + "ffn_gate_shexp.weight", {kDim, kInter});
        }
        add_bf16_or_q8(p + "ffn_up_shexp.weight", {kDim, kInter});
        add_bf16_or_q8(p + "ffn_down_shexp.weight", {kInter, kDim});

        const std::array<const char*, 3> mnames{"gate", "up", "down"};
        for (std::size_t m = 0; m < 3; ++m) {
            const Type etype = spec.unsloth_style ? unsloth_exp_types[l][m] : Type::MXFP4;
            const std::uint64_t k = (m == 2) ? kInter : kDim;
            const std::uint64_t n = (m == 2) ? kDim : kInter;
            if (etype == Type::MXFP4) {
                auto payload = make_mxfp4_payload(k * n * kExperts, 127u);
                if (spec.corrupt_mxfp4_scale && l == 0 && m == 0) {
                    payload[0] = static_cast<std::byte>(247u);  // UE8M0 > 246
                }
                w.add_tensor(p + "ffn_" + mnames[m] + "_exps.weight", etype, {k, n, kExperts}, std::move(payload));
            } else {
                w.add_tensor(p + "ffn_" + mnames[m] + "_exps.weight", etype, {k, n, kExperts});
            }
            ++tensor_count;
        }
    }

    if (spec.embed_engram && !spec.split_omit_engram_shard) {
        if (spec.unsloth_style) {
            w.add_tensor(
                "per_layer_token_embd.weight",
                Type::Q6_K,
                {256, 16},
                std::vector<std::byte>(std::size_t{210} * 16u, std::byte{0}));
            ++tensor_count;
        } else {
            w.add_tensor(
                "blk.1.engram_embed.weight",
                Type::I8,
                {264, 8},
                std::vector<std::byte>(std::size_t{264} * 8u, std::byte{0}));
            w.add_tensor(
                "blk.2.engram_embed.weight",
                Type::I8,
                {264, 8},
                std::vector<std::byte>(std::size_t{264} * 8u, std::byte{0}));
            tensor_count += 2;
        }
    }

    if (spec.split_omit_engram_shard) {
        w.add_u16("split.count", 2);
        w.add_u16("split.no", 0);
        w.add_i32("split.tensors.count", tensor_count + 1);
    }

    w.write(path);
    return path;
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("device_weight_loader: synthetic MXFP4 GGUF repacks FP8, respects budget, keeps embed/engram off VRAM") {
        TempDir dir;
        const auto model_path = write_synthetic_model_gguf(dir.root() / "synth_1214.gguf", SyntheticModelSpec{});
        const amiom::GgufSet gguf(model_path);

        amiom::Device dev(0);
        const std::size_t before_bytes = dev.allocated_bytes();

        // Budget fits ~6 of 12 total experts (each expert = 3 * (256/32)*17*256 = 104,448 B)
        constexpr std::size_t kOneExpertBytes = std::size_t{3} * (256u / 32u) * 17u * 256u;
        const std::size_t budget = 6u * kOneExpertBytes;
        const auto bw = amiom::model::load_backbone_weights(
            gguf,
            {&dev},
            WeightLoadConfig{.world_size = 1, .vram_expert_budget_bytes = budget, .enable_fp8_repack = true});

        CHECK(bw.world_size == 1);
        CHECK_FALSE(bw.external_engram);
        CHECK(bw.emulate_fp8_activations);
        CHECK(bw.ranks.size() == 1);
        CHECK(bw.ranks[0].layers.size() == 3);
        CHECK(bw.fp8_repack_stats.fallback_matrices == 0);
        CHECK(bw.fp8_repack_stats.repacked_matrices == 17);  // 3 layers * 5 (wq_b,wo_b,shared*3) + 2 engram_wkv
        CHECK(bw.fp8_repack_stats.bytes_saved > 0);

        for (int l = 0; l < 3; ++l) {
            const auto& lw = bw.ranks[0].layers[static_cast<std::size_t>(l)];
            CHECK(lw.attn_wq_b.kind == DenseMatrixWeight::Kind::Fp8);
            CHECK(lw.attn_wq_b.dtype() == amiom::DataType::F8_E4M3);
            CHECK(lw.attn_wo_b.kind == DenseMatrixWeight::Kind::Fp8);
            CHECK(lw.shared_w1.kind == DenseMatrixWeight::Kind::Fp8);
            CHECK(lw.shared_w3.kind == DenseMatrixWeight::Kind::Fp8);
            CHECK(lw.shared_w2.kind == DenseMatrixWeight::Kind::Fp8);
            CHECK(lw.attn_wo_a.dtype() == amiom::DataType::BF16);
            CHECK(lw.attn_wo_a.shape() == amiom::Shape{4, 32, 32});
            const auto scales = lw.attn_wq_b.fp8.scales.to_vector<std::uint8_t>();
            for (std::uint8_t s : scales) {
                CHECK(s <= amiom::kMaxSafeUe8m0);
            }
            if (l == 1 || l == 2) {
                CHECK(lw.has_engram);
                CHECK(lw.engram_wkv.kind == DenseMatrixWeight::Kind::Fp8);
            }
        }
        CHECK(bw.ranks[0].output_weight.kind == DenseMatrixWeight::Kind::Bf16);

        // Expert budget enforcement: 6 Hot Experts, 6 Cold Experts
        CHECK(bw.expert_slots.resident_bytes(0) == budget);
        int hot = 0;
        int cold = 0;
        for (int l = 0; l < 3; ++l) {
            for (int e = 0; e < 4; ++e) {
                const auto slot = bw.expert_slots.lookup(l, e);
                if (slot.rank == 0) {
                    ++hot;
                } else {
                    CHECK(slot.rank == -1);
                    CHECK(slot.slot == -1);
                    ++cold;
                }
            }
        }
        CHECK(hot == 6);
        CHECK(cold == 6);

        // TokenEmbedding stays on host and gathers exact BF16 values
        std::vector<std::uint16_t> emb_out(256, 0u);
        const std::array<std::int32_t, 1> tid{5};
        bw.embed.gather_bf16(tid, emb_out);
        CHECK(amiom::BFloat16{emb_out[0]}.to_float() == doctest::Approx(1.25f));

        // Verify exact VRAM allocation accounting: zero bulk Engram or TokenEmbedding VRAM allocated.
        std::size_t expected_vram = bw.ranks[0].output_norm.byte_size() + bw.ranks[0].output_weight.byte_size() +
                                    bw.expert_slots.resident_bytes(0);
        for (const auto& lw : bw.ranks[0].layers) {
            expected_vram += lw.attn_norm.byte_size() + lw.attn_q_a_norm.byte_size() + lw.attn_kv_a_norm.byte_size() +
                             lw.ffn_norm.byte_size() + lw.attn_sink.byte_size() + lw.attn_wq_a.byte_size() +
                             lw.attn_wq_b.byte_size() + lw.attn_wkv.byte_size() + lw.attn_wo_a.byte_size() +
                             lw.attn_wo_b.byte_size() + lw.comp_norm.byte_size() + lw.comp_wkv.byte_size() +
                             lw.comp_wgate.byte_size() + lw.idx_wk.byte_size() + lw.idx_k_norm.byte_size() +
                             lw.idx_wq_b.byte_size() + lw.idx_weights_proj.byte_size() + lw.hc_attn_fn.byte_size() +
                             lw.hc_attn_base.byte_size() + lw.hc_attn_scale.byte_size() + lw.hc_ffn_fn.byte_size() +
                             lw.hc_ffn_base.byte_size() + lw.hc_ffn_scale.byte_size() + lw.engram_wkv.byte_size() +
                             lw.engram_q_weight.byte_size() + lw.engram_k_weight.byte_size() +
                             lw.ffn_gate_weight.byte_size() + lw.ffn_gate_bias.byte_size() + lw.shared_w1.byte_size() +
                             lw.shared_w3.byte_size() + lw.shared_w2.byte_size();
        }
        CHECK(dev.allocated_bytes() - before_bytes == expected_vram);
    }

    TEST_CASE("device_weight_loader: non-exact BF16 matrix falls back cleanly to Kind::Bf16") {
        TempDir dir;
        amiom::Device dev(0);
        const auto fb_path =
            write_synthetic_model_gguf(dir.root() / "synth_fallback.gguf", SyntheticModelSpec{.non_exact_wq_b = true});
        const amiom::GgufSet fb_gguf(fb_path);
        const auto fb_bw = amiom::model::load_backbone_weights(
            fb_gguf,
            {&dev},
            WeightLoadConfig{.world_size = 1, .vram_expert_budget_bytes = 0, .enable_fp8_repack = true});
        CHECK(fb_bw.fp8_repack_stats.fallback_matrices == 1);
        CHECK(fb_bw.ranks[0].layers[0].attn_wq_b.kind == DenseMatrixWeight::Kind::Bf16);
        CHECK(fb_bw.ranks[0].layers[1].attn_wq_b.kind == DenseMatrixWeight::Kind::Fp8);
    }

    TEST_CASE(
        "device_weight_loader: synthetic 7-quant UD-IQ3_XXS with omitted Engram shard and external --engram-file") {
        TempDir dir;
        const auto shard1 = dir.root() / "synth-ud-00001-of-00002.gguf";
        write_synthetic_model_gguf(
            shard1, SyntheticModelSpec{.unsloth_style = true, .embed_engram = false, .split_omit_engram_shard = true});
        const auto ext_engram = write_synthetic_engram_gguf(dir.root() / "ext_engram.gguf", true);

        const amiom::GgufSet gguf(
            shard1, amiom::GgufSetOptions{.engram_file = ext_engram, .allow_missing_engram_shard = true});
        REQUIRE(gguf.omitted_final_shard());
        REQUIRE(gguf.has_engram_file());

        amiom::Device dev(0);
        const auto bw = amiom::model::load_backbone_weights(gguf, {&dev}, WeightLoadConfig{.world_size = 1});
        CHECK(bw.external_engram);
        CHECK_FALSE(bw.emulate_fp8_activations);

        // All 7 routed-expert quant types present and loaded
        std::set<amiom::DataType> seen_dtypes;
        for (int l = 0; l < 3; ++l) {
            for (int m = 0; m < 3; ++m) {
                seen_dtypes.insert(bw.expert_slots.layer_formats[static_cast<std::size_t>(l)].matrix_dtypes[m]);
            }
        }
        CHECK(seen_dtypes.size() == 7);
        CHECK(seen_dtypes.count(amiom::DataType::MXFP4) == 1);
        CHECK(seen_dtypes.count(amiom::DataType::IQ3_XXS) == 1);
        CHECK(seen_dtypes.count(amiom::DataType::Q3_K) == 1);
        CHECK(seen_dtypes.count(amiom::DataType::IQ2_S) == 1);
        CHECK(seen_dtypes.count(amiom::DataType::IQ2_XXS) == 1);
        CHECK(seen_dtypes.count(amiom::DataType::IQ2_XS) == 1);
        CHECK(seen_dtypes.count(amiom::DataType::IQ3_S) == 1);

        // wo_a strictly upcast to BF16 with exact decoded value (0.5 * 3 = 1.5)
        const auto& l1 = bw.ranks[0].layers[1];
        CHECK(l1.attn_wo_a.dtype() == amiom::DataType::BF16);
        CHECK(l1.attn_wo_a.shape() == amiom::Shape{4, 32, 32});
        const auto wo_a_host = l1.attn_wo_a.to_vector<std::uint16_t>();
        CHECK(amiom::BFloat16{wo_a_host[0]}.to_float() == doctest::Approx(1.5f));

        // Dense/shared/head Q8_0 and engram_kv Q6_K stay GgmlQuant
        CHECK(l1.attn_wq_b.kind == DenseMatrixWeight::Kind::GgmlQuant);
        CHECK(l1.attn_wq_b.dtype() == amiom::DataType::Q8_0);
        CHECK(l1.shared_w1.kind == DenseMatrixWeight::Kind::GgmlQuant);
        CHECK(l1.engram_wkv.kind == DenseMatrixWeight::Kind::GgmlQuant);
        CHECK(l1.engram_wkv.dtype() == amiom::DataType::Q6_K);
        CHECK(bw.ranks[0].output_weight.kind == DenseMatrixWeight::Kind::GgmlQuant);
        CHECK(bw.ranks[0].output_weight.dtype() == amiom::DataType::Q8_0);

        // Unsloth folded engram_gate.weight loaded into engram_q_weight (2.5f) and engram_k_weight filled with 1.0f
        CHECK(l1.engram_q_weight.dtype() == amiom::DataType::F32);
        CHECK(l1.engram_k_weight.dtype() == amiom::DataType::F32);
        CHECK(l1.engram_q_weight.to_vector<float>()[0] == doctest::Approx(2.5f));
        CHECK(l1.engram_k_weight.to_vector<float>()[0] == doctest::Approx(1.0f));

        // Also test passing external engram_file via WeightLoadConfig when GgufSet omitted shard 2 without engram_file
        const amiom::GgufSet gguf_no_eng(shard1, amiom::GgufSetOptions{.allow_missing_engram_shard = true});
        const auto bw_cfg_eng = amiom::model::load_backbone_weights(
            gguf_no_eng, {&dev}, WeightLoadConfig{.world_size = 1, .engram_file = ext_engram});
        CHECK(bw_cfg_eng.external_engram);
    }

    TEST_CASE("device_weight_loader: rejects corrupted MXFP4 UE8M0 > 246") {
        TempDir dir;
        amiom::Device dev(0);

        const auto bad_scale_path =
            write_synthetic_model_gguf(dir.root() / "bad_ue8m0.gguf", SyntheticModelSpec{.corrupt_mxfp4_scale = true});
        const amiom::GgufSet bad_scale_gguf(bad_scale_path);
        CHECK_THROWS_AS(
            (void)amiom::model::load_backbone_weights(bad_scale_gguf, {&dev}, WeightLoadConfig{.world_size = 1}),
            amiom::LoadError);
    }

    TEST_CASE("device_weight_loader: rejects unsupported GGML quant format without GPU kernel") {
        TempDir dir;
        amiom::Device dev(0);

        const auto bad_quant_path =
            write_synthetic_model_gguf(dir.root() / "bad_quant.gguf", SyntheticModelSpec{.unsupported_quant = true});
        const amiom::GgufSet bad_quant_gguf(bad_quant_path);
        CHECK_THROWS_AS(
            (void)amiom::model::load_backbone_weights(bad_quant_gguf, {&dev}, WeightLoadConfig{.world_size = 1}),
            std::invalid_argument);
    }
}

namespace {

std::optional<std::filesystem::path> env_path(const char* name) {
    const char* v = std::getenv(name);  // NOLINT(concurrency-mt-unsafe): test startup read
    if (v == nullptr || *v == '\0') {
        return std::nullopt;
    }
    return std::filesystem::path(v);
}

std::size_t sum_rank_weight_vram(const amiom::model::RankWeights& rw, const amiom::model::ExpertSlotTable& slots) {
    std::size_t total = rw.output_norm.byte_size() + rw.output_weight.byte_size() + slots.resident_bytes(rw.rank);
    for (const auto& lw : rw.layers) {
        total += lw.attn_norm.byte_size() + lw.attn_q_a_norm.byte_size() + lw.attn_kv_a_norm.byte_size() +
                 lw.ffn_norm.byte_size() + lw.attn_sink.byte_size() + lw.attn_wq_a.byte_size() +
                 lw.attn_wq_b.byte_size() + lw.attn_wkv.byte_size() + lw.attn_wo_a.byte_size() +
                 lw.attn_wo_b.byte_size() + lw.comp_norm.byte_size() + lw.comp_wkv.byte_size() +
                 lw.comp_wgate.byte_size() + lw.idx_wk.byte_size() + lw.idx_k_norm.byte_size() +
                 lw.idx_wq_b.byte_size() + lw.idx_weights_proj.byte_size() + lw.hc_attn_fn.byte_size() +
                 lw.hc_attn_base.byte_size() + lw.hc_attn_scale.byte_size() + lw.hc_ffn_fn.byte_size() +
                 lw.hc_ffn_base.byte_size() + lw.hc_ffn_scale.byte_size() + lw.engram_wkv.byte_size() +
                 lw.engram_q_weight.byte_size() + lw.engram_k_weight.byte_size() + lw.ffn_gate_weight.byte_size() +
                 lw.ffn_gate_bias.byte_size() + lw.shared_w1.byte_size() + lw.shared_w3.byte_size() +
                 lw.shared_w2.byte_size();
    }
    return total;
}

}  // namespace

TEST_SUITE("model") {
    TEST_CASE("model_weight_loader_4gpu: loads and shards DeepSeek-V4.1-Flash across 4 R9700 GPUs") {
        const auto model_path_opt = env_path("AMIOM_MODEL");
        REQUIRE_MESSAGE(model_path_opt.has_value(), "AMIOM_MODEL environment variable must be set");
        auto engram_path_opt = env_path("AMIOM_ENGRAM_FILE");
        if (!engram_path_opt.has_value()) {
            if (const auto data_dir = env_path("AMIOM_DATA_DIR"); data_dir.has_value()) {
                const auto candidate = *data_dir / "models/engram/deepseek-v4.1-flash-1214-engram-fp8.gguf";
                if (std::filesystem::exists(candidate)) {
                    engram_path_opt = candidate;
                }
            }
        }

        REQUIRE(amiom::Device::device_count() >= 4);
        amiom::Device d0(0);
        amiom::Device d1(1);
        amiom::Device d2(2);
        amiom::Device d3(3);
        const std::vector<amiom::Device*> devs{&d0, &d1, &d2, &d3};

        const bool is_unsloth = model_path_opt->string().find("UD-IQ3_XXS") != std::string::npos;

        // For Unsloth UD-IQ3_XXS paired with AMIOM_ENGRAM_FILE, symlink shards 1..6 (omitting shard 7)
        // in a TempDir so zero GB are copied while exercising allow_missing_engram_shard + external Engram.
        std::optional<TempDir> symlink_dir;
        std::filesystem::path open_path = *model_path_opt;
        amiom::GgufSetOptions open_opts{};
        if (engram_path_opt.has_value()) {
            open_opts.engram_file = *engram_path_opt;
            if (is_unsloth) {
                symlink_dir.emplace();
                const auto src_dir = model_path_opt->parent_path();
                const std::string fname = model_path_opt->filename().string();
                const auto pos = fname.find("-00001-of-00007.gguf");
                REQUIRE(pos != std::string::npos);
                const std::string prefix = fname.substr(0, pos);
                for (int s = 1; s <= 6; ++s) {
                    const std::string shard_name = prefix + "-0000" + std::to_string(s) + "-of-00007.gguf";
                    std::filesystem::create_symlink(src_dir / shard_name, symlink_dir->root() / shard_name);
                }
                open_path = symlink_dir->root() / (prefix + "-00001-of-00007.gguf");
                open_opts.allow_missing_engram_shard = true;
            }
        }

        const amiom::GgufSet gguf(open_path, open_opts);
        if (is_unsloth && engram_path_opt.has_value()) {
            CHECK(gguf.omitted_final_shard());
            CHECK(gguf.shard_count() == 6);
            CHECK(gguf.declared_shard_count() == 7);
        }

        std::array<std::size_t, 4> before_bytes{
            d0.allocated_bytes(), d1.allocated_bytes(), d2.allocated_bytes(), d3.allocated_bytes()};

        constexpr std::size_t kExpertBudget = std::size_t{2} * 1024u * 1024u * 1024u;  // 2 GiB/rank
        const auto bw = amiom::model::load_backbone_weights(
            gguf,
            devs,
            WeightLoadConfig{
                .world_size = 4,
                .vram_expert_budget_bytes = kExpertBudget,
                .enable_fp8_repack = true,
            });

        CHECK(bw.world_size == 4);
        CHECK(bw.external_engram == engram_path_opt.has_value());
        CHECK(bw.args.n_layers == 40);
        CHECK(bw.args.dim == 5120);
        CHECK(bw.args.vocab_size == 129280);
        CHECK(bw.args.n_routed_experts == 384);
        CHECK(bw.args.moe_inter_dim == 2304);
        REQUIRE(bw.ranks.size() == 4);

        // Verify host-only TokenEmbedding gather and bounds check
        CHECK(bw.embed.vocab_size() == 129280);
        CHECK(bw.embed.dim() == 5120);
        const std::array<std::int32_t, 3> sample_ids{0, 1, 42};
        std::vector<std::uint16_t> emb_rows(sample_ids.size() * 5120u, 0u);
        bw.embed.gather_bf16(sample_ids, emb_rows);
        for (std::size_t i = 0; i < 64u; ++i) {
            CHECK(std::isfinite(amiom::BFloat16{emb_rows[i]}.to_float()));
        }
        const std::array<std::int32_t, 1> oob_id{129280};
        std::vector<std::uint16_t> oob_out(5120u, 0u);
        CHECK_THROWS_AS(bw.embed.gather_bf16(oob_id, oob_out), std::out_of_range);

        // Verify per-rank TP4 shapes, wo_a == BF16, VRAM budgets, and exact VRAM accounting
        for (int r = 0; r < 4; ++r) {
            const auto ru = static_cast<std::size_t>(r);
            const auto& rw = bw.ranks[ru];
            CHECK(rw.rank == r);
            CHECK(rw.vocab_offset == r * 32320);
            CHECK(rw.vocab_local == 32320);
            CHECK(rw.index_n_heads == 32);
            CHECK(rw.output_norm.shape() == amiom::Shape{5120});
            CHECK(rw.output_weight.shape() == amiom::Shape{32320, 5120});
            REQUIRE(rw.layers.size() == 40);
            for (int l = 0; l < 40; ++l) {
                const auto& lw = rw.layers[static_cast<std::size_t>(l)];
                CHECK(lw.attn_wq_b.shape() == amiom::Shape{8192, 1280});
                CHECK(lw.attn_sink.shape() == amiom::Shape{16});
                CHECK(lw.attn_wo_a.dtype() == amiom::DataType::BF16);
                CHECK(lw.attn_wo_a.shape() == amiom::Shape{2, 1024, 4096});
                CHECK(lw.attn_wo_b.shape() == amiom::Shape{5120, 2048});
                CHECK(lw.shared_w1.shape() == amiom::Shape{576, 5120});
                CHECK(lw.shared_w3.shape() == amiom::Shape{576, 5120});
                CHECK(lw.shared_w2.shape() == amiom::Shape{5120, 576});
                if (l == 1 || l == 14) {
                    CHECK(lw.has_engram);
                    CHECK(lw.engram_wkv.shape() == amiom::Shape{25600, 6144});
                    CHECK(lw.engram_q_weight.shape() == amiom::Shape{4, 5120});
                    CHECK(lw.engram_k_weight.shape() == amiom::Shape{4, 5120});
                }
            }
            const std::size_t resident = bw.expert_slots.resident_bytes(r);
            CHECK(resident > 0);
            CHECK(resident <= kExpertBudget);
            const std::size_t actual_vram = devs[ru]->allocated_bytes() - before_bytes[ru];
            CHECK(actual_vram == sum_rank_weight_vram(rw, bw.expert_slots));
            constexpr std::size_t kMiB = std::size_t{1024} * std::size_t{1024};
            std::cout << "rank " << r << ": total_vram=" << (actual_vram / kMiB)
                      << " MiB, resident_experts=" << (resident / kMiB) << " MiB\n";
        }

        if (!is_unsloth) {
            CHECK(bw.emulate_fp8_activations);
            // 1214 lossless portable GGUF: 100% lossless FP8 repack, UE8M0 <= 246, MXFP4 experts
            CHECK(bw.fp8_repack_stats.attempted_matrices == 202);
            CHECK(bw.fp8_repack_stats.repacked_matrices == 202);
            CHECK(bw.fp8_repack_stats.fallback_matrices == 0);
            CHECK(bw.fp8_repack_stats.bytes_saved > 0);
            constexpr std::size_t kMiB = std::size_t{1024} * std::size_t{1024};
            std::cout << "1214 fp8_repack: repacked=" << bw.fp8_repack_stats.repacked_matrices
                      << " fallback=" << bw.fp8_repack_stats.fallback_matrices
                      << " saved=" << (bw.fp8_repack_stats.bytes_saved / kMiB) << " MiB\n";

            CHECK(bw.ranks[0].output_weight.kind == DenseMatrixWeight::Kind::Bf16);
            for (int l = 0; l < 40; ++l) {
                const auto& lw = bw.ranks[0].layers[static_cast<std::size_t>(l)];
                CHECK(lw.attn_wq_b.kind == DenseMatrixWeight::Kind::Fp8);
                CHECK(lw.attn_wo_b.kind == DenseMatrixWeight::Kind::Fp8);
                CHECK(lw.shared_w1.kind == DenseMatrixWeight::Kind::Fp8);
                CHECK(lw.shared_w3.kind == DenseMatrixWeight::Kind::Fp8);
                CHECK(lw.shared_w2.kind == DenseMatrixWeight::Kind::Fp8);
                if (l == 1 || l == 14) {
                    CHECK(lw.engram_wkv.kind == DenseMatrixWeight::Kind::Fp8);
                }
                for (int m = 0; m < 3; ++m) {
                    CHECK(
                        bw.expert_slots.layer_formats[static_cast<std::size_t>(l)].matrix_dtypes[m] ==
                        amiom::DataType::MXFP4);
                }
            }
            const auto scales = bw.ranks[0].layers[0].attn_wq_b.fp8.scales.to_vector<std::uint8_t>();
            for (std::uint8_t s : scales) {
                CHECK(s <= amiom::kMaxSafeUe8m0);
            }
        } else {
            CHECK_FALSE(bw.emulate_fp8_activations);
            // Unsloth UD-IQ3_XXS: all 7 routed-expert quant types + Q8_0/Q6_K dense/shared/head
            std::set<amiom::DataType> seen;
            for (int l = 0; l < 40; ++l) {
                for (int m = 0; m < 3; ++m) {
                    seen.insert(bw.expert_slots.layer_formats[static_cast<std::size_t>(l)].matrix_dtypes[m]);
                }
            }
            CHECK(seen.size() == 7);
            CHECK(seen.count(amiom::DataType::MXFP4) == 1);
            CHECK(seen.count(amiom::DataType::IQ3_XXS) == 1);
            CHECK(seen.count(amiom::DataType::Q3_K) == 1);
            CHECK(seen.count(amiom::DataType::IQ2_S) == 1);
            CHECK(seen.count(amiom::DataType::IQ2_XXS) == 1);
            CHECK(seen.count(amiom::DataType::IQ2_XS) == 1);
            CHECK(seen.count(amiom::DataType::IQ3_S) == 1);

            CHECK(bw.ranks[0].output_weight.kind == DenseMatrixWeight::Kind::GgmlQuant);
            CHECK(bw.ranks[0].output_weight.dtype() == amiom::DataType::Q8_0);
            CHECK(bw.ranks[0].layers[0].attn_wq_b.kind == DenseMatrixWeight::Kind::GgmlQuant);
            CHECK(bw.ranks[0].layers[0].attn_wq_b.dtype() == amiom::DataType::Q8_0);
            CHECK(bw.ranks[0].layers[1].engram_wkv.kind == DenseMatrixWeight::Kind::GgmlQuant);
            CHECK(bw.ranks[0].layers[1].engram_wkv.dtype() == amiom::DataType::Q6_K);
            CHECK(bw.ranks[0].layers[1].engram_q_weight.dtype() == amiom::DataType::F32);
            CHECK(bw.ranks[0].layers[1].engram_k_weight.dtype() == amiom::DataType::F32);
        }
    }
}
