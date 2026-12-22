// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/graph.hpp"
#include "amiom/model/kv_cache.hpp"
// Deliberately include indexer_score.hpp alongside kv_cache.hpp (and never rounding.hpp)
// to verify public header isolation against OP-ROUNDING's compact row constants.
#include "amiom/ops/compressor_pool.hpp"
#include "amiom/ops/indexer_score.hpp"
#include "amiom/ops/row_write.hpp"
#include "models/deepseek/kv_cache.hpp"
#include "models/deepseek/kv_constants.hpp"

namespace {

using amiom::DataType;
using amiom::Device;
using amiom::model::KvCacheConfig;
using amiom::model::KvMode;
using amiom::model::KvReach;
using amiom::model::ModelArgs;
using amiom::model::RestorePointLayout;
using amiom::model::detail::compute_kv_reach_lag;
using amiom::model::detail::KvCachePlan;
using amiom::model::detail::make_compressor_reset_slots;
using amiom::model::detail::plan_kv_cache_layout;
using amiom::model::detail::validate_kv_cache_config;
using amiom::models::deepseek::KvRingSel;

// Literal DeepSeek-V4.1-Flash inference/config.json.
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

ModelArgs make_ds41_args() { return ModelArgs::parse(kDs41ConfigJson); }

// Independent host FP8 E4M3 / FP4 E2M1 / UE8M0 quantization reference (without including rounding.hpp).
const std::array<float, 127>& e4m3_pos_grid() {
    static const std::array<float, 127> grid = [] {
        std::array<float, 127> g{};
        for (std::uint32_t c = 0; c < 127u; ++c) {
            const std::uint32_t exp = (c >> 3u) & 0xFu;
            const std::uint32_t man = c & 0x7u;
            g[c] = (exp == 0u) ? std::ldexp(static_cast<float>(man), -9)
                               : std::ldexp(static_cast<float>(8u + man), static_cast<int>(exp) - 10);
        }
        return g;
    }();
    return grid;
}

std::uint8_t quant_e4m3_satfinite(float q) {
    const std::uint8_t sign = std::signbit(q) ? 0x80u : 0x00u;
    const double a = std::min(static_cast<double>(std::fabs(q)), 448.0);
    const auto& grid = e4m3_pos_grid();
    std::uint8_t best = 0u;
    double best_dist = std::fabs(static_cast<double>(grid[0]) - a);
    for (std::uint8_t c = 1u; c < 127u; ++c) {
        const double dist = std::fabs(static_cast<double>(grid[c]) - a);
        if (dist < best_dist || (dist == best_dist && ((c & 1u) == 0u))) {
            best = c;
            best_dist = dist;
        }
    }
    return static_cast<std::uint8_t>(sign | best);
}

float e4m3_to_f32(std::uint8_t code) {
    const std::uint32_t mag = code & 0x7Fu;
    const float v = e4m3_pos_grid()[mag];
    return ((code & 0x80u) != 0u) ? -v : v;
}

std::uint8_t quant_e2m1(float q) {
    static constexpr std::array<float, 8> kGrid = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const std::uint8_t sign = std::signbit(q) ? 0x08u : 0x00u;
    const double a = std::min(static_cast<double>(std::fabs(q)), 6.0);
    std::uint8_t best = 0u;
    double best_dist = std::fabs(static_cast<double>(kGrid[0]) - a);
    for (std::uint8_t c = 1u; c < 8u; ++c) {
        const double dist = std::fabs(static_cast<double>(kGrid[c]) - a);
        if (dist < best_dist || (dist == best_dist && ((c & 1u) == 0u))) {
            best = c;
            best_dist = dist;
        }
    }
    return static_cast<std::uint8_t>(sign | best);
}

std::pair<std::uint8_t, float> pow2_ceil(float p) {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(p);
    const std::int32_t k = static_cast<std::int32_t>((u >> 23u) & 0xFFu) - 127 + (((u & 0x7FFFFFu) != 0u) ? 1 : 0);
    const auto biased = static_cast<std::uint32_t>(k + 127);
    return {static_cast<std::uint8_t>(biased), std::bit_cast<float>(biased << 23u)};
}

std::vector<std::uint8_t> ref_pack_swa_row(std::span<const std::uint16_t> bf16_row) {
    REQUIRE(bf16_row.size() == 512u);
    std::vector<std::uint8_t> out(528u, 0u);
    for (std::size_t b = 0; b < 16u; ++b) {
        float amax = 0.0f;
        for (std::size_t i = 0; i < 32u; ++i) {
            amax = std::max(amax, std::fabs(amiom::BFloat16{bf16_row[b * 32u + i]}.to_float()));
        }
        const auto [scale_byte, s] = pow2_ceil(std::max(amax, 1e-4f) * static_cast<float>(1.0 / 448.0));
        out[512u + b] = scale_byte;
        for (std::size_t i = 0; i < 32u; ++i) {
            const float x = amiom::BFloat16{bf16_row[b * 32u + i]}.to_float();
            out[b * 32u + i] = quant_e4m3_satfinite(x / s);
        }
    }
    return out;
}

std::vector<std::uint8_t> ref_pack_compressed_row(std::span<const std::uint16_t> bf16_row) {
    REQUIRE(bf16_row.size() == 512u);
    std::vector<std::uint8_t> out(288u, 0u);
    for (std::size_t b = 0; b < 32u; ++b) {
        float amax = 0.0f;
        for (std::size_t i = 0; i < 16u; ++i) {
            amax = std::max(amax, std::fabs(amiom::BFloat16{bf16_row[b * 16u + i]}.to_float()));
        }
        const float floored = std::max(amax, 6.0f * std::ldexp(1.0f, -9));
        const std::uint8_t scale_byte = quant_e4m3_satfinite(floored / 6.0f);
        const float s = e4m3_to_f32(scale_byte);
        out[256u + b] = scale_byte;
        for (std::size_t i = 0; i < 16u; i += 2u) {
            const float x0 = amiom::BFloat16{bf16_row[b * 16u + i]}.to_float();
            const float x1 = amiom::BFloat16{bf16_row[b * 16u + i + 1u]}.to_float();
            const std::uint8_t c0 = quant_e2m1(x0 / s);
            const std::uint8_t c1 = quant_e2m1(x1 / s);
            out[b * 8u + i / 2u] = static_cast<std::uint8_t>((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4u));
        }
    }
    return out;
}

std::vector<std::uint8_t> ref_pack_index_k_row(std::span<const std::uint16_t> bf16_row) {
    REQUIRE(bf16_row.size() == 128u);
    std::vector<std::uint8_t> out(68u, 0u);
    for (std::size_t b = 0; b < 4u; ++b) {
        float amax = 0.0f;
        for (std::size_t i = 0; i < 32u; ++i) {
            amax = std::max(amax, std::fabs(amiom::BFloat16{bf16_row[b * 32u + i]}.to_float()));
        }
        const float floored = std::max(amax, 6.0f * std::ldexp(1.0f, -126));
        const auto [scale_byte, s] = pow2_ceil(floored * static_cast<float>(1.0 / 6.0));
        out[64u + b] = scale_byte;
        for (std::size_t i = 0; i < 32u; i += 2u) {
            const float x0 = amiom::BFloat16{bf16_row[b * 32u + i]}.to_float();
            const float x1 = amiom::BFloat16{bf16_row[b * 32u + i + 1u]}.to_float();
            const std::uint8_t c0 = quant_e2m1(x0 / s);
            const std::uint8_t c1 = quant_e2m1(x1 / s);
            out[b * 16u + i / 2u] = static_cast<std::uint8_t>((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4u));
        }
    }
    return out;
}

float ref_softmax_pool_fp64(float kv0, float s0, float kv1, float s1) {
    const double cs0 = std::max(static_cast<double>(s0), -static_cast<double>(FLT_MAX));
    const double ds1 = static_cast<double>(s1);
    const double m = std::max(cs0, ds1);
    const double e0 = std::exp(cs0 - m);
    const double e1 = std::exp(ds1 - m);
    const double denom = e0 + e1;
    return static_cast<float>((e0 / denom) * static_cast<double>(kv0) + (e1 / denom) * static_cast<double>(kv1));
}

std::vector<std::uint16_t> make_bf16_pattern(std::size_t rows, std::size_t cols, float scale, float phase) {
    std::vector<std::uint16_t> out(rows * cols);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const float v = scale * std::sin(0.13f * static_cast<float>(r * 19u + c) + phase) +
                            0.25f * std::cos(0.07f * static_cast<float>(c) - static_cast<float>(r));
            out[r * cols + c] = amiom::BFloat16::from_float_rne(v).bits;
        }
    }
    return out;
}

void poison_bf16_row(std::vector<std::uint16_t>& data, std::size_t row, std::size_t cols) {
    for (std::size_t c = 0; c < cols; ++c) {
        data[row * cols + c] = 0x7FC1u;  // quiet NaN in BF16
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("kv_cache public header compiles alongside indexer_score.hpp with expected defaults") {
        CHECK(amiom::ops::kIndexerKFp4RowBytes == 68u);

        const KvCacheConfig cfg{};
        CHECK(cfg.world_size == 4);
        CHECK(cfg.max_sessions == 1);
        CHECK(cfg.context_length == 0);
        CHECK(cfg.chunk_tokens == 2048);
        CHECK(cfg.mode == KvMode::CompactFp4Fp8);

        const RestorePointLayout layout{};
        CHECK(layout.kv_format == 2u);
        CHECK(layout.cache_block_tokens == 512);
        CHECK(layout.swa_restore_layers == 40);
        CHECK(layout.swa_ring_positions == 127);
        CHECK(layout.swa_row_bytes == 528u);
        CHECK(layout.compressor_carry_bytes == 4096u);
        CHECK(layout.engram_history_tokens == 3);
        CHECK(layout.dspark_tap_rows == 128);
    }

    TEST_CASE("KvCacheConfig validation rejects invalid world_size, sessions, context, devices, and compact dims") {
        const ModelArgs args = make_ds41_args();
        DummyDeviceSlots slots;
        Device* d0 = slots.ptr(0);
        Device* d1 = slots.ptr(1);
        Device* d2 = slots.ptr(2);
        Device* d3 = slots.ptr(3);
        std::array<Device*, 1> one{d0};
        std::array<Device*, 2> two{d0, d1};
        std::array<Device*, 3> three{d0, d1, d2};
        std::array<Device*, 4> four{d0, d1, d2, d3};

        // Valid configurations (world_size 1 and 4, sessions 1 and 16, both modes).
        CHECK_NOTHROW(validate_kv_cache_config(
            args, one, KvCacheConfig{.world_size = 1, .max_sessions = 1, .context_length = 4096}));
        CHECK_NOTHROW(validate_kv_cache_config(
            args,
            four,
            KvCacheConfig{.world_size = 4, .max_sessions = 16, .context_length = 262'144, .mode = KvMode::Bf16Debug}));

        // Unsupported world_size values.
        CHECK_THROWS_AS(
            validate_kv_cache_config(args, {}, KvCacheConfig{.world_size = 0, .max_sessions = 1, .context_length = 64}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            validate_kv_cache_config(
                args, two, KvCacheConfig{.world_size = 2, .max_sessions = 1, .context_length = 64}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            validate_kv_cache_config(
                args, three, KvCacheConfig{.world_size = 3, .max_sessions = 1, .context_length = 64}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            validate_kv_cache_config(
                args, four, KvCacheConfig{.world_size = 8, .max_sessions = 1, .context_length = 64}),
            std::invalid_argument);

        // max_sessions outside [1, 16].
        CHECK_THROWS_AS(
            validate_kv_cache_config(
                args, one, KvCacheConfig{.world_size = 1, .max_sessions = 0, .context_length = 64}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            validate_kv_cache_config(
                args, one, KvCacheConfig{.world_size = 1, .max_sessions = -1, .context_length = 64}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            validate_kv_cache_config(
                args, one, KvCacheConfig{.world_size = 1, .max_sessions = 17, .context_length = 64}),
            std::invalid_argument);

        // Non-positive context_length and chunk_tokens.
        CHECK_THROWS_AS(
            validate_kv_cache_config(args, one, KvCacheConfig{.world_size = 1, .max_sessions = 1, .context_length = 0}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            validate_kv_cache_config(
                args, one, KvCacheConfig{.world_size = 1, .max_sessions = 1, .context_length = -128}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            validate_kv_cache_config(
                args, one, KvCacheConfig{.world_size = 1, .max_sessions = 1, .context_length = 64, .chunk_tokens = 0}),
            std::invalid_argument);

        // Device count mismatch, null device, duplicate device.
        CHECK_THROWS_AS(
            validate_kv_cache_config(args, {}, KvCacheConfig{.world_size = 1, .max_sessions = 1, .context_length = 64}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            validate_kv_cache_config(
                args, four, KvCacheConfig{.world_size = 1, .max_sessions = 1, .context_length = 64}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            validate_kv_cache_config(
                args, one, KvCacheConfig{.world_size = 4, .max_sessions = 1, .context_length = 64}),
            std::invalid_argument);
        std::array<Device*, 4> with_null{d0, d1, nullptr, d3};
        CHECK_THROWS_AS(
            validate_kv_cache_config(
                args, with_null, KvCacheConfig{.world_size = 4, .max_sessions = 1, .context_length = 64}),
            std::invalid_argument);
        std::array<Device*, 4> with_dup{d0, d1, d0, d3};
        CHECK_THROWS_AS(
            validate_kv_cache_config(
                args, with_dup, KvCacheConfig{.world_size = 4, .max_sessions = 1, .context_length = 64}),
            std::invalid_argument);

        // Invalid mode enum.
        // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange) -- deliberate invalid enum value test
        const auto invalid_mode = static_cast<KvMode>(99);
        CHECK_THROWS_AS(
            validate_kv_cache_config(
                args,
                one,
                KvCacheConfig{
                    .world_size = 1,
                    .max_sessions = 1,
                    .context_length = 64,
                    .mode = invalid_mode,
                }),
            std::invalid_argument);

        // CompactFp4Fp8 requires head_dim == 512 and index_head_dim == 128; Bf16Debug allows smaller dims.
        ModelArgs bad_head = args;
        bad_head.head_dim = 256;
        CHECK_THROWS_AS(
            validate_kv_cache_config(
                bad_head,
                one,
                KvCacheConfig{.world_size = 1, .max_sessions = 1, .context_length = 64, .mode = KvMode::CompactFp4Fp8}),
            std::invalid_argument);
        CHECK_NOTHROW(validate_kv_cache_config(
            bad_head,
            one,
            KvCacheConfig{.world_size = 1, .max_sessions = 1, .context_length = 64, .mode = KvMode::Bf16Debug}));

        ModelArgs bad_idx = args;
        bad_idx.index_head_dim = 64;
        CHECK_THROWS_AS(
            validate_kv_cache_config(
                bad_idx,
                one,
                KvCacheConfig{.world_size = 1, .max_sessions = 1, .context_length = 64, .mode = KvMode::CompactFp4Fp8}),
            std::invalid_argument);
        CHECK_NOTHROW(validate_kv_cache_config(
            bad_idx,
            one,
            KvCacheConfig{.world_size = 1, .max_sessions = 1, .context_length = 64, .mode = KvMode::Bf16Debug}));
    }

    TEST_CASE("40-layer DS4.1 byte ledger, RestorePointLayout, and slice alignment in CompactFp4Fp8 and Bf16Debug") {
        const ModelArgs args = make_ds41_args();
        DummyDeviceSlots slots;
        std::array<Device*, 1> one{slots.ptr(0)};

        // Use odd single-session context_length = 10 so 10 * 68 = 680 is not 16-byte aligned,
        // verifying explicit 16-byte inter-source slice alignment in index_k_slices.
        const KvCachePlan compact = plan_kv_cache_layout(
            args,
            one,
            KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 10,
                .chunk_tokens = 32,
                .mode = KvMode::CompactFp4Fp8,
            });
        CHECK(compact.kv_format == 2u);
        CHECK(compact.bytes_per_token_global_index == doctest::Approx(890.0));
        CHECK(compact.bytes_per_token_global_index <= 890.0);
        CHECK(compact.swa_row_bytes == 528u);
        CHECK(compact.compressed_kv_row_bytes == 288u);
        CHECK(compact.index_k_row_bytes == 68u);
        CHECK(compact.compressor_state_bytes == 4096u);
        CHECK(compact.kv_reach_lag == 2413);

        // RestorePointLayout (user-approved Q1: all 40 SWA layers L0..39 = 2,682,240 B = 2.56 MiB/seq).
        const RestorePointLayout& rpl_c = compact.restore_point_layout;
        CHECK(rpl_c.kv_format == 2u);
        CHECK(rpl_c.cache_block_tokens == 512);
        CHECK(rpl_c.cache_block_bytes == 455'680u);
        CHECK(rpl_c.cache_block_bytes <= 512u * 890u);
        CHECK(rpl_c.swa_restore_layers == 40);
        CHECK(rpl_c.swa_ring_positions == 127);
        CHECK(rpl_c.swa_row_bytes == 528u);
        CHECK(
            static_cast<std::size_t>(rpl_c.swa_restore_layers) * static_cast<std::size_t>(rpl_c.swa_ring_positions) *
                rpl_c.swa_row_bytes ==
            2'682'240u);
        CHECK(rpl_c.compressor_carry_bytes == 4096u);
        CHECK(rpl_c.engram_history_tokens == 3);
        CHECK(rpl_c.dspark_tap_rows == 128);
        CHECK(rpl_c.dspark_tap_bytes == 3'932'160u);  // 128 * 3 * 5120 * 2 = 3.75 MiB

        // Slice counts, dtypes, shapes, and 16-byte alignment across all 4 slabs.
        REQUIRE(compact.swa_slices.size() == 40u);
        for (const auto& s : compact.swa_slices) {
            CHECK(s.byte_offset % 16u == 0u);
            CHECK(s.rows == 160u);  // 128 + max(32, 32)
            CHECK(s.cols == 528u);
            CHECK(s.dtype == DataType::U8);
            CHECK(s.byte_size == 160u * 528u);
        }
        REQUIRE(compact.compressed_slices.size() == 5u);
        CHECK(compact.compressed_slices[0].byte_size == 0u);  // window-only group (L0, L1)
        for (std::size_t g = 1u; g < compact.compressed_slices.size(); ++g) {
            CHECK(compact.compressed_slices[g].byte_offset % 16u == 0u);
            CHECK(compact.compressed_slices[g].cols == 288u);
            CHECK(compact.compressed_slices[g].dtype == DataType::U8);
        }
        REQUIRE(compact.index_k_slices.size() == 4u);  // sources {2, 8, 14, 20}
        CHECK(compact.index_k_slices[0].rows == 5u);   // ceil(10 / 2)
        CHECK(compact.index_k_slices[3].rows == 10u);  // ceil(10 / 1)
        for (const auto& s : compact.index_k_slices) {
            CHECK(s.byte_offset % 16u == 0u);
            CHECK(s.cols == 68u);
            CHECK(s.dtype == DataType::U8);
        }
        // Source 0 has 5 * 68 = 340 bytes -> next source must round up to 352 (16-byte aligned).
        CHECK(compact.index_k_slices[1].byte_offset == 352u);
        REQUIRE(compact.compressor_state_slices.size() == 3u);  // ratio-2 sources {2, 8, 14}
        CHECK(compact.kv_source_to_comp_slot[2] == 0);
        CHECK(compact.kv_source_to_comp_slot[8] == 1);
        CHECK(compact.kv_source_to_comp_slot[14] == 2);
        CHECK(compact.kv_source_to_comp_slot[20] == -1);
        for (const auto& s : compact.compressor_state_slices) {
            CHECK(s.byte_offset % 16u == 0u);
            CHECK(s.rows == 32u);  // kCompressorCarrySlotsPerSession * max_sessions
            CHECK(s.cols == 1024u);
            CHECK(s.dtype == DataType::F32);
            CHECK(s.byte_size == 32u * 4096u);
        }

        // Bf16Debug ledger (kv_format = 1, 3,200 B/tok).
        const KvCachePlan bf16 = plan_kv_cache_layout(
            args,
            one,
            KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 10,
                .chunk_tokens = 32,
                .mode = KvMode::Bf16Debug,
            });
        CHECK(bf16.kv_format == 1u);
        CHECK(bf16.bytes_per_token_global_index == doctest::Approx(3200.0));
        CHECK(bf16.swa_row_bytes == 1024u);
        CHECK(bf16.compressed_kv_row_bytes == 1024u);
        CHECK(bf16.index_k_row_bytes == 256u);
        CHECK(bf16.compressor_state_bytes == 4096u);
        CHECK(bf16.restore_point_layout.kv_format == 1u);
        CHECK(bf16.restore_point_layout.cache_block_bytes == 1'638'400u);
        CHECK(bf16.restore_point_layout.swa_restore_layers == 40);
        CHECK(bf16.restore_point_layout.swa_row_bytes == 1024u);
        CHECK(bf16.restore_point_layout.dspark_tap_bytes == 3'932'160u);
        CHECK(bf16.swa_slices[0].dtype == DataType::BF16);
        CHECK(bf16.swa_slices[0].cols == 512u);
        CHECK(bf16.compressed_slices[1].dtype == DataType::BF16);
        CHECK(bf16.compressed_slices[1].cols == 512u);
        CHECK(bf16.index_k_slices[0].dtype == DataType::BF16);
        CHECK(bf16.index_k_slices[0].cols == 128u);
    }

    TEST_CASE("4x1M, 8x500K, and 16x250K capacity sizing matches hardware-and-capacity ledger") {
        const ModelArgs args = make_ds41_args();
        DummyDeviceSlots slots;
        std::array<Device*, 4> four{slots.ptr(0), slots.ptr(1), slots.ptr(2), slots.ptr(3)};
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

        // 4 x 1M (4 * 1,048,576 = 4,194,304 active tokens)
        const KvCachePlan plan_4x1m = plan_kv_cache_layout(
            args,
            four,
            KvCacheConfig{
                .world_size = 4,
                .max_sessions = 4,
                .context_length = 1'048'576,
                .chunk_tokens = 2048,
                .mode = KvMode::CompactFp4Fp8,
            });
        // 10,485,760 rows * (288 + 68) B = 3,732,930,560 B (3.4766 GiB)
        CHECK(plan_4x1m.compressed_slab_bytes == std::size_t{10'485'760} * 288u);
        CHECK(plan_4x1m.index_k_slab_bytes == std::size_t{10'485'760} * 68u);
        // SWA: 40 layers * (4 * 160 + 2176) rows * 528 B = 59,473,920 B
        CHECK(plan_4x1m.swa_slab_bytes == 40u * (4u * 160u + 2176u) * 528u);
        // Compressor carry: 3 ratio-2 sources * (32 * 4) slots * 4096 B = 1,572,864 B
        CHECK(plan_4x1m.compressor_state_slab_bytes == 3u * 128u * 4096u);
        const double gib_4x1m = static_cast<double>(plan_4x1m.total_vram_bytes_per_rank()) / kGiB;
        CHECK(gib_4x1m > 3.48);
        CHECK(gib_4x1m < 3.55);

        // 8 x 500K (8 * 524,288 = 4,194,304 active tokens)
        const KvCachePlan plan_8x500k = plan_kv_cache_layout(
            args,
            four,
            KvCacheConfig{
                .world_size = 4,
                .max_sessions = 8,
                .context_length = 524'288,
                .chunk_tokens = 2048,
                .mode = KvMode::CompactFp4Fp8,
            });
        CHECK(plan_8x500k.compressed_slab_bytes == plan_4x1m.compressed_slab_bytes);
        CHECK(plan_8x500k.index_k_slab_bytes == plan_4x1m.index_k_slab_bytes);
        CHECK(plan_8x500k.swa_slab_bytes == 40u * (8u * 160u + 2176u) * 528u);
        const double gib_8x500k = static_cast<double>(plan_8x500k.total_vram_bytes_per_rank()) / kGiB;
        CHECK(gib_8x500k > gib_4x1m);
        CHECK(gib_8x500k < 3.57);

        // 16 x 250K (16 * 262,144 = 4,194,304 active tokens)
        const KvCachePlan plan_16x250k = plan_kv_cache_layout(
            args,
            four,
            KvCacheConfig{
                .world_size = 4,
                .max_sessions = 16,
                .context_length = 262'144,
                .chunk_tokens = 2048,
                .mode = KvMode::CompactFp4Fp8,
            });
        CHECK(plan_16x250k.compressed_slab_bytes == plan_4x1m.compressed_slab_bytes);
        CHECK(plan_16x250k.index_k_slab_bytes == plan_4x1m.index_k_slab_bytes);
        CHECK(plan_16x250k.swa_slab_bytes == 40u * (16u * 160u + 2176u) * 528u);
        const double gib_16x250k = static_cast<double>(plan_16x250k.total_vram_bytes_per_rank()) / kGiB;
        CHECK(gib_16x250k > gib_8x500k);
        CHECK(gib_16x250k < 3.60);

        // Contrast Bf16Debug on 4 x 1M: 12.50 GiB Global+Index alone.
        const KvCachePlan bf16_4x1m = plan_kv_cache_layout(
            args,
            four,
            KvCacheConfig{
                .world_size = 4,
                .max_sessions = 4,
                .context_length = 1'048'576,
                .chunk_tokens = 2048,
                .mode = KvMode::Bf16Debug,
            });
        CHECK(bf16_4x1m.compressed_slab_bytes + bf16_4x1m.index_k_slab_bytes == std::size_t{10'485'760} * 1280u);
        CHECK(
            static_cast<double>(bf16_4x1m.compressed_slab_bytes + bf16_4x1m.index_k_slab_bytes) / kGiB ==
            doctest::Approx(12.5));
    }

    TEST_CASE("KvReach skip lag, transitions, and compressor reset slot payload") {
        const ModelArgs args = make_ds41_args();
        // 40-layer DS4.1: exact_tail = 1 + (40 - 20) * 127 = 2541 -> lag = 2541 - 128 = 2413.
        CHECK(compute_kv_reach_lag(args) == 2413);

        // Model with no ratio-1 skip layout yields lag = 0.
        ModelArgs no_r1 = args;
        std::fill(no_r1.compress_ratios.begin(), no_r1.compress_ratios.end(), 2);
        CHECK(compute_kv_reach_lag(no_r1) == 0);

        // KvReach transitions with lag = 2413 across 4 sessions.
        KvReach reach(4, 2176, compute_kv_reach_lag(args));
        reach.fed(0, 2048, true);
        CHECK(reach.position(0) == 2048);
        // bound(2048 + 2413) = 2048 + 2413 + 127 = 4588 (unreadable inside skipped cone)
        CHECK(reach.point_reach(0) == 2048 + 2413 + 127);
        CHECK_THROWS_AS((void)reach.source(0, 2048), std::invalid_argument);

        // Non-skipped chunk of 2560 rows covers the 2541-row exact tail cone; final prompt position is readable.
        reach.fed(0, 2560, false);
        CHECK(reach.position(0) == 4608);
        CHECK(reach.source(0, 4608) == KvRingSel::own);

        // Multi-session chunk handoff and restore/reset lifecycle.
        reach.fed(1, 2048, false);
        CHECK(reach.source(1, 0) == KvRingSel::chunk);
        CHECK(reach.source(1, 2048) == KvRingSel::own);
        reach.restored(1, 3000, true);
        CHECK(reach.position(1) == 3000);
        CHECK(reach.point_reach(1) == 3000);
        reach.reset(1);
        CHECK(reach.position(1) == 0);
        CHECK(reach.point_reach(1) == 0);

        // Compressor reset slot payload: head_dim zeros followed by head_dim -inf per slot.
        const std::vector<float> slots = make_compressor_reset_slots(512u, 2u);
        REQUIRE(slots.size() == 2u * 1024u);
        for (std::size_t s = 0; s < 2u; ++s) {
            const std::size_t base = s * 1024u;
            for (std::size_t d = 0; d < 512u; ++d) {
                CHECK(slots[base + d] == 0.0f);
                CHECK(std::isinf(slots[base + 512u + d]));
                CHECK(std::signbit(slots[base + 512u + d]));
            }
        }
        CHECK_THROWS_AS((void)make_compressor_reset_slots(0u, 2u), std::invalid_argument);
    }
}

TEST_SUITE("device") {
    TEST_CASE("device kv_cache alloc: pools, views, alignment, VRAM ledger, and KvCacheScratch") {
        Device dev(0);
        const ModelArgs args = make_ds41_args();

        // CompactFp4Fp8 (kv_format = 2)
        {
            const std::size_t vram_before = dev.allocated_bytes();
            const amiom::model::KvCache cache(
                args,
                std::vector<Device*>{&dev},
                KvCacheConfig{
                    .world_size = 1,
                    .max_sessions = 2,
                    .context_length = 128,
                    .chunk_tokens = 64,
                    .mode = KvMode::CompactFp4Fp8,
                });
            const std::size_t vram_after = dev.allocated_bytes();
            CHECK(vram_after - vram_before == cache.total_vram_bytes(0));
            CHECK(cache.kv_format() == 2u);
            CHECK(cache.mode() == KvMode::CompactFp4Fp8);
            CHECK(cache.bytes_per_token_global_index() == doctest::Approx(890.0));
            CHECK(cache.bytes_per_token_global_index() <= 890.0);
            CHECK(cache.swa_row_bytes() == 528u);
            CHECK(cache.compressed_kv_row_bytes() == 288u);
            CHECK(cache.index_k_row_bytes() == 68u);
            CHECK(cache.compressor_state_bytes() == 4096u);
            CHECK(cache.restore_point_layout().swa_restore_layers == 40);
            CHECK(cache.restore_point_layout().cache_block_bytes == 455'680u);
            CHECK(cache.restore_point_layout().dspark_tap_bytes == 3'932'160u);

            // Views must be zero-copy and 16-byte aligned.
            const std::size_t before_views = dev.allocated_bytes();
            const amiom::Tensor swa0 = cache.swa_ring(0, 0);
            const amiom::Tensor swa39 = cache.swa_ring(0, 39);
            CHECK(swa0.buffer().get() == swa39.buffer().get());
            CHECK(swa0.shape() == amiom::Shape{512u, 528u});  // 2 * 160 + (128 + 64)
            CHECK(swa0.dtype() == DataType::U8);
            CHECK(swa0.layout() == amiom::StorageLayout::RowMajor);
            CHECK(reinterpret_cast<std::uintptr_t>(swa0.data()) % 16u == 0u);
            CHECK(reinterpret_cast<std::uintptr_t>(swa39.data()) % 16u == 0u);
            CHECK(swa39.byte_offset() == 39u * swa0.byte_size());

            // Compressed KV views: group 0 is window-only (rejected), groups 1..4 are valid.
            CHECK_THROWS_AS((void)cache.compressed_kv(0, 0), std::invalid_argument);
            CHECK_THROWS_AS((void)cache.compressed_kv(0, 5), std::invalid_argument);
            const amiom::Tensor c1 = cache.compressed_kv(0, 1);
            const amiom::Tensor c4 = cache.compressed_kv(0, 4);
            CHECK(c1.buffer().get() == c4.buffer().get());
            CHECK(c1.shape() == amiom::Shape{128u, 288u});  // 2 sessions * align64(128/2)
            CHECK(c4.shape() == amiom::Shape{256u, 288u});  // 2 sessions * align64(128/1)
            CHECK(c1.dtype() == DataType::U8);
            CHECK(reinterpret_cast<std::uintptr_t>(c1.data()) % 16u == 0u);
            CHECK(reinterpret_cast<std::uintptr_t>(c4.data()) % 16u == 0u);

            // Index K views: sources {2, 8, 14, 20}, 68 B/row, 16-byte aligned slices.
            CHECK_THROWS_AS((void)cache.index_k(0, 0), std::invalid_argument);
            CHECK_THROWS_AS((void)cache.index_k(0, 3), std::invalid_argument);
            const amiom::Tensor k2 = cache.index_k(0, 2);
            const amiom::Tensor k20 = cache.index_k(0, 20);
            CHECK(k2.buffer().get() == k20.buffer().get());
            CHECK(k2.shape() == amiom::Shape{128u, 68u});
            CHECK(k20.shape() == amiom::Shape{256u, 68u});
            CHECK(k2.dtype() == DataType::U8);
            CHECK(reinterpret_cast<std::uintptr_t>(k2.data()) % 16u == 0u);
            CHECK(reinterpret_cast<std::uintptr_t>(k20.data()) % 16u == 0u);

            // Compressor state views: ratio-2 sources {2, 8, 14} only; layer 20 is ratio-1 (rejected).
            CHECK_THROWS_AS((void)cache.compressor_state(0, 0), std::invalid_argument);
            CHECK_THROWS_AS((void)cache.compressor_state(0, 20), std::invalid_argument);
            for (int src : {2, 8, 14}) {
                const amiom::Tensor st = cache.compressor_state(0, src);
                CHECK(st.shape() == amiom::Shape{64u, 1024u});
                CHECK(st.dtype() == DataType::F32);
                CHECK(reinterpret_cast<std::uintptr_t>(st.data()) % 16u == 0u);
                const auto host_st = st.to_vector<float>();
                REQUIRE(host_st.size() == 64u * 1024u);
                for (std::size_t s = 0; s < 64u; ++s) {
                    for (std::size_t d = 0; d < 512u; ++d) {
                        CHECK(host_st[s * 1024u + d] == 0.0f);
                        CHECK(std::isinf(host_st[s * 1024u + 512u + d]));
                        CHECK(std::signbit(host_st[s * 1024u + 512u + d]));
                    }
                }
            }

            // Invalid rank checks.
            CHECK_THROWS_AS((void)cache.total_vram_bytes(-1), std::invalid_argument);
            CHECK_THROWS_AS((void)cache.total_vram_bytes(1), std::invalid_argument);
            CHECK_THROWS_AS((void)cache.swa_ring(1, 0), std::invalid_argument);
            CHECK_THROWS_AS((void)cache.swa_ring(0, 40), std::invalid_argument);

            CHECK(dev.allocated_bytes() == before_views);
        }

        // KvCacheScratch::allocate in CompactFp4Fp8 vs Bf16Debug.
        {
            CHECK_THROWS_AS(
                (void)amiom::model::KvCacheScratch::allocate(dev, 0u, KvMode::CompactFp4Fp8), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)amiom::model::KvCacheScratch::allocate(dev, 0u, KvMode::Bf16Debug), std::invalid_argument);

            const auto compact_scratch = amiom::model::KvCacheScratch::allocate(dev, 32u, KvMode::CompactFp4Fp8);
            CHECK(compact_scratch.swa_packed.shape() == amiom::Shape{32u, 528u});
            CHECK(compact_scratch.swa_packed.dtype() == DataType::U8);
            CHECK(compact_scratch.compressed_packed.shape() == amiom::Shape{32u, 288u});
            CHECK(compact_scratch.compressed_packed.dtype() == DataType::U8);
            CHECK(compact_scratch.index_k_packed.shape() == amiom::Shape{32u, 68u});
            CHECK(compact_scratch.index_k_packed.dtype() == DataType::U8);

            const std::size_t before_bf16_scratch = dev.allocated_bytes();
            const auto bf16_scratch = amiom::model::KvCacheScratch::allocate(dev, 32u, KvMode::Bf16Debug);
            CHECK_FALSE(bf16_scratch.swa_packed.buffer());
            CHECK_FALSE(bf16_scratch.compressed_packed.buffer());
            CHECK_FALSE(bf16_scratch.index_k_packed.buffer());
            CHECK(dev.allocated_bytes() == before_bf16_scratch);
        }

        // Bf16Debug (kv_format = 1)
        {
            const std::size_t vram_before = dev.allocated_bytes();
            const amiom::model::KvCache cache_bf16(
                args,
                std::vector<Device*>{&dev},
                KvCacheConfig{
                    .world_size = 1,
                    .max_sessions = 2,
                    .context_length = 128,
                    .chunk_tokens = 64,
                    .mode = KvMode::Bf16Debug,
                });
            CHECK(dev.allocated_bytes() - vram_before == cache_bf16.total_vram_bytes(0));
            CHECK(cache_bf16.kv_format() == 1u);
            CHECK(cache_bf16.bytes_per_token_global_index() == doctest::Approx(3200.0));
            CHECK(cache_bf16.swa_ring(0, 0).shape() == amiom::Shape{512u, 512u});
            CHECK(cache_bf16.swa_ring(0, 0).dtype() == DataType::BF16);
            CHECK(cache_bf16.compressed_kv(0, 1).shape() == amiom::Shape{128u, 512u});
            CHECK(cache_bf16.compressed_kv(0, 1).dtype() == DataType::BF16);
            CHECK(cache_bf16.index_k(0, 20).shape() == amiom::Shape{256u, 128u});
            CHECK(cache_bf16.index_k(0, 20).dtype() == DataType::BF16);
            CHECK(cache_bf16.compressor_state(0, 2).shape() == amiom::Shape{64u, 1024u});
            CHECK(cache_bf16.compressor_state(0, 2).dtype() == DataType::F32);
        }
    }

    TEST_CASE("device kv_cache alloc reset_session resets only target session carry and KvReach") {
        Device dev(0);
        const ModelArgs args = make_ds41_args();
        amiom::model::KvCache cache(
            args,
            std::vector<Device*>{&dev},
            KvCacheConfig{
                .world_size = 1,
                .max_sessions = 2,
                .context_length = 4096,
                .chunk_tokens = 2048,
                .mode = KvMode::CompactFp4Fp8,
            });

        // Fill all 64 carry slots across all 3 ratio-2 sources with sentinel 42.5f.
        const std::vector<float> sentinel(std::size_t{64} * 1024u, 42.5f);
        for (int src : {2, 8, 14}) {
            amiom::Tensor st = cache.compressor_state(0, src);
            amiom::copy_to_device(dev.compute_stream(), std::as_bytes(std::span<const float>{sentinel}), st, 0);
        }
        dev.compute_stream().synchronize();

        cache.on_step_fed(0, 2048, false);
        cache.on_step_fed(1, 2048, true);
        CHECK(cache.session_position(0) == 2048);
        CHECK(cache.session_position(1) == 2048);
        CHECK(cache.point_reach(1) == 2048 + 2413 + 127);

        const std::size_t before_reset = dev.allocated_bytes();
        cache.reset_session(1, &dev.compute_stream());
        dev.compute_stream().synchronize();
        CHECK(dev.allocated_bytes() == before_reset);

        // Session 1 reset; session 0 untouched.
        CHECK(cache.session_position(1) == 0);
        CHECK(cache.point_reach(1) == 0);
        CHECK(cache.session_position(0) == 2048);

        for (int src : {2, 8, 14}) {
            const auto host_st = cache.compressor_state(0, src).to_vector<float>();
            for (std::size_t s = 0; s < 32u; ++s) {
                for (std::size_t i = 0; i < 1024u; ++i) {
                    CHECK(host_st[s * 1024u + i] == 42.5f);
                }
            }
            for (std::size_t s = 32u; s < 64u; ++s) {
                for (std::size_t d = 0; d < 512u; ++d) {
                    CHECK(host_st[s * 1024u + d] == 0.0f);
                    CHECK(std::isinf(host_st[s * 1024u + 512u + d]));
                    CHECK(std::signbit(host_st[s * 1024u + 512u + d]));
                }
            }
        }

        // Restore and ring_source checks + invalid session rejection.
        cache.on_restored(1, 3000, true);
        CHECK(cache.session_position(1) == 3000);
        CHECK(cache.point_reach(1) == 3000);
        CHECK(cache.ring_source(1, 3000) == KvRingSel::own);
        CHECK_THROWS_AS(cache.reset_session(-1), std::invalid_argument);
        CHECK_THROWS_AS(cache.reset_session(2), std::invalid_argument);
    }

    TEST_CASE("device kv_cache write: CompactFp4Fp8 pack+scatter parity, row_offset, and NaN skip isolation") {
        Device dev(0);
        const ModelArgs args = make_ds41_args();
        amiom::model::KvCache cache(
            args,
            std::vector<Device*>{&dev},
            KvCacheConfig{
                .world_size = 1,
                .max_sessions = 2,
                .context_length = 128,
                .chunk_tokens = 64,
                .mode = KvMode::CompactFp4Fp8,
            });
        // Scratch max_rows (16) > batch rows (5) to exercise zero-copy prefix view slicing.
        auto scratch = amiom::model::KvCacheScratch::allocate(dev, 16u, KvMode::CompactFp4Fp8);

        // Pre-fill target destination slices with 0xA5 sentinel to detect any spurious writes.
        constexpr std::uint8_t kSentinel = 0xA5u;
        amiom::Tensor swa_dst = cache.swa_ring(0, 7);
        amiom::Tensor comp_dst = cache.compressed_kv(0, 2);  // group 2 -> kv_source 8
        amiom::Tensor idx_dst = cache.index_k(0, 8);
        {
            const std::vector<std::uint8_t> fill_swa(swa_dst.byte_size(), kSentinel);
            const std::vector<std::uint8_t> fill_comp(comp_dst.byte_size(), kSentinel);
            const std::vector<std::uint8_t> fill_idx(idx_dst.byte_size(), kSentinel);
            amiom::copy_to_device(dev.compute_stream(), std::as_bytes(std::span{fill_swa}), swa_dst, 0);
            amiom::copy_to_device(dev.compute_stream(), std::as_bytes(std::span{fill_comp}), comp_dst, 0);
            amiom::copy_to_device(dev.compute_stream(), std::as_bytes(std::span{fill_idx}), idx_dst, 0);
            dev.compute_stream().synchronize();
        }

        constexpr std::size_t kRows = 5u;
        constexpr std::int64_t kRowOffset = 10;
        const std::vector<std::int32_t> h_row_ids = {2, amiom::ops::kSkipRow, 5, amiom::ops::kSkipRow, 0};

        auto h_swa = make_bf16_pattern(kRows, 512u, 3.5f, 0.2f);
        auto h_comp = make_bf16_pattern(kRows, 512u, 2.25f, 1.1f);
        auto h_idx = make_bf16_pattern(kRows, 128u, 1.75f, 2.3f);
        poison_bf16_row(h_swa, 1u, 512u);
        poison_bf16_row(h_swa, 3u, 512u);
        poison_bf16_row(h_comp, 1u, 512u);
        poison_bf16_row(h_comp, 3u, 512u);
        poison_bf16_row(h_idx, 1u, 128u);
        poison_bf16_row(h_idx, 3u, 128u);

        const amiom::Tensor d_row_ids =
            amiom::Tensor::from_vector<std::int32_t>(h_row_ids, amiom::Shape{kRows}, DataType::I32, dev);
        const amiom::Tensor d_swa =
            amiom::Tensor::from_vector<std::uint16_t>(h_swa, amiom::Shape{kRows, 512u}, DataType::BF16, dev);
        const amiom::Tensor d_comp =
            amiom::Tensor::from_vector<std::uint16_t>(h_comp, amiom::Shape{kRows, 512u}, DataType::BF16, dev);
        const amiom::Tensor d_idx =
            amiom::Tensor::from_vector<std::uint16_t>(h_idx, amiom::Shape{kRows, 128u}, DataType::BF16, dev);

        const std::size_t vram_before_write = dev.allocated_bytes();
        cache.write_swa_kv(0, 7, d_swa, d_row_ids, kRowOffset, scratch);
        cache.write_compressed_kv(0, 8, d_comp, d_row_ids, kRowOffset, scratch);
        cache.write_index_k(0, 8, d_idx, d_row_ids, kRowOffset, scratch);
        dev.compute_stream().synchronize();
        CHECK(dev.allocated_bytes() == vram_before_write);

        // Build expected destination slabs on host.
        std::vector<std::uint8_t> exp_swa(swa_dst.byte_size(), kSentinel);
        std::vector<std::uint8_t> exp_comp(comp_dst.byte_size(), kSentinel);
        std::vector<std::uint8_t> exp_idx(idx_dst.byte_size(), kSentinel);
        for (std::size_t r = 0; r < kRows; ++r) {
            if (h_row_ids[r] == amiom::ops::kSkipRow) {
                continue;
            }
            const std::size_t dst_row = static_cast<std::size_t>(h_row_ids[r] + kRowOffset);
            const auto p_swa = ref_pack_swa_row(std::span<const std::uint16_t>{h_swa.data() + r * 512u, 512u});
            const auto p_comp = ref_pack_compressed_row(std::span<const std::uint16_t>{h_comp.data() + r * 512u, 512u});
            const auto p_idx = ref_pack_index_k_row(std::span<const std::uint16_t>{h_idx.data() + r * 128u, 128u});
            std::copy(p_swa.begin(), p_swa.end(), exp_swa.begin() + static_cast<std::ptrdiff_t>(dst_row * 528u));
            std::copy(p_comp.begin(), p_comp.end(), exp_comp.begin() + static_cast<std::ptrdiff_t>(dst_row * 288u));
            std::copy(p_idx.begin(), p_idx.end(), exp_idx.begin() + static_cast<std::ptrdiff_t>(dst_row * 68u));
        }

        CHECK(swa_dst.to_vector<std::uint8_t>() == exp_swa);
        CHECK(comp_dst.to_vector<std::uint8_t>() == exp_comp);
        CHECK(idx_dst.to_vector<std::uint8_t>() == exp_idx);

        // Error checks: batch exceeding scratch capacity, invalid kv_source, invalid layer.
        auto tiny_scratch = amiom::model::KvCacheScratch::allocate(dev, 2u, KvMode::CompactFp4Fp8);
        CHECK_THROWS_AS(cache.write_swa_kv(0, 7, d_swa, d_row_ids, 0, tiny_scratch), std::invalid_argument);
        CHECK_THROWS_AS(cache.write_compressed_kv(0, 8, d_comp, d_row_ids, 0, tiny_scratch), std::invalid_argument);
        CHECK_THROWS_AS(cache.write_index_k(0, 8, d_idx, d_row_ids, 0, tiny_scratch), std::invalid_argument);
        CHECK_THROWS_AS(cache.write_compressed_kv(0, 0, d_comp, d_row_ids, 0, scratch), std::invalid_argument);
        CHECK_THROWS_AS(cache.write_index_k(0, 1, d_idx, d_row_ids, 0, scratch), std::invalid_argument);
    }

    TEST_CASE("device kv_cache write: Bf16Debug direct scatter parity and NaN skip isolation") {
        Device dev(0);
        const ModelArgs args = make_ds41_args();
        amiom::model::KvCache cache(
            args,
            std::vector<Device*>{&dev},
            KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 64,
                .chunk_tokens = 32,
                .mode = KvMode::Bf16Debug,
            });
        auto scratch = amiom::model::KvCacheScratch::allocate(dev, 8u, KvMode::Bf16Debug);

        constexpr std::uint16_t kSentinel = 0x5A5Au;
        amiom::Tensor swa_dst = cache.swa_ring(0, 0);
        amiom::Tensor comp_dst = cache.compressed_kv(0, 4);  // group 4 -> kv_source 20
        amiom::Tensor idx_dst = cache.index_k(0, 20);
        {
            const std::vector<std::uint16_t> fill_swa(swa_dst.numel(), kSentinel);
            const std::vector<std::uint16_t> fill_comp(comp_dst.numel(), kSentinel);
            const std::vector<std::uint16_t> fill_idx(idx_dst.numel(), kSentinel);
            amiom::copy_to_device(dev.compute_stream(), std::as_bytes(std::span{fill_swa}), swa_dst, 0);
            amiom::copy_to_device(dev.compute_stream(), std::as_bytes(std::span{fill_comp}), comp_dst, 0);
            amiom::copy_to_device(dev.compute_stream(), std::as_bytes(std::span{fill_idx}), idx_dst, 0);
            dev.compute_stream().synchronize();
        }

        constexpr std::size_t kRows = 4u;
        constexpr std::int64_t kRowOffset = 4;
        const std::vector<std::int32_t> h_row_ids = {3, amiom::ops::kSkipRow, 0, amiom::ops::kSkipRow};
        auto h_swa = make_bf16_pattern(kRows, 512u, 4.0f, 0.5f);
        auto h_comp = make_bf16_pattern(kRows, 512u, 1.5f, 1.7f);
        auto h_idx = make_bf16_pattern(kRows, 128u, 2.0f, 0.9f);
        poison_bf16_row(h_swa, 1u, 512u);
        poison_bf16_row(h_swa, 3u, 512u);
        poison_bf16_row(h_comp, 1u, 512u);
        poison_bf16_row(h_comp, 3u, 512u);
        poison_bf16_row(h_idx, 1u, 128u);
        poison_bf16_row(h_idx, 3u, 128u);

        const amiom::Tensor d_row_ids =
            amiom::Tensor::from_vector<std::int32_t>(h_row_ids, amiom::Shape{kRows}, DataType::I32, dev);
        const amiom::Tensor d_swa =
            amiom::Tensor::from_vector<std::uint16_t>(h_swa, amiom::Shape{kRows, 512u}, DataType::BF16, dev);
        const amiom::Tensor d_comp =
            amiom::Tensor::from_vector<std::uint16_t>(h_comp, amiom::Shape{kRows, 512u}, DataType::BF16, dev);
        const amiom::Tensor d_idx =
            amiom::Tensor::from_vector<std::uint16_t>(h_idx, amiom::Shape{kRows, 128u}, DataType::BF16, dev);

        const std::size_t vram_before = dev.allocated_bytes();
        cache.write_swa_kv(0, 0, d_swa, d_row_ids, kRowOffset, scratch);
        cache.write_compressed_kv(0, 20, d_comp, d_row_ids, kRowOffset, scratch);
        cache.write_index_k(0, 20, d_idx, d_row_ids, kRowOffset, scratch);
        dev.compute_stream().synchronize();
        CHECK(dev.allocated_bytes() == vram_before);

        std::vector<std::uint16_t> exp_swa(swa_dst.numel(), kSentinel);
        std::vector<std::uint16_t> exp_comp(comp_dst.numel(), kSentinel);
        std::vector<std::uint16_t> exp_idx(idx_dst.numel(), kSentinel);
        for (std::size_t r = 0; r < kRows; ++r) {
            if (h_row_ids[r] == amiom::ops::kSkipRow) {
                continue;
            }
            const std::size_t dst_row = static_cast<std::size_t>(h_row_ids[r] + kRowOffset);
            std::copy_n(h_swa.data() + r * 512u, 512u, exp_swa.data() + dst_row * 512u);
            std::copy_n(h_comp.data() + r * 512u, 512u, exp_comp.data() + dst_row * 512u);
            std::copy_n(h_idx.data() + r * 128u, 128u, exp_idx.data() + dst_row * 128u);
        }
        CHECK(swa_dst.to_vector<std::uint16_t>() == exp_swa);
        CHECK(comp_dst.to_vector<std::uint16_t>() == exp_comp);
        CHECK(idx_dst.to_vector<std::uint16_t>() == exp_idx);
    }

    TEST_CASE("device kv_cache write: pool_compressor fp64 parity, carry reset, and kCompressorSkip NaN isolation") {
        Device dev(0);
        const ModelArgs args = make_ds41_args();
        amiom::model::KvCache cache(
            args,
            std::vector<Device*>{&dev},
            KvCacheConfig{
                .world_size = 1,
                .max_sessions = 2,
                .context_length = 64,
                .chunk_tokens = 32,
                .mode = KvMode::CompactFp4Fp8,
            });

        constexpr std::size_t kDim = 512u;
        constexpr std::int32_t kSkip = amiom::ops::kCompressorSkip;
        constexpr float kOutSentinel = 77.25f;

        // Step A: row 0 writes carry slot 0 (no pool), row 1 is NaN-poisoned skip, row 2 pairs in-batch with row 0.
        std::vector<float> kv_a(3u * kDim);
        std::vector<float> sc_a(3u * kDim);
        for (std::size_t d = 0; d < kDim; ++d) {
            kv_a[0u * kDim + d] = 1.25f * std::sin(0.05f * static_cast<float>(d));
            sc_a[0u * kDim + d] = -0.5f + 0.01f * static_cast<float>(d % 100u);
            kv_a[1u * kDim + d] = std::numeric_limits<float>::quiet_NaN();
            sc_a[1u * kDim + d] = std::numeric_limits<float>::quiet_NaN();
            kv_a[2u * kDim + d] = -2.0f * std::cos(0.07f * static_cast<float>(d));
            sc_a[2u * kDim + d] = 0.75f - 0.02f * static_cast<float>(d % 50u);
        }

        const amiom::Tensor d_kv_a =
            amiom::Tensor::from_vector<float>(kv_a, amiom::Shape{3u, kDim}, DataType::F32, dev);
        const amiom::Tensor d_sc_a =
            amiom::Tensor::from_vector<float>(sc_a, amiom::Shape{3u, kDim}, DataType::F32, dev);
        const std::vector<std::int32_t> pbr_a{kSkip, kSkip, 0};
        const std::vector<std::int32_t> pss_a{kSkip, kSkip, kSkip};
        const std::vector<std::int32_t> wss_a{0, kSkip, kSkip};
        const amiom::Tensor d_pbr_a =
            amiom::Tensor::from_vector<std::int32_t>(pbr_a, amiom::Shape{3u}, DataType::I32, dev);
        const amiom::Tensor d_pss_a =
            amiom::Tensor::from_vector<std::int32_t>(pss_a, amiom::Shape{3u}, DataType::I32, dev);
        const amiom::Tensor d_wss_a =
            amiom::Tensor::from_vector<std::int32_t>(wss_a, amiom::Shape{3u}, DataType::I32, dev);
        const std::vector<float> out_init(3u * kDim, kOutSentinel);
        amiom::Tensor d_out_a = amiom::Tensor::from_vector<float>(out_init, amiom::Shape{3u, kDim}, DataType::F32, dev);

        const std::size_t vram_before = dev.allocated_bytes();
        cache.pool_compressor(0, 14, d_kv_a, d_sc_a, d_pbr_a, d_pss_a, d_wss_a, d_out_a);
        dev.compute_stream().synchronize();
        CHECK(dev.allocated_bytes() == vram_before);

        const auto h_out_a = d_out_a.to_vector<float>();
        for (std::size_t d = 0; d < kDim; ++d) {
            CHECK(h_out_a[0u * kDim + d] == kOutSentinel);
            CHECK(h_out_a[1u * kDim + d] == kOutSentinel);
            const float expected = ref_softmax_pool_fp64(
                kv_a[0u * kDim + d], sc_a[0u * kDim + d], kv_a[2u * kDim + d], sc_a[2u * kDim + d]);
            CHECK(h_out_a[2u * kDim + d] == doctest::Approx(expected).epsilon(1e-5));
        }

        // Step B: row 0 pools against carried slot 0; row 1 pools against fresh reset slot 2 (0.0f, -inf) -> kv_b[1].
        std::vector<float> kv_b(2u * kDim);
        std::vector<float> sc_b(2u * kDim);
        for (std::size_t d = 0; d < kDim; ++d) {
            kv_b[0u * kDim + d] = 0.5f + 0.003f * static_cast<float>(d);
            sc_b[0u * kDim + d] = 0.25f * std::sin(0.03f * static_cast<float>(d));
            kv_b[1u * kDim + d] = -3.125f + 0.01f * static_cast<float>(d);
            sc_b[1u * kDim + d] = -2.5f;
        }
        const amiom::Tensor d_kv_b =
            amiom::Tensor::from_vector<float>(kv_b, amiom::Shape{2u, kDim}, DataType::F32, dev);
        const amiom::Tensor d_sc_b =
            amiom::Tensor::from_vector<float>(sc_b, amiom::Shape{2u, kDim}, DataType::F32, dev);
        const std::vector<std::int32_t> pbr_b{kSkip, kSkip};
        const std::vector<std::int32_t> pss_b{0, 2};
        const std::vector<std::int32_t> wss_b{kSkip, kSkip};
        const amiom::Tensor d_pbr_b =
            amiom::Tensor::from_vector<std::int32_t>(pbr_b, amiom::Shape{2u}, DataType::I32, dev);
        const amiom::Tensor d_pss_b =
            amiom::Tensor::from_vector<std::int32_t>(pss_b, amiom::Shape{2u}, DataType::I32, dev);
        const amiom::Tensor d_wss_b =
            amiom::Tensor::from_vector<std::int32_t>(wss_b, amiom::Shape{2u}, DataType::I32, dev);
        amiom::Tensor d_out_b = amiom::create_device_tensor(amiom::Shape{2u, kDim}, DataType::F32, dev);

        cache.pool_compressor(0, 14, d_kv_b, d_sc_b, d_pbr_b, d_pss_b, d_wss_b, d_out_b);
        dev.compute_stream().synchronize();

        const auto h_out_b = d_out_b.to_vector<float>();
        for (std::size_t d = 0; d < kDim; ++d) {
            const float exp0 = ref_softmax_pool_fp64(
                kv_a[0u * kDim + d], sc_a[0u * kDim + d], kv_b[0u * kDim + d], sc_b[0u * kDim + d]);
            CHECK(h_out_b[0u * kDim + d] == doctest::Approx(exp0).epsilon(1e-5));
            CHECK(h_out_b[1u * kDim + d] == doctest::Approx(kv_b[1u * kDim + d]).epsilon(1e-5));
        }

        // Reset session 0 -> slot 0 becomes (0.0f, -inf), so pooling row 0 against slot 0 yields kv_b[0].
        cache.reset_session(0);
        cache.pool_compressor(0, 14, d_kv_b, d_sc_b, d_pbr_b, d_pss_b, d_wss_b, d_out_b);
        dev.compute_stream().synchronize();
        const auto h_out_after_reset = d_out_b.to_vector<float>();
        for (std::size_t d = 0; d < kDim; ++d) {
            CHECK(h_out_after_reset[0u * kDim + d] == doctest::Approx(kv_b[0u * kDim + d]).epsilon(1e-5));
        }

        // Ratio-1 source (layer 20) rejected by pool_compressor.
        CHECK_THROWS_AS(
            cache.pool_compressor(0, 20, d_kv_b, d_sc_b, d_pbr_b, d_pss_b, d_wss_b, d_out_b), std::invalid_argument);
    }

    TEST_CASE("device kv_cache graph: zero-alloc Graph capture and repeated replay in CompactFp4Fp8 and Bf16Debug") {
        Device dev(0);
        amiom::Stream& stream = dev.compute_stream();
        const ModelArgs args = make_ds41_args();

        for (KvMode mode : {KvMode::CompactFp4Fp8, KvMode::Bf16Debug}) {
            CAPTURE(mode);
            amiom::model::KvCache cache(
                args,
                std::vector<Device*>{&dev},
                KvCacheConfig{
                    .world_size = 1,
                    .max_sessions = 2,
                    .context_length = 64,
                    .chunk_tokens = 32,
                    .mode = mode,
                });
            auto scratch = amiom::model::KvCacheScratch::allocate(dev, 8u, mode);

            constexpr std::size_t kRows = 4u;
            constexpr std::size_t kDim = 512u;
            constexpr std::size_t kIdxDim = 128u;
            constexpr std::int64_t kRowOffset = 6;
            constexpr std::int32_t kSkip = amiom::ops::kCompressorSkip;
            constexpr std::uint8_t kByteSentinel = 0xC3u;
            constexpr float kOutSentinel = -99.5f;

            // Pre-fill destination pools with sentinel bytes.
            amiom::Tensor swa_dst = cache.swa_ring(0, 2);
            amiom::Tensor comp_dst = cache.compressed_kv(0, 1);  // group 1 -> kv_source 2
            amiom::Tensor idx_dst = cache.index_k(0, 2);
            std::vector<std::uint8_t> exp_swa(swa_dst.byte_size(), kByteSentinel);
            std::vector<std::uint8_t> exp_comp(comp_dst.byte_size(), kByteSentinel);
            std::vector<std::uint8_t> exp_idx(idx_dst.byte_size(), kByteSentinel);
            amiom::copy_to_device(stream, std::as_bytes(std::span{exp_swa}), swa_dst, 0);
            amiom::copy_to_device(stream, std::as_bytes(std::span{exp_comp}), comp_dst, 0);
            amiom::copy_to_device(stream, std::as_bytes(std::span{exp_idx}), idx_dst, 0);

            // Preallocate all graph input/output tensors before begin_capture().
            amiom::Tensor d_swa = amiom::create_device_tensor(amiom::Shape{kRows, kDim}, DataType::BF16, dev);
            amiom::Tensor d_comp = amiom::create_device_tensor(amiom::Shape{kRows, kDim}, DataType::BF16, dev);
            amiom::Tensor d_idx = amiom::create_device_tensor(amiom::Shape{kRows, kIdxDim}, DataType::BF16, dev);
            amiom::Tensor d_row_ids = amiom::create_device_tensor(amiom::Shape{kRows}, DataType::I32, dev);
            amiom::Tensor d_kv_f32 = amiom::create_device_tensor(amiom::Shape{kRows, kDim}, DataType::F32, dev);
            amiom::Tensor d_sc_f32 = amiom::create_device_tensor(amiom::Shape{kRows, kDim}, DataType::F32, dev);
            amiom::Tensor d_pbr = amiom::create_device_tensor(amiom::Shape{kRows}, DataType::I32, dev);
            amiom::Tensor d_pss = amiom::create_device_tensor(amiom::Shape{kRows}, DataType::I32, dev);
            amiom::Tensor d_wss = amiom::create_device_tensor(amiom::Shape{kRows}, DataType::I32, dev);
            amiom::Tensor d_pooled_out = amiom::create_device_tensor(amiom::Shape{kRows, kDim}, DataType::F32, dev);
            stream.synchronize();

            // Capture all 4 graph-safe KvCache ops with zero device allocations.
            amiom::Graph graph(dev);
            const std::size_t vram_before_capture = dev.allocated_bytes();
            graph.begin_capture(stream);
            cache.write_swa_kv(0, 2, d_swa, d_row_ids, kRowOffset, scratch, &stream);
            cache.write_compressed_kv(0, 2, d_comp, d_row_ids, kRowOffset, scratch, &stream);
            cache.write_index_k(0, 2, d_idx, d_row_ids, kRowOffset, scratch, &stream);
            cache.pool_compressor(0, 2, d_kv_f32, d_sc_f32, d_pbr, d_pss, d_wss, d_pooled_out, &stream);
            graph.end_capture(stream);
            REQUIRE(graph.is_captured());
            CHECK(dev.allocated_bytes() == vram_before_capture);

            auto update_expected_kv = [&](const std::vector<std::int32_t>& row_ids,
                                          const std::vector<std::uint16_t>& h_swa,
                                          const std::vector<std::uint16_t>& h_comp,
                                          const std::vector<std::uint16_t>& h_idx) {
                for (std::size_t r = 0; r < kRows; ++r) {
                    if (row_ids[r] == amiom::ops::kSkipRow) {
                        continue;
                    }
                    const std::size_t dst_row = static_cast<std::size_t>(row_ids[r] + kRowOffset);
                    if (mode == KvMode::CompactFp4Fp8) {
                        const auto p_swa =
                            ref_pack_swa_row(std::span<const std::uint16_t>{h_swa.data() + r * kDim, kDim});
                        const auto p_comp =
                            ref_pack_compressed_row(std::span<const std::uint16_t>{h_comp.data() + r * kDim, kDim});
                        const auto p_idx =
                            ref_pack_index_k_row(std::span<const std::uint16_t>{h_idx.data() + r * kIdxDim, kIdxDim});
                        std::copy(
                            p_swa.begin(), p_swa.end(), exp_swa.begin() + static_cast<std::ptrdiff_t>(dst_row * 528u));
                        std::copy(
                            p_comp.begin(),
                            p_comp.end(),
                            exp_comp.begin() + static_cast<std::ptrdiff_t>(dst_row * 288u));
                        std::copy(
                            p_idx.begin(), p_idx.end(), exp_idx.begin() + static_cast<std::ptrdiff_t>(dst_row * 68u));
                    } else {
                        const auto copy_bf16 = [](const std::vector<std::uint16_t>& src,
                                                  std::size_t src_row,
                                                  std::size_t cols,
                                                  std::vector<std::uint8_t>& dst,
                                                  std::size_t dst_row_idx) {
                            const auto bytes =
                                std::as_bytes(std::span<const std::uint16_t>{src.data() + src_row * cols, cols});
                            for (std::size_t i = 0; i < bytes.size(); ++i) {
                                dst[dst_row_idx * cols * 2u + i] = static_cast<std::uint8_t>(bytes[i]);
                            }
                        };
                        copy_bf16(h_swa, r, kDim, exp_swa, dst_row);
                        copy_bf16(h_comp, r, kDim, exp_comp, dst_row);
                        copy_bf16(h_idx, r, kIdxDim, exp_idx, dst_row);
                    }
                }
            };

            // Replay 1: rows 1 & 3 poisoned NaN + kSkipRow; row 0 writes carry slot 0, row 2 pairs with row 0,
            // row 3 pairs with fresh reset slot 2.
            std::vector<float> carry_slot0_kv(kDim);
            std::vector<float> carry_slot0_sc(kDim);
            {
                auto h_swa = make_bf16_pattern(kRows, kDim, 2.5f, 0.3f);
                auto h_comp = make_bf16_pattern(kRows, kDim, 1.8f, 0.8f);
                auto h_idx = make_bf16_pattern(kRows, kIdxDim, 1.2f, 1.4f);
                poison_bf16_row(h_swa, 1u, kDim);
                poison_bf16_row(h_swa, 3u, kDim);
                poison_bf16_row(h_comp, 1u, kDim);
                poison_bf16_row(h_comp, 3u, kDim);
                poison_bf16_row(h_idx, 1u, kIdxDim);
                poison_bf16_row(h_idx, 3u, kIdxDim);
                const std::vector<std::int32_t> h_row_ids{1, amiom::ops::kSkipRow, 4, amiom::ops::kSkipRow};

                std::vector<float> h_kv(kRows * kDim);
                std::vector<float> h_sc(kRows * kDim);
                for (std::size_t d = 0; d < kDim; ++d) {
                    h_kv[0u * kDim + d] = 1.5f * std::sin(0.04f * static_cast<float>(d));
                    h_sc[0u * kDim + d] = -0.3f + 0.005f * static_cast<float>(d);
                    h_kv[1u * kDim + d] = std::numeric_limits<float>::quiet_NaN();
                    h_sc[1u * kDim + d] = std::numeric_limits<float>::quiet_NaN();
                    h_kv[2u * kDim + d] = -1.2f * std::cos(0.06f * static_cast<float>(d));
                    h_sc[2u * kDim + d] = 0.4f - 0.004f * static_cast<float>(d);
                    h_kv[3u * kDim + d] = 2.75f - 0.002f * static_cast<float>(d);
                    h_sc[3u * kDim + d] = -1.1f;
                    carry_slot0_kv[d] = h_kv[0u * kDim + d];
                    carry_slot0_sc[d] = h_sc[0u * kDim + d];
                }
                const std::vector<std::int32_t> h_pbr{kSkip, kSkip, 0, kSkip};
                const std::vector<std::int32_t> h_pss{kSkip, kSkip, kSkip, 2};
                const std::vector<std::int32_t> h_wss{0, kSkip, kSkip, kSkip};
                const std::vector<float> out_init(kRows * kDim, kOutSentinel);

                amiom::copy_to_device(stream, std::as_bytes(std::span{h_swa}), d_swa, 0);
                amiom::copy_to_device(stream, std::as_bytes(std::span{h_comp}), d_comp, 0);
                amiom::copy_to_device(stream, std::as_bytes(std::span{h_idx}), d_idx, 0);
                amiom::copy_to_device(stream, std::as_bytes(std::span{h_row_ids}), d_row_ids, 0);
                amiom::copy_to_device(stream, std::as_bytes(std::span{h_kv}), d_kv_f32, 0);
                amiom::copy_to_device(stream, std::as_bytes(std::span{h_sc}), d_sc_f32, 0);
                amiom::copy_to_device(stream, std::as_bytes(std::span{h_pbr}), d_pbr, 0);
                amiom::copy_to_device(stream, std::as_bytes(std::span{h_pss}), d_pss, 0);
                amiom::copy_to_device(stream, std::as_bytes(std::span{h_wss}), d_wss, 0);
                amiom::copy_to_device(stream, std::as_bytes(std::span{out_init}), d_pooled_out, 0);

                graph.replay(stream);
                stream.synchronize();
                CHECK(dev.allocated_bytes() == vram_before_capture);

                update_expected_kv(h_row_ids, h_swa, h_comp, h_idx);
                CHECK(swa_dst.to_vector<std::uint8_t>() == exp_swa);
                CHECK(comp_dst.to_vector<std::uint8_t>() == exp_comp);
                CHECK(idx_dst.to_vector<std::uint8_t>() == exp_idx);

                const auto h_out = d_pooled_out.to_vector<float>();
                for (std::size_t d = 0; d < kDim; ++d) {
                    CHECK(h_out[0u * kDim + d] == kOutSentinel);
                    CHECK(h_out[1u * kDim + d] == kOutSentinel);
                    const float exp2 = ref_softmax_pool_fp64(
                        h_kv[0u * kDim + d], h_sc[0u * kDim + d], h_kv[2u * kDim + d], h_sc[2u * kDim + d]);
                    CHECK(h_out[2u * kDim + d] == doctest::Approx(exp2).epsilon(1e-5));
                    CHECK(h_out[3u * kDim + d] == doctest::Approx(h_kv[3u * kDim + d]).epsilon(1e-5));
                }
            }

            // Replay 2: mutate inputs in-place (rows 0 & 2 poisoned NaN + kSkipRow); row 0 reads carry slot 0
            // written during Replay 1, row 2 writes carry slot 1, row 3 pairs in-batch with row 2.
            {
                auto h_swa = make_bf16_pattern(kRows, kDim, 3.1f, 2.2f);
                auto h_comp = make_bf16_pattern(kRows, kDim, 2.7f, 1.9f);
                auto h_idx = make_bf16_pattern(kRows, kIdxDim, 2.1f, 0.4f);
                poison_bf16_row(h_swa, 0u, kDim);
                poison_bf16_row(h_swa, 2u, kDim);
                poison_bf16_row(h_comp, 0u, kDim);
                poison_bf16_row(h_comp, 2u, kDim);
                poison_bf16_row(h_idx, 0u, kIdxDim);
                poison_bf16_row(h_idx, 2u, kIdxDim);
                const std::vector<std::int32_t> h_row_ids{amiom::ops::kSkipRow, 2, amiom::ops::kSkipRow, 0};

                std::vector<float> h_kv(kRows * kDim);
                std::vector<float> h_sc(kRows * kDim);
                for (std::size_t d = 0; d < kDim; ++d) {
                    h_kv[0u * kDim + d] = -0.8f + 0.002f * static_cast<float>(d);
                    h_sc[0u * kDim + d] = 0.6f * std::cos(0.05f * static_cast<float>(d));
                    h_kv[1u * kDim + d] = std::numeric_limits<float>::quiet_NaN();
                    h_sc[1u * kDim + d] = std::numeric_limits<float>::quiet_NaN();
                    h_kv[2u * kDim + d] = 2.1f * std::sin(0.09f * static_cast<float>(d));
                    h_sc[2u * kDim + d] = 0.25f;
                    h_kv[3u * kDim + d] = -1.75f * std::cos(0.03f * static_cast<float>(d));
                    h_sc[3u * kDim + d] = -0.75f;
                }
                const std::vector<std::int32_t> h_pbr{kSkip, kSkip, kSkip, 2};
                const std::vector<std::int32_t> h_pss{0, kSkip, kSkip, kSkip};
                const std::vector<std::int32_t> h_wss{kSkip, kSkip, 1, kSkip};
                const std::vector<float> out_init(kRows * kDim, kOutSentinel);

                amiom::copy_to_device(stream, std::as_bytes(std::span{h_swa}), d_swa, 0);
                amiom::copy_to_device(stream, std::as_bytes(std::span{h_comp}), d_comp, 0);
                amiom::copy_to_device(stream, std::as_bytes(std::span{h_idx}), d_idx, 0);
                amiom::copy_to_device(stream, std::as_bytes(std::span{h_row_ids}), d_row_ids, 0);
                amiom::copy_to_device(stream, std::as_bytes(std::span{h_kv}), d_kv_f32, 0);
                amiom::copy_to_device(stream, std::as_bytes(std::span{h_sc}), d_sc_f32, 0);
                amiom::copy_to_device(stream, std::as_bytes(std::span{h_pbr}), d_pbr, 0);
                amiom::copy_to_device(stream, std::as_bytes(std::span{h_pss}), d_pss, 0);
                amiom::copy_to_device(stream, std::as_bytes(std::span{h_wss}), d_wss, 0);
                amiom::copy_to_device(stream, std::as_bytes(std::span{out_init}), d_pooled_out, 0);

                graph.replay(stream);
                stream.synchronize();
                CHECK(dev.allocated_bytes() == vram_before_capture);

                update_expected_kv(h_row_ids, h_swa, h_comp, h_idx);
                CHECK(swa_dst.to_vector<std::uint8_t>() == exp_swa);
                CHECK(comp_dst.to_vector<std::uint8_t>() == exp_comp);
                CHECK(idx_dst.to_vector<std::uint8_t>() == exp_idx);

                const auto h_out = d_pooled_out.to_vector<float>();
                for (std::size_t d = 0; d < kDim; ++d) {
                    const float exp0 = ref_softmax_pool_fp64(
                        carry_slot0_kv[d], carry_slot0_sc[d], h_kv[0u * kDim + d], h_sc[0u * kDim + d]);
                    CHECK(h_out[0u * kDim + d] == doctest::Approx(exp0).epsilon(1e-5));
                    CHECK(h_out[1u * kDim + d] == kOutSentinel);
                    CHECK(h_out[2u * kDim + d] == kOutSentinel);
                    const float exp3 = ref_softmax_pool_fp64(
                        h_kv[2u * kDim + d], h_sc[2u * kDim + d], h_kv[3u * kDim + d], h_sc[3u * kDim + d]);
                    CHECK(h_out[3u * kDim + d] == doctest::Approx(exp3).epsilon(1e-5));
                }
            }
        }
    }
}
