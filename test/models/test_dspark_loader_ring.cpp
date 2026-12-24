// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <filesystem>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/device.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/loader/mtp.hpp"
#include "amiom/model/dspark_ring.hpp"
#include "amiom/model/dspark_weights.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"
#include "gguf_writer.hpp"
#include "models/deepseek/dspark/ring.hpp"
#include "models/deepseek/dspark/weights.hpp"
#include "temp_dir.hpp"

using amiom::Device;
using amiom::GgufSet;
using amiom::MtpMetadata;
using amiom::Shape;
using amiom::model::DsparkConfig;
using amiom::model::DsparkExpertPool;
using amiom::model::DsparkKvMode;
using amiom::model::DsparkLoadConfig;
using amiom::model::DsparkRingConfig;
using amiom::model::DsparkRingPool;
using amiom::model::DsparkSessionCursor;
using amiom::model::LayerExpertFormat;
using amiom::model::detail::DsparkGeometry;
using amiom::models::deepseek::ModelArgs;

namespace {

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

ModelArgs make_1214_args() {
    ModelArgs args;
    args.vocab_size = 129280;
    args.dim = 5120;
    args.n_layers = 40;
    args.head_dim = 512;
    args.window_size = 128;
    args.n_heads = 64;
    args.q_lora_rank = 1280;
    args.o_groups = 8;
    args.o_lora_rank = 1024;
    args.rope_head_dim = 64;
    args.moe_inter_dim = 2304;
    args.n_routed_experts = 384;
    args.n_activated_experts = 6;
    args.route_scale = 1.5;
    args.norm_eps = 1e-20;
    args.hc_mult = 4;
    return args;
}

MtpMetadata make_1214_mtp_meta() {
    MtpMetadata meta;
    meta.present = true;
    meta.standalone = false;
    meta.num_stages = 3;
    meta.block_size = 5;
    meta.noise_token_id = 7;
    meta.markov_rank = 256;
    meta.expert_count = 128;
    meta.expert_used_count = 3;
    meta.target_layer_ids = {37, 38, 39};
    meta.has_enc_output_norm = true;
    meta.has_fc = true;
    meta.has_confidence_head = true;
    meta.has_markov_w1 = true;
    meta.has_markov_w2 = true;
    meta.has_output_norm = true;
    for (std::uint32_t s = 0; s < 3; ++s) {
        amiom::MtpStageInfo st;
        st.stage = s;
        st.tensor_prefix = "mtp." + std::to_string(s) + ".";
        st.expert_count = 128;
        st.expert_used_count = 3;
        meta.stages.push_back(std::move(st));
    }
    return meta;
}

DsparkConfig make_1214_dspark_config() {
    return amiom::model::detail::resolve_dspark_config(
        make_1214_mtp_meta(), make_1214_args(), DsparkLoadConfig{.world_size = 4});
}

std::vector<LayerExpertFormat> mxfp4_stage_formats(const DsparkConfig& cfg) {
    auto mx_slice = [](std::uint64_t k, std::uint64_t n) -> std::size_t {
        return static_cast<std::size_t>(n * ((k / 32u) * 17u));
    };
    std::vector<LayerExpertFormat> formats;
    for (int s = 0; s < cfg.num_stages; ++s) {
        LayerExpertFormat fmt;
        fmt.matrix_dtypes = {amiom::DataType::MXFP4, amiom::DataType::MXFP4, amiom::DataType::MXFP4};
        fmt.matrix_slice_bytes = {
            mx_slice(static_cast<std::uint64_t>(cfg.dim), static_cast<std::uint64_t>(cfg.moe_inter_dim)),
            mx_slice(static_cast<std::uint64_t>(cfg.dim), static_cast<std::uint64_t>(cfg.moe_inter_dim)),
            mx_slice(static_cast<std::uint64_t>(cfg.moe_inter_dim), static_cast<std::uint64_t>(cfg.dim)),
        };
        formats.push_back(fmt);
    }
    return formats;
}

std::vector<std::int32_t> expected_topk(DsparkSessionCursor cursor, int window_size, int block_size) {
    std::vector<std::int32_t> out(static_cast<std::size_t>(window_size + block_size), -1);
    const std::int64_t valid = std::clamp<std::int64_t>(cursor.valid_len, 0, window_size);
    for (int c = 0; c < window_size; ++c) {
        std::int64_t age = (cursor.committed_pos - 1 - static_cast<std::int64_t>(c)) % window_size;
        if (age < 0) {
            age += window_size;
        }
        if (age < valid) {
            out[static_cast<std::size_t>(c)] = c;
        }
    }
    for (int j = 0; j < block_size; ++j) {
        out[static_cast<std::size_t>(window_size) + static_cast<std::size_t>(j)] = window_size + j;
    }
    return out;
}

std::vector<std::int32_t> topk_for(DsparkSessionCursor cursor, int window_size = 128, int block_size = 5) {
    std::vector<std::int32_t> out(static_cast<std::size_t>(window_size + block_size), -99);
    amiom::model::build_dspark_draft_topk_idxs(cursor, window_size, block_size, out);
    return out;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("DsparkLoadConfig rejects unsupported world_size, count mismatch, null, and duplicate devices") {
        DummyDeviceSlots slots;
        Device* d0 = slots.ptr(0);
        Device* d1 = slots.ptr(1);
        Device* d2 = slots.ptr(2);
        Device* d3 = slots.ptr(3);

        CHECK_NOTHROW(amiom::model::detail::validate_dspark_load_config({&d0, 1}, DsparkLoadConfig{.world_size = 1}));
        std::array<Device*, 4> four{d0, d1, d2, d3};
        CHECK_NOTHROW(amiom::model::detail::validate_dspark_load_config(four, DsparkLoadConfig{.world_size = 4}));

        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_load_config({}, DsparkLoadConfig{.world_size = 0}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_load_config({}, DsparkLoadConfig{.world_size = -1}),
            std::invalid_argument);
        std::array<Device*, 2> two{d0, d1};
        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_load_config(two, DsparkLoadConfig{.world_size = 2}),
            std::invalid_argument);
        std::array<Device*, 3> three{d0, d1, d2};
        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_load_config(three, DsparkLoadConfig{.world_size = 3}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_load_config(four, DsparkLoadConfig{.world_size = 8}),
            std::invalid_argument);

        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_load_config({}, DsparkLoadConfig{.world_size = 1}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_load_config(four, DsparkLoadConfig{.world_size = 1}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_load_config({&d0, 1}, DsparkLoadConfig{.world_size = 4}),
            std::invalid_argument);

        Device* null_dev = nullptr;
        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_load_config({&null_dev, 1}, DsparkLoadConfig{.world_size = 1}),
            std::invalid_argument);
        std::array<Device*, 4> with_null{d0, d1, nullptr, d3};
        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_load_config(with_null, DsparkLoadConfig{.world_size = 4}),
            std::invalid_argument);
        std::array<Device*, 4> dup_dev{d0, d1, d0, d3};
        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_load_config(dup_dev, DsparkLoadConfig{.world_size = 4}),
            std::invalid_argument);
    }

    TEST_CASE("resolve_dspark_config derives the 1214 configuration and rejects schema violations") {
        const ModelArgs args = make_1214_args();
        const MtpMetadata meta = make_1214_mtp_meta();
        const DsparkLoadConfig load4{.world_size = 4};

        const DsparkConfig cfg = amiom::model::detail::resolve_dspark_config(meta, args, load4);
        CHECK(cfg.num_stages == 3);
        CHECK(cfg.block_size == 5);
        CHECK(cfg.noise_token_id == 7);
        CHECK(cfg.markov_rank == 256);
        CHECK(cfg.expert_count == 128);
        CHECK(cfg.expert_used_count == 3);
        CHECK(cfg.dim == 5120);
        CHECK(cfg.n_heads == 64);
        CHECK(cfg.head_dim == 512);
        CHECK(cfg.q_lora_rank == 1280);
        CHECK(cfg.o_groups == 8);
        CHECK(cfg.o_lora_rank == 1024);
        CHECK(cfg.rope_head_dim == 64);
        CHECK(cfg.moe_inter_dim == 2304);
        CHECK(cfg.window_size == 128);
        CHECK(cfg.vocab_size == 129280);
        CHECK(cfg.route_scale == doctest::Approx(1.5f));
        CHECK(cfg.rms_norm_eps == doctest::Approx(1e-20f));
        CHECK(cfg.target_layer_ids == std::array<int, 3>{37, 38, 39});

        // Empty target_layer_ids defaults to {37, 38, 39}; single-file (world_size 1) accepted.
        auto defaulted = meta;
        defaulted.target_layer_ids.clear();
        CHECK_NOTHROW(
            (void)amiom::model::detail::resolve_dspark_config(defaulted, args, DsparkLoadConfig{.world_size = 1}));

        {
            auto bad = meta;
            bad.present = false;
            CHECK_THROWS_AS((void)amiom::model::detail::resolve_dspark_config(bad, args, load4), std::invalid_argument);
        }
        {
            auto bad = meta;
            bad.num_stages = 2;
            CHECK_THROWS_AS((void)amiom::model::detail::resolve_dspark_config(bad, args, load4), std::invalid_argument);
        }
        {
            auto bad = meta;
            bad.stages.pop_back();
            bad.num_stages = 2;
            CHECK_THROWS_AS((void)amiom::model::detail::resolve_dspark_config(bad, args, load4), std::invalid_argument);
        }
        {
            auto bad = meta;
            bad.block_size = 4;
            CHECK_THROWS_AS((void)amiom::model::detail::resolve_dspark_config(bad, args, load4), std::invalid_argument);
        }
        {
            auto bad = meta;
            bad.target_layer_ids = {36, 37, 38};
            CHECK_THROWS_AS((void)amiom::model::detail::resolve_dspark_config(bad, args, load4), std::invalid_argument);
        }
        {
            auto bad = meta;
            bad.markov_rank = 0;
            CHECK_THROWS_AS((void)amiom::model::detail::resolve_dspark_config(bad, args, load4), std::invalid_argument);
        }
        {
            auto bad = meta;
            bad.expert_count = 127;  // not divisible by world_size=4
            CHECK_THROWS_AS((void)amiom::model::detail::resolve_dspark_config(bad, args, load4), std::invalid_argument);
            CHECK_NOTHROW(
                (void)amiom::model::detail::resolve_dspark_config(bad, args, DsparkLoadConfig{.world_size = 1}));
        }
        {
            auto bad = meta;
            bad.expert_used_count = 0;
            CHECK_THROWS_AS((void)amiom::model::detail::resolve_dspark_config(bad, args, load4), std::invalid_argument);
            bad.expert_used_count = 129;
            CHECK_THROWS_AS((void)amiom::model::detail::resolve_dspark_config(bad, args, load4), std::invalid_argument);
        }
        {
            auto bad = meta;
            bad.noise_token_id = 129280;
            CHECK_THROWS_AS((void)amiom::model::detail::resolve_dspark_config(bad, args, load4), std::invalid_argument);
        }
        {
            // Each required global tensor/flag is pinned.
            for (int which = 0; which < 6; ++which) {
                auto bad = meta;
                switch (which) {
                    case 0: bad.has_enc_output_norm = false; break;
                    case 1: bad.has_fc = false; break;
                    case 2: bad.has_confidence_head = false; break;
                    case 3: bad.has_markov_w1 = false; break;
                    case 4: bad.has_markov_w2 = false; break;
                    default: bad.has_output_norm = false; break;
                }
                CHECK_THROWS_AS(
                    (void)amiom::model::detail::resolve_dspark_config(bad, args, load4), std::invalid_argument);
            }
        }
        {
            auto bad_args = args;
            bad_args.hc_mult = 3;
            CHECK_THROWS_AS(
                (void)amiom::model::detail::resolve_dspark_config(meta, bad_args, load4), std::invalid_argument);
            bad_args = args;
            bad_args.rope_head_dim = 63;
            CHECK_THROWS_AS(
                (void)amiom::model::detail::resolve_dspark_config(meta, bad_args, load4), std::invalid_argument);
            bad_args = args;
            bad_args.route_scale = std::numeric_limits<double>::quiet_NaN();
            CHECK_THROWS_AS(
                (void)amiom::model::detail::resolve_dspark_config(meta, bad_args, load4), std::invalid_argument);
            bad_args = args;
            bad_args.vocab_size = 129281;  // not divisible by world_size=4
            CHECK_THROWS_AS(
                (void)amiom::model::detail::resolve_dspark_config(meta, bad_args, load4), std::invalid_argument);
        }
    }

    TEST_CASE("compute_dspark_geometry matches TP4 sharding geometry for world_size 1 and 4") {
        const DsparkConfig cfg = make_1214_dspark_config();

        const DsparkGeometry g4 = amiom::model::detail::compute_dspark_geometry(cfg, 4);
        CHECK(g4.world_size == 4);
        CHECK(g4.tp.dim == 5120);
        CHECK(g4.tp.n_heads_local == 16);
        CHECK(g4.tp.wq_b_rows_local == 8192);
        CHECK(g4.tp.attn_sink_local == 16);
        CHECK(g4.tp.o_groups_local == 2);
        CHECK(g4.tp.wo_a_group_in == 4096);
        CHECK(g4.tp.o_lora_rank == 1024);
        CHECK(g4.tp.wo_b_k_local == 2048);
        CHECK(g4.tp.shared_inter_local == 576);
        CHECK(g4.tp.vocab_local == 32320);
        CHECK(g4.markov_rank == 256);
        CHECK(g4.markov_w2_local == Shape{32320, 256});
        CHECK(g4.hc_mult == 4);
        CHECK(g4.hc_mix_dim == 24);
        CHECK(g4.hc_flat_k == 20480);

        const DsparkGeometry g1 = amiom::model::detail::compute_dspark_geometry(cfg, 1);
        CHECK(g1.world_size == 1);
        CHECK(g1.tp.n_heads_local == 64);
        CHECK(g1.tp.wq_b_rows_local == 32768);
        CHECK(g1.tp.attn_sink_local == 64);
        CHECK(g1.tp.o_groups_local == 8);
        CHECK(g1.tp.wo_a_group_in == 4096);
        CHECK(g1.tp.wo_b_k_local == 8192);
        CHECK(g1.tp.shared_inter_local == 2304);
        CHECK(g1.tp.vocab_local == 129280);
        CHECK(g1.markov_w2_local == Shape{129280, 256});
        CHECK(g1.hc_flat_k == 20480);

        CHECK_THROWS_AS((void)amiom::model::detail::compute_dspark_geometry(cfg, 2), std::invalid_argument);
        auto bad_cfg = cfg;
        bad_cfg.markov_rank = 0;
        CHECK_THROWS_AS((void)amiom::model::detail::compute_dspark_geometry(bad_cfg, 4), std::invalid_argument);
    }

    TEST_CASE("plan_dspark_expert_pool makes all 384 experts 100% resident under contiguous EP4") {
        const DsparkConfig cfg = make_1214_dspark_config();
        const auto formats = mxfp4_stage_formats(cfg);

        DsparkExpertPool pool = amiom::model::detail::plan_dspark_expert_pool(cfg, 4, formats);
        CHECK(pool.num_stages == 3);
        CHECK(pool.num_experts == 128);
        CHECK(pool.world_size == 4);
        REQUIRE(pool.stage_formats.size() == 3u);
        REQUIRE(pool.pools.size() == 4u);

        int covered = 0;
        for (int s = 0; s < 3; ++s) {
            for (int e = 0; e < 128; ++e) {
                const int owner = pool.owner_rank(s, e);
                const std::int32_t slot = pool.local_slot(s, e);
                REQUIRE(owner >= 0);
                REQUIRE(owner < 4);
                REQUIRE(slot >= 0);
                REQUIRE(slot < 32);
                CHECK(owner == e / 32);
                CHECK(slot == e % 32);
                const auto& ids = pool.pools[static_cast<std::size_t>(owner)][static_cast<std::size_t>(s)].expert_ids;
                REQUIRE(static_cast<std::size_t>(slot) < ids.size());
                CHECK(ids[static_cast<std::size_t>(slot)] == e);
                ++covered;
            }
        }
        CHECK(covered == 384);
        for (int r = 0; r < 4; ++r) {
            REQUIRE(pool.pools[static_cast<std::size_t>(r)].size() == 3u);
            for (int s = 0; s < 3; ++s) {
                const auto& ids = pool.pools[static_cast<std::size_t>(r)][static_cast<std::size_t>(s)].expert_ids;
                REQUIRE(ids.size() == 32u);
                for (std::size_t i = 0; i < ids.size(); ++i) {
                    CHECK(ids[i] == r * 32 + static_cast<int>(i));
                }
            }
            // 32 experts/stage * 3 stages * 3 MXFP4 matrices * 6,266,880 B = 1,804,861,440 B.
            CHECK(pool.resident_bytes(r) == 1'804'861'440u);
        }

        CHECK_THROWS_AS((void)pool.owner_rank(3, 0), std::out_of_range);
        CHECK_THROWS_AS((void)pool.owner_rank(0, 128), std::out_of_range);
        CHECK_THROWS_AS((void)pool.local_slot(-1, 0), std::out_of_range);
        CHECK_THROWS_AS((void)pool.local_slot(0, -1), std::out_of_range);
        CHECK_THROWS_AS((void)pool.resident_bytes(-1), std::out_of_range);
        CHECK_THROWS_AS((void)pool.resident_bytes(4), std::out_of_range);

        DsparkExpertPool empty;
        CHECK(empty.owner_rank(0, 0) == 0);
        CHECK_THROWS_AS((void)empty.owner_rank(0, 128), std::out_of_range);
        CHECK_THROWS_AS((void)empty.resident_bytes(0), std::out_of_range);

        // world_size=1: all 128 experts of each stage are resident on rank 0.
        const DsparkExpertPool pool1 = amiom::model::detail::plan_dspark_expert_pool(cfg, 1, formats);
        CHECK(pool1.resident_bytes(0) == 7'219'445'760u);
        for (int s = 0; s < 3; ++s) {
            CHECK(pool1.pools[0][static_cast<std::size_t>(s)].expert_ids.size() == 128u);
            for (int e = 0; e < 128; ++e) {
                CHECK(pool1.owner_rank(s, e) == 0);
                CHECK(pool1.local_slot(s, e) == e);
            }
        }

        CHECK_THROWS_AS(
            (void)amiom::model::detail::plan_dspark_expert_pool(
                cfg, 4, std::span<const LayerExpertFormat>(formats).subspan(0, 2)),
            std::invalid_argument);
    }

    TEST_CASE("advance_cursor, rollback_cursor, and invalidate_cursor follow the ring cursor contract") {
        using amiom::model::detail::advance_cursor;
        using amiom::model::detail::invalidate_cursor;
        using amiom::model::detail::rollback_cursor;

        // Cold start and contiguous append.
        auto c = advance_cursor(DsparkSessionCursor{0, 0}, 0, 5, 128);
        CHECK(c.committed_pos == 5);
        CHECK(c.valid_len == 5);
        c = advance_cursor(c, 5, 3, 128);
        CHECK(c.committed_pos == 8);
        CHECK(c.valid_len == 8);
        // Contiguous append saturates at window_size.
        c = advance_cursor(DsparkSessionCursor{120, 120}, 120, 10, 128);
        CHECK(c.committed_pos == 130);
        CHECK(c.valid_len == 128);
        // Append from valid_len == 0 restarts validity with the new rows.
        c = advance_cursor(DsparkSessionCursor{10, 0}, 10, 4, 128);
        CHECK(c.committed_pos == 14);
        CHECK(c.valid_len == 4);
        // Overlap re-projection unions with the old valid suffix.
        c = advance_cursor(DsparkSessionCursor{10, 10}, 8, 5, 128);
        CHECK(c.committed_pos == 13);
        CHECK(c.valid_len == 13);
        c = advance_cursor(DsparkSessionCursor{10, 3}, 8, 4, 128);
        CHECK(c.committed_pos == 12);
        CHECK(c.valid_len == 5);
        // Overlap ending inside the old valid suffix keeps the old committed end and validity.
        c = advance_cursor(DsparkSessionCursor{10, 3}, 8, 1, 128);
        CHECK(c.committed_pos == 10);
        CHECK(c.valid_len == 3);
        // Overlap that starts before the old valid suffix resets validity to the new rows.
        c = advance_cursor(DsparkSessionCursor{10, 3}, 2, 3, 128);
        CHECK(c.committed_pos == 5);
        CHECK(c.valid_len == 3);
        // Gap resets validity to the new rows.
        c = advance_cursor(DsparkSessionCursor{10, 10}, 20, 2, 128);
        CHECK(c.committed_pos == 22);
        CHECK(c.valid_len == 2);
        // Generic small window.
        c = advance_cursor(DsparkSessionCursor{6, 6}, 6, 4, 8);
        CHECK(c.committed_pos == 10);
        CHECK(c.valid_len == 8);

        CHECK_THROWS_AS((void)advance_cursor(DsparkSessionCursor{0, 0}, 0, 0, 128), std::invalid_argument);
        CHECK_THROWS_AS((void)advance_cursor(DsparkSessionCursor{0, 0}, 0, 1, 0), std::invalid_argument);
        CHECK_THROWS_AS((void)advance_cursor(DsparkSessionCursor{0, 0}, -1, 1, 128), std::invalid_argument);

        // Rollback clamps validity as positions are dropped.
        c = rollback_cursor(DsparkSessionCursor{10, 10}, 7);
        CHECK(c.committed_pos == 7);
        CHECK(c.valid_len == 7);
        c = rollback_cursor(DsparkSessionCursor{10, 3}, 8);
        CHECK(c.committed_pos == 8);
        CHECK(c.valid_len == 1);
        c = rollback_cursor(DsparkSessionCursor{10, 3}, 5);
        CHECK(c.committed_pos == 5);
        CHECK(c.valid_len == 0);
        c = rollback_cursor(DsparkSessionCursor{10, 10}, 0);
        CHECK(c.committed_pos == 0);
        CHECK(c.valid_len == 0);
        c = rollback_cursor(DsparkSessionCursor{10, 10}, 10);
        CHECK(c.committed_pos == 10);
        CHECK(c.valid_len == 10);
        CHECK_THROWS_AS((void)rollback_cursor(DsparkSessionCursor{10, 10}, -1), std::invalid_argument);
        CHECK_THROWS_AS((void)rollback_cursor(DsparkSessionCursor{10, 10}, 11), std::invalid_argument);

        c = invalidate_cursor(DsparkSessionCursor{10, 3});
        CHECK(c.committed_pos == 10);
        CHECK(c.valid_len == 0);
        CHECK_THROWS_AS((void)invalidate_cursor(DsparkSessionCursor{-1, 0}), std::invalid_argument);
    }

    TEST_CASE("build_dspark_draft_topk_idxs masks cold start, partial fill, wrap, rollback, and skip") {
        using amiom::model::detail::invalidate_cursor;
        using amiom::model::detail::rollback_cursor;

        // Cold start: no context slots valid, draft slots fixed at [128..132].
        {
            const auto out = topk_for(DsparkSessionCursor{0, 0});
            REQUIRE(out.size() == 133u);
            for (int c = 0; c < 128; ++c) {
                CHECK(out[static_cast<std::size_t>(c)] == -1);
            }
            for (int j = 0; j < 5; ++j) {
                CHECK(out[static_cast<std::size_t>(128 + j)] == 128 + j);
            }
        }
        // Partial fill: slots 0..4 hold positions 0..4.
        {
            const auto out = topk_for(DsparkSessionCursor{5, 5});
            for (int c = 0; c < 5; ++c) {
                CHECK(out[static_cast<std::size_t>(c)] == c);
            }
            for (int c = 5; c < 128; ++c) {
                CHECK(out[static_cast<std::size_t>(c)] == -1);
            }
        }
        // Partial fill ending away from slot 0: positions 30..39.
        {
            const auto out = topk_for(DsparkSessionCursor{40, 10});
            for (int c = 0; c < 128; ++c) {
                const bool valid = (c >= 30 && c <= 39);
                CHECK(out[static_cast<std::size_t>(c)] == (valid ? c : -1));
            }
        }
        // Wrap-around with a full window: every context slot is valid.
        {
            const auto out = topk_for(DsparkSessionCursor{130, 128});
            for (int c = 0; c < 128; ++c) {
                CHECK(out[static_cast<std::size_t>(c)] == c);
            }
            for (int j = 0; j < 5; ++j) {
                CHECK(out[static_cast<std::size_t>(128 + j)] == 128 + j);
            }
        }
        // Wrap-around with two valid positions (128, 129) landing in slots 0 and 1.
        {
            const auto out = topk_for(DsparkSessionCursor{130, 2});
            CHECK(out[0] == 0);
            CHECK(out[1] == 1);
            for (int c = 2; c < 128; ++c) {
                CHECK(out[static_cast<std::size_t>(c)] == -1);
            }
        }
        // Wrap-around with five valid positions (195..199) landing in slots 67..71.
        {
            const auto out = topk_for(DsparkSessionCursor{200, 5});
            for (int c = 0; c < 128; ++c) {
                const bool valid = (c >= 67 && c <= 71);
                CHECK(out[static_cast<std::size_t>(c)] == (valid ? c : -1));
            }
            CHECK(out == expected_topk(DsparkSessionCursor{200, 5}, 128, 5));
        }
        // Rollback scenario: rejected slots are masked to -1, accepted prefix remains valid.
        {
            DsparkSessionCursor cursor{20, 20};
            cursor = rollback_cursor(cursor, 12);
            const auto out = topk_for(cursor);
            for (int c = 0; c < 128; ++c) {
                CHECK(out[static_cast<std::size_t>(c)] == (c < 12 ? c : -1));
            }
            DsparkSessionCursor partial{10, 3};
            partial = rollback_cursor(partial, 8);
            const auto out2 = topk_for(partial);
            CHECK(out2[7] == 7);
            for (int c = 0; c < 128; ++c) {
                if (c != 7) {
                    CHECK(out2[static_cast<std::size_t>(c)] == -1);
                }
            }
        }
        // Invalidate on skip: all 128 context slots -1, draft slots remain [128..132].
        {
            const auto cursor = invalidate_cursor(DsparkSessionCursor{20, 20});
            const auto out = topk_for(cursor);
            for (int c = 0; c < 128; ++c) {
                CHECK(out[static_cast<std::size_t>(c)] == -1);
            }
            for (int j = 0; j < 5; ++j) {
                CHECK(out[static_cast<std::size_t>(128 + j)] == 128 + j);
            }
        }
        // Generic window_size=8, block_size=3.
        {
            const auto out = topk_for(DsparkSessionCursor{10, 3}, 8, 3);
            CHECK(out == expected_topk(DsparkSessionCursor{10, 3}, 8, 3));
            CHECK(out[0] == 0);
            CHECK(out[1] == 1);
            CHECK(out[7] == 7);
            for (int c = 2; c < 7; ++c) {
                CHECK(out[static_cast<std::size_t>(c)] == -1);
            }
            CHECK(out[8] == 8);
            CHECK(out[9] == 9);
            CHECK(out[10] == 10);
        }
        // valid_len is clamped to [0, window_size].
        {
            const auto out = topk_for(DsparkSessionCursor{5, 200});
            CHECK(out == expected_topk(DsparkSessionCursor{5, 200}, 128, 5));
            const auto neg = topk_for(DsparkSessionCursor{5, -3});
            CHECK(neg == expected_topk(DsparkSessionCursor{5, -3}, 128, 5));
        }
        // Invalid parameters / output size.
        {
            std::vector<std::int32_t> wrong(132, 0);
            CHECK_THROWS_AS(
                amiom::model::build_dspark_draft_topk_idxs(DsparkSessionCursor{0, 0}, 128, 5, wrong),
                std::invalid_argument);
            std::vector<std::int32_t> ok(133, 0);
            CHECK_THROWS_AS(
                amiom::model::build_dspark_draft_topk_idxs(DsparkSessionCursor{0, 0}, 0, 5, ok), std::invalid_argument);
            CHECK_THROWS_AS(
                amiom::model::build_dspark_draft_topk_idxs(DsparkSessionCursor{0, 0}, 128, 0, ok),
                std::invalid_argument);
        }
    }

    TEST_CASE("validate_dspark_ring_config rejects invalid geometry, mode, sessions and devices") {
        const DsparkConfig dspark = make_1214_dspark_config();
        DummyDeviceSlots slots;
        Device* d0 = slots.ptr(0);
        Device* d1 = slots.ptr(1);
        Device* d2 = slots.ptr(2);
        Device* d3 = slots.ptr(3);
        std::array<Device*, 4> four{d0, d1, d2, d3};

        CHECK_NOTHROW(
            amiom::model::detail::validate_dspark_ring_config(dspark, {&d0, 1}, DsparkRingConfig{.world_size = 1}));
        CHECK_NOTHROW(
            amiom::model::detail::validate_dspark_ring_config(dspark, four, DsparkRingConfig{.world_size = 4}));

        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_ring_config(dspark, {&d0, 1}, DsparkRingConfig{.world_size = 2}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_ring_config(dspark, four, DsparkRingConfig{.world_size = 1}),
            std::invalid_argument);
        Device* null_dev = nullptr;
        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_ring_config(
                dspark, {&null_dev, 1}, DsparkRingConfig{.world_size = 1}),
            std::invalid_argument);
        std::array<Device*, 4> dup{d0, d1, d0, d3};
        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_ring_config(dspark, dup, DsparkRingConfig{.world_size = 4}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_ring_config(
                dspark, {&d0, 1}, DsparkRingConfig{.world_size = 1, .max_sessions = 0}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_ring_config(
                dspark, {&d0, 1}, DsparkRingConfig{.world_size = 1, .window_size = 64}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_ring_config(
                dspark, {&d0, 1}, DsparkRingConfig{.world_size = 1, .block_size = 4}),
            std::invalid_argument);

        auto bad = dspark;
        bad.num_stages = 2;
        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_ring_config(bad, {&d0, 1}, DsparkRingConfig{.world_size = 1}),
            std::invalid_argument);
        bad = dspark;
        bad.head_dim = 256;
        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_ring_config(bad, {&d0, 1}, DsparkRingConfig{.world_size = 1}),
            std::invalid_argument);
        bad = dspark;
        bad.rope_head_dim = 32;
        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_ring_config(bad, {&d0, 1}, DsparkRingConfig{.world_size = 1}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            amiom::model::detail::validate_dspark_ring_config(
                dspark,
                {&d0, 1},
                // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange) -- intentional invalid mode test
                DsparkRingConfig{.world_size = 1, .mode = static_cast<amiom::model::DsparkKvMode>(7)}),
            std::invalid_argument);
    }
}

namespace {

using amiom::gguf::Type;
using amiom::test::GgufWriter;
using amiom::test::TempDir;

constexpr int kFixDim = 5120;
constexpr int kFixInter = 256;
constexpr int kFixVocab = 64;
constexpr int kFixExperts = 4;
constexpr int kFixMarkov = 256;
constexpr int kFixHeads = 64;
constexpr int kFixHeadDim = 512;
constexpr int kFixQLora = 1280;
constexpr int kFixOGroups = 8;
constexpr int kFixOLora = 1024;
constexpr int kFixGroupIn = (kFixHeads / kFixOGroups) * kFixHeadDim;
constexpr int kFixHcMult = 4;
constexpr int kFixHcMix = kFixHcMult * (kFixHcMult + 2);
constexpr int kFixNoise = 7;
constexpr std::size_t kFixExpertSliceBytes = 696'320u;

struct DsparkFixtureSpec {
    bool standalone = false;
    bool q8_0 = false;
    bool missing_stages = false;
    bool missing_confidence = false;
    bool unsupported_quant = false;
    bool corrupt_ue8m0 = false;
    bool non_exact_bf16 = false;
    bool bad_block_size = false;
    bool bad_target_layers = false;
    bool wrong_conf_shape = false;
    bool wrong_conf_dtype = false;
};

ModelArgs make_fixture_args() {
    ModelArgs args;
    args.vocab_size = kFixVocab;
    args.dim = kFixDim;
    args.n_layers = 1;
    args.head_dim = kFixHeadDim;
    args.window_size = 128;
    args.n_heads = kFixHeads;
    args.q_lora_rank = kFixQLora;
    args.o_groups = kFixOGroups;
    args.o_lora_rank = kFixOLora;
    args.rope_head_dim = 64;
    args.moe_inter_dim = kFixInter;
    args.n_routed_experts = 1;
    args.n_activated_experts = 1;
    args.route_scale = 1.5;
    args.norm_eps = 1e-20;
    args.hc_mult = kFixHcMult;
    return args;
}

std::vector<std::byte> q8_block_patch(std::uint16_t d_fp16_bits, std::uint8_t q) {
    std::vector<std::byte> b(34u, std::byte{0});
    b[0] = static_cast<std::byte>(d_fp16_bits & 0xFFu);
    b[1] = static_cast<std::byte>((d_fp16_bits >> 8u) & 0xFFu);
    for (std::size_t i = 2; i < 34u; ++i) {
        b[i] = static_cast<std::byte>(q);
    }
    return b;
}

std::vector<std::byte> bf16_patch(std::uint16_t bits) {
    return {static_cast<std::byte>(bits & 0xFFu), static_cast<std::byte>((bits >> 8u) & 0xFFu)};
}

std::filesystem::path write_dspark_fixture(const std::filesystem::path& path, const DsparkFixtureSpec& spec = {}) {
    GgufWriter w;
    const std::string gpref = spec.standalone ? "" : "mtp.";
    const std::string stage_prefix_root = spec.standalone ? "blk." : "mtp.";
    const Type dense_t = spec.q8_0 ? Type::Q8_0 : Type::BF16;
    const auto q8_patch = q8_block_patch(0x3400u, 2u);  // 0.25 * 2 = 0.5 BF16
    const std::uint16_t non_exact_bits = amiom::BFloat16::from_float_rne(1.0f + 1.0f / 128.0f).bits;

    auto add = [&](const std::string& name,
                   Type type,
                   std::vector<std::uint64_t> ne,
                   std::vector<GgufWriter::SparsePatch> patches = {}) {
        w.add_sparse_tensor(name, type, std::move(ne), std::move(patches));
    };

    const std::array<std::int32_t, 3> targets =
        spec.bad_target_layers ? std::array<std::int32_t, 3>{36, 37, 38} : std::array<std::int32_t, 3>{37, 38, 39};
    if (spec.standalone) {
        w.add_string("general.architecture", "dflash");
        w.add_u32("dflash.block_size", spec.bad_block_size ? 4u : 5u);
        w.add_u32("dflash.noise_token_id", static_cast<std::uint32_t>(kFixNoise));
        w.add_u32("dflash.markov_rank", static_cast<std::uint32_t>(kFixMarkov));
        w.add_u32("dflash.expert_count", static_cast<std::uint32_t>(kFixExperts));
        w.add_u32("dflash.expert_used_count", 3u);
        w.add_array_i32("dflash.target_layers", targets);
    } else {
        w.add_string("general.architecture", "deepseek41");
        w.add_u32("deepseek41.block_count", 1u);
        w.add_u32("deepseek41.expert_count", 1u);
        w.add_u32("deepseek41.embedding_length", static_cast<std::uint32_t>(kFixDim));
        w.add_u32("deepseek41.expert_feed_forward_length", static_cast<std::uint32_t>(kFixInter));
        w.add_u32("deepseek41.dspark.block_size", spec.bad_block_size ? 4u : 5u);
        w.add_u32("deepseek41.dspark.noise_token_id", static_cast<std::uint32_t>(kFixNoise));
        w.add_u32("deepseek41.dspark.markov_rank", static_cast<std::uint32_t>(kFixMarkov));
        w.add_u32("deepseek41.dspark.expert_count", static_cast<std::uint32_t>(kFixExperts));
        w.add_u32("deepseek41.dspark.expert_used_count", 3u);
        w.add_array_i32("deepseek41.dspark.target_layers", targets);
        w.add_array_i32("deepseek41.dspark_target_layer_ids", targets);
        w.add_bool("deepseek41.dspark.present", true);
        w.add_bool("deepseek41.dspark.has_confidence_head", !spec.missing_confidence);
        // Minimal backbone dummy expert tensors required by GgufSet.
        add("blk.0.ffn_gate_exps.weight", Type::MXFP4, {kFixDim, kFixInter, 1});
        add("blk.0.ffn_up_exps.weight", Type::MXFP4, {kFixDim, kFixInter, 1});
        add("blk.0.ffn_down_exps.weight", Type::MXFP4, {kFixInter, kFixDim, 1});
    }

    // Global tensors.
    if (!spec.missing_confidence) {
        const Type ctype = spec.wrong_conf_dtype ? Type::Q8_0 : Type::F32;
        const std::uint64_t ccols = spec.wrong_conf_shape ? static_cast<std::uint64_t>(kFixDim + kFixMarkov - 1)
                                                          : static_cast<std::uint64_t>(kFixDim + kFixMarkov);
        add(gpref + "conf_proj.weight", ctype, {ccols, 1});
    }
    add(gpref + "enc.output_norm.weight", Type::F32, {kFixDim});
    std::vector<GgufWriter::SparsePatch> fc_patches;
    if (spec.q8_0) {
        fc_patches.push_back({0u, q8_patch});
    }
    add(gpref + "fc.weight", dense_t, {std::uint64_t{3} * kFixDim, kFixDim}, std::move(fc_patches));
    add(gpref + "markov_w1.weight", Type::BF16, {kFixMarkov, kFixVocab});
    std::vector<GgufWriter::SparsePatch> mw2_patches;
    if (spec.q8_0) {
        mw2_patches.push_back({0u, q8_patch});
    }
    add(gpref + "markov_w2.weight",
        spec.q8_0 ? Type::Q8_0 : Type::BF16,
        {kFixMarkov, kFixVocab},
        std::move(mw2_patches));
    add(gpref + "output_norm.weight", Type::F32, {kFixDim});

    const int n_stages = spec.missing_stages ? 1 : 3;
    for (int s = 0; s < n_stages; ++s) {
        const std::string sp = stage_prefix_root + std::to_string(s) + ".";
        add(sp + "attn_norm.weight", Type::F32, {kFixDim});
        add(sp + "attn_q_a_norm.weight", Type::F32, {kFixQLora});
        add(sp + "attn_kv_a_norm.weight", Type::F32, {kFixHeadDim});
        add(sp + "attn_sinks.weight", Type::F32, {kFixHeads});
        add(sp + "attn_q_a.weight", dense_t, {kFixDim, kFixQLora});
        std::vector<GgufWriter::SparsePatch> wqb_patches;
        if (spec.non_exact_bf16 && !spec.q8_0 && s == 0) {
            wqb_patches.push_back({0u, bf16_patch(non_exact_bits)});
        }
        add(sp + "attn_q_b.weight",
            dense_t,
            {kFixQLora, std::uint64_t{kFixHeads} * kFixHeadDim},
            std::move(wqb_patches));
        add(sp + "attn_kv.weight", dense_t, {kFixDim, kFixHeadDim});
        std::vector<GgufWriter::SparsePatch> woa_patches;
        if (spec.q8_0 && s == 0) {
            woa_patches.push_back({0u, q8_patch});
        }
        add(sp + "attn_output_a.weight",
            dense_t,
            {kFixGroupIn, std::uint64_t{kFixOGroups} * kFixOLora},
            std::move(woa_patches));
        add(sp + "attn_output_b.weight", dense_t, {std::uint64_t{kFixOGroups} * kFixOLora, kFixDim});
        add(sp + "ffn_norm.weight", Type::F32, {kFixDim});
        add(sp + "ffn_gate_inp.weight", Type::F32, {kFixDim, kFixExperts});
        add(sp + "exp_probs_b.bias", Type::F32, {kFixExperts});
        if (spec.unsupported_quant && s == 0) {
            add(sp + "ffn_gate_shexp.weight", Type::Q4_0, {kFixDim, kFixInter});
        } else {
            add(sp + "ffn_gate_shexp.weight", dense_t, {kFixDim, kFixInter});
        }
        add(sp + "ffn_up_shexp.weight", dense_t, {kFixDim, kFixInter});
        add(sp + "ffn_down_shexp.weight", dense_t, {kFixInter, kFixDim});
        add(sp + "hc_attn_fn.weight", Type::F32, {std::uint64_t{kFixHcMult} * kFixDim, kFixHcMix});
        add(sp + "hc_attn_base.weight", Type::F32, {kFixHcMix});
        add(sp + "hc_attn_scale.weight", Type::F32, {3});
        add(sp + "hc_ffn_fn.weight", Type::F32, {std::uint64_t{kFixHcMult} * kFixDim, kFixHcMix});
        add(sp + "hc_ffn_base.weight", Type::F32, {kFixHcMix});
        add(sp + "hc_ffn_scale.weight", Type::F32, {3});
        std::vector<GgufWriter::SparsePatch> gate_patches;
        if (spec.corrupt_ue8m0 && s == 0) {
            gate_patches.push_back({0u, {static_cast<std::byte>(247u)}});
        }
        add(sp + "ffn_gate_exps.weight", Type::MXFP4, {kFixDim, kFixInter, kFixExperts}, std::move(gate_patches));
        add(sp + "ffn_up_exps.weight", Type::MXFP4, {kFixDim, kFixInter, kFixExperts});
        add(sp + "ffn_down_exps.weight", Type::MXFP4, {kFixInter, kFixDim, kFixExperts});
    }

    w.write(path);
    return path;
}

float first_bf16_element(const amiom::Tensor& t, Device& dev) {
    const auto first = t.view(0u, Shape{1u}, amiom::DataType::BF16);
    std::uint16_t bits = 0;
    amiom::copy_to_host(dev.compute_stream(), first, std::as_writable_bytes(std::span<std::uint16_t>{&bits, 1u}), true);
    return amiom::BFloat16{bits}.to_float();
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("load_dspark_weights rejects config, metadata, schema, dtype, and UE8M0 violations before devices") {
        TempDir dir;
        DummyDeviceSlots slots;
        Device* d0 = slots.ptr(0);
        Device* d1 = slots.ptr(1);
        Device* d3 = slots.ptr(3);
        const ModelArgs args = make_fixture_args();

        const auto base_path = write_dspark_fixture(dir.root() / "base.gguf", DsparkFixtureSpec{});
        const GgufSet base(base_path);

        // DsparkLoadConfig rejections.
        CHECK_THROWS_AS(
            (void)amiom::model::load_dspark_weights(base, args, {d0}, DsparkLoadConfig{.world_size = 2}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)amiom::model::load_dspark_weights(base, args, {}, DsparkLoadConfig{.world_size = 1}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)amiom::model::load_dspark_weights(base, args, {d0, d1}, DsparkLoadConfig{.world_size = 1}),
            std::invalid_argument);
        Device* null_dev = nullptr;
        CHECK_THROWS_AS(
            (void)amiom::model::load_dspark_weights(base, args, {null_dev}, DsparkLoadConfig{.world_size = 1}),
            std::invalid_argument);
        std::array<Device*, 4> dup{d0, d1, d0, d3};
        CHECK_THROWS_AS(
            (void)amiom::model::load_dspark_weights(
                base, args, std::vector<Device*>(dup.begin(), dup.end()), DsparkLoadConfig{.world_size = 4}),
            std::invalid_argument);

        auto expect_invalid = [&](const DsparkFixtureSpec& spec, const std::string& tag) {
            const auto p = write_dspark_fixture(dir.root() / ("bad_" + tag + ".gguf"), spec);
            const GgufSet g(p);
            CHECK_THROWS_AS(
                (void)amiom::model::load_dspark_weights(g, args, {d0}, DsparkLoadConfig{.world_size = 1}),
                std::invalid_argument);
        };
        auto expect_load_error = [&](const DsparkFixtureSpec& spec, const std::string& tag) {
            const auto p = write_dspark_fixture(dir.root() / ("bad_" + tag + ".gguf"), spec);
            const GgufSet g(p);
            CHECK_THROWS_AS(
                (void)amiom::model::load_dspark_weights(g, args, {d0}, DsparkLoadConfig{.world_size = 1}),
                amiom::LoadError);
        };

        expect_invalid(DsparkFixtureSpec{.missing_stages = true}, "missing_stages");
        expect_invalid(DsparkFixtureSpec{.bad_block_size = true}, "bad_block_size");
        expect_invalid(DsparkFixtureSpec{.bad_target_layers = true}, "bad_target_layers");
        expect_invalid(DsparkFixtureSpec{.missing_confidence = true}, "missing_confidence");
        expect_invalid(DsparkFixtureSpec{.unsupported_quant = true}, "unsupported_quant");
        expect_invalid(DsparkFixtureSpec{.wrong_conf_dtype = true}, "wrong_conf_dtype");
        expect_load_error(DsparkFixtureSpec{.wrong_conf_shape = true}, "wrong_conf_shape");
        expect_load_error(DsparkFixtureSpec{.corrupt_ue8m0 = true}, "corrupt_ue8m0");

        // Standalone dflash reader overload rejections.
        auto expect_reader_invalid = [&](const DsparkFixtureSpec& spec, const std::string& tag) {
            DsparkFixtureSpec dflash = spec;
            dflash.standalone = true;
            const auto p = write_dspark_fixture(dir.root() / ("dflash_" + tag + ".gguf"), dflash);
            const amiom::gguf::Reader r(p);
            CHECK_THROWS_AS(
                (void)amiom::model::load_dspark_weights(r, args, {d0}, DsparkLoadConfig{.world_size = 1}),
                std::invalid_argument);
        };
        expect_reader_invalid(DsparkFixtureSpec{.missing_stages = true}, "missing_stages");
        expect_reader_invalid(DsparkFixtureSpec{.missing_confidence = true}, "missing_confidence");
        expect_reader_invalid(DsparkFixtureSpec{.unsupported_quant = true}, "unsupported_quant");
        expect_reader_invalid(DsparkFixtureSpec{.bad_block_size = true}, "bad_block_size");
        {
            DsparkFixtureSpec dflash;
            dflash.standalone = true;
            dflash.corrupt_ue8m0 = true;
            const auto p = write_dspark_fixture(dir.root() / "dflash_corrupt_ue8m0.gguf", dflash);
            const amiom::gguf::Reader r(p);
            CHECK_THROWS_AS(
                (void)amiom::model::load_dspark_weights(r, args, {d0}, DsparkLoadConfig{.world_size = 1}),
                amiom::LoadError);
        }

        // Cross-overload rejection: embedded GGUF through the dflash reader overload.
        {
            const amiom::gguf::Reader r(base_path);
            CHECK_THROWS_AS(
                (void)amiom::model::load_dspark_weights(r, args, {d0}, DsparkLoadConfig{.world_size = 1}),
                std::invalid_argument);
        }
    }
}

TEST_SUITE("device") {
    TEST_CASE("device_dspark_loader_ring: embedded mtp.0..2 load, UE8M0 rejection, fp8 fallback, VRAM accounting") {
        TempDir dir;
        const ModelArgs args = make_fixture_args();

        // Embedded BF16/MXFP4 fixture.
        {
            const auto path = write_dspark_fixture(dir.root() / "embedded.gguf", DsparkFixtureSpec{});
            const GgufSet gguf(path);
            Device dev(0);
            const std::size_t before = dev.allocated_bytes();
            const auto dw = amiom::model::load_dspark_weights(gguf, args, {&dev}, DsparkLoadConfig{.world_size = 1});

            CHECK(dw.world_size == 1);
            CHECK(dw.meta.present);
            CHECK(dw.config.num_stages == 3);
            CHECK(dw.config.block_size == 5);
            CHECK(dw.config.dim == kFixDim);
            CHECK(dw.config.markov_rank == kFixMarkov);
            CHECK(dw.config.expert_count == kFixExperts);
            CHECK(dw.config.expert_used_count == 3);
            CHECK(dw.config.noise_token_id == kFixNoise);
            CHECK(dw.config.window_size == 128);
            CHECK(dw.config.vocab_size == kFixVocab);
            CHECK(dw.config.target_layer_ids == std::array<int, 3>{37, 38, 39});
            REQUIRE(dw.ranks.size() == 1u);
            const auto& rw = dw.ranks[0];
            CHECK(rw.main_proj.shape() == Shape{static_cast<std::size_t>(kFixDim), std::size_t{3} * kFixDim});
            CHECK(rw.main_proj.dtype() == amiom::DataType::BF16);
            CHECK(rw.main_norm.shape() == Shape{static_cast<std::size_t>(kFixDim)});
            CHECK(rw.main_norm.dtype() == amiom::DataType::F32);
            CHECK(rw.output_norm.shape() == Shape{static_cast<std::size_t>(kFixDim)});
            CHECK(rw.output_norm.dtype() == amiom::DataType::F32);
            CHECK(rw.conf_proj.shape() == Shape{1u, static_cast<std::size_t>(kFixDim + kFixMarkov)});
            CHECK(rw.conf_proj.dtype() == amiom::DataType::F32);
            CHECK(
                rw.markov_w1.shape() ==
                Shape{static_cast<std::size_t>(kFixVocab), static_cast<std::size_t>(kFixMarkov)});
            CHECK(rw.markov_w1.dtype() == amiom::DataType::BF16);
            CHECK(rw.markov_w2_shard.kind == amiom::model::DenseMatrixWeight::Kind::Bf16);
            CHECK(rw.markov_w2_shard.dtype() == amiom::DataType::BF16);
            CHECK(
                rw.markov_w2_shard.shape() ==
                Shape{static_cast<std::size_t>(kFixVocab), static_cast<std::size_t>(kFixMarkov)});

            for (int s = 0; s < 3; ++s) {
                const auto& sw = rw.stages[static_cast<std::size_t>(s)];
                CHECK(sw.wq_a.kind == amiom::model::DenseMatrixWeight::Kind::Bf16);
                CHECK(sw.wq_a.shape() == Shape{static_cast<std::size_t>(kFixQLora), static_cast<std::size_t>(kFixDim)});
                CHECK(sw.wq_b.kind == amiom::model::DenseMatrixWeight::Kind::Fp8);
                CHECK(sw.wq_b.dtype() == amiom::DataType::F8_E4M3);
                CHECK(
                    sw.wq_b.shape() ==
                    Shape{static_cast<std::size_t>(kFixHeads * kFixHeadDim), static_cast<std::size_t>(kFixQLora)});
                CHECK(sw.wkv.kind == amiom::model::DenseMatrixWeight::Kind::Bf16);
                CHECK(
                    sw.wkv.shape() == Shape{static_cast<std::size_t>(kFixHeadDim), static_cast<std::size_t>(kFixDim)});
                CHECK(sw.wo_a.kind == amiom::model::DenseMatrixWeight::Kind::Bf16);
                CHECK(sw.wo_a.dtype() == amiom::DataType::BF16);
                CHECK(
                    sw.wo_a.shape() == Shape{
                                           static_cast<std::size_t>(kFixOGroups),
                                           static_cast<std::size_t>(kFixOLora),
                                           static_cast<std::size_t>(kFixGroupIn)});
                CHECK(sw.wo_b.kind == amiom::model::DenseMatrixWeight::Kind::Fp8);
                CHECK(
                    sw.wo_b.shape() ==
                    Shape{static_cast<std::size_t>(kFixDim), static_cast<std::size_t>(kFixOGroups * kFixOLora)});
                CHECK(sw.shared_w1.kind == amiom::model::DenseMatrixWeight::Kind::Fp8);
                CHECK(
                    sw.shared_w1.shape() ==
                    Shape{static_cast<std::size_t>(kFixInter), static_cast<std::size_t>(kFixDim)});
                CHECK(sw.shared_w3.kind == amiom::model::DenseMatrixWeight::Kind::Fp8);
                CHECK(sw.shared_w2.kind == amiom::model::DenseMatrixWeight::Kind::Fp8);
                CHECK(
                    sw.shared_w2.shape() ==
                    Shape{static_cast<std::size_t>(kFixDim), static_cast<std::size_t>(kFixInter)});
                CHECK(sw.attn_norm.dtype() == amiom::DataType::F32);
                CHECK(sw.q_norm.dtype() == amiom::DataType::F32);
                CHECK(sw.kv_norm.dtype() == amiom::DataType::F32);
                CHECK(sw.attn_sink.dtype() == amiom::DataType::F32);
                CHECK(sw.attn_sink.shape() == Shape{static_cast<std::size_t>(kFixHeads)});
                CHECK(sw.ffn_norm.dtype() == amiom::DataType::F32);
                CHECK(sw.hc_attn_fn.dtype() == amiom::DataType::F32);
                CHECK(
                    sw.hc_attn_fn.shape() ==
                    Shape{static_cast<std::size_t>(kFixHcMix), static_cast<std::size_t>(kFixHcMult * kFixDim)});
                CHECK(sw.hc_attn_base.shape() == Shape{static_cast<std::size_t>(kFixHcMix)});
                CHECK(sw.hc_attn_scale.shape() == Shape{3u});
                CHECK(
                    sw.hc_ffn_fn.shape() ==
                    Shape{static_cast<std::size_t>(kFixHcMix), static_cast<std::size_t>(kFixHcMult * kFixDim)});
                CHECK(
                    sw.ffn_gate_weight.shape() ==
                    Shape{static_cast<std::size_t>(kFixExperts), static_cast<std::size_t>(kFixDim)});
                CHECK(sw.ffn_gate_weight.dtype() == amiom::DataType::F32);
                CHECK(sw.ffn_gate_bias.shape() == Shape{static_cast<std::size_t>(kFixExperts)});
                CHECK(sw.ffn_gate_bias.dtype() == amiom::DataType::F32);
            }

            CHECK(dw.fp8_repack_stats.attempted_matrices == 15u);
            CHECK(dw.fp8_repack_stats.repacked_matrices == 15u);
            CHECK(dw.fp8_repack_stats.fallback_matrices == 0u);
            CHECK(dw.fp8_repack_stats.bytes_saved > 0u);

            CHECK(dw.experts.num_stages == 3);
            CHECK(dw.experts.num_experts == kFixExperts);
            CHECK(dw.experts.world_size == 1);
            REQUIRE(dw.experts.pools.size() == 1u);
            REQUIRE(dw.experts.pools[0].size() == 3u);
            for (int s = 0; s < 3; ++s) {
                REQUIRE(dw.experts.stage_formats.size() == 3u);
                for (int m = 0; m < 3; ++m) {
                    CHECK(
                        dw.experts.stage_formats[static_cast<std::size_t>(s)].matrix_dtypes[m] ==
                        amiom::DataType::MXFP4);
                    CHECK(
                        dw.experts.stage_formats[static_cast<std::size_t>(s)].matrix_slice_bytes[m] ==
                        kFixExpertSliceBytes);
                }
                const auto& pool = dw.experts.pools[0][static_cast<std::size_t>(s)];
                CHECK(pool.expert_ids == std::vector<std::int32_t>{0, 1, 2, 3});
                CHECK(
                    pool.w1.shape() == Shape{
                                           static_cast<std::size_t>(kFixExperts),
                                           static_cast<std::size_t>(kFixInter),
                                           static_cast<std::size_t>(kFixDim)});
                CHECK(
                    pool.w2.shape() == Shape{
                                           static_cast<std::size_t>(kFixExperts),
                                           static_cast<std::size_t>(kFixDim),
                                           static_cast<std::size_t>(kFixInter)});
                for (int e = 0; e < kFixExperts; ++e) {
                    CHECK(dw.experts.owner_rank(s, e) == 0);
                    CHECK(dw.experts.local_slot(s, e) == e);
                }
            }
            CHECK(dw.experts.resident_bytes(0) == std::size_t{3} * kFixExperts * 3u * kFixExpertSliceBytes);
            CHECK(dw.total_vram_bytes(0) == dev.allocated_bytes() - before);
            CHECK_THROWS_AS((void)dw.total_vram_bytes(1), std::out_of_range);
            CHECK_THROWS_AS((void)dw.total_vram_bytes(-1), std::out_of_range);
        }

        // Non-exact BF16 tile falls back that matrix across ranks; others still repack.
        {
            const auto path =
                write_dspark_fixture(dir.root() / "non_exact.gguf", DsparkFixtureSpec{.non_exact_bf16 = true});
            const GgufSet gguf(path);
            Device dev(0);
            const auto dw = amiom::model::load_dspark_weights(gguf, args, {&dev}, DsparkLoadConfig{.world_size = 1});
            CHECK(dw.fp8_repack_stats.attempted_matrices == 15u);
            CHECK(dw.fp8_repack_stats.repacked_matrices == 14u);
            CHECK(dw.fp8_repack_stats.fallback_matrices == 1u);
            CHECK(dw.ranks[0].stages[0].wq_b.kind == amiom::model::DenseMatrixWeight::Kind::Bf16);
            CHECK(dw.ranks[0].stages[0].wq_b.dtype() == amiom::DataType::BF16);
            CHECK(dw.ranks[0].stages[1].wq_b.kind == amiom::model::DenseMatrixWeight::Kind::Fp8);
        }

        // Corrupted MXFP4 UE8M0 scale is rejected before any device allocation.
        {
            const auto path =
                write_dspark_fixture(dir.root() / "corrupt_ue8m0.gguf", DsparkFixtureSpec{.corrupt_ue8m0 = true});
            const GgufSet gguf(path);
            Device dev(0);
            const std::size_t before = dev.allocated_bytes();
            CHECK_THROWS_AS(
                (void)amiom::model::load_dspark_weights(gguf, args, {&dev}, DsparkLoadConfig{.world_size = 1}),
                amiom::LoadError);
            CHECK(dev.allocated_bytes() == before);
        }

        // Standalone dflash BF16 fixture at world_size=1: BF16 policy, fp8 repack, confidence head, accounting.
        {
            const auto path =
                write_dspark_fixture(dir.root() / "dspark-BF16.gguf", DsparkFixtureSpec{.standalone = true});
            const amiom::gguf::Reader reader(path);
            Device dev(0);
            const std::size_t before = dev.allocated_bytes();
            const auto dw = amiom::model::load_dspark_weights(reader, args, {&dev}, DsparkLoadConfig{.world_size = 1});

            CHECK(dw.world_size == 1);
            CHECK(dw.meta.standalone);
            CHECK(dw.config.num_stages == 3);
            CHECK(dw.config.block_size == 5);
            CHECK(dw.config.dim == kFixDim);
            CHECK(dw.config.markov_rank == kFixMarkov);
            CHECK(dw.config.expert_count == kFixExperts);
            const auto& rw = dw.ranks[0];
            CHECK(rw.main_proj.shape() == Shape{static_cast<std::size_t>(kFixDim), std::size_t{3} * kFixDim});
            CHECK(rw.main_proj.dtype() == amiom::DataType::BF16);
            CHECK(rw.conf_proj.dtype() == amiom::DataType::F32);
            CHECK(rw.conf_proj.shape() == Shape{1u, static_cast<std::size_t>(kFixDim + kFixMarkov)});
            for (int s = 0; s < 3; ++s) {
                const auto& sw = rw.stages[static_cast<std::size_t>(s)];
                CHECK(sw.wo_a.kind == amiom::model::DenseMatrixWeight::Kind::Bf16);
                CHECK(sw.wo_a.dtype() == amiom::DataType::BF16);
                CHECK(sw.wq_b.kind == amiom::model::DenseMatrixWeight::Kind::Fp8);
                CHECK(sw.wq_b.dtype() == amiom::DataType::F8_E4M3);
                CHECK(sw.wo_b.kind == amiom::model::DenseMatrixWeight::Kind::Fp8);
                CHECK(sw.shared_w1.kind == amiom::model::DenseMatrixWeight::Kind::Fp8);
                CHECK(sw.shared_w2.kind == amiom::model::DenseMatrixWeight::Kind::Fp8);
            }
            CHECK(dw.fp8_repack_stats.attempted_matrices == 15u);
            CHECK(dw.fp8_repack_stats.repacked_matrices == 15u);
            CHECK(dw.fp8_repack_stats.fallback_matrices == 0u);
            CHECK(dw.experts.resident_bytes(0) == std::size_t{3} * kFixExperts * 3u * kFixExpertSliceBytes);
            CHECK(dw.total_vram_bytes(0) == dev.allocated_bytes() - before);
        }

        // Standalone dflash Q8_0 fixture: upcast policy, GgmlQuant policy, BF16 wo_a/main_proj, accounting.
        {
            TempDir q8_dir;
            const auto path = write_dspark_fixture(
                q8_dir.root() / "dspark-Q8_0.gguf", DsparkFixtureSpec{.standalone = true, .q8_0 = true});
            const amiom::gguf::Reader reader(path);
            Device dev(0);
            const std::size_t before = dev.allocated_bytes();
            const auto dw = amiom::model::load_dspark_weights(reader, args, {&dev}, DsparkLoadConfig{.world_size = 1});

            CHECK(dw.world_size == 1);
            CHECK(dw.meta.standalone);
            CHECK(dw.config.dim == kFixDim);
            CHECK(dw.config.markov_rank == kFixMarkov);
            CHECK(dw.config.expert_count == kFixExperts);
            const auto& rw = dw.ranks[0];
            CHECK(rw.main_proj.shape() == Shape{static_cast<std::size_t>(kFixDim), std::size_t{3} * kFixDim});
            CHECK(rw.main_proj.dtype() == amiom::DataType::BF16);
            CHECK(first_bf16_element(rw.main_proj, dev) == doctest::Approx(0.5f));
            CHECK(rw.conf_proj.dtype() == amiom::DataType::F32);
            CHECK(rw.markov_w1.dtype() == amiom::DataType::BF16);
            CHECK(rw.markov_w2_shard.kind == amiom::model::DenseMatrixWeight::Kind::GgmlQuant);
            CHECK(rw.markov_w2_shard.dtype() == amiom::DataType::Q8_0);
            CHECK(
                rw.markov_w2_shard.shape() ==
                Shape{static_cast<std::size_t>(kFixVocab), static_cast<std::size_t>(kFixMarkov)});
            const auto mw2_raw = rw.markov_w2_shard.raw.to_vector<std::uint8_t>();
            const auto q8_expected = q8_block_patch(0x3400u, 2u);
            REQUIRE(mw2_raw.size() >= q8_expected.size());
            for (std::size_t i = 0; i < q8_expected.size(); ++i) {
                CHECK(mw2_raw[i] == static_cast<std::uint8_t>(q8_expected[i]));
            }

            for (int s = 0; s < 3; ++s) {
                const auto& sw = rw.stages[static_cast<std::size_t>(s)];
                CHECK(sw.wq_a.kind == amiom::model::DenseMatrixWeight::Kind::Bf16);
                CHECK(sw.wq_a.dtype() == amiom::DataType::BF16);
                CHECK(sw.wkv.kind == amiom::model::DenseMatrixWeight::Kind::Bf16);
                CHECK(sw.wkv.dtype() == amiom::DataType::BF16);
                CHECK(sw.wo_a.kind == amiom::model::DenseMatrixWeight::Kind::Bf16);
                CHECK(sw.wo_a.dtype() == amiom::DataType::BF16);
                CHECK(sw.wq_b.kind == amiom::model::DenseMatrixWeight::Kind::GgmlQuant);
                CHECK(sw.wq_b.dtype() == amiom::DataType::Q8_0);
                CHECK(sw.wo_b.kind == amiom::model::DenseMatrixWeight::Kind::GgmlQuant);
                CHECK(sw.wo_b.dtype() == amiom::DataType::Q8_0);
                CHECK(sw.shared_w1.kind == amiom::model::DenseMatrixWeight::Kind::GgmlQuant);
                CHECK(sw.shared_w1.dtype() == amiom::DataType::Q8_0);
                CHECK(sw.shared_w3.kind == amiom::model::DenseMatrixWeight::Kind::GgmlQuant);
                CHECK(sw.shared_w3.dtype() == amiom::DataType::Q8_0);
                CHECK(sw.shared_w2.kind == amiom::model::DenseMatrixWeight::Kind::GgmlQuant);
                CHECK(sw.shared_w2.dtype() == amiom::DataType::Q8_0);
                CHECK(
                    sw.shared_w1.shape() ==
                    Shape{static_cast<std::size_t>(kFixInter), static_cast<std::size_t>(kFixDim)});
                CHECK(
                    sw.wo_b.shape() ==
                    Shape{static_cast<std::size_t>(kFixDim), static_cast<std::size_t>(kFixOGroups * kFixOLora)});
            }
            CHECK(first_bf16_element(rw.stages[0].wo_a.raw, dev) == doctest::Approx(0.5f));
            CHECK(dw.fp8_repack_stats.attempted_matrices == 0u);
            CHECK(dw.fp8_repack_stats.repacked_matrices == 0u);
            CHECK(dw.fp8_repack_stats.fallback_matrices == 0u);
            CHECK(dw.experts.resident_bytes(0) == std::size_t{3} * kFixExperts * 3u * kFixExpertSliceBytes);
            CHECK(dw.total_vram_bytes(0) == dev.allocated_bytes() - before);
        }
    }
}

namespace {

constexpr int kRingDim = 64;

DsparkConfig make_ring_cfg() {
    DsparkConfig cfg;
    cfg.dim = kRingDim;
    cfg.head_dim = 512;
    cfg.rope_head_dim = 64;
    cfg.rms_norm_eps = 1e-20f;
    cfg.num_stages = 3;
    cfg.block_size = 5;
    cfg.window_size = 128;
    cfg.vocab_size = 129280;
    cfg.markov_rank = 256;
    return cfg;
}

amiom::model::DsparkWeights make_ring_weights(const DsparkConfig& cfg, Device& dev) {
    const auto dim = static_cast<std::size_t>(cfg.dim);
    const auto head = static_cast<std::size_t>(cfg.head_dim);
    const std::size_t three = 3u * dim;
    const std::uint16_t one_bf16 = amiom::BFloat16::from_float_rne(1.0f).bits;

    amiom::model::DsparkWeights w;
    w.config = cfg;
    w.meta.present = true;
    w.meta.num_stages = static_cast<std::uint32_t>(cfg.num_stages);
    w.meta.block_size = static_cast<std::uint32_t>(cfg.block_size);
    w.meta.target_layer_ids = {37, 38, 39};
    w.world_size = 1;
    w.ranks.resize(1);
    auto& rw = w.ranks[0];

    std::vector<std::uint16_t> main_proj(dim * three, 0u);
    for (std::size_t i = 0; i < dim; ++i) {
        main_proj[i * three + i] = one_bf16;
    }
    rw.main_proj = amiom::Tensor::from_vector<std::uint16_t>(
        main_proj, Shape{dim, three}, amiom::DataType::BF16, dev, &dev.compute_stream());
    const std::vector<float> main_norm(dim, 1.0f);
    rw.main_norm =
        amiom::Tensor::from_vector<float>(main_norm, Shape{dim}, amiom::DataType::F32, dev, &dev.compute_stream());

    std::vector<std::uint16_t> wkv(head * dim, 0u);
    for (std::size_t row = 0; row < head; ++row) {
        wkv[row * dim] = one_bf16;  // every output row reads main_x[0]
    }
    const std::vector<float> kv_norm(head, 1.0f);
    for (auto& sw : rw.stages) {
        sw.wkv.kind = amiom::model::DenseMatrixWeight::Kind::Bf16;
        sw.wkv.raw = amiom::Tensor::from_vector<std::uint16_t>(
            wkv, Shape{head, dim}, amiom::DataType::BF16, dev, &dev.compute_stream());
        sw.kv_norm =
            amiom::Tensor::from_vector<float>(kv_norm, Shape{head}, amiom::DataType::F32, dev, &dev.compute_stream());
    }
    return w;
}

amiom::Tensor make_ring_taps(Device& dev, const std::vector<int>& signs, std::size_t rows) {
    const std::size_t cols = 3u * static_cast<std::size_t>(kRingDim);
    std::vector<std::uint16_t> host(rows * cols, 0u);
    const std::uint16_t pos4 = amiom::BFloat16::from_float_rne(4.0f).bits;
    const std::uint16_t neg4 = static_cast<std::uint16_t>(pos4 | 0x8000u);
    for (std::size_t r = 0; r < rows; ++r) {
        const int sign = r < signs.size() ? signs[r] : 0;
        host[r * cols] = sign > 0 ? pos4 : (sign < 0 ? neg4 : 0u);
    }
    return amiom::Tensor::from_vector<std::uint16_t>(
        host, Shape{rows, cols}, amiom::DataType::BF16, dev, &dev.compute_stream());
}

std::vector<std::uint8_t> ring_raw_bytes(const amiom::Tensor& t) { return t.to_vector<std::uint8_t>(); }

float e4m3_to_f32(std::uint8_t c) {
    const int sign = (c & 0x80u) != 0u ? -1 : 1;
    const int exp = static_cast<int>((c >> 3) & 0x0Fu);
    const int mant = static_cast<int>(c & 0x07u);
    const float mag = (exp == 0) ? std::ldexp(static_cast<float>(mant), -9)
                                 : std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
    return sign < 0 ? -mag : mag;
}

float decode_compact_col(const std::vector<std::uint8_t>& bytes, std::size_t row, std::size_t col) {
    const std::size_t row_bytes = 528u;
    const std::size_t off = row * row_bytes;
    const std::size_t block = col / 32u;
    const std::uint8_t scale_byte = bytes[off + 512u + block];
    const float scale = std::ldexp(1.0f, static_cast<int>(scale_byte) - 127);
    return e4m3_to_f32(bytes[off + col]) * scale;
}

float decode_bf16_col(const std::vector<std::uint8_t>& bytes, std::size_t row, std::size_t col) {
    const std::size_t off = row * 1024u + col * 2u;
    std::uint16_t bits = 0;
    std::memcpy(&bits, bytes.data() + off, 2u);
    return amiom::BFloat16{bits}.to_float();
}

std::vector<std::int32_t> pool_topk(const DsparkRingPool& pool, int session) {
    std::vector<std::int32_t> out(133u, -99);
    pool.build_draft_topk_idxs(session, out);
    return out;
}

}  // namespace

TEST_SUITE("device") {
    // Disk writes: 8-64 MiB transient amd_comgr Tensile .co unpack on the first M > 8 hipBLASLt BF16 dispatch
    // (128-row prime/restore); the rest of the case writes ~0 B.
    // Disk writes (~58 MiB): ROCm libamd_comgr fatbin/JIT temp files in $TMPDIR on first hipBLASLt/rocBLAS init.
    TEST_CASE("device_dspark_loader_ring: ring projection, double aliasing, prime/restore parity, zero-alloc") {
        const DsparkConfig cfg = make_ring_cfg();

        for (const DsparkKvMode mode : {DsparkKvMode::CompactFp8, DsparkKvMode::Bf16Debug}) {
            Device dev(0);
            const auto weights = make_ring_weights(cfg, dev);
            const DsparkRingConfig ring_cfg{
                .world_size = 1,
                .max_sessions = 12,
                .window_size = cfg.window_size,
                .block_size = cfg.block_size,
                .mode = mode,
            };
            DsparkRingPool pool(cfg, {&dev}, ring_cfg);
            auto scratch = amiom::model::DsparkRingScratch::allocate({&dev}, 128u, cfg, mode);
            const std::size_t row_bytes = mode == DsparkKvMode::CompactFp8 ? 528u : 1024u;
            const std::size_t row_width = mode == DsparkKvMode::CompactFp8 ? 528u : 512u;
            const amiom::DataType ring_dtype =
                mode == DsparkKvMode::CompactFp8 ? amiom::DataType::U8 : amiom::DataType::BF16;
            CHECK(pool.mode() == mode);
            CHECK(pool.config().mode == mode);
            CHECK(pool.total_vram_bytes(0) == std::size_t{12} * 256u * row_bytes * 3u);
            for (int s = 0; s < 3; ++s) {
                const auto ring = pool.stage_ring(0, s);
                CHECK(ring.shape() == Shape{std::size_t{12} * 256u, row_width});
                CHECK(ring.dtype() == ring_dtype);
                const auto view = pool.session_ring_view(0, s, 0);
                CHECK(view.shape() == Shape{256u, row_width});
                CHECK(view.dtype() == ring_dtype);
            }
            CHECK_THROWS_AS((void)pool.stage_ring(-1, 0), std::out_of_range);
            CHECK_THROWS_AS((void)pool.stage_ring(0, 3), std::out_of_range);
            CHECK_THROWS_AS((void)pool.session_ring_view(0, 0, 12), std::out_of_range);
            CHECK_THROWS_AS((void)pool.cursor(12), std::out_of_range);
            CHECK_THROWS_AS((void)pool.cursor(-1), std::out_of_range);
            CHECK_THROWS_AS((void)pool.total_vram_bytes(1), std::out_of_range);

            // 1. update_context_from_taps: slots pos % 128 and mirrors pos % 128 + 128.
            const auto taps2 = make_ring_taps(dev, {+1, -1}, 2u);
            pool.update_context_from_taps(weights, 0, 0, taps2, scratch);
            CHECK(pool.cursor(0).committed_pos == 2);
            CHECK(pool.cursor(0).valid_len == 2);
            const auto topk0 = pool_topk(pool, 0);
            CHECK(topk0[0] == 0);
            CHECK(topk0[1] == 1);
            for (int c = 2; c < 128; ++c) {
                CHECK(topk0[static_cast<std::size_t>(c)] == -1);
            }
            for (int j = 0; j < 5; ++j) {
                CHECK(topk0[static_cast<std::size_t>(128 + j)] == 128 + j);
            }

            std::vector<std::vector<std::uint8_t>> stage0(3);
            for (int s = 0; s < 3; ++s) {
                const auto bytes = ring_raw_bytes(pool.session_ring_view(0, s, 0));
                stage0[static_cast<std::size_t>(s)] = bytes;
                REQUIRE(bytes.size() == 256u * row_bytes);
                CHECK(bytes == stage0[0]);
                // Row 0 and its mirror 128 are identical; row 1 and mirror 129 are identical.
                CHECK(
                    std::equal(
                        bytes.begin(),
                        bytes.begin() + static_cast<long>(row_bytes),
                        bytes.begin() + static_cast<long>(128 * row_bytes)));
                CHECK(
                    std::equal(
                        bytes.begin() + static_cast<long>(row_bytes),
                        bytes.begin() + static_cast<long>(2 * row_bytes),
                        bytes.begin() + static_cast<long>(129 * row_bytes)));
                // Row 0 (+4) and row 1 (-4) differ; untouched row 2 is zero.
                CHECK(!std::equal(
                    bytes.begin(),
                    bytes.begin() + static_cast<long>(row_bytes),
                    bytes.begin() + static_cast<long>(row_bytes)));
                CHECK(
                    std::all_of(
                        bytes.begin() + static_cast<long>(2 * row_bytes),
                        bytes.begin() + static_cast<long>(3 * row_bytes),
                        [](std::uint8_t v) { return v == 0u; }));
                if (mode == DsparkKvMode::Bf16Debug) {
                    CHECK(decode_bf16_col(bytes, 0, 0) == doctest::Approx(1.0f));
                    CHECK(decode_bf16_col(bytes, 0, 127) == doctest::Approx(1.0f));
                    CHECK(decode_bf16_col(bytes, 0, 448) == doctest::Approx(1.0f));
                    CHECK(decode_bf16_col(bytes, 0, 511) == doctest::Approx(1.0f));
                    CHECK(decode_bf16_col(bytes, 1, 0) == doctest::Approx(-1.0f));
                    CHECK(decode_bf16_col(bytes, 1, 511) == doctest::Approx(-1.0f));
                } else {
                    CHECK(decode_compact_col(bytes, 0, 0) == doctest::Approx(1.0f).epsilon(0.02));
                    CHECK(decode_compact_col(bytes, 0, 447) == doctest::Approx(1.0f).epsilon(0.02));
                    CHECK(decode_compact_col(bytes, 0, 448) == doctest::Approx(1.0f).epsilon(0.02));
                    CHECK(decode_compact_col(bytes, 0, 511) == doctest::Approx(1.0f).epsilon(0.02));
                    CHECK(decode_compact_col(bytes, 1, 0) == doctest::Approx(-1.0f).epsilon(0.02));
                }
            }

            // 2. Absolute window-RoPE at pos=1: first 448 columns unchanged, last 64 rotated.
            const auto taps_pos1 = make_ring_taps(dev, {+1}, 1u);
            pool.update_context_from_taps(weights, 2, 1, taps_pos1, scratch);
            CHECK(pool.cursor(2).committed_pos == 2);
            CHECK(pool.cursor(2).valid_len == 1);
            const auto topk2 = pool_topk(pool, 2);
            CHECK(topk2[1] == 1);
            CHECK(topk2[0] == -1);
            for (int s = 0; s < 3; ++s) {
                const auto bytes = ring_raw_bytes(pool.session_ring_view(0, s, 2));
                CHECK(
                    std::equal(
                        bytes.begin() + static_cast<long>(row_bytes),
                        bytes.begin() + static_cast<long>(2 * row_bytes),
                        bytes.begin() + static_cast<long>(129 * row_bytes)));
                const float c1 = std::cos(1.0f);
                const float s1 = std::sin(1.0f);
                if (mode == DsparkKvMode::Bf16Debug) {
                    CHECK(decode_bf16_col(bytes, 1, 0) == doctest::Approx(1.0f));
                    CHECK(decode_bf16_col(bytes, 1, 447) == doctest::Approx(1.0f));
                    CHECK(decode_bf16_col(bytes, 1, 448) == doctest::Approx(c1 - s1).epsilon(0.02));
                    CHECK(decode_bf16_col(bytes, 1, 449) == doctest::Approx(s1 + c1).epsilon(0.02));
                } else {
                    CHECK(decode_compact_col(bytes, 1, 0) == doctest::Approx(1.0f).epsilon(0.02));
                    CHECK(decode_compact_col(bytes, 1, 447) == doctest::Approx(1.0f).epsilon(0.02));
                    CHECK(decode_compact_col(bytes, 1, 448) == doctest::Approx(c1 - s1).epsilon(0.2));
                    CHECK(decode_compact_col(bytes, 1, 449) == doctest::Approx(s1 + c1).epsilon(0.08));
                }
            }

            // 3. Wrap-around: pos 127 -> slot 127+255, pos 128 -> slot 0+128.
            const auto taps_wrap = make_ring_taps(dev, {+1, +1}, 2u);
            pool.update_context_from_taps(weights, 3, 127, taps_wrap, scratch);
            CHECK(pool.cursor(3).committed_pos == 129);
            CHECK(pool.cursor(3).valid_len == 2);
            const auto topk3 = pool_topk(pool, 3);
            CHECK(topk3[0] == 0);
            CHECK(topk3[127] == 127);
            for (int c = 1; c < 127; ++c) {
                CHECK(topk3[static_cast<std::size_t>(c)] == -1);
            }
            for (int s = 0; s < 3; ++s) {
                const auto bytes = ring_raw_bytes(pool.session_ring_view(0, s, 3));
                CHECK(
                    std::equal(
                        bytes.begin() + static_cast<long>(127 * row_bytes),
                        bytes.begin() + static_cast<long>(128 * row_bytes),
                        bytes.begin() + static_cast<long>(255 * row_bytes)));
                CHECK(
                    std::equal(
                        bytes.begin(),
                        bytes.begin() + static_cast<long>(row_bytes),
                        bytes.begin() + static_cast<long>(128 * row_bytes)));
                CHECK(
                    std::all_of(
                        bytes.begin() + static_cast<long>(1 * row_bytes),
                        bytes.begin() + static_cast<long>(2 * row_bytes),
                        [](std::uint8_t v) { return v == 0u; }));
                if (mode == DsparkKvMode::Bf16Debug) {
                    CHECK(decode_bf16_col(bytes, 127, 0) == doctest::Approx(1.0f));
                    CHECK(decode_bf16_col(bytes, 0, 0) == doctest::Approx(1.0f));
                } else {
                    CHECK(decode_compact_col(bytes, 127, 0) == doctest::Approx(1.0f).epsilon(0.02));
                    CHECK(decode_compact_col(bytes, 0, 0) == doctest::Approx(1.0f).epsilon(0.02));
                }
            }

            // 4. update_context_batch matches separate update_context_from_taps calls.
            const auto taps4 = make_ring_taps(dev, {+1, -1, +1, +1}, 4u);
            const std::vector<amiom::model::DsparkContextUpdate> updates{
                {.session_id = 4, .start_pos = 0, .tap_row_offset = 0, .row_count = 2},
                {.session_id = 5, .start_pos = 5, .tap_row_offset = 2, .row_count = 2},
            };
            pool.update_context_batch(weights, updates, taps4, scratch);
            CHECK(pool.cursor(4).committed_pos == 2);
            CHECK(pool.cursor(4).valid_len == 2);
            CHECK(pool.cursor(5).committed_pos == 7);
            CHECK(pool.cursor(5).valid_len == 2);
            const auto topk5 = pool_topk(pool, 5);
            CHECK(topk5[5] == 5);
            CHECK(topk5[6] == 6);
            CHECK(topk5[4] == -1);

            const auto taps_first2 = make_ring_taps(dev, {+1, -1}, 2u);
            pool.update_context_from_taps(weights, 6, 0, taps_first2, scratch);
            const auto taps_rows23 = taps4.view(
                std::size_t{2} * 3u * kRingDim * sizeof(std::uint16_t),
                Shape{2u, 3u * static_cast<std::size_t>(kRingDim)},
                amiom::DataType::BF16);
            pool.update_context_from_taps(weights, 7, 5, taps_rows23, scratch);
            for (int s = 0; s < 3; ++s) {
                CHECK(
                    ring_raw_bytes(pool.session_ring_view(0, s, 4)) == ring_raw_bytes(pool.session_ring_view(0, s, 6)));
                CHECK(
                    ring_raw_bytes(pool.session_ring_view(0, s, 5)) == ring_raw_bytes(pool.session_ring_view(0, s, 7)));
            }

            // 5. prime_prompt_tail_128(130) and restore_from_prompt_cache_taps(130) consume the same 128-row BF16
            // payload (rows [pos-128, pos) = [2, 130)) and match bit-for-bit across stages 0..2. Distinct row signs
            // expose row-order or start_pos mapping errors.
            std::vector<int> tail_signs(128u, +1);
            tail_signs[1] = -1;
            tail_signs[64] = -1;
            tail_signs[126] = -1;
            const auto tail128 = make_ring_taps(dev, tail_signs, 128u);
            pool.prime_prompt_tail_128(weights, 8, 130, tail128, scratch);
            CHECK(pool.cursor(8).committed_pos == 130);
            CHECK(pool.cursor(8).valid_len == 128);
            const auto topk8 = pool_topk(pool, 8);
            for (int c = 0; c < 128; ++c) {
                CHECK(topk8[static_cast<std::size_t>(c)] == c);
            }
            pool.restore_from_prompt_cache_taps(weights, 9, 130, tail128, scratch);
            CHECK(pool.cursor(9).committed_pos == 130);
            CHECK(pool.cursor(9).valid_len == 128);
            const auto topk9 = pool_topk(pool, 9);
            for (int c = 0; c < 128; ++c) {
                CHECK(topk9[static_cast<std::size_t>(c)] == c);
            }
            const float c2 = std::cos(2.0f);
            const float s2 = std::sin(2.0f);
            const float c128 = std::cos(128.0f);
            const float s128 = std::sin(128.0f);
            std::vector<std::uint8_t> prime_stage0;
            for (int s = 0; s < 3; ++s) {
                const auto prime_bytes = ring_raw_bytes(pool.session_ring_view(0, s, 8));
                const auto restore_bytes = ring_raw_bytes(pool.session_ring_view(0, s, 9));
                CHECK(prime_bytes == restore_bytes);
                if (s == 0) {
                    prime_stage0 = prime_bytes;
                } else {
                    CHECK(prime_bytes == prime_stage0);
                }
                // Position 2 (payload row 0, sign +1) lands in slot 2 and its mirror at 130.
                CHECK(
                    std::equal(
                        prime_bytes.begin() + static_cast<long>(2 * row_bytes),
                        prime_bytes.begin() + static_cast<long>(3 * row_bytes),
                        prime_bytes.begin() + static_cast<long>(130 * row_bytes)));
                // Position 128 (payload row 126, sign -1) lands in slot 0 and its mirror at 128.
                CHECK(
                    std::equal(
                        prime_bytes.begin(),
                        prime_bytes.begin() + static_cast<long>(row_bytes),
                        prime_bytes.begin() + static_cast<long>(128 * row_bytes)));
                if (mode == DsparkKvMode::Bf16Debug) {
                    CHECK(decode_bf16_col(prime_bytes, 2, 0) == doctest::Approx(1.0f));
                    CHECK(decode_bf16_col(prime_bytes, 3, 0) == doctest::Approx(-1.0f));
                    CHECK(decode_bf16_col(prime_bytes, 0, 0) == doctest::Approx(-1.0f));
                    CHECK(decode_bf16_col(prime_bytes, 2, 448) == doctest::Approx(c2 - s2).epsilon(0.02));
                    CHECK(decode_bf16_col(prime_bytes, 2, 449) == doctest::Approx(s2 + c2).epsilon(0.02));
                    CHECK(decode_bf16_col(prime_bytes, 0, 448) == doctest::Approx(-(c128 - s128)).epsilon(0.02));
                    CHECK(decode_bf16_col(prime_bytes, 0, 449) == doctest::Approx(-(s128 + c128)).epsilon(0.02));
                } else {
                    CHECK(decode_compact_col(prime_bytes, 2, 0) == doctest::Approx(1.0f).epsilon(0.02));
                    CHECK(decode_compact_col(prime_bytes, 3, 0) == doctest::Approx(-1.0f).epsilon(0.02));
                    CHECK(decode_compact_col(prime_bytes, 0, 0) == doctest::Approx(-1.0f).epsilon(0.02));
                    CHECK(decode_compact_col(prime_bytes, 2, 448) == doctest::Approx(c2 - s2).epsilon(0.2));
                    CHECK(decode_compact_col(prime_bytes, 2, 449) == doctest::Approx(s2 + c2).epsilon(0.08));
                    CHECK(decode_compact_col(prime_bytes, 0, 448) == doctest::Approx(-(c128 - s128)).epsilon(0.2));
                    CHECK(decode_compact_col(prime_bytes, 0, 449) == doctest::Approx(-(s128 + c128)).epsilon(0.08));
                }
            }

            // 5b. A caller-supplied stream and back-to-back async updates reuse the persisted staging buffers.
            {
                amiom::Stream custom_stream(dev);
                const auto taps_a = make_ring_taps(dev, {+1}, 1u);
                const auto taps_b = make_ring_taps(dev, {-1, +1}, 2u);
                pool.update_context_from_taps(weights, 10, 0, taps_a, scratch, &custom_stream);
                pool.update_context_from_taps(weights, 10, 0, taps_b, scratch, &custom_stream);
                CHECK(pool.cursor(10).committed_pos == 2);
                CHECK(pool.cursor(10).valid_len == 2);
                custom_stream.synchronize();
                const auto bytes = ring_raw_bytes(pool.session_ring_view(0, 0, 10));
                if (mode == DsparkKvMode::Bf16Debug) {
                    CHECK(decode_bf16_col(bytes, 0, 0) == doctest::Approx(-1.0f));
                    CHECK(decode_bf16_col(bytes, 1, 0) == doctest::Approx(1.0f));
                } else {
                    CHECK(decode_compact_col(bytes, 0, 0) == doctest::Approx(-1.0f).epsilon(0.02));
                    CHECK(decode_compact_col(bytes, 1, 0) == doctest::Approx(1.0f).epsilon(0.02));
                }
            }

            // 5c. A fresh pool's ring zeroing is ordered before the first custom-stream update.
            {
                const DsparkRingConfig fresh_cfg{
                    .world_size = 1,
                    .max_sessions = 1,
                    .window_size = cfg.window_size,
                    .block_size = cfg.block_size,
                    .mode = mode,
                };
                DsparkRingPool fresh_pool(cfg, {&dev}, fresh_cfg);
                auto fresh_scratch = amiom::model::DsparkRingScratch::allocate({&dev}, 2u, cfg, mode);
                amiom::Stream custom_stream(dev);
                const auto taps = make_ring_taps(dev, {+1, -1}, 2u);
                fresh_pool.update_context_from_taps(weights, 0, 0, taps, fresh_scratch, &custom_stream);
                custom_stream.synchronize();
                const auto bytes = ring_raw_bytes(fresh_pool.session_ring_view(0, 0, 0));
                if (mode == DsparkKvMode::Bf16Debug) {
                    CHECK(decode_bf16_col(bytes, 0, 0) == doctest::Approx(1.0f));
                    CHECK(decode_bf16_col(bytes, 1, 0) == doctest::Approx(-1.0f));
                } else {
                    CHECK(decode_compact_col(bytes, 0, 0) == doctest::Approx(1.0f).epsilon(0.02));
                    CHECK(decode_compact_col(bytes, 1, 0) == doctest::Approx(-1.0f).epsilon(0.02));
                }
            }

            // 6. Rejections.
            const auto tail5 = make_ring_taps(dev, std::vector<int>(5, -1), 5u);
            CHECK_THROWS_AS(pool.prime_prompt_tail_128(weights, 1, -1, tail5, scratch), std::invalid_argument);
            const auto tail6 = make_ring_taps(dev, std::vector<int>(6, +1), 6u);
            CHECK_THROWS_AS(pool.prime_prompt_tail_128(weights, 1, 5, tail6, scratch), std::invalid_argument);
            const auto zero_cols = 3u * static_cast<std::size_t>(kRingDim);
            const auto zero_wrong_dtype = amiom::Tensor::from_vector<float>(
                std::span<const float>{}, Shape{0u, zero_cols}, amiom::DataType::F32, dev, &dev.compute_stream());
            CHECK_THROWS_AS(
                pool.prime_prompt_tail_128(weights, 1, 0, zero_wrong_dtype, scratch), std::invalid_argument);
            CHECK_THROWS_AS(pool.prime_prompt_tail_128(weights, 1, 0, tail5, scratch), std::invalid_argument);
            const auto zero_bf16 = amiom::Tensor::from_vector<std::uint16_t>(
                std::span<const std::uint16_t>{},
                Shape{0u, zero_cols},
                amiom::DataType::BF16,
                dev,
                &dev.compute_stream());
            pool.prime_prompt_tail_128(weights, 1, 0, zero_bf16, scratch);
            CHECK(pool.cursor(1).committed_pos == 0);
            CHECK(pool.cursor(1).valid_len == 0);
            {
                Device other_dev(0);
                amiom::Stream foreign_stream(other_dev);
                const auto cursor8 = pool.cursor(8);
                CHECK_THROWS_AS(
                    pool.prime_prompt_tail_128(weights, 8, 130, tail128, scratch, &foreign_stream),
                    std::invalid_argument);
                CHECK(pool.cursor(8).committed_pos == cursor8.committed_pos);
                CHECK(pool.cursor(8).valid_len == cursor8.valid_len);
                CHECK_THROWS_AS(
                    pool.restore_from_prompt_cache_taps(weights, 8, 130, tail128, scratch, &foreign_stream),
                    std::invalid_argument);
                CHECK(pool.cursor(8).committed_pos == cursor8.committed_pos);
                CHECK(pool.cursor(8).valid_len == cursor8.valid_len);
            }
            CHECK_THROWS_AS(pool.restore_from_prompt_cache_taps(weights, 1, 5, tail5, scratch), std::invalid_argument);
            CHECK_THROWS_AS(
                pool.restore_from_prompt_cache_taps(weights, 1, -1, tail128, scratch), std::invalid_argument);
            const auto taps100 = make_ring_taps(dev, std::vector<int>(100, +1), 100u);
            const std::vector<amiom::model::DsparkContextUpdate> too_many{
                {.session_id = 1, .start_pos = 0, .tap_row_offset = 0, .row_count = 100},
                {.session_id = 2, .start_pos = 0, .tap_row_offset = 0, .row_count = 100},
            };
            CHECK_THROWS_AS(pool.update_context_batch(weights, too_many, taps100, scratch), std::invalid_argument);
            const std::vector<amiom::model::DsparkContextUpdate> too_long{
                {.session_id = 1, .start_pos = 0, .tap_row_offset = 0, .row_count = 129},
            };
            const auto taps129 = make_ring_taps(dev, std::vector<int>(129, +1), 129u);
            CHECK_THROWS_AS(pool.update_context_batch(weights, too_long, taps129, scratch), std::invalid_argument);

            // Empty update batch is a no-op.
            const auto cursor_before = pool.cursor(0);
            pool.update_context_batch(weights, std::span<const amiom::model::DsparkContextUpdate>{}, taps2, scratch);
            CHECK(pool.cursor(0).committed_pos == cursor_before.committed_pos);
            CHECK(pool.cursor(0).valid_len == cursor_before.valid_len);

            // Zero device-allocation growth across repeated ring calls with preallocated tensors.
            const std::size_t alloc_repeat = dev.allocated_bytes();
            for (int rep = 0; rep < 3; ++rep) {
                pool.update_context_from_taps(weights, 0, 0, taps2, scratch);
                pool.update_context_batch(weights, updates, taps4, scratch);
                pool.prime_prompt_tail_128(weights, 8, 130, tail128, scratch);
                pool.restore_from_prompt_cache_taps(weights, 9, 130, tail128, scratch);
                pool.rollback_to_accepted(0, 1);
                pool.invalidate_on_skip(0);
                pool.reset_session(0);
                (void)pool_topk(pool, 8);
            }
            CHECK(dev.allocated_bytes() == alloc_repeat);
        }
    }

    TEST_CASE("device_dspark_loader_ring: zero-copy rollback, overwrite parity, skip invalidation, and lifecycle") {
        const DsparkConfig cfg = make_ring_cfg();
        Device dev(0);
        const auto weights = make_ring_weights(cfg, dev);

        for (const DsparkKvMode mode : {DsparkKvMode::CompactFp8, DsparkKvMode::Bf16Debug}) {
            const DsparkRingConfig ring_cfg{
                .world_size = 1,
                .max_sessions = 4,
                .window_size = cfg.window_size,
                .block_size = cfg.block_size,
                .mode = mode,
            };
            DsparkRingPool pool(cfg, {&dev}, ring_cfg);
            auto scratch = amiom::model::DsparkRingScratch::allocate({&dev}, 8u, cfg, mode);
            // Accepted + rejected rows: [+, +, -, +, -].
            const auto taps5 = make_ring_taps(dev, {+1, +1, -1, +1, -1}, 5u);
            pool.update_context_from_taps(weights, 0, 0, taps5, scratch);
            CHECK(pool.cursor(0).committed_pos == 5);
            CHECK(pool.cursor(0).valid_len == 5);
            std::vector<std::vector<std::uint8_t>> before_rollback(3);
            for (int s = 0; s < 3; ++s) {
                before_rollback[static_cast<std::size_t>(s)] = ring_raw_bytes(pool.session_ring_view(0, s, 0));
            }

            const std::size_t alloc_before_rollback = dev.allocated_bytes();
            pool.rollback_to_accepted(0, 3);
            CHECK(pool.cursor(0).committed_pos == 3);
            CHECK(pool.cursor(0).valid_len == 3);
            CHECK(dev.allocated_bytes() == alloc_before_rollback);
            for (int s = 0; s < 3; ++s) {
                CHECK(ring_raw_bytes(pool.session_ring_view(0, s, 0)) == before_rollback[static_cast<std::size_t>(s)]);
            }
            const auto topk_after_rollback = pool_topk(pool, 0);
            for (int c = 0; c < 128; ++c) {
                CHECK(topk_after_rollback[static_cast<std::size_t>(c)] == (c < 3 ? c : -1));
            }

            // Overwrite rejected slots in place with new accepted rows; a fresh session fed the accepted
            // sequence ends with identical ring bytes.
            const auto accepted_prefix = make_ring_taps(dev, {+1, +1, -1}, 3u);
            pool.update_context_from_taps(weights, 1, 0, accepted_prefix, scratch);
            const auto replacement = make_ring_taps(dev, {+1, -1, -1}, 3u);
            pool.update_context_from_taps(weights, 0, 3, replacement, scratch);
            pool.update_context_from_taps(weights, 1, 3, replacement, scratch);
            CHECK(pool.cursor(0).committed_pos == 6);
            CHECK(pool.cursor(0).valid_len == 6);
            CHECK(pool.cursor(1).committed_pos == 6);
            CHECK(pool.cursor(1).valid_len == 6);
            for (int s = 0; s < 3; ++s) {
                CHECK(
                    ring_raw_bytes(pool.session_ring_view(0, s, 0)) == ring_raw_bytes(pool.session_ring_view(0, s, 1)));
            }
            CHECK(pool_topk(pool, 0) == pool_topk(pool, 1));

            // invalidate_on_skip clears validity without touching bytes; the next update refills cleanly.
            const auto taps4 = make_ring_taps(dev, {+1, +1, +1, +1}, 4u);
            pool.update_context_from_taps(weights, 2, 0, taps4, scratch);
            std::vector<std::vector<std::uint8_t>> before_invalidate(3);
            for (int s = 0; s < 3; ++s) {
                before_invalidate[static_cast<std::size_t>(s)] = ring_raw_bytes(pool.session_ring_view(0, s, 2));
            }
            pool.invalidate_on_skip(2);
            CHECK(pool.cursor(2).committed_pos == 4);
            CHECK(pool.cursor(2).valid_len == 0);
            for (int s = 0; s < 3; ++s) {
                CHECK(
                    ring_raw_bytes(pool.session_ring_view(0, s, 2)) == before_invalidate[static_cast<std::size_t>(s)]);
            }
            const auto topk_skipped = pool_topk(pool, 2);
            for (int c = 0; c < 128; ++c) {
                CHECK(topk_skipped[static_cast<std::size_t>(c)] == -1);
            }
            for (int j = 0; j < 5; ++j) {
                CHECK(topk_skipped[static_cast<std::size_t>(128 + j)] == 128 + j);
            }
            const auto taps2 = make_ring_taps(dev, {-1, -1}, 2u);
            pool.update_context_from_taps(weights, 2, 4, taps2, scratch);
            CHECK(pool.cursor(2).committed_pos == 6);
            CHECK(pool.cursor(2).valid_len == 2);
            const auto topk_resumed = pool_topk(pool, 2);
            CHECK(topk_resumed[4] == 4);
            CHECK(topk_resumed[5] == 5);
            for (int c = 0; c < 128; ++c) {
                if (c != 4 && c != 5) {
                    CHECK(topk_resumed[static_cast<std::size_t>(c)] == -1);
                }
            }
            // Stale rows 0..3 remain in memory but are masked; rows 4..5 hold the new values.
            const auto bytes_row_bytes = mode == DsparkKvMode::CompactFp8 ? 528u : 1024u;
            for (int s = 0; s < 3; ++s) {
                const auto bytes = ring_raw_bytes(pool.session_ring_view(0, s, 2));
                const auto& old = before_invalidate[static_cast<std::size_t>(s)];
                CHECK(std::equal(old.begin(), old.begin() + static_cast<long>(4 * bytes_row_bytes), bytes.begin()));
                if (mode == DsparkKvMode::Bf16Debug) {
                    CHECK(decode_bf16_col(bytes, 4, 0) == doctest::Approx(-1.0f));
                    CHECK(decode_bf16_col(bytes, 5, 0) == doctest::Approx(-1.0f));
                } else {
                    CHECK(decode_compact_col(bytes, 4, 0) == doctest::Approx(-1.0f).epsilon(0.02));
                }
            }

            // reset_session zeros the cursor without clearing ring bytes.
            std::vector<std::vector<std::uint8_t>> before_reset(3);
            for (int s = 0; s < 3; ++s) {
                before_reset[static_cast<std::size_t>(s)] = ring_raw_bytes(pool.session_ring_view(0, s, 2));
            }
            pool.reset_session(2);
            CHECK(pool.cursor(2).committed_pos == 0);
            CHECK(pool.cursor(2).valid_len == 0);
            for (int s = 0; s < 3; ++s) {
                CHECK(ring_raw_bytes(pool.session_ring_view(0, s, 2)) == before_reset[static_cast<std::size_t>(s)]);
            }
            const auto topk_reset = pool_topk(pool, 2);
            for (int c = 0; c < 128; ++c) {
                CHECK(topk_reset[static_cast<std::size_t>(c)] == -1);
            }

            CHECK_THROWS_AS(pool.rollback_to_accepted(0, -1), std::invalid_argument);
            CHECK_THROWS_AS(pool.rollback_to_accepted(0, 7), std::invalid_argument);
            pool.rollback_to_accepted(0, 0);
            CHECK(pool.cursor(0).committed_pos == 0);
            CHECK(pool.cursor(0).valid_len == 0);
            CHECK_THROWS_AS(pool.rollback_to_accepted(4, 0), std::out_of_range);
            CHECK_THROWS_AS(pool.invalidate_on_skip(-1), std::out_of_range);
            CHECK_THROWS_AS(pool.reset_session(4), std::out_of_range);
            std::vector<std::int32_t> bad_session_out(133u, 0);
            CHECK_THROWS_AS(pool.build_draft_topk_idxs(4, bad_session_out), std::out_of_range);

            // Zero device-allocation growth across repeated lifecycle calls.
            const std::size_t alloc_repeat = dev.allocated_bytes();
            for (int rep = 0; rep < 3; ++rep) {
                pool.update_context_from_taps(weights, 0, 0, taps5, scratch);
                pool.rollback_to_accepted(0, 2);
                pool.invalidate_on_skip(0);
                pool.reset_session(0);
                (void)pool_topk(pool, 0);
            }
            CHECK(dev.allocated_bytes() == alloc_repeat);
        }
    }
}

namespace {

std::filesystem::path require_env_path(const char* name) {
    const char* v = std::getenv(name);  // NOLINT(concurrency-mt-unsafe): test startup read
    REQUIRE(v != nullptr);
    REQUIRE(*v != '\0');
    return std::filesystem::path(v);
}

void check_dspark_4gpu_experts(const amiom::model::DsparkWeights& dw, const std::array<Device*, 4>& devs) {
    CHECK(dw.experts.num_stages == 3);
    CHECK(dw.experts.num_experts == 128);
    CHECK(dw.experts.world_size == 4);
    REQUIRE(dw.experts.stage_formats.size() == 3u);
    REQUIRE(dw.experts.pools.size() == 4u);
    for (int s = 0; s < 3; ++s) {
        for (int m = 0; m < 3; ++m) {
            CHECK(dw.experts.stage_formats[static_cast<std::size_t>(s)].matrix_dtypes[m] == amiom::DataType::MXFP4);
            CHECK(dw.experts.stage_formats[static_cast<std::size_t>(s)].matrix_slice_bytes[m] == 6'266'880u);
        }
    }
    int covered = 0;
    for (int s = 0; s < 3; ++s) {
        for (int e = 0; e < 128; ++e) {
            const int owner = dw.experts.owner_rank(s, e);
            const std::int32_t slot = dw.experts.local_slot(s, e);
            REQUIRE(owner >= 0);
            REQUIRE(owner < 4);
            REQUIRE(slot >= 0);
            REQUIRE(slot < 32);
            const auto& pool = dw.experts.pools[static_cast<std::size_t>(owner)][static_cast<std::size_t>(s)];
            REQUIRE(static_cast<std::size_t>(slot) < pool.expert_ids.size());
            CHECK(pool.expert_ids[static_cast<std::size_t>(slot)] == e);
            ++covered;
        }
    }
    CHECK(covered == 384);
    for (int r = 0; r < 4; ++r) {
        REQUIRE(dw.experts.pools[static_cast<std::size_t>(r)].size() == 3u);
        for (int s = 0; s < 3; ++s) {
            const auto& pool = dw.experts.pools[static_cast<std::size_t>(r)][static_cast<std::size_t>(s)];
            REQUIRE(pool.expert_ids.size() == 32u);
            CHECK(pool.w1.shape() == Shape{32u, 2304u, 5120u});
            CHECK(pool.w3.shape() == Shape{32u, 2304u, 5120u});
            CHECK(pool.w2.shape() == Shape{32u, 5120u, 2304u});
            CHECK(pool.w1.dtype() == amiom::DataType::MXFP4);
            CHECK(pool.w2.dtype() == amiom::DataType::MXFP4);
            CHECK(&pool.w1.device() == devs[static_cast<std::size_t>(r)]);
        }
        CHECK(dw.experts.resident_bytes(r) == 1'804'861'440u);
    }
}

void check_dspark_4gpu_dense(const amiom::model::DsparkWeights& dw, const bool expect_q8_0) {
    REQUIRE(dw.ranks.size() == 4u);
    for (int r = 0; r < 4; ++r) {
        const auto& rw = dw.ranks[static_cast<std::size_t>(r)];
        CHECK(rw.main_proj.shape() == Shape{5120u, 15360u});
        CHECK(rw.main_proj.dtype() == amiom::DataType::BF16);
        CHECK(rw.main_norm.shape() == Shape{5120u});
        CHECK(rw.main_norm.dtype() == amiom::DataType::F32);
        CHECK(rw.output_norm.shape() == Shape{5120u});
        CHECK(rw.conf_proj.shape() == Shape{1u, 5376u});
        CHECK(rw.conf_proj.dtype() == amiom::DataType::F32);
        CHECK(rw.markov_w1.shape() == Shape{129280u, 256u});
        CHECK(rw.markov_w1.dtype() == amiom::DataType::BF16);
        CHECK(rw.markov_w2_shard.shape() == Shape{32320u, 256u});
        CHECK(rw.markov_w2_shard.kind != amiom::model::DenseMatrixWeight::Kind::Fp8);
        for (int s = 0; s < 3; ++s) {
            const auto& sw = rw.stages[static_cast<std::size_t>(s)];
            CHECK(sw.wq_a.kind == amiom::model::DenseMatrixWeight::Kind::Bf16);
            CHECK(sw.wq_a.dtype() == amiom::DataType::BF16);
            CHECK(sw.wq_a.shape() == Shape{1280u, 5120u});
            CHECK(sw.wkv.kind == amiom::model::DenseMatrixWeight::Kind::Bf16);
            CHECK(sw.wkv.dtype() == amiom::DataType::BF16);
            CHECK(sw.wkv.shape() == Shape{512u, 5120u});
            CHECK(sw.wo_a.kind == amiom::model::DenseMatrixWeight::Kind::Bf16);
            CHECK(sw.wo_a.dtype() == amiom::DataType::BF16);
            CHECK(sw.wo_a.shape() == Shape{2u, 1024u, 4096u});
            CHECK(sw.wq_b.shape() == Shape{8192u, 1280u});
            CHECK(sw.wo_b.shape() == Shape{5120u, 2048u});
            CHECK(sw.shared_w1.shape() == Shape{576u, 5120u});
            CHECK(sw.shared_w3.shape() == Shape{576u, 5120u});
            CHECK(sw.shared_w2.shape() == Shape{5120u, 576u});
            if (expect_q8_0) {
                CHECK(sw.wq_b.kind == amiom::model::DenseMatrixWeight::Kind::GgmlQuant);
                CHECK(sw.wq_b.dtype() == amiom::DataType::Q8_0);
                CHECK(sw.wo_b.kind == amiom::model::DenseMatrixWeight::Kind::GgmlQuant);
                CHECK(sw.wo_b.dtype() == amiom::DataType::Q8_0);
                CHECK(sw.shared_w1.kind == amiom::model::DenseMatrixWeight::Kind::GgmlQuant);
                CHECK(sw.shared_w1.dtype() == amiom::DataType::Q8_0);
                CHECK(sw.shared_w3.kind == amiom::model::DenseMatrixWeight::Kind::GgmlQuant);
                CHECK(sw.shared_w3.dtype() == amiom::DataType::Q8_0);
                CHECK(sw.shared_w2.kind == amiom::model::DenseMatrixWeight::Kind::GgmlQuant);
                CHECK(sw.shared_w2.dtype() == amiom::DataType::Q8_0);
            }
            CHECK(sw.attn_sink.shape() == Shape{16u});
            CHECK(sw.attn_sink.dtype() == amiom::DataType::F32);
            CHECK(sw.q_norm.shape() == Shape{1280u});
            CHECK(sw.kv_norm.shape() == Shape{512u});
            CHECK(sw.ffn_gate_weight.shape() == Shape{128u, 5120u});
            CHECK(sw.ffn_gate_weight.dtype() == amiom::DataType::F32);
            CHECK(sw.ffn_gate_bias.shape() == Shape{128u});
            CHECK(sw.hc_attn_fn.shape() == Shape{24u, 20480u});
            CHECK(sw.hc_attn_scale.shape() == Shape{3u});
        }
    }
}

}  // namespace

TEST_SUITE("model") {
    TEST_CASE("model_dspark_loader_4gpu: loads staged 1214 embedded and standalone BF16/Q8_0 DSpark weights") {
        const auto model_path = require_env_path("AMIOM_MODEL");
        REQUIRE(amiom::Device::device_count() >= 4);
        Device d0(0);
        Device d1(1);
        Device d2(2);
        Device d3(3);
        const std::array<Device*, 4> devs{&d0, &d1, &d2, &d3};

        const GgufSet gguf(model_path);
        const ModelArgs args = ModelArgs::from_gguf(gguf.metadata());

        std::filesystem::path models_dir;
        if (const char* data_dir = std::getenv("AMIOM_DATA_DIR"); data_dir != nullptr && *data_dir != '\0') {
            models_dir = std::filesystem::path(data_dir) / "models";
        } else {
            models_dir = model_path.parent_path().parent_path();
        }
        const auto bf16_path = models_dir / "dspark" / "dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf";
        const auto q8_path = models_dir / "dspark" / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf";
        const std::string bf16_missing = "missing standalone artifact " + bf16_path.string();
        const std::string q8_missing = "missing standalone artifact " + q8_path.string();
        REQUIRE_MESSAGE(std::filesystem::exists(bf16_path), bf16_missing.c_str());
        REQUIRE_MESSAGE(std::filesystem::exists(q8_path), q8_missing.c_str());

        // 1. Embedded 1214 multi-shard GGUF.
        {
            std::array<std::size_t, 4> free_before{};
            std::array<std::size_t, 4> alloc_before{};
            for (std::size_t r = 0; r < 4u; ++r) {
                free_before[r] = devs[r]->free_bytes();
                alloc_before[r] = devs[r]->allocated_bytes();
            }
            const auto dw = amiom::model::load_dspark_weights(
                gguf, args, {&d0, &d1, &d2, &d3}, DsparkLoadConfig{.world_size = 4, .enable_fp8_repack = true});
            CHECK(dw.world_size == 4);
            CHECK(dw.meta.present);
            CHECK_FALSE(dw.meta.standalone);
            const auto& cfg = dw.config;
            CHECK(cfg.num_stages == 3);
            CHECK(cfg.block_size == 5);
            CHECK(cfg.dim == 5120);
            CHECK(cfg.n_heads == 64);
            CHECK(cfg.head_dim == 512);
            CHECK(cfg.q_lora_rank == 1280);
            CHECK(cfg.o_groups == 8);
            CHECK(cfg.o_lora_rank == 1024);
            CHECK(cfg.rope_head_dim == 64);
            CHECK(cfg.moe_inter_dim == 2304);
            CHECK(cfg.window_size == 128);
            CHECK(cfg.vocab_size == 129280);
            CHECK(cfg.markov_rank == 256);
            CHECK(cfg.expert_count == 128);
            CHECK(cfg.expert_used_count == 3);
            CHECK(cfg.noise_token_id == 128799);
            CHECK(cfg.target_layer_ids == std::array<int, 3>{37, 38, 39});

            check_dspark_4gpu_experts(dw, devs);
            check_dspark_4gpu_dense(dw, false);
            for (int r = 0; r < 4; ++r) {
                const auto& rw = dw.ranks[static_cast<std::size_t>(r)];
                CHECK(rw.main_proj.dtype() == amiom::DataType::BF16);
                for (int s = 0; s < 3; ++s) {
                    const auto& sw = rw.stages[static_cast<std::size_t>(s)];
                    CHECK(sw.wo_a.dtype() == amiom::DataType::BF16);
                    CHECK(sw.wq_b.kind == amiom::model::DenseMatrixWeight::Kind::Fp8);
                    CHECK(sw.wq_b.dtype() == amiom::DataType::F8_E4M3);
                    CHECK(sw.wo_b.kind == amiom::model::DenseMatrixWeight::Kind::Fp8);
                    CHECK(sw.shared_w1.kind == amiom::model::DenseMatrixWeight::Kind::Fp8);
                    CHECK(sw.shared_w2.kind == amiom::model::DenseMatrixWeight::Kind::Fp8);
                    CHECK(sw.shared_w3.kind == amiom::model::DenseMatrixWeight::Kind::Fp8);
                }
            }
            CHECK(dw.fp8_repack_stats.attempted_matrices == 15u);
            CHECK(dw.fp8_repack_stats.repacked_matrices == 15u);
            CHECK(dw.fp8_repack_stats.fallback_matrices == 0u);
            CHECK(dw.fp8_repack_stats.bytes_saved > 0u);

            for (int r = 0; r < 4; ++r) {
                const std::size_t total = dw.total_vram_bytes(r);
                CHECK(
                    total ==
                    devs[static_cast<std::size_t>(r)]->allocated_bytes() - alloc_before[static_cast<std::size_t>(r)]);
                CHECK(total <= free_before[static_cast<std::size_t>(r)]);
                std::cout << "embedded rank " << r << ": vram=" << (total >> 20)
                          << " MiB, experts=" << (dw.experts.resident_bytes(r) >> 20) << " MiB\n";
            }
            CHECK_THROWS_AS((void)dw.total_vram_bytes(4), std::out_of_range);
            CHECK_THROWS_AS((void)dw.total_vram_bytes(-1), std::out_of_range);

            // 4-rank PSK-DS 128-row prime / restore / broadcast / rollback on real 1214 weights.
            {
                const DsparkRingConfig rcfg{
                    .world_size = 4,
                    .max_sessions = 3,
                    .window_size = 128,
                    .block_size = 5,
                    .mode = DsparkKvMode::CompactFp8,
                };
                DsparkRingPool rpool(dw.config, {&d0, &d1, &d2, &d3}, rcfg);
                auto rscratch = amiom::model::DsparkRingScratch::allocate(
                    {&d0, &d1, &d2, &d3}, 128u, dw.config, DsparkKvMode::CompactFp8);
                const std::size_t cols = std::size_t{3} * 5120u;
                std::vector<std::uint16_t> taps_host(128u * cols);
                for (std::size_t row = 0; row < 128u; ++row) {
                    for (std::size_t c = 0; c < cols; ++c) {
                        const int q = static_cast<int>((row * 7u + c * 13u) % 17u) - 8;
                        taps_host[row * cols + c] =
                            amiom::BFloat16::from_float_rne(static_cast<float>(q) * 0.0625f).bits;
                    }
                }
                const amiom::Tensor taps128 = amiom::Tensor::from_vector<std::uint16_t>(
                    taps_host, Shape{128u, cols}, amiom::DataType::BF16, d0, &d0.compute_stream());
                std::array<std::size_t, 4> alloc_ring_before{};
                for (std::size_t r = 0; r < 4u; ++r) {
                    alloc_ring_before[r] = devs[r]->allocated_bytes();
                }
                rpool.prime_prompt_tail_128(dw, 0, 130, taps128, rscratch);
                CHECK(rpool.cursor(0).committed_pos == 130);
                CHECK(rpool.cursor(0).valid_len == 128);
                // Explicit update at start_pos=2 projects the same [2, 130) rows as prime(130).
                rpool.update_context_from_taps(dw, 1, 2, taps128, rscratch);
                CHECK(rpool.cursor(1).committed_pos == 130);
                CHECK(rpool.cursor(1).valid_len == 128);
                rpool.restore_from_prompt_cache_taps(dw, 2, 130, taps128, rscratch);
                CHECK(rpool.cursor(2).committed_pos == 130);
                CHECK(rpool.cursor(2).valid_len == 128);

                std::vector<std::uint8_t> ref_stage0;
                for (int s = 0; s < 3; ++s) {
                    const auto prime_bytes = rpool.session_ring_view(0, s, 0).to_vector<std::uint8_t>();
                    CHECK(prime_bytes.size() == 256u * 528u);
                    CHECK(rpool.session_ring_view(0, s, 1).to_vector<std::uint8_t>() == prime_bytes);
                    CHECK(rpool.session_ring_view(0, s, 2).to_vector<std::uint8_t>() == prime_bytes);
                    for (int r = 1; r < 4; ++r) {
                        CHECK(rpool.session_ring_view(r, s, 0).to_vector<std::uint8_t>() == prime_bytes);
                    }
                    if (s == 0) {
                        ref_stage0 = prime_bytes;
                    }
                }
                std::vector<std::int32_t> topk(133u, -99);
                rpool.build_draft_topk_idxs(0, topk);
                for (int c = 0; c < 128; ++c) {
                    CHECK(topk[static_cast<std::size_t>(c)] == c);
                }
                CHECK(topk[128] == 128);
                CHECK(topk[132] == 132);
                for (std::size_t r = 0; r < 4u; ++r) {
                    CHECK(devs[r]->allocated_bytes() == alloc_ring_before[r]);
                }
                // Rollback on a wrapped session: 130 -> 128 drops positions 128,129 (valid_len 128 -> 126).
                rpool.rollback_to_accepted(0, 128);
                CHECK(rpool.cursor(0).committed_pos == 128);
                CHECK(rpool.cursor(0).valid_len == 126);
                for (std::size_t r = 0; r < 4u; ++r) {
                    CHECK(devs[r]->allocated_bytes() == alloc_ring_before[r]);
                    CHECK(rpool.session_ring_view(static_cast<int>(r), 0, 0).to_vector<std::uint8_t>() == ref_stage0);
                }
                rpool.build_draft_topk_idxs(0, topk);
                CHECK(topk[0] == -1);
                CHECK(topk[1] == -1);
                CHECK(topk[2] == 2);
                CHECK(topk[127] == 127);
                CHECK(topk[128] == 128);
                CHECK(topk[132] == 132);
            }
        }

        // 2. Standalone Unsloth BF16 drafter.
        {
            std::array<std::size_t, 4> free_before{};
            std::array<std::size_t, 4> alloc_before{};
            for (std::size_t r = 0; r < 4u; ++r) {
                free_before[r] = devs[r]->free_bytes();
                alloc_before[r] = devs[r]->allocated_bytes();
            }
            const amiom::gguf::Reader reader(bf16_path);
            const auto dw = amiom::model::load_dspark_weights(
                reader, args, {&d0, &d1, &d2, &d3}, DsparkLoadConfig{.world_size = 4, .enable_fp8_repack = true});
            CHECK(dw.world_size == 4);
            CHECK(dw.meta.standalone);
            CHECK(dw.config.dim == 5120);
            CHECK(dw.config.markov_rank == 256);
            CHECK(dw.config.expert_count == 128);
            CHECK(dw.config.expert_used_count == 3);
            CHECK(dw.config.target_layer_ids == std::array<int, 3>{37, 38, 39});
            check_dspark_4gpu_experts(dw, devs);
            check_dspark_4gpu_dense(dw, false);
            for (int s = 0; s < 3; ++s) {
                CHECK(dw.ranks[0].stages[static_cast<std::size_t>(s)].wo_a.dtype() == amiom::DataType::BF16);
                CHECK(dw.ranks[0].main_proj.dtype() == amiom::DataType::BF16);
            }
            CHECK(dw.fp8_repack_stats.attempted_matrices == 15u);
            CHECK(dw.fp8_repack_stats.repacked_matrices + dw.fp8_repack_stats.fallback_matrices == 15u);
            std::cout << "standalone BF16 fp8_repack: repacked=" << dw.fp8_repack_stats.repacked_matrices
                      << " fallback=" << dw.fp8_repack_stats.fallback_matrices << "\n";
            for (int r = 0; r < 4; ++r) {
                const std::size_t total = dw.total_vram_bytes(r);
                CHECK(
                    total ==
                    devs[static_cast<std::size_t>(r)]->allocated_bytes() - alloc_before[static_cast<std::size_t>(r)]);
                CHECK(total <= free_before[static_cast<std::size_t>(r)]);
                std::cout << "standalone BF16 rank " << r << ": vram=" << (total >> 20) << " MiB\n";
            }
        }

        // 3. Standalone Unsloth Q8_0 drafter.
        {
            std::array<std::size_t, 4> free_before{};
            std::array<std::size_t, 4> alloc_before{};
            for (std::size_t r = 0; r < 4u; ++r) {
                free_before[r] = devs[r]->free_bytes();
                alloc_before[r] = devs[r]->allocated_bytes();
            }
            const amiom::gguf::Reader reader(q8_path);
            const auto dw = amiom::model::load_dspark_weights(
                reader, args, {&d0, &d1, &d2, &d3}, DsparkLoadConfig{.world_size = 4, .enable_fp8_repack = true});
            CHECK(dw.world_size == 4);
            CHECK(dw.meta.standalone);
            CHECK(dw.config.dim == 5120);
            CHECK(dw.config.markov_rank == 256);
            CHECK(dw.config.expert_count == 128);
            CHECK(dw.config.expert_used_count == 3);
            check_dspark_4gpu_experts(dw, devs);
            check_dspark_4gpu_dense(dw, true);
            for (int s = 0; s < 3; ++s) {
                CHECK(dw.ranks[0].stages[static_cast<std::size_t>(s)].wo_a.dtype() == amiom::DataType::BF16);
                CHECK(dw.ranks[0].main_proj.dtype() == amiom::DataType::BF16);
            }
            CHECK(dw.fp8_repack_stats.attempted_matrices == 0u);
            CHECK(dw.fp8_repack_stats.repacked_matrices == 0u);
            CHECK(dw.fp8_repack_stats.fallback_matrices == 0u);
            for (int r = 0; r < 4; ++r) {
                const std::size_t total = dw.total_vram_bytes(r);
                CHECK(
                    total ==
                    devs[static_cast<std::size_t>(r)]->allocated_bytes() - alloc_before[static_cast<std::size_t>(r)]);
                CHECK(total <= free_before[static_cast<std::size_t>(r)]);
                std::cout << "standalone Q8_0 rank " << r << ": vram=" << (total >> 20) << " MiB\n";
            }
        }
    }
}
