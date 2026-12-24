// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "amiom/bf16.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/loader/io.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/dspark_drafter.hpp"
#include "amiom/model/dspark_ring.hpp"
#include "amiom/model/dspark_weights.hpp"
#include "amiom/model/layer_table.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/model/step_state.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/ops/linear.hpp"
#include "amiom/ops/moe_ggml_quants.hpp"
#include "amiom/ops/rmsnorm.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"
#include "models/deepseek/backbone.hpp"
#include "models/deepseek/dspark/drafter.hpp"
#include "models/deepseek/weights_detail.hpp"
#include "ref_dump.hpp"
#include "support/dspark_reference.hpp"
#include "support/synthetic_dspark_fixture.hpp"

using amiom::Device;
using amiom::Shape;
using amiom::Tensor;
using amiom::model::Backbone;
using amiom::model::BackboneStepBuffers;
using amiom::model::BackboneStepConfig;
using amiom::model::BackboneWeights;
using amiom::model::DenseMatrixWeight;
using amiom::model::DsparkConfig;
using amiom::model::DsparkDraftConfig;
using amiom::model::DsparkDrafter;
using amiom::model::DsparkDraftRequest;
using amiom::model::DsparkDraftResult;
using amiom::model::DsparkKvMode;
using amiom::model::DsparkLoadConfig;
using amiom::model::DsparkRingConfig;
using amiom::model::DsparkRingPool;
using amiom::model::DsparkRingScratch;
using amiom::model::DsparkSessionCursor;
using amiom::model::DsparkWeights;
using amiom::model::LayerTable;
using amiom::model::LayerWeights;
using amiom::model::load_dspark_weights;
using amiom::model::ModelArgs;
using amiom::model::RankWeights;
using amiom::model::TokenEmbedding;
using amiom::model::detail::build_dspark_position_rows;
using amiom::model::detail::build_dspark_rope_rows;
using amiom::model::detail::build_dspark_router_permutation;
using amiom::model::detail::build_dspark_token_rows;
using amiom::model::detail::build_dspark_topk_rows;
using amiom::model::detail::DsparkBatchPlan;
using amiom::model::detail::merge_sharded_argmax_f32_host;
using amiom::model::detail::merge_sharded_top2_host;
using amiom::model::detail::plan_dspark_batch;
using amiom::model::detail::select_dspark_bucket;
using amiom::model::detail::validate_dspark_draft_batch;
using amiom::model::detail::validate_dspark_draft_config;
using amiom::test::RefDump;
using amiom::test::rel_l2;

namespace {

DsparkConfig make_dspark_cfg() {
    DsparkConfig cfg;
    cfg.noise_token_id = 7;
    cfg.block_size = 5;
    cfg.window_size = 128;
    cfg.rope_head_dim = 64;
    return cfg;
}

constexpr float kDsparkParityTol = 5e-3f;

struct TapRecorder {
    std::map<std::string, std::vector<float>> tensors;
    std::map<std::string, int> counts;

    void on_point(std::string_view point, const amiom::Tensor& t) {
        std::string key(point);
        counts[key] += 1;
        if (t.dtype() == amiom::DataType::F32) {
            tensors[key] = t.to_vector<float>();
        } else if (t.dtype() == amiom::DataType::BF16) {
            const auto bits = t.to_vector<std::uint16_t>();
            std::vector<float> vals(bits.size());
            for (std::size_t i = 0; i < bits.size(); ++i) {
                vals[i] = amiom::BFloat16{bits[i]}.to_float();
            }
            tensors[key] = std::move(vals);
        } else {
            throw std::runtime_error("TapRecorder: unsupported dtype for " + key);
        }
    }
};

struct ParityCheck {
    float max_abs = 0.0f;
    bool finite = true;
};

ParityCheck compare_tap(const std::vector<float>& dev, const std::vector<float>& ref) {
    REQUIRE(dev.size() == ref.size());
    ParityCheck out;
    for (std::size_t i = 0; i < dev.size(); ++i) {
        if (!std::isfinite(dev[i]) || !std::isfinite(ref[i])) {
            out.finite = false;
        }
        out.max_abs = std::max(out.max_abs, std::fabs(dev[i] - ref[i]));
    }
    return out;
}

std::filesystem::path require_env_path(const char* name) {
    const char* v = std::getenv(name);
    const std::string message = std::string(name) + " must be set";
    REQUIRE_MESSAGE(v != nullptr, message.c_str());
    REQUIRE_MESSAGE(v[0] != '\0', message.c_str());
    return std::filesystem::path(v);
}

std::vector<float> bf16_bits_to_float(const std::vector<std::uint16_t>& bits) {
    std::vector<float> out(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) {
        out[i] = amiom::BFloat16{bits[i]}.to_float();
    }
    return out;
}

std::vector<float> bf16_span_to_float(std::span<const std::uint16_t> bits) {
    std::vector<float> out(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) {
        out[i] = amiom::BFloat16{bits[i]}.to_float();
    }
    return out;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("host_dspark_forward: DsparkDraftConfig rejects empty, non-positive, duplicate and unsorted buckets") {
        DsparkDraftConfig ok;
        CHECK_NOTHROW(validate_dspark_draft_config(ok));

        DsparkDraftConfig empty;
        empty.batch_buckets.clear();
        CHECK_THROWS_AS(validate_dspark_draft_config(empty), std::invalid_argument);

        DsparkDraftConfig zero;
        zero.batch_buckets = {0, 1};
        CHECK_THROWS_AS(validate_dspark_draft_config(zero), std::invalid_argument);

        DsparkDraftConfig negative;
        negative.batch_buckets = {-1, 1};
        CHECK_THROWS_AS(validate_dspark_draft_config(negative), std::invalid_argument);

        DsparkDraftConfig unsorted;
        unsorted.batch_buckets = {4, 2};
        CHECK_THROWS_AS(validate_dspark_draft_config(unsorted), std::invalid_argument);

        DsparkDraftConfig duplicate;
        duplicate.batch_buckets = {2, 2};
        CHECK_THROWS_AS(validate_dspark_draft_config(duplicate), std::invalid_argument);

        DsparkDraftConfig bad_temp;
        bad_temp.confidence_temperature = 0.0f;
        CHECK_THROWS_AS(validate_dspark_draft_config(bad_temp), std::invalid_argument);
        bad_temp.confidence_temperature = std::numeric_limits<float>::quiet_NaN();
        CHECK_THROWS_AS(validate_dspark_draft_config(bad_temp), std::invalid_argument);
    }

    TEST_CASE("host_dspark_forward: batch validation rejects empty requests, size mismatches and bad fields") {
        const DsparkDraftConfig cfg;
        const DsparkConfig dcfg = make_dspark_cfg();
        std::array<DsparkDraftRequest, 3> reqs{
            DsparkDraftRequest{.session_id = 0, .anchor_token = 1, .anchor_pos = 0},
            DsparkDraftRequest{.session_id = 1, .anchor_token = 2, .anchor_pos = 4},
            DsparkDraftRequest{.session_id = 2, .anchor_token = 3, .anchor_pos = 9},
        };
        std::array<DsparkDraftResult, 3> res{};
        CHECK_NOTHROW(validate_dspark_draft_batch(cfg, dcfg, 32, reqs, res));

        CHECK_THROWS_AS(
            validate_dspark_draft_batch(cfg, dcfg, 32, std::span<const DsparkDraftRequest>{}, res),
            std::invalid_argument);
        CHECK_THROWS_AS(
            validate_dspark_draft_batch(cfg, dcfg, 32, reqs, std::span<const DsparkDraftResult>{res.data(), 2u}),
            std::invalid_argument);

        std::vector<DsparkDraftRequest> too_many(17, DsparkDraftRequest{.session_id = 0, .anchor_token = 1});
        std::vector<DsparkDraftResult> too_many_res(17);
        CHECK_THROWS_AS(validate_dspark_draft_batch(cfg, dcfg, 32, too_many, too_many_res), std::invalid_argument);

        auto bad_anchor = reqs;
        bad_anchor[1].anchor_token = 32;
        CHECK_THROWS_AS(validate_dspark_draft_batch(cfg, dcfg, 32, bad_anchor, res), std::invalid_argument);

        auto bad_neg_anchor = reqs;
        bad_neg_anchor[1].anchor_token = -1;
        CHECK_THROWS_AS(validate_dspark_draft_batch(cfg, dcfg, 32, bad_neg_anchor, res), std::invalid_argument);

        auto bad_pos = reqs;
        bad_pos[1].anchor_pos = -1;
        CHECK_THROWS_AS(validate_dspark_draft_batch(cfg, dcfg, 32, bad_pos, res), std::invalid_argument);

        auto bad_session = reqs;
        bad_session[1].session_id = -3;
        CHECK_THROWS_AS(validate_dspark_draft_batch(cfg, dcfg, 32, bad_session, res), std::invalid_argument);
    }

    TEST_CASE("host_dspark_forward: bucket selection, plan and input row packing follow the 5-row contract") {
        DsparkDraftConfig cfg;
        CHECK(select_dspark_bucket(cfg, 1) == 1);
        CHECK(select_dspark_bucket(cfg, 2) == 2);
        CHECK(select_dspark_bucket(cfg, 3) == 4);
        CHECK(select_dspark_bucket(cfg, 16) == 16);
        CHECK_THROWS_AS((void)select_dspark_bucket(cfg, 0), std::invalid_argument);
        CHECK_THROWS_AS((void)select_dspark_bucket(cfg, 17), std::invalid_argument);

        DsparkDraftConfig custom;
        custom.batch_buckets = {2, 5};
        CHECK(select_dspark_bucket(custom, 1) == 2);
        CHECK(select_dspark_bucket(custom, 5) == 5);

        DsparkDraftConfig partial_cfg;
        partial_cfg.batch_buckets = {2, 4};
        const DsparkConfig dcfg = make_dspark_cfg();
        const DsparkBatchPlan p1 = plan_dspark_batch(partial_cfg, 1, 5, true);
        CHECK(p1.active_sessions == 1);
        CHECK(p1.bucket_sessions == 2);
        CHECK(p1.active_rows == 5);
        CHECK(p1.bucket_rows == 10);
        CHECK(p1.pad_row_start == 5);
        CHECK(p1.pad_row_count == 5);
        CHECK(p1.poison_active);
        const DsparkBatchPlan p1_no_poison = plan_dspark_batch(partial_cfg, 1, 5, false);
        CHECK(!p1_no_poison.poison_active);
        const DsparkBatchPlan p3 = plan_dspark_batch(partial_cfg, 3, 5, true);
        CHECK(p3.bucket_sessions == 4);
        CHECK(p3.active_rows == 15);
        CHECK(p3.bucket_rows == 20);
        CHECK(p3.pad_row_count == 5);
        const DsparkBatchPlan p4 = plan_dspark_batch(partial_cfg, 4, 5, true);
        CHECK(p4.pad_row_count == 0);
        CHECK(!p4.poison_active);

        std::array<DsparkDraftRequest, 2> reqs{
            DsparkDraftRequest{.session_id = 0, .anchor_token = 11, .anchor_pos = 3},
            DsparkDraftRequest{.session_id = 1, .anchor_token = 22, .anchor_pos = 10},
        };
        const DsparkBatchPlan p2 = plan_dspark_batch(partial_cfg, 2, 5, true);
        const auto tokens = build_dspark_token_rows(dcfg, reqs, p2);
        REQUIRE(tokens.size() == 10u);
        CHECK(tokens == std::vector<std::int32_t>{11, 7, 7, 7, 7, 22, 7, 7, 7, 7});

        const auto tokens1 = build_dspark_token_rows(dcfg, std::span<const DsparkDraftRequest>{reqs.data(), 1u}, p1);
        REQUIRE(tokens1.size() == 10u);
        CHECK(tokens1 == std::vector<std::int32_t>{11, 7, 7, 7, 7, 7, 7, 7, 7, 7});

        const auto positions3 = build_dspark_position_rows(p3);
        REQUIRE(positions3.size() == 20u);
        for (int i = 0; i < 15; ++i) {
            CHECK(positions3[static_cast<std::size_t>(i)] == i);
        }
        for (int i = 15; i < 20; ++i) {
            CHECK(positions3[static_cast<std::size_t>(i)] == -1);
        }

        const auto positions1 = build_dspark_position_rows(p1);
        CHECK(positions1 == std::vector<std::int32_t>{0, 1, 2, 3, 4, -1, -1, -1, -1, -1});

        // RoPE table: row r for session s and block row j holds absolute position anchor_pos[s] + j.
        const auto rope = build_dspark_rope_rows(reqs, p2, 64);
        REQUIRE(rope.size() == 10u * 64u);
        const float c3 = std::cos(3.0f);
        const float s3 = std::sin(3.0f);
        const float c10 = std::cos(10.0f);
        const float s10 = std::sin(10.0f);
        CHECK(rope[0] == doctest::Approx(c3).epsilon(1e-5));
        CHECK(rope[32] == doctest::Approx(s3).epsilon(1e-5));
        CHECK(rope[4u * 64u + 0u] == doctest::Approx(std::cos(7.0f)).epsilon(1e-5));
        CHECK(rope[5u * 64u + 0u] == doctest::Approx(c10).epsilon(1e-5));
        CHECK(rope[5u * 64u + 32u] == doctest::Approx(s10).epsilon(1e-5));
        // Higher frequencies: i=1 -> inv_freq = 10000^(-2/64).
        const float inv1 = static_cast<float>(std::pow(10000.0, -2.0 / 64.0));
        CHECK(rope[1] == doctest::Approx(std::cos(3.0f * inv1)).epsilon(1e-5));
        CHECK(rope[33] == doctest::Approx(std::sin(3.0f * inv1)).epsilon(1e-5));

        const auto rope1 = build_dspark_rope_rows(std::span<const DsparkDraftRequest>{reqs.data(), 1u}, p1, 64);
        REQUIRE(rope1.size() == 10u * 64u);
        for (std::size_t i = std::size_t{5} * 64u; i < rope1.size(); ++i) {
            CHECK(rope1[i] == 0.0f);
        }

        // topk_idxs: live sessions repeat their cursor-dependent row; pad rows are all -1.
        std::array<DsparkSessionCursor, 2> cursors{
            DsparkSessionCursor{.committed_pos = 2, .valid_len = 2},
            DsparkSessionCursor{.committed_pos = 130, .valid_len = 128},
        };
        const auto topk = build_dspark_topk_rows(cursors, 2, 2, 128, 5);
        REQUIRE(topk.size() == 10u * 133u);
        for (std::size_t c = 0; c < 128u; ++c) {
            const std::int32_t expected = (c < 2u) ? static_cast<std::int32_t>(c) : -1;
            for (std::size_t j = 0; j < 5u; ++j) {
                CHECK(topk[j * 133u + c] == expected);
            }
        }
        for (std::size_t c = 0; c < 128u; ++c) {
            const std::int32_t expected = static_cast<std::int32_t>(c);
            for (std::size_t j = 0; j < 5u; ++j) {
                CHECK(topk[(5u + j) * 133u + c] == expected);
            }
        }
        for (std::size_t r = 0; r < 10u; ++r) {
            for (std::size_t j = 0; j < 5u; ++j) {
                CHECK(topk[r * 133u + 128u + j] == 128 + static_cast<std::int32_t>(j));
            }
        }
        const auto topk_pad =
            build_dspark_topk_rows(std::span<const DsparkSessionCursor>{cursors.data(), 1u}, 1, 2, 128, 5);
        REQUIRE(topk_pad.size() == 10u * 133u);
        for (std::size_t r = 5u; r < 10u; ++r) {
            for (std::size_t c = 0; c < 133u; ++c) {
                CHECK(topk_pad[r * 133u + c] == -1);
            }
        }
    }

    TEST_CASE("host_dspark_forward: EP4 router permutation puts local experts first and is a bijection") {
        const auto p = build_dspark_router_permutation(6, std::vector<std::int32_t>{3, 5});
        CHECK(p.new_to_original == std::vector<std::int32_t>{3, 5, 0, 1, 2, 4});
        CHECK(p.original_to_new == std::vector<std::int32_t>{2, 3, 4, 0, 5, 1});
        for (int new_id = 0; new_id < 6; ++new_id) {
            CHECK(
                p.original_to_new[static_cast<std::size_t>(p.new_to_original[static_cast<std::size_t>(new_id)])] ==
                new_id);
        }
        // Local slots [0, E_local) keep the pool slot order.
        CHECK(p.new_to_original[0] == 3);
        CHECK(p.new_to_original[1] == 5);

        const auto id = build_dspark_router_permutation(4, std::vector<std::int32_t>{0, 1, 2, 3});
        CHECK(id.new_to_original == std::vector<std::int32_t>{0, 1, 2, 3});
        CHECK(id.original_to_new == std::vector<std::int32_t>{0, 1, 2, 3});

        const auto empty_local = build_dspark_router_permutation(3, std::vector<std::int32_t>{});
        CHECK(empty_local.new_to_original == std::vector<std::int32_t>{0, 1, 2});

        CHECK_THROWS_AS((void)build_dspark_router_permutation(0, std::vector<std::int32_t>{}), std::invalid_argument);
        CHECK_THROWS_AS(
            (void)build_dspark_router_permutation(4, std::vector<std::int32_t>{0, 0}), std::invalid_argument);
        CHECK_THROWS_AS((void)build_dspark_router_permutation(4, std::vector<std::int32_t>{0, 4}), std::out_of_range);
        CHECK_THROWS_AS(
            (void)build_dspark_router_permutation(2, std::vector<std::int32_t>{0, 1, 2}), std::invalid_argument);
    }

    TEST_CASE("host_dspark_forward: 4-rank top-2 and argmax merge honor values, splits and lowest-ID ties") {
        const std::array<std::int32_t, 4> offsets{0, 100, 200, 300};

        // Cross-rank split: top-1 on rank 2, top-2 also rank 2.
        {
            const std::array<std::array<std::int32_t, 2>, 4> ids{{
                {5, 7},
                {3, 9},
                {10, 11},
                {1, 2},
            }};
            const std::array<std::array<float, 2>, 4> vals{{
                {0.5f, 0.4f},
                {0.2f, 0.1f},
                {0.9f, 0.8f},
                {0.3f, 0.25f},
            }};
            const auto r = merge_sharded_top2_host(offsets, ids, vals);
            CHECK(r.top1_id == 210);
            CHECK(r.top1_value == doctest::Approx(0.9f));
            CHECK(r.top2_id == 211);
            CHECK(r.top2_value == doctest::Approx(0.8f));
            CHECK(r.margin == doctest::Approx(0.1f));
        }

        // Distinct-rank split: top-1 rank 3, top-2 rank 0.
        {
            const std::array<std::array<std::int32_t, 2>, 4> ids{{
                {0, 1},
                {4, 5},
                {6, 7},
                {9, 10},
            }};
            const std::array<std::array<float, 2>, 4> vals{{
                {2.0f, 1.5f},
                {0.5f, 0.4f},
                {0.6f, 0.55f},
                {3.0f, 0.1f},
            }};
            const auto r = merge_sharded_top2_host(offsets, ids, vals);
            CHECK(r.top1_id == 309);
            CHECK(r.top2_id == 0);
            CHECK(r.margin == doctest::Approx(1.0f));
        }

        // Exact tie across ranks: lowest global ID wins top-1; the other tied entry is top-2.
        {
            const std::array<std::array<std::int32_t, 2>, 4> ids{{
                {0, 4},
                {-1, -1},
                {7, 8},
                {2, 3},
            }};
            const std::array<std::array<float, 2>, 4> vals{{
                {1.0f, 0.5f},
                {5.0f, 4.0f},
                {0.2f, 0.1f},
                {1.0f, 0.9f},
            }};
            const auto r = merge_sharded_top2_host(offsets, ids, vals);
            CHECK(r.top1_id == 0);
            CHECK(r.top1_value == doctest::Approx(1.0f));
            CHECK(r.top2_id == 302);
            CHECK(r.top2_value == doctest::Approx(1.0f));
            CHECK(r.margin == doctest::Approx(0.0f));
        }

        // Tie within rank respects lowest local (hence global) ID.
        {
            const std::array<std::array<std::int32_t, 2>, 2> ids{{{9, 3}, {-1, -1}}};
            const std::array<std::array<float, 2>, 2> vals{{{0.7f, 0.7f}, {0.0f, 0.0f}}};
            const std::array<std::int32_t, 2> offs{10, 100};
            const auto r = merge_sharded_top2_host(offs, ids, vals);
            CHECK(r.top1_id == 13);
            CHECK(r.top2_id == 19);
        }

        // Ignore non-finite picks; top-2 requires two finite candidates.
        {
            const std::array<std::array<std::int32_t, 2>, 1> ids{{{1, 2}}};
            const std::array<std::array<float, 2>, 1> vals{{{1.0f, std::numeric_limits<float>::quiet_NaN()}}};
            const std::array<std::int32_t, 1> offs{5};
            CHECK_THROWS_AS((void)merge_sharded_top2_host(offs, ids, vals), std::invalid_argument);
        }
        CHECK_THROWS_AS(
            (void)merge_sharded_top2_host(
                std::span<const std::int32_t>{offsets.data(), 2u},
                std::array<std::array<std::int32_t, 2>, 1>{{{1, 2}}},
                std::array<std::array<float, 2>, 1>{{{1.0f, 0.5f}}}),
            std::invalid_argument);

        // Argmax merge across ranks with ties.
        {
            const std::array<std::int32_t, 4> local_ids{4, -1, 2, 5};
            const std::array<float, 4> local_values{0.8f, 9.0f, 0.2f, 0.8f};
            const auto a = merge_sharded_argmax_f32_host(offsets, local_ids, local_values);
            CHECK(a.id == 4);
            CHECK(a.value == doctest::Approx(0.8f));
        }
        {
            const std::array<std::int32_t, 4> local_ids{4, 2, 9, 1};
            const std::array<float, 4> local_values{0.2f, 0.7f, 0.3f, 0.9f};
            const auto a = merge_sharded_argmax_f32_host(offsets, local_ids, local_values);
            CHECK(a.id == 301);
            CHECK(a.value == doctest::Approx(0.9f));
        }
        {
            const std::array<std::int32_t, 2> local_ids{-1, -1};
            const std::array<float, 2> local_values{1.0f, 2.0f};
            const std::array<std::int32_t, 2> offs{0, 10};
            CHECK_THROWS_AS((void)merge_sharded_argmax_f32_host(offs, local_ids, local_values), std::invalid_argument);
        }
    }
}

TEST_SUITE("device") {
    TEST_CASE("device_dspark_forward: constructor validates bucket bounds, expert geometry and Markov kind") {
        using namespace amiom::test::models;
        amiom::Device dev(0);
        auto fx = make_synthetic_dspark_fixture(dev);
        Backbone backbone(fx.backbone);

        DsparkDraftConfig oversized;
        oversized.batch_buckets = {1, 1 << 30};
        CHECK_THROWS_AS(
            (void)DsparkDrafter(fx.dspark, fx.backbone.embed, backbone, {&dev}, oversized), std::overflow_error);

        DsparkWeights short_formats = fx.dspark;
        short_formats.experts.stage_formats.pop_back();
        CHECK_THROWS_AS((void)DsparkDrafter(short_formats, fx.backbone.embed, backbone, {&dev}), std::invalid_argument);

        DsparkWeights reordered = fx.dspark;
        reordered.experts.pools[0][1].expert_ids = {1, 0, 2, 3};
        CHECK_THROWS_AS((void)DsparkDrafter(reordered, fx.backbone.embed, backbone, {&dev}), std::invalid_argument);

        DsparkWeights fp8_markov = fx.dspark;
        fp8_markov.ranks[0].markov_w2_shard.kind = DenseMatrixWeight::Kind::Fp8;
        CHECK_THROWS_AS((void)DsparkDrafter(fp8_markov, fx.backbone.embed, backbone, {&dev}), std::invalid_argument);
    }

    TEST_CASE(
        "device_dspark_forward: eager 3-stage forward, Markov, confidence, single LM head and ring immutability") {
        using namespace amiom::test::models;
        amiom::Device dev_eager(0);
        auto fx = make_synthetic_dspark_fixture(dev_eager);
        const DsparkConfig& dcfg = fx.dspark.config;
        Backbone backbone(fx.backbone);
        const LayerTable table = LayerTable::build(fx.backbone.args, 128, 32, 1);
        const BackboneStepConfig step_cfg{20u, 20u, 16u, 65536u, 4ULL << 20, amiom::ops::P2pTransport::Auto};
        BackboneStepBuffers bufs = BackboneStepBuffers::allocate(fx.backbone, table, step_cfg);

        DsparkRingConfig ring_cfg{
            .world_size = 1,
            .max_sessions = 4,
            .window_size = dcfg.window_size,
            .block_size = dcfg.block_size,
            .mode = DsparkKvMode::Bf16Debug,
        };
        const std::vector<amiom::Device*> devs{&dev_eager};
        DsparkRingPool rings(dcfg, devs, ring_cfg);
        DsparkRingScratch scratch = DsparkRingScratch::allocate(devs, 16u, dcfg, DsparkKvMode::Bf16Debug);
        const auto taps24 = make_synthetic_dspark_taps(dev_eager, 24u, static_cast<std::size_t>(dcfg.dim), 5u);
        const auto taps128 = make_synthetic_dspark_taps(dev_eager, 128u, static_cast<std::size_t>(dcfg.dim), 6u);
        const std::size_t tap_cols = 3u * static_cast<std::size_t>(dcfg.dim);
        // Update in <=16-row chunks so ring projection uses the skinny kernel (no hipBLASLt Tensile cache write).
        auto prime_chunked = [&](int session, std::int64_t prompt_len, const amiom::Tensor& taps, std::size_t rows) {
            const std::int64_t start = prompt_len - static_cast<std::int64_t>(rows);
            std::size_t done = 0u;
            while (done < rows) {
                const std::size_t cnt = std::min<std::size_t>(16u, rows - done);
                const amiom::Tensor slice = taps.view(
                    done * tap_cols * sizeof(std::uint16_t), amiom::Shape{cnt, tap_cols}, amiom::DataType::BF16);
                rings.update_context_from_taps(
                    fx.dspark, session, start + static_cast<std::int64_t>(done), slice, scratch);
                done += cnt;
            }
        };
        prime_chunked(0, 24, taps24, 24u);
        prime_chunked(1, 130, taps128, 128u);
        CHECK(rings.cursor(0).committed_pos == 24);
        CHECK(rings.cursor(0).valid_len == 24);
        CHECK(rings.cursor(1).committed_pos == 130);
        CHECK(rings.cursor(1).valid_len == 128);

        DsparkDraftConfig dcfg_ui;
        dcfg_ui.batch_buckets = {1, 2, 4};
        dcfg_ui.enable_graphs = false;
        dcfg_ui.poison_pad_rows = false;
        DsparkDrafter drafter(fx.dspark, fx.backbone.embed, backbone, devs, dcfg_ui);
        CHECK(drafter.world_size() == 1);
        CHECK(drafter.config().batch_buckets == std::vector<std::int32_t>{1, 2, 4});
        CHECK(drafter.workspace_bytes(0) > 0u);
        CHECK_THROWS_AS((void)drafter.workspace_bytes(1), std::out_of_range);

        const RefDsparkWeights ref_weights = load_ref_dspark_weights(fx.dspark, fx.backbone);
        std::array<DsparkDraftRequest, 2> reqs{
            DsparkDraftRequest{.session_id = 0, .anchor_token = 9, .anchor_pos = rings.cursor(0).committed_pos},
            DsparkDraftRequest{.session_id = 1, .anchor_token = 17, .anchor_pos = rings.cursor(1).committed_pos},
        };
        std::array<DsparkDraftResult, 2> results{};

        // Snapshot cursor and ring bytes before the draft pass.
        const std::array<int, 2> sessions{0, 1};
        const std::array<DsparkSessionCursor, 2> cursors_before{rings.cursor(0), rings.cursor(1)};
        std::array<std::array<std::vector<std::uint16_t>, 3>, 2> ring_before;
        for (std::size_t b = 0; b < 2u; ++b) {
            for (int s = 0; s < 3; ++s) {
                ring_before[b][static_cast<std::size_t>(s)] =
                    rings.session_ring_view(0, s, sessions[b]).to_vector<std::uint16_t>();
            }
        }

        TapRecorder taps;
        amiom::model::DsparkDebugTapHook hook;
        hook.on_point = [&](std::string_view point, const amiom::Tensor& t) { taps.on_point(point, t); };
        const std::uint64_t head_calls_before =
            amiom::model::detail::BackboneAccess::impl(backbone).lm_head_forward_calls.load();
        drafter.draft_batch(rings, bufs, reqs, results, &hook);

        CHECK(
            amiom::model::detail::BackboneAccess::impl(backbone).lm_head_forward_calls.load() ==
            head_calls_before + 1u);
        CHECK(taps.counts["lm_head"] == 1);
        CHECK(taps.counts["h_pre_norm"] == 1);
        CHECK(taps.counts["stage.0.out"] == 1);
        CHECK(taps.counts["stage.1.out"] == 1);
        CHECK(taps.counts["stage.2.out"] == 1);
        CHECK(taps.counts["base_logits.r0"] == 1);
        for (int step = 0; step < 5; ++step) {
            CHECK(taps.counts["markov.logits.step" + std::to_string(step) + ".r0"] == 1);
            CHECK(taps.counts["conf.logits.step" + std::to_string(step)] == 1);
        }

        // Ring cursor and bytes unchanged.
        for (std::size_t b = 0; b < 2u; ++b) {
            const auto cur = rings.cursor(sessions[b]);
            CHECK(cur.committed_pos == cursors_before[b].committed_pos);
            CHECK(cur.valid_len == cursors_before[b].valid_len);
            for (int s = 0; s < 3; ++s) {
                CHECK(
                    rings.session_ring_view(0, s, sessions[b]).to_vector<std::uint16_t>() ==
                    ring_before[b][static_cast<std::size_t>(s)]);
            }
        }

        const std::size_t Bb = 2u;
        const std::size_t R = 5u * Bb;
        const std::size_t D = static_cast<std::size_t>(dcfg.dim);
        const std::size_t V = static_cast<std::size_t>(dcfg.vocab_size);

        for (std::size_t b = 0; b < 2u; ++b) {
            const DsparkDraftRequest& req = reqs[b];
            const RefRingContext ctx = read_ref_ring_context(rings, req.session_id);
            const RefDsparkResult ref = run_ref_dspark_session(
                ref_weights, ctx, fx.backbone.embed, rings.cursor(req.session_id), req.anchor_token, req.anchor_pos);

            // Stage outputs: device session-major [R, 4, D], reference [5, 4, D].
            for (int s = 0; s < 3; ++s) {
                std::vector<float> dev(std::size_t{5} * 4u * D);
                const auto& all = taps.tensors.at("stage." + std::to_string(s) + ".out");
                REQUIRE(all.size() == R * 4u * D);
                for (std::size_t j = 0; j < 5u; ++j) {
                    const std::size_t dev_row = b * 5u + j;
                    for (std::size_t k = 0; k < 4u * D; ++k) {
                        dev[j * 4u * D + k] = all[dev_row * 4u * D + k];
                    }
                }
                const ParityCheck pc = compare_tap(dev, ref.stage_out[static_cast<std::size_t>(s)]);
                INFO("stage " << s << " session " << b << " max_abs=" << pc.max_abs);
                CHECK(pc.finite);
                CHECK(pc.max_abs <= kDsparkParityTol);
            }

            // h_pre_norm: device step-major [5, Bb, D], reference [5, D].
            {
                std::vector<float> dev(5u * D);
                const auto& all = taps.tensors.at("h_pre_norm");
                REQUIRE(all.size() == 5u * Bb * D);
                for (std::size_t step = 0; step < 5u; ++step) {
                    for (std::size_t d = 0; d < D; ++d) {
                        dev[step * D + d] = all[(step * Bb + b) * D + d];
                    }
                }
                const ParityCheck pc = compare_tap(dev, ref.h_pre_norm_step);
                INFO("h_pre_norm session " << b << " max_abs=" << pc.max_abs);
                CHECK(pc.finite);
                CHECK(pc.max_abs <= kDsparkParityTol);
            }

            // base_logits: device BF16 [5, Bb, V] widened, reference [5, V] F32.
            {
                std::vector<float> dev(5u * V);
                const auto& all = taps.tensors.at("base_logits.r0");
                REQUIRE(all.size() == 5u * Bb * V);
                for (std::size_t step = 0; step < 5u; ++step) {
                    for (std::size_t v = 0; v < V; ++v) {
                        dev[step * V + v] = all[(step * Bb + b) * V + v];
                    }
                }
                const ParityCheck pc = compare_tap(dev, ref.base_logits);
                INFO("base_logits session " << b << " max_abs=" << pc.max_abs);
                CHECK(pc.finite);
                CHECK(pc.max_abs <= kDsparkParityTol);
            }

            for (std::size_t step = 0; step < 5u; ++step) {
                std::vector<float> dev_m(V);
                const auto& all_m = taps.tensors.at("markov.logits.step" + std::to_string(step) + ".r0");
                REQUIRE(all_m.size() == Bb * V);
                for (std::size_t v = 0; v < V; ++v) {
                    dev_m[v] = all_m[b * V + v];
                }
                std::vector<float> ref_m(
                    ref.markov_logits.begin() + static_cast<std::ptrdiff_t>(step * V),
                    ref.markov_logits.begin() + static_cast<std::ptrdiff_t>((step + 1u) * V));
                const ParityCheck pm = compare_tap(dev_m, ref_m);
                INFO("markov step " << step << " session " << b << " max_abs=" << pm.max_abs);
                CHECK(pm.finite);
                CHECK(pm.max_abs <= kDsparkParityTol);

                const auto& all_c = taps.tensors.at("conf.logits.step" + std::to_string(step));
                REQUIRE(all_c.size() == Bb);
                CHECK(std::isfinite(all_c[b]));
                CHECK(std::isfinite(ref.conf_logits[step]));
                CHECK(std::fabs(all_c[b] - ref.conf_logits[step]) <= kDsparkParityTol);

                CHECK(results[b].tokens[step] == ref.tokens[step]);
                CHECK(std::isfinite(results[b].top2_margins[step]));
                CHECK(std::isfinite(ref.top2_margins[step]));
                CHECK(std::fabs(results[b].top2_margins[step] - ref.top2_margins[step]) <= kDsparkParityTol);
                CHECK(results[b].tokens[step] >= 0);
                CHECK(results[b].tokens[step] < dcfg.vocab_size);
            }
        }

        // draft_block agrees with draft_batch for the same single request.
        const DsparkDraftResult single = drafter.draft_block(rings, bufs, reqs[0]);
        CHECK(single.tokens == results[0].tokens);
        for (std::size_t step = 0; step < 5u; ++step) {
            CHECK(std::fabs(single.conf_logits[step] - results[0].conf_logits[step]) <= 1e-4f);
            CHECK(std::fabs(single.top2_margins[step] - results[0].top2_margins[step]) <= 1e-4f);
        }

        // Public validation through the device seam.
        std::array<DsparkDraftResult, 1> one_result{};
        CHECK_THROWS_AS(
            drafter.draft_batch(rings, bufs, reqs, std::span<DsparkDraftResult>{one_result.data(), 1u}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            drafter.draft_batch(rings, bufs, std::span<const DsparkDraftRequest>{}, std::span<DsparkDraftResult>{}),
            std::invalid_argument);
    }

    TEST_CASE("device_dspark_forward: zero-alloc graph capture/replay and pad-row poisoned graph parity") {
        using namespace amiom::test::models;
        amiom::Device dev(0);
        auto fx = make_synthetic_dspark_fixture(dev);
        const DsparkConfig& dcfg = fx.dspark.config;
        Backbone backbone(fx.backbone);
        const LayerTable table = LayerTable::build(fx.backbone.args, 128, 32, 1);
        const BackboneStepConfig step_cfg{20u, 20u, 16u, 65536u, 4ULL << 20, amiom::ops::P2pTransport::Auto};
        BackboneStepBuffers bufs = BackboneStepBuffers::allocate(fx.backbone, table, step_cfg);

        DsparkRingConfig ring_cfg{
            .world_size = 1,
            .max_sessions = 4,
            .window_size = dcfg.window_size,
            .block_size = dcfg.block_size,
            .mode = DsparkKvMode::Bf16Debug,
        };
        const std::vector<amiom::Device*> devs{&dev};
        DsparkRingPool rings(dcfg, devs, ring_cfg);
        DsparkRingScratch scratch = DsparkRingScratch::allocate(devs, 16u, dcfg, DsparkKvMode::Bf16Debug);
        const std::size_t tap_cols = 3u * static_cast<std::size_t>(dcfg.dim);
        const std::array<int, 4> prompt_lens{24, 130, 10, 50};
        for (int sess = 0; sess < 4; ++sess) {
            const auto plen = static_cast<std::size_t>(prompt_lens[static_cast<std::size_t>(sess)]);
            const std::size_t rows = std::min<std::size_t>(plen, 128u);
            const std::int64_t start = static_cast<std::int64_t>(plen - rows);
            const auto taps = make_synthetic_dspark_taps(dev, rows, static_cast<std::size_t>(dcfg.dim), 11u + sess);
            std::size_t done = 0u;
            while (done < rows) {
                const std::size_t cnt = std::min<std::size_t>(16u, rows - done);
                const amiom::Tensor slice = taps.view(
                    done * tap_cols * sizeof(std::uint16_t), amiom::Shape{cnt, tap_cols}, amiom::DataType::BF16);
                rings.update_context_from_taps(
                    fx.dspark, sess, start + static_cast<std::int64_t>(done), slice, scratch);
                done += cnt;
            }
        }

        DsparkDraftConfig cfg_zero_alloc;
        cfg_zero_alloc.batch_buckets = {1, 2, 4};
        cfg_zero_alloc.enable_graphs = true;
        cfg_zero_alloc.poison_pad_rows = true;
        DsparkDrafter graph_alloc(fx.dspark, fx.backbone.embed, backbone, {&dev}, cfg_zero_alloc);

        DsparkDraftConfig cfg_poison_pair;
        cfg_poison_pair.batch_buckets = {2, 4};
        cfg_poison_pair.enable_graphs = true;
        cfg_poison_pair.poison_pad_rows = true;
        DsparkDrafter graph_poison(fx.dspark, fx.backbone.embed, backbone, {&dev}, cfg_poison_pair);
        DsparkDraftConfig cfg_eager_poison = cfg_poison_pair;
        cfg_eager_poison.enable_graphs = false;
        DsparkDrafter eager_poison(fx.dspark, fx.backbone.embed, backbone, {&dev}, cfg_eager_poison);

        std::array<DsparkDraftRequest, 4> all_reqs{};
        for (int b = 0; b < 4; ++b) {
            all_reqs[static_cast<std::size_t>(b)] = DsparkDraftRequest{
                .session_id = b,
                .anchor_token = 9 + b,
                .anchor_pos = rings.cursor(b).committed_pos,
            };
        }

        const std::size_t baseline = dev.allocated_bytes();
        for (const int B : {1, 2, 4}) {
            std::span<const DsparkDraftRequest> reqs{all_reqs.data(), static_cast<std::size_t>(B)};
            std::array<DsparkDraftResult, 4> first_results{};
            graph_alloc.draft_batch(
                rings, bufs, reqs, std::span<DsparkDraftResult>{first_results.data(), static_cast<std::size_t>(B)});
            INFO("B=" << B << " allocated after capture=" << dev.allocated_bytes() - baseline);
            CHECK(dev.allocated_bytes() == baseline);
            for (int iter = 0; iter < 10; ++iter) {
                std::array<DsparkDraftResult, 4> replay_results{};
                graph_alloc.draft_batch(
                    rings,
                    bufs,
                    reqs,
                    std::span<DsparkDraftResult>{replay_results.data(), static_cast<std::size_t>(B)});
                INFO("B=" << B << " replay " << iter << " growth=" << dev.allocated_bytes() - baseline);
                CHECK(dev.allocated_bytes() == baseline);
                for (int b = 0; b < B; ++b) {
                    const auto& rb = replay_results[static_cast<std::size_t>(b)];
                    const auto& fb = first_results[static_cast<std::size_t>(b)];
                    CHECK(rb.tokens == fb.tokens);
                    for (std::size_t step = 0; step < 5u; ++step) {
                        CHECK(std::isfinite(rb.conf_logits[step]));
                        CHECK(std::isfinite(rb.top2_margins[step]));
                        CHECK(std::fabs(rb.conf_logits[step] - fb.conf_logits[step]) <= 1e-4f);
                        CHECK(std::fabs(rb.top2_margins[step] - fb.top2_margins[step]) <= 1e-4f);
                        CHECK(rb.tokens[step] >= 0);
                        CHECK(rb.tokens[step] < dcfg.vocab_size);
                    }
                }
            }
        }

        // Pad-row-poisoned graph-on vs graph-off parity on partial buckets (B=1 in 2, B=3 in 4).

        for (const int B : {1, 3}) {
            std::span<const DsparkDraftRequest> reqs{all_reqs.data(), static_cast<std::size_t>(B)};
            std::array<DsparkDraftResult, 3> g_res{};
            std::array<DsparkDraftResult, 3> e_res{};
            graph_poison.draft_batch(
                rings, bufs, reqs, std::span<DsparkDraftResult>{g_res.data(), static_cast<std::size_t>(B)});
            eager_poison.draft_batch(
                rings, bufs, reqs, std::span<DsparkDraftResult>{e_res.data(), static_cast<std::size_t>(B)});
            INFO("poison parity B=" << B << " growth=" << dev.allocated_bytes() - baseline);
            CHECK(dev.allocated_bytes() == baseline);
            for (int b = 0; b < B; ++b) {
                const auto& g = g_res[static_cast<std::size_t>(b)];
                const auto& e = e_res[static_cast<std::size_t>(b)];
                CHECK(g.tokens == e.tokens);
                for (std::size_t step = 0; step < 5u; ++step) {
                    CHECK(std::isfinite(g.conf_logits[step]));
                    CHECK(std::isfinite(g.top2_margins[step]));
                    CHECK(std::fabs(g.conf_logits[step] - e.conf_logits[step]) <= 1e-4f);
                    CHECK(std::fabs(g.top2_margins[step] - e.top2_margins[step]) <= 1e-4f);
                }
            }
        }
    }
}

TEST_SUITE("model") {
    TEST_CASE("model_dspark_golden_1214: 4-GPU 1214 DSpark embedded/BF16/Q8_0 draft golden parity") {
        namespace fs = std::filesystem;
        using amiom::model::Fp8RepackStats;
        const fs::path model_path = require_env_path("AMIOM_MODEL");
        const fs::path data_dir = require_env_path("AMIOM_DATA_DIR");
        REQUIRE(Device::device_count() >= 4);
        Device d0(0);
        Device d1(1);
        Device d2(2);
        Device d3(3);
        const std::array<Device*, 4> devs{&d0, &d1, &d2, &d3};
        const std::vector<Device*> dev_vec{&d0, &d1, &d2, &d3};
        const std::span<Device* const> dev_span{devs.data(), devs.size()};
        amiom::ops::register_builtin_gpu_quant_kernels();

        const amiom::GgufSet gguf(model_path);
        const ModelArgs real_args = ModelArgs::from_gguf(gguf.metadata());
        const auto D = static_cast<std::size_t>(real_args.dim);
        const auto V = static_cast<std::size_t>(real_args.vocab_size);
        constexpr std::size_t kWs = 4;

        const fs::path models_dir = data_dir / "models";
        const fs::path bf16_path = models_dir / "dspark" / "dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf";
        const fs::path q8_path = models_dir / "dspark" / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf";
        const std::string bf16_missing = "missing standalone artifact " + bf16_path.string();
        const std::string q8_missing = "missing standalone artifact " + q8_path.string();
        REQUIRE_MESSAGE(fs::exists(bf16_path), bf16_missing.c_str());
        REQUIRE_MESSAGE(fs::exists(q8_path), q8_missing.c_str());

        // Minimal head-only BackboneWeights: real 1214 embed/output_norm/output.weight, tiny placeholder layer.
        auto load_minimal_head = [&]() -> BackboneWeights {
            amiom::model::detail::GgufSetSource src(gguf);
            amiom::io::AlignedBuffer io_buf;
            const amiom::ShardTensor embed_st = amiom::model::detail::require_tensor(src, "token_embd.weight");
            amiom::model::detail::check_ne_2d(src, embed_st, D, V);
            amiom::model::detail::require_gpu_quant_kernel(embed_st.info->type, embed_st.info->name);
            const auto raw = src.read_tensor(embed_st, io_buf);
            std::vector<std::byte> embed_bytes(raw.begin(), raw.end());
            BackboneWeights bw;
            bw.world_size = static_cast<int>(kWs);
            bw.embed =
                TokenEmbedding::from_raw(embed_st.info->type, static_cast<std::int32_t>(V), D, std::move(embed_bytes));

            ModelArgs bb_args = real_args;
            bb_args.n_layers = 1;
            bb_args.compress_ratios.assign(1, 0);
            bb_args.kv_source_layers.clear();
            bb_args.index_source_layers.clear();
            bb_args.candidate_source_layer = -1;
            bb_args.engram_layer_ids.clear();
            bb_args.index_topk = 1;
            bb_args.candidate_block_size = 1;
            bb_args.candidate_topk_blocks = 1;
            bw.args = bb_args;

            auto norms =
                amiom::model::detail::load_replicated_f32(src, dev_span, "output_norm.weight", Shape{D}, io_buf);
            Fp8RepackStats stats{};
            auto heads = amiom::model::detail::load_col_parallel_matrix(
                src, dev_span, "output.weight", V, D, false, false, stats, io_buf);
            const std::size_t vocab_local = V / kWs;
            bw.ranks.resize(kWs);
            for (std::size_t r = 0; r < kWs; ++r) {
                Device& dev = *devs[r];
                RankWeights rw;
                rw.rank = static_cast<int>(r);
                rw.device = &dev;
                rw.vocab_offset = static_cast<std::int32_t>(r * vocab_local);
                rw.vocab_local = static_cast<std::int32_t>(vocab_local);
                rw.index_n_heads = 0;
                rw.output_norm = std::move(norms[r]);
                rw.output_weight = std::move(heads[r]);
                rw.layers.resize(1);
                LayerWeights& lw = rw.layers[0];
                lw.attn_sink = amiom::create_device_tensor(Shape{1u}, amiom::DataType::F32, dev);
                lw.attn_wo_a = amiom::create_device_tensor(Shape{1u, 1u, 1u}, amiom::DataType::BF16, dev);
                auto dummy_dense = [&]() {
                    DenseMatrixWeight w;
                    w.kind = DenseMatrixWeight::Kind::Bf16;
                    w.raw = amiom::create_device_tensor(Shape{1u, 1u}, amiom::DataType::BF16, dev);
                    return w;
                };
                lw.attn_wq_b = dummy_dense();
                lw.attn_wo_b = dummy_dense();
                lw.shared_w1 = dummy_dense();
                lw.shared_w3 = dummy_dense();
                lw.shared_w2 = dummy_dense();
                bw.ranks[r] = std::move(rw);
            }
            devs[0]->compute_stream().synchronize();
            return bw;
        };

        BackboneWeights bw = load_minimal_head();
        Backbone backbone(bw, 16u);
        const LayerTable table = LayerTable::build(bw.args, 128, 32, 1);
        BackboneStepBuffers bufs = BackboneStepBuffers::allocate(
            bw,
            table,
            BackboneStepConfig{
                .max_rows = 5u,
                .max_logit_rows = 5u,
                .indexer_tile_rows = 1u,
                .decode_ar_max_bytes = 65536u,
                .prefill_ar_max_bytes = 1ULL << 20,
                .p2p_transport = amiom::ops::P2pTransport::Auto,
            });

        const fs::path golden_root = data_dir / "refdata" / "dspark-1214";
        const std::array<std::string, 3> set_names{"s1", "s2", "c1"};
        for (const std::string& name : set_names) {
            REQUIRE_MESSAGE(fs::exists(golden_root / name / "dspark.safetensors"), "missing golden dspark set");
            REQUIRE_MESSAGE(fs::exists(golden_root / name / "manifest.json"), "missing golden manifest");
        }

        auto run_source = [&](DsparkWeights& dw, bool is_q8) {
            // Accepted AC5 golden bounds (Round 2 FP8 noise-floor calibration):
            // embedded/BF16 rel L2 <= 1.1e-1, conf <= 6.5e-1, margins <= 1.3;
            // Q8_0 rel L2 <= 2.0e-1, conf <= 7.5e-1, margins <= 1.2.
            const double stage_tol = is_q8 ? 2.0e-1 : 1.1e-1;
            const double conf_tol = is_q8 ? 7.5e-1 : 6.5e-1;
            const double margin_tol = is_q8 ? 1.2 : 1.3;
            DsparkDraftConfig dcfg_ui;
            dcfg_ui.batch_buckets = {1};
            dcfg_ui.enable_graphs = true;
            dcfg_ui.poison_pad_rows = false;
            DsparkDrafter drafter(dw, bw.embed, backbone, dev_vec, dcfg_ui);
            const DsparkRingConfig ring_cfg{
                .world_size = static_cast<int>(kWs),
                .max_sessions = 1,
                .window_size = 128,
                .block_size = 5,
                .mode = DsparkKvMode::CompactFp8,
            };
            DsparkRingPool rings(dw.config, dev_vec, ring_cfg);
            DsparkRingScratch scratch = DsparkRingScratch::allocate(dev_vec, 128u, dw.config, DsparkKvMode::CompactFp8);

            for (const std::string& name : set_names) {
                INFO((is_q8 ? "Q8_0 " : "B16 ") << name);
                const fs::path set_dir = golden_root / name;
                nlohmann::json manifest;
                {
                    std::ifstream mf(set_dir / "manifest.json");
                    REQUIRE(mf.good());
                    mf >> manifest;
                }
                const std::int64_t anchor_pos = manifest.at("prompt").at("anchor_pos").get<std::int64_t>();
                const std::int32_t anchor_token = manifest.at("prompt").at("anchor_token").get<std::int32_t>();
                RefDump dump = RefDump::open(set_dir / "dspark.safetensors");
                const auto taps_bits = dump.data<std::uint16_t>("taps");
                const auto taps_shape = dump.shape("taps");
                REQUIRE(taps_shape.size() == 2u);
                const auto R = static_cast<std::size_t>(taps_shape[0]);
                REQUIRE(taps_shape[1] == static_cast<std::int64_t>(3u * D));
                REQUIRE(R == static_cast<std::size_t>(std::min<std::int64_t>(128, anchor_pos)));
                const auto check_shape = [&](const char* key, const std::vector<std::int64_t>& expected) {
                    INFO("golden tensor " << key << " shape");
                    REQUIRE(dump.shape(key) == expected);
                };
                const std::int64_t Ri = static_cast<std::int64_t>(R);
                const std::int64_t Di = static_cast<std::int64_t>(D);
                const std::int64_t Vi = static_cast<std::int64_t>(V);
                check_shape("main_x", std::vector<std::int64_t>{Ri, Di});
                check_shape("stage.0.out", std::vector<std::int64_t>{5, 4, Di});
                check_shape("stage.1.out", std::vector<std::int64_t>{5, 4, Di});
                check_shape("stage.2.out", std::vector<std::int64_t>{5, 4, Di});
                check_shape("h_pre_norm", std::vector<std::int64_t>{5, Di});
                check_shape("base_logits", std::vector<std::int64_t>{5, Vi});
                check_shape("markov_logits", std::vector<std::int64_t>{5, Vi});
                check_shape("draft_tokens", std::vector<std::int64_t>{5});

                Tensor taps_dev = Tensor::from_vector<std::uint16_t>(
                    taps_bits, Shape{R, 3u * D}, amiom::DataType::BF16, d0, &d0.compute_stream());

                // Separate plain-BF16 main projection over golden taps.
                {
                    const std::size_t ws_bytes =
                        amiom::ops::linear_workspace_bytes(R, D, 3u * D, amiom::DataType::BF16);
                    Tensor ws_tensor;
                    if (ws_bytes > 0u) {
                        ws_tensor = amiom::create_device_tensor(Shape{ws_bytes}, amiom::DataType::U8, d0);
                    }
                    Tensor proj = amiom::create_device_tensor(Shape{R, D}, amiom::DataType::BF16, d0);
                    amiom::ops::linear(
                        taps_dev,
                        dw.ranks[0].main_proj,
                        proj,
                        &d0.compute_stream(),
                        ws_bytes > 0u ? &ws_tensor : nullptr);
                    Tensor main_x_dev = amiom::create_device_tensor(Shape{R, D}, amiom::DataType::BF16, d0);
                    amiom::ops::rmsnorm(
                        proj, dw.ranks[0].main_norm, main_x_dev, dw.config.rms_norm_eps, &d0.compute_stream());
                    d0.compute_stream().synchronize();
                    const auto actual = bf16_bits_to_float(main_x_dev.to_vector<std::uint16_t>());
                    const auto golden = bf16_span_to_float(dump.data<std::uint16_t>("main_x"));
                    const double l2 = amiom::test::rel_l2(actual, golden);
                    INFO("main_x rel_l2=" << l2);
                    CHECK(std::isfinite(l2));
                    CHECK(l2 <= (is_q8 ? 2e-2 : 5e-3));
                }

                rings.reset_session(0);
                rings.prime_prompt_tail_128(dw, 0, anchor_pos, taps_dev, scratch, &d0.compute_stream());
                for (Device* dev : devs) {
                    dev->compute_stream().synchronize();
                }
                CHECK(rings.cursor(0).committed_pos == anchor_pos);
                CHECK(rings.cursor(0).valid_len == static_cast<std::int32_t>(R));

                const DsparkDraftRequest req{
                    .session_id = 0,
                    .anchor_token = anchor_token,
                    .anchor_pos = anchor_pos,
                };
                const auto gold_conf = dump.data<float>("conf_logits");
                const auto gold_margins = dump.data<float>("top2_margins");
                const auto gold_tokens = dump.data<std::int32_t>("draft_tokens");
                auto check_result = [&](const char* tag, const DsparkDraftResult& res) {
                    for (std::size_t step = 0; step < 5u; ++step) {
                        INFO(tag << " step=" << step);
                        CHECK(std::isfinite(res.conf_logits[step]));
                        CHECK(std::isfinite(res.top2_margins[step]));
                        CHECK(res.tokens[step] >= 0);
                        CHECK(res.tokens[step] < static_cast<std::int32_t>(V));
                        CHECK(std::fabs(res.conf_logits[step] - gold_conf[step]) <= conf_tol);
                        CHECK(std::fabs(res.top2_margins[step] - gold_margins[step]) <= margin_tol);
                        const double gm = gold_margins[step];
                        if ((!is_q8 && gm >= 1e-2) || (is_q8 && gm > 0.1)) {
                            CHECK(res.tokens[step] == gold_tokens[step]);
                        }
                    }
                };

                // Eager debug run collects all intermediate taps for golden comparison.
                TapRecorder rec;
                amiom::model::DsparkDebugTapHook hook;
                hook.on_point = [&](std::string_view point, const Tensor& t) { rec.on_point(point, t); };
                const DsparkDraftResult eager_res = drafter.draft_block(rings, bufs, req, &hook);
                check_result("eager", eager_res);
                for (int s = 0; s < 3; ++s) {
                    const std::string key = "stage." + std::to_string(s) + ".out";
                    const auto& actual = rec.tensors.at(key);
                    const auto golden = dump.data<float>(key);
                    REQUIRE(actual.size() == golden.size());
                    const double l2 = amiom::test::rel_l2(actual, golden);
                    INFO(key << " rel_l2=" << l2);
                    CHECK(std::isfinite(l2));
                    CHECK(l2 <= stage_tol);
                }
                {
                    const auto& actual = rec.tensors.at("h_pre_norm");
                    const auto golden = dump.data<float>("h_pre_norm");
                    REQUIRE(actual.size() == golden.size());
                    const double l2 = amiom::test::rel_l2(actual, golden);
                    INFO("h_pre_norm rel_l2=" << l2);
                    CHECK(std::isfinite(l2));
                    CHECK(l2 <= stage_tol);
                }
                {
                    const std::size_t vocab_local = V / kWs;
                    std::vector<float> base_full(5u * V, 0.0f);
                    std::vector<float> markov_full(5u * V, 0.0f);
                    for (std::size_t r = 0; r < kWs; ++r) {
                        const auto& base_r = rec.tensors.at("base_logits.r" + std::to_string(r));
                        REQUIRE(base_r.size() == 5u * vocab_local);
                        for (std::size_t step = 0; step < 5u; ++step) {
                            for (std::size_t v = 0; v < vocab_local; ++v) {
                                base_full[step * V + r * vocab_local + v] = base_r[step * vocab_local + v];
                            }
                        }
                        for (std::size_t step = 0; step < 5u; ++step) {
                            const auto& m_r =
                                rec.tensors.at("markov.logits.step" + std::to_string(step) + ".r" + std::to_string(r));
                            REQUIRE(m_r.size() == vocab_local);
                            for (std::size_t v = 0; v < vocab_local; ++v) {
                                markov_full[step * V + r * vocab_local + v] = m_r[v];
                            }
                        }
                    }
                    const auto gold_base = dump.data<float>("base_logits");
                    const auto gold_markov = dump.data<float>("markov_logits");
                    const double base_l2 = amiom::test::rel_l2(base_full, gold_base);
                    const double markov_l2 = amiom::test::rel_l2(markov_full, gold_markov);
                    INFO("base_logits rel_l2=" << base_l2 << " markov_logits rel_l2=" << markov_l2);
                    CHECK(std::isfinite(base_l2));
                    CHECK(std::isfinite(markov_l2));
                    CHECK(base_l2 <= stage_tol);
                    CHECK(markov_l2 <= stage_tol);
                }
                for (std::size_t step = 0; step < 5u; ++step) {
                    const auto& conf_tap = rec.tensors.at("conf.logits.step" + std::to_string(step));
                    REQUIRE(conf_tap.size() == 1u);
                    CHECK(std::isfinite(conf_tap[0]));
                    CHECK(std::fabs(conf_tap[0] - eager_res.conf_logits[step]) <= 1e-5f);
                }

                // Graph capture/replay with enable_graphs=true: 0 B allocation growth per call.
                std::array<std::size_t, kWs> alloc_before{};
                for (std::size_t r = 0; r < kWs; ++r) {
                    alloc_before[r] = devs[r]->allocated_bytes();
                }
                for (int rep = 0; rep < 6; ++rep) {
                    const DsparkDraftResult graph_res = drafter.draft_block(rings, bufs, req, nullptr);
                    INFO("graph rep=" << rep);
                    for (std::size_t r = 0; r < kWs; ++r) {
                        CHECK(devs[r]->allocated_bytes() == alloc_before[r]);
                    }
                    check_result("graph", graph_res);
                    for (std::size_t step = 0; step < 5u; ++step) {
                        CHECK(graph_res.tokens[step] == eager_res.tokens[step]);
                    }
                }
                CHECK(rings.cursor(0).committed_pos == anchor_pos);
                CHECK(rings.cursor(0).valid_len == static_cast<std::int32_t>(R));
            }
        };

        {
            DsparkWeights dw = load_dspark_weights(
                gguf,
                real_args,
                dev_vec,
                DsparkLoadConfig{.world_size = static_cast<int>(kWs), .enable_fp8_repack = true});
            run_source(dw, false);
        }
        {
            const amiom::gguf::Reader reader(bf16_path);
            DsparkWeights dw = load_dspark_weights(
                reader,
                real_args,
                dev_vec,
                DsparkLoadConfig{.world_size = static_cast<int>(kWs), .enable_fp8_repack = true});
            run_source(dw, false);
        }
        {
            const amiom::gguf::Reader reader(q8_path);
            DsparkWeights dw = load_dspark_weights(
                reader,
                real_args,
                dev_vec,
                DsparkLoadConfig{.world_size = static_cast<int>(kWs), .enable_fp8_repack = true});
            run_source(dw, true);
        }
    }
}
