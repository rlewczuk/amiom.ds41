// SPDX-License-Identifier: Apache-2.0

// HYBRID-DISPATCH: online cost model, minimax splitter, layer plan, deterministic reduce,
// pick classification, telemetry, and the hybrid Cold Expert dispatcher.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/cache/expert_cache.hpp"
#include "amiom/cache/loaned_slot_pool.hpp"
#include "amiom/cache/vram_loan.hpp"
#include "amiom/device.hpp"
#include "amiom/error.hpp"
#include "amiom/engram/policy.hpp"
#include "amiom/engram/streamer.hpp"
#include "amiom/event.hpp"
#include "amiom/host/host_form.hpp"
#include "amiom/hostcache/host_cache.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/loader/quant_format.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/graph_runner.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/model/step_state.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/moe/cost_model.hpp"
#include "amiom/moe/hybrid_dispatch.hpp"
#include "amiom/ops/moe_ggml_quants.hpp"
#include "amiom/ops/moe_mxfp4.hpp"
#include "amiom/placement/hysteresis_policy.hpp"
#include "amiom/placement/policy.hpp"
#include "amiom/placement/usage_profile.hpp"
#include "amiom/placement/warm_start.hpp"
#include "amiom/reader/reader.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"
#include "engine/memory_ledger.hpp"
#include "gguf_writer.hpp"
#include "shim/scoped_device.hpp"
#include "models/deepseek/backbone.hpp"
#include "models/deepseek/layer_exec.hpp"
#include "models/deepseek/model.hpp"
#include "placement_test.hpp"
#include "temp_dir.hpp"
#include "time_bound.hpp"

namespace {

using amiom::moe::ColdPickEntry;
using amiom::moe::CostFilter;
using amiom::moe::CostModelSeeds;
using amiom::moe::DispatchMode;
using amiom::moe::DoubleBufferedPrefillH2d;
using amiom::moe::ExpertQuantClass;
using amiom::moe::F32Contribution;
using amiom::moe::HybridColdExpertHook;
using amiom::moe::HybridDispatchConfig;
using amiom::moe::LayerPlan;
using amiom::moe::MinimaxSplitter;
using amiom::moe::MoeShape;
using amiom::moe::PickClassification;
using amiom::moe::QueuePredictor;
using amiom::moe::SplitPlan;

std::vector<std::int32_t> ids_i32(std::size_t n) {
    std::vector<std::int32_t> out(n);
    std::iota(out.begin(), out.end(), 0);
    return out;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("CostFilter dead band, spike hold, and exact 9-high / 3-low re-anchor") {
        CostFilter f;
        CHECK(f.value() == 0.0);

        // Non-finite and non-positive samples are ignored without seeding.
        CHECK(f.observe(0.0) == 0.0);
        CHECK(f.observe(-5.0) == 0.0);
        CHECK(f.observe(std::numeric_limits<double>::quiet_NaN()) == 0.0);
        CHECK(f.observe(std::numeric_limits<double>::infinity()) == 0.0);
        CHECK(f.value() == 0.0);

        // First valid sample seeds immediately.
        CHECK(f.observe(100.0) == doctest::Approx(100.0));

        // In-band samples within [value/4, value*4] follow the exact 0.9/0.1 EMA.
        CHECK(f.observe(120.0) == doctest::Approx(102.0));
        CHECK(f.observe(100.0) == doctest::Approx(101.8));

        // A single high spike is held, not folded into the EMA; an in-band sample clears it.
        CHECK(f.observe(2000.0) == doctest::Approx(101.8));
        CHECK(f.pending_count() == 1u);
        CHECK(f.observe(101.8) == doctest::Approx(101.8));
        CHECK(f.pending_count() == 0u);

        // Eight consecutive highs do not re-anchor; the ninth uses the pending median.
        const double before_high = f.value();
        for (int i = 0; i < 8; ++i) {
            CHECK(f.observe(1000.0 + static_cast<double>(i)) == doctest::Approx(before_high));
        }
        CHECK(f.value() == doctest::Approx(before_high));
        CHECK(f.pending_count() == 8u);
        CHECK(f.observe(1008.0) == doctest::Approx(1004.0));
        CHECK(f.pending_count() == 0u);

        // Two low outliers hold; the third re-anchors to their median.
        for (int i = 0; i < 2; ++i) {
            CHECK(f.observe(50.0 + static_cast<double>(i)) == doctest::Approx(1004.0));
        }
        CHECK(f.pending_count() == 2u);
        CHECK(f.observe(52.0) == doctest::Approx(51.0));
        CHECK(f.pending_count() == 0u);

        // Alternating high/low outliers never accumulate to the re-anchor count.
        for (int i = 0; i < 8; ++i) {
            (void)f.observe(i % 2 == 0 ? 5000.0 : 10.0);
        }
        CHECK(f.value() == doctest::Approx(51.0));
    }

    TEST_CASE("CostFilter re-anchors to the median of mixed outlier values") {
        CostFilter f;
        (void)f.observe(100.0);
        const double highs[9] = {500.0, 600.0, 700.0, 800.0, 900.0, 1000.0, 1100.0, 1200.0, 1300.0};
        for (int i = 0; i < 8; ++i) {
            (void)f.observe(highs[i]);
        }
        CHECK(f.observe(highs[8]) == doctest::Approx(900.0));
    }

    TEST_CASE("QueuePredictor keeps queue wait separate from service time") {
        CostFilter service;
        QueuePredictor queue;
        CHECK(service.observe(300.0) == doctest::Approx(300.0));
        CHECK(queue.observe(5000.0) == doctest::Approx(5000.0));
        // A queue burst updates only the queue predictor (here a single out-of-band sample is held).
        CHECK(queue.observe(50'000.0) == doctest::Approx(5000.0));
        // An in-band queue sample follows queue EMA, not the service filter.
        CHECK(queue.observe(6000.0) == doctest::Approx(5100.0));
        CHECK(service.value() == doctest::Approx(300.0));
        CHECK(queue.value() == doctest::Approx(5100.0));
        // And service updates never move the queue predictor.
        (void)service.observe(310.0);
        CHECK(queue.value() == doctest::Approx(5100.0));
        CHECK(service.value() == doctest::Approx(301.0));
    }

    TEST_CASE("CostModelSeeds expose gpu4/gpu3 H2D and BENCH-TOPO contention seeds") {
        const CostModelSeeds g4 = CostModelSeeds::gpu4();
        CHECK(g4.h2d_4gpu_gbps == doctest::Approx(61.7));
        CHECK(g4.cpu_contention_m1 == doctest::Approx(1.13f));
        CHECK(g4.cpu_contention_m4 == doctest::Approx(1.04f));
        CHECK(g4.h2d_contention == doctest::Approx(0.88f));
        CHECK(g4.worker_threads >= 8);
        CHECK(g4.worker_threads <= 10);

        const CostModelSeeds g3 = CostModelSeeds::gpu3();
        CHECK(g3.h2d_4gpu_gbps == doctest::Approx(70.2));
        CHECK(g3.cpu_contention_m1 == doctest::Approx(g4.cpu_contention_m1));
        CHECK(g3.h2d_contention == doctest::Approx(g4.h2d_contention));

        CostModelSeeds bad = g4;
        bad.worker_threads = 16;
        CHECK_THROWS_AS((MinimaxSplitter{bad}), std::invalid_argument);
        bad = g4;
        bad.h2d_4gpu_gbps = 0.0;
        CHECK_THROWS_AS((MinimaxSplitter{bad}), std::invalid_argument);
        bad = g4;
        bad.h2d_contention = 0.0f;
        CHECK_THROWS_AS((LayerPlan{4, 8, bad}), std::invalid_argument);
    }

    TEST_CASE("MinimaxSplitter MXFP4 hybrid for m <= 4 and 100% GPU for m >= 8") {
        const CostModelSeeds seeds = CostModelSeeds::gpu4();
        const MinimaxSplitter splitter(seeds);
        const std::vector<int> m1(8, 1);
        const std::vector<std::int32_t> ids = ids_i32(8);

        const SplitPlan p1 = splitter.split(m1, ids, ExpertQuantClass::mxfp4);
        // Hand-computed: CPU m=1 = 362*1.13 = 409.06 us; GPU = max(305, 18.8MB/(61.7*0.88 GB/s)) = 346.26 us.
        // N=8 all-GPU = 2770.1; with k CPU the balance is max(409.06k, 346.26(8-k)), best at k=4 (1636.2 vs 1385.0).
        CHECK(p1.cpu_experts == 4u);
        CHECK(p1.gpu_experts == 4u);
        CHECK(p1.t_cpu_us == doctest::Approx(4.0 * 409.06).epsilon(0.002));
        CHECK(p1.t_gpu_us == doctest::Approx(4.0 * 18'800'640.0 / (61.7 * 0.88 * 1000.0)).epsilon(0.002));
        CHECK(p1.on_gpu == std::vector<std::uint8_t>{1, 1, 1, 1, 0, 0, 0, 0});
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (p1.on_gpu[i] != 0u) {
                CHECK(p1.gpu_rank[i] >= 0);
                CHECK(p1.gpu_rank[i] < 4);
            } else {
                CHECK(p1.gpu_rank[i] == -1);
            }
        }

        const std::vector<int> m4(8, 4);
        const SplitPlan p4 = splitter.split(m4, ids, ExpertQuantClass::mxfp4);
        // CPU m=4 = (362 + 3*129)*1.04 = 778.96 us; GPU 346.26 us; best k=2 (1557.9 vs 2077.6).
        CHECK(p4.cpu_experts == 2u);
        CHECK(p4.gpu_experts == 6u);
        CHECK(p4.t_cpu_us == doctest::Approx(2.0 * 778.96).epsilon(0.002));

        const std::vector<int> m8(8, 8);
        const SplitPlan p8 = splitter.split(m8, ids, ExpertQuantClass::mxfp4);
        CHECK(p8.cpu_experts == 0u);
        CHECK(p8.gpu_experts == 8u);
        CHECK(p8.on_gpu == std::vector<std::uint8_t>(8, 1u));
        CHECK(p8.t_cpu_us == 0.0);
        CHECK(p8.t_gpu_us > 0.0);

        // 5..7 are also forced GPU.
        const std::vector<int> m5(8, 5);
        const SplitPlan p5 = splitter.split(m5, ids, ExpertQuantClass::mxfp4);
        CHECK(p5.cpu_experts == 0u);

        // Single m=1 expert: GPU wins solo (346.26 < 409.06).
        const std::vector<int> one{1};
        const std::vector<std::int32_t> one_id{7};
        const SplitPlan p_one = splitter.split(one, one_id, ExpertQuantClass::mxfp4);
        CHECK(p_one.cpu_experts == 0u);
        CHECK(p_one.gpu_experts == 1u);
    }

    TEST_CASE("MinimaxSplitter IQ3_XXS is GPU-first with CPU overflow only under saturated H2D") {
        const CostModelSeeds seeds = CostModelSeeds::gpu4();
        const MinimaxSplitter splitter(seeds);
        const std::vector<int> m1(8, 1);
        const std::vector<std::int32_t> ids = ids_i32(8);

        // Not saturated: CPU is not eligible even for m <= 4.
        const SplitPlan unsat = splitter.split(m1, ids, ExpertQuantClass::iq3_xxs, DispatchMode::hybrid, false);
        CHECK(unsat.cpu_experts == 0u);
        CHECK(unsat.gpu_experts == 8u);
        CHECK(unsat.on_gpu == std::vector<std::uint8_t>(8, 1u));

        // Saturated: CPU overflow allowed; CPU m=1 = 1122*1.13 = 1267.86 us, GPU = max(220, 13.55MB/54.3GB/s)=249.55
        // us; N=8 all-GPU = 1996.4; k=1 gives max(1267.86, 1746.9) = 1746.9 < 1996.4.
        const SplitPlan sat = splitter.split(m1, ids, ExpertQuantClass::iq3_xxs, DispatchMode::hybrid, true);
        CHECK(sat.cpu_experts == 1u);
        CHECK(sat.gpu_experts == 7u);
        CHECK(sat.t_cpu_us == doctest::Approx(1267.86).epsilon(0.002));
        CHECK(sat.t_gpu_us == doctest::Approx(7.0 * 13'550'000.0 / (61.7 * 0.88 * 1000.0)).epsilon(0.002));

        // m >= 8 stays 100% GPU even when saturated.
        const std::vector<int> m8(8, 8);
        const SplitPlan sat8 = splitter.split(m8, ids, ExpertQuantClass::iq3_xxs, DispatchMode::hybrid, true);
        CHECK(sat8.cpu_experts == 0u);
        CHECK(sat8.gpu_experts == 8u);
    }

    TEST_CASE("MinimaxSplitter honors all_cpu / all_pcie overrides and contention seeds") {
        const CostModelSeeds seeds = CostModelSeeds::gpu4();
        const MinimaxSplitter splitter(seeds);
        const std::vector<int> rows{1, 2, 3, 4};
        const std::vector<std::int32_t> ids = ids_i32(4);

        const SplitPlan cpu = splitter.split(rows, ids, ExpertQuantClass::mxfp4, DispatchMode::all_cpu);
        CHECK(cpu.cpu_experts == 4u);
        CHECK(cpu.gpu_experts == 0u);
        CHECK(cpu.on_gpu == std::vector<std::uint8_t>(4, 0u));
        CHECK(cpu.t_gpu_us == 0.0);
        CHECK(cpu.t_cpu_us > 0.0);

        const SplitPlan pcie = splitter.split(rows, ids, ExpertQuantClass::mxfp4, DispatchMode::all_pcie);
        CHECK(pcie.cpu_experts == 0u);
        CHECK(pcie.gpu_experts == 4u);
        CHECK(pcie.on_gpu == std::vector<std::uint8_t>(4, 1u));
        CHECK(pcie.t_cpu_us == 0.0);
        CHECK(pcie.t_gpu_us > 0.0);
        // 4 GPU experts across 4 ranks use each rank once.
        std::vector<int> rank_hits(4, 0);
        for (const std::int32_t r : pcie.gpu_rank) {
            REQUIRE(r >= 0);
            ++rank_hits[static_cast<std::size_t>(r)];
        }
        CHECK(rank_hits == std::vector<int>{1, 1, 1, 1});

        // Contention seed sensitivity: lower CPU contention lowers CPU cost and can shift the split;
        // lower H2D contention (worse effective bandwidth) raises GPU transfer time.
        CostModelSeeds fast_cpu = seeds;
        fast_cpu.cpu_contention_m1 = 0.5f;
        fast_cpu.cpu_contention_m4 = 0.5f;
        const MinimaxSplitter fast_splitter(fast_cpu);
        const std::vector<int> m1(8, 1);
        const std::vector<std::int32_t> ids8 = ids_i32(8);
        const SplitPlan base = splitter.split(m1, ids8, ExpertQuantClass::mxfp4);
        const SplitPlan faster = fast_splitter.split(m1, ids8, ExpertQuantClass::mxfp4);
        CHECK(faster.t_cpu_us < base.t_cpu_us);
        CHECK(faster.cpu_experts >= base.cpu_experts);

        CostModelSeeds slow_h2d = seeds;
        slow_h2d.h2d_contention = 0.5f;
        const MinimaxSplitter slow_splitter(slow_h2d);
        const SplitPlan slow = slow_splitter.split(m1, ids8, ExpertQuantClass::mxfp4);
        CHECK(slow.t_gpu_us > base.t_gpu_us);
        CHECK(slow.cpu_experts >= base.cpu_experts);
    }

    TEST_CASE("classify_picks maps Hot slots per rank and collects cold entries with routed rows") {
        amiom::model::ExpertSlotTable slots;
        slots.num_layers = 2;
        slots.num_experts = 8;
        slots.world_size = 4;
        slots.map.assign(16, amiom::model::ExpertSlot{.rank = -1, .slot = -1});
        auto set_slot = [&](int layer, int expert, std::int8_t rank, std::int32_t slot) {
            slots.map
                [static_cast<std::size_t>(layer) * static_cast<std::size_t>(slots.num_experts) +
                 static_cast<std::size_t>(expert)] = amiom::model::ExpertSlot{rank, slot};
        };
        set_slot(1, 0, 0, 0);
        set_slot(1, 1, 1, 3);
        set_slot(1, 2, 2, 1);
        set_slot(1, 3, 3, 2);
        set_slot(1, 4, 0, 1);

        // bucket_rows = 3, active_rows = 2, top_k = 4; row 2 is padded with stale picks.
        const std::vector<std::int32_t> picks = {
            0,
            6,
            1,
            4,  // row 0: hot 0, cold 6, hot 1, hot 4
            5,
            2,
            3,
            5,  // row 1: cold 5 (x2), hot 2, hot 3
            0,
            7,
            1,
            2,  // row 2 (pad): must stay masked and not enter cold
        };
        const std::vector<float> weights = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 1, 1, 1, 1};

        const PickClassification cls = amiom::moe::classify_picks(slots, 1, 2, 3, 4, picks, weights);
        REQUIRE(cls.local_hot_ids.size() == 4u);
        CHECK(cls.local_hot_ids[0] == std::vector<std::int32_t>{0, -1, -1, 1, -1, -1, -1, -1, -1, -1, -1, -1});
        CHECK(cls.local_hot_ids[1] == std::vector<std::int32_t>{-1, -1, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1});
        CHECK(cls.local_hot_ids[2] == std::vector<std::int32_t>{-1, -1, -1, -1, -1, 1, -1, -1, -1, -1, -1, -1});
        CHECK(cls.local_hot_ids[3] == std::vector<std::int32_t>{-1, -1, -1, -1, -1, -1, 2, -1, -1, -1, -1, -1});
        CHECK(cls.hot_picks == 5u);

        CHECK(cls.unique_cold == std::vector<std::int32_t>{5, 6});
        CHECK(cls.cold_rows == std::vector<std::int32_t>{2, 1});
        REQUIRE(cls.cold_entries.size() == 3u);
        CHECK(cls.cold_entries[0] == ColdPickEntry{0, 6, 0.2f});
        CHECK(cls.cold_entries[1] == ColdPickEntry{1, 5, 0.5f});
        CHECK(cls.cold_entries[2] == ColdPickEntry{1, 5, 0.8f});

        // World sizes 1/2/4 work; invalid geometry and out-of-range picks throw.
        CHECK_THROWS_AS((void)amiom::moe::classify_picks(slots, 1, 2, 1, 4, picks, weights), std::invalid_argument);
        CHECK_THROWS_AS((void)amiom::moe::classify_picks(slots, 1, 4, 3, 4, picks, weights), std::invalid_argument);
        std::vector<std::int32_t> bad_picks = picks;
        bad_picks[0] = 99;
        CHECK_THROWS_AS((void)amiom::moe::classify_picks(slots, 1, 2, 3, 4, bad_picks, weights), std::out_of_range);
    }

    TEST_CASE("reduce_f32_ascending is bit-identical under input shuffles and follows ascending expert ID") {
        // These values make F32 accumulation order visible.
        const std::vector<float> a{1.0e20f, 1.0f, -1.0e20f};
        const std::vector<float> b{1.0f, -1.0e20f, 1.0e20f};
        const std::vector<float> c{3.0f, 4.0f, 5.0f};
        std::vector<float> out(3, 0.0f);

        std::vector<F32Contribution> ascending{{1, b}, {2, a}, {5, c}};
        amiom::moe::reduce_f32_ascending(ascending, out);
        const std::vector<float> expected{1.0f + 1.0e20f + 3.0f, -1.0e20f + 1.0f + 4.0f, 1.0e20f + (-1.0e20f) + 5.0f};
        CHECK(out == expected);
        const std::vector<float> first_result = out;

        std::vector<F32Contribution> shuffled{{5, c}, {1, b}, {2, a}};
        std::mt19937 rng(1234);
        for (int i = 0; i < 8; ++i) {
            std::shuffle(shuffled.begin(), shuffled.end(), rng);
            std::fill(out.begin(), out.end(), 0.0f);
            amiom::moe::reduce_f32_ascending(shuffled, out);
            CHECK(out == first_result);
        }

        // A different expert-ID order changes the fold and may change the F32 bits.
        std::vector<F32Contribution> swapped{{5, b}, {2, a}, {1, c}};
        std::fill(out.begin(), out.end(), 0.0f);
        amiom::moe::reduce_f32_ascending(swapped, out);
        const std::vector<float> swapped_expected{
            3.0f + 1.0e20f + 1.0f, 4.0f + 1.0f + (-1.0e20f), 5.0f + (-1.0e20f) + 1.0e20f};
        CHECK(out == swapped_expected);
        CHECK(out != first_result);
    }

    TEST_CASE("HybridColdExpertHook constructor rejects bad config, world size, devices, and null dependencies") {
        const MoeShape shape{1, 4, 2, 32, 32, 10.0f};
        const HybridDispatchConfig base{};
        int dummy_dev = 0;
        const std::array<amiom::Device*, 1> fake{reinterpret_cast<amiom::Device*>(&dummy_dev)};

        HybridDispatchConfig bad = base;
        bad.max_rows = 0;
        CHECK_THROWS_AS(
            (HybridColdExpertHook{std::span<amiom::Device* const>{}, nullptr, nullptr, nullptr, nullptr, shape, bad}),
            std::invalid_argument);

        bad = base;
        bad.decode_max_rows = -1;
        CHECK_THROWS_WITH_AS(
            (HybridColdExpertHook{std::span<amiom::Device* const>{}, nullptr, nullptr, nullptr, nullptr, shape, bad}),
            doctest::Contains("decode_max_rows"),
            std::invalid_argument);

        bad = base;
        bad.decode_staging_slots = 0;
        CHECK_THROWS_AS(
            (HybridColdExpertHook{std::span<amiom::Device* const>{}, nullptr, nullptr, nullptr, nullptr, shape, bad}),
            std::invalid_argument);
        bad = base;
        bad.prefill_stages_per_rank = 1;
        CHECK_THROWS_AS(
            (HybridColdExpertHook{std::span<amiom::Device* const>{}, nullptr, nullptr, nullptr, nullptr, shape, bad}),
            std::invalid_argument);
        bad = base;
        bad.seeds.h2d_4gpu_gbps = -1.0;
        CHECK_THROWS_AS(
            (HybridColdExpertHook{std::span<amiom::Device* const>{}, nullptr, nullptr, nullptr, nullptr, shape, bad}),
            std::invalid_argument);

        const std::array<amiom::Device*, 3> three{nullptr, nullptr, nullptr};
        CHECK_THROWS_AS(
            (HybridColdExpertHook{
                std::span<amiom::Device* const>{three.data(), three.size()},
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                shape,
                base}),
            std::invalid_argument);
        const std::array<amiom::Device*, 1> null_dev{nullptr};
        CHECK_THROWS_AS(
            (HybridColdExpertHook{
                std::span<amiom::Device* const>{null_dev.data(), null_dev.size()},
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                shape,
                base}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (HybridColdExpertHook{
                std::span<amiom::Device* const>{fake.data(), fake.size()},
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                shape,
                base}),
            std::invalid_argument);
        const MoeShape bad_shape{1, 4, 0, 32, 32, 10.0f};
        CHECK_THROWS_AS(
            (HybridColdExpertHook{
                std::span<amiom::Device* const>{fake.data(), fake.size()},
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                bad_shape,
                base}),
            std::invalid_argument);
    }

    TEST_CASE("LayerPlan ring uses observed rows when seen and a saturated Zipf prior when unseen") {
        const CostModelSeeds seeds = CostModelSeeds::gpu4();
        LayerPlan plan(4, 8, seeds);
        CHECK(plan.layers() == 4);
        CHECK(plan.experts() == 8);
        CHECK_FALSE(plan.observed(2));

        const std::vector<std::int32_t> experts{0, 1, 2, 3};
        // Unseen layer 2: saturated Zipf prior for 4 candidates, active_rows=4, picks=2 => 8 total routed rows,
        // clipped per expert to <= 4 and to the expected 8 picks.
        const SplitPlan prior = plan.plan(2, experts, {}, ExpertQuantClass::mxfp4, DispatchMode::hybrid, false, 4, 2);
        REQUIRE(prior.on_gpu.size() == 4u);
        // Deterministic: a second call yields identical assignment.
        const SplitPlan prior_again =
            plan.plan(2, experts, {}, ExpertQuantClass::mxfp4, DispatchMode::hybrid, false, 4, 2);
        CHECK(prior.on_gpu == prior_again.on_gpu);
        CHECK(prior.gpu_rank == prior_again.gpu_rank);

        const std::vector<int> zipf = LayerPlan::zipf_prior_rows(4, 4, 2);
        REQUIRE(zipf.size() == 4u);
        CHECK(zipf[0] >= zipf[1]);
        CHECK(zipf[1] >= zipf[2]);
        CHECK(zipf[2] >= zipf[3]);
        int sum = 0;
        for (const int m : zipf) {
            CHECK(m >= 1);
            CHECK(m <= 4);
            sum += m;
        }
        CHECK(sum == 8);
        CHECK(zipf == LayerPlan::zipf_prior_rows(4, 4, 2));

        // Observe layer 1 rows for experts 0..3: all m=4. Plan without rows must reuse the observed counts
        // and apply the observed CPU service estimate (per-expert base override).
        const std::vector<int> observed_rows{4, 4, 4, 4};
        // CPU/GPU/H2D service times and CPU/H2D queue waits stay in separate filters.
        plan.observe(1, experts, observed_rows, 800.0, 300.0, 200.0, 50.0, 30.0);
        CHECK(plan.observed(1));
        CHECK(plan.cpu_service_filter(1).value() == doctest::Approx(800.0));
        CHECK(plan.gpu_service_filter(1).value() == doctest::Approx(300.0));
        CHECK(plan.h2d_service_filter(1).value() == doctest::Approx(200.0));
        CHECK(plan.queue_predictor(1).value() == doctest::Approx(50.0));
        CHECK(plan.cpu_queue_predictor(1).value() == doctest::Approx(30.0));
        // A CPU queue burst never raises the H2D queue predictor used for H2D saturation.
        plan.observe(1, experts, observed_rows, 800.0, 300.0, 200.0, 0.0, 60.0);
        CHECK(plan.queue_predictor(1).value() == doctest::Approx(50.0));
        CHECK(plan.cpu_queue_predictor(1).value() == doctest::Approx(0.9 * 30.0 + 0.1 * 60.0));
        CHECK(plan.h2d_service_filter(1).value() == doctest::Approx(200.0));

        const SplitPlan from_seen = plan.plan(1, experts, {}, ExpertQuantClass::mxfp4);
        const SplitPlan explicit_rows = plan.plan(1, experts, observed_rows, ExpertQuantClass::mxfp4);
        CHECK(from_seen.on_gpu == explicit_rows.on_gpu);
        CHECK(from_seen.t_cpu_us == doctest::Approx(explicit_rows.t_cpu_us));

        // Explicit current rows override the stored observation.
        const std::vector<int> current_rows{1, 2, 3, 4};
        const SplitPlan current = plan.plan(1, experts, current_rows, ExpertQuantClass::mxfp4);
        CHECK(current.t_cpu_us != doctest::Approx(explicit_rows.t_cpu_us));

        CHECK_THROWS_AS((void)plan.observed(4), std::out_of_range);
        CHECK_THROWS_AS(plan.observe(0, std::vector<int>{1, 2}, 0.0, 0.0, 0.0), std::invalid_argument);
    }

    TEST_CASE("LayerPlan and MinimaxSplitter plan 40 x 384 layers under 100 us/layer") {
        constexpr int kLayers = 40;
        constexpr int kExperts = 384;
        LayerPlan plan(kLayers, kExperts, CostModelSeeds::gpu4());
        std::vector<int> rows(kExperts, 1);
        for (int e = 0; e < kExperts; ++e) {
            rows[static_cast<std::size_t>(e)] = 1 + (e % 4);
        }
        // Plan every expert of each layer (40 layers x 384 experts).
        std::vector<std::int32_t> experts(kExperts);
        std::iota(experts.begin(), experts.end(), 0);

        const auto t0 = std::chrono::steady_clock::now();
        double total_cpu = 0.0;
        double total_gpu = 0.0;
        for (int l = 0; l < kLayers; ++l) {
            const SplitPlan sp = plan.plan(l, experts, rows, ExpertQuantClass::mxfp4, DispatchMode::hybrid);
            REQUIRE(sp.on_gpu.size() == experts.size());
            total_cpu += sp.t_cpu_us;
            total_gpu += sp.t_gpu_us;
        }
        const auto elapsed_us =
            static_cast<double>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()) /
            1000.0;
        const double per_layer_us = elapsed_us / static_cast<double>(kLayers);
        CHECK(total_cpu > 0.0);
        CHECK(total_gpu > 0.0);
        CHECK(per_layer_us < 100.0 * amiom::test::time_scale());
    }
}

namespace {

std::uint64_t xs64(std::uint64_t& state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

std::uint16_t f32_to_fp16_rne_test(float f) {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
    const std::uint16_t sign = static_cast<std::uint16_t>((u >> 16) & 0x8000u);
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    const std::uint32_t mant = (u >> 13) & 0x3FFu;
    if (exp <= 0) {
        return sign;
    }
    if (exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | mant);
}

std::vector<std::byte> make_quant_payload(
    amiom::gguf::Type type, std::size_t k, std::size_t n, std::size_t experts, std::uint64_t seed) {
    const auto tr = amiom::gguf::traits(type);
    const std::size_t total_blocks = (k / tr.block_elems) * n * experts;
    std::vector<std::byte> buf(total_blocks * tr.block_bytes);
    const std::size_t d_off =
        (type == amiom::gguf::Type::Q3_K) ? 108u : ((type == amiom::gguf::Type::Q6_K) ? 208u : 0u);
    for (std::size_t b = 0; b < total_blocks; ++b) {
        std::byte* blk = buf.data() + b * tr.block_bytes;
        for (std::size_t i = 0; i < tr.block_bytes; ++i) {
            blk[i] = static_cast<std::byte>(xs64(seed) & 0xFFu);
        }
        if (type == amiom::gguf::Type::MXFP4) {
            blk[0] = static_cast<std::byte>(117u + (xs64(seed) % 7u));
        } else {
            const std::uint64_t u = xs64(seed);
            const float mag = 0.0003f + static_cast<float>(u & 0xFFu) / 255.0f * 0.0012f;
            const std::uint16_t d16 = f32_to_fp16_rne_test(((u >> 8u) & 1u) != 0u ? -mag : mag);
            std::memcpy(blk + d_off, &d16, sizeof(d16));
        }
    }
    return buf;
}

class FakeHostReads final : public amiom::hostcache::HostReads {
public:
    struct LoggedRead {
        amiom::FileRange range{};
        const std::byte* dst = nullptr;
        std::size_t bytes = 0;
        amiom::reader::Priority priority = amiom::reader::Priority::demand;
        amiom::reader::ByteClass cls = amiom::reader::ByteClass::demand;
        bool ok = true;
    };

    explicit FakeHostReads(std::vector<std::byte> file, bool fail = false) : file_(std::move(file)), fail_(fail) {}

    amiom::reader::Ticket submit(amiom::reader::ReadRequest req) override {
        const amiom::reader::Ticket t = next_.fetch_add(1, std::memory_order_relaxed);
        std::function<void(const amiom::reader::ReadRequest&)> callback;
        bool failed = fail_;
        bool throw_now = false;
        {
            const std::lock_guard lock(mu_);
            const std::size_t index = submit_count_++;
            if (fail_after_.has_value() && index >= *fail_after_) {
                failed = true;
            }
            if (throw_after_.has_value() && index >= *throw_after_) {
                throw_now = true;
            }
            log_.push_back(
                LoggedRead{req.range, req.dst.data(), req.dst.size(), req.priority, req.cls, !failed && !throw_now});
            callback = on_submit_;
        }
        if (throw_now) {
            throw std::runtime_error("FakeHostReads: injected submit failure");
        }
        if (callback) {
            callback(req);
        }
        if (failed) {
            if (req.done) {
                req.done(amiom::reader::ReadResult{t, amiom::reader::ReadResult::Status::failed, 0, 0.1, 0.2, false});
            }
            return t;
        }
        if (req.range.offset > file_.size() || req.range.size > file_.size() - req.range.offset) {
            if (req.done) {
                req.done(amiom::reader::ReadResult{t, amiom::reader::ReadResult::Status::failed, 0, 0.1, 0.2, false});
            }
            return t;
        }
        if (hold_fill_ && req.cls == amiom::reader::ByteClass::fill) {
            {
                const std::lock_guard lock(mu_);
                pending_.push_back(Pending{t, std::move(req)});
            }
            cv_.notify_all();
            return t;
        }
        complete_req(req, t, amiom::reader::ReadResult::Status::done);
        return t;
    }
    void raise(amiom::reader::Ticket t, amiom::reader::Priority p) override {
        if (p != amiom::reader::Priority::demand) {
            return;
        }
        if (raise_delay_us_ > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(raise_delay_us_));
        }
        if (complete_all_on_raise_) {
            std::vector<Pending> batch;
            {
                const std::lock_guard lock(mu_);
                batch.swap(pending_);
            }
            for (Pending& item : batch) {
                complete_req(item.req, item.ticket, amiom::reader::ReadResult::Status::done);
            }
            return;
        }
        std::optional<Pending> match;
        {
            const std::lock_guard lock(mu_);
            for (auto it = pending_.begin(); it != pending_.end(); ++it) {
                if (it->ticket == t) {
                    match = std::move(*it);
                    pending_.erase(it);
                    break;
                }
            }
        }
        if (match.has_value()) {
            complete_req(match->req, match->ticket, amiom::reader::ReadResult::Status::done);
        }
    }
    bool cancel(amiom::reader::Ticket t) override {
        std::optional<Pending> match;
        {
            const std::lock_guard lock(mu_);
            for (auto it = pending_.begin(); it != pending_.end(); ++it) {
                if (it->ticket == t) {
                    match = std::move(*it);
                    pending_.erase(it);
                    break;
                }
            }
        }
        if (match.has_value()) {
            complete_req(match->req, match->ticket, amiom::reader::ReadResult::Status::cancelled);
            return true;
        }
        return false;
    }
    int lanes(amiom::reader::Pack) const override { return lanes_.load(); }
    void set_lanes(int n) { lanes_.store(n); }
    void set_hold_fill(bool v) { hold_fill_ = v; }
    void set_complete_all_on_raise(bool v) { complete_all_on_raise_ = v; }
    void set_raise_delay_us(int us) { raise_delay_us_ = us; }
    void set_on_submit(std::function<void(const amiom::reader::ReadRequest&)> fn) {
        const std::lock_guard lock(mu_);
        on_submit_ = std::move(fn);
    }
    void set_fail_after(std::optional<std::size_t> n) {
        const std::lock_guard lock(mu_);
        fail_after_ = n;
    }
    void set_throw_after(std::optional<std::size_t> n) {
        const std::lock_guard lock(mu_);
        throw_after_ = n;
    }
    std::vector<LoggedRead> log() const {
        const std::lock_guard lock(mu_);
        return log_;
    }
    void reset_log() {
        const std::lock_guard lock(mu_);
        log_.clear();
        submit_count_ = 0;
    }
    std::size_t pending_count() const {
        const std::lock_guard lock(mu_);
        return pending_.size();
    }
    bool wait_pending(std::size_t n, std::chrono::milliseconds timeout) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, timeout, [&] { return pending_.size() >= n; });
    }
    void release_pending() {
        std::vector<Pending> batch;
        {
            const std::lock_guard lock(mu_);
            batch.swap(pending_);
        }
        for (Pending& item : batch) {
            complete_req(item.req, item.ticket, amiom::reader::ReadResult::Status::done);
        }
    }

private:
    struct Pending {
        amiom::reader::Ticket ticket = 0;
        amiom::reader::ReadRequest req{};
    };

    void complete_req(amiom::reader::ReadRequest& req, amiom::reader::Ticket t, amiom::reader::ReadResult::Status st) {
        const std::uint64_t bytes = st == amiom::reader::ReadResult::Status::done ? req.range.size : 0;
        if (st == amiom::reader::ReadResult::Status::done) {
            std::memcpy(req.dst.data(), file_.data() + req.range.offset, req.range.size);
        }
        if (req.done) {
            req.done(amiom::reader::ReadResult{t, st, bytes, 0.1, 0.2, false});
        }
    }

    std::vector<std::byte> file_;
    bool fail_ = false;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Pending> pending_;
    bool hold_fill_ = false;
    bool complete_all_on_raise_ = false;
    int raise_delay_us_ = 0;
    std::atomic<int> lanes_{1};
    std::atomic<amiom::reader::Ticket> next_{1};
    std::vector<LoggedRead> log_;
    std::function<void(const amiom::reader::ReadRequest&)> on_submit_;
    std::size_t submit_count_ = 0;
    std::optional<std::size_t> fail_after_;
    std::optional<std::size_t> throw_after_;
};

class DummySlotWriter final : public amiom::cache::SlotWriter {
public:
    void wait_free(int, int, std::int32_t) override {}
    void write_h2d(int, int, int, std::int32_t, std::size_t, std::span<const std::byte>) override {}
    void read_d2h(int, int, int, std::int32_t, std::size_t, std::span<std::byte>) override {}
    void record_ready(int, std::uint32_t) override {}
    bool is_ready(int, std::uint32_t) override { return true; }
    void record_free(int, int, std::int32_t) override {}
    void wait_free_loaned(int, int, std::int32_t) override {}
    void write_h2d_loaned(int, int, int, std::int32_t, std::size_t, std::span<const std::byte>) override {}
    void record_free_loaned(int, int, std::int32_t) override {}
    void mark_compute_step_complete(int) override {}
    void wait_ready_on_compute(int, std::uint32_t) override {}
    void wait_ready_on_compute_all(int) override {}
    void drop_ready(int, std::uint32_t) override {}
    void finish() override {}
};

// Records 512 KiB Promotion chunk writes and can hold the first chunk until a pacing gate is active.
class ChunkGateWriter final : public amiom::cache::SlotWriter {
public:
    explicit ChunkGateWriter(bool wait_for_external_gate = false) : wait_for_external_gate_(wait_for_external_gate) {}

    void set_gate(amiom::cache::PromotionPacingGate& gate) {
        const std::lock_guard lock(mu_);
        gate_ = &gate;
    }
    void set_on_first(std::function<void()> fn) {
        const std::lock_guard lock(mu_);
        on_first_ = std::move(fn);
    }
    bool wait_first_started(std::chrono::milliseconds timeout) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, timeout, [&] { return first_started_; });
    }
    bool wait_chunks(std::size_t n, std::chrono::milliseconds timeout) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, timeout, [&] { return chunk_sizes_.size() >= n; });
    }
    std::size_t chunks() {
        const std::lock_guard lock(mu_);
        return chunk_sizes_.size();
    }
    std::vector<std::size_t> chunk_sizes() {
        const std::lock_guard lock(mu_);
        return chunk_sizes_;
    }
    bool saw_gate_active() const { return saw_gate_active_.load(std::memory_order_acquire); }
    bool second_while_active() const { return second_while_active_.load(std::memory_order_acquire); }

    void wait_free(int, int, std::int32_t) override {}
    void write_h2d(int, int, int, std::int32_t, std::size_t, std::span<const std::byte> src) override {
        bool first = false;
        {
            const std::lock_guard lock(mu_);
            first = chunk_sizes_.empty();
            if (first) {
                first_started_ = true;
            }
        }
        cv_.notify_all();
        if (first) {
            if (wait_for_external_gate_) {
                amiom::cache::PromotionPacingGate* gate = nullptr;
                {
                    const std::lock_guard lock(mu_);
                    gate = gate_;
                }
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                while (gate != nullptr && !gate->is_active_fetch_pending() &&
                       std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::yield();
                }
                if (gate != nullptr && gate->is_active_fetch_pending()) {
                    saw_gate_active_.store(true, std::memory_order_release);
                }
            }
            std::function<void()> cb;
            {
                const std::lock_guard lock(mu_);
                cb = on_first_;
            }
            if (cb) {
                cb();
            }
        } else {
            amiom::cache::PromotionPacingGate* gate = nullptr;
            {
                const std::lock_guard lock(mu_);
                gate = gate_;
            }
            if (gate != nullptr && gate->is_active_fetch_pending()) {
                second_while_active_.store(true, std::memory_order_release);
            }
        }
        {
            const std::lock_guard lock(mu_);
            chunk_sizes_.push_back(src.size());
        }
        cv_.notify_all();
    }
    void read_d2h(int, int, int, std::int32_t, std::size_t, std::span<std::byte>) override {}
    void record_ready(int, std::uint32_t) override {}
    bool is_ready(int, std::uint32_t) override { return true; }
    void record_free(int, int, std::int32_t) override {}
    void wait_free_loaned(int, int, std::int32_t) override {}
    void write_h2d_loaned(int, int, int, std::int32_t, std::size_t, std::span<const std::byte>) override {}
    void record_free_loaned(int, int, std::int32_t) override {}
    void mark_compute_step_complete(int) override {}
    void wait_ready_on_compute(int, std::uint32_t) override {}
    void wait_ready_on_compute_all(int) override {}
    void drop_ready(int, std::uint32_t) override {}
    void finish() override {}

private:
    bool wait_for_external_gate_ = false;
    std::mutex mu_;
    std::condition_variable cv_;
    amiom::cache::PromotionPacingGate* gate_ = nullptr;
    std::function<void()> on_first_;
    std::vector<std::size_t> chunk_sizes_;
    bool first_started_ = false;
    std::atomic<bool> saw_gate_active_{false};
    std::atomic<bool> second_while_active_{false};
};

class ReleaseAllPolicy final : public amiom::placement::Policy {
public:
    std::string_view name() const override { return "release_all"; }
    amiom::placement::Placement initial(
        const amiom::placement::Budgets&, const amiom::placement::UsageProfile&) override {
        return {};
    }
    void observe(const amiom::placement::LayerStep&) override {}
    amiom::placement::Decisions tick(const amiom::placement::Tick& tick) override {
        amiom::placement::Decisions d;
        d.release.assign(tick.transients.begin(), tick.transients.end());
        return d;
    }
};

class RecordingPolicy final : public amiom::placement::Policy {
public:
    explicit RecordingPolicy(amiom::placement::Policy& inner) : inner_(inner) {}

    std::string_view name() const override { return inner_.name(); }
    amiom::placement::Placement initial(
        const amiom::placement::Budgets& b, const amiom::placement::UsageProfile& p) override {
        return inner_.initial(b, p);
    }
    void observe(const amiom::placement::LayerStep& step) override {
        has_step = true;
        ++observe_count;
        last_phase = step.phase;
        last_pos = step.pos;
        last_tokens = step.tokens;
        inner_.observe(step);
    }
    bool isolates_prefill(amiom::placement::Phase phase, std::uint64_t pos, std::uint32_t tokens) const override {
        has_isolate_query = true;
        last_isolate_phase = phase;
        last_isolate_pos = pos;
        last_isolate_tokens = tokens;
        last_isolates = inner_.isolates_prefill(phase, pos, tokens);
        return last_isolates;
    }
    amiom::placement::Decisions tick(const amiom::placement::Tick& tick) override {
        ++tick_count;
        last_tick_phase = tick.phase;
        last_tick_tokens = tick.tokens;
        amiom::placement::Decisions d = inner_.tick(tick);
        last_madvise_cold_prefill = d.madvise_cold_prefill;
        return d;
    }
    std::span<const float> heat() const override { return inner_.heat(); }
    void set_loaned_capacity(
        std::span<const std::vector<std::int32_t>> slots, float hysteresis, float min_gain) override {
        inner_.set_loaned_capacity(slots, hysteresis, min_gain);
    }

    bool has_step = false;
    std::uint32_t observe_count = 0;
    std::uint32_t tick_count = 0;
    amiom::placement::Phase last_phase = amiom::placement::Phase::decode;
    std::uint64_t last_pos = 0;
    std::uint32_t last_tokens = 0;
    amiom::placement::Phase last_tick_phase = amiom::placement::Phase::decode;
    std::uint32_t last_tick_tokens = 0;
    bool last_madvise_cold_prefill = false;
    mutable bool has_isolate_query = false;
    mutable amiom::placement::Phase last_isolate_phase = amiom::placement::Phase::decode;
    mutable std::uint64_t last_isolate_pos = 0;
    mutable std::uint32_t last_isolate_tokens = 0;
    mutable bool last_isolates = false;

private:
    amiom::placement::Policy& inner_;
};

std::vector<std::byte> read_file_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    REQUIRE(in);
    const std::streamsize size = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<std::byte> bytes(static_cast<std::size_t>(size));
    if (size > 0) {
        in.read(reinterpret_cast<char*>(bytes.data()), size);
    }
    REQUIRE(in);
    return bytes;
}

std::string fixture_gguf_path(
    amiom::gguf::Type gtype,
    std::size_t dim,
    std::size_t inter,
    int experts,
    std::uint64_t seed,
    const std::vector<std::byte>& gate_bytes,
    const std::vector<std::byte>& up_bytes,
    const std::vector<std::byte>& down_bytes) {
    struct Cache {
        std::mutex mu;
        std::map<
            std::tuple<int, std::size_t, std::size_t, int, std::uint64_t>,
            std::pair<std::unique_ptr<amiom::test::TempDir>, std::string>>
            files;
    };
    static Cache cache;
    const auto key = std::make_tuple(static_cast<int>(gtype), dim, inter, experts, seed);
    const std::lock_guard lock(cache.mu);
    const auto it = cache.files.find(key);
    if (it != cache.files.end()) {
        return it->second.second;
    }
    auto dir = std::make_unique<amiom::test::TempDir>();
    const std::string path = dir->path("quant.gguf");
    amiom::test::GgufWriter writer;
    writer.add_string("general.architecture", "deepseek41");
    writer.add_u32("deepseek41.block_count", 1);
    writer.add_u32("deepseek41.expert_count", static_cast<std::uint32_t>(experts));
    writer.add_u32("deepseek41.embedding_length", static_cast<std::uint32_t>(dim));
    writer.add_u32("deepseek41.expert_feed_forward_length", static_cast<std::uint32_t>(inter));
    writer.add_tensor(
        "blk.0.ffn_gate_exps.weight", gtype, {dim, inter, static_cast<std::uint64_t>(experts)}, gate_bytes);
    writer.add_tensor("blk.0.ffn_up_exps.weight", gtype, {dim, inter, static_cast<std::uint64_t>(experts)}, up_bytes);
    writer.add_tensor(
        "blk.0.ffn_down_exps.weight", gtype, {inter, dim, static_cast<std::uint64_t>(experts)}, down_bytes);
    writer.write(path);
    const auto inserted = cache.files.emplace(key, std::make_pair(std::move(dir), path));
    return inserted.first->second.second;
}

struct TinyHookFixture {
    TinyHookFixture(
        amiom::Device& dev_in,
        amiom::gguf::Type gtype,
        amiom::DataType dt_in,
        std::size_t dim_in,
        std::size_t inter_in,
        int experts_in,
        int top_k_in,
        int active_in,
        int bucket_in,
        std::uint64_t seed = 0x123456789ABCDEF0ULL,
        bool has_free_slot = false,
        amiom::cache::SlotWriter* custom_writer = nullptr,
        int host_slots = 0,
        bool prefetch = true,
        double h2d_saturation_queue_us = 500.0,
        amiom::placement::Policy* policy_override = nullptr,
        bool hot_expert_zero = false,
        std::optional<CostModelSeeds> seeds_override = std::nullopt,
        std::optional<amiom::placement::HostBudget> host_budget = std::nullopt,
        std::function<void()> step_progress = {}) :
        TinyHookFixture(
            std::vector<amiom::Device*>{&dev_in},
            gtype,
            dt_in,
            dim_in,
            inter_in,
            experts_in,
            top_k_in,
            active_in,
            bucket_in,
            seed,
            has_free_slot,
            custom_writer,
            host_slots,
            prefetch,
            h2d_saturation_queue_us,
            policy_override,
            hot_expert_zero,
            seeds_override,
            std::move(host_budget),
            std::move(step_progress)) {}

    TinyHookFixture(
        std::vector<amiom::Device*> devs_in,
        amiom::gguf::Type gtype,
        amiom::DataType dt_in,
        std::size_t dim_in,
        std::size_t inter_in,
        int experts_in,
        int top_k_in,
        int active_in,
        int bucket_in,
        std::uint64_t seed = 0x123456789ABCDEF0ULL,
        bool has_free_slot = false,
        amiom::cache::SlotWriter* custom_writer = nullptr,
        int host_slots = 0,
        bool prefetch = true,
        double h2d_saturation_queue_us = 500.0,
        amiom::placement::Policy* policy_override = nullptr,
        bool hot_expert_zero = false,
        std::optional<CostModelSeeds> seeds_override = std::nullopt,
        std::optional<amiom::placement::HostBudget> host_budget = std::nullopt,
        std::function<void()> step_progress = {}) :
        dev(*devs_in.front()),
        dim(dim_in),
        inter(inter_in),
        experts(experts_in),
        top_k(top_k_in),
        active_rows(active_in),
        bucket_rows(bucket_in) {
        REQUIRE((devs_in.size() == 1u || devs_in.size() == 2u || devs_in.size() == 4u));
        devices = std::move(devs_in);
        world = static_cast<int>(devices.size());
        for (amiom::Device* d : devices) {
            REQUIRE(d != nullptr);
        }
        gate_bytes = make_quant_payload(gtype, dim, inter, static_cast<std::size_t>(experts), seed * 3u + 1u);
        up_bytes = make_quant_payload(gtype, dim, inter, static_cast<std::size_t>(experts), seed * 3u + 2u);
        down_bytes = make_quant_payload(gtype, inter, dim, static_cast<std::size_t>(experts), seed * 3u + 3u);

        const std::string path = fixture_gguf_path(gtype, dim, inter, experts, seed, gate_bytes, up_bytes, down_bytes);

        gguf = std::make_unique<amiom::GgufSet>(path);
        shape = MoeShape{1, experts, top_k, static_cast<int>(dim), static_cast<int>(inter), 10.0f};
        form = amiom::host::make_host_form(*gguf, shape, true);
        file_bytes = read_file_bytes(path);

        fmt.matrix_dtypes = {dt_in, dt_in, dt_in};
        slice_bytes = {
            gate_bytes.size() / static_cast<std::size_t>(experts),
            up_bytes.size() / static_cast<std::size_t>(experts),
            down_bytes.size() / static_cast<std::size_t>(experts)};
        fmt.matrix_slice_bytes = slice_bytes;
        slot_bytes = form->slot_bytes(0, 0);

        records.reserve(static_cast<std::size_t>(experts));
        for (int e = 0; e < experts; ++e) {
            records.push_back(form->locate_slices(0, e));
        }
        if (host_budget.has_value()) {
            budget = *host_budget;
            budget.copies_feed_promotions = true;
            REQUIRE(budget.record_class.size() == static_cast<std::size_t>(experts));
            budget.bytes = 0;
            for (const amiom::placement::HostClass& cls : budget.classes) {
                budget.bytes += cls.slot_bytes * static_cast<std::uint64_t>(cls.slots);
            }
        } else {
            const std::uint32_t slots = static_cast<std::uint32_t>(host_slots > 0 ? host_slots : experts + 1);
            budget.copies_feed_promotions = true;
            budget.classes = {amiom::placement::HostClass{slot_bytes, slots, 1u}};
            budget.bytes = slot_bytes * static_cast<std::uint64_t>(slots);
            budget.record_class.assign(static_cast<std::size_t>(experts), 0);
        }

        reads = std::make_unique<FakeHostReads>(file_bytes);
        amiom::hostcache::HostCacheConfig hcfg{};
        hcfg.layers = 1;
        hcfg.experts = static_cast<std::uint16_t>(experts);
        hcfg.register_with_hip = true;
        hcfg.touch_threads = 1;
        host_cache = std::make_unique<amiom::hostcache::HostCache>(budget, records, *reads, hcfg);

        if (prefetch) {
            amiom::placement::Decisions pre{};
            for (int e = 0; e < experts; ++e) {
                pre.prefetch.push_back(
                    amiom::placement::Prefetch{
                        amiom::placement::kFirstPrefetchId + static_cast<std::uint32_t>(e),
                        0,
                        static_cast<amiom::placement::Expert>(e)});
            }
            host_cache->apply(pre);
            auto load_results = host_cache->commit_loads();
            REQUIRE(load_results.size() == static_cast<std::size_t>(experts));
            for (const auto& r : load_results) {
                REQUIRE(r.status == amiom::placement::Result::Status::done);
            }
        }

        table.world_size = world;
        table.num_layers = 1;
        table.num_experts = experts;
        table.layer_formats = {fmt};
        table.map.assign(static_cast<std::size_t>(experts), amiom::model::ExpertSlot{-1, -1});
        table.pools.resize(static_cast<std::size_t>(world));
        for (int r = 0; r < world; ++r) {
            table.pools[static_cast<std::size_t>(r)].resize(1);
            if (has_free_slot) {
                table.pools[static_cast<std::size_t>(r)][0].expert_ids.assign(1, -1);
            }
        }
        if (hot_expert_zero) {
            table.map[0] = amiom::model::ExpertSlot{0, 0};
            table.pools[0][0].expert_ids.assign(2, -1);
            table.pools[0][0].expert_ids[0] = 0;
        }
        amiom::cache::SlotWriter* const slot_writer_ptr = custom_writer != nullptr ? custom_writer : &slot_writer;
        const amiom::cache::ExpertCacheConfig cache_cfg{};
        expert_cache = std::make_unique<amiom::cache::ExpertCache>(
            table, *slot_writer_ptr, host_cache.get(), nullptr, gate, cache_cfg);

        cfg.max_rows = bucket_rows;
        cfg.worker_threads = 2;
        cfg.decode_staging_slots = 2;
        cfg.prefill_stages_per_rank = 2;
        cfg.h2d_saturation_queue_us = h2d_saturation_queue_us;
        if (seeds_override.has_value()) {
            cfg.seeds = *seeds_override;
        }
        cfg.step_progress = std::move(step_progress);
        amiom::placement::Policy* active_policy = policy_override != nullptr ? policy_override : &policy;
        hook = std::make_unique<HybridColdExpertHook>(
            std::span<amiom::Device* const>{devices.data(), devices.size()},
            form.get(),
            host_cache.get(),
            expert_cache.get(),
            active_policy,
            shape,
            cfg);

        x_host.resize(static_cast<std::size_t>(bucket_rows) * dim);
        for (std::size_t i = 0; i < x_host.size(); ++i) {
            // Values in {0, +0.5, -0.5} quantize exactly in BF16, GPU MXFP4 FP8 E8M0/32, and host q8_K.
            const float v = (i % 5u) == 0u ? 0.0f : (((i / 5u) & 1u) != 0u ? 0.5f : -0.5f);
            x_host[i] = amiom::BFloat16::from_float_rne(v).bits;
        }
        x_devs.clear();
        x_devs.reserve(static_cast<std::size_t>(world));
        for (int r = 0; r < world; ++r) {
            x_devs.push_back(
                amiom::Tensor::from_vector<std::uint16_t>(
                    x_host,
                    amiom::Shape{static_cast<std::size_t>(bucket_rows), dim},
                    amiom::DataType::BF16,
                    *devices[static_cast<std::size_t>(r)]));
        }
        x_dev = x_devs[0];
        local_hot.assign(static_cast<std::size_t>(bucket_rows) * static_cast<std::size_t>(top_k), 99);
    }

    std::vector<std::int32_t> default_picks() const {
        std::vector<std::int32_t> picks(static_cast<std::size_t>(bucket_rows) * top_k, 0);
        // Live rows pick each expert once (m = 1) so MXFP4 hybrid splits CPU and GPU.
        int live = active_rows * top_k;
        for (int idx = 0; idx < live; ++idx) {
            picks[static_cast<std::size_t>(idx)] = idx % experts;
        }
        // Pad rows carry stale picks that must be masked.
        for (std::size_t idx = static_cast<std::size_t>(live); idx < picks.size(); ++idx) {
            picks[idx] = (static_cast<int>(idx) + 2) % experts;
        }
        return picks;
    }

    std::vector<float> default_weights() const {
        std::vector<float> w(static_cast<std::size_t>(bucket_rows) * top_k, 0.25f);
        for (std::size_t i = 0; i < w.size(); ++i) {
            w[i] = 0.2f + 0.05f * static_cast<float>(i % 5);
        }
        return w;
    }

    std::vector<amiom::Tensor> dispatch_per_rank(
        amiom::moe::DispatchMode mode,
        const std::vector<std::int32_t>& picks,
        const std::vector<float>& weights,
        bool deterministic = false,
        amiom::placement::Phase phase = amiom::placement::Phase::decode,
        int prompt_tokens = -1,
        bool poison_outputs = false) {
        hook->set_mode(mode);
        hook->reset_telemetry();
        const amiom::Shape out_shape{static_cast<std::size_t>(bucket_rows), dim};
        std::vector<amiom::Tensor> outs;
        outs.reserve(static_cast<std::size_t>(world));
        for (int r = 0; r < world; ++r) {
            amiom::Device& devr = *devices[static_cast<std::size_t>(r)];
            if (poison_outputs) {
                std::vector<std::uint16_t> bits(static_cast<std::size_t>(bucket_rows) * dim, 0x3F80u);
                outs.push_back(amiom::Tensor::from_vector<std::uint16_t>(bits, out_shape, amiom::DataType::BF16, devr));
            } else {
                outs.push_back(amiom::zeros(out_shape, amiom::DataType::BF16, devr));
            }
        }
        std::vector<std::vector<std::int32_t>> hots(static_cast<std::size_t>(world));
        std::vector<std::span<std::int32_t>> hot_spans(static_cast<std::size_t>(world));
        for (int r = 0; r < world; ++r) {
            hots[static_cast<std::size_t>(r)].assign(
                static_cast<std::size_t>(bucket_rows) * static_cast<std::size_t>(top_k), 99);
            hot_spans[static_cast<std::size_t>(r)] = std::span<std::int32_t>{hots[static_cast<std::size_t>(r)]};
        }
        std::vector<amiom::Tensor> xs = x_devs;
        const int prompt =
            prompt_tokens >= 0 ? prompt_tokens : (phase == amiom::placement::Phase::prefill ? active_rows : 0);
        amiom::model::ColdExpertDispatchArgs args{};
        args.layer = 0;
        args.active_rows = active_rows;
        args.bucket_rows = bucket_rows;
        args.top_k = top_k;
        args.picks_host = picks;
        args.weights_host = weights;
        args.ffn_x_device = &xs[0];
        args.local_hot_ids_host_out = std::span<std::span<std::int32_t>>{hot_spans.data(), hot_spans.size()};
        args.cold_out_rank0 = &outs[0];
        args.compute_stream_rank0 = &devices[0]->compute_stream();
        args.ffn_x_per_rank = std::span<const amiom::Tensor>{xs.data(), xs.size()};
        args.cold_out_per_rank = std::span<amiom::Tensor>{outs.data(), outs.size()};
        args.phase = phase;
        args.prompt_tokens = prompt;
        args.deterministic_reduce = deterministic;
        hook->dispatch(args);
        for (int r = 0; r < world; ++r) {
            devices[static_cast<std::size_t>(r)]->compute_stream().synchronize();
        }
        local_hot = hots[0];
        return outs;
    }

    amiom::Tensor dispatch_mode(
        amiom::moe::DispatchMode mode,
        const std::vector<std::int32_t>& picks,
        const std::vector<float>& weights,
        bool deterministic = false,
        amiom::placement::Phase phase = amiom::placement::Phase::decode,
        int prompt_tokens = -1) {
        return dispatch_per_rank(mode, picks, weights, deterministic, phase, prompt_tokens)[0];
    }

    // Queues one or more long-running device memsets on transfer_stream() to create real H2D queue saturation.
    void preload_transfer_stream(std::size_t bytes = 512ull << 20, int repeats = 1) {
        transfer_preload = amiom::create_device_tensor(amiom::Shape{bytes}, amiom::DataType::U8, dev);
        amiom::detail::ScopedDevice guard(dev.ordinal());
        for (int i = 0; i < repeats; ++i) {
            AMIOM_HIP_CHECK(hipMemsetAsync(transfer_preload.data(), 0, bytes, dev.transfer_stream().raw()));
        }
    }

    amiom::Tensor reference_output(const std::vector<std::int32_t>& picks, const std::vector<float>& weights) const {
        amiom::Tensor w1 = amiom::Tensor::from_vector<std::byte>(
            gate_bytes, amiom::Shape{static_cast<std::size_t>(experts), inter, dim}, fmt.matrix_dtypes[0], dev);
        amiom::Tensor w3 = amiom::Tensor::from_vector<std::byte>(
            up_bytes, amiom::Shape{static_cast<std::size_t>(experts), inter, dim}, fmt.matrix_dtypes[1], dev);
        amiom::Tensor w2 = amiom::Tensor::from_vector<std::byte>(
            down_bytes, amiom::Shape{static_cast<std::size_t>(experts), dim, inter}, fmt.matrix_dtypes[2], dev);
        amiom::Tensor picks_dev = amiom::Tensor::from_vector<std::int32_t>(
            picks,
            amiom::Shape{static_cast<std::size_t>(bucket_rows), static_cast<std::size_t>(top_k)},
            amiom::DataType::I32,
            dev);
        amiom::Tensor weights_dev = amiom::Tensor::from_vector<float>(
            weights,
            amiom::Shape{static_cast<std::size_t>(bucket_rows), static_cast<std::size_t>(top_k)},
            amiom::DataType::F32,
            dev);
        const std::array<std::int32_t, 1> act{active_rows};
        amiom::Tensor active_dev =
            amiom::Tensor::from_vector<std::int32_t>(act, amiom::Shape{1}, amiom::DataType::I32, dev);
        const bool all_mx = fmt.matrix_dtypes[0] == amiom::DataType::MXFP4 &&
                            fmt.matrix_dtypes[1] == amiom::DataType::MXFP4 &&
                            fmt.matrix_dtypes[2] == amiom::DataType::MXFP4;
        amiom::Tensor out = all_mx ? amiom::ops::moe_mxfp4(
                                         x_dev,
                                         w1,
                                         w3,
                                         w2,
                                         picks_dev,
                                         weights_dev,
                                         {.swiglu_limit = shape.swiglu_limit,
                                          .num_experts = static_cast<std::size_t>(experts),
                                          .active_tokens = &active_dev})
                                   : amiom::ops::moe_ggml(
                                         x_dev,
                                         w1,
                                         w3,
                                         w2,
                                         picks_dev,
                                         weights_dev,
                                         {.swiglu_limit = shape.swiglu_limit,
                                          .num_experts = static_cast<std::size_t>(experts),
                                          .active_tokens = &active_dev});
        dev.compute_stream().synchronize();
        return out;
    }

    void attach_loaned_experts(int count) {
        const std::array<amiom::Shape, 3> per_expert = {
            amiom::Shape{inter, dim}, amiom::Shape{inter, dim}, amiom::Shape{dim, inter}};
        const std::size_t bytes = amiom::cache::LoanedSlotPool::required_bytes(count, fmt, per_expert);
        loan_backing = amiom::DeviceBuffer::allocate(dev, bytes);
        auto& pool = expert_cache->loaned_pool();
        pool.attach(0, 0, loan_backing, 0u, count, fmt, per_expert);
        auto tensors = pool.pool_tensors(0, 0);
        REQUIRE(tensors.has_value());
        if (!(tensors)) {
            std::abort();
        }
        amiom::Stream& xfer = dev.transfer_stream();
        for (int e = 0; e < count; ++e) {
            const std::size_t off0 = static_cast<std::size_t>(e) * slice_bytes[0];
            const std::size_t off1 = static_cast<std::size_t>(e) * slice_bytes[1];
            const std::size_t off2 = static_cast<std::size_t>(e) * slice_bytes[2];
            amiom::Tensor w1_u8 = tensors->w1.view(off0, amiom::Shape{slice_bytes[0]}, amiom::DataType::U8);
            amiom::Tensor w3_u8 = tensors->w3.view(off1, amiom::Shape{slice_bytes[1]}, amiom::DataType::U8);
            amiom::Tensor w2_u8 = tensors->w2.view(off2, amiom::Shape{slice_bytes[2]}, amiom::DataType::U8);
            amiom::copy_to_device(
                xfer, std::span<const std::byte>{gate_bytes.data() + off0, slice_bytes[0]}, w1_u8, 0u);
            amiom::copy_to_device(xfer, std::span<const std::byte>{up_bytes.data() + off1, slice_bytes[1]}, w3_u8, 0u);
            amiom::copy_to_device(
                xfer, std::span<const std::byte>{down_bytes.data() + off2, slice_bytes[2]}, w2_u8, 0u);
            pool.assign(0, 0, e, e);
        }
        xfer.synchronize();
    }

    void check_parity(const amiom::Tensor& got, const amiom::Tensor& ref, bool strict = true) const {
        const std::vector<std::uint16_t> g = got.to_vector<std::uint16_t>();
        const std::vector<std::uint16_t> r = ref.to_vector<std::uint16_t>();
        REQUIRE(g.size() == r.size());
        float max_abs = 0.0f;
        float max_val = 0.0f;
        float max_got = 0.0f;
        double num = 0.0;
        double den = 0.0;
        float first_got = 0.0f;
        float first_ref = 0.0f;
        bool have_first = false;
        for (int row = 0; row < active_rows; ++row) {
            for (std::size_t col = 0; col < dim; ++col) {
                const std::size_t idx = static_cast<std::size_t>(row) * dim + col;
                const float gv = amiom::BFloat16{g[idx]}.to_float();
                const float rv = amiom::BFloat16{r[idx]}.to_float();
                REQUIRE(std::isfinite(gv));
                REQUIRE(std::isfinite(rv));
                if (!have_first && std::fabs(rv) > 1e-6f) {
                    have_first = true;
                    first_got = gv;
                    first_ref = rv;
                }
                const float diff = std::fabs(gv - rv);
                max_abs = std::max(max_abs, diff);
                max_val = std::max(max_val, std::fabs(rv));
                max_got = std::max(max_got, std::fabs(gv));
                num += static_cast<double>(diff) * diff;
                den += static_cast<double>(rv) * rv;
            }
        }
        const double rel_l2 = std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
        INFO(
            "max_abs=" << max_abs << " rel_l2=" << rel_l2 << " max_val=" << max_val << " max_got=" << max_got
                       << " first_got=" << first_got << " first_ref=" << first_ref);
        CHECK(max_val > 1e-3f);
        if (strict) {
            CHECK(max_abs <= 1e-2f);
            CHECK(rel_l2 <= 1e-3);
        } else {
            // CPU HostForm MXFP4 uses BF16 activations while GPU OP-MOE-MXFP4 quantizes activations (and
            // the intermediate SwiGLU h) to FP8 E8M0/32; host q8_K vs GPU BF16 h differs similarly for GGML
            // quants. Keeps a gross-error bound for the CPU path while GPU paths stay within the strict bound.
            CHECK(max_abs <= 5e-2f * std::max(1.0f, max_val));
            CHECK(rel_l2 <= 5e-2);
        }
    }

    void check_collated_parity(
        const std::vector<amiom::Tensor>& outs,
        const amiom::Tensor& ref,
        bool strict = true,
        bool distributed = false) const {
        REQUIRE(outs.size() == static_cast<std::size_t>(world));
        const std::vector<std::uint16_t> r = ref.to_vector<std::uint16_t>();
        std::vector<float> got(r.size(), 0.0f);
        for (const amiom::Tensor& out : outs) {
            const std::vector<std::uint16_t> bits = out.to_vector<std::uint16_t>();
            REQUIRE(bits.size() == r.size());
            for (std::size_t i = 0; i < bits.size(); ++i) {
                got[i] += amiom::BFloat16{bits[i]}.to_float();
            }
        }
        float max_abs = 0.0f;
        float max_val = 0.0f;
        double num = 0.0;
        double den = 0.0;
        for (int row = 0; row < active_rows; ++row) {
            for (std::size_t col = 0; col < dim; ++col) {
                const std::size_t idx = static_cast<std::size_t>(row) * dim + col;
                const float gv = got[idx];
                const float rv = amiom::BFloat16{r[idx]}.to_float();
                REQUIRE(std::isfinite(gv));
                REQUIRE(std::isfinite(rv));
                const float diff = std::fabs(gv - rv);
                max_abs = std::max(max_abs, diff);
                max_val = std::max(max_val, std::fabs(rv));
                num += static_cast<double>(diff) * diff;
                den += static_cast<double>(rv) * rv;
            }
        }
        const double rel_l2 = std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
        INFO("collated max_abs=" << max_abs << " rel_l2=" << rel_l2 << " max_val=" << max_val);
        CHECK(max_val > 1e-3f);
        if (strict && distributed) {
            // Distributed multi-rank cold sums cast each rank's F32 accumulator to BF16 before summing.
            CHECK(max_abs <= 2e-2f);
            CHECK(rel_l2 <= 1e-2);
        } else if (strict) {
            CHECK(max_abs <= 1e-2f);
            CHECK(rel_l2 <= 1e-3);
        } else {
            CHECK(max_abs <= 5e-2f * std::max(1.0f, max_val));
            CHECK(rel_l2 <= 5e-2);
        }
    }

    // Exact F32 per-expert contribution for reference folds of deterministic_reduce.
    std::vector<float> contribution_f32_gpu(
        int expert, const std::vector<std::int32_t>& picks, const std::vector<float>& weights) const {
        const std::size_t R = static_cast<std::size_t>(bucket_rows);
        const std::size_t total = R * static_cast<std::size_t>(top_k);
        const std::size_t byte_off0 = static_cast<std::size_t>(expert) * slice_bytes[0];
        const std::size_t byte_off1 = static_cast<std::size_t>(expert) * slice_bytes[1];
        const std::size_t byte_off2 = static_cast<std::size_t>(expert) * slice_bytes[2];
        amiom::Tensor w1 = amiom::Tensor::from_vector<std::byte>(
            std::span<const std::byte>{gate_bytes.data() + byte_off0, slice_bytes[0]},
            amiom::Shape{1u, inter, dim},
            fmt.matrix_dtypes[0],
            dev);
        amiom::Tensor w3 = amiom::Tensor::from_vector<std::byte>(
            std::span<const std::byte>{up_bytes.data() + byte_off1, slice_bytes[1]},
            amiom::Shape{1u, inter, dim},
            fmt.matrix_dtypes[1],
            dev);
        amiom::Tensor w2 = amiom::Tensor::from_vector<std::byte>(
            std::span<const std::byte>{down_bytes.data() + byte_off2, slice_bytes[2]},
            amiom::Shape{1u, dim, inter},
            fmt.matrix_dtypes[2],
            dev);
        std::vector<std::int32_t> mask(total, -1);
        std::vector<float> masked_weights(total, 0.0f);
        for (std::size_t idx = 0; idx < total; ++idx) {
            if (static_cast<std::size_t>(idx) < static_cast<std::size_t>(active_rows) * top_k && picks[idx] == expert) {
                mask[idx] = 0;
                masked_weights[idx] = weights[idx];
            }
        }
        amiom::Tensor picks_dev = amiom::Tensor::from_vector<std::int32_t>(
            mask, amiom::Shape{R, static_cast<std::size_t>(top_k)}, amiom::DataType::I32, dev);
        amiom::Tensor weights_dev = amiom::Tensor::from_vector<float>(
            masked_weights, amiom::Shape{R, static_cast<std::size_t>(top_k)}, amiom::DataType::F32, dev);
        const bool all_mx = fmt.matrix_dtypes[0] == amiom::DataType::MXFP4 &&
                            fmt.matrix_dtypes[1] == amiom::DataType::MXFP4 &&
                            fmt.matrix_dtypes[2] == amiom::DataType::MXFP4;
        const std::size_t ws_bytes =
            all_mx ? amiom::ops::moe_mxfp4_workspace_bytes(R, static_cast<std::size_t>(top_k), dim, inter, 1u)
                   : amiom::ops::moe_ggml_workspace_bytes(
                         fmt.matrix_dtypes[0],
                         fmt.matrix_dtypes[1],
                         fmt.matrix_dtypes[2],
                         R,
                         static_cast<std::size_t>(top_k),
                         dim,
                         inter,
                         1u);
        amiom::Tensor scratch =
            amiom::create_device_tensor(amiom::Shape{std::max<std::size_t>(ws_bytes, 1u)}, amiom::DataType::U8, dev);
        amiom::Tensor out = amiom::create_device_tensor(amiom::Shape{R, dim}, amiom::DataType::F32, dev);
        amiom::Stream& comp = dev.compute_stream();
        if (all_mx) {
            amiom::ops::moe_mxfp4(
                x_dev,
                w1,
                w3,
                w2,
                picks_dev,
                weights_dev,
                out,
                scratch,
                amiom::ops::MoeMxfp4Params{
                    .swiglu_limit = shape.swiglu_limit, .num_experts = 1u, .active_tokens = nullptr},
                &comp);
        } else {
            amiom::ops::moe_ggml(
                x_dev,
                w1,
                w3,
                w2,
                picks_dev,
                weights_dev,
                out,
                scratch,
                amiom::ops::MoeGgmlParams{
                    .swiglu_limit = shape.swiglu_limit, .num_experts = 1u, .active_tokens = nullptr},
                &comp);
        }
        comp.synchronize();
        return out.to_vector<float>();
    }

    std::vector<float> contribution_f32_cpu(
        int expert, const std::vector<std::int32_t>& picks, const std::vector<float>& weights) const {
        const std::size_t R = static_cast<std::size_t>(bucket_rows);
        const auto slot = host_cache->find(0, expert);
        REQUIRE(slot.has_value());
        if (!(slot)) {
            std::abort();
        }
        std::vector<float> xf(static_cast<std::size_t>(R) * dim);
        for (std::size_t i = 0; i < xf.size(); ++i) {
            xf[i] = amiom::BFloat16{x_host[i]}.to_float();
        }
        std::vector<amiom::host::ColdPick> cpicks;
        const std::size_t live = static_cast<std::size_t>(active_rows) * top_k;
        for (std::size_t idx = 0; idx < live; ++idx) {
            if (picks[idx] != expert) {
                continue;
            }
            cpicks.push_back(
                amiom::host::ColdPick{
                    .row = static_cast<std::int32_t>(idx / static_cast<std::size_t>(top_k)),
                    .expert = expert,
                    .weight = weights[idx],
                    .group = 0,
                    .record = slot->data,
                    .landed = &host_cache->landed(*slot),
                });
        }
        std::vector<float> y(static_cast<std::size_t>(R) * dim, 0.0f);
        std::vector<int> cpus = amiom::host::ccx_spread_cpus(0);
        REQUIRE(!cpus.empty());
        cpus.resize(1);
        amiom::host::ThreadPool pool(amiom::host::ThreadPoolOptions{.cpus = cpus, .spin_us = 0});
        auto kernel = form->make_kernel(pool, bucket_rows);
        kernel->start(
            0,
            std::span<const float>{xf.data(), xf.size()},
            bucket_rows,
            std::span<const amiom::host::ColdPick>{cpicks.data(), cpicks.size()},
            std::span<float>{y.data(), y.size()},
            0,
            amiom::host::WaveReads{},
            /*gpu_decode_math=*/true);
        (void)kernel->wait();
        return y;
    }

    amiom::Device& dev;
    std::size_t dim;
    std::size_t inter;
    int experts;
    int top_k;
    int active_rows;
    int bucket_rows;
    amiom::test::TempDir tmp;
    std::vector<amiom::Device*> devices;
    int world = 1;
    std::vector<std::byte> gate_bytes;
    std::vector<std::byte> up_bytes;
    std::vector<std::byte> down_bytes;
    std::unique_ptr<amiom::GgufSet> gguf;
    MoeShape shape{};
    std::unique_ptr<amiom::host::HostForm> form;
    std::vector<std::byte> file_bytes;
    amiom::model::LayerExpertFormat fmt{};
    std::array<std::size_t, 3> slice_bytes{};
    std::uint64_t slot_bytes = 0;
    std::vector<std::array<amiom::FileRange, 3>> records;
    amiom::placement::HostBudget budget{};
    std::unique_ptr<FakeHostReads> reads;
    std::unique_ptr<amiom::hostcache::HostCache> host_cache;
    amiom::model::ExpertSlotTable table;
    DummySlotWriter slot_writer;
    amiom::cache::PromotionPacingGate gate;
    std::unique_ptr<amiom::cache::ExpertCache> expert_cache;
    ReleaseAllPolicy policy;
    HybridDispatchConfig cfg{};
    std::unique_ptr<HybridColdExpertHook> hook;
    std::vector<std::uint16_t> x_host;
    std::vector<amiom::Tensor> x_devs;
    amiom::Tensor x_dev;
    amiom::Tensor transfer_preload;
    std::vector<std::int32_t> local_hot;
    std::shared_ptr<amiom::DeviceBuffer> loan_backing;
};

struct LivePolicySetup {
    LivePolicySetup(int experts_in, int top_k_in, int bypass_tokens = 48) {
        amiom::test::placement::ProfileFile pf;
        pf.layers = 1;
        pf.experts = static_cast<std::uint32_t>(experts_in);
        pf.k = static_cast<std::uint32_t>(top_k_in);
        pf.counts.assign(static_cast<std::size_t>(experts_in), 1);
        const std::filesystem::path path = tmp.path("live.usage-profile");
        amiom::test::placement::write_file(path, pf.bytes());
        profile.emplace(
            amiom::placement::UsageProfile::load(
                {.shipped = path, .learned = path.string() + ".learned", .read_only = true, .shipped_only = true}));
        amiom::placement::HysteresisConfig hcfg;
        hcfg.short_prompt_bypass_tokens = bypass_tokens;
        policy = std::make_unique<amiom::placement::HysteresisPolicy>(
            amiom::placement::StrataConfig{}, amiom::placement::TieredConfig{}, hcfg);
        amiom::placement::Budgets budgets{};
        budgets.layers = 1;
        budgets.experts = static_cast<std::uint16_t>(experts_in);
        budgets.picks = static_cast<std::uint16_t>(top_k_in);
        budgets.cards.push_back({static_cast<std::uint64_t>(experts_in) * 4096u, std::vector<std::uint64_t>{4096u}});
        (void)policy->initial(budgets, *profile);
    }

    amiom::test::TempDir tmp;
    std::optional<amiom::placement::UsageProfile> profile;
    std::unique_ptr<amiom::placement::HysteresisPolicy> policy;
};

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("HybridColdExpertHook parity across MXFP4 and all 7 UD-IQ3_XXS quants") {
        amiom::Device dev(0);
        struct QuantCase {
            amiom::gguf::Type type;
            amiom::DataType dt;
            const char* name;
        };
        const std::array<QuantCase, 7> cases{{
            {amiom::gguf::Type::MXFP4, amiom::DataType::MXFP4, "MXFP4"},
            {amiom::gguf::Type::IQ3_XXS, amiom::DataType::IQ3_XXS, "IQ3_XXS"},
            {amiom::gguf::Type::Q3_K, amiom::DataType::Q3_K, "Q3_K"},
            {amiom::gguf::Type::IQ2_S, amiom::DataType::IQ2_S, "IQ2_S"},
            {amiom::gguf::Type::IQ2_XXS, amiom::DataType::IQ2_XXS, "IQ2_XXS"},
            {amiom::gguf::Type::IQ2_XS, amiom::DataType::IQ2_XS, "IQ2_XS"},
            {amiom::gguf::Type::IQ3_S, amiom::DataType::IQ3_S, "IQ3_S"},
        }};
        for (const QuantCase& qc : cases) {
            INFO("quant=" << qc.name);
            // 16 active rows x top_k 2 route each of the 4 experts m = 8 times (forced GPU in hybrid), so hybrid
            // and all_pcie are pure-GPU paths checked against the GPU-only reference within the strict bound.
            TinyHookFixture fx(dev, qc.type, qc.dt, 256, 256, 4, 2, 16, 16);
            const std::vector<std::int32_t> picks = fx.default_picks();
            const std::vector<float> weights = fx.default_weights();
            const amiom::Tensor ref = fx.reference_output(picks, weights);
            const std::uint64_t live =
                static_cast<std::uint64_t>(fx.active_rows) * static_cast<std::uint64_t>(fx.top_k);
            const std::uint64_t slice_sum = fx.slice_bytes[0] + fx.slice_bytes[1] + fx.slice_bytes[2];

            for (const DispatchMode mode : {DispatchMode::hybrid, DispatchMode::all_cpu, DispatchMode::all_pcie}) {
                INFO("mode=" << static_cast<int>(mode));
                const amiom::Tensor out = fx.dispatch_mode(mode, picks, weights);
                fx.check_parity(out, ref, mode != DispatchMode::all_cpu);
                for (const std::int32_t id : fx.local_hot) {
                    CHECK(id == -1);
                }
                const auto& t = fx.hook->telemetry();
                CHECK(t.hot_picks == 0u);
                CHECK(t.loaned_picks == 0u);
                CHECK(t.offline_picks == 0u);
                CHECK(t.ssd_expert_bytes == 0u);
                CHECK(t.h2d_promo_bytes == 0u);
                CHECK(t.d2h_demote_bytes == 0u);
                if (mode == DispatchMode::all_cpu) {
                    CHECK(t.host_cpu_picks == live);
                    CHECK(t.host_pcie_picks == 0u);
                    CHECK(t.h2d_fetch_bytes == 0u);
                } else if (mode == DispatchMode::all_pcie) {
                    CHECK(t.host_cpu_picks == 0u);
                    CHECK(t.host_pcie_picks == live);
                    CHECK(t.h2d_fetch_bytes == static_cast<std::uint64_t>(fx.experts) * slice_sum);
                } else {
                    // m = 8 per expert: hybrid is 100% GPU for every quant class.
                    CHECK(t.host_cpu_picks == 0u);
                    CHECK(t.host_pcie_picks == live);
                }
                fx.hook->end_step();
            }

            // deterministic_reduce computes per-expert F32 contributions and matches within BF16 tolerance.
            const amiom::Tensor det = fx.dispatch_mode(DispatchMode::hybrid, picks, weights, true);
            fx.check_parity(det, ref, true);
            const amiom::Tensor det_again = fx.dispatch_mode(DispatchMode::hybrid, picks, weights, true);
            CHECK(det.to_vector<std::uint16_t>() == det_again.to_vector<std::uint16_t>());
            fx.hook->end_step();
        }
    }

    TEST_CASE("deterministic PCIe dispatch rounds once across execution ranks") {
        amiom::Device first(0), second(0);
        TinyHookFixture fx(
            {&first, &second}, amiom::gguf::Type::IQ3_XXS, amiom::DataType::IQ3_XXS, 256, 256, 4, 4, 1, 2);
        auto picks = fx.default_picks();
        std::reverse(picks.begin(), picks.begin() + 4);
        const auto weights = fx.default_weights();
        std::vector<float> sum(fx.dim * 2);
        bool cancellation = false;
        for (int e = 0; e < 4; ++e) {
            const auto part = fx.contribution_f32_gpu(e, picks, weights);
            for (std::size_t i = 0; i < sum.size(); ++i) {
                cancellation |= sum[i] * part[i] < 0;
                sum[i] += part[i];
            }
        }
        REQUIRE(cancellation);
        const auto outs = fx.dispatch_per_rank(
            DispatchMode::all_pcie, picks, weights, true, amiom::placement::Phase::decode, -1, true);
        const auto total = outs[0].to_vector<std::uint16_t>();
        const auto other = outs[1].to_vector<std::uint16_t>();
        for (std::size_t i = 0; i < sum.size(); ++i) {
            REQUIRE(total[i] == amiom::BFloat16::from_float_rne(sum[i]).bits);
            REQUIRE(other[i] == 0u);
        }
        fx.hook->end_step();
    }

    TEST_CASE("deterministic CPU dispatch matches one PCIe expert with non-exact activations") {
        amiom::Device dev(0);
        using amiom::gguf::Type;
        for (auto type :
             {Type::MXFP4, Type::IQ3_XXS, Type::IQ2_S, Type::IQ2_XS, Type::IQ2_XXS, Type::IQ3_S, Type::Q3_K}) {
            CAPTURE(static_cast<int>(type));
            const auto dt_opt = amiom::gguf_to_dtype(type);
            REQUIRE(dt_opt.has_value());
            if (!dt_opt) {
                std::abort();
            }
            TinyHookFixture fx(dev, type, *dt_opt, 512, 256, 2, 1, 3, 4);
            for (std::size_t i = 0; i < fx.x_host.size(); ++i) {
                fx.x_host[i] = amiom::BFloat16::from_float_rne(std::sin(static_cast<float>(i) * 0.13f)).bits;
            }
            fx.x_devs[0] = amiom::Tensor::from_vector<std::uint16_t>(
                fx.x_host, amiom::Shape{4u, fx.dim}, amiom::DataType::BF16, dev);
            const auto picks = fx.default_picks();
            const auto weights = fx.default_weights();
            const auto gpu = fx.dispatch_mode(DispatchMode::all_pcie, picks, weights, true).to_vector<std::uint16_t>();
            fx.hook->end_step();
            const auto cpu = fx.dispatch_mode(DispatchMode::all_cpu, picks, weights, true).to_vector<std::uint16_t>();
            CHECK(fx.hook->telemetry().host_cpu_picks == 3u);
            CHECK(fx.hook->telemetry().host_pcie_picks == 0u);
            CHECK(cpu == gpu);
            fx.hook->end_step();
        }
    }

    TEST_CASE("deterministic reduce folds CPU and PCIe F32 contributions in ascending expert ID") {
        amiom::Device dev(0);
        TinyHookFixture fx(dev, amiom::gguf::Type::MXFP4, amiom::DataType::MXFP4, 256, 256, 4, 2, 4, 4);
        const std::vector<std::int32_t> picks = fx.default_picks();
        const std::vector<float> weights = fx.default_weights();
        const std::size_t R = static_cast<std::size_t>(fx.bucket_rows);
        const std::size_t total = R * fx.dim;

        // Compute each expert's exact F32 contribution on both lanes once.
        std::vector<std::vector<float>> cpu_contrib(4);
        std::vector<std::vector<float>> gpu_contrib(4);
        for (int e = 0; e < fx.experts; ++e) {
            cpu_contrib[static_cast<std::size_t>(e)] = fx.contribution_f32_cpu(e, picks, weights);
            gpu_contrib[static_cast<std::size_t>(e)] = fx.contribution_f32_gpu(e, picks, weights);
        }
        const auto fold_expected = [&](const std::array<bool, 4>& use_cpu) {
            std::vector<F32Contribution> list;
            for (int e = 0; e < fx.experts; ++e) {
                const auto& values = use_cpu[static_cast<std::size_t>(e)] ? cpu_contrib[static_cast<std::size_t>(e)]
                                                                          : gpu_contrib[static_cast<std::size_t>(e)];
                list.push_back(F32Contribution{e, std::span<const float>{values.data(), total}});
            }
            std::vector<float> folded(total, 0.0f);
            amiom::moe::reduce_f32_ascending(list, folded);
            std::vector<std::uint16_t> bits(total);
            for (std::size_t i = 0; i < total; ++i) {
                bits[i] = amiom::BFloat16::from_float_rne(folded[i]).bits;
            }
            return bits;
        };

        // SplitPlan for a fresh layer with m = 2 per expert chooses CPU experts for hybrid MXFP4.
        const MinimaxSplitter splitter(CostModelSeeds::gpu4());
        const std::vector<int> rows(4, 2);
        const std::vector<std::int32_t> ids = ids_i32(4);
        const SplitPlan hybrid_split = splitter.split(rows, ids, ExpertQuantClass::mxfp4);
        REQUIRE(hybrid_split.cpu_experts > 0u);
        REQUIRE(hybrid_split.gpu_experts > 0u);
        std::array<bool, 4> hybrid_cpu{};
        for (std::size_t e = 0; e < ids.size(); ++e) {
            hybrid_cpu[e] = hybrid_split.on_gpu[e] == 0u;
        }

        // 1) Mixed hybrid split with deterministic_reduce=true matches the ascending expert-ID fold.
        const amiom::Tensor det_hybrid = fx.dispatch_mode(DispatchMode::hybrid, picks, weights, true);
        const auto& hy = fx.hook->telemetry();
        CHECK(hy.host_cpu_picks > 0u);
        CHECK(hy.host_pcie_picks > 0u);
        CHECK(det_hybrid.to_vector<std::uint16_t>() == fold_expected(hybrid_cpu));
        fx.hook->end_step();

        // 2) Second split with the same experts (all_pcie) folds the same expert order on the GPU lane.
        const amiom::Tensor det_pcie = fx.dispatch_mode(DispatchMode::all_pcie, picks, weights, true);
        CHECK(fx.hook->telemetry().host_cpu_picks == 0u);
        CHECK(
            fx.hook->telemetry().host_pcie_picks ==
            static_cast<std::uint64_t>(fx.active_rows) * static_cast<std::uint64_t>(fx.top_k));
        CHECK(det_pcie.to_vector<std::uint16_t>() == fold_expected({false, false, false, false}));
        fx.hook->end_step();

        // 3) All-CPU split folds the CPU lane in the same ascending expert-ID order.
        const amiom::Tensor det_cpu = fx.dispatch_mode(DispatchMode::all_cpu, picks, weights, true);
        CHECK(fx.hook->telemetry().host_pcie_picks == 0u);
        CHECK(det_cpu.to_vector<std::uint16_t>() == fold_expected({true, true, true, true}));
        fx.hook->end_step();
    }

    TEST_CASE("IQ3_XXS CPU overflow follows H2D queue saturation, not CPU dispatch latency") {
        amiom::Device dev(0);
        TinyHookFixture fx(
            dev,
            amiom::gguf::Type::IQ3_XXS,
            amiom::DataType::IQ3_XXS,
            256,
            256,
            8,
            2,
            4,
            4,
            0x123456789ABCDEF0ULL,
            /*has_free_slot=*/false,
            /*custom_writer=*/nullptr,
            /*host_slots=*/0,
            /*prefetch=*/true,
            /*h2d_saturation_queue_us=*/300.0);
        const std::vector<std::int32_t> picks = fx.default_picks();
        const std::vector<float> weights = fx.default_weights();
        const amiom::Tensor ref = fx.reference_output(picks, weights);
        const std::uint64_t live = static_cast<std::uint64_t>(fx.active_rows) * static_cast<std::uint64_t>(fx.top_k);

        // Idle H2D queue: IQ3_XXS is GPU-first with no CPU overflow.
        const amiom::Tensor idle = fx.dispatch_mode(DispatchMode::hybrid, picks, weights);
        fx.check_parity(idle, ref, true);
        CHECK(fx.hook->telemetry().host_cpu_picks == 0u);
        CHECK(fx.hook->telemetry().host_pcie_picks == live);
        fx.hook->end_step();

        // A fresh layer whose first H2D fetch queues behind a real 1 GiB device memset: the first dispatch seeds
        // the H2D queue predictor with the saturation wait (the split decision was idle, still all GPU) and the next
        // dispatch overflows one IQ3_XXS expert to the CPU.
        TinyHookFixture sat_fx(
            dev,
            amiom::gguf::Type::IQ3_XXS,
            amiom::DataType::IQ3_XXS,
            256,
            256,
            8,
            2,
            4,
            4,
            0x123456789ABCDEF0ULL,
            /*has_free_slot=*/false,
            /*custom_writer=*/nullptr,
            /*host_slots=*/0,
            /*prefetch=*/true,
            /*h2d_saturation_queue_us=*/300.0);
        const amiom::Tensor sat_ref = sat_fx.reference_output(picks, weights);
        sat_fx.preload_transfer_stream(1ull << 30);
        const amiom::Tensor queued = sat_fx.dispatch_mode(DispatchMode::hybrid, picks, weights);
        sat_fx.check_parity(queued, sat_ref, true);
        CHECK(sat_fx.hook->telemetry().host_cpu_picks == 0u);
        CHECK(sat_fx.hook->telemetry().host_pcie_picks == live);

        const amiom::Tensor saturated = sat_fx.dispatch_mode(DispatchMode::hybrid, picks, weights);
        const auto& t = sat_fx.hook->telemetry();
        CHECK(t.host_cpu_picks > 0u);
        CHECK(t.host_pcie_picks > 0u);
        CHECK(t.host_cpu_picks + t.host_pcie_picks == live);
        sat_fx.check_parity(saturated, sat_ref, false);
        sat_fx.hook->end_step();
    }

    TEST_CASE("prompt_tokens feeds policy step geometry and drives the short-prompt bypass") {
        amiom::Device dev(0);
        amiom::test::TempDir profile_tmp;
        amiom::test::placement::ProfileFile pf;
        pf.layers = 1;
        pf.experts = 4;
        pf.k = 2;
        pf.counts.assign(4, 1);
        const std::filesystem::path profile_path = profile_tmp.path("prompt.usage-profile");
        amiom::test::placement::write_file(profile_path, pf.bytes());
        const amiom::placement::UsageProfile profile = amiom::placement::UsageProfile::load(
            {.shipped = profile_path,
             .learned = profile_path.string() + ".learned",
             .read_only = true,
             .shipped_only = true});
        amiom::placement::HysteresisPolicy hyst;
        amiom::placement::Budgets budgets{};
        budgets.layers = 1;
        budgets.experts = 4;
        budgets.picks = 2;
        budgets.cards.push_back({4ULL * 4096u, std::vector<std::uint64_t>{4096u}});
        (void)hyst.initial(budgets, profile);
        RecordingPolicy rec(hyst);
        TinyHookFixture fx(
            dev,
            amiom::gguf::Type::MXFP4,
            amiom::DataType::MXFP4,
            256,
            256,
            4,
            2,
            8,
            8,
            0x123456789ABCDEF0ULL,
            /*has_free_slot=*/false,
            /*custom_writer=*/nullptr,
            /*host_slots=*/0,
            /*prefetch=*/true,
            /*h2d_saturation_queue_us=*/500.0,
            /*policy_override=*/&rec);
        const std::vector<float> weights = fx.default_weights();
        std::vector<std::int32_t> no_cold(
            static_cast<std::size_t>(fx.bucket_rows) * static_cast<std::size_t>(fx.top_k), -1);

        // Long prompt chunk: prompt_tokens = 64, active_rows = 8 -> pos = 56, tick tokens = 64, bypass taken.
        fx.dispatch_mode(
            DispatchMode::hybrid, no_cold, weights, false, amiom::placement::Phase::prefill, /*prompt_tokens=*/64);
        CHECK(rec.has_step);
        CHECK(rec.last_phase == amiom::placement::Phase::prefill);
        CHECK(rec.last_pos == 56u);
        CHECK(rec.last_tokens == 8u);
        CHECK(rec.has_isolate_query);
        CHECK(rec.last_isolate_phase == amiom::placement::Phase::prefill);
        CHECK(rec.last_isolate_pos == 56u);
        CHECK(rec.last_isolate_tokens == 8u);
        CHECK(rec.last_isolates);
        fx.hook->end_step();
        CHECK(rec.last_tick_phase == amiom::placement::Phase::prefill);
        CHECK(rec.last_tick_tokens == 64u);
        CHECK(rec.last_madvise_cold_prefill);

        // Short prompt: prompt_tokens = 8 equals active_rows -> pos = 0, bypass not taken.
        rec.has_step = false;
        rec.has_isolate_query = false;
        rec.last_isolates = true;
        rec.last_madvise_cold_prefill = true;
        fx.dispatch_mode(
            DispatchMode::hybrid, no_cold, weights, false, amiom::placement::Phase::prefill, /*prompt_tokens=*/8);
        CHECK(rec.last_pos == 0u);
        CHECK(rec.last_tokens == 8u);
        CHECK(rec.has_isolate_query);
        CHECK(rec.last_isolate_pos == 0u);
        CHECK(rec.last_isolate_tokens == 8u);
        CHECK_FALSE(rec.last_isolates);
        fx.hook->end_step();
        CHECK(rec.last_tick_tokens == 8u);
        CHECK_FALSE(rec.last_madvise_cold_prefill);
    }

    TEST_CASE("isolated prefill streams offline misses through one reusable reserve slot") {
        amiom::Device dev(0);
        LivePolicySetup live(/*experts_in=*/2, /*top_k_in=*/2);
        RecordingPolicy rec(*live.policy);
        TinyHookFixture fx(
            dev,
            amiom::gguf::Type::MXFP4,
            amiom::DataType::MXFP4,
            256,
            256,
            /*experts_in=*/2,
            /*top_k_in=*/2,
            /*active_in=*/2,
            /*bucket_in=*/4,
            0x123456789ABCDEF0ULL,
            /*has_free_slot=*/false,
            /*custom_writer=*/nullptr,
            /*host_slots=*/1,
            /*prefetch=*/false,
            /*h2d_saturation_queue_us=*/500.0,
            /*policy_override=*/&rec);
        const std::vector<std::int32_t> picks{0, 1, 0, 1, 0, 0, 0, 0};
        const std::vector<float> weights{0.25f, 0.75f, 0.5f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f};
        const std::uint64_t expert_bytes = fx.slice_bytes[0] + fx.slice_bytes[1] + fx.slice_bytes[2];

        bool find_absent_during_read = true;
        std::size_t stream_submits = 0;
        fx.reads->set_on_submit([&](const amiom::reader::ReadRequest& req) {
            if (req.cls != amiom::reader::ByteClass::demand) {
                return;
            }
            ++stream_submits;
            if (fx.host_cache->find(0, 0).has_value() || fx.host_cache->find(0, 1).has_value()) {
                find_absent_during_read = false;
            }
        });

        const amiom::Tensor out = fx.dispatch_mode(
            DispatchMode::all_cpu, picks, weights, false, amiom::placement::Phase::prefill, /*prompt_tokens=*/48);
        const amiom::Tensor ref = fx.reference_output(picks, weights);
        fx.check_parity(out, ref, true);
        const auto max_diff = [](const amiom::Tensor& a, const amiom::Tensor& b) {
            const std::vector<std::uint16_t> av = a.to_vector<std::uint16_t>();
            const std::vector<std::uint16_t> bv = b.to_vector<std::uint16_t>();
            REQUIRE(av.size() == bv.size());
            float m = 0.0f;
            for (std::size_t i = 0; i < av.size(); ++i) {
                m = std::max(m, std::fabs(amiom::BFloat16{av[i]}.to_float() - amiom::BFloat16{bv[i]}.to_float()));
            }
            return m;
        };
        std::vector<float> only0 = weights;
        std::vector<float> only1 = weights;
        for (std::size_t i = 0; i < picks.size(); ++i) {
            if (picks[i] == 1) {
                only0[i] = 0.0f;
            } else if (picks[i] == 0) {
                only1[i] = 0.0f;
            }
        }
        const float diff0 = max_diff(out, fx.reference_output(picks, only0));
        const float diff1 = max_diff(out, fx.reference_output(picks, only1));
        CHECK(diff0 > 1e-2f);
        CHECK(diff1 > 1e-2f);

        const auto& t = fx.hook->telemetry();
        CHECK(t.stream_experts == 2u);
        CHECK(t.stream_slots == 2u);
        CHECK(t.stream_read_bytes == 2u * expert_bytes);
        CHECK(t.ssd_expert_bytes == 2u * expert_bytes);
        CHECK(t.h2d_fetch_bytes == 2u * expert_bytes);
        CHECK(t.host_pcie_picks == 4u);
        CHECK(t.offline_picks == 4u);
        CHECK(t.host_cpu_picks == 0u);
        CHECK(find_absent_during_read);
        CHECK(stream_submits == 6u);
        const auto log = fx.reads->log();
        REQUIRE(log.size() == 6u);
        for (const auto& entry : log) {
            CHECK(entry.cls == amiom::reader::ByteClass::demand);
            CHECK(entry.priority == amiom::reader::Priority::demand);
            CHECK(entry.ok);
        }
        CHECK(log[0].dst == log[3].dst);
        CHECK(log[0].bytes == fx.slice_bytes[0]);
        CHECK(log[3].bytes == fx.slice_bytes[0]);

        CHECK_FALSE(fx.host_cache->find(0, 0).has_value());
        CHECK_FALSE(fx.host_cache->find(0, 1).has_value());
        {
            const auto reusable = fx.host_cache->stream_slot(0);
            REQUIRE(reusable.has_value());
            if (!(reusable)) {
                std::abort();
            }
            const std::array<amiom::hostcache::HostSlot, 1> end_probe{*reusable};
            fx.host_cache->end_stream(end_probe, false);
        }
        fx.hook->end_step();
        CHECK(rec.has_isolate_query);
        CHECK(rec.last_isolate_phase == amiom::placement::Phase::prefill);
        CHECK(rec.last_isolate_pos == 46u);
        CHECK(rec.last_isolate_tokens == 2u);
        CHECK(rec.last_isolates);
        CHECK(rec.last_tick_phase == amiom::placement::Phase::prefill);
        CHECK(rec.last_tick_tokens == 48u);
        CHECK(rec.last_madvise_cold_prefill);
        CHECK_FALSE(fx.host_cache->find(0, 0).has_value());
        CHECK_FALSE(fx.host_cache->find(0, 1).has_value());
    }

    TEST_CASE("isolated prefill preserves resident hits and does not admit streamed records") {
        amiom::Device dev(0);
        LivePolicySetup live(/*experts_in=*/2, /*top_k_in=*/2);
        RecordingPolicy rec(*live.policy);
        TinyHookFixture fx(
            dev,
            amiom::gguf::Type::MXFP4,
            amiom::DataType::MXFP4,
            256,
            256,
            /*experts_in=*/2,
            /*top_k_in=*/2,
            /*active_in=*/2,
            /*bucket_in=*/2,
            0x123456789ABCDEF0ULL,
            /*has_free_slot=*/false,
            /*custom_writer=*/nullptr,
            /*host_slots=*/2,
            /*prefetch=*/false,
            /*h2d_saturation_queue_us=*/500.0,
            /*policy_override=*/&rec);
        {
            amiom::placement::Decisions pre{};
            pre.prefetch.push_back({amiom::placement::kFirstPrefetchId, 0, 0});
            fx.host_cache->apply(pre);
            const auto loaded = fx.host_cache->commit_loads();
            REQUIRE(loaded.size() == 1u);
            REQUIRE(loaded[0].status == amiom::placement::Result::Status::done);
        }
        const auto resident = fx.host_cache->find(0, 0);
        REQUIRE(resident.has_value());
        if (!(resident)) {
            std::abort();
        }
        REQUIRE(fx.host_cache->state(*resident) == amiom::hostcache::HostCache::State::resident);
        const amiom::hostcache::HostCache::Digest digest_before = fx.host_cache->resident_digest();
        const std::uint8_t flags_before = fx.host_cache->flags(*resident);
        const std::uint64_t expert_bytes = fx.slice_bytes[0] + fx.slice_bytes[1] + fx.slice_bytes[2];
        fx.reads->reset_log();

        bool hit_present_and_miss_absent_during_read = true;
        std::size_t stream_submits = 0;
        fx.reads->set_on_submit([&](const amiom::reader::ReadRequest& req) {
            if (req.cls != amiom::reader::ByteClass::demand) {
                return;
            }
            ++stream_submits;
            if (!fx.host_cache->find(0, 0).has_value() || fx.host_cache->find(0, 1).has_value()) {
                hit_present_and_miss_absent_during_read = false;
            }
        });

        const std::vector<std::int32_t> picks{0, 1, 1, 0};
        const std::vector<float> weights{0.3f, 0.7f, 0.4f, 0.6f};
        const amiom::Tensor out = fx.dispatch_mode(
            DispatchMode::all_cpu, picks, weights, false, amiom::placement::Phase::prefill, /*prompt_tokens=*/48);
        const amiom::Tensor ref = fx.reference_output(picks, weights);
        fx.check_parity(out, ref, true);

        const auto& t = fx.hook->telemetry();
        CHECK(t.stream_experts == 1u);
        CHECK(t.stream_slots == 1u);
        CHECK(t.stream_read_bytes == expert_bytes);
        CHECK(t.ssd_expert_bytes == expert_bytes);
        CHECK(t.offline_picks == 2u);
        CHECK(t.host_pcie_picks == 4u);
        CHECK(t.h2d_fetch_bytes == 2u * expert_bytes);
        CHECK(hit_present_and_miss_absent_during_read);
        CHECK(stream_submits == 3u);
        const auto after_find = fx.host_cache->find(0, 0);
        REQUIRE(after_find.has_value());
        if (!(after_find)) {
            std::abort();
        }
        CHECK(*after_find == *resident);
        CHECK(fx.host_cache->state(*after_find) == amiom::hostcache::HostCache::State::resident);
        CHECK(fx.host_cache->flags(*after_find) == flags_before);
        CHECK_FALSE(fx.host_cache->find(0, 1).has_value());

        fx.hook->end_step();
        const auto after_step = fx.host_cache->find(0, 0);
        REQUIRE(after_step.has_value());
        if (!(after_step)) {
            std::abort();
        }
        CHECK(*after_step == *resident);
        CHECK(fx.host_cache->state(*after_step) == amiom::hostcache::HostCache::State::resident);
        CHECK(fx.host_cache->flags(*after_step) == flags_before);
        CHECK(fx.host_cache->resident_digest() == digest_before);
        CHECK_FALSE(fx.host_cache->find(0, 1).has_value());
        {
            const auto reusable = fx.host_cache->stream_slot(0);
            REQUIRE(reusable.has_value());
            if (!(reusable)) {
                std::abort();
            }
            const std::array<amiom::hostcache::HostSlot, 1> end_probe{*reusable};
            fx.host_cache->end_stream(end_probe, false);
        }
    }

    TEST_CASE("isolated prefill releases stream slots and preserves output on read failure") {
        amiom::Device dev(0);
        LivePolicySetup live(/*experts_in=*/2, /*top_k_in=*/2);
        RecordingPolicy rec(*live.policy);
        TinyHookFixture fx(
            dev,
            amiom::gguf::Type::MXFP4,
            amiom::DataType::MXFP4,
            256,
            256,
            /*experts_in=*/2,
            /*top_k_in=*/2,
            /*active_in=*/2,
            /*bucket_in=*/2,
            0x123456789ABCDEF0ULL,
            /*has_free_slot=*/false,
            /*custom_writer=*/nullptr,
            /*host_slots=*/1,
            /*prefetch=*/false,
            /*h2d_saturation_queue_us=*/500.0,
            /*policy_override=*/&rec);
        const std::vector<std::int32_t> picks{0, 1, 1, 0};
        const std::vector<float> weights{0.3f, 0.7f, 0.4f, 0.6f};
        const amiom::Shape out_shape{static_cast<std::size_t>(fx.bucket_rows), fx.dim};
        const auto make_sentinel = [&]() {
            return amiom::Tensor::from_vector<std::uint16_t>(
                std::vector<std::uint16_t>(static_cast<std::size_t>(fx.bucket_rows) * fx.dim, 0x3F80u),
                out_shape,
                amiom::DataType::BF16,
                fx.dev);
        };
        const auto run_dispatch = [&](amiom::Tensor& out) {
            std::vector<std::int32_t> local_hot(
                static_cast<std::size_t>(fx.bucket_rows) * static_cast<std::size_t>(fx.top_k), 99);
            std::array<std::span<std::int32_t>, 1> hot_spans{local_hot};
            std::array<amiom::Tensor, 1> outputs{out};
            std::array<amiom::Tensor, 1> xs{fx.x_dev};
            amiom::model::ColdExpertDispatchArgs args{};
            args.layer = 0;
            args.active_rows = fx.active_rows;
            args.bucket_rows = fx.bucket_rows;
            args.top_k = fx.top_k;
            args.picks_host = picks;
            args.weights_host = weights;
            args.ffn_x_device = &xs[0];
            args.local_hot_ids_host_out = hot_spans;
            args.cold_out_rank0 = &outputs[0];
            args.compute_stream_rank0 = &fx.dev.compute_stream();
            args.ffn_x_per_rank = std::span<const amiom::Tensor>{xs.data(), xs.size()};
            args.cold_out_per_rank = std::span<amiom::Tensor>{outputs.data(), outputs.size()};
            args.phase = amiom::placement::Phase::prefill;
            args.prompt_tokens = 48;
            fx.hook->dispatch(args);
        };

        fx.reads->set_fail_after(3);  // first expert's three slices land; the second expert fails
        amiom::Tensor poisoned = make_sentinel();
        bool threw = false;
        try {
            run_dispatch(poisoned);
        } catch (const std::runtime_error& e) {
            threw = true;
            const std::string msg = e.what();
            CHECK(msg.find("layer 0") != std::string::npos);
            CHECK(msg.find("expert 1") != std::string::npos);
        }
        CHECK(threw);
        fx.dev.compute_stream().synchronize();
        for (const std::uint16_t bits : poisoned.to_vector<std::uint16_t>()) {
            CHECK(bits == 0x3F80u);
        }
        CHECK_FALSE(fx.host_cache->find(0, 0).has_value());
        CHECK_FALSE(fx.host_cache->find(0, 1).has_value());
        CHECK(fx.host_cache->transients().empty());
        {
            const auto reusable = fx.host_cache->stream_slot(0);
            REQUIRE(reusable.has_value());
            if (!(reusable)) {
                std::abort();
            }
            const std::array<amiom::hostcache::HostSlot, 1> end_probe{*reusable};
            fx.host_cache->end_stream(end_probe, false);
        }

        // Recovery: with reads healthy the same dispatch fills the output and leaves slots reusable.
        fx.reads->set_fail_after(std::nullopt);
        fx.reads->reset_log();
        fx.hook->reset_telemetry();
        amiom::Tensor recovered = amiom::zeros(out_shape, amiom::DataType::BF16, fx.dev);
        run_dispatch(recovered);
        const amiom::Tensor ref = fx.reference_output(picks, weights);
        fx.check_parity(recovered, ref, true);
        CHECK(fx.hook->telemetry().stream_experts == 2u);
        CHECK(fx.hook->telemetry().stream_slots == 2u);
        CHECK_FALSE(fx.host_cache->find(0, 0).has_value());
        CHECK_FALSE(fx.host_cache->find(0, 1).has_value());
        fx.hook->end_step();

        // Fail-first: no batch executes, output stays untouched, and the slot is reusable.
        fx.reads->reset_log();
        fx.reads->set_fail_after(0);
        amiom::Tensor poisoned_first = make_sentinel();
        threw = false;
        try {
            run_dispatch(poisoned_first);
        } catch (const std::runtime_error& e) {
            threw = true;
            CHECK(std::string(e.what()).find("expert 0") != std::string::npos);
        }
        CHECK(threw);
        for (const std::uint16_t bits : poisoned_first.to_vector<std::uint16_t>()) {
            CHECK(bits == 0x3F80u);
        }
        CHECK_FALSE(fx.host_cache->find(0, 0).has_value());
        CHECK_FALSE(fx.host_cache->find(0, 1).has_value());
        CHECK(fx.host_cache->transients().empty());
        {
            const auto reusable = fx.host_cache->stream_slot(0);
            REQUIRE(reusable.has_value());
            if (!(reusable)) {
                std::abort();
            }
            const std::array<amiom::hostcache::HostSlot, 1> end_probe{*reusable};
            fx.host_cache->end_stream(end_probe, false);
        }
        fx.reads->set_fail_after(std::nullopt);
    }

    TEST_CASE("isolated prefill ends every batch stream slot when a stream read submit throws") {
        amiom::Device dev(0);
        LivePolicySetup live(/*experts_in=*/2, /*top_k_in=*/2);
        RecordingPolicy rec(*live.policy);
        TinyHookFixture fx(
            dev,
            amiom::gguf::Type::MXFP4,
            amiom::DataType::MXFP4,
            256,
            256,
            /*experts_in=*/2,
            /*top_k_in=*/2,
            /*active_in=*/2,
            /*bucket_in=*/2,
            0x123456789ABCDEF0ULL,
            /*has_free_slot=*/false,
            /*custom_writer=*/nullptr,
            /*host_slots=*/2,
            /*prefetch=*/false,
            /*h2d_saturation_queue_us=*/500.0,
            /*policy_override=*/&rec);
        const std::vector<std::int32_t> picks{0, 1, 1, 0};
        const std::vector<float> weights{0.3f, 0.7f, 0.4f, 0.6f};
        const amiom::Shape out_shape{static_cast<std::size_t>(fx.bucket_rows), fx.dim};
        const auto make_sentinel = [&]() {
            return amiom::Tensor::from_vector<std::uint16_t>(
                std::vector<std::uint16_t>(static_cast<std::size_t>(fx.bucket_rows) * fx.dim, 0x3F80u),
                out_shape,
                amiom::DataType::BF16,
                fx.dev);
        };
        const auto run_dispatch = [&](amiom::Tensor& out) {
            std::vector<std::int32_t> local_hot(
                static_cast<std::size_t>(fx.bucket_rows) * static_cast<std::size_t>(fx.top_k), 99);
            std::array<std::span<std::int32_t>, 1> hot_spans{local_hot};
            std::array<amiom::Tensor, 1> outputs{out};
            std::array<amiom::Tensor, 1> xs{fx.x_dev};
            amiom::model::ColdExpertDispatchArgs args{};
            args.layer = 0;
            args.active_rows = fx.active_rows;
            args.bucket_rows = fx.bucket_rows;
            args.top_k = fx.top_k;
            args.picks_host = picks;
            args.weights_host = weights;
            args.ffn_x_device = &xs[0];
            args.local_hot_ids_host_out = hot_spans;
            args.cold_out_rank0 = &outputs[0];
            args.compute_stream_rank0 = &fx.dev.compute_stream();
            args.ffn_x_per_rank = std::span<const amiom::Tensor>{xs.data(), xs.size()};
            args.cold_out_per_rank = std::span<amiom::Tensor>{outputs.data(), outputs.size()};
            args.phase = amiom::placement::Phase::prefill;
            args.prompt_tokens = 48;
            fx.hook->dispatch(args);
        };

        // Both batch slots are acquired before submission: throw on the first slice and after one expert lands.
        for (const std::size_t throw_at : {std::size_t{0}, std::size_t{3}}) {
            INFO("throw_at=" << throw_at);
            fx.reads->reset_log();
            fx.reads->set_throw_after(throw_at);
            amiom::Tensor poisoned = make_sentinel();
            bool threw = false;
            try {
                run_dispatch(poisoned);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            CHECK(threw);
            for (const std::uint16_t bits : poisoned.to_vector<std::uint16_t>()) {
                CHECK(bits == 0x3F80u);
            }
            CHECK_FALSE(fx.host_cache->find(0, 0).has_value());
            CHECK_FALSE(fx.host_cache->find(0, 1).has_value());
            CHECK(fx.host_cache->transients().empty());
            {
                const auto first = fx.host_cache->stream_slot(0);
                REQUIRE(first.has_value());
                if (!(first)) {
                    std::abort();
                }
                const auto second = fx.host_cache->stream_slot(0);
                REQUIRE(second.has_value());
                if (!(second)) {
                    std::abort();
                }
                const std::array<amiom::hostcache::HostSlot, 2> end_probe{*first, *second};
                fx.host_cache->end_stream(end_probe, false);
            }
        }

        // Recovery: both slots are still in the Reserve and a healthy dispatch completes.
        fx.reads->set_throw_after(std::nullopt);
        fx.reads->reset_log();
        fx.hook->reset_telemetry();
        amiom::Tensor recovered = amiom::zeros(out_shape, amiom::DataType::BF16, fx.dev);
        run_dispatch(recovered);
        const amiom::Tensor ref = fx.reference_output(picks, weights);
        fx.check_parity(recovered, ref, true);
        CHECK(fx.hook->telemetry().stream_experts == 2u);
        CHECK(fx.hook->telemetry().stream_slots == 2u);
        CHECK_FALSE(fx.host_cache->find(0, 0).has_value());
        CHECK_FALSE(fx.host_cache->find(0, 1).has_value());
        fx.hook->end_step();
    }

    TEST_CASE("isolated prefill streams mixed-class misses with actual MADV_COLD accounting") {
        amiom::Device dev(0);
        LivePolicySetup live(/*experts_in=*/2, /*top_k_in=*/2);
        RecordingPolicy rec(*live.policy);
        const std::uint64_t class0_bytes = 2ull << 20;
        const std::uint64_t class1_bytes = 4ull << 20;
        amiom::placement::HostBudget host_budget;
        host_budget.classes = {
            amiom::placement::HostClass{class0_bytes, 1u, 1u},
            amiom::placement::HostClass{class1_bytes, 1u, 1u},
        };
        host_budget.record_class = {0, 1};
        TinyHookFixture fx(
            dev,
            amiom::gguf::Type::MXFP4,
            amiom::DataType::MXFP4,
            256,
            256,
            /*experts_in=*/2,
            /*top_k_in=*/2,
            /*active_in=*/2,
            /*bucket_in=*/2,
            0x123456789ABCDEF0ULL,
            /*has_free_slot=*/false,
            /*custom_writer=*/nullptr,
            /*host_slots=*/0,
            /*prefetch=*/false,
            /*h2d_saturation_queue_us=*/500.0,
            /*policy_override=*/&rec,
            /*hot_expert_zero=*/false,
            /*seeds_override=*/std::nullopt,
            /*host_budget=*/host_budget);
        const std::vector<std::int32_t> picks{0, 1, 1, 0};
        const std::vector<float> weights{0.3f, 0.7f, 0.4f, 0.6f};
        const std::uint64_t expert_bytes = fx.slice_bytes[0] + fx.slice_bytes[1] + fx.slice_bytes[2];
        bool find_absent_during_read = true;
        fx.reads->set_on_submit([&](const amiom::reader::ReadRequest& req) {
            if (req.cls != amiom::reader::ByteClass::demand) {
                return;
            }
            if (fx.host_cache->find(0, 0).has_value() || fx.host_cache->find(0, 1).has_value()) {
                find_absent_during_read = false;
            }
        });

        const amiom::Tensor out = fx.dispatch_mode(
            DispatchMode::all_cpu, picks, weights, false, amiom::placement::Phase::prefill, /*prompt_tokens=*/48);
        const amiom::Tensor ref = fx.reference_output(picks, weights);
        fx.check_parity(out, ref, true);
        const auto& t = fx.hook->telemetry();
        CHECK(t.stream_experts == 2u);
        CHECK(t.stream_slots == 2u);
        CHECK(t.stream_read_bytes == 2u * expert_bytes);
        CHECK(t.stream_madvise_cold_calls == 2u);
        CHECK(t.stream_madvise_cold_bytes == class0_bytes + class1_bytes);
        CHECK(t.ssd_expert_bytes == 2u * expert_bytes);
        CHECK(t.h2d_fetch_bytes == 2u * expert_bytes);
        CHECK(t.offline_picks == 4u);
        CHECK(t.host_pcie_picks == 4u);
        CHECK(find_absent_during_read);
        CHECK(fx.host_cache->pool().madvise_cold_calls() == t.stream_madvise_cold_calls);
        CHECK(fx.host_cache->pool().madvise_cold_bytes() == t.stream_madvise_cold_bytes);
        CHECK(fx.host_cache->pool().madvise_cold_bytes() == class0_bytes + class1_bytes);
        const auto log = fx.reads->log();
        REQUIRE(log.size() == 6u);
        CHECK(log[0].dst != log[3].dst);

        CHECK_FALSE(fx.host_cache->find(0, 0).has_value());
        CHECK_FALSE(fx.host_cache->find(0, 1).has_value());
        fx.hook->end_step();
        CHECK(fx.host_cache->pool().madvise_cold_calls() == t.stream_madvise_cold_calls);
        CHECK_FALSE(fx.host_cache->find(0, 0).has_value());
        CHECK_FALSE(fx.host_cache->find(0, 1).has_value());
    }

    TEST_CASE("prefill isolation follows 47/48 bounds, short final chunks and disabled thresholds") {
        amiom::Device dev(0);
        const std::vector<std::int32_t> picks{0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1};
        const std::vector<float> weights(16, 0.5f);
        const auto run_prefill_arm =
            [&](int prompt_tokens, bool expect_isolated, std::uint64_t expect_pos, int bypass_tokens) {
                INFO(
                    "prompt_tokens=" << prompt_tokens << " expect_isolated=" << expect_isolated
                                     << " expect_pos=" << expect_pos << " bypass_tokens=" << bypass_tokens);
                LivePolicySetup live(/*experts_in=*/2, /*top_k_in=*/2, bypass_tokens);
                RecordingPolicy rec(*live.policy);
                TinyHookFixture fx(
                    dev,
                    amiom::gguf::Type::MXFP4,
                    amiom::DataType::MXFP4,
                    256,
                    256,
                    /*experts_in=*/2,
                    /*top_k_in=*/2,
                    /*active_in=*/8,
                    /*bucket_in=*/8,
                    0x123456789ABCDEF0ULL,
                    /*has_free_slot=*/false,
                    /*custom_writer=*/nullptr,
                    /*host_slots=*/3,
                    /*prefetch=*/false,
                    /*h2d_saturation_queue_us=*/500.0,
                    /*policy_override=*/&rec);
                const std::uint64_t expert_bytes = fx.slice_bytes[0] + fx.slice_bytes[1] + fx.slice_bytes[2];
                std::size_t demand_submits = 0;
                std::size_t mapped_during_read = 0;
                fx.reads->set_on_submit([&](const amiom::reader::ReadRequest& req) {
                    if (req.cls != amiom::reader::ByteClass::demand) {
                        return;
                    }
                    ++demand_submits;
                    if (fx.host_cache->find(0, 0).has_value() || fx.host_cache->find(0, 1).has_value()) {
                        ++mapped_during_read;
                    }
                });
                const amiom::Tensor out = fx.dispatch_mode(
                    DispatchMode::all_cpu, picks, weights, false, amiom::placement::Phase::prefill, prompt_tokens);
                const amiom::Tensor ref = fx.reference_output(picks, weights);
                fx.check_parity(out, ref, true);
                const auto& t = fx.hook->telemetry();
                CHECK(t.host_pcie_picks == 16u);
                CHECK(t.offline_picks == 16u);
                CHECK(t.h2d_fetch_bytes == 2u * expert_bytes);
                CHECK(t.ssd_expert_bytes == 2u * expert_bytes);
                CHECK(demand_submits == 6u);
                if (expect_isolated) {
                    CHECK(t.stream_experts == 2u);
                    CHECK(t.stream_slots == 2u);
                    CHECK(t.stream_read_bytes == 2u * expert_bytes);
                    CHECK(mapped_during_read == 0u);
                } else {
                    CHECK(t.stream_experts == 0u);
                    CHECK(t.stream_slots == 0u);
                    CHECK(t.stream_read_bytes == 0u);
                    CHECK(t.stream_madvise_cold_calls == 0u);
                    CHECK(t.stream_madvise_cold_bytes == 0u);
                    CHECK(mapped_during_read == demand_submits);
                }
                CHECK(rec.has_isolate_query);
                CHECK(rec.last_isolate_phase == amiom::placement::Phase::prefill);
                CHECK(rec.last_isolate_pos == expect_pos);
                CHECK(rec.last_isolate_tokens == 8u);
                CHECK(rec.last_isolates == expect_isolated);
                CHECK(rec.last_phase == amiom::placement::Phase::prefill);
                CHECK(rec.last_pos == expect_pos);
                CHECK(rec.last_tokens == 8u);
                fx.hook->end_step();
                CHECK(rec.last_tick_phase == amiom::placement::Phase::prefill);
                CHECK(rec.last_tick_tokens == static_cast<std::uint32_t>(prompt_tokens));
                CHECK(rec.last_madvise_cold_prefill == expect_isolated);
                if (expect_isolated) {
                    CHECK_FALSE(fx.host_cache->find(0, 0).has_value());
                    CHECK_FALSE(fx.host_cache->find(0, 1).has_value());
                } else {
                    const auto lingering0 = fx.host_cache->find(0, 0);
                    const auto lingering1 = fx.host_cache->find(0, 1);
                    REQUIRE(lingering0.has_value());
                    REQUIRE(lingering1.has_value());
                    CHECK(fx.host_cache->state(*lingering0) == amiom::hostcache::HostCache::State::free);
                    CHECK(fx.host_cache->state(*lingering1) == amiom::hostcache::HostCache::State::free);
                }
            };

        // 47 tokens (reach 47) leases; 48 tokens (reach 48) isolates; prompt 64 / active 8 reaches 64 (pos 56).
        run_prefill_arm(/*prompt_tokens=*/47, /*expect_isolated=*/false, /*expect_pos=*/39, /*bypass_tokens=*/48);
        run_prefill_arm(/*prompt_tokens=*/48, /*expect_isolated=*/true, /*expect_pos=*/40, /*bypass_tokens=*/48);
        run_prefill_arm(/*prompt_tokens=*/64, /*expect_isolated=*/true, /*expect_pos=*/56, /*bypass_tokens=*/48);
        // Threshold above the prompt disables isolation: the mapped lease path stays intact.
        run_prefill_arm(/*prompt_tokens=*/64, /*expect_isolated=*/false, /*expect_pos=*/56, /*bypass_tokens=*/100);
    }

    TEST_CASE("ordinary decode stays off the stream slot path") {
        amiom::Device dev(0);
        LivePolicySetup live(/*experts_in=*/2, /*top_k_in=*/2);
        RecordingPolicy rec(*live.policy);
        TinyHookFixture fx(
            dev,
            amiom::gguf::Type::MXFP4,
            amiom::DataType::MXFP4,
            256,
            256,
            /*experts_in=*/2,
            /*top_k_in=*/2,
            /*active_in=*/8,
            /*bucket_in=*/8,
            0x123456789ABCDEF0ULL,
            /*has_free_slot=*/false,
            /*custom_writer=*/nullptr,
            /*host_slots=*/3,
            /*prefetch=*/false,
            /*h2d_saturation_queue_us=*/500.0,
            /*policy_override=*/&rec);
        const std::vector<std::int32_t> picks{0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1};
        const std::vector<float> weights(16, 0.5f);
        std::size_t demand_submits = 0;
        std::size_t mapped_during_read = 0;
        fx.reads->set_on_submit([&](const amiom::reader::ReadRequest& req) {
            if (req.cls != amiom::reader::ByteClass::demand) {
                return;
            }
            ++demand_submits;
            if (fx.host_cache->find(0, 0).has_value() || fx.host_cache->find(0, 1).has_value()) {
                ++mapped_during_read;
            }
        });

        const amiom::Tensor out =
            fx.dispatch_mode(DispatchMode::all_pcie, picks, weights, false, amiom::placement::Phase::decode);
        const amiom::Tensor ref = fx.reference_output(picks, weights);
        fx.check_parity(out, ref, true);
        const auto& t = fx.hook->telemetry();
        CHECK(t.stream_experts == 0u);
        CHECK(t.stream_slots == 0u);
        CHECK(t.stream_read_bytes == 0u);
        CHECK(t.stream_madvise_cold_calls == 0u);
        CHECK(t.stream_madvise_cold_bytes == 0u);
        CHECK(t.host_pcie_picks == 16u);
        CHECK(demand_submits == 6u);
        CHECK(mapped_during_read == demand_submits);
        CHECK(rec.has_isolate_query);
        CHECK(rec.last_isolate_phase == amiom::placement::Phase::decode);
        CHECK(rec.last_isolate_pos == 0u);
        CHECK(rec.last_isolate_tokens == 8u);
        CHECK_FALSE(rec.last_isolates);
        fx.hook->end_step();
    }

    TEST_CASE("hybrid mixed CPU+GPU parity across MXFP4 and all 7 UD-IQ3_XXS quants") {
        amiom::Device dev(0);
        struct QuantCase {
            amiom::gguf::Type type;
            amiom::DataType dt;
            const char* name;
        };
        const std::array<QuantCase, 7> cases{{
            {amiom::gguf::Type::MXFP4, amiom::DataType::MXFP4, "MXFP4"},
            {amiom::gguf::Type::IQ3_XXS, amiom::DataType::IQ3_XXS, "IQ3_XXS"},
            {amiom::gguf::Type::Q3_K, amiom::DataType::Q3_K, "Q3_K"},
            {amiom::gguf::Type::IQ2_S, amiom::DataType::IQ2_S, "IQ2_S"},
            {amiom::gguf::Type::IQ2_XXS, amiom::DataType::IQ2_XXS, "IQ2_XXS"},
            {amiom::gguf::Type::IQ2_XS, amiom::DataType::IQ2_XS, "IQ2_XS"},
            {amiom::gguf::Type::IQ3_S, amiom::DataType::IQ3_S, "IQ3_S"},
        }};
        // Cheap CPU IQ3 seeds so saturated m = 2 layers of 4 experts overflow two experts to the CPU; the
        // MXFP4 lane uses the default BENCH-TOPO seeds directly.
        CostModelSeeds iq3_seeds = CostModelSeeds::gpu4();
        iq3_seeds.cpu_iq3_m1_us = 300.0;
        iq3_seeds.cpu_iq3_row_us = 20.0;
        for (const QuantCase& qc : cases) {
            INFO("quant=" << qc.name);
            // 4 active rows x top_k 2 route each of 4 experts m = 2 (m <= 4).
            const bool is_mxfp4 = qc.type == amiom::gguf::Type::MXFP4;
            TinyHookFixture fx(
                dev,
                qc.type,
                qc.dt,
                256,
                256,
                4,
                2,
                4,
                4,
                0x123456789ABCDEF0ULL,
                /*has_free_slot=*/false,
                /*custom_writer=*/nullptr,
                /*host_slots=*/0,
                /*prefetch=*/true,
                /*h2d_saturation_queue_us=*/300.0,
                /*policy_override=*/nullptr,
                /*hot_expert_zero=*/false,
                is_mxfp4 ? std::nullopt : std::optional<CostModelSeeds>{iq3_seeds});
            const std::vector<std::int32_t> picks = fx.default_picks();
            const std::vector<float> weights = fx.default_weights();
            const amiom::Tensor ref = fx.reference_output(picks, weights);
            const std::uint64_t live =
                static_cast<std::uint64_t>(fx.active_rows) * static_cast<std::uint64_t>(fx.top_k);
            if (is_mxfp4) {
                const amiom::Tensor out = fx.dispatch_mode(DispatchMode::hybrid, picks, weights);
                const auto& t = fx.hook->telemetry();
                CHECK(t.host_cpu_picks > 0u);
                CHECK(t.host_pcie_picks > 0u);
                CHECK(t.host_cpu_picks + t.host_pcie_picks == live);
                fx.check_parity(out, ref, false);
                fx.hook->end_step();
            } else {
                // Fresh layer + saturated H2D queue: first dispatch observes the queue wait (still all GPU),
                // the second dispatch overflows CPU experts.
                fx.preload_transfer_stream(1ull << 30);
                const amiom::Tensor gpu_only = fx.dispatch_mode(DispatchMode::hybrid, picks, weights);
                fx.check_parity(gpu_only, ref, true);
                CHECK(fx.hook->telemetry().host_cpu_picks == 0u);
                CHECK(fx.hook->telemetry().host_pcie_picks == live);

                const amiom::Tensor mixed = fx.dispatch_mode(DispatchMode::hybrid, picks, weights);
                const auto& t = fx.hook->telemetry();
                CHECK(t.host_cpu_picks > 0u);
                CHECK(t.host_pcie_picks > 0u);
                CHECK(t.host_cpu_picks + t.host_pcie_picks == live);
                fx.check_parity(mixed, ref, false);
                fx.hook->end_step();
            }
        }
    }

    TEST_CASE("heavy transfer_stream preload does not pollute gpu_service_per_expert into an all-CPU split") {
        amiom::Device dev(0);
        CostModelSeeds iq3_seeds = CostModelSeeds::gpu4();
        iq3_seeds.cpu_iq3_m1_us = 300.0;
        iq3_seeds.cpu_iq3_row_us = 20.0;
        for (const bool deterministic : {false, true}) {
            INFO("deterministic=" << deterministic);
            TinyHookFixture fx(
                dev,
                amiom::gguf::Type::IQ3_XXS,
                amiom::DataType::IQ3_XXS,
                256,
                256,
                4,
                2,
                4,
                4,
                0x123456789ABCDEF0ULL,
                /*has_free_slot=*/false,
                /*custom_writer=*/nullptr,
                /*host_slots=*/0,
                /*prefetch=*/true,
                /*h2d_saturation_queue_us=*/300.0,
                /*policy_override=*/nullptr,
                /*hot_expert_zero=*/false,
                iq3_seeds);
            const std::vector<std::int32_t> picks = fx.default_picks();
            const std::vector<float> weights = fx.default_weights();
            const amiom::Tensor ref = fx.reference_output(picks, weights);
            const std::uint64_t live =
                static_cast<std::uint64_t>(fx.active_rows) * static_cast<std::uint64_t>(fx.top_k);

            // Queue ~8 GiB of device memsets on transfer_stream() (> 10 ms queue wait) so any host wall-clock
            // timing that includes dma_start->synchronize() would inflate gpu_service_per_expert above
            // 4 * cpu_expert_us(m=2) and force an all-CPU split on the saturated second dispatch.
            fx.preload_transfer_stream(1ull << 30, 8);
            const amiom::Tensor gpu_only = fx.dispatch_mode(DispatchMode::hybrid, picks, weights, deterministic);
            fx.check_parity(gpu_only, ref, true);
            CHECK(fx.hook->telemetry().host_cpu_picks == 0u);
            CHECK(fx.hook->telemetry().host_pcie_picks == live);

            const amiom::Tensor mixed = fx.dispatch_mode(DispatchMode::hybrid, picks, weights, deterministic);
            const auto& t = fx.hook->telemetry();
            CHECK(t.host_cpu_picks > 0u);
            CHECK(t.host_pcie_picks > 0u);
            CHECK(t.host_cpu_picks + t.host_pcie_picks == live);
            fx.check_parity(mixed, ref, deterministic);
            fx.hook->end_step();
        }
    }

    TEST_CASE("loaned-slot hits execute on-device with zero H2D fetch bytes") {
        amiom::Device dev(0);
        TinyHookFixture fx(dev, amiom::gguf::Type::MXFP4, amiom::DataType::MXFP4, 256, 256, 4, 2, 2, 4);
        const std::vector<std::int32_t> picks = fx.default_picks();
        const std::vector<float> weights = fx.default_weights();
        const amiom::Tensor ref = fx.reference_output(picks, weights);
        fx.attach_loaned_experts(4);

        const amiom::Tensor out = fx.dispatch_mode(DispatchMode::hybrid, picks, weights);
        fx.check_parity(out, ref);
        const auto& t = fx.hook->telemetry();
        CHECK(t.loaned_picks == static_cast<std::uint64_t>(fx.active_rows) * static_cast<std::uint64_t>(fx.top_k));
        CHECK(t.host_cpu_picks == 0u);
        CHECK(t.host_pcie_picks == 0u);
        CHECK(t.h2d_fetch_bytes == 0u);
        CHECK(t.offline_picks == 0u);
        for (const std::int32_t id : fx.local_hot) {
            CHECK(id == -1);
        }
        fx.hook->end_step();
    }

    TEST_CASE("Host Cache fill joins count offline picks and SSD bytes from dispatch start") {
        amiom::Device dev(0);
        TinyHookFixture fx(
            dev,
            amiom::gguf::Type::MXFP4,
            amiom::DataType::MXFP4,
            256,
            256,
            4,
            2,
            2,
            2,
            0x123456789ABCDEF0ULL,
            /*has_free_slot=*/false,
            /*custom_writer=*/nullptr,
            /*host_slots=*/5,
            /*prefetch=*/false);
        fx.reads->set_lanes(4);
        fx.reads->set_hold_fill(true);
        fx.reads->set_complete_all_on_raise(true);
        fx.reads->set_raise_delay_us(1000);
        std::vector<amiom::placement::Prefetch> loads;
        loads.reserve(static_cast<std::size_t>(fx.experts));
        for (int e = 0; e < fx.experts; ++e) {
            loads.push_back(
                amiom::placement::Prefetch{
                    amiom::placement::kFirstPrefetchId + static_cast<std::uint32_t>(e),
                    0,
                    static_cast<amiom::placement::Expert>(e)});
        }
        std::atomic<bool> fill_done{false};
        fx.host_cache->start_fill(loads, [&](const amiom::hostcache::HostCacheLoadReport&) {
            fill_done.store(true, std::memory_order_release);
        });
        REQUIRE(fx.reads->wait_pending(static_cast<std::size_t>(fx.experts), std::chrono::milliseconds(5000)));
        // All source slots are loading at dispatch start.
        for (int e = 0; e < fx.experts; ++e) {
            const auto slot = fx.host_cache->find(0, e);
            REQUIRE(slot.has_value());
            if (!(slot)) {
                std::abort();
            }
            REQUIRE(fx.host_cache->state(*slot) == amiom::hostcache::HostCache::State::loading);
        }
        std::uint64_t expected_bytes = 0;
        for (int e = 0; e < fx.experts; ++e) {
            for (const amiom::FileRange& r : fx.form->locate_slices(0, e)) {
                expected_bytes += r.size;
            }
        }
        const std::vector<std::int32_t> picks = fx.default_picks();
        const std::vector<float> weights = fx.default_weights();
        const amiom::Tensor ref = fx.reference_output(picks, weights);
        const amiom::Tensor out = fx.dispatch_mode(DispatchMode::all_cpu, picks, weights);
        fx.check_parity(out, ref, false);
        const auto& t = fx.hook->telemetry();
        CHECK(t.offline_picks == static_cast<std::uint64_t>(fx.active_rows) * static_cast<std::uint64_t>(fx.top_k));
        CHECK(t.ssd_expert_bytes == expected_bytes);
        CHECK(t.h2d_fetch_bytes == 0u);
        CHECK(t.h2d_promo_bytes == 0u);
        CHECK(t.d2h_demote_bytes == 0u);
        CHECK(t.stall_ms > 0.0);
        for (int e = 0; e < fx.experts; ++e) {
            const auto slot = fx.host_cache->find(0, e);
            REQUIRE(slot.has_value());
            if (!(slot)) {
                std::abort();
            }
            CHECK(fx.host_cache->state(*slot) == amiom::hostcache::HostCache::State::resident);
            CHECK((fx.host_cache->flags(*slot) & amiom::hostcache::HostCache::Flag::pinned) == 0u);
        }
        fx.hook->end_step();
    }

    TEST_CASE("Host Cache lease retries after end_waves and transient pins are released") {
        amiom::Device dev(0);
        TinyHookFixture fx(
            dev,
            amiom::gguf::Type::MXFP4,
            amiom::DataType::MXFP4,
            256,
            256,
            2,
            2,
            1,
            1,
            0x123456789ABCDEF0ULL,
            /*has_free_slot=*/false,
            /*custom_writer=*/nullptr,
            /*host_slots=*/1,
            /*prefetch=*/false);
        // Occupy the only slot with a computed-but-not-yet-marked transient for expert 0.
        const auto held = fx.host_cache->lease(0, 0);
        REQUIRE(held.has_value());
        if (!(held)) {
            std::abort();
        }
        fx.host_cache->demand(*held);
        REQUIRE(fx.host_cache->landed(*held).load(std::memory_order_acquire));
        REQUIRE(fx.host_cache->state(*held) == amiom::hostcache::HostCache::State::transient);

        const std::vector<std::int32_t> picks{1, -1};
        const std::vector<float> weights = fx.default_weights();
        const amiom::Tensor ref = fx.reference_output(picks, weights);
        std::uint64_t expert1_bytes = 0;
        for (const amiom::FileRange& r : fx.form->locate_slices(0, 1)) {
            expert1_bytes += r.size;
        }
        const amiom::Tensor out = fx.dispatch_mode(DispatchMode::all_cpu, picks, weights);
        fx.check_parity(out, ref, false);
        const auto& t = fx.hook->telemetry();
        CHECK(t.offline_picks == 1u);
        CHECK(t.ssd_expert_bytes == expert1_bytes);
        CHECK(t.host_cpu_picks == 1u);
        CHECK(t.h2d_fetch_bytes == 0u);
        CHECK_FALSE(fx.host_cache->find(0, 0).has_value());
        const auto slot1 = fx.host_cache->find(0, 1);
        REQUIRE(slot1.has_value());
        if (!(slot1)) {
            std::abort();
        }
        CHECK(fx.host_cache->state(*slot1) == amiom::hostcache::HostCache::State::transient);
        CHECK((fx.host_cache->flags(*slot1) & amiom::hostcache::HostCache::Flag::pinned) == 0u);
        // Pin/unpin works (the dispatch's own transient pin was released before returning).
        CHECK_NOTHROW(fx.host_cache->pin(*slot1));
        CHECK((fx.host_cache->flags(*slot1) & amiom::hostcache::HostCache::Flag::pinned) != 0u);
        CHECK_NOTHROW(fx.host_cache->unpin(*slot1));
        fx.hook->end_step();
    }

    TEST_CASE("non-isolated prefill avoids Host Cache slot exhaustion across bounded transient waves") {
        amiom::Device dev(0);
        constexpr int kExperts = 31;
        constexpr int kTopK = 4;
        constexpr int kRows = 6;  // < 48 tokens => isolate_prefill == false
        constexpr std::uint32_t kReserve = 3;
        constexpr std::uint32_t kResident = 7;
        constexpr std::uint32_t kSlots = kResident + kReserve;
        constexpr std::uint64_t kSeed = 0x5107E001ULL;

        TinyHookFixture fx_full(
            dev,
            amiom::gguf::Type::MXFP4,
            amiom::DataType::MXFP4,
            256,
            256,
            kExperts,
            kTopK,
            kRows,
            kRows,
            kSeed,
            /*has_free_slot=*/false,
            /*custom_writer=*/nullptr,
            /*host_slots=*/kExperts + 2,
            /*prefetch=*/true);

        amiom::placement::HostBudget constrained{};
        constrained.classes = {amiom::placement::HostClass{fx_full.slot_bytes, kSlots, kReserve}};
        constrained.record_class.assign(static_cast<std::size_t>(kExperts), 0);

        ReleaseAllPolicy base_policy;
        RecordingPolicy rec_policy(base_policy);
        TinyHookFixture fx(
            dev,
            amiom::gguf::Type::MXFP4,
            amiom::DataType::MXFP4,
            256,
            256,
            kExperts,
            kTopK,
            kRows,
            kRows,
            kSeed,
            /*has_free_slot=*/false,
            /*custom_writer=*/nullptr,
            /*host_slots=*/0,
            /*prefetch=*/false,
            /*h2d_saturation_queue_us=*/500.0,
            &rec_policy,
            /*hot_expert_zero=*/false,
            std::nullopt,
            constrained);

        // Fill slots - reserve_floor with resident experts 24..30 so only kReserve transient slots remain.
        amiom::placement::Decisions fill{};
        for (int e = 24; e < kExperts; ++e) {
            fill.prefetch.push_back(
                amiom::placement::Prefetch{
                    amiom::placement::kFirstPrefetchId + static_cast<std::uint32_t>(e),
                    0,
                    static_cast<amiom::placement::Expert>(e)});
        }
        fx.host_cache->apply(fill);
        REQUIRE(fx.host_cache->commit_loads().size() == static_cast<std::size_t>(kResident));

        // 24 unique cold experts: 23 offline misses (0..22) > reserve_floor (3) plus 1 resident hit (24).
        std::vector<std::int32_t> picks(static_cast<std::size_t>(kRows * kTopK));
        for (int i = 0; i < 23; ++i) {
            picks[static_cast<std::size_t>(i)] = i;
        }
        picks[23] = 24;
        const std::vector<float> weights = fx.default_weights();

        const amiom::Tensor ref =
            fx_full.dispatch_mode(DispatchMode::hybrid, picks, weights, false, amiom::placement::Phase::prefill, kRows);
        const amiom::Tensor out =
            fx.dispatch_mode(DispatchMode::hybrid, picks, weights, false, amiom::placement::Phase::prefill, kRows);
        CHECK(rec_policy.has_isolate_query);
        CHECK_FALSE(rec_policy.last_isolates);
        CHECK(fx.hook->telemetry().stream_slots == 0u);
        fx.check_parity(out, ref, true);
        for (int e = 0; e < kExperts; ++e) {
            if (const auto slot = fx.host_cache->find(0, e); slot.has_value()) {
                CHECK((fx.host_cache->flags(*slot) & amiom::hostcache::HostCache::Flag::pinned) == 0u);
            }
        }
        fx.hook->end_step();
        fx_full.hook->end_step();
    }

    TEST_CASE("multi-row deterministic decode avoids Host Cache slot exhaustion with bit-exact parity") {
        amiom::Device dev(0);
        struct Case {
            int experts;
            std::uint32_t resident;
            std::uint32_t reserve;
            int offline_misses;
            std::uint64_t seed;
        };
        const std::array<Case, 2> cases{{
            {32, 8u, 13u, 24, 0x5107E101ULL},  // > 13 unique offline misses with reserve_floor = 13
            {28, 8u, 3u, 20, 0x5107E102ULL},   // small reserve_floor = 3 with 20 offline misses + 4 resident hits
        }};
        constexpr int kTopK = 4;
        constexpr int kRows = 6;  // DSpark window() size (1 + 5)

        for (const Case& tc : cases) {
            TinyHookFixture fx_full(
                dev,
                amiom::gguf::Type::MXFP4,
                amiom::DataType::MXFP4,
                256,
                256,
                tc.experts,
                kTopK,
                kRows,
                kRows,
                tc.seed,
                /*has_free_slot=*/false,
                /*custom_writer=*/nullptr,
                /*host_slots=*/tc.experts + 2,
                /*prefetch=*/true);

            amiom::placement::HostBudget constrained{};
            constrained.classes = {
                amiom::placement::HostClass{fx_full.slot_bytes, tc.resident + tc.reserve, tc.reserve}};
            constrained.record_class.assign(static_cast<std::size_t>(tc.experts), 0);

            TinyHookFixture fx(
                dev,
                amiom::gguf::Type::MXFP4,
                amiom::DataType::MXFP4,
                256,
                256,
                tc.experts,
                kTopK,
                kRows,
                kRows,
                tc.seed,
                /*has_free_slot=*/false,
                /*custom_writer=*/nullptr,
                /*host_slots=*/0,
                /*prefetch=*/false,
                /*h2d_saturation_queue_us=*/500.0,
                nullptr,
                /*hot_expert_zero=*/false,
                std::nullopt,
                constrained);

            const int resident_base = tc.experts - static_cast<int>(tc.resident);
            amiom::placement::Decisions fill{};
            for (int e = resident_base; e < tc.experts; ++e) {
                fill.prefetch.push_back(
                    amiom::placement::Prefetch{
                        amiom::placement::kFirstPrefetchId + static_cast<std::uint32_t>(e),
                        0,
                        static_cast<amiom::placement::Expert>(e)});
            }
            fx.host_cache->apply(fill);
            REQUIRE(fx.host_cache->commit_loads().size() == static_cast<std::size_t>(tc.resident));

            std::vector<std::int32_t> picks(static_cast<std::size_t>(kRows * kTopK));
            for (int i = 0; i < kRows * kTopK; ++i) {
                picks[static_cast<std::size_t>(i)] =
                    (i < tc.offline_misses) ? i : (resident_base + (i - tc.offline_misses));
            }
            const std::vector<float> weights = fx.default_weights();

            const amiom::Tensor ref = fx_full.dispatch_mode(DispatchMode::hybrid, picks, weights, true);
            const amiom::Tensor out = fx.dispatch_mode(DispatchMode::hybrid, picks, weights, true);
            CHECK(out.to_vector<std::uint16_t>() == ref.to_vector<std::uint16_t>());
            CHECK(fx.hook->telemetry().stream_slots == 0u);
            for (int e = 0; e < tc.experts; ++e) {
                if (const auto slot = fx.host_cache->find(0, e); slot.has_value()) {
                    CHECK((fx.host_cache->flags(*slot) & amiom::hostcache::HostCache::Flag::pinned) == 0u);
                }
            }
            fx.hook->end_step();
            fx_full.hook->end_step();
        }
    }

    TEST_CASE("multi-row fast decode avoids Host Cache slot exhaustion within 1 BF16 ULP") {
        amiom::Device dev(0);
        auto bf16_ulp_dist = [](std::uint16_t a, std::uint16_t b) -> std::uint32_t {
            auto to_ordered = [](std::uint16_t bits) -> std::int32_t {
                return (bits & 0x8000u) != 0u ? -static_cast<std::int32_t>(bits & 0x7FFFu)
                                              : static_cast<std::int32_t>(bits);
            };
            const std::int32_t d = to_ordered(a) - to_ordered(b);
            return static_cast<std::uint32_t>(d < 0 ? -d : d);
        };
        struct Case {
            int experts;
            std::uint32_t resident;
            std::uint32_t reserve;
            int offline_misses;
            std::uint64_t seed;
        };
        const std::array<Case, 2> cases{{
            {32, 8u, 13u, 24, 0x5107E201ULL},  // > 13 unique offline misses with reserve_floor = 13
            {28, 8u, 3u, 20, 0x5107E202ULL},   // small reserve_floor = 3 with 20 offline misses + 4 resident hits
        }};
        constexpr int kTopK = 4;
        constexpr int kRows = 6;  // DSpark window() size (1 + 5)

        for (const Case& tc : cases) {
            TinyHookFixture fx_full(
                dev,
                amiom::gguf::Type::MXFP4,
                amiom::DataType::MXFP4,
                256,
                256,
                tc.experts,
                kTopK,
                kRows,
                kRows,
                tc.seed,
                /*has_free_slot=*/false,
                /*custom_writer=*/nullptr,
                /*host_slots=*/tc.experts + 2,
                /*prefetch=*/true);

            amiom::placement::HostBudget constrained{};
            constrained.classes = {
                amiom::placement::HostClass{fx_full.slot_bytes, tc.resident + tc.reserve, tc.reserve}};
            constrained.record_class.assign(static_cast<std::size_t>(tc.experts), 0);

            TinyHookFixture fx(
                dev,
                amiom::gguf::Type::MXFP4,
                amiom::DataType::MXFP4,
                256,
                256,
                tc.experts,
                kTopK,
                kRows,
                kRows,
                tc.seed,
                /*has_free_slot=*/false,
                /*custom_writer=*/nullptr,
                /*host_slots=*/0,
                /*prefetch=*/false,
                /*h2d_saturation_queue_us=*/500.0,
                nullptr,
                /*hot_expert_zero=*/false,
                std::nullopt,
                constrained);

            const int resident_base = tc.experts - static_cast<int>(tc.resident);
            amiom::placement::Decisions fill{};
            for (int e = resident_base; e < tc.experts; ++e) {
                fill.prefetch.push_back(
                    amiom::placement::Prefetch{
                        amiom::placement::kFirstPrefetchId + static_cast<std::uint32_t>(e),
                        0,
                        static_cast<amiom::placement::Expert>(e)});
            }
            fx.host_cache->apply(fill);
            REQUIRE(fx.host_cache->commit_loads().size() == static_cast<std::size_t>(tc.resident));

            std::vector<std::int32_t> picks(static_cast<std::size_t>(kRows * kTopK));
            for (int i = 0; i < kRows * kTopK; ++i) {
                picks[static_cast<std::size_t>(i)] =
                    (i < tc.offline_misses) ? i : (resident_base + (i - tc.offline_misses));
            }
            const std::vector<float> weights = fx.default_weights();

            const amiom::Tensor ref = fx_full.dispatch_mode(DispatchMode::hybrid, picks, weights, false);
            const amiom::Tensor out = fx.dispatch_mode(DispatchMode::hybrid, picks, weights, false);
            const std::vector<std::uint16_t> got_bits = out.to_vector<std::uint16_t>();
            const std::vector<std::uint16_t> ref_bits = ref.to_vector<std::uint16_t>();
            REQUIRE(got_bits.size() == ref_bits.size());
            std::uint32_t max_ulp = 0;
            for (std::size_t i = 0; i < got_bits.size(); ++i) {
                max_ulp = std::max(max_ulp, bf16_ulp_dist(got_bits[i], ref_bits[i]));
            }
            CHECK(max_ulp <= 1u);
            CHECK(fx.hook->telemetry().stream_slots == 0u);
            for (int e = 0; e < tc.experts; ++e) {
                if (const auto slot = fx.host_cache->find(0, e); slot.has_value()) {
                    CHECK((fx.host_cache->flags(*slot) & amiom::hostcache::HostCache::Flag::pinned) == 0u);
                }
            }
            fx.hook->end_step();
            fx_full.hook->end_step();
        }
    }

    TEST_CASE("bounded transient waves do not stall on active Host Cache fill while 0-pinned still falls back") {
        amiom::Device dev(0);

        // (a) Active fill held while multi-wave fast decode needs > reserve_floor offline misses:
        // waves execute immediately when >= 1 transient slot is pinned, without calling wait_fill().
        {
            constexpr int kExperts = 12;
            constexpr int kTopK = 4;
            constexpr int kRows = 2;
            constexpr std::uint32_t kFillSlots = 4;
            constexpr std::uint32_t kReserve = 3;
            constexpr std::uint64_t kSeed = 0x5107E301ULL;

            TinyHookFixture fx_probe(
                dev, amiom::gguf::Type::MXFP4, amiom::DataType::MXFP4, 256, 256, kExperts, kTopK, kRows, kRows, kSeed);
            amiom::placement::HostBudget constrained{};
            constrained.classes = {amiom::placement::HostClass{fx_probe.slot_bytes, kFillSlots + kReserve, kReserve}};
            constrained.record_class.assign(static_cast<std::size_t>(kExperts), 0);

            TinyHookFixture fx(
                dev,
                amiom::gguf::Type::MXFP4,
                amiom::DataType::MXFP4,
                256,
                256,
                kExperts,
                kTopK,
                kRows,
                kRows,
                kSeed,
                /*has_free_slot=*/false,
                /*custom_writer=*/nullptr,
                /*host_slots=*/0,
                /*prefetch=*/false,
                /*h2d_saturation_queue_us=*/500.0,
                nullptr,
                /*hot_expert_zero=*/false,
                std::nullopt,
                constrained);

            fx.reads->set_lanes(4);
            fx.reads->set_hold_fill(true);
            std::vector<amiom::placement::Prefetch> loads;
            for (int e = 8; e < kExperts; ++e) {
                loads.push_back(
                    amiom::placement::Prefetch{
                        amiom::placement::kFirstPrefetchId + static_cast<std::uint32_t>(e),
                        0,
                        static_cast<amiom::placement::Expert>(e)});
            }
            std::atomic<bool> fill_done{false};
            fx.host_cache->start_fill(loads, [&](const amiom::hostcache::HostCacheLoadReport&) {
                fill_done.store(true, std::memory_order_release);
            });
            REQUIRE(fx.reads->wait_pending(static_cast<std::size_t>(kFillSlots) * 3u, std::chrono::milliseconds(5000)));

            // 8 unique offline misses (0..7) > reserve_floor (3) while fill for 8..11 stays held.
            const std::vector<std::int32_t> picks{0, 1, 2, 3, 4, 5, 6, 7};
            const std::vector<float> weights = fx.default_weights();
            const amiom::Tensor ref = fx.reference_output(picks, weights);
            const amiom::Tensor out = fx.dispatch_mode(DispatchMode::hybrid, picks, weights, false);
            CHECK_FALSE(fill_done.load(std::memory_order_acquire));
            CHECK(fx.reads->pending_count() == static_cast<std::size_t>(kFillSlots) * 3u);
            CHECK(fx.hook->telemetry().stream_slots == 0u);
            fx.check_parity(out, ref, false);
            for (int e = 0; e < 8; ++e) {
                if (const auto slot = fx.host_cache->find(0, e); slot.has_value()) {
                    CHECK((fx.host_cache->flags(*slot) & amiom::hostcache::HostCache::Flag::pinned) == 0u);
                }
            }
            fx.hook->end_step();
        }

        // (b) With 0 pinned slots in the wave: first reclaims unpinned prior transients via end_waves({})
        // without stalling on active fill; when no slot is reusable even after end_waves({}), falls back to
        // wait_fill() before throwing.
        {
            constexpr int kExperts = 6;
            constexpr int kTopK = 2;
            constexpr int kRows = 1;
            constexpr std::uint32_t kFillSlots = 2;
            constexpr std::uint32_t kReserve = 2;
            constexpr std::uint64_t kSeed = 0x5107E302ULL;

            TinyHookFixture fx_probe(
                dev, amiom::gguf::Type::MXFP4, amiom::DataType::MXFP4, 256, 256, kExperts, kTopK, kRows, kRows, kSeed);
            amiom::placement::HostBudget constrained{};
            constrained.classes = {amiom::placement::HostClass{fx_probe.slot_bytes, kFillSlots + kReserve, kReserve}};
            constrained.record_class.assign(static_cast<std::size_t>(kExperts), 0);

            TinyHookFixture fx(
                dev,
                amiom::gguf::Type::MXFP4,
                amiom::DataType::MXFP4,
                256,
                256,
                kExperts,
                kTopK,
                kRows,
                kRows,
                kSeed,
                /*has_free_slot=*/false,
                /*custom_writer=*/nullptr,
                /*host_slots=*/0,
                /*prefetch=*/false,
                /*h2d_saturation_queue_us=*/500.0,
                nullptr,
                /*hot_expert_zero=*/false,
                std::nullopt,
                constrained);

            fx.reads->set_lanes(2);
            fx.reads->set_hold_fill(true);
            std::vector<amiom::placement::Prefetch> loads{
                {amiom::placement::kFirstPrefetchId + 4u, 0, 4},
                {amiom::placement::kFirstPrefetchId + 5u, 0, 5},
            };
            std::atomic<bool> fill_done{false};
            fx.host_cache->start_fill(loads, [&](const amiom::hostcache::HostCacheLoadReport&) {
                fill_done.store(true, std::memory_order_release);
            });
            REQUIRE(fx.reads->wait_pending(static_cast<std::size_t>(kFillSlots) * 3u, std::chrono::milliseconds(5000)));

            // Occupy both reserve slots with unpinned prior-step transients (not yet end_waves'd).
            const auto t0 = fx.host_cache->lease(0, 0);
            const auto t1 = fx.host_cache->lease(0, 1);
            REQUIRE(t0.has_value());
            if (!(t0)) {
                std::abort();
            }
            REQUIRE(t1.has_value());
            if (!(t1)) {
                std::abort();
            }
            fx.host_cache->demand(*t0);
            fx.host_cache->demand(*t1);
            REQUIRE(fx.host_cache->landed(*t0).load(std::memory_order_acquire));
            REQUIRE(fx.host_cache->landed(*t1).load(std::memory_order_acquire));

            // 0 pinned slots: end_waves({}) reclaims t0/t1 without waiting on the held fill.
            const std::vector<std::int32_t> picks{2, 3};
            const std::vector<float> weights = fx.default_weights();
            const amiom::Tensor ref = fx.reference_output(picks, weights);
            const amiom::Tensor out = fx.dispatch_mode(DispatchMode::hybrid, picks, weights, false);
            CHECK_FALSE(fill_done.load(std::memory_order_acquire));
            fx.check_parity(out, ref, false);

            // Now externally pin both reserve slots so end_waves({}) cannot free any slot:
            // with 0 wave-pinned slots, fallback must invoke wait_fill() before throwing.
            const auto s2 = fx.host_cache->find(0, 2);
            const auto s3 = fx.host_cache->find(0, 3);
            REQUIRE(s2.has_value());
            if (!(s2)) {
                std::abort();
            }
            REQUIRE(s3.has_value());
            if (!(s3)) {
                std::abort();
            }
            fx.host_cache->pin(*s2);
            fx.host_cache->pin(*s3);
            std::thread releaser([&]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                fx.reads->release_pending();
            });
            const std::vector<std::int32_t> miss_picks{0, -1};
            CHECK_THROWS_WITH(
                (void)fx.dispatch_mode(DispatchMode::hybrid, miss_picks, weights, false),
                doctest::Contains("no reusable Host Cache slot"));
            releaser.join();
            CHECK(fill_done.load(std::memory_order_acquire));
            fx.host_cache->unpin(*s2);
            fx.host_cache->unpin(*s3);
            fx.hook->end_step();
        }
    }

    TEST_CASE("prefill uses double-buffered async H2D with separate Event fences and direct per-rank output") {
        amiom::Device dev(0);
        TinyHookFixture fx(dev, amiom::gguf::Type::MXFP4, amiom::DataType::MXFP4, 256, 256, 4, 2, 2, 4);
        const std::vector<std::int32_t> picks = fx.default_picks();
        const std::vector<float> weights = fx.default_weights();
        const amiom::Tensor ref = fx.reference_output(picks, weights);

        fx.hook->reset_prefill_stats();
        const amiom::Tensor out =
            fx.dispatch_mode(DispatchMode::all_cpu, picks, weights, false, amiom::placement::Phase::prefill);
        fx.check_parity(out, ref);
        const auto& stats = fx.hook->prefill_stats();
        const std::uint64_t slice_sum = fx.slice_bytes[0] + fx.slice_bytes[1] + fx.slice_bytes[2];
        CHECK(stats.experts == static_cast<std::uint64_t>(fx.experts));
        CHECK(stats.h2d_bytes == static_cast<std::uint64_t>(fx.experts) * slice_sum);
        CHECK(stats.dma_event_records >= static_cast<std::uint64_t>(fx.experts));
        CHECK(stats.compute_event_records >= static_cast<std::uint64_t>(fx.experts));
        CHECK(stats.max_concurrent_stages == 2u);
        const auto& t = fx.hook->telemetry();
        CHECK(t.h2d_fetch_bytes == static_cast<std::uint64_t>(fx.experts) * slice_sum);
        CHECK(t.loaned_picks == 0u);
        fx.hook->end_step();

        // No cold picks: output is zeroed (all live picks are -1 sentinels).
        std::vector<std::int32_t> no_cold = picks;
        for (std::size_t i = 0; i < static_cast<std::size_t>(fx.active_rows) * static_cast<std::size_t>(fx.top_k);
             ++i) {
            no_cold[i] = -1;
        }
        const amiom::Tensor zero_out =
            fx.dispatch_mode(DispatchMode::hybrid, no_cold, weights, false, amiom::placement::Phase::prefill);
        for (const std::uint16_t bits : zero_out.to_vector<std::uint16_t>()) {
            CHECK(bits == 0u);
        }
        fx.hook->end_step();
    }

    TEST_CASE("prefill double-buffering covers 4 ranks, GGML quants, overlap, and empty-rank zeroing") {
        std::array<std::unique_ptr<amiom::Device>, 4> owned;
        std::vector<amiom::Device*> devs;
        for (int r = 0; r < 4; ++r) {
            owned[static_cast<std::size_t>(r)] = std::make_unique<amiom::Device>(0);
            devs.push_back(owned[static_cast<std::size_t>(r)].get());
        }
        struct QuantCase {
            amiom::gguf::Type type;
            amiom::DataType dt;
            const char* name;
        };
        const std::array<QuantCase, 2> cases{{
            {amiom::gguf::Type::MXFP4, amiom::DataType::MXFP4, "MXFP4"},
            {amiom::gguf::Type::IQ3_XXS, amiom::DataType::IQ3_XXS, "IQ3_XXS"},
        }};
        for (const QuantCase& qc : cases) {
            INFO("quant=" << qc.name);
            TinyHookFixture fx(devs, qc.type, qc.dt, 256, 256, 8, 2, 4, 4);
            const std::vector<std::int32_t> picks = fx.default_picks();
            const std::vector<float> weights = fx.default_weights();
            const amiom::Tensor ref = fx.reference_output(picks, weights);
            const std::uint64_t slice_sum = fx.slice_bytes[0] + fx.slice_bytes[1] + fx.slice_bytes[2];

            fx.hook->reset_prefill_stats();
            const std::vector<amiom::Tensor> outs = fx.dispatch_per_rank(
                DispatchMode::hybrid,
                picks,
                weights,
                false,
                amiom::placement::Phase::prefill,
                /*prompt_tokens=*/-1,
                /*poison_outputs=*/true);
            REQUIRE(outs.size() == 4u);
            fx.check_collated_parity(outs, ref, /*strict=*/true, /*distributed=*/true);
            const auto& stats = fx.hook->prefill_stats();
            CHECK(stats.experts == 8u);
            CHECK(stats.h2d_bytes == 8u * slice_sum);
            CHECK(stats.dma_event_records == 8u);
            CHECK(stats.compute_event_records == 8u);
            // Each rank owns two experts with two stages: measured in-flight concurrency reaches exactly 2.
            CHECK(stats.max_concurrent_stages == 2u);
            CHECK(fx.hook->telemetry().h2d_fetch_bytes == 8u * slice_sum);
            CHECK(fx.hook->telemetry().loaned_picks == 0u);
            for (const amiom::Tensor& out : outs) {
                bool nonzero = false;
                for (const std::uint16_t bits : out.to_vector<std::uint16_t>()) {
                    nonzero = nonzero || bits != 0u;
                }
                CHECK(nonzero);
            }
            fx.hook->end_step();

            // Only experts 0 and 1 are picked: ranks 2 and 3 own no Cold Expert and their outputs are zeroed.
            std::vector<std::int32_t> two_picks(picks.size(), -1);
            const std::size_t live = static_cast<std::size_t>(fx.active_rows) * static_cast<std::size_t>(fx.top_k);
            for (std::size_t i = 0; i < live; ++i) {
                two_picks[i] = static_cast<std::int32_t>(i % 2u);
            }
            const amiom::Tensor ref2 = fx.reference_output(two_picks, weights);
            const std::vector<amiom::Tensor> outs2 = fx.dispatch_per_rank(
                DispatchMode::hybrid,
                two_picks,
                weights,
                false,
                amiom::placement::Phase::prefill,
                /*prompt_tokens=*/-1,
                /*poison_outputs=*/true);
            fx.check_collated_parity(outs2, ref2, /*strict=*/true, /*distributed=*/true);
            for (int r = 2; r < 4; ++r) {
                for (const std::uint16_t bits : outs2[static_cast<std::size_t>(r)].to_vector<std::uint16_t>()) {
                    CHECK(bits == 0u);
                }
            }
            fx.hook->end_step();
        }
    }

    TEST_CASE("decode validates every rank ffn_x before starting the CPU kernel and remains reusable") {
        std::array<std::unique_ptr<amiom::Device>, 4> owned;
        std::vector<amiom::Device*> devs;
        for (int r = 0; r < 4; ++r) {
            owned[static_cast<std::size_t>(r)] = std::make_unique<amiom::Device>(0);
            devs.push_back(owned[static_cast<std::size_t>(r)].get());
        }
        TinyHookFixture fx(devs, amiom::gguf::Type::MXFP4, amiom::DataType::MXFP4, 256, 256, 8, 2, 4, 4);
        const std::vector<std::int32_t> picks = fx.default_picks();
        const std::vector<float> weights = fx.default_weights();
        const amiom::Shape out_shape{static_cast<std::size_t>(fx.bucket_rows), fx.dim};
        std::vector<amiom::Tensor> outs;
        outs.reserve(4);
        for (int r = 0; r < 4; ++r) {
            outs.push_back(amiom::zeros(out_shape, amiom::DataType::BF16, *devs[static_cast<std::size_t>(r)]));
        }
        std::vector<amiom::Tensor> xs = fx.x_devs;
        xs[1] = amiom::zeros(amiom::Shape{1u, fx.dim}, amiom::DataType::BF16, *devs[1]);
        std::vector<std::vector<std::int32_t>> hots(4);
        std::vector<std::span<std::int32_t>> hot_spans(4);
        for (int r = 0; r < 4; ++r) {
            hots[static_cast<std::size_t>(r)].assign(
                static_cast<std::size_t>(fx.bucket_rows) * static_cast<std::size_t>(fx.top_k), 99);
            hot_spans[static_cast<std::size_t>(r)] = std::span<std::int32_t>{hots[static_cast<std::size_t>(r)]};
        }
        amiom::model::ColdExpertDispatchArgs args{};
        args.layer = 0;
        args.active_rows = fx.active_rows;
        args.bucket_rows = fx.bucket_rows;
        args.top_k = fx.top_k;
        args.picks_host = picks;
        args.weights_host = weights;
        args.ffn_x_device = &xs[0];
        args.local_hot_ids_host_out = std::span<std::span<std::int32_t>>{hot_spans.data(), hot_spans.size()};
        args.cold_out_rank0 = &outs[0];
        args.compute_stream_rank0 = &devs[0]->compute_stream();
        args.ffn_x_per_rank = std::span<const amiom::Tensor>{xs.data(), xs.size()};
        args.cold_out_per_rank = std::span<amiom::Tensor>{outs.data(), outs.size()};
        CHECK_THROWS_AS(fx.hook->dispatch(args), std::invalid_argument);

        const std::vector<amiom::Tensor> good = fx.dispatch_per_rank(DispatchMode::hybrid, picks, weights);
        const amiom::Tensor ref = fx.reference_output(picks, weights);
        fx.check_collated_parity(good, ref, false);
        fx.hook->end_step();
    }

    TEST_CASE("ExpertCache promotion/demotion telemetry deltas flow into placement telemetry") {
        amiom::Device dev(0);
        TinyHookFixture fx(
            dev,
            amiom::gguf::Type::MXFP4,
            amiom::DataType::MXFP4,
            256,
            256,
            4,
            2,
            2,
            2,
            0x123456789ABCDEF0ULL,
            /*has_free_slot=*/false,
            /*custom_writer=*/nullptr,
            /*host_slots=*/6,
            /*prefetch=*/true,
            /*h2d_saturation_queue_us=*/500.0,
            /*policy_override=*/nullptr,
            /*hot_expert_zero=*/true);
        // Victim expert 0 has no resident Host Cache copy, so replacing it with expert 1 demotes it via D2H.
        amiom::placement::Decisions evict{};
        evict.host_evict.push_back(amiom::placement::ExpertRef{0, 0});
        fx.host_cache->apply(evict);
        REQUIRE_FALSE(fx.host_cache->find(0, 0).has_value());
        amiom::placement::Decisions promote{};
        promote.promote.push_back(
            amiom::placement::Promotion{
                .id = 7,
                .layer = 0,
                .expert = 1,
                .replaces = 0,
                .card = 0,
            });
        fx.expert_cache->apply(promote);
        std::vector<amiom::placement::Result> results;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (results.empty() && std::chrono::steady_clock::now() < deadline) {
            auto batch = fx.expert_cache->commit();
            results.insert(results.end(), std::make_move_iterator(batch.begin()), std::make_move_iterator(batch.end()));
            if (results.empty()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        REQUIRE(results.size() == 1u);
        CHECK(results[0].status == amiom::placement::Result::Status::done);
        REQUIRE(fx.expert_cache->stats().d2h_demotion_bytes > 0u);

        std::vector<std::int32_t> no_cold(
            static_cast<std::size_t>(fx.bucket_rows) * static_cast<std::size_t>(fx.top_k), -1);
        const std::vector<float> weights = fx.default_weights();
        fx.hook->reset_telemetry();
        (void)fx.dispatch_mode(DispatchMode::hybrid, no_cold, weights);
        fx.hook->end_step();
        const auto& t = fx.hook->telemetry();
        CHECK(t.d2h_demote_bytes > 0u);
        CHECK(t.h2d_promo_bytes > 0u);
    }

    TEST_CASE("active decode PCIe fetch preempts in-flight 512 KiB promotion at a chunk boundary") {
        amiom::Device dev(0);
        ChunkGateWriter writer(/*wait_for_external_gate=*/true);
        TinyHookFixture fx(
            dev,
            amiom::gguf::Type::MXFP4,
            amiom::DataType::MXFP4,
            1024,
            1024,
            1,
            1,
            2,
            4,
            0x123456789ABCDEF0ULL,
            /*has_free_slot=*/true,
            &writer);
        writer.set_gate(fx.gate);
        amiom::placement::Decisions promote{};
        promote.promote.push_back(
            amiom::placement::Promotion{
                .id = 1,
                .layer = 0,
                .expert = 0,
                .replaces = -1,
                .card = 0,
            });
        fx.expert_cache->apply(promote);
        REQUIRE(writer.wait_first_started(std::chrono::milliseconds(5000)));

        const std::vector<std::int32_t> picks = fx.default_picks();
        const std::vector<float> weights = fx.default_weights();
        const amiom::Tensor ref = fx.reference_output(picks, weights);
        const amiom::Tensor out = fx.dispatch_mode(DispatchMode::all_pcie, picks, weights);
        fx.check_parity(out, ref, true);

        std::vector<amiom::placement::Result> results;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (results.empty() && std::chrono::steady_clock::now() < deadline) {
            auto batch = fx.expert_cache->commit();
            results.insert(results.end(), std::make_move_iterator(batch.begin()), std::make_move_iterator(batch.end()));
            if (results.empty()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        REQUIRE(results.size() == 1u);
        CHECK(results[0].status == amiom::placement::Result::Status::done);
        fx.hook->end_step();

        CHECK(writer.saw_gate_active());
        CHECK_FALSE(writer.second_while_active());
        const std::vector<std::size_t> chunks = writer.chunk_sizes();
        REQUIRE(chunks.size() >= 2u);
        std::size_t largest = 0;
        for (const std::size_t n : chunks) {
            CHECK(n <= 512u * 1024u);
            largest = std::max(largest, n);
        }
        CHECK(largest == 512u * 1024u);
        CHECK(fx.hook->telemetry().h2d_promo_bytes > 0u);
    }

    TEST_CASE("failed Host Cache reads throw without corrupting the cold output") {
        amiom::Device dev(0);
        TinyHookFixture fx(dev, amiom::gguf::Type::MXFP4, amiom::DataType::MXFP4, 256, 256, 4, 2, 2, 4);
        // Build a fresh Host Cache whose reads always fail.
        FakeHostReads failing(fx.file_bytes, true);
        amiom::hostcache::HostCacheConfig hcfg{};
        hcfg.layers = 1;
        hcfg.experts = static_cast<std::uint16_t>(fx.experts);
        hcfg.register_with_hip = true;
        hcfg.touch_threads = 1;
        amiom::hostcache::HostCache bad_cache(fx.budget, fx.records, failing, hcfg);
        DummySlotWriter writer;
        amiom::cache::PromotionPacingGate gate;
        amiom::cache::ExpertCache bad_ec(
            fx.table, writer, &bad_cache, nullptr, gate, amiom::cache::ExpertCacheConfig{});
        HybridColdExpertHook bad_hook(
            std::span<amiom::Device* const>{fx.devices.data(), fx.devices.size()},
            fx.form.get(),
            &bad_cache,
            &bad_ec,
            &fx.policy,
            fx.shape,
            fx.cfg);

        const std::vector<std::int32_t> picks = fx.default_picks();
        const std::vector<float> weights = fx.default_weights();
        amiom::Tensor sentinel = amiom::Tensor::from_vector<std::uint16_t>(
            std::vector<std::uint16_t>(static_cast<std::size_t>(fx.bucket_rows) * fx.dim, 0x3F80u),
            amiom::Shape{static_cast<std::size_t>(fx.bucket_rows), fx.dim},
            amiom::DataType::BF16,
            dev);
        std::array<amiom::Tensor, 1> outs{sentinel};
        std::array<amiom::Tensor, 1> xs{fx.x_dev};
        std::vector<std::int32_t> local_hot(
            static_cast<std::size_t>(fx.bucket_rows) * static_cast<std::size_t>(fx.top_k), 99);
        std::array<std::span<std::int32_t>, 1> hot_spans{local_hot};
        amiom::model::ColdExpertDispatchArgs args{};
        args.layer = 0;
        args.active_rows = fx.active_rows;
        args.bucket_rows = fx.bucket_rows;
        args.top_k = fx.top_k;
        args.picks_host = picks;
        args.weights_host = weights;
        args.ffn_x_device = &fx.x_dev;
        args.local_hot_ids_host_out = hot_spans;
        args.cold_out_rank0 = &sentinel;
        args.ffn_x_per_rank = std::span<const amiom::Tensor>{xs.data(), 1};
        args.cold_out_per_rank = std::span<amiom::Tensor>{outs.data(), 1};
        CHECK_THROWS_AS(bad_hook.dispatch(args), std::runtime_error);
        dev.compute_stream().synchronize();
        for (const std::uint16_t bits : sentinel.to_vector<std::uint16_t>()) {
            CHECK(bits == 0x3F80u);
        }
    }

    TEST_CASE("cold expert dispatch request fills per-rank views in place") {
        static_assert(!std::is_copy_constructible_v<amiom::model::detail::ColdExpertDispatchRequest>);
        static_assert(!std::is_move_constructible_v<amiom::model::detail::ColdExpertDispatchRequest>);
        amiom::Device dev(0);
        amiom::model::BackboneStepBuffers::State st;
        st.world_size = 2;
        st.ranks.resize(2);
        const amiom::Shape rd{40u, 4u};
        for (int r = 0; r < 2; ++r) {
            st.ranks[static_cast<std::size_t>(r)].ffn_x = amiom::zeros(rd, amiom::DataType::BF16, dev);
            st.ranks[static_cast<std::size_t>(r)].cold_out_rank0 = amiom::zeros(rd, amiom::DataType::BF16, dev);
        }
        std::vector<std::int32_t> picks(80, 0);
        std::vector<float> weights(80, 1.0f);
        std::array<std::vector<std::int32_t>, 2> hots{
            std::vector<std::int32_t>(80, 99), std::vector<std::int32_t>(80, 99)};
        std::array<std::span<std::int32_t>, 2> hot_spans{
            std::span<std::int32_t>{hots[0]}, std::span<std::int32_t>{hots[1]}};
        amiom::model::detail::ColdExpertDispatchRequest req;
        amiom::model::detail::fill_cold_expert_dispatch_request(
            req, 0, 2, 2, /*prompt_tokens=*/0, 2, 4, st, 2, dev.compute_stream(), picks, weights, hot_spans);
        CHECK(req.args.layer == 0);
        CHECK(req.args.active_rows == 2);
        CHECK(req.args.bucket_rows == 2);
        CHECK(req.args.top_k == 2);
        CHECK(req.args.ffn_x_device == &req.ffn_x_views[0]);
        CHECK(req.args.cold_out_rank0 == &req.cold_out_views[0]);
        CHECK(req.args.ffn_x_per_rank.data() == req.ffn_x_views.data());
        CHECK(req.args.ffn_x_per_rank.size() == 2u);
        CHECK(req.args.cold_out_per_rank.data() == req.cold_out_views.data());
        CHECK(req.args.cold_out_per_rank.size() == 2u);
        const amiom::Shape decode_shape{2u, 4u};
        for (int r = 0; r < 2; ++r) {
            const auto ru = static_cast<std::size_t>(r);
            CHECK(req.ffn_x_views[ru].data() == st.ranks[ru].ffn_x.data());
            CHECK(req.cold_out_views[ru].data() == st.ranks[ru].cold_out_rank0.data());
            CHECK(req.ffn_x_views[ru].shape() == decode_shape);
            CHECK(req.ffn_x_views[ru].dtype() == amiom::DataType::BF16);
            CHECK(req.cold_out_views[ru].shape() == decode_shape);
        }
        CHECK(req.args.phase == amiom::placement::Phase::decode);
        CHECK(req.args.prompt_tokens == 0);

        // Small-bucket prefill tail: a non-zero prompt extent marks prefill even when bucket_rows <= 32.
        amiom::model::detail::fill_cold_expert_dispatch_request(
            req, 0, 8, 8, /*prompt_tokens=*/72, 2, 4, st, 2, dev.compute_stream(), picks, weights, hot_spans);
        CHECK(req.args.active_rows == 8);
        CHECK(req.args.bucket_rows == 8);
        CHECK(req.args.phase == amiom::placement::Phase::prefill);
        CHECK(req.args.prompt_tokens == 72);
        CHECK(req.ffn_x_views[0].shape() == amiom::Shape{8u, 4u});

        // Unset prompt extent with a >32-row bucket keeps the legacy active_rows fallback.
        amiom::model::detail::fill_cold_expert_dispatch_request(
            req, 0, 8, 40, /*prompt_tokens=*/0, 2, 4, st, 2, dev.compute_stream(), picks, weights, hot_spans);
        CHECK(req.args.active_rows == 8);
        CHECK(req.args.bucket_rows == 40);
        CHECK(req.args.phase == amiom::placement::Phase::prefill);
        CHECK(req.args.prompt_tokens == 8);
        CHECK(req.ffn_x_views[0].shape() == rd);
    }

    TEST_CASE("DoubleBufferedPrefillH2d batches accumulate F32 across execute calls and finalize once") {
        amiom::Device dev(0);
        TinyHookFixture fx(dev, amiom::gguf::Type::MXFP4, amiom::DataType::MXFP4, 256, 256, 4, 2, 4, 4);
        DoubleBufferedPrefillH2d prefill(
            std::span<amiom::Device* const>{fx.devices.data(), fx.devices.size()},
            fx.table,
            fx.shape,
            fx.bucket_rows,
            /*stages_per_rank=*/2);
        const std::vector<std::int32_t> picks = fx.default_picks();
        const std::vector<float> weights = fx.default_weights();
        std::vector<amiom::moe::PrefillExpertRecord> records;
        for (int e = 0; e < fx.experts; ++e) {
            const auto slot = fx.host_cache->find(0, e);
            REQUIRE(slot.has_value());
            if (!(slot)) {
                std::abort();
            }
            records.push_back(amiom::moe::PrefillExpertRecord{e, slot->data});
        }
        const amiom::Shape out_shape{static_cast<std::size_t>(fx.bucket_rows), fx.dim};
        amiom::moe::PrefillH2dArgs args{};
        args.layer = 0;
        args.active_rows = fx.active_rows;
        args.bucket_rows = fx.bucket_rows;
        args.top_k = fx.top_k;
        args.picks_host = picks;
        args.weights_host = weights;
        args.ffn_x_device = &fx.x_dev;
        args.compute_stream_rank0 = &dev.compute_stream();

        std::vector<amiom::Tensor> one_shot{amiom::zeros(out_shape, amiom::DataType::BF16, dev)};
        args.experts = records;
        args.cold_out_per_rank = one_shot;
        prefill.execute(args);
        const amiom::Tensor ref = fx.reference_output(picks, weights);
        fx.check_parity(one_shot[0], ref, true);
        const amiom::moe::PrefillH2dStats one_stats = prefill.stats();
        CHECK(one_stats.experts == 4u);
        CHECK(one_stats.dma_event_records == 4u);
        CHECK(one_stats.compute_event_records == 4u);

        prefill.reset_stats();
        std::vector<amiom::Tensor> batched{amiom::Tensor::from_vector<std::uint16_t>(
            std::vector<std::uint16_t>(static_cast<std::size_t>(fx.bucket_rows) * fx.dim, 0x3F80u),
            out_shape,
            amiom::DataType::BF16,
            dev)};
        args.cold_out_per_rank = batched;
        args.experts = std::span<const amiom::moe::PrefillExpertRecord>{records.data(), 2u};
        args.reset_accum = true;
        args.finalize = false;
        prefill.execute(args);
        for (const std::uint16_t bits : batched[0].to_vector<std::uint16_t>()) {
            CHECK(bits == 0x3F80u);
        }
        args.experts = std::span<const amiom::moe::PrefillExpertRecord>{records.data() + 2, 2u};
        args.reset_accum = false;
        args.finalize = true;
        prefill.execute(args);
        CHECK(batched[0].to_vector<std::uint16_t>() == one_shot[0].to_vector<std::uint16_t>());
        fx.check_parity(batched[0], ref, true);
        const amiom::moe::PrefillH2dStats batch_stats = prefill.stats();
        CHECK(batch_stats.experts == 4u);
        CHECK(batch_stats.dma_event_records == 4u);
        CHECK(batch_stats.compute_event_records == 4u);
        CHECK(batch_stats.max_concurrent_stages == one_stats.max_concurrent_stages);

        std::vector<amiom::Tensor> zero_out{amiom::Tensor::from_vector<std::uint16_t>(
            std::vector<std::uint16_t>(static_cast<std::size_t>(fx.bucket_rows) * fx.dim, 0x3F80u),
            out_shape,
            amiom::DataType::BF16,
            dev)};
        args.experts = {};
        args.cold_out_per_rank = zero_out;
        args.reset_accum = true;
        args.finalize = true;
        prefill.execute(args);
        for (const std::uint16_t bits : zero_out[0].to_vector<std::uint16_t>()) {
            CHECK(bits == 0u);
        }
    }

    TEST_CASE("prefill double buffering overlaps next-stage DMA with pending stage compute") {
        amiom::Device dev(0);
        TinyHookFixture fx(dev, amiom::gguf::Type::MXFP4, amiom::DataType::MXFP4, 256, 256, 4, 2, 4, 4);
        DoubleBufferedPrefillH2d prefill(
            std::span<amiom::Device* const>{fx.devices.data(), fx.devices.size()},
            fx.table,
            fx.shape,
            fx.bucket_rows,
            /*stages_per_rank=*/2);
        const std::vector<std::int32_t> picks = fx.default_picks();
        const std::vector<float> weights = fx.default_weights();
        std::vector<amiom::moe::PrefillExpertRecord> records;
        for (int e = 0; e < fx.experts; ++e) {
            const auto slot = fx.host_cache->find(0, e);
            REQUIRE(slot.has_value());
            if (!(slot)) {
                std::abort();
            }
            records.push_back(amiom::moe::PrefillExpertRecord{e, slot->data});
        }
        const amiom::Shape out_shape{static_cast<std::size_t>(fx.bucket_rows), fx.dim};
        std::vector<amiom::Tensor> outs{amiom::zeros(out_shape, amiom::DataType::BF16, dev)};
        std::vector<amiom::moe::PrefillStageEvent> trace;
        amiom::moe::PrefillH2dArgs args{};
        args.layer = 0;
        args.active_rows = fx.active_rows;
        args.bucket_rows = fx.bucket_rows;
        args.top_k = fx.top_k;
        args.picks_host = picks;
        args.weights_host = weights;
        args.experts = records;
        args.ffn_x_device = &fx.x_dev;
        args.cold_out_per_rank = outs;
        args.compute_stream_rank0 = &dev.compute_stream();
        args.trace = &trace;
        prefill.execute(args);
        const amiom::Tensor ref = fx.reference_output(picks, weights);
        fx.check_parity(outs[0], ref, true);
        const auto& stats = prefill.stats();
        CHECK(stats.experts == 4u);
        CHECK(stats.dma_event_records == 4u);
        CHECK(stats.compute_event_records == 4u);

        // Independently derive in-flight concurrency and overlap ordering from the stage trace.
        std::array<std::uint8_t, 2> in_flight{};
        std::uint32_t trace_max = 0;
        std::uint64_t dma_events = 0;
        std::uint64_t compute_events = 0;
        std::uint64_t sync_events = 0;
        for (const amiom::moe::PrefillStageEvent& ev : trace) {
            REQUIRE(ev.rank == 0);
            REQUIRE(ev.stage >= 0);
            REQUIRE(ev.stage < 2);
            const auto s = static_cast<std::size_t>(ev.stage);
            if (ev.kind == amiom::moe::PrefillStageEvent::Kind::dma_enqueued) {
                CHECK(in_flight[s] == 0u);
                in_flight[s] = 1u;
                std::uint32_t active = 0;
                for (const std::uint8_t v : in_flight) {
                    active += v != 0u ? 1u : 0u;
                }
                trace_max = std::max(trace_max, active);
                ++dma_events;
            } else if (ev.kind == amiom::moe::PrefillStageEvent::Kind::compute_enqueued) {
                CHECK(in_flight[s] == 1u);
                ++compute_events;
            } else {
                CHECK(in_flight[s] == 1u);
                in_flight[s] = 0u;
                ++sync_events;
            }
        }
        CHECK(dma_events == 4u);
        CHECK(compute_events == 4u);
        CHECK(sync_events == 4u);
        CHECK(trace_max == 2u);
        CHECK(stats.max_concurrent_stages == trace_max);
        for (const std::uint8_t v : in_flight) {
            CHECK(v == 0u);
        }
        const auto index_of = [&](amiom::moe::PrefillStageEvent::Kind kind, int stage, std::int32_t expert) {
            for (std::size_t i = 0; i < trace.size(); ++i) {
                if (trace[i].kind == kind && trace[i].stage == stage && trace[i].expert == expert) {
                    return static_cast<int>(i);
                }
            }
            return -1;
        };
        const int compute0 = index_of(amiom::moe::PrefillStageEvent::Kind::compute_enqueued, 0, 0);
        const int dma1 = index_of(amiom::moe::PrefillStageEvent::Kind::dma_enqueued, 1, 1);
        const int sync0 = index_of(amiom::moe::PrefillStageEvent::Kind::compute_synchronized, 0, 0);
        const int dma2 = index_of(amiom::moe::PrefillStageEvent::Kind::dma_enqueued, 0, 2);
        REQUIRE(compute0 >= 0);
        REQUIRE(dma1 >= 0);
        REQUIRE(sync0 >= 0);
        REQUIRE(dma2 >= 0);
        // Stage 1's DMA is issued while stage 0's compute fence is still pending, and stage 0 is reused
        // only after its compute fence is synchronized: a serialized loop fails these orderings.
        CHECK(compute0 < dma1);
        CHECK(dma1 < sync0);
        CHECK(sync0 < dma2);
    }

    TEST_CASE("deterministic reduce folds loaned-slot, CPU, and PCIe contributions in ascending expert ID") {
        amiom::Device dev(0);
        TinyHookFixture fx(dev, amiom::gguf::Type::MXFP4, amiom::DataType::MXFP4, 256, 256, 4, 2, 4, 4);
        const std::vector<std::int32_t> picks = fx.default_picks();
        const std::vector<float> weights = fx.default_weights();
        fx.attach_loaned_experts(2);  // experts 0 and 1 are loaned; experts 2 and 3 stay Host Cache cold
        const std::vector<int> host_rows{2, 2};
        const std::vector<std::int32_t> host_ids{2, 3};
        const MinimaxSplitter splitter(CostModelSeeds::gpu4());
        const SplitPlan split = splitter.split(host_rows, host_ids, ExpertQuantClass::mxfp4);
        REQUIRE(split.cpu_experts > 0u);
        REQUIRE(split.gpu_experts > 0u);
        std::array<bool, 4> use_cpu{};
        for (std::size_t j = 0; j < host_ids.size(); ++j) {
            use_cpu[static_cast<std::size_t>(host_ids[j])] = split.on_gpu[j] == 0u;
        }
        REQUIRE(use_cpu[2] != use_cpu[3]);
        std::vector<std::vector<float>> contrib(4);
        for (int e = 0; e < fx.experts; ++e) {
            contrib[static_cast<std::size_t>(e)] = use_cpu[static_cast<std::size_t>(e)]
                                                       ? fx.contribution_f32_cpu(e, picks, weights)
                                                       : fx.contribution_f32_gpu(e, picks, weights);
        }
        std::vector<F32Contribution> list;
        for (int e = 0; e < fx.experts; ++e) {
            const auto& values = contrib[static_cast<std::size_t>(e)];
            list.push_back(F32Contribution{e, std::span<const float>{values.data(), values.size()}});
        }
        std::vector<float> folded(contrib[0].size(), 0.0f);
        reduce_f32_ascending(list, folded);
        std::vector<std::uint16_t> expected(folded.size());
        for (std::size_t i = 0; i < folded.size(); ++i) {
            expected[i] = amiom::BFloat16::from_float_rne(folded[i]).bits;
        }

        const amiom::Tensor det = fx.dispatch_mode(DispatchMode::hybrid, picks, weights, /*deterministic=*/true);
        const auto& t = fx.hook->telemetry();
        CHECK(t.loaned_picks == 4u);
        CHECK(t.host_cpu_picks == 2u);
        CHECK(t.host_pcie_picks == 2u);
        CHECK(t.h2d_fetch_bytes == fx.slice_bytes[0] + fx.slice_bytes[1] + fx.slice_bytes[2]);
        CHECK(det.to_vector<std::uint16_t>() == expected);
        fx.hook->end_step();
    }

    TEST_CASE("deterministic all-CPU dispatch validates only rank 0 when per-rank ffn_x is absent") {
        std::array<std::unique_ptr<amiom::Device>, 4> owned;
        std::vector<amiom::Device*> devs;
        for (int r = 0; r < 4; ++r) {
            owned[static_cast<std::size_t>(r)] = std::make_unique<amiom::Device>(0);
            devs.push_back(owned[static_cast<std::size_t>(r)].get());
        }
        TinyHookFixture fx(devs, amiom::gguf::Type::MXFP4, amiom::DataType::MXFP4, 256, 256, 4, 2, 4, 4);
        const std::vector<std::int32_t> picks = fx.default_picks();
        const std::vector<float> weights = fx.default_weights();
        const amiom::Tensor ref = fx.reference_output(picks, weights);
        const amiom::Shape out_shape{static_cast<std::size_t>(fx.bucket_rows), fx.dim};
        const std::uint64_t live = static_cast<std::uint64_t>(fx.active_rows) * static_cast<std::uint64_t>(fx.top_k);
        for (const bool deterministic : {true, false}) {
            INFO("deterministic=" << deterministic);
            fx.hook->set_mode(DispatchMode::all_cpu);
            fx.hook->reset_telemetry();
            std::vector<amiom::Tensor> outs;
            outs.reserve(4);
            for (int r = 0; r < 4; ++r) {
                outs.push_back(amiom::zeros(out_shape, amiom::DataType::BF16, *devs[static_cast<std::size_t>(r)]));
            }
            std::array<std::vector<std::int32_t>, 4> hots;
            std::array<std::span<std::int32_t>, 4> hot_spans;
            for (int r = 0; r < 4; ++r) {
                hots[static_cast<std::size_t>(r)].assign(
                    static_cast<std::size_t>(fx.bucket_rows) * static_cast<std::size_t>(fx.top_k), 99);
                hot_spans[static_cast<std::size_t>(r)] = std::span<std::int32_t>{hots[static_cast<std::size_t>(r)]};
            }
            amiom::model::ColdExpertDispatchArgs args{};
            args.layer = 0;
            args.active_rows = fx.active_rows;
            args.bucket_rows = fx.bucket_rows;
            args.top_k = fx.top_k;
            args.picks_host = picks;
            args.weights_host = weights;
            args.ffn_x_device = &fx.x_devs[0];  // ffn_x_per_rank intentionally empty
            args.local_hot_ids_host_out = std::span<std::span<std::int32_t>>{hot_spans.data(), hot_spans.size()};
            args.cold_out_rank0 = &outs[0];
            args.compute_stream_rank0 = &fx.devices[0]->compute_stream();
            args.cold_out_per_rank = std::span<amiom::Tensor>{outs.data(), outs.size()};
            args.phase = amiom::placement::Phase::decode;
            args.prompt_tokens = 0;
            args.deterministic_reduce = deterministic;
            CHECK_NOTHROW(fx.hook->dispatch(args));
            for (amiom::Device* d : fx.devices) {
                d->compute_stream().synchronize();
            }
            fx.check_parity(outs[0], ref, /*strict=*/false);
            const auto& t = fx.hook->telemetry();
            CHECK(t.host_cpu_picks == live);
            CHECK(t.host_pcie_picks == 0u);
            CHECK(t.loaned_picks == 0u);
            CHECK(t.h2d_fetch_bytes == 0u);
            for (int r = 1; r < 4; ++r) {
                for (const std::uint16_t bits : outs[static_cast<std::size_t>(r)].to_vector<std::uint16_t>()) {
                    CHECK(bits == 0u);
                }
            }
            fx.hook->end_step();
        }
    }

    TEST_CASE("invalid dispatch leaves policy, Host Cache slots, hot ids, and step state untouched") {
        amiom::Device dev(0);
        ReleaseAllPolicy inner_policy;
        RecordingPolicy rec(inner_policy);
        TinyHookFixture fx(
            dev,
            amiom::gguf::Type::MXFP4,
            amiom::DataType::MXFP4,
            256,
            256,
            4,
            2,
            2,
            4,
            0x123456789ABCDEF0ULL,
            /*has_free_slot=*/false,
            /*custom_writer=*/nullptr,
            /*host_slots=*/0,
            /*prefetch=*/false,
            /*h2d_saturation_queue_us=*/500.0,
            /*policy_override=*/&rec);
        const std::vector<std::int32_t> picks = fx.default_picks();
        const std::vector<float> weights = fx.default_weights();
        const amiom::Shape out_shape{static_cast<std::size_t>(fx.bucket_rows), fx.dim};
        const std::size_t total_entries = static_cast<std::size_t>(fx.bucket_rows) * static_cast<std::size_t>(fx.top_k);
        for (const bool deterministic : {false, true}) {
            INFO("deterministic=" << deterministic);
            fx.hook->set_mode(DispatchMode::all_cpu);
            fx.hook->reset_telemetry();
            std::vector<amiom::Tensor> outs{amiom::zeros(out_shape, amiom::DataType::BF16, dev)};
            std::vector<std::int32_t> local_hot(total_entries, 99);
            std::array<std::span<std::int32_t>, 1> hot_spans{std::span<std::int32_t>{local_hot}};
            std::array<amiom::Tensor, 1> bad_xs{amiom::zeros(amiom::Shape{1u, fx.dim}, amiom::DataType::BF16, dev)};
            amiom::model::ColdExpertDispatchArgs args{};
            args.layer = 0;
            args.active_rows = fx.active_rows;
            args.bucket_rows = fx.bucket_rows;
            args.top_k = fx.top_k;
            args.picks_host = picks;
            args.weights_host = weights;
            args.ffn_x_device = &bad_xs[0];
            args.local_hot_ids_host_out = hot_spans;
            args.cold_out_rank0 = &outs[0];
            args.compute_stream_rank0 = &dev.compute_stream();
            args.ffn_x_per_rank = std::span<const amiom::Tensor>{bad_xs.data(), bad_xs.size()};
            args.cold_out_per_rank = std::span<amiom::Tensor>{outs.data(), outs.size()};
            args.deterministic_reduce = deterministic;
            CHECK_THROWS_AS(fx.hook->dispatch(args), std::invalid_argument);
            CHECK(rec.observe_count == 0u);
            CHECK(rec.tick_count == 0u);
            CHECK_FALSE(fx.host_cache->find(0, 0).has_value());
            for (const std::int32_t id : local_hot) {
                CHECK(id == 99);
            }
            const auto& t = fx.hook->telemetry();
            CHECK(t.hot_picks == 0u);
            CHECK(t.loaned_picks == 0u);
            CHECK(t.host_cpu_picks == 0u);
            CHECK(t.host_pcie_picks == 0u);
            CHECK(t.offline_picks == 0u);
            CHECK(t.ssd_expert_bytes == 0u);
            CHECK(t.h2d_fetch_bytes == 0u);
            CHECK(t.stall_ms == 0.0);
            fx.hook->end_step();
            CHECK(rec.tick_count == 0u);
        }
        // A valid dispatch still works after the rejected ones.
        fx.hook->set_mode(DispatchMode::all_cpu);
        fx.hook->reset_telemetry();
        std::vector<amiom::Tensor> outs{amiom::zeros(out_shape, amiom::DataType::BF16, dev)};
        std::vector<std::int32_t> local_hot(total_entries, 99);
        std::array<std::span<std::int32_t>, 1> hot_spans{std::span<std::int32_t>{local_hot}};
        std::array<amiom::Tensor, 1> xs{fx.x_dev};
        amiom::model::ColdExpertDispatchArgs args{};
        args.layer = 0;
        args.active_rows = fx.active_rows;
        args.bucket_rows = fx.bucket_rows;
        args.top_k = fx.top_k;
        args.picks_host = picks;
        args.weights_host = weights;
        args.ffn_x_device = &xs[0];
        args.local_hot_ids_host_out = hot_spans;
        args.cold_out_rank0 = &outs[0];
        args.compute_stream_rank0 = &dev.compute_stream();
        args.ffn_x_per_rank = std::span<const amiom::Tensor>{xs.data(), xs.size()};
        args.cold_out_per_rank = std::span<amiom::Tensor>{outs.data(), outs.size()};
        CHECK_NOTHROW(fx.hook->dispatch(args));
        dev.compute_stream().synchronize();
        const amiom::Tensor ref = fx.reference_output(picks, weights);
        fx.check_parity(outs[0], ref, /*strict=*/false);
        fx.hook->end_step();
        CHECK(rec.observe_count == 1u);
        CHECK(rec.tick_count == 1u);
    }

    TEST_CASE("HybridColdExpertHook step_progress fires on Step Thread for cold reads and prefill layers") {
        amiom::Device dev(0);
        const std::thread::id step_tid = std::this_thread::get_id();

        // 1. All-Hot layer: fires once on prefill completion, zero times on decode.
        {
            std::atomic<int> marks{0};
            std::atomic<bool> wrong_thread{false};
            TinyHookFixture fx(
                dev,
                amiom::gguf::Type::MXFP4,
                amiom::DataType::MXFP4,
                256,
                256,
                /*experts_in=*/2,
                /*top_k_in=*/1,
                /*active_in=*/2,
                /*bucket_in=*/2,
                0x123456789ABCDEF0ULL,
                /*has_free_slot=*/false,
                /*custom_writer=*/nullptr,
                /*host_slots=*/3,
                /*prefetch=*/true,
                /*h2d_saturation_queue_us=*/500.0,
                /*policy_override=*/nullptr,
                /*hot_expert_zero=*/true,
                /*seeds_override=*/std::nullopt,
                /*host_budget=*/std::nullopt,
                [&] {
                    if (std::this_thread::get_id() != step_tid) {
                        wrong_thread.store(true, std::memory_order_release);
                    }
                    marks.fetch_add(1, std::memory_order_acq_rel);
                });
            const std::vector<std::int32_t> hot_picks{0, 0};
            const std::vector<float> weights{1.0f, 1.0f};

            (void)fx.dispatch_mode(DispatchMode::all_pcie, hot_picks, weights, false, amiom::placement::Phase::decode);
            fx.hook->end_step();
            CHECK(marks.load(std::memory_order_acquire) == 0);

            (void)fx.dispatch_mode(DispatchMode::all_pcie, hot_picks, weights, false, amiom::placement::Phase::prefill);
            fx.hook->end_step();
            CHECK(marks.load(std::memory_order_acquire) == 1);
            CHECK_FALSE(wrong_thread.load(std::memory_order_acquire));
        }

        // 2. Non-isolated prefill with cold demand reads: 1 mark per landed demand read + 1 prefill layer mark.
        {
            std::atomic<int> marks{0};
            std::atomic<bool> wrong_thread{false};
            TinyHookFixture fx(
                dev,
                amiom::gguf::Type::MXFP4,
                amiom::DataType::MXFP4,
                256,
                256,
                /*experts_in=*/2,
                /*top_k_in=*/2,
                /*active_in=*/2,
                /*bucket_in=*/2,
                0x123456789ABCDEF0ULL,
                /*has_free_slot=*/false,
                /*custom_writer=*/nullptr,
                /*host_slots=*/3,
                /*prefetch=*/false,
                /*h2d_saturation_queue_us=*/500.0,
                /*policy_override=*/nullptr,
                /*hot_expert_zero=*/false,
                /*seeds_override=*/std::nullopt,
                /*host_budget=*/std::nullopt,
                [&] {
                    if (std::this_thread::get_id() != step_tid) {
                        wrong_thread.store(true, std::memory_order_release);
                    }
                    marks.fetch_add(1, std::memory_order_acq_rel);
                });
            const std::vector<std::int32_t> picks{0, 1, 0, 1};
            const std::vector<float> weights{0.5f, 0.5f, 0.5f, 0.5f};

            (void)fx.dispatch_mode(
                DispatchMode::all_pcie, picks, weights, false, amiom::placement::Phase::prefill, /*prompt_tokens=*/2);
            fx.hook->end_step();
            CHECK(marks.load(std::memory_order_acquire) == 3);
            CHECK_FALSE(wrong_thread.load(std::memory_order_acquire));
        }

        // 3. Isolated prefill with stream reads: 1 mark per landed stream read + 1 prefill layer mark.
        {
            std::atomic<int> marks{0};
            std::atomic<bool> wrong_thread{false};
            LivePolicySetup live(/*experts_in=*/2, /*top_k_in=*/2);
            RecordingPolicy rec(*live.policy);
            TinyHookFixture fx(
                dev,
                amiom::gguf::Type::MXFP4,
                amiom::DataType::MXFP4,
                256,
                256,
                /*experts_in=*/2,
                /*top_k_in=*/2,
                /*active_in=*/2,
                /*bucket_in=*/4,
                0x123456789ABCDEF0ULL,
                /*has_free_slot=*/false,
                /*custom_writer=*/nullptr,
                /*host_slots=*/1,
                /*prefetch=*/false,
                /*h2d_saturation_queue_us=*/500.0,
                /*policy_override=*/&rec,
                /*hot_expert_zero=*/false,
                /*seeds_override=*/std::nullopt,
                /*host_budget=*/std::nullopt,
                [&] {
                    if (std::this_thread::get_id() != step_tid) {
                        wrong_thread.store(true, std::memory_order_release);
                    }
                    marks.fetch_add(1, std::memory_order_acq_rel);
                });
            const std::vector<std::int32_t> picks{0, 1, 0, 1, 0, 0, 0, 0};
            const std::vector<float> weights{0.25f, 0.75f, 0.5f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f};

            (void)fx.dispatch_mode(
                DispatchMode::all_cpu, picks, weights, false, amiom::placement::Phase::prefill, /*prompt_tokens=*/48);
            fx.hook->end_step();
            CHECK(fx.hook->telemetry().stream_experts == 2u);
            CHECK(marks.load(std::memory_order_acquire) == 3);
            CHECK_FALSE(wrong_thread.load(std::memory_order_acquire));
        }

        // 4. Decode joining loading Host Cache fill reads: 1 mark per landed joined read.
        {
            std::atomic<int> marks{0};
            std::atomic<bool> wrong_thread{false};
            TinyHookFixture fx(
                dev,
                amiom::gguf::Type::MXFP4,
                amiom::DataType::MXFP4,
                256,
                256,
                /*experts_in=*/4,
                /*top_k_in=*/2,
                /*active_in=*/2,
                /*bucket_in=*/2,
                0x123456789ABCDEF0ULL,
                /*has_free_slot=*/false,
                /*custom_writer=*/nullptr,
                /*host_slots=*/5,
                /*prefetch=*/false,
                /*h2d_saturation_queue_us=*/500.0,
                /*policy_override=*/nullptr,
                /*hot_expert_zero=*/false,
                /*seeds_override=*/std::nullopt,
                /*host_budget=*/std::nullopt,
                [&] {
                    if (std::this_thread::get_id() != step_tid) {
                        wrong_thread.store(true, std::memory_order_release);
                    }
                    marks.fetch_add(1, std::memory_order_acq_rel);
                });
            fx.reads->set_lanes(4);
            fx.reads->set_hold_fill(true);
            fx.reads->set_raise_delay_us(500);
            std::vector<amiom::placement::Prefetch> loads;
            loads.reserve(static_cast<std::size_t>(fx.experts));
            for (int e = 0; e < fx.experts; ++e) {
                loads.push_back(
                    amiom::placement::Prefetch{
                        amiom::placement::kFirstPrefetchId + static_cast<std::uint32_t>(e),
                        0,
                        static_cast<amiom::placement::Expert>(e)});
            }
            fx.host_cache->start_fill(loads, {});
            REQUIRE(fx.reads->wait_pending(static_cast<std::size_t>(fx.experts), std::chrono::milliseconds(5000)));

            const std::vector<std::int32_t> picks = fx.default_picks();
            const std::vector<float> weights = fx.default_weights();
            (void)fx.dispatch_mode(DispatchMode::all_cpu, picks, weights, false, amiom::placement::Phase::decode);
            fx.hook->end_step();
            CHECK(marks.load(std::memory_order_acquire) == fx.experts);
            CHECK_FALSE(wrong_thread.load(std::memory_order_acquire));
        }
    }

    TEST_CASE("HybridColdExpertHook decode_max_rows reclaims DecodeRank VRAM and enforces decode/prefill bounds") {
        amiom::Device dev(0);
        constexpr std::size_t kMiB = std::size_t{1024} * 1024u;

        // Minimal HostForm/HostKernel stub for zero-disk-write 1214-scale VRAM sizing measurement.
        struct SizingStubKernel final : public amiom::host::HostKernel {
            void start(
                int,
                std::span<const float>,
                int,
                std::span<const amiom::host::ColdPick>,
                std::span<float>,
                int,
                const amiom::host::WaveReads&,
                bool) override {}
            amiom::host::JobTimes wait() override { return {}; }
        };
        struct SizingStubHostForm final : public amiom::host::HostForm {
            std::array<std::size_t, 3> slices{};
            [[nodiscard]] amiom::FileRange locate(int, int) const override {
                return amiom::FileRange{0u, 0u, slices[0] + slices[1] + slices[2]};
            }
            [[nodiscard]] std::array<amiom::FileRange, 3> locate_slices(int, int) const override {
                return {
                    amiom::FileRange{0u, 0u, slices[0]},
                    amiom::FileRange{0u, slices[0], slices[1]},
                    amiom::FileRange{0u, slices[0] + slices[1], slices[2]}};
            }
            [[nodiscard]] std::uint64_t slot_bytes(int, int) const override {
                const std::uint64_t total = slices[0] + slices[1] + slices[2];
                return ((total + 4095u) / 4096u) * 4096u;
            }
            [[nodiscard]] std::uint64_t scratch_bytes(int) const override { return 0u; }
            [[nodiscard]] std::unique_ptr<amiom::host::HostKernel> make_kernel(
                amiom::host::ThreadPool&, int) const override {
                return std::make_unique<SizingStubKernel>();
            }
        };

        auto measure_hook_vram = [&](amiom::DataType dt, int decode_max_rows) -> std::size_t {
            const MoeShape shape{1, 6, 6, 5120, 2304, 10.0f};
            const auto& info = amiom::dtype_info(dt);
            const std::size_t w13_slice = 2304u * (5120u / info.block_elements) * info.block_bytes;
            const std::size_t w2_slice = 5120u * (2304u / info.block_elements) * info.block_bytes;
            SizingStubHostForm form;
            form.slices = {w13_slice, w13_slice, w2_slice};

            amiom::model::LayerExpertFormat fmt{};
            fmt.matrix_dtypes = {dt, dt, dt};
            fmt.matrix_slice_bytes = form.slices;

            const std::uint64_t sb = form.slot_bytes(0, 0);
            amiom::placement::HostBudget budget{};
            budget.copies_feed_promotions = true;
            budget.classes = {amiom::placement::HostClass{sb, 2u, 1u}};
            budget.bytes = sb * 2u;
            budget.record_class.assign(6u, 0u);
            std::vector<std::array<amiom::FileRange, 3>> records(6u, form.locate_slices(0, 0));
            std::vector<std::byte> empty_file;
            FakeHostReads reads(empty_file);
            amiom::hostcache::HostCacheConfig hcfg{};
            hcfg.layers = 1;
            hcfg.experts = 6;
            hcfg.register_with_hip = false;
            hcfg.touch_threads = 1;
            amiom::hostcache::HostCache host_cache(budget, records, reads, hcfg);

            amiom::model::ExpertSlotTable table;
            table.world_size = 1;
            table.num_layers = 1;
            table.num_experts = 6;
            table.layer_formats = {fmt};
            table.map.assign(6, amiom::model::ExpertSlot{-1, -1});
            table.pools.resize(1);
            table.pools[0].resize(1);
            DummySlotWriter writer;
            amiom::cache::PromotionPacingGate gate;
            amiom::cache::ExpertCache expert_cache(
                table, writer, &host_cache, nullptr, gate, amiom::cache::ExpertCacheConfig{});
            ReleaseAllPolicy policy;

            HybridDispatchConfig cfg{};
            cfg.max_rows = 2048;
            cfg.decode_max_rows = decode_max_rows;
            cfg.worker_threads = 1;
            cfg.decode_staging_slots = 2;
            cfg.prefill_stages_per_rank = 2;
            const std::array<amiom::Device*, 1> devs{&dev};

            const std::size_t before = dev.allocated_bytes();
            HybridColdExpertHook hook(devs, &form, &host_cache, &expert_cache, &policy, shape, cfg);
            const std::size_t after = dev.allocated_bytes();
            REQUIRE(after >= before);
            return after - before;
        };

        // 1. 1214-scale VRAM savings: measure sequentially so peak VRAM stays low.
        // For IQ3_XXS, Step 1 already shrank moe_ggml_workspace_bytes(2048, ...) from 894.15 MiB to 630.15 MiB
        // (-264 MiB), so sizing DecodeRank to decode_max_rows=48 saves an additional ~695 MiB/card (~959 MiB/card
        // combined vs the 894.15 MiB baseline, well above 800 MiB/card).
        const std::size_t iq3_base = measure_hook_vram(amiom::DataType::IQ3_XXS, 0);
        const std::size_t iq3_opt = measure_hook_vram(amiom::DataType::IQ3_XXS, 48);
        INFO("IQ3_XXS hook VRAM: base=" << (iq3_base / kMiB) << " MiB, opt=" << (iq3_opt / kMiB) << " MiB");
        REQUIRE(iq3_base > iq3_opt);
        CHECK(iq3_base - iq3_opt >= 680u * kMiB);

        const std::size_t mxfp4_base = measure_hook_vram(amiom::DataType::MXFP4, 0);
        const std::size_t mxfp4_opt = measure_hook_vram(amiom::DataType::MXFP4, 48);
        INFO("MXFP4 hook VRAM: base=" << (mxfp4_base / kMiB) << " MiB, opt=" << (mxfp4_opt / kMiB) << " MiB");
        REQUIRE(mxfp4_base > mxfp4_opt);
        CHECK(mxfp4_base - mxfp4_opt >= 280u * kMiB);

        // 2. Decode/prefill bounds and execution correctness with decode_max_rows < max_rows.
        TinyHookFixture fx(dev, amiom::gguf::Type::IQ3_XXS, amiom::DataType::IQ3_XXS, 256, 256, 4, 2, 16, 16);
        HybridDispatchConfig dec_cfg = fx.cfg;
        dec_cfg.max_rows = 16;
        dec_cfg.decode_max_rows = 4;
        HybridColdExpertHook hook(
            std::span<amiom::Device* const>{fx.devices.data(), fx.devices.size()},
            fx.form.get(),
            fx.host_cache.get(),
            fx.expert_cache.get(),
            &fx.policy,
            fx.shape,
            dec_cfg);
        hook.set_mode(DispatchMode::all_pcie);

        const std::vector<std::int32_t> picks16 = fx.default_picks();
        const std::vector<float> weights16 = fx.default_weights();

        // Decode with bucket_rows = 8 > decode_max_rows (4) must throw std::invalid_argument.
        {
            amiom::Tensor x8 = fx.x_dev.view(0u, amiom::Shape{8u, fx.dim}, amiom::DataType::BF16);
            amiom::Tensor out8 = amiom::create_device_tensor(amiom::Shape{8u, fx.dim}, amiom::DataType::BF16, dev);
            std::vector<std::int32_t> hot8(8u * static_cast<std::size_t>(fx.top_k), -1);
            std::array<std::span<std::int32_t>, 1> hot_spans{hot8};
            std::array<amiom::Tensor, 1> out_spans{out8};
            amiom::model::ColdExpertDispatchArgs args{};
            args.layer = 0;
            args.active_rows = 8;
            args.bucket_rows = 8;
            args.top_k = fx.top_k;
            args.picks_host = std::span<const std::int32_t>{picks16.data(), 8u * static_cast<std::size_t>(fx.top_k)};
            args.weights_host = std::span<const float>{weights16.data(), 8u * static_cast<std::size_t>(fx.top_k)};
            args.local_hot_ids_host_out = hot_spans;
            args.ffn_x_device = &x8;
            args.cold_out_per_rank = out_spans;
            args.phase = amiom::placement::Phase::decode;
            CHECK_THROWS_AS(hook.dispatch(args), std::invalid_argument);
        }

        // Decode with bucket_rows = 4 <= decode_max_rows (4) executes cleanly.
        {
            amiom::Tensor x4 = fx.x_dev.view(0u, amiom::Shape{4u, fx.dim}, amiom::DataType::BF16);
            amiom::Tensor out4 = amiom::create_device_tensor(amiom::Shape{4u, fx.dim}, amiom::DataType::BF16, dev);
            std::vector<std::int32_t> hot4(4u * static_cast<std::size_t>(fx.top_k), -1);
            std::array<std::span<std::int32_t>, 1> hot_spans{hot4};
            std::array<amiom::Tensor, 1> out_spans{out4};
            amiom::model::ColdExpertDispatchArgs args{};
            args.layer = 0;
            args.active_rows = 4;
            args.bucket_rows = 4;
            args.top_k = fx.top_k;
            args.picks_host = std::span<const std::int32_t>{picks16.data(), 4u * static_cast<std::size_t>(fx.top_k)};
            args.weights_host = std::span<const float>{weights16.data(), 4u * static_cast<std::size_t>(fx.top_k)};
            args.local_hot_ids_host_out = hot_spans;
            args.ffn_x_device = &x4;
            args.cold_out_per_rank = out_spans;
            args.phase = amiom::placement::Phase::decode;
            CHECK_NOTHROW(hook.dispatch(args));
            hook.end_step();
        }

        // Prefill with bucket_rows = 16 > decode_max_rows (4) (<= max_rows) executes cleanly and matches reference.
        {
            const amiom::Tensor ref16 = fx.reference_output(picks16, weights16);
            amiom::Tensor out16 = amiom::create_device_tensor(amiom::Shape{16u, fx.dim}, amiom::DataType::BF16, dev);
            std::vector<std::int32_t> hot16(16u * static_cast<std::size_t>(fx.top_k), -1);
            std::array<std::span<std::int32_t>, 1> hot_spans{hot16};
            std::array<amiom::Tensor, 1> out_spans{out16};
            amiom::model::ColdExpertDispatchArgs args{};
            args.layer = 0;
            args.active_rows = 16;
            args.bucket_rows = 16;
            args.top_k = fx.top_k;
            args.picks_host = picks16;
            args.weights_host = weights16;
            args.local_hot_ids_host_out = hot_spans;
            args.ffn_x_device = &fx.x_dev;
            args.cold_out_per_rank = out_spans;
            args.phase = amiom::placement::Phase::prefill;
            CHECK_NOTHROW(hook.dispatch(args));
            hook.end_step();
            fx.check_parity(out16, ref16, /*strict=*/true);
        }
    }
}

namespace {

namespace fs = std::filesystem;

std::optional<fs::path> model_env_path(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return std::nullopt;
    }
    return fs::path(v);
}

fs::path resolve_model_engram(const fs::path& model_path) {
    if (auto p = model_env_path("AMIOM_ENGRAM_FILE"); p.has_value() && fs::exists(*p)) {
        return *p;
    }
    if (auto d = model_env_path("AMIOM_DATA_DIR"); d.has_value()) {
        const fs::path staged = *d / "models/engram/deepseek-v4.1-flash-1214-engram-fp8.gguf";
        if (fs::exists(staged)) {
            return staged;
        }
    }
    fs::path sibling = model_path.parent_path().parent_path() / "engram/deepseek-v4.1-flash-1214-engram-fp8.gguf";
    if (fs::exists(sibling)) {
        return sibling;
    }
    return {};
}

fs::path resolve_model_iq3(const fs::path& model_path) {
    if (auto p = model_env_path("AMIOM_IQ3_MODEL"); p.has_value() && fs::exists(*p)) {
        return *p;
    }
    if (auto d = model_env_path("AMIOM_DATA_DIR"); d.has_value()) {
        fs::path staged = *d / "models/unsloth-ud-iq3-xxs/DeepSeek-V4.1-Flash-1214-UD-IQ3_XXS-00001-of-00007.gguf";
        if (fs::exists(staged)) {
            return staged;
        }
    }
    fs::path sibling = model_path.parent_path().parent_path() /
                       "unsloth-ud-iq3-xxs/DeepSeek-V4.1-Flash-1214-UD-IQ3_XXS-00001-of-00007.gguf";
    if (fs::exists(sibling)) {
        return sibling;
    }
    return {};
}

double median_value(std::vector<double> values) {
    REQUIRE(!values.empty());
    std::sort(values.begin(), values.end());
    return values[values.size() / 2u];
}

enum class ModelLogitTolerance : std::uint8_t {
    cpu_relaxed,     // CPU HostForm BF16/q8_K activations vs GPU FP8/BF16 intermediate h
    gpu_distributed  // 4-rank distributed cold contributions with per-rank BF16 casts/AR grouping
};

void check_model_logits(
    std::span<const float> got, std::span<const float> ref, ModelLogitTolerance tolerance, const char* label) {
    REQUIRE(got.size() == ref.size());
    float max_abs = 0.0f;
    float max_val = 0.0f;
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        REQUIRE(std::isfinite(got[i]));
        REQUIRE(std::isfinite(ref[i]));
        const float diff = std::fabs(got[i] - ref[i]);
        max_abs = std::max(max_abs, diff);
        max_val = std::max(max_val, std::fabs(ref[i]));
        num += static_cast<double>(diff) * diff;
        den += static_cast<double>(ref[i]) * ref[i];
    }
    const double rel_l2 = std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
    std::cout << label << " max_abs=" << max_abs << " rel_l2=" << rel_l2 << " peak=" << max_val << '\n';
    INFO(std::string(label) << " max_abs=" << max_abs << " rel_l2=" << rel_l2 << " max_val=" << max_val);
    if (tolerance == ModelLogitTolerance::cpu_relaxed) {
        CHECK(max_abs <= 5e-2f * std::max(1.0f, max_val));
        CHECK(rel_l2 <= 5e-2);
    } else {
        // 4-GPU distributed cold sums cast each rank's F32 accumulator to BF16 and group all-reduce partials.
        CHECK(max_abs <= 2e-2f);
        CHECK(rel_l2 <= 1e-2);
    }
}

class DispatchTimingHook final : public amiom::model::ColdExpertHook {
public:
    explicit DispatchTimingHook(amiom::model::ColdExpertHook& inner) : inner_(inner) {}

    void dispatch(const amiom::model::ColdExpertDispatchArgs& args) override {
        const auto t0 = std::chrono::steady_clock::now();
        inner_.dispatch(args);
        elapsed_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    [[nodiscard]] bool writes_per_rank_cold() const noexcept override { return inner_.writes_per_rank_cold(); }
    void reset_timing() noexcept { elapsed_ms_ = 0.0; }
    [[nodiscard]] double elapsed_ms() const noexcept { return elapsed_ms_; }

private:
    amiom::model::ColdExpertHook& inner_;
    double elapsed_ms_ = 0.0;
};

void check_finite_logits(const std::vector<float>& values, const char* label) {
    for (const float v : values) {
        if (!std::isfinite(v)) {
            FAIL_CHECK(label << " produced non-finite logit");
            return;
        }
    }
    CHECK(!values.empty());
}

struct OrderedHook final : amiom::model::ColdExpertHook {
    explicit OrderedHook(amiom::model::ColdExpertHook& inner) : inner_(inner) {}
    bool writes_per_rank_cold() const noexcept override { return true; }
    void dispatch(const amiom::model::ColdExpertDispatchArgs& args) override {
        auto ordered = args;
        ordered.deterministic_reduce = true;
        inner_.dispatch(ordered);
    }
    amiom::model::ColdExpertHook& inner_;
};

struct LoanSplit {
    using Id = std::pair<int, int>;
    std::set<Id> fixed, cpu, pcie;

    bool decide(int layer, int expert) {
        const Id id{layer, expert};
        const bool use_cpu = fixed.contains(id);
        (use_cpu ? cpu : pcie).insert(id);
        return use_cpu;
    }
};

void check_loan_sequence(
    std::span<amiom::Device* const> devs,
    const char* label,
    amiom::model::GraphRunner& runner,
    amiom::model::KvCache& kv,
    amiom::engram::EngramStreamer& engram,
    amiom::moe::HybridColdExpertHook& hook,
    amiom::cache::ExpertCache& cache,
    amiom::placement::Policy& policy,
    const amiom::model::ExpertSlotTable& slots,
    size_t vocab,
    LoanSplit& split) {
    OrderedHook ordered(hook);
    auto logits = amiom::create_device_tensor(amiom::Shape{1, vocab}, amiom::DataType::BF16, *devs[0]);
    const std::vector<std::int32_t> ids{0}, tokens{101};
    const std::vector<std::int64_t> pos{0};
    const auto permanent = slots.map;
    std::uint64_t id = 0;
    amiom::cache::VramLoanManager manager;
    auto& lease = runner.prefill_scratch_lease();
    auto reset = [&] {
        kv.reset_session(0);
        engram.reset_session(0);
        hook.reset_telemetry();
        split.cpu.clear();
        split.pcie.clear();
    };
    auto verify_map = [&] {
        REQUIRE(std::equal(permanent.begin(), permanent.end(), slots.map.begin(), slots.map.end(), [](auto a, auto b) {
            return a.rank == b.rank && a.slot == b.slot;
        }));
    };
    std::set<LoanSplit::Id> survivors;
    for (std::string_view mode : {"ordered", "all_pcie", "hybrid"}) {
        bool det = mode == "ordered";
        hook.set_mode(mode == "all_pcie" ? DispatchMode::all_pcie : DispatchMode::hybrid);
        // Use the last surviving miss to minimize changes to downstream routes.
        // The test rejects a CPU ID that disappears or collides with any loan.
        if (mode == "hybrid" && std::string_view(label) == "MXFP4") {
            REQUIRE_FALSE(survivors.empty());
            split.fixed.insert(*survivors.rbegin());
        }
        std::vector<std::uint16_t> ref;
        int greedy = -1;
        uint64_t hits = 0;
        for (int phase = 0; phase < 4; ++phase) {
            bool active = phase == 1;
            if (active) {
                REQUIRE(manager.acquire_for_decode(lease, cache, policy));
                verify_map();
            }
            if (phase == 3) {
                // Exercise the reclaimed tail after the original ten OFF steps.
                reset();
                const auto before = runner.stats().prefill_chunks;
                const std::vector<std::int32_t> prompt(2048, 101);
                runner.run_prefill(
                    kv,
                    engram,
                    hook,
                    nullptr,
                    0,
                    {.step_id_base = ++id, .token_ids = prompt, .chunk_tokens = 2048},
                    {.compute_argmax = false},
                    {.enable_ced = false});
                hook.end_step();
                REQUIRE(runner.stats().prefill_chunks == before + 1);
                verify_map();
            }
            for (int step = 0; step < (phase == 3 ? 1 : 10); ++step) {
                reset();
                const auto previous = runner.stats();
                auto start = std::chrono::steady_clock::now();
                runner.run_step(
                    kv,
                    &engram,
                    det ? static_cast<amiom::model::ColdExpertHook&>(ordered) : hook,
                    {.step_id = ++id, .bucket_rows = 1, .token_ids = tokens, .session_ids = ids, .positions = pos},
                    {.logit_row_count = 1, .logits_rank0 = &logits, .compute_argmax = false});
                hook.end_step();
                for (auto* dev : devs) {
                    dev->compute_stream().synchronize();
                    dev->transfer_stream().synchronize();
                }
                auto t = hook.telemetry();
                auto bits = logits.to_vector<std::uint16_t>();
                auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                REQUIRE(bits.size() == vocab);
                float best = -std::numeric_limits<float>::infinity();
                int token = -1;
                size_t finite = 0, diff = 0;
                if (ref.empty()) {
                    ref = bits;
                }
                for (size_t j = 0; j < bits.size(); ++j) {
                    diff += bits[j] != ref[j];
                    auto value = amiom::BFloat16{bits[j]}.to_float();
                    finite += std::isfinite(value);
                    if (value > best) {
                        best = value;
                        token = static_cast<int>(j);
                    }
                }
                if (greedy < 0) {
                    greedy = token;
                }
                const auto& stats = runner.stats();
                std::cout << "loan " << label << " " << mode << " phase=" << phase << " step=" << step
                          << " n=" << bits.size() << " finite=" << finite << " mismatch=" << diff << " token=" << token
                          << " hot=" << t.hot_picks << " hits=" << t.loaned_picks << " cpu=" << t.host_cpu_picks
                          << " staged=" << t.host_pcie_picks << " ssd=" << t.ssd_expert_bytes
                          << " fetch=" << t.h2d_fetch_bytes << " promo=" << t.h2d_promo_bytes
                          << " captures=" << stats.decode_graph_captures << " replays=" << stats.decode_graph_replays
                          << " ms=" << ms;
                for (auto [l, e] : split.cpu) {
                    std::cout << " " << l << "/" << e;
                }
                std::cout << '\n';
                REQUIRE(finite == vocab);
                CHECK(diff == 0);
                CHECK(greedy == token);
                CHECK(t.hot_picks + t.loaned_picks + t.host_cpu_picks + t.host_pcie_picks == 240);
                CHECK(t.ssd_expert_bytes == 0);
                CHECK(split.cpu == split.fixed);
                if (!split.fixed.empty()) {
                    CHECK(t.host_pcie_picks + t.loaned_picks > 0);
                }
                CHECK(split.cpu.size() == t.host_cpu_picks);
                CHECK(split.pcie.size() == t.host_pcie_picks);
                std::uint64_t fetched = 0;
                for (auto [l, e] : split.pcie) {
                    for (auto bytes : slots.layer_formats.at(l).matrix_slice_bytes) {
                        fetched += bytes;
                    }
                }
                CHECK(t.h2d_fetch_bytes == fetched);
                if (active) {
                    hits += t.loaned_picks;
                } else {
                    CHECK(t.loaned_picks == 0);
                }
                if (mode == "all_pcie") {
                    if (phase == 0 && step == 0) {
                        survivors = split.pcie;
                    } else {
                        std::erase_if(survivors, [&](auto key) { return !split.pcie.contains(key); });
                    }
                }
                verify_map();
                CHECK(stats.decode_graph_captures == runner.decode_graph_count());
                // Captures count every cache insertion and graph_count is the number
                // of live keys. Equality rules out eviction or a duplicate capture.
                CHECK(stats.decode_graph_replays > previous.decode_graph_replays);
                if (previous.decode_steps != 0) {
                    CHECK(
                        stats.decode_graph_replays - previous.decode_graph_replays >
                        stats.decode_graph_captures - previous.decode_graph_captures);
                }
            }
            if (active) {
                manager.yield_before_prefill(lease, cache, policy);
                REQUIRE(manager.loaned_slots_total() == 0);
                verify_map();
            }
        }
        CHECK(hits > 0);
    }
}
void run_real_model_case(
    std::span<amiom::Device* const> devs,
    const fs::path& model_path,
    const fs::path& engram_path,
    const char* label,
    bool check_hybrid_latency,
    bool loans) {
    REQUIRE(devs.size() == 4u);
    REQUIRE(amiom::Device::device_count() >= 4);
    INFO("model=" << label << " path=" << model_path.string());

    amiom::GgufSetOptions open_opts{};
    if (!engram_path.empty()) {
        open_opts.engram_file = engram_path;
    }
    const amiom::GgufSet gguf(model_path, open_opts);
    amiom::model::BackboneWeights bw = amiom::model::load_backbone_weights(
        gguf,
        std::vector<amiom::Device*>(devs.begin(), devs.end()),
        amiom::model::WeightLoadConfig{
            .world_size = 4,
            .vram_expert_budget_bytes = 1u,  // no pre-loaded Hot Experts; the warm start and ExpertCache own them
            .enable_fp8_repack = true,
        });
    REQUIRE(bw.args.n_layers == 40);
    const int layers = bw.args.n_layers;
    const int experts = bw.args.n_routed_experts;
    const int picks = bw.args.n_activated_experts;
    const std::size_t dim = static_cast<std::size_t>(bw.args.dim);
    const std::size_t inter = static_cast<std::size_t>(bw.args.moe_inter_dim);
    const std::size_t total_experts = static_cast<std::size_t>(layers) * static_cast<std::size_t>(experts);

    const MoeShape shape{
        layers, experts, picks, bw.args.dim, bw.args.moe_inter_dim, static_cast<float>(bw.args.swiglu_limit)};
    std::unique_ptr<amiom::host::HostForm> form = amiom::host::make_host_form(gguf, shape, true);

    std::vector<std::uint64_t> slot_bytes_per_expert(total_experts, 0u);
    std::vector<std::uint64_t> slot_bytes_per_layer(static_cast<std::size_t>(layers), 0u);
    for (int l = 0; l < layers; ++l) {
        const std::uint64_t sb = form->slot_bytes(l, 0);
        slot_bytes_per_layer[static_cast<std::size_t>(l)] = sb;
        for (int e = 0; e < experts; ++e) {
            slot_bytes_per_expert
                [static_cast<std::size_t>(l) * static_cast<std::size_t>(experts) + static_cast<std::size_t>(e)] = sb;
        }
    }

    const amiom::placement::UsageProfile profile = amiom::placement::UsageProfile::load(
        {.shipped = AMIOM_SHIPPED_PROFILE,
         .learned = "/nonexistent/hybrid-dispatch.usage-profile.learned",
         .read_only = true,
         .shipped_only = true});
    REQUIRE(profile.layers() == layers);
    REQUIRE(profile.experts() == experts);

    amiom::placement::Budgets budgets{
        .layers = static_cast<std::uint16_t>(layers),
        .experts = static_cast<std::uint16_t>(experts),
        .picks = static_cast<std::uint16_t>(picks)};
    const amiom::engine::VramModel vram_model = amiom::models::deepseek::vram_ledger();
    amiom::placement::Budgets floor_budget = budgets;
    for (int c = 0; c < 4; ++c) {
        floor_budget.cards.push_back({vram_model.card_usable, slot_bytes_per_layer});
    }
    const amiom::placement::SlotAllocation floor_alloc =
        amiom::placement::allocate_marginal_utility_slots(floor_budget, profile, amiom::placement::WarmStartConfig{});
    std::uint64_t floor_bytes = 0;
    for (std::size_t l = 0; l < slot_bytes_per_layer.size(); ++l) {
        floor_bytes += static_cast<std::uint64_t>(floor_alloc.floors[l]) * slot_bytes_per_layer[l];
    }
    const amiom::engine::VramLedger vram_ledger =
        amiom::engine::split_vram({.model = vram_model, .floor_bytes = floor_bytes});
    for (int c = 0; c < 4; ++c) {
        budgets.cards.push_back({vram_ledger.card_expert_cache, slot_bytes_per_layer});
    }

    constexpr std::uint64_t kHostCap = 195ULL << 30;
    const amiom::engine::MemoryLedger memory_ledger = amiom::engine::split_memory(
        amiom::engine::LedgerInputs{
            .cap = kHostCap,
            .cap_source = amiom::engine::CapSource::set,
            .sessions = loans ? 1 : 8,
            .context_length = loans ? 8192u : 64u,
            .chunk_tokens = loans ? 2048 : 64,
            .promotion_staging_bytes = 16'711'680,
            .layers = static_cast<std::uint16_t>(layers),
            .experts = static_cast<std::uint16_t>(experts),
            .model = amiom::models::deepseek::ledger(),
            .slot_bytes = slot_bytes_per_expert,
            .host_form_scratch = form->scratch_bytes(loans ? 2048 : 64),
            .sweep_tokens = loans ? 2048 : 64,
            .sweep_row_scratch = form->sweep_row_scratch(),
            .reserve_floor = 17,
            .copies_feed_promotions = form->copies_feed_promotions(),
            .prompt_cache_bytes = 0,
        },
        profile);
    budgets.host = memory_ledger.host;

    std::uint64_t routed_bytes = 0;
    for (const std::uint64_t b : slot_bytes_per_expert) {
        routed_bytes += b;
    }
    CHECK_NOTHROW(amiom::engine::check_exclusive_residency(vram_ledger, memory_ledger, routed_bytes));

    // The live HysteresisPolicy drives VRAM placement and swapping with its Host mirror disabled here; the Host Cache
    // itself fills the non-Hot experts (the exclusive 247 GiB budget's warm-start rule) so every Routed Expert is
    // resident once after startup Fill and no cold expert needs a steady-state SSD read.
    amiom::placement::Budgets policy_budgets = budgets;
    policy_budgets.host = amiom::placement::HostBudget{};
    amiom::placement::HysteresisPolicy policy(
        {}, {}, {.min_gain = loans ? 1e20f : amiom::placement::HysteresisConfig{}.min_gain});
    const amiom::placement::Placement initial =
        policy.initial(policy_budgets, profile, amiom::placement::WarmStartConfig{});
    REQUIRE(initial.cards.size() == 4u);
    REQUIRE(initial.host_loads.empty());

    std::uint64_t host_slots = 0;
    for (const auto& cls : memory_ledger.host.classes) {
        host_slots += cls.slots;
    }
    std::uint64_t expert_slots = 0;
    std::uint64_t initial_loads = 0;
    std::vector<std::uint8_t> skip_hot(total_experts, 0u);
    for (const auto& card : initial.cards) {
        for (const std::uint16_t n : card.slots) {
            expert_slots += n;
        }
        for (const amiom::placement::Promotion& load : card.loads) {
            ++initial_loads;
            skip_hot[static_cast<std::size_t>(load.layer) * static_cast<std::size_t>(experts) + load.expert] = 1u;
        }
    }
    const std::vector<amiom::placement::Prefetch> host_loads = amiom::placement::expert_major_fill_order(
        memory_ledger.host,
        policy.heat(),
        skip_hot,
        static_cast<std::uint16_t>(layers),
        static_cast<std::uint16_t>(experts));
    std::set<std::uint64_t> covered;
    for (const amiom::placement::Prefetch& p : host_loads) {
        covered.insert(static_cast<std::uint64_t>(p.layer) * static_cast<std::uint64_t>(experts) + p.expert);
    }
    for (const auto& card : initial.cards) {
        for (const amiom::placement::Promotion& load : card.loads) {
            covered.insert(static_cast<std::uint64_t>(load.layer) * static_cast<std::uint64_t>(experts) + load.expert);
        }
    }
    INFO(
        "host_slots=" << host_slots << " expert_slots=" << expert_slots << " host_loads=" << host_loads.size()
                      << " initial_loads=" << initial_loads << " covered=" << covered.size());
    CHECK(host_slots + expert_slots >= total_experts);
    CHECK(covered.size() == total_experts);

    // Build the Expert Cache slot table for the warm-start placement; ExpertCache loads its Hot Experts from the
    // Reader while HostCache fills the rest.
    amiom::model::ExpertSlotTable table;
    table.world_size = 4;
    table.num_layers = layers;
    table.num_experts = experts;
    table.layer_formats = bw.expert_slots.layer_formats;
    table.map.assign(total_experts, amiom::model::ExpertSlot{-1, -1});
    table.pools.resize(4);
    for (int r = 0; r < 4; ++r) {
        table.pools[static_cast<std::size_t>(r)].resize(static_cast<std::size_t>(layers));
        for (int l = 0; l < layers; ++l) {
            const std::size_t lu = static_cast<std::size_t>(l);
            const auto& fmt = table.layer_formats[lu];
            const std::size_t n = initial.cards[static_cast<std::size_t>(r)].slots[lu];
            auto& pool = table.pools[static_cast<std::size_t>(r)][lu];
            pool.expert_ids.assign(n, -1);
            if (n > 0u) {
                amiom::Device& dev = *devs[static_cast<std::size_t>(r)];
                pool.w1 = amiom::create_device_tensor(amiom::Shape{n, inter, dim}, fmt.matrix_dtypes[0], dev);
                pool.w3 = amiom::create_device_tensor(amiom::Shape{n, inter, dim}, fmt.matrix_dtypes[1], dev);
                pool.w2 = amiom::create_device_tensor(amiom::Shape{n, dim, inter}, fmt.matrix_dtypes[2], dev);
            }
        }
    }
    bw.expert_slots = std::move(table);

    std::vector<std::array<amiom::FileRange, 3>> records(total_experts);
    for (int l = 0; l < layers; ++l) {
        for (int e = 0; e < experts; ++e) {
            records[static_cast<std::size_t>(l) * static_cast<std::size_t>(experts) + static_cast<std::size_t>(e)] =
                form->locate_slices(l, e);
        }
    }

    amiom::reader::Reader reader(gguf, nullptr, amiom::reader::ReaderConfig{});
    amiom::hostcache::HostCacheConfig hcfg{};
    hcfg.layers = static_cast<std::uint16_t>(layers);
    hcfg.experts = static_cast<std::uint16_t>(experts);
    hcfg.register_with_hip = true;
    hcfg.touch_threads = 8;
    amiom::hostcache::HostCache host_cache(memory_ledger.host, records, reader, hcfg);

    std::atomic<bool> fill_done{false};
    amiom::hostcache::HostCacheLoadReport fill_report{};
    host_cache.start_fill(host_loads, [&](const amiom::hostcache::HostCacheLoadReport& r) {
        fill_report = r;
        fill_done.store(true, std::memory_order_release);
    });
    host_cache.wait_fill();
    CHECK(fill_done.load(std::memory_order_acquire));
    CHECK(fill_report.failed == 0u);
    auto fill_results = host_cache.commit_loads();
    CHECK(fill_results.size() == host_loads.size());
    for (const auto& r : fill_results) {
        CHECK(r.status == amiom::placement::Result::Status::done);
    }

    amiom::cache::PromotionPacingGate pacing_gate;
    amiom::cache::ExpertCacheConfig ecfg{};
    ecfg.promotion_chunk_bytes = std::size_t{512} * 1024u;
    ecfg.copies_feed_promotions = true;
    amiom::cache::ExpertCache expert_cache(
        std::vector<amiom::Device*>(devs.begin(), devs.end()),
        bw.expert_slots,
        &host_cache,
        &reader,
        pacing_gate,
        ecfg,
        records);
    for (int r = 0; r < 4; ++r) {
        expert_cache.mark_compute_step_complete(r);
    }
    amiom::cache::InitialLoadReport init_report{};
    expert_cache.start_initial_load(initial.cards, [&](const amiom::cache::InitialLoadReport& r) { init_report = r; });
    expert_cache.wait_initial_load();
    std::vector<amiom::placement::Result> init_results;
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(600);
        while (init_results.size() < initial_loads && std::chrono::steady_clock::now() < deadline) {
            auto batch = expert_cache.commit();
            init_results.insert(
                init_results.end(), std::make_move_iterator(batch.begin()), std::make_move_iterator(batch.end()));
            if (init_results.size() < initial_loads) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    }
    REQUIRE(init_results.size() == initial_loads);
    CHECK(init_report.failed == 0u);
    for (const auto& r : init_results) {
        CHECK(r.status == amiom::placement::Result::Status::done);
    }

    {
        const amiom::placement::Decisions settled = policy.tick(
            amiom::placement::Tick{
                .phase = amiom::placement::Phase::decode,
                .tokens = 1,
                .results = init_results,
                .hints = {},
                .transients = {},
                .io = {},
            });
        host_cache.check(settled);
        expert_cache.apply(settled);
        host_cache.apply(settled);
        const auto heat = policy.heat();
        if (!heat.empty()) {
            host_cache.set_heat(heat);
        }
        for (int r = 0; r < 4; ++r) {
            expert_cache.wait_ready_on_compute(r);
        }
        (void)expert_cache.commit();
    }

    amiom::moe::HybridDispatchConfig hd{};
    hd.max_rows = loans ? 2048 : 8;
    LoanSplit split;
    if (loans) {
        hd.worker_cpus = {0, 3, 6, 9, 1, 4, 7, 10};
        hd.decode_cpu_override = [&](int layer, int expert) { return split.decide(layer, expert); };
    }
    hd.decode_staging_slots = 2;
    hd.prefill_stages_per_rank = 2;
    hd.worker_threads = 8;
    amiom::moe::HybridColdExpertHook hook(devs, form.get(), &host_cache, &expert_cache, &policy, shape, hd);
    amiom::model::BaselineColdExpertHook baseline(
        &gguf,
        bw.expert_slots,
        bw.args,
        devs[0],
        amiom::model::BaselineColdExpertConfig{
            .staging_slots = 4,
            .max_rows = 4,
            .swiglu_limit = static_cast<float>(bw.args.swiglu_limit),
        });

    auto hash_policy = amiom::engram::HashPolicy::open(gguf);
    amiom::engram::EngramStreamer engram(
        gguf,
        *hash_policy,
        std::vector<amiom::Device*>(devs.begin(), devs.end()),
        amiom::engram::EngramStreamConfig{
            .row_cache_bytes = 256ULL << 20,
            .num_staging_generations = 2,
            .max_rows = loans ? 2048u : 64u,
        });
    amiom::model::Backbone backbone(bw, 4096u);
    amiom::model::KvCache kv(
        bw.args,
        std::vector<amiom::Device*>(devs.begin(), devs.end()),
        amiom::model::KvCacheConfig{
            .world_size = 4,
            .max_sessions = loans ? 1 : 8,
            .context_length = loans ? 8192u : 64u,
            .chunk_tokens = loans ? 2048 : 64,
            .mode = amiom::model::KvMode::CompactFp4Fp8,
        });

    amiom::model::GraphRunner runner(
        backbone,
        kv,
        amiom::model::GraphBucketConfig{
            .decode_buckets = {1, 4, 8},
            .prefill_buckets = {loans ? 2048 : 4},
            .enable_graphs = true,
            .poison_pad_rows = true,
            .max_decode_logit_rows = 8u,
            .max_prefill_logit_rows = 1u,
            .indexer_tile_rows = 16u,
        });
    const std::size_t V = static_cast<std::size_t>(bw.args.vocab_size);
    if (loans) {
        check_loan_sequence(devs, label, runner, kv, engram, hook, expert_cache, policy, bw.expert_slots, V, split);
        return;
    }
    amiom::Tensor logits_dev = amiom::create_device_tensor(amiom::Shape{4u, V}, amiom::DataType::BF16, *devs[0]);
    const std::array<std::int32_t, 4> tokens{101, 202, 303, 404};
    std::uint64_t step_id = 1;

    auto run_step = [&](amiom::model::ColdExpertHook& active_hook,
                        bool want_logits,
                        const amiom::model::DebugTapHook* debug = nullptr) {
        kv.reset_session(0);
        engram.reset_session(0);
        amiom::model::HeadOutputs head{};
        head.logit_start_row = 0u;
        head.logit_row_count = want_logits ? 4u : 0u;
        head.logits_rank0 = want_logits ? &logits_dev : nullptr;
        head.compute_argmax = false;
        runner.run_step(
            kv,
            &engram,
            active_hook,
            amiom::model::StepInputs{
                .step_id = step_id++,
                .bucket_rows = 4,
                .token_ids = tokens,
                .start_pos = 0,
                .update_kv_reach = false,
            },
            head,
            {},
            debug);
        for (amiom::Device* d : devs) {
            d->compute_stream().synchronize();
            d->transfer_stream().synchronize();
        }
        std::vector<float> out;
        if (want_logits) {
            const auto bits = logits_dev.to_vector<std::uint16_t>();
            out.resize(bits.size());
            for (std::size_t i = 0; i < bits.size(); ++i) {
                out[i] = amiom::BFloat16{bits[i]}.to_float();
            }
        }
        return out;
    };

    const auto mode_name = [](amiom::moe::DispatchMode mode) {
        if (mode == amiom::moe::DispatchMode::hybrid) {
            return "hybrid";
        }
        return mode == amiom::moe::DispatchMode::all_cpu ? "all_cpu" : "all_pcie";
    };

    // Natural decode with independent sessions. Keep expert residency fixed throughout the comparison.
    {
        ReleaseAllPolicy freeze;
        amiom::moe::HybridColdExpertHook parity(devs, form.get(), &host_cache, &expert_cache, &freeze, shape, hd);
        OrderedHook ordered(parity);
        using amiom::moe::DispatchMode;
        bool mixed = false;
        for (int n : {1, 4, 8}) {
            const auto count = static_cast<std::size_t>(n);
            auto logits = amiom::create_device_tensor(amiom::Shape{count, V}, amiom::DataType::BF16, *devs[0]);
            std::vector<std::int32_t> ids(count), inputs(count);
            std::vector<std::int64_t> positions(count, 0);
            auto sample = [&](DispatchMode mode) {
                for (int i = 0; i < n; ++i) {
                    kv.reset_session(i);
                    engram.reset_session(i);
                    ids[i] = i;
                    inputs[i] = (i + 1) * 101;
                }
                parity.set_mode(mode);
                parity.reset_telemetry();
                runner.run_step(
                    kv,
                    &engram,
                    ordered,
                    {.step_id = step_id++,
                     .bucket_rows = n,
                     .token_ids = inputs,
                     .session_ids = ids,
                     .positions = positions},
                    {.logit_row_count = static_cast<unsigned>(n), .logits_rank0 = &logits, .compute_argmax = false});
                parity.end_step();
                for (auto* dev : devs) {
                    dev->compute_stream().synchronize();
                    dev->transfer_stream().synchronize();
                }
                const auto& t = parity.telemetry();
                std::cout << "[ordered " << label << " C" << n << " " << mode_name(mode) << "] hot=" << t.hot_picks
                          << " cpu=" << t.host_cpu_picks << " pcie=" << t.host_pcie_picks << '\n';
                CHECK(t.hot_picks + t.host_cpu_picks + t.host_pcie_picks == count * layers * picks);
                CHECK(t.ssd_expert_bytes == 0u);
                CHECK(t.loaned_picks == 0u);
                if (mode == DispatchMode::all_cpu) {
                    CHECK(t.host_cpu_picks > 0u);
                    CHECK(t.host_pcie_picks == 0u);
                } else if (mode == DispatchMode::all_pcie) {
                    CHECK(t.host_pcie_picks > 0u);
                    CHECK(t.host_cpu_picks == 0u);
                } else if (t.host_cpu_picks && t.host_pcie_picks) {
                    mixed = true;
                }
                std::vector<float> result;
                for (auto x : logits.to_vector<std::uint16_t>()) {
                    result.push_back(amiom::BFloat16{x}.to_float());
                }
                REQUIRE(result.size() == count * V);
                return result;
            };
            const auto ref = sample(DispatchMode::all_pcie);
            CHECK(sample(DispatchMode::all_pcie) == ref);
            for (auto mode : {DispatchMode::hybrid, DispatchMode::all_cpu}) {
                const auto got = sample(mode);
                for (std::size_t row = 0; row < count; ++row) {
                    const auto name = std::string(label) + " C" + std::to_string(n) + " " + mode_name(mode) + " row " +
                                      std::to_string(row);
                    check_model_logits(
                        std::span(got).subspan(row * V, V),
                        std::span(ref).subspan(row * V, V),
                        ModelLogitTolerance::cpu_relaxed,
                        name.c_str());
                }
            }
        }
        if (check_hybrid_latency) {
            CHECK(mixed);
        }
    }

    // Natural-routing baseline reference: capture per-layer router picks/weights, and one real layer's MoE input
    // (ffn.x) for the per-layer hook-seam parity and decode-dispatch latency benchmark below.
    constexpr int bench_layer = 20;
    const std::size_t bench_entries = 4u * static_cast<std::size_t>(picks);
    std::vector<std::vector<std::int32_t>> fixed_picks(static_cast<std::size_t>(layers));
    std::vector<std::vector<float>> fixed_weights(static_cast<std::size_t>(layers));
    std::vector<std::uint16_t> bench_ffn_x_bits;
    amiom::model::DebugTapHook capture{};
    capture.on_point = [&](int layer, std::string_view point, const amiom::Tensor& t) {
        if (point == "router.picks") {
            fixed_picks[static_cast<std::size_t>(layer)] = t.to_vector<std::int32_t>();
        } else if (point == "router.weights") {
            fixed_weights[static_cast<std::size_t>(layer)] = t.to_vector<float>();
        } else if (point == "ffn.x" && layer == bench_layer) {
            bench_ffn_x_bits = t.to_vector<std::uint16_t>();
        }
    };
    const std::vector<float> reference_logits = run_step(baseline, true, &capture);
    check_finite_logits(reference_logits, "baseline reference");
    for (int l = 0; l < layers; ++l) {
        REQUIRE(fixed_picks[static_cast<std::size_t>(l)].size() == static_cast<std::size_t>(4 * picks));
        REQUIRE(fixed_weights[static_cast<std::size_t>(l)].size() == static_cast<std::size_t>(4 * picks));
    }
    REQUIRE(bench_ffn_x_bits.size() == static_cast<std::size_t>(4) * dim);
    amiom::model::DebugTapHook inject{};
    inject.on_point_mut = [&](int layer, std::string_view point, amiom::Tensor& t) {
        amiom::Stream& comp = t.device().compute_stream();
        if (point == "router.picks") {
            copy_to_device(
                comp,
                std::as_bytes(std::span<const std::int32_t>{fixed_picks[static_cast<std::size_t>(layer)]}),
                t,
                0u);
            comp.synchronize();
        } else if (point == "router.weights") {
            copy_to_device(
                comp, std::as_bytes(std::span<const float>{fixed_weights[static_cast<std::size_t>(layer)]}), t, 0u);
            comp.synchronize();
        }
    };

    // Self-check the teacher-forcing injection: re-running the baseline with its own captured router picks and
    // weights must reproduce the reference logits bit-exactly.
    const std::vector<float> baseline_injected = run_step(baseline, true, &inject);
    CHECK(baseline_injected == reference_logits);

    const std::array<amiom::moe::DispatchMode, 3> modes{
        amiom::moe::DispatchMode::hybrid,
        amiom::moe::DispatchMode::all_cpu,
        amiom::moe::DispatchMode::all_pcie,
    };

    // Forced (teacher-forced) routing: the full 40-layer run verifies finite logits, lossless pick accounting and
    // zero steady-state SSD reads. Tight numerical parity is checked per layer at the hook seam below: over 40
    // layers even forced-routing hidden states accumulate small per-layer cold-path FP differences.
    for (const amiom::moe::DispatchMode mode : modes) {
        hook.set_mode(mode);
        hook.reset_telemetry();
        const std::vector<float> got = run_step(hook, true, &inject);
        hook.end_step();
        check_finite_logits(got, mode_name(mode));
        const amiom::moe::PlacementTelemetry& t = hook.telemetry();
        const std::uint64_t total_picks = t.hot_picks + t.loaned_picks + t.host_cpu_picks + t.host_pcie_picks;
        CHECK(total_picks == static_cast<std::uint64_t>(layers) * 4u * static_cast<std::uint64_t>(picks));
        CHECK(t.ssd_expert_bytes == 0u);
        std::cout << "[model " << label << " forced " << mode_name(mode) << "] cpu_picks=" << t.host_cpu_picks
                  << " pcie_picks=" << t.host_pcie_picks << " hot_picks=" << t.hot_picks << '\n';
    }

    // Natural routing: keep the full 40-layer run for finite outputs, lossless pick accounting and zero SSD reads.
    for (const amiom::moe::DispatchMode mode : modes) {
        hook.set_mode(mode);
        hook.reset_telemetry();
        const std::vector<float> got = run_step(hook, true);
        hook.end_step();
        check_finite_logits(got, mode_name(mode));
        const amiom::moe::PlacementTelemetry& t = hook.telemetry();
        const std::uint64_t total_picks = t.hot_picks + t.loaned_picks + t.host_cpu_picks + t.host_pcie_picks;
        CHECK(total_picks == static_cast<std::uint64_t>(layers) * 4u * static_cast<std::uint64_t>(picks));
        CHECK(t.ssd_expert_bytes == 0u);
    }

    // Build a controlled single-real-layer workload: the captured layer bench_layer ffn.x, router weights and
    // bucket_rows * top_k distinct Host-Cache-resident Cold Experts (m = 1 each, all m <= 4). Every mode dispatches
    // identical args directly at the hook seam, so placement and inputs stay fixed across modes and repeats.
    std::vector<std::int32_t> bench_cold_experts;
    bench_cold_experts.reserve(bench_entries);
    for (int e = 0; e < experts && bench_cold_experts.size() < bench_entries; ++e) {
        if (expert_cache.slot(bench_layer, e).rank >= 0) {
            continue;
        }
        if (expert_cache.loaned_pool().lookup(bench_layer, e).has_value()) {
            continue;
        }
        const auto slot = host_cache.find(bench_layer, e);
        if (!slot.has_value() || host_cache.state(*slot) != amiom::hostcache::HostCache::State::resident) {
            continue;
        }
        bench_cold_experts.push_back(e);
    }
    REQUIRE(bench_cold_experts.size() == bench_entries);

    std::vector<std::int32_t> bench_picks(bench_entries);
    for (std::size_t i = 0; i < bench_entries; ++i) {
        bench_picks[i] = bench_cold_experts[i];
    }
    const std::vector<float> bench_weights = fixed_weights[static_cast<std::size_t>(bench_layer)];
    REQUIRE(bench_weights.size() == bench_entries);

    std::array<amiom::Tensor, 4> bench_ffn_x{};
    std::array<amiom::Tensor, 4> bench_cold{};
    for (int r = 0; r < 4; ++r) {
        bench_ffn_x[static_cast<std::size_t>(r)] = amiom::Tensor::from_vector(
            std::span<const std::uint16_t>{bench_ffn_x_bits.data(), bench_ffn_x_bits.size()},
            amiom::Shape{4u, dim},
            amiom::DataType::BF16,
            *devs[static_cast<std::size_t>(r)]);
        bench_cold[static_cast<std::size_t>(r)] = amiom::create_device_tensor(
            amiom::Shape{4u, dim}, amiom::DataType::BF16, *devs[static_cast<std::size_t>(r)]);
    }
    amiom::Tensor bench_baseline_cold =
        amiom::create_device_tensor(amiom::Shape{4u, dim}, amiom::DataType::BF16, *devs[0]);
    std::array<std::vector<std::int32_t>, 4> bench_local_hot{};
    std::array<std::span<std::int32_t>, 4> bench_hot_spans{};
    for (int r = 0; r < 4; ++r) {
        bench_local_hot[static_cast<std::size_t>(r)].assign(bench_entries, -1);
        bench_hot_spans[static_cast<std::size_t>(r)] = std::span<std::int32_t>{
            bench_local_hot[static_cast<std::size_t>(r)].data(), bench_local_hot[static_cast<std::size_t>(r)].size()};
    }
    const auto make_bench_args = [&](amiom::Tensor* cold_out_rank0, std::span<amiom::Tensor> cold_out_per_rank) {
        for (auto& v : bench_local_hot) {
            std::fill(v.begin(), v.end(), -1);
        }
        return amiom::model::ColdExpertDispatchArgs{
            .layer = bench_layer,
            .active_rows = 4,
            .bucket_rows = 4,
            .top_k = picks,
            .picks_host = std::span<const std::int32_t>{bench_picks.data(), bench_picks.size()},
            .weights_host = std::span<const float>{bench_weights.data(), bench_weights.size()},
            .ffn_x_device = &bench_ffn_x[0],
            .local_hot_ids_host_out =
                std::span<std::span<std::int32_t>>{bench_hot_spans.data(), bench_hot_spans.size()},
            .cold_out_rank0 = cold_out_rank0,
            .compute_stream_rank0 = &devs[0]->compute_stream(),
            .ffn_x_per_rank = std::span<const amiom::Tensor>{bench_ffn_x.data(), bench_ffn_x.size()},
            .cold_out_per_rank = cold_out_per_rank,
            .phase = amiom::placement::Phase::decode,
            .prompt_tokens = 0,
            .deterministic_reduce = false,
        };
    };
    const auto read_bf16_floats = [](const amiom::Tensor& t) {
        const auto bits = t.to_vector<std::uint16_t>();
        std::vector<float> out(bits.size());
        for (std::size_t i = 0; i < bits.size(); ++i) {
            out[i] = amiom::BFloat16{bits[i]}.to_float();
        }
        return out;
    };
    const auto read_collated_cold = [&]() {
        std::vector<float> total(4u * dim, 0.0f);
        for (int r = 0; r < 4; ++r) {
            const std::vector<float> vals = read_bf16_floats(bench_cold[static_cast<std::size_t>(r)]);
            REQUIRE(vals.size() == total.size());
            for (std::size_t i = 0; i < total.size(); ++i) {
                total[i] += vals[i];
            }
        }
        return total;
    };

    // GPU-only rank-0 reference for identical ffn.x/picks/weights (the baseline executes all picks on one GPU).
    {
        amiom::model::ColdExpertDispatchArgs ref_args = make_bench_args(&bench_baseline_cold, {});
        baseline.dispatch(ref_args);
        devs[0]->compute_stream().synchronize();
    }
    const std::vector<float> bench_reference = read_bf16_floats(bench_baseline_cold);

    // Per-layer hook-seam parity: the same fixed inputs through hybrid / all_cpu / all_pcie vs the GPU-only
    // reference. GPU-only uses the strict GPU tolerance; CPU-containing paths use the relaxed HostForm tolerance.
    for (const amiom::moe::DispatchMode mode : modes) {
        hook.set_mode(mode);
        hook.reset_telemetry();
        const auto args =
            make_bench_args(&bench_cold[0], std::span<amiom::Tensor>{bench_cold.data(), bench_cold.size()});
        hook.dispatch(args);
        const std::vector<float> got = read_collated_cold();
        const amiom::moe::PlacementTelemetry& t = hook.telemetry();
        const ModelLogitTolerance tolerance = (mode == amiom::moe::DispatchMode::all_cpu || t.host_cpu_picks > 0u)
                                                  ? ModelLogitTolerance::cpu_relaxed
                                                  : ModelLogitTolerance::gpu_distributed;
        const std::string seam_label = std::string("seam ") + label + " " + mode_name(mode);
        check_model_logits(got, bench_reference, tolerance, seam_label.c_str());
        CHECK(t.hot_picks == 0u);
        CHECK(t.loaned_picks == 0u);
        CHECK(t.ssd_expert_bytes == 0u);
        CHECK(t.host_cpu_picks + t.host_pcie_picks == bench_entries);
        for (const auto& hot_ids : bench_local_hot) {
            for (const std::int32_t id : hot_ids) {
                CHECK(id == -1);
            }
        }
        std::cout << "[model " << label << " seam " << mode_name(mode) << "] cpu_picks=" << t.host_cpu_picks
                  << " pcie_picks=" << t.host_pcie_picks << '\n';
    }

    if (check_hybrid_latency) {
        // Decode cold-expert latency: identical fixed layer inputs, warm up each mode, then interleave repeats and
        // compare medians. Placement is not ticked during the benchmark, so every mode sees the same Cold Experts.
        DispatchTimingHook timing(hook);
        for (const amiom::moe::DispatchMode mode : modes) {
            hook.set_mode(mode);
            const auto args =
                make_bench_args(&bench_cold[0], std::span<amiom::Tensor>{bench_cold.data(), bench_cold.size()});
            timing.reset_timing();
            timing.dispatch(args);
        }
        std::array<std::vector<double>, 3> cold_times;
        std::array<std::uint64_t, 3> cpu_picks{};
        std::array<std::uint64_t, 3> pcie_picks{};
        std::array<std::uint64_t, 3> hot_picks{};
        constexpr int kReps = 7;
        for (int rep = 0; rep < kReps; ++rep) {
            for (std::size_t mi = 0; mi < modes.size(); ++mi) {
                hook.set_mode(modes[mi]);
                hook.reset_telemetry();
                timing.reset_timing();
                const auto args =
                    make_bench_args(&bench_cold[0], std::span<amiom::Tensor>{bench_cold.data(), bench_cold.size()});
                timing.dispatch(args);
                cold_times[mi].push_back(timing.elapsed_ms());
                const amiom::moe::PlacementTelemetry& t = hook.telemetry();
                cpu_picks[mi] += t.host_cpu_picks;
                pcie_picks[mi] += t.host_pcie_picks;
                hot_picks[mi] += t.hot_picks;
                CHECK(t.ssd_expert_bytes == 0u);
                CHECK(t.loaned_picks == 0u);
            }
        }
        const double hybrid_ms = median_value(cold_times[0]);
        const double all_cpu_ms = median_value(cold_times[1]);
        const double all_pcie_ms = median_value(cold_times[2]);
        std::cout << "[model " << label << " timing] hybrid=" << hybrid_ms << "ms(cpu=" << cpu_picks[0]
                  << ",pcie=" << pcie_picks[0] << ") all_cpu=" << all_cpu_ms << "ms(cpu=" << cpu_picks[1]
                  << ") all_pcie=" << all_pcie_ms << "ms(pcie=" << pcie_picks[2] << ")" << '\n';
        CHECK(hybrid_ms < all_cpu_ms);
        CHECK(hybrid_ms < all_pcie_ms);
        CHECK(cpu_picks[0] > 0u);
        CHECK(pcie_picks[0] > 0u);
        for (std::size_t mi = 0; mi < modes.size(); ++mi) {
            CHECK(hot_picks[mi] == 0u);
            CHECK(cpu_picks[mi] + pcie_picks[mi] == bench_entries * static_cast<std::uint64_t>(kReps));
        }
        CHECK(cpu_picks[1] == bench_entries * static_cast<std::uint64_t>(kReps));
        CHECK(pcie_picks[2] == bench_entries * static_cast<std::uint64_t>(kReps));
    }
}
void run_both_models(bool loans) {
    const auto model_opt = model_env_path("AMIOM_MODEL");
    REQUIRE_MESSAGE(model_opt.has_value(), "AMIOM_MODEL must be set");
    if (!model_opt.has_value()) {
        return;
    }
    const fs::path& model_path = *model_opt;
    const fs::path iq3_path = resolve_model_iq3(model_path);
    REQUIRE_MESSAGE(!iq3_path.empty(), "UD-IQ3_XXS model not found (AMIOM_IQ3_MODEL/AMIOM_DATA_DIR/sibling)");
    const fs::path engram_path = resolve_model_engram(model_path);

    std::array<std::unique_ptr<amiom::Device>, 4> owned;
    std::array<amiom::Device*, 4> devs{};
    for (int r = 0; r < 4; ++r) {
        owned[static_cast<std::size_t>(r)] = std::make_unique<amiom::Device>(r);
        devs[static_cast<std::size_t>(r)] = owned[static_cast<std::size_t>(r)].get();
    }

    run_real_model_case(
        std::span<amiom::Device* const>{devs.data(), devs.size()},
        model_path,
        engram_path,
        "MXFP4",
        /*check_hybrid_latency=*/true,
        loans);
    run_real_model_case(
        std::span<amiom::Device* const>{devs.data(), devs.size()},
        iq3_path,
        engram_path,
        "UD-IQ3_XXS",
        /*check_hybrid_latency=*/false,
        loans);
}
}  // namespace

TEST_SUITE("loan") {
    TEST_CASE("loan_hybrid_dispatch_4gpu: 40-layer 1214 MXFP4 + UD-IQ3_XXS logits parity, zero steady SSD reads") {
        run_both_models(true);
    }
}

TEST_SUITE("model") {
    TEST_CASE("model_hybrid_dispatch_4gpu: 40-layer 1214 MXFP4 + UD-IQ3_XXS logits parity, zero steady SSD reads") {
        run_both_models(false);
    }
}

TEST_SUITE("host") {
    TEST_CASE("pacing gate scope blocks 512 KiB Promotion chunks only while active and releases immediately") {
        constexpr std::size_t kSlice = std::size_t{600} * 1024u;
        const std::uint32_t fid = amiom::reader::file_id(amiom::reader::Pack::coded, 0);
        std::vector<std::array<amiom::FileRange, 3>> records(1);
        records[0] = {
            amiom::FileRange{fid, 0, kSlice},
            amiom::FileRange{fid, kSlice, kSlice},
            amiom::FileRange{fid, 2u * kSlice, kSlice},
        };
        std::vector<std::byte> file(3u * kSlice, std::byte{0});
        FakeHostReads reads(file);
        amiom::placement::HostBudget host_budget{};
        const std::uint64_t slot_bytes = 3u * kSlice;
        host_budget.copies_feed_promotions = true;
        host_budget.classes = {amiom::placement::HostClass{slot_bytes, /*slots=*/2u, /*reserve_floor=*/1u}};
        host_budget.bytes = 2u * slot_bytes;
        host_budget.record_class = {0};
        amiom::hostcache::HostCacheConfig hcfg{};
        hcfg.layers = 1;
        hcfg.experts = 1;
        hcfg.register_with_hip = false;
        hcfg.touch_threads = 1;
        amiom::hostcache::HostCache host_cache(host_budget, records, reads, hcfg);
        amiom::placement::Decisions fill{};
        fill.prefetch.push_back(
            amiom::placement::Prefetch{
                amiom::placement::kFirstPrefetchId, 0, static_cast<amiom::placement::Expert>(0)});
        host_cache.apply(fill);
        const auto fill_results = host_cache.commit_loads();
        REQUIRE(fill_results.size() == 1u);
        REQUIRE(fill_results[0].status == amiom::placement::Result::Status::done);

        amiom::model::ExpertSlotTable table;
        table.world_size = 1;
        table.num_layers = 1;
        table.num_experts = 1;
        amiom::model::LayerExpertFormat fmt{};
        fmt.matrix_dtypes = {amiom::DataType::U8, amiom::DataType::U8, amiom::DataType::U8};
        fmt.matrix_slice_bytes = {kSlice, kSlice, kSlice};
        table.layer_formats = {fmt};
        table.map.assign(1, amiom::model::ExpertSlot{-1, -1});
        table.pools.resize(1);
        table.pools[0].resize(1);
        table.pools[0][0].expert_ids.assign(1, -1);

        amiom::cache::PromotionPacingGate gate;
        ChunkGateWriter writer(/*wait_for_external_gate=*/false);
        writer.set_gate(gate);
        std::unique_ptr<amiom::moe::ActiveFetchGateScope> scope;
        std::atomic<bool> scope_ready{false};
        writer.set_on_first([&] {
            scope = std::make_unique<amiom::moe::ActiveFetchGateScope>(gate);
            scope_ready.store(true, std::memory_order_release);
        });

        amiom::cache::ExpertCacheConfig ecfg{};
        ecfg.promotion_chunk_bytes = std::size_t{512} * 1024u;
        ecfg.copies_feed_promotions = true;
        amiom::cache::ExpertCache expert_cache(table, writer, &host_cache, nullptr, gate, ecfg);
        amiom::placement::Decisions promote{};
        promote.promote.push_back(
            amiom::placement::Promotion{
                .id = 1,
                .layer = 0,
                .expert = 0,
                .replaces = -1,
                .card = 0,
            });
        expert_cache.apply(promote);
        REQUIRE(writer.wait_chunks(1u, std::chrono::milliseconds(5000)));
        const auto ready_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!scope_ready.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < ready_deadline) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        REQUIRE(scope_ready.load(std::memory_order_acquire));
        REQUIRE(scope != nullptr);
        // The Promotion is paused at the next 512 KiB chunk boundary while the gate is held.
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        CHECK(writer.chunks() == 1u);
        CHECK_FALSE(writer.second_while_active());

        scope.reset();
        std::vector<amiom::placement::Result> results;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (results.empty() && std::chrono::steady_clock::now() < deadline) {
            auto batch = expert_cache.commit();
            results.insert(results.end(), std::make_move_iterator(batch.begin()), std::make_move_iterator(batch.end()));
            if (results.empty()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        REQUIRE(results.size() == 1u);
        CHECK(results[0].status == amiom::placement::Result::Status::done);
        const std::vector<std::size_t> chunks = writer.chunk_sizes();
        REQUIRE(chunks.size() >= 2u);
        for (const std::size_t n : chunks) {
            CHECK(n <= 512u * 1024u);
        }
        CHECK_FALSE(writer.second_while_active());
    }
}

TEST_SUITE("loan_focus") {
    TEST_CASE("fast decode keeps each rank's rounded sum when loans move experts to rank zero") {
        // A previous model can leave peer access enabled in this process.
        {
            amiom::Device first(0), second(1);
            (void)first.enable_peer_access(second);
            (void)second.enable_peer_access(first);
        }
        amiom::Device a(0), b(1);
        TinyHookFixture fx({&a, &b}, amiom::gguf::Type::MXFP4, amiom::DataType::MXFP4, 256, 256, 4, 4, 1, 1);
        const std::vector<std::int32_t> ids{1, 2, 3, 0};
        const std::vector<float> weights{0.132f, 0.241f, 0.337f, 0.29f};
        auto off = fx.dispatch_per_rank(DispatchMode::all_pcie, ids, weights);
        fx.attach_loaned_experts(2);
        auto on = fx.dispatch_per_rank(DispatchMode::all_pcie, ids, weights);
        REQUIRE(fx.hook->telemetry().loaned_picks == 2);
        for (size_t i = 0; i < off.size(); ++i) {
            CHECK(on[i].to_vector<std::uint16_t>() == off[i].to_vector<std::uint16_t>());
        }
    }
}
