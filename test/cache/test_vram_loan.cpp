// SPDX-License-Identifier: Apache-2.0

// VRAM-LOAN: VramLoanManager pure carving math, lifecycle, policy thresholds and guards (host) plus
// GraphRunner prefill-scratch lease integration on one GPU (device).

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "amiom/buffer.hpp"
#include "amiom/cache/expert_cache.hpp"
#include "amiom/cache/loaned_slot_pool.hpp"
#include "amiom/cache/vram_loan.hpp"
#include "amiom/dtype.hpp"
#include "amiom/event.hpp"
#include "amiom/hostcache/host_cache.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/graph_runner.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/placement/hysteresis_policy.hpp"
#include "amiom/placement/massive_experts.hpp"
#include "amiom/placement/policy.hpp"
#include "amiom/placement/usage_profile.hpp"
#include "amiom/reader/reader.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"
#include "cache/expert_cache.hpp"
#include "cache/vram_loan.hpp"
#include "placement_test.hpp"
#include "support/synthetic_40l_fixture.hpp"
#include "temp_dir.hpp"

namespace amiom::cache {

namespace {

using amiom::placement::Budgets;
using amiom::placement::Decisions;
using amiom::placement::Eviction;
using amiom::placement::Expert;
using amiom::placement::HysteresisConfig;
using amiom::placement::HysteresisPolicy;
using amiom::placement::LayerStep;
using amiom::placement::Phase;
using amiom::placement::Placement;
using amiom::placement::Policy;
using amiom::placement::Promotion;
using amiom::placement::Result;
using amiom::placement::StrataConfig;
using amiom::placement::TieredConfig;
using amiom::placement::UsageProfile;
using amiom::test::placement::ProfileFile;
using amiom::test::placement::write_file;

constexpr std::size_t kMxfp4SliceBytes = 6'266'880;  // 2304x5120 MXFP4
constexpr std::size_t kMxfp4ExpertBytes = 3 * kMxfp4SliceBytes;

std::size_t align_up_test(std::size_t value, std::size_t alignment) {
    const std::size_t rem = value % alignment;
    return rem == 0 ? value : value + (alignment - rem);
}

std::array<Shape, 3> mxfp4_shapes() { return {Shape{2304, 5120}, Shape{2304, 5120}, Shape{5120, 2304}}; }

model::LayerExpertFormat mxfp4_format() {
    model::LayerExpertFormat fmt{};
    fmt.matrix_dtypes = {DataType::MXFP4, DataType::MXFP4, DataType::MXFP4};
    fmt.matrix_slice_bytes = {kMxfp4SliceBytes, kMxfp4SliceBytes, kMxfp4SliceBytes};
    return fmt;
}

std::size_t layer_bytes_spec(
    std::int32_t slots, const model::LayerExpertFormat& fmt, const std::array<Shape, 3>& shapes) {
    std::size_t offset = 0u;
    for (std::size_t m = 0; m < 3u; ++m) {
        const std::size_t slice = byte_size(fmt.matrix_dtypes[m], shapes[m]);
        const std::size_t alignment = std::max<std::size_t>(256u, dtype_info(fmt.matrix_dtypes[m]).alignment);
        offset = align_up_test(offset, alignment);
        offset += static_cast<std::size_t>(slots) * slice;
    }
    return align_up_test(offset, 256u);
}

UsageProfile profile_file(
    std::vector<std::uint64_t> counts, std::uint32_t layers, std::uint32_t experts, std::uint32_t k = 1) {
    amiom::test::TempDir tmp;
    ProfileFile f;
    f.layers = layers;
    f.experts = experts;
    f.k = k;
    f.counts = std::move(counts);
    const std::string path = tmp.path("vram-loan.profile");
    write_file(path, f.bytes());
    return UsageProfile::load({.shipped = path, .learned = path + ".learned", .shipped_only = true});
}

class NoopSlotWriter final : public SlotWriter {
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

model::ExpertSlotTable make_small_table() {
    model::ExpertSlotTable table;
    table.world_size = 1;
    table.num_layers = 1;
    table.num_experts = 4;
    model::LayerExpertFormat fmt{};
    fmt.matrix_dtypes = {DataType::MXFP4, DataType::MXFP4, DataType::MXFP4};
    fmt.matrix_slice_bytes = {68, 68, 544};
    table.layer_formats = {fmt};
    table.map.assign(4, model::ExpertSlot{-1, -1});
    table.pools.resize(1);
    table.pools[0].resize(1);
    table.pools[0][0].expert_ids.assign(1, -1);
    return table;
}

class RecordingPolicy final : public Policy {
public:
    struct Call {
        std::vector<std::vector<std::int32_t>> slots;
        float hysteresis = 0.0f;
        float min_gain = 0.0f;
    };

    explicit RecordingPolicy(Policy* inner = nullptr) : inner_(inner) {}

    std::string_view name() const override { return inner_ != nullptr ? inner_->name() : "recording"; }
    Placement initial(const Budgets& budgets, const UsageProfile& profile) override {
        return inner_ != nullptr ? inner_->initial(budgets, profile) : Placement{};
    }
    void observe(const LayerStep& step) override {
        if (inner_ != nullptr) {
            inner_->observe(step);
        }
    }
    Decisions tick(const amiom::placement::Tick& tick) override {
        return inner_ != nullptr ? inner_->tick(tick) : Decisions{};
    }
    [[nodiscard]] std::span<const float> heat() const override {
        return inner_ != nullptr ? inner_->heat() : std::span<const float>{};
    }
    void set_loaned_capacity(
        std::span<const std::vector<std::int32_t>> slots_per_card_layer, float hysteresis, float min_gain) override {
        if (throw_on_set || throw_once_on_set) {
            if (throw_once_on_set) {
                throw_once_on_set = false;
            }
            throw std::runtime_error("injected set_loaned_capacity failure");
        }
        Call call;
        for (const auto& rank_slots : slots_per_card_layer) {
            call.slots.emplace_back(rank_slots.begin(), rank_slots.end());
        }
        call.hysteresis = hysteresis;
        call.min_gain = min_gain;
        const bool clearing = call.slots.empty();
        calls.push_back(std::move(call));
        if (inner_ != nullptr) {
            inner_->set_loaned_capacity(slots_per_card_layer, hysteresis, min_gain);
        }
        if (on_set) {
            on_set(clearing);
        }
    }

    bool throw_on_set = false;
    bool throw_once_on_set = false;
    std::function<void(bool clearing)> on_set;
    std::vector<Call> calls;

private:
    Policy* inner_ = nullptr;
};

class LoanedTableFixture {
public:
    LoanedTableFixture() : table(make_small_table()), cache(table, writer, nullptr, nullptr, gate, cfg) {}

    model::ExpertSlotTable table;
    NoopSlotWriter writer;
    PromotionPacingGate gate;
    ExpertCacheConfig cfg{};
    ExpertCache cache;
};

std::vector<Result> done_loads(const Placement& placement) {
    std::vector<Result> out;
    for (const auto& card : placement.cards) {
        for (const Promotion& load : card.loads) {
            out.push_back(Result{load.id, Result::Status::done, 0, 0.0f, 0.0f, 0.0f});
        }
    }
    return out;
}

struct DecodeStep {
    std::vector<Expert> experts;
    std::vector<float> weights;
    std::vector<std::uint8_t> on;
    std::uint32_t tokens = 0;
    std::uint16_t layer = 0;

    [[nodiscard]] LayerStep view() const { return LayerStep{1, Phase::decode, 0, tokens, layer, experts, weights, on}; }
};

DecodeStep decode_step(
    std::uint16_t layer, Expert expert, std::uint32_t tokens, std::uint16_t picks = 1, bool on_device = false) {
    DecodeStep step;
    step.tokens = tokens;
    step.layer = layer;
    step.experts.assign(static_cast<std::size_t>(tokens) * picks, -1);
    for (std::uint32_t t = 0; t < tokens; ++t) {
        step.experts[static_cast<std::size_t>(t) * picks] = expert;
    }
    step.weights.assign(step.experts.size(), 0.1f);
    step.on.assign(step.experts.size(), on_device ? 1 : 0);
    return step;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("plan_loan carves 256-byte-aligned MXFP4 layouts for world_size 1 and 4") {
        const auto shapes = mxfp4_shapes();
        const auto fmt = mxfp4_format();
        const std::size_t layer_bytes = layer_bytes_spec(1, fmt, shapes);
        REQUIRE(layer_bytes == kMxfp4ExpertBytes);

        detail::LoanRankSpec rank;
        rank.formats.assign(40, fmt);
        rank.shapes.assign(40, shapes);
        const std::size_t layer3 = layer_bytes_spec(3, fmt, shapes);
        const std::size_t layer4 = layer_bytes_spec(4, fmt, shapes);
        rank.tail_bytes = 40 * layer3 + (layer4 - layer3 - 1);
        const detail::LoanPlan plan = detail::plan_loan(std::span<const detail::LoanRankSpec>(&rank, 1), 1);
        REQUIRE_FALSE(plan.empty());
        REQUIRE(plan.slots_per_rank.size() == 1);
        CHECK(plan.slots_per_rank[0] == 3);
        CHECK(plan.total_slots == 120);
        CHECK(plan.total_bytes == 40 * layer3);
        REQUIRE(plan.layer_offsets.size() == 1);
        REQUIRE(plan.layer_offsets[0].size() == 40);
        for (std::size_t l = 0; l < 40; ++l) {
            CHECK(plan.layer_offsets[0][l] % 256 == 0);
            CHECK(plan.layer_offsets[0][l] == l * layer3);
            CHECK(plan.layer_offsets[0][l] + layer3 <= rank.tail_bytes);
        }

        // Four ranks with independent per-rank budgets: E_r = {1, 2, 3, 4}.
        std::vector<detail::LoanRankSpec> ranks(4);
        const std::array<std::size_t, 4> expected{1, 2, 3, 4};
        std::size_t total_slots = 0;
        std::size_t total_bytes = 0;
        for (std::size_t r = 0; r < 4; ++r) {
            ranks[r].formats.assign(40, fmt);
            ranks[r].shapes.assign(40, shapes);
            const std::size_t e = expected[r];
            ranks[r].tail_bytes = 40 * layer_bytes_spec(static_cast<std::int32_t>(e), fmt, shapes) + 511u;
            total_slots += 40 * e;
            total_bytes += 40 * layer_bytes_spec(static_cast<std::int32_t>(e), fmt, shapes);
        }
        const detail::LoanPlan plan4 =
            detail::plan_loan(std::span<const detail::LoanRankSpec>(ranks.data(), ranks.size()), 1);
        REQUIRE_FALSE(plan4.empty());
        CHECK(plan4.slots_per_rank == std::vector<std::int32_t>{1, 2, 3, 4});
        CHECK(plan4.total_slots == total_slots);
        CHECK(plan4.total_bytes == total_bytes);
        for (std::size_t r = 0; r < 4; ++r) {
            REQUIRE(plan4.layer_offsets[r].size() == 40);
            const std::size_t per_layer = layer_bytes_spec(static_cast<std::int32_t>(expected[r]), fmt, shapes);
            for (std::size_t l = 0; l < 40; ++l) {
                CHECK(plan4.layer_offsets[r][l] == l * per_layer);
                CHECK(plan4.layer_offsets[r][l] + per_layer <= ranks[r].tail_bytes);
            }
        }
    }

    TEST_CASE("plan_loan handles heterogeneous 7-quant UD-IQ3_XXS layers and all-zero guards") {
        const std::array<DataType, 7> dtypes{
            DataType::MXFP4,
            DataType::IQ3_XXS,
            DataType::Q3_K,
            DataType::IQ2_S,
            DataType::IQ2_XXS,
            DataType::IQ2_XS,
            DataType::IQ3_S};
        const std::array<Shape, 3> shapes{Shape{1024, 2048}, Shape{1024, 2048}, Shape{2048, 1024}};
        std::vector<model::LayerExpertFormat> formats(7);
        for (std::size_t l = 0; l < 7; ++l) {
            model::LayerExpertFormat fmt{};
            fmt.matrix_dtypes = {dtypes[(l + 0) % 7], dtypes[(l + 1) % 7], dtypes[(l + 2) % 7]};
            fmt.matrix_slice_bytes = {
                byte_size(fmt.matrix_dtypes[0], shapes[0]),
                byte_size(fmt.matrix_dtypes[1], shapes[1]),
                byte_size(fmt.matrix_dtypes[2], shapes[2])};
            formats[l] = fmt;
        }
        auto sum_bytes = [&](std::int32_t slots) {
            std::size_t total = 0u;
            for (std::size_t l = 0; l < 7; ++l) {
                total += layer_bytes_spec(slots, formats[l], shapes);
            }
            return total;
        };
        const std::size_t bytes1 = sum_bytes(1);
        const std::size_t bytes2 = sum_bytes(2);
        REQUIRE(bytes2 > bytes1);

        std::vector<detail::LoanRankSpec> ranks(4);
        const std::array<std::int32_t, 4> expected{2, 2, 1, 2};
        std::size_t total_slots = 0;
        std::size_t total_bytes = 0;
        for (std::size_t r = 0; r < 4; ++r) {
            ranks[r].formats = formats;
            ranks[r].shapes.assign(7, shapes);
            ranks[r].tail_bytes = expected[r] == 2 ? bytes2 : bytes1;
            total_slots += 7 * static_cast<std::size_t>(expected[r]);
            total_bytes += ranks[r].tail_bytes;
        }
        const detail::LoanPlan plan =
            detail::plan_loan(std::span<const detail::LoanRankSpec>(ranks.data(), ranks.size()), 1);
        REQUIRE_FALSE(plan.empty());
        CHECK(plan.slots_per_rank == std::vector<std::int32_t>{2, 2, 1, 2});
        CHECK(plan.total_slots == total_slots);
        CHECK(plan.total_bytes == total_bytes);
        for (std::size_t r = 0; r < 4; ++r) {
            const std::size_t per_layer =
                layer_bytes_spec(expected[r], formats[0], shapes);  // each layer differs; only alignment/bounds here
            (void)per_layer;
            std::size_t offset = 0u;
            for (std::size_t l = 0; l < 7; ++l) {
                CHECK(plan.layer_offsets[r][l] == offset);
                CHECK(plan.layer_offsets[r][l] % 256 == 0);
                offset += layer_bytes_spec(expected[r], formats[l], shapes);
                CHECK(plan.layer_offsets[r][l] < ranks[r].tail_bytes);
            }
            CHECK(offset == ranks[r].tail_bytes);
        }

        // Threshold guard: any rank below min_loan_bytes_per_rank produces an all-zero plan.
        {
            detail::LoanRankSpec low = ranks[0];
            low.tail_bytes = 100;
            std::vector<detail::LoanRankSpec> two{ranks[0], low};
            const detail::LoanPlan zero = detail::plan_loan(two, 101);
            CHECK(zero.empty());
            CHECK(zero.slots_per_rank == std::vector<std::int32_t>{0, 0});
        }
        // Zero-fit guard: one rank cannot fit a single expert -> all-zero plan.
        {
            detail::LoanRankSpec tiny = ranks[0];
            tiny.tail_bytes = bytes1 - 1;
            std::vector<detail::LoanRankSpec> two{ranks[0], tiny};
            const detail::LoanPlan zero = detail::plan_loan(two, 1);
            CHECK(zero.empty());
            CHECK(zero.slots_per_rank == std::vector<std::int32_t>{0, 0});
        }
        // Invalid geometry mismatch and empty layers.
        {
            detail::LoanRankSpec bad = ranks[0];
            bad.shapes.pop_back();
            CHECK_THROWS_AS(
                (void)detail::plan_loan(std::span<const detail::LoanRankSpec>(&bad, 1), 1), std::invalid_argument);
            detail::LoanRankSpec no_layers;
            CHECK_THROWS_AS(
                (void)detail::plan_loan(std::span<const detail::LoanRankSpec>(&no_layers, 1), 1),
                std::invalid_argument);
            CHECK(detail::plan_loan(std::span<const detail::LoanRankSpec>{}, 1).empty());
        }
    }

    TEST_CASE("LoanLifecycle validates config, idempotency, statistics and exact yield order") {
        auto expect_bad = [](auto mutate) {
            VramLoanConfig cfg{};
            mutate(cfg);
            CHECK_THROWS_AS((void)detail::LoanLifecycle(cfg), std::invalid_argument);
            CHECK_THROWS_AS((void)VramLoanManager(cfg), std::invalid_argument);
        };
        expect_bad([](VramLoanConfig& c) { c.hysteresis = 0.99f; });
        expect_bad([](VramLoanConfig& c) { c.hysteresis = std::numeric_limits<float>::quiet_NaN(); });
        expect_bad([](VramLoanConfig& c) { c.hysteresis = std::numeric_limits<float>::infinity(); });
        expect_bad([](VramLoanConfig& c) { c.min_gain = -0.01f; });
        expect_bad([](VramLoanConfig& c) { c.min_gain = std::numeric_limits<float>::quiet_NaN(); });

        detail::LoanLifecycle life;
        CHECK_FALSE(life.is_active());
        CHECK(life.activate(120, 4096));
        CHECK(life.is_active());
        CHECK(life.stats().acquire_count == 1);
        CHECK(life.stats().active_loaned_slots == 120);
        CHECK(life.stats().peak_loaned_slots == 120);
        CHECK(life.stats().peak_loaned_bytes == 4096);

        // Active acquire is idempotent and leaves statistics unchanged.
        CHECK_FALSE(life.activate(999, 9999));
        CHECK(life.stats().acquire_count == 1);
        CHECK(life.stats().peak_loaned_slots == 120);
        CHECK(life.stats().peak_loaned_bytes == 4096);

        CHECK(life.deactivate(2.5));
        CHECK_FALSE(life.is_active());
        CHECK(life.stats().yield_count == 1);
        CHECK(life.stats().active_loaned_slots == 0);
        CHECK(life.stats().last_yield_ms == doctest::Approx(2.5));
        CHECK(life.stats().max_yield_ms == doctest::Approx(2.5));
        // Inactive yield is idempotent.
        CHECK_FALSE(life.deactivate(100.0));
        CHECK(life.stats().yield_count == 1);
        CHECK(life.stats().max_yield_ms == doctest::Approx(2.5));

        CHECK(life.activate(40, 2048));
        CHECK(life.stats().peak_loaned_slots == 120);
        CHECK(life.stats().peak_loaned_bytes == 4096);
        std::vector<std::string> order;
        CHECK(life.yield(
            [&] { order.push_back("drain"); },
            [&] { order.push_back("sync"); },
            [&] { order.push_back("clear"); },
            [&] { order.push_back("detach"); },
            [&] { order.push_back("release"); },
            [&] { order.push_back("reacquire"); }));
        CHECK(order == std::vector<std::string>{"drain", "sync", "clear", "detach", "release", "reacquire"});
        CHECK_FALSE(life.is_active());
        CHECK(life.stats().yield_count == 2);
        CHECK(life.stats().last_yield_ms >= 0.0);
        CHECK(life.stats().max_yield_ms >= life.stats().last_yield_ms);

        order.clear();
        CHECK_FALSE(life.yield(
            [&] { order.push_back("drain"); },
            [&] { order.push_back("sync"); },
            [&] { order.push_back("clear"); },
            [&] { order.push_back("detach"); },
            [&] { order.push_back("release"); },
            [&] { order.push_back("reacquire"); }));
        CHECK(order.empty());
        CHECK(life.stats().yield_count == 2);

        // A throwing callback (e.g. reacquire_prefill_scratch allocation failure) still deactivates the lifecycle.
        CHECK(life.activate(40, 2048));
        const std::uint64_t yield_before_throw = life.stats().yield_count;
        CHECK_THROWS_AS(
            life.yield(
                [] {}, [] {}, [] {}, [] {}, [] {}, [] { throw std::runtime_error("injected reacquire failure"); }),
            std::runtime_error);
        CHECK_FALSE(life.is_active());
        CHECK(life.stats().yield_count == yield_before_throw + 1);
        CHECK(life.stats().active_loaned_slots == 0u);
        CHECK(life.activate(40, 2048));
    }

    TEST_CASE("VramLoanManager no-op guards, corrupt lease errors and idle yield") {
        LoanedTableFixture fx;
        RecordingPolicy policy;
        int releases = 0;
        int reacquires = 0;
        auto make_lease = [&](std::size_t tail, int world = 1) {
            std::vector<model::PrefillTailSpan> spans;
            spans.reserve(static_cast<std::size_t>(world));
            for (int r = 0; r < world; ++r) {
                spans.push_back(model::PrefillTailSpan{static_cast<int>(r), nullptr, tail});
            }
            return model::PrefillScratchLease(std::move(spans), {}, [&] { ++releases; }, [&] { ++reacquires; });
        };

        // Disabled manager is a clean no-op even with an otherwise unusable lease.
        {
            VramLoanConfig cfg{};
            cfg.enabled = false;
            cfg.min_loan_bytes_per_rank = 1;
            VramLoanManager manager(cfg);
            model::PrefillScratchLease lease = make_lease(1ULL << 40);
            lease.release_prefill_scratch();
            const int before_releases = releases;
            CHECK_FALSE(manager.acquire_for_decode(lease, fx.cache, policy));
            CHECK(lease.is_released());
            CHECK(releases == before_releases);
            CHECK_FALSE(manager.is_active());
            CHECK(manager.loaned_slots_total() == 0);
            CHECK(manager.stats().acquire_count == 0);
            CHECK(policy.calls.empty());
        }

        // Threshold guard returns false without releasing or changing stats.
        {
            releases = 0;
            reacquires = 0;
            VramLoanConfig cfg{};
            cfg.min_loan_bytes_per_rank = 1024;
            VramLoanManager manager(cfg);
            model::PrefillScratchLease lease = make_lease(1023);
            CHECK_FALSE(manager.acquire_for_decode(lease, fx.cache, policy));
            CHECK(lease.is_owned());
            CHECK(releases == 0);
            CHECK(reacquires == 0);
            CHECK_FALSE(manager.is_active());
            CHECK(manager.stats().acquire_count == 0);
            CHECK(policy.calls.empty());
        }

        // Mismatched rank count is invalid_argument.
        {
            VramLoanConfig cfg{};
            cfg.min_loan_bytes_per_rank = 1;
            VramLoanManager manager(cfg);
            model::PrefillScratchLease lease = make_lease(1ULL << 20, /*world=*/2);
            CHECK_THROWS_AS(manager.acquire_for_decode(lease, fx.cache, policy), std::invalid_argument);
            CHECK(lease.is_owned());
            CHECK_FALSE(manager.is_active());
        }

        // A lease already Released at entry is corrupt state -> logic_error.
        {
            VramLoanConfig cfg{};
            cfg.min_loan_bytes_per_rank = 1;
            VramLoanManager manager(cfg);
            model::PrefillScratchLease lease = make_lease(1ULL << 20);
            lease.release_prefill_scratch();
            CHECK_THROWS_AS(manager.acquire_for_decode(lease, fx.cache, policy), std::logic_error);
            CHECK_FALSE(manager.is_active());
            CHECK(manager.stats().acquire_count == 0);
        }

        // Null tail device on a Released-eligible lease is invalid_argument (no release happened).
        {
            releases = 0;
            reacquires = 0;
            VramLoanConfig cfg{};
            cfg.min_loan_bytes_per_rank = 1;
            VramLoanManager manager(cfg);
            model::PrefillScratchLease lease = make_lease(1ULL << 20);
            CHECK_THROWS_AS(manager.acquire_for_decode(lease, fx.cache, policy), std::invalid_argument);
            CHECK(lease.is_owned());
            CHECK(releases == 0);
            CHECK(reacquires == 0);
            CHECK_FALSE(manager.is_active());
        }

        // Inactive yield is a pure no-op.
        {
            releases = 0;
            reacquires = 0;
            VramLoanConfig cfg{};
            cfg.min_loan_bytes_per_rank = 1;
            VramLoanManager manager(cfg);
            model::PrefillScratchLease lease = make_lease(1ULL << 20);
            policy.calls.clear();
            manager.yield_before_prefill(lease, fx.cache, policy);
            CHECK(lease.is_owned());
            CHECK(releases == 0);
            CHECK(reacquires == 0);
            CHECK(policy.calls.empty());
            CHECK(manager.stats().yield_count == 0);
            CHECK(manager.stats().last_yield_ms == 0.0);
        }
    }

    TEST_CASE("HysteresisPolicy uses 1.35/1.5 loaned thresholds and protects pins and permanent homes") {
        {
            UsageProfile profile = profile_file({50, 10, 0, 0, 0, 0, 0, 0}, 1, 8, 1);
            Budgets budgets{.layers = 1, .experts = 8, .picks = 1};
            budgets.cards.push_back({30, std::vector<std::uint64_t>{10}});
            StrataConfig strata{};
            strata.heat_scale = 60.0;
            HysteresisPolicy policy(strata, TieredConfig{}, HysteresisConfig{});
            const Placement initial = policy.initial(budgets, profile);
            REQUIRE(initial.cards.size() == 1);
            REQUIRE(initial.cards[0].loads.size() == 2);
            const std::vector<Result> load_results = done_loads(initial);
            const Decisions settled = policy.tick({Phase::decode, 1, load_results, {}});
            CHECK(settled.promote.empty());

            const std::vector<std::vector<std::int32_t>> capacity{{1}};
            policy.set_loaned_capacity(capacity, 1.35f, 1.5f);
            // Heat 1 fails the loaned bar 1.5; heat 2 passes only under the softer loaned threshold.
            policy.observe(decode_step(0, 2, 1).view());
            CHECK(policy.tick({Phase::decode, 1, {}, {}}).promote.empty());
            policy.observe(decode_step(0, 2, 1).view());
            Decisions d = policy.tick({Phase::decode, 1, {}, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].expert == 2);
            CHECK(d.promote[0].replaces == -1);
            CHECK(d.promote[0].loaned);
            // Feed the promotion Result back so the layer's pending flag clears; otherwise the next tick would
            // return empty because of the pending Promotion rather than the permanent-hot exclusion.
            const std::vector<Result> loaned_done{Result{d.promote[0].id, Result::Status::done, 0, 0.0f, 0.0f, 0.0f}};
            CHECK(policy.tick({Phase::decode, 1, loaned_done, {}}).promote.empty());

            // Permanent Hot Expert (already in the permanent Expert Cache) is never a loaned target.
            policy.observe(decode_step(0, 0, 50).view());
            CHECK(policy.tick({Phase::decode, 1, {}, {}}).promote.empty());
        }

        {
            REQUIRE(amiom::placement::is_v41_massive_expert(40, 384, 0, 79));
            constexpr std::uint64_t kSlotBytes = 18'800'640;
            std::vector<std::uint64_t> counts(std::size_t{40} * 384, 0);
            for (std::uint16_t l = 0; l < 40; ++l) {
                counts[static_cast<std::size_t>(l) * 384] = 1000;
            }
            UsageProfile profile = profile_file(std::move(counts), 40, 384, 1);
            Budgets budgets{.layers = 40, .experts = 384, .picks = 1};
            budgets.cards.push_back({std::uint64_t{40} * 2 * kSlotBytes, std::vector<std::uint64_t>(40, kSlotBytes)});
            HysteresisPolicy policy(StrataConfig{}, TieredConfig{}, HysteresisConfig{});
            const Placement initial = policy.initial(budgets, profile);
            REQUIRE(initial.cards.size() == 1);
            REQUIRE(initial.cards[0].loads.size() == 40);
            for (const Promotion& load : initial.cards[0].loads) {
                CHECK(load.expert == 0);  // expert 79 (the layer-0 pin) is not initially hot
            }
            const Decisions settled = policy.tick({Phase::decode, 1, done_loads(initial), {}});
            CHECK(settled.promote.empty());
            std::vector<std::vector<std::int32_t>> capacity(1, std::vector<std::int32_t>(40, 0));
            capacity[0][0] = 1;
            policy.set_loaned_capacity(capacity, 1.35f, 1.5f);
            // A massive pin with high heat never enters a loaned slot (the pin guard, not hot, rejects it).
            policy.observe(decode_step(0, 79, 20).view());
            CHECK(policy.tick({Phase::decode, 1, {}, {}}).promote.empty());
            // The same heat on a non-pinned expert does promote into the free loaned slot, proving the pin was
            // the only reason expert 79 was excluded.
            policy.observe(decode_step(0, 80, 20).view());
            const Decisions d = policy.tick({Phase::decode, 1, {}, {}});
            REQUIRE(d.promote.size() == 1);
            CHECK(d.promote[0].expert == 80);
            CHECK(d.promote[0].replaces == -1);
            CHECK(d.promote[0].loaned);
        }
    }
}

TEST_SUITE("device") {
    TEST_CASE("device_vram_loan integrates GraphRunner prefill-scratch lease with loaned ExpertCache capacity") {
        REQUIRE(Device::device_count() >= 1);
        Device dev(0);

        using amiom::test::models::make_synthetic_40l_weights;
        const model::BackboneWeights bw = make_synthetic_40l_weights(dev);
        const auto args = bw.args;
        const auto I = static_cast<std::size_t>(args.moe_inter_dim);
        const auto D = static_cast<std::size_t>(args.dim);
        const auto V = static_cast<std::size_t>(args.vocab_size);
        constexpr int kLayers = 40;
        constexpr int kExperts = 4;

        const std::array<Shape, 3> exp_shapes{Shape{I, D}, Shape{I, D}, Shape{D, I}};
        const std::array<DataType, 3> dtypes{DataType::MXFP4, DataType::MXFP4, DataType::MXFP4};
        const std::array<std::size_t, 3> slices{
            byte_size(dtypes[0], exp_shapes[0]),
            byte_size(dtypes[1], exp_shapes[1]),
            byte_size(dtypes[2], exp_shapes[2])};
        const std::size_t expert_bytes = slices[0] + slices[1] + slices[2];
        const std::size_t slot_bytes = ((expert_bytes + 4095u) / 4096u) * 4096u;
        const model::LayerExpertFormat fmt{dtypes, slices};

        model::Backbone backbone(bw, 256);
        model::KvCache kv(
            bw.args,
            {&dev},
            model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 256,
                .chunk_tokens = 64,
                .mode = model::KvMode::CompactFp4Fp8});
        model::BaselineColdExpertHook cold_hook(
            nullptr,
            bw.expert_slots,
            bw.args,
            &dev,
            model::BaselineColdExpertConfig{.staging_slots = 2, .max_rows = 64});
        model::GraphRunner runner(
            backbone,
            kv,
            model::GraphBucketConfig{
                .decode_buckets = {1, 4},
                .prefill_buckets = {16, 256},
                .enable_graphs = true,
                .poison_pad_rows = true,
                .indexer_tile_rows = 4});
        model::PrefillScratchLease& lease = runner.prefill_scratch_lease();
        REQUIRE(lease.is_owned());
        REQUIRE(lease.tail_span(0).device == &dev);
        REQUIRE_MESSAGE(
            lease.tail_bytes(0) >= static_cast<std::size_t>(kLayers) * expert_bytes,
            "tail_bytes=" << lease.tail_bytes(0) << " required=" << static_cast<std::size_t>(kLayers) * expert_bytes);

        // ExpertCache table: 40 layers x 4 experts, two permanent slots per layer (one spare like the policy).
        model::ExpertSlotTable ec_table;
        ec_table.world_size = 1;
        ec_table.num_layers = kLayers;
        ec_table.num_experts = kExperts;
        ec_table.layer_formats.assign(kLayers, fmt);
        ec_table.map.assign(
            static_cast<std::size_t>(kLayers) * static_cast<std::size_t>(kExperts), model::ExpertSlot{-1, -1});
        ec_table.pools.resize(1);
        ec_table.pools[0].resize(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            auto& pool = ec_table.pools[0][static_cast<std::size_t>(l)];
            pool.w1 = create_device_tensor(Shape{2, exp_shapes[0][0], exp_shapes[0][1]}, dtypes[0], dev);
            pool.w3 = create_device_tensor(Shape{2, exp_shapes[1][0], exp_shapes[1][1]}, dtypes[1], dev);
            pool.w2 = create_device_tensor(Shape{2, exp_shapes[2][0], exp_shapes[2][1]}, dtypes[2], dev);
            pool.expert_ids.assign(2, -1);
        }
        std::vector<const std::byte*> permanent_ptrs;
        permanent_ptrs.reserve(static_cast<std::size_t>(kLayers) * 3u);
        for (int l = 0; l < kLayers; ++l) {
            const auto& pool = ec_table.pools[0][static_cast<std::size_t>(l)];
            permanent_ptrs.push_back(pool.w1.data());
            permanent_ptrs.push_back(pool.w3.data());
            permanent_ptrs.push_back(pool.w2.data());
        }

        // HostCache records and synchronous pattern reads (register_with_hip = true).
        const auto pattern_byte = [](std::uint64_t idx, std::uint64_t rel) {
            return static_cast<std::uint8_t>(((rel * 29u) + (idx * 131u) + 17u) & 0xFFu);
        };
        const auto fill_pattern = [&](std::uint64_t idx, std::uint64_t rel, std::span<std::byte> dst) {
            for (std::size_t i = 0; i < dst.size(); ++i) {
                dst[i] = static_cast<std::byte>(pattern_byte(idx, rel + i));
            }
        };
        class DeviceHostReads final : public hostcache::HostReads {
        public:
            DeviceHostReads(
                std::uint64_t stride, std::function<void(std::uint64_t, std::uint64_t, std::span<std::byte>)> fill) :
                fill_(std::move(fill)), stride_(stride) {}
            reader::Ticket submit(reader::ReadRequest req) override {
                const reader::Ticket t = next_++;
                const std::uint64_t idx = req.range.offset / stride_;
                const std::uint64_t rel = req.range.offset % stride_;
                if (fill_) {
                    fill_(idx, rel, req.dst);
                }
                if (req.done) {
                    req.done(reader::ReadResult{t, reader::ReadResult::Status::done, req.dst.size(), 0.0, 0.1, false});
                }
                return t;
            }
            void raise(reader::Ticket, reader::Priority) override {}
            bool cancel(reader::Ticket) override { return false; }
            int lanes(reader::Pack) const override { return 1; }

        private:
            std::function<void(std::uint64_t, std::uint64_t, std::span<std::byte>)> fill_;
            std::uint64_t stride_;
            std::atomic<reader::Ticket> next_{1};
        };
        DeviceHostReads reads(slot_bytes, fill_pattern);

        std::vector<std::array<FileRange, 3>> records(static_cast<std::size_t>(kLayers) * kExperts);
        const std::uint32_t fid = reader::file_id(reader::Pack::coded, 0);
        for (std::size_t idx = 0; idx < records.size(); ++idx) {
            const std::uint64_t base = idx * slot_bytes;
            records[idx] = {
                FileRange{fid, base, slices[0]},
                FileRange{fid, base + slices[0], slices[1]},
                FileRange{fid, base + slices[0] + slices[1], slices[2]},
            };
        }

        constexpr std::uint32_t kHostSlots = 44;
        constexpr std::uint32_t kHostFloor = 1;
        placement::HostBudget host_budget{};
        host_budget.copies_feed_promotions = true;
        host_budget.classes = {placement::HostClass{slot_bytes, kHostSlots, kHostFloor}};
        host_budget.bytes = std::uint64_t{kHostSlots} * slot_bytes;
        host_budget.record_class.assign(static_cast<std::size_t>(kLayers) * kExperts, 0);

        hostcache::HostCacheConfig hcfg{};
        hcfg.layers = kLayers;
        hcfg.experts = kExperts;
        hcfg.register_with_hip = true;
        hcfg.touch_threads = 1;
        hostcache::HostCache host_cache(host_budget, records, reads, hcfg);

        std::vector<std::uint64_t> counts(static_cast<std::size_t>(kLayers) * kExperts, 0);
        for (int l = 0; l < kLayers; ++l) {
            counts[static_cast<std::size_t>(l) * kExperts] = 50;
        }
        const UsageProfile profile = profile_file(std::move(counts), kLayers, kExperts, 1);

        Budgets budgets{.layers = kLayers, .experts = kExperts, .picks = 1};
        budgets.cards.push_back(
            {static_cast<std::uint64_t>(kLayers) * 2 * slot_bytes, std::vector<std::uint64_t>(kLayers, slot_bytes)});
        budgets.host = host_budget;

        HysteresisPolicy hyst(StrataConfig{}, TieredConfig{}, HysteresisConfig{});
        RecordingPolicy policy(&hyst);
        const Placement initial = policy.initial(budgets, profile);
        REQUIRE(initial.cards.size() == 1);
        REQUIRE(initial.cards[0].loads.size() == static_cast<std::size_t>(kLayers));
        REQUIRE_FALSE(initial.host_loads.empty());
        std::vector<Result> host_load_results;
        {
            placement::Decisions hd{};
            hd.prefetch = initial.host_loads;
            host_cache.apply(hd);
            host_load_results = host_cache.commit_loads();
            REQUIRE(host_load_results.size() == initial.host_loads.size());
            for (const auto& r : host_load_results) {
                REQUIRE(r.status == Result::Status::done);
            }
        }

        class HookedDeviceSlotWriter final : public SlotWriter {
        public:
            void set_inner(std::unique_ptr<detail::DeviceSlotWriter> inner) { inner_ = std::move(inner); }
            void wait_free(int r, int l, std::int32_t s) override { inner_->wait_free(r, l, s); }
            void write_h2d(
                int r, int l, int m, std::int32_t s, std::size_t off, std::span<const std::byte> src) override {
                inner_->write_h2d(r, l, m, s, off, src);
            }
            void read_d2h(int r, int l, int m, std::int32_t s, std::size_t off, std::span<std::byte> dst) override {
                inner_->read_d2h(r, l, m, s, off, dst);
            }
            void record_ready(int r, std::uint32_t id) override { inner_->record_ready(r, id); }
            bool is_ready(int r, std::uint32_t id) override {
                if (fail_is_ready_forever.load(std::memory_order_acquire) ||
                    throw_is_ready_once.exchange(false, std::memory_order_acq_rel)) {
                    throw std::runtime_error("injected is_ready failure");
                }
                return inner_->is_ready(r, id);
            }
            void record_free(int r, int l, std::int32_t s) override { inner_->record_free(r, l, s); }
            void wait_free_loaned(int r, int l, std::int32_t s) override {
                wait_free_loaned_calls.fetch_add(1, std::memory_order_acq_rel);
                wait_free_loaned_slot.store(s, std::memory_order_release);
                inner_->wait_free_loaned(r, l, s);
            }
            void write_h2d_loaned(
                int r, int l, int m, std::int32_t s, std::size_t off, std::span<const std::byte> src) override {
                h2d_started.store(true, std::memory_order_release);
                inner_->write_h2d_loaned(r, l, m, s, off, src);
                if (delay_next_loaned_write.exchange(false, std::memory_order_acq_rel)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
            }
            void record_free_loaned(int r, int l, std::int32_t s) override {
                record_free_loaned_calls.fetch_add(1, std::memory_order_acq_rel);
                record_free_loaned_slot.store(s, std::memory_order_release);
                inner_->record_free_loaned(r, l, s);
            }
            void mark_compute_step_complete(int r) override { inner_->mark_compute_step_complete(r); }
            void wait_ready_on_compute(int r, std::uint32_t id) override { inner_->wait_ready_on_compute(r, id); }
            void wait_ready_on_compute_all(int r) override { inner_->wait_ready_on_compute_all(r); }
            void drop_ready(int r, std::uint32_t id) override { inner_->drop_ready(r, id); }
            void finish() override { inner_->finish(); }

            std::atomic<bool> h2d_started{false};
            std::atomic<bool> delay_next_loaned_write{false};
            std::atomic<bool> fail_is_ready_forever{false};
            std::atomic<bool> throw_is_ready_once{false};
            std::atomic<int> record_free_loaned_calls{0};
            std::atomic<int> wait_free_loaned_calls{0};
            std::atomic<std::int32_t> record_free_loaned_slot{-1};
            std::atomic<std::int32_t> wait_free_loaned_slot{-1};

        private:
            std::unique_ptr<detail::DeviceSlotWriter> inner_;
        };

        HookedDeviceSlotWriter writer;
        PromotionPacingGate gate;
        ExpertCacheConfig ecfg{};
        ecfg.promotion_chunk_bytes = std::size_t{16} * 1024;
        ecfg.enable_d2h_demotion = true;
        ecfg.copies_feed_promotions = true;
        ExpertCache cache(ec_table, writer, &host_cache, nullptr, gate, ecfg);
        writer.set_inner(
            std::make_unique<detail::DeviceSlotWriter>(std::vector<Device*>{&dev}, ec_table, &cache.loaned_pool()));

        cache.start_initial_load(
            std::span<const placement::CardPlacement>(initial.cards.data(), initial.cards.size()),
            [](const InitialLoadReport&) {});
        cache.wait_initial_load();
        auto init_results = cache.commit();
        REQUIRE(init_results.size() == static_cast<std::size_t>(kLayers));
        for (const auto& r : init_results) {
            REQUIRE(r.status == Result::Status::done);
        }
        {
            std::vector<Result> results = host_load_results;
            results.insert(results.end(), init_results.begin(), init_results.end());
            const Decisions settled = policy.tick({Phase::decode, 1, results, {}});
            host_cache.apply(settled);
        }
        cache.mark_compute_step_complete(0);

        // Fixed inputs for baseline (VramLoanConfig{.enabled = false}) and enabled passes.
        // A 48-token prompt splits at 16-row restore points so each executed Chunk Step stays on the
        // skinny GEMM path (M <= 16), avoiding the first hipBLASLt Tensile unpack write in this case.
        const std::array<std::int64_t, 3> restore_points{16, 32, 48};
        std::vector<std::int32_t> pf_tokens(48);
        for (std::size_t i = 0; i < pf_tokens.size(); ++i) {
            pf_tokens[i] = static_cast<std::int32_t>((i * 17u + 5u) % V);
        }
        Tensor logits = zeros(Shape{1u, V}, DataType::BF16, dev);
        std::vector<std::int32_t> argmax;
        auto run_prefill =
            [&](std::uint64_t base_id, std::vector<std::uint16_t>& out, std::vector<std::int32_t>& out_arg) {
                argmax.clear();
                runner.run_prefill(
                    kv,
                    nullptr,
                    cold_hook,
                    nullptr,
                    0,
                    model::PrefillInputs{
                        .step_id_base = base_id,
                        .token_ids = pf_tokens,
                        .start_pos = 0,
                        .chunk_tokens = 48,
                        .full_from_positions = restore_points,
                    },
                    model::HeadOutputs{
                        .logit_start_row = model::kLogitStartFromTail,
                        .logit_row_count = 1u,
                        .argmax_ids_host = &argmax,
                        .logits_rank0 = &logits,
                        .compute_argmax = true,
                    },
                    model::CedConfig{.enable_ced = false, .dspark_tap_rows = 0});
                dev.compute_stream().synchronize();
                out = logits.to_vector<std::uint16_t>();
                out_arg = argmax;
            };
        auto run_decode = [&](std::uint64_t step_id,
                              std::int32_t token,
                              std::int64_t pos,
                              std::vector<std::uint16_t>& out,
                              std::vector<std::int32_t>& out_arg) {
            argmax.clear();
            const std::array<std::int32_t, 1> toks{token};
            runner.run_step(
                kv,
                nullptr,
                cold_hook,
                model::StepInputs{
                    .step_id = step_id,
                    .bucket_rows = 0,
                    .token_ids = toks,
                    .start_pos = pos,
                    .update_kv_reach = true,
                },
                model::HeadOutputs{
                    .logit_start_row = 0u,
                    .logit_row_count = 1u,
                    .argmax_ids_host = &argmax,
                    .logits_rank0 = &logits,
                    .compute_argmax = true,
                });
            dev.compute_stream().synchronize();
            out = logits.to_vector<std::uint16_t>();
            out_arg = argmax;
        };

        const VramLoanConfig disabled_cfg{.enabled = false};
        VramLoanManager disabled_manager(disabled_cfg);
        std::vector<std::uint16_t> base_pf_a, base_pf_b, base_d0, base_d1;
        std::vector<std::int32_t> base_pf_a_arg, base_pf_b_arg, base_d0_arg, base_d1_arg;
        kv.reset_session(0);
        run_prefill(1, base_pf_a, base_pf_a_arg);
        const std::size_t disabled_calls = policy.calls.size();
        CHECK_FALSE(disabled_manager.acquire_for_decode(lease, cache, policy));
        CHECK(policy.calls.size() == disabled_calls);
        run_decode(10, 53, 48, base_d0, base_d0_arg);
        run_decode(11, 59, 49, base_d1, base_d1_arg);
        disabled_manager.yield_before_prefill(lease, cache, policy);
        CHECK(policy.calls.size() == disabled_calls);
        kv.reset_session(0);
        run_prefill(2, base_pf_b, base_pf_b_arg);

        const std::size_t decode_graphs_before = runner.decode_graph_count();
        const std::uint64_t decode_caps_before = runner.stats().decode_graph_captures;
        REQUIRE(decode_graphs_before > 0u);
        const std::size_t alloc_owned = dev.allocated_bytes();
        const std::uint64_t releases_before_cycle = runner.stats().prefill_scratch_releases;
        const std::uint64_t reacquires_before_cycle = runner.stats().prefill_scratch_reacquires;

        // Rollback on an exception after release/allocate/attach: detach, free buffers, reacquire scratch.
        {
            RecordingPolicy failing(&hyst);
            failing.throw_on_set = true;
            VramLoanConfig cfg{};
            cfg.min_loan_bytes_per_rank = 1;
            VramLoanManager failing_manager(cfg);
            CHECK_THROWS_AS(failing_manager.acquire_for_decode(lease, cache, failing), std::runtime_error);
            CHECK_FALSE(failing_manager.is_active());
            CHECK(lease.is_owned());
            CHECK(runner.prefill_buffers() != nullptr);
            CHECK(cache.loaned_pool().slot_count(0, 0) == 0);
            CHECK(dev.allocated_bytes() == alloc_owned);
            CHECK(failing.calls.empty());
            CHECK(runner.stats().prefill_scratch_releases == releases_before_cycle + 1u);
            CHECK(runner.stats().prefill_scratch_reacquires == reacquires_before_cycle + 1u);
        }

        VramLoanConfig cfg{};
        cfg.min_loan_bytes_per_rank = 1;
        VramLoanManager manager(cfg);
        auto wait_commit = [&](std::size_t expected) {
            std::vector<Result> all;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            while (all.size() < expected && std::chrono::steady_clock::now() < deadline) {
                auto batch = cache.commit();
                all.insert(all.end(), batch.begin(), batch.end());
                if (all.size() < expected) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
            REQUIRE(all.size() == expected);
            return all;
        };

        for (int cycle = 0; cycle < 2; ++cycle) {
            kv.reset_session(0);
            std::vector<std::uint16_t> pf_out;
            std::vector<std::int32_t> arg_out;
            run_prefill(100u + static_cast<std::uint64_t>(cycle) * 10u, pf_out, arg_out);
            CHECK(pf_out == base_pf_a);
            CHECK(arg_out == base_pf_a_arg);
            std::vector<std::uint16_t> d0_out;
            run_decode(20, 53, 48, d0_out, arg_out);
            CHECK(d0_out == base_d0);
            CHECK(arg_out == base_d0_arg);

            const std::size_t before_calls = policy.calls.size();
            CHECK(manager.acquire_for_decode(lease, cache, policy));
            CHECK(manager.is_active());
            CHECK(lease.is_released());
            CHECK(manager.loaned_slots_total() > 0u);
            REQUIRE(policy.calls.size() == before_calls + 1u);
            const auto& cap_call = policy.calls.back();
            CHECK(cap_call.hysteresis == doctest::Approx(1.35f));
            CHECK(cap_call.min_gain == doctest::Approx(1.5f));
            REQUIRE(cap_call.slots.size() == 1u);
            REQUIRE(cap_call.slots[0].size() == static_cast<std::size_t>(kLayers));
            const std::int32_t e_loaned = cap_call.slots[0][0];
            REQUIRE(e_loaned > 0);
            for (int l = 0; l < kLayers; ++l) {
                CHECK(cap_call.slots[0][static_cast<std::size_t>(l)] == e_loaned);
            }
            CHECK(manager.loaned_slots_total() == static_cast<std::size_t>(e_loaned) * kLayers);
            CHECK(runner.prefill_buffers() == nullptr);
            CHECK(runner.prefill_graph_count() == 0u);
            CHECK(runner.decode_graph_count() == decode_graphs_before);
            CHECK(runner.stats().decode_graph_captures == decode_caps_before);
            // Active acquire is idempotent and does not re-advertise capacity.
            CHECK(manager.acquire_for_decode(lease, cache, policy));
            CHECK(policy.calls.size() == before_calls + 1u);

            // Decode replay while active: 0 recaptures.
            std::vector<std::uint16_t> d1_out;
            run_decode(21, 59, 49, d1_out, arg_out);
            CHECK(d1_out == base_d1);
            CHECK(arg_out == base_d1_arg);
            CHECK(runner.decode_graph_count() == decode_graphs_before);
            CHECK(runner.stats().decode_graph_captures == decode_caps_before);

            const std::uint64_t done_before = cache.stats().done;
            const std::uint64_t h2d_before = cache.stats().h2d_promotion_bytes;
            const std::uint64_t cancelled_before = cache.stats().cancelled;
            const int32_t target_expert = (cycle == 0) ? 1 : 2;
            policy.observe(decode_step(0, static_cast<Expert>(target_expert), 2).view());
            const Decisions promote_decision = policy.tick({Phase::decode, 1, {}, {}});
            REQUIRE(promote_decision.promote.size() == 1u);
            CHECK(promote_decision.promote[0].loaned);
            CHECK(promote_decision.promote[0].expert == target_expert);
            CHECK(promote_decision.promote[0].replaces == -1);
            if (cycle == 1) {
                writer.h2d_started.store(false, std::memory_order_release);
                writer.delay_next_loaned_write.store(true, std::memory_order_release);
            }
            cache.apply(promote_decision);

            if (cycle == 0) {
                const auto res = wait_commit(1);
                REQUIRE(res[0].id == promote_decision.promote[0].id);
                CHECK(res[0].status == Result::Status::done);
                const Decisions settled = policy.tick({Phase::decode, 1, res, {}});
                CHECK(settled.promote.empty());
                CHECK(cache.stats().done == done_before + 1u);
                CHECK(cache.stats().h2d_promotion_bytes == h2d_before + expert_bytes);
                CHECK(cache.stats().ssd_promotion_bytes == 0u);
                CHECK(cache.stats().d2h_demotion_bytes == 0u);
                const auto loaned = cache.loaned_pool().lookup(0, target_expert);
                REQUIRE(loaned.has_value());
                CHECK(loaned->rank == 0);
                CHECK(cache.slot(0, target_expert).rank == -1);
                const auto hc = host_cache.find(0, target_expert);
                REQUIRE(hc.has_value());
                CHECK(host_cache.state(*hc) == hostcache::HostCache::State::resident);
                CHECK((host_cache.flags(*hc) & hostcache::HostCache::Flag::duplicate) != 0);
                std::vector<std::byte> got(expert_bytes, std::byte{0});
                std::vector<std::byte> part(slices[0]);
                copy_to_host(dev.compute_stream(), loaned->w1, 0, part, true);
                std::copy(part.begin(), part.end(), got.begin());
                part.resize(slices[1]);
                copy_to_host(dev.compute_stream(), loaned->w3, 0, part, true);
                std::copy(part.begin(), part.end(), got.begin() + static_cast<std::ptrdiff_t>(slices[0]));
                part.resize(slices[2]);
                copy_to_host(dev.compute_stream(), loaned->w2, 0, part, true);
                std::copy(part.begin(), part.end(), got.begin() + static_cast<std::ptrdiff_t>(slices[0] + slices[1]));
                dev.compute_stream().synchronize();
                for (std::size_t i = 0; i < expert_bytes; ++i) {
                    REQUIRE(
                        static_cast<std::uint8_t>(got[i]) ==
                        pattern_byte(static_cast<std::uint64_t>(target_expert), i));
                }
            } else {
                // Wait until the in-flight loaned worker wrote its first chunk, then yield (drain + stream sync).
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                while (!writer.h2d_started.load(std::memory_order_acquire) &&
                       std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                REQUIRE(writer.h2d_started.load(std::memory_order_acquire));
            }

            manager.yield_before_prefill(lease, cache, policy);
            CHECK_FALSE(manager.is_active());
            CHECK(manager.loaned_slots_total() == 0u);
            CHECK(lease.is_owned());
            CHECK(runner.prefill_buffers() != nullptr);
            CHECK(runner.prefill_graph_count() == 0u);
            CHECK(runner.decode_graph_count() == decode_graphs_before);
            CHECK(runner.stats().decode_graph_captures == decode_caps_before);
            REQUIRE(policy.calls.size() == before_calls + 2u);
            const auto& clear_call = policy.calls.back();
            CHECK(clear_call.slots.empty());
            CHECK(clear_call.hysteresis == doctest::Approx(1.35f));
            CHECK(clear_call.min_gain == doctest::Approx(1.5f));
            for (int l = 0; l < kLayers; ++l) {
                CHECK(cache.loaned_pool().slot_count(0, l) == 0);
            }
            CHECK_FALSE(cache.loaned_pool().lookup(0, target_expert).has_value());
            CHECK(dev.allocated_bytes() == alloc_owned);
            CHECK(cache.stats().ssd_promotion_bytes == 0u);
            CHECK(cache.stats().d2h_demotion_bytes == 0u);
            CHECK(manager.stats().acquire_count == static_cast<std::uint64_t>(cycle + 1));
            CHECK(manager.stats().yield_count == static_cast<std::uint64_t>(cycle + 1));
            CHECK(manager.stats().peak_loaned_slots > 0u);
            CHECK(manager.stats().peak_loaned_bytes > 0u);

            if (cycle == 0) {
                const Decisions after_yield = policy.tick({Phase::decode, 1, {}, {}});
                CHECK(after_yield.evict == std::vector<Eviction>{{0, 1, 0}});
                cache.apply(after_yield);
                CHECK(cache.commit().empty());
                CHECK(cache.slot(0, 0).rank == 0);
            } else {
                const auto cancel_res = cache.commit();
                REQUIRE(cancel_res.size() == 1u);
                CHECK(cancel_res[0].id == promote_decision.promote[0].id);
                CHECK(cancel_res[0].status == Result::Status::cancelled);
                const Decisions after = policy.tick({Phase::decode, 1, cancel_res, {}});
                CHECK(after.promote.empty());
                CHECK(cache.stats().cancelled == cancelled_before + 1u);
            }

            // Reacquired prefill scratch serves a long Chunk Step cleanly with bit-identical output.
            kv.reset_session(0);
            std::vector<std::uint16_t> post_pf;
            run_prefill(300u + static_cast<std::uint64_t>(cycle) * 10u, post_pf, arg_out);
            CHECK(post_pf == base_pf_b);
            CHECK(arg_out == base_pf_b_arg);
            CHECK(runner.prefill_graph_count() > 0u);
            CHECK(dev.allocated_bytes() == alloc_owned);
            CHECK(runner.decode_graph_count() == decode_graphs_before);
            CHECK(runner.stats().decode_graph_captures == decode_caps_before);

            // Permanent RankLayerPool pointers never changed.
            std::size_t p = 0;
            for (int l = 0; l < kLayers; ++l) {
                const auto& pool = ec_table.pools[0][static_cast<std::size_t>(l)];
                CHECK(pool.w1.data() == permanent_ptrs[p++]);
                CHECK(pool.w3.data() == permanent_ptrs[p++]);
                CHECK(pool.w2.data() == permanent_ptrs[p++]);
            }
        }

        CHECK(manager.stats().acquire_count == 2u);
        CHECK(manager.stats().yield_count == 2u);
        CHECK(manager.stats().active_loaned_slots == 0u);
        CHECK(manager.stats().last_yield_ms >= 0.0);
        CHECK(manager.stats().max_yield_ms >= manager.stats().last_yield_ms);
        CHECK(runner.stats().prefill_scratch_releases >= 3u);  // rollback + 2 yields
        CHECK(runner.stats().prefill_scratch_reacquires >= 3u);
        CHECK(cache.stats().ssd_promotion_bytes == 0u);
        CHECK(cache.stats().d2h_demotion_bytes == 0u);
        CHECK(runner.decode_graph_count() == decode_graphs_before);
        CHECK(runner.stats().decode_graph_captures == decode_caps_before);

        // Manager-level yield ordering and stream fencing, the retained Host-pin lifecycle, the loaned Event
        // fence on replacement, and exception-safe deactivation at the VramLoanManager seam.
        {
            const std::size_t order_tail =
                static_cast<std::size_t>(kLayers) * LoanedSlotPool::required_bytes(1, fmt, exp_shapes);
            constexpr std::size_t kSyncCopyBytes = std::size_t{64} * 1024u * 1024u;
            hostcache::ThpPoolConfig sync_pool_cfg{};
            sync_pool_cfg.bytes = kSyncCopyBytes;
            sync_pool_cfg.register_with_hip = true;
            sync_pool_cfg.touch_threads = 1;
            hostcache::ThpPinnedPool sync_src(sync_pool_cfg);
            REQUIRE(sync_src.hip_registered());
            Tensor sync_dst = zeros(Shape{kSyncCopyBytes / 2u}, DataType::BF16, dev);
            dev.compute_stream().synchronize();
            const std::size_t alloc_with_sync = dev.allocated_bytes();
            const std::span<const std::byte> sync_bytes(sync_src.data(), kSyncCopyBytes);

            bool release_called = false;
            bool reacquire_called = false;
            bool detached_at_reacquire = false;
            bool freed_at_reacquire = false;
            bool cleared_at_reacquire = false;
            std::size_t expected_calls_at_reacquire = 0u;
            RecordingPolicy ordered_policy;
            const std::vector<model::PrefillTailSpan> order_spans{{0, &dev, order_tail}};
            model::PrefillScratchLease order_lease(
                order_spans,
                {},
                [&] { release_called = true; },
                [&] {
                    reacquire_called = true;
                    bool detached = true;
                    for (int l = 0; l < kLayers; ++l) {
                        detached = detached && cache.loaned_pool().slot_count(0, l) == 0;
                    }
                    detached_at_reacquire = detached;
                    freed_at_reacquire = dev.allocated_bytes() == alloc_with_sync;
                    cleared_at_reacquire = ordered_policy.calls.size() == expected_calls_at_reacquire &&
                                           !ordered_policy.calls.empty() && ordered_policy.calls.back().slots.empty();
                });
            VramLoanConfig order_cfg{};
            order_cfg.min_loan_bytes_per_rank = 1;
            VramLoanManager ordered_manager(order_cfg);
            Event compute_done(dev, /*enable_timing=*/false);
            Event transfer_done(dev, /*enable_timing=*/false);
            bool check_transfer_only = false;
            bool cleared_saw_compute_done = false;
            bool cleared_saw_transfer_done = false;
            ordered_policy.on_set = [&](bool clearing) {
                if (!clearing) {
                    return;
                }
                if (check_transfer_only) {
                    cleared_saw_transfer_done = transfer_done.query();
                } else {
                    cleared_saw_compute_done = compute_done.query();
                }
            };
            for (int phase = 0; phase < 2; ++phase) {
                check_transfer_only = (phase == 1);
                cleared_saw_compute_done = false;
                cleared_saw_transfer_done = false;
                release_called = false;
                reacquire_called = false;
                detached_at_reacquire = false;
                freed_at_reacquire = false;
                cleared_at_reacquire = false;
                const std::size_t calls_before = ordered_policy.calls.size();
                REQUIRE(ordered_manager.acquire_for_decode(order_lease, cache, ordered_policy));
                REQUIRE(ordered_manager.is_active());
                REQUIRE(order_lease.is_released());
                REQUIRE(ordered_policy.calls.size() == calls_before + 1u);
                CHECK_FALSE(ordered_policy.calls.back().slots.empty());
                expected_calls_at_reacquire = calls_before + 2u;
                if (phase == 0) {
                    copy_to_device(dev.compute_stream(), sync_bytes, sync_dst, 0);
                    compute_done.record(dev.compute_stream());
                    transfer_done.record(dev.transfer_stream());
                } else {
                    copy_to_device(dev.transfer_stream(), sync_bytes, sync_dst, 0);
                    transfer_done.record(dev.transfer_stream());
                    compute_done.record(dev.compute_stream());
                }
                ordered_manager.yield_before_prefill(order_lease, cache, ordered_policy);
                CHECK_FALSE(ordered_manager.is_active());
                CHECK(ordered_manager.loaned_slots_total() == 0u);
                CHECK(order_lease.is_owned());
                CHECK(release_called);
                CHECK(reacquire_called);
                CHECK(detached_at_reacquire);
                CHECK(freed_at_reacquire);
                CHECK(cleared_at_reacquire);
                if (phase == 0) {
                    CHECK(cleared_saw_compute_done);
                } else {
                    CHECK(cleared_saw_transfer_done);
                }
                CHECK(ordered_policy.calls.size() == calls_before + 2u);
                CHECK(ordered_policy.calls.back().slots.empty());
                CHECK(dev.allocated_bytes() == alloc_with_sync);
            }

            // Loaned replacement exercises DeviceSlotWriter::record_free_loaned/wait_free_loaned on real Events:
            // the transfer stream waits for the compute-stream event recorded when the old slot was freed.
            ordered_policy.on_set = nullptr;
            const std::size_t calls_before_fence = ordered_policy.calls.size();
            REQUIRE(ordered_manager.acquire_for_decode(order_lease, cache, ordered_policy));
            REQUIRE(ordered_policy.calls.size() == calls_before_fence + 1u);
            {
                Decisions d{};
                d.promote.push_back(placement::Promotion{90, 0, 1, -1, /*card=*/0, false, /*loaned=*/true});
                cache.apply(d);
                const auto res = wait_commit(1);
                REQUIRE(res.size() == 1);
                CHECK(res[0].id == 90);
                CHECK(res[0].status == Result::Status::done);
            }
            REQUIRE(cache.loaned_pool().lookup(0, 1).has_value());
            const auto hc1_before = host_cache.find(0, 1);
            REQUIRE(hc1_before.has_value());
            CHECK((host_cache.flags(*hc1_before) & hostcache::HostCache::Flag::pinned) != 0);
            // Reset the fence counters after the first write, then delay compute so the replacement's wait is visible.
            writer.record_free_loaned_calls.store(0);
            writer.wait_free_loaned_calls.store(0);
            writer.record_free_loaned_slot.store(-1);
            writer.wait_free_loaned_slot.store(-1);
            copy_to_device(dev.compute_stream(), sync_bytes, sync_dst, 0);
            Event slow_done(dev, /*enable_timing=*/false);
            slow_done.record(dev.compute_stream());
            {
                Decisions d{};
                d.promote.push_back(placement::Promotion{91, 0, 2, /*replaces=*/1, /*card=*/0, false, /*loaned=*/true});
                cache.apply(d);
                std::vector<Result> fence_res;
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
                while (fence_res.empty() && std::chrono::steady_clock::now() < deadline) {
                    auto batch = cache.commit();
                    fence_res.insert(fence_res.end(), batch.begin(), batch.end());
                    if (fence_res.empty()) {
                        std::this_thread::yield();
                    }
                }
                REQUIRE(fence_res.size() == 1u);
                CHECK(fence_res[0].id == 91);
                CHECK(fence_res[0].status == Result::Status::done);
                CHECK(slow_done.query());
            }
            slow_done.synchronize();
            CHECK(writer.record_free_loaned_calls.load() == 1);
            CHECK(writer.wait_free_loaned_calls.load() == 1);
            CHECK(writer.record_free_loaned_slot.load() == 0);
            CHECK(writer.wait_free_loaned_slot.load() == 0);
            {
                // Scope the lookup (and its Tensor views) so the loaned backing buffer is not retained past yield.
                const auto loaned2 = cache.loaned_pool().lookup(0, 2);
                REQUIRE(loaned2.has_value());
                CHECK(loaned2->slot == 0);
            }
            const auto hc1_after = host_cache.find(0, 1);
            REQUIRE(hc1_after.has_value());
            CHECK((host_cache.flags(*hc1_after) & hostcache::HostCache::Flag::pinned) == 0);
            const auto hc2_before = host_cache.find(0, 2);
            REQUIRE(hc2_before.has_value());
            CHECK((host_cache.flags(*hc2_before) & hostcache::HostCache::Flag::pinned) != 0);
            ordered_manager.yield_before_prefill(order_lease, cache, ordered_policy);
            CHECK_FALSE(ordered_manager.is_active());
            CHECK(order_lease.is_owned());
            const auto hc2_after = host_cache.find(0, 2);
            REQUIRE(hc2_after.has_value());
            CHECK((host_cache.flags(*hc2_after) & hostcache::HostCache::Flag::pinned) == 0);
            CHECK((host_cache.flags(*hc2_after) & hostcache::HostCache::Flag::duplicate) == 0);
            for (int l = 0; l < kLayers; ++l) {
                CHECK(cache.loaned_pool().slot_count(0, l) == 0);
            }
            CHECK(dev.allocated_bytes() == alloc_with_sync);

            // A throwing reacquire leaves an inactive manager with the pool detached and loaned buffers freed.
            {
                bool fail_reacquire = true;
                bool throw_release = false;
                const std::vector<model::PrefillTailSpan> throw_spans{{0, &dev, order_tail}};
                model::PrefillScratchLease throwing_lease(
                    throw_spans,
                    {},
                    [&] { throw_release = true; },
                    [&] {
                        if (fail_reacquire) {
                            throw std::runtime_error("injected reacquire failure");
                        }
                    });
                RecordingPolicy throw_policy;
                VramLoanManager throw_manager(order_cfg);
                REQUIRE(throw_manager.acquire_for_decode(throwing_lease, cache, throw_policy));
                CHECK(throw_manager.is_active());
                CHECK(throw_release);
                CHECK_THROWS_AS(
                    throw_manager.yield_before_prefill(throwing_lease, cache, throw_policy), std::runtime_error);
                CHECK_FALSE(throw_manager.is_active());
                CHECK(throw_manager.loaned_slots_total() == 0u);
                CHECK(throw_manager.stats().yield_count == 1u);
                CHECK(throwing_lease.is_released());
                for (int l = 0; l < kLayers; ++l) {
                    CHECK(cache.loaned_pool().slot_count(0, l) == 0);
                }
                CHECK(dev.allocated_bytes() == alloc_with_sync);
                REQUIRE(throw_policy.calls.size() == 2u);
                CHECK(throw_policy.calls.back().slots.empty());
                fail_reacquire = false;
                throwing_lease.reacquire_prefill_scratch();
                CHECK(throwing_lease.is_owned());
                CHECK(throw_manager.acquire_for_decode(throwing_lease, cache, throw_policy));
                throw_manager.yield_before_prefill(throwing_lease, cache, throw_policy);
                CHECK_FALSE(throw_manager.is_active());
                CHECK(throwing_lease.is_owned());
                CHECK(dev.allocated_bytes() == alloc_with_sync);
            }

            // A pre-reacquire callback throw restores the lease and leaves an inactive, retryable manager; a
            // drain throw retries the drain before detaching/freeing, and a persistent drain failure keeps the
            // pool attached and buffers alive until the retry can drain it.
            {
                const std::vector<model::PrefillTailSpan> recover_spans{{0, &dev, order_tail}};
                bool recover_release = false;
                bool recover_reacquire = false;
                model::PrefillScratchLease recover_lease(
                    recover_spans, {}, [&] { recover_release = true; }, [&] { recover_reacquire = true; });
                RecordingPolicy recover_policy;
                VramLoanConfig recover_cfg{};
                recover_cfg.min_loan_bytes_per_rank = 1;
                VramLoanManager recover_manager(recover_cfg);

                // (a) clear_policy throws once before reacquire: cleanup retries the clear, detaches/frees, and
                // restores the lease to Owned, so acquire_for_decode/yield_before_prefill can retry.
                REQUIRE(recover_manager.acquire_for_decode(recover_lease, cache, recover_policy));
                CHECK(recover_release);
                CHECK(recover_lease.is_released());
                REQUIRE(recover_policy.calls.size() == 1u);
                CHECK_FALSE(recover_policy.calls.back().slots.empty());
                recover_policy.throw_once_on_set = true;
                CHECK_THROWS_AS(
                    recover_manager.yield_before_prefill(recover_lease, cache, recover_policy), std::runtime_error);
                CHECK_FALSE(recover_manager.is_active());
                CHECK(recover_manager.loaned_slots_total() == 0u);
                CHECK(recover_lease.is_owned());
                CHECK(recover_reacquire);
                for (int l = 0; l < kLayers; ++l) {
                    CHECK(cache.loaned_pool().slot_count(0, l) == 0);
                }
                CHECK(dev.allocated_bytes() == alloc_with_sync);
                REQUIRE(recover_policy.calls.size() == 2u);
                CHECK(recover_policy.calls.back().slots.empty());
                REQUIRE(recover_manager.acquire_for_decode(recover_lease, cache, recover_policy));
                CHECK(recover_manager.is_active());
                recover_manager.yield_before_prefill(recover_lease, cache, recover_policy);
                CHECK_FALSE(recover_manager.is_active());
                CHECK(recover_lease.is_owned());
                for (int l = 0; l < kLayers; ++l) {
                    CHECK(cache.loaned_pool().slot_count(0, l) == 0);
                }
                CHECK(dev.allocated_bytes() == alloc_with_sync);

                // (b) A drain callback throws once on a pending in-flight loaned Promotion: cleanup retries the
                // drain (settling it as cancelled), detaches/frees, and restores the lease.
                REQUIRE(recover_manager.acquire_for_decode(recover_lease, cache, recover_policy));
                CHECK(recover_manager.is_active());
                const std::size_t active_alloc = dev.allocated_bytes();
                CHECK(active_alloc > alloc_with_sync);
                const std::size_t calls_before_drain = recover_policy.calls.size();
                writer.h2d_started.store(false, std::memory_order_release);
                writer.delay_next_loaned_write.store(true, std::memory_order_release);
                {
                    Decisions d{};
                    d.promote.push_back(placement::Promotion{92, 0, 1, -1, /*card=*/0, false, /*loaned=*/true});
                    cache.apply(d);
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                    while (!writer.h2d_started.load(std::memory_order_acquire) &&
                           std::chrono::steady_clock::now() < deadline) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                    REQUIRE(writer.h2d_started.load(std::memory_order_acquire));
                }
                writer.throw_is_ready_once.store(true, std::memory_order_release);
                CHECK_THROWS_AS(
                    recover_manager.yield_before_prefill(recover_lease, cache, recover_policy), std::runtime_error);
                CHECK_FALSE(recover_manager.is_active());
                CHECK(recover_manager.loaned_slots_total() == 0u);
                CHECK(recover_lease.is_owned());
                for (int l = 0; l < kLayers; ++l) {
                    CHECK(cache.loaned_pool().slot_count(0, l) == 0);
                }
                CHECK(dev.allocated_bytes() == alloc_with_sync);
                REQUIRE(recover_policy.calls.size() == calls_before_drain + 1u);
                CHECK(recover_policy.calls.back().slots.empty());
                {
                    const auto cancelled_res = cache.commit();
                    REQUIRE(cancelled_res.size() == 1u);
                    CHECK(cancelled_res[0].id == 92);
                    CHECK(cancelled_res[0].status == Result::Status::cancelled);
                }
                REQUIRE(recover_manager.acquire_for_decode(recover_lease, cache, recover_policy));
                recover_manager.yield_before_prefill(recover_lease, cache, recover_policy);
                CHECK_FALSE(recover_manager.is_active());
                CHECK(recover_lease.is_owned());
                CHECK(dev.allocated_bytes() == alloc_with_sync);

                // (c) A persistent drain failure keeps the attached pool and loaned buffers alive (pending worker
                // views stay valid) while restoring the lease; the retry's residual cleanup drains then detaches.
                REQUIRE(recover_manager.acquire_for_decode(recover_lease, cache, recover_policy));
                CHECK(recover_manager.is_active());
                const std::size_t calls_before_persistent = recover_policy.calls.size();
                const std::size_t attached_alloc = dev.allocated_bytes();
                CHECK(attached_alloc > alloc_with_sync);
                writer.h2d_started.store(false, std::memory_order_release);
                writer.delay_next_loaned_write.store(true, std::memory_order_release);
                {
                    Decisions d{};
                    d.promote.push_back(placement::Promotion{93, 0, 1, -1, /*card=*/0, false, /*loaned=*/true});
                    cache.apply(d);
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                    while (!writer.h2d_started.load(std::memory_order_acquire) &&
                           std::chrono::steady_clock::now() < deadline) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                    REQUIRE(writer.h2d_started.load(std::memory_order_acquire));
                }
                writer.fail_is_ready_forever.store(true, std::memory_order_release);
                CHECK_THROWS_AS(
                    recover_manager.yield_before_prefill(recover_lease, cache, recover_policy), std::runtime_error);
                CHECK_FALSE(recover_manager.is_active());
                CHECK(recover_manager.loaned_slots_total() == 0u);
                CHECK(recover_lease.is_owned());
                CHECK(cache.loaned_pool().slot_count(0, 0) > 0);
                CHECK(dev.allocated_bytes() == attached_alloc);
                REQUIRE(recover_policy.calls.size() == calls_before_persistent + 1u);
                CHECK(recover_policy.calls.back().slots.empty());
                writer.fail_is_ready_forever.store(false, std::memory_order_release);
                REQUIRE(recover_manager.acquire_for_decode(recover_lease, cache, recover_policy));
                CHECK(recover_manager.is_active());
                {
                    const auto cancelled_res = cache.commit();
                    REQUIRE(cancelled_res.size() == 1u);
                    CHECK(cancelled_res[0].id == 93);
                    CHECK(cancelled_res[0].status == Result::Status::cancelled);
                }
                recover_manager.yield_before_prefill(recover_lease, cache, recover_policy);
                CHECK_FALSE(recover_manager.is_active());
                CHECK(recover_lease.is_owned());
                for (int l = 0; l < kLayers; ++l) {
                    CHECK(cache.loaned_pool().slot_count(0, l) == 0);
                }
                CHECK(dev.allocated_bytes() == alloc_with_sync);
            }
        }
    }
}

}  // namespace amiom::cache
