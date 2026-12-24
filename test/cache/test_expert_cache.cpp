// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "amiom/buffer.hpp"
#include "amiom/cache/expert_cache.hpp"
#include "amiom/cache/loaned_slot_pool.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "amiom/graph.hpp"
#include "amiom/hostcache/host_cache.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/placement/hysteresis_policy.hpp"
#include "amiom/placement/usage_profile.hpp"
#include "amiom/placement/warm_start.hpp"
#include "amiom/reader/reader.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"
#include "cache/expert_cache.hpp"
#include "cache/promotion_pipeline.hpp"
#include "cache/residency.hpp"
#include "temp_dir.hpp"

namespace amiom::cache {

namespace {

struct TransferOp {
    bool is_d2h = false;
    int rank = 0;
    int layer = 0;
    int matrix = 0;
    std::int32_t slot = 0;
    std::size_t byte_offset = 0;
    std::size_t size = 0;
    bool loaned = false;
};

class FakeSlotWriter final : public SlotWriter {
public:
    using SlotKey = std::tuple<int, int, int, std::int32_t>;  // rank, layer, matrix, slot

    void init_slot(int rank, int layer, std::int32_t slot, const std::array<std::size_t, 3>& slice_bytes) {
        const std::lock_guard lock(mu_);
        for (int m = 0; m < 3; ++m) {
            storage_[{rank, layer, m, slot}].assign(slice_bytes[static_cast<std::size_t>(m)], std::byte{0});
        }
    }

    void set_slot_bytes(int rank, int layer, int matrix, std::int32_t slot, std::span<const std::byte> data) {
        const std::lock_guard lock(mu_);
        storage_[{rank, layer, matrix, slot}].assign(data.begin(), data.end());
    }

    [[nodiscard]] std::vector<std::byte> slot_bytes(int rank, int layer, int matrix, std::int32_t slot) const {
        const std::lock_guard lock(mu_);
        auto it = storage_.find({rank, layer, matrix, slot});
        if (it == storage_.end()) {
            return {};
        }
        return it->second;
    }

    void wait_free(int rank, int layer, std::int32_t slot) override {
        const std::lock_guard lock(mu_);
        wait_free_calls_.emplace_back(rank, layer, slot);
    }

    void write_h2d(
        int rank, int layer, int matrix, std::int32_t slot, std::size_t byte_offset, std::span<const std::byte> src)
        override {
        std::function<void(const TransferOp&)> before_hook;
        std::function<void(const TransferOp&)> hook;
        TransferOp op{false, rank, layer, matrix, slot, byte_offset, src.size()};
        {
            const std::lock_guard lock(mu_);
            before_hook = before_h2d_;
        }
        if (before_hook) {
            before_hook(op);
        }
        {
            const std::lock_guard lock(mu_);
            if (fail_h2d_) {
                throw std::runtime_error("injected H2D failure");
            }
            auto& buf = storage_[{rank, layer, matrix, slot}];
            if (buf.size() < byte_offset + src.size()) {
                buf.resize(byte_offset + src.size());
            }
            std::memcpy(buf.data() + byte_offset, src.data(), src.size());
            ops_.push_back(op);
            hook = on_h2d_;
        }
        if (hook) {
            hook(op);
        }
    }

    void read_d2h(int rank, int layer, int matrix, std::int32_t slot, std::size_t byte_offset, std::span<std::byte> dst)
        override {
        std::function<void(const TransferOp&)> hook;
        TransferOp op{true, rank, layer, matrix, slot, byte_offset, dst.size()};
        {
            const std::lock_guard lock(mu_);
            if (fail_d2h_) {
                throw std::runtime_error("injected D2H failure");
            }
            const auto& buf = storage_.at({rank, layer, matrix, slot});
            REQUIRE(byte_offset + dst.size() <= buf.size());
            std::memcpy(dst.data(), buf.data() + byte_offset, dst.size());
            ops_.push_back(op);
            hook = on_d2h_;
        }
        if (hook) {
            hook(op);
        }
    }

    void record_ready(int rank, std::uint32_t id) override {
        const std::lock_guard lock(mu_);
        recorded_ready_.emplace(rank, id);
        if (!defer_ready_) {
            ready_ids_.emplace(rank, id);
        }
    }

    bool is_ready(int rank, std::uint32_t id) override {
        const std::lock_guard lock(mu_);
        if (recorded_ready_.count({rank, id}) == 0u) {
            return true;
        }
        return ready_ids_.count({rank, id}) != 0u;
    }

    void record_free(int rank, int layer, std::int32_t slot) override {
        const std::lock_guard lock(mu_);
        record_free_calls_.emplace_back(rank, layer, slot);
    }

    void wait_free_loaned(int rank, int layer, std::int32_t slot) override {
        const std::lock_guard lock(mu_);
        loaned_wait_free_calls_.emplace_back(rank, layer, slot);
    }

    void write_h2d_loaned(
        int rank, int layer, int matrix, std::int32_t slot, std::size_t byte_offset, std::span<const std::byte> src)
        override {
        std::function<void(const TransferOp&)> before_hook;
        std::function<void(const TransferOp&)> hook;
        TransferOp op{false, rank, layer, matrix, slot, byte_offset, src.size(), true};
        {
            const std::lock_guard lock(mu_);
            before_hook = before_h2d_;
        }
        if (before_hook) {
            before_hook(op);
        }
        {
            const std::lock_guard lock(mu_);
            if (fail_h2d_) {
                throw std::runtime_error("injected H2D failure");
            }
            auto& buf = loaned_storage_[{rank, layer, matrix, slot}];
            if (buf.size() < byte_offset + src.size()) {
                buf.resize(byte_offset + src.size());
            }
            std::memcpy(buf.data() + byte_offset, src.data(), src.size());
            ops_.push_back(op);
            hook = on_h2d_;
        }
        if (hook) {
            hook(op);
        }
    }

    void record_free_loaned(int rank, int layer, std::int32_t slot) override {
        const std::lock_guard lock(mu_);
        record_free_loaned_calls_.emplace_back(rank, layer, slot);
    }

    [[nodiscard]] std::vector<std::byte> loaned_slot_bytes(int rank, int layer, int matrix, std::int32_t slot) const {
        const std::lock_guard lock(mu_);
        auto it = loaned_storage_.find({rank, layer, matrix, slot});
        if (it == loaned_storage_.end()) {
            return {};
        }
        return it->second;
    }

    [[nodiscard]] std::vector<std::tuple<int, int, std::int32_t>> record_free_loaned_calls() const {
        const std::lock_guard lock(mu_);
        return record_free_loaned_calls_;
    }

    [[nodiscard]] std::vector<std::tuple<int, int, std::int32_t>> loaned_wait_free_calls() const {
        const std::lock_guard lock(mu_);
        return loaned_wait_free_calls_;
    }

    void mark_compute_step_complete(int rank) override {
        const std::lock_guard lock(mu_);
        compute_step_marks_.push_back(rank);
    }

    void wait_ready_on_compute(int rank, std::uint32_t id) override {
        const std::lock_guard lock(mu_);
        compute_waits_.emplace_back(rank, id);
    }

    void wait_ready_on_compute_all(int rank) override {
        const std::lock_guard lock(mu_);
        compute_wait_all_ranks_.push_back(rank);
    }

    void drop_ready(int rank, std::uint32_t id) override {
        const std::lock_guard lock(mu_);
        recorded_ready_.erase({rank, id});
        ready_ids_.erase({rank, id});
    }

    void finish() override {
        const std::lock_guard lock(mu_);
        ++finish_calls_;
        if (fail_finish_) {
            throw std::runtime_error("injected finish failure");
        }
    }

    void set_before_h2d(std::function<void(const TransferOp&)> fn) {
        const std::lock_guard lock(mu_);
        before_h2d_ = std::move(fn);
    }

    void set_on_h2d(std::function<void(const TransferOp&)> fn) {
        const std::lock_guard lock(mu_);
        on_h2d_ = std::move(fn);
    }

    void set_on_d2h(std::function<void(const TransferOp&)> fn) {
        const std::lock_guard lock(mu_);
        on_d2h_ = std::move(fn);
    }

    void set_defer_ready(bool defer) {
        const std::lock_guard lock(mu_);
        defer_ready_ = defer;
    }

    void release_ready(int rank, std::uint32_t id) {
        const std::lock_guard lock(mu_);
        ready_ids_.emplace(rank, id);
    }

    void set_fail_d2h(bool fail) {
        const std::lock_guard lock(mu_);
        fail_d2h_ = fail;
    }

    void set_fail_h2d(bool fail) {
        const std::lock_guard lock(mu_);
        fail_h2d_ = fail;
    }

    void set_fail_finish(bool fail) {
        const std::lock_guard lock(mu_);
        fail_finish_ = fail;
    }

    [[nodiscard]] std::vector<TransferOp> ops() const {
        const std::lock_guard lock(mu_);
        return ops_;
    }

    [[nodiscard]] std::vector<std::pair<int, std::uint32_t>> compute_waits() const {
        const std::lock_guard lock(mu_);
        return compute_waits_;
    }

    [[nodiscard]] std::vector<std::tuple<int, int, std::int32_t>> record_free_calls() const {
        const std::lock_guard lock(mu_);
        return record_free_calls_;
    }

    [[nodiscard]] std::size_t finish_calls() const {
        const std::lock_guard lock(mu_);
        return finish_calls_;
    }

private:
    mutable std::mutex mu_;
    std::map<SlotKey, std::vector<std::byte>> storage_;
    std::map<SlotKey, std::vector<std::byte>> loaned_storage_;
    std::vector<TransferOp> ops_;
    std::vector<std::tuple<int, int, std::int32_t>> wait_free_calls_;
    std::vector<std::tuple<int, int, std::int32_t>> record_free_calls_;
    std::vector<std::tuple<int, int, std::int32_t>> loaned_wait_free_calls_;
    std::vector<std::tuple<int, int, std::int32_t>> record_free_loaned_calls_;
    std::vector<int> compute_step_marks_;
    std::vector<std::pair<int, std::uint32_t>> compute_waits_;
    std::vector<int> compute_wait_all_ranks_;
    std::set<std::pair<int, std::uint32_t>> recorded_ready_;
    std::set<std::pair<int, std::uint32_t>> ready_ids_;
    bool defer_ready_ = false;
    bool fail_d2h_ = false;
    bool fail_h2d_ = false;
    bool fail_finish_ = false;
    std::size_t finish_calls_ = 0;
    std::function<void(const TransferOp&)> before_h2d_;
    std::function<void(const TransferOp&)> on_h2d_;
    std::function<void(const TransferOp&)> on_d2h_;
};

std::vector<std::byte> make_pattern_bytes(std::size_t size, std::uint32_t seed) {
    std::vector<std::byte> out(size);
    for (std::size_t i = 0; i < size; ++i) {
        out[i] = static_cast<std::byte>(((i * 131u) + std::size_t{seed} * 37u + 19u) & 0xFFu);
    }
    return out;
}

std::vector<detail::PipelineFinished> wait_pipeline_finished(
    detail::PromotionPipeline& pipeline, std::size_t expected) {
    std::vector<detail::PipelineFinished> all;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (all.size() < expected && std::chrono::steady_clock::now() < deadline) {
        auto batch = pipeline.take_finished();
        all.insert(all.end(), std::make_move_iterator(batch.begin()), std::make_move_iterator(batch.end()));
        if (all.size() < expected) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    REQUIRE(all.size() == expected);
    return all;
}

class SyncHostReads final : public hostcache::HostReads {
public:
    explicit SyncHostReads(std::function<void(const FileRange&, std::span<std::byte>)> filler) :
        filler_(std::move(filler)) {}

    reader::Ticket submit(reader::ReadRequest req) override {
        const reader::Ticket t = next_++;
        if (filler_) {
            filler_(req.range, req.dst);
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
    std::function<void(const FileRange&, std::span<std::byte>)> filler_;
    std::atomic<reader::Ticket> next_{1};
};

model::ExpertSlotTable make_host_slot_table(
    int world_size,
    int num_layers,
    int num_experts,
    int slots_per_rank_layer,
    const std::array<std::size_t, 3>& slice_bytes) {
    model::ExpertSlotTable t;
    t.world_size = world_size;
    t.num_layers = num_layers;
    t.num_experts = num_experts;
    t.layer_formats.resize(static_cast<std::size_t>(num_layers));
    for (int l = 0; l < num_layers; ++l) {
        t.layer_formats[static_cast<std::size_t>(l)].matrix_dtypes = {
            DataType::MXFP4, DataType::MXFP4, DataType::MXFP4};
        t.layer_formats[static_cast<std::size_t>(l)].matrix_slice_bytes = slice_bytes;
    }
    t.map.assign(
        static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(num_experts), model::ExpertSlot{-1, -1});
    t.pools.resize(static_cast<std::size_t>(world_size));
    for (int r = 0; r < world_size; ++r) {
        t.pools[static_cast<std::size_t>(r)].resize(static_cast<std::size_t>(num_layers));
        for (int l = 0; l < num_layers; ++l) {
            t.pools[static_cast<std::size_t>(r)][static_cast<std::size_t>(l)].expert_ids.assign(
                static_cast<std::size_t>(slots_per_rank_layer), -1);
        }
    }
    return t;
}

std::vector<placement::Result> wait_commit_results(ExpertCache& cache, std::size_t expected) {
    std::vector<placement::Result> all;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (all.size() < expected && std::chrono::steady_clock::now() < deadline) {
        auto batch = cache.commit();
        all.insert(all.end(), batch.begin(), batch.end());
        if (all.size() < expected) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    REQUIRE(all.size() == expected);
    return all;
}

struct HostCacheFixture {
    int num_layers = 2;
    int num_experts = 8;
    std::array<std::size_t, 3> slice_bytes{4096, 4096, 4096};
    std::size_t expert_bytes = 12288;
    std::uint32_t host_slots = 6;
    std::uint32_t reserve_floor = 1;
    std::vector<std::array<FileRange, 3>> records;
    std::unique_ptr<SyncHostReads> reads;
    std::unique_ptr<hostcache::HostCache> host_cache;

    HostCacheFixture(
        int layers,
        int experts,
        const std::array<std::size_t, 3>& slices,
        std::uint32_t slots,
        std::uint32_t floor = 1) :
        num_layers(layers),
        num_experts(experts),
        slice_bytes(slices),
        expert_bytes(slices[0] + slices[1] + slices[2]),
        host_slots(slots),
        reserve_floor(floor) {
        const std::uint64_t slot_bytes = ((expert_bytes + 4095u) / 4096u) * 4096u;
        const std::size_t total = static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(num_experts);
        records.resize(total);
        const std::uint32_t fid = reader::file_id(reader::Pack::coded, 0);
        for (int l = 0; l < num_layers; ++l) {
            for (int e = 0; e < num_experts; ++e) {
                const std::size_t idx =
                    static_cast<std::size_t>(l) * static_cast<std::size_t>(num_experts) + static_cast<std::size_t>(e);
                const std::uint64_t base = static_cast<std::uint64_t>(idx) * slot_bytes;
                records[idx] = {
                    FileRange{fid, base, slice_bytes[0]},
                    FileRange{fid, base + slice_bytes[0], slice_bytes[1]},
                    FileRange{fid, base + slice_bytes[0] + slice_bytes[1], slice_bytes[2]},
                };
            }
        }

        reads = std::make_unique<SyncHostReads>([this, slot_bytes](const FileRange& fr, std::span<std::byte> dst) {
            const std::uint32_t idx = static_cast<std::uint32_t>(fr.offset / slot_bytes);
            const std::size_t rel = static_cast<std::size_t>(fr.offset % slot_bytes);
            for (std::size_t i = 0; i < dst.size(); ++i) {
                dst[i] = static_cast<std::byte>(((rel + i) * 17u + std::size_t{idx} * 53u + 9u) & 0xFFu);
            }
        });

        placement::HostBudget budget{};
        budget.copies_feed_promotions = true;
        budget.bytes = static_cast<std::uint64_t>(host_slots) * slot_bytes;
        budget.classes.push_back(placement::HostClass{slot_bytes, host_slots, reserve_floor});
        budget.record_class.assign(total, 0);

        hostcache::HostCacheConfig hcfg{};
        hcfg.layers = static_cast<std::uint16_t>(num_layers);
        hcfg.experts = static_cast<std::uint16_t>(num_experts);
        hcfg.register_with_hip = false;
        hcfg.touch_threads = 1;
        host_cache = std::make_unique<hostcache::HostCache>(budget, records, *reads, hcfg);
    }

    [[nodiscard]] std::vector<std::byte> expected_bytes(int layer, int expert) const {
        const std::uint32_t idx = static_cast<std::uint32_t>(layer * num_experts + expert);
        std::vector<std::byte> out(expert_bytes);
        for (std::size_t i = 0; i < expert_bytes; ++i) {
            out[i] = static_cast<std::byte>((i * 17u + std::size_t{idx} * 53u + 9u) & 0xFFu);
        }
        return out;
    }

    void prefetch_resident(std::uint32_t id, int layer, int expert) {
        placement::Decisions d{};
        d.prefetch.push_back(
            placement::Prefetch{id, static_cast<std::uint16_t>(layer), static_cast<placement::Expert>(expert)});
        host_cache->apply(d);
        const auto res = host_cache->commit_loads();
        REQUIRE(res.size() == 1);
        REQUIRE(res[0].status == placement::Result::Status::done);
    }
};

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("LoanedSlotPool validates dimensions and computes 256-byte-aligned required_bytes") {
        CHECK_THROWS_AS((void)LoanedSlotPool(0, 2, 8), std::invalid_argument);
        CHECK_THROWS_AS((void)LoanedSlotPool(3, 2, 8), std::invalid_argument);
        CHECK_THROWS_AS((void)LoanedSlotPool(5, 2, 8), std::invalid_argument);
        CHECK_THROWS_AS((void)LoanedSlotPool(4, 0, 8), std::invalid_argument);
        CHECK_THROWS_AS((void)LoanedSlotPool(4, 2, 0), std::invalid_argument);

        model::LayerExpertFormat mxfp4_fmt{};
        mxfp4_fmt.matrix_dtypes = {DataType::MXFP4, DataType::MXFP4, DataType::MXFP4};
        const std::array<Shape, 3> shapes{Shape{4, 32}, Shape{4, 32}, Shape{32, 32}};
        // Slice sizes: w1 = 4*17 = 68 B, w3 = 4*17 = 68 B, w2 = 32*17 = 544 B.
        // For 3 slots: w1 = 204 B -> align 256 -> w3 at 256 (204 B) -> align 512 -> w2 at 512 (1632 B) -> align 2304.
        const std::size_t req = LoanedSlotPool::required_bytes(3, mxfp4_fmt, shapes);
        CHECK(req == 2304);
        CHECK(LoanedSlotPool::required_bytes(0, mxfp4_fmt, shapes) == 0);
        CHECK_THROWS_AS((void)LoanedSlotPool::required_bytes(-1, mxfp4_fmt, shapes), std::invalid_argument);

        // Mismatched explicit matrix_slice_bytes is rejected.
        model::LayerExpertFormat bad_fmt = mxfp4_fmt;
        bad_fmt.matrix_slice_bytes = {100, 68, 544};
        CHECK_THROWS_AS((void)LoanedSlotPool::required_bytes(2, bad_fmt, shapes), std::invalid_argument);
    }

    TEST_CASE("LoanedSlotPool attach, assign, lookup, evict, and detach stay isolated from permanent ExpertSlotTable") {
        model::ExpertSlotTable perm;
        perm.num_layers = 2;
        perm.num_experts = 8;
        perm.world_size = 4;
        perm.map.assign(16, model::ExpertSlot{-1, -1});
        perm.map[0 * 8 + 1] = model::ExpertSlot{0, 0};
        perm.pools.resize(4);
        for (int r = 0; r < 4; ++r) {
            perm.pools[r].resize(2);
            perm.pools[r][0].expert_ids = {r == 0 ? 1 : -1};
        }

        LoanedSlotPool pool(4, 2, 8);
        CHECK(pool.world_size() == 4);
        CHECK(pool.num_layers() == 2);
        CHECK(pool.num_experts() == 8);
        CHECK(pool.slot_count(0, 0) == 0);
        CHECK_FALSE(pool.lookup(0, 3).has_value());
        CHECK_FALSE(pool.pool_tensors(0, 0).has_value());

        model::LayerExpertFormat fmt{};
        fmt.matrix_dtypes = {DataType::IQ3_XXS, DataType::Q3_K, DataType::IQ2_S};
        const std::array<Shape, 3> shapes{Shape{2, 256}, Shape{2, 256}, Shape{2, 256}};

        pool.attach(2, 0, nullptr, 0, 3, fmt, shapes);
        CHECK(pool.slot_count(2, 0) == 3);
        CHECK_FALSE(pool.pool_tensors(2, 0).has_value());  // host-only backing == nullptr
        CHECK(pool.lowest_free_slot(2, 0) == std::optional<std::int32_t>{0});

        const std::uint64_t g1 = pool.assign(2, 0, 1, 5);
        CHECK(g1 > 0);
        CHECK(pool.lowest_free_slot(2, 0) == std::optional<std::int32_t>{0});
        (void)pool.assign(2, 0, 0, 3);
        CHECK(pool.lowest_free_slot(2, 0) == std::optional<std::int32_t>{2});
        (void)pool.assign(2, 0, 2, 4);
        CHECK_FALSE(pool.lowest_free_slot(2, 0).has_value());
        // Free slot 0 (expert 3) again so the rest of the case keeps its original occupancy.
        CHECK(pool.evict(0, 3));
        CHECK(pool.lowest_free_slot(2, 0) == std::optional<std::int32_t>{0});
        const auto found = pool.lookup(0, 5);
        REQUIRE(found.has_value());
        if (!(found)) {
            std::abort();
        }
        CHECK(found->rank == 2);
        CHECK(found->slot == 1);
        CHECK(found->generation == g1);

        // Overwriting the same slot with a different expert evicts the old occupant and increments generation.
        const std::uint64_t g2 = pool.assign(2, 0, 1, 6);
        CHECK(g2 > g1);
        CHECK_FALSE(pool.lookup(0, 5).has_value());
        const auto found6 = pool.lookup(0, 6);
        REQUIRE(found6.has_value());
        if (!(found6)) {
            std::abort();
        }
        CHECK(found6->slot == 1);
        CHECK(found6->generation == g2);

        // Reassigning expert 6 to a different rank/slot moves it cleanly.
        pool.attach(3, 0, nullptr, 0, 2, fmt, shapes);
        const std::uint64_t g3 = pool.assign(3, 0, 0, 6);
        CHECK(g3 > g2);
        const auto moved6 = pool.lookup(0, 6);
        REQUIRE(moved6.has_value());
        if (!(moved6)) {
            std::abort();
        }
        CHECK(moved6->rank == 3);
        CHECK(moved6->slot == 0);

        // Evict and detach.
        CHECK(pool.evict(0, 6));
        CHECK_FALSE(pool.evict(0, 6));
        CHECK_FALSE(pool.lookup(0, 6).has_value());

        (void)pool.assign(2, 0, 0, 4);
        (void)pool.assign(3, 0, 1, 7);
        pool.detach(2, 0);
        CHECK(pool.slot_count(2, 0) == 0);
        CHECK_FALSE(pool.lookup(0, 4).has_value());
        CHECK(pool.lookup(0, 7).has_value());

        pool.detach_all();
        CHECK(pool.slot_count(3, 0) == 0);
        CHECK_FALSE(pool.lookup(0, 7).has_value());

        // Permanent ExpertSlotTable untouched.
        CHECK(perm.lookup(0, 1).rank == 0);
        CHECK(perm.lookup(0, 1).slot == 0);
        CHECK(perm.lookup(0, 5).rank == -1);
        CHECK(perm.pools[0][0].expert_ids[0] == 1);

        // Out-of-bounds checks.
        CHECK_THROWS_AS((void)pool.assign(2, 0, 0, 1), std::invalid_argument);
        CHECK_THROWS_AS((void)pool.lookup(2, 0), std::invalid_argument);
        CHECK_THROWS_AS((void)pool.slot_count(4, 0), std::invalid_argument);
    }

    TEST_CASE("PromotionPacingGate blocks background workers during active fetches and wakes on clear/stop") {
        PromotionPacingGate gate;
        CHECK_FALSE(gate.is_active_fetch_pending());
        CHECK_THROWS_AS(gate.end_active_fetch(), std::logic_error);

        gate.begin_active_fetch();
        gate.begin_active_fetch();
        CHECK(gate.is_active_fetch_pending());

        std::atomic<bool> stop{false};
        std::atomic<bool> entered{false};
        std::atomic<bool> passed{false};
        std::thread worker([&] {
            entered.store(true, std::memory_order_release);
            gate.wait_until_clear(stop);
            passed.store(true, std::memory_order_release);
        });

        while (!entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        gate.end_active_fetch();
        // Still 1 active fetch pending.
        CHECK(gate.is_active_fetch_pending());
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        CHECK_FALSE(passed.load(std::memory_order_acquire));

        gate.end_active_fetch();
        CHECK_FALSE(gate.is_active_fetch_pending());
        worker.join();
        CHECK(passed.load(std::memory_order_acquire));

        // Stop wakes a blocked waiter even while active fetch remains pending.
        gate.begin_active_fetch();
        passed.store(false, std::memory_order_release);
        entered.store(false, std::memory_order_release);
        std::thread worker2([&] {
            entered.store(true, std::memory_order_release);
            gate.wait_until_clear(stop);
            passed.store(true, std::memory_order_release);
        });
        while (!entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        stop.store(true, std::memory_order_release);
        gate.notify_all();
        worker2.join();
        CHECK(passed.load(std::memory_order_acquire));
        gate.end_active_fetch();
    }

    TEST_CASE("Residency manages EP4 ExpertSlotTable occupancy, victim reservation, and generation IDs") {
        auto make_table = [](int ws, int layers, int experts, int slots_per_rank_layer) {
            model::ExpertSlotTable t;
            t.world_size = ws;
            t.num_layers = layers;
            t.num_experts = experts;
            t.layer_formats.resize(static_cast<std::size_t>(layers));
            t.map.assign(
                static_cast<std::size_t>(layers) * static_cast<std::size_t>(experts), model::ExpertSlot{-1, -1});
            t.pools.resize(static_cast<std::size_t>(ws));
            for (int r = 0; r < ws; ++r) {
                t.pools[static_cast<std::size_t>(r)].resize(static_cast<std::size_t>(layers));
                for (int l = 0; l < layers; ++l) {
                    t.pools[static_cast<std::size_t>(r)][static_cast<std::size_t>(l)].expert_ids.assign(
                        static_cast<std::size_t>(slots_per_rank_layer), -1);
                }
            }
            return t;
        };

        // Invalid world_size rejected.
        {
            model::ExpertSlotTable bad = make_table(1, 2, 8, 2);
            bad.world_size = 3;
            CHECK_THROWS_AS((void)detail::Residency(bad), std::invalid_argument);
        }

        // Pre-populated EP4 table initializes occupancy and generation IDs consistently.
        model::ExpertSlotTable table = make_table(4, 2, 8, 2);
        table.map[0 * 8 + 3] = model::ExpertSlot{2, 0};
        table.pools[2][0].expert_ids[0] = 3;

        detail::Residency res(table);
        CHECK(res.world_size() == 4);
        CHECK(res.slot_count(2, 0) == 2);
        CHECK(res.hot(0, 3));
        CHECK(res.slot(0, 3).rank == 2);
        CHECK(res.slot(0, 3).slot == 0);
        CHECK(res.slot_generation(2, 0, 0) == 1);
        CHECK(res.slot_generation(2, 0, 1) == 0);

        // Free slot on (rank=2, layer=0) is slot 1 (slot 0 is occupied by expert 3).
        const auto s1 = res.take_free(2, 0);
        REQUIRE(s1.has_value());
        if (!(s1)) {
            std::abort();
        }
        CHECK(*s1 == 1);
        CHECK_FALSE(res.take_free(2, 0).has_value());

        // Make expert 5 hot at (2, 0, 1) -> updates ExpertSlotTable and increments generation.
        const std::uint64_t g1 = res.make_hot(2, 0, 5, 1);
        CHECK(g1 == 1);
        CHECK(table.lookup(0, 5).rank == 2);
        CHECK(table.lookup(0, 5).slot == 1);
        CHECK(table.pools[2][0].expert_ids[1] == 5);

        // Zero-spare in-place victim reservation prevents double booking.
        CHECK(res.try_reserve_victim_slot(2, 0, 0));
        CHECK(res.is_victim_slot_reserved(2, 0, 0));
        CHECK_FALSE(res.try_reserve_victim_slot(2, 0, 0));

        // Evicting expert 3 frees slot 0 and clears reservation; overwriting with expert 7 increments generation to 2.
        const auto evicted = res.evict(0, 3);
        REQUIRE(evicted.has_value());
        if (!(evicted)) {
            std::abort();
        }
        CHECK(evicted->rank == 2);
        CHECK(evicted->slot == 0);
        CHECK_FALSE(res.hot(0, 3));
        CHECK(table.pools[2][0].expert_ids[0] == -1);
        CHECK_FALSE(res.is_victim_slot_reserved(2, 0, 0));

        res.take(2, 0, 0);
        const std::uint64_t g2 = res.make_hot(2, 0, 7, 0);
        CHECK(g2 == 2);
        CHECK(res.slot_generation(2, 0, 0) == 2);
        CHECK(table.lookup(0, 7).rank == 2);
        CHECK(table.lookup(0, 7).slot == 0);
    }

    TEST_CASE("PromotionPipeline slices 512 KiB H2D/D2H chunks and preempts on PromotionPacingGate") {
        constexpr std::size_t kChunk = std::size_t{512} * 1024;
        // Total per matrix: w1 = 1.25 MiB (3 chunks), w3 = 512 KiB (1 chunk), w2 = 768 KiB (2 chunks).
        const std::array<std::size_t, 3> slices{
            kChunk * 2 + std::size_t{128} * 1024, kChunk, kChunk + std::size_t{256} * 1024};
        const std::size_t total = slices[0] + slices[1] + slices[2];

        FakeSlotWriter writer;
        writer.init_slot(0, 0, 0, slices);  // victim slot
        writer.init_slot(0, 0, 1, slices);  // target slot

        const auto victim_w1 = make_pattern_bytes(slices[0], 11);
        const auto victim_w3 = make_pattern_bytes(slices[1], 12);
        const auto victim_w2 = make_pattern_bytes(slices[2], 13);
        writer.set_slot_bytes(0, 0, 0, 0, victim_w1);
        writer.set_slot_bytes(0, 0, 1, 0, victim_w3);
        writer.set_slot_bytes(0, 0, 2, 0, victim_w2);

        const auto src_bytes = make_pattern_bytes(total, 42);
        std::vector<std::byte> demotion_buf(total, std::byte{0});

        PromotionPacingGate gate;
        std::atomic<int> h2d_chunks_seen{0};
        std::atomic<bool> paused_after_first_h2d{false};
        writer.set_on_h2d([&](const TransferOp&) {
            const int n = h2d_chunks_seen.fetch_add(1, std::memory_order_acq_rel) + 1;
            if (n == 1) {
                gate.begin_active_fetch();
                paused_after_first_h2d.store(true, std::memory_order_release);
            }
        });

        ExpertCacheConfig cfg{};
        cfg.promotion_chunk_bytes = kChunk;
        detail::PromotionPipeline pipeline(1, cfg, writer, gate, nullptr);

        auto job = std::make_shared<detail::PromotionJob>();
        job->id = 1;
        job->rank = 0;
        job->layer = 0;
        job->expert = 5;
        job->replaces = 2;
        job->target_slot = 1;
        job->victim_slot = 0;
        job->applied = detail::Clock::now();
        job->slice_bytes = slices;
        job->host_src = src_bytes.data();
        job->demotion_dst = demotion_buf.data();

        pipeline.push(job);

        // Wait until first H2D chunk triggered active-fetch preemption.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!paused_after_first_h2d.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        REQUIRE(paused_after_first_h2d.load(std::memory_order_acquire));

        // While active fetch is pending, chunk 2 must NOT be issued.
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        CHECK(h2d_chunks_seen.load(std::memory_order_acquire) == 1);

        // Clearing active fetch resumes remaining 512 KiB chunks.
        gate.end_active_fetch();

        const auto finished = wait_pipeline_finished(pipeline, 1);
        const auto& f = finished[0];
        CHECK(f.id == 1);
        CHECK(f.status == placement::Result::Status::done);
        CHECK(f.h2d_bytes == total);
        CHECK(f.d2h_bytes == total);
        CHECK(f.ssd_bytes == 0);
        CHECK(f.from_host);
        CHECK(f.d2h_completed);
        CHECK(f.h2d_started);
        CHECK(f.event_recorded);

        // Every chunk size must be <= 512 KiB, and all 6 D2H chunks precede all 6 H2D chunks.
        const auto ops = writer.ops();
        REQUIRE(ops.size() == 12);
        for (std::size_t i = 0; i < 6; ++i) {
            CHECK(ops[i].is_d2h);
            CHECK(ops[i].size <= kChunk);
        }
        for (std::size_t i = 6; i < 12; ++i) {
            CHECK_FALSE(ops[i].is_d2h);
            CHECK(ops[i].size <= kChunk);
        }

        // Byte-exact D2H demotion and H2D promotion.
        CHECK(std::equal(victim_w1.begin(), victim_w1.end(), demotion_buf.begin()));
        CHECK(std::equal(victim_w3.begin(), victim_w3.end(), demotion_buf.begin() + slices[0]));
        CHECK(std::equal(victim_w2.begin(), victim_w2.end(), demotion_buf.begin() + slices[0] + slices[1]));

        const auto dst_w1 = writer.slot_bytes(0, 0, 0, 1);
        const auto dst_w3 = writer.slot_bytes(0, 0, 1, 1);
        const auto dst_w2 = writer.slot_bytes(0, 0, 2, 1);
        CHECK(std::equal(dst_w1.begin(), dst_w1.end(), src_bytes.begin()));
        CHECK(std::equal(dst_w3.begin(), dst_w3.end(), src_bytes.begin() + slices[0]));
        CHECK(std::equal(dst_w2.begin(), dst_w2.end(), src_bytes.begin() + slices[0] + slices[1]));
    }

    TEST_CASE("PromotionPipeline streams cold-start reads via Reader and THP staging ring") {
        constexpr std::size_t kChunk = std::size_t{16} * 1024;
        const std::array<std::size_t, 3> slices{std::size_t{40} * 1024, std::size_t{20} * 1024, std::size_t{32} * 1024};
        const std::size_t total = slices[0] + slices[1] + slices[2];
        const auto file_bytes = make_pattern_bytes(total, 77);

        amiom::test::TempDir tmp;
        const std::filesystem::path fake_pack = tmp.path("coded.gguf");
        const int fd = ::open(fake_pack.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
        REQUIRE(fd >= 0);
        REQUIRE(::ftruncate(fd, static_cast<off_t>(total)) == 0);
        ::close(fd);

        reader::ReaderFiles files{};
        files.coded = {fake_pack};
        files.disk_of = [](const std::filesystem::path&) { return std::string("nvme0n1"); };
        files.part_io = [&](const reader::PartRead& p) {
            REQUIRE(p.offset + p.dst.size() <= file_bytes.size());
            std::memcpy(p.dst.data(), file_bytes.data() + p.offset, p.dst.size());
        };
        reader::ReaderConfig rcfg{};
        rcfg.depth = {{"nvme0n1", 2}};
        reader::Reader reader(files, rcfg);

        FakeSlotWriter writer;
        writer.init_slot(0, 0, 0, slices);
        PromotionPacingGate gate;
        ExpertCacheConfig cfg{};
        cfg.promotion_chunk_bytes = kChunk;
        detail::PromotionPipeline pipeline(1, cfg, writer, gate, &reader);

        auto job = std::make_shared<detail::PromotionJob>();
        job->id = 7;
        job->rank = 0;
        job->layer = 0;
        job->expert = 1;
        job->target_slot = 0;
        job->applied = detail::Clock::now();
        job->slice_bytes = slices;
        job->has_ssd_ranges = true;
        const std::uint32_t fid = reader::file_id(reader::Pack::coded, 0);
        job->ssd_ranges = {
            FileRange{fid, 0, slices[0]},
            FileRange{fid, slices[0], slices[1]},
            FileRange{fid, slices[0] + slices[1], slices[2]},
        };

        pipeline.push(job);
        const auto finished = wait_pipeline_finished(pipeline, 1);
        const auto& f = finished[0];
        CHECK(f.status == placement::Result::Status::done);
        CHECK(f.h2d_bytes == total);
        CHECK(f.ssd_bytes == total);
        CHECK(f.d2h_bytes == 0);
        CHECK_FALSE(f.from_host);

        const auto rstats = reader.stats();
        CHECK(rstats.bytes[static_cast<std::size_t>(reader::ByteClass::promotion)] == total);

        const auto dst_w1 = writer.slot_bytes(0, 0, 0, 0);
        const auto dst_w3 = writer.slot_bytes(0, 0, 1, 0);
        const auto dst_w2 = writer.slot_bytes(0, 0, 2, 0);
        CHECK(std::equal(dst_w1.begin(), dst_w1.end(), file_bytes.begin()));
        CHECK(std::equal(dst_w3.begin(), dst_w3.end(), file_bytes.begin() + slices[0]));
        CHECK(std::equal(dst_w2.begin(), dst_w2.end(), file_bytes.begin() + slices[0] + slices[1]));
    }

    TEST_CASE("ExpertCache routes loaned Promotions through LoanedSlotPool and drains in-flight loaned jobs") {
        const std::array<std::size_t, 3> slices{68, 68, 544};
        const std::array<Shape, 3> shapes{Shape{4, 32}, Shape{4, 32}, Shape{32, 32}};
        const std::size_t expert_bytes = slices[0] + slices[1] + slices[2];
        HostCacheFixture hfix(1, 6, slices, /*slots=*/6, /*floor=*/1);
        hfix.prefetch_resident(placement::kFirstPrefetchId + 1, 0, 1);
        hfix.prefetch_resident(placement::kFirstPrefetchId + 2, 0, 2);
        hfix.prefetch_resident(placement::kFirstPrefetchId + 3, 0, 3);

        // One permanent slot holds permanent Hot Expert 0; the loaned pool has two metadata slots.
        model::ExpertSlotTable table = make_host_slot_table(1, 1, 6, /*slots_per_rank_layer=*/2, slices);
        table.map[0] = model::ExpertSlot{0, 0};
        table.pools[0][0].expert_ids[0] = 0;
        FakeSlotWriter writer;
        writer.init_slot(0, 0, 0, slices);
        writer.init_slot(0, 0, 1, slices);

        PromotionPacingGate gate;
        ExpertCacheConfig cfg{};
        cfg.promotion_chunk_bytes = 4096;
        cfg.enable_d2h_demotion = true;
        cfg.copies_feed_promotions = true;
        ExpertCache cache(table, writer, hfix.host_cache.get(), nullptr, gate, cfg);
        cache.loaned_pool().attach(0, 0, nullptr, 0, 2, table.layer_formats[0], shapes);
        REQUIRE(cache.loaned_pool().slot_count(0, 0) == 2);
        CHECK(cache.loaned_pool().lowest_free_slot(0, 0) == std::optional<std::int32_t>{0});

        // 1) Reject a permanent Hot target or a permanent Hot replacement victim.
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{1, 0, 0, -1, /*card=*/0, false, /*loaned=*/true});
            d.promote.push_back(placement::Promotion{2, 0, 1, /*replaces=*/0, 0, false, true});
            cache.apply(d);
            const auto res = cache.commit();
            REQUIRE(res.size() == 2);
            CHECK(res[0].status == placement::Result::Status::cancelled);
            CHECK(res[1].status == placement::Result::Status::cancelled);
            CHECK(cache.stats().rejected == 2);
            CHECK_FALSE(cache.loaned_pool().lookup(0, 1).has_value());
            CHECK(cache.slot(0, 0).rank == 0);
            CHECK(cache.slot(0, 1).rank == -1);
        }

        // 2) Promote Host-copy expert 1 into a free loaned slot: no D2H/SSD, Host copy retained.
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{5, 0, 1, -1, /*card=*/0, false, /*loaned=*/true});
            cache.apply(d);
            const auto res = wait_commit_results(cache, 1);
            REQUIRE(res[0].id == 5);
            CHECK(res[0].status == placement::Result::Status::done);
        }
        auto loaned1 = cache.loaned_pool().lookup(0, 1);
        REQUIRE(loaned1.has_value());
        if (!(loaned1)) {
            std::abort();
        }
        CHECK(loaned1->rank == 0);
        CHECK(loaned1->slot == 0);
        CHECK(cache.slot(0, 1).rank == -1);  // permanent residency untouched
        CHECK(cache.stats().h2d_promotion_bytes == expert_bytes);
        CHECK(cache.stats().ssd_promotion_bytes == 0);
        CHECK(cache.stats().d2h_demotion_bytes == 0);
        CHECK(cache.stats().done == 1);
        CHECK(cache.stats().from_host == 1);
        const auto expected1 = hfix.expected_bytes(0, 1);
        const auto got_w1 = writer.loaned_slot_bytes(0, 0, 0, 0);
        const auto got_w3 = writer.loaned_slot_bytes(0, 0, 1, 0);
        const auto got_w2 = writer.loaned_slot_bytes(0, 0, 2, 0);
        CHECK(std::equal(got_w1.begin(), got_w1.end(), expected1.begin()));
        CHECK(std::equal(got_w3.begin(), got_w3.end(), expected1.begin() + static_cast<std::ptrdiff_t>(slices[0])));
        CHECK(
            std::equal(
                got_w2.begin(), got_w2.end(), expected1.begin() + static_cast<std::ptrdiff_t>(slices[0] + slices[1])));
        // Loaned commit keeps the Host copy resident, pinned (non-reclaimable), and marked duplicate.
        const auto hc1 = hfix.host_cache->find(0, 1);
        REQUIRE(hc1.has_value());
        if (!(hc1)) {
            std::abort();
        }
        CHECK(hfix.host_cache->state(*hc1) == hostcache::HostCache::State::resident);
        CHECK((hfix.host_cache->flags(*hc1) & hostcache::HostCache::Flag::duplicate) != 0);
        CHECK((hfix.host_cache->flags(*hc1) & hostcache::HostCache::Flag::pinned) != 0);
        CHECK(cache.loaned_pool().lowest_free_slot(0, 0) == std::optional<std::int32_t>{1});

        // 3) Replacing a loaned resident evicts the old mapping at apply so misses fall back to Host Cache.
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{6, 0, 2, /*replaces=*/1, /*card=*/0, false, /*loaned=*/true});
            cache.apply(d);
            CHECK_FALSE(cache.loaned_pool().lookup(0, 1).has_value());
            const auto free_calls = writer.record_free_loaned_calls();
            REQUIRE_FALSE(free_calls.empty());
            CHECK(std::get<0>(free_calls.back()) == 0);
            CHECK(std::get<1>(free_calls.back()) == 0);
            CHECK(std::get<2>(free_calls.back()) == 0);
            const auto res = wait_commit_results(cache, 1);
            REQUIRE(res[0].id == 6);
            CHECK(res[0].status == placement::Result::Status::done);
        }
        CHECK_FALSE(cache.loaned_pool().lookup(0, 1).has_value());
        const auto loaned2 = cache.loaned_pool().lookup(0, 2);
        REQUIRE(loaned2.has_value());
        if (!(loaned2)) {
            std::abort();
        }
        CHECK(loaned2->slot == 0);
        CHECK_FALSE(writer.loaned_wait_free_calls().empty());
        CHECK(cache.stats().done == 2);
        CHECK(cache.stats().h2d_promotion_bytes == 2 * expert_bytes);
        CHECK(cache.stats().d2h_demotion_bytes == 0);
        CHECK(cache.stats().ssd_promotion_bytes == 0);
        const auto hc_victim = hfix.host_cache->find(0, 1);
        REQUIRE(hc_victim.has_value());
        if (!(hc_victim)) {
            std::abort();
        }
        CHECK(hfix.host_cache->state(*hc_victim) == hostcache::HostCache::State::resident);
        CHECK((hfix.host_cache->flags(*hc_victim) & hostcache::HostCache::Flag::duplicate) == 0);
        CHECK((hfix.host_cache->flags(*hc_victim) & hostcache::HostCache::Flag::pinned) == 0);
        CHECK(cache.slot(0, 0).rank == 0);

        // 4) A loaned Promotion without a HostCache copy fails immediately (no Reader fallback, slot stays free).
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{7, 0, 4, -1, /*card=*/0, false, /*loaned=*/true});
            cache.apply(d);
            const auto res = wait_commit_results(cache, 1);
            REQUIRE(res[0].id == 7);
            CHECK(res[0].status == placement::Result::Status::failed);
            CHECK(cache.stats().failed == 1);
            CHECK_FALSE(cache.loaned_pool().lookup(0, 4).has_value());
            CHECK(cache.stats().ssd_promotion_bytes == 0);
        }

        // 5) Eviction routes loaned entries without touching permanent Residency.
        {
            placement::Decisions d{};
            d.evict.push_back(placement::Eviction{0, 2, 0});
            cache.apply(d);
            CHECK(cache.commit().empty());
            CHECK_FALSE(cache.loaned_pool().lookup(0, 2).has_value());
            CHECK(cache.stats().evictions == 2);  // loaned replacement + explicit Eviction
            CHECK(cache.slot(0, 0).rank == 0);    // permanent Expert 0 untouched
            const auto hc2 = hfix.host_cache->find(0, 2);
            REQUIRE(hc2.has_value());
            if (!(hc2)) {
                std::abort();
            }
            CHECK(hfix.host_cache->state(*hc2) == hostcache::HostCache::State::resident);
            CHECK((hfix.host_cache->flags(*hc2) & hostcache::HostCache::Flag::pinned) == 0);
        }

        // 6) drain_loaned_promotions cancels queued/in-flight loaned jobs and absorbs them.
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{8, 0, 3, -1, /*card=*/0, false, /*loaned=*/true});
            cache.apply(d);
            const std::size_t drained = cache.drain_loaned_promotions();
            CHECK(drained == 1);
            CHECK_FALSE(cache.loaned_pool().lookup(0, 3).has_value());
            const auto results = cache.commit();
            REQUIRE(results.size() == 1);
            CHECK(results[0].id == 8);
            CHECK(results[0].status == placement::Result::Status::cancelled);
            CHECK(cache.drain_loaned_promotions() == 0);
        }
    }

    TEST_CASE("ExpertCache loaned Host copy stays resident when a permanent D2H demotion hits the Host reserve floor") {
        const std::array<std::size_t, 3> slices{68, 68, 544};
        const std::size_t total = slices[0] + slices[1] + slices[2];
        const std::array<Shape, 3> shapes{Shape{4, 32}, Shape{4, 32}, Shape{32, 32}};
        HostCacheFixture hfix(1, 6, slices, /*slots=*/4, /*floor=*/1);
        hfix.prefetch_resident(placement::kFirstPrefetchId + 1, 0, 1);
        hfix.prefetch_resident(placement::kFirstPrefetchId + 2, 0, 2);
        hfix.prefetch_resident(placement::kFirstPrefetchId + 3, 0, 3);
        // Make expert 3 a reclaimable duplicate and expert 1 the coldest record, so a buggy lease_for_demotion
        // that ignored the loaned pin would pick expert 1's Host copy first.
        hfix.host_cache->set_hot(0, 3, true);
        const auto hc_before = hfix.host_cache->find(0, 1);
        REQUIRE(hc_before.has_value());
        hfix.host_cache->set_heat(std::vector<float>{50.0f, 0.0f, 50.0f, 10.0f, 50.0f, 50.0f});

        // Permanent slot 0 holds unique expert 0 (absent from HostCache); slot 1 is free. Loaned pool has one slot.
        model::ExpertSlotTable table = make_host_slot_table(1, 1, 6, /*slots_per_rank_layer=*/2, slices);
        table.map[0] = model::ExpertSlot{0, 0};
        table.pools[0][0].expert_ids[0] = 0;
        FakeSlotWriter writer;
        writer.init_slot(0, 0, 0, slices);
        writer.init_slot(0, 0, 1, slices);

        PromotionPacingGate gate;
        ExpertCacheConfig cfg{};
        cfg.promotion_chunk_bytes = 4096;
        cfg.enable_d2h_demotion = true;
        cfg.copies_feed_promotions = true;
        ExpertCache cache(table, writer, hfix.host_cache.get(), nullptr, gate, cfg);
        cache.loaned_pool().attach(0, 0, nullptr, 0, 1, table.layer_formats[0], shapes);

        // Commit expert 1 as a loaned resident: its Host copy stays pinned (non-reclaimable).
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{1, 0, 1, -1, /*card=*/0, false, /*loaned=*/true});
            cache.apply(d);
            const auto res = wait_commit_results(cache, 1);
            REQUIRE(res[0].status == placement::Result::Status::done);
        }
        REQUIRE(cache.loaned_pool().lookup(0, 1).has_value());
        {
            const auto hc1 = hfix.host_cache->find(0, 1);
            REQUIRE(hc1.has_value());
            if (!(hc1)) {
                std::abort();
            }
            CHECK((hfix.host_cache->flags(*hc1) & hostcache::HostCache::Flag::pinned) != 0);
            CHECK((hfix.host_cache->flags(*hc1) & hostcache::HostCache::Flag::duplicate) != 0);
        }
        // Host class has 4 slots, 3 resident (one pinned loaned copy) and 1 free: free_unpinned == floor (1).
        REQUIRE(hfix.host_cache->find(0, 2).has_value());
        REQUIRE(hfix.host_cache->find(0, 3).has_value());
        REQUIRE_FALSE(hfix.host_cache->find(0, 0).has_value());

        // Permanent promotion of Host-resident expert 2 replacing unique victim 0 needs a D2H demotion slot.
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{2, 0, 2, /*replaces=*/0, /*card=*/0, false, /*loaned=*/false});
            cache.apply(d);
            const auto res = wait_commit_results(cache, 1);
            REQUIRE(res[0].status == placement::Result::Status::done);
        }
        CHECK(cache.stats().d2h_demotion_bytes == total);
        CHECK(cache.slot(0, 2).rank == 0);
        CHECK(cache.slot(0, 0).rank == -1);
        // The loaned expert's Host copy stayed resident and pinned; the unpinned duplicate expert 3 was reclaimed.
        const auto hc1_after = hfix.host_cache->find(0, 1);
        REQUIRE(hc1_after.has_value());
        if (!(hc1_after)) {
            std::abort();
        }
        CHECK(hfix.host_cache->state(*hc1_after) == hostcache::HostCache::State::resident);
        CHECK((hfix.host_cache->flags(*hc1_after) & hostcache::HostCache::Flag::pinned) != 0);
        if (!hc_before || !hc1_after) {
            std::abort();
        }
        CHECK(std::equal(hc_before->data, hc_before->data + total, hc1_after->data));
        CHECK_FALSE(hfix.host_cache->find(0, 3).has_value());
        const auto demoted0 = hfix.host_cache->find(0, 0);
        REQUIRE(demoted0.has_value());
        if (!(demoted0)) {
            std::abort();
        }
        CHECK(hfix.host_cache->state(*demoted0) == hostcache::HostCache::State::resident);

        // Detaching the loaned pool releases the retained Host pin and clears the duplicate/hot flag, so the
        // Host copy is no longer reclaimable as a backup duplicate after the VRAM mapping is gone.
        cache.detach_loaned_pool();
        CHECK_FALSE(cache.loaned_pool().lookup(0, 1).has_value());
        const auto hc1_detached = hfix.host_cache->find(0, 1);
        REQUIRE(hc1_detached.has_value());
        if (!(hc1_detached)) {
            std::abort();
        }
        CHECK((hfix.host_cache->flags(*hc1_detached) & hostcache::HostCache::Flag::pinned) == 0);
        CHECK((hfix.host_cache->flags(*hc1_detached) & hostcache::HostCache::Flag::duplicate) == 0);
    }

    TEST_CASE("ExpertCache EP4 residency, Commit visibility, Event::query deferral, generation IDs, cancel, freeze") {
        const std::array<std::size_t, 3> slices{8192, 4096, 8192};
        const std::size_t total = slices[0] + slices[1] + slices[2];
        HostCacheFixture hfix(2, 8, slices, /*slots=*/10, /*floor=*/1);
        for (int e = 0; e < 6; ++e) {
            hfix.prefetch_resident(placement::kFirstPrefetchId + static_cast<std::uint32_t>(e), 0, e);
        }

        model::ExpertSlotTable table = make_host_slot_table(4, 2, 8, /*slots_per_rank_layer=*/2, slices);
        FakeSlotWriter writer;
        for (int r = 0; r < 4; ++r) {
            for (int l = 0; l < 2; ++l) {
                for (int s = 0; s < 2; ++s) {
                    writer.init_slot(r, l, s, slices);
                }
            }
        }
        writer.set_defer_ready(true);

        PromotionPacingGate gate;
        ExpertCacheConfig cfg{};
        cfg.promotion_chunk_bytes = 4096;
        ExpertCache cache(table, writer, hfix.host_cache.get(), nullptr, gate, cfg);

        // Promote expert 0 on rank 1 and expert 1 on rank 3.
        placement::Decisions d1{};
        d1.promote.push_back(placement::Promotion{1, 0, 0, -1, /*card=*/1});
        d1.promote.push_back(placement::Promotion{2, 0, 1, -1, /*card=*/3});
        cache.apply(d1);

        // Before Event::query() becomes ready, commit() returns nothing and experts stay Cold.
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        CHECK(cache.commit().empty());
        CHECK(cache.slot(0, 0).rank == -1);
        CHECK(cache.slot(0, 1).rank == -1);

        // Release rank 1 event only -> only expert 0 commits at step begin.
        writer.release_ready(1, 1);
        const auto r1 = wait_commit_results(cache, 1);
        CHECK(r1[0].id == 1);
        CHECK(r1[0].status == placement::Result::Status::done);
        CHECK(r1[0].bytes == total);
        CHECK(cache.slot(0, 0).rank == 1);
        CHECK(cache.slot(0, 0).slot == 0);
        CHECK(cache.slot_generation(1, 0, 0) == 1);
        CHECK(cache.slot(0, 1).rank == -1);

        // Release rank 3 event -> expert 1 commits on rank 3.
        writer.release_ready(3, 2);
        const auto r2 = wait_commit_results(cache, 1);
        CHECK(r2[0].id == 2);
        CHECK(r2[0].status == placement::Result::Status::done);
        CHECK(cache.slot(0, 1).rank == 3);
        CHECK(cache.slot(0, 1).slot == 0);
        CHECK(cache.slot_generation(3, 0, 0) == 1);

        // Reject already-hot expert and missing-victim replacement.
        writer.set_defer_ready(false);
        placement::Decisions rej{};
        rej.promote.push_back(placement::Promotion{3, 0, 0, -1, 1});  // already hot
        rej.promote.push_back(placement::Promotion{4, 0, 2, 7, 1});   // victim 7 not hot
        cache.apply(rej);
        const auto rej_res = cache.commit();
        REQUIRE(rej_res.size() == 2);
        CHECK(rej_res[0].status == placement::Result::Status::cancelled);
        CHECK(rej_res[1].status == placement::Result::Status::cancelled);
        CHECK(cache.stats().rejected == 2);

        // Evict expert 0 on rank 1, then promote expert 2 into freed slot 0 -> generation increments to 2.
        placement::Decisions ev{};
        ev.evict.push_back(placement::Eviction{0, 0, 1});
        cache.apply(ev);
        CHECK(cache.slot(0, 0).rank == 1);  // visible until commit()
        CHECK(cache.commit().empty());
        CHECK(cache.slot(0, 0).rank == -1);
        CHECK(cache.stats().evictions == 1);

        placement::Decisions p2{};
        p2.promote.push_back(placement::Promotion{5, 0, 2, -1, 1});
        cache.apply(p2);
        const auto r5 = wait_commit_results(cache, 1);
        CHECK(r5[0].status == placement::Result::Status::done);
        CHECK(cache.slot(0, 2).rank == 1);
        CHECK(cache.slot(0, 2).slot == 0);
        CHECK(cache.slot_generation(1, 0, 0) == 2);

        // Pause writes, queue promotion + cancel while queued, then freeze.
        cache.pause_writes();
        placement::Decisions q{};
        q.promote.push_back(placement::Promotion{6, 0, 3, -1, 2});
        q.promote.push_back(placement::Promotion{7, 0, 4, -1, 2});
        cache.apply(q);
        placement::Decisions c{};
        c.cancel.push_back(7);
        cache.apply(c);
        cache.freeze();
        cache.resume_writes();

        const auto fin = wait_commit_results(cache, 2);
        for (const auto& r : fin) {
            CHECK(r.status == placement::Result::Status::cancelled);
        }
        CHECK(cache.slot(0, 3).rank == -1);
        CHECK(cache.slot(0, 4).rank == -1);

        // Any decision after freeze is rejected.
        placement::Decisions after_freeze{};
        after_freeze.promote.push_back(placement::Promotion{8, 0, 5, -1, 0});
        cache.apply(after_freeze);
        const auto af_res = cache.commit();
        REQUIRE(af_res.size() == 1);
        CHECK(af_res[0].status == placement::Result::Status::cancelled);
        CHECK(cache.stats().rejected == 3);
    }

    TEST_CASE("ExpertCache exclusive D2H demotion: unique victim vs Tail Duplicate skip vs lease failure") {
        const std::array<std::size_t, 3> slices{4096, 4096, 4096};
        const std::size_t total = slices[0] + slices[1] + slices[2];
        HostCacheFixture hfix(1, 6, slices, /*slots=*/4, /*floor=*/1);

        // Prefetch experts 1, 2, 3 into HostCache. Expert 0 will be a UNIQUE VRAM resident (absent from HostCache).
        hfix.prefetch_resident(placement::kFirstPrefetchId + 1, 0, 1);
        hfix.prefetch_resident(placement::kFirstPrefetchId + 2, 0, 2);
        hfix.prefetch_resident(placement::kFirstPrefetchId + 3, 0, 3);
        // Mark expert 2 as a Tail Duplicate so its RAM copy stays resident even when promoted to VRAM.
        hfix.host_cache->tail_set(0, 2);

        // 1-rank table with 2 slots on layer 0: pre-populate slot 0 with unique expert 0.
        model::ExpertSlotTable table = make_host_slot_table(1, 1, 6, /*slots_per_rank_layer=*/2, slices);
        table.map[0] = model::ExpertSlot{0, 0};
        table.pools[0][0].expert_ids[0] = 0;

        FakeSlotWriter writer;
        writer.init_slot(0, 0, 0, slices);
        writer.init_slot(0, 0, 1, slices);
        const auto unique_bytes = make_pattern_bytes(total, 99);
        writer.set_slot_bytes(0, 0, 0, 0, {unique_bytes.data(), slices[0]});
        writer.set_slot_bytes(0, 0, 1, 0, {unique_bytes.data() + slices[0], slices[1]});
        writer.set_slot_bytes(0, 0, 2, 0, {unique_bytes.data() + slices[0] + slices[1], slices[2]});

        std::vector<std::string> warnings;
        PromotionPacingGate gate;
        ExpertCacheConfig cfg{};
        cfg.promotion_chunk_bytes = 4096;
        cfg.enable_d2h_demotion = true;
        cfg.copies_feed_promotions = true;
        cfg.warn = [&](std::string_view code, std::string_view) { warnings.emplace_back(code); };

        ExpertCache cache(table, writer, hfix.host_cache.get(), nullptr, gate, cfg);
        REQUIRE_FALSE(hfix.host_cache->find(0, 0).has_value());

        // 1) Promote expert 1 replacing UNIQUE VRAM victim 0: must D2H demote victim 0 into HostCache!
        //    Wait: HostCache has 4 slots (floor=1) and 3 occupied (1, 2, 3), so free_unpinned == 1 <= floor.
        //    Before promoting 1, free one slot by evicting expert 3 from HostCache so lease_for_demotion succeeds.
        {
            placement::Decisions hd{};
            hd.host_evict.push_back(placement::ExpertRef{0, 3});
            hfix.host_cache->apply(hd);
        }
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{10, 0, 1, /*replaces=*/0, 0});
            cache.apply(d);
            const auto res = wait_commit_results(cache, 1);
            REQUIRE(res[0].status == placement::Result::Status::done);
        }

        CHECK(cache.stats().d2h_demotion_bytes == total);
        CHECK(cache.stats().h2d_promotion_bytes == total);
        CHECK(cache.stats().ssd_promotion_bytes == 0);
        CHECK(cache.stats().from_host == 1);
        CHECK(cache.slot(0, 1).rank == 0);
        CHECK(cache.slot(0, 0).rank == -1);

        // Victim 0 must now be Resident in HostCache (not duplicate) with byte-exact demoted contents!
        const auto demoted = hfix.host_cache->find(0, 0);
        REQUIRE(demoted.has_value());
        if (!(demoted)) {
            std::abort();
        }
        CHECK(hfix.host_cache->state(*demoted) == hostcache::HostCache::State::resident);
        CHECK((hfix.host_cache->flags(*demoted) & hostcache::HostCache::Flag::duplicate) == 0);
        CHECK(std::equal(unique_bytes.begin(), unique_bytes.end(), demoted->data));

        // Exclusive-tier GC reclaimed non-tail RAM Duplicate of promoted expert 1!
        CHECK_FALSE(hfix.host_cache->find(0, 1).has_value());

        // 2) Promote Tail Duplicate expert 2 (no replacement): RAM Tail Duplicate MUST stay intact with duplicate|tail!
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{11, 0, 2, -1, 0});
            cache.apply(d);
            const auto res = wait_commit_results(cache, 1);
            REQUIRE(res[0].status == placement::Result::Status::done);
        }
        const auto tail_slot = hfix.host_cache->find(0, 2);
        REQUIRE(tail_slot.has_value());
        if (!(tail_slot)) {
            std::abort();
        }
        CHECK(hfix.host_cache->state(*tail_slot) == hostcache::HostCache::State::resident);
        CHECK((hfix.host_cache->flags(*tail_slot) & hostcache::HostCache::Flag::tail) != 0);
        CHECK((hfix.host_cache->flags(*tail_slot) & hostcache::HostCache::Flag::duplicate) != 0);

        // 3) Re-promote previously-demoted expert 0 replacing Tail Duplicate expert 2 (in-place, zero spare slots!):
        //    Victim 2 already has a resident Tail Duplicate in HostCache -> SKIP D2H (d2h_demotion_bytes unchanged)!
        //    Re-promotion of expert 0 reads from HostCache -> ssd_promotion_bytes == 0!
        const std::uint64_t d2h_before = cache.stats().d2h_demotion_bytes;
        const std::uint64_t gen_before = cache.slot_generation(0, 0, cache.slot(0, 2).slot);
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{12, 0, 0, /*replaces=*/2, 0});
            cache.apply(d);
            const auto res = wait_commit_results(cache, 1);
            REQUIRE(res[0].status == placement::Result::Status::done);
        }
        CHECK(cache.stats().d2h_demotion_bytes == d2h_before);  // skipped D2H!
        CHECK(cache.stats().ssd_promotion_bytes == 0);
        CHECK(cache.slot(0, 0).rank == 0);
        CHECK(cache.slot(0, 2).rank == -1);
        CHECK(cache.slot_generation(0, 0, cache.slot(0, 0).slot) == gen_before + 1);
        // Expert 2's duplicate flag was cleared on eviction while its RAM Tail copy remains resident.
        const auto tail_after = hfix.host_cache->find(0, 2);
        REQUIRE(tail_after.has_value());
        if (!(tail_after)) {
            std::abort();
        }
        CHECK((hfix.host_cache->flags(*tail_after) & hostcache::HostCache::Flag::duplicate) == 0);
        // Verify expert 0 bytes in VRAM match original unique_bytes!
        const std::int32_t s0 = cache.slot(0, 0).slot;
        const auto vram_w1 = writer.slot_bytes(0, 0, 0, s0);
        CHECK(std::equal(unique_bytes.begin(), unique_bytes.begin() + slices[0], vram_w1.begin()));

        // 4) Lease failure aborts promotion without dropping unique VRAM victim:
        //    Fill HostCache up to floor with non-duplicate residents (experts 2, 3, 4) so lease_for_demotion fails.
        hfix.prefetch_resident(placement::kFirstPrefetchId + 10, 0, 3);
        hfix.prefetch_resident(placement::kFirstPrefetchId + 11, 0, 4);
        // Now HostCache has 3 residents (2, 3, 4) and floor=1 out of 4 slots -> 0 reclaimable slots!
        // Expert 1 in VRAM is unique (its RAM copy was GC'd earlier). Trying to replace expert 1 with 3 must fail.
        REQUIRE_FALSE(hfix.host_cache->find(0, 1).has_value());
        const auto v1_before = cache.slot(0, 1);
        REQUIRE(v1_before.rank == 0);
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{13, 0, 3, /*replaces=*/1, 0});
            cache.apply(d);
            const auto res = wait_commit_results(cache, 1);
            CHECK(res[0].id == 13);
            CHECK(res[0].status == placement::Result::Status::failed);
        }
        // Unique victim 1 MUST still be resident in VRAM, untouched!
        CHECK(cache.slot(0, 1).rank == v1_before.rank);
        CHECK(cache.slot(0, 1).slot == v1_before.slot);
        CHECK(cache.slot(0, 3).rank == -1);
        CHECK(cache.stats().failed == 1);
        CHECK_FALSE(warnings.empty());
    }

    TEST_CASE("ExpertCache start_initial_load and wait_initial_load populate multiple ranks") {
        const std::array<std::size_t, 3> slices{4096, 4096, 4096};
        HostCacheFixture hfix(1, 6, slices, /*slots=*/8, /*floor=*/1);
        for (int e = 0; e < 4; ++e) {
            hfix.prefetch_resident(placement::kFirstPrefetchId + static_cast<std::uint32_t>(e), 0, e);
        }

        model::ExpertSlotTable table = make_host_slot_table(2, 1, 6, /*slots_per_rank_layer=*/2, slices);
        FakeSlotWriter writer;
        for (int r = 0; r < 2; ++r) {
            for (int s = 0; s < 2; ++s) {
                writer.init_slot(r, 0, s, slices);
            }
        }

        PromotionPacingGate gate;
        ExpertCacheConfig cfg{};
        cfg.promotion_chunk_bytes = 4096;
        ExpertCache cache(table, writer, hfix.host_cache.get(), nullptr, gate, cfg);

        std::vector<placement::CardPlacement> placements(2);
        placements[0].slots = {2};
        placements[0].loads = {
            placement::Promotion{100, 0, 0, -1, 0},
            placement::Promotion{101, 0, 1, -1, 0},
        };
        placements[1].slots = {2};
        placements[1].loads = {
            placement::Promotion{102, 0, 2, -1, 1},
            placement::Promotion{103, 0, 3, -1, 1},
        };

        InitialLoadReport report{};
        std::atomic<bool> callback_ran{false};
        cache.start_initial_load(placements, [&](const InitialLoadReport& rep) {
            report = rep;
            callback_ran.store(true, std::memory_order_release);
        });
        cache.wait_initial_load();

        CHECK(callback_ran.load(std::memory_order_acquire));
        CHECK(report.experts == 4);
        CHECK(report.failed == 0);
        CHECK(cache.slot(0, 0).rank == 0);
        CHECK(cache.slot(0, 1).rank == 0);
        CHECK(cache.slot(0, 2).rank == 1);
        CHECK(cache.slot(0, 3).rank == 1);

        const auto results = cache.commit();
        CHECK(results.size() == 4);
    }

    TEST_CASE("ExpertCache D2H error preserves unique victim and Reader fallback counts ssd_promotion_bytes") {
        const std::array<std::size_t, 3> slices{4096, 4096, 4096};
        const std::size_t total = slices[0] + slices[1] + slices[2];
        HostCacheFixture hfix(1, 4, slices, /*slots=*/4, /*floor=*/1);
        hfix.prefetch_resident(placement::kFirstPrefetchId + 1, 0, 1);

        // 1-slot layer (zero spare) with unique VRAM victim 0.
        model::ExpertSlotTable table = make_host_slot_table(1, 1, 4, /*slots_per_rank_layer=*/1, slices);
        table.map[0] = model::ExpertSlot{0, 0};
        table.pools[0][0].expert_ids[0] = 0;

        FakeSlotWriter writer;
        writer.init_slot(0, 0, 0, slices);
        const auto v0_bytes = make_pattern_bytes(total, 123);
        writer.set_slot_bytes(0, 0, 0, 0, {v0_bytes.data(), slices[0]});
        writer.set_slot_bytes(0, 0, 1, 0, {v0_bytes.data() + slices[0], slices[1]});
        writer.set_slot_bytes(0, 0, 2, 0, {v0_bytes.data() + slices[0] + slices[1], slices[2]});
        writer.set_fail_d2h(true);

        amiom::test::TempDir tmp;
        const std::filesystem::path fake_pack = tmp.path("coded.gguf");
        const std::size_t file_size = 4 * total;
        const int fd = ::open(fake_pack.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
        REQUIRE(fd >= 0);
        REQUIRE(::ftruncate(fd, static_cast<off_t>(file_size)) == 0);
        ::close(fd);

        const auto pack_bytes = make_pattern_bytes(file_size, 202);
        reader::ReaderFiles files{};
        files.coded = {fake_pack};
        files.disk_of = [](const std::filesystem::path&) { return std::string("nvme0n1"); };
        files.part_io = [&](const reader::PartRead& p) {
            std::memcpy(p.dst.data(), pack_bytes.data() + p.offset, p.dst.size());
        };
        reader::ReaderConfig rcfg{};
        rcfg.depth = {{"nvme0n1", 2}};
        reader::Reader reader(files, rcfg);

        const std::uint32_t fid = reader::file_id(reader::Pack::coded, 0);
        std::vector<std::array<FileRange, 3>> records(4);
        for (int e = 0; e < 4; ++e) {
            const std::uint64_t base = static_cast<std::uint64_t>(e) * total;
            records[static_cast<std::size_t>(e)] = {
                FileRange{fid, base, slices[0]},
                FileRange{fid, base + slices[0], slices[1]},
                FileRange{fid, base + slices[0] + slices[1], slices[2]},
            };
        }

        PromotionPacingGate gate;
        ExpertCacheConfig cfg{};
        cfg.promotion_chunk_bytes = 4096;
        ExpertCache cache(table, writer, hfix.host_cache.get(), &reader, gate, cfg, records);

        // Injected D2H error aborts before H2D starts -> victim 0 remains untouched in VRAM!
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{1, 0, 1, /*replaces=*/0, 0});
            cache.apply(d);
            const auto res = wait_commit_results(cache, 1);
            CHECK(res[0].status == placement::Result::Status::failed);
        }
        CHECK(cache.slot(0, 0).rank == 0);
        CHECK(cache.slot(0, 0).slot == 0);
        CHECK(cache.slot(0, 1).rank == -1);
        CHECK_FALSE(hfix.host_cache->find(0, 0).has_value());
        const auto preserved = writer.slot_bytes(0, 0, 0, 0);
        CHECK(std::equal(v0_bytes.begin(), v0_bytes.begin() + slices[0], preserved.begin()));

        // Re-enable D2H and promote offline expert 3 (not in HostCache) via Reader fallback.
        writer.set_fail_d2h(false);
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{2, 0, 3, /*replaces=*/0, 0});
            cache.apply(d);
            const auto res = wait_commit_results(cache, 1);
            REQUIRE(res[0].status == placement::Result::Status::done);
        }
        CHECK(cache.slot(0, 3).rank == 0);
        CHECK(cache.slot(0, 0).rank == -1);
        CHECK(cache.stats().ssd_promotion_bytes == total);
        CHECK(cache.stats().h2d_promotion_bytes == total);
        CHECK(cache.stats().d2h_demotion_bytes == total);
        CHECK(cache.stats().from_host == 0);
        const auto w1_e3 = writer.slot_bytes(0, 0, 0, 0);
        CHECK(std::equal(w1_e3.begin(), w1_e3.end(), pack_bytes.begin() + 3 * total));
    }

    TEST_CASE(
        "ExpertCache spare-slot promotion reserves victim slot against concurrent eviction and double targeting") {
        const std::array<std::size_t, 3> slices{4096, 4096, 4096};
        HostCacheFixture hfix(1, 6, slices, /*slots=*/6, /*floor=*/1);
        hfix.prefetch_resident(placement::kFirstPrefetchId + 1, 0, 1);
        hfix.prefetch_resident(placement::kFirstPrefetchId + 2, 0, 2);
        hfix.prefetch_resident(placement::kFirstPrefetchId + 3, 0, 3);

        // 1-rank, 3 slots on layer 0: slot 0 holds unique victim 0; slots 1 and 2 are free spares.
        model::ExpertSlotTable table = make_host_slot_table(1, 1, 6, /*slots_per_rank_layer=*/3, slices);
        table.map[0] = model::ExpertSlot{0, 0};
        table.pools[0][0].expert_ids[0] = 0;

        FakeSlotWriter writer;
        for (int s = 0; s < 3; ++s) {
            writer.init_slot(0, 0, s, slices);
        }
        writer.set_defer_ready(true);

        PromotionPacingGate gate;
        ExpertCacheConfig cfg{};
        cfg.promotion_chunk_bytes = 4096;
        ExpertCache cache(table, writer, hfix.host_cache.get(), nullptr, gate, cfg);

        // Start spare-slot promotion 10 replacing victim 0 (uses spare slot 1).
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{10, 0, 1, /*replaces=*/0, 0});
            cache.apply(d);
        }

        // While promotion 10 is in flight (not yet ready):
        // (1) A second promotion targeting the same victim 0 must be rejected immediately without taking spare slot 2.
        // (2) An explicit eviction of victim 0 must be blocked until promotion 10 settles.
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{11, 0, 2, /*replaces=*/0, 0});
            d.evict.push_back(placement::Eviction{0, 0, 0});
            cache.apply(d);
        }
        const auto mid_res = cache.commit();
        REQUIRE(mid_res.size() == 1);
        CHECK(mid_res[0].id == 11);
        CHECK(mid_res[0].status == placement::Result::Status::cancelled);
        CHECK(cache.stats().rejected == 1);
        CHECK(cache.slot(0, 0).rank == 0);
        CHECK(cache.slot(0, 0).slot == 0);

        // Fail promotion 10 via pause + cancel? No, let's release ready on a failed H2D case separately,
        // and first verify that cancelling/failing releases the victim reservation:
        // Release ready for 10 so it commits normally and evicts victim 0.
        writer.release_ready(0, 10);
        const auto r10 = wait_commit_results(cache, 1);
        REQUIRE(r10[0].id == 10);
        CHECK(r10[0].status == placement::Result::Status::done);
        CHECK(cache.slot(0, 0).rank == -1);
        CHECK(cache.slot(0, 1).rank == 0);
        CHECK(cache.slot(0, 1).slot == 1);

        // Now verify reservation release on failed/cancelled spare-slot promotion:
        // Victim is now expert 1 (at slot 1, unique because its RAM duplicate was GC'd).
        // Pause writes, queue promotion 12 replacing victim 1, then cancel 12 -> reservation released.
        // pause_writes() only gates SlotWriter calls (not worker queue pops), so cancellation may
        // settle either synchronously on the queued path or asynchronously on the in_flight path.
        cache.pause_writes();
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{12, 0, 2, /*replaces=*/1, 0});
            cache.apply(d);
            placement::Decisions c{};
            c.cancel.push_back(12);
            cache.apply(c);
        }
        cache.resume_writes();
        const auto r12 = wait_commit_results(cache, 1);
        CHECK(r12[0].id == 12);
        CHECK(r12[0].status == placement::Result::Status::cancelled);
        CHECK(cache.slot(0, 1).rank == 0);

        // Now a subsequent promotion 13 replacing victim 1 must succeed (not rejected as still reserved)!
        writer.set_defer_ready(false);
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{13, 0, 3, /*replaces=*/1, 0});
            cache.apply(d);
            const auto r13 = wait_commit_results(cache, 1);
            REQUIRE(r13[0].id == 13);
            CHECK(r13[0].status == placement::Result::Status::done);
        }
        CHECK(cache.slot(0, 1).rank == -1);
        CHECK(cache.slot(0, 3).rank == 0);
    }

    TEST_CASE("ExpertCache failed or frozen promotion after D2H does not leak non-duplicate HostCache resident") {
        const std::array<std::size_t, 3> slices{4096, 4096, 4096};
        // HostCache with 3 slots (floor=1): 1 resident (expert 1), leaving exactly 1 leasable slot above floor!
        HostCacheFixture hfix(1, 4, slices, /*slots=*/3, /*floor=*/1);
        hfix.prefetch_resident(placement::kFirstPrefetchId + 1, 0, 1);

        // 2 slots on layer 0: slot 0 holds unique VRAM victim 0; slot 1 is a free spare slot.
        model::ExpertSlotTable table = make_host_slot_table(1, 1, 4, /*slots_per_rank_layer=*/2, slices);
        table.map[0] = model::ExpertSlot{0, 0};
        table.pools[0][0].expert_ids[0] = 0;

        FakeSlotWriter writer;
        writer.init_slot(0, 0, 0, slices);
        writer.init_slot(0, 0, 1, slices);
        writer.set_fail_h2d(true);  // D2H succeeds, H2D fails.

        PromotionPacingGate gate;
        ExpertCacheConfig cfg{};
        cfg.promotion_chunk_bytes = 4096;
        ExpertCache cache(table, writer, hfix.host_cache.get(), nullptr, gate, cfg);

        // 1) H2D fails after D2H completed on a spare-slot promotion.
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{20, 0, 1, /*replaces=*/0, 0});
            cache.apply(d);
            const auto res = wait_commit_results(cache, 1);
            REQUIRE(res[0].id == 20);
            CHECK(res[0].status == placement::Result::Status::failed);
        }
        // Victim 0 stays Hot in VRAM and MUST NOT be left as a non-duplicate resident in HostCache.
        CHECK(cache.slot(0, 0).rank == 0);
        CHECK(cache.slot(0, 0).slot == 0);
        CHECK(cache.slot(0, 1).rank == -1);
        CHECK_FALSE(hfix.host_cache->find(0, 0).has_value());

        // 2) Because the HostCache slot was returned (not leaked), a retry after clearing fail_h2d can lease again,
        //    and freezing before commit() also keeps victim 0 Hot without leaking a non-duplicate HostCache resident.
        writer.set_fail_h2d(false);
        writer.set_defer_ready(true);
        std::atomic<int> h2d_count{0};
        writer.set_on_h2d([&](const TransferOp&) { h2d_count.fetch_add(1, std::memory_order_acq_rel); });
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{21, 0, 1, /*replaces=*/0, 0});
            cache.apply(d);
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (h2d_count.load(std::memory_order_acquire) < 3 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        REQUIRE(h2d_count.load(std::memory_order_acquire) == 3);

        cache.freeze();
        writer.release_ready(0, 21);
        const auto r21 = wait_commit_results(cache, 1);
        REQUIRE(r21[0].id == 21);
        CHECK(r21[0].status == placement::Result::Status::cancelled);
        CHECK(cache.slot(0, 0).rank == 0);
        CHECK(cache.slot(0, 0).slot == 0);
        CHECK(cache.slot(0, 1).rank == -1);
        CHECK_FALSE(hfix.host_cache->find(0, 0).has_value());
    }

    TEST_CASE("ExpertCache zero-spare in_place promotion evicts victim and commits demotion before write_h2d") {
        const std::array<std::size_t, 3> slices{4096, 4096, 4096};
        const std::size_t total = slices[0] + slices[1] + slices[2];
        HostCacheFixture hfix(1, 5, slices, /*slots=*/6, /*floor=*/1);
        hfix.prefetch_resident(placement::kFirstPrefetchId + 1, 0, 1);
        hfix.prefetch_resident(placement::kFirstPrefetchId + 2, 0, 2);
        hfix.host_cache->tail_set(0, 2);

        // Zero-spare layer: 1 slot on rank 0, layer 0, initially holding unique VRAM victim 0.
        model::ExpertSlotTable table = make_host_slot_table(1, 1, 5, /*slots_per_rank_layer=*/1, slices);
        table.map[0] = model::ExpertSlot{0, 0};
        table.pools[0][0].expert_ids[0] = 0;

        FakeSlotWriter writer;
        writer.init_slot(0, 0, 0, slices);
        const auto v0_bytes = make_pattern_bytes(total, 55);
        writer.set_slot_bytes(0, 0, 0, 0, {v0_bytes.data(), slices[0]});
        writer.set_slot_bytes(0, 0, 1, 0, {v0_bytes.data() + slices[0], slices[1]});
        writer.set_slot_bytes(0, 0, 2, 0, {v0_bytes.data() + slices[0] + slices[1], slices[2]});
        writer.set_defer_ready(true);

        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool block_h2d = true;
        std::atomic<int> h2d_entered{0};
        std::atomic<int> h2d_done{0};
        std::atomic<int> d2h_done{0};

        writer.set_on_d2h([&](const TransferOp&) { d2h_done.fetch_add(1, std::memory_order_acq_rel); });
        writer.set_before_h2d([&](const TransferOp&) {
            h2d_entered.fetch_add(1, std::memory_order_acq_rel);
            std::unique_lock lock(gate_mu);
            gate_cv.wait(lock, [&] { return !block_h2d; });
        });
        writer.set_on_h2d([&](const TransferOp&) { h2d_done.fetch_add(1, std::memory_order_acq_rel); });

        PromotionPacingGate gate;
        ExpertCacheConfig cfg{};
        cfg.promotion_chunk_bytes = 4096;
        ExpertCache cache(table, writer, hfix.host_cache.get(), nullptr, gate, cfg);
        struct UnblockOnExit {
            std::mutex& mu;
            std::condition_variable& cv;
            bool& blocked;
            ~UnblockOnExit() {
                {
                    const std::lock_guard lock(mu);
                    blocked = false;
                }
                cv.notify_all();
            }
        } unblock_guard{gate_mu, gate_cv, block_h2d};

        const auto wait_for = [](auto pred) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!pred() && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            REQUIRE(pred());
        };

        // Part A: Zero-spare replacement of UNIQUE victim 0 with expert 1 (must stage D2H -> commit_demotion -> H2D).
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{30, 0, 1, /*replaces=*/0, 0});
            cache.apply(d);
        }

        // Wait for Phase 1 D2H to finish all 3 chunks while Phase 1 E_ready is deferred.
        wait_for([&] { return d2h_done.load(std::memory_order_acquire) == 3; });
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

        // Before Phase 1 commits: victim 0 stays read-only Hot, HostCache slot is still loading, and ZERO H2D ran!
        CHECK(cache.commit().empty());
        CHECK(cache.slot(0, 0).rank == 0);
        CHECK(cache.slot(0, 0).slot == 0);
        CHECK(cache.slot(0, 1).rank == -1);
        CHECK(h2d_entered.load(std::memory_order_acquire) == 0);
        {
            const auto hc0 = hfix.host_cache->find(0, 0);
            REQUIRE(hc0.has_value());
            if (!(hc0)) {
                std::abort();
            }
            CHECK(hfix.host_cache->state(*hc0) == hostcache::HostCache::State::loading);
        }

        // Release Phase 1 E_ready and commit(): commits demotion(true), evicts victim 0, records E_free, launches H2D.
        writer.release_ready(0, 30);
        wait_for([&] {
            (void)cache.commit();
            return h2d_entered.load(std::memory_order_acquire) >= 1;
        });

        // While Phase 2 write_h2d is blocked BEFORE writing byte 0 into victim.slot:
        // victim 0 is NOT Hot in ExpertSlotTable, commit_demotion(true) already ran, and E_free was recorded!
        CHECK(cache.slot(0, 0).rank == -1);
        CHECK(cache.slot(0, 1).rank == -1);
        CHECK_FALSE(writer.record_free_calls().empty());
        {
            const auto hc0 = hfix.host_cache->find(0, 0);
            REQUIRE(hc0.has_value());
            if (!(hc0)) {
                std::abort();
            }
            CHECK(hfix.host_cache->state(*hc0) == hostcache::HostCache::State::resident);
            CHECK((hfix.host_cache->flags(*hc0) & hostcache::HostCache::Flag::duplicate) == 0);
            CHECK(std::equal(v0_bytes.begin(), v0_bytes.end(), hc0->data));
        }

        // Unblock Phase 2 H2D, wait for all 3 chunks, release Phase 2 E_ready, and commit.
        {
            const std::lock_guard lock(gate_mu);
            block_h2d = false;
        }
        gate_cv.notify_all();
        wait_for([&] { return h2d_done.load(std::memory_order_acquire) == 3; });
        CHECK(cache.slot(0, 0).rank == -1);
        CHECK(cache.slot(0, 1).rank == -1);

        writer.release_ready(0, 30);
        const auto r30 = wait_commit_results(cache, 1);
        REQUIRE(r30[0].id == 30);
        CHECK(r30[0].status == placement::Result::Status::done);
        CHECK(cache.slot(0, 1).rank == 0);
        CHECK(cache.slot(0, 1).slot == 0);
        CHECK(cache.slot_generation(0, 0, 0) == 2);
        CHECK(cache.slot(0, 0).rank == -1);

        // Part B: Zero-spare replacement of a victim ALREADY resident in HostCache (Tail Duplicate 2 -> no D2H).
        // First move Tail Duplicate 2 into slot 0 (replacing unique 1).
        writer.set_defer_ready(false);
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{31, 0, 2, /*replaces=*/1, 0});
            cache.apply(d);
            const auto r31 = wait_commit_results(cache, 1);
            REQUIRE(r31[0].status == placement::Result::Status::done);
        }
        REQUIRE(cache.slot(0, 2).rank == 0);
        REQUIRE(hfix.host_cache->find(0, 2).has_value());

        // Now replace Tail Duplicate 2 with expert 0 (resident in HostCache) on zero-spare slot 0.
        {
            const std::lock_guard lock(gate_mu);
            block_h2d = true;
        }
        h2d_entered.store(0, std::memory_order_release);
        h2d_done.store(0, std::memory_order_release);
        writer.set_defer_ready(true);
        const std::size_t free_calls_before = writer.record_free_calls().size();
        const std::uint64_t d2h_bytes_before = cache.stats().d2h_demotion_bytes;

        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{32, 0, 0, /*replaces=*/2, 0});
            cache.apply(d);
        }
        wait_for([&] { return h2d_entered.load(std::memory_order_acquire) >= 1; });

        // Before byte 0 of write_h2d lands: victim 2 is already evicted from ExpertSlotTable and E_free recorded!
        CHECK(cache.slot(0, 2).rank == -1);
        CHECK(cache.slot(0, 0).rank == -1);
        CHECK(writer.record_free_calls().size() > free_calls_before);
        const auto found_02 = hfix.host_cache->find(0, 2);
        REQUIRE(found_02.has_value());
        if (!found_02) {
            std::abort();
        }
        CHECK((hfix.host_cache->flags(*found_02) & hostcache::HostCache::Flag::duplicate) == 0);

        {
            const std::lock_guard lock(gate_mu);
            block_h2d = false;
        }
        gate_cv.notify_all();
        wait_for([&] { return h2d_done.load(std::memory_order_acquire) == 3; });
        writer.release_ready(0, 32);
        const auto r32 = wait_commit_results(cache, 1);
        REQUIRE(r32[0].status == placement::Result::Status::done);
        CHECK(cache.stats().d2h_demotion_bytes == d2h_bytes_before);
        CHECK(cache.slot(0, 0).rank == 0);
        CHECK(cache.slot(0, 0).slot == 0);
        CHECK(cache.slot_generation(0, 0, 0) == 4);

        // Part C: Cancelling zero-spare unique-victim promotion while Phase 1 D2H awaits E_ready keeps victim Hot.
        // Expert 0 is now unique in VRAM (its HostCache copy was GC'd on commit 32).
        REQUIRE_FALSE(hfix.host_cache->find(0, 0).has_value());
        d2h_done.store(0, std::memory_order_release);
        h2d_entered.store(0, std::memory_order_release);
        writer.set_defer_ready(true);
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{33, 0, 2, /*replaces=*/0, 0});
            cache.apply(d);
        }
        wait_for([&] { return d2h_done.load(std::memory_order_acquire) == 3; });
        {
            placement::Decisions c{};
            c.cancel.push_back(33);
            cache.apply(c);
        }
        writer.release_ready(0, 33);
        const auto r33 = wait_commit_results(cache, 1);
        REQUIRE(r33[0].id == 33);
        CHECK(r33[0].status == placement::Result::Status::cancelled);
        CHECK(h2d_entered.load(std::memory_order_acquire) == 0);
        CHECK(cache.slot(0, 0).rank == 0);
        CHECK(cache.slot(0, 0).slot == 0);
        CHECK_FALSE(hfix.host_cache->find(0, 0).has_value());
    }

    TEST_CASE("PromotionPipeline drains in-flight Reader requests when H2D throws") {
        constexpr std::size_t kChunk = std::size_t{16} * 1024;
        const std::array<std::size_t, 3> slices{std::size_t{32} * 1024, std::size_t{32} * 1024, std::size_t{32} * 1024};
        const std::size_t total = slices[0] + slices[1] + slices[2];
        const auto file_bytes = make_pattern_bytes(total, 88);

        amiom::test::TempDir tmp;
        const std::filesystem::path fake_pack = tmp.path("coded.gguf");
        const int fd = ::open(fake_pack.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
        REQUIRE(fd >= 0);
        REQUIRE(::ftruncate(fd, static_cast<off_t>(total)) == 0);
        ::close(fd);

        std::mutex io_mu;
        std::condition_variable io_cv;
        int slow_reads_entered = 0;
        bool h2d_started = false;
        std::atomic<int> in_flight_reads{0};
        std::atomic<int> slow_reads_completed{0};

        reader::ReaderFiles files{};
        files.coded = {fake_pack};
        files.disk_of = [](const std::filesystem::path&) { return std::string("nvme0n1"); };
        files.part_io = [&](const reader::PartRead& p) {
            in_flight_reads.fetch_add(1, std::memory_order_acq_rel);
            struct Dec {
                std::atomic<int>& n;
                ~Dec() { n.fetch_sub(1, std::memory_order_acq_rel); }
            } dec{in_flight_reads};

            if (p.offset > 0) {
                {
                    std::unique_lock lock(io_mu);
                    ++slow_reads_entered;
                    io_cv.notify_all();
                    io_cv.wait_for(lock, std::chrono::seconds(2), [&] { return h2d_started; });
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
                slow_reads_completed.fetch_add(1, std::memory_order_acq_rel);
            }
            REQUIRE(p.offset + p.dst.size() <= file_bytes.size());
            std::memcpy(p.dst.data(), file_bytes.data() + p.offset, p.dst.size());
        };
        reader::ReaderConfig rcfg{};
        rcfg.depth = {{"nvme0n1", 4}};
        reader::Reader reader(files, rcfg);

        FakeSlotWriter writer;
        writer.init_slot(0, 0, 0, slices);
        writer.set_fail_h2d(true);
        writer.set_before_h2d([&](const TransferOp&) {
            {
                std::unique_lock lock(io_mu);
                io_cv.wait_for(lock, std::chrono::seconds(2), [&] { return slow_reads_entered > 0; });
                h2d_started = true;
            }
            io_cv.notify_all();
        });

        PromotionPacingGate gate;
        ExpertCacheConfig cfg{};
        cfg.promotion_chunk_bytes = kChunk;
        detail::PromotionPipeline pipeline(1, cfg, writer, gate, &reader);

        auto job = std::make_shared<detail::PromotionJob>();
        job->id = 40;
        job->rank = 0;
        job->layer = 0;
        job->expert = 1;
        job->target_slot = 0;
        job->applied = detail::Clock::now();
        job->slice_bytes = slices;
        job->has_ssd_ranges = true;
        const std::uint32_t fid = reader::file_id(reader::Pack::coded, 0);
        job->ssd_ranges = {
            FileRange{fid, 0, slices[0]},
            FileRange{fid, slices[0], slices[1]},
            FileRange{fid, slices[0] + slices[1], slices[2]},
        };

        pipeline.push(job);
        const auto finished = wait_pipeline_finished(pipeline, 1);
        CHECK(finished[0].id == 40);
        CHECK(finished[0].status == placement::Result::Status::failed);
        // Every in-flight Reader callback writing into staging_pool MUST have completed before execute_job() returned.
        const int remaining_on_return = in_flight_reads.load(std::memory_order_acquire);
        CHECK(remaining_on_return == 0);
        CHECK(slow_reads_completed.load(std::memory_order_acquire) >= 1);

        // Drain any stragglers before pipeline teardown if the assertion above failed (Red phase safety).
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (in_flight_reads.load(std::memory_order_acquire) > 0 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    TEST_CASE("PromotionPipeline upload hook exception safety and ExpertCache destructor exception guards") {
        const std::array<std::size_t, 3> slices{4096, 4096, 4096};
        const std::size_t total = slices[0] + slices[1] + slices[2];

        // 1) upload(rank, true) throwing must NOT invoke upload(rank, false).
        {
            FakeSlotWriter writer;
            writer.init_slot(0, 0, 0, slices);
            const auto src = make_pattern_bytes(total, 15);
            std::atomic<int> true_calls{0};
            std::atomic<int> false_calls{0};
            PromotionPacingGate gate;
            ExpertCacheConfig cfg{};
            cfg.promotion_chunk_bytes = 4096;
            cfg.upload = [&](int, bool on) {
                if (on) {
                    true_calls.fetch_add(1, std::memory_order_acq_rel);
                    throw std::runtime_error("upload begin failed");
                }
                false_calls.fetch_add(1, std::memory_order_acq_rel);
            };
            detail::PromotionPipeline pipeline(1, cfg, writer, gate, nullptr);

            auto job = std::make_shared<detail::PromotionJob>();
            job->id = 50;
            job->rank = 0;
            job->layer = 0;
            job->expert = 0;
            job->target_slot = 0;
            job->applied = detail::Clock::now();
            job->slice_bytes = slices;
            job->host_src = src.data();

            pipeline.push(job);
            const auto fin = wait_pipeline_finished(pipeline, 1);
            CHECK(fin[0].status == placement::Result::Status::failed);
            CHECK(true_calls.load(std::memory_order_acquire) == 1);
            CHECK(false_calls.load(std::memory_order_acquire) == 0);
        }

        // 1b) upload(rank, false) throwing after a successful upload must not terminate or drop completion.
        {
            FakeSlotWriter writer;
            writer.init_slot(0, 0, 0, slices);
            const auto src = make_pattern_bytes(total, 16);
            std::atomic<int> false_calls{0};
            PromotionPacingGate gate;
            ExpertCacheConfig cfg{};
            cfg.promotion_chunk_bytes = 4096;
            cfg.upload = [&](int, bool on) {
                if (!on) {
                    false_calls.fetch_add(1, std::memory_order_acq_rel);
                    throw std::runtime_error("upload end failed");
                }
            };
            detail::PromotionPipeline pipeline(1, cfg, writer, gate, nullptr);

            auto job = std::make_shared<detail::PromotionJob>();
            job->id = 52;
            job->rank = 0;
            job->layer = 0;
            job->expert = 0;
            job->target_slot = 0;
            job->applied = detail::Clock::now();
            job->slice_bytes = slices;
            job->host_src = src.data();

            pipeline.push(job);
            const auto fin = wait_pipeline_finished(pipeline, 1);
            CHECK(fin[0].status == placement::Result::Status::done);
            CHECK(false_calls.load(std::memory_order_acquire) == 1);
        }

        // 2) ~ExpertCache() throwing in writer->finish() still completes and cleans up HostCache pins/demotions.
        {
            HostCacheFixture hfix(1, 4, slices, /*slots=*/4, /*floor=*/1);
            hfix.prefetch_resident(placement::kFirstPrefetchId + 1, 0, 1);

            model::ExpertSlotTable table = make_host_slot_table(1, 1, 4, /*slots_per_rank_layer=*/2, slices);
            table.map[0] = model::ExpertSlot{0, 0};
            table.pools[0][0].expert_ids[0] = 0;

            FakeSlotWriter writer;
            writer.init_slot(0, 0, 0, slices);
            writer.init_slot(0, 0, 1, slices);
            writer.set_defer_ready(true);
            writer.set_fail_finish(true);

            PromotionPacingGate gate;
            ExpertCacheConfig cfg{};
            cfg.promotion_chunk_bytes = 4096;
            {
                ExpertCache cache(table, writer, hfix.host_cache.get(), nullptr, gate, cfg);
                placement::Decisions d{};
                d.promote.push_back(placement::Promotion{51, 0, 1, /*replaces=*/0, 0});
                cache.apply(d);
                // Destroy cache while promotion 51 is still pending and writer.finish() throws.
            }

            // HostCache pin on expert 1 and demotion lease on victim 0 were both released cleanly!
            const auto hc1 = hfix.host_cache->find(0, 1);
            REQUIRE(hc1.has_value());
            if (!(hc1)) {
                std::abort();
            }
            CHECK((hfix.host_cache->flags(*hc1) & hostcache::HostCache::Flag::pinned) == 0);
            CHECK_FALSE(hfix.host_cache->find(0, 0).has_value());
        }
    }

    TEST_CASE("HysteresisPolicy + HostCache + ExpertCache: full exclusive HostCache demotes with zero warnings") {
        // 2 layers x 8 experts, 1 rank, 3 VRAM slots per layer (2 initial Hot Experts + 1 spare).
        // HostCache: slots=8, reserve_floor=2 -> start_fill populates 6 unique non-Hot experts (3 per layer),
        // leaving free_unpinned == reserve_floor and zero backup duplicates.
        constexpr std::uint16_t kLayers = 2;
        constexpr std::uint16_t kExperts = 8;
        constexpr std::uint32_t kHostSlots = 8;
        constexpr std::uint32_t kFloor = 2;
        const std::array<std::size_t, 3> slices{4096, 4096, 4096};
        const std::size_t total = slices[0] + slices[1] + slices[2];

        HostCacheFixture hfix(kLayers, kExperts, slices, kHostSlots, kFloor);

        const placement::UsageProfile profile = placement::UsageProfile::load({
            .read_only = true,
            .shipped_only = true,
            .layers = kLayers,
            .experts = kExperts,
            .k = 1,
        });

        placement::Budgets budgets{};
        budgets.layers = kLayers;
        budgets.experts = kExperts;
        budgets.picks = 1;
        budgets.cards.push_back({3ULL * 10ULL * kLayers, std::vector<std::uint64_t>(kLayers, 10u)});
        budgets.host.copies_feed_promotions = true;
        budgets.host.bytes = static_cast<std::uint64_t>(kHostSlots) * total;
        budgets.host.classes.push_back(placement::HostClass{total, kHostSlots, kFloor});
        budgets.host.record_class.assign(std::size_t{kLayers} * kExperts, 0);

        placement::StrataConfig strata{};
        strata.heat_scale = 8.0;
        placement::TieredConfig tiered{};
        tiered.tail_keep = 0;  // zero backup duplicates
        placement::HysteresisConfig hcfg{};
        hcfg.exclusive_gc = true;
        hcfg.d2h_demote_unique_victim = true;
        hcfg.recency_protect_tokens = 0;

        placement::HysteresisPolicy policy(strata, tiered, hcfg);
        placement::WarmStartConfig warm{};
        warm.uniform_slots = true;
        const placement::Placement init = policy.initial(budgets, profile, warm);
        REQUIRE(init.cards.size() == 1);
        REQUIRE(init.cards[0].loads.size() == 4);  // 2 Hot Experts per layer
        REQUIRE(init.host_loads.size() == kHostSlots - kFloor);

        // Fill HostCache with the 6 unique non-Hot experts and wait for fill to finish.
        hfix.host_cache->start_fill(init.host_loads, {});
        hfix.host_cache->wait_fill();
        auto hc_init_results = hfix.host_cache->commit_loads();
        REQUIRE(hc_init_results.size() == kHostSlots - kFloor);

        // Populate ExpertSlotTable with the 4 initial unique VRAM residents and distinct byte patterns.
        model::ExpertSlotTable table = make_host_slot_table(1, kLayers, kExperts, /*slots_per_rank_layer=*/3, slices);
        FakeSlotWriter writer;
        for (int l = 0; l < kLayers; ++l) {
            for (int s = 0; s < 3; ++s) {
                writer.init_slot(0, l, s, slices);
            }
        }
        std::array<std::int32_t, kLayers> next_slot{0, 0};
        std::map<std::pair<int, int>, std::vector<std::byte>> initial_vram_bytes;
        std::vector<placement::Result> init_results;
        for (const placement::Promotion& load : init.cards[0].loads) {
            const std::int32_t s = next_slot[load.layer]++;
            table.map[static_cast<std::size_t>(load.layer) * kExperts + static_cast<std::size_t>(load.expert)] =
                model::ExpertSlot{0, s};
            table.pools[0][load.layer].expert_ids[static_cast<std::size_t>(s)] = load.expert;
            const auto bytes =
                make_pattern_bytes(total, static_cast<std::uint32_t>(100 + load.layer * 16 + load.expert));
            writer.set_slot_bytes(0, load.layer, 0, s, {bytes.data(), slices[0]});
            writer.set_slot_bytes(0, load.layer, 1, s, {bytes.data() + slices[0], slices[1]});
            writer.set_slot_bytes(0, load.layer, 2, s, {bytes.data() + slices[0] + slices[1], slices[2]});
            initial_vram_bytes[{load.layer, load.expert}] = bytes;
            REQUIRE_FALSE(hfix.host_cache->find(load.layer, load.expert).has_value());
            init_results.push_back({load.id, placement::Result::Status::done, 0, 0, 0, 0});
        }
        init_results.insert(init_results.end(), hc_init_results.begin(), hc_init_results.end());

        std::vector<std::string> warnings;
        PromotionPacingGate gate;
        ExpertCacheConfig ecfg{};
        ecfg.promotion_chunk_bytes = 4096;
        ecfg.enable_d2h_demotion = true;
        ecfg.copies_feed_promotions = true;
        ecfg.gc_duplicates_on_commit = false;  // matches DeviceBackend: HysteresisPolicy owns exclusive_gc
        ecfg.warn = [&](std::string_view code, std::string_view) { warnings.emplace_back(code); };

        ExpertCache cache(table, writer, hfix.host_cache.get(), nullptr, gate, ecfg);

        // Settle initial loads into policy.
        {
            const placement::Decisions d = policy.tick({placement::Phase::decode, 1, init_results, {}});
            REQUIRE_NOTHROW(hfix.host_cache->check(d));
            hfix.host_cache->apply(d);
            cache.apply(d);
            CHECK(d.promote.empty());
        }

        // Helper: pick one resident HostCache non-Hot candidate per layer and drive a concurrent 2-layer promotion.
        const auto run_decode_step = [&](std::uint16_t layer, placement::Expert expert, std::uint32_t tokens) {
            std::vector<placement::Expert> ex(tokens, expert);
            std::vector<float> wt(tokens, 1.0f);
            std::vector<std::uint8_t> on(tokens, 0);
            policy.observe({1, placement::Phase::decode, 0, tokens, layer, ex, wt, on});
        };

        std::array<placement::Expert, kLayers> cand{-1, -1};
        for (std::uint16_t l = 0; l < kLayers; ++l) {
            for (placement::Expert e = 0; e < static_cast<placement::Expert>(kExperts); ++e) {
                if (cache.slot(l, e).rank < 0 && hfix.host_cache->find(l, e).has_value()) {
                    cand[l] = e;
                    break;
                }
            }
            REQUIRE(cand[l] >= 0);
            run_decode_step(l, cand[l], 20);
        }

        // Tick 1: both layers emit demoting Promotions + 2 pre-evictions on the full exclusive HostCache.
        const placement::Decisions d1 = policy.tick({placement::Phase::decode, 1, {}, {}});
        REQUIRE(d1.promote.size() == 2);
        CHECK(d1.promote[0].demote_victim_d2h);
        CHECK(d1.promote[1].demote_victim_d2h);
        CHECK(d1.host_evict.size() == 2);
        REQUIRE_NOTHROW(hfix.host_cache->check(d1));
        hfix.host_cache->apply(d1);
        cache.apply(d1);

        const auto res1 = wait_commit_results(cache, 2);
        for (const placement::Result& r : res1) {
            CHECK(r.status == placement::Result::Status::done);
        }

        // Tick 2: commit results into policy -> exclusive_gc reclaims promoted candidates' duplicates cleanly.
        const placement::Decisions d2 = policy.tick({placement::Phase::decode, 1, res1, {}});
        REQUIRE_NOTHROW(hfix.host_cache->check(d2));
        hfix.host_cache->apply(d2);
        cache.apply(d2);
        CHECK(d2.host_evict.size() == 2);

        CHECK(warnings.empty());
        CHECK(cache.stats().failed == 0);
        CHECK(cache.stats().ssd_promotion_bytes == 0);
        CHECK(cache.stats().d2h_demotion_bytes == 2u * total);
        CHECK(cache.stats().from_host == 2);

        // Both demoted victims must be non-duplicate HostCache residents with byte-exact VRAM contents.
        for (const placement::Promotion& p : d1.promote) {
            REQUIRE(p.replaces >= 0);
            CHECK(cache.slot(p.layer, p.expert).rank == 0);
            CHECK(cache.slot(p.layer, p.replaces).rank == -1);
            const auto demoted = hfix.host_cache->find(p.layer, p.replaces);
            REQUIRE(demoted.has_value());
            if (!(demoted)) {
                std::abort();
            }
            CHECK(hfix.host_cache->state(*demoted) == hostcache::HostCache::State::resident);
            CHECK((hfix.host_cache->flags(*demoted) & hostcache::HostCache::Flag::duplicate) == 0);
            const auto& want = initial_vram_bytes.at({p.layer, p.replaces});
            CHECK(std::equal(want.begin(), want.end(), demoted->data));
        }
    }
}

namespace {

// Deterministic pattern helper for fast verification on multi-MiB expert buffers.
void fill_expert_pattern(std::span<std::byte> dst, std::uint32_t tag, std::size_t base_offset = 0) {
    auto* bytes = reinterpret_cast<std::uint8_t*>(dst.data());
    for (std::size_t i = 0; i < dst.size(); ++i) {
        const std::size_t pos = base_offset + i;
        bytes[i] = static_cast<std::uint8_t>(((pos * 13u) ^ (pos >> 8) ^ (tag * 41u + 7u)) & 0xFFu);
    }
}

[[nodiscard]] bool verify_expert_pattern(std::span<const std::byte> data, std::uint32_t tag, std::size_t base_offset) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(data.data());
    for (std::size_t i = 0; i < data.size(); ++i) {
        const std::size_t pos = base_offset + i;
        const auto expected = static_cast<std::uint8_t>(((pos * 13u) ^ (pos >> 8) ^ (tag * 41u + 7u)) & 0xFFu);
        if (bytes[i] != expected) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] std::vector<std::byte> read_vram_slot_on_compute(
    Device& dev,
    const model::ExpertSlotTable::RankLayerPool& pool,
    const model::LayerExpertFormat& fmt,
    std::int32_t slot) {
    const auto& s = fmt.matrix_slice_bytes;
    std::vector<std::byte> out(s[0] + s[1] + s[2]);
    const auto su = static_cast<std::size_t>(slot);
    copy_to_host(dev.compute_stream(), pool.w1, su * s[0], {out.data(), s[0]}, /*blocking=*/false);
    copy_to_host(dev.compute_stream(), pool.w3, su * s[1], {out.data() + s[0], s[1]}, /*blocking=*/false);
    copy_to_host(dev.compute_stream(), pool.w2, su * s[2], {out.data() + s[0] + s[1], s[2]}, /*blocking=*/true);
    return out;
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("device_expert_cache: 512 KiB MXFP4 & UD-IQ3_XXS H2D/D2H, Event fencing, pointer stability") {
        REQUIRE(Device::device_count() >= 1);
        Device dev(0);

        // Layer 0: real DeepSeek-V4.1-Flash MXFP4 expert size = 3 * 6,266,880 = 18,800,640 B.
        // Layer 1: mixed UD-IQ3_XXS quant types with distinct per-matrix slice sizes (> 512 KiB each).
        constexpr int kLayers = 2;
        constexpr int kExperts = 4;
        const std::array<Shape, 3> l0_shapes{Shape{2304, 5120}, Shape{2304, 5120}, Shape{5120, 2304}};
        const std::array<DataType, 3> l0_dtypes{DataType::MXFP4, DataType::MXFP4, DataType::MXFP4};
        const std::array<std::size_t, 3> l0_slices{
            byte_size(l0_dtypes[0], l0_shapes[0]),
            byte_size(l0_dtypes[1], l0_shapes[1]),
            byte_size(l0_dtypes[2], l0_shapes[2]),
        };
        REQUIRE(l0_slices[0] + l0_slices[1] + l0_slices[2] == 18'800'640ULL);

        const std::array<Shape, 3> l1_shapes{Shape{1024, 2048}, Shape{1024, 2048}, Shape{2048, 1024}};
        const std::array<DataType, 3> l1_dtypes{DataType::IQ3_XXS, DataType::Q3_K, DataType::IQ2_S};
        const std::array<std::size_t, 3> l1_slices{
            byte_size(l1_dtypes[0], l1_shapes[0]),
            byte_size(l1_dtypes[1], l1_shapes[1]),
            byte_size(l1_dtypes[2], l1_shapes[2]),
        };
        const std::size_t l0_bytes = l0_slices[0] + l0_slices[1] + l0_slices[2];
        const std::size_t l1_bytes = l1_slices[0] + l1_slices[1] + l1_slices[2];
        REQUIRE(l1_slices[0] != l1_slices[1]);
        REQUIRE(l1_slices[1] != l1_slices[2]);

        // Build 2-class THP-pinned HostCache (register_with_hip = true).
        const std::uint64_t l1_slot_bytes = ((l1_bytes + 4095u) / 4096u) * 4096u;
        const std::uint64_t l0_slot_bytes = ((l0_bytes + 4095u) / 4096u) * 4096u;
        constexpr std::uint32_t kSlotsPerClass = 4;
        constexpr std::uint32_t kFloor = 1;

        std::vector<std::array<FileRange, 3>> records(
            static_cast<std::size_t>(kLayers) * static_cast<std::size_t>(kExperts));
        const std::uint32_t fid = reader::file_id(reader::Pack::coded, 0);
        const std::uint64_t stride = l0_slot_bytes;
        for (int l = 0; l < kLayers; ++l) {
            const auto& sl = (l == 0) ? l0_slices : l1_slices;
            for (int e = 0; e < kExperts; ++e) {
                const std::size_t idx =
                    static_cast<std::size_t>(l) * static_cast<std::size_t>(kExperts) + static_cast<std::size_t>(e);
                const std::uint64_t base = static_cast<std::uint64_t>(idx) * stride;
                records[idx] = {
                    FileRange{fid, base, sl[0]},
                    FileRange{fid, base + sl[0], sl[1]},
                    FileRange{fid, base + sl[0] + sl[1], sl[2]},
                };
            }
        }

        SyncHostReads reads([stride](const FileRange& fr, std::span<std::byte> dst) {
            const std::uint32_t tag = static_cast<std::uint32_t>(fr.offset / stride) + 1u;
            const std::size_t rel = static_cast<std::size_t>(fr.offset % stride);
            fill_expert_pattern(dst, tag, rel);
        });

        placement::HostBudget budget{};
        budget.copies_feed_promotions = true;
        // Ascending slot_bytes: class 0 = UD-IQ3_XXS (layer 1), class 1 = MXFP4 (layer 0).
        budget.classes = {
            placement::HostClass{l1_slot_bytes, kSlotsPerClass, kFloor},
            placement::HostClass{l0_slot_bytes, kSlotsPerClass, kFloor},
        };
        budget.bytes = static_cast<std::uint64_t>(kSlotsPerClass) * (l1_slot_bytes + l0_slot_bytes);
        budget.record_class = {1, 1, 1, 1, 0, 0, 0, 0};

        hostcache::HostCacheConfig hcfg{};
        hcfg.layers = kLayers;
        hcfg.experts = kExperts;
        hcfg.register_with_hip = true;
        hcfg.touch_threads = 2;
        hostcache::HostCache host_cache(budget, records, reads, hcfg);
        REQUIRE(host_cache.pool().hip_registered());

        // Prefetch (0, 1) and (1, 1) into HostCache.
        {
            placement::Decisions hd{};
            hd.prefetch.push_back(placement::Prefetch{placement::kFirstPrefetchId + 1, 0, 1});
            hd.prefetch.push_back(placement::Prefetch{placement::kFirstPrefetchId + 2, 1, 1});
            host_cache.apply(hd);
            const auto res = host_cache.commit_loads();
            REQUIRE(res.size() == 2);
            REQUIRE(res[0].status == placement::Result::Status::done);
            REQUIRE(res[1].status == placement::Result::Status::done);
        }

        // Build permanent GPU RankLayerPools: 2 slots on layer 0 (MXFP4) and 2 slots on layer 1 (UD-IQ3_XXS).
        model::ExpertSlotTable table;
        table.world_size = 1;
        table.num_layers = kLayers;
        table.num_experts = kExperts;
        table.layer_formats = {
            model::LayerExpertFormat{l0_dtypes, l0_slices},
            model::LayerExpertFormat{l1_dtypes, l1_slices},
        };
        table.map.assign(
            static_cast<std::size_t>(kLayers) * static_cast<std::size_t>(kExperts), model::ExpertSlot{-1, -1});
        table.pools.resize(1);
        table.pools[0].resize(kLayers);

        auto alloc_pool = [&](int layer, const std::array<DataType, 3>& dts, const std::array<Shape, 3>& sh) {
            auto& pool = table.pools[0][static_cast<std::size_t>(layer)];
            pool.w1 = create_device_tensor(Shape{2, sh[0][0], sh[0][1]}, dts[0], dev);
            pool.w3 = create_device_tensor(Shape{2, sh[1][0], sh[1][1]}, dts[1], dev);
            pool.w2 = create_device_tensor(Shape{2, sh[2][0], sh[2][1]}, dts[2], dev);
            pool.expert_ids.assign(2, -1);
        };
        alloc_pool(0, l0_dtypes, l0_shapes);
        alloc_pool(1, l1_dtypes, l1_shapes);

        // Pre-populate unique VRAM victim (0, 0) in slot 0 (absent from HostCache).
        std::vector<std::byte> unique_v0(l0_bytes);
        constexpr std::uint32_t kUniqueTag = 99;
        fill_expert_pattern(unique_v0, kUniqueTag, 0);
        copy_to_device(dev.compute_stream(), {unique_v0.data(), l0_slices[0]}, table.pools[0][0].w1, 0);
        copy_to_device(dev.compute_stream(), {unique_v0.data() + l0_slices[0], l0_slices[1]}, table.pools[0][0].w3, 0);
        copy_to_device(
            dev.compute_stream(),
            {unique_v0.data() + l0_slices[0] + l0_slices[1], l0_slices[2]},
            table.pools[0][0].w2,
            0);
        table.map[0] = model::ExpertSlot{0, 0};
        table.pools[0][0].expert_ids[0] = 0;

        // Capture permanent RankLayerPool pointers before any promotions/demotions.
        const std::byte* const l0_w1_ptr = table.pools[0][0].w1.data();
        const std::byte* const l0_w3_ptr = table.pools[0][0].w3.data();
        const std::byte* const l0_w2_ptr = table.pools[0][0].w2.data();
        const std::byte* const l1_w1_ptr = table.pools[0][1].w1.data();
        const std::byte* const l1_w3_ptr = table.pools[0][1].w3.data();
        const std::byte* const l1_w2_ptr = table.pools[0][1].w2.data();

        PromotionPacingGate gate;
        ExpertCacheConfig cfg{};
        cfg.promotion_chunk_bytes = std::size_t{512} * 1024;
        cfg.enable_d2h_demotion = true;
        cfg.copies_feed_promotions = true;

        ExpertCache cache({&dev}, table, &host_cache, nullptr, gate, cfg);
        cache.mark_compute_step_complete(0);  // E_free on compute_stream (no hipDeviceSynchronize)

        // 1) Promote MXFP4 (0, 1) replacing unique VRAM victim (0, 0), and promote UD-IQ3_XXS (1, 1).
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{1, 0, 1, /*replaces=*/0, 0});
            d.promote.push_back(placement::Promotion{2, 1, 1, /*replaces=*/-1, 0});
            cache.apply(d);
            const auto res = wait_commit_results(cache, 2);
            REQUIRE(res[0].status == placement::Result::Status::done);
            REQUIRE(res[1].status == placement::Result::Status::done);
        }

        cache.wait_ready_on_compute(0);

        // Verify byte-exact GPU contents on compute_stream (ordered by E_ready, no hipDeviceSynchronize).
        const auto s_l0e1 = cache.slot(0, 1);
        REQUIRE(s_l0e1.rank == 0);
        const auto gpu_l0e1 = read_vram_slot_on_compute(dev, table.pools[0][0], table.layer_formats[0], s_l0e1.slot);
        CHECK(verify_expert_pattern(gpu_l0e1, /*tag=*/0 * kExperts + 1 + 1, 0));

        const auto s_l1e1 = cache.slot(1, 1);
        REQUIRE(s_l1e1.rank == 0);
        const auto gpu_l1e1 = read_vram_slot_on_compute(dev, table.pools[0][1], table.layer_formats[1], s_l1e1.slot);
        CHECK(verify_expert_pattern(gpu_l1e1, /*tag=*/1 * kExperts + 1 + 1, 0));

        // Verify unique victim (0, 0) was D2H demoted byte-exactly into HostCache.
        const auto demoted_v0 = host_cache.find(0, 0);
        REQUIRE(demoted_v0.has_value());
        if (!(demoted_v0)) {
            std::abort();
        }
        CHECK(host_cache.state(*demoted_v0) == hostcache::HostCache::State::resident);
        CHECK(verify_expert_pattern({demoted_v0->data, l0_bytes}, kUniqueTag, 0));

        // 2) Re-promote (0, 0) replacing (0, 1) from HostCache -> ssd_promotion_bytes == 0!
        cache.mark_compute_step_complete(0);
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{3, 0, 0, /*replaces=*/1, 0});
            cache.apply(d);
            const auto res = wait_commit_results(cache, 1);
            REQUIRE(res[0].status == placement::Result::Status::done);
        }
        cache.wait_ready_on_compute(0);
        const auto s_l0e0 = cache.slot(0, 0);
        REQUIRE(s_l0e0.rank == 0);
        const auto gpu_l0e0 = read_vram_slot_on_compute(dev, table.pools[0][0], table.layer_formats[0], s_l0e0.slot);
        CHECK(verify_expert_pattern(gpu_l0e0, kUniqueTag, 0));

        const ExpertCacheStats st = cache.stats();
        CHECK(st.ssd_promotion_bytes == 0);
        CHECK(st.h2d_promotion_bytes == 2 * l0_bytes + l1_bytes);
        CHECK(st.d2h_demotion_bytes == 2 * l0_bytes);
        CHECK(st.from_host == 3);

        // Permanent RankLayerPool pointers never changed!
        CHECK(table.pools[0][0].w1.data() == l0_w1_ptr);
        CHECK(table.pools[0][0].w3.data() == l0_w3_ptr);
        CHECK(table.pools[0][0].w2.data() == l0_w2_ptr);
        CHECK(table.pools[0][1].w1.data() == l1_w1_ptr);
        CHECK(table.pools[0][1].w3.data() == l1_w3_ptr);
        CHECK(table.pools[0][1].w2.data() == l1_w2_ptr);

        // 3) LoanedSlotPool Tensor::view() readback on GPU without touching permanent pools.
        const std::size_t baseline_alloc = dev.allocated_bytes();
        {
            const std::size_t loan_bytes = LoanedSlotPool::required_bytes(2, table.layer_formats[1], l1_shapes);
            auto backing = DeviceBuffer::allocate(dev, loan_bytes);
            cache.loaned_pool().attach(0, 1, backing, 0, 2, table.layer_formats[1], l1_shapes);
            const std::uint64_t lgen = cache.loaned_pool().assign(0, 1, 1, 3);
            CHECK(lgen > 0);

            const auto loaned = cache.loaned_pool().lookup(1, 3);
            REQUIRE(loaned.has_value());
            if (!(loaned)) {
                std::abort();
            }
            CHECK(loaned->rank == 0);
            CHECK(loaned->slot == 1);
            CHECK(loaned->w1.buffer() == backing);
            CHECK(loaned->w1.byte_size() == l1_slices[0]);
            CHECK(loaned->w3.byte_size() == l1_slices[1]);
            CHECK(loaned->w2.byte_size() == l1_slices[2]);

            std::vector<std::byte> loan_w1(l1_slices[0]);
            fill_expert_pattern(loan_w1, 777, 0);
            Tensor w1_view = loaned->w1;
            copy_to_device(dev.compute_stream(), loan_w1, w1_view, 0);
            std::vector<std::byte> readback(l1_slices[0]);
            copy_to_host(dev.compute_stream(), w1_view, 0, readback, /*blocking=*/true);
            CHECK(readback == loan_w1);

            cache.loaned_pool().detach(0, 1);
            CHECK_FALSE(cache.loaned_pool().lookup(1, 3).has_value());
        }
        CHECK(dev.allocated_bytes() == baseline_alloc);
        CHECK(table.pools[0][1].w1.data() == l1_w1_ptr);
        CHECK(cache.slot(1, 3).rank == -1);
    }

    TEST_CASE("device_expert_cache: zero-spare in_place two-phase D2H then H2D preserves victim integrity") {
        REQUIRE(Device::device_count() >= 1);
        Device dev(0);

        constexpr int kLayers = 1;
        constexpr int kExperts = 4;
        const std::array<Shape, 3> shapes{Shape{1024, 2048}, Shape{1024, 2048}, Shape{2048, 1024}};
        const std::array<DataType, 3> dtypes{DataType::MXFP4, DataType::MXFP4, DataType::MXFP4};
        const std::array<std::size_t, 3> slices{
            byte_size(dtypes[0], shapes[0]),
            byte_size(dtypes[1], shapes[1]),
            byte_size(dtypes[2], shapes[2]),
        };
        const std::size_t expert_bytes = slices[0] + slices[1] + slices[2];
        const std::uint64_t slot_bytes = ((expert_bytes + 4095u) / 4096u) * 4096u;

        std::vector<std::array<FileRange, 3>> records(kExperts);
        const std::uint32_t fid = reader::file_id(reader::Pack::coded, 0);
        for (int e = 0; e < kExperts; ++e) {
            const std::uint64_t base = static_cast<std::uint64_t>(e) * slot_bytes;
            records[static_cast<std::size_t>(e)] = {
                FileRange{fid, base, slices[0]},
                FileRange{fid, base + slices[0], slices[1]},
                FileRange{fid, base + slices[0] + slices[1], slices[2]},
            };
        }

        SyncHostReads reads([slot_bytes](const FileRange& fr, std::span<std::byte> dst) {
            const std::uint32_t tag = static_cast<std::uint32_t>(fr.offset / slot_bytes) + 30u;
            const std::size_t rel = static_cast<std::size_t>(fr.offset % slot_bytes);
            fill_expert_pattern(dst, tag, rel);
        });

        placement::HostBudget budget{};
        budget.copies_feed_promotions = true;
        budget.classes = {placement::HostClass{slot_bytes, /*slots_per_rank_layer=*/4, /*reserve_floor=*/1}};
        budget.bytes = 4 * slot_bytes;
        budget.record_class.assign(kExperts, 0);

        hostcache::HostCacheConfig hcfg{};
        hcfg.layers = kLayers;
        hcfg.experts = kExperts;
        hcfg.register_with_hip = true;
        hcfg.touch_threads = 2;
        hostcache::HostCache host_cache(budget, records, reads, hcfg);

        // Prefetch expert 1 (Tail Duplicate) and expert 2 into HostCache. Expert 0 starts unique in VRAM.
        {
            placement::Decisions hd{};
            hd.prefetch.push_back(placement::Prefetch{placement::kFirstPrefetchId + 1, 0, 1});
            hd.prefetch.push_back(placement::Prefetch{placement::kFirstPrefetchId + 2, 0, 2});
            host_cache.apply(hd);
            const auto res = host_cache.commit_loads();
            REQUIRE(res.size() == 2);
            REQUIRE(res[0].status == placement::Result::Status::done);
            REQUIRE(res[1].status == placement::Result::Status::done);
        }
        host_cache.tail_set(0, 1);

        // Zero-spare pool: only 1 slot on layer 0!
        model::ExpertSlotTable table;
        table.world_size = 1;
        table.num_layers = kLayers;
        table.num_experts = kExperts;
        table.layer_formats = {model::LayerExpertFormat{dtypes, slices}};
        table.map.assign(kExperts, model::ExpertSlot{-1, -1});
        table.pools.resize(1);
        table.pools[0].resize(1);
        auto& pool = table.pools[0][0];
        pool.w1 = create_device_tensor(Shape{1, shapes[0][0], shapes[0][1]}, dtypes[0], dev);
        pool.w3 = create_device_tensor(Shape{1, shapes[1][0], shapes[1][1]}, dtypes[1], dev);
        pool.w2 = create_device_tensor(Shape{1, shapes[2][0], shapes[2][1]}, dtypes[2], dev);
        pool.expert_ids.assign(1, -1);

        // Seed unique VRAM victim 0 into slot 0.
        std::vector<std::byte> unique_v0(expert_bytes);
        constexpr std::uint32_t kUniqueTag = 123;
        fill_expert_pattern(unique_v0, kUniqueTag, 0);
        copy_to_device(dev.compute_stream(), {unique_v0.data(), slices[0]}, pool.w1, 0);
        copy_to_device(dev.compute_stream(), {unique_v0.data() + slices[0], slices[1]}, pool.w3, 0);
        copy_to_device(dev.compute_stream(), {unique_v0.data() + slices[0] + slices[1], slices[2]}, pool.w2, 0);
        table.map[0] = model::ExpertSlot{0, 0};
        pool.expert_ids[0] = 0;

        PromotionPacingGate gate;
        ExpertCacheConfig cfg{};
        cfg.promotion_chunk_bytes = std::size_t{512} * 1024;
        cfg.enable_d2h_demotion = true;
        cfg.copies_feed_promotions = true;

        ExpertCache cache({&dev}, table, &host_cache, nullptr, gate, cfg);
        cache.mark_compute_step_complete(0);

        // 1) Zero-spare replacement of unique VRAM victim 0 with Tail Duplicate expert 1:
        //    Hold pacing gate right after Phase 1 commits so we observe victim 0 evicted & resident in HostCache
        //    before Phase 2 finishes.
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{1, 0, 1, /*replaces=*/0, 0});
            cache.apply(d);
        }
        bool saw_victim_evicted_before_done = false;
        std::vector<placement::Result> r1;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (r1.empty() && std::chrono::steady_clock::now() < deadline) {
            r1 = cache.commit();
            if (r1.empty() && cache.slot(0, 0).rank == -1) {
                saw_victim_evicted_before_done = true;
                const auto hc0 = host_cache.find(0, 0);
                REQUIRE(hc0.has_value());
                if (!(hc0)) {
                    std::abort();
                }
                CHECK(host_cache.state(*hc0) == hostcache::HostCache::State::resident);
                CHECK(verify_expert_pattern({hc0->data, expert_bytes}, kUniqueTag, 0));
            }
            if (r1.empty()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        REQUIRE(r1.size() == 1);
        CHECK(r1[0].status == placement::Result::Status::done);
        CHECK(saw_victim_evicted_before_done);

        cache.wait_ready_on_compute(0);
        CHECK(cache.slot(0, 1).rank == 0);
        CHECK(cache.slot(0, 1).slot == 0);
        CHECK(cache.slot_generation(0, 0, 0) == 2);
        const auto gpu_e1 = read_vram_slot_on_compute(dev, pool, table.layer_formats[0], 0);
        CHECK(verify_expert_pattern(gpu_e1, 31, 0));

        // 2) Zero-spare replacement of Tail Duplicate victim 1 (already resident in HostCache) with expert 0:
        //    No D2H needed; victim 1 must be evicted immediately on apply() before H2D writes slot 0.
        const std::uint64_t d2h_before = cache.stats().d2h_demotion_bytes;
        cache.mark_compute_step_complete(0);
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{2, 0, 0, /*replaces=*/1, 0});
            cache.apply(d);
            CHECK(cache.slot(0, 1).rank == -1);
        }
        const auto r2 = wait_commit_results(cache, 1);
        REQUIRE(r2[0].status == placement::Result::Status::done);
        cache.wait_ready_on_compute(0);
        CHECK(cache.stats().d2h_demotion_bytes == d2h_before);
        CHECK(cache.slot(0, 0).rank == 0);
        CHECK(cache.slot(0, 0).slot == 0);
        CHECK(cache.slot_generation(0, 0, 0) == 3);
        const auto gpu_e0 = read_vram_slot_on_compute(dev, pool, table.layer_formats[0], 0);
        CHECK(verify_expert_pattern(gpu_e0, kUniqueTag, 0));
    }

    TEST_CASE("device_expert_cache: concurrent promotion and demotion during compute_stream graph capture") {
        REQUIRE(Device::device_count() >= 1);
        Device dev(0);

        constexpr int kLayers = 2;
        constexpr int kExperts = 4;
        const std::array<Shape, 3> shapes{Shape{256, 512}, Shape{256, 512}, Shape{512, 256}};
        const std::array<DataType, 3> dtypes{DataType::MXFP4, DataType::MXFP4, DataType::MXFP4};
        const std::array<std::size_t, 3> slices{
            byte_size(dtypes[0], shapes[0]),
            byte_size(dtypes[1], shapes[1]),
            byte_size(dtypes[2], shapes[2]),
        };
        const std::size_t expert_bytes = slices[0] + slices[1] + slices[2];
        const std::uint64_t slot_bytes = ((expert_bytes + 4095u) / 4096u) * 4096u;

        std::vector<std::array<FileRange, 3>> records(
            static_cast<std::size_t>(kLayers) * static_cast<std::size_t>(kExperts));
        const std::uint32_t fid = reader::file_id(reader::Pack::coded, 0);
        for (int l = 0; l < kLayers; ++l) {
            for (int e = 0; e < kExperts; ++e) {
                const std::size_t idx =
                    static_cast<std::size_t>(l) * static_cast<std::size_t>(kExperts) + static_cast<std::size_t>(e);
                const std::uint64_t base = static_cast<std::uint64_t>(idx) * slot_bytes;
                records[idx] = {
                    FileRange{fid, base, slices[0]},
                    FileRange{fid, base + slices[0], slices[1]},
                    FileRange{fid, base + slices[0] + slices[1], slices[2]},
                };
            }
        }

        SyncHostReads reads([slot_bytes](const FileRange& fr, std::span<std::byte> dst) {
            const std::uint32_t tag = static_cast<std::uint32_t>(fr.offset / slot_bytes) + 50u;
            const std::size_t rel = static_cast<std::size_t>(fr.offset % slot_bytes);
            fill_expert_pattern(dst, tag, rel);
        });

        placement::HostBudget budget{};
        budget.copies_feed_promotions = true;
        budget.classes = {placement::HostClass{slot_bytes, /*slots_per_rank_layer=*/6, /*reserve_floor=*/1}};
        budget.bytes = 6 * slot_bytes;
        budget.record_class.assign(static_cast<std::size_t>(kLayers) * static_cast<std::size_t>(kExperts), 0);

        hostcache::HostCacheConfig hcfg{};
        hcfg.layers = kLayers;
        hcfg.experts = kExperts;
        hcfg.register_with_hip = true;
        hcfg.touch_threads = 2;
        hostcache::HostCache host_cache(budget, records, reads, hcfg);

        // Prefetch (0, 1) for permanent promotion and (1, 1), (1, 2) for loaned promotions.
        {
            placement::Decisions hd{};
            hd.prefetch.push_back(placement::Prefetch{placement::kFirstPrefetchId + 1, 0, 1});
            hd.prefetch.push_back(placement::Prefetch{placement::kFirstPrefetchId + 2, 1, 1});
            hd.prefetch.push_back(placement::Prefetch{placement::kFirstPrefetchId + 3, 1, 2});
            host_cache.apply(hd);
            const auto res = host_cache.commit_loads();
            REQUIRE(res.size() == 3);
            for (const auto& r : res) {
                REQUIRE(r.status == placement::Result::Status::done);
            }
        }

        model::ExpertSlotTable table;
        table.world_size = 1;
        table.num_layers = kLayers;
        table.num_experts = kExperts;
        table.layer_formats = {
            model::LayerExpertFormat{dtypes, slices},
            model::LayerExpertFormat{dtypes, slices},
        };
        table.map.assign(
            static_cast<std::size_t>(kLayers) * static_cast<std::size_t>(kExperts), model::ExpertSlot{-1, -1});
        table.pools.resize(1);
        table.pools[0].resize(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            auto& pool = table.pools[0][static_cast<std::size_t>(l)];
            pool.w1 = create_device_tensor(Shape{2, shapes[0][0], shapes[0][1]}, dtypes[0], dev);
            pool.w3 = create_device_tensor(Shape{2, shapes[1][0], shapes[1][1]}, dtypes[1], dev);
            pool.w2 = create_device_tensor(Shape{2, shapes[2][0], shapes[2][1]}, dtypes[2], dev);
            pool.expert_ids.assign(2, -1);
        }

        // Seed unique VRAM victim (0, 0) in layer 0 slot 0.
        std::vector<std::byte> unique_v0(expert_bytes);
        constexpr std::uint32_t kUniqueTag = 211;
        fill_expert_pattern(unique_v0, kUniqueTag, 0);
        copy_to_device(dev.compute_stream(), {unique_v0.data(), slices[0]}, table.pools[0][0].w1, 0);
        copy_to_device(dev.compute_stream(), {unique_v0.data() + slices[0], slices[1]}, table.pools[0][0].w3, 0);
        copy_to_device(
            dev.compute_stream(), {unique_v0.data() + slices[0] + slices[1], slices[2]}, table.pools[0][0].w2, 0);
        table.map[0] = model::ExpertSlot{0, 0};
        table.pools[0][0].expert_ids[0] = 0;

        std::mutex sync_mu;
        std::condition_variable sync_cv;
        int uploads_finished = 0;
        std::vector<std::string> warnings;

        PromotionPacingGate gate;
        ExpertCacheConfig cfg{};
        cfg.promotion_chunk_bytes = std::size_t{64} * 1024;
        cfg.enable_d2h_demotion = true;
        cfg.copies_feed_promotions = true;
        cfg.upload = [&](int, bool active) {
            if (!active) {
                {
                    const std::lock_guard lock(sync_mu);
                    ++uploads_finished;
                }
                sync_cv.notify_all();
            }
        };
        cfg.warn = [&](std::string_view code, std::string_view msg) {
            const std::lock_guard lock(sync_mu);
            warnings.push_back(std::string(code) + ": " + std::string(msg));
        };

        ExpertCache cache({&dev}, table, &host_cache, nullptr, gate, cfg);

        // Attach a 1-slot loaned pool on layer 1 and seed (1, 1) into loaned slot 0 so we can replace it during
        // capture (exercising record_free_loaned + wait_free_loaned).
        const std::size_t loan_bytes = LoanedSlotPool::required_bytes(1, table.layer_formats[1], shapes);
        auto loan_backing = DeviceBuffer::allocate(dev, loan_bytes);
        cache.loaned_pool().attach(0, 1, loan_backing, 0, 1, table.layer_formats[1], shapes);
        {
            placement::Decisions d{};
            placement::Promotion p{1, 1, 1, /*replaces=*/-1, /*card=*/0};
            p.loaned = true;
            d.promote.push_back(p);
            cache.apply(d);
            const auto res = wait_commit_results(cache, 1);
            REQUIRE(res[0].status == placement::Result::Status::done);
        }
        cache.wait_ready_on_compute(0);
        {
            const std::lock_guard lock(sync_mu);
            uploads_finished = 0;
        }

        // Record compute step completion on compute_stream(), then pause writes so both jobs are held right before
        // wait_free / wait_free_loaned until compute_stream() is actively capturing a HIP graph.
        cache.mark_compute_step_complete(0);
        cache.pause_writes();

        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{2, 0, 1, /*replaces=*/0, /*card=*/0});
            placement::Promotion pl{3, 1, 2, /*replaces=*/1, /*card=*/0};
            pl.loaned = true;
            d.promote.push_back(pl);
            cache.apply(d);
        }

        constexpr std::size_t kGraphElems = 32;
        Tensor g_src = zeros(Shape{kGraphElems}, DataType::F32, dev, &dev.compute_stream());
        Tensor g_dst = zeros(Shape{kGraphElems}, DataType::F32, dev, &dev.compute_stream());
        dev.compute_stream().synchronize();

        Graph graph(dev);
        graph.begin_capture(dev.compute_stream());
        REQUIRE(Graph::is_capturing(dev.compute_stream()));
        AMIOM_HIP_CHECK(hipMemcpyAsync(
            g_dst.data(), g_src.data(), g_src.byte_size(), hipMemcpyDeviceToDevice, dev.compute_stream().raw()));

        // Release PromotionPipeline workers while compute_stream() is capturing.
        cache.resume_writes();
        {
            std::unique_lock lock(sync_mu);
            (void)sync_cv.wait_for(lock, std::chrono::milliseconds(300), [&] { return uploads_finished >= 2; });
        }

        graph.end_capture(dev.compute_stream());
        REQUIRE_FALSE(Graph::is_capturing(dev.compute_stream()));
        REQUIRE(graph.is_captured());

        // Commit strictly after end_capture() so wait_ready_on_compute() runs outside capture.
        const auto res = wait_commit_results(cache, 2);
        CHECK(warnings.empty());
        CHECK(cache.stats().failed == 0);
        for (const auto& r : res) {
            INFO("warnings: " << (warnings.empty() ? std::string("<none>") : warnings.front()));
            CHECK(r.status == placement::Result::Status::done);
        }

        cache.wait_ready_on_compute(0);

        // Verify byte-exact permanent promotion, D2H demotion, and loaned promotion.
        const auto s_l0e1 = cache.slot(0, 1);
        REQUIRE(s_l0e1.rank == 0);
        const auto gpu_l0e1 = read_vram_slot_on_compute(dev, table.pools[0][0], table.layer_formats[0], s_l0e1.slot);
        CHECK(verify_expert_pattern(gpu_l0e1, /*tag=*/0 * kExperts + 1 + 50u, 0));

        const auto demoted_v0 = host_cache.find(0, 0);
        REQUIRE(demoted_v0.has_value());
        if (!(demoted_v0)) {
            std::abort();
        }
        CHECK(host_cache.state(*demoted_v0) == hostcache::HostCache::State::resident);
        CHECK(verify_expert_pattern({demoted_v0->data, expert_bytes}, kUniqueTag, 0));

        const auto loaned_l1e2 = cache.loaned_pool().lookup(1, 2);
        REQUIRE(loaned_l1e2.has_value());
        if (!(loaned_l1e2)) {
            std::abort();
        }
        std::vector<std::byte> loaned_bytes(expert_bytes);
        copy_to_host(dev.compute_stream(), loaned_l1e2->w1, 0, {loaned_bytes.data(), slices[0]}, /*blocking=*/false);
        copy_to_host(
            dev.compute_stream(), loaned_l1e2->w3, 0, {loaned_bytes.data() + slices[0], slices[1]}, /*blocking=*/false);
        copy_to_host(
            dev.compute_stream(),
            loaned_l1e2->w2,
            0,
            {loaned_bytes.data() + slices[0] + slices[1], slices[2]},
            /*blocking=*/true);
        CHECK(verify_expert_pattern(loaned_bytes, /*tag=*/1 * kExperts + 2 + 50u, 0));

        // Verify captured graph replays cleanly.
        std::vector<float> pattern(kGraphElems);
        for (std::size_t i = 0; i < kGraphElems; ++i) {
            pattern[i] = static_cast<float>(i) * 2.25f - 1.0f;
        }
        copy_to_device(dev.compute_stream(), std::as_bytes(std::span<const float>{pattern}), g_src);
        graph.replay(dev.compute_stream());
        dev.compute_stream().synchronize();
        CHECK(g_dst.to_vector<float>(&dev.compute_stream()) == pattern);

        // Direct DeviceSlotWriter checks: capture-time std::logic_error guard and rank validation.
        detail::DeviceSlotWriter writer({&dev}, table, &cache.loaned_pool());
        CHECK_NOTHROW(writer.record_free(0, 0, 0));
        CHECK_NOTHROW(writer.record_free_loaned(0, 1, 0));
        CHECK_NOTHROW(writer.mark_compute_step_complete(0));
        CHECK_NOTHROW(writer.wait_free(0, 0, 0));
        CHECK_NOTHROW(writer.wait_free_loaned(0, 1, 0));
        CHECK_THROWS_AS(writer.wait_free(-1, 0, 0), std::invalid_argument);
        CHECK_THROWS_AS(writer.wait_free(1, 0, 0), std::invalid_argument);
        CHECK_THROWS_AS(writer.wait_free_loaned(-1, 1, 0), std::invalid_argument);
        CHECK_THROWS_AS(writer.wait_free_loaned(1, 1, 0), std::invalid_argument);

        Graph guard_graph(dev);
        guard_graph.begin_capture(dev.compute_stream());
        REQUIRE(Graph::is_capturing(dev.compute_stream()));
        CHECK_THROWS_AS(writer.record_free(0, 0, 0), std::logic_error);
        CHECK_THROWS_AS(writer.record_free_loaned(0, 1, 0), std::logic_error);
        CHECK_THROWS_AS(writer.mark_compute_step_complete(0), std::logic_error);
        guard_graph.end_capture(dev.compute_stream());
        CHECK_FALSE(Graph::is_capturing(dev.compute_stream()));
    }
}

TEST_SUITE("device_multigpu") {
    TEST_CASE("device_expert_cache_multigpu: concurrent 2-GPU 512 KiB promotions and D2H demotions") {
        REQUIRE(Device::device_count() >= 2);
        Device dev0(0);
        Device dev1(1);

        constexpr int kLayers = 1;
        constexpr int kExperts = 6;
        // 3 x 1 MiB+ slices -> multiple 512 KiB chunks per matrix on each GPU.
        const std::array<Shape, 3> shapes{Shape{1024, 2048}, Shape{1024, 2048}, Shape{2048, 1024}};
        const std::array<DataType, 3> dtypes{DataType::MXFP4, DataType::MXFP4, DataType::MXFP4};
        const std::array<std::size_t, 3> slices{
            byte_size(dtypes[0], shapes[0]),
            byte_size(dtypes[1], shapes[1]),
            byte_size(dtypes[2], shapes[2]),
        };
        const std::size_t expert_bytes = slices[0] + slices[1] + slices[2];
        const std::uint64_t slot_bytes = ((expert_bytes + 4095u) / 4096u) * 4096u;

        std::vector<std::array<FileRange, 3>> records(kExperts);
        const std::uint32_t fid = reader::file_id(reader::Pack::coded, 0);
        for (int e = 0; e < kExperts; ++e) {
            const std::uint64_t base = static_cast<std::uint64_t>(e) * slot_bytes;
            records[static_cast<std::size_t>(e)] = {
                FileRange{fid, base, slices[0]},
                FileRange{fid, base + slices[0], slices[1]},
                FileRange{fid, base + slices[0] + slices[1], slices[2]},
            };
        }

        SyncHostReads reads([slot_bytes](const FileRange& fr, std::span<std::byte> dst) {
            const std::uint32_t tag = static_cast<std::uint32_t>(fr.offset / slot_bytes) + 10u;
            const std::size_t rel = static_cast<std::size_t>(fr.offset % slot_bytes);
            fill_expert_pattern(dst, tag, rel);
        });

        placement::HostBudget budget{};
        budget.copies_feed_promotions = true;
        budget.classes = {placement::HostClass{slot_bytes, /*slots_per_rank_layer=*/6, /*reserve_floor=*/1}};
        budget.bytes = 6 * slot_bytes;
        budget.record_class.assign(kExperts, 0);

        hostcache::HostCacheConfig hcfg{};
        hcfg.layers = kLayers;
        hcfg.experts = kExperts;
        hcfg.register_with_hip = true;
        hcfg.touch_threads = 2;
        hostcache::HostCache host_cache(budget, records, reads, hcfg);

        // Prefetch experts 2 and 3 into HostCache. Experts 0 (rank 0) and 1 (rank 1) start unique in VRAM.
        {
            placement::Decisions hd{};
            hd.prefetch.push_back(placement::Prefetch{placement::kFirstPrefetchId + 1, 0, 2});
            hd.prefetch.push_back(placement::Prefetch{placement::kFirstPrefetchId + 2, 0, 3});
            host_cache.apply(hd);
            const auto res = host_cache.commit_loads();
            REQUIRE(res.size() == 2);
            REQUIRE(res[0].status == placement::Result::Status::done);
            REQUIRE(res[1].status == placement::Result::Status::done);
        }

        model::ExpertSlotTable table;
        table.world_size = 2;
        table.num_layers = kLayers;
        table.num_experts = kExperts;
        table.layer_formats = {model::LayerExpertFormat{dtypes, slices}};
        table.map.assign(kExperts, model::ExpertSlot{-1, -1});
        table.pools.resize(2);

        std::array<Device*, 2> devs{&dev0, &dev1};
        for (int r = 0; r < 2; ++r) {
            table.pools[static_cast<std::size_t>(r)].resize(1);
            auto& pool = table.pools[static_cast<std::size_t>(r)][0];
            pool.w1 = create_device_tensor(Shape{2, shapes[0][0], shapes[0][1]}, dtypes[0], *devs[r]);
            pool.w3 = create_device_tensor(Shape{2, shapes[1][0], shapes[1][1]}, dtypes[1], *devs[r]);
            pool.w2 = create_device_tensor(Shape{2, shapes[2][0], shapes[2][1]}, dtypes[2], *devs[r]);
            pool.expert_ids.assign(2, -1);
        }

        // Seed unique VRAM victims: expert 0 on rank 0 (tag 100), expert 1 on rank 1 (tag 200).
        auto seed_vram = [&](int rank, int expert, std::uint32_t tag) {
            std::vector<std::byte> buf(expert_bytes);
            fill_expert_pattern(buf, tag, 0);
            auto& pool = table.pools[static_cast<std::size_t>(rank)][0];
            Device& d = *devs[rank];
            copy_to_device(d.compute_stream(), {buf.data(), slices[0]}, pool.w1, 0);
            copy_to_device(d.compute_stream(), {buf.data() + slices[0], slices[1]}, pool.w3, 0);
            copy_to_device(d.compute_stream(), {buf.data() + slices[0] + slices[1], slices[2]}, pool.w2, 0);
            table.map[static_cast<std::size_t>(expert)] = model::ExpertSlot{static_cast<std::int8_t>(rank), 0};
            pool.expert_ids[0] = expert;
        };
        seed_vram(0, 0, 100);
        seed_vram(1, 1, 200);

        PromotionPacingGate gate;
        ExpertCacheConfig cfg{};
        cfg.promotion_chunk_bytes = std::size_t{512} * 1024;
        cfg.enable_d2h_demotion = true;
        cfg.copies_feed_promotions = true;

        ExpertCache cache({&dev0, &dev1}, table, &host_cache, nullptr, gate, cfg);
        cache.mark_compute_step_complete(0);
        cache.mark_compute_step_complete(1);

        // Concurrent 2-GPU promotions + D2H demotions:
        //   rank 0: promote expert 2 replacing unique victim 0
        //   rank 1: promote expert 3 replacing unique victim 1
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{1, 0, 2, /*replaces=*/0, /*card=*/0});
            d.promote.push_back(placement::Promotion{2, 0, 3, /*replaces=*/1, /*card=*/1});
            cache.apply(d);
            const auto res = wait_commit_results(cache, 2);
            REQUIRE(res[0].status == placement::Result::Status::done);
            REQUIRE(res[1].status == placement::Result::Status::done);
        }

        cache.wait_ready_on_compute(0);
        cache.wait_ready_on_compute(1);

        // Cross-rank residency & byte-exact GPU verification.
        CHECK(cache.slot(0, 2).rank == 0);
        CHECK(cache.slot(0, 3).rank == 1);
        CHECK(cache.slot(0, 0).rank == -1);
        CHECK(cache.slot(0, 1).rank == -1);

        const auto gpu_r0 =
            read_vram_slot_on_compute(dev0, table.pools[0][0], table.layer_formats[0], cache.slot(0, 2).slot);
        const auto gpu_r1 =
            read_vram_slot_on_compute(dev1, table.pools[1][0], table.layer_formats[0], cache.slot(0, 3).slot);
        CHECK(verify_expert_pattern(gpu_r0, 12, 0));
        CHECK(verify_expert_pattern(gpu_r1, 13, 0));

        // Both demoted victims must be resident and byte-exact in HostCache.
        const auto hc0 = host_cache.find(0, 0);
        const auto hc1 = host_cache.find(0, 1);
        REQUIRE(hc0.has_value());
        if (!(hc0)) {
            std::abort();
        }
        REQUIRE(hc1.has_value());
        if (!(hc1)) {
            std::abort();
        }
        CHECK(verify_expert_pattern({hc0->data, expert_bytes}, 100, 0));
        CHECK(verify_expert_pattern({hc1->data, expert_bytes}, 200, 0));

        // Cross-rank re-promotion from HostCache (expert 1 onto rank 0, expert 0 onto rank 1) with zero SSD reads.
        cache.mark_compute_step_complete(0);
        cache.mark_compute_step_complete(1);
        {
            placement::Decisions d{};
            d.promote.push_back(placement::Promotion{3, 0, 1, /*replaces=*/2, /*card=*/0});
            d.promote.push_back(placement::Promotion{4, 0, 0, /*replaces=*/3, /*card=*/1});
            cache.apply(d);
            const auto res = wait_commit_results(cache, 2);
            REQUIRE(res[0].status == placement::Result::Status::done);
            REQUIRE(res[1].status == placement::Result::Status::done);
        }
        cache.wait_ready_on_compute(0);
        cache.wait_ready_on_compute(1);

        CHECK(cache.slot(0, 1).rank == 0);
        CHECK(cache.slot(0, 0).rank == 1);
        const auto gpu_r0_e1 =
            read_vram_slot_on_compute(dev0, table.pools[0][0], table.layer_formats[0], cache.slot(0, 1).slot);
        const auto gpu_r1_e0 =
            read_vram_slot_on_compute(dev1, table.pools[1][0], table.layer_formats[0], cache.slot(0, 0).slot);
        CHECK(verify_expert_pattern(gpu_r0_e1, 200, 0));
        CHECK(verify_expert_pattern(gpu_r1_e0, 100, 0));

        const ExpertCacheStats st = cache.stats();
        CHECK(st.done == 4);
        CHECK(st.from_host == 4);
        CHECK(st.ssd_promotion_bytes == 0);
        CHECK(st.h2d_promotion_bytes == 4 * expert_bytes);
        CHECK(st.d2h_demotion_bytes == 4 * expert_bytes);
    }
}

}  // namespace amiom::cache
