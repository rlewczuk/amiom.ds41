// SPDX-License-Identifier: Apache-2.0

// device_warm_start (017-AMD-DS41/PLACEMENT-AND-STREAMING/WARM-START): the warm-start Placement of a 40 x 384 Coded
// Pack on one R9700 - the 80 massive V4.1 pins and the profile-ranked Hot Experts loaded into the ExpertCache's VRAM
// from the Reader, and the expert-major Host Cache Fill through HostCache::start_fill with a Demand Read joining a
// queued Fill record and Reproducible Mode's wait_fill() - with every record read exactly once (zero duplicate reads,
// exclusive residency: no Hot Expert in the Host Cache). Fixture-sized expert records (3 small MXFP4 matrices).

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
#include <deque>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <utility>
#include <vector>

#include "amiom/cache/expert_cache.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/hostcache/host_cache.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/placement/massive_experts.hpp"
#include "amiom/placement/strata_policy.hpp"
#include "amiom/placement/usage_profile.hpp"
#include "amiom/placement/warm_start.hpp"
#include "amiom/reader/reader.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"
#include "temp_dir.hpp"

namespace amiom::cache {

namespace {

constexpr int kLayers = 40;
constexpr int kExperts = 384;
constexpr std::size_t kRecords = std::size_t{kLayers} * kExperts;

std::uint8_t pattern_byte(std::uint64_t idx, std::uint64_t rel) {
    return static_cast<std::uint8_t>(((rel * 13u) ^ (rel >> 8) ^ (idx * 41u + 7u)) & 0xFFu);
}

void fill_pattern(std::span<std::byte> dst, std::uint64_t idx, std::uint64_t rel) {
    for (std::size_t i = 0; i < dst.size(); ++i) {
        dst[i] = static_cast<std::byte>(pattern_byte(idx, rel + i));
    }
}

bool check_pattern(std::span<const std::byte> data, std::uint64_t idx) {
    for (std::size_t i = 0; i < data.size(); ++i) {
        if (static_cast<std::uint8_t>(data[i]) != pattern_byte(idx, i)) {
            return false;
        }
    }
    return true;
}

// The Host Cache's reads: queued until open(), then completed in submit order on one thread; counts the bytes read
// per record and the records submitted at Priority::demand.
class GatedHostReads final : public hostcache::HostReads {
public:
    explicit GatedHostReads(std::uint64_t stride) : stride_(stride), worker_([this] { run(); }) {}
    ~GatedHostReads() override {
        {
            std::lock_guard lk(m_);
            stop_ = true;
            open_ = true;
        }
        cv_.notify_all();
        worker_.join();
    }

    reader::Ticket submit(reader::ReadRequest req) override {
        std::lock_guard lk(m_);
        const reader::Ticket t = next_++;
        const std::uint64_t idx = req.range.offset / stride_;
        bytes_[idx] += req.range.size;
        if (req.priority == reader::Priority::demand) {
            demanded_.insert(idx);
        }
        ++submitted_;
        queue_.push_back({t, std::move(req)});
        cv_.notify_all();
        return t;
    }
    void raise(reader::Ticket, reader::Priority) override {}
    bool cancel(reader::Ticket) override { return false; }
    int lanes(reader::Pack) const override { return 1; }

    void open() {
        {
            std::lock_guard lk(m_);
            open_ = true;
        }
        cv_.notify_all();
    }
    bool wait_submitted(std::size_t n) {
        std::unique_lock lk(m_);
        return cv_.wait_for(lk, std::chrono::seconds(10), [&] { return submitted_ >= n; });
    }
    std::size_t submitted() {
        std::lock_guard lk(m_);
        return submitted_;
    }
    std::map<std::uint64_t, std::uint64_t> bytes() {
        std::lock_guard lk(m_);
        return bytes_;
    }
    std::set<std::uint64_t> demanded() {
        std::lock_guard lk(m_);
        return demanded_;
    }

private:
    void run() {
        std::unique_lock lk(m_);
        for (;;) {
            cv_.wait(lk, [&] { return stop_ || (open_ && !queue_.empty()); });
            if (queue_.empty()) {
                return;  // stop_
            }
            auto [t, req] = std::move(queue_.front());
            queue_.pop_front();
            lk.unlock();
            fill_pattern(req.dst, req.range.offset / stride_, req.range.offset % stride_);
            if (req.done) {
                req.done(reader::ReadResult{t, reader::ReadResult::Status::done, req.dst.size(), 0.0, 0.1, false});
            }
            lk.lock();
        }
    }

    std::uint64_t stride_;
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::pair<reader::Ticket, reader::ReadRequest>> queue_;
    std::map<std::uint64_t, std::uint64_t> bytes_;
    std::set<std::uint64_t> demanded_;
    std::size_t submitted_ = 0;
    reader::Ticket next_ = 1;
    bool open_ = false;
    bool stop_ = false;
    std::thread worker_;
};

std::vector<placement::Result> wait_commit(ExpertCache& cache, std::size_t expected) {
    std::vector<placement::Result> all;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (all.size() < expected && std::chrono::steady_clock::now() < deadline) {
        auto batch = cache.commit();
        all.insert(all.end(), batch.begin(), batch.end());
        if (all.size() < expected) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    return all;
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("device_warm_start: 80 massive pins into VRAM, expert-major start_fill, Demand Read join, wait_fill") {
        REQUIRE(Device::device_count() >= 1);
        Device dev(0);

        const std::array<Shape, 3> shapes{Shape{256, 512}, Shape{256, 512}, Shape{512, 256}};
        const std::array<DataType, 3> dtypes{DataType::MXFP4, DataType::MXFP4, DataType::MXFP4};
        const std::array<std::size_t, 3> slices{
            byte_size(dtypes[0], shapes[0]), byte_size(dtypes[1], shapes[1]), byte_size(dtypes[2], shapes[2])};
        const std::uint64_t expert_bytes = slices[0] + slices[1] + slices[2];
        const std::uint64_t stride = (expert_bytes + 4095u) / 4096u * 4096u;

        // The Coded Pack's records, layer-major, one stride apart.
        std::vector<std::array<FileRange, 3>> records(kRecords);
        const std::uint32_t fid = reader::file_id(reader::Pack::coded, 0);
        for (std::size_t idx = 0; idx < kRecords; ++idx) {
            const std::uint64_t base = idx * stride;
            records[idx] = {
                FileRange{fid, base, slices[0]},
                FileRange{fid, base + slices[0], slices[1]},
                FileRange{fid, base + slices[0] + slices[1], slices[2]},
            };
        }

        // The warm start on one card: a fixture-sized Expert Cache (16 slots a layer on average; the floors take 7 a
        // layer plus the 80 pins) and a 64-slot Host Cache.
        const placement::UsageProfile profile = placement::UsageProfile::load(
            {.shipped = AMIOM_SHIPPED_PROFILE,
             .learned = "/nonexistent/usage-profile.learned",
             .read_only = true,
             .shipped_only = true});
        REQUIRE(profile.layers() == kLayers);
        REQUIRE(profile.experts() == kExperts);
        placement::Budgets b{.layers = kLayers, .experts = kExperts, .picks = 6};
        b.cards.push_back({std::uint64_t{kLayers} * 16 * stride, std::vector<std::uint64_t>(kLayers, stride)});
        constexpr std::uint32_t kHostSlots = 64;
        b.host.copies_feed_promotions = true;
        b.host.bytes = kHostSlots * stride;
        b.host.classes = {placement::HostClass{stride, kHostSlots, /*reserve_floor=*/1}};
        b.host.record_class.assign(kRecords, 0);
        const placement::WarmStartConfig w{};

        // StaticPolicy: exclusive tiers, its Fill skipping the Hot Experts (Strata keeps their RAM copies).
        placement::StaticPolicy policy;
        const placement::Placement pl = policy.initial(b, profile, w);
        REQUIRE(pl.cards.size() == 1);
        const auto& loads = pl.cards[0].loads;
        std::vector<std::uint8_t> hot(kRecords, 0);
        for (const placement::Promotion& p : loads) {
            hot[std::size_t{p.layer} * kExperts + p.expert] = 1;
        }
        for (const placement::ExpertRef& m : placement::kV41MassiveExperts) {
            CAPTURE(m.layer);
            CAPTURE(m.expert);
            CHECK(hot[std::size_t{m.layer} * kExperts + m.expert] == 1);
        }
        // The Fill is the expert-major order over the non-Hot records, slots - reserve_floor of them.
        REQUIRE(pl.host_loads.size() == kHostSlots - 1);
        const auto order = placement::expert_major_fill_order(b.host, policy.heat(), hot, kLayers, kExperts);
        REQUIRE(order.size() == pl.host_loads.size());
        for (std::size_t i = 0; i < order.size(); ++i) {
            CAPTURE(i);
            CHECK(pl.host_loads[i].layer == order[i].layer);
            CHECK(pl.host_loads[i].expert == order[i].expert);
            CHECK(hot[std::size_t{pl.host_loads[i].layer} * kExperts + pl.host_loads[i].expert] == 0);
        }

        // Host Cache Fill: one lane, reads held until open(); a Demand Read of the last queued record joins its Fill.
        GatedHostReads host_reads(stride);
        hostcache::HostCacheConfig hcfg{};
        hcfg.layers = kLayers;
        hcfg.experts = kExperts;
        hcfg.register_with_hip = true;
        hcfg.touch_threads = 2;
        hostcache::HostCache host_cache(b.host, records, host_reads, hcfg);
        REQUIRE(host_cache.pool().hip_registered());

        std::atomic<bool> fill_done{false};
        hostcache::HostCacheLoadReport fill_report{};
        host_cache.start_fill(pl.host_loads, [&](const hostcache::HostCacheLoadReport& r) {
            fill_report = r;
            fill_done.store(true, std::memory_order_release);
        });
        REQUIRE(host_reads.wait_submitted(1));
        const placement::Prefetch last = pl.host_loads.back();
        const std::uint64_t last_idx = std::uint64_t{last.layer} * kExperts + last.expert;
        CHECK(host_reads.bytes().count(last_idx) == 0);  // still queued behind the one lane
        const auto last_slot = host_cache.find(last.layer, last.expert);
        REQUIRE(last_slot.has_value());
        if (!(last_slot)) {
            std::abort();
        }
        CHECK(host_cache.state(*last_slot) == hostcache::HostCache::State::loading);
        host_cache.demand(*last_slot);
        CHECK(host_reads.demanded().count(last_idx) == 1);
        host_reads.open();
        host_cache.wait_fill();  // Reproducible Mode: the Fill lands before serving
        CHECK(fill_done.load(std::memory_order_acquire));
        CHECK(fill_report.experts == pl.host_loads.size());
        CHECK(fill_report.failed == 0);
        const auto fill_results = host_cache.commit_loads();
        CHECK(fill_results.size() == pl.host_loads.size());
        for (const placement::Result& r : fill_results) {
            CHECK(r.status == placement::Result::Status::done);
        }
        for (const placement::Prefetch& p : pl.host_loads) {
            const auto s = host_cache.find(p.layer, p.expert);
            REQUIRE(s.has_value());
            if (!(s)) {
                std::abort();
            }
            CHECK(host_cache.state(*s) == hostcache::HostCache::State::resident);
            CHECK(check_pattern({s->data, expert_bytes}, std::uint64_t{p.layer} * kExperts + p.expert));
        }
        // Zero duplicate reads: every Fill record, the joined one included, read once, and nothing else.
        const auto host_bytes = host_reads.bytes();
        CHECK(host_bytes.size() == pl.host_loads.size());
        for (const auto& [idx, n] : host_bytes) {
            CAPTURE(idx);
            CHECK(n == expert_bytes);
            CHECK(hot[idx] == 0);
        }

        // ExpertCache initial load from the Reader (Hot Experts are not in the Host Cache: exclusive residency).
        amiom::test::TempDir tmp;
        const std::filesystem::path pack = tmp.path("coded.gguf");
        const int fd = ::open(pack.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
        REQUIRE(fd >= 0);
        REQUIRE(::ftruncate(fd, static_cast<off_t>(kRecords * stride)) == 0);
        ::close(fd);
        std::mutex ssd_m;
        std::map<std::uint64_t, std::uint64_t> ssd_bytes;
        reader::ReaderFiles files{};
        files.coded = {pack};
        files.disk_of = [](const std::filesystem::path&) { return std::string("nvme0n1"); };
        files.part_io = [&](const reader::PartRead& p) {
            const std::uint64_t idx = p.offset / stride;
            fill_pattern(p.dst, idx, p.offset % stride);
            std::lock_guard lk(ssd_m);
            ssd_bytes[idx] += p.dst.size();
        };
        reader::ReaderConfig rcfg{};
        rcfg.depth = {{"nvme0n1", 4}};
        reader::Reader reader(files, rcfg);

        model::ExpertSlotTable table;
        table.world_size = 1;
        table.num_layers = kLayers;
        table.num_experts = kExperts;
        table.layer_formats.assign(kLayers, model::LayerExpertFormat{dtypes, slices});
        table.map.assign(kRecords, model::ExpertSlot{-1, -1});
        table.pools.resize(1);
        table.pools[0].resize(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            const std::uint32_t n = pl.cards[0].slots[static_cast<std::size_t>(l)];
            REQUIRE(n > 0);
            auto& pool = table.pools[0][static_cast<std::size_t>(l)];
            pool.w1 = create_device_tensor(Shape{n, shapes[0][0], shapes[0][1]}, dtypes[0], dev);
            pool.w3 = create_device_tensor(Shape{n, shapes[1][0], shapes[1][1]}, dtypes[1], dev);
            pool.w2 = create_device_tensor(Shape{n, shapes[2][0], shapes[2][1]}, dtypes[2], dev);
            pool.expert_ids.assign(n, -1);
        }

        PromotionPacingGate gate;
        ExpertCacheConfig cfg{};
        cfg.promotion_chunk_bytes = std::size_t{64} * 1024;
        cfg.copies_feed_promotions = true;
        ExpertCache cache({&dev}, table, &host_cache, &reader, gate, cfg, records);
        cache.mark_compute_step_complete(0);

        InitialLoadReport load_report{};
        cache.start_initial_load(pl.cards, [&](const InitialLoadReport& r) { load_report = r; });
        cache.wait_initial_load();
        CHECK(load_report.experts == loads.size());
        CHECK(load_report.failed == 0);
        const auto results = wait_commit(cache, loads.size());
        REQUIRE(results.size() == loads.size());
        for (const placement::Result& r : results) {
            CHECK(r.status == placement::Result::Status::done);
        }
        cache.wait_ready_on_compute(0);

        // Every pin is resident on card 0 with its record's bytes.
        for (const placement::ExpertRef& m : placement::kV41MassiveExperts) {
            CAPTURE(m.layer);
            CAPTURE(m.expert);
            const auto s = cache.slot(m.layer, m.expert);
            REQUIRE(s.rank == 0);
            const auto& pool = table.pools[0][m.layer];
            std::vector<std::byte> got(expert_bytes);
            const auto su = static_cast<std::size_t>(s.slot);
            copy_to_host(dev.compute_stream(), pool.w1, su * slices[0], {got.data(), slices[0]}, false);
            copy_to_host(dev.compute_stream(), pool.w3, su * slices[1], {got.data() + slices[0], slices[1]}, false);
            copy_to_host(
                dev.compute_stream(),
                pool.w2,
                su * slices[2],
                {got.data() + slices[0] + slices[1], slices[2]},
                /*blocking=*/true);
            CHECK(check_pattern(got, std::uint64_t{m.layer} * kExperts + m.expert));
        }
        // Zero duplicate reads: each Hot record read once from the Reader, none of them also in the Host Cache.
        std::lock_guard lk(ssd_m);
        CHECK(ssd_bytes.size() == loads.size());
        for (const auto& [idx, n] : ssd_bytes) {
            CAPTURE(idx);
            CHECK(n == expert_bytes);
            CHECK(hot[idx] == 1);
            CHECK(host_bytes.count(idx) == 0);
        }
    }
}

}  // namespace amiom::cache
