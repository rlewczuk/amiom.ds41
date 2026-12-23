// SPDX-License-Identifier: Apache-2.0

#include "amiom/cache/expert_cache.hpp"

#include <algorithm>
#include <array>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cache/expert_cache.hpp"
#include "cache/promotion_pipeline.hpp"
#include "cache/residency.hpp"

namespace amiom::cache {

namespace detail {

DeviceSlotWriter::DeviceSlotWriter(
    std::vector<Device*> devices, model::ExpertSlotTable& table, LoanedSlotPool* loaned_pool) :
    devices_(std::move(devices)), table_(table), loaned_pool_(loaned_pool) {
    if (devices_.size() != static_cast<std::size_t>(table_.world_size)) {
        throw std::invalid_argument(
            "DeviceSlotWriter: devices.size() (" + std::to_string(devices_.size()) +
            ") does not match ExpertSlotTable::world_size (" + std::to_string(table_.world_size) + ")");
    }
    ranks_.reserve(devices_.size());
    for (std::size_t r = 0; r < devices_.size(); ++r) {
        if (devices_[r] == nullptr) {
            throw std::invalid_argument("DeviceSlotWriter: null Device* at rank " + std::to_string(r));
        }
        ranks_.push_back(std::make_unique<RankState>());
    }

    for (int r = 0; r < table_.world_size; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        for (int l = 0; l < table_.num_layers; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            const auto& pool = table_.pools[ru][lu];
            const std::size_t num_slots = pool.expert_ids.size();
            if (num_slots == 0u) {
                continue;
            }
            const auto& fmt = table_.layer_formats[lu];
            const std::array<const Tensor*, 3> mats{&pool.w1, &pool.w3, &pool.w2};
            for (std::size_t m = 0; m < 3u; ++m) {
                if (!mats[m]->buffer()) {
                    throw std::invalid_argument(
                        "DeviceSlotWriter: empty pool tensor at rank " + std::to_string(r) + " layer " +
                        std::to_string(l) + " matrix " + std::to_string(m));
                }
                if (&mats[m]->device() != devices_[ru]) {
                    throw std::invalid_argument(
                        "DeviceSlotWriter: pool tensor device mismatch at rank " + std::to_string(r) + " layer " +
                        std::to_string(l));
                }
                const std::size_t required = num_slots * fmt.matrix_slice_bytes[m];
                if (fmt.matrix_slice_bytes[m] == 0u || mats[m]->byte_size() < required) {
                    throw std::invalid_argument(
                        "DeviceSlotWriter: pool tensor too small at rank " + std::to_string(r) + " layer " +
                        std::to_string(l) + " matrix " + std::to_string(m));
                }
            }
        }
    }
}

void DeviceSlotWriter::check_rank(int rank) const {
    if (rank < 0 || static_cast<std::size_t>(rank) >= devices_.size()) {
        throw std::invalid_argument("DeviceSlotWriter: rank " + std::to_string(rank) + " out of range");
    }
}

Tensor& DeviceSlotWriter::matrix_tensor(int rank, int layer, int matrix) {
    auto& pool = table_.pools[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer)];
    return matrix == 0 ? pool.w1 : (matrix == 1 ? pool.w3 : pool.w2);
}

const Tensor& DeviceSlotWriter::matrix_tensor(int rank, int layer, int matrix) const {
    const auto& pool = table_.pools[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer)];
    return matrix == 0 ? pool.w1 : (matrix == 1 ? pool.w3 : pool.w2);
}

void DeviceSlotWriter::wait_free(int rank, int layer, std::int32_t slot) {
    check_rank(rank);
    std::shared_ptr<Event> slot_ev;
    std::shared_ptr<Event> step_ev;
    {
        RankState& rs = *ranks_[static_cast<std::size_t>(rank)];
        const std::lock_guard lock(rs.mu);
        if (auto it = rs.free_events.find({layer, slot}); it != rs.free_events.end()) {
            slot_ev = it->second;
        }
        step_ev = rs.step_free_event;
    }
    Stream& transfer = devices_[static_cast<std::size_t>(rank)]->transfer_stream();
    if (slot_ev) {
        slot_ev->wait(transfer);
    }
    if (step_ev) {
        step_ev->wait(transfer);
    }
}

void DeviceSlotWriter::write_h2d(
    int rank, int layer, int matrix, std::int32_t slot, std::size_t byte_offset, std::span<const std::byte> src) {
    check_rank(rank);
    Tensor& dst = matrix_tensor(rank, layer, matrix);
    const std::size_t slice =
        table_.layer_formats[static_cast<std::size_t>(layer)].matrix_slice_bytes[static_cast<std::size_t>(matrix)];
    const std::size_t dst_offset = static_cast<std::size_t>(slot) * slice + byte_offset;
    copy_to_device(devices_[static_cast<std::size_t>(rank)]->transfer_stream(), src, dst, dst_offset);
}

void DeviceSlotWriter::read_d2h(
    int rank, int layer, int matrix, std::int32_t slot, std::size_t byte_offset, std::span<std::byte> dst) {
    check_rank(rank);
    const Tensor& src = matrix_tensor(rank, layer, matrix);
    const std::size_t slice =
        table_.layer_formats[static_cast<std::size_t>(layer)].matrix_slice_bytes[static_cast<std::size_t>(matrix)];
    const std::size_t src_offset = static_cast<std::size_t>(slot) * slice + byte_offset;
    copy_to_host(devices_[static_cast<std::size_t>(rank)]->transfer_stream(), src, src_offset, dst, /*blocking=*/false);
}

void DeviceSlotWriter::record_ready(int rank, std::uint32_t id) {
    check_rank(rank);
    Device& dev = *devices_[static_cast<std::size_t>(rank)];
    auto ev = std::make_shared<Event>(dev, /*enable_timing=*/false);
    ev->record(dev.transfer_stream());
    RankState& rs = *ranks_[static_cast<std::size_t>(rank)];
    const std::lock_guard lock(rs.mu);
    rs.ready_events.insert_or_assign(id, std::move(ev));
}

bool DeviceSlotWriter::is_ready(int rank, std::uint32_t id) {
    check_rank(rank);
    std::shared_ptr<Event> ev;
    {
        RankState& rs = *ranks_[static_cast<std::size_t>(rank)];
        const std::lock_guard lock(rs.mu);
        auto it = rs.ready_events.find(id);
        if (it == rs.ready_events.end()) {
            return true;
        }
        ev = it->second;
    }
    return ev->query();
}

void DeviceSlotWriter::record_free(int rank, int layer, std::int32_t slot) {
    check_rank(rank);
    Device& dev = *devices_[static_cast<std::size_t>(rank)];
    auto ev = std::make_shared<Event>(dev, /*enable_timing=*/false);
    ev->record(dev.compute_stream());
    RankState& rs = *ranks_[static_cast<std::size_t>(rank)];
    const std::lock_guard lock(rs.mu);
    rs.free_events.insert_or_assign({layer, slot}, std::move(ev));
}

void DeviceSlotWriter::wait_free_loaned(int rank, int layer, std::int32_t slot) {
    check_rank(rank);
    std::shared_ptr<Event> slot_ev;
    {
        RankState& rs = *ranks_[static_cast<std::size_t>(rank)];
        const std::lock_guard lock(rs.mu);
        if (auto it = rs.loaned_free_events.find({layer, slot}); it != rs.loaned_free_events.end()) {
            slot_ev = it->second;
        }
    }
    if (slot_ev) {
        slot_ev->wait(devices_[static_cast<std::size_t>(rank)]->transfer_stream());
    }
}

void DeviceSlotWriter::write_h2d_loaned(
    int rank, int layer, int matrix, std::int32_t slot, std::size_t byte_offset, std::span<const std::byte> src) {
    check_rank(rank);
    if (loaned_pool_ == nullptr) {
        throw std::logic_error("DeviceSlotWriter: loaned slot write without a LoanedSlotPool");
    }
    std::optional<LoanedPoolTensors> tensors = loaned_pool_->pool_tensors(rank, layer);
    if (!tensors.has_value()) {
        throw std::invalid_argument(
            "DeviceSlotWriter: no attached loaned pool at rank " + std::to_string(rank) + " layer " +
            std::to_string(layer));
    }
    const std::int32_t count = loaned_pool_->slot_count(rank, layer);
    if (count <= 0 || slot < 0 || slot >= count) {
        throw std::invalid_argument("DeviceSlotWriter: loaned slot out of range");
    }
    Tensor* dst = matrix == 0 ? &tensors->w1 : (matrix == 1 ? &tensors->w3 : &tensors->w2);
    const std::size_t slice = dst->byte_size() / static_cast<std::size_t>(count);
    const std::size_t dst_offset = static_cast<std::size_t>(slot) * slice + byte_offset;
    copy_to_device(devices_[static_cast<std::size_t>(rank)]->transfer_stream(), src, *dst, dst_offset);
}

void DeviceSlotWriter::record_free_loaned(int rank, int layer, std::int32_t slot) {
    check_rank(rank);
    Device& dev = *devices_[static_cast<std::size_t>(rank)];
    auto ev = std::make_shared<Event>(dev, /*enable_timing=*/false);
    ev->record(dev.compute_stream());
    RankState& rs = *ranks_[static_cast<std::size_t>(rank)];
    const std::lock_guard lock(rs.mu);
    rs.loaned_free_events.insert_or_assign({layer, slot}, std::move(ev));
}

void DeviceSlotWriter::mark_compute_step_complete(int rank) {
    check_rank(rank);
    Device& dev = *devices_[static_cast<std::size_t>(rank)];
    auto ev = std::make_shared<Event>(dev, /*enable_timing=*/false);
    ev->record(dev.compute_stream());
    RankState& rs = *ranks_[static_cast<std::size_t>(rank)];
    const std::lock_guard lock(rs.mu);
    rs.step_free_event = std::move(ev);
}

void DeviceSlotWriter::wait_ready_on_compute(int rank, std::uint32_t id) {
    check_rank(rank);
    std::shared_ptr<Event> ev;
    {
        RankState& rs = *ranks_[static_cast<std::size_t>(rank)];
        const std::lock_guard lock(rs.mu);
        auto it = rs.ready_events.find(id);
        if (it == rs.ready_events.end()) {
            return;
        }
        ev = std::move(it->second);
        rs.ready_events.erase(it);
        rs.latest_ready_event = ev;
    }
    ev->wait(devices_[static_cast<std::size_t>(rank)]->compute_stream());
}

void DeviceSlotWriter::wait_ready_on_compute_all(int rank) {
    check_rank(rank);
    std::shared_ptr<Event> ev;
    {
        RankState& rs = *ranks_[static_cast<std::size_t>(rank)];
        const std::lock_guard lock(rs.mu);
        ev = rs.latest_ready_event;
    }
    if (ev) {
        ev->wait(devices_[static_cast<std::size_t>(rank)]->compute_stream());
    }
}

void DeviceSlotWriter::drop_ready(int rank, std::uint32_t id) {
    check_rank(rank);
    RankState& rs = *ranks_[static_cast<std::size_t>(rank)];
    const std::lock_guard lock(rs.mu);
    rs.ready_events.erase(id);
}

void DeviceSlotWriter::finish() {
    for (Device* dev : devices_) {
        dev->transfer_stream().synchronize();
    }
}

}  // namespace detail

struct ExpertCache::State {
    enum class PendingPhase : std::uint8_t {
        single_pass,   // spare-slot promotion (optional D2H + H2D) or initial load
        in_place_d2h,  // zero-spare Phase 1: D2H only while victim stays Hot & reserved
        in_place_h2d,  // zero-spare Phase 2: victim already evicted (+ committed to HostCache), H2D into target_slot
    };

    struct Pending {
        std::uint32_t id = 0;
        int rank = 0;
        int layer = 0;
        int expert = 0;
        int replaces = -1;
        std::int32_t target_slot = -1;
        std::int32_t victim_slot = -1;
        bool is_load = false;
        PendingPhase phase = PendingPhase::single_pass;
        bool cancel_requested = false;
        float phase1_queue_ms = 0.0f;
        float phase1_total_ms = 0.0f;
        std::optional<hostcache::HostSlot> pinned_source{};
        std::optional<hostcache::HostSlot> demotion_slot{};
        bool loaned = false;
    };

    State(
        model::ExpertSlotTable& slot_table,
        hostcache::HostCache* hc,
        reader::Reader* rdr,
        PromotionPacingGate& gate,
        const ExpertCacheConfig& cfg,
        std::span<const std::array<FileRange, 3>> records) :
        table(slot_table),
        config(cfg),
        residency(slot_table),
        loaned(slot_table.world_size, slot_table.num_layers, slot_table.num_experts),
        host_cache(hc),
        reader(rdr),
        pacing_gate(gate) {
        if (config.promotion_chunk_bytes == 0u) {
            throw std::invalid_argument("ExpertCache: promotion_chunk_bytes must be > 0");
        }
        if (!records.empty()) {
            const std::size_t expected =
                static_cast<std::size_t>(residency.num_layers()) * static_cast<std::size_t>(residency.num_experts());
            if (records.size() != expected) {
                throw std::invalid_argument(
                    "ExpertCache: expert_records size (" + std::to_string(records.size()) +
                    ") does not match num_layers * num_experts (" + std::to_string(expected) + ")");
            }
            expert_records.assign(records.begin(), records.end());
            for (int l = 0; l < residency.num_layers(); ++l) {
                const auto& slices = table.layer_formats[static_cast<std::size_t>(l)].matrix_slice_bytes;
                for (int e = 0; e < residency.num_experts(); ++e) {
                    const auto idx = static_cast<std::size_t>(l) * static_cast<std::size_t>(residency.num_experts()) +
                                     static_cast<std::size_t>(e);
                    for (std::size_t m = 0; m < 3u; ++m) {
                        if (slices[m] > 0u && expert_records[idx][m].size != slices[m]) {
                            throw std::invalid_argument(
                                "ExpertCache: expert_records slice size mismatch at layer " + std::to_string(l) +
                                " expert " + std::to_string(e) + " matrix " + std::to_string(m));
                        }
                    }
                }
            }
        }
    }

    void start(SlotWriter& w, std::span<Device* const> devices = {}) {
        writer = &w;
        pipeline = std::make_unique<detail::PromotionPipeline>(
            residency.world_size(), config, *writer, pacing_gate, reader, devices);
    }

    void check_rank(int rank) const {
        if (rank < 0 || rank >= residency.world_size()) {
            throw std::invalid_argument("ExpertCache: rank " + std::to_string(rank) + " out of range");
        }
    }

    void check_range(int layer, int expert) const {
        if (layer < 0 || layer >= residency.num_layers() || expert < 0 || expert >= residency.num_experts()) {
            throw std::invalid_argument(
                "ExpertCache: layer " + std::to_string(layer) + " expert " + std::to_string(expert) + " out of range");
        }
    }

    [[nodiscard]] std::size_t expert_index(int layer, int expert) const noexcept {
        return static_cast<std::size_t>(layer) * static_cast<std::size_t>(residency.num_experts()) +
               static_cast<std::size_t>(expert);
    }

    [[nodiscard]] bool has_resident_ram_copy(int layer, int expert) const {
        if (host_cache == nullptr) {
            return false;
        }
        const auto found = host_cache->find(layer, expert);
        return found.has_value() && host_cache->state(*found) == hostcache::HostCache::State::resident;
    }

    [[nodiscard]] std::optional<hostcache::HostSlot> try_pin_host_source(int layer, int expert) {
        if (!config.copies_feed_promotions || host_cache == nullptr) {
            return std::nullopt;
        }
        const auto found = host_cache->find(layer, expert);
        if (!found.has_value()) {
            return std::nullopt;
        }
        const auto st = host_cache->state(*found);
        const bool valid_state =
            (st == hostcache::HostCache::State::resident) ||
            (st == hostcache::HostCache::State::free && host_cache->landed(*found).load(std::memory_order_acquire) &&
             !host_cache->failed(*found));
        if (!valid_state) {
            return std::nullopt;
        }
        if ((host_cache->flags(*found) & hostcache::HostCache::Flag::pinned) != 0u) {
            return std::nullopt;
        }
        host_cache->pin(*found);
        return found;
    }

    [[nodiscard]] std::shared_ptr<detail::PromotionJob> make_job(const Pending& p) const {
        auto job = std::make_shared<detail::PromotionJob>();
        job->id = p.id;
        job->rank = p.rank;
        job->layer = p.layer;
        job->expert = p.expert;
        job->replaces = p.replaces;
        job->target_slot = p.target_slot;
        job->victim_slot = p.victim_slot;
        job->is_load = p.is_load;
        job->loaned = p.loaned;
        job->d2h_only = (p.phase == PendingPhase::in_place_d2h);
        job->applied = detail::Clock::now();
        job->slice_bytes = table.layer_formats[static_cast<std::size_t>(p.layer)].matrix_slice_bytes;
        if (p.loaned) {
            const std::int32_t count = loaned.slot_count(p.rank, p.layer);
            if (const auto tensors = loaned.pool_tensors(p.rank, p.layer); tensors.has_value() && count > 0) {
                job->slice_bytes = {
                    tensors->w1.byte_size() / static_cast<std::size_t>(count),
                    tensors->w3.byte_size() / static_cast<std::size_t>(count),
                    tensors->w2.byte_size() / static_cast<std::size_t>(count)};
            }
        }
        if (!job->d2h_only) {
            if (p.pinned_source.has_value()) {
                job->host_src = p.pinned_source->data;
            } else if (!p.loaned && !expert_records.empty()) {
                job->has_ssd_ranges = true;
                job->ssd_ranges = expert_records[expert_index(p.layer, p.expert)];
            }
        }
        if (p.demotion_slot.has_value()) {
            job->demotion_dst = p.demotion_slot->data;
        }
        return job;
    }

    void validate(const placement::Decisions& d) const {
        for (std::size_t i = 0; i < d.promote.size(); ++i) {
            const placement::Promotion& p = d.promote[i];
            check_range(p.layer, p.expert);
            check_rank(p.card);
            if (p.replaces >= 0) {
                check_range(p.layer, p.replaces);
            }
            bool repeated = pending.count(p.id) != 0u;
            for (std::size_t j = 0; j < i && !repeated; ++j) {
                repeated = (d.promote[j].id == p.id);
            }
            if (repeated) {
                throw std::invalid_argument("ExpertCache: Promotion id " + std::to_string(p.id) + " is in use");
            }
        }
        for (const placement::Eviction& e : d.evict) {
            check_range(e.layer, e.expert);
            check_rank(e.card);
        }
    }

    void reject(std::uint32_t id) {
        results.push_back(placement::Result{id, placement::Result::Status::cancelled, 0, 0.0f, 0.0f, 0.0f});
        ++stats.rejected;
    }

    void fail_immediate(std::uint32_t id, std::string_view code, const std::string& msg) {
        if (config.warn) {
            config.warn(code, msg);
        }
        results.push_back(placement::Result{id, placement::Result::Status::failed, 0, 0.0f, 0.0f, 0.0f});
        ++stats.failed;
    }

    void promote(const placement::Promotion& p) {
        const int rank = p.card;
        if (frozen || residency.hot(p.layer, p.expert) || residency.promoting(p.layer, p.expert) ||
            p.replaces == p.expert) {
            reject(p.id);
            return;
        }

        model::ExpertSlot victim{-1, -1};
        bool victim_reserved = false;
        if (p.replaces >= 0) {
            victim = residency.slot(p.layer, p.replaces);
            if (victim.rank != rank) {
                reject(p.id);
                return;
            }
            if (!residency.try_reserve_victim_slot(rank, p.layer, victim.slot)) {
                reject(p.id);
                return;
            }
            victim_reserved = true;
        }

        std::int32_t target_slot = -1;
        bool in_place = false;
        if (auto free_slot = residency.take_free(rank, p.layer)) {
            target_slot = *free_slot;
        } else if (p.replaces >= 0) {
            target_slot = victim.slot;
            in_place = true;
        } else {
            reject(p.id);
            return;
        }

        auto release_target = [&]() {
            if (!in_place) {
                residency.release(rank, p.layer, target_slot);
            }
            if (victim_reserved) {
                residency.release_victim_slot(rank, p.layer, victim.slot);
            }
        };

        // Resolve H2D source first so we never run D2H demotion if the incoming expert has no source at all.
        auto pinned_source = try_pin_host_source(p.layer, p.expert);
        const bool has_ssd_fallback = (reader != nullptr && !expert_records.empty());
        if (!pinned_source.has_value() && !has_ssd_fallback) {
            release_target();
            fail_immediate(
                p.id,
                "promotion_failed",
                "layer " + std::to_string(p.layer) + " expert " + std::to_string(p.expert) +
                    ": no HostCache copy and no Reader source available");
            return;
        }

        // Zero-SSD-read async D2H demotion: required when replacing a unique VRAM victim (no resident RAM copy).
        std::optional<hostcache::HostSlot> demotion_slot;
        if (p.replaces >= 0 && config.enable_d2h_demotion && host_cache != nullptr &&
            !has_resident_ram_copy(p.layer, p.replaces)) {
            demotion_slot = host_cache->lease_for_demotion(p.layer, p.replaces);
            if (!demotion_slot.has_value()) {
                if (pinned_source.has_value()) {
                    host_cache->unpin(*pinned_source);
                }
                release_target();
                fail_immediate(
                    p.id,
                    "demotion_failed",
                    "layer " + std::to_string(p.layer) + " victim expert " + std::to_string(p.replaces) +
                        ": HostCache::lease_for_demotion returned no reclaimable slot");
                return;
            }
        }

        PendingPhase phase = PendingPhase::single_pass;
        std::int32_t pending_victim_slot = p.replaces >= 0 ? victim.slot : -1;
        if (in_place) {
            if (demotion_slot.has_value()) {
                // Zero-spare two-phase replacement: Phase 1 runs read-only D2H while victim stays Hot & reserved;
                // absorb() commits demotion, evicts victim, records E_free, and launches Phase 2 H2D.
                phase = PendingPhase::in_place_d2h;
            } else {
                // Victim already has a resident HostCache copy (or D2H disabled): evict and record E_free
                // before issuing write_h2d into victim.slot.
                if (auto evicted = residency.evict(p.layer, p.replaces)) {
                    ++stats.evictions;
                    if (host_cache != nullptr) {
                        host_cache->set_hot(p.layer, p.replaces, false);
                    }
                }
                residency.take(rank, p.layer, target_slot);
                writer->record_free(rank, p.layer, target_slot);
                phase = PendingPhase::in_place_h2d;
                pending_victim_slot = -1;
            }
        }

        residency.set_promoting(p.layer, p.expert, true);
        Pending entry{
            p.id,
            rank,
            p.layer,
            p.expert,
            p.replaces,
            target_slot,
            pending_victim_slot,
            /*is_load=*/false,
            phase,
            /*cancel_requested=*/false,
            0.0f,
            0.0f,
            pinned_source,
            demotion_slot,
        };
        pending.emplace(p.id, entry);
        pipeline->push(make_job(entry));
    }

    // A layer has at most one pending loaned target per rank: slot occupancy is not visible until commit,
    // so any pending loaned Promotion for the (rank, layer) makes the layer busy.
    [[nodiscard]] bool has_pending_loaned_on_layer(int rank, int layer) const {
        for (const auto& [id, p] : pending) {
            if (p.loaned && p.rank == rank && p.layer == layer) {
                return true;
            }
        }
        return false;
    }

    // A committed loaned mapping retains its HostCache source pinned so HostCache::lease_for_demotion() and
    // gc_duplicates() cannot reclaim the sole Host copy for the lifetime of the loaned mapping.
    void keep_loaned_host_pin(int layer, int expert, const hostcache::HostSlot& slot) {
        loaned_host_pins.insert_or_assign(expert_index(layer, expert), slot);
    }

    void release_loaned_host_pin(int layer, int expert) {
        const auto it = loaned_host_pins.find(expert_index(layer, expert));
        if (it == loaned_host_pins.end()) {
            return;
        }
        const hostcache::HostSlot slot = it->second;
        loaned_host_pins.erase(it);
        if (host_cache != nullptr) {
            host_cache->unpin(slot);
        }
    }

    void release_all_loaned_host_pins() noexcept {
        if (host_cache != nullptr) {
            const auto experts = static_cast<std::size_t>(residency.num_experts());
            for (const auto& [key, slot] : loaned_host_pins) {
                try {
                    // The loaned VRAM mapping is gone after release/detach, so the retained Host copy is no
                    // longer a duplicate of a VRAM copy and must not be reclaimable by D2H demotion.
                    const int layer = static_cast<int>(key / experts);
                    const int expert = static_cast<int>(key % experts);
                    host_cache->set_hot(layer, expert, false);
                    host_cache->unpin(slot);
                } catch (...) {
                }
            }
        }
        loaned_host_pins.clear();
    }

    void promote_loaned(const placement::Promotion& p) {
        const int rank = p.card;
        if (frozen || p.replaces == p.expert || residency.hot(p.layer, p.expert) ||
            residency.promoting(p.layer, p.expert) || loaned.lookup(p.layer, p.expert).has_value() ||
            has_pending_loaned_on_layer(rank, p.layer)) {
            reject(p.id);
            return;
        }

        std::optional<LoanedSlot> victim;
        if (p.replaces >= 0) {
            if (residency.hot(p.layer, p.replaces) || residency.promoting(p.layer, p.replaces)) {
                reject(p.id);
                return;
            }
            victim = loaned.lookup(p.layer, p.replaces);
            if (!victim.has_value() || victim->rank != rank) {
                reject(p.id);
                return;
            }
        } else if (!loaned.lowest_free_slot(rank, p.layer).has_value()) {
            reject(p.id);
            return;
        }

        auto pinned_source = try_pin_host_source(p.layer, p.expert);
        if (!pinned_source.has_value()) {
            fail_immediate(
                p.id,
                "promotion_failed",
                "layer " + std::to_string(p.layer) + " expert " + std::to_string(p.expert) +
                    ": loaned Promotions require a resident HostCache copy");
            return;
        }

        if (victim.has_value()) {
            if (loaned.evict(p.layer, p.replaces)) {
                writer->record_free_loaned(victim->rank, p.layer, victim->slot);
                ++stats.evictions;
                release_loaned_host_pin(p.layer, p.replaces);
                if (host_cache != nullptr) {
                    host_cache->set_hot(p.layer, p.replaces, false);
                }
            }
        }

        const auto target_slot = loaned.lowest_free_slot(rank, p.layer);
        if (!target_slot.has_value()) {
            if (host_cache != nullptr) {
                host_cache->unpin(*pinned_source);
            }
            reject(p.id);
            return;
        }

        Pending entry{
            p.id,
            rank,
            p.layer,
            p.expert,
            p.replaces,
            *target_slot,
            /*victim_slot=*/-1,
            /*is_load=*/false,
            PendingPhase::single_pass,
            /*cancel_requested=*/false,
            0.0f,
            0.0f,
            pinned_source,
            /*demotion_slot=*/std::nullopt,
            /*loaned=*/true,
        };
        pending.emplace(p.id, entry);
        pipeline->push(make_job(entry));
    }

    void cancel_pending(std::uint32_t id) {
        auto it = pending.find(id);
        if (it == pending.end()) {
            return;
        }
        if (pipeline->cancel(id) != detail::PromotionPipeline::CancelOutcome::queued) {
            it->second.cancel_requested = true;
            return;  // In-flight or already awaiting_ready: settles in absorb().
        }
        const Pending p = it->second;
        pending.erase(it);
        if (p.pinned_source.has_value() && host_cache != nullptr) {
            host_cache->unpin(*p.pinned_source);
        }
        if (p.demotion_slot.has_value() && host_cache != nullptr) {
            host_cache->commit_demotion(*p.demotion_slot, false);
        }
        if (p.loaned) {
            results.push_back(placement::Result{id, placement::Result::Status::cancelled, 0, 0.0f, 0.0f, 0.0f});
            ++stats.cancelled;
            return;
        }
        if (p.phase == PendingPhase::in_place_d2h) {
            residency.release_victim_slot(p.rank, p.layer, p.victim_slot);
        } else {
            residency.release(p.rank, p.layer, p.target_slot);
            if (p.victim_slot >= 0) {
                residency.release_victim_slot(p.rank, p.layer, p.victim_slot);
            }
        }
        residency.set_promoting(p.layer, p.expert, false);
        results.push_back(placement::Result{id, placement::Result::Status::cancelled, 0, 0.0f, 0.0f, 0.0f});
        ++stats.cancelled;
    }

    void absorb() {
        if (config.warn) {
            for (const std::string& notice : pipeline->take_pin_errors()) {
                config.warn("reader_cpus_ignored", notice);
            }
        }

        for (const placement::Eviction& e : pending_evictions) {
            if (const auto loaned_slot = loaned.lookup(e.layer, e.expert); loaned_slot.has_value()) {
                const int rank = loaned_slot->rank;
                const std::int32_t slot = loaned_slot->slot;
                if (loaned.evict(e.layer, e.expert)) {
                    writer->record_free_loaned(rank, e.layer, slot);
                    ++stats.evictions;
                    release_loaned_host_pin(e.layer, e.expert);
                    if (host_cache != nullptr) {
                        host_cache->set_hot(e.layer, e.expert, false);
                    }
                }
                continue;
            }
            const model::ExpertSlot cur = residency.slot(e.layer, e.expert);
            if (cur.rank == e.card && !residency.is_victim_slot_reserved(cur.rank, e.layer, cur.slot)) {
                (void)residency.evict(e.layer, e.expert);
                writer->record_free(cur.rank, e.layer, cur.slot);
                ++stats.evictions;
                if (host_cache != nullptr) {
                    host_cache->set_hot(e.layer, e.expert, false);
                }
            }
        }
        pending_evictions.clear();

        auto freshly_finished = pipeline->take_finished();
        for (auto& f : freshly_finished) {
            awaiting_ready.push_back(std::move(f));
        }

        std::vector<detail::PipelineFinished> still_waiting;
        still_waiting.reserve(awaiting_ready.size());
        for (detail::PipelineFinished& f : awaiting_ready) {
            if (f.event_recorded && !writer->is_ready(f.rank, f.id)) {
                still_waiting.push_back(std::move(f));
                continue;
            }

            auto it = pending.find(f.id);
            if (it == pending.end()) {
                if (f.event_recorded) {
                    writer->drop_ready(f.rank, f.id);
                }
                continue;
            }

            if (it->second.loaned) {
                const Pending p = it->second;
                pending.erase(it);

                auto status = f.status;
                if (status == placement::Result::Status::done && (frozen || p.cancel_requested)) {
                    status = placement::Result::Status::cancelled;
                }

                if (status == placement::Result::Status::done) {
                    (void)loaned.assign(p.rank, p.layer, p.target_slot, p.expert);
                    if (f.event_recorded) {
                        writer->wait_ready_on_compute(p.rank, p.id);
                    }
                    if (host_cache != nullptr) {
                        if (p.pinned_source.has_value()) {
                            keep_loaned_host_pin(p.layer, p.expert, *p.pinned_source);
                        }
                        host_cache->set_hot(p.layer, p.expert, true);
                    }
                    ++stats.done;
                    stats.h2d_promotion_bytes += f.h2d_bytes;
                    stats.ssd_promotion_bytes += f.ssd_bytes;
                    stats.from_host += f.from_host ? 1u : 0u;
                    stats.read_ms += f.read_ms;
                    stats.upload_ms += f.upload_ms;
                    stats.total_ms += f.total_ms;
                } else {
                    if (p.pinned_source.has_value() && host_cache != nullptr) {
                        host_cache->unpin(*p.pinned_source);
                    }
                    if (f.event_recorded) {
                        writer->drop_ready(p.rank, p.id);
                    }
                    if (status == placement::Result::Status::failed) {
                        ++stats.failed;
                        if (config.warn) {
                            config.warn(
                                "promotion_failed",
                                "layer " + std::to_string(p.layer) + " expert " + std::to_string(p.expert) + ": " +
                                    f.cause);
                        }
                    } else {
                        ++stats.cancelled;
                    }
                }

                results.push_back(placement::Result{p.id, status, f.h2d_bytes, f.queue_ms, f.read_ms, f.upload_ms});
                continue;
            }

            // Two-phase zero-spare replacement: settle Phase 1 D2H before evicting victim and launching Phase 2 H2D.
            if (it->second.phase == PendingPhase::in_place_d2h) {
                if (f.event_recorded) {
                    writer->drop_ready(f.rank, f.id);
                }
                auto phase1_status = f.status;
                if (phase1_status == placement::Result::Status::done && (frozen || it->second.cancel_requested)) {
                    phase1_status = placement::Result::Status::cancelled;
                }
                if (f.d2h_completed) {
                    stats.d2h_demotion_bytes += f.d2h_bytes;
                }

                if (phase1_status == placement::Result::Status::done && f.d2h_completed) {
                    Pending& p = it->second;
                    if (p.demotion_slot.has_value() && host_cache != nullptr) {
                        host_cache->commit_demotion(*p.demotion_slot, true);
                        p.demotion_slot.reset();
                    }
                    if (auto evicted = residency.evict(p.layer, p.replaces)) {
                        ++stats.evictions;
                        if (host_cache != nullptr) {
                            host_cache->set_hot(p.layer, p.replaces, false);
                        }
                    }
                    residency.take(p.rank, p.layer, p.target_slot);
                    writer->record_free(p.rank, p.layer, p.target_slot);
                    p.phase = PendingPhase::in_place_h2d;
                    p.victim_slot = -1;
                    p.phase1_queue_ms = f.queue_ms;
                    p.phase1_total_ms = f.total_ms;
                    pipeline->push(make_job(p));
                    continue;
                }

                const Pending p = it->second;
                pending.erase(it);
                residency.set_promoting(p.layer, p.expert, false);
                if (p.pinned_source.has_value() && host_cache != nullptr) {
                    host_cache->unpin(*p.pinned_source);
                }
                if (p.demotion_slot.has_value() && host_cache != nullptr) {
                    host_cache->commit_demotion(*p.demotion_slot, false);
                }
                residency.release_victim_slot(p.rank, p.layer, p.victim_slot);
                if (phase1_status == placement::Result::Status::failed) {
                    ++stats.failed;
                    if (config.warn) {
                        config.warn(
                            "promotion_failed",
                            "layer " + std::to_string(p.layer) + " expert " + std::to_string(p.expert) + ": " +
                                f.cause);
                    }
                } else {
                    ++stats.cancelled;
                }
                results.push_back(placement::Result{p.id, phase1_status, 0, f.queue_ms, f.read_ms, f.upload_ms});
                continue;
            }

            const Pending p = it->second;
            pending.erase(it);
            residency.set_promoting(p.layer, p.expert, false);

            auto status = f.status;
            if (status == placement::Result::Status::done && (frozen || p.cancel_requested)) {
                status = placement::Result::Status::cancelled;
            }

            // DMA has completed (is_ready == true or no copy enqueued): safe to unpin/commit_demotion.
            if (p.pinned_source.has_value() && host_cache != nullptr) {
                host_cache->unpin(*p.pinned_source);
            }
            const bool victim_evicted = (status == placement::Result::Status::done);
            if (p.demotion_slot.has_value() && host_cache != nullptr) {
                host_cache->commit_demotion(*p.demotion_slot, f.d2h_completed && victim_evicted);
            }
            if (f.d2h_completed) {
                stats.d2h_demotion_bytes += f.d2h_bytes;
            }

            if (status == placement::Result::Status::done) {
                (void)residency.make_hot(p.rank, p.layer, p.expert, p.target_slot);
                if (p.phase == PendingPhase::single_pass && p.replaces >= 0) {
                    if (auto evicted = residency.evict(p.layer, p.replaces)) {
                        writer->record_free(evicted->rank, p.layer, evicted->slot);
                        ++stats.evictions;
                        if (host_cache != nullptr) {
                            host_cache->set_hot(p.layer, p.replaces, false);
                        }
                    }
                }

                if (f.event_recorded) {
                    writer->wait_ready_on_compute(p.rank, p.id);
                }
                if (host_cache != nullptr) {
                    host_cache->set_hot(p.layer, p.expert, true);
                    if (config.gc_duplicates_on_commit) {
                        const placement::ExpertRef ref{
                            static_cast<std::uint16_t>(p.layer), static_cast<placement::Expert>(p.expert)};
                        (void)host_cache->gc_duplicates(std::span<const placement::ExpertRef>(&ref, 1u), 0, 0);
                    }
                }

                ++stats.done;
                stats.h2d_promotion_bytes += f.h2d_bytes;
                if (!p.is_load) {
                    stats.ssd_promotion_bytes += f.ssd_bytes;
                }
                stats.from_host += f.from_host ? 1u : 0u;
                stats.read_ms += f.read_ms;
                stats.upload_ms += f.upload_ms;
                stats.total_ms += p.phase1_total_ms + f.total_ms;
            } else {
                if (f.event_recorded) {
                    writer->drop_ready(p.rank, p.id);
                }
                residency.release(p.rank, p.layer, p.target_slot);
                if (p.victim_slot >= 0) {
                    residency.release_victim_slot(p.rank, p.layer, p.victim_slot);
                }

                if (status == placement::Result::Status::failed) {
                    ++stats.failed;
                    if (config.warn) {
                        config.warn(
                            "promotion_failed",
                            "layer " + std::to_string(p.layer) + " expert " + std::to_string(p.expert) + ": " +
                                f.cause);
                    }
                } else {
                    ++stats.cancelled;
                }
            }

            results.push_back(
                placement::Result{p.id, status, f.h2d_bytes, p.phase1_queue_ms + f.queue_ms, f.read_ms, f.upload_ms});
        }
        awaiting_ready = std::move(still_waiting);
    }

    model::ExpertSlotTable& table;
    ExpertCacheConfig config;
    detail::Residency residency;
    LoanedSlotPool loaned;
    hostcache::HostCache* host_cache = nullptr;
    reader::Reader* reader = nullptr;
    PromotionPacingGate& pacing_gate;
    std::vector<std::array<FileRange, 3>> expert_records;

    std::unique_ptr<SlotWriter> owned_writer;
    SlotWriter* writer = nullptr;

    std::unordered_map<std::uint32_t, Pending> pending;
    std::unordered_map<std::size_t, hostcache::HostSlot> loaned_host_pins;
    std::vector<detail::PipelineFinished> awaiting_ready;
    std::vector<placement::Eviction> pending_evictions;
    std::vector<placement::Result> results;
    ExpertCacheStats stats;
    bool frozen = false;
    bool loads_started = false;

    // Declared last so worker threads stop before any state above is destroyed.
    std::unique_ptr<detail::PromotionPipeline> pipeline;
};

ExpertCache::ExpertCache(
    std::vector<Device*> devices,
    model::ExpertSlotTable& slot_table,
    hostcache::HostCache* host_cache,
    reader::Reader* reader,
    PromotionPacingGate& pacing_gate,
    const ExpertCacheConfig& config,
    std::span<const std::array<FileRange, 3>> expert_records) :
    state_(std::make_unique<State>(slot_table, host_cache, reader, pacing_gate, config, expert_records)) {
    state_->owned_writer = std::make_unique<detail::DeviceSlotWriter>(devices, slot_table, &state_->loaned);
    state_->start(*state_->owned_writer, devices);
}

ExpertCache::ExpertCache(
    model::ExpertSlotTable& slot_table,
    SlotWriter& writer,
    hostcache::HostCache* host_cache,
    reader::Reader* reader,
    PromotionPacingGate& pacing_gate,
    const ExpertCacheConfig& config,
    std::span<const std::array<FileRange, 3>> expert_records) :
    state_(std::make_unique<State>(slot_table, host_cache, reader, pacing_gate, config, expert_records)) {
    state_->start(writer);
}

ExpertCache::~ExpertCache() {
    if (!state_) {
        return;
    }
    State& s = *state_;
    s.pipeline.reset();
    if (s.writer != nullptr) {
        try {
            s.writer->finish();
        } catch (...) {
        }
    }
    for (const auto& [id, p] : s.pending) {
        if (p.pinned_source.has_value() && s.host_cache != nullptr) {
            try {
                s.host_cache->unpin(*p.pinned_source);
            } catch (...) {
            }
        }
        if (p.demotion_slot.has_value() && s.host_cache != nullptr) {
            try {
                s.host_cache->commit_demotion(*p.demotion_slot, false);
            } catch (...) {
            }
        }
        if (s.writer != nullptr) {
            try {
                s.writer->drop_ready(p.rank, id);
            } catch (...) {
            }
        }
    }
    s.pending.clear();
    s.awaiting_ready.clear();
    s.release_all_loaned_host_pins();
    try {
        s.loaned.detach_all();
    } catch (...) {
    }
    s.owned_writer.reset();
}

void ExpertCache::start_initial_load(
    std::span<const placement::CardPlacement> placements, std::function<void(const InitialLoadReport&)> done) {
    State& s = *state_;
    if (s.loads_started) {
        throw std::logic_error("ExpertCache: start_initial_load() called twice");
    }
    if (placements.size() != static_cast<std::size_t>(s.residency.world_size())) {
        throw std::invalid_argument(
            "ExpertCache: start_initial_load() placements size (" + std::to_string(placements.size()) +
            ") does not match world_size (" + std::to_string(s.residency.world_size()) + ")");
    }

    // Validate all loads before mutating state.
    std::set<std::uint32_t> seen_ids;
    std::set<std::pair<int, int>> seen_experts;
    std::vector<std::vector<std::int32_t>> loads_per_rl(
        static_cast<std::size_t>(s.residency.world_size()),
        std::vector<std::int32_t>(static_cast<std::size_t>(s.residency.num_layers()), 0));

    std::size_t total_loads = 0;
    for (int r = 0; r < s.residency.world_size(); ++r) {
        const auto ru = static_cast<std::size_t>(r);
        const auto& cp = placements[ru];
        if (!cp.slots.empty() && cp.slots.size() != static_cast<std::size_t>(s.residency.num_layers())) {
            throw std::invalid_argument("ExpertCache: CardPlacement::slots layer count mismatch");
        }
        for (const placement::Promotion& p : cp.loads) {
            s.check_range(p.layer, p.expert);
            if (p.card != 0 && p.card != r) {
                throw std::invalid_argument(
                    "ExpertCache: initial load id " + std::to_string(p.id) + " card " + std::to_string(p.card) +
                    " disagrees with placement rank " + std::to_string(r));
            }
            if (s.pending.count(p.id) != 0u || !seen_ids.insert(p.id).second) {
                throw std::invalid_argument("ExpertCache: initial load id " + std::to_string(p.id) + " repeats");
            }
            if (s.residency.hot(p.layer, p.expert) || s.residency.promoting(p.layer, p.expert) ||
                !seen_experts.insert({p.layer, p.expert}).second) {
                throw std::invalid_argument(
                    "ExpertCache: initial load repeats or targets already-hot expert (" + std::to_string(p.layer) +
                    ", " + std::to_string(p.expert) + ")");
            }
            ++loads_per_rl[ru][static_cast<std::size_t>(p.layer)];
            if (loads_per_rl[ru][static_cast<std::size_t>(p.layer)] > s.residency.slot_count(r, p.layer)) {
                throw std::invalid_argument(
                    "ExpertCache: initial loads exceed slot count on rank " + std::to_string(r) + " layer " +
                    std::to_string(p.layer));
            }
            ++total_loads;
        }
    }

    s.loads_started = true;
    if (s.frozen) {
        s.pipeline->start_loads(0, static_cast<std::uint32_t>(total_loads), std::move(done));
        for (const auto& cp : placements) {
            for (const placement::Promotion& p : cp.loads) {
                s.reject(p.id);
            }
        }
        return;
    }

    std::vector<std::shared_ptr<detail::PromotionJob>> jobs;
    jobs.reserve(total_loads);
    std::uint32_t immediate_failed = 0;

    for (int r = 0; r < s.residency.world_size(); ++r) {
        const auto ru = static_cast<std::size_t>(r);
        for (const placement::Promotion& p : placements[ru].loads) {
            const auto free_slot = s.residency.take_free(r, p.layer);
            if (!free_slot.has_value()) {
                ++immediate_failed;
                s.fail_immediate(
                    p.id,
                    "promotion_failed",
                    "initial load layer " + std::to_string(p.layer) + " expert " + std::to_string(p.expert) +
                        ": no free slot available");
                continue;
            }
            auto pinned_source = s.try_pin_host_source(p.layer, p.expert);
            const bool has_ssd_fallback = (s.reader != nullptr && !s.expert_records.empty());
            if (!pinned_source.has_value() && !has_ssd_fallback) {
                s.residency.release(r, p.layer, *free_slot);
                ++immediate_failed;
                s.fail_immediate(
                    p.id,
                    "promotion_failed",
                    "initial load layer " + std::to_string(p.layer) + " expert " + std::to_string(p.expert) +
                        ": no HostCache copy and no Reader source available");
                continue;
            }
            s.residency.set_promoting(p.layer, p.expert, true);
            State::Pending entry{
                p.id,
                r,
                p.layer,
                p.expert,
                /*replaces=*/-1,
                *free_slot,
                /*victim_slot=*/-1,
                /*is_load=*/true,
                State::PendingPhase::single_pass,
                /*cancel_requested=*/false,
                0.0f,
                0.0f,
                pinned_source,
                /*demotion_slot=*/std::nullopt,
            };
            s.pending.emplace(p.id, entry);
            jobs.push_back(s.make_job(entry));
        }
    }

    s.pipeline->start_loads(jobs.size(), immediate_failed, std::move(done));
    for (auto& job : jobs) {
        s.pipeline->push(std::move(job));
    }
}

void ExpertCache::wait_initial_load() {
    State& s = *state_;
    if (!s.loads_started) {
        throw std::logic_error("ExpertCache: wait_initial_load() before start_initial_load()");
    }
    if (!s.pipeline->write_gate().is_open()) {
        throw std::logic_error("ExpertCache: wait_initial_load() while writes are paused");
    }
    s.pipeline->wait_loads();
    for (;;) {
        s.absorb();
        const bool any_load_pending =
            std::any_of(s.pending.begin(), s.pending.end(), [](const auto& kv) { return kv.second.is_load; });
        if (!any_load_pending) {
            break;
        }
        std::this_thread::yield();
    }
}

void ExpertCache::apply(const placement::Decisions& decisions) {
    State& s = *state_;
    s.validate(decisions);
    if (!s.frozen) {
        for (std::uint32_t id : decisions.cancel) {
            s.cancel_pending(id);
        }
    }
    for (const placement::Promotion& p : decisions.promote) {
        if (p.loaned) {
            s.promote_loaned(p);
        } else {
            s.promote(p);
        }
    }
    if (!s.frozen) {
        s.pending_evictions.insert(s.pending_evictions.end(), decisions.evict.begin(), decisions.evict.end());
    }
}

std::vector<placement::Result> ExpertCache::commit() {
    State& s = *state_;
    s.absorb();
    return std::exchange(s.results, {});
}

std::size_t ExpertCache::drain_loaned_promotions() {
    // Step-barrier call: the caller must have writes unpaused (resume_writes()), or an in-flight loaned worker
    // blocked in WriteGate::enter() cannot observe cancellation and the drain would wait until resume.
    State& s = *state_;
    std::vector<std::uint32_t> ids;
    for (const auto& [id, p] : s.pending) {
        if (p.loaned) {
            ids.push_back(id);
        }
    }
    std::sort(ids.begin(), ids.end());
    for (const std::uint32_t id : ids) {
        auto it = s.pending.find(id);
        if (it != s.pending.end() && it->second.loaned) {
            s.cancel_pending(id);
        }
    }
    for (;;) {
        s.absorb();
        const bool any_pending =
            std::any_of(s.pending.begin(), s.pending.end(), [](const auto& kv) { return kv.second.loaned; });
        if (!any_pending) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return ids.size();
}

void ExpertCache::detach_loaned_pool() {
    State& s = *state_;
    s.release_all_loaned_host_pins();
    s.loaned.detach_all();
}

void ExpertCache::mark_compute_step_complete(int rank) {
    state_->check_rank(rank);
    state_->writer->mark_compute_step_complete(rank);
}

void ExpertCache::wait_ready_on_compute(int rank) {
    state_->check_rank(rank);
    state_->writer->wait_ready_on_compute_all(rank);
}

void ExpertCache::pause_writes() { state_->pipeline->write_gate().close(); }

void ExpertCache::resume_writes() { state_->pipeline->write_gate().open(); }

void ExpertCache::freeze() {
    State& s = *state_;
    s.frozen = true;
    s.pending_evictions.clear();
    std::vector<std::uint32_t> ids;
    ids.reserve(s.pending.size());
    for (const auto& [id, p] : s.pending) {
        ids.push_back(id);
    }
    std::sort(ids.begin(), ids.end());
    for (std::uint32_t id : ids) {
        s.cancel_pending(id);
    }
}

model::ExpertSlot ExpertCache::slot(int layer, int expert) const { return state_->residency.slot(layer, expert); }

std::uint64_t ExpertCache::slot_generation(int rank, int layer, std::int32_t slot) const {
    return state_->residency.slot_generation(rank, layer, slot);
}

LoanedSlotPool& ExpertCache::loaned_pool() noexcept { return state_->loaned; }

const LoanedSlotPool& ExpertCache::loaned_pool() const noexcept { return state_->loaned; }

PromotionPacingGate& ExpertCache::pacing_gate() noexcept { return state_->pacing_gate; }

const PromotionPacingGate& ExpertCache::pacing_gate() const noexcept { return state_->pacing_gate; }

const model::ExpertSlotTable& ExpertCache::slot_table() const noexcept { return state_->table; }

ExpertCacheStats ExpertCache::stats() const { return state_->stats; }

}  // namespace amiom::cache
