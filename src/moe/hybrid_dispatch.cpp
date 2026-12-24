// SPDX-License-Identifier: Apache-2.0

#include "amiom/moe/hybrid_dispatch.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/error.hpp"
#include "amiom/event.hpp"
#include "amiom/host/thread_pool.hpp"
#include "amiom/ops/add.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "moe/moe_internal.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::moe {

using detail::all_mxfp4;
using detail::cast_f32_to_bf16;
using detail::kCastTileRows;
using detail::launch_moe;

namespace {

void validate_shape(const MoeShape& shape) {
    if (shape.layers < 1 || shape.experts < 1 || shape.k < 1 || shape.dim < 1 || shape.inter < 1 ||
        !std::isfinite(shape.swiglu_limit) || !(shape.swiglu_limit > 0.0f)) {
        throw std::invalid_argument("HybridColdExpertHook: invalid MoeShape");
    }
    if (shape.k > shape.experts) {
        throw std::invalid_argument("HybridColdExpertHook: MoeShape k exceeds experts");
    }
}

void validate_config(const HybridDispatchConfig& cfg) {
    if (cfg.max_rows < 1) {
        throw std::invalid_argument("HybridDispatchConfig: max_rows must be positive");
    }
    if (cfg.decode_max_rows < 0) {
        throw std::invalid_argument("HybridDispatchConfig: decode_max_rows must be non-negative");
    }
    if (cfg.decode_staging_slots < 1 || cfg.decode_staging_slots > 8) {
        throw std::invalid_argument("HybridDispatchConfig: decode_staging_slots must be in [1, 8]");
    }
    if (cfg.prefill_stages_per_rank < 2 || cfg.prefill_stages_per_rank > 8) {
        throw std::invalid_argument("HybridDispatchConfig: prefill_stages_per_rank must be in [2, 8]");
    }
    if (cfg.spin_us < 0) {
        throw std::invalid_argument("HybridDispatchConfig: spin_us must be non-negative");
    }
    if (cfg.worker_threads < 0 || cfg.worker_threads > 64) {
        throw std::invalid_argument("HybridDispatchConfig: worker_threads must be in [0, 64]");
    }
    if (cfg.decode_reserve_cpus < 0) {
        throw std::invalid_argument("HybridDispatchConfig: decode_reserve_cpus must be non-negative");
    }
    if (!std::isfinite(cfg.h2d_saturation_queue_us) || cfg.h2d_saturation_queue_us < 0.0) {
        throw std::invalid_argument("HybridDispatchConfig: h2d_saturation_queue_us must be finite and non-negative");
    }
    // Validates the cost-model seeds as well.
    (void)MinimaxSplitter(cfg.seeds);
    for (const int cpu : cfg.worker_cpus) {
        if (cpu < 0) {
            throw std::invalid_argument("HybridDispatchConfig: worker_cpus entries must be non-negative");
        }
    }
}

void validate_layer_formats(const std::vector<model::LayerExpertFormat>& formats, const MoeShape& shape) {
    if (formats.size() != static_cast<std::size_t>(shape.layers)) {
        throw std::invalid_argument("HybridColdExpertHook: layer_formats size mismatch");
    }
    for (const model::LayerExpertFormat& fmt : formats) {
        detail::validate_expert_format("HybridColdExpertHook", fmt, shape);
    }
}

double duration_ms(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    if (b <= a) {
        return 0.0;
    }
    return std::chrono::duration<double, std::milli>(b - a).count();
}

double duration_us(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    if (b <= a) {
        return 0.0;
    }
    return std::chrono::duration<double, std::micro>(b - a).count();
}

void wait_landed_mark(const std::atomic<bool>& mark) {
    std::size_t spins = 0;
    while (!mark.load(std::memory_order_acquire)) {
        if (++spins < 128) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
}

// Owns every Host Cache Stream Slot from the moment stream_slot() returns it: on error waits every submitted
// read to land before ending all slots with madvise_cold_pages=false; on success reports the pool's actual
// MADV_COLD deltas over end_stream(..., true).
struct StreamBatchGuard {
    hostcache::HostCache* cache = nullptr;
    PlacementTelemetry* telemetry = nullptr;
    std::vector<hostcache::HostSlot> slots;    // every acquired slot, ended on release
    std::vector<hostcache::HostSlot> waiting;  // slots with a submitted read that must land first
    bool active = false;

    ~StreamBatchGuard() {
        if (active) {
            try {
                release(false);
            } catch (...) {  // NOLINT(bugprone-empty-catch) -- noexcept destructor cleanup
            }
        }
    }

    void release(bool madvise_cold) {
        if (!active) {
            return;
        }
        active = false;
        for (const hostcache::HostSlot& slot : waiting) {
            wait_landed_mark(cache->landed(slot));
        }
        waiting.clear();
        if (slots.empty()) {
            return;
        }
        const std::uint64_t calls_before = madvise_cold ? cache->pool().madvise_cold_calls() : 0u;
        const std::uint64_t bytes_before = madvise_cold ? cache->pool().madvise_cold_bytes() : 0u;
        cache->end_stream(slots, madvise_cold);
        if (madvise_cold) {
            telemetry->stream_madvise_cold_calls += cache->pool().madvise_cold_calls() - calls_before;
            telemetry->stream_madvise_cold_bytes += cache->pool().madvise_cold_bytes() - bytes_before;
        }
        slots.clear();
    }
};

}  // namespace

PickClassification classify_picks(
    const model::ExpertSlotTable& slots,
    int layer,
    int active_rows,
    int bucket_rows,
    int top_k,
    std::span<const std::int32_t> picks_host,
    std::span<const float> weights_host) {
    if (slots.world_size != 1 && slots.world_size != 2 && slots.world_size != 4) {
        throw std::invalid_argument("classify_picks: unsupported world_size " + std::to_string(slots.world_size));
    }
    if (layer < 0 || layer >= slots.num_layers) {
        throw std::out_of_range(
            "classify_picks: layer " + std::to_string(layer) + " outside [0, " + std::to_string(slots.num_layers) +
            ")");
    }
    if (active_rows < 0 || bucket_rows < active_rows || top_k < 1) {
        throw std::invalid_argument("classify_picks: invalid active_rows/bucket_rows/top_k");
    }
    const std::size_t total_entries = static_cast<std::size_t>(bucket_rows) * static_cast<std::size_t>(top_k);
    const std::size_t live_entries = static_cast<std::size_t>(active_rows) * static_cast<std::size_t>(top_k);
    if (picks_host.size() < total_entries || weights_host.size() < total_entries) {
        throw std::invalid_argument("classify_picks: picks_host/weights_host smaller than bucket_rows * top_k");
    }

    PickClassification out;
    out.local_hot_ids.assign(static_cast<std::size_t>(slots.world_size), std::vector<std::int32_t>(total_entries, -1));
    for (std::size_t idx = 0; idx < live_entries; ++idx) {
        const std::int32_t eid = picks_host[idx];
        if (eid < 0) {
            continue;
        }
        const model::ExpertSlot slot = slots.lookup(layer, eid);
        if (slot.rank >= 0) {
            if (slot.rank >= slots.world_size) {
                throw std::out_of_range("classify_picks: ExpertSlot rank out of range");
            }
            if (slot.slot < 0) {
                throw std::invalid_argument("classify_picks: Hot ExpertSlot has a negative slot");
            }
            out.local_hot_ids[static_cast<std::size_t>(slot.rank)][idx] = slot.slot;
            ++out.hot_picks;
        } else {
            const auto row = static_cast<std::int32_t>(idx / static_cast<std::size_t>(top_k));
            out.cold_entries.push_back(ColdPickEntry{row, eid, weights_host[idx]});
        }
    }
    if (!out.cold_entries.empty()) {
        std::vector<std::int32_t> experts;
        experts.reserve(out.cold_entries.size());
        for (const ColdPickEntry& e : out.cold_entries) {
            experts.push_back(e.expert);
        }
        std::sort(experts.begin(), experts.end());
        experts.erase(std::unique(experts.begin(), experts.end()), experts.end());
        out.unique_cold = std::move(experts);
        std::vector<std::int32_t> index_by_expert(static_cast<std::size_t>(slots.num_experts), -1);
        for (std::size_t i = 0; i < out.unique_cold.size(); ++i) {
            index_by_expert[static_cast<std::size_t>(out.unique_cold[i])] = static_cast<std::int32_t>(i);
        }
        out.cold_rows.assign(out.unique_cold.size(), 0);
        for (const ColdPickEntry& e : out.cold_entries) {
            ++out.cold_rows[static_cast<std::size_t>(index_by_expert[static_cast<std::size_t>(e.expert)])];
        }
    }
    return out;
}

void reduce_f32_ascending(std::span<const F32Contribution> contributions, std::span<float> out) {
    for (const F32Contribution& c : contributions) {
        if (c.values.size() != out.size()) {
            throw std::invalid_argument("reduce_f32_ascending: contribution size does not match out");
        }
    }
    std::fill(out.begin(), out.end(), 0.0f);
    if (contributions.empty() || out.empty()) {
        return;
    }
    std::vector<std::size_t> order(contributions.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
    }
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return contributions[a].expert < contributions[b].expert;
    });
    for (const std::size_t idx : order) {
        const std::span<const float> values = contributions[idx].values;
        for (std::size_t j = 0; j < out.size(); ++j) {
            out[j] = out[j] + values[j];
        }
    }
}

struct HybridColdExpertHook::Impl {
    struct RankDecode {
        Device* device = nullptr;
        std::array<Tensor, 3> weights_slab;  // U8, decode_staging_slots * max slice each
        Tensor picks_dev;                    // I32 [max_rows, top_k]
        Tensor router_weights_dev;           // F32 [max_rows, top_k]
        Tensor accum;                        // F32 [max_rows, dim]
        Tensor tmp;                          // F32 [max_rows, dim]
        Tensor cast_expand;                  // F32 [tile_rows, 4, dim]
        Tensor scratch;                      // U8 [max workspace]
        std::vector<std::int32_t> picks_host;
        std::vector<float> weights_host;
        std::unique_ptr<Event> dma_start;
        std::unique_ptr<Event> dma_done;
        std::unique_ptr<Event> compute_start;
        std::unique_ptr<Event> compute_done;
    };

    struct Resolved {
        std::int32_t expert = 0;
        std::size_t cold_index = 0;
        std::size_t entries_count = 0;
        bool loaned = false;
        bool cpu = false;
        std::int32_t rank = -1;
        const std::byte* record = nullptr;
        const std::atomic<bool>* landed = nullptr;
        cache::LoanedSlot loaned_slot{};
        int destination = -1;
    };

    // Waits any in-flight HostKernel job before destruction (exception unwinding) so cpu_picks/span
    // targets and Host Cache pins stay alive until the workers stop.
    struct KernelJobGuard {
        host::HostKernel* kernel = nullptr;
        bool active = false;

        ~KernelJobGuard() {
            if (active) {
                try {
                    (void)kernel->wait();
                } catch (...) {  // NOLINT(bugprone-empty-catch) -- noexcept destructor cleanup
                }
            }
        }

        template <typename... Args>
        void start(Args&&... args) {
            kernel->start(std::forward<Args>(args)...);
            active = true;
        }

        host::JobTimes wait() {
            active = false;
            return kernel->wait();
        }
    };

    std::vector<Device*> devices;
    const host::HostForm* form = nullptr;
    hostcache::HostCache* host_cache = nullptr;
    cache::ExpertCache* expert_cache = nullptr;
    placement::Policy* policy = nullptr;
    MoeShape shape{};
    HybridDispatchConfig config{};
    CostModelSeeds seeds{};
    DispatchMode mode = DispatchMode::hybrid;
    std::unique_ptr<LayerPlan> layer_plan;
    std::unique_ptr<host::ThreadPool> pool;
    std::unique_ptr<host::HostKernel> kernel;
    std::unique_ptr<DoubleBufferedPrefillH2d> prefill;
    std::vector<RankDecode> ranks;
    PlacementTelemetry telemetry{};

    // Persistent host staging for CPU MoE and metadata copies.
    std::vector<std::uint16_t> x_bf16_host;
    std::vector<float> cpu_x_host;
    std::vector<float> cpu_y_host;

    // Step / policy bookkeeping.
    bool step_pending = false;
    placement::Phase current_phase = placement::Phase::decode;
    int current_tokens = 0;
    std::uint64_t access_step = 1;
    std::vector<placement::ExpertRef> accessed_step;
    std::vector<placement::Result> deferred_results;
    cache::ExpertCacheStats last_cache_stats{};

    [[nodiscard]] const model::ExpertSlotTable& slots() const noexcept { return expert_cache->slot_table(); }

    [[nodiscard]] int world_size() const noexcept { return static_cast<int>(devices.size()); }

    [[nodiscard]] int decode_max_rows() const noexcept {
        return config.decode_max_rows > 0 ? config.decode_max_rows : config.max_rows;
    }

    [[nodiscard]] Stream& compute_stream_for(int rank, const model::ColdExpertDispatchArgs& args) const noexcept {
        if (rank == 0 && args.compute_stream_rank0 != nullptr) {
            return *args.compute_stream_rank0;
        }
        return devices[static_cast<std::size_t>(rank)]->compute_stream();
    }

    [[nodiscard]] const Tensor& x_for_rank(int rank, const model::ColdExpertDispatchArgs& args) const {
        if (!args.ffn_x_per_rank.empty()) {
            return args.ffn_x_per_rank[static_cast<std::size_t>(rank)];
        }
        if (args.ffn_x_device == nullptr) {
            throw std::invalid_argument("HybridColdExpertHook::dispatch: ffn_x_device is null");
        }
        return *args.ffn_x_device;
    }

    [[nodiscard]] std::uint64_t host_form_bytes(int layer, int expert) const {
        const std::array<FileRange, 3> slices = form->locate_slices(layer, expert);
        std::uint64_t total = 0;
        for (const FileRange& f : slices) {
            total += f.size;
        }
        if (total == 0u) {
            const auto& sb = slots().layer_formats[static_cast<std::size_t>(layer)].matrix_slice_bytes;
            total = sb[0] + sb[1] + sb[2];
        }
        return total;
    }

    void account_cache_deltas() {
        const cache::ExpertCacheStats cur = expert_cache->stats();
        if (cur.ssd_promotion_bytes > last_cache_stats.ssd_promotion_bytes) {
            telemetry.ssd_expert_bytes += cur.ssd_promotion_bytes - last_cache_stats.ssd_promotion_bytes;
        }
        if (cur.h2d_promotion_bytes > last_cache_stats.h2d_promotion_bytes) {
            telemetry.h2d_promo_bytes += cur.h2d_promotion_bytes - last_cache_stats.h2d_promotion_bytes;
        }
        if (cur.d2h_demotion_bytes > last_cache_stats.d2h_demotion_bytes) {
            telemetry.d2h_demote_bytes += cur.d2h_demotion_bytes - last_cache_stats.d2h_demotion_bytes;
        }
        last_cache_stats = cur;
    }

    void append_host_results(std::vector<placement::Result>&& results) {
        deferred_results.insert(
            deferred_results.end(), std::make_move_iterator(results.begin()), std::make_move_iterator(results.end()));
    }

    void emit_step_progress() const {
        if (config.step_progress) {
            config.step_progress();
        }
    }

    void wait_landed(const hostcache::HostSlot& slot) {
        const auto& mark = host_cache->landed(slot);
        const auto t0 = std::chrono::steady_clock::now();
        wait_landed_mark(mark);
        telemetry.stall_ms += duration_ms(t0, std::chrono::steady_clock::now());
        emit_step_progress();
    }

    hostcache::HostSlot verify_resolved_slot(int layer, int expert) const {
        const auto after = host_cache->find(layer, expert);
        if (!after.has_value()) {
            throw std::runtime_error(
                "HybridColdExpertHook: Host Cache read failed for layer " + std::to_string(layer) + " expert " +
                std::to_string(expert));
        }
        if (host_cache->failed(*after)) {
            throw std::runtime_error(
                "HybridColdExpertHook: Host Cache slot failed for layer " + std::to_string(layer) + " expert " +
                std::to_string(expert));
        }
        if (!host_cache->landed(*after).load(std::memory_order_acquire)) {
            throw std::runtime_error(
                "HybridColdExpertHook: Host Cache slot still loading for layer " + std::to_string(layer) + " expert " +
                std::to_string(expert));
        }
        return *after;
    }

    hostcache::HostSlot resolve_mapped_slot(
        int layer, int expert, const hostcache::HostSlot& found_slot, bool& did_read) {
        using State = hostcache::HostCache::State;
        did_read = false;
        bool need_commit = false;
        const hostcache::HostSlot slot = found_slot;
        const State st = host_cache->state(slot);
        if (st == State::transient) {
            if (!host_cache->landed(slot).load(std::memory_order_acquire) || host_cache->failed(slot)) {
                bool demanded = false;
                try {
                    host_cache->demand(slot);
                    demanded = true;
                } catch (const std::logic_error&) {
                    if (!host_cache->landed(slot).load(std::memory_order_acquire)) {
                        throw;
                    }
                }
                if (demanded) {
                    did_read = true;
                    wait_landed(slot);
                    need_commit = true;
                }
            }
        } else if (st == State::loading) {
            bool joined = false;
            try {
                host_cache->demand(slot);
                joined = true;
            } catch (const std::logic_error&) {
                // A loading slot leased for D2H demotion cannot be joined from this thread.
                // Settle finished Promotions/demotions and retry briefly before failing.
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                while (std::chrono::steady_clock::now() < deadline) {
                    append_host_results(expert_cache->commit());
                    append_host_results(host_cache->commit_loads());
                    const auto fresh = host_cache->find(layer, expert);
                    if (!fresh.has_value()) {
                        break;
                    }
                    if (!host_cache->landed(*fresh).load(std::memory_order_acquire) ||
                        host_cache->state(*fresh) == State::loading) {
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                        continue;
                    }
                    break;
                }
            }
            if (joined) {
                did_read = true;
                wait_landed(slot);
                need_commit = true;
            }
        }
        if (need_commit) {
            append_host_results(host_cache->commit_loads());
        }
        return verify_resolved_slot(layer, expert);
    }

    std::optional<hostcache::HostSlot> try_lease_offline_slot(
        int layer, int expert, bool allow_fallback, bool& did_read) {
        did_read = false;
        if (const auto found = host_cache->find(layer, expert); found.has_value()) {
            return resolve_mapped_slot(layer, expert, *found, did_read);
        }
        auto leased = host_cache->lease(layer, expert);
        if (!leased.has_value()) {
            if (!allow_fallback) {
                return std::nullopt;
            }
            // Reclaim prior-wave unpinned transients first so we do not stall on an active background fill.
            host_cache->end_waves({});
            leased = host_cache->lease(layer, expert);
            if (!leased.has_value()) {
                try {
                    host_cache->wait_fill(config.step_progress);
                } catch (const std::logic_error&) {
                    // No background fill is running: settle any completed loads already queued.
                    append_host_results(host_cache->commit_loads());
                }
                if (const auto found = host_cache->find(layer, expert); found.has_value()) {
                    return resolve_mapped_slot(layer, expert, *found, did_read);
                }
                host_cache->end_waves({});
                leased = host_cache->lease(layer, expert);
                if (!leased.has_value()) {
                    throw std::runtime_error(
                        "HybridColdExpertHook: no reusable Host Cache slot for layer " + std::to_string(layer) +
                        " expert " + std::to_string(expert));
                }
            }
        }
        const hostcache::HostSlot slot = *leased;
        host_cache->demand(slot);
        did_read = true;
        wait_landed(slot);
        append_host_results(host_cache->commit_loads());
        return verify_resolved_slot(layer, expert);
    }

    void build_mask(
        std::span<const std::int32_t> batch_experts,
        std::span<const std::int32_t> picks_host,
        std::span<const float> weights_host,
        int active_rows,
        int bucket_rows,
        int top_k,
        std::vector<std::int32_t>& mask,
        std::vector<float>& weights) const {
        const std::size_t live = static_cast<std::size_t>(active_rows) * static_cast<std::size_t>(top_k);
        const std::size_t total = static_cast<std::size_t>(bucket_rows) * static_cast<std::size_t>(top_k);
        mask.assign(total, -1);
        weights.assign(total, 0.0f);
        std::vector<std::int32_t> expert_to_slot(static_cast<std::size_t>(shape.experts), -1);
        for (std::size_t s = 0; s < batch_experts.size(); ++s) {
            expert_to_slot[static_cast<std::size_t>(batch_experts[s])] = static_cast<std::int32_t>(s);
        }
        for (std::size_t idx = 0; idx < live; ++idx) {
            const std::int32_t eid = picks_host[idx];
            if (eid < 0 || eid >= shape.experts) {
                continue;
            }
            const std::int32_t slot = expert_to_slot[static_cast<std::size_t>(eid)];
            if (slot >= 0) {
                mask[idx] = slot;
                weights[idx] = weights_host[idx];
            }
        }
    }

    void zero_outputs(const model::ColdExpertDispatchArgs& args, std::span<Tensor> outputs) const {
        const std::size_t R = static_cast<std::size_t>(args.bucket_rows);
        const std::size_t dim = static_cast<std::size_t>(shape.dim);
        const std::size_t bytes = R * dim * sizeof(std::uint16_t);
        if (bytes == 0u) {
            return;
        }
        for (int r = 0; r < world_size(); ++r) {
            Device& dev = *devices[static_cast<std::size_t>(r)];
            Stream& comp = compute_stream_for(r, args);
            amiom::detail::ScopedDevice guard(dev.ordinal());
            AMIOM_HIP_CHECK(hipMemsetAsync(outputs[static_cast<std::size_t>(r)].data(), 0, bytes, comp.raw()));
        }
    }

    struct StreamMiss {
        std::int32_t expert = 0;
        std::uint8_t cls = 0;
    };

    void run_prefill_batch(
        const model::ColdExpertDispatchArgs& args,
        std::span<Tensor> outputs,
        std::span<const PrefillExpertRecord> records,
        bool reset_accum,
        bool finalize) {
        PrefillH2dArgs p{};
        p.layer = args.layer;
        p.active_rows = args.active_rows;
        p.bucket_rows = args.bucket_rows;
        p.top_k = args.top_k;
        p.picks_host = args.picks_host;
        p.weights_host = args.weights_host;
        p.experts = records;
        p.ffn_x_per_rank = args.ffn_x_per_rank;
        p.ffn_x_device = args.ffn_x_device;
        p.cold_out_per_rank = outputs;
        p.compute_stream_rank0 = args.compute_stream_rank0;
        p.reset_accum = reset_accum;
        p.finalize = finalize;
        const PrefillH2dStats before = prefill->stats();
        prefill->execute(p);
        const PrefillH2dStats& after = prefill->stats();
        telemetry.h2d_fetch_bytes += after.h2d_bytes - before.h2d_bytes;
    }

    // Under prefill scan isolation: hits accumulate first, then offline misses stream through Host Cache Stream
    // Slots in bounded batches (the available Reserve per class), ending each batch only after the synchronized
    // prefill execute that consumed its slot memory.
    void execute_prefill_streamed(
        const model::ColdExpertDispatchArgs& args,
        std::span<Tensor> outputs,
        const std::vector<PrefillExpertRecord>& hit_records,
        const std::vector<StreamMiss>& misses) {
        std::map<std::uint8_t, std::vector<StreamMiss>> pending;
        for (const StreamMiss& miss : misses) {
            pending[miss.cls].push_back(miss);
        }
        std::map<std::uint8_t, std::size_t> cursor;
        const auto remaining_misses = [&]() {
            std::size_t n = 0;
            for (const auto& [cls, list] : pending) {
                n += list.size() - cursor[cls];
            }
            return n;
        };

        if (!hit_records.empty()) {
            std::vector<PrefillExpertRecord> batch = hit_records;
            std::sort(batch.begin(), batch.end(), [](const PrefillExpertRecord& a, const PrefillExpertRecord& b) {
                return a.expert < b.expert;
            });
            run_prefill_batch(args, outputs, batch, /*reset_accum=*/true, /*finalize=*/misses.empty());
        } else if (misses.empty()) {
            run_prefill_batch(args, outputs, {}, /*reset_accum=*/true, /*finalize=*/true);
            return;
        }

        bool first_stream_batch = hit_records.empty();
        while (remaining_misses() > 0) {
            struct Paired {
                StreamMiss miss;
                hostcache::HostSlot slot;
            };
            const std::size_t remaining = remaining_misses();
            StreamBatchGuard guard{host_cache, &telemetry};
            guard.active = true;
            guard.slots.reserve(remaining);
            guard.waiting.reserve(remaining);
            std::vector<Paired> pairs;
            pairs.reserve(remaining);
            for (const auto& [cls, list] : pending) {
                std::size_t& at = cursor[cls];
                while (at < list.size()) {
                    const auto slot = host_cache->stream_slot(cls);
                    if (!slot.has_value()) {
                        break;
                    }
                    guard.slots.push_back(*slot);  // owned before any later allocation or submission can throw
                    telemetry.stream_slots += 1u;
                    pairs.push_back(Paired{list[at], *slot});
                    ++at;
                }
            }
            if (pairs.empty()) {
                StreamMiss first{};
                bool found = false;
                for (const auto& [cls, list] : pending) {
                    const std::size_t at = cursor[cls];
                    if (at < list.size()) {
                        first = list[at];
                        found = true;
                        break;
                    }
                }
                if (found) {
                    throw std::runtime_error(
                        "HybridColdExpertHook: no reusable Host Cache stream slot for layer " +
                        std::to_string(args.layer) + " expert " + std::to_string(first.expert));
                }
                break;
            }
            std::sort(pairs.begin(), pairs.end(), [](const Paired& a, const Paired& b) {
                return a.miss.expert < b.miss.expert;
            });
            const bool finalize = remaining_misses() == 0;

            std::vector<PrefillExpertRecord> records;
            records.reserve(pairs.size());
            for (const Paired& p : pairs) {
                host_cache->stream_read(p.slot, args.layer, p.miss.expert);
                guard.waiting.push_back(p.slot);
                const std::uint64_t bytes = host_form_bytes(args.layer, p.miss.expert);
                telemetry.stream_experts += 1u;
                telemetry.stream_read_bytes += bytes;
                telemetry.ssd_expert_bytes += bytes;
                records.push_back(PrefillExpertRecord{p.miss.expert, p.slot.data});
            }
            for (const Paired& p : pairs) {
                wait_landed(p.slot);
            }
            for (const Paired& p : pairs) {
                if (host_cache->failed(p.slot)) {
                    throw std::runtime_error(
                        "HybridColdExpertHook: Host Cache stream read failed for layer " + std::to_string(args.layer) +
                        " expert " + std::to_string(p.miss.expert));
                }
            }
            run_prefill_batch(args, outputs, records, /*reset_accum=*/first_stream_batch, /*finalize=*/finalize);
            first_stream_batch = false;
            guard.release(true);
        }
    }

    void dispatch_impl(const model::ColdExpertDispatchArgs& args);

    void end_step_impl() {
        if (!step_pending) {
            return;
        }
        step_pending = false;
        account_cache_deltas();

        std::vector<placement::Result> results;
        results.reserve(deferred_results.size() + 16);
        results.insert(
            results.end(),
            std::make_move_iterator(deferred_results.begin()),
            std::make_move_iterator(deferred_results.end()));
        deferred_results.clear();
        auto ec_results = expert_cache->commit();
        results.insert(results.end(), ec_results.begin(), ec_results.end());
        auto hc_results = host_cache->commit_loads();
        results.insert(results.end(), hc_results.begin(), hc_results.end());

        for (int r = 0; r < world_size(); ++r) {
            expert_cache->mark_compute_step_complete(r);
        }

        const placement::Tick tick{
            .phase = current_phase,
            .tokens = static_cast<std::uint32_t>(std::max(current_tokens, 0)),
            .results = results,
            .hints = {},
            .transients = host_cache->transients(),
            .io = {},
        };
        placement::Decisions decisions = policy->tick(tick);
        host_cache->check(decisions);
        host_cache->apply(decisions);
        expert_cache->apply(decisions);
        const std::span<const float> heat = policy->heat();
        if (!heat.empty()) {
            host_cache->set_heat(heat);
        }
        for (const placement::ExpertRef& ref : accessed_step) {
            host_cache->record_access(ref.layer, ref.expert, access_step);
        }
        access_step += static_cast<std::uint64_t>(std::max(current_tokens, 1));
        accessed_step.clear();
        for (int r = 0; r < world_size(); ++r) {
            expert_cache->wait_ready_on_compute(r);
        }
        account_cache_deltas();
    }
};

void HybridColdExpertHook::Impl::dispatch_impl(const model::ColdExpertDispatchArgs& args) {
    if (args.layer == 0 && step_pending) {
        end_step_impl();
    }
    if (args.layer < 0 || args.layer >= shape.layers) {
        throw std::out_of_range("HybridColdExpertHook::dispatch: layer out of range");
    }
    if (args.active_rows < 0 || args.bucket_rows < args.active_rows || args.bucket_rows < 0) {
        throw std::invalid_argument("HybridColdExpertHook::dispatch: invalid active_rows/bucket_rows");
    }
    if (args.top_k != shape.k) {
        throw std::invalid_argument("HybridColdExpertHook::dispatch: top_k mismatch");
    }
    if (args.prompt_tokens < 0) {
        throw std::invalid_argument("HybridColdExpertHook::dispatch: negative prompt_tokens");
    }
    const int row_limit = (args.phase == placement::Phase::prefill) ? config.max_rows : decode_max_rows();
    if (args.bucket_rows > row_limit) {
        throw std::invalid_argument(
            args.phase == placement::Phase::prefill
                ? "HybridColdExpertHook::dispatch: bucket_rows exceeds max_rows"
                : "HybridColdExpertHook::dispatch: decode bucket_rows exceeds decode_max_rows");
    }
    const int world = world_size();
    const std::size_t R = static_cast<std::size_t>(args.bucket_rows);
    const std::size_t top_k = static_cast<std::size_t>(args.top_k);
    const std::size_t dim = static_cast<std::size_t>(shape.dim);
    const std::size_t inter = static_cast<std::size_t>(shape.inter);
    const std::size_t total_entries = R * top_k;
    if (args.picks_host.size() < total_entries || args.weights_host.size() < total_entries) {
        throw std::invalid_argument("HybridColdExpertHook::dispatch: picks_host/weights_host too small");
    }
    if (args.local_hot_ids_host_out.size() != static_cast<std::size_t>(world)) {
        throw std::invalid_argument("HybridColdExpertHook::dispatch: local_hot_ids_host_out size mismatch");
    }
    for (int r = 0; r < world; ++r) {
        if (args.local_hot_ids_host_out[static_cast<std::size_t>(r)].size() < total_entries) {
            throw std::invalid_argument("HybridColdExpertHook::dispatch: local_hot_ids_host_out span too small");
        }
    }
    std::array<Tensor, 1> single_output{};
    std::span<Tensor> outputs = args.cold_out_per_rank;
    if (outputs.empty()) {
        if (world != 1 || args.cold_out_rank0 == nullptr) {
            throw std::invalid_argument(
                "HybridColdExpertHook::dispatch: cold_out_per_rank required (or non-null cold_out_rank0 at world 1)");
        }
        single_output[0] = *args.cold_out_rank0;
        outputs = std::span<Tensor>{single_output.data(), 1u};
    }
    if (outputs.size() != static_cast<std::size_t>(world)) {
        throw std::invalid_argument("HybridColdExpertHook::dispatch: cold_out_per_rank size mismatch");
    }
    for (int r = 0; r < world; ++r) {
        Tensor& out = outputs[static_cast<std::size_t>(r)];
        if (!out.buffer() || out.device().ordinal() != devices[static_cast<std::size_t>(r)]->ordinal() ||
            out.byte_size() < R * dim * sizeof(std::uint16_t)) {
            throw std::invalid_argument(
                "HybridColdExpertHook::dispatch: invalid cold output tensor at rank " + std::to_string(r));
        }
    }
    if (!args.ffn_x_per_rank.empty() && args.ffn_x_per_rank.size() != static_cast<std::size_t>(world)) {
        throw std::invalid_argument("HybridColdExpertHook::dispatch: ffn_x_per_rank size mismatch");
    }

    const model::ExpertSlotTable& st = slots();
    PickClassification cls = classify_picks(
        st, args.layer, args.active_rows, args.bucket_rows, args.top_k, args.picks_host, args.weights_host);

    const std::size_t live_entries = static_cast<std::size_t>(args.active_rows) * top_k;
    std::vector<std::vector<ColdPickEntry>> entries_by_idx(cls.unique_cold.size());
    if (!cls.unique_cold.empty()) {
        std::vector<std::int32_t> idx_by_expert(static_cast<std::size_t>(shape.experts), -1);
        for (std::size_t i = 0; i < cls.unique_cold.size(); ++i) {
            idx_by_expert[static_cast<std::size_t>(cls.unique_cold[i])] = static_cast<std::int32_t>(i);
        }
        for (const ColdPickEntry& e : cls.cold_entries) {
            entries_by_idx[static_cast<std::size_t>(idx_by_expert[static_cast<std::size_t>(e.expert)])].push_back(e);
        }
    }

    const auto validate_ffn_x = [&](int rank) {
        const Tensor& x = x_for_rank(rank, args);
        if (!x.buffer() || x.device().ordinal() != devices[static_cast<std::size_t>(rank)]->ordinal() ||
            x.dtype() != DataType::BF16 || x.shape() != Shape{R, dim}) {
            throw std::invalid_argument(
                "HybridColdExpertHook::dispatch: invalid ffn_x tensor at rank " + std::to_string(rank));
        }
    };

    // Preflight: classify loaned vs Host Cache Cold Experts and compute the decode split before any
    // policy/cache/step mutation, then validate only the ffn_x ranks that actually receive work.
    const model::LayerExpertFormat& fmt = st.layer_formats[static_cast<std::size_t>(args.layer)];
    const ExpertQuantClass qcls = all_mxfp4(fmt) ? ExpertQuantClass::mxfp4 : ExpertQuantClass::iq3_xxs;
    std::vector<std::uint8_t> expert_on_device(static_cast<std::size_t>(shape.experts), 0u);
    std::vector<Resolved> resolved(cls.unique_cold.size());
    if (!cls.unique_cold.empty()) {
        for (std::size_t i = 0; i < cls.unique_cold.size(); ++i) {
            const std::int32_t eid = cls.unique_cold[i];
            Resolved& r = resolved[i];
            r.expert = eid;
            r.cold_index = i;
            r.entries_count = entries_by_idx[i].size();
            if (args.phase != placement::Phase::prefill) {
                const auto loan = expert_cache->loaned_pool().lookup(args.layer, eid);
                if (loan.has_value()) {
                    if (!loan->w1.buffer() || !loan->w3.buffer() || !loan->w2.buffer()) {
                        throw std::runtime_error("HybridColdExpertHook: loaned slot has no backing tensors");
                    }
                    if (loan->rank < 0 || loan->rank >= world) {
                        throw std::runtime_error("HybridColdExpertHook: loaned slot rank out of range");
                    }
                    r.loaned = true;
                    r.rank = static_cast<std::int32_t>(static_cast<unsigned char>(loan->rank));
                    r.loaned_slot = *loan;
                    expert_on_device[static_cast<std::size_t>(eid)] = 1u;
                }
            }
        }
        if (args.phase != placement::Phase::prefill) {
            std::vector<std::size_t> host_resolved_indices;
            std::vector<std::int32_t> host_experts;
            std::vector<int> host_rows;
            for (std::size_t i = 0; i < resolved.size(); ++i) {
                if (!resolved[i].loaned) {
                    host_resolved_indices.push_back(i);
                    host_experts.push_back(resolved[i].expert);
                    host_rows.push_back(cls.cold_rows[i]);
                }
            }
            if (!host_experts.empty()) {
                const bool h2d_saturated =
                    layer_plan->queue_predictor(args.layer).value() > config.h2d_saturation_queue_us;
                SplitPlan split = layer_plan->plan(
                    args.layer,
                    host_experts,
                    host_rows,
                    qcls,
                    mode,
                    h2d_saturated,
                    args.active_rows,
                    args.top_k,
                    world);
                for (std::size_t j = 0; j < host_resolved_indices.size(); ++j) {
                    Resolved& r = resolved[host_resolved_indices[j]];
                    if (config.decode_cpu_override) {
                        split.on_gpu[j] = !config.decode_cpu_override(args.layer, r.expert);
                        if (split.on_gpu[j] && split.gpu_rank[j] < 0) {
                            split.gpu_rank[j] = static_cast<int>(j % world);
                        }
                    }
                    if (split.on_gpu[j] != 0u) {
                        const std::int32_t rank = split.gpu_rank[j];
                        if (rank < 0 || rank >= world) {
                            throw std::logic_error("HybridColdExpertHook: splitter returned an invalid GPU rank");
                        }
                        r.cpu = false;
                        r.rank = rank;
                    } else {
                        r.cpu = true;
                        r.rank = -1;
                    }
                }
            }
        }

        if (args.phase != placement::Phase::prefill && !(args.deterministic_reduce || config.deterministic_reduce)) {
            std::vector<Resolved*> gpu;
            for (auto& item : resolved) {
                if (!item.cpu) {
                    gpu.push_back(&item);
                }
            }
            if (mode == DispatchMode::hybrid) {
                // resolved is already in expert ID order, the splitter tie-breaker.
                std::stable_sort(
                    gpu.begin(), gpu.end(), [](auto* a, auto* b) { return a->entries_count > b->entries_count; });
            }
            int next = 0;
            const int dst_world = std::max(1, world);
            for (auto* item : gpu) {
                item->destination = next++ % dst_world;
                if (!item->loaned) {
                    item->rank = item->destination;
                }
            }
        }
        if (args.phase == placement::Phase::prefill) {
            for (int r = 0; r < world; ++r) {
                validate_ffn_x(r);
            }
        } else {
            std::vector<std::uint8_t> used_rank(static_cast<std::size_t>(world), 0u);
            for (const Resolved& r : resolved) {
                if (r.entries_count == 0u) {
                    continue;
                }
                if (r.cpu) {
                    used_rank[0] = 1u;
                } else {
                    if (r.rank < 0 || r.rank >= world) {
                        throw std::logic_error("HybridColdExpertHook: Cold Expert rank out of range");
                    }
                    used_rank[static_cast<std::size_t>(r.rank)] = 1u;
                }
            }
            for (int r = 0; r < world; ++r) {
                if (used_rank[static_cast<std::size_t>(r)] != 0u) {
                    validate_ffn_x(r);
                }
            }
        }
    }

    if (args.layer == 0 && step_pending) {
        end_step_impl();
    }
    const int step_extent =
        args.phase == placement::Phase::prefill ? std::max(args.active_rows, args.prompt_tokens) : args.active_rows;
    if (!step_pending) {
        step_pending = true;
        current_phase = args.phase;
        current_tokens = step_extent;
        accessed_step.clear();
    } else {
        current_phase = args.phase;
        current_tokens = std::max(current_tokens, step_extent);
    }
    account_cache_deltas();

    for (int r = 0; r < world; ++r) {
        auto dst = args.local_hot_ids_host_out[static_cast<std::size_t>(r)];
        const auto& src = cls.local_hot_ids[static_cast<std::size_t>(r)];
        std::copy(src.begin(), src.end(), dst.begin());
    }
    telemetry.hot_picks += cls.hot_picks;
    {
        std::vector<std::uint8_t> seen(static_cast<std::size_t>(shape.experts), 0u);
        for (std::size_t idx = 0; idx < live_entries; ++idx) {
            const std::int32_t eid = args.picks_host[idx];
            if (eid < 0 || eid >= shape.experts || seen[static_cast<std::size_t>(eid)] != 0u) {
                continue;
            }
            seen[static_cast<std::size_t>(eid)] = 1u;
            accessed_step.push_back(
                placement::ExpertRef{static_cast<std::uint16_t>(args.layer), static_cast<placement::Expert>(eid)});
        }
    }

    // The step's rows sit at pos + i: a prefill chunk of active_rows ending at prompt_tokens starts at
    // prompt_tokens - active_rows so the policy sees the full prompt extent (short-prompt bypass and isolation).
    const std::uint64_t step_pos = (args.phase == placement::Phase::prefill && args.prompt_tokens > args.active_rows)
                                       ? static_cast<std::uint64_t>(args.prompt_tokens - args.active_rows)
                                       : 0u;
    const std::uint32_t step_tokens = static_cast<std::uint32_t>(args.active_rows);

    const auto observe_policy = [&]() {
        std::vector<placement::Expert> experts(live_entries, static_cast<placement::Expert>(-1));
        std::vector<float> weights(
            args.weights_host.begin(), args.weights_host.begin() + static_cast<std::ptrdiff_t>(live_entries));
        std::vector<std::uint8_t> on_device(live_entries, 0u);
        for (std::size_t idx = 0; idx < live_entries; ++idx) {
            const std::int32_t eid = args.picks_host[idx];
            if (eid < 0 || eid >= shape.experts) {
                continue;
            }
            experts[idx] = static_cast<placement::Expert>(eid);
            bool hot = false;
            for (int r = 0; r < world; ++r) {
                if (args.local_hot_ids_host_out[static_cast<std::size_t>(r)][idx] >= 0) {
                    hot = true;
                    break;
                }
            }
            if (hot || expert_on_device[static_cast<std::size_t>(eid)] != 0u) {
                on_device[idx] = 1u;
            }
        }
        placement::LayerStep step{};
        step.session = 0;
        step.phase = args.phase;
        step.pos = step_pos;
        step.tokens = step_tokens;
        step.layer = static_cast<std::uint16_t>(args.layer);
        step.experts = experts;
        step.weights = weights;
        step.on_device = on_device;
        policy->observe(step);
    };

    const bool isolate_prefill = policy->isolates_prefill(args.phase, step_pos, step_tokens);
    if (cls.unique_cold.empty()) {
        observe_policy();
        zero_outputs(args, outputs);
        if (args.phase == placement::Phase::prefill) {
            emit_step_progress();
        }
        return;
    }

    struct PinGuard {
        hostcache::HostCache* cache = nullptr;
        std::vector<hostcache::HostSlot>& pinned;
        ~PinGuard() {
            for (const hostcache::HostSlot& slot : pinned) {
                try {
                    cache->unpin(slot);
                } catch (...) {  // NOLINT(bugprone-empty-catch) -- noexcept destructor cleanup
                }
            }
            pinned.clear();
        }
    };

    struct ColdStartInfo {
        bool online = false;   // resident or transient in Host Cache at dispatch start
        bool loading = false;  // background Fill slot joined during this dispatch
    };
    std::vector<ColdStartInfo> start_info(cls.unique_cold.size());
    for (std::size_t i = 0; i < cls.unique_cold.size(); ++i) {
        const auto found = host_cache->find(args.layer, cls.unique_cold[i]);
        if (!found.has_value()) {
            continue;
        }
        const auto state = host_cache->state(*found);
        start_info[i].online =
            state == hostcache::HostCache::State::resident || state == hostcache::HostCache::State::transient;
        start_info[i].loading = state == hostcache::HostCache::State::loading;
    }

    if (isolate_prefill) {
        std::vector<hostcache::HostSlot> pinned_slots;
        PinGuard pin_guard{host_cache, pinned_slots};
        // Resident/transient/loading hits keep the find/join path; offline misses stay unmapped and stream through
        // Host Cache Stream Slots. Non-resident found hits are pinned so stream slot reuse cannot take them.
        std::vector<PrefillExpertRecord> hit_records;
        std::vector<StreamMiss> misses;
        hit_records.reserve(resolved.size());
        misses.reserve(resolved.size());
        for (std::size_t i = 0; i < resolved.size(); ++i) {
            Resolved& r = resolved[i];
            if (r.loaned) {
                telemetry.loaned_picks += r.entries_count;
                continue;
            }
            const auto found = host_cache->find(args.layer, r.expert);
            if (!found.has_value()) {
                telemetry.offline_picks += r.entries_count;
                misses.push_back(StreamMiss{r.expert, host_cache->class_of(args.layer, r.expert)});
                continue;
            }
            bool did_read = false;
            const hostcache::HostSlot slot = resolve_mapped_slot(args.layer, r.expert, *found, did_read);
            const auto state = host_cache->state(slot);
            if ((state == hostcache::HostCache::State::transient || state == hostcache::HostCache::State::free) &&
                (host_cache->flags(slot) & hostcache::HostCache::Flag::pinned) == 0u) {
                host_cache->pin(slot);
                pinned_slots.push_back(slot);
            }
            if (!start_info[i].online) {
                telemetry.offline_picks += r.entries_count;
            }
            if (did_read || start_info[i].loading) {
                telemetry.ssd_expert_bytes += host_form_bytes(args.layer, r.expert);
            }
            r.record = slot.data;
            r.landed = &host_cache->landed(slot);
            hit_records.push_back(PrefillExpertRecord{r.expert, r.record});
        }
        observe_policy();
        execute_prefill_streamed(args, outputs, hit_records, misses);
        std::uint64_t picks = 0;
        for (const Resolved& r : resolved) {
            picks += r.entries_count;
        }
        telemetry.host_pcie_picks += picks;
        layer_plan->observe(args.layer, cls.unique_cold, cls.cold_rows, 0.0, 0.0, 0.0);
        if (args.phase == placement::Phase::prefill) {
            emit_step_progress();
        }
        return;
    }

    observe_policy();

    const auto pin_if_needed = [&](const hostcache::HostSlot& slot, std::vector<hostcache::HostSlot>& wave_pinned) {
        const auto state = host_cache->state(slot);
        if ((state == hostcache::HostCache::State::transient || state == hostcache::HostCache::State::free) &&
            (host_cache->flags(slot) & hostcache::HostCache::Flag::pinned) == 0u) {
            host_cache->pin(slot);
            wave_pinned.push_back(slot);
        }
    };
    const auto record_resolved_slot = [&](std::size_t i, const hostcache::HostSlot& slot, bool did_read) {
        Resolved& r = resolved[i];
        if (!start_info[i].online) {
            telemetry.offline_picks += r.entries_count;
        }
        if (did_read || start_info[i].loading) {
            telemetry.ssd_expert_bytes += host_form_bytes(args.layer, r.expert);
        }
        r.record = slot.data;
        r.landed = &host_cache->landed(slot);
        if (args.phase != placement::Phase::prefill) {
            if (r.cpu) {
                telemetry.host_cpu_picks += r.entries_count;
            } else {
                telemetry.host_pcie_picks += r.entries_count;
            }
        }
    };

    std::vector<std::size_t> pending_offline;
    pending_offline.reserve(resolved.size());
    std::size_t offline_cursor = 0;
    bool first_wave = true;

    const auto fill_wave = [&](std::vector<std::size_t>& wave_indices, std::vector<hostcache::HostSlot>& wave_pinned) {
        wave_indices.clear();
        if (first_wave) {
            for (std::size_t i = 0; i < resolved.size(); ++i) {
                Resolved& r = resolved[i];
                if (r.loaned) {
                    telemetry.loaned_picks += r.entries_count;
                    wave_indices.push_back(i);
                    continue;
                }
                if (const auto found = host_cache->find(args.layer, r.expert); found.has_value()) {
                    bool did_read = false;
                    const hostcache::HostSlot slot = resolve_mapped_slot(args.layer, r.expert, *found, did_read);
                    pin_if_needed(slot, wave_pinned);
                    record_resolved_slot(i, slot, did_read);
                    wave_indices.push_back(i);
                } else {
                    pending_offline.push_back(i);
                }
            }
        }
        while (offline_cursor < pending_offline.size()) {
            const std::size_t i = pending_offline[offline_cursor];
            const Resolved& r = resolved[i];
            bool did_read = false;
            const auto slot =
                try_lease_offline_slot(args.layer, r.expert, /*allow_fallback=*/wave_pinned.empty(), did_read);
            if (!slot.has_value()) {
                break;
            }
            pin_if_needed(*slot, wave_pinned);
            record_resolved_slot(i, *slot, did_read);
            wave_indices.push_back(i);
            ++offline_cursor;
        }
    };

    if (args.phase == placement::Phase::prefill) {
        std::vector<std::size_t> wave_indices;
        wave_indices.reserve(resolved.size());
        std::vector<PrefillExpertRecord> records;
        records.reserve(resolved.size());
        for (;;) {
            bool last_wave = false;
            {
                std::vector<hostcache::HostSlot> wave_pinned;
                PinGuard wave_pin_guard{host_cache, wave_pinned};
                fill_wave(wave_indices, wave_pinned);
                last_wave = offline_cursor >= pending_offline.size();
                records.clear();
                for (const std::size_t i : wave_indices) {
                    const Resolved& r = resolved[i];
                    records.push_back(PrefillExpertRecord{r.expert, r.record});
                }
                std::sort(
                    records.begin(), records.end(), [](const PrefillExpertRecord& a, const PrefillExpertRecord& b) {
                        return a.expert < b.expert;
                    });
                run_prefill_batch(args, outputs, records, /*reset_accum=*/first_wave, /*finalize=*/last_wave);
                first_wave = false;
            }
            if (last_wave) {
                break;
            }
            host_cache->end_waves({});
        }
        std::uint64_t picks = 0;
        for (const Resolved& r : resolved) {
            picks += r.entries_count;
        }
        telemetry.host_pcie_picks += picks;
        layer_plan->observe(args.layer, cls.unique_cold, cls.cold_rows, 0.0, 0.0, 0.0);
        emit_step_progress();
        return;
    }

    if (args.deterministic_reduce || config.deterministic_reduce) {
        const std::size_t layer_slice_sum =
            fmt.matrix_slice_bytes[0] + fmt.matrix_slice_bytes[1] + fmt.matrix_slice_bytes[2];
        struct RowContribution {
            std::int32_t expert = 0;
            std::size_t slot = 0;
        };
        std::vector<std::vector<RowContribution>> row_contribs(R);
        std::vector<float> contrib_values;
        bool cpu_prepared = false;
        const auto prepare_cpu_x = [&]() {
            if (cpu_prepared) {
                return;
            }
            const Tensor& x0 = x_for_rank(0, args);
            Stream& comp0 = compute_stream_for(0, args);
            copy_to_host(
                comp0, x0, 0u, std::as_writable_bytes(std::span<std::uint16_t>{x_bf16_host.data(), R * dim}), true);
            for (std::size_t i = 0; i < R * dim; ++i) {
                cpu_x_host[i] = BFloat16{x_bf16_host[i]}.to_float();
            }
            cpu_prepared = true;
        };
        std::vector<float> device_out_host(R * dim, 0.0f);
        std::size_t next_slot = 0;
        std::size_t cpu_experts = 0;
        std::size_t gpu_experts = 0;
        std::size_t h2d_experts = 0;
        double cpu_service_total_us = 0.0;
        double cpu_queue_max_us = 0.0;
        double gpu_service_total_us = 0.0;
        double h2d_service_total_us = 0.0;
        double h2d_queue_max_us = 0.0;

        std::vector<std::size_t> wave_indices;
        wave_indices.reserve(resolved.size());
        for (;;) {
            bool last_wave = false;
            {
                std::vector<hostcache::HostSlot> wave_pinned;
                PinGuard wave_pin_guard{host_cache, wave_pinned};
                KernelJobGuard wave_kernel_job{kernel.get()};
                fill_wave(wave_indices, wave_pinned);
                last_wave = offline_cursor >= pending_offline.size();
                first_wave = false;

                for (const std::size_t i : wave_indices) {
                    const Resolved& r = resolved[i];
                    std::vector<std::int32_t> rows;
                    rows.reserve(entries_by_idx[i].size());
                    for (const ColdPickEntry& e : entries_by_idx[i]) {
                        rows.push_back(e.row);
                    }
                    std::sort(rows.begin(), rows.end());
                    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
                    if (rows.empty() || R == 0u) {
                        continue;
                    }
                    const int rank = r.loaned ? r.rank : (r.cpu ? 0 : r.rank);
                    contrib_values.resize((next_slot + rows.size()) * dim);
                    const float* src_row_base = nullptr;
                    if (r.cpu) {
                        prepare_cpu_x();
                        std::vector<host::ColdPick> picks;
                        picks.reserve(entries_by_idx[i].size());
                        for (const ColdPickEntry& e : entries_by_idx[i]) {
                            picks.push_back(
                                host::ColdPick{
                                    .row = e.row,
                                    .expert = e.expert,
                                    .weight = e.weight,
                                    .group = 0,
                                    .record = r.record,
                                    .landed = r.landed,
                                });
                        }
                        wave_kernel_job.start(
                            args.layer,
                            std::span<const float>{cpu_x_host.data(), R * dim},
                            static_cast<int>(R),
                            std::span<const host::ColdPick>{picks.data(), picks.size()},
                            std::span<float>{cpu_y_host.data(), R * dim},
                            config.spin_us,
                            host::WaveReads{},
                            /*gpu_decode_math=*/true);
                        const auto wait_t0 = std::chrono::steady_clock::now();
                        const host::JobTimes jt = wave_kernel_job.wait();
                        const auto wait_t1 = std::chrono::steady_clock::now();
                        telemetry.stall_ms += duration_ms(wait_t0, wait_t1);
                        cpu_queue_max_us = std::max(cpu_queue_max_us, duration_us(jt.start, jt.first_task));
                        cpu_service_total_us += duration_us(jt.first_task, jt.done);
                        ++cpu_experts;
                        src_row_base = cpu_y_host.data();
                    } else {
                        auto& rank_state = ranks[static_cast<std::size_t>(rank)];
                        Device& dev = *devices[static_cast<std::size_t>(rank)];
                        Stream& comp = compute_stream_for(rank, args);
                        const std::array<std::int32_t, 1> one{r.expert};
                        build_mask(
                            one,
                            args.picks_host,
                            args.weights_host,
                            args.active_rows,
                            args.bucket_rows,
                            args.top_k,
                            rank_state.picks_host,
                            rank_state.weights_host);
                        Tensor picks_view = rank_state.picks_dev.view(0u, Shape{R, top_k}, DataType::I32);
                        Tensor weights_view = rank_state.router_weights_dev.view(0u, Shape{R, top_k}, DataType::F32);
                        Tensor tmp_view = rank_state.tmp.view(0u, Shape{R, dim}, DataType::F32);
                        const Tensor& x = x_for_rank(rank, args);
                        if (r.loaned) {
                            const cache::LoanedSlot& item = r.loaned_slot;
                            amiom::detail::ScopedDevice guard(dev.ordinal());
                            copy_to_device(
                                comp,
                                std::as_bytes(
                                    std::span<const std::int32_t>{rank_state.picks_host.data(), total_entries}),
                                picks_view,
                                0u);
                            copy_to_device(
                                comp,
                                std::as_bytes(std::span<const float>{rank_state.weights_host.data(), total_entries}),
                                weights_view,
                                0u);
                            Tensor w1(item.w1.buffer(), item.w1.byte_offset(), Shape{1u, inter, dim}, item.w1.dtype());
                            Tensor w3(item.w3.buffer(), item.w3.byte_offset(), Shape{1u, inter, dim}, item.w3.dtype());
                            Tensor w2(item.w2.buffer(), item.w2.byte_offset(), Shape{1u, dim, inter}, item.w2.dtype());
                            rank_state.compute_start->record(comp);
                            launch_moe(
                                shape,
                                fmt,
                                x,
                                w1,
                                w3,
                                w2,
                                picks_view,
                                weights_view,
                                tmp_view,
                                rank_state.scratch,
                                1u,
                                comp);
                            rank_state.compute_done->record(comp);
                        } else {
                            {
                                ActiveFetchGateScope gate(expert_cache->pacing_gate());
                                amiom::detail::ScopedDevice guard(dev.ordinal());
                                Stream& xfer = dev.transfer_stream();
                                rank_state.dma_start->record(xfer);
                                const auto marker_t0 = std::chrono::steady_clock::now();
                                // Queue wait: host-observed delay for the stream-start marker to execute behind prior
                                // transfer-stream work, sampled before this expert's copies are enqueued.
                                rank_state.dma_start->synchronize();
                                h2d_queue_max_us = std::max(
                                    h2d_queue_max_us, duration_us(marker_t0, std::chrono::steady_clock::now()));
                                std::size_t record_offset = 0u;
                                for (std::size_t m = 0; m < 3u; ++m) {
                                    const std::size_t slice = fmt.matrix_slice_bytes[m];
                                    copy_to_device(
                                        xfer,
                                        std::span<const std::byte>{r.record + record_offset, slice},
                                        rank_state.weights_slab[m],
                                        0u);
                                    record_offset += slice;
                                }
                                rank_state.dma_done->record(xfer);
                                rank_state.dma_done->synchronize();
                                const double service_us = static_cast<double>(Event::elapsed_ms(
                                                              *rank_state.dma_start, *rank_state.dma_done)) *
                                                          1000.0;
                                h2d_service_total_us += service_us;
                                ++h2d_experts;
                                telemetry.h2d_fetch_bytes += layer_slice_sum;
                            }
                            amiom::detail::ScopedDevice guard(dev.ordinal());
                            copy_to_device(
                                comp,
                                std::as_bytes(
                                    std::span<const std::int32_t>{rank_state.picks_host.data(), total_entries}),
                                picks_view,
                                0u);
                            copy_to_device(
                                comp,
                                std::as_bytes(std::span<const float>{rank_state.weights_host.data(), total_entries}),
                                weights_view,
                                0u);
                            Tensor w1 =
                                rank_state.weights_slab[0].view(0u, Shape{1u, inter, dim}, fmt.matrix_dtypes[0]);
                            Tensor w3 =
                                rank_state.weights_slab[1].view(0u, Shape{1u, inter, dim}, fmt.matrix_dtypes[1]);
                            Tensor w2 =
                                rank_state.weights_slab[2].view(0u, Shape{1u, dim, inter}, fmt.matrix_dtypes[2]);
                            rank_state.compute_start->record(comp);
                            launch_moe(
                                shape,
                                fmt,
                                x,
                                w1,
                                w3,
                                w2,
                                picks_view,
                                weights_view,
                                tmp_view,
                                rank_state.scratch,
                                1u,
                                comp);
                            rank_state.compute_done->record(comp);
                        }
                        copy_to_host(
                            comp,
                            tmp_view,
                            0u,
                            std::as_writable_bytes(std::span<float>{device_out_host.data(), R * dim}),
                            true);
                        const double compute_us = static_cast<double>(Event::elapsed_ms(
                                                      *rank_state.compute_start, *rank_state.compute_done)) *
                                                  1000.0;
                        if (compute_us > 0.0) {
                            gpu_service_total_us += compute_us;
                        }
                        ++gpu_experts;
                        src_row_base = device_out_host.data();
                    }
                    for (const std::int32_t row : rows) {
                        const std::size_t slot = next_slot++;
                        std::copy_n(
                            src_row_base + static_cast<std::size_t>(row) * dim,
                            dim,
                            contrib_values.data() + slot * dim);
                        row_contribs[static_cast<std::size_t>(row)].push_back(RowContribution{r.expert, slot});
                    }
                }
            }
            if (last_wave) {
                break;
            }
            host_cache->end_waves({});
        }

        // Execution rank can change with the split. Round the global expert-ID fold once on rank 0.
        // Independent BF16 rank partials would change the next layer's router input.
        std::vector<std::uint16_t> out_bits(static_cast<std::size_t>(world) * R * dim, 0u);
        std::vector<float> folded(dim, 0.0f);
        std::vector<F32Contribution> row_list;
        row_list.reserve(top_k);
        for (std::size_t row = 0; row < R; ++row) {
            const auto& items = row_contribs[row];
            row_list.clear();
            for (const RowContribution& item : items) {
                row_list.push_back(
                    F32Contribution{item.expert, std::span<const float>{contrib_values.data() + item.slot * dim, dim}});
            }
            reduce_f32_ascending(std::span<const F32Contribution>{row_list.data(), row_list.size()}, folded);
            std::uint16_t* dst = out_bits.data() + row * dim;
            for (std::size_t c = 0; c < dim; ++c) {
                dst[c] = BFloat16::from_float_rne(folded[c]).bits;
            }
        }
        for (int r = 0; r < world; ++r) {
            Tensor& out = outputs[static_cast<std::size_t>(r)];
            Device& dev = *devices[static_cast<std::size_t>(r)];
            Stream& comp = compute_stream_for(r, args);
            amiom::detail::ScopedDevice guard(dev.ordinal());
            const auto bytes = std::as_bytes(
                std::span<const std::uint16_t>{out_bits.data() + static_cast<std::size_t>(r) * R * dim, R * dim});
            copy_to_device(comp, bytes, out, 0u);
            comp.synchronize();
        }
        const double cpu_service_per_expert =
            cpu_experts > 0 ? cpu_service_total_us / static_cast<double>(cpu_experts) : 0.0;
        const double gpu_service_per_expert =
            gpu_experts > 0 ? gpu_service_total_us / static_cast<double>(gpu_experts) : 0.0;
        const double h2d_service_per_expert =
            h2d_experts > 0 ? h2d_service_total_us / static_cast<double>(h2d_experts) : 0.0;
        layer_plan->observe(
            args.layer,
            cls.unique_cold,
            cls.cold_rows,
            cpu_service_per_expert,
            gpu_service_per_expert,
            h2d_service_per_expert,
            h2d_queue_max_us,
            cpu_queue_max_us);
        return;
    }

    std::vector<std::uint8_t> had_work(static_cast<std::size_t>(world), 0u);
    for (const Resolved& r : resolved) {
        if (r.cpu) {
            had_work[0] = 1u;
        } else {
            had_work[static_cast<std::size_t>(r.destination)] = 1u;
        }
    }
    for (int r = 0; r < world; ++r) {
        if (had_work[static_cast<std::size_t>(r)] == 0u || R == 0u) {
            continue;
        }
        Device& dev = *devices[static_cast<std::size_t>(r)];
        Stream& comp = compute_stream_for(r, args);
        Tensor accum_view = ranks[static_cast<std::size_t>(r)].accum.view(0u, Shape{R, dim}, DataType::F32);
        amiom::detail::ScopedDevice guard(dev.ordinal());
        AMIOM_HIP_CHECK(hipMemsetAsync(accum_view.data(), 0, R * dim * sizeof(float), comp.raw()));
    }

    bool cpu_prepared = false;
    const auto prepare_cpu_x = [&]() {
        if (cpu_prepared) {
            return;
        }
        const Tensor& x0 = x_for_rank(0, args);
        Stream& comp0 = compute_stream_for(0, args);
        copy_to_host(
            comp0, x0, 0u, std::as_writable_bytes(std::span<std::uint16_t>{x_bf16_host.data(), R * dim}), true);
        for (std::size_t i = 0; i < R * dim; ++i) {
            cpu_x_host[i] = BFloat16{x_bf16_host[i]}.to_float();
        }
        cpu_prepared = true;
    };

    const std::size_t staging = static_cast<std::size_t>(config.decode_staging_slots);
    const std::size_t layer_slice_sum =
        fmt.matrix_slice_bytes[0] + fmt.matrix_slice_bytes[1] + fmt.matrix_slice_bytes[2];
    double gpu_service_total_us = 0.0;
    double h2d_service_total_us = 0.0;
    double h2d_queue_wait_us = 0.0;
    std::size_t h2d_unique_count = 0;
    std::size_t gpu_unique = 0;
    double cpu_service_total_us = 0.0;
    double cpu_queue_us = 0.0;
    std::size_t cpu_unique_total = 0;

    std::vector<std::size_t> wave_indices;
    wave_indices.reserve(resolved.size());
    std::vector<std::vector<const Resolved*>> gpu_items(static_cast<std::size_t>(world));
    std::vector<host::ColdPick> cpu_picks;
    std::vector<std::vector<std::int32_t>> batch_experts(static_cast<std::size_t>(world));

    for (;;) {
        bool last_wave = false;
        {
            std::vector<hostcache::HostSlot> wave_pinned;
            PinGuard wave_pin_guard{host_cache, wave_pinned};
            KernelJobGuard wave_kernel_job{kernel.get()};
            fill_wave(wave_indices, wave_pinned);
            last_wave = offline_cursor >= pending_offline.size();
            first_wave = false;
            std::sort(wave_indices.begin(), wave_indices.end());

            for (auto& list : gpu_items) {
                list.clear();
            }
            cpu_picks.clear();
            for (const std::size_t i : wave_indices) {
                const Resolved& r = resolved[i];
                if (r.cpu) {
                    ++cpu_unique_total;
                    for (const ColdPickEntry& e : entries_by_idx[r.cold_index]) {
                        cpu_picks.push_back(
                            host::ColdPick{
                                .row = e.row,
                                .expert = e.expert,
                                .weight = e.weight,
                                .group = 0,
                                .record = r.record,
                                .landed = r.landed,
                            });
                    }
                } else {
                    gpu_items[static_cast<std::size_t>(r.destination)].push_back(&r);
                    ++gpu_unique;
                }
            }

            const bool cpu_launched = !cpu_picks.empty();
            if (cpu_launched) {
                prepare_cpu_x();
                wave_kernel_job.start(
                    args.layer,
                    std::span<const float>{cpu_x_host.data(), R * dim},
                    static_cast<int>(R),
                    cpu_picks,
                    std::span<float>{cpu_y_host.data(), R * dim},
                    config.spin_us,
                    host::WaveReads{});
            }

            std::vector<std::uint8_t> pending(static_cast<std::size_t>(world), 0u);
            const auto wait_pending = [&](int r) {
                if (pending[static_cast<std::size_t>(r)] != 0u) {
                    auto& rank = ranks[static_cast<std::size_t>(r)];
                    rank.compute_done->synchronize();
                    const double compute_us =
                        static_cast<double>(Event::elapsed_ms(*rank.compute_start, *rank.compute_done)) * 1000.0;
                    if (compute_us > 0.0) {
                        gpu_service_total_us += compute_us;
                    }
                    pending[static_cast<std::size_t>(r)] = 0u;
                }
            };

            std::vector<std::size_t> gpu_offset(static_cast<std::size_t>(world), 0u);
            for (;;) {
                bool any = false;
                std::vector<std::size_t> batch_size(static_cast<std::size_t>(world), 0u);
                for (int r = 0; r < world; ++r) {
                    auto& list = gpu_items[static_cast<std::size_t>(r)];
                    if (gpu_offset[static_cast<std::size_t>(r)] >= list.size()) {
                        continue;
                    }
                    any = true;
                    wait_pending(r);
                    const std::size_t off = gpu_offset[static_cast<std::size_t>(r)];
                    // Stop at a loan so its contribution keeps its place. With three or more
                    // summands a partial batch could change F32 parenthesization. Keep batches
                    // row-disjoint in that case.
                    std::size_t batch = 0;
                    std::vector<bool> used(list.size() > 2 ? R : 0u);
                    while (batch < staging && off + batch < list.size()) {
                        const auto& item = *list[off + batch];
                        if (item.loaned) {
                            break;
                        }
                        if (!used.empty()) {
                            const auto& entries = entries_by_idx[item.cold_index];
                            if (std::any_of(entries.begin(), entries.end(), [&](auto& e) { return used[e.row]; })) {
                                break;
                            }
                            for (const auto& e : entries) {
                                used[e.row] = true;
                            }
                        }
                        ++batch;
                    }
                    batch_size[static_cast<std::size_t>(r)] = batch;
                    auto& be = batch_experts[static_cast<std::size_t>(r)];
                    be.clear();
                    be.reserve(batch);
                    for (std::size_t s = 0; s < batch; ++s) {
                        be.push_back(list[off + s]->expert);
                    }
                    auto& rank = ranks[static_cast<std::size_t>(r)];
                    build_mask(
                        be,
                        args.picks_host,
                        args.weights_host,
                        args.active_rows,
                        args.bucket_rows,
                        args.top_k,
                        rank.picks_host,
                        rank.weights_host);
                }
                if (!any) {
                    break;
                }
                {
                    ActiveFetchGateScope gate(expert_cache->pacing_gate());
                    // Queue wait: time for each rank's stream-start marker to reach the head of its transfer stream
                    // behind prior H2D/D2H work, sampled before this wave's copies are enqueued.
                    for (int r = 0; r < world; ++r) {
                        const std::size_t ru = static_cast<std::size_t>(r);
                        if (batch_size[ru] == 0u) {
                            continue;
                        }
                        auto& rank = ranks[ru];
                        Stream& xfer = rank.device->transfer_stream();
                        rank.dma_start->record(xfer);
                        const auto marker_t0 = std::chrono::steady_clock::now();
                        rank.dma_start->synchronize();
                        h2d_queue_wait_us =
                            std::max(h2d_queue_wait_us, duration_us(marker_t0, std::chrono::steady_clock::now()));
                    }
                    for (int r = 0; r < world; ++r) {
                        const std::size_t batch = batch_size[static_cast<std::size_t>(r)];
                        if (batch == 0u) {
                            continue;
                        }
                        auto& rank = ranks[static_cast<std::size_t>(r)];
                        Device& dev = *rank.device;
                        Stream& xfer = dev.transfer_stream();
                        const std::size_t off = gpu_offset[static_cast<std::size_t>(r)];
                        Tensor picks_view = rank.picks_dev.view(0u, Shape{R, top_k}, DataType::I32);
                        Tensor weights_view = rank.router_weights_dev.view(0u, Shape{R, top_k}, DataType::F32);
                        copy_to_device(
                            xfer,
                            std::as_bytes(std::span<const std::int32_t>{rank.picks_host.data(), total_entries}),
                            picks_view,
                            0u);
                        copy_to_device(
                            xfer,
                            std::as_bytes(std::span<const float>{rank.weights_host.data(), total_entries}),
                            weights_view,
                            0u);
                        for (std::size_t s = 0; s < batch; ++s) {
                            const Resolved& item = *gpu_items[static_cast<std::size_t>(r)][off + s];
                            std::size_t record_offset = 0u;
                            for (std::size_t m = 0; m < 3u; ++m) {
                                const std::size_t slice = fmt.matrix_slice_bytes[m];
                                copy_to_device(
                                    xfer,
                                    std::span<const std::byte>{item.record + record_offset, slice},
                                    rank.weights_slab[m],
                                    s * slice);
                                record_offset += slice;
                            }
                        }
                        rank.dma_done->record(xfer);
                    }
                    for (int r = 0; r < world; ++r) {
                        const std::size_t ru = static_cast<std::size_t>(r);
                        if (batch_size[ru] == 0u) {
                            continue;
                        }
                        auto& rank = ranks[ru];
                        rank.dma_done->synchronize();
                        const double service_us =
                            static_cast<double>(Event::elapsed_ms(*rank.dma_start, *rank.dma_done)) * 1000.0;
                        h2d_service_total_us += service_us;
                        h2d_unique_count += batch_size[ru];
                    }
                }
                for (int r = 0; r < world; ++r) {
                    const std::size_t batch = batch_size[static_cast<std::size_t>(r)];
                    if (batch == 0u) {
                        continue;
                    }
                    auto& rank = ranks[static_cast<std::size_t>(r)];
                    Stream& comp = compute_stream_for(r, args);
                    rank.dma_done->wait(comp);
                    Tensor picks_view = rank.picks_dev.view(0u, Shape{R, top_k}, DataType::I32);
                    Tensor weights_view = rank.router_weights_dev.view(0u, Shape{R, top_k}, DataType::F32);
                    Tensor w1 = rank.weights_slab[0].view(0u, Shape{batch, inter, dim}, fmt.matrix_dtypes[0]);
                    Tensor w3 = rank.weights_slab[1].view(0u, Shape{batch, inter, dim}, fmt.matrix_dtypes[1]);
                    Tensor w2 = rank.weights_slab[2].view(0u, Shape{batch, dim, inter}, fmt.matrix_dtypes[2]);
                    Tensor tmp_view = rank.tmp.view(0u, Shape{R, dim}, DataType::F32);
                    Tensor accum_view = rank.accum.view(0u, Shape{R, dim}, DataType::F32);
                    const Tensor& x = x_for_rank(r, args);
                    rank.compute_start->record(comp);
                    launch_moe(
                        shape, fmt, x, w1, w3, w2, picks_view, weights_view, tmp_view, rank.scratch, batch, comp);
                    ops::add(accum_view, tmp_view, accum_view, &comp);
                    rank.compute_done->record(comp);
                    pending[static_cast<std::size_t>(r)] = 1u;
                    telemetry.h2d_fetch_bytes += batch * layer_slice_sum;
                    gpu_offset[static_cast<std::size_t>(r)] += batch;
                }

                // Run hits on the physical owner, transferring only the weighted F32
                // result to the rank that would have staged this expert without loans.
                for (int dest = 0; dest < world; ++dest) {
                    const auto du = static_cast<std::size_t>(dest);
                    const auto& list = gpu_items[du];
                    if (batch_size[du] != 0 || gpu_offset[du] == list.size()) {
                        continue;
                    }
                    const auto& item = *list[gpu_offset[du]++];
                    const int r = item.rank;
                    wait_pending(r);
                    auto& rank = ranks[static_cast<std::size_t>(r)];
                    const std::array<std::int32_t, 1> one{item.expert};
                    build_mask(
                        one,
                        args.picks_host,
                        args.weights_host,
                        args.active_rows,
                        args.bucket_rows,
                        args.top_k,
                        rank.picks_host,
                        rank.weights_host);
                    Stream& comp = compute_stream_for(r, args);
                    Tensor picks_view = rank.picks_dev.view(0u, Shape{R, top_k}, DataType::I32);
                    Tensor weights_view = rank.router_weights_dev.view(0u, Shape{R, top_k}, DataType::F32);
                    copy_to_device(
                        comp,
                        std::as_bytes(std::span<const std::int32_t>{rank.picks_host.data(), total_entries}),
                        picks_view,
                        0u);
                    copy_to_device(
                        comp,
                        std::as_bytes(std::span<const float>{rank.weights_host.data(), total_entries}),
                        weights_view,
                        0u);
                    Tensor w1(
                        item.loaned_slot.w1.buffer(),
                        item.loaned_slot.w1.byte_offset(),
                        Shape{1u, inter, dim},
                        item.loaned_slot.w1.dtype());
                    Tensor w3(
                        item.loaned_slot.w3.buffer(),
                        item.loaned_slot.w3.byte_offset(),
                        Shape{1u, inter, dim},
                        item.loaned_slot.w3.dtype());
                    Tensor w2(
                        item.loaned_slot.w2.buffer(),
                        item.loaned_slot.w2.byte_offset(),
                        Shape{1u, dim, inter},
                        item.loaned_slot.w2.dtype());
                    Tensor tmp_view = rank.tmp.view(0u, Shape{R, dim}, DataType::F32);
                    const Tensor& x = x_for_rank(r, args);
                    rank.compute_start->record(comp);
                    launch_moe(shape, fmt, x, w1, w3, w2, picks_view, weights_view, tmp_view, rank.scratch, 1u, comp);
                    auto& target = ranks[du];
                    Stream& dst = compute_stream_for(dest, args);
                    Tensor result = target.tmp.view(0u, Shape{R, dim}, DataType::F32);
                    if (dest != r) {
                        // Time the owner kernel separately from the destination add.
                        // Retire the owner before it can serve another hit in this wave.
                        rank.compute_done->record(comp);
                        pending[static_cast<std::size_t>(r)] = 1u;
                        copy_peer(tmp_view, result, comp);
                        comp.synchronize();
                        wait_pending(r);
                        // The destination retired its previous add at wave start. Its
                        // own event pair fences the new add before target.tmp reuse.
                        target.compute_start->record(dst);
                    }
                    Tensor accum_view = target.accum.view(0u, Shape{R, dim}, DataType::F32);
                    ops::add(accum_view, result, accum_view, &dst);
                    target.compute_done->record(dst);
                    pending[du] = 1u;
                }
            }

            // Complete the GPU/loaned compute lanes before waiting on the CPU kernel so every pending wave's
            // compute_start/compute_done elapsed time is accumulated while both lanes still overlap.
            for (int r = 0; r < world; ++r) {
                wait_pending(r);
                if (!gpu_items[static_cast<std::size_t>(r)].empty()) {
                    compute_stream_for(r, args).synchronize();
                }
            }

            if (cpu_launched) {
                const auto wait_t0 = std::chrono::steady_clock::now();
                const host::JobTimes jt = wave_kernel_job.wait();
                const auto wait_t1 = std::chrono::steady_clock::now();
                telemetry.stall_ms += duration_ms(wait_t0, wait_t1);
                cpu_queue_us = std::max(cpu_queue_us, duration_us(jt.start, jt.first_task));
                cpu_service_total_us += duration_us(jt.first_task, jt.done);
                Stream& comp0 = compute_stream_for(0, args);
                Tensor tmp0 = ranks[0].tmp.view(0u, Shape{R, dim}, DataType::F32);
                Tensor accum0 = ranks[0].accum.view(0u, Shape{R, dim}, DataType::F32);
                copy_to_device(comp0, std::as_bytes(std::span<const float>{cpu_y_host.data(), R * dim}), tmp0, 0u);
                ops::add(accum0, tmp0, accum0, &comp0);
                if (!last_wave) {
                    // Ensure cpu_y_host copy completes before the next wave's HostKernel overwrites it.
                    comp0.synchronize();
                }
            }
        }
        if (last_wave) {
            break;
        }
        host_cache->end_waves({});
    }

    const std::size_t cast_rows = std::min<std::size_t>(static_cast<std::size_t>(decode_max_rows()), kCastTileRows);
    for (int r = 0; r < world; ++r) {
        Device& dev = *devices[static_cast<std::size_t>(r)];
        Stream& comp = compute_stream_for(r, args);
        Tensor& out = outputs[static_cast<std::size_t>(r)];
        if (had_work[static_cast<std::size_t>(r)] != 0u) {
            auto& rank = ranks[static_cast<std::size_t>(r)];
            Tensor accum_view = rank.accum.view(0u, Shape{R, dim}, DataType::F32);
            cast_f32_to_bf16(accum_view, rank.cast_expand, out, R, dim, cast_rows, comp);
        } else if (R * dim > 0u) {
            amiom::detail::ScopedDevice guard(dev.ordinal());
            AMIOM_HIP_CHECK(hipMemsetAsync(out.data(), 0, R * dim * sizeof(std::uint16_t), comp.raw()));
        }
    }
    for (int r = 0; r < world; ++r) {
        compute_stream_for(r, args).synchronize();
    }
    const double cpu_service_per_expert =
        cpu_unique_total > 0 ? cpu_service_total_us / static_cast<double>(cpu_unique_total) : 0.0;
    const double gpu_service_per_expert = gpu_unique > 0 ? gpu_service_total_us / static_cast<double>(gpu_unique) : 0.0;
    const double h2d_service_per_expert =
        h2d_unique_count > 0 ? h2d_service_total_us / static_cast<double>(h2d_unique_count) : 0.0;
    layer_plan->observe(
        args.layer,
        cls.unique_cold,
        cls.cold_rows,
        cpu_service_per_expert,
        gpu_service_per_expert,
        h2d_service_per_expert,
        h2d_queue_wait_us,
        cpu_queue_us);
}

HybridColdExpertHook::HybridColdExpertHook(
    std::span<Device* const> devices,
    const host::HostForm* host_form,
    hostcache::HostCache* host_cache,
    cache::ExpertCache* expert_cache,
    placement::Policy* policy,
    const MoeShape& shape,
    const HybridDispatchConfig& config) :
    impl_(std::make_unique<Impl>()) {
    validate_shape(shape);
    validate_config(config);

    if (devices.size() != 1 && devices.size() != 2 && devices.size() != 4) {
        throw std::invalid_argument(
            "HybridColdExpertHook: world_size must be 1, 2, or 4 (got " + std::to_string(devices.size()) + ")");
    }
    for (std::size_t i = 0; i < devices.size(); ++i) {
        if (devices[i] == nullptr) {
            throw std::invalid_argument("HybridColdExpertHook: null Device* at rank " + std::to_string(i));
        }
    }
    if (host_form == nullptr || host_cache == nullptr || expert_cache == nullptr || policy == nullptr) {
        throw std::invalid_argument("HybridColdExpertHook: host_form/host_cache/expert_cache/policy must be non-null");
    }

    const model::ExpertSlotTable& slot_table = expert_cache->slot_table();
    if (slot_table.world_size != static_cast<int>(devices.size())) {
        throw std::invalid_argument("HybridColdExpertHook: ExpertSlotTable world_size does not match devices");
    }
    if (slot_table.num_layers != shape.layers || slot_table.num_experts != shape.experts) {
        throw std::invalid_argument("HybridColdExpertHook: ExpertSlotTable layers/experts do not match MoeShape");
    }
    validate_layer_formats(slot_table.layer_formats, shape);

    Impl& im = *impl_;
    im.devices.assign(devices.begin(), devices.end());
    im.form = host_form;
    im.host_cache = host_cache;
    im.expert_cache = expert_cache;
    im.policy = policy;
    im.shape = shape;
    im.config = config;
    im.seeds = config.seeds;
    im.mode = DispatchMode::hybrid;
    im.layer_plan = std::make_unique<LayerPlan>(shape.layers, shape.experts, im.seeds);

    std::vector<int> cpus =
        config.worker_cpus.empty() ? host::ccx_spread_cpus(config.decode_reserve_cpus) : config.worker_cpus;
    if (cpus.empty()) {
        throw std::runtime_error("HybridColdExpertHook: no CPUs available for the HostKernel ThreadPool");
    }
    const int target_threads = config.worker_threads > 0 ? config.worker_threads : im.seeds.worker_threads;
    if (static_cast<int>(cpus.size()) > target_threads) {
        cpus.resize(static_cast<std::size_t>(target_threads));
    }
    if (cpus.empty()) {
        throw std::runtime_error("HybridColdExpertHook: empty HostKernel CPU list");
    }
    const int dec_max_rows = im.decode_max_rows();
    const std::size_t dec_rows = static_cast<std::size_t>(dec_max_rows);
    im.pool = std::make_unique<host::ThreadPool>(host::ThreadPoolOptions{.cpus = cpus, .spin_us = config.spin_us});
    im.kernel = host_form->make_kernel(*im.pool, dec_max_rows);
    im.prefill = std::make_unique<DoubleBufferedPrefillH2d>(
        devices, slot_table, shape, config.max_rows, config.prefill_stages_per_rank);

    std::array<std::size_t, 3> max_slice{};
    std::size_t max_workspace = 0u;
    const std::size_t top_k = static_cast<std::size_t>(shape.k);
    for (const model::LayerExpertFormat& fmt : slot_table.layer_formats) {
        for (std::size_t m = 0; m < 3u; ++m) {
            max_slice[m] = std::max(max_slice[m], fmt.matrix_slice_bytes[m]);
        }
        const std::size_t ws = all_mxfp4(fmt) ? ops::moe_mxfp4_workspace_bytes(
                                                    dec_rows,
                                                    top_k,
                                                    static_cast<std::size_t>(shape.dim),
                                                    static_cast<std::size_t>(shape.inter),
                                                    static_cast<std::size_t>(config.decode_staging_slots))
                                              : ops::moe_ggml_workspace_bytes(
                                                    fmt.matrix_dtypes[0],
                                                    fmt.matrix_dtypes[1],
                                                    fmt.matrix_dtypes[2],
                                                    dec_rows,
                                                    top_k,
                                                    static_cast<std::size_t>(shape.dim),
                                                    static_cast<std::size_t>(shape.inter),
                                                    static_cast<std::size_t>(config.decode_staging_slots));
        max_workspace = std::max(max_workspace, ws);
    }

    im.ranks.resize(devices.size());
    const std::size_t dim = static_cast<std::size_t>(shape.dim);
    const std::size_t cast_rows = std::min<std::size_t>(dec_rows, kCastTileRows);
    for (std::size_t r = 0; r < devices.size(); ++r) {
        Device& dev = *devices[r];
        Impl::RankDecode& rank = im.ranks[r];
        rank.device = &dev;
        const std::size_t slots_n = static_cast<std::size_t>(config.decode_staging_slots);
        for (std::size_t m = 0; m < 3u; ++m) {
            rank.weights_slab[m] = create_device_tensor(Shape{slots_n * max_slice[m]}, DataType::U8, dev);
        }
        rank.picks_dev = create_device_tensor(Shape{dec_rows, top_k}, DataType::I32, dev);
        rank.router_weights_dev = create_device_tensor(Shape{dec_rows, top_k}, DataType::F32, dev);
        rank.accum = create_device_tensor(Shape{dec_rows, dim}, DataType::F32, dev);
        rank.tmp = create_device_tensor(Shape{dec_rows, dim}, DataType::F32, dev);
        rank.cast_expand = create_device_tensor(Shape{cast_rows, 4u, dim}, DataType::F32, dev);
        rank.scratch = create_device_tensor(Shape{std::max<std::size_t>(max_workspace, 1u)}, DataType::U8, dev);
        rank.picks_host.assign(dec_rows * top_k, -1);
        rank.weights_host.assign(dec_rows * top_k, 0.0f);
        rank.dma_start = std::make_unique<Event>(dev, /*enable_timing=*/true);
        rank.dma_done = std::make_unique<Event>(dev, /*enable_timing=*/true);
        rank.compute_start = std::make_unique<Event>(dev, /*enable_timing=*/true);
        rank.compute_done = std::make_unique<Event>(dev, /*enable_timing=*/true);
    }

    const std::size_t host_values = dec_rows * dim;
    im.x_bf16_host.resize(host_values);
    im.cpu_x_host.resize(host_values);
    im.cpu_y_host.resize(host_values);
    im.last_cache_stats = expert_cache->stats();
}

HybridColdExpertHook::~HybridColdExpertHook() = default;

void HybridColdExpertHook::set_mode(DispatchMode mode) noexcept { impl_->mode = mode; }
DispatchMode HybridColdExpertHook::mode() const noexcept { return impl_->mode; }
bool HybridColdExpertHook::deterministic_reduce() const noexcept { return impl_->config.deterministic_reduce; }
const PlacementTelemetry& HybridColdExpertHook::telemetry() const noexcept { return impl_->telemetry; }
void HybridColdExpertHook::reset_telemetry() noexcept { impl_->telemetry = PlacementTelemetry{}; }
const PrefillH2dStats& HybridColdExpertHook::prefill_stats() const noexcept { return impl_->prefill->stats(); }
void HybridColdExpertHook::reset_prefill_stats() noexcept { impl_->prefill->reset_stats(); }
void HybridColdExpertHook::end_step() { impl_->end_step_impl(); }

void HybridColdExpertHook::dispatch(const model::ColdExpertDispatchArgs& args) { impl_->dispatch_impl(args); }

}  // namespace amiom::moe
