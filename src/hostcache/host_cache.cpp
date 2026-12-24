// SPDX-License-Identifier: Apache-2.0

#include "amiom/hostcache/host_cache.hpp"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "hostcache/host_cache.hpp"

namespace amiom::hostcache {

namespace {

using namespace detail;
using placement::ExpertRef;
using reader::ReadResult;

struct SliceGroup {
    SliceGroup(std::shared_ptr<Shared> sh, SlotIndex s, ExpertIndex e, Kind k, bool stream_read = false) :
        shared(std::move(sh)), slot(s), expert(e), kind(k), stream(stream_read) {}

    std::shared_ptr<Shared> shared;
    SlotIndex slot;
    ExpertIndex expert;
    Kind kind;
    bool stream = false;
    std::mutex m;
    std::condition_variable cv;
    int remaining = 3;
    bool aborted = false;
    ReadResult::Status status = ReadResult::Status::done;
    std::uint64_t bytes = 0;
    double queue_ms = 0.0;
    double read_ms = 0.0;
    bool during_upload = false;

    void on_slice_done(const ReadResult& r) {
        bool call_complete = false;
        ReadResult agg{};
        {
            const std::lock_guard lock(m);
            bytes += r.bytes;
            queue_ms = std::max(queue_ms, r.queue_ms);
            read_ms = std::max(read_ms, r.read_ms);
            during_upload = during_upload || r.during_upload;
            if (r.status == ReadResult::Status::failed) {
                status = ReadResult::Status::failed;
            } else if (r.status == ReadResult::Status::cancelled && status == ReadResult::Status::done) {
                status = ReadResult::Status::cancelled;
            }
            if (--remaining == 0) {
                if (aborted) {
                    cv.notify_all();
                } else {
                    call_complete = true;
                    agg = {0, status, bytes, queue_ms, read_ms, during_upload};
                }
            }
        }
        if (call_complete) {
            shared->complete(slot, expert, kind, agg, stream);
        }
    }
};

class ReaderReads final : public HostReads {
public:
    explicit ReaderReads(reader::Reader& r) : r_(r) {}
    reader::Ticket submit(reader::ReadRequest q) override { return r_.submit(std::move(q)); }
    void raise(reader::Ticket t, reader::Priority p) override { r_.raise(t, p); }
    bool cancel(reader::Ticket t) override { return r_.cancel(t); }
    int lanes(reader::Pack p) const override { return r_.lanes(p); }

private:
    reader::Reader& r_;
};

std::uint64_t round_up_4k(std::uint64_t n) {
    constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
    if (n > kMax - (kSlotPage - 1)) {
        return kMax;
    }
    return ((n + kSlotPage - 1) / kSlotPage) * kSlotPage;
}

std::string refusal(const FileRange& f, std::uint64_t slot_bytes) {
    if (f.file > static_cast<std::uint32_t>(reader::Pack::host)) {
        return "'s file is not a reader::Pack";
    }
    if (f.offset % kSlotPage != 0) {
        return "'s offset is not a multiple of 4096";
    }
    if (f.size == 0) {
        return " is empty";
    }
    if (f.size > std::numeric_limits<Size>::max()) {
        return " exceeds uint32_t size limit";
    }
    if (round_up_4k(f.size) > slot_bytes) {
        return " is larger than its class's slot";
    }
    return {};
}

}  // namespace

struct HostCache::Impl {
    std::unique_ptr<HostReads> owned;
    HostReads* reads = nullptr;
    HostCacheConfig cfg;
    std::uint32_t n_experts = 0;
    reader::Pack pack{};
    bool stacked = false;

    struct Class {
        std::uint64_t slot_bytes;
        std::uint32_t slots, floor;
        SlotIndex first;
        std::byte* base;
        SlotIndex never_used;
        Fifo freed, lingering;
        std::uint32_t free = 0, pinned_free = 0;
        std::uint32_t fill_lo = 0, fill_hi = 0;
        bool never_used_slot(std::uint32_t i) const { return i >= never_used && (i < fill_lo || i >= fill_hi); }
    };
    std::vector<Class> classes;
    std::unique_ptr<ThpPinnedPool> pool;
    std::byte* region = nullptr;
    std::uint64_t region_bytes = 0;

    // Per expert.
    std::vector<Offset> offset;
    std::vector<Size> size;
    std::vector<std::array<FileRange, 3>> slices;
    std::vector<SlotIndex> slot_of;
    std::vector<Heat> heat;
    std::vector<ClassIndex> cls_of;
    mutable std::vector<ExpertBits> ebits;
    std::vector<AccessStep> last_access;

    // Per slot.
    std::vector<StateByte> state;
    std::vector<SlotBits> sbits;
    std::vector<ExpertIndex> expert_of;
    std::vector<SlotIndex> prev, next;
    std::vector<std::array<TicketT, 3>> tickets;
    std::vector<std::uint8_t> ticket_count;
    std::vector<PrefetchId> prefetch_id;
    std::vector<SlotIndex> pending;
    Fifo transient_list;
    Fifo stream_list;
    std::shared_ptr<Shared> shared;

    mutable std::vector<ExpertRef> transients;
    mutable bool transients_dirty = true;
    std::vector<placement::Result> rejected;

    struct FillLoad {
        SlotIndex slot;
        ExpertIndex expert;
    };
    bool leased = false;
    bool fill_started = false;
    std::vector<FillLoad> fill_loads;
    std::thread fill_thread;

    std::uint32_t slots() const { return static_cast<std::uint32_t>(state.size()); }

    // --- addressing -------------------------------------------------------------------------------------------

    ExpertIndex expert_index(int layer, int expert) const {
        if (layer < 0 || layer >= cfg.layers || expert < 0 || expert >= cfg.experts) {
            throw std::invalid_argument(
                "host_cache: layer " + std::to_string(layer) + " expert " + std::to_string(expert) + " out of range");
        }
        return static_cast<ExpertIndex>(layer) * cfg.experts + static_cast<ExpertIndex>(expert);
    }

    ExpertIndex expert_index(const ExpertRef& r) const { return expert_index(r.layer, r.expert); }

    ExpertRef ref(ExpertIndex e) const {
        return {static_cast<std::uint16_t>(e / cfg.experts), static_cast<placement::Expert>(e % cfg.experts)};
    }

    SlotIndex slot_index(const HostSlot& s) const {
        if (s.cls >= classes.size() || s.index >= classes[s.cls].slots) {
            throw std::invalid_argument("host_cache: no such slot");
        }
        return classes[s.cls].first + s.index;
    }

    std::uint8_t class_of_slot(SlotIndex s) const {
        std::uint8_t c = 0;
        while (c + 1U < classes.size() && classes[c + 1].first <= s) {
            ++c;
        }
        return c;
    }

    HostSlot handle(SlotIndex s) const {
        const std::uint8_t c = class_of_slot(s);
        const Class& k = classes[c];
        return {c, s - k.first, k.base + static_cast<std::uint64_t>(s - k.first) * k.slot_bytes};
    }

    std::span<std::byte> dst(SlotIndex s, ExpertIndex e) const {
        return {handle(s).data, static_cast<std::size_t>(round_up_4k(size[e]))};
    }

    FileRange range(ExpertIndex e) const { return {static_cast<std::uint32_t>(pack), offset[e], round_up_4k(size[e])}; }

    // --- lists ------------------------------------------------------------------------------------------------

    void push(Fifo& f, SlotIndex s) {
        prev[s] = f.tail;
        next[s] = kNone;
        (f.tail == kNone ? f.head : next[f.tail]) = s;
        f.tail = s;
    }

    void unlink(Fifo& f, SlotIndex s) {
        (prev[s] == kNone ? f.head : next[prev[s]]) = next[s];
        (next[s] == kNone ? f.tail : prev[next[s]]) = prev[s];
        prev[s] = next[s] = kNone;
    }

    SlotIndex first_unpinned(const Fifo& f) const {
        for (SlotIndex s = f.head; s != kNone; s = next[s]) {
            if ((sbits[s] & kPinned) == 0) {
                return s;
            }
        }
        return kNone;
    }

    struct ClearMarks {
        const Impl& m;
        const placement::Decisions& d;
        ~ClearMarks() {
            for (const auto* list : {&d.admit, &d.host_evict, &d.release, &d.tail_set, &d.tail_clear}) {
                for (const ExpertRef& r : *list) {
                    m.ebits[m.expert_index(r)] &= kExpertPersist;
                }
            }
        }
    };

    // --- states -----------------------------------------------------------------------------------------------

    void set_state(SlotIndex s, State to) {
        Class& k = classes[class_of_slot(s)];
        const bool is_pinned = (sbits[s] & kPinned) != 0;
        if (state[s] == State::free) {
            --k.free;
            k.pinned_free -= is_pinned ? 1U : 0U;
        }
        if (to == State::free) {
            ++k.free;
            k.pinned_free += is_pinned ? 1U : 0U;
        }
        state[s] = to;
        transients_dirty = true;
    }

    void unmap(SlotIndex s) {
        if (expert_of[s] != kNone) {
            slot_of[expert_of[s]] = kNone;
            expert_of[s] = kNone;
        }
    }

    void map(SlotIndex s, ExpertIndex e) {
        expert_of[s] = e;
        slot_of[e] = s;
    }

    bool lingering(SlotIndex s) const { return state[s] == State::free && expert_of[s] != kNone; }
    bool stream(SlotIndex s) const { return state[s] == State::transient && expert_of[s] == kNone; }

    void take_free(SlotIndex s) {
        Class& k = classes[class_of_slot(s)];
        if (s - k.first == k.never_used) {
            if (++k.never_used == k.fill_lo) {
                k.never_used = k.fill_hi;
            }
        } else if (lingering(s)) {
            unlink(k.lingering, s);
            unmap(s);
        } else {
            unlink(k.freed, s);
        }
    }

    void free_to_freed(SlotIndex s) {
        Class& k = classes[class_of_slot(s)];
        if (state[s] == State::transient) {
            unlink(expert_of[s] == kNone ? stream_list : transient_list, s);
        } else if (lingering(s)) {
            unlink(k.lingering, s);
        }
        unmap(s);
        if (state[s] != State::free) {
            set_state(s, State::free);
        }
        sbits[s] &= kPinned;
        push(k.freed, s);
    }

    SlotIndex reuse_free(std::uint8_t c) const {
        const Class& k = classes[c];
        if (k.never_used < k.slots) {
            return k.first + k.never_used;
        }
        if (const SlotIndex s = first_unpinned(k.freed); s != kNone) {
            return s;
        }
        return first_unpinned(k.lingering);
    }

    void begin_read(SlotIndex s) const {
        shared->landed[s].store(false, std::memory_order_relaxed);
        shared->outcome[s].store(Outcome::pending, std::memory_order_relaxed);
    }

    void raise_slot(SlotIndex s, reader::Priority p) {
        for (std::uint8_t i = 0; i < ticket_count[s]; ++i) {
            reads->raise(tickets[s][i], p);
        }
    }

    void cancel_slot(SlotIndex s) {
        for (std::uint8_t i = 0; i < ticket_count[s]; ++i) {
            reads->cancel(tickets[s][i]);
        }
    }

    void submit_requests(
        SlotIndex s,
        ExpertIndex e,
        reader::Priority p,
        reader::ByteClass bc,
        Kind kind,
        std::array<TicketT, 3>& out_tickets,
        std::uint8_t& out_count,
        bool stream = false) {
        if (!stacked) {
            reader::ReadRequest q{range(e), dst(s, e), p, bc, {}};
            q.done = [sh = shared, s, e, kind, stream](const ReadResult& r) { sh->complete(s, e, kind, r, stream); };
            out_tickets[0] = reads->submit(std::move(q));
            out_count = 1;
            return;
        }
        auto group = std::make_shared<SliceGroup>(shared, s, e, kind, stream);
        std::array<TicketT, 3> ts{};
        int submitted = 0;
        std::byte* base = handle(s).data;
        std::size_t off = 0;
        try {
            for (int i = 0; i < 3; ++i) {
                const FileRange& fr = slices[e][static_cast<std::size_t>(i)];
                reader::ReadRequest q{fr, {base + off, static_cast<std::size_t>(fr.size)}, p, bc, {}};
                q.done = [group](const ReadResult& r) { group->on_slice_done(r); };
                ts[static_cast<std::size_t>(i)] = reads->submit(std::move(q));
                ++submitted;
                off += static_cast<std::size_t>(fr.size);
            }
        } catch (...) {
            for (int i = 0; i < submitted; ++i) {
                reads->cancel(ts[static_cast<std::size_t>(i)]);
            }
            std::unique_lock lock(group->m);
            group->aborted = true;
            group->remaining -= (3 - submitted);
            group->cv.wait(lock, [&group] { return group->remaining == 0; });
            throw;
        }
        out_tickets = ts;
        out_count = 3;
    }

    void submit(SlotIndex s, ExpertIndex e, reader::Priority p, reader::ByteClass bc, Kind kind) {
        {
            const std::lock_guard lock(shared->m);
            ++shared->in_flight;
        }
        try {
            submit_requests(s, e, p, bc, kind, tickets[s], ticket_count[s]);
            sbits[s] |= kSubmitted;
        } catch (...) {
            const std::lock_guard lock(shared->m);
            --shared->in_flight;
            throw;
        }
    }

    bool colder(const ExpertRef& a, const ExpertRef& b) const {
        const ExpertIndex ea = expert_index(a);
        const ExpertIndex eb = expert_index(b);
        return heat[ea] != heat[eb] ? heat[ea] < heat[eb] : ea < eb;
    }

    void refresh_transients() const {
        if (!transients_dirty) {
            return;
        }
        transients.clear();
        for (SlotIndex s = transient_list.head; s != kNone; s = next[s]) {
            transients.push_back(ref(expert_of[s]));
        }
        std::sort(transients.begin(), transients.end(), [this](const ExpertRef& a, const ExpertRef& b) {
            return colder(a, b);
        });
        transients_dirty = false;
    }

    bool is_recently_accessed(ExpertIndex e, std::uint64_t current_step, std::uint64_t recency_window) const {
        return recency_window > 0 && (ebits[e] & kHasAccess) != 0 && current_step >= last_access[e] &&
               (current_step - last_access[e]) < recency_window;
    }

    bool is_reclaimable_duplicate(SlotIndex s, std::uint64_t current_step, std::uint64_t recency_window) const {
        if (state[s] != State::resident || expert_of[s] == kNone || (sbits[s] & kPinned) != 0) {
            return false;
        }
        const ExpertIndex e = expert_of[s];
        if ((ebits[e] & HostCache::duplicate) == 0 || (ebits[e] & HostCache::tail) != 0) {
            return false;
        }
        return !is_recently_accessed(e, current_step, recency_window);
    }

    SlotIndex coldest_backup_duplicate(std::uint8_t c) const {
        const Class& k = classes[c];
        SlotIndex best = kNone;
        ExpertIndex best_e = kNone;
        for (SlotIndex s = k.first; s < k.first + k.slots; ++s) {
            if (!is_reclaimable_duplicate(s, 0, 0)) {
                continue;
            }
            const ExpertIndex e = expert_of[s];
            const float he = heat[e];
            if (best == kNone || he < heat[best_e] || (he == heat[best_e] && e < best_e)) {
                best = s;
                best_e = e;
            }
        }
        return best;
    }

    SlotIndex take_reusable(std::uint8_t c) {
        leased = true;
        SlotIndex s = reuse_free(c);
        if (s != kNone) {
            take_free(s);
            set_state(s, State::transient);
            return s;
        }
        refresh_transients();
        const auto it = std::find_if(transients.begin(), transients.end(), [this, c](const ExpertRef& r) {
            const SlotIndex t = slot_of[expert_index(r)];
            return class_of_slot(t) == c && (sbits[t] & (kComputed | kPinned)) == kComputed;
        });
        if (it == transients.end()) {
            return kNone;
        }
        s = slot_of[expert_index(*it)];
        transients.erase(it);
        unlink(transient_list, s);
        unmap(s);
        return s;
    }

    std::uint32_t pending_slot(std::uint32_t id) const {
        for (const SlotIndex s : pending) {
            if (prefetch_id[s] == id) {
                return s;
            }
        }
        return kNone;
    }

    void warn(ExpertIndex e, const std::string& cause) const {
        if (cfg.warn) {
            const ExpertRef r = ref(e);
            cfg.warn(
                "host_load_failed",
                "layer " + std::to_string(r.layer) + " expert " + std::to_string(r.expert) + ": " + cause);
        }
    }

    void warn(ExpertIndex e, Outcome o) const { warn(e, o == Outcome::failed ? "failed" : "cancelled"); }

    void cancel_fill_claim(SlotIndex s) {
        Claim c = 0;
        if (shared->claim[s].compare_exchange_strong(c, kOwnCancelled, std::memory_order_acq_rel)) {
            shared->settle_unsubmitted(s, expert_of[s]);
        } else if ((c & kOwner) == kOwnFill) {
            request(s, kCancelReq);
        }
    }

    void request(SlotIndex s, Claim req) {
        const Claim prev_c = shared->claim[s].fetch_or(req, std::memory_order_acq_rel);
        if ((prev_c & req) != 0 || (prev_c & kSub) == 0 || (prev_c & kRefused) != 0) {
            return;
        }
        if (req == kRaiseReq) {
            raise_slot(s, reader::Priority::demand);
        } else {
            cancel_slot(s);
        }
    }

    void demand_fill(SlotIndex s);
    void fill_run(
        const std::vector<FillLoad>& loads,
        int lanes,
        const std::function<void(const HostCacheLoadReport&)>& done,
        std::chrono::steady_clock::time_point t0);
    void prefetch(const placement::Prefetch& p);
    void cancel(std::uint32_t id);

    void init_classes_and_region(
        const placement::HostBudget& budget,
        HostReads& host_reads,
        const HostCacheConfig& config,
        std::uint32_t& total);
    void init_state_and_pool(const placement::HostBudget& budget, std::uint32_t total);
    void init(
        const placement::HostBudget& budget,
        std::span<const FileRange> records,
        HostReads& host_reads,
        const HostCacheConfig& config);
    void init_stacked(
        const placement::HostBudget& budget,
        std::span<const std::array<FileRange, 3>> records,
        HostReads& host_reads,
        const HostCacheConfig& config);
};

std::uint64_t HostCache::metadata_bytes(std::uint32_t layers, std::uint32_t experts, std::uint32_t slots) {
    const std::uint64_t per_expert = sizeof(Offset) + sizeof(Size) + sizeof(SlotIndex) + sizeof(Heat) +
                                     sizeof(ClassIndex) + sizeof(ExpertBits) + sizeof(AccessStep);
    const std::uint64_t per_slot = sizeof(StateByte) + sizeof(SlotBits) + sizeof(std::atomic<bool>) +
                                   sizeof(std::atomic<std::uint8_t>) + sizeof(std::atomic<Claim>) +
                                   sizeof(ExpertIndex) + 2 * sizeof(SlotIndex) + sizeof(std::array<TicketT, 3>) +
                                   sizeof(std::uint8_t) + sizeof(PrefetchId) + sizeof(SlotIndex) + sizeof(ExpertRef);
    return per_expert * layers * experts + per_slot * slots;
}

HostCache::HostCache(
    const placement::HostBudget& budget,
    std::span<const FileRange> records,
    reader::Reader& r,
    const HostCacheConfig& cfg) :
    impl_(std::make_unique<Impl>()) {
    impl_->owned = std::make_unique<ReaderReads>(r);
    impl_->init(budget, records, *impl_->owned, cfg);
}

HostCache::HostCache(
    const placement::HostBudget& budget,
    std::span<const FileRange> records,
    HostReads& reads,
    const HostCacheConfig& cfg) :
    impl_(std::make_unique<Impl>()) {
    impl_->init(budget, records, reads, cfg);
}

HostCache::HostCache(
    const placement::HostBudget& budget,
    std::span<const std::array<FileRange, 3>> records,
    reader::Reader& r,
    const HostCacheConfig& cfg) :
    impl_(std::make_unique<Impl>()) {
    impl_->owned = std::make_unique<ReaderReads>(r);
    impl_->init_stacked(budget, records, *impl_->owned, cfg);
}

HostCache::HostCache(
    const placement::HostBudget& budget,
    std::span<const std::array<FileRange, 3>> records,
    HostReads& reads,
    const HostCacheConfig& cfg) :
    impl_(std::make_unique<Impl>()) {
    impl_->init_stacked(budget, records, reads, cfg);
}

void HostCache::Impl::init_classes_and_region(
    const placement::HostBudget& budget, HostReads& host_reads, const HostCacheConfig& config, std::uint32_t& total) {
    reads = &host_reads;
    cfg = config;
    n_experts = std::uint32_t{cfg.layers} * cfg.experts;
    auto bad = [](const std::string& what) { throw std::invalid_argument("host_cache: " + what); };
    if (budget.classes.empty()) {
        bad("no size classes");
    }
    if (budget.classes.size() > 255) {
        bad("more than 255 size classes");
    }
    constexpr std::uint64_t kMaxU64 = std::numeric_limits<std::uint64_t>::max();
    total = 0;
    for (std::size_t c = 0; c < budget.classes.size(); ++c) {
        const placement::HostClass& h = budget.classes[c];
        if (h.slot_bytes == 0 || h.slot_bytes % kSlotPage != 0) {
            bad("class " + std::to_string(c) + "'s slot_bytes is not a positive multiple of 4096");
        }
        if (c > 0 && h.slot_bytes <= budget.classes[c - 1].slot_bytes) {
            bad("classes are not in ascending slot_bytes");
        }
        if (h.reserve_floor > h.slots) {
            bad("class " + std::to_string(c) + "'s reserve_floor exceeds its slots");
        }
        if (h.slots > 0 && h.slot_bytes > kMaxU64 / h.slots) {
            bad("class " + std::to_string(c) + " bytes overflow");
        }
        const std::uint64_t class_bytes = h.slot_bytes * h.slots;
        if (class_bytes > kMaxU64 - region_bytes) {
            bad("total cache bytes overflow");
        }
        if (h.slots >= kNone - total) {
            bad("total slot count overflows");
        }
        classes.push_back({h.slot_bytes, h.slots, h.reserve_floor, total, nullptr, 0, {}, {}, h.slots, 0});
        region_bytes += class_bytes;
        total += h.slots;
    }
}

void HostCache::Impl::init_state_and_pool(const placement::HostBudget& budget, std::uint32_t total) {
    slot_of.assign(n_experts, kNone);
    heat.assign(n_experts, 0.0f);
    cls_of.assign(budget.record_class.begin(), budget.record_class.end());
    ebits.assign(n_experts, 0);
    last_access.assign(n_experts, 0);
    state.assign(total, State::free);
    sbits.assign(total, 0);
    expert_of.assign(total, kNone);
    prev.assign(total, kNone);
    next.assign(total, kNone);
    tickets.assign(total, {});
    ticket_count.assign(total, 0);
    prefetch_id.assign(total, 0);
    pending.reserve(total);
    shared = std::make_shared<Shared>(total);

    ThpPoolConfig pcfg;
    pcfg.bytes = static_cast<std::size_t>(region_bytes);
    pcfg.collapse_chunk_bytes = cfg.collapse_chunk_bytes;
    pcfg.register_with_hip = cfg.register_with_hip;
    pcfg.require_full_thp = cfg.require_full_thp;
    pcfg.touch_threads = cfg.touch_threads;
    pool = std::make_unique<ThpPinnedPool>(pcfg);
    region = pool->data();

    std::uint64_t at = 0;
    for (Class& k : classes) {
        k.base = region != nullptr ? (region + at) : nullptr;
        at += k.slot_bytes * k.slots;
    }
}

void HostCache::Impl::init(
    const placement::HostBudget& budget,
    std::span<const FileRange> records,
    HostReads& host_reads,
    const HostCacheConfig& config) {
    std::uint32_t total = 0;
    init_classes_and_region(budget, host_reads, config, total);
    auto bad = [](const std::string& what) { throw std::invalid_argument("host_cache: " + what); };
    if (records.size() != n_experts || budget.record_class.size() != n_experts) {
        bad("records and record_class need layers × experts = " + std::to_string(n_experts) + " entries");
    }
    for (std::uint32_t e = 0; e < n_experts; ++e) {
        const FileRange& f = records[e];
        const std::uint8_t c = budget.record_class[e];
        if (c >= classes.size()) {
            bad("record " + std::to_string(e) + "'s class is out of range");
        }
        if (const std::string why = refusal(f, classes[c].slot_bytes); !why.empty()) {
            bad("record " + std::to_string(e) + why);
        }
        if (f.file != records[0].file) {
            bad("records of more than one file");
        }
    }
    pack = static_cast<reader::Pack>(records.empty() ? 0U : records[0].file);
    offset.resize(n_experts);
    size.resize(n_experts);
    for (std::uint32_t e = 0; e < n_experts; ++e) {
        offset[e] = records[e].offset;
        size[e] = static_cast<Size>(records[e].size);
    }
    init_state_and_pool(budget, total);
}

void HostCache::Impl::init_stacked(
    const placement::HostBudget& budget,
    std::span<const std::array<FileRange, 3>> records,
    HostReads& host_reads,
    const HostCacheConfig& config) {
    std::uint32_t total = 0;
    init_classes_and_region(budget, host_reads, config, total);
    auto bad = [](const std::string& what) { throw std::invalid_argument("host_cache: " + what); };
    if (records.size() != n_experts || budget.record_class.size() != n_experts) {
        bad("records and record_class need layers × experts = " + std::to_string(n_experts) + " entries");
    }
    stacked = true;
    pack = records.empty() ? reader::Pack::coded : reader::file_pack(records[0][0].file);
    for (std::uint32_t e = 0; e < n_experts; ++e) {
        const std::uint8_t c = budget.record_class[e];
        if (c >= classes.size()) {
            bad("record " + std::to_string(e) + "'s class is out of range");
        }
        std::uint64_t sum = 0;
        for (std::size_t s = 0; s < 3; ++s) {
            const FileRange& fr = records[e][s];
            if (fr.size == 0) {
                bad("record " + std::to_string(e) + " slice " + std::to_string(s) + " is empty");
            }
            if (reader::file_pack(fr.file) != pack) {
                bad("records of more than one pack");
            }
            if (fr.size > std::numeric_limits<std::uint64_t>::max() - sum) {
                bad("record " + std::to_string(e) + " slice sizes overflow");
            }
            sum += fr.size;
        }
        if (sum > classes[c].slot_bytes) {
            bad("record " + std::to_string(e) + " is larger than its class's slot");
        }
    }
    slices.assign(records.begin(), records.end());
    init_state_and_pool(budget, total);
}

HostCache::~HostCache() {
    if (!impl_) {
        return;
    }
    Impl& m = *impl_;
    if (m.fill_thread.joinable()) {
        {
            const std::lock_guard lock(m.shared->m);
            m.shared->fill_stop = true;
            m.shared->cv.notify_all();
        }
        for (SlotIndex s = 0; s < m.slots(); ++s) {
            if ((m.sbits[s] & kFill) == 0 || m.shared->outcome[s].load(std::memory_order_relaxed) != Outcome::pending) {
                continue;
            }
            m.cancel_fill_claim(s);
        }
        m.fill_thread.join();
    }
    for (SlotIndex s = 0; s < m.slots(); ++s) {
        if ((m.sbits[s] & kSubmitted) != 0 &&
            m.shared->outcome[s].load(std::memory_order_relaxed) == Outcome::pending) {
            m.cancel_slot(s);
        }
    }
    if (m.shared) {
        std::unique_lock lock(m.shared->m);
        m.shared->cv.wait(lock, [&m] { return m.shared->in_flight == 0 && m.shared->stream_in_flight == 0; });
    }
}

const ThpPinnedPool& HostCache::pool() const noexcept { return *impl_->pool; }

std::optional<HostSlot> HostCache::find(int layer, int expert) const {
    const SlotIndex s = impl_->slot_of[impl_->expert_index(layer, expert)];
    if (s == kNone) {
        return std::nullopt;
    }
    return impl_->handle(s);
}

std::uint8_t HostCache::class_of(int layer, int expert) const {
    Impl& m = *impl_;
    return m.cls_of[m.expert_index(layer, expert)];
}

HostCache::State HostCache::state(const HostSlot& slot) const { return impl_->state[impl_->slot_index(slot)]; }

std::uint8_t HostCache::flags(const HostSlot& slot) const {
    const Impl& m = *impl_;
    const SlotIndex s = m.slot_index(slot);
    std::uint8_t f = (m.sbits[s] & kPinned) != 0 ? Flag::pinned : 0;
    if (m.expert_of[s] != kNone) {
        f |= m.ebits[m.expert_of[s]] & kExpertFlags;
    }
    return f;
}

bool HostCache::failed(const HostSlot& slot) const {
    const std::uint8_t o = impl_->shared->outcome[impl_->slot_index(slot)].load(std::memory_order_acquire);
    return o == Outcome::failed || o == Outcome::cancelled;
}

const std::atomic<bool>& HostCache::landed(const HostSlot& slot) const {
    return impl_->shared->landed[impl_->slot_index(slot)];
}

HostCache::Digest HostCache::resident_digest() const {
    const Impl& m = *impl_;
    Digest d{.count = 0, .hash = 1469598103934665603ULL};
    for (SlotIndex s = 0; s < m.slots(); ++s) {
        if (m.state[s] != State::resident) {
            continue;
        }
        ++d.count;
        const HostSlot h = m.handle(s);
        for (const std::uint64_t w : {std::uint64_t{m.expert_of[s]}, std::uint64_t{h.cls}, std::uint64_t{h.index}}) {
            d.hash = (d.hash ^ w) * 1099511628211ULL;
        }
    }
    return d;
}

void HostCache::touch(const HostSlot& slot) {
    Impl& m = *impl_;
    const SlotIndex s = m.slot_index(slot);
    if (!m.lingering(s)) {
        throw std::logic_error("host_cache: touch of a slot that is not a lingering transient");
    }
    m.unlink(m.classes[slot.cls].lingering, s);
    m.set_state(s, State::transient);
    m.sbits[s] &= kPinned;
    m.push(m.transient_list, s);
}

std::optional<HostSlot> HostCache::lease(int layer, int expert) {
    Impl& m = *impl_;
    const ExpertIndex e = m.expert_index(layer, expert);
    if (m.slot_of[e] != kNone) {
        throw std::logic_error("host_cache: lease of an expert that has a slot");
    }
    const SlotIndex s = m.take_reusable(m.cls_of[e]);
    if (s == kNone) {
        return std::nullopt;
    }
    m.map(s, e);
    if (!m.transients_dirty) {
        const ExpertRef r = m.ref(e);
        m.transients.insert(
            std::upper_bound(
                m.transients.begin(),
                m.transients.end(),
                r,
                [&m](const ExpertRef& a, const ExpertRef& b) { return m.colder(a, b); }),
            r);
    }
    m.sbits[s] = static_cast<SlotBits>((m.sbits[s] & kPinned) | kNeedsRead);
    m.begin_read(s);
    m.push(m.transient_list, s);
    return m.handle(s);
}

std::optional<HostSlot> HostCache::stream_slot(std::uint8_t cls) {
    Impl& m = *impl_;
    if (cls >= m.classes.size()) {
        throw std::invalid_argument("host_cache: stream_slot of no class");
    }
    const SlotIndex s = m.take_reusable(cls);
    if (s == kNone) {
        return std::nullopt;
    }
    m.sbits[s] &= kPinned;
    m.begin_read(s);
    m.push(m.stream_list, s);
    return m.handle(s);
}

void HostCache::stream_head(const HostSlot& slot) {
    Impl& m = *impl_;
    const SlotIndex s = m.slot_index(slot);
    if (m.state[s] != State::transient || m.expert_of[s] == kNone ||
        (m.sbits[s] & (kPinned | kComputed | kNeedsRead | kSubmitted)) != 0) {
        throw std::logic_error("host_cache: stream_head of a slot that is not a touched, unpinned transient");
    }
    m.unlink(m.transient_list, s);
    m.unmap(s);
    m.push(m.stream_list, s);
    m.transients_dirty = true;
}

std::uint32_t HostCache::madvise_cold_transient(std::span<const HostSlot> slots) {
    Impl& m = *impl_;
    auto advise_slot = [&m](SlotIndex s) -> bool {
        const std::uint8_t c = m.class_of_slot(s);
        const std::size_t off = static_cast<std::size_t>(m.handle(s).data - m.region);
        const std::size_t len = static_cast<std::size_t>(m.classes[c].slot_bytes);
        return m.pool->madvise_cold(off, len);
    };
    std::uint32_t advised = 0;
    if (!slots.empty()) {
        struct Clear {
            Impl& m;
            std::span<const HostSlot> slots;
            std::size_t count = 0;
            ~Clear() {
                for (std::size_t i = 0; i < count; ++i) {
                    m.sbits[m.slot_index(slots[i])] &= static_cast<SlotBits>(~kNamedSlot);
                }
            }
        } clear{m, slots};
        for (const HostSlot& h : slots) {
            const SlotIndex s = m.slot_index(h);
            if (m.state[s] != State::transient) {
                throw std::logic_error("host_cache: madvise_cold_transient of a slot that is not transient");
            }
            if ((m.sbits[s] & kNamedSlot) != 0) {
                throw std::logic_error("host_cache: madvise_cold_transient names a slot twice");
            }
            m.sbits[s] |= kNamedSlot;
            ++clear.count;
        }
        for (const HostSlot& h : slots) {
            if (advise_slot(m.slot_index(h))) {
                ++advised;
            }
        }
        return advised;
    }
    for (SlotIndex s = m.transient_list.head; s != kNone; s = m.next[s]) {
        if (advise_slot(s)) {
            ++advised;
        }
    }
    for (SlotIndex s = m.stream_list.head; s != kNone; s = m.next[s]) {
        if (advise_slot(s)) {
            ++advised;
        }
    }
    return advised;
}

void HostCache::stream_read(const HostSlot& slot, int layer, int expert) {
    Impl& m = *impl_;
    const SlotIndex s = m.slot_index(slot);
    if (!m.stream(s)) {
        throw std::logic_error("host_cache: stream_read of a slot that is not a stream slot");
    }
    const ExpertIndex e = m.expert_index(layer, expert);
    if (m.cls_of[e] != slot.cls) {
        throw std::invalid_argument("host_cache: stream_read of an expert of another class than the slot's");
    }
    m.begin_read(s);
    m.ticket_count[s] = 0;
    std::array<TicketT, 3> ts{};
    std::uint8_t count = 0;
    {
        const std::lock_guard lock(m.shared->m);
        ++m.shared->stream_in_flight;
    }
    try {
        m.submit_requests(s, e, reader::Priority::demand, reader::ByteClass::demand, Kind::wave, ts, count, true);
    } catch (...) {
        const std::lock_guard lock(m.shared->m);
        --m.shared->stream_in_flight;
        m.shared->cv.notify_all();
        throw;
    }
    m.tickets[s] = ts;
    m.ticket_count[s] = count;
    m.sbits[s] |= kSubmitted;
}

void HostCache::end_stream(std::span<const HostSlot> slots, bool madvise_cold_pages) {
    Impl& m = *impl_;
    for (std::size_t i = 0; i < slots.size(); ++i) {
        if (!m.stream(m.slot_index(slots[i]))) {
            throw std::logic_error("host_cache: end_stream of a slot that is not a stream slot");
        }
        if (std::find(slots.begin(), slots.begin() + static_cast<std::ptrdiff_t>(i), slots[i]) !=
            slots.begin() + static_cast<std::ptrdiff_t>(i)) {
            throw std::logic_error("host_cache: end_stream names a slot twice");
        }
    }
    if (madvise_cold_pages && !slots.empty()) {
        (void)madvise_cold_transient(slots);
    }
    for (const HostSlot& h : slots) {
        const SlotIndex s = m.slot_index(h);
        m.unlink(m.stream_list, s);
        m.set_state(s, State::free);
        m.sbits[s] &= kPinned;
        m.push(m.classes[h.cls].freed, s);
    }
}

void HostCache::demand(const HostSlot& slot) {
    Impl& m = *impl_;
    const SlotIndex s = m.slot_index(slot);
    if (m.state[s] == State::transient && (m.sbits[s] & kNeedsRead) != 0) {
        m.submit(s, m.expert_of[s], reader::Priority::demand, reader::ByteClass::demand, Kind::demand);
        m.sbits[s] &= static_cast<SlotBits>(~kNeedsRead);
    } else if (m.state[s] == State::loading && m.expert_of[s] != kNone && (m.sbits[s] & kDemotion) == 0) {
        if ((m.sbits[s] & kFill) != 0) {
            m.demand_fill(s);
        } else if ((m.sbits[s] & kSubmitted) != 0) {
            m.raise_slot(s, reader::Priority::demand);
        }
    } else {
        throw std::logic_error("host_cache: demand of a slot that is neither leased nor loading");
    }
}

reader::ReadRequest HostCache::wave_read(const HostSlot& slot, int layer, int expert) const {
    const Impl& m = *impl_;
    if (m.stacked) {
        throw std::logic_error("host_cache: wave_read requires a single-record HostCache; use wave_reads");
    }
    const SlotIndex s = m.slot_index(slot);
    const ExpertIndex e = m.expert_index(layer, expert);
    if (m.cls_of[e] != slot.cls) {
        throw std::invalid_argument("host_cache: wave_read of an expert of another class than the slot's");
    }
    m.begin_read(s);
    reader::ReadRequest q{m.range(e), m.dst(s, e), reader::Priority::demand, reader::ByteClass::demand, {}};
    q.done = [sh = m.shared, s, e](const ReadResult& r) { sh->complete(s, e, Kind::wave, r); };
    return q;
}

std::array<reader::ReadRequest, 3> HostCache::wave_reads(const HostSlot& slot, int layer, int expert) const {
    const Impl& m = *impl_;
    if (!m.stacked) {
        throw std::logic_error("host_cache: wave_reads requires a stacked-slice HostCache");
    }
    const SlotIndex s = m.slot_index(slot);
    const ExpertIndex e = m.expert_index(layer, expert);
    if (m.cls_of[e] != slot.cls) {
        throw std::invalid_argument("host_cache: wave_reads of an expert of another class than the slot's");
    }
    m.begin_read(s);
    auto group = std::make_shared<SliceGroup>(m.shared, s, e, Kind::wave);
    std::array<reader::ReadRequest, 3> out{};
    std::byte* base = m.handle(s).data;
    std::size_t off = 0;
    for (std::size_t i = 0; i < 3; ++i) {
        const FileRange& fr = m.slices[e][i];
        out[i] = reader::ReadRequest{
            fr,
            {base + off, static_cast<std::size_t>(fr.size)},
            reader::Priority::demand,
            reader::ByteClass::demand,
            [group](const ReadResult& r) { group->on_slice_done(r); },
        };
        off += static_cast<std::size_t>(fr.size);
    }
    return out;
}

void HostCache::end_waves(std::span<const std::pair<HostSlot, ExpertRef>> last) {
    Impl& m = *impl_;
    struct Clear {
        Impl& m;
        std::span<const std::pair<HostSlot, ExpertRef>> last;
        std::size_t slots = 0;
        std::size_t experts = 0;
        ~Clear() {
            for (std::size_t i = 0; i < slots; ++i) {
                m.sbits[m.slot_index(last[i].first)] &= static_cast<SlotBits>(~kNamedSlot);
            }
            for (std::size_t i = 0; i < experts; ++i) {
                m.ebits[m.expert_index(last[i].second)] &= kExpertPersist;
            }
        }
    } clear{m, last};

    for (const auto& [slot, r] : last) {
        const SlotIndex s = m.slot_index(slot);
        const ExpertIndex e = m.expert_index(r);
        if (m.cls_of[e] != slot.cls) {
            throw std::invalid_argument("host_cache: end_waves maps an expert of another class than the slot's");
        }
        if (m.state[s] != State::transient || m.expert_of[s] == kNone) {
            throw std::logic_error("host_cache: end_waves of a slot that is not transient");
        }
        if ((m.sbits[s] & kNamedSlot) != 0) {
            throw std::logic_error("host_cache: end_waves names a slot twice");
        }
        m.sbits[s] |= kNamedSlot;
        ++clear.slots;
    }
    for (const auto& [slot, r] : last) {
        const ExpertIndex e = m.expert_index(r);
        const SlotIndex t = m.slot_of[e];
        if (t != kNone && t != m.slot_index(slot) && (m.sbits[t] & kNamedSlot) == 0) {
            throw std::logic_error("host_cache: end_waves maps an expert that has another slot");
        }
        if ((m.ebits[e] & kNamed) != 0) {
            throw std::logic_error("host_cache: end_waves names an expert twice");
        }
        m.ebits[e] |= kNamed;
        ++clear.experts;
    }
    for (const auto& [slot, r] : last) {
        m.unmap(m.slot_index(slot));
    }
    for (const auto& [slot, r] : last) {
        m.map(m.slot_index(slot), m.expert_index(r));
    }
    for (SlotIndex s = m.transient_list.head; s != kNone; s = m.next[s]) {
        m.sbits[s] |= kComputed;
    }
    m.transients_dirty = true;
}

void HostCache::pin(const HostSlot& slot) {
    Impl& m = *impl_;
    const SlotIndex s = m.slot_index(slot);
    if ((m.sbits[s] & kPinned) != 0) {
        throw std::logic_error("host_cache: pin of a pinned slot");
    }
    if (m.classes[slot.cls].never_used_slot(slot.index)) {
        throw std::logic_error("host_cache: pin of a never-used slot");
    }
    m.sbits[s] |= kPinned;
    if (m.state[s] == State::free) {
        ++m.classes[slot.cls].pinned_free;
    }
}

void HostCache::unpin(const HostSlot& slot) {
    Impl& m = *impl_;
    const SlotIndex s = m.slot_index(slot);
    if ((m.sbits[s] & kPinned) == 0) {
        throw std::logic_error("host_cache: unpin of a slot that is not pinned");
    }
    if ((m.sbits[s] & kDemotion) != 0) {
        throw std::logic_error("host_cache: unpin of a demotion slot; use commit_demotion");
    }
    m.sbits[s] &= static_cast<SlotBits>(~kPinned);
    if (m.state[s] == State::free) {
        --m.classes[slot.cls].pinned_free;
    }
}

void HostCache::set_hot(int layer, int expert, bool hot) {
    Impl& m = *impl_;
    ExpertBits& b = m.ebits[m.expert_index(layer, expert)];
    b = static_cast<ExpertBits>(hot ? (b | Flag::duplicate) : (b & ~Flag::duplicate));
}

void HostCache::tail_set(int layer, int expert) {
    Impl& m = *impl_;
    m.ebits[m.expert_index(layer, expert)] |= Flag::tail;
}

void HostCache::tail_clear(int layer, int expert) {
    Impl& m = *impl_;
    m.ebits[m.expert_index(layer, expert)] &= static_cast<ExpertBits>(~Flag::tail);
}

void HostCache::set_heat(std::span<const float> heat) {
    Impl& m = *impl_;
    if (heat.empty()) {
        return;
    }
    if (heat.size() != m.n_experts) {
        throw std::invalid_argument("host_cache: set_heat needs layers × experts entries");
    }
    std::copy(heat.begin(), heat.end(), m.heat.begin());
    m.transients_dirty = true;
}

std::span<const ExpertRef> HostCache::transients() const {
    impl_->refresh_transients();
    return impl_->transients;
}

void HostCache::record_access(int layer, int expert, std::uint64_t token_step) {
    Impl& m = *impl_;
    const ExpertIndex e = m.expert_index(layer, expert);
    m.last_access[e] = token_step;
    m.ebits[e] |= kHasAccess;
}

std::uint64_t HostCache::last_access_step(int layer, int expert) const {
    const Impl& m = *impl_;
    return m.last_access[m.expert_index(layer, expert)];
}

std::uint32_t HostCache::gc_duplicates(
    std::span<const ExpertRef> candidates, std::uint64_t current_step, std::uint64_t recency_window) {
    Impl& m = *impl_;
    std::vector<SlotIndex> victims;
    if (!candidates.empty()) {
        for (const ExpertRef& r : candidates) {
            (void)m.expert_index(r);
        }
        victims.reserve(candidates.size());
        for (const ExpertRef& r : candidates) {
            const SlotIndex s = m.slot_of[m.expert_index(r)];
            if (s != kNone && m.is_reclaimable_duplicate(s, current_step, recency_window)) {
                victims.push_back(s);
            }
        }
    } else {
        for (SlotIndex s = 0; s < m.slots(); ++s) {
            if (m.is_reclaimable_duplicate(s, current_step, recency_window)) {
                victims.push_back(s);
            }
        }
    }
    std::sort(victims.begin(), victims.end(), [&m](SlotIndex a, SlotIndex b) {
        const ExpertIndex ea = m.expert_of[a];
        const ExpertIndex eb = m.expert_of[b];
        if (m.heat[ea] != m.heat[eb]) {
            return m.heat[ea] < m.heat[eb];
        }
        if (ea != eb) {
            return ea < eb;
        }
        return a < b;
    });
    victims.erase(std::unique(victims.begin(), victims.end()), victims.end());
    for (const SlotIndex s : victims) {
        m.free_to_freed(s);
    }
    return static_cast<std::uint32_t>(victims.size());
}

std::optional<HostSlot> HostCache::lease_for_demotion(int layer, int expert) {
    Impl& m = *impl_;
    const ExpertIndex e = m.expert_index(layer, expert);
    const std::uint8_t c = m.cls_of[e];
    const Impl::Class& k = m.classes[c];
    const std::uint32_t free_unpinned = k.free - k.pinned_free;
    SlotIndex s = kNone;
    const SlotIndex cur = m.slot_of[e];
    if (cur != kNone) {
        if (!m.lingering(cur) || (m.sbits[cur] & kPinned) != 0) {
            return std::nullopt;
        }
        if (free_unpinned <= k.floor) {
            const SlotIndex victim = m.coldest_backup_duplicate(c);
            if (victim == kNone) {
                return std::nullopt;
            }
            m.free_to_freed(victim);
        }
        m.take_free(cur);
        s = cur;
    } else {
        if (free_unpinned > k.floor) {
            s = m.reuse_free(c);
        }
        if (s != kNone) {
            m.take_free(s);
        } else {
            s = m.coldest_backup_duplicate(c);
            if (s == kNone) {
                return std::nullopt;
            }
            m.unmap(s);
        }
    }
    m.leased = true;
    m.map(s, e);
    m.set_state(s, State::loading);
    m.sbits[s] = static_cast<SlotBits>(kPinned | kDemotion);
    m.begin_read(s);
    return m.handle(s);
}

void HostCache::commit_demotion(const HostSlot& slot, bool ok) {
    Impl& m = *impl_;
    const SlotIndex s = m.slot_index(slot);
    if (m.state[s] != State::loading || (m.sbits[s] & kDemotion) == 0 || m.expert_of[s] == kNone) {
        throw std::logic_error("host_cache: commit_demotion of a slot not leased for demotion");
    }
    if (ok) {
        m.ebits[m.expert_of[s]] &= static_cast<ExpertBits>(~Flag::duplicate);
        m.sbits[s] = 0;
        m.set_state(s, State::resident);
        m.shared->outcome[s].store(Outcome::done, std::memory_order_relaxed);
        m.shared->landed[s].store(true, std::memory_order_release);
    } else {
        m.sbits[s] = 0;
        m.shared->outcome[s].store(Outcome::failed, std::memory_order_relaxed);
        m.free_to_freed(s);
    }
}

void HostCache::check(const placement::Decisions& d) const {
    const Impl& m = *impl_;
    auto bad = [](const std::string& what) { throw std::invalid_argument("host_cache: Decisions: " + what); };
    auto name = [](const ExpertRef& r) {
        return "layer " + std::to_string(r.layer) + " expert " + std::to_string(r.expert);
    };
    auto state_of = [&m](ExpertIndex e) -> std::optional<State> {
        const SlotIndex s = m.slot_of[e];
        if (s == kNone || m.lingering(s)) {
            return std::nullopt;
        }
        return m.state[s];
    };
    for (const auto* list : {&d.admit, &d.host_evict, &d.release, &d.tail_set, &d.tail_clear}) {
        for (const ExpertRef& r : *list) {
            (void)m.expert_index(r);
        }
    }
    for (const placement::Prefetch& p : d.prefetch) {
        (void)m.expert_index(p.layer, p.expert);
    }
    const Impl::ClearMarks clear_marks{m, d};
    ExpertBits* const b = m.ebits.data();
    for (const auto* list : {&d.admit, &d.release}) {
        for (const ExpertRef& r : *list) {
            const ExpertIndex e = m.expert_index(r);
            if (state_of(e) != State::transient) {
                bad("admit or release of " + name(r) + ", which is not transient");
            }
            if ((b[e] & kNamed) != 0) {
                bad(name(r) + " is named twice in admit and release");
            }
            b[e] |= kNamed;
        }
    }
    for (SlotIndex s = m.transient_list.head; s != kNone; s = m.next[s]) {
        if ((b[m.expert_of[s]] & kNamed) == 0) {
            bad("the transient " + name(m.ref(m.expert_of[s])) + " is neither admitted nor released");
        }
    }
    for (const ExpertRef& r : d.tail_set) {
        b[m.expert_index(r)] |= kTailSet;
    }
    for (const ExpertRef& r : d.tail_clear) {
        const ExpertIndex e = m.expert_index(r);
        if ((b[e] & kTailSet) != 0) {
            bad(name(r) + " is in both tail_set and tail_clear");
        }
        b[e] |= kTailClear;
    }
    for (const ExpertRef& r : d.host_evict) {
        const ExpertIndex e = m.expert_index(r);
        const std::optional<State> st = state_of(e);
        if (st == State::loading) {
            bad("host_evict of the loading " + name(r));
        }
        if (st != State::resident || (b[e] & kEvicted) != 0) {
            bad("host_evict of " + name(r) + ", which is not resident");
        }
        b[e] |= kEvicted;
        const bool is_tail = (b[e] & kTailSet) != 0 || ((b[e] & Flag::tail) != 0 && (b[e] & kTailClear) == 0);
        if (is_tail) {
            bad("host_evict of the tail duplicate " + name(r));
        }
    }
    for (std::size_t i = 0; i < d.prefetch.size(); ++i) {
        const std::uint32_t id = d.prefetch[i].id;
        for (std::size_t j = 0; j < i; ++j) {
            if (d.prefetch[j].id == id) {
                bad("Prefetch id " + std::to_string(id) + " repeats");
            }
        }
        if (m.pending_slot(id) != kNone) {
            bad("Prefetch id " + std::to_string(id) + " is a pending load's");
        }
    }
}

void HostCache::apply(const placement::Decisions& d) {
    check(d);
    Impl& m = *impl_;
    for (const ExpertRef& r : d.tail_set) {
        m.ebits[m.expert_index(r)] |= Flag::tail;
    }
    for (const ExpertRef& r : d.tail_clear) {
        m.ebits[m.expert_index(r)] &= static_cast<ExpertBits>(~Flag::tail);
    }
    for (const ExpertRef& r : d.admit) {
        const SlotIndex s = m.slot_of[m.expert_index(r)];
        m.unlink(m.transient_list, s);
        m.set_state(s, State::resident);
    }
    if (d.madvise_cold_prefill) {
        (void)madvise_cold_transient();
    }
    for (const ExpertRef& r : d.host_evict) {
        m.free_to_freed(m.slot_of[m.expert_index(r)]);
    }
    for (const ExpertRef& r : d.release) {
        const SlotIndex s = m.slot_of[m.expert_index(r)];
        if ((m.sbits[s] & kNeedsRead) != 0 && !m.shared->landed[s].load(std::memory_order_acquire)) {
            m.free_to_freed(s);
            continue;
        }
        m.unlink(m.transient_list, s);
        m.set_state(s, State::free);
        m.push(m.classes[m.class_of_slot(s)].lingering, s);
    }
    for (const placement::Prefetch& p : d.prefetch) {
        m.prefetch(p);
    }
    for (const std::uint32_t id : d.cancel) {
        m.cancel(id);
    }
    m.transients_dirty = true;
}

void HostCache::Impl::prefetch(const placement::Prefetch& p) {
    const ExpertIndex e = expert_index(p.layer, p.expert);
    const std::uint8_t c = cls_of[e];
    const Class& k = classes[c];
    auto reject = [&] { rejected.push_back({p.id, placement::Result::Status::cancelled, 0, 0.0f, 0.0f, 0.0f}); };
    SlotIndex s = slot_of[e];
    const std::uint32_t free_unpinned = k.free - k.pinned_free;
    if (s != kNone) {
        const std::uint8_t o = shared->outcome[s].load(std::memory_order_relaxed);
        const bool takes_free = (sbits[s] & kPinned) == 0;
        if (!lingering(s) || o != Outcome::done || (takes_free && free_unpinned < k.floor + 1)) {
            reject();
            return;
        }
        unlink(classes[c].lingering, s);
        set_state(s, State::loading);
        sbits[s] = static_cast<SlotBits>((sbits[s] & kPinned) | kNoRead);
        prefetch_id[s] = p.id;
        pending.push_back(s);
        return;
    }
    if (free_unpinned >= k.floor + 1) {
        s = reuse_free(c);
    }
    if (free_unpinned < k.floor + 1 || s == kNone) {
        reject();
        return;
    }
    take_free(s);
    map(s, e);
    set_state(s, State::loading);
    sbits[s] &= kPinned;
    prefetch_id[s] = p.id;
    begin_read(s);
    pending.push_back(s);
    try {
        submit(s, e, reader::Priority::prefetch, reader::ByteClass::prefetch, Kind::load);
    } catch (const std::exception& x) {
        pending.pop_back();
        free_to_freed(s);
        rejected.push_back({p.id, placement::Result::Status::failed, 0, 0.0f, 0.0f, 0.0f});
        warn(e, std::string("failed (") + x.what() + ")");
    }
}

void HostCache::Impl::cancel(std::uint32_t id) {
    const SlotIndex s = pending_slot(id);
    if (s == kNone || (sbits[s] & kCancelled) != 0) {
        return;
    }
    if ((sbits[s] & kFill) != 0) {
        cancel_fill_claim(s);
    }
    if ((sbits[s] & kSubmitted) != 0) {
        cancel_slot(s);
    }
    unmap(s);
    sbits[s] |= kCancelled;
}

std::vector<placement::Result> HostCache::commit_loads() {
    Impl& m = *impl_;
    std::vector<Completion> list;
    {
        const std::lock_guard lock(m.shared->m);
        list.swap(m.shared->completions);
    }
    std::vector<placement::Result> out;
    auto finish = [&m, &out](SlotIndex s, Outcome o, const ReadResult* r, const std::string& refused) {
        const bool was_cancelled = (m.sbits[s] & kCancelled) != 0;
        const auto status = was_cancelled          ? placement::Result::Status::cancelled
                            : o == Outcome::done   ? placement::Result::Status::done
                            : o == Outcome::failed ? placement::Result::Status::failed
                                                   : placement::Result::Status::cancelled;
        out.push_back(
            {m.prefetch_id[s],
             status,
             r != nullptr ? r->bytes : 0,
             r != nullptr ? static_cast<float>(r->queue_ms) : 0.0f,
             r != nullptr ? static_cast<float>(r->read_ms) : 0.0f,
             0.0f});
        m.pending.erase(std::find(m.pending.begin(), m.pending.end(), s));
        if (status == placement::Result::Status::done) {
            m.set_state(s, State::resident);
            m.sbits[s] &= kPinned;
            return;
        }
        if (!was_cancelled) {
            if (refused.empty()) {
                m.warn(m.expert_of[s], o);
            } else {
                m.warn(m.expert_of[s], "failed (" + refused + ")");
            }
        }
        m.free_to_freed(s);
    };
    std::vector<Completion> deferred;
    for (const Completion& c : list) {
        const Outcome o = c.result.status == ReadResult::Status::done     ? Outcome::done
                          : c.result.status == ReadResult::Status::failed ? Outcome::failed
                                                                          : Outcome::cancelled;
        if (c.kind == Kind::fill && (m.shared->claim[c.slot].load(std::memory_order_acquire) & kSub) == 0) {
            deferred.push_back(c);
            continue;
        }
        if (c.kind == Kind::load || is_fill(c.kind)) {
            finish(c.slot, o, &c.result, c.refused);
            continue;
        }
        m.warn(c.expert, o);
        if (m.expert_of[c.slot] == c.expert && m.state[c.slot] != State::loading) {
            m.free_to_freed(c.slot);
        }
    }
    for (std::size_t i = m.pending.size(); i-- > 0;) {
        const SlotIndex s = m.pending[i];
        if ((m.sbits[s] & kNoRead) != 0) {
            finish(s, Outcome::done, nullptr, {});
        }
    }
    if (!deferred.empty()) {
        const std::lock_guard lock(m.shared->m);
        m.shared->completions.insert(m.shared->completions.begin(), deferred.begin(), deferred.end());
    }
    out.insert(out.end(), m.rejected.begin(), m.rejected.end());
    m.rejected.clear();
    m.transients_dirty = true;
    return out;
}

void HostCache::Impl::demand_fill(SlotIndex s) {
    Claim c = 0;
    if (shared->claim[s].compare_exchange_strong(c, kOwnDemand, std::memory_order_acq_rel)) {
        try {
            submit(s, expert_of[s], reader::Priority::demand, reader::ByteClass::demand, Kind::fill_demand);
        } catch (const std::exception& x) {
            shared->settle_refused(s, expert_of[s], Kind::fill_demand, x.what());
        }
    } else if ((c & kOwner) == kOwnFill) {
        request(s, kRaiseReq);
    }
}

void HostCache::start_fill(
    std::span<const placement::Prefetch> host_loads, std::function<void(const HostCacheLoadReport&)> done) {
    Impl& m = *impl_;
    if (m.fill_started) {
        throw std::logic_error("host_cache: start_fill called twice");
    }
    if (m.leased) {
        throw std::logic_error("host_cache: start_fill after a lease");
    }
    std::vector<std::uint32_t> ids;
    ids.reserve(host_loads.size());
    std::vector<std::uint32_t> pending_ids;
    pending_ids.reserve(m.pending.size());
    for (const placement::Prefetch& p : host_loads) {
        (void)m.expert_index(p.layer, p.expert);
        ids.push_back(p.id);
    }
    for (const SlotIndex s : m.pending) {
        pending_ids.push_back(m.prefetch_id[s]);
    }
    std::sort(ids.begin(), ids.end());
    std::sort(pending_ids.begin(), pending_ids.end());
    if (const auto it = std::adjacent_find(ids.begin(), ids.end()); it != ids.end()) {
        throw std::invalid_argument("host_cache: start_fill: Prefetch id " + std::to_string(*it) + " repeats");
    }
    for (const std::uint32_t id : ids) {
        if (std::binary_search(pending_ids.begin(), pending_ids.end(), id)) {
            throw std::invalid_argument(
                "host_cache: start_fill: Prefetch id " + std::to_string(id) + " is a pending load's");
        }
    }

    std::vector<std::uint32_t> next_slot(m.classes.size());
    for (std::size_t c = 0; c < m.classes.size(); ++c) {
        next_slot[c] = std::max(m.classes[c].floor, m.classes[c].never_used);
    }
    m.fill_loads.reserve(host_loads.size());
    m.pending.reserve(m.pending.size() + host_loads.size());
    m.rejected.reserve(m.rejected.size() + host_loads.size());

    const int lanes = std::max(1, m.reads->lanes(m.pack));
    const auto t0 = std::chrono::steady_clock::now();
    m.fill_thread = std::thread([&m, lanes, done = std::move(done), t0] { m.fill_run(m.fill_loads, lanes, done, t0); });
    m.fill_started = true;

    for (std::size_t c = 0; c < m.classes.size(); ++c) {
        m.classes[c].fill_lo = next_slot[c];
    }
    std::vector<Impl::FillLoad>& loads = m.fill_loads;
    for (const placement::Prefetch& p : host_loads) {
        const ExpertIndex e = m.expert_index(p.layer, p.expert);
        const std::uint8_t c = m.cls_of[e];
        Impl::Class& k = m.classes[c];
        if (m.slot_of[e] != kNone || next_slot[c] >= k.slots) {
            m.rejected.push_back({p.id, placement::Result::Status::cancelled, 0, 0.0f, 0.0f, 0.0f});
            continue;
        }
        const SlotIndex s = k.first + next_slot[c]++;
        m.map(s, e);
        m.set_state(s, State::loading);
        m.sbits[s] = kFill;
        m.prefetch_id[s] = p.id;
        m.begin_read(s);
        m.shared->claim[s].store(0, std::memory_order_relaxed);
        m.pending.push_back(s);
        loads.push_back({s, e});
    }
    for (std::size_t c = 0; c < m.classes.size(); ++c) {
        Impl::Class& k = m.classes[c];
        k.fill_hi = next_slot[c];
        if (k.never_used == k.fill_lo) {
            k.never_used = k.fill_hi;
        }
    }
    m.transients_dirty = true;

    bool pin_failed = false;
    if (!m.cfg.fill_cpus.empty()) {
        cpu_set_t set;
        CPU_ZERO(&set);
        bool settable = true;
        for (const int c : m.cfg.fill_cpus) {
            if (c < 0 || c >= CPU_SETSIZE) {
                settable = false;
            } else {
                CPU_SET(c, &set);
            }
        }
        pin_failed = !settable || pthread_setaffinity_np(m.fill_thread.native_handle(), sizeof set, &set) != 0;
    }
    {
        const std::lock_guard lock(m.shared->m);
        m.shared->fill_go = true;
        m.shared->cv.notify_all();
    }
    if (pin_failed && m.cfg.warn) {
        std::string list;
        for (const int c : m.cfg.fill_cpus) {
            list += (list.empty() ? "" : ",") + std::to_string(c);
        }
        m.cfg.warn("fill_cpus_ignored", "fill_cpus " + list + " cannot be set; the fill thread runs unpinned");
    }
}

void HostCache::Impl::fill_run(
    const std::vector<FillLoad>& loads,
    int lanes,
    const std::function<void(const HostCacheLoadReport&)>& done,
    std::chrono::steady_clock::time_point t0) {
    Shared& sh = *shared;
    bool stopped = false;
    {
        std::unique_lock lock(sh.m);
        sh.cv.wait(lock, [&sh] { return sh.fill_go || sh.fill_stop; });
        stopped = !sh.fill_go;
    }
    for (const FillLoad& l : loads) {
        const SlotIndex s = l.slot;
        {
            std::unique_lock lock(sh.m);
            sh.cv.wait(lock, [&sh, lanes] { return sh.fill_own < static_cast<std::uint32_t>(lanes) || sh.fill_stop; });
            if (sh.fill_stop) {
                stopped = true;
                break;
            }
        }
        Claim c = 0;
        if (!sh.claim[s].compare_exchange_strong(c, kOwnFill, std::memory_order_acq_rel)) {
            continue;
        }
        {
            std::unique_lock lock(sh.m);
            if (sh.fill_stop) {
                lock.unlock();
                sh.settle_unsubmitted(s, l.expert);
                stopped = true;
                break;
            }
            ++sh.in_flight;
            ++sh.fill_own;
        }
        std::optional<std::string> refused;
        std::array<TicketT, 3> ts{};
        std::uint8_t tc = 0;
        try {
            submit_requests(s, l.expert, reader::Priority::prefetch, reader::ByteClass::fill, Kind::fill, ts, tc);
        } catch (const std::exception& x) {
            refused = x.what();
        }
        if (refused) {
            sh.claim[s].fetch_or(kSub | kRefused, std::memory_order_acq_rel);
            {
                const std::lock_guard lock(sh.m);
                --sh.in_flight;
                --sh.fill_own;
            }
            sh.settle_refused(s, l.expert, Kind::fill, std::move(*refused));
            continue;
        }
        tickets[s] = ts;
        ticket_count[s] = tc;
        const Claim prev_c = sh.claim[s].fetch_or(kSub, std::memory_order_acq_rel);
        if ((prev_c & kRaiseReq) != 0) {
            raise_slot(s, reader::Priority::demand);
        }
        if ((prev_c & kCancelReq) != 0) {
            cancel_slot(s);
        }
    }
    if (!stopped) {
        std::unique_lock lock(sh.m);
        sh.cv.wait(lock, [&sh, &loads] { return sh.fill_finished == loads.size() || sh.fill_stop; });
        stopped = sh.fill_stop;
    }
    if (stopped) {
        std::unique_lock lock(sh.m);
        sh.cv.wait(lock, [&sh] { return sh.fill_own == 0; });
    }
    HostCacheLoadReport report{};
    {
        const std::lock_guard lock(sh.m);
        report.experts = sh.fill_done;
        report.bytes = sh.fill_bytes;
    }
    report.failed = static_cast<std::uint32_t>(loads.size()) - report.experts;
    report.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (done) {
        done(report);
    }
    const std::lock_guard lock(sh.m);
    sh.fill_returned = true;
    sh.cv.notify_all();
}

void HostCache::wait_fill(const std::function<void()>& on_progress) {
    Impl& m = *impl_;
    if (!m.fill_started) {
        throw std::logic_error("host_cache: wait_fill before start_fill");
    }
    {
        std::unique_lock lock(m.shared->m);
        std::uint32_t seen = m.shared->fill_finished;
        while (!m.shared->fill_returned || m.shared->fill_finished != seen) {
            m.shared->cv.wait(lock, [&m, seen] { return m.shared->fill_returned || m.shared->fill_finished != seen; });
            const std::uint32_t cur = m.shared->fill_finished;
            if (cur != seen) {
                seen = cur;
                if (on_progress) {
                    lock.unlock();
                    on_progress();
                    lock.lock();
                }
            }
        }
    }
    const std::vector<placement::Result> results = commit_loads();
    m.rejected.insert(m.rejected.begin(), results.begin(), results.end());
}

}  // namespace amiom::hostcache
