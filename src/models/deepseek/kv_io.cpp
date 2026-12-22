// SPDX-License-Identifier: Apache-2.0

#include "amiom/model/kv_io.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "amiom/error.hpp"
#include "amiom/event.hpp"
#include "models/deepseek/kv_cache.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::model {

namespace pc = amiom::prompt_cache;

namespace {

const KvGroup& group_of_source(const LayerTable& table, int source, int* group_index) {
    const auto groups = table.groups();
    for (std::size_t g = 0; g < groups.size(); ++g) {
        if (groups[g].source == source) {
            *group_index = static_cast<int>(g);
            return groups[g];
        }
    }
    throw std::invalid_argument("kv_io: layer " + std::to_string(source) + " is not a KV source");
}

// Appends the KV and Index K copies of rows [first_pos / ratio, end_pos / ratio) of every source, laid out as
// plan_canonical_block(spec, first_pos, end_pos) lays them out in `section`.
void append_global_rows(
    const pc::CompactFormatSpec& spec,
    const LayerTable& table,
    int session,
    std::int64_t first_pos,
    std::int64_t end_pos,
    KvSection section,
    std::vector<KvCopy>& out) {
    const pc::BlockLayoutPlan plan = pc::plan_canonical_block(spec, first_pos, end_pos, 1);
    for (const pc::BlockSlice& slice : plan.slices) {
        if (slice.row_count == 0) {
            continue;
        }
        int g_idx = -1;
        const KvGroup& g = group_of_source(table, slice.layer, &g_idx);
        const std::int64_t first_row = first_pos / slice.ratio;
        if (first_row + slice.row_count > g.stride) {
            throw std::invalid_argument(
                "kv_io: rows [" + std::to_string(first_row) + ", " + std::to_string(first_row + slice.row_count) +
                ") exceed the Session stride " + std::to_string(g.stride));
        }
        const auto row = static_cast<std::size_t>(std::int64_t{session} * g.stride + first_row);
        out.push_back(
            KvCopy{
                .pool = slice.is_key ? KvPool::index_k : KvPool::compressed_kv,
                .index = slice.is_key ? slice.layer : g_idx,
                .device_offset = row * slice.row_bytes,
                .section = section,
                .section_offset = slice.byte_offset,
                .bytes = slice.byte_length,
            });
    }
}

class PinnedBytes {
public:
    PinnedBytes() = default;
    PinnedBytes(int ordinal, std::size_t bytes) : ordinal_(ordinal), bytes_(bytes) {
        amiom::detail::ScopedDevice guard(ordinal_);
        void* raw = nullptr;
        AMIOM_HIP_CHECK(hipHostMalloc(&raw, bytes_, hipHostMallocPortable));
        data_ = static_cast<std::byte*>(raw);
    }
    ~PinnedBytes() noexcept {
        if (data_ != nullptr) {
            amiom::detail::ScopedDeviceNoThrow guard(ordinal_);
            (void)hipHostFree(data_);
        }
    }
    PinnedBytes(const PinnedBytes&) = delete;
    PinnedBytes& operator=(const PinnedBytes&) = delete;
    PinnedBytes(PinnedBytes&& o) noexcept :
        ordinal_(o.ordinal_), bytes_(std::exchange(o.bytes_, 0)), data_(std::exchange(o.data_, nullptr)) {}
    PinnedBytes& operator=(PinnedBytes&& o) noexcept {
        if (this != &o) {
            PinnedBytes old(std::move(*this));
            ordinal_ = o.ordinal_;
            bytes_ = std::exchange(o.bytes_, 0);
            data_ = std::exchange(o.data_, nullptr);
        }
        return *this;
    }

    [[nodiscard]] std::span<std::byte> span(std::size_t offset, std::size_t n) const {
        if (offset > bytes_ || n > bytes_ - offset) {
            throw std::out_of_range("kv_io: staging range out of bounds");
        }
        return {data_ + offset, n};
    }
    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }

private:
    int ordinal_ = 0;
    std::size_t bytes_ = 0;
    std::byte* data_ = nullptr;
};

// The EngramStreamer invariant and the token vocabulary: tail_len == min(kHistory, pos) with ids in [0, vocab).
template <class State>
bool valid_engram_lookback(const State& s, std::int64_t pos, std::int32_t vocab) {
    if (pos < 0 || s.next_pos != pos) {
        return false;
    }
    const std::int64_t n = std::min<std::int64_t>(engram::kHistory, pos);
    if (static_cast<std::int64_t>(s.tail_len) != n) {
        return false;
    }
    for (std::int64_t i = 0; i < n; ++i) {
        const std::int32_t id = s.tail[static_cast<std::size_t>(i)];
        if (id < 0 || (vocab > 0 && id >= vocab)) {
            return false;
        }
    }
    return true;
}

}  // namespace

pc::CompactFormatSpec compact_spec_for(const RestorePointLayout& layout, const LayerTable& table) {
    pc::CompactFormatSpec spec;
    spec.kv_format = layout.kv_format;
    spec.block_tokens = static_cast<std::int32_t>(layout.cache_block_tokens);
    const bool compact = layout.kv_format == 2;
    std::size_t n = 0;
    for (const KvGroup& g : table.groups()) {
        if (g.source < 0) {
            continue;
        }
        if (n == spec.sources.size()) {
            throw std::invalid_argument("compact_spec_for: more than 4 KV sources");
        }
        spec.sources[n++] = pc::BlockSourceSpec{
            .layer = g.source,
            .ratio = g.ratio,
            .kv_row_bytes = compact ? 288u : 1024u,
            .key_row_bytes = compact ? 68u : 256u,
        };
    }
    if (n != spec.sources.size()) {
        throw std::invalid_argument("compact_spec_for: " + std::to_string(n) + " KV sources, not 4");
    }
    spec.swa_layers = layout.swa_restore_layers;
    spec.swa_positions = layout.swa_ring_positions;
    spec.swa_row_bytes = static_cast<std::uint32_t>(layout.swa_row_bytes);
    spec.carry_bytes_per_source = static_cast<std::uint32_t>(layout.compressor_carry_bytes);
    spec.dspark_tap_bytes = static_cast<std::uint32_t>(layout.dspark_tap_bytes);
    return spec;
}

std::vector<KvCopy> plan_block_copies(
    const pc::CompactFormatSpec& spec, const LayerTable& table, int session, std::int64_t block_end) {
    if (block_end < spec.block_tokens || block_end % spec.block_tokens != 0) {
        throw std::invalid_argument("plan_block_copies: block end " + std::to_string(block_end) + " off a boundary");
    }
    (void)table.session_ring_offset(session);  // validates the Session
    std::vector<KvCopy> out;
    append_global_rows(spec, table, session, block_end - spec.block_tokens, block_end, KvSection::block, out);
    return out;
}

std::vector<KvCopy> plan_point_copies(
    const pc::CompactFormatSpec& spec, const LayerTable& table, int session, std::int64_t R) {
    if (R < 1 || R > table.context_length()) {
        throw std::invalid_argument("plan_point_copies: R " + std::to_string(R) + " outside the context");
    }
    if (spec.swa_layers != table.num_layers()) {
        throw std::invalid_argument("plan_point_copies: the spec's SWA layers do not match the layer table");
    }
    std::vector<KvCopy> out;

    // SWA rows of positions [R - W, R), position order, through the Session's ring slots.
    const std::int64_t W = spec.swa_positions;
    const std::int64_t base = table.session_ring_offset(session);
    const std::int64_t slots = table.session_ring_slots();
    const std::size_t row = spec.swa_row_bytes;
    for (int l = 0; l < spec.swa_layers; ++l) {
        std::int64_t p = std::max<std::int64_t>(0, R - W);
        while (p < R) {
            const std::int64_t slot = p % slots;
            const std::int64_t run = std::min(R - p, slots - slot);
            out.push_back(
                KvCopy{
                    .pool = KvPool::swa,
                    .index = l,
                    .device_offset = static_cast<std::size_t>(base + slot) * row,
                    .section = KvSection::swa,
                    .section_offset = static_cast<std::size_t>(std::int64_t{l} * W + (p - (R - W))) * row,
                    .bytes = static_cast<std::size_t>(run) * row,
                });
            p += run;
        }
    }

    // The ratio-2 compressor carry (the even partner waiting at R - 1).
    if (R % 2 != 0) {
        std::size_t at = 0;
        for (const pc::BlockSourceSpec& src : spec.sources) {
            if (src.ratio != 2) {
                continue;
            }
            out.push_back(
                KvCopy{
                    .pool = KvPool::compressor_state,
                    .index = src.layer,
                    .device_offset = static_cast<std::size_t>(models::deepseek::compressor_carry_slot(session, R - 1)) *
                                     spec.carry_bytes_per_source,
                    .section = KvSection::carry,
                    .section_offset = at,
                    .bytes = spec.carry_bytes_per_source,
                });
            at += spec.carry_bytes_per_source;
        }
    }

    // The Global+Index rows past the last whole Cache Block.
    const std::int64_t block_start = R / spec.block_tokens * spec.block_tokens;
    if (block_start < R) {
        append_global_rows(spec, table, session, block_start, R, KvSection::tail, out);
    }
    return out;
}

std::size_t section_bytes(std::span<const KvCopy> copies, KvSection section) {
    std::size_t n = 0;
    for (const KvCopy& c : copies) {
        if (c.section == section) {
            n += c.bytes;
        }
    }
    return n;
}

struct KvIo::Impl {
    KvCache& kv;
    std::vector<Device*> devices;
    pc::CompactFormatSpec spec;
    std::size_t swa_bytes = 0, carry_bytes = 0, max_tail_bytes = 0;
    PinnedBytes capture_staging, restore_staging, reset_slot;
    std::vector<Event> compute_done, transfer_done;

    Impl(KvCache& k, std::vector<Device*> devs) :
        kv(k), devices(std::move(devs)), spec(compact_spec_for(k.restore_point_layout(), k.layer_table())) {
        if (devices.empty()) {
            throw std::invalid_argument("KvIo: no devices");
        }
        for (int r = 0; r < world_size(); ++r) {
            if (&k.swa_ring(r, 0).device() != devices[static_cast<std::size_t>(r)]) {  // throws past the last rank
                throw std::invalid_argument("KvIo: devices must be the KvCache's ranks, in rank order");
            }
        }
        swa_bytes = static_cast<std::size_t>(spec.swa_layers) * static_cast<std::size_t>(spec.swa_positions) *
                    spec.swa_row_bytes;
        std::size_t ratio2 = 0;
        for (const pc::BlockSourceSpec& s : spec.sources) {
            ratio2 += s.ratio == 2 ? 1u : 0u;
        }
        carry_bytes = ratio2 * spec.carry_bytes_per_source;
        max_tail_bytes = pc::plan_canonical_block(spec, 0, spec.block_tokens - 1, 1).total_bytes;
        const std::size_t block_bytes = pc::plan_canonical_block(spec, 0, spec.block_tokens, 1).total_bytes;
        const std::size_t capture_bytes =
            std::max(block_bytes, swa_bytes + carry_bytes + max_tail_bytes + spec.dspark_tap_bytes);
        const std::size_t restore_bytes =
            std::max(block_bytes, pc::restore_point_bytes(spec, spec.block_tokens - 1, true));
        const int ordinal = devices[0]->ordinal();
        capture_staging = PinnedBytes(ordinal, capture_bytes);
        restore_staging = PinnedBytes(ordinal, restore_bytes);
        reset_slot = PinnedBytes(ordinal, spec.carry_bytes_per_source);
        const std::vector<float> reset = detail::make_compressor_reset_slots(spec.carry_bytes_per_source / 8u, 1u);
        std::memcpy(reset_slot.span(0, reset_slot.size()).data(), reset.data(), reset_slot.size());
        for (Device* d : devices) {
            compute_done.emplace_back(*d, false);
            transfer_done.emplace_back(*d, false);
        }
    }

    [[nodiscard]] int world_size() const { return static_cast<int>(devices.size()); }

    [[nodiscard]] Tensor pool_view(int rank, const KvCopy& c) const {
        switch (c.pool) {
            case KvPool::swa: return kv.swa_ring(rank, c.index);
            case KvPool::compressed_kv: return kv.compressed_kv(rank, c.index);
            case KvPool::index_k: return kv.index_k(rank, c.index);
            case KvPool::compressor_state: return kv.compressor_state(rank, c.index);
        }
        throw std::logic_error("KvIo: unknown pool");
    }

    [[nodiscard]] int rank_of(const Device& d) const {
        for (std::size_t r = 0; r < devices.size(); ++r) {
            if (devices[r] == &d) {
                return static_cast<int>(r);
            }
        }
        return -1;
    }

    // The transfer stream of rank r starts after the compute stream's queued work.
    void transfer_after_compute(int r) {
        Device& d = *devices[static_cast<std::size_t>(r)];
        compute_done[static_cast<std::size_t>(r)].record(d.compute_stream());
        d.transfer_stream().wait_event(compute_done[static_cast<std::size_t>(r)]);
    }

    // The compute stream of rank r waits for the copies queued on its transfer stream.
    void compute_after_transfer(int r) {
        Device& d = *devices[static_cast<std::size_t>(r)];
        transfer_done[static_cast<std::size_t>(r)].record(d.transfer_stream());
        d.compute_stream().wait_event(transfer_done[static_cast<std::size_t>(r)]);
    }

    void read_rank0(std::span<const KvCopy> copies, const std::array<std::size_t, 4>& section_base) {
        Stream& ts = devices[0]->transfer_stream();
        for (const KvCopy& c : copies) {
            const std::size_t at = section_base[static_cast<std::size_t>(c.section)] + c.section_offset;
            copy_to_host(ts, pool_view(0, c), c.device_offset, capture_staging.span(at, c.bytes), false);
        }
    }

    void write_rank(int r, std::span<const KvCopy> copies, const std::array<std::size_t, 4>& section_base) {
        Stream& ts = devices[static_cast<std::size_t>(r)]->transfer_stream();
        for (const KvCopy& c : copies) {
            const std::size_t at = section_base[static_cast<std::size_t>(c.section)] + c.section_offset;
            Tensor dst = pool_view(r, c);
            copy_to_device(ts, restore_staging.span(at, c.bytes), dst, c.device_offset);
        }
    }

    void sync_transfers() {
        for (Device* d : devices) {
            d->transfer_stream().synchronize();
        }
    }

    [[nodiscard]] bool session_ok(int session) const { return session >= 0 && session < kv.layer_table().sessions(); }
};

KvIo::KvIo(KvCache& kv, std::vector<Device*> devices) : impl_(std::make_unique<Impl>(kv, std::move(devices))) {}
KvIo::~KvIo() = default;

const pc::CompactFormatSpec& KvIo::format() const { return impl_->spec; }

std::int64_t KvIo::session_position(int session) const { return impl_->kv.session_position(session); }

bool KvIo::capture_block(int session, std::int64_t block_end, pc::Buffer& out_buf) {
    Impl& m = *impl_;
    const std::int64_t B = m.spec.block_tokens;
    if (!m.session_ok(session) || block_end < B || block_end % B != 0 || block_end > m.kv.session_position(session)) {
        return false;
    }
    const pc::BlockLayoutPlan plan = pc::plan_canonical_block(m.spec, block_end - B, block_end, 1);
    if (out_buf.size() != plan.total_bytes) {
        return false;
    }
    const std::vector<KvCopy> copies = plan_block_copies(m.spec, m.kv.layer_table(), session, block_end);
    m.transfer_after_compute(0);
    m.read_rank0(copies, {0, 0, 0, 0});
    m.devices[0]->transfer_stream().synchronize();
    std::memcpy(out_buf.span().data(), m.capture_staging.span(0, plan.total_bytes).data(), plan.total_bytes);
    return true;
}

bool KvIo::capture_restore_point(
    int session,
    std::int64_t pos,
    const engram::SessionHasherState& engram_state,
    const Tensor* dspark_taps_dev,
    pc::Buffer& out_buf) {
    Impl& m = *impl_;
    const std::int32_t vocab = m.kv.layer_table().args().vocab_size;
    if (!m.session_ok(session) || pos < 1 || pos > m.kv.session_position(session) ||
        !valid_engram_lookback(engram_state, pos, vocab)) {
        return false;
    }
    const bool taps = dspark_taps_dev != nullptr;
    if (taps && dspark_taps_dev->byte_size() != m.spec.dspark_tap_bytes) {
        return false;
    }
    const int taps_rank = taps ? m.rank_of(dspark_taps_dev->device()) : 0;
    if (taps_rank < 0 || out_buf.size() != pc::restore_point_bytes(m.spec, pos, taps)) {
        return false;
    }
    const std::vector<KvCopy> copies = plan_point_copies(m.spec, m.kv.layer_table(), session, pos);
    const std::size_t carry = section_bytes(copies, KvSection::carry);
    const std::size_t tail = section_bytes(copies, KvSection::tail);
    const std::size_t carry_at = m.swa_bytes, tail_at = carry_at + carry, taps_at = tail_at + tail;
    if (pos < m.spec.swa_positions) {
        const auto swa = m.capture_staging.span(0, m.swa_bytes);
        std::memset(swa.data(), 0, swa.size());
    }

    m.transfer_after_compute(0);
    m.read_rank0(copies, {0, 0, carry_at, tail_at});
    if (taps) {
        if (taps_rank != 0) {
            m.transfer_after_compute(taps_rank);
        }
        Stream& ts = m.devices[static_cast<std::size_t>(taps_rank)]->transfer_stream();
        copy_to_host(ts, *dspark_taps_dev, 0, m.capture_staging.span(taps_at, m.spec.dspark_tap_bytes), false);
    }
    m.sync_transfers();

    pc::CompactRestorePointView view;
    view.kv_format = m.spec.kv_format;
    view.position = pos;
    view.swa = m.capture_staging.span(0, m.swa_bytes);
    view.carry = m.capture_staging.span(carry_at, carry);
    view.engram = pc::EngramLookback{.next_pos = pos, .tail = engram_state.tail, .tail_len = engram_state.tail_len};
    if (taps) {
        view.dspark_taps = m.capture_staging.span(taps_at, m.spec.dspark_tap_bytes);
    }
    view.tail_rows = m.capture_staging.span(tail_at, tail);
    pc::encode_restore_point(m.spec, view, out_buf.span());
    return true;
}

bool KvIo::restore_block(int session, std::int64_t block_end, std::span<const std::byte> payload) {
    Impl& m = *impl_;
    const std::int64_t B = m.spec.block_tokens;
    if (!m.session_ok(session) || block_end < B || block_end % B != 0 ||
        block_end > m.kv.layer_table().context_length()) {
        return false;
    }
    const pc::BlockLayoutPlan plan = pc::plan_canonical_block(m.spec, block_end - B, block_end, 1);
    if (payload.size() != plan.total_bytes) {
        return false;
    }
    const std::vector<KvCopy> copies = plan_block_copies(m.spec, m.kv.layer_table(), session, block_end);
    std::memcpy(m.restore_staging.span(0, payload.size()).data(), payload.data(), payload.size());
    for (int r = 0; r < m.world_size(); ++r) {
        m.transfer_after_compute(r);
        m.write_rank(r, copies, {0, 0, 0, 0});
        m.compute_after_transfer(r);
    }
    m.sync_transfers();
    return true;
}

bool KvIo::restore_point(
    int session,
    std::int64_t pos,
    std::span<const std::byte> payload,
    engram::SessionHasherState& engram_out,
    Tensor* dspark_taps_dev_out) {
    Impl& m = *impl_;
    if (!m.session_ok(session) || pos < 1 || pos > m.kv.layer_table().context_length() ||
        payload.size() > m.restore_staging.size()) {
        return false;
    }
    const std::optional<pc::CompactRestorePointView> view = pc::decode_restore_point(m.spec, payload);
    const std::int32_t vocab = m.kv.layer_table().args().vocab_size;
    if (!view || view->position != pos || !valid_engram_lookback(view->engram, pos, vocab)) {
        return false;
    }
    const bool taps = dspark_taps_dev_out != nullptr && !view->dspark_taps.empty();
    const int taps_rank = taps ? m.rank_of(dspark_taps_dev_out->device()) : 0;
    if (taps && (taps_rank < 0 || dspark_taps_dev_out->byte_size() != view->dspark_taps.size())) {
        return false;
    }
    const std::vector<KvCopy> copies = plan_point_copies(m.spec, m.kv.layer_table(), session, pos);
    std::memcpy(m.restore_staging.span(0, payload.size()).data(), payload.data(), payload.size());
    const auto offset_of = [&](std::span<const std::byte> s) {
        return s.empty() ? std::size_t{0} : static_cast<std::size_t>(s.data() - payload.data());
    };
    const std::array<std::size_t, 4> base{0, offset_of(view->swa), offset_of(view->carry), offset_of(view->tail_rows)};

    for (int r = 0; r < m.world_size(); ++r) {
        m.transfer_after_compute(r);
        m.write_rank(r, copies, base);
        if (pos % 2 == 0) {  // no partner waits: every carry slot of the session resets to (0, -inf)
            Stream& ts = m.devices[static_cast<std::size_t>(r)]->transfer_stream();
            for (const pc::BlockSourceSpec& src : m.spec.sources) {
                if (src.ratio == 2) {
                    Tensor st = m.kv.compressor_state(r, src.layer);
                    for (int slot = 0; slot < models::deepseek::kCompressorCarrySlotsPerSession; ++slot) {
                        copy_to_device(
                            ts,
                            m.reset_slot.span(0, m.reset_slot.size()),
                            st,
                            static_cast<std::size_t>(
                                session * models::deepseek::kCompressorCarrySlotsPerSession + slot) *
                                m.spec.carry_bytes_per_source);
                    }
                }
            }
        }
        if (taps && r == taps_rank) {
            Stream& ts = m.devices[static_cast<std::size_t>(r)]->transfer_stream();
            copy_to_device(
                ts,
                m.restore_staging.span(offset_of(view->dspark_taps), view->dspark_taps.size()),
                *dspark_taps_dev_out,
                0);
        }
        m.compute_after_transfer(r);
    }
    m.sync_transfers();

    m.kv.on_restored(session, pos, true);
    engram_out = engram::SessionHasherState{};
    engram_out.next_pos = view->engram.next_pos;
    engram_out.tail = view->engram.tail;
    engram_out.tail_len = view->engram.tail_len;
    return true;
}

}  // namespace amiom::model
