// SPDX-License-Identifier: Apache-2.0

#include "engram/row_cache.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace amiom::engram {

namespace {

constexpr std::size_t kWays = 4;
constexpr std::size_t kCmsRows = 4;
constexpr std::size_t kMaxCmsBytes = 64ULL << 20;  // 64 MiB cap (16M counters × 4 rows; <0.8% of 8 GiB)
constexpr std::size_t kMinCmsTargetBytes = 256;

constexpr std::array<std::uint64_t, kCmsRows> kCmsSeeds{
    0x9e3779b97f4a7c15ULL,
    0xbf58476d1ce4e5b9ULL,
    0x94d049bb133111ebULL,
    0xd6e8feb86659fd93ULL,
};

std::uint64_t pack_key(std::uint8_t table_idx, std::uint32_t row_id) noexcept {
    return (static_cast<std::uint64_t>(table_idx) << 32) | static_cast<std::uint64_t>(row_id);
}

std::uint64_t mix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Lemire fast-range reduction: maps a 64-bit hash uniformly into [0, range) without division.
std::size_t fast_range(std::uint64_t hash, std::size_t range) noexcept {
    return static_cast<std::size_t>(
        (static_cast<unsigned __int128>(hash) * static_cast<unsigned __int128>(range)) >> 64);
}

std::size_t floor_pow2(std::size_t x) noexcept {
    if (x == 0) {
        return 0;
    }
    return std::bit_floor(x);
}

struct Slot {
    std::uint64_t last_use = 0;
    std::uint32_t row_id = 0;
    std::uint32_t pin_count = 0;
    std::uint32_t raw_len = 0;
    std::uint8_t table_idx = 0;
    std::uint8_t valid = 0;
};

}  // namespace

struct RowCache::State {
    std::size_t max_row_bytes = 0;
    std::size_t num_sets = 0;
    std::size_t cms_width = 0;
    std::size_t cms_mask = 0;
    std::size_t cms_reset_interval = 64;
    std::size_t cms_ops = 0;
    std::uint64_t clock = 0;

    std::vector<Slot> slots;
    std::vector<std::byte> payload;
    std::vector<std::uint8_t> cms;

    RowCacheStats stats{};
    mutable std::mutex mutex;

    std::uint8_t cms_estimate(std::uint64_t key) const noexcept {
        if (cms_width == 0) {
            return 0;
        }
        std::uint8_t min_val = 255;
        for (std::size_t r = 0; r < kCmsRows; ++r) {
            const std::size_t idx = r * cms_width + (static_cast<std::size_t>(mix64(key ^ kCmsSeeds[r])) & cms_mask);
            min_val = std::min(min_val, cms[idx]);
        }
        return min_val;
    }

    void cms_increment(std::uint64_t key) noexcept {
        if (cms_width == 0) {
            return;
        }
        for (std::size_t r = 0; r < kCmsRows; ++r) {
            const std::size_t idx = r * cms_width + (static_cast<std::size_t>(mix64(key ^ kCmsSeeds[r])) & cms_mask);
            if (cms[idx] < 255) {
                ++cms[idx];
            }
        }
        if (++cms_ops >= cms_reset_interval) {
            for (std::uint8_t& c : cms) {
                c >>= 1;
            }
            cms_ops = 0;
        }
    }
};

namespace detail {

RowCacheLayout compute_row_cache_layout(std::size_t budget_bytes, std::size_t max_row_bytes) {
    if (max_row_bytes == 0) {
        throw std::invalid_argument("RowCache: max_row_bytes must be > 0");
    }
    if (max_row_bytes > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument("RowCache: max_row_bytes exceeds uint32_t");
    }

    RowCacheLayout layout{};
    const std::size_t bytes_per_slot = sizeof(Slot) + max_row_bytes;
    const std::size_t bytes_per_set = kWays * bytes_per_slot;
    if (budget_bytes < bytes_per_set) {
        return layout;
    }

    const std::size_t max_cms_avail = budget_bytes - bytes_per_set;
    const std::size_t cms_target = std::min<std::size_t>(
        std::min<std::size_t>(std::max<std::size_t>(budget_bytes / 16, kMinCmsTargetBytes), kMaxCmsBytes),
        max_cms_avail);
    layout.cms_width = floor_pow2(cms_target / kCmsRows);
    const std::size_t cms_bytes = layout.cms_width * kCmsRows;

    const std::size_t remaining = budget_bytes - cms_bytes;
    layout.num_sets = remaining / bytes_per_set;
    layout.capacity_entries = layout.num_sets * kWays;
    const std::size_t cap_interval = (layout.capacity_entries > std::numeric_limits<std::size_t>::max() / 10)
                                         ? std::numeric_limits<std::size_t>::max()
                                         : std::max<std::size_t>(layout.capacity_entries * 10, 64);
    if (layout.cms_width > 0) {
        // Cap increments per cycle to <= 16 per bucket so 8-bit counters stay far below 255 before halving.
        const std::size_t width_cap = layout.cms_width * 16;
        layout.cms_reset_interval = std::max<std::size_t>(std::min(cap_interval, width_cap), 16);
    } else {
        layout.cms_reset_interval = 64;
    }
    layout.bytes_used = layout.capacity_entries * sizeof(Slot) + layout.capacity_entries * max_row_bytes + cms_bytes;
    return layout;
}

}  // namespace detail

RowCache::RowCache(std::size_t budget_bytes, std::size_t max_row_bytes) : state_(std::make_unique<State>()) {
    const detail::RowCacheLayout layout = detail::compute_row_cache_layout(budget_bytes, max_row_bytes);

    State& s = *state_;
    s.max_row_bytes = max_row_bytes;
    if (layout.num_sets == 0) {
        return;
    }

    s.cms_width = layout.cms_width;
    s.cms_mask = s.cms_width > 0 ? (s.cms_width - 1) : 0;
    s.num_sets = layout.num_sets;
    s.cms_reset_interval = layout.cms_reset_interval;

    s.slots.resize(layout.capacity_entries);
    s.payload.resize(layout.capacity_entries * max_row_bytes);
    s.cms.resize(layout.cms_width * kCmsRows, 0);

    s.stats.capacity_entries = layout.capacity_entries;
    s.stats.bytes_used = layout.bytes_used;
}

RowCache::~RowCache() = default;

bool RowCache::lookup_and_pin(
    std::uint8_t table_idx, std::uint32_t row_id, std::span<std::byte> out_raw, std::uint64_t& pin_handle) {
    pin_handle = 0;
    State& s = *state_;
    const std::lock_guard<std::mutex> lock(s.mutex);

    if (s.num_sets == 0) {
        ++s.stats.misses;
        return false;
    }

    const std::uint64_t key = pack_key(table_idx, row_id);
    const std::size_t set_idx = fast_range(mix64(key), s.num_sets);
    const std::size_t base = set_idx * kWays;

    for (std::size_t w = 0; w < kWays; ++w) {
        Slot& slot = s.slots[base + w];
        if (slot.valid != 0 && slot.table_idx == table_idx && slot.row_id == row_id) {
            if (out_raw.size() < slot.raw_len) {
                throw std::invalid_argument(
                    "RowCache::lookup_and_pin: output span size " + std::to_string(out_raw.size()) +
                    " is smaller than cached row size " + std::to_string(slot.raw_len));
            }
            const std::size_t slot_idx = base + w;
            if (slot.raw_len > 0) {
                std::memcpy(out_raw.data(), s.payload.data() + slot_idx * s.max_row_bytes, slot.raw_len);
            }
            ++slot.pin_count;
            slot.last_use = ++s.clock;
            s.cms_increment(key);
            ++s.stats.hits;
            pin_handle = static_cast<std::uint64_t>(slot_idx) + 1ULL;
            return true;
        }
    }

    ++s.stats.misses;
    return false;
}

void RowCache::unpin(std::uint64_t pin_handle) {
    State& s = *state_;
    const std::lock_guard<std::mutex> lock(s.mutex);
    if (pin_handle == 0 || pin_handle > s.slots.size()) {
        throw std::invalid_argument("RowCache::unpin: invalid pin handle " + std::to_string(pin_handle));
    }
    Slot& slot = s.slots[static_cast<std::size_t>(pin_handle - 1ULL)];
    if (slot.pin_count == 0) {
        throw std::logic_error("RowCache::unpin: slot is not pinned");
    }
    --slot.pin_count;
}

bool RowCache::insert(std::uint8_t table_idx, std::uint32_t row_id, std::span<const std::byte> raw) {
    State& s = *state_;
    if (raw.size() > s.max_row_bytes) {
        throw std::invalid_argument(
            "RowCache::insert: row size " + std::to_string(raw.size()) + " exceeds max_row_bytes " +
            std::to_string(s.max_row_bytes));
    }

    const std::lock_guard<std::mutex> lock(s.mutex);
    if (s.num_sets == 0) {
        ++s.stats.rejected_admissions;
        return false;
    }

    const std::uint64_t key = pack_key(table_idx, row_id);
    s.cms_increment(key);
    const std::uint8_t cand_freq = s.cms_estimate(key);

    const std::size_t set_idx = fast_range(mix64(key), s.num_sets);
    const std::size_t base = set_idx * kWays;

    std::size_t empty_way = kWays;
    std::size_t victim_way = kWays;
    std::uint8_t victim_freq = 255;
    std::uint64_t victim_last_use = std::numeric_limits<std::uint64_t>::max();

    for (std::size_t w = 0; w < kWays; ++w) {
        Slot& slot = s.slots[base + w];
        if (slot.valid == 0) {
            if (empty_way == kWays) {
                empty_way = w;
            }
            continue;
        }
        if (slot.table_idx == table_idx && slot.row_id == row_id) {
            slot.last_use = ++s.clock;
            if (slot.pin_count == 0) {
                slot.raw_len = static_cast<std::uint32_t>(raw.size());
                if (!raw.empty()) {
                    std::memcpy(s.payload.data() + (base + w) * s.max_row_bytes, raw.data(), raw.size());
                }
            }
            return true;
        }
        if (slot.pin_count == 0) {
            const std::uint8_t freq = s.cms_estimate(pack_key(slot.table_idx, slot.row_id));
            if (victim_way == kWays || freq < victim_freq || (freq == victim_freq && slot.last_use < victim_last_use)) {
                victim_way = w;
                victim_freq = freq;
                victim_last_use = slot.last_use;
            }
        }
    }

    if (empty_way < kWays) {
        const std::size_t slot_idx = base + empty_way;
        Slot& slot = s.slots[slot_idx];
        slot.table_idx = table_idx;
        slot.row_id = row_id;
        slot.raw_len = static_cast<std::uint32_t>(raw.size());
        slot.pin_count = 0;
        slot.last_use = ++s.clock;
        slot.valid = 1;
        if (!raw.empty()) {
            std::memcpy(s.payload.data() + slot_idx * s.max_row_bytes, raw.data(), raw.size());
        }
        ++s.stats.entries;
        ++s.stats.admissions;
        return true;
    }

    if (victim_way == kWays) {
        ++s.stats.rejected_admissions;
        return false;
    }

    // W-TinyLFU admission: admit when candidate frequency beats victim (or CMS disabled with width == 0).
    if (s.cms_width == 0 || cand_freq > victim_freq) {
        const std::size_t slot_idx = base + victim_way;
        Slot& slot = s.slots[slot_idx];
        slot.table_idx = table_idx;
        slot.row_id = row_id;
        slot.raw_len = static_cast<std::uint32_t>(raw.size());
        slot.pin_count = 0;
        slot.last_use = ++s.clock;
        slot.valid = 1;
        if (!raw.empty()) {
            std::memcpy(s.payload.data() + slot_idx * s.max_row_bytes, raw.data(), raw.size());
        }
        ++s.stats.evictions;
        ++s.stats.admissions;
        return true;
    }

    ++s.stats.rejected_admissions;
    return false;
}

RowCacheStats RowCache::stats() const {
    const std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->stats;
}

}  // namespace amiom::engram
