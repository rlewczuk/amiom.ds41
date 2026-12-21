// SPDX-License-Identifier: Apache-2.0

#include "amiom/cache/loaned_slot_pool.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "cache/loaned_slot_pool.hpp"

namespace amiom::cache {

namespace {

[[nodiscard]] std::size_t checked_mul(std::size_t a, std::size_t b) {
    if (a != 0u && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error("LoanedSlotPool: byte size multiplication overflow");
    }
    return a * b;
}

[[nodiscard]] std::size_t checked_add(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        throw std::overflow_error("LoanedSlotPool: byte size addition overflow");
    }
    return a + b;
}

[[nodiscard]] std::size_t align_up(std::size_t value, std::size_t alignment) {
    const std::size_t rem = value % alignment;
    if (rem == 0u) {
        return value;
    }
    return checked_add(value, alignment - rem);
}

[[nodiscard]] Shape prepend_dim(std::size_t dim0, const Shape& inner) {
    std::vector<std::size_t> dims;
    dims.reserve(inner.rank() + 1u);
    dims.push_back(dim0);
    for (std::size_t d : inner.dims()) {
        dims.push_back(d);
    }
    return Shape(std::move(dims));
}

}  // namespace

namespace detail {

LoanedLayout compute_loaned_layout(
    std::int32_t num_slots,
    const model::LayerExpertFormat& fmt,
    const std::array<Shape, 3>& per_expert_shapes,
    std::size_t alignment) {
    if (num_slots < 0) {
        throw std::invalid_argument("LoanedSlotPool: num_slots must be >= 0");
    }
    if (alignment == 0u || (alignment & (alignment - 1u)) != 0u) {
        throw std::invalid_argument("LoanedSlotPool: alignment must be a non-zero power of two");
    }

    LoanedLayout layout{};
    for (std::size_t m = 0; m < 3u; ++m) {
        const std::size_t slice = amiom::byte_size(fmt.matrix_dtypes[m], per_expert_shapes[m]);
        if (fmt.matrix_slice_bytes[m] != 0u && fmt.matrix_slice_bytes[m] != slice) {
            throw std::invalid_argument(
                "LoanedSlotPool: matrix_slice_bytes[" + std::to_string(m) + "] (" +
                std::to_string(fmt.matrix_slice_bytes[m]) + ") does not match dtype/shape byte size (" +
                std::to_string(slice) + ")");
        }
        layout.slice_bytes[m] = slice;
        layout.pool_shapes[m] = prepend_dim(static_cast<std::size_t>(num_slots), per_expert_shapes[m]);
    }

    if (num_slots == 0) {
        layout.total_bytes = 0;
        return layout;
    }

    std::size_t offset = 0;
    for (std::size_t m = 0; m < 3u; ++m) {
        const std::size_t mat_align = std::max(alignment, dtype_info(fmt.matrix_dtypes[m]).alignment);
        offset = align_up(offset, mat_align);
        layout.matrix_offsets[m] = offset;
        const std::size_t region = checked_mul(static_cast<std::size_t>(num_slots), layout.slice_bytes[m]);
        offset = checked_add(offset, region);
    }
    layout.total_bytes = align_up(offset, alignment);
    return layout;
}

}  // namespace detail

LoanedSlotPool::LoanedSlotPool(int world_size, int num_layers, int num_experts) :
    world_size_(world_size), num_layers_(num_layers), num_experts_(num_experts) {
    if (world_size != 1 && world_size != 2 && world_size != 4) {
        throw std::invalid_argument(
            "LoanedSlotPool: world_size must be 1, 2, or 4 (got " + std::to_string(world_size) + ")");
    }
    if (num_layers <= 0 || num_experts <= 0) {
        throw std::invalid_argument("LoanedSlotPool: num_layers and num_experts must be > 0");
    }
    pools_.resize(static_cast<std::size_t>(world_size));
    for (auto& rank_pools : pools_) {
        rank_pools.resize(static_cast<std::size_t>(num_layers));
    }
    map_.assign(static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(num_experts), Entry{});
}

std::size_t LoanedSlotPool::required_bytes(
    std::int32_t num_slots, const model::LayerExpertFormat& fmt, const std::array<Shape, 3>& per_expert_shapes) {
    return detail::compute_loaned_layout(num_slots, fmt, per_expert_shapes, kMatrixAlignment).total_bytes;
}

void LoanedSlotPool::attach(
    int rank,
    int layer,
    std::shared_ptr<DeviceBuffer> backing,
    std::size_t offset_bytes,
    std::int32_t num_slots,
    const model::LayerExpertFormat& fmt,
    const std::array<Shape, 3>& per_expert_shapes) {
    check_rank_layer(rank, layer);
    const detail::LoanedLayout layout =
        detail::compute_loaned_layout(num_slots, fmt, per_expert_shapes, kMatrixAlignment);
    if (num_slots == 0) {
        detach(rank, layer);
        return;
    }

    Tensor w1;
    Tensor w3;
    Tensor w2;
    if (backing != nullptr) {
        if ((offset_bytes % kMatrixAlignment) != 0u) {
            throw std::invalid_argument(
                "LoanedSlotPool::attach: offset_bytes (" + std::to_string(offset_bytes) + ") must be aligned to " +
                std::to_string(kMatrixAlignment) + " bytes");
        }
        if (offset_bytes > backing->size_bytes() || layout.total_bytes > backing->size_bytes() - offset_bytes) {
            throw std::invalid_argument(
                "LoanedSlotPool::attach: loaned range [" + std::to_string(offset_bytes) + ", +" +
                std::to_string(layout.total_bytes) + ") exceeds backing buffer size " +
                std::to_string(backing->size_bytes()));
        }
        w1 = Tensor(backing, offset_bytes + layout.matrix_offsets[0], layout.pool_shapes[0], fmt.matrix_dtypes[0]);
        w3 = Tensor(backing, offset_bytes + layout.matrix_offsets[1], layout.pool_shapes[1], fmt.matrix_dtypes[1]);
        w2 = Tensor(backing, offset_bytes + layout.matrix_offsets[2], layout.pool_shapes[2], fmt.matrix_dtypes[2]);
    }

    detach(rank, layer);

    RankLayer& rl = pools_[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer)];
    rl.backing = std::move(backing);
    rl.offset_bytes = offset_bytes;
    rl.num_slots = num_slots;
    rl.format = fmt;
    rl.format.matrix_slice_bytes = layout.slice_bytes;
    rl.per_expert_shapes = per_expert_shapes;
    rl.matrix_offsets = layout.matrix_offsets;
    rl.slice_bytes = layout.slice_bytes;
    rl.w1 = std::move(w1);
    rl.w3 = std::move(w3);
    rl.w2 = std::move(w2);
    rl.expert_ids.assign(static_cast<std::size_t>(num_slots), -1);
    rl.generations.assign(static_cast<std::size_t>(num_slots), 0);
}

void LoanedSlotPool::detach(int rank, int layer) {
    check_rank_layer(rank, layer);
    RankLayer& rl = pools_[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer)];
    for (std::int32_t expert : rl.expert_ids) {
        if (expert >= 0) {
            map_[map_index(layer, expert)] = Entry{};
        }
    }
    rl = RankLayer{};
}

void LoanedSlotPool::detach_all() {
    for (int r = 0; r < world_size_; ++r) {
        for (int l = 0; l < num_layers_; ++l) {
            detach(r, l);
        }
    }
}

std::uint64_t LoanedSlotPool::assign(int rank, int layer, std::int32_t slot, int expert) {
    check_rank_layer(rank, layer);
    check_layer_expert(layer, expert);
    RankLayer& rl = pools_[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer)];
    if (slot < 0 || slot >= rl.num_slots) {
        throw std::invalid_argument(
            "LoanedSlotPool::assign: slot " + std::to_string(slot) + " out of range [0, " +
            std::to_string(rl.num_slots) + ")");
    }

    const auto slot_idx = static_cast<std::size_t>(slot);
    if (rl.expert_ids[slot_idx] >= 0) {
        map_[map_index(layer, rl.expert_ids[slot_idx])] = Entry{};
        rl.expert_ids[slot_idx] = -1;
    }

    Entry& entry = map_[map_index(layer, expert)];
    if (entry.rank >= 0) {
        RankLayer& old_rl = pools_[static_cast<std::size_t>(entry.rank)][static_cast<std::size_t>(layer)];
        old_rl.expert_ids[static_cast<std::size_t>(entry.slot)] = -1;
    }

    const std::uint64_t gen = next_generation_++;
    rl.expert_ids[slot_idx] = expert;
    rl.generations[slot_idx] = gen;
    entry = Entry{static_cast<std::int8_t>(rank), slot};
    return gen;
}

bool LoanedSlotPool::evict(int layer, int expert) {
    check_layer_expert(layer, expert);
    Entry& entry = map_[map_index(layer, expert)];
    if (entry.rank < 0) {
        return false;
    }
    RankLayer& rl = pools_[static_cast<std::size_t>(entry.rank)][static_cast<std::size_t>(layer)];
    rl.expert_ids[static_cast<std::size_t>(entry.slot)] = -1;
    entry = Entry{};
    return true;
}

std::optional<LoanedSlot> LoanedSlotPool::lookup(int layer, int expert) const {
    check_layer_expert(layer, expert);
    const Entry entry = map_[map_index(layer, expert)];
    if (entry.rank < 0) {
        return std::nullopt;
    }
    const RankLayer& rl = pools_[static_cast<std::size_t>(entry.rank)][static_cast<std::size_t>(layer)];
    const auto slot_idx = static_cast<std::size_t>(entry.slot);
    LoanedSlot out{
        entry.rank,
        entry.slot,
        rl.generations[slot_idx],
        {},
        {},
        {},
    };
    if (rl.backing != nullptr) {
        out.w1 = rl.w1.view(slot_idx * rl.slice_bytes[0], rl.per_expert_shapes[0], rl.format.matrix_dtypes[0]);
        out.w3 = rl.w3.view(slot_idx * rl.slice_bytes[1], rl.per_expert_shapes[1], rl.format.matrix_dtypes[1]);
        out.w2 = rl.w2.view(slot_idx * rl.slice_bytes[2], rl.per_expert_shapes[2], rl.format.matrix_dtypes[2]);
    }
    return out;
}

std::optional<std::int32_t> LoanedSlotPool::lowest_free_slot(int rank, int layer) const {
    check_rank_layer(rank, layer);
    const RankLayer& rl = pools_[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer)];
    for (std::size_t i = 0; i < rl.expert_ids.size(); ++i) {
        if (rl.expert_ids[i] < 0) {
            return static_cast<std::int32_t>(i);
        }
    }
    return std::nullopt;
}

std::int32_t LoanedSlotPool::slot_count(int rank, int layer) const {
    check_rank_layer(rank, layer);
    return pools_[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer)].num_slots;
}

std::optional<LoanedPoolTensors> LoanedSlotPool::pool_tensors(int rank, int layer) const {
    check_rank_layer(rank, layer);
    const RankLayer& rl = pools_[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer)];
    if (!rl.backing) {
        return std::nullopt;
    }
    return LoanedPoolTensors{rl.w1, rl.w3, rl.w2};
}

void LoanedSlotPool::check_rank_layer(int rank, int layer) const {
    if (rank < 0 || rank >= world_size_ || layer < 0 || layer >= num_layers_) {
        throw std::invalid_argument(
            "LoanedSlotPool: (rank=" + std::to_string(rank) + ", layer=" + std::to_string(layer) + ") out of range");
    }
}

void LoanedSlotPool::check_layer_expert(int layer, int expert) const {
    if (layer < 0 || layer >= num_layers_ || expert < 0 || expert >= num_experts_) {
        throw std::invalid_argument(
            "LoanedSlotPool: (layer=" + std::to_string(layer) + ", expert=" + std::to_string(expert) +
            ") out of range");
    }
}

std::size_t LoanedSlotPool::map_index(int layer, int expert) const noexcept {
    return static_cast<std::size_t>(layer) * static_cast<std::size_t>(num_experts_) + static_cast<std::size_t>(expert);
}

}  // namespace amiom::cache
