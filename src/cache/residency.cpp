// SPDX-License-Identifier: Apache-2.0

#include "cache/residency.hpp"

#include <chrono>
#include <stdexcept>
#include <string>

#include "amiom/cache/expert_cache.hpp"

namespace amiom::cache {

void PromotionPacingGate::begin_active_fetch() noexcept { active_.fetch_add(1u, std::memory_order_acq_rel); }

void PromotionPacingGate::end_active_fetch() {
    const std::uint32_t prev = active_.fetch_sub(1u, std::memory_order_acq_rel);
    if (prev == 0u) {
        active_.fetch_add(1u, std::memory_order_relaxed);
        throw std::logic_error("PromotionPacingGate: end_active_fetch() without matching begin_active_fetch()");
    }
    if (prev == 1u) {
        const std::lock_guard lock(mu_);
        cv_.notify_all();
    }
}

bool PromotionPacingGate::is_active_fetch_pending() const noexcept {
    return active_.load(std::memory_order_acquire) != 0u;
}

void PromotionPacingGate::wait_until_clear(const std::atomic<bool>& stop) {
    if (!is_active_fetch_pending() || stop.load(std::memory_order_acquire)) {
        return;
    }
    std::unique_lock lock(mu_);
    while (active_.load(std::memory_order_acquire) != 0u && !stop.load(std::memory_order_acquire)) {
        cv_.wait_for(lock, std::chrono::microseconds(250));
    }
}

void PromotionPacingGate::notify_all() noexcept {
    const std::lock_guard lock(mu_);
    cv_.notify_all();
}

namespace detail {

Residency::Residency(model::ExpertSlotTable& table) : table_(table) {
    if (table_.world_size != 1 && table_.world_size != 2 && table_.world_size != 4) {
        throw std::invalid_argument(
            "ExpertCache: world_size must be 1, 2, or 4 (got " + std::to_string(table_.world_size) + ")");
    }
    if (table_.num_layers <= 0 || table_.num_experts <= 0) {
        throw std::invalid_argument("ExpertCache: num_layers and num_experts must be > 0");
    }
    const std::size_t total_experts =
        static_cast<std::size_t>(table_.num_layers) * static_cast<std::size_t>(table_.num_experts);
    if (table_.map.size() != total_experts) {
        throw std::invalid_argument("ExpertCache: ExpertSlotTable::map size mismatch");
    }
    if (table_.layer_formats.size() != static_cast<std::size_t>(table_.num_layers)) {
        throw std::invalid_argument("ExpertCache: ExpertSlotTable::layer_formats size mismatch");
    }
    if (table_.pools.size() != static_cast<std::size_t>(table_.world_size)) {
        throw std::invalid_argument("ExpertCache: ExpertSlotTable::pools rank count mismatch");
    }

    promoting_.assign(total_experts, 0);
    rl_.resize(static_cast<std::size_t>(table_.world_size));
    for (int r = 0; r < table_.world_size; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        if (table_.pools[ru].size() != static_cast<std::size_t>(table_.num_layers)) {
            throw std::invalid_argument("ExpertCache: ExpertSlotTable::pools layer count mismatch");
        }
        rl_[ru].resize(static_cast<std::size_t>(table_.num_layers));
        for (int l = 0; l < table_.num_layers; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            const auto& pool = table_.pools[ru][lu];
            const std::size_t count = pool.expert_ids.size();
            RankLayerState& st = rl_[ru][lu];
            st.free.assign(count, 1);
            st.victim_reserved.assign(count, 0);
            st.generations.assign(count, 0);
            for (std::size_t s = 0; s < count; ++s) {
                const std::int32_t expert = pool.expert_ids[s];
                if (expert < 0) {
                    continue;
                }
                if (expert >= table_.num_experts) {
                    throw std::invalid_argument("ExpertCache: ExpertSlotTable expert_ids entry out of range");
                }
                const model::ExpertSlot mapped = table_.map[expert_index(l, expert)];
                if (mapped.rank != r || mapped.slot != static_cast<std::int32_t>(s)) {
                    throw std::invalid_argument(
                        "ExpertCache: ExpertSlotTable map/expert_ids mismatch for layer " + std::to_string(l) +
                        " expert " + std::to_string(expert));
                }
                st.free[s] = 0;
                st.generations[s] = 1;
            }
        }
    }

    // Verify no map entry points to a missing or mismatched pool slot.
    for (int l = 0; l < table_.num_layers; ++l) {
        for (int e = 0; e < table_.num_experts; ++e) {
            const model::ExpertSlot mapped = table_.map[expert_index(l, e)];
            if (mapped.rank < 0) {
                continue;
            }
            if (mapped.rank >= table_.world_size || mapped.slot < 0) {
                throw std::invalid_argument("ExpertCache: ExpertSlotTable::map entry out of range");
            }
            const auto& ids =
                table_.pools[static_cast<std::size_t>(mapped.rank)][static_cast<std::size_t>(l)].expert_ids;
            if (static_cast<std::size_t>(mapped.slot) >= ids.size() ||
                ids[static_cast<std::size_t>(mapped.slot)] != e) {
                throw std::invalid_argument(
                    "ExpertCache: ExpertSlotTable::map entry disagrees with pool expert_ids for layer " +
                    std::to_string(l) + " expert " + std::to_string(e));
            }
        }
    }
}

std::int32_t Residency::slot_count(int rank, int layer) const {
    check_rank_layer(rank, layer);
    return static_cast<std::int32_t>(rl_[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer)].free.size());
}

model::ExpertSlot Residency::slot(int layer, int expert) const {
    check_layer_expert(layer, expert);
    return table_.map[expert_index(layer, expert)];
}

bool Residency::promoting(int layer, int expert) const {
    check_layer_expert(layer, expert);
    return promoting_[expert_index(layer, expert)] != 0u;
}

void Residency::set_promoting(int layer, int expert, bool on) {
    check_layer_expert(layer, expert);
    promoting_[expert_index(layer, expert)] = on ? 1u : 0u;
}

std::uint64_t Residency::slot_generation(int rank, int layer, std::int32_t slot) const {
    check_slot(rank, layer, slot);
    return rl_[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer)]
        .generations[static_cast<std::size_t>(slot)];
}

std::optional<std::int32_t> Residency::take_free(int rank, int layer) {
    check_rank_layer(rank, layer);
    auto& free = rl_[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer)].free;
    for (std::size_t s = 0; s < free.size(); ++s) {
        if (free[s] != 0u) {
            free[s] = 0;
            return static_cast<std::int32_t>(s);
        }
    }
    return std::nullopt;
}

void Residency::take(int rank, int layer, std::int32_t slot) {
    check_slot(rank, layer, slot);
    auto& free = rl_[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer)].free;
    if (free[static_cast<std::size_t>(slot)] == 0u) {
        throw std::logic_error(
            "ExpertCache: rank " + std::to_string(rank) + " layer " + std::to_string(layer) + " slot " +
            std::to_string(slot) + " is not free");
    }
    free[static_cast<std::size_t>(slot)] = 0;
}

void Residency::release(int rank, int layer, std::int32_t slot) {
    check_slot(rank, layer, slot);
    rl_[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer)].free[static_cast<std::size_t>(slot)] = 1;
}

bool Residency::try_reserve_victim_slot(int rank, int layer, std::int32_t slot) {
    check_slot(rank, layer, slot);
    auto& st = rl_[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer)];
    const auto su = static_cast<std::size_t>(slot);
    if (st.free[su] != 0u || st.victim_reserved[su] != 0u) {
        return false;
    }
    st.victim_reserved[su] = 1;
    return true;
}

void Residency::release_victim_slot(int rank, int layer, std::int32_t slot) {
    check_slot(rank, layer, slot);
    rl_[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer)]
        .victim_reserved[static_cast<std::size_t>(slot)] = 0;
}

bool Residency::is_victim_slot_reserved(int rank, int layer, std::int32_t slot) const {
    check_slot(rank, layer, slot);
    return rl_[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer)]
               .victim_reserved[static_cast<std::size_t>(slot)] != 0u;
}

std::uint64_t Residency::make_hot(int rank, int layer, int expert, std::int32_t slot) {
    check_slot(rank, layer, slot);
    check_layer_expert(layer, expert);
    const auto ru = static_cast<std::size_t>(rank);
    const auto lu = static_cast<std::size_t>(layer);
    const auto su = static_cast<std::size_t>(slot);

    table_.map[expert_index(layer, expert)] = model::ExpertSlot{static_cast<std::int8_t>(rank), slot};
    table_.pools[ru][lu].expert_ids[su] = static_cast<std::int32_t>(expert);

    RankLayerState& st = rl_[ru][lu];
    st.free[su] = 0;
    st.victim_reserved[su] = 0;
    return ++st.generations[su];
}

std::optional<model::ExpertSlot> Residency::evict(int layer, int expert) {
    check_layer_expert(layer, expert);
    model::ExpertSlot& mapped = table_.map[expert_index(layer, expert)];
    if (mapped.rank < 0) {
        return std::nullopt;
    }
    const model::ExpertSlot freed = mapped;
    const auto ru = static_cast<std::size_t>(static_cast<unsigned char>(freed.rank));
    const auto lu = static_cast<std::size_t>(layer);
    const auto su = static_cast<std::size_t>(freed.slot);
    mapped = model::ExpertSlot{-1, -1};
    table_.pools[ru][lu].expert_ids[su] = -1;
    RankLayerState& st = rl_[ru][lu];
    st.free[su] = 1;
    st.victim_reserved[su] = 0;
    return freed;
}

void Residency::check_rank_layer(int rank, int layer) const {
    if (rank < 0 || rank >= table_.world_size || layer < 0 || layer >= table_.num_layers) {
        throw std::invalid_argument(
            "ExpertCache: (rank=" + std::to_string(rank) + ", layer=" + std::to_string(layer) + ") out of range");
    }
}

void Residency::check_layer_expert(int layer, int expert) const {
    if (layer < 0 || layer >= table_.num_layers || expert < 0 || expert >= table_.num_experts) {
        throw std::invalid_argument(
            "ExpertCache: (layer=" + std::to_string(layer) + ", expert=" + std::to_string(expert) + ") out of range");
    }
}

void Residency::check_slot(int rank, int layer, std::int32_t slot) const {
    check_rank_layer(rank, layer);
    const auto count =
        static_cast<std::int32_t>(rl_[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer)].free.size());
    if (slot < 0 || slot >= count) {
        throw std::invalid_argument(
            "ExpertCache: slot " + std::to_string(slot) + " out of range [0, " + std::to_string(count) + ")");
    }
}

std::size_t Residency::expert_index(int layer, int expert) const noexcept {
    return static_cast<std::size_t>(layer) * static_cast<std::size_t>(table_.num_experts) +
           static_cast<std::size_t>(expert);
}

}  // namespace detail

}  // namespace amiom::cache
