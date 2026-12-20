// SPDX-License-Identifier: Apache-2.0

// Step-Thread residency tracker over model::ExpertSlotTable:
// tracks multi-rank EP4 slot occupancy, free slots, in-place victim reservations,
// in-flight promotions, and per-slot generation IDs.

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "amiom/model/weights.hpp"

namespace amiom::cache::detail {

class Residency {
public:
    explicit Residency(model::ExpertSlotTable& table);

    [[nodiscard]] int world_size() const noexcept { return table_.world_size; }
    [[nodiscard]] int num_layers() const noexcept { return table_.num_layers; }
    [[nodiscard]] int num_experts() const noexcept { return table_.num_experts; }

    [[nodiscard]] std::int32_t slot_count(int rank, int layer) const;
    [[nodiscard]] model::ExpertSlot slot(int layer, int expert) const;
    [[nodiscard]] bool hot(int layer, int expert) const { return slot(layer, expert).rank >= 0; }
    [[nodiscard]] bool promoting(int layer, int expert) const;
    void set_promoting(int layer, int expert, bool on);
    [[nodiscard]] std::uint64_t slot_generation(int rank, int layer, std::int32_t slot) const;

    // Takes the lowest free slot on (rank, layer); nullopt when none is free.
    [[nodiscard]] std::optional<std::int32_t> take_free(int rank, int layer);
    void take(int rank, int layer, std::int32_t slot);
    void release(int rank, int layer, std::int32_t slot);

    // Zero-spare in-place victim slot reservation (prevents concurrent overwrites of the same victim slot).
    [[nodiscard]] bool try_reserve_victim_slot(int rank, int layer, std::int32_t slot);
    void release_victim_slot(int rank, int layer, std::int32_t slot);
    [[nodiscard]] bool is_victim_slot_reserved(int rank, int layer, std::int32_t slot) const;

    // Step-Thread Commit updates to ExpertSlotTable + generation counter.
    std::uint64_t make_hot(int rank, int layer, int expert, std::int32_t slot);
    std::optional<model::ExpertSlot> evict(int layer, int expert);

private:
    struct RankLayerState {
        std::vector<std::uint8_t> free;             // 1 while slot is free
        std::vector<std::uint8_t> victim_reserved;  // 1 while slot is reserved for in-place overwrite
        std::vector<std::uint64_t> generations;     // incremented on every make_hot() overwrite
    };

    void check_rank_layer(int rank, int layer) const;
    void check_layer_expert(int layer, int expert) const;
    void check_slot(int rank, int layer, std::int32_t slot) const;
    [[nodiscard]] std::size_t expert_index(int layer, int expert) const noexcept;

    model::ExpertSlotTable& table_;
    std::vector<std::uint8_t> promoting_;          // [num_layers * num_experts]
    std::vector<std::vector<RankLayerState>> rl_;  // [world_size][num_layers]
};

}  // namespace amiom::cache::detail
