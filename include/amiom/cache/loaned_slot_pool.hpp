// SPDX-License-Identifier: Apache-2.0

// LoanedSlotPool: seam for dynamic vram_loan (VRAM-LOAN).
// Manages separate per-(rank, layer) [E_loan, ...] views carved from a loaned DeviceBuffer
// without modifying permanent RankLayerPool pointers or ExpertSlotTable entries.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "amiom/buffer.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"

namespace amiom::cache {

struct LoanedSlot {
    std::int8_t rank = -1;
    std::int32_t slot = -1;
    std::uint64_t generation = 0;
    Tensor w1;
    Tensor w3;
    Tensor w2;
};

struct LoanedPoolTensors {
    Tensor w1;
    Tensor w3;
    Tensor w2;
};

class LoanedSlotPool {
public:
    static constexpr std::size_t kMatrixAlignment = 256;

    LoanedSlotPool() = default;
    LoanedSlotPool(int world_size, int num_layers, int num_experts);

    [[nodiscard]] static std::size_t required_bytes(
        std::int32_t num_slots, const model::LayerExpertFormat& fmt, const std::array<Shape, 3>& per_expert_shapes);

    // Attaches loaned views carved from a separate DeviceBuffer without touching permanent RankLayerPool pointers.
    // backing == nullptr is permitted for host-only metadata testing.
    void attach(
        int rank,
        int layer,
        std::shared_ptr<DeviceBuffer> backing,
        std::size_t offset_bytes,
        std::int32_t num_slots,
        const model::LayerExpertFormat& fmt,
        const std::array<Shape, 3>& per_expert_shapes);

    void detach(int rank, int layer);
    void detach_all();

    std::uint64_t assign(int rank, int layer, std::int32_t slot, int expert);
    bool evict(int layer, int expert);

    [[nodiscard]] std::optional<LoanedSlot> lookup(int layer, int expert) const;
    [[nodiscard]] std::optional<std::int32_t> lowest_free_slot(int rank, int layer) const;
    [[nodiscard]] std::int32_t slot_count(int rank, int layer) const;
    [[nodiscard]] std::optional<LoanedPoolTensors> pool_tensors(int rank, int layer) const;

    [[nodiscard]] int world_size() const noexcept { return world_size_; }
    [[nodiscard]] int num_layers() const noexcept { return num_layers_; }
    [[nodiscard]] int num_experts() const noexcept { return num_experts_; }

private:
    struct RankLayer {
        std::shared_ptr<DeviceBuffer> backing;
        std::size_t offset_bytes = 0;
        std::int32_t num_slots = 0;
        model::LayerExpertFormat format{};
        std::array<Shape, 3> per_expert_shapes{};
        std::array<std::size_t, 3> matrix_offsets{0, 0, 0};
        std::array<std::size_t, 3> slice_bytes{0, 0, 0};
        Tensor w1;
        Tensor w3;
        Tensor w2;
        std::vector<std::int32_t> expert_ids;
        std::vector<std::uint64_t> generations;
    };

    struct Entry {
        std::int8_t rank = -1;
        std::int32_t slot = -1;
    };

    void check_rank_layer(int rank, int layer) const;
    void check_layer_expert(int layer, int expert) const;
    [[nodiscard]] std::size_t map_index(int layer, int expert) const noexcept;

    int world_size_ = 0;
    int num_layers_ = 0;
    int num_experts_ = 0;
    std::uint64_t next_generation_ = 1;
    std::vector<std::vector<RankLayer>> pools_;  // [world_size][num_layers]
    std::vector<Entry> map_;                     // [num_layers * num_experts]
};

}  // namespace amiom::cache
