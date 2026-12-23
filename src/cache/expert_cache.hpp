// SPDX-License-Identifier: Apache-2.0

// DeviceSlotWriter: real HIP SlotWriter over ExpertSlotTable's permanent RankLayerPools
// using amiom::Device, amiom::Event (non-blocking Event::query()), copy_to_device, and slice copy_to_host.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "amiom/cache/expert_cache.hpp"
#include "amiom/device.hpp"
#include "amiom/event.hpp"
#include "amiom/model/weights.hpp"

namespace amiom::cache::detail {

class DeviceSlotWriter final : public SlotWriter {
public:
    DeviceSlotWriter(std::vector<Device*> devices, model::ExpertSlotTable& table, LoanedSlotPool* loaned_pool);

    void wait_free(int rank, int layer, std::int32_t slot) override;
    void write_h2d(
        int rank, int layer, int matrix, std::int32_t slot, std::size_t byte_offset, std::span<const std::byte> src)
        override;
    void read_d2h(
        int rank, int layer, int matrix, std::int32_t slot, std::size_t byte_offset, std::span<std::byte> dst) override;
    void record_ready(int rank, std::uint32_t id) override;

    [[nodiscard]] bool is_ready(int rank, std::uint32_t id) override;
    void record_free(int rank, int layer, std::int32_t slot) override;
    void wait_free_loaned(int rank, int layer, std::int32_t slot) override;
    void write_h2d_loaned(
        int rank, int layer, int matrix, std::int32_t slot, std::size_t byte_offset, std::span<const std::byte> src)
        override;
    void record_free_loaned(int rank, int layer, std::int32_t slot) override;
    void mark_compute_step_complete(int rank) override;
    void wait_ready_on_compute(int rank, std::uint32_t id) override;
    void wait_ready_on_compute_all(int rank) override;
    void drop_ready(int rank, std::uint32_t id) override;
    void finish() override;

private:
    struct RankState {
        explicit RankState(Device& dev) : compute_free_event(dev, /*enable_timing=*/false) {}

        std::mutex mu;
        Event compute_free_event;
        std::unordered_map<std::uint32_t, std::shared_ptr<Event>> ready_events;
        std::shared_ptr<Event> latest_ready_event;
    };

    void check_rank(int rank) const;
    void fence_transfer_behind_compute(int rank, std::string_view caller);
    [[nodiscard]] Tensor& matrix_tensor(int rank, int layer, int matrix);
    [[nodiscard]] const Tensor& matrix_tensor(int rank, int layer, int matrix) const;

    std::vector<Device*> devices_;
    model::ExpertSlotTable& table_;
    LoanedSlotPool* loaned_pool_ = nullptr;
    std::vector<std::unique_ptr<RankState>> ranks_;
};

}  // namespace amiom::cache::detail
