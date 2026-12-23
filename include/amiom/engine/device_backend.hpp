// SPDX-License-Identifier: Apache-2.0

// Production AMD RDNA4 (4x R9700 / 1-GPU fixture) DeviceBackend implementing amiom::engine::Backend.
// Lives in amiom_engine_device so amiom_engine and pure-host tests remain strictly HIP-free.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "amiom/engine/backend.hpp"
#include "amiom/engine/config.hpp"

namespace amiom::engine {

class DeviceBackend final : public Backend {
public:
    DeviceBackend(const Config& config, Notices& notices);
    ~DeviceBackend() override;

    DeviceBackend(const DeviceBackend&) = delete;
    DeviceBackend& operator=(const DeviceBackend&) = delete;

    ModelInfo info() const override;
    const Codec& codec() const override;
    void load_initial_experts(bool wait) override;
    using Backend::prefill;
    using Backend::reset;
    using Backend::sample;
    using Backend::window;
    void reset(std::int32_t session) override;
    std::int64_t position(std::int32_t session) const override;
    void prefill(std::int32_t session, std::span<const std::int32_t> ids, std::size_t full_from) override;
    void end_prompt(std::int32_t session, bool completed, std::int64_t prompt_tokens) override;
    void window(std::span<const Part> parts) override;
    void sample(std::span<const SampleRow> rows, std::span<std::int32_t> out) override;
    Counters counters() const override;
    Picks session_picks(std::int32_t session) const override;
    bool save_profile() override;
    reader::Reader* reader() override;

    const models::deepseek::Format1Policy* kv_policy() const override;
    std::int64_t point_reach(std::int32_t session) const override;
    void read_rows(std::int32_t session, std::int64_t first, std::int64_t end, std::span<std::byte> out) override;
    void write_rows(std::int32_t session, std::int64_t first, std::int64_t end, std::span<const std::byte> in) override;
    void read_point(std::int32_t session, std::int64_t R, std::span<std::byte> out) override;
    void restore(
        std::int32_t session,
        std::int64_t R,
        std::span<const std::int32_t> tail,
        std::span<const std::byte> point) override;

    // Inspection helpers for device/model tests.
    [[nodiscard]] std::size_t device_count() const noexcept;
    [[nodiscard]] std::size_t allocated_vram_bytes(std::size_t rank) const;
    [[nodiscard]] std::size_t total_allocated_vram_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace amiom::engine
