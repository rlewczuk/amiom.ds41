// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

inline constexpr std::size_t kRopeHeadDim = 64u;

struct RopeTableConfig {
    std::size_t rope_dim = kRopeHeadDim;
    double base = 10000.0;
    std::size_t original_seq_len = 0u;  // 0 disables YaRN
    double factor = 1.0;
    double beta_fast = 32.0;
    double beta_slow = 1.0;

    [[nodiscard]] static constexpr RopeTableConfig window() noexcept {
        return RopeTableConfig{
            .rope_dim = kRopeHeadDim,
            .base = 10000.0,
            .original_seq_len = 0u,
            .factor = 1.0,
            .beta_fast = 32.0,
            .beta_slow = 1.0,
        };
    }

    [[nodiscard]] static constexpr RopeTableConfig compressed() noexcept {
        return RopeTableConfig{
            .rope_dim = kRopeHeadDim,
            .base = 160000.0,
            .original_seq_len = 65536u,
            .factor = 16.0,
            .beta_fast = 32.0,
            .beta_slow = 1.0,
        };
    }
};

[[nodiscard]] std::vector<float> build_rope_cos_sin_host(
    std::size_t start_pos, std::size_t end_pos, const RopeTableConfig& cfg);

// Fill a caller-owned [end_pos - start_pos, cfg.rope_dim] row-major table without heap allocation.
void fill_rope_cos_sin_host(
    std::size_t start_pos, std::size_t end_pos, const RopeTableConfig& cfg, std::span<float> out);

[[nodiscard]] Tensor build_rope_cos_sin(
    std::size_t max_pos, const RopeTableConfig& cfg, Device& device, Stream* stream = nullptr);

[[nodiscard]] Tensor rope(
    const Tensor& x, const Tensor& cos_sin, const Tensor& positions, bool inverse = false, Stream* stream = nullptr);

void rope(
    const Tensor& x,
    const Tensor& cos_sin,
    const Tensor& positions,
    Tensor& out,
    bool inverse = false,
    Stream* stream = nullptr);

}  // namespace amiom::ops
