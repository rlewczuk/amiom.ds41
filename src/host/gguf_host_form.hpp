// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>

#include "amiom/host/host_form.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/moe/moe_shape.hpp"

namespace amiom::host::detail {

// Canonical DeepSeek-V4.1 pre-silu clamped F32 SwiGLU:
//   silu(min(g, limit)) * clamp(u, -limit, limit)
// with a -inf / large-negative guard returning exact 0.0f instead of NaN.
[[nodiscard]] float clamped_swiglu_f32(float g, float u, float limit) noexcept;

[[nodiscard]] std::unique_ptr<HostForm> make_gguf_host_form(
    const GgufSet& source, const moe::MoeShape& shape, bool is_lossless_main);

// Creates a HostKernel directly for explicit per-layer (gate, up, down) quant types
// without writing a GGUF file (used by synthetic mixed-quant tests and benchmarks).
[[nodiscard]] std::unique_ptr<HostKernel> make_gguf_kernel(
    std::span<const std::array<gguf::Type, 3>> layer_types, const moe::MoeShape& shape, ThreadPool& pool, int max_rows);

[[nodiscard]] std::unique_ptr<HostKernel> make_uniform_gguf_kernel(
    gguf::Type type, const moe::MoeShape& shape, ThreadPool& pool, int max_rows);

[[nodiscard]] std::uint64_t gguf_uniform_scratch_bytes(gguf::Type type, const moe::MoeShape& shape, int max_rows);

}  // namespace amiom::host::detail
