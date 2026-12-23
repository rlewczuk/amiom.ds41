// SPDX-License-Identifier: Apache-2.0

// Pure-host, HIP-free GGUF- and config-derived VRAM estimator invoked at DeviceBackend Step 2 before opening GPUs.
// Grounded in measured 4x R9700 (32,624 MiB physical/card) allocations.

#pragma once

#include <cstddef>
#include <cstdint>

#include "amiom/engine/dspark_gating.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/model/model_args.hpp"
#include "engine/memory_ledger.hpp"

namespace amiom::engine {

inline constexpr std::uint64_t kR9700PhysicalVramBytes = 32'624ULL << 20;  // 34,208,743,424 B
// 232 MiB HIP baseline context + 128 MiB allocator granularity + 1,024 MiB free VRAM headroom.
inline constexpr std::uint64_t kVramRuntimePerCardBytes = 1'384ULL << 20;

// Pure-host equivalents of ops::moe_mxfp4_workspace_bytes and ops::moe_ggml_workspace_bytes.
[[nodiscard]] std::uint64_t estimate_moe_mxfp4_workspace_bytes(
    std::size_t max_tokens, std::size_t top_k, std::size_t dim, std::size_t inter_dim, std::size_t num_experts);

[[nodiscard]] std::uint64_t estimate_moe_ggml_workspace_bytes(
    std::size_t max_tokens,
    std::size_t top_k,
    std::size_t dim,
    std::size_t inter_dim,
    std::size_t num_experts,
    bool fused_gate_up = true);

// Total active KV VRAM across all `cards` (4x replicated under TP4), matching plan_kv_cache_layout().
[[nodiscard]] std::uint64_t estimate_active_kv_vram_bytes(
    const models::deepseek::ModelArgs& args,
    std::uint32_t cards,
    int total_kv_sets,
    std::int64_t context_length,
    int chunk_tokens,
    bool compact_kv = true);

// Total dense/shared weight + Backbone (RoPE + comp_f32) + EngramStreamer staging VRAM across all `cards`.
[[nodiscard]] std::uint64_t estimate_dense_shared_vram_bytes(
    const GgufSet& main_gguf,
    const models::deepseek::ModelArgs& args,
    std::uint32_t cards,
    std::int64_t context_length,
    int chunk_tokens,
    bool enable_fp8_repack = true);

// Total DSpark drafter VRAM across all `cards` (worst-case rank 0 x cards; 0 when Off or embedded mtp.* absent).
[[nodiscard]] std::uint64_t estimate_drafter_vram_bytes(
    const DsparkGatingConfig& dspark_cfg,
    const GgufSet& main_gguf,
    const gguf::Reader* standalone_reader,
    const models::deepseek::ModelArgs& args,
    std::uint32_t cards,
    int total_kv_sets,
    bool compact_kv,
    int decode_max_rows,
    bool enable_fp8_repack = true);

// Per-card GraphRunner (decode + prefill StepBuffers + uncached P2P AR) + HybridColdExpertHook + MultiSessionRunner.
[[nodiscard]] std::uint64_t estimate_graphs_per_card_bytes(
    const models::deepseek::ModelArgs& args,
    std::uint32_t cards,
    std::int64_t context_length,
    int total_kv_sets,
    int chunk_tokens,
    int decode_max_rows,
    bool has_non_mxfp4_experts,
    std::uint64_t max_expert_slot_bytes,
    bool drafter_on,
    std::size_t engram_in_dim = 0);

struct VramEstimateInputs {
    const GgufSet& main_gguf;
    const gguf::Reader* standalone_drafter = nullptr;
    const models::deepseek::ModelArgs& args;
    const DsparkGatingConfig& dspark_cfg;
    std::uint32_t cards = 4;
    int total_kv_sets = 1;
    std::int64_t context_length = 131'072;
    int chunk_tokens = 2'048;
    int decode_max_rows = 48;
    bool compact_kv = true;
    bool enable_fp8_repack = true;
    bool has_non_mxfp4_experts = false;
    std::uint64_t max_expert_slot_bytes = 0;
};

[[nodiscard]] VramModel estimate_vram_model(const VramEstimateInputs& in);

}  // namespace amiom::engine
