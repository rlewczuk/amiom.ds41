// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "amiom/loader/gguf.hpp"
#include "amiom/model/weights.hpp"

namespace amiom::model::detail {

struct Tp4Geometry {
    int world_size = 1;
    std::size_t dim = 0;
    std::size_t n_heads_local = 0;
    std::size_t wq_b_rows_local = 0;
    std::size_t attn_sink_local = 0;
    std::size_t o_groups_local = 0;
    std::size_t wo_a_group_in = 0;
    std::size_t o_lora_rank = 0;
    std::size_t wo_b_k_local = 0;
    std::size_t shared_inter_local = 0;
    std::size_t vocab_local = 0;
};

void validate_weight_load_config(std::span<Device* const> devices, const WeightLoadConfig& cfg);

[[nodiscard]] Tp4Geometry compute_tp4_geometry(const ModelArgs& args, int world_size);

[[nodiscard]] ExpertSlotTable plan_expert_slots(
    int num_layers,
    int num_experts,
    int world_size,
    std::span<const LayerExpertFormat> layer_formats,
    std::span<const std::size_t> rank_budgets);

[[nodiscard]] std::size_t gguf_row_bytes(gguf::Type type, std::size_t cols);

void decode_rows_to_bf16(
    gguf::Type type,
    std::span<const std::byte> src,
    std::size_t rows,
    std::size_t cols,
    std::span<std::uint16_t> dst_bf16);

void decode_rows_to_f32(
    gguf::Type type, std::span<const std::byte> src, std::size_t rows, std::size_t cols, std::span<float> dst_f32);

[[nodiscard]] std::vector<std::byte> slice_row_parallel_bytes(
    gguf::Type type,
    std::span<const std::byte> full_src,
    std::size_t n_rows,
    std::size_t k_full,
    std::size_t k_offset,
    std::size_t k_local);

}  // namespace amiom::model::detail
