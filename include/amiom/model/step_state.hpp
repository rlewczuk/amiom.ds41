// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "amiom/model/kv_cache.hpp"
#include "amiom/model/layer_table.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/ops/p2p_ar.hpp"
#include "amiom/tensor.hpp"

namespace amiom::model {

struct TapCaptureConfig {
    Tensor* l37_39_taps = nullptr;    // optional rank-0 BF16 [R_tap, 3 * dim]
    std::uint32_t tap_start_row = 0;  // first row in [0, bucket_rows) to capture
    std::uint32_t tap_row_count = 0;  // <= R_tap (128-row tail for PSK-DS)
    std::uint32_t tap_dst_row = 0;    // destination row offset inside l37_39_taps
};

using DebugTapFn = std::function<void(int layer, std::string_view point, const Tensor& t)>;
using DebugTapMutFn = std::function<void(int layer, std::string_view point, Tensor& t)>;

struct DebugTapHook {
    DebugTapFn on_point{};         // read-only observer (rank 0)
    DebugTapMutFn on_point_mut{};  // optional mutator for GOLDEN-GATE PerLayer/Forced injection

    [[nodiscard]] bool active() const noexcept {
        return static_cast<bool>(on_point) || static_cast<bool>(on_point_mut);
    }
};

struct StepInputs {
    std::uint64_t step_id = 0;
    int bucket_rows = 0;                          // padded execution rows R (>= active_rows; 0 -> active_rows)
    std::span<const std::int32_t> token_ids{};    // [active_rows] token IDs
    std::span<const std::int32_t> session_ids{};  // optional [active_rows] (empty -> all session 0)
    std::span<const std::int64_t> positions{};    // optional [active_rows] (empty -> start_pos + i)
    std::int64_t start_pos = 0;                   // used when positions is empty
    bool update_kv_reach = false;                 // if true, calls KvCache::on_step_fed after step
    bool skipped_for_ced = false;                 // forwarded to KvCache::on_step_fed
    std::int32_t prompt_tokens = 0;               // prefill prompt reach (end position of live rows); 0 = unset/decode
};

struct HeadOutputs {
    std::uint32_t logit_start_row = 0;                     // first row in [0, active_rows) to project
    std::uint32_t logit_row_count = 0;                     // rows to project (0 -> skip LM head projection)
    std::vector<std::int32_t>* argmax_ids_host = nullptr;  // optional [logit_row_count] global token IDs
    Tensor* logits_rank0 = nullptr;                        // optional rank-0 [logit_row_count, vocab_size] BF16
    bool compute_argmax = true;
};

struct BackboneStepConfig {
    std::size_t max_rows = 64;                      // maximum bucket_rows supported by preallocated buffers
    std::size_t max_logit_rows = 64;                // maximum rows projected by LM head per step
    std::size_t indexer_tile_rows = 16;             // query tile size for tiled indexer_score (zero [M, 32, T])
    std::size_t decode_ar_max_bytes = 65536;        // 64 KiB low-latency decode P2pArContext
    std::size_t prefill_ar_max_bytes = 4ULL << 20;  // 4 MiB prefill P2pArContext
    ops::P2pTransport p2p_transport = ops::P2pTransport::Auto;
};

// Preallocated per-rank activations, MoE/attention workspaces, step metadata, and P2pArContexts.
// Enables zero device allocations inside run_layer_segment_a, run_layer_segment_b, and run_head_segment.
struct BackboneStepBuffers {
    struct State;
    std::unique_ptr<State> state;

    BackboneStepBuffers();
    ~BackboneStepBuffers();
    BackboneStepBuffers(const BackboneStepBuffers&) = delete;
    BackboneStepBuffers& operator=(const BackboneStepBuffers&) = delete;
    BackboneStepBuffers(BackboneStepBuffers&&) noexcept;
    BackboneStepBuffers& operator=(BackboneStepBuffers&&) noexcept;

    [[nodiscard]] static BackboneStepBuffers allocate(
        const BackboneWeights& weights, const LayerTable& layer_table, const BackboneStepConfig& cfg = {});

    [[nodiscard]] static BackboneStepBuffers allocate(
        const BackboneWeights& weights, const KvCache& kv_cache, const BackboneStepConfig& cfg = {});

    [[nodiscard]] int world_size() const noexcept;
    [[nodiscard]] std::size_t max_rows() const noexcept;
    [[nodiscard]] std::size_t max_logit_rows() const noexcept;
    [[nodiscard]] std::size_t indexer_tile_rows() const noexcept;
    [[nodiscard]] int active_rows() const noexcept;
    [[nodiscard]] int bucket_rows() const noexcept;
    [[nodiscard]] const LayerTable& layer_table() const;
    [[nodiscard]] std::size_t total_vram_bytes(int rank) const;
    [[nodiscard]] std::optional<ops::P2pTransport> active_p2p_transport() const noexcept;

    // Rank-level tensor views for CED-PREFILL / GRAPH-RUNNER / GOLDEN-GATE inspection:
    [[nodiscard]] Tensor streams_device(int rank) const;
    [[nodiscard]] Tensor final_norm_device(int rank) const;
};

}  // namespace amiom::model
