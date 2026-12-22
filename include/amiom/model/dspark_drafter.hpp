// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/dspark_ring.hpp"
#include "amiom/model/dspark_weights.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/tensor.hpp"

namespace amiom::model {

struct DsparkDraftConfig {
    std::vector<std::int32_t> batch_buckets = {1, 2, 4, 8, 16};  // sessions/step; 5 rows per session
    bool enable_graphs = true;
    bool poison_pad_rows = false;
    float confidence_temperature = 1.0f;
};

struct DsparkDraftResult {
    static constexpr int kBlockSize = 5;
    std::array<std::int32_t, kBlockSize> tokens{};  // drafted tokens draft_0..draft_4
    std::array<float, kBlockSize> conf_logits{};    // raw pre-output_norm confidence logits
    std::array<float, kBlockSize> top2_margins{};   // post-Markov (top1 - top2) margins (F32)
};

struct DsparkDraftRequest {
    int session_id = 0;
    std::int32_t anchor_token = 0;
    std::int64_t anchor_pos = 0;  // draft positions [anchor_pos, anchor_pos + 4]
};

struct DsparkDebugTapHook {
    using Fn = std::function<void(std::string_view point, const Tensor& t)>;
    Fn on_point;
};

class DsparkDrafter {
public:
    DsparkDrafter(
        const DsparkWeights& weights,
        const TokenEmbedding& embed,
        Backbone& backbone,
        std::vector<Device*> devices,
        const DsparkDraftConfig& cfg = {});
    ~DsparkDrafter();

    DsparkDrafter(const DsparkDrafter&) = delete;
    DsparkDrafter& operator=(const DsparkDrafter&) = delete;
    DsparkDrafter(DsparkDrafter&&) noexcept;
    DsparkDrafter& operator=(DsparkDrafter&&) noexcept;

    void draft_batch(
        DsparkRingPool& rings,
        BackboneStepBuffers& backbone_bufs,
        std::span<const DsparkDraftRequest> requests,
        std::span<DsparkDraftResult> results_out,
        const DsparkDebugTapHook* debug = nullptr);

    [[nodiscard]] DsparkDraftResult draft_block(
        DsparkRingPool& rings,
        BackboneStepBuffers& backbone_bufs,
        const DsparkDraftRequest& req,
        const DsparkDebugTapHook* debug = nullptr);

    [[nodiscard]] std::size_t workspace_bytes(int rank) const;
    [[nodiscard]] int world_size() const;
    [[nodiscard]] const DsparkDraftConfig& config() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace amiom::model
