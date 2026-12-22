// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "amiom/device.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/placement/policy.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::model {

struct ColdExpertDispatchArgs {
    int layer = 0;
    int active_rows = 0;                                          // live rows in [0, bucket_rows]
    int bucket_rows = 0;                                          // padded bucket rows R
    int top_k = 0;                                                // router top_k (6 in DS4.1)
    std::span<const std::int32_t> picks_host{};                   // host I32 [bucket_rows * top_k]
    std::span<const float> weights_host{};                        // host F32 [bucket_rows * top_k]
    const Tensor* ffn_x_device = nullptr;                         // rank-0 BF16 [bucket_rows, dim]
    std::span<std::span<std::int32_t>> local_hot_ids_host_out{};  // per-rank [bucket_rows * top_k] (-1 non-local/cold)
    Tensor* cold_out_rank0 = nullptr;                             // rank-0 BF16 [bucket_rows, dim] (zeroed if no cold)
    Stream* compute_stream_rank0 = nullptr;                       // rank-0 stream (null -> device.compute_stream())
    // Appended optional per-rank fields (default-initialized; existing designated initializers stay valid).
    std::span<const Tensor> ffn_x_per_rank{};  // per-rank BF16 [bucket_rows, dim] views
    std::span<Tensor> cold_out_per_rank{};     // per-rank BF16 [bucket_rows, dim] cold outputs
    placement::Phase phase = placement::Phase::decode;
    std::int32_t prompt_tokens = 0;  // prefill prompt reach (absolute end position of live rows); 0 for decode/unset
    bool deterministic_reduce = false;
};

class ColdExpertHook {
public:
    virtual ~ColdExpertHook() = default;
    virtual void dispatch(const ColdExpertDispatchArgs& args) = 0;
    // True when the hook writes every rank's cold_out_per_rank buffer; false keeps the rank-0-only contract.
    [[nodiscard]] virtual bool writes_per_rank_cold() const noexcept { return false; }
};

struct BaselineColdExpertConfig {
    int staging_slots = 4;        // preallocated GPU staging slots in [1, 8]
    std::size_t max_rows = 2048;  // preallocated row capacity for MoE scratch & staged picks
    float swiglu_limit = 10.0f;   // clamped SwiGLU limit
};

struct BaselineColdExpertStats {
    std::uint64_t dispatches = 0;
    std::uint64_t cold_expert_loads = 0;
    std::uint64_t cold_bytes_read = 0;
    std::size_t staging_vram_bytes = 0;
    std::size_t host_read_buf_bytes = 0;  // single reusable O_DIRECT AlignedBuffer (zero host RAM mirror)
};

// Strictly lossless on-demand Cold Expert executor:
//   - Remaps picks_host into per-rank local_hot_ids_host_out (-1 for non-local, Cold, or pad rows).
//   - Streams unique Cold Experts directly from GgufSet via DirectReader into a small preallocated
//     1..8-slot GPU staging buffer on rank 0 (zero host RAM mirror) and runs OP-MOE-MXFP4 / OP-MOE-GGML-QUANTS.
class BaselineColdExpertHook final : public ColdExpertHook {
public:
    BaselineColdExpertHook(
        const GgufSet* gguf,
        const ExpertSlotTable& expert_slots,
        const ModelArgs& args,
        Device* rank0_device,
        const BaselineColdExpertConfig& cfg = {});
    ~BaselineColdExpertHook() override;

    BaselineColdExpertHook(const BaselineColdExpertHook&) = delete;
    BaselineColdExpertHook& operator=(const BaselineColdExpertHook&) = delete;
    BaselineColdExpertHook(BaselineColdExpertHook&&) noexcept;
    BaselineColdExpertHook& operator=(BaselineColdExpertHook&&) noexcept;

    void dispatch(const ColdExpertDispatchArgs& args) override;

    [[nodiscard]] const BaselineColdExpertStats& stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace amiom::model
