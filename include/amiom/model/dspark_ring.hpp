// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "amiom/model/dspark_weights.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::model {

enum class DsparkKvMode : std::uint8_t { CompactFp8, Bf16Debug };

struct DsparkRingConfig {
    int world_size = 4;
    int max_sessions = 16;
    int window_size = 128;
    int block_size = 5;
    DsparkKvMode mode = DsparkKvMode::CompactFp8;
};

struct DsparkSessionCursor {
    std::int64_t committed_pos = 0;
    std::int32_t valid_len = 0;
};

struct DsparkContextUpdate {
    int session_id = 0;
    std::int64_t start_pos = 0;
    std::int32_t tap_row_offset = 0;
    std::int32_t row_count = 0;
};

namespace detail {
struct DsparkRingScratchAccess;
}

struct DsparkRingScratch {
    struct Impl;

    DsparkRingScratch();
    ~DsparkRingScratch();
    DsparkRingScratch(DsparkRingScratch&&) noexcept;
    DsparkRingScratch& operator=(DsparkRingScratch&&) noexcept;
    DsparkRingScratch(const DsparkRingScratch&) = delete;
    DsparkRingScratch& operator=(const DsparkRingScratch&) = delete;

    [[nodiscard]] static DsparkRingScratch allocate(
        std::vector<Device*> devices, std::size_t max_rows, const DsparkConfig& cfg, DsparkKvMode mode);

private:
    friend struct detail::DsparkRingScratchAccess;
    std::unique_ptr<Impl> impl_;
};

void build_dspark_draft_topk_idxs(
    DsparkSessionCursor cursor, int window_size, int block_size, std::span<std::int32_t> out_133);

class DsparkRingPool {
public:
    DsparkRingPool(const DsparkConfig& dspark_cfg, std::vector<Device*> devices, const DsparkRingConfig& ring_cfg = {});
    ~DsparkRingPool();
    DsparkRingPool(const DsparkRingPool&) = delete;
    DsparkRingPool& operator=(const DsparkRingPool&) = delete;
    DsparkRingPool(DsparkRingPool&&) noexcept;
    DsparkRingPool& operator=(DsparkRingPool&&) noexcept;

    void update_context_from_taps(
        const DsparkWeights& weights,
        int session,
        std::int64_t start_pos,
        const Tensor& l37_39_taps_rank0,
        DsparkRingScratch& scratch,
        Stream* stream = nullptr);

    void update_context_batch(
        const DsparkWeights& weights,
        std::span<const DsparkContextUpdate> updates,
        const Tensor& l37_39_taps_rank0,
        DsparkRingScratch& scratch,
        Stream* stream = nullptr);

    void prime_prompt_tail_128(
        const DsparkWeights& weights,
        int session,
        std::int64_t prompt_len,
        const Tensor& tail_taps_rank0,
        DsparkRingScratch& scratch,
        Stream* stream = nullptr);

    void restore_from_prompt_cache_taps(
        const DsparkWeights& weights,
        int session,
        std::int64_t restored_pos,
        const Tensor& cached_taps_rank0,
        DsparkRingScratch& scratch,
        Stream* stream = nullptr);

    void rollback_to_accepted(int session, std::int64_t new_committed_pos);  // zero KV copy
    void invalidate_on_skip(int session);                                    // valid_len = 0
    void reset_session(int session);
    void build_draft_topk_idxs(int session, std::span<std::int32_t> out_133) const;

    [[nodiscard]] Tensor stage_ring(int rank, int stage) const;
    [[nodiscard]] Tensor session_ring_view(int rank, int stage, int session) const;
    [[nodiscard]] DsparkSessionCursor cursor(int session) const;
    [[nodiscard]] std::size_t total_vram_bytes(int rank) const;
    [[nodiscard]] DsparkKvMode mode() const;
    [[nodiscard]] const DsparkRingConfig& config() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace amiom::model
