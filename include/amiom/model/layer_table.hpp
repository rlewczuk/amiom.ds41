// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "amiom/dense/step.hpp"
#include "amiom/model/model_args.hpp"

namespace amiom::models::deepseek {

inline constexpr int kWindow = 128;
inline constexpr int kSessionRing = kWindow + 32;  // 160
inline constexpr int kStrideRows = 64;
// Ratio-2 compressor carry slots per Session: a decode Verify Window (at most 48 rows per Session in one bucket, no
// more than 24 even rows) maps each even position to a distinct slot mod this count, so partial acceptance can always
// resume from the accepted even partner without overwriting another live carry. Prefill chunks only write the
// trailing even row per Session (in-batch partners clear their write slot), so arbitrarily long chunks stay
// collision-free.
inline constexpr int kCompressorCarrySlotsPerSession = 32;

[[nodiscard]] inline std::int64_t compressor_carry_slot(int session, std::int64_t even_position) noexcept {
    return static_cast<std::int64_t>(session) * kCompressorCarrySlotsPerSession +
           ((even_position / 2) % kCompressorCarrySlotsPerSession);
}

enum class Candidates : std::uint8_t { none, computes, applies };

struct LayerInfo {
    int compress_ratio, kv_group;
    std::int64_t ring_base;
    int kv_source;
    bool owns_kv;
    int index_source;
    bool computes_topk;
    Candidates candidates;
};

struct KvGroup {
    int source;  // -1 for the window-only group
    int ratio;
    std::vector<int> layers;
    std::int64_t compressed_base, compressed_rows, rows;
    std::int64_t stride = 0;
};

class LayerTable {
public:
    static LayerTable build(const ModelArgs&, std::int64_t context_length, int chunk_tokens, int sessions = 1);

    const LayerInfo& operator[](int layer) const { return layers_.at(layer); }
    std::span<const KvGroup> groups() const { return groups_; }
    int ring_slots() const { return ring_slots_; }
    int sessions() const { return sessions_; }
    int session_ring_slots() const { return sessions_ == 1 ? ring_slots_ : kSessionRing; }
    std::int64_t session_ring_offset(int s) const;
    std::int64_t chunk_ring_offset() const { return sessions_ == 1 ? 0 : std::int64_t{sessions_} * kSessionRing; }
    std::int64_t index_key_rows(int source) const;
    std::int64_t tile_copy_rows(int source) const { return index_key_rows(source) + 32; }
    int state_slots() const { return kCompressorCarrySlotsPerSession * sessions_; }
    int num_layers() const { return static_cast<int>(layers_.size()); }
    const ModelArgs& args() const { return args_; }
    std::int64_t context_length() const { return context_length_; }

private:
    ModelArgs args_;
    std::int64_t context_length_ = 0;
    int ring_slots_ = 0;
    int sessions_ = 1;
    std::vector<LayerInfo> layers_;
    std::vector<KvGroup> groups_;
};

struct SkipLayout {
    int source;         // S
    std::int64_t tail;  // T = (n_layers - 1 - S)(window_size - 1) + 1
};

SkipLayout skip_layout(const ModelArgs&);

}  // namespace amiom::models::deepseek
