// SPDX-License-Identifier: Apache-2.0

// Shared synthetic DSpark device-test harness: deterministic hidden/tap rows, LM-head logits through the shared
// Backbone, ring context taps and ring snapshots. Used by the 1-GPU DSpark verifier and grammar device tests.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/dspark_ring.hpp"
#include "amiom/model/dspark_weights.hpp"
#include "amiom/model/step_state.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"

namespace amiom::test::models {

inline std::uint64_t splitmix64(std::uint64_t x) {
    std::uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Deterministic BF16 hidden row derived from absolute position and the previous token.
inline std::vector<std::uint16_t> hidden_bits(std::size_t dim, std::int64_t pos, std::int32_t prev_token) {
    const std::uint64_t mix =
        splitmix64(static_cast<std::uint64_t>(pos) * 0x9E3779B97F4A7C15ULL) ^
        splitmix64((static_cast<std::uint64_t>(prev_token) + 0x100000001ULL) * 0xBF58476D1CE4E5B9ULL);
    std::vector<std::uint16_t> bits(dim);
    for (std::size_t i = 0; i < dim; ++i) {
        const std::uint64_t h = splitmix64(mix + static_cast<std::uint64_t>(i) * 0x94D049BB133111EBULL);
        const float v = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f);
        bits[i] = BFloat16::from_float_rne(v).bits;
    }
    return bits;
}

inline Tensor make_hidden_tensor(
    Device& dev, std::size_t dim, const std::vector<std::pair<std::int64_t, std::int32_t>>& rows) {
    std::vector<std::uint16_t> bits;
    bits.reserve(rows.size() * dim);
    for (const auto& [pos, prev] : rows) {
        const std::vector<std::uint16_t> row = hidden_bits(dim, pos, prev);
        bits.insert(bits.end(), row.begin(), row.end());
    }
    return Tensor::from_vector<std::uint16_t>(bits, Shape{rows.size(), dim}, DataType::BF16, dev);
}

// Run the shared LM head on the window's hidden rows and read back the float logits [M, vocab].
inline std::vector<float> lm_head_logits(
    amiom::model::Backbone& backbone,
    amiom::model::BackboneStepBuffers& bufs,
    Device& dev,
    const amiom::model::BackboneWeights& weights,
    Tensor& out_buf,
    const std::vector<std::pair<std::int64_t, std::int32_t>>& rows) {
    const std::size_t dim = static_cast<std::size_t>(weights.args.dim);
    const std::size_t vocab = static_cast<std::size_t>(weights.args.vocab_size);
    const std::size_t m = rows.size();
    Tensor hidden = make_hidden_tensor(dev, dim, rows);
    Tensor out_view = out_buf.view(0u, Shape{m, vocab}, DataType::BF16);
    amiom::model::HeadOutputs head{};
    head.logit_start_row = 0u;
    head.logit_row_count = 0u;
    head.argmax_ids_host = nullptr;
    head.logits_rank0 = &out_view;
    head.compute_argmax = false;
    backbone.lm_head_forward(std::span<const Tensor>{&hidden, 1u}, head, bufs);
    const std::vector<std::uint16_t> bits = out_view.to_vector<std::uint16_t>();
    std::vector<float> logits(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) {
        logits[i] = BFloat16{bits[i]}.to_float();
    }
    return logits;
}

inline std::vector<std::uint16_t> tap_bits(std::size_t dim, std::int64_t pos, std::int32_t token) {
    const std::uint64_t mix = splitmix64(static_cast<std::uint64_t>(pos) * 0xD6E8FEB86659FD93ULL) ^
                              splitmix64((static_cast<std::uint64_t>(token) + 0x200000003ULL) * 0x94D049BB133111EBULL);
    const std::size_t cols = 3u * dim;
    std::vector<std::uint16_t> bits(cols);
    for (std::size_t i = 0; i < cols; ++i) {
        const std::uint64_t h = splitmix64(mix + static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ULL);
        const float v = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * 0.2f;
        bits[i] = BFloat16::from_float_rne(v).bits;
    }
    return bits;
}

inline Tensor make_taps(Device& dev, std::size_t dim, std::int64_t start_pos, std::span<const std::int32_t> tokens) {
    const std::size_t cols = 3u * dim;
    std::vector<std::uint16_t> bits;
    bits.reserve(tokens.size() * cols);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const std::vector<std::uint16_t> row = tap_bits(dim, start_pos + static_cast<std::int64_t>(i), tokens[i]);
        bits.insert(bits.end(), row.begin(), row.end());
    }
    return Tensor::from_vector<std::uint16_t>(bits, Shape{tokens.size(), cols}, DataType::BF16, dev);
}

// Write ring context taps for `tokens` at start_pos in <= 16-row chunks.
inline void write_ring_window(
    amiom::model::DsparkRingPool& rings,
    const amiom::model::DsparkWeights& weights,
    amiom::model::DsparkRingScratch& scratch,
    Device& dev,
    std::size_t dim,
    std::int64_t start_pos,
    std::span<const std::int32_t> tokens) {
    const std::size_t cols = 3u * dim;
    const Tensor taps = make_taps(dev, dim, start_pos, tokens);
    std::size_t done = 0;
    while (done < tokens.size()) {
        const std::size_t cnt = std::min<std::size_t>(16u, tokens.size() - done);
        const Tensor slice = taps.view(done * cols * sizeof(std::uint16_t), Shape{cnt, cols}, DataType::BF16);
        rings.update_context_from_taps(weights, 0, start_pos + static_cast<std::int64_t>(done), slice, scratch);
        done += cnt;
    }
}

inline std::array<std::vector<std::uint16_t>, 3> snapshot_rings(const amiom::model::DsparkRingPool& rings) {
    std::array<std::vector<std::uint16_t>, 3> out;
    for (int stage = 0; stage < 3; ++stage) {
        out[static_cast<std::size_t>(stage)] = rings.session_ring_view(0, stage, 0).to_vector<std::uint16_t>();
    }
    return out;
}

}  // namespace amiom::test::models
