// SPDX-License-Identifier: Apache-2.0

// 1-GPU synthetic Backbone + DsparkDrafter + DsparkRingPool integration for the exact point-mass verifier:
// DSpark-on vs DSpark-off bit-identical token sequences under greedy and seeded-stochastic decoding, and explicit
// full/partial/zero acceptance rollback with clean overwrite of rejected ring slots.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/engine/dspark_verify.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/dspark_drafter.hpp"
#include "amiom/model/dspark_ring.hpp"
#include "amiom/model/dspark_weights.hpp"
#include "amiom/model/layer_table.hpp"
#include "amiom/model/step_state.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"
#include "support/synthetic_dspark_fixture.hpp"

namespace {

using amiom::BFloat16;
using amiom::DataType;
using amiom::Device;
using amiom::Shape;
using amiom::Tensor;
using amiom::dense::Sampling;
using amiom::engine::sample_target_row;
using amiom::engine::verify_sample_and_match;
using amiom::engine::VerifyInput;
using amiom::engine::VerifyOutcome;
using amiom::model::Backbone;
using amiom::model::BackboneStepBuffers;
using amiom::model::BackboneStepConfig;
using amiom::model::DsparkDraftConfig;
using amiom::model::DsparkDrafter;
using amiom::model::DsparkDraftRequest;
using amiom::model::DsparkDraftResult;
using amiom::model::DsparkKvMode;
using amiom::model::DsparkRingConfig;
using amiom::model::DsparkRingPool;
using amiom::model::DsparkRingScratch;
using amiom::model::HeadOutputs;
using amiom::model::LayerTable;

std::uint64_t splitmix64(std::uint64_t x) {
    std::uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Deterministic BF16 hidden row derived from absolute position and the previous token.
std::vector<std::uint16_t> hidden_bits(std::size_t dim, std::int64_t pos, std::int32_t prev_token) {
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

Tensor make_hidden_tensor(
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
std::vector<float> lm_head_logits(
    Backbone& backbone,
    BackboneStepBuffers& bufs,
    Device& dev,
    const amiom::model::BackboneWeights& weights,
    Tensor& out_buf,
    const std::vector<std::pair<std::int64_t, std::int32_t>>& rows) {
    const std::size_t dim = static_cast<std::size_t>(weights.args.dim);
    const std::size_t vocab = static_cast<std::size_t>(weights.args.vocab_size);
    const std::size_t m = rows.size();
    Tensor hidden = make_hidden_tensor(dev, dim, rows);
    Tensor out_view = out_buf.view(0u, Shape{m, vocab}, DataType::BF16);
    HeadOutputs head{};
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

// Row constraint derived only from absolute position (empty: unconstrained).
std::vector<std::uint64_t> mask_for_position(std::int64_t pos, std::size_t vocab) {
    if (pos % 5 != 3) {
        return {};
    }
    std::vector<std::uint64_t> m((vocab + 63) / 64, 0);
    bool any = false;
    for (std::size_t i = 0; i < vocab; ++i) {
        if (((i + static_cast<std::size_t>(pos)) % 2) == 0) {
            m[i / 64] |= std::uint64_t{1} << (i % 64);
            any = true;
        }
    }
    if (!any) {
        m[0] |= 1ULL;
    }
    return m;
}

std::vector<std::uint16_t> tap_bits(std::size_t dim, std::int64_t pos, std::int32_t token) {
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

Tensor make_taps(Device& dev, std::size_t dim, std::int64_t start_pos, std::span<const std::int32_t> tokens) {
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
void write_ring_window(
    DsparkRingPool& rings,
    const amiom::model::DsparkWeights& weights,
    DsparkRingScratch& scratch,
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

std::array<std::vector<std::uint16_t>, 3> snapshot_rings(const DsparkRingPool& rings) {
    std::array<std::vector<std::uint16_t>, 3> out;
    for (int stage = 0; stage < 3; ++stage) {
        out[static_cast<std::size_t>(stage)] = rings.session_ring_view(0, stage, 0).to_vector<std::uint16_t>();
    }
    return out;
}

}  // namespace

TEST_CASE("device_dspark_verify: DSpark-on vs DSpark-off parity with greedy and stochastic decoding") {
    using namespace amiom::test::models;
    Device dev(0);
    auto fx = make_synthetic_dspark_fixture(dev);
    const amiom::model::DsparkConfig& dcfg = fx.dspark.config;
    const auto dim = static_cast<std::size_t>(dcfg.dim);
    const auto vocab = static_cast<std::size_t>(dcfg.vocab_size);

    Backbone backbone(fx.backbone);
    const LayerTable table = LayerTable::build(fx.backbone.args, 128, 32, 1);
    const BackboneStepConfig step_cfg{20u, 20u, 16u, 65536u, 4ULL << 20, amiom::ops::P2pTransport::Auto};
    BackboneStepBuffers bufs = BackboneStepBuffers::allocate(fx.backbone, table, step_cfg);
    Tensor out_buf = amiom::create_device_tensor(Shape{6u, vocab}, DataType::BF16, dev);

    DsparkDraftConfig draft_cfg;
    draft_cfg.batch_buckets = {1};
    draft_cfg.enable_graphs = false;
    DsparkDrafter drafter(fx.dspark, fx.backbone.embed, backbone, {&dev}, draft_cfg);
    DsparkRingScratch scratch = DsparkRingScratch::allocate({&dev}, 16u, dcfg, DsparkKvMode::Bf16Debug);

    constexpr std::int64_t kPromptLen = 6;
    constexpr int kMaxTokens = 12;
    std::vector<std::int32_t> prompt_tokens(static_cast<std::size_t>(kPromptLen));
    for (std::int64_t i = 0; i < kPromptLen; ++i) {
        prompt_tokens[static_cast<std::size_t>(i)] =
            static_cast<std::int32_t>(splitmix64(static_cast<std::uint64_t>(i) + 77ULL) % vocab);
    }
    const std::int32_t anchor = prompt_tokens.back();

    const std::vector<Sampling> settings{
        Sampling{.temperature = 0.0f, .seed = 1},
        Sampling{.temperature = 0.8f, .top_p = 0.9f, .top_k = 12, .seed = 5, .min_p = 0.05f},
    };

    for (const Sampling& s : settings) {
        CAPTURE(s.temperature);
        CAPTURE(s.min_p);
        CAPTURE(s.top_k);
        CAPTURE(s.top_p);
        DsparkRingConfig ring_cfg{
            .world_size = 1,
            .max_sessions = 1,
            .window_size = dcfg.window_size,
            .block_size = dcfg.block_size,
            .mode = DsparkKvMode::Bf16Debug,
        };
        DsparkRingPool rings(dcfg, {&dev}, ring_cfg);
        write_ring_window(rings, fx.dspark, scratch, dev, dim, 0, std::span<const std::int32_t>(prompt_tokens));
        CHECK(rings.cursor(0).committed_pos == kPromptLen);
        CHECK(rings.cursor(0).valid_len == static_cast<std::int32_t>(kPromptLen));

        // DSpark-off: sequential k = 0 single-row decode.
        const std::vector<std::int32_t> off = [&] {
            std::vector<std::int32_t> out;
            std::int32_t prev = anchor;
            std::int64_t pos = kPromptLen;
            while (static_cast<int>(out.size()) < kMaxTokens) {
                const std::vector<float> logits =
                    lm_head_logits(backbone, bufs, dev, fx.backbone, out_buf, {{pos, prev}});
                std::vector<std::vector<std::uint64_t>> mask_storage(1u);
                mask_storage[0] = mask_for_position(pos, vocab);
                std::vector<std::span<const std::uint64_t>> mask_spans;
                mask_spans.emplace_back(mask_storage[0]);
                VerifyInput in;
                in.anchor_token = prev;
                in.draft_tokens = {};
                in.target_logits = logits;
                in.vocab_size = vocab;
                in.sampling = s;
                in.abs_emitted_pos = pos;
                in.row_masks = mask_spans;
                in.stop_tokens = {};
                in.remaining_max_tokens = static_cast<std::int32_t>(kMaxTokens - static_cast<int>(out.size()));
                const VerifyOutcome o = verify_sample_and_match(in);
                REQUIRE(o.emitted_tokens.size() == 1u);
                CHECK(o.accepted_inputs == 1);
                CHECK(o.accepted_drafts == 0);
                CHECK_FALSE(o.stop_hit);
                out.push_back(o.emitted_tokens[0]);
                prev = o.emitted_tokens[0];
                ++pos;
            }
            return out;
        }();

        // DSpark-on: drafter block (k = 5) at the cursor, verifier window, full-window ring write + rollback.
        const std::vector<std::int32_t> on = [&] {
            std::vector<std::int32_t> out;
            std::int32_t prev = anchor;
            std::int64_t pos = kPromptLen;
            int windows = 0;
            while (static_cast<int>(out.size()) < kMaxTokens) {
                const auto cursor_before = rings.cursor(0);
                CHECK(cursor_before.committed_pos == pos);
                const DsparkDraftRequest req{.session_id = 0, .anchor_token = prev, .anchor_pos = pos};
                const DsparkDraftResult draft = drafter.draft_block(rings, bufs, req);
                const int k = static_cast<int>(draft.tokens.size());
                REQUIRE(k == 5);
                std::vector<std::int32_t> drafts(draft.tokens.begin(), draft.tokens.end());
                std::vector<std::pair<std::int64_t, std::int32_t>> rows;
                rows.reserve(static_cast<std::size_t>(k + 1));
                for (int i = 0; i <= k; ++i) {
                    rows.push_back({pos + i, i == 0 ? prev : drafts[static_cast<std::size_t>(i - 1)]});
                }
                const std::vector<float> logits = lm_head_logits(backbone, bufs, dev, fx.backbone, out_buf, rows);
                std::vector<std::vector<std::uint64_t>> mask_storage(static_cast<std::size_t>(k + 1));
                std::vector<std::span<const std::uint64_t>> mask_spans;
                mask_spans.reserve(static_cast<std::size_t>(k + 1));
                for (int i = 0; i <= k; ++i) {
                    mask_storage[static_cast<std::size_t>(i)] = mask_for_position(pos + i, vocab);
                    mask_spans.emplace_back(mask_storage[static_cast<std::size_t>(i)]);
                }
                VerifyInput in;
                in.anchor_token = prev;
                in.draft_tokens = drafts;
                in.target_logits = logits;
                in.vocab_size = vocab;
                in.sampling = s;
                in.abs_emitted_pos = pos;
                in.row_masks = mask_spans;
                in.stop_tokens = {};
                in.remaining_max_tokens = static_cast<std::int32_t>(kMaxTokens - static_cast<int>(out.size()));
                const VerifyOutcome o = verify_sample_and_match(in);
                const auto m = static_cast<std::int64_t>(o.emitted_tokens.size());
                REQUIRE(m >= 1);
                REQUIRE(m <= k + 1);
                CHECK(o.accepted_inputs == static_cast<std::int32_t>(m));
                CHECK(o.accepted_drafts == o.accepted_inputs - 1);
                CHECK_FALSE(o.stop_hit);

                std::vector<std::int32_t> tap_tokens(static_cast<std::size_t>(k + 1));
                for (int i = 0; i <= k; ++i) {
                    tap_tokens[static_cast<std::size_t>(i)] =
                        i < static_cast<int>(m) ? o.emitted_tokens[static_cast<std::size_t>(i)]
                                                : (i == 0 ? prev : drafts[static_cast<std::size_t>(i - 1)]);
                }
                write_ring_window(rings, fx.dspark, scratch, dev, dim, pos, std::span<const std::int32_t>(tap_tokens));
                if (m < k + 1) {
                    rings.rollback_to_accepted(0, pos + m);
                }
                const auto cursor_after = rings.cursor(0);
                CHECK(cursor_after.committed_pos == pos + m);
                CHECK(
                    cursor_after.valid_len ==
                    std::min<std::int32_t>(dcfg.window_size, cursor_before.valid_len + static_cast<std::int32_t>(m)));
                out.insert(out.end(), o.emitted_tokens.begin(), o.emitted_tokens.end());
                prev = o.emitted_tokens.back();
                pos += m;
                ++windows;
            }
            CHECK(windows >= 1);
            return out;
        }();

        CHECK(off.size() == static_cast<std::size_t>(kMaxTokens));
        CHECK(on == off);
    }
}

TEST_CASE("device_dspark_verify: explicit full, partial and zero acceptance rollback and clean overwrite") {
    using namespace amiom::test::models;
    Device dev(0);
    auto fx = make_synthetic_dspark_fixture(dev);
    const amiom::model::DsparkConfig& dcfg = fx.dspark.config;
    const auto dim = static_cast<std::size_t>(dcfg.dim);
    const auto vocab = static_cast<std::size_t>(dcfg.vocab_size);

    Backbone backbone(fx.backbone);
    const LayerTable table = LayerTable::build(fx.backbone.args, 128, 32, 1);
    const BackboneStepConfig step_cfg{20u, 20u, 16u, 65536u, 4ULL << 20, amiom::ops::P2pTransport::Auto};
    BackboneStepBuffers bufs = BackboneStepBuffers::allocate(fx.backbone, table, step_cfg);
    Tensor out_buf = amiom::create_device_tensor(Shape{6u, vocab}, DataType::BF16, dev);
    DsparkRingScratch scratch = DsparkRingScratch::allocate({&dev}, 16u, dcfg, DsparkKvMode::Bf16Debug);

    constexpr std::int64_t kPromptLen = 8;
    std::vector<std::int32_t> prompt_tokens(static_cast<std::size_t>(kPromptLen));
    for (std::int64_t i = 0; i < kPromptLen; ++i) {
        prompt_tokens[static_cast<std::size_t>(i)] =
            static_cast<std::int32_t>(splitmix64(static_cast<std::uint64_t>(i) + 333ULL) % vocab);
    }
    const std::vector<Sampling> settings{
        Sampling{.temperature = 0.0f, .seed = 2},
        Sampling{.temperature = 0.85f, .top_p = 0.92f, .top_k = 14, .seed = 9, .min_p = 0.05f},
    };

    for (const Sampling& s : settings) {
        CAPTURE(s.temperature);
        DsparkRingConfig ring_cfg{
            .world_size = 1,
            .max_sessions = 1,
            .window_size = dcfg.window_size,
            .block_size = dcfg.block_size,
            .mode = DsparkKvMode::Bf16Debug,
        };
        DsparkRingPool main_rings(dcfg, {&dev}, ring_cfg);
        DsparkRingPool ref_rings(dcfg, {&dev}, ring_cfg);
        const auto prime = [&](DsparkRingPool& rings) {
            write_ring_window(rings, fx.dspark, scratch, dev, dim, 0, std::span<const std::int32_t>(prompt_tokens));
        };
        prime(main_rings);
        prime(ref_rings);
        CHECK(main_rings.cursor(0).committed_pos == kPromptLen);
        CHECK(ref_rings.cursor(0).committed_pos == kPromptLen);

        // j = match count: 0 (zero), 2 (partial), 5 (full acceptance with k = 5).
        for (const int j : {0, 2, 5}) {
            CAPTURE(j);
            const int k = 5;
            const auto before = main_rings.cursor(0);
            const auto ref_before = ref_rings.cursor(0);
            REQUIRE(before.committed_pos == ref_before.committed_pos);
            REQUIRE(before.valid_len == ref_before.valid_len);
            const std::int64_t pos = before.committed_pos;
            const std::int32_t prev =
                static_cast<std::int32_t>(splitmix64(static_cast<std::uint64_t>(pos) + 909ULL) % vocab);

            std::vector<std::vector<std::uint64_t>> mask_storage(static_cast<std::size_t>(k + 1));
            std::vector<std::span<const std::uint64_t>> mask_spans;
            mask_spans.reserve(static_cast<std::size_t>(k + 1));
            for (int i = 0; i <= k; ++i) {
                mask_storage[static_cast<std::size_t>(i)] = mask_for_position(pos + i, vocab);
                mask_spans.emplace_back(mask_storage[static_cast<std::size_t>(i)]);
            }

            // Target token chain derived via the public sample_target_row at the window positions.
            std::vector<std::int32_t> target_tokens(static_cast<std::size_t>(k + 1));
            std::vector<float> all_logits;
            all_logits.reserve(static_cast<std::size_t>(k + 1) * vocab);
            std::int32_t chain_prev = prev;
            for (int i = 0; i <= k; ++i) {
                const std::vector<float> row_logits =
                    lm_head_logits(backbone, bufs, dev, fx.backbone, out_buf, {{pos + i, chain_prev}});
                all_logits.insert(all_logits.end(), row_logits.begin(), row_logits.end());
                const std::int32_t tok =
                    sample_target_row(row_logits, s, pos + i, mask_spans[static_cast<std::size_t>(i)]);
                target_tokens[static_cast<std::size_t>(i)] = tok;
                chain_prev = tok;
            }
            std::vector<std::int32_t> drafts(static_cast<std::size_t>(k));
            for (int i = 0; i < k; ++i) {
                if (i < j) {
                    drafts[static_cast<std::size_t>(i)] = target_tokens[static_cast<std::size_t>(i)];
                } else {
                    drafts[static_cast<std::size_t>(i)] =
                        (target_tokens[static_cast<std::size_t>(i)] + 1 + (i % 3)) % static_cast<std::int32_t>(vocab);
                }
            }

            VerifyInput in;
            in.anchor_token = prev;
            in.draft_tokens = drafts;
            in.target_logits = all_logits;
            in.vocab_size = vocab;
            in.sampling = s;
            in.abs_emitted_pos = pos;
            in.row_masks = mask_spans;
            in.stop_tokens = {};
            in.remaining_max_tokens = 100;
            const VerifyOutcome o = verify_sample_and_match(in);
            const std::vector<std::int32_t> expected_emitted(target_tokens.begin(), target_tokens.begin() + (j + 1));
            CHECK(o.emitted_tokens == expected_emitted);
            CHECK(o.accepted_inputs == j + 1);
            CHECK(o.accepted_drafts == j);
            CHECK_FALSE(o.stop_hit);

            std::vector<std::int32_t> tap_tokens(static_cast<std::size_t>(k + 1));
            for (int i = 0; i <= k; ++i) {
                tap_tokens[static_cast<std::size_t>(i)] =
                    i < static_cast<int>(o.emitted_tokens.size())
                        ? o.emitted_tokens[static_cast<std::size_t>(i)]
                        : (i == 0 ? prev : drafts[static_cast<std::size_t>(i - 1)]);
            }
            // Main writes the full window, rolls back to emitted, and keeps its ring bytes unchanged.
            write_ring_window(main_rings, fx.dspark, scratch, dev, dim, pos, std::span<const std::int32_t>(tap_tokens));
            const auto after_write = snapshot_rings(main_rings);
            main_rings.rollback_to_accepted(0, pos + static_cast<std::int64_t>(o.emitted_tokens.size()));
            const auto after_rollback = snapshot_rings(main_rings);
            for (int stage = 0; stage < 3; ++stage) {
                CHECK(after_rollback[static_cast<std::size_t>(stage)] == after_write[static_cast<std::size_t>(stage)]);
            }
            CHECK(main_rings.cursor(0).committed_pos == pos + static_cast<std::int64_t>(o.emitted_tokens.size()));

            // Reference writes only the accepted rows.
            write_ring_window(
                ref_rings,
                fx.dspark,
                scratch,
                dev,
                dim,
                pos,
                std::span<const std::int32_t>(tap_tokens.data(), o.emitted_tokens.size()));
            CHECK(ref_rings.cursor(0).committed_pos == main_rings.cursor(0).committed_pos);
            CHECK(ref_rings.cursor(0).valid_len == main_rings.cursor(0).valid_len);

            // Continue the loop: the next window's full-window write cleanly overwrites rejected slots.
            const std::int64_t next_pos = main_rings.cursor(0).committed_pos;
            const int next_rows = k + 1;
            std::vector<std::int32_t> next_tokens(static_cast<std::size_t>(next_rows));
            for (int i = 0; i < next_rows; ++i) {
                next_tokens[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(
                    splitmix64(static_cast<std::uint64_t>(next_pos + i) * 0x9E3779B97F4A7C15ULL + 777ULL) % vocab);
            }
            write_ring_window(
                main_rings, fx.dspark, scratch, dev, dim, next_pos, std::span<const std::int32_t>(next_tokens));
            write_ring_window(
                ref_rings, fx.dspark, scratch, dev, dim, next_pos, std::span<const std::int32_t>(next_tokens));
            CHECK(main_rings.cursor(0).committed_pos == next_pos + next_rows);
            CHECK(ref_rings.cursor(0).committed_pos == main_rings.cursor(0).committed_pos);
            CHECK(main_rings.cursor(0).valid_len == ref_rings.cursor(0).valid_len);
            const auto main_bytes = snapshot_rings(main_rings);
            const auto ref_bytes = snapshot_rings(ref_rings);
            for (int stage = 0; stage < 3; ++stage) {
                CHECK(main_bytes[static_cast<std::size_t>(stage)] == ref_bytes[static_cast<std::size_t>(stage)]);
            }
        }
    }
}
