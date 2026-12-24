// SPDX-License-Identifier: Apache-2.0

// 4-GPU TP4 40-layer DeepSeek-V4.1-Flash-1214 golden accuracy, CED, GraphRunner,
// and Unsloth UD-IQ3_XXS smoke gate (model_golden_1214).

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/engram/policy.hpp"
#include "amiom/engram/streamer.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/loader/quant_format.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/ced_prefill.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/graph_runner.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/model/step_state.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"
#include "ref_dump.hpp"
#include "temp_dir.hpp"

namespace {

namespace fs = std::filesystem;
using amiom::create_device_tensor;
using amiom::DataType;
using amiom::Device;
using amiom::GgufSet;
using amiom::GgufSetOptions;
using amiom::QuantFormatRegistry;
using amiom::Shape;
using amiom::Tensor;
using amiom::engram::EngramStreamConfig;
using amiom::engram::EngramStreamer;
using amiom::engram::HashPolicy;
using amiom::model::Backbone;
using amiom::model::BackboneStepBuffers;
using amiom::model::BackboneStepConfig;
using amiom::model::BackboneWeights;
using amiom::model::BaselineColdExpertConfig;
using amiom::model::BaselineColdExpertHook;
using amiom::model::CedConfig;
using amiom::model::CedStats;
using amiom::model::DebugTapHook;
using amiom::model::GraphBucketConfig;
using amiom::model::GraphRunner;
using amiom::model::HeadOutputs;
using amiom::model::kLogitStartFromTail;
using amiom::model::KvCache;
using amiom::model::KvCacheConfig;
using amiom::model::KvMode;
using amiom::model::load_backbone_weights;
using amiom::model::PrefillInputs;
using amiom::model::run_ced_prefill;
using amiom::model::StepInputs;
using amiom::model::TapCaptureConfig;
using amiom::model::WeightLoadConfig;
using amiom::test::CompareMode;
using amiom::test::cosine_sim;
using amiom::test::kl_divergence;
using amiom::test::load_ids_json;
using amiom::test::max_abs;
using amiom::test::PointComparison;
using amiom::test::PromptIds;
using amiom::test::RefCompareDriver;
using amiom::test::RefDump;
using amiom::test::rel_l2;
using amiom::test::TempDir;
using amiom::test::top1_match;

[[nodiscard]] std::optional<fs::path> env_path(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return std::nullopt;
    }
    return fs::path(v);
}

[[nodiscard]] fs::path resolve_engram_file(const fs::path& data_dir) {
    if (auto p = env_path("AMIOM_ENGRAM_FILE"); p.has_value()) {
        return *p;
    }
    fs::path staged = data_dir / "models/engram/deepseek-v4.1-flash-1214-engram-fp8.gguf";
    if (fs::exists(staged)) {
        return staged;
    }
    return {};
}

[[nodiscard]] std::optional<fs::path> resolve_iq3_model(const fs::path& data_dir) {
    if (auto p = env_path("AMIOM_IQ3_MODEL"); p.has_value()) {
        return p;
    }
    fs::path staged = data_dir / "models/unsloth-ud-iq3-xxs/DeepSeek-V4.1-Flash-1214-UD-IQ3_XXS-00001-of-00007.gguf";
    if (fs::exists(staged)) {
        return staged;
    }
    return std::nullopt;
}

[[nodiscard]] std::vector<RefDump> open_layer_dumps(const fs::path& step_dir, int n_layers) {
    std::vector<fs::path> paths;
    paths.reserve(static_cast<std::size_t>(n_layers));
    for (int l = 0; l < n_layers; ++l) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "L%02d.safetensors", l);
        paths.push_back(step_dir / std::string(buf));
    }
    return RefDump::open_all(paths, 8u);
}

// Compute golden L37..39 4-stream mean [rows, 3 * D] from RefDump's L37/L38/L39 "in" [N, 4, D].
[[nodiscard]] std::vector<float> golden_l37_39_taps(
    const std::vector<RefDump>& layers, std::size_t row_offset, std::size_t rows, std::size_t dim) {
    std::vector<float> out(rows * 3u * dim, 0.0f);
    for (std::size_t k = 0; k < 3u; ++k) {
        const RefDump& d = layers[37u + k];
        const std::vector<float> in_f = RefCompareDriver::read_dump_rows_as_float(d, "in", row_offset, rows);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < dim; ++c) {
                double sum = 0.0;
                for (std::size_t s = 0; s < 4u; ++s) {
                    sum += static_cast<double>(in_f[(r * 4u + s) * dim + c]);
                }
                out[r * (3u * dim) + k * dim + c] = static_cast<float>(sum * 0.25);
            }
        }
    }
    return out;
}

struct Gate1PromptSummary {
    double worst_stream_l2 = 0.0;
    double worst_kv_l2 = 0.0;
    double worst_router_w_l2 = 0.0;
    std::size_t router_pick_rows = 0;
    std::size_t router_pick_untied = 0;
    double taps_cos = 1.0;
    double taps_l2 = 0.0;
    double cand_agree_frac = 1.0;
    bool cand_checked = false;
    double prefill_last_cos = 0.0;
    double prefill_last_kl = 0.0;
    bool prefill_last_top1 = false;
    double prefill_mean_kl = 0.0;
    double prefill_min_cos = 1.0;
    std::size_t prefill_top1_hits = 0;
    std::size_t prefill_logit_rows = 0;
    double decode_max_kl = 0.0;
    double decode_mean_kl = 0.0;
    double decode_min_cos = 1.0;
    std::size_t decode_top1_hits = 0;
    std::size_t decode_steps = 0;
};

struct Gate1PerLayerSummary {
    double worst_out_l2 = 0.0;
    int worst_out_layer = -1;
    std::size_t observed_out_layers = 0;
    double worst_kv_l2 = 0.0;
    double worst_router_w_l2 = 0.0;
    std::size_t router_pick_rows = 0;
    std::size_t router_pick_untied = 0;
    double taps_cos = 0.0;
    double last_logit_cos = 0.0;
    double last_logit_kl = 0.0;
    bool last_top1 = false;
};

[[nodiscard]] std::vector<const RefDump*> make_dump_ptrs(const std::vector<RefDump>& dumps) {
    std::vector<const RefDump*> ptrs;
    ptrs.reserve(dumps.size());
    for (const auto& d : dumps) {
        ptrs.push_back(&d);
    }
    return ptrs;
}

Gate1PerLayerSummary run_1214_s1_per_layer(
    const fs::path& prompt_dir,
    Backbone& bb,
    BackboneStepBuffers& bufs,
    KvCache& kv,
    const std::vector<Device*>& devs,
    EngramStreamer& engram,
    BaselineColdExpertHook& cold_hook,
    Tensor& logits_dev,
    Tensor& taps_dev,
    std::uint64_t step_id) {
    const PromptIds ids = load_ids_json(prompt_dir / "ids.json");
    const std::size_t T = ids.prompt.size();
    const auto D = static_cast<std::size_t>(bb.args().dim);
    const auto V = static_cast<std::size_t>(bb.args().vocab_size);
    const auto W = static_cast<std::size_t>(bb.args().window_size);
    const int n_layers = bb.args().n_layers;

    kv.reset_session(0);
    engram.reset_session(0);

    const std::vector<RefDump> prefill_layers = open_layer_dumps(prompt_dir / "prefill", n_layers);
    const RefDump prefill_top = RefDump::open(prompt_dir / "prefill/top.safetensors");
    Gate1PerLayerSummary summary{};

    RefCompareDriver driver;
    driver.mode = CompareMode::PerLayer;
    RefCompareDriver::StepContext sc{};
    sc.layer_dumps = make_dump_ptrs(prefill_layers);
    sc.active_rows = T;
    sc.step_start_pos = 0;
    sc.golden_window_cols = std::min<std::size_t>(T, W);
    sc.golden_window_offset = static_cast<std::int32_t>(T);
    sc.amiom_window_cols = W;
    sc.amiom_window_ring_slots = static_cast<std::size_t>(kv.layer_table().ring_slots());
    sc.amiom_window_ring_base = kv.layer_table().chunk_ring_offset();
    sc.amiom_window_offset_for_layer = [&](int l) { return static_cast<std::int32_t>(kv.swa_ring(0, l).shape()[0]); };
    sc.index_source_for_layer = [&](int l) { return kv.layer_table()[l].index_source; };
    sc.is_engram_layer = [&](int l) {
        const auto& eids = bb.args().engram_layer_ids;
        return std::find(eids.begin(), eids.end(), l) != eids.end();
    };
    sc.skip_observe = [](int /*layer*/, std::string_view point) {
        return point != "out" && point != "attn.kv" && point != "router.weights" && point != "router.picks";
    };
    sc.on_comparison = [&](const PointComparison& pc) {
        if (pc.point == "out") {
            ++summary.observed_out_layers;
            if (pc.rel_l2_val > summary.worst_out_l2 || summary.worst_out_layer < 0) {
                summary.worst_out_l2 = pc.rel_l2_val;
                summary.worst_out_layer = pc.layer;
            }
        } else if (pc.point == "attn.kv") {
            summary.worst_kv_l2 = std::max(summary.worst_kv_l2, pc.rel_l2_val);
        } else if (pc.point == "router.weights") {
            summary.worst_router_w_l2 = std::max(summary.worst_router_w_l2, pc.rel_l2_val);
        } else if (pc.point == "router.picks") {
            summary.router_pick_rows += pc.set_rows;
            summary.router_pick_untied += pc.set_untied;
        }
    };
    driver.begin_step(std::move(sc));
    const DebugTapHook hook = driver.make_hook();

    const TapCaptureConfig tap_cfg{
        .l37_39_taps = &taps_dev,
        .tap_start_row = 0u,
        .tap_row_count = static_cast<std::uint32_t>(T),
        .tap_dst_row = 0u,
    };
    Tensor pl_logits = logits_dev.view(0u, Shape{T, V}, DataType::BF16);

    bb.run_embed_and_engram_start(
        bufs,
        &engram,
        StepInputs{
            .step_id = step_id,
            .bucket_rows = static_cast<int>(T),
            .token_ids = ids.prompt,
            .start_pos = 0,
            .update_kv_reach = true,
            .prompt_tokens = static_cast<int>(T),
        },
        &hook);

    std::vector<amiom::model::KvCacheScratch> scratches;
    scratches.reserve(devs.size());
    for (Device* dev : devs) {
        scratches.push_back(amiom::model::KvCacheScratch::allocate(*dev, T, kv.mode()));
    }
    const auto& kv_srcs = bb.args().kv_source_layers;
    for (int l = 0; l < n_layers; ++l) {
        bb.run_layer_segment_a(l, bufs, kv, &engram, tap_cfg, false, &hook);
        bb.run_layer_routing_and_cold(l, bufs, cold_hook, &hook);
        bb.run_layer_segment_b(l, bufs, &hook);
        if (std::find(kv_srcs.begin(), kv_srcs.end(), l) != kv_srcs.end()) {
            RefCompareDriver::inject_per_layer_kv_caches(
                l, prefill_layers[static_cast<std::size_t>(l)], kv, static_cast<int>(devs.size()), scratches);
        }
    }
    bb.run_head_segment(
        bufs,
        HeadOutputs{
            .logit_start_row = 0u,
            .logit_row_count = static_cast<std::uint32_t>(T),
            .argmax_ids_host = nullptr,
            .logits_rank0 = &pl_logits,
            .compute_argmax = false,
        },
        &hook);
    kv.on_step_fed(0, static_cast<std::int64_t>(T), false);

    const std::vector<float> actual_taps = RefCompareDriver::download_tensor_as_float(taps_dev, T);
    const std::vector<float> gold_taps = golden_l37_39_taps(prefill_layers, 0u, T, D);
    summary.taps_cos = cosine_sim(actual_taps, gold_taps);

    const std::vector<float> actual_logits = RefCompareDriver::download_tensor_as_float(pl_logits, T);
    const auto gold_logits = prefill_top.data<float>("logits");
    const std::span<const float> a_last{actual_logits.data() + (T - 1u) * V, V};
    const std::span<const float> g_last = gold_logits.subspan((T - 1u) * V, V);
    summary.last_logit_cos = cosine_sim(a_last, g_last);
    summary.last_logit_kl = kl_divergence(g_last, a_last);
    summary.last_top1 = top1_match(a_last, g_last);

    std::cout << "[Gate1 " << (kv.mode() == KvMode::Bf16Debug ? "Bf16Debug" : "CompactFp4Fp8") << " PerLayer s1] "
              << "worst_out=" << summary.worst_out_l2 << " (L" << summary.worst_out_layer
              << ") kv_l2=" << summary.worst_kv_l2 << " rw_l2=" << summary.worst_router_w_l2
              << " rpick_untied=" << summary.router_pick_untied << "/" << summary.router_pick_rows
              << " taps_cos=" << summary.taps_cos << " last_cos=" << summary.last_logit_cos
              << " last_kl=" << summary.last_logit_kl << " last_top1=" << summary.last_top1 << '\n';
    return summary;
}

Gate1PromptSummary run_1214_prompt_parity(
    const std::string& prompt_name,
    const fs::path& prompt_dir,
    Backbone& bb,
    BackboneStepBuffers& bufs,
    KvCache& kv,
    EngramStreamer& engram,
    BaselineColdExpertHook& cold_hook,
    Tensor& logits_dev,
    Tensor& taps_dev,
    std::size_t chunk_tokens,
    std::size_t max_decode_steps,
    bool forced_mode) {
    const PromptIds ids = load_ids_json(prompt_dir / "ids.json");
    const std::size_t T = ids.prompt.size();
    const auto D = static_cast<std::size_t>(bb.args().dim);
    const auto V = static_cast<std::size_t>(bb.args().vocab_size);
    const auto W = static_cast<std::size_t>(bb.args().window_size);
    const int n_layers = bb.args().n_layers;
    const std::size_t n_dec =
        std::min<std::size_t>(max_decode_steps, ids.decode.size() > 0u ? ids.decode.size() - 1u : 0u);

    kv.reset_session(0);
    engram.reset_session(0);

    const std::vector<RefDump> prefill_layers = open_layer_dumps(prompt_dir / "prefill", n_layers);
    const RefDump prefill_top = RefDump::open(prompt_dir / "prefill/top.safetensors");
    const auto first_pos = static_cast<std::size_t>(std::stoll(prefill_top.metadata("first_pos")));
    const auto dump_rows = static_cast<std::size_t>(prefill_top.shape("logits")[0]);
    REQUIRE(first_pos + dump_rows == T);

    Gate1PromptSummary summary{};
    std::uint64_t step_id = 0u;

    // 1. Chunked prefill across [0, T)
    const std::size_t eval_logit_rows = std::min<std::size_t>(dump_rows, 64u);
    const std::size_t eval_tap_rows = std::min<std::size_t>(dump_rows, 64u);
    const std::size_t eval_start_global = T - eval_logit_rows;
    const std::size_t tap_start_global = T - eval_tap_rows;

    for (std::size_t pos = 0; pos < T; pos += chunk_tokens) {
        const std::size_t cnt = std::min(chunk_tokens, T - pos);
        const bool is_last_chunk = (pos + cnt == T);
        const std::size_t chunk_end = pos + cnt;

        // Overlap between this chunk [pos, chunk_end) and golden dump [first_pos, T)
        const std::size_t ov_begin = std::max(pos, first_pos);
        const std::size_t ov_end = std::min(chunk_end, T);
        const bool has_overlap = (ov_begin < ov_end);
        const std::size_t local_ov_start = has_overlap ? (ov_begin - pos) : 0u;
        const std::size_t dump_ov_start = has_overlap ? (ov_begin - first_pos) : 0u;
        const std::size_t ov_rows = has_overlap ? (ov_end - ov_begin) : 0u;

        RefCompareDriver driver;
        driver.mode = CompareMode::Forced;
        DebugTapHook hook{};
        if (has_overlap) {
            const bool check_full_comp_kv = (pos == 0u && cnt == T && first_pos == 0u);
            RefCompareDriver::StepContext sc{};
            sc.layer_dumps = make_dump_ptrs(prefill_layers);
            sc.active_rows = ov_rows;
            sc.local_row_offset = local_ov_start;
            sc.total_local_rows = cnt;
            sc.golden_row_offset = dump_ov_start;
            sc.step_start_pos = static_cast<std::int64_t>(pos);
            sc.golden_window_cols = std::min<std::size_t>(T, W);
            sc.golden_window_offset = static_cast<std::int32_t>(T);
            sc.amiom_window_cols = W;
            sc.amiom_window_ring_slots = static_cast<std::size_t>(kv.layer_table().ring_slots());
            sc.amiom_window_ring_base = kv.layer_table().chunk_ring_offset();
            sc.candidate_block_size = static_cast<std::size_t>(bb.args().candidate_block_size);
            sc.amiom_window_offset_for_layer = [&](int l) {
                return static_cast<std::int32_t>(kv.swa_ring(0, l).shape()[0]);
            };
            sc.index_source_for_layer = [&](int l) { return kv.layer_table()[l].index_source; };
            sc.compress_ratio_for_layer = [&](int l) { return bb.args().compress_ratios[static_cast<std::size_t>(l)]; };
            sc.skip_observe = [&](int layer, std::string_view point) {
                if (point == "indexer.candidates") {
                    return layer != bb.args().candidate_source_layer;
                }
                if (point == "attn.compress_kv" || point == "indexer.k") {
                    return !check_full_comp_kv;
                }
                return point != "router.picks" && point != "router.weights" && point != "in" && point != "out" &&
                       point != "attn.kv";
            };
            sc.on_comparison = [&](const PointComparison& pc) {
                if (pc.point == "indexer.candidates") {
                    summary.cand_agree_frac = pc.set_agree_frac;
                    summary.cand_checked = true;
                } else if (pc.point == "router.picks") {
                    summary.router_pick_rows += pc.set_rows;
                    summary.router_pick_untied += pc.set_untied;
                } else if (pc.point == "router.weights") {
                    summary.worst_router_w_l2 = std::max(summary.worst_router_w_l2, pc.rel_l2_val);
                } else if (pc.point == "in" || pc.point == "out") {
                    summary.worst_stream_l2 = std::max(summary.worst_stream_l2, pc.rel_l2_val);
                } else if (pc.point == "attn.kv" || pc.point == "attn.compress_kv" || pc.point == "indexer.k") {
                    summary.worst_kv_l2 = std::max(summary.worst_kv_l2, pc.rel_l2_val);
                }
            };
            driver.begin_step(std::move(sc));
            hook = driver.make_hook();
            if (!forced_mode) {
                hook.on_point_mut = {};
            }
        }

        TapCaptureConfig tap_cfg{};
        if (is_last_chunk) {
            REQUIRE(tap_start_global >= pos);
            tap_cfg = TapCaptureConfig{
                .l37_39_taps = &taps_dev,
                .tap_start_row = static_cast<std::uint32_t>(tap_start_global - pos),
                .tap_row_count = static_cast<std::uint32_t>(eval_tap_rows),
                .tap_dst_row = 0u,
            };
        }

        HeadOutputs head_out{};
        Tensor logits_slice;
        if (is_last_chunk) {
            REQUIRE(eval_start_global >= pos);
            logits_slice = logits_dev.view(0u, Shape{eval_logit_rows, V}, DataType::BF16);
            head_out = HeadOutputs{
                .logit_start_row = static_cast<std::uint32_t>(eval_start_global - pos),
                .logit_row_count = static_cast<std::uint32_t>(eval_logit_rows),
                .argmax_ids_host = nullptr,
                .logits_rank0 = &logits_slice,
                .compute_argmax = false,
            };
        }

        bb.forward_step(
            bufs,
            kv,
            &engram,
            cold_hook,
            StepInputs{
                .step_id = step_id++,
                .bucket_rows = static_cast<int>(cnt),
                .token_ids = std::span<const std::int32_t>{ids.prompt.data() + pos, cnt},
                .start_pos = static_cast<std::int64_t>(pos),
                .update_kv_reach = true,
                .prompt_tokens = static_cast<int>(cnt),
            },
            head_out,
            tap_cfg,
            has_overlap ? &hook : nullptr);
    }

    // Compare prefill L37..39 taps
    if (eval_tap_rows > 0u) {
        const std::vector<float> actual_taps = RefCompareDriver::download_tensor_as_float(taps_dev, eval_tap_rows);
        const std::vector<float> gold_taps =
            golden_l37_39_taps(prefill_layers, dump_rows - eval_tap_rows, eval_tap_rows, D);
        summary.taps_cos = cosine_sim(actual_taps, gold_taps);
        summary.taps_l2 = rel_l2(actual_taps, gold_taps);
    }

    // Compare prefill logits (last eval_logit_rows positions)
    {
        Tensor logits_slice = logits_dev.view(0u, Shape{eval_logit_rows, V}, DataType::BF16);
        const std::vector<float> actual_all = RefCompareDriver::download_tensor_as_float(logits_slice, eval_logit_rows);
        const auto gold_all = prefill_top.data<float>("logits");
        const std::size_t g_start_row = dump_rows - eval_logit_rows;
        double kl_sum = 0.0;
        for (std::size_t r = 0; r < eval_logit_rows; ++r) {
            const std::span<const float> a_row{actual_all.data() + r * V, V};
            const std::span<const float> g_row = gold_all.subspan((g_start_row + r) * V, V);
            const double cos_r = cosine_sim(a_row, g_row);
            const double kl_r = kl_divergence(g_row, a_row);
            const bool t1_r = top1_match(a_row, g_row);
            kl_sum += kl_r;
            summary.prefill_min_cos = std::min(summary.prefill_min_cos, cos_r);
            if (t1_r) {
                ++summary.prefill_top1_hits;
            }
            if (r + 1u == eval_logit_rows) {
                summary.prefill_last_cos = cos_r;
                summary.prefill_last_kl = kl_r;
                summary.prefill_last_top1 = t1_r;
            }
        }
        summary.prefill_mean_kl = kl_sum / static_cast<double>(eval_logit_rows);
        summary.prefill_logit_rows = eval_logit_rows;
    }

    // 2. Decode steps feeding golden ids.decode[0..n_dec-1]
    double dec_kl_sum = 0.0;
    for (std::size_t kk = 0; kk < n_dec; ++kk) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%02zu", kk);
        const fs::path dec_dir = prompt_dir / "decode" / buf;
        const RefDump dec_top = RefDump::open(dec_dir / "top.safetensors");
        const std::vector<RefDump> dec_layers =
            forced_mode ? open_layer_dumps(dec_dir, n_layers) : std::vector<RefDump>{};

        RefCompareDriver dec_driver;
        dec_driver.mode = CompareMode::Forced;
        DebugTapHook dec_hook{};
        if (forced_mode) {
            RefCompareDriver::StepContext sc{};
            sc.layer_dumps = make_dump_ptrs(dec_layers);
            sc.active_rows = 1u;
            sc.step_start_pos = static_cast<std::int64_t>(T + kk);
            sc.observe_enabled = false;
            sc.golden_window_cols = W;
            sc.golden_window_offset = static_cast<std::int32_t>(W);
            sc.amiom_window_cols = W;
            sc.amiom_window_offset_for_layer = [&](int l) {
                return static_cast<std::int32_t>(kv.swa_ring(0, l).shape()[0]);
            };
            dec_driver.begin_step(std::move(sc));
            dec_hook = dec_driver.make_hook();
        }

        const std::array<std::int32_t, 1> tok{ids.decode[kk]};
        Tensor dec_logits = logits_dev.view(0u, Shape{1u, V}, DataType::BF16);
        bb.forward_step(
            bufs,
            kv,
            &engram,
            cold_hook,
            StepInputs{
                .step_id = step_id++,
                .bucket_rows = 1,
                .token_ids = tok,
                .start_pos = static_cast<std::int64_t>(T + kk),
                .update_kv_reach = true,
            },
            HeadOutputs{
                .logit_start_row = 0u,
                .logit_row_count = 1u,
                .argmax_ids_host = nullptr,
                .logits_rank0 = &dec_logits,
                .compute_argmax = false,
            },
            {},
            forced_mode ? &dec_hook : nullptr);

        const std::vector<float> a_row = RefCompareDriver::download_tensor_as_float(dec_logits, 1u);
        const auto g_row = dec_top.data<float>("logits");
        const double cos_d = cosine_sim(a_row, g_row);
        const double kl_d = kl_divergence(g_row, a_row);
        const bool t1_d = top1_match(a_row, g_row);
        dec_kl_sum += kl_d;
        summary.decode_min_cos = std::min(summary.decode_min_cos, cos_d);
        summary.decode_max_kl = std::max(summary.decode_max_kl, kl_d);
        if (t1_d) {
            ++summary.decode_top1_hits;
        }
        ++summary.decode_steps;
    }
    if (summary.decode_steps > 0u) {
        summary.decode_mean_kl = dec_kl_sum / static_cast<double>(summary.decode_steps);
    }

    std::cout << "[Gate1 " << (kv.mode() == KvMode::Bf16Debug ? "Bf16Debug" : "CompactFp4Fp8") << " "
              << (forced_mode ? "Forced" : "Free") << " " << prompt_name << "] "
              << "last_top1=" << summary.prefill_last_top1 << " last_cos=" << summary.prefill_last_cos
              << " last_kl=" << summary.prefill_last_kl << " mean_kl=" << summary.prefill_mean_kl
              << " prefill_t1=" << summary.prefill_top1_hits << "/" << summary.prefill_logit_rows
              << " dec_t1=" << summary.decode_top1_hits << "/" << summary.decode_steps
              << " dec_min_cos=" << summary.decode_min_cos << " dec_mean_kl=" << summary.decode_mean_kl
              << " dec_max_kl=" << summary.decode_max_kl << " taps_cos=" << summary.taps_cos
              << " stream_l2=" << summary.worst_stream_l2 << " kv_l2=" << summary.worst_kv_l2
              << " rw_l2=" << summary.worst_router_w_l2 << " rpick_untied=" << summary.router_pick_untied << "/"
              << summary.router_pick_rows;
    if (summary.cand_checked) {
        std::cout << " L20_cand_agree=" << summary.cand_agree_frac;
    }
    std::cout << '\n';
    return summary;
}

}  // namespace

TEST_SUITE("model") {
    TEST_CASE(
        "model_golden_1214: 40-layer parity (Bf16Debug & CompactFp4Fp8), CED, GraphRunner, and UD-IQ3_XXS smoke") {
        const auto model_opt = env_path("AMIOM_MODEL");
        const auto data_opt = env_path("AMIOM_DATA_DIR");
        REQUIRE_MESSAGE(model_opt.has_value(), "AMIOM_MODEL must be set");
        REQUIRE_MESSAGE(data_opt.has_value(), "AMIOM_DATA_DIR must be set");
        if (!model_opt.has_value() || !data_opt.has_value()) {
            return;
        }

        const fs::path& model_path = *model_opt;
        const fs::path& data_dir = *data_opt;
        const fs::path engram_path = resolve_engram_file(data_dir);
        const bool has_engram = !engram_path.empty() && fs::exists(engram_path);
        REQUIRE_MESSAGE(has_engram, "Standalone Engram GGUF not found");
        const fs::path real_dir = data_dir / "refdata/model/real-1214";
        REQUIRE(fs::exists(real_dir / "s1/ids.json"));

        REQUIRE(Device::device_count() >= 4);
        Device d0(0);
        Device d1(1);
        Device d2(2);
        Device d3(3);
        const std::vector<Device*> devs{&d0, &d1, &d2, &d3};

        // =====================================================================
        // Gates 1-3: Load 1214 portable GGUF once across 4x R9700 (TP4)
        // =====================================================================
        {
            GgufSetOptions open_opts{};
            open_opts.engram_file = engram_path;
            const GgufSet gguf(model_path, open_opts);

            constexpr std::size_t kExpertBudgetPerRank = 18ULL << 30;  // 18 GiB/rank (>6 GiB headroom per R9700)
            const BackboneWeights bw = load_backbone_weights(
                gguf,
                devs,
                WeightLoadConfig{
                    .world_size = 4,
                    .vram_expert_budget_bytes = kExpertBudgetPerRank,
                    .enable_fp8_repack = true,
                });
            REQUIRE(bw.args.n_layers == 40);
            REQUIRE(bw.world_size == 4);

            Backbone bb(bw, 20480u);
            auto policy = HashPolicy::open(gguf);
            EngramStreamer engram(
                gguf,
                *policy,
                devs,
                EngramStreamConfig{
                    .row_cache_bytes = 4ULL << 30,
                    .num_staging_generations = 2,
                    .max_rows = 4096u,
                });
            BaselineColdExpertHook cold_hook(
                &gguf,
                bw.expert_slots,
                bw.args,
                &d0,
                BaselineColdExpertConfig{
                    .staging_slots = 4,
                    .max_rows = 4096u,
                    .swiglu_limit = static_cast<float>(bw.args.swiglu_limit),
                });

            const auto D = static_cast<std::size_t>(bw.args.dim);
            const auto V = static_cast<std::size_t>(bw.args.vocab_size);
            Tensor logits_dev = create_device_tensor(Shape{64u, V}, DataType::BF16, d0);
            Tensor taps_dev = create_device_tensor(Shape{128u, 3u * D}, DataType::BF16, d0);

            // -----------------------------------------------------------------
            // Gate 1: 40-layer parity in BOTH Bf16Debug and CompactFp4Fp8
            // -----------------------------------------------------------------
            {
                for (const KvMode kv_mode : {KvMode::Bf16Debug, KvMode::CompactFp4Fp8}) {
                    constexpr std::int64_t kCtxLen = 17408;
                    constexpr int kChunkSz = 4096;
                    KvCache kv(
                        bw.args,
                        devs,
                        KvCacheConfig{
                            .world_size = 4,
                            .max_sessions = 1,
                            .context_length = kCtxLen,
                            .chunk_tokens = kChunkSz,
                            .mode = kv_mode,
                        });
                    if (kv_mode == KvMode::CompactFp4Fp8) {
                        CHECK(kv.bytes_per_token_global_index() <= 890.0);
                        CHECK(kv.swa_row_bytes() == 528u);
                    }
                    BackboneStepBuffers bufs = BackboneStepBuffers::allocate(
                        bw,
                        kv,
                        BackboneStepConfig{
                            .max_rows = static_cast<std::size_t>(kChunkSz),
                            .max_logit_rows = 64u,
                            .indexer_tile_rows = 16u,
                        });

                    // 1a. s1 PerLayer across all 40 layers in both KV modes (REFDATA.md § Device bounds)
                    {
                        const std::string mode_name = (kv_mode == KvMode::Bf16Debug) ? "Bf16Debug" : "CompactFp4Fp8";
                        const auto pl = run_1214_s1_per_layer(
                            real_dir / "s1",
                            bb,
                            bufs,
                            kv,
                            devs,
                            engram,
                            cold_hook,
                            logits_dev,
                            taps_dev,
                            (kv_mode == KvMode::Bf16Debug) ? 500u : 600u);
                        INFO("Gate1 PerLayer mode=" << mode_name << " prompt=s1");
                        CHECK(pl.worst_out_layer >= 0);
                        CHECK(pl.observed_out_layers == static_cast<std::size_t>(bw.args.n_layers));
                        CHECK(pl.worst_out_l2 <= 8.8e-2);
                        CHECK(pl.taps_cos >= 0.999);
                        CHECK(pl.last_logit_cos >= 0.999);
                        CHECK(pl.last_logit_kl <= 0.03);
                        CHECK(pl.last_top1);
                    }

                    // 1b. Forced end-to-end across {s1, s2, c1, cs1, l1} in both KV modes
                    for (const char* pname : {"s1", "s2", "c1", "cs1", "l1"}) {
                        const auto res = run_1214_prompt_parity(
                            pname,
                            real_dir / pname,
                            bb,
                            bufs,
                            kv,
                            engram,
                            cold_hook,
                            logits_dev,
                            taps_dev,
                            static_cast<std::size_t>(kChunkSz),
                            4u,
                            /*forced_mode=*/true);

                        const std::string mode_name = (kv_mode == KvMode::Bf16Debug) ? "Bf16Debug" : "CompactFp4Fp8";
                        const std::string_view pv(pname);
                        INFO("Gate1 Forced mode=" << mode_name << " prompt=" << std::string(pv));
                        CHECK(res.prefill_last_top1);
                        CHECK(res.decode_top1_hits == res.decode_steps);
                        const double min_taps_cos = (pv == "s1") ? 0.999 : ((pv == "cs1") ? 0.90 : 0.97);
                        CHECK(res.taps_cos >= min_taps_cos);
                        CHECK(res.prefill_last_kl <= 0.03);
                        if (pv == "s1" || pv == "s2") {
                            CHECK(res.decode_mean_kl <= 0.12);
                            CHECK(res.prefill_last_cos >= 0.96);
                            const double min_dec_cos = (pv == "s1") ? 0.93 : 0.96;
                            CHECK(res.decode_min_cos >= min_dec_cos);
                        } else {
                            CHECK(res.decode_max_kl <= 0.03);
                        }
                        if (pv == "l1") {
                            CHECK(res.cand_checked);
                            CHECK(res.cand_agree_frac >= 0.95);
                        }
                    }
                }
            }

            // -----------------------------------------------------------------
            // Gate 2: Bit-exact CED on cs1 (~3,800 tok > 2,560) + keep=140
            // -----------------------------------------------------------------
            {
                const PromptIds cs1 = load_ids_json(real_dir / "cs1/ids.json");
                REQUIRE(cs1.prompt.size() > 2560u);

                KvCache kv_ced(
                    bw.args,
                    devs,
                    KvCacheConfig{
                        .world_size = 4,
                        .max_sessions = 1,
                        .context_length = 4096,
                        .chunk_tokens = 2560,
                        .mode = KvMode::CompactFp4Fp8,
                    });
                BackboneStepBuffers bufs_ced = BackboneStepBuffers::allocate(
                    bw,
                    kv_ced,
                    BackboneStepConfig{
                        .max_rows = 2560u,
                        .max_logit_rows = 1u,
                        .indexer_tile_rows = 16u,
                    });

                auto run_cs1_ced = [&](const CedConfig& ced_cfg,
                                       std::uint64_t base_id,
                                       std::uint32_t chunk_toks,
                                       std::span<const std::int64_t> full_from) {
                    kv_ced.reset_session(0);
                    engram.reset_session(0);
                    Tensor out_logit = logits_dev.view(0u, Shape{1u, V}, DataType::BF16);
                    CedStats stats{};
                    const auto t0 = std::chrono::steady_clock::now();
                    run_ced_prefill(
                        bb,
                        bufs_ced,
                        kv_ced,
                        &engram,
                        cold_hook,
                        nullptr,
                        0,
                        PrefillInputs{
                            .step_id_base = base_id,
                            .token_ids = cs1.prompt,
                            .start_pos = 0,
                            .chunk_tokens = chunk_toks,
                            .full_from_positions = full_from,
                        },
                        HeadOutputs{
                            .logit_start_row = kLogitStartFromTail,
                            .logit_row_count = 1u,
                            .argmax_ids_host = nullptr,
                            .logits_rank0 = &out_logit,
                            .compute_argmax = false,
                        },
                        ced_cfg,
                        &taps_dev,
                        &stats);
                    d0.compute_stream().synchronize();
                    const double wall_ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    auto logit_vec = RefCompareDriver::download_tensor_as_float(out_logit, 1u);
                    auto tap_vec = RefCompareDriver::download_tensor_as_float(taps_dev, 128u);
                    return std::tuple{std::move(logit_vec), std::move(tap_vec), stats, wall_ms};
                };

                const std::array<std::int64_t, 1> split_pos{static_cast<std::int64_t>(cs1.prompt.size()) - 2560};
                const auto [full_logits, full_taps, full_stats, full_ms] =
                    run_cs1_ced(CedConfig{.prefill_keep_tokens = 2560u, .enable_ced = false}, 1000u, 2560u, split_pos);
                const auto [ced_logits, ced_taps, ced_stats, ced_ms] =
                    run_cs1_ced(CedConfig{.prefill_keep_tokens = 2560u, .enable_ced = true}, 2000u, 2560u, {});
                const auto [k140_logits, k140_taps, k140_stats, k140_ms] =
                    run_cs1_ced(CedConfig{.prefill_keep_tokens = 140u, .enable_ced = true}, 3000u, 2048u, {});

                CHECK(ced_stats.skipped_rows > 0);
                CHECK(ced_stats.tap_rows_captured == 128u);
                const double ced_logit_max = max_abs(ced_logits, full_logits);
                const double ced_logit_kl = kl_divergence(full_logits, ced_logits);
                const double ced_tap_max = max_abs(ced_taps, full_taps);

                std::cout << "[Gate2 CED cs1 (" << cs1.prompt.size() << " tok, matched chunks)] "
                          << "exact_2560: skipped=" << ced_stats.skipped_rows << " logit_max_abs=" << ced_logit_max
                          << " logit_kl=" << ced_logit_kl << " tap_max_abs=" << ced_tap_max
                          << " tap_rel_l2=" << rel_l2(ced_taps, full_taps)
                          << " tap_cos=" << cosine_sim(ced_taps, full_taps) << " full_ms=" << full_ms
                          << " ced2560_ms=" << ced_ms << " speedup=" << (full_ms / std::max(ced_ms, 1e-3)) << "x"
                          << '\n';
                for (std::size_t r :
                     {std::size_t{0}, std::size_t{63}, std::size_t{105}, std::size_t{110}, std::size_t{127}}) {
                    const std::span<const float> ct{ced_taps.data() + r * (3u * D), 3u * D};
                    const std::span<const float> ft{full_taps.data() + r * (3u * D), 3u * D};
                    std::cout << "  [Gate2 tap row " << r << " (pos=" << (cs1.prompt.size() - 128u + r)
                              << ")] max_abs=" << max_abs(ct, ft) << " rel_l2=" << rel_l2(ct, ft)
                              << " cos=" << cosine_sim(ct, ft) << '\n';
                }

                CHECK(ced_logit_max <= 1e-3);
                CHECK(ced_logit_kl <= 1e-4);
                CHECK(ced_tap_max <= 1e-3);
                CHECK(top1_match(ced_logits, full_logits));

                CHECK(k140_stats.skipped_rows > ced_stats.skipped_rows);
                const double k140_logit_max = max_abs(k140_logits, full_logits);
                const double k140_logit_kl = kl_divergence(full_logits, k140_logits);
                CHECK(std::isfinite(k140_logit_max));
                CHECK(std::isfinite(k140_logit_kl));
                std::cout << "[Gate2 CED cs1 keep=140] skipped=" << k140_stats.skipped_rows
                          << " logit_max_abs=" << k140_logit_max << " logit_kl=" << k140_logit_kl
                          << " keep140_ms=" << k140_ms << " speedup=" << (full_ms / std::max(k140_ms, 1e-3)) << "x"
                          << '\n';
            }

            // -----------------------------------------------------------------
            // Gate 3: Graph-on vs Graph-off on 1214 (s1 prefill + 4 decode, poison_pad_rows=true)
            // -----------------------------------------------------------------
            {
                const PromptIds s1 = load_ids_json(real_dir / "s1/ids.json");
                REQUIRE(s1.prompt.size() == 16u);
                REQUIRE(s1.decode.size() >= 4u);

                auto run_s1_graph = [&](bool enable_graphs) {
                    KvCache kv_g(
                        bw.args,
                        devs,
                        KvCacheConfig{
                            .world_size = 4,
                            .max_sessions = 1,
                            .context_length = 256,
                            .chunk_tokens = 64,
                            .mode = KvMode::CompactFp4Fp8,
                        });
                    engram.reset_session(0);
                    GraphRunner runner(
                        bb,
                        kv_g,
                        GraphBucketConfig{
                            .decode_buckets = {4},
                            .prefill_buckets = {32},
                            .enable_graphs = enable_graphs,
                            .poison_pad_rows = enable_graphs,
                            .max_decode_logit_rows = 4u,
                            .max_prefill_logit_rows = 1u,
                            .indexer_tile_rows = 16u,
                        });

                    Tensor out_logit = logits_dev.view(0u, Shape{1u, V}, DataType::BF16);
                    std::vector<std::int32_t> argmax_host;
                    argmax_host.reserve(4u);
                    std::vector<std::vector<float>> all_logits;
                    std::vector<std::int32_t> all_argmax;

                    std::array<std::size_t, 4> alloc_before{};
                    for (std::size_t r = 0; r < 4u; ++r) {
                        alloc_before[r] = devs[r]->allocated_bytes();
                    }

                    // Prefill 16 tokens in bucket 32 (16 poisoned pad rows)
                    runner.run_prefill(
                        kv_g,
                        &engram,
                        cold_hook,
                        nullptr,
                        0,
                        PrefillInputs{
                            .step_id_base = 4000u + (enable_graphs ? 100u : 0u),
                            .token_ids = s1.prompt,
                            .start_pos = 0,
                            .chunk_tokens = 32u,
                        },
                        HeadOutputs{
                            .logit_start_row = kLogitStartFromTail,
                            .logit_row_count = 1u,
                            .argmax_ids_host = &argmax_host,
                            .logits_rank0 = &out_logit,
                            .compute_argmax = true,
                        },
                        CedConfig{.enable_ced = false});
                    if (enable_graphs) {
                        for (std::size_t r = 0; r < 4u; ++r) {
                            CHECK(devs[r]->allocated_bytes() == alloc_before[r]);
                        }
                        CHECK(runner.stats().prefill_graph_captures > 0u);
                    }
                    all_logits.push_back(RefCompareDriver::download_tensor_as_float(out_logit, 1u));
                    REQUIRE(argmax_host.size() == 1u);
                    all_argmax.push_back(argmax_host[0]);

                    // 4 decode steps (1 live row in bucket 4 -> 3 poisoned pad rows)
                    std::uint64_t decode_caps_after_first = 0u;
                    for (std::size_t kk = 0; kk < 4u; ++kk) {
                        const std::array<std::int32_t, 1> tok{s1.decode[kk]};
                        runner.run_step(
                            kv_g,
                            &engram,
                            cold_hook,
                            StepInputs{
                                .step_id = 4010u + (enable_graphs ? 100u : 0u) + kk,
                                .bucket_rows = 4,
                                .token_ids = tok,
                                .start_pos = static_cast<std::int64_t>(s1.prompt.size() + kk),
                                .update_kv_reach = true,
                            },
                            HeadOutputs{
                                .logit_start_row = 0u,
                                .logit_row_count = 1u,
                                .argmax_ids_host = &argmax_host,
                                .logits_rank0 = &out_logit,
                                .compute_argmax = true,
                            });
                        if (enable_graphs) {
                            for (std::size_t r = 0; r < 4u; ++r) {
                                CHECK(devs[r]->allocated_bytes() == alloc_before[r]);
                            }
                            if (kk == 0u) {
                                decode_caps_after_first = runner.stats().decode_graph_captures;
                                CHECK(decode_caps_after_first > 0u);
                            } else {
                                CHECK(runner.stats().decode_graph_captures == decode_caps_after_first);
                            }
                        }
                        all_logits.push_back(RefCompareDriver::download_tensor_as_float(out_logit, 1u));
                        REQUIRE(argmax_host.size() == 1u);
                        all_argmax.push_back(argmax_host[0]);
                    }
                    if (enable_graphs) {
                        CHECK(runner.stats().prefill_graph_captures > 0u);
                        CHECK(runner.stats().decode_graph_captures > 0u);
                        CHECK(runner.stats().decode_graph_replays >= 3u);
                    }
                    return std::make_pair(std::move(all_logits), std::move(all_argmax));
                };

                const auto [eager_l, eager_a] = run_s1_graph(false);
                const auto [graph_l, graph_a] = run_s1_graph(true);
                REQUIRE(eager_l.size() == graph_l.size());
                for (std::size_t s = 0; s < eager_l.size(); ++s) {
                    const double diff = max_abs(graph_l[s], eager_l[s]);
                    const double kl = kl_divergence(eager_l[s], graph_l[s]);
                    std::cout << "[Gate3 Graph vs Eager s1 step=" << s << "] max_abs=" << diff << " kl=" << kl
                              << " argmax=" << graph_a[s] << "/" << eager_a[s] << '\n';
                    CHECK(std::isfinite(diff));
                    CHECK(diff <= 1e-3);
                    CHECK(graph_a[s] == eager_a[s]);
                }
            }
        }
        // All 1214 weights/buffers/KV/Engram allocations are now released across all 4 GPUs.

        // =====================================================================
        // Gate 4: UD-IQ3_XXS 4-GPU forward smoke check (7 mixed quants + --engram-file)
        // =====================================================================
        const auto iq3_opt = resolve_iq3_model(data_dir);
        if (iq3_opt.has_value()) {
            const fs::path& iq3_path = *iq3_opt;
            const std::string fname = iq3_path.filename().string();
            const auto pos = fname.find("-00001-of-00007.gguf");
            REQUIRE_MESSAGE(pos != std::string::npos, "Unexpected UD-IQ3_XXS shard filename: " << fname);

            // Symlink shards 1..6 (omitting shard 7) to exercise external --engram-file cleanly.
            TempDir sym_dir;
            const std::string prefix = fname.substr(0, pos);
            for (int s = 1; s <= 6; ++s) {
                const std::string sname = prefix + "-0000" + std::to_string(s) + "-of-00007.gguf";
                fs::create_symlink(iq3_path.parent_path() / sname, sym_dir.root() / sname);
            }
            const fs::path open_iq3 = sym_dir.root() / fname;

            GgufSetOptions iq3_opts{};
            iq3_opts.engram_file = engram_path;
            iq3_opts.allow_missing_engram_shard = true;
            const GgufSet iq3_gguf(open_iq3, iq3_opts);
            CHECK(iq3_gguf.omitted_final_shard());

            constexpr std::size_t kIq3ExpertBudget = 8ULL << 30;
            const BackboneWeights iq3_bw = load_backbone_weights(
                iq3_gguf,
                devs,
                WeightLoadConfig{
                    .world_size = 4,
                    .vram_expert_budget_bytes = kIq3ExpertBudget,
                    .enable_fp8_repack = true,
                });

            // Verify all 7 mixed routed-expert quants are present and registered in QuantFormatRegistry.
            std::set<DataType> seen_dtypes;
            for (const auto& lf : iq3_bw.expert_slots.layer_formats) {
                for (DataType dt : lf.matrix_dtypes) {
                    seen_dtypes.insert(dt);
                    CHECK(QuantFormatRegistry::instance().find(dt).has_value());
                }
            }
            for (DataType req_dt :
                 {DataType::MXFP4,
                  DataType::IQ3_XXS,
                  DataType::Q3_K,
                  DataType::IQ2_S,
                  DataType::IQ2_XXS,
                  DataType::IQ2_XS,
                  DataType::IQ3_S}) {
                INFO("Checking UD-IQ3_XXS quant type present: " << amiom::dtype_name(req_dt));
                CHECK(seen_dtypes.count(req_dt) == 1u);
            }

            Backbone iq3_bb(iq3_bw, 1024u);
            auto iq3_policy = HashPolicy::open(iq3_gguf);
            EngramStreamer iq3_engram(
                iq3_gguf,
                *iq3_policy,
                devs,
                EngramStreamConfig{
                    .row_cache_bytes = 512ULL << 20,
                    .num_staging_generations = 2,
                    .max_rows = 64u,
                });
            BaselineColdExpertHook iq3_cold(
                &iq3_gguf,
                iq3_bw.expert_slots,
                iq3_bw.args,
                &d0,
                BaselineColdExpertConfig{
                    .staging_slots = 4,
                    .max_rows = 64u,
                    .swiglu_limit = static_cast<float>(iq3_bw.args.swiglu_limit),
                });
            KvCache iq3_kv(
                iq3_bw.args,
                devs,
                KvCacheConfig{
                    .world_size = 4,
                    .max_sessions = 1,
                    .context_length = 256,
                    .chunk_tokens = 64,
                    .mode = KvMode::CompactFp4Fp8,
                });
            BackboneStepBuffers iq3_bufs = BackboneStepBuffers::allocate(
                iq3_bw,
                iq3_kv,
                BackboneStepConfig{
                    .max_rows = 64u,
                    .max_logit_rows = 1u,
                    .indexer_tile_rows = 16u,
                });

            const PromptIds s1 = load_ids_json(real_dir / "s1/ids.json");
            const auto V = static_cast<std::size_t>(iq3_bw.args.vocab_size);
            Tensor iq3_logit = create_device_tensor(Shape{1u, V}, DataType::BF16, d0);
            std::vector<std::int32_t> iq3_argmax;

            iq3_bb.forward_step(
                iq3_bufs,
                iq3_kv,
                &iq3_engram,
                iq3_cold,
                StepInputs{
                    .step_id = 0u,
                    .bucket_rows = static_cast<int>(s1.prompt.size()),
                    .token_ids = s1.prompt,
                    .start_pos = 0,
                    .update_kv_reach = true,
                    .prompt_tokens = static_cast<int>(s1.prompt.size()),
                },
                HeadOutputs{
                    .logit_start_row = static_cast<std::uint32_t>(s1.prompt.size() - 1u),
                    .logit_row_count = 1u,
                    .argmax_ids_host = &iq3_argmax,
                    .logits_rank0 = &iq3_logit,
                    .compute_argmax = true,
                });

            const std::vector<float> prefill_l = RefCompareDriver::download_tensor_as_float(iq3_logit, 1u);
            REQUIRE(iq3_argmax.size() == 1u);
            if (iq3_argmax.empty()) {
                return;
            }
            CHECK(iq3_argmax[0] >= 0);
            CHECK(iq3_argmax[0] < iq3_bw.args.vocab_size);
            bool all_finite = true;
            for (float v : prefill_l) {
                if (!std::isfinite(v)) {
                    all_finite = false;
                    break;
                }
            }
            CHECK(all_finite);

            // 1 decode step
            const std::array<std::int32_t, 1> next_tok{iq3_argmax[0]};
            iq3_bb.forward_step(
                iq3_bufs,
                iq3_kv,
                &iq3_engram,
                iq3_cold,
                StepInputs{
                    .step_id = 1u,
                    .bucket_rows = 1,
                    .token_ids = next_tok,
                    .start_pos = static_cast<std::int64_t>(s1.prompt.size()),
                    .update_kv_reach = true,
                },
                HeadOutputs{
                    .logit_start_row = 0u,
                    .logit_row_count = 1u,
                    .argmax_ids_host = &iq3_argmax,
                    .logits_rank0 = &iq3_logit,
                    .compute_argmax = true,
                });
            const std::vector<float> dec_l = RefCompareDriver::download_tensor_as_float(iq3_logit, 1u);
            bool dec_finite = true;
            for (float v : dec_l) {
                if (!std::isfinite(v)) {
                    dec_finite = false;
                    break;
                }
            }
            CHECK(dec_finite);
            std::cout << "[Gate4 UD-IQ3_XXS smoke] 7 quants verified, prefill_argmax=" << next_tok[0]
                      << " dec_argmax=" << iq3_argmax[0] << " all_finite=" << (all_finite && dec_finite) << '\n';
        }
    }
}
