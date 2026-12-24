// SPDX-License-Identifier: Apache-2.0

// 1-GPU DeviceBackend end-to-end test (device_engine_backend, LABEL device GPUS 1):
// exercises DeviceBackend directly and through Engine on a self-contained synthetic 4-layer
// DS4.1-geometry GGUF (< 5 MiB; ~63.6 MiB total process writes including ~60 MiB ROCm amd_comgr
// hipBLASLt JIT compilation into $TMPDIR/comgr-*, within docs/TESTING_MANUAL.md's 64 MiB cap):
// generate, score (with start), count, cancel (live/queued + unknown_cancel), cache.* (stats/get/
// put/delete + Prompt Cache restore via read_point/restore + direct read_rows/write_rows round-trip),
// prefill.keep_tokens, drafter, Reproducible Mode bit-exact repeat, additive ready/stats/diag
// telemetry, and 0 B per-step Device::allocated_bytes() growth during decode replay.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <streambuf>
#include <string>
#include <thread>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/engine/codec.hpp"
#include "amiom/engine/config.hpp"
#include "amiom/engine/device_backend.hpp"
#include "amiom/engine/engine.hpp"
#include "amiom/engine/watchdog.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/ops/moe_ggml_quants.hpp"
#include "amiom/ops/moe_mxfp4.hpp"
#include "amiom/protocol/event.hpp"
#include "engine/vram_estimate.hpp"
#include "gguf_writer.hpp"
#include "models/deepseek/kv_policy.hpp"
#include "temp_dir.hpp"
#include "tokenizer/unicode.h"

namespace {

using amiom::BFloat16;
using amiom::engine::Config;
using amiom::engine::ConfigOptions;
using amiom::engine::DeviceBackend;
using amiom::engine::Engine;
using amiom::engine::Notices;
using amiom::engine::Part;
using amiom::engine::PartKind;
using amiom::engine::SampleRow;
using amiom::gguf::Type;
using amiom::test::GgufWriter;
using amiom::test::TempDir;
using nlohmann::json;

struct QuietNotices final : Notices {
    std::vector<json> ledgers;
    std::vector<json> diags;
    std::vector<std::string> warnings;
    bool cache_loaded_called = false;
    bool host_loaded_called = false;
    std::thread::id expected_step_tid{};
    std::atomic<int> progress_marks{0};
    std::atomic<bool> wrong_thread{false};

    void warning(std::string_view code, std::string_view message) override {
        warnings.push_back(std::string(code) + ": " + std::string(message));
    }
    void cache_loaded(double, std::uint32_t, std::uint32_t) override { cache_loaded_called = true; }
    void host_cache_loaded(const amiom::HostCacheLoadReport&) override { host_loaded_called = true; }
    void diag(const json& fields) override { diags.push_back(fields); }
    void memory_ledger(const json& fields) override { ledgers.push_back(fields); }
    void step_progress() override {
        if (expected_step_tid != std::thread::id{} && std::this_thread::get_id() != expected_step_tid) {
            wrong_thread.store(true, std::memory_order_release);
        }
        progress_marks.fetch_add(1, std::memory_order_acq_rel);
    }
};

struct SlowProgressNotices final : Notices {
    Notices& inner;
    std::thread::id expected_step_tid;
    int sleep_count = 7;
    std::chrono::milliseconds sleep_each{200};
    std::atomic<int> marks{0};
    std::atomic<bool> wrong_thread{false};

    SlowProgressNotices(Notices& inner_in, std::thread::id step_tid) : inner(inner_in), expected_step_tid(step_tid) {}

    void warning(std::string_view code, std::string_view message) override { inner.warning(code, message); }
    void cache_loaded(double ms, std::uint32_t experts, std::uint32_t failed) override {
        inner.cache_loaded(ms, experts, failed);
    }
    void host_cache_loaded(const amiom::HostCacheLoadReport& r) override { inner.host_cache_loaded(r); }
    void diag(const json& fields) override { inner.diag(fields); }
    void memory_ledger(const json& fields) override { inner.memory_ledger(fields); }
    void step_progress() override {
        if (std::this_thread::get_id() != expected_step_tid) {
            wrong_thread.store(true, std::memory_order_release);
        }
        const int n = marks.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (n <= sleep_count) {
            std::this_thread::sleep_for(sleep_each);
        }
        inner.step_progress();
    }
};

std::vector<std::byte> make_f32_payload(std::size_t n, float val) {
    std::vector<std::byte> out(n * sizeof(float));
    for (std::size_t i = 0; i < n; ++i) {
        std::memcpy(out.data() + i * sizeof(float), &val, sizeof(float));
    }
    return out;
}

std::vector<std::byte> make_bf16_payload(std::size_t n, float scale, int seed) {
    std::vector<std::byte> out(n * 2u);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t h = static_cast<std::uint32_t>(
            (i * 2654435761ULL) ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(seed)) * 2246822519ULL));
        const float v = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * scale;
        const std::uint16_t bits = BFloat16::from_float_rne(v).bits;
        std::memcpy(out.data() + i * 2u, &bits, 2u);
    }
    return out;
}

std::vector<std::byte> make_mxfp4_payload(std::size_t rows, std::size_t cols, std::size_t experts, int seed) {
    const std::size_t blocks_per_row = cols / 32u;
    const std::size_t total_blocks = experts * rows * blocks_per_row;
    std::vector<std::byte> buf(total_blocks * 17u);
    for (std::size_t b = 0; b < total_blocks; ++b) {
        std::byte* p = buf.data() + b * 17u;
        p[0] = static_cast<std::byte>(122u + ((b + static_cast<std::size_t>(seed)) % 3u));
        for (std::size_t i = 0; i < 16u; ++i) {
            const std::uint8_t lo =
                static_cast<std::uint8_t>((b * 7u + i * 3u + static_cast<std::size_t>(seed)) & 0x0Fu);
            const std::uint8_t hi =
                static_cast<std::uint8_t>((b * 11u + i * 5u + static_cast<std::size_t>(seed) + 1u) & 0x0Fu);
            p[1u + i] = static_cast<std::byte>((hi << 4u) | lo);
        }
    }
    return buf;
}

// Writes a compact (< 5 MiB) 4-layer DS4.1-geometry synthetic GGUF with GPT-2 byte tokenizer.
std::filesystem::path write_tiny_ds41_gguf(const std::filesystem::path& path) {
    constexpr std::size_t kVocab = 264;
    constexpr std::size_t kDim = 64;
    constexpr std::size_t kLayers = 4;
    constexpr std::size_t kHeads = 2;
    constexpr std::size_t kHeadDim = 512;
    constexpr std::size_t kQLora = 32;
    constexpr std::size_t kOGroups = 2;
    constexpr std::size_t kOLora = 32;
    constexpr std::size_t kGroupIn = (kHeads / kOGroups) * kHeadDim;  // 512
    constexpr std::size_t kIdxHeads = 32;
    constexpr std::size_t kIdxHeadDim = 128;
    constexpr std::size_t kExperts = 4;
    constexpr std::size_t kInter = 64;
    constexpr std::size_t kHcMult = 4;
    constexpr std::size_t kHcMix = kHcMult * (kHcMult + 2u);  // 24

    GgufWriter w;
    w.add_string("general.architecture", "deepseek41");
    w.add_u32("deepseek41.vocab_size", static_cast<std::uint32_t>(kVocab));
    w.add_u32("deepseek41.embedding_length", static_cast<std::uint32_t>(kDim));
    w.add_u32("deepseek41.block_count", static_cast<std::uint32_t>(kLayers));
    w.add_u32("deepseek41.attention.head_count", static_cast<std::uint32_t>(kHeads));
    w.add_u32("deepseek41.attention.key_length", static_cast<std::uint32_t>(kHeadDim));
    w.add_u32("deepseek41.attention.q_lora_rank", static_cast<std::uint32_t>(kQLora));
    w.add_u32("deepseek41.attention.output_group_count", static_cast<std::uint32_t>(kOGroups));
    w.add_u32("deepseek41.attention.output_lora_rank", static_cast<std::uint32_t>(kOLora));
    w.add_u32("deepseek41.attention.sliding_window", 128);
    w.add_u32("deepseek41.attention.indexer.head_count", static_cast<std::uint32_t>(kIdxHeads));
    w.add_u32("deepseek41.attention.indexer.key_length", static_cast<std::uint32_t>(kIdxHeadDim));
    const std::array<std::int32_t, 4> ratios{0, 2, 1, 1};
    w.add_array_i32("deepseek41.attention.compress_ratios", ratios);
    const std::array<std::int32_t, 2> kv_sources{1, 2};
    const std::array<std::int32_t, 2> idx_sources{1, 2};
    w.add_array_i32("deepseek41.kv_source_layer_ids", kv_sources);
    w.add_array_i32("deepseek41.index_source_layer_ids", idx_sources);
    w.add_u32("deepseek41.attention.candidate_source_layer_id", 2);
    w.add_u32("deepseek41.expert_count", static_cast<std::uint32_t>(kExperts));
    w.add_u32("deepseek41.expert_used_count", 2);
    w.add_f32("deepseek41.expert_weights_scale", 1.5f);
    w.add_u32("deepseek41.expert_feed_forward_length", static_cast<std::uint32_t>(kInter));
    const std::array<float, 4> clamps{10.0f, 10.0f, 10.0f, 10.0f};
    w.add_array_f32("deepseek41.swiglu_clamp_shexp", clamps);
    w.add_array_i32("deepseek41.engram.layer_ids", {});
    w.add_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-20f);
    w.add_f32("deepseek41.hyper_connection.epsilon", 1e-6f);
    w.add_u32("deepseek41.hyper_connection.count", static_cast<std::uint32_t>(kHcMult));
    w.add_u32("deepseek41.hyper_connection.sinkhorn_iterations", 20);
    w.add_u32("deepseek41.rope.dimension_count", 64);
    w.add_u32("deepseek41.rope.scaling.original_context_length", 65536);
    w.add_f32("deepseek41.rope.freq_base", 10000.0f);
    w.add_f32("deepseek41.attention.compress_rope_freq_base", 160000.0f);
    w.add_f32("deepseek41.rope.scaling.factor", 16.0f);
    w.add_f32("deepseek41.rope.scaling.yarn_beta_fast", 32.0f);
    w.add_f32("deepseek41.rope.scaling.yarn_beta_slow", 1.0f);

    // Minimal GPT-2 byte tokenizer (264 tokens).
    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    tokens.reserve(kVocab);
    types.reserve(kVocab);
    for (int b = 0; b < 256; ++b) {
        tokens.push_back(amiom::tokenizer_detail::unicode_byte_to_utf8(static_cast<std::uint8_t>(b)));
        types.push_back(1);
    }
    for (const char* t : {"ab", "abc", "Ġt", "he", "Ġthe"}) {
        tokens.emplace_back(t);
        types.push_back(1);
    }
    tokens.emplace_back("<｜begin▁of▁sentence｜>");
    types.push_back(3);
    tokens.emplace_back("<｜end▁of▁sentence｜>");
    types.push_back(3);
    tokens.emplace_back("<think>");
    types.push_back(4);

    w.add_string("tokenizer.ggml.model", "gpt2");
    w.add_string("tokenizer.ggml.pre", "joyai-llm");
    w.add_array_string("tokenizer.ggml.tokens", tokens);
    w.add_array_i32("tokenizer.ggml.token_type", types);
    const std::vector<std::string> merges{"a b", "ab c", "Ġ t", "h e", "Ġt he"};
    w.add_array_string("tokenizer.ggml.merges", merges);
    w.add_u32("tokenizer.ggml.bos_token_id", 261);
    w.add_u32("tokenizer.ggml.eos_token_id", 262);

    // Global tensors.
    w.add_tensor("token_embd.weight", Type::BF16, {kDim, kVocab}, make_bf16_payload(kDim * kVocab, 0.05f, 1));
    w.add_tensor("output_norm.weight", Type::F32, {kDim}, make_f32_payload(kDim, 1.0f));
    w.add_tensor("output.weight", Type::BF16, {kDim, kVocab}, make_bf16_payload(kDim * kVocab, 0.05f, 2));

    for (std::uint32_t l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const int s = static_cast<int>(l + 10);
        w.add_tensor(p + "attn_norm.weight", Type::F32, {kDim}, make_f32_payload(kDim, 1.0f));
        w.add_tensor(p + "attn_q_a_norm.weight", Type::F32, {kQLora}, make_f32_payload(kQLora, 1.0f));
        w.add_tensor(p + "attn_kv_a_norm.weight", Type::F32, {kHeadDim}, make_f32_payload(kHeadDim, 1.0f));
        w.add_tensor(p + "ffn_norm.weight", Type::F32, {kDim}, make_f32_payload(kDim, 1.0f));
        w.add_tensor(p + "attn_sinks.weight", Type::F32, {kHeads}, make_f32_payload(kHeads, 0.1f));

        w.add_tensor(p + "attn_q_a.weight", Type::BF16, {kDim, kQLora}, make_bf16_payload(kDim * kQLora, 0.03f, s + 1));
        w.add_tensor(
            p + "attn_q_b.weight",
            Type::BF16,
            {kQLora, kHeads * kHeadDim},
            make_bf16_payload(kQLora * kHeads * kHeadDim, 0.02f, s + 2));
        w.add_tensor(
            p + "attn_kv.weight", Type::BF16, {kDim, kHeadDim}, make_bf16_payload(kDim * kHeadDim, 0.03f, s + 3));
        w.add_tensor(
            p + "attn_output_a.weight",
            Type::BF16,
            {kGroupIn, kOLora, kOGroups},
            make_bf16_payload(kGroupIn * kOLora * kOGroups, 0.02f, s + 4));
        w.add_tensor(
            p + "attn_output_b.weight",
            Type::BF16,
            {kOGroups * kOLora, kDim},
            make_bf16_payload(kOGroups * kOLora * kDim, 0.03f, s + 5));

        if (l == 1 || l == 2) {
            w.add_tensor(p + "attn_compressor_norm.weight", Type::F32, {kHeadDim}, make_f32_payload(kHeadDim, 1.0f));
            w.add_tensor(
                p + "attn_compressor_kv.weight",
                Type::BF16,
                {kDim, kHeadDim},
                make_bf16_payload(kDim * kHeadDim, 0.03f, s + 6));
            if (l == 1) {
                w.add_tensor(
                    p + "attn_compressor_gate.weight",
                    Type::BF16,
                    {kDim, kHeadDim},
                    make_bf16_payload(kDim * kHeadDim, 0.03f, s + 7));
            }
            w.add_tensor(
                p + "indexer.attn_k.weight",
                Type::BF16,
                {kHeadDim, kIdxHeadDim},
                make_bf16_payload(kHeadDim * kIdxHeadDim, 0.03f, s + 8));
            w.add_tensor(p + "indexer.k_norm.weight", Type::F32, {kIdxHeadDim}, make_f32_payload(kIdxHeadDim, 1.0f));
        }
        if (l == 1 || l == 2 || l == 3) {
            w.add_tensor(
                p + "indexer.attn_q_b.weight",
                Type::BF16,
                {kQLora, kIdxHeads * kIdxHeadDim},
                make_bf16_payload(kQLora * kIdxHeads * kIdxHeadDim, 0.02f, s + 9));
            w.add_tensor(
                p + "indexer.proj.weight",
                Type::BF16,
                {kDim, kIdxHeads},
                make_bf16_payload(kDim * kIdxHeads, 0.03f, s + 10));
        }

        // 4-stream mHC
        w.add_tensor(
            p + "hc_attn_fn.weight",
            Type::F32,
            {kHcMult * kDim, kHcMix},
            make_f32_payload(kHcMult * kDim * kHcMix, 0.001f));
        w.add_tensor(p + "hc_attn_base.weight", Type::F32, {kHcMix}, make_f32_payload(kHcMix, 0.0f));
        w.add_tensor(p + "hc_attn_scale.weight", Type::F32, {3}, make_f32_payload(3, 0.01f));
        w.add_tensor(
            p + "hc_ffn_fn.weight",
            Type::F32,
            {kHcMult * kDim, kHcMix},
            make_f32_payload(kHcMult * kDim * kHcMix, 0.001f));
        w.add_tensor(p + "hc_ffn_base.weight", Type::F32, {kHcMix}, make_f32_payload(kHcMix, 0.0f));
        w.add_tensor(p + "hc_ffn_scale.weight", Type::F32, {3}, make_f32_payload(3, 0.01f));

        // Router & Shared Expert
        w.add_tensor(
            p + "ffn_gate_inp.weight", Type::BF16, {kDim, kExperts}, make_bf16_payload(kDim * kExperts, 0.05f, s + 11));
        w.add_tensor(p + "exp_probs_b.bias", Type::F32, {kExperts}, make_f32_payload(kExperts, 0.0f));
        w.add_tensor(
            p + "ffn_gate_shexp.weight", Type::BF16, {kDim, kInter}, make_bf16_payload(kDim * kInter, 0.03f, s + 12));
        w.add_tensor(
            p + "ffn_up_shexp.weight", Type::BF16, {kDim, kInter}, make_bf16_payload(kDim * kInter, 0.03f, s + 13));
        w.add_tensor(
            p + "ffn_down_shexp.weight", Type::BF16, {kInter, kDim}, make_bf16_payload(kInter * kDim, 0.03f, s + 14));

        // Stacked MXFP4 Routed Experts
        w.add_tensor(
            p + "ffn_gate_exps.weight",
            Type::MXFP4,
            {kDim, kInter, kExperts},
            make_mxfp4_payload(kInter, kDim, kExperts, s + 15));
        w.add_tensor(
            p + "ffn_up_exps.weight",
            Type::MXFP4,
            {kDim, kInter, kExperts},
            make_mxfp4_payload(kInter, kDim, kExperts, s + 16));
        w.add_tensor(
            p + "ffn_down_exps.weight",
            Type::MXFP4,
            {kInter, kDim, kExperts},
            make_mxfp4_payload(kDim, kInter, kExperts, s + 17));
    }

    w.write(path);
    return path;
}

// Writes a compact (< 1 MiB) standalone dflash GGUF matching write_tiny_ds41_gguf's geometry.
std::filesystem::path write_tiny_dflash_gguf(const std::filesystem::path& path) {
    constexpr std::size_t kVocab = 264;
    constexpr std::size_t kDim = 64;
    constexpr std::size_t kHeads = 2;
    constexpr std::size_t kHeadDim = 512;
    constexpr std::size_t kQLora = 32;
    constexpr std::size_t kOGroups = 2;
    constexpr std::size_t kOLora = 32;
    constexpr std::size_t kGroupIn = (kHeads / kOGroups) * kHeadDim;  // 512
    constexpr std::size_t kExperts = 4;
    constexpr std::size_t kInter = 64;
    constexpr std::size_t kMarkov = 16;
    constexpr std::size_t kHcMult = 4;
    constexpr std::size_t kHcMix = kHcMult * (kHcMult + 2u);  // 24

    GgufWriter w;
    w.add_string("general.architecture", "dflash");
    w.add_u32("dflash.block_size", 5u);
    w.add_u32("dflash.noise_token_id", 263u);
    w.add_u32("dflash.markov_rank", static_cast<std::uint32_t>(kMarkov));
    w.add_u32("dflash.expert_count", static_cast<std::uint32_t>(kExperts));
    w.add_u32("dflash.expert_used_count", 2u);
    const std::array<std::int32_t, 3> targets{37, 38, 39};
    w.add_array_i32("dflash.target_layers", targets);

    w.add_tensor("conf_proj.weight", Type::F32, {kDim + kMarkov, 1}, make_f32_payload(kDim + kMarkov, 0.2f));
    w.add_tensor("enc.output_norm.weight", Type::F32, {kDim}, make_f32_payload(kDim, 1.0f));
    w.add_tensor("fc.weight", Type::BF16, {3u * kDim, kDim}, make_bf16_payload(3u * kDim * kDim, 0.03f, 101));
    w.add_tensor("markov_w1.weight", Type::BF16, {kMarkov, kVocab}, make_bf16_payload(kMarkov * kVocab, 0.03f, 102));
    w.add_tensor("markov_w2.weight", Type::BF16, {kMarkov, kVocab}, make_bf16_payload(kMarkov * kVocab, 0.03f, 103));
    w.add_tensor("output_norm.weight", Type::F32, {kDim}, make_f32_payload(kDim, 1.0f));

    for (std::uint32_t s = 0; s < 3u; ++s) {
        const std::string sp = "blk." + std::to_string(s) + ".";
        const int seed = static_cast<int>(200u + s * 20u);
        w.add_tensor(sp + "attn_norm.weight", Type::F32, {kDim}, make_f32_payload(kDim, 1.0f));
        w.add_tensor(sp + "attn_q_a_norm.weight", Type::F32, {kQLora}, make_f32_payload(kQLora, 1.0f));
        w.add_tensor(sp + "attn_kv_a_norm.weight", Type::F32, {kHeadDim}, make_f32_payload(kHeadDim, 1.0f));
        w.add_tensor(sp + "attn_sinks.weight", Type::F32, {kHeads}, make_f32_payload(kHeads, 0.1f));
        w.add_tensor(sp + "attn_q_a.weight", Type::BF16, {kDim, kQLora}, make_bf16_payload(kDim * kQLora, 0.03f, seed));
        w.add_tensor(
            sp + "attn_q_b.weight",
            Type::BF16,
            {kQLora, kHeads * kHeadDim},
            make_bf16_payload(kQLora * kHeads * kHeadDim, 0.02f, seed + 1));
        w.add_tensor(
            sp + "attn_kv.weight", Type::BF16, {kDim, kHeadDim}, make_bf16_payload(kDim * kHeadDim, 0.03f, seed + 2));
        w.add_tensor(
            sp + "attn_output_a.weight",
            Type::BF16,
            {kGroupIn, kOGroups * kOLora},
            make_bf16_payload(kGroupIn * kOGroups * kOLora, 0.02f, seed + 3));
        w.add_tensor(
            sp + "attn_output_b.weight",
            Type::BF16,
            {kOGroups * kOLora, kDim},
            make_bf16_payload(kOGroups * kOLora * kDim, 0.03f, seed + 4));
        w.add_tensor(sp + "ffn_norm.weight", Type::F32, {kDim}, make_f32_payload(kDim, 1.0f));
        w.add_tensor(sp + "ffn_gate_inp.weight", Type::F32, {kDim, kExperts}, make_f32_payload(kDim * kExperts, 0.05f));
        w.add_tensor(sp + "exp_probs_b.bias", Type::F32, {kExperts}, make_f32_payload(kExperts, 0.0f));
        w.add_tensor(
            sp + "ffn_gate_shexp.weight",
            Type::BF16,
            {kDim, kInter},
            make_bf16_payload(kDim * kInter, 0.03f, seed + 5));
        w.add_tensor(
            sp + "ffn_up_shexp.weight", Type::BF16, {kDim, kInter}, make_bf16_payload(kDim * kInter, 0.03f, seed + 6));
        w.add_tensor(
            sp + "ffn_down_shexp.weight",
            Type::BF16,
            {kInter, kDim},
            make_bf16_payload(kInter * kDim, 0.03f, seed + 7));
        w.add_tensor(
            sp + "hc_attn_fn.weight",
            Type::F32,
            {kHcMult * kDim, kHcMix},
            make_f32_payload(kHcMult * kDim * kHcMix, 0.001f));
        w.add_tensor(sp + "hc_attn_base.weight", Type::F32, {kHcMix}, make_f32_payload(kHcMix, 0.0f));
        w.add_tensor(sp + "hc_attn_scale.weight", Type::F32, {3}, make_f32_payload(3, 0.01f));
        w.add_tensor(
            sp + "hc_ffn_fn.weight",
            Type::F32,
            {kHcMult * kDim, kHcMix},
            make_f32_payload(kHcMult * kDim * kHcMix, 0.001f));
        w.add_tensor(sp + "hc_ffn_base.weight", Type::F32, {kHcMix}, make_f32_payload(kHcMix, 0.0f));
        w.add_tensor(sp + "hc_ffn_scale.weight", Type::F32, {3}, make_f32_payload(3, 0.01f));
        w.add_tensor(
            sp + "ffn_gate_exps.weight",
            Type::MXFP4,
            {kDim, kInter, kExperts},
            make_mxfp4_payload(kInter, kDim, kExperts, seed + 8));
        w.add_tensor(
            sp + "ffn_up_exps.weight",
            Type::MXFP4,
            {kDim, kInter, kExperts},
            make_mxfp4_payload(kInter, kDim, kExperts, seed + 9));
        w.add_tensor(
            sp + "ffn_down_exps.weight",
            Type::MXFP4,
            {kInter, kDim, kExperts},
            make_mxfp4_payload(kDim, kInter, kExperts, seed + 10));
    }

    w.write(path);
    return path;
}

const std::filesystem::path& shared_tiny_ds41_gguf() {
    static const TempDir dir;
    static const std::filesystem::path path = write_tiny_ds41_gguf(dir.root() / "tiny_ds41.gguf");
    return path;
}

Config make_1gpu_config(const std::filesystem::path& model_path, std::initializer_list<const char*> extra_sets = {}) {
    ConfigOptions opts;
    opts.fake = false;
    opts.model_env = model_path.string();
    opts.host_model_env = "";
    opts.engram_file_env = "";
    Config cfg(opts);
    cfg.apply_set("device.ids=[0]");
    cfg.apply_set("context_length=512");
    cfg.apply_set("prefill.chunk_tokens=64");
    cfg.apply_set("prefill.shared_chunk_tokens=64");
    cfg.apply_set("memory.cap_mib=4096");
    cfg.apply_set("prompt_cache.host.mib=64");
    cfg.apply_set("prompt_cache.min_tokens=4");
    cfg.apply_set("moe.host_fill=true");
    for (const char* s : extra_sets) {
        cfg.apply_set(s);
    }
    cfg.finish();
    return cfg;
}

std::vector<json> parse_lines(const std::string& text) {
    std::vector<json> out;
    std::istringstream is(text);
    std::string line;
    while (std::getline(is, line)) {
        if (!line.empty()) {
            out.push_back(json::parse(line));
        }
    }
    return out;
}

class PipeInBuf final : public std::streambuf {
public:
    void push(std::string_view s) {
        {
            const std::lock_guard lock(mu_);
            buf_.insert(buf_.end(), s.begin(), s.end());
        }
        cv_.notify_one();
    }
    void close() {
        {
            const std::lock_guard lock(mu_);
            closed_ = true;
        }
        cv_.notify_one();
    }

protected:
    int_type underflow() override {
        std::unique_lock lock(mu_);
        cv_.wait(lock, [&] { return !buf_.empty() || closed_; });
        if (buf_.empty()) {
            return traits_type::eof();
        }
        ch_ = buf_.front();
        buf_.pop_front();
        setg(&ch_, &ch_, &ch_ + 1);
        return traits_type::to_int_type(ch_);
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<char> buf_;
    bool closed_ = false;
    char ch_ = 0;
};

class LineTriggerBuf final : public std::streambuf {
public:
    explicit LineTriggerBuf(std::function<void(std::string_view)> on_line) : on_line_(std::move(on_line)) {}
    const std::string& text() const { return all_; }

protected:
    int_type overflow(int_type c) override {
        if (traits_type::eq_int_type(c, traits_type::eof())) {
            return traits_type::not_eof(c);
        }
        const char ch = traits_type::to_char_type(c);
        all_.push_back(ch);
        line_.push_back(ch);
        if (ch == '\n') {
            if (on_line_) {
                on_line_(line_);
            }
            line_.clear();
        }
        return c;
    }

private:
    std::function<void(std::string_view)> on_line_;
    std::string all_;
    std::string line_;
};

}  // namespace

TEST_SUITE("device") {
    // Disk writes (~64 MiB): ROCm libamd_comgr fatbin/JIT temp files in $TMPDIR on first hipBLASLt/rocBLAS init.
    TEST_CASE(
        "DeviceBackend 1-GPU lifecycle: Engine generate/score/count/cache/reproducible and 0 B decode replay growth") {
        const auto& model_path = shared_tiny_ds41_gguf();

        // 1. Direct DeviceBackend steady-state 0 B decode replay growth check.
        {
            const Config cfg = make_1gpu_config(model_path, {"drafter=off", "reproducible=true"});
            QuietNotices notices;
            DeviceBackend backend(cfg, notices);
            REQUIRE(notices.ledgers.size() == 1);
            REQUIRE(backend.device_count() == 1);
            int rebar_diag_count = 0;
            for (const json& d : notices.diags) {
                if (d.contains("rebar")) {
                    ++rebar_diag_count;
                    const json& r = d.at("rebar");
                    CHECK(r.at("world_size") == 1);
                    CHECK(r.at("p2p_transport") == "none");
                    CHECK(r.at("all_large_bar") == true);
                    CHECK(r.at("large_bar") == json::array({true}));
                }
            }
            CHECK(rebar_diag_count == 1);
            for (const std::string& w : notices.warnings) {
                CHECK(w.find("rebar_disabled") == std::string::npos);
            }
            backend.load_initial_experts(true);
            CHECK(notices.cache_loaded_called);
            CHECK(notices.host_loaded_called);

            const std::vector<std::int32_t> prompt{65, 66, 67, 68, 69, 70};
            backend.prefill(0, prompt, 0);
            backend.end_prompt(0, true, static_cast<std::int64_t>(prompt.size()));

            std::int32_t tok = backend.sample({.temperature = 0.0f, .seed = 0}, 0);
            CHECK(tok >= 0);
            CHECK(tok < backend.codec().vocab());

            // Direct KV I/O round-trip (read_rows / read_point / reset / write_rows / restore).
            const auto* pol = backend.kv_policy();
            REQUIRE(pol != nullptr);
            const std::int64_t restore_pos = static_cast<std::int64_t>(prompt.size());
            REQUIRE(backend.position(0) == restore_pos);
            REQUIRE((restore_pos % pol->row_align()) == 0);
            std::vector<std::byte> rows_buf(pol->rows_bytes(0, restore_pos));
            backend.read_rows(0, 0, restore_pos, rows_buf);
            // Pre-fill point_buf with sentinel 0xAA to verify read_point() zero-fills unused ring tail for R < ring_w.
            std::vector<std::byte> point_buf(pol->point_bytes(restore_pos), std::byte{0xAA});
            backend.read_point(0, restore_pos, point_buf);
            const auto& kv_layout = pol->layout();
            const std::size_t layer_bytes =
                static_cast<std::size_t>(kv_layout.ring_positions) * kv_layout.ring_row_bytes;
            const std::size_t used_bytes = static_cast<std::size_t>(restore_pos) * kv_layout.ring_row_bytes;
            REQUIRE(restore_pos < kv_layout.ring_positions);
            for (int l = 0; l < kv_layout.ring_layers; ++l) {
                const std::size_t tail_start = static_cast<std::size_t>(l) * layer_bytes + used_bytes;
                const std::size_t tail_end = static_cast<std::size_t>(l + 1) * layer_bytes;
                for (std::size_t b = tail_start; b < tail_end; ++b) {
                    REQUIRE(point_buf[b] == std::byte{0x00});
                }
            }

            const Part p_step1{.session = 0, .kind = PartKind::decode, .ids = std::span(&tok, 1), .logits = {}};
            backend.window(std::span(&p_step1, 1));
            const std::int32_t expected_tok1 = backend.sample({.temperature = 0.0f, .seed = 0}, 1);

            // Also verify odd-R (R = 7) read_point/restore round-trip (compressor carry at end of fixed ring block).
            const std::int64_t odd_pos = restore_pos + 1;
            std::vector<std::byte> odd_rows(pol->rows_bytes(0, odd_pos));
            backend.read_rows(0, 0, odd_pos, odd_rows);
            std::vector<std::byte> odd_point(pol->point_bytes(odd_pos), std::byte{0xAA});
            backend.read_point(0, odd_pos, odd_point);
            const Part p_step2{
                .session = 0, .kind = PartKind::decode, .ids = std::span(&expected_tok1, 1), .logits = {}};
            backend.window(std::span(&p_step2, 1));
            const std::int32_t expected_tok2 = backend.sample({.temperature = 0.0f, .seed = 0}, 2);

            backend.reset(0);
            backend.write_rows(0, 0, odd_pos, odd_rows);
            std::vector<std::int32_t> odd_tail = prompt;
            odd_tail.push_back(tok);
            backend.restore(0, odd_pos, odd_tail, odd_point);
            CHECK(backend.position(0) == odd_pos);
            backend.window(std::span(&p_step2, 1));
            CHECK(backend.sample({.temperature = 0.0f, .seed = 0}, 2) == expected_tok2);

            backend.reset(0);
            CHECK(backend.position(0) == 0);
            backend.write_rows(0, 0, restore_pos, rows_buf);
            backend.restore(0, restore_pos, prompt, point_buf);
            CHECK(backend.position(0) == restore_pos);

            backend.window(std::span(&p_step1, 1));
            const std::int32_t restored_tok1 = backend.sample({.temperature = 0.0f, .seed = 0}, 1);
            CHECK(restored_tok1 == expected_tok1);
            tok = restored_tok1;

            // Warm up decode bucket 1 capture.
            {
                const Part p{.session = 0, .kind = PartKind::decode, .ids = std::span(&tok, 1), .logits = {}};
                backend.window(std::span(&p, 1));
                tok = backend.sample({.temperature = 0.0f, .seed = 0}, 2);
            }
            // Steady-state decode replay must have 0 B Device::allocated_bytes() growth.
            const std::size_t before_bytes = backend.allocated_vram_bytes(0);
            for (int step = 3; step <= 8; ++step) {
                const Part p{.session = 0, .kind = PartKind::decode, .ids = std::span(&tok, 1), .logits = {}};
                backend.window(std::span(&p, 1));
                tok = backend.sample({.temperature = 0.0f, .seed = 0}, static_cast<std::uint64_t>(step));
                CHECK(backend.allocated_vram_bytes(0) == before_bytes);
            }
        }

        // 2. Full in-process Engine Protocol 6 sessions (single HIP context keeps disk writes under 64 MiB
        // despite ~60 MiB ROCm amd_comgr hipBLASLt JIT cache writes into $TMPDIR/comgr-*).
        auto run_session = [&](std::initializer_list<const char*> sets) {
            const Config cfg = make_1gpu_config(model_path, sets);
            PipeInBuf in_buf;
            std::istream in(&in_buf);
            bool sent_phase1 = false;
            bool sent_phase2 = false;
            LineTriggerBuf out_buf([&](std::string_view line) {
                // Once g1 finishes, chat-1 is committed in the Prompt Cache (with its prompt_end
                // Restore Point saved via DeviceBackend::read_point), so cache.* commands and g2
                // can inspect, fork, delete, and restore from it.
                if (!sent_phase2 && line.find("\"type\":\"final\"") != std::string_view::npos &&
                    line.find("\"id\":\"g1\"") != std::string_view::npos) {
                    sent_phase2 = true;
                    in_buf.push(
                        R"({"type":"cache.stats","id":"k1"})"
                        "\n"
                        R"({"type":"cache.get","id":"k2","entry":"chat-1"})"
                        "\n"
                        R"({"type":"cache.put","id":"k3","entry":"chat-2","from":"chat-1","ttl_s":3600})"
                        "\n"
                        R"({"type":"cache.delete","id":"k4","entry":"chat-2"})"
                        "\n"
                        R"({"type":"cache.get","id":"k5","entry":"chat-2"})"
                        "\n"
                        R"({"type":"count","id":"c1","text":"hello world! more"})"
                        "\n"
                        R"({"type":"generate","id":"g2","text":"hello world! more","max_tokens":4,"temperature":0,"seed":0,"cache":{"entry":"chat-1"}})"
                        "\n"
                        R"({"type":"score","id":"s1","tokens":[65,66,67,68,69,70],"start":2})"
                        "\n");
                    in_buf.close();
                }
            });
            LineTriggerBuf err_buf([&](std::string_view line) {
                if (!sent_phase1 && line.find("\"type\":\"ready\"") != std::string_view::npos) {
                    sent_phase1 = true;
                    in_buf.push(
                        R"({"type":"generate","id":"g1","text":"hello world!","max_tokens":4,"temperature":0,"seed":0,"cache":{"entry":"chat-1","group":"test-grp"}})"
                        "\n"
                        R"({"type":"generate","id":"g_cancel","text":"cancel me","max_tokens":32,"temperature":0,"seed":0,"ignore_eos":true})"
                        "\n"
                        R"({"type":"cancel","id":"g_cancel"})"
                        "\n"
                        R"({"type":"cancel","id":"nonexistent"})"
                        "\n");
                }
            });
            std::ostream out(&out_buf);
            std::ostream err(&err_buf);
            Engine engine(cfg, in, out, err);
            DeviceBackend backend(cfg, engine);
            const int rc = engine.run(backend, backend.codec());
            REQUIRE(rc == 0);
            return std::make_pair(parse_lines(out_buf.text()), parse_lines(err_buf.text()));
        };

        const auto [out1, err1] = run_session(
            {"drafter=off", "prefill.keep_tokens=140", "reproducible=true", "prompt_cache.reproducible=true"});
        const auto [out2, err2] = run_session(
            {"drafter=off", "prefill.keep_tokens=140", "reproducible=true", "prompt_cache.reproducible=true"});

        // Verify ready additive telemetry, unknown_cancel warning, and strict protocol compliance.
        bool saw_ready = false;
        bool saw_ledger = false;
        bool saw_diag_g1 = false;
        bool saw_unknown_cancel = false;
        for (const json& e : err1) {
            const auto parsed =
                amiom::protocol::parse_event(e.dump(), amiom::protocol::Mode::strict, amiom::protocol::Stream::err);
            REQUIRE_MESSAGE(std::holds_alternative<amiom::protocol::Event>(parsed), e.dump());
            if (e.at("type") == "ready") {
                saw_ready = true;
                CHECK(e.at("protocol") == 6);
                CHECK(e.at("kv_format") == "compact_fp4_fp8");
                CHECK(e.at("device_ids") == json::array({0}));
                CHECK(e.at("drafter_mode") == "off");
                CHECK(e.at("prefill_keep_tokens") == 140);
                CHECK(e.at("vram_mib").at("usable").get<double>() > 0.0);
                CHECK(e.at("vram_mib").at("allocated").get<double>() > 0.0);
            } else if (e.at("type") == "memory_ledger") {
                saw_ledger = true;
                bool saw_kfd_dma = false;
                for (const json& entry : e.at("entries")) {
                    if (entry.at("name") == "kfd_svm_dma_tables") {
                        saw_kfd_dma = true;
                        CHECK(entry.at("kind") == "kernel");
                        CHECK(entry.at("bytes").get<std::uint64_t>() > 0);
                    }
                }
                CHECK(saw_kfd_dma);
                const auto& vram = e.at("vram");
                CHECK(vram.at("usable").get<std::uint64_t>() == amiom::engine::kR9700PhysicalVramBytes);
                std::map<std::string, std::uint64_t> vram_rows;
                for (const json& ve : vram.at("entries")) {
                    vram_rows[ve.at("name").get<std::string>()] = ve.at("bytes").get<std::uint64_t>();
                }
                constexpr std::uint64_t kMiB = 1ULL << 20;
                CHECK(vram_rows.at("dense_shared") > 0);
                CHECK(vram_rows.at("dense_shared") != 256 * kMiB);
                CHECK(vram_rows.at("active_kv") > 0);
                CHECK(vram_rows.at("active_kv") != 256 * kMiB);
                CHECK(vram_rows.at("graphs_prefill_staging") > 0);
                CHECK(vram_rows.at("graphs_prefill_staging") != 512 * kMiB);
                CHECK(vram_rows.at("runtime") == amiom::engine::kVramRuntimePerCardBytes);
            } else if (e.at("type") == "warning" && e.at("code") == "unknown_cancel") {
                saw_unknown_cancel = true;
            } else if (e.at("type") == "diag" && e.value("id", "") == "g1") {
                saw_diag_g1 = true;
                CHECK(e.contains("host_cpu_picks"));
                CHECK(e.contains("host_pcie_picks"));
                CHECK(e.contains("loaned_picks"));
                CHECK(e.contains("ssd_expert_bytes"));
                CHECK(e.contains("engram_nvme_bytes"));
                CHECK(e.at("dspark").at("gate_reason") == "DisabledByConfig");
            }
        }
        CHECK(saw_ready);
        CHECK(saw_ledger);
        CHECK(saw_diag_g1);
        CHECK(saw_unknown_cancel);

        // Extract g1 and g2 tokens from both reproducible runs and check bit-exact repeat.
        auto extract_tokens = [](const std::vector<json>& lines, const std::string& id) {
            std::vector<std::int32_t> ids;
            for (const json& l : lines) {
                if (l.at("type") == "token" && l.at("id") == id) {
                    ids.push_back(l.at("token").get<std::int32_t>());
                }
            }
            return ids;
        };
        const auto toks1 = extract_tokens(out1, "g1");
        const auto toks2 = extract_tokens(out2, "g1");
        REQUIRE(toks1.size() == 4);
        CHECK(toks1 == toks2);
        const auto g2_toks1 = extract_tokens(out1, "g2");
        const auto g2_toks2 = extract_tokens(out2, "g2");
        REQUIRE(g2_toks1.size() == 4);
        CHECK(g2_toks1 == g2_toks2);

        // Verify g1, g_cancel, g2 (Prompt Cache restore), s1 (score start=2), c1 (count),
        // and k1..k5 (cache.stats/get/put/delete/get-after-delete) finals.
        int g1_finals = 0, g_cancel_finals = 0, g2_finals = 0;
        int s1_finals = 0, c1_finals = 0;
        int k1_finals = 0, k2_finals = 0, k3_finals = 0, k4_finals = 0, k5_finals = 0;
        for (const json& l : out1) {
            const auto parsed =
                amiom::protocol::parse_event(l.dump(), amiom::protocol::Mode::strict, amiom::protocol::Stream::out);
            REQUIRE_MESSAGE(std::holds_alternative<amiom::protocol::Event>(parsed), l.dump());
            if (l.at("type") == "final") {
                const std::string id = l.at("id").get<std::string>();
                if (id == "g1") {
                    ++g1_finals;
                    CHECK(l.at("stats").at("dspark").at("gate_reason") == "DisabledByConfig");
                    CHECK(l.at("stats").contains("host_cpu_picks"));
                    CHECK(l.at("stats").contains("ssd_expert_bytes"));
                    CHECK(l.at("stats").contains("engram_nvme_bytes"));
                } else if (id == "g_cancel") {
                    ++g_cancel_finals;
                    CHECK(l.at("finish_reason") == "cancel");
                } else if (id == "g2") {
                    ++g2_finals;
                    CHECK(l.at("finish_reason") == "length");
                    CHECK(l.at("cached_tokens").get<std::int64_t>() > 0);
                } else if (id == "s1") {
                    ++s1_finals;
                    CHECK(l.at("finish_reason") == "done");
                    CHECK(l.at("positions") == 3);
                } else if (id == "c1") {
                    ++c1_finals;
                    CHECK(l.at("finish_reason") == "done");
                    CHECK(l.at("cached_tokens").get<std::int64_t>() > 0);
                } else if (id == "k1") {
                    ++k1_finals;
                    CHECK(l.at("finish_reason") == "done");
                    const auto& res = l.at("result");
                    CHECK(res.at("enabled") == true);
                    CHECK(res.at("tiers").at("host").at("points").get<std::int64_t>() >= 1);
                    bool found_chat1 = false;
                    for (const auto& entry : res.at("entries")) {
                        if (entry.at("entry") == "chat-1") {
                            found_chat1 = true;
                        }
                    }
                    CHECK(found_chat1);
                } else if (id == "k2") {
                    ++k2_finals;
                    CHECK(l.at("finish_reason") == "done");
                    const auto& res = l.at("result");
                    CHECK(res.at("entry") == "chat-1");
                    CHECK(res.at("group") == "test-grp");
                    CHECK(res.at("tokens").get<std::int64_t>() >= 12);
                    CHECK_FALSE(res.at("points").empty());
                } else if (id == "k3") {
                    ++k3_finals;
                    CHECK(l.at("finish_reason") == "done");
                    const auto& res = l.at("result");
                    CHECK(res.at("entry") == "chat-2");
                    CHECK(res.at("parent") == "chat-1");
                    CHECK(res.at("explicit_ttl") == true);
                } else if (id == "k4") {
                    ++k4_finals;
                    CHECK(l.at("finish_reason") == "done");
                    CHECK(l.at("result").at("entry") == "chat-2");
                } else if (id == "k5") {
                    ++k5_finals;
                    CHECK(l.at("finish_reason") == "error");
                    CHECK(l.at("error").at("code") == "unknown_entry");
                }
            }
        }
        CHECK(g1_finals == 1);
        CHECK(g_cancel_finals == 1);
        CHECK(g2_finals == 1);
        CHECK(s1_finals == 1);
        CHECK(c1_finals == 1);
        CHECK(k1_finals == 1);
        CHECK(k2_finals == 1);
        CHECK(k3_finals == 1);
        CHECK(k4_finals == 1);
        CHECK(k5_finals == 1);

        // 3. Embedded drafter graceful fallback when model has no mtp.* tensors + prefill.keep_tokens=2560
        //    + prefill.short_prompt_bypass_tokens forwarding + vram_loan.enabled=true with --drafter off.
        const auto [out3, err3] =
            run_session({"drafter=embedded", "prefill.keep_tokens=2560", "prefill.short_prompt_bypass_tokens=16"});
        CHECK(extract_tokens(out3, "g1").size() == 4);

        const auto [out4, err4] = run_session({"drafter=off", "vram_loan.enabled=true"});
        CHECK(extract_tokens(out4, "g1").size() == 4);

        // 4. Reproducible Mode with Cold Experts (cache.budget_mib=0) exercises deterministic_reduce=true.
        const auto [out_cold1, err_cold1] = run_session({"drafter=off", "reproducible=true", "cache.budget_mib=0"});
        const auto [out_cold2, err_cold2] = run_session({"drafter=off", "reproducible=true", "cache.budget_mib=0"});
        const auto cold_toks1 = extract_tokens(out_cold1, "g1");
        const auto cold_toks2 = extract_tokens(out_cold2, "g1");
        REQUIRE(cold_toks1.size() == 4);
        CHECK(cold_toks1 == cold_toks2);
        bool saw_cold_picks = false;
        for (const json& l : out_cold1) {
            if (l.at("type") == "final" && l.at("id") == "g1") {
                const auto& st = l.at("stats");
                if (st.at("host_cpu_picks").get<std::uint64_t>() + st.at("host_pcie_picks").get<std::uint64_t>() > 0) {
                    saw_cold_picks = true;
                }
            }
        }
        CHECK(saw_cold_picks);

        // 5. DeviceBackend step_progress wiring: Step-Thread marks on cold prefill, Watchdog reset, and busy emission.
        {
            const std::thread::id step_tid = std::this_thread::get_id();
            const Config cfg = make_1gpu_config(
                model_path, {"drafter=off", "reproducible=true", "cache.budget_mib=0", "moe.host_fill=false"});
            QuietNotices notices;
            notices.expected_step_tid = step_tid;
            DeviceBackend backend(cfg, notices);
            backend.load_initial_experts(true);

            const std::vector<std::int32_t> prompt{65, 66, 67, 68, 69, 70};
            backend.prefill(0, prompt, 0);
            backend.end_prompt(0, true, static_cast<std::int64_t>(prompt.size()));
            const int prefill_marks = notices.progress_marks.load(std::memory_order_acquire);
            CHECK(prefill_marks >= 4);
            CHECK_FALSE(notices.wrong_thread.load(std::memory_order_acquire));

            const std::int32_t tok = backend.sample({.temperature = 0.0f, .seed = 0}, 0);
            const Part p{.session = 0, .kind = PartKind::decode, .ids = std::span(&tok, 1), .logits = {}};
            backend.window(std::span(&p, 1));
            CHECK_FALSE(notices.wrong_thread.load(std::memory_order_acquire));
        }
        {
            const std::thread::id step_tid = std::this_thread::get_id();
            const Config cfg = make_1gpu_config(
                model_path,
                {"drafter=off",
                 "reproducible=true",
                 "cache.budget_mib=0",
                 "moe.host_fill=false",
                 "step_timeout_ms=1000"});
            PipeInBuf in_buf;
            std::istream in(&in_buf);
            bool sent = false;
            LineTriggerBuf out_buf([&](std::string_view line) {
                if (line.find("\"type\":\"final\"") != std::string_view::npos &&
                    line.find("\"id\":\"g_prog\"") != std::string_view::npos) {
                    in_buf.close();
                }
            });
            LineTriggerBuf err_buf([&](std::string_view line) {
                if (!sent && line.find("\"type\":\"ready\"") != std::string_view::npos) {
                    sent = true;
                    in_buf.push(
                        R"({"type":"generate","id":"g_prog","text":"hello world!","max_tokens":2,"temperature":0,"seed":0})"
                        "\n");
                }
            });
            std::ostream out(&out_buf);
            std::ostream err(&err_buf);
            Engine engine(cfg, in, out, err);
            std::atomic<bool> timed_out{false};
            amiom::engine::Watchdog watchdog(std::chrono::milliseconds(1000), [&](std::string_view, std::int64_t) {
                timed_out.store(true, std::memory_order_release);
                engine.fail(4, "step_timeout", "test watchdog fired");
            });
            engine.attach_watchdog(watchdog);
            SlowProgressNotices slow_notices(engine, step_tid);
            DeviceBackend backend(cfg, slow_notices);
            amiom::engine::TimedBackend timed(backend, watchdog);
            const int rc = engine.run(timed, backend.codec());
            CHECK(rc == 0);
            CHECK_FALSE(timed_out.load(std::memory_order_acquire));
            CHECK_FALSE(slow_notices.wrong_thread.load(std::memory_order_acquire));
            CHECK(slow_notices.marks.load(std::memory_order_acquire) >= 7);

            const auto out_lines = parse_lines(out_buf.text());
            int busy_count = 0;
            int final_ok = 0;
            for (const json& l : out_lines) {
                const auto parsed =
                    amiom::protocol::parse_event(l.dump(), amiom::protocol::Mode::strict, amiom::protocol::Stream::out);
                REQUIRE_MESSAGE(std::holds_alternative<amiom::protocol::Event>(parsed), l.dump());
                if (l.at("type") == "busy") {
                    ++busy_count;
                } else if (l.at("type") == "final" && l.at("id") == "g_prog") {
                    CHECK(l.at("finish_reason") == "length");
                    ++final_ok;
                }
            }
            CHECK(busy_count >= 1);
            CHECK(final_ok == 1);
        }

        // 6. Verify pure-host moe_* workspace estimators match libamiom ops exactly at R=48 and R=2048.
        amiom::ops::register_builtin_gpu_quant_kernels();
        for (const std::size_t rows : {std::size_t{48}, std::size_t{2048}}) {
            CHECK(
                amiom::engine::estimate_moe_mxfp4_workspace_bytes(rows, 6, 5120, 2304, 1) ==
                amiom::ops::moe_mxfp4_workspace_bytes(rows, 6, 5120, 2304, 1));
            CHECK(
                amiom::engine::estimate_moe_ggml_workspace_bytes(rows, 6, 5120, 2304, 1, true) ==
                amiom::ops::moe_ggml_workspace_bytes(
                    amiom::DataType::IQ3_XXS,
                    amiom::DataType::IQ3_XXS,
                    amiom::DataType::IQ3_XXS,
                    rows,
                    6,
                    5120,
                    2304,
                    1));
            CHECK(
                amiom::engine::estimate_moe_ggml_workspace_bytes(rows, 6, 5120, 2304, 1, false) ==
                amiom::ops::moe_ggml_workspace_bytes(
                    amiom::DataType::IQ2_XXS,
                    amiom::DataType::IQ2_XS,
                    amiom::DataType::IQ3_XXS,
                    rows,
                    6,
                    5120,
                    2304,
                    1));
        }
    }

    TEST_CASE(
        "DeviceBackend 1-GPU DSpark parity: deterministic_exec + graph.min_decode_bucket=8 bit-identical greedy and "
        "seeded stochastic") {
        const auto& model_path = shared_tiny_ds41_gguf();
        TempDir dir;
        const auto dflash_path = write_tiny_dflash_gguf(dir.root() / "tiny_dflash.gguf");

        auto run_parity = [&](const std::vector<std::string>& extra_sets) {
            ConfigOptions opts;
            opts.fake = false;
            opts.model_env = model_path.string();
            opts.host_model_env = "";
            opts.engram_file_env = "";
            Config cfg(opts);
            cfg.apply_set("device.ids=[0]");
            cfg.apply_set("context_length=512");
            cfg.apply_set("prefill.chunk_tokens=64");
            cfg.apply_set("prefill.shared_chunk_tokens=64");
            cfg.apply_set("memory.cap_mib=4096");
            cfg.apply_set("moe.host_fill=true");
            for (const std::string& s : extra_sets) {
                cfg.apply_set(s);
            }
            cfg.finish();

            PipeInBuf in_buf;
            std::istream in(&in_buf);
            bool sent = false;
            LineTriggerBuf out_buf([](std::string_view) {});
            LineTriggerBuf err_buf([&](std::string_view line) {
                if (!sent && line.find("\"type\":\"ready\"") != std::string_view::npos) {
                    sent = true;
                    in_buf.push(
                        R"({"type":"generate","id":"g_greedy","text":"hello world! parity check","max_tokens":8,"temperature":0,"seed":0})"
                        "\n"
                        R"({"type":"generate","id":"g_stoch","text":"hello world! parity check","max_tokens":8,"temperature":0.7,"top_k":40,"top_p":0.95,"seed":42})"
                        "\n");
                    in_buf.close();
                }
            });
            std::ostream out(&out_buf);
            std::ostream err(&err_buf);
            Engine engine(cfg, in, out, err);
            DeviceBackend backend(cfg, engine);
            const int rc = engine.run(backend, backend.codec());
            REQUIRE(rc == 0);
            return std::make_pair(parse_lines(out_buf.text()), parse_lines(err_buf.text()));
        };

        auto extract_tokens = [](const std::vector<json>& lines, const std::string& id) {
            std::vector<std::int32_t> ids;
            for (const json& l : lines) {
                if (l.at("type") == "token" && l.at("id") == id) {
                    ids.push_back(l.at("token").get<std::int32_t>());
                }
            }
            return ids;
        };

        auto find_final = [](const std::vector<json>& lines, const std::string& id) -> json {
            for (const json& l : lines) {
                if (l.at("type") == "final" && l.at("id") == id) {
                    return l;
                }
            }
            return json{};
        };

        // 1. Default VRAM cache budget (aligned from DSpark-on memory_ledger.vram.card_expert_cache).
        const auto [out_on, err_on] = run_parity(
            {"drafter=" + dflash_path.string(),
             "deterministic_exec=true",
             "graph.min_decode_bucket=8",
             "sampling.min_p=0.05",
             "dspark.dinkelbach_bias=10.0"});

        std::uint64_t card_cache_bytes = 0;
        bool saw_ledger = false;
        for (const json& e : err_on) {
            if (e.at("type") == "memory_ledger" && e.contains("vram")) {
                saw_ledger = true;
                card_cache_bytes = e.at("vram").at("card_expert_cache").get<std::uint64_t>();
            }
            CHECK_FALSE((e.at("type") == "warning" && e.at("code") == "sampling_overridden"));
        }
        REQUIRE(saw_ledger);
        const std::uint64_t budget_mib = card_cache_bytes >> 20;

        const auto [out_off, err_off] = run_parity(
            {"drafter=off",
             "deterministic_exec=true",
             "graph.min_decode_bucket=8",
             "sampling.min_p=0.05",
             "cache.budget_mib=" + std::to_string(budget_mib)});
        bool saw_off_ledger = false;
        for (const json& e : err_off) {
            if (e.at("type") == "memory_ledger" && e.contains("vram")) {
                saw_off_ledger = true;
                const auto& vram = e.at("vram");
                CHECK(vram.at("usable").get<std::uint64_t>() == amiom::engine::kR9700PhysicalVramBytes);
                CHECK(vram.at("card_expert_cache").get<std::uint64_t>() == (budget_mib << 20));
                CHECK(vram.at("expert_cache").get<std::uint64_t>() == (budget_mib << 20));
            }
            CHECK_FALSE((e.at("type") == "warning" && e.at("code") == "sampling_overridden"));
        }
        REQUIRE(saw_off_ledger);

        const auto greedy_on = extract_tokens(out_on, "g_greedy");
        const auto greedy_off = extract_tokens(out_off, "g_greedy");
        const auto stoch_on = extract_tokens(out_on, "g_stoch");
        const auto stoch_off = extract_tokens(out_off, "g_stoch");
        REQUIRE(greedy_on.size() == 8);
        REQUIRE(stoch_on.size() == 8);
        CHECK(greedy_on == greedy_off);
        CHECK(stoch_on == stoch_off);

        const json fin_greedy_on = find_final(out_on, "g_greedy");
        const json fin_stoch_on = find_final(out_on, "g_stoch");
        REQUIRE_FALSE(fin_greedy_on.empty());
        REQUIRE_FALSE(fin_stoch_on.empty());
        CHECK(fin_greedy_on.at("reproducible") == false);
        CHECK(fin_stoch_on.at("reproducible") == false);
        CHECK(fin_stoch_on.at("seed") == 42);
        CHECK(fin_greedy_on.at("stats").at("dspark").at("draft_len").get<std::uint64_t>() > 0);
        CHECK(fin_stoch_on.at("stats").at("dspark").at("draft_len").get<std::uint64_t>() > 0);

        // 2. Cold-expert parity (cache.budget_mib=0) exercises deterministic_reduce=true under deterministic_exec.
        const auto [cold_on, cold_err_on] = run_parity(
            {"drafter=" + dflash_path.string(),
             "deterministic_exec=true",
             "graph.min_decode_bucket=8",
             "sampling.min_p=0.05",
             "dspark.dinkelbach_bias=10.0",
             "cache.budget_mib=0"});
        const auto [cold_off, cold_err_off] = run_parity(
            {"drafter=off",
             "deterministic_exec=true",
             "graph.min_decode_bucket=8",
             "sampling.min_p=0.05",
             "cache.budget_mib=0"});
        auto check_zero_budget_ledger = [](const std::vector<json>& err_lines) {
            bool saw = false;
            for (const json& e : err_lines) {
                if (e.at("type") == "memory_ledger" && e.contains("vram")) {
                    saw = true;
                    const auto& vram = e.at("vram");
                    CHECK(vram.at("usable").get<std::uint64_t>() == amiom::engine::kR9700PhysicalVramBytes);
                    CHECK(vram.at("card_expert_cache").get<std::uint64_t>() == 0);
                    CHECK(vram.at("expert_cache").get<std::uint64_t>() == 0);
                }
            }
            REQUIRE(saw);
        };
        check_zero_budget_ledger(cold_err_on);
        check_zero_budget_ledger(cold_err_off);
        CHECK(extract_tokens(cold_on, "g_greedy") == extract_tokens(cold_off, "g_greedy"));
        CHECK(extract_tokens(cold_on, "g_stoch") == extract_tokens(cold_off, "g_stoch"));
        CHECK(find_final(cold_on, "g_greedy").at("stats").at("dspark").at("draft_len").get<std::uint64_t>() > 0);
    }

    TEST_CASE("device_engine_backend: multi-chunk prefill sweep exceeding max prefill bucket") {
        TempDir dir;
        const auto gguf_path = write_tiny_ds41_gguf(dir.root() / "tiny_sweep.gguf");

        ConfigOptions opts;
        opts.fake = false;
        opts.model_env = gguf_path.string();
        opts.host_model_env = "";
        opts.engram_file_env = "";
        Config cfg(opts);
        cfg.apply_set("device.ids=[0]");
        cfg.apply_set("context_length=256");
        cfg.apply_set("prefill.chunk_tokens=64");
        cfg.apply_set("prefill.sweep_tokens=128");
        cfg.apply_set("prompt_cache.host.mib=64");
        cfg.apply_drafter("off");
        cfg.finish();

        QuietNotices notices;
        DeviceBackend backend(cfg, notices);
        backend.load_initial_experts(true);

        std::vector<std::int32_t> ids(128);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            ids[i] = static_cast<std::int32_t>(10 + (i % 50));
        }

        // Single 128-token sweep (> prefill.chunk_tokens=64) must chunk internally without failing
        // MultiSessionRunner bucket validation, and match two 64-token prefills.
        backend.reset(0);
        backend.prefill(0, ids, 0);
        CHECK(backend.position(0) == 128);
        std::array<std::int32_t, 1> sampled_sweep{};
        backend.sample(std::array<SampleRow, 1>{SampleRow{.session = 0, .sampling = {}, .step = 0}}, sampled_sweep);

        backend.reset(0);
        backend.prefill(0, std::span(ids).first(64), 0);
        backend.prefill(0, std::span(ids).subspan(64, 64), 0);
        CHECK(backend.position(0) == 128);
        std::array<std::int32_t, 1> sampled_split{};
        backend.sample(std::array<SampleRow, 1>{SampleRow{.session = 0, .sampling = {}, .step = 0}}, sampled_split);

        CHECK(sampled_sweep[0] == sampled_split[0]);
    }

    TEST_CASE("DeviceBackend 1-GPU short-prompt Prompt Cache parity") {
        const auto& model_path = shared_tiny_ds41_gguf();

        auto make_short_prompt_config = [&](std::initializer_list<const char*> extra_sets) {
            ConfigOptions opts;
            opts.fake = false;
            opts.model_env = model_path.string();
            opts.host_model_env = "";
            opts.engram_file_env = "";
            Config cfg(opts);
            cfg.apply_set("device.ids=[0]");
            cfg.apply_set("context_length=512");
            cfg.apply_set("prefill.chunk_tokens=64");
            cfg.apply_set("prefill.shared_chunk_tokens=64");
            cfg.apply_set("memory.cap_mib=4096");
            cfg.apply_set("moe.host_fill=true");
            cfg.apply_set("drafter=off");
            cfg.apply_set("reproducible=true");
            for (const char* s : extra_sets) {
                cfg.apply_set(s);
            }
            cfg.finish();
            return cfg;
        };

        auto extract_tokens = [](const std::vector<json>& lines, const std::string& id) {
            std::vector<std::int32_t> ids;
            for (const json& l : lines) {
                if (l.at("type") == "token" && l.at("id") == id) {
                    ids.push_back(l.at("token").get<std::int32_t>());
                }
            }
            return ids;
        };

        auto find_final = [](const std::vector<json>& lines, const std::string& id) -> json {
            for (const json& l : lines) {
                if (l.at("type") == "final" && l.at("id") == id) {
                    return l;
                }
            }
            return json{};
        };

        auto run_pair = [&](const Config& cfg, const std::vector<std::int32_t>& prompt, bool two_requests) {
            const json req1{
                {"type", "generate"},
                {"id", "g1"},
                {"tokens", prompt},
                {"max_tokens", 8},
                {"temperature", 0},
                {"seed", 0},
            };
            const json req2{
                {"type", "generate"},
                {"id", "g2"},
                {"tokens", prompt},
                {"max_tokens", 8},
                {"temperature", 0},
                {"seed", 0},
            };

            PipeInBuf in_buf;
            std::istream in(&in_buf);
            bool sent_g1 = false;
            bool sent_g2 = false;
            LineTriggerBuf out_buf([&](std::string_view line) {
                if (line.find("\"type\":\"final\"") != std::string_view::npos &&
                    line.find("\"id\":\"g1\"") != std::string_view::npos) {
                    if (two_requests && !sent_g2) {
                        sent_g2 = true;
                        in_buf.push(req2.dump() + "\n");
                    } else {
                        in_buf.close();
                    }
                } else if (
                    two_requests && line.find("\"type\":\"final\"") != std::string_view::npos &&
                    line.find("\"id\":\"g2\"") != std::string_view::npos) {
                    in_buf.close();
                }
            });
            LineTriggerBuf err_buf([&](std::string_view line) {
                if (!sent_g1 && line.find("\"type\":\"ready\"") != std::string_view::npos) {
                    sent_g1 = true;
                    in_buf.push(req1.dump() + "\n");
                }
            });
            std::ostream out(&out_buf);
            std::ostream err(&err_buf);
            Engine engine(cfg, in, out, err);
            DeviceBackend backend(cfg, engine);
            const int rc = engine.run(backend, backend.codec());
            REQUIRE(rc == 0);
            return parse_lines(out_buf.text());
        };

        // Cover both even (P=10) and odd (P=11) short prompts (P < default prompt_cache.min_tokens=1024).
        const std::vector<std::vector<std::int32_t>> prompts{
            {65, 66, 67, 68, 69, 70, 71, 72, 73, 74},
            {65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75},
        };

        for (const auto& prompt : prompts) {
            CAPTURE(prompt.size());
            const Config cached_cfg =
                make_short_prompt_config({"prompt_cache.host.mib=auto", "prompt_cache.reproducible=true"});
            REQUIRE(static_cast<std::int64_t>(prompt.size()) < cached_cfg.get_int("prompt_cache.min_tokens"));
            const auto cached_out = run_pair(cached_cfg, prompt, true);

            const Config cold_cfg = make_short_prompt_config({"prompt_cache.host.mib=0"});
            const auto cold_out = run_pair(cold_cfg, prompt, false);

            const json fin_g1 = find_final(cached_out, "g1");
            const json fin_g2 = find_final(cached_out, "g2");
            const json fin_cold = find_final(cold_out, "g1");
            REQUIRE_FALSE(fin_g1.empty());
            REQUIRE_FALSE(fin_g2.empty());
            REQUIRE_FALSE(fin_cold.empty());

            CHECK(fin_g1.at("finish_reason") == "length");
            CHECK(fin_g2.at("finish_reason") == "length");
            CHECK(fin_cold.at("finish_reason") == "length");
            CHECK(fin_g1.at("cached_tokens").get<std::int64_t>() == 0);
            CHECK(fin_g2.at("cached_tokens").get<std::int64_t>() > 0);
            CHECK(fin_cold.at("cached_tokens").get<std::int64_t>() == 0);

            const auto g1_toks = extract_tokens(cached_out, "g1");
            const auto g2_toks = extract_tokens(cached_out, "g2");
            const auto cold_toks = extract_tokens(cold_out, "g1");
            REQUIRE(g1_toks.size() == 8);
            REQUIRE(g2_toks.size() == 8);
            REQUIRE(cold_toks.size() == 8);
            CHECK(g1_toks == cold_toks);
            CHECK(g2_toks == cold_toks);
        }
    }

    TEST_CASE("device_engine_backend: cold score windows vs prefill+score logit parity") {
        TempDir dir;
        const auto gguf_path = write_tiny_ds41_gguf(dir.root() / "tiny_score_parity.gguf");

        ConfigOptions opts;
        opts.fake = false;
        opts.model_env = gguf_path.string();
        opts.host_model_env = "";
        opts.engram_file_env = "";
        Config cfg(opts);
        cfg.apply_set("device.ids=[0]");
        cfg.apply_set("context_length=256");
        cfg.apply_set("reproducible=true");
        cfg.apply_set("prompt_cache.reproducible=true");
        cfg.apply_set("prompt_cache.host.mib=64");
        cfg.apply_drafter("off");
        cfg.finish();

        QuietNotices notices;
        DeviceBackend backend(cfg, notices);
        backend.load_initial_experts(true);

        const std::size_t vocab = static_cast<std::size_t>(backend.codec().vocab());
        std::vector<std::int32_t> ids(72);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            ids[i] = static_cast<std::int32_t>(10 + (i % 50));
        }

        // Path A: 4x 16-token score windows [0..64), then 8-token score window [64..72) (cold score path).
        std::vector<float> cold_logits(8 * vocab, 0.0f);
        std::vector<float> scratch_logits(16 * vocab, 0.0f);
        backend.reset(0);
        for (std::size_t pos = 0; pos < 64; pos += 16) {
            const Part p{
                .session = 0,
                .kind = PartKind::score,
                .ids = std::span(ids).subspan(pos, 16),
                .logits = scratch_logits};
            backend.window(std::span(&p, 1));
        }
        {
            const Part p{
                .session = 0, .kind = PartKind::score, .ids = std::span(ids).subspan(64, 8), .logits = cold_logits};
            backend.window(std::span(&p, 1));
        }

        // Path B: 64-token prefill [0..64), then 8-token score window [64..72) (warm cached-prefix score path).
        std::vector<float> warm_logits(8 * vocab, 0.0f);
        backend.reset(0);
        backend.prefill(0, std::span(ids).first(64), 0);
        {
            const Part p{
                .session = 0, .kind = PartKind::score, .ids = std::span(ids).subspan(64, 8), .logits = warm_logits};
            backend.window(std::span(&p, 1));
        }

        double max_diff = 0.0;
        for (std::size_t i = 0; i < cold_logits.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(static_cast<double>(cold_logits[i] - warm_logits[i])));
        }
        MESSAGE("1-GPU tiny fixture cold window(16)x4 vs prefill(64) max logit diff = ", max_diff);
        CHECK(max_diff <= 1e-2);
    }
}
