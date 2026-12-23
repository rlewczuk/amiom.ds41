// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/model.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "amiom/engine/config.hpp"
#include "amiom/engram/policy.hpp"
#include "amiom/tokenizer.hpp"
#include "models/deepseek/kv_policy.hpp"
#include "models/deepseek/kv_reach.hpp"

namespace amiom::models::deepseek {

namespace {

constexpr std::string_view end_of_sentence = "<｜end▁of▁sentence｜>";

// The fake's codec: the real tokenizer's BOS, EOS and pad texts at their ids (tokenizer.json), then the texts the chat
// template writes; BOS and pad are held down, the markup bytes `<`, `/`, `"` (id 3 + b) and ｜DSML｜ are the ids
// fake.markup_logit lifts.
engine::FakeCodec make_fake_codec() {
    return engine::FakeCodec{
        .specials =
            {{"<｜begin▁of▁sentence｜>", 0},
             {std::string(end_of_sentence), 1},
             {"<｜▁pad▁｜>", 2},
             {"<｜User｜>", 259},
             {"<｜Assistant｜>", 260},
             {"<｜System｜>", 261},
             {"<｜latest_reminder｜>", 262},
             {"<think>", 263},
             {"</think>", 264},
             {"｜DSML｜", 265}},
        .pre = "joyai-llm",
        .held_ids = {0, 2},
        .markup_ids = {3 + '<', 3 + '/', 3 + '"', 265}};
}

}  // namespace

const std::vector<engine::HardwareRow>& hardware_rows() {
    // 12-core / 247 GiB OS RAM / 4x R9700 (125 GiB usable VRAM) tuned defaults from EXP-PLACEMENT and EXP-DSPARK.
    static const std::vector<engine::HardwareRow> rows = {
        {.cores = 12,
         .cap_mib = 196608,  // 192 GiB
         .name = "12c-192-4xr9700",
         .forms = {
             {.form = "mxfp4",
              .values =
                  {{"placement.policy", "hysteresis"},
                   {"placement.hysteresis.hysteresis", 2.2},
                   {"placement.hysteresis.min_gain", 4.5},
                   {"placement.hysteresis.loaned_hysteresis", 1.35},
                   {"placement.hysteresis.loaned_min_gain", 1.5},
                   {"placement.hysteresis.short_prompt_bypass_tokens", 48},
                   {"vram_loan.enabled", false},
                   {"vram_loan.hysteresis", 1.35},
                   {"vram_loan.min_gain", 1.5},
                   {"hybrid.mode", "hybrid"},
                   {"hybrid.h2d_saturation_queue_us", 500.0},
                   {"prefill.short_prompt_bypass_tokens", 48},
                   {"cache.promotion_chunk_kib", 512},
                   {"dspark.draft_max_lanes", 6},
                   {"dspark.dinkelbach_conf_weight", 1.1555},
                   {"dspark.dinkelbach_margin_weight", 0.6435},
                   {"dspark.dinkelbach_bias", -0.9446},
                   {"dspark.modeled_base_ms", 82.0},
                   {"dspark.modeled_row_ms", 12.8},
                   {"dspark.sampled_accept_scale", 0.96}}},
             {.form = "quantized",
              .values = {
                  {"placement.policy", "hysteresis"},
                  {"placement.hysteresis.hysteresis", 2.2},
                  {"placement.hysteresis.min_gain", 4.5},
                  {"placement.hysteresis.loaned_hysteresis", 1.35},
                  {"placement.hysteresis.loaned_min_gain", 1.5},
                  {"placement.hysteresis.short_prompt_bypass_tokens", 48},
                  {"vram_loan.enabled", false},
                  {"vram_loan.hysteresis", 1.35},
                  {"vram_loan.min_gain", 1.5},
                  {"hybrid.mode", "all_pcie"},
                  {"hybrid.h2d_saturation_queue_us", 500.0},
                  {"prefill.short_prompt_bypass_tokens", 48},
                  {"cache.promotion_chunk_kib", 512},
                  {"dspark.draft_max_lanes", 6},
                  {"dspark.dinkelbach_conf_weight", 1.1555},
                  {"dspark.dinkelbach_margin_weight", 0.6435},
                  {"dspark.dinkelbach_bias", -0.9446},
                  {"dspark.modeled_base_ms", 82.0},
                  {"dspark.modeled_row_ms", 12.8},
                  {"dspark.sampled_accept_scale", 0.96}}}}}};
    return rows;
}

engine::VramModel vram_ledger() {
    // 4x R9700 (32,624 MiB physical each) measured 1214 MXFP4 defaults (S=1, C=131K, chunk=2048, BF16/embedded DSpark):
    // VramModel's defaults carry these exact figures.
    return {};
}

engine::LedgerModel ledger() {
    // The host breakdown's measured constants (the ROCm/HIP runtime rows are memory_ledger.cpp's); the VRAM
    // breakdown beside it is vram_ledger(). Measured 4x R9700 / 247 GiB rows belong to SERVING-AND-EVAL.
    return {
        .engram_allowance = 1'000'000'000,
        .fixed_buffers = 1'764'500'000 - 4'194'304,
        .prefill_per_row = 170'514,
        .sweep_per_row = 76'485,
        .session_token_bytes = 239};
}

std::unique_ptr<engine::Codec> open_codec(const GgufSet& gguf) {
    return std::make_unique<engine::TokenizerCodec>(Tokenizer(gguf.metadata()));
}

std::vector<std::int32_t> end_ids(const engine::Codec& codec) {
    const auto id = codec.special(end_of_sentence);
    if (!id) {
        throw std::runtime_error("deepseek: the codec has no end token " + std::string(end_of_sentence));
    }
    return {*id};
}

const engine::FakeCodec& fake_codec() {
    static const engine::FakeCodec fake = make_fake_codec();
    return fake;
}

std::unique_ptr<amiom::engram::HashPolicy> engram_policy(const GgufSet& gguf) {
    return amiom::engram::HashPolicy::open(gguf);
}

std::unique_ptr<Format1Policy> kv_policy() { return std::make_unique<Format1Policy>(device_layout()); }

// S = window + max(32, prefill.chunk_tokens) (LayerTable::ring_slots()); the skip's lag T - window.
std::unique_ptr<KvReach> reach_rule(const engine::Config& config, std::int32_t sets, std::int64_t layer_skip_tail) {
    const std::int64_t window = kv_sources().ring_positions + 1;
    return std::make_unique<KvReach>(
        sets,
        window + std::max<std::int64_t>(32, config.get_int("prefill.chunk_tokens")),
        layer_skip_tail != 0 ? layer_skip_tail - window : 0);
}

std::unique_ptr<FakeFormat1Policy> fake_kv_policy() { return std::make_unique<FakeFormat1Policy>(); }

}  // namespace amiom::models::deepseek
