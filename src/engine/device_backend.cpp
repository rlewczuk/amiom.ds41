// SPDX-License-Identifier: Apache-2.0

// Production AMD RDNA4 (4x R9700 / 1-GPU fixture) DeviceBackend implementing amiom::engine::Backend.

#include "amiom/engine/device_backend.hpp"

#include <sched.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/cache/expert_cache.hpp"
#include "amiom/cache/vram_loan.hpp"
#include "amiom/dense/sampling_types.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/engine/codec.hpp"
#include "amiom/engine/config.hpp"
#include "amiom/engine/dspark_gating.hpp"
#include "amiom/engine/multi_session_runner.hpp"
#include "amiom/engine/multi_session_scheduler.hpp"
#include "amiom/engine/reports.hpp"
#include "amiom/engram/policy.hpp"
#include "amiom/engram/streamer.hpp"
#include "amiom/host/host_form.hpp"
#include "amiom/hostcache/host_cache.hpp"
#include "amiom/loader/checksum.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/loader/io.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/ced_prefill.hpp"
#include "amiom/model/dspark_drafter.hpp"
#include "amiom/model/dspark_ring.hpp"
#include "amiom/model/dspark_weights.hpp"
#include "amiom/model/graph_runner.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/moe/cost_model.hpp"
#include "amiom/moe/hybrid_dispatch.hpp"
#include "amiom/moe/moe_shape.hpp"
#include "amiom/placement/config.hpp"
#include "amiom/placement/massive_experts.hpp"
#include "amiom/placement/policy.hpp"
#include "amiom/placement/usage_profile.hpp"
#include "amiom/placement/warm_start.hpp"
#include "amiom/reader/reader.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"
#include "amiom/tokenizer.hpp"
#include "dense/sampling.hpp"
#include "engine/cache_reads.hpp"
#include "engine/memory_ledger.hpp"
#include "engine/rebar_diag.hpp"
#include "engine/vram_estimate.hpp"
#include "models/deepseek/constants.hpp"
#include "models/deepseek/kv_policy.hpp"
#include "models/deepseek/model.hpp"

namespace amiom::engine {

namespace {

using nlohmann::json;

constexpr std::uint64_t kMiB = 1ULL << 20;
constexpr std::uint64_t kGiB = 1ULL << 30;

const char* gate_reason_name(GateReason r) noexcept {
    switch (r) {
        case GateReason::Enabled: return "Enabled";
        case GateReason::DisabledByConfig: return "DisabledByConfig";
        case GateReason::ConcurrencyAboveBreakEven: return "ConcurrencyAboveBreakEven";
        case GateReason::RingUnprimed: return "RingUnprimed";
        case GateReason::LowConfidence: return "LowConfidence";
        case GateReason::GrammarTrimmed: return "GrammarTrimmed";
        case GateReason::BucketCap: return "BucketCap";
    }
    return "DisabledByConfig";
}

moe::DispatchMode parse_hybrid_mode(std::string_view mode) noexcept {
    if (mode == "all_cpu") {
        return moe::DispatchMode::all_cpu;
    }
    if (mode == "all_pcie") {
        return moe::DispatchMode::all_pcie;
    }
    return moe::DispatchMode::hybrid;
}

RebarP2pTransport map_rebar_transport(std::optional<ops::P2pTransport> transport) noexcept {
    if (!transport.has_value()) {
        return RebarP2pTransport::none;
    }
    switch (*transport) {
        case ops::P2pTransport::PeerVramUncached: return RebarP2pTransport::peer_vram_uncached;
        case ops::P2pTransport::CoherentShm: return RebarP2pTransport::coherent_shm;
        case ops::P2pTransport::Auto: return RebarP2pTransport::none;
    }
    return RebarP2pTransport::none;
}

std::string compute_kv_identity(const GgufSet& main, const GgufSet* host) {
    io::AlignedBuffer buf(std::size_t{1} << 20);
    std::vector<std::string> lines;
    const auto append = [&](std::string_view tag, const GgufSet& set) {
        std::vector<std::string> set_lines;
        set_lines.reserve(set.shard_count());
        const auto paths = set.shard_paths();
        for (std::uint32_t s = 0; s < set.shard_count(); ++s) {
            const std::uint64_t hdr_bytes = std::min(set.shard_header(s).data_offset(), set.reader(s).size());
            const Checksum fp = checksum(set.reader(s), 0, hdr_bytes, buf);
            set_lines.push_back(
                std::string(tag) + ":" + paths[s].filename().string() + ":" + std::to_string(set.reader(s).size()) +
                ":" + fp.hex());
        }
        std::sort(set_lines.begin(), set_lines.end());
        lines.insert(lines.end(), set_lines.begin(), set_lines.end());
    };
    append("main", main);
    if (host != nullptr) {
        append("host", *host);
    }
    std::string out;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (i > 0) {
            out += '\n';
        }
        out += lines[i];
    }
    return out;
}

std::vector<std::int32_t> resolve_end_ids(const Codec& codec, const gguf::Reader& meta) {
    try {
        return models::deepseek::end_ids(codec);
    } catch (const std::exception&) {
        if (meta.has("tokenizer.ggml.eos_token_id")) {
            return {static_cast<std::int32_t>(meta.get<std::uint32_t>("tokenizer.ggml.eos_token_id"))};
        }
        return {1};
    }
}

models::deepseek::KvLayout build_kv_layout(const model::KvCache& kv) {
    models::deepseek::KvLayout layout;
    layout.format = kv.kv_format();
    const auto& table = kv.layer_table();
    for (const auto& g : table.groups()) {
        if (g.source < 0) {
            continue;
        }
        layout.sources.push_back(
            models::deepseek::KvSource{
                .layer = g.source,
                .ratio = g.ratio,
                .kv_row_bytes = static_cast<std::uint32_t>(kv.compressed_kv_row_bytes()),
                .key_row_bytes = static_cast<std::uint32_t>(kv.index_k_row_bytes())});
    }
    layout.ring_layers = table.num_layers();
    layout.ring_positions = table.args().window_size - 1;
    layout.ring_row_bytes = static_cast<std::uint32_t>(kv.swa_row_bytes());
    layout.state_bytes = static_cast<std::uint32_t>(kv.compressor_state_bytes());
    return layout;
}

void bf16_row_to_f32(std::span<const std::uint16_t> src, std::span<float> dst) {
    const std::size_t n = std::min(src.size(), dst.size());
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = BFloat16{src[i]}.to_float();
    }
}

std::vector<std::int32_t> decode_buckets_for(std::int32_t max_sessions, std::int32_t min_decode_bucket = 0) {
    std::vector<std::int32_t> buckets{1, 2, 4, 8, 16, 24, 32, 48};
    const std::int32_t min_top = std::max<std::int32_t>(16, max_sessions);
    while (buckets.size() > 1 && buckets.back() > std::max<std::int32_t>(48, min_top)) {
        buckets.pop_back();
    }
    if (min_decode_bucket > 0) {
        std::erase_if(buckets, [min_decode_bucket](std::int32_t b) { return b < min_decode_bucket; });
    }
    return buckets;
}

std::vector<std::int32_t> prefill_buckets_for(std::int64_t chunk_tokens) {
    std::vector<std::int32_t> buckets;
    for (const std::int32_t b : {64, 128, 256, 512, 1024, 2048, 4096}) {
        if (b <= chunk_tokens || buckets.empty()) {
            buckets.push_back(b);
        }
    }
    if (std::find(buckets.begin(), buckets.end(), static_cast<std::int32_t>(chunk_tokens)) == buckets.end() &&
        chunk_tokens >= 32 && chunk_tokens <= 4096) {
        buckets.push_back(static_cast<std::int32_t>(chunk_tokens));
        std::sort(buckets.begin(), buckets.end());
    }
    return buckets;
}

}  // namespace

struct DeviceBackend::Impl {
    struct SpecBatch {
        DsparkBatchPlan plan;
        std::int32_t active_decoders = 1;
        std::vector<std::int32_t> accepted;
        std::size_t remaining = 0;
    };

    struct SessionState {
        std::int64_t position = 0;
        std::int32_t last_token = 0;
        bool has_row = false;
        bool write_pending = false;
        bool last_greedy = true;
        std::vector<float> last_logits;
        Picks picks{};

        // Speculative DSpark verification buffer.
        bool spec_active = false;
        std::int64_t spec_start_pos = 0;
        std::size_t pending_cursor = 0;
        std::int32_t pending_accepted_drafts = 0;
        std::vector<std::int32_t> pending_drafts;
        std::vector<std::int32_t> spec_fed_tokens;
        std::vector<std::vector<float>> pending_logits;
        std::optional<engram::SessionHasherState> saved_engram_state;
        std::shared_ptr<SpecBatch> spec_batch;
        std::size_t spec_batch_index = 0;
    };

    Notices& notices;
    bool deterministic_exec = false;
    std::int32_t min_decode_bucket = 0;
    bool prefill_layer_skip = false;
    std::uint32_t prefill_keep_tokens = 2560;
    bool moe_host_fill = true;
    float sampling_min_p = 0.0f;
    std::int32_t running_sessions = 1;
    std::int32_t total_kv_sets = 1;
    std::int64_t context_length = 131072;
    std::int64_t chunk_tokens = 2048;
    std::int64_t sweep_tokens = 2048;
    std::int64_t layer_skip_tail = 0;
    std::string kv_format_name = "compact_fp4_fp8";
    std::string drafter_mode_name = "off";
    std::vector<std::int32_t> device_ids;
    std::uint64_t prompt_cache_host_bytes = 0;
    std::string prompt_cache_host_source;
    std::vector<PromptCacheDir> prompt_cache_ssd_dirs;
    std::string kv_identity_str;

    // Owned stack in strict construction order (destroyed in reverse order).
    std::unique_ptr<GgufSet> main_gguf;
    std::unique_ptr<GgufSet> host_gguf;
    model::ModelArgs args;
    moe::MoeShape shape;
    std::unique_ptr<Codec> codec;
    std::vector<std::int32_t> end_ids;
    std::unique_ptr<host::HostForm> host_form;
    std::unique_ptr<reader::Reader> reader;
    std::unique_ptr<placement::UsageProfile> profile;
    std::unique_ptr<placement::Policy> policy;
    placement::Placement initial_placement;
    VramLedger vram_ledger;
    MemoryLedger host_ledger;

    std::vector<std::unique_ptr<Device>> owned_devices;
    std::vector<Device*> device_ptrs;
    std::unique_ptr<model::BackboneWeights> weights;
    std::unique_ptr<model::KvCache> kv;
    std::unique_ptr<models::deepseek::Format1Policy> kv_policy_obj;
    std::unique_ptr<engram::HashPolicy> engram_policy;
    std::unique_ptr<engram::EngramStreamer> engram;

    std::unique_ptr<hostcache::HostCache> host_cache;
    cache::PromotionPacingGate pacing_gate;
    std::unique_ptr<cache::ExpertCache> expert_cache;
    std::unique_ptr<cache::VramLoanManager> vram_loan;
    std::unique_ptr<moe::HybridColdExpertHook> cold_hook;

    std::unique_ptr<model::Backbone> backbone;
    std::unique_ptr<model::GraphRunner> graph_runner;
    std::unique_ptr<MultiSessionScheduler> scheduler;
    std::unique_ptr<MultiSessionRunner> runner;

    // Optional DSpark MTP stack.
    DsparkGatingConfig dspark_cfg{};
    bool dspark_enabled = false;
    std::unique_ptr<model::DsparkWeights> dspark_weights;
    std::unique_ptr<model::DsparkRingPool> dspark_rings;
    std::unique_ptr<model::DsparkRingScratch> dspark_ring_scratch;
    std::unique_ptr<model::DsparkDrafter> dspark_drafter;
    std::unique_ptr<DsparkAdaptiveGate> dspark_gate;
    Tensor dspark_prefill_taps_dev;
    Tensor dspark_decode_taps_dev;
    Tensor prefill_logits_dev;
    std::uint64_t next_prefill_step_id = 1;

    // Host staging buffers (preallocated once at startup).
    std::vector<std::uint16_t> logits_bf16_host;
    std::vector<SessionState> sessions;
    std::uint64_t total_dspark_accepted = 0;
    std::uint64_t total_dspark_draft_len = 0;
    std::string last_dspark_gate_reason = "DisabledByConfig";
    std::uint64_t prev_hook_hot = 0;
    std::uint64_t prev_hook_loaned = 0;
    std::uint64_t prev_hook_cpu = 0;
    std::uint64_t prev_hook_pcie = 0;
    std::uint64_t prev_hook_offline = 0;
    double prev_hook_stall = 0.0;
    bool initial_loaded = false;

    Impl(const Config& cfg, Notices& n) : notices(n) {
        deterministic_exec = cfg.get_bool("reproducible") || cfg.get_bool("deterministic_exec");
        min_decode_bucket = static_cast<std::int32_t>(cfg.get_int("graph.min_decode_bucket"));
        prefill_layer_skip = cfg.get_bool("prefill.layer_skip");
        prefill_keep_tokens = static_cast<std::uint32_t>(cfg.get_int("prefill.keep_tokens"));
        moe_host_fill = cfg.get_bool("moe.host_fill");
        sampling_min_p = static_cast<float>(cfg.get_number("sampling.min_p"));
        running_sessions = static_cast<std::int32_t>(cfg.get_int("sessions"));
        total_kv_sets = kv_sets(cfg);
        context_length = cfg.get_int("context_length");
        chunk_tokens = cfg.get_int("prefill.chunk_tokens");
        kv_format_name = cfg.get_string("kv.format");
        for (const int id : cfg.get_int_list("device.ids")) {
            device_ids.push_back(static_cast<std::int32_t>(id));
        }

        // Step 1: Open GgufSet (model, optional host_model, optional engram_file) and validate ModelArgs.
        const std::string model_path = cfg.get_string("model");
        const std::string host_model_path = cfg.get_string("host_model");
        const std::string engram_path = cfg.get_string("engram_file");
        try {
            GgufSetOptions gguf_opts;
            if (!engram_path.empty()) {
                gguf_opts.engram_file = engram_path;
                gguf_opts.allow_missing_engram_shard = true;
            }
            main_gguf = std::make_unique<GgufSet>(model_path, gguf_opts);
        } catch (const std::exception& e) {
            throw DeviceError(std::string("model: ") + e.what());
        }
        if (!host_model_path.empty()) {
            try {
                host_gguf = std::make_unique<GgufSet>(host_model_path);
                host_gguf->validate_overlay(*main_gguf);
            } catch (const std::exception& e) {
                throw DeviceError(std::string("host_model: ") + e.what());
            }
        }
        try {
            args = model::ModelArgs::from_gguf(main_gguf->metadata());
            shape = moe::MoeShape{
                .layers = args.n_layers,
                .experts = args.n_routed_experts,
                .k = args.n_activated_experts,
                .dim = args.dim,
                .inter = args.moe_inter_dim,
                .swiglu_limit = static_cast<float>(args.swiglu_limit)};
            codec = std::make_unique<TokenizerCodec>(Tokenizer(main_gguf->metadata()));
            end_ids = resolve_end_ids(*codec, main_gguf->metadata());
            kv_identity_str = compute_kv_identity(*main_gguf, host_gguf.get());
        } catch (const std::exception& e) {
            throw DeviceError(std::string("recipe: ") + e.what());
        }

        // HostForm (validates every (layer, matrix) quant format & CPU ISA before opening any GPU).
        try {
            host_form = host::make_host_form(host_gguf ? *host_gguf : *main_gguf, shape, host_gguf == nullptr);
        } catch (const std::exception& e) {
            throw DeviceError(std::string("host_form: ") + e.what());
        }

        // Reader & Prompt Cache SSD dirs.
        if (prompt_cache_wanted(cfg)) {
            prompt_cache_ssd_dirs = prepare_cache_dirs(
                cfg.prompt_cache_ssd_dirs(),
                [this](std::string_view code, std::string_view msg) { notices.warning(code, msg); });
        }
        try {
            reader::ReaderConfig rcfg;
            rcfg.cpus = cfg.get_cpus("reader.cpus");
            rcfg.depth = reader::parse_depth(cfg.get_string("reader.depth"));
            rcfg.part_bytes = static_cast<std::uint64_t>(cfg.get_int("reader.part_kib")) << 10;
            rcfg.replica_dirs = cfg.get_paths("reader.replica_dirs");
            rcfg.round_robin = cfg.get_string("reader.replica_choice") == "round_robin";
            for (const std::int32_t d : device_ids) {
                rcfg.cards.push_back(d);
            }
            rcfg.calibration_file = cfg.get_string("reader.calibration_file");
            const auto& ed = cfg.value("reader.engram_drive_depth");
            rcfg.engram_drive_depth = ed.is_string() ? 0 : ed.get<int>();
            for (const auto& dir : prompt_cache_ssd_dirs) {
                rcfg.cache_dirs.push_back(dir.path);
            }
            rcfg.warn = [this](std::string_view code, std::string_view msg) { notices.warning(code, msg); };
            reader = std::make_unique<reader::Reader>(*main_gguf, host_gguf.get(), rcfg);
        } catch (const std::exception& e) {
            throw DeviceError(std::string("reader: ") + e.what());
        }

        // Usage Profile.
        const bool is_full_1214 = (args.n_layers == 40 && args.n_routed_experts == 384);
        try {
            placement::ProfileOptions popts;
            popts.layers = static_cast<std::uint16_t>(args.n_layers);
            popts.experts = static_cast<std::uint16_t>(args.n_routed_experts);
            popts.k = static_cast<std::uint32_t>(args.n_activated_experts);
            popts.read_only = cfg.placement().profile.read_only;
            popts.shipped_only = cfg.placement().profile.shipped_only || deterministic_exec;
            if (is_full_1214) {
                if (!cfg.placement().profile.shipped.empty()) {
                    popts.shipped = cfg.placement().profile.shipped;
                } else {
                    const std::filesystem::path next_to =
                        std::filesystem::path(model_path).parent_path() / "usage-profile.shipped";
                    if (std::filesystem::exists(next_to)) {
                        popts.shipped = next_to;
                    }
                }
                popts.learned = placement::learned_profile_path(cfg.placement(), model_path);
            } else {
                popts.read_only = true;
                popts.shipped_only = true;
            }
            profile = std::make_unique<placement::UsageProfile>(placement::UsageProfile::load(popts));
        } catch (const std::exception& e) {
            throw DeviceError(std::string("usage profile: ") + e.what());
        }

        // Parse DSpark config before VRAM ledger so drafter reserve reflects --drafter off vs enabled.
        try {
            dspark_cfg = parse_drafter_option(cfg.get_string("drafter"));
            dspark_cfg.draft_max_lanes = static_cast<std::int32_t>(cfg.get_int("dspark.draft_max_lanes"));
            dspark_cfg.dinkelbach_conf_weight = static_cast<float>(cfg.get_number("dspark.dinkelbach_conf_weight"));
            dspark_cfg.dinkelbach_margin_weight = static_cast<float>(cfg.get_number("dspark.dinkelbach_margin_weight"));
            dspark_cfg.dinkelbach_bias = static_cast<float>(cfg.get_number("dspark.dinkelbach_bias"));
            dspark_cfg.modeled_base_ms = static_cast<float>(cfg.get_number("dspark.modeled_base_ms"));
            dspark_cfg.modeled_row_ms = static_cast<float>(cfg.get_number("dspark.modeled_row_ms"));
            dspark_cfg.sampled_accept_scale = static_cast<float>(cfg.get_number("dspark.sampled_accept_scale"));
            dspark_cfg.decode_buckets = decode_buckets_for(running_sessions, min_decode_bucket);
        } catch (const std::exception& e) {
            throw DeviceError(std::string("dspark: ") + e.what());
        }

        // Step 2: Exclusive 4x R9700 + 247 GiB OS RAM Memory Ledger (fail fast BEFORE opening any GPU).
        std::unique_ptr<gguf::Reader> standalone_drafter_reader;
        if (dspark_cfg.mode == DsparkMode::Standalone) {
            try {
                standalone_drafter_reader = std::make_unique<gguf::Reader>(dspark_cfg.drafter_path);
            } catch (const std::exception& e) {
                throw DeviceError(std::string("dspark: ") + e.what());
            }
        }

        std::vector<std::uint64_t> slot_bytes;
        slot_bytes.reserve(static_cast<std::size_t>(args.n_layers) * static_cast<std::size_t>(args.n_routed_experts));
        std::uint64_t routed_expert_bytes = 0;
        std::uint64_t max_expert_slot_bytes = 0;
        std::vector<std::uint64_t> layer_slot_bytes(static_cast<std::size_t>(args.n_layers), 0);
        for (int l = 0; l < args.n_layers; ++l) {
            for (int e = 0; e < args.n_routed_experts; ++e) {
                const std::uint64_t sb = host_form->slot_bytes(l, e);
                slot_bytes.push_back(sb);
                routed_expert_bytes += sb;
                layer_slot_bytes[static_cast<std::size_t>(l)] =
                    std::max(layer_slot_bytes[static_cast<std::size_t>(l)], sb);
                max_expert_slot_bytes = std::max(max_expert_slot_bytes, sb);
            }
        }

        bool has_non_mxfp4_experts = false;
        constexpr std::array<Matrix, 3> kExpertMats{Matrix::gate, Matrix::up, Matrix::down};
        for (int l = 0; l < args.n_layers && !has_non_mxfp4_experts; ++l) {
            for (const Matrix m : kExpertMats) {
                if (main_gguf->expert_type(l, m) != gguf::Type::MXFP4) {
                    has_non_mxfp4_experts = true;
                    break;
                }
            }
        }

        const auto estimate_vm = [&](const DsparkGatingConfig& dcfg) {
            return estimate_vram_model(
                VramEstimateInputs{
                    .main_gguf = *main_gguf,
                    .standalone_drafter = standalone_drafter_reader.get(),
                    .args = args,
                    .dspark_cfg = dcfg,
                    .cards = static_cast<std::uint32_t>(device_ids.size()),
                    .total_kv_sets = total_kv_sets,
                    .context_length = context_length,
                    .chunk_tokens = static_cast<int>(chunk_tokens),
                    .decode_max_rows = static_cast<int>(dcfg.decode_buckets.back()),
                    .compact_kv = (kv_format_name != "bf16_debug"),
                    .enable_fp8_repack = true,
                    .has_non_mxfp4_experts = has_non_mxfp4_experts,
                    .max_expert_slot_bytes = max_expert_slot_bytes});
        };
        const VramModel vm = estimate_vm(dspark_cfg);
        const bool drafter_is_default =
            cfg.source("drafter") == Source::default_value && dspark_cfg.mode == DsparkMode::Embedded;
        std::optional<VramModel> vm_drafter_off;
        if (drafter_is_default) {
            DsparkGatingConfig off_cfg = dspark_cfg;
            off_cfg.mode = DsparkMode::Off;
            vm_drafter_off = estimate_vm(off_cfg);
        }

        MemoryLimits mem_limits{};
        std::uint64_t host_cap = 0;
        CapSource cap_src = CapSource::set;
        try {
            mem_limits = read_memory_limits();
            const auto [c, s] = resolve_cap(cfg.memory_cap_mib(), mem_limits);
            host_cap = c;
            cap_src = s;
        } catch (const std::exception& e) {
            throw DeviceError(std::string("memory: ") + e.what());
        }

        LedgerModel lm = models::deepseek::ledger();
        if (is_full_1214) {
            lm.engram_allowance = args.engram_layer_ids.empty() ? 0 : 8 * kGiB;
        } else {
            lm.engram_allowance = args.engram_layer_ids.empty() ? 0 : 64 * kMiB;
            lm.fixed_buffers = 64 * kMiB;
        }

        const reader::Pack pack = reader::file_pack(host_form->locate(0, 0).file);
        const int lanes = std::max(1, reader->lanes(pack));
        const int workers = std::max(1, static_cast<int>(cfg.get_cpus("host.cpus").size()));
        const std::uint32_t reserve_floor =
            static_cast<std::uint32_t>(std::min<int>(std::max(2, lanes + workers), std::max(2, args.n_routed_experts)));

        LedgerInputs lin{
            .cap = host_cap,
            .cap_source = cap_src,
            .sessions = total_kv_sets,
            .context_length = context_length,
            .chunk_tokens = static_cast<int>(chunk_tokens),
            .promotion_staging_bytes = 16 * kMiB,
            .layers = static_cast<std::uint16_t>(args.n_layers),
            .experts = static_cast<std::uint16_t>(args.n_routed_experts),
            .model = lm,
            .slot_bytes = slot_bytes,
            .host_form_scratch = host_form->scratch_bytes(static_cast<int>(chunk_tokens)),
            .sweep_tokens = static_cast<int>(chunk_tokens),
            .sweep_row_scratch = host_form->sweep_row_scratch(),
            .reserve_floor = reserve_floor,
            .copies_feed_promotions = host_form->copies_feed_promotions(),
            .prompt_cache_bytes = 0,
            .cards = vm.cards,
            .register_with_hip = true,
            .engram_heap_cache = !args.engram_layer_ids.empty(),
            .routed_expert_bytes = 0,
            .vram_expert_cache = 0,
            .rlimit_memlock_soft = mem_limits.rlimit_memlock_soft,
            .non_cma_budget =
                cfg.memory_cap_mib() ? std::numeric_limits<std::uint64_t>::max() : resolve_non_cma_limit(mem_limits)};

        const auto emit_ledger = [&](const MemoryLedger& ml, const VramLedger& vl) {
            json ev = ml.event();
            json vram_entries = json::array();
            for (const auto& e : vl.entries) {
                vram_entries.push_back({{"name", e.name}, {"bytes", e.bytes}, {"kind", e.kind}});
            }
            ev["vram"] = {
                {"cards", vm.cards},
                {"usable", vl.usable},
                {"expert_cache", vl.expert_cache},
                {"card_expert_cache", vl.card_expert_cache},
                {"entries", std::move(vram_entries)}};
            notices.memory_ledger(ev);
        };

        try {
            const auto& sw = cfg.value("prefill.sweep_tokens");
            const std::optional<int> set_sweep = sw.is_string() ? std::nullopt : std::optional<int>(sw.get<int>());
            ExclusiveLedgerPlan plan = plan_exclusive_ledgers(
                ExclusiveLedgerPlanInputs{
                    .vram_model = vm,
                    .vram_model_drafter_off = vm_drafter_off,
                    .vram_floor_bytes = 0,
                    .cache_budget_mib = cfg.cache_budget_mib(),
                    .host_inputs = std::move(lin),
                    .set_sweep_tokens = set_sweep,
                    .scratch_bytes = [this](int rows) { return host_form->scratch_bytes(rows); },
                    .sweeps_run = !(deterministic_exec && running_sessions > 1),
                    .prompt_cache_enabled = prompt_cache_wanted(cfg),
                    .prompt_cache_host_mib = cfg.prompt_cache_host_mib(),
                    .check_exclusive = (is_full_1214 && vm.cards == 4),
                    .routed_expert_bytes = routed_expert_bytes,
                    .drafter_is_default = drafter_is_default},
                *profile);
            vram_ledger = std::move(plan.vram);
            host_ledger = std::move(plan.host);
            sweep_tokens = host_ledger.sweep_tokens;
            if (prompt_cache_wanted(cfg)) {
                prompt_cache_host_bytes = plan.prompt_cache.bytes;
                prompt_cache_host_source = prompt_cache_source_name(plan.prompt_cache.source);
            }
            if (plan.drafter_auto_disabled) {
                dspark_cfg.mode = DsparkMode::Off;
                notices.warning("drafter_auto_disabled", plan.drafter_notice);
            }
            emit_ledger(host_ledger, vram_ledger);
        } catch (const LedgerFailure& f) {
            if (!f.ledger.entries.empty()) {
                emit_ledger(f.ledger, f.vram);
            }
            throw DeviceError(f.what());
        }

        // Step 3: Open amiom::Device handles for device.ids (caller wraps with scripts/device-run).
        try {
            owned_devices.reserve(device_ids.size());
            device_ptrs.reserve(device_ids.size());
            for (const std::int32_t id : device_ids) {
                owned_devices.push_back(std::make_unique<Device>(id));
                device_ptrs.push_back(owned_devices.back().get());
            }
        } catch (const std::exception& e) {
            throw DeviceError(std::string("device: ") + e.what());
        }

        const int world_size = static_cast<int>(device_ptrs.size());

        // Step 4: Plan initial Placement (79 massive pins + marginal-utility EP4 + HostCache fill order)
        // before allocating ExpertSlotTable pools so ExpertCache::start_initial_load() owns all initial loads.
        try {
            placement::Config pcfg = cfg.placement();
            if (cfg.source("prefill.short_prompt_bypass_tokens") >=
                    cfg.source("placement.hysteresis.short_prompt_bypass_tokens") &&
                cfg.source("prefill.short_prompt_bypass_tokens") != Source::default_value) {
                pcfg.hysteresis.short_prompt_bypass_tokens =
                    static_cast<int>(cfg.get_int("prefill.short_prompt_bypass_tokens"));
            }
            if (deterministic_exec) {
                pcfg.policy = "static";
            }
            policy = placement::make_policy(pcfg);

            placement::Budgets budgets{
                .layers = static_cast<std::uint16_t>(args.n_layers),
                .experts = static_cast<std::uint16_t>(args.n_routed_experts),
                .picks = static_cast<std::uint16_t>(args.n_activated_experts),
                .cards = {},
                .host = host_ledger.host,
                .drives = {reader->drives().begin(), reader->drives().end()}};
            for (int r = 0; r < world_size; ++r) {
                budgets.cards.push_back(
                    placement::CardBudget{
                        .cache_bytes = vram_ledger.card_expert_cache, .slot_bytes = layer_slot_bytes});
            }
            const placement::WarmStartConfig wsc{
                .pin_massive = is_full_1214, .uniform_slots = false, .keep_spare = !deterministic_exec};
            if (deterministic_exec) {
                initial_placement = policy->initial(budgets, *profile);
            } else {
                initial_placement = policy->initial(budgets, *profile, wsc);
            }
        } catch (const std::exception& e) {
            throw DeviceError(std::string("placement: ") + e.what());
        }

        // Initialize BackboneWeights (with empty ExpertSlotTable pools sized from initial_placement),
        // KvCache, EngramStreamer, HostCache, ExpertCache, VramLoan, HybridColdExpertHook, Backbone,
        // GraphRunner, MultiSessionScheduler/Runner, and DSpark.
        try {
            model::WeightLoadConfig wcfg;
            wcfg.world_size = world_size;
            if (!engram_path.empty()) {
                wcfg.engram_file = engram_path;
            }
            wcfg.vram_expert_budget_bytes = static_cast<std::size_t>(vram_ledger.card_expert_cache);
            wcfg.enable_fp8_repack = true;
            wcfg.skip_expert_upload = true;
            wcfg.expert_pool_slots.resize(static_cast<std::size_t>(world_size));
            for (int r = 0; r < world_size; ++r) {
                wcfg.expert_pool_slots[static_cast<std::size_t>(r)] =
                    initial_placement.cards[static_cast<std::size_t>(r)].slots;
            }
            weights =
                std::make_unique<model::BackboneWeights>(model::load_backbone_weights(*main_gguf, device_ptrs, wcfg));
        } catch (const std::exception& e) {
            throw DeviceError(std::string("weights: ") + e.what());
        }

        try {
            const model::KvMode kv_mode =
                (kv_format_name == "bf16_debug") ? model::KvMode::Bf16Debug : model::KvMode::CompactFp4Fp8;
            kv = std::make_unique<model::KvCache>(
                weights->args,
                device_ptrs,
                model::KvCacheConfig{
                    .world_size = world_size,
                    .max_sessions = total_kv_sets,
                    .context_length = context_length,
                    .chunk_tokens = static_cast<int>(chunk_tokens),
                    .mode = kv_mode});
            kv_policy_obj = std::make_unique<models::deepseek::Format1Policy>(build_kv_layout(*kv));
        } catch (const std::exception& e) {
            throw DeviceError(std::string("kv_cache: ") + e.what());
        }

        if (!weights->args.engram_layer_ids.empty()) {
            try {
                engram_policy = engram::HashPolicy::open(*main_gguf);
                engram::EngramStreamConfig ecfg;
                ecfg.row_cache_bytes = is_full_1214 ? (8ULL << 30) : (64ULL << 20);
                ecfg.max_rows = static_cast<std::size_t>(std::max<std::int64_t>(chunk_tokens, 64));
                engram = std::make_unique<engram::EngramStreamer>(*main_gguf, *engram_policy, device_ptrs, ecfg);
            } catch (const std::exception& e) {
                throw DeviceError(std::string("engram: ") + e.what());
            }
        }

        // Load DSpark weights and device buffers BEFORE allocating/pinning HostCache so DSpark's
        // 7.94-8.51 GB load-time staging/page-cache transient never stacks atop the pinned THP pool.
        if (dspark_cfg.mode != DsparkMode::Off) {
            try {
                const model::DsparkLoadConfig dlcfg{.world_size = world_size, .enable_fp8_repack = true};
                if (dspark_cfg.mode == DsparkMode::Embedded) {
                    dspark_weights = std::make_unique<model::DsparkWeights>(
                        model::load_dspark_weights(*main_gguf, weights->args, device_ptrs, dlcfg));
                    drafter_mode_name = "embedded";
                } else {
                    dspark_weights = std::make_unique<model::DsparkWeights>(
                        model::load_dspark_weights(*standalone_drafter_reader, weights->args, device_ptrs, dlcfg));
                    drafter_mode_name = "standalone";
                }
                const model::DsparkKvMode dkv =
                    (kv_format_name == "bf16_debug") ? model::DsparkKvMode::Bf16Debug : model::DsparkKvMode::CompactFp8;
                dspark_rings = std::make_unique<model::DsparkRingPool>(
                    dspark_weights->config,
                    device_ptrs,
                    model::DsparkRingConfig{
                        .world_size = world_size,
                        .max_sessions = total_kv_sets,
                        .window_size = dspark_weights->config.window_size,
                        .block_size = dspark_weights->config.block_size,
                        .mode = dkv});
                const std::size_t max_ring_rows =
                    std::max<std::size_t>(128u, static_cast<std::size_t>(dspark_cfg.decode_buckets.back()));
                dspark_ring_scratch = std::make_unique<model::DsparkRingScratch>(
                    model::DsparkRingScratch::allocate(device_ptrs, max_ring_rows, dspark_weights->config, dkv));
                dspark_gate = std::make_unique<DsparkAdaptiveGate>(dspark_cfg);
                dspark_prefill_taps_dev = create_device_tensor(
                    Shape({128, 3 * static_cast<std::size_t>(args.dim)}), DataType::BF16, *device_ptrs[0]);
                dspark_decode_taps_dev = create_device_tensor(
                    Shape(
                        {static_cast<std::size_t>(dspark_cfg.decode_buckets.back()),
                         3 * static_cast<std::size_t>(args.dim)}),
                    DataType::BF16,
                    *device_ptrs[0]);
            } catch (const std::exception& e) {
                if (dspark_cfg.mode == DsparkMode::Standalone) {
                    throw DeviceError(std::string("dspark: ") + e.what());
                }
                // Embedded drafter absent (e.g. small fixture or stripped model): degrade cleanly to off.
                notices.warning("dspark_unavailable", std::string("embedded drafter unavailable: ") + e.what());
                dspark_weights.reset();
                dspark_rings.reset();
                dspark_ring_scratch.reset();
                dspark_gate.reset();
                dspark_cfg.mode = DsparkMode::Off;
                drafter_mode_name = "off";
                dspark_enabled = false;
                last_dspark_gate_reason = "DisabledByConfig";
            }
        } else {
            drafter_mode_name = "off";
            last_dspark_gate_reason = "DisabledByConfig";
        }

        // HostCache + ExpertCache + VramLoanManager + HybridColdExpertHook.
        try {
            std::vector<std::array<FileRange, 3>> expert_records;
            expert_records.reserve(
                static_cast<std::size_t>(args.n_layers) * static_cast<std::size_t>(args.n_routed_experts));
            for (int l = 0; l < args.n_layers; ++l) {
                for (int e = 0; e < args.n_routed_experts; ++e) {
                    expert_records.push_back(host_form->locate_slices(l, e));
                }
            }

            hostcache::HostCacheConfig hcfg;
            hcfg.layers = static_cast<std::uint16_t>(args.n_layers);
            hcfg.experts = static_cast<std::uint16_t>(args.n_routed_experts);
            hcfg.register_with_hip = true;
            hcfg.fill_cpus = cfg.get_cpus("reader.cpus");
            hcfg.warn = [this](std::string_view code, std::string_view msg) { notices.warning(code, msg); };
            host_cache = std::make_unique<hostcache::HostCache>(host_ledger.host, expert_records, *reader, hcfg);

            cache::ExpertCacheConfig eccfg;
            eccfg.promotion_chunk_bytes = static_cast<std::size_t>(cfg.get_int("cache.promotion_chunk_kib")) << 10;
            eccfg.enable_d2h_demotion = !deterministic_exec;
            eccfg.copies_feed_promotions = host_form->copies_feed_promotions();
            // HysteresisPolicy owns exclusive Host GC via Decisions::host_evict; avoid double-evicting on commit.
            eccfg.gc_duplicates_on_commit = false;
            eccfg.cpus = cfg.get_cpus("reader.cpus");
            eccfg.warn = [this](std::string_view code, std::string_view msg) { notices.warning(code, msg); };
            eccfg.upload = [this](int rank, bool on) { reader->uploading(rank, on); };
            expert_cache = std::make_unique<cache::ExpertCache>(
                device_ptrs, weights->expert_slots, host_cache.get(), reader.get(), pacing_gate, eccfg, expert_records);

            vram_loan = std::make_unique<cache::VramLoanManager>(cache::VramLoanConfig{
                .enabled = !deterministic_exec && cfg.get_bool("vram_loan.enabled"),
                .hysteresis = static_cast<float>(cfg.get_number("vram_loan.hysteresis")),
                .min_gain = static_cast<float>(cfg.get_number("vram_loan.min_gain"))});

            moe::HybridDispatchConfig hdcfg;
            hdcfg.max_rows = static_cast<int>(chunk_tokens);
            hdcfg.decode_max_rows = static_cast<int>(dspark_cfg.decode_buckets.back());
            hdcfg.spin_us = static_cast<int>(cfg.get_int("host.spin_us"));
            hdcfg.worker_cpus = cfg.get_cpus("host.cpus");
            hdcfg.h2d_saturation_queue_us = cfg.get_number("hybrid.h2d_saturation_queue_us");
            hdcfg.deterministic_reduce = deterministic_exec;
            hdcfg.step_progress = [this] { notices.step_progress(); };
            // Step Thread is already pinned to threads.step_cpu by app/main.cpp; temporarily expand
            // the calling thread's affinity with host.cpus so ThreadPool can validate and pin workers.
            cpu_set_t saved_affinity;
            const bool have_saved = (sched_getaffinity(0, sizeof saved_affinity, &saved_affinity) == 0);
            struct AffinityGuard {
                bool active = false;
                cpu_set_t saved{};
                ~AffinityGuard() {
                    if (active) {
                        (void)sched_setaffinity(0, sizeof saved, &saved);
                    }
                }
            } affinity_guard{have_saved, saved_affinity};
            if (have_saved) {
                cpu_set_t expanded = saved_affinity;
                for (const int cpu : hdcfg.worker_cpus) {
                    if (cpu >= 0 && cpu < CPU_SETSIZE) {
                        CPU_SET(cpu, &expanded);
                    }
                }
                (void)sched_setaffinity(0, sizeof expanded, &expanded);
            }
            cold_hook = std::make_unique<moe::HybridColdExpertHook>(
                device_ptrs, host_form.get(), host_cache.get(), expert_cache.get(), policy.get(), shape, hdcfg);
            cold_hook->set_mode(parse_hybrid_mode(cfg.get_string("hybrid.mode")));
        } catch (const std::exception& e) {
            throw DeviceError(std::string("placement: ") + e.what());
        }

        // Backbone, GraphRunner, MultiSessionScheduler, MultiSessionRunner.
        try {
            backbone = std::make_unique<model::Backbone>(*weights, static_cast<std::size_t>(context_length));
            model::GraphBucketConfig gcfg;
            gcfg.decode_buckets = decode_buckets_for(running_sessions, min_decode_bucket);
            gcfg.prefill_buckets = prefill_buckets_for(chunk_tokens);
            gcfg.enable_graphs = true;
            gcfg.max_decode_logit_rows = static_cast<std::size_t>(gcfg.decode_buckets.back());
            gcfg.max_prefill_logit_rows = 1;
            graph_runner = std::make_unique<model::GraphRunner>(*backbone, *kv, gcfg);

            auto large_bar_flags = std::make_unique<bool[]>(owned_devices.size());
            for (std::size_t i = 0; i < owned_devices.size(); ++i) {
                large_bar_flags[i] = owned_devices[i]->is_large_bar();
            }
            const RebarStartupReport rebar_report = build_rebar_startup_report(
                world_size,
                std::span<const bool>(large_bar_flags.get(), owned_devices.size()),
                map_rebar_transport(graph_runner->decode_buffers().active_p2p_transport()));
            notices.diag(rebar_report.diag);
            if (rebar_report.warning_message.has_value()) {
                notices.warning("rebar_disabled", *rebar_report.warning_message);
            }

            MultiSessionSchedulerConfig scfg;
            scfg.max_sessions = running_sessions;
            scfg.max_context_per_session = context_length;
            scfg.prefill_chunk_tokens = chunk_tokens;
            scfg.max_prefill_chunk_tokens = gcfg.prefill_buckets.back();
            scfg.decode_buckets = gcfg.decode_buckets;
            scfg.prefill_buckets = gcfg.prefill_buckets;
            scfg.reproducible_mode = deterministic_exec;
            scheduler = std::make_unique<MultiSessionScheduler>(scfg);
            runner = std::make_unique<MultiSessionRunner>(*scheduler, *graph_runner, *kv);
        } catch (const std::exception& e) {
            throw DeviceError(std::string("layer_stack: ") + e.what());
        }

        if (prefill_layer_skip && is_full_1214) {
            const auto sl = models::deepseek::skip_layout(args);
            layer_skip_tail = model::ced_exact_tail_rows(args, sl);
        }

        // Finish DSparkDrafter construction now that Backbone is ready.
        if (dspark_weights != nullptr) {
            try {
                dspark_drafter = std::make_unique<model::DsparkDrafter>(
                    *dspark_weights,
                    weights->embed,
                    *backbone,
                    device_ptrs,
                    model::DsparkDraftConfig{.enable_graphs = true});
                dspark_enabled = true;
                last_dspark_gate_reason = "Enabled";
            } catch (const std::exception& e) {
                if (dspark_cfg.mode == DsparkMode::Standalone) {
                    throw DeviceError(std::string("dspark: ") + e.what());
                }
                notices.warning("dspark_unavailable", std::string("embedded drafter unavailable: ") + e.what());
                dspark_drafter.reset();
                dspark_cfg.mode = DsparkMode::Off;
                drafter_mode_name = "off";
                dspark_enabled = false;
                last_dspark_gate_reason = "DisabledByConfig";
            }
        }

        prefill_logits_dev = create_device_tensor(
            Shape({1u, static_cast<std::size_t>(args.vocab_size)}), DataType::BF16, *device_ptrs[0]);

        // Preallocate host staging and per-session state.
        const std::size_t max_logit_rows = static_cast<std::size_t>(graph_runner->config().decode_buckets.back());
        logits_bf16_host.resize(max_logit_rows * static_cast<std::size_t>(args.vocab_size), 0);
        sessions.resize(static_cast<std::size_t>(total_kv_sets));
        for (std::int32_t s = 0; s < total_kv_sets; ++s) {
            sessions[static_cast<std::size_t>(s)].last_logits.resize(static_cast<std::size_t>(args.vocab_size), 0.0f);
            sessions[static_cast<std::size_t>(s)].picks.dspark_gate_reason = last_dspark_gate_reason;
            if (s < scheduler->config().max_sessions) {
                (void)scheduler->admit(static_cast<std::uint64_t>(s) + 1u, context_length, 0);
            }
        }
    }

    ~Impl() {
        for (Device* d : device_ptrs) {
            if (d != nullptr) {
                try {
                    d->synchronize();
                } catch (...) {  // NOLINT(bugprone-empty-catch) -- noexcept destructor cleanup
                }
            }
        }
    }

    SessionState& session_state(std::int32_t s) {
        if (s < 0 || s >= total_kv_sets) {
            throw std::invalid_argument("DeviceBackend: session out of range: " + std::to_string(s));
        }
        return sessions[static_cast<std::size_t>(s)];
    }

    const SessionState& session_state(std::int32_t s) const {
        if (s < 0 || s >= total_kv_sets) {
            throw std::invalid_argument("DeviceBackend: session out of range: " + std::to_string(s));
        }
        return sessions[static_cast<std::size_t>(s)];
    }

    void commit_ready_loads() {
        auto ec_results = expert_cache->commit();
        auto hc_results = host_cache->commit_loads();
        if (ec_results.empty() && hc_results.empty()) {
            return;
        }
        std::vector<placement::Result> results;
        results.reserve(ec_results.size() + hc_results.size());
        results.insert(results.end(), ec_results.begin(), ec_results.end());
        results.insert(results.end(), hc_results.begin(), hc_results.end());
        const placement::Tick tick{
            .phase = placement::Phase::decode,
            .tokens = 0,
            .results = results,
            .hints = {},
            .transients = {},
            .io = {},
        };
        const placement::Decisions decisions = policy->tick(tick);
        host_cache->check(decisions);
        host_cache->apply(decisions);
        expert_cache->apply(decisions);
        const std::span<const float> heat = policy->heat();
        if (!heat.empty()) {
            host_cache->set_heat(heat);
        }
    }

    void attribute_hook_deltas(std::span<const std::int32_t> active_sessions) {
        const auto& t = cold_hook->telemetry();
        const std::uint64_t d_hot = t.hot_picks - prev_hook_hot;
        const std::uint64_t d_loaned = t.loaned_picks - prev_hook_loaned;
        const std::uint64_t d_cpu = t.host_cpu_picks - prev_hook_cpu;
        const std::uint64_t d_pcie = t.host_pcie_picks - prev_hook_pcie;
        const std::uint64_t d_off = t.offline_picks - prev_hook_offline;
        const double d_stall = t.stall_ms - prev_hook_stall;
        prev_hook_hot = t.hot_picks;
        prev_hook_loaned = t.loaned_picks;
        prev_hook_cpu = t.host_cpu_picks;
        prev_hook_pcie = t.host_pcie_picks;
        prev_hook_offline = t.offline_picks;
        prev_hook_stall = t.stall_ms;

        if (active_sessions.empty()) {
            return;
        }
        const std::size_t n = active_sessions.size();
        for (std::size_t i = 0; i < n; ++i) {
            auto& p = sessions[static_cast<std::size_t>(active_sessions[i])].picks;
            const std::uint64_t h = d_hot / n + (i == 0 ? d_hot % n : 0);
            const std::uint64_t l = d_loaned / n + (i == 0 ? d_loaned % n : 0);
            const std::uint64_t c = d_cpu / n + (i == 0 ? d_cpu % n : 0);
            const std::uint64_t pc = d_pcie / n + (i == 0 ? d_pcie % n : 0);
            const std::uint64_t o = d_off / n + (i == 0 ? d_off % n : 0);
            p.hot_picks += h + l;
            p.loaned_picks += l;
            p.host_cpu_picks += c;
            p.host_pcie_picks += pc;
            p.host_picks += c + pc;
            p.offline_picks += o;
            p.routed_picks += h + l + c + pc + o;
            p.stall_ms += d_stall / static_cast<double>(n);
        }
    }

    void flush_speculative(std::int32_t s) {
        SessionState& st = session_state(s);
        if (!st.spec_active) {
            return;
        }
        const std::int32_t accepted_rows = 1 + st.pending_accepted_drafts;
        if (dspark_rings) {
            dspark_rings->rollback_to_accepted(s, st.spec_start_pos + accepted_rows);
        }
        if (engram && st.saved_engram_state) {
            engram->restore_session_state(s, *st.saved_engram_state);
            // Advance Engram hasher state by the exact accepted tokens.
            const std::int32_t n_acc =
                std::min<std::int32_t>(accepted_rows, static_cast<std::int32_t>(st.spec_fed_tokens.size()));
            if (n_acc > 0) {
                std::vector<std::int32_t> tail;
                const auto& prev = *st.saved_engram_state;
                tail.reserve(static_cast<std::size_t>(prev.tail_len) + static_cast<std::size_t>(n_acc));
                for (std::uint8_t i = 0; i < prev.tail_len; ++i) {
                    tail.push_back(prev.tail[i]);
                }
                for (std::int32_t i = 0; i < n_acc; ++i) {
                    tail.push_back(st.spec_fed_tokens[static_cast<std::size_t>(i)]);
                }
                const std::size_t keep = std::min<std::size_t>(tail.size(), engram::kHistory);
                const std::span<const std::int32_t> tail_span(tail.data() + tail.size() - keep, keep);
                engram->seed_session(s, st.spec_start_pos + n_acc, tail_span);
            }
            st.saved_engram_state.reset();
        }
        if (st.spec_batch) {
            if (st.spec_batch_index < st.spec_batch->accepted.size()) {
                st.spec_batch->accepted[st.spec_batch_index] = accepted_rows;
            }
            if (st.spec_batch->remaining > 0) {
                --st.spec_batch->remaining;
            }
            if (st.spec_batch->remaining == 0 && dspark_gate && !st.spec_batch->plan.decisions.empty()) {
                dspark_gate->observe_step(st.spec_batch->plan, st.spec_batch->accepted, st.spec_batch->active_decoders);
            }
            st.spec_batch.reset();
        }
        st.picks.dspark_accepted_tokens += static_cast<std::uint64_t>(accepted_rows);
        st.picks.dspark_draft_len += static_cast<std::uint64_t>(st.pending_drafts.size());
        total_dspark_accepted += static_cast<std::uint64_t>(accepted_rows);
        total_dspark_draft_len += static_cast<std::uint64_t>(st.pending_drafts.size());
        st.spec_active = false;
        st.pending_drafts.clear();
        st.spec_fed_tokens.clear();
        st.pending_logits.clear();
        st.pending_cursor = 0;
        st.pending_accepted_drafts = 0;
    }

    void copy_logits_rows_to_host(const Tensor& logits_rank0, std::size_t row_count) {
        const std::size_t vocab = static_cast<std::size_t>(args.vocab_size);
        const std::size_t need = row_count * vocab;
        if (logits_bf16_host.size() < need) {
            logits_bf16_host.resize(need);
        }
        amiom::copy_to_host(
            device_ptrs[0]->compute_stream(),
            logits_rank0,
            0,
            std::as_writable_bytes(std::span<std::uint16_t>(logits_bf16_host.data(), need)));
        device_ptrs[0]->compute_stream().synchronize();
    }

    SessionKvBounds sync_scheduler_session(std::int32_t s, std::int64_t pos) {
        if (s < scheduler->config().max_sessions) {
            const SessionKvBounds cur = scheduler->session_bounds(s);
            if (cur.kv_len != pos) {
                if (pos > cur.kv_len) {
                    scheduler->advance_restored(s, pos);
                } else {
                    scheduler->release(s);
                    const auto admitted = scheduler->admit(static_cast<std::uint64_t>(s) + 1u, context_length, pos);
                    if (!admitted || *admitted != s) {
                        throw DeviceError("MultiSessionScheduler: failed to re-admit session " + std::to_string(s));
                    }
                }
            }
            return scheduler->session_bounds(s);
        }
        return SessionKvBounds{
            .session = s,
            .kv_start = static_cast<std::int64_t>(s) * scheduler->kv_stride(),
            .kv_len = pos,
            .max_context = context_length};
    }

    ScheduledStep make_window_step(
        std::span<const std::pair<std::int32_t, PartKind>> sess_kinds, std::span<const std::int32_t> row_counts) {
        ScheduledStep step;
        step.is_chunk = false;
        std::int32_t live = 0;
        for (std::size_t i = 0; i < sess_kinds.size(); ++i) {
            const std::int32_t s = sess_kinds[i].first;
            const std::int64_t pos = kv->session_position(s);
            const SessionKvBounds bounds = sync_scheduler_session(s, pos);
            step.decode_rows.push_back(
                ScheduledDecodeRow{
                    .session = s, .kind = sess_kinds[i].second, .rows = row_counts[i], .bounds = bounds});
            live += row_counts[i];
        }
        step.live_rows = live;
        step.active_decoders = static_cast<std::int32_t>(sess_kinds.size());
        step.bucket_rows = select_graph_bucket(graph_runner->config().decode_buckets, live);
        return step;
    }
};

DeviceBackend::DeviceBackend(const Config& config, Notices& notices) : impl_(std::make_unique<Impl>(config, notices)) {}

DeviceBackend::~DeviceBackend() = default;

ModelInfo DeviceBackend::info() const {
    const double kv_mib =
        static_cast<double>(impl_->kv->total_vram_bytes(0) * impl_->device_ptrs.size()) / static_cast<double>(kMiB);
    std::uint32_t cache_slots = 0;
    for (int r = 0; r < static_cast<int>(impl_->device_ptrs.size()); ++r) {
        for (const auto& pool : impl_->weights->expert_slots.pools[static_cast<std::size_t>(r)]) {
            cache_slots += static_cast<std::uint32_t>(pool.expert_ids.size());
        }
    }
    const double usable_mib = static_cast<double>(impl_->vram_ledger.usable) / static_cast<double>(kMiB);
    const std::size_t alloc_bytes = total_allocated_vram_bytes();
    const double alloc_mib = static_cast<double>(alloc_bytes) / static_cast<double>(kMiB);
    return ModelInfo{
        .vocab = impl_->codec->vocab(),
        .end_ids = impl_->end_ids,
        .max_context = impl_->context_length,
        .kv_mib = kv_mib,
        .cache_slots = cache_slots,
        .sessions = impl_->running_sessions,
        .chunk_tokens = impl_->chunk_tokens,
        .sweep_tokens = impl_->sweep_tokens,
        .layer_skip_tail = impl_->layer_skip_tail,
        .kv_identity = impl_->kv_identity_str,
        .prompt_cache_host_bytes = impl_->prompt_cache_host_bytes,
        .prompt_cache_host_source = impl_->prompt_cache_host_source,
        .kv_sets = impl_->total_kv_sets,
        .prompt_cache_device_bytes =
            impl_->total_kv_sets > impl_->running_sessions
                ? (impl_->kv->total_vram_bytes(0) / static_cast<std::size_t>(impl_->total_kv_sets)) *
                      static_cast<std::size_t>(impl_->total_kv_sets - impl_->running_sessions)
                : 0u,
        .prompt_cache_ssd_dirs = impl_->prompt_cache_ssd_dirs,
        .model = std::string(models::deepseek::kServedName),
        .restore_ids = models::deepseek::kConstants.restore_ids,
        .kv_format = impl_->kv_format_name,
        .device_ids = impl_->device_ids,
        .drafter_mode = impl_->drafter_mode_name,
        .prefill_keep_tokens = static_cast<std::int64_t>(impl_->prefill_keep_tokens),
        .vram_mib = std::make_pair(usable_mib, alloc_mib),
        .vram_allocated_bytes = static_cast<std::uint64_t>(alloc_bytes)};
}

const Codec& DeviceBackend::codec() const { return *impl_->codec; }

void DeviceBackend::load_initial_experts(bool wait) {
    if (impl_->initial_loaded) {
        return;
    }
    impl_->initial_loaded = true;
    impl_->expert_cache->start_initial_load(impl_->initial_placement.cards, [this](const cache::InitialLoadReport& r) {
        impl_->notices.cache_loaded(r.ms, r.experts, r.failed);
    });
    const auto make_host_report = [this](double ms, std::uint32_t experts, std::uint32_t failed, std::uint64_t bytes) {
        HostCacheLoadReport rep{.ms = ms, .experts = experts, .failed = failed, .bytes = bytes};
        if (impl_->host_cache) {
            const hostcache::ThpPoolStats thp = impl_->host_cache->pool().verify_anon_huge_pages();
            rep.collapse_chunks_failed = thp.collapse_chunks_failed;
            rep.thp_mapped_bytes = thp.mapped_bytes;
            rep.anon_huge_bytes = thp.anon_huge_bytes;
        }
        return rep;
    };
    const auto& host_loads = impl_->initial_placement.host_loads;
    const bool start_host = impl_->moe_host_fill && !host_loads.empty();
    if (start_host) {
        impl_->host_cache->start_fill(host_loads, [this, make_host_report](const hostcache::HostCacheLoadReport& r) {
            impl_->notices.host_cache_loaded(make_host_report(r.ms, r.experts, r.failed, r.bytes));
        });
    } else {
        impl_->notices.host_cache_loaded(make_host_report(0.0, 0, 0, 0));
    }
    if (wait) {
        impl_->expert_cache->wait_initial_load();
        if (start_host) {
            impl_->host_cache->wait_fill();
        }
        if (impl_->deterministic_exec) {
            impl_->expert_cache->freeze();
        }
    }
}

void DeviceBackend::reset(std::int32_t session) {
    auto& st = impl_->session_state(session);
    impl_->flush_speculative(session);
    impl_->kv->reset_session(session);
    if (impl_->engram) {
        impl_->engram->reset_session(session);
    }
    if (impl_->dspark_rings) {
        impl_->dspark_rings->reset_session(session);
    }
    st.position = 0;
    st.last_token = 0;
    st.has_row = false;
    st.write_pending = false;
    st.last_greedy = true;
    st.picks = Picks{};
    st.picks.dspark_gate_reason = impl_->dspark_enabled ? "Enabled" : "DisabledByConfig";
}

std::int64_t DeviceBackend::position(std::int32_t session) const { return impl_->session_state(session).position; }

void DeviceBackend::prefill(std::int32_t session, std::span<const std::int32_t> ids, std::size_t full_from) {
    if (ids.empty()) {
        throw std::invalid_argument("DeviceBackend::prefill: empty ids");
    }
    auto& st = impl_->session_state(session);
    if (st.write_pending) {
        throw std::logic_error("DeviceBackend::prefill: write_rows pending restore or reset");
    }
    impl_->flush_speculative(session);
    if (st.position + static_cast<std::int64_t>(ids.size()) > impl_->context_length) {
        throw std::invalid_argument("DeviceBackend::prefill: exceeds context_length");
    }
    if (impl_->vram_loan && impl_->vram_loan->is_active()) {
        impl_->vram_loan->yield_before_prefill(
            impl_->graph_runner->prefill_scratch_lease(), *impl_->expert_cache, *impl_->policy);
    }
    impl_->commit_ready_loads();

    const std::int64_t start_pos = st.position;
    (void)impl_->sync_scheduler_session(session, start_pos);

    const std::uint32_t max_chunk = static_cast<std::uint32_t>(impl_->graph_runner->config().prefill_buckets.back());
    const model::PrefillInputs prefill_in{
        .step_id_base = impl_->next_prefill_step_id,
        .token_ids = ids,
        .start_pos = start_pos,
        .chunk_tokens = max_chunk,
        .full_from_positions = {},
        .debug = nullptr,
    };
    model::HeadOutputs head_out{};
    head_out.logit_start_row = model::kLogitStartFromTail;
    head_out.logit_row_count = 1u;
    head_out.logits_rank0 = &impl_->prefill_logits_dev;
    head_out.compute_argmax = false;

    const model::CedConfig ced_cfg{
        .prefill_keep_tokens = impl_->prefill_keep_tokens,
        .enable_ced = impl_->prefill_layer_skip && (full_from > 0 || ids.size() > impl_->prefill_keep_tokens),
        .sweep_tokens = static_cast<std::uint32_t>(impl_->sweep_tokens),
        .dspark_tap_rows = 128u};
    Tensor tail_view;
    Tensor* taps_out = nullptr;
    if (impl_->dspark_enabled) {
        const std::size_t tail_rows = std::min<std::size_t>(128u, ids.size());
        tail_view = impl_->dspark_prefill_taps_dev.view(
            0, Shape({tail_rows, 3 * static_cast<std::size_t>(impl_->args.dim)}), DataType::BF16);
        taps_out = &tail_view;
    }

    model::CedStats ced_stats{};
    impl_->graph_runner->run_prefill(
        *impl_->kv,
        impl_->engram.get(),
        *impl_->cold_hook,
        nullptr,
        session,
        prefill_in,
        head_out,
        ced_cfg,
        taps_out,
        &ced_stats);
    impl_->next_prefill_step_id +=
        std::max<std::uint64_t>(1u, static_cast<std::uint64_t>(ced_stats.chunks_skipped) + ced_stats.chunks_full);
    impl_->cold_hook->end_step();
    const std::array<std::int32_t, 1> active{session};
    impl_->attribute_hook_deltas(active);

    impl_->copy_logits_rows_to_host(impl_->prefill_logits_dev, 1);
    bf16_row_to_f32(
        std::span<const std::uint16_t>(
            impl_->logits_bf16_host.data(), static_cast<std::size_t>(impl_->args.vocab_size)),
        st.last_logits);
    const std::int64_t prev_pos = st.position;
    st.position += static_cast<std::int64_t>(ids.size());
    st.last_token = ids.back();
    st.has_row = true;
    (void)impl_->sync_scheduler_session(session, st.position);

    if (impl_->dspark_enabled && impl_->dspark_rings) {
        if (prev_pos == 0) {
            impl_->dspark_rings->prime_prompt_tail_128(
                *impl_->dspark_weights, session, st.position, tail_view, *impl_->dspark_ring_scratch);
        } else {
            const std::int64_t tail_start = st.position - static_cast<std::int64_t>(tail_view.shape()[0]);
            impl_->dspark_rings->update_context_from_taps(
                *impl_->dspark_weights, session, tail_start, tail_view, *impl_->dspark_ring_scratch);
        }
    }
}

void DeviceBackend::end_prompt(std::int32_t session, bool /*completed*/, std::int64_t /*prompt_tokens*/) {
    (void)impl_->session_state(session);
}

void DeviceBackend::window(std::span<const Part> parts) {
    if (parts.empty()) {
        throw std::invalid_argument("DeviceBackend::window: empty parts");
    }

    // Check which parts can be served directly from a buffered DSpark verify step (0 GPU work).
    std::vector<const Part*> gpu_parts;
    gpu_parts.reserve(parts.size());
    bool all_decode_single = true;
    for (const Part& p : parts) {
        if (p.ids.empty()) {
            throw std::invalid_argument("DeviceBackend::window: empty part ids");
        }
        auto& st = impl_->session_state(p.session);
        if (st.write_pending) {
            throw std::logic_error("DeviceBackend::window: write_rows pending restore or reset");
        }
        if (st.position + static_cast<std::int64_t>(p.ids.size()) > impl_->context_length) {
            throw std::invalid_argument("DeviceBackend::window: exceeds context_length");
        }
        if (p.kind == PartKind::decode && p.ids.size() == 1 && st.spec_active &&
            st.pending_cursor <= st.pending_drafts.size() && p.ids[0] == st.pending_drafts[st.pending_cursor - 1]) {
            // Draft matched! Serve next verified logit row from host buffer with zero GPU work.
            st.last_logits = st.pending_logits[st.pending_cursor];
            st.pending_cursor += 1;
            st.pending_accepted_drafts += 1;
            impl_->kv->on_step_fed(p.session, 1, false);
            st.position += 1;
            st.last_token = p.ids[0];
            st.has_row = true;
            continue;
        }
        if (st.spec_active) {
            impl_->flush_speculative(p.session);
        }
        if (p.kind != PartKind::decode || p.ids.size() != 1) {
            all_decode_single = false;
        }
        gpu_parts.push_back(&p);
    }

    if (gpu_parts.empty()) {
        return;
    }
    impl_->commit_ready_loads();

    if (all_decode_single && impl_->vram_loan && !impl_->vram_loan->is_active()) {
        (void)impl_->vram_loan->acquire_for_decode(
            impl_->graph_runner->prefill_scratch_lease(), *impl_->expert_cache, *impl_->policy);
    }

    // Speculative DSpark path when enabled and every remaining part is a 1-token decode row.
    if (impl_->dspark_enabled && all_decode_single && impl_->dspark_drafter && impl_->dspark_gate &&
        impl_->dspark_rings) {
        const std::int32_t active_decoders = static_cast<std::int32_t>(gpu_parts.size());
        std::vector<DsparkDraftSignal> signals;
        std::vector<model::DsparkDraftRequest> draft_reqs;
        std::vector<std::size_t> draft_idx;
        signals.reserve(gpu_parts.size());

        for (std::size_t i = 0; i < gpu_parts.size(); ++i) {
            const Part& p = *gpu_parts[i];
            const auto& st = impl_->session_state(p.session);
            const auto cur = impl_->dspark_rings->cursor(p.session);
            const std::int64_t room = impl_->context_length - st.position - 1;
            const bool primed = cur.valid_len > 0 && room > 0;
            DsparkDraftSignal sig;
            sig.session = p.session;
            sig.ring_primed = primed;
            sig.greedy = st.last_greedy;
            sig.max_available_drafts =
                primed ? static_cast<std::int32_t>(std::min<std::int64_t>(kDsparkMaxDraftLen, room)) : 0;
            if (primed && active_decoders <= impl_->dspark_cfg.draft_max_lanes) {
                draft_reqs.push_back(
                    model::DsparkDraftRequest{
                        .session_id = p.session, .anchor_token = p.ids[0], .anchor_pos = st.position});
                draft_idx.push_back(i);
            }
            signals.push_back(sig);
        }

        std::vector<model::DsparkDraftResult> draft_results(draft_reqs.size());
        if (!draft_reqs.empty()) {
            // GraphRunner's decode buffers are used for LM head projection inside draft_batch.
            auto& decode_bufs = const_cast<model::BackboneStepBuffers&>(impl_->graph_runner->decode_buffers());
            impl_->dspark_drafter->draft_batch(*impl_->dspark_rings, decode_bufs, draft_reqs, draft_results);
            for (std::size_t j = 0; j < draft_idx.size(); ++j) {
                auto& sig = signals[draft_idx[j]];
                sig.conf_logits = draft_results[j].conf_logits;
                sig.top2_margins = draft_results[j].top2_margins;
            }
        }

        const DsparkBatchPlan plan = impl_->dspark_gate->plan_batch(signals, active_decoders);

        // Map draft results by part index.
        std::vector<const model::DsparkDraftResult*> draft_by_part(gpu_parts.size(), nullptr);
        for (std::size_t j = 0; j < draft_idx.size(); ++j) {
            draft_by_part[draft_idx[j]] = &draft_results[j];
        }

        std::vector<std::pair<std::int32_t, PartKind>> sess_kinds;
        std::vector<std::int32_t> row_counts;
        std::vector<std::int32_t> flat_tokens;
        std::vector<std::int32_t> active_sessions;
        sess_kinds.reserve(gpu_parts.size());
        row_counts.reserve(gpu_parts.size());
        active_sessions.reserve(gpu_parts.size());

        for (std::size_t i = 0; i < gpu_parts.size(); ++i) {
            const Part& p = *gpu_parts[i];
            auto& st = impl_->session_state(p.session);
            const auto& dec = plan.decisions[i];
            if (dec.invalidate_ring) {
                impl_->dspark_rings->invalidate_on_skip(p.session);
            }
            const std::int32_t k = (draft_by_part[i] != nullptr) ? dec.draft_len : 0;
            sess_kinds.emplace_back(p.session, PartKind::decode);
            row_counts.push_back(1 + k);
            active_sessions.push_back(p.session);

            if (impl_->engram && k > 0) {
                st.saved_engram_state = impl_->engram->save_session_state(p.session);
            }
            st.spec_start_pos = st.position;
            st.spec_fed_tokens.clear();
            st.spec_fed_tokens.push_back(p.ids[0]);
            flat_tokens.push_back(p.ids[0]);
            st.pending_drafts.clear();
            for (std::int32_t d = 0; d < k; ++d) {
                const std::int32_t tok = draft_by_part[i]->tokens[static_cast<std::size_t>(d)];
                st.pending_drafts.push_back(tok);
                st.spec_fed_tokens.push_back(tok);
                flat_tokens.push_back(tok);
            }
            const std::string reason_str = gate_reason_name(dec.reason);
            if (st.picks.dspark_gate_reason != "ConcurrencyAboveBreakEven") {
                st.picks.dspark_gate_reason = reason_str;
            }
            impl_->last_dspark_gate_reason = reason_str;
        }

        const ScheduledStep step = impl_->make_window_step(sess_kinds, row_counts);
        ExecuteStepOptions opts;
        opts.engram = impl_->engram.get();
        opts.compute_argmax = false;
        opts.complete_scheduler = false;
        if (!plan.block_skip_all) {
            opts.taps.l37_39_taps = &impl_->dspark_decode_taps_dev;
            opts.taps.tap_start_row = 0;
            opts.taps.tap_row_count = static_cast<std::uint32_t>(step.live_rows);
            opts.taps.tap_dst_row = 0;
        }
        const StepExecutionResult res = impl_->runner->execute_step(step, flat_tokens, *impl_->cold_hook, opts);
        impl_->cold_hook->end_step();
        impl_->attribute_hook_deltas(active_sessions);

        if (impl_->dspark_rings && !plan.block_skip_all) {
            std::vector<model::DsparkContextUpdate> ctx_updates;
            ctx_updates.reserve(gpu_parts.size());
            std::int32_t off = 0;
            for (std::size_t i = 0; i < gpu_parts.size(); ++i) {
                ctx_updates.push_back(
                    model::DsparkContextUpdate{
                        .session_id = gpu_parts[i]->session,
                        .start_pos = impl_->session_state(gpu_parts[i]->session).spec_start_pos,
                        .tap_row_offset = off,
                        .row_count = row_counts[i]});
                off += row_counts[i];
            }
            impl_->dspark_rings->update_context_batch(
                *impl_->dspark_weights, ctx_updates, impl_->dspark_decode_taps_dev, *impl_->dspark_ring_scratch);
        }

        impl_->copy_logits_rows_to_host(res.logits_rank0, static_cast<std::size_t>(step.live_rows));
        const std::size_t vocab = static_cast<std::size_t>(impl_->args.vocab_size);
        auto batch = std::make_shared<Impl::SpecBatch>();
        batch->plan = plan;
        batch->active_decoders = active_decoders;
        batch->accepted.assign(gpu_parts.size(), 1);
        batch->remaining = 0;

        std::size_t row_off = 0;
        for (std::size_t i = 0; i < gpu_parts.size(); ++i) {
            const Part& p = *gpu_parts[i];
            auto& st = impl_->session_state(p.session);
            const std::int32_t rows = row_counts[i];
            const std::int32_t k = rows - 1;
            impl_->kv->on_step_fed(p.session, 1, false);
            if (k > 0) {
                st.pending_logits.resize(static_cast<std::size_t>(rows));
                for (std::int32_t r = 0; r < rows; ++r) {
                    st.pending_logits[static_cast<std::size_t>(r)].resize(vocab);
                    bf16_row_to_f32(
                        std::span<const std::uint16_t>(
                            impl_->logits_bf16_host.data() + (row_off + static_cast<std::size_t>(r)) * vocab, vocab),
                        st.pending_logits[static_cast<std::size_t>(r)]);
                }
                st.last_logits = st.pending_logits[0];
                st.pending_cursor = 1;
                st.pending_accepted_drafts = 0;
                st.spec_active = true;
                st.spec_batch = batch;
                st.spec_batch_index = i;
                ++batch->remaining;
            } else {
                bf16_row_to_f32(
                    std::span<const std::uint16_t>(impl_->logits_bf16_host.data() + row_off * vocab, vocab),
                    st.last_logits);
                st.picks.dspark_accepted_tokens += 1;
                impl_->total_dspark_accepted += 1;
            }
            st.position += 1;
            st.last_token = p.ids[0];
            st.has_row = true;
            row_off += static_cast<std::size_t>(rows);
        }
        if (batch->remaining == 0 && impl_->dspark_gate && !batch->plan.decisions.empty()) {
            impl_->dspark_gate->observe_step(batch->plan, batch->accepted, batch->active_decoders);
        }
        return;
    }

    // Standard non-speculative window path (score, short prompt, or DSpark off).
    std::vector<std::pair<std::int32_t, PartKind>> sess_kinds;
    std::vector<std::int32_t> row_counts;
    std::vector<std::int32_t> flat_tokens;
    std::vector<std::int32_t> active_sessions;
    sess_kinds.reserve(gpu_parts.size());
    row_counts.reserve(gpu_parts.size());
    active_sessions.reserve(gpu_parts.size());

    for (const Part* p : gpu_parts) {
        sess_kinds.emplace_back(p->session, p->kind);
        row_counts.push_back(static_cast<std::int32_t>(p->ids.size()));
        active_sessions.push_back(p->session);
        flat_tokens.insert(flat_tokens.end(), p->ids.begin(), p->ids.end());
    }

    const ScheduledStep step = impl_->make_window_step(sess_kinds, row_counts);
    ExecuteStepOptions opts;
    opts.engram = impl_->engram.get();
    opts.compute_argmax = false;
    opts.complete_scheduler = false;
    const StepExecutionResult res = impl_->runner->execute_step(step, flat_tokens, *impl_->cold_hook, opts);
    impl_->cold_hook->end_step();
    impl_->attribute_hook_deltas(active_sessions);

    impl_->copy_logits_rows_to_host(res.logits_rank0, static_cast<std::size_t>(step.live_rows));
    const std::size_t vocab = static_cast<std::size_t>(impl_->args.vocab_size);
    std::size_t row_off = 0;
    for (const Part* p : gpu_parts) {
        auto& st = impl_->session_state(p->session);
        const std::size_t rows = p->ids.size();
        if (!p->logits.empty()) {
            if (p->logits.size() != rows * vocab) {
                throw std::invalid_argument("DeviceBackend::window: score logits size mismatch");
            }
            bf16_row_to_f32(
                std::span<const std::uint16_t>(impl_->logits_bf16_host.data() + row_off * vocab, rows * vocab),
                p->logits);
        }
        bf16_row_to_f32(
            std::span<const std::uint16_t>(impl_->logits_bf16_host.data() + (row_off + rows - 1) * vocab, vocab),
            st.last_logits);
        impl_->kv->on_step_fed(p->session, static_cast<std::int64_t>(rows), false);
        if (impl_->dspark_rings) {
            impl_->dspark_rings->invalidate_on_skip(p->session);
        }
        st.position += static_cast<std::int64_t>(rows);
        st.last_token = p->ids.back();
        st.has_row = true;
        row_off += rows;
    }
}

void DeviceBackend::sample(std::span<const SampleRow> rows, std::span<std::int32_t> out) {
    if (rows.size() != out.size()) {
        throw std::invalid_argument("DeviceBackend::sample: rows/out size mismatch");
    }
    std::vector<dense::TokenCount> counts;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const SampleRow& r = rows[i];
        auto& st = impl_->session_state(r.session);
        if (!st.has_row) {
            throw std::logic_error("DeviceBackend::sample: session has no fed row");
        }
        st.last_greedy = (r.sampling.temperature <= 0.0f);
        dense::Sampling ds_sampling;
        ds_sampling.temperature = r.sampling.temperature;
        ds_sampling.top_p = r.sampling.top_p;
        ds_sampling.top_k = r.sampling.top_k;
        ds_sampling.min_p = impl_->sampling_min_p;
        ds_sampling.seed = r.sampling.seed;
        counts.clear();
        counts.reserve(r.penalties.counts.size());
        for (const TokenCount& tc : r.penalties.counts) {
            counts.push_back(dense::TokenCount{.id = tc.id, .count = tc.count});
        }
        const dense::Penalties ds_penalties{
            .presence = r.penalties.presence, .frequency = r.penalties.frequency, .counts = counts};
        out[i] = dense::sample_logits(
            st.last_logits,
            ds_sampling,
            static_cast<std::int64_t>(r.step),
            r.allowed,
            ds_penalties,
            dense::kTargetSamplingDomain);
    }
}

Counters DeviceBackend::counters() const {
    const auto& ht = impl_->cold_hook->telemetry();
    const auto ecs = impl_->expert_cache->stats();
    const auto rs = impl_->reader->stats();

    Counters c{};
    c.hot_picks = ht.hot_picks + ht.loaned_picks;
    c.loaned_picks = ht.loaned_picks;
    c.host_cpu_picks = ht.host_cpu_picks;
    c.host_pcie_picks = ht.host_pcie_picks;
    c.host_picks = ht.host_cpu_picks + ht.host_pcie_picks;
    c.offline_picks = ht.offline_picks;
    c.routed_picks = c.hot_picks + c.host_picks + c.offline_picks;
    c.promotions = ecs.done;
    c.promotions_from_host = ecs.from_host;
    c.promotion_bytes = ecs.h2d_promotion_bytes;
    c.promotion_upload_ms = ecs.upload_ms;
    c.promotion_failures = ecs.failed;
    c.evictions = ecs.evictions;

    c.ssd_demand_bytes = rs.bytes[static_cast<std::size_t>(reader::ByteClass::demand)];
    c.ssd_promotion_bytes = rs.bytes[static_cast<std::size_t>(reader::ByteClass::promotion)];
    c.ssd_prefetch_bytes = rs.bytes[static_cast<std::size_t>(reader::ByteClass::prefetch)];
    c.ssd_fill_bytes = rs.bytes[static_cast<std::size_t>(reader::ByteClass::fill)];
    c.ssd_cache_bytes = rs.bytes[static_cast<std::size_t>(reader::ByteClass::cache)];
    // Strictly separate Offline Expert SSD reads from Engram NVMe streaming.
    c.ssd_expert_bytes = ht.ssd_expert_bytes;
    c.engram_nvme_bytes = impl_->engram ? impl_->engram->stats().nvme_bytes_read : 0u;
    c.dspark_accepted_tokens = impl_->total_dspark_accepted;
    c.dspark_draft_len = impl_->total_dspark_draft_len;
    for (const auto& st : impl_->sessions) {
        if (st.spec_active) {
            c.dspark_accepted_tokens += static_cast<std::uint64_t>(1 + st.pending_accepted_drafts);
            c.dspark_draft_len += static_cast<std::uint64_t>(st.pending_drafts.size());
        }
    }
    c.dspark_gate_reason = impl_->last_dspark_gate_reason;
    c.vram_allocated_bytes = static_cast<std::uint64_t>(total_allocated_vram_bytes());

    const std::size_t nd = impl_->reader->drives().size();
    c.drives.reserve(nd);
    for (std::size_t i = 0; i < nd; ++i) {
        DriveCounters dc;
        dc.disk = impl_->reader->disk(static_cast<int>(i));
        if (i < rs.drive_bytes.size()) {
            dc.demand = rs.drive_bytes[i][static_cast<std::size_t>(reader::ByteClass::demand)];
            dc.promotion = rs.drive_bytes[i][static_cast<std::size_t>(reader::ByteClass::promotion)];
            dc.prefetch = rs.drive_bytes[i][static_cast<std::size_t>(reader::ByteClass::prefetch)];
            dc.fill = rs.drive_bytes[i][static_cast<std::size_t>(reader::ByteClass::fill)];
            dc.cache = rs.drive_bytes[i][static_cast<std::size_t>(reader::ByteClass::cache)];
        }
        if (i < rs.drive_rate_bps.size()) {
            dc.rate_bps = rs.drive_rate_bps[i];
        }
        c.drives.push_back(std::move(dc));
    }
    return c;
}

Picks DeviceBackend::session_picks(std::int32_t session) const {
    const auto& st = impl_->session_state(session);
    Picks p = st.picks;
    if (st.spec_active) {
        p.dspark_accepted_tokens += static_cast<std::uint64_t>(1 + st.pending_accepted_drafts);
        p.dspark_draft_len += static_cast<std::uint64_t>(st.pending_drafts.size());
    }
    return p;
}

bool DeviceBackend::save_profile() { return impl_->profile ? impl_->profile->save() : true; }

reader::Reader* DeviceBackend::reader() { return impl_->reader.get(); }

const models::deepseek::Format1Policy* DeviceBackend::kv_policy() const { return impl_->kv_policy_obj.get(); }

std::int64_t DeviceBackend::point_reach(std::int32_t session) const {
    (void)impl_->session_state(session);
    return impl_->kv->point_reach(session);
}

void DeviceBackend::read_rows(std::int32_t session, std::int64_t first, std::int64_t end, std::span<std::byte> out) {
    auto& st = impl_->session_state(session);
    impl_->flush_speculative(session);
    const auto& pol = *impl_->kv_policy_obj;
    if (first < 0 || first >= end || end > st.position || (first % pol.row_align()) != 0) {
        throw std::invalid_argument("DeviceBackend::read_rows: invalid range");
    }
    if (out.size() != pol.rows_bytes(first, end)) {
        throw std::invalid_argument("DeviceBackend::read_rows: output buffer size mismatch");
    }
    const auto& table = impl_->kv->layer_table();
    std::size_t at = 0;
    const auto groups = table.groups();
    for (std::size_t gi = 0; gi < groups.size(); ++gi) {
        const auto& g = groups[gi];
        if (g.source < 0) {
            continue;
        }
        const std::int64_t r0 = first / g.ratio;
        const std::int64_t r1 = end / g.ratio;
        const std::int64_t nrows = r1 - r0;
        const std::size_t kv_bytes = static_cast<std::size_t>(nrows) * impl_->kv->compressed_kv_row_bytes();
        const std::size_t idx_bytes = static_cast<std::size_t>(nrows) * impl_->kv->index_k_row_bytes();
        if (nrows > 0) {
            const std::size_t base_row =
                static_cast<std::size_t>(session) * static_cast<std::size_t>(g.stride) + static_cast<std::size_t>(r0);
            amiom::copy_to_host(
                impl_->device_ptrs[0]->compute_stream(),
                impl_->kv->compressed_kv(0, static_cast<int>(gi)),
                base_row * impl_->kv->compressed_kv_row_bytes(),
                out.subspan(at, kv_bytes));
            at += kv_bytes;
            amiom::copy_to_host(
                impl_->device_ptrs[0]->compute_stream(),
                impl_->kv->index_k(0, g.source),
                base_row * impl_->kv->index_k_row_bytes(),
                out.subspan(at, idx_bytes));
            at += idx_bytes;
        }
    }
    impl_->device_ptrs[0]->compute_stream().synchronize();
}

void DeviceBackend::write_rows(
    std::int32_t session, std::int64_t first, std::int64_t end, std::span<const std::byte> in) {
    auto& st = impl_->session_state(session);
    impl_->flush_speculative(session);
    const auto& pol = *impl_->kv_policy_obj;
    if (first < 0 || first >= end || end > impl_->context_length || (first % pol.row_align()) != 0) {
        throw std::invalid_argument("DeviceBackend::write_rows: invalid range");
    }
    if (in.size() != pol.rows_bytes(first, end)) {
        throw std::invalid_argument("DeviceBackend::write_rows: input buffer size mismatch");
    }
    st.write_pending = true;
    const auto& table = impl_->kv->layer_table();
    std::size_t at = 0;
    const auto groups = table.groups();
    for (std::size_t gi = 0; gi < groups.size(); ++gi) {
        const auto& g = groups[gi];
        if (g.source < 0) {
            continue;
        }
        const std::int64_t r0 = first / g.ratio;
        const std::int64_t r1 = end / g.ratio;
        const std::int64_t nrows = r1 - r0;
        const std::size_t kv_bytes = static_cast<std::size_t>(nrows) * impl_->kv->compressed_kv_row_bytes();
        const std::size_t idx_bytes = static_cast<std::size_t>(nrows) * impl_->kv->index_k_row_bytes();
        if (nrows > 0) {
            const std::size_t base_row =
                static_cast<std::size_t>(session) * static_cast<std::size_t>(g.stride) + static_cast<std::size_t>(r0);
            for (std::size_t r = 0; r < impl_->device_ptrs.size(); ++r) {
                Tensor kv_dst = impl_->kv->compressed_kv(static_cast<int>(r), static_cast<int>(gi));
                amiom::copy_to_device(
                    impl_->device_ptrs[r]->compute_stream(),
                    in.subspan(at, kv_bytes),
                    kv_dst,
                    base_row * impl_->kv->compressed_kv_row_bytes());
                Tensor idx_dst = impl_->kv->index_k(static_cast<int>(r), g.source);
                amiom::copy_to_device(
                    impl_->device_ptrs[r]->compute_stream(),
                    in.subspan(at + kv_bytes, idx_bytes),
                    idx_dst,
                    base_row * impl_->kv->index_k_row_bytes());
            }
            at += kv_bytes + idx_bytes;
        }
    }
    for (Device* d : impl_->device_ptrs) {
        d->compute_stream().synchronize();
    }
}

void DeviceBackend::read_point(std::int32_t session, std::int64_t R, std::span<std::byte> out) {
    auto& st = impl_->session_state(session);
    impl_->flush_speculative(session);
    const auto& pol = *impl_->kv_policy_obj;
    if (R < point_reach(session) || !pol.readable(R, st.position)) {
        throw std::invalid_argument("DeviceBackend::read_point: R not readable");
    }
    if (out.size() != pol.point_bytes(R)) {
        throw std::invalid_argument("DeviceBackend::read_point: output buffer size mismatch");
    }
    const auto& table = impl_->kv->layer_table();
    const std::int64_t ring_w = table.args().window_size - 1;
    const std::int64_t ring_rows = std::min<std::int64_t>(R, ring_w);
    const std::int64_t start_pos = R - ring_rows;
    const std::size_t swa_row = impl_->kv->swa_row_bytes();
    const std::int64_t ring_slots = table.session_ring_slots();
    const std::int64_t ring_base = table.session_ring_offset(session);
    const std::size_t layer_bytes = static_cast<std::size_t>(ring_w) * swa_row;
    const std::int64_t first_slot = (ring_rows > 0) ? (start_pos % ring_slots) : 0;
    const std::int64_t run1 = std::min<std::int64_t>(ring_rows, ring_slots - first_slot);
    const std::int64_t run2 = ring_rows - run1;

    for (int l = 0; l < table.num_layers(); ++l) {
        const std::size_t layer_off = static_cast<std::size_t>(l) * layer_bytes;
        const Tensor ring = impl_->kv->swa_ring(0, l);
        if (run1 > 0) {
            amiom::copy_to_host(
                impl_->device_ptrs[0]->compute_stream(),
                ring,
                static_cast<std::size_t>(ring_base + first_slot) * swa_row,
                out.subspan(layer_off, static_cast<std::size_t>(run1) * swa_row));
        }
        if (run2 > 0) {
            amiom::copy_to_host(
                impl_->device_ptrs[0]->compute_stream(),
                ring,
                static_cast<std::size_t>(ring_base) * swa_row,
                out.subspan(
                    layer_off + static_cast<std::size_t>(run1) * swa_row, static_cast<std::size_t>(run2) * swa_row));
        }
        if (ring_rows < ring_w) {
            const std::size_t used = static_cast<std::size_t>(ring_rows) * swa_row;
            std::memset(out.data() + layer_off + used, 0, layer_bytes - used);
        }
    }
    std::size_t at = static_cast<std::size_t>(table.num_layers()) * layer_bytes;
    if ((R % 2) != 0) {
        const std::size_t state_b = impl_->kv->compressor_state_bytes();
        const std::size_t slot = static_cast<std::size_t>(models::deepseek::compressor_carry_slot(session, R - 1));
        for (const auto& g : table.groups()) {
            if (g.source >= 0 && g.ratio == 2) {
                amiom::copy_to_host(
                    impl_->device_ptrs[0]->compute_stream(),
                    impl_->kv->compressor_state(0, g.source),
                    slot * state_b,
                    out.subspan(at, state_b));
                at += state_b;
            }
        }
    }
    impl_->device_ptrs[0]->compute_stream().synchronize();
}

void DeviceBackend::restore(
    std::int32_t session, std::int64_t R, std::span<const std::int32_t> tail, std::span<const std::byte> point) {
    auto& st = impl_->session_state(session);
    impl_->flush_speculative(session);
    if (R == 0) {
        reset(session);
        return;
    }
    const auto& pol = *impl_->kv_policy_obj;
    if (R < 0 || R > impl_->context_length) {
        throw std::invalid_argument("DeviceBackend::restore: R out of range");
    }
    if (!point.empty() && point.size() != pol.point_bytes(R)) {
        throw std::invalid_argument("DeviceBackend::restore: point size mismatch");
    }
    if (!point.empty()) {
        const auto& table = impl_->kv->layer_table();
        const std::int64_t ring_w = table.args().window_size - 1;
        const std::int64_t ring_rows = std::min<std::int64_t>(R, ring_w);
        const std::int64_t start_pos = R - ring_rows;
        const std::size_t swa_row = impl_->kv->swa_row_bytes();
        const std::int64_t ring_slots = table.session_ring_slots();
        const std::int64_t ring_base = table.session_ring_offset(session);
        const std::size_t layer_bytes = static_cast<std::size_t>(ring_w) * swa_row;
        const std::int64_t first_slot = (ring_rows > 0) ? (start_pos % ring_slots) : 0;
        const std::int64_t run1 = std::min<std::int64_t>(ring_rows, ring_slots - first_slot);
        const std::int64_t run2 = ring_rows - run1;

        for (int l = 0; l < table.num_layers(); ++l) {
            const std::size_t layer_off = static_cast<std::size_t>(l) * layer_bytes;
            for (std::size_t r = 0; r < impl_->device_ptrs.size(); ++r) {
                Tensor ring_dst = impl_->kv->swa_ring(static_cast<int>(r), l);
                if (run1 > 0) {
                    amiom::copy_to_device(
                        impl_->device_ptrs[r]->compute_stream(),
                        point.subspan(layer_off, static_cast<std::size_t>(run1) * swa_row),
                        ring_dst,
                        static_cast<std::size_t>(ring_base + first_slot) * swa_row);
                }
                if (run2 > 0) {
                    amiom::copy_to_device(
                        impl_->device_ptrs[r]->compute_stream(),
                        point.subspan(
                            layer_off + static_cast<std::size_t>(run1) * swa_row,
                            static_cast<std::size_t>(run2) * swa_row),
                        ring_dst,
                        static_cast<std::size_t>(ring_base) * swa_row);
                }
            }
        }
        std::size_t at = static_cast<std::size_t>(table.num_layers()) * layer_bytes;
        if ((R % 2) != 0) {
            const std::size_t state_b = impl_->kv->compressor_state_bytes();
            const std::size_t slot = static_cast<std::size_t>(models::deepseek::compressor_carry_slot(session, R - 1));
            for (const auto& g : table.groups()) {
                if (g.source >= 0 && g.ratio == 2) {
                    for (std::size_t r = 0; r < impl_->device_ptrs.size(); ++r) {
                        Tensor state_dst = impl_->kv->compressor_state(static_cast<int>(r), g.source);
                        amiom::copy_to_device(
                            impl_->device_ptrs[r]->compute_stream(),
                            point.subspan(at, state_b),
                            state_dst,
                            slot * state_b);
                    }
                    at += state_b;
                }
            }
        }
        for (Device* d : impl_->device_ptrs) {
            d->compute_stream().synchronize();
        }
    }

    impl_->kv->on_restored(session, R, !point.empty());
    if (impl_->engram) {
        impl_->engram->seed_session(session, R, tail);
    }
    if (impl_->dspark_rings) {
        impl_->dspark_rings->invalidate_on_skip(session);
    }
    st.position = R;
    st.write_pending = false;
    // Restore ends the last step for every session (Backend contract).
    for (auto& other : impl_->sessions) {
        other.has_row = false;
    }
}

std::size_t DeviceBackend::device_count() const noexcept { return impl_->device_ptrs.size(); }

std::size_t DeviceBackend::allocated_vram_bytes(std::size_t rank) const {
    if (rank >= impl_->device_ptrs.size()) {
        throw std::out_of_range("DeviceBackend::allocated_vram_bytes: rank out of range");
    }
    return impl_->device_ptrs[rank]->allocated_bytes();
}

std::size_t DeviceBackend::total_allocated_vram_bytes() const {
    std::size_t sum = 0;
    for (const Device* d : impl_->device_ptrs) {
        sum += d->allocated_bytes();
    }
    return sum;
}

std::unique_ptr<Backend> make_device_backend(const Config& config, Notices& notices) {
    return std::make_unique<DeviceBackend>(config, notices);
}

}  // namespace amiom::engine
