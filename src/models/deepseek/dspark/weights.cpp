// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/dspark/weights.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "amiom/loader/error.hpp"
#include "amiom/loader/io.hpp"
#include "amiom/loader/quant_format.hpp"
#include "amiom/loader/ue8m0.hpp"
#include "amiom/ops/moe_ggml_quants.hpp"
#include "models/deepseek/fp8_repack.hpp"
#include "models/deepseek/weights_detail.hpp"

namespace amiom::model {

using detail::checked_add;
using detail::checked_mul;

namespace {

[[nodiscard]] std::size_t tensor_bytes(const Tensor& t) noexcept { return t.buffer() ? t.byte_size() : 0u; }

[[nodiscard]] std::size_t dense_bytes(const DenseMatrixWeight& w) noexcept { return w.empty() ? 0u : w.byte_size(); }

}  // namespace

int DsparkExpertPool::owner_rank(int stage, int expert) const {
    if (stage < 0 || stage >= num_stages) {
        throw std::out_of_range("DsparkExpertPool::owner_rank: stage out of range");
    }
    if (expert < 0 || expert >= num_experts) {
        throw std::out_of_range("DsparkExpertPool::owner_rank: expert out of range");
    }
    if (world_size <= 0 || num_experts % world_size != 0) {
        throw std::invalid_argument("DsparkExpertPool::owner_rank: world_size cannot shard num_experts");
    }
    return expert / (num_experts / world_size);
}

std::int32_t DsparkExpertPool::local_slot(int stage, int expert) const {
    if (stage < 0 || stage >= num_stages) {
        throw std::out_of_range("DsparkExpertPool::local_slot: stage out of range");
    }
    if (expert < 0 || expert >= num_experts) {
        throw std::out_of_range("DsparkExpertPool::local_slot: expert out of range");
    }
    if (world_size <= 0 || num_experts % world_size != 0) {
        throw std::invalid_argument("DsparkExpertPool::local_slot: world_size cannot shard num_experts");
    }
    return static_cast<std::int32_t>(expert % (num_experts / world_size));
}

std::size_t DsparkExpertPool::resident_bytes(int rank) const {
    if (rank < 0 || rank >= world_size || static_cast<std::size_t>(rank) >= pools.size()) {
        throw std::out_of_range("DsparkExpertPool::resident_bytes: rank out of range");
    }
    std::size_t total = 0;
    const auto& rank_pools = pools[static_cast<std::size_t>(rank)];
    for (std::size_t s = 0; s < rank_pools.size(); ++s) {
        const auto& pool = rank_pools[s];
        if (pool.w1.buffer() || pool.w3.buffer() || pool.w2.buffer()) {
            total = checked_add(total, tensor_bytes(pool.w1), "expert pool w1");
            total = checked_add(total, tensor_bytes(pool.w3), "expert pool w3");
            total = checked_add(total, tensor_bytes(pool.w2), "expert pool w2");
        } else if (s < stage_formats.size()) {
            const auto& sb = stage_formats[s].matrix_slice_bytes;
            const std::size_t per_expert =
                checked_add(checked_add(sb[0], sb[1], "expert bytes"), sb[2], "expert bytes");
            total = checked_add(total, checked_mul(pool.expert_ids.size(), per_expert, "expert bytes"), "expert bytes");
        }
    }
    return total;
}

std::size_t DsparkWeights::total_vram_bytes(int rank) const {
    if (rank < 0 || rank >= world_size || static_cast<std::size_t>(rank) >= ranks.size()) {
        throw std::out_of_range("DsparkWeights::total_vram_bytes: rank out of range");
    }
    const auto& rw = ranks[static_cast<std::size_t>(rank)];
    std::size_t total = 0;
    total = checked_add(total, tensor_bytes(rw.main_proj), "main_proj");
    total = checked_add(total, tensor_bytes(rw.main_norm), "main_norm");
    total = checked_add(total, tensor_bytes(rw.output_norm), "output_norm");
    total = checked_add(total, tensor_bytes(rw.conf_proj), "conf_proj");
    total = checked_add(total, tensor_bytes(rw.markov_w1), "markov_w1");
    total = checked_add(total, dense_bytes(rw.markov_w2_shard), "markov_w2_shard");
    for (const auto& sw : rw.stages) {
        total = checked_add(total, dense_bytes(sw.wq_a), "wq_a");
        total = checked_add(total, dense_bytes(sw.wq_b), "wq_b");
        total = checked_add(total, dense_bytes(sw.wkv), "wkv");
        total = checked_add(total, dense_bytes(sw.wo_a), "wo_a");
        total = checked_add(total, dense_bytes(sw.wo_b), "wo_b");
        total = checked_add(total, dense_bytes(sw.shared_w1), "shared_w1");
        total = checked_add(total, dense_bytes(sw.shared_w3), "shared_w3");
        total = checked_add(total, dense_bytes(sw.shared_w2), "shared_w2");
        total = checked_add(total, tensor_bytes(sw.attn_norm), "attn_norm");
        total = checked_add(total, tensor_bytes(sw.q_norm), "q_norm");
        total = checked_add(total, tensor_bytes(sw.kv_norm), "kv_norm");
        total = checked_add(total, tensor_bytes(sw.attn_sink), "attn_sink");
        total = checked_add(total, tensor_bytes(sw.ffn_norm), "ffn_norm");
        total = checked_add(total, tensor_bytes(sw.hc_attn_fn), "hc_attn_fn");
        total = checked_add(total, tensor_bytes(sw.hc_attn_base), "hc_attn_base");
        total = checked_add(total, tensor_bytes(sw.hc_attn_scale), "hc_attn_scale");
        total = checked_add(total, tensor_bytes(sw.hc_ffn_fn), "hc_ffn_fn");
        total = checked_add(total, tensor_bytes(sw.hc_ffn_base), "hc_ffn_base");
        total = checked_add(total, tensor_bytes(sw.hc_ffn_scale), "hc_ffn_scale");
        total = checked_add(total, tensor_bytes(sw.ffn_gate_weight), "ffn_gate_weight");
        total = checked_add(total, tensor_bytes(sw.ffn_gate_bias), "ffn_gate_bias");
    }
    total = checked_add(total, experts.resident_bytes(rank), "experts");
    return total;
}

namespace detail {

void validate_dspark_load_config(std::span<Device* const> devices, const DsparkLoadConfig& cfg) {
    if (cfg.world_size != 1 && cfg.world_size != 4) {
        throw std::invalid_argument(
            "load_dspark_weights: unsupported world_size=" + std::to_string(cfg.world_size) + " (expected 1 or 4)");
    }
    if (devices.size() != static_cast<std::size_t>(cfg.world_size)) {
        throw std::invalid_argument(
            "load_dspark_weights: devices.size()=" + std::to_string(devices.size()) +
            " does not match world_size=" + std::to_string(cfg.world_size));
    }
    for (std::size_t i = 0; i < devices.size(); ++i) {
        if (devices[i] == nullptr) {
            throw std::invalid_argument("load_dspark_weights: devices[" + std::to_string(i) + "] must be non-null");
        }
        for (std::size_t j = i + 1; j < devices.size(); ++j) {
            if (devices[i] == devices[j]) {
                throw std::invalid_argument(
                    "load_dspark_weights: duplicate Device* at ranks " + std::to_string(i) + " and " +
                    std::to_string(j));
            }
        }
    }
}

DsparkGeometry compute_dspark_geometry(const DsparkConfig& cfg, int world_size) {
    if (world_size != 1 && world_size != 4) {
        throw std::invalid_argument("compute_dspark_geometry: world_size must be 1 or 4");
    }
    if (cfg.dim <= 0 || cfg.head_dim <= 0 || cfg.n_heads <= 0 || cfg.q_lora_rank <= 0 || cfg.o_groups <= 0 ||
        cfg.o_lora_rank <= 0 || cfg.moe_inter_dim <= 0 || cfg.vocab_size <= 0 || cfg.expert_count <= 0) {
        throw std::invalid_argument("compute_dspark_geometry: DSpark dimensions must be > 0");
    }
    if (cfg.markov_rank <= 0) {
        throw std::invalid_argument("compute_dspark_geometry: markov_rank must be > 0");
    }

    ModelArgs args;
    args.dim = cfg.dim;
    args.n_layers = 1;
    args.head_dim = cfg.head_dim;
    args.q_lora_rank = cfg.q_lora_rank;
    args.o_lora_rank = cfg.o_lora_rank;
    args.n_heads = cfg.n_heads;
    args.o_groups = cfg.o_groups;
    args.n_routed_experts = cfg.expert_count;
    args.moe_inter_dim = cfg.moe_inter_dim;
    args.vocab_size = cfg.vocab_size;
    args.hc_mult = 4;

    const Tp4Geometry tp = compute_tp4_geometry(args, world_size);
    DsparkGeometry geom;
    geom.tp = tp;
    geom.world_size = world_size;
    geom.markov_rank = static_cast<std::size_t>(cfg.markov_rank);
    geom.markov_w2_local = Shape{tp.vocab_local, static_cast<std::size_t>(cfg.markov_rank)};
    geom.hc_mult = 4;
    geom.hc_mix_dim = geom.hc_mult * (geom.hc_mult + 2u);
    geom.hc_flat_k = checked_mul(geom.hc_mult, tp.dim, "hc_flat_k");
    return geom;
}

DsparkConfig resolve_dspark_config(
    const MtpMetadata& meta, const ModelArgs& backbone_args, const DsparkLoadConfig& cfg) {
    auto fail = [](const std::string& message) { throw std::invalid_argument("load_dspark_weights: " + message); };

    if (cfg.world_size != 1 && cfg.world_size != 4) {
        fail("unsupported world_size=" + std::to_string(cfg.world_size) + " (expected 1 or 4)");
    }
    if (!meta.present) {
        fail("MTP metadata indicates DSpark is not present");
    }
    if (meta.num_stages != 3 || meta.stages.size() != 3u) {
        fail(
            "expected 3 DSpark stages, got " + std::to_string(meta.num_stages) + " (" +
            std::to_string(meta.stages.size()) + " stage descriptors)");
    }
    if (meta.block_size != 5) {
        fail("expected DSpark block_size=5, got " + std::to_string(meta.block_size));
    }
    if (!meta.target_layer_ids.empty()) {
        const std::array<int, 3> expected{37, 38, 39};
        if (meta.target_layer_ids.size() != expected.size() ||
            !std::equal(expected.begin(), expected.end(), meta.target_layer_ids.begin())) {
            fail("expected DSpark target_layer_ids={37,38,39}");
        }
    }
    if (!meta.has_enc_output_norm || !meta.has_fc || !meta.has_confidence_head || !meta.has_markov_w1 ||
        !meta.has_markov_w2 || !meta.has_output_norm) {
        fail("missing required global DSpark tensor(s) or flags");
    }
    if (meta.markov_rank == 0) {
        fail("DSpark markov_rank must be > 0");
    }
    if (meta.expert_count == 0) {
        fail("DSpark expert_count must be > 0");
    }
    if (meta.expert_used_count == 0 || meta.expert_used_count > meta.expert_count) {
        fail("DSpark expert_used_count must be in [1, expert_count]");
    }
    if (meta.expert_count % static_cast<std::uint32_t>(cfg.world_size) != 0u) {
        fail(
            "DSpark expert_count=" + std::to_string(meta.expert_count) +
            " is not divisible by world_size=" + std::to_string(cfg.world_size));
    }

    auto require_pos = [&](int value, const char* name) {
        if (value <= 0) {
            fail(std::string(name) + " must be > 0");
        }
    };
    require_pos(backbone_args.dim, "dim");
    require_pos(backbone_args.n_heads, "n_heads");
    require_pos(backbone_args.head_dim, "head_dim");
    require_pos(backbone_args.q_lora_rank, "q_lora_rank");
    require_pos(backbone_args.o_groups, "o_groups");
    require_pos(backbone_args.o_lora_rank, "o_lora_rank");
    require_pos(backbone_args.rope_head_dim, "rope_head_dim");
    require_pos(backbone_args.moe_inter_dim, "moe_inter_dim");
    require_pos(backbone_args.window_size, "window_size");
    require_pos(backbone_args.vocab_size, "vocab_size");
    if (backbone_args.rope_head_dim % 2 != 0 || backbone_args.rope_head_dim > backbone_args.head_dim) {
        fail("rope_head_dim must be even and <= head_dim");
    }
    if (backbone_args.hc_mult != 4) {
        fail("DSpark requires hc_mult == 4, got " + std::to_string(backbone_args.hc_mult));
    }
    if (!std::isfinite(backbone_args.route_scale) || backbone_args.route_scale <= 0.0) {
        fail("route_scale must be finite and > 0");
    }
    if (!std::isfinite(backbone_args.norm_eps) || backbone_args.norm_eps < 0.0) {
        fail("norm_eps must be finite and >= 0");
    }
    if (meta.noise_token_id >= static_cast<std::uint32_t>(backbone_args.vocab_size)) {
        fail(
            "noise_token_id=" + std::to_string(meta.noise_token_id) +
            " is outside vocab_size=" + std::to_string(backbone_args.vocab_size));
    }

    DsparkConfig out;
    out.num_stages = static_cast<int>(meta.num_stages);
    out.block_size = static_cast<int>(meta.block_size);
    out.noise_token_id = static_cast<int>(meta.noise_token_id);
    out.markov_rank = static_cast<int>(meta.markov_rank);
    out.expert_count = static_cast<int>(meta.expert_count);
    out.expert_used_count = static_cast<int>(meta.expert_used_count);
    out.dim = backbone_args.dim;
    out.n_heads = backbone_args.n_heads;
    out.head_dim = backbone_args.head_dim;
    out.q_lora_rank = backbone_args.q_lora_rank;
    out.o_groups = backbone_args.o_groups;
    out.o_lora_rank = backbone_args.o_lora_rank;
    out.rope_head_dim = backbone_args.rope_head_dim;
    out.moe_inter_dim = backbone_args.moe_inter_dim;
    out.window_size = backbone_args.window_size;
    out.vocab_size = backbone_args.vocab_size;
    out.route_scale = static_cast<float>(backbone_args.route_scale);
    out.rms_norm_eps = static_cast<float>(backbone_args.norm_eps);
    out.target_layer_ids = {37, 38, 39};

    (void)compute_dspark_geometry(out, cfg.world_size);
    return out;
}

DsparkExpertPool plan_dspark_expert_pool(
    const DsparkConfig& cfg, int world_size, std::span<const LayerExpertFormat> stage_formats) {
    if (world_size != 1 && world_size != 4) {
        throw std::invalid_argument("plan_dspark_expert_pool: world_size must be 1 or 4");
    }
    if (cfg.num_stages <= 0 || static_cast<std::size_t>(cfg.num_stages) != stage_formats.size()) {
        throw std::invalid_argument("plan_dspark_expert_pool: stage_formats.size() != num_stages");
    }
    if (cfg.expert_count <= 0 || cfg.expert_count % world_size != 0) {
        throw std::invalid_argument("plan_dspark_expert_pool: expert_count must be > 0 and divisible by world_size");
    }
    if (cfg.expert_used_count <= 0 || cfg.expert_used_count > cfg.expert_count) {
        throw std::invalid_argument("plan_dspark_expert_pool: expert_used_count must be in [1, expert_count]");
    }

    DsparkExpertPool pool;
    pool.num_stages = cfg.num_stages;
    pool.num_experts = cfg.expert_count;
    pool.world_size = world_size;
    pool.stage_formats.assign(stage_formats.begin(), stage_formats.end());
    pool.pools.resize(static_cast<std::size_t>(world_size));
    const int per_rank = cfg.expert_count / world_size;
    for (int r = 0; r < world_size; ++r) {
        auto& rank_pools = pool.pools[static_cast<std::size_t>(r)];
        rank_pools.resize(static_cast<std::size_t>(cfg.num_stages));
        for (int s = 0; s < cfg.num_stages; ++s) {
            auto& ids = rank_pools[static_cast<std::size_t>(s)].expert_ids;
            ids.reserve(static_cast<std::size_t>(per_rank));
            for (int slot = 0; slot < per_rank; ++slot) {
                ids.push_back(r * per_rank + slot);
            }
        }
    }
    return pool;
}

}  // namespace detail

namespace {

constexpr const char* kLoadPrefix = "load_dspark_weights: ";

// ---------------------------------------------------------------------------
// DSparkSource: uniform read adapter over embedded GgufSet and standalone Reader.
// ---------------------------------------------------------------------------
class DsparkSource final : public detail::WeightReadSource {
public:
    explicit DsparkSource(const GgufSet& set) : set_(&set), path_(set.shard_paths().front()) {}

    explicit DsparkSource(const gguf::Reader& reader) :
        reader_(&reader), direct_(std::make_unique<io::DirectReader>(reader.path())), path_(reader.path()) {}

    [[nodiscard]] std::optional<ShardTensor> find(std::string_view name) const override {
        if (set_ != nullptr) {
            return set_->find(name);
        }
        if (const gguf::TensorInfo* info = reader_->find(name); info != nullptr) {
            return ShardTensor{0u, info};
        }
        return std::nullopt;
    }

    [[nodiscard]] std::filesystem::path source_path() const override { return path_; }

    [[nodiscard]] std::filesystem::path tensor_path(const ShardTensor& st) const override {
        return set_ != nullptr ? set_->shard_paths()[st.shard] : path_;
    }

    [[nodiscard]] std::span<const std::byte> read_range(
        const ShardTensor& st, std::uint64_t rel_offset, std::uint64_t size, io::AlignedBuffer& buf) const override {
        if (set_ != nullptr) {
            return set_->read(FileRange{st.shard, st.info->offset + rel_offset, size}, buf);
        }
        return direct_->read_into(st.info->offset + rel_offset, static_cast<std::size_t>(size), buf);
    }

    void reject_multi_shard_standalone() const {
        if (set_ != nullptr) {
            return;
        }
        const auto info = reader_->value_info("split.count");
        if (!info.has_value() || info->array) {
            return;
        }
        std::uint64_t count = 1;
        if (info->type == gguf::ValueType::UINT16) {
            count = reader_->get<std::uint16_t>("split.count");
        } else if (info->type == gguf::ValueType::UINT32) {
            count = reader_->get<std::uint32_t>("split.count");
        } else if (info->type == gguf::ValueType::INT32) {
            const auto raw = reader_->get<std::int32_t>("split.count");
            count = raw > 0 ? static_cast<std::uint64_t>(raw) : 0u;
        }
        if (count > 1u) {
            throw std::invalid_argument(
                std::string(kLoadPrefix) +
                "standalone drafter GGUF must be a single file (split.count=" + std::to_string(count) + ")");
        }
    }

private:
    const GgufSet* set_ = nullptr;
    const gguf::Reader* reader_ = nullptr;
    std::unique_ptr<io::DirectReader> direct_;
    std::filesystem::path path_;
};

// ---------------------------------------------------------------------------
// Validation helpers (pure host, no Device dereference).
// ---------------------------------------------------------------------------
using detail::check_ne_1d;
using detail::check_ne_2d;
using detail::check_ne_3d;
using detail::check_wo_a_shape;
using detail::is_ggml_quant;
using detail::is_supported_bf16_decode_type;
using detail::load_col_parallel_matrix;
using detail::load_replicated_bf16;
using detail::load_replicated_f32;
using detail::load_row_parallel_matrix;
using detail::load_sharded_1d_f32;
using detail::load_wo_a_sharded_bf16;
using detail::require_gpu_quant_kernel;
using detail::require_mapped_dtype;
using detail::require_tensor;

void require_f32_source(gguf::Type type, std::string_view tensor_name) {
    if (type != gguf::Type::F32 && type != gguf::Type::BF16 && type != gguf::Type::F16) {
        throw std::invalid_argument(
            std::string(kLoadPrefix) + "tensor '" + std::string(tensor_name) + "' must be F32/BF16/F16, got " +
            std::string(gguf::type_name(type)));
    }
}

void require_bf16_source(gguf::Type type, std::string_view tensor_name) {
    if (!is_supported_bf16_decode_type(type)) {
        throw std::invalid_argument(
            std::string(kLoadPrefix) + "tensor '" + std::string(tensor_name) +
            "' cannot be stored as BF16: " + std::string(gguf::type_name(type)));
    }
    require_gpu_quant_kernel(type, tensor_name);
}

void require_dense_matrix_source(gguf::Type type, std::string_view tensor_name) {
    if (is_ggml_quant(type)) {
        (void)require_mapped_dtype(type, tensor_name);
        require_gpu_quant_kernel(type, tensor_name);
        return;
    }
    if (type != gguf::Type::BF16 && type != gguf::Type::F32 && type != gguf::Type::F16) {
        throw std::invalid_argument(
            std::string(kLoadPrefix) + "tensor '" + std::string(tensor_name) + "' has unsupported dense dtype " +
            std::string(gguf::type_name(type)));
    }
}

void require_expert_source(gguf::Type type, std::string_view tensor_name) {
    if (!is_ggml_quant(type)) {
        throw std::invalid_argument(
            std::string(kLoadPrefix) + "routed-expert tensor '" + std::string(tensor_name) +
            "' must use a GGML quant format, got " + std::string(gguf::type_name(type)));
    }
    (void)require_mapped_dtype(type, tensor_name);
    require_gpu_quant_kernel(type, tensor_name);
}

struct DsparkStagePlan {
    ShardTensor attn_norm, q_norm, kv_norm, attn_sink;
    ShardTensor wq_a, wq_b, wkv, wo_a, wo_b;
    ShardTensor ffn_norm, ffn_gate_weight, ffn_gate_bias;
    ShardTensor shared_w1, shared_w3, shared_w2;
    ShardTensor hc_attn_fn, hc_attn_base, hc_attn_scale, hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
    ShardTensor exps_gate, exps_up, exps_down;
    LayerExpertFormat format;
};

struct DsparkPlan {
    ShardTensor main_proj, main_norm, output_norm, conf_proj, markov_w1, markov_w2;
    std::array<DsparkStagePlan, 3> stages;
};

void require_row_parallel_quant_supported(
    gguf::Type type, std::size_t cols_full, int world_size, std::string_view name) {
    if (!is_ggml_quant(type)) {
        return;
    }
    if (cols_full % static_cast<std::size_t>(world_size) != 0u) {
        throw std::invalid_argument(
            std::string(kLoadPrefix) + "tensor '" + std::string(name) + "': cols not divisible by world_size");
    }
    const std::size_t cols_local = cols_full / static_cast<std::size_t>(world_size);
    const auto tr = gguf::traits(type);
    if (cols_local % tr.block_elems != 0u && !is_supported_bf16_decode_type(type)) {
        throw std::invalid_argument(
            std::string(kLoadPrefix) + "tensor '" + std::string(name) +
            "': per-rank columns are not divisible by block size and cannot be upcast to BF16");
    }
}

void require_col_parallel_quant_supported(gguf::Type type, std::size_t cols, std::string_view name) {
    if (!is_ggml_quant(type)) {
        return;
    }
    const auto tr = gguf::traits(type);
    if (cols % tr.block_elems != 0u) {
        throw std::invalid_argument(
            std::string(kLoadPrefix) + "tensor '" + std::string(name) + "': cols=" + std::to_string(cols) +
            " not divisible by quant block size");
    }
}

void validate_expert_tensor(
    const DsparkSource& src,
    const ShardTensor& st,
    const DsparkConfig& cfg,
    bool is_down,
    LayerExpertFormat& format,
    std::size_t matrix_index) {
    const std::size_t dim = static_cast<std::size_t>(cfg.dim);
    const std::size_t inter = static_cast<std::size_t>(cfg.moe_inter_dim);
    const std::size_t experts = static_cast<std::size_t>(cfg.expert_count);
    const std::size_t k = is_down ? inter : dim;
    const std::size_t n = is_down ? dim : inter;
    check_ne_3d(src, st, k, n, experts);
    require_expert_source(st.info->type, st.info->name);
    const auto desc = QuantFormatRegistry::instance().require(st.info->type);
    const std::uint64_t slice_bytes_u64 = desc.slice_bytes(k, n);
    const std::size_t slice_bytes = static_cast<std::size_t>(slice_bytes_u64);
    const std::size_t expected_bytes = checked_mul(slice_bytes, experts, "expert stacked bytes");
    if (st.info->size != expected_bytes) {
        throw LoadError(
            src.tensor_path(st),
            st.info->name + ": packed size " + std::to_string(st.info->size) + " != expected " +
                std::to_string(expected_bytes));
    }
    format.matrix_dtypes[matrix_index] = require_mapped_dtype(st.info->type, st.info->name);
    format.matrix_slice_bytes[matrix_index] = slice_bytes;
}

void scan_expert_ue8m0(
    const DsparkSource& src,
    const ShardTensor& st,
    std::size_t slice_bytes,
    std::size_t expert_count,
    io::AlignedBuffer& io_buf) {
    for (std::size_t e = 0; e < expert_count; ++e) {
        const auto raw = src.read_range(st, e * slice_bytes, slice_bytes, io_buf);
        const auto scan = scan_mxfp4_blocks_ue8m0(raw, kMaxSafeUe8m0);
        if (!scan.ok()) {
            throw LoadError(
                src.tensor_path(st),
                st.info->name + " expert " + std::to_string(e) + ": UE8M0 scale " +
                    std::to_string(scan.first_bad_scale) + " exceeds max safe " + std::to_string(kMaxSafeUe8m0));
        }
    }
}

DsparkPlan plan_dspark_source(
    const DsparkSource& src, const MtpMetadata& meta, const DsparkConfig& cfg, const detail::DsparkGeometry& geom) {
    DsparkPlan plan;
    const std::string gpref = meta.standalone ? "" : "mtp.";
    const std::size_t dim = static_cast<std::size_t>(cfg.dim);
    const std::size_t inter = static_cast<std::size_t>(cfg.moe_inter_dim);
    const std::size_t vocab = static_cast<std::size_t>(cfg.vocab_size);
    const std::size_t markov_rank = static_cast<std::size_t>(cfg.markov_rank);
    const std::size_t head_dim = static_cast<std::size_t>(cfg.head_dim);
    const std::size_t q_lora = static_cast<std::size_t>(cfg.q_lora_rank);
    const std::size_t n_heads = static_cast<std::size_t>(cfg.n_heads);
    const std::size_t o_groups_full = static_cast<std::size_t>(cfg.o_groups);
    const std::size_t o_lora = static_cast<std::size_t>(cfg.o_lora_rank);
    const std::size_t wq_b_rows_full = checked_mul(n_heads, head_dim, "wq_b rows");
    const std::size_t wo_b_cols_full = checked_mul(o_groups_full, o_lora, "wo_b cols");
    const std::size_t hc_mix_dim = geom.hc_mix_dim;
    const std::size_t hc_flat_k = geom.hc_flat_k;
    const int ws = geom.world_size;

    plan.main_proj = require_tensor(src, gpref + "fc.weight");
    check_ne_2d(src, plan.main_proj, checked_mul(3u, dim, "main_proj cols"), dim);
    require_bf16_source(plan.main_proj.info->type, plan.main_proj.info->name);

    plan.main_norm = require_tensor(src, gpref + "enc.output_norm.weight");
    check_ne_1d(src, plan.main_norm, dim);
    require_f32_source(plan.main_norm.info->type, plan.main_norm.info->name);

    plan.output_norm = require_tensor(src, gpref + "output_norm.weight");
    check_ne_1d(src, plan.output_norm, dim);
    require_f32_source(plan.output_norm.info->type, plan.output_norm.info->name);

    plan.conf_proj = require_tensor(src, gpref + "conf_proj.weight");
    check_ne_2d(src, plan.conf_proj, dim + markov_rank, 1u);
    require_f32_source(plan.conf_proj.info->type, plan.conf_proj.info->name);

    plan.markov_w1 = require_tensor(src, gpref + "markov_w1.weight");
    check_ne_2d(src, plan.markov_w1, markov_rank, vocab);
    require_bf16_source(plan.markov_w1.info->type, plan.markov_w1.info->name);

    plan.markov_w2 = require_tensor(src, gpref + "markov_w2.weight");
    check_ne_2d(src, plan.markov_w2, markov_rank, vocab);
    require_dense_matrix_source(plan.markov_w2.info->type, plan.markov_w2.info->name);
    require_col_parallel_quant_supported(plan.markov_w2.info->type, markov_rank, plan.markov_w2.info->name);

    for (int s = 0; s < cfg.num_stages; ++s) {
        const std::string sp = meta.stages[static_cast<std::size_t>(s)].tensor_prefix;
        auto& stage = plan.stages[static_cast<std::size_t>(s)];

        stage.attn_norm = require_tensor(src, sp + "attn_norm.weight");
        check_ne_1d(src, stage.attn_norm, dim);
        require_f32_source(stage.attn_norm.info->type, stage.attn_norm.info->name);

        stage.q_norm = require_tensor(src, sp + "attn_q_a_norm.weight");
        check_ne_1d(src, stage.q_norm, q_lora);
        require_f32_source(stage.q_norm.info->type, stage.q_norm.info->name);

        stage.kv_norm = require_tensor(src, sp + "attn_kv_a_norm.weight");
        check_ne_1d(src, stage.kv_norm, head_dim);
        require_f32_source(stage.kv_norm.info->type, stage.kv_norm.info->name);

        stage.attn_sink = require_tensor(src, sp + "attn_sinks.weight");
        check_ne_1d(src, stage.attn_sink, n_heads);
        require_f32_source(stage.attn_sink.info->type, stage.attn_sink.info->name);

        stage.wq_a = require_tensor(src, sp + "attn_q_a.weight");
        check_ne_2d(src, stage.wq_a, dim, q_lora);
        require_bf16_source(stage.wq_a.info->type, stage.wq_a.info->name);

        stage.wq_b = require_tensor(src, sp + "attn_q_b.weight");
        check_ne_2d(src, stage.wq_b, q_lora, wq_b_rows_full);
        require_dense_matrix_source(stage.wq_b.info->type, stage.wq_b.info->name);
        require_col_parallel_quant_supported(stage.wq_b.info->type, q_lora, stage.wq_b.info->name);

        stage.wkv = require_tensor(src, sp + "attn_kv.weight");
        check_ne_2d(src, stage.wkv, dim, head_dim);
        require_bf16_source(stage.wkv.info->type, stage.wkv.info->name);

        stage.wo_a = require_tensor(src, sp + "attn_output_a.weight");
        check_wo_a_shape(src, stage.wo_a, geom.tp);
        require_bf16_source(stage.wo_a.info->type, stage.wo_a.info->name);
        if (is_ggml_quant(stage.wo_a.info->type) &&
            geom.tp.wo_a_group_in % gguf::traits(stage.wo_a.info->type).block_elems != 0u) {
            throw std::invalid_argument(
                std::string(kLoadPrefix) + "tensor '" + stage.wo_a.info->name +
                "': group_in not divisible by quant block size");
        }

        stage.wo_b = require_tensor(src, sp + "attn_output_b.weight");
        check_ne_2d(src, stage.wo_b, wo_b_cols_full, dim);
        require_dense_matrix_source(stage.wo_b.info->type, stage.wo_b.info->name);
        require_row_parallel_quant_supported(stage.wo_b.info->type, wo_b_cols_full, ws, stage.wo_b.info->name);

        stage.ffn_norm = require_tensor(src, sp + "ffn_norm.weight");
        check_ne_1d(src, stage.ffn_norm, dim);
        require_f32_source(stage.ffn_norm.info->type, stage.ffn_norm.info->name);

        stage.ffn_gate_weight = require_tensor(src, sp + "ffn_gate_inp.weight");
        check_ne_2d(src, stage.ffn_gate_weight, dim, static_cast<std::size_t>(cfg.expert_count));
        require_f32_source(stage.ffn_gate_weight.info->type, stage.ffn_gate_weight.info->name);

        stage.ffn_gate_bias = require_tensor(src, sp + "exp_probs_b.bias");
        check_ne_1d(src, stage.ffn_gate_bias, static_cast<std::size_t>(cfg.expert_count));
        require_f32_source(stage.ffn_gate_bias.info->type, stage.ffn_gate_bias.info->name);

        stage.shared_w1 = require_tensor(src, sp + "ffn_gate_shexp.weight");
        check_ne_2d(src, stage.shared_w1, dim, inter);
        require_dense_matrix_source(stage.shared_w1.info->type, stage.shared_w1.info->name);
        require_col_parallel_quant_supported(stage.shared_w1.info->type, dim, stage.shared_w1.info->name);

        stage.shared_w3 = require_tensor(src, sp + "ffn_up_shexp.weight");
        check_ne_2d(src, stage.shared_w3, dim, inter);
        require_dense_matrix_source(stage.shared_w3.info->type, stage.shared_w3.info->name);
        require_col_parallel_quant_supported(stage.shared_w3.info->type, dim, stage.shared_w3.info->name);

        stage.shared_w2 = require_tensor(src, sp + "ffn_down_shexp.weight");
        check_ne_2d(src, stage.shared_w2, inter, dim);
        require_dense_matrix_source(stage.shared_w2.info->type, stage.shared_w2.info->name);
        require_row_parallel_quant_supported(stage.shared_w2.info->type, inter, ws, stage.shared_w2.info->name);

        stage.hc_attn_fn = require_tensor(src, sp + "hc_attn_fn.weight");
        check_ne_2d(src, stage.hc_attn_fn, hc_flat_k, hc_mix_dim);
        require_f32_source(stage.hc_attn_fn.info->type, stage.hc_attn_fn.info->name);

        stage.hc_attn_base = require_tensor(src, sp + "hc_attn_base.weight");
        check_ne_1d(src, stage.hc_attn_base, hc_mix_dim);
        require_f32_source(stage.hc_attn_base.info->type, stage.hc_attn_base.info->name);

        stage.hc_attn_scale = require_tensor(src, sp + "hc_attn_scale.weight");
        check_ne_1d(src, stage.hc_attn_scale, 3u);
        require_f32_source(stage.hc_attn_scale.info->type, stage.hc_attn_scale.info->name);

        stage.hc_ffn_fn = require_tensor(src, sp + "hc_ffn_fn.weight");
        check_ne_2d(src, stage.hc_ffn_fn, hc_flat_k, hc_mix_dim);
        require_f32_source(stage.hc_ffn_fn.info->type, stage.hc_ffn_fn.info->name);

        stage.hc_ffn_base = require_tensor(src, sp + "hc_ffn_base.weight");
        check_ne_1d(src, stage.hc_ffn_base, hc_mix_dim);
        require_f32_source(stage.hc_ffn_base.info->type, stage.hc_ffn_base.info->name);

        stage.hc_ffn_scale = require_tensor(src, sp + "hc_ffn_scale.weight");
        check_ne_1d(src, stage.hc_ffn_scale, 3u);
        require_f32_source(stage.hc_ffn_scale.info->type, stage.hc_ffn_scale.info->name);

        stage.exps_gate = require_tensor(src, sp + "ffn_gate_exps.weight");
        stage.exps_up = require_tensor(src, sp + "ffn_up_exps.weight");
        stage.exps_down = require_tensor(src, sp + "ffn_down_exps.weight");
        validate_expert_tensor(src, stage.exps_gate, cfg, false, stage.format, 0u);
        validate_expert_tensor(src, stage.exps_up, cfg, false, stage.format, 1u);
        validate_expert_tensor(src, stage.exps_down, cfg, true, stage.format, 2u);
    }

    // All schema/dtype/quant checks passed; now scan every MXFP4 routed-expert slice.
    io::AlignedBuffer io_buf;
    for (int s = 0; s < cfg.num_stages; ++s) {
        const auto& stage = plan.stages[static_cast<std::size_t>(s)];
        const std::array<const ShardTensor*, 3> tensors{&stage.exps_gate, &stage.exps_up, &stage.exps_down};
        for (std::size_t m = 0; m < 3u; ++m) {
            if (tensors[m]->info->type == gguf::Type::MXFP4) {
                scan_expert_ue8m0(
                    src,
                    *tensors[m],
                    stage.format.matrix_slice_bytes[m],
                    static_cast<std::size_t>(cfg.expert_count),
                    io_buf);
            }
        }
    }
    return plan;
}

[[nodiscard]] std::vector<DenseMatrixWeight> as_bf16_dense(std::vector<Tensor> tensors) {
    std::vector<DenseMatrixWeight> out;
    out.reserve(tensors.size());
    for (Tensor& t : tensors) {
        DenseMatrixWeight w;
        w.kind = DenseMatrixWeight::Kind::Bf16;
        w.raw = std::move(t);
        out.push_back(std::move(w));
    }
    return out;
}

void upload_dspark_experts(
    const DsparkSource& src,
    const DsparkPlan& plan,
    const DsparkConfig& cfg,
    std::span<Device* const> devices,
    DsparkWeights& dw,
    io::AlignedBuffer& io_buf) {
    const int world_size = static_cast<int>(devices.size());
    const int per_rank_int = cfg.expert_count / world_size;
    const std::size_t per_rank = static_cast<std::size_t>(per_rank_int);
    const std::size_t in_dim = static_cast<std::size_t>(cfg.dim);
    const std::size_t inter = static_cast<std::size_t>(cfg.moe_inter_dim);
    std::vector<std::byte> stage;
    for (int s = 0; s < cfg.num_stages; ++s) {
        const auto su = static_cast<std::size_t>(s);
        const auto& sp = plan.stages[su];
        const auto& fmt = plan.stages[su].format;
        for (int r = 0; r < world_size; ++r) {
            auto& pool = dw.experts.pools[static_cast<std::size_t>(r)][su];
            pool.w1 = create_device_tensor(
                Shape{per_rank, inter, in_dim}, fmt.matrix_dtypes[0], *devices[static_cast<std::size_t>(r)]);
            pool.w3 = create_device_tensor(
                Shape{per_rank, inter, in_dim}, fmt.matrix_dtypes[1], *devices[static_cast<std::size_t>(r)]);
            pool.w2 = create_device_tensor(
                Shape{per_rank, in_dim, inter}, fmt.matrix_dtypes[2], *devices[static_cast<std::size_t>(r)]);
            const std::array<Tensor*, 3> targets{&pool.w1, &pool.w3, &pool.w2};
            const std::array<const ShardTensor*, 3> tensors{&sp.exps_gate, &sp.exps_up, &sp.exps_down};
            for (std::size_t m = 0; m < 3u; ++m) {
                const std::size_t slice_bytes = fmt.matrix_slice_bytes[m];
                stage.resize(checked_mul(per_rank, slice_bytes, "expert staging"));
                for (std::size_t slot = 0; slot < per_rank; ++slot) {
                    const auto e = static_cast<std::uint64_t>(pool.expert_ids[slot]);
                    const auto raw = src.read_range(*tensors[m], e * slice_bytes, slice_bytes, io_buf);
                    std::memcpy(stage.data() + slot * slice_bytes, raw.data(), slice_bytes);
                }
                copy_to_device(devices[static_cast<std::size_t>(r)]->transfer_stream(), stage, *targets[m], 0);
                devices[static_cast<std::size_t>(r)]->transfer_stream().synchronize();
            }
        }
    }
}

DsparkWeights load_dspark_weights_impl(
    const DsparkSource& src,
    const MtpMetadata& meta,
    const DsparkConfig& cfg,
    const detail::DsparkGeometry& geom,
    const DsparkPlan& plan,
    std::span<Device* const> devices,
    const DsparkLoadConfig& load_cfg) {
    const std::size_t ws = devices.size();
    for (std::size_t i = 0; i < ws; ++i) {
        for (std::size_t j = 0; j < ws; ++j) {
            if (i != j) {
                (void)devices[i]->enable_peer_access(*devices[j]);
            }
        }
    }

    DsparkWeights dw;
    dw.config = cfg;
    dw.meta = meta;
    dw.world_size = load_cfg.world_size;
    dw.ranks.resize(ws);
    for (std::size_t r = 0; r < ws; ++r) {
        dw.ranks[r].markov_w2_shard = DenseMatrixWeight{};
    }

    const std::size_t dim = static_cast<std::size_t>(cfg.dim);
    const std::size_t inter = static_cast<std::size_t>(cfg.moe_inter_dim);
    const std::size_t vocab = static_cast<std::size_t>(cfg.vocab_size);
    const std::size_t markov_rank = static_cast<std::size_t>(cfg.markov_rank);
    const std::size_t n_heads = static_cast<std::size_t>(cfg.n_heads);
    const std::size_t head_dim = static_cast<std::size_t>(cfg.head_dim);
    const std::size_t o_groups_full = static_cast<std::size_t>(cfg.o_groups);
    const std::size_t wq_b_rows_full = checked_mul(n_heads, head_dim, "wq_b rows");
    const std::size_t wo_b_cols_full =
        checked_mul(o_groups_full, static_cast<std::size_t>(cfg.o_lora_rank), "wo_b cols");
    const std::size_t experts = static_cast<std::size_t>(cfg.expert_count);

    io::AlignedBuffer io_buf;

    // 1. Global tensors.
    auto main_proj =
        load_replicated_bf16(src, devices, plan.main_proj, dim, checked_mul(3u, dim, "main_proj cols"), io_buf);
    auto main_norm = load_replicated_f32(src, devices, plan.main_norm, Shape{dim}, io_buf);
    auto output_norm = load_replicated_f32(src, devices, plan.output_norm, Shape{dim}, io_buf);
    auto conf_proj = load_replicated_f32(src, devices, plan.conf_proj, Shape{1u, dim + markov_rank}, io_buf);
    auto markov_w1 = load_replicated_bf16(src, devices, plan.markov_w1, vocab, markov_rank, io_buf);
    auto markov_w2 = load_col_parallel_matrix(
        src,
        devices,
        plan.markov_w2,
        vocab,
        markov_rank,
        false,
        load_cfg.enable_fp8_repack,
        dw.fp8_repack_stats,
        io_buf);
    for (std::size_t r = 0; r < ws; ++r) {
        dw.ranks[r].main_proj = std::move(main_proj[r]);
        dw.ranks[r].main_norm = std::move(main_norm[r]);
        dw.ranks[r].output_norm = std::move(output_norm[r]);
        dw.ranks[r].conf_proj = std::move(conf_proj[r]);
        dw.ranks[r].markov_w1 = std::move(markov_w1[r]);
        dw.ranks[r].markov_w2_shard = std::move(markov_w2[r]);
    }

    // 2. Per-stage dense/norm/attention/shared weights.
    for (int s = 0; s < cfg.num_stages; ++s) {
        const auto su = static_cast<std::size_t>(s);
        const auto& sp = plan.stages[su];

        auto attn_norm = load_replicated_f32(src, devices, sp.attn_norm, Shape{dim}, io_buf);
        auto q_norm =
            load_replicated_f32(src, devices, sp.q_norm, Shape{static_cast<std::size_t>(cfg.q_lora_rank)}, io_buf);
        auto kv_norm = load_replicated_f32(src, devices, sp.kv_norm, Shape{head_dim}, io_buf);
        auto attn_sink = load_sharded_1d_f32(src, devices, sp.attn_sink, n_heads, geom.tp.attn_sink_local, io_buf);
        auto wq_a = as_bf16_dense(
            load_replicated_bf16(src, devices, sp.wq_a, static_cast<std::size_t>(cfg.q_lora_rank), dim, io_buf));
        auto wq_b = load_col_parallel_matrix(
            src,
            devices,
            sp.wq_b,
            wq_b_rows_full,
            static_cast<std::size_t>(cfg.q_lora_rank),
            true,
            load_cfg.enable_fp8_repack,
            dw.fp8_repack_stats,
            io_buf);
        auto wkv = as_bf16_dense(load_replicated_bf16(src, devices, sp.wkv, head_dim, dim, io_buf));
        auto wo_a = as_bf16_dense(load_wo_a_sharded_bf16(src, devices, sp.wo_a, geom.tp, io_buf));
        auto wo_b = load_row_parallel_matrix(
            src, devices, sp.wo_b, dim, wo_b_cols_full, true, load_cfg.enable_fp8_repack, dw.fp8_repack_stats, io_buf);
        auto ffn_norm = load_replicated_f32(src, devices, sp.ffn_norm, Shape{dim}, io_buf);
        auto gate_w = load_replicated_f32(src, devices, sp.ffn_gate_weight, Shape{experts, dim}, io_buf);
        auto gate_b = load_replicated_f32(src, devices, sp.ffn_gate_bias, Shape{experts}, io_buf);
        auto shared_w1 = load_col_parallel_matrix(
            src, devices, sp.shared_w1, inter, dim, true, load_cfg.enable_fp8_repack, dw.fp8_repack_stats, io_buf);
        auto shared_w3 = load_col_parallel_matrix(
            src, devices, sp.shared_w3, inter, dim, true, load_cfg.enable_fp8_repack, dw.fp8_repack_stats, io_buf);
        auto shared_w2 = load_row_parallel_matrix(
            src, devices, sp.shared_w2, dim, inter, true, load_cfg.enable_fp8_repack, dw.fp8_repack_stats, io_buf);
        auto hc_attn_fn =
            load_replicated_f32(src, devices, sp.hc_attn_fn, Shape{geom.hc_mix_dim, geom.hc_flat_k}, io_buf);
        auto hc_attn_base = load_replicated_f32(src, devices, sp.hc_attn_base, Shape{geom.hc_mix_dim}, io_buf);
        auto hc_attn_scale = load_replicated_f32(src, devices, sp.hc_attn_scale, Shape{3u}, io_buf);
        auto hc_ffn_fn =
            load_replicated_f32(src, devices, sp.hc_ffn_fn, Shape{geom.hc_mix_dim, geom.hc_flat_k}, io_buf);
        auto hc_ffn_base = load_replicated_f32(src, devices, sp.hc_ffn_base, Shape{geom.hc_mix_dim}, io_buf);
        auto hc_ffn_scale = load_replicated_f32(src, devices, sp.hc_ffn_scale, Shape{3u}, io_buf);

        for (std::size_t r = 0; r < ws; ++r) {
            auto& sw = dw.ranks[r].stages[su];
            sw.attn_norm = std::move(attn_norm[r]);
            sw.q_norm = std::move(q_norm[r]);
            sw.kv_norm = std::move(kv_norm[r]);
            sw.attn_sink = std::move(attn_sink[r]);
            sw.wq_a = std::move(wq_a[r]);
            sw.wq_b = std::move(wq_b[r]);
            sw.wkv = std::move(wkv[r]);
            sw.wo_a = std::move(wo_a[r]);
            sw.wo_b = std::move(wo_b[r]);
            sw.ffn_norm = std::move(ffn_norm[r]);
            sw.ffn_gate_weight = std::move(gate_w[r]);
            sw.ffn_gate_bias = std::move(gate_b[r]);
            sw.shared_w1 = std::move(shared_w1[r]);
            sw.shared_w3 = std::move(shared_w3[r]);
            sw.shared_w2 = std::move(shared_w2[r]);
            sw.hc_attn_fn = std::move(hc_attn_fn[r]);
            sw.hc_attn_base = std::move(hc_attn_base[r]);
            sw.hc_attn_scale = std::move(hc_attn_scale[r]);
            sw.hc_ffn_fn = std::move(hc_ffn_fn[r]);
            sw.hc_ffn_base = std::move(hc_ffn_base[r]);
            sw.hc_ffn_scale = std::move(hc_ffn_scale[r]);
        }
    }

    // 3. 100% resident EP4 routed-expert pools.
    std::vector<LayerExpertFormat> formats(static_cast<std::size_t>(cfg.num_stages));
    for (int s = 0; s < cfg.num_stages; ++s) {
        formats[static_cast<std::size_t>(s)] = plan.stages[static_cast<std::size_t>(s)].format;
    }
    dw.experts = detail::plan_dspark_expert_pool(cfg, load_cfg.world_size, formats);
    upload_dspark_experts(src, plan, cfg, devices, dw, io_buf);

    for (Device* dev : devices) {
        dev->transfer_stream().synchronize();
        dev->compute_stream().synchronize();
    }
    return dw;
}

}  // namespace

DsparkWeights load_dspark_weights(
    const GgufSet& gguf, const ModelArgs& backbone_args, std::vector<Device*> devices, const DsparkLoadConfig& cfg) {
    detail::validate_dspark_load_config(std::span<Device* const>{devices.data(), devices.size()}, cfg);
    ops::register_builtin_gpu_quant_kernels();

    const MtpMetadata meta = inspect_mtp(gguf);
    if (meta.standalone) {
        throw std::invalid_argument(
            std::string(kLoadPrefix) +
            "GgufSet overload expects an embedded non-standalone GGUF (general.architecture=deepseek41); "
            "use the gguf::Reader overload for standalone dflash drafter files");
    }
    const DsparkConfig dcfg = detail::resolve_dspark_config(meta, backbone_args, cfg);
    const detail::DsparkGeometry geom = detail::compute_dspark_geometry(dcfg, cfg.world_size);
    const DsparkSource src(gguf);
    const DsparkPlan plan = plan_dspark_source(src, meta, dcfg, geom);
    return load_dspark_weights_impl(
        src, meta, dcfg, geom, plan, std::span<Device* const>{devices.data(), devices.size()}, cfg);
}

DsparkWeights load_dspark_weights(
    const gguf::Reader& drafter_gguf,
    const ModelArgs& backbone_args,
    std::vector<Device*> devices,
    const DsparkLoadConfig& cfg) {
    detail::validate_dspark_load_config(std::span<Device* const>{devices.data(), devices.size()}, cfg);
    ops::register_builtin_gpu_quant_kernels();

    const MtpMetadata meta = inspect_mtp(drafter_gguf);
    if (!meta.standalone) {
        throw std::invalid_argument(
            std::string(kLoadPrefix) +
            "gguf::Reader overload expects a standalone dflash drafter GGUF; use the GgufSet overload for embedded "
            "mtp.* weights");
    }
    const DsparkSource src(drafter_gguf);
    src.reject_multi_shard_standalone();
    const DsparkConfig dcfg = detail::resolve_dspark_config(meta, backbone_args, cfg);
    const detail::DsparkGeometry geom = detail::compute_dspark_geometry(dcfg, cfg.world_size);
    const DsparkPlan plan = plan_dspark_source(src, meta, dcfg, geom);
    return load_dspark_weights_impl(
        src, meta, dcfg, geom, plan, std::span<Device* const>{devices.data(), devices.size()}, cfg);
}

}  // namespace amiom::model
