// SPDX-License-Identifier: Apache-2.0

#include "amiom/loader/mtp.hpp"

#include <charconv>
#include <map>
#include <string>
#include <string_view>

#include "amiom/loader/gguf_set.hpp"

namespace amiom {

namespace {

std::optional<std::uint32_t> get_u32_if(const gguf::Reader& r, std::string_view key) {
    const auto info = r.value_info(key);
    if (!info || info->array) {
        return std::nullopt;
    }
    if (info->type == gguf::ValueType::UINT32) {
        return r.get<std::uint32_t>(key);
    }
    if (info->type == gguf::ValueType::INT32) {
        const auto v = r.get<std::int32_t>(key);
        if (v >= 0) {
            return static_cast<std::uint32_t>(v);
        }
    }
    return std::nullopt;
}

std::vector<int> get_int_array_if(const gguf::Reader& r, std::string_view key) {
    const auto info = r.value_info(key);
    if (!info || !info->array) {
        return {};
    }
    std::vector<int> out;
    if (info->type == gguf::ValueType::INT32) {
        const auto raw = r.get_array<std::int32_t>(key);
        out.assign(raw.begin(), raw.end());
    } else if (info->type == gguf::ValueType::UINT32) {
        const auto raw = r.get_array<std::uint32_t>(key);
        out.reserve(raw.size());
        for (const std::uint32_t v : raw) {
            out.push_back(static_cast<int>(v));
        }
    }
    return out;
}

bool parse_prefix_index(std::string_view name, std::string_view prefix, std::uint32_t& idx, std::string_view& suffix) {
    if (!name.starts_with(prefix)) {
        return false;
    }
    const std::string_view rest = name.substr(prefix.size());
    const std::size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0) {
        return false;
    }
    const std::string_view num = rest.substr(0, dot);
    std::uint32_t value = 0;
    const auto [end, ec] = std::from_chars(num.data(), num.data() + num.size(), value);
    if (ec != std::errc{} || end != num.data() + num.size()) {
        return false;
    }
    idx = value;
    suffix = rest.substr(dot + 1);
    return true;
}

void record_stage_tensor(
    std::map<std::uint32_t, MtpStageInfo>& stage_map,
    std::uint32_t stage,
    const std::string& prefix,
    std::string_view suffix,
    const gguf::TensorInfo& info) {
    auto& st = stage_map[stage];
    if (st.tensor_prefix.empty()) {
        st.stage = stage;
        st.tensor_prefix = prefix;
    }
    ++st.tensor_count;
    if (suffix == "ffn_gate_exps.weight") {
        st.gate_type = info.type;
        if (info.ne.size() >= 3) {
            st.expert_count = static_cast<std::uint32_t>(info.ne[2]);
        }
    } else if (suffix == "ffn_up_exps.weight") {
        st.up_type = info.type;
        if (info.ne.size() >= 3 && st.expert_count == 0) {
            st.expert_count = static_cast<std::uint32_t>(info.ne[2]);
        }
    } else if (suffix == "ffn_down_exps.weight") {
        st.down_type = info.type;
        if (info.ne.size() >= 3 && st.expert_count == 0) {
            st.expert_count = static_cast<std::uint32_t>(info.ne[2]);
        }
    }
}

void inspect_mtp_from_tensors(
    const gguf::Reader& meta, std::span<const gguf::TensorInfo* const> tensors, MtpMetadata& out) {
    const bool is_dflash =
        meta.has("general.architecture") && meta.get<std::string>("general.architecture") == "dflash";
    out.standalone = is_dflash;

    if (is_dflash) {
        out.block_size = get_u32_if(meta, "dflash.block_size").value_or(0);
        out.noise_token_id = get_u32_if(meta, "dflash.noise_token_id")
                                 .value_or(get_u32_if(meta, "tokenizer.ggml.mask_token_id").value_or(0));
        out.markov_rank = get_u32_if(meta, "dflash.markov_rank").value_or(0);
        out.expert_count = get_u32_if(meta, "dflash.expert_count").value_or(0);
        out.expert_used_count = get_u32_if(meta, "dflash.expert_used_count").value_or(0);
        out.target_layer_ids = get_int_array_if(meta, "dflash.target_layers");
    } else {
        out.block_size = get_u32_if(meta, "deepseek41.dspark.block_size").value_or(0);
        out.noise_token_id = get_u32_if(meta, "deepseek41.dspark.noise_token_id").value_or(0);
        out.markov_rank = get_u32_if(meta, "deepseek41.dspark.markov_rank").value_or(0);
        out.expert_count = get_u32_if(meta, "deepseek41.dspark.expert_count").value_or(0);
        out.expert_used_count = get_u32_if(meta, "deepseek41.dspark.expert_used_count").value_or(0);
        out.target_layer_ids = get_int_array_if(meta, "deepseek41.dspark.target_layers");
        if (out.target_layer_ids.empty()) {
            out.target_layer_ids = get_int_array_if(meta, "deepseek41.dspark_target_layer_ids");
        }
    }

    std::map<std::uint32_t, MtpStageInfo> stage_map;
    std::map<std::uint32_t, MtpStageInfo> blk_fallback_map;
    const std::uint32_t backbone_layers = is_dflash ? 0U : get_u32_if(meta, "deepseek41.block_count").value_or(0U);

    for (const gguf::TensorInfo* tp : tensors) {
        const gguf::TensorInfo& t = *tp;
        const std::string_view name = t.name;

        if (is_dflash) {
            if (name == "enc.output_norm.weight") {
                out.has_enc_output_norm = true;
            } else if (name == "fc.weight") {
                out.has_fc = true;
            } else if (name == "conf_proj.weight") {
                out.has_confidence_head = true;
            } else if (name == "markov_w1.weight") {
                out.has_markov_w1 = true;
                if (out.markov_rank == 0 && !t.ne.empty()) {
                    out.markov_rank = static_cast<std::uint32_t>(t.ne[0]);
                }
            } else if (name == "markov_w2.weight") {
                out.has_markov_w2 = true;
                if (out.markov_rank == 0 && !t.ne.empty()) {
                    out.markov_rank = static_cast<std::uint32_t>(t.ne[0]);
                }
            } else if (name == "output_norm.weight") {
                out.has_output_norm = true;
            }
            std::uint32_t stage = 0;
            std::string_view suffix;
            if (parse_prefix_index(name, "blk.", stage, suffix)) {
                record_stage_tensor(stage_map, stage, "blk." + std::to_string(stage) + ".", suffix, t);
            }
        } else {
            if (name == "mtp.enc.output_norm.weight") {
                out.has_enc_output_norm = true;
            } else if (name == "mtp.fc.weight") {
                out.has_fc = true;
            } else if (name == "mtp.conf_proj.weight") {
                out.has_confidence_head = true;
            } else if (name == "mtp.markov_w1.weight") {
                out.has_markov_w1 = true;
                if (out.markov_rank == 0 && !t.ne.empty()) {
                    out.markov_rank = static_cast<std::uint32_t>(t.ne[0]);
                }
            } else if (name == "mtp.markov_w2.weight") {
                out.has_markov_w2 = true;
                if (out.markov_rank == 0 && !t.ne.empty()) {
                    out.markov_rank = static_cast<std::uint32_t>(t.ne[0]);
                }
            } else if (name == "mtp.output_norm.weight") {
                out.has_output_norm = true;
            }
            std::uint32_t idx = 0;
            std::string_view suffix;
            if (parse_prefix_index(name, "mtp.", idx, suffix)) {
                record_stage_tensor(stage_map, idx, "mtp." + std::to_string(idx) + ".", suffix, t);
            } else if (backbone_layers > 0 && parse_prefix_index(name, "blk.", idx, suffix) && idx >= backbone_layers) {
                const std::uint32_t stage = idx - backbone_layers;
                record_stage_tensor(blk_fallback_map, stage, "blk." + std::to_string(idx) + ".", suffix, t);
            }
        }
    }

    auto& chosen = !stage_map.empty() ? stage_map : blk_fallback_map;
    out.stages.reserve(chosen.size());
    for (auto& [stage, info] : chosen) {
        if (info.expert_count == 0) {
            info.expert_count = out.expert_count;
        }
        if (info.expert_used_count == 0) {
            info.expert_used_count = out.expert_used_count;
        }
        out.stages.push_back(std::move(info));
    }
    out.num_stages = static_cast<std::uint32_t>(out.stages.size());
    out.present = out.num_stages > 0;
    if (out.expert_count == 0 && !out.stages.empty()) {
        out.expert_count = out.stages.front().expert_count;
    }
}

}  // namespace

MtpMetadata inspect_mtp(const gguf::Reader& reader) {
    std::vector<const gguf::TensorInfo*> ptrs;
    const auto ts = reader.tensors();
    ptrs.reserve(ts.size());
    for (const auto& t : ts) {
        ptrs.push_back(&t);
    }
    MtpMetadata out{};
    inspect_mtp_from_tensors(reader, ptrs, out);
    return out;
}

MtpMetadata inspect_mtp(const GgufSet& set) {
    std::vector<const gguf::TensorInfo*> ptrs;
    for (std::uint32_t s = 0; s < set.shard_count(); ++s) {
        const auto& shard = set.shard_header(s);
        ptrs.reserve(ptrs.size() + shard.tensors().size());
        for (const auto& t : shard.tensors()) {
            ptrs.push_back(&t);
        }
    }
    MtpMetadata out{};
    inspect_mtp_from_tensors(set.metadata(), ptrs, out);
    return out;
}

}  // namespace amiom
