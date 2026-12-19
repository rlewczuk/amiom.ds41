// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "amiom/loader/gguf.hpp"

namespace amiom {

class GgufSet;

struct MtpStageInfo {
    std::uint32_t stage = 0;
    std::string tensor_prefix;
    std::uint32_t expert_count = 0;
    std::uint32_t expert_used_count = 0;
    std::optional<gguf::Type> gate_type;
    std::optional<gguf::Type> up_type;
    std::optional<gguf::Type> down_type;
    std::uint32_t tensor_count = 0;
};

struct MtpMetadata {
    bool present = false;
    bool standalone = false;
    std::uint32_t num_stages = 0;
    std::uint32_t block_size = 0;
    std::uint32_t noise_token_id = 0;
    std::uint32_t markov_rank = 0;
    std::uint32_t expert_count = 0;
    std::uint32_t expert_used_count = 0;
    std::vector<int> target_layer_ids;
    std::vector<MtpStageInfo> stages;
    bool has_enc_output_norm = false;
    bool has_fc = false;
    bool has_confidence_head = false;
    bool has_markov_w1 = false;
    bool has_markov_w2 = false;
    bool has_output_norm = false;
};

// Inspects standalone --drafter GGUFs (general.architecture == "dflash") or single-file
// embedded MTP GGUFs. Sets present = true only when MTP stage tensors exist.
[[nodiscard]] MtpMetadata inspect_mtp(const gguf::Reader& reader);

// Inspects a multi-shard or single-file GgufSet for embedded mtp.0..2 (or blk.<base+s>.*)
// DSpark weights. Sets present = true only when MTP stage tensors exist.
[[nodiscard]] MtpMetadata inspect_mtp(const GgufSet& set);

}  // namespace amiom
