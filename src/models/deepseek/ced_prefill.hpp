// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "amiom/model/ced_prefill.hpp"

namespace amiom::model::detail {

[[nodiscard]] HeadOutputs resolve_final_chunk_head_outputs(
    const HeadOutputs& head_out,
    const CedChunk& final_chunk,
    std::int64_t prompt_len,
    std::size_t max_logit_rows,
    std::size_t vocab_size,
    const Device* rank0_device);

}  // namespace amiom::model::detail
