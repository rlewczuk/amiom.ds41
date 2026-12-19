// SPDX-License-Identifier: Apache-2.0

// DeepSeek's Engram hash tables from an ISTA/portable shard 1 (deepseek41.engram* keys and engram_* tensors).

#pragma once

#include "amiom/engram/policy.hpp"
#include "amiom/loader/gguf.hpp"

namespace amiom::models::deepseek::engram {

amiom::engram::HashTables ista_hash_tables(const gguf::Reader&);

}  // namespace amiom::models::deepseek::engram
