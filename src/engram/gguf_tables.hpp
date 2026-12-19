// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>

#include "amiom/engram/policy.hpp"
#include "amiom/loader/gguf_set.hpp"

namespace amiom::engram::detail {

// Resolves and validates the 2 Engram embedding tables from `set` (external --engram-file or embedded).
std::array<EngramTableInfo, kEngramLayers> gguf_engram_tables(const GgufSet& set);

}  // namespace amiom::engram::detail
