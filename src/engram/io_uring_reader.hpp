// SPDX-License-Identifier: Apache-2.0

// Internal test seam for IoUringReader: forces the pread fallback path deterministically.

#pragma once

#include <cstdint>
#include <memory>

#include "amiom/engram/streamer.hpp"

namespace amiom::engram::detail {

[[nodiscard]] std::unique_ptr<IoUringReader> make_pread_fallback_reader(std::uint32_t queue_depth = 128);

}  // namespace amiom::engram::detail
