// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include "amiom/loader/gguf.hpp"

namespace amiom::host::detail {
// CPU counterpart of the GPU small-M routed expert kernels for deterministic decode.
bool supports_decode(gguf::Type type) noexcept;
void round_decode_activation(bool mx, const float* x, float* out, int k) noexcept;
float decode_dot(gguf::Type type, const std::byte* row, const float* x, int k, bool single) noexcept;
}  // namespace amiom::host::detail
