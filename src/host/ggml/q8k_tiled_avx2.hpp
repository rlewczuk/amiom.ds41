// SPDX-License-Identifier: Apache-2.0

#pragma once

// On-the-fly Q8_K weight conversion + register-tiled AVX2 matmul for m >= 32
// on scalar-LUT I-quants and K-quants (IQ3_XXS, IQ2_S, IQ2_XXS, IQ2_XS, IQ3_S, Q3_K).
// Compiled strictly with -mavx2 -mfma -mf16c -ffp-contract=off; exposes only PODs and
// raw pointers so q8k_tiled_avx2.cpp instantiates zero std:: templates and emits zero
// dynamic initializers. Call only after require_avx2_features().

#include "amiom/loader/gguf.hpp"

namespace amiom::host {
struct QuantMatmulArgs;
}  // namespace amiom::host

namespace amiom::host::detail::q8k_tiled {

inline constexpr int kMinRows = 32;

// Converts weight blocks of `type` on the fly into symmetric Q8_K ([-127, 127]) and
// computes y = W[c0:c1] * x (x in ActFormat::q8_k) with register-tiled AVX2 vpmaddubsw
// (using _mm256_abs_epi8(x_q8) and _mm256_sign_epi8(w_q8, x_q8) to avoid int16 saturation).
void matmul_rows(gguf::Type type, const QuantMatmulArgs& args);

}  // namespace amiom::host::detail::q8k_tiled
