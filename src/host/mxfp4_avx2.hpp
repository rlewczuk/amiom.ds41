// SPDX-License-Identifier: Apache-2.0

#pragma once

// Zen-2 AVX2+FMA+F16C MXFP4 kernels operating directly on raw row-major block_mxfp4
// (17 B / 32 weights: 1 B E8M0 exponent + 16 B packed E2M1 nibbles).
// mxfp4_avx2.cpp is compiled with -mavx2 -mfma -mf16c -ffp-contract=off; this header
// exposes only PODs and raw pointers so mxfp4_avx2.cpp instantiates zero std:: templates
// and emits zero dynamic initializers. Call only after require_avx2_features().

#include <cstddef>

namespace amiom::host {
struct QuantMatmulArgs;
}  // namespace amiom::host

namespace amiom::host::detail::mxfp4 {

// Per-worker 64-byte-aligned scratch for shared a_perm staging when m >= 16
// (64 rows * 5120 floats = 1.25 MiB; larger m or K tiles cleanly inside this buffer).
inline constexpr std::size_t kWorkspaceFloats = std::size_t{64} * 5120;
inline constexpr std::size_t kWorkspaceBytes = kWorkspaceFloats * sizeof(float);

// Decodes one raw 17-byte block_mxfp4 into 32 FP32 values using the AVX2 PSHUFB BF16 LUT
// and branchless E8M0->FP32 decode (exact 0.0f for e == 0).
void decode_block_f32(const void* block_mxfp4, float* out32);

// Primary MXFP4 matmul_rows kernel (ActFormat::bf16_act_quant):
// ktransformers 256-bit PSHUFB BF16 LUT + pre-permuted a_perm (L1-hot stack buffer for m < 16,
// shared args.workspace for m >= 16), 4-token M-blocking, 2/3-row remainders, dual accumulator
// for m = 1, and 4-cacheline prefetch.
void block_matmul_rows(const QuantMatmulArgs& args);

// Alternative MXFP4 matmul_rows kernel (ActFormat::q8_0):
// ik_llama.cpp +12 unsigned shift on kvalues_mxfp4 (eliminating _mm256_sign_epi8 on Zen 2) +
// branchless 5-op AVX2 E8M0->FP32-half decode (exact 0.0f for e == 0).
void q8_0_matmul_rows(const QuantMatmulArgs& args);

}  // namespace amiom::host::detail::mxfp4
