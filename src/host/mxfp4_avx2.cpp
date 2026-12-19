// SPDX-License-Identifier: Apache-2.0

// Zen-2 AVX2+FMA+F16C MXFP4 kernels (compiled strictly with -mavx2 -mfma -mf16c -ffp-contract=off).
// No std:: templates or non-POD globals: guarded by host_isa_static_init and host_isa_no_avx512.

#include "host/mxfp4_avx2.hpp"

#if defined(__AVX512F__) || defined(__AVXVNNI__)
#error "mxfp4_avx2.cpp must not be compiled with AVX-512 or AVX-VNNI"
#endif

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "amiom/host/quant_registry.hpp"

namespace amiom::host::detail::mxfp4 {

namespace {

constexpr std::size_t kBlockBytes = 17;  // 1 B E8M0 + 16 B packed E2M1 nibbles
constexpr std::size_t kQ8_0BlockBytes = 34;
constexpr int kStackPermFloats = 32768;  // 128 KiB L1/L2-hot stack buffer for m < 16
constexpr int kMaxChunkM = 64;

// E2M1 -> BF16 low/high bytes, replicated across both 128-bit lanes for 256-bit PSHUFB.
// Codes 0..7:  +0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0
// Codes 8..15: -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
alignas(32) constexpr std::uint8_t kBf16LutLo[32] = {
    0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0, 0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0,
    0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0, 0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0,
};
alignas(32) constexpr std::uint8_t kBf16LutHi[32] = {
    0x00, 0x3F, 0x3F, 0x3F, 0x40, 0x40, 0x40, 0x40, 0x80, 0xBF, 0xBF, 0xBF, 0xC0, 0xC0, 0xC0, 0xC0,
    0x00, 0x3F, 0x3F, 0x3F, 0x40, 0x40, 0x40, 0x40, 0x80, 0xBF, 0xBF, 0xBF, 0xC0, 0xC0, 0xC0, 0xC0,
};

// ik_llama.cpp +12 unsigned shift on 2x-scaled kvalues_mxfp4 (values in [0, 24]) for
// _mm256_maddubs_epi16 without _mm256_sign_epi8 or AVX-VNNI.
alignas(32) constexpr std::uint8_t kQ8LutU8[32] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

inline float hsum_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

inline std::int32_t hsum_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

// Branchless AVX2 E8M0 -> FP32 scale: exact 0.0f for e == 0, exact 2^(e - 127) for e in [1, 254].
inline __m256 e8m0_to_fp32_broadcast(std::uint8_t e) noexcept {
    const __m256i ev = _mm256_set1_epi32(static_cast<int>(e));
    return _mm256_castsi256_ps(_mm256_slli_epi32(ev, 23));
}

// Branchless 5-op AVX2 E8M0 -> FP32-half (0.5 * 2^(e - 127)):
// exact 0.0f for e == 0, 2^-127 (0x00400000) for e == 1, 2^(e - 128) for e >= 2.
inline __m256 e8m0_to_fp32_half_vec(__m256i e_u32) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i is_zero = _mm256_cmpeq_epi32(e_u32, zero);
    const __m256i is_one = _mm256_cmpeq_epi32(e_u32, one);
    const __m256i norm = _mm256_slli_epi32(_mm256_sub_epi32(e_u32, one), 23);
    const __m256i with_one = _mm256_blendv_epi8(norm, _mm256_set1_epi32(0x00400000), is_one);
    return _mm256_castsi256_ps(_mm256_andnot_si256(is_zero, with_one));
}

inline float e8m0_to_fp32_half_scalar(std::uint8_t e) noexcept {
    const __m256 v = e8m0_to_fp32_half_vec(_mm256_set1_epi32(static_cast<int>(e)));
    return _mm_cvtss_f32(_mm256_castps256_ps128(v));
}

// Pre-permutes `n_blocks` blocks (starting at block `b0`) of one BF16 activation row into
// kGroupPerm[32] FP32 order:
//   [0..3, 16..19, 4..7, 20..23, 8..11, 24..27, 12..15, 28..31]
// matching the zero-cross-lane-shuffle output of 256-bit PSHUFB + unpacklo/hi_epi8/epi16.
void permute_bf16_row(const std::uint16_t* src_bf16, int b0, int n_blocks, float* dst_perm) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    for (int i = 0; i < n_blocks; ++i) {
        const std::uint16_t* sb = src_bf16 + static_cast<std::size_t>(b0 + i) * 32;
        const __m128i lo0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 0));
        const __m128i lo1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 8));
        const __m128i hi0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 16));
        const __m128i hi1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 24));

        const __m256i bf_a = _mm256_inserti128_si256(_mm256_castsi128_si256(lo0), hi0, 1);
        const __m256i bf_b = _mm256_inserti128_si256(_mm256_castsi128_si256(lo1), hi1, 1);

        float* db = dst_perm + static_cast<std::size_t>(i) * 32;
        _mm256_store_ps(db + 0, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, bf_a)));
        _mm256_store_ps(db + 8, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, bf_a)));
        _mm256_store_ps(db + 16, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, bf_b)));
        _mm256_store_ps(db + 24, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, bf_b)));
    }
}

// Decodes 32 weights from one raw 17-byte block_mxfp4 into 4 FP32 vectors in kGroupPerm[32] order,
// scaled by e8m0_to_fp32(blk.e) (exact 0.0f when e == 0).
inline void decode_block_perm(
    const std::uint8_t* blk,
    __m256i lut_lo,
    __m256i lut_hi,
    __m128i mask0f,
    __m256i zero,
    __m256& w0,
    __m256& w1,
    __m256& w2,
    __m256& w3) noexcept {
    const __m256 sc = e8m0_to_fp32_broadcast(blk[0]);
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
    const __m128i lo128 = _mm_and_si128(raw, mask0f);
    const __m128i hi128 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    const __m256i nibs = _mm256_inserti128_si256(_mm256_castsi128_si256(lo128), hi128, 1);

    const __m256i b_lo = _mm256_shuffle_epi8(lut_lo, nibs);
    const __m256i b_hi = _mm256_shuffle_epi8(lut_hi, nibs);
    const __m256i bf_a = _mm256_unpacklo_epi8(b_lo, b_hi);
    const __m256i bf_b = _mm256_unpackhi_epi8(b_lo, b_hi);

    w0 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, bf_a)), sc);
    w1 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, bf_a)), sc);
    w2 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, bf_b)), sc);
    w3 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, bf_b)), sc);
}

// Single-row kernel (m = 1): dual accumulators break Zen-2 FP32 FMA latency chains + 4-cacheline prefetch.
void gemm_tile_m1(
    const std::uint8_t* w_base,
    std::size_t row_bytes,
    int c0,
    int c1,
    int b0,
    int tile_blocks,
    const float* a_perm0,
    float* y0,
    bool accum) noexcept {
    const __m256i lut_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(kBf16LutLo));
    const __m256i lut_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(kBf16LutHi));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    const std::size_t b0_off = static_cast<std::size_t>(b0) * kBlockBytes;

    for (int c = c0; c < c1; ++c) {
        const std::uint8_t* wr = w_base + static_cast<std::size_t>(c) * row_bytes + b0_off;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();

        for (int b = 0; b < tile_blocks; ++b) {
            if (b + 15 < tile_blocks) {
                _mm_prefetch(
                    reinterpret_cast<const char*>(wr + static_cast<std::size_t>(b + 15) * kBlockBytes), _MM_HINT_T0);
            }
            __m256 w0;
            __m256 w1;
            __m256 w2;
            __m256 w3;
            decode_block_perm(
                wr + static_cast<std::size_t>(b) * kBlockBytes, lut_lo, lut_hi, mask0f, zero, w0, w1, w2, w3);
            const float* ap = a_perm0 + static_cast<std::size_t>(b) * 32;
            acc0 = _mm256_fmadd_ps(w0, _mm256_load_ps(ap + 0), acc0);
            acc1 = _mm256_fmadd_ps(w1, _mm256_load_ps(ap + 8), acc1);
            acc0 = _mm256_fmadd_ps(w2, _mm256_load_ps(ap + 16), acc0);
            acc1 = _mm256_fmadd_ps(w3, _mm256_load_ps(ap + 24), acc1);
        }
        const float sum = hsum_ps(_mm256_add_ps(acc0, acc1));
        const int idx = c - c0;
        if (accum) {
            y0[idx] += sum;
        } else {
            y0[idx] = sum;
        }
    }
}

// 2-row, 3-row, and 4-row M-blocked kernels: decode weights once, reuse across MR rows.
template <int MR>
void gemm_tile_mr(
    const std::uint8_t* w_base,
    std::size_t row_bytes,
    int c0,
    int c1,
    int b0,
    int tile_blocks,
    const float* a_perm_base,
    std::size_t a_row_stride,
    float* const* y_rows,
    bool accum) noexcept {
    static_assert(MR >= 2 && MR <= 4);
    const __m256i lut_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(kBf16LutLo));
    const __m256i lut_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(kBf16LutHi));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    const std::size_t b0_off = static_cast<std::size_t>(b0) * kBlockBytes;

    for (int c = c0; c < c1; ++c) {
        const std::uint8_t* wr = w_base + static_cast<std::size_t>(c) * row_bytes + b0_off;
        __m256 acc[MR];
        for (int r = 0; r < MR; ++r) {
            acc[r] = _mm256_setzero_ps();
        }
        for (int b = 0; b < tile_blocks; ++b) {
            if (b + 15 < tile_blocks) {
                _mm_prefetch(
                    reinterpret_cast<const char*>(wr + static_cast<std::size_t>(b + 15) * kBlockBytes), _MM_HINT_T0);
            }
            const std::uint8_t* blk = wr + static_cast<std::size_t>(b) * kBlockBytes;
            const __m256 sc = e8m0_to_fp32_broadcast(blk[0]);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
            const __m128i lo128 = _mm_and_si128(raw, mask0f);
            const __m128i hi128 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
            const __m256i nibs = _mm256_inserti128_si256(_mm256_castsi128_si256(lo128), hi128, 1);

            const __m256i b_lo = _mm256_shuffle_epi8(lut_lo, nibs);
            const __m256i b_hi = _mm256_shuffle_epi8(lut_hi, nibs);
            const __m256i bf_a = _mm256_unpacklo_epi8(b_lo, b_hi);
            const __m256i bf_b = _mm256_unpackhi_epi8(b_lo, b_hi);

            const std::size_t boff = static_cast<std::size_t>(b) * 32;
            const __m256 w0 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, bf_a)), sc);
            const __m256 w1 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, bf_a)), sc);
            for (int r = 0; r < MR; ++r) {
                const float* ap = a_perm_base + static_cast<std::size_t>(r) * a_row_stride + boff;
                acc[r] = _mm256_fmadd_ps(w0, _mm256_load_ps(ap + 0), acc[r]);
                acc[r] = _mm256_fmadd_ps(w1, _mm256_load_ps(ap + 8), acc[r]);
            }
            const __m256 w2 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, bf_b)), sc);
            const __m256 w3 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, bf_b)), sc);
            for (int r = 0; r < MR; ++r) {
                const float* ap = a_perm_base + static_cast<std::size_t>(r) * a_row_stride + boff;
                acc[r] = _mm256_fmadd_ps(w2, _mm256_load_ps(ap + 16), acc[r]);
                acc[r] = _mm256_fmadd_ps(w3, _mm256_load_ps(ap + 24), acc[r]);
            }
        }
        const int idx = c - c0;
        for (int r = 0; r < MR; ++r) {
            const float sum = hsum_ps(acc[r]);
            if (accum) {
                y_rows[r][idx] += sum;
            } else {
                y_rows[r][idx] = sum;
            }
        }
    }
}

void run_perm_chunk(
    const QuantMatmulArgs& args, int r_start, int m_chunk, float* a_perm_buf, std::size_t buf_floats) noexcept {
    const auto* w_base = static_cast<const std::uint8_t*>(args.weights);
    const int nb = args.n_k / 32;
    const int max_blocks_in_buf = static_cast<int>(buf_floats / (static_cast<std::size_t>(m_chunk) * 32));
    const int tile_cap = max_blocks_in_buf < 1 ? 1 : max_blocks_in_buf;

    for (int b0 = 0; b0 < nb; b0 += tile_cap) {
        const int tile_blocks = (nb - b0) < tile_cap ? (nb - b0) : tile_cap;
        const std::size_t row_stride = static_cast<std::size_t>(tile_blocks) * 32;
        const bool accum = args.accumulate || (b0 > 0);

        for (int r = 0; r < m_chunk; ++r) {
            const auto* src = static_cast<const std::uint16_t*>(args.x[r_start + r]);
            permute_bf16_row(src, b0, tile_blocks, a_perm_buf + static_cast<std::size_t>(r) * row_stride);
        }

        int r = 0;
        for (; r + 4 <= m_chunk; r += 4) {
            gemm_tile_mr<4>(
                w_base,
                args.row_bytes,
                args.c0,
                args.c1,
                b0,
                tile_blocks,
                a_perm_buf + static_cast<std::size_t>(r) * row_stride,
                row_stride,
                args.y + r_start + r,
                accum);
        }
        const int rem = m_chunk - r;
        if (rem == 3) {
            gemm_tile_mr<3>(
                w_base,
                args.row_bytes,
                args.c0,
                args.c1,
                b0,
                tile_blocks,
                a_perm_buf + static_cast<std::size_t>(r) * row_stride,
                row_stride,
                args.y + r_start + r,
                accum);
        } else if (rem == 2) {
            gemm_tile_mr<2>(
                w_base,
                args.row_bytes,
                args.c0,
                args.c1,
                b0,
                tile_blocks,
                a_perm_buf + static_cast<std::size_t>(r) * row_stride,
                row_stride,
                args.y + r_start + r,
                accum);
        } else if (rem == 1) {
            gemm_tile_m1(
                w_base,
                args.row_bytes,
                args.c0,
                args.c1,
                b0,
                tile_blocks,
                a_perm_buf + static_cast<std::size_t>(r) * row_stride,
                args.y[r_start + r],
                accum);
        }
    }
}

}  // namespace

void decode_block_f32(const void* block_mxfp4, float* out32) {
    const auto* blk = static_cast<const std::uint8_t*>(block_mxfp4);
    const __m256i lut_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(kBf16LutLo));
    const __m256i lut_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(kBf16LutHi));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();

    __m256 w0;
    __m256 w1;
    __m256 w2;
    __m256 w3;
    decode_block_perm(blk, lut_lo, lut_hi, mask0f, zero, w0, w1, w2, w3);

    // Unpack kGroupPerm[32] back to natural weight order [0..31].
    _mm_storeu_ps(out32 + 0, _mm256_castps256_ps128(w0));
    _mm_storeu_ps(out32 + 4, _mm256_castps256_ps128(w1));
    _mm_storeu_ps(out32 + 8, _mm256_castps256_ps128(w2));
    _mm_storeu_ps(out32 + 12, _mm256_castps256_ps128(w3));
    _mm_storeu_ps(out32 + 16, _mm256_extractf128_ps(w0, 1));
    _mm_storeu_ps(out32 + 20, _mm256_extractf128_ps(w1, 1));
    _mm_storeu_ps(out32 + 24, _mm256_extractf128_ps(w2, 1));
    _mm_storeu_ps(out32 + 28, _mm256_extractf128_ps(w3, 1));
}

void block_matmul_rows(const QuantMatmulArgs& args) {
    if (args.n_rows <= 0 || args.c1 <= args.c0 || args.n_k <= 0) {
        return;
    }
    if (args.n_rows < 16 || args.workspace == nullptr) {
        // L1/L2-hot per-worker stack a_perm for decode / small batches (m < 16),
        // also used as a safe fallback if a caller passes null workspace for m >= 16.
        alignas(32) float a_perm_stack[kStackPermFloats];
        for (int r0 = 0; r0 < args.n_rows; r0 += 15) {
            const int chunk = (args.n_rows - r0) < 15 ? (args.n_rows - r0) : 15;
            run_perm_chunk(args, r0, chunk, a_perm_stack, kStackPermFloats);
        }
        return;
    }
    // Shared a_perm buffer for m >= 16.
    auto* shared_buf = static_cast<float*>(args.workspace);
    for (int r0 = 0; r0 < args.n_rows; r0 += kMaxChunkM) {
        const int chunk = (args.n_rows - r0) < kMaxChunkM ? (args.n_rows - r0) : kMaxChunkM;
        run_perm_chunk(args, r0, chunk, shared_buf, kWorkspaceFloats);
    }
}

void q8_0_matmul_rows(const QuantMatmulArgs& args) {
    if (args.n_rows <= 0 || args.c1 <= args.c0 || args.n_k <= 0) {
        return;
    }
    const auto* w_base = static_cast<const std::uint8_t*>(args.weights);
    const int nb = args.n_k / 32;
    const __m256i lut_u8 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kQ8LutU8));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (int r0 = 0; r0 < args.n_rows; r0 += kMaxChunkM) {
        const int m = (args.n_rows - r0) < kMaxChunkM ? (args.n_rows - r0) : kMaxChunkM;

        for (int c = args.c0; c < args.c1; ++c) {
            const std::uint8_t* wr = w_base + static_cast<std::size_t>(c) * args.row_bytes;
            const int out_idx = c - args.c0;

            if (m == 1) {
                const auto* x0 = static_cast<const std::uint8_t*>(args.x[r0]);
                float acc0 = 0.0F;
                float acc1 = 0.0F;
                for (int b = 0; b < nb; ++b) {
                    if (b + 15 < nb) {
                        _mm_prefetch(
                            reinterpret_cast<const char*>(wr + static_cast<std::size_t>(b + 15) * kBlockBytes),
                            _MM_HINT_T0);
                    }
                    const std::uint8_t* wblk = wr + static_cast<std::size_t>(b) * kBlockBytes;
                    const std::uint8_t* xblk = x0 + static_cast<std::size_t>(b) * kQ8_0BlockBytes;

                    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wblk + 1));
                    const __m256i nibs = _mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm_and_si128(raw, mask0f)),
                        _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f),
                        1);
                    const __m256i w_u8 = _mm256_shuffle_epi8(lut_u8, nibs);
                    const __m256i x_i8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xblk + 2));

                    const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, x_i8), ones16);
                    const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, x_i8), ones16);
                    const std::int32_t dot = hsum_epi32(p32) - 12 * hsum_epi32(s32);

                    std::uint16_t d16 = 0;
                    std::memcpy(&d16, xblk, sizeof(d16));
                    const float scale = e8m0_to_fp32_half_scalar(wblk[0]) * _cvtsh_ss(d16);
                    if ((b & 1) == 0) {
                        acc0 += static_cast<float>(dot) * scale;
                    } else {
                        acc1 += static_cast<float>(dot) * scale;
                    }
                }
                const float total = acc0 + acc1;
                if (args.accumulate) {
                    args.y[r0][out_idx] += total;
                } else {
                    args.y[r0][out_idx] = total;
                }
                continue;
            }

            float acc[kMaxChunkM];
            for (int r = 0; r < m; ++r) {
                acc[r] = 0.0F;
            }
            for (int b = 0; b < nb; ++b) {
                if (b + 15 < nb) {
                    _mm_prefetch(
                        reinterpret_cast<const char*>(wr + static_cast<std::size_t>(b + 15) * kBlockBytes),
                        _MM_HINT_T0);
                }
                const std::uint8_t* wblk = wr + static_cast<std::size_t>(b) * kBlockBytes;
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wblk + 1));
                const __m256i nibs = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_and_si128(raw, mask0f)),
                    _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f),
                    1);
                const __m256i w_u8 = _mm256_shuffle_epi8(lut_u8, nibs);
                const float sw = e8m0_to_fp32_half_scalar(wblk[0]);
                const std::size_t xoff = static_cast<std::size_t>(b) * kQ8_0BlockBytes;

                int r = 0;
                for (; r + 4 <= m; r += 4) {
                    const auto* x0 = static_cast<const std::uint8_t*>(args.x[r0 + r + 0]) + xoff;
                    const auto* x1 = static_cast<const std::uint8_t*>(args.x[r0 + r + 1]) + xoff;
                    const auto* x2 = static_cast<const std::uint8_t*>(args.x[r0 + r + 2]) + xoff;
                    const auto* x3 = static_cast<const std::uint8_t*>(args.x[r0 + r + 3]) + xoff;

                    const __m256i xi0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + 2));
                    const __m256i xi1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + 2));
                    const __m256i xi2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2 + 2));
                    const __m256i xi3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3 + 2));

                    const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, xi0), ones16);
                    const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, xi1), ones16);
                    const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, xi2), ones16);
                    const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, xi3), ones16);
                    const __m256i p0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                    const __m128i pdots =
                        _mm_add_epi32(_mm256_castsi256_si128(p0123), _mm256_extracti128_si256(p0123, 1));

                    const __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, xi0), ones16);
                    const __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, xi1), ones16);
                    const __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, xi2), ones16);
                    const __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, xi3), ones16);
                    const __m256i s0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(s0, s1), _mm256_hadd_epi32(s2, s3));
                    const __m128i sdots =
                        _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1));

                    const __m128i dots = _mm_sub_epi32(pdots, _mm_mullo_epi32(sdots, _mm_set1_epi32(12)));

                    std::uint16_t d0 = 0;
                    std::uint16_t d1 = 0;
                    std::uint16_t d2 = 0;
                    std::uint16_t d3 = 0;
                    std::memcpy(&d0, x0, sizeof(d0));
                    std::memcpy(&d1, x1, sizeof(d1));
                    std::memcpy(&d2, x2, sizeof(d2));
                    std::memcpy(&d3, x3, sizeof(d3));
                    const __m128 dx = _mm_set_ps(_cvtsh_ss(d3), _cvtsh_ss(d2), _cvtsh_ss(d1), _cvtsh_ss(d0));
                    const __m128 scales = _mm_mul_ps(_mm_set1_ps(sw), dx);
                    const __m128 cur = _mm_loadu_ps(acc + r);
                    _mm_storeu_ps(acc + r, _mm_fmadd_ps(_mm_cvtepi32_ps(dots), scales, cur));
                }
                for (; r < m; ++r) {
                    const auto* xr = static_cast<const std::uint8_t*>(args.x[r0 + r]) + xoff;
                    const __m256i xi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr + 2));
                    const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, xi), ones16);
                    const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, xi), ones16);
                    const std::int32_t dot = hsum_epi32(p32) - 12 * hsum_epi32(s32);
                    std::uint16_t d16 = 0;
                    std::memcpy(&d16, xr, sizeof(d16));
                    acc[r] += static_cast<float>(dot) * (sw * _cvtsh_ss(d16));
                }
            }
            for (int r = 0; r < m; ++r) {
                if (args.accumulate) {
                    args.y[r0 + r][out_idx] += acc[r];
                } else {
                    args.y[r0 + r][out_idx] = acc[r];
                }
            }
        }
    }
}

}  // namespace amiom::host::detail::mxfp4
