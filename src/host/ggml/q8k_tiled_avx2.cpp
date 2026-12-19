// SPDX-License-Identifier: Apache-2.0

// On-the-fly symmetric Q8_K weight conversion + 2x4 register-tiled AVX2 vpmaddubsw matmul
// for m >= 32 on scalar-LUT I-quants and K-quants (IQ3_XXS, IQ2_S, IQ2_XXS, IQ2_XS, IQ3_S, Q3_K).
// Compiled strictly with -mavx2 -mfma -mf16c -ffp-contract=off. Zero std:: templates, zero
// non-POD globals, zero AVX-512 / AVX-VNNI instructions.

#include "host/ggml/q8k_tiled_avx2.hpp"

#if defined(__AVX512F__) || defined(__AVXVNNI__)
#error "q8k_tiled_avx2.cpp must not be compiled with AVX-512 or AVX-VNNI"
#endif

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "amiom/host/quant_registry.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "host/ggml/ggml-common.h"
#include "host/ggml/ggml-shim.h"

namespace amiom::host::detail::q8k_tiled {

namespace {

constexpr int kTileBlocks = 32;  // up to 8,192 K elements per tile (~18 KiB on stack for 2 rows)
constexpr std::size_t kActQ8KBlockBytes = sizeof(block_q8_K);
static_assert(kActQ8KBlockBytes == 292);

alignas(32) constexpr std::uint8_t kBitMasks32[32] = {
    1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
    1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
};
alignas(32) constexpr std::int8_t kSignByteShuf32[32] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
};

struct alignas(32) SymQ8KBlock {
    std::int8_t qs[256];  // symmetric [-127, 127], never -128
    float d;
    float pad[7];
};
static_assert(sizeof(SymQ8KBlock) == 288);

inline std::int32_t hsum_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

inline __m128i hsum4_epi32(__m256i v0, __m256i v1, __m256i v2, __m256i v3) noexcept {
    const __m256i s01 = _mm256_hadd_epi32(v0, v1);
    const __m256i s23 = _mm256_hadd_epi32(v2, v3);
    const __m256i s0123 = _mm256_hadd_epi32(s01, s23);
    return _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1));
}

// Expands 32 sign bits (4 bytes: bit==1 -> -1, bit==0 -> +1) into 32 int8 lanes.
inline __m256i expand_32_signs(std::uint8_t s0, std::uint8_t s1, std::uint8_t s2, std::uint8_t s3) noexcept {
    const std::uint32_t packed =
        static_cast<std::uint32_t>(s0) | (static_cast<std::uint32_t>(s1) << 8U) |
        (static_cast<std::uint32_t>(s2) << 16U) | (static_cast<std::uint32_t>(s3) << 24U);
    const __m256i shuf = _mm256_load_si256(reinterpret_cast<const __m256i*>(kSignByteShuf32));
    const __m256i bmask = _mm256_load_si256(reinterpret_cast<const __m256i*>(kBitMasks32));
    const __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(packed)), shuf);
    const __m256i is_neg = _mm256_cmpeq_epi8(_mm256_and_si256(v, bmask), bmask);
    return _mm256_or_si256(is_neg, _mm256_set1_epi8(1));
}

// Converts 32 signed int8 weights scaled by (db0 for 0..15, db1 for 16..31) into 32 floats.
inline void store_32_i8_scaled(const __m256i w_i8, float db0, float db1, float* dst32) noexcept {
    const __m128i lo = _mm256_castsi256_si128(w_i8);
    const __m128i hi = _mm256_extracti128_si256(w_i8, 1);
    const __m256 s0 = _mm256_set1_ps(db0);
    const __m256 s1 = _mm256_set1_ps(db1);
    _mm256_store_ps(dst32 + 0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), s0));
    _mm256_store_ps(dst32 + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), s0));
    _mm256_store_ps(dst32 + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), s1));
    _mm256_store_ps(dst32 + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), s1));
}

void quantize_f32_to_sym_q8k(const float* src256, SymQ8KBlock& dst) noexcept {
    const __m256 sign_mask = _mm256_set1_ps(-0.0F);
    __m256 vmax = _mm256_setzero_ps();
    for (int i = 0; i < 256; i += 8) {
        const __m256 v = _mm256_load_ps(src256 + i);
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, v));
    }
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    const float amax = _mm_cvtss_f32(m4);
    if (amax == 0.0F) {
        dst.d = 0.0F;
        std::memset(dst.qs, 0, sizeof(dst.qs));
        return;
    }
    dst.d = amax / 127.0F;
    const __m256 vinv = _mm256_set1_ps(127.0F / amax);
    const __m256i lo_lim = _mm256_set1_epi32(-127);
    const __m256i hi_lim = _mm256_set1_epi32(127);
    for (int s = 0; s < 256; s += 32) {
        const __m256i i0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(src256 + s + 0), vinv)), lo_lim), hi_lim);
        const __m256i i1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(src256 + s + 8), vinv)), lo_lim), hi_lim);
        const __m256i i2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(src256 + s + 16), vinv)), lo_lim), hi_lim);
        const __m256i i3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(src256 + s + 24), vinv)), lo_lim), hi_lim);
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        const __m256i q = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst.qs + s), q);
    }
}

void dequant_block_iq2_xxs(const void* blk_ptr, float* y) noexcept {
    const auto* x = static_cast<const block_iq2_xxs*>(blk_ptr);
    const float d = GGML_FP16_TO_FP32(x->d);
    std::uint32_t aux32[2]{};
    const auto* aux8 = reinterpret_cast<const std::uint8_t*>(aux32);
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        std::memcpy(aux32, x->qs + std::ptrdiff_t{4} * ib32, 2 * sizeof(std::uint32_t));
        const float db = d * (0.5F + static_cast<float>(aux32[1] >> 28U)) * 0.25F;
        const __m256i w_mag = _mm256_set_epi64x(
            static_cast<long long>(iq2xxs_grid[aux8[3]]),
            static_cast<long long>(iq2xxs_grid[aux8[2]]),
            static_cast<long long>(iq2xxs_grid[aux8[1]]),
            static_cast<long long>(iq2xxs_grid[aux8[0]]));
        const __m256i sgn = expand_32_signs(
            ksigns_iq2xs[(aux32[1] >> 0U) & 127U],
            ksigns_iq2xs[(aux32[1] >> 7U) & 127U],
            ksigns_iq2xs[(aux32[1] >> 14U) & 127U],
            ksigns_iq2xs[(aux32[1] >> 21U) & 127U]);
        store_32_i8_scaled(_mm256_sign_epi8(w_mag, sgn), db, db, y + std::ptrdiff_t{32} * ib32);
    }
}

void dequant_block_iq2_xs(const void* blk_ptr, float* y) noexcept {
    const auto* x = static_cast<const block_iq2_xs*>(blk_ptr);
    const float d = GGML_FP16_TO_FP32(x->d);
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        const float db0 = d * (0.5F + static_cast<float>(x->scales[ib32] & 0xFU)) * 0.25F;
        const float db1 = d * (0.5F + static_cast<float>(x->scales[ib32] >> 4U)) * 0.25F;
        const std::uint16_t* q4 = x->qs + std::ptrdiff_t{4} * ib32;
        const __m256i w_mag = _mm256_set_epi64x(
            static_cast<long long>(iq2xs_grid[q4[3] & 511U]),
            static_cast<long long>(iq2xs_grid[q4[2] & 511U]),
            static_cast<long long>(iq2xs_grid[q4[1] & 511U]),
            static_cast<long long>(iq2xs_grid[q4[0] & 511U]));
        const __m256i sgn = expand_32_signs(
            ksigns_iq2xs[q4[0] >> 9U],
            ksigns_iq2xs[q4[1] >> 9U],
            ksigns_iq2xs[q4[2] >> 9U],
            ksigns_iq2xs[q4[3] >> 9U]);
        store_32_i8_scaled(_mm256_sign_epi8(w_mag, sgn), db0, db1, y + std::ptrdiff_t{32} * ib32);
    }
}

void dequant_block_iq2_s(const void* blk_ptr, float* y) noexcept {
    const auto* x = static_cast<const block_iq2_s*>(blk_ptr);
    const float d = GGML_FP16_TO_FP32(x->d);
    const std::uint8_t* qs = x->qs;
    const std::uint8_t* qh = x->qh;
    const std::uint8_t* signs = qs + QK_K / 8;
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        const float db0 = d * (0.5F + static_cast<float>(x->scales[ib32] & 0xFU)) * 0.25F;
        const float db1 = d * (0.5F + static_cast<float>(x->scales[ib32] >> 4U)) * 0.25F;
        const std::uint32_t qhb = qh[ib32];
        const __m256i w_mag = _mm256_set_epi64x(
            static_cast<long long>(iq2s_grid[qs[3] | ((qhb << 2U) & 0x300U)]),
            static_cast<long long>(iq2s_grid[qs[2] | ((qhb << 4U) & 0x300U)]),
            static_cast<long long>(iq2s_grid[qs[1] | ((qhb << 6U) & 0x300U)]),
            static_cast<long long>(iq2s_grid[qs[0] | ((qhb << 8U) & 0x300U)]));
        const __m256i sgn = expand_32_signs(signs[0], signs[1], signs[2], signs[3]);
        store_32_i8_scaled(_mm256_sign_epi8(w_mag, sgn), db0, db1, y + std::ptrdiff_t{32} * ib32);
        qs += 4;
        signs += 4;
    }
}

void dequant_block_iq3_xxs(const void* blk_ptr, float* y) noexcept {
    const auto* x = static_cast<const block_iq3_xxs*>(blk_ptr);
    const float d = GGML_FP16_TO_FP32(x->d);
    const std::uint8_t* qs = x->qs;
    const std::uint8_t* scales_and_signs = qs + QK_K / 4;
    std::uint32_t aux32 = 0;
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        std::memcpy(&aux32, scales_and_signs + std::ptrdiff_t{4} * ib32, sizeof(aux32));
        const float db = d * (0.5F + static_cast<float>(aux32 >> 28U)) * 0.5F;
        const __m256i w_mag = _mm256_set_epi32(
            static_cast<int>(iq3xxs_grid[qs[7]]),
            static_cast<int>(iq3xxs_grid[qs[6]]),
            static_cast<int>(iq3xxs_grid[qs[5]]),
            static_cast<int>(iq3xxs_grid[qs[4]]),
            static_cast<int>(iq3xxs_grid[qs[3]]),
            static_cast<int>(iq3xxs_grid[qs[2]]),
            static_cast<int>(iq3xxs_grid[qs[1]]),
            static_cast<int>(iq3xxs_grid[qs[0]]));
        const __m256i sgn = expand_32_signs(
            ksigns_iq2xs[(aux32 >> 0U) & 127U],
            ksigns_iq2xs[(aux32 >> 7U) & 127U],
            ksigns_iq2xs[(aux32 >> 14U) & 127U],
            ksigns_iq2xs[(aux32 >> 21U) & 127U]);
        store_32_i8_scaled(_mm256_sign_epi8(w_mag, sgn), db, db, y + std::ptrdiff_t{32} * ib32);
        qs += 8;
    }
}

void dequant_block_iq3_s(const void* blk_ptr, float* y) noexcept {
    const auto* x = static_cast<const block_iq3_s*>(blk_ptr);
    const float d = GGML_FP16_TO_FP32(x->d);
    const std::uint8_t* qs = x->qs;
    const std::uint8_t* qh = x->qh;
    const std::uint8_t* signs = x->signs;
    for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
        const float db1 = d * static_cast<float>(1 + 2 * (x->scales[ib32 / 2] & 0xFU));
        const float db2 = d * static_cast<float>(1 + 2 * (x->scales[ib32 / 2] >> 4U));
        {
            const std::uint32_t qh0 = qh[0];
            const __m256i w_mag = _mm256_set_epi32(
                static_cast<int>(iq3s_grid[qs[7] | ((qh0 << 1U) & 256U)]),
                static_cast<int>(iq3s_grid[qs[6] | ((qh0 << 2U) & 256U)]),
                static_cast<int>(iq3s_grid[qs[5] | ((qh0 << 3U) & 256U)]),
                static_cast<int>(iq3s_grid[qs[4] | ((qh0 << 4U) & 256U)]),
                static_cast<int>(iq3s_grid[qs[3] | ((qh0 << 5U) & 256U)]),
                static_cast<int>(iq3s_grid[qs[2] | ((qh0 << 6U) & 256U)]),
                static_cast<int>(iq3s_grid[qs[1] | ((qh0 << 7U) & 256U)]),
                static_cast<int>(iq3s_grid[qs[0] | ((qh0 << 8U) & 256U)]));
            const __m256i sgn = expand_32_signs(signs[0], signs[1], signs[2], signs[3]);
            store_32_i8_scaled(_mm256_sign_epi8(w_mag, sgn), db1, db1, y + std::ptrdiff_t{32} * ib32);
        }
        qs += 8;
        signs += 4;
        {
            const std::uint32_t qh1 = qh[1];
            const __m256i w_mag = _mm256_set_epi32(
                static_cast<int>(iq3s_grid[qs[7] | ((qh1 << 1U) & 256U)]),
                static_cast<int>(iq3s_grid[qs[6] | ((qh1 << 2U) & 256U)]),
                static_cast<int>(iq3s_grid[qs[5] | ((qh1 << 3U) & 256U)]),
                static_cast<int>(iq3s_grid[qs[4] | ((qh1 << 4U) & 256U)]),
                static_cast<int>(iq3s_grid[qs[3] | ((qh1 << 5U) & 256U)]),
                static_cast<int>(iq3s_grid[qs[2] | ((qh1 << 6U) & 256U)]),
                static_cast<int>(iq3s_grid[qs[1] | ((qh1 << 7U) & 256U)]),
                static_cast<int>(iq3s_grid[qs[0] | ((qh1 << 8U) & 256U)]));
            const __m256i sgn = expand_32_signs(signs[0], signs[1], signs[2], signs[3]);
            store_32_i8_scaled(_mm256_sign_epi8(w_mag, sgn), db2, db2, y + std::ptrdiff_t{32} * (ib32 + 1));
        }
        qh += 2;
        qs += 8;
        signs += 4;
    }
}

void dequant_block_q3_k(const void* blk_ptr, float* y) noexcept {
    const auto* x = static_cast<const block_q3_K*>(blk_ptr);
    constexpr std::uint32_t kMask1 = 0x03030303U;
    constexpr std::uint32_t kMask2 = 0x0F0F0F0FU;
    std::uint32_t aux[4]{};
    std::memcpy(aux, x->scales, 12);
    const std::uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4U) & kMask2) | (((tmp >> 4U) & kMask1) << 4U);
    aux[3] = ((aux[1] >> 4U) & kMask2) | (((tmp >> 6U) & kMask1) << 4U);
    aux[0] = (aux[0] & kMask2) | (((tmp >> 0U) & kMask1) << 4U);
    aux[1] = (aux[1] & kMask2) | (((tmp >> 2U) & kMask1) << 4U);
    const auto* scales = reinterpret_cast<const std::int8_t*>(aux);

    const float d_all = GGML_FP16_TO_FP32(x->d);
    const std::uint8_t* q = x->qs;
    const __m256i hm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x->hmask));
    const __m256i mask3 = _mm256_set1_epi8(3);
    const __m256i four = _mm256_set1_epi8(4);
    const __m256i zero = _mm256_setzero_si256();
    int is = 0;
    std::uint8_t m = 1;
    for (int n = 0; n < QK_K; n += 128) {
        const __m256i qvec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
        for (int j = 0; j < 4; ++j) {
            const __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(qvec, 2 * j), mask3);
            const __m256i hbit = _mm256_cmpeq_epi8(_mm256_and_si256(hm, _mm256_set1_epi8(static_cast<char>(m))), zero);
            const __m256i sub = _mm256_and_si256(hbit, four);
            const __m256i w_i8 = _mm256_sub_epi8(q2, sub);
            const float dl0 = d_all * static_cast<float>(scales[is++] - 32);
            const float dl1 = d_all * static_cast<float>(scales[is++] - 32);
            store_32_i8_scaled(w_i8, dl0, dl1, y);
            y += 32;
            m = static_cast<std::uint8_t>(m << 1U);
        }
        q += 32;
    }
}

using DequantBlockFn = void (*)(const void*, float*) noexcept;

struct TypeInfo {
    DequantBlockFn dequant;
    std::size_t block_bytes;
};

TypeInfo type_info(gguf::Type type) noexcept {
    switch (type) {
        case gguf::Type::IQ3_XXS: return {&dequant_block_iq3_xxs, sizeof(block_iq3_xxs)};
        case gguf::Type::IQ2_S: return {&dequant_block_iq2_s, sizeof(block_iq2_s)};
        case gguf::Type::IQ2_XXS: return {&dequant_block_iq2_xxs, sizeof(block_iq2_xxs)};
        case gguf::Type::IQ2_XS: return {&dequant_block_iq2_xs, sizeof(block_iq2_xs)};
        case gguf::Type::IQ3_S: return {&dequant_block_iq3_s, sizeof(block_iq3_s)};
        case gguf::Type::Q3_K: return {&dequant_block_q3_k, sizeof(block_q3_K)};
        default: return {nullptr, 0};
    }
}

void convert_weight_tile(
    const std::uint8_t* wrow,
    int b0,
    int tile_blocks,
    TypeInfo info,
    SymQ8KBlock* dst) noexcept {
    alignas(32) float tmp[256];
    for (int b = 0; b < tile_blocks; ++b) {
        info.dequant(wrow + static_cast<std::size_t>(b0 + b) * info.block_bytes, tmp);
        quantize_f32_to_sym_q8k(tmp, dst[b]);
    }
}

// 2x4 tiled AVX2 Q8_K dot kernel: 2 weight rows x 4 activation rows in 15 YMM registers (zero spills).
// Uses _mm256_abs_epi8(x_q8) in [0, 128] and _mm256_sign_epi8(w_q8, x_q8) in [-127, 127], so
// max pair product sum is 128 * 127 * 2 = 32,512 <= 32,767 (exact, zero int16 saturation).
void dot_2x4_tile(
    const SymQ8KBlock* w0_blocks,
    const SymQ8KBlock* w1_blocks,
    int b0,
    int tile_blocks,
    const void* const* x4,
    float out0[4],
    float out1[4]) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const auto* xb0 = static_cast<const block_q8_K*>(x4[0]) + b0;
    const auto* xb1 = static_cast<const block_q8_K*>(x4[1]) + b0;
    const auto* xb2 = static_cast<const block_q8_K*>(x4[2]) + b0;
    const auto* xb3 = static_cast<const block_q8_K*>(x4[3]) + b0;

    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();

    for (int b = 0; b < tile_blocks; ++b) {
        __m256i s00 = _mm256_setzero_si256();
        __m256i s01 = _mm256_setzero_si256();
        __m256i s02 = _mm256_setzero_si256();
        __m256i s03 = _mm256_setzero_si256();
        __m256i s10 = _mm256_setzero_si256();
        __m256i s11 = _mm256_setzero_si256();
        __m256i s12 = _mm256_setzero_si256();
        __m256i s13 = _mm256_setzero_si256();

        const std::int8_t* w0q = w0_blocks[b].qs;
        const std::int8_t* w1q = w1_blocks[b].qs;
        const std::int8_t* x0q = xb0[b].qs;
        const std::int8_t* x1q = xb1[b].qs;
        const std::int8_t* x2q = xb2[b].qs;
        const std::int8_t* x3q = xb3[b].qs;

        for (int off = 0; off < 256; off += 32) {
            const __m256i vw0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w0q + off));
            const __m256i vw1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w1q + off));

            const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0q + off));
            const __m256i ax0 = _mm256_abs_epi8(vx0);
            s00 = _mm256_add_epi32(s00, _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(vw0, vx0)), ones16));
            s10 = _mm256_add_epi32(s10, _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(vw1, vx0)), ones16));

            const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1q + off));
            const __m256i ax1 = _mm256_abs_epi8(vx1);
            s01 = _mm256_add_epi32(s01, _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(vw0, vx1)), ones16));
            s11 = _mm256_add_epi32(s11, _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(vw1, vx1)), ones16));

            const __m256i vx2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2q + off));
            const __m256i ax2 = _mm256_abs_epi8(vx2);
            s02 = _mm256_add_epi32(s02, _mm256_madd_epi16(_mm256_maddubs_epi16(ax2, _mm256_sign_epi8(vw0, vx2)), ones16));
            s12 = _mm256_add_epi32(s12, _mm256_madd_epi16(_mm256_maddubs_epi16(ax2, _mm256_sign_epi8(vw1, vx2)), ones16));

            const __m256i vx3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3q + off));
            const __m256i ax3 = _mm256_abs_epi8(vx3);
            s03 = _mm256_add_epi32(s03, _mm256_madd_epi16(_mm256_maddubs_epi16(ax3, _mm256_sign_epi8(vw0, vx3)), ones16));
            s13 = _mm256_add_epi32(s13, _mm256_madd_epi16(_mm256_maddubs_epi16(ax3, _mm256_sign_epi8(vw1, vx3)), ones16));
        }

        const __m128 dx = _mm_set_ps(xb3[b].d, xb2[b].d, xb1[b].d, xb0[b].d);
        const __m128 dots0 = _mm_cvtepi32_ps(hsum4_epi32(s00, s01, s02, s03));
        const __m128 dots1 = _mm_cvtepi32_ps(hsum4_epi32(s10, s11, s12, s13));
        acc0 = _mm_fmadd_ps(dots0, _mm_mul_ps(_mm_set1_ps(w0_blocks[b].d), dx), acc0);
        acc1 = _mm_fmadd_ps(dots1, _mm_mul_ps(_mm_set1_ps(w1_blocks[b].d), dx), acc1);
    }

    _mm_storeu_ps(out0, acc0);
    _mm_storeu_ps(out1, acc1);
}

float dot_1x1_tile(const SymQ8KBlock* w_blocks, int b0, int tile_blocks, const void* x_ptr) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const auto* xb = static_cast<const block_q8_K*>(x_ptr) + b0;
    float acc = 0.0F;
    for (int b = 0; b < tile_blocks; ++b) {
        __m256i sumi = _mm256_setzero_si256();
        const std::int8_t* wq = w_blocks[b].qs;
        const std::int8_t* xq = xb[b].qs;
        for (int off = 0; off < 256; off += 32) {
            const __m256i vw = _mm256_load_si256(reinterpret_cast<const __m256i*>(wq + off));
            const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + off));
            const __m256i ax = _mm256_abs_epi8(vx);
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw, vx)), ones16));
        }
        acc += static_cast<float>(hsum_epi32(sumi)) * (w_blocks[b].d * xb[b].d);
    }
    return acc;
}

void dot_1x4_tile(
    const SymQ8KBlock* w_blocks,
    int b0,
    int tile_blocks,
    const void* const* x4,
    float out[4]) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const auto* xb0 = static_cast<const block_q8_K*>(x4[0]) + b0;
    const auto* xb1 = static_cast<const block_q8_K*>(x4[1]) + b0;
    const auto* xb2 = static_cast<const block_q8_K*>(x4[2]) + b0;
    const auto* xb3 = static_cast<const block_q8_K*>(x4[3]) + b0;
    __m128 acc = _mm_setzero_ps();
    for (int b = 0; b < tile_blocks; ++b) {
        __m256i s0 = _mm256_setzero_si256();
        __m256i s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256();
        __m256i s3 = _mm256_setzero_si256();
        const std::int8_t* wq = w_blocks[b].qs;
        for (int off = 0; off < 256; off += 32) {
            const __m256i vw = _mm256_load_si256(reinterpret_cast<const __m256i*>(wq + off));
            const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb0[b].qs + off));
            const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb1[b].qs + off));
            const __m256i vx2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb2[b].qs + off));
            const __m256i vx3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb3[b].qs + off));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(vx0), _mm256_sign_epi8(vw, vx0)), ones16));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(vx1), _mm256_sign_epi8(vw, vx1)), ones16));
            s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(vx2), _mm256_sign_epi8(vw, vx2)), ones16));
            s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(vx3), _mm256_sign_epi8(vw, vx3)), ones16));
        }
        const __m128 dx = _mm_set_ps(xb3[b].d, xb2[b].d, xb1[b].d, xb0[b].d);
        const __m128 dots = _mm_cvtepi32_ps(hsum4_epi32(s0, s1, s2, s3));
        acc = _mm_fmadd_ps(dots, _mm_mul_ps(_mm_set1_ps(w_blocks[b].d), dx), acc);
    }
    _mm_storeu_ps(out, acc);
}

}  // namespace

void matmul_rows(gguf::Type type, const QuantMatmulArgs& args) {
    if (args.n_rows <= 0 || args.c1 <= args.c0 || args.n_k <= 0) {
        return;
    }
    const TypeInfo info = type_info(type);
    if (info.dequant == nullptr) {
        return;
    }
    const auto* w_base = static_cast<const std::uint8_t*>(args.weights);
    const int nb = args.n_k / QK_K;

    alignas(32) SymQ8KBlock w_q8[2][kTileBlocks];

    for (int b0 = 0; b0 < nb; b0 += kTileBlocks) {
        const int tile_blocks = (nb - b0) < kTileBlocks ? (nb - b0) : kTileBlocks;
        const bool accum = args.accumulate || (b0 > 0);

        int c = args.c0;
        for (; c + 2 <= args.c1; c += 2) {
            convert_weight_tile(w_base + static_cast<std::size_t>(c + 0) * args.row_bytes, b0, tile_blocks, info, w_q8[0]);
            convert_weight_tile(w_base + static_cast<std::size_t>(c + 1) * args.row_bytes, b0, tile_blocks, info, w_q8[1]);

            const int idx0 = c - args.c0;
            const int idx1 = idx0 + 1;
            int r = 0;
            for (; r + 4 <= args.n_rows; r += 4) {
                float out0[4];
                float out1[4];
                dot_2x4_tile(w_q8[0], w_q8[1], b0, tile_blocks, args.x + r, out0, out1);
                for (int j = 0; j < 4; ++j) {
                    if (accum) {
                        args.y[r + j][idx0] += out0[j];
                        args.y[r + j][idx1] += out1[j];
                    } else {
                        args.y[r + j][idx0] = out0[j];
                        args.y[r + j][idx1] = out1[j];
                    }
                }
            }
            for (; r < args.n_rows; ++r) {
                const float v0 = dot_1x1_tile(w_q8[0], b0, tile_blocks, args.x[r]);
                const float v1 = dot_1x1_tile(w_q8[1], b0, tile_blocks, args.x[r]);
                if (accum) {
                    args.y[r][idx0] += v0;
                    args.y[r][idx1] += v1;
                } else {
                    args.y[r][idx0] = v0;
                    args.y[r][idx1] = v1;
                }
            }
        }
        if (c < args.c1) {
            convert_weight_tile(w_base + static_cast<std::size_t>(c) * args.row_bytes, b0, tile_blocks, info, w_q8[0]);
            const int idx0 = c - args.c0;
            int r = 0;
            for (; r + 4 <= args.n_rows; r += 4) {
                float out0[4];
                dot_1x4_tile(w_q8[0], b0, tile_blocks, args.x + r, out0);
                for (int j = 0; j < 4; ++j) {
                    if (accum) {
                        args.y[r + j][idx0] += out0[j];
                    } else {
                        args.y[r + j][idx0] = out0[j];
                    }
                }
            }
            for (; r < args.n_rows; ++r) {
                const float v0 = dot_1x1_tile(w_q8[0], b0, tile_blocks, args.x[r]);
                if (accum) {
                    args.y[r][idx0] += v0;
                } else {
                    args.y[r][idx0] = v0;
                }
            }
        }
    }
}

}  // namespace amiom::host::detail::q8k_tiled
