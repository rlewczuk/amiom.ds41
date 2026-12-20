// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/graph.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/indexer_score.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "ops/indexer_score/indexer_score_detail.hpp"

namespace {

using amiom::DataType;
using amiom::Device;
using amiom::Graph;
using amiom::Shape;
using amiom::StorageLayout;
using amiom::Stream;
using amiom::Tensor;
using amiom::ops::indexer_score;
using amiom::ops::IndexerScoreOptions;
using amiom::ops::kIndexCandidateBlockSize;
using amiom::ops::kIndexerKFp4RowBytes;
using amiom::ops::kIndexHeadDim;
using amiom::ops::kIndexNumHeads;
using amiom::ops::detail::compute_indexer_mask_words;
using amiom::ops::detail::compute_indexer_num_blocks;
using amiom::ops::detail::compute_indexer_score_launch_config;
using amiom::ops::detail::IndexerKernelKind;
using amiom::ops::detail::IndexerKeyKind;
using amiom::ops::detail::IndexerScoreLaunchConfig;
using amiom::ops::detail::IndexerScoreOptionsMeta;
using amiom::ops::detail::IndexerScoreSpec;
using amiom::ops::detail::IndexerScoreTensorMeta;
using amiom::ops::detail::kIndexerDecodeColsPerCta;
using amiom::ops::detail::kIndexerDecodeThreads;
using amiom::ops::detail::kIndexerPrefillColsPerCta;
using amiom::ops::detail::kIndexerPrefillRowsPerCta;
using amiom::ops::detail::kIndexerPrefillThreads;
using amiom::ops::detail::kMaxIndexerGridX;
using amiom::ops::detail::kMaxIndexerGridY;
using amiom::ops::detail::validate_indexer_score_inputs;

IndexerScoreTensorMeta make_meta(
    const Shape& shape,
    DataType dtype,
    const void* device,
    const void* buffer,
    std::size_t byte_offset = 0u,
    std::size_t byte_size = 4096u,
    StorageLayout layout = StorageLayout::RowMajor,
    bool has_buffer = true) {
    return IndexerScoreTensorMeta{
        .has_buffer = has_buffer,
        .buffer = buffer,
        .byte_offset = byte_offset,
        .byte_size = byte_size,
        .shape = &shape,
        .dtype = dtype,
        .layout = layout,
        .device = device,
    };
}

[[nodiscard]] std::uint16_t f32_to_bf16_host(float v) noexcept {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(v);
    if (std::isnan(v)) {
        return static_cast<std::uint16_t>((u | 0x00400000u) >> 16);
    }
    const std::uint32_t rounded = u + 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(rounded >> 16);
}

[[nodiscard]] float bf16_to_f32_host(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

[[nodiscard]] double e2m1_nibble_to_f64(std::uint8_t nibble) noexcept {
    constexpr std::array<double, 8> kMag = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double val = kMag[nibble & 0x7u];
    return ((nibble & 0x8u) != 0u) ? -val : val;
}

[[nodiscard]] double ue8m0_to_f64(std::uint8_t exponent) noexcept {
    return std::ldexp(1.0, static_cast<int>(exponent) - 127);
}

struct RefResult {
    std::vector<double> scores;
    std::vector<bool> active;
    std::vector<double> block_max;
};

[[nodiscard]] RefResult reference_indexer_score_fp64(
    const std::vector<std::uint16_t>& q_bf16,
    const std::vector<double>& weights_f64,
    const std::vector<std::uint8_t>* k_fp4,
    const std::vector<std::uint16_t>* k_bf16,
    std::size_t rows,
    std::size_t k_total,
    std::size_t out_cols,
    float weight_scale,
    std::size_t compress_ratio,
    std::size_t block_size,
    const std::vector<std::int32_t>* pos,
    const std::vector<std::int32_t>* k_len,
    const std::vector<std::int32_t>* k_start,
    const std::vector<std::uint32_t>* candidate_mask) {
    const std::size_t num_blocks = compute_indexer_num_blocks(out_cols, block_size);
    const std::size_t mask_words = compute_indexer_mask_words(num_blocks);

    RefResult res;
    res.scores.assign(rows * out_cols, -std::numeric_limits<double>::infinity());
    res.active.assign(rows * out_cols, false);
    res.block_max.assign(rows * num_blocks, -std::numeric_limits<double>::infinity());

    // Pre-dequantize k rows in fp64.
    std::vector<double> k_deq(k_total * kIndexHeadDim, 0.0);
    for (std::size_t t = 0; t < k_total; ++t) {
        if (k_fp4 != nullptr) {
            const std::uint8_t* row = k_fp4->data() + t * kIndexerKFp4RowBytes;
            for (std::size_t g = 0; g < 4u; ++g) {
                const double scale = ue8m0_to_f64(row[64u + g]);
                for (std::size_t j = 0; j < 16u; ++j) {
                    const std::uint8_t packed = row[g * 16u + j];
                    k_deq[t * kIndexHeadDim + g * 32u + 2u * j] =
                        e2m1_nibble_to_f64(static_cast<std::uint8_t>(packed & 0x0Fu)) * scale;
                    k_deq[t * kIndexHeadDim + g * 32u + 2u * j + 1u] =
                        e2m1_nibble_to_f64(static_cast<std::uint8_t>((packed >> 4) & 0x0Fu)) * scale;
                }
            }
        } else if (k_bf16 != nullptr) {
            for (std::size_t d = 0; d < kIndexHeadDim; ++d) {
                k_deq[t * kIndexHeadDim + d] = static_cast<double>(bf16_to_f32_host((*k_bf16)[t * kIndexHeadDim + d]));
            }
        }
    }

    for (std::size_t m = 0; m < rows; ++m) {
        const std::int64_t base = (k_start != nullptr) ? static_cast<std::int64_t>((*k_start)[m]) : 0;
        std::int64_t reach = 0;
        if (base >= 0 && base < static_cast<std::int64_t>(k_total)) {
            const std::int64_t avail = static_cast<std::int64_t>(k_total) - base;
            const std::int64_t max_reach = std::min<std::int64_t>(avail, static_cast<std::int64_t>(out_cols));
            std::int64_t raw_reach = static_cast<std::int64_t>(out_cols);
            if (k_len != nullptr) {
                raw_reach = static_cast<std::int64_t>((*k_len)[m]);
            } else if (pos != nullptr) {
                const std::int64_t p = static_cast<std::int64_t>((*pos)[m]);
                raw_reach = (p >= 0) ? ((p + 1) / static_cast<std::int64_t>(compress_ratio)) : 0;
            }
            reach = std::clamp<std::int64_t>(raw_reach, 0, max_reach);
        }

        for (std::size_t t = 0; t < out_cols; ++t) {
            const std::size_t blk = t / block_size;
            bool is_active = static_cast<std::int64_t>(t) < reach;
            if (is_active && candidate_mask != nullptr) {
                const std::uint32_t word = (*candidate_mask)[m * mask_words + (blk >> 5)];
                is_active = ((word >> (blk & 31u)) & 1u) != 0u;
            }
            if (!is_active) {
                continue;
            }
            res.active[m * out_cols + t] = true;
            const double* k_vec =
                k_deq.data() + static_cast<std::size_t>(base + static_cast<std::int64_t>(t)) * kIndexHeadDim;
            double score = 0.0;
            for (std::size_t h = 0; h < kIndexNumHeads; ++h) {
                double dot = 0.0;
                const std::size_t q_off = (m * kIndexNumHeads + h) * kIndexHeadDim;
                for (std::size_t d = 0; d < kIndexHeadDim; ++d) {
                    dot += static_cast<double>(bf16_to_f32_host(q_bf16[q_off + d])) * k_vec[d];
                }
                const double w_val = weights_f64[m * kIndexNumHeads + h] * static_cast<double>(weight_scale);
                score += w_val * std::max(0.0, dot);
            }
            res.scores[m * out_cols + t] = score;
            if (score > res.block_max[m * num_blocks + blk]) {
                res.block_max[m * num_blocks + blk] = score;
            }
        }
    }
    return res;
}

[[nodiscard]] std::vector<std::uint16_t> make_random_bf16(std::size_t n, std::uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<std::uint16_t> out(n);
    for (std::uint16_t& v : out) {
        v = f32_to_bf16_host(dist(rng));
    }
    return out;
}

[[nodiscard]] std::vector<std::uint8_t> make_random_fp4_k(
    std::size_t rows, std::uint32_t seed, std::uint8_t exp_lo = 123u, std::uint8_t exp_hi = 131u) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(static_cast<int>(exp_lo), static_cast<int>(exp_hi));
    std::vector<std::uint8_t> out(rows * kIndexerKFp4RowBytes);
    for (std::size_t r = 0; r < rows; ++r) {
        std::uint8_t* dst = out.data() + r * kIndexerKFp4RowBytes;
        for (std::size_t i = 0; i < 64u; ++i) {
            dst[i] = static_cast<std::uint8_t>(byte_dist(rng));
        }
        for (std::size_t g = 0; g < 4u; ++g) {
            dst[64u + g] = static_cast<std::uint8_t>(exp_dist(rng));
        }
    }
    return out;
}

[[nodiscard]] std::vector<float> tensor_to_f32_host(const Tensor& t) {
    if (t.dtype() == DataType::F32) {
        return t.to_vector<float>();
    }
    const auto bits = t.to_vector<std::uint16_t>();
    std::vector<float> out(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) {
        out[i] = bf16_to_f32_host(bits[i]);
    }
    return out;
}

void check_scores_against_ref(
    const std::vector<float>& actual, const RefResult& ref, DataType out_dtype, double custom_tol = -1.0) {
    REQUIRE(actual.size() == ref.scores.size());
    double err_sq = 0.0;
    double ref_sq = 0.0;
    std::size_t active_count = 0u;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (!ref.active[i]) {
            CHECK(std::isinf(actual[i]));
            CHECK(actual[i] < 0.0f);
        } else {
            ++active_count;
            CHECK(std::isfinite(actual[i]));
            const double diff = static_cast<double>(actual[i]) - ref.scores[i];
            err_sq += diff * diff;
            ref_sq += ref.scores[i] * ref.scores[i];
        }
    }
    if (active_count > 0u) {
        const double tol = (custom_tol > 0.0) ? custom_tol : ((out_dtype == DataType::F32) ? 1e-4 : 3e-3);
        const double denom = std::sqrt(ref_sq);
        const double rel_l2 = (denom > 0.0) ? (std::sqrt(err_sq) / denom) : std::sqrt(err_sq);
        CHECK(rel_l2 <= tol);
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("indexer_score header constants match specification") {
        CHECK(kIndexNumHeads == 32u);
        CHECK(kIndexHeadDim == 128u);
        CHECK(kIndexerKFp4RowBytes == 68u);
        CHECK(kIndexCandidateBlockSize == 8u);
    }

    TEST_CASE("compute_indexer_num_blocks and compute_indexer_mask_words handle boundaries and overflow safely") {
        CHECK_THROWS_AS((void)compute_indexer_num_blocks(16u, 0u), std::invalid_argument);
        CHECK(compute_indexer_num_blocks(0u, 8u) == 0u);
        CHECK(compute_indexer_num_blocks(1u, 8u) == 1u);
        CHECK(compute_indexer_num_blocks(7u, 8u) == 1u);
        CHECK(compute_indexer_num_blocks(8u, 8u) == 1u);
        CHECK(compute_indexer_num_blocks(9u, 8u) == 2u);
        CHECK(compute_indexer_num_blocks(517u, 8u) == 65u);
        CHECK(compute_indexer_num_blocks(13u, 1u) == 13u);
        CHECK(
            compute_indexer_num_blocks(std::numeric_limits<std::size_t>::max(), 8u) ==
            (std::numeric_limits<std::size_t>::max() - 1u) / 8u + 1u);

        CHECK(compute_indexer_mask_words(0u) == 0u);
        CHECK(compute_indexer_mask_words(1u) == 1u);
        CHECK(compute_indexer_mask_words(31u) == 1u);
        CHECK(compute_indexer_mask_words(32u) == 1u);
        CHECK(compute_indexer_mask_words(33u) == 2u);
        CHECK(compute_indexer_mask_words(8192u) == 256u);
        CHECK(
            compute_indexer_mask_words(std::numeric_limits<std::size_t>::max()) ==
            (std::numeric_limits<std::size_t>::max() - 1u) / 32u + 1u);
    }

    TEST_CASE("compute_indexer_score_launch_config selects decode, prefill, NT loads, and fast block_max") {
        CHECK_THROWS_AS((void)compute_indexer_score_launch_config(1u, 64u, 0u, false), std::invalid_argument);

        // Empty shapes.
        CHECK(
            compute_indexer_score_launch_config(0u, 64u, 8u, false) ==
            IndexerScoreLaunchConfig{IndexerKernelKind::Empty, 0u, 0u, 0u, false, false});
        CHECK(
            compute_indexer_score_launch_config(4u, 0u, 8u, true) ==
            IndexerScoreLaunchConfig{IndexerKernelKind::Empty, 0u, 0u, 0u, false, false});

        // Decode M == 1 enables NT loads on k.
        CHECK(
            compute_indexer_score_launch_config(1u, 13u, 8u, false) ==
            IndexerScoreLaunchConfig{IndexerKernelKind::Decode, 1u, 1u, kIndexerDecodeThreads, true, false});
        CHECK(
            compute_indexer_score_launch_config(1u, 65u, 8u, true) ==
            IndexerScoreLaunchConfig{IndexerKernelKind::Decode, 2u, 1u, kIndexerDecodeThreads, true, true});
        CHECK(
            compute_indexer_score_launch_config(1u, 65u, 4u, true) ==
            IndexerScoreLaunchConfig{IndexerKernelKind::Decode, 2u, 1u, kIndexerDecodeThreads, true, false});

        // Decode M in [2, 8] disables NT loads on k.
        CHECK(
            compute_indexer_score_launch_config(2u, 64u, 8u, true) ==
            IndexerScoreLaunchConfig{IndexerKernelKind::Decode, 1u, 2u, kIndexerDecodeThreads, false, true});
        CHECK(
            compute_indexer_score_launch_config(8u, 129u, 8u, false) ==
            IndexerScoreLaunchConfig{IndexerKernelKind::Decode, 3u, 8u, kIndexerDecodeThreads, false, false});

        // Prefill M > 8 tiles rows by 8 and cols by 128, never uses NT loads.
        CHECK(
            compute_indexer_score_launch_config(9u, 128u, 8u, false) ==
            IndexerScoreLaunchConfig{IndexerKernelKind::Prefill, 1u, 2u, kIndexerPrefillThreads, false, false});
        CHECK(
            compute_indexer_score_launch_config(4096u, 131072u, 8u, true) == IndexerScoreLaunchConfig{
                                                                                 IndexerKernelKind::Prefill,
                                                                                 131072u / kIndexerPrefillColsPerCta,
                                                                                 4096u / kIndexerPrefillRowsPerCta,
                                                                                 kIndexerPrefillThreads,
                                                                                 false,
                                                                                 true});

        // Grid cap enforcement.
        const std::size_t huge_cols =
            static_cast<std::size_t>(kMaxIndexerGridX) * kIndexerDecodeColsPerCta + kIndexerDecodeColsPerCta;
        const std::size_t huge_rows =
            static_cast<std::size_t>(kMaxIndexerGridY) * kIndexerPrefillRowsPerCta + kIndexerPrefillRowsPerCta;
        const auto capped_decode = compute_indexer_score_launch_config(1u, huge_cols, 8u, false);
        CHECK(capped_decode.grid_x == kMaxIndexerGridX);
        CHECK(capped_decode.grid_y == 1u);

        const std::size_t huge_prefill_cols =
            static_cast<std::size_t>(kMaxIndexerGridX) * kIndexerPrefillColsPerCta + kIndexerPrefillColsPerCta;
        const auto capped_prefill = compute_indexer_score_launch_config(huge_rows, huge_prefill_cols, 8u, false);
        CHECK(capped_prefill.grid_x == kMaxIndexerGridX);
        CHECK(capped_prefill.grid_y == kMaxIndexerGridY);
    }

    TEST_CASE("validate_indexer_score_inputs accepts valid FP4 and BF16 configurations and edge shapes") {
        const int dev0 = 0;
        const int bq = 1;
        const int bw = 2;
        const int bk = 3;
        const int bo = 4;
        const int bpos = 5;
        const int bstart = 6;
        const int bmask = 7;
        const int bbmax = 8;

        const Shape q_shape{4u, 32u, 128u};
        const Shape w_shape{4u, 32u};
        const Shape k_fp4_shape{256u, 68u};
        const Shape k_bf16_shape{256u, 128u};
        const Shape out_shape{4u, 130u};
        const Shape vec_shape{4u};
        const Shape mask_shape{4u, 1u};  // ceil(130/8)=17 blocks -> ceil(17/32)=1 word
        const Shape bmax_shape{4u, 17u};

        const auto q = make_meta(q_shape, DataType::BF16, &dev0, &bq, 64u, 32768u);
        const auto w = make_meta(w_shape, DataType::F32, &dev0, &bw, 0u, 512u);
        const auto k_fp4 = make_meta(k_fp4_shape, DataType::U8, &dev0, &bk, 4u, std::size_t{256} * 68u);
        const auto out = make_meta(out_shape, DataType::BF16, &dev0, &bo, 2u, std::size_t{4} * 130u * 2u);
        const auto pos = make_meta(vec_shape, DataType::I32, &dev0, &bpos, 0u, 16u);
        const auto k_start = make_meta(vec_shape, DataType::I32, &dev0, &bstart, 0u, 16u);
        const auto mask = make_meta(mask_shape, DataType::U32, &dev0, &bmask, 0u, 16u);
        const auto bmax = make_meta(bmax_shape, DataType::F32, &dev0, &bbmax, 0u, std::size_t{4} * 17u * 4u);

        IndexerScoreOptionsMeta opts;
        opts.weight_scale = 1.0f / 64.0f;
        opts.compress_ratio = 2u;
        opts.block_size = 8u;
        opts.pos = &pos;
        opts.k_start = &k_start;
        opts.candidate_mask = &mask;
        opts.block_max_out = &bmax;

        const IndexerScoreSpec spec =
            validate_indexer_score_inputs(q, w, k_fp4, 130u, DataType::BF16, &out, opts, &dev0);
        CHECK(spec.rows == 4u);
        CHECK(spec.out_cols == 130u);
        CHECK(spec.k_total == 256u);
        CHECK(spec.num_blocks == 17u);
        CHECK(spec.mask_words == 1u);
        CHECK(spec.compress_ratio == 2u);
        CHECK(spec.block_size == 8u);
        CHECK(spec.key_kind == IndexerKeyKind::Fp4E8m0);
        CHECK(spec.weights_dtype == DataType::F32);
        CHECK(spec.out_dtype == DataType::BF16);
        CHECK(spec.use_pos);
        CHECK_FALSE(spec.use_k_len);
        CHECK(spec.use_k_start);
        CHECK(spec.use_candidate_mask);
        CHECK(spec.use_block_max_out);

        // BF16 k + BF16 weights + allocating overload (out == nullptr) + k_len.
        const auto w_bf16 = make_meta(w_shape, DataType::BF16, &dev0, &bw, 2u, 256u);
        const auto k_bf16 = make_meta(k_bf16_shape, DataType::BF16, &dev0, &bk, 2u, std::size_t{256} * 256u);
        IndexerScoreOptionsMeta opts2;
        opts2.k_len = &pos;
        const IndexerScoreSpec spec2 =
            validate_indexer_score_inputs(q, w_bf16, k_bf16, 64u, DataType::F32, nullptr, opts2, nullptr);
        CHECK(spec2.key_kind == IndexerKeyKind::Bf16);
        CHECK(spec2.weights_dtype == DataType::BF16);
        CHECK(spec2.out_dtype == DataType::F32);
        CHECK(spec2.out_cols == 64u);
        CHECK(spec2.use_k_len);

        // Edge shapes: M == 0, C == 0, T_total == 0 (k buffer has size 0).
        const Shape q_empty{0u, 32u, 128u};
        const Shape w_empty{0u, 32u};
        const Shape k_empty{0u, 68u};
        const Shape out_empty_c{4u, 0u};
        const auto q0 = make_meta(q_empty, DataType::BF16, &dev0, &bq, 0u, 0u);
        const auto w0 = make_meta(w_empty, DataType::F32, &dev0, &bw, 0u, 0u);
        const auto k0 = make_meta(k_empty, DataType::U8, &dev0, &bk, 0u, 0u);
        const auto out0 = make_meta(out_empty_c, DataType::F32, &dev0, &bo, 0u, 0u);
        CHECK(validate_indexer_score_inputs(q0, w0, k_fp4, 16u, DataType::F32, nullptr, {}, &dev0).rows == 0u);
        CHECK(validate_indexer_score_inputs(q, w, k_fp4, 0u, DataType::F32, &out0, {}, &dev0).out_cols == 0u);
        const auto spec_t0 = validate_indexer_score_inputs(q, w, k0, 16u, DataType::F32, nullptr, {}, &dev0);
        CHECK(spec_t0.k_total == 0u);
        CHECK(spec_t0.out_cols == 16u);
    }

    TEST_CASE("validate_indexer_score_inputs rejects invalid layouts, ranks, dims, dtypes, options, and aliasing") {
        const int dev0 = 0;
        const int dev1 = 1;
        const int bq = 1;
        const int bw = 2;
        const int bk = 3;
        const int bo = 4;
        const int bpos = 5;
        const int bklen = 6;
        const int bstart = 7;
        const int bmask = 8;
        const int bbmax = 9;

        const Shape q_shape{2u, 32u, 128u};
        const Shape w_shape{2u, 32u};
        const Shape k_shape{64u, 68u};
        const Shape out_shape{2u, 64u};
        const Shape vec_shape{2u};
        const Shape mask_shape{2u, 1u};
        const Shape bmax_shape{2u, 8u};

        const auto q = make_meta(q_shape, DataType::BF16, &dev0, &bq, 0u, 16384u);
        const auto w = make_meta(w_shape, DataType::F32, &dev0, &bw, 0u, 256u);
        const auto k = make_meta(k_shape, DataType::U8, &dev0, &bk, 0u, std::size_t{64} * 68u);
        const auto out = make_meta(out_shape, DataType::F32, &dev0, &bo, 0u, 512u);

        // Uninitialized / OpaquePacked.
        const auto q_uninit =
            make_meta(q_shape, DataType::BF16, &dev0, &bq, 0u, 16384u, StorageLayout::RowMajor, false);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(q_uninit, w, k, 64u, DataType::F32, &out, {}, &dev0),
            std::invalid_argument);
        const auto q_opaque = make_meta(q_shape, DataType::BF16, &dev0, &bq, 0u, 16384u, StorageLayout::OpaquePacked);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(q_opaque, w, k, 64u, DataType::F32, &out, {}, &dev0),
            std::invalid_argument);
        const auto k_opaque =
            make_meta(k_shape, DataType::U8, &dev0, &bk, 0u, std::size_t{64} * 68u, StorageLayout::OpaquePacked);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(q, w, k_opaque, 64u, DataType::F32, &out, {}, &dev0),
            std::invalid_argument);
        const auto out_opaque = make_meta(out_shape, DataType::F32, &dev0, &bo, 0u, 512u, StorageLayout::OpaquePacked);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out_opaque, {}, &dev0),
            std::invalid_argument);

        // Wrong ranks and head dims.
        const Shape q_bad_rank{2u, 4096u};
        const Shape q_bad_h{2u, 16u, 128u};
        const Shape q_bad_d{2u, 32u, 64u};
        const Shape w_bad_h{2u, 16u};
        const Shape w_bad_m{3u, 32u};
        const Shape k_bad_fp4{64u, 64u};
        const Shape k_bad_bf16{64u, 68u};
        const Shape out_bad_m{3u, 64u};
        const Shape out_bad_rank{128u};

        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(
                make_meta(q_bad_rank, DataType::BF16, &dev0, &bq), w, k, 64u, DataType::F32, &out, {}, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(
                make_meta(q_bad_h, DataType::BF16, &dev0, &bq), w, k, 64u, DataType::F32, &out, {}, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(
                make_meta(q_bad_d, DataType::BF16, &dev0, &bq), w, k, 64u, DataType::F32, &out, {}, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(
                q, make_meta(w_bad_h, DataType::F32, &dev0, &bw), k, 64u, DataType::F32, &out, {}, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(
                q, make_meta(w_bad_m, DataType::F32, &dev0, &bw), k, 64u, DataType::F32, &out, {}, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(
                q, w, make_meta(k_bad_fp4, DataType::U8, &dev0, &bk), 64u, DataType::F32, &out, {}, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(
                q, w, make_meta(k_bad_bf16, DataType::BF16, &dev0, &bk), 64u, DataType::F32, &out, {}, &dev0),
            std::invalid_argument);
        const auto out_bad_m_meta = make_meta(out_bad_m, DataType::F32, &dev0, &bo);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out_bad_m_meta, {}, &dev0),
            std::invalid_argument);
        const auto out_bad_rank_meta = make_meta(out_bad_rank, DataType::F32, &dev0, &bo);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out_bad_rank_meta, {}, &dev0),
            std::invalid_argument);

        // Unsupported dtypes & alignment.
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(
                make_meta(q_shape, DataType::F32, &dev0, &bq), w, k, 64u, DataType::F32, &out, {}, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(
                q, make_meta(w_shape, DataType::F16, &dev0, &bw), k, 64u, DataType::F32, &out, {}, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(
                q, w, make_meta(Shape{64u, 128u}, DataType::F16, &dev0, &bk), 64u, DataType::F32, &out, {}, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F16, nullptr, {}, &dev0),
            std::invalid_argument);
        const auto out_f16 = make_meta(out_shape, DataType::F16, &dev0, &bo);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F16, &out_f16, {}, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(
                q,
                w,
                make_meta(k_shape, DataType::U8, &dev0, &bk, 2u, std::size_t{64} * 68u),
                64u,
                DataType::F32,
                &out,
                {},
                &dev0),
            std::invalid_argument);

        // Device and stream mismatches.
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out, {}, &dev1), std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(
                q, make_meta(w_shape, DataType::F32, &dev1, &bw), k, 64u, DataType::F32, &out, {}, &dev0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(
                q, w, make_meta(k_shape, DataType::U8, &dev1, &bk), 64u, DataType::F32, &out, {}, &dev0),
            std::invalid_argument);
        const auto out_dev1 = make_meta(out_shape, DataType::F32, &dev1, &bo);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out_dev1, {}, &dev0),
            std::invalid_argument);

        // Scalar option checks.
        {
            IndexerScoreOptionsMeta bad;
            bad.compress_ratio = 0u;
            CHECK_THROWS_AS(
                (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out, bad, &dev0),
                std::invalid_argument);
        }
        {
            IndexerScoreOptionsMeta bad;
            bad.block_size = 0u;
            CHECK_THROWS_AS(
                (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out, bad, &dev0),
                std::invalid_argument);
        }
        for (const float bad_scale :
             {std::numeric_limits<float>::quiet_NaN(),
              std::numeric_limits<float>::infinity(),
              -std::numeric_limits<float>::infinity()}) {
            IndexerScoreOptionsMeta bad;
            bad.weight_scale = bad_scale;
            CHECK_THROWS_AS(
                (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out, bad, &dev0),
                std::invalid_argument);
        }

        // pos and k_len mutually exclusive; bad optional tensor shapes/dtypes.
        const auto pos = make_meta(vec_shape, DataType::I32, &dev0, &bpos, 0u, 8u);
        const auto k_len = make_meta(vec_shape, DataType::I32, &dev0, &bklen, 0u, 8u);
        const auto k_start = make_meta(vec_shape, DataType::I32, &dev0, &bstart, 0u, 8u);
        {
            IndexerScoreOptionsMeta bad;
            bad.pos = &pos;
            bad.k_len = &k_len;
            CHECK_THROWS_AS(
                (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out, bad, &dev0),
                std::invalid_argument);
        }
        {
            const auto pos_bad_dt = make_meta(vec_shape, DataType::U32, &dev0, &bpos, 0u, 8u);
            IndexerScoreOptionsMeta bad;
            bad.pos = &pos_bad_dt;
            CHECK_THROWS_AS(
                (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out, bad, &dev0),
                std::invalid_argument);
        }
        {
            const Shape bad_vec{3u};
            const auto k_start_bad = make_meta(bad_vec, DataType::I32, &dev0, &bstart, 0u, 12u);
            IndexerScoreOptionsMeta bad;
            bad.k_start = &k_start_bad;
            CHECK_THROWS_AS(
                (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out, bad, &dev0),
                std::invalid_argument);
        }
        {
            const Shape bad_mask_shape{2u, 2u};
            const auto bad_mask = make_meta(bad_mask_shape, DataType::U32, &dev0, &bmask, 0u, 16u);
            IndexerScoreOptionsMeta bad;
            bad.candidate_mask = &bad_mask;
            CHECK_THROWS_AS(
                (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out, bad, &dev0),
                std::invalid_argument);
        }
        {
            const auto bad_mask_dt = make_meta(mask_shape, DataType::I32, &dev0, &bmask, 0u, 8u);
            IndexerScoreOptionsMeta bad;
            bad.candidate_mask = &bad_mask_dt;
            CHECK_THROWS_AS(
                (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out, bad, &dev0),
                std::invalid_argument);
        }
        {
            const Shape bad_bmax_shape{2u, 7u};
            const auto bad_bmax = make_meta(bad_bmax_shape, DataType::F32, &dev0, &bbmax, 0u, 56u);
            IndexerScoreOptionsMeta bad;
            bad.block_max_out = &bad_bmax;
            CHECK_THROWS_AS(
                (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out, bad, &dev0),
                std::invalid_argument);
        }
        {
            const auto bad_bmax_dt = make_meta(bmax_shape, DataType::BF16, &dev0, &bbmax, 0u, 32u);
            IndexerScoreOptionsMeta bad;
            bad.block_max_out = &bad_bmax_dt;
            CHECK_THROWS_AS(
                (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out, bad, &dev0),
                std::invalid_argument);
        }

        // Aliasing checks: out vs inputs, block_max_out vs out and inputs.
        const auto out_alias_q = make_meta(out_shape, DataType::F32, &dev0, &bq, 128u, 512u);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out_alias_q, {}, &dev0),
            std::invalid_argument);
        const auto out_alias_k = make_meta(out_shape, DataType::F32, &dev0, &bk, 0u, 512u);
        CHECK_THROWS_AS(
            (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out_alias_k, {}, &dev0),
            std::invalid_argument);
        {
            const auto bmax_alias_out = make_meta(bmax_shape, DataType::F32, &dev0, &bo, 64u, 64u);
            IndexerScoreOptionsMeta bad;
            bad.block_max_out = &bmax_alias_out;
            CHECK_THROWS_AS(
                (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out, bad, &dev0),
                std::invalid_argument);
        }
        {
            const auto bmax_alias_w = make_meta(bmax_shape, DataType::F32, &dev0, &bw, 0u, 64u);
            IndexerScoreOptionsMeta bad;
            bad.block_max_out = &bmax_alias_w;
            CHECK_THROWS_AS(
                (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out, bad, &dev0),
                std::invalid_argument);
        }
        {
            const auto mask_meta = make_meta(mask_shape, DataType::U32, &dev0, &bmask, 0u, 8u);
            const auto out_alias_mask = make_meta(out_shape, DataType::F32, &dev0, &bmask, 0u, 512u);
            IndexerScoreOptionsMeta bad;
            bad.candidate_mask = &mask_meta;
            bad.k_start = &k_start;
            CHECK_THROWS_AS(
                (void)validate_indexer_score_inputs(q, w, k, 64u, DataType::F32, &out_alias_mask, bad, &dev0),
                std::invalid_argument);
        }
    }
}

TEST_SUITE("device") {
    TEST_CASE("decode FP4 and BF16 keys match fp64 reference across dtypes, scales, ratios, and C") {
        Device dev(0);

        struct DecodeCase {
            std::size_t rows;
            std::size_t k_total;
            std::size_t out_cols;
            bool fp4_k;
            DataType weights_dtype;
            DataType out_dtype;
            float weight_scale;
            std::size_t compress_ratio;
            bool use_pos;
            bool prealloc;
            std::uint32_t seed;
        };

        const std::vector<DecodeCase> cases = {
            // Non-symmetric small C=13 first to catch nibble/WMMA lane ordering bugs immediately.
            {1u, 16u, 13u, true, DataType::F32, DataType::F32, 1.0f, 1u, false, false, 101u},
            {1u, 16u, 13u, false, DataType::BF16, DataType::BF16, 1.0f / 64.0f, 1u, false, true, 102u},
            // C = 0 and C = 1 edge cases.
            {1u, 8u, 0u, true, DataType::F32, DataType::F32, 1.0f, 1u, false, false, 103u},
            {1u, 8u, 1u, true, DataType::BF16, DataType::F32, 1.0f / 64.0f, 2u, true, true, 104u},
            // C = 64, 517, 4096 with M = 1 (NT loads) and M = 7 (non-NT decode), compress_ratio 1 & 2.
            {1u, 64u, 64u, true, DataType::F32, DataType::BF16, 1.0f / 64.0f, 1u, true, false, 105u},
            {7u, 600u, 517u, true, DataType::F32, DataType::F32, 1.0f / 64.0f, 2u, true, true, 106u},
            {7u, 600u, 517u, false, DataType::BF16, DataType::F32, 1.0f, 1u, true, false, 107u},
            {1u, 4096u, 4096u, true, DataType::BF16, DataType::BF16, 1.0f / 64.0f, 1u, false, true, 108u},
            {1u, 4096u, 4096u, false, DataType::F32, DataType::F32, 1.0f, 1u, false, false, 109u},
        };

        for (const DecodeCase& c : cases) {
            const auto q_host = make_random_bf16(c.rows * kIndexNumHeads * kIndexHeadDim, c.seed);
            const auto w_f32_raw = make_random_bf16(c.rows * kIndexNumHeads, c.seed + 1u, 1.5f);
            std::vector<float> w_f32(w_f32_raw.size());
            std::vector<double> w_f64(w_f32_raw.size());
            for (std::size_t i = 0; i < w_f32_raw.size(); ++i) {
                w_f32[i] = bf16_to_f32_host(w_f32_raw[i]);
                w_f64[i] = static_cast<double>(w_f32[i]);
            }

            Tensor q_dev = Tensor::from_vector<std::uint16_t>(
                q_host, Shape{c.rows, kIndexNumHeads, kIndexHeadDim}, DataType::BF16, dev);
            Tensor w_dev =
                (c.weights_dtype == DataType::F32)
                    ? Tensor::from_vector<float>(w_f32, Shape{c.rows, kIndexNumHeads}, DataType::F32, dev)
                    : Tensor::from_vector<std::uint16_t>(w_f32_raw, Shape{c.rows, kIndexNumHeads}, DataType::BF16, dev);

            std::vector<std::uint8_t> k_fp4_host;
            std::vector<std::uint16_t> k_bf16_host;
            Tensor k_dev;
            if (c.fp4_k) {
                // Include wide UE8M0 exponent spread across groups to verify scale factoring outside WMMA.
                k_fp4_host = make_random_fp4_k(c.k_total, c.seed + 2u, 90u, 160u);
                k_dev = Tensor::from_vector<std::uint8_t>(
                    k_fp4_host, Shape{c.k_total, kIndexerKFp4RowBytes}, DataType::U8, dev);
            } else {
                k_bf16_host = make_random_bf16(c.k_total * kIndexHeadDim, c.seed + 2u);
                k_dev = Tensor::from_vector<std::uint16_t>(
                    k_bf16_host, Shape{c.k_total, kIndexHeadDim}, DataType::BF16, dev);
            }

            std::vector<std::int32_t> pos_host;
            Tensor pos_dev;
            IndexerScoreOptions opts;
            opts.weight_scale = c.weight_scale;
            opts.compress_ratio = c.compress_ratio;
            if (c.use_pos) {
                pos_host.resize(c.rows);
                for (std::size_t m = 0; m < c.rows; ++m) {
                    const std::size_t span = std::max<std::size_t>(1u, c.out_cols * c.compress_ratio);
                    pos_host[m] = static_cast<std::int32_t>((m * 73u + 19u) % span);
                }
                pos_dev = Tensor::from_vector<std::int32_t>(pos_host, Shape{c.rows}, DataType::I32, dev);
                opts.pos = &pos_dev;
            }

            Tensor out_dev;
            if (c.prealloc) {
                out_dev = amiom::create_device_tensor(Shape{c.rows, c.out_cols}, c.out_dtype, dev);
                indexer_score(q_dev, w_dev, k_dev, out_dev, opts);
            } else {
                out_dev = indexer_score(q_dev, w_dev, k_dev, c.out_cols, c.out_dtype, opts);
            }
            dev.compute_stream().synchronize();

            const RefResult ref = reference_indexer_score_fp64(
                q_host,
                w_f64,
                c.fp4_k ? &k_fp4_host : nullptr,
                c.fp4_k ? nullptr : &k_bf16_host,
                c.rows,
                c.k_total,
                c.out_cols,
                c.weight_scale,
                c.compress_ratio,
                opts.block_size,
                c.use_pos ? &pos_host : nullptr,
                nullptr,
                nullptr,
                nullptr);

            check_scores_against_ref(tensor_to_f32_host(out_dev), ref, c.out_dtype);
        }
    }

    TEST_CASE("decode T_total == 0 and reach == 0 emit all -inf with zero k loads") {
        Device dev(0);
        const std::size_t rows = 2u;
        const std::size_t out_cols = 23u;
        const auto q_host = make_random_bf16(rows * kIndexNumHeads * kIndexHeadDim, 201u);
        const std::vector<float> w_host(rows * kIndexNumHeads, 0.5f);
        Tensor q_dev =
            Tensor::from_vector<std::uint16_t>(q_host, Shape{rows, kIndexNumHeads, kIndexHeadDim}, DataType::BF16, dev);
        Tensor w_dev = Tensor::from_vector<float>(w_host, Shape{rows, kIndexNumHeads}, DataType::F32, dev);

        // T_total == 0 for both FP4 and BF16 k (buffer data pointer is nullptr).
        for (const bool fp4 : {true, false}) {
            Tensor k_empty = fp4 ? amiom::create_device_tensor(Shape{0u, kIndexerKFp4RowBytes}, DataType::U8, dev)
                                 : amiom::create_device_tensor(Shape{0u, kIndexHeadDim}, DataType::BF16, dev);
            for (const DataType out_dt : {DataType::F32, DataType::BF16}) {
                Tensor out_dev = indexer_score(q_dev, w_dev, k_empty, out_cols, out_dt);
                dev.compute_stream().synchronize();
                const auto actual = tensor_to_f32_host(out_dev);
                REQUIRE(actual.size() == rows * out_cols);
                for (float v : actual) {
                    CHECK(std::isinf(v));
                    CHECK(v < 0.0f);
                }
            }
        }

        // pos == 0 with compress_ratio == 2 => reach == 0.
        const auto k_fp4 = make_random_fp4_k(8u, 202u);
        Tensor k_dev = Tensor::from_vector<std::uint8_t>(k_fp4, Shape{8u, kIndexerKFp4RowBytes}, DataType::U8, dev);
        const std::vector<std::int32_t> pos_zero{0, -5};
        Tensor pos_dev = Tensor::from_vector<std::int32_t>(pos_zero, Shape{rows}, DataType::I32, dev);
        IndexerScoreOptions opts;
        opts.compress_ratio = 2u;
        opts.pos = &pos_dev;
        Tensor out_dev = indexer_score(q_dev, w_dev, k_dev, out_cols, DataType::F32, opts);
        dev.compute_stream().synchronize();
        for (float v : out_dev.to_vector<float>()) {
            CHECK(std::isinf(v));
            CHECK(v < 0.0f);
        }
    }

    TEST_CASE("bounds multi-session (k_start, pos) and (k_start, k_len) clamping") {
        Device dev(0);
        const std::size_t rows = 6u;
        const std::size_t k_total = 120u;
        const std::size_t out_cols = 85u;

        const auto q_host = make_random_bf16(rows * kIndexNumHeads * kIndexHeadDim, 301u);
        const auto w_raw = make_random_bf16(rows * kIndexNumHeads, 302u, 1.0f);
        std::vector<float> w_f32(w_raw.size());
        std::vector<double> w_f64(w_raw.size());
        for (std::size_t i = 0; i < w_raw.size(); ++i) {
            w_f32[i] = bf16_to_f32_host(w_raw[i]);
            w_f64[i] = static_cast<double>(w_f32[i]);
        }
        const auto k_fp4_host = make_random_fp4_k(k_total, 303u);

        Tensor q_dev =
            Tensor::from_vector<std::uint16_t>(q_host, Shape{rows, kIndexNumHeads, kIndexHeadDim}, DataType::BF16, dev);
        Tensor w_dev = Tensor::from_vector<float>(w_f32, Shape{rows, kIndexNumHeads}, DataType::F32, dev);
        Tensor k_dev =
            Tensor::from_vector<std::uint8_t>(k_fp4_host, Shape{k_total, kIndexerKFp4RowBytes}, DataType::U8, dev);

        // Include negative k_start, k_start == k_total, k_start near end (clamped by k_total - base), and normal rows.
        const std::vector<std::int32_t> k_start_host{0, 17, 100, -3, 120, 45};
        Tensor k_start_dev = Tensor::from_vector<std::int32_t>(k_start_host, Shape{rows}, DataType::I32, dev);

        // Case 1: (k_start, pos) with compress_ratio = 2.
        const std::vector<std::int32_t> pos_host{0, 51, 999, 40, 20, -1};
        Tensor pos_dev = Tensor::from_vector<std::int32_t>(pos_host, Shape{rows}, DataType::I32, dev);
        {
            IndexerScoreOptions opts;
            opts.weight_scale = 1.0f / 64.0f;
            opts.compress_ratio = 2u;
            opts.pos = &pos_dev;
            opts.k_start = &k_start_dev;
            Tensor out_dev = indexer_score(q_dev, w_dev, k_dev, out_cols, DataType::F32, opts);
            dev.compute_stream().synchronize();

            const RefResult ref = reference_indexer_score_fp64(
                q_host,
                w_f64,
                &k_fp4_host,
                nullptr,
                rows,
                k_total,
                out_cols,
                opts.weight_scale,
                opts.compress_ratio,
                opts.block_size,
                &pos_host,
                nullptr,
                &k_start_host,
                nullptr);
            check_scores_against_ref(tensor_to_f32_host(out_dev), ref, DataType::F32);
        }

        // Case 2: (k_start, k_len) including negative, zero, partial, and overflowing k_len.
        const std::vector<std::int32_t> k_len_host{33, -7, 50, 10, 10, 200};
        Tensor k_len_dev = Tensor::from_vector<std::int32_t>(k_len_host, Shape{rows}, DataType::I32, dev);
        {
            IndexerScoreOptions opts;
            opts.k_len = &k_len_dev;
            opts.k_start = &k_start_dev;
            Tensor out_dev = indexer_score(q_dev, w_dev, k_dev, out_cols, DataType::F32, opts);
            dev.compute_stream().synchronize();

            const RefResult ref = reference_indexer_score_fp64(
                q_host,
                w_f64,
                &k_fp4_host,
                nullptr,
                rows,
                k_total,
                out_cols,
                opts.weight_scale,
                opts.compress_ratio,
                opts.block_size,
                nullptr,
                &k_len_host,
                &k_start_host,
                nullptr);
            check_scores_against_ref(tensor_to_f32_host(out_dev), ref, DataType::F32);
        }
    }

    TEST_CASE("mask candidate_mask block skipping matches masked reference") {
        Device dev(0);
        for (const std::size_t rows : {std::size_t{1u}, std::size_t{5u}}) {
            for (const bool fp4 : {true, false}) {
                const std::size_t out_cols = 517u;
                const std::size_t k_total = 520u;
                const std::size_t num_blocks = compute_indexer_num_blocks(out_cols, kIndexCandidateBlockSize);
                const std::size_t mask_words = compute_indexer_mask_words(num_blocks);

                const auto q_host = make_random_bf16(rows * kIndexNumHeads * kIndexHeadDim, 401u + rows);
                const auto w_raw = make_random_bf16(rows * kIndexNumHeads, 402u + rows, 1.0f);
                std::vector<float> w_f32(w_raw.size());
                std::vector<double> w_f64(w_raw.size());
                for (std::size_t i = 0; i < w_raw.size(); ++i) {
                    w_f32[i] = bf16_to_f32_host(w_raw[i]);
                    w_f64[i] = static_cast<double>(w_f32[i]);
                }

                std::vector<std::uint8_t> k_fp4_host;
                std::vector<std::uint16_t> k_bf16_host;
                Tensor k_dev;
                if (fp4) {
                    k_fp4_host = make_random_fp4_k(k_total, 403u + rows);
                    k_dev = Tensor::from_vector<std::uint8_t>(
                        k_fp4_host, Shape{k_total, kIndexerKFp4RowBytes}, DataType::U8, dev);
                } else {
                    k_bf16_host = make_random_bf16(k_total * kIndexHeadDim, 403u + rows);
                    k_dev = Tensor::from_vector<std::uint16_t>(
                        k_bf16_host, Shape{k_total, kIndexHeadDim}, DataType::BF16, dev);
                }

                // Sparse mask with full-zero 16-col tiles, single-half tiles, and trailing partial block active.
                std::vector<std::uint32_t> mask_host(rows * mask_words, 0u);
                for (std::size_t m = 0; m < rows; ++m) {
                    for (std::size_t b = 0; b < num_blocks; ++b) {
                        if ((b % 7u == m % 3u) || b == num_blocks - 1u) {
                            mask_host[m * mask_words + (b >> 5)] |= (1u << (b & 31u));
                        }
                    }
                }

                Tensor q_dev = Tensor::from_vector<std::uint16_t>(
                    q_host, Shape{rows, kIndexNumHeads, kIndexHeadDim}, DataType::BF16, dev);
                Tensor w_dev = Tensor::from_vector<float>(w_f32, Shape{rows, kIndexNumHeads}, DataType::F32, dev);
                Tensor mask_dev =
                    Tensor::from_vector<std::uint32_t>(mask_host, Shape{rows, mask_words}, DataType::U32, dev);

                IndexerScoreOptions opts;
                opts.weight_scale = 1.0f / 64.0f;
                opts.candidate_mask = &mask_dev;
                Tensor out_dev = indexer_score(q_dev, w_dev, k_dev, out_cols, DataType::F32, opts);
                dev.compute_stream().synchronize();

                const RefResult ref = reference_indexer_score_fp64(
                    q_host,
                    w_f64,
                    fp4 ? &k_fp4_host : nullptr,
                    fp4 ? nullptr : &k_bf16_host,
                    rows,
                    k_total,
                    out_cols,
                    opts.weight_scale,
                    1u,
                    kIndexCandidateBlockSize,
                    nullptr,
                    nullptr,
                    nullptr,
                    &mask_host);
                check_scores_against_ref(tensor_to_f32_host(out_dev), ref, DataType::F32);
            }
        }
    }

    TEST_CASE("block_max_out matches per-block max for B=8 fast path and general B including all--inf blocks") {
        Device dev(0);

        auto verify_block_max = [&](std::size_t rows,
                                    std::size_t out_cols,
                                    std::size_t block_size,
                                    DataType out_dtype,
                                    bool negative_weights,
                                    bool empty_k) {
            const std::size_t k_total = empty_k ? 0u : (out_cols + 8u);
            const std::size_t num_blocks = compute_indexer_num_blocks(out_cols, block_size);
            const std::size_t mask_words = compute_indexer_mask_words(num_blocks);

            const auto q_host = make_random_bf16(rows * kIndexNumHeads * kIndexHeadDim, 501u + block_size);
            std::vector<float> w_f32(rows * kIndexNumHeads);
            std::vector<double> w_f64(rows * kIndexNumHeads);
            const auto w_raw = make_random_bf16(rows * kIndexNumHeads, 502u + block_size, 1.0f);
            for (std::size_t i = 0; i < w_raw.size(); ++i) {
                float v = bf16_to_f32_host(w_raw[i]);
                if (negative_weights) {
                    v = -std::abs(v) - 0.1f;
                }
                w_f32[i] = v;
                w_f64[i] = static_cast<double>(v);
            }

            std::vector<std::uint8_t> k_fp4_host;
            Tensor k_dev;
            if (empty_k) {
                k_dev = amiom::create_device_tensor(Shape{0u, kIndexerKFp4RowBytes}, DataType::U8, dev);
            } else {
                k_fp4_host = make_random_fp4_k(k_total, 503u + block_size);
                k_dev = Tensor::from_vector<std::uint8_t>(
                    k_fp4_host, Shape{k_total, kIndexerKFp4RowBytes}, DataType::U8, dev);
            }

            // Leave some blocks masked out to test all--inf blocks.
            std::vector<std::uint32_t> mask_host(rows * mask_words, 0u);
            for (std::size_t m = 0; m < rows; ++m) {
                for (std::size_t b = 0; b < num_blocks; ++b) {
                    if ((b % 3u) != 1u) {
                        mask_host[m * mask_words + (b >> 5)] |= (1u << (b & 31u));
                    }
                }
            }

            Tensor q_dev = Tensor::from_vector<std::uint16_t>(
                q_host, Shape{rows, kIndexNumHeads, kIndexHeadDim}, DataType::BF16, dev);
            Tensor w_dev = Tensor::from_vector<float>(w_f32, Shape{rows, kIndexNumHeads}, DataType::F32, dev);
            Tensor mask_dev =
                Tensor::from_vector<std::uint32_t>(mask_host, Shape{rows, mask_words}, DataType::U32, dev);
            Tensor bmax_dev = amiom::zeros(Shape{rows, num_blocks}, DataType::F32, dev);

            IndexerScoreOptions opts;
            opts.block_size = block_size;
            opts.candidate_mask = &mask_dev;
            opts.block_max_out = &bmax_dev;

            Tensor out_dev = indexer_score(q_dev, w_dev, k_dev, out_cols, out_dtype, opts);
            dev.compute_stream().synchronize();

            const RefResult ref = reference_indexer_score_fp64(
                q_host,
                w_f64,
                &k_fp4_host,
                nullptr,
                rows,
                k_total,
                out_cols,
                1.0f,
                1u,
                block_size,
                nullptr,
                nullptr,
                nullptr,
                &mask_host);

            check_scores_against_ref(tensor_to_f32_host(out_dev), ref, out_dtype);

            const auto bmax_actual = bmax_dev.to_vector<float>();
            REQUIRE(bmax_actual.size() == ref.block_max.size());
            double err_sq = 0.0;
            double ref_sq = 0.0;
            std::size_t active_blocks = 0u;
            for (std::size_t i = 0; i < bmax_actual.size(); ++i) {
                if (std::isinf(ref.block_max[i]) && ref.block_max[i] < 0.0) {
                    CHECK(std::isinf(bmax_actual[i]));
                    CHECK(bmax_actual[i] < 0.0f);
                } else {
                    ++active_blocks;
                    CHECK(std::isfinite(bmax_actual[i]));
                    const double diff = static_cast<double>(bmax_actual[i]) - ref.block_max[i];
                    err_sq += diff * diff;
                    ref_sq += ref.block_max[i] * ref.block_max[i];
                }
            }
            if (active_blocks > 0u) {
                const double denom = std::sqrt(ref_sq);
                const double rel_l2 = (denom > 0.0) ? (std::sqrt(err_sq) / denom) : std::sqrt(err_sq);
                // block_max_out is always F32 from score_f32 even when out is BF16.
                CHECK(rel_l2 <= 1e-4);
            }
        };

        // Fast B=8 path: partial C=13, larger C=517, BF16 out (bmax still F32), negative scores, and T_total=0.
        verify_block_max(1u, 13u, 8u, DataType::F32, false, false);
        verify_block_max(4u, 517u, 8u, DataType::BF16, true, false);
        verify_block_max(2u, 23u, 8u, DataType::F32, false, true);

        // General B!=8 atomic path: B=5 and B=13 with negative scores and T_total=0.
        verify_block_max(3u, 67u, 5u, DataType::F32, true, false);
        verify_block_max(1u, 100u, 13u, DataType::BF16, false, false);
        verify_block_max(2u, 23u, 5u, DataType::F32, false, true);
    }

    TEST_CASE("prefill FP4 and BF16 keys match fp64 reference across M={32, 37, 128}, mask, k_start, and block_max") {
        Device dev(0);

        struct PrefillCase {
            std::size_t rows;
            std::size_t k_total;
            std::size_t out_cols;
            bool fp4_k;
            DataType weights_dtype;
            DataType out_dtype;
            float weight_scale;
            std::size_t compress_ratio;
            std::size_t block_size;
            bool use_pos;
            bool varied_k_start;
            bool use_mask;
            bool use_block_max;
            std::uint32_t seed;
        };

        const std::vector<PrefillCase> cases = {
            // M = 32 shared-LDS FP4 + BF16 out + block_max B=8 + mask.
            {32u, 200u, 141u, true, DataType::F32, DataType::BF16, 1.0f / 64.0f, 2u, 8u, true, false, true, true, 601u},
            // M = 37 (non-multiple-of-8 tail CTA) shared-LDS BF16 k + F32 out + general B=5 block_max.
            {37u, 128u, 100u, false, DataType::BF16, DataType::F32, 1.0f, 1u, 5u, true, false, false, true, 602u},
            // M = 32 heterogeneous per-row k_start (exercises per-wave fallback inside prefill kernel).
            {32u, 180u, 73u, true, DataType::F32, DataType::F32, 1.0f / 64.0f, 1u, 8u, true, true, true, true, 603u},
            // M = 128 shared-LDS FP4 + F32 out + non-multiple-of-8 C=517.
            {128u,
             520u,
             517u,
             true,
             DataType::BF16,
             DataType::F32,
             1.0f / 64.0f,
             2u,
             8u,
             true,
             false,
             false,
             true,
             604u},
            // M = 16 with T_total == 0 (all -inf in out and block_max_out, zero k loads).
            {16u, 0u, 25u, true, DataType::F32, DataType::F32, 1.0f, 1u, 8u, false, false, false, true, 605u},
        };

        for (const PrefillCase& c : cases) {
            const auto q_host = make_random_bf16(c.rows * kIndexNumHeads * kIndexHeadDim, c.seed);
            const auto w_raw = make_random_bf16(c.rows * kIndexNumHeads, c.seed + 1u, 1.25f);
            std::vector<float> w_f32(w_raw.size());
            std::vector<double> w_f64(w_raw.size());
            for (std::size_t i = 0; i < w_raw.size(); ++i) {
                w_f32[i] = bf16_to_f32_host(w_raw[i]);
                w_f64[i] = static_cast<double>(w_f32[i]);
            }

            Tensor q_dev = Tensor::from_vector<std::uint16_t>(
                q_host, Shape{c.rows, kIndexNumHeads, kIndexHeadDim}, DataType::BF16, dev);
            Tensor w_dev =
                (c.weights_dtype == DataType::F32)
                    ? Tensor::from_vector<float>(w_f32, Shape{c.rows, kIndexNumHeads}, DataType::F32, dev)
                    : Tensor::from_vector<std::uint16_t>(w_raw, Shape{c.rows, kIndexNumHeads}, DataType::BF16, dev);

            std::vector<std::uint8_t> k_fp4_host;
            std::vector<std::uint16_t> k_bf16_host;
            Tensor k_dev;
            if (c.k_total == 0u) {
                k_dev = c.fp4_k ? amiom::create_device_tensor(Shape{0u, kIndexerKFp4RowBytes}, DataType::U8, dev)
                                : amiom::create_device_tensor(Shape{0u, kIndexHeadDim}, DataType::BF16, dev);
            } else if (c.fp4_k) {
                k_fp4_host = make_random_fp4_k(c.k_total, c.seed + 2u, 100u, 150u);
                k_dev = Tensor::from_vector<std::uint8_t>(
                    k_fp4_host, Shape{c.k_total, kIndexerKFp4RowBytes}, DataType::U8, dev);
            } else {
                k_bf16_host = make_random_bf16(c.k_total * kIndexHeadDim, c.seed + 2u);
                k_dev = Tensor::from_vector<std::uint16_t>(
                    k_bf16_host, Shape{c.k_total, kIndexHeadDim}, DataType::BF16, dev);
            }

            IndexerScoreOptions opts;
            opts.weight_scale = c.weight_scale;
            opts.compress_ratio = c.compress_ratio;
            opts.block_size = c.block_size;

            std::vector<std::int32_t> pos_host;
            Tensor pos_dev;
            if (c.use_pos) {
                pos_host.resize(c.rows);
                for (std::size_t m = 0; m < c.rows; ++m) {
                    const std::size_t span = std::max<std::size_t>(1u, c.out_cols * c.compress_ratio);
                    pos_host[m] = (m == 0u) ? 0 : static_cast<std::int32_t>((m * 29u + 7u) % span);
                }
                pos_dev = Tensor::from_vector<std::int32_t>(pos_host, Shape{c.rows}, DataType::I32, dev);
                opts.pos = &pos_dev;
            }

            std::vector<std::int32_t> k_start_host;
            Tensor k_start_dev;
            if (c.varied_k_start) {
                k_start_host.resize(c.rows);
                for (std::size_t m = 0; m < c.rows; ++m) {
                    k_start_host[m] = (m % 7u == 0u) ? -2 : static_cast<std::int32_t>((m * 11u) % (c.k_total + 10u));
                }
                k_start_dev = Tensor::from_vector<std::int32_t>(k_start_host, Shape{c.rows}, DataType::I32, dev);
                opts.k_start = &k_start_dev;
            }

            const std::size_t num_blocks = compute_indexer_num_blocks(c.out_cols, c.block_size);
            const std::size_t mask_words = compute_indexer_mask_words(num_blocks);
            std::vector<std::uint32_t> mask_host;
            Tensor mask_dev;
            if (c.use_mask) {
                mask_host.assign(c.rows * mask_words, 0u);
                for (std::size_t m = 0; m < c.rows; ++m) {
                    for (std::size_t b = 0; b < num_blocks; ++b) {
                        if (((b + m) % 4u) != 2u) {
                            mask_host[m * mask_words + (b >> 5)] |= (1u << (b & 31u));
                        }
                    }
                }
                mask_dev = Tensor::from_vector<std::uint32_t>(mask_host, Shape{c.rows, mask_words}, DataType::U32, dev);
                opts.candidate_mask = &mask_dev;
            }

            Tensor bmax_dev;
            if (c.use_block_max) {
                bmax_dev = amiom::zeros(Shape{c.rows, num_blocks}, DataType::F32, dev);
                opts.block_max_out = &bmax_dev;
            }

            Tensor out_dev = amiom::create_device_tensor(Shape{c.rows, c.out_cols}, c.out_dtype, dev);
            indexer_score(q_dev, w_dev, k_dev, out_dev, opts);
            dev.compute_stream().synchronize();

            const RefResult ref = reference_indexer_score_fp64(
                q_host,
                w_f64,
                c.fp4_k ? &k_fp4_host : nullptr,
                c.fp4_k ? nullptr : &k_bf16_host,
                c.rows,
                c.k_total,
                c.out_cols,
                c.weight_scale,
                c.compress_ratio,
                c.block_size,
                c.use_pos ? &pos_host : nullptr,
                nullptr,
                c.varied_k_start ? &k_start_host : nullptr,
                c.use_mask ? &mask_host : nullptr);

            check_scores_against_ref(tensor_to_f32_host(out_dev), ref, c.out_dtype);

            if (c.use_block_max) {
                const auto bmax_actual = bmax_dev.to_vector<float>();
                REQUIRE(bmax_actual.size() == ref.block_max.size());
                double err_sq = 0.0;
                double ref_sq = 0.0;
                std::size_t active_blocks = 0u;
                for (std::size_t i = 0; i < bmax_actual.size(); ++i) {
                    if (std::isinf(ref.block_max[i]) && ref.block_max[i] < 0.0) {
                        CHECK(std::isinf(bmax_actual[i]));
                        CHECK(bmax_actual[i] < 0.0f);
                    } else {
                        ++active_blocks;
                        const double diff = static_cast<double>(bmax_actual[i]) - ref.block_max[i];
                        err_sq += diff * diff;
                        ref_sq += ref.block_max[i] * ref.block_max[i];
                    }
                }
                if (active_blocks > 0u) {
                    const double denom = std::sqrt(ref_sq);
                    const double rel_l2 = (denom > 0.0) ? (std::sqrt(err_sq) / denom) : std::sqrt(err_sq);
                    CHECK(rel_l2 <= 1e-4);
                }
            }
        }
    }

    TEST_CASE("prefill M=4096 T=131072 FP4 BF16 has 0 B internal scratch and matches sampled fp64 rows") {
        Device dev(0);
        constexpr std::size_t kRows = 4096u;
        constexpr std::size_t kCols = 131072u;

        // Deterministic fast pattern generation (avoid slow RNG over 16M elements to keep test well under 10s).
        std::vector<std::uint16_t> q_host(kRows * kIndexNumHeads * kIndexHeadDim);
        for (std::size_t i = 0; i < q_host.size(); ++i) {
            const auto byte_val = static_cast<int>(((i * 2654435761u) >> 24) & 0xFFu);
            const float v = static_cast<float>(byte_val - 128) * (1.0f / 256.0f);
            q_host[i] = f32_to_bf16_host(v);
        }
        std::vector<float> w_host(kRows * kIndexNumHeads);
        for (std::size_t i = 0; i < w_host.size(); ++i) {
            const auto byte_val = static_cast<int>(((i * 2246822519u) >> 24) & 0xFFu);
            w_host[i] = static_cast<float>(byte_val - 128) * (1.0f / 128.0f);
        }
        std::vector<std::uint8_t> k_host(kCols * kIndexerKFp4RowBytes);
        for (std::size_t t = 0; t < kCols; ++t) {
            std::uint8_t* dst = k_host.data() + t * kIndexerKFp4RowBytes;
            std::uint32_t state = static_cast<std::uint32_t>(t * 747796405u + 2891336453u);
            for (std::size_t b = 0; b < 64u; ++b) {
                state = state * 1664525u + 1013904223u;
                dst[b] = static_cast<std::uint8_t>(state >> 24);
            }
            for (std::size_t g = 0; g < 4u; ++g) {
                dst[64u + g] = static_cast<std::uint8_t>(124u + ((t + g) & 7u));
            }
        }
        std::vector<std::int32_t> pos_host(kRows);
        for (std::size_t m = 0; m < kRows; ++m) {
            pos_host[m] = static_cast<std::int32_t>(kCols - kRows + m);
        }

        Tensor q_dev = Tensor::from_vector<std::uint16_t>(
            q_host, Shape{kRows, kIndexNumHeads, kIndexHeadDim}, DataType::BF16, dev);
        Tensor w_dev = Tensor::from_vector<float>(w_host, Shape{kRows, kIndexNumHeads}, DataType::F32, dev);
        Tensor k_dev = Tensor::from_vector<std::uint8_t>(k_host, Shape{kCols, kIndexerKFp4RowBytes}, DataType::U8, dev);
        Tensor pos_dev = Tensor::from_vector<std::int32_t>(pos_host, Shape{kRows}, DataType::I32, dev);
        Tensor out_dev = amiom::create_device_tensor(Shape{kRows, kCols}, DataType::BF16, dev);

        IndexerScoreOptions opts;
        opts.weight_scale = 1.0f / 64.0f;
        opts.pos = &pos_dev;

        const std::size_t bytes_before = dev.allocated_bytes();
        indexer_score(q_dev, w_dev, k_dev, out_dev, opts);
        dev.compute_stream().synchronize();
        const std::size_t bytes_after = dev.allocated_bytes();
        CHECK(bytes_after == bytes_before);

        // Verify 5 sampled rows (copying 1 row at a time via Tensor::view to stay fast) against fp64 reference.
        const std::array<std::size_t, 5> sample_rows = {0u, 1u, 137u, 2047u, 4095u};
        const std::array<std::size_t, 8> sample_cols = {0u, 7u, 15u, 1024u, 65535u, 126976u, 129024u, 131071u};
        for (const std::size_t m : sample_rows) {
            const Tensor row_view = out_dev.view(m * kCols * sizeof(std::uint16_t), Shape{1u, kCols}, DataType::BF16);
            const auto row_bf16 = row_view.to_vector<std::uint16_t>();
            REQUIRE(row_bf16.size() == kCols);

            const std::size_t reach = static_cast<std::size_t>(pos_host[m]) + 1u;
            // Check every inactive trailing column is exact -inf.
            for (std::size_t t = reach; t < kCols; ++t) {
                const float v = bf16_to_f32_host(row_bf16[t]);
                REQUIRE(std::isinf(v));
                REQUIRE(v < 0.0f);
            }
            // Check sampled columns across the full 131072 span against fp64 reference.
            double err_sq = 0.0;
            double ref_sq = 0.0;
            for (const std::size_t t : sample_cols) {
                const float actual_v = bf16_to_f32_host(row_bf16[t]);
                if (t >= reach) {
                    CHECK(std::isinf(actual_v));
                    CHECK(actual_v < 0.0f);
                    continue;
                }
                const std::uint8_t* k_row = k_host.data() + t * kIndexerKFp4RowBytes;
                std::array<double, kIndexHeadDim> k_deq{};
                for (std::size_t g = 0; g < 4u; ++g) {
                    const double sc = ue8m0_to_f64(k_row[64u + g]);
                    for (std::size_t j = 0; j < 16u; ++j) {
                        const std::uint8_t p = k_row[g * 16u + j];
                        k_deq[g * 32u + 2u * j] = e2m1_nibble_to_f64(static_cast<std::uint8_t>(p & 0x0Fu)) * sc;
                        k_deq[g * 32u + 2u * j + 1u] = e2m1_nibble_to_f64(static_cast<std::uint8_t>(p >> 4)) * sc;
                    }
                }
                double score = 0.0;
                for (std::size_t h = 0; h < kIndexNumHeads; ++h) {
                    double dot = 0.0;
                    const std::size_t q_off = (m * kIndexNumHeads + h) * kIndexHeadDim;
                    for (std::size_t d = 0; d < kIndexHeadDim; ++d) {
                        dot += static_cast<double>(bf16_to_f32_host(q_host[q_off + d])) * k_deq[d];
                    }
                    score +=
                        (static_cast<double>(w_host[m * kIndexNumHeads + h]) * static_cast<double>(opts.weight_scale)) *
                        std::max(0.0, dot);
                }
                const double diff = static_cast<double>(actual_v) - score;
                err_sq += diff * diff;
                ref_sq += score * score;
            }
            const double denom = std::sqrt(ref_sq);
            const double rel_l2 = (denom > 0.0) ? (std::sqrt(err_sq) / denom) : std::sqrt(err_sq);
            CHECK(rel_l2 <= 3e-3);
        }
    }

    TEST_CASE("view aligned non-zero-offset Tensor::view() operands preserve sentinel guard regions") {
        Device dev(0);

        auto run_view_check = [&](std::size_t rows, bool fp4_k) {
            constexpr std::uint8_t kSentinel = 0xA5u;
            const std::size_t k_total = 48u;
            const std::size_t out_cols = 37u;
            const std::size_t num_blocks = compute_indexer_num_blocks(out_cols, kIndexCandidateBlockSize);
            const std::size_t mask_words = compute_indexer_mask_words(num_blocks);

            const auto q_host = make_random_bf16(rows * kIndexNumHeads * kIndexHeadDim, 701u + rows);
            const auto w_raw = make_random_bf16(rows * kIndexNumHeads, 702u + rows, 1.0f);
            std::vector<float> w_f32(w_raw.size());
            std::vector<double> w_f64(w_raw.size());
            for (std::size_t i = 0; i < w_raw.size(); ++i) {
                w_f32[i] = bf16_to_f32_host(w_raw[i]);
                w_f64[i] = static_cast<double>(w_f32[i]);
            }
            std::vector<std::uint8_t> k_fp4_host;
            std::vector<std::uint16_t> k_bf16_host;
            if (fp4_k) {
                k_fp4_host = make_random_fp4_k(k_total, 703u + rows);
            } else {
                k_bf16_host = make_random_bf16(k_total * kIndexHeadDim, 703u + rows);
            }
            std::vector<std::int32_t> pos_host(rows, 30);
            std::vector<std::uint32_t> mask_host(rows * mask_words, 0xFFFFFFFFu);

            auto make_guarded_view = [&](std::size_t guard_pre,
                                         std::size_t guard_post,
                                         const void* payload,
                                         std::size_t payload_bytes,
                                         const Shape& shape,
                                         DataType dtype) -> std::pair<Tensor, Tensor> {
                std::vector<std::uint8_t> raw(guard_pre + payload_bytes + guard_post, kSentinel);
                if (payload != nullptr && payload_bytes > 0u) {
                    std::copy_n(static_cast<const std::uint8_t*>(payload), payload_bytes, raw.data() + guard_pre);
                }
                Tensor backing = Tensor::from_vector<std::uint8_t>(raw, Shape{raw.size()}, DataType::U8, dev);
                Tensor view = backing.view(guard_pre, shape, dtype);
                return {std::move(backing), std::move(view)};
            };

            // Use 2-byte-only-aligned offset (6 B) for BF16 q and BF16 k to verify unaligned-to-4 BF16 view path!
            auto [q_buf, q_view] = make_guarded_view(
                6u,
                18u,
                q_host.data(),
                q_host.size() * sizeof(std::uint16_t),
                Shape{rows, kIndexNumHeads, kIndexHeadDim},
                DataType::BF16);
            auto [w_buf, w_view] = make_guarded_view(
                12u, 16u, w_f32.data(), w_f32.size() * sizeof(float), Shape{rows, kIndexNumHeads}, DataType::F32);
            auto [k_buf, k_view] = fp4_k ? make_guarded_view(
                                               12u,
                                               20u,
                                               k_fp4_host.data(),
                                               k_fp4_host.size(),
                                               Shape{k_total, kIndexerKFp4RowBytes},
                                               DataType::U8)
                                         : make_guarded_view(
                                               6u,
                                               22u,
                                               k_bf16_host.data(),
                                               k_bf16_host.size() * sizeof(std::uint16_t),
                                               Shape{k_total, kIndexHeadDim},
                                               DataType::BF16);
            auto [pos_buf, pos_view] = make_guarded_view(
                8u, 12u, pos_host.data(), pos_host.size() * sizeof(std::int32_t), Shape{rows}, DataType::I32);
            auto [mask_buf, mask_view] = make_guarded_view(
                16u,
                16u,
                mask_host.data(),
                mask_host.size() * sizeof(std::uint32_t),
                Shape{rows, mask_words},
                DataType::U32);
            auto [out_buf, out_view] = make_guarded_view(
                20u, 24u, nullptr, rows * out_cols * sizeof(float), Shape{rows, out_cols}, DataType::F32);
            auto [bmax_buf, bmax_view] = make_guarded_view(
                16u, 20u, nullptr, rows * num_blocks * sizeof(float), Shape{rows, num_blocks}, DataType::F32);

            IndexerScoreOptions opts;
            opts.pos = &pos_view;
            opts.candidate_mask = &mask_view;
            opts.block_max_out = &bmax_view;

            indexer_score(q_view, w_view, k_view, out_view, opts);
            dev.compute_stream().synchronize();

            const RefResult ref = reference_indexer_score_fp64(
                q_host,
                w_f64,
                fp4_k ? &k_fp4_host : nullptr,
                fp4_k ? nullptr : &k_bf16_host,
                rows,
                k_total,
                out_cols,
                1.0f,
                1u,
                kIndexCandidateBlockSize,
                &pos_host,
                nullptr,
                nullptr,
                &mask_host);
            check_scores_against_ref(out_view.to_vector<float>(), ref, DataType::F32);

            auto check_guards = [&](const Tensor& backing, std::size_t pre, std::size_t payload_bytes) {
                const auto raw = backing.to_vector<std::uint8_t>();
                for (std::size_t i = 0; i < pre; ++i) {
                    CHECK(raw[i] == kSentinel);
                }
                for (std::size_t i = pre + payload_bytes; i < raw.size(); ++i) {
                    CHECK(raw[i] == kSentinel);
                }
            };
            check_guards(out_buf, 20u, rows * out_cols * sizeof(float));
            check_guards(bmax_buf, 16u, rows * num_blocks * sizeof(float));
            check_guards(q_buf, 6u, q_host.size() * sizeof(std::uint16_t));
            check_guards(
                k_buf, fp4_k ? 12u : 6u, fp4_k ? k_fp4_host.size() : k_bf16_host.size() * sizeof(std::uint16_t));
        };

        run_view_check(3u, true);
        run_view_check(3u, false);
        run_view_check(17u, true);
        run_view_check(17u, false);
    }

    TEST_CASE("graph zero-alloc Graph capture and repeated replay with in-place mutation and poisoned pad rows") {
        Device dev(0);

        auto run_graph_check = [&](std::size_t live_rows) {
            constexpr std::size_t kPadRows = 2u;
            const std::size_t total_rows = live_rows + kPadRows;
            const std::size_t k_total = 64u;
            const std::size_t out_cols = 45u;
            const std::size_t num_blocks = compute_indexer_num_blocks(out_cols, kIndexCandidateBlockSize);
            constexpr float kPoison = 12345.5f;

            // Backing tensors with extra poisoned trailing pad rows outside the captured views.
            Tensor q_full =
                amiom::create_device_tensor(Shape{total_rows, kIndexNumHeads, kIndexHeadDim}, DataType::BF16, dev);
            Tensor w_full = amiom::create_device_tensor(Shape{total_rows, kIndexNumHeads}, DataType::F32, dev);
            Tensor k_dev = amiom::create_device_tensor(Shape{k_total, kIndexerKFp4RowBytes}, DataType::U8, dev);
            Tensor pos_full = amiom::create_device_tensor(Shape{total_rows}, DataType::I32, dev);
            Tensor out_full = Tensor::from_vector<float>(
                std::vector<float>(total_rows * out_cols, kPoison), Shape{total_rows, out_cols}, DataType::F32, dev);
            Tensor bmax_full = Tensor::from_vector<float>(
                std::vector<float>(total_rows * num_blocks, kPoison),
                Shape{total_rows, num_blocks},
                DataType::F32,
                dev);

            Tensor q_view = q_full.view(0u, Shape{live_rows, kIndexNumHeads, kIndexHeadDim}, DataType::BF16);
            Tensor w_view = w_full.view(0u, Shape{live_rows, kIndexNumHeads}, DataType::F32);
            Tensor pos_view = pos_full.view(0u, Shape{live_rows}, DataType::I32);
            Tensor out_view = out_full.view(0u, Shape{live_rows, out_cols}, DataType::F32);
            Tensor bmax_view = bmax_full.view(0u, Shape{live_rows, num_blocks}, DataType::F32);

            IndexerScoreOptions opts;
            opts.weight_scale = 1.0f / 64.0f;
            opts.pos = &pos_view;
            opts.block_max_out = &bmax_view;

            Stream& stream = dev.compute_stream();
            Graph graph(dev);
            const std::size_t bytes_before = dev.allocated_bytes();
            graph.begin_capture(stream);
            indexer_score(q_view, w_view, k_dev, out_view, opts, &stream);
            graph.end_capture(stream);
            CHECK(dev.allocated_bytes() == bytes_before);

            for (int iter = 0; iter < 3; ++iter) {
                const std::uint32_t seed = 800u + static_cast<std::uint32_t>(live_rows * 10u + iter);
                const auto q_host = make_random_bf16(live_rows * kIndexNumHeads * kIndexHeadDim, seed);
                const auto w_raw = make_random_bf16(live_rows * kIndexNumHeads, seed + 1u, 1.0f);
                std::vector<float> w_f32(w_raw.size());
                std::vector<double> w_f64(w_raw.size());
                for (std::size_t i = 0; i < w_raw.size(); ++i) {
                    w_f32[i] = bf16_to_f32_host(w_raw[i]);
                    w_f64[i] = static_cast<double>(w_f32[i]);
                }
                const auto k_host = make_random_fp4_k(k_total, seed + 2u);
                std::vector<std::int32_t> pos_host(live_rows);
                for (std::size_t m = 0; m < live_rows; ++m) {
                    pos_host[m] =
                        static_cast<std::int32_t>((m * 7u + static_cast<std::size_t>(iter) * 11u + 5u) % out_cols);
                }

                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint16_t>{q_host}), q_view);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{w_f32}), w_view);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::uint8_t>{k_host}), k_dev);
                amiom::copy_to_device(stream, std::as_bytes(std::span<const std::int32_t>{pos_host}), pos_view);

                graph.replay(stream);
                stream.synchronize();
                CHECK(dev.allocated_bytes() == bytes_before);

                const RefResult ref = reference_indexer_score_fp64(
                    q_host,
                    w_f64,
                    &k_host,
                    nullptr,
                    live_rows,
                    k_total,
                    out_cols,
                    opts.weight_scale,
                    1u,
                    kIndexCandidateBlockSize,
                    &pos_host,
                    nullptr,
                    nullptr,
                    nullptr);

                const auto out_all = out_full.to_vector<float>();
                const std::vector<float> out_live(
                    out_all.begin(), out_all.begin() + static_cast<std::ptrdiff_t>(live_rows * out_cols));
                check_scores_against_ref(out_live, ref, DataType::F32);
                for (std::size_t i = live_rows * out_cols; i < out_all.size(); ++i) {
                    CHECK(out_all[i] == kPoison);
                }

                const auto bmax_all = bmax_full.to_vector<float>();
                for (std::size_t i = live_rows * num_blocks; i < bmax_all.size(); ++i) {
                    CHECK(bmax_all[i] == kPoison);
                }
            }
        };

        // Decode (M=1) and Prefill (M=16) Graph capture/replay.
        run_graph_check(1u);
        run_graph_check(16u);
    }
}
