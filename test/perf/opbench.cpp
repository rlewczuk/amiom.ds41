// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "amiom/amiom.hpp"
#include "amiom/bf16.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/event.hpp"
#include "amiom/graph.hpp"
#include "amiom/ops/add.hpp"
#include "amiom/ops/indexer_score.hpp"
#include "amiom/ops/linear.hpp"
#include "amiom/ops/matmul.hpp"
#include "amiom/ops/mhc.hpp"
#include "amiom/ops/moe_ggml_quants.hpp"
#include "amiom/ops/moe_mxfp4.hpp"
#include "amiom/ops/rmsnorm.hpp"
#include "amiom/ops/rope.hpp"
#include "amiom/ops/rounding.hpp"
#include "amiom/ops/silu_glu.hpp"
#include "amiom/ops/sparse_attn.hpp"
#include "amiom/ops/topk.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "opbench_cli.hpp"

namespace {

constexpr int kWarmupCalls = 2;
constexpr int kReplays = 6;

struct Case {
    std::function<void()> run;
};

struct Bench {
    std::string name;
    int reps = 1;
    double bytes = 0.0;
    double flops = 0.0;
    std::function<Case(amiom::Device&)> make;
};

using Table = std::vector<Bench>;

struct DTypeSpec {
    amiom::DataType dtype;
    const char* tag;
};

constexpr DTypeSpec kDTypes[] = {
    {amiom::DataType::F32, "f32"},
    {amiom::DataType::BF16, "bf16"},
    {amiom::DataType::F16, "f16"},
};

void add_add_benches(Table& out) {
    struct SizeSpec {
        std::size_t numel;
        const char* tag;
        int reps;
    };
    constexpr SizeSpec kSizes[] = {
        {std::size_t{1} << 20, "1m", 50},
        {std::size_t{16} << 20, "16m", 20},
    };

    for (const DTypeSpec& dt : kDTypes) {
        const std::size_t elem_bytes = amiom::dtype_info(dt.dtype).block_bytes;
        for (const SizeSpec& sz : kSizes) {
            const double bytes = 3.0 * static_cast<double>(sz.numel) * static_cast<double>(elem_bytes);
            out.push_back(
                Bench{
                    .name = std::string("add/") + dt.tag + "-" + sz.tag,
                    .reps = sz.reps,
                    .bytes = bytes,
                    .flops = 0.0,
                    .make =
                        [dtype = dt.dtype, numel = sz.numel](amiom::Device& dev) {
                            const amiom::Shape shape{numel};
                            amiom::Tensor a = amiom::zeros(shape, dtype, dev);
                            amiom::Tensor b = amiom::zeros(shape, dtype, dev);
                            amiom::Tensor c = amiom::zeros(shape, dtype, dev);
                            return Case{
                                .run = [a, b, c, &dev]() mutable { amiom::ops::add(a, b, c, &dev.compute_stream()); },
                            };
                        },
                });
        }
    }
}

void add_matmul_benches(Table& out) {
    struct ShapeSpec {
        std::size_t m;
        std::size_t k;
        std::size_t n;
        const char* tag;
        int reps;
    };
    constexpr ShapeSpec kShapes[] = {
        {32, 1024, 1024, "32x1024x1024", 10},
        {512, 512, 512, "512x512x512", 5},
    };

    for (const DTypeSpec& dt : kDTypes) {
        for (const ShapeSpec& s : kShapes) {
            const double flops = 2.0 * static_cast<double>(s.m) * static_cast<double>(s.n) * static_cast<double>(s.k);
            out.push_back(
                Bench{
                    .name = std::string("matmul/") + dt.tag + "-" + s.tag,
                    .reps = s.reps,
                    .bytes = 0.0,
                    .flops = flops,
                    .make =
                        [dtype = dt.dtype, m = s.m, k = s.k, n = s.n](amiom::Device& dev) {
                            amiom::Tensor a = amiom::zeros(amiom::Shape{m, k}, dtype, dev);
                            amiom::Tensor b = amiom::zeros(amiom::Shape{k, n}, dtype, dev);
                            amiom::Tensor c = amiom::zeros(amiom::Shape{m, n}, dtype, dev);
                            return Case{
                                .run =
                                    [a, b, c, &dev]() mutable { amiom::ops::matmul(a, b, c, &dev.compute_stream()); },
                            };
                        },
                });
        }
    }
}

void add_linear_benches(Table& out) {
    struct LinearShape {
        std::size_t m;
        std::size_t n;
        std::size_t k;
        const char* tag;
        int reps;
    };
    constexpr LinearShape kPrefillShapes[] = {
        {512, 5120, 5120, "512x5120x5120", 10},
        {2048, 2304, 5120, "2048x2304x5120", 10},
        {2048, 5120, 8192, "2048x5120x8192", 2},
    };
    constexpr LinearShape kDecodeShapes[] = {
        {1, 5120, 5120, "1x5120x5120", 50},
        {1, 5120, 8192, "1x5120x8192", 50},
        {1, 2304, 5120, "1x2304x5120", 50},
    };

    for (const LinearShape& s : kPrefillShapes) {
        const double flops = 2.0 * static_cast<double>(s.m) * static_cast<double>(s.n) * static_cast<double>(s.k);
        out.push_back(
            Bench{
                .name = std::string("linear/bf16-") + s.tag,
                .reps = s.reps,
                .bytes = 0.0,
                .flops = flops,
                .make =
                    [m = s.m, n = s.n, k = s.k](amiom::Device& dev) {
                        amiom::Tensor a = amiom::zeros(amiom::Shape{m, k}, amiom::DataType::BF16, dev);
                        amiom::Tensor w = amiom::zeros(amiom::Shape{n, k}, amiom::DataType::BF16, dev);
                        amiom::Tensor c = amiom::zeros(amiom::Shape{m, n}, amiom::DataType::BF16, dev);
                        const std::size_t ws_bytes = amiom::ops::linear_workspace_bytes(m, n, k, amiom::DataType::BF16);
                        amiom::Tensor ws = amiom::create_device_tensor(
                            amiom::Shape{ws_bytes > 0u ? ws_bytes : 64u}, amiom::DataType::U8, dev);
                        return Case{
                            .run =
                                [a, w, c, ws, ws_bytes, &dev]() mutable {
                                    amiom::ops::linear(a, w, c, &dev.compute_stream(), ws_bytes > 0u ? &ws : nullptr);
                                },
                        };
                    },
            });
    }

    for (const LinearShape& s : kDecodeShapes) {
        const double bytes = 2.0 * static_cast<double>(s.m * s.k + s.n * s.k + s.m * s.n);
        out.push_back(
            Bench{
                .name = std::string("linear/bf16-") + s.tag,
                .reps = s.reps,
                .bytes = bytes,
                .flops = 0.0,
                .make =
                    [m = s.m, n = s.n, k = s.k](amiom::Device& dev) {
                        amiom::Tensor a = amiom::zeros(amiom::Shape{m, k}, amiom::DataType::BF16, dev);
                        amiom::Tensor w = amiom::zeros(amiom::Shape{n, k}, amiom::DataType::BF16, dev);
                        amiom::Tensor c = amiom::zeros(amiom::Shape{m, n}, amiom::DataType::BF16, dev);
                        return Case{
                            .run =
                                [a, w, c, &dev]() mutable {
                                    amiom::ops::linear(a, w, c, &dev.compute_stream(), nullptr);
                                },
                        };
                    },
            });
    }

    for (const LinearShape& s : kPrefillShapes) {
        const double flops = 2.0 * static_cast<double>(s.m) * static_cast<double>(s.n) * static_cast<double>(s.k);
        out.push_back(
            Bench{
                .name = std::string("linear/fp8-") + s.tag,
                .reps = s.reps,
                .bytes = 0.0,
                .flops = flops,
                .make =
                    [m = s.m, n = s.n, k = s.k](amiom::Device& dev) {
                        const std::size_t kb = k / 32u;
                        const std::size_t nb = (n + 31u) / 32u;
                        amiom::Tensor a = amiom::zeros(amiom::Shape{m, k}, amiom::DataType::F8_E4M3, dev);
                        amiom::Tensor as = amiom::zeros(amiom::Shape{m, kb}, amiom::DataType::U8, dev);
                        amiom::Tensor w = amiom::zeros(amiom::Shape{n, k}, amiom::DataType::F8_E4M3, dev);
                        amiom::Tensor ws = amiom::zeros(amiom::Shape{nb, kb}, amiom::DataType::U8, dev);
                        amiom::Tensor c = amiom::zeros(amiom::Shape{m, n}, amiom::DataType::BF16, dev);
                        return Case{
                            .run =
                                [a, as, w, ws, c, &dev]() mutable {
                                    amiom::ops::linear_fp8(a, as, w, ws, c, &dev.compute_stream());
                                },
                        };
                    },
            });
    }

    for (const LinearShape& s : kDecodeShapes) {
        const std::size_t kb = s.k / 32u;
        const std::size_t nb = (s.n + 31u) / 32u;
        const double bytes = static_cast<double>(s.m * s.k + s.m * kb + s.n * s.k + nb * kb + 2u * s.m * s.n);
        out.push_back(
            Bench{
                .name = std::string("linear/fp8-") + s.tag,
                .reps = s.reps,
                .bytes = bytes,
                .flops = 0.0,
                .make =
                    [m = s.m, n = s.n, k = s.k](amiom::Device& dev) {
                        const std::size_t kb_i = k / 32u;
                        const std::size_t nb_i = (n + 31u) / 32u;
                        amiom::Tensor a = amiom::zeros(amiom::Shape{m, k}, amiom::DataType::F8_E4M3, dev);
                        amiom::Tensor as = amiom::zeros(amiom::Shape{m, kb_i}, amiom::DataType::U8, dev);
                        amiom::Tensor w = amiom::zeros(amiom::Shape{n, k}, amiom::DataType::F8_E4M3, dev);
                        amiom::Tensor ws = amiom::zeros(amiom::Shape{nb_i, kb_i}, amiom::DataType::U8, dev);
                        amiom::Tensor c = amiom::zeros(amiom::Shape{m, n}, amiom::DataType::BF16, dev);
                        return Case{
                            .run =
                                [a, as, w, ws, c, &dev]() mutable {
                                    amiom::ops::linear_fp8(a, as, w, ws, c, &dev.compute_stream());
                                },
                        };
                    },
            });
    }
}

void add_mhc_benches(Table& out) {
    constexpr std::size_t kDim = 5120u;
    constexpr std::size_t kFlatK = amiom::ops::kHcMult * kDim;
    constexpr std::size_t kMixDim = amiom::ops::kHcMixDim;
    constexpr std::size_t kMult = amiom::ops::kHcMult;

    struct RowsSpec {
        std::size_t rows;
        const char* tag;
        int reps;
    };

    // hc_mixes: decode (R=1, NT fn loads) and prefill (R=128, LDS staged).
    constexpr RowsSpec kMixesCases[] = {
        {1u, "r1-d5120", 50},
        {128u, "r128-d5120", 20},
    };
    for (const RowsSpec& c : kMixesCases) {
        const double bytes = 4.0 * static_cast<double>(c.rows * kFlatK + kMixDim * kFlatK + c.rows * kMixDim);
        out.push_back(
            Bench{
                .name = std::string("mhc/mixes-") + c.tag,
                .reps = c.reps,
                .bytes = bytes,
                .flops = 0.0,
                .make =
                    [rows = c.rows](amiom::Device& dev) {
                        amiom::Tensor streams =
                            amiom::zeros(amiom::Shape{rows, kMult, kDim}, amiom::DataType::F32, dev);
                        amiom::Tensor fn = amiom::zeros(amiom::Shape{kMixDim, kFlatK}, amiom::DataType::F32, dev);
                        amiom::Tensor mixes = amiom::zeros(amiom::Shape{rows, kMixDim}, amiom::DataType::F32, dev);
                        return Case{
                            .run =
                                [streams, fn, mixes, &dev]() mutable {
                                    amiom::ops::hc_mixes(
                                        streams, fn, mixes, amiom::ops::kHcDefaultNormEps, &dev.compute_stream());
                                },
                        };
                    },
            });
    }

    // hc_split_sinkhorn: decode (R=1) and prefill (R=1024).
    constexpr RowsSpec kSinkhornCases[] = {
        {1u, "r1", 100},
        {1024u, "r1024", 50},
    };
    for (const RowsSpec& c : kSinkhornCases) {
        const double bytes =
            4.0 * static_cast<double>(c.rows * (kMixDim + kMult + kMult + kMult * kMult) + 3u + kMixDim);
        out.push_back(
            Bench{
                .name = std::string("mhc/sinkhorn-") + c.tag,
                .reps = c.reps,
                .bytes = bytes,
                .flops = 0.0,
                .make =
                    [rows = c.rows](amiom::Device& dev) {
                        amiom::Tensor mixes = amiom::zeros(amiom::Shape{rows, kMixDim}, amiom::DataType::F32, dev);
                        amiom::Tensor scale = amiom::zeros(amiom::Shape{3u}, amiom::DataType::F32, dev);
                        amiom::Tensor base = amiom::zeros(amiom::Shape{kMixDim}, amiom::DataType::F32, dev);
                        amiom::Tensor pre = amiom::zeros(amiom::Shape{rows, kMult}, amiom::DataType::F32, dev);
                        amiom::Tensor post = amiom::zeros(amiom::Shape{rows, kMult}, amiom::DataType::F32, dev);
                        amiom::Tensor comb = amiom::zeros(amiom::Shape{rows, kMult, kMult}, amiom::DataType::F32, dev);
                        return Case{
                            .run =
                                [mixes, scale, base, pre, post, comb, &dev]() mutable {
                                    amiom::ops::hc_split_sinkhorn(
                                        mixes,
                                        scale,
                                        base,
                                        pre,
                                        post,
                                        comb,
                                        amiom::ops::kHcDefaultSinkhornIters,
                                        amiom::ops::kHcDefaultSinkhornEps,
                                        &dev.compute_stream());
                                },
                        };
                    },
            });
    }

    // hc_pre: decode (R=1) and prefill (R=512).
    constexpr RowsSpec kPreCases[] = {
        {1u, "r1-d5120", 100},
        {512u, "r512-d5120", 20},
    };
    for (const RowsSpec& c : kPreCases) {
        const double bytes = 4.0 * static_cast<double>(c.rows) * static_cast<double>(5u * kDim + kMult);
        out.push_back(
            Bench{
                .name = std::string("mhc/pre-") + c.tag,
                .reps = c.reps,
                .bytes = bytes,
                .flops = 0.0,
                .make =
                    [rows = c.rows](amiom::Device& dev) {
                        amiom::Tensor streams =
                            amiom::zeros(amiom::Shape{rows, kMult, kDim}, amiom::DataType::F32, dev);
                        amiom::Tensor pre = amiom::zeros(amiom::Shape{rows, kMult}, amiom::DataType::F32, dev);
                        amiom::Tensor y = amiom::zeros(amiom::Shape{rows, kDim}, amiom::DataType::F32, dev);
                        return Case{
                            .run =
                                [streams, pre, y, &dev]() mutable {
                                    amiom::ops::hc_pre(streams, pre, y, &dev.compute_stream());
                                },
                        };
                    },
            });
    }

    // hc_post: BF16 decode/prefill and F32 prefill.
    struct PostSpec {
        amiom::DataType x_dtype;
        std::size_t rows;
        const char* tag;
        int reps;
    };
    constexpr PostSpec kPostCases[] = {
        {amiom::DataType::BF16, 1u, "bf16-r1-d5120", 100},
        {amiom::DataType::BF16, 512u, "bf16-r512-d5120", 20},
        {amiom::DataType::F32, 512u, "f32-r512-d5120", 20},
    };
    for (const PostSpec& c : kPostCases) {
        const std::size_t x_elem_bytes = amiom::dtype_info(c.x_dtype).block_bytes;
        const double bytes = static_cast<double>(c.rows) *
                             static_cast<double>(kDim * x_elem_bytes + 4u * (8u * kDim + kMult + kMult * kMult));
        out.push_back(
            Bench{
                .name = std::string("mhc/post-") + c.tag,
                .reps = c.reps,
                .bytes = bytes,
                .flops = 0.0,
                .make =
                    [x_dtype = c.x_dtype, rows = c.rows](amiom::Device& dev) {
                        amiom::Tensor x = amiom::zeros(amiom::Shape{rows, kDim}, x_dtype, dev);
                        amiom::Tensor residual =
                            amiom::zeros(amiom::Shape{rows, kMult, kDim}, amiom::DataType::F32, dev);
                        amiom::Tensor post = amiom::zeros(amiom::Shape{rows, kMult}, amiom::DataType::F32, dev);
                        amiom::Tensor comb = amiom::zeros(amiom::Shape{rows, kMult, kMult}, amiom::DataType::F32, dev);
                        amiom::Tensor y = amiom::zeros(amiom::Shape{rows, kMult, kDim}, amiom::DataType::F32, dev);
                        return Case{
                            .run =
                                [x, residual, post, comb, y, &dev]() mutable {
                                    amiom::ops::hc_post(x, residual, post, comb, y, &dev.compute_stream());
                                },
                        };
                    },
            });
    }
}

void add_rounding_benches(Table& out) {
    constexpr std::size_t kActRows = 4096u;
    constexpr std::size_t kActCols = 5120u;
    constexpr int kActReps = 20;

    // Round-trip BF16 (Fp8E8m0, block 32): read BF16 + write BF16.
    out.push_back(
        Bench{
            .name = "rounding/fp8_e8m0_32-rt-4096x5120",
            .reps = kActReps,
            .bytes = 2.0 * static_cast<double>(kActRows * kActCols * 2u),
            .flops = 0.0,
            .make =
                [](amiom::Device& dev) {
                    const amiom::Shape shape{kActRows, kActCols};
                    amiom::Tensor x = amiom::zeros(shape, amiom::DataType::BF16, dev);
                    amiom::Tensor y = amiom::zeros(shape, amiom::DataType::BF16, dev);
                    return Case{
                        .run =
                            [x, y, &dev]() mutable {
                                amiom::ops::round_activations(
                                    x, amiom::ops::RoundingMode::Fp8E8m0, 32u, y, &dev.compute_stream());
                            },
                    };
                },
        });

    struct QuantBenchSpec {
        const char* name;
        amiom::ops::RoundingMode mode;
        std::size_t block_size;
        amiom::DataType codes_dtype;
        amiom::DataType scales_dtype;
        std::size_t code_cols;
        std::size_t scale_cols;
    };
    constexpr QuantBenchSpec kQuantSpecs[] = {
        {
            "rounding/fp8_e8m0_32-q-4096x5120",
            amiom::ops::RoundingMode::Fp8E8m0,
            32u,
            amiom::DataType::F8_E4M3,
            amiom::DataType::U8,
            kActCols,
            kActCols / 32u,
        },
        {
            "rounding/fp4_e8m0_32-q-4096x5120",
            amiom::ops::RoundingMode::Fp4E8m0,
            32u,
            amiom::DataType::U8,
            amiom::DataType::U8,
            kActCols / 2u,
            kActCols / 32u,
        },
        {
            "rounding/fp4_e4m3_16-q-4096x5120",
            amiom::ops::RoundingMode::Fp4E4m3,
            16u,
            amiom::DataType::U8,
            amiom::DataType::F8_E4M3,
            kActCols / 2u,
            kActCols / 16u,
        },
    };

    for (const QuantBenchSpec& qs : kQuantSpecs) {
        const double bytes = static_cast<double>(kActRows * (kActCols * 2u + qs.code_cols + qs.scale_cols));
        out.push_back(
            Bench{
                .name = qs.name,
                .reps = kActReps,
                .bytes = bytes,
                .flops = 0.0,
                .make =
                    [qs](amiom::Device& dev) {
                        amiom::Tensor x = amiom::zeros(amiom::Shape{kActRows, kActCols}, amiom::DataType::BF16, dev);
                        amiom::Tensor codes = amiom::zeros(amiom::Shape{kActRows, qs.code_cols}, qs.codes_dtype, dev);
                        amiom::Tensor scales =
                            amiom::zeros(amiom::Shape{kActRows, qs.scale_cols}, qs.scales_dtype, dev);
                        return Case{
                            .run =
                                [x, codes, scales, qs, &dev]() mutable {
                                    amiom::ops::quantize_activations(
                                        x, qs.mode, qs.block_size, codes, scales, &dev.compute_stream());
                                },
                        };
                    },
            });
    }

    constexpr std::size_t kKvRows = 16384u;
    constexpr int kKvReps = 30;
    out.push_back(
        Bench{
            .name = "rounding/pack_swa_kv-16384x512",
            .reps = kKvReps,
            .bytes = static_cast<double>(kKvRows * (std::size_t{512} * 2u + amiom::ops::kSwaKvFp8RowBytes)),
            .flops = 0.0,
            .make =
                [](amiom::Device& dev) {
                    amiom::Tensor x = amiom::zeros(amiom::Shape{kKvRows, 512u}, amiom::DataType::BF16, dev);
                    amiom::Tensor packed =
                        amiom::zeros(amiom::Shape{kKvRows, amiom::ops::kSwaKvFp8RowBytes}, amiom::DataType::U8, dev);
                    return Case{
                        .run = [x,
                                packed,
                                &dev]() mutable { amiom::ops::pack_swa_kv_rows(x, packed, &dev.compute_stream()); },
                    };
                },
        });
    out.push_back(
        Bench{
            .name = "rounding/pack_index_k-16384x128",
            .reps = kKvReps,
            .bytes = static_cast<double>(kKvRows * (std::size_t{128} * 2u + amiom::ops::kIndexKFp4RowBytes)),
            .flops = 0.0,
            .make =
                [](amiom::Device& dev) {
                    amiom::Tensor x = amiom::zeros(amiom::Shape{kKvRows, 128u}, amiom::DataType::BF16, dev);
                    amiom::Tensor packed =
                        amiom::zeros(amiom::Shape{kKvRows, amiom::ops::kIndexKFp4RowBytes}, amiom::DataType::U8, dev);
                    return Case{
                        .run = [x,
                                packed,
                                &dev]() mutable { amiom::ops::pack_index_k_rows(x, packed, &dev.compute_stream()); },
                    };
                },
        });
    out.push_back(
        Bench{
            .name = "rounding/pack_compressed_kv-16384x512",
            .reps = kKvReps,
            .bytes = static_cast<double>(kKvRows * (std::size_t{512} * 2u + amiom::ops::kCompressedKvFp4RowBytes)),
            .flops = 0.0,
            .make =
                [](amiom::Device& dev) {
                    amiom::Tensor x = amiom::zeros(amiom::Shape{kKvRows, 512u}, amiom::DataType::BF16, dev);
                    amiom::Tensor packed = amiom::zeros(
                        amiom::Shape{kKvRows, amiom::ops::kCompressedKvFp4RowBytes}, amiom::DataType::U8, dev);
                    return Case{
                        .run =
                            [x, packed, &dev]() mutable {
                                amiom::ops::pack_compressed_kv_rows(x, packed, &dev.compute_stream());
                            },
                    };
                },
        });
}

void add_silu_glu_benches(Table& out) {
    constexpr std::size_t kInterDim = 2304u;
    struct RowsSpec {
        std::size_t rows;
        const char* tag;
        int reps;
    };
    constexpr RowsSpec kRows[] = {
        {1u, "1x2304", 200},
        {512u, "512x2304", 50},
    };
    constexpr DTypeSpec kSiluDTypes[] = {
        {amiom::DataType::BF16, "bf16"},
        {amiom::DataType::F32, "f32"},
    };

    for (const bool is_concat : {false, true}) {
        const char* mode_tag = is_concat ? "concat" : "sep";
        for (const DTypeSpec& dt : kSiluDTypes) {
            const std::size_t elem_bytes = amiom::dtype_info(dt.dtype).block_bytes;
            for (const RowsSpec& rs : kRows) {
                const double bytes = static_cast<double>(rs.rows * kInterDim * 3u * elem_bytes);
                out.push_back(
                    Bench{
                        .name = std::string("silu_glu/") + mode_tag + "-" + dt.tag + "-" + rs.tag,
                        .reps = rs.reps,
                        .bytes = bytes,
                        .flops = 0.0,
                        .make =
                            [is_concat, dtype = dt.dtype, rows = rs.rows](amiom::Device& dev) {
                                amiom::Tensor y = amiom::zeros(amiom::Shape{rows, kInterDim}, dtype, dev);
                                if (!is_concat) {
                                    amiom::Tensor g = amiom::zeros(amiom::Shape{rows, kInterDim}, dtype, dev);
                                    amiom::Tensor u = amiom::zeros(amiom::Shape{rows, kInterDim}, dtype, dev);
                                    return Case{
                                        .run =
                                            [g, u, y, &dev]() mutable {
                                                amiom::ops::silu_glu(
                                                    g,
                                                    u,
                                                    y,
                                                    amiom::ops::kDefaultSwiGluLimit,
                                                    nullptr,
                                                    &dev.compute_stream());
                                            },
                                    };
                                }
                                amiom::Tensor gu = amiom::zeros(amiom::Shape{rows, 2u * kInterDim}, dtype, dev);
                                return Case{
                                    .run =
                                        [gu, y, &dev]() mutable {
                                            amiom::ops::silu_glu_concat(
                                                gu, y, amiom::ops::kDefaultSwiGluLimit, nullptr, &dev.compute_stream());
                                        },
                                };
                            },
                    });
            }
        }
    }
}

void add_rope_benches(Table& out) {
    struct RopeBenchSpec {
        const char* name;
        std::size_t rows;
        std::size_t heads;
        std::size_t head_dim;
        bool inverse;
        int reps;
    };
    constexpr RopeBenchSpec kSpecs[] = {
        {"rope/fwd-bf16-1x64x512", 1u, 64u, 512u, false, 100},
        {"rope/fwd-bf16-512x64x512", 512u, 64u, 512u, false, 20},
        {"rope/inv-bf16-1x64x512", 1u, 64u, 512u, true, 100},
        {"rope/inv-bf16-512x64x512", 512u, 64u, 512u, true, 20},
        {"rope/fwd-bf16-1x1x512", 1u, 1u, 512u, false, 100},
        {"rope/fwd-bf16-512x1x512", 512u, 1u, 512u, false, 20},
        {"rope/fwd-bf16-1x32x128", 1u, 32u, 128u, false, 100},
        {"rope/fwd-bf16-512x32x128", 512u, 32u, 128u, false, 20},
    };

    constexpr std::size_t kRopeDim = amiom::ops::kRopeHeadDim;
    constexpr std::size_t kBf16Bytes = 2u;
    for (const RopeBenchSpec& s : kSpecs) {
        const std::size_t x_bytes = s.rows * s.heads * s.head_dim * kBf16Bytes;
        const double bytes =
            static_cast<double>(2u * x_bytes + s.rows * kRopeDim * sizeof(float) + s.rows * sizeof(std::int32_t));
        out.push_back(
            Bench{
                .name = s.name,
                .reps = s.reps,
                .bytes = bytes,
                .flops = 0.0,
                .make =
                    [rows = s.rows, heads = s.heads, head_dim = s.head_dim, inverse = s.inverse](amiom::Device& dev) {
                        const amiom::Shape x_shape{rows, heads, head_dim};
                        amiom::Tensor x = amiom::zeros(x_shape, amiom::DataType::BF16, dev);
                        amiom::Tensor y = amiom::zeros(x_shape, amiom::DataType::BF16, dev);
                        const std::size_t max_pos = std::max<std::size_t>(rows, 1024u);
                        amiom::Tensor cos_sin =
                            amiom::ops::build_rope_cos_sin(max_pos, amiom::ops::RopeTableConfig::compressed(), dev);
                        std::vector<std::int32_t> pos_host(rows);
                        std::iota(pos_host.begin(), pos_host.end(), 0);
                        amiom::Tensor pos = amiom::Tensor::from_vector<std::int32_t>(
                            pos_host, amiom::Shape{rows}, amiom::DataType::I32, dev);
                        return Case{
                            .run =
                                [x, cos_sin, pos, y, inverse, &dev]() mutable {
                                    amiom::ops::rope(x, cos_sin, pos, y, inverse, &dev.compute_stream());
                                },
                        };
                    },
            });
    }
}

void add_rmsnorm_benches(Table& out) {
    struct RmsNormSpec {
        const char* name;
        std::size_t rows;
        std::size_t width;
        amiom::DataType in_dtype;
        amiom::DataType out_dtype;
        int reps;
    };
    constexpr RmsNormSpec kSpecs[] = {
        {"rmsnorm/bf16-1x512", 1u, 512u, amiom::DataType::BF16, amiom::DataType::BF16, 100},
        {"rmsnorm/bf16-1x1280", 1u, 1280u, amiom::DataType::BF16, amiom::DataType::BF16, 100},
        {"rmsnorm/bf16-1x5120", 1u, 5120u, amiom::DataType::BF16, amiom::DataType::BF16, 100},
        {"rmsnorm/bf16-512x512", 512u, 512u, amiom::DataType::BF16, amiom::DataType::BF16, 20},
        {"rmsnorm/bf16-512x1280", 512u, 1280u, amiom::DataType::BF16, amiom::DataType::BF16, 20},
        {"rmsnorm/bf16-512x5120", 512u, 5120u, amiom::DataType::BF16, amiom::DataType::BF16, 20},
        {"rmsnorm/f32_bf16-1x5120", 1u, 5120u, amiom::DataType::F32, amiom::DataType::BF16, 100},
        {"rmsnorm/f32_bf16-512x5120", 512u, 5120u, amiom::DataType::F32, amiom::DataType::BF16, 20},
    };

    constexpr amiom::DataType kWeightDtype = amiom::DataType::BF16;
    const std::size_t weight_bytes = amiom::dtype_info(kWeightDtype).block_bytes;
    for (const RmsNormSpec& s : kSpecs) {
        const std::size_t in_bytes = amiom::dtype_info(s.in_dtype).block_bytes;
        const std::size_t out_bytes = amiom::dtype_info(s.out_dtype).block_bytes;
        const double bytes = static_cast<double>(s.rows * s.width * (in_bytes + out_bytes) + s.width * weight_bytes);
        out.push_back(
            Bench{
                .name = s.name,
                .reps = s.reps,
                .bytes = bytes,
                .flops = 0.0,
                .make =
                    [s](amiom::Device& dev) {
                        amiom::Tensor x = amiom::zeros(amiom::Shape{s.rows, s.width}, s.in_dtype, dev);
                        amiom::Tensor w = amiom::zeros(amiom::Shape{s.width}, kWeightDtype, dev);
                        amiom::Tensor y = amiom::zeros(amiom::Shape{s.rows, s.width}, s.out_dtype, dev);
                        return Case{
                            .run =
                                [x, w, y, &dev]() mutable {
                                    amiom::ops::rmsnorm(x, w, y, amiom::ops::kDefaultRmsNormEps, &dev.compute_stream());
                                },
                        };
                    },
            });
    }
}

void add_topk_benches(Table& out) {
    struct TopkBenchSpec {
        const char* name;
        std::size_t rows;
        std::size_t cols;
        std::size_t k;
        int reps;
        amiom::DataType dtype;
        bool masked;
    };
    constexpr TopkBenchSpec kSpecs[] = {
        {"topk/f32-1x4096-k512", 1u, 4096u, 512u, 100, amiom::DataType::F32, false},
        {"topk/f32-1x65536-k512", 1u, 65536u, 512u, 50, amiom::DataType::F32, false},
        {"topk/f32-1x131072-k512", 1u, 131072u, 512u, 50, amiom::DataType::F32, false},
        {"topk/f32_masked-1x131072-k512", 1u, 131072u, 512u, 50, amiom::DataType::F32, true},
        {"topk/bf16-64x4096-k512", 64u, 4096u, 512u, 20, amiom::DataType::BF16, false},
    };

    for (const TopkBenchSpec& s : kSpecs) {
        const std::size_t elem_bytes = amiom::dtype_info(s.dtype).block_bytes;
        const std::size_t num_blocks =
            (s.cols + amiom::ops::kDefaultTopkBlockSize - 1u) / amiom::ops::kDefaultTopkBlockSize;
        const std::size_t mask_words = (num_blocks + 31u) / 32u;
        const std::size_t mask_bytes = s.masked ? (s.rows * mask_words * sizeof(std::uint32_t)) : 0u;
        const double bytes =
            static_cast<double>(s.rows * s.cols * elem_bytes + mask_bytes + s.rows * s.k * sizeof(std::int32_t));
        out.push_back(
            Bench{
                .name = s.name,
                .reps = s.reps,
                .bytes = bytes,
                .flops = 0.0,
                .make =
                    [s, mask_words](amiom::Device& dev) {
                        std::mt19937 rng(0x51A7C0DEu ^ static_cast<std::uint32_t>(s.cols));
                        std::uniform_real_distribution<float> dist(-20.0f, 20.0f);
                        const std::size_t numel = s.rows * s.cols;
                        amiom::Tensor scores;
                        if (s.dtype == amiom::DataType::F32) {
                            std::vector<float> host(numel);
                            for (float& v : host) {
                                v = dist(rng);
                            }
                            scores = amiom::Tensor::from_vector(
                                std::span<const float>{host}, amiom::Shape{s.rows, s.cols}, s.dtype, dev);
                        } else {
                            std::vector<amiom::BFloat16> host(numel);
                            for (amiom::BFloat16& v : host) {
                                v = amiom::BFloat16::from_float_rne(dist(rng));
                            }
                            scores = amiom::Tensor::from_vector(
                                std::span<const amiom::BFloat16>{host}, amiom::Shape{s.rows, s.cols}, s.dtype, dev);
                        }

                        amiom::Tensor out_t = amiom::zeros(amiom::Shape{s.rows, s.k}, amiom::DataType::I32, dev);
                        const std::size_t scr_bytes = amiom::ops::index_topk_scratch_bytes(s.rows, s.cols, s.k);
                        amiom::Tensor scratch = amiom::create_device_tensor(
                            amiom::Shape{scr_bytes > 0u ? scr_bytes : 64u}, amiom::DataType::U8, dev);

                        amiom::Tensor mask;
                        if (s.masked) {
                            // 4 bits per 32-bit word * 512 words = 2048 active blocks (L20 candidate mask density).
                            std::vector<std::uint32_t> mask_host(s.rows * mask_words, 0x11111111u);
                            mask = amiom::Tensor::from_vector(
                                std::span<const std::uint32_t>{mask_host},
                                amiom::Shape{s.rows, mask_words},
                                amiom::DataType::U32,
                                dev);
                        }

                        return Case{
                            .run =
                                [scores, out_t, scratch, mask, scr_bytes, masked = s.masked, &dev]() mutable {
                                    amiom::ops::TopkOptions opts{};
                                    if (masked) {
                                        opts.candidate_mask = &mask;
                                    }
                                    amiom::ops::index_topk(
                                        scores,
                                        out_t,
                                        opts,
                                        scr_bytes > 0u ? &scratch : nullptr,
                                        &dev.compute_stream());
                                },
                        };
                    },
            });
    }
}

void add_indexer_score_benches(Table& out) {
    using amiom::ops::IndexerScoreOptions;
    using amiom::ops::kIndexCandidateBlockSize;
    using amiom::ops::kIndexerKFp4RowBytes;
    using amiom::ops::kIndexHeadDim;
    using amiom::ops::kIndexNumHeads;

    struct IndexerBenchSpec {
        const char* name;
        std::size_t rows;
        std::size_t cols;
        bool fp4_k;
        bool masked;
        bool report_flops;
        int reps;
    };

    constexpr IndexerBenchSpec kSpecs[] = {
        {"indexer_score/fp4-1x4096", 1u, 4096u, true, false, false, 100},
        {"indexer_score/fp4-1x65536", 1u, 65536u, true, false, false, 50},
        {"indexer_score/fp4_masked-1x65536", 1u, 65536u, true, true, false, 50},
        {"indexer_score/fp4-512x4096", 512u, 4096u, true, false, true, 10},
        {"indexer_score/bf16-1x65536", 1u, 65536u, false, false, false, 20},
    };

    for (const IndexerBenchSpec& s : kSpecs) {
        const std::size_t num_blocks = (s.cols + kIndexCandidateBlockSize - 1u) / kIndexCandidateBlockSize;
        const std::size_t mask_words = (num_blocks + 31u) / 32u;
        const std::size_t q_bytes = s.rows * kIndexNumHeads * kIndexHeadDim * sizeof(std::uint16_t);
        const std::size_t w_bytes = s.rows * kIndexNumHeads * sizeof(float);
        const std::size_t k_row_bytes = s.fp4_k ? kIndexerKFp4RowBytes : (kIndexHeadDim * sizeof(std::uint16_t));
        // For masked L20 bench (2048 active blocks of 8 = 16384 active keys = 25%), count actual active K bytes read.
        const std::size_t active_cols =
            s.masked ? std::min<std::size_t>(s.cols, 2048u * kIndexCandidateBlockSize) : s.cols;
        const std::size_t mask_bytes = s.masked ? (s.rows * mask_words * sizeof(std::uint32_t)) : 0u;
        const std::size_t out_elem_bytes = s.report_flops ? sizeof(std::uint16_t) : sizeof(float);
        const std::size_t out_bytes = s.rows * s.cols * out_elem_bytes;
        const double bytes =
            s.report_flops
                ? 0.0
                : static_cast<double>(q_bytes + w_bytes + active_cols * k_row_bytes + mask_bytes + out_bytes);
        const double flops = s.report_flops ? (2.0 * static_cast<double>(s.rows) * static_cast<double>(kIndexNumHeads) *
                                               static_cast<double>(s.cols) * static_cast<double>(kIndexHeadDim))
                                            : 0.0;

        out.push_back(
            Bench{
                .name = s.name,
                .reps = s.reps,
                .bytes = bytes,
                .flops = flops,
                .make =
                    [s, num_blocks, mask_words](amiom::Device& dev) {
                        amiom::Tensor q = amiom::zeros(
                            amiom::Shape{s.rows, kIndexNumHeads, kIndexHeadDim}, amiom::DataType::BF16, dev);
                        amiom::Tensor w = amiom::zeros(amiom::Shape{s.rows, kIndexNumHeads}, amiom::DataType::F32, dev);
                        amiom::Tensor k =
                            s.fp4_k ? amiom::zeros(amiom::Shape{s.cols, kIndexerKFp4RowBytes}, amiom::DataType::U8, dev)
                                    : amiom::zeros(amiom::Shape{s.cols, kIndexHeadDim}, amiom::DataType::BF16, dev);
                        const amiom::DataType out_dt = s.report_flops ? amiom::DataType::BF16 : amiom::DataType::F32;
                        amiom::Tensor out_t = amiom::zeros(amiom::Shape{s.rows, s.cols}, out_dt, dev);
                        amiom::Tensor mask;
                        if (s.masked) {
                            std::vector<std::uint32_t> mask_host(s.rows * mask_words, 0u);
                            // Enable 2048 evenly spaced blocks (25% density across 8192 blocks).
                            for (std::size_t m = 0; m < s.rows; ++m) {
                                std::size_t enabled = 0u;
                                for (std::size_t b = 0; b < num_blocks && enabled < 2048u; b += 4u) {
                                    mask_host[m * mask_words + (b >> 5)] |= (1u << (b & 31u));
                                    ++enabled;
                                }
                            }
                            mask = amiom::Tensor::from_vector<std::uint32_t>(
                                mask_host, amiom::Shape{s.rows, mask_words}, amiom::DataType::U32, dev);
                        }
                        return Case{
                            .run =
                                [q, w, k, out_t, mask, masked = s.masked, &dev]() mutable {
                                    IndexerScoreOptions opts;
                                    opts.weight_scale = 1.0f / 64.0f;
                                    opts.candidate_mask = masked ? &mask : nullptr;
                                    amiom::ops::indexer_score(q, w, k, out_t, opts, &dev.compute_stream());
                                },
                        };
                    },
            });
    }
}

void add_moe_mxfp4_benches(Table& out) {
    constexpr std::size_t kMxfp4BlkElems = 32u;
    constexpr std::size_t kMxfp4BlkBytes = 17u;

    struct GemmSpec {
        const char* name;
        std::size_t m;
        std::size_t n;
        std::size_t k;
        bool is_decode;
        int reps;
    };
    constexpr GemmSpec kGemmSpecs[] = {
        {"moe_mxfp4/gemv-1x2304x5120", 1u, 2304u, 5120u, true, 50},
        {"moe_mxfp4/gemv-1x5120x2304", 1u, 5120u, 2304u, true, 50},
        {"moe_mxfp4/wmma-32x2304x5120", 32u, 2304u, 5120u, false, 20},
        {"moe_mxfp4/wmma-32x5120x2304", 32u, 5120u, 2304u, false, 20},
        {"moe_mxfp4/wmma-300x2304x5120", 300u, 2304u, 5120u, false, 10},
        {"moe_mxfp4/wmma-300x5120x2304", 300u, 5120u, 2304u, false, 10},
    };

    for (const GemmSpec& s : kGemmSpecs) {
        const std::size_t w_sz = s.n * (s.k / kMxfp4BlkElems) * kMxfp4BlkBytes;
        const double w_bytes = static_cast<double>(w_sz);
        const double bytes = s.is_decode ? (2.0 * static_cast<double>(s.m * s.k + s.m * s.n) + w_bytes) : 0.0;
        const double flops =
            s.is_decode ? 0.0 : (2.0 * static_cast<double>(s.m) * static_cast<double>(s.n) * static_cast<double>(s.k));
        out.push_back(
            Bench{
                .name = s.name,
                .reps = s.reps,
                .bytes = bytes,
                .flops = flops,
                .make =
                    [m = s.m, n = s.n, k = s.k](amiom::Device& dev) {
                        amiom::Tensor x = amiom::zeros(amiom::Shape{m, k}, amiom::DataType::BF16, dev);
                        amiom::Tensor w = amiom::zeros(amiom::Shape{n, k}, amiom::DataType::MXFP4, dev);
                        amiom::Tensor y = amiom::zeros(amiom::Shape{m, n}, amiom::DataType::BF16, dev);
                        const std::size_t ws_bytes = amiom::ops::mxfp4_gemm_workspace_bytes(m, n, k);
                        amiom::Tensor ws = amiom::create_device_tensor(
                            amiom::Shape{ws_bytes > 0u ? ws_bytes : 256u}, amiom::DataType::U8, dev);
                        return Case{
                            .run =
                                [x, w, y, ws, &dev]() mutable {
                                    amiom::ops::mxfp4_gemm(x, w, y, &ws, &dev.compute_stream());
                                },
                        };
                    },
            });
    }

    constexpr std::size_t kDim = 5120u;
    constexpr std::size_t kInter = 2304u;
    constexpr std::size_t kExperts = 384u;
    constexpr std::size_t kTopK = 6u;

    struct MoeSpec {
        const char* name;
        std::size_t m;
        bool is_decode;
        int reps;
    };
    constexpr MoeSpec kMoeSpecs[] = {
        {"moe_mxfp4/moe-1-e384-k6", 1u, true, 10},
        {"moe_mxfp4/moe-64-e384-k6", 64u, false, 5},
    };

    for (const MoeSpec& s : kMoeSpecs) {
        const std::size_t expert_sz = kInter * (kDim / kMxfp4BlkElems) * kMxfp4BlkBytes;
        const double expert_bytes = 3.0 * static_cast<double>(expert_sz);
        const double bytes =
            s.is_decode ? (static_cast<double>(kTopK) * expert_bytes + 4.0 * static_cast<double>(s.m * kDim)) : 0.0;
        const double flops = s.is_decode ? 0.0
                                         : (3.0 * 2.0 * static_cast<double>(s.m * kTopK) * static_cast<double>(kInter) *
                                            static_cast<double>(kDim));
        out.push_back(
            Bench{
                .name = s.name,
                .reps = s.reps,
                .bytes = bytes,
                .flops = flops,
                .make =
                    [m = s.m](amiom::Device& dev) {
                        amiom::Tensor x = amiom::zeros(amiom::Shape{m, kDim}, amiom::DataType::BF16, dev);
                        amiom::Tensor w1 =
                            amiom::zeros(amiom::Shape{kExperts, kInter, kDim}, amiom::DataType::MXFP4, dev);
                        amiom::Tensor w3 =
                            amiom::zeros(amiom::Shape{kExperts, kInter, kDim}, amiom::DataType::MXFP4, dev);
                        amiom::Tensor w2 =
                            amiom::zeros(amiom::Shape{kExperts, kDim, kInter}, amiom::DataType::MXFP4, dev);
                        amiom::Tensor y = amiom::zeros(amiom::Shape{m, kDim}, amiom::DataType::BF16, dev);

                        // Realistic non-zero expert_ids distribution (distinct per token, mix of hot + spread experts).
                        std::vector<std::int32_t> hids(m * kTopK);
                        std::vector<float> hrw(m * kTopK, 1.0f / static_cast<float>(kTopK));
                        for (std::size_t tok = 0u; tok < m; ++tok) {
                            for (std::size_t slot = 0u; slot < kTopK; ++slot) {
                                const std::size_t eid = (slot < 2u) ? ((tok * 3u + slot * 7u) % 24u)
                                                                    : ((tok * 13u + slot * 61u + 17u) % kExperts);
                                hids[tok * kTopK + slot] = static_cast<std::int32_t>(eid);
                            }
                        }
                        amiom::Tensor ids = amiom::Tensor::from_vector(
                            std::span<const std::int32_t>{hids}, amiom::Shape{m, kTopK}, amiom::DataType::I32, dev);
                        amiom::Tensor rw = amiom::Tensor::from_vector(
                            std::span<const float>{hrw}, amiom::Shape{m, kTopK}, amiom::DataType::F32, dev);
                        const std::size_t ws_bytes =
                            amiom::ops::moe_mxfp4_workspace_bytes(m, kTopK, kDim, kInter, kExperts);
                        amiom::Tensor ws =
                            amiom::create_device_tensor(amiom::Shape{ws_bytes}, amiom::DataType::U8, dev);

                        return Case{
                            .run =
                                [x, w1, w3, w2, ids, rw, y, ws, &dev]() mutable {
                                    amiom::ops::moe_mxfp4(x, w1, w3, w2, ids, rw, y, ws, {}, &dev.compute_stream());
                                },
                        };
                    },
            });
    }
}

void add_sparse_attn_benches(Table& out) {
    struct SingleSpec {
        const char* name;
        std::size_t m;
        std::size_t h;
        std::size_t n_kv;
        std::size_t k_idx;
        int reps;
        amiom::ops::KvEncoding enc;
    };
    constexpr SingleSpec kSingleSpecs[] = {
        {"sparse_attn/bf16-dec-h16-k640", 1u, 16u, 4096u, 640u, 50, amiom::ops::KvEncoding::Bf16},
        {"sparse_attn/bf16-dec-h64-k640", 1u, 64u, 4096u, 640u, 50, amiom::ops::KvEncoding::Bf16},
        {"sparse_attn/fp8-dec-h16-k640", 1u, 16u, 4096u, 640u, 50, amiom::ops::KvEncoding::Fp8E8m0},
        {"sparse_attn/fp8-dec-h64-k640", 1u, 64u, 4096u, 640u, 50, amiom::ops::KvEncoding::Fp8E8m0},
        {"sparse_attn/fp4-dec-h16-k640", 1u, 16u, 4096u, 640u, 50, amiom::ops::KvEncoding::Fp4E4m3},
        {"sparse_attn/fp4-dec-h64-k640", 1u, 64u, 4096u, 640u, 50, amiom::ops::KvEncoding::Fp4E4m3},
        {"sparse_attn/bf16-pre64-h16-k640", 64u, 16u, 4096u, 640u, 10, amiom::ops::KvEncoding::Bf16},
        {"sparse_attn/bf16-pre64-h64-k640", 64u, 64u, 4096u, 640u, 10, amiom::ops::KvEncoding::Bf16},
        {"sparse_attn/fp8-pre64-h16-k640", 64u, 16u, 4096u, 640u, 10, amiom::ops::KvEncoding::Fp8E8m0},
        {"sparse_attn/fp4-pre64-h16-k640", 64u, 16u, 4096u, 640u, 10, amiom::ops::KvEncoding::Fp4E4m3},
    };

    for (const SingleSpec& s : kSingleSpecs) {
        const std::size_t kv_row_bytes =
            (s.enc == amiom::ops::KvEncoding::Bf16)
                ? (amiom::ops::kSparseAttnHeadDim * 2u)
                : ((s.enc == amiom::ops::KvEncoding::Fp4E4m3) ? amiom::ops::kKvFp4E4m3RowBytes
                                                              : amiom::ops::kKvFp8E8m0RowBytes);
        const bool is_decode = (s.m == 1u);
        const double bytes =
            is_decode ? static_cast<double>(s.k_idx * kv_row_bytes + 2u * s.h * amiom::ops::kSparseAttnHeadDim * 2u)
                      : 0.0;
        const double flops = is_decode
                                 ? 0.0
                                 : (4.0 * static_cast<double>(s.m) * static_cast<double>(s.h) *
                                    static_cast<double>(s.k_idx) * static_cast<double>(amiom::ops::kSparseAttnHeadDim));
        out.push_back(
            Bench{
                .name = s.name,
                .reps = s.reps,
                .bytes = bytes,
                .flops = flops,
                .make =
                    [s](amiom::Device& dev) {
                        amiom::Tensor q = amiom::zeros(
                            amiom::Shape{s.m, s.h, amiom::ops::kSparseAttnHeadDim}, amiom::DataType::BF16, dev);
                        amiom::Tensor kv =
                            (s.enc == amiom::ops::KvEncoding::Bf16)
                                ? amiom::zeros(
                                      amiom::Shape{s.n_kv, amiom::ops::kSparseAttnHeadDim}, amiom::DataType::BF16, dev)
                                : amiom::zeros(
                                      amiom::Shape{
                                          s.n_kv,
                                          (s.enc == amiom::ops::KvEncoding::Fp4E4m3) ? amiom::ops::kKvFp4E4m3RowBytes
                                                                                     : amiom::ops::kKvFp8E8m0RowBytes},
                                      amiom::DataType::U8,
                                      dev);
                        amiom::Tensor sink = amiom::zeros(amiom::Shape{s.h}, amiom::DataType::F32, dev);
                        std::vector<std::int32_t> h_idxs(s.m * s.k_idx);
                        for (std::size_t row = 0; row < s.m; ++row) {
                            for (std::size_t k = 0; k < s.k_idx; ++k) {
                                h_idxs[row * s.k_idx + k] = static_cast<std::int32_t>((row * 17u + k) % s.n_kv);
                            }
                        }
                        amiom::Tensor idxs = amiom::Tensor::from_vector(
                            std::span<const std::int32_t>{h_idxs},
                            amiom::Shape{s.m, s.k_idx},
                            amiom::DataType::I32,
                            dev);
                        amiom::Tensor y = amiom::zeros(
                            amiom::Shape{s.m, s.h, amiom::ops::kSparseAttnHeadDim}, amiom::DataType::BF16, dev);
                        const std::size_t ws_bytes = amiom::ops::sparse_attn_workspace_bytes(1u, s.m, s.k_idx, s.h);
                        amiom::Tensor ws = amiom::create_device_tensor(
                            amiom::Shape{ws_bytes > 0u ? ws_bytes : 64u}, amiom::DataType::U8, dev);
                        return Case{
                            .run =
                                [q, kv, sink, idxs, y, ws, ws_bytes, enc = s.enc, &dev]() mutable {
                                    amiom::ops::sparse_attn(
                                        q,
                                        kv,
                                        sink,
                                        idxs,
                                        y,
                                        enc,
                                        amiom::ops::kSparseAttnDefaultScale,
                                        ws_bytes > 0u ? &ws : nullptr,
                                        &dev.compute_stream());
                                },
                        };
                    },
            });
    }

    struct DualSpec {
        const char* name;
        std::size_t m;
        std::size_t h;
        std::size_t n_swa;
        std::size_t n_global;
        std::size_t k_idx;
        int reps;
    };
    constexpr DualSpec kDualSpecs[] = {
        {"sparse_attn/dual-dec-h16-k640", 1u, 16u, 128u, 4096u, 640u, 50},
        {"sparse_attn/dual-dec-h64-k640", 1u, 64u, 128u, 4096u, 640u, 50},
        {"sparse_attn/dual-pre64-h16-k640", 64u, 16u, 128u, 4096u, 640u, 10},
        {"sparse_attn/dual-pre64-h64-k640", 64u, 64u, 128u, 4096u, 640u, 10},
    };

    for (const DualSpec& s : kDualSpecs) {
        const bool is_decode = (s.m == 1u);
        const std::size_t swa_slots = std::min(s.n_swa, s.k_idx);
        const std::size_t glob_slots = s.k_idx - swa_slots;
        const double bytes =
            is_decode ? static_cast<double>(
                            swa_slots * amiom::ops::kKvFp8E8m0RowBytes + glob_slots * amiom::ops::kKvFp4E4m3RowBytes +
                            2u * s.h * amiom::ops::kSparseAttnHeadDim * 2u)
                      : 0.0;
        const double flops = is_decode
                                 ? 0.0
                                 : (4.0 * static_cast<double>(s.m) * static_cast<double>(s.h) *
                                    static_cast<double>(s.k_idx) * static_cast<double>(amiom::ops::kSparseAttnHeadDim));
        out.push_back(
            Bench{
                .name = s.name,
                .reps = s.reps,
                .bytes = bytes,
                .flops = flops,
                .make =
                    [s](amiom::Device& dev) {
                        amiom::Tensor q = amiom::zeros(
                            amiom::Shape{s.m, s.h, amiom::ops::kSparseAttnHeadDim}, amiom::DataType::BF16, dev);
                        amiom::Tensor swa = amiom::zeros(
                            amiom::Shape{s.n_swa, amiom::ops::kKvFp8E8m0RowBytes}, amiom::DataType::U8, dev);
                        amiom::Tensor glob = amiom::zeros(
                            amiom::Shape{s.n_global, amiom::ops::kKvFp4E4m3RowBytes}, amiom::DataType::U8, dev);
                        amiom::Tensor sink = amiom::zeros(amiom::Shape{s.h}, amiom::DataType::F32, dev);
                        std::vector<std::int32_t> h_idxs(s.m * s.k_idx);
                        const std::size_t total_kv = s.n_swa + s.n_global;
                        for (std::size_t row = 0; row < s.m; ++row) {
                            for (std::size_t k = 0; k < s.k_idx; ++k) {
                                h_idxs[row * s.k_idx + k] = static_cast<std::int32_t>((row * 17u + k) % total_kv);
                            }
                        }
                        amiom::Tensor idxs = amiom::Tensor::from_vector(
                            std::span<const std::int32_t>{h_idxs},
                            amiom::Shape{s.m, s.k_idx},
                            amiom::DataType::I32,
                            dev);
                        amiom::Tensor y = amiom::zeros(
                            amiom::Shape{s.m, s.h, amiom::ops::kSparseAttnHeadDim}, amiom::DataType::BF16, dev);
                        const std::size_t ws_bytes = amiom::ops::sparse_attn_workspace_bytes(1u, s.m, s.k_idx, s.h);
                        amiom::Tensor ws = amiom::create_device_tensor(
                            amiom::Shape{ws_bytes > 0u ? ws_bytes : 64u}, amiom::DataType::U8, dev);
                        return Case{
                            .run =
                                [q, swa, glob, sink, idxs, y, ws, ws_bytes, n_swa = s.n_swa, &dev]() mutable {
                                    amiom::ops::sparse_attn_dual(
                                        q,
                                        swa,
                                        glob,
                                        sink,
                                        idxs,
                                        n_swa,
                                        y,
                                        amiom::ops::KvEncoding::Fp8E8m0,
                                        amiom::ops::KvEncoding::Fp4E4m3,
                                        amiom::ops::kSparseAttnDefaultScale,
                                        ws_bytes > 0u ? &ws : nullptr,
                                        &dev.compute_stream());
                                },
                        };
                    },
            });
    }
}

void add_moe_ggml_benches(Table& out) {
    struct FmtSpec {
        const char* tag;
        amiom::DataType dt;
    };
    constexpr FmtSpec kFormats[] = {
        {"iq3_xxs", amiom::DataType::IQ3_XXS},
        {"q3_k", amiom::DataType::Q3_K},
        {"iq2_s", amiom::DataType::IQ2_S},
        {"iq2_xxs", amiom::DataType::IQ2_XXS},
        {"iq2_xs", amiom::DataType::IQ2_XS},
        {"iq3_s", amiom::DataType::IQ3_S},
        {"q8_0", amiom::DataType::Q8_0},
        {"q6_k", amiom::DataType::Q6_K},
        {"mxfp4", amiom::DataType::MXFP4},
    };

    constexpr std::size_t kN = 2304u;
    constexpr std::size_t kK = 5120u;

    for (const FmtSpec& f : kFormats) {
        const amiom::DTypeInfo& info = amiom::dtype_info(f.dt);
        const std::size_t w_sz = kN * (kK / info.block_elements) * info.block_bytes;
        const double w_bytes = static_cast<double>(w_sz);

        // Decode GEMV (M = 1): report GB/s.
        out.push_back(
            Bench{
                .name = std::string("moe_ggml/gemv-1-") + f.tag + "-2304x5120",
                .reps = 50,
                .bytes = 2.0 * static_cast<double>(kK + kN) + w_bytes,
                .flops = 0.0,
                .make =
                    [dt = f.dt](amiom::Device& dev) {
                        amiom::Tensor x = amiom::zeros(amiom::Shape{1u, kK}, amiom::DataType::BF16, dev);
                        amiom::Tensor w = amiom::zeros(amiom::Shape{kN, kK}, dt, dev);
                        amiom::Tensor y = amiom::zeros(amiom::Shape{1u, kN}, amiom::DataType::BF16, dev);
                        const std::size_t ws_bytes = amiom::ops::quant_gemm_workspace_bytes(dt, 1u, kN, kK);
                        amiom::Tensor ws = amiom::create_device_tensor(
                            amiom::Shape{ws_bytes > 0u ? ws_bytes : 256u}, amiom::DataType::U8, dev);
                        return Case{
                            .run =
                                [x, w, y, ws, &dev]() mutable {
                                    amiom::ops::quant_gemm(x, w, y, &ws, &dev.compute_stream());
                                },
                        };
                    },
            });

        // Prefill WMMA (M = 64): report TFLOP/s.
        out.push_back(
            Bench{
                .name = std::string("moe_ggml/wmma-64-") + f.tag + "-2304x5120",
                .reps = 20,
                .bytes = 0.0,
                .flops = 2.0 * 64.0 * static_cast<double>(kN) * static_cast<double>(kK),
                .make =
                    [dt = f.dt](amiom::Device& dev) {
                        amiom::Tensor x = amiom::zeros(amiom::Shape{64u, kK}, amiom::DataType::BF16, dev);
                        amiom::Tensor w = amiom::zeros(amiom::Shape{kN, kK}, dt, dev);
                        amiom::Tensor y = amiom::zeros(amiom::Shape{64u, kN}, amiom::DataType::BF16, dev);
                        const std::size_t ws_bytes = amiom::ops::quant_gemm_workspace_bytes(dt, 64u, kN, kK);
                        amiom::Tensor ws = amiom::create_device_tensor(
                            amiom::Shape{ws_bytes > 0u ? ws_bytes : 256u}, amiom::DataType::U8, dev);
                        return Case{
                            .run =
                                [x, w, y, ws, &dev]() mutable {
                                    amiom::ops::quant_gemm(x, w, y, &ws, &dev.compute_stream());
                                },
                        };
                    },
            });
    }

    // End-to-end mixed UD-IQ3_XXS decode MoE (M = 1, E = 384, top_k = 6, w1/w3 = IQ2_S, w2 = IQ3_XXS).
    constexpr std::size_t kDim = 5120u;
    constexpr std::size_t kInter = 2304u;
    constexpr std::size_t kExperts = 384u;
    constexpr std::size_t kTopK = 6u;
    const auto& iq2s_info = amiom::dtype_info(amiom::DataType::IQ2_S);
    const auto& iq3xxs_info = amiom::dtype_info(amiom::DataType::IQ3_XXS);
    const std::size_t w13_expert_sz = kInter * (kDim / iq2s_info.block_elements) * iq2s_info.block_bytes;
    const std::size_t w2_expert_sz = kDim * (kInter / iq3xxs_info.block_elements) * iq3xxs_info.block_bytes;
    const double w13_expert_bytes = static_cast<double>(w13_expert_sz);
    const double w2_expert_bytes = static_cast<double>(w2_expert_sz);
    const double moe_bytes = static_cast<double>(kTopK) * (2.0 * w13_expert_bytes + w2_expert_bytes) + 4.0 * kDim;

    out.push_back(
        Bench{
            .name = "moe_ggml/moe-1-mixed-ud-iq3-xxs",
            .reps = 10,
            .bytes = moe_bytes,
            .flops = 0.0,
            .make =
                [](amiom::Device& dev) {
                    amiom::Tensor x = amiom::zeros(amiom::Shape{1u, kDim}, amiom::DataType::BF16, dev);
                    amiom::Tensor w1 = amiom::zeros(amiom::Shape{kExperts, kInter, kDim}, amiom::DataType::IQ2_S, dev);
                    amiom::Tensor w3 = amiom::zeros(amiom::Shape{kExperts, kInter, kDim}, amiom::DataType::IQ2_S, dev);
                    amiom::Tensor w2 =
                        amiom::zeros(amiom::Shape{kExperts, kDim, kInter}, amiom::DataType::IQ3_XXS, dev);
                    amiom::Tensor y = amiom::zeros(amiom::Shape{1u, kDim}, amiom::DataType::BF16, dev);

                    std::vector<std::int32_t> hids = {3, 17, 42, 108, 219, 355};
                    std::vector<float> hrw(kTopK, 1.0f / static_cast<float>(kTopK));
                    amiom::Tensor ids = amiom::Tensor::from_vector(
                        std::span<const std::int32_t>{hids}, amiom::Shape{1u, kTopK}, amiom::DataType::I32, dev);
                    amiom::Tensor rw = amiom::Tensor::from_vector(
                        std::span<const float>{hrw}, amiom::Shape{1u, kTopK}, amiom::DataType::F32, dev);
                    const std::size_t ws_bytes = amiom::ops::moe_ggml_workspace_bytes(
                        amiom::DataType::IQ2_S,
                        amiom::DataType::IQ2_S,
                        amiom::DataType::IQ3_XXS,
                        1u,
                        kTopK,
                        kDim,
                        kInter,
                        kExperts);
                    amiom::Tensor ws = amiom::create_device_tensor(amiom::Shape{ws_bytes}, amiom::DataType::U8, dev);

                    return Case{
                        .run =
                            [x, w1, w3, w2, ids, rw, y, ws, &dev]() mutable {
                                amiom::ops::moe_ggml(x, w1, w3, w2, ids, rw, y, ws, {}, &dev.compute_stream());
                            },
                    };
                },
        });
}

Table build_benches() {
    Table table;
    add_add_benches(table);
    add_indexer_score_benches(table);
    add_matmul_benches(table);
    add_linear_benches(table);
    add_mhc_benches(table);
    add_moe_ggml_benches(table);
    add_moe_mxfp4_benches(table);
    add_rmsnorm_benches(table);
    add_rope_benches(table);
    add_rounding_benches(table);
    add_silu_glu_benches(table);
    add_sparse_attn_benches(table);
    add_topk_benches(table);
    return table;
}

void time_bench(amiom::Device& device, const Bench& bench, int reps) {
    Case c = bench.make(device);
    amiom::Stream& stream = device.compute_stream();

    for (int i = 0; i < kWarmupCalls; ++i) {
        c.run();
    }
    stream.synchronize();

    amiom::Graph graph(device);
    graph.begin_capture(stream);
    for (int i = 0; i < reps; ++i) {
        c.run();
    }
    graph.end_capture(stream);

    amiom::Event start(device, true);
    amiom::Event end(device, true);
    std::vector<double> samples_us;
    samples_us.reserve(kReplays - 1);
    for (int r = 0; r < kReplays; ++r) {
        start.record(stream);
        graph.replay(stream);
        end.record(stream);
        end.synchronize();
        if (r > 0) {
            const double elapsed_us = static_cast<double>(amiom::Event::elapsed_ms(start, end)) * 1000.0;
            samples_us.push_back(elapsed_us / static_cast<double>(reps));
        }
    }

    const amiom::perf::TimingSummary summary =
        amiom::perf::summarize_samples(std::move(samples_us), bench.bytes, bench.flops);
    std::printf("%-34s %9.2f us/call (min %9.2f)", bench.name.c_str(), summary.median_us, summary.min_us);
    if (bench.bytes > 0.0) {
        std::printf("  %7.1f GB/s", summary.gb_per_s);
    }
    if (bench.flops > 0.0) {
        std::printf("  %7.3f TFLOP/s", summary.tflops);
    }
    std::printf("\n");
    std::fflush(stdout);
}

int opbench_main(int argc, char** argv) {
    std::vector<std::string> cli_args(argv + 1, argv + argc);
    const char* env_ptr = std::getenv("AMIOM_OPBENCH_ARGS");
    const amiom::perf::ParsedArgs parsed = amiom::perf::parse_args(cli_args, env_ptr ? env_ptr : "");

    if (parsed.help) {
        std::cout << amiom::perf::kUsage;
        return 0;
    }
    if (!parsed.ok()) {
        std::cerr << parsed.error << '\n' << amiom::perf::kUsage;
        return 2;
    }

    const Table table = build_benches();
    std::vector<std::string> names;
    names.reserve(table.size());
    for (const Bench& b : table) {
        names.push_back(b.name);
    }
    if (const auto dup = amiom::perf::find_duplicate_name(names)) {
        std::cerr << "opbench: bench name '" << *dup << "' is repeated\n";
        return 2;
    }

    const amiom::perf::SelectionResult selected = amiom::perf::select_benches(names, parsed.globs);
    if (!selected.ok()) {
        std::cerr << selected.error << '\n';
        return 2;
    }

    if (parsed.list) {
        for (const std::size_t idx : selected.indices) {
            const Bench& b = table[idx];
            std::printf("%-34s reps %3d", b.name.c_str(), parsed.reps.value_or(b.reps));
            if (b.bytes > 0.0) {
                std::printf("  %7.1f MB", b.bytes / 1e6);
            }
            if (b.flops > 0.0) {
                std::printf("  %7.3f GFLOP", b.flops / 1e9);
            }
            std::printf("\n");
        }
        return 0;
    }

    const amiom::BuildInfo info = amiom::build_info();
    std::printf(
        "opbench: amiom %s (%s%s), rocm %s\n",
        info.version,
        info.git_commit,
        info.git_dirty ? "-dirty" : "",
        info.rocm_version);
    std::printf("opbench: start: %s\n", amiom::perf::read_machine_state().c_str());
    std::fflush(stdout);

    {
        amiom::Device device(0);
        std::printf(
            "opbench: device %.*s (%.*s), %zu benches\n",
            static_cast<int>(device.name().size()),
            device.name().data(),
            static_cast<int>(device.arch().size()),
            device.arch().data(),
            selected.indices.size());
        std::fflush(stdout);

        for (const std::size_t idx : selected.indices) {
            const Bench& b = table[idx];
            time_bench(device, b, parsed.reps.value_or(b.reps));
        }
    }

    std::printf("opbench: end: %s\n", amiom::perf::read_machine_state().c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return opbench_main(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "opbench: %s\n", e.what());
        return 1;
    }
}
