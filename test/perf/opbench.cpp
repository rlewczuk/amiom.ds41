// SPDX-License-Identifier: Apache-2.0

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "amiom/amiom.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/event.hpp"
#include "amiom/graph.hpp"
#include "amiom/ops/add.hpp"
#include "amiom/ops/matmul.hpp"
#include "amiom/ops/mhc.hpp"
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

Table build_benches() {
    Table table;
    add_add_benches(table);
    add_matmul_benches(table);
    add_mhc_benches(table);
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
