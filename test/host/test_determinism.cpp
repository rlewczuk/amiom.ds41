// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "amiom/host/host_form.hpp"
#include "amiom/host/quant_registry.hpp"
#include "amiom/host/thread_pool.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/moe/moe_shape.hpp"
#include "host/gguf_host_form.hpp"
#include "host_test_helpers.hpp"

using amiom::gguf::traits;
using amiom::gguf::Type;
using amiom::host::ccx_spread_cpus;
using amiom::host::ColdPick;
using amiom::host::ThreadPool;
using amiom::host::ThreadPoolOptions;
using amiom::host::WaveRead;
using amiom::host::WaveReads;
using amiom::host::detail::make_gguf_kernel;
using amiom::host::test_helpers::f32_to_fp16;
using amiom::host::test_helpers::xorshift64;
using amiom::moe::MoeShape;

namespace {

std::vector<std::byte> make_expert_record(const std::array<Type, 3>& lt, const MoeShape& shape, std::uint64_t& seed) {
    const std::array<int, 3> ks = {shape.dim, shape.dim, shape.inter};
    const std::array<int, 3> ns = {shape.inter, shape.inter, shape.dim};
    std::vector<std::byte> rec;
    for (std::size_t m = 0; m < 3; ++m) {
        const auto tr = traits(lt[m]);
        const std::size_t nb =
            static_cast<std::size_t>(ks[m] / static_cast<int>(tr.block_elems)) * static_cast<std::size_t>(ns[m]);
        const std::size_t old = rec.size();
        rec.resize(old + nb * tr.block_bytes);
        const std::size_t d_off = (lt[m] == Type::Q3_K) ? 108 : ((lt[m] == Type::Q6_K) ? 208 : 0);
        for (std::size_t b = 0; b < nb; ++b) {
            std::byte* blk = rec.data() + old + b * tr.block_bytes;
            for (std::size_t i = 0; i < tr.block_bytes; ++i) {
                blk[i] = static_cast<std::byte>(xorshift64(seed) & 0xFFU);
            }
            if (lt[m] == Type::MXFP4) {
                blk[0] = static_cast<std::byte>(120U + (xorshift64(seed) % 7U));
            } else {
                const std::uint64_t u = xorshift64(seed);
                const float mag = 0.005F + static_cast<float>(u & 0xFFU) / 255.0F * 0.025F;
                const std::uint16_t d16 = f32_to_fp16(((u >> 8U) & 1U) != 0 ? -mag : mag);
                std::memcpy(blk + d_off, &d16, sizeof(d16));
            }
        }
    }
    return rec;
}

void run_determinism_case(const std::array<Type, 3>& lt, bool downs_first) {
    const MoeShape shape{.layers = 1, .experts = 8, .k = 4, .dim = 256, .inter = 256, .swiglu_limit = 10.0F};
    constexpr int kRows = 12;
    std::uint64_t seed = 0xDE7E4100ULL ^ static_cast<std::uint64_t>(lt[0]) ^ (downs_first ? 1ULL : 0ULL);

    std::vector<std::vector<std::byte>> truth_records(static_cast<std::size_t>(shape.experts));
    for (int e = 0; e < shape.experts; ++e) {
        truth_records[static_cast<std::size_t>(e)] = make_expert_record(lt, shape, seed);
    }

    std::vector<float> x(static_cast<std::size_t>(kRows) * shape.dim);
    for (float& v : x) {
        v = (static_cast<float>(xorshift64(seed) & 0xFFFFU) / 32768.0F - 1.0F) * 0.9F;
    }

    // Build picks with scrambled expert order so ascending-ID sorting is thoroughly exercised.
    std::vector<ColdPick> base_picks;
    for (int r = 0; r < kRows; ++r) {
        const std::array<int, 4> exps = {
            (r + 7) % shape.experts,
            (r + 2) % shape.experts,
            (r + 5) % shape.experts,
            (r + 0) % shape.experts,
        };
        for (int k = 0; k < 4; ++k) {
            const int e = exps[static_cast<std::size_t>(k)];
            const float w = 0.25F + 0.15F * static_cast<float>(k);
            base_picks.push_back(ColdPick{r, e, w, 0, truth_records[static_cast<std::size_t>(e)].data(), nullptr});
        }
    }

    auto all_cpus = ccx_spread_cpus(0);
    REQUIRE_FALSE(all_cpus.empty());

    // 1. Single-threaded resident ascending-expert-ID reference.
    std::vector<float> y_ref(static_cast<std::size_t>(kRows) * shape.dim, 0.0F);
    {
        ThreadPool single_pool(ThreadPoolOptions{{all_cpus.front()}});
        const std::array<std::array<Type, 3>, 1> layers = {lt};
        auto k_ref = make_gguf_kernel(layers, shape, single_pool, kRows);
        k_ref->start(0, x, kRows, base_picks, y_ref, -1, WaveReads{});
        (void)k_ref->wait();
    }

    // 2. Parallel jittered execution with 4 workers, out-of-order landed marks, and WaveReads slot reuse.
    // Reuse 4 slots across 8 experts: slot s holds expert s first, then expert s + 4 after WaveRead fires.
    std::vector<int> par_cpus = all_cpus;
    if (par_cpus.size() > 4) {
        par_cpus.resize(4);
    }
    ThreadPool par_pool(ThreadPoolOptions{.cpus = par_cpus, .spin_us = 200, .test_jitter_us = 25});
    const std::array<std::array<Type, 3>, 1> layers = {lt};
    auto k_par = make_gguf_kernel(layers, shape, par_pool, kRows);

    const std::size_t rec_bytes = truth_records[0].size();
    std::vector<std::vector<std::byte>> slots(4, std::vector<std::byte>(rec_bytes));
    std::array<std::atomic<bool>, 4> wave0_landed{};
    std::array<std::atomic<bool>, 4> wave1_landed{};
    for (int s = 0; s < 4; ++s) {
        // Wave 0 experts (0..3) arrive out of order (3, 2, 1, 0) from a background thread.
        wave0_landed[static_cast<std::size_t>(s)].store(false, std::memory_order_relaxed);
        wave1_landed[static_cast<std::size_t>(s)].store(false, std::memory_order_relaxed);
    }

    std::vector<ColdPick> par_picks = base_picks;
    for (ColdPick& p : par_picks) {
        const int slot = p.expert % 4;
        p.record = slots[static_cast<std::size_t>(slot)].data();
        p.landed = (p.expert < 4) ? &wave0_landed[static_cast<std::size_t>(slot)]
                                  : &wave1_landed[static_cast<std::size_t>(slot)];
    }

    struct SubmitCtx {
        const std::vector<std::vector<std::byte>>* truth;
        std::vector<std::vector<std::byte>>* slots;
        std::atomic<int> submitted{0};
    };
    SubmitCtx sctx{&truth_records, &slots};

    std::array<WaveRead, 4> wave_reads{};
    for (int s = 0; s < 4; ++s) {
        wave_reads[static_cast<std::size_t>(s)] = WaveRead{
            .after = s,
            .expert = s + 4,
            .mark = &wave1_landed[static_cast<std::size_t>(s)],
            .token = static_cast<std::uint64_t>(s),
        };
    }
    WaveReads waves{
        .reads = wave_reads,
        .submit =
            [](void* ctx, const WaveRead& wr) {
                auto* sc = static_cast<SubmitCtx*>(ctx);
                const auto slot = static_cast<std::size_t>(wr.token);
                const auto& src = (*sc->truth)[static_cast<std::size_t>(wr.expert)];
                std::memcpy((*sc->slots)[slot].data(), src.data(), src.size());
                wr.mark->store(true, std::memory_order_release);
                sc->submitted.fetch_add(1, std::memory_order_relaxed);
            },
        .ctx = &sctx,
        .downs_first = downs_first,
    };

    // Background feeder delivers wave-0 experts in reverse order (3 -> 2 -> 1 -> 0).
    std::vector<float> y_par(static_cast<std::size_t>(kRows) * shape.dim, -123.0F);
    k_par->start(0, x, kRows, par_picks, y_par, -1, waves);
    std::thread feeder([&]() {
        for (int s = 3; s >= 0; --s) {
            std::this_thread::sleep_for(std::chrono::microseconds(150));
            const auto idx = static_cast<std::size_t>(s);
            std::memcpy(slots[idx].data(), truth_records[idx].data(), rec_bytes);
            wave0_landed[idx].store(true, std::memory_order_release);
        }
    });
    const auto times = k_par->wait();
    feeder.join();

    CHECK(sctx.submitted.load() == 4);
    CHECK(times.start <= times.done);
    CHECK(std::memcmp(y_par.data(), y_ref.data(), y_ref.size() * sizeof(float)) == 0);
}

}  // namespace

TEST_SUITE("determinism") {
    TEST_CASE("parallel jittered MXFP4 HostKernel with WaveReads is bit-identical to single-threaded ascending ref") {
        run_determinism_case({Type::MXFP4, Type::MXFP4, Type::MXFP4}, false);
        run_determinism_case({Type::MXFP4, Type::MXFP4, Type::MXFP4}, true);
    }

    TEST_CASE("parallel jittered mixed UD-IQ3_XXS HostKernel with WaveReads is bit-identical to single-threaded ref") {
        run_determinism_case({Type::IQ3_XXS, Type::Q3_K, Type::Q8_0}, false);
        run_determinism_case({Type::IQ2_S, Type::IQ3_S, Type::Q6_K}, true);
    }
}
