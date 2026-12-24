// SPDX-License-Identifier: Apache-2.0

// Pure-host unit tests for amiom::test::RefDump, float64 accuracy metrics,
// ids.json loading, and CompareMode (Chain / PerLayer / Forced) driver logic.

#include <doctest/doctest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"
#include "ref_dump.hpp"
#include "temp_dir.hpp"

namespace {

using amiom::test::bf16_to_float;
using amiom::test::CompareMode;
using amiom::test::cosine_sim;
using amiom::test::float_to_bf16_rne;
using amiom::test::kDefaultTieTol;
using amiom::test::kl_divergence;
using amiom::test::load_ids_json;
using amiom::test::max_abs;
using amiom::test::PromptIds;
using amiom::test::RefDump;
using amiom::test::rel_l2;
using amiom::test::should_inject_point;
using amiom::test::TempDir;
using amiom::test::top1_match;
using amiom::test::topk_check_mod_ties;
using amiom::test::topk_equal_mod_ties;

struct TensorSpec {
    std::string name;
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::vector<std::byte> bytes;
};

template <class T>
std::vector<std::byte> pack_vec(std::initializer_list<T> vals) {
    std::vector<std::byte> out(vals.size() * sizeof(T));
    std::size_t off = 0;
    for (const T& v : vals) {
        std::memcpy(out.data() + off, &v, sizeof(T));
        off += sizeof(T);
    }
    return out;
}

std::filesystem::path write_safetensors(
    const std::filesystem::path& path,
    const std::vector<TensorSpec>& tensors,
    const std::map<std::string, std::string>& meta = {},
    bool pad_header_to_8 = true) {
    nlohmann::json hdr = nlohmann::json::object();
    if (!meta.empty()) {
        nlohmann::json m = nlohmann::json::object();
        for (const auto& [k, v] : meta) {
            m[k] = v;
        }
        hdr["__metadata__"] = std::move(m);
    }
    std::size_t off = 0;
    for (const auto& t : tensors) {
        nlohmann::json entry;
        entry["dtype"] = t.dtype;
        entry["shape"] = t.shape;
        entry["data_offsets"] = nlohmann::json::array({off, off + t.bytes.size()});
        hdr[t.name] = std::move(entry);
        off += t.bytes.size();
    }
    std::string hdr_str = hdr.dump();
    if (pad_header_to_8) {
        while ((8u + hdr_str.size()) % 8u != 0u) {
            hdr_str.push_back(' ');
        }
    }
    const std::uint64_t hdr_len = hdr_str.size();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    REQUIRE(f.good());
    f.write(reinterpret_cast<const char*>(&hdr_len), 8);
    f.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& t : tensors) {
        if (!t.bytes.empty()) {
            f.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
        }
    }
    f.flush();
    REQUIRE(f.good());
    return path;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("RefDump reads all supported dtypes and metadata via mmap") {
        TempDir tmp;
        const auto p = write_safetensors(
            tmp.path("all_dtypes.safetensors"),
            {
                {"a_i64", "I64", {2}, pack_vec<std::int64_t>({-10, 42})},
                {"b_f32", "F32", {2}, pack_vec<float>({1.5f, -2.25f})},
                {"c_i32", "I32", {2}, pack_vec<std::int32_t>({7, -1})},
                {"d_bf16", "BF16", {2}, pack_vec<std::uint16_t>({float_to_bf16_rne(3.0f), float_to_bf16_rne(-0.5f)})},
                {"e_u8", "U8", {3}, pack_vec<std::uint8_t>({1, 2, 255})},
                {"f_bool", "BOOL", {2}, pack_vec<std::uint8_t>({0, 1})},
                {"g_fp8", "F8_E4M3", {2}, pack_vec<std::uint8_t>({0x38, 0x40})},
                {"h_e8m0", "F8_E8M0", {2}, pack_vec<std::uint8_t>({127, 128})},
                {"i_i8", "I8", {2}, pack_vec<std::int8_t>({-128, 127})},
                {"j_empty", "BF16", {0, 4}, {}},
            },
            {{"source", "golden"}, {"layer", "1"}});

        RefDump dump = RefDump::open(p);
        CHECK(dump.path() == p);
        CHECK(dump.has("a_i64"));
        CHECK_FALSE(dump.has("missing"));
        CHECK(dump.names().size() == 10u);
        CHECK(dump.has_metadata("source"));
        CHECK_FALSE(dump.has_metadata("nope"));
        CHECK(dump.metadata("source") == "golden");
        CHECK(dump.metadata("layer") == "1");

        CHECK(dump.dtype("a_i64") == "I64");
        CHECK(dump.shape("a_i64") == std::vector<std::int64_t>{2});
        auto i64s = dump.data<std::int64_t>("a_i64");
        REQUIRE(i64s.size() == 2u);
        CHECK(i64s[0] == -10);
        CHECK(i64s[1] == 42);

        auto f32s = dump.data<float>("b_f32");
        REQUIRE(f32s.size() == 2u);
        CHECK(f32s[0] == doctest::Approx(1.5f));
        CHECK(f32s[1] == doctest::Approx(-2.25f));

        auto i32s = dump.data<std::int32_t>("c_i32");
        REQUIRE(i32s.size() == 2u);
        CHECK(i32s[0] == 7);
        CHECK(i32s[1] == -1);

        auto bf16s = dump.data<std::uint16_t>("d_bf16");
        REQUIRE(bf16s.size() == 2u);
        CHECK(bf16_to_float(bf16s[0]) == doctest::Approx(3.0f));
        CHECK(bf16_to_float(bf16s[1]) == doctest::Approx(-0.5f));

        CHECK(dump.data<std::uint8_t>("e_u8")[2] == 255);
        CHECK(dump.data<std::uint8_t>("f_bool")[1] == 1);
        CHECK(dump.data<std::uint8_t>("g_fp8")[0] == 0x38);
        CHECK(dump.data<std::uint8_t>("h_e8m0")[1] == 128);
        CHECK(dump.data<std::int8_t>("i_i8")[0] == -128);
        CHECK(dump.data<std::uint16_t>("j_empty").empty());
    }

    TEST_CASE("RefDump::open_all opens multiple dumps in order") {
        TempDir tmp;
        const auto p0 = write_safetensors(tmp.path("a.safetensors"), {{"x", "F32", {1}, pack_vec<float>({1.0f})}});
        const auto p1 = write_safetensors(tmp.path("b.safetensors"), {{"x", "F32", {1}, pack_vec<float>({2.0f})}});
        const auto p2 = write_safetensors(tmp.path("c.safetensors"), {{"x", "F32", {1}, pack_vec<float>({3.0f})}});

        auto dumps = RefDump::open_all({p0, p1, p2}, 2);
        REQUIRE(dumps.size() == 3u);
        CHECK(dumps[0].data<float>("x")[0] == doctest::Approx(1.0f));
        CHECK(dumps[1].data<float>("x")[0] == doctest::Approx(2.0f));
        CHECK(dumps[2].data<float>("x")[0] == doctest::Approx(3.0f));
    }

    TEST_CASE("RefDump errors always report file path and tensor name") {
        TempDir tmp;

        // Missing file
        const std::filesystem::path missing = tmp.path("no_such_file.safetensors");
        try {
            (void)RefDump::open(missing);
            FAIL("expected exception");
        } catch (const std::runtime_error& e) {
            CHECK(std::string(e.what()).find(missing.string()) != std::string::npos);
        }

        // Truncated file (< 8 bytes)
        const std::filesystem::path tiny = tmp.path("tiny.safetensors");
        {
            std::ofstream f(tiny, std::ios::binary);
            f.write("1234", 4);
        }
        try {
            (void)RefDump::open(tiny);
            FAIL("expected exception");
        } catch (const std::runtime_error& e) {
            CHECK(std::string(e.what()).find(tiny.string()) != std::string::npos);
        }

        // Dtype mismatch and missing tensor
        const auto valid =
            write_safetensors(tmp.path("valid.safetensors"), {{"w", "BF16", {2}, pack_vec<std::uint16_t>({0, 0})}});
        RefDump dump = RefDump::open(valid);
        try {
            (void)dump.data<float>("w");
            FAIL("expected dtype mismatch");
        } catch (const std::runtime_error& e) {
            const std::string msg = e.what();
            CHECK(msg.find(valid.string()) != std::string::npos);
            CHECK(msg.find('w') != std::string::npos);
        }
        try {
            (void)dump.dtype("absent_tensor");
            FAIL("expected out_of_range");
        } catch (const std::out_of_range& e) {
            const std::string msg = e.what();
            CHECK(msg.find(valid.string()) != std::string::npos);
            CHECK(msg.find("absent_tensor") != std::string::npos);
        }

        // Alignment check: 1-byte U8 followed by 4-byte F32 -> F32 offset is odd -> unaligned
        const auto unaligned = write_safetensors(
            tmp.path("unaligned.safetensors"),
            {
                {"pad", "U8", {1}, pack_vec<std::uint8_t>({0})},
                {"bad_f32", "F32", {1}, pack_vec<float>({1.0f})},
            });
        RefDump udump = RefDump::open(unaligned);
        try {
            (void)udump.data<float>("bad_f32");
            FAIL("expected alignment error");
        } catch (const std::runtime_error& e) {
            const std::string msg = e.what();
            CHECK(msg.find(unaligned.string()) != std::string::npos);
            CHECK(msg.find("bad_f32") != std::string::npos);
        }

        // Out-of-bounds data_offsets
        const std::filesystem::path bad_off = tmp.path("bad_off.safetensors");
        {
            const std::string hdr = R"({"oops":{"dtype":"F32","shape":[1],"data_offsets":[0,16]}})";
            const std::uint64_t len = hdr.size();
            std::ofstream f(bad_off, std::ios::binary);
            f.write(reinterpret_cast<const char*>(&len), 8);
            f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
            const float z = 0.0f;
            f.write(reinterpret_cast<const char*>(&z), 4);
        }
        try {
            (void)RefDump::open(bad_off);
            FAIL("expected bounds error");
        } catch (const std::runtime_error& e) {
            const std::string msg = e.what();
            CHECK(msg.find(bad_off.string()) != std::string::npos);
            CHECK(msg.find("oops") != std::string::npos);
        }
    }

    TEST_CASE("load_ids_json parses prompt and decode sequences") {
        TempDir tmp;
        const std::filesystem::path p = tmp.path("ids.json");
        {
            std::ofstream f(p);
            f << R"({"prompt":[0,12,345],"decode":[99,100,101]})";
        }
        const PromptIds ids = load_ids_json(p);
        CHECK(ids.prompt == std::vector<std::int32_t>{0, 12, 345});
        CHECK(ids.decode == std::vector<std::int32_t>{99, 100, 101});
    }

    TEST_CASE("float64 metrics match analytic worked values") {
        // rel_l2 & max_abs
        const std::vector<float> a{1.0f, 5.0f};
        const std::vector<float> g{1.0f, 1.0f};
        CHECK(rel_l2(a, g) == doctest::Approx(4.0 / std::sqrt(2.0)).epsilon(1e-12));
        CHECK(max_abs(a, g) == doctest::Approx(4.0).epsilon(1e-12));
        const std::vector<float> z{0.0f, 0.0f};
        CHECK(rel_l2(z, z) == 0.0);
        CHECK(std::isinf(rel_l2(a, z)));

        // cosine_sim
        const std::vector<float> v1{3.0f, 4.0f};
        const std::vector<float> v2{6.0f, 8.0f};
        const std::vector<float> v3{-4.0f, 3.0f};
        const std::vector<float> v4{-3.0f, -4.0f};
        CHECK(cosine_sim(v1, v2) == doctest::Approx(1.0).epsilon(1e-12));
        CHECK(cosine_sim(v1, v3) == doctest::Approx(0.0).epsilon(1e-12));
        CHECK(cosine_sim(v1, v4) == doctest::Approx(-1.0).epsilon(1e-12));
        CHECK(cosine_sim(z, z) == 1.0);

        // kl_divergence(golden || actual):
        // golden = [0, 0] -> p = [0.5, 0.5]
        // actual = [ln(3), 0] -> q = [0.75, 0.25]
        // KL(p || q) = 0.5*ln(2/3) + 0.5*ln(2) = 0.5*ln(4/3)
        const std::vector<float> g_log{0.0f, 0.0f};
        const std::vector<float> a_log{std::log(3.0f), 0.0f};
        const double expected_kl = 0.5 * std::log(4.0 / 3.0);
        CHECK(kl_divergence(g_log, g_log) == doctest::Approx(0.0).epsilon(1e-12));
        CHECK(kl_divergence(g_log, a_log) == doctest::Approx(expected_kl).epsilon(1e-6));

        // Shift invariance (large logit offset stability)
        const std::vector<float> g_shifted{10000.0f, 10000.0f};
        const std::vector<float> a_shifted{10000.0f + std::log(3.0f), 10000.0f};
        CHECK(kl_divergence(g_shifted, a_shifted) == doctest::Approx(expected_kl).epsilon(1e-3));

        // top1_match with lowest-ID tie breaking
        CHECK(top1_match(std::vector<float>{1.0f, 1.0f, 0.5f}, std::vector<float>{2.0f, 1.5f, 0.0f}));
        CHECK_FALSE(top1_match(std::vector<float>{0.5f, 1.0f, 1.0f}, std::vector<float>{1.0f, 1.0f, 0.5f}));

        // Leading NaN / interior NaN / Inf must never silently match token 0 (R1-6)
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        CHECK(amiom::test::argmax_lowest_tie(std::vector<float>{qnan, 1.0f, 2.0f}) < 0);
        CHECK(amiom::test::argmax_lowest_tie(std::vector<float>{1.0f, qnan, 2.0f}) < 0);
        CHECK_FALSE(top1_match(std::vector<float>{qnan, 1.0f, 0.5f}, std::vector<float>{2.0f, 1.5f, 0.0f}));
        CHECK_FALSE(top1_match(std::vector<float>{qnan, qnan, qnan}, std::vector<float>{2.0f, 1.5f, 0.0f}));
        CHECK_FALSE(top1_match(std::vector<float>{qnan, 1.0f}, std::vector<float>{qnan, 1.0f}));
        CHECK_FALSE(top1_match(std::vector<float>{inf, 1.0f}, std::vector<float>{2.0f, 1.0f}));
    }

    TEST_CASE("topk_equal_mod_ties handles exact sets, ties, TIE_TOL, and untied mismatches") {
        const std::vector<float> scores{10.0f, 5.0f, 5.0f, 4.96f, 1.0f};

        // Exact match modulo order and -1 padding
        CHECK(topk_equal_mod_ties(
            std::vector<std::int32_t>{1, 0, -1}, std::vector<std::int32_t>{0, 1, -1}, scores, 0.0f));

        // Exact tie between idx 1 (5.0) and idx 2 (5.0)
        const auto exact_tie =
            topk_check_mod_ties(std::vector<std::int32_t>{0, 2}, std::vector<std::int32_t>{0, 1}, scores, 0.0f);
        CHECK(exact_tie.equal);
        CHECK_FALSE(exact_tie.exact);
        CHECK(exact_tie.max_gap == 0.0);

        // Near tie within TIE_TOL = 1e-2 * max(|scores|) = 0.10: idx 3 has score 4.96 (gap = 0.04 <= 0.10)
        CHECK(topk_equal_mod_ties(
            std::vector<std::int32_t>{0, 3}, std::vector<std::int32_t>{0, 1}, scores, kDefaultTieTol));
        CHECK_FALSE(
            topk_equal_mod_ties(std::vector<std::int32_t>{0, 3}, std::vector<std::int32_t>{0, 1}, scores, 0.0f));

        // Untied mismatch outside TIE_TOL: idx 4 has score 1.0 (gap = 4.0 > 0.10)
        const auto mismatch = topk_check_mod_ties(
            std::vector<std::int32_t>{0, 4}, std::vector<std::int32_t>{0, 1}, scores, kDefaultTieTol);
        CHECK_FALSE(mismatch.equal);
        CHECK(mismatch.max_gap == doctest::Approx(4.0).epsilon(1e-6));

        // Cardinality mismatch fails
        CHECK_FALSE(topk_equal_mod_ties(
            std::vector<std::int32_t>{0, -1}, std::vector<std::int32_t>{0, 1}, scores, kDefaultTieTol));
    }

    TEST_CASE("CompareMode injection policy matches Chain, PerLayer, and Forced") {
        // Chain injects every captured point
        CHECK(should_inject_point(CompareMode::Chain, 0, "attn.x", false));
        CHECK(should_inject_point(CompareMode::Chain, 1, "engram.kv", true));
        CHECK(should_inject_point(CompareMode::Chain, 2, "router.picks", false));

        // PerLayer injects discrete choices + layer inputs (engram.in on engram layers, in on non-engram) +
        // attn.pre_mix
        CHECK(should_inject_point(CompareMode::PerLayer, 0, "in", false));
        CHECK(should_inject_point(CompareMode::PerLayer, 0, "attn.pre_mix", false));
        CHECK(should_inject_point(CompareMode::PerLayer, 0, "attn.topk", false));
        CHECK(should_inject_point(CompareMode::PerLayer, 0, "router.picks", false));
        CHECK_FALSE(should_inject_point(CompareMode::PerLayer, 0, "attn.x", false));
        CHECK_FALSE(should_inject_point(CompareMode::PerLayer, 0, "out", false));

        CHECK(should_inject_point(CompareMode::PerLayer, 1, "engram.in", true));
        CHECK_FALSE(should_inject_point(CompareMode::PerLayer, 1, "in", true));
        CHECK(should_inject_point(CompareMode::PerLayer, 1, "attn.pre_mix", true));

        // Forced injects only discrete choices attn.topk and router.picks
        CHECK(should_inject_point(CompareMode::Forced, 2, "attn.topk", false));
        CHECK(should_inject_point(CompareMode::Forced, 2, "router.picks", false));
        CHECK_FALSE(should_inject_point(CompareMode::Forced, 2, "in", false));
        CHECK_FALSE(should_inject_point(CompareMode::Forced, 2, "engram.in", true));
        CHECK_FALSE(should_inject_point(CompareMode::Forced, 2, "attn.pre_mix", false));
    }

}  // TEST_SUITE("host")

TEST_SUITE("device") {
    TEST_CASE("RefCompareDriver make_hook exercises Chain, PerLayer, and Forced modes on GPU tensors") {
        TempDir tmp;
        // Golden L0: attn.x [2, 4] F32, in [2, 4] F32, router.picks [2, 2] I64
        const auto p0 = write_safetensors(
            tmp.path("L00.safetensors"),
            {
                {"in", "F32", {2, 4}, pack_vec<float>({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f})},
                {"attn.x", "F32", {2, 4}, pack_vec<float>({10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f, 70.0f, 80.0f})},
                {"router.picks", "I64", {2, 2}, pack_vec<std::int64_t>({1, 3, 2, 0})},
            });
        RefDump d0 = RefDump::open(p0);
        amiom::Device dev(0);

        auto run_mode = [&](CompareMode mode) {
            amiom::test::RefCompareDriver drv;
            drv.mode = mode;
            amiom::test::RefCompareDriver::StepContext sc{};
            sc.layer_dumps = {&d0};
            sc.active_rows = 2u;
            drv.begin_step(std::move(sc));
            auto hook = drv.make_hook();

            amiom::Tensor t_in = amiom::Tensor::from_vector<float>(
                std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
                amiom::Shape{2u, 4u},
                amiom::DataType::F32,
                dev,
                &dev.compute_stream());
            amiom::Tensor t_ax = amiom::Tensor::from_vector<float>(
                std::vector<float>{9.0f, 19.0f, 29.0f, 39.0f, 49.0f, 59.0f, 69.0f, 79.0f},
                amiom::Shape{2u, 4u},
                amiom::DataType::F32,
                dev,
                &dev.compute_stream());
            amiom::Tensor t_rp = amiom::Tensor::from_vector<std::int32_t>(
                std::vector<std::int32_t>{0, 1, 2, 3},
                amiom::Shape{2u, 2u},
                amiom::DataType::I32,
                dev,
                &dev.compute_stream());
            dev.compute_stream().synchronize();

            hook.on_point(0, "in", t_in);
            hook.on_point_mut(0, "in", t_in);
            hook.on_point(0, "attn.x", t_ax);
            hook.on_point_mut(0, "attn.x", t_ax);
            hook.on_point(0, "router.picks", t_rp);
            hook.on_point_mut(0, "router.picks", t_rp);

            REQUIRE(drv.results.size() == 3u);
            CHECK(drv.results[0].point == "in");
            CHECK(drv.results[0].rel_l2_val == doctest::Approx(1.0).epsilon(1e-6));
            CHECK(drv.results[1].point == "attn.x");
            CHECK(drv.results[2].point == "router.picks");
            CHECK(drv.results[2].set_rows == 2u);
            CHECK(drv.results[2].set_untied == 2u);

            const auto in_after = amiom::test::RefCompareDriver::download_tensor_as_float(t_in, 2u);
            const auto ax_after = amiom::test::RefCompareDriver::download_tensor_as_float(t_ax, 2u);
            std::vector<std::int32_t> rp_after(4u);
            amiom::copy_to_host(
                dev.compute_stream(), t_rp, std::as_writable_bytes(std::span<std::int32_t>{rp_after}), true);

            // router.picks is injected in all three modes
            CHECK(rp_after == std::vector<std::int32_t>{1, 3, 2, 0});
            if (mode == CompareMode::Chain) {
                CHECK(in_after[0] == doctest::Approx(1.0f));
                CHECK(ax_after[0] == doctest::Approx(10.0f));
            } else if (mode == CompareMode::PerLayer) {
                CHECK(in_after[0] == doctest::Approx(1.0f));
                CHECK(ax_after[0] == doctest::Approx(9.0f));  // not injected in PerLayer
            } else {
                CHECK(in_after[0] == doctest::Approx(0.0f));  // not injected in Forced
                CHECK(ax_after[0] == doctest::Approx(9.0f));
            }
        };

        run_mode(CompareMode::Chain);
        run_mode(CompareMode::PerLayer);
        run_mode(CompareMode::Forced);
    }

    TEST_CASE("RefCompareDriver accumulates tiled indexer.score, resolves index_source, and checks window parity") {
        TempDir tmp;
        // L0 (index source) has tiled indexer.score [3, 4], no golden indexer.score needed for L1 reuse;
        // L0 also checks golden indexer.score once all tiles finish.
        const std::vector<float> scores{
            10.0f,
            5.0f,
            4.96f,
            1.0f,  // row 0: idx 1 (5.0) & idx 2 (4.96) tie within 1e-2 * 10 = 0.1
            10.0f,
            5.0f,
            5.0f,
            1.0f,  // row 1: exact tie between 1 and 2
            10.0f,
            8.0f,
            2.0f,
            1.0f,  // row 2: no tie
        };
        const auto p0 = write_safetensors(
            tmp.path("L00.safetensors"),
            {
                {"indexer.score",
                 "F32",
                 {3, 4},
                 pack_vec<float>({10.0f, 5.0f, 4.96f, 1.0f, 10.0f, 5.0f, 5.0f, 1.0f, 10.0f, 8.0f, 2.0f, 1.0f})},
            });
        // L1 reuses L0's index_source. Window cols = 2, comp cols = 2, golden_window_offset = 10, amiom_offset = 100.
        const auto p1 = write_safetensors(
            tmp.path("L01.safetensors"),
            {
                {"attn.topk",
                 "I32",
                 {3, 4},
                 pack_vec<std::int32_t>({
                     0,
                     -1,
                     10,
                     11,  // row 0: win={0}, comp={0,1}
                     0,
                     1,
                     10,
                     11,  // row 1: win={0,1}, comp={0,1}
                     1,
                     2,
                     10,
                     11,  // row 2: win={1,2}, comp={0,1}
                 })},
            });
        RefDump d0 = RefDump::open(p0);
        RefDump d1 = RefDump::open(p1);
        amiom::Device dev(0);

        amiom::test::RefCompareDriver drv;
        drv.mode = CompareMode::Forced;
        amiom::test::RefCompareDriver::StepContext sc{};
        sc.layer_dumps = {&d0, &d1};
        sc.active_rows = 3u;
        sc.step_start_pos = 0;
        sc.amiom_window_cols = 2u;
        sc.golden_window_cols = 2u;
        sc.golden_window_offset = 10;
        sc.amiom_window_ring_slots = 8u;
        sc.amiom_window_ring_base = 0;
        sc.amiom_window_offset_for_layer = [](int) { return 100; };
        sc.index_source_for_layer = [](int) { return 0; };  // L1 reuses L0!
        drv.begin_step(std::move(sc));
        auto hook = drv.make_hook();

        // Feed L0 indexer.score in two tiles: [2, 4] then [1, 4]
        amiom::Tensor tile0 = amiom::Tensor::from_vector<float>(
            std::vector<float>(scores.begin(), scores.begin() + 8),
            amiom::Shape{2u, 4u},
            amiom::DataType::F32,
            dev,
            &dev.compute_stream());
        amiom::Tensor tile1 = amiom::Tensor::from_vector<float>(
            std::vector<float>(scores.begin() + 8, scores.end()),
            amiom::Shape{1u, 4u},
            amiom::DataType::F32,
            dev,
            &dev.compute_stream());
        dev.compute_stream().synchronize();

        hook.on_point(0, "indexer.score", tile0);
        CHECK(drv.results.empty());  // not yet complete until second tile arrives
        hook.on_point(0, "indexer.score", tile1);
        REQUIRE(drv.results.size() == 1u);
        CHECK(drv.results[0].point == "indexer.score");
        CHECK(drv.results[0].rel_l2_val == doctest::Approx(0.0).epsilon(1e-7));
        CHECK(drv.cached_indexer_scores.count(0) == 1u);

        // Now L1 fires attn.topk with tie on rows 0 & 1 (idx 2 instead of idx 1) and exact row 2.
        amiom::Tensor topk_ok = amiom::Tensor::from_vector<std::int32_t>(
            std::vector<std::int32_t>{
                0,
                -1,
                100,
                102,  // row 0: near-tie resolved via L0's cached scores!
                0,
                1,
                100,
                102,  // row 1: exact tie resolved via L0's cached scores!
                1,
                2,
                100,
                101,  // row 2: exact match
            },
            amiom::Shape{3u, 4u},
            amiom::DataType::I32,
            dev,
            &dev.compute_stream());
        dev.compute_stream().synchronize();

        hook.on_point(1, "attn.topk", topk_ok);
        REQUIRE(drv.results.size() == 2u);
        CHECK(drv.results[1].point == "attn.topk");
        CHECK(drv.results[1].set_rows == 3u);
        CHECK(drv.results[1].set_unequal == 2u);
        CHECK(drv.results[1].set_untied == 0u);  // both ties resolved through index_source L0

        // Inject golden attn.topk back into topk_ok and verify translated offset (100 + (11 - 10) = 101)
        hook.on_point_mut(1, "attn.topk", topk_ok);
        std::vector<std::int32_t> injected(12u);
        amiom::copy_to_host(
            dev.compute_stream(), topk_ok, std::as_writable_bytes(std::span<std::int32_t>{injected}), true);
        CHECK(injected[2] == 100);
        CHECK(injected[3] == 101);
        CHECK(injected[6] == 100);
        CHECK(injected[7] == 101);

        // Corrupt a window column on row 2 (slot 5 instead of slot 2) -> must be flagged as untied!
        amiom::Tensor topk_bad_win = amiom::Tensor::from_vector<std::int32_t>(
            std::vector<std::int32_t>{
                0, -1, 100, 101, 0, 1, 100, 101, 1, 5, 100, 101,  // wrong window column!
            },
            amiom::Shape{3u, 4u},
            amiom::DataType::I32,
            dev,
            &dev.compute_stream());
        dev.compute_stream().synchronize();
        hook.on_point(1, "attn.topk", topk_bad_win);
        REQUIRE(drv.results.size() == 3u);
        CHECK(drv.results[2].set_untied == 1u);
    }

    TEST_CASE("RefCompareDriver fails loudly on shape/row mismatches instead of returning silently") {
        TempDir tmp;
        const auto p0 = write_safetensors(
            tmp.path("L00.safetensors"),
            {
                {"attn.x", "F32", {2, 4}, pack_vec<float>({1, 2, 3, 4, 5, 6, 7, 8})},
                {"attn.topk", "I32", {2, 5}, pack_vec<std::int32_t>({0, -1, 10, 11, 12, 0, 1, 10, 11, 12})},
            });
        RefDump d0 = RefDump::open(p0);
        amiom::Device dev(0);

        amiom::test::RefCompareDriver drv;
        drv.mode = CompareMode::Chain;
        amiom::test::RefCompareDriver::StepContext sc{};
        sc.layer_dumps = {&d0};
        sc.active_rows = 2u;
        sc.amiom_window_cols = 2u;
        sc.golden_window_cols = 2u;
        sc.golden_window_offset = 10;
        drv.begin_step(std::move(sc));
        auto hook = drv.make_hook();

        // Wrong column count for float tensor -> throws std::runtime_error
        amiom::Tensor bad_cols = amiom::Tensor::from_vector<float>(
            std::vector<float>(12u, 0.0f), amiom::Shape{2u, 6u}, amiom::DataType::F32, dev, &dev.compute_stream());
        dev.compute_stream().synchronize();
        CHECK_THROWS_AS(hook.on_point(0, "attn.x", bad_cols), std::runtime_error);

        // Golden attn.topk has 3 valid compressed cols, device only has 2 -> inject throws std::runtime_error
        amiom::Tensor small_topk = amiom::Tensor::from_vector<std::int32_t>(
            std::vector<std::int32_t>(8u, -1), amiom::Shape{2u, 4u}, amiom::DataType::I32, dev, &dev.compute_stream());
        dev.compute_stream().synchronize();
        CHECK_THROWS_AS(hook.on_point_mut(0, "attn.topk", small_topk), std::runtime_error);

        // golden_row_offset out of range -> throws std::runtime_error
        drv.ctx.golden_row_offset = 1u;
        amiom::Tensor ok_cols = amiom::Tensor::from_vector<float>(
            std::vector<float>(8u, 0.0f), amiom::Shape{2u, 4u}, amiom::DataType::F32, dev, &dev.compute_stream());
        dev.compute_stream().synchronize();
        CHECK_THROWS_AS(hook.on_point(0, "attn.x", ok_cols), std::runtime_error);
    }

    TEST_CASE("RefCompareDriver::inject_per_layer_kv_caches uses index_k_packed chunking and args dims") {
        TempDir tmp;
        // Minimal 2-layer config: L0 window-only, L1 ratio-1 KV source (head_dim=512, index_head_dim=128)
        amiom::model::ModelArgs args{};
        args.vocab_size = 64;
        args.dim = 128;
        args.n_layers = 2;
        args.head_dim = 512;
        args.index_head_dim = 128;
        args.window_size = 128;
        args.compress_ratios = {0, 1};
        args.kv_source_layers = {1};
        args.index_source_layers = {1};
        args.candidate_source_layer = -1;
        args.n_activated_experts = 1;
        args.n_routed_experts = 2;
        args.moe_inter_dim = 128;
        args.hc_mult = 4;
        args.n_heads = 4;
        args.q_lora_rank = 64;
        args.rope_head_dim = 32;
        args.o_groups = 1;
        args.o_lora_rank = 64;
        args.original_seq_len = 256;

        amiom::Device dev(0);
        amiom::model::KvCache kv(
            args,
            {&dev},
            amiom::model::KvCacheConfig{
                .world_size = 1,
                .max_sessions = 1,
                .context_length = 256,
                .chunk_tokens = 128,
                .mode = amiom::model::KvMode::CompactFp4Fp8,
            });

        // Allocate scratches where compressed_packed has 8 rows, but index_k_packed only has 2 rows!
        // Previously inject_per_layer_kv_caches sized index_k chunks from compressed_packed (8 > 2) and crashed.
        std::vector<amiom::model::KvCacheScratch> scratches;
        auto sc = amiom::model::KvCacheScratch::allocate(dev, 8u, amiom::model::KvMode::CompactFp4Fp8);
        sc.index_k_packed = amiom::create_device_tensor(amiom::Shape{2u, 68u}, amiom::DataType::U8, dev);
        scratches.push_back(std::move(sc));

        // Golden dump with 5 rows (> index_k_packed capacity 2, <= compressed_packed capacity 8)
        constexpr std::size_t kRows = 5u;
        std::vector<std::uint16_t> ckv_bf16(kRows * 512u, float_to_bf16_rne(0.25f));
        std::vector<std::uint16_t> ik_bf16(kRows * 128u, float_to_bf16_rne(0.5f));
        std::vector<std::byte> ckv_bytes(ckv_bf16.size() * 2u);
        std::vector<std::byte> ik_bytes(ik_bf16.size() * 2u);
        std::memcpy(ckv_bytes.data(), ckv_bf16.data(), ckv_bytes.size());
        std::memcpy(ik_bytes.data(), ik_bf16.data(), ik_bytes.size());
        const auto p1 = write_safetensors(
            tmp.path("L01_kv.safetensors"),
            {
                {"cache.compress_kv", "BF16", {static_cast<std::int64_t>(kRows), 512}, std::move(ckv_bytes)},
                {"cache.index_k", "BF16", {static_cast<std::int64_t>(kRows), 128}, std::move(ik_bytes)},
            });
        RefDump d1 = RefDump::open(p1);

        CHECK_NOTHROW(amiom::test::RefCompareDriver::inject_per_layer_kv_caches(1, d1, kv, 1, scratches));
    }

}  // TEST_SUITE("device")
