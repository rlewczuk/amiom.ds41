// SPDX-License-Identifier: Apache-2.0

// Pure-host model smoke test (LABEL model, NEEDS AMIOM_MODEL, zero GPU locks):
// opens $AMIOM_MODEL (+ optional $AMIOM_ENGRAM_FILE and $AMIOM_DRAFTER_MODEL), validates
// GgufSet, ModelArgs, Tokenizer, HashPolicy, Engram tables, QuantFormatRegistry, inspect_mtp,
// and bounded UE8M0 <= 246 spot-checks.

#include <doctest/doctest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/engram/lookup.hpp"
#include "amiom/engram/policy.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/loader/mtp.hpp"
#include "amiom/loader/quant_format.hpp"
#include "amiom/loader/ue8m0.hpp"
#include "amiom/tokenizer.hpp"
#include "models/deepseek/constants.hpp"
#include "models/deepseek/dense/layer_table.hpp"
#include "models/deepseek/dense/model_args.hpp"

namespace {

std::optional<std::filesystem::path> env_path(const char* name) {
    const char* v = std::getenv(name);  // NOLINT(concurrency-mt-unsafe): test startup read
    if (v == nullptr || *v == '\0') {
        return std::nullopt;
    }
    return std::filesystem::path(v);
}

}  // namespace

TEST_SUITE("model") {
    TEST_CASE("model_loader_open: opens DeepSeek-V4.1-Flash GGUF with optional engram and drafter") {
        const auto model_path = env_path("AMIOM_MODEL");
        REQUIRE_MESSAGE(model_path.has_value(), "AMIOM_MODEL environment variable must be set");
        if (!(model_path)) {
            std::abort();
        }

        amiom::GgufSetOptions opts{};
        auto engram_path = env_path("AMIOM_ENGRAM_FILE");
        if (!engram_path.has_value()) {
            if (const auto data_dir = env_path("AMIOM_DATA_DIR"); data_dir.has_value()) {
                const auto candidate = *data_dir / "models/engram/deepseek-v4.1-flash-1214-engram-fp8.gguf";
                if (std::filesystem::exists(candidate)) {
                    engram_path = candidate;
                }
            }
        }
        if (engram_path.has_value()) {
            opts.engram_file = *engram_path;
        }

        const amiom::GgufSet set(*model_path, opts);
        CHECK(set.layers() == 40);
        CHECK(set.experts() == 384);
        CHECK(set.hidden_size() == 5120);
        CHECK(set.intermediate_size() == 2304);
        CHECK(set.has_engram_file() == engram_path.has_value());

        // 1. ModelArgs, MoeShape, LayerTable, SkipLayout
        const auto args = amiom::models::deepseek::ModelArgs::from_gguf(set.metadata());
        CHECK(args.vocab_size == 129280);
        CHECK(args.dim == 5120);
        CHECK(args.n_layers == 40);
        CHECK(args.n_routed_experts == 384);
        CHECK(args.n_activated_experts == 6);
        CHECK(args.moe_inter_dim == 2304);
        CHECK(args.engram_layer_ids == std::vector<int>{1, 14});
        const auto shape = amiom::models::deepseek::moe_shape_of(args);
        CHECK(shape.layers == 40);
        const auto skip = amiom::models::deepseek::skip_layout(args);
        CHECK(skip.source == 20);
        CHECK(skip.tail == 2414);
        const auto lt = amiom::models::deepseek::LayerTable::build(args, 131'072, 2048, 4);
        CHECK(lt.num_layers() == 40);

        // 2. Tokenizer
        const amiom::Tokenizer tok(set.metadata());
        CHECK(tok.vocab_size() == 129280);
        CHECK(tok.bos() == 0);
        CHECK(tok.eos() == 1);
        const std::string probe = "DeepSeek-V4.1-Flash 1214 smoke test!";
        const auto ids = tok.encode(probe);
        CHECK_FALSE(ids.empty());
        CHECK(tok.decode(ids) == probe);

        // 3. QuantFormatRegistry & expert_quant_histogram
        const auto& reg = amiom::QuantFormatRegistry::instance();
        const auto hist = set.expert_quant_histogram();
        std::uint32_t total_exp_tensors = 0;
        std::map<amiom::gguf::Type, std::uint32_t> counts;
        std::cout << "expert_quant_histogram (" << model_path->filename().string() << "):";
        for (const auto& [type, count] : hist) {
            total_exp_tensors += count;
            counts[type] = count;
            CHECK((reg.capabilities(type) & amiom::QuantCapability::kRoutedExpert) != 0);
            std::cout << ' ' << amiom::gguf::type_name(type) << '=' << count;
        }
        std::cout << '\n';
        CHECK(total_exp_tensors == 120);

        if (model_path->string().find("UD-IQ3_XXS") != std::string::npos) {
            using amiom::gguf::Type;
            CHECK(counts[Type::MXFP4] == 30);
            CHECK(counts[Type::IQ3_XXS] == 28);
            CHECK(counts[Type::Q3_K] == 28);
            CHECK(counts[Type::IQ2_S] == 20);
            CHECK(counts[Type::IQ2_XXS] == 6);
            CHECK(counts[Type::IQ2_XS] == 4);
            CHECK(counts[Type::IQ3_S] == 4);
            CHECK(counts.size() == 7);
        }

        // 4. Engram tables, HashPolicy, and bounded 1-row read + dequantize spot-check
        const auto engram_tables = set.engram_tables();
        CHECK(engram_tables[0].layer == 1);
        CHECK(engram_tables[0].rows == 384'006'168ULL);
        CHECK(engram_tables[0].external == engram_path.has_value());
        CHECK(engram_tables[1].layer == 14);
        CHECK(engram_tables[1].rows == 384'016'682ULL);
        CHECK(engram_tables[1].external == engram_path.has_value());
        if (model_path->string().find("UD-IQ3_XXS") != std::string::npos && !engram_path.has_value()) {
            CHECK(engram_tables[0].type == amiom::gguf::Type::Q6_K);
            CHECK(engram_tables[1].type == amiom::gguf::Type::Q6_K);
        }
        MESSAGE(
            "Engram table 0: type=" << amiom::gguf::type_name(engram_tables[0].type) << " row_bytes="
                                    << engram_tables[0].row_bytes << " external=" << engram_tables[0].external);

        const auto policy = amiom::engram::HashPolicy::open(set);
        REQUIRE(policy != nullptr);
        CHECK(policy->vocab() == 129280);

        amiom::engram::RowReader row_reader(set, amiom::engram::Config{.decode_readers = 1, .batch_readers = 1});
        const std::vector<std::uint32_t> sample_rows{0, 1, 42};
        std::vector<std::byte> raw_rows(sample_rows.size() * static_cast<std::size_t>(engram_tables[0].row_bytes));
        CHECK(row_reader.read(1, sample_rows, amiom::engram::Path::Decode, raw_rows) == sample_rows.size());
        if (engram_tables[0].type == amiom::gguf::Type::I8) {
            CHECK(amiom::scan_engram_rows_ue8m0(raw_rows).ok());
        }
        std::vector<amiom::BFloat16> deq(static_cast<std::size_t>(amiom::engram::kRowValues));
        amiom::engram::dequantize_engram_row(
            engram_tables[0].type,
            std::span(raw_rows).first(static_cast<std::size_t>(engram_tables[0].row_bytes)),
            deq);
        for (const auto& v : deq) {
            CHECK(std::isfinite(v.to_float()));
        }

        // 5. Bounded UE8M0 <= 246 spot-check on up to 2 MXFP4 expert slices
        int checked_mxfp4 = 0;
        for (int l = 0; l < set.layers() && checked_mxfp4 < 2; ++l) {
            for (const auto m : {amiom::Matrix::gate, amiom::Matrix::up, amiom::Matrix::down}) {
                if (set.expert_type(l, m) == amiom::gguf::Type::MXFP4) {
                    const auto res = amiom::validate_mxfp4_tensor_ue8m0(set, l, m, 0);
                    CHECK(res.ok());
                    CHECK(res.max_scale <= amiom::kMaxSafeUe8m0);
                    ++checked_mxfp4;
                    break;
                }
            }
        }
        CHECK(checked_mxfp4 > 0);

        // 6. Embedded MTP inspection on main model
        const auto main_mtp = amiom::inspect_mtp(set);
        if (main_mtp.present) {
            CHECK(main_mtp.num_stages == 3);
            CHECK(main_mtp.target_layer_ids == std::vector<int>{37, 38, 39});
        }

        // 7. Optional standalone --drafter MTP inspection
        if (const auto drafter_path = env_path("AMIOM_DRAFTER_MODEL"); drafter_path.has_value()) {
            const amiom::gguf::Reader drafter(*drafter_path);
            const auto d_mtp = amiom::inspect_mtp(drafter);
            CHECK(d_mtp.present);
            CHECK(d_mtp.standalone);
            CHECK(d_mtp.num_stages == 3);
            CHECK(d_mtp.target_layer_ids == std::vector<int>{37, 38, 39});
            CHECK(d_mtp.has_enc_output_norm);
            CHECK(d_mtp.has_fc);
            CHECK(d_mtp.has_confidence_head);
            CHECK(d_mtp.has_markov_w1);
            CHECK(d_mtp.has_markov_w2);
            CHECK(d_mtp.has_output_norm);
            REQUIRE(d_mtp.stages.size() == 3);
            for (std::uint32_t s = 0; s < 3; ++s) {
                CHECK(d_mtp.stages[s].stage == s);
                CHECK(d_mtp.stages[s].expert_count == 128);
                CHECK(d_mtp.stages[s].gate_type == amiom::gguf::Type::MXFP4);
                CHECK(d_mtp.stages[s].up_type == amiom::gguf::Type::MXFP4);
                CHECK(d_mtp.stages[s].down_type == amiom::gguf::Type::MXFP4);
            }
        }
    }
}
