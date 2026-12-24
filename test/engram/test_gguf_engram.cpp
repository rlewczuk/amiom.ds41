// SPDX-License-Identifier: Apache-2.0

// Engram host tests over synthetic single-file, multi-shard, embedded, external --engram-file,
// and Unsloth --ple GGUFs (native 264 B I8 + GGML Q8_0 / Q6_K / IQ4_NL), plus zero-alloc steady-state Lookup.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "alloc_hook.hpp"
#include "amiom/bf16.hpp"
#include "amiom/engram/lookup.hpp"
#include "amiom/engram/policy.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "gguf_writer.hpp"
#include "temp_dir.hpp"

using namespace amiom::engram;
using amiom::BFloat16;
using amiom::GgufSet;
using amiom::GgufSetOptions;
using amiom::dense::Logits;
using amiom::dense::Mode;
using amiom::dense::Step;
using amiom::gguf::Type;
using amiom::test::GgufWriter;
using amiom::test::TempDir;

namespace {

template <class T>
std::vector<std::byte> to_bytes(std::span<const T> values) {
    std::vector<std::byte> out(values.size() * sizeof(T));
    if (!out.empty()) {
        std::memcpy(out.data(), values.data(), out.size());
    }
    return out;
}

template <typename E, typename F>
bool throws_naming(F&& f, std::string_view what) {
    try {
        f();
    } catch (const E& e) {
        INFO(e.what());
        return std::string_view(e.what()).find(what) != std::string_view::npos;
    }
    return false;
}

std::vector<std::byte> make_native_table_bytes(int layer, std::uint64_t rows) {
    std::vector<std::byte> bytes(rows * kRowBytes);
    for (std::uint64_t r = 0; r < rows; ++r) {
        std::byte* row = bytes.data() + r * kRowBytes;
        for (std::uint64_t c = 0; c < kRowBytes; ++c) {
            if (c < 256) {
                const std::uint64_t mix = r * 37U + c * 13U + static_cast<std::uint64_t>(layer) * 7U;
                auto v = static_cast<std::uint8_t>(mix & 0x7EU);
                if (((r + c) & 1U) != 0U) {
                    v |= 0x80U;
                }
                row[c] = static_cast<std::byte>(v);
            } else {
                row[c] = static_cast<std::byte>(120U + ((r + c + static_cast<std::uint64_t>(layer)) % 15U));
            }
        }
    }
    return bytes;
}

std::vector<std::byte> make_q8_0_table_bytes(int layer, std::uint64_t rows) {
    constexpr std::size_t kRowB = 272;  // 8 * 34
    std::vector<std::byte> bytes(rows * kRowB, std::byte{0});
    const std::uint16_t fp16_quarter = 0x3400u;  // 0.25 in fp16
    for (std::uint64_t r = 0; r < rows; ++r) {
        std::byte* row = bytes.data() + r * kRowB;
        for (std::size_t b = 0; b < 8; ++b) {
            std::byte* blk = row + b * 34;
            std::memcpy(blk, &fp16_quarter, sizeof fp16_quarter);
            for (std::size_t i = 0; i < 32; ++i) {
                const auto q = static_cast<std::int8_t>(static_cast<int>((r * 7 + b * 5 + i + layer) % 61) - 30);
                blk[2 + i] = static_cast<std::byte>(static_cast<std::uint8_t>(q));
            }
        }
    }
    return bytes;
}

struct SyntheticSpec {
    bool present = true;
    bool emit_present = true;
    std::vector<std::int32_t> layer_ids = {1, 14};
    std::vector<std::int32_t> num_embeddings = {64, 80};
    std::uint32_t head_dim = 256;
    std::uint32_t n_heads = 8;
    std::uint32_t max_ngram_size = 4;
    std::uint32_t pad_token_id = 2;
    std::uint32_t vocab = 32;
    bool multi_shard = false;
    bool bad_prime = false;
};

struct SyntheticData {
    std::vector<std::int32_t> token_map;
    std::vector<std::int64_t> primes;
    std::vector<std::int64_t> offsets;
    std::vector<std::int64_t> multipliers;
    std::vector<std::vector<std::byte>> tables;
    std::filesystem::path entry_path;
};

void add_minimal_model_base(GgufWriter& w) {
    w.set_alignment(4096);
    w.add_string("general.architecture", "deepseek41");
    w.add_u32("deepseek41.block_count", 1);
    w.add_u32("deepseek41.expert_count", 1);
    w.add_u32("deepseek41.embedding_length", 32);
    w.add_u32("deepseek41.expert_feed_forward_length", 32);
    w.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {32, 32, 1});
    w.add_tensor("blk.0.ffn_up_exps.weight", Type::MXFP4, {32, 32, 1});
    w.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {32, 32, 1});
}

SyntheticData write_synthetic(const std::filesystem::path& dir, const SyntheticSpec& spec) {
    SyntheticData data;
    data.token_map.resize(spec.vocab);
    for (std::uint32_t i = 0; i < spec.vocab; ++i) {
        data.token_map[i] = static_cast<std::int32_t>(i * 3 + 1);
    }

    const std::size_t n_tables = spec.layer_ids.size();
    data.primes.resize(n_tables * kColumns);
    data.offsets.resize(n_tables * kColumns);
    data.multipliers.resize(n_tables * kMultipliers);
    for (std::size_t t = 0; t < n_tables; ++t) {
        const std::int64_t rows = t < spec.num_embeddings.size() ? spec.num_embeddings[t] : 64;
        for (int c = 0; c < kColumns; ++c) {
            const std::int64_t p =
                (spec.bad_prime && t == 0 && c == 0) ? 1 : std::max<std::int64_t>(2, rows / 2 - (c % 5));
            const std::int64_t off = std::min<std::int64_t>(c % 7, std::max<std::int64_t>(0, rows - p));
            data.primes[t * kColumns + static_cast<std::size_t>(c)] = p;
            data.offsets[t * kColumns + static_cast<std::size_t>(c)] = off;
        }
        for (int m = 0; m < kMultipliers; ++m) {
            data.multipliers[t * kMultipliers + static_cast<std::size_t>(m)] =
                static_cast<std::int64_t>(1000003LL * (m + 1) + static_cast<std::int64_t>(t) * 97LL);
        }
        data.tables.push_back(make_native_table_bytes(spec.layer_ids[t], static_cast<std::uint64_t>(rows)));
    }

    auto add_engram_meta = [&](GgufWriter& w) {
        if (spec.emit_present) {
            w.add_bool("deepseek41.engram.present", spec.present);
        }
        w.add_i32_array("deepseek41.engram.layer_ids", spec.layer_ids);
        w.add_i32_array("deepseek41.engram.num_embeddings", spec.num_embeddings);
        w.add_u32("deepseek41.engram_head_dim", spec.head_dim);
        w.add_u32("deepseek41.engram_n_heads", spec.n_heads);
        w.add_u32("deepseek41.engram_max_ngram_size", spec.max_ngram_size);
        w.add_u32("deepseek41.engram_pad_token_id", spec.pad_token_id);
    };

    auto add_hash_tensors = [&](GgufWriter& w) {
        w.add_tensor("engram_token_map.weight", Type::I32, {spec.vocab}, to_bytes<std::int32_t>(data.token_map));
        w.add_tensor("engram_primes.weight", Type::I64, {kColumns, n_tables}, to_bytes<std::int64_t>(data.primes));
        w.add_tensor("engram_offsets.weight", Type::I64, {kColumns, n_tables}, to_bytes<std::int64_t>(data.offsets));
        w.add_tensor(
            "engram_multipliers.weight", Type::I64, {kMultipliers, n_tables}, to_bytes<std::int64_t>(data.multipliers));
    };

    if (!spec.multi_shard) {
        GgufWriter w;
        add_minimal_model_base(w);
        add_engram_meta(w);
        add_hash_tensors(w);
        for (std::size_t t = 0; t < n_tables; ++t) {
            const auto rows = static_cast<std::uint64_t>(spec.num_embeddings[t]);
            w.add_tensor(
                "blk." + std::to_string(spec.layer_ids[t]) + ".engram_embed.weight",
                Type::I8,
                {kRowBytes, rows},
                data.tables[t]);
        }
        data.entry_path = dir / "model.gguf";
        w.write(data.entry_path);
        return data;
    }

    const std::uint16_t shard_count = 3;
    const std::int32_t total_tensors = 9;  // 3 experts + 4 hash + 2 embed
    const auto p0 = dir / "m-00001-of-00003.gguf";
    const auto p1 = dir / "m-00002-of-00003.gguf";
    const auto p2 = dir / "m-00003-of-00003.gguf";
    {
        GgufWriter w;
        add_minimal_model_base(w);
        add_engram_meta(w);
        w.add_u16("split.no", 0);
        w.add_u16("split.count", shard_count);
        w.add_i32("split.tensors.count", total_tensors);
        add_hash_tensors(w);
        w.write(p0);
    }
    {
        GgufWriter w;
        w.set_alignment(4096);
        w.add_u16("split.no", 1);
        w.add_u16("split.count", shard_count);
        w.add_i32("split.tensors.count", total_tensors);
        w.add_tensor(
            "blk." + std::to_string(spec.layer_ids[0]) + ".engram_embed.weight",
            Type::I8,
            {kRowBytes, static_cast<std::uint64_t>(spec.num_embeddings[0])},
            data.tables[0]);
        w.write(p1);
    }
    {
        GgufWriter w;
        w.set_alignment(4096);
        w.add_u16("split.no", 2);
        w.add_u16("split.count", shard_count);
        w.add_i32("split.tensors.count", total_tensors);
        w.add_tensor(
            "blk." + std::to_string(spec.layer_ids[1]) + ".engram_embed.weight",
            Type::I8,
            {kRowBytes, static_cast<std::uint64_t>(spec.num_embeddings[1])},
            data.tables[1]);
        w.write(p2);
    }
    data.entry_path = p0;
    return data;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("engram gguf: single-file and multi-shard HashPolicy, RowReader, and zero-alloc Lookup") {
        for (const bool multi : {false, true}) {
            CAPTURE(multi);
            const TempDir dir;
            const SyntheticSpec spec{.multi_shard = multi};
            const SyntheticData data = write_synthetic(dir.root(), spec);
            const GgufSet set(data.entry_path);

            const auto policy = HashPolicy::open(set);
            REQUIRE(policy != nullptr);
            CHECK(policy->vocab() == 32);
            CHECK(policy->tables().pad_id == data.token_map[2]);

            const Config cfg{.decode_readers = 2, .batch_readers = 4};
            RowReader reader(set, cfg);
            const std::vector<std::uint32_t> ids{0, 5, 5, 63, 12};
            std::vector<std::byte> raw(ids.size() * kRowBytes);
            CHECK(reader.read(1, ids, Path::Decode, raw) == 4);
            for (std::size_t i = 0; i < ids.size(); ++i) {
                CHECK(
                    std::memcmp(raw.data() + i * kRowBytes, data.tables[0].data() + ids[i] * kRowBytes, kRowBytes) ==
                    0);
            }

            Lookup lookup(set, *policy, cfg);
            const std::vector<std::int32_t> tokens{1, 4, 7, 11};
            lookup.begin(Step{Mode::Prefill, tokens, 0, Logits::None});
            const auto l1 = lookup.wait(1);
            const auto l14 = lookup.wait(14);
            REQUIRE(l1.size() == tokens.size() * static_cast<std::size_t>(kTokenValues));
            REQUIRE(l14.size() == tokens.size() * static_cast<std::size_t>(kTokenValues));

            // Verify exact match against manual Hasher + dequantize_e4m3.
            Hasher hasher(*policy);
            const auto hashed = hasher.hash(Step{Mode::Prefill, tokens, 0, Logits::None});
            std::vector<BFloat16> expected(static_cast<std::size_t>(kRowValues));
            for (std::size_t r = 0; r < tokens.size(); ++r) {
                for (int c = 0; c < kColumns; ++c) {
                    const std::uint32_t id0 = hashed[(r * 2 + 0) * kColumns + c];
                    dequantize_e4m3(std::span(data.tables[0]).subspan(id0 * kRowBytes, kRowBytes), expected);
                    const auto got0 =
                        l1.subspan(r * kTokenValues + static_cast<std::size_t>(c) * kRowValues, kRowValues);
                    CHECK(std::equal(expected.begin(), expected.end(), got0.begin()));

                    const std::uint32_t id1 = hashed[(r * 2 + 1) * kColumns + c];
                    dequantize_e4m3(std::span(data.tables[1]).subspan(id1 * kRowBytes, kRowBytes), expected);
                    const auto got1 =
                        l14.subspan(r * kTokenValues + static_cast<std::size_t>(c) * kRowValues, kRowValues);
                    CHECK(std::equal(expected.begin(), expected.end(), got1.begin()));
                }
            }

            // Steady-state Decode Lookup::begin() + wait() must perform ZERO heap allocations.
            const std::vector<std::int32_t> tok_next{15};
            amiom::test::start_counting_allocations();
            lookup.begin(Step{Mode::Decode, tok_next, static_cast<std::int64_t>(tokens.size()), Logits::None});
            (void)lookup.wait(1);
            (void)lookup.wait(14);
            const std::size_t allocs = amiom::test::stop_counting_allocations();
            CHECK(allocs == 0);
        }
    }

    TEST_CASE("engram gguf: external --engram-file with GGML Q8_0 combined --ple table and zero-alloc Lookup") {
        const TempDir dir;
        // Main model: 2 shards, shard 1 omitted; shard 0 has Unsloth-style deepseek41.ple.* KVs.
        const auto m0 = dir.root() / "main-00001-of-00002.gguf";
        const std::vector<std::int32_t> token_map{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        std::vector<std::uint64_t> head_vocab(48, 3);  // 24 * 3 = 72 rows per layer -> 144 total rows
        std::vector<std::uint64_t> head_off(48);
        for (std::size_t i = 0; i < 48; ++i) {
            head_off[i] = i * 3;
        }
        const std::vector<std::uint64_t> mults{11, 13, 17, 19, 23, 29, 31, 37};
        {
            GgufWriter w;
            add_minimal_model_base(w);
            w.add_u16("split.no", 0);
            w.add_u16("split.count", 2);
            w.add_i32("split.tensors.count", 4);
            w.add_array_u32("deepseek41.ple.layers", std::vector<std::uint32_t>{1, 14});
            w.add_u32("deepseek41.ple.ngram_size", 4);
            w.add_u32("deepseek41.ple.heads_per_ngram", 8);
            w.add_u32("deepseek41.embedding_length_per_layer_input", 256);
            w.add_u32("deepseek41.engram.pad_token_id", 2);
            w.add_array_i32("deepseek41.engram.token_map", token_map);
            w.add_array_u64("deepseek41.ple.head_vocab_sizes", head_vocab);
            w.add_array_u64("deepseek41.ple.head_offsets", head_off);
            w.add_array_u64("deepseek41.ple.layer_multipliers", mults);
            w.write(m0);
        }

        // External standalone Q8_0 engram file (weights only, no metadata KVs).
        const auto ext = dir.root() / "engram-Q8_0.gguf_file";
        const auto q8_l1 = make_q8_0_table_bytes(1, 72);
        const auto q8_l14 = make_q8_0_table_bytes(14, 72);
        std::vector<std::byte> combined;
        combined.insert(combined.end(), q8_l1.begin(), q8_l1.end());
        combined.insert(combined.end(), q8_l14.begin(), q8_l14.end());
        {
            GgufWriter w;
            w.add_u16("split.no", 0);
            w.add_u16("split.count", 1);
            w.add_i32("split.tensors.count", 1043);
            w.add_tensor("per_layer_token_embd.weight", Type::Q8_0, {256, 144}, combined);
            w.write(ext);
        }

        const GgufSet set(m0, GgufSetOptions{.engram_file = ext});
        CHECK(set.omitted_final_shard());
        const auto policy = HashPolicy::open(set);
        REQUIRE(policy->tables().tables[0].rows == 72);
        REQUIRE(policy->tables().tables[1].rows == 72);
        CHECK(policy->tables().tables[1].offsets[0] == 0);  // normalized relative to table 1's base offset

        const Config cfg{.decode_readers = 2, .batch_readers = 2};
        Lookup lookup(set, *policy, cfg);
        const std::vector<std::int32_t> tokens{3, 7, 11};
        lookup.begin(Step{Mode::Prefill, tokens, 0, Logits::None});
        const auto out1 = lookup.wait(1);
        const auto out14 = lookup.wait(14);

        Hasher hasher(*policy);
        const auto hashed = hasher.hash(Step{Mode::Prefill, tokens, 0, Logits::None});
        std::vector<BFloat16> expected(static_cast<std::size_t>(kRowValues));
        for (std::size_t r = 0; r < tokens.size(); ++r) {
            const std::uint32_t id1 = hashed[(r * 2 + 1) * kColumns + 0];
            dequantize_engram_row(
                Type::Q8_0, std::span(q8_l14).subspan(static_cast<std::size_t>(id1) * 272u, 272u), expected);
            const auto got14 = out14.subspan(r * kTokenValues, kRowValues);
            CHECK(std::equal(expected.begin(), expected.end(), got14.begin()));
        }
        (void)out1;

        // Zero allocations on steady-state GGML Q8_0 Lookup::begin()/wait() too!
        const std::vector<std::int32_t> next_tok{5};
        amiom::test::start_counting_allocations();
        lookup.begin(Step{Mode::Decode, next_tok, 3, Logits::None});
        (void)lookup.wait(1);
        (void)lookup.wait(14);
        CHECK(amiom::test::stop_counting_allocations() == 0);
    }

    TEST_CASE("engram gguf: external --engram-file KVs and hash tensors take precedence over main shard 0") {
        const TempDir dir;
        // Main shard 0 carries a decoy set of engram KVs and hash tensors (different vocab/pad/primes/multipliers).
        const auto main_path = dir.root() / "main-00001-of-00002.gguf";
        const std::vector<std::int32_t> decoy_tm{9, 8, 7, 6, 5, 4, 3, 2};
        const std::vector<std::int64_t> decoy_primes(std::size_t{2} * kColumns, 7);
        const std::vector<std::int64_t> decoy_offsets(std::size_t{2} * kColumns, 0);
        const std::vector<std::int64_t> decoy_mults(std::size_t{2} * kMultipliers, 101);
        {
            GgufWriter w;
            add_minimal_model_base(w);
            w.add_u16("split.no", 0);
            w.add_u16("split.count", 2);
            w.add_i32("split.tensors.count", 9);
            w.add_bool("deepseek41.engram.present", true);
            w.add_i32_array("deepseek41.engram.layer_ids", std::vector<std::int32_t>{1, 14});
            w.add_i32_array("deepseek41.engram.num_embeddings", std::vector<std::int32_t>{16, 16});
            w.add_u32("deepseek41.engram_head_dim", 256);
            w.add_u32("deepseek41.engram_n_heads", 8);
            w.add_u32("deepseek41.engram_max_ngram_size", 4);
            w.add_u32("deepseek41.engram_pad_token_id", 0);
            w.add_tensor("engram_token_map.weight", Type::I32, {decoy_tm.size()}, to_bytes<std::int32_t>(decoy_tm));
            w.add_tensor("engram_primes.weight", Type::I64, {kColumns, 2}, to_bytes<std::int64_t>(decoy_primes));
            w.add_tensor("engram_offsets.weight", Type::I64, {kColumns, 2}, to_bytes<std::int64_t>(decoy_offsets));
            w.add_tensor(
                "engram_multipliers.weight", Type::I64, {kMultipliers, 2}, to_bytes<std::int64_t>(decoy_mults));
            w.write(main_path);
        }

        // External standalone native --engram-file carries its own distinct KVs, hash tensors, and tables.
        const auto ext_path = dir.root() / "ext-engram-native.gguf";
        const std::vector<std::int32_t> ext_tm{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
        std::vector<std::int64_t> ext_primes(std::size_t{2} * kColumns, 19);
        std::vector<std::int64_t> ext_offsets(std::size_t{2} * kColumns, 2);
        std::vector<std::int64_t> ext_mults{1009, 2003, 3001, 4001, 5003, 6007, 7001, 8009};
        const auto ext_t0 = make_native_table_bytes(1, 32);
        const auto ext_t1 = make_native_table_bytes(14, 40);
        {
            GgufWriter w;
            w.set_alignment(4096);
            w.add_bool("deepseek41.engram.present", true);
            w.add_i32_array("deepseek41.engram.layer_ids", std::vector<std::int32_t>{1, 14});
            w.add_i32_array("deepseek41.engram.num_embeddings", std::vector<std::int32_t>{32, 40});
            w.add_u32("deepseek41.engram_head_dim", 256);
            w.add_u32("deepseek41.engram_n_heads", 8);
            w.add_u32("deepseek41.engram_max_ngram_size", 4);
            w.add_u32("deepseek41.engram_pad_token_id", 3);
            w.add_tensor("engram_token_map.weight", Type::I32, {ext_tm.size()}, to_bytes<std::int32_t>(ext_tm));
            w.add_tensor("engram_primes.weight", Type::I64, {kColumns, 2}, to_bytes<std::int64_t>(ext_primes));
            w.add_tensor("engram_offsets.weight", Type::I64, {kColumns, 2}, to_bytes<std::int64_t>(ext_offsets));
            w.add_tensor("engram_multipliers.weight", Type::I64, {kMultipliers, 2}, to_bytes<std::int64_t>(ext_mults));
            w.add_tensor("blk.1.engram_embed.weight", Type::I8, {kRowBytes, 32}, ext_t0);
            w.add_tensor("blk.14.engram_embed.weight", Type::I8, {kRowBytes, 40}, ext_t1);
            w.write(ext_path);
        }

        const GgufSet set(main_path, GgufSetOptions{.engram_file = ext_path});
        const auto policy = HashPolicy::open(set);
        REQUIRE(policy != nullptr);
        // Must resolve from external file, not main shard 0 decoys.
        CHECK(policy->vocab() == ext_tm.size());
        CHECK(policy->tables().pad_id == ext_tm[3]);
        CHECK(policy->tables().tables[0].rows == 32);
        CHECK(policy->tables().tables[1].rows == 40);
        CHECK(policy->tables().tables[0].primes[0] == 19);
        CHECK(policy->tables().tables[0].offsets[0] == 2);
        CHECK(policy->tables().tables[0].multipliers[0] == 1009);
        CHECK(policy->tables().tables[1].multipliers[3] == 8009);

        Lookup lookup(set, *policy, Config{.decode_readers = 1, .batch_readers = 1});
        const std::vector<std::int32_t> tokens{1, 5, 10};
        lookup.begin(Step{Mode::Prefill, tokens, 0, Logits::None});
        const auto l1 = lookup.wait(1);
        const auto l14 = lookup.wait(14);
        Hasher hasher(*policy);
        const auto hashed = hasher.hash(Step{Mode::Prefill, tokens, 0, Logits::None});
        std::vector<BFloat16> expected(static_cast<std::size_t>(kRowValues));
        const std::uint32_t id0 = hashed[0];
        dequantize_e4m3(std::span(ext_t0).subspan(id0 * kRowBytes, kRowBytes), expected);
        CHECK(std::equal(expected.begin(), expected.end(), l1.first(kRowValues).begin()));
        const std::uint32_t id1 = hashed[kColumns];
        dequantize_e4m3(std::span(ext_t1).subspan(id1 * kRowBytes, kRowBytes), expected);
        CHECK(std::equal(expected.begin(), expected.end(), l14.first(kRowValues).begin()));
    }

    TEST_CASE("engram gguf: rejects present=false, invalid primes, and misaligned ple.head_offsets") {
        const TempDir dir;
        {
            const auto d = write_synthetic(dir.root() / "no_present", SyntheticSpec{.present = false});
            const GgufSet set(d.entry_path);
            CHECK(throws_naming<std::runtime_error>([&] { (void)HashPolicy::open(set); }, "present"));
        }
        {
            const auto d = write_synthetic(dir.root() / "bad_prime", SyntheticSpec{.bad_prime = true});
            const GgufSet set(d.entry_path);
            CHECK(throws_naming<std::runtime_error>([&] { (void)HashPolicy::open(set); }, "prime"));
        }
        {
            // Non-zero base offset for table 0 or padded inter-table offset for table 1 must fail at open time.
            const auto write_bad_ple =
                [&](const std::filesystem::path& p, std::uint64_t t0_shift, std::uint64_t t1_pad) {
                    std::vector<std::uint64_t> head_vocab(48, 3);
                    std::vector<std::uint64_t> head_off(48);
                    for (std::size_t i = 0; i < 24; ++i) {
                        head_off[i] = t0_shift + i * 3;
                    }
                    for (std::size_t i = 0; i < 24; ++i) {
                        head_off[24 + i] = 72 + t1_pad + i * 3;
                    }
                    GgufWriter w;
                    add_minimal_model_base(w);
                    w.add_array_u32("deepseek41.ple.layers", std::vector<std::uint32_t>{1, 14});
                    w.add_u32("deepseek41.ple.ngram_size", 4);
                    w.add_u32("deepseek41.ple.heads_per_ngram", 8);
                    w.add_u32("deepseek41.embedding_length_per_layer_input", 256);
                    w.add_u32("deepseek41.engram.pad_token_id", 0);
                    w.add_array_i32("deepseek41.engram.token_map", std::vector<std::int32_t>{0, 1, 2, 3});
                    w.add_array_u64("deepseek41.ple.head_vocab_sizes", head_vocab);
                    w.add_array_u64("deepseek41.ple.head_offsets", head_off);
                    w.add_array_u64(
                        "deepseek41.ple.layer_multipliers", std::vector<std::uint64_t>{11, 13, 17, 19, 23, 29, 31, 37});
                    w.add_tensor("per_layer_token_embd.weight", Type::Q8_0, {256, 144});
                    w.write(p);
                };
            const auto p0 = dir.root() / "bad_ple_t0.gguf";
            write_bad_ple(p0, 3, 0);
            const GgufSet set0(p0);
            CHECK(throws_naming<std::runtime_error>([&] { (void)HashPolicy::open(set0); }, "head_offsets"));

            const auto p1 = dir.root() / "bad_ple_t1.gguf";
            write_bad_ple(p1, 0, 5);
            const GgufSet set1(p1);
            CHECK(throws_naming<std::runtime_error>([&] { (void)HashPolicy::open(set1); }, "head_offsets"));
        }
    }
}
