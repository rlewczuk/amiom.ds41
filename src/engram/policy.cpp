// SPDX-License-Identifier: Apache-2.0

#include "amiom/engram/policy.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engram/gguf_tables.hpp"

namespace amiom::engram {

namespace {

static_assert(std::endian::native == std::endian::little, "the hash tables are read as stored, little-endian");

[[noreturn]] void fail(const std::filesystem::path& path, const std::string& reason) {
    throw std::runtime_error(path.string() + ": " + reason);
}

std::string ne_str(const std::vector<std::uint64_t>& ne) {
    std::string s = "[";
    for (std::size_t i = 0; i < ne.size(); ++i) {
        s += (i ? ", " : "") + std::to_string(ne[i]);
    }
    return s + "]";
}

const gguf::Reader* find_kv_reader(const GgufSet& set, std::string_view key) {
    if (set.has_engram_file() && set.engram_metadata().has(key)) {
        return &set.engram_metadata();
    }
    if (set.metadata().has(key)) {
        return &set.metadata();
    }
    return nullptr;
}

std::uint32_t resolve_u32(const GgufSet& set, std::string_view key) {
    const gguf::Reader* r = find_kv_reader(set, key);
    if (r == nullptr) {
        fail(set.engram_metadata().path(), "missing key '" + std::string(key) + "'");
    }
    return r->get<std::uint32_t>(key);
}

void require_u32(const GgufSet& set, std::string_view key, std::uint32_t expected) {
    const auto got = resolve_u32(set, key);
    if (got != expected) {
        fail(
            find_kv_reader(set, key)->path(),
            std::string(key) + " is " + std::to_string(got) + ", expected " + std::to_string(expected));
    }
}

EngramTensorRef require_engram_tensor(
    const GgufSet& set, std::string_view name, gguf::Type type, const std::vector<std::uint64_t>& expected_ne) {
    const auto found = set.find_engram_tensor(name);
    if (!found) {
        fail(set.engram_metadata().path(), "missing tensor '" + std::string(name) + "'");
    }
    const auto& shard_path = found->external ? set.engram_shard_paths()[found->shard] : set.shard_paths()[found->shard];
    const gguf::TensorInfo& info = *found->info;
    if (info.type != type) {
        fail(
            shard_path,
            "tensor '" + std::string(name) + "' has type " + std::string(gguf::type_name(info.type)) + ", expected " +
                std::string(gguf::type_name(type)));
    }
    if (info.ne != expected_ne) {
        fail(
            shard_path,
            "tensor '" + std::string(name) + "' has ne " + ne_str(info.ne) + ", expected " + ne_str(expected_ne));
    }
    return *found;
}

template <std::size_t N>
void read_hash_tensor(
    const GgufSet& set,
    const EngramTensorRef& ref,
    std::array<HashTables::Table, kEngramLayers>& tables,
    std::array<std::int64_t, N> HashTables::Table::* field) {
    std::array<std::int64_t, kEngramLayers * N> values{};
    const io::DirectReader& r = ref.external ? set.engram_reader(ref.shard) : set.reader(ref.shard);
    r.read(ref.info->offset, std::as_writable_bytes(std::span(values)));
    for (std::size_t t = 0; t < kEngramLayers; ++t) {
        std::copy_n(values.begin() + static_cast<std::ptrdiff_t>(t * N), N, (tables[t].*field).begin());
    }
}

HashTables from_ple_kvs(const GgufSet& set, const std::array<EngramTableInfo, kEngramLayers>& embed_tables) {
    const auto& path = set.metadata().path();
    require_u32(set, "deepseek41.embedding_length_per_layer_input", static_cast<std::uint32_t>(kRowValues));
    require_u32(set, "deepseek41.ple.heads_per_ngram", static_cast<std::uint32_t>(kColumns / kHistory));
    require_u32(set, "deepseek41.ple.ngram_size", static_cast<std::uint32_t>(kHistory + 1));

    const std::uint32_t pad_token_id = resolve_u32(set, "deepseek41.engram.pad_token_id");
    const gguf::Reader* tm_r = find_kv_reader(set, "deepseek41.engram.token_map");
    const gguf::Reader* pr_r = find_kv_reader(set, "deepseek41.ple.head_vocab_sizes");
    const gguf::Reader* off_r = find_kv_reader(set, "deepseek41.ple.head_offsets");
    const gguf::Reader* mul_r = find_kv_reader(set, "deepseek41.ple.layer_multipliers");
    if (tm_r == nullptr || pr_r == nullptr || off_r == nullptr || mul_r == nullptr) {
        fail(path, "incomplete deepseek41.ple.* / deepseek41.engram.token_map metadata");
    }

    const auto token_map = tm_r->get_array<std::int32_t>("deepseek41.engram.token_map");
    const auto primes = pr_r->get_array<std::uint64_t>("deepseek41.ple.head_vocab_sizes");
    const auto offsets = off_r->get_array<std::uint64_t>("deepseek41.ple.head_offsets");
    const auto mults = mul_r->get_array<std::uint64_t>("deepseek41.ple.layer_multipliers");

    if (token_map.empty() || pad_token_id >= token_map.size()) {
        fail(path, "deepseek41.engram.pad_token_id out of range for deepseek41.engram.token_map");
    }
    if (primes.size() != static_cast<std::size_t>(kEngramLayers) * kColumns ||
        offsets.size() != static_cast<std::size_t>(kEngramLayers) * kColumns ||
        mults.size() != static_cast<std::size_t>(kEngramLayers) * kMultipliers) {
        fail(path, "unexpected deepseek41.ple.* array lengths");
    }

    HashTables h;
    h.token_map = token_map;
    h.pad_id = h.token_map[pad_token_id];
    for (std::size_t t = 0; t < kEngramLayers; ++t) {
        h.tables[t].layer = embed_tables[t].layer;
        h.tables[t].rows = embed_tables[t].rows;
        const std::uint64_t expected_base = (t == 0) ? 0ULL : embed_tables[0].rows;
        const std::uint64_t base_offset = offsets[t * kColumns];
        if (base_offset != expected_base) {
            fail(
                path,
                "deepseek41.ple.head_offsets[" + std::to_string(t * kColumns) + "] is " + std::to_string(base_offset) +
                    ", expected " + std::to_string(expected_base));
        }
        for (int c = 0; c < kColumns; ++c) {
            const std::uint64_t off = offsets[t * kColumns + static_cast<std::size_t>(c)];
            if (off < base_offset) {
                fail(path, "deepseek41.ple.head_offsets not monotonic within table");
            }
            h.tables[t].primes[static_cast<std::size_t>(c)] =
                static_cast<std::int64_t>(primes[t * kColumns + static_cast<std::size_t>(c)]);
            h.tables[t].offsets[static_cast<std::size_t>(c)] = static_cast<std::int64_t>(off - base_offset);
        }
        for (int m = 0; m < kMultipliers; ++m) {
            h.tables[t].multipliers[static_cast<std::size_t>(m)] =
                static_cast<std::int64_t>(mults[t * kMultipliers + static_cast<std::size_t>(m)]);
        }
    }
    h.validate(path);
    return h;
}

}  // namespace

void HashTables::validate(const std::filesystem::path& path) const {
    for (const auto& t : tables) {
        const std::string table = "the hash table of layer " + std::to_string(t.layer);
        if (t.rows > (std::uint64_t{1} << 32)) {
            fail(path, table + " has " + std::to_string(t.rows) + " rows, over 2^32");
        }
        for (int c = 0; c < kColumns; ++c) {
            const std::int64_t prime = t.primes[c], offset = t.offsets[c];
            if (prime < 2 || offset < 0 || static_cast<std::uint64_t>(prime) > t.rows ||
                static_cast<std::uint64_t>(offset) > t.rows - static_cast<std::uint64_t>(prime)) {
                fail(
                    path,
                    table + ": column " + std::to_string(c) + " (prime " + std::to_string(prime) + ", offset " +
                        std::to_string(offset) + ") does not fit its " + std::to_string(t.rows) + " rows");
            }
        }
    }
    const auto negative = std::find_if(token_map.begin(), token_map.end(), [](std::int32_t id) { return id < 0; });
    if (negative != token_map.end()) {
        fail(path, "engram_token_map[" + std::to_string(negative - token_map.begin()) + "] is negative");
    }
    if (pad_id < 0) {
        fail(path, "the pad id is negative");
    }
}

namespace detail {

std::array<EngramTableInfo, kEngramLayers> gguf_engram_tables(const GgufSet& set) {
    if (const gguf::Reader* present_r = find_kv_reader(set, "deepseek41.engram.present")) {
        if (!present_r->get<bool>("deepseek41.engram.present")) {
            fail(present_r->path(), "deepseek41.engram.present is false");
        }
    } else if (find_kv_reader(set, "deepseek41.ple.layers") == nullptr) {
        fail(set.engram_metadata().path(), "missing key 'deepseek41.engram.present'");
    }

    auto tables = set.engram_tables();
    if (tables[0].layer == tables[1].layer) {
        fail(set.engram_metadata().path(), "duplicate Engram layer " + std::to_string(tables[0].layer));
    }
    return tables;
}

}  // namespace detail

HashTables HashTables::from(const GgufSet& set) {
    const auto embed_tables = detail::gguf_engram_tables(set);

    // Unsloth / llama.cpp --ple KV schema (no engram_token_map.weight tensor).
    if (!set.find_engram_tensor("engram_token_map.weight").has_value() &&
        find_kv_reader(set, "deepseek41.ple.layers") != nullptr) {
        return from_ple_kvs(set, embed_tables);
    }

    const auto& path = set.engram_metadata().path();
    require_u32(set, "deepseek41.engram_head_dim", static_cast<std::uint32_t>(kRowValues));
    require_u32(set, "deepseek41.engram_n_heads", static_cast<std::uint32_t>(kColumns / kHistory));
    require_u32(set, "deepseek41.engram_max_ngram_size", static_cast<std::uint32_t>(kHistory + 1));
    const auto pad_token_id = resolve_u32(set, "deepseek41.engram_pad_token_id");

    const auto token_map_ref = set.find_engram_tensor("engram_token_map.weight");
    if (!token_map_ref) {
        fail(path, "missing tensor 'engram_token_map.weight'");
    }
    const auto& tm_path = token_map_ref->external ? set.engram_shard_paths()[token_map_ref->shard]
                                                  : set.shard_paths()[token_map_ref->shard];
    const gguf::TensorInfo& tm_info = *token_map_ref->info;
    if (tm_info.type != gguf::Type::I32) {
        fail(
            tm_path,
            "tensor 'engram_token_map.weight' has type " + std::string(gguf::type_name(tm_info.type)) +
                ", expected I32");
    }
    if (tm_info.ne.size() != 1 || tm_info.ne[0] == 0) {
        fail(tm_path, "tensor 'engram_token_map.weight' has ne " + ne_str(tm_info.ne) + ", expected [vocab > 0]");
    }
    const std::uint64_t vocab = tm_info.ne[0];
    if (pad_token_id >= vocab) {
        fail(
            path,
            "deepseek41.engram_pad_token_id is " + std::to_string(pad_token_id) + ", not below token_map vocab " +
                std::to_string(vocab));
    }

    const EngramTensorRef primes_ref =
        require_engram_tensor(set, "engram_primes.weight", gguf::Type::I64, {kColumns, kEngramLayers});
    const EngramTensorRef offsets_ref =
        require_engram_tensor(set, "engram_offsets.weight", gguf::Type::I64, {kColumns, kEngramLayers});
    const EngramTensorRef multipliers_ref =
        require_engram_tensor(set, "engram_multipliers.weight", gguf::Type::I64, {kMultipliers, kEngramLayers});

    HashTables h;
    for (std::size_t t = 0; t < kEngramLayers; ++t) {
        h.tables[t].layer = embed_tables[t].layer;
        h.tables[t].rows = embed_tables[t].rows;
    }
    h.token_map.resize(static_cast<std::size_t>(vocab));
    const io::DirectReader& tm_reader =
        token_map_ref->external ? set.engram_reader(token_map_ref->shard) : set.reader(token_map_ref->shard);
    tm_reader.read(tm_info.offset, std::as_writable_bytes(std::span(h.token_map)));
    h.pad_id = h.token_map[pad_token_id];
    read_hash_tensor(set, primes_ref, h.tables, &HashTables::Table::primes);
    read_hash_tensor(set, offsets_ref, h.tables, &HashTables::Table::offsets);
    read_hash_tensor(set, multipliers_ref, h.tables, &HashTables::Table::multipliers);
    h.validate(path);
    return h;
}

HashPolicy::HashPolicy(HashTables tables) : tables_(std::move(tables)) {}

std::unique_ptr<HashPolicy> HashPolicy::open(const GgufSet& set) {
    return std::make_unique<HashPolicy>(HashTables::from(set));
}

void HashPolicy::rows(
    int layer, std::span<const std::int32_t> previous, std::int32_t id, std::span<std::uint32_t> out) const {
    constexpr int kNgram = kHistory + 1;
    constexpr int kHeads = kColumns / kHistory;
    const auto& map = tables_.token_map;
    const auto pad = static_cast<std::uint64_t>(tables_.pad_id);
    std::uint64_t grams[kNgram];
    const auto known = static_cast<int>(previous.size());
    grams[0] = static_cast<std::uint64_t>(map[static_cast<std::size_t>(id)]);
    for (int j = 1; j < kNgram; ++j) {
        grams[j] = j <= known ? static_cast<std::uint64_t>(map[static_cast<std::size_t>(previous[known - j])]) : pad;
    }
    const auto& t = tables_.tables[static_cast<std::size_t>(layer)];
    std::uint32_t* o = out.data();
    std::uint64_t h = grams[0] * static_cast<std::uint64_t>(t.multipliers[0]);
    for (int j = 1; j < kNgram; ++j) {
        h ^= grams[j] * static_cast<std::uint64_t>(t.multipliers[j]);
        for (int head = 0; head < kHeads; ++head) {
            const int c = (j - 1) * kHeads + head;
            *o++ = static_cast<std::uint32_t>(
                h % static_cast<std::uint64_t>(t.primes[c]) + static_cast<std::uint64_t>(t.offsets[c]));
        }
    }
}

}  // namespace amiom::engram
