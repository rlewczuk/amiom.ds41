// SPDX-License-Identifier: Apache-2.0

#include "amiom/loader/gguf_set.hpp"

#include <array>
#include <charconv>
#include <cstdint>
#include <format>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "amiom/loader/error.hpp"

namespace amiom {

namespace {

constexpr std::string_view architecture = "deepseek41";
constexpr std::array<std::string_view, 3> matrix_names{"gate", "up", "down"};  // Matrix order
constexpr std::uint64_t kNativeEngramRowBytes = 264;
constexpr std::uint64_t kGgmlEngramRowElems = 256;

std::string str(std::uint64_t value) { return std::to_string(value); }

std::string ne_string(const std::vector<std::uint64_t>& ne) {
    std::string s = "[";
    for (std::size_t i = 0; i < ne.size(); ++i) {
        s += (i ? ", " : "") + str(ne[i]);
    }
    return s + "]";
}

std::string ne_string(const std::array<std::uint64_t, 3>& ne) {
    return "[" + str(ne[0]) + ", " + str(ne[1]) + ", " + str(ne[2]) + "]";
}

std::uint32_t dimension(const gguf::Reader& shard0, std::string_view key) {
    const auto value = shard0.get<std::uint32_t>(key);
    if (value == 0) {
        throw LoadError(shard0.path(), std::string(key) + " is 0");
    }
    return value;
}

std::string expert_name(std::uint32_t layer, std::size_t matrix) {
    return "blk." + str(layer) + ".ffn_" + std::string(matrix_names[matrix]) + "_exps.weight";
}

std::size_t matrix_index(Matrix matrix) {
    const auto m = static_cast<std::size_t>(matrix);
    if (m >= matrix_names.size()) {
        throw std::out_of_range("GgufSet: matrix " + str(m) + " out of range");
    }
    return m;
}

bool parse_5_digits(std::string_view s, std::uint32_t& out) {
    if (s.size() != 5) {
        return false;
    }
    for (char c : s) {
        if (c < '0' || c > '9') {
            return false;
        }
    }
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
    return ec == std::errc{} && end == s.data() + s.size();
}

struct ParsedShardName {
    std::string prefix;
    std::uint32_t index;  // 0-based
    std::uint32_t count;
};

// Parses "<prefix>-<NNNNN>-of-<MMMMM>.gguf" (1-based 5-digit indices).
ParsedShardName parse_shard_filename(const std::filesystem::path& path, std::uint16_t expected_count) {
    const std::string fname = path.filename().string();
    constexpr std::string_view ext = ".gguf";
    constexpr std::string_view of_sep = "-of-";
    // Minimum suffix: "-" + 5 digits + "-of-" + 5 digits + ".gguf" = 20 chars, plus >= 1 char prefix.
    if (fname.size() <= 20 || !fname.ends_with(ext)) {
        throw LoadError(path, "multi-shard filename must match <prefix>-<NNNNN>-of-<MMMMM>.gguf");
    }
    const std::string_view stem(fname.data(), fname.size() - ext.size());
    const std::size_t tail_len = 1 + 5 + of_sep.size() + 5;  // "-NNNNN-of-MMMMM"
    const std::string_view tail = stem.substr(stem.size() - tail_len);
    std::uint32_t one_based = 0;
    std::uint32_t total = 0;
    if (tail[0] != '-' || tail.substr(6, of_sep.size()) != of_sep || !parse_5_digits(tail.substr(1, 5), one_based) ||
        !parse_5_digits(tail.substr(10, 5), total)) {
        throw LoadError(path, "multi-shard filename must match <prefix>-<NNNNN>-of-<MMMMM>.gguf");
    }
    if (total != expected_count) {
        throw LoadError(
            path, "filename shard count " + str(total) + " does not match split.count " + str(expected_count));
    }
    if (one_based < 1 || one_based > total) {
        throw LoadError(path, "filename shard index " + str(one_based) + " out of range 1.." + str(total));
    }
    return {std::string(stem.substr(0, stem.size() - tail_len)), one_based - 1, total};
}

std::optional<std::vector<int>> read_int_array_opt(const gguf::Reader& r, std::string_view key) {
    const auto info = r.value_info(key);
    if (!info || !info->array) {
        return std::nullopt;
    }
    std::vector<int> out;
    if (info->type == gguf::ValueType::INT32) {
        const auto raw = r.get_array<std::int32_t>(key);
        out.assign(raw.begin(), raw.end());
        return out;
    }
    if (info->type == gguf::ValueType::UINT32) {
        const auto raw = r.get_array<std::uint32_t>(key);
        out.reserve(raw.size());
        for (const std::uint32_t v : raw) {
            if (v > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
                throw LoadError(r.path(), std::string(key) + ": UINT32 entry " + str(v) + " exceeds INT_MAX");
            }
            out.push_back(static_cast<int>(v));
        }
        return out;
    }
    throw LoadError(r.path(), std::string(key) + ": expected INT32 or UINT32 array");
}

std::uint64_t validate_engram_tensor_row_bytes(const std::filesystem::path& path, const gguf::TensorInfo& info) {
    if (info.ne.size() != 2 || info.ne[1] == 0) {
        throw LoadError(path, info.name + ": expected 2-D Engram table with positive rows, got " + ne_string(info.ne));
    }
    if (info.type == gguf::Type::I8) {
        if (info.ne[0] != kNativeEngramRowBytes) {
            throw LoadError(
                path,
                info.name + ": native I8 Engram table expects ne[0] == " + str(kNativeEngramRowBytes) + ", got " +
                    str(info.ne[0]));
        }
        return kNativeEngramRowBytes;
    }
    const auto caps = QuantFormatRegistry::instance().capabilities(info.type);
    if ((caps & QuantCapability::kEngramTable) == 0) {
        throw LoadError(
            path, info.name + ": unsupported Engram table tensor type " + std::string(gguf::type_name(info.type)));
    }
    if (info.ne[0] != kGgmlEngramRowElems) {
        throw LoadError(
            path,
            info.name + ": GGML Engram table expects ne[0] == " + str(kGgmlEngramRowElems) + ", got " +
                str(info.ne[0]));
    }
    return QuantFormatRegistry::instance().require(info.type).row_bytes(kGgmlEngramRowElems);
}

}  // namespace

GgufSet::GgufSet(const std::filesystem::path& path) : GgufSet(path, GgufSetOptions{}) {}

GgufSet::GgufSet(const std::filesystem::path& path, const GgufSetOptions& options) {
    const bool allow_omit = options.allow_missing_engram_shard || options.engram_file.has_value();

    gguf::Reader initial(path);
    std::uint16_t count = 1;
    if (initial.has("split.count")) {
        count = initial.get<std::uint16_t>("split.count");
    }

    if (count <= 1) {
        declared_shard_count_ = 1;
        paths_.push_back(path);
        headers_.push_back(std::move(initial));
    } else {
        declared_shard_count_ = count;
        const ParsedShardName parsed = parse_shard_filename(path, count);
        const std::filesystem::path dir = path.parent_path();
        paths_.reserve(count);
        headers_.reserve(count);
        for (std::uint32_t s = 0; s < count; ++s) {
            const std::string name = std::format("{}-{:05d}-of-{:05d}.gguf", parsed.prefix, s + 1, count);
            paths_.push_back(dir / name);
        }
        for (std::uint32_t s = 0; s < parsed.index; ++s) {
            headers_.emplace_back(paths_[s]);
        }
        headers_.push_back(std::move(initial));
        for (std::uint32_t s = parsed.index + 1; s < count; ++s) {
            if (s + 1 == count && allow_omit) {
                std::error_code ec;
                const bool present = std::filesystem::exists(paths_[s], ec);
                if (!present && !ec) {
                    omitted_final_shard_ = true;
                    paths_.pop_back();
                } else {
                    headers_.emplace_back(paths_[s]);
                }
            } else {
                headers_.emplace_back(paths_[s]);
            }
        }
    }

    const std::uint32_t n_shards = static_cast<std::uint32_t>(headers_.size());
    const gguf::Reader& shard0 = headers_[0];

    // Check 1 & 2: split.* keys and total tensor count for multi-shard sets.
    std::uint64_t total_tensors = 0;
    std::int32_t declared_total = 0;
    if (declared_shard_count_ > 1) {
        declared_total = shard0.get<std::int32_t>("split.tensors.count");
    }
    for (std::uint32_t s = 0; s < n_shards; ++s) {
        const gguf::Reader& shard = headers_[s];
        if (declared_shard_count_ > 1) {
            if (const auto sc = shard.get<std::uint16_t>("split.count"); sc != declared_shard_count_) {
                throw LoadError(shard.path(), "split.count is " + str(sc) + ", expected " + str(declared_shard_count_));
            }
            if (const auto no = shard.get<std::uint16_t>("split.no"); no != s) {
                throw LoadError(shard.path(), "split.no is " + str(no) + ", expected " + str(s) + " by its name");
            }
            if (const auto tc = shard.get<std::int32_t>("split.tensors.count"); tc != declared_total) {
                throw LoadError(
                    shard.path(),
                    "split.tensors.count is " + std::to_string(tc) + ", shard 0 has " + std::to_string(declared_total));
            }
        }
        // Check 4 (shards > 0): no general.architecture or deepseek41.* keys.
        if (s > 0) {
            for (const auto& key : shard.keys()) {
                if (key == "general.architecture" || key.starts_with("deepseek41.")) {
                    throw LoadError(shard.path(), "key " + key + " is only allowed in shard 0");
                }
            }
        }
        total_tensors += shard.tensors().size();
    }
    if (declared_shard_count_ > 1) {
        if (declared_total < 0) {
            throw LoadError(paths_[0], "split.tensors.count is negative: " + std::to_string(declared_total));
        }
        if (!omitted_final_shard_ && total_tensors != static_cast<std::uint64_t>(declared_total)) {
            throw LoadError(
                paths_[0],
                "the shards hold " + str(total_tensors) + " tensors, split.tensors.count is " +
                    std::to_string(declared_total));
        }
        if (omitted_final_shard_ && total_tensors > static_cast<std::uint64_t>(declared_total)) {
            throw LoadError(
                paths_[0],
                "the shards hold " + str(total_tensors) + " tensors, exceeding split.tensors.count " +
                    std::to_string(declared_total));
        }
    }

    // Check 4 (shard 0): general.architecture == "deepseek41".
    if (const auto arch = shard0.get<std::string>("general.architecture"); arch != architecture) {
        throw LoadError(shard0.path(), "general.architecture is '" + arch + "', expected 'deepseek41'");
    }

    // Check 3: global tensor index and no duplicates across shards.
    index_.reserve(total_tensors);
    for (std::uint32_t s = 0; s < n_shards; ++s) {
        const auto tensors = headers_[s].tensors();
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            const auto [it, inserted] = index_.emplace(tensors[i].name, TensorLoc{s, i});
            if (!inserted) {
                throw LoadError(
                    paths_[s],
                    "duplicate tensor '" + tensors[i].name + "' in shards " + str(it->second.shard) + " and " + str(s));
            }
        }
    }

    // Check 5: positive dimensions on shard 0.
    const std::uint32_t n_layers = dimension(shard0, "deepseek41.block_count");
    const std::uint32_t n_experts = dimension(shard0, "deepseek41.expert_count");
    const std::uint64_t hidden = dimension(shard0, "deepseek41.embedding_length");
    const std::uint64_t intermediate = dimension(shard0, "deepseek41.expert_feed_forward_length");
    if (3 * std::uint64_t{n_layers} > total_tensors) {
        throw LoadError(
            shard0.path(),
            "deepseek41.block_count is " + str(n_layers) + ", but the shards hold only " + str(total_tensors) +
                " tensors (3 expert tensors per layer)");
    }
    layers_ = static_cast<int>(n_layers);
    experts_ = static_cast<int>(n_experts);
    hidden_size_ = hidden;
    intermediate_size_ = intermediate;

    // Check 6: all stacked expert tensors present with expected ne = [K, N, experts].
    expert_tensors_.reserve(3 * static_cast<std::size_t>(n_layers));
    for (std::uint32_t layer = 0; layer < n_layers; ++layer) {
        for (std::size_t m = 0; m < matrix_names.size(); ++m) {
            const std::string name = expert_name(layer, m);
            const auto found = find(name);
            if (!found) {
                throw LoadError(paths_[0], name + " is in no shard");
            }
            const auto& shard_path = paths_[found->shard];
            const gguf::TensorInfo& info = *found->info;
            const bool down = matrix_names[m] == "down";
            const std::vector<std::uint64_t> expected_ne{
                down ? intermediate : hidden, down ? hidden : intermediate, n_experts};
            if (info.ne != expected_ne) {
                throw LoadError(
                    shard_path, name + ": ne " + ne_string(info.ne) + ", expected " + ne_string(expected_ne));
            }
            const auto traits = gguf::traits(info.type);
            const std::uint64_t slice = expected_ne[1] * (expected_ne[0] / traits.block_elems * traits.block_bytes);
            expert_tensors_.push_back(
                {info.type,
                 {expected_ne[0], expected_ne[1], expected_ne[2]},
                 FileRange{found->shard, info.offset, info.size},
                 slice});
        }
    }

    readers_.reserve(n_shards);
    for (const auto& p : paths_) {
        readers_.emplace_back(p);
    }

    if (options.engram_file.has_value()) {
        open_engram_store(*options.engram_file);
    }
}

void GgufSet::open_engram_store(const std::filesystem::path& path) {
    gguf::Reader initial(path);
    std::uint16_t count = 1;
    if (initial.has("split.count")) {
        count = initial.get<std::uint16_t>("split.count");
    }

    if (count <= 1) {
        engram_paths_.push_back(path);
        engram_headers_.push_back(std::move(initial));
    } else {
        const ParsedShardName parsed = parse_shard_filename(path, count);
        const std::filesystem::path dir = path.parent_path();
        engram_paths_.reserve(count);
        engram_headers_.reserve(count);
        for (std::uint32_t s = 0; s < count; ++s) {
            const std::string name = std::format("{}-{:05d}-of-{:05d}.gguf", parsed.prefix, s + 1, count);
            engram_paths_.push_back(dir / name);
        }
        for (std::uint32_t s = 0; s < parsed.index; ++s) {
            engram_headers_.emplace_back(engram_paths_[s]);
        }
        engram_headers_.push_back(std::move(initial));
        for (std::uint32_t s = parsed.index + 1; s < count; ++s) {
            engram_headers_.emplace_back(engram_paths_[s]);
        }
        const auto declared_total = engram_headers_[0].get<std::int32_t>("split.tensors.count");
        std::uint64_t total_tensors = 0;
        for (std::uint32_t s = 0; s < count; ++s) {
            const gguf::Reader& shard = engram_headers_[s];
            if (const auto sc = shard.get<std::uint16_t>("split.count"); sc != count) {
                throw LoadError(shard.path(), "engram split.count is " + str(sc) + ", expected " + str(count));
            }
            if (const auto no = shard.get<std::uint16_t>("split.no"); no != s) {
                throw LoadError(shard.path(), "engram split.no is " + str(no) + ", expected " + str(s));
            }
            if (const auto tc = shard.get<std::int32_t>("split.tensors.count"); tc != declared_total) {
                throw LoadError(
                    shard.path(),
                    "engram split.tensors.count is " + std::to_string(tc) + ", shard 0 has " +
                        std::to_string(declared_total));
            }
            total_tensors += shard.tensors().size();
        }
        if (declared_total < 0 || total_tensors != static_cast<std::uint64_t>(declared_total)) {
            throw LoadError(
                engram_paths_[0],
                "engram shards hold " + str(total_tensors) + " tensors, split.tensors.count is " +
                    std::to_string(declared_total));
        }
    }

    for (std::uint32_t s = 0; s < engram_headers_.size(); ++s) {
        const auto tensors = engram_headers_[s].tensors();
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            const auto [it, inserted] = engram_index_.emplace(tensors[i].name, TensorLoc{s, i});
            if (!inserted) {
                throw LoadError(
                    engram_paths_[s],
                    "duplicate engram tensor '" + tensors[i].name + "' in shards " + str(it->second.shard) + " and " +
                        str(s));
            }
        }
    }

    engram_readers_.reserve(engram_paths_.size());
    for (const auto& p : engram_paths_) {
        engram_readers_.emplace_back(p);
    }
}

GgufSet::GgufSet(GgufSet&&) noexcept = default;
GgufSet& GgufSet::operator=(GgufSet&&) noexcept = default;
GgufSet::~GgufSet() = default;

const gguf::Reader& GgufSet::metadata() const { return headers_.at(0); }

std::uint32_t GgufSet::shard_count() const { return static_cast<std::uint32_t>(headers_.size()); }

std::span<const std::filesystem::path> GgufSet::shard_paths() const { return paths_; }

const gguf::Reader& GgufSet::shard_header(std::uint32_t shard) const {
    if (shard >= headers_.size()) {
        throw std::out_of_range("GgufSet: shard index " + str(shard) + " out of range");
    }
    return headers_[shard];
}

const gguf::Reader& GgufSet::engram_metadata() const { return has_engram_file() ? engram_headers_[0] : metadata(); }

const gguf::Reader& GgufSet::engram_shard_header(std::uint32_t shard) const {
    if (shard >= engram_headers_.size()) {
        throw std::out_of_range("GgufSet: engram shard index " + str(shard) + " out of range");
    }
    return engram_headers_[shard];
}

const io::DirectReader& GgufSet::engram_reader(std::uint32_t shard) const {
    if (shard >= engram_readers_.size()) {
        throw std::out_of_range("GgufSet: engram shard index " + str(shard) + " out of range");
    }
    return engram_readers_[shard];
}

std::optional<EngramTensorRef> GgufSet::find_engram_tensor(std::string_view name) const {
    if (has_engram_file()) {
        const auto it = engram_index_.find(name);
        if (it != engram_index_.end()) {
            return EngramTensorRef{
                .shard = it->second.shard,
                .external = true,
                .info = &engram_headers_[it->second.shard].tensors()[it->second.index],
            };
        }
    }
    const auto main_found = find(name);
    if (main_found.has_value()) {
        return EngramTensorRef{
            .shard = main_found->shard,
            .external = false,
            .info = main_found->info,
        };
    }
    return std::nullopt;
}

std::span<const std::byte> GgufSet::read_engram_tensor(const EngramTensorRef& ref, io::AlignedBuffer& buf) const {
    if (ref.info == nullptr) {
        throw std::invalid_argument("GgufSet::read_engram_tensor: null TensorInfo");
    }
    const io::DirectReader& r = ref.external ? engram_reader(ref.shard) : reader(ref.shard);
    return r.read_into(ref.info->offset, ref.info->size, buf);
}

std::array<EngramTableInfo, 2> GgufSet::engram_tables() const {
    const auto resolve_int_array = [&](std::string_view key) -> std::optional<std::vector<int>> {
        if (has_engram_file()) {
            if (auto v = read_int_array_opt(engram_headers_[0], key)) {
                return v;
            }
        }
        return read_int_array_opt(metadata(), key);
    };

    std::optional<std::vector<int>> layer_ids = resolve_int_array("deepseek41.engram.layer_ids");
    if (!layer_ids) {
        layer_ids = resolve_int_array("deepseek41.ple.layers");
    }
    if (!layer_ids || layer_ids->size() != 2) {
        throw LoadError(
            engram_metadata().path(),
            "missing 2-entry Engram layer IDs (deepseek41.engram.layer_ids or deepseek41.ple.layers)");
    }

    const bool use_ext = has_engram_file();
    const auto& store_index = use_ext ? engram_index_ : index_;
    const auto& store_headers = use_ext ? engram_headers_ : headers_;
    const auto& store_paths = use_ext ? engram_paths_ : paths_;
    const std::filesystem::path& err_path = store_paths.at(0);

    const auto find_in_store = [&](std::string_view name) -> std::optional<TensorLoc> {
        const auto it = store_index.find(name);
        if (it == store_index.end()) {
            return std::nullopt;
        }
        return it->second;
    };

    const std::string t0_name = "blk." + std::to_string((*layer_ids)[0]) + ".engram_embed.weight";
    const std::string t1_name = "blk." + std::to_string((*layer_ids)[1]) + ".engram_embed.weight";
    const auto loc0 = find_in_store(t0_name);
    const auto loc1 = find_in_store(t1_name);

    const auto num_emb = resolve_int_array("deepseek41.engram.num_embeddings");
    if (num_emb && num_emb->size() != 2) {
        throw LoadError(err_path, "deepseek41.engram.num_embeddings must have 2 entries");
    }

    if (loc0.has_value() || loc1.has_value()) {
        if (!loc0.has_value() || !loc1.has_value()) {
            throw LoadError(err_path, "incomplete per-layer Engram tables: missing " + (!loc0 ? t0_name : t1_name));
        }
        std::array<EngramTableInfo, 2> out{};
        const std::array<TensorLoc, 2> locs{*loc0, *loc1};
        for (std::size_t i = 0; i < 2; ++i) {
            const gguf::TensorInfo& info = store_headers[locs[i].shard].tensors()[locs[i].index];
            const std::uint64_t rb = validate_engram_tensor_row_bytes(store_paths[locs[i].shard], info);
            if (num_emb && info.ne[1] != static_cast<std::uint64_t>((*num_emb)[i])) {
                throw LoadError(
                    store_paths[locs[i].shard],
                    info.name + ": row count " + str(info.ne[1]) + " does not match num_embeddings " +
                        std::to_string((*num_emb)[i]));
            }
            out[i] = {
                .layer = (*layer_ids)[i],
                .rows = info.ne[1],
                .type = info.type,
                .row_bytes = rb,
                .shard = locs[i].shard,
                .external = use_ext,
                .path = store_paths[locs[i].shard],
                .offset = info.offset,
            };
        }
        return out;
    }

    // Fallback: combined Unsloth / llama.cpp --ple tensor `per_layer_token_embd.weight`.
    const auto ple_loc = find_in_store("per_layer_token_embd.weight");
    if (!ple_loc.has_value()) {
        throw LoadError(
            err_path,
            "no Engram embedding tables found (" + t0_name + ", " + t1_name + ", or per_layer_token_embd.weight)");
    }
    const gguf::TensorInfo& info = store_headers[ple_loc->shard].tensors()[ple_loc->index];
    const std::uint64_t rb = validate_engram_tensor_row_bytes(store_paths[ple_loc->shard], info);

    std::array<std::uint64_t, 2> rows{0, 0};
    if (num_emb) {
        if ((*num_emb)[0] <= 0 || (*num_emb)[1] <= 0) {
            throw LoadError(err_path, "deepseek41.engram.num_embeddings must be positive");
        }
        rows[0] = static_cast<std::uint64_t>((*num_emb)[0]);
        rows[1] = static_cast<std::uint64_t>((*num_emb)[1]);
    } else {
        const auto get_u64_arr = [&](std::string_view key) -> std::optional<std::vector<std::uint64_t>> {
            if (use_ext && engram_headers_[0].has(key)) {
                return engram_headers_[0].get_array<std::uint64_t>(key);
            }
            if (metadata().has(key)) {
                return metadata().get_array<std::uint64_t>(key);
            }
            return std::nullopt;
        };
        const auto vocab_sizes = get_u64_arr("deepseek41.ple.head_vocab_sizes");
        if (!vocab_sizes || vocab_sizes->empty() || vocab_sizes->size() % 2 != 0) {
            throw LoadError(
                err_path,
                "per_layer_token_embd.weight requires deepseek41.engram.num_embeddings or "
                "deepseek41.ple.head_vocab_sizes");
        }
        const std::size_t half = vocab_sizes->size() / 2;
        for (std::size_t j = 0; j < half; ++j) {
            if (__builtin_add_overflow(rows[0], (*vocab_sizes)[j], &rows[0]) ||
                __builtin_add_overflow(rows[1], (*vocab_sizes)[half + j], &rows[1])) {
                throw LoadError(err_path, "deepseek41.ple.head_vocab_sizes row count overflow");
            }
        }
    }
    std::uint64_t total_rows = 0;
    if (rows[0] == 0 || rows[1] == 0 || __builtin_add_overflow(rows[0], rows[1], &total_rows) ||
        total_rows != info.ne[1]) {
        throw LoadError(
            store_paths[ple_loc->shard],
            "per_layer_token_embd.weight rows " + str(info.ne[1]) + " != " + str(rows[0]) + " + " + str(rows[1]));
    }

    std::uint64_t table0_bytes = 0;
    std::uint64_t table1_offset = 0;
    if (__builtin_mul_overflow(rows[0], rb, &table0_bytes) ||
        __builtin_add_overflow(info.offset, table0_bytes, &table1_offset)) {
        throw LoadError(store_paths[ple_loc->shard], "per_layer_token_embd.weight table 1 byte offset overflow");
    }

    std::array<EngramTableInfo, 2> out{};
    out[0] = {
        .layer = (*layer_ids)[0],
        .rows = rows[0],
        .type = info.type,
        .row_bytes = rb,
        .shard = ple_loc->shard,
        .external = use_ext,
        .path = store_paths[ple_loc->shard],
        .offset = info.offset,
    };
    out[1] = {
        .layer = (*layer_ids)[1],
        .rows = rows[1],
        .type = info.type,
        .row_bytes = rb,
        .shard = ple_loc->shard,
        .external = use_ext,
        .path = store_paths[ple_loc->shard],
        .offset = table1_offset,
    };
    return out;
}

std::optional<ShardTensor> GgufSet::find(std::string_view name) const {
    const auto it = index_.find(name);
    if (it == index_.end()) {
        return std::nullopt;
    }
    return ShardTensor{it->second.shard, &headers_[it->second.shard].tensors()[it->second.index]};
}

const GgufSet::ExpertTensor& GgufSet::expert_tensor(int layer, Matrix matrix) const {
    const std::size_t m = matrix_index(matrix);
    if (layer < 0 || layer >= layers_) {
        throw std::out_of_range("GgufSet: layer " + std::to_string(layer) + " out of range");
    }
    return expert_tensors_[3 * static_cast<std::size_t>(layer) + m];
}

FileRange GgufSet::expert_slice(int layer, Matrix matrix, int expert) const {
    const ExpertTensor& t = expert_tensor(layer, matrix);
    if (expert < 0 || expert >= experts_) {
        throw std::out_of_range("GgufSet: expert " + std::to_string(expert) + " out of range");
    }
    return {t.bytes.file, t.bytes.offset + static_cast<std::uint64_t>(expert) * t.slice_size, t.slice_size};
}

gguf::Type GgufSet::expert_type(int layer, Matrix matrix) const { return expert_tensor(layer, matrix).type; }

QuantFormatDescriptor GgufSet::expert_descriptor(int layer, Matrix matrix) const {
    return QuantFormatRegistry::instance().require(expert_type(layer, matrix));
}

std::vector<std::pair<gguf::Type, std::uint32_t>> GgufSet::expert_quant_histogram() const {
    std::map<gguf::Type, std::uint32_t> counts;
    for (const auto& t : expert_tensors_) {
        ++counts[t.type];
    }
    return {counts.begin(), counts.end()};
}

void GgufSet::validate_overlay(const GgufSet& main) const {
    const auto& p = paths_[0];
    if (const auto arch = metadata().get<std::string>("general.architecture");
        arch != main.metadata().get<std::string>("general.architecture")) {
        throw LoadError(
            p,
            "overlay general.architecture is '" + arch + "', main has '" +
                main.metadata().get<std::string>("general.architecture") + "'");
    }
    if (layers_ != main.layers_) {
        throw LoadError(
            p,
            "overlay deepseek41.block_count is " + std::to_string(layers_) + ", main has " +
                std::to_string(main.layers_));
    }
    if (experts_ != main.experts_) {
        throw LoadError(
            p,
            "overlay deepseek41.expert_count is " + std::to_string(experts_) + ", main has " +
                std::to_string(main.experts_));
    }
    if (hidden_size_ != main.hidden_size_) {
        throw LoadError(
            p, "overlay deepseek41.embedding_length is " + str(hidden_size_) + ", main has " + str(main.hidden_size_));
    }
    if (intermediate_size_ != main.intermediate_size_) {
        throw LoadError(
            p,
            "overlay deepseek41.expert_feed_forward_length is " + str(intermediate_size_) + ", main has " +
                str(main.intermediate_size_));
    }
    for (int layer = 0; layer < layers_; ++layer) {
        for (std::size_t m = 0; m < matrix_names.size(); ++m) {
            const std::size_t idx = 3 * static_cast<std::size_t>(layer) + m;
            if (expert_tensors_[idx].ne != main.expert_tensors_[idx].ne) {
                const std::string name = expert_name(static_cast<std::uint32_t>(layer), m);
                throw LoadError(
                    paths_[expert_tensors_[idx].bytes.file],
                    "overlay " + name + ": ne " + ne_string(expert_tensors_[idx].ne) + ", main has " +
                        ne_string(main.expert_tensors_[idx].ne));
            }
        }
    }
}

const io::DirectReader& GgufSet::reader(std::uint32_t shard) const {
    if (shard >= readers_.size()) {
        throw std::out_of_range("GgufSet: shard index " + str(shard) + " out of range");
    }
    return readers_[shard];
}

std::span<const std::byte> GgufSet::read(const FileRange& range, io::AlignedBuffer& buf) const {
    return reader(range.file).read_into(range.offset, range.size, buf);
}

}  // namespace amiom
