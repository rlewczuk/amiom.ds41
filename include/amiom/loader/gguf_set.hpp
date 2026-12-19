// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "amiom/loader/gguf.hpp"
#include "amiom/loader/io.hpp"
#include "amiom/loader/quant_format.hpp"

namespace amiom {

enum class Matrix : std::uint8_t { gate, up, down };

struct ShardTensor {
    std::uint32_t shard;
    const gguf::TensorInfo* info;
};

struct GgufSetOptions {
    std::optional<std::filesystem::path> engram_file{};
    bool allow_missing_engram_shard = false;
};

struct EngramTensorRef {
    std::uint32_t shard = 0;
    bool external = false;
    const gguf::TensorInfo* info = nullptr;
};

struct EngramTableInfo {
    int layer = 0;
    std::uint64_t rows = 0;
    gguf::Type type = gguf::Type::I8;
    std::uint64_t row_bytes = 0;
    std::uint32_t shard = 0;
    bool external = false;
    std::filesystem::path path;
    std::uint64_t offset = 0;  // absolute byte offset of row 0 in `path`
};

// A single-file or split.* multi-shard GGUF v3 model set.
// Opens from a single-file path or any shard path of a split.* set, validates all shard headers and
// stacked expert tensors, indexes all tensors across shards, and exposes O_DIRECT shard readers.
// Optionally opens an external --engram-file (single-file or split.*) and permits omitting an
// Engram-only final shard when requested.
// Every const member may run concurrently. Move-only; a moved-from GgufSet may only be destroyed or
// assigned to. Out-of-range shard, layer, matrix, or expert indices throw std::out_of_range.
class GgufSet {
public:
    // Throws LoadError (or gguf::Error) naming the file and reason.
    explicit GgufSet(const std::filesystem::path& path);
    GgufSet(const std::filesystem::path& path, const GgufSetOptions& options);
    GgufSet(GgufSet&&) noexcept;
    GgufSet& operator=(GgufSet&&) noexcept;
    GgufSet(const GgufSet&) = delete;
    GgufSet& operator=(const GgufSet&) = delete;
    ~GgufSet();

    const gguf::Reader& metadata() const;  // shard 0
    std::uint32_t shard_count() const;
    std::uint32_t declared_shard_count() const noexcept { return declared_shard_count_; }
    bool omitted_final_shard() const noexcept { return omitted_final_shard_; }
    std::span<const std::filesystem::path> shard_paths() const;
    const gguf::Reader& shard_header(std::uint32_t shard) const;

    bool has_engram_file() const noexcept { return !engram_headers_.empty(); }
    std::span<const std::filesystem::path> engram_shard_paths() const noexcept { return engram_paths_; }
    const gguf::Reader& engram_metadata() const;
    const gguf::Reader& engram_shard_header(std::uint32_t shard) const;
    const io::DirectReader& engram_reader(std::uint32_t shard) const;
    // Searches the external --engram-file first (when supplied), falling back to the main shards.
    std::optional<EngramTensorRef> find_engram_tensor(std::string_view name) const;
    std::span<const std::byte> read_engram_tensor(const EngramTensorRef& ref, io::AlignedBuffer& buf) const;
    // Resolves and validates the 2 Engram embedding tables on demand (native I8 [264, rows] or
    // GGML [256, rows], either per-layer blk.<L>.engram_embed.weight or combined per_layer_token_embd.weight).
    std::array<EngramTableInfo, 2> engram_tables() const;

    std::optional<ShardTensor> find(std::string_view name) const;
    FileRange expert_slice(int layer, Matrix matrix, int expert) const;
    gguf::Type expert_type(int layer, Matrix matrix) const;
    QuantFormatDescriptor expert_descriptor(int layer, Matrix matrix) const;
    // Sorted (by gguf::Type ascending) count of routed-expert tensors across all 3 * layers matrices.
    std::vector<std::pair<gguf::Type, std::uint32_t>> expert_quant_histogram() const;

    int layers() const { return layers_; }
    int experts() const { return experts_; }
    std::uint64_t hidden_size() const { return hidden_size_; }
    std::uint64_t intermediate_size() const { return intermediate_size_; }

    // Verifies that *this is a compatible host_model overlay for `main`, throwing LoadError on mismatch.
    void validate_overlay(const GgufSet& main) const;

    const io::DirectReader& reader(std::uint32_t shard) const;
    // reader(range.file).read_into(range.offset, range.size, buf).
    std::span<const std::byte> read(const FileRange& range, io::AlignedBuffer& buf) const;

private:
    struct TensorLoc {
        std::uint32_t shard;
        std::size_t index;
    };
    struct ExpertTensor {
        gguf::Type type;
        std::array<std::uint64_t, 3> ne;  // GGUF order {K, N, experts}
        FileRange bytes;                  // the whole stacked tensor
        std::uint64_t slice_size;
    };
    struct Hash {
        using is_transparent = void;
        std::size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
    };
    using TensorIndex = std::unordered_map<std::string, TensorLoc, Hash, std::equal_to<>>;

    const ExpertTensor& expert_tensor(int layer, Matrix matrix) const;
    void open_engram_store(const std::filesystem::path& path);

    int layers_ = 0;
    int experts_ = 0;
    std::uint64_t hidden_size_ = 0;
    std::uint64_t intermediate_size_ = 0;
    std::uint32_t declared_shard_count_ = 0;
    bool omitted_final_shard_ = false;
    std::vector<std::filesystem::path> paths_;
    std::vector<gguf::Reader> headers_;
    std::vector<io::DirectReader> readers_;
    TensorIndex index_;
    std::vector<ExpertTensor> expert_tensors_;  // index 3 * layer + Matrix

    std::vector<std::filesystem::path> engram_paths_;
    std::vector<gguf::Reader> engram_headers_;
    std::vector<io::DirectReader> engram_readers_;
    TensorIndex engram_index_;
};

}  // namespace amiom
