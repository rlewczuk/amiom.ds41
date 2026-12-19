// SPDX-License-Identifier: Apache-2.0

// DeepSeek's Engram hashing and stored rows: token ids through the token map to compressed ids,
// then per n-gram size 2-4 and table (t0·m0 ⊕ … ⊕ tn·mn) mod prime + offset, 8 heads each;
// stored rows are native 264 B E4M3fn+E8M0 or GGML-quantized 256-value rows (Q8_0, Q6_K, IQ4_NL, Q5_K, BF16).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/loader/gguf_set.hpp"

namespace amiom::engram {

inline constexpr int kHistory = 3;             // lookbacks: n-grams of up to 4 ids
inline constexpr int kEngramLayers = 2;        // Engram layers (tables), in layer_ids order
inline constexpr int kColumns = 24;            // row ids per token and layer: 3 n-gram sizes × 8 heads
inline constexpr int kMultipliers = 4;         // one per n-gram position
inline constexpr int kRowValues = 256;         // bf16 values per stored row
inline constexpr std::size_t kRowBytes = 264;  // native E4M3+E8M0 bytes per row: kRowValues + kRowValues / 32
// bf16 values per token and layer (6144).
inline constexpr int kTokenValues = kColumns * kRowValues;

// The hash tables of both Engram layers (engram.py's NgramHash buffers).
struct HashTables {
    struct Table {
        int layer;           // model layer id
        std::uint64_t rows;  // the table's row count
        std::array<std::int64_t, kColumns> primes, offsets;
        std::array<std::int64_t, kMultipliers> multipliers;
    };
    std::array<Table, kEngramLayers> tables;
    std::vector<std::int32_t> token_map;  // token id -> compressed id
    std::int64_t pad_id;                  // compressed

    // Checks every table: primes >= 2, 0 <= offset, offset + prime <= rows <= 2^32, compressed ids >= 0.
    // Errors throw std::runtime_error naming `path` and the item.
    void validate(const std::filesystem::path& path) const;

    static HashTables from(const GgufSet&);
};

// DeepSeek's n-gram hashing; const, thread-safe, allocates nothing after construction.
class HashPolicy {
public:
    explicit HashPolicy(HashTables);
    static std::unique_ptr<HashPolicy> open(const GgufSet&);

    int history() const { return kHistory; }
    int layers() const { return kEngramLayers; }
    int columns() const { return kColumns; }
    std::int32_t vocab() const { return static_cast<std::int32_t>(tables_.token_map.size()); }
    // The row ids of `id` at Engram layer `layer` (0 .. layers() - 1) after `previous`: the Session's last ids,
    // oldest first, at most history() of them (fewer near the sequence start; the policy pads).
    void rows(int layer, std::span<const std::int32_t> previous, std::int32_t id, std::span<std::uint32_t> out) const;
    const HashTables& tables() const { return tables_; }

private:
    HashTables tables_;
};

// E4M3fn values then one E8M0 scale per 32 -> bf16 (value * scale in fp32, RNE; NaN codes and scale give NaN);
// out.size() a multiple of 32, row.size() = out.size() * 33 / 32, else std::invalid_argument.
void dequantize_e4m3(std::span<const std::byte> row, std::span<BFloat16> out);

// Dequantizes one 256-value Engram row of `type` (I8 native 264 B, Q8_0 272 B, Q6_K 210 B,
// IQ4_NL 144 B, Q5_K 176 B, or BF16 512 B) into `out` (256 BFloat16 values).
// Throws std::invalid_argument on unsupported type or mismatched byte/output length.
void dequantize_engram_row(gguf::Type type, std::span<const std::byte> raw, std::span<BFloat16> out);

}  // namespace amiom::engram
