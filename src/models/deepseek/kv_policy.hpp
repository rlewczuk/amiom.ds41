// SPDX-License-Identifier: Apache-2.0

// DeepSeek's Prompt Cache layout, format 1: the compressed rows of each KV source,
// the window ring and the ratio-2 compressor state.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace amiom::models::deepseek {

struct KvSource {  // one row per `ratio` positions
    std::int32_t layer, ratio;
    std::uint32_t kv_row_bytes, key_row_bytes;
};
struct KvLayout {
    std::uint32_t format = 1;
    std::vector<KvSource> sources;
    std::int32_t ring_layers = 0, ring_positions = 0;
    std::uint32_t ring_row_bytes = 0, state_bytes = 0;
};

struct FakeCell {  // one 16-B row of the fake's payloads
    std::uint64_t tag;
    std::int64_t position;
};

class Format1Policy {
public:
    explicit Format1Policy(KvLayout);
    std::uint32_t format() const { return layout_.format; }
    std::int64_t row_align() const { return 2; }
    std::size_t rows_bytes(std::int64_t first, std::int64_t end) const;
    std::vector<std::byte> slice_rows(
        std::int64_t begin, std::int64_t end, std::int64_t first, std::span<const std::byte> rows) const;
    std::size_t point_bytes(std::int64_t R) const;
    bool readable(std::int64_t R, std::int64_t position) const;
    const KvLayout& layout() const { return layout_; }

private:
    KvLayout layout_;
};

class FakeFormat1Policy final : public Format1Policy {
public:
    static constexpr std::size_t kCellBytes = 16;
    FakeFormat1Policy();
    std::vector<FakeCell> row_cells(std::int64_t first, std::int64_t end) const;
    std::vector<FakeCell> point_cells(std::int64_t R) const;
};

KvLayout device_layout();
KvLayout compact_device_layout();

}  // namespace amiom::models::deepseek
