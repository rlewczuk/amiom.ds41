// SPDX-License-Identifier: Apache-2.0

// Pure-host 1x TP-deduplicated 512-token Cache Block layout planner/codec and
// compact Restore Point binary codec for kv_format = 2 (CompactFp4Fp8) and
// kv_format = 1 (Bf16Debug). Strictly HIP-free with zero engine/model dependencies.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace amiom::prompt_cache {

struct BlockSourceSpec {
    std::int32_t layer = 0;
    std::int32_t ratio = 1;
    std::uint32_t kv_row_bytes = 0;
    std::uint32_t key_row_bytes = 0;
};

struct CompactFormatSpec {
    std::uint32_t kv_format = 2;
    std::int32_t block_tokens = 512;
    std::array<BlockSourceSpec, 4> sources = {{
        {.layer = 2, .ratio = 2, .kv_row_bytes = 288, .key_row_bytes = 68},
        {.layer = 8, .ratio = 2, .kv_row_bytes = 288, .key_row_bytes = 68},
        {.layer = 14, .ratio = 2, .kv_row_bytes = 288, .key_row_bytes = 68},
        {.layer = 20, .ratio = 1, .kv_row_bytes = 288, .key_row_bytes = 68},
    }};
    std::int32_t swa_layers = 40;
    std::int32_t swa_positions = 127;
    std::uint32_t swa_row_bytes = 528;
    std::uint32_t carry_bytes_per_source = 4096;
    std::uint32_t dspark_tap_bytes = 3'932'160;
};

CompactFormatSpec compact_format_spec_v2();  // kv_format = 2 (CompactFp4Fp8)
CompactFormatSpec bf16_format_spec_v1();     // kv_format = 1 (Bf16Debug)

struct BlockSlice {
    std::int32_t layer = 0;
    std::int32_t ratio = 1;
    bool is_key = false;
    std::size_t byte_offset = 0;
    std::size_t byte_length = 0;
    std::int64_t row_count = 0;
    std::uint32_t row_bytes = 0;
};

struct BlockLayoutPlan {
    std::uint32_t kv_format = 2;
    std::int32_t canonical_rank = 0;
    std::int32_t world_size = 4;
    std::int64_t first_pos = 0;
    std::int64_t end_pos = 512;
    std::size_t total_bytes = 0;
    std::vector<BlockSlice> slices;  // {L2, L8, L14, L20}, KV then Index K per source
};

BlockLayoutPlan plan_canonical_block(
    const CompactFormatSpec& spec, std::int64_t first_pos, std::int64_t end_pos, std::int32_t world_size = 4);

void encode_canonical_block(
    const BlockLayoutPlan& plan, std::span<const std::span<const std::byte>> rank0_slices, std::span<std::byte> out);

void decode_broadcast_block(
    const BlockLayoutPlan& plan,
    std::span<const std::byte> canonical_in,
    std::span<const std::span<const std::span<std::byte>>> rank_dst_slices);

bool verify_rank_replication(
    const BlockLayoutPlan& plan, std::span<const std::span<const std::span<std::byte>>> all_rank_slices);

// Engram look-back state carried by a Restore Point (matches
// amiom::engram::SessionHasherState, kHistory = 3). For a Restore Point at
// position R the look-back must satisfy: next_pos == R,
// tail_len == min(3, R), and every active ID tail[0..tail_len) is nonnegative.
// Slots tail[tail_len..3) are inactive and opaque: they are preserved verbatim
// on the wire and never inspected. Vocabulary upper bounds and prompt matching
// are checked outside this codec (KvIo::valid_engram_lookback,
// DevicePromptCache::restore_hold).
struct EngramLookback {
    std::int64_t next_pos = 0;
    std::array<std::int32_t, 3> tail{};  // matches amiom::engram::SessionHasherState (kHistory = 3)
    std::uint8_t tail_len = 0;
};

enum CompactPointFlags : std::uint32_t {
    kFlagNone = 0,
    kFlagHasCarry = 1u << 0,
    kFlagHasDsparkTaps = 1u << 1,
    kFlagHasTailRows = 1u << 2,
};

inline constexpr std::size_t kCompactPointHeaderBytes = 64;
inline constexpr std::size_t kEngramLookbackWireBytes = 24;

struct CompactRestorePointView {
    std::uint32_t kv_format = 2;
    std::int64_t position = 0;
    std::span<const std::byte> swa;    // all 40 layers L0..39: 40 * 127 * swa_row_bytes
    std::span<const std::byte> carry;  // 3 * 4096 B at odd position, empty at even
    EngramLookback engram;
    std::span<const std::byte> dspark_taps;  // 3,932,160 B when present, empty when absent
    std::span<const std::byte> tail_rows;    // rows [floor(R/512)*512, R), empty when R % 512 == 0
};

std::size_t restore_point_bytes(const CompactFormatSpec& spec, std::int64_t position, bool with_dspark_taps);

// Encodes a Restore Point. The Engram look-back must satisfy the EngramLookback
// invariant for view.position; inactive tail slots are serialized verbatim.
// Throws std::invalid_argument on invalid input (including an invalid look-back)
// before modifying out.
void encode_restore_point(const CompactFormatSpec& spec, const CompactRestorePointView& view, std::span<std::byte> out);

// Decodes a Restore Point. Returns std::nullopt if the buffer is malformed or its
// Engram look-back violates the EngramLookback invariant for its position;
// inactive tail slots are returned verbatim without validation.
std::optional<CompactRestorePointView> decode_restore_point(
    const CompactFormatSpec& spec, std::span<const std::byte> in);

}  // namespace amiom::prompt_cache
