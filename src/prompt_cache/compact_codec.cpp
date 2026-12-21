// SPDX-License-Identifier: Apache-2.0

#include "amiom/prompt_cache/compact_codec.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace amiom::prompt_cache {

namespace {

static_assert(std::endian::native == std::endian::little, "compact_codec assumes a little-endian host");

constexpr char kPointMagic[4] = {'A', 'M', 'R', 'P'};
constexpr std::uint16_t kPointVersion = 1;
constexpr std::uint32_t kKnownPointFlags = kFlagHasCarry | kFlagHasDsparkTaps | kFlagHasTailRows;
constexpr std::uint8_t kMaxEngramTailLen = 3;

template <class T>
void put_le(std::span<std::byte> out, std::size_t at, T value) {
    std::memcpy(out.data() + at, &value, sizeof(T));
}

template <class T>
T get_le(std::span<const std::byte> in, std::size_t at) {
    T value{};
    std::memcpy(&value, in.data() + at, sizeof(T));
    return value;
}

bool try_add(std::size_t a, std::size_t b, std::size_t& out) {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

bool try_mul(std::size_t a, std::size_t b, std::size_t& out) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

bool fits_u32(std::size_t v) { return v <= std::numeric_limits<std::uint32_t>::max(); }

bool valid_engram_lookback(const EngramLookback& engram, std::int64_t position) {
    if (position < 0 || engram.next_pos != position) {
        return false;
    }
    const std::int64_t expected_tail_len = position < static_cast<std::int64_t>(kMaxEngramTailLen)
                                               ? position
                                               : static_cast<std::int64_t>(kMaxEngramTailLen);
    if (static_cast<std::int64_t>(engram.tail_len) != expected_tail_len) {
        return false;
    }
    for (std::int64_t i = 0; i < expected_tail_len; ++i) {
        if (engram.tail[static_cast<std::size_t>(i)] < 0) {
            return false;
        }
    }
    return true;
}

struct PointGeometry {
    std::uint32_t flags = kFlagNone;
    std::uint32_t tail_tokens = 0;
    std::uint32_t swa_layers = 0;
    std::uint32_t swa_bytes = 0;
    std::uint32_t carry_bytes = 0;
    std::uint32_t dspark_tap_bytes = 0;
    std::uint32_t tail_bytes = 0;
    std::size_t total_bytes = 0;
};

std::optional<PointGeometry> try_compute_point_geometry(
    const CompactFormatSpec& spec, std::int64_t position, bool with_dspark_taps) {
    if (position < 0 || spec.block_tokens <= 0 || spec.block_tokens % 2 != 0 || spec.swa_layers <= 0 ||
        spec.swa_positions <= 0) {
        return std::nullopt;
    }

    std::size_t swa_rows = 0;
    std::size_t swa_bytes = 0;
    if (!try_mul(static_cast<std::size_t>(spec.swa_layers), static_cast<std::size_t>(spec.swa_positions), swa_rows) ||
        !try_mul(swa_rows, spec.swa_row_bytes, swa_bytes) || !fits_u32(swa_bytes)) {
        return std::nullopt;
    }

    std::size_t ratio2_sources = 0;
    for (const BlockSourceSpec& src : spec.sources) {
        if (src.ratio <= 0 || spec.block_tokens % src.ratio != 0) {
            return std::nullopt;
        }
        if (src.ratio == 2) {
            ++ratio2_sources;
        }
    }

    const bool has_carry = (position % 2 != 0) && ratio2_sources > 0 && spec.carry_bytes_per_source > 0;
    std::size_t carry_bytes = 0;
    if (has_carry) {
        if (!try_mul(ratio2_sources, spec.carry_bytes_per_source, carry_bytes) || !fits_u32(carry_bytes)) {
            return std::nullopt;
        }
    }

    std::uint32_t dspark_tap_bytes = 0;
    if (with_dspark_taps) {
        if (spec.dspark_tap_bytes == 0) {
            return std::nullopt;
        }
        dspark_tap_bytes = spec.dspark_tap_bytes;
    }

    const std::int64_t tail_tokens_i64 = position % spec.block_tokens;
    const bool has_tail = tail_tokens_i64 != 0;
    std::size_t tail_bytes = 0;
    if (has_tail) {
        const std::int64_t block_start = position - tail_tokens_i64;
        for (const BlockSourceSpec& src : spec.sources) {
            const auto rows = static_cast<std::size_t>(position / src.ratio - block_start / src.ratio);
            std::size_t kv_len = 0;
            std::size_t key_len = 0;
            if (!try_mul(rows, src.kv_row_bytes, kv_len) || !try_mul(rows, src.key_row_bytes, key_len) ||
                !try_add(tail_bytes, kv_len, tail_bytes) || !try_add(tail_bytes, key_len, tail_bytes)) {
                return std::nullopt;
            }
        }
        if (!fits_u32(tail_bytes)) {
            return std::nullopt;
        }
    }

    std::size_t total = kCompactPointHeaderBytes;
    if (!try_add(total, swa_bytes, total) || !try_add(total, carry_bytes, total) ||
        !try_add(total, kEngramLookbackWireBytes, total) || !try_add(total, dspark_tap_bytes, total) ||
        !try_add(total, tail_bytes, total)) {
        return std::nullopt;
    }

    PointGeometry g;
    g.flags = (has_carry ? kFlagHasCarry : kFlagNone) | (with_dspark_taps ? kFlagHasDsparkTaps : kFlagNone) |
              (has_tail ? kFlagHasTailRows : kFlagNone);
    g.tail_tokens = static_cast<std::uint32_t>(tail_tokens_i64);
    g.swa_layers = static_cast<std::uint32_t>(spec.swa_layers);
    g.swa_bytes = static_cast<std::uint32_t>(swa_bytes);
    g.carry_bytes = static_cast<std::uint32_t>(carry_bytes);
    g.dspark_tap_bytes = dspark_tap_bytes;
    g.tail_bytes = static_cast<std::uint32_t>(tail_bytes);
    g.total_bytes = total;
    return g;
}

PointGeometry compute_point_geometry_or_throw(
    const CompactFormatSpec& spec, std::int64_t position, bool with_dspark_taps, const char* caller) {
    const std::optional<PointGeometry> g = try_compute_point_geometry(spec, position, with_dspark_taps);
    if (!g.has_value()) {
        throw std::invalid_argument(
            std::string(caller) + ": invalid CompactFormatSpec or position " + std::to_string(position));
    }
    return *g;
}

std::size_t checked_add(std::size_t a, std::size_t b, const char* caller) {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        throw std::invalid_argument(std::string(caller) + ": byte size overflow");
    }
    return a + b;
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* caller) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::invalid_argument(std::string(caller) + ": byte size overflow");
    }
    return a * b;
}

void validate_plan(const BlockLayoutPlan& plan, const char* caller) {
    if (plan.world_size != 1 && plan.world_size != 4) {
        throw std::invalid_argument(
            std::string(caller) + ": unsupported world_size " + std::to_string(plan.world_size));
    }
    if (plan.canonical_rank != 0) {
        throw std::invalid_argument(
            std::string(caller) + ": canonical_rank must be 0, got " + std::to_string(plan.canonical_rank));
    }
    if (plan.first_pos < 0 || plan.end_pos < plan.first_pos || plan.first_pos % 2 != 0) {
        throw std::invalid_argument(
            std::string(caller) + ": invalid range [" + std::to_string(plan.first_pos) + ", " +
            std::to_string(plan.end_pos) + ")");
    }
    for (std::size_t i = 0; i < plan.slices.size(); ++i) {
        const BlockSlice& slice = plan.slices[i];
        if (slice.row_count < 0 || slice.byte_offset > plan.total_bytes ||
            slice.byte_length > plan.total_bytes - slice.byte_offset) {
            throw std::invalid_argument(std::string(caller) + ": slice " + std::to_string(i) + " out of plan bounds");
        }
    }
}

void validate_rank_slice_table(
    const BlockLayoutPlan& plan,
    std::span<const std::span<const std::span<std::byte>>> rank_slices,
    const char* caller) {
    if (rank_slices.size() != static_cast<std::size_t>(plan.world_size)) {
        throw std::invalid_argument(
            std::string(caller) + ": expected " + std::to_string(plan.world_size) + " ranks, got " +
            std::to_string(rank_slices.size()));
    }
    for (std::size_t r = 0; r < rank_slices.size(); ++r) {
        if (rank_slices[r].size() != plan.slices.size()) {
            throw std::invalid_argument(
                std::string(caller) + ": rank " + std::to_string(r) + " expected " +
                std::to_string(plan.slices.size()) + " slices, got " + std::to_string(rank_slices[r].size()));
        }
        for (std::size_t i = 0; i < plan.slices.size(); ++i) {
            if (rank_slices[r][i].size() != plan.slices[i].byte_length) {
                throw std::invalid_argument(
                    std::string(caller) + ": rank " + std::to_string(r) + " slice " + std::to_string(i) + " expected " +
                    std::to_string(plan.slices[i].byte_length) + " bytes, got " +
                    std::to_string(rank_slices[r][i].size()));
            }
        }
    }
}

}  // namespace

CompactFormatSpec compact_format_spec_v2() {
    return CompactFormatSpec{
        .kv_format = 2,
        .block_tokens = 512,
        .sources = {{
            {.layer = 2, .ratio = 2, .kv_row_bytes = 288, .key_row_bytes = 68},
            {.layer = 8, .ratio = 2, .kv_row_bytes = 288, .key_row_bytes = 68},
            {.layer = 14, .ratio = 2, .kv_row_bytes = 288, .key_row_bytes = 68},
            {.layer = 20, .ratio = 1, .kv_row_bytes = 288, .key_row_bytes = 68},
        }},
        .swa_layers = 40,
        .swa_positions = 127,
        .swa_row_bytes = 528,
        .carry_bytes_per_source = 4096,
        .dspark_tap_bytes = 3'932'160,
    };
}

CompactFormatSpec bf16_format_spec_v1() {
    return CompactFormatSpec{
        .kv_format = 1,
        .block_tokens = 512,
        .sources = {{
            {.layer = 2, .ratio = 2, .kv_row_bytes = 1024, .key_row_bytes = 256},
            {.layer = 8, .ratio = 2, .kv_row_bytes = 1024, .key_row_bytes = 256},
            {.layer = 14, .ratio = 2, .kv_row_bytes = 1024, .key_row_bytes = 256},
            {.layer = 20, .ratio = 1, .kv_row_bytes = 1024, .key_row_bytes = 256},
        }},
        .swa_layers = 40,
        .swa_positions = 127,
        .swa_row_bytes = 1024,
        .carry_bytes_per_source = 4096,
        .dspark_tap_bytes = 3'932'160,
    };
}

BlockLayoutPlan plan_canonical_block(
    const CompactFormatSpec& spec, std::int64_t first_pos, std::int64_t end_pos, std::int32_t world_size) {
    if (world_size != 1 && world_size != 4) {
        throw std::invalid_argument(
            "plan_canonical_block: world_size must be 1 or 4, got " + std::to_string(world_size));
    }
    if (first_pos < 0 || end_pos < first_pos) {
        throw std::invalid_argument(
            "plan_canonical_block: invalid range [" + std::to_string(first_pos) + ", " + std::to_string(end_pos) + ")");
    }
    if (first_pos % 2 != 0) {
        throw std::invalid_argument("plan_canonical_block: first_pos " + std::to_string(first_pos) + " must be even");
    }

    BlockLayoutPlan plan;
    plan.kv_format = spec.kv_format;
    plan.canonical_rank = 0;
    plan.world_size = world_size;
    plan.first_pos = first_pos;
    plan.end_pos = end_pos;
    plan.slices.reserve(spec.sources.size() * 2);

    std::size_t offset = 0;
    for (const BlockSourceSpec& src : spec.sources) {
        if (src.ratio <= 0 || first_pos % src.ratio != 0) {
            throw std::invalid_argument(
                "plan_canonical_block: invalid ratio " + std::to_string(src.ratio) + " for layer " +
                std::to_string(src.layer));
        }
        const std::int64_t rows = end_pos / src.ratio - first_pos / src.ratio;
        const auto rows_sz = static_cast<std::size_t>(rows);

        const std::size_t kv_len = checked_mul(rows_sz, src.kv_row_bytes, "plan_canonical_block");
        const std::size_t after_kv = checked_add(offset, kv_len, "plan_canonical_block");
        plan.slices.push_back(
            BlockSlice{
                .layer = src.layer,
                .ratio = src.ratio,
                .is_key = false,
                .byte_offset = offset,
                .byte_length = kv_len,
                .row_count = rows,
                .row_bytes = src.kv_row_bytes,
            });
        offset = after_kv;

        const std::size_t key_len = checked_mul(rows_sz, src.key_row_bytes, "plan_canonical_block");
        const std::size_t after_key = checked_add(offset, key_len, "plan_canonical_block");
        plan.slices.push_back(
            BlockSlice{
                .layer = src.layer,
                .ratio = src.ratio,
                .is_key = true,
                .byte_offset = offset,
                .byte_length = key_len,
                .row_count = rows,
                .row_bytes = src.key_row_bytes,
            });
        offset = after_key;
    }

    plan.total_bytes = offset;
    return plan;
}

void encode_canonical_block(
    const BlockLayoutPlan& plan, std::span<const std::span<const std::byte>> rank0_slices, std::span<std::byte> out) {
    validate_plan(plan, "encode_canonical_block");
    if (rank0_slices.size() != plan.slices.size()) {
        throw std::invalid_argument(
            "encode_canonical_block: expected " + std::to_string(plan.slices.size()) + " slices, got " +
            std::to_string(rank0_slices.size()));
    }
    if (out.size() != plan.total_bytes) {
        throw std::invalid_argument(
            "encode_canonical_block: expected output size " + std::to_string(plan.total_bytes) + ", got " +
            std::to_string(out.size()));
    }
    for (std::size_t i = 0; i < plan.slices.size(); ++i) {
        if (rank0_slices[i].size() != plan.slices[i].byte_length) {
            throw std::invalid_argument(
                "encode_canonical_block: slice " + std::to_string(i) + " expected " +
                std::to_string(plan.slices[i].byte_length) + " bytes, got " + std::to_string(rank0_slices[i].size()));
        }
    }

    for (std::size_t i = 0; i < plan.slices.size(); ++i) {
        const BlockSlice& slice = plan.slices[i];
        if (slice.byte_length > 0) {
            std::memcpy(out.data() + slice.byte_offset, rank0_slices[i].data(), slice.byte_length);
        }
    }
}

void decode_broadcast_block(
    const BlockLayoutPlan& plan,
    std::span<const std::byte> canonical_in,
    std::span<const std::span<const std::span<std::byte>>> rank_dst_slices) {
    validate_plan(plan, "decode_broadcast_block");
    if (canonical_in.size() != plan.total_bytes) {
        throw std::invalid_argument(
            "decode_broadcast_block: expected input size " + std::to_string(plan.total_bytes) + ", got " +
            std::to_string(canonical_in.size()));
    }
    validate_rank_slice_table(plan, rank_dst_slices, "decode_broadcast_block");

    for (std::size_t r = 0; r < rank_dst_slices.size(); ++r) {
        for (std::size_t i = 0; i < plan.slices.size(); ++i) {
            const BlockSlice& slice = plan.slices[i];
            if (slice.byte_length > 0) {
                std::memcpy(rank_dst_slices[r][i].data(), canonical_in.data() + slice.byte_offset, slice.byte_length);
            }
        }
    }
}

bool verify_rank_replication(
    const BlockLayoutPlan& plan, std::span<const std::span<const std::span<std::byte>>> all_rank_slices) {
    validate_plan(plan, "verify_rank_replication");
    validate_rank_slice_table(plan, all_rank_slices, "verify_rank_replication");

    for (std::size_t r = 1; r < all_rank_slices.size(); ++r) {
        for (std::size_t i = 0; i < plan.slices.size(); ++i) {
            const std::size_t len = plan.slices[i].byte_length;
            if (len > 0 && std::memcmp(all_rank_slices[0][i].data(), all_rank_slices[r][i].data(), len) != 0) {
                return false;
            }
        }
    }
    return true;
}

std::size_t restore_point_bytes(const CompactFormatSpec& spec, std::int64_t position, bool with_dspark_taps) {
    return compute_point_geometry_or_throw(spec, position, with_dspark_taps, "restore_point_bytes").total_bytes;
}

void encode_restore_point(
    const CompactFormatSpec& spec, const CompactRestorePointView& view, std::span<std::byte> out) {
    if (view.kv_format != spec.kv_format) {
        throw std::invalid_argument(
            "encode_restore_point: kv_format " + std::to_string(view.kv_format) + " does not match spec " +
            std::to_string(spec.kv_format));
    }
    const bool has_dspark = !view.dspark_taps.empty();
    const PointGeometry geom = compute_point_geometry_or_throw(spec, view.position, has_dspark, "encode_restore_point");

    if (view.swa.size() != geom.swa_bytes) {
        throw std::invalid_argument(
            "encode_restore_point: expected swa size " + std::to_string(geom.swa_bytes) + ", got " +
            std::to_string(view.swa.size()));
    }
    if (view.carry.size() != geom.carry_bytes) {
        throw std::invalid_argument(
            "encode_restore_point: expected carry size " + std::to_string(geom.carry_bytes) + ", got " +
            std::to_string(view.carry.size()));
    }
    if (!valid_engram_lookback(view.engram, view.position)) {
        throw std::invalid_argument(
            "encode_restore_point: invalid engram look-back for position " + std::to_string(view.position));
    }
    if (view.dspark_taps.size() != geom.dspark_tap_bytes) {
        throw std::invalid_argument(
            "encode_restore_point: expected dspark_taps size " + std::to_string(geom.dspark_tap_bytes) + ", got " +
            std::to_string(view.dspark_taps.size()));
    }
    if (view.tail_rows.size() != geom.tail_bytes) {
        throw std::invalid_argument(
            "encode_restore_point: expected tail_rows size " + std::to_string(geom.tail_bytes) + ", got " +
            std::to_string(view.tail_rows.size()));
    }
    if (out.size() != geom.total_bytes) {
        throw std::invalid_argument(
            "encode_restore_point: expected output size " + std::to_string(geom.total_bytes) + ", got " +
            std::to_string(out.size()));
    }

    // 64 B fixed little-endian header with zero uninitialized padding.
    std::memset(out.data(), 0, kCompactPointHeaderBytes);
    std::memcpy(out.data(), kPointMagic, sizeof(kPointMagic));
    put_le<std::uint16_t>(out, 4, kPointVersion);
    put_le<std::uint16_t>(out, 6, 0);
    put_le<std::uint32_t>(out, 8, spec.kv_format);
    put_le<std::uint32_t>(out, 12, geom.flags);
    put_le<std::int64_t>(out, 16, view.position);
    put_le<std::uint32_t>(out, 24, geom.tail_tokens);
    put_le<std::uint32_t>(out, 28, geom.swa_layers);
    put_le<std::uint32_t>(out, 32, geom.swa_bytes);
    put_le<std::uint32_t>(out, 36, geom.carry_bytes);
    put_le<std::uint32_t>(out, 40, static_cast<std::uint32_t>(kEngramLookbackWireBytes));
    put_le<std::uint32_t>(out, 44, geom.dspark_tap_bytes);
    put_le<std::uint32_t>(out, 48, geom.tail_bytes);
    put_le<std::uint32_t>(out, 52, 0);
    put_le<std::uint64_t>(out, 56, static_cast<std::uint64_t>(geom.total_bytes));

    std::size_t at = kCompactPointHeaderBytes;
    if (!view.swa.empty()) {
        std::memcpy(out.data() + at, view.swa.data(), view.swa.size());
        at += view.swa.size();
    }
    if (!view.carry.empty()) {
        std::memcpy(out.data() + at, view.carry.data(), view.carry.size());
        at += view.carry.size();
    }

    // 24 B EngramLookback wire section: i64 next_pos, i32 tail[3], u8 tail_len, 3x u8 zero pad.
    put_le<std::int64_t>(out, at + 0, view.engram.next_pos);
    put_le<std::int32_t>(out, at + 8, view.engram.tail[0]);
    put_le<std::int32_t>(out, at + 12, view.engram.tail[1]);
    put_le<std::int32_t>(out, at + 16, view.engram.tail[2]);
    put_le<std::uint8_t>(out, at + 20, view.engram.tail_len);
    out[at + 21] = std::byte{0};
    out[at + 22] = std::byte{0};
    out[at + 23] = std::byte{0};
    at += kEngramLookbackWireBytes;

    if (!view.dspark_taps.empty()) {
        std::memcpy(out.data() + at, view.dspark_taps.data(), view.dspark_taps.size());
        at += view.dspark_taps.size();
    }
    if (!view.tail_rows.empty()) {
        std::memcpy(out.data() + at, view.tail_rows.data(), view.tail_rows.size());
        at += view.tail_rows.size();
    }
}

std::optional<CompactRestorePointView> decode_restore_point(
    const CompactFormatSpec& spec, std::span<const std::byte> in) {
    if (in.size() < kCompactPointHeaderBytes) {
        return std::nullopt;
    }
    if (std::memcmp(in.data(), kPointMagic, sizeof(kPointMagic)) != 0) {
        return std::nullopt;
    }

    const auto version = get_le<std::uint16_t>(in, 4);
    const auto reserved0 = get_le<std::uint16_t>(in, 6);
    const auto kv_format = get_le<std::uint32_t>(in, 8);
    const auto flags = get_le<std::uint32_t>(in, 12);
    const auto position = get_le<std::int64_t>(in, 16);
    const auto tail_tokens = get_le<std::uint32_t>(in, 24);
    const auto swa_layers = get_le<std::uint32_t>(in, 28);
    const auto swa_bytes = get_le<std::uint32_t>(in, 32);
    const auto carry_bytes = get_le<std::uint32_t>(in, 36);
    const auto engram_bytes = get_le<std::uint32_t>(in, 40);
    const auto dspark_tap_bytes = get_le<std::uint32_t>(in, 44);
    const auto tail_bytes = get_le<std::uint32_t>(in, 48);
    const auto reserved1 = get_le<std::uint32_t>(in, 52);
    const auto total_bytes = get_le<std::uint64_t>(in, 56);

    if (version != kPointVersion || reserved0 != 0 || reserved1 != 0 || kv_format != spec.kv_format ||
        (flags & ~kKnownPointFlags) != 0 || position < 0 || engram_bytes != kEngramLookbackWireBytes) {
        return std::nullopt;
    }

    const bool has_dspark = (flags & kFlagHasDsparkTaps) != 0;
    const std::optional<PointGeometry> geom = try_compute_point_geometry(spec, position, has_dspark);
    if (!geom.has_value()) {
        return std::nullopt;
    }

    if (flags != geom->flags || tail_tokens != geom->tail_tokens || swa_layers != geom->swa_layers ||
        swa_bytes != geom->swa_bytes || carry_bytes != geom->carry_bytes ||
        dspark_tap_bytes != geom->dspark_tap_bytes || tail_bytes != geom->tail_bytes ||
        total_bytes != static_cast<std::uint64_t>(geom->total_bytes) || in.size() != geom->total_bytes) {
        return std::nullopt;
    }

    std::size_t at = kCompactPointHeaderBytes;
    CompactRestorePointView view;
    view.kv_format = kv_format;
    view.position = position;
    view.swa = in.subspan(at, swa_bytes);
    at += swa_bytes;
    view.carry = in.subspan(at, carry_bytes);
    at += carry_bytes;

    if (in[at + 21] != std::byte{0} || in[at + 22] != std::byte{0} || in[at + 23] != std::byte{0}) {
        return std::nullopt;
    }
    view.engram.next_pos = get_le<std::int64_t>(in, at + 0);
    view.engram.tail[0] = get_le<std::int32_t>(in, at + 8);
    view.engram.tail[1] = get_le<std::int32_t>(in, at + 12);
    view.engram.tail[2] = get_le<std::int32_t>(in, at + 16);
    view.engram.tail_len = get_le<std::uint8_t>(in, at + 20);
    if (!valid_engram_lookback(view.engram, position)) {
        return std::nullopt;
    }
    at += kEngramLookbackWireBytes;

    view.dspark_taps = in.subspan(at, dspark_tap_bytes);
    at += dspark_tap_bytes;
    view.tail_rows = in.subspan(at, tail_bytes);
    return view;
}

}  // namespace amiom::prompt_cache
