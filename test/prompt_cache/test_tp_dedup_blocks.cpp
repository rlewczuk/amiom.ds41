// SPDX-License-Identifier: Apache-2.0

// Pure-host tests for 1x TP-deduplicated 512-token Cache Blocks (kv_format = 2 and 1),
// namespace separation, and compact Restore Point binary codec.

#include <doctest/doctest.h>
#include <cstdlib>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "amiom/engram/policy.hpp"
#include "amiom/prompt_cache/compact_codec.hpp"
#include "amiom/prompt_cache/key.hpp"
#include "models/deepseek/kv_policy.hpp"

namespace pc = amiom::prompt_cache;
namespace deepseek = amiom::models::deepseek;

namespace {

std::vector<std::byte> make_pattern(std::size_t n, std::uint32_t seed) {
    std::vector<std::byte> out(n);
    std::uint32_t state = seed ^ 0x9e3779b9u;
    for (std::size_t i = 0; i < n; ++i) {
        state = state * 1664525u + 1013904223u;
        out[i] = static_cast<std::byte>((state >> 24) & 0xffu);
    }
    return out;
}

struct RankStorage {
    std::vector<std::vector<std::byte>> slices;
    std::vector<std::span<std::byte>> mut_spans;
    std::vector<std::span<const std::byte>> const_spans;

    explicit RankStorage(const pc::BlockLayoutPlan& plan, std::uint32_t seed, bool fill) {
        slices.reserve(plan.slices.size());
        mut_spans.reserve(plan.slices.size());
        const_spans.reserve(plan.slices.size());
        for (std::size_t i = 0; i < plan.slices.size(); ++i) {
            const std::size_t len = plan.slices[i].byte_length;
            if (fill) {
                slices.push_back(make_pattern(len, seed + static_cast<std::uint32_t>(i * 17)));
            } else {
                slices.emplace_back(len, std::byte{0xA5});
            }
            mut_spans.emplace_back(slices.back());
            const_spans.emplace_back(slices.back());
        }
    }
};

}  // namespace

TEST_CASE("tp_dedup: namespace_key separates kv_format = 2 from kv_format = 1") {
    pc::NamespaceInputs v1{
        .files =
            {{"DeepSeek-V4.1-Flash-1214-00001.gguf", "0123456789abcdef0123456789abcdef"},
             {"tokenizer.json", "fedcba9876543210fedcba9876543210"}},
        .host_form = "amd-gfx1201-tp4",
        .kv_format = 1,
        .block_tokens = 512,
        .salt = "ds41-cache",
    };
    pc::NamespaceInputs v2 = v1;
    v2.kv_format = 2;

    CHECK(pc::namespace_key(v2) != pc::namespace_key(v1));
}

TEST_CASE("tp_dedup: compact_format_spec_v2 and bf16_format_spec_v1 match Format1Policy") {
    const pc::CompactFormatSpec v2 = pc::compact_format_spec_v2();
    CHECK(v2.kv_format == 2);
    CHECK(v2.block_tokens == 512);
    CHECK(v2.swa_layers == 40);
    CHECK(v2.swa_positions == 127);
    CHECK(v2.swa_row_bytes == 528);
    CHECK(v2.carry_bytes_per_source == 4096);
    CHECK(v2.dspark_tap_bytes == 3'932'160);

    const pc::CompactFormatSpec v1 = pc::bf16_format_spec_v1();
    CHECK(v1.kv_format == 1);
    CHECK(v1.block_tokens == 512);
    CHECK(v1.swa_layers == 40);
    CHECK(v1.swa_positions == 127);
    CHECK(v1.swa_row_bytes == 1024);
    CHECK(v1.carry_bytes_per_source == 4096);
    CHECK(v1.dspark_tap_bytes == 3'932'160);

    const deepseek::Format1Policy policy_v2(deepseek::compact_device_layout());
    const deepseek::Format1Policy policy_v1(deepseek::device_layout());

    const pc::BlockLayoutPlan plan_v2 = pc::plan_canonical_block(v2, 0, 512, 4);
    CHECK(plan_v2.kv_format == 2);
    CHECK(plan_v2.canonical_rank == 0);
    CHECK(plan_v2.world_size == 4);
    CHECK(plan_v2.first_pos == 0);
    CHECK(plan_v2.end_pos == 512);
    CHECK(plan_v2.total_bytes == 455'680);
    CHECK(plan_v2.total_bytes == policy_v2.rows_bytes(0, 512));
    CHECK(plan_v2.total_bytes * 4 == 1'822'720);
    REQUIRE(plan_v2.slices.size() == 8);

    // Exact slice order: {L2, L8, L14, L20}, KV then Index K per source.
    const std::array<std::int32_t, 4> expected_layers{2, 8, 14, 20};
    const std::array<std::int32_t, 4> expected_ratios{2, 2, 2, 1};
    const std::array<std::int64_t, 4> expected_rows{256, 256, 256, 512};
    std::size_t running_offset = 0;
    for (std::size_t s = 0; s < 4; ++s) {
        const pc::BlockSlice& kv = plan_v2.slices[2 * s];
        CHECK(kv.layer == expected_layers[s]);
        CHECK(kv.ratio == expected_ratios[s]);
        CHECK_FALSE(kv.is_key);
        CHECK(kv.row_count == expected_rows[s]);
        CHECK(kv.row_bytes == 288);
        CHECK(kv.byte_offset == running_offset);
        CHECK(kv.byte_length == static_cast<std::size_t>(expected_rows[s]) * 288);
        running_offset += kv.byte_length;

        const pc::BlockSlice& key = plan_v2.slices[2 * s + 1];
        CHECK(key.layer == expected_layers[s]);
        CHECK(key.ratio == expected_ratios[s]);
        CHECK(key.is_key);
        CHECK(key.row_count == expected_rows[s]);
        CHECK(key.row_bytes == 68);
        CHECK(key.byte_offset == running_offset);
        CHECK(key.byte_length == static_cast<std::size_t>(expected_rows[s]) * 68);
        running_offset += key.byte_length;
    }
    CHECK(running_offset == plan_v2.total_bytes);

    const pc::BlockLayoutPlan plan_v1 = pc::plan_canonical_block(v1, 0, 512, 4);
    CHECK(plan_v1.total_bytes == 1'638'400);
    CHECK(plan_v1.total_bytes == policy_v1.rows_bytes(0, 512));

    // Max-tail range [512, 1023) (511 tokens).
    const pc::BlockLayoutPlan tail_v2 = pc::plan_canonical_block(v2, 512, 1023, 4);
    CHECK(tail_v2.total_bytes == 454'256);
    CHECK(tail_v2.total_bytes == policy_v2.rows_bytes(512, 1023));

    const pc::BlockLayoutPlan tail_v1 = pc::plan_canonical_block(v1, 512, 1023, 4);
    CHECK(tail_v1.total_bytes == 1'633'280);
    CHECK(tail_v1.total_bytes == policy_v1.rows_bytes(512, 1023));

    // Cross-check exact slice layout compatibility with Format1Policy::slice_rows.
    const pc::BlockLayoutPlan full_plan = pc::plan_canonical_block(v2, 0, 21, 4);
    RankStorage full_src(full_plan, 77, true);
    std::vector<std::byte> packed_full(full_plan.total_bytes);
    pc::encode_canonical_block(full_plan, full_src.const_spans, packed_full);

    const std::vector<std::byte> policy_sliced = policy_v2.slice_rows(0, 21, 6, packed_full);

    const pc::BlockLayoutPlan sub_plan = pc::plan_canonical_block(v2, 6, 21, 4);
    std::vector<std::span<const std::byte>> sub_src_spans;
    sub_src_spans.reserve(sub_plan.slices.size());
    for (std::size_t i = 0; i < sub_plan.slices.size(); ++i) {
        const std::size_t skip_rows = static_cast<std::size_t>(6 / full_plan.slices[i].ratio);
        const std::size_t skip_bytes = skip_rows * full_plan.slices[i].row_bytes;
        sub_src_spans.push_back(full_src.const_spans[i].subspan(skip_bytes, sub_plan.slices[i].byte_length));
    }
    std::vector<std::byte> packed_sub(sub_plan.total_bytes);
    pc::encode_canonical_block(sub_plan, sub_src_spans, packed_sub);
    CHECK(packed_sub == policy_sliced);
}

TEST_CASE("tp_dedup: canonical encode, broadcast decode, and rank parity verification") {
    for (const pc::CompactFormatSpec& spec : {pc::compact_format_spec_v2(), pc::bf16_format_spec_v1()}) {
        for (const std::int32_t world_size : {1, 4}) {
            const pc::BlockLayoutPlan plan = pc::plan_canonical_block(spec, 0, 512, world_size);
            RankStorage rank0_src(plan, 1000u + spec.kv_format * 10u + static_cast<std::uint32_t>(world_size), true);

            std::vector<std::byte> canonical(plan.total_bytes, std::byte{0xFF});
            pc::encode_canonical_block(plan, rank0_src.const_spans, canonical);

            std::vector<RankStorage> dst_ranks;
            dst_ranks.reserve(static_cast<std::size_t>(world_size));
            for (int r = 0; r < world_size; ++r) {
                dst_ranks.emplace_back(plan, 0, false);
            }
            std::vector<std::span<const std::span<std::byte>>> rank_tables;
            rank_tables.reserve(static_cast<std::size_t>(world_size));
            for (int r = 0; r < world_size; ++r) {
                rank_tables.emplace_back(dst_ranks[static_cast<std::size_t>(r)].mut_spans);
            }

            pc::decode_broadcast_block(plan, canonical, rank_tables);
            CHECK(pc::verify_rank_replication(plan, rank_tables));

            for (int r = 0; r < world_size; ++r) {
                for (std::size_t i = 0; i < plan.slices.size(); ++i) {
                    CHECK(dst_ranks[static_cast<std::size_t>(r)].slices[i] == rank0_src.slices[i]);
                }
            }

            if (world_size == 4) {
                // Tampering with any non-zero rank breaks replication parity.
                for (int r = 1; r < 4; ++r) {
                    dst_ranks[static_cast<std::size_t>(r)].slices[3][0] ^= std::byte{0x01};
                    CHECK_FALSE(pc::verify_rank_replication(plan, rank_tables));
                    dst_ranks[static_cast<std::size_t>(r)].slices[3][0] ^= std::byte{0x01};
                    CHECK(pc::verify_rank_replication(plan, rank_tables));
                }
            }
        }
    }

    // Empty range (first_pos == end_pos) works safely with empty/null spans.
    const pc::BlockLayoutPlan empty_plan = pc::plan_canonical_block(pc::compact_format_spec_v2(), 512, 512, 4);
    CHECK(empty_plan.total_bytes == 0);
    std::array<std::span<const std::byte>, 8> empty_src{};
    pc::encode_canonical_block(empty_plan, empty_src, {});
    std::array<std::array<std::span<std::byte>, 8>, 4> empty_dst_storage{};
    std::array<std::span<const std::span<std::byte>>, 4> empty_dst{
        empty_dst_storage[0], empty_dst_storage[1], empty_dst_storage[2], empty_dst_storage[3]};
    pc::decode_broadcast_block(empty_plan, {}, empty_dst);
    CHECK(pc::verify_rank_replication(empty_plan, empty_dst));
}

TEST_CASE("tp_dedup: invalid arguments throw std::invalid_argument without mutating outputs") {
    const pc::CompactFormatSpec v2 = pc::compact_format_spec_v2();

    // plan_canonical_block validation.
    CHECK_THROWS_AS((void)pc::plan_canonical_block(v2, 0, 512, 0), std::invalid_argument);
    CHECK_THROWS_AS((void)pc::plan_canonical_block(v2, 0, 512, -1), std::invalid_argument);
    CHECK_THROWS_AS((void)pc::plan_canonical_block(v2, 0, 512, 2), std::invalid_argument);
    CHECK_THROWS_AS((void)pc::plan_canonical_block(v2, 0, 512, 8), std::invalid_argument);
    CHECK_THROWS_AS((void)pc::plan_canonical_block(v2, 1, 512, 4), std::invalid_argument);
    CHECK_THROWS_AS((void)pc::plan_canonical_block(v2, 511, 512, 4), std::invalid_argument);
    CHECK_THROWS_AS((void)pc::plan_canonical_block(v2, -2, 512, 4), std::invalid_argument);
    CHECK_THROWS_AS((void)pc::plan_canonical_block(v2, 512, 510, 4), std::invalid_argument);

    pc::CompactFormatSpec bad_ratio = v2;
    bad_ratio.sources[0].ratio = 0;
    CHECK_THROWS_AS((void)pc::plan_canonical_block(bad_ratio, 0, 512, 4), std::invalid_argument);

    // encode_canonical_block validation + strong exception safety.
    const pc::BlockLayoutPlan plan = pc::plan_canonical_block(v2, 0, 16, 4);
    RankStorage src(plan, 42, true);
    std::vector<std::byte> out(plan.total_bytes, std::byte{0x5A});
    const std::vector<std::byte> untouched = out;

    // Wrong out size.
    std::vector<std::byte> short_out(plan.total_bytes - 1, std::byte{0x5A});
    CHECK_THROWS_AS(pc::encode_canonical_block(plan, src.const_spans, short_out), std::invalid_argument);
    // Wrong slice count.
    CHECK_THROWS_AS(pc::encode_canonical_block(plan, std::span(src.const_spans).first(7), out), std::invalid_argument);
    CHECK(out == untouched);
    // Wrong slice length on last slice (earlier slices must not have been written).
    auto bad_src_spans = src.const_spans;
    bad_src_spans[7] = bad_src_spans[7].first(bad_src_spans[7].size() - 1);
    CHECK_THROWS_AS(pc::encode_canonical_block(plan, bad_src_spans, out), std::invalid_argument);
    CHECK(out == untouched);

    // decode_broadcast_block & verify_rank_replication validation.
    pc::encode_canonical_block(plan, src.const_spans, out);
    std::vector<RankStorage> dst_ranks;
    dst_ranks.reserve(4);
    for (int r = 0; r < 4; ++r) {
        dst_ranks.emplace_back(plan, 0, false);
    }
    std::vector<std::span<const std::span<std::byte>>> rank_tables;
    rank_tables.reserve(4);
    for (int r = 0; r < 4; ++r) {
        rank_tables.emplace_back(dst_ranks[static_cast<std::size_t>(r)].mut_spans);
    }

    // Wrong canonical_in size.
    CHECK_THROWS_AS(
        pc::decode_broadcast_block(plan, std::span(out).first(out.size() - 1), rank_tables), std::invalid_argument);
    // Wrong rank count.
    CHECK_THROWS_AS(pc::decode_broadcast_block(plan, out, std::span(rank_tables).first(3)), std::invalid_argument);
    CHECK_THROWS_AS((void)pc::verify_rank_replication(plan, std::span(rank_tables).first(3)), std::invalid_argument);

    // Wrong slice count on rank 3.
    rank_tables[3] = std::span(dst_ranks[3].mut_spans).first(7);
    CHECK_THROWS_AS(pc::decode_broadcast_block(plan, out, rank_tables), std::invalid_argument);
    CHECK_THROWS_AS((void)pc::verify_rank_replication(plan, rank_tables), std::invalid_argument);
    // Rank 0 must remain untouched on throw.
    CHECK(dst_ranks[0].slices[0] == std::vector<std::byte>(plan.slices[0].byte_length, std::byte{0xA5}));

    // Wrong slice byte length on rank 3, slice 7.
    rank_tables[3] = dst_ranks[3].mut_spans;
    auto bad_rank3_spans = dst_ranks[3].mut_spans;
    bad_rank3_spans[7] = bad_rank3_spans[7].first(bad_rank3_spans[7].size() - 1);
    rank_tables[3] = bad_rank3_spans;
    CHECK_THROWS_AS(pc::decode_broadcast_block(plan, out, rank_tables), std::invalid_argument);
    CHECK_THROWS_AS((void)pc::verify_rank_replication(plan, rank_tables), std::invalid_argument);
    CHECK(dst_ranks[0].slices[0] == std::vector<std::byte>(plan.slices[0].byte_length, std::byte{0xA5}));
}

namespace {

template <class T>
void put_le_test(std::vector<std::byte>& buf, std::size_t offset, T value) {
    std::memcpy(buf.data() + offset, &value, sizeof(T));
}

template <class T>
T get_le_test(std::span<const std::byte> buf, std::size_t offset) {
    T value{};
    std::memcpy(&value, buf.data() + offset, sizeof(T));
    return value;
}

struct OwnedRestorePoint {
    std::vector<std::byte> swa;
    std::vector<std::byte> carry;
    std::vector<std::byte> dspark_taps;
    std::vector<std::byte> tail_rows;
    pc::CompactRestorePointView view{};

    OwnedRestorePoint(const pc::CompactFormatSpec& spec, std::int64_t position, bool with_dspark, std::uint32_t seed) {
        const std::size_t swa_bytes = static_cast<std::size_t>(spec.swa_layers) *
                                      static_cast<std::size_t>(spec.swa_positions) * spec.swa_row_bytes;
        const std::size_t carry_bytes = (position % 2 != 0) ? (3u * spec.carry_bytes_per_source) : 0u;
        const std::size_t dspark_bytes = with_dspark ? spec.dspark_tap_bytes : 0u;
        const std::int64_t tail_tokens = position % spec.block_tokens;
        const std::size_t tail_bytes =
            (tail_tokens != 0) ? pc::plan_canonical_block(spec, position - tail_tokens, position, 1).total_bytes : 0u;

        swa = make_pattern(swa_bytes, seed + 1);
        carry = make_pattern(carry_bytes, seed + 2);
        dspark_taps = make_pattern(dspark_bytes, seed + 3);
        tail_rows = make_pattern(tail_bytes, seed + 4);

        view.kv_format = spec.kv_format;
        view.position = position;
        view.swa = swa;
        view.carry = carry;
        const std::uint8_t tail_len = static_cast<std::uint8_t>(std::min<std::int64_t>(3, position));
        std::array<std::int32_t, 3> tail{-202, 129279, -204};
        for (std::uint8_t i = 0; i < tail_len; ++i) {
            tail[i] = 101 + static_cast<std::int32_t>(i) + static_cast<std::int32_t>(seed % 1000);
        }
        view.engram = pc::EngramLookback{
            .next_pos = position,
            .tail = tail,
            .tail_len = tail_len,
        };
        view.dspark_taps = dspark_taps;
        view.tail_rows = tail_rows;
    }
};

}  // namespace

TEST_CASE("tp_dedup: compact Restore Point wire constants and max size budget") {
    static_assert(pc::kCompactPointHeaderBytes == 64);
    static_assert(pc::kEngramLookbackWireBytes == 24);
    static_assert(std::tuple_size_v<decltype(pc::EngramLookback::tail)> == amiom::engram::kHistory);

    const pc::CompactFormatSpec v2 = pc::compact_format_spec_v2();
    const pc::CompactFormatSpec v1 = pc::bf16_format_spec_v1();

    // Even aligned, no DSpark: 64 + 2,682,240 + 0 + 24 + 0 + 0 = 2,682,328 B.
    CHECK(pc::restore_point_bytes(v2, 0, false) == 2'682'328);
    CHECK(pc::restore_point_bytes(v2, 512, false) == 2'682'328);

    // Odd max-tail (R % 512 == 511) with DSpark taps:
    // 64 + 2,682,240 + 12,288 + 24 + 3,932,160 + 454,256 = 7,081,032 B (6.753 MiB).
    const std::size_t max_v2 = pc::restore_point_bytes(v2, 1023, true);
    CHECK(max_v2 == 7'081'032);
    CHECK(pc::restore_point_bytes(v2, 511, true) == 7'081'032);
    const std::size_t max_v2_padded_4k = ((max_v2 + 4095u) / 4096u) * 4096u;
    CHECK(max_v2_padded_4k == 7'081'984);
    CHECK(max_v2_padded_4k < (8u * 1024u * 1024u));

    // Max kv_format = 1 Restore Point:
    // 64 + 5,201,920 + 12,288 + 24 + 3,932,160 + 1,633,280 = 10,779,736 B.
    CHECK(pc::restore_point_bytes(v1, 1023, true) == 10'779'736);

    CHECK_THROWS_AS((void)pc::restore_point_bytes(v2, -1, false), std::invalid_argument);
}

TEST_CASE("tp_dedup: compact Restore Point round-trip across full matrix (v2 and v1)") {
    const std::array<pc::CompactFormatSpec, 2> specs{pc::compact_format_spec_v2(), pc::bf16_format_spec_v1()};
    const std::array<std::int64_t, 8> positions{0, 1, 2, 3, 512, 513, 1022, 1023};

    std::uint32_t seed = 500;
    for (const pc::CompactFormatSpec& spec : specs) {
        for (const std::int64_t pos : positions) {
            for (const bool with_dspark : {false, true}) {
                const OwnedRestorePoint orig(spec, pos, with_dspark, seed++);
                const std::size_t expected_bytes = pc::restore_point_bytes(spec, pos, with_dspark);
                std::vector<std::byte> wire(expected_bytes, std::byte{0xCC});

                pc::encode_restore_point(spec, orig.view, wire);

                // Spot-check wire header fields independently.
                CHECK(std::memcmp(wire.data(), "AMRP", 4) == 0);
                CHECK(get_le_test<std::uint16_t>(wire, 4) == 1);
                CHECK(get_le_test<std::uint16_t>(wire, 6) == 0);
                CHECK(get_le_test<std::uint32_t>(wire, 8) == spec.kv_format);
                const std::uint32_t expected_flags =
                    ((pos % 2 != 0) ? pc::kFlagHasCarry : pc::kFlagNone) |
                    (with_dspark ? pc::kFlagHasDsparkTaps : pc::kFlagNone) |
                    ((pos % spec.block_tokens != 0) ? pc::kFlagHasTailRows : pc::kFlagNone);
                CHECK(get_le_test<std::uint32_t>(wire, 12) == expected_flags);
                CHECK(get_le_test<std::int64_t>(wire, 16) == pos);
                CHECK(get_le_test<std::uint32_t>(wire, 24) == static_cast<std::uint32_t>(pos % spec.block_tokens));
                CHECK(get_le_test<std::uint32_t>(wire, 28) == static_cast<std::uint32_t>(spec.swa_layers));
                CHECK(get_le_test<std::uint32_t>(wire, 32) == orig.swa.size());
                CHECK(get_le_test<std::uint32_t>(wire, 36) == orig.carry.size());
                CHECK(get_le_test<std::uint32_t>(wire, 40) == pc::kEngramLookbackWireBytes);
                CHECK(get_le_test<std::uint32_t>(wire, 44) == orig.dspark_taps.size());
                CHECK(get_le_test<std::uint32_t>(wire, 48) == orig.tail_rows.size());
                CHECK(get_le_test<std::uint32_t>(wire, 52) == 0);
                CHECK(get_le_test<std::uint64_t>(wire, 56) == expected_bytes);

                // Engram trailing pad bytes [21..24) must be explicitly zeroed.
                const std::size_t engram_off = pc::kCompactPointHeaderBytes + orig.swa.size() + orig.carry.size();
                CHECK(wire[engram_off + 21] == std::byte{0});
                CHECK(wire[engram_off + 22] == std::byte{0});
                CHECK(wire[engram_off + 23] == std::byte{0});

                const std::optional<pc::CompactRestorePointView> decoded = pc::decode_restore_point(spec, wire);
                REQUIRE(decoded.has_value());
                if (!(decoded)) {
                    std::abort();
                }
                CHECK(decoded->kv_format == spec.kv_format);
                CHECK(decoded->position == pos);
                CHECK(decoded->swa.size() == orig.swa.size());
                CHECK(std::memcmp(decoded->swa.data(), orig.swa.data(), orig.swa.size()) == 0);
                CHECK(decoded->carry.size() == orig.carry.size());
                if (!orig.carry.empty()) {
                    CHECK(std::memcmp(decoded->carry.data(), orig.carry.data(), orig.carry.size()) == 0);
                }
                CHECK(decoded->engram.next_pos == orig.view.engram.next_pos);
                CHECK(decoded->engram.tail_len == static_cast<std::uint8_t>(std::min<std::int64_t>(3, pos)));
                CHECK(decoded->engram.tail == orig.view.engram.tail);
                CHECK(decoded->engram.tail_len == orig.view.engram.tail_len);
                CHECK(decoded->dspark_taps.size() == orig.dspark_taps.size());
                if (!orig.dspark_taps.empty()) {
                    CHECK(
                        std::memcmp(decoded->dspark_taps.data(), orig.dspark_taps.data(), orig.dspark_taps.size()) ==
                        0);
                }
                CHECK(decoded->tail_rows.size() == orig.tail_rows.size());
                if (!orig.tail_rows.empty()) {
                    CHECK(std::memcmp(decoded->tail_rows.data(), orig.tail_rows.data(), orig.tail_rows.size()) == 0);
                }

                std::vector<std::byte> reencoded(expected_bytes, std::byte{0xCC});
                pc::encode_restore_point(spec, *decoded, reencoded);
                CHECK(reencoded == wire);
            }
        }
    }
}

TEST_CASE("tp_dedup: encode_restore_point validation and strong exception safety") {
    const pc::CompactFormatSpec v2 = pc::compact_format_spec_v2();
    const OwnedRestorePoint valid(v2, 513, false, 99);
    const std::size_t bytes = pc::restore_point_bytes(v2, 513, false);
    std::vector<std::byte> out(bytes, std::byte{0x7E});
    const std::vector<std::byte> untouched = out;

    const OwnedRestorePoint short_valid(v2, 2, false, 100);
    const std::size_t short_bytes = pc::restore_point_bytes(v2, 2, false);
    std::vector<std::byte> short_out(short_bytes, std::byte{0x7E});
    const std::vector<std::byte> short_untouched = short_out;

    const OwnedRestorePoint zero_valid(v2, 0, false, 101);
    const std::size_t zero_bytes = pc::restore_point_bytes(v2, 0, false);
    std::vector<std::byte> zero_out(zero_bytes, std::byte{0x7E});
    const std::vector<std::byte> zero_untouched = zero_out;

    {
        auto bad = valid.view;
        bad.kv_format = 1;
        CHECK_THROWS_AS(pc::encode_restore_point(v2, bad, out), std::invalid_argument);
        CHECK(out == untouched);
    }
    {
        auto bad = valid.view;
        bad.position = -1;
        bad.engram.next_pos = -1;
        CHECK_THROWS_AS(pc::encode_restore_point(v2, bad, out), std::invalid_argument);
        CHECK(out == untouched);
    }
    {
        auto bad = valid.view;
        bad.swa = bad.swa.first(bad.swa.size() - 1);
        CHECK_THROWS_AS(pc::encode_restore_point(v2, bad, out), std::invalid_argument);
        CHECK(out == untouched);
    }
    {
        auto bad = valid.view;
        bad.carry = {};
        CHECK_THROWS_AS(pc::encode_restore_point(v2, bad, out), std::invalid_argument);
        CHECK(out == untouched);
    }
    {
        auto bad = valid.view;
        bad.engram.next_pos = 512;
        CHECK_THROWS_AS(pc::encode_restore_point(v2, bad, out), std::invalid_argument);
        CHECK(out == untouched);
    }
    {
        auto bad = valid.view;
        bad.engram.tail_len = 4;
        CHECK_THROWS_AS(pc::encode_restore_point(v2, bad, out), std::invalid_argument);
        CHECK(out == untouched);
    }
    {
        auto bad = valid.view;
        bad.engram.tail_len = 2;  // too few for long position 513 (expected 3)
        CHECK_THROWS_AS(pc::encode_restore_point(v2, bad, out), std::invalid_argument);
        CHECK(out == untouched);
    }
    {
        auto bad = short_valid.view;
        bad.engram.tail_len = 1;  // too few for short position 2 (expected 2)
        CHECK_THROWS_AS(pc::encode_restore_point(v2, bad, short_out), std::invalid_argument);
        CHECK(short_out == short_untouched);
    }
    {
        auto bad = short_valid.view;
        bad.engram.tail = {101, 102, 103};  // isolate tail_len mismatch from active-slot negativity
        bad.engram.tail_len = 3;            // too many for short position 2 (expected 2)
        CHECK_THROWS_AS(pc::encode_restore_point(v2, bad, short_out), std::invalid_argument);
        CHECK(short_out == short_untouched);
    }
    {
        auto bad = zero_valid.view;
        bad.engram.tail_len = 1;  // too many for position 0 (expected 0)
        CHECK_THROWS_AS(pc::encode_restore_point(v2, bad, zero_out), std::invalid_argument);
        CHECK(zero_out == zero_untouched);
    }
    for (std::size_t i = 0; i < 3; ++i) {
        auto bad = valid.view;
        bad.engram.tail[i] = -1;
        CHECK_THROWS_AS(pc::encode_restore_point(v2, bad, out), std::invalid_argument);
        CHECK(out == untouched);
    }
    for (std::size_t i = 0; i < 2; ++i) {
        auto bad = short_valid.view;
        bad.engram.tail[i] = -1;
        CHECK_THROWS_AS(pc::encode_restore_point(v2, bad, short_out), std::invalid_argument);
        CHECK(short_out == short_untouched);
    }
    {
        // Inactive tail slots are opaque: negative sentinels there do not reject.
        auto good = short_valid.view;
        REQUIRE(good.engram.tail[2] < 0);
        pc::encode_restore_point(v2, good, short_out);
        CHECK(short_out != short_untouched);
        const std::optional<pc::CompactRestorePointView> decoded = pc::decode_restore_point(v2, short_out);
        REQUIRE(decoded.has_value());
        if (!(decoded)) {
            std::abort();
        }
        CHECK(decoded->engram.tail == good.engram.tail);
    }
    {
        auto bad = valid.view;
        bad.dspark_taps = valid.view.swa.first(16);
        CHECK_THROWS_AS(pc::encode_restore_point(v2, bad, out), std::invalid_argument);
        CHECK(out == untouched);
    }
    {
        auto bad = valid.view;
        bad.tail_rows = bad.tail_rows.first(bad.tail_rows.size() - 1);
        CHECK_THROWS_AS(pc::encode_restore_point(v2, bad, out), std::invalid_argument);
        CHECK(out == untouched);
    }
    {
        std::vector<std::byte> short_out(bytes - 1, std::byte{0x7E});
        CHECK_THROWS_AS(pc::encode_restore_point(v2, valid.view, short_out), std::invalid_argument);
    }
}

TEST_CASE("tp_dedup: decode_restore_point rejects every corrupt input with std::nullopt") {
    const pc::CompactFormatSpec v2 = pc::compact_format_spec_v2();
    const pc::CompactFormatSpec v1 = pc::bf16_format_spec_v1();

    const OwnedRestorePoint odd_with_dspark(v2, 513, true, 1234);
    std::vector<std::byte> valid_odd(pc::restore_point_bytes(v2, 513, true));
    pc::encode_restore_point(v2, odd_with_dspark.view, valid_odd);
    REQUIRE(pc::decode_restore_point(v2, valid_odd).has_value());

    const OwnedRestorePoint even_aligned(v2, 512, false, 5678);
    std::vector<std::byte> valid_even(pc::restore_point_bytes(v2, 512, false));
    pc::encode_restore_point(v2, even_aligned.view, valid_even);
    REQUIRE(pc::decode_restore_point(v2, valid_even).has_value());

    const OwnedRestorePoint short_point(v2, 2, false, 4321);
    std::vector<std::byte> valid_short(pc::restore_point_bytes(v2, 2, false));
    pc::encode_restore_point(v2, short_point.view, valid_short);
    REQUIRE(pc::decode_restore_point(v2, valid_short).has_value());

    const std::size_t odd_engram_off =
        pc::kCompactPointHeaderBytes + odd_with_dspark.swa.size() + odd_with_dspark.carry.size();
    const std::size_t short_engram_off =
        pc::kCompactPointHeaderBytes + short_point.swa.size() + short_point.carry.size();

    // Inactive tail slots are opaque: negative sentinels there decode and round-trip unchanged.
    {
        const std::optional<pc::CompactRestorePointView> decoded = pc::decode_restore_point(v2, valid_short);
        REQUIRE(decoded.has_value());
        if (!(decoded)) {
            std::abort();
        }
        CHECK(decoded->engram.next_pos == 2);
        CHECK(decoded->engram.tail_len == 2);
        CHECK(decoded->engram.tail[2] < 0);
        CHECK(decoded->engram.tail == short_point.view.engram.tail);
        std::vector<std::byte> reencoded(valid_short.size(), std::byte{0xCC});
        pc::encode_restore_point(v2, *decoded, reencoded);
        CHECK(reencoded == valid_short);
    }

    // 1. Too short / empty.
    CHECK_FALSE(pc::decode_restore_point(v2, {}).has_value());
    CHECK_FALSE(pc::decode_restore_point(v2, std::span(valid_odd).first(63)).has_value());

    // 2. Bad magic.
    {
        auto b = valid_odd;
        b[0] = std::byte{'X'};
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }

    // 3. Unsupported version.
    for (const std::uint16_t bad_ver : {std::uint16_t{0}, std::uint16_t{2}}) {
        auto b = valid_odd;
        put_le_test<std::uint16_t>(b, 4, bad_ver);
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }

    // 4. Non-zero reserved0 / reserved1 / engram pad bytes.
    {
        auto b = valid_odd;
        put_le_test<std::uint16_t>(b, 6, 1);
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }
    {
        auto b = valid_odd;
        put_le_test<std::uint32_t>(b, 52, 1);
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }
    for (const std::size_t pad_idx : {std::size_t{21}, std::size_t{22}, std::size_t{23}}) {
        auto b = valid_odd;
        b[odd_engram_off + pad_idx] = std::byte{0x01};
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }

    // 5. kv_format mismatch.
    CHECK_FALSE(pc::decode_restore_point(v1, valid_odd).has_value());
    {
        auto b = valid_odd;
        put_le_test<std::uint32_t>(b, 8, 99);
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }

    // 6. swa_layers != 40.
    {
        auto b = valid_odd;
        put_le_test<std::uint32_t>(b, 28, 20);
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }

    // 7. Unknown flag bit.
    {
        auto b = valid_odd;
        put_le_test<std::uint32_t>(b, 12, get_le_test<std::uint32_t>(b, 12) | (1u << 3));
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }

    // 8. Carry flag contradicting R % 2 (both directions).
    {
        auto b = valid_odd;
        put_le_test<std::uint32_t>(b, 12, get_le_test<std::uint32_t>(b, 12) & ~pc::kFlagHasCarry);
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }
    {
        auto b = valid_even;
        put_le_test<std::uint32_t>(b, 12, get_le_test<std::uint32_t>(b, 12) | pc::kFlagHasCarry);
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }

    // 9. DSpark flag / size mismatch (both directions).
    {
        auto b = valid_odd;
        put_le_test<std::uint32_t>(b, 12, get_le_test<std::uint32_t>(b, 12) & ~pc::kFlagHasDsparkTaps);
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }
    {
        auto b = valid_odd;
        put_le_test<std::uint32_t>(b, 44, 0);
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }
    {
        auto b = valid_even;
        put_le_test<std::uint32_t>(b, 12, get_le_test<std::uint32_t>(b, 12) | pc::kFlagHasDsparkTaps);
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }

    // 10. tail_tokens != R % 512.
    {
        auto b = valid_odd;
        put_le_test<std::uint32_t>(b, 24, 2);
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }

    // 11. engram_bytes != 24.
    {
        auto b = valid_odd;
        put_le_test<std::uint32_t>(b, 40, 20);
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }

    // 12. tail_len > 3.
    for (const std::uint8_t bad_len : {std::uint8_t{4}, std::uint8_t{255}}) {
        auto b = valid_odd;
        put_le_test<std::uint8_t>(b, odd_engram_off + 20, bad_len);
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }

    // 13. engram.next_pos != R.
    {
        auto b = valid_odd;
        put_le_test<std::int64_t>(b, odd_engram_off, 512);
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }

    // 14. engram.tail_len != min(3, position): too few at long/short, too many at short.
    {
        auto b = valid_odd;
        put_le_test<std::uint8_t>(b, odd_engram_off + 20, 2);
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }
    {
        auto b = valid_short;
        put_le_test<std::uint8_t>(b, short_engram_off + 20, 1);
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }
    {
        auto b = valid_short;
        put_le_test<std::int32_t>(b, short_engram_off + 16, 0);  // isolate tail_len mismatch from inactive slot
        put_le_test<std::uint8_t>(b, short_engram_off + 20, 3);
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }

    // 15. Negative ID in an active tail slot; inactive slots stay opaque.
    for (const std::size_t slot_off : {std::size_t{8}, std::size_t{12}, std::size_t{16}}) {
        auto b = valid_odd;
        put_le_test<std::int32_t>(b, odd_engram_off + slot_off, std::int32_t{-1});
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }
    for (const std::size_t slot_off : {std::size_t{8}, std::size_t{12}}) {
        auto b = valid_short;
        put_le_test<std::int32_t>(b, short_engram_off + slot_off, std::int32_t{-1});
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }

    // 16. Negative position in header.
    {
        auto b = valid_even;
        put_le_test<std::int64_t>(b, 16, -2);
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }

    // 17. Header total_bytes mismatch, truncated buffer, and trailing extra bytes.
    {
        auto b = valid_odd;
        put_le_test<std::uint64_t>(b, 56, b.size() - 1);
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }
    CHECK_FALSE(pc::decode_restore_point(v2, std::span(valid_odd).first(valid_odd.size() - 1)).has_value());
    {
        auto b = valid_odd;
        b.push_back(std::byte{0});
        CHECK_FALSE(pc::decode_restore_point(v2, b).has_value());
    }
}
