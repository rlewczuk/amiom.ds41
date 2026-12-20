// SPDX-License-Identifier: Apache-2.0

// Host and single-GPU device tests for amiom_engram_stream:
//   - IoUringReader (direct <linux/io_uring.h> O_DIRECT + pread fallback)
//   - RowCache (bounded 4-way set-associative + Count-Min Sketch + pinning)
//   - EngramStreamer (L1-before-L14 priority, dedup, 4 formats, --engram-file, multi-gen,
//     SessionHasherState, async H2D + Event sync + OP-LINEAR + OP-ENGRAM-ADD).

#include <doctest/doctest.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/dense/step.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/engram/lookup.hpp"
#include "amiom/engram/policy.hpp"
#include "amiom/engram/streamer.hpp"
#include "amiom/graph.hpp"
#include "amiom/layout.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/loader/io.hpp"
#include "amiom/ops/engram_add.hpp"
#include "amiom/ops/linear.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"
#include "engram/io_uring_reader.hpp"
#include "engram/row_cache.hpp"
#include "engram/streamer.hpp"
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
using amiom::io::AlignedBuffer;
using amiom::test::GgufWriter;
using amiom::test::TempDir;

namespace {

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f) noexcept : fd(f) {}
    ~ScopedFd() {
        if (fd >= 0) {
            ::close(fd);
        }
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
};

std::vector<std::byte> write_pattern_file(const std::filesystem::path& path, std::size_t size_bytes) {
    std::vector<std::byte> data(size_bytes);
    for (std::size_t i = 0; i < size_bytes; ++i) {
        data[i] = static_cast<std::byte>((i * 131U + (i >> 8) * 17U + 7U) & 0xFFU);
    }
    const ScopedFd fd(::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600));
    REQUIRE(fd.fd >= 0);
    std::size_t done = 0;
    while (done < size_bytes) {
        const ssize_t n = ::write(fd.fd, data.data() + done, size_bytes - done);
        REQUIRE(n > 0);
        done += static_cast<std::size_t>(n);
    }
    return data;
}

template <class T>
std::vector<std::byte> to_bytes(std::span<const T> values) {
    std::vector<std::byte> out(values.size() * sizeof(T));
    if (!out.empty()) {
        std::memcpy(out.data(), values.data(), out.size());
    }
    return out;
}

std::vector<std::byte> make_engram_table_bytes(Type type, int layer, std::uint64_t rows) {
    if (type == Type::I8) {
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
    if (type == Type::Q8_0) {
        constexpr std::size_t kRowB = 272;  // 8 * 34
        std::vector<std::byte> bytes(rows * kRowB, std::byte{0});
        const std::uint16_t fp16_scale = 0x3400u;  // 0.25
        for (std::uint64_t r = 0; r < rows; ++r) {
            std::byte* row = bytes.data() + r * kRowB;
            for (std::size_t b = 0; b < 8; ++b) {
                std::byte* blk = row + b * 34;
                std::memcpy(blk, &fp16_scale, sizeof fp16_scale);
                for (std::size_t i = 0; i < 32; ++i) {
                    const auto q = static_cast<std::int8_t>(static_cast<int>((r * 7 + b * 5 + i + layer) % 61) - 30);
                    blk[2 + i] = static_cast<std::byte>(static_cast<std::uint8_t>(q));
                }
            }
        }
        return bytes;
    }
    if (type == Type::IQ4_NL) {
        constexpr std::size_t kRowB = 144;  // 8 * 18
        std::vector<std::byte> bytes(rows * kRowB, std::byte{0});
        const std::uint16_t fp16_scale = 0x3000u;  // 0.125
        for (std::uint64_t r = 0; r < rows; ++r) {
            std::byte* row = bytes.data() + r * kRowB;
            for (std::size_t b = 0; b < 8; ++b) {
                std::byte* blk = row + b * 18;
                std::memcpy(blk, &fp16_scale, sizeof fp16_scale);
                for (std::size_t j = 0; j < 16; ++j) {
                    const auto lo = static_cast<std::uint8_t>((r * 3 + b * 5 + j + layer) & 0x0Fu);
                    const auto hi = static_cast<std::uint8_t>(
                        (r * 7 + b * 11 + j + static_cast<std::uint64_t>(layer) * 2U) & 0x0Fu);
                    blk[2 + j] = static_cast<std::byte>(static_cast<std::uint8_t>(lo | (hi << 4)));
                }
            }
        }
        return bytes;
    }
    if (type == Type::Q6_K) {
        constexpr std::size_t kRowB = 210;
        std::vector<std::byte> bytes(rows * kRowB, std::byte{0});
        const std::uint16_t fp16_scale = 0x2C00u;  // 0.0625
        for (std::uint64_t r = 0; r < rows; ++r) {
            std::byte* row = bytes.data() + r * kRowB;
            for (std::size_t i = 0; i < 128; ++i) {
                row[i] = static_cast<std::byte>((r * 13 + i * 7 + layer) & 0xFFU);
            }
            for (std::size_t i = 0; i < 64; ++i) {
                row[128 + i] = static_cast<std::byte>((r * 19 + i * 11 + layer) & 0xFFU);
            }
            for (std::size_t i = 0; i < 16; ++i) {
                const auto sc = static_cast<std::int8_t>(static_cast<int>((r + i * 3 + layer) % 15) - 7);
                row[192 + i] = static_cast<std::byte>(static_cast<std::uint8_t>(sc));
            }
            std::memcpy(row + 208, &fp16_scale, sizeof fp16_scale);
        }
        return bytes;
    }
    throw std::invalid_argument("Unsupported synthetic Engram type in test");
}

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

struct SyntheticGguf {
    std::filesystem::path main_path;
    std::optional<std::filesystem::path> engram_path;
};

SyntheticGguf write_synthetic_engram_gguf(
    const std::filesystem::path& dir,
    Type type,
    bool external_file,
    std::uint32_t rows0 = 80,
    std::uint32_t rows1 = 96) {
    constexpr std::uint32_t kVocab = 32;
    std::vector<std::int32_t> token_map(kVocab);
    for (std::uint32_t i = 0; i < kVocab; ++i) {
        token_map[i] = static_cast<std::int32_t>(i * 3 + 1);
    }

    const std::array<std::int32_t, 2> layer_ids{1, 14};
    const std::array<std::int32_t, 2> num_embeddings{
        static_cast<std::int32_t>(rows0), static_cast<std::int32_t>(rows1)};
    std::vector<std::int64_t> primes(2U * static_cast<std::size_t>(kColumns));
    std::vector<std::int64_t> offsets(2U * static_cast<std::size_t>(kColumns));
    std::vector<std::int64_t> mults(2U * static_cast<std::size_t>(kMultipliers));
    for (std::size_t t = 0; t < 2; ++t) {
        const std::int64_t rows = num_embeddings[t];
        for (int c = 0; c < kColumns; ++c) {
            const std::int64_t p = std::max<std::int64_t>(2, rows / 2 - (c % 5));
            const std::int64_t off = std::min<std::int64_t>(c % 7, std::max<std::int64_t>(0, rows - p));
            primes[t * kColumns + static_cast<std::size_t>(c)] = p;
            offsets[t * kColumns + static_cast<std::size_t>(c)] = off;
        }
        for (int m = 0; m < kMultipliers; ++m) {
            mults[t * kMultipliers + static_cast<std::size_t>(m)] =
                static_cast<std::int64_t>(1000003LL * (m + 1) + static_cast<std::int64_t>(t) * 97LL);
        }
    }

    const auto tbl0 = make_engram_table_bytes(type, 1, rows0);
    const auto tbl1 = make_engram_table_bytes(type, 14, rows1);
    const std::uint64_t dim0 = (type == Type::I8) ? kRowBytes : static_cast<std::uint64_t>(kRowValues);

    auto add_engram_meta = [&](GgufWriter& w) {
        w.add_bool("deepseek41.engram.present", true);
        w.add_i32_array("deepseek41.engram.layer_ids", std::vector<std::int32_t>{layer_ids[0], layer_ids[1]});
        w.add_i32_array(
            "deepseek41.engram.num_embeddings", std::vector<std::int32_t>{num_embeddings[0], num_embeddings[1]});
        w.add_u32("deepseek41.engram_head_dim", 256);
        w.add_u32("deepseek41.engram_n_heads", 8);
        w.add_u32("deepseek41.engram_max_ngram_size", 4);
        w.add_u32("deepseek41.engram_pad_token_id", 2);
    };
    auto add_hash_tensors = [&](GgufWriter& w) {
        w.add_tensor("engram_token_map.weight", Type::I32, {kVocab}, to_bytes<std::int32_t>(token_map));
        w.add_tensor("engram_primes.weight", Type::I64, {kColumns, 2}, to_bytes<std::int64_t>(primes));
        w.add_tensor("engram_offsets.weight", Type::I64, {kColumns, 2}, to_bytes<std::int64_t>(offsets));
        w.add_tensor("engram_multipliers.weight", Type::I64, {kMultipliers, 2}, to_bytes<std::int64_t>(mults));
    };

    SyntheticGguf out;
    if (!external_file) {
        GgufWriter w;
        add_minimal_model_base(w);
        add_engram_meta(w);
        add_hash_tensors(w);
        w.add_tensor("blk.1.engram_embed.weight", type, {dim0, rows0}, tbl0);
        w.add_tensor("blk.14.engram_embed.weight", type, {dim0, rows1}, tbl1);
        out.main_path = dir / "model.gguf";
        w.write(out.main_path);
        return out;
    }

    // Main shard 0 (with shard 1 omitted) + external --engram-file.
    out.main_path = dir / "main-00001-of-00002.gguf";
    out.engram_path = dir / "engram-ext.gguf";
    {
        GgufWriter w;
        add_minimal_model_base(w);
        w.add_u16("split.no", 0);
        w.add_u16("split.count", 2);
        w.add_i32("split.tensors.count", 9);
        w.write(out.main_path);
    }
    {
        GgufWriter w;
        w.set_alignment(4096);
        add_engram_meta(w);
        add_hash_tensors(w);
        w.add_tensor("blk.1.engram_embed.weight", type, {dim0, rows0}, tbl0);
        w.add_tensor("blk.14.engram_embed.weight", type, {dim0, rows1}, tbl1);
        w.write(*out.engram_path);
    }
    return out;
}

bool spans_bitwise_equal(std::span<const BFloat16> a, std::span<const BFloat16> b) {
    if (a.size() != b.size()) {
        return false;
    }
    if (a.empty()) {
        return true;
    }
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(BFloat16)) == 0;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("IoUringReader: validation rejects zero queue_depth, short cqe span, and invalid requests") {
        CHECK_THROWS_AS((void)IoUringReader(0), std::invalid_argument);
        CHECK_THROWS_AS((void)detail::make_pread_fallback_reader(0), std::invalid_argument);

        IoUringReader reader(4);
        CHECK(reader.queue_depth() >= 4);
        std::array<IoReadCqe, 1> small_cqes{};
        std::array<std::byte, 16> buf{};
        const std::array<IoReadReq, 2> two_reqs{
            IoReadReq{.fd = 0, .offset = 0, .length = 4, .dst = buf.data(), .tag = 1},
            IoReadReq{.fd = 0, .offset = 4, .length = 4, .dst = buf.data() + 4, .tag = 2},
        };
        CHECK_THROWS_AS((void)reader.submit_and_wait(two_reqs, small_cqes), std::invalid_argument);

        const std::array<IoReadReq, 1> bad_fd{
            IoReadReq{.fd = -1, .offset = 0, .length = 4, .dst = buf.data(), .tag = 1},
        };
        CHECK_THROWS_AS((void)reader.submit_and_wait(bad_fd, small_cqes), std::invalid_argument);

        const std::array<IoReadReq, 1> null_dst{
            IoReadReq{.fd = 0, .offset = 0, .length = 4, .dst = nullptr, .tag = 1},
        };
        CHECK_THROWS_AS((void)reader.submit_and_wait(null_dst, small_cqes), std::invalid_argument);

        // Empty batch is a no-op returning 0.
        CHECK(reader.submit_and_wait({}, {}) == 0);
    }

    TEST_CASE("IoUringReader: 4 KiB O_DIRECT reads, batch > queue_depth chunking, EOF short read, and pread parity") {
        constexpr std::size_t kPage = 4096;
        constexpr std::size_t kFullPages = 12;
        constexpr std::size_t kTailBytes = 1357;  // non-page-multiple EOF tail
        constexpr std::size_t kFileSize = kFullPages * kPage + kTailBytes;

        const TempDir dir;
        const auto file_path = dir.root() / "uring_test.bin";
        const std::vector<std::byte> expected = write_pattern_file(file_path, kFileSize);

        // Open O_DIRECT when supported on $TMPDIR (NVMe /v/data1/tmp on gpu4); fall back to buffered on tmpfs.
        int raw_fd = ::open(file_path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        const bool is_direct = (raw_fd >= 0);
        if (raw_fd < 0) {
            raw_fd = ::open(file_path.c_str(), O_RDONLY | O_CLOEXEC);
        }
        REQUIRE(raw_fd >= 0);
        const ScopedFd fd(raw_fd);

        auto verify_reader = [&](IoUringReader& reader, bool expect_uring_on_linux) {
            if (expect_uring_on_linux) {
                CHECK(reader.using_io_uring());
            } else {
                CHECK_FALSE(reader.using_io_uring());
            }
            // Submit 13 reads (12 full pages + 1 partial EOF page) across queue_depth=4 -> tests multi-chunk submit!
            constexpr std::size_t kCount = kFullPages + 1;
            AlignedBuffer dst(kCount * kPage);
            std::vector<IoReadReq> reqs;
            reqs.reserve(kCount);
            // Reverse page order to verify tags match requests regardless of completion ordering.
            for (std::size_t i = 0; i < kCount; ++i) {
                const std::size_t page = kCount - 1 - i;
                reqs.push_back(
                    IoReadReq{
                        .fd = fd.fd,
                        .offset = page * kPage,
                        .length = kPage,
                        .dst = dst.data() + i * kPage,
                        .tag = 1000U + i,
                    });
            }
            std::vector<IoReadCqe> cqes(kCount);
            const std::size_t completed = reader.submit_and_wait(reqs, cqes);
            REQUIRE(completed == kCount);

            std::vector<bool> seen(kCount, false);
            for (const IoReadCqe& cqe : cqes) {
                REQUIRE(cqe.tag >= 1000U);
                const std::size_t i = static_cast<std::size_t>(cqe.tag - 1000U);
                REQUIRE(i < kCount);
                CHECK_FALSE(seen[i]);
                seen[i] = true;

                const std::size_t page = kCount - 1 - i;
                const std::size_t expect_len = (page < kFullPages) ? kPage : kTailBytes;
                // O_DIRECT on some filesystems returns kTailBytes for the final partial page.
                CHECK(cqe.res == static_cast<std::int32_t>(expect_len));
                CHECK(std::memcmp(dst.data() + i * kPage, expected.data() + page * kPage, expect_len) == 0);
            }
            for (bool s : seen) {
                CHECK(s);
            }
        };

        // Direct <linux/io_uring.h> reader (gpu4 kernel supports io_uring).
        IoUringReader uring_reader(4);
        CAPTURE(is_direct);
        verify_reader(uring_reader, /*expect_uring_on_linux=*/true);

        // Deterministic pread fallback reader must match byte-for-byte.
        auto pread_reader = detail::make_pread_fallback_reader(4);
        REQUIRE(pread_reader != nullptr);
        verify_reader(*pread_reader, /*expect_uring_on_linux=*/false);
    }

    TEST_CASE("RowCache: enforces budget_bytes ceiling at zero, tiny, and multi-set budgets") {
        CHECK_THROWS_AS((void)RowCache(4096, 0), std::invalid_argument);

        for (const std::size_t budget : {std::size_t{0}, std::size_t{512}, std::size_t{2048}, std::size_t{65536}}) {
            CAPTURE(budget);
            RowCache cache(budget, kRowBytes);
            const RowCacheStats st = cache.stats();
            CHECK(st.bytes_used <= budget);
            CHECK(st.entries == 0);
            if (budget == 0 || budget == 512) {
                CHECK(st.capacity_entries == 0);
                std::array<std::byte, kRowBytes> row{};
                CHECK_FALSE(cache.insert(0, 1, row));
                std::uint64_t pin = 99;
                CHECK_FALSE(cache.lookup_and_pin(0, 1, row, pin));
                CHECK(pin == 0);
                CHECK(cache.stats().misses == 1);
                CHECK(cache.stats().rejected_admissions == 1);
            } else {
                CHECK(st.capacity_entries >= 4);
                CHECK((st.capacity_entries % 4) == 0);
            }
        }
    }

    TEST_CASE("RowCache: 4-way set hits/misses, CMS scan rejection vs promotion, halving, and pinning") {
        // Choose budget giving exactly 1 set (4 ways) + CMS so all keys contend in the same 4-way set.
        constexpr std::size_t kBudget = 1600;
        RowCache cache(kBudget, kRowBytes);
        const RowCacheStats init = cache.stats();
        REQUIRE(init.capacity_entries == 4);
        CHECK(init.bytes_used <= kBudget);

        auto make_row = [](std::uint8_t table_idx, std::uint32_t row_id) {
            std::array<std::byte, kRowBytes> buf{};
            for (std::size_t i = 0; i < kRowBytes; ++i) {
                buf[i] = static_cast<std::byte>((row_id * 19U + table_idx * 97U + i) & 0xFFU);
            }
            return buf;
        };

        // Insert 4 rows into the 4 empty ways -> all admitted.
        for (std::uint32_t r = 0; r < 4; ++r) {
            const auto row = make_row(0, r);
            CHECK(cache.insert(0, r, row));
        }
        CHECK(cache.stats().entries == 4);
        CHECK(cache.stats().admissions == 4);
        CHECK(cache.stats().evictions == 0);

        // Distinguish table_idx=0 vs table_idx=1 for the same row_id, and build frequency on rows 0..3.
        std::array<std::byte, kRowBytes> out{};
        std::uint64_t pin = 0;
        CHECK_FALSE(cache.lookup_and_pin(1, 0, out, pin));
        CHECK(cache.stats().misses == 1);

        // Make rows 0, 1, 2 hot (accessed 4 extra times); leave row 3 cold (freq = 1).
        for (int rep = 0; rep < 4; ++rep) {
            for (std::uint32_t r = 0; r < 3; ++r) {
                CHECK(cache.lookup_and_pin(0, r, out, pin));
                const auto expected = make_row(0, r);
                CHECK(std::memcmp(out.data(), expected.data(), kRowBytes) == 0);
                cache.unpin(pin);
            }
        }
        CHECK(cache.stats().hits == 12);

        // One-hit scan key (row 100) has freq 1 <= min victim freq (row 3 has freq 1) -> rejected by CMS!
        const auto scan_row = make_row(0, 100);
        CHECK_FALSE(cache.insert(0, 100, scan_row));
        CHECK(cache.stats().rejected_admissions == 1);
        CHECK(cache.stats().evictions == 0);

        // Row 3 must still be resident.
        CHECK(cache.lookup_and_pin(0, 3, out, pin));
        CHECK(std::memcmp(out.data(), make_row(0, 3).data(), kRowBytes) == 0);
        cache.unpin(pin);

        // Now pin ALL 4 ways simultaneously; even a high-frequency candidate cannot evict a pinned way.
        std::array<std::uint64_t, 4> pins{};
        for (std::uint32_t r = 0; r < 4; ++r) {
            REQUIRE(cache.lookup_and_pin(0, r, out, pins[r]));
        }
        const auto hot_new = make_row(0, 200);
        for (int i = 0; i < 8; ++i) {
            CHECK_FALSE(cache.insert(0, 200, hot_new));
        }
        CHECK(cache.stats().evictions == 0);

        // Unpin row 3 only; row 200 (now freq > row 3's freq) immediately evicts row 3 and is admitted.
        cache.unpin(pins[3]);
        CHECK(cache.insert(0, 200, hot_new));
        CHECK(cache.stats().evictions == 1);
        CHECK(cache.stats().entries == 4);

        // Pinned rows 0, 1, 2 must still be present; row 3 was evicted; row 200 is present.
        CHECK_FALSE(cache.lookup_and_pin(0, 3, out, pin));
        CHECK(cache.lookup_and_pin(0, 200, out, pin));
        CHECK(std::memcmp(out.data(), hot_new.data(), kRowBytes) == 0);
        cache.unpin(pin);
        for (std::uint32_t r = 0; r < 3; ++r) {
            cache.unpin(pins[r]);
        }

        // Exercise CMS periodic halving: hammer a fresh key until aging decays older hot entries and admits it.
        const auto after_aging = make_row(1, 500);
        bool admitted = false;
        for (int i = 0; i < 80; ++i) {
            if (cache.insert(1, 500, after_aging)) {
                admitted = true;
                break;
            }
        }
        CHECK(admitted);
        CHECK(cache.lookup_and_pin(1, 500, out, pin));
        CHECK(std::memcmp(out.data(), after_aging.data(), kRowBytes) == 0);
        cache.unpin(pin);

        // Oversized insert and invalid unpin throw.
        std::vector<std::byte> too_big(kRowBytes + 1);
        CHECK_THROWS_AS((void)cache.insert(0, 999, too_big), std::invalid_argument);
        CHECK_THROWS_AS(cache.unpin(0), std::invalid_argument);
        CHECK_THROWS_AS(cache.unpin(pin), std::logic_error);  // double unpin
    }

    TEST_CASE("RowCache: CMS reset interval prevents 8-bit saturation at 8 GiB and handles zero-length rows") {
        // At default 8 GiB (and larger) budgets across both I8 (264 B) and IQ4_NL (144 B),
        // average increments per CMS bucket before halving must stay far below 255 (<= 16).
        for (const std::size_t budget : {std::size_t{8ULL << 30}, std::size_t{64ULL << 30}}) {
            for (const std::size_t row_bytes : {std::size_t{kRowBytes}, std::size_t{144}}) {
                CAPTURE(budget);
                CAPTURE(row_bytes);
                const auto layout = detail::compute_row_cache_layout(budget, row_bytes);
                REQUIRE(layout.capacity_entries > 0);
                REQUIRE(layout.cms_width > 0);
                CHECK(layout.bytes_used <= budget);
                CHECK(layout.cms_reset_interval <= layout.cms_width * 16);
            }
        }

        // Behavioral check: even after resident keys are accessed heavily (> 255 times),
        // periodic halving decays them so a fresh key can still be admitted.
        constexpr std::size_t kBudget = 1600;
        RowCache cache(kBudget, kRowBytes);
        REQUIRE(cache.stats().capacity_entries == 4);
        std::array<std::byte, kRowBytes> row{};
        row[0] = std::byte{0x42};
        for (std::uint32_t r = 0; r < 4; ++r) {
            REQUIRE(cache.insert(0, r, row));
        }
        std::array<std::byte, kRowBytes> out{};
        std::uint64_t pin = 0;
        for (int rep = 0; rep < 300; ++rep) {
            for (std::uint32_t r = 0; r < 4; ++r) {
                REQUIRE(cache.lookup_and_pin(0, r, out, pin));
                cache.unpin(pin);
            }
        }
        bool admitted = false;
        for (int i = 0; i < 200; ++i) {
            if (cache.insert(1, 777, row)) {
                admitted = true;
                break;
            }
        }
        CHECK(admitted);

        // Zero-length row insert & lookup with empty (nullptr) output span must be UB-free.
        RowCache zcache(kBudget, kRowBytes);
        REQUIRE(zcache.insert(0, 1, std::span<const std::byte>{}));
        std::uint64_t zpin = 0;
        CHECK(zcache.lookup_and_pin(0, 1, std::span<std::byte>{}, zpin));
        CHECK(zpin != 0);
        zcache.unpin(zpin);
    }

    TEST_CASE("EngramStreamer host: L1-before-L14 priority credits and row + 4 KiB page dedup") {
        const TempDir dir;
        const auto syn = write_synthetic_engram_gguf(dir.root(), Type::I8, /*external_file=*/false, 80, 96);
        const GgufSet gguf(syn.main_path);
        const auto policy = HashPolicy::open(gguf);
        REQUIRE(policy != nullptr);

        EngramStreamConfig cfg;
        cfg.queue_depth = 64;
        cfg.l1_priority_credits = 48;
        cfg.row_cache_bytes = 256ULL << 10;  // 256 KiB small test cache
        cfg.num_staging_generations = 2;
        cfg.max_rows = 32;

        EngramStreamer streamer(gguf, *policy, {}, cfg);
        CHECK(streamer.stats().io_uring_active);

        // Hold Layer-14 before I/O so we deterministically verify Layer-1 completes first.
        detail::StreamerAccess::set_hold_l14(streamer, true);

        const std::vector<std::int32_t> sids{0, 0, 0, 0, 1, 1, 1, 1};
        const std::vector<std::int32_t> toks{3, 7, 11, 15, 3, 7, 11, 15};
        streamer.begin_step(0, sids, toks);

        // L1 must complete and be ready while L14 is still held!
        streamer.wait_layer_host(1);
        CHECK(detail::StreamerAccess::is_layer_ready(streamer, 1));
        CHECK_FALSE(detail::StreamerAccess::is_layer_ready(streamer, 14));
        const auto l1_rows = streamer.layer_rows_host(1);
        REQUIRE(l1_rows.size() == toks.size() * static_cast<std::size_t>(kTokenValues));

        // Release L14 and wait for it.
        detail::StreamerAccess::set_hold_l14(streamer, false);
        streamer.wait_layer_host(14);
        CHECK(detail::StreamerAccess::is_layer_ready(streamer, 14));
        const auto l14_rows = streamer.layer_rows_host(14);
        REQUIRE(l14_rows.size() == toks.size() * static_cast<std::size_t>(kTokenValues));

        const EngramStreamStats st0 = streamer.stats();
        CHECK(st0.steps == 1);
        CHECK(st0.l1_submitted_before_l14 > 0);
        CHECK(st0.row_lookups == toks.size() * static_cast<std::size_t>(kEngramLayers * kColumns));
        CHECK(st0.unique_rows < st0.row_lookups);
        CHECK(st0.pages_deduped > 0);
        CHECK(st0.pages_deduped < st0.pages_requested);
        CHECK(st0.pages_deduped < st0.unique_rows);
        CHECK(st0.nvme_bytes_read > 0);
        CHECK(st0.cache.bytes_used <= cfg.row_cache_bytes);

        // Bitwise match against synchronous Lookup for both sessions.
        Lookup ref(gguf, *policy, Config{.decode_readers = 1, .batch_readers = 2});
        const std::vector<int> ref_sess{0, 0, 0, 0, 1, 1, 1, 1};
        const std::vector<std::int64_t> ref_pos{0, 1, 2, 3, 0, 1, 2, 3};
        const std::vector<Mode> ref_modes(toks.size(), Mode::Prefill);
        Step ref_step{Mode::Prefill, toks, 0, Logits::None};
        ref_step.sessions = ref_sess;
        ref_step.positions = ref_pos;
        ref_step.modes = ref_modes;
        ref.begin(ref_step);
        CHECK(spans_bitwise_equal(l1_rows, ref.wait(1)));
        CHECK(spans_bitwise_equal(l14_rows, ref.wait(14)));

        // Re-running identical tokens on reset sessions hits RowCache with zero additional NVMe page reads.
        streamer.reset_session(0);
        streamer.reset_session(1);
        streamer.begin_step(1, sids, toks);
        streamer.wait_layer_host(1);
        streamer.wait_layer_host(14);
        const EngramStreamStats st1 = streamer.stats();
        CHECK(st1.cache.hits > st0.cache.hits);
        CHECK(st1.pages_deduped == st0.pages_deduped);
        CHECK(spans_bitwise_equal(streamer.layer_rows_host(1), ref.wait(1)));
        CHECK(spans_bitwise_equal(streamer.layer_rows_host(14), ref.wait(14)));
    }

    TEST_CASE("EngramStreamer host: 100% bitwise match across I8, Q6_K, IQ4_NL, Q8_0 (embedded & --engram-file)") {
        const std::array<Type, 4> types{Type::I8, Type::Q6_K, Type::IQ4_NL, Type::Q8_0};
        for (const Type type : types) {
            for (const bool external : {false, true}) {
                CAPTURE(static_cast<int>(type));
                CAPTURE(external);
                const TempDir dir;
                const auto syn = write_synthetic_engram_gguf(dir.root(), type, external, 80, 96);
                const GgufSet gguf(syn.main_path, GgufSetOptions{.engram_file = syn.engram_path});
                const auto policy = HashPolicy::open(gguf);
                REQUIRE(policy != nullptr);

                EngramStreamConfig cfg;
                cfg.queue_depth = 32;
                cfg.l1_priority_credits = 24;
                cfg.row_cache_bytes = 64ULL << 10;
                cfg.num_staging_generations = 2;
                cfg.max_rows = 16;

                EngramStreamer streamer(gguf, *policy, {}, cfg);
                Lookup ref(gguf, *policy, Config{.decode_readers = 1, .batch_readers = 2});

                const std::vector<std::int32_t> sids{0, 0, 0, 0, 0, 0};
                const std::vector<std::int32_t> toks{1, 4, 9, 15, 22, 30};
                streamer.begin_step(0, sids, toks);
                streamer.wait_layer_host(1);
                streamer.wait_layer_host(14);

                ref.begin(Step{Mode::Prefill, toks, 0, Logits::None});
                const auto ref_l1 = ref.wait(1);
                const auto ref_l14 = ref.wait(14);
                CHECK(streamer.stats().pages_deduped > 0);
                CHECK(spans_bitwise_equal(streamer.layer_rows_host(1), ref_l1));
                CHECK(spans_bitwise_equal(streamer.layer_rows_host(14), ref_l14));

                // Verify deterministic pread fallback path actually reads via pread (RowCache disabled)
                // and produces identical bits across all 4 formats.
                EngramStreamConfig pread_cfg = cfg;
                pread_cfg.row_cache_bytes = 0;
                EngramStreamer pread_streamer(gguf, *policy, {}, pread_cfg);
                detail::StreamerAccess::use_pread_fallback(pread_streamer);
                CHECK_FALSE(pread_streamer.stats().io_uring_active);
                const std::uint64_t prev_pages_deduped = pread_streamer.stats().pages_deduped;
                pread_streamer.begin_step(0, sids, toks);
                pread_streamer.wait_layer_host(1);
                pread_streamer.wait_layer_host(14);
                const EngramStreamStats pread_st = pread_streamer.stats();
                CHECK(pread_st.pages_deduped > prev_pages_deduped);
                CHECK(pread_st.cache.hits == 0);
                CHECK(pread_st.nvme_bytes_read > 0);
                CHECK(spans_bitwise_equal(pread_streamer.layer_rows_host(1), ref_l1));
                CHECK(spans_bitwise_equal(pread_streamer.layer_rows_host(14), ref_l14));
            }
        }
    }

    TEST_CASE("EngramStreamer host: tmpfs buffered fallback when O_DIRECT is rejected") {
        const char* shm_env = std::getenv("TTIOM_TEST_TMP_DIR");  // NOLINT(concurrency-mt-unsafe)
        const std::filesystem::path base = (shm_env != nullptr && *shm_env != '\0') ? std::filesystem::path(shm_env)
                                                                                    : std::filesystem::path("/dev/shm");
        std::error_code ec;
        std::filesystem::create_directories(base, ec);
        std::string templ = (base / "amiom-engram-shm-XXXXXX").string();
        REQUIRE(::mkdtemp(templ.data()) != nullptr);
        struct DirCleanup {
            std::filesystem::path p;
            ~DirCleanup() {
                std::error_code e;
                std::filesystem::remove_all(p, e);
            }
        } cleanup{templ};

        const auto syn = write_synthetic_engram_gguf(cleanup.p, Type::I8, /*external_file=*/false, 80, 96);
        const GgufSet gguf(syn.main_path);
        const auto policy = HashPolicy::open(gguf);
        REQUIRE(policy != nullptr);

        // Probe whether this kernel's tmpfs accepts O_DIRECT (Linux 6.x supports aligned O_DIRECT on tmpfs;
        // older kernels reject it with EINVAL and must seamlessly fall back to buffered I/O).
        const int probe_fd = ::open(syn.main_path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        const bool tmpfs_accepts_o_direct = (probe_fd >= 0);
        if (probe_fd >= 0) {
            ::close(probe_fd);
        }

        const std::vector<std::int32_t> sids{0, 0, 0};
        const std::vector<std::int32_t> toks{2, 5, 19};
        Lookup ref(gguf, *policy, Config{.decode_readers = 1, .batch_readers = 2});
        ref.begin(Step{Mode::Prefill, toks, 0, Logits::None});
        const auto ref_l1 = ref.wait(1);
        const auto ref_l14 = ref.wait(14);

        for (const bool try_direct : {true, false}) {
            CAPTURE(try_direct);
            EngramStreamConfig cfg;
            cfg.row_cache_bytes = 32ULL << 10;
            cfg.use_o_direct = try_direct;
            cfg.max_rows = 16;

            EngramStreamer streamer(gguf, *policy, {}, cfg);
            streamer.begin_step(0, sids, toks);
            streamer.wait_layer_host(1);
            streamer.wait_layer_host(14);

            if (!try_direct || !tmpfs_accepts_o_direct) {
                CHECK_FALSE(detail::StreamerAccess::table_using_o_direct(streamer, 0));
                CHECK_FALSE(detail::StreamerAccess::table_using_o_direct(streamer, 1));
            }
            CHECK(spans_bitwise_equal(streamer.layer_rows_host(1), ref_l1));
            CHECK(spans_bitwise_equal(streamer.layer_rows_host(14), ref_l14));
        }
    }

    TEST_CASE("EngramStreamer host: multi-generation ring preservation and SessionHasherState save/restore/seed") {
        const TempDir dir;
        const auto syn = write_synthetic_engram_gguf(dir.root(), Type::I8, /*external_file=*/false, 80, 96);
        const GgufSet gguf(syn.main_path);
        const auto policy = HashPolicy::open(gguf);
        REQUIRE(policy != nullptr);

        EngramStreamConfig cfg;
        cfg.row_cache_bytes = 64ULL << 10;
        cfg.num_staging_generations = 2;
        cfg.max_rows = 16;

        EngramStreamer streamer(gguf, *policy, {}, cfg);

        // Step 0 -> gen 0, Step 1 -> gen 1: gen 0's host staging span must remain intact during Step 1.
        const std::vector<std::int32_t> s0{0, 0, 0};
        const std::vector<std::int32_t> t0{1, 2, 3};
        streamer.begin_step(0, s0, t0);
        streamer.wait_layer_host(1);
        streamer.wait_layer_host(14);
        const auto gen0_span = streamer.layer_rows_host(1);
        const std::vector<BFloat16> gen0_copy(gen0_span.begin(), gen0_span.end());

        // Save Restore Point after prefix [1, 2, 3].
        const SessionHasherState restore_pt = streamer.save_session_state(0);
        CHECK(restore_pt.next_pos == 3);
        CHECK(restore_pt.tail_len == 3);

        // Step 1 -> gen 1: advance with speculative draft tokens [10, 11].
        const std::vector<std::int32_t> s1{0, 0};
        const std::vector<std::int32_t> t_draft{10, 11};
        streamer.begin_step(1, s1, t_draft);
        streamer.wait_layer_host(1);
        streamer.wait_layer_host(14);
        const auto gen1_span = streamer.layer_rows_host(1);
        CHECK(gen1_span.data() != gen0_span.data());
        // Generation 0's buffer must NOT have been overwritten by Step 1!
        CHECK(spans_bitwise_equal(gen0_span, gen0_copy));

        // Rollback to Restore Point, then run accepted tokens [10, 11] again -> must match Step 1 bit-for-bit,
        // and Step 2 (gen 0) must reuse gen 0's address-stable buffer.
        const std::vector<BFloat16> draft_l1_copy(gen1_span.begin(), gen1_span.end());
        const auto gen1_l14 = streamer.layer_rows_host(14);
        const std::vector<BFloat16> draft_l14_copy(gen1_l14.begin(), gen1_l14.end());

        streamer.restore_session_state(0, restore_pt);
        streamer.begin_step(2, s1, t_draft);
        streamer.wait_layer_host(1);
        streamer.wait_layer_host(14);
        const auto gen2_span = streamer.layer_rows_host(1);
        CHECK(gen2_span.data() == gen0_span.data());
        CHECK(spans_bitwise_equal(gen2_span, draft_l1_copy));
        CHECK(spans_bitwise_equal(streamer.layer_rows_host(14), draft_l14_copy));

        // seed_session on session 5 reproduces identical rows as Lookup::seed.
        const std::array<std::int32_t, 3> tail{1, 2, 3};
        streamer.seed_session(5, 3, tail);
        streamer.begin_step(3, std::array<std::int32_t, 2>{5, 5}, t_draft);
        streamer.wait_layer_host(1);
        streamer.wait_layer_host(14);
        CHECK(spans_bitwise_equal(streamer.layer_rows_host(1), draft_l1_copy));
        CHECK(spans_bitwise_equal(streamer.layer_rows_host(14), draft_l14_copy));

        // Validation errors leave session state untouched.
        const SessionHasherState before_err = streamer.save_session_state(0);
        CHECK_THROWS_AS(
            streamer.begin_step(4, std::array<std::int32_t, 1>{0}, std::array<std::int32_t, 2>{1, 2}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            streamer.begin_step(4, std::array<std::int32_t, 1>{99}, std::array<std::int32_t, 1>{1}), std::out_of_range);
        CHECK_THROWS_AS(
            streamer.begin_step(4, std::array<std::int32_t, 1>{0}, std::array<std::int32_t, 1>{999}),
            std::out_of_range);
        const SessionHasherState after_err = streamer.save_session_state(0);
        CHECK(after_err.next_pos == before_err.next_pos);
        CHECK(after_err.tail_len == before_err.tail_len);
        CHECK(after_err.tail == before_err.tail);
    }
}

namespace {

double bf16_to_double(BFloat16 v) noexcept { return static_cast<double>(v.to_float()); }

std::vector<double> ref_linear_engram_add_fp64(
    std::span<const BFloat16> rows_bf16,
    std::span<const BFloat16> wkv_bf16,
    std::span<const float> streams,
    std::span<const BFloat16> q_weight,
    std::span<const BFloat16> k_weight,
    std::size_t rows,
    std::size_t stream_count,
    std::size_t dim,
    amiom::ops::EngramAddParams params) {
    const std::size_t k_dim = static_cast<std::size_t>(kTokenValues);
    const std::size_t kv_cols = (stream_count + 1U) * dim;
    std::vector<double> kv(rows * kv_cols, 0.0);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t n = 0; n < kv_cols; ++n) {
            double acc = 0.0;
            for (std::size_t k = 0; k < k_dim; ++k) {
                acc += bf16_to_double(rows_bf16[r * k_dim + k]) * bf16_to_double(wkv_bf16[n * k_dim + k]);
            }
            kv[r * kv_cols + n] = acc;
        }
    }

    std::vector<double> out(rows * stream_count * dim, 0.0);
    const double inv_dim = 1.0 / static_cast<double>(dim);
    const double inv_sqrt_dim = 1.0 / std::sqrt(static_cast<double>(dim));
    const double eps = static_cast<double>(params.eps);
    const double gate_eps = static_cast<double>(params.gate_eps);

    for (std::size_t r = 0; r < rows; ++r) {
        const double* v_row = kv.data() + r * kv_cols + stream_count * dim;
        for (std::size_t s = 0; s < stream_count; ++s) {
            const float* h_row = streams.data() + (r * stream_count + s) * dim;
            double* o_row = out.data() + (r * stream_count + s) * dim;
            const double* k_row = kv.data() + r * kv_cols + s * dim;
            const BFloat16* qw_row = q_weight.data() + s * dim;
            const BFloat16* kw_row = k_weight.data() + s * dim;

            double sum_h2 = 0.0;
            double sum_k2 = 0.0;
            double sum_dot = 0.0;
            for (std::size_t d = 0; d < dim; ++d) {
                const double hv = static_cast<double>(h_row[d]);
                const double kv_d = k_row[d];
                sum_h2 += hv * hv;
                sum_k2 += kv_d * kv_d;
                sum_dot += hv * bf16_to_double(qw_row[d]) * bf16_to_double(kw_row[d]) * kv_d;
            }
            const double rstd = (1.0 / std::sqrt(sum_h2 * inv_dim + eps)) * (1.0 / std::sqrt(sum_k2 * inv_dim + eps));
            const double dot = sum_dot * rstd * inv_sqrt_dim;
            const double t = std::copysign(std::sqrt(std::max(std::abs(dot), gate_eps)), dot);
            const double gate = 1.0 / (1.0 + std::exp(-t));
            for (std::size_t d = 0; d < dim; ++d) {
                o_row[d] = static_cast<double>(h_row[d]) + gate * v_row[d];
            }
        }
    }
    return out;
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("EngramStreamer device: 0 bit diffs on device BF16 rows across I8, Q6_K, IQ4_NL, Q8_0") {
        amiom::Device dev(0);
        const std::array<Type, 4> types{Type::I8, Type::Q6_K, Type::IQ4_NL, Type::Q8_0};
        for (const Type type : types) {
            CAPTURE(static_cast<int>(type));
            const TempDir dir;
            const auto syn = write_synthetic_engram_gguf(dir.root(), type, /*external_file=*/false, 80, 96);
            const GgufSet gguf(syn.main_path);
            const auto policy = HashPolicy::open(gguf);
            REQUIRE(policy != nullptr);

            EngramStreamConfig cfg;
            cfg.queue_depth = 64;
            cfg.l1_priority_credits = 48;
            cfg.row_cache_bytes = 64ULL << 10;
            cfg.num_staging_generations = 2;
            cfg.max_rows = 16;

            EngramStreamer streamer(gguf, *policy, {&dev}, cfg);
            Lookup ref(gguf, *policy, Config{.decode_readers = 1, .batch_readers = 2});

            const std::vector<std::int32_t> sids{0, 0, 0, 0};
            const std::vector<std::int32_t> toks{2, 6, 13, 25};
            streamer.begin_step(0, sids, toks);
            streamer.wait_layer_on_compute(0, 1, dev.compute_stream());
            streamer.wait_layer_on_compute(0, 14, dev.compute_stream());

            const amiom::Tensor l1_dev = streamer.layer_rows_device(0, 1);
            const amiom::Tensor l14_dev = streamer.layer_rows_device(0, 14);
            CHECK(l1_dev.shape() == amiom::Shape{toks.size(), static_cast<std::size_t>(kTokenValues)});
            CHECK(l1_dev.dtype() == amiom::DataType::BF16);
            CHECK(l1_dev.layout() == amiom::StorageLayout::RowMajor);

            const auto l1_host = l1_dev.to_vector<BFloat16>(&dev.compute_stream());
            const auto l14_host = l14_dev.to_vector<BFloat16>(&dev.compute_stream());

            ref.begin(Step{Mode::Prefill, toks, 0, Logits::None});
            CHECK(spans_bitwise_equal(l1_host, ref.wait(1)));
            CHECK(spans_bitwise_equal(l14_host, ref.wait(14)));
        }
    }

    TEST_CASE(
        "EngramStreamer device: non-premature L1 release, zero-alloc cycles, stable views, and linear + engram_add") {
        amiom::Device dev(0);
        const TempDir dir;
        const auto syn = write_synthetic_engram_gguf(dir.root(), Type::Q8_0, /*external_file=*/false, 80, 96);
        const GgufSet gguf(syn.main_path);
        const auto policy = HashPolicy::open(gguf);
        REQUIRE(policy != nullptr);

        EngramStreamConfig cfg;
        cfg.queue_depth = 64;
        cfg.l1_priority_credits = 48;
        cfg.row_cache_bytes = 64ULL << 10;
        cfg.num_staging_generations = 2;
        cfg.max_rows = 16;

        EngramStreamer streamer(gguf, *policy, {&dev}, cfg);
        Lookup ref(gguf, *policy, Config{.decode_readers = 1, .batch_readers = 2});

        constexpr std::size_t kR = 4;
        constexpr std::size_t kS = 4;
        constexpr std::size_t kD = 64;
        constexpr std::size_t kKvCols = (kS + 1U) * kD;
        constexpr std::size_t kK = static_cast<std::size_t>(kTokenValues);

        // Build deterministic well-conditioned weights so kv = rows @ wkv^T stays O(0.05).
        std::vector<BFloat16> wkv_h(kKvCols * kK);
        for (std::size_t i = 0; i < wkv_h.size(); ++i) {
            const float val = (static_cast<float>((i * 17U + 5U) % 19U) - 9.0f) * 2.0e-5f;
            wkv_h[i] = BFloat16::from_float_rne(val);
        }
        std::vector<float> streams_h(kR * kS * kD);
        for (std::size_t i = 0; i < streams_h.size(); ++i) {
            streams_h[i] = (static_cast<float>((i * 23U + 3U) % 21U) - 10.0f) * 0.05f;
        }
        std::vector<BFloat16> qw_h(kS * kD);
        std::vector<BFloat16> kw_h(kS * kD);
        for (std::size_t i = 0; i < kS * kD; ++i) {
            qw_h[i] = BFloat16::from_float_rne(0.8f + static_cast<float>(i % 7U) * 0.05f);
            kw_h[i] = BFloat16::from_float_rne(0.9f + static_cast<float>((i * 3U) % 7U) * 0.04f);
        }

        const amiom::Tensor wkv = amiom::Tensor::from_vector(
            std::span<const BFloat16>(wkv_h), amiom::Shape{kKvCols, kK}, amiom::DataType::BF16, dev);
        const amiom::Tensor streams = amiom::Tensor::from_vector(
            std::span<const float>(streams_h), amiom::Shape{kR, kS, kD}, amiom::DataType::F32, dev);
        const amiom::Tensor q_weight = amiom::Tensor::from_vector(
            std::span<const BFloat16>(qw_h), amiom::Shape{kS, kD}, amiom::DataType::BF16, dev);
        const amiom::Tensor k_weight = amiom::Tensor::from_vector(
            std::span<const BFloat16>(kw_h), amiom::Shape{kS, kD}, amiom::DataType::BF16, dev);
        amiom::Tensor kv_out = amiom::create_device_tensor(amiom::Shape{kR, kKvCols}, amiom::DataType::BF16, dev);
        amiom::Tensor out = amiom::create_device_tensor(amiom::Shape{kR, kS, kD}, amiom::DataType::F32, dev);

        constexpr std::uint64_t kPipelineSteps = 5;
        std::vector<amiom::Tensor> step_outs;
        step_outs.reserve(kPipelineSteps);
        for (std::uint64_t s = 0; s < kPipelineSteps; ++s) {
            step_outs.push_back(amiom::create_device_tensor(amiom::Shape{kR, kS, kD}, amiom::DataType::F32, dev));
        }

        const std::size_t ws_bytes = amiom::ops::linear_workspace_bytes(kR, kKvCols, kK, amiom::DataType::BF16);
        std::optional<amiom::Tensor> ws;
        if (ws_bytes > 0) {
            ws = amiom::create_device_tensor(amiom::Shape{ws_bytes}, amiom::DataType::U8, dev);
        }
        amiom::Tensor* ws_ptr = ws.has_value() ? &(*ws) : nullptr;

        const std::size_t baseline_alloc = dev.allocated_bytes();

        // Hold Layer-14 before I/O: Layer-1 must complete, sync via Event, and finish linear + engram_add on GPU
        // while Layer-14 is still pending!
        detail::StreamerAccess::set_hold_l14(streamer, true);
        const std::vector<std::int32_t> sids{0, 0, 0, 0};
        const std::vector<std::int32_t> toks{1, 5, 11, 19};
        streamer.begin_step(0, sids, toks);

        streamer.wait_layer_on_compute(0, 1, dev.compute_stream());
        const amiom::Tensor l1_dev = streamer.layer_rows_device(0, 1);
        const std::byte* gen0_ptr = l1_dev.data();
        REQUIRE(gen0_ptr != nullptr);

        amiom::ops::linear(l1_dev, wkv, kv_out, &dev.compute_stream(), ws_ptr);
        amiom::ops::engram_add(
            streams, kv_out, q_weight, k_weight, out, nullptr, amiom::ops::EngramAddParams{}, &dev.compute_stream());
        dev.compute_stream().synchronize();

        // Non-premature compute release verified: L1 compute completed while L14 was still held.
        CHECK_FALSE(detail::StreamerAccess::is_layer_ready(streamer, 14));
        CHECK(dev.allocated_bytes() == baseline_alloc);

        // Verify numerical parity (max |Δ| <= 1e-3) against FP64 reference built from Lookup::wait(1).
        ref.begin(Step{Mode::Prefill, toks, 0, Logits::None});
        const auto ref_l1 = ref.wait(1);
        const auto ref_l14 = ref.wait(14);
        const auto got_l1_bf16 = l1_dev.to_vector<BFloat16>(&dev.compute_stream());
        CHECK(spans_bitwise_equal(got_l1_bf16, ref_l1));

        const auto ref_out =
            ref_linear_engram_add_fp64(ref_l1, wkv_h, streams_h, qw_h, kw_h, kR, kS, kD, amiom::ops::EngramAddParams{});
        const auto got_out = out.to_vector<float>(&dev.compute_stream());
        REQUIRE(got_out.size() == ref_out.size());
        double max_abs_diff = 0.0;
        for (std::size_t i = 0; i < got_out.size(); ++i) {
            CHECK(std::isfinite(got_out[i]));
            max_abs_diff = std::max(max_abs_diff, std::abs(static_cast<double>(got_out[i]) - ref_out[i]));
        }
        CAPTURE(max_abs_diff);
        CHECK(max_abs_diff <= 1e-3);

        // Release L14 and verify 0 bit diffs on L14 device buffer.
        detail::StreamerAccess::set_hold_l14(streamer, false);
        streamer.wait_layer_on_compute(0, 14, dev.compute_stream());
        const auto got_l14_bf16 = streamer.layer_rows_device(0, 14).to_vector<BFloat16>(&dev.compute_stream());
        CHECK(spans_bitwise_equal(got_l14_bf16, ref_l14));

        // Repeated pipelined steps across generations without CPU-synchronizing compute_stream between steps:
        // zero Device::allocated_bytes() growth, address-stable per-gen views, and no cross-stream WAR corruption.
        std::vector<std::vector<std::int32_t>> step_tok_batches;
        step_tok_batches.reserve(kPipelineSteps);
        const std::byte* gen1_ptr = nullptr;
        for (std::uint64_t step = 1; step <= kPipelineSteps; ++step) {
            std::vector<std::int32_t> step_toks{
                static_cast<std::int32_t>((step * 3U) % 32U),
                static_cast<std::int32_t>((step * 5U + 1U) % 32U),
                static_cast<std::int32_t>((step * 7U + 2U) % 32U),
                static_cast<std::int32_t>((step * 11U + 3U) % 32U),
            };
            streamer.begin_step(step, sids, step_toks);
            streamer.wait_layer_on_compute(0, 1, dev.compute_stream());
            streamer.wait_layer_on_compute(0, 14, dev.compute_stream());
            const amiom::Tensor view1 = streamer.layer_rows_device(0, 1);
            if ((step % 2U) == 0U) {
                CHECK(view1.data() == gen0_ptr);
            } else {
                if (gen1_ptr == nullptr) {
                    gen1_ptr = view1.data();
                    CHECK(gen1_ptr != gen0_ptr);
                } else {
                    CHECK(view1.data() == gen1_ptr);
                }
            }
            // Queue repeated linear reads on compute_stream so generation reuse at step + 2 overlaps active
            // GPU reads if transfer_stream does not wait on prior compute completion.
            for (int rep = 0; rep < 64; ++rep) {
                amiom::ops::linear(view1, wkv, kv_out, &dev.compute_stream(), ws_ptr);
            }
            amiom::ops::engram_add(
                streams,
                kv_out,
                q_weight,
                k_weight,
                step_outs[step - 1],
                nullptr,
                amiom::ops::EngramAddParams{},
                &dev.compute_stream());
            CHECK(dev.allocated_bytes() == baseline_alloc);
            step_tok_batches.push_back(std::move(step_toks));
        }
        dev.compute_stream().synchronize();
        CHECK(dev.allocated_bytes() == baseline_alloc);

        for (std::uint64_t step = 1; step <= kPipelineSteps; ++step) {
            CAPTURE(step);
            ref.begin(
                Step{Mode::Prefill, step_tok_batches[step - 1], static_cast<std::int64_t>(step * kR), Logits::None});
            const auto step_ref_l1 = ref.wait(1);
            (void)ref.wait(14);
            const auto step_ref_out = ref_linear_engram_add_fp64(
                step_ref_l1, wkv_h, streams_h, qw_h, kw_h, kR, kS, kD, amiom::ops::EngramAddParams{});
            const auto step_got_out = step_outs[step - 1].to_vector<float>(&dev.compute_stream());
            REQUIRE(step_got_out.size() == step_ref_out.size());
            double step_max_diff = 0.0;
            for (std::size_t i = 0; i < step_got_out.size(); ++i) {
                CHECK(std::isfinite(step_got_out[i]));
                step_max_diff =
                    std::max(step_max_diff, std::abs(static_cast<double>(step_got_out[i]) - step_ref_out[i]));
            }
            CAPTURE(step_max_diff);
            CHECK(step_max_diff <= 1e-3);
        }
    }

    TEST_CASE("EngramStreamer device: generation reuse while compute_stream is capturing avoids capture isolation") {
        amiom::Device dev(0);
        const TempDir dir;
        const auto syn = write_synthetic_engram_gguf(dir.root(), Type::I8, /*external_file=*/false, 80, 96);
        const GgufSet gguf(syn.main_path);
        const auto policy = HashPolicy::open(gguf);
        REQUIRE(policy != nullptr);

        EngramStreamConfig cfg;
        cfg.queue_depth = 64;
        cfg.l1_priority_credits = 48;
        cfg.row_cache_bytes = 64ULL << 10;
        cfg.num_staging_generations = 2;
        cfg.max_rows = 16;

        EngramStreamer streamer(gguf, *policy, {&dev}, cfg);
        Lookup ref(gguf, *policy, Config{.decode_readers = 1, .batch_readers = 2});

        const std::vector<std::int32_t> sids{0, 0, 0, 0};
        const std::vector<std::int32_t> toks0{1, 5, 11, 19};
        const std::vector<std::int32_t> toks2{3, 9, 13, 21};

        // Step 0 consumes generation 0 on compute_stream (marks compute_consumed[0..1] = true).
        streamer.begin_step(0, sids, toks0);
        streamer.wait_layer_on_compute(0, 1, dev.compute_stream());
        streamer.wait_layer_on_compute(0, 14, dev.compute_stream());
        dev.compute_stream().synchronize();

        // Hold L14 so step 2 (which reuses generation 0 and records compute_done) runs its L14 H2D on
        // transfer_stream() strictly while compute_stream() is inside hipStreamBeginCapture.
        detail::StreamerAccess::set_hold_l14(streamer, true);
        streamer.begin_step(2, sids, toks2);
        streamer.wait_layer_on_compute(0, 1, dev.compute_stream());
        REQUIRE_FALSE(detail::StreamerAccess::is_layer_ready(streamer, 14));

        amiom::Graph graph(dev);
        graph.begin_capture(dev.compute_stream());
        detail::StreamerAccess::set_hold_l14(streamer, false);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!detail::StreamerAccess::is_layer_ready(streamer, 14) && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        graph.end_capture(dev.compute_stream());
        REQUIRE(detail::StreamerAccess::is_layer_ready(streamer, 14));

        // Must NOT throw hipErrorStreamCaptureIsolation (905) and must match Lookup bitwise.
        CHECK_NOTHROW(streamer.wait_layer_on_compute(0, 14, dev.compute_stream()));
        const auto got_l14 = streamer.layer_rows_device(0, 14).to_vector<BFloat16>(&dev.compute_stream());
        ref.begin(Step{Mode::Prefill, toks0, 0, Logits::None});
        (void)ref.wait(1);
        (void)ref.wait(14);
        ref.begin(Step{Mode::Prefill, toks2, static_cast<std::int64_t>(toks0.size()), Logits::None});
        (void)ref.wait(1);
        CHECK(spans_bitwise_equal(got_l14, ref.wait(14)));
    }
}
