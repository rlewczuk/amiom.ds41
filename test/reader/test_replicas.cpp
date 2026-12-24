// SPDX-License-Identifier: Apache-2.0

// reader::Replicas and its copy check over pure-C++ synthetic single-file, multi-shard,
// overlay, and external --engram-file GGUF fixtures.

#include <doctest/doctest.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "amiom/loader/checksum.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/loader/io.hpp"
#include "amiom/reader/reader.hpp"
#include "amiom/reader/replicas.hpp"
#include "gguf_writer.hpp"
#include "reader/replica_check.hpp"
#include "reader_test.hpp"

namespace fs = std::filesystem;
using namespace amiom::reader;
using amiom::GgufSet;
using amiom::GgufSetOptions;
using amiom::gguf::Type;
using amiom::test::GgufWriter;
using amiom::test::reader::TempDir;

namespace {

constexpr std::uint64_t KiB = 1024, MiB = 1024 * KiB;

template <class F>
std::string thrown(F&& f) {
    try {
        f();
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    FAIL("no throw");
    return {};
}

bool starts(const std::string& s, const std::string& prefix) { return s.rfind(prefix, 0) == 0; }

struct Synthetic {
    TempDir tmp;
    fs::path file = tmp.path / "model-00001-of-00002.gguf";
    std::vector<std::byte> bytes;
    detail::CopyEntry entry;
    Synthetic() : bytes(MiB + 64 * KiB) {
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = static_cast<std::byte>((i * 131 + i / 4096) & 0xFF);
        }
        write();
        entry = {
            .name = "model-00001-of-00002.gguf",
            .size = bytes.size(),
            .checksum = amiom::checksum(std::span(bytes).first(MiB)),
            .header_bytes = MiB};
    }
    void write() const {
        std::ofstream(file, std::ios::binary | std::ios::trunc)
            .write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    void flip(std::size_t at) {
        bytes[at] ^= std::byte{0x01};
        write();
    }
};

struct Layout {
    TempDir tmp;
    std::map<fs::path, std::string> disk{};
    std::vector<fs::path> dirs{};

    fs::path add(const std::string& name, const std::string& on, std::initializer_list<fs::path> sources) {
        const fs::path d = tmp.path / name;
        fs::create_directories(d);
        for (const fs::path& src : sources) {
            fs::create_symlink(fs::absolute(src), d / src.filename());
        }
        disk[d] = on;
        dirs.push_back(d);
        return d;
    }
    fs::path add(const std::string& name, const std::string& on, std::span<const fs::path> sources) {
        const fs::path d = tmp.path / name;
        fs::create_directories(d);
        for (const fs::path& src : sources) {
            fs::create_symlink(fs::absolute(src), d / src.filename());
        }
        disk[d] = on;
        dirs.push_back(d);
        return d;
    }
    std::function<std::string(const fs::path&)> disk_of() const {
        return [m = disk](const fs::path& p) {
            const auto it = m.find(p.parent_path());
            return it == m.end() ? std::string("fake0n1") : it->second;
        };
    }
    Replicas open(const GgufSet& main, const GgufSet* host) const {
        return Replicas::open(main, host, dirs, tmp.path / "sys", disk_of());
    }
};

std::vector<fs::path> paths(std::span<const Copy> copies) {
    std::vector<fs::path> out;
    for (const Copy& c : copies) {
        out.push_back(c.path);
    }
    return out;
}

fs::path write_synthetic_single(const fs::path& path) {
    GgufWriter w;
    w.set_alignment(4096);
    w.add_string("general.architecture", "deepseek41");
    w.add_u32("deepseek41.block_count", 1);
    w.add_u32("deepseek41.expert_count", 2);
    w.add_u32("deepseek41.embedding_length", 128);
    w.add_u32("deepseek41.expert_feed_forward_length", 128);
    w.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {128, 128, 2});
    w.add_tensor("blk.0.ffn_up_exps.weight", Type::MXFP4, {128, 128, 2});
    w.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {128, 128, 2});
    w.add_tensor("blk.1.engram_embed.weight", Type::I8, {264, 64});
    w.write(path, true);
    return path;
}

std::vector<fs::path> write_synthetic_multi(const fs::path& dir, const std::string& prefix) {
    const fs::path s0 = dir / (prefix + "-00001-of-00002.gguf");
    const fs::path s1 = dir / (prefix + "-00002-of-00002.gguf");
    {
        GgufWriter w;
        w.set_alignment(4096);
        w.add_string("general.architecture", "deepseek41");
        w.add_u32("deepseek41.block_count", 1);
        w.add_u32("deepseek41.expert_count", 2);
        w.add_u32("deepseek41.embedding_length", 128);
        w.add_u32("deepseek41.expert_feed_forward_length", 128);
        w.add_u16("split.no", 0);
        w.add_u16("split.count", 2);
        w.add_i32("split.tensors.count", 4);
        w.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {128, 128, 2});
        w.add_tensor("blk.0.ffn_up_exps.weight", Type::MXFP4, {128, 128, 2});
        w.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {128, 128, 2});
        w.write(s0, true);
    }
    {
        GgufWriter w;
        w.set_alignment(4096);
        w.add_u16("split.no", 1);
        w.add_u16("split.count", 2);
        w.add_i32("split.tensors.count", 4);
        w.add_tensor("blk.1.engram_embed.weight", Type::I8, {264, 128});
        w.write(s1, true);
    }
    return {s0, s1};
}

void read_through(const Replicas& reps, const GgufSet& main, const GgufSet* host) {
    struct Target {
        Pack pack;
        std::uint32_t shard;
        fs::path primary;
        std::uint64_t read_size;
        std::vector<fs::path> used;
        amiom::io::AlignedBuffer got;
    };
    const ReaderFiles rf = reps.files();
    std::vector<Target> targets;
    std::uint64_t min_read = 8 * MiB;
    const auto add_set = [&](Pack p, const GgufSet& set, const std::vector<std::vector<fs::path>>& shards) {
        REQUIRE(shards.size() == set.shard_count());
        for (std::uint32_t s = 0; s < set.shard_count(); ++s) {
            const fs::path& primary = set.shard_paths()[s];
            const std::uint64_t fsize = fs::file_size(primary);
            const std::uint64_t rsize = std::min<std::uint64_t>(8 * MiB, fsize & ~std::uint64_t{4095});
            REQUIRE(rsize >= 16 * KiB);
            min_read = std::min(min_read, rsize);
            targets.push_back({p, s, primary, rsize, shards[s], amiom::io::AlignedBuffer(rsize)});
        }
    };
    add_set(Pack::coded, main, rf.coded_shards);
    if (host != nullptr) {
        add_set(Pack::host, *host, rf.host_shards);
    }

    std::mutex mu;
    std::map<std::pair<Pack, std::uint32_t>, std::set<fs::path>> served;
    ReaderFiles f = rf;
    f.part_io = [&](const PartRead& p) {
        {
            const std::lock_guard lk(mu);
            served[{p.pack, p.shard}].insert(p.file.path());
        }
        p.file.read(p.offset, p.dst);
    };
    ReaderConfig c;
    c.part_bytes = std::max<std::uint64_t>(4 * KiB, (min_read / 8) & ~std::uint64_t{4095});
    c.round_robin = true;
    {
        Reader r(f, c);
        for (const Pack p : {Pack::coded, Pack::host}) {
            const auto copies = reps.copies(p);
            int lanes = 0;
            for (int d = 0; d < static_cast<int>(r.drives().size()); ++d) {
                const bool holds =
                    std::any_of(copies.begin(), copies.end(), [&](const Copy& x) { return x.disk == r.disk(d); });
                CHECK(r.holds(d, p) == holds);
                lanes += holds ? r.drives()[static_cast<std::size_t>(d)].depth : 0;
            }
            CHECK(r.lanes(p) == lanes);
        }
        std::mutex dm;
        std::condition_variable cv;
        std::size_t done = 0;
        for (Target& t : targets) {
            (void)r.submit(
                {.range = {file_id(t.pack, t.shard), 0, t.read_size},
                 .dst = t.got.span(),
                 .priority = Priority::prefetch,
                 .cls = ByteClass::prefetch,
                 .done = [&](const ReadResult& res) {
                     CHECK(res.status == ReadResult::Status::done);
                     const std::lock_guard lk(dm);
                     ++done;
                     cv.notify_all();
                 }});
        }
        std::unique_lock lk(dm);
        REQUIRE(cv.wait_for(lk, std::chrono::seconds(10), [&] { return done == targets.size(); }));
    }
    for (const Target& t : targets) {
        CAPTURE(static_cast<int>(t.pack));
        CAPTURE(t.shard);
        CHECK(served[{t.pack, t.shard}] == std::set<fs::path>(t.used.begin(), t.used.end()));
        amiom::io::AlignedBuffer want(t.read_size);
        amiom::io::DirectReader(t.primary).read(0, want.span());
        CHECK(std::equal(want.span().begin(), want.span().end(), t.got.span().begin()));
    }
}

}  // namespace

TEST_SUITE("reader") {
    TEST_CASE("replica check: size, then the header checksum; a byte past the header passes") {
        Synthetic s;
        CHECK_NOTHROW(detail::check_copy(s.file, s.entry));

        detail::CopyEntry bigger = s.entry;
        bigger.size += 4096;
        const std::string size = thrown([&] { detail::check_copy(s.file, bigger); });
        CHECK(
            size == "replica " + s.file.string() + ": size " + std::to_string(s.entry.size) + " B, manifest " +
                        std::to_string(bigger.size) + " B");

        for (const std::size_t at : {std::size_t{0}, std::size_t{MiB - 1}}) {
            CAPTURE(at);
            s.flip(at);
            const std::string header = thrown([&] { detail::check_copy(s.file, s.entry); });
            CHECK(starts(header, "replica " + s.file.string() + ": header [0, 1048576) checksum "));
            CHECK(header.find("does not match the manifest's " + s.entry.checksum.hex()) != std::string::npos);
            s.flip(at);
        }
        s.flip(MiB);
        CHECK_NOTHROW(detail::check_copy(s.file, s.entry));

        const fs::path missing = s.tmp.path / "missing.gguf";
        CHECK(starts(
            thrown([&] { detail::check_copy(missing, s.entry); }), "replica " + missing.string() + ": cannot open: "));
    }

    TEST_CASE(
        "replica gguf_set: matches shard replicas, deduplicates per disk, detects embedded and external Engram "
        "shards") {
        TempDir tmp;
        const fs::path primary = tmp.path / "primary";
        const fs::path r1 = tmp.path / "r1";
        const fs::path r2 = tmp.path / "r2";
        fs::create_directories(primary);
        fs::create_directories(r1);
        fs::create_directories(r2);

        const auto mshards = write_synthetic_multi(primary, "main");
        const fs::path& m0 = mshards[0];
        const fs::path& m1 = mshards[1];

        const fs::path h0 = primary / "host-iq2.gguf";
        {
            GgufWriter w;
            w.add_string("general.architecture", "deepseek41");
            w.add_u32("deepseek41.block_count", 1);
            w.add_u32("deepseek41.expert_count", 2);
            w.add_u32("deepseek41.embedding_length", 128);
            w.add_u32("deepseek41.expert_feed_forward_length", 128);
            w.add_tensor("blk.0.ffn_gate_exps.weight", Type::Q4_0, {128, 128, 2});
            w.add_tensor("blk.0.ffn_up_exps.weight", Type::Q4_0, {128, 128, 2});
            w.add_tensor("blk.0.ffn_down_exps.weight", Type::Q4_0, {128, 128, 2});
            w.write(h0);
        }

        const fs::path ext_engram = tmp.path / "ext_engram.gguf_file";
        {
            GgufWriter w;
            w.set_alignment(4096);
            w.add_tensor("per_layer_token_embd.weight", Type::Q6_K, {256, 64});
            w.write(ext_engram);
        }

        const GgufSet main_set(m0);
        const GgufSet host_set(h0);

        fs::copy_file(m0, r1 / m0.filename());
        fs::copy_file(h0, r1 / h0.filename());
        fs::copy_file(m0, r2 / m0.filename());

        const auto disk_of = [&](const fs::path& p) -> std::string {
            if (p.parent_path() == r1) {
                return "fake1n1";
            }
            return "fake0n1";
        };

        const std::vector<fs::path> dirs{r1, r2};
        const Replicas reps = Replicas::open(main_set, &host_set, dirs, tmp.path / "sys", disk_of);
        const ReaderFiles rf = reps.files();
        REQUIRE(rf.coded_shards.size() == 2);
        CHECK(rf.coded_shards[0] == std::vector<fs::path>{m0, r1 / m0.filename()});
        CHECK(rf.coded_shards[1] == std::vector<fs::path>{m1});
        REQUIRE(rf.host_shards.size() == 1);
        CHECK(rf.host_shards[0] == std::vector<fs::path>{h0, r1 / h0.filename()});
        CHECK(rf.engram_shards == std::vector<fs::path>{m1});

        // External --engram-file with omitted final shard tracks external engram shard in ReaderFiles::engram_shards.
        fs::remove(m1);
        const GgufSet main_ext(m0, GgufSetOptions{.engram_file = ext_engram});
        const Replicas reps_ext = Replicas::open(main_ext, nullptr, {}, tmp.path / "sys", disk_of);
        CHECK(reps_ext.files().engram_shards == std::vector<fs::path>{ext_engram});

        // Size mismatch rejected
        {
            const fs::path bad_dir = tmp.path / "bad_size";
            fs::create_directories(bad_dir);
            fs::copy_file(m0, bad_dir / m0.filename());
            fs::resize_file(bad_dir / m0.filename(), fs::file_size(m0) - 16);
            const std::vector<fs::path> bad_dirs{bad_dir};
            const std::string what =
                thrown([&] { (void)Replicas::open(main_ext, nullptr, bad_dirs, tmp.path / "sys", disk_of); });
            CHECK(what.find("size") != std::string::npos);
        }

        // Corrupted GGUF header rejected
        {
            const fs::path bad_dir = tmp.path / "bad_hdr";
            fs::create_directories(bad_dir);
            const fs::path bad_file = bad_dir / m0.filename();
            fs::copy_file(m0, bad_file);
            std::fstream f(bad_file, std::ios::binary | std::ios::in | std::ios::out);
            f.seekp(0);
            f.write("XXXX", 4);
            f.close();
            const std::vector<fs::path> bad_dirs{bad_dir};
            const std::string what =
                thrown([&] { (void)Replicas::open(main_ext, nullptr, bad_dirs, tmp.path / "sys", disk_of); });
            CHECK(what.find("invalid GGUF header") != std::string::npos);
        }

        // Empty replica dir rejected
        {
            const fs::path empty_dir = tmp.path / "empty_rep";
            fs::create_directories(empty_dir);
            const std::vector<fs::path> empty_dirs{empty_dir};
            const std::string what =
                thrown([&] { (void)Replicas::open(main_ext, nullptr, empty_dirs, tmp.path / "sys", disk_of); });
            CHECK(what.find("holds no shard") != std::string::npos);
        }
    }

    TEST_CASE("replicas: single-file and overlay layouts list used copies, primary first, and serve reads from each") {
        Layout l;
        const fs::path main_path = write_synthetic_single(l.tmp.path / "primary_main" / "single.gguf");
        const fs::path host_dir = l.tmp.path / "primary_host";
        fs::create_directories(host_dir);
        const fs::path host_path = host_dir / "host-overlay.gguf";
        fs::create_symlink(fs::absolute(main_path), host_path);

        const GgufSet main_set(main_path);
        const GgufSet host_set(host_path);

        std::vector<fs::path> coded{main_path}, host{host_path};
        SUBCASE("no Replica") {}
        SUBCASE("main model only") { coded.push_back(l.add("r1", "fake1n1", {main_path}) / main_path.filename()); }
        SUBCASE("host overlay only") { host.push_back(l.add("r1", "fake1n1", {host_path}) / host_path.filename()); }
        SUBCASE("both") {
            const fs::path d = l.add("r1", "fake1n1", {main_path, host_path});
            coded.push_back(d / main_path.filename());
            host.push_back(d / host_path.filename());
        }
        SUBCASE("mixed: main model, then both") {
            coded.push_back(l.add("r1", "fake1n1", {main_path}) / main_path.filename());
            const fs::path d = l.add("r2", "fake2n1", {main_path, host_path});
            coded.push_back(d / main_path.filename());
            host.push_back(d / host_path.filename());
        }
        SUBCASE("a directory on the primary model's disk: checked, not used") {
            (void)l.add("same", "fake0n1", {main_path, host_path});
        }
        const Replicas reps = l.open(main_set, &host_set);
        CHECK(paths(reps.copies(Pack::coded)) == coded);
        CHECK(paths(reps.copies(Pack::host)) == host);
        CHECK(reps.copies(Pack::coded)[0].disk == "fake0n1");
        const ReaderFiles f = reps.files();
        REQUIRE(f.coded_shards.size() == 1);
        CHECK(f.coded_shards[0] == coded);
        REQUIRE(f.host_shards.size() == 1);
        CHECK(f.host_shards[0] == host);
        CHECK(f.engram_shards == std::vector<fs::path>{main_path});
        read_through(reps, main_set, &host_set);
    }

    TEST_CASE("replicas: multi-shard layout replicates per shard and serves reads from each copy") {
        Layout l;
        const auto mshards = write_synthetic_multi(l.tmp.path / "primary_multi", "multi");
        const GgufSet multi(mshards[1]);
        REQUIRE(multi.shard_count() == 2);

        const auto shards = multi.shard_paths();
        const fs::path r1 = l.add("r1", "fake1n1", {shards[0]});
        const fs::path r2 = l.add("r2", "fake2n1", shards);
        (void)l.add("same", "fake0n1", {shards[0]});

        const Replicas reps = l.open(multi, nullptr);
        const ReaderFiles f = reps.files();
        REQUIRE(f.coded_shards.size() == 2);
        CHECK(
            f.coded_shards[0] ==
            std::vector<fs::path>{shards[0], r1 / shards[0].filename(), r2 / shards[0].filename()});
        CHECK(f.coded_shards[1] == std::vector<fs::path>{shards[1], r2 / shards[1].filename()});
        CHECK(f.host_shards.empty());
        CHECK(f.engram_shards == std::vector<fs::path>{shards[1]});
        read_through(reps, multi, nullptr);
    }
}
