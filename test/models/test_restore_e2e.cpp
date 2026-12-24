// SPDX-License-Identifier: Apache-2.0

// RESTORE-AND-E2E: the device-path Prompt Cache. host: KvIo's copy planners and DevicePromptCache's orchestration
// over a fake KvTransfer (SSD fallback, callbacks, DSpark taps, scheduler hooks, CED full_from). device: KvIo and
// DevicePromptCache on the synthetic 40-layer Backbone (Engram re-seed, exactness, coalescing, SSD restart).

#include <doctest/doctest.h>
#include <cstdlib>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "amiom/engine/device_prompt_cache.hpp"
#include "amiom/engine/multi_session_scheduler.hpp"
#include "amiom/engine/prefill_coalescer.hpp"
#include "amiom/model/ced_prefill.hpp"
#include "amiom/model/kv_io.hpp"
#include "amiom/model/model_args.hpp"
#include "amiom/prompt_cache/compact_codec.hpp"
#include "amiom/prompt_cache/retention.hpp"
#include "amiom/prompt_cache/ssd.hpp"
#include "amiom/prompt_cache/store.hpp"
#include "amiom/device.hpp"
#include "amiom/engine/multi_session_runner.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/cold_expert_hook.hpp"
#include "amiom/model/graph_runner.hpp"
#include "models/deepseek/kv_cache.hpp"
#include "support/ds41_args.hpp"
#include "support/synthetic_40l_fixture.hpp"
#include "temp_dir.hpp"

namespace {

namespace pc = amiom::prompt_cache;
using amiom::engine::CacheBreakInfo;
using amiom::engine::DevicePromptCache;
using amiom::engine::DevicePromptCacheConfig;
using amiom::engine::PrefillCoalescer;
using amiom::engine::RenderMismatchInfo;
using amiom::model::KvCopy;
using amiom::model::KvPool;
using amiom::model::KvSection;
using amiom::model::KvTransfer;
using amiom::model::ModelArgs;
using amiom::test::models::make_ds41_args;

bool same_spec(const pc::CompactFormatSpec& a, const pc::CompactFormatSpec& b) {
    for (std::size_t i = 0; i < a.sources.size(); ++i) {
        const auto& x = a.sources[i];
        const auto& y = b.sources[i];
        if (x.layer != y.layer || x.ratio != y.ratio || x.kv_row_bytes != y.kv_row_bytes ||
            x.key_row_bytes != y.key_row_bytes) {
            return false;
        }
    }
    return a.kv_format == b.kv_format && a.block_tokens == b.block_tokens && a.swa_layers == b.swa_layers &&
           a.swa_positions == b.swa_positions && a.swa_row_bytes == b.swa_row_bytes &&
           a.carry_bytes_per_source == b.carry_bytes_per_source && a.dspark_tap_bytes == b.dspark_tap_bytes;
}

// Storage for Device pointers the pure-host planners only compare, never dereference.
struct DummyDevices {
    alignas(amiom::Device) std::array<std::byte, sizeof(amiom::Device)> s0{};
    amiom::Device* ptr(int) noexcept { return reinterpret_cast<amiom::Device*>(s0.data()); }
};

// A KvTransfer over host token lists: a Session "holds" the ids it was fed. Payloads use the real codec sizes; a Block
// carries its 512 ids, a Restore Point its tail ids and the ids [R - 127, R) in the SWA section.
class FakeKv final : public KvTransfer {
public:
    const pc::CompactFormatSpec& format() const override { return spec_; }
    std::int64_t session_position(int s) const override {
        const auto it = tokens.find(s);
        return it == tokens.end() ? 0 : static_cast<std::int64_t>(it->second.size());
    }

    bool capture_block(int s, std::int64_t end, pc::Buffer& out) override {
        ops.push_back("capture_block " + std::to_string(end));
        const auto& t = tokens[s];
        if (end > static_cast<std::int64_t>(t.size()) || out.size() != block_bytes()) {
            return false;
        }
        std::memset(out.span().data(), 0, out.size());
        std::memcpy(out.span().data(), t.data() + (end - 512), 512 * sizeof(std::int32_t));
        return true;
    }

    bool capture_restore_point(
        int s,
        std::int64_t R,
        const amiom::engram::SessionHasherState& eng,
        const amiom::Tensor* taps_dev,
        pc::Buffer& out) override {
        ops.push_back("capture_point " + std::to_string(R));
        const auto& t = tokens[s];
        if (R > static_cast<std::int64_t>(t.size()) || eng.next_pos != R) {
            return false;
        }
        std::vector<std::byte> swa(std::size_t{40} * 127u * spec_.swa_row_bytes);
        for (std::int64_t p = std::max<std::int64_t>(0, R - 127); p < R; ++p) {
            std::memcpy(swa.data() + (p - (R - 127)) * 4, &t[static_cast<std::size_t>(p)], 4);
        }
        std::vector<std::byte> carry(R % 2 != 0 ? 3u * 4096u : 0u, std::byte{0x5a});
        const std::int64_t B = R / 512 * 512;
        std::vector<std::byte> tail(pc::plan_canonical_block(spec_, B, R, 1).total_bytes);
        if (R > B) {
            std::memcpy(tail.data(), t.data() + B, static_cast<std::size_t>(R - B) * 4);
        }
        pc::CompactRestorePointView v;
        v.position = R;
        v.swa = swa;
        v.carry = carry;
        v.engram = pc::EngramLookback{.next_pos = R, .tail = eng.tail, .tail_len = eng.tail_len};
        if (taps_dev != nullptr) {
            v.dspark_taps = taps.at(taps_dev);
        }
        v.tail_rows = tail;
        if (out.size() != pc::restore_point_bytes(spec_, R, taps_dev != nullptr)) {
            return false;
        }
        pc::encode_restore_point(spec_, v, out.span());
        return true;
    }

    bool restore_block(int s, std::int64_t end, std::span<const std::byte> payload) override {
        ops.push_back("restore_block " + std::to_string(end));
        if (payload.size() != block_bytes()) {
            return false;
        }
        auto& t = tokens[s];
        t.resize(std::max<std::size_t>(t.size(), static_cast<std::size_t>(end)));
        std::memcpy(t.data() + (end - 512), payload.data(), 512 * sizeof(std::int32_t));
        return true;
    }

    bool restore_point(
        int s,
        std::int64_t R,
        std::span<const std::byte> payload,
        amiom::engram::SessionHasherState& eng,
        amiom::Tensor* taps_dev) override {
        ops.push_back("restore_point " + std::to_string(R));
        if (fail_restore_point) {
            return false;
        }
        const auto v = pc::decode_restore_point(spec_, payload);
        if (!v || v->position != R) {
            return false;
        }
        auto& t = tokens[s];
        t.resize(static_cast<std::size_t>(R));
        const std::int64_t B = R / 512 * 512;
        if (R > B) {
            std::memcpy(t.data() + B, v->tail_rows.data(), static_cast<std::size_t>(R - B) * 4);
        }
        eng.next_pos = v->engram.next_pos;
        eng.tail = v->engram.tail;
        eng.tail_len = v->engram.tail_len;
        if (taps_dev != nullptr && !v->dspark_taps.empty()) {
            taps[taps_dev].assign(v->dspark_taps.begin(), v->dspark_taps.end());
        }
        return true;
    }

    std::size_t block_bytes() const { return pc::plan_canonical_block(spec_, 0, 512, 1).total_bytes; }
    void feed(int s, std::span<const std::int32_t> ids) { tokens[s].insert(tokens[s].end(), ids.begin(), ids.end()); }

    std::map<int, std::vector<std::int32_t>> tokens;
    std::map<const amiom::Tensor*, std::vector<std::byte>> taps;
    std::vector<std::string> ops;
    bool fail_restore_point = false;

private:
    pc::CompactFormatSpec spec_ = pc::compact_format_spec_v2();
};

pc::Key test_ns() {
    return pc::namespace_key({.files = {{"restore-e2e", "01"}}, .host_form = "host", .block_tokens = 512});
}

std::vector<std::int32_t> make_prompt(std::size_t n, std::int32_t seed) {
    std::vector<std::int32_t> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = static_cast<std::int32_t>((i * 7 + static_cast<std::size_t>(seed) * 131) % 50000);
    }
    return out;
}

std::unique_ptr<pc::Store> make_store(std::uint64_t host_bytes = 64ull << 20) {
    return std::make_unique<pc::Store>(
        test_ns(),
        pc::Config{.host_bytes = host_bytes, .block_tokens = 512, .sweeper = false},
        std::make_unique<pc::GdsfRetentionPolicy>(pc::GdsfConfig{.base = {.min_tokens = 0}}));
}

pc::SsdConfig ssd_config(const std::filesystem::path& dir) {
    pc::SsdConfig c;
    c.dirs.push_back({.path = dir, .max_bytes = 64ull << 20});
    c.persist = true;
    c.write_bytes_per_s = 1e12;
    c.tick_s = 0.01;
    c.space = [](const std::filesystem::path&) { return pc::FsSpace{.avail = 1ull << 40, .total = 2ull << 40}; };
    return c;
}

// Feeds the fake Session the prompt (as prefill would) and commits it through DevicePromptCache.
amiom::engine::CaptureOutcome prefill_and_commit(
    DevicePromptCache& dpc, FakeKv& kv, int s, std::span<const std::int32_t> prompt, std::string id = {}) {
    const auto r = dpc.lookup_and_restore(s, prompt);
    kv.tokens[s].resize(static_cast<std::size_t>(r.restored_tokens));
    kv.feed(s, prompt.subspan(static_cast<std::size_t>(r.restored_tokens)));
    return dpc.capture_and_commit(s, prompt, {}, {}, std::move(id));
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("host_restore_e2e: KvIo format and copy planners match the DS4.1 compact byte layout") {
        const ModelArgs args = make_ds41_args();
        DummyDevices dummies;
        std::array<amiom::Device*, 1> one{dummies.ptr(0)};
        const auto plan = amiom::model::detail::plan_kv_cache_layout(
            args, one, {.world_size = 1, .max_sessions = 4, .context_length = 8192, .chunk_tokens = 2048});
        const auto& layout = plan.restore_point_layout;
        CHECK(layout.swa_restore_layers == 40);
        CHECK(std::size_t{40} * 127 * 528 == 2'682'240u);
        CHECK(
            static_cast<std::size_t>(layout.swa_restore_layers) * static_cast<std::size_t>(layout.swa_ring_positions) *
                layout.swa_row_bytes ==
            2'682'240u);

        const pc::CompactFormatSpec spec = amiom::model::compact_spec_for(layout, plan.layer_table);
        CHECK(same_spec(spec, pc::compact_format_spec_v2()));

        // One Cache Block: 455,680 B, laid out as the canonical block, at Session 3's rows.
        const int s = 3;
        const std::vector<KvCopy> block = amiom::model::plan_block_copies(spec, plan.layer_table, s, 1024);
        REQUIRE(block.size() == 8u);
        CHECK(amiom::model::section_bytes(block, KvSection::block) == 455'680u);
        std::size_t at = 0;
        for (const KvCopy& c : block) {
            CHECK(c.section_offset == at);
            at += c.bytes;
        }
        const auto groups = plan.layer_table.groups();
        const auto stride_of = [&](int source) {
            for (const auto& g : groups) {
                if (g.source == source) {
                    return static_cast<std::size_t>(g.stride);
                }
            }
            FAIL("no group");
            return std::size_t{0};
        };
        CHECK(block[0].pool == KvPool::compressed_kv);
        CHECK(block[0].bytes == 256u * 288u);
        CHECK(block[0].device_offset == (s * stride_of(2) + 256u) * 288u);
        CHECK(block[1].pool == KvPool::index_k);
        CHECK(block[1].index == 2);
        CHECK(block[1].device_offset == (s * stride_of(2) + 256u) * 68u);
        CHECK(block[6].bytes == 512u * 288u);
        CHECK(block[7].device_offset == (s * stride_of(20) + 512u) * 68u);
        // Rank independence: the planners take no rank; Session 0 differs only by the row base.
        const auto block0 = amiom::model::plan_block_copies(spec, plan.layer_table, 0, 1024);
        for (std::size_t i = 0; i < block.size(); ++i) {
            CHECK(block0[i].bytes == block[i].bytes);
            CHECK(block0[i].section_offset == block[i].section_offset);
        }

        // A Restore Point at an odd R past a block: 40 layers x 127 rows, 3 carry slots, the tail rows.
        const std::int64_t R = 1024 + 333;
        const auto point = amiom::model::plan_point_copies(spec, plan.layer_table, s, R);
        CHECK(amiom::model::section_bytes(point, KvSection::swa) == 2'682'240u);
        CHECK(amiom::model::section_bytes(point, KvSection::carry) == 3u * 4096u);
        CHECK(
            amiom::model::section_bytes(point, KvSection::tail) ==
            pc::plan_canonical_block(spec, 1024, R, 1).total_bytes);
        // Session ring of 160 slots at s * 160: positions [1230, 1357) wrap at slot 160 (1280 = 8 * 160).
        std::vector<KvCopy> layer0;
        for (const KvCopy& c : point) {
            if (c.section == KvSection::swa && c.index == 0) {
                layer0.push_back(c);
            }
        }
        REQUIRE(layer0.size() == 2u);
        CHECK(layer0[0].device_offset == (3u * 160u + (1230u % 160u)) * 528u);
        CHECK(layer0[0].bytes == (1280u - 1230u) * 528u);
        CHECK(layer0[1].device_offset == (3u * 160u) * 528u);
        CHECK(layer0[1].section_offset == layer0[0].bytes);
        CHECK(layer0[0].bytes + layer0[1].bytes == 127u * 528u);
        for (const KvCopy& c : point) {
            if (c.section == KvSection::carry) {
                CHECK(c.pool == KvPool::compressor_state);
                CHECK(c.device_offset == (static_cast<std::size_t>(s) * 32u + ((R - 1) / 2) % 32u) * 4096u);
            }
        }
        // Early R: only [0, R) rows; even R: no carry.
        const auto early = amiom::model::plan_point_copies(spec, plan.layer_table, 0, 64);
        CHECK(amiom::model::section_bytes(early, KvSection::swa) == 40u * 64u * 528u);
        CHECK(amiom::model::section_bytes(early, KvSection::carry) == 0u);

        // Payload bounds: <= 6.76 MiB with taps; round trip through the codec.
        CHECK(pc::restore_point_bytes(spec, 511, true) <= 7'081'032u);
        FakeKv kv;
        auto store = make_store();
        auto buf = store->allocate(pc::restore_point_bytes(spec, R, false));
        REQUIRE(buf);
        if (!(buf)) {
            std::abort();
        }
        kv.feed(0, make_prompt(static_cast<std::size_t>(R), 1));
        amiom::engram::SessionHasherState eng{};
        eng.next_pos = R;
        eng.tail_len = 3;
        eng.tail = {1, 2, 3};
        REQUIRE(kv.capture_restore_point(0, R, eng, nullptr, *buf));
        const auto view = pc::decode_restore_point(spec, buf->span());
        REQUIRE(view);
        if (!(view)) {
            std::abort();
        }
        CHECK(view->position == R);
        CHECK(view->engram.tail_len == 3);
        CHECK(view->tail_rows.size() == pc::plan_canonical_block(spec, 1024, R, 1).total_bytes);
    }

    TEST_CASE("host_restore_e2e: DevicePromptCache restores Blocks then the point, and plans CED full_from") {
        FakeKv kv;
        auto store = make_store();
        PrefillCoalescer coal;
        DevicePromptCache dpc(*store, kv, coal);

        // A 2048-token prompt with a system head ending at 1100 (aligned down to 1088).
        const std::vector<std::int32_t> prompt = make_prompt(2048, 1);
        const std::vector<pc::Segment> segs{
            {.begin = 0, .end = 1100, .message = 0, .kind = "system"},
            {.begin = 1100, .end = 2048, .message = 1, .kind = "user"}};
        CHECK(dpc.lookup_and_restore(0, prompt, segs).restored_tokens == 0);
        const std::vector<std::int64_t> planned = dpc.plan_ced_full_from(0, 2048);
        CHECK(planned == std::vector<std::int64_t>{1088, 2048});

        // Prefill in chunks cut at the planned points; capture_due takes the point when the Session stands on it.
        kv.feed(0, std::span(prompt).first(1088));
        CHECK(dpc.capture_due(0));
        CHECK_FALSE(dpc.capture_due(0));
        kv.feed(0, std::span(prompt).subspan(1088));
        const auto committed = dpc.capture_and_commit(0, prompt, {}, segs, "conv");
        CHECK(committed.committed);
        CHECK(committed.entry == "conv");
        CHECK(committed.points == std::vector<std::int64_t>{1088, 2048});
        CHECK(committed.blocks == 4);  // blocks 512, 1024 before 1088, then 1536, 2048
        CHECK(dpc.entry("conv").has_value());

        // A new Session asks for the prompt plus a new turn: Blocks 512..2048 then the point at 2048.
        std::vector<std::int32_t> next = prompt;
        for (int i = 0; i < 100; ++i) {
            next.push_back(9000 + i);
        }
        kv.ops.clear();
        const auto r = dpc.lookup_and_restore(1, next);
        CHECK(r.restored_tokens == 2048);
        CHECK(r.blocks == 4);
        CHECK(r.point);
        CHECK(r.tier == pc::Tier::host);
        CHECK(
            kv.ops == std::vector<std::string>{
                          "restore_block 512",
                          "restore_block 1024",
                          "restore_block 1536",
                          "restore_block 2048",
                          "restore_point 2048"});
        CHECK(kv.tokens[1] == prompt);

        // A shorter variant diverging at 1500 restores the head point at 1088.
        std::vector<std::int32_t> fork(prompt.begin(), prompt.begin() + 1500);
        fork.push_back(7);
        kv.ops.clear();
        const auto f = dpc.lookup_and_restore(2, fork);
        CHECK(f.restored_tokens == 1088);
        REQUIRE(!kv.ops.empty());
        if (!kv.ops.empty()) {
            CHECK(kv.ops.back() == "restore_point 1088");
        }
        CHECK(kv.tokens[2] == std::vector<std::int32_t>(prompt.begin(), prompt.begin() + 1088));

        // CED: the planned point at 8192 of a 32768-token prompt is skipped without full_from, kept with it.
        const ModelArgs args = make_ds41_args();
        const auto layout = amiom::model::skip_layout(args);
        const std::vector<std::int32_t> long_prompt = make_prompt(32768, 3);
        const std::vector<pc::Segment> long_segs{
            {.begin = 0, .end = 8192, .message = 0, .kind = "tools"},
            {.begin = 8192, .end = 32768, .message = 1, .kind = "user"}};
        dpc.lookup_and_restore(3, long_prompt, long_segs);
        const std::vector<std::int64_t> full_from = dpc.plan_ced_full_from(3, 32768);
        CHECK(full_from == std::vector<std::int64_t>{8192, 32768});
        const amiom::model::CedConfig ced{};
        const auto cone_full = [&](const amiom::model::CedChunkPlan& p, std::int64_t R) {
            for (const auto& c : p.chunks) {
                const std::int64_t end = c.row_begin + c.row_count;
                if (end > R - static_cast<std::int64_t>(ced.prefill_keep_tokens) && c.row_begin < R &&
                    c.skip_upper_layers) {
                    return false;
                }
            }
            return true;
        };
        CHECK_FALSE(cone_full(amiom::model::plan_ced_prefill(32768, 2048, {}, ced, args, layout), 8192));
        CHECK(cone_full(amiom::model::plan_ced_prefill(32768, 2048, full_from, ced, args, layout), 8192));
    }

    TEST_CASE("host_restore_e2e: SSD Tier restart restores, a corrupt or missing file is a clean prefix miss") {
        amiom::test::TempDir tmp;
        const std::vector<std::int32_t> prompt = make_prompt(1024 + 64, 5);
        std::vector<std::int32_t> next = prompt;
        next.push_back(11);
        pc::PreadReader reader;
        {
            FakeKv kv;
            auto store = make_store();
            pc::SsdTier ssd(*store, ssd_config(tmp.root()), reader);
            PrefillCoalescer coal;
            DevicePromptCache dpc(*store, kv, coal);
            dpc.set_ssd_tier(&ssd);
            REQUIRE(prefill_and_commit(dpc, kv, 0, prompt, "ssd").committed);
            ssd.flush();
            const auto ssd_st = dpc.ssd_stats();
            REQUIRE(ssd_st.has_value());
            if (!ssd_st) {
                std::abort();
            }
            CHECK(ssd_st->writes >= 3);
            CHECK(ssd_st->peak_staging_bytes <= 8u * 1024u * 1024u);
        }
        const auto files = [&](const char* ext) {
            std::vector<std::filesystem::path> out;
            for (const auto& f : std::filesystem::recursive_directory_iterator(tmp.root())) {
                if (f.path().extension() == ext) {
                    out.push_back(f.path());
                }
            }
            return out;
        };
        // Restarts on the directory, runs `damage` after the scan, then restores.
        const auto restart_and_restore = [&](int expected_fallbacks, const std::function<void()>& damage) {
            FakeKv kv;
            auto store = make_store();
            pc::SsdTier ssd(*store, ssd_config(tmp.root()), reader);
            PrefillCoalescer coal;
            std::vector<std::string> warnings;
            DevicePromptCache dpc(
                *store, kv, coal, DevicePromptCacheConfig{.warn = [&](std::string_view code, std::string_view) {
                    warnings.emplace_back(code);
                }});
            dpc.set_ssd_tier(&ssd);
            damage();
            const auto r = dpc.lookup_and_restore(0, next);
            CHECK(dpc.fallbacks() == expected_fallbacks);
            CHECK(warnings.size() == static_cast<std::size_t>(expected_fallbacks));
            if (expected_fallbacks == 0) {
                CHECK(r.tier == pc::Tier::ssd);
                CHECK(r.restored_tokens == 1088);
                CHECK(r.blocks == 2);
                CHECK(kv.tokens[0] == prompt);
            } else {
                CHECK(r.fell_back);
                CHECK(r.restored_tokens == 0);
                CHECK(kv.ops.empty());  // nothing reached the device
            }
        };
        restart_and_restore(0, [] {});

        const std::vector<std::filesystem::path> points = files(".pt");
        const std::vector<std::filesystem::path> blocks = files(".blk");
        REQUIRE(points.size() == 1u);
        REQUIRE(blocks.size() == 2u);
        const std::filesystem::path aside = blocks[1].string() + ".aside";
        restart_and_restore(1, [&] { std::filesystem::rename(blocks[1], aside); });  // missing
        std::filesystem::rename(aside, blocks[1]);
        restart_and_restore(1, [&] {  // corrupt: one payload byte of the point
            std::fstream f(points[0], std::ios::in | std::ios::out | std::ios::binary);
            f.seekg(5000);
            char c = 0;
            f.read(&c, 1);
            c = static_cast<char>(c ^ 0x5a);
            f.seekp(5000);
            f.write(&c, 1);
        });
    }

    TEST_CASE("host_restore_e2e: cache_break and render_mismatch callbacks, failed restore falls back") {
        FakeKv kv;
        auto store = make_store();
        PrefillCoalescer coal;
        DevicePromptCache dpc(*store, kv, coal, DevicePromptCacheConfig{.break_tokens = 64});
        std::vector<CacheBreakInfo> breaks;
        std::vector<RenderMismatchInfo> mismatches;
        dpc.on_cache_break([&](const CacheBreakInfo& b) { breaks.push_back(b); });
        dpc.on_render_mismatch([&](const RenderMismatchInfo& m) { mismatches.push_back(m); });

        const std::vector<std::int32_t> prompt = make_prompt(1536, 7);
        REQUIRE(prefill_and_commit(dpc, kv, 0, prompt, "talk").committed);

        // Extending the conversation is no break.
        std::vector<std::int32_t> longer = prompt;
        longer.insert(longer.end(), 32, 3);
        dpc.lookup_and_restore(0, longer);
        CHECK(breaks.empty());

        // Rewriting history at 600 drops 936 reference tokens.
        std::vector<std::int32_t> edited = prompt;
        edited[600] += 1;
        const auto r = dpc.lookup_and_restore(0, edited, {}, std::string("talk"));
        REQUIRE(breaks.size() == 1u);
        CHECK(breaks[0].entry == "talk");
        CHECK(breaks[0].divergence == 600);
        CHECK(breaks[0].dropped_tokens == 936);
        CHECK(r.restored_tokens == 0);  // no Restore Point below 600

        CHECK(dpc.check_render("talk", 1000, std::span(prompt).subspan(1000)));
        std::vector<std::int32_t> render(prompt.begin() + 1000, prompt.end());
        render[10] += 1;
        CHECK_FALSE(dpc.check_render("talk", 1000, render));
        REQUIRE(mismatches.size() == 1u);
        CHECK(mismatches[0].divergence == 1010);

        // A restore the device refuses is a clean miss.
        kv.fail_restore_point = true;
        const auto miss = dpc.lookup_and_restore(1, longer);
        CHECK(miss.fell_back);
        CHECK(miss.restored_tokens == 0);
        CHECK(dpc.fallbacks() == 1);
    }

    TEST_CASE("host_restore_e2e: DSpark taps persist through a Restore Point; scheduler hooks are forwarded") {
        FakeKv kv;
        auto store = make_store();
        PrefillCoalescer coal;
        DevicePromptCache dpc(*store, kv, coal);

        amiom::Tensor taps_a, taps_b;  // opaque handles to the fake
        std::vector<std::byte> bytes(pc::compact_format_spec_v2().dspark_tap_bytes);
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = static_cast<std::byte>((i * 13 + 1) & 0xff);
        }
        kv.taps[&taps_a] = bytes;
        dpc.bind_dspark_taps(0, &taps_a);
        CHECK(dpc.dspark_taps(0) == &taps_a);
        const std::vector<std::int32_t> prompt = make_prompt(1024, 9);
        REQUIRE(prefill_and_commit(dpc, kv, 0, prompt).committed);
        const auto e = dpc.entries();
        REQUIRE(e.size() == 1u);
        REQUIRE(e[0].point_tiers.size() == 1u);
        CHECK(e[0].point_tiers[0].second == pc::restore_point_bytes(pc::compact_format_spec_v2(), 1024, true));

        dpc.reset_session(0);
        CHECK(dpc.dspark_taps(0) == nullptr);
        dpc.bind_dspark_taps(1, &taps_b);
        std::vector<std::int32_t> next = prompt;
        next.push_back(1);
        CHECK(dpc.lookup_and_restore(1, next).restored_tokens == 1024);
        CHECK(kv.taps.at(&taps_b) == bytes);

        amiom::engine::MultiSessionSchedulerConfig sc;
        sc.max_sessions = 2;
        sc.max_context_per_session = 4096;
        amiom::engine::MultiSessionScheduler sched(sc);
        dpc.set_scheduler(&sched);
        CHECK(dpc.active_decoders() == 0);
        REQUIRE(sched.admit(1, 100, 100).has_value());
        REQUIRE(sched.admit(2, 100, 100).has_value());
        CHECK(dpc.active_decoders() == 2);
        int hook_calls = 0, seen_decoders = 0;
        dpc.set_ragged_step_hook([&](std::int32_t, std::int32_t active) {
            ++hook_calls;
            seen_decoders = active;
            return 0;
        });
        const auto step = sched.next_step();
        CHECK(step.active_decoders == 2);
        CHECK(hook_calls == 2);
        CHECK(seen_decoders == 2);
        CHECK(dpc.coalescer_stats().groups_formed == 0u);
        CHECK(dpc.store_stats().entries == 1);
    }

    TEST_CASE("host_restore_e2e: attach_follower records the prompt and segments for CED full_from and capture_due") {
        using amiom::engine::AttachState;
        using amiom::engine::CoalesceAttach;

        FakeKv kv;
        auto store = make_store();
        PrefillCoalescer coal;
        DevicePromptCache dpc(*store, kv, coal);
        const std::vector<std::int32_t> prompt = make_prompt(2560, 11);
        const std::vector<pc::Segment> segs{
            {.begin = 0, .end = 2200, .message = 0, .kind = "system"},
            {.begin = 2200, .end = 2560, .message = 1, .kind = "user"}};
        kv.feed(0, std::span(prompt).first(2048));
        pc::Hold hold = dpc.publish_prefix(0, prompt, 2048);
        REQUIRE_FALSE(hold.objects().empty());
        const CoalesceAttach att{
            .state = AttachState::ready,
            .attach_position = 2048,
            .hold = std::make_shared<pc::Hold>(std::move(hold)),
        };
        dpc.reset_session(1);
        const auto r = dpc.attach_follower(1, att, prompt, segs);
        CHECK(r.restored_tokens == 2048);
        CHECK(r.blocks == 4);
        CHECK(r.point);
        CHECK(kv.tokens[1] == std::vector<std::int32_t>(prompt.begin(), prompt.begin() + 2048));

        // The follower plans and captures from the attached Restore Point onward.
        CHECK(dpc.plan_ced_full_from(1, 2560) == std::vector<std::int64_t>{2176, 2560});
        kv.feed(1, std::span(prompt).subspan(2048, 2176 - 2048));
        CHECK(dpc.capture_due(1));
        kv.feed(1, std::span(prompt).subspan(2176));
        const auto committed = dpc.capture_and_commit(1, prompt, {}, segs, "follower");
        CHECK(committed.committed);
        CHECK(committed.entry == "follower");
        CHECK(committed.points == std::vector<std::int64_t>{2176, 2560});
        CHECK(dpc.entry("follower").has_value());
    }

    TEST_CASE("host_restore_e2e: attach_follower rejects a malformed Hold or attach position before writing") {
        using amiom::engine::AttachState;
        using amiom::engine::CoalesceAttach;

        FakeKv kv;
        auto store = make_store();
        PrefillCoalescer coal;
        DevicePromptCache dpc(*store, kv, coal);
        const std::vector<std::int32_t> prompt = make_prompt(2560, 12);
        const auto held_prefix = std::span(prompt).first(2048);
        const auto publish = [&](std::span<const std::int32_t> leader) {
            kv.tokens[0].assign(leader.begin(), leader.end());
            auto hold = dpc.publish_prefix(0, leader, 2048);
            REQUIRE_FALSE(hold.objects().empty());
            return hold;
        };
        const auto attach_position = [](std::int64_t position, pc::Hold hold) {
            return CoalesceAttach{
                .state = AttachState::ready,
                .attach_position = position,
                .hold = std::make_shared<pc::Hold>(std::move(hold)),
            };
        };
        const auto check_rejected = [&](int session, const CoalesceAttach& att, std::span<const std::int32_t> p) {
            dpc.reset_session(session);
            kv.ops.clear();
            const auto out = dpc.attach_follower(session, att, p);
            CHECK(out.fell_back);
            CHECK(out.restored_tokens == 0);
            CHECK_FALSE(out.point);
            CHECK(kv.ops.empty());
        };

        // The attach position must name the Hold's Restore Point.
        {
            const CoalesceAttach wrong_position = attach_position(1536, publish(held_prefix));
            check_rejected(1, wrong_position, prompt);
        }
        // The Hold's token IDs must be the follower prompt's prefix.
        {
            const std::vector<std::int32_t> other = make_prompt(2560, 13);
            const CoalesceAttach other_prompt = attach_position(2048, publish(std::span(other).first(2048)));
            check_rejected(2, other_prompt, prompt);
        }
        // A Hold from a Store with another block size carries a stray Block at 256.
        {
            pc::Store bad_store(
                pc::namespace_key({.files = {{"bad-block", "01"}}, .host_form = "host", .block_tokens = 256}),
                pc::Config{.host_bytes = 16u << 20, .block_tokens = 256, .sweeper = false});
            const std::vector<std::int32_t> p = make_prompt(600, 14);
            const pc::Chain chain(bad_store.ns(), std::span(p).first(512));
            std::vector<pc::NewObject> objects;
            auto b256 = bad_store.allocate(64);
            REQUIRE(b256);
            if (!(b256)) {
                std::abort();
            }
            objects.push_back({.kind = pc::ObjectKind::block, .position = 256, .payload = std::move(*b256)});
            auto b512 = bad_store.allocate(64);
            REQUIRE(b512);
            if (!(b512)) {
                std::abort();
            }
            objects.push_back({.kind = pc::ObjectKind::block, .position = 512, .payload = std::move(*b512)});
            auto pt512 = bad_store.allocate(64);
            REQUIRE(pt512);
            if (!(pt512)) {
                std::abort();
            }
            objects.push_back({.kind = pc::ObjectKind::point, .position = 512, .payload = std::move(*pt512)});
            pc::Hold bad_hold = bad_store.publish_pinned(chain, 512, std::move(objects));
            REQUIRE_FALSE(bad_hold.empty());
            check_rejected(3, attach_position(512, std::move(bad_hold)), p);
        }
        // Payload sizes must match the compact format.
        {
            pc::Store small_store(
                pc::namespace_key({.files = {{"small-object", "01"}}, .host_form = "host", .block_tokens = 512}),
                pc::Config{.host_bytes = 16u << 20, .block_tokens = 512, .sweeper = false});
            const std::vector<std::int32_t> p = make_prompt(512, 15);
            const pc::Chain chain(small_store.ns(), p);
            std::vector<pc::NewObject> objects;
            auto b512 = small_store.allocate(16);
            REQUIRE(b512);
            if (!(b512)) {
                std::abort();
            }
            objects.push_back({.kind = pc::ObjectKind::block, .position = 512, .payload = std::move(*b512)});
            auto pt512 = small_store.allocate(16);
            REQUIRE(pt512);
            if (!(pt512)) {
                std::abort();
            }
            objects.push_back({.kind = pc::ObjectKind::point, .position = 512, .payload = std::move(*pt512)});
            pc::Hold small_hold = small_store.publish_pinned(chain, 512, std::move(objects));
            REQUIRE_FALSE(small_hold.empty());
            check_rejected(4, attach_position(512, std::move(small_hold)), p);
        }
        // The Store and the transfer format must share their block size.
        pc::Store other_block(
            pc::namespace_key({.files = {{"other-block", "01"}}, .host_form = "host", .block_tokens = 256}),
            pc::Config{.host_bytes = 16u << 20, .block_tokens = 256, .sweeper = false});
        CHECK_THROWS_AS(DevicePromptCache(other_block, kv, coal), std::invalid_argument);
    }

    TEST_CASE("host_restore_e2e: a malformed Restore Point is a clean prefix miss with no device write") {
        FakeKv kv;
        const std::vector<std::int32_t> prompt = make_prompt(1024 + 16, 16);
        kv.feed(0, prompt);
        const std::int64_t R = 1024;
        const std::size_t point_bytes = pc::restore_point_bytes(kv.format(), R, false);
        auto src = make_store();
        auto good = src->allocate(point_bytes);
        REQUIRE(good);
        if (!(good)) {
            std::abort();
        }
        amiom::engram::SessionHasherState eng{};
        eng.next_pos = R;
        eng.tail_len = 3;
        eng.tail = {prompt[1021], prompt[1022], prompt[1023]};
        REQUIRE(kv.capture_restore_point(0, R, eng, nullptr, *good));
        const std::vector<std::byte> valid(good->span().begin(), good->span().end());
        const auto view = pc::decode_restore_point(kv.format(), std::span<const std::byte>(valid));
        REQUIRE(view);
        if (!(view)) {
            std::abort();
        }
        const std::size_t lookback_at = pc::kCompactPointHeaderBytes + view->swa.size() + view->carry.size();
        const std::size_t tail_ids_at = lookback_at + 8;

        const auto check_malformed = [&](const std::vector<std::byte>& payload) {
            auto store = make_store();
            const pc::Chain chain(store->ns(), prompt);
            std::vector<pc::NewObject> objects;
            for (std::int64_t p = 512; p <= R; p += 512) {
                auto block = store->allocate(pc::plan_canonical_block(kv.format(), p - 512, p, 1).total_bytes);
                REQUIRE(block);
                if (!(block)) {
                    std::abort();
                }
                REQUIRE(kv.capture_block(0, p, *block));
                objects.push_back(
                    {.kind = pc::ObjectKind::block,
                     .position = static_cast<std::int32_t>(p),
                     .payload = std::move(*block)});
            }
            auto point = store->allocate(point_bytes);
            REQUIRE(point);
            if (!(point)) {
                std::abort();
            }
            std::memcpy(point->span().data(), payload.data(), point_bytes);
            objects.push_back(
                {.kind = pc::ObjectKind::point,
                 .position = static_cast<std::int32_t>(R),
                 .payload = std::move(*point)});
            pc::Hold hold = store->publish_pinned(chain, R, std::move(objects));
            REQUIRE_FALSE(hold.empty());
            PrefillCoalescer coal;
            DevicePromptCache dpc(*store, kv, coal);
            kv.ops.clear();
            const amiom::engine::RestoreOutcome out = dpc.lookup_and_restore(1, prompt);
            CHECK(out.fell_back);
            CHECK(out.restored_tokens == 0);
            CHECK(dpc.fallbacks() == 1);
            CHECK(kv.ops.empty());
            CHECK(kv.session_position(1) == 0);
        };

        // A payload that does not decode.
        auto corrupted = valid;
        corrupted[0] ^= std::byte{0xff};
        check_malformed(corrupted);
        // A payload whose tail length breaks the streamer's look-back.
        auto bad_len = valid;
        bad_len[lookback_at + 20] = std::byte{2};
        check_malformed(bad_len);
        // A payload whose look-back token does not match the prompt.
        auto bad_ids = valid;
        const std::int32_t wrong = prompt[1021] + 1;
        std::memcpy(bad_ids.data() + tail_ids_at, &wrong, sizeof(wrong));
        check_malformed(bad_ids);
    }
}

namespace {

using amiom::Device;
using amiom::Tensor;
using amiom::engine::RestoreOutcome;
using amiom::model::BackboneWeights;
using amiom::model::GraphBucketConfig;
using amiom::model::KvCache;
using amiom::model::KvCacheConfig;
using amiom::model::KvIo;
using amiom::model::KvMode;
using amiom::test::models::make_det_bf16_tensor;
using amiom::test::models::make_synthetic_40l_engram;
using amiom::test::models::max_bf16_abs_diff;

constexpr std::int64_t kCtx = 4608;

amiom::engram::EngramStreamConfig engram_config() {
    return amiom::engram::EngramStreamConfig{
        .queue_depth = 32,
        .l1_priority_credits = 24,
        .row_cache_bytes = 2ULL << 20,
        .num_staging_generations = 2,
        .use_o_direct = false,
        .max_rows = 2048,
    };
}

// One GPU running the synthetic 40-layer Backbone over a 4-Session KvCache, with or without Engram.
struct Rig {
    Device& dev;
    const BackboneWeights& bw;
    amiom::engram::EngramStreamer* engram;
    amiom::model::Backbone backbone;
    amiom::model::BaselineColdExpertHook cold;
    KvCache kv;
    amiom::model::GraphRunner runner;
    Tensor logits;
    std::vector<std::int32_t> argmax;
    std::uint64_t step = 1;

    Rig(Device& d, const BackboneWeights& w, amiom::engram::EngramStreamer* e) :
        dev(d),
        bw(w),
        engram(e),
        backbone(w, static_cast<std::size_t>(kCtx)),
        cold(
            nullptr,
            w.expert_slots,
            w.args,
            &d,
            amiom::model::BaselineColdExpertConfig{.staging_slots = 1, .max_rows = 2048}),
        kv(w.args,
           {&d},
           KvCacheConfig{
               .world_size = 1,
               .max_sessions = 4,
               .context_length = kCtx,
               .chunk_tokens = 2048,
               .mode = KvMode::CompactFp4Fp8,
           }),
        runner(
            backbone,
            kv,
            GraphBucketConfig{
                .decode_buckets = {1, 2, 4},
                .prefill_buckets = {64, 512, 2048},
                .enable_graphs = true,
                .poison_pad_rows = true,
                .max_decode_logit_rows = 4,
                .max_prefill_logit_rows = 1,
            }),
        logits(amiom::zeros(amiom::Shape{1u, static_cast<std::size_t>(w.args.vocab_size)}, amiom::DataType::BF16, d)) {}

    void reset(int s) {
        kv.reset_session(s);
        if (engram != nullptr) {
            engram->reset_session(s);
        }
    }

    // Prefills `tokens` onto Session s from its position in chunks of `chunk`; the last row's logits.
    std::vector<std::uint16_t> prefill(int s, std::span<const std::int32_t> tokens, std::uint32_t chunk) {
        runner.run_prefill(
            kv,
            engram,
            cold,
            nullptr,
            s,
            amiom::model::PrefillInputs{
                .step_id_base = step,
                .token_ids = tokens,
                .start_pos = kv.session_position(s),
                .chunk_tokens = chunk,
            },
            amiom::model::HeadOutputs{
                .logit_start_row = amiom::model::kLogitStartFromTail,
                .logit_row_count = 1u,
                .argmax_ids_host = &argmax,
                .logits_rank0 = &logits,
                .compute_argmax = true,
            },
            amiom::model::CedConfig{.enable_ced = false});
        step += tokens.size() / chunk + 2;
        dev.compute_stream().synchronize();
        return logits.to_vector<std::uint16_t>();
    }

    // Feeds one token to Session s; its logits, and the greedy next token in *top1.
    std::vector<std::uint16_t> decode(int s, std::int32_t token, std::int32_t* top1) {
        const std::array<std::int32_t, 1> ids{token};
        const std::array<std::int32_t, 1> sessions{s};
        runner.run_step(
            kv,
            engram,
            cold,
            amiom::model::StepInputs{
                .step_id = step++,
                .token_ids = ids,
                .session_ids = sessions,
                .start_pos = kv.session_position(s),
                .update_kv_reach = true,
            },
            amiom::model::HeadOutputs{
                .logit_start_row = 0u,
                .logit_row_count = 1u,
                .argmax_ids_host = &argmax,
                .logits_rank0 = &logits,
                .compute_argmax = true,
            });
        dev.compute_stream().synchronize();
        *top1 = argmax.at(0);
        return logits.to_vector<std::uint16_t>();
    }

    [[nodiscard]] Tensor pool(const KvCopy& c) const {
        switch (c.pool) {
            case KvPool::swa: return kv.swa_ring(0, c.index);
            case KvPool::compressed_kv: return kv.compressed_kv(0, c.index);
            case KvPool::index_k: return kv.index_k(0, c.index);
            case KvPool::compressor_state: return kv.compressor_state(0, c.index);
        }
        return {};
    }

    // The device bytes the copies address, concatenated in copy order.
    std::vector<std::byte> read(std::span<const KvCopy> copies) {
        std::size_t n = 0;
        for (const KvCopy& c : copies) {
            n += c.bytes;
        }
        std::vector<std::byte> out(n);
        std::size_t at = 0;
        for (const KvCopy& c : copies) {
            amiom::copy_to_host(dev.compute_stream(), pool(c), c.device_offset, std::span(out).subspan(at, c.bytes));
            at += c.bytes;
        }
        return out;
    }

    // Session a's and b's KV bytes of the Blocks below R and of the Restore Point at R.
    bool same_kv(int a, int b, std::int64_t R) {
        const pc::CompactFormatSpec spec = amiom::model::compact_spec_for(kv.restore_point_layout(), kv.layer_table());
        const auto& lt = kv.layer_table();
        for (std::int64_t e = spec.block_tokens; e <= R; e += spec.block_tokens) {
            if (read(amiom::model::plan_block_copies(spec, lt, a, e)) !=
                read(amiom::model::plan_block_copies(spec, lt, b, e))) {
                return false;
            }
        }
        return read(amiom::model::plan_point_copies(spec, lt, a, R)) ==
               read(amiom::model::plan_point_copies(spec, lt, b, R));
    }
};

std::vector<std::int32_t> device_prompt(std::size_t n, int seed, int vocab) {
    std::vector<std::int32_t> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = static_cast<std::int32_t>(
            (i * 17 + static_cast<std::size_t>(seed) * 29 + 5) % static_cast<std::size_t>(vocab));
    }
    return out;
}

// Decodes `steps` greedy tokens on Session ref from `first` and feeds the same tokens to Session test; checks
// max |Δ| <= 1e-3 and identical top-1 at every step.
void check_decode_parity(Rig& rig, int ref, int test, std::int32_t first, int steps) {
    std::int32_t tok = first;
    for (int i = 0; i < steps; ++i) {
        std::int32_t top_ref = -1, top_test = -1;
        const auto a = rig.decode(ref, tok, &top_ref);
        const auto b = rig.decode(test, tok, &top_test);
        INFO("decode step ", i);
        CHECK(max_bf16_abs_diff(a, b) <= 1e-3f);
        CHECK(top_ref == top_test);
        tok = top_ref;
    }
}

}  // namespace

// The first HIP device init in a process extracts ~61 MiB of ROCm COMGR fatbins into $TMPDIR (test-writes charges it to
// the first case); the cases themselves write < 5 MiB (Engram GGUF, SSD Tier files).
TEST_SUITE("device") {
    // Disk writes (~62 MiB): ROCm libamd_comgr fatbin/JIT temp files in $TMPDIR on first hipBLASLt/rocBLAS init.
    TEST_CASE("device_restore_e2e: kvio Restore Point round trip re-seeds Engram and matches fresh decode") {
        Device dev(0);
        auto fx = make_synthetic_40l_engram(dev);
        amiom::engram::EngramStreamer engram(*fx.gguf, *fx.policy, {&dev}, engram_config());
        Rig rig(dev, fx.weights, &engram);
        KvIo io(rig.kv, {&dev});
        auto store = make_store();
        PrefillCoalescer coal;
        DevicePromptCacheConfig cfg;
        cfg.smart.strict_exactness = false;  // an odd R: the ratio-2 carry is in the point
        DevicePromptCache dpc(*store, io, coal, cfg);
        dpc.set_engram(&engram);

        const auto D = static_cast<std::size_t>(fx.weights.args.dim);
        Tensor taps_src = make_det_bf16_tensor(amiom::Shape{128u, 3u * D}, 1.0f, 7, dev);
        Tensor taps_dst = amiom::zeros(amiom::Shape{128u, 3u * D}, amiom::DataType::BF16, dev);
        REQUIRE(taps_src.byte_size() == io.format().dspark_tap_bytes);

        constexpr std::int64_t P = 1101;
        const std::vector<std::int32_t> prompt = device_prompt(P, 1, fx.weights.args.vocab_size);
        for (int s = 0; s < 4; ++s) {
            rig.reset(s);
        }
        dpc.bind_dspark_taps(0, &taps_src);
        CHECK(dpc.lookup_and_restore(0, prompt).restored_tokens == 0);
        rig.prefill(0, prompt, 512);
        const std::int32_t first = rig.argmax.at(0);
        const auto committed = dpc.capture_and_commit(0, prompt);
        REQUIRE(committed.committed);
        CHECK(committed.blocks == 2);
        CHECK(committed.points == std::vector<std::int64_t>{P});

        // Session 2 restores the prompt (plus a new token it has not seen).
        dpc.bind_dspark_taps(2, &taps_dst);
        std::vector<std::int32_t> next = prompt;
        next.push_back(first);
        const RestoreOutcome r = dpc.lookup_and_restore(2, next);
        CHECK(r.restored_tokens == P);
        CHECK(r.blocks == 2);
        CHECK(rig.kv.session_position(2) == P);
        CHECK(rig.same_kv(0, 2, P));
        CHECK(taps_src.to_vector<std::uint16_t>() == taps_dst.to_vector<std::uint16_t>());
        const auto e0 = engram.save_session_state(0);
        const auto e2 = engram.save_session_state(2);
        CHECK(e2.next_pos == e0.next_pos);
        CHECK(e2.tail_len == e0.tail_len);
        CHECK(e2.tail == e0.tail);

        check_decode_parity(rig, 0, 2, first, 8);
    }

    TEST_CASE("device_restore_e2e: exactness-guarded hit resumed by a prefill-M chunk matches fresh prefill") {
        Device dev(0);
        auto fx = make_synthetic_40l_engram(dev);
        amiom::engram::EngramStreamer engram(*fx.gguf, *fx.policy, {&dev}, engram_config());
        Rig rig(dev, fx.weights, &engram);
        KvIo io(rig.kv, {&dev});
        auto store = make_store();
        PrefillCoalescer coal;
        DevicePromptCache dpc(*store, io, coal);  // strict exactness, M align 32
        dpc.set_engram(&engram);
        const int V = fx.weights.args.vocab_size;
        for (int s = 0; s < 4; ++s) {
            rig.reset(s);
        }

        // Session 1 prefills a 1600-token prompt with a system head ending at 1100; the head point lands at 1088.
        constexpr std::uint32_t C = 544;  // chunk ends 544, 1088 = R, 1600
        const std::vector<std::int32_t> prompt = device_prompt(1600, 2, V);
        const std::vector<pc::Segment> segs{
            {.begin = 0, .end = 1100, .message = 0, .kind = "system"},
            {.begin = 1100, .end = 1600, .message = 1, .kind = "user"}};
        dpc.lookup_and_restore(1, prompt, segs);
        const std::vector<std::int64_t> full_from = dpc.plan_ced_full_from(1, 1600);
        REQUIRE(full_from == std::vector<std::int64_t>{1088, 1600});
        rig.prefill(1, std::span(prompt).first(1088), C);
        CHECK(dpc.capture_due(1));
        rig.prefill(1, std::span(prompt).subspan(1088), C);
        REQUIRE(dpc.capture_and_commit(1, prompt, {}, segs).points == std::vector<std::int64_t>{1088, 1600});

        // A variant diverging at 1300: Session 2 restores R = 1088 and resumes with one prefill-M chunk; Session 3
        // prefills it fresh with the same chunk boundaries.
        std::vector<std::int32_t> variant = prompt;
        for (std::size_t i = 1300; i < variant.size(); ++i) {
            variant[i] = static_cast<std::int32_t>((variant[i] + 11) % V);
        }
        const RestoreOutcome r = dpc.lookup_and_restore(2, variant);
        REQUIRE(r.restored_tokens == 1088);
        CHECK(amiom::engine::ExactnessGuard::is_m_aligned(r.restored_tokens, 32));
        const auto resumed = rig.prefill(2, std::span(variant).subspan(1088), C);
        const std::int32_t top_resumed = rig.argmax.at(0);
        const auto fresh = rig.prefill(3, variant, C);
        const std::int32_t top_fresh = rig.argmax.at(0);
        CHECK(max_bf16_abs_diff(resumed, fresh) <= 1e-3f);
        CHECK(top_resumed == top_fresh);
        // The KV at and past the restore boundary: Blocks 512..1536 and the point rows at 1600, bit-identical.
        CHECK(rig.same_kv(2, 3, 1600));
        check_decode_parity(rig, 3, 2, top_fresh, 4);
    }

    TEST_CASE("device_restore_e2e: 4 identical-prefix Requests coalesce through KvIo at >= 1.8x with exact logits") {
        using amiom::engine::AttachState;
        using amiom::engine::CoalesceRole;
        using amiom::engine::ExecuteStepOptions;
        using amiom::engine::MultiSessionRunner;
        using amiom::engine::MultiSessionScheduler;
        using amiom::engine::MultiSessionSchedulerConfig;
        using amiom::engine::ScheduledStep;
        using amiom::engine::StepExecutionResult;

        Device dev(0);
        const BackboneWeights bw = amiom::test::models::make_synthetic_40l_weights(dev);
        Rig rig(dev, bw, nullptr);
        KvIo io(rig.kv, {&dev});
        const int V = bw.args.vocab_size;

        constexpr std::int64_t kShared = 4096;
        constexpr std::int64_t kPromptLen = kShared + 64;
        std::vector<std::vector<std::int32_t>> prompts(4, device_prompt(kPromptLen, 4, V));
        for (int r = 0; r < 4; ++r) {
            for (std::int64_t i = kShared; i < kPromptLen; ++i) {
                prompts[static_cast<std::size_t>(r)][static_cast<std::size_t>(i)] =
                    static_cast<std::int32_t>((static_cast<std::size_t>(r + 1) * 31u + (i - kShared) * 13u + 7u) % V);
            }
        }
        const auto sched_cfg = [] {
            MultiSessionSchedulerConfig sc;
            sc.max_sessions = 4;
            sc.max_context_per_session = kCtx;
            sc.prefill_chunk_tokens = 2048;
            sc.max_prefill_chunk_tokens = 2048;
            sc.decode_buckets = {1, 2, 4};
            sc.prefill_buckets = {64, 512, 2048};
            sc.reproducible_mode = true;
            return sc;
        };
        // Runs every chunk the scheduler hands out; `after` sees each executed chunk. The last-chunk logits per
        // Session.
        const auto run = [&](MultiSessionScheduler& sched,
                             MultiSessionRunner& runner,
                             const std::function<void(const ScheduledStep&)>& after) {
            std::vector<std::vector<std::uint16_t>> out(4);
            while (true) {
                const ScheduledStep st = sched.next_step();
                if (!st.is_chunk) {
                    break;
                }
                const auto idx = static_cast<std::size_t>(st.chunk_session);
                const auto toks =
                    std::span<const std::int32_t>(prompts[idx])
                        .subspan(static_cast<std::size_t>(st.chunk_first), static_cast<std::size_t>(st.chunk_rows));
                const bool last = st.chunk_first + st.chunk_rows == kPromptLen;
                ExecuteStepOptions opts;
                opts.project_chunk_last_logit = last;
                opts.compute_argmax = last;
                const StepExecutionResult res = runner.execute_step(st, toks, rig.cold, opts);
                after(st);
                if (last) {
                    out[idx] = res.logits_rank0.to_vector<std::uint16_t>();
                    out[idx].resize(static_cast<std::size_t>(V));
                    sched.set_waiting(st.chunk_session, true);
                }
            }
            dev.compute_stream().synchronize();
            return out;
        };

        // Warm-up of the prefill buckets, so the timing sees no first-use cost.
        {
            MultiSessionScheduler sched(sched_cfg());
            MultiSessionRunner runner(sched, rig.runner, rig.kv);
            runner.reset_session(0);
            REQUIRE(sched.admit(1, kPromptLen, 0).has_value());
            (void)run(sched, runner, [](const ScheduledStep&) {});
        }

        std::vector<std::vector<std::uint16_t>> plain;
        double plain_ms = 0.0;
        {
            MultiSessionScheduler sched(sched_cfg());
            MultiSessionRunner runner(sched, rig.runner, rig.kv);
            for (int r = 0; r < 4; ++r) {
                runner.reset_session(r);
                REQUIRE(sched.admit(static_cast<std::uint64_t>(r + 1), kPromptLen, 0) == r);
            }
            const auto t0 = std::chrono::steady_clock::now();
            plain = run(sched, runner, [](const ScheduledStep&) {});
            plain_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }

        std::vector<std::vector<std::uint16_t>> coalesced;
        double coalesced_ms = 0.0;
        {
            auto store = make_store();
            PrefillCoalescer coal;
            DevicePromptCache dpc(*store, io, coal);
            MultiSessionScheduler sched(sched_cfg());
            sched.set_prefill_coalescer(&coal);
            MultiSessionRunner runner(sched, rig.runner, rig.kv);
            const std::vector<std::uint64_t> ids{101, 102, 103, 104};
            for (int r = 0; r < 4; ++r) {
                runner.reset_session(r);
                dpc.reset_session(r);
                const auto adm =
                    sched.admit_with_coalescing(ids[static_cast<std::size_t>(r)], prompts[static_cast<std::size_t>(r)]);
                REQUIRE(adm.has_value());
                if (!(adm)) {
                    std::abort();
                }
                REQUIRE(adm->session == r);
                CHECK(adm->decision.role == (r == 0 ? CoalesceRole::leader : CoalesceRole::follower));
            }
            int attached = 0;
            const auto t0 = std::chrono::steady_clock::now();
            coalesced = run(sched, runner, [&](const ScheduledStep& st) {
                const std::int32_t s = st.chunk_session;
                const auto idx = static_cast<std::size_t>(s);
                const auto target = coal.leader_target_boundary(ids[idx]);
                if (!target || rig.kv.session_position(s) < *target) {
                    return;
                }
                pc::Hold h = dpc.publish_prefix(s, prompts[idx], *target);
                REQUIRE_FALSE(h.objects().empty());
                coal.on_leader_progress(ids[idx], *target, std::move(h));
                for (const auto& wake : sched.poll_coalesced_followers()) {
                    REQUIRE(wake.attach.state == AttachState::ready);
                    const RestoreOutcome r =
                        dpc.attach_follower(wake.session, wake.attach, prompts[static_cast<std::size_t>(wake.session)]);
                    REQUIRE(r.restored_tokens == kShared);
                    const std::vector<std::int64_t> follower_points = dpc.plan_ced_full_from(wake.session, kPromptLen);
                    REQUIRE_FALSE(follower_points.empty());
                    CHECK(follower_points.back() == kPromptLen);
                    sched.advance_restored(wake.session, kShared);
                    coal.ack_attach(wake.request_id);
                    sched.set_waiting(wake.session, false);
                    ++attached;
                }
                if (st.chunk_first + st.chunk_rows == kPromptLen) {
                    coal.complete_leader(ids[idx]);
                }
            });
            coalesced_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            CHECK(attached == 3);
            CHECK(dpc.coalescer_stats().followers_coalesced == 3);
            CHECK(dpc.coalescer_stats().active_holds == 0);
        }

        const double speedup = plain_ms / std::max(coalesced_ms, 1e-6);
        MESSAGE("uncoalesced_ms=", plain_ms, " coalesced_ms=", coalesced_ms, " speedup=", speedup);
        CHECK(speedup >= 1.8);
        for (std::size_t r = 0; r < 4; ++r) {
            CHECK(coalesced[r] == plain[r]);
        }
    }

    TEST_CASE("device_restore_e2e: SSD Tier spill and restart restores onto the GPU within the staging cap") {
        Device dev(0);
        const BackboneWeights bw = amiom::test::models::make_synthetic_40l_weights(dev);
        Rig rig(dev, bw, nullptr);
        KvIo io(rig.kv, {&dev});
        amiom::test::TempDir tmp;
        pc::PreadReader reader;
        for (int s = 0; s < 4; ++s) {
            rig.reset(s);
        }
        const std::vector<std::int32_t> prompt = device_prompt(1088, 3, bw.args.vocab_size);
        std::int32_t first = -1;
        {
            auto store = make_store();
            pc::SsdTier ssd(*store, ssd_config(tmp.root()), reader);
            PrefillCoalescer coal;
            DevicePromptCache dpc(*store, io, coal);
            dpc.set_ssd_tier(&ssd);
            dpc.lookup_and_restore(0, prompt);
            rig.prefill(0, prompt, 512);
            first = rig.argmax.at(0);
            REQUIRE(dpc.capture_and_commit(0, prompt).committed);
            ssd.flush();
            const auto ssd_st = dpc.ssd_stats();
            REQUIRE(ssd_st.has_value());
            if (!ssd_st) {
                std::abort();
            }
            CHECK(ssd_st->writes >= 3);
            CHECK(ssd_st->peak_staging_bytes <= 8u * 1024u * 1024u);
        }
        auto store = make_store();
        pc::SsdTier ssd(*store, ssd_config(tmp.root()), reader);
        PrefillCoalescer coal;
        DevicePromptCache dpc(*store, io, coal);
        dpc.set_ssd_tier(&ssd);
        std::vector<std::int32_t> next = prompt;
        next.push_back(first);
        const RestoreOutcome r = dpc.lookup_and_restore(1, next);
        CHECK(r.tier == pc::Tier::ssd);
        CHECK(r.restored_tokens == 1088);
        CHECK(dpc.fallbacks() == 0);
        const auto ssd_st_final = dpc.ssd_stats();
        REQUIRE(ssd_st_final.has_value());
        if (!ssd_st_final) {
            std::abort();
        }
        CHECK(ssd_st_final->peak_staging_bytes <= 8u * 1024u * 1024u);
        CHECK(rig.same_kv(0, 1, 1088));
        check_decode_parity(rig, 0, 1, first, 4);
    }

    TEST_CASE("device_restore_e2e: malformed Engram look-backs fail as a clean prefix miss") {
        Device dev(0);
        auto fx = make_synthetic_40l_engram(dev);
        amiom::engram::EngramStreamer engram(*fx.gguf, *fx.policy, {&dev}, engram_config());
        Rig rig(dev, fx.weights, &engram);
        KvIo io(rig.kv, {&dev});
        auto store = make_store();
        PrefillCoalescer coal;
        DevicePromptCache dpc(*store, io, coal);
        dpc.set_engram(&engram);
        const int V = fx.weights.args.vocab_size;
        for (int s = 0; s < 4; ++s) {
            rig.reset(s);
        }

        constexpr std::int64_t R = 1024;
        const std::vector<std::int32_t> prompt = device_prompt(R, 5, V);
        dpc.lookup_and_restore(0, prompt);
        rig.prefill(0, prompt, 512);
        REQUIRE(dpc.capture_and_commit(0, prompt).committed);
        const amiom::engram::SessionHasherState good = engram.save_session_state(0);
        REQUIRE(good.next_pos == R);
        REQUIRE(good.tail_len == 3);

        const std::size_t point_bytes = pc::restore_point_bytes(io.format(), R, false);
        auto buf = store->allocate(point_bytes);
        REQUIRE(buf);
        if (!(buf)) {
            std::abort();
        }
        // Capture rejects a look-back that breaks the streamer's tail length or the vocabulary.
        auto bad = good;
        bad.tail_len = 0;
        CHECK_FALSE(io.capture_restore_point(0, R, bad, nullptr, *buf));
        bad = good;
        bad.tail_len = 2;
        CHECK_FALSE(io.capture_restore_point(0, R, bad, nullptr, *buf));
        bad = good;
        bad.tail[0] = V;
        CHECK_FALSE(io.capture_restore_point(0, R, bad, nullptr, *buf));
        REQUIRE(io.capture_restore_point(0, R, good, nullptr, *buf));

        const auto view = pc::decode_restore_point(io.format(), buf->span());
        REQUIRE(view);
        if (!(view)) {
            std::abort();
        }
        const std::size_t lookback_at = pc::kCompactPointHeaderBytes + view->swa.size() + view->carry.size();
        const std::size_t tail_ids_at = lookback_at + 8;
        const std::size_t tail_len_at = lookback_at + 20;
        auto restore_rejects = [&] {
            amiom::engram::SessionHasherState out{};
            CHECK_FALSE(io.restore_point(1, R, buf->span(), out, nullptr));
            CHECK(rig.kv.session_position(1) == 0);
        };
        // Restore rejects the inconsistent tail length and tail ID before writing the Session's KV.
        buf->span()[tail_len_at] = std::byte{0};
        restore_rejects();
        REQUIRE(io.capture_restore_point(0, R, good, nullptr, *buf));
        const std::int32_t out_of_vocab = V;
        std::memcpy(buf->span().data() + tail_ids_at, &out_of_vocab, sizeof(out_of_vocab));
        restore_rejects();

        // A Store holding that malformed point is a clean prefix miss through DevicePromptCache, without
        // re-seeding Engram or throwing.
        REQUIRE(io.capture_restore_point(0, R, good, nullptr, *buf));
        buf->span()[tail_len_at] = std::byte{0};
        auto bad_store = make_store();
        const pc::Chain chain(bad_store->ns(), prompt);
        std::vector<pc::NewObject> objects;
        for (std::int64_t p = 512; p <= R; p += 512) {
            auto block = bad_store->allocate(pc::plan_canonical_block(io.format(), p - 512, p, 1).total_bytes);
            REQUIRE(block);
            if (!(block)) {
                std::abort();
            }
            REQUIRE(io.capture_block(0, p, *block));
            objects.push_back(
                {.kind = pc::ObjectKind::block,
                 .position = static_cast<std::int32_t>(p),
                 .payload = std::move(*block)});
        }
        auto point = bad_store->allocate(point_bytes);
        REQUIRE(point);
        if (!(point)) {
            std::abort();
        }
        std::memcpy(point->span().data(), buf->span().data(), point_bytes);
        objects.push_back({.kind = pc::ObjectKind::point, .position = R, .payload = std::move(*point)});
        pc::Hold hold = bad_store->publish_pinned(chain, R, std::move(objects));
        REQUIRE_FALSE(hold.empty());

        PrefillCoalescer coal2;
        std::vector<std::string> warnings;
        DevicePromptCache dpc2(
            *bad_store, io, coal2, DevicePromptCacheConfig{.warn = [&](std::string_view code, std::string_view) {
                warnings.emplace_back(code);
            }});
        dpc2.set_engram(&engram);
        std::vector<std::int32_t> next = prompt;
        next.push_back(7);
        const RestoreOutcome r = dpc2.lookup_and_restore(2, next);
        CHECK(r.fell_back);
        CHECK(r.restored_tokens == 0);
        CHECK(dpc2.fallbacks() == 1);
        REQUIRE(warnings.size() == 1u);
        CHECK(rig.kv.session_position(2) == 0);
        const auto e2 = engram.save_session_state(2);
        CHECK(e2.next_pos == 0);
        CHECK(e2.tail_len == 0);

        // A valid tail length and in-vocabulary tail tokens that do not match the prompt is also a clean prefix miss:
        // the Session stays at 0, its KV pools are untouched and its Engram state is not re-seeded.
        REQUIRE(io.capture_restore_point(0, R, good, nullptr, *buf));
        const std::int32_t wrong_id =
            static_cast<std::int32_t>((good.tail[0] + 1) % V) == prompt[static_cast<std::size_t>(R - 3)]
                ? static_cast<std::int32_t>((good.tail[0] + 2) % V)
                : static_cast<std::int32_t>((good.tail[0] + 1) % V);
        std::memcpy(buf->span().data() + tail_ids_at, &wrong_id, sizeof(wrong_id));
        auto bad_ids_store = make_store();
        const pc::Chain bad_ids_chain(bad_ids_store->ns(), prompt);
        std::vector<pc::NewObject> bad_ids_objects;
        for (std::int64_t p = 512; p <= R; p += 512) {
            auto block = bad_ids_store->allocate(pc::plan_canonical_block(io.format(), p - 512, p, 1).total_bytes);
            REQUIRE(block);
            if (!(block)) {
                std::abort();
            }
            REQUIRE(io.capture_block(0, p, *block));
            bad_ids_objects.push_back(
                {.kind = pc::ObjectKind::block,
                 .position = static_cast<std::int32_t>(p),
                 .payload = std::move(*block)});
        }
        auto bad_ids_point = bad_ids_store->allocate(point_bytes);
        REQUIRE(bad_ids_point);
        if (!(bad_ids_point)) {
            std::abort();
        }
        std::memcpy(bad_ids_point->span().data(), buf->span().data(), point_bytes);
        bad_ids_objects.push_back(
            {.kind = pc::ObjectKind::point,
             .position = static_cast<std::int32_t>(R),
             .payload = std::move(*bad_ids_point)});
        pc::Hold bad_ids_hold = bad_ids_store->publish_pinned(bad_ids_chain, R, std::move(bad_ids_objects));
        REQUIRE_FALSE(bad_ids_hold.empty());
        rig.reset(3);
        const pc::CompactFormatSpec spec = io.format();
        const auto& lt = rig.kv.layer_table();
        const auto point_before = rig.read(amiom::model::plan_point_copies(spec, lt, 3, R));
        const auto block_before = rig.read(amiom::model::plan_block_copies(spec, lt, 3, 512));
        PrefillCoalescer coal3;
        std::vector<std::string> warnings3;
        DevicePromptCache dpc3(
            *bad_ids_store, io, coal3, DevicePromptCacheConfig{.warn = [&](std::string_view code, std::string_view) {
                warnings3.emplace_back(code);
            }});
        dpc3.set_engram(&engram);
        const RestoreOutcome r3 = dpc3.lookup_and_restore(3, next);
        CHECK(r3.fell_back);
        CHECK(r3.restored_tokens == 0);
        CHECK(r3.blocks == 0);
        CHECK_FALSE(r3.point);
        CHECK(dpc3.fallbacks() == 1);
        REQUIRE(warnings3.size() == 1u);
        CHECK(rig.kv.session_position(3) == 0);
        CHECK(rig.read(amiom::model::plan_block_copies(spec, lt, 3, 512)) == block_before);
        CHECK(rig.read(amiom::model::plan_point_copies(spec, lt, 3, R)) == point_before);
        const auto e3 = engram.save_session_state(3);
        CHECK(e3.next_pos == 0);
        CHECK(e3.tail_len == 0);
    }
}
