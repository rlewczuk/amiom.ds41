// SPDX-License-Identifier: Apache-2.0

#include "amiom/engine/device_prompt_cache.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "engine/render_check.hpp"
#include "engine/scheduler.hpp"

namespace amiom::engine {

namespace pc = amiom::prompt_cache;

namespace {

pc::PointKind store_kind(detail::PointKind k) {
    switch (k) {
        case detail::PointKind::segment: return pc::PointKind::segment;
        case detail::PointKind::prompt_end: return pc::PointKind::prompt_end;
        case detail::PointKind::mark: return pc::PointKind::mark;
        case detail::PointKind::generation_end: return pc::PointKind::generation_end;
        case detail::PointKind::render: return pc::PointKind::render;
        case detail::PointKind::head: return pc::PointKind::head;
        case detail::PointKind::pre_answer: return pc::PointKind::pre_answer;
        case detail::PointKind::fork: return pc::PointKind::fork;
    }
    return pc::PointKind::segment;
}

bool has_host(const pc::Store& store, pc::ObjectKind kind, const pc::Key& key) {
    const auto o = store.object(kind, key);
    return o && (o->object.tiers & pc::tier_bit(pc::Tier::host)) != 0;
}

}  // namespace

struct DevicePromptCache::Impl {
    pc::Store& store;
    model::KvTransfer& kv;
    PrefillCoalescer& coalescer;
    DevicePromptCacheConfig cfg;
    pc::SsdTier* ssd = nullptr;
    engram::EngramStreamer* engram = nullptr;
    MultiSessionScheduler* scheduler = nullptr;
    ForkLearner forks;
    std::function<void(const CacheBreakInfo&)> break_fn;
    std::function<void(const RenderMismatchInfo&)> render_fn;
    std::int64_t fallbacks = 0;

    struct Session {
        std::vector<std::int32_t> prompt;
        std::vector<pc::Segment> segments;
        std::int64_t restored = 0;
        std::vector<std::pair<std::int64_t, pc::PointKind>> planned;  // ascending positions
        std::set<std::int64_t> captured;                              // planned points already pending
        std::vector<pc::NewObject> pending;
        std::vector<pc::PointRef> pending_points;
        std::string last_entry;
        Tensor* taps = nullptr;
    };
    std::unordered_map<int, Session> sessions;

    Impl(pc::Store& s, model::KvTransfer& k, PrefillCoalescer& c, DevicePromptCacheConfig conf) :
        store(s), kv(k), coalescer(c), cfg(std::move(conf)), forks(cfg.smart) {
        if (store.block_tokens() != kv.format().block_tokens) {
            throw std::invalid_argument(
                "DevicePromptCache: Store block_tokens " + std::to_string(store.block_tokens()) +
                " != transfer format block_tokens " + std::to_string(kv.format().block_tokens));
        }
    }

    void warn(std::string_view code, const std::string& message) const {
        if (cfg.warn) {
            cfg.warn(code, message);
        }
    }

    RestoreOutcome fall_back(const std::string& why) {
        ++fallbacks;
        warn("prompt_cache_restore_fallback", why);
        RestoreOutcome out;
        out.fell_back = true;
        return out;
    }

    // Loads the Hold's objects that only the SSD Tier holds; false when any of them did not load in time.
    bool fetch_missing(pc::Hold& hold, bool& from_ssd) {
        const auto missing = [&] {
            const auto o = hold.objects();
            return std::any_of(o.begin(), o.end(), [](const pc::ObjectRef& x) { return !x.host; });
        };
        if (!missing()) {
            return true;
        }
        if (ssd == nullptr) {
            return false;
        }
        from_ssd = true;
        struct Wait {
            std::mutex mu;
            std::condition_variable cv;
            bool done = false;
            pc::FetchResult result;
        };
        const auto w = std::make_shared<Wait>();
        const std::uint64_t id = ssd->fetch(hold, [w](const pc::FetchResult& r) {
            const std::lock_guard lock(w->mu);
            w->result = r;
            w->done = true;
            w->cv.notify_all();
        });
        bool done = false;
        {
            std::unique_lock lock(w->mu);
            done = w->cv.wait_for(lock, std::chrono::duration<double>(cfg.ssd_timeout_s), [&] { return w->done; });
        }
        if (!done) {
            ssd->cancel(id);  // on return its done has run
        }
        const std::lock_guard lock(w->mu);
        return done && w->result.failed.empty() && !missing();
    }

    // Why `hold` is not a restore of `prompt` (empty when it is): one Restore Point last at R, the contiguous Cache
    // Blocks below R with their payload sizes and token IDs, and `attach_position` (when given) equal to R.
    std::string invalid_hold(
        const pc::Hold& hold, std::span<const std::int32_t> prompt, std::optional<std::int64_t> attach_position) const {
        const auto objects = hold.objects();
        const std::int64_t B = kv.format().block_tokens;
        const std::int64_t P = static_cast<std::int64_t>(prompt.size());
        if (objects.empty() || objects.back().kind != pc::ObjectKind::point) {
            return "Hold has no Restore Point last";
        }
        const std::int64_t R = objects.back().position;
        if (R < 1 || R > P) {
            return "Restore Point at " + std::to_string(R) + " outside the prompt of " + std::to_string(P);
        }
        if (attach_position && *attach_position != R) {
            return "attach position " + std::to_string(*attach_position) + " != Restore Point at " + std::to_string(R);
        }
        std::set<std::int64_t> blocks;
        for (std::size_t i = 0; i < objects.size(); ++i) {
            const pc::ObjectRef& o = objects[i];
            const bool last = i + 1 == objects.size();
            if (o.kind == pc::ObjectKind::block) {
                if (last) {
                    return "Cache Block at " + std::to_string(o.position) + " is the last object";
                }
                if (o.position < B || o.position > R || o.position % B != 0) {
                    return "Cache Block at " + std::to_string(o.position) + " off the block boundary below R";
                }
                if (!blocks.insert(o.position).second) {
                    return "duplicate Cache Block at " + std::to_string(o.position);
                }
                const std::size_t want =
                    pc::plan_canonical_block(kv.format(), o.position - B, o.position, 1).total_bytes;
                if (o.bytes != want) {
                    return "Cache Block at " + std::to_string(o.position) + " has " + std::to_string(o.bytes) +
                           " B, expected " + std::to_string(want);
                }
                const auto ids = hold.tokens(i);
                const auto want_ids =
                    prompt.subspan(static_cast<std::size_t>(o.position - B), static_cast<std::size_t>(B));
                if (ids.size() != want_ids.size() || !std::equal(ids.begin(), ids.end(), want_ids.begin())) {
                    return "Cache Block at " + std::to_string(o.position) + " does not match the prompt";
                }
            } else if (o.kind == pc::ObjectKind::point) {
                if (!last) {
                    return "Restore Point at " + std::to_string(o.position) + " is not last";
                }
                if (o.position != R) {
                    return "Restore Point at " + std::to_string(o.position) + " != " + std::to_string(R);
                }
                const std::size_t no_taps = pc::restore_point_bytes(kv.format(), R, false);
                const std::size_t with_taps =
                    kv.format().dspark_tap_bytes > 0 ? pc::restore_point_bytes(kv.format(), R, true) : no_taps;
                if (o.bytes != no_taps && o.bytes != with_taps) {
                    return "Restore Point at " + std::to_string(R) + " has " + std::to_string(o.bytes) +
                           " B, expected " + std::to_string(no_taps) + " or " + std::to_string(with_taps);
                }
                const std::int64_t block_start = R / B * B;
                const auto ids = hold.tokens(i);
                const auto want_ids =
                    prompt.subspan(static_cast<std::size_t>(block_start), static_cast<std::size_t>(R - block_start));
                if (ids.size() != want_ids.size() || !std::equal(ids.begin(), ids.end(), want_ids.begin())) {
                    return "Restore Point at " + std::to_string(R) + " does not match the prompt";
                }
            } else {
                return "Hold holds an unknown object kind";
            }
        }
        if (static_cast<std::int64_t>(blocks.size()) != R / B) {
            return "Cache Blocks below " + std::to_string(R) + " not contiguous";
        }
        return {};
    }

    RestoreOutcome restore_hold(int session, Session& S, pc::Hold& hold, std::optional<std::int64_t> attach_position) {
        const auto objects = hold.objects();
        if (objects.empty()) {
            return {};
        }
        const std::int64_t R = objects.back().position;
        if (const std::string why = invalid_hold(hold, S.prompt, attach_position); !why.empty()) {
            return fall_back(why);
        }
        if (cfg.smart.strict_exactness && !ExactnessGuard::is_m_aligned(R, cfg.smart.prefill_m_align)) {
            return fall_back("Restore Point at " + std::to_string(R) + " off the prefill M alignment");
        }
        bool from_ssd = false;
        if (!fetch_missing(hold, from_ssd)) {
            return fall_back("an SSD Tier object below " + std::to_string(R) + " did not load");
        }
        for (const pc::ObjectRef& o : objects) {
            if (!o.host || o.host->size() != o.bytes) {
                return fall_back("an object below " + std::to_string(R) + " has no matching host payload");
            }
        }
        // Validate the point payload before the first device write, so a malformed Restore Point cannot leave the
        // Session's KV at R on a reported prefix miss.
        const std::optional<pc::CompactRestorePointView> decoded =
            pc::decode_restore_point(kv.format(), objects.back().host->span());
        if (!decoded || decoded->position != R) {
            return fall_back("Restore Point at " + std::to_string(R) + " does not decode");
        }
        const pc::CompactRestorePointView& point_view = *decoded;
        const std::int64_t n = std::min<std::int64_t>(engram::kHistory, R);
        if (static_cast<std::int64_t>(point_view.engram.tail_len) != n) {
            return fall_back("Restore Point at " + std::to_string(R) + " has an inconsistent Engram look-back");
        }
        for (std::int64_t i = 0; i < n; ++i) {
            if (point_view.engram.tail[static_cast<std::size_t>(i)] != S.prompt[static_cast<std::size_t>(R - n + i)]) {
                return fall_back("Restore Point at " + std::to_string(R) + " has an inconsistent Engram look-back");
            }
        }
        RestoreOutcome out;
        for (const pc::ObjectRef& o : objects) {
            if (o.kind == pc::ObjectKind::block) {
                if (!kv.restore_block(session, o.position, o.host->span())) {
                    return fall_back("Cache Block at " + std::to_string(o.position) + " did not restore");
                }
                ++out.blocks;
            }
        }
        engram::SessionHasherState eng{};
        if (!kv.restore_point(session, R, objects.back().host->span(), eng, S.taps)) {
            return fall_back("Restore Point at " + std::to_string(R) + " did not restore");
        }
        if (engram != nullptr) {
            engram->restore_session_state(session, eng);  // before the Session's next token step
        }
        out.restored_tokens = R;
        out.point = true;
        out.tier = from_ssd ? pc::Tier::ssd : pc::Tier::host;
        return out;
    }

    [[nodiscard]] engram::SessionHasherState engram_state(
        int session, std::int64_t R, std::span<const std::int32_t> tokens) const {
        if (engram != nullptr) {
            const engram::SessionHasherState st = engram->save_session_state(session);
            const std::int64_t n = std::min<std::int64_t>(engram::kHistory, R);
            bool matches = st.next_pos == R && static_cast<std::int64_t>(st.tail_len) == n;
            for (std::int64_t i = 0; matches && i < n; ++i) {
                matches = st.tail[static_cast<std::size_t>(i)] == tokens[static_cast<std::size_t>(R - n + i)];
            }
            if (matches) {
                return st;
            }
        }
        engram::SessionHasherState st{};
        st.next_pos = R;
        const std::int64_t n = std::min<std::int64_t>(engram::kHistory, R);
        st.tail_len = static_cast<std::uint8_t>(n);
        for (std::int64_t i = 0; i < n; ++i) {
            st.tail[static_cast<std::size_t>(i)] = tokens[static_cast<std::size_t>(R - n + i)];
        }
        return st;
    }

    // Captures the Cache Blocks of [0, upto) that neither the Store nor the Session's pending list holds.
    std::int32_t capture_blocks(int session, Session& S, const pc::Chain& c, std::int64_t upto) {
        const std::int32_t B = kv.format().block_tokens;
        const std::size_t bytes = pc::plan_canonical_block(kv.format(), 0, B, 1).total_bytes;
        std::int32_t n = 0;
        for (std::int32_t p = B; p <= upto; p += B) {
            const bool pending = std::any_of(S.pending.begin(), S.pending.end(), [&](const pc::NewObject& o) {
                return o.kind == pc::ObjectKind::block && o.position == p;
            });
            if (pending || store.object(pc::ObjectKind::block, c.at(p))) {
                continue;
            }
            std::optional<pc::Buffer> buf = store.allocate(bytes);
            if (!buf || !kv.capture_block(session, p, *buf)) {
                warn("prompt_cache_capture_failed", "Cache Block at " + std::to_string(p));
                break;
            }
            S.pending.push_back({.kind = pc::ObjectKind::block, .position = p, .payload = std::move(*buf)});
            ++n;
        }
        return n;
    }

    bool capture_point(int session, Session& S, std::span<const std::int32_t> tokens, std::int64_t R, pc::PointKind k) {
        const std::size_t bytes = pc::restore_point_bytes(kv.format(), R, S.taps != nullptr);
        std::optional<pc::Buffer> buf = store.allocate(bytes);
        if (!buf || !kv.capture_restore_point(session, R, engram_state(session, R, tokens), S.taps, *buf)) {
            warn("prompt_cache_capture_failed", "Restore Point at " + std::to_string(R));
            return false;
        }
        S.pending.push_back(
            {.kind = pc::ObjectKind::point, .position = static_cast<std::int32_t>(R), .payload = std::move(*buf)});
        S.pending_points.push_back({.position = static_cast<std::int32_t>(R), .kind = k, .turn = 0});
        S.captured.insert(R);
        return true;
    }

    void detect_break(int session, const Session& S, std::span<const std::int32_t> prompt, const std::string& ref) {
        if (!break_fn || ref.empty()) {
            return;
        }
        const std::optional<pc::EntryInfo> info = store.entry(ref);
        if (!info) {
            return;
        }
        (void)S;
        const auto& head = info->entry.tokens;
        const auto mm = std::mismatch(head.begin(), head.end(), prompt.begin(), prompt.end());
        const auto D = static_cast<std::int64_t>(mm.first - head.begin());
        const auto dropped = static_cast<std::int64_t>(head.size()) - D;
        if (D < static_cast<std::int64_t>(head.size()) && D < static_cast<std::int64_t>(prompt.size()) &&
            dropped > cfg.break_tokens) {
            break_fn(
                CacheBreakInfo{
                    .session = session,
                    .entry = ref,
                    .reference_tokens = static_cast<std::int64_t>(head.size()),
                    .divergence = D,
                    .dropped_tokens = dropped,
                });
        }
    }

    [[nodiscard]] std::int64_t align(std::int64_t R) const {
        if (!cfg.smart.strict_exactness) {
            return R;
        }
        return R / cfg.smart.prefill_m_align * cfg.smart.prefill_m_align;
    }
};

DevicePromptCache::DevicePromptCache(
    pc::Store& store, model::KvTransfer& kv, PrefillCoalescer& coalescer, DevicePromptCacheConfig cfg) :
    impl_(std::make_unique<Impl>(store, kv, coalescer, std::move(cfg))) {}

DevicePromptCache::~DevicePromptCache() = default;

void DevicePromptCache::set_ssd_tier(pc::SsdTier* ssd) { impl_->ssd = ssd; }
void DevicePromptCache::set_engram(engram::EngramStreamer* engram) { impl_->engram = engram; }
void DevicePromptCache::set_scheduler(MultiSessionScheduler* scheduler) { impl_->scheduler = scheduler; }

RestoreOutcome DevicePromptCache::lookup_and_restore(
    int session,
    std::span<const std::int32_t> prompt,
    std::span<const pc::Segment> segments,
    std::optional<std::string> entry) {
    Impl& m = *impl_;
    Impl::Session& S = m.sessions[session];
    S.prompt.assign(prompt.begin(), prompt.end());
    S.segments.assign(segments.begin(), segments.end());
    S.restored = 0;
    S.planned.clear();
    S.captured.clear();
    S.pending.clear();
    S.pending_points.clear();

    const std::string ref = entry ? *entry : S.last_entry;
    m.detect_break(session, S, prompt, ref);

    const pc::Chain c(m.store.ns(), prompt);
    pc::Match match = m.store.lookup(c);
    if (match.matched_tokens > match.cached_tokens && !ref.empty()) {
        if (const auto info = m.store.entry(ref)) {
            m.forks.record_divergence(c, match.matched_tokens, info->entry.kv_tokens);
        }
    }
    if (match.cached_tokens <= 0) {
        return {};
    }
    RestoreOutcome out = m.restore_hold(session, S, match.hold, std::nullopt);
    S.restored = out.restored_tokens;
    return out;
}

std::vector<std::int64_t> DevicePromptCache::plan_ced_full_from(int session, std::int64_t prompt_len) {
    Impl& m = *impl_;
    Impl::Session& S = m.sessions[session];
    prompt_len = std::min<std::int64_t>(prompt_len, static_cast<std::int64_t>(S.prompt.size()));
    const pc::Chain c(
        m.store.ns(), std::span<const std::int32_t>(S.prompt).first(static_cast<std::size_t>(prompt_len)));
    std::vector<std::pair<std::int64_t, pc::PointKind>> planned;
    const auto add = [&](std::int64_t R, pc::PointKind k) {
        R = m.align(R);
        if (R > S.restored && R <= prompt_len) {
            planned.emplace_back(R, k);
        }
    };
    for (const detail::PlannedPoint& p :
         plan_smart_points(S.segments, std::nullopt, prompt_len, S.restored, m.forks, c, m.cfg.smart)) {
        add(p.position, store_kind(p.kind));
    }
    add(prompt_len, pc::PointKind::prompt_end);
    std::sort(planned.begin(), planned.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    planned.erase(
        std::unique(planned.begin(), planned.end(), [](const auto& a, const auto& b) { return a.first == b.first; }),
        planned.end());
    S.planned = planned;
    std::vector<std::int64_t> out;
    out.reserve(planned.size());
    for (const auto& [R, k] : planned) {
        out.push_back(R);
    }
    return out;
}

bool DevicePromptCache::capture_due(int session) {
    Impl& m = *impl_;
    Impl::Session& S = m.sessions[session];
    const std::int64_t pos = m.kv.session_position(session);
    const auto it = std::find_if(S.planned.begin(), S.planned.end(), [&](const auto& p) { return p.first == pos; });
    if (it == S.planned.end() || S.captured.contains(pos) || pos > static_cast<std::int64_t>(S.prompt.size())) {
        return false;
    }
    const pc::Chain c(m.store.ns(), S.prompt);
    m.capture_blocks(session, S, c, pos);
    return m.capture_point(session, S, S.prompt, pos, it->second);
}

CaptureOutcome DevicePromptCache::capture_and_commit(
    int session,
    std::span<const std::int32_t> prompt,
    std::span<const std::int32_t> completion,
    std::span<const pc::Segment> segments,
    std::string id) {
    Impl& m = *impl_;
    Impl::Session& S = m.sessions[session];
    std::vector<std::int32_t> tokens(prompt.begin(), prompt.end());
    tokens.insert(tokens.end(), completion.begin(), completion.end());
    const std::int64_t kv_tokens =
        std::min<std::int64_t>(m.kv.session_position(session), static_cast<std::int64_t>(tokens.size()));
    CaptureOutcome out;
    if (kv_tokens < 1 || !m.store.stores(static_cast<std::int32_t>(prompt.size()))) {
        S.pending.clear();
        S.pending_points.clear();
        return out;
    }
    if (!segments.empty()) {
        S.segments.assign(segments.begin(), segments.end());
    }
    const pc::Chain c(m.store.ns(), tokens);
    m.capture_blocks(session, S, c, kv_tokens);
    if (!S.captured.contains(kv_tokens) && m.align(kv_tokens) == kv_tokens &&
        !m.store.object(pc::ObjectKind::point, c.at(static_cast<std::int32_t>(kv_tokens)))) {
        m.capture_point(
            session,
            S,
            tokens,
            kv_tokens,
            completion.empty() ? pc::PointKind::prompt_end : pc::PointKind::generation_end);
    }

    pc::Turn t;
    t.id = std::move(id);
    t.chain = &c;
    t.prompt_tokens =
        static_cast<std::int32_t>(std::min<std::int64_t>(static_cast<std::int64_t>(prompt.size()), kv_tokens));
    t.history_end = t.prompt_tokens;
    t.kv_tokens = static_cast<std::int32_t>(kv_tokens);
    t.segments = S.segments;
    for (std::size_t i = 0; i < S.pending.size(); ++i) {
        if (S.pending[i].position <= kv_tokens) {
            out.blocks += S.pending[i].kind == pc::ObjectKind::block ? 1 : 0;
            t.objects.push_back(std::move(S.pending[i]));
        }
    }
    for (const pc::PointRef& p : S.pending_points) {
        if (p.position <= kv_tokens) {
            t.points.push_back(p);
            out.points.push_back(p.position);
        }
    }
    S.pending.clear();
    S.pending_points.clear();
    std::sort(out.points.begin(), out.points.end());
    const pc::Committed r = m.store.commit(std::move(t));
    out.entry = r.id;
    out.committed = !r.id.empty();
    if (out.committed) {
        S.last_entry = r.id;
    }
    return out;
}

pc::Hold DevicePromptCache::publish_prefix(int session, std::span<const std::int32_t> prompt, std::int64_t boundary) {
    Impl& m = *impl_;
    Impl::Session& S = m.sessions[session];
    if (boundary < 1 || boundary > static_cast<std::int64_t>(prompt.size()) ||
        m.kv.session_position(session) != boundary) {
        return {};
    }
    const auto prefix = prompt.first(static_cast<std::size_t>(boundary));
    const pc::Chain c(m.store.ns(), prefix);
    std::vector<pc::NewObject> objects;
    const std::int32_t B = m.kv.format().block_tokens;
    const std::size_t block_bytes = pc::plan_canonical_block(m.kv.format(), 0, B, 1).total_bytes;
    for (std::int32_t p = B; p <= boundary; p += B) {
        if (has_host(m.store, pc::ObjectKind::block, c.at(p))) {
            continue;
        }
        std::optional<pc::Buffer> buf = m.store.allocate(block_bytes);
        if (!buf || !m.kv.capture_block(session, p, *buf)) {
            return {};
        }
        objects.push_back({.kind = pc::ObjectKind::block, .position = p, .payload = std::move(*buf)});
    }
    const auto R = static_cast<std::int32_t>(boundary);
    if (!has_host(m.store, pc::ObjectKind::point, c.at(R))) {
        std::optional<pc::Buffer> buf = m.store.allocate(pc::restore_point_bytes(m.kv.format(), R, S.taps != nullptr));
        if (!buf || !m.kv.capture_restore_point(session, R, m.engram_state(session, R, prefix), S.taps, *buf)) {
            return {};
        }
        objects.push_back({.kind = pc::ObjectKind::point, .position = R, .payload = std::move(*buf)});
    }
    return m.store.publish_pinned(c, R, std::move(objects));
}

RestoreOutcome DevicePromptCache::attach_follower(
    int session,
    const CoalesceAttach& attach,
    std::span<const std::int32_t> prompt,
    std::span<const pc::Segment> segments) {
    Impl& m = *impl_;
    if ((attach.state != AttachState::ready && attach.state != AttachState::promoted_to_leader) || !attach.hold) {
        return {};
    }
    Impl::Session& S = m.sessions[session];
    S.prompt.assign(prompt.begin(), prompt.end());
    S.segments.assign(segments.begin(), segments.end());
    S.restored = 0;
    S.planned.clear();
    S.captured.clear();
    S.pending.clear();
    S.pending_points.clear();
    const std::int64_t B = m.kv.format().block_tokens;
    const std::int64_t R = attach.attach_position;
    if (R < B || R % B != 0 || R > static_cast<std::int64_t>(prompt.size())) {
        const RestoreOutcome out =
            m.fall_back("attach position " + std::to_string(R) + " is not a block boundary within the prompt");
        return out;
    }
    RestoreOutcome out = m.restore_hold(session, S, *attach.hold, R);
    S.restored = out.restored_tokens;
    return out;
}

bool DevicePromptCache::check_render(
    std::string_view entry, std::int64_t history_end, std::span<const std::int32_t> render) {
    Impl& m = *impl_;
    const std::optional<pc::EntryInfo> info = m.store.entry(entry);
    if (!info) {
        return false;
    }
    const std::vector<std::int64_t> starts{0, static_cast<std::int64_t>(render.size())};
    const detail::RenderFacts facts = detail::compare_render(info->entry.tokens, history_end, render, starts);
    if (!facts.match && m.render_fn) {
        m.render_fn(RenderMismatchInfo{.entry = std::string(entry), .history_end = history_end, .divergence = facts.D});
    }
    return facts.match;
}

pc::Stats DevicePromptCache::store_stats() const { return impl_->store.stats(); }

std::optional<pc::SsdStats> DevicePromptCache::ssd_stats() const {
    if (impl_->ssd == nullptr) {
        return std::nullopt;
    }
    return impl_->ssd->stats();
}

std::vector<pc::EntryInfo> DevicePromptCache::entries() const { return impl_->store.entries(); }
std::optional<pc::EntryInfo> DevicePromptCache::entry(std::string_view id) const { return impl_->store.entry(id); }
CoalesceStats DevicePromptCache::coalescer_stats() const { return impl_->coalescer.stats(); }
std::int64_t DevicePromptCache::fallbacks() const { return impl_->fallbacks; }

void DevicePromptCache::on_cache_break(std::function<void(const CacheBreakInfo&)> fn) {
    impl_->break_fn = std::move(fn);
}
void DevicePromptCache::on_render_mismatch(std::function<void(const RenderMismatchInfo&)> fn) {
    impl_->render_fn = std::move(fn);
}

void DevicePromptCache::bind_dspark_taps(int session, Tensor* taps) { impl_->sessions[session].taps = taps; }

Tensor* DevicePromptCache::dspark_taps(int session) const {
    const auto it = impl_->sessions.find(session);
    return it == impl_->sessions.end() ? nullptr : it->second.taps;
}

void DevicePromptCache::reset_session(int session) {
    Impl::Session& S = impl_->sessions[session];
    const std::string last = S.last_entry;
    S = Impl::Session{};
    S.last_entry = last;
}

std::int32_t DevicePromptCache::active_decoders() const {
    return impl_->scheduler != nullptr ? impl_->scheduler->active_decoder_count() : 0;
}

void DevicePromptCache::set_ragged_step_hook(DraftLengthFn fn) {
    if (impl_->scheduler != nullptr) {
        impl_->scheduler->set_ragged_draft_hook(std::move(fn));
    }
}

}  // namespace amiom::engine
