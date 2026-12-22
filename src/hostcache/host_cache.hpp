// SPDX-License-Identifier: Apache-2.0

// Internal types and bit layout for HostCache.

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "amiom/hostcache/host_cache.hpp"

namespace amiom::hostcache::detail {

inline constexpr std::uint64_t kSlotPage = 4096;
inline constexpr std::uint32_t kNone = ~0U;

using Offset = std::uint64_t;
using Size = std::uint32_t;
using SlotIndex = std::uint32_t;
using Heat = float;
using ClassIndex = std::uint8_t;
using ExpertBits = std::uint8_t;
using SlotBits = std::uint16_t;
using StateByte = HostCache::State;
using ExpertIndex = std::uint32_t;
using TicketT = reader::Ticket;
using PrefetchId = std::uint32_t;
using AccessStep = std::uint64_t;

// Per-slot bits (Step Thread).
inline constexpr SlotBits kPinned = 1;
inline constexpr SlotBits kComputed = 2;
inline constexpr SlotBits kNeedsRead = 4;
inline constexpr SlotBits kNoRead = 8;
inline constexpr SlotBits kCancelled = 16;
inline constexpr SlotBits kSubmitted = 32;
inline constexpr SlotBits kNamedSlot = 64;
inline constexpr SlotBits kFill = 128;
inline constexpr SlotBits kDemotion = 256;

// Per-expert bits: duplicate (1), tail (2), kHasAccess (4), plus scratch bits cleared outside check/end_waves.
inline constexpr ExpertBits kExpertFlags = HostCache::duplicate | HostCache::tail;
inline constexpr ExpertBits kHasAccess = 4;
inline constexpr ExpertBits kExpertPersist = kExpertFlags | kHasAccess;
inline constexpr ExpertBits kNamed = 8;
inline constexpr ExpertBits kTailSet = 16;
inline constexpr ExpertBits kTailClear = 32;
inline constexpr ExpertBits kEvicted = 64;

enum Outcome : std::uint8_t { pending, done, failed, cancelled };

using Claim = std::uint8_t;
inline constexpr Claim kOwner = 3;
inline constexpr Claim kOwnFill = 1;
inline constexpr Claim kOwnDemand = 2;
inline constexpr Claim kOwnCancelled = 3;
inline constexpr Claim kSub = 4;
inline constexpr Claim kRaiseReq = 8;
inline constexpr Claim kCancelReq = 16;
inline constexpr Claim kRefused = 32;

enum class Kind : std::uint8_t { demand, load, wave, fill, fill_demand };

inline bool is_fill(Kind k) noexcept { return k == Kind::fill || k == Kind::fill_demand; }

struct Completion {
    SlotIndex slot;
    ExpertIndex expert;
    Kind kind;
    reader::ReadResult result;
    std::string refused{};
};

struct Fifo {
    SlotIndex head = kNone;
    SlotIndex tail = kNone;
};

struct Shared {
    explicit Shared(std::size_t slots) :
        landed(std::make_unique<std::atomic<bool>[]>(slots)),
        outcome(std::make_unique<std::atomic<std::uint8_t>[]>(slots)),
        claim(std::make_unique<std::atomic<Claim>[]>(slots)) {}

    std::unique_ptr<std::atomic<bool>[]> landed;
    std::unique_ptr<std::atomic<std::uint8_t>[]> outcome;
    std::unique_ptr<std::atomic<Claim>[]> claim;
    std::mutex m;
    std::condition_variable cv;
    std::vector<Completion> completions;
    std::uint32_t in_flight = 0;
    std::uint32_t stream_in_flight = 0;  // submitted stream_read wave reads (never in in_flight)
    std::uint32_t fill_finished = 0;
    std::uint32_t fill_done = 0;
    std::uint32_t fill_own = 0;
    std::uint64_t fill_bytes = 0;
    bool fill_go = false;
    bool fill_stop = false;
    bool fill_returned = false;

    void complete(SlotIndex s, ExpertIndex e, Kind kind, const reader::ReadResult& r, bool stream = false) {
        const auto o = r.status == reader::ReadResult::Status::done     ? Outcome::done
                       : r.status == reader::ReadResult::Status::failed ? Outcome::failed
                                                                        : Outcome::cancelled;
        outcome[s].store(o, std::memory_order_relaxed);
        landed[s].store(true, std::memory_order_release);
        const std::lock_guard lock(m);
        // Stream slots are unmapped; a failed stream read must not queue a stale wave completion that could
        // later free a reused slot mapped to the same expert.
        if (kind == Kind::load || is_fill(kind) || (o != Outcome::done && !stream)) {
            completions.push_back({s, e, kind, r});
        }
        if (is_fill(kind)) {
            ++fill_finished;
            fill_done += o == Outcome::done ? 1U : 0U;
            fill_bytes += o == Outcome::done ? r.bytes : 0U;
            fill_own -= kind == Kind::fill ? 1U : 0U;
        }
        if (stream) {
            --stream_in_flight;
            cv.notify_all();
        } else if (kind != Kind::wave) {
            --in_flight;
            cv.notify_all();
        }
    }

    void settle_refused(SlotIndex s, ExpertIndex e, Kind kind, std::string why) {
        outcome[s].store(Outcome::failed, std::memory_order_relaxed);
        landed[s].store(true, std::memory_order_release);
        const std::lock_guard lock(m);
        completions.push_back({s, e, kind, {0, reader::ReadResult::Status::failed, 0, 0.0, 0.0}, std::move(why)});
        ++fill_finished;
        cv.notify_all();
    }

    void settle_unsubmitted(SlotIndex s, ExpertIndex e) {
        outcome[s].store(Outcome::cancelled, std::memory_order_relaxed);
        landed[s].store(true, std::memory_order_release);
        const std::lock_guard lock(m);
        completions.push_back({s, e, Kind::load, {0, reader::ReadResult::Status::cancelled, 0, 0.0, 0.0}});
        ++fill_finished;
        cv.notify_all();
    }
};

}  // namespace amiom::hostcache::detail
