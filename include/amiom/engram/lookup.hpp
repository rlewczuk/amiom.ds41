// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <sched.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <variant>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/dense/step.hpp"
#include "amiom/engram/policy.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/perf/breakdown.hpp"

namespace amiom::engram {

struct Config {
    int decode_readers = 4;  // persistent threads for decode steps
    int batch_readers = 16;  // threads for prefill chunks and score windows
    std::vector<int> cpus;   // reader threads' CPUs
    perf::Breakdown* breakdown = nullptr;
};

struct Timings {  // the last step
    double hash_ms = 0;
    std::vector<double> read_ms;       // by Engram layer index: reads issued -> rows dequantized
    std::vector<double> wait_ms;       // by Engram layer index: time wait() waited for those rows
    size_t rows = 0, unique_rows = 0;  // row reads requested, and distinct rows actually read
};

inline constexpr int kChunkRows = 2048;

// One sequence's n-gram hashing through the policy, with its last history() ids kept across steps.
class Hasher {
public:
    explicit Hasher(const HashPolicy&);

    void hash(const dense::Step&, std::span<std::uint32_t> ids);
    std::vector<std::uint32_t> hash(const dense::Step&);

    void reset();
    void seed(std::int64_t R, std::span<const std::int32_t> tail);
    std::int64_t next_position() const { return next_pos_; }

private:
    friend class SessionHashers;

    void check(std::int64_t start_pos, std::span<const std::int32_t> tokens) const;
    void run(std::int64_t start_pos, std::span<const std::int32_t> tokens, std::span<std::uint32_t> ids);

    const HashPolicy* policy_;
    std::size_t token_ids_;
    std::vector<std::int32_t> recent_;
    std::size_t filled_ = 0;
    std::int64_t next_pos_ = 0;
};

inline constexpr int kSessions = 32;

// One Hasher per Session over the same policy, for steps whose rows belong to several Sessions.
class SessionHashers {
public:
    explicit SessionHashers(const HashPolicy&);

    void hash(const dense::Step&, std::span<std::uint32_t> ids);
    std::vector<std::uint32_t> hash(const dense::Step&);
    void reset(int session);
    void seed(int session, std::int64_t R, std::span<const std::int32_t> tail);

private:
    std::vector<Hasher> hashers_;
    std::size_t token_ids_;
};

// Which reader pool reads a job: the persistent decode readers or the batch readers.
enum class Path : std::uint8_t { Decode, Batch };

// Row reads from the Engram table shards (embedded or external --engram-file): one pread of
// row_bytes per distinct row id, with POSIX_FADV_WILLNEED hints, on two persistent pools.
class RowReader {
public:
    // Raw rows (table row_bytes per id) or dequantized ones (kRowValues BFloat16 per id), in the ids' order.
    using Sink = std::variant<std::span<std::byte>, std::span<BFloat16>>;
    static constexpr int kSlots = 2;

    RowReader(const GgufSet&, const Config&);
    ~RowReader();
    RowReader(const RowReader&) = delete;
    RowReader& operator=(const RowReader&) = delete;

    std::size_t issue(int slot, int layer, std::span<const std::uint32_t> ids, Path, Sink sink);
    std::size_t wait(int slot);
    std::int64_t finished_ns(int slot) const;
    std::int64_t issued_ns(int slot) const;

    void reserve(std::size_t ids);
    std::size_t read(int layer, std::span<const std::uint32_t> ids, Path, std::span<std::byte> out);
    std::vector<cpu_set_t> masks() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

namespace detail {
struct LookupAccess;  // src/engram/testing_lookup.hpp
}  // namespace detail

// The CPU half of Engram, per Session (SessionHashers): begin hashes a step and issues every Engram layer's reads,
// wait(layer) returns that layer's dequantized rows. Borrows the GgufSet and the policy, which must outlive it.
class Lookup {
public:
    Lookup(const GgufSet&, const HashPolicy&, const Config&);
    ~Lookup();
    Lookup(const Lookup&) = delete;
    Lookup& operator=(const Lookup&) = delete;

    void begin(const dense::Step&);
    std::span<const BFloat16> wait(int layer);
    const Timings& timings() const;
    void reset(int session);
    void seed(int session, std::int64_t R, std::span<const std::int32_t> tail);
    void reserve(std::size_t rows);

private:
    friend struct detail::LookupAccess;
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace amiom::engram
