// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "amiom/engram/lookup.hpp"
#include "engram/gguf_tables.hpp"
#include "engram/testing_lookup.hpp"

namespace amiom::engram {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

}  // namespace

struct Lookup::State {
    const HashPolicy& policy;
    std::vector<int> layer_ids_of;
    std::size_t columns, token_values;
    SessionHashers hashers;
    RowReader reader;
    std::vector<std::uint32_t> ids;
    std::vector<std::vector<std::uint32_t>> layer_ids;
    std::vector<std::vector<BFloat16>> out;
    std::vector<char> in_flight;
    std::vector<std::string> error;
    std::array<Clock::time_point, RowReader::kSlots> issued{};
    std::size_t rows = 0;
    bool begun = false;
    Path path = Path::Decode;
    Timings timings{};

    State(const GgufSet& src, const HashPolicy& p, const Config& config) :
        policy(p),
        layer_ids_of(checked_layers(src, p)),
        columns(static_cast<std::size_t>(p.columns())),
        token_values(static_cast<std::size_t>(kTokenValues)),
        hashers(p),
        reader(src, config),
        layer_ids(layer_ids_of.size()),
        out(layer_ids_of.size()),
        in_flight(layer_ids_of.size(), 0),
        error(layer_ids_of.size()) {
        timings.read_ms.assign(layer_ids_of.size(), 0.0);
        timings.wait_ms.assign(layer_ids_of.size(), 0.0);
        reader.reserve(std::size_t{kChunkRows} * columns);
        reserve(kChunkRows);
    }

    static std::vector<int> checked_layers(const GgufSet& set, const HashPolicy& p) {
        const auto tables = detail::gguf_engram_tables(set);
        if (p.layers() != static_cast<int>(tables.size()) || p.layers() > RowReader::kSlots) {
            throw std::invalid_argument(
                "Lookup: the Engram policy has " + std::to_string(p.layers()) + " layers, the GgufSet " +
                std::to_string(tables.size()) + " (at most " + std::to_string(RowReader::kSlots) + ")");
        }
        std::vector<int> layers;
        layers.reserve(tables.size());
        for (std::size_t t = 0; t < tables.size(); ++t) {
            if (p.tables().tables[t].layer != tables[t].layer) {
                throw std::invalid_argument(
                    "Lookup: the Engram policy table " + std::to_string(t) + " is layer " +
                    std::to_string(p.tables().tables[t].layer) + ", the GgufSet has layer " +
                    std::to_string(tables[t].layer));
            }
            layers.push_back(tables[t].layer);
        }
        return layers;
    }

    std::size_t n_layers() const { return layer_ids_of.size(); }

    void reserve(std::size_t n) {
        if (ids.size() >= n * n_layers() * columns) {
            return;
        }
        ids.resize(n * n_layers() * columns);
        for (std::size_t t = 0; t < n_layers(); ++t) {
            layer_ids[t].resize(n * columns);
            out[t].resize(n * token_values);
        }
    }

    std::size_t index(int layer) const {
        for (std::size_t t = 0; t < n_layers(); ++t) {
            if (layer_ids_of[t] == layer) {
                return t;
            }
        }
        throw std::out_of_range("Lookup::wait: layer " + std::to_string(layer) + " has no Engram table");
    }
};

Lookup::Lookup(const GgufSet& set, const HashPolicy& policy, const Config& config) :
    state_(std::make_unique<State>(set, policy, config)) {}

Lookup::~Lookup() {
    for (std::size_t t = 0; t < state_->n_layers(); ++t) {
        if (state_->in_flight[t] != 0) {
            try {
                state_->reader.wait(static_cast<int>(t));
            } catch (...) {  // NOLINT(bugprone-empty-catch): the step's errors are no longer anyone's
            }
        }
    }
}

void Lookup::begin(const dense::Step& step) {
    State& s = *state_;
    const std::size_t layers = s.n_layers();
    for (std::size_t t = 0; t < layers; ++t) {
        if (s.in_flight[t] != 0) {
            s.in_flight[t] = 0;
            try {
                s.reader.wait(static_cast<int>(t));
            } catch (...) {  // NOLINT(bugprone-empty-catch): one bad step does not poison the next
            }
        }
        s.error[t].clear();
    }
    s.begun = false;
    const std::size_t n = step.tokens.size();
    s.reserve(n);

    const auto t0 = Clock::now();
    s.hashers.hash(step, std::span(s.ids).first(n * layers * s.columns));
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t t = 0; t < layers; ++t) {
            std::copy_n(
                s.ids.begin() + static_cast<std::ptrdiff_t>((r * layers + t) * s.columns),
                s.columns,
                s.layer_ids[t].begin() + static_cast<std::ptrdiff_t>(r * s.columns));
        }
    }
    std::fill(s.timings.read_ms.begin(), s.timings.read_ms.end(), 0.0);
    std::fill(s.timings.wait_ms.begin(), s.timings.wait_ms.end(), 0.0);
    s.timings.unique_rows = 0;
    s.timings.hash_ms = ms_since(t0);
    s.timings.rows = n * layers * s.columns;
    s.rows = n;

    const Path path = n == 1 && step.mode == dense::Mode::Decode ? Path::Decode : Path::Batch;
    s.path = path;
    for (std::size_t t = 0; t < layers; ++t) {
        const int slot = static_cast<int>(t);
        s.timings.unique_rows += s.reader.issue(
            slot,
            s.layer_ids_of[t],
            std::span(s.layer_ids[t]).first(n * s.columns),
            path,
            std::span(s.out[t]).first(n * s.token_values));
        s.issued[t] = Clock::time_point(
            std::chrono::duration_cast<Clock::duration>(std::chrono::nanoseconds(s.reader.issued_ns(slot))));
        s.in_flight[t] = 1;
    }
    s.begun = true;
}

std::span<const BFloat16> Lookup::wait(int layer) {
    State& s = *state_;
    const std::size_t t = s.index(layer);
    const int slot = static_cast<int>(t);
    if (!s.begun) {
        throw std::logic_error("Lookup::wait: no step begun");
    }
    if (s.in_flight[t] != 0) {
        s.in_flight[t] = 0;
        const auto t0 = Clock::now();
        try {
            s.reader.wait(slot);
        } catch (const std::runtime_error& e) {
            s.error[t] = e.what();
        }
        s.timings.wait_ms[t] = ms_since(t0);
        s.timings.read_ms[t] = static_cast<double>(s.reader.finished_ns(slot) - s.reader.issued_ns(slot)) / 1e6;
    }
    if (!s.error[t].empty()) {
        throw std::runtime_error(s.error[t]);
    }
    return std::span<const BFloat16>(s.out[t]).first(s.rows * s.token_values);
}

const Timings& Lookup::timings() const { return state_->timings; }

void Lookup::reset(int session) { state_->hashers.reset(session); }

void Lookup::seed(int session, std::int64_t R, std::span<const std::int32_t> tail) {
    state_->hashers.seed(session, R, tail);
}

void Lookup::reserve(std::size_t rows) { state_->reserve(rows); }

std::array<std::chrono::steady_clock::time_point, RowReader::kSlots> detail::LookupAccess::issued(const Lookup& l) {
    return l.state_->issued;
}

std::vector<cpu_set_t> detail::LookupAccess::reader_masks(const Lookup& l) { return l.state_->reader.masks(); }

Path detail::LookupAccess::last_path(const Lookup& l) { return l.state_->path; }

}  // namespace amiom::engram
