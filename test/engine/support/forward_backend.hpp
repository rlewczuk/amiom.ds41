// SPDX-License-Identifier: Apache-2.0

// A Backend that forwards every virtual to another one (a device backend in the in-process engine tests), so a test
// subclass can watch the engine's calls, e.g. read a Session's state as each point is saved or right after a restore.
// Model-free; the hooks run on the Step Thread, between steps, as the wrapped calls do.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "amiom/engine/backend.hpp"
#include "amiom/perf/breakdown.hpp"

namespace amiom::test::engine {

class ForwardBackend : public amiom::engine::Backend {
public:
    explicit ForwardBackend(amiom::engine::Backend& inner) : inner_(inner) {}

    using Backend::prefill;
    using Backend::reset;
    using Backend::sample;
    using Backend::window;

    amiom::engine::ModelInfo info() const override { return inner_.info(); }
    const amiom::engine::Codec& codec() const override { return inner_.codec(); }
    void load_initial_experts(bool wait) override { inner_.load_initial_experts(wait); }
    void reset(std::int32_t session) override { inner_.reset(session); }
    std::int64_t position(std::int32_t session) const override { return inner_.position(session); }
    void prefill(std::int32_t session, std::span<const std::int32_t> ids, std::size_t full_from) override {
        inner_.prefill(session, ids, full_from);
    }
    void end_prompt(std::int32_t session, bool completed, std::int64_t prompt_tokens) override {
        inner_.end_prompt(session, completed, prompt_tokens);
    }
    void window(std::span<const amiom::engine::Part> parts) override { inner_.window(parts); }
    void sample(std::span<const amiom::engine::SampleRow> rows, std::span<std::int32_t> out) override {
        inner_.sample(rows, out);
    }
    amiom::engine::Counters counters() const override { return inner_.counters(); }
    amiom::engine::Picks session_picks(std::int32_t session) const override { return inner_.session_picks(session); }
    bool save_profile() override { return inner_.save_profile(); }
    amiom::perf::Totals breakdown() const override { return inner_.breakdown(); }
    std::vector<amiom::perf::SegmentTimes> take_segments() override { return inner_.take_segments(); }
    amiom::reader::Reader* reader() override { return inner_.reader(); }

    const amiom::models::deepseek::Format1Policy* kv_policy() const override { return inner_.kv_policy(); }
    std::int64_t point_reach(std::int32_t s) const override { return inner_.point_reach(s); }
    void read_rows(std::int32_t s, std::int64_t first, std::int64_t end, std::span<std::byte> out) override {
        inner_.read_rows(s, first, end, out);
    }
    void write_rows(std::int32_t s, std::int64_t first, std::int64_t end, std::span<const std::byte> in) override {
        inner_.write_rows(s, first, end, in);
    }
    void read_point(std::int32_t s, std::int64_t R, std::span<std::byte> out) override { inner_.read_point(s, R, out); }
    void restore(
        std::int32_t s, std::int64_t R, std::span<const std::int32_t> tail, std::span<const std::byte> point) override {
        inner_.restore(s, R, tail, point);
    }

    amiom::engine::Backend& inner() { return inner_; }

private:
    amiom::engine::Backend& inner_;
};

}  // namespace amiom::test::engine
