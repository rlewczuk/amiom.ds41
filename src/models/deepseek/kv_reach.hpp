// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

namespace amiom::models::deepseek {

class KvReach {
public:
    KvReach(std::int32_t sessions, std::int64_t ring_slots, std::int64_t lag);

    void reset(std::int32_t s);
    void restored(std::int32_t s, std::int64_t R, bool with_point);
    void fed(std::int32_t s, std::int64_t rows, bool skipped);

    std::int64_t position(std::int32_t s) const;
    std::int64_t point_reach(std::int32_t s) const;
    std::uint32_t source(std::int32_t s, std::int64_t R) const;

private:
    enum class Ring : std::uint8_t { none, own, chunk };
    struct Set {
        std::int64_t p = 0;
        std::int64_t lo = 0;
        bool owns_chunk = false;
        std::int64_t lo_c = 0, e_c = 0;
    };
    Set& set(std::int32_t s);
    const Set& set(std::int32_t s) const;
    Ring ring(std::int32_t s, std::int64_t R) const;
    void check(std::int32_t s, std::int64_t R) const;

    std::vector<Set> sets_;
    std::int64_t ring_slots_, lag_;
};

}  // namespace amiom::models::deepseek
