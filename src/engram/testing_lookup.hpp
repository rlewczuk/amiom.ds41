// SPDX-License-Identifier: Apache-2.0

// Test-only views of a Lookup: when the last begin issued each layer's reads and on which
// pool, and the CPU mask each reader thread had after pinning.

#pragma once

#include <sched.h>

#include <array>
#include <chrono>
#include <vector>

#include "amiom/engram/lookup.hpp"

namespace amiom::engram {

namespace detail {
struct LookupAccess {
    // cppcheck-suppress returnByReference
    static std::array<std::chrono::steady_clock::time_point, RowReader::kSlots> issued(const Lookup&);
    static std::vector<cpu_set_t> reader_masks(const Lookup&);
    static Path last_path(const Lookup&);
};
}  // namespace detail

namespace testing {
inline std::array<std::chrono::steady_clock::time_point, RowReader::kSlots> issued(const Lookup& l) {
    return detail::LookupAccess::issued(l);
}
inline std::vector<cpu_set_t> reader_masks(const Lookup& l) { return detail::LookupAccess::reader_masks(l); }
inline Path last_path(const Lookup& l) { return detail::LookupAccess::last_path(l); }
}  // namespace testing

}  // namespace amiom::engram
