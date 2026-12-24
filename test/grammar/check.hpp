// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "amiom/grammar/grammar.hpp"

namespace amiom::test::grammar {

inline std::vector<std::uint64_t> mask_of(const amiom::grammar::Matcher& m, const amiom::grammar::Vocabulary& v) {
    std::vector<std::uint64_t> bits(v.words());
    m.mask(bits);
    return bits;
}

// The mask by brute force: accept(id) on a copy of the Matcher, for every id.
inline std::vector<std::uint64_t> brute_mask(const amiom::grammar::Matcher& m, const amiom::grammar::Vocabulary& v) {
    std::vector<std::uint64_t> bits(v.words(), 0);
    for (std::size_t id = 0; id < v.size(); ++id) {
        amiom::grammar::Matcher copy = m;
        if (copy.accept(static_cast<std::int32_t>(id))) {
            bits[id / 64] |= std::uint64_t{1} << (id % 64);
        }
    }
    return bits;
}

inline bool has(const std::vector<std::uint64_t>& bits, std::int32_t id) {
    if (id < 0) {
        return false;
    }
    const auto u = static_cast<std::size_t>(id);
    return (bits[u / 64] >> (u % 64)) & 1;
}

inline std::size_t count(const std::vector<std::uint64_t>& bits) {
    std::size_t n = 0;
    for (const std::uint64_t w : bits) {
        n += static_cast<std::size_t>(__builtin_popcountll(w));
    }
    return n;
}

}  // namespace amiom::test::grammar
