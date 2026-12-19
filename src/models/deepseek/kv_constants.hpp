// SPDX-License-Identifier: Apache-2.0

// Pure-host KV ring and Format 1 row byte constants (severed from device kv_io.hpp).

#pragma once

#include <cstddef>
#include <cstdint>

namespace amiom::models::deepseek {

namespace kv_ring {

struct KvRingSel {
    static constexpr std::uint32_t own = 0;
    static constexpr std::uint32_t chunk = 1;
};

}  // namespace kv_ring

using kv_ring::KvRingSel;

namespace kv_io {

inline constexpr std::int32_t kRingPositions = 127;
inline constexpr std::size_t kKvRowBytes = 1024;
inline constexpr std::size_t kKeyRowBytes = 256;
inline constexpr std::size_t kStateBytes = 4096;

}  // namespace kv_io

}  // namespace amiom::models::deepseek
