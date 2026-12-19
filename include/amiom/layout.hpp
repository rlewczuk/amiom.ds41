// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace amiom {

enum class StorageLayout : std::uint8_t {
    RowMajor,
    OpaquePacked,
};

[[nodiscard]] constexpr std::string_view layout_name(StorageLayout layout) {
    switch (layout) {
        case StorageLayout::RowMajor: return "RowMajor";
        case StorageLayout::OpaquePacked: return "OpaquePacked";
    }
    throw std::invalid_argument("Invalid amiom::StorageLayout value");
}

}  // namespace amiom
