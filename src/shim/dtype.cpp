// SPDX-License-Identifier: Apache-2.0

#include "amiom/dtype.hpp"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>

namespace amiom {

namespace {

constexpr std::size_t kNumDataTypes = 34;

constexpr std::array<DataType, kNumDataTypes> kAllDTypes{{
    DataType::F32,   DataType::F16,    DataType::BF16,    DataType::F8_E4M3, DataType::F8_E5M2, DataType::I8,
    DataType::U8,    DataType::I16,    DataType::U16,     DataType::I32,     DataType::U32,     DataType::BOOL,
    DataType::Q4_0,  DataType::Q4_1,   DataType::Q5_0,    DataType::Q5_1,    DataType::Q8_0,    DataType::Q8_1,
    DataType::Q2_K,  DataType::Q3_K,   DataType::Q4_K,    DataType::Q5_K,    DataType::Q6_K,    DataType::Q8_K,
    DataType::IQ1_S, DataType::IQ1_M,  DataType::IQ2_XXS, DataType::IQ2_XS,  DataType::IQ2_S,   DataType::IQ3_XXS,
    DataType::IQ3_S, DataType::IQ4_NL, DataType::IQ4_XS,  DataType::MXFP4,
}};

constexpr std::array<DTypeInfo, kNumDataTypes> kDTypeTable{{
    // RDNA4 native scalar types (12)
    {"F32", 1, 4, 4, false, true},
    {"F16", 1, 2, 2, false, true},
    {"BF16", 1, 2, 2, false, true},
    {"F8_E4M3", 1, 1, 1, false, true},
    {"F8_E5M2", 1, 1, 1, false, true},
    {"I8", 1, 1, 1, false, false},
    {"U8", 1, 1, 1, false, false},
    {"I16", 1, 2, 2, false, false},
    {"U16", 1, 2, 2, false, false},
    {"I32", 1, 4, 4, false, false},
    {"U32", 1, 4, 4, false, false},
    {"BOOL", 1, 1, 1, false, false},

    // GGML/GGUF block-quantized types (22)
    {"Q4_0", 32, 18, 2, true, false},
    {"Q4_1", 32, 20, 2, true, false},
    {"Q5_0", 32, 22, 2, true, false},
    {"Q5_1", 32, 24, 2, true, false},
    {"Q8_0", 32, 34, 2, true, false},
    {"Q8_1", 32, 36, 2, true, false},
    {"Q2_K", 256, 84, 2, true, false},
    {"Q3_K", 256, 110, 2, true, false},
    {"Q4_K", 256, 144, 2, true, false},
    {"Q5_K", 256, 176, 2, true, false},
    {"Q6_K", 256, 210, 2, true, false},
    {"Q8_K", 256, 292, 4, true, false},
    {"IQ1_S", 256, 50, 2, true, false},
    {"IQ1_M", 256, 56, 1, true, false},
    {"IQ2_XXS", 256, 66, 2, true, false},
    {"IQ2_XS", 256, 74, 2, true, false},
    {"IQ2_S", 256, 82, 2, true, false},
    {"IQ3_XXS", 256, 98, 2, true, false},
    {"IQ3_S", 256, 110, 2, true, false},
    {"IQ4_NL", 32, 18, 2, true, false},
    {"IQ4_XS", 256, 136, 2, true, false},
    {"MXFP4", 32, 17, 1, true, false},
}};

static_assert(static_cast<std::size_t>(DataType::MXFP4) + 1 == kNumDataTypes);

}  // namespace

const DTypeInfo& dtype_info(DataType dt) {
    const auto idx = static_cast<std::size_t>(dt);
    if (idx >= kDTypeTable.size()) {
        throw std::invalid_argument("Invalid amiom::DataType value: " + std::to_string(idx));
    }
    return kDTypeTable[idx];
}

std::string_view dtype_name(DataType dt) { return dtype_info(dt).name; }

std::optional<DataType> dtype_from_name(std::string_view name) noexcept {
    for (std::size_t i = 0; i < kDTypeTable.size(); ++i) {
        if (kDTypeTable[i].name == name) {
            return kAllDTypes[i];
        }
    }
    return std::nullopt;
}

std::span<const DataType> all_dtypes() noexcept { return kAllDTypes; }

std::size_t byte_size(DataType dt, const Shape& shape) {
    const DTypeInfo& info = dtype_info(dt);
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();

    if (info.block_elements > 1) {
        if (shape.rank() == 0) {
            throw std::invalid_argument("Block-quantized dtype " + std::string(info.name) + " requires rank >= 1");
        }
        const std::size_t inner = shape.dims().back();
        if (inner % info.block_elements != 0) {
            throw std::invalid_argument(
                "Innermost dimension " + std::to_string(inner) + " of shape " + shape.to_string() +
                " is not divisible by block size " + std::to_string(info.block_elements) + " for dtype " +
                std::string(info.name));
        }
        const std::size_t blocks = shape.numel() / info.block_elements;
        if (blocks > kMax / info.block_bytes) {
            throw std::overflow_error(
                "byte_size overflow for dtype " + std::string(info.name) + " and shape " + shape.to_string());
        }
        return blocks * info.block_bytes;
    }

    const std::size_t numel = shape.numel();
    if (numel > kMax / info.block_bytes) {
        throw std::overflow_error(
            "byte_size overflow for dtype " + std::string(info.name) + " and shape " + shape.to_string());
    }
    return numel * info.block_bytes;
}

}  // namespace amiom
