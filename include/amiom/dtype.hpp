// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

#include "amiom/shape.hpp"

namespace amiom {

enum class DataType : std::uint8_t {
    // RDNA4 native scalar types (12)
    F32,
    F16,
    BF16,
    F8_E4M3,
    F8_E5M2,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    BOOL,

    // GGML/GGUF block-quantized types (22)
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
    IQ1_S,
    IQ1_M,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
    IQ3_XXS,
    IQ3_S,
    IQ4_NL,
    IQ4_XS,
    MXFP4,
};

struct DTypeInfo {
    std::string_view name;
    std::size_t block_elements;
    std::size_t block_bytes;
    std::size_t alignment;
    bool is_quantized;
    bool is_floating;
};

[[nodiscard]] const DTypeInfo& dtype_info(DataType dt);
[[nodiscard]] std::string_view dtype_name(DataType dt);
[[nodiscard]] std::optional<DataType> dtype_from_name(std::string_view name) noexcept;
[[nodiscard]] std::span<const DataType> all_dtypes() noexcept;
[[nodiscard]] std::size_t byte_size(DataType dt, const Shape& shape);

}  // namespace amiom
