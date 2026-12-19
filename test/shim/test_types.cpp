// SPDX-License-Identifier: Apache-2.0

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/shape.hpp"

#if defined(HIP_VERSION)
#error "amiom pure-host type headers must not include HIP headers"
#endif

#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

TEST_CASE("Shape constructors, rank, dims, indexing, and equality") {
    const amiom::Shape scalar;
    CHECK(scalar.rank() == 0);
    CHECK(scalar.dims().empty());

    const amiom::Shape from_init{2, 3, 4};
    CHECK(from_init.rank() == 3);
    REQUIRE(from_init.dims().size() == 3);
    CHECK(from_init[0] == 2);
    CHECK(from_init[1] == 3);
    CHECK(from_init[2] == 4);

    const std::array<std::size_t, 3> arr{2, 3, 4};
    const amiom::Shape from_span(std::span<const std::size_t>{arr});
    const amiom::Shape from_vec(std::vector<std::size_t>{2, 3, 4});
    const amiom::Shape different{2, 4, 3};

    CHECK(from_init == from_span);
    CHECK(from_init == from_vec);
    CHECK(from_init != different);
    CHECK(from_init != scalar);
}

TEST_CASE("Shape numel handles scalar, multi-dim, zero-dim, and overflow") {
    CHECK(amiom::Shape{}.numel() == 1);
    CHECK(amiom::Shape{7}.numel() == 7);
    CHECK(amiom::Shape{2, 3, 4}.numel() == 24);
    CHECK(amiom::Shape{0}.numel() == 0);
    CHECK(amiom::Shape{2, 0, 4}.numel() == 0);

    constexpr auto kMax = std::numeric_limits<std::size_t>::max();
    CHECK(amiom::Shape{kMax, 2, 0}.numel() == 0);
    const amiom::Shape overflow_a{kMax, 2};
    const amiom::Shape overflow_b{std::size_t{1} << 32, std::size_t{1} << 32};
    CHECK_THROWS_AS((void)overflow_a.numel(), std::overflow_error);
    CHECK_THROWS_AS((void)overflow_b.numel(), std::overflow_error);
}

TEST_CASE("Shape row_major_strides computes element strides and detects overflow") {
    CHECK(amiom::Shape{}.row_major_strides().empty());
    CHECK(amiom::Shape{5}.row_major_strides() == std::vector<std::size_t>{1});
    CHECK(amiom::Shape{2, 3, 4}.row_major_strides() == std::vector<std::size_t>{12, 4, 1});
    CHECK(amiom::Shape{2, 0, 4}.row_major_strides() == std::vector<std::size_t>{0, 4, 1});

    constexpr auto kMax = std::numeric_limits<std::size_t>::max();
    const amiom::Shape stride_overflow{2, kMax, 2};
    CHECK_THROWS_AS((void)stride_overflow.row_major_strides(), std::overflow_error);
}

TEST_CASE("Shape to_string formats dimensions as bracketed list") {
    CHECK(amiom::Shape{}.to_string() == "[]");
    CHECK(amiom::Shape{8}.to_string() == "[8]");
    CHECK(amiom::Shape{2, 3, 4}.to_string() == "[2, 3, 4]");
}

TEST_CASE("StorageLayout layout_name maps valid layouts and rejects invalid values") {
    CHECK(amiom::layout_name(amiom::StorageLayout::RowMajor) == "RowMajor");
    CHECK(amiom::layout_name(amiom::StorageLayout::OpaquePacked) == "OpaquePacked");

    const auto invalid_layout = std::bit_cast<amiom::StorageLayout>(std::uint8_t{255});
    CHECK_THROWS_AS((void)amiom::layout_name(invalid_layout), std::invalid_argument);
}

TEST_CASE("DataType metadata covers all 12 native and 22 quantized types") {
    struct ExpectedDType {
        amiom::DataType dt;
        std::string_view name;
        std::size_t block_elements;
        std::size_t block_bytes;
        std::size_t alignment;
        bool is_quantized;
        bool is_floating;
    };

    constexpr std::array<ExpectedDType, 34> kExpected{{
        // 12 RDNA4 native types
        {amiom::DataType::F32, "F32", 1, 4, 4, false, true},
        {amiom::DataType::F16, "F16", 1, 2, 2, false, true},
        {amiom::DataType::BF16, "BF16", 1, 2, 2, false, true},
        {amiom::DataType::F8_E4M3, "F8_E4M3", 1, 1, 1, false, true},
        {amiom::DataType::F8_E5M2, "F8_E5M2", 1, 1, 1, false, true},
        {amiom::DataType::I8, "I8", 1, 1, 1, false, false},
        {amiom::DataType::U8, "U8", 1, 1, 1, false, false},
        {amiom::DataType::I16, "I16", 1, 2, 2, false, false},
        {amiom::DataType::U16, "U16", 1, 2, 2, false, false},
        {amiom::DataType::I32, "I32", 1, 4, 4, false, false},
        {amiom::DataType::U32, "U32", 1, 4, 4, false, false},
        {amiom::DataType::BOOL, "BOOL", 1, 1, 1, false, false},

        // 22 GGML/GGUF block-quantized types
        {amiom::DataType::Q4_0, "Q4_0", 32, 18, 2, true, false},
        {amiom::DataType::Q4_1, "Q4_1", 32, 20, 2, true, false},
        {amiom::DataType::Q5_0, "Q5_0", 32, 22, 2, true, false},
        {amiom::DataType::Q5_1, "Q5_1", 32, 24, 2, true, false},
        {amiom::DataType::Q8_0, "Q8_0", 32, 34, 2, true, false},
        {amiom::DataType::Q8_1, "Q8_1", 32, 36, 2, true, false},
        {amiom::DataType::Q2_K, "Q2_K", 256, 84, 2, true, false},
        {amiom::DataType::Q3_K, "Q3_K", 256, 110, 2, true, false},
        {amiom::DataType::Q4_K, "Q4_K", 256, 144, 2, true, false},
        {amiom::DataType::Q5_K, "Q5_K", 256, 176, 2, true, false},
        {amiom::DataType::Q6_K, "Q6_K", 256, 210, 2, true, false},
        {amiom::DataType::Q8_K, "Q8_K", 256, 292, 4, true, false},
        {amiom::DataType::IQ1_S, "IQ1_S", 256, 50, 2, true, false},
        {amiom::DataType::IQ1_M, "IQ1_M", 256, 56, 1, true, false},
        {amiom::DataType::IQ2_XXS, "IQ2_XXS", 256, 66, 2, true, false},
        {amiom::DataType::IQ2_XS, "IQ2_XS", 256, 74, 2, true, false},
        {amiom::DataType::IQ2_S, "IQ2_S", 256, 82, 2, true, false},
        {amiom::DataType::IQ3_XXS, "IQ3_XXS", 256, 98, 2, true, false},
        {amiom::DataType::IQ3_S, "IQ3_S", 256, 110, 2, true, false},
        {amiom::DataType::IQ4_NL, "IQ4_NL", 32, 18, 2, true, false},
        {amiom::DataType::IQ4_XS, "IQ4_XS", 256, 136, 2, true, false},
        {amiom::DataType::MXFP4, "MXFP4", 32, 17, 1, true, false},
    }};

    const auto all = amiom::all_dtypes();
    REQUIRE(all.size() == 34);

    std::set<amiom::DataType> seen_dtypes;
    std::set<std::string_view> seen_names;
    for (const amiom::DataType dt : all) {
        seen_dtypes.insert(dt);
        seen_names.insert(amiom::dtype_name(dt));
    }
    CHECK(seen_dtypes.size() == 34);
    CHECK(seen_names.size() == 34);

    for (const auto& exp : kExpected) {
        CAPTURE(exp.name);
        const amiom::DTypeInfo& info = amiom::dtype_info(exp.dt);
        CHECK(info.name == exp.name);
        CHECK(info.block_elements == exp.block_elements);
        CHECK(info.block_bytes == exp.block_bytes);
        CHECK(info.alignment == exp.alignment);
        CHECK(info.is_quantized == exp.is_quantized);
        CHECK(info.is_floating == exp.is_floating);
        CHECK(amiom::dtype_name(exp.dt) == exp.name);
        CHECK(amiom::dtype_from_name(amiom::dtype_name(exp.dt)) == exp.dt);
    }

    CHECK(!amiom::dtype_from_name("").has_value());
    CHECK(!amiom::dtype_from_name("f32").has_value());
    CHECK(!amiom::dtype_from_name("FP32").has_value());
    CHECK(!amiom::dtype_from_name("Q9_K").has_value());

    const auto invalid_dt = std::bit_cast<amiom::DataType>(std::uint8_t{255});
    CHECK_THROWS_AS((void)amiom::dtype_info(invalid_dt), std::invalid_argument);
    CHECK_THROWS_AS((void)amiom::dtype_name(invalid_dt), std::invalid_argument);
}

TEST_CASE("byte_size computes native and quantized sizes and rejects invalid inputs") {
    // Native types
    CHECK(amiom::byte_size(amiom::DataType::F32, amiom::Shape{}) == 4);
    CHECK(amiom::byte_size(amiom::DataType::BF16, {2, 3, 4}) == 48);
    CHECK(amiom::byte_size(amiom::DataType::F8_E4M3, {16, 32}) == 512);
    CHECK(amiom::byte_size(amiom::DataType::BOOL, {0, 8}) == 0);

    // Block-quantized types
    CHECK(amiom::byte_size(amiom::DataType::Q4_0, {32}) == 18);
    CHECK(amiom::byte_size(amiom::DataType::Q4_0, {4, 64}) == 144);
    CHECK(amiom::byte_size(amiom::DataType::Q4_K, {2, 512}) == 576);
    CHECK(amiom::byte_size(amiom::DataType::Q8_K, {3, 256}) == 876);
    CHECK(amiom::byte_size(amiom::DataType::MXFP4, {5, 64}) == 170);
    CHECK(amiom::byte_size(amiom::DataType::Q4_0, {0, 32}) == 0);
    CHECK(amiom::byte_size(amiom::DataType::Q4_K, {4, 0}) == 0);

    // Rank-0 quantized rejected
    CHECK_THROWS_AS((void)amiom::byte_size(amiom::DataType::Q4_0, amiom::Shape{}), std::invalid_argument);
    CHECK_THROWS_AS((void)amiom::byte_size(amiom::DataType::Q4_K, amiom::Shape{}), std::invalid_argument);

    // Non-divisible innermost dimension rejected
    const amiom::Shape bad_q4_0{4, 33};
    const amiom::Shape bad_q4_k{2, 128};
    const amiom::Shape bad_zero_inner{0, 31};
    CHECK_THROWS_AS((void)amiom::byte_size(amiom::DataType::Q4_0, bad_q4_0), std::invalid_argument);
    CHECK_THROWS_AS((void)amiom::byte_size(amiom::DataType::Q4_K, bad_q4_k), std::invalid_argument);
    CHECK_THROWS_AS((void)amiom::byte_size(amiom::DataType::Q4_0, bad_zero_inner), std::invalid_argument);

    // Invalid DataType rejected
    const auto invalid_dt = std::bit_cast<amiom::DataType>(std::uint8_t{255});
    const amiom::Shape valid_shape{32};
    CHECK_THROWS_AS((void)amiom::byte_size(invalid_dt, valid_shape), std::invalid_argument);

    // Overflow rejected
    constexpr auto kMax = std::numeric_limits<std::size_t>::max();
    const amiom::Shape native_overflow{kMax / 2};
    const amiom::Shape quant_overflow{(kMax / 256) - 1, 256};
    CHECK_THROWS_AS((void)amiom::byte_size(amiom::DataType::F32, native_overflow), std::overflow_error);
    CHECK_THROWS_AS((void)amiom::byte_size(amiom::DataType::Q8_K, quant_overflow), std::overflow_error);
}
