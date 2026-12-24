// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>
#include <cstdlib>

#include <cstdint>
#include <limits>
#include <stdexcept>

#include "amiom/dtype.hpp"
#include "amiom/loader/quant_format.hpp"

using amiom::DataType;
using amiom::KernelBinding;
using amiom::QuantCapability;
using amiom::QuantFormatDescriptor;
using amiom::QuantFormatRegistry;
using amiom::ScopedCpuKernel;
using amiom::ScopedGpuKernel;
using amiom::gguf::Type;

TEST_SUITE("host") {
    TEST_CASE("quant_format: 1:1 gguf::Type <-> amiom::DataType parity against dtype_info") {
        const auto& reg = QuantFormatRegistry::instance();
        const auto all = reg.all_descriptors();
        CHECK(all.size() >= 28);

        // Every quantized DataType in amiom::all_dtypes() maps 1:1 to a gguf::Type and descriptor.
        int quant_count = 0;
        for (const DataType dt : amiom::all_dtypes()) {
            const auto& info = amiom::dtype_info(dt);
            const auto gt = amiom::dtype_to_gguf(dt);
            if (info.is_quantized) {
                ++quant_count;
                REQUIRE(gt.has_value());
                CHECK(amiom::gguf_to_dtype(*gt) == dt);
                const auto desc = reg.find(dt);
                REQUIRE(desc.has_value());
                CHECK(desc->gguf_type == *gt);
                CHECK(desc->dtype == dt);
                CHECK(desc->name == info.name);
                CHECK(desc->block_elems == info.block_elements);
                CHECK(desc->block_bytes == info.block_bytes);
                CHECK(desc->alignment == info.alignment);
                CHECK((desc->static_caps & QuantCapability::kRoutedExpert) != 0);
            } else if (gt.has_value()) {
                CHECK(amiom::gguf_to_dtype(*gt) == dt);
                const auto desc = reg.find(*gt);
                REQUIRE(desc.has_value());
                CHECK(desc->block_elems == info.block_elements);
                CHECK(desc->block_bytes == info.block_bytes);
                CHECK(desc->alignment == info.alignment);
            }
        }
        CHECK(quant_count == 22);

        // I64 has no amiom::DataType equivalent.
        CHECK_FALSE(amiom::gguf_to_dtype(Type::I64).has_value());
        const auto i64_desc = reg.find(Type::I64);
        REQUIRE(i64_desc.has_value());
        CHECK_FALSE(i64_desc->dtype.has_value());
        CHECK(i64_desc->block_elems == 1);
        CHECK(i64_desc->block_bytes == 8);

        // All 7 UD-IQ3_XXS routed expert formats + lossless MXFP4 + Engram capabilities.
        for (const Type t :
             {Type::MXFP4, Type::IQ3_XXS, Type::Q3_K, Type::IQ2_S, Type::IQ2_XXS, Type::IQ2_XS, Type::IQ3_S}) {
            CHECK((reg.capabilities(t) & QuantCapability::kRoutedExpert) != 0);
        }
        CHECK((reg.capabilities(Type::MXFP4) & QuantCapability::kLosslessMxfp4) != 0);
        CHECK((reg.capabilities(Type::I8) & QuantCapability::kEngramTable) != 0);
        CHECK((reg.capabilities(Type::Q6_K) & QuantCapability::kEngramTable) != 0);
        CHECK((reg.capabilities(Type::IQ4_NL) & QuantCapability::kEngramTable) != 0);
        CHECK((reg.capabilities(Type::Q8_0) & QuantCapability::kEngramTable) != 0);
        CHECK((reg.capabilities(Type::Q5_K) & QuantCapability::kEngramTable) != 0);
        CHECK((reg.capabilities(Type::BF16) & QuantCapability::kDenseWeight) != 0);
    }

    TEST_CASE("quant_format: row_bytes and slice_bytes math and error paths") {
        const auto& reg = QuantFormatRegistry::instance();
        const auto mxfp4 = reg.require(Type::MXFP4);
        // DeepSeek-V4.1-Flash expert matrix: 5120 x 2304 => 5120/32 * 17 = 2720 B/row, 2304 * 2720 = 6,266,880 B
        CHECK(mxfp4.row_bytes(5120) == 2720);
        CHECK(mxfp4.slice_bytes(5120, 2304) == 6'266'880ULL);
        CHECK(reg.require(Type::Q6_K).row_bytes(256) == 210);
        CHECK(reg.require(Type::IQ4_NL).row_bytes(256) == 144);
        CHECK(reg.require(Type::Q8_0).row_bytes(256) == 272);
        CHECK(reg.require(Type::Q5_K).row_bytes(256) == 176);

        // Non-divisible k throws std::invalid_argument.
        CHECK_THROWS_AS(mxfp4.row_bytes(33), std::invalid_argument);
        CHECK_THROWS_AS(reg.require(Type::Q6_K).row_bytes(128), std::invalid_argument);

        // Overflow throws std::invalid_argument (Q8_0 has block_bytes=34 > block_elems=32, F32 has 4 > 1).
        const std::uint64_t huge_k = (std::numeric_limits<std::uint64_t>::max() / 32) * 32;
        CHECK_THROWS_AS(reg.require(Type::Q8_0).row_bytes(huge_k), std::invalid_argument);
        CHECK_THROWS_AS(
            reg.require(Type::F32).row_bytes(std::numeric_limits<std::uint64_t>::max()), std::invalid_argument);
        CHECK_THROWS_AS(mxfp4.slice_bytes(5120, std::numeric_limits<std::uint64_t>::max()), std::invalid_argument);
        CHECK_THROWS_AS(reg.require(static_cast<Type>(9999U)), std::invalid_argument);
    }

    TEST_CASE("quant_format: independent CPU and GPU kernel registration, RAII guards, and error checks") {
        auto& reg = QuantFormatRegistry::instance();
        const int dummy_cpu = 1;
        const int dummy_gpu = 2;

        // Baseline: no kernels registered for IQ2_S.
        CHECK_FALSE(reg.cpu_kernel(Type::IQ2_S).has_value());
        CHECK_FALSE(reg.gpu_kernel(Type::IQ2_S).has_value());
        CHECK((reg.capabilities(Type::IQ2_S) & QuantCapability::kHasCpuKernel) == 0);
        CHECK((reg.capabilities(Type::IQ2_S) & QuantCapability::kHasGpuKernel) == 0);

        // Null impl rejected.
        CHECK_THROWS_AS(
            reg.register_cpu_kernel(Type::IQ2_S, KernelBinding{.impl = nullptr, .abi_tag = 1, .backend = "avx2"}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            reg.register_gpu_kernel(Type::IQ2_S, KernelBinding{.impl = nullptr, .abi_tag = 1, .backend = "hip"}),
            std::invalid_argument);
        // Unknown gguf::Type rejected.
        CHECK_THROWS_AS(
            reg.register_cpu_kernel(
                static_cast<Type>(9998U), KernelBinding{.impl = &dummy_cpu, .abi_tag = 1, .backend = "avx2"}),
            std::invalid_argument);

        {
            ScopedCpuKernel cpu_guard(Type::IQ2_S, KernelBinding{.impl = &dummy_cpu, .abi_tag = 10, .backend = "avx2"});
            CHECK(reg.cpu_kernel(Type::IQ2_S).has_value());
            const auto cpu_k = reg.cpu_kernel(Type::IQ2_S);
            REQUIRE(cpu_k.has_value());
            if (!cpu_k) {
                std::abort();
            }
            CHECK(cpu_k->impl == &dummy_cpu);
            CHECK(cpu_k->abi_tag == 10);
            CHECK(cpu_k->backend == "avx2");
            CHECK((reg.capabilities(Type::IQ2_S) & QuantCapability::kHasCpuKernel) != 0);
            CHECK((reg.capabilities(Type::IQ2_S) & QuantCapability::kHasGpuKernel) == 0);

            // Duplicate CPU registration throws std::logic_error, while GPU registration succeeds independently.
            CHECK_THROWS_AS(
                reg.register_cpu_kernel(
                    Type::IQ2_S, KernelBinding{.impl = &dummy_cpu, .abi_tag = 11, .backend = "avx2"}),
                std::logic_error);

            {
                ScopedGpuKernel gpu_guard(
                    Type::IQ2_S, KernelBinding{.impl = &dummy_gpu, .abi_tag = 20, .backend = "gfx1201"});
                CHECK(reg.gpu_kernel(Type::IQ2_S).has_value());
                const auto gpu_k = reg.gpu_kernel(Type::IQ2_S);
                REQUIRE(gpu_k.has_value());
                if (!gpu_k) {
                    std::abort();
                }
                CHECK(gpu_k->impl == &dummy_gpu);
                CHECK((reg.capabilities(Type::IQ2_S) & QuantCapability::kHasCpuKernel) != 0);
                CHECK((reg.capabilities(Type::IQ2_S) & QuantCapability::kHasGpuKernel) != 0);
                CHECK_THROWS_AS(
                    reg.register_gpu_kernel(
                        Type::IQ2_S, KernelBinding{.impl = &dummy_gpu, .abi_tag = 21, .backend = "gfx1201"}),
                    std::logic_error);
            }
            // GPU guard exited -> GPU cleared, CPU still active.
            CHECK_FALSE(reg.gpu_kernel(Type::IQ2_S).has_value());
            CHECK((reg.capabilities(Type::IQ2_S) & QuantCapability::kHasGpuKernel) == 0);
            CHECK((reg.capabilities(Type::IQ2_S) & QuantCapability::kHasCpuKernel) != 0);

            // Move-construct guard transfers ownership cleanly.
            ScopedCpuKernel moved_guard(std::move(cpu_guard));
            CHECK(reg.cpu_kernel(Type::IQ2_S).has_value());
        }

        // Both guards exited -> clean restore.
        CHECK_FALSE(reg.cpu_kernel(Type::IQ2_S).has_value());
        CHECK_FALSE(reg.gpu_kernel(Type::IQ2_S).has_value());
        CHECK((reg.capabilities(Type::IQ2_S) & QuantCapability::kHasCpuKernel) == 0);
        CHECK((reg.capabilities(Type::IQ2_S) & QuantCapability::kHasGpuKernel) == 0);
    }

    TEST_CASE("quant_format: register_descriptor rejects duplicates and dtype geometry mismatches") {
        auto& reg = QuantFormatRegistry::instance();
        CHECK_THROWS_AS(reg.register_descriptor(reg.require(Type::MXFP4)), std::logic_error);

        const QuantFormatDescriptor bad_geom{
            // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange) -- intentional invalid GGUF type test
            .gguf_type = static_cast<Type>(777U),
            .dtype = DataType::MXFP4,
            .name = "BAD_MXFP4",
            .block_elems = 32,
            .block_bytes = 99,
            .alignment = 1,
            .static_caps = QuantCapability::kRoutedExpert,
        };
        CHECK_THROWS_AS(reg.register_descriptor(bad_geom), std::invalid_argument);

        // Dynamically registered descriptor with a DataType not in static dtype_to_gguf() must be found via
        // find(DataType).
        const auto& f8_info = amiom::dtype_info(DataType::F8_E4M3);
        // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange) -- intentional custom GGUF type test
        const auto custom_type = static_cast<Type>(778U);
        const QuantFormatDescriptor f8_desc{
            .gguf_type = custom_type,
            .dtype = DataType::F8_E4M3,
            .name = "CUSTOM_F8_E4M3",
            .block_elems = static_cast<std::uint32_t>(f8_info.block_elements),
            .block_bytes = static_cast<std::uint32_t>(f8_info.block_bytes),
            .alignment = static_cast<std::uint32_t>(f8_info.alignment),
            .static_caps = QuantCapability::kDenseWeight,
        };
        reg.register_descriptor(f8_desc);
        const auto by_gguf = reg.find(custom_type);
        REQUIRE(by_gguf.has_value());
        if (!(by_gguf)) {
            std::abort();
        }
        CHECK(by_gguf->name == "CUSTOM_F8_E4M3");
        const auto by_dtype = reg.find(DataType::F8_E4M3);
        REQUIRE(by_dtype.has_value());
        if (!(by_dtype)) {
            std::abort();
        }
        CHECK(by_dtype->gguf_type == custom_type);
        CHECK(by_dtype->name == "CUSTOM_F8_E4M3");
    }
}
