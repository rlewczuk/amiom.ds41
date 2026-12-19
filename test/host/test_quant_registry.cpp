// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/host/cpu_features.hpp"
#include "amiom/host/quant_registry.hpp"
#include "amiom/loader/quant_format.hpp"
#include "host_test_helpers.hpp"

using amiom::QuantCapability;
using amiom::QuantFormatRegistry;
using amiom::gguf::Type;
using amiom::host::act_block_elems;
using amiom::host::act_bytes;
using amiom::host::ActFormat;
using amiom::host::CpuFeatures;
using amiom::host::kHostCpuKernelAbiTag;
using amiom::host::missing_avx2_feature;
using amiom::host::quantize_act_row;
using amiom::host::QuantKernel;
using amiom::host::QuantMatmulArgs;
using amiom::host::QuantRegistry;
using amiom::host::ScopedCpuFeatures;
using amiom::host::ScopedRegistration;
using amiom::host::test_helpers::fp16_to_f32;

namespace {

void noop_matmul(const QuantMatmulArgs& /*args*/) {}

}  // namespace

TEST_SUITE("quant_registry") {
    TEST_CASE("all 9 required types are registered on startup in QuantRegistry and QuantFormatRegistry") {
        const auto& hreg = QuantRegistry::instance();
        const auto& qreg = QuantFormatRegistry::instance();

        const Type required[] = {
            Type::MXFP4,
            Type::IQ3_XXS,
            Type::Q3_K,
            Type::IQ2_S,
            Type::IQ2_XXS,
            Type::IQ2_XS,
            Type::IQ3_S,
            Type::Q8_0,
            Type::Q6_K,
        };
        for (const Type t : required) {
            CAPTURE(amiom::gguf::type_name(t));
            const auto& kern = hreg.require(t);
            CHECK(kern.type == t);
            CHECK(kern.matmul_rows != nullptr);
            CHECK(kern.col_block > 0);
            CHECK(kern.min_k_multiple > 0);
            const auto binding = qreg.cpu_kernel(t);
            REQUIRE(binding.has_value());
            if (binding.has_value()) {
                CHECK(binding->impl == &kern);
                CHECK(binding->abi_tag == kHostCpuKernelAbiTag);
                CHECK(binding->backend == "avx2");
            }
            CHECK((qreg.capabilities(t) & QuantCapability::kHasCpuKernel) != 0);
        }

        // Types outside the 9-quant set remain unregistered.
        for (const Type excluded : {Type::Q4_0, Type::Q2_K, Type::IQ4_NL, Type::IQ1_S}) {
            CAPTURE(amiom::gguf::type_name(excluded));
            CHECK(hreg.find(excluded) == nullptr);
            CHECK_FALSE(qreg.cpu_kernel(excluded).has_value());
            CHECK((qreg.capabilities(excluded) & QuantCapability::kHasCpuKernel) == 0);
        }
    }

    TEST_CASE("act_bytes and alignment validation") {
        CHECK(act_block_elems(ActFormat::bf16_act_quant) == 32);
        CHECK(act_block_elems(ActFormat::q8_k) == 256);
        CHECK(act_block_elems(ActFormat::q8_0) == 32);
        CHECK(act_block_elems(ActFormat::q8_1) == 32);

        CHECK(act_bytes(ActFormat::bf16_act_quant, 0) == 0);
        CHECK(act_bytes(ActFormat::bf16_act_quant, 64) == 128);
        CHECK(act_bytes(ActFormat::q8_k, 256) == 292);
        CHECK(act_bytes(ActFormat::q8_k, 512) == 584);
        CHECK(act_bytes(ActFormat::q8_0, 64) == 68);
        CHECK(act_bytes(ActFormat::q8_1, 64) == 72);

        CHECK_THROWS_AS((void)act_bytes(ActFormat::bf16_act_quant, -32), std::invalid_argument);
        CHECK_THROWS_AS((void)act_bytes(ActFormat::bf16_act_quant, 30), std::invalid_argument);
        CHECK_THROWS_AS((void)act_bytes(ActFormat::q8_k, 128), std::invalid_argument);
        CHECK_THROWS_AS((void)act_bytes(ActFormat::q8_0, 16), std::invalid_argument);
    }

    TEST_CASE("quantize_act_row encodes bf16_act_quant, q8_k, q8_0, q8_1 accurately") {
        std::vector<float> x(256);
        for (int i = 0; i < 256; ++i) {
            x[static_cast<std::size_t>(i)] = std::sin(static_cast<float>(i) * 0.13F) * 2.5F;
        }

        // bf16_act_quant: exact RNE BF16.
        {
            std::vector<std::byte> out(act_bytes(ActFormat::bf16_act_quant, 256));
            quantize_act_row(ActFormat::bf16_act_quant, x.data(), 256, out.data());
            const auto* b = reinterpret_cast<const amiom::BFloat16*>(out.data());
            for (int i = 0; i < 256; ++i) {
                CHECK(b[i] == amiom::BFloat16::from_float_rne(x[static_cast<std::size_t>(i)]));
            }
        }

        // q8_k: 4 B float d + 256 B int8 qs + 32 B int16 bsums.
        {
            std::vector<std::byte> out(act_bytes(ActFormat::q8_k, 256), std::byte{0xAA});
            quantize_act_row(ActFormat::q8_k, x.data(), 256, out.data());
            float d = 0.0F;
            std::memcpy(&d, out.data(), sizeof(d));
            const auto* qs = reinterpret_cast<const std::int8_t*>(out.data() + 4);
            std::int16_t bsums[16]{};
            std::memcpy(bsums, out.data() + 260, sizeof(bsums));
            for (int j = 0; j < 16; ++j) {
                int sum = 0;
                for (int ii = 0; ii < 16; ++ii) {
                    const int idx = j * 16 + ii;
                    sum += qs[idx];
                    const float recon = d * static_cast<float>(qs[idx]);
                    CHECK(std::fabs(recon - x[static_cast<std::size_t>(idx)]) <= 0.025F);
                }
                CHECK(bsums[j] == sum);
            }

            // All-zero block zeroes d, qs, and bsums cleanly.
            const std::vector<float> zeros(256, 0.0F);
            quantize_act_row(ActFormat::q8_k, zeros.data(), 256, out.data());
            for (const std::byte byte : out) {
                CHECK(byte == std::byte{0});
            }
        }

        // q8_0: 2 B fp16 d + 32 B int8 qs per 32 elems.
        {
            std::vector<std::byte> out(act_bytes(ActFormat::q8_0, 256));
            quantize_act_row(ActFormat::q8_0, x.data(), 256, out.data());
            for (int blk = 0; blk < 8; ++blk) {
                const std::byte* p = out.data() + static_cast<std::size_t>(blk) * 34;
                std::uint16_t d16 = 0;
                std::memcpy(&d16, p, sizeof(d16));
                const float d = fp16_to_f32(d16);
                const auto* qs = reinterpret_cast<const std::int8_t*>(p + 2);
                for (int j = 0; j < 32; ++j) {
                    const float recon = d * static_cast<float>(qs[j]);
                    CHECK(std::fabs(recon - x[static_cast<std::size_t>(blk * 32 + j)]) <= 0.025F);
                }
            }
        }

        // q8_1: 2 B fp16 d + 2 B fp16 s + 32 B int8 qs per 32 elems.
        {
            std::vector<std::byte> out(act_bytes(ActFormat::q8_1, 256));
            quantize_act_row(ActFormat::q8_1, x.data(), 256, out.data());
            for (int blk = 0; blk < 8; ++blk) {
                const std::byte* p = out.data() + static_cast<std::size_t>(blk) * 36;
                std::uint16_t d16 = 0;
                std::uint16_t s16 = 0;
                std::memcpy(&d16, p, sizeof(d16));
                std::memcpy(&s16, p + 2, sizeof(s16));
                const float d = fp16_to_f32(d16);
                const float s = fp16_to_f32(s16);
                const auto* qs = reinterpret_cast<const std::int8_t*>(p + 4);
                int sum = 0;
                for (int j = 0; j < 32; ++j) {
                    sum += qs[j];
                    const float recon = d * static_cast<float>(qs[j]);
                    CHECK(std::fabs(recon - x[static_cast<std::size_t>(blk * 32 + j)]) <= 0.025F);
                }
                CHECK(std::fabs(s - d * static_cast<float>(sum)) <= 0.05F);
            }
        }
    }

    TEST_CASE("ScopedRegistration wires into QuantFormatRegistry and restores cleanly") {
        auto& hreg = QuantRegistry::instance();
        auto& qreg = QuantFormatRegistry::instance();

        // Q4_0 is outside our 9-quant set so it starts unregistered.
        REQUIRE(hreg.find(Type::Q4_0) == nullptr);
        REQUIRE_FALSE(qreg.cpu_kernel(Type::Q4_0).has_value());
        CHECK((qreg.capabilities(Type::Q4_0) & QuantCapability::kHasCpuKernel) == 0);
        CHECK_THROWS_AS((void)hreg.require(Type::Q4_0), std::runtime_error);

        const QuantKernel custom{
            .type = Type::Q4_0,
            .act_format = ActFormat::q8_0,
            .col_block = 32,
            .min_k_multiple = 32,
            .workspace_bytes = 0,
            .missing_cpu_feature = &missing_avx2_feature,
            .matmul_rows = &noop_matmul,
        };
        {
            const ScopedRegistration guard(custom);
            const QuantKernel* found = hreg.find(Type::Q4_0);
            REQUIRE(found != nullptr);
            CHECK(found->matmul_rows == &noop_matmul);
            CHECK(&hreg.require(Type::Q4_0) == found);

            const auto binding = qreg.cpu_kernel(Type::Q4_0);
            REQUIRE(binding.has_value());
            if (binding.has_value()) {
                CHECK(binding->impl == found);
                CHECK(binding->abi_tag == kHostCpuKernelAbiTag);
                CHECK(binding->backend == "avx2");
            }
            CHECK((qreg.capabilities(Type::Q4_0) & QuantCapability::kHasCpuKernel) != 0);

            // Duplicate registration throws logic_error.
            CHECK_THROWS_AS(hreg.register_kernel(custom), std::logic_error);

            // Missing AVX2 / FMA / F16C throws runtime_error naming both quant type and feature.
            for (const char* missing : {"AVX2", "FMA", "F16C"}) {
                CpuFeatures f;
                f.avx2 = std::string(missing) != "AVX2";
                f.fma = std::string(missing) != "FMA";
                f.f16c = std::string(missing) != "F16C";
                const ScopedCpuFeatures cpu_guard(f);
                bool threw = false;
                try {
                    (void)hreg.require(Type::Q4_0);
                } catch (const std::runtime_error& e) {
                    threw = true;
                    const std::string msg = e.what();
                    CHECK(msg.find("Q4_0") != std::string::npos);
                    CHECK(msg.find(missing) != std::string::npos);
                }
                CHECK(threw);
            }

            // AVX-512 / AVX-VNNI all false still succeeds.
            CpuFeatures zen2;
            zen2.avx2 = true;
            zen2.fma = true;
            zen2.f16c = true;
            const ScopedCpuFeatures zen2_guard(zen2);
            CHECK_NOTHROW((void)hreg.require(Type::Q4_0));
        }

        CHECK(hreg.find(Type::Q4_0) == nullptr);
        CHECK_FALSE(qreg.cpu_kernel(Type::Q4_0).has_value());
        CHECK((qreg.capabilities(Type::Q4_0) & QuantCapability::kHasCpuKernel) == 0);
    }

    TEST_CASE("register_kernel rejects invalid kernel descriptors") {
        auto& hreg = QuantRegistry::instance();
        QuantKernel bad{
            .type = Type::Q4_1,
            .act_format = ActFormat::q8_1,
            .col_block = 32,
            .min_k_multiple = 32,
            .workspace_bytes = 0,
            .missing_cpu_feature = &missing_avx2_feature,
            .matmul_rows = nullptr,
        };
        CHECK_THROWS_AS(hreg.register_kernel(bad), std::invalid_argument);
        bad.matmul_rows = &noop_matmul;
        bad.col_block = 0;
        CHECK_THROWS_AS(hreg.register_kernel(bad), std::invalid_argument);
        bad.col_block = 32;
        bad.min_k_multiple = 0;
        CHECK_THROWS_AS(hreg.register_kernel(bad), std::invalid_argument);
    }

    TEST_CASE("ScopedRegistration replaces existing built-in kernel and preserves it on invalid replacement") {
        auto& hreg = QuantRegistry::instance();
        auto& qreg = QuantFormatRegistry::instance();

        const QuantKernel* orig_ptr = hreg.find(Type::MXFP4);
        REQUIRE(orig_ptr != nullptr);
        const QuantKernel orig = *orig_ptr;

        const QuantKernel replacement{
            .type = Type::MXFP4,
            .act_format = ActFormat::bf16_act_quant,
            .col_block = 64,
            .min_k_multiple = 32,
            .workspace_bytes = 0,
            .missing_cpu_feature = &missing_avx2_feature,
            .matmul_rows = &noop_matmul,
        };
        {
            const ScopedRegistration guard(replacement);
            const QuantKernel* active = hreg.find(Type::MXFP4);
            REQUIRE(active != nullptr);
            CHECK(active->matmul_rows == &noop_matmul);
            CHECK(active->col_block == 64);
            const auto binding = qreg.cpu_kernel(Type::MXFP4);
            REQUIRE(binding.has_value());
            if (binding.has_value()) {
                CHECK(binding->impl == active);
            }
        }

        // Original built-in kernel must be restored in both registries.
        const QuantKernel* restored = hreg.find(Type::MXFP4);
        REQUIRE(restored != nullptr);
        CHECK(restored->matmul_rows == orig.matmul_rows);
        CHECK(restored->col_block == orig.col_block);
        CHECK(restored->min_k_multiple == orig.min_k_multiple);
        CHECK(restored->workspace_bytes == orig.workspace_bytes);
        const auto restored_binding = qreg.cpu_kernel(Type::MXFP4);
        REQUIRE(restored_binding.has_value());
        if (restored_binding.has_value()) {
            CHECK(restored_binding->impl == restored);
        }
        CHECK((qreg.capabilities(Type::MXFP4) & QuantCapability::kHasCpuKernel) != 0);

        // Invalid replacement descriptors must throw without erasing the existing built-in kernel.
        for (const int bad_case : {0, 1, 2}) {
            CAPTURE(bad_case);
            QuantKernel bad = replacement;
            if (bad_case == 0) {
                bad.matmul_rows = nullptr;
            } else if (bad_case == 1) {
                bad.col_block = 0;
            } else {
                bad.min_k_multiple = 0;
            }
            CHECK_THROWS_AS((void)ScopedRegistration(bad), std::invalid_argument);
            const QuantKernel* preserved = hreg.find(Type::MXFP4);
            REQUIRE(preserved != nullptr);
            CHECK(preserved->matmul_rows == orig.matmul_rows);
            CHECK(preserved->col_block == orig.col_block);
            const auto binding = qreg.cpu_kernel(Type::MXFP4);
            REQUIRE(binding.has_value());
            if (binding.has_value()) {
                CHECK(binding->impl == preserved);
            }
            CHECK((qreg.capabilities(Type::MXFP4) & QuantCapability::kHasCpuKernel) != 0);
        }
    }

    TEST_CASE("quantize_act_row handles subnormal q8_k, q8_0, and q8_1 blocks without UB or NaN") {
        // amax = 1e-37F gives d = amax / 127 ~= 7.87e-40F != 0 whose reciprocal 1/d overflows to +inf.
        std::vector<float> subnormal(256, 0.0F);
        subnormal[0] = 1e-37F;
        subnormal[1] = -1e-37F;
        subnormal[2] = std::numeric_limits<float>::denorm_min();
        subnormal[3] = -std::numeric_limits<float>::denorm_min();

        for (const ActFormat fmt : {ActFormat::q8_k, ActFormat::q8_0, ActFormat::q8_1}) {
            std::vector<std::byte> out(act_bytes(fmt, 256), std::byte{0xAA});
            quantize_act_row(fmt, subnormal.data(), 256, out.data());
            for (const std::byte byte : out) {
                CHECK(byte == std::byte{0});
            }
        }
    }
}
