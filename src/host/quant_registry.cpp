// SPDX-License-Identifier: Apache-2.0

#include "amiom/host/quant_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

#include "amiom/bf16.hpp"
#include "amiom/loader/quant_format.hpp"
#include "host/mxfp4_avx2.hpp"
#include "host/quant_i.hpp"
#include "host/quant_k.hpp"
#include "host/quant_legacy.hpp"
#include "host/quant_ud.hpp"

namespace amiom::host {

namespace {

constexpr std::size_t kQ8_KBlockBytes = 292;  // 4 B float d + 256 B int8 qs + 32 B int16 bsums
constexpr std::size_t kQ8_0BlockBytes = 34;   // 2 B fp16 d + 32 B int8 qs
constexpr std::size_t kQ8_1BlockBytes = 36;   // 2 B fp16 d + 2 B fp16 s + 32 B int8 qs

std::uint32_t fp32_to_bits(float f) noexcept {
    std::uint32_t b = 0;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

float fp32_from_bits(std::uint32_t b) noexcept {
    float f = 0.0F;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

// IEEE 754 binary32 -> binary16 (round-to-nearest-even), matching ggml_compute_fp32_to_fp16.
std::uint16_t fp32_to_fp16(float f) noexcept {
    constexpr float kScaleToInf = 0x1.0p+112F;
    constexpr float kScaleToZero = 0x1.0p-110F;
    float base = (std::fabs(f) * kScaleToInf) * kScaleToZero;

    const std::uint32_t w = fp32_to_bits(f);
    const std::uint32_t shl1_w = w + w;
    const std::uint32_t sign = w & 0x80000000U;
    std::uint32_t bias = shl1_w & 0xFF000000U;
    if (bias < 0x71000000U) {
        bias = 0x71000000U;
    }

    base = fp32_from_bits((bias >> 1U) + 0x07800000U) + base;
    const std::uint32_t bits = fp32_to_bits(base);
    const std::uint32_t exp_bits = (bits >> 13U) & 0x00007C00U;
    const std::uint32_t mantissa_bits = bits & 0x00000FFFU;
    const std::uint32_t nonsign = exp_bits + mantissa_bits;
    return static_cast<std::uint16_t>((sign >> 16U) | (shl1_w > 0xFF000000U ? 0x7E00U : nonsign));
}

int nearest_int_ggml(float fval) noexcept {
    const float val = fval + 12582912.0F;
    std::int32_t i = 0;
    std::memcpy(&i, &val, sizeof(i));
    return (i & 0x007FFFFF) - 0x00400000;
}

void check_k(ActFormat fmt, int k, const char* who) {
    const int blk = act_block_elems(fmt);
    if (blk == 0) {
        throw std::invalid_argument(std::string(who) + ": unknown ActFormat");
    }
    if (k < 0 || k % blk != 0) {
        throw std::invalid_argument(
            std::string(who) + ": k=" + std::to_string(k) + " must be a non-negative multiple of " +
            std::to_string(blk));
    }
}

void validate_kernel(const QuantKernel& kernel) {
    if (kernel.matmul_rows == nullptr) {
        throw std::invalid_argument("QuantRegistry::register_kernel: matmul_rows must not be null");
    }
    if (kernel.col_block < 1) {
        throw std::invalid_argument("QuantRegistry::register_kernel: col_block must be positive");
    }
    if (kernel.min_k_multiple < 1) {
        throw std::invalid_argument("QuantRegistry::register_kernel: min_k_multiple must be positive");
    }
}

void quantize_bf16_row(const float* x, int k, std::byte* out) noexcept {
    auto* dst = reinterpret_cast<BFloat16*>(out);
    for (int i = 0; i < k; ++i) {
        dst[i] = BFloat16::from_float_rne(x[i]);
    }
}

// Matches ggml's quantize_row_q8_K_ref layout and rounding (and zeroes bsums on all-zero blocks).
void quantize_q8_k(const float* x, int k, std::byte* out) noexcept {
    const int nb = k / 256;
    for (int i = 0; i < nb; ++i) {
        const float* src = x + std::ptrdiff_t{256} * i;
        std::byte* dst = out + static_cast<std::size_t>(i) * kQ8_KBlockBytes;

        float max_val = 0.0F;
        float amax = 0.0F;
        for (int j = 0; j < 256; ++j) {
            const float ax = std::fabs(src[j]);
            if (ax > amax) {
                amax = ax;
                max_val = src[j];
            }
        }
        if (amax == 0.0F) {
            std::memset(dst, 0, kQ8_KBlockBytes);
            continue;
        }
        const float iscale = -127.0F / max_val;
        if (!std::isfinite(iscale)) {
            std::memset(dst, 0, kQ8_KBlockBytes);
            continue;
        }
        const float d = 1.0F / iscale;
        std::memcpy(dst, &d, sizeof(d));
        auto* qs = reinterpret_cast<std::int8_t*>(dst + 4);
        for (int j = 0; j < 256; ++j) {
            const int v = nearest_int_ggml(iscale * src[j]);
            qs[j] = static_cast<std::int8_t>(std::clamp(v, -128, 127));
        }
        for (int j = 0; j < 16; ++j) {
            int sum = 0;
            for (int ii = 0; ii < 16; ++ii) {
                sum += qs[j * 16 + ii];
            }
            const auto bsum = static_cast<std::int16_t>(sum);
            std::memcpy(dst + 260 + static_cast<std::size_t>(j) * sizeof(bsum), &bsum, sizeof(bsum));
        }
    }
}

void quantize_q8_0(const float* x, int k, std::byte* out) noexcept {
    const int nb = k / 32;
    for (int i = 0; i < nb; ++i) {
        const float* src = x + std::ptrdiff_t{32} * i;
        float amax = 0.0F;
        for (int j = 0; j < 32; ++j) {
            amax = std::max(amax, std::fabs(src[j]));
        }
        const float d = amax / 127.0F;
        const float id = d != 0.0F ? 1.0F / d : 0.0F;
        std::byte* dst = out + static_cast<std::size_t>(i) * kQ8_0BlockBytes;
        if (d == 0.0F || !std::isfinite(id)) {
            std::memset(dst, 0, kQ8_0BlockBytes);
            continue;
        }
        const std::uint16_t d16 = fp32_to_fp16(d);
        std::memcpy(dst, &d16, sizeof(d16));
        auto* qs = reinterpret_cast<std::int8_t*>(dst + 2);
        for (int j = 0; j < 32; ++j) {
            const int q = static_cast<int>(std::roundf(src[j] * id));
            qs[j] = static_cast<std::int8_t>(std::clamp(q, -127, 127));
        }
    }
}

void quantize_q8_1(const float* x, int k, std::byte* out) noexcept {
    const int nb = k / 32;
    for (int i = 0; i < nb; ++i) {
        const float* src = x + std::ptrdiff_t{32} * i;
        float amax = 0.0F;
        for (int j = 0; j < 32; ++j) {
            amax = std::max(amax, std::fabs(src[j]));
        }
        const float d = amax / 127.0F;
        const float id = d != 0.0F ? 1.0F / d : 0.0F;
        std::byte* dst = out + static_cast<std::size_t>(i) * kQ8_1BlockBytes;
        if (d == 0.0F || !std::isfinite(id)) {
            std::memset(dst, 0, kQ8_1BlockBytes);
            continue;
        }
        auto* qs = reinterpret_cast<std::int8_t*>(dst + 4);
        std::int32_t sum = 0;
        for (int j = 0; j < 32; ++j) {
            const int q = std::clamp(static_cast<int>(std::roundf(src[j] * id)), -127, 127);
            qs[j] = static_cast<std::int8_t>(q);
            sum += q;
        }
        const std::uint16_t d16 = fp32_to_fp16(d);
        const std::uint16_t s16 = fp32_to_fp16(d * static_cast<float>(sum));
        std::memcpy(dst, &d16, sizeof(d16));
        std::memcpy(dst + 2, &s16, sizeof(s16));
    }
}

// Baseline-TU static registrar: populates QuantFormatRegistry's CPU kernel bindings on startup.
const bool kAutoRegisterHostKernels = [] {
    (void)QuantRegistry::instance();
    return true;
}();

}  // namespace

std::size_t act_bytes(ActFormat fmt, int k) {
    check_k(fmt, k, "act_bytes");
    switch (fmt) {
        case ActFormat::bf16_act_quant: return static_cast<std::size_t>(k) * sizeof(BFloat16);
        case ActFormat::q8_k: return static_cast<std::size_t>(k / 256) * kQ8_KBlockBytes;
        case ActFormat::q8_0: return static_cast<std::size_t>(k / 32) * kQ8_0BlockBytes;
        case ActFormat::q8_1: return static_cast<std::size_t>(k / 32) * kQ8_1BlockBytes;
    }
    throw std::invalid_argument("act_bytes: unknown ActFormat");
}

void quantize_act_row(ActFormat fmt, const float* x, int k, std::byte* out) {
    check_k(fmt, k, "quantize_act_row");
    if (k == 0) {
        return;
    }
    switch (fmt) {
        case ActFormat::bf16_act_quant: quantize_bf16_row(x, k, out); return;
        case ActFormat::q8_k: quantize_q8_k(x, k, out); return;
        case ActFormat::q8_0: quantize_q8_0(x, k, out); return;
        case ActFormat::q8_1: quantize_q8_1(x, k, out); return;
    }
    throw std::invalid_argument("quantize_act_row: unknown ActFormat");
}

QuantRegistry::QuantRegistry() {
    (void)kAutoRegisterHostKernels;
    register_kernel(
        QuantKernel{
            .type = gguf::Type::MXFP4,
            .act_format = ActFormat::bf16_act_quant,
            .col_block = 32,
            .min_k_multiple = 32,
            .workspace_bytes = detail::mxfp4::kWorkspaceBytes,
            .missing_cpu_feature = &missing_avx2_feature,
            .matmul_rows = &detail::mxfp4::block_matmul_rows,
        });
    detail::register_quant_ud_kernels(*this);
    detail::register_quant_i_kernels(*this);
    detail::register_quant_k_kernels(*this);
    detail::register_quant_legacy_kernels(*this);
}

QuantRegistry& QuantRegistry::instance() {
    static QuantRegistry reg;
    return reg;
}

void QuantRegistry::register_kernel(QuantKernel kernel) {
    validate_kernel(kernel);
    const std::unique_lock lock(mutex_);
    if (kernels_.contains(kernel.type)) {
        throw std::logic_error(
            "QuantRegistry::register_kernel: " + std::string(gguf::type_name(kernel.type)) + " is already registered");
    }
    auto [it, inserted] = kernels_.emplace(kernel.type, kernel);
    (void)inserted;
    auto& qreg = QuantFormatRegistry::instance();
    if (qreg.find(kernel.type).has_value()) {
        try {
            qreg.register_cpu_kernel(kernel.type, KernelBinding{&it->second, kHostCpuKernelAbiTag, "avx2"});
        } catch (...) {
            kernels_.erase(it);
            throw;
        }
    }
}

void QuantRegistry::unregister_kernel(gguf::Type type) {
    const std::unique_lock lock(mutex_);
    if (kernels_.erase(type) > 0) {
        QuantFormatRegistry::instance().unregister_cpu_kernel(type);
    }
}

const QuantKernel* QuantRegistry::find(gguf::Type type) const {
    const std::shared_lock lock(mutex_);
    const auto it = kernels_.find(type);
    return it == kernels_.end() ? nullptr : &it->second;
}

const QuantKernel& QuantRegistry::require(gguf::Type type) const {
    const QuantKernel* k = find(type);
    if (k == nullptr) {
        throw std::runtime_error(
            "QuantRegistry: unsupported GGML quant type " + std::string(gguf::type_name(type)) +
            " (no CPU kernel registered)");
    }
    if (k->missing_cpu_feature != nullptr) {
        if (const char* missing = k->missing_cpu_feature(cpu_features())) {
            throw std::runtime_error(
                "QuantRegistry: GGML quant type " + std::string(gguf::type_name(type)) + " requires " + missing +
                ", which this CPU lacks");
        }
    }
    return *k;
}

ScopedRegistration::ScopedRegistration(QuantKernel kernel) : type_(kernel.type) {
    validate_kernel(kernel);
    auto& reg = QuantRegistry::instance();
    if (const QuantKernel* existing = reg.find(type_)) {
        previous_ = *existing;
        reg.unregister_kernel(type_);
    }
    try {
        reg.register_kernel(kernel);
    } catch (...) {
        if (previous_.has_value()) {
            reg.register_kernel(*previous_);
        }
        throw;
    }
}

ScopedRegistration::~ScopedRegistration() {
    try {
        auto& reg = QuantRegistry::instance();
        reg.unregister_kernel(type_);
        if (previous_.has_value()) {
            reg.register_kernel(*previous_);
        }
    } catch (...) {  // NOLINT(bugprone-empty-catch): destructor must not throw
    }
}

}  // namespace amiom::host
