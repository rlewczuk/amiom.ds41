// SPDX-License-Identifier: Apache-2.0

#include "amiom/loader/quant_format.hpp"

#include <mutex>
#include <stdexcept>
#include <string>

namespace amiom {

std::optional<DataType> gguf_to_dtype(gguf::Type type) noexcept {
    switch (type) {
        case gguf::Type::F32: return DataType::F32;
        case gguf::Type::F16: return DataType::F16;
        case gguf::Type::BF16: return DataType::BF16;
        case gguf::Type::I8: return DataType::I8;
        case gguf::Type::I32: return DataType::I32;
        case gguf::Type::I64: return std::nullopt;
        case gguf::Type::Q4_0: return DataType::Q4_0;
        case gguf::Type::Q4_1: return DataType::Q4_1;
        case gguf::Type::Q5_0: return DataType::Q5_0;
        case gguf::Type::Q5_1: return DataType::Q5_1;
        case gguf::Type::Q8_0: return DataType::Q8_0;
        case gguf::Type::Q8_1: return DataType::Q8_1;
        case gguf::Type::Q2_K: return DataType::Q2_K;
        case gguf::Type::Q3_K: return DataType::Q3_K;
        case gguf::Type::Q4_K: return DataType::Q4_K;
        case gguf::Type::Q5_K: return DataType::Q5_K;
        case gguf::Type::Q6_K: return DataType::Q6_K;
        case gguf::Type::Q8_K: return DataType::Q8_K;
        case gguf::Type::IQ1_S: return DataType::IQ1_S;
        case gguf::Type::IQ1_M: return DataType::IQ1_M;
        case gguf::Type::IQ2_XXS: return DataType::IQ2_XXS;
        case gguf::Type::IQ2_XS: return DataType::IQ2_XS;
        case gguf::Type::IQ2_S: return DataType::IQ2_S;
        case gguf::Type::IQ3_XXS: return DataType::IQ3_XXS;
        case gguf::Type::IQ3_S: return DataType::IQ3_S;
        case gguf::Type::IQ4_NL: return DataType::IQ4_NL;
        case gguf::Type::IQ4_XS: return DataType::IQ4_XS;
        case gguf::Type::MXFP4: return DataType::MXFP4;
    }
    return std::nullopt;
}

std::optional<gguf::Type> dtype_to_gguf(DataType dt) noexcept {
    switch (dt) {
        case DataType::F32: return gguf::Type::F32;
        case DataType::F16: return gguf::Type::F16;
        case DataType::BF16: return gguf::Type::BF16;
        case DataType::I8: return gguf::Type::I8;
        case DataType::I32: return gguf::Type::I32;
        case DataType::Q4_0: return gguf::Type::Q4_0;
        case DataType::Q4_1: return gguf::Type::Q4_1;
        case DataType::Q5_0: return gguf::Type::Q5_0;
        case DataType::Q5_1: return gguf::Type::Q5_1;
        case DataType::Q8_0: return gguf::Type::Q8_0;
        case DataType::Q8_1: return gguf::Type::Q8_1;
        case DataType::Q2_K: return gguf::Type::Q2_K;
        case DataType::Q3_K: return gguf::Type::Q3_K;
        case DataType::Q4_K: return gguf::Type::Q4_K;
        case DataType::Q5_K: return gguf::Type::Q5_K;
        case DataType::Q6_K: return gguf::Type::Q6_K;
        case DataType::Q8_K: return gguf::Type::Q8_K;
        case DataType::IQ1_S: return gguf::Type::IQ1_S;
        case DataType::IQ1_M: return gguf::Type::IQ1_M;
        case DataType::IQ2_XXS: return gguf::Type::IQ2_XXS;
        case DataType::IQ2_XS: return gguf::Type::IQ2_XS;
        case DataType::IQ2_S: return gguf::Type::IQ2_S;
        case DataType::IQ3_XXS: return gguf::Type::IQ3_XXS;
        case DataType::IQ3_S: return gguf::Type::IQ3_S;
        case DataType::IQ4_NL: return gguf::Type::IQ4_NL;
        case DataType::IQ4_XS: return gguf::Type::IQ4_XS;
        case DataType::MXFP4: return gguf::Type::MXFP4;
        case DataType::F8_E4M3:
        case DataType::F8_E5M2:
        case DataType::U8:
        case DataType::I16:
        case DataType::U16:
        case DataType::U32:
        case DataType::BOOL: return std::nullopt;
    }
    return std::nullopt;
}

std::uint64_t QuantFormatDescriptor::row_bytes(std::uint64_t k) const {
    if (block_elems == 0 || block_bytes == 0) {
        throw std::invalid_argument("QuantFormatDescriptor: invalid block geometry for " + std::string(name));
    }
    if (k % block_elems != 0) {
        throw std::invalid_argument(
            "QuantFormatDescriptor(" + std::string(name) + "): k=" + std::to_string(k) +
            " is not divisible by block_elems=" + std::to_string(block_elems));
    }
    std::uint64_t bytes = 0;
    if (__builtin_mul_overflow(k / block_elems, std::uint64_t{block_bytes}, &bytes)) {
        throw std::invalid_argument(
            "QuantFormatDescriptor(" + std::string(name) + "): row_bytes overflow for k=" + std::to_string(k));
    }
    return bytes;
}

std::uint64_t QuantFormatDescriptor::slice_bytes(std::uint64_t k, std::uint64_t n) const {
    const std::uint64_t rb = row_bytes(k);
    std::uint64_t total = 0;
    if (__builtin_mul_overflow(n, rb, &total)) {
        throw std::invalid_argument(
            "QuantFormatDescriptor(" + std::string(name) + "): slice_bytes overflow for k=" + std::to_string(k) +
            ", n=" + std::to_string(n));
    }
    return total;
}

namespace {

void validate_descriptor(const QuantFormatDescriptor& desc) {
    if (desc.block_elems == 0 || desc.block_bytes == 0 || desc.alignment == 0) {
        throw std::invalid_argument("QuantFormatRegistry: block_elems, block_bytes, and alignment must be positive");
    }
    if (desc.dtype.has_value()) {
        const DTypeInfo& dt = dtype_info(*desc.dtype);
        if (desc.block_elems != dt.block_elements || desc.block_bytes != dt.block_bytes ||
            desc.alignment != dt.alignment) {
            throw std::invalid_argument(
                "QuantFormatRegistry: geometry mismatch with dtype_info(" + std::string(dt.name) + ")");
        }
    }
}

QuantFormatDescriptor make_mapped(gguf::Type type, std::uint32_t static_caps) {
    const auto dt = gguf_to_dtype(type);
    const auto tr = gguf::traits(type);
    const std::string_view name = gguf::type_name(type);
    if (dt.has_value()) {
        const DTypeInfo& info = dtype_info(*dt);
        return {
            .gguf_type = type,
            .dtype = dt,
            .name = name,
            .block_elems = static_cast<std::uint32_t>(info.block_elements),
            .block_bytes = static_cast<std::uint32_t>(info.block_bytes),
            .alignment = static_cast<std::uint32_t>(info.alignment),
            .static_caps = static_caps,
        };
    }
    return {
        .gguf_type = type,
        .dtype = std::nullopt,
        .name = name,
        .block_elems = tr.block_elems,
        .block_bytes = tr.block_bytes,
        .alignment = tr.block_bytes,
        .static_caps = static_caps,
    };
}

}  // namespace

QuantFormatRegistry::QuantFormatRegistry() {
    using enum gguf::Type;
    constexpr auto kExp = QuantCapability::kRoutedExpert;
    constexpr auto kDense = QuantCapability::kDenseWeight;
    constexpr auto kEng = QuantCapability::kEngramTable;
    constexpr auto kMxfp4 = QuantCapability::kLosslessMxfp4;

    // Scalar & native types
    register_builtin(make_mapped(F32, kDense));
    register_builtin(make_mapped(F16, kDense));
    register_builtin(make_mapped(BF16, kDense | kEng));
    register_builtin(make_mapped(I8, kEng));
    register_builtin(make_mapped(I32, QuantCapability::kNone));
    register_builtin(make_mapped(I64, QuantCapability::kNone));

    // Legacy / simple GGML quants
    register_builtin(make_mapped(Q4_0, kExp));
    register_builtin(make_mapped(Q4_1, kExp));
    register_builtin(make_mapped(Q5_0, kExp));
    register_builtin(make_mapped(Q5_1, kExp));
    register_builtin(make_mapped(Q8_0, kExp | kDense | kEng));
    register_builtin(make_mapped(Q8_1, kExp));

    // K-quants
    register_builtin(make_mapped(Q2_K, kExp));
    register_builtin(make_mapped(Q3_K, kExp));
    register_builtin(make_mapped(Q4_K, kExp));
    register_builtin(make_mapped(Q5_K, kExp | kEng));
    register_builtin(make_mapped(Q6_K, kExp | kDense | kEng));
    register_builtin(make_mapped(Q8_K, kExp));

    // I-quants
    register_builtin(make_mapped(IQ1_S, kExp));
    register_builtin(make_mapped(IQ1_M, kExp));
    register_builtin(make_mapped(IQ2_XXS, kExp));
    register_builtin(make_mapped(IQ2_XS, kExp));
    register_builtin(make_mapped(IQ2_S, kExp));
    register_builtin(make_mapped(IQ3_XXS, kExp));
    register_builtin(make_mapped(IQ3_S, kExp));
    register_builtin(make_mapped(IQ4_NL, kExp | kEng));
    register_builtin(make_mapped(IQ4_XS, kExp));

    // Lossless MXFP4
    register_builtin(make_mapped(MXFP4, kExp | kMxfp4));
}

void QuantFormatRegistry::register_builtin(QuantFormatDescriptor desc) {
    validate_descriptor(desc);
    const auto key = static_cast<std::uint32_t>(desc.gguf_type);
    descriptors_.emplace(key, desc);
    if (desc.dtype.has_value()) {
        dtype_to_gguf_.emplace(static_cast<std::uint32_t>(*desc.dtype), desc.gguf_type);
    }
    order_.push_back(desc.gguf_type);
}

QuantFormatRegistry& QuantFormatRegistry::instance() {
    static QuantFormatRegistry registry;
    return registry;
}

void QuantFormatRegistry::register_descriptor(QuantFormatDescriptor desc) {
    validate_descriptor(desc);
    const auto key = static_cast<std::uint32_t>(desc.gguf_type);
    const std::unique_lock lock(mutex_);
    if (descriptors_.contains(key)) {
        throw std::logic_error(
            "QuantFormatRegistry: descriptor already registered for gguf::Type " + std::to_string(key));
    }
    descriptors_.emplace(key, desc);
    if (desc.dtype.has_value()) {
        dtype_to_gguf_.emplace(static_cast<std::uint32_t>(*desc.dtype), desc.gguf_type);
    }
    order_.push_back(desc.gguf_type);
}

std::optional<QuantFormatDescriptor> QuantFormatRegistry::find(gguf::Type type) const {
    const std::shared_lock lock(mutex_);
    const auto it = descriptors_.find(static_cast<std::uint32_t>(type));
    if (it == descriptors_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::optional<QuantFormatDescriptor> QuantFormatRegistry::find(DataType dt) const {
    const std::shared_lock lock(mutex_);
    const auto dt_it = dtype_to_gguf_.find(static_cast<std::uint32_t>(dt));
    if (dt_it == dtype_to_gguf_.end()) {
        return std::nullopt;
    }
    const auto it = descriptors_.find(static_cast<std::uint32_t>(dt_it->second));
    if (it == descriptors_.end()) {
        return std::nullopt;
    }
    return it->second;
}

QuantFormatDescriptor QuantFormatRegistry::require(gguf::Type type) const {
    const auto found = find(type);
    if (!found.has_value()) {
        throw std::invalid_argument(
            "QuantFormatRegistry: unknown gguf::Type " + std::to_string(static_cast<std::uint32_t>(type)));
    }
    return *found;
}

std::vector<QuantFormatDescriptor> QuantFormatRegistry::all_descriptors() const {
    const std::shared_lock lock(mutex_);
    std::vector<QuantFormatDescriptor> out;
    out.reserve(order_.size());
    for (const gguf::Type t : order_) {
        out.push_back(descriptors_.at(static_cast<std::uint32_t>(t)));
    }
    return out;
}

std::uint32_t QuantFormatRegistry::capabilities(gguf::Type type) const {
    const std::shared_lock lock(mutex_);
    const auto key = static_cast<std::uint32_t>(type);
    const auto it = descriptors_.find(key);
    if (it == descriptors_.end()) {
        return QuantCapability::kNone;
    }
    std::uint32_t caps = it->second.static_caps;
    if (cpu_kernels_.contains(key)) {
        caps |= QuantCapability::kHasCpuKernel;
    }
    if (gpu_kernels_.contains(key)) {
        caps |= QuantCapability::kHasGpuKernel;
    }
    return caps;
}

void QuantFormatRegistry::register_cpu_kernel(gguf::Type type, KernelBinding binding) {
    if (binding.impl == nullptr) {
        throw std::invalid_argument("QuantFormatRegistry::register_cpu_kernel: impl must not be null");
    }
    const auto key = static_cast<std::uint32_t>(type);
    const std::unique_lock lock(mutex_);
    if (!descriptors_.contains(key)) {
        throw std::invalid_argument(
            "QuantFormatRegistry::register_cpu_kernel: unknown gguf::Type " + std::to_string(key));
    }
    if (cpu_kernels_.contains(key)) {
        throw std::logic_error(
            "QuantFormatRegistry::register_cpu_kernel: CPU kernel already registered for " +
            std::string(descriptors_.at(key).name));
    }
    cpu_kernels_.emplace(key, binding);
}

void QuantFormatRegistry::unregister_cpu_kernel(gguf::Type type) {
    const std::unique_lock lock(mutex_);
    cpu_kernels_.erase(static_cast<std::uint32_t>(type));
}

std::optional<KernelBinding> QuantFormatRegistry::cpu_kernel(gguf::Type type) const {
    const std::shared_lock lock(mutex_);
    const auto it = cpu_kernels_.find(static_cast<std::uint32_t>(type));
    if (it == cpu_kernels_.end()) {
        return std::nullopt;
    }
    return it->second;
}

void QuantFormatRegistry::register_gpu_kernel(gguf::Type type, KernelBinding binding) {
    if (binding.impl == nullptr) {
        throw std::invalid_argument("QuantFormatRegistry::register_gpu_kernel: impl must not be null");
    }
    const auto key = static_cast<std::uint32_t>(type);
    const std::unique_lock lock(mutex_);
    if (!descriptors_.contains(key)) {
        throw std::invalid_argument(
            "QuantFormatRegistry::register_gpu_kernel: unknown gguf::Type " + std::to_string(key));
    }
    if (gpu_kernels_.contains(key)) {
        throw std::logic_error(
            "QuantFormatRegistry::register_gpu_kernel: GPU kernel already registered for " +
            std::string(descriptors_.at(key).name));
    }
    gpu_kernels_.emplace(key, binding);
}

void QuantFormatRegistry::unregister_gpu_kernel(gguf::Type type) {
    const std::unique_lock lock(mutex_);
    gpu_kernels_.erase(static_cast<std::uint32_t>(type));
}

std::optional<KernelBinding> QuantFormatRegistry::gpu_kernel(gguf::Type type) const {
    const std::shared_lock lock(mutex_);
    const auto it = gpu_kernels_.find(static_cast<std::uint32_t>(type));
    if (it == gpu_kernels_.end()) {
        return std::nullopt;
    }
    return it->second;
}

ScopedCpuKernel::ScopedCpuKernel(gguf::Type type, const KernelBinding& binding) : type_(type), active_(true) {
    QuantFormatRegistry::instance().register_cpu_kernel(type_, binding);
}

ScopedCpuKernel::~ScopedCpuKernel() {
    if (active_) {
        QuantFormatRegistry::instance().unregister_cpu_kernel(type_);
    }
}

ScopedCpuKernel::ScopedCpuKernel(ScopedCpuKernel&& other) noexcept :
    type_(other.type_), active_(std::exchange(other.active_, false)) {}

ScopedCpuKernel& ScopedCpuKernel::operator=(ScopedCpuKernel&& other) noexcept {
    if (this != &other) {
        if (active_) {
            QuantFormatRegistry::instance().unregister_cpu_kernel(type_);
        }
        type_ = other.type_;
        active_ = std::exchange(other.active_, false);
    }
    return *this;
}

ScopedGpuKernel::ScopedGpuKernel(gguf::Type type, const KernelBinding& binding) : type_(type), active_(true) {
    QuantFormatRegistry::instance().register_gpu_kernel(type_, binding);
}

ScopedGpuKernel::~ScopedGpuKernel() {
    if (active_) {
        QuantFormatRegistry::instance().unregister_gpu_kernel(type_);
    }
}

ScopedGpuKernel::ScopedGpuKernel(ScopedGpuKernel&& other) noexcept :
    type_(other.type_), active_(std::exchange(other.active_, false)) {}

ScopedGpuKernel& ScopedGpuKernel::operator=(ScopedGpuKernel&& other) noexcept {
    if (this != &other) {
        if (active_) {
            QuantFormatRegistry::instance().unregister_gpu_kernel(type_);
        }
        type_ = other.type_;
        active_ = std::exchange(other.active_, false);
    }
    return *this;
}

}  // namespace amiom
