// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <shared_mutex>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "amiom/dtype.hpp"
#include "amiom/loader/gguf.hpp"

namespace amiom {

// Unscoped bitmask flags for QuantFormatDescriptor::static_caps and
// QuantFormatRegistry::capabilities().
enum QuantCapability : std::uint8_t {
    kNone = 0,
    kRoutedExpert = 1u << 0,
    kDenseWeight = 1u << 1,
    kEngramTable = 1u << 2,
    kLosslessMxfp4 = 1u << 3,
    kHasCpuKernel = 1u << 4,
    kHasGpuKernel = 1u << 5,
};

// 1:1 mappings between gguf::Type and amiom::DataType (I64 maps to nullopt).
[[nodiscard]] std::optional<DataType> gguf_to_dtype(gguf::Type type) noexcept;
[[nodiscard]] std::optional<gguf::Type> dtype_to_gguf(DataType dt) noexcept;

struct QuantFormatDescriptor {
    gguf::Type gguf_type = gguf::Type::F32;
    std::optional<DataType> dtype{};
    std::string_view name{};
    std::uint32_t block_elems = 0;
    std::uint32_t block_bytes = 0;
    std::uint32_t alignment = 1;
    std::uint32_t static_caps = QuantCapability::kNone;

    // Throws std::invalid_argument on non-divisible k or uint64_t overflow.
    [[nodiscard]] std::uint64_t row_bytes(std::uint64_t k) const;
    [[nodiscard]] std::uint64_t slice_bytes(std::uint64_t k, std::uint64_t n) const;
};

// Opaque kernel binding so amiom_loader stays free of AVX2 and HIP headers.
struct KernelBinding {
    const void* impl = nullptr;
    std::uint32_t abi_tag = 0;
    std::string_view backend{};
};

// Thread-safe per-tensor quantization descriptor and CPU/GPU kernel registry.
class QuantFormatRegistry {
public:
    static QuantFormatRegistry& instance();

    // Registers a new descriptor. Throws std::invalid_argument on invalid geometry or
    // dtype_info() mismatch; throws std::logic_error if gguf_type is already registered.
    void register_descriptor(QuantFormatDescriptor desc);

    [[nodiscard]] std::optional<QuantFormatDescriptor> find(gguf::Type type) const;
    [[nodiscard]] std::optional<QuantFormatDescriptor> find(DataType dt) const;
    [[nodiscard]] QuantFormatDescriptor require(gguf::Type type) const;
    [[nodiscard]] std::vector<QuantFormatDescriptor> all_descriptors() const;

    // Static descriptor capabilities OR'd with dynamic kHasCpuKernel / kHasGpuKernel.
    [[nodiscard]] std::uint32_t capabilities(gguf::Type type) const;

    // Null binding.impl or unregistered gguf::Type throws std::invalid_argument;
    // duplicate registration throws std::logic_error.
    void register_cpu_kernel(gguf::Type type, KernelBinding binding);
    void unregister_cpu_kernel(gguf::Type type);
    [[nodiscard]] std::optional<KernelBinding> cpu_kernel(gguf::Type type) const;

    void register_gpu_kernel(gguf::Type type, KernelBinding binding);
    void unregister_gpu_kernel(gguf::Type type);
    [[nodiscard]] std::optional<KernelBinding> gpu_kernel(gguf::Type type) const;

private:
    QuantFormatRegistry();

    void register_builtin(QuantFormatDescriptor desc);

    mutable std::shared_mutex mutex_;
    std::vector<gguf::Type> order_;
    std::unordered_map<std::uint32_t, QuantFormatDescriptor> descriptors_;
    std::unordered_map<std::uint32_t, gguf::Type> dtype_to_gguf_;
    std::unordered_map<std::uint32_t, KernelBinding> cpu_kernels_;
    std::unordered_map<std::uint32_t, KernelBinding> gpu_kernels_;
};

// RAII guards for test/scoped kernel registration.
class ScopedCpuKernel {
public:
    ScopedCpuKernel(gguf::Type type, const KernelBinding& binding);
    ~ScopedCpuKernel();
    ScopedCpuKernel(ScopedCpuKernel&& other) noexcept;
    ScopedCpuKernel& operator=(ScopedCpuKernel&& other) noexcept;
    ScopedCpuKernel(const ScopedCpuKernel&) = delete;
    ScopedCpuKernel& operator=(const ScopedCpuKernel&) = delete;

private:
    gguf::Type type_{};
    bool active_ = false;
};

class ScopedGpuKernel {
public:
    ScopedGpuKernel(gguf::Type type, const KernelBinding& binding);
    ~ScopedGpuKernel();
    ScopedGpuKernel(ScopedGpuKernel&& other) noexcept;
    ScopedGpuKernel& operator=(ScopedGpuKernel&& other) noexcept;
    ScopedGpuKernel(const ScopedGpuKernel&) = delete;
    ScopedGpuKernel& operator=(const ScopedGpuKernel&) = delete;

private:
    gguf::Type type_{};
    bool active_ = false;
};

}  // namespace amiom
