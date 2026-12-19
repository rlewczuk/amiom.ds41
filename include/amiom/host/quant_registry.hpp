// SPDX-License-Identifier: Apache-2.0

// Per-type Zen-2 AVX2 CPU quantization kernel registry, wired in lockstep into
// amiom::QuantFormatRegistry. QuantMatmulArgs and QuantKernel hold only PODs and
// raw pointers so ISA-flagged kernel TUs never instantiate std:: templates or emit
// dynamic initializers.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <shared_mutex>
#include <unordered_map>

#include "amiom/host/cpu_features.hpp"
#include "amiom/loader/gguf.hpp"

namespace amiom::host {

// ABI tag ("AMHK") stored in amiom::KernelBinding::abi_tag for QuantKernel* bindings.
inline constexpr std::uint32_t kHostCpuKernelAbiTag = 0x414D484Bu;

// Activation representation shared across compatible weight kernels.
enum class ActFormat : std::uint8_t {
    bf16_act_quant,  // MXFP4: 32 elements / block, 2 B per element (RNE BF16)
    q8_k,            // I-quants & K-quants: 256 elements / block, 292 B per block (block_q8_K)
    q8_0,            // Q8_0: 32 elements / block, 34 B per block (block_q8_0)
    q8_1,            // Q4_1/Q5_1: 32 elements / block, 36 B per block (block_q8_1)
};

inline constexpr std::size_t kActFormats = 4;

// Elements per quantization block for fmt.
[[nodiscard]] constexpr int act_block_elems(ActFormat fmt) noexcept {
    switch (fmt) {
        case ActFormat::bf16_act_quant:
        case ActFormat::q8_0:
        case ActFormat::q8_1: return 32;
        case ActFormat::q8_k: return 256;
    }
    return 0;
}

// Bytes of one quantized activation row of k floats. Throws std::invalid_argument if k < 0 or
// not a multiple of act_block_elems(fmt).
[[nodiscard]] std::size_t act_bytes(ActFormat fmt, int k);

// Quantizes one row of k fp32 activations into out (must hold act_bytes(fmt, k) bytes).
// Throws std::invalid_argument if k < 0 or not a multiple of act_block_elems(fmt).
void quantize_act_row(ActFormat fmt, const float* x, int k, std::byte* out);

// POD arguments for a registered matmul_rows kernel: computes y[r][0 .. c1 - c0) = W[c0:c1] * x[r]
// (or adds into y[r] when accumulate is true) for r in [0, n_rows).
struct QuantMatmulArgs {
    const void* weights;    // row 0 of the [N, K] weight matrix
    std::size_t row_bytes;  // byte stride between weight rows
    int n_k;                // inner dimension K
    int c0;                 // first output column (weight row)
    int c1;                 // exclusive end output column
    int n_rows;             // number of activation rows
    const void* const* x;   // x[r]: row r in the kernel's ActFormat
    float* const* y;        // y[r][c - c0]: row r's output for column c
    bool accumulate;        // add to y instead of overwriting
    void* workspace;        // workspace_bytes, 64-byte aligned, per worker (may be null if 0)
};

// POD descriptor for one GGML weight quantization kernel.
struct QuantKernel {
    gguf::Type type;
    ActFormat act_format;
    int col_block;                // output columns per sweep unit (> 0)
    int min_k_multiple;           // required divisibility of K (> 0)
    std::size_t workspace_bytes;  // per-worker 64 B-aligned scratch needed by matmul_rows
    const char* (*missing_cpu_feature)(const CpuFeatures&) noexcept;
    void (*matmul_rows)(const QuantMatmulArgs&);
};

// Thread-safe CPU quantization kernel registry wired in lockstep into
// amiom::QuantFormatRegistry::instance() (kHasCpuKernel / cpu_kernel()).
class QuantRegistry {
public:
    static QuantRegistry& instance();

    // Registers kernel for kernel.type and mirrors it into QuantFormatRegistry::register_cpu_kernel().
    // Throws std::invalid_argument if matmul_rows is null, col_block < 1, or min_k_multiple < 1.
    // Throws std::logic_error if kernel.type is already registered.
    void register_kernel(QuantKernel kernel);

    // Removes any registration for type from both QuantRegistry and QuantFormatRegistry.
    void unregister_kernel(gguf::Type type);

    // Returns the registered kernel for type, or nullptr if unregistered.
    [[nodiscard]] const QuantKernel* find(gguf::Type type) const;

    // Returns the registered kernel for type after verifying CPU features.
    // Throws std::runtime_error naming the type if unregistered, or naming both the type and
    // missing CPU feature if cpu_features() (respecting ScopedCpuFeatures) lacks a required ISA.
    [[nodiscard]] const QuantKernel& require(gguf::Type type) const;

private:
    QuantRegistry();

    mutable std::shared_mutex mutex_;
    std::unordered_map<gguf::Type, QuantKernel> kernels_;
};

// RAII guard for tests: registers kernel for its lifetime, restoring any prior registration
// (in both QuantRegistry and QuantFormatRegistry) on destruction.
class ScopedRegistration {
public:
    explicit ScopedRegistration(QuantKernel kernel);
    ~ScopedRegistration();
    ScopedRegistration(const ScopedRegistration&) = delete;
    ScopedRegistration& operator=(const ScopedRegistration&) = delete;

private:
    gguf::Type type_;
    std::optional<QuantKernel> previous_;
};

}  // namespace amiom::host
