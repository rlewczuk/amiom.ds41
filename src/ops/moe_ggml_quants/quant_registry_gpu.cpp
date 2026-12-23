// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "amiom/loader/quant_format.hpp"
#include "amiom/ops/moe_ggml_quants.hpp"
#include "amiom/ops/moe_mxfp4.hpp"
#include "ops/moe_ggml_quants/moe_ggml_quants_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace {

[[nodiscard]] std::byte* slice_ptr_local(Tensor& scratch, std::size_t offset) noexcept {
    return scratch.data() + offset;
}

// --- MXFP4 delegation adapter (zero duplicate MXFP4 kernel; delegates to OP-MOE-MXFP4) ---

void mxfp4_reg_gemm(const Tensor& x, const Tensor& w, Tensor& out, Tensor* scratch, Stream& stream) {
    mxfp4_gemm(x, w, out, scratch, &stream);
}

void mxfp4_reg_grouped_gemm(
    const Tensor& x_sorted,
    const Tensor& w_stacked,
    const Tensor& expert_offsets,
    Tensor& out,
    Tensor* scratch,
    Stream& stream) {
    mxfp4_grouped_gemm(x_sorted, w_stacked, expert_offsets, out, scratch, &stream);
}

std::size_t mxfp4_reg_workspace_bytes(std::size_t max_rows, std::size_t n, std::size_t k, std::size_t num_experts) {
    if (num_experts == 0u) {
        return mxfp4_gemm_workspace_bytes(max_rows, n, k);
    }
    const std::size_t grouped = mxfp4_grouped_gemm_workspace_bytes(max_rows, n, k, num_experts);
    if (num_experts == 1u) {
        return std::max(grouped, mxfp4_gemm_workspace_bytes(max_rows, n, k));
    }
    return grouped;
}

const GpuQuantKernelOps kBuiltinMxfp4Ops = {
    .gemm = &mxfp4_reg_gemm,
    .grouped_gemm = &mxfp4_reg_grouped_gemm,
    .fused_gate_up_swiglu = nullptr,
    .workspace_bytes = &mxfp4_reg_workspace_bytes,
};

// --- Templated GGML GPU kernel adapters for the 8 non-MXFP4 formats ---

template <detail::GgmlQuantKind Kind, DataType DT>
void ggml_reg_gemm(const Tensor& x, const Tensor& w, Tensor& out, Tensor* scratch, Stream& stream) {
    const auto x_meta = detail::extract_meta(x);
    const auto w_meta = detail::extract_meta(w);
    const auto out_meta = detail::extract_meta(out);
    const auto scratch_meta = (scratch != nullptr) ? detail::extract_meta(*scratch) : detail::MoeGgmlTensorMeta{};

    const detail::QuantGemmValidated v = detail::validate_quant_gemm_inputs(
        x_meta, w_meta, &out_meta, scratch != nullptr ? &scratch_meta : nullptr, &stream.device());
    if (v.w_dtype != DT) {
        throw std::invalid_argument(
            "amiom::ops::quant_gemm: weight dtype mismatch in GGML kernel binding, expected " +
            std::string(dtype_name(DT)) + ", got " + std::string(dtype_name(v.w_dtype)));
    }

    const detail::MoeGgmlGemmBackend backend = detail::select_ggml_gemm_backend(v.m, v.n, v.k);
    if (backend == detail::MoeGgmlGemmBackend::Empty) {
        return;
    }

    amiom::detail::ScopedDevice scoped(x.device().ordinal());
    if (backend == detail::MoeGgmlGemmBackend::ZeroOut) {
        AMIOM_HIP_CHECK(hipMemsetAsync(out.data(), 0, out.byte_size(), stream.raw()));
        return;
    }

    if (backend == detail::MoeGgmlGemmBackend::DecodeGemv) {
        detail::launch_ggml_gemm_decode_kernel(
            Kind, x.data(), w.data(), out.data(), v.out_dtype, v.m, v.n, v.k, stream.raw());
    } else {
        detail::launch_ggml_gemm_wmma_kernel(
            Kind, x.data(), w.data(), out.data(), v.out_dtype, v.m, v.n, v.k, stream.raw());
    }
}

template <detail::GgmlQuantKind Kind, DataType DT>
std::size_t ggml_reg_workspace_bytes(std::size_t max_rows, std::size_t n, std::size_t k, std::size_t num_experts) {
    const std::size_t block_elems = dtype_info(DT).block_elements;
    if (k % block_elems != 0u) {
        throw std::invalid_argument(
            "amiom::ops::quant_gemm_workspace_bytes: k (" + std::to_string(k) + ") must be divisible by " +
            std::to_string(block_elems) + " for " + std::string(dtype_name(DT)));
    }
    if (num_experts == 0u || max_rows == 0u || n == 0u || k == 0u) {
        return 0u;
    }
    return detail::compute_ggml_grouped_scratch_layout(max_rows, n, k, num_experts, block_elems, false).total_bytes;
}

template <detail::GgmlQuantKind Kind, DataType DT>
std::size_t ggml_reg_fused_workspace_bytes(
    std::size_t max_rows, std::size_t n, std::size_t k, std::size_t num_experts) {
    const std::size_t block_elems = dtype_info(DT).block_elements;
    if (k % block_elems != 0u) {
        throw std::invalid_argument(
            "amiom::ops::quant_gemm_workspace_bytes: k (" + std::to_string(k) + ") must be divisible by " +
            std::to_string(block_elems) + " for " + std::string(dtype_name(DT)));
    }
    if (num_experts == 0u || max_rows == 0u || n == 0u || k == 0u) {
        return 0u;
    }
    return detail::compute_ggml_grouped_scratch_layout(max_rows, n, k, num_experts, block_elems, true).total_bytes;
}

template <detail::GgmlQuantKind Kind, DataType DT>
void ggml_reg_grouped_gemm(
    const Tensor& x_sorted,
    const Tensor& w_stacked,
    const Tensor& expert_offsets,
    Tensor& out,
    Tensor* scratch,
    Stream& stream) {
    const auto x_meta = detail::extract_meta(x_sorted);
    const auto w_meta = detail::extract_meta(w_stacked);
    const auto off_meta = detail::extract_meta(expert_offsets);
    const auto out_meta = detail::extract_meta(out);
    const auto scratch_meta = (scratch != nullptr) ? detail::extract_meta(*scratch) : detail::MoeGgmlTensorMeta{};

    const detail::QuantGroupedGemmValidated v = detail::validate_ggml_grouped_gemm_inputs(
        x_meta,
        w_meta,
        off_meta,
        out_meta,
        scratch != nullptr ? &scratch_meta : nullptr,
        DT,
        &stream.device(),
        "amiom::ops::ggml_grouped_gemm");

    if (v.s == 0u || v.n == 0u || v.e == 0u) {
        return;
    }

    Device& dev = x_sorted.device();
    amiom::detail::ScopedDevice scoped(dev.ordinal());
    if (v.k == 0u) {
        AMIOM_HIP_CHECK(hipMemsetAsync(out.data(), 0, out.byte_size(), stream.raw()));
        return;
    }

    const detail::GgmlGroupedScratchLayout sl =
        detail::compute_ggml_grouped_scratch_layout(v.s, v.n, v.k, v.e, dtype_info(DT).block_elements, false);
    Tensor owned_scratch;
    Tensor* ws = scratch;
    if (ws == nullptr) {
        owned_scratch = create_device_tensor(Shape{sl.worklist_bytes}, DataType::U8, dev);
        ws = &owned_scratch;
    }

    auto* tile_counts = reinterpret_cast<std::uint32_t*>(slice_ptr_local(*ws, sl.tile_counts_off));
    auto* small_tiles = reinterpret_cast<detail::GgmlGroupedTile*>(slice_ptr_local(*ws, sl.small_tiles_off));
    auto* wmma_tiles = reinterpret_cast<detail::GgmlGroupedTile*>(slice_ptr_local(*ws, sl.wmma_tiles_off));

    detail::launch_ggml_build_grouped_worklist_kernel(
        expert_offsets.data_as<std::int32_t>(), v.e, v.s, tile_counts, small_tiles, wmma_tiles, stream.raw());

    detail::launch_ggml_grouped_small_kernel(
        Kind,
        x_sorted.data(),
        w_stacked.data(),
        tile_counts,
        small_tiles,
        sl.max_small_tiles,
        out.data(),
        v.out_dtype,
        v.n,
        v.k,
        stream.raw());

    detail::launch_ggml_grouped_wmma_kernel(
        Kind,
        x_sorted.data(),
        w_stacked.data(),
        tile_counts,
        wmma_tiles,
        sl.max_wmma_tiles,
        out.data(),
        v.out_dtype,
        v.n,
        v.k,
        stream.raw());
}

template <detail::GgmlQuantKind Kind, DataType DT>
void ggml_reg_fused_gate_up_swiglu(
    const Tensor& x_sorted,
    const Tensor& w1_stacked,
    const Tensor& w3_stacked,
    const Tensor& expert_offsets,
    const Tensor& sorted_weights,
    float swiglu_limit,
    Tensor& h_out,
    Tensor* scratch,
    Stream& stream) {
    const auto x_meta = detail::extract_meta(x_sorted);
    const auto w1_meta = detail::extract_meta(w1_stacked);
    const auto w3_meta = detail::extract_meta(w3_stacked);
    const auto off_meta = detail::extract_meta(expert_offsets);
    const auto sw_meta = detail::extract_meta(sorted_weights);
    const auto out_meta = detail::extract_meta(h_out);
    const auto scratch_meta = (scratch != nullptr) ? detail::extract_meta(*scratch) : detail::MoeGgmlTensorMeta{};

    const detail::QuantGroupedGemmValidated v = detail::validate_ggml_fused_gate_up_inputs(
        x_meta,
        w1_meta,
        w3_meta,
        off_meta,
        sw_meta,
        swiglu_limit,
        out_meta,
        scratch != nullptr ? &scratch_meta : nullptr,
        DT,
        &stream.device(),
        "amiom::ops::ggml_fused_gate_up_swiglu");

    if (v.s == 0u || v.n == 0u || v.e == 0u) {
        return;
    }

    Device& dev = x_sorted.device();
    amiom::detail::ScopedDevice scoped(dev.ordinal());
    if (v.k == 0u) {
        AMIOM_HIP_CHECK(hipMemsetAsync(h_out.data(), 0, h_out.byte_size(), stream.raw()));
        return;
    }

    const detail::GgmlGroupedScratchLayout sl =
        detail::compute_ggml_grouped_scratch_layout(v.s, v.n, v.k, v.e, dtype_info(DT).block_elements, true);
    Tensor owned_scratch;
    Tensor* ws = scratch;
    if (ws == nullptr) {
        owned_scratch = create_device_tensor(Shape{sl.total_bytes}, DataType::U8, dev);
        ws = &owned_scratch;
    }

    auto* tile_counts = reinterpret_cast<std::uint32_t*>(slice_ptr_local(*ws, sl.tile_counts_off));
    auto* small_tiles = reinterpret_cast<detail::GgmlGroupedTile*>(slice_ptr_local(*ws, sl.small_tiles_off));
    auto* wmma_tiles = reinterpret_cast<detail::GgmlGroupedTile*>(slice_ptr_local(*ws, sl.wmma_tiles_off));

    detail::launch_ggml_build_grouped_worklist_kernel(
        expert_offsets.data_as<std::int32_t>(), v.e, v.s, tile_counts, small_tiles, wmma_tiles, stream.raw());

    // Small-M buckets (1..16 rows): fused single-pass decode GEMV (w1 + w3 + clamped F32 SwiGLU + weight -> BF16).
    detail::launch_ggml_grouped_fused_gate_up_small_kernel(
        Kind,
        x_sorted.data(),
        w1_stacked.data(),
        w3_stacked.data(),
        tile_counts,
        small_tiles,
        sl.max_small_tiles,
        sorted_weights.data_as<float>(),
        swiglu_limit,
        h_out.data(),
        v.n,
        v.k,
        stream.raw());

    // Large-M buckets (> 16 rows): exact-scale BF16 WMMA into scratch gate/up F32 + SwiGLU on WMMA tiles only.
    if (sl.max_wmma_tiles > 0u) {
        auto* gate_f32 = reinterpret_cast<float*>(slice_ptr_local(*ws, sl.gate_f32_off));
        auto* up_f32 = reinterpret_cast<float*>(slice_ptr_local(*ws, sl.up_f32_off));
        detail::launch_ggml_grouped_wmma_kernel(
            Kind,
            x_sorted.data(),
            w1_stacked.data(),
            tile_counts,
            wmma_tiles,
            sl.max_wmma_tiles,
            gate_f32,
            DataType::F32,
            v.n,
            v.k,
            stream.raw());
        detail::launch_ggml_grouped_wmma_kernel(
            Kind,
            x_sorted.data(),
            w3_stacked.data(),
            tile_counts,
            wmma_tiles,
            sl.max_wmma_tiles,
            up_f32,
            DataType::F32,
            v.n,
            v.k,
            stream.raw());
        detail::launch_ggml_swiglu_weight_wmma_tiles_kernel(
            gate_f32,
            up_f32,
            sorted_weights.data_as<float>(),
            tile_counts,
            wmma_tiles,
            sl.max_wmma_tiles,
            v.n,
            swiglu_limit,
            h_out.data(),
            stream.raw());
    }
}

template <detail::GgmlQuantKind Kind, DataType DT>
constexpr GpuQuantKernelOps make_ggml_kernel_ops() {
    return GpuQuantKernelOps{
        .gemm = &ggml_reg_gemm<Kind, DT>,
        .grouped_gemm = &ggml_reg_grouped_gemm<Kind, DT>,
        .fused_gate_up_swiglu = &ggml_reg_fused_gate_up_swiglu<Kind, DT>,
        .workspace_bytes = &ggml_reg_workspace_bytes<Kind, DT>,
        .fused_workspace_bytes = &ggml_reg_fused_workspace_bytes<Kind, DT>,
    };
}

const GpuQuantKernelOps kBuiltinQ8_0Ops = make_ggml_kernel_ops<detail::GgmlQuantKind::Q8_0, DataType::Q8_0>();
const GpuQuantKernelOps kBuiltinQ6_KOps = make_ggml_kernel_ops<detail::GgmlQuantKind::Q6_K, DataType::Q6_K>();
const GpuQuantKernelOps kBuiltinQ3_KOps = make_ggml_kernel_ops<detail::GgmlQuantKind::Q3_K, DataType::Q3_K>();
const GpuQuantKernelOps kBuiltinIQ2_XXSOps = make_ggml_kernel_ops<detail::GgmlQuantKind::IQ2_XXS, DataType::IQ2_XXS>();
const GpuQuantKernelOps kBuiltinIQ2_XSOps = make_ggml_kernel_ops<detail::GgmlQuantKind::IQ2_XS, DataType::IQ2_XS>();
const GpuQuantKernelOps kBuiltinIQ2_SOps = make_ggml_kernel_ops<detail::GgmlQuantKind::IQ2_S, DataType::IQ2_S>();
const GpuQuantKernelOps kBuiltinIQ3_XXSOps = make_ggml_kernel_ops<detail::GgmlQuantKind::IQ3_XXS, DataType::IQ3_XXS>();
const GpuQuantKernelOps kBuiltinIQ3_SOps = make_ggml_kernel_ops<detail::GgmlQuantKind::IQ3_S, DataType::IQ3_S>();

void register_if_absent(QuantFormatRegistry& reg, gguf::Type type, const GpuQuantKernelOps& ops) {
    if (!reg.gpu_kernel(type).has_value()) {
        reg.register_gpu_kernel(type, KernelBinding{&ops, kGpuQuantKernelAbiTag, "hip_gfx1201"});
    }
}

std::once_flag g_builtin_gpu_quant_once;

}  // namespace

namespace detail {

const GpuQuantKernelOps* builtin_mxfp4_gpu_quant_kernel_ops() noexcept { return &kBuiltinMxfp4Ops; }

}  // namespace detail

void register_builtin_gpu_quant_kernels() {
    std::call_once(g_builtin_gpu_quant_once, []() {
        QuantFormatRegistry& reg = QuantFormatRegistry::instance();
        register_if_absent(reg, gguf::Type::MXFP4, kBuiltinMxfp4Ops);
        register_if_absent(reg, gguf::Type::IQ3_XXS, kBuiltinIQ3_XXSOps);
        register_if_absent(reg, gguf::Type::Q3_K, kBuiltinQ3_KOps);
        register_if_absent(reg, gguf::Type::IQ2_S, kBuiltinIQ2_SOps);
        register_if_absent(reg, gguf::Type::IQ2_XXS, kBuiltinIQ2_XXSOps);
        register_if_absent(reg, gguf::Type::IQ2_XS, kBuiltinIQ2_XSOps);
        register_if_absent(reg, gguf::Type::IQ3_S, kBuiltinIQ3_SOps);
        register_if_absent(reg, gguf::Type::Q8_0, kBuiltinQ8_0Ops);
        register_if_absent(reg, gguf::Type::Q6_K, kBuiltinQ6_KOps);
    });
}

const GpuQuantKernelOps* find_gpu_quant_kernel(DataType dt) {
    register_builtin_gpu_quant_kernels();
    auto& reg = QuantFormatRegistry::instance();
    const auto desc_opt = reg.find(dt);
    if (!desc_opt.has_value()) {
        return nullptr;
    }
    const auto binding_opt = reg.gpu_kernel(desc_opt->gguf_type);
    if (!binding_opt.has_value()) {
        return nullptr;
    }
    if (binding_opt->abi_tag != kGpuQuantKernelAbiTag) {
        throw std::invalid_argument(
            "amiom::ops::find_gpu_quant_kernel: ABI tag mismatch for " + std::string(dtype_name(dt)));
    }
    if (binding_opt->impl == nullptr) {
        throw std::invalid_argument(
            "amiom::ops::find_gpu_quant_kernel: null kernel impl for " + std::string(dtype_name(dt)));
    }
    return static_cast<const GpuQuantKernelOps*>(binding_opt->impl);
}

}  // namespace amiom::ops
