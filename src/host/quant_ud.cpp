// SPDX-License-Identifier: Apache-2.0

#include "host/quant_ud.hpp"

#include <cstddef>

#include "amiom/host/cpu_features.hpp"
#include "amiom/host/quant_registry.hpp"
#include "amiom/loader/gguf.hpp"
#include "host/ggml/iq_vec_dot.h"
#include "host/ggml/q8k_tiled_avx2.hpp"

namespace amiom::host::detail {

namespace {

using VecDotFn = void (*)(int, float*, std::size_t, const void*, std::size_t, const void*, std::size_t, int);

template <gguf::Type TypeVal, VecDotFn Dot>
void matmul_rows_ud(const QuantMatmulArgs& args) {
    if (args.n_rows <= 0 || args.c1 <= args.c0 || args.n_k <= 0) {
        return;
    }
    if (args.n_rows >= q8k_tiled::kMinRows) {
        q8k_tiled::matmul_rows(TypeVal, args);
        return;
    }
    const auto* base = static_cast<const std::byte*>(args.weights);
    for (int c = args.c0; c < args.c1; ++c) {
        const std::byte* wrow = base + static_cast<std::size_t>(c) * args.row_bytes;
        const int out_idx = c - args.c0;
        for (int r = 0; r < args.n_rows; ++r) {
            float s = 0.0F;
            Dot(args.n_k, &s, 0, wrow, 0, args.x[r], 0, 1);
            if (args.accumulate) {
                args.y[r][out_idx] += s;
            } else {
                args.y[r][out_idx] = s;
            }
        }
    }
}

template <gguf::Type TypeVal, VecDotFn Dot>
QuantKernel make_ud_kernel() {
    return QuantKernel{
        .type = TypeVal,
        .act_format = ActFormat::q8_k,
        .col_block = 32,
        .min_k_multiple = 256,
        .workspace_bytes = 0,
        .missing_cpu_feature = &missing_avx2_feature,
        .matmul_rows = &matmul_rows_ud<TypeVal, Dot>,
    };
}

}  // namespace

void register_quant_ud_kernels(QuantRegistry& reg) {
    reg.register_kernel(make_ud_kernel<gguf::Type::IQ3_XXS, &ggml_vec_dot_iq3_xxs_q8_K>());
    reg.register_kernel(make_ud_kernel<gguf::Type::IQ2_S, &ggml_vec_dot_iq2_s_q8_K>());
    reg.register_kernel(make_ud_kernel<gguf::Type::IQ2_XXS, &ggml_vec_dot_iq2_xxs_q8_K>());
    reg.register_kernel(make_ud_kernel<gguf::Type::IQ2_XS, &ggml_vec_dot_iq2_xs_q8_K>());
}

}  // namespace amiom::host::detail
