# SPDX-License-Identifier: Apache-2.0

amiom_add_op(moe_ggml_quants
    SOURCES
        moe_ggml_quants.cpp
        moe_ggml_quants_detail.hpp
        quant_registry_gpu.cpp
    KERNELS
        kernels/moe_ggml_decode.hip
        kernels/moe_ggml_prefill.hip
)
