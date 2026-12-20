# SPDX-License-Identifier: Apache-2.0

amiom_add_op(sparse_attn
    SOURCES
        ${PROJECT_SOURCE_DIR}/include/amiom/ops/sparse_attn.hpp
        sparse_attn.cpp
        sparse_attn_detail.hpp
    KERNELS
        kernels/sparse_attn.hip
)
