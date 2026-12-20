# SPDX-License-Identifier: Apache-2.0

amiom_add_op(topk
    SOURCES
        ${PROJECT_SOURCE_DIR}/include/amiom/ops/topk.hpp
        topk.cpp
        topk_detail.hpp
    KERNELS
        kernels/topk.hip
)
