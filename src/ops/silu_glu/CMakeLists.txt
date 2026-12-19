# SPDX-License-Identifier: Apache-2.0

amiom_add_op(silu_glu
    SOURCES
        ${PROJECT_SOURCE_DIR}/include/amiom/ops/silu_glu.hpp
        silu_glu.cpp
        silu_glu_detail.hpp
    KERNELS
        kernels/silu_glu.hip
)
