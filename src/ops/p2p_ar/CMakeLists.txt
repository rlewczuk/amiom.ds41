# SPDX-License-Identifier: Apache-2.0

amiom_add_op(p2p_ar
    SOURCES
        ${PROJECT_SOURCE_DIR}/include/amiom/ops/p2p_ar.hpp
        p2p_ar.cpp
        p2p_ar_detail.hpp
    KERNELS
        kernels/p2p_ar.hip
)
