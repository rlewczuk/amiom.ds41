# SPDX-License-Identifier: Apache-2.0

amiom_add_op(matmul
    SOURCES
        matmul.cpp
        matmul_detail.hpp
    KERNELS
        kernels/matmul.hip
)
