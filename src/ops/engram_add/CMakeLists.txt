# SPDX-License-Identifier: Apache-2.0

amiom_add_op(engram_add
    SOURCES
        ${PROJECT_SOURCE_DIR}/include/amiom/ops/engram_add.hpp
        engram_add.cpp
        engram_add_detail.hpp
    KERNELS
        kernels/engram_add.hip
)
