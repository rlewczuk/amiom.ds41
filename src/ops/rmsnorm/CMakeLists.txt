# SPDX-License-Identifier: Apache-2.0

amiom_add_op(rmsnorm
    SOURCES
        ${PROJECT_SOURCE_DIR}/include/amiom/ops/rmsnorm.hpp
        rmsnorm.cpp
        rmsnorm_detail.hpp
    KERNELS
        kernels/rmsnorm.hip
)
