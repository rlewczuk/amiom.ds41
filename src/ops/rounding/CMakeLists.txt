# SPDX-License-Identifier: Apache-2.0

amiom_add_op(rounding
    SOURCES
        ${PROJECT_SOURCE_DIR}/include/amiom/ops/rounding.hpp
        rounding.cpp
        rounding_detail.hpp
    KERNELS
        kernels/rounding.hip
)
