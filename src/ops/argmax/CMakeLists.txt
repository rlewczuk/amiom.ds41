# SPDX-License-Identifier: Apache-2.0

amiom_add_op(argmax
    SOURCES
        ${PROJECT_SOURCE_DIR}/include/amiom/ops/argmax.hpp
        argmax.cpp
        argmax_detail.hpp
    KERNELS
        kernels/argmax.hip
)
