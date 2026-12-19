# SPDX-License-Identifier: Apache-2.0

amiom_add_op(rope
    SOURCES
        ${PROJECT_SOURCE_DIR}/include/amiom/ops/rope.hpp
        rope.cpp
        rope_detail.hpp
    KERNELS
        kernels/rope.hip
)
