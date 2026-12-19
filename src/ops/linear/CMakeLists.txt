# SPDX-License-Identifier: Apache-2.0

amiom_add_op(linear
    SOURCES
        linear.cpp
        linear_detail.hpp
    KERNELS
        kernels/linear.hip
)
