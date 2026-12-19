# SPDX-License-Identifier: Apache-2.0

amiom_add_op(add
    SOURCES
        add.cpp
        add_detail.hpp
    KERNELS
        kernels/add.hip
)
