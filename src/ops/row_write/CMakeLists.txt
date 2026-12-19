# SPDX-License-Identifier: Apache-2.0

amiom_add_op(row_write
    SOURCES
        ${PROJECT_SOURCE_DIR}/include/amiom/ops/row_write.hpp
        row_write.cpp
        row_write_detail.hpp
    KERNELS
        kernels/row_write.hip
)
