# SPDX-License-Identifier: Apache-2.0

amiom_add_op(compressor_pool
    SOURCES
        ${PROJECT_SOURCE_DIR}/include/amiom/ops/compressor_pool.hpp
        compressor_pool.cpp
        compressor_pool_detail.hpp
    KERNELS
        kernels/compressor_pool.hip
)
