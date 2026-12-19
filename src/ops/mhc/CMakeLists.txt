# SPDX-License-Identifier: Apache-2.0

amiom_add_op(mhc
    SOURCES
        ${PROJECT_SOURCE_DIR}/include/amiom/ops/mhc.hpp
        mhc.cpp
        mhc_detail.hpp
    KERNELS
        kernels/mhc.hip
)
