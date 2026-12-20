# SPDX-License-Identifier: Apache-2.0

amiom_add_op(moe_mxfp4
    SOURCES
        moe_mxfp4.cpp
        moe_mxfp4_detail.hpp
    KERNELS
        kernels/moe_mxfp4.hip
)
