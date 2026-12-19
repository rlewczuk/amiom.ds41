# SPDX-License-Identifier: Apache-2.0

amiom_add_op(stream_mean
    SOURCES
        ${PROJECT_SOURCE_DIR}/include/amiom/ops/stream_mean.hpp
        stream_mean.cpp
        stream_mean_detail.hpp
    KERNELS
        kernels/stream_mean.hip
)
