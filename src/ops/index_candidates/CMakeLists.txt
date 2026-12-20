# SPDX-License-Identifier: Apache-2.0

amiom_add_op(index_candidates
    SOURCES
        ${PROJECT_SOURCE_DIR}/include/amiom/ops/index_candidates.hpp
        index_candidates.cpp
        index_candidates_detail.hpp
    KERNELS
        kernels/index_candidates.hip
)
