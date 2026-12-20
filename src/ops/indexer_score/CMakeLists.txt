# SPDX-License-Identifier: Apache-2.0

amiom_add_op(indexer_score
    SOURCES
        ${PROJECT_SOURCE_DIR}/include/amiom/ops/indexer_score.hpp
        indexer_score.cpp
        indexer_score_detail.hpp
    KERNELS
        kernels/indexer_score.hip
)
