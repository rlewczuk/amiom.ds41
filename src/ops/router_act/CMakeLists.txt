# SPDX-License-Identifier: Apache-2.0

amiom_add_op(router_act
    SOURCES
        ${PROJECT_SOURCE_DIR}/include/amiom/ops/router_act.hpp
        router_act.cpp
        router_act_detail.hpp
    KERNELS
        kernels/router_act.hip
)
