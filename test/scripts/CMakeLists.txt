# SPDX-License-Identifier: Apache-2.0

amiom_add_test(
    NAME host_profile_summary
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/test_profile_summary.sh
    LABEL host
)

amiom_add_test(
    NAME host_refdata_1017_selftest
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/test_refdata_1017.sh --selftest
    LABEL host
)

amiom_add_test(
    NAME host_refdata_1017
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/test_refdata_1017.sh
    LABEL host
    NEEDS AMIOM_DATA_DIR
)
