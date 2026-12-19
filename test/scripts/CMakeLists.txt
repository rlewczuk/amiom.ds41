# SPDX-License-Identifier: Apache-2.0

amiom_add_test(
    NAME host_profile_summary
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/test_profile_summary.sh
    LABEL host
)
