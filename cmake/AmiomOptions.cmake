# SPDX-License-Identifier: Apache-2.0
#
# The path options and test options for amiom. Path options default to empty and
# are never read from the environment: a preset or -D sets them. amiom_add_test()
# passes the non-empty ones to every test; no option reaches a compile definition.

include_guard(GLOBAL)

set(AMIOM_MODEL "" CACHE FILEPATH "Portable GGUF model (single file or any shard)")
set(AMIOM_DATA_DIR "" CACHE PATH "Large test fixtures and outputs")
set(AMIOM_LOCK_DIR "" CACHE PATH "The directory of gpu0..gpu3.lock and ram.lock")

set(AMIOM_TEST_TIMEOUT_FACTOR 1 CACHE STRING "Every test TIMEOUT is multiplied by this positive integer")
if(NOT AMIOM_TEST_TIMEOUT_FACTOR MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "AMIOM_TEST_TIMEOUT_FACTOR must be a positive integer, not '${AMIOM_TEST_TIMEOUT_FACTOR}'")
endif()
# A cache option, not an environment variable: the lock margin it adds to the ctest TIMEOUTs
# (cmake/AmiomTest.cmake) must not reach the builds that don't take locks, such as build/.
option(AMIOM_TEST_TAKE_LOCKS "Each test with locks takes them through scripts/device-run (fullcheck full)" OFF)

# The path options in the order above, for amiom_add_test().
set_property(GLOBAL PROPERTY _amiom_path_options
    AMIOM_MODEL AMIOM_DATA_DIR AMIOM_LOCK_DIR)
