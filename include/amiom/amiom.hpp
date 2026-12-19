// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace amiom {

// Build metadata recorded at build time by cmake/AmiomBuildInfo.cmake.
struct BuildInfo {
    const char* version;       // PROJECT_VERSION
    const char* git_commit;    // git rev-parse HEAD, or "unknown"
    bool git_dirty;            // tracked files changed
    const char* rocm_version;  // installed ROCm version, or "unknown"
};

BuildInfo build_info();

namespace detail {
BuildInfo build_info();
}  // namespace detail

}  // namespace amiom
