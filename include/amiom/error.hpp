// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string_view>

namespace amiom {

class HipError : public std::runtime_error {
public:
    HipError(hipError_t code, std::string_view expr, const char* file, int line);
    explicit HipError(hipError_t code, std::string_view context = {});

    [[nodiscard]] hipError_t code() const noexcept { return code_; }

private:
    hipError_t code_;
};

namespace detail {
void check_hip(hipError_t code, std::string_view expr, const char* file, int line);
}  // namespace detail

}  // namespace amiom

#define AMIOM_HIP_CHECK(expr)                                                      \
    do {                                                                           \
        const hipError_t amiom_hip_err_ = (expr);                                  \
        if (amiom_hip_err_ != hipSuccess) {                                        \
            ::amiom::detail::check_hip(amiom_hip_err_, #expr, __FILE__, __LINE__); \
        }                                                                          \
    } while (false)
