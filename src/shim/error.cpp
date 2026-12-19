// SPDX-License-Identifier: Apache-2.0

#include "amiom/error.hpp"

#include <string>

namespace amiom {

namespace {

std::string format_hip_error(hipError_t code, std::string_view context, const char* file, int line) {
    const char* name = hipGetErrorName(code);
    const char* desc = hipGetErrorString(code);

    std::string msg = "HIP error ";
    msg += (name != nullptr) ? name : "unknown";
    msg += " (";
    msg += std::to_string(static_cast<int>(code));
    msg += ")";
    if (desc != nullptr && desc[0] != '\0') {
        msg += ": ";
        msg += desc;
    }
    if (!context.empty()) {
        msg += " [";
        msg += context;
        msg += "]";
    }
    if (file != nullptr && file[0] != '\0') {
        msg += " at ";
        msg += file;
        msg += ":";
        msg += std::to_string(line);
    }
    return msg;
}

}  // namespace

HipError::HipError(hipError_t code, std::string_view expr, const char* file, int line) :
    std::runtime_error(format_hip_error(code, expr, file, line)), code_(code) {}

HipError::HipError(hipError_t code, std::string_view context) :
    std::runtime_error(format_hip_error(code, context, nullptr, 0)), code_(code) {}

namespace detail {

void check_hip(hipError_t code, std::string_view expr, const char* file, int line) {
    throw HipError(code, expr, file, line);
}

}  // namespace detail

}  // namespace amiom
