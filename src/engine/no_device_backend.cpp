// SPDX-License-Identifier: Apache-2.0

// Pure-host placeholder for make_device_backend() linked by HIP-free host engine tests.

#include "amiom/engine/backend.hpp"

#include <memory>

namespace amiom::engine {

std::unique_ptr<Backend> make_device_backend(const Config&, Notices&) {
    throw DeviceError("DeviceBackend is not linked in this host-only build; run with --fake-backend");
}

}  // namespace amiom::engine
