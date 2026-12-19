// SPDX-License-Identifier: Apache-2.0

#include "amiom/host/host_form.hpp"

#include <memory>

#include "host/gguf_host_form.hpp"

namespace amiom::host {

std::unique_ptr<HostForm> make_host_form(const GgufSet& source, const moe::MoeShape& shape, bool is_lossless_main) {
    return detail::make_gguf_host_form(source, shape, is_lossless_main);
}

}  // namespace amiom::host
