// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace amiom::host {
class QuantRegistry;
}  // namespace amiom::host

namespace amiom::host::detail {

void register_quant_legacy_kernels(QuantRegistry& reg);

}  // namespace amiom::host::detail
