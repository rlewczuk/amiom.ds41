// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include "amiom/graph.hpp"

namespace amiom::model {

// Releases per-rank graphs when capture aborts before all ranks commit end_capture().
struct GraphCaptureAbortGuard {
    std::vector<Graph>* graphs = nullptr;
    bool committed = false;

    ~GraphCaptureAbortGuard() noexcept {
        if (!committed && graphs != nullptr) {
            for (Graph& g : *graphs) {
                g.release();
            }
        }
    }
};

}  // namespace amiom::model
