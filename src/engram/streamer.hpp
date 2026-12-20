// SPDX-License-Identifier: Apache-2.0

// Internal test seam for EngramStreamer (mirrors src/engram/testing_lookup.hpp).

#pragma once

#include <cstddef>

#include "amiom/engram/streamer.hpp"

namespace amiom::engram::detail {

struct StreamerAccess {
    // Replaces the streamer's IoUringReader with a deterministic pread-fallback reader.
    // Must be called when no step is in flight.
    static void use_pread_fallback(EngramStreamer& streamer);

    // Holds/releases the worker thread before Layer-14 I/O so tests can deterministically
    // verify Layer-1 completion without waiting for Layer-14.
    static void set_hold_l14(EngramStreamer& streamer, bool hold);

    // Returns whether `layer` of the most recently begun generation is ready.
    static bool is_layer_ready(const EngramStreamer& streamer, int layer);

    // Returns whether `table_idx` is currently reading via O_DIRECT.
    static bool table_using_o_direct(const EngramStreamer& streamer, std::size_t table_idx);
};

}  // namespace amiom::engram::detail
