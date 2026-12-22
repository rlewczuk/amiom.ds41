// SPDX-License-Identifier: Apache-2.0

// The HostForm / HostKernel seam: locates raw GGML/MXFP4 expert slices and runs
// deterministic ascending-expert-ID CPU MoE execution over Host Cache slot memory.

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "amiom/host/thread_pool.hpp"
#include "amiom/loader/io.hpp"
#include "amiom/moe/moe_shape.hpp"
#include "amiom/reader/reader.hpp"

namespace amiom {
class GgufSet;
}  // namespace amiom

namespace amiom::host {

struct ColdPick {
    std::int32_t row;        // row of x
    std::int32_t expert;     // 0..experts-1
    float weight;            // router gate weight
    std::int32_t group = 0;  // row's session id: compared for equality only; >= 0
    // Expert's contiguous (gate, up, down) record in Host Cache slot memory, and its landed
    // mark (nullptr: already resident). All picks of the same expert carry identical pointers.
    const std::byte* record = nullptr;
    const std::atomic<bool>* landed = nullptr;
};

// A read into a Host Cache slot freed by this job once `after`'s last down block completes.
struct WaveRead {
    std::int32_t after;       // picked expert computing from the slot; its last down block frees it
    std::int32_t expert;      // picked expert read into the slot next; after < expert
    std::atomic<bool>* mark;  // slot's landed mark (cleared before submit, watched before expert starts)
    std::uint64_t token;      // caller-opaque token handed back to submit
};

struct WaveReads {
    std::span<const WaveRead> reads;                       // empty: no slot reuse in this job
    void (*submit)(void* ctx, const WaveRead&) = nullptr;  // called on a pool worker once per read; non-blocking
    void* ctx = nullptr;
    // When true, workers prefer down units over gate+up units so reused slots free sooner.
    bool downs_first = false;
};

// CPU MoE kernel over slot memory. Accumulates each row's expert contributions into y in
// deterministic ascending-expert-ID F32 order regardless of worker completion or arrival order.
class HostKernel {
public:
    virtual ~HostKernel() = default;
    // Starts one layer job asynchronously on the pool. Throws std::invalid_argument before writing
    // y on invalid arguments; throws std::logic_error if a job of this kernel is already in flight.
    virtual void start(
        int layer,
        std::span<const float> x,
        int n_rows,
        std::span<const ColdPick> picks,
        std::span<float> y,
        int spin_us,
        const WaveReads& waves,
        // Match GPU small-M arithmetic for deterministic routed decode.
        bool gpu_decode_math = false) = 0;
    virtual JobTimes wait() = 0;
};

class HostForm {
public:
    virtual ~HostForm() = default;
    [[nodiscard]] virtual FileRange locate(int layer, int expert) const = 0;
    [[nodiscard]] virtual std::uint64_t slot_bytes(int layer, int expert) const = 0;  // 4 KiB rounded up
    // True when Host Cache slots hold raw GGML/MXFP4 bytes from the main model matching device storage.
    [[nodiscard]] virtual bool copies_feed_promotions() const { return false; }
    // The 3 stacked-tensor slices (gate, up, down) for (layer, expert), with file = reader::file_id(pack, shard).
    [[nodiscard]] virtual std::array<FileRange, 3> locate_slices(int layer, int expert) const {
        const FileRange r = locate(layer, expert);
        return {r, FileRange{r.file, r.offset + r.size, 0}, FileRange{r.file, r.offset + r.size, 0}};
    }
    [[nodiscard]] virtual std::uint64_t sweep_row_scratch() const { return 0; }
    [[nodiscard]] virtual std::uint64_t scratch_bytes(int max_rows) const = 0;
    [[nodiscard]] virtual std::unique_ptr<HostKernel> make_kernel(ThreadPool& pool, int max_rows) const = 0;
};

// Inspects per-layer (gate, up, down) GGML types in `source`, resolves every type through
// QuantRegistry (failing fast on unregistered types, missing AVX2/FMA/F16C, or K-alignment /
// shape mismatches), and locates contiguous stacked slices. `source` must outlive the HostForm.
[[nodiscard]] std::unique_ptr<HostForm> make_host_form(
    const GgufSet& source, const moe::MoeShape& shape, bool is_lossless_main);

}  // namespace amiom::host
